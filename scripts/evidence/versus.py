"""tinyharness, Pi and OpenCode on the same tasks, models and provider.

Each run gets a fresh project, a fresh home folder and the tool's own defaults: its prompt, its
tools, its model settings and its way of caching. All three run unattended, with everything that
isn't denied approved. Only the address of OpenRouter differs: a relay in this process, which adds
the key (no agent ever has it), pins the provider and records what OpenRouter says each request
used and cost. The result is graded by checks the agent never saw (versus_tasks.py).

    uv run python scripts/evidence/versus.py --pi <path to pi> --opencode <path to opencode> \\
        --runs 3 --budget 10 --out docs/evidence/versus.json
"""

import argparse
import concurrent.futures
import contextlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
from versus_tasks import TASKS, Task, grade, write

from tinyharness.config import load_config

ROOT = Path(__file__).resolve().parents[2]
OPENROUTER = "https://openrouter.ai/api"
MODELS = {  # who serves it, and USD per million tokens: input, output, cache read, cache write
    "openai/gpt-6-luna": ("openai", (0.10, 0.50, 0.01, 0.125)),
    "anthropic/claude-sonnet-5.6": ("anthropic", (2.0, 10.0, 0.10, 2.50)),
}
RUN_LIMIT = {"openai/gpt-6-luna": 0.25, "anthropic/claude-sonnet-5.6": 2.5}  # USD for one run


# ---- the relay


class Relay:
    """Stands between one run and OpenRouter; `upstream` replaces OpenRouter in the free tests."""

    def __init__(self, model: str, key: str = "", window: int = 0, upstream: Any = None) -> None:
        self.model, self.key, self.window, self.upstream = model, key, window, upstream
        self.calls: list[dict[str, Any]] = []
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                relay.forward(self)

            def do_GET(self) -> None:
                relay.answer(self, 404, {"error": {"message": "not found"}})

            def log_message(self, *_: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def estimate(self, size: int) -> int:
        """Tokens in a request of `size` bytes, by what OpenRouter counted for the largest one so
        far: saved reasoning is many bytes and few tokens, and differs from tool to tool."""
        counted = max((c for c in self.calls if c.get("input")), key=lambda c: c["bytes"], default=None)
        if counted is None or size < counted["bytes"]:
            return size // 4
        return int(counted["input"] + (size - counted["bytes"]) // 4)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def answer(self, handler: BaseHTTPRequestHandler, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        handler.send_response(status)
        handler.send_header("content-type", "application/json")
        handler.send_header("content-length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    def forward(self, handler: BaseHTTPRequestHandler) -> None:
        raw = handler.rfile.read(int(handler.headers["content-length"]))
        with contextlib.suppress(BrokenPipeError, ConnectionError):
            if self.upstream:
                self.upstream(self, handler, json.loads(raw))
            else:
                self._forward(handler, json.loads(raw), len(raw))

    def _forward(self, handler: BaseHTTPRequestHandler, body: dict[str, Any], size: int) -> None:
        call: dict[str, Any] = {
            "status": 0,
            "bytes": size,
            "cost": 0.0,
            "tools": len(body.get("tools") or []),
        }
        self.calls.append(call)
        if body.get("model") != self.model:
            call["status"], call["other_model"] = 400, str(body.get("model"))
            return self.answer(handler, 400, {"error": {"message": "only one model is served here"}})
        prompt = self.estimate(size)
        if self.window and prompt > self.window:
            call["status"], call["overflow"] = 400, True
            text = f"This model's maximum context length is {self.window} tokens. However, you requested {prompt} tokens."
            return self.answer(handler, 400, {"error": {"message": text, "code": "context_length_exceeded"}})
        if sum(c["cost"] for c in self.calls) > RUN_LIMIT[self.model]:
            call["status"], call["over_budget"] = 402, True
            return self.answer(handler, 402, {"error": {"message": "this run's budget is used up"}})
        path = "/v1/messages" if handler.path.split("?")[0].endswith("/messages") else "/v1/chat/completions"
        body["provider"] = {"only": [MODELS[self.model][0]], "allow_fallbacks": False}
        body.setdefault("usage", {"include": True})
        headers = {"Authorization": f"Bearer {self.key}"}
        headers |= {k: v for k, v in handler.headers.items() if k.lower().startswith("anthropic-")}
        started, usage = time.monotonic(), {}
        try:
            with httpx.stream("POST", OPENROUTER + path, json=body, headers=headers, timeout=300) as response:
                call["status"] = response.status_code
                handler.send_response(response.status_code)
                handler.send_header("content-type", response.headers.get("content-type", "application/json"))
                handler.end_headers()
                for line in response.iter_lines():
                    if line.startswith("data: {"):
                        event = json.loads(line[6:])
                        usage |= event.get("usage") or (event.get("message") or {}).get("usage") or {}
                    handler.wfile.write((line + "\n").encode())
                    handler.wfile.flush()
        except httpx.HTTPError as error:
            call["error"] = type(error).__name__
        finally:
            call["seconds"] = round(time.monotonic() - started, 2)
            call |= tokens(usage, self.model)


def tokens(usage: dict[str, Any], model: str) -> dict[str, Any]:
    """What a request used, in one form for both APIs. `cost` is what OpenRouter says it charged."""
    details = usage.get("prompt_tokens_details") or {}
    if "prompt_tokens" in usage:
        read, wrote = details.get("cached_tokens") or 0, details.get("cache_write_tokens") or 0
        new, out = usage["prompt_tokens"] - read - wrote, usage.get("completion_tokens", 0)
    else:
        read = usage.get("cache_read_input_tokens") or 0
        wrote = usage.get("cache_creation_input_tokens") or 0
        new, out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    price = MODELS[model][1]
    listed = sum(n * p for n, p in zip((new, out, read, wrote), price, strict=True)) / 1e6
    cost = usage.get("cost")
    return {
        "input": new + read + wrote, "cached": read, "written": wrote, "output": out,
        "cost": listed if cost is None else cost, "listed_cost": round(listed, 8), "cost_reported": cost is not None,
    }  # fmt: skip


# ---- the agents, each as its users run it


def launch(
    agent: str, paths: dict[str, str], home: Path, url: str, model: str, prompt: str, window: int
) -> tuple[list[str], dict[str, str]]:
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "LANG": "en_US.UTF-8", "NO_COLOR": "1"}
    if agent.startswith("tinyharness"):
        entry = f'models = [{{ id = "{model}", context = {window} }}]\n' if window else ""
        config = home / "th"
        config.mkdir()
        (config / "config.toml").write_text(
            f'[providers.openrouter]\nbase_url = "{url}/v1"\n{entry}\n[extensions]\nenabled = ["agents"]\n'
        )
        env |= {"TINYHARNESS_HOME": str(config), "OPENROUTER_API_KEY": "fixture"}
        env["PYTHONPATH"] = paths[agent]
        run = [paths["python"], "-m", "tinyharness", "--mode", "bypassPermissions"]
        return [*run, "--model", f"openrouter:{model}", "-p", prompt], env
    if agent == "pi":
        base = f"{url}/v1" if not model.startswith("anthropic/") else url
        provider: dict[str, Any] = {"baseUrl": base}
        if window:
            provider["modelOverrides"] = {model: {"contextWindow": window}}
        config = home / "pi"
        config.mkdir()
        (config / "models.json").write_text(json.dumps({"providers": {"openrouter": provider}}))
        env |= {"PI_CODING_AGENT_DIR": str(config), "OPENROUTER_API_KEY": "fixture", "PI_OFFLINE": "1"}
        return [
            paths["pi"],
            "--provider",
            "openrouter",
            "--model",
            model,
            "--mode",
            "json",
            "-p",
            prompt,
        ], env
    settings: dict[str, Any] = {"options": {"baseURL": f"{url}/v1", "apiKey": "fixture"}}
    if window:
        settings["models"] = {model: {"limit": {"context": window, "output": min(window // 4, 32_000)}}}
    env["OPENCODE_CONFIG_CONTENT"] = json.dumps(
        {
            "autoupdate": False, "share": "disabled", "provider": {"openrouter": settings},
            "small_model": f"openrouter/{model}",
        }
    )  # fmt: skip
    run = [paths["opencode"], "run", "--standalone", "--auto", "--title", "task", "--format", "json"]
    return [*run, "--model", f"openrouter/{model}", prompt], env


def reply_text(agent: str, output: str) -> str:
    """What the agent said, from its own output format."""
    if agent.startswith("tinyharness"):
        return output
    parts = []
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "text":
            parts.append(event["part"]["text"])
        elif event.get("type") == "message_end" and event["message"].get("role") == "assistant":
            content = event["message"].get("content") or []
            parts += [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
    return "\n".join(parts)


def memory(pid: int) -> int:
    """Resident memory, in bytes, of a process and everything it started."""
    listing = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    rows = [tuple(map(int, line.split())) for line in listing.splitlines()]
    family, total = {pid}, 0
    for _ in range(6):
        family |= {p for p, parent, _ in rows if parent in family}
    for p, _, rss in rows:
        total += rss if p in family else 0
    return total * 1024


def execute(
    command: list[str], env: dict[str, str], cwd: Path, seconds: float
) -> tuple[int | None, str, str, float, int]:
    """Run to the end or the time limit: exit code (None: stopped), output, errors, seconds, peak memory."""
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        started = time.monotonic()
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        peak, stopped = 0, False
        while process.poll() is None:
            peak = max(peak, memory(process.pid))
            if time.monotonic() - started > seconds:
                stopped = True
                break
            time.sleep(0.25)
        took = time.monotonic() - started
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)  # and whatever it left running
        code = process.wait()
        out.seek(0)
        err.seek(0)
        return None if stopped else code, out.read(), err.read(), took, peak


def run_one(
    agent: str, model: str, name: str, repeat: int, paths: dict[str, str], key: str
) -> dict[str, Any]:
    task: Task = TASKS[name]()
    with tempfile.TemporaryDirectory(prefix="versus-") as folder:
        root = Path(folder).resolve()
        work, home = root / "work", root / "home"
        work.mkdir()
        home.mkdir()
        write(task.files, work)
        subprocess.run(["git", "init", "-q"], cwd=work, check=True)
        relay = Relay(model, key, task.window)
        try:
            command, env = launch(agent, paths, home, relay.url, model, task.prompt, task.window)
            code, out, err, took, peak = execute(command, env, work, task.seconds)
        finally:
            relay.close()
        checks = grade(task, work, reply_text(agent, out))
        if keep := os.environ.get("VERSUS_KEEP"):  # to read what happened; never in the results
            target = Path(keep) / f"{agent}-{model.split('/')[-1]}-{name.replace(' ', '_')}-{repeat}"
            shutil.copytree(root, target, dirs_exist_ok=True, ignore_dangling_symlinks=True)
            (target / "stdout.txt").write_text(out)
            (target / "stderr.txt").write_text(err)
            (target / "calls.json").write_text(json.dumps(relay.calls, indent=1))
    calls = relay.calls
    total = lambda field: sum(c.get(field) or 0 for c in calls)  # noqa: E731
    return {
        "agent": agent, "model": model, "task": name, "kind": task.kind, "repeat": repeat,
        "done": all(ok for _, ok in checks) and code == 0, "passed": sum(ok for _, ok in checks), "checks": len(checks),
        "missed": [n for n, ok in checks if not ok][:12], "exit": code, "timed_out": code is None,
        "seconds": round(took, 1), "memory_mb": round(peak / 2**20), "requests": len(calls),
        "refused": sum(c["status"] != 200 for c in calls), "overflows": sum(bool(c.get("overflow")) for c in calls),
        "over_budget": any(c.get("over_budget") for c in calls),
        "input": total("input"), "cached": total("cached"), "written": total("written"), "output": total("output"),
        "cost": round(total("cost"), 6), "listed_cost": round(total("listed_cost"), 6),
    }  # fmt: skip


def versions(paths: dict[str, str]) -> dict[str, str]:
    from tinyharness import __version__

    found = {"tinyharness": f"{__version__} (this commit)"}
    for name in ("pi", "opencode"):
        if paths.get(name):
            done = subprocess.run([paths[name], "--version"], capture_output=True, text=True, timeout=30)
            found[name] = (done.stdout or done.stderr).strip().splitlines()[-1].removeprefix("opencode v")
    return found


def add_agents(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pi", default=shutil.which("pi") or "")
    parser.add_argument("--opencode", default=shutil.which("opencode") or "")
    parser.add_argument(
        "--before", default="", help="another tinyharness source tree, compared as its own agent"
    )
    parser.add_argument("--agent", action="append", help="only these")
    parser.add_argument("--out", type=Path)


def agents(args: argparse.Namespace) -> dict[str, str]:
    paths = {
        "tinyharness": str(ROOT),
        "pi": args.pi,
        "opencode": args.opencode,
        "tinyharness-before": args.before,
    }
    paths = {
        k: str(Path(v).absolute()) for k, v in paths.items() if v and (not args.agent or k in args.agent)
    }
    return {**paths, "python": sys.executable}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_agents(parser)
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--task", action="append", choices=TASKS)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--first", type=int, default=0, help="number of the first repeat")
    parser.add_argument("--budget", type=float, default=2.0, help="USD; no new run starts beyond it")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    paths = agents(args)
    key = load_config().providers["openrouter"].api_key
    plan = [
        (agent, model, task, repeat)
        for repeat in range(args.first, args.first + args.runs)
        for model in args.model or MODELS
        for task in args.task or TASKS
        for agent in paths
        if agent != "python"
    ]
    random.Random(args.first).shuffle(plan)  # so that a slow hour at the provider hits all of them
    rows: list[dict[str, Any]] = []

    def go(item: tuple[str, str, str, int]) -> None:
        if sum(r["cost"] for r in rows) > args.budget:
            return
        row = run_one(*item, paths=paths, key=key)
        rows.append(row)
        print(
            f"{row['agent']:19}{row['model'].split('/')[-1]:19}{row['task']:23}{'done' if row['done'] else 'NOT DONE':9}"
            f"{row['passed']:3}/{row['checks']:<3}{row['seconds']:6.0f}s {row['requests']:3} calls {row['input']:9,} in "
            f"{row['cached'] / max(row['input'], 1):4.0%} cached {row['output']:7,} out ${row['cost']:.4f} {row['memory_mb']:5} MB"
            + (f"  refused {row['refused']}" if row["refused"] else "")
            + ("  TIME" if row["timed_out"] else ""),
            flush=True,
        )
        if args.out:
            report = {"versions": versions(paths), "runs": rows}
            args.out.write_text(json.dumps(report, indent=1) + "\n")

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for result in [pool.submit(go, item) for item in plan]:
            result.result()
    print(f"{len(rows)} of {len(plan)} runs, ${sum(r['cost'] for r in rows):.4f}")


if __name__ == "__main__":
    main()
