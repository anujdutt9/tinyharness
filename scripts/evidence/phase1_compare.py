"""Compare local coding harnesses on the same Ollama models and Phase 1 fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
from phase1_benchmark import TASKS, WALL_SECONDS, digest
from phase1_cli import HARNESSES, command, observe
from phase1_report import schedule, summary, validate
from phase11_tasks import FIXTURES, PILOT, grade_fixture

SUITES = {"smoke": TASKS, "pilot": PILOT, "expanded": FIXTURES}

ROOT = Path(__file__).resolve().parents[2]
MAX_CALLS = 10
MAX_TOKENS = 1024


def read_results(messages):
    """Require both ordered reads and their actual results in one request history."""
    calls = {}
    reads = []
    for msg in messages:
        if msg.get("role") == "assistant":
            for call in msg.get("tool_calls") or []:
                fn = call["function"]
                if fn["name"].lower() in ("read", "read_file"):
                    try:
                        args = json.loads(fn["arguments"])
                    except (ValueError, TypeError):
                        continue
                    if isinstance(args, dict):
                        path = args.get("path") or args.get("filePath") or args.get("file_path")
                        if isinstance(path, str):
                            calls[call["id"]] = Path(path).name
        if msg.get("role") == "tool" and (key := msg.get("tool_call_id")) in calls:
            reads.append((calls.pop(key), str(msg.get("content")).lower()))
    return reads


def recovery(messages, primary="primary.txt", backup="backup.txt", answer=None):
    """Check that the missing primary and successful backup appear in order."""
    return recovered(read_results(messages), primary, backup, answer or TASKS["recover"].answer)


def recovered(reads, primary, backup, answer):
    if len(reads) != 2:
        return False
    (first, error), (second, content) = reads
    return (
        first == primary
        and any(
            word in error for word in ("not found", "no such file", "does not exist", "enoent", "missing")
        )
        and second == backup
        and answer.lower() in content
    )


def component_bytes(payload):
    """Compare compact JSON component sizes without storing the underlying text."""
    totals = dict.fromkeys(("system", "tools", "user", "assistant", "tool", "other"), 0)

    def size(value):
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())

    if payload.get("tools"):
        totals["tools"] = size(payload["tools"])
    for message in payload["messages"]:
        role = message.get("role")
        if role == "developer":
            role = "system"
        totals[role if role in totals else "other"] += size(message)
    return totals


class Relay:
    """One trial per listener so timed-out requests cannot count toward later attempts."""

    def __init__(self, endpoint, model, *, recovery_check=None, timeout=WALL_SECONDS):
        self.endpoint = endpoint
        self.model = model
        self.calls = []
        self.recovery_check = recovery_check
        self.timeout = timeout
        self.task_requests = 0
        self.error = None
        self.recovered = False
        self.lock = threading.Lock()

    def prepare(self, payload):
        """Pin inference settings and expose only the native file tools for this comparison."""
        with self.lock:
            if payload.get("model") != self.model:
                self.error = "model_mismatch"
            elif len(self.calls) >= MAX_CALLS:
                self.error = "call_limit"
            if self.error:
                return None
            reads = read_results(payload["messages"])
            if self.recovery_check:
                self.recovered |= recovered(reads, *self.recovery_check)
            tools = payload.get("tools") or []
            allowed = {"read", "read_file", "edit", "edit_file", "get_time"}
            if tools:
                payload["tools"] = [t for t in tools if t["function"]["name"].lower() in allowed]
            payload.pop("max_completion_tokens", None)
            for key in ("top_p", "frequency_penalty", "presence_penalty", "reasoning_effort"):
                payload.pop(key, None)
            payload.update(think=False, temperature=0, max_tokens=MAX_TOKENS)
            if payload.get("stream"):
                payload["stream_options"] = {"include_usage": True}
            names = [t["function"]["name"] for t in payload.get("tools") or []]
            purpose = "auxiliary"
            if names == ["get_time"]:
                purpose = "calibration"
            elif names or any(m["role"] == "tool" for m in payload["messages"]):
                purpose = "first_task" if not self.task_requests else "later_task"
                self.task_requests += 1
            row = {
                "purpose": purpose,
                "component_bytes": component_bytes(payload),
                "read_results": len(reads),
                "repeated_reads": len(reads) - len({name for name, _ in reads}),
                "cached_input": None,
                "finish": None,
                "status": None,
                "usage": None,
                "tools": names,
            }
            self.calls.append(row)
            return row

    def forward(self, handler):
        """Record provider usage independently, including incomplete streams."""
        if handler.path != "/v1/chat/completions":
            handler.send_error(404)
            return
        payload = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
        row = self.prepare(payload)
        if row is None:
            handler.send_error(400)
            return
        try:
            with httpx.stream(
                "POST", self.endpoint + handler.path, json=payload, timeout=self.timeout, trust_env=False
            ) as response:
                row["status"] = response.status_code
                handler.send_response(response.status_code)
                handler.send_header("Content-Type", response.headers.get("content-type", "application/json"))
                handler.end_headers()
                for line in response.iter_lines():
                    data = line.removeprefix("data: ").strip()
                    if data.startswith("{") and response.status_code == 200:
                        event = json.loads(data)
                        usage = event.get("usage")
                        for choice in event.get("choices", []):
                            if reason := choice.get("finish_reason"):
                                row["finish"] = reason
                        if usage and "prompt_tokens" in usage and "completion_tokens" in usage:
                            row["usage"] = [usage["prompt_tokens"], usage["completion_tokens"]]
                            row["cached_input"] = (usage.get("prompt_tokens_details") or {}).get(
                                "cached_tokens"
                            )
                    handler.wfile.write((line + "\n").encode())
                    handler.wfile.flush()
        except (httpx.HTTPError, OSError, ValueError):
            self.error = "provider_interrupted"

    @contextmanager
    def listen(self):
        """Serve the OpenAI chat endpoint for the lifetime of one subprocess."""
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                relay.forward(self)

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}/v1"
            finally:
                server.shutdown()
                thread.join()


def execute(cmd, env, cwd, timeout):
    """Stop the worker group on timeout or keyboard interrupt."""
    with subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    ) as child:
        try:
            stdout, stderr = child.communicate(timeout=timeout)
        except BaseException:
            if os.name == "posix":
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
            else:
                child.kill()
            raise
        return child.returncode, stdout.decode(errors="replace"), stderr.decode(errors="replace")


def trial(harness, task, model, endpoint, root, timeout, *, fixture=None, scoped_prompt=False, grader=None):
    """Run one isolated fixture and separate infrastructure errors from task failures."""
    fixture = fixture or TASKS[task]
    workspace = root / "work"
    workspace.mkdir()
    for name, content in fixture.files.items():
        (workspace / name).write_bytes(content.encode())
    check = None
    if fixture.expect_read_error:
        primary, backup = (
            ("absent.txt", "reserve.txt") if task == "pilot-ops" else ("primary.txt", "backup.txt")
        )
        check = (primary, backup, fixture.answer)
    relay = Relay(endpoint, model, recovery_check=check, timeout=timeout)
    error = None
    observed = {}
    with relay.listen() as url:
        cmd, env = command(harness, root, url, model, task, fixture=fixture)
        if scoped_prompt:
            env["TH_EVIDENCE_SCOPED_PROMPT"] = "1"
        start = time.monotonic()
        try:
            code, stdout, stderr = execute(cmd, env, workspace, timeout)
            if code:
                error = f"exit_{code}"
                print(stderr, file=sys.stderr)  # the reason; not in the results, which hold no paths
            else:
                observed = observe(harness, stdout)
                if not observed.get("finish"):
                    error = "missing_finish"
        except subprocess.TimeoutExpired:
            error = "timeout"
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            error = "invalid_events"
        elapsed = time.monotonic() - start
    if not relay.calls or not any(c["status"] == 200 for c in relay.calls):
        error = error or "no_provider_reply"
    error = relay.error or error
    checks = (grader or grade_fixture)(fixture, observed, workspace)
    # Competitors expose different tool events. Use the same wire evidence for every adapter.
    if fixture.expect_read_error:
        checks["read_recovery"] = relay.recovered
    usage = [c["usage"] for c in relay.calls]
    tokens = [sum(u[i] for u in usage) for i in range(2)] if usage and all(usage) else None
    return {
        "harness": harness,
        "task": task,
        "model": model,
        "passed": not error and all(checks.values()),
        "checks": checks,
        "error": error,
        "seconds": round(elapsed, 3),
        "calls": relay.calls,
        "tokens": tokens,
        **(
            {
                "tinyharness_final_answer_matches": grade_fixture(
                    fixture, {**observed, "answer": observed["final_answer"]}, workspace
                )["answer"]
                if "final_answer" in observed
                else None,
                "tinyharness_meter_matches": observed["meter"] == [len(relay.calls), *tokens]
                if tokens is not None and "meter" in observed
                else None,
                "tinyharness_trace_context_estimates": observed.get("trace_context_estimates", []),
            }
            if harness == "tinyharness"
            else {}
        ),
    }


def save(report, destination):
    """Keep the last complete attempt if a later trial is interrupted."""
    with tempfile.NamedTemporaryFile(dir=destination.parent, mode="w", delete=False) as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    Path(stream.name).replace(destination)


def resume(report, path):
    """Reuse a verified prefix only when the experiment and versions still match."""
    previous = json.loads(path.read_text())
    for key, value in report.items():
        if key == "runs":
            continue
        if previous.get(key) != value or (isinstance(value, dict) and list(previous[key]) != list(value)):
            raise ValueError(f"cannot resume with changed {key}")
    validate(previous, partial=True)
    report["runs"].extend(previous["runs"])


def main():
    """Run the selected matrix, returning nonzero for infrastructure failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--harness", action="append", choices=HARNESSES)
    parser.add_argument("--suite", choices=SUITES, default="smoke")
    parser.add_argument("--task", action="append")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--timeout", type=int, default=WALL_SECONDS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--match", type=Path, help="require provider, models and harness versions from a prior report"
    )
    parser.add_argument("--resume", action="store_true", help="continue a matching partial --out file")
    args = parser.parse_args()
    harnesses = args.harness or HARNESSES
    fixtures = SUITES[args.suite]
    tasks = args.task or list(fixtures)
    if missing := set(tasks) - fixtures.keys():
        parser.error(f"unknown tasks in {args.suite}: {sorted(missing)}")
    if args.repeats < 1 or args.timeout < 1 or not 0 < args.port < 65536:
        parser.error("require positive repeats, timeout and a valid port")
    if any(len(set(items)) != len(items) for items in [harnesses, tasks, args.model]):
        parser.error("duplicate harness, task or model")
    if args.out.exists() and not args.resume:
        parser.error("--out already exists, use a new file or --resume")
    if not args.out.parent.is_dir() or args.out.is_dir():
        parser.error("--out needs a file in an existing directory")
    endpoint = f"http://127.0.0.1:{args.port}"
    versions = {}
    for name in harnesses:
        if name == "tinyharness":
            versions[name] = digest(ROOT)
            continue
        if not shutil.which(name):
            parser.error(f"{name} is missing from PATH")
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = execute([name, "--version"], {"PATH": os.environ["PATH"], "HOME": tmp}, tmp, 30)
            if code or not out.strip():
                parser.error(f"{name} --version failed")
            versions[name] = out.strip().splitlines()[-1]
    with httpx.Client(base_url=endpoint, trust_env=False, timeout=args.timeout) as client:

        def model_digests():
            tags = client.get("/api/tags").raise_for_status().json()["models"]
            return {m["name"]: m["digest"] for m in tags}

        installed = model_digests()
        if missing := set(args.model) - installed.keys():
            parser.error(f"missing Ollama models: {sorted(missing)}")
        runs = []
        plan = list(schedule(harnesses, tasks, args.repeats, args.seed))
        report = {
            "suite": "phase1-compare-v1",
            "runner_sha256": hashlib.sha256(
                b"".join(
                    (Path(__file__).parent / f"phase1_{name}.py").read_bytes()
                    for name in ("compare", "report", "benchmark", "cli")
                )
                + Path(__file__).with_name("phase11_tasks.py").read_bytes()
            ).hexdigest(),
            "models": {m: installed[m] for m in args.model},
            "harnesses": versions,
            "tasks": tasks,
            "repeats": args.repeats,
            "seed": args.seed,
            "ollama": client.get("/api/version").raise_for_status().json()["version"],
            "max_calls": MAX_CALLS,
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "think": False,
            "timeout": args.timeout,
            "expected_runs": len(plan) * len(args.model),
            "runs": runs,
            "fixture_sha256": hashlib.sha256(repr(fixtures).encode()).hexdigest(),
            "fixture_suite": args.suite,
            "domains": {task: getattr(fixtures[task], "domain", "smoke") for task in tasks},
        }
        if args.match:
            reference = json.loads(args.match.read_text())
            for key in (
                "models",
                "harnesses",
                "ollama",
                "max_calls",
                "max_tokens",
                "temperature",
                "think",
                "timeout",
            ):
                if reference.get(key) != report[key]:
                    parser.error(f"comparison settings changed since the reference: {key}")
        if args.resume:
            try:
                resume(report, args.out)
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                parser.error(str(exc))
        for model in args.model:
            completed = sum(row["model"] == model for row in runs)
            if completed == len(plan):
                continue
            client.post(
                "/api/chat",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "think": False,
                    "stream": False,
                    "options": {"num_predict": 8},
                },
            ).raise_for_status()
            for repeat, task, harness in plan[completed:]:
                with tempfile.TemporaryDirectory(prefix="th-compare-") as folder:
                    row = trial(
                        harness,
                        task,
                        model,
                        endpoint,
                        Path(folder).resolve(),
                        args.timeout,
                        fixture=fixtures[task],
                    )
                if model_digests().get(model) != installed[model]:
                    parser.error(f"model changed during the comparison: {model}")
                runs.append({"repeat": repeat, **row})
                report["summary"] = summary(runs)
                save(report, args.out)
                print(model, repeat, task, harness, row["error"] or row["passed"], row["seconds"], flush=True)
    return int(any(r["error"] for r in runs))


if __name__ == "__main__":
    raise SystemExit(main())
