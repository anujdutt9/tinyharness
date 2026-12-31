"""Run fixed, independently graded TinyHarness tasks against two source trees."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from phase1_telemetry import check_telemetry
from tracing import Witness, request

SUITE = "phase1-v1"
MAX_STEPS = 8
WALL_SECONDS = 180


@dataclass(frozen=True)
class Task:
    files: dict[str, str]
    prompt: str
    answer: str
    change: tuple[str, str] | None = None
    expect_read_error: bool = False


TASKS = {
    "lookup": Task(
        {"handover.txt": "East: quartz-74\nWest: iris-31\n"},
        "Read handover.txt. Reply with only the West handover code.",
        "iris-31",
    ),
    "recover": Task(
        {"backup.txt": "Dispatch code: finch-92\n"},
        "Try reading primary.txt first. If it is missing, read backup.txt. Reply with only the dispatch code.",
        "finch-92",
        expect_read_error=True,
    ),
    "edit": Task(
        {"settings.toml": '[worker]\nretries = 2\nregion = "west"\n'},
        'Read settings.toml and change only worker.retries to 5. Then reply with only "updated".',
        "updated",
        ("settings.toml", '[worker]\nretries = 5\nregion = "west"\n'),
    ),
}


def grade(task: Task, observed: dict[str, Any], workspace: Path) -> dict[str, bool]:
    """Grade tool behavior, exact answer, and on-disk state outside the agent."""
    paths = dict(task.files)
    if task.change:
        paths[task.change[0]] = task.change[1]
    return {
        "finished": observed.get("finish") == "stop",
        "answer": observed.get("answer", "").strip() == task.answer,
        "workspace": workspace.is_dir()
        and not workspace.is_symlink()
        and {p.name for p in workspace.iterdir()} == set(paths)
        and all(
            (workspace / name).is_file()
            and not (workspace / name).is_symlink()
            and (workspace / name).stat().st_size == len(text.encode())
            and (workspace / name).read_bytes() == text.encode()
            for name, text in paths.items()
        ),
        "read_recovery": not task.expect_read_error or observed.get("read_outcomes") == [False, True],
    }


async def worker(workspace: Path, url: str, model: str, name: str, prompt: str | None = None) -> None:
    from tinyharness import AssistantText, Session, SessionOptions
    from tinyharness.events import Done, ToolResult

    config = Path(os.environ["TINYHARNESS_HOME"]) / "config.toml"
    config.write_text(
        f"model = {json.dumps('benchmark:' + model)}\nrequest_timeout = 90\n"
        + ("scope_system_prompt = true\n" if os.environ.get("TH_EVIDENCE_SCOPED_PROMPT") else "")
        +
        # Use the normal cold-start calibration so the provider witness counts the probe.
        '[providers.benchmark]\napi = "chat"\n'
        f"base_url = {json.dumps(url)}\n"
    )
    options = SessionOptions(
        config_path=config,
        working_dir=workspace,
        allowed_tools=["Read", "Edit"],
        trust_project=False,
        enable_plugins=False,
        enable_skills=False,
        enable_subagents=False,
        max_steps=MAX_STEPS,
    )
    if "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" in os.environ:

        def fixture_files_present(ctx: Any) -> dict[str, bool]:
            return {
                "fixture_files_present": all((ctx.working_dir / path).is_file() for path in TASKS[name].files)
            }

        options.evaluators = [fixture_files_present]
    observed: dict[str, Any] = {"answer": "", "read_outcomes": [], "tools": []}
    async with Session(options) as session:
        async for event in session.run(prompt if prompt is not None else TASKS[name].prompt):
            match event:
                case AssistantText(text=text):
                    observed["answer"] += text
                case ToolResult(name=tool, is_error=is_error, id=tool_id):
                    observed["tools"].append((tool_id, tool, is_error))
                    if tool == "Read":
                        observed["read_outcomes"].append(not is_error)
                case Done(reason=reason):
                    observed["finish"] = reason
                    observed["turn_id"] = getattr(event, "turn_id", "")
                    observed["trace_id"] = getattr(event, "trace_id", "")
        # Secondary diagnostic only. The primary score still includes all visible text.
        if prompt is not None and observed.get("finish") == "stop":
            last = session.history.messages[-1]
            if last.role == "assistant" and not last.tool_calls:
                observed["final_answer"] = last.content or ""
        meter = session.usage
        observed["meter"] = [meter.calls, meter.total.input + meter.total.cached, meter.total.output]
        rows = [json.loads(line) for line in session.transcript.path.read_text(encoding="utf-8").splitlines()]
        observed["traced_attempts"] = sum(row.get("event") == "model_attempt_end" for row in rows)
        if prompt is not None:
            observed["trace_context_estimates"] = [
                row["context"]
                for row in rows
                if row.get("event") == "model_attempt_start" and isinstance(row.get("context"), dict)
            ]
    print(json.dumps(observed))


class LocalWitness(Witness):
    """Use the same local provider and disable Ollama thinking in both variants."""

    def _model(self, to: Any, body: bytes) -> None:
        if to.path.endswith("/chat/completions"):
            payload = json.loads(body)
            payload["think"] = False
            body = json.dumps(payload).encode()
        super()._model(to, body)


class OpenRouterWitness(Witness):
    """Authenticate at the loopback relay, keeping the API key out of the agent."""

    def _model(self, to: BaseHTTPRequestHandler, body: bytes) -> None:
        to.headers["Authorization"] = f"Bearer {os.environ['OPENROUTER_API_KEY']}"
        if to.path.endswith("/chat/completions"):
            payload = json.loads(body)
            payload["max_tokens"] = min(payload.get("max_tokens") or 1024, 1024)
            body = json.dumps(payload).encode()
        super()._model(to, body)


def run(
    source: Path, witness: Witness, task_name: str, model: str, root: Path, *, telemetry: bool = False
) -> dict[str, Any]:
    """Run the selected checkout in a clean subprocess and grade its artifacts."""
    task = TASKS[task_name]
    workspace = root / "work"
    workspace.mkdir()
    for name, text in task.files.items():
        (workspace / name).write_text(text, newline="\n")
    home = root / "home"
    home.mkdir()
    env = {
        "HOME": str(home),
        "PATH": os.environ["PATH"],
        "TINYHARNESS_HOME": str(home),
        "PYTHONPATH": str(source),
    }
    before = len(witness.replies)
    batch_start = len(witness.batches)
    invalid_start = len(witness.invalid)
    if telemetry:
        env["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = witness.traces_url
        witness.refuse_next = True
    start = time.monotonic()
    observed: dict[str, Any] = {}
    error = None
    try:
        done = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "_worker",
                str(workspace),
                witness.model_url,
                model,
                task_name,
            ],
            cwd=workspace,
            env=env,
            capture_output=True,
            text=True,
            timeout=WALL_SECONDS,
            check=False,
        )
        if done.returncode:
            error = f"worker_exit_{done.returncode}"
            print(done.stderr, file=sys.stderr)
        else:
            observed = json.loads(done.stdout.splitlines()[-1])
    except subprocess.TimeoutExpired:
        error = "timeout"
    elapsed = time.monotonic() - start
    replies = witness.replies[before:]
    # The injected refusal never reaches the provider and carries no usage.
    usage = [row["usage"] for row in replies if not telemetry or row["status"] != 503]
    counts = None
    if usage and all(u and "prompt_tokens" in u and "completion_tokens" in u for u in usage):
        counts = [
            len(usage),
            sum(u["prompt_tokens"] for u in usage),
            sum(u["completion_tokens"] for u in usage),
        ]
    costs = [u.get("cost") for u in usage if u]
    provider_cost = round(sum(costs), 8) if costs and len(costs) == len(usage) and None not in costs else None
    checks = grade(task, observed, workspace)
    result = {
        "task": task_name,
        "model": model,
        "passed": error is None and all(checks.values()),
        "checks": checks,
        "error": error,
        "seconds": round(elapsed, 3),
        "provider_counts": counts,
        "provider_cost_usd": provider_cost,
        "provider_http_statuses": [row["status"] for row in replies],
        "meter_counts": observed.get("meter"),
        "meter_matches_provider": counts is not None and observed.get("meter") == counts,
        "trace_covers_provider": bool(replies) and observed.get("traced_attempts") == len(replies),
        "turn_linked": bool(observed.get("turn_id")),
    }
    if telemetry:
        rows = [
            json.loads(line)
            for path in home.glob("projects/*/sessions/*.jsonl")
            for line in path.read_text().splitlines()
        ]
        spans = [span for batch in witness.batches[batch_start:] for span in batch]
        result["otel_spans"] = len(spans)
        result["telemetry"] = check_telemetry(
            observed,
            rows,
            replies,
            spans,
            witness.invalid[invalid_start:],
            [task.prompt[:35], task.answer],
        )
    return result


def digest(source: Path) -> str:
    """Identify the Python runtime independently of its checkout path."""
    fingerprint = hashlib.sha256()
    for path in sorted((source / "tinyharness").rglob("*.py")):
        fingerprint.update(path.relative_to(source).as_posix().encode())
        fingerprint.update(path.read_bytes())
    return fingerprint.hexdigest()


def save(args: argparse.Namespace, models: dict[str, str], sources: dict[str, str], runs: list[dict]) -> None:
    summary = []
    for model in models:
        for variant in sources:
            sample = [r for r in runs if (r["model"], r["variant"]) == (model, variant)]
            if sample:
                summary.append(
                    {
                        "model": model,
                        "variant": variant,
                        "runs": len(sample),
                        **{
                            key: sum(r[key] for r in sample)
                            for key in (
                                "passed",
                                "meter_matches_provider",
                                "trace_covers_provider",
                                "turn_linked",
                            )
                        },
                        "median_seconds": round(statistics.median(r["seconds"] for r in sample), 3),
                    }
                )
    results = {
        "suite": SUITE,
        "expected_runs": len(args.task) * args.repeats * len(models) * len(sources),
        "models": models,
        "source_sha256": sources,
        "tasks": args.task,
        "repeats": args.repeats,
        "provider": "openrouter" if args.openrouter else "ollama",
        "thinking": "provider_default" if args.openrouter else False,
        "hosted_max_output_tokens": 1024 if args.openrouter else None,
        "telemetry": args.verify_telemetry,
        "max_steps": MAX_STEPS,
        "wall_seconds": WALL_SECONDS,
        "summary": summary,
        "runs": runs,
    }
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(results, indent=2) + "\n")
    temp.replace(args.out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, default=Path.cwd())
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--task", action="append", choices=TASKS)
    parser.add_argument("--repeats", type=int, default=2)
    endpoints = parser.add_mutually_exclusive_group()
    endpoints.add_argument("--ollama", default="http://127.0.0.1:11434")
    endpoints.add_argument(
        "--openrouter", action="store_true", help="use OPENROUTER_API_KEY for billed trials"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--verify-telemetry", action="store_true", help="inject a 503 and verify collected OTLP"
    )
    args = parser.parse_args()
    server = urlsplit(args.ollama)
    if server.scheme != "http" or server.hostname != "127.0.0.1" or server.path not in ("", "/"):
        parser.error("--ollama must be a local Ollama HTTP base URL on 127.0.0.1")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.task = args.task or list(TASKS)
    sources = {"before": args.before.resolve(), "after": args.after.resolve()}
    for source in sources.values():
        if not (source / "tinyharness" / "session.py").is_file():
            parser.error("each checkout must contain tinyharness/session.py")
    witness: Witness
    if args.openrouter:
        if not os.environ.get("OPENROUTER_API_KEY"):
            parser.error("--openrouter requires OPENROUTER_API_KEY")
        models = dict.fromkeys(args.model, "hosted")
        witness = OpenRouterWitness("https://openrouter.ai/api/v1", "")
    else:
        _, tags = request(args.ollama.rstrip("/") + "/api/tags")
        available = {m["name"]: m["digest"] for m in json.loads(tags)["models"]}
        if missing := set(args.model) - available.keys():
            parser.error(f"models must already be installed in Ollama: {sorted(missing)}")
        models = {name: available[name] for name in args.model}
        witness = LocalWitness(args.ollama.rstrip("/") + "/v1", "")
    fingerprints = {name: digest(source) for name, source in sources.items()}
    runs: list[dict] = []
    for model in models:
        if not args.openrouter:
            status, _ = request(
                args.ollama.rstrip("/") + "/api/chat",
                json.dumps(
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": "Say OK."}],
                        "think": False,
                        "stream": False,
                        "options": {"num_predict": 8},
                    }
                ).encode(),
            )
            if status != 200:
                parser.error(f"warmup for {model} failed with HTTP {status}")
        for repeat in range(args.repeats):
            for index, task in enumerate(args.task):
                order = ("before", "after") if (repeat + index) % 2 == 0 else ("after", "before")
                for variant in order:
                    with tempfile.TemporaryDirectory(prefix="th-benchmark-") as folder:
                        row = run(
                            sources[variant],
                            witness,
                            task,
                            model,
                            Path(folder).resolve(),
                            telemetry=args.verify_telemetry,
                        )
                    runs.append({"variant": variant, "repeat": repeat + 1, **row})
                    save(args, models, fingerprints, runs)
                    print(json.dumps(runs[-1]), flush=True)
    return int(
        any(
            row["error"] or (row["variant"] == "after" and not all(row.get("telemetry", {}).values()))
            for row in runs
        )
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        asyncio.run(worker(Path(sys.argv[2]), *sys.argv[3:]))
    else:
        raise SystemExit(main())
