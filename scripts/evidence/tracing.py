"""Prove trace export on a real model, checked against the model server's own numbers.

A recorder sits between tinyharness and an OpenAI-compatible server and keeps the token
usage of every reply. A collector receives the exported spans. The two are compared, so
nothing tinyharness says about itself is taken on trust.

    uv run --with opentelemetry-proto python scripts/evidence/tracing.py \\
        --base-url http://127.0.0.1:11434/v1 --model qwen3.5:9b --runs 3

With `--provider openrouter` instead of `--base-url`, it runs a hosted model with your own key
(this costs money) and compares the trace's cost with what OpenRouter says it charged.

`--mlflow http://127.0.0.1:5600` also sends the spans to a running MLflow server and checks
what it stored. Results go to docs/evidence/tracing.json: counts and timings, no content.
Exits 1 if any check fails.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

RESULT = Path(__file__).resolve().parents[2] / "docs" / "evidence" / "tracing.json"
SECRET = "purple-walrus"
PRICE = {"input": 2.0, "output": 10.0, "cached": 0.5}  # test prices, dollars per million tokens
TASK = (
    "Do these in order. 1. Read the file missing.py; it does not exist, so just note the error. "
    "2. Fix the bug in calc.py with Edit. 3. Run `python3 test_calc.py`. "
    "4. Use the Agent tool to have a subagent find the launch codename in the notes folder. "
    "Then answer in one line with the codename."
)


def request(url: str, body: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    try:
        call = urllib.request.Request(url, body, {"Content-Type": "application/json", **(headers or {})})
        with urllib.request.urlopen(call, timeout=600) as reply:
            return reply.status, reply.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def passed_on(headers: Any) -> dict[str, str]:
    """The harness's own request headers, minus the ones that belong to this connection."""
    ours = {"host", "content-length", "accept-encoding", "connection"}
    return {name: value for name, value in headers.items() if name.lower() not in ours}


class Witness:
    """The recorder and the collector: what really crossed the wire."""

    def __init__(self, base_url: str, mlflow: str) -> None:
        self.base_url, self.mlflow = base_url.rstrip("/"), mlflow.rstrip("/")
        self.replies: list[dict[str, Any]] = []
        self.batches: list[list[dict[str, Any]]] = []
        self.invalid: list[str] = []
        self.stored = 0
        self.refuse_next = False
        self.canned = False
        self.authorization = ""  # kept in memory only, to look up charges and check it never leaks
        self.experiment = ""
        self.model_url = self._serve(self._model) + "/v1"
        self.traces_url = self._serve(self._traces) + "/v1/traces"

    def _serve(self, handle: Callable[[BaseHTTPRequestHandler, bytes], None]) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                handle(self, self.rfile.read(int(self.headers.get("Content-Length") or 0)))

            do_GET = do_POST

            def log_message(self, *_: object) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_port}"

    @staticmethod
    def _answer(to: BaseHTTPRequestHandler, code: int, body: bytes) -> None:
        to.send_response(code)
        to.send_header("Content-Type", "application/json")
        to.send_header("Content-Length", str(len(body)))
        to.end_headers()
        to.wfile.write(body)

    def _model(self, to: BaseHTTPRequestHandler, body: bytes) -> None:
        url = self.base_url + to.path.removeprefix("/v1")
        if not to.path.endswith("/chat/completions"):
            self._answer(to, *request(url, body or None, passed_on(to.headers)))
            return
        self.authorization = to.headers.get("Authorization") or ""
        if self.canned:  # an instant model: a Read, then an answer once the result is in
            self._answer(to, 200, canned_reply(json.loads(body)))
            return
        if self.refuse_next:  # one real HTTP failure, so the harness has to retry
            self.refuse_next = False
            self.replies.append({"status": 503, "id": "", "usage": None})
            self._answer(to, 503, b'{"error": {"message": "busy"}}')
            return
        row: dict[str, Any] = {"status": 200, "id": "", "usage": None}
        call = urllib.request.Request(url, body, passed_on(to.headers))
        try:
            reply = urllib.request.urlopen(call, timeout=600)
        except urllib.error.HTTPError as e:
            self.replies.append({**row, "status": e.code})
            self._answer(to, e.code, e.read())
            return
        with reply:
            to.send_response(reply.status)
            to.send_header("Content-Type", reply.headers.get("Content-Type", "text/event-stream"))
            to.end_headers()
            for line in reply:
                if line.startswith(b"data: {"):
                    event = json.loads(line[6:])
                    row["id"], row["usage"] = event.get("id") or row["id"], event.get("usage") or row["usage"]
                if line.startswith(b"data: [DONE]"):  # recorded before the harness can move on
                    self.replies.append(row)
                try:
                    to.wfile.write(line)
                    to.wfile.flush()
                except OSError:  # the harness hung up; the provider may still charge for it
                    if row not in self.replies:
                        self.replies.append(row)
                    return

    def charged(self, reply_id: str) -> float | None:
        """What OpenRouter billed for one reply, from its records rather than from the reply."""
        for _ in range(90):  # the record appears seconds after the reply, or minutes on a slow day
            code, body = request(
                f"{self.base_url}/generation?id={reply_id}", headers={"Authorization": self.authorization}
            )
            if code == 200:
                return float(json.loads(body)["data"]["total_cost"])
            time.sleep(2)
        return None

    def _traces(self, to: BaseHTTPRequestHandler, body: bytes) -> None:
        if self.canned:  # timing: don't charge the checks to the exporter
            self._answer(to, 200, b"{}")
            return
        if problem := schema_problem(body):
            self.invalid.append(problem)
        self.batches.append(json.loads(body)["resourceSpans"][0]["scopeSpans"][0]["spans"])
        if self.mlflow:
            code, _ = request(self.mlflow + "/v1/traces", body, {"x-mlflow-experiment-id": self.experiment})
            self.stored += code == 200
        self._answer(to, 200, b"{}")


def canned_reply(asked: dict[str, Any]) -> bytes:
    delta: dict[str, Any] = {"content": "Done."}
    if asked.get("tools") and asked["messages"][-1]["role"] != "tool":
        names = [tool["function"]["name"] for tool in asked["tools"]]
        call = {"name": "Read" if "Read" in names else names[0], "arguments": '{"path": "calc.py"}'}
        delta = {"tool_calls": [{"index": 0, "id": f"c{time.time_ns()}", "function": call}]}
    finish = "tool_calls" if "tool_calls" in delta else "stop"
    usage = {"prompt_tokens": 100, "completion_tokens": 5}
    events = [{"choices": [{"delta": delta, "finish_reason": finish}]}, {"choices": [], "usage": usage}]
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode() + b"data: [DONE]\n\n"


def schema_problem(body: bytes) -> str:
    """Parse with OpenTelemetry's own schema, which rejects unknown or mistyped fields."""
    try:
        from google.protobuf import json_format
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    except ImportError:
        return "opentelemetry-proto is not installed: run with `uv run --with opentelemetry-proto`"
    data = json.loads(body)
    try:
        for span in data["resourceSpans"][0]["scopeSpans"][0]["spans"]:
            for key in ("traceId", "spanId", "parentSpanId"):
                if key in span:  # hex in OTLP's JSON, base64 in protobuf's
                    span[key] = base64.b64encode(bytes.fromhex(span[key])).decode()
        json_format.Parse(json.dumps(data), ExportTraceServiceRequest())
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return ""


def facts(span: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in span["attributes"]:
        kind, value = next(iter(item["value"].items()))
        out[item["key"]] = int(value) if kind == "intValue" else value
    return out


def project(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (folder / "test_calc.py").write_text("from calc import add\n\nassert add(2, 3) == 5\nprint('ok')\n")
    (folder / "notes").mkdir()
    (folder / "notes" / "launch.md").write_text(f"The launch codename is {SECRET}.\n")
    return folder


async def one_run(work: Path, witness: Witness, reports: Path | None = None) -> dict[str, Any]:
    """Run the task once and compare the spans with the recorded replies."""
    from tinyharness import Session, SessionOptions

    def tests_pass(ctx: Any) -> dict[str, bool]:
        done = subprocess.run([sys.executable, "test_calc.py"], cwd=ctx.working_dir, capture_output=True)
        return {"passed": done.returncode == 0}

    witness.replies.clear()
    witness.batches.clear()
    witness.invalid.clear()
    witness.stored = 0
    if witness.mlflow:
        name = json.dumps({"name": f"tracing-evidence-{time.time_ns()}"}).encode()
        _, made = request(witness.mlflow + "/api/2.0/mlflow/experiments/create", name)
        witness.experiment = json.loads(made)["experiment_id"]
    witness.refuse_next = True
    options = SessionOptions(
        working_dir=project(work), permission_mode="default", evaluators=[tests_pass], max_steps=25
    )
    started = time.monotonic()
    async with Session(options) as session:
        async for _ in session.run(TASK):
            pass
        log = Path(str(session.transcript.path))
    seconds = time.monotonic() - started

    files = [log, *log.parent.with_name("sidechains").glob("*.jsonl")]
    records = [json.loads(line) for file in files for line in file.read_text().splitlines()]
    count = lambda event: sum(r["event"] == event for r in records)  # noqa: E731
    spans = [span for batch in witness.batches for span in batch]
    named = lambda name: [s for s in spans if s["name"].split(" ")[0] == name]  # noqa: E731
    replies = [r for r in witness.replies if r["usage"]]
    calls = {facts(s).get("gen_ai.response.id"): facts(s) for s in named("chat")}

    wrong, cost = 0, 0.0
    for reply in replies:
        usage, span = reply["usage"], calls.get(reply["id"], {})
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        want = (usage["prompt_tokens"], cached, usage["completion_tokens"])
        keys = ("input_tokens", "cache_read.input_tokens", "output_tokens")
        wrong += tuple(span.get(f"gen_ai.usage.{key}") for key in keys) != want
        if "cost" in usage:
            cost += usage["cost"]
            continue
        fresh = want[0] - (cached or 0)
        cost += (fresh * PRICE["input"] + (cached or 0) * PRICE["cached"] + want[2] * PRICE["output"]) / 1e6
    everything = [facts(s) for s in spans]
    total = lambda key: sum(f.get(key, 0) for f in everything)  # noqa: E731
    ids = {s["spanId"] for s in spans}
    failed = [f for s, f in zip(spans, everything, strict=True) if s.get("status", {}).get("code") == 2]
    ran = [f for f in map(facts, named("execute_tool")) if f.get("tinyharness.status") != "rejected"]
    under = {s["spanId"]: s["name"] for s in spans}
    children = [s for s in named("invoke_agent") if "parentSpanId" in s]

    def identifiers(event: str, field: str) -> list[str]:
        return sorted(r[field] for r in records if r["event"] == event)

    starts = identifiers("model_call_start", "model_call")
    attempts = identifiers("model_attempt_start", "attempt")
    meter = session.usage
    checks = {
        "one end per logical call": starts == identifiers("model_call_end", "model_call")
        and len(starts) == len(set(starts)),
        "one end per attempt": attempts == identifiers("model_attempt_end", "attempt")
        and len(attempts) == len(set(attempts)),
        "one usage record per call": starts == identifiers("usage", "model_call"),
        "meter matches provider calls": meter.calls == len(replies),
        "meter matches provider tokens": (meter.total.input + meter.total.cached, meter.total.output)
        == (
            sum(r["usage"]["prompt_tokens"] for r in replies),
            sum(r["usage"]["completion_tokens"] for r in replies),
        ),
        "meter matches expected cost": meter.cost is not None and abs(meter.cost - cost) < 1e-9,
        "every batch is valid OTLP": not witness.invalid,
        "every span sent once": len(ids) == len(spans),
        "no span is missing its parent": all(s.get("parentSpanId", s["spanId"]) in ids for s in spans),
        "every model reply has its span": len(replies) == len(named("chat")) > 0
        and all(r["id"] in calls for r in replies),
        "token counts match on every call": wrong == 0,
        "adding up the whole trace gives the real totals": (
            total("gen_ai.usage.input_tokens") == sum(r["usage"]["prompt_tokens"] for r in replies)
            and total("gen_ai.usage.output_tokens") == sum(r["usage"]["completion_tokens"] for r in replies)
        ),
        "cost matches": abs(total("gen_ai.usage.cost") - cost) < 1e-9,
        "every HTTP request has its span": sum(s["name"].startswith("tinyharness.attempt ") for s in spans)
        == len(witness.replies),
        "the refused request is marked 503": any(f.get("error.type") == "503" for f in failed),
        "every tool that ran has its span": len(ran) == count("tool_start") > 0,
        "the failed read is marked as an error": any(f.get("gen_ai.tool.name") == "Read" for f in failed),
        "the subagent sits under its Agent call": bool(children)
        and all(under.get(s["parentSpanId"]) == "execute_tool Agent" for s in children),
        "the evaluator's result is there": len(named("tinyharness.evaluation")) == 1,
        "no file text, codename or task text was exported": not any(
            text in json.dumps(witness.batches) for text in (SECRET, "return a", "missing.py", TASK[:40])
        ),
    }
    billed = None
    if any("cost" in reply["usage"] for reply in replies):
        with ThreadPoolExecutor(4) as pool:
            charges = list(pool.map(witness.charged, [reply["id"] for reply in replies]))
        billed = sum(c for c in charges if c is not None) if None not in charges else None
        checks["cost matches the provider's billing record"] = (
            billed is not None and abs(total("gen_ai.usage.cost") - billed) < 1e-8
        )
    key = witness.authorization.removeprefix("Bearer ")
    if key:
        checks["the API key was not exported or logged"] = not any(
            key in text for text in (json.dumps(witness.batches), json.dumps(records))
        )
    if witness.mlflow:
        trace = f"tr-{spans[0]['traceId']}"
        _, info = request(f"{witness.mlflow}/ajax-api/3.0/mlflow/traces/{trace}")
        _, data = request(f"{witness.mlflow}/ajax-api/3.0/mlflow/get-trace-artifact?request_id={trace}")
        usage = json.loads(
            json.loads(info)["trace"]["trace_info"]["trace_metadata"]["mlflow.trace.tokenUsage"]
        )
        checks["MLflow accepted every batch"] = witness.stored == len(witness.batches)
        checks["MLflow stored every span"] = len(json.loads(data)["spans"]) == len(spans)
        checks["MLflow's own totals match"] = (usage["input_tokens"], usage["output_tokens"]) == (
            sum(r["usage"]["prompt_tokens"] for r in replies),
            sum(r["usage"]["completion_tokens"] for r in replies),
        )
    if reports is not None and spans:
        from tinyharness.cli.trace import read_trace, render_trace

        reports.mkdir(parents=True, exist_ok=True)
        stem = spans[0]["traceId"]
        (reports / f"{stem}.html").write_text(render_trace(read_trace(log), "Local coding task"))
        (reports / f"{stem}.json").write_text(json.dumps(spans, indent=2))
    solved = subprocess.run([sys.executable, "test_calc.py"], cwd=work, capture_output=True).returncode == 0
    return {
        "seconds": round(seconds, 1),
        "task_solved": solved,
        "spans": len(spans),
        "batches": len(witness.batches),
        "model_calls": len(replies),
        "meter": {
            "calls": meter.calls,
            "input": meter.total.input + meter.total.cached,
            "output": meter.total.output,
            "cost": meter.cost,
        },
        **({"experiment": witness.experiment, "trace_id": trace} if witness.mlflow else {}),
        "http_requests": len(witness.replies),
        "tools_run": len(ran),
        "input_tokens": {
            "server": sum(r["usage"]["prompt_tokens"] for r in replies),
            "trace": total("gen_ai.usage.input_tokens"),
        },
        "output_tokens": {
            "server": sum(r["usage"]["completion_tokens"] for r in replies),
            "trace": total("gen_ai.usage.output_tokens"),
        },
        "cost": {
            "expected": round(cost, 6),
            "trace": round(total("gen_ai.usage.cost"), 6),
            "billed": None if billed is None else round(billed, 6),
        },
        "checks": checks,
        "invalid": witness.invalid[:3],
    }


def killed_run(work: Path, witness: Witness) -> dict[str, Any]:
    """SIGKILL the CLI while a tool is running; what had arrived by then?"""
    work.mkdir(parents=True)
    witness.batches.clear()
    prompt = "Run exactly `sleep 45` with Bash (foreground, timeout 60 seconds)."
    command = [sys.executable, "-c", "from tinyharness.cli import main; main()", "-p", prompt]
    key = witness.authorization.removeprefix("Bearer ")  # it runs outside the repo, away from .env
    env = {**os.environ, **({"OPENROUTER_API_KEY": key} if key else {})}
    process = subprocess.Popen(
        command, cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    deadline, started = time.monotonic() + 240, False
    logs = Path(os.environ["TINYHARNESS_HOME"]) / "projects"
    while time.monotonic() < deadline and process.poll() is None and not started:
        time.sleep(0.3)
        started = any(
            '"event": "tool_start"' in f.read_text() for f in logs.glob("killed-*/sessions/*.jsonl")
        )
    time.sleep(7)
    process.send_signal(signal.SIGKILL)
    process.wait()
    names = [span["name"] for batch in witness.batches for span in batch]
    return {
        "tool_was_running": started,
        "spans_received_before_kill": len(names),
        "names": sorted(set(names)),
    }


async def overhead(work: Path, witness: Witness, turns: int = 40) -> dict[str, Any]:
    """Time per turn (two model calls, one Read) with an instant model, so what is left is the
    harness, the local HTTP calls and, with export on, sending the spans."""
    from tinyharness import Session, SessionOptions

    async def median(label: str) -> float:
        times = []
        async with Session(SessionOptions(working_dir=project(work / label))) as session:
            for number in range(turns + 1):
                started = time.perf_counter()
                async for _ in session.run("go"):
                    pass
                if number:  # the first also finds out how the model calls tools
                    times.append((time.perf_counter() - started) * 1000)
        return round(statistics.median(times), 2)

    witness.canned = True
    endpoint = os.environ.pop("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    off = await median("off")
    os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = endpoint
    mlflow, witness.mlflow = witness.mlflow, ""
    on = await median("on")
    witness.mlflow, witness.canned = mlflow, False
    return {"turns_each": turns, "median_ms_off": off, "median_ms_on": on, "added_ms": round(on - off, 2)}


async def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    server = parser.add_mutually_exclusive_group(required=True)
    server.add_argument("--base-url", help="an OpenAI-compatible server that needs no key")
    server.add_argument("--provider", choices=["openrouter"], help="a hosted provider, with your own key")
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--mlflow", default="")
    parser.add_argument("--reports", type=Path, help="save the local HTML and OTLP spans by trace ID")
    parser.add_argument("--skip-overhead", action="store_true", help="when something else is running")
    parser.add_argument("--out", type=Path, default=RESULT)
    args = parser.parse_args()
    from tinyharness.llm.providers import load_catalog

    base_url = args.base_url or load_catalog()[args.provider].base_url
    witness = Witness(base_url, args.mlflow)
    with tempfile.TemporaryDirectory(prefix="tracing-evidence-", ignore_cleanup_errors=True) as folder:
        root = Path(folder).resolve()
        (root / "home").mkdir()
        os.environ["TINYHARNESS_HOME"] = str(root / "home")
        os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = witness.traces_url
        os.environ.pop("TINYHARNESS_TRACE_CONTENT", None)
        prices = ", ".join(f"{key} = {value}" for key, value in PRICE.items())
        if args.provider:
            setup = f'[providers.{args.provider}]\nbase_url = "{witness.model_url}"\n'
        else:
            setup = (
                f'[providers.evidence]\napi = "chat"\nbase_url = "{witness.model_url}"\n'
                f'[pricing]\n"{args.model}" = {{ {prices} }}\n'
            )
        (root / "home" / "config.toml").write_text(
            f'model = "{args.provider or "evidence"}:{args.model}"\n'
            f'[extensions]\nenabled = ["agents"]\n{setup}'
        )
        cost = None if args.skip_overhead else await overhead(root / "overhead", witness)
        print("overhead:", cost, flush=True)
        runs = []
        for number in range(args.runs):
            runs.append(await one_run(root / f"run{number}", witness, args.reports))
            missed = [name for name, passed in runs[-1]["checks"].items() if not passed]
            print(
                f"run {number + 1}: {runs[-1]['spans']} spans, {'FAILED ' + str(missed) if missed else 'all checks passed'}",
                flush=True,
            )
        killed = killed_run(root / "killed", witness)
        print("killed run:", killed, flush=True)

    from tinyharness import __version__

    ok = all(all(run["checks"].values()) for run in runs) and killed["spans_received_before_kill"] > 0
    result = {
        "date": datetime.now(UTC).date().isoformat(),
        "tinyharness": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "model": args.model,
        "server": args.provider or "local",
        "mlflow": bool(args.mlflow),
        "passed": ok,
        "test_prices_per_million_tokens": None if args.provider else PRICE,
        "runs": runs,
        "killed_run": killed,
        "overhead": cost,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASSED" if ok else "FAILED", "->", args.out.name)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
