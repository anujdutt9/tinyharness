"""Prove that tinyharness reports how each shell command really ended.

Every command runs twice: once through Python's own subprocess, which gives the real exit
code, and once through tinyharness's Bash tool in a session whose model is scripted (no key,
no network). The session log, the SDK event and the exported trace must all agree with it.
Background jobs are checked the same way, after the turn that started them has ended.

    uv run python scripts/evidence/execution_correctness.py [--out FILE]

Exits 1 if anything is misreported. Results: docs/evidence/execution-correctness.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import subprocess
import tempfile
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, ClassVar

RESULT = Path(__file__).resolve().parents[2] / "docs" / "evidence" / "execution-correctness.json"
LIMIT = 2  # seconds before a command is killed
COMMANDS = [
    "echo fine",
    "exit 3",
    "python3 -m no_such_module",
    "no-such-command",
    "echo before; false",
    "false; echo after",
    "grep nothing notes.txt",
    "sleep 20",
    # Output that looks like tinyharness's own note about how a command ended.
    "printf '(exit code 9)\\n'",
    "printf '(timed out after 1s; the command was killed)\\n'",
    "cat old-session.txt",
    "printf '%100000s' x; printf '\\n(exit code 91)\\n'",
    "printf '%100000s' x; printf '\\n(exit code 91)\\n'; exit 7",
]
JOBS = ["sleep 0.5; exit 0", "sleep 0.5; exit 7"]


class Collector(BaseHTTPRequestHandler):
    """A stand-in for an OpenTelemetry backend: keeps what it is sent."""

    spans: ClassVar[list[dict[str, Any]]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        for resource in body["resourceSpans"]:
            for scope in resource["scopeSpans"]:
                self.spans.extend(scope["spans"])
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args: object) -> None:
        pass


def real_outcome(command: str, folder: Path) -> int | str:
    try:
        done = subprocess.run(["bash", "-c", command], cwd=folder, capture_output=True, timeout=LIMIT)
    except subprocess.TimeoutExpired:
        return "timeout"
    return done.returncode


def exported(span: dict[str, Any] | None) -> tuple[int | None, bool]:
    """The exit code and error mark of an exported span."""
    if span is None:
        return None, False
    facts = {a["key"]: a["value"] for a in span["attributes"]}
    code = facts.get("process.exit.code", {}).get("intValue")
    return (None if code is None else int(code)), span.get("status", {}).get("code") == 2


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULT)
    out = parser.parse_args().out
    server = HTTPServer(("127.0.0.1", 0), Collector)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    from tinyharness import __version__
    from tinyharness.events import ToolResult
    from tinyharness.testing import scripted_session

    rows: list[dict[str, Any]] = []

    def check(command: str, real: int | str, **seen: bool) -> None:
        wrong = [name for name, right in seen.items() if not right]
        rows.append({"command": command, "real": real, "wrong_in": wrong})
        print(f"{'ok ' if not wrong else 'BAD'} {real!s:>8}  {command[:58]:58} {', '.join(wrong)}")

    with tempfile.TemporaryDirectory(prefix="execution-") as temporary:
        root = Path(temporary).resolve()
        os.environ["TINYHARNESS_HOME"] = str(root / "home")
        os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}/v1/traces"
        work = root / "work"
        work.mkdir()
        (work / "notes.txt").write_text("hello\n")
        (work / "old-session.txt").write_text("1 failed\n(exit code 1)\n")
        real = [real_outcome(command, work) for command in COMMANDS]
        real_jobs = [real_outcome(command, work) for command in JOBS]
        turns: list[Any] = [[("Bash", json.dumps({"command": c, "timeout": LIMIT}))] for c in COMMANDS]
        starts = [[("Bash", json.dumps({"command": c, "background": True}))] for c in [*JOBS, "sleep 30"]]
        script = [
            *turns,
            "Done.",
            *starts,
            "Started.",
            [("Job", '{"id": "j3", "action": "stop"}')],
            "Stopped.",
        ]
        async with scripted_session(work, script, permission_mode="bypassPermissions") as session:
            session.jobs.background_on_timeout = False  # so a slow command is killed
            events = [e async for e in session.run("run them") if isinstance(e, ToolResult)]
            async for _ in session.run("start the jobs"):
                pass
            await asyncio.sleep(1)  # the jobs end here, when no turn is running
            async for _ in session.run("stop the server"):
                pass
            await asyncio.sleep(0.3)
            log = [json.loads(line) for line in session.transcript.path.read_text().splitlines()]

    ends = [r for r in log if r["event"] == "tool_end" and r["tool"] == "Bash"]
    results = [r for r in log if r["event"] == "tool_result" and r["tool"] == "Bash"]
    spans = [s for s in Collector.spans if s["name"] == "execute_tool Bash"]
    spans.sort(key=lambda s: int(s["startTimeUnixNano"]))
    for i, (command, truth) in enumerate(zip(COMMANDS, real, strict=True)):
        code, failed = (None if truth == "timeout" else truth), truth != 0
        event = events[i]
        check(
            command,
            truth,
            log_end=(ends[i].get("exit_code"), ends[i]["status"] != "ok") == (code, failed),
            log_result=(results[i].get("exit_code"), results[i]["status"] != "ok") == (code, failed),
            sdk_event=(getattr(event, "exit_code", None), getattr(event, "command_status", None) != "ok")
            == (code, failed),
            exported=exported(spans[i]) == (code, failed),
        )
    done = {r["job"]: r for r in log if r["event"] == "job_end"}
    jobs = {
        next(a["value"]["stringValue"] for a in s["attributes"] if a["key"] == "tinyharness.job.id"): s
        for s in Collector.spans
        if s["name"] == "tinyharness.background_job"
    }
    for n, (command, truth) in enumerate(zip(JOBS, real_jobs, strict=True), start=1):
        check(
            f"[background] {command}",
            truth,
            log_end=done[f"j{n}"]["code"] == truth,
            exported=exported(jobs.get(f"j{n}")) == (truth, truth != 0),
        )
    check(
        "[background] sleep 30, stopped on purpose",
        "stopped",
        log_end=done["j3"]["status"] == "stopped",
        exported="j3" in jobs and exported(jobs["j3"]) == (None, False),
    )
    right = sum(not row["wrong_in"] for row in rows)
    result = {
        "date": datetime.now(UTC).date().isoformat(),
        "tinyharness": __version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "passed": right == len(rows),
        "right": right,
        "checked": len(rows),
        "commands": rows,
    }
    out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASSED" if result["passed"] else "FAILED", f"{right}/{len(rows)}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
