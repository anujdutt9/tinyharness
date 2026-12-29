"""Compare a source tree on a fixed two-call turn and manual compaction.

Run once per checkout with its path as the first argument. No provider, billing or keys.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from tracing import Witness, canned_reply, project


class Fixture(Witness):
    """Serve deterministic chat replies and count requests independently of the harness."""

    calls = 0
    exports = 0

    def _traces(self, to: BaseHTTPRequestHandler, body: bytes) -> None:
        self.exports += 1
        super()._traces(to, body)

    def _model(self, to: BaseHTTPRequestHandler, body: bytes) -> None:
        if not to.path.endswith("/chat/completions"):
            self._answer(to, 200, b'{"data":[]}')
            return
        self.calls += 1
        self._answer(to, 200, canned_reply(json.loads(body)))


async def measure(root: Path, turns: int, export: bool, html: Path | None) -> dict:
    """Exclude one warm-up turn, including any first-use calibration."""
    from tinyharness import Session, SessionOptions

    fixture = Fixture("", "")
    fixture.canned = True
    home = root / "home"
    home.mkdir()
    os.environ["TINYHARNESS_HOME"] = str(home)
    if export:
        os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = fixture.traces_url
    (home / "config.toml").write_text(
        'model = "fixture:local"\n[providers.fixture]\napi = "chat"\n'
        f'base_url = "{fixture.model_url}"\ntool_calls = "native"\n'
    )
    times = []
    async with Session(SessionOptions(working_dir=project(root / "work"))) as session:
        for i in range(turns + 1):
            if i == 1:
                warmup = fixture.calls
                previous = session.usage.calls
            start = time.perf_counter()
            async for _ in session.run("go"):
                pass
            if i:
                times.append((time.perf_counter() - start) * 1000)
        calls = fixture.calls
        meter = session.usage.calls
        before = session.usage.total.tokens
        changed = await session.compact()
        rows = [json.loads(line) for line in session.transcript.path.read_text().splitlines()]
        if html:
            from tinyharness.cli.trace import read_trace, render_trace

            html.write_text(render_trace(read_trace(session.transcript.path), "Synthetic accounting check"))
        compact = [r for r in rows if r.get("call_kind") == "compaction"]
        return {
            "export": export,
            "export_batches_including_warmup": fixture.exports,
            "turns": turns,
            "median_ms": round(statistics.median(times), 3),
            "requests": calls - warmup,
            "meter_calls": meter - previous,
            "manual_compaction": changed,
            "summary_requests": fixture.calls - calls,
            "summary_meter_calls": session.usage.calls - meter,
            "summary_tokens": session.usage.total.tokens - before,
            "summary_attempts": sum(r["event"] == "model_attempt_end" for r in compact),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--turns", type=int, default=40)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--html", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    if args.turns < 1 or not (source / "tinyharness" / "session.py").is_file():
        parser.error("choose a TinyHarness checkout and at least one turn")
    sys.path.insert(0, str(source))
    for key in list(os.environ):
        if key.startswith(("OTEL_", "TINYHARNESS_")):
            del os.environ[key]
    with tempfile.TemporaryDirectory() as directory:
        result = asyncio.run(measure(Path(directory), args.turns, args.export, args.html))
    digest = hashlib.sha256()
    for path in sorted((source / "tinyharness").rglob("*.py")):
        digest.update(str(path.relative_to(source)).encode())
        digest.update(path.read_bytes())
    result["python_source_sha256"] = digest.hexdigest()
    result["passed"] = (
        result["requests"] == result["meter_calls"] == args.turns * 2
        and (result["export_batches_including_warmup"] > 0) == args.export
        and result["manual_compaction"]
        and result["summary_requests"] == result["summary_attempts"] == result["summary_meter_calls"] == 1
        and result["summary_tokens"] == 105
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
