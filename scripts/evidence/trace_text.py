"""Prove that a tracing tool gets the text of a run when allowed, and none when not.

    uv run --env-file .env python scripts/evidence/trace_text.py --mlflow http://127.0.0.1:5600

Needs OPENROUTER_API_KEY and a running MLflow server; costs well under a cent.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

RESULT = Path(__file__).resolve().parents[2] / "docs" / "evidence" / "trace-text.json"
FACT = "The basket holds three plums and a pear."
TASK = "Read basket.txt, then run 'ls missing.txt' with Bash. Then tell me which fruit there is."


async def run(folder: Path, model: str) -> tuple[str, str]:
    """The trace this run was exported as, and the answer."""
    from tinyharness import AssistantText, Done, SessionOptions
    from tinyharness.session import Session

    answer = trace = ""
    options = SessionOptions(working_dir=folder, provider="openrouter", model=model)
    async with Session(options) as session:
        async for event in session.run(TASK):
            if isinstance(event, AssistantText):
                answer += event.text
            if isinstance(event, Done):
                trace = event.trace_id
    return trace, answer


def stored(server: str, trace: str) -> tuple[list[dict[str, Any]], str]:
    url = f"{server}/ajax-api/2.0/mlflow/get-trace-artifact?request_id=tr-{trace}"
    for _ in range(20):
        try:
            with urllib.request.urlopen(url, timeout=20) as reply:
                raw = reply.read().decode()
            return json.loads(raw)["spans"], raw
        except (OSError, ValueError, KeyError):
            time.sleep(1)
    raise SystemExit("MLflow has no such trace")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--mlflow", required=True)
    parser.add_argument("--model", default="openai/gpt-6-luna")
    parser.add_argument("--out", type=Path, default=RESULT)
    args = parser.parse_args()
    os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = f"{args.mlflow}/v1/traces"
    os.environ["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] = "x-mlflow-experiment-id=0"
    rows = {}
    for text in ("true", "false"):
        os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] = text
        with tempfile.TemporaryDirectory(prefix="trace-text-") as temporary:
            work = Path(temporary).resolve() / "work"
            os.environ["TINYHARNESS_HOME"] = str(work.parent / "home")
            work.mkdir()
            (work / "basket.txt").write_text(FACT + "\n")
            trace, answer = asyncio.run(run(work, args.model))
        spans, raw = stored(args.mlflow, trace)

        def shown(name: str, side: str, spans: list[dict[str, Any]] = spans) -> list[str]:
            return [
                str(s["attributes"].get(f"mlflow.span{side}") or "")
                for s in spans
                if s["name"].startswith(name)
            ]

        if text == "true":
            checks = {
                "the turn shows the question": "basket.txt" in shown("invoke_agent", "Inputs")[0],
                "the turn shows the answer": answer.strip()[-20:] in shown("invoke_agent", "Outputs")[0],
                "every model call has input and output": all(shown("chat ", "Inputs"))
                and all(shown("chat ", "Outputs")),
                "every tool has input and output": all(shown("execute_tool", "Inputs"))
                and all(shown("execute_tool", "Outputs")),
                "the Read result is the file's text": FACT in shown("execute_tool Read", "Outputs")[0],
                "the failed command's output is there": any(
                    "No such file" in o for o in shown("execute_tool Bash", "Outputs")
                ),
                "only the two tools count as tools": sum(
                    "TOOL" in str(s["attributes"].get("mlflow.spanType")) for s in spans
                )
                == len(shown("execute_tool", "Inputs")),
            }
        else:
            checks = {"nothing of the run's text is stored": "plum" not in raw and "basket" not in raw}
        rows["with text" if text == "true" else "without"] = checks
        print(rows)
    passed = all(all(checks.values()) for checks in rows.values())
    args.out.write_text(json.dumps({"model": args.model, "passed": passed, **rows}, indent=2) + "\n")
    print("PASSED" if passed else "FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
