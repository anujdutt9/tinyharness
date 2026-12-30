"""Prove that the IDs a chat app saves lead to the right trace.

A small app sends three messages and cancels the last. It keeps only the conversation and turn
IDs. Each turn ID must then find exactly one trace in MLflow, belonging to that conversation, and
the provider's own record of the reply must exist.

    uv run --env-file .env python scripts/evidence/trace_ids.py --mlflow http://127.0.0.1:5600

Needs OPENROUTER_API_KEY and a running MLflow server; costs well under a cent.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

RESULT = Path(__file__).resolve().parents[2] / "docs" / "evidence" / "trace-ids.json"
QUESTIONS = {"Paris": "Reply with one word: the capital of France.", "Tokyo": "And of Japan?"}


def fetch(url: str, body: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> Any:
    data = None if body is None else json.dumps(body).encode()
    call = urllib.request.Request(url, data, {"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(call, timeout=30) as reply:
        return json.loads(reply.read())


def on_record(reply_id: str) -> bool:
    """Whether OpenRouter knows this reply; its records can lag by a minute or more."""
    headers = {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}
    for _ in range(60):
        try:
            fetch(f"https://openrouter.ai/api/v1/generation?id={reply_id}", headers=headers)
            return True
        except urllib.error.HTTPError:
            time.sleep(2)
    return False


async def chat(folder: Path, model: str) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """The app: what it saved, and the session log to check against."""
    from tinyharness import AssistantText, Done, SessionOptions
    from tinyharness.session import Session

    saved = []
    async with Session(SessionOptions(working_dir=folder, provider="openrouter", model=model)) as session:
        for question in QUESTIONS.values():
            answer = ""
            async for event in session.run(question):
                if isinstance(event, AssistantText):
                    answer += event.text
                if isinstance(event, Done):
                    saved.append({"conversation": session.id, "turn": event.turn_id, "answer": answer})

        async def long_answer() -> None:
            async for _ in session.run("Write 500 words about rivers."):
                pass

        task = asyncio.create_task(long_answer())
        await asyncio.sleep(1.5)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        saved.append({"conversation": session.id, "turn": session.ctx.turn_id, "answer": "(cancelled)"})
        log = session.transcript.path.read_text().splitlines()  # type: ignore[union-attr]
    return saved, [json.loads(line) for line in log]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--mlflow", required=True)
    parser.add_argument("--model", default="openai/gpt-6-luna")
    parser.add_argument("--out", type=Path, default=RESULT)
    args = parser.parse_args()
    os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = f"{args.mlflow}/v1/traces"
    os.environ["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] = "x-mlflow-experiment-id=0"
    with tempfile.TemporaryDirectory(prefix="trace-ids-") as temporary:
        root = Path(temporary).resolve()
        os.environ["TINYHARNESS_HOME"] = str(root / "home")
        (root / "work").mkdir()
        saved, log = asyncio.run(chat(root / "work", args.model))
    where = [{"type": "MLFLOW_EXPERIMENT", "mlflow_experiment": {"experiment_id": "0"}}]
    rows = []
    for expected, answer in zip([*QUESTIONS, "(cancelled)"], saved, strict=True):
        find = f"span.attributes.`tinyharness.turn.id` LIKE '%{answer['turn']}%'"
        url = f"{args.mlflow}/ajax-api/3.0/mlflow/traces/search"
        found = fetch(url, {"locations": where, "filter": find, "max_results": 5}).get("traces", [])
        replies = [
            r["response_id"]
            for r in log
            if r["event"] == "model_attempt_end" and r["turn"] == answer["turn"] and r.get("response_id")
        ]
        cancelled = expected == "(cancelled)"
        checks = {
            "answer is the expected one": expected in answer["answer"],
            "one trace found by turn ID": len(found) == 1,
            "in the right conversation": [t["trace_metadata"].get("mlflow.trace.session") for t in found]
            == [answer["conversation"]],
            "marked as failed only if cancelled": [t["state"] for t in found]
            == ["ERROR" if cancelled else "OK"],
        }
        if not cancelled:
            checks["provider has the reply"] = bool(replies) and on_record(replies[0])
        rows.append({"message": expected, "checks": checks})
        print(expected, checks)
    passed = all(all(row["checks"].values()) for row in rows)
    args.out.write_text(
        json.dumps({"model": args.model, "passed": passed, "messages": rows}, indent=2) + "\n"
    )
    print("PASSED" if passed else "FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
