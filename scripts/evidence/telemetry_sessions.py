"""Paid, synthetic OpenRouter sessions. Save counts only and check Langfuse separately."""

import argparse
import asyncio
import json
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import httpx
from langfuse import observations
from tracing import Witness

from tinyharness import Session, SessionOptions
from tinyharness.agent.telemetry import CONTENT_OVERRIDE
from tinyharness.config import load_config, read_tracing
from tinyharness.events import Done

LEVELS = ["off", "metadata", "conversation", "full"]
CASES = {
    "failure": "Run python3 fail.py using Bash once. Report its numeric exit code only. Do not fix or retry.",
    "retry": "Answer with only the number equal to seven plus six. No tools.",
    "nested": "Use the Agent tool exactly once to send a subagent to read note.txt. Do not read it yourself. Answer with the word in that file only.",
    "cancel": "Use Bash to run sleep 20 in the foreground exactly once. Do not background it.",
}
EXPECTED = {"failure": "17", "retry": "13", "nested": "saffron"}
PADDING = "Synthetic log entry about an ordinary sunset. " * 1100
CHAT = [
    ("The session code is tulip. Remember it. Reply only ONE.", "one"),
    ("Archive marker violet-fern. Here are synthetic entries.\n" + PADDING + "\nReply only TWO.", "two"),
    ("Here are more entries.\n" + PADDING + "\nReply only THREE.", "three"),
    ("What was the session code in my first message? Answer with that single word.", "tulip"),
]


async def exercise(session, prompt, cancel):
    """Cancel only when the real tool has started, then let the SDK flush."""
    start = time.monotonic()
    path = Path(session.transcript.path)

    async def complete():
        finished = None
        async for event in session.run(prompt):
            if isinstance(event, Done):
                finished = time.monotonic()
        return finished

    task = asyncio.create_task(complete())
    try:
        if cancel:
            while not task.done():
                if path.exists() and '"event": "tool_start"' in path.read_text():
                    await asyncio.sleep(0.15)
                    task.cancel()
                    break
                await asyncio.sleep(0.025)
        done = await task
    except asyncio.CancelledError:
        if not cancel or asyncio.current_task().cancelling():
            raise
        done = None
    end = time.monotonic()
    return round((end - start) * 1000), round((end - done) * 1000) if done else None


async def run(folder, model, level, case, witness, *, resume=None):
    """Run in a fresh project with no user extensions or history."""
    home = folder / "home"
    work = folder / "work"
    work.mkdir(parents=True, exist_ok=True)
    home.mkdir(exist_ok=True)
    (work / "fail.py").write_text("raise SystemExit(17)\n")
    (work / "note.txt").write_text("saffron\n")
    (home / "config.toml").write_text(
        f'model = "openrouter:{model}"\ntool_calls = "native"\n'
        '[extensions]\nenabled = ["agents"]\n'
        f'[providers.openrouter]\nbase_url = "{witness.model_url}"\n'
        "[sandbox]\nrequired = true\n"
    )
    witness.refuse_next = case == "retry"
    env = {
        "HOME": str(folder),
        "TINYHARNESS_HOME": str(home),
        "OTEL_SDK_DISABLED": str(level == "off").lower(),
        "TH_TASK": "PR1 " + case + " " + level,
    }
    rows = []
    token = CONTENT_OVERRIDE.set(level if level != "off" else "metadata")
    try:
        with patch.dict(os.environ, env):
            async with Session(
                SessionOptions(working_dir=work, max_steps=6, permission_mode="default", resume=resume)
            ) as session:
                if case == "resume":
                    prompts = (
                        CHAT[:2]
                        + [(f"Reply only with the number {i}.", str(i)) for i in range(3, 20)]
                        + [CHAT[-1]]
                    )
                    prompts = prompts[10:] if resume else prompts[:10]
                else:
                    prompts = CHAT if case == "chat" else [(CASES[case], EXPECTED.get(case))]
                log = Path(session.transcript.path)
                for index, (prompt, expected) in enumerate(prompts, start=10 if resume else 0):
                    witness.replies.clear()
                    before = log.stat().st_size if log.exists() else 0
                    elapsed, tail = await asyncio.wait_for(exercise(session, prompt, case == "cancel"), 90)
                    records = [json.loads(line) for line in log.read_bytes()[before:].splitlines()]
                    for file in log.parent.with_name("sidechains").glob("*.jsonl"):
                        records.extend(json.loads(line) for line in file.read_text().splitlines())
                    root = next(r for r in records if r["event"] == "turn_start")
                    answer = next(
                        (
                            r.get("text", "")
                            for r in reversed(records)
                            if r["event"] == "assistant" and r.get("turn") == root["turn"]
                        ),
                        "",
                    )
                    ends = [r for r in records if r["event"] == "tool_end"]
                    calls = [r["usage"] for r in witness.replies if r["usage"]]
                    totals = sum(u["prompt_tokens"] + u["completion_tokens"] for u in calls)
                    spans = sum(
                        r["event"]
                        in {
                            "turn_start",
                            "model_call_start",
                            "model_attempt_start",
                            "permission_start",
                            "tool_start",
                        }
                        for r in records
                    )
                    checks = {
                        "real reply": bool(calls),
                        "answer": expected is None or answer.strip().lower().rstrip(".") == expected,
                        "local usage": totals
                        == sum(
                            r.get("input", 0) + r.get("cached", 0) + r.get("output", 0)
                            for r in records
                            if r["event"] == "usage"
                        ),
                    }
                    # A setting changed after completion must not rewrite history.
                    with patch.dict(os.environ, {"OTEL_SDK_DISABLED": str(level != "off").lower()}):
                        checks["stable id"] = session.trace_id == (root.get("otel_trace_id") or "")
                    if case == "failure":
                        checks["exit"] = any(r.get("exit_code") == 17 for r in ends)
                    if case == "nested":
                        checks["sidechain"] = sum(r["event"] == "turn_start" for r in records) == 2
                    if case == "retry":
                        checks["503 then success"] = [r["status"] for r in witness.replies] == [503, 200]
                    if case == "cancel":
                        checks["interrupted"] = len(ends) == 1 and ends[0]["status"] == "interrupted"
                    row = dict(
                        local_session=session.id,
                        model=model,
                        case=case,
                        level=level,
                        turn=index + 1,
                        trace=root.get("otel_trace_id"),
                        expected_spans=spans,
                        elapsed_ms=elapsed,
                        after_done_ms=tail,
                        tokens=totals,
                        cost_usd=round(sum(u.get("cost") or 0 for u in calls), 9),
                        checks=checks,
                    )
                    print(
                        case,
                        level,
                        index + 1,
                        row["trace"],
                        totals,
                        [k for k, v in checks.items() if not v],
                        flush=True,
                    )
                    rows.append(row)
    finally:
        CONTENT_OVERRIDE.reset(token)
    return rows


def verify(row, spans):
    """Check hierarchy, content boundaries and actual provider usage after ingestion."""

    def attr(span, name):
        metadata = span.get("metadata") or {}
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        return metadata.get("attributes." + name)

    by_id = {s["id"]: s for s in spans}
    roots = [s for s in spans if not s["parentObservationId"]]
    if len(roots) != 1:
        return {"single root": False}
    root = roots[0]
    case = row["case"]
    chats = [s for s in spans if s["type"] == "GENERATION"]
    agents = [s for s in spans if s["type"] == "AGENT"]
    tools = [s for s in spans if s["type"] == "TOOL"]
    attempts = [s for s in spans if s["name"].startswith("tinyharness.attempt")]
    full = row["level"] == "full"
    visible = row["level"] != "metadata"

    def linked(span):
        seen = set()
        while span is not None and span["id"] not in seen:
            if span == root:
                return True
            seen.add(span["id"])
            span = by_id.get(span["parentObservationId"])
        return False

    checks = {
        "unique tree": len(by_id) == len(spans) == row["expected_spans"]
        and root["type"] == "AGENT"
        and all(linked(s) for s in spans),
        "usage": sum((s.get("usageDetails") or {}).get("total", 0) for s in spans) == row["tokens"],
        "root input": bool(root["input"]) == visible,
        "root output": bool(root["output"]) == (visible and case != "cancel"),
        "model content": bool(chats)
        and all(bool(s["input"]) == full and bool(s["output"]) == full for s in chats),
        "attempts": bool(attempts) and all(by_id.get(s["parentObservationId"]) in chats for s in attempts),
        "duration": abs(
            float(attr(root, "tinyharness.turn.duration_ms"))
            - (
                datetime.fromisoformat(root["endTime"]) - datetime.fromisoformat(root["startTime"])
            ).total_seconds()
            * 1000
        )
        < 2,
    }
    if case in ("chat", "resume"):
        checks["history scope"] = ("violet-fern" in json.dumps(spans)) == (
            visible and (row["turn"] == 2 or (full and row["turn"] > 2))
        )
        checks["no tool calls"] = not tools
    elif case == "failure":
        checks["command failure"] = (
            len(tools) == 1
            and tools[0]["level"] == "ERROR"
            and str(attr(tools[0], "process.exit.code")) == "17"
            and root["level"] != "ERROR"
        )
    elif case == "retry":
        checks["recovery"] = (
            len(chats) == 1
            and chats[0]["level"] != "ERROR"
            and sorted((s["name"], str(attr(s, "http.response.status_code")), s["level"]) for s in attempts)
            == [("tinyharness.attempt 1", "503", "ERROR"), ("tinyharness.attempt 2", "200", "DEFAULT")]
        )
    elif case == "nested":
        checks["agent tool parent"] = (
            len(agents) == 2
            and any(by_id.get(s["parentObservationId"], {}).get("name") == "Agent" for s in agents)
            and any(
                s["name"] == "Read"
                and by_id.get(s["parentObservationId"]) in agents
                and s["parentObservationId"] != root["id"]
                for s in tools
            )
        )
    elif case == "cancel":
        checks["cancelled once"] = len(tools) == 1 and all(
            s["level"] == "ERROR" and attr(s, "tinyharness.status") == "interrupted" for s in [root, *tools]
        )
    return checks


def verify_file(path):
    """Read only the trace IDs from this run. Reuse successful lookups on resume."""
    cfg = read_tracing()
    if not cfg.endpoint.endswith("/api/public/otel/v1/traces"):
        raise RuntimeError("Connect Langfuse first")
    rows = json.loads(path.read_text())
    with httpx.Client(
        base_url=cfg.endpoint.removesuffix("otel/v1/traces"), headers=cfg.headers, timeout=30
    ) as client:
        for row in rows:
            if row["level"] == "off":
                row["stored_checks"] = {"export disabled": row["trace"] is None}
            elif not row.get("stored_checks") or not all(row["stored_checks"].values()):
                spans = observations(client, row["trace"], row["expected_spans"], initial_delay=2)
                row["stored_checks"] = verify(row, spans)
                row["observations"] = len(spans)
                row["session"] = spans[0].get("sessionId")
                print(row["trace"], [k for k, v in row["stored_checks"].items() if not v], flush=True)
            path.write_text(json.dumps(rows, indent=2) + "\n")
    traces = [r["trace"] for r in rows if r["level"] != "off"]
    if not rows or len(traces) != len(set(traces)):
        return 1
    current = None
    sessions = set()
    for r in rows:
        if r["level"] == "off":
            continue
        if not r.get("session") or r.get("local_session", r["session"]) != r["session"]:
            return 1
        if r["turn"] == 1:
            if r["session"] in sessions:
                return 1
            sessions.add(r["session"])
            current = r["session"]
        if r["session"] != current:
            return 1
    return int(any(not all(r["checks"].values()) or not all(r["stored_checks"].values()) for r in rows))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openai/gpt-6-luna")
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rounds", type=int, default=0)
    group.add_argument("--long-session", action="store_true")
    parser.add_argument(
        "--verify", action="store_true", help="read back stored traces without using the model"
    )
    args = parser.parse_args()
    if args.verify:
        return verify_file(args.out)
    cfg = read_tracing()
    key = load_config().providers["openrouter"].api_key
    if not cfg.endpoint.endswith("/api/public/otel/v1/traces") or not key or not cfg.headers:
        parser.error("Set up Langfuse and OpenRouter first")
    env = {
        "PATH": os.environ["PATH"],
        "OPENROUTER_API_KEY": key,
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": cfg.endpoint,
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS": ",".join(f"{k}={v}" for k, v in cfg.headers.items()),
    }
    witness = Witness("https://openrouter.ai/api/v1", "")
    plan = [(case, "full") for case in CASES]
    if args.long_session:
        plan = [("resume", "conversation")]
    if args.rounds:
        plan = [("chat", LEVELS[(i + j) % 4]) for i in range(args.rounds) for j in range(4)]
    rows = []
    with patch.dict(os.environ, env, clear=True):
        for case, level in plan:
            with tempfile.TemporaryDirectory(prefix="th-session-") as tmp:
                rows.extend(await run(Path(tmp).resolve(), args.model, level, case, witness))
                if case == "resume":
                    rows.extend(
                        await run(
                            Path(tmp).resolve(),
                            args.model,
                            level,
                            case,
                            witness,
                            resume=rows[-1]["local_session"],
                        )
                    )
                args.out.write_text(json.dumps(rows, indent=2) + "\n")
    return int(any(not all(r["checks"].values()) for r in rows))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
