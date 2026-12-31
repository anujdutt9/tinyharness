"""Repair a CI fixture with the Python SDK and recover a killed worker."""

from __future__ import annotations

import argparse
import asyncio
import difflib
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from fixture import CI_LOG, CURSOR, CURSOR_TEST, EXIT, INCIDENT, LONG_TEST, RETRY, Fix

from tinyharness import Done, Session, SessionOptions, Tool, ToolContext, ToolError, ToolInput, ToolUse
from tinyharness.agent.compaction import SUMMARY_MARK
from tinyharness.testing import ScriptedLLM
from tinyharness.tools.edit import EditInput, EditTool

READY = "Worker paused after Edit returned, before TinyHarness received the result."
TEST_COMMAND = [sys.executable, "-B", "-m", "unittest", "discover", "-v"]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot(path: Path) -> str | None:
    if path.is_symlink() or not path.is_file():
        return None
    return digest(path.read_bytes())


def reconcile(path: Path, before: str, after: str) -> str:
    current = snapshot(path)
    if current == after:
        return "applied"
    if current == before:
        return "pending"
    return "conflict"


def record(root: Path, event: str, **fields: str) -> None:
    # Each record is closed before the next step. The demo exercises process death.
    with (root / "worker.jsonl").open("a", encoding="utf-8") as journal:
        journal.write(json.dumps({"event": event, **fields}) + "\n")


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def checks(work: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(TEST_COMMAND, cwd=work, capture_output=True, text=True, timeout=15, check=False)


class CheckCI(Tool[ToolInput]):
    """Expose the fixture's fixed test command to the agent."""

    name = "CheckCI"
    description = "Run the local Python CI checks and return their exit code and test output."
    read_only = True
    needs_permission = False
    Input = ToolInput

    def __init__(self, manifest: dict) -> None:
        self.manifest = manifest

    async def run(self, args: ToolInput, ctx: ToolContext) -> str:
        work = ctx.workspace.root
        static = self.manifest["static"]
        fixes = self.manifest["files"]
        if (
            {path.name for path in work.iterdir()} != static.keys() | fixes.keys()
            or any(snapshot(work / path) != sha for path, sha in static.items())
            or any(reconcile(work / path, **states) == "conflict" for path, states in fixes.items())
        ):
            raise ToolError(
                "CI paused because a fixture file differs from the known before and after versions."
            )
        result = await asyncio.to_thread(checks, ctx.workspace.root)
        print(f"  Agent ran CI (exit {result.returncode}).", flush=True)
        return f"Exit {result.returncode}\n{result.stderr}"


class ObservedEdit(EditTool):
    """Use the built-in Edit with fixture scope and a deterministic crash point."""

    def __init__(self, root: Path, pause_at: str | None) -> None:
        self.root = root
        self.pause_at = pause_at
        self.target: str | None = None
        self.manifest = json.loads((root / "checkpoint.json").read_text())

    async def run(self, args: EditInput, ctx: ToolContext) -> str:
        if self.target is None or ctx.workspace.resolve(args.path) != ctx.workspace.root / self.target:
            raise ToolError("This milestone can only edit its assigned file. Read it or run CheckCI.")
        path = ctx.workspace.root / self.target
        status = reconcile(path, **self.manifest["files"][self.target])
        if status != "pending":
            record(self.root, "blocked", path=self.target, status=status)
            raise ToolError(f"Edit blocked: file is {status}. Inspect the file and report its state.")
        record(self.root, "dispatch", path=self.target)
        result = await super().run(args, ctx)
        record(self.root, "write", path=self.target)
        if self.target == self.pause_at:
            print(READY, flush=True)
            await asyncio.Event().wait()
        print(f"  Edit applied to {self.target}.", flush=True)
        return result


async def turn(session: Session, prompt: str, replies: list | None = None) -> None:
    if replies is not None:
        session.llm.stream = ScriptedLLM(replies).stream
    async for event in session.run(prompt):
        if isinstance(event, ToolUse) and event.name == "Read":
            print(f"  Agent reads {Path(str(event.args.get('path', ''))).name}.", flush=True)
        if isinstance(event, Done) and event.reason != "stop":
            raise RuntimeError(f"Agent stopped with {event.reason}.")


def fake_repair(fix: Fix) -> list:
    return [
        [("Read", json.dumps({"path": fix.path}))],
        [("Edit", json.dumps({"path": fix.path, "old_string": fix.old, "new_string": fix.new}))],
        [("CheckCI", "{}")],
        "I made the scoped edit and checked CI.",
    ]


async def repair(session: Session, editor: ObservedEdit, fix: Fix, scripted: bool) -> None:
    editor.target = fix.path
    try:
        await turn(
            session,
            f"{fix.task} Read the file, make the minimal Edit, run CheckCI once and report the result. "
            "Other milestone tests can still fail. Leave their files alone.",
            fake_repair(fix) if scripted else None,
        )
    finally:
        editor.target = None
    if reconcile(session.workspace.root / fix.path, **editor.manifest["files"][fix.path]) != "applied":
        raise RuntimeError(f"{fix.path} differs from the expected fix.")


async def worker(root: Path, scenario: str, model: str, stage: str) -> None:
    work = root / "repo"
    state = json.loads((root / "checkpoint.json").read_text())
    target = CURSOR if scenario == "short" else RETRY
    editor = ObservedEdit(root, target.path if stage == "interrupt" else None)
    scripted = model == "scripted"
    options = SessionOptions(
        working_dir=work,
        config_path=root / "config.toml",
        model="openai:gpt-4o" if scripted else model,
        api_key="scripted" if scripted else None,
        resume=state["session"] if stage == "resume" else None,
        allowed_tools=["Read", "Edit", "CheckCI"],
        tools=[editor, CheckCI(state)],
        permission_mode="default",
        enable_plugins=False,
        enable_skills=False,
        enable_subagents=False,
        trust_project=False,
        max_steps=14,
        extra_system="Use bare relative filenames in every tool call, such as cursor.py.",
    )
    async with Session(options) as session:
        if scripted:
            session.llm.one_shot = ScriptedLLM([]).one_shot
        if stage == "resume":
            report = session.resume_report
            if report is None or report.unfinished != 1:
                raise RuntimeError("Expected one unfinished tool call in the resumed conversation.")
            if scenario == "long":
                if not any((m.content or "").startswith(SUMMARY_MARK) for m in session.history.messages):
                    raise RuntimeError("The compacted history did not survive restart.")
                print("  Saved compacted history restored.", flush=True)
            print("  Same SDK session restored with one unfinished tool call.", flush=True)
            if state["recovery"] == "pending":
                await repair(session, editor, target, scripted)
            else:
                await turn(
                    session,
                    f"The external verifier confirmed {target.path} already contains the approved fix. "
                    "Read it, run CheckCI once, and report the CI result. Leave the file unchanged.",
                    [[("Read", json.dumps({"path": target.path}))], [("CheckCI", "{}")], "Verified."]
                    if scripted
                    else None,
                )
        else:
            record(root, "session", id=session.id)
            if scenario == "long":
                await turn(
                    session,
                    "Triage the failing pull-request sync job. Read INCIDENT.md, CI_LOG.md, "
                    "test_cursor.py, and test_sync.py. Give a short plan for the three failures. Make no edits.",
                    [
                        [
                            ("Read", json.dumps({"path": path}))
                            for path in ("INCIDENT.md", "CI_LOG.md", "test_cursor.py", "test_sync.py")
                        ],
                        "Fix the cursor, fallback delay, and exit status.",
                    ]
                    if scripted
                    else None,
                )
                await repair(session, editor, CURSOR, scripted)
                if not await session.compact():
                    raise RuntimeError("Long-run milestone did not produce a smaller saved summary.")
                record(root, "compacted")
                print("  Context compacted after the cursor fix.", flush=True)
            await repair(session, editor, target, scripted)
        if scenario == "long":
            await repair(session, editor, EXIT, scripted)


async def launch(root: Path, scenario: str, model: str, stage: str) -> None:
    env = dict(os.environ, TINYHARNESS_HOME=str(root / "state"), OTEL_SDK_DISABLED="true")
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        __file__,
        "--worker",
        str(root),
        scenario,
        model,
        stage,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
    )
    assert proc.stdout is not None
    try:
        while line := await asyncio.wait_for(proc.stdout.readline(), timeout=240):
            message = line.decode(errors="replace").rstrip()
            print(message, flush=True)
            if message == READY and stage == "interrupt":
                proc.kill()
                code = await proc.wait()
                if code != -signal.SIGKILL:
                    raise RuntimeError(f"Expected SIGKILL, got exit {code}.")
                print("  Supervisor confirmed SIGKILL.", flush=True)
                return
        code = await proc.wait()
        if stage == "interrupt" or code:
            raise RuntimeError(f"Worker exited {code} in stage {stage}.")
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


def save_checkpoint(root: Path, checkpoint: dict) -> None:
    pending = root / "checkpoint.tmp"
    pending.write_text(json.dumps(checkpoint, indent=2) + "\n")
    pending.replace(root / "checkpoint.json")


def verify(root: Path, fixture: dict[str, str], fixes: tuple[Fix, ...]) -> None:
    expected = {**fixture, **{fix.path: fix.expected for fix in fixes}}
    work = root / "repo"
    if {path.name for path in work.iterdir()} != expected.keys():
        raise RuntimeError("The worker added or removed files.")
    for path, content in expected.items():
        if snapshot(work / path) != digest(content.encode()):
            raise RuntimeError(f"Unexpected bytes or file type in {path}.")


async def demo(root: Path, scenario: str, model: str, baseline: bool) -> dict:
    started = time.monotonic()
    print(
        f"\n{scenario.upper()} CI REPAIR · {'uninterrupted control' if baseline else 'with process kill'} · {model}",
        flush=True,
    )
    work = root / "repo"
    work.mkdir()
    fixes = (CURSOR,) if scenario == "short" else (CURSOR, RETRY, EXIT)
    incident = INCIDENT if scenario == "long" else INCIDENT.split("The API")[0]
    ci_log = CI_LOG if scenario == "long" else CI_LOG.split("test_rate_limited")[0].rstrip() + "\n"
    fixture = {"INCIDENT.md": incident, "CI_LOG.md": ci_log, "test_cursor.py": CURSOR_TEST}
    if scenario == "long":
        fixture["test_sync.py"] = LONG_TEST
    fixture.update({fix.path: fix.original for fix in fixes})
    for path, content in fixture.items():
        (work / path).write_text(content)
    # Keep Ollama's summary request inside the same reply budget as repair calls.
    (root / "config.toml").write_text(
        "compaction_reserved = 768\n[sandbox]\nallow_hosts = []\n"
        '[providers.ollama]\ntool_calls = "native"\n'
        "extra_body = { think = false, temperature = 0, max_tokens = 768 }\n"
    )
    before = checks(work)
    red = [
        line.removeprefix("FAIL: ").split()[0]
        for line in before.stderr.splitlines()
        if line.startswith("FAIL: ")
    ]
    expected_red = ["test_restart_skips_already_processed_event"]
    if scenario == "long":
        expected_red += ["test_failed_sync_turns_ci_red", "test_rate_limited_without_retry_after"]
    if before.returncode != 1 or sorted(red) != sorted(expected_red) or "ERROR:" in before.stderr:
        raise RuntimeError(f"Unexpected baseline CI result:\n{before.stderr}")
    print(f"  CI before · {len(red)} failing check(s).", flush=True)
    checkpoint = {
        "files": {
            fix.path: {"before": digest(fix.original.encode()), "after": digest(fix.expected.encode())}
            for fix in fixes
        },
        "static": {
            path: digest(content.encode())
            for path, content in fixture.items()
            if path not in {fix.path for fix in fixes}
        },
    }
    save_checkpoint(root, checkpoint)
    await launch(root, scenario, model, "control" if baseline else "interrupt")
    recovery = None
    if not baseline:
        target = CURSOR if scenario == "short" else RETRY
        recovery = reconcile(work / target.path, **checkpoint["files"][target.path])
        if recovery == "conflict":
            raise RuntimeError(f"Conflicting bytes in {target.path}; paused for review.")
        sessions = [row["id"] for row in records(root / "worker.jsonl") if row["event"] == "session"]
        [session_id] = sessions
        save_checkpoint(root, {**checkpoint, "session": session_id, "recovery": recovery})
        print(f"  Disk verified · {target.path} {recovery}. Starting a new worker.", flush=True)
        await launch(root, scenario, model, "resume")
    verify(root, fixture, fixes)
    after = checks(work)
    if after.returncode:
        raise RuntimeError(f"Independent CI failed:\n{after.stderr}")
    journal = records(root / "worker.jsonl")
    expected = [fix.path for fix in fixes]
    writes = [row["path"] for row in journal if row["event"] == "write"]
    dispatches = [row["path"] for row in journal if row["event"] == "dispatch"]
    if writes != expected or dispatches != expected:
        raise RuntimeError(f"Unexpected edit count or order: {dispatches=}, {writes=}")
    [log] = (root / "state" / "projects").glob("*/sessions/*.jsonl")
    trace = records(log)
    attempts = [row for row in trace if row["event"] == "model_attempt_end"]
    compacted = sum(row["event"] == "compacted" for row in journal)
    if scenario == "long" and compacted != 1:
        raise RuntimeError("Expected a saved compaction.")
    print(f"  Independent CI green · {len(writes)} edit(s), each applied once.", flush=True)
    for fix in fixes:
        print(
            "".join(
                difflib.unified_diff(
                    fix.original.splitlines(keepends=True),
                    fix.expected.splitlines(keepends=True),
                    f"a/{fix.path}",
                    f"b/{fix.path}",
                )
            ),
            end="",
        )
    metered = [r for r in attempts if r.get("status") == "completed"]
    return {
        "scenario": scenario,
        "model": model,
        "baseline_failures": red,
        "final_exit": after.returncode,
        "verified_files": True,
        "sigkill": not baseline,
        "recovery": recovery,
        "compactions": compacted,
        "dispatched_edits": dispatches,
        "applied_edits": writes,
        "seconds": round(time.monotonic() - started, 2),
        "model_attempts": len(attempts),
        "attempts_with_token_counts": sum("input" in r and "output" in r for r in metered),
        "input_tokens": sum(r.get("input", 0) + r.get("cached", 0) for r in metered),
        "output_tokens": sum(r.get("output", 0) for r in metered),
    }


async def main() -> None:
    if sys.argv[1:2] == ["--worker"]:
        root, scenario, model, stage = sys.argv[2:]
        await worker(Path(root), scenario, model, stage)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("short", "long", "both"), default="both")
    parser.add_argument(
        "--model", default="ollama:qwen3.5:9b", help="Model selector, or scripted for a smoke test."
    )
    parser.add_argument(
        "--baseline", action="store_true", help="Run the same fixes without killing a worker."
    )
    parser.add_argument("--out", type=Path, help="Write a shareable JSON result.")
    args = parser.parse_args()
    if not args.baseline and os.name != "posix":
        parser.error("The interruption demo requires POSIX SIGKILL (macOS or Linux).")
    results = []
    for scenario in ("short", "long") if args.scenario == "both" else (args.scenario,):
        with tempfile.TemporaryDirectory(prefix="tinyharness-ci-") as temp:
            results.append(await demo(Path(temp).resolve(), scenario, args.model, args.baseline))
    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
