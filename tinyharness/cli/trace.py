"""Open a recorded run without starting a session or making provider calls."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import webbrowser
from collections.abc import Iterator
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

from tinyharness.agent.transcript import TRACE_SCHEMA, redact_record
from tinyharness.paths import home_dir, state_dir
from tinyharness.tools.bash import command_failure

_EVENTS = {
    "user",
    "assistant",
    "turn_start",
    "turn_complete",
    "turn_end",
    "session_start",
    "session_resumed",
    "model_call_start",
    "model_call_end",
    "model_attempt_start",
    "model_attempt_end",
    "model_attempt_retry",
    "model_proposal",
    "usage",
    "tool_use",
    "tool_start",
    "tool_end",
    "job_start",
    "job_end",
    "tool_result",
    "permission_start",
    "permission",
    "compaction",
    "evaluation",
}
_METADATA = {
    "event",
    "schema",
    "ts",
    "session",
    "turn",
    "agent",
    "parent_agent",
    "agent_name",
    "agent_id",
    "parent",
    "model_call",
    "routing_decision",
    "message_id",
    "tool_call",
    "attempt",
    "otel_trace_id",
    "duration_ms",
    "ttft_ms",
    "first_output_ms",
    "first_text_ms",
    "provider",
    "model",
    "tool",
    "status",
    "finish",
    "reason",
    "kind",
    "route",
    "response_model",
    "response_id",
    "http_status",
    "input",
    "cached",
    "output",
    "cache_write",
    "reasoning",
    "cost",
    "cost_source",
    "attempt_totals",
    "request_capture",
    "response_capture",
    "request_redacted",
    "response_redacted",
    "content_capture",
    "truncated",
    "messages",
    "dropped_message_ids",
    "allow",
    "source",
    "delay_ms",
    "call_kind",
    "role",
    "error_type",
    "exit_code",
    "command_status",
    "job",
    "job_status",
    "owner",
    "code",
    "harness_version",
    "step",
    "dropped_messages",
    "args_capture",
    "tool_calls_capture",
    "context",
    "context_window",
    "context_usable",
}
_CONTENT = {"text", "request", "response_events", "args", "executed_args", "result", "error", "tool_calls"}
_MESSAGE = ("id", "role", "content", "tool_calls", "tool_call_id")


def _records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # the process may still be writing its final row
                continue
            if isinstance(row, dict):
                yield row


def read_trace(path: Path) -> list[dict[str, Any]]:
    """Read the run and its sidechains, exposing content according to capture settings."""
    records = list(_records(path))
    future = sorted(
        {
            row["schema"]
            for row in records
            if isinstance(row.get("schema"), int) and row["schema"] > TRACE_SCHEMA
        }
    )
    if future:
        raise ValueError(
            f"trace schema {future[-1]} is newer than this tinyharness supports ({TRACE_SCHEMA})"
        )
    session = next((row.get("session") for row in records if row.get("session")), path.stem)
    if path.parent.name == "sessions":
        for sidechain in path.parent.with_name("sidechains").glob("*.jsonl"):
            with sidechain.open(encoding="utf-8") as stream:
                first = stream.readline()
            try:
                header = json.loads(first)
            except json.JSONDecodeError:
                continue
            if isinstance(header, dict) and header.get("session") == session:
                records.extend(_records(sidechain))
    _mark_failed_commands(records)
    enabled = {r.get("turn") for r in records if r.get("event") == "turn_start" and r.get("content_capture")}
    visible = []
    for row in records:
        if row.get("event") in _EVENTS:
            keys = _METADATA if row.get("turn") not in enabled else _METADATA | _CONTENT
            item = {key: value for key, value in row.items() if key in keys}
            if row.get("turn") not in enabled and row.get("event") == "permission":
                item.pop("reason", None)
            visible.append(item)
        elif row.get("event") == "msg" and isinstance(row.get("message"), dict):
            message = row["message"]
            if row.get("turn") in enabled:
                # Lets the report show what each request sent instead of bare message IDs.
                visible.append(
                    {
                        "event": "msg",
                        "ts": row.get("ts"),
                        "turn": row.get("turn"),
                        "agent": row.get("agent"),
                        "message": {key: message.get(key) for key in _MESSAGE},
                    }
                )
            if synthetic := message.get("meta", {}).get("synthetic"):
                visible.append(
                    {
                        "event": "history_repair",
                        "ts": row.get("ts"),
                        "turn": row.get("turn"),
                        "agent": row.get("agent"),
                        "id": row["message"].get("id"),
                        "synthetic": synthetic,
                    }
                )
    return sorted((redact_record(row) for row in visible), key=lambda row: row.get("ts") or "")


def _mark_failed_commands(records: list[dict[str, Any]]) -> None:
    """Mark failed commands in sessions recorded before the log said so itself."""
    failures = {
        (row.get("agent"), row.get("model_call"), row.get("tool_call")): failure
        for row in records
        if row.get("event") == "tool_result"
        and isinstance(row.get("result"), str)
        and (failure := command_failure(row["result"]))
    }
    for row in records:
        if (
            row.get("event") == "tool_end"
            and row.get("tool") == "Bash"
            and row.get("status") == "ok"
            and "command_status" not in row
        ):
            key = (row.get("agent"), row.get("model_call"), row.get("tool_call"))
            if failure := failures.get(key):
                row["status"], row["error_type"] = "failed", failure[0]
                if failure[1] is not None:
                    row["exit_code"] = failure[1]


def _ids(row: dict[str, Any]) -> tuple[Any, ...]:
    return row.get("turn"), row.get("model_call"), row.get("attempt")


def _latest_session(cwd: Path) -> Path | None:
    """The newest session of this project, or of any project when it has none."""
    for paths in (
        (state_dir(cwd) / "sessions").glob("*.jsonl"),
        (home_dir() / "projects").glob("*/sessions/*.jsonl"),
    ):
        if found := [path for path in paths if path.is_file()]:
            return max(found, key=lambda path: path.stat().st_mtime)
    return None


def render_trace(records: list[dict[str, Any]], title: str, selected: str | None = None) -> str:
    """Render an offline document with transcript data embedded as inert JSON."""
    template = files("tinyharness").joinpath("assets/trace.html").read_text(encoding="utf-8")
    data = json.dumps({"title": title, "records": records, "selected": selected}, ensure_ascii=True)
    data = data.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return template.replace("<!-- TRACE_DATA -->", data)


def _list_traces(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="tinyharness trace list")
    parser.add_argument("--project", action="store_true", help="only list sessions for the current project")
    args = parser.parse_args(argv)
    paths = (
        (state_dir(Path.cwd()) / "sessions").glob("*.jsonl")
        if args.project
        else (home_dir() / "projects").glob("*/sessions/*.jsonl")
    )
    entries = []
    for path in paths:
        try:
            entries.append((path.stat().st_mtime, path))
        except FileNotFoundError:
            continue
    if not entries:
        print("No saved sessions found.")
        return
    print("Updated           Project                       Session ID")
    for modified, path in sorted(entries, reverse=True):
        date = datetime.fromtimestamp(modified).strftime("%Y-%m-%d %H:%M")
        print(f"{date}  {path.parent.parent.name:28}  {path.stem}")


def run_trace(argv: list[str]) -> None:
    """Display trace metadata as JSON or open a local report in the default browser."""
    if argv[:1] == ["list"]:
        _list_traces(argv[1:])
        return
    if argv[:1] in (["connect"], ["content"], ["disconnect"]):
        from tinyharness.cli.connect import run_connect, run_content, run_disconnect

        if argv[0] == "disconnect":
            raise SystemExit(run_disconnect())
        command = run_connect if argv[0] == "connect" else run_content
        raise SystemExit(command(argv[1:]))
    parser = argparse.ArgumentParser(prog="tinyharness trace")
    parser.add_argument("action", choices=["show"], metavar="show | list | connect | content | disconnect")
    parser.add_argument(
        "session", nargs="?", help="saved session ID or local JSONL path (default: the latest session here)"
    )
    parser.add_argument("--cwd", type=Path, default=Path.cwd(), help="project directory for ID lookup")
    parser.add_argument("--call", help="select a turn, model call or attempt by ID")
    parser.add_argument("--json", action="store_true", help="print trace records as JSON")
    parser.add_argument("--output", type=Path, help="write a private HTML report without opening a browser")
    args = parser.parse_args(argv)
    if args.session is None:
        latest = _latest_session(args.cwd)
        if latest is None:
            parser.error("no saved sessions yet. Run tinyharness first.")
        print(f"Latest session: {latest.stem} ({latest.parent.parent.name})", file=sys.stderr)
        args.session = str(latest)
    candidate = Path(args.session).expanduser()
    if candidate.suffix != ".jsonl" and candidate.name == args.session:
        candidate = state_dir(args.cwd) / "sessions" / f"{args.session}.jsonl"
        if not candidate.is_file():
            matches = [
                path
                for path in (home_dir() / "projects").glob("*/sessions/*.jsonl")
                if path.name == candidate.name
            ]
            if len(matches) > 1:
                parser.error("session ID matches multiple projects. Pass the path to the JSONL file.")
            if matches:
                candidate = matches[0]
    if not candidate.is_file():
        parser.error("session not found. Pass a session ID from this project or the path to a JSONL log.")
    records = read_trace(candidate)
    if args.call:  # a trace id copied from a tracing backend stands for its turn
        exported = (
            row["turn"] for row in records if row.get("otel_trace_id") == args.call and row.get("turn")
        )
        args.call = next(exported, args.call)
    if args.call and not any(args.call in _ids(row) for row in records):
        parser.error(f"call {args.call!r} is absent from the recording")
    if args.json:
        if args.call:
            records = [r for r in records if args.call in _ids(r)]
        json.dump(records, sys.stdout, indent=2)
        print()
        return
    html = render_trace(records, candidate.stem, args.call)
    if args.output:
        path = args.output
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    else:
        fd, name = tempfile.mkstemp(prefix="tinyharness-trace-", suffix=".html")
        path = Path(name)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(html)
    print(path.resolve())
    if not args.output:
        from urllib.parse import quote

        fragment = f"#{quote(args.call, safe='')}" if args.call else ""
        webbrowser.open(path.resolve().as_uri() + fragment)
