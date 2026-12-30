"""`tinyharness trace connect`: send every run to a tracing tool, set up once.

Any tool that accepts OpenTelemetry traces as JSON works by its address. A named one only
saves typing: it knows which address and headers to build from the keys the tool hands out.
The connection is tried before it is saved, so a wrong key shows up here and not as traces
that never arrive.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
import sys
from collections.abc import Awaitable, Callable
from urllib.parse import urlsplit

from tinyharness.agent.telemetry import probe
from tinyharness.cli.widgets import ask, pick
from tinyharness.config import TRACE_CONTENT, forget_tracing, read_tracing, save_tracing
from tinyharness.paths import pretty_path

Connection = tuple[str, dict[str, str]]  # the address to send to, and the headers to send with it
ALWAYS_SENT = "Every run sends names, IDs, timings, tokens and cost."
TEXT = "prompts, answers, and what tools were given and returned (your code and command output)"


async def _value(variable: str, question: str, *, hint: str = "", secret: bool = False) -> str:
    """The tool's own environment variable if set, so scripts need no prompt; else ask."""
    return os.environ.get(variable, "").strip() or await ask(question, hint=hint, secret=secret)


async def _langfuse() -> Connection | None:
    cloud = "https://cloud.langfuse.com"
    base = await _value("LANGFUSE_BASE_URL", "Langfuse URL:", hint=f"press Enter for {cloud}")
    public = await _value("LANGFUSE_PUBLIC_KEY", "Public key:", hint="pk-lf-...")
    secret = public and await _value(
        "LANGFUSE_SECRET_KEY", "Secret key:", hint="sk-lf-..., hidden as you type", secret=True
    )
    if not secret:
        return None
    # A project's key pair says which project it is for, so no project id is needed. Without
    # the version header Langfuse can take 10 minutes to show a trace.
    pair = base64.b64encode(f"{public}:{secret}".encode()).decode()
    headers = {"Authorization": f"Basic {pair}", "x-langfuse-ingestion-version": "4"}
    return f"{(base or cloud).rstrip('/')}/api/public/otel", headers


TOOLS: dict[str, Callable[[], Awaitable[Connection | None]]] = {"langfuse": _langfuse}


async def _connect(where: str, extra: dict[str, str], content: str | None) -> int:
    if tool := TOOLS.get(where.lower()):
        connection = await tool()
        if connection is None:
            print("Nothing saved: both keys are needed. They are under API Keys in the project's settings.")
            return 1
        endpoint, headers = connection
    else:
        endpoint, headers = where, {}
    headers |= extra
    if urlsplit(endpoint).scheme not in ("http", "https") or not urlsplit(endpoint).hostname:
        print(f"{endpoint!r} is not an address. Give one starting with http:// or https://,")
        print(f"or a tool tinyharness knows: {', '.join(TOOLS)}.")
        return 1
    endpoint = endpoint.rstrip("/")
    if not endpoint.endswith("/v1/traces"):
        endpoint += "/v1/traces"
    host = urlsplit(endpoint).netloc.rpartition("@")[2]
    problem = await probe(endpoint, headers)
    if problem:
        print(f"Couldn't send a test trace to {host}: {problem}")
        print("Nothing saved.")
        return 1
    if content is None and sys.stdin.isatty():
        content = await pick(
            f"What should each run share with {host}?",
            [
                ("metadata", "Metadata only · names, timings, tokens and cost"),
                ("conversation", "Conversation (recommended) · also shares your question and final answer"),
                ("full", "Full · also system instructions, model messages and tool inputs and results"),
            ],
            current="conversation",
            mark_current=False,
        )
        if content is None:
            print("Nothing saved.")
            return 1
    content = content or "metadata"
    path = save_tracing(endpoint, headers, content)
    print(f"Connected to {host}. Every run is sent there from now on.")
    if content == "metadata":
        print(f"Not included: {TEXT}. Try --trace-content conversation on a single run.")
    elif content == "conversation":
        print("Included: the question and final answer. Either may contain sensitive information.")
    else:
        print(f"Included: system instructions, {TEXT}.")
    print("Look for the trace named 'tinyharness connection test'.")
    print(f"Saved in {pretty_path(path)}. Change capture with tinyharness trace content LEVEL.")
    if os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        print("Note: an OTEL_EXPORTER_OTLP_* address is set in this shell and is used instead.")
    return 0


def run_connect(argv: list[str]) -> int:
    """Try a tracing connection and save it."""
    parser = argparse.ArgumentParser(
        prog="tinyharness trace connect", description="Send every run to a tracing tool. " + ALWAYS_SENT
    )
    parser.add_argument("where", help=f"{', '.join(TOOLS)}, or the address of any tool that takes OTLP JSON")
    parser.add_argument(
        "--header", action="append", default=[], metavar="NAME=VALUE", help="sent along; repeat for more"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--trace-content",
        choices=TRACE_CONTENT,
        help="default for this connection (metadata for unattended setup)",
    )
    group.add_argument("--text", action=argparse.BooleanOptionalAction, help="alias for full or metadata")
    args = parser.parse_args(argv)
    extra = {}
    for item in args.header:
        name, sep, value = item.partition("=")
        if not sep or not name.strip():
            parser.error(f"--header takes NAME=VALUE, not {item!r}")
        extra[name.strip()] = value.strip()
    content = args.trace_content
    if args.text is not None:
        content = "full" if args.text else "metadata"
    return asyncio.run(_connect(args.where, extra, content))


def run_disconnect() -> int:
    """Forget the saved tracing connection."""
    endpoint = read_tracing().endpoint
    forget_tracing()
    print(f"Stopped sending runs to {urlsplit(endpoint).hostname}." if endpoint else "Nothing was connected.")
    return 0


def run_content(argv: list[str]) -> int:
    """Show or update the saved collector's content setting."""
    parser = argparse.ArgumentParser(
        prog="tinyharness trace content", description="Show or change the saved connection's capture level."
    )
    parser.add_argument("level", nargs="?", choices=TRACE_CONTENT)
    args = parser.parse_args(argv)
    saved = read_tracing()
    if not saved.endpoint:
        print("Connect a collector first with tinyharness trace connect.")
        return 1
    if args.level is not None and args.level != saved.content:
        save_tracing(saved.endpoint, saved.headers, args.level)
    print(f"Saved trace content level: {args.level or saved.content}")
    return 0
