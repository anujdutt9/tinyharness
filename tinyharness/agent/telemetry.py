"""Export the run as OpenTelemetry spans (OTLP/HTTP, JSON).

Names and attributes follow the OpenTelemetry GenAI conventions, v0.1.0, so a backend can
read a run without knowing tinyharness. One turn is one trace:

    invoke_agent                    the turn (a subagent's turn nests under its tool call)
      chat {model}                  one model call: the only span with token counts and cost
        tinyharness.attempt {n}     one HTTP request; a retried call has several
      tinyharness.permission {tool}: allowed   the decision on one tool call
      execute_tool {tool}           one tool call, including one refused as malformed
      tinyharness.evaluation        one evaluator's verdict

Finished spans are sent every few seconds, so a long turn can be watched and a killed one
leaves its spans behind. Prompts, answers and what tools were given and returned are left
out unless the user said to send them (`exports_text`).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import secrets
import time
from contextvars import ContextVar
from datetime import datetime
from typing import Any
from urllib.parse import unquote, urlsplit

import httpx

from tinyharness.agent import trace_text
from tinyharness.config import TRACE_CONTENT, Tracing, read_tracing
from tinyharness.llm import identity
from tinyharness.version import __version__

log = logging.getLogger(__name__)
CONTENT_OVERRIDE: ContextVar[str | None] = ContextVar("tinyharness_export_content", default=None)
ACTIVE_TRACE: ContextVar[TurnTrace | None] = ContextVar("tinyharness_otel", default=None)

FLUSH_SECONDS = 3.0
REPLY_SECONDS = 10.0  # while the turn runs, nobody is waiting on the collector
CLOSE_SECONDS = 5.0  # at its end, someone is
BATCH_CHARS = 2_000_000  # of text in one request
_INTERNAL, _CLIENT = 1, 3
# start event: (the record field that identifies it, span name, span kind)
_START = {
    "turn_start": ("turn", "invoke_agent", _INTERNAL),
    "model_call_start": ("model_call", "chat", _CLIENT),
    "model_attempt_start": ("attempt", "tinyharness.attempt", _CLIENT),
    "tool_start": ("tool_call", "execute_tool", _INTERNAL),
    "permission_start": ("tool_call", "tinyharness.permission", _INTERNAL),
}
_END = {
    "turn_complete": "turn_start",
    "model_call_end": "model_call_start",
    "model_attempt_end": "model_attempt_start",
    "tool_end": "tool_start",
    "permission": "permission_start",
}
_FIELDS = {
    "session": "gen_ai.conversation.id",
    "agent": "gen_ai.agent.id",
    "tool_call": "gen_ai.tool.call.id",
    "tool": "gen_ai.tool.name",
    "turn": "tinyharness.turn.id",
    "parent_agent": "tinyharness.parent_agent.id",
    "model_call": "tinyharness.model_call.id",
    "attempt": "tinyharness.attempt.id",
    "http_status": "http.response.status_code",
    "exit_code": "process.exit.code",
    "command_status": "tinyharness.command.status",
    "job": "tinyharness.job.id",
    "job_status": "tinyharness.job.status",
    "status": "tinyharness.status",
    "allow": "tinyharness.permission.allowed",
    "first_output_ms": "tinyharness.first_output_ms",
    "first_text_ms": "tinyharness.first_text_ms",
    "delay_ms": "tinyharness.retry.delay_ms",
    "call_kind": "tinyharness.call.kind",
}
# Only on the span that stands for the model call. Backends price and count every span that
# names a model or has usage, so on the attempts too each call would be counted twice.
_MODEL_FIELDS = {
    "model": "gen_ai.request.model",
    "response_model": "gen_ai.response.model",
    "response_id": "gen_ai.response.id",
}
_TOKENS = {
    "output": "gen_ai.usage.output_tokens",
    "cached": "gen_ai.usage.cache_read.input_tokens",
    "cache_write": "gen_ai.usage.cache_write.input_tokens",
    "reasoning": "gen_ai.usage.reasoning.output_tokens",
}
# The conventions' names for providers we call something else.
_PROVIDERS = {"gemini": "gcp.gemini", "xai": "x_ai", "chatgpt": "openai"}
_FAILED = {"error", "failed", "interrupted", "http_error", "transport_error", "incomplete", "timeout"}
# Calls answered with an error before they could run. Their tool name is the model's own
# text unless it matched a tool, so only a matched one is exported.
_REJECTED = {"invalid_arguments": True, "unknown_tool": False, "cut_off": False}
_warned: set[str] = set()


def traces_endpoint() -> str:
    """Return where to send spans, or an empty string when export is off.

    The standard OpenTelemetry settings, read the standard way, so a backend's own setup
    instructions work unchanged: the traces address is used as given, the general one is a
    base to add `/v1/traces` to, and either off switch wins. With neither address set, the
    one saved by `tinyharness trace connect` is used.
    """
    if (
        CONTENT_OVERRIDE.get() == "off"
        or _setting("OTEL_SDK_DISABLED").lower() == "true"
        or _setting("OTEL_TRACES_EXPORTER") == "none"
    ):
        return ""
    return _environment_endpoint() or read_tracing().endpoint


def _content(saved: Tracing) -> str:
    """Choose the narrowest default unless a run, environment or connection opted in."""
    if (override := CONTENT_OVERRIDE.get()) is not None:
        return override if override in TRACE_CONTENT else "metadata"
    if chosen := _setting("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT").lower():
        return "full" if chosen in ("true", "1", "span_only", "span_and_event") else "metadata"
    return saved.content


def exports_text() -> bool:
    """Whether the active destination may receive model and tool payloads."""
    return (
        bool(traces_endpoint())
        and _content(Tracing() if _environment_endpoint() else read_tracing()) == "full"
    )


def _environment_endpoint() -> str:
    base = _setting("OTEL_EXPORTER_OTLP_ENDPOINT").rstrip("/")
    return _setting("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or (f"{base}/v1/traces" if base else "")


def exported_trace_id(turn: str) -> str:
    """Return the trace a turn is exported as: its own, or its parent's for a nested agent."""
    parent = ACTIVE_TRACE.get()
    return parent.trace_id if parent else _id(turn, 32)


def _setting(name: str) -> str:
    return os.environ.get(name, "").strip()


def _id(text: str, length: int = 16) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:length]


def _value(value: Any) -> dict[str, Any] | None:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, str) and value:
        return {"stringValue": value[:200]}
    if isinstance(value, list):
        return {"arrayValue": {"values": [v for item in value if (v := _value(item)) is not None]}}
    return None


def _attributes(fields: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"key": k, "value": v} for k, raw in fields.items() if (v := _value(raw)) is not None]


def _metadata(record: dict[str, Any], names: dict[str, str] = _FIELDS) -> dict[str, Any]:
    return {name: record[key] for key, name in names.items() if record.get(key) is not None}


def _tokens(record: dict[str, Any]) -> dict[str, int]:
    """Token counts by attribute name. `input` excludes cache reads; the convention's total
    includes them. A count the provider left out stays out: absent isn't zero."""
    counts = {name: record[key] for key, name in _TOKENS.items() if isinstance(record.get(key), int)}
    if isinstance(record.get("input"), int):
        counts["gen_ai.usage.input_tokens"] = record["input"] + (record.get("cached") or 0)
    return counts


def _timestamp(record: dict[str, Any]) -> int:
    return round(datetime.fromisoformat(record["ts"]).timestamp() * 1_000_000_000)


def _fail(span: dict[str, Any], record: dict[str, Any]) -> None:
    if record.get("status") in _FAILED:
        reason = str(record.get("error_type") or record.get("http_status") or record["status"])
        # The reason in both standard places: some backends show only the status message.
        span["status"] = {"code": 2, "message": reason}
        span["fields"]["error.type"] = reason


class TurnTrace:
    """Build one turn's spans from the session log's records and send them."""

    def __init__(self, endpoint: str, turn: str, writer: object, parent_span: str = "") -> None:
        parent = ACTIVE_TRACE.get()
        who = identity.CURRENT.get()
        self.endpoint = endpoint
        self.writer = writer
        self.turn = turn
        self.agent_name = who.name if who is not None and who.role == "subagent" else ""
        # Backends list runs by this name. The user's own label (TH_TASK), never the prompt.
        self.run_name = who.task if who is not None and who.task else "tinyharness"
        self._prompt_suggestion = False
        self.trace_id: str = exported_trace_id(turn)
        # A reconnect during a long turn must never send the new key to the old endpoint.
        saved = Tracing() if _environment_endpoint() else read_tracing()
        if saved.endpoint != endpoint:
            saved = Tracing()
        self.headers = _headers(saved)
        self.content = _content(saved)
        if (self.content == "conversation" and (parent or self.agent_name)) or (
            parent and (not parent.text or parent.endpoint != endpoint)
        ):
            self.content = "metadata"
        self.text: bool = self.content == "full"
        self._attempts: dict[str, int] = {}  # requests so far, by model call span
        self._arguments: dict[str, str] = {}  # by tool span: known before the span starts
        self.root = _id(turn)
        self.parent_span = parent_span or (parent.root if parent else "")
        self.spans: dict[str, dict[str, Any]] = {}  # built and not yet sent
        self._sending: set[str] = set()
        self._retried: set[str] = set()
        self._stop = asyncio.Event()
        self._sender: asyncio.Task[None] | None = None

    def tool_span(self, model_call: str, tool_call: str) -> str:
        """Return the span identifier of the tool starting a nested agent."""
        return _id(f"{self.turn}:tool_start:{model_call}:{tool_call}")

    def _span_id(self, start: str, record: dict[str, Any]) -> str:
        field = _START[start][0]
        if field == "turn":
            return self.root
        if field == "tool_call":
            return _id(f"{self.turn}:{start}:{record.get('model_call')}:{record.get(field)}")
        return _id(f"{self.turn}:{start}:{record.get(field)}")

    def _open(
        self, span_id: str, name: str, kind: int, parent: str, start: int, fields: dict[str, Any]
    ) -> dict[str, Any]:
        if self._prompt_suggestion:
            fields["tinyharness.background"] = True
            fields["tinyharness.call.kind"] = "suggestion"
        if "/api/public/otel/" in self.endpoint:
            fields["langfuse.trace.name"] = (
                "Prompt suggestion"
                if self._prompt_suggestion
                else self.run_name
                if self.run_name != "tinyharness"
                else "TinyHarness turn"
            )
        if self.agent_name:
            fields["gen_ai.agent.name"] = self.agent_name
        span: dict[str, Any] = {
            "traceId": self.trace_id,
            "spanId": span_id,
            "kind": kind,
            "name": name,
            "startTimeUnixNano": str(start),
            "fields": fields,
        }
        if parent:
            span["parentSpanId"] = parent
        self.spans[span_id] = span
        return span

    def observe(self, event: str, record: dict[str, Any]) -> None:
        """Turn one log record into span data. Records are masked before they get here."""
        if self.text:
            self._read_text(event, record)
        if event in _START:
            self._start(event, record)
        elif event in _END:
            self._end(event, record)
        elif event == "usage":
            self._usage(record)
        elif event == "tool_result":
            self._rejected(record)
        elif event == "evaluation":
            self._evaluation(record)
        elif event in ("model_attempt_retry", "compaction"):
            retry = event == "model_attempt_retry"
            span = self.spans.get(self._span_id("model_attempt_start", record) if retry else self.root)
            if span is not None:
                fields = _metadata(record)
                for key in ("reason", "kind"):  # both from fixed lists in our own code
                    if isinstance(record.get(key), str):
                        fields[f"tinyharness.{'retry' if retry else 'compaction'}.{key}"] = record[key]
                span.setdefault("events", []).append(
                    {
                        "name": f"tinyharness.{'retry' if retry else 'compaction'}",
                        "timeUnixNano": str(_timestamp(record)),
                        "attributes": _attributes(fields),
                    }
                )

    def preview(self, role: str, text: str) -> None:
        """Attach one masked side of the turn to its root."""
        name = trace_text.INPUT if role == "user" else trace_text.OUTPUT
        self._write(self.root, name, [trace_text.message(role, text)])

    def _read_text(self, event: str, record: dict[str, Any]) -> None:
        from tinyharness.agent.request_trace import mask_export

        tool = self._span_id("tool_start", record) if record.get("tool_call") else ""
        if event == "user" and record.get("text"):
            if trace_text.INPUT not in self.spans.get(self.root, {}).get("texts", {}):  # what began the turn
                self._write(self.root, trace_text.INPUT, [trace_text.message("user", record["text"])])
        elif event == "assistant":
            self.reply(
                record.get("model_call"),
                record.get("text"),
                record.get("tool_calls") or [],
                record.get("finish"),
            )
        elif event == "tool_use" and tool:
            args = mask_export(record.get("args"), self.writer)
            self._arguments[tool] = trace_text.shorten(trace_text.as_json(args))
        elif event == "tool_result" and tool in self.spans:
            result = mask_export(str(record.get("result") or ""), self.writer)
            if record.get("truncated"):
                result += "\n[shortened; the next model call's input has all of it]"
            self._write(tool, trace_text.RESULT, result)

    def _write(self, span_id: str, name: str, value: Any) -> None:
        if (span := self.spans.get(span_id)) is not None:
            text = value if isinstance(value, str) else trace_text.as_json(value)
            # A single reply can contain many large tool calls. Keep the JSON valid.
            if len(text) > trace_text.CALL_CHARS and name == trace_text.OUTPUT:
                text = trace_text.as_json([trace_text.message("assistant", "[message too large to export]")])
            span.setdefault("texts", {})[name] = text

    def request(self, call: str, system: str, messages: list[dict[str, Any]]) -> None:
        """Add what one model call was sent, already masked."""
        span_id = self._span_id("model_call_start", {"model_call": call})
        if system:
            text = trace_text.shorten(system)
            self._write(span_id, trace_text.SYSTEM, [{"type": "text", "content": text}])
        self._write(span_id, trace_text.INPUT, trace_text.recent(messages))

    def reply(
        self, call: str | None, text: str | None, calls: list[dict[str, Any]], finish: str | None = None
    ) -> None:
        """Include tool-only replies, including the capability probe."""
        from tinyharness.agent.request_trace import mask_export

        decoded = [
            {
                "id": c["id"],
                "name": c["function"]["name"],
                "arguments": trace_text.arguments(c["function"]["arguments"]),
            }
            for c in calls
        ]
        text, decoded = mask_export([text, decoded], self.writer)
        reply = trace_text.message("assistant", text, decoded)
        reply["finish_reason"] = finish or ""
        span_id = self._span_id("model_call_start", {"model_call": call})
        self._write(span_id, trace_text.OUTPUT, [reply])

    def _start(self, event: str, record: dict[str, Any]) -> None:
        field, name, kind = _START[event]
        if not record.get(field):
            return
        span_id, fields = self._span_id(event, record), _metadata(record)
        parent = self.parent_span if span_id == self.root else self.root
        if event == "turn_start" and record.get("kind") == "suggestion":
            self._prompt_suggestion = True
            name = "tinyharness.prompt_suggestion"
            if not parent:
                fields["mlflow.traceTag.mlflow.traceName"] = "Prompt suggestion"
        if event == "model_attempt_start":
            call = self._span_id("model_call_start", record)
            if call in self.spans:
                parent = call
            else:  # a request outside any logical call stands for one itself
                name = "chat"
        if name == "chat":
            provider = record.get("provider")
            fields.update(_metadata(record, _MODEL_FIELDS))
            fields["gen_ai.provider.name"] = _PROVIDERS.get(str(provider), provider)
            fields["gen_ai.request.stream"] = True
        if not name.startswith("tinyharness."):
            fields["gen_ai.operation.name"] = name
        subject = record.get("model" if name == "chat" else "tool")
        if name == "tinyharness.attempt":  # numbered, so a retried call reads as 1, 2, 3
            self._attempts[parent] = self._attempts.get(parent, 0) + 1
            subject = str(self._attempts[parent])
        if name == "invoke_agent":
            subject = self.agent_name or self.run_name[:80]
            if not parent:  # MLflow's run list ignores the span's name and reads only this
                fields["mlflow.traceTag.mlflow.traceName"] = subject
        self._open(
            span_id, f"{name} {subject}" if subject else name, kind, parent, _timestamp(record), fields
        )
        if event == "tool_start" and (given := self._arguments.pop(span_id, "")):
            self._write(span_id, trace_text.ARGUMENTS, given)

    def _end(self, event: str, record: dict[str, Any]) -> None:
        span = self.spans.get(self._span_id(_END[event], record))
        if span is None:
            return
        start, duration = int(span["startTimeUnixNano"]), record.get("duration_ms")
        end = start + round(duration * 1_000_000) if duration is not None else _timestamp(record)
        span["endTimeUnixNano"] = str(max(end, start))
        span["fields"].update(_metadata(record))
        _fail(span, record)
        if event == "permission":
            span["name"] += ": allowed" if record.get("allow") else ": denied"
        if event == "model_attempt_end":
            # The logical call reports what all of its requests used and what the last returned.
            call = self.spans.get(self._span_id("model_call_start", record), span)["fields"]
            call.update(_metadata(record, {k: v for k, v in _MODEL_FIELDS.items() if k != "model"}))
            counts: dict[str, Any] = _tokens(record)
            if isinstance(record.get("cost"), int | float):
                counts["gen_ai.usage.cost"] = float(record["cost"])
            for name, count in counts.items():
                call[name] = call.get(name, 0) + count
            if record.get("finish"):
                call["gen_ai.response.finish_reasons"] = [record["finish"]]
        elif event == "turn_complete":
            span["fields"]["tinyharness.turn.duration_ms"] = round((max(end, start) - start) / 1_000_000, 3)
        elif event == "model_call_end":
            if record.get("finish"):
                span["fields"]["gen_ai.response.finish_reasons"] = [record["finish"]]
            if isinstance(record.get("ttft_ms"), int | float):
                span["fields"]["gen_ai.response.time_to_first_chunk"] = record["ttft_ms"] / 1000

    def _usage(self, record: dict[str, Any]) -> None:
        """Replace provisional attempt sums with the known totals for this logical call."""
        span = self.spans.get(self._span_id("model_call_start", record))
        if span is None:
            return
        # A retry may report only part of its usage. Never advertise a subtotal as the bill.
        fields = span["fields"]
        for key in (*_TOKENS.values(), "gen_ai.usage.input_tokens", "gen_ai.usage.cost"):
            fields.pop(key, None)
        fields.update(_tokens(record))
        if isinstance(record.get("cost"), int | float):
            span["fields"]["gen_ai.usage.cost"] = float(record["cost"])  # not in the conventions; widely read
            span["fields"]["tinyharness.cost.source"] = record.get("cost_source")

    def _rejected(self, record: dict[str, Any]) -> None:
        """A malformed call never starts, but it is a tool failure someone needs to see."""
        reason = record.get("error_type")
        if reason not in _REJECTED:
            return
        tool = record.get("tool") if _REJECTED[reason] else "unknown"
        now = _timestamp(record)
        fields = {**_metadata(record), "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool}
        fields |= {"error.type": reason, "tinyharness.status": "rejected"}
        span = self._open(
            self._span_id("tool_start", record), f"execute_tool {tool}", _INTERNAL, self.root, now, fields
        )
        span |= {"endTimeUnixNano": str(now), "status": {"code": 2, "message": reason}}

    def _evaluation(self, record: dict[str, Any]) -> None:
        """An evaluator's verdict: numbers and booleans only, since its text may quote the run."""
        name = str(record.get("evaluator") or "evaluator")
        end = _timestamp(record)
        start = end - round((record.get("duration_ms") or 0) * 1_000_000)
        result = record.get("result")
        facts = {k: v for k, v in result.items() if isinstance(v, int | float)} if result else {}
        fields = {**_metadata(record), "gen_ai.evaluation.name": name}
        fields |= {f"tinyharness.evaluation.{key}": value for key, value in facts.items()}
        verdict = next((facts[key] for key in ("score", "passed", "result") if key in facts), None)
        if verdict is not None:
            fields["gen_ai.evaluation.score.value"] = float(verdict)
        passed = facts.get("passed", verdict)
        if isinstance(passed, bool):
            fields["gen_ai.evaluation.score.label"] = "pass" if passed else "fail"
        span_id = _id(f"{self.turn}:evaluation:{name}:{end}")
        span = self._open(span_id, f"tinyharness.evaluation {name}", _INTERNAL, self.root, start, fields)
        span["endTimeUnixNano"] = str(end)
        _fail(span, record)

    def complete_job(self, record: dict[str, Any]) -> asyncio.Task[None] | None:
        """Project a completed background phase under the originating tool span."""
        end = time.time_ns()
        start = end - round(record["duration_ms"] * 1_000_000)
        span_id = _id(f"{self.turn}:job:{record['job']}")
        parent = self._span_id("tool_start", record) if record.get("tool_call") else self.root
        span = self._open(span_id, "tinyharness.background_job", _INTERNAL, parent, start, _metadata(record))
        span["endTimeUnixNano"] = str(end)
        status, code = record["job_status"], record.get("exit_code")
        # Stopping a dev server, or ending the session with one running, is not a failure.
        if status == "exited" and code != 0:
            _fail(
                span, {"status": "failed", "error_type": "unknown_exit" if code is None else "nonzero_exit"}
            )
        if self._stop.is_set():
            # A closed turn has no sender left. Best effort, using the existing transport.
            loop = asyncio.get_running_loop()
            return loop.create_task(self._send([span_id]))
        return None

    def start(self) -> None:
        """Begin sending finished spans while the turn runs."""
        self._sender = asyncio.create_task(self._send_periodically())

    async def _send_periodically(self) -> None:
        while not self._stop.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop.wait(), FLUSH_SECONDS)
                return
            # A span can still gain facts just after it ends (a call's price): let it settle.
            settled = time.time_ns() - round(FLUSH_SECONDS * 1_000_000_000)
            ended = {k: int(s["endTimeUnixNano"]) for k, s in self.spans.items() if "endTimeUnixNano" in s}
            await self._send([k for k, end in ended.items() if end < settled])

    async def close(self) -> None:
        """Send what is left. Anything still open was cut short, and says so."""
        self._stop.set()
        end = self.spans.get(self.root, {}).get("endTimeUnixNano") or str(time.time_ns())
        for span in self.spans.values():
            if "endTimeUnixNano" not in span:
                span["endTimeUnixNano"] = str(max(int(end), int(span["startTimeUnixNano"])))
                _fail(span, {"status": "incomplete"})
                span["fields"]["tinyharness.status"] = "incomplete"
        pending = list(self.spans)
        try:
            async with asyncio.timeout(CLOSE_SECONDS):
                await self._send(pending)
                if self._sender is not None:
                    await self._sender
        except TimeoutError:
            _warn(self.endpoint, "no reply in time")
        finally:
            if self._sender is not None:
                self._sender.cancel()
            # Job callbacks can outlive the turn. Never retain closed payloads for them.
            for span_id in pending:
                self.spans.pop(span_id, None)
            self._arguments.clear()
            self._retried.clear()

    async def _send(self, span_ids: list[str]) -> None:
        """Send these spans, and forget them once the collector has them. Export is best
        effort: a slow or missing collector delays the run by a bounded time, never fails it."""
        span_ids = [span_id for span_id in span_ids if span_id not in self._sending]
        batch: list[str] = []
        size = 0
        for span_id in span_ids:  # backends refuse a request that is too large
            chars = sum(map(len, self.spans.get(span_id, {}).get("texts", {}).values()))
            if batch and size + chars > BATCH_CHARS:
                await self._send_batch(batch)
                batch, size = [], 0
            batch.append(span_id)
            size += chars
        if batch:
            await self._send_batch(batch)

    async def _send_batch(self, span_ids: list[str]) -> None:
        span_ids = [s for s in span_ids if s in self.spans and s not in self._sending]
        if not span_ids:
            return
        spans = []
        for span_id in span_ids:
            data = {
                key: value for key, value in self.spans[span_id].items() if key not in ("fields", "texts")
            }
            fields = self.spans[span_id]["fields"]
            if data["name"].startswith("tinyharness."):
                # About a tool call, but not one: backends count every span with the standard
                # tool attributes as a call.
                fields = {k.replace("gen_ai.tool.", "tinyharness.tool."): v for k, v in fields.items()}
            texts = self.spans[span_id].get("texts", {})
            long = [{"key": name, "value": {"stringValue": text}} for name, text in texts.items()]
            spans.append({**data, "attributes": _attributes(fields) + long})
        resource = {"service.name": "tinyharness", "service.version": __version__}
        scope = {"name": "tinyharness", "version": __version__}
        payload = {
            "resourceSpans": [
                {
                    "resource": {"attributes": _attributes(resource)},
                    "scopeSpans": [{"scope": scope, "spans": spans}],
                }
            ]
        }
        retry: set[str] = set()
        self._sending.update(span_ids)
        response = None
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=REPLY_SECONDS) as client:
                response = await client.post(self.endpoint, json=payload, headers=self.headers)
                response.raise_for_status()
        except httpx.ReadTimeout:
            # The collector was given the spans and is only slow to say so. Sending them again
            # would show every call twice. Seen live: a busy MLflow server got them all twice.
            _warn(self.endpoint, "no reply in time")
        except Exception as e:
            code = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else None
            _warn(self.endpoint, f"HTTP {code}" if code else type(e).__name__)
            # Requeue once on a later flush only when the receiver was unavailable.
            # A long outage must not keep the whole conversation in memory.
            transient = isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout)) or code in (
                429,
                502,
                503,
                504,
            )
            if (
                transient
                and not self._stop.is_set()
                and not (response is not None and "retry-after" in response.headers)
            ):
                retry = set(span_ids).difference(self._retried)
                self._retried.update(retry)
        finally:
            self._sending.difference_update(span_ids)
        for span_id in set(span_ids) - retry:
            self._retried.discard(span_id)
            self.spans.pop(span_id, None)
        with contextlib.suppress(Exception):  # an empty or protobuf reply says nothing was refused
            if response and (refused := int(response.json()["partialSuccess"]["rejectedSpans"])):
                _warn(self.endpoint, f"it refused {refused} of {len(spans)} spans")


def _headers(saved: Tracing | None = None) -> dict[str, str]:
    if not _environment_endpoint():  # a saved key goes only to the address it was saved with
        return {**(saved or read_tracing()).headers, "Content-Type": "application/json"}
    raw = _setting("OTEL_EXPORTER_OTLP_TRACES_HEADERS") or _setting("OTEL_EXPORTER_OTLP_HEADERS")
    headers = {
        unquote(key.strip()): unquote(value.strip())
        for item in raw.split(",")
        for key, sep, value in [item.partition("=")]
        if sep
    }
    return {**headers, "Content-Type": "application/json"}


async def probe(endpoint: str, headers: dict[str, str]) -> str:
    """Send one small trace; return what went wrong, or an empty string if it was accepted."""
    now = time.time_ns()
    span = {"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "kind": _INTERNAL}
    span |= {"name": "tinyharness connection test", "startTimeUnixNano": str(now)}
    span |= {"endTimeUnixNano": str(now + 1_000_000), "attributes": []}
    resource = {"attributes": _attributes({"service.name": "tinyharness"})}
    payload = {"resourceSpans": [{"resource": resource, "scopeSpans": [{"spans": [span]}]}]}
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=REPLY_SECONDS) as client:
            headers = {**headers, "Content-Type": "application/json"}
            code = (await client.post(endpoint, json=payload, headers=headers)).status_code
    except httpx.TimeoutException:
        return "it didn't answer in time"
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as e:
        return f"couldn't reach it ({type(e).__name__}). Check the address and that it is running"
    if code in (401, 403):
        return f"it refused the key (HTTP {code}). Check the keys, and that the address is their region's"
    if code in (404, 405):
        return f"no trace receiver there (HTTP {code}). Check the address"
    if code == 415:
        return "it doesn't take JSON (HTTP 415). Send to an OpenTelemetry Collector and let it forward"
    return "" if 200 <= code < 300 else f"it answered HTTP {code}"


def _warn(endpoint: str, why: str) -> None:
    """Say once per process that traces aren't arriving. Names only the host: the rest of the
    URL and the headers can hold credentials."""
    try:
        host = urlsplit(endpoint).hostname or "the collector"
    except ValueError:
        host = "the collector"
    if endpoint not in _warned:
        _warned.add(endpoint)
        log.warning("traces may be missing at %s (%s); the session log is complete", host, why)
