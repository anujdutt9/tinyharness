"""Record what crosses the provider boundary without changing the request."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections.abc import AsyncIterator, Iterator
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from tinyharness.agent import trace_text
from tinyharness.agent.history import History, Message
from tinyharness.agent.sessionlog import LogWriter
from tinyharness.agent.telemetry import ACTIVE_TRACE, TurnTrace, traces_endpoint
from tinyharness.agent.transcript import redact_record, trace_context, trace_id, trace_scope
from tinyharness.events import TokenUsage
from tinyharness.llm import identity
from tinyharness.llm.tokens import count_tokens, estimate_tokens
from tinyharness.llm.usage import COUNTS, Usage

if TYPE_CHECKING:
    from tinyharness.llm.client import LLMClient
    from tinyharness.tools.base import ToolContext

_CONTEXT: ContextVar[ToolContext | None] = ContextVar("tinyharness_usage_context", default=None)
CALL_USAGE: ContextVar[CallUsage | None] = ContextVar("tinyharness_call_usage", default=None)
REQUEST_LOG: ContextVar[LogWriter | None] = ContextVar("tinyharness_request_log", default=None)
# The conversation this turn's requests are built from, to know what a captured body must hide.
_HISTORY: ContextVar[History | None] = ContextVar("tinyharness_traced_history", default=None)
BODY_LIMIT = 1024 * 1024
_HIDDEN = "[omitted: from a credential file]"
_PRIVATE_FIELDS = frozenset(
    {
        "authorization",
        "proxy_authorization",
        "api_key",
        "apikey",
        "x_api_key",
        "access_token",
        "refresh_token",
        "encrypted_content",
        "signature",
    }
)


def capture_content() -> bool:
    """Return whether the user requested local content capture."""
    return os.environ.get("TINYHARNESS_TRACE_CONTENT") == "1"


@contextlib.asynccontextmanager
async def observe_turn(
    writer: LogWriter, turn: str, history: History | None = None, ctx: ToolContext | None = None
) -> AsyncIterator[None]:
    """Associate provider attempts and optional OTLP spans with this turn."""
    parent = ACTIVE_TRACE.get()
    context = trace_context()
    call = context.get("tool_call")
    parent_span = parent.tool_span(context.get("model_call") or "", call) if parent and call else ""
    endpoint = traces_endpoint()
    trace = TurnTrace(endpoint, turn, writer, parent_span) if endpoint else None
    if ctx is not None and ctx.turn_id == turn:
        ctx.otel_trace_id = trace.trace_id if trace else ""
    active = ACTIVE_TRACE.set(trace)
    context_token = _CONTEXT.set(ctx)
    request = REQUEST_LOG.set(writer)
    traced = _HISTORY.set(history)
    if trace:
        trace.start()
    try:
        fields = {"otel_trace_id": trace.trace_id} if trace else {}
        with trace_scope(turn=turn, step=0, model_call=None, routing_decision=None, tool_call=None, **fields):
            yield
    finally:
        _HISTORY.reset(traced)
        _CONTEXT.reset(context_token)
        REQUEST_LOG.reset(request)
        ACTIVE_TRACE.reset(active)
        if trace:
            await trace.close()


def _credential_lines() -> list[str]:
    """Text in this conversation that came from credential files, longest first: whole
    results, and their lines, since compaction quotes results in part."""
    history = _HISTORY.get()
    found: set[str] = set()
    for message in history.messages if history else []:
        if "saved_as" in message.meta and message.content and message.content != message.saved_content:
            found.add(message.content)
            lines = (line.split("\t", 1)[-1].strip() for line in message.content.splitlines())
            for line in lines:
                if len(line) >= 8:
                    found.add(line)
                value = line.partition("=")[2].strip().strip("\"'")
                if len(value) >= 8:
                    found.add(value)
    return sorted(found, key=len, reverse=True)


def _hide(value: Any, texts: list[str]) -> Any:
    if isinstance(value, str):
        for text in texts:
            value = value.replace(text, _HIDDEN)
        return value
    if isinstance(value, dict):
        return {key: _hide(item, texts) for key, item in value.items()}
    if isinstance(value, list):
        return [_hide(item, texts) for item in value]
    return value


def _body(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "[omitted]" if key.lower().replace("-", "_") in _PRIVATE_FIELDS else _body(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_body(item) for item in value]
    return value


def _export_secrets(log: object) -> dict[str, str]:
    secrets = dict(getattr(log, "secrets", {}))
    if trace := ACTIVE_TRACE.get():
        for name, value in trace.headers.items():
            if name.lower() != "content-type" and len(value) >= 12:
                secrets[f"tracing {name}"] = value
    return secrets


def mask_export(value: Any, log: object) -> Any:
    """Mask decoded tool fields and credential-file text echoed by the model."""
    return redact_record(_hide(_body(value), _credential_lines()), extra=_export_secrets(log))


def export_preview(role: str, text: str | None, log: LogWriter) -> None:
    """Capture the original question and the answer accepted by the loop."""
    trace = ACTIVE_TRACE.get()
    if trace and trace.content != "metadata" and text:
        with contextlib.suppress(Exception):
            trace.preview(role, mask_export(text, log))


def export_request(system: str, conversation: list[Message], log: LogWriter) -> None:
    """Add this request's messages to the exported trace, if the user lets traces carry text.

    Masked like the session log: credential values and patterns, and anything that came from
    a credential file, wherever in the conversation it has ended up.
    """
    trace, call = ACTIVE_TRACE.get(), trace_context().get("model_call")
    if trace is None or not trace.text or not call:
        return
    with contextlib.suppress(Exception):  # never the reason a request fails
        hidden, secrets = _credential_lines(), _export_secrets(log)

        def masked(value: Any) -> Any:
            return redact_record(_hide(_body(value), hidden), extra=secrets)

        messages = []
        for item in conversation:
            calls = [
                {"id": c.id, "name": c.name, "arguments": trace_text.arguments(c.arguments)}
                for c in item.tool_calls
            ]
            text, calls = masked([item.saved_content, calls])
            messages.append(trace_text.message(item.role, text, calls, item.tool_call_id, len(item.images)))
        trace.request(call, masked(system), messages)


def capture_value(value: Any) -> tuple[Any | None, str]:
    """Redact and bound one opt-in payload without risking the observed operation."""
    try:
        body = _body(value)
        if Attempt._size(body) > BODY_LIMIT:
            return None, "omitted_size_limit"
    except Exception:
        return None, "unavailable"
    return body, "captured"


def _source(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        key: entry[key]
        for key in ("id", "synthetic", "images_omitted", "text_tool_result", "tool_id_changes")
        if key in entry
    }


def request_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Describe input order before provider-specific serialization."""
    return [
        {
            **_source({**message.meta, "id": message.id}),
            "role": message.role,
            "tool_call_id": message.tool_call_id,
            "tool_calls": [call.id for call in message.tool_calls],
            "sources": [_source(entry) for entry in message.meta.get("merged_sources", [])],
        }
        for message in messages
    ]


_ESTIMATES: dict[tuple[str, int, int], int] = {}
_ROLE_PART = {"user": "user", "assistant": "assistant", "tool": "tool_results"}


def context_parts(system: str, conversation: list[Message], tools: Any) -> dict[str, int]:
    """Estimate what each part of one request takes up, for the report's breakdown.

    Providers report only the total; the report scales these estimates to it. Counts are
    cached per message, since a long history is re-counted on every request otherwise.
    """
    parts = {"system": count_tokens(system), "tools": count_tokens(json.dumps(tools)) if tools else 0}
    parts.update(dict.fromkeys(_ROLE_PART.values(), 0))
    if len(_ESTIMATES) > 20_000:
        _ESTIMATES.clear()
    for message in conversation:
        # Compaction rewrites a message in place at most once, which changes its length.
        key = (message.id, len(message.content or ""), len(message.tool_calls))
        if key not in _ESTIMATES:
            _ESTIMATES[key] = estimate_tokens([message])
        parts[_ROLE_PART.get(message.role, "user")] += _ESTIMATES[key]
    return parts


def dropped_messages(original: list[Message], kept: list[Message]) -> list[dict[str, str]]:
    """Explain provider-normalization drops without recording message content."""
    ids = {message.id for message in kept}
    return [
        {
            "id": message.id,
            "role": message.role,
            "reason": "orphan_tool_result" if message.role == "tool" else "empty_assistant",
        }
        for message in original
        if message.id not in ids
    ]


class CallUsage:
    """Accumulate independent attempts without counting nested calls or replaying stream usage."""

    def __init__(self) -> None:
        self.total: Usage | None = None
        self.fallback: Usage | None = None
        self.route = ""
        self.peak = 0
        self.attempts = 0
        self.sources: set[str] = set()

    def attempt(
        self,
        llm: LLMClient,
        model: str,
        usage: Usage | None,
        status: str,
        route: str,
        response: dict[str, Any],
    ) -> None:
        """Price each attempt before aggregating, including usage on failed responses."""
        self.attempts += 1
        if usage is None and status != "completed":
            return
        usage = usage or Usage(reported=frozenset())
        self.route = route
        if usage.cost is not None:
            self.sources.add("reported")
        elif (ctx := _CONTEXT.get()) is not None and all(
            usage.known(k) for k in ("input", "cached", "output")
        ):
            info = llm.model_info(model) if hasattr(llm, "model_info") else None
            price = ctx.config.price(getattr(getattr(llm, "provider", None), "name", ""), model) or (
                info.price if info else None
            )
            if price is not None:
                usage.cost = price.cost(usage)
                response.update(cost=usage.cost, cost_source="estimated")
                self.sources.add("estimated")
        self.peak = max(self.peak, usage.input + usage.cached)
        self.total = usage if self.total is None else self.total + usage

    def finish(
        self,
        log: LogWriter,
        llm: LLMClient,
        model: str,
        kind: str,
        fallback: Usage | None = None,
        route: str = "",
    ) -> TokenUsage | None:
        """Count the call once. Scripted clients supply a chunk without HTTP attempts."""
        if self.total is None and (fallback or self.fallback) is not None:
            self.attempt(llm, model, fallback or self.fallback, "completed", route, {})
        usage = self.total
        if usage is None or (ctx := _CONTEXT.get()) is None:
            return None
        ctx.usage.add(usage, context=self.peak)
        source = next(iter(self.sources)) if len(self.sources) == 1 else "mixed"
        counts = {key: getattr(usage, key) for key in COUNTS if usage.known(key)}
        if "input" in counts and "cached" not in counts:
            # A retry can omit its cache split even when both input totals are known.
            counts["input"] += usage.cached
        log.write(
            "usage",
            model=model,
            kind=kind,
            **({"attempt_totals": True} if self.attempts > 1 else {}),
            **counts,
            **({"cost": usage.cost, "cost_source": source} if usage.cost is not None else {}),
            **({"route": self.route} if self.route else {}),
        )
        return TokenUsage(model, usage.input, usage.cached, usage.output, usage.cost, usage.reported)


@contextlib.contextmanager
def usage_scope() -> Iterator[CallUsage]:
    """Keep concurrent agents and nested calibration requests independent."""
    bill = CallUsage()
    token = CALL_USAGE.set(bill)
    try:
        yield bill
    finally:
        CALL_USAGE.reset(token)


@contextlib.asynccontextmanager
async def observe_model_call(
    log: LogWriter, llm: LLMClient, model: str, kind: str
) -> AsyncIterator[CallUsage]:
    """Record one auxiliary logical call around all of its provider attempts."""
    provider = getattr(getattr(llm, "provider", None), "name", "")
    call_id = trace_id("call")
    started = time.monotonic()
    status, error_type = "completed", ""
    role = getattr(identity.CURRENT.get(), "role", kind)
    with trace_scope(model_call=call_id, routing_decision=None, call_kind=kind), usage_scope() as bill:
        log.write("model_call_start", provider=provider, model=model, role=role, kind=kind)
        try:
            yield bill
        except (asyncio.CancelledError, KeyboardInterrupt, GeneratorExit) as exc:
            status, error_type = "interrupted", type(exc).__name__
            raise
        except BaseException as exc:
            status, error_type = "failed", type(exc).__name__
            raise
        finally:
            bill.finish(log, llm, model, kind)
            log.write(
                "model_call_end",
                provider=provider,
                model=model,
                role=role,
                kind=kind,
                status=status,
                error_type=error_type or None,
                duration_ms=round((time.monotonic() - started) * 1000, 3),
            )


class Attempt:
    """Correlate one outbound provider attempt with its local records."""

    def __init__(
        self,
        log: LogWriter,
        provider: str,
        model: str,
        messages: list[dict[str, Any]],
        dropped: list[dict[str, str]],
        payload: dict[str, Any],
        context: dict[str, int] | None = None,
    ) -> None:
        self.log = log
        self.id = trace_id("attempt")
        self.started = time.monotonic()
        self.enabled = capture_content()
        self.events: list[Any] = []
        self.size = 0
        self.truncated = False
        self.redacted = False
        self.first_output_ms: float | None = None
        self.first_text_ms: float | None = None
        self.status_code: int | None = None
        self.error_type = ""
        self.finish = ""
        self.probe_calls: list[dict[str, Any]] = []
        self.text: list[str] | None = [] if (trace := ACTIVE_TRACE.get()) and trace.text else None
        self.route = ""
        self.response_model = ""
        self.response_id = ""
        self.response: dict[str, Any] = {}
        self.ended_at: float | None = None
        body, status = capture_value(payload) if self.enabled else (None, "disabled")
        if body is not None and (texts := _credential_lines()):
            body = _hide(body, texts)
        log.write(
            "model_attempt_start",
            attempt=self.id,
            provider=provider,
            model=model,
            messages=messages,
            dropped_message_ids=[item["id"] for item in dropped],
            dropped_messages=dropped,
            request_capture=status,
            request_redacted=body is not None and body != payload,
            context=context,
            **({"request": body} if body is not None else {}),
        )

    @staticmethod
    def _size(value: Any) -> int:
        return len(json.dumps(value, ensure_ascii=True).encode())

    def receive(self, event: Any) -> None:
        """Capture one parsed provider streaming event within the size limit."""
        if not self.enabled or self.truncated:
            return
        try:
            body = _body(event)
            size = self._size(body)
        except Exception:
            self.truncated = True
            return
        self.redacted |= body != event
        self.size += size
        if self.size > BODY_LIMIT:
            self.truncated = True
        else:
            self.events.append(body)

    def receive_error(self, body: str) -> None:
        """Capture a rejected HTTP response if local content capture is enabled."""
        if not self.enabled:
            return
        if len(body) > BODY_LIMIT:
            self.truncated = True
            return
        try:
            value = json.loads(body)
        except (ValueError, RecursionError):
            value = body
        self.receive({"http_error_body": value})

    def output(self, *, visible: bool) -> None:
        """Record the first meaningful output and the first text chunk."""
        elapsed = round((time.monotonic() - self.started) * 1000, 3)
        if self.first_output_ms is None:
            self.first_output_ms = elapsed
        if visible and self.first_text_ms is None:
            self.first_text_ms = elapsed

    def retry(self, reason: str, delay: float = 0) -> None:
        """Mark a retry and end the attempt clock before the backoff."""
        self.ended_at = time.monotonic()
        self.log.write("model_attempt_retry", attempt=self.id, reason=reason, delay_ms=round(delay * 1000, 3))

    def end(self, status: str) -> None:
        """Write the final outcome and any captured response events."""
        capture = (
            "disabled"
            if not self.enabled
            else "truncated"
            if self.truncated
            else "captured"
            if self.events
            else "unavailable"
        )
        usage = {key: value for key, value in self.response.items() if key == "cost" or value is not None}
        self.log.write(
            "model_attempt_end",
            attempt=self.id,
            status=status,
            http_status=self.status_code,
            duration_ms=round(((self.ended_at or time.monotonic()) - self.started) * 1000, 3),
            first_output_ms=self.first_output_ms,
            first_text_ms=self.first_text_ms,
            finish=self.finish,
            route=self.route or None,
            response_model=self.response_model or None,
            response_id=self.response_id or None,
            error_type=self.error_type or None,
            response_capture=capture,
            response_redacted=self.redacted,
            **usage,
            **({"response_events": self.events} if self.events else {}),
        )
        trace, call = ACTIVE_TRACE.get(), trace_context().get("model_call")
        if trace and trace.text and call and (self.text or self.probe_calls):
            with contextlib.suppress(Exception):
                from tinyharness.llm.client import ToolCallAccumulator

                calls = ToolCallAccumulator()
                for delta in self.probe_calls:
                    calls.add(delta)
                trace.reply(call, "".join(self.text or []), [c.to_dict() for c in calls.calls()])
