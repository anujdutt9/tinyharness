"""The text of a run in OpenTelemetry's standard form, for traces that may carry it.

Every backend reads the same few attributes (GenAI conventions): the messages a model call
sent and got back, and a tool call's arguments and result. Nothing here knows which backend
is on the other end. Callers pass text that has been masked already.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

SYSTEM, INPUT, OUTPUT = "gen_ai.system_instructions", "gen_ai.input.messages", "gen_ai.output.messages"
ARGUMENTS, RESULT = "gen_ai.tool.call.arguments", "gen_ai.tool.call.result"
# Each call sends the whole conversation again, so an uncapped trace of a long turn would be
# many times the size of the conversation itself.
TEXT_CHARS = 100_000
CALL_CHARS = 250_000


def shorten(text: str, limit: int = TEXT_CHARS) -> str:
    """Keep the start of an overlong text and say that the rest is missing."""
    return text if len(text) <= limit else f"{text[:limit]}\n[{len(text) - limit:,} more characters left out]"


def as_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def arguments(raw: Any) -> Any:
    """A tool call's arguments as data: models write them as JSON text, not always valid."""
    try:
        return json.loads(raw) if isinstance(raw, str) and raw.strip() else raw or {}
    except ValueError:
        return raw


def message(
    role: str,
    text: str | None,
    calls: Sequence[dict[str, Any]] = (),
    answers: str | None = None,
    images: int = 0,
) -> dict[str, Any]:
    """One message in the standard form. `answers` is the tool call this message replies to."""
    parts: list[dict[str, Any]] = []
    if answers:
        parts.append({"type": "tool_call_response", "id": answers, "response": shorten(text or "")})
    elif text:
        parts.append({"type": "text", "content": shorten(text)})
    parts += [{"type": "text", "content": "[image not included]"}] * images
    for call in calls:
        arguments_ = call["arguments"]
        if len(encoded := as_json(arguments_)) > TEXT_CHARS:
            arguments_ = shorten(encoded)
        parts.append({"type": "tool_call", "id": call["id"], "name": call["name"], "arguments": arguments_})
    return {"role": role, "parts": parts}


def recent(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The newest messages that fit, oldest first, with a note about any left out."""
    kept: list[dict[str, Any]] = []
    room = CALL_CHARS
    for item in reversed(messages):
        room -= len(as_json(item))
        if room < 0:
            if not kept:
                return [message("system", "[latest message too large to export]")]
            break
        kept.append(item)
    kept.reverse()
    if missing := len(messages) - len(kept):
        note = f"[{missing} earlier messages left out to keep this trace small; earlier calls have them]"
        kept.insert(0, message("system", note))
    return kept
