"""The interface every provider API adapter implements.

An adapter knows one wire format: how to turn a `Request` into an HTTP body, how
to turn the streamed events back into `StreamChunk`s, and how to read the
provider's model list. It never looks at model names; per-model behavior comes
only from what the provider's own model list reports (`ModelInfo`).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from tinyharness.llm.types import ModelInfo, Request, StreamChunk
from tinyharness.llm.usage import price_from_listing

if TYPE_CHECKING:
    from tinyharness.llm.providers import Provider


class StreamParser(ABC):
    """Turns one response's stream events into chunks. One instance per request."""

    @abstractmethod
    def feed(self, event: dict[str, Any]) -> list[StreamChunk]: ...

    def outcome(self, event: dict[str, Any]) -> str | None:
        """The finish reason in an event that `feed` could not read, where an API sends it along
        with content: how a reply ended matters even when a piece of it is lost."""
        return None

    def state(self) -> Any:
        """Data the provider needs back on the next request (e.g. signed reasoning), or None."""
        return None


class Adapter(ABC):
    name: ClassVar[str]
    request_path: ClassVar[str]  # appended to the provider's base_url
    models_path: ClassVar[str] = "/models"
    # Fields a request can do without, as dotted paths (`tools[].x`: x on every tool): when a
    # gateway refuses one (an error that names it), LLMClient sends the request again without
    # it for the rest of the session.
    optional: tuple[str, ...] = ()
    # Newer names for a field: a server that refuses the first and names the second gets that.
    renamed: ClassVar[dict[str, str]] = {}
    # Refusals that don't name the field, as a pattern for each optional path.
    refusals: ClassVar[dict[str, str]] = {}
    # Where the reasoning effort goes, and how this API is told not to reason: a field and its
    # value. Some models refuse that, because they always reason; LLMClient then asks for the
    # least reasoning instead.
    effort_field: str
    reasoning_off: tuple[str, str]

    def __init__(self, provider: Provider) -> None:
        self.provider = provider

    def headers(self, api_key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {api_key}"} if api_key else {}

    @abstractmethod
    def payload(self, request: Request) -> dict[str, Any]: ...

    @abstractmethod
    def parser(self, payload: dict[str, Any]) -> StreamParser:
        """A parser for the reply to `payload`, the body as sent."""

    def add_web_search(self, payload: dict[str, Any]) -> None:
        """Switch on the provider's own web search tool in a request body."""
        raise NotImplementedError

    @abstractmethod
    def ping_payload(self, model: str) -> dict[str, Any]:
        """The smallest valid non-streaming request, to check the key works."""

    def parse_models(self, body: dict[str, Any]) -> tuple[list[ModelInfo], dict[str, str] | None]:
        """One page of the model list, plus the query params for the next page (None: last page).

        The default reads the OpenAI-style `{"data": [{"id": ...}]}`, picking up a
        context size under any of the names providers use for it (vLLM: `max_model_len`).
        """
        models = []
        for item in body.get("data") or []:
            top = item.get("top_provider") or {}
            models.append(
                ModelInfo(
                    id=str(item["id"]),
                    label=str(item.get("name") or item.get("display_name") or ""),
                    context=_first_int(
                        item,
                        top,
                        item.get("meta") or {},  # llama.cpp; its n_ctx_train is not what it serves
                        keys=(
                            "context_length",
                            "context_window",
                            "max_context_length",
                            "max_model_len",
                            "n_ctx",
                        ),
                    ),
                    max_output=_first_int(item, top, keys=("max_output_tokens", "max_completion_tokens")),
                    # OpenRouter lists the parameters each model takes; "reasoning" there means
                    # thinking is a per-request switch (Gemma 4, Qwen3 and others).
                    reasoning=True
                    if {"reasoning", "include_reasoning"} & set(item.get("supported_parameters") or [])
                    else None,
                    efforts=_efforts(item.get("reasoning")),
                    price=price_from_listing(item["pricing"])
                    if isinstance(item.get("pricing"), dict)
                    else None,
                )
            )
        return models, None


def _efforts(reasoning: Any) -> frozenset[str] | None:
    """The levels OpenRouter lists for a model; None when it lists none (thinking is on or off)."""
    levels = reasoning.get("supported_efforts") if isinstance(reasoning, dict) else None
    return frozenset(map(str, levels)) if isinstance(levels, list) and levels else None


def _first_int(*sources: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for source in sources:
        for key in keys:
            if isinstance(source.get(key), int) and source[key] > 0:
                return int(source[key])
    return None


def parse_arguments(arguments: str) -> dict[str, Any]:
    """Tool-call arguments as an object, for APIs that want JSON rather than a string."""
    try:
        value = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def json_arguments(arguments: str) -> str:
    """A past call's arguments for APIs that take them as JSON text: as they are, or `{}` when
    they never were a JSON object (the call was answered with an error, which says so). A
    server that parses them, as chat templates do, refuses the whole conversation otherwise."""
    try:
        return arguments if isinstance(json.loads(arguments), dict) else "{}"
    except json.JSONDecodeError:
        return "{}"


def tool_names(request: Request) -> dict[str, str]:
    """call id -> tool name, for APIs whose tool results must repeat the name."""
    return {call.id: call.name for m in request.messages for call in m.tool_calls}
