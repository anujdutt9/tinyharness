"""Types shared by every provider adapter."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

from tinyharness.agent.history import Message, ReasoningState
from tinyharness.llm.usage import Price, Usage

Effort = Literal["none", "low", "medium", "high", "max"]  # "none": no reasoning, even where it's the default
EFFORTS: tuple[Effort, ...] = ("low", "medium", "high", "max")
# The effort on an agent's turn when the user hasn't chosen one, for models that offer it or
# whose reasoning is off unless asked for (ModelInfo.reasoning). A model with reasoning on
# scales it to the step, so a simple step still costs little; with it off, it never thinks,
# however hard the task. A model with other levels and no medium keeps its own default.
DEFAULT_EFFORT: Effort = "medium"


class LLMError(RuntimeError):
    pass


class ContextOverflowError(LLMError):
    """The request didn't fit in the model's context window. `limit`: the window in tokens,
    when the error says what it is."""

    def __init__(self, message: str, *, limit: int | None = None) -> None:
        super().__init__(message)
        self.limit = limit


class ToolsUnsupportedError(LLMError):
    """The server doesn't take tool definitions for this model (a vLLM server started without
    a tool-call parser, an Ollama model with no tool template)."""


class RunawayOutputError(LLMError):
    """The model's reply stopped going anywhere while it still streamed (see agent/runaway.py)."""


class ImageTooLargeError(LLMError):
    """The provider rejected an image in the request as too large (pixels or bytes)."""


class RequestTooLargeError(ImageTooLargeError):
    """The whole request was over the provider's size limit (HTTP 413). Images are what make
    a request that big, so it's recovered from the same way: with fewer, smaller images."""


class ImagesUnsupportedError(LLMError):
    """The model takes no image input at all (a text-only model, or one served without its
    vision encoder)."""


class ProviderConnectionError(LLMError):
    """The provider couldn't be reached, or the connection failed mid-reply."""

    def __init__(self, message: str, *, host: str, code: str, slow_reply: bool = False) -> None:
        super().__init__(message)
        self.host = host
        self.code = code  # "ECONNRESET", "EAI_NONAME", "CERTIFICATE_VERIFY_FAILED", "ReadTimeout", …
        self.slow_reply = slow_reply  # connected, but the model took longer than the timeout


FinishReason = Literal["stop", "tool_calls", "length", "filtered", "refused", "paused", "other"]

# Why a reply ended, in each API's own words -> one shared set the agent loop acts on.
# The vocabularies don't overlap, so a single table covers every adapter.
_FINISH: dict[str, FinishReason] = {
    # finished normally
    "stop": "stop",  # Chat Completions
    "end_turn": "stop",  # Anthropic
    "stop_sequence": "stop",
    "completed": "stop",  # Gemini interaction status
    # stopped to run tools
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",  # legacy Chat Completions
    "tool_use": "tool_calls",  # Anthropic
    "requires_action": "tool_calls",  # Gemini
    # ran out of output tokens: the reply (and any tool call in it) is cut off
    "length": "length",
    "max_tokens": "length",  # Anthropic
    "max_output_tokens": "length",  # OpenAI Responses (incomplete_details.reason)
    "model_context_window_exceeded": "length",  # Anthropic
    "incomplete": "length",  # Gemini, and Responses without a reason
    # the provider withheld (part of) the reply
    "content_filter": "filtered",
    "safety": "filtered",
    "refusal": "refused",  # Anthropic
    "pause_turn": "paused",  # Anthropic: a server-side tool is still working; send it back to resume
}


def normalize_finish(raw: str) -> FinishReason:
    return _FINISH.get(raw.lower(), "other")


@dataclass
class StreamChunk:
    """One piece of a streamed reply, in the same shape for every provider."""

    text: str = ""
    tool_call_delta: dict[str, Any] | None = None  # {index, id?, function: {name?, arguments?}}
    finish_reason: str | None = None  # one of FinishReason, once LLMClient has normalized it
    finish_detail: str = ""  # the provider's own word for it, for the session log
    route: str = ""  # on the last chunk: which upstream served it, when a router says (OpenRouter)
    state: ReasoningState | None = None  # on the last chunk: data the provider needs back next turn
    reasoning: bool = False  # the model has started reasoning (shown as "Working · thinking")
    reasoning_text: str = ""  # readable reasoning (or a summary of it), when the provider shares it
    usage: Usage | None = None  # on the last chunk: tokens used, when the provider reports them


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ModelInfo:
    """What a provider's model list says about a model. Unknown fields stay None."""

    id: str
    label: str = ""
    context: int | None = None  # input window, in tokens
    max_output: int | None = None
    adaptive_thinking: bool | None = None
    efforts: frozenset[str] | None = None  # supported reasoning efforts
    reasoning: bool | None = None  # reasoning can be switched on per request, and may be off unless it is
    price: Price | None = None  # when the model list says (OpenRouter's does)
    images: bool | None = None  # takes image input; None = not known (found out on the first refusal)
    native_tools: bool | None = None  # accepts tool definitions through the API; None = not known
    tokenizer: str | None = None  # Hugging Face repo with its tokenizer, for exact token counts
    api: str | None = None  # wire format, when a provider routes each model differently
    routed: bool = False  # a router picks the real model per session

    @property
    def display(self) -> str:
        return self.label or self.id


SESSION_FACTS = "# This session"  # the system prompt's last section (agent/prompts.py)


@dataclass
class Request:
    """A provider-neutral model request; each adapter turns it into its own API's format."""

    model: str
    system: str
    messages: list[Message]  # user / assistant / tool, in order
    tools: list[ToolSpec] = field(default_factory=list)
    effort: Effort | None = None  # None: the model's default
    info: ModelInfo | None = None  # what the provider told us about the model, if anything
    owner: str = ""  # "provider:model"; saved reasoning is only sent back to its owner
    web_search: bool = False  # let the model search the web with the provider's own search tool
    show_reasoning: bool = False  # ask for readable reasoning where that's opt-in (OpenAI summaries)
    max_tokens: int | None = None  # the reply's output limit; None: the API's default
    mark_cache: bool = False  # chat API: say which parts to cache, block by block

    @property
    def system_parts(self) -> list[str]:
        """The system prompt in up to two parts: what other sessions send too, then this
        session's own facts (its scratch folder, the date). A cache breakpoint after each
        lets a new session read the first part, and a teammate read both."""
        at = self.system.rfind(f"\n\n{SESSION_FACTS}\n")
        return [self.system[:at], self.system[at:]] if at > 0 else [self.system] if self.system else []

    @property
    def cache_key(self) -> str:
        """Sends requests that begin alike to the server that has the beginning cached. OpenAI
        keeps the caches of different keys apart, so it covers only what sessions share (a key
        per conversation left every new session and teammate with nothing to read). Made from
        what the request says anyway: no session or user id."""
        shared = "\0".join([self.model, *self.system_parts[:1]])
        return hashlib.sha256(shared.encode(errors="replace")).hexdigest()[:32]

    def echo(self, message: Message) -> Any:
        """The saved provider data for `message`, if it came from this same model."""
        state = message.state
        return state.data if state is not None and state.owner == self.owner else None
