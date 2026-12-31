"""The one place that talks HTTP to a model provider.

`LLMClient` pairs a provider (from providers.toml or the user's config) with the
adapter for its API format, and streams provider-neutral `StreamChunk`s. The
agent loop, compaction and classifier only ever see this interface.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import random
import re
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from tinyharness.agent.history import (
    Message,
    ReasoningState,
    ToolCall,
    valid_text,
    well_formed,
    without_images,
)
from tinyharness.agent.request_trace import (
    CALL_USAGE,
    REQUEST_LOG,
    Attempt,
    context_parts,
    dropped_messages,
    export_request,
    observe_model_call,
    request_messages,
)
from tinyharness.agent.runaway import RunawayGuard
from tinyharness.llm import identity
from tinyharness.llm.adapters import ADAPTERS, Adapter
from tinyharness.llm.auth import (
    COPILOT_API_VERSION,
    COPILOT_HEADERS,
    AuthenticationError,
    ChatGPTReauthorizationRequired,
    CopilotAutoSession,
    chatgpt_refresh_lock,
    exchange_github_copilot_token,
    open_github_copilot_auto_session,
    refresh_chatgpt_token,
)
from tinyharness.llm.calibration import CalibrationStore, ToolFormat, as_text, probe, tools_section
from tinyharness.llm.models import (
    ModelDirectory,
    github_copilot_catalog,
    github_copilot_plan,
    parse_chatgpt_models,
    parse_github_copilot_models,
)
from tinyharness.llm.prefix import PrefixGate
from tinyharness.llm.textcalls import call_start
from tinyharness.llm.types import (
    DEFAULT_EFFORT,
    EFFORTS,
    ContextOverflowError,
    Effort,
    ImagesUnsupportedError,
    ImageTooLargeError,
    LLMError,
    ModelInfo,
    ProviderConnectionError,
    Request,
    RequestTooLargeError,
    RunawayOutputError,
    StreamChunk,
    ToolSpec,
    ToolsUnsupportedError,
    normalize_finish,
)
from tinyharness.llm.usage import COUNTS, Usage, counts_cache_writes, read_usage
from tinyharness.net import describe as describe_network_error

if TYPE_CHECKING:
    from tinyharness.llm.providers import Provider

__all__ = [
    "CompletedTurn",
    "ContextOverflowError",
    "ImageTooLargeError",
    "ImagesUnsupportedError",
    "LLMClient",
    "LLMError",
    "ProviderConnectionError",
    "StreamChunk",
    "ToolCallAccumulator",
]

log = logging.getLogger(__name__)

# How providers word "the input is too long for this model": an error code, the context
# (length, window, size, limit), or the prompt or input being too long.
_OVERFLOW = re.compile(
    r"context_length_exceeded|exceed_context_size|ContextWindowExceeded"
    r"|context[ _](length|window|size|limit)|maximum context"
    r"|(prompt|input) (is )?too long|maximum (prompt|input) length|range of input length"
    r"|prompt exceeds|(input|prompt) (length|tokens?|token count)\b.{0,60}\bexceed"
    r"|reduce the length of the (messages|prompt|input)|(exceeded|exceeds) .{0,20}token limit"
    r"|`inputs` tokens|token limit exceeded",
    re.IGNORECASE,
)
_TOO_MANY_TOKENS = re.compile(r"too many (input )?tokens", re.IGNORECASE)
# "Too many tokens" is also how a rate limit and an output limit set too high are worded;
# a shorter conversation fixes neither.
_NOT_OVERFLOW = re.compile(
    r"rate.?limit|too many requests|throttl|please wait|per (minute|day)"
    r"|max[_ ](completion[_ ]|output[_ ]|new[_ ])?tokens",
    re.IGNORECASE,
)
# The window, where the error says it: "maximum context length is 32768 tokens" (vLLM, OpenAI),
# "n_ctx": 8192 (llama.cpp), "maximum prompt length is 131072" (xAI), "> 200000 maximum" (Anthropic).
_STATED_LIMIT = re.compile(
    r"(?:maximum|max|model'?s?) (?:context|prompt|input) (?:length|window|size)(?: is| of|:)? *\(?([\d,]+)"
    r"|\\*\"n_ctx\\*\": *(\d+)|context (?:length|window|size) (?:is only|of only|is|of) ([\d,]+)"
    r"|> *([\d,]+) maximum|maximum number of tokens allowed \(([\d,]+)",
    re.IGNORECASE,
)
MIN_STATED_LIMIT = 1024  # a smaller number in an error isn't a context window

# How servers word "no tool definitions for this model": vLLM without --tool-call-parser,
# llama.cpp without --jinja, Ollama for a model without a tool template, OpenRouter's 404.
_NO_TOOLS = re.compile(
    r"enable-auto-tool-choice|tool-call-parser|tools? param(eter)? requires"
    r"|(does(n't| not)|do(n't| not)) support (the use of )?(tools?|tool (use|call(s|ing)?)|function call(s|ing)?)\b"
    r"|support tool use|(tools?|tool (use|call(s|ing)?)|function calling) (is|are) not (supported|enabled)"
    r"|unsupported (parameter|field|argument)s?\W{1,3}tools\b",
    re.IGNORECASE,
)


# How providers word "this model takes no images" (vLLM serving a model text-only: "At most 0
# image(s) may be provided in one prompt").
_NO_IMAGES = re.compile(
    r"at most 0 images?\b|at most 0 image\(s\)|does(n't| not) support (image|vision)"
    r"|(image|vision) (input|inputs|content) (is |are )?not supported|not a multimodal model"
    r"|images? (is|are) not supported|model does not accept images?",
    re.IGNORECASE,
)


# How providers word "an image in this request is too large".
_IMAGE_TOO_LARGE = re.compile(
    r"image dimensions exceed|image (exceeds|is too large|too large)|exceeds? .{0,40}image"
    r"|image_too_large|image size",
    re.IGNORECASE,
)


BLOCKED_FINISH = ("length", "filtered", "refused")

# Answers worth asking again, before any of the reply has streamed: rate limits (429, which
# a gateway's admission control sends on purpose), overload (503, 529) and gateway errors.
RETRY_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
# Failures before any reply arrived: the request can simply be sent again. (Not read
# timeouts: the server took the request and went quiet, and waiting again rarely helps.)
_RETRYABLE_TRANSPORT = (httpx.NetworkError, httpx.ConnectTimeout, httpx.RemoteProtocolError)
# How errors reported inside a stream word "busy, try again" (Anthropic's overloaded_error,
# OpenRouter's upstream errors), as opposed to a problem with the request itself.
# Only consulted for errors inside a stream; HTTP statuses are judged by RETRY_STATUSES.
# A status code counts only next to a word that says it is one: overflow messages quote
# token counts like "500 in the completion".
_REQUEST_TOO_LARGE = re.compile(
    r"request_too_large|request (body |entity )?(is )?too large|payload too large", re.IGNORECASE
)
_TRANSIENT = re.compile(
    r"overloaded|rate.?limit|too many requests|temporar|service unavailable|timed? ?out"
    r"|connection (lost|reset|closed|dropped|error)|network (error|connection)"
    r"|internal (server )?error|try again|\b(error|status|code)\W{0,3}(429|5\d\d)\b",
    re.IGNORECASE,
)
MAX_RETRIES = 3
STALL_SECONDS = 300.0  # no bytes from the server for this long ends the request
RETRY_BASE_SECONDS = 1.0
RETRY_MAX_SECONDS = 60.0


def _retry_after(headers: httpx.Headers) -> str | None:
    """The server's requested wait in seconds, from `retry-after-ms` or `retry-after`."""
    if ms := headers.get("retry-after-ms"):
        try:
            return str(float(ms) / 1000)
        except ValueError:
            pass
    return headers.get("retry-after")


def _body(payload: dict[str, Any]) -> bytes:
    """A request's JSON, encoded so that it always can be (see `valid_text`)."""
    return valid_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    ).encode()


async def _sse_data(lines: AsyncIterator[str], other: list[str]) -> AsyncGenerator[str, None]:
    """The data of each server-sent event. An event's `data:` lines are joined (some servers
    pretty-print); servers that skip the blank line between events still work, because
    lines that don't join into JSON are taken one by one. Lines that aren't part of an
    event stream at all (an error page) are collected in `other`."""
    data: list[str] = []
    async for line in lines:
        if line.startswith("data:"):
            item = line[5:].strip()
            if not data and _whole(item):
                yield item  # complete on its own: don't hold it back until a blank line
            else:
                data.append(item)
        elif not line.strip():
            for item in _split_event(data):
                yield item
            data = []
        elif not line.startswith(("event:", "id:", "retry:", ":")) and len(other) < 20:
            other.append(line.strip())
    for item in _split_event(data):
        yield item


def _whole(item: str) -> bool:
    """A data line that is a whole event by itself: an object or list, or [DONE]."""
    if item == "[DONE]":
        return True
    if not item.startswith(("{", "[")):
        return False
    try:
        json.loads(item)
    except json.JSONDecodeError:
        return False
    return True


def _split_event(data: list[str]) -> list[str]:
    if len(data) > 1:
        joined = "\n".join(data)
        try:
            json.loads(joined)
            return [joined]
        except json.JSONDecodeError:
            pass
    return data


def retry_delay(retry_after: str | None, attempt: int) -> float:
    """Seconds to wait before attempt `attempt + 1`: the server's Retry-After when it gives
    one (in seconds), otherwise exponential backoff with jitter. Capped either way."""
    if retry_after:
        try:
            return min(RETRY_MAX_SECONDS, max(0.0, float(retry_after)))
        except ValueError:
            pass  # an HTTP date: fall back to backoff
    backoff = RETRY_BASE_SECONDS * 2**attempt
    return min(RETRY_MAX_SECONDS, backoff * random.uniform(0.5, 1.5))


class ToolCallAccumulator:
    """Reassembles tool calls that arrive split across many stream deltas.

    `_by_index` holds the newest call at each index; `_all` every call, in order of arrival.
    They differ for servers that send parallel calls all at index 0, each with its own id and
    name: merged, two calls ran as one, or as a tool that doesn't exist ("ReadGrep")."""

    def __init__(self) -> None:
        self._by_index: dict[int, ToolCall] = {}
        self._all: list[tuple[int, ToolCall]] = []

    def add(self, delta: dict[str, Any]) -> None:
        index = delta.get("index")
        latest = max(self._by_index, default=0)
        if index is None:  # some OpenAI-compatible servers leave it out: a new id is a new call
            current = self._by_index.get(latest)
            new_call = current is not None and bool(delta.get("id")) and current.id not in ("", delta["id"])
            index = latest + 1 if new_call else latest
        fn = delta.get("function") or {}
        tc = self._by_index.get(index)
        if tc is None or self._is_new(tc, delta.get("id"), fn.get("name")):
            tc = self._by_index[index] = ToolCall(id="", name="")
            self._all.append((index, tc))
        if delta.get("id"):
            tc.id = delta["id"]
        if (name := fn.get("name")) and name != tc.name:  # some servers repeat it in every delta
            tc.name += name
        if fn.get("arguments"):
            tc.arguments += fn["arguments"]

    @staticmethod
    def _is_new(current: ToolCall, call_id: str | None, name: str | None) -> bool:
        """Whether a delta at `current`'s index starts another call. A new id alone doesn't:
        some servers make one up for every delta. Another call says its name, and comes once
        the current one's arguments are complete (or it's for a different tool)."""
        if not (call_id and name and current.id and current.name) or call_id == current.id:
            return False
        return name != current.name or _whole(current.arguments.strip())

    def calls(self) -> list[ToolCall]:
        calls = [call for _, call in sorted(self._all, key=lambda item: item[0])]
        for i, call in enumerate(calls):
            if not call.id:  # some OpenAI-compatible servers leave ids out; results need one
                call.id = f"call_{uuid.uuid4().hex[:12]}_{i}"
        return calls

    def get(self, index: int) -> ToolCall | None:
        """The (newest) call at `index` as assembled so far."""
        return self._by_index.get(index)


@dataclass
class CompletedTurn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None


class LLMClient:
    def __init__(
        self,
        provider: Provider,
        api_key: str,
        model: str,
        *,
        models: ModelDirectory | None = None,
        effort: Effort | None = None,
        timeout: float = 1800.0,
        retries: int = MAX_RETRIES,
        transport: httpx.AsyncBaseTransport | None = None,  # tests replay recorded responses
        tool_calls: str = "auto",  # "native", "text", or "auto": probe once per model (calibration.py)
        calibration: CalibrationStore | None = None,  # where probed formats are kept; None: native
    ) -> None:
        self.provider = provider
        self.adapter = ADAPTERS[provider.api](provider)
        self.api_key = api_key
        self.model = model
        self.effort = effort
        self.show_reasoning = False  # request readable reasoning where a provider makes it opt-in
        self.timeout = timeout
        self.retries = retries
        self.directory = models
        self.transport = transport
        self.tool_calls = tool_calls
        self.calibration = calibration
        self._formats: dict[str, ToolFormat] = {}  # probed this session, by model
        self.no_images: set[str] = set()  # models that refused an image this session
        self.refused: dict[str, set[str]] = {}  # optional request fields each model refused
        self.always_reasons: set[str] = set()  # models that refused to have their reasoning turned off
        self.marks_cache: set[str] = set()  # models whose gateway turned out to cache what is marked
        self.prefixes = PrefixGate()
        self.limits: dict[str, int] = {}  # context windows learned from "too long" errors, by model
        self._tried_listing = False
        self._access_token = ""
        self._access_expires_at = 0.0
        self._base_url = provider.base_url
        self._copilot_sku = ""
        self._auto: CopilotAutoSession | None = None
        self._auto_model = ""
        self._routed: dict[str, ModelInfo] = {}  # models a router picked that the list doesn't show

    def _timeouts(self) -> httpx.Timeout:
        """`timeout` for connecting and sending; between pieces of a reply, no more than
        STALL_SECONDS: a connection that has gone silent that long is dead (servers that
        need longer to start a reply send keep-alive comments), and one stuck agent would
        otherwise hold up its whole team for the full timeout."""
        return httpx.Timeout(self.timeout, read=min(self.timeout, STALL_SECONDS))

    @property
    def endpoint(self) -> str:
        return self._endpoint(self.model)

    def _adapter(self, model: str | None = None) -> Adapter:
        info = self.model_info(model or self.model)
        api = info.api if info is not None and info.api else self.provider.api
        return self.adapter if api == self.provider.api else ADAPTERS[api](self.provider)

    def _endpoint(self, model: str) -> str:
        adapter = self._adapter(model)
        base = self._base_url.rstrip("/")
        if self.provider.request_headers == "github_copilot" and adapter.name == "anthropic":
            base += "/v1"
        return base + adapter.request_path

    async def _prepare_auth(self) -> None:
        if self.provider.auth_refresh == "chatgpt":
            await self._prepare_chatgpt_auth()
            return
        if self.provider.auth_refresh != "github_copilot":
            return
        if self._access_token and time.time() < self._access_expires_at - 300:
            return
        if not self.api_key:
            raise AuthenticationError("GitHub Copilot is not connected")
        credential = await exchange_github_copilot_token(self.api_key, transport=self.transport)
        self._access_token = credential.token
        self._access_expires_at = credential.expires_at
        self._base_url = credential.base_url
        self._copilot_sku = credential.sku

    async def _prepare_chatgpt_auth(self) -> None:
        """Refresh the selected ChatGPT profile once, including across concurrent processes."""
        profile = self.provider.auth_data
        if _chatgpt_token_is_fresh(profile):
            self.api_key = str(profile["access_token"])
            return
        client_id = str(profile.get("client_id") or "")
        if not client_id:
            raise AuthenticationError("ChatGPT plan is not connected")
        async with chatgpt_refresh_lock():
            # Another tinyharness process may have rotated this single-use refresh token
            # while we waited for the lock, so reload it before deciding to refresh.
            from tinyharness.config import (
                clear_chatgpt_tokens,
                read_chatgpt_profile,
                save_chatgpt_profile,
            )

            latest = read_chatgpt_profile(client_id) or profile
            if not _chatgpt_token_is_fresh(latest):
                try:
                    latest = await refresh_chatgpt_token(latest, transport=self.transport)
                except ChatGPTReauthorizationRequired:
                    clear_chatgpt_tokens(client_id)
                    self.provider.set_auth_data({})
                    self.provider.set_api_key("", "")
                    self.api_key = ""
                    raise
                save_chatgpt_profile(latest)
            self.provider.set_auth_data(latest)
            self.provider.set_api_key(str(latest["access_token"]), "auth.json")
            self.api_key = str(latest["access_token"])

    async def _route(self, model: str) -> tuple[str, dict[str, str]]:
        """The model to send and the headers its router needs for a routed Auto entry."""
        info = self.model_info(model)
        if info is None or not info.routed or self.provider.auth_refresh != "github_copilot":
            return model, {}
        if self._auto is None or time.time() >= self._auto.expires_at - 300:
            self._auto = await open_github_copilot_auto_session(
                self._base_url, self._access_token, transport=self.transport
            )
            known = [m for m in self._auto.models if self.model_info(m) is not None]
            if not known:  # Auto often offers models the picker hides; the full catalog has them
                async with httpx.AsyncClient(timeout=30, transport=self.transport) as client:
                    resp = await client.get(self._base_url.rstrip("/") + "/models", headers=self._headers())
                    resp.raise_for_status()
                self._routed.update(github_copilot_catalog(resp.json()))
                known = [m for m in self._auto.models if self.model_info(m) is not None]
            # Stay on the model already in use while Auto still offers it: switching
            # models mid-conversation throws away the prompt cache.
            self._auto_model = (
                self._auto_model if self._auto_model in known else (known or list(self._auto.models))[0]
            )
            log.info("Copilot Auto chose %s (offered: %s)", self._auto_model, ", ".join(self._auto.models))
        return self._auto_model, {"Copilot-Session-Token": self._auto.token}

    @property
    def copilot_plan(self) -> str:
        """The account family GitHub reported, when it uses a recognized SKU."""
        return github_copilot_plan(self._copilot_sku)

    def _headers(self, model: str | None = None, messages: list[Message] | None = None) -> dict[str, str]:
        adapter = self._adapter(model)
        credential = self._access_token or self.api_key
        headers = {
            "Content-Type": "application/json",
            **adapter.headers(credential),
            **self.provider.extra_headers,
        }
        if self.provider.request_headers == "github_copilot":
            headers.pop("x-api-key", None)
            headers["Authorization"] = f"Bearer {credential}"
            headers.update(COPILOT_HEADERS)
            headers["X-GitHub-Api-Version"] = COPILOT_API_VERSION
            headers["Openai-Intent"] = "conversation-edits"
            headers["X-Initiator"] = "agent" if messages and messages[-1].role != "user" else "user"
            if adapter.name == "anthropic":
                headers["anthropic-beta"] = (
                    "interleaved-thinking-2025-05-14,thinking-display-updates-2026-08-18"
                )
            if messages and any(message.images for message in messages):
                headers["Copilot-Vision-Request"] = "true"
        if self.provider.send_ids and (who := identity.CURRENT.get()) is not None:
            headers.update(who.headers())
        return headers

    # -- models -------------------------------------------------------------------

    def takes_images(self, model: str | None = None) -> bool | None:
        """Whether `model` takes image input: False once it refused one this session, else
        what the config or the provider's model list says (None: not known)."""
        model = model or self.model
        if model in self.no_images:
            return False
        info = self.model_info(model)
        return info.images if info is not None else None

    def model_info(self, model: str | None = None) -> ModelInfo | None:
        """What we know about a model: from the config, else from the provider's cached list."""
        model = model or self.model
        configured = next((m for m in self.provider.models if m.id == model), None)
        listed = self.directory.info(self.provider.name, model) if self.directory else None
        if listed is None and self.directory and self.provider.model_catalog == "ollama" and ":" not in model:
            # Ollama lists "qwen3:latest" for what you run as "qwen3": the same model. Seen live:
            # without this, an Ollama model's context window, tools and reasoning were unknown.
            listed = self.directory.info(self.provider.name, f"{model}:latest")
        listed = listed or self._routed.get(model)
        if configured is not None and listed is not None:
            # What the config leaves out still comes from the provider: `models = ["m"]` must
            # not hide the window the server reports for m.
            said = {
                f.name: value
                for f in dataclasses.fields(ModelInfo)
                if (value := getattr(configured, f.name)) != f.default
            }
            listed = dataclasses.replace(listed, **said)
        info = listed or configured
        limit = self.limits.get(model)
        if limit is not None and (info is None or info.context is None or info.context > limit):
            info = dataclasses.replace(info or ModelInfo(id=model), context=limit)
        return info

    async def list_models(self, *, refresh: bool = False) -> list[ModelInfo]:
        """The provider's model list (cached for a day), plus any models set in the config."""
        if self.directory is None:
            return list(self.provider.models)
        if refresh or not self.directory.is_fresh(self.provider.name):
            self.directory.store(self.provider.name, await self._fetch_models())
        configured = {m.id for m in self.provider.models}
        listed = [m for m in self.directory.models(self.provider.name) if m.id not in configured]
        return [*self.provider.models, *listed]

    async def fetch_models(self) -> list[ModelInfo]:
        """Fetch the provider's model catalog without requiring a cache directory."""
        return await self._fetch_models()

    async def _fetch_models(self) -> list[ModelInfo]:
        await self._prepare_auth()
        url = self._base_url.rstrip("/") + self.adapter.models_path
        params: dict[str, str] | None = {}
        found: list[ModelInfo] = []
        async with httpx.AsyncClient(timeout=30, transport=self.transport) as client:
            while params is not None:
                resp = await client.get(url, headers=self._headers(), params=params)
                resp.raise_for_status()
                if self.provider.model_catalog == "github_copilot":
                    page, params = parse_github_copilot_models(resp.json(), sku=self._copilot_sku), None
                elif self.provider.model_catalog == "chatgpt":
                    page, params = parse_chatgpt_models(resp.json()), None
                else:
                    page, params = self.adapter.parse_models(resp.json())
                found.extend(page)
            if self.provider.model_catalog == "ollama":
                await asyncio.gather(*(self._read_ollama_capabilities(client, model) for model in found))
                await self._read_ollama_served_context(client, found)
            elif self._serves_llamacpp(found):
                await self._read_llamacpp_context(client, found)
        return found

    def _serves_llamacpp(self, models: list[ModelInfo]) -> bool:
        """A local server whose list leaves the window out: ask it the llama.cpp way. Any
        other server answers 404 and nothing changes."""
        return self._is_local() and any(m.context is None for m in models)

    def _is_local(self) -> bool:
        host = urlsplit(self._base_url).hostname or ""
        return self.provider.local or host in ("localhost", "127.0.0.1", "::1")

    async def _read_llamacpp_context(self, client: httpx.AsyncClient, models: list[ModelInfo]) -> None:
        """The window llama.cpp serves with, from `/props`: `-c` shared between its slots, not
        the size the model was trained with. Unknown, it was taken for 128k, so an 8k server's
        conversation overflowed before it was ever compacted."""
        try:
            response = await client.get(self._server_url("/props"), headers=self._headers(), timeout=5)
            response.raise_for_status()
            context = response.json()["default_generation_settings"]["n_ctx"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            log.debug("could not read llama.cpp's context from %s: %s", self._base_url, error)
            return
        if isinstance(context, int) and context > 0:
            for model in models:
                model.context = model.context or context

    def _server_url(self, endpoint: str) -> str:
        """A local server's own endpoint (Ollama's `/api/show`) beside its OpenAI-compatible `/v1`."""
        parts = urlsplit(self._base_url)
        path = parts.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[:-3]
        return urlunsplit(parts._replace(path=f"{path}{endpoint}", query="", fragment=""))

    async def _read_ollama_capabilities(self, client: httpx.AsyncClient, model: ModelInfo) -> None:
        """Add metadata Ollama exposes through `/api/show` but not its `/v1/models`."""
        url = self._server_url("/api/show")
        try:
            response = await client.post(url, json={"model": model.id}, headers=self._headers())
            response.raise_for_status()
            shown = response.json()
            capabilities = shown.get("capabilities")
            parameters = str(shown.get("parameters") or "")
        except (httpx.HTTPError, ValueError, AttributeError) as error:
            log.debug("could not read Ollama capabilities for %s: %s", model.id, error)
            return
        # The window Ollama serves the model with, when its Modelfile sets one: past it,
        # Ollama silently drops the start of the conversation. (The architecture's own
        # context_length is what it could do, not what it's served with.)
        if served := re.search(r"^num_ctx\s+(\d+)\s*$", parameters, re.MULTILINE):
            model.context = int(served.group(1))
        if not isinstance(capabilities, list):
            return
        names = {str(capability) for capability in capabilities}
        model.native_tools = "tools" in names
        model.images = "vision" in names
        model.reasoning = "thinking" in names  # what /effort offers for it

    async def _read_ollama_served_context(self, client: httpx.AsyncClient, models: list[ModelInfo]) -> None:
        """The window Ollama serves this client's model with, from `/api/ps`.

        Without a num_ctx in the Modelfile, that's Ollama's own default (4,096 tokens, more with
        OLLAMA_CONTEXT_LENGTH or a large GPU), known only once the model is loaded. Seen in
        review: plain qwen3:4b was taken for its architecture's 262k, so the conversation was
        never compacted while Ollama silently cut its start at 4k. It's loaded here the way
        tinyharness's requests load it (no options): a model another client loaded with a
        larger num_ctx is reloaded at the default by the next such request (seen live)."""
        model = next((m for m in models if m.id in (self.model, f"{self.model}:latest")), None)
        if model is None:
            return
        try:
            # An empty request loads the model without generating anything.
            load = await client.post(
                self._server_url("/api/generate"),
                json={"model": model.id},
                headers=self._headers(),
                timeout=120,
            )
            load.raise_for_status()
            response = await client.get(self._server_url("/api/ps"), headers=self._headers())
            response.raise_for_status()
            served = {
                str(m.get("model") or m.get("name")): int(m["context_length"])
                for m in response.json().get("models", [])
                if m.get("context_length")
            }
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as error:
            log.debug("could not read the context Ollama serves %s with: %s", model.id, error)
            return
        if context := served.get(model.id):
            model.context = context

    async def _ensure_model_list(self) -> None:
        """Load the model list once per client, so requests can use what it says about the model."""
        if self._tried_listing or self.directory is None:
            return
        self._tried_listing = True
        # A local server is asked every time: it answers at once, and may have been restarted
        # with another model or window since yesterday's list.
        if self._is_local() or not self.directory.is_fresh(self.provider.name):
            try:
                await self.list_models(refresh=True)
            except Exception as e:  # listing is an optimization; requests work without it
                log.debug("could not list %s models: %s", self.provider.name, e)

    # -- requests -----------------------------------------------------------------

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        model: str | None = None,
        web_search: bool = False,
        probing: bool = False,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Stream one reply. The last chunk carries `state` when the provider needs data back next turn."""
        await self._prepare_auth()
        await self._ensure_model_list()
        asked = (messages, tools, model)  # as given, to start over if the server takes no tools
        model, route_headers = await self._route(model or self.model)
        adapter = self._adapter(model)
        endpoint = self._endpoint(model)
        owner = f"{self.provider.name}:{model}"
        trace_log = REQUEST_LOG.get()
        original_messages = list(messages) if trace_log else []
        if self.takes_images(model) is False:
            messages = without_images(messages)
        messages, _ = well_formed(messages, valid_id=re.compile(self.provider.tool_id_pattern), owner=owner)
        dropped = dropped_messages(original_messages, messages) if trace_log else []
        system = "\n\n".join(m.content or "" for m in messages if m.role == "system")
        conversation = [m for m in messages if m.role != "system"]
        tools = list(tools or [])
        if tools and not probing and await self.tool_format(model) == "text":
            # This model calls tools better in text: describe them, and send the history as text.
            system = "\n\n".join(filter(None, [system, tools_section(tools)]))
            conversation, tools = as_text(conversation), []
        input_trace = (
            request_messages([*(m for m in messages if m.role == "system"), *conversation])
            if trace_log
            else []
        )
        request = Request(
            model=model,
            system=system,
            messages=conversation,
            tools=tools,
            effort=self.effort_for(model, agent_turn=bool(tools)),
            info=self.model_info(model),
            owner=owner,
            web_search=web_search,
            show_reasoning=self.show_reasoning,
            max_tokens=max_tokens,
            mark_cache=self.provider.prompt_caching == "on" or model in self.marks_cache,
        )
        payload = self._payload(adapter, request)
        no_tools = False  # the server refused the tool definitions: start over in text mode
        if trace_log:
            export_request(system, conversation, trace_log)
        context = context_parts(system, conversation, payload.get("tools")) if trace_log else None
        log.debug("POST %s model=%s messages=%d tools=%d", endpoint, model, len(messages), len(request.tools))

        # Agents started together share one write of their common prefix to the provider's cache.
        writing = "" if self.provider.prompt_caching == "off" else await self.prefixes.enter(request)
        finished = False  # a stream that just stops (a proxy dropping it) isn't a reply
        unreadable = 0  # events that weren't valid JSON: skipped, but said so (text may be missing)
        started = False  # once a chunk has gone out, a failure can't be retried invisibly
        route = ""  # which upstream a router sent this to (OpenRouter names it in every chunk)
        other: list[str] = []  # lines that aren't server-sent events: an error page, say
        busy: LLMError | None = None  # a transient error reported inside the stream, to retry
        attempt = 0  # a refused optional field is sent again without counting as a retry
        while attempt <= self.retries:
            # Cumulative counters and route identify one response, even on an in-stream retry.
            usage: Usage | None = None
            route = ""
            half = ""  # the first half of a character split between two events
            lost = False  # an event that couldn't be read carried a piece of the reply
            calling = False  # the reply calls a tool
            reason: str | None = None  # why it ended, when the provider said
            written = ""  # its text, to find calls written there
            parser = adapter.parser(payload)
            recorded = (
                Attempt(trace_log, self.provider.name, model, input_trace, dropped, payload, context)
                if trace_log
                else None
            )
            status = "interrupted"
            try:
                async with (
                    httpx.AsyncClient(timeout=self._timeouts(), transport=self.transport) as client,
                    client.stream(
                        "POST",
                        endpoint,
                        content=_body(payload),
                        headers={
                            "content-type": "application/json",
                            **self._headers(model, messages),
                            **route_headers,
                        },
                    ) as resp,
                ):
                    if recorded:
                        recorded.status_code = resp.status_code
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode(errors="replace")
                        if recorded:
                            recorded.receive_error(body)
                        body, fields = _validation_error(body)
                        error = _http_error(resp.status_code, body, endpoint, tools=bool(tools))
                        if isinstance(error, ContextOverflowError) and error.limit:
                            self.limits[model] = error.limit
                        if (
                            isinstance(error, ToolsUnsupportedError)
                            and not probing
                            and self.tool_calls == "auto"
                        ):
                            log.warning("%s takes no tool definitions; calling tools in text", endpoint)
                            self._formats[model] = "text"
                            status, no_tools = "http_error", True
                            if recorded:
                                recorded.retry("tools_refused")
                            break
                        # These say what's wrong with the request: sending it again won't help.
                        final = isinstance(error, (ContextOverflowError, ToolsUnsupportedError))
                        if (
                            not final
                            and request.effort == "none"
                            and resp.status_code in (400, 422)
                            and _refused_off(adapter, payload, body, fields)
                        ):
                            # Kept apart from `refused`: the model still takes the other levels.
                            log.warning(
                                "%s can't turn off %s's reasoning; asking for the least", endpoint, model
                            )
                            self.always_reasons.add(model)
                            request.effort = self.effort_for(model, agent_turn=bool(tools))
                            payload = self._payload(adapter, request)
                            status = "http_error"
                            if recorded:
                                recorded.retry("reasoning_off_refused")
                            continue
                        if (
                            not final
                            and resp.status_code in (400, 422)
                            and (refused := _refused(adapter, payload, body, fields))
                        ):
                            # A gateway that doesn't know a field we can do without (seen live:
                            # a gateway and `thinking.block_binding`): drop it, here and from now on.
                            log.warning("%s refused %s; sending without it", endpoint, refused)
                            self.refused.setdefault(model, set()).add(refused)
                            _drop(payload, refused)
                            status = "http_error"
                            if recorded:
                                recorded.retry("optional_field_refused")
                            continue
                        if not final and resp.status_code in RETRY_STATUSES and attempt < self.retries:
                            delay = retry_delay(_retry_after(resp.headers), attempt)
                            log.warning(
                                "%s answered %d; retrying in %.1fs (%d of %d)",
                                endpoint, resp.status_code, delay, attempt + 1, self.retries,
                            )  # fmt: skip
                            status = "http_error"
                            if recorded:
                                recorded.retry("http_retry", delay)
                            await asyncio.sleep(delay)
                            attempt += 1
                            continue
                        status = "http_error"
                        if recorded:
                            recorded.error_type = type(error).__name__
                        raise error
                    other.clear()
                    async for data in _sse_data(resp.aiter_lines(), other):
                        if data == "[DONE]":
                            finished = True
                            break
                        try:
                            event = json.loads(data)
                        except json.JSONDecodeError:
                            unreadable += 1
                            lost = lost or data.lstrip().startswith("{")  # not a keep-alive like `ping`
                            log.debug("unreadable stream event from %s: %.120s", endpoint, data)
                            continue
                        if not isinstance(event, dict):  # `null`, a list: nothing in it for us
                            unreadable += 1
                            continue
                        if writing:
                            self.prefixes.opened(writing)
                            writing = ""
                        if isinstance(event.get("provider"), str):
                            route = event["provider"]
                        usage = read_usage(event, usage)
                        if self.provider.prompt_caching == "auto" and counts_cache_writes(event):
                            self.marks_cache.add(model)
                        if recorded:
                            recorded.receive(event)
                            recorded.route = route
                            response = (
                                event.get("response") or event.get("message") or event.get("interaction")
                            )
                            candidate = event.get("model") or event.get("modelVersion")
                            if not candidate and isinstance(response, dict):
                                candidate = response.get("model")
                            if isinstance(candidate, str):
                                recorded.response_model = candidate
                            source = response if isinstance(response, dict) else event
                            if isinstance(source.get("id"), str):
                                recorded.response_id = source["id"]
                            if usage:
                                recorded.response = {
                                    **{key: getattr(usage, key) for key in COUNTS if usage.known(key)},
                                    **({"cost": usage.cost} if usage.cost is not None else {}),
                                }
                        try:
                            chunks = parser.feed(event)
                        except LLMError as e:  # an error reported inside the stream
                            if started or attempt >= self.retries or not _TRANSIENT.search(str(e)):
                                status = "error"
                                failed = _classify(e)
                                if isinstance(failed, ContextOverflowError) and failed.limit:
                                    self.limits[model] = failed.limit
                                raise failed from None
                            busy = e
                            break
                        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as e:
                            # An event of a shape no API documents: one of these used to end the
                            # turn. Skipped and reported, like bad JSON, except how the reply ended.
                            unreadable += 1
                            lost = True
                            log.debug("unexpected stream event from %s (%s): %.120s", endpoint, e, data)
                            if (ended := parser.outcome(event)) is None:
                                continue
                            chunks = [StreamChunk(finish_reason=ended)]
                        for chunk in chunks:
                            if chunk.finish_reason is not None:
                                chunk.finish_detail = chunk.finish_reason
                                chunk.finish_reason = normalize_finish(chunk.finish_reason)
                                # A second finish event can't undo a cutoff or a refusal.
                                withheld = chunk.finish_reason in ("filtered", "refused")
                                if reason in BLOCKED_FINISH and not withheld:
                                    continue
                                finished, reason = True, chunk.finish_reason
                                if recorded:
                                    recorded.finish = chunk.finish_reason
                            if recorded and (
                                chunk.text or chunk.reasoning or chunk.reasoning_text or chunk.tool_call_delta
                            ):
                                recorded.output(visible=bool(chunk.text))
                                if recorded.text is not None and chunk.text:
                                    recorded.text.append(chunk.text)
                                # Calibration bypasses the loop's assistant record.
                                if probing and recorded.text is not None and chunk.tool_call_delta:
                                    recorded.probe_calls.append(chunk.tool_call_delta)
                            if chunk.text or half:
                                # An emoji can arrive as two halves in two events.
                                text, half = half + chunk.text, ""
                                if chunk.finish_reason is None and "\ud800" <= text[-1] <= "\udbff":
                                    text, half = text[:-1], text[-1]
                                chunk.text = valid_text(text)
                                written += chunk.text
                            calling = calling or chunk.tool_call_delta is not None
                            if chunk.reasoning_text:
                                chunk.reasoning_text = valid_text(chunk.reasoning_text)
                            started = True
                            yield chunk
                if busy is not None:  # "overloaded" before any output: ask again
                    delay = retry_delay(None, attempt)
                    log.warning("%s: %s; retrying in %.1fs", endpoint, busy, delay)
                    busy = None
                    status = "error"
                    if recorded:
                        recorded.retry("provider_busy", delay)
                    await asyncio.sleep(delay)
                    attempt += 1
                    continue
                status = "completed" if finished else "incomplete"
                break
            except httpx.TransportError as e:  # refused, reset, DNS, TLS, timeouts, dropped mid-reply
                status = "transport_error"
                if recorded:
                    recorded.error_type = type(e).__name__
                if not started and attempt < self.retries and isinstance(e, _RETRYABLE_TRANSPORT):
                    delay = retry_delay(None, attempt)
                    log.warning("%s: %s; retrying in %.1fs", endpoint, type(e).__name__, delay)
                    if recorded:
                        recorded.retry("transport_retry", delay)
                    await asyncio.sleep(delay)
                    attempt += 1
                    continue
                failure = describe_network_error(e)
                raise ProviderConnectionError(
                    failure.message, host=failure.host, code=failure.code, slow_reply=failure.slow_reply
                ) from e
            except BaseException as e:
                if recorded:
                    recorded.error_type = type(e).__name__
                raise
            finally:
                if recorded:
                    if (bill := CALL_USAGE.get()) is not None:
                        bill.attempt(self, model, usage, status, route, recorded.response)
                    recorded.end(status)

        if no_tools:
            messages, tools, model = asked
            again = self.stream(messages, tools, model=model, web_search=web_search, max_tokens=max_tokens)
            async with contextlib.aclosing(again):
                async for chunk in again:
                    yield chunk
            return
        if not finished and not started and other:  # a JSON or HTML body instead of a stream
            raise _classify(
                LLMError(f"{endpoint} didn't answer with an event stream: {' '.join(other)[:500]}")
            )
        if unreadable:
            log.warning(
                "%d stream event(s) from %s weren't valid JSON and were skipped; the reply may be "
                "missing some text (run with --debug to see them)",
                unreadable,
                endpoint,
            )
        if not finished:
            raise LLMError(
                f"incomplete response from {endpoint}: the stream ended without a finish event, "
                "so the reply was not added to the conversation. Try again; if it keeps happening, "
                "a proxy or network timeout may be cutting the connection."
            )
        # A call with a piece missing can still be valid JSON, and would write a file with a hole
        # in it; without a reason, the reply may have been cut off. (One that was cut off or
        # withheld says so, and the loop runs nothing from it.)
        if (
            lost
            and reason not in BLOCKED_FINISH
            # Bare and fenced JSON calls have no tag. Every one contains an object.
            and (calling or reason is None or "{" in written or call_start(written) >= 0)
        ):
            raise LLMError(
                f"damaged response from {endpoint}: part of it could not be read, so the reply was "
                "not added to the conversation and nothing in it was run. Try again; if it keeps "
                "happening, the server or a proxy in front of it is sending broken events."
            )
        if (state := parser.state()) is not None:
            yield StreamChunk(state=ReasoningState(request.owner, state))
        if usage is not None or route:
            yield StreamChunk(usage=usage, route=route)

    def _payload(self, adapter: Adapter, request: Request) -> dict[str, Any]:
        """The request body, without the fields this model refused."""
        payload = _merge(adapter.payload(request), self.provider.extra_body)
        for field_path in self.refused.get(request.model, ()):
            _drop(payload, field_path)
        return payload

    def effort_for(self, model: str | None = None, *, agent_turn: bool = True) -> Effort | None:
        """The effort requested from a model, or None when it is left to the model.

        The user's choice comes first; a model that can't turn its reasoning off gets its lowest
        level for "none", and one without the chosen level gets the nearest below it.
        Otherwise the model's own default stands, except that an agent's turn asks for medium where
        reasoning may be off unless asked for. Not the harness's own quick calls (the
        permission classifier, summaries), which have no tools and would only get slower. A
        server that says nothing about effort is sent nothing: some refuse the field, and
        one that did isn't sent it again."""
        model = model or self.model
        info = self.model_info(model)
        if info is not None and info.reasoning is False:
            return None
        known = info.efforts if info is not None else None
        adapter, refused = self._adapter(model), self.refused.get(model, set())
        if self.effort == "none" and adapter.reasoning_off[0] not in refused:
            # Anthropic's switch is separate from its levels, so its list never has "none".
            listed = known is None or "none" in known or adapter.name == "anthropic"
            if listed and model not in self.always_reasons:
                return "none"
        if adapter.effort_field in refused:
            return None
        if self.effort == "none":
            return next((level for level in EFFORTS if known is None or level in known), None)
        if self.effort is not None:
            # A level picked on another model may not exist here: the nearest one below it does.
            asked = EFFORTS[: EFFORTS.index(self.effort) + 1]
            return next((level for level in reversed(asked) if known is None or level in known), None)
        if not agent_turn or info is None or not info.reasoning:
            return None
        return DEFAULT_EFFORT if known is None or DEFAULT_EFFORT in known else None

    async def collect(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        model: str | None = None,
        web_search: bool = False,
        max_tokens: int | None = None,
    ) -> CompletedTurn:
        """Non-streaming convenience: run `stream` to completion."""
        text: list[str] = []
        calls = ToolCallAccumulator()
        finish: str | None = None
        guard = RunawayGuard()
        stream = self.stream(messages, tools, model=model, web_search=web_search, max_tokens=max_tokens)
        async with contextlib.aclosing(stream):
            async for chunk in stream:
                if (why := guard.check(chunk)) is not None:
                    raise RunawayOutputError(why)
                text.append(chunk.text)
                if chunk.tool_call_delta:
                    calls.add(chunk.tool_call_delta)
                finish = chunk.finish_reason or finish
        return CompletedTurn(text="".join(text), tool_calls=calls.calls(), finish_reason=finish)

    async def tool_format(self, model: str | None = None) -> ToolFormat:
        """How `model` calls tools: from the config, the cache, or one probe request."""
        model = model or self.model
        if self.tool_calls in ("native", "text"):
            return self.tool_calls  # type: ignore[return-value]
        info = self.model_info(model)
        if info is not None and info.native_tools is False:
            return "text"
        if model in self._formats:
            return self._formats[model]
        if self.calibration is None:
            return "native"
        owner = f"{self.provider.name}:{model}"
        fmt = self.calibration.get(owner)
        if fmt is None:
            try:
                trace_log = REQUEST_LOG.get()
                if trace_log is None:
                    fmt = await probe(
                        lambda messages, tools: self.stream(messages, tools, model=model, probing=True)
                    )
                else:
                    async with observe_model_call(trace_log, self, model, "calibration"):
                        fmt = await probe(
                            lambda messages, tools: self.stream(messages, tools, model=model, probing=True)
                        )
            except ToolsUnsupportedError as e:
                # For this session only: the server may be restarted with its parser on. Seen
                # in review: this was taken as native, and every request after it failed.
                log.info("%s takes no tool definitions, so tools are called in text: %s", owner, e)
                self._formats[model] = "text"
                return "text"
            except Exception as e:  # can't tell: use the interface, and try again next session
                log.info("tool-call probe for %s failed: %s", owner, e)
                self._formats[model] = "native"
                return "native"
            self.calibration.put(owner, fmt)
            log.info("%s calls tools %s", owner, "through the API" if fmt == "native" else "in text")
        self._formats[model] = fmt
        return fmt

    async def one_shot(
        self,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        web_search: bool = False,
        max_tokens: int | None = None,
        after: list[Message] | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> str:
        """The text of one reply. `after` and `tools`: ask at the end of this conversation, as
        it was last sent, so that the provider reads it from its cache."""
        messages = [Message(role="system", content=system)] if system else []
        messages += after or []
        messages.append(Message(role="user", content=prompt))
        trace_log = REQUEST_LOG.get()
        selected = model or self.model
        if trace_log is None:
            return (
                await self.collect(messages, tools, model=model, web_search=web_search, max_tokens=max_tokens)
            ).text
        kind = "search_digest" if web_search else getattr(identity.CURRENT.get(), "role", "auxiliary")
        async with observe_model_call(trace_log, self, selected, kind):
            return (
                await self.collect(messages, tools, model=model, web_search=web_search, max_tokens=max_tokens)
            ).text

    @property
    def small_model(self) -> str:
        """This provider's cheap model, for background work (e.g. WebSearch digests)."""
        return self.provider.small_model or self.model

    async def one_shot_small(
        self,
        prompt: str,
        *,
        system: str | None = None,
        web_search: bool = False,
        model: str | None = None,
    ) -> str:
        """`one_shot` on a background model. If it refuses, the main model answers instead."""
        small = model or self.small_model
        if small != self.model:
            try:
                return await self.one_shot(prompt, system=system, model=small, web_search=web_search)
            except ProviderConnectionError:
                raise  # the network is down for both
            except LLMError:
                pass
        return await self.one_shot(prompt, system=system, web_search=web_search)

    @property
    def supports_web_search(self) -> bool:
        """Whether this provider has its own web search tool the model can use."""
        return bool(self.provider.web_search)

    async def ping(self, model: str | None = None) -> Ping:
        """The cheapest possible request, to check the key and that the model can be used."""
        await self._prepare_auth()
        await self._ensure_model_list()
        try:
            model, route_headers = await self._route(model or self.model)
        except AuthenticationError as e:
            return Ping(ok=False, status=None, message=str(e))
        adapter = self._adapter(model)
        endpoint = self._endpoint(model)
        payload = adapter.ping_payload(model)
        try:
            async with httpx.AsyncClient(timeout=30.0, transport=self.transport) as client:
                while True:
                    resp = await client.post(
                        endpoint, json=payload, headers={**self._headers(model), **route_headers}
                    )
                    refused = (
                        _refused(adapter, payload, *_validation_error(resp.text))
                        if resp.status_code in (400, 422)
                        else None
                    )
                    if refused is None:
                        break
                    self.refused.setdefault(model, set()).add(refused)
                    _drop(payload, refused)
        except httpx.TransportError as e:
            return Ping(ok=False, status=None, message=describe_network_error(e).message)
        if resp.status_code == 200:
            return Ping(ok=True, status=200, message="auth ok")
        return Ping(ok=False, status=resp.status_code, message=_error_message(resp.text))


@dataclass(frozen=True)
class Ping:
    ok: bool
    status: int | None  # None: no answer (network error or timeout)
    message: str

    @property
    def model_unusable(self) -> bool:
        """The provider clearly said this model can't be used here (as opposed to a
        network hiccup, a server error, or the test request itself being off)."""
        if self.status == 404:
            return True
        return self.status in (400, 403, 422) and "model" in self.message.lower()

    @property
    def bad_key(self) -> bool:
        """The provider rejected the API key (Gemini says so with a 400)."""
        if self.status == 401:
            return True
        return self.status in (400, 403) and bool(_BAD_KEY.search(self.message))


_BAD_KEY = re.compile(r"api[ _-]?key|unauthori[sz]ed|authenticat|credential", re.IGNORECASE)


def _error_message(body: str) -> str:
    """The human-readable part of an error body, whatever the provider's JSON shape."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return body.strip()[:300]
    error = data.get("error", data) if isinstance(data, dict) else data
    if isinstance(error, dict):
        return str(error.get("message") or json.dumps(error))[:300]
    return str(error)[:300]


def is_transient(error: LLMError) -> bool:
    """Whether asking again could succeed: a dropped connection or a busy provider."""
    return isinstance(error, ProviderConnectionError) or bool(_TRANSIENT.search(str(error)))


def _overflows(text: str) -> bool:
    """Whether an error says the conversation is too long for the model."""
    if _OVERFLOW.search(text):
        return True
    return bool(_TOO_MANY_TOKENS.search(text)) and not _NOT_OVERFLOW.search(text)


def _overflow(message: str, detail: str) -> ContextOverflowError:
    """A ContextOverflowError with the window `detail` states, if it does."""
    limit = None
    if match := _STATED_LIMIT.search(detail):
        limit = int(next(g for g in match.groups() if g).replace(",", "") or 0)
    return ContextOverflowError(message, limit=limit if limit and limit >= MIN_STATED_LIMIT else None)


def _http_error(status: int, body: str, endpoint: str, *, tools: bool = False) -> LLMError:
    """The error for an HTTP status and body. `tools`: the request had tool definitions."""
    if status in (401, 403):
        return LLMError(
            f"auth error {status} from {endpoint}; check that your API key is set and valid. Response: {body[:500]}"
        )
    if status in (400, 422) and _NO_IMAGES.search(body):
        return ImagesUnsupportedError(f"this model takes no images: {body[:300]}")
    if status in (400, 413, 422) and _IMAGE_TOO_LARGE.search(body):
        return ImageTooLargeError(f"an image is too large for this model: {body[:300]}")
    # (llama.cpp and some gateways answer 500 for both of these.)
    if status in (400, 413, 422, 500) and _overflows(body):
        return _overflow(f"the conversation is too long for this model: {body[:300]}", body)
    if tools and status in (400, 404, 422, 500, 501) and _NO_TOOLS.search(body):
        return ToolsUnsupportedError(f"this server takes no tool definitions for the model: {body[:300]}")
    if status == 413 or (status in (400, 422) and _REQUEST_TOO_LARGE.search(body)):
        return RequestTooLargeError(f"the request is too large for this provider: {body[:300]}")
    return LLMError(f"LLM error {status}: {body[:500]}")


def _classify(e: LLMError) -> LLMError:
    """An error reported inside the stream, as the specific kind the loop can recover from."""
    text = str(e)
    if _NO_IMAGES.search(text):
        return ImagesUnsupportedError(text)
    if _IMAGE_TOO_LARGE.search(text):
        return ImageTooLargeError(text)
    return _overflow(text, text) if _overflows(text) else e


def _validation_error(body: str) -> tuple[str, set[str] | None]:
    """Keep validation messages and exact field paths. The input can echo the entire request."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return body, None
    detail = data.get("detail") if isinstance(data, dict) else None
    if not isinstance(detail, list):
        return body, None
    fields = set()
    messages = []
    for item in detail:
        if not isinstance(item, dict) or not isinstance(item.get("loc"), list):
            continue
        path = ".".join(map(str, item["loc"]))
        messages.append(f"{path}: {item.get('msg', '')}")
        if path and path != "body":
            field = re.sub(r"\.\d+(?=\.|$)", "[]", path.removeprefix("body."))
            fields.add(field)
            # A value error on a shared object can concern just one of its children.
            if item.get("type") in ("extra_forbidden", "value_error.extra"):
                fields.add(field + ".*")
    return ("\n".join(messages), fields or None) if messages else (body, None)


def _reported(path: str, fields: set[str]) -> bool:
    """Match the field itself or an explicitly forbidden parent object."""
    if path in fields:
        return True
    return "[]" not in path and any(path[:i] + ".*" in fields for i, char in enumerate(path) if char == ".")


def _refused(adapter: Adapter, payload: dict[str, Any], body: str, fields: set[str] | None) -> str | None:
    """The optional field the error names, if the request has it."""
    for path in adapter.optional:
        key = path.rsplit(".", 1)[-1]
        holders = _holders(payload, path)
        named = (
            _reported(path, fields)
            if fields is not None
            else _names(body, path, key, adapter.refusals.get(path))
        )
        if named and any(key in node for node in holders):
            return f"{path}>{new}" if (new := adapter.renamed.get(path)) and new in body else path
    return None


def _refused_off(adapter: Adapter, payload: dict[str, Any], body: str, fields: set[str] | None) -> bool:
    """Whether a 400 says this model's reasoning can't be turned off.

    It must name the field in full, or say so in words, as OpenRouter does: "Reasoning is
    mandatory for this endpoint and cannot be disabled.". The last part of a path isn't enough:
    every Anthropic error has a "type", whatever it is about. Nor is any mention of thinking:
    errors about saved thinking blocks have one too."""
    path, value = adapter.reasoning_off
    key = path.rsplit(".", 1)[-1]
    if not any(node.get(key) == value for node in _holders(payload, path)):
        return False
    if fields is not None:
        return _reported(path, fields)
    field = r"[\"'\]]*[.,/]\s*[\"'\[]*".join(map(re.escape, path.split(".")))  # a.b, or "a", "b"
    words = (
        r"\b(reasoning|thinking) (is (mandatory|required|always (on|enabled))|can(no|')t be (disabled|turned off))"
        r"|\b(not|n't|cannot) (support |allow )?(disabl\w+|turn\w* off) (reasoning|thinking)\b"
    )
    return bool(re.search(rf"((?<![\w.])|(?<=\bbody\.)){field}\b|{words}", body, re.IGNORECASE))


def _names(body: str, path: str, key: str, wording: str | None) -> bool:
    """Whether an error is about the field `key`. A name like `block_binding` is enough by
    itself; an ordinary word ("include", "usage", "effort") must be written as a field."""
    if wording and re.search(wording, body, re.IGNORECASE):
        return True
    name = re.escape(key)
    if "_" in key:
        return bool(re.search(rf"\b{name}\b", body))
    return path in body or bool(
        re.search(
            rf"""['"`.]{name}['"`:\[]|\b(parameter|field|argument|property|key)s?\W{{1,3}}{name}\b"""
            rf"|\b{name}: extra inputs",
            body,
            re.IGNORECASE,
        )
    )


def _drop(payload: dict[str, Any], refused: str) -> None:
    """Take a refused field out of a request, or give it its newer name (`old>new`)."""
    path, _, new = refused.partition(">")
    key = path.rsplit(".", 1)[-1]
    for node in _holders(payload, path):
        if key in node:
            value = node.pop(key)
            if new:
                node[new] = value
    if "." in path and payload.get(parent := path.split(".")[0]) == {}:
        del payload[parent]  # an empty `reasoning: {}` isn't what the request had before


def _holders(payload: dict[str, Any], path: str) -> list[dict[str, Any]]:
    """The objects that hold the field at `path` (`tools[].x`: every tool)."""
    nodes: list[Any] = [payload]
    for part in path.split(".")[:-1]:
        name, each = part.removesuffix("[]"), part.endswith("[]")
        found = [node.get(name) for node in nodes if isinstance(node, dict)]
        nodes = [item for value in found if isinstance(value, list) for item in value] if each else found
        nodes = [node for node in nodes if isinstance(node, (dict, list))]
    return [node for node in nodes if isinstance(node, dict)]


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge a provider's `extra_body` into a request."""
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _chatgpt_token_is_fresh(profile: dict[str, Any]) -> bool:
    """Whether this profile can safely start another request without token rotation."""
    token = profile.get("access_token")
    expires_at = profile.get("expires_at")
    return (
        isinstance(token, str)
        and bool(token)
        and isinstance(expires_at, int | float)
        and expires_at > time.time() + 300
    )
