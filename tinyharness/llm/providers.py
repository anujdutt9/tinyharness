"""Model providers: the built-in catalog and user-defined gateways.

The catalog lives in `providers.toml` next to this file and holds only how to
connect to each provider. Which models exist, and what they support, comes from
the provider itself (see models.py). A user's config can add a provider or adjust
a built-in one with a `[providers.<name>]` table:

    [providers.gateway]            # any OpenAI-compatible endpoint
    base_url = "https://llm.internal.example.com/v1"
    api_key_env = "GATEWAY_KEY"
    default_model = "claude-sonnet-5"

    [providers.local]              # a self-hosted server (vLLM, Ollama...) that needs no key
    base_url = "http://127.0.0.1:8000/v1"

    [providers.openrouter]         # built-ins merge: this only changes one field
    small_model = "google/gemini-3.5-flash-lite"
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator

from tinyharness.llm.types import ModelInfo

CATALOG_PATH = Path(__file__).with_name("providers.toml")
DEFAULT_CONTEXT = 128_000  # when neither the provider nor the config says otherwise

Api = Literal["chat", "responses", "anthropic", "gemini"]
AuthMethod = Literal["api_key", "openrouter", "github_copilot", "chatgpt"]


class Provider(BaseModel):
    _api_key: str = PrivateAttr(default="")
    _api_key_source: str = PrivateAttr(default="")
    _auth_data: dict[str, Any] = PrivateAttr(default_factory=dict)

    name: str
    label: str = ""
    api: Api = "chat"  # wire format; see tinyharness/llm/adapters
    base_url: str
    api_key_env: str = ""  # empty: the endpoint needs no key (a local vLLM or Ollama)
    key_url: str = ""
    auth_methods: list[AuthMethod] = Field(default_factory=list)
    local: bool = False  # a well-known local runtime; setup discovers its live models
    endpoint_setup: bool = False  # setup asks for an OpenAI-compatible gateway URL and optional key
    auth_refresh: Literal["", "github_copilot", "chatgpt"] = ""
    model_catalog: Literal["default", "github_copilot", "ollama", "chatgpt"] = "default"
    request_headers: Literal["default", "github_copilot"] = "default"
    request_profile: Literal["default", "chatgpt_plan"] = "default"
    default_model: str = ""
    small_model: str = ""  # cheap model for background work (classifier, WebSearch digests)
    extra_headers: dict[str, str] = Field(default_factory=dict)
    extra_body: dict[str, Any] = Field(default_factory=dict)  # merged into every request
    # Send who is calling (session, agent, parent agent, role) as X-* headers on every
    # request: for a gateway of your own that admits, queues or bills per session and agent
    # (tinyharness/llm/identity.py). Off: no provider gets them unless you ask.
    send_ids: bool = False
    # Marking what to cache (Anthropic's `cache_control` breakpoints; OpenAI, DeepSeek, vLLM and
    # others cache a repeated prefix unasked). "on": always; "off": never; "auto": always on the
    # Anthropic API, and on a chat gateway once its replies show it has such a cache behind it.
    prompt_caching: Literal["auto", "on", "off"] = "auto"
    # Anthropic API only: ask for `thinking.block_binding` so signed thinking blocks that no
    # longer match the history are dropped, not rejected. Anthropic accepts it; some
    # compatible gateways reject it.
    block_binding: bool = True
    effort_param: str = "reasoning_effort"  # chat API only: where the reasoning effort goes
    # The provider's own web search: true for APIs with a built-in search tool, a table
    # merged into the request for chat providers that switch it on another way, false: none.
    web_search: bool | dict[str, Any] = False
    models: list[ModelInfo] = Field(default_factory=list)  # for endpoints without a model list
    # Tool-call ids this API accepts; ids that don't match (another provider's, after a
    # model switch) are replaced in requests. The default is what Anthropic requires.
    tool_id_pattern: str = r"[A-Za-z0-9_-]{1,64}"

    @field_validator("models", mode="before")
    @classmethod
    def _accept_plain_ids(cls, v: Any) -> Any:
        """`models = ["a", "b"]` is shorthand for `[{id = "a"}, {id = "b"}]`."""
        return [{"id": m} if isinstance(m, str) else m for m in v or []]

    @field_validator("api_key_env")
    @classmethod
    def _looks_like_a_variable_name(cls, v: str) -> str:
        if v and not v.replace("_", "").isalnum():
            raise ValueError(
                "api_key_env is the NAME of an environment variable (e.g. MY_API_KEY), "
                "not the key itself. Put the key in your environment or a .env file."
            )
        return v

    @model_validator(mode="after")
    def _fill_defaults(self) -> Provider:
        if not self.label:
            self.label = self.name
        if not self.default_model and self.models:
            self.default_model = self.models[0].id
        if not self.small_model:
            self.small_model = self.default_model
        if not self.auth_methods and self.api_key_env:
            self.auth_methods = ["api_key"]
        return self

    @property
    def api_key(self) -> str:
        return self._api_key

    @property
    def api_key_source(self) -> str:
        """Describe where the resolved key came from without exposing its value."""
        return self._api_key_source

    def set_api_key(self, value: str, source: str) -> None:
        """Set the single resolved credential used for this provider."""
        self._api_key = value
        self._api_key_source = source if value else ""

    @property
    def auth_data(self) -> dict[str, Any]:
        """Provider-specific renewable credential metadata, never serialized into config."""
        return dict(self._auth_data)

    def set_auth_data(self, value: dict[str, Any]) -> None:
        """Attach protected credential metadata loaded from auth.json."""
        self._auth_data = dict(value)

    @property
    def needs_key(self) -> bool:
        return bool(self.api_key_env)

    @property
    def has_key(self) -> bool:
        """Ready to use: its key is set, or it needs none."""
        if self.auth_refresh == "chatgpt":
            return bool(self.api_key and self._auth_data.get("refresh_token"))
        if self.endpoint_setup:
            return bool(self.default_model)
        return not self.needs_key or bool(self.api_key)


def load_catalog(overrides: dict[str, dict[str, Any]] | None = None) -> dict[str, Provider]:
    """Built-in providers merged with the user's `[providers.*]` tables.

    For a built-in, the user's fields replace the catalog's, except tables (`extra_body`,
    `extra_headers`), which are merged key by key: adding OpenRouter routing preferences
    mustn't drop the built-in caching and cost settings. A new name defines a new provider
    (it needs at least `base_url`; `api_key_env` too unless it needs no key).
    """
    with CATALOG_PATH.open("rb") as f:
        raw: dict[str, dict[str, Any]] = tomllib.load(f)
    for name, fields in (overrides or {}).items():
        _merge(raw.setdefault(name, {}), fields)
    return {name: Provider(name=name, **fields) for name, fields in raw.items()}


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> None:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
