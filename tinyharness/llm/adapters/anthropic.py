"""Anthropic Messages (`POST /v1/messages`).

- Thinking: `thinking: {type: "adaptive"}` when the model list says the model
  supports it, with effort in `output_config`. Thinking blocks come back signed
  and are sent back unchanged (the whole reply's content blocks are kept).
- Signed thinking is bound to everything before it, so any edit to earlier
  messages (our compaction, or switching models) would invalidate it. We opt in to
  `prefix_mismatch_behavior: "drop_block"` so the API drops such blocks instead of
  rejecting the request (unless the provider sets `block_binding = false`: some
  gateways reject the field).
- Progress notes: what the model writes between tool calls ("Found it; now checking each
  slide") comes back as `thinking` blocks, empty unless asked for. We ask for
  `display: "updates"` and turn those notes back into text, as older models sent them;
  with reasoning shown (ctrl+t) we ask for `"summarized"`, reasoning and notes together.
  Seen live: a recent model checked a deck's slides for five minutes without a word.
- Tool input streams as the model writes it (`eager_input_streaming` on each tool). By
  default the API holds a tool call's input back and sends it in one burst at the end:
  seen live, a 25,000-character Write arrived after 87 seconds of silence, which looked
  stuck. A reply cut off mid-call can then carry incomplete input; the loop never runs a
  call from a reply cut off at the output limit, and bad JSON comes back as a tool error.
- Caching: the top-level `cache_control` lets the API place a breakpoint at the end of the
  conversation; the system prompt has its own.
"""

from __future__ import annotations

import json
from typing import Any

from tinyharness.agent.history import Image
from tinyharness.llm.adapters.base import Adapter, StreamParser, parse_arguments
from tinyharness.llm.types import LLMError, ModelInfo, Request, StreamChunk

API_VERSION = "2023-06-01"
BETAS = "thinking-binding-controls-2026-08-01,thinking-display-updates-2026-08-18"
WEB_SEARCH_TOOL = "web_search_20250305"  # runs on Anthropic's side; results come back as blocks
DEFAULT_MAX_TOKENS = 16_000  # used only when the model list hasn't told us the model's limit


CACHE = {"type": "ephemeral"}


class AnthropicAdapter(Adapter):
    name = "anthropic"
    request_path = "/messages"
    optional = (
        "thinking.display",
        "thinking.block_binding",
        "tools[].eager_input_streaming",
        "cache_control",
        "system[].cache_control",
        "output_config.effort",
    )
    effort_field = "output_config.effort"
    reasoning_off = ("thinking.type", "disabled")

    def headers(self, api_key: str) -> dict[str, str]:
        return {"x-api-key": api_key, "anthropic-version": API_VERSION, "anthropic-beta": BETAS}

    def payload(self, request: Request) -> dict[str, Any]:
        info = request.info or ModelInfo(id=request.model)
        payload: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens or info.max_output or DEFAULT_MAX_TOKENS,
            "messages": _messages(request),
            "stream": True,
        }
        if request.system:
            payload["system"] = request.system
        if self.provider.prompt_caching != "off":
            payload["cache_control"] = dict(CACHE)
            # The automatic breakpoint sits at the conversation's end, where no other
            # conversation matches it. These let teammates and new sessions read the prompt.
            payload["system"] = [
                {"type": "text", "text": part, "cache_control": dict(CACHE)} for part in request.system_parts
            ]
            if not payload["system"]:
                del payload["system"]
        if request.tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                    "eager_input_streaming": True,
                }
                for t in request.tools
            ]
        if request.effort == "none":
            if info.adaptive_thinking is not False:  # the others don't think unless asked to
                payload["thinking"] = {"type": "disabled"}
        elif info.adaptive_thinking:
            payload["thinking"] = {
                "type": "adaptive",
                "display": "summarized" if request.show_reasoning else "updates",
            }
            if self.provider.block_binding:
                payload["thinking"]["block_binding"] = {"prefix_mismatch_behavior": "drop_block"}
        if request.effort not in (None, "none") and (info.efforts is None or request.effort in info.efforts):
            payload["output_config"] = {"effort": request.effort}
        if request.web_search:
            self.add_web_search(payload)
        return payload

    def add_web_search(self, payload: dict[str, Any]) -> None:
        payload.setdefault("tools", []).append({"type": WEB_SEARCH_TOOL, "name": "web_search", "max_uses": 5})

    def parser(self, payload: dict[str, Any]) -> StreamParser:
        return _AnthropicParser(notes=(payload.get("thinking") or {}).get("display") == "updates")

    def ping_payload(self, model: str) -> dict[str, Any]:
        return {"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "ping"}]}

    def parse_models(self, body: dict[str, Any]) -> tuple[list[ModelInfo], dict[str, str] | None]:
        models = []
        for item in body.get("data") or []:
            caps = item.get("capabilities") or {}
            thinking = (caps.get("thinking") or {}).get("types") or {}
            effort = caps.get("effort") or {}
            efforts = frozenset(k for k, v in effort.items() if isinstance(v, dict) and v.get("supported"))
            models.append(
                ModelInfo(
                    id=item["id"],
                    label=item.get("display_name", ""),
                    context=item.get("max_input_tokens") or None,
                    max_output=item.get("max_tokens") or None,
                    adaptive_thinking=bool((thinking.get("adaptive") or {}).get("supported"))
                    if caps
                    else None,
                    efforts=(efforts if effort.get("supported") else frozenset()) if caps else None,
                )
            )
        more = {"after_id": body["last_id"]} if body.get("has_more") and body.get("last_id") else None
        return models, more


def _messages(request: Request) -> list[dict[str, Any]]:
    """Tool results go in a user message; consecutive user-side content is merged into one."""
    out: list[dict[str, Any]] = []

    def user(block: dict[str, Any]) -> None:
        if out and out[-1]["role"] == "user":
            out[-1]["content"].append(block)
        else:
            out.append({"role": "user", "content": [block]})

    for m in request.messages:
        if m.role == "tool":
            content: str | list[dict[str, Any]] = m.content or ""
            if m.images:  # Anthropic takes pictures inside a tool result
                content = [{"type": "text", "text": m.content or ""}, *map(_image, m.images)]
            user({"type": "tool_result", "tool_use_id": m.tool_call_id, "content": content})
        elif m.role == "assistant":
            blocks = request.echo(m)
            if blocks is None:
                blocks = [{"type": "text", "text": m.content}] if m.content else []
                blocks += [
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": parse_arguments(c.arguments)}
                    for c in m.tool_calls
                ]
            out.append({"role": "assistant", "content": blocks})
        else:
            user({"type": "text", "text": m.content or ""})
            for image in m.images:
                user(_image(image))
    return out


def _image(image: Image) -> dict[str, Any]:
    return {"type": "image", "source": {"type": "base64", "media_type": image.media_type, "data": image.data}}


class _AnthropicParser(StreamParser):
    def __init__(self, *, notes: bool = False) -> None:
        self.notes = notes  # under display "updates", thinking text is a progress note, not reasoning
        self.wrote = False  # text has gone out: a note after it starts a new paragraph
        self.blocks: dict[int, dict[str, Any]] = {}
        self.json: dict[int, list[str]] = {}
        self.stop_reason: str | None = None

    def feed(self, event: dict[str, Any]) -> list[StreamChunk]:
        match event.get("type"):
            case "content_block_start":
                index, block = event["index"], dict(event["content_block"])
                self.blocks[index] = block
                if block["type"] in ("thinking", "redacted_thinking"):
                    return [StreamChunk(reasoning=True)]
                if block["type"] == "tool_use":
                    block.pop("input", None)
                    self.json[index] = []
                    return [
                        StreamChunk(
                            tool_call_delta={
                                "index": index,
                                "id": block["id"],
                                "function": {"name": block["name"]},
                            }
                        )
                    ]
            case "content_block_delta":
                return self._delta(event["index"], event["delta"])
            case "content_block_stop":
                block = self.blocks.get(event["index"], {})
                if block.get("type") == "tool_use":
                    block["input"] = parse_arguments("".join(self.json.get(event["index"], [])))
            case "message_delta":
                if reason := (event.get("delta") or {}).get("stop_reason"):
                    self.stop_reason = reason
                    return [StreamChunk(finish_reason=reason)]
            case "message_stop" if self.stop_reason is None:  # the end, even without a reason
                return [StreamChunk(finish_reason="end_turn")]
            case "error":
                error = event.get("error") or {}
                raise LLMError(f"LLM error: {error.get('message', json.dumps(error))}")
        return []

    def _delta(self, index: int, delta: dict[str, Any]) -> list[StreamChunk]:
        block = self.blocks.setdefault(index, {})
        match delta.get("type"):
            case "text_delta":
                block["text"] = block.get("text", "") + delta["text"]
                self.wrote = self.wrote or bool(delta["text"])
                return [StreamChunk(text=delta["text"])]
            case "input_json_delta" if block.get("type") == "tool_use":  # not server-side tools
                self.json.setdefault(index, []).append(delta["partial_json"])
                return [
                    StreamChunk(
                        tool_call_delta={"index": index, "function": {"arguments": delta["partial_json"]}}
                    )
                ]
            case "thinking_delta":
                first = not block.get("thinking")
                block["thinking"] = block.get("thinking", "") + delta["thinking"]
                if self.notes and delta["thinking"]:  # the block itself is sent back unchanged
                    text = ("\n\n" if first and self.wrote else "") + delta["thinking"]
                    self.wrote = True
                    return [StreamChunk(text=text)]
                return [StreamChunk(reasoning_text=delta["thinking"])]
            case "signature_delta":
                block["signature"] = delta["signature"]
        return []

    def state(self) -> Any:
        """The reply's content blocks, kept only when it has thinking to send back."""
        for index, block in self.blocks.items():
            # A reply cut off at the output limit never closes its last block, so a tool call
            # there never got its `input`; the API requires one. Seen live: the next request
            # failed with `tool_use.input: Field required`, ending the turn.
            if block.get("type") == "tool_use" and "input" not in block:
                block["input"] = parse_arguments("".join(self.json.get(index, [])))
        blocks = [self.blocks[i] for i in sorted(self.blocks)]
        if any(b.get("type") in ("thinking", "redacted_thinking") for b in blocks):
            return blocks
        return None
