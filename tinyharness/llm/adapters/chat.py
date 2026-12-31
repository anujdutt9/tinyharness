"""OpenAI Chat Completions (`POST /chat/completions`).

The format most providers accept: OpenRouter, DeepSeek, Mistral, Groq and nearly
every gateway. Providers extend it with their own reasoning fields, which must be
sent back unchanged on the next request. All three variants are kept:

    reasoning_details   OpenRouter (list of typed items, some signed)
    reasoning_content   DeepSeek (text)
    reasoning           Groq, vLLM, Ollama (text)
    content: [chunks]   Mistral ("thinking" and "text" chunks in one list)

OpenRouter streams `reasoning` too, as a readable copy of `reasoning_details`; it's
sent back only when a reply had nothing else, so the same reasoning never goes twice.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, ClassVar

from tinyharness.agent.history import Image
from tinyharness.llm.adapters.base import Adapter, StreamParser, json_arguments
from tinyharness.llm.providers import Provider
from tinyharness.llm.types import LLMError, Request, StreamChunk


class ChatAdapter(Adapter):
    name = "chat"
    request_path = "/chat/completions"
    optional: tuple[str, ...] = (
        "stream_options",
        "max_tokens",
        "max_completion_tokens",
        "reasoning_effort",
        "reasoning.effort",
        "cache_control",
        "messages[].content[].cache_control",
        "messages[].content[].prompt_cache_breakpoint",
        "prompt_cache_key",
        "usage",
    )
    renamed: ClassVar = {"max_tokens": "max_completion_tokens"}  # OpenAI's reasoning models

    def __init__(self, provider: Provider) -> None:
        super().__init__(provider)
        self.effort_field = provider.effort_param
        self.reasoning_off = (provider.effort_param, "none")
        self.optional = tuple(dict.fromkeys((*self.optional, provider.effort_param)))

    def payload(self, request: Request) -> dict[str, Any]:
        messages: list[dict[str, Any]] = (
            [{"role": "system", "content": request.system}] if request.system else []
        )
        pending: list[Image] = []  # from tool results: tool messages are text-only here
        for m in request.messages:
            if m.role == "tool":
                messages.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content or ""})
                pending += m.images
                continue
            _flush_images(messages, pending)
            if m.role == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
                if m.tool_calls:
                    msg["tool_calls"] = [
                        dataclasses.replace(c, arguments=json_arguments(c.arguments)).to_dict()
                        for c in m.tool_calls
                    ]
                msg.update(request.echo(m) or {})
                messages.append(msg)
            elif m.images:
                parts = [{"type": "text", "text": m.content or ""}, *map(_image_part, m.images)]
                messages.append({"role": "user", "content": parts})
            else:
                messages.append({"role": "user", "content": m.content or ""})
        _flush_images(messages, pending)
        if request.mark_cache:
            _mark_cache(messages, request.system_parts)

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},  # token counts in the last chunk
        }
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in request.tools
            ]
        if request.max_tokens:
            payload["max_tokens"] = request.max_tokens
        if request.effort:
            _set_path(payload, self.provider.effort_param, request.effort)
        if self.provider.prompt_caching == "on":
            payload["prompt_cache_key"] = request.cache_key
        if request.web_search:
            self.add_web_search(payload)
        return payload

    def add_web_search(self, payload: dict[str, Any]) -> None:
        if not isinstance(self.provider.web_search, dict):
            raise NotImplementedError
        payload.update(self.provider.web_search)

    def parser(self, payload: dict[str, Any]) -> StreamParser:
        return _ChatParser()

    def ping_payload(self, model: str) -> dict[str, Any]:
        return {"model": model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}


def _mark_cache(messages: list[dict[str, Any]], system: list[str]) -> None:
    """Cache breakpoints after each part of the system prompt and at the conversation's end."""
    mark = {"cache_control": {"type": "ephemeral"}}
    if system:  # OpenAI's newer models have a field of their own; each kind ignores the other's
        both = {**mark, "prompt_cache_breakpoint": {"mode": "explicit"}}
        messages[0]["content"] = [{"type": "text", "text": part, **both} for part in system]
    last = messages[-1]
    if last["role"] in ("user", "tool") and last["content"]:
        if isinstance(last["content"], str):
            last["content"] = [{"type": "text", "text": last["content"], **mark}]
        else:
            last["content"][-1].update(mark)


def _image_part(image: Image) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": image.data_url()}}


def _flush_images(messages: list[dict[str, Any]], pending: list[Image]) -> None:
    """Images from a batch of tool results, in a user message after all of them (nothing
    may come between the tool messages that answer one assistant turn)."""
    if pending:
        names = ", ".join(image.name or "image" for image in pending)
        text = {"type": "text", "text": f"The images from the tool results above: {names}"}
        messages.append({"role": "user", "content": [text, *map(_image_part, pending)]})
        pending.clear()


def _set_path(payload: dict[str, Any], dotted: str, value: Any) -> None:
    """Set `a.b.c` in a nested dict: providers disagree on where the effort goes."""
    *parents, leaf = dotted.split(".")
    for key in parents:
        payload = payload.setdefault(key, {})
    payload[leaf] = value


THINK, END_THINK = "<think>", "</think>"
MAX_BLANKS = 32  # whitespace that can come before <think>


class _ChatParser(StreamParser):
    def __init__(self) -> None:
        self.text: list[str] = []
        self.reasoning_content: list[str] = []
        self.reasoning: list[str] = []  # the plain `reasoning` field
        self.reasoning_details: dict[int, dict[str, Any]] = {}
        self.thinking_chunks: list[str] = []  # Mistral
        self.reasoning_seen = False
        self.held = ""  # the start of the reply while it could still be "<think>"
        self.thinking: bool | None = None  # inside <think>; None: the reply hasn't begun

    def feed(self, event: dict[str, Any]) -> list[StreamChunk]:
        if error := event.get("error"):  # OpenRouter reports mid-stream errors this way
            raise LLMError(f"LLM error: {error.get('message', error) if isinstance(error, dict) else error}")
        if event.get("object") == "error":  # ...and vLLM this way
            raise LLMError(f"LLM error: {event.get('message', event)}")
        choices = event.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return []
        delta = choices[0].get("delta") or {}
        finish = choices[0].get("finish_reason")
        chunks: list[StreamChunk] = []

        content = delta.get("content")
        if isinstance(content, list):  # Mistral: typed chunks
            for part in content:
                if part.get("type") == "thinking":
                    self.thinking_chunks.extend(t.get("text", "") for t in part.get("thinking") or [])
                elif part.get("type") == "text" and part.get("text"):
                    chunks.append(self._text(part["text"]))
        elif content or (finish and self.held):
            chunks.extend(self._inline_thinking(content or "", last=bool(finish)))

        reasoning = bool(
            delta.get("reasoning")  # OpenRouter's readable reasoning text
            or delta.get("reasoning_content")
            or delta.get("reasoning_details")
            or (isinstance(content, list) and any(p.get("type") == "thinking" for p in content))
        )
        if reasoning and not self.reasoning_seen:
            self.reasoning_seen = True
            chunks.insert(0, StreamChunk(reasoning=True))
        if readable := _readable_reasoning(delta, content):
            chunks.insert(1 if reasoning else 0, StreamChunk(reasoning_text=readable))
        if delta.get("reasoning_content"):
            self.reasoning_content.append(delta["reasoning_content"])
        if isinstance(delta.get("reasoning"), str):
            self.reasoning.append(delta["reasoning"])
        for i, detail in enumerate(delta.get("reasoning_details") or []):
            self._merge_detail(detail.get("index", i), detail)
        chunks.extend(
            StreamChunk(tool_call_delta=_text_arguments(tc)) for tc in delta.get("tool_calls") or [] if tc
        )
        if finish:
            chunks.append(StreamChunk(finish_reason=finish))
        return chunks

    def outcome(self, event: dict[str, Any]) -> str | None:
        try:
            reason = event["choices"][0]["finish_reason"]
        except (IndexError, KeyError, TypeError):
            return None
        return reason if isinstance(reason, str) else None

    def _inline_thinking(self, text: str, last: bool) -> list[StreamChunk]:
        """Reasoning a server left in the reply (`<think>` at its very start: vLLM or llama.cpp
        run without a reasoning parser), apart from the answer. As text it was shown as the
        answer and sent back with every later request."""
        if self.thinking is False:
            return [self._text(text)]
        self.held += text
        chunks: list[StreamChunk] = []
        if self.thinking is None:
            start = self.held.lstrip()
            # Not enough yet to tell. Blanks are held only so long: a model that writes nothing
            # else has to be seen doing it (agent/runaway.py).
            if not last and THINK.startswith(start) and len(self.held) - len(start) <= MAX_BLANKS:
                return []
            self.thinking = start.startswith(THINK)
            if not self.thinking:
                text, self.held = self.held, ""
                return [self._text(text)]
            self.held, self.reasoning_seen = start.removeprefix(THINK), True
            chunks.append(StreamChunk(reasoning=True))
        thought, closed, answer = self.held.partition(END_THINK)
        if not closed and not last:  # keep back what may be the first half of the closing tag
            keep = next((n for n in range(len(END_THINK) - 1, 0, -1) if thought.endswith(END_THINK[:n])), 0)
            thought, self.held = thought[: len(thought) - keep], thought[len(thought) - keep :]
        else:
            self.held = ""
        if thought:
            chunks.append(StreamChunk(reasoning_text=thought))
        if closed:
            self.thinking = False
            if answer := answer.lstrip():
                chunks.append(self._text(answer))
        return chunks

    def _text(self, text: str) -> StreamChunk:
        self.text.append(text)
        return StreamChunk(text=text)

    def _merge_detail(self, index: int, delta: dict[str, Any]) -> None:
        """reasoning_details stream in pieces; text-like fields concatenate, the rest overwrite."""
        item = self.reasoning_details.setdefault(index, {})
        for key, value in delta.items():
            if key in ("text", "summary", "data") and isinstance(value, str):
                item[key] = item.get(key, "") + value
            elif value is not None:
                item[key] = value

    def state(self) -> Any:
        state: dict[str, Any] = {}
        if self.reasoning_details:
            state["reasoning_details"] = [self.reasoning_details[i] for i in sorted(self.reasoning_details)]
        if self.reasoning_content:
            state["reasoning_content"] = "".join(self.reasoning_content)
        if self.thinking_chunks:
            state["content"] = [
                {"type": "thinking", "thinking": [{"type": "text", "text": "".join(self.thinking_chunks)}]},
                {"type": "text", "text": "".join(self.text)},
            ]
        if self.reasoning and not state:  # only form of it (Groq, vLLM, Ollama); see the docstring
            state["reasoning"] = "".join(self.reasoning)
        return state or None


def _text_arguments(delta: dict[str, Any]) -> dict[str, Any]:
    """A tool-call delta with its arguments as JSON text: some servers send the object itself."""
    function = delta.get("function") or {}
    arguments = function.get("arguments")
    if arguments is None or isinstance(arguments, str):
        return delta
    return {**delta, "function": {**function, "arguments": json.dumps(arguments, ensure_ascii=False)}}


def _readable_reasoning(delta: dict[str, Any], content: Any) -> str:
    """The reasoning text in one chunk, from whichever field this provider uses."""
    if isinstance(delta.get("reasoning"), str):  # OpenRouter
        return str(delta["reasoning"])
    if isinstance(delta.get("reasoning_content"), str):  # DeepSeek
        return str(delta["reasoning_content"])
    if isinstance(content, list):  # Mistral
        return "".join(
            t.get("text", "") for p in content if p.get("type") == "thinking" for t in p.get("thinking") or []
        )
    return ""
