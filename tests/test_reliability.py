"""Any model on any server: what servers do differently, and what goes wrong on long runs.

Most cases came from scripts/evidence/stress.py or code review. Tests identify failures
seen with a real provider."""

import asyncio
import contextlib
import json

import httpx
import pytest

from conftest import make_ctx
from test_adapters import CONVERSATION, READ, Server, chat_chunk, client, sse
from tinyharness.agent import loop as loop_module
from tinyharness.agent.compaction import EXCERPTS_NOTE, Compactor
from tinyharness.agent.history import History, Message, ToolCall, valid_text
from tinyharness.agent.loop import LoopDeps, run_agent_loop
from tinyharness.agent.transcript import Transcript
from tinyharness.events import Compacted
from tinyharness.llm import prefix
from tinyharness.llm.client import LLMClient, ToolCallAccumulator
from tinyharness.llm.models import ModelDirectory
from tinyharness.llm.providers import Provider, load_catalog
from tinyharness.llm.types import (
    ContextOverflowError,
    LLMError,
    ModelInfo,
    Request,
    RunawayOutputError,
    StreamChunk,
    ToolsUnsupportedError,
)
from tinyharness.llm.usage import Price, read_usage
from tinyharness.permissions import PermissionGate, PermissionMode
from tinyharness.testing import ScriptedLLM
from tinyharness.tools.registry import ToolRegistry, default_registry
from tinyharness.workspace import Workspace

DONE = sse(chat_chunk(finish="stop"))


def server_of(handler, model="m", **provider) -> LLMClient:
    """A client for an OpenAI-compatible server that answers with `handler(body, request)`."""

    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(404)
        return handler(json.loads(request.content))

    gateway = Provider(name="gw", base_url="http://gw.test/v1", **provider)
    return LLMClient(gateway, "", model, retries=0, transport=httpx.MockTransport(answer))


def refusing(status: int, message: str):
    return server_of(lambda body: httpx.Response(status, json={"error": {"message": message}}))


async def reply(llm, tools=(READ,), **kwargs):
    return [c async for c in llm.stream(CONVERSATION, list(tools), **kwargs)]


# ---- errors: what is wrong, whoever says it


@pytest.mark.parametrize(
    ("status", "message", "limit"),
    [
        (400, "the request exceeds the available context size, try increasing it", None),  # llama.cpp
        (500, '{"type":"exceed_context_size_error","n_prompt_tokens":9000,"n_ctx": 8192}', 8192),
        (400, "This model's maximum context length is 32768 tokens. You requested 40000", 32768),  # vLLM
        (400, "This model's maximum prompt length is 131,072 but the request contains 140000", 131072),  # xAI
        (400, "prompt is too long: 210000 tokens > 200000 maximum", 200000),  # Anthropic
        (400, "Input is too long for requested model.", None),  # Bedrock
        (400, "litellm.ContextWindowExceededError: BadRequestError", None),
    ],
)
async def test_a_conversation_that_is_too_long_is_recognized_and_its_limit_read(status, message, limit):
    llm = refusing(status, message)
    with pytest.raises(ContextOverflowError) as error:
        await reply(llm)
    assert error.value.limit == limit
    if limit:  # what compaction works with from now on
        assert llm.model_info().context == limit


@pytest.mark.parametrize(
    "message",
    [
        "max_tokens: 64000 exceeds the maximum allowed 8192 output tokens",
        "Too many tokens per minute, please wait before trying again",
        "Rate limit reached: too many tokens",
    ],
)
async def test_an_output_limit_or_a_rate_limit_is_not_a_long_conversation(message):
    with pytest.raises(LLMError) as error:
        await reply(refusing(400, message))
    assert not isinstance(error.value, ContextOverflowError)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("stream_options", "Unknown parameter: 'stream_options'"),
        ("reasoning_effort", "Unrecognized request argument supplied: reasoning_effort"),
        ("max_tokens", "extra fields not permitted: `max_tokens`"),
    ],
)
async def test_a_field_the_server_refuses_is_left_out_from_then_on(field, message):
    seen = []

    def handler(body):
        seen.append(body)
        if field in body:
            return httpx.Response(400, json={"error": {"message": message}})
        return httpx.Response(200, text=DONE)

    llm = server_of(handler)
    llm.effort = "low"
    await reply(llm, max_tokens=500)
    await reply(llm, max_tokens=500)
    assert [field in body for body in seen] == [True, False, False]


@pytest.mark.parametrize(
    "message",
    [
        "Reasoning is mandatory for this endpoint and cannot be disabled.",  # OpenRouter, seen live
        "Unsupported value: 'reasoning_effort' does not support 'none' with this model.",  # OpenAI's kind
        "body.reasoning_effort: Input should be 'low', 'medium' or 'high'",
        "This model does not support disabling reasoning.",
    ],
)
async def test_a_model_that_cannot_stop_reasoning_gets_the_least_and_keeps_its_other_levels(message):
    """Seen live: `/effort none` sent nothing, so Qwen 3.5 on Ollama went on thinking. Sent, it
    fails on models that always reason, which must not end the turn or cost the other levels."""
    seen = []

    def handler(body):
        seen.append(body.get("reasoning_effort"))
        if seen[-1] == "none":
            return httpx.Response(400, json={"error": {"message": message}})
        return httpx.Response(200, text=DONE)

    llm = server_of(handler)
    for llm.effort in ("none", "none", "high"):
        await reply(llm)
    assert seen == ["none", "low", "low", "high"]


async def test_a_server_that_knows_no_effort_setting_still_answers_at_effort_none():
    seen = []

    def handler(body):
        seen.append(body.get("reasoning_effort"))
        if seen[-1]:
            return httpx.Response(400, json={"error": {"message": "Unknown parameter: 'reasoning_effort'"}})
        return httpx.Response(200, text=DONE)

    llm = server_of(handler)
    llm.effort = "none"
    await reply(llm)
    await reply(llm)
    assert seen == ["none", "low", None, None]


@pytest.mark.parametrize(
    "message",
    [
        "messages.0.content.1.image.source.base64.data: image exceeds the maximum size",
        "messages.1.content.0.thinking.signature: Field required",  # about a saved block, not the switch
        "messages.3: `thinking` blocks cannot be modified; this order is not supported",
    ],
)
async def test_an_unrelated_anthropic_error_does_not_turn_reasoning_back_on(message):
    """Anthropic's errors all carry a "type", which was taken for the refused `thinking.type`: one
    bad image, and the session went on thinking at low despite `/effort none`."""
    seen = []

    def handler(body):
        seen.append(body)
        error = {"type": "invalid_request_error", "message": message}
        return httpx.Response(400, json={"type": "error", "error": error, "request_id": "req_1"})

    llm = server_of(handler, api="anthropic")
    llm.effort = "none"
    with pytest.raises(LLMError):
        await reply(llm)
    assert [body["thinking"] for body in seen] == [{"type": "disabled"}]
    assert not llm.always_reasons and llm.effort_for() == "none"


async def test_claude_refusing_to_stop_thinking_gets_low():
    seen = []

    def handler(body):
        seen.append((body.get("thinking"), body.get("output_config")))
        if body.get("thinking") == {"type": "disabled"}:
            message = '"thinking.type.disabled" is not supported for this model.'
            error = {"type": "invalid_request_error", "message": message}
            return httpx.Response(400, json={"type": "error", "error": error})
        return httpx.Response(200, text='event: message_stop\ndata: {"type": "message_stop"}\n\n')

    llm = server_of(handler, api="anthropic")
    llm.effort = "none"
    with contextlib.suppress(LLMError):  # the scripted reply is empty
        await reply(llm)
    assert seen[:2] == [({"type": "disabled"}, None), (None, {"effort": "low"})]


@pytest.mark.parametrize("effort", ["none", "high"])
async def test_the_effort_shown_is_the_one_sent_after_a_server_refuses_the_setting(effort):
    """The status line went on showing a level that was no longer sent."""
    sent = []

    def handler(body):
        sent.append(body.get("reasoning_effort"))
        if sent[-1]:
            return httpx.Response(400, json={"error": {"message": "Unknown parameter: 'reasoning_effort'"}})
        return httpx.Response(200, text=DONE)

    llm = server_of(handler)
    llm.effort = effort
    await reply(llm)
    assert sent[-1] is None and llm.effort_for() is None


@pytest.mark.parametrize("param", ["reasoning_effort", "reasoning.effort", "options.reasoning_effort"])
async def test_a_refused_effort_is_handled_wherever_the_provider_takes_it(param):
    """`effort_param` is the provider's to name; only two names were recognized."""

    def level(body):
        for key in param.split("."):
            body = (body or {}).get(key)
        return body

    def server(refuses):
        seen = []

        def handler(body):
            seen.append(level(body))
            if seen[-1] in refuses:
                error = {"loc": ["body", *param.split(".")], "msg": "bad", "input": body}
                return httpx.Response(422, json={"detail": [error]})
            return httpx.Response(200, text=DONE)

        return seen, server_of(handler, effort_param=param)

    seen, llm = server(["none"])
    llm.effort = "none"
    await reply(llm)
    assert seen == ["none", "low"]
    assert not llm.refused

    seen, llm = server(["none", "low", "high"])
    llm.effort = "high"
    await reply(llm)
    assert seen == ["high", None]
    assert llm.refused == {"m": {param}}


@pytest.mark.parametrize("param", ["reasoning_effort", "reasoning.effort", "options.reasoning_effort"])
@pytest.mark.parametrize("nested", [False, True])
async def test_unrelated_validation_errors_preserve_effort_and_other_request_fields(param, nested):
    """A missing deployment echoed the whole request, disabling effort and streaming options."""
    seen = []

    def handler(body):
        seen.append(body)
        if len(seen) == 1:
            path = ["messages", 0, *param.split(".")] if nested else ["deployment"]
            error = {"loc": ["body", *path], "msg": "Field required", "input": body}
            return httpx.Response(422, json={"detail": [error]})
        return httpx.Response(200, text=DONE)

    llm = server_of(handler, effort_param=param)
    llm.effort = "none"
    with pytest.raises(LLMError, match="Field required"):
        await reply(llm)
    assert not llm.refused and not llm.always_reasons
    await reply(llm)
    assert len(seen) == 2 and seen[0] == seen[1]
    assert llm.effort_for() == "none"


async def test_ping_does_not_drop_max_tokens_when_validation_echoes_the_request():
    seen = []

    def handler(body):
        seen.append(body)
        error = {"loc": ["body", "deployment"], "msg": "Field required", "input": body}
        return httpx.Response(422, json={"detail": [error]})

    llm = server_of(handler)
    result = await llm.ping()
    assert result.status == 422 and len(seen) == 1
    assert not llm.refused


@pytest.mark.parametrize("status", [400, 422])
async def test_validation_of_shared_generation_config_preserves_effort_and_later_limits(status):
    """A limit error on the parent object must not disable both settings for the session."""
    seen = []

    def handler(body):
        config = body.get("generation_config", {})
        seen.append(config)
        if config.get("max_output_tokens", 0) > 1024:
            error = {
                "type": "value_error",
                "loc": ["body", "generation_config"],
                "msg": "max_output_tokens must be at most 1024",
                "input": config,
            }
            return httpx.Response(status, json={"detail": [error]})
        return httpx.Response(200, text=sse({"event_type": "interaction.completed", "interaction": {}}))

    llm = server_of(handler, api="gemini")
    llm.effort = "none"
    with pytest.raises(LLMError, match="max_output_tokens"):
        await reply(llm, max_tokens=2000)
    await reply(llm, max_tokens=500)
    assert seen == [{"max_output_tokens": limit, "thinking_level": "minimal"} for limit in (2000, 500)]
    assert not llm.refused and not llm.always_reasons


@pytest.mark.parametrize("error_type", ["extra_forbidden", "value_error.extra"])
@pytest.mark.parametrize("effort", ["none", "high"])
async def test_a_strict_server_that_refuses_the_whole_reasoning_object_still_answers(effort, error_type):
    """It reports the object it doesn't know, not the effort inside."""
    seen = []

    def handler(body):
        seen.append(body.get("reasoning"))
        if seen[-1]:
            item = {
                "type": error_type,
                "loc": ["body", "reasoning"],
                "msg": "Extra inputs",
                "input": seen[-1],
            }
            return httpx.Response(422, json={"detail": [item]})
        return httpx.Response(200, text=DONE)

    llm = server_of(handler, effort_param="reasoning.effort")
    llm.effort = effort
    await reply(llm)
    assert seen[-1] is None and llm.effort_for() is None


async def test_an_unrelated_error_at_effort_none_is_not_taken_for_a_refusal():
    llm = refusing(400, "Invalid request, see usage and effort guidelines")
    llm.effort = "none"
    with pytest.raises(LLMError):
        await reply(llm)
    assert not llm.refused and not llm.always_reasons


async def test_a_field_with_a_newer_name_is_renamed_not_dropped():
    def handler(body):
        if "max_tokens" in body:
            text = "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."
            return httpx.Response(400, json={"error": {"message": text}})
        assert body["max_completion_tokens"] == 500
        return httpx.Response(200, text=DONE)

    assert await reply(server_of(handler), max_tokens=500)


async def test_an_ordinary_word_in_an_error_does_not_drop_a_field():
    """`usage` and `effort` are fields, and words."""
    llm = refusing(400, "Invalid request, see usage and effort guidelines")
    llm.effort = "low"
    with pytest.raises(LLMError):
        await reply(llm)
    assert not llm.refused


async def test_a_server_without_a_tool_parser_gets_tools_as_text():
    """vLLM's default: every turn used to fail until it was restarted with two more flags."""
    seen = []

    def handler(body):
        seen.append(body)
        if body.get("tools"):
            message = '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set'
            return httpx.Response(400, json={"message": message})
        return httpx.Response(200, text=DONE)

    llm = server_of(handler)
    await reply(llm)
    await reply(llm)
    assert [bool(b.get("tools")) for b in seen] == [True, False, False]
    assert "## Read" in seen[-1]["messages"][0]["content"]


async def test_native_tool_calls_asked_for_by_name_are_not_replaced():
    llm = refusing(400, "tool use is not supported by this model")
    llm.tool_calls = "native"
    with pytest.raises(ToolsUnsupportedError):
        await reply(llm)


# ---- replies: odd shapes


def call(index, call_id, name, arguments):
    return {"index": index, "id": call_id, "function": {"name": name, "arguments": arguments}}


def assembled(*deltas):
    calls = ToolCallAccumulator()
    for delta in deltas:
        calls.add(delta)
    return [(c.name, c.arguments) for c in calls.calls()]


def test_parallel_calls_that_all_say_index_0_stay_apart():
    assert assembled(call(0, "a", "Read", '{"path": "a"}'), call(0, "b", "Read", '{"path": "b"}')) == [
        ("Read", '{"path": "a"}'),
        ("Read", '{"path": "b"}'),
    ]
    assert [n for n, _ in assembled(call(0, "a", "Read", "{}"), call(0, "b", "Grep", "{}"))] == [
        "Read",
        "Grep",
    ]


def test_one_call_whose_deltas_each_have_a_new_id_stays_whole():
    assert assembled(call(0, "a", "Read", '{"pa'), call(0, "b", "Read", 'th": "a"}')) == [
        ("Read", '{"path": "a"}')
    ]


async def test_arguments_sent_as_an_object_are_read():
    stream = sse(chat_chunk({"tool_calls": [call(0, "a", "Read", {"path": "ü.py"})]}, finish="tool_calls"))
    llm = client("openrouter", Server(stream))
    assert json.loads((await llm.collect(CONVERSATION, [READ])).tool_calls[0].arguments) == {"path": "ü.py"}


@pytest.mark.parametrize(
    ("pieces", "thought", "answer"),
    [
        (["<think>Let me see</think>\n\nYes."], "Let me see", "Yes."),
        (["<th", "ink>Let me", " see</thi", "nk>", "Yes", "."], "Let me see", "Yes."),
        (["<think>never closed"], "never closed", ""),
        (["<", "b>bold"], "", "<b>bold"),
        (["Use <think> tags"], "", "Use <think> tags"),
        (["<"], "", "<"),
    ],
)
async def test_thinking_left_in_the_reply_is_not_part_of_the_answer(pieces, thought, answer):
    """vLLM and llama.cpp without a reasoning parser."""
    server = Server(sse(*(chat_chunk({"content": p}) for p in pieces), chat_chunk(finish="stop")))
    chunks = [c async for c in client("openrouter", server).stream(CONVERSATION)]
    assert "".join(c.reasoning_text for c in chunks) == thought
    assert "".join(c.text for c in chunks) == answer


async def test_events_of_no_known_shape_are_skipped(caplog):
    odd = [None, [], "ping", {"choices": [None]}, {"choices": [{"delta": {"tool_calls": [None]}}]}]
    llm = client("openrouter", Server(sse(*odd, chat_chunk({"content": "Hi"}, finish="stop"))))
    assert (await llm.collect(CONVERSATION)).text == "Hi"
    assert "were skipped" in caplog.text


def writing(tmp_path, *events, content="one two") -> str:
    """The stream of a reply that calls Write in two pieces, then sends `events`."""
    arguments = json.dumps({"path": str(tmp_path / "out.txt"), "content": content})
    pieces = [
        {"tool_calls": [call(0, "c1", "Write", arguments[:-8])]},
        {"tool_calls": [{"index": 0, "function": {"arguments": arguments[-8:]}}]},
    ]
    return sse(*map(chat_chunk, pieces), *events) + "data: [DONE]\n\n"


async def run_replies(tmp_path, *replies) -> Server:
    """One turn with every tool allowed, against a server that sends `replies` in order."""
    server = Server(*replies)
    history = History([Message(role="system", content="s")])
    with Transcript(tmp_path, "test") as transcript:
        deps = deps_for(client("openrouter", server), tmp_path, transcript)
        deps.tools = default_registry()
        [e async for e in run_agent_loop("go", history, deps)]
    return server


BAD_CALL = {"tool_calls": [{"index": 0, "function": "?"}]}


@pytest.mark.parametrize("reason", ["length", "content_filter", "refusal"])
async def test_a_later_stop_cannot_reenable_a_blocked_write(tmp_path, reason):
    reply = writing(tmp_path, chat_chunk(finish=reason), chat_chunk(finish="stop"))
    if reason == "length":
        await run_replies(tmp_path, reply, sse(chat_chunk({"content": "ok"}, finish="stop")))
    else:
        with pytest.raises(LLMError, match="withheld"):
            await run_replies(tmp_path, reply)
    assert not (tmp_path / "out.txt").exists()


async def test_lost_text_cannot_dispatch_a_bare_json_read(tmp_path):
    """Losing part of a path can leave a valid call to read a different file."""
    (tmp_path / "example").write_text("wrong file")
    broken = (
        sse(chat_chunk({"content": '{"name":"Read","arguments":{"path":"exam'}))
        + 'data: {"choices":[\n\n'
        + sse(chat_chunk({"content": 'ple"}}'}, finish="stop"))
    )
    server = await run_replies(tmp_path, broken, sse(chat_chunk({"content": "ok"}, finish="stop")))
    assert len(server.requests) == 2
    assert not any(m["role"] == "tool" for m in server.requests[-1]["messages"])


async def test_a_reply_cut_off_in_a_malformed_event_runs_nothing(tmp_path):
    """The event was skipped, its finish reason with it, and `[DONE]` made the reply look whole."""
    cut = writing(tmp_path, chat_chunk(BAD_CALL, finish="length"))
    await run_replies(tmp_path, cut, sse(chat_chunk({"content": "ok"}, finish="stop")))
    assert not (tmp_path / "out.txt").exists()


async def test_a_reply_withheld_in_a_malformed_event_runs_nothing(tmp_path):
    with pytest.raises(LLMError, match="withheld"):
        await run_replies(tmp_path, writing(tmp_path, chat_chunk(BAD_CALL, finish="content_filter")))
    assert not (tmp_path / "out.txt").exists()


@pytest.mark.parametrize("finish", ["tool_calls", None])
@pytest.mark.parametrize("lost", [json.dumps(chat_chunk(BAD_CALL)), '{"choices": [{"delta": {"tool_c'])
async def test_a_call_with_a_lost_piece_is_asked_for_again(tmp_path, lost, finish):
    """What is left of its arguments can still be valid JSON, with a hole in the file it writes."""
    end = [chat_chunk(finish=finish)] if finish else []
    broken = f"data: {lost}\n\n" + writing(tmp_path, *end)
    whole = writing(tmp_path, chat_chunk(finish="tool_calls"), content="whole")
    server = await run_replies(tmp_path, broken, whole, sse(chat_chunk({"content": "ok"}, finish="stop")))
    assert (tmp_path / "out.txt").read_text() == "whole" and len(server.requests) == 3


@pytest.mark.parametrize(
    "noise", ["ping", "null", '{"choices": [null]}', json.dumps(chat_chunk({"tool_calls": [None]}))]
)
async def test_an_event_with_nothing_in_it_does_not_cost_a_reply(tmp_path, noise):
    """A server that sends them in every reply would otherwise never get a call through."""
    reply = f"data: {noise}\n\n" + writing(tmp_path, chat_chunk(finish="tool_calls"))
    server = await run_replies(tmp_path, reply, sse(chat_chunk({"content": "ok"}, finish="stop")))
    assert (tmp_path / "out.txt").read_text() == "one two" and len(server.requests) == 2


async def test_a_reply_of_only_blanks_is_seen_as_it_streams():
    """Held back while it could still be `<think>`, it never reached the runaway check."""
    stream = sse(*[chat_chunk({"content": " " * 64})] * 1024, chat_chunk(finish="length"))
    chunks = [c async for c in client("openrouter", Server(stream)).stream(CONVERSATION)]
    assert sum(bool(c.text) for c in chunks) > 1000
    with pytest.raises(RunawayOutputError):
        await client("openrouter", Server(stream)).one_shot("Summarize.")


async def test_an_emoji_split_between_two_events_is_joined():
    stream = sse(chat_chunk({"content": "a \ud83d"}), chat_chunk({"content": "\ude00 b"}, finish="stop"))
    assert (await client("openrouter", Server(stream)).collect(CONVERSATION)).text == "a \U0001f600 b"


async def test_half_a_character_does_not_break_the_requests_after_it():
    assert valid_text("ok") == "ok" and valid_text("\ud83d\ude00") == "\U0001f600"
    assert Message(role="tool", content="bad \ud83d name").content == "bad � name"
    server = Server(DONE)
    broken = Message(role="assistant", tool_calls=[ToolCall("c", "Read", '{"path": "\ud83d"}')])
    await client("openrouter", server).collect([*CONVERSATION, broken, Message(role="user", content="?")])
    assert len(server.requests) == 1


async def test_past_arguments_that_never_parsed_are_sent_as_an_empty_object():
    """Chat templates parse them, and a server that can't refuses the whole conversation."""
    server = Server(DONE)
    past = [
        Message(role="assistant", tool_calls=[ToolCall("c1", "Read", '{"path": "a')]),
        Message(role="tool", tool_call_id="c1", content="error: not valid JSON"),
    ]
    await client("openrouter", server).collect([*CONVERSATION, *past])
    [sent] = [m for m in server.requests[0]["messages"] if m.get("tool_calls")]
    assert sent["tool_calls"][0]["function"]["arguments"] == "{}"


# ---- limits


def listing_client(provider, answer, tmp_path) -> LLMClient:
    transport = httpx.MockTransport(answer)
    return LLMClient(provider, "", "m", transport=transport, models=ModelDirectory(tmp_path / "models"))


async def test_a_model_named_in_the_config_keeps_what_the_server_says_about_it(tmp_path):
    listing = {"data": [{"id": "m", "max_model_len": 32768}]}
    provider = Provider(name="gw", base_url="http://gw.test/v1", models=[{"id": "m", "max_output": 4096}])
    llm = listing_client(provider, lambda _: httpx.Response(200, json=listing), tmp_path)
    await llm._ensure_model_list()
    info = llm.model_info()
    assert (info.context, info.max_output) == (32768, 4096)


async def test_the_window_llama_cpp_serves_is_read_and_a_restart_is_noticed(tmp_path):
    window = 8192

    def answer(request):
        if request.url.path.endswith("/props"):
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": window}})
        return httpx.Response(200, json={"data": [{"id": "m", "meta": {"n_ctx_train": 131072}}]})

    for window in (8192, 32768):
        llm = listing_client(load_catalog()["llamacpp"], answer, tmp_path)
        await llm._ensure_model_list()
        assert llm.model_info().context == window


# ---- compaction always has a way out


class Overflowing(ScriptedLLM):
    """A server with a real window of `limit` characters that nobody has been told about."""

    def __init__(self, limit, summary="Goal: go on."):
        super().__init__(["finished"])
        self.limit, self.summary, self.summaries = limit, summary, 0

    async def stream(self, messages, tools=None, **kw):
        if sum(len(m.content or "") for m in messages) > self.limit:
            raise ContextOverflowError("the request exceeds the available context size")
        async for chunk in super().stream(messages, tools, **kw):
            yield chunk

    async def one_shot(self, prompt, **_):
        self.summaries += 1
        if len(prompt) > self.limit:
            raise ContextOverflowError("the request exceeds the available context size")
        if isinstance(self.summary, Exception):
            raise self.summary
        return self.summary


def deps_for(llm, tmp_path, transcript, **compactor):
    return LoopDeps(
        llm=llm,
        tools=ToolRegistry([]),
        gate=PermissionGate(workspace=Workspace(tmp_path), mode=PermissionMode.BYPASS),
        compactor=Compactor(llm, **compactor),
        transcript=transcript,
        ctx=make_ctx(tmp_path),
    )


def long_history(n=60, words=400):
    talk = [
        Message(role=r, content=f"{r} {i} " + "word " * words)
        for i in range(n // 2)
        for r in ("user", "assistant")
    ]
    return History([Message(role="system", content="s"), *talk])


async def run(llm, tmp_path, history, **compactor):
    with Transcript(tmp_path, "test") as transcript:
        deps = deps_for(llm, tmp_path, transcript, **compactor)
        return [e async for e in run_agent_loop("go", history, deps)], deps


@pytest.mark.parametrize("limit", [100_000, 30_000, 12_000])
async def test_an_overflow_recovers_when_the_window_is_much_smaller_than_believed(tmp_path, limit):
    """The summary request of a conversation too long for the server was too long as well."""
    llm = Overflowing(limit)
    events, deps = await run(llm, tmp_path, long_history(), context_window=128_000)
    assert any(isinstance(e, Compacted) for e in events) and llm.requests
    assert deps.compactor.context_window < 128_000  # so the next one is caught before it fails


@pytest.mark.parametrize("limit", [12_000, 5_000])
async def test_a_first_request_too_long_for_the_window_is_cut_and_sent_again(tmp_path, limit):
    """It was cut to fit, but with nothing before it to summarize the turn ended all the same."""
    llm = Overflowing(limit)
    history = History([Message(role="system", content="s")])
    with Transcript(tmp_path, "test") as transcript:
        deps = deps_for(llm, tmp_path, transcript, context_window=128_000)
        events = [e async for e in run_agent_loop("start " + "word " * 5_000 + "end", history, deps)]
    sent = llm.requests[-1][-1].content
    assert type(events[-1]).__name__ == "Done" and llm.summaries == 0
    assert "\n\nstart word" in sent and sent.endswith("word end") and sent.count("[truncated:") == 1
    assert Compacted("budget_cap", 1) in events


async def test_an_overflow_without_a_summary_goes_on_with_excerpts(tmp_path):
    llm = Overflowing(30_000, summary=LLMError("LLM error 400: summary model is gone"))
    await run(llm, tmp_path, long_history(), context_window=128_000)
    assert any(EXCERPTS_NOTE in (m.content or "") for m in llm.requests[-1])


async def test_a_failed_summary_does_not_end_a_turn_that_still_fits(tmp_path):
    llm = Overflowing(10_000_000, summary=LLMError("LLM error 400: summary model is gone"))
    history = long_history()
    before = len(history.messages)
    events, _ = await run(llm, tmp_path, history, context_window=30_000)
    assert type(events[-1]).__name__ == "Done" and len(history.messages) == before + 2


async def test_a_summary_that_repeats_itself_is_not_taken():
    """Found by the stress test: the agent's task was gone, and it stopped as if finished."""
    stream = sse(*[chat_chunk({"content": "again and again and "})] * 1500, chat_chunk(finish="stop"))
    with pytest.raises(RunawayOutputError):
        await client("openrouter", Server(stream)).one_shot("Summarize.")

    class Repeats(ScriptedLLM):
        tries = 0

        async def one_shot(self, prompt, **_):
            self.tries += 1
            if self.tries == 1:
                raise RunawayOutputError("it kept repeating the same output")
            return "Goal: go on."

    llm = Repeats([])
    history = long_history()
    assert await Compactor(llm, context_window=30_000).summarize(history) and llm.tries == 2


# ---- long turns


class Trouble(ScriptedLLM):
    """Plays `script`: an error to raise after some text, or a normal turn."""

    async def stream(self, messages, tools=None, **kw):
        if self.turns and isinstance(self.turns[0], Exception):
            self.requests.append(list(messages))
            error = self.turns.pop(0)
            yield StreamChunk(text="Let me ")
            raise error
        async for chunk in super().stream(messages, tools, **kw):
            yield chunk


DROPPED = "LLM error: Network connection lost"


async def test_separate_problems_in_a_long_turn_are_each_recovered_from(tmp_path, monkeypatch):
    """Each kind of trouble was allowed once a turn, and a second while recovering ended it."""
    monkeypatch.setattr(loop_module, "retry_delay", lambda *_: 0.0)
    step = [("Glob", '{"pattern": "*.none"}')]
    llm = Trouble(
        [LLMError(DROPPED), step, LLMError(DROPPED), step, ContextOverflowError("too long"),
         LLMError(DROPPED), step, RunawayOutputError("it repeats"), LLMError(DROPPED), step, "finished"]
    )  # fmt: skip
    history = long_history(6, 20)
    with Transcript(tmp_path, "test") as transcript:
        deps = deps_for(llm, tmp_path, transcript)
        deps.tools = default_registry()
        events = [e async for e in run_agent_loop("go", history, deps)]
    assert type(events[-1]).__name__ == "Done" and history.messages[-1].content == "finished"


async def test_a_server_that_gives_every_call_the_same_id(tmp_path):
    glob = StreamChunk(tool_call_delta=call(0, "call_0", "Glob", '{"pattern": "*.a"}'))
    again = StreamChunk(tool_call_delta=call(1, "call_0", "Glob", '{"pattern": "*.b"}'))
    end = StreamChunk(finish_reason="tool_calls")
    llm = ScriptedLLM([[glob, again, end], [glob, end], "finished"])
    history = History([Message(role="system", content="s")])
    with Transcript(tmp_path, "test") as transcript:
        deps = deps_for(llm, tmp_path, transcript)
        deps.tools = default_registry()
        [e async for e in run_agent_loop("go", history, deps)]
    ids = [c.id for m in history.messages for c in m.tool_calls]
    assert len(ids) == len(set(ids)) == 3
    assert [m.tool_call_id for m in history.messages if m.role == "tool"] == ids


def anthropic_reply(*ids) -> str:
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
    ]
    for i, call_id in enumerate(ids, 1):
        block = {"type": "tool_use", "id": call_id, "name": "Glob"}
        events += [
            {"type": "content_block_start", "index": i, "content_block": block},
            {"type": "content_block_delta", "index": i,
             "delta": {"type": "input_json_delta", "partial_json": json.dumps({"pattern": f"*.{i}"})}},
            {"type": "content_block_stop", "index": i},
        ]  # fmt: skip
    reason = "tool_use" if ids else "end_turn"
    if not ids:
        events.append(
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "ok"}}
        )
    return sse(*events, {"type": "message_delta", "delta": {"stop_reason": reason}}, {"type": "message_stop"})


async def test_saved_reasoning_names_the_calls_as_their_results_do(tmp_path):
    """The calls got ids of their own, but the provider's saved copy went back with the old ones."""
    server = Server(
        anthropic_reply("call_0", "call_0"), anthropic_reply("call_0"), anthropic_reply(""), anthropic_reply()
    )
    history = History([Message(role="system", content="s")])
    with Transcript(tmp_path, "test") as transcript:
        deps = deps_for(client("anthropic", server), tmp_path, transcript)
        deps.tools = default_registry()
        [e async for e in run_agent_loop("go", history, deps)]
    blocks = [b for m in server.requests[-1]["messages"] for b in m["content"]]
    used = [b["id"] for b in blocks if b["type"] == "tool_use"]
    assert used == [b["tool_use_id"] for b in blocks if b["type"] == "tool_result"]
    assert len(set(used)) == 4 and all(used)
    assert [b["signature"] for b in blocks if b["type"] == "thinking"] == ["sig"] * 3  # still there


# ---- caching and its price


def request(system="Rules.\n\n# This session\nScratch: /tmp/a", opening="hi"):
    return Request(model="m", system=system, messages=[Message(role="user", content=opening)])


def test_the_cache_key_is_the_same_for_every_session_that_shares_the_prompt():
    """OpenAI keeps caches of different keys apart: with one key per conversation, a new session
    read nothing (measured on GPT-6 Luna)."""
    other = request("Rules.\n\n# This session\nScratch: /tmp/b", "something else")
    assert request().cache_key == other.cache_key != request("Other rules.").cache_key


async def test_the_system_prompt_is_cached_apart_from_the_sessions_own_facts():
    server = Server(DONE)
    system = Message(role="system", content="Rules.\n\n# This session\nScratch: /tmp/a")
    await client("openrouter", server).collect([system, Message(role="user", content="hi")])
    first, second = server.requests[0]["messages"]
    assert [b["text"] for b in first["content"]] == ["Rules.", "\n\n# This session\nScratch: /tmp/a"]
    assert all(b["cache_control"] for b in [*first["content"], *second["content"]])


async def test_a_gateway_gets_cache_marks_once_its_replies_count_cache_writes():
    seen = []

    def handler(body):
        seen.append(json.dumps(body))
        counts = {"prompt_tokens": 9, "completion_tokens": 1, "cache_creation_input_tokens": 0}
        return httpx.Response(200, text=sse(chat_chunk({"content": "hi"}, finish="stop", usage=counts)))

    llm = server_of(handler)
    await reply(llm)
    await reply(llm)
    assert ["cache_control" in body for body in seen] == [False, True]


async def test_caching_can_be_turned_off():
    server = Server(DONE)
    provider = load_catalog({"anthropic": {"prompt_caching": "off"}})["anthropic"]
    payload = LLMClient(provider, "k", "m", transport=httpx.MockTransport(server)).adapter.payload(request())
    assert "cache_control" not in json.dumps(payload)


def test_cache_counts_are_read_from_every_kind_of_usage():
    def read(**usage):
        found = read_usage({"usage": usage}, None)
        return found.input, found.cached, found.cache_write

    # LiteLLM: prompt_tokens has everything, with Anthropic's counts beside it.
    litellm = {"prompt_tokens": 1000, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 50}
    assert read(**litellm) == (100, 900, 50)
    assert read(input_tokens=50, cache_read_input_tokens=900, cache_creation_input_tokens=50) == (
        100,
        900,
        50,
    )
    assert read(prompt_tokens=1000, prompt_cache_hit_tokens=600) == (400, 600, 0)  # DeepSeek


def test_writing_to_the_cache_is_priced():
    usage = read_usage({"usage": {"input_tokens": 0, "cache_creation_input_tokens": 1_000_000}}, None)
    assert Price(3, 15, 0.3, cache_write=3.75).cost(usage) == pytest.approx(3.75)
    assert Price(3, 15, 0.3).cost(usage) == pytest.approx(3)


def test_a_subagent_uses_the_window_an_error_told_us():
    from tinyharness.subagents.runner import _context_window

    llm = LLMClient(Provider(name="gw", base_url="http://gw.test/v1"), "", "m")
    before = _context_window(llm, None)
    llm.limits["m"] = 8192
    assert before > 8192 == _context_window(llm, None)
    assert ModelInfo("m", context=1).context == 1


@pytest.mark.parametrize("fails", [False, True])
async def test_agents_started_together_write_their_shared_prefix_to_the_cache_once(monkeypatch, fails):
    """Measured on Claude Sonnet 5.6: six of eight subagents each paid to write the same prefix."""
    monkeypatch.setattr(prefix, "WAIT", 0.1)
    log = []

    async def answer(request):
        if request.method == "GET":
            return httpx.Response(404)
        n = len(log)
        log.append("sent")
        await asyncio.sleep(0.03)
        if fails and n == 0:  # the others must not wait for a request that came to nothing
            return httpx.Response(401, json={"error": {"message": "no"}})
        log.append("answered")
        return httpx.Response(200, text=DONE)

    llm = LLMClient(
        Provider(name="gw", base_url="http://gw.test/v1"),
        "",
        "m",
        retries=0,
        transport=httpx.MockTransport(answer),
    )

    async def agent(i):
        system = Message(role="system", content="Instructions. " * 400)
        await llm.collect([system, Message(role="user", content=f"task {i}")])

    done = await asyncio.gather(*(agent(i) for i in range(4)), return_exceptions=True)
    assert sum(isinstance(d, LLMError) for d in done) == fails
    assert log[:2] == (["sent", "sent"] if fails else ["sent", "answered"])
    if fails:
        return
    log.clear()
    await asyncio.gather(*(agent(i) for i in range(3)))  # it is cached now: nobody waits
    assert log[:3] == ["sent"] * 3
