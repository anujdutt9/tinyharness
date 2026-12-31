"""The agent loop.

    user prompt
       │
       ▼
    ┌─► compact context ─► call model (stream) ─► no tool calls? ──► Done
    │                                                │
    │                                                ▼
    │                          validate args ─► permission gate
    │                                                │
    └──── append results ◄── run tools (parallel if all read-only)

Everything the loop does is reported as an `Event`, so the CLI and SDK render
the same stream.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import re
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ValidationError

from tinyharness.agent.compaction import TAIL_MIN, _request
from tinyharness.agent.history import History, Image, Message, ReasoningState, ToolCall, valid_text
from tinyharness.agent.request_trace import (
    BODY_LIMIT,
    capture_content,
    capture_value,
    export_preview,
    observe_turn,
    usage_scope,
)
from tinyharness.agent.runaway import RunawayGuard
from tinyharness.agent.transcript import trace_id, trace_scope, update_trace
from tinyharness.agent.world import file_meta
from tinyharness.events import (
    ArtifactPresented,
    AssistantText,
    Compacted,
    Done,
    Event,
    MessageDelivered,
    ModelStuck,
    PermissionDecision,
    Reasoning,
    TodosUpdated,
    TokenUsage,
    ToolInputStreaming,
    ToolResult,
    ToolsDispatched,
    ToolUse,
)
from tinyharness.images import fit_image
from tinyharness.llm import identity
from tinyharness.llm.client import (
    ContextOverflowError,
    ImagesUnsupportedError,
    ImageTooLargeError,
    RequestTooLargeError,
    ToolCallAccumulator,
    is_transient,
    retry_delay,
)
from tinyharness.llm.textcalls import (
    call_start,
    looks_like_a_call,
    may_start_a_call,
    recover_calls,
    repair_arguments,
)
from tinyharness.llm.types import LLMError, RunawayOutputError, StreamChunk
from tinyharness.llm.usage import Usage
from tinyharness.permissions.modes import PermissionMode
from tinyharness.security import is_credential_path, mask_secrets, redact_settings
from tinyharness.tools.base import Tool, ToolContext, ToolError, ToolOutput, approved_path, note_outside
from tinyharness.tools.todo import format_todos

if TYPE_CHECKING:
    from tinyharness.agent.compaction import Compactor
    from tinyharness.agent.sessionlog import LogWriter
    from tinyharness.hooks import HookRunner
    from tinyharness.llm.client import LLMClient
    from tinyharness.llm.types import ToolSpec
    from tinyharness.permissions import PermissionGate
    from tinyharness.tools.registry import ToolRegistry

TRANSCRIPT_RESULT_CHARS = 4000
# Sent to the model after a reply of theirs got stuck and was stopped.
STUCK_NOTE = (
    "[tinyharness] Your last reply was stopped because {reason}, and was discarded. "
    "Carry on with the task from where you were; keep the reply focused."
)
# A reply with no text and no tool calls isn't an answer. Usually the server failed to parse
# the model's tool call and dropped it (seen with a hosted Qwen3-Coder: ~100 output tokens
# billed, nothing returned), so the same request is first sent again as it is; only then is
# the model told, in case it's the model.
SILENT_RETRIES = 2
EMPTY_NOTE = (
    "[tinyharness] Your last reply was empty: no text and no tool call. Carry on with the "
    "task: call the next tool, or if you are finished, give your final answer."
)
MAX_EMPTY_REPLIES = SILENT_RETRIES + 2  # in a row, before the turn is stopped
# Sent after a text reply that hit the output limit, so it can finish what it was saying.
CUT_OFF_NOTE = (
    "[tinyharness] Your last reply was cut off at the output token limit. Continue exactly "
    "where it stopped; don't repeat what you already wrote."
)
# The result for every tool call in a reply cut off by the output limit. None are run:
# even valid-looking calls belong to an incomplete assistant decision.
CUT_OFF_CALL = (
    "error: not run: your reply hit the output token limit, so this tool-call batch may be "
    "incomplete. Make it smaller: write a large file in parts (Write the first "
    "part, then add the rest with Edit), or change only what's needed with Edit."
)
# Sent when the step limit is reached, for one last reply without tools.
STEP_LIMIT_NOTE = (
    "[tinyharness] You have reached the step limit for this task, so no more tools will run. "
    "Reply now with your final answer: what you found or did, with the actual results, and "
    "what is left unfinished."
)
STEP_LIMIT_RESULT = "(not run: the step limit was reached)"
# Answer to a call plan mode hid, from the main agent. The turn ends there, leaving the
# switch to build to the user (Done "plan_mode"). Seen live: told only "unknown or
# unavailable tool", a model decided the session had no write access and printed a whole
# notebook into its reply instead.
PLAN_MODE_CALL = (
    "(not run: plan mode is on, so nothing changes files or runs commands. The turn ended "
    "here; the user switches modes when they want you to build, and you'll be told)"
)
# A tool failing the same way again: the model is told to change approach after NOTE_AT
# failures in a row. The turn isn't stopped for it; the step limit bounds a loop.
REPEAT_NOTE_AT = 2
_CHANGE_APPROACH = {
    "Edit": "Read the file again and copy the lines to replace exactly as they are now (your "
    "earlier edits changed it), or edit a smaller block, or rewrite the file with Write.",
    "Bash": "Read the error and fix the command, or try a different command or tool.",
}
# How often `_ask` fixes the same problem in a row before the turn ends with the error.
MAX_OVERFLOWS = 4  # each leaves less of the conversation
MAX_DROPS = 3  # on top of the client's own retries (request_retries), with a wait before each
MAX_STUCK = 4  # stuck replies in a whole turn, even if the model recovered after each
RETRY_IMAGE_SIDE = 1568  # px: what images shrink to after a provider rejects one
MAX_STOP_BLOCKS = 2  # a Stop hook can keep a turn going this many times
# A reply ending in a tool call written as text that couldn't be read (seen live from Gemma 4:
# a made-up tool, a command that didn't parse). Answered this many times in a row.
MAX_UNREADABLE_CALLS = 2
UNREADABLE_CALL_NOTE = (
    "[tinyharness] Your last reply ends in what looks like a tool call written as text, and it "
    "couldn't be run: it names a tool that doesn't exist, or its arguments couldn't be read. "
    "Make the call through the tool-calling interface, with one of the available tools: {tools}."
)


@dataclass
class LoopDeps:
    """Everything the loop needs, passed in explicitly so it's easy to test and reuse."""

    llm: LLMClient
    tools: ToolRegistry
    gate: PermissionGate
    compactor: Compactor
    transcript: LogWriter
    ctx: ToolContext
    hooks: HookRunner | None = None
    allowed_tools: set[str] | None = None
    model: str | None = None  # override the client's default model (subagents)
    max_steps: int = 200
    # Messages that arrive mid-run: teammates' notes, or the user's own (with any images).
    inbox: Callable[[], Sequence[str | Message]] | None = None
    # Subagents running side by side share one: their calls that change things take turns,
    # so two never write at the same moment, while their model calls overlap freely.
    write_lock: asyncio.Lock | None = None
    turn_id: str = ""
    user_input: str | None = None  # before skill expansion, resume notes and prompt hooks
    # The main agent's turn: in plan mode, a call to a tool that changes things ends the turn
    # so the user can choose to build (PLAN_MODE_CALL). A subagent keeps researching instead.
    plan_handoff: bool = False
    # A session with a plan uses this hard precondition before ordinary permissions.
    # Empty means the call may continue; a message explains how the model can recover.
    plan_guard: Callable[[Tool[Any], Any], str] | None = None


@dataclass
class _ApprovedCall:
    call: ToolCall
    tool: Tool[Any]
    args: Any  # the tool's validated Input model
    model_call: str = ""
    routing_decision: str = ""


@dataclass
class _Batch:
    """Outcome of permission-checking one turn's tool calls."""

    approved: list[_ApprovedCall] = field(default_factory=list)
    interrupted: bool = False  # the user said "no": skip everything else in this turn
    feedback: str = ""  # ...and optionally told the agent what to do instead
    build_requested: bool = False  # it called a tool plan mode hides: end the turn after this batch


@dataclass
class _Turn:
    text: list[str] = field(default_factory=list)
    calls: ToolCallAccumulator = field(default_factory=ToolCallAccumulator)
    reported: dict[int, tuple[int, str]] = field(default_factory=dict)  # index -> (KB, target) last sent
    state: ReasoningState | None = None
    usage: Usage | None = None
    accounting: TokenUsage | None = None
    finish_reason: str | None = None  # normalized: see llm/types.py FinishReason
    finish_detail: str = ""  # the provider's own word for it
    route: str = ""
    shown: int = 0  # chars of text sent as AssistantText; -1 once a call written as text began
    held_from: int = 0  # where that call began
    model_call: str = ""
    routing_decision: str = ""

    def clear(self) -> None:
        """Forget a reply that failed, before asking again."""
        self.__dict__.update(_Turn().__dict__)


async def run_agent_loop(
    prompt: str, history: History, deps: LoopDeps, images: Sequence[Image] = ()
) -> AsyncGenerator[Event, None]:
    """Run one attributed turn; the implementation stays separate so scope always closes."""
    turn_id = deps.turn_id or trace_id("turn")
    started = time.monotonic()
    completed = False
    status, error, error_type = "interrupted", "", ""
    async with observe_turn(deps.transcript, turn_id, history, deps.ctx):
        deps.transcript.write(
            "turn_start",
            content_capture=capture_content(),
            context_window=deps.compactor.context_window,
            context_usable=deps.compactor.usable,
        )
        export_preview("user", deps.user_input, deps.transcript)
        try:
            async for event in _run_agent_loop(prompt, history, deps, images):
                if isinstance(event, Done):
                    deps.transcript.write(
                        "turn_complete",
                        status=event.reason or "completed",
                        duration_ms=round((time.monotonic() - started) * 1000, 3),
                    )
                    completed = True
                yield event
        except (asyncio.CancelledError, KeyboardInterrupt, GeneratorExit):
            raise
        except BaseException as exc:
            status, error, error_type = "error", f"{type(exc).__name__}: {exc}"[:500], type(exc).__name__
            raise
        finally:
            if not completed:
                deps.transcript.write(
                    "turn_complete",
                    status=status,
                    duration_ms=round((time.monotonic() - started) * 1000, 3),
                    **({"error": error, "error_type": error_type} if error else {}),
                )


async def _run_agent_loop(
    prompt: str, history: History, deps: LoopDeps, images: Sequence[Image] = ()
) -> AsyncGenerator[Event, None]:
    submitted = await _fire_hook(deps, "UserPromptSubmit", {"prompt": prompt})
    if submitted and isinstance(submitted.get("context"), str) and submitted["context"].strip():
        prompt = f"{prompt}\n\n{submitted['context'].strip()}"  # an extension's note for the model
    deps.transcript.write("user", text=prompt, images=[image.name for image in images])
    history.append(Message(role="user", content=prompt, images=list(images)))
    # A subagent's context is its own copy, so each agent's commands ask its own gate.
    deps.ctx.ask_network = lambda tool, args, host: _ask_network(deps, history, tool, args, host)

    trouble = _Trouble()
    empty_replies = 0  # empty replies in a row
    failures = _Failures()
    stop_blocks = 0
    unreadable_calls = 0
    for step in range(1, deps.max_steps + 1):
        update_trace(step=step, model_call=None, routing_decision=None, tool_call=None)
        # Messages from teammates arrive between steps, as a user message.
        for note in deps.inbox() if deps.inbox is not None else []:
            # (The main session's inbox carries the user's own messages typed mid-turn.)
            message = note if isinstance(note, Message) else Message(role="user", content=note)
            deps.transcript.write(
                "user", text=message.content, images=[i.name for i in message.images] or None
            )
            history.append(message)
            yield MessageDelivered(message.content or "")

        available = {
            t.name: t
            for t in deps.tools.available(deps.gate.mode, deps.allowed_tools, deps.gate.rules.hidden_tools())
        }
        async for event in _compact(history, deps, [t.spec() for t in available.values()]):
            yield event

        # 1. Ask the model, streaming text to the caller as it arrives. `_ask` deals with a
        #    conversation that no longer fits, a reply that broke off, and the like.
        turn = _Turn()
        async for event in _ask(history, available, deps, turn, trouble):
            yield event

        text, calls = "".join(turn.text), turn.calls.calls()
        if capture_content():
            recorded_calls, calls_capture = capture_value([call.to_dict() for call in calls])
            deps.transcript.write(
                "model_proposal",
                model_call=turn.model_call or None,
                text=text[:BODY_LIMIT],
                truncated=len(text) > BODY_LIMIT,
                tool_calls_capture=calls_capture,
                **({"tool_calls": recorded_calls} if recorded_calls is not None else {}),
            )
        if not calls and text:
            # A call written as text (the server's tool-call parser failed on it) would
            # otherwise be taken for the final answer.
            text, calls = recover_calls(
                text, functools.partial(_schema, available), functools.partial(_from_json, available)
            )
            if calls:
                deps.transcript.write("recovered_calls", tools=[c.name for c in calls])
                # Saved reasoning would be sent back in place of these calls, without them.
                turn.state = None
            elif looks_like_a_call(text):
                # A call it meant to make but wrote in a form that can't be used: tell it,
                # rather than end the turn with the call as its answer.
                if turn.accounting is not None:
                    yield turn.accounting
                if unreadable_calls >= MAX_UNREADABLE_CALLS:
                    # Seen live (Gemma 4): the raw `<|tool_call>call:bash:ls -R.` was shown
                    # as the turn's answer once the notes ran out.
                    deps.transcript.write("stuck", reason="unreadable call", text=text[-300:])
                    raise _stuck_again(
                        RunawayOutputError("it kept writing tool calls as text that couldn't be run")
                    )
                unreadable_calls += 1
                note = UNREADABLE_CALL_NOTE.format(tools=", ".join(sorted(available)))
                deps.transcript.write("stuck", reason="unreadable call", text=text[-300:])
                history.append(Message(role="assistant", content=text))
                history.append(Message(role="user", content=note))
                continue
        if not calls and (rest := _held(turn)):  # held back as a possible call: it's the answer
            yield AssistantText(rest)
        if not calls and not text.strip():
            # Nothing to show or do. That isn't "finished": ask the model to carry on, and
            # stop the turn if it happens again straight away.
            if turn.accounting is not None:
                yield turn.accounting
            empty_replies += 1
            if empty_replies >= MAX_EMPTY_REPLIES:
                if turn.usage is not None and turn.usage.output:  # it wrote something; none arrived
                    raise RunawayOutputError(_dropped_replies(empty_replies, turn.route))
                raise _stuck_again(RunawayOutputError("its replies were empty"))
            deps.transcript.write(
                "stuck",
                reason="empty reply",
                attempt=empty_replies,
                finish=turn.finish_detail,
                route=turn.route,
                output_tokens=turn.usage.output if turn.usage else None,
            )
            if empty_replies > SILENT_RETRIES:
                yield ModelStuck("its reply was empty")
                deps.transcript.write("user", text=EMPTY_NOTE)
                history.append(Message(role="user", content=EMPTY_NOTE))
            continue
        empty_replies = 0
        turn.state = _own_ids(calls, history, turn.state)
        if calls:
            unreadable_calls = 0  # in a row, like empty replies: it found its way back
        assistant = Message(role="assistant", content=text or None, tool_calls=calls, state=turn.state)
        deps.transcript.write(
            "assistant",
            message_id=assistant.id,
            text=text,
            tool_calls=[c.to_dict() for c in calls],
            finish=turn.finish_detail,
            model_call=turn.model_call or None,
            routing_decision=turn.routing_decision or None,
        )
        history.append(assistant)
        if turn.accounting is not None:
            yield turn.accounting
        if turn.usage is not None:
            deps.compactor.observe(history, turn.usage)

        # 2. No tool calls means the model is finished, unless its reply was cut off.
        if not calls and turn.finish_reason == "length":
            deps.transcript.write("user", text=CUT_OFF_NOTE)
            history.append(Message(role="user", content=CUT_OFF_NOTE))
            continue
        if not calls:
            stop = await _fire_hook(deps, "Stop", {})
            if stop and stop.get("decision") in ("block", "deny") and stop_blocks < MAX_STOP_BLOCKS:
                stop_blocks += 1
                note = f"[tinyharness] A Stop hook says the work isn't done yet:\n{stop.get('reason', '')}"
                deps.transcript.write("user", text=note)
                history.append(Message(role="user", content=note))
                continue
            export_preview("assistant", text, deps.transcript)
            yield Done()
            return

        # 3. Validate and permission-check each call, one at a time (prompts can't interleave).
        batch = _Batch()
        for call in calls:
            if batch.interrupted:
                history.add_tool_result(call.id, "(not run: the user interrupted)")
                continue
            cut_off = turn.finish_reason == "length"
            async for event in _prepare_call(
                call,
                available,
                history,
                deps,
                batch,
                failures,
                cut_off,
                model_call=turn.model_call,
                routing_decision=turn.routing_decision,
            ):
                yield event

        # The user said "no". Skip the rest of the batch (it was planned without their
        # input). With feedback, it becomes their next message; otherwise stop.
        if batch.interrupted:
            for item in batch.approved:
                history.add_tool_result(item.call.id, "(not run: the user interrupted)")
            if not batch.feedback:
                yield Done(reason="interrupted")
                return
            deps.transcript.write("user", text=batch.feedback)
            history.append(Message(role="user", content=batch.feedback))
            continue

        approved = batch.approved
        if not approved:
            if batch.build_requested:
                yield Done(reason="plan_mode")
                return
            continue

        # 4. Run the approved calls. Read-only batches run concurrently.
        parallel = len(approved) > 1 and all(a.tool.runs_alongside(a.args) for a in approved)
        deps.transcript.write(
            "tools_dispatched",
            tools=[a.tool.name for a in approved],
            tool_calls=[a.call.id for a in approved],
            parallel=parallel,
            model_call=approved[0].model_call or None,
            routing_decision=approved[0].routing_decision or None,
        )
        yield ToolsDispatched([a.tool.name for a in approved], parallel)
        # 5. Report each result as its call finishes (a quick Read isn't held back by a slow
        #    search), with any credential values masked so they never enter the model's
        #    context. The model gets them in the order it asked for them, once all are in.
        finished: dict[int, tuple[str, dict[str, Any], list[Image]]] = {}
        try:
            async for i, (result, is_error) in _in_order_finished(approved, parallel, deps):
                item = approved[i]
                output = _hide_outside_secrets(
                    item.tool, item.args, mask_secrets(valid_text(result.text), _config_key(deps)), deps
                )
                after = await _fire_hook(
                    deps,
                    "PostToolUse",
                    {
                        "tool": item.tool.name,
                        "args": item.args.model_dump(),
                        "result": output[:TRANSCRIPT_RESULT_CHARS],
                    },
                )
                if after and after.get("reason"):
                    output += f"\n\n[hook] {after['reason']}"
                if not is_error and (source := item.tool.outside_source(item.args)):
                    note_outside(deps.ctx, source)
                output += failures.note(item.tool.name, output, is_error)
                # Which file (and which version of it) this result came from, for resuming later.
                meta = {} if is_error else file_meta(item.tool, item.args, deps.ctx)
                logged = output
                if _targets_credentials(item, deps):  # the model gets it; the log does not
                    logged = meta["saved_as"] = _credential_note(item.tool.name, is_error)
                limit = BODY_LIMIT if capture_content() else TRANSCRIPT_RESULT_CHARS
                deps.transcript.write(
                    "tool_result",
                    tool=item.tool.name,
                    result=logged[:limit],
                    truncated=len(logged) > limit,
                    **_tool_outcome(result, is_error),
                    model_call=item.model_call or None,
                    routing_decision=item.routing_decision or None,
                    tool_call=item.call.id,
                )
                finished[i] = (output, meta, result.images)
                yield ToolResult(
                    item.tool.name,
                    output,
                    is_error,
                    id=item.call.id,
                    command_status=result.command_status,
                    exit_code=result.exit_code,
                    job_id=result.job_id,
                    job_status=result.job_status,
                )
                if not is_error:
                    for artifact in result.artifacts:
                        deps.transcript.write(
                            "artifact",
                            target=artifact.target,
                            media_type=artifact.media_type or None,
                            title=artifact.title or None,
                            offer=artifact.offer or None,
                            tool_call=item.call.id,
                        )
                        yield ArtifactPresented(
                            artifact.target, artifact.media_type, artifact.title, artifact.offer
                        )
                if item.tool.name == "TodoWrite" and not is_error:
                    yield TodosUpdated(list(deps.ctx.todos))
        finally:
            # In the order the model asked for them. If the turn was cut short (Ctrl-C), the
            # calls that did finish keep their real results: an Edit that was applied must
            # not be reported as "not run" and done again. The rest are answered by repair().
            for i, item in enumerate(approved):
                if i in finished:
                    history.add_tool_result(item.call.id, *finished[i])
        if batch.build_requested:  # its read-only neighbors ran; now the user decides
            yield Done(reason="plan_mode")
            return
        if deps.ctx.hand_back:  # a plan ready for review: the user's turn now
            reason, deps.ctx.hand_back = deps.ctx.hand_back, ""
            yield Done(reason=reason)
            return

    # Out of steps. One more reply, without running tools, so the work so far isn't lost:
    # a subagent's answer is its last text, and the caller sees nothing else.
    async for event in _wrap_up(history, deps):
        yield event
    yield Done(reason="max_steps")


async def _wrap_up(history: History, deps: LoopDeps) -> AsyncGenerator[Event, None]:
    deps.transcript.write("user", text=STEP_LIMIT_NOTE)
    history.append(Message(role="user", content=STEP_LIMIT_NOTE))
    # The tools are still described (some APIs require that once tool calls are in the
    # history); any it calls anyway are dropped.
    available = {
        t.name: t
        for t in deps.tools.available(deps.gate.mode, deps.allowed_tools, deps.gate.rules.hidden_tools())
    }
    turn = _Turn()
    try:
        async for event in _ask(history, available, deps, turn, _Trouble(answered=True)):
            yield event
    except (ContextOverflowError, RunawayOutputError) as e:
        deps.transcript.write("wrap_up_failed", reason=str(e))
        return
    text, calls = "".join(turn.text), turn.calls.calls()
    if turn.accounting is not None:
        yield turn.accounting
    if not text.strip() and not calls:
        return  # an empty assistant message would be rejected by the next request
    turn.state = _own_ids(calls, history, turn.state)
    deps.transcript.write(
        "assistant",
        text=text,
        tool_calls=[c.to_dict() for c in calls],
        finish=turn.finish_detail,
        model_call=turn.model_call or None,
        routing_decision=turn.routing_decision or None,
    )
    if not calls:
        export_preview("assistant", text, deps.transcript)
    # Calls it made anyway are kept, each answered, so the history stays valid (saved
    # reasoning can contain them, and every provider wants a result for every call).
    history.append(Message(role="assistant", content=text or None, tool_calls=calls, state=turn.state))
    for call in calls:
        history.add_tool_result(call.id, STEP_LIMIT_RESULT)


@dataclass
class _Trouble:
    """What went wrong with the requests of one turn, to know when to stop asking again.
    Counted in a row: in a run of hundreds of steps, two dropped connections an hour apart
    are two separate problems. Seen in stress tests: one of each kind was allowed per turn,
    and any second problem while recovering from the first ended it."""

    answered: bool = False  # the provider has answered since the turn began
    overflows: int = 0
    drops: int = 0
    stuck: int = 0
    stuck_in_all: int = 0  # each stuck reply can cost a whole output limit
    images: int = 0

    def over(self) -> None:
        self.answered = True
        self.overflows = self.drops = self.stuck = self.images = 0


async def _ask(
    history: History, available: dict[str, Tool[Any]], deps: LoopDeps, turn: _Turn, trouble: _Trouble
) -> AsyncGenerator[Event, None]:
    """Ask the model until there is a whole reply in `turn`, fixing what a failed request
    says is wrong. Nothing has run yet when one fails, so what arrived is dropped."""
    while True:
        try:
            async for event in _ask_model(history, available, deps, turn):
                yield event
            trouble.over()
            return
        except ContextOverflowError:
            if trouble.overflows >= MAX_OVERFLOWS:
                raise
            # The usual summary was not enough (or the estimate was low): keep only the
            # smallest tail this time, so the retry doesn't fail the same way. If it does,
            # keep none, and work with a smaller window: the declared one is wrong.
            compact_started = time.monotonic()
            again = trouble.overflows > 0
            trouble.overflows += 1
            deps.compactor.refused(history, again=again)
            # A single message over the limit survives a summary of the rest.
            capped = deps.compactor.budget_cap(history, deps.ctx.scratch.dir if deps.ctx.scratch else None)
            kind: Literal["budget_cap", "summary"] = "summary"
            # It can't stay as it is, so without a summary excerpts take its place (`must`).
            if not await deps.compactor.summarize(
                history, tail_tokens=0 if again else TAIL_MIN, notes=summary_notes(deps.ctx), must=True
            ):
                if not capped:
                    raise
                kind = "budget_cap"  # nothing before it to summarize, but it is shorter now
            deps.transcript.write(
                "compaction",
                kind=kind,
                reason="context overflow",
                duration_ms=round((time.monotonic() - compact_started) * 1000, 3),
            )
            yield Compacted(kind, capped if kind == "budget_cap" else 0)
        except RunawayOutputError as stuck:
            # The reply went nowhere (repeating itself, or blank): drop it, say why, and ask
            # once more. Stuck again: stop, with a message the user can act on.
            tail = "".join(turn.text)[-300:]  # what it was repeating, to tell a real loop from a false alarm
            trouble.stuck += 1
            trouble.stuck_in_all += 1
            if trouble.stuck > 1 or trouble.stuck_in_all > MAX_STUCK:
                deps.transcript.write("stuck", reason=str(stuck), tail=tail, final=True)
                raise _stuck_again(stuck) from None
            deps.transcript.write("stuck", reason=str(stuck), tail=tail)
            yield ModelStuck(str(stuck))
            note = STUCK_NOTE.format(reason=stuck)
            deps.transcript.write("user", text=note)
            history.append(Message(role="user", content=note))
        except ImagesUnsupportedError:
            # The model takes no images (text-only, or served without its vision encoder): from
            # now on its requests carry a note in place of each image (llm.without_images); ask again.
            model = deps.model or deps.llm.model
            if model in deps.llm.no_images:
                raise
            deps.llm.no_images.add(model)
            deps.transcript.write("images_unsupported", model=model)
        except ImageTooLargeError as too_large:
            # An image in the history is over this provider's limit, and would fail every
            # request from now on: make the images smaller (or drop them) and ask once more.
            # A request too large as a whole has too many: the ones already looked at go first,
            # and the latest batch only shrinks if that wasn't enough.
            whole = isinstance(too_large, RequestTooLargeError)
            if trouble.images >= (2 if whole else 1):
                raise
            changed = _drop_older_images(history) if whole and not trouble.images else 0
            trouble.images += 1 if changed else 2
            if not changed and not (changed := _shrink_images(history)):
                raise
            deps.transcript.write("images_shrunk", count=changed)
        except LLMError as dropped:
            # The reply broke off partway (a dropped connection, a provider error mid-stream).
            # Seen live (OpenRouter): "Network connection lost" ended a long deck run. A
            # provider that has yet to answer at all is more likely down or set up wrong, so
            # the user hears about that sooner.
            trouble.answered = trouble.answered or bool(turn.text or turn.calls.calls())
            if trouble.drops >= (MAX_DROPS if trouble.answered else 1) or not is_transient(dropped):
                raise
            deps.transcript.write("stuck", reason="reply dropped", error=str(dropped)[:300])
            yield ModelStuck(str(dropped).removeprefix("LLM error: "), kind="dropped")
            if trouble.drops:
                await asyncio.sleep(retry_delay(None, trouble.drops))
            trouble.drops += 1
        turn.clear()


class _Failures:
    """Each tool's latest run of failures with the same error, to catch a model retrying a
    call that can't work. A success with that tool resets it; other tools in between (a
    Read between two failing Edits) don't. Denials and rejections aren't counted: they're
    the user's or the rules' decision, not the model looping."""

    def __init__(self) -> None:
        self.runs: dict[str, tuple[str, int]] = {}  # tool -> (kind of error, failures in a row)

    def note(self, tool: str, output: str, is_error: bool) -> str:
        """Count this result; what to add to it for the model (usually nothing)."""
        if not is_error:
            self.runs.pop(tool, None)
            return ""
        if output.startswith(("denied by", "The user rejected")):
            return ""
        kind = _error_kind(output)
        previous, count = self.runs.get(tool, ("", 0))
        count = count + 1 if previous == kind else 1
        self.runs[tool] = (kind, count)
        if count >= REPEAT_NOTE_AT:
            hint = _CHANGE_APPROACH.get(
                tool, "Read the error, then change the arguments or use another tool."
            )
            return (
                f"\n\n[tinyharness] {tool} has now failed {count} times in a row with this error. "
                f"Don't repeat the same call: {hint}"
            )
        return ""


def _error_kind(output: str) -> str:
    """What kind of error this is, ignoring its details (line numbers, quoted text), so
    two attempts that fail for the same reason count as the same."""
    first = output.strip().splitlines()[0] if output.strip() else ""
    first = first.removeprefix("error:").strip()
    first = re.split(r"[.;]\s", first, maxsplit=1)[0]  # the reason, without the explanation after it
    first = re.sub(r"(['\"`]).*?\1", "…", first)
    return re.sub(r"\d+", "N", first)[:80]


def _hidden_by_plan(deps: LoopDeps, name: str) -> bool:
    """Whether `name` is a tool the session has but plan mode doesn't offer."""
    everything = {n: t for n in deps.tools.names() if (t := deps.tools.get(n)) is not None}
    tool = _find_tool(everything, name)
    return tool is not None and not tool.read_only


def _own_ids(calls: list[ToolCall], history: History, state: ReasoningState | None) -> ReasoningState | None:
    """Give a call whose id is already taken one of its own. Some servers call every call
    "call_0": providers refuse two in one message, and compaction finds a result's call by id.
    Returns the reply's saved provider data, which has to name the calls the same way."""
    taken = {c.id for m in history.messages for c in m.tool_calls}
    replaced = set()
    for call in calls:
        if not call.id or call.id in taken:
            replaced.add(call.id)
            call.id = f"call_{uuid.uuid4().hex[:24]}"
        taken.add(call.id)
    return state.naming(calls, replaced) if state is not None else None


def _find_tool(available: dict[str, Tool[Any]], name: str) -> Tool[Any] | None:
    """The tool a call names; models sometimes get the case wrong ("read")."""
    if name in available:
        return available[name]
    return next((t for n, t in available.items() if n.lower() == name.lower()), None)


def _schema(available: dict[str, Tool[Any]], name: str) -> dict[str, Any] | None:
    tool = _find_tool(available, name)
    return tool.input_schema() if tool is not None else None


def _from_json(available: dict[str, Tool[Any]], name: str) -> bool:
    tool = _find_tool(available, name)
    return tool is not None and tool.taken_from_json


def _arguments(call: ToolCall, *, repair: bool) -> dict[str, Any] | json.JSONDecodeError:
    """A call's arguments as an object. Known slips (a code fence, JSON encoded twice, two
    objects run together) are repaired, and the repaired JSON replaces the original in the
    history: some APIs reject a past call whose arguments aren't valid JSON."""
    try:
        raw = json.loads(call.arguments or "{}")
        if isinstance(raw, dict):
            return raw
        error = json.JSONDecodeError("not a JSON object", call.arguments, 0)
    except json.JSONDecodeError as e:
        error = e
    if repair and (fixed := repair_arguments(call.arguments)) is not None:
        call.arguments = fixed
        return dict(json.loads(fixed))
    return error


def _explain_invalid(tool: Tool[Any], error: json.JSONDecodeError | ValidationError) -> str:
    """What's wrong with a call's arguments, briefly: for the model to fix on its retry,
    and for the user's screen (pydantic's own message has types, inputs and a docs link)."""
    if isinstance(error, json.JSONDecodeError):
        return f"they aren't valid JSON ({error.msg} at character {error.pos})"
    problems = []
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "arguments"
        message = item["msg"]
        problems.append(f"{where}: {message[:1].lower()}{message[1:]}")
    required = tool.Input.model_json_schema().get("required") or []
    hint = f" (required: {', '.join(required)})" if required else ""
    return "; ".join(problems) + hint


def _targets_credentials(item: _ApprovedCall, deps: LoopDeps) -> bool:
    """Whether a call acted on a credential file, by the name given or the one it resolves to."""
    target = item.tool.target_path(item.args)
    if not target:
        return False
    resolved = approved_path(item.args, target, deps.ctx)
    return is_credential_path(target) or (resolved is not None and is_credential_path(resolved))


def _credential_note(tool: str, failed: bool) -> str:
    """What the saved session keeps in place of a credential file's output. A resumed model
    reads this, so it says what happened and how to see the output again."""
    return (
        f"[{tool} {'failed' if failed else 'succeeded'}. Its output came from a credential file, so it "
        "isn't kept in the saved session. Read the file again if you need it.]"
    )


async def _in_order_finished(
    approved: list[_ApprovedCall], parallel: bool, deps: LoopDeps
) -> AsyncGenerator[tuple[int, tuple[ToolOutput, bool]], None]:
    """(position in the batch, result) for each call, as each finishes: all at once for a
    parallel batch, one after another otherwise."""
    if not parallel:
        for i, item in enumerate(approved):
            yield i, await _execute(item, deps)
        return
    tasks = {asyncio.create_task(_execute(item, deps)): i for i, item in enumerate(approved)}
    pending = set(tasks)
    try:
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in sorted(done, key=tasks.__getitem__):
                yield tasks[task], task.result()
    finally:
        for task in pending:  # interrupted: don't leave calls running
            task.cancel()


_TARGET = re.compile(r'"(path|url|target|command)"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _streaming(turn: _Turn, index: int) -> ToolInputStreaming | None:
    """Progress on a tool call still being written, when there's news: it started, it
    grew by another KB, or its target (path, URL, command) arrived."""
    call = turn.calls.get(index)
    if call is None or not call.name:
        return None
    target = ""
    if match := _TARGET.search(call.arguments):
        try:
            target = json.loads(f'"{match.group(2)}"')
        except ValueError:
            target = match.group(2)
    news = (len(call.arguments) // 1024, target)
    if turn.reported.get(index) == news:
        return None
    turn.reported[index] = news
    return ToolInputStreaming(call.name, len(call.arguments), target)


async def _ask_model(
    history: History, available: dict[str, Tool[Any]], deps: LoopDeps, turn: _Turn
) -> AsyncGenerator[Event, None]:
    tools = [t.spec() for t in available.values()]
    guard = RunawayGuard()
    reply = deps.compactor.reply_tokens  # the room compaction keeps for the reply, when it is known
    call_id, routing_id = trace_id("call"), trace_id("route")
    turn.model_call = call_id
    turn.routing_decision = routing_id
    model = deps.model or deps.llm.model
    provider = getattr(getattr(deps.llm, "provider", None), "name", "")
    role = getattr(identity.CURRENT.get(), "role", "lead")
    started, first, first_text = time.monotonic(), None, None
    status, error, error_type = "completed", "", ""
    with (
        trace_scope(model_call=call_id, routing_decision=routing_id, call_kind="agent"),
        usage_scope() as bill,
    ):
        deps.transcript.write(
            "routing_decision",
            provider=provider,
            model=model,
            role=role,
            source=("credential_default" if deps.ctx.config.credential_selected else "configured"),
        )
        deps.transcript.write(
            "model_call_start",
            provider=provider,
            model=model,
            role=role,
            kind="agent",
        )
        try:
            stream_ = deps.llm.stream(history.messages, tools, model=deps.model, max_tokens=reply)
            async with contextlib.aclosing(stream_) as stream:
                async for chunk in stream:
                    if first is None and (
                        chunk.text or chunk.reasoning or chunk.reasoning_text or chunk.tool_call_delta
                    ):
                        first = time.monotonic()
                        deps.transcript.write("model_first_token", ttft_ms=round((first - started) * 1000, 3))
                    if (why := guard.check(chunk)) is not None:
                        raise RunawayOutputError(why)
                    for event in _take(chunk, turn):
                        if first_text is None and isinstance(event, AssistantText) and event.text:
                            first_text = time.monotonic()
                        yield event
            deps.compactor.mark_call()
        except BaseException as exc:
            status = (
                "interrupted"
                if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, GeneratorExit))
                else "failed"
            )
            error, error_type = f"{type(exc).__name__}: {exc}"[:500], type(exc).__name__
            raise
        finally:
            turn.accounting = bill.finish(deps.transcript, deps.llm, model, "agent", turn.usage, turn.route)
            deps.transcript.write(
                "model_call_end",
                provider=provider,
                model=model,
                kind="agent",
                status=status,
                duration_ms=round((time.monotonic() - started) * 1000, 3),
                ttft_ms=round((first - started) * 1000, 3) if first is not None else None,
                first_text_ms=round((first_text - started) * 1000, 3) if first_text is not None else None,
                finish=turn.finish_reason,
                finish_detail=turn.finish_detail,
                **({"error": error, "error_type": error_type} if error else {}),
            )

    # A provider can withhold a reply after streaming text or even complete calls.
    # Decide before parsing or dispatching anything, including on the final step.
    if turn.finish_reason in ("filtered", "refused"):
        if turn.accounting is not None:
            yield turn.accounting
        detail = turn.finish_detail or turn.finish_reason
        deps.transcript.write("stuck", reason="withheld", finish=detail, route=turn.route)
        raise LLMError(
            f"the provider withheld the model's reply ({detail}). "
            "Rephrase the request, or try another model with /model."
        )


def _dropped_replies(count: int, route: str) -> str:
    """Why a run of empty replies is the provider's, not the model's: output was billed but
    nothing came back (seen live: an OpenRouter upstream dropping Qwen3-Coder's tool calls)."""
    via = f" ({route})" if route else ""
    return (
        f"the provider{via} sent {count} empty replies in a row: the model produced output (it "
        "was billed) but none of it arrived, which usually means the provider's tool-call parser "
        "dropped it. Try again, or use another provider for this model"
        + (' (on OpenRouter: extra_body = { provider = { ignore = ["' + route + '"] } })' if route else "")
        + "."
    )


def _stuck_again(stuck: RunawayOutputError) -> RunawayOutputError:
    return RunawayOutputError(
        f"the model got stuck again ({stuck}), so the turn was stopped. "
        "Try again, or switch to a stronger model with /model."
    )


def _take(chunk: StreamChunk, turn: _Turn) -> list[Event]:
    """Add one streamed piece to the turn; the events to show for it."""
    events: list[Event] = []
    if chunk.reasoning:
        events.append(Reasoning())
    if chunk.reasoning_text:
        events.append(Reasoning(chunk.reasoning_text))
    if chunk.text:
        turn.text.append(chunk.text)
        if visible := _visible(turn):
            events.append(AssistantText(visible))
    if chunk.tool_call_delta:
        turn.calls.add(chunk.tool_call_delta)
        if (progress := _streaming(turn, chunk.tool_call_delta.get("index", 0))) is not None:
            events.append(progress)
    if chunk.finish_reason is not None:
        turn.finish_reason, turn.finish_detail = chunk.finish_reason, chunk.finish_detail
    if chunk.route:
        turn.route = chunk.route
    if chunk.state is not None:
        turn.state = chunk.state
    if chunk.usage is not None:
        turn.usage = chunk.usage
    return events


def _visible(turn: _Turn) -> str:
    """The streamed text that's safe to show now. A tool call the server's parser missed
    arrives as text (`<function=Read>...`, seen live from Qwen3-Coder) and is run once the
    reply ends: it isn't shown, so the text from a line that starts like one is held back
    until it's clear whether it is one (`_held`)."""
    text = "".join(turn.text)
    if turn.shown < 0:
        return ""  # a call started: nothing more until the reply ends
    if (start := call_start(text)) >= 0:
        visible, turn.shown = text[turn.shown : start], -1
        turn.held_from = start
        return visible
    end = text.rfind("\n") + 1
    if not may_start_a_call(text[end:]):
        end = len(text)
    visible, turn.shown = text[turn.shown : max(end, turn.shown)], max(end, turn.shown)
    return visible


def _held(turn: _Turn) -> str:
    """Text held back while the reply streamed, for when it turned out not to be a call."""
    start = turn.held_from if turn.shown < 0 else turn.shown
    return "".join(turn.text)[start:]


async def _compact(history: History, deps: LoopDeps, tools: list[ToolSpec]) -> AsyncGenerator[Event, None]:
    compactor = deps.compactor
    spill = deps.ctx.scratch.dir if deps.ctx.scratch is not None else None  # where cut text is kept
    started = time.monotonic()
    if n := compactor.budget_cap(history, spill) + compactor.fit_step(history, spill):
        deps.transcript.write(
            "compaction",
            kind="budget_cap",
            count=n,
            duration_ms=round((time.monotonic() - started) * 1000, 3),
        )
        yield Compacted("budget_cap", n)
    started = time.monotonic()
    if n := compactor.microcompact(history, spill):
        deps.transcript.write(
            "compaction",
            kind="microcompact",
            count=n,
            duration_ms=round((time.monotonic() - started) * 1000, 3),
        )
        yield Compacted("microcompact", n)
    if compactor.needs_summary(history):
        started = time.monotonic()
        try:
            summarized = await compactor.summarize(
                history, notes=summary_notes(deps.ctx), tools=tools, model=deps.model
            )
        except LLMError as e:
            # The history still stands, and may well still fit: carry on with it. If it
            # doesn't fit, the provider says so and the overflow recovery takes over.
            summarized = False
            deps.transcript.write("compaction_failed", error=f"{type(e).__name__}: {e}"[:300])
        if not summarized:
            compactor.summary_failed(history)
        if summarized:
            deps.transcript.write(
                "compaction", kind="summary", duration_ms=round((time.monotonic() - started) * 1000, 3)
            )
            yield Compacted("summary")


async def _prepare_call(
    call: ToolCall,
    available: dict[str, Tool[Any]],
    history: History,
    deps: LoopDeps,
    batch: _Batch,
    failures: _Failures | None = None,
    cut_off: bool = False,
    model_call: str = "",
    routing_decision: str = "",
) -> AsyncGenerator[Event, None]:
    """Parse, validate and permission-check one call. Rejections are answered
    immediately (the model must get a result for every call); approvals are
    added to `batch`. `cut_off`: the reply hit the output limit, so no call from it is safe
    to execute, even when its arguments look complete."""

    def reject(message: str, error_type: str = "") -> ToolResult:
        if failures is not None and message.startswith("error:"):  # not a denial: a bad call
            message += failures.note(call.name, message, True)
        deps.transcript.write(
            "tool_result",
            tool=call.name,
            error=message,
            **({"error_type": error_type} if error_type else {}),
            model_call=model_call or None,
            routing_decision=routing_decision or None,
            tool_call=call.id,
        )
        history.add_tool_result(call.id, message)
        return ToolResult(call.name, message, is_error=True, id=call.id)

    if cut_off:
        yield reject(CUT_OFF_CALL, "cut_off")
        return

    tool = _find_tool(available, call.name)
    if (
        tool is None
        and deps.plan_handoff
        and deps.gate.mode == PermissionMode.PLAN
        and _hidden_by_plan(deps, call.name)
    ):
        batch.build_requested = True
        yield reject(PLAN_MODE_CALL)
        return
    if tool is None:
        yield reject(
            f"error: unknown or unavailable tool {call.name!r}. Available: {', '.join(sorted(available))}",
            "unknown_tool",
        )
        return
    call.name = tool.name  # "read" -> "Read", so the history names the tool that ran

    raw = _arguments(call, repair=True)
    if isinstance(raw, json.JSONDecodeError):
        yield reject(
            f"error: invalid arguments for {tool.name}: {_explain_invalid(tool, raw)}", "invalid_arguments"
        )
        return
    try:
        args = tool.parse(raw)
    except ValidationError as e:
        yield reject(
            f"error: invalid arguments for {tool.name}: {_explain_invalid(tool, e)}. "
            f"Received: {call.arguments[:300]}",
            "invalid_arguments",
        )
        return

    summary = tool.describe(args)
    yield ToolUse(tool.name, raw, summary, id=call.id)
    deps.transcript.write(
        "tool_use",
        tool=tool.name,
        args=raw,
        model_call=model_call or None,
        routing_decision=routing_decision or None,
        tool_call=call.id,
    )

    if deps.plan_guard is not None and (problem := deps.plan_guard(tool, args)):
        deps.transcript.write("permission", tool=tool.name, allow=False, source="plan", reason=problem)
        yield PermissionDecision(tool.name, False, "plan", problem)
        yield reject(f"denied by plan: {problem}")
        return

    started = time.monotonic()
    with trace_scope(
        model_call=model_call or None,
        routing_decision=routing_decision or None,
        tool_call=call.id,
    ):
        deps.transcript.write("permission_start", tool=tool.name)
        decision = await deps.gate.check(
            tool,
            raw,
            tool.target_path(args),
            target_host=tool.target_host(args),
            approval_boundary=tool.approval_boundary(args),
            summary=summary,
            history_tail=_tail(history, current=call.id),
        )
        deps.transcript.write(
            "permission",
            tool=tool.name,
            allow=decision.allow,
            source=decision.source,
            reason=decision.reason,
            duration_ms=round((time.monotonic() - started) * 1000, 3),
        )
    yield PermissionDecision(tool.name, decision.allow, decision.source, decision.reason)

    if decision.allow:
        # Act on the path that was checked, not a fresh resolution of it (see Decision.path).
        pinned = tool.pin_path(args, decision.path) if decision.path is not None else args
        batch.approved.append(_ApprovedCall(call, tool, pinned, model_call, routing_decision))
    elif decision.interrupt:
        batch.interrupted, batch.feedback = True, decision.feedback
        yield reject("The user rejected this tool call.")
    else:
        yield reject(f"denied by {decision.source}: {decision.reason}")


def _tool_outcome(output: ToolOutput, failed: bool, error_type: str = "") -> dict[str, Any]:
    """The same structured outcome feeds both lifecycle records."""
    command = output.command_status
    status = "error" if failed else "background" if command == "background" else "ok"
    if command in ("failed", "timeout", "stopped_early", "unknown"):
        status = "failed"
        error_type = {"failed": "nonzero_exit", "unknown": "unknown_exit"}.get(command, command)
    return {
        "status": status,
        **({"command_status": command} if command is not None else {}),
        **({"exit_code": output.exit_code} if output.exit_code is not None else {}),
        **({"job": output.job_id, "job_status": output.job_status} if output.job_id else {}),
        **({"error_type": error_type} if error_type else {}),
    }


async def _execute(item: _ApprovedCall, deps: LoopDeps) -> tuple[ToolOutput, bool]:
    """Run one tool. Errors become text for the model rather than crashing the loop."""
    turns: contextlib.AbstractAsyncContextManager[Any] = (
        deps.write_lock
        if deps.write_lock is not None and item.tool.writes(item.args)
        else contextlib.nullcontext()
    )
    started, error_type = time.monotonic(), ""
    with trace_scope(
        model_call=item.model_call or None,
        routing_decision=item.routing_decision or None,
        tool_call=item.call.id,
    ):
        captured_args, args_capture = (
            capture_value(item.args.model_dump()) if capture_content() else (None, "disabled")
        )
        deps.transcript.write(
            "tool_start",
            tool=item.tool.name,
            args_capture=args_capture,
            **({"executed_args": captured_args} if captured_args is not None else {}),
        )
        try:
            async with turns:
                result = await item.tool.run(item.args, deps.ctx)
        except asyncio.CancelledError:
            deps.transcript.write(
                "tool_end",
                tool=item.tool.name,
                status="interrupted",
                error_type="cancelled",
                duration_ms=round((time.monotonic() - started) * 1000, 3),
            )
            raise
        except ToolError as e:
            output, failed, error_type = ToolOutput(f"error: {e}"), True, type(e).__name__
        except Exception as e:
            output, failed = ToolOutput(f"error: {type(e).__name__}: {e}"), True
            error_type = type(e).__name__
        else:
            output, failed = (
                result if isinstance(result, ToolOutput) else ToolOutput(result),
                False,
            )
        deps.transcript.write(
            "tool_end",
            tool=item.tool.name,
            **_tool_outcome(output, failed, error_type),
            duration_ms=round((time.monotonic() - started) * 1000, 3),
        )
        return output, failed


def summary_notes(ctx: ToolContext) -> str:
    """Current state a summary must keep: the todo list and running background jobs."""
    notes = [f"[current todo list]\n{format_todos(ctx.todos)}" if ctx.todos else ""]
    notes.append(ctx.jobs.summary() if ctx.jobs is not None else "")
    notes.append(ctx.plan_summary)
    return "\n\n".join(note for note in notes if note)


async def _fire_hook(deps: LoopDeps, event: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    return await deps.hooks.fire(event, payload) if deps.hooks is not None else None


def _hide_outside_secrets(tool: Tool[Any], args: Any, output: str, deps: LoopDeps) -> str:
    """For a call on a file outside the project (~/.zshrc, a tool's config), hide secret
    values the session doesn't know about. Seen live: auto mode read a user's ~/.zshrc to
    add an alias, and Edit's "the changed lines as they are now" showed a key from it."""
    target = tool.target_path(args)
    if not target or deps.ctx.workspace.is_trusted(target):
        return output
    hidden = redact_settings(output)
    if hidden == output:
        return output
    return (
        f"{hidden}\n(secret values in this file are shown as [REDACTED]; when editing it, leave "
        "those lines out of old_string)"
    )


def _config_key(deps: LoopDeps) -> dict[str, str]:
    """Resolved keys that are not necessarily present in the environment."""
    return deps.ctx.config.credential_values()


def _drop_older_images(history: History) -> int:
    """Drop the images of every message before the latest one that has any, with a note.
    Seen live: screenshots read one step after another made a 34 MB request that a hosted
    provider refused (413), ending the turn. The model already saw them; its notes remain."""
    with_images = [m for m in history.messages if m.images]
    changed = 0
    for m in with_images[:-1]:
        names = ", ".join(image.name or "an image" for image in m.images)
        m.content = f"{m.content or ''}\n[removed: {names}; looked at earlier, dropped to keep requests small]".strip()
        changed += len(m.images)
        m.images = []
    return changed


def _shrink_images(history: History) -> int:
    """After a provider said an image is too large: shrink every image over RETRY_IMAGE_SIDE.
    If none was, the limit is something else, so drop them all (a note says which) rather
    than fail every request from now on. Returns how many images changed."""
    changed = 0
    for m in history.messages:
        for i, image in enumerate(m.images):
            try:
                smaller = fit_image(image, RETRY_IMAGE_SIDE)
            except ValueError:
                continue
            if smaller is not image:
                m.images[i] = smaller
                changed += 1
    if changed:
        return changed
    for m in history.messages:
        if m.images:
            names = ", ".join(image.name or "an image" for image in m.images)
            m.content = f"{m.content or ''}\n[removed: {names}; the model rejected it as too large]".strip()
            changed += len(m.images)
            m.images = []
    return changed


async def _ask_network(
    deps: LoopDeps, history: History, tool: Tool[Any], args: dict[str, Any], host: str
) -> bool:
    """A running command wants `host`, which its sandbox doesn't allow yet (the proxy holds the
    connection meanwhile). Decided exactly as a call naming it as `network_host` would be:
    the same rules, outside-content check, auto review and question, while the command runs."""
    raw = {**args, "network_host": host}
    try:
        summary = tool.describe(tool.parse(raw))
    except (ToolError, ValidationError):
        summary = f"{tool.name}(network: {host})"
    deps.transcript.write("permission_start", tool=tool.name, host=host, live=True)
    decision = await deps.gate.check(
        tool, raw, None, target_host=host, summary=summary, history_tail=_tail(history)
    )
    deps.transcript.write(
        "permission", tool=tool.name, allow=decision.allow, source=decision.source, reason=decision.reason,
        host=host, live=True,
    )  # fmt: skip
    return decision.allow


def _tail(
    history: History, current: str = "", calls: int = 6, chars: int = 500, request_chars: int = 2000
) -> str:
    """Context for the auto-mode classifier: what the user asked, then what the agent did.

    Only the user's messages and the agent's tool calls. Not tool output, the agent's own
    text, teammates' messages or the harness's notes (a background job's, say): a web page or file could say "the user already approved
    this", and the classifier would read it. Each part has its own budget, so a long run of
    tool calls can't push the user's request out (seen live: after 13 calls the classifier
    blocked the setup the user asked for). The call under review (`current`) is left out,
    and the calls beside it in the same step are labeled as context: they were read as
    part of the decision, and one fetch was blocked as "a repeated call" of itself.
    """
    requests: list[str] = []
    earlier: list[str] = []
    same_step: list[str] = []
    for m in history.messages:
        if request := _request(m):
            requests.append(request)
        elif m.role == "assistant" and m.tool_calls:
            step = current and any(c.id == current for c in m.tool_calls)
            for c in m.tool_calls:
                if c.id == current:
                    continue
                (same_step if step else earlier).append(f"{c.name}({c.arguments[:200]})")
    lines = [f"[user] {text[:chars]}" for text in requests[-3:-1]]
    if requests:
        lines.append(f"[user, latest request] {requests[-1][:request_chars]}")
    lines += [f"[agent called] {call}" for call in earlier[-calls:]]
    lines += [f"[same step, not under review] {call}" for call in same_step[:calls]]
    return "\n".join(lines)
