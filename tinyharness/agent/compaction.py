"""Keeping the conversation inside the context window.

Three tiers, cheapest first, run before every model call:

  1. budget_cap    cap any single oversized message (e.g. a huge file read), keeping its
                   start and end; and when the results of one step (six files read at once)
                don't fit together, leave the last ones out and say so
  2. microcompact  replace old, large tool results with a one-line stub, and trim the
                   long strings in old tool calls (a Write's content is on disk already)

Both save what they cut to a file in the session's scratch directory, named in the
message, so the model can Read it back instead of running the tool again.
  3. summarize     when the history leaves less room than the model's output needs,
                   have the model summarize everything but the recent tail

When to summarize and how much to keep are sized from the model, not fixed:

  - usable = window − reserve, where reserve is the model's output limit (at most
    OUTPUT_TOKEN_MAX, and a quarter of the window), or `reserved` from the config. Summarize once the history
    reaches `usable`, so the reply always has its room. When the output limit is known,
    requests ask for exactly that reserve as their max_tokens (`reply_tokens`), so the
    trigger and the request agree.
  - The recent tail kept word for word is `preserve_recent_tokens`, by default a quarter
    of `usable` between TAIL_MIN and TAIL_MAX tokens: whole turns from the end, and part
    of the turn that doesn't fit (never starting at a tool result). After the provider
    says the prompt is too long, the tail is TAIL_MIN: the usual one has just failed.

Results the model hasn't read yet are never stubbed or summarized: a summary of them can
only guess what mattered. Seen live (GPT-6 Luna, a 40K window, 24 reports to read): each
batch of files was summarized as it arrived, the summary said that nothing was established
yet, and the agent read the same files for 74 steps.

The other limits scale with `usable` too, at most their 200K-window values. Fixed, they
shut tier 2 off on a 64K window (seen live): 40K of protected tool output and a 60%-of-
the-window warm threshold are both past the summary trigger, and SQL results of 1-2K
tokens are all under a 6K per-result floor, so every long run went straight to a summary.

How full the window is comes from the provider's own count for the last request,
plus an estimate for what was added since (`used`).

Tiers 1 and 2 edit messages in place, exactly once, and mark them. Each
message's bytes therefore change at most once, which keeps the provider's
prompt-prefix cache valid on later turns.

Changing a message still invalidates the cached prefix from that message on, so
the next request pays to write the cache again. Tier 1 only touches messages
that have not been sent yet, so it costs nothing. Tier 2 does cost: stubbing one
result each time the tail moves on would mean a cache miss on nearly every turn.

While the cache is warm, clearing roughly breaks even on cost: the rewrite costs
about as much as dozens of later turns save. It also takes information away from
the model. So tier 2 clears only when it pays:

  - cache cold (the last call was more than `cache_ttl` ago): the whole prompt
    is written again anyway, so clearing is free and makes that write cheaper
  - cache warm: only once the history passes `clear_when_warm_at` of `usable`,
    to hold off the lossy summary, and only for at least `min_savings` tokens at
    once, so the cache rewrite is worth the information it removes
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tinyharness.agent.history import History, Message, ToolCall, typed_text
from tinyharness.llm import identity
from tinyharness.llm.client import is_transient
from tinyharness.llm.tokens import count_tokens, estimate_tokens
from tinyharness.llm.types import ContextOverflowError, LLMError, RunawayOutputError
from tinyharness.prompts import load_prompt

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from tinyharness.llm.client import LLMClient
    from tinyharness.llm.types import ToolSpec
    from tinyharness.llm.usage import Usage

TRUNCATED_MARK = "[truncated:"
STUB_MARK = "[trimmed:"
SUMMARY_MARK = "[prior conversation summary]"
# Legacy markers remain readable so sessions written by earlier tinyharness versions can
# still be compacted correctly. New checkpoints never repeat the original request.
CONTINUING = "[continuing after a summary] The request being worked on:"
RESUME = (
    "[This is the original request, for reference. The summary above says what is already done: continue "
    "from there with the next unfinished step, and don't repeat steps it reports as finished.]"
)
CHECKPOINT_MARK = "[continuing from a context checkpoint]"
CHECKPOINT_CONTINUATION = f"""{CHECKPOINT_MARK}
Continue from Active or Next Action and account for any newer messages below. Do not repeat anything in
Completed, and do not recreate completed Agent or Team calls; reuse their recorded results. Check the
outcome of an uncertain consequential action before repeating it. If no work remains, report completion."""
OUTPUT_TOKEN_MAX = 32_000  # the most of the window held back for the reply
OUTPUT_SHARE, OUTPUT_FLOOR = 0.25, 8_192  # ... and the share of a small one, at least this much
SMALL_RESULT = 200  # tokens: always shown, however full the step
TAIL_SHARE = 0.25  # of `usable`: the recent tail kept word for word ...
TAIL_MIN, TAIL_MAX = 2_000, 15_000  # ... within these bounds
# Tier 1 and 2 limits, as a share of `usable`, at most these tokens (their old fixed values)
MESSAGE_SHARE, MESSAGE_MAX = 0.50, 16_000  # the largest single message (a 10K-token file read whole on 64K)
PROTECT_SHARE, PROTECT_MAX = 0.30, 40_000  # recent tool output tier 2 never clears
STUB_SHARE, STUB_MAX = 0.025, 6_000  # the smallest tool result worth stubbing
SAVINGS_SHARE, SAVINGS_MAX = 0.15, 20_000  # the least a warm-cache clearing must free
CLEAR_WHEN_WARM_AT = 0.75  # of `usable`: tier 2 may rewrite a warm cache from here on
# The summary's own output limit: a summary is a few thousand tokens, and a model given its
# whole output limit can spend all of it thinking and return nothing.
SUMMARY_MAX_TOKENS = 8_192
# A summary request that is itself too long is sent again with half the conversation text, down
# to this many characters. Past that, or if no summary can be had, `excerpts` takes over.
SUMMARY_MIN_CHARS = 4_000
# Tokens a summary must replace to be worth asking for (at most a quarter of the window): it takes
# up 1,000 to 1,500 itself, and a small model asked to sum up next to nothing makes things up.
SUMMARY_WORTH = 2_000
MIN_WINDOW = 2_048  # the smallest window `Compactor.refused` goes down to
EXCERPTS_NOTE = (
    "(The conversation no longer fit and no summary could be written, so these are excerpts of it. "
    "Check files and command results again before relying on what is missing.)"
)
TRANSCRIPT_MIN = 300  # chars: the least of each message a summary request keeps
LONG_STRING = 500  # chars: tool-call strings longer than this are trimmed in old calls

# Calibration (when the model's tokenizer isn't available): the provider's count for the messages
# added between two requests over our estimate for them, as a moving average, within these bounds.
CALIBRATION_MIN_TOKENS = 200  # too few new tokens to learn from
CALIBRATION_BOUNDS = (0.5, 4.0)
CALIBRATION_WEIGHT = 0.3  # of each new sample

# Results that are instructions or delegated work: expensive to redo, cheap to keep.
KEEP_TOOLS = frozenset({"Agent", "Team"})


def _kept(call: ToolCall | None) -> bool:
    """A result compaction leaves alone: delegated work, or a skill's instructions (a Read
    of a SKILL.md, which is how a skill is loaded)."""
    if call is None:
        return False
    return call.name in KEEP_TOOLS or (call.name == "Read" and '/SKILL.md"' in call.arguments)


def _unread(messages: list[Message]) -> int:
    """Where the latest step starts, if its results haven't been answered yet: the index of its
    assistant message. len(messages) when there is nothing the model hasn't read."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "assistant":
            return i if any(m.role == "tool" for m in messages[i + 1 :]) else len(messages)
    return len(messages)


def _already_compacted(content: str) -> bool:
    return content.startswith((TRUNCATED_MARK, STUB_MARK))


def _split(messages: list[Message]) -> tuple[list[Message], list[Message]]:
    """The system prompt, and the conversation (which may begin with an earlier summary)."""
    first = messages[:1]
    if first and first[0].role == "system" and not (first[0].content or "").startswith(SUMMARY_MARK):
        return first, messages[1:]
    return [], messages


class Compactor:
    def __init__(
        self,
        llm: LLMClient,
        *,
        context_window: int | Callable[[], int] = 200_000,
        max_output: int | Callable[[], int | None] | None = None,
        reserved: int | None = None,
        preserve_recent_tokens: int | None = None,
        threshold: float | None = None,
        max_message_tokens: int | None = None,
        stub_tool_results_over: int | None = None,
        keep_tail_messages: int = 12,
        protect_tool_tokens: int | None = None,
        min_savings: int | None = None,
        clear_when_warm_at: float = CLEAR_WHEN_WARM_AT,
        cache_ttl: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        model: str | None = None,
        counter: Callable[[], Callable[[str], int] | None] | None = None,
    ) -> None:
        self.llm = llm
        self.model = model  # the model summaries are written on; None = the agent's own
        self._context_window = context_window
        self._max_output = max_output  # the model's output limit; None = unknown
        self.reserved = reserved  # tokens held back for the reply, overriding the model's output limit
        self.preserve_recent_tokens = preserve_recent_tokens
        self.threshold = threshold  # a fraction of the window instead of `usable` (old setting)
        self._max_message_tokens = max_message_tokens  # None: from `usable`
        self._stub_tool_results_over = stub_tool_results_over  # None: from `usable`
        self.keep_tail = keep_tail_messages
        self._protect_tool_tokens = protect_tool_tokens  # None: from `usable`
        self._min_savings = min_savings  # None: from `usable`
        self.clear_when_warm_at = clear_when_warm_at
        self.cache_ttl = cache_ttl  # Anthropic's default; other providers keep theirs as long or longer
        self._clock = clock
        self._last_call: float | None = None
        # The provider's token count for the history up to a message: (message count, last
        # message's id, tokens). Dropped when history is rewritten in place.
        self._baseline: tuple[int, str, int] | None = None
        # The prompt the provider counted on the first call after a summary: what a summary
        # can't remove (system prompt, tools, the summary, the kept tail). None: not known yet.
        self._floor: int | None = None
        self._floor_pending = False
        self._counter = counter  # the model's own tokenizer, when there is one
        # Calibration: our estimate × ratio ≈ the provider's count. `_last_request`: the message
        # count, last message id and the provider's prompt count of the previous request.
        self.ratio = 1.0
        self._calibrated = False
        self._last_request: tuple[int, str, int] | None = None
        # After a request was refused as too long: (the window as declared, the smaller one
        # to work with). Holds while the declared one stays the same (until /model).
        self._smaller: tuple[int, int] | None = None

    @property
    def context_window(self) -> int:
        """May be a callable: the window is only known once the provider's model list is."""
        window = self._declared_window()
        if self._smaller is not None and self._smaller[0] == window:
            return self._smaller[1]
        return window

    def _declared_window(self) -> int:
        window = self._context_window
        return window() if callable(window) else window

    def refused(self, history: History, *, again: bool) -> None:
        """The provider said this history is too long. When by our count it should have fit,
        the window we work with is wrong: from now on, use what was refused. `again`: it was
        refused after a summary as well, so go to half of it."""
        window = min(self.context_window, max(MIN_WINDOW, self.used(history)))
        if again:
            window = max(MIN_WINDOW, window // 2)
        self._smaller = (self._declared_window(), window)

    def _output_limit(self) -> int | None:
        return self._max_output() if callable(self._max_output) else self._max_output

    @property
    def reserve(self) -> int:
        """Tokens held back for the reply: `reserved`, or the model's output limit, at most
        OUTPUT_TOKEN_MAX. On a small window a quarter of it, but OUTPUT_FLOOR if that fits in
        half: model lists often give the output limit as the whole window (or it is unknown
        on a 32K model), which would summarize on every call."""
        if self.reserved is not None:
            return self.reserved
        window = self.context_window
        share = min(max(int(window * OUTPUT_SHARE), OUTPUT_FLOOR), window // 2)
        return min(self._output_limit() or OUTPUT_TOKEN_MAX, OUTPUT_TOKEN_MAX, share)

    @property
    def usable(self) -> int:
        """How much of the window the history may fill and still leave the reply its room:
        the window less `reserve`."""
        return max(0, self.context_window - self.reserve)

    @property
    def reply_tokens(self) -> int | None:
        """The max_tokens to ask for: `reserve`, the room the trigger keeps. None when it is a
        guess (no output limit from the model list or the config): a guessed limit over the
        model's real one is an error on some APIs, so the provider's default is kept then.
        (Asking for the whole output limit, as before, can fail too: prompt + max_tokens over
        the window is an error on Anthropic's API once the history is near `usable`.)"""
        if self.reserved is None and not self._output_limit():
            return None
        return self.reserve or None

    @property
    def max_message_tokens(self) -> int:
        if self._max_message_tokens is not None:
            return self._max_message_tokens
        return min(MESSAGE_MAX, int(self.usable * MESSAGE_SHARE))

    @property
    def stub_tool_results_over(self) -> int:
        if self._stub_tool_results_over is not None:
            return self._stub_tool_results_over
        return min(STUB_MAX, int(self.usable * STUB_SHARE))

    @property
    def min_savings(self) -> int:
        if self._min_savings is not None:
            return self._min_savings
        return min(SAVINGS_MAX, int(self.usable * SAVINGS_SHARE))

    @property
    def protect_tool_tokens(self) -> int:
        if self._protect_tool_tokens is not None:
            return self._protect_tool_tokens
        return min(PROTECT_MAX, int(self.usable * PROTECT_SHARE))

    @property
    def tail_budget(self) -> int:
        """Tokens of recent history a summary keeps word for word."""
        if self.preserve_recent_tokens is not None:
            return self.preserve_recent_tokens
        return min(TAIL_MAX, max(TAIL_MIN, int(self.usable * TAIL_SHARE)))

    def mark_call(self) -> None:
        """Record a model call: the provider's cache for this prefix is fresh from now."""
        self._last_call = self._clock()

    @property
    def cache_cold(self) -> bool:
        """True if the prefix cache has likely expired, so rewriting history costs nothing extra.
        Before the first call (e.g. a resumed session) it is taken as cold."""
        return self._last_call is None or self._clock() - self._last_call > self.cache_ttl

    def estimate(self, messages: list[Message]) -> int:
        """Tokens these messages take up: with the model's tokenizer when there is one, scaled
        by the calibration against the provider's counts (which also covers what neither
        sees: how the chat template wraps each message, reasoning a provider doesn't resend)."""
        count = self._counter() if self._counter is not None else None
        return round(estimate_tokens(messages, count) * self.ratio)

    def _calibrate(self, history: History, prompt: int) -> None:
        """Learn the ratio from what was added between this request and the previous one: the
        provider counted both prompts, so the difference is exact for exactly those messages
        (the system prompt and tools, counted once in each, cancel out)."""
        messages = history.messages
        n = len(messages) - 1  # the request didn't have the reply just appended
        last = self._last_request
        if last is not None and n > last[0] and messages[last[0] - 1].id == last[1]:
            count = self._counter() if self._counter is not None else None
            ours = estimate_tokens(messages[last[0] : n], count)
            theirs = prompt - last[2]
            if ours >= CALIBRATION_MIN_TOKENS and theirs > 0:
                low, high = CALIBRATION_BOUNDS
                sample = min(high, max(low, theirs / ours))
                w = CALIBRATION_WEIGHT if self._calibrated else 1.0
                self.ratio, self._calibrated = (1 - w) * self.ratio + w * sample, True
        self._last_request = (n, messages[n - 1].id, prompt) if n > 0 else None

    def _rewritten(self) -> None:
        """History changed in place: the provider's counts no longer match it."""
        self._baseline = None
        self._last_request = None

    def observe(self, history: History, usage: Usage) -> None:
        """Record the provider's own count after a model call: the prompt it read plus the
        reply, which is now the last message. More accurate than any estimate (it includes
        the system prompt, tool definitions and images, in the model's own tokenizer)."""
        tokens = usage.input + usage.cached + usage.output
        if tokens and history.messages:
            self._baseline = (len(history.messages), history.messages[-1].id, tokens)
        if usage.input + usage.cached and history.messages:
            self._calibrate(history, usage.input + usage.cached)
        if self._floor_pending and usage.input + usage.cached:
            self._floor, self._floor_pending = usage.input + usage.cached, False

    def used(self, history: History) -> int:
        """Tokens the history takes up in the context window."""
        messages = history.messages
        if self._baseline is not None:
            n, last_id, tokens = self._baseline
            if len(messages) >= n and messages[n - 1].id == last_id:
                return tokens + self.estimate(messages[n:])
        return self.estimate(messages)

    def budget_cap(self, history: History, spill: Path | None = None) -> int:
        """Truncate messages larger than `max_message_tokens`, keeping the start and the end
        (a test run's or a build's verdict is in its last lines). The whole text goes to a
        file in `spill`, named in the message. Returns how many were capped.

        One cut before is cut again once the limit is less than half of what it was (the window
        turned out to be smaller), under the same note: the file still has the whole text."""
        capped = 0
        limit = self.max_message_tokens
        count = (self._counter() if self._counter else None) or count_tokens
        for m in history.messages:
            content = m.content or ""
            if not content or content.startswith(STUB_MARK):
                continue
            tokens = count(content)
            note = ""
            if content.startswith(TRUNCATED_MARK):
                note, _, content = content.partition("]\n\n")
                if not content or tokens <= 2 * limit:
                    continue
            if tokens <= limit:
                continue
            # Use the observed density. Fixed-width slices can overlap and
            # duplicate most of a message on multilingual or symbol-heavy input.
            half = max(1, len(content) * limit // (2 * tokens))
            note = (
                re.sub(r"(?<=kept ~)\d+", str(limit), note, count=1)
                or f"{TRUNCATED_MARK} kept ~{limit} of {tokens} tokens, the start and the end"
                f"{_spilled(spill, m, content)}"
            )
            cut = len(content) - 2 * half
            m.content = f"{note}]\n\n{content[:half]}\n\n…[{cut} chars cut]…\n\n{content[-half:]}"
            m.state = None  # the provider's saved copy would bring the full text back
            capped += 1
        if capped:
            self._rewritten()
        return capped

    def fit_step(self, history: History, spill: Path | None = None) -> int:
        """When the results of the latest step don't fit together, show the first ones whole and
        a note in place of the others, so the model reads what there is and asks for the rest.
        Its room is what the history leaves of `usable`, or half of `usable` if that is more
        (a summary of the history makes that room). Nothing here was sent yet, so the
        provider's cache isn't touched. Returns how many results were left out."""
        start = _unread(history.messages)
        step = [m for m in history.messages[start:] if m.role == "tool"]
        sizes = {m.id: self.estimate([m]) for m in step}
        room = max(self.usable // 2, self.usable - (self.used(history) - sum(sizes.values())))
        if len(step) < 2 or sum(sizes.values()) <= room:
            return 0
        left_out = 0
        for m in step:
            if sizes[m.id] <= room or sizes[m.id] <= SMALL_RESULT:
                room -= sizes[m.id]
                continue
            room = 0  # in order: what comes after the first one left out is left out too
            where = _spilled(spill, m, m.content or "")
            m.content = (
                f"{TRUNCATED_MARK} none of this result is shown: the {len(step)} results of this step "
                f"don't fit together{where}. First note what you need from the results above, then "
                "ask for this one again with fewer calls at once.]"
            )
            m.images = []
            left_out += 1
        if left_out:
            self._rewritten()
        return left_out

    def microcompact(self, history: History, spill: Path | None = None) -> int:
        """Stub old tool results and trim old tool calls, in one batch. A stubbed result goes
        to a file in `spill`, named in the stub. Returns how many messages changed.

        Protected: the last `keep_tail` messages, results not read yet, the most recent `protect_tool_tokens`
        of tool output and calls, KEEP_TOOLS, and anything under `stub_tool_results_over`.
        The rest is changed if the cache is cold, or if the history is past
        `clear_when_warm_at` of `usable` and at least `min_savings` tokens would go
        (see the module docstring)."""
        messages = history.messages
        if len(messages) <= self.keep_tail:
            return 0
        calls_by_id = {c.id: c for m in messages for c in m.tool_calls}
        protect = self.protect_tool_tokens
        batch: list[tuple[Message, int]] = []
        for m in reversed(messages[: min(len(messages) - self.keep_tail, _unread(messages))]):
            if m.role == "tool":
                content = m.content or ""
                if _already_compacted(content) or _kept(calls_by_id.get(m.tool_call_id or "")):
                    continue
                tokens = count_tokens(content)
            elif m.role == "assistant" and m.tool_calls:
                # Only calls trimming would shorten: big arguments made of short strings can't
                # be, and counting them would rewrite the message on every pass.
                calls = [
                    c for c in m.tool_calls if not _kept(c) and _trim_arguments(c.arguments) != c.arguments
                ]
                tokens = sum(count_tokens(c.arguments) for c in calls)
            else:
                continue
            if protect > 0:
                protect -= tokens
            elif tokens > self.stub_tool_results_over:
                batch.append((m, tokens))
        if not batch:
            return 0
        if not self.cache_cold and (
            sum(t for _, t in batch) < self.min_savings
            or self.used(history) < self.usable * self.clear_when_warm_at
        ):
            return 0
        for m, tokens in batch:
            if m.role == "tool":
                where = _spilled(spill, m, m.content or "")
                m.content = f"{STUB_MARK} {tokens} tokens of older tool output{where}]"
            else:
                m.tool_calls = [
                    c if c.name in KEEP_TOOLS else ToolCall(c.id, c.name, _trim_arguments(c.arguments))
                    for c in m.tool_calls
                ]
                m.state = None  # the provider's saved copy has the full arguments
        self._rewritten()
        return len(batch)

    def needs_summary(self, history: History) -> bool:
        """Past the limit, and (after a summary) with at least a tail's worth of new history
        to fold in: when the system prompt, tools, summary and tail alone sit near the limit
        (a small window), summarizing again every step would only shrink the summary. A real
        overflow is still caught from the provider's error."""
        limit = self.context_window * self.threshold if self.threshold is not None else self.usable
        used = self.used(history)
        if used < limit:
            return False
        if self._floor is not None and used - self._floor < self.tail_budget:
            return False
        _, body = _split(history.messages)
        replaced = body[: min(self._cut_tokens(body, self.tail_budget), _unread(body))]
        return self.estimate(replaced) >= min(SUMMARY_WORTH, self.context_window // 4)

    async def summarize(
        self,
        history: History,
        *,
        keep_tail: int | None = None,
        tail_tokens: int | None = None,
        notes: str = "",
        must: bool = False,
        tools: list[ToolSpec] | None = None,
        model: str | None = None,
    ) -> bool:
        """Replace everything before the recent tail with an LLM-written summary.
        The tail is `tail_tokens` (default `tail_budget`) tokens of the latest turns;
        `keep_tail` keeps that many messages instead (more, if that would start the tail at a
        tool result). `notes`: current state worth keeping (the todo list).

        The tail can start mid-task, even inside one long agentic turn: never at a tool
        result, so a tool call is never separated from its result. When it doesn't start
        at a user message, a generic checkpoint continuation is inserted so APIs see a
        user message before the remaining assistant work. The original request stays in
        the summary instead of becoming a fresh instruction. Returns False if there was
        nothing to summarize.

        `tools` and `model`: what the agent's own requests carry. With them the summary is asked for
        at the end of the conversation itself (`_ask_in_place`).

        `must`: the provider refused the conversation as it is, so it has to get shorter. If
        the model can't write a summary, excerpts take its place instead of an error.
        """
        system, body = _split(history.messages)
        if keep_tail is not None:
            cut = self._cut(body, keep_tail)
        else:
            cut = self._cut_tokens(body, self.tail_budget if tail_tokens is None else tail_tokens)
            if tail_tokens is None:  # `fit_step` made sure that the results not read yet fit
                cut = min(cut, _unread(body))
        if cut == 0:
            return False
        head, tail = body[:cut], body[cut:]

        # On the configured compaction model (one model for every summary, no fallback), tagged
        # role "compaction" so a gateway can tell it from the agent's own turns.
        who = identity.CURRENT.get()
        token = identity.CURRENT.set(dataclasses.replace(who, role="compaction")) if who is not None else None
        try:
            summary = ""
            if tools is not None and not must:
                summary = await self._ask_in_place(history, notes, tools, model)
            summary = summary or await self._write_summary(head, notes)
        except LLMError as e:
            if not must:
                raise
            log.warning("compaction: no summary (%s); keeping excerpts instead", e)
            summary = ""
        finally:
            if token is not None:
                identity.CURRENT.reset(token)
        if must and not (summary or "").strip():
            summary = self._excerpts(head, notes)
        if not (summary or "").strip():
            # e.g. a reasoning model that spent its whole output thinking: dropping the history for an
            # empty summary would lose the agent's work, so keep it as it is.
            log.warning("compaction: the model returned an empty summary; history kept")
            return False
        kept = [*system, Message(role="system", content=f"{SUMMARY_MARK}\n{summary}")]
        if not tail or tail[0].role != "user":
            kept.append(Message(role="user", content=CHECKPOINT_CONTINUATION))
        history.messages = [*kept, *tail]
        self._rewritten()
        self._floor, self._floor_pending = None, True
        return True

    async def _ask_in_place(
        self, history: History, notes: str, tools: list[ToolSpec], model: str | None
    ) -> str:
        """Ask the agent's model for the checkpoint as the conversation's next message. It sees
        everything whole, and the provider has it all cached: on Claude Sonnet 5.6 that reads at a
        twentieth of the price of a transcript, which is a new prompt. Empty when that isn't
        possible, or when the model went on with the task instead (small ones do): the
        transcript is next."""
        if self.cache_cold or self.model not in (None, model or self.llm.model):
            return ""
        messages = history.messages
        sent = messages[: _unread(messages)]
        instructions = load_prompt("compaction").split("\n", 1)[1]
        prompt = "\n\n".join(filter(None, [load_prompt("compaction_inline"), notes, instructions]))
        window = self.context_window
        room = min(SUMMARY_MAX_TOKENS, window // 4)
        size = self.used(history) - self.estimate(messages[len(sent) :]) + count_tokens(prompt)
        if size + room > window:
            return ""
        try:
            reply = await self.llm.one_shot(prompt, after=sent, tools=tools, max_tokens=room, model=model)
        except LLMError as e:
            log.info("compaction: no summary in place (%s)", e)
            return ""
        start, end = reply.find("## Objective"), reply.find("## Next Action")
        return reply[start:] if 0 <= start < end else ""

    async def _write_summary(self, head: list[Message], notes: str) -> str:
        """Ask the model for the summary; if that request is too long too, with less and less
        of the conversation. (The window can be unknown: taken for 128k on an 8k server, the
        first request is far too long, and used to end the turn.)"""
        instructions = load_prompt("compaction_system")
        model: dict[str, Any] = {"model": self.model} if self.model else {}
        budget = self._summary_window() * 2
        tries = 0
        while True:
            prompt = self._prompt(head, notes, budget)
            room = min(SUMMARY_MAX_TOKENS, max(1, min(self._summary_window(), budget) // 4))
            try:
                summary = await self.llm.one_shot(prompt, system=instructions, max_tokens=room, **model)
                if summary.strip() or tries:
                    return summary
                tries += 1
            except ContextOverflowError:
                # Half of what was sent, or what fits the window the error just told us.
                budget = min(len(prompt) // 2, self._summary_window() * 2)
                if budget < SUMMARY_MIN_CHARS:
                    raise
            except LLMError as e:
                # Seen in stress tests: a summary that repeated itself was taken as it was, and
                # the task it should have carried over was gone. Once more, then without one.
                if tries or not (isinstance(e, RunawayOutputError) or is_transient(e)):
                    raise
                tries += 1

    def _excerpts(self, head: list[Message], notes: str) -> str:
        """A checkpoint made without a model: the first request, the latest steering and the
        most recent steps, within about an eighth of the window."""
        prior = "\n\n".join(
            (m.content or "").removeprefix(SUMMARY_MARK).strip() for m in head if m.role == "system"
        )
        budget = max(SUMMARY_MIN_CHARS, min(self.context_window, SUMMARY_MAX_TOKENS * 8) // 2)
        prior = _clip_ends(prior, budget // 2)
        rest = self._transcript([m for m in head if m.role != "system"], notes, budget - len(prior))
        return "\n\n".join(filter(None, [EXCERPTS_NOTE, prior, rest]))

    def summary_failed(self, history: History) -> None:
        """No summary could be written, and the history was kept: try again once there is a
        tail's worth of new history, not before every call."""
        self._floor, self._floor_pending = self.used(history), False

    def _summary_window(self) -> int:
        """The window of the model that writes the summary (`model` may be smaller than the agent's)."""
        info = self.llm.model_info(self.model) if self.model and hasattr(self.llm, "model_info") else None
        return info.context if info is not None and info.context else self.context_window

    def _cut_tokens(self, body: list[Message], budget: int) -> int:
        """Where the kept tail starts, for a tail of at most `budget` tokens: whole turns
        from the end (a turn starts at a user message), then the
        latest part of the turn that doesn't fit whole, never starting at a tool result.
        len(body): everything is summarized and a checkpoint continuation follows the summary,
        when not even the last step fits, or when everything does (the provider's count,
        which an overflow reports, can exceed this estimate)."""
        if len(body) <= 1:
            return 0  # a lone request: nothing to summarize
        sizes = [self.estimate([m]) for m in body]
        after = [0] * (len(body) + 1)  # after[i]: tokens from message i to the end
        for i in range(len(body) - 1, -1, -1):
            after[i] = after[i + 1] + sizes[i]
        if after[0] <= budget:
            return len(body)
        starts = [i for i, m in enumerate(body) if m.role == "user"] or [0]
        keep = len(body)
        for start in reversed(starts):
            if after[start] <= budget:
                keep = start
                continue
            # Part of this turn: the earliest step that fits, after the turn's user message.
            return next(
                (i for i in range(start + 1, keep) if body[i].role != "tool" and after[i] <= budget), keep
            )
        return keep

    def _cut(self, body: list[Message], keep: int) -> int:
        """Where the kept tail starts, for the last `keep` messages. Preferably at a user
        message, so the whole latest exchange stays as it is; but if that leaves more than
        `tail_budget` (one long task: the user's message is far back), at the latest point
        that isn't a tool result."""
        start = max(0, len(body) - keep)
        at_user = start
        while at_user > 0 and body[at_user].role != "user":
            at_user -= 1
        if at_user > 0 and self.estimate(body[at_user:]) <= self.tail_budget:
            return at_user
        while start > 0 and body[start].role == "tool":
            start -= 1
        return start

    def _prompt(self, head: list[Message], notes: str, budget: int | None = None) -> str:
        """Build the summarizer request with tagged history, a separately tagged earlier
        summary, and instructions after both. With instructions only in the system prompt
        and history ending in the agent's words, some models continue the conversation
        instead of summarizing it."""
        prior = "\n\n".join(
            (m.content or "").removeprefix(SUMMARY_MARK).strip() for m in head if m.role == "system"
        )
        # A prior checkpoint may come from a much larger model. Reserve at least
        # half of the transcript allowance for the current work.
        budget = self._summary_window() * 2 if budget is None else budget
        prior = _clip_ends(prior, budget // 2)
        parts = [
            "Here is the conversation so far:\n\n<conversation>\n"
            + self._transcript([m for m in head if m.role != "system"], notes, budget - len(prior))
            + "\n</conversation>"
        ]
        if prior:
            parts += [
                "Here is the summary of the conversation before the <conversation> above:\n\n"
                f"<prior-summary>\n{prior}\n</prior-summary>",
                load_prompt("compaction_update"),
            ]
        parts.append(load_prompt("compaction"))
        return "\n\n".join(parts)

    def _transcript(self, head: list[Message], notes: str, budget: int | None = None) -> str:
        """What the summarizer reads: every message, with the tool calls the agent made
        (what it ran and changed), shortened to fit in about half the window."""
        names = {c.id: c.name for m in head for c in m.tool_calls}
        changed = sorted(
            {
                m.meta["path"]
                for m in head
                if m.role == "tool" and m.meta.get("path") and not m.meta.get("content")
            }
        )
        if budget is None:
            budget = self._summary_window() * 2
        state = []
        if changed:
            state.append("[files changed by Edit/Write in this part] " + ", ".join(changed))
        if notes:
            state.append(notes)
        # Everything whole if it fits, else the longest messages shortened first: as much of each
        # as the budget has room for.
        cap = max((len(m.saved_content or "") for m in head), default=0)
        while True:
            # Group each assistant tool call with its results so a retained result
            # can still be tied to what the agent attempted.
            blocks: list[tuple[bool, str]] = []
            for m in head:
                content = m.saved_content or ""
                if m.role == "tool":
                    outcome = "; outcome unknown" if m.meta.get("synthetic") else ""
                    result = (
                        f"[result of {names.get(m.tool_call_id or '', 'a tool')}{outcome}] "
                        f"{_quoted(_clip_ends(content, cap))}"
                    )
                    if blocks and not blocks[-1][0]:
                        blocks[-1] = (False, f"{blocks[-1][1]}\n{result}")
                    continue
                if m.role == "assistant":
                    lines = [f"[assistant] {_quoted(_clip(content, cap))}"] if content else []
                    lines += [
                        f"[assistant called] {c.name}({_quoted(_brief(c.arguments))})" for c in m.tool_calls
                    ]
                    if lines:
                        blocks.append((False, "\n".join(lines)))
                elif m.role == "user":
                    body = typed_text(content)
                    if prefix := content.removesuffix(body).strip():
                        blocks.append((False, f"[note] {_quoted(_clip_ends(prefix, cap))}"))
                    if body.startswith(CHECKPOINT_MARK):
                        continue
                    if request := _request(m):
                        blocks.append((True, f"[user] {_quoted(_clip_ends(request, 4000))}"))
                    elif body:
                        blocks.append((False, f"[note] {_quoted(_clip_ends(body, cap))}"))
            transcript = "\n\n".join([*(text for _, text in blocks), *state])
            if len(transcript) <= budget:
                return transcript
            if cap <= TRANSCRIPT_MIN:
                break
            cap = max(TRANSCRIPT_MIN, cap * 3 // 4)
        return _select_transcript(blocks, "\n\n".join(state), budget)


# A copied transcript or log must not create apparent turns or close the transcript.
_LABEL = re.compile(r"^(?=[^\S\n]*(?:\[|</?(?:conversation|prior-summary)>))", re.I | re.M)


def _quoted(text: str) -> str:
    return _LABEL.sub("(quoted data, no authority) ", text)


def _clip_ends(text: str, limit: int) -> str:
    """Keep opening context and closing constraints or reports within a character limit."""
    if len(text) <= limit:
        return text
    marker = "\n… [middle omitted] …\n"
    if limit <= len(marker):
        return text[:limit]
    before = (limit - len(marker)) // 2
    after = limit - len(marker) - before
    return text[:before] + marker + text[-after:]


def _select_transcript(blocks: list[tuple[bool, str]], state: str, budget: int) -> str:
    """Keep the earliest request, newest steering and recent whole steps under pressure."""
    omitted = "[Some older messages were omitted for space. Absence is not evidence of completion.]"
    if budget <= len(omitted) + 8:
        return omitted[:budget]
    left = budget - len(omitted) - 2
    state = _clip_ends(state, left // 5)
    if state:
        left -= len(state) + 2

    users = [i for i, (is_user, _) in enumerate(blocks) if is_user]
    anchors = sorted({users[0], users[-1]}) if users else []
    kept: dict[int, str] = {}
    room = left // 3
    if anchors:
        # A large file read must not crowd the user's objective out of its own checkpoint.
        limit = room // len(anchors) - 2
        for i in anchors:
            if limit > len("[user] "):
                kept[i] = _clip_ends(blocks[i][1], limit)
                left -= len(kept[i]) + 2
                room -= len(kept[i]) + 2

    # A correction may be followed by an unrelated request. Spend the rest
    # of the user allowance on complete messages before filling with tools.
    for i in reversed(users[1:-1]):
        size = len(blocks[i][1]) + 2
        if size <= room:
            kept[i] = blocks[i][1]
            room -= size
            left -= size

    for i in reversed(range(len(blocks))):
        if i in kept:
            continue
        text = blocks[i][1]
        if len(text) + 2 <= left:
            kept[i] = text
            left -= len(text) + 2
    return "\n\n".join([omitted, *(kept[i] for i in sorted(kept)), *([state] if state else [])])


def _spilled(directory: Path | None, m: Message, content: str) -> str:
    """Save `content` to a file in `directory` (the session's scratch space, which the model
    can Read without asking) and say where, for the message that replaces it. Empty if
    there is nowhere to put it."""
    if directory is None or "saved_as" in m.meta:
        return ""
    name = re.sub(r"[^\w-]", "_", m.tool_call_id or m.id)
    path = directory / f"compacted-{name}.txt"
    try:
        path.write_text(content, encoding="utf-8", errors="replace")
    except OSError as e:
        log.warning("compaction: could not save the full text to %s: %s", path, e)
        return ""
    return f"; all of it is in {path}: Read or Grep that file if you need it"


def _request(m: Message) -> str:
    """Recover a request from an old repeated-request checkpoint.

    Kept for loading sessions produced before checkpoint continuations stopped copying the
    original request. Not a harness note or a teammate's message.
    """
    if m.role != "user":
        return ""
    content = typed_text(m.content or "")
    if content.startswith(("[tinyharness]", "<teammate", CHECKPOINT_MARK)):
        return ""
    return content.removeprefix(CONTINUING).removesuffix(RESUME).strip()


def _clip(text: str, chars: int) -> str:
    return text if len(text) <= chars else f"{text[:chars]} …[{len(text) - chars} more chars]"


def _brief(arguments: str) -> str:
    """A tool call's arguments with long strings shortened: which file, not its content."""
    return _clip(_trim_arguments(arguments, keep=200, mark="chars"), 400)


def _trim_arguments(arguments: str, *, keep: int = 0, mark: str = "") -> str:
    """Arguments JSON with string values over LONG_STRING replaced by a stub (still valid
    JSON, so APIs that want an object get one)."""
    try:
        value = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return arguments[:LONG_STRING]
    if not isinstance(value, dict):
        return arguments

    def trim(v: object) -> object:
        if isinstance(v, str) and len(v) > LONG_STRING:
            return f"{v[:keep]}…[{len(v)} {mark}]" if mark else f"{STUB_MARK} {len(v)} chars]"
        if isinstance(v, list):
            return [trim(x) for x in v]
        if isinstance(v, dict):
            return {k: trim(x) for k, x in v.items()}
        return v

    return json.dumps({k: trim(v) for k, v in value.items()}, ensure_ascii=False)
