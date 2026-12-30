"""Turning the agent's event stream into terminal output.

Output is split in two:

    permanent   finished Markdown blocks, completed tool calls, todo lists.
                Printed once, scrolls up like normal terminal output.
    live        the Markdown block still streaming, tool calls still running,
                and the spinner. Redrawn in place at the bottom of the screen.

Each tool call is one row: a status glyph, the tool (colored by what it does:
looking, changing, running, the web, agents), what it was called on, and on the
right what came of it and how long it took. Subagents show under their call while they
run; once done they fold into its row (a failed one keeps a line of its own):

    ✓ Read    src/app.py                                         120 lines
    ✓ Edit    src/app.py                                           +4 −1
    ✗ Bash    npm run build                                 exit 1 · 2.3s
      ⎿ src/app.ts(12,5): error TS2322: Type 'string' is not assignable…
    ✓ Agent   reviewer: check the retry logic         haiku-4.5 · 3 tools · 3.4s
    ✓ Team    compare three laptops · 3 tasks          3 agents · 41 tools · 1m 2s

    ── 9s · 4 tools · 1 file +4 −1 · tests ✗ · 12.3k tokens · $0.03

The spinner always says "Working", the same on every provider; what's known goes after it:
"thinking" once the model reports reasoning (many replies involve none), what it's writing
and how much ("writing deck.html · 13.9k chars", when the provider streams tool input), or
the phase from the model's latest note ("Checking each slide for clipped text"). Its clock
counts from the last thing printed: how long since anything happened.
"""

from __future__ import annotations

import contextlib
import re
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, aclosing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.padding import Padding
from rich.spinner import Spinner
from rich.style import Style
from rich.text import Text

from tinyharness.cli import approval, markdown
from tinyharness.cli.theme import (
    BRAND,
    DENIED,
    DONE,
    ELBOW,
    FAILED,
    MUTED,
    SPINNER,
    ellipsize,
    file_link,
    split_summary,
    tool_line,
    tool_style,
)
from tinyharness.cli.widgets import answer_question
from tinyharness.events import (
    ArtifactPresented,
    AssistantText,
    Compacted,
    Done,
    Event,
    MessageDelivered,
    ModelStuck,
    PermissionDecision,
    PlanSaved,
    Reasoning,
    SkillLoaded,
    SubagentUpdate,
    TodosUpdated,
    TokenUsage,
    ToolInputStreaming,
    ToolResult,
    ToolsDispatched,
    ToolUse,
)
from tinyharness.llm.usage import Usage, UsageMeter
from tinyharness.paths import pretty_path
from tinyharness.permissions import Decision, PermissionRequest
from tinyharness.tools.ask import AskQuestion

WAITING = "Working"
_WRITING = ("writing", "editing", "preparing")  # details that name a tool call being written

_REJECTED = "The user rejected this tool call."

_COMPACTION_MESSAGES = {
    "budget_cap": "trimmed {n} oversized message(s)",
    "microcompact": "cleared {n} old tool result(s)",
    "summary": "summarized older messages to free up context",
}

_EDIT_STATS = re.compile(r", -(\d+)/\+(\d+) lines$")
_WRITE_STATS = re.compile(r", (\d+) lines$")
# A call auto mode's review stopped (permissions/gate.py `_auto_verdict`).
_AUTO_REVIEW = re.compile(
    r"denied by classifier: auto review (held this call back|denied this call|couldn't run) \((.*?)\)\. ",
    re.DOTALL,
)
_SANDBOX_BLOCKED = re.compile(
    r"\[tinyharness:(filesystem_or_process|protected_path)_denied(?: path=([^\]]+))?\]"
)
# A test run's own result line: when it is there, the tests ran and their outcome counts.
_RAN_TESTS = re.compile(r"\b\d+ (?:passed|failed|errors?)\b|^Ran \d+ tests?", re.MULTILINE)
# What can run a command on a test runner's behalf: `uv run pytest`, `FOO=1 npx jest`.
_RUN_PREFIX = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_]*=\S*\s+|(?:env|time|nohup|npx|bunx|"
    r"(?:uv|poetry|pipenv|hatch|pdm|pnpm)\s+(?:run|exec))\s+)+"
)
_EXIT_CODE = re.compile(r"\(exit code (\d+)\)\s*$")
_TIMEOUT = re.compile(r"\(timed out after \d+s; the command was killed\)\s*$")
# The Bash tool's own notes (tools/bash.py _moved_note): the command is now a background job.
_MOVED = re.compile(
    r"(?:^Started background job|moved to the background as job|moved this command to the background as job) "
    r"(j\d+)",
    re.MULTILINE,
)
_BUILD_FAILED = re.compile(
    r"(?im)^hint: Build failures usually indicate|failed to build|subprocess-exited-with-error"
)
_GH_LOGIN_REQUIRED = re.compile(r"(?im)^To get started with GitHub CLI, please run:\s+gh auth login")
_MATCH_HEADER = re.compile(r"^\d+ (total )?match\(es\)|^\d+ files?\b")
# Commands that run a test suite, so the turn's footer can say whether the tests passed.
_TEST_COMMAND = re.compile(
    r"\b(pytest|py\.test|tox|nox|jest|vitest|mocha|rspec|phpunit|ctest)\b"
    r"|\b(npm|pnpm|yarn|bun)\s+(run\s+)?test\b"
    r"|\b(go|cargo|mix|dotnet|swift|deno)\s+test\b"
    r"|\bmake\s+(test|check)\b"
    r"|\bpython[\d.]*\s+-m\s+(pytest|unittest)\b"
    r"|\bpython[\d.]*\s+(?:-\S+\s+)*(?:\S*/)?test[^/\s]*\.py(?:\s|$)"
)
NAME_WIDTH = 6  # tool names are padded to this, so what follows lines up
RECENT_CALLS = 3  # a running subagent's latest tool calls, shown under it
PREVIEW_LINES = 3  # of a command's or search's output, under its row
DETACH_HINT_SECONDS = 3  # a command running this long shows that Ctrl+B moves it to the background
# Tools whose output is worth a glance: what a command printed, what a search found. A
# Read, Edit or Write is summed up by its row (`212 lines`, `+4 −1`).
_PREVIEWED = frozenset({"Bash", "Grep", "Glob"})
# How a decision the user wasn't asked about is credited, under the call.
_ALLOWED_BY = {"classifier": "auto mode", "hook": "hook"}
SCRATCH = "(scratch)"  # how the session's scratch directory is shown: not a real path to type
LIVE_THOUGHT_LINES = 8  # while the model reasons, the latest lines of it (when shown)


def summarize_output(tool: str, output: str) -> str:
    """One line describing a tool result. The model still gets the full output."""
    text = output.strip()
    if not text:
        return "done"
    lines = text.splitlines()
    if tool == "Read":
        return f"Read {len(lines)} lines"
    if tool in ("Glob", "Grep"):  # they start with a summary: "3 match(es):" or "(no matches …)"
        return "no matches" if text.startswith("(") else lines[0].rstrip(":")
    if tool == "Ask":  # the answers are on screen already, one line each
        return "answered" if text.startswith("The user answered") else "answering in chat"
    if tool == "Job":  # where the job got to: its latest line, not its first, nor the "(job …)" note
        if lines[-1].endswith("· stopped it)"):
            return "stopped"  # seen in review: a stopped server's row showed its last request
        # Seen live: a finished 18-epoch run showed "epoch 1/18 loss=1.7000" on its row.
        lines = [line for line in lines if line.strip() and not line.startswith("(")] or lines
        lines = lines[-1:]
    first = lines[0]
    return first if len(first) <= 100 else first[:99] + "…"


def _is_test_command(tool: _RunningTool) -> bool:
    """Whether a step runs a test suite, not merely names one (`uv pip install pytest`)."""
    for segment in re.split(r"[;&|\n()]+", str(tool.args.get("command", ""))):
        words = _RUN_PREFIX.sub("", segment.strip())
        words = re.sub(r"^\S*/(?=\S)", "", words)  # .venv/bin/pytest, ../.venv/bin/python
        if _TEST_COMMAND.match(words):
            return True
    return False


def _tests_passed(text: str) -> bool:
    # Not "0 errors": some runners print a zero count on success.
    return not re.search(r"\b[1-9]\d* (?:failed|errors?)\b|^FAILED\b", text, re.MULTILINE)


def _sandbox_block(tool: _RunningTool, text: str) -> re.Match[str] | None:
    """The sandbox note, unless tests ran: then their result is what the row reports."""
    blocked = _SANDBOX_BLOCKED.search(text) if tool.name == "Bash" else None
    if blocked and _is_test_command(tool) and _RAN_TESTS.search(text):
        return None
    return blocked


def _preview_line(tool: _RunningTool, line: str, failed: bool) -> Text:
    """Color Git additions and removals without trusting command-produced ANSI escapes."""
    if failed or tool.name != "Bash" or "git diff" not in str(tool.args.get("command", "")):
        return Text(line, style="err" if failed else "muted")
    if line.startswith("+") and not line.startswith("+++"):
        return Text(line, style="diff.add")
    if line.startswith("-") and not line.startswith("---"):
        return Text(line, style="diff.del")
    out = Text(line, style="muted")
    if "|" in line:  # --stat: color only the compact +++--- graph, not the path.
        start = line.index("|") + 1
        for match in re.finditer(r"\+|−|-", line[start:]):
            style = "diff.add" if match.group() == "+" else "diff.del"
            out.stylize(style, start + match.start(), start + match.end())
    return out


def format_todos(todos: list[dict[str, str]]) -> Text:
    """The todo list as a checklist: done items struck through, the current one highlighted."""
    out = Text()
    if not todos:
        return Text("list cleared", style="muted")
    for i, todo in enumerate(todos):
        prefix = "    " if i else ""  # align under the ⎿ of the first line
        match todo["status"]:
            case "completed":
                out.append(f"{prefix}✔ ", style="ok").append(todo["content"], style="muted strike")
            case "in_progress":
                out.append(f"{prefix}◼ ", style="brand").append(todo["activeForm"], style="bold")
            case "blocked":
                out.append(f"{prefix}! ", style="warn").append(todo["content"], style="bold")
            case "cancelled":
                out.append(f"{prefix}× ", style="muted").append(todo["content"], style="muted strike")
            case _:
                out.append(f"{prefix}◻ ", style="muted").append(todo["content"])
        if todo.get("result"):
            out.append(f" — {todo['result']}", style="subtle")
        out.append("\n")
    out.rstrip()
    return out


@dataclass
class _RunningTool:
    summary: str
    args: dict[str, Any] = field(default_factory=dict)
    note: str = ""  # who allowed it without asking (e.g. "auto mode · read-only query"), shown under it
    started: float = 0.0  # when it was dispatched (not when it was asked about)
    id: str = ""  # the call's id, to match its result (a parallel batch finishes in any order)
    summed_up: bool = False  # its row says it all (a passing test run): no output preview under it

    @property
    def name(self) -> str:
        return split_summary(self.summary)[0]


@dataclass
class _Turn:
    """What happened in one turn, for the footer."""

    started: float = 0.0
    tools: int = 0  # the main agent's calls
    agents: int = 0  # subagents and teammates that finished
    agent_tools: int = 0  # their calls
    files: dict[str, list[int]] = field(default_factory=dict)  # path -> [added, removed]
    tests_passed: bool | None = None  # the last test run's outcome
    usage_before: Usage = field(default_factory=Usage)
    calls_before: int = 0  # the meter's call count when the turn started


def _phase(note: str) -> str:
    """The last sentence of a note, short enough for the spinner: "Checking each slide for
    clipped text", from "The deck is written. Checking each slide for clipped text."."""
    lines = [line for line in note.splitlines() if line.strip()]
    if not lines:
        return ""
    plain = re.sub(r"[*_`#>]", "", lines[-1]).strip()
    sentence = re.split(r"(?<=[.!?])\s+", plain)[-1].strip().rstrip(".:")
    return ellipsize(sentence, 60)


class Renderer:
    def __init__(self, console: Console) -> None:
        self.console = console
        self.root: str | None = None  # "<working dir>/"; stripped so paths display relative
        # "<session scratch dir>/", shown as SCRATCH: the full path buries the file name, and
        # made scratch work look like it happened somewhere unexpected.
        self.scratch: str | None = None
        self.meter: UsageMeter | None = None  # the session's, for tokens and cost per turn
        self.last_output: tuple[str, str] | None = None  # (summary, full output) of the last tool
        self.show_thinking = False  # print the model's reasoning, or just how long it took
        self.last_thought = ""  # the latest reasoning, for ctrl+t to show after the fact
        self.last_thought_shown = False  # already on screen: ctrl+t won't print it again
        self._sandbox_explained = False  # the first sandbox block says why; later ones don't
        self._thought: list[str] = []  # reasoning so far in this model call
        self._thought_since: float | None = None
        self._thought_printed = 0  # chars of it already in the scrollback (shown, finished lines)
        # Embedded: the REPL keeps its input box up during a turn and draws the live region
        # itself (see `live_ansi`); rich's own Live display would fight it for the screen.
        self.embedded = False
        # Whether Ctrl+B can move a running command to the background (set by the REPL).
        self.can_detach: Callable[[], bool] = lambda: False
        # Whether a key can open an offered artifact (the REPL's ctrl+g); elsewhere it's a link.
        self.can_offer = False
        self.offer: tuple[str, str] | None = None  # (target, title) waiting for that key
        # Taking the terminal for a question (a permission prompt) while the input box is up.
        self.exclusive: Callable[[], AbstractAsyncContextManager[None]] | None = None
        self._live: Live | None = None
        self._spinner = Spinner("dots", style=BRAND)
        self._activity: str | None = None
        self._activity_since = 0.0
        self._last_activity: tuple[str, str] | None = None  # survives a brief stop, so its clock does too
        self._activity_detail = ""  # e.g. what's being written, and how much so far
        self._note = ""  # the model's text since its last tool call
        self._phase = ""  # the last line of its latest note before a tool call, for the spinner
        self._phase_ended = False  # results came back since: a reply with no note has moved on
        self._streaming = ""  # the Markdown block still being written
        self._running: list[_RunningTool] = []
        self._tools_parallel = True
        self._turn = _Turn()
        self._agents: dict[str, SubagentUpdate] = {}  # running subagents, by run id
        self._agent_since: dict[str, float] = {}  # when each running subagent started (monotonic)
        self._finished_agents: list[SubagentUpdate] = []  # shown under their Agent/Team call
        self._last_was_row = False  # consecutive tool rows print as one block

    def use_session(
        self, root: str, meter: UsageMeter, *, show_thinking: bool, scratch: str | None = None
    ) -> None:
        """Point the reusable terminal renderer at a newly selected conversation."""
        self.root = f"{root.rstrip('/')}/"
        self.scratch = f"{scratch.rstrip('/')}/" if scratch else None
        self.meter = meter
        self.show_thinking = show_thinking
        self.last_output = None
        self.last_thought = ""
        self.last_thought_shown = False
        self._thought.clear()
        self._thought_printed = 0
        self._running.clear()
        self._agents.clear()
        self._finished_agents.clear()

    # -- the live region ------------------------------------------------------

    def __rich__(self) -> RenderableType:
        parts: list[RenderableType] = []
        if self._streaming.strip():
            parts.append(markdown.render(self._streaming))
        now = time.monotonic()
        frame = SPINNER[int(now * 10) % len(SPINNER)]
        for tool in self._running:
            elapsed = now - tool.started if tool.started else 0.0
            right = Text(_duration(elapsed), style="subtle") if elapsed >= 1 else Text()
            if tool.name == "Bash" and elapsed >= DETACH_HINT_SECONDS and self.can_detach():
                right.append(" · ctrl+b to background", style="subtle")
            parts.append(self._row(Text(frame, style=BRAND), tool, right))
        agents = list(self._agents.values())
        for i, agent in enumerate(agents):
            since = self._agent_since.get(agent.id)
            parts.append(
                self._agent_line(
                    agent,
                    last=i == len(agents) - 1,
                    glyph=Text(frame, style=BRAND),
                    elapsed=now - since if since is not None else None,
                )
            )
            # What it has been doing: its last few calls (fewer each when several run).
            each = RECENT_CALLS if len(agents) == 1 else 1
            parts.extend(self._recent_calls(agent, each, frame, last=i == len(agents) - 1))
        if self.show_thinking and (writing := "".join(self._thought)[self._thought_printed :].strip()):
            # Only the line still being written is here (`_flush_thought`). Its end, if it's
            # longer than the live region can hold: the region is drawn from the top down.
            room = LIVE_THOUGHT_LINES * max(self.console.width - 4, 20)
            shown = writing if len(writing) <= room else "…" + writing[-room:]
            parts.append(Padding(Text(shown, style="thinking"), (0, 0, 0, 2)))
        if self.offer is not None:
            parts.append(
                Text("↗ ", style=BRAND)
                .append(self.offer[1], style="bold")
                .append(" is ready to view · ", style="muted")
                .append("ctrl+g", style=f"bold {BRAND}")
                .append(" to open it", style="muted")
            )
        if self._activity:
            elapsed = int(now - self._activity_since)
            shown = self._activity_detail or (self._phase if self._activity == WAITING else "")
            detail = f" · {shown}" if shown else ""
            self._spinner.update(
                text=Text.assemble(
                    (self._activity, BRAND),
                    (detail, "muted"),
                    ("…", BRAND),
                    (f" {_duration(elapsed)} · ctrl+c to interrupt", "subtle"),
                )
            )
            parts.append(self._spinner)
        return Group(*parts)

    def live_ansi(self, width: int) -> str:
        """The live region as terminal text, for the REPL to draw above its input box."""
        busy = self._streaming.strip() or self._running or self._agents or self._activity
        if not busy and self._thought_since is None:
            return ""
        with self.console.capture() as captured:
            self.console.print(self, width=width, highlight=False)
        return without_links(captured.get().rstrip("\n"))

    def _start_live(self) -> None:
        if self.embedded:
            return
        if self._live is None:
            self._live = Live(self, console=self.console, refresh_per_second=12, transient=True)
            self._live.start()

    def _stop_live(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None

    def wait(self, label: str, detail: str = "") -> None:
        """Show `label` and `detail` on the spinner. Its clock restarts when what it's doing
        changes (a growing count doesn't count), not when the same activity comes back
        after a pause (text streamed between pieces of a tool call used to restart it:
        0s, 1s, 0s, 1s)."""
        doing = (label, detail.split(" · ")[0])
        if doing != self._last_activity:
            self._activity_since = time.monotonic()
        self._activity, self._last_activity = label, doing
        self._activity_detail = detail

    def stop_waiting(self) -> None:
        self._activity = None

    # -- permanent output -----------------------------------------------------

    def _print(self, renderable: RenderableType) -> None:
        self.console.print(renderable, highlight=False)
        self._activity_since = time.monotonic()  # the clock says how long since anything happened

    def _block(self, renderable: RenderableType) -> None:
        """Print a block with a blank line before it, so turns read as distinct steps."""
        self.console.print()
        self._print(renderable)
        self._last_was_row = False

    def _rows(self, renderable: RenderableType) -> None:
        """Tool rows: a blank line before a run of them, none between them."""
        if not self._last_was_row:
            self.console.print()
        self._print(renderable)
        self._last_was_row = True

    def _flush_text(self, everything: bool) -> None:
        done, rest = (self._streaming, "") if everything else markdown.split_finished(self._streaming)
        if done.strip():
            self._block(markdown.render(done))
        self._streaming = rest

    def _relative(self, text: str) -> str:
        if self.scratch:
            text = text.replace(self.scratch, f"{SCRATCH}/").replace(self.scratch.rstrip("/"), SCRATCH)
        if not self.root:
            return text
        return text.replace(self.root, "").replace(self.root.rstrip("/"), ".")

    # -- rows -----------------------------------------------------------------

    def _recent_calls(self, agent: SubagentUpdate, count: int, frame: str, *, last: bool) -> list[Text]:
        """A running subagent's latest tool calls, under its line:

        └ ⠋ general-purpose  Verify deck rendering        opus-4.8 · 21 tools · 6m 28s
            … 18 earlier
            ✓ Edit    .deck-verify/measure.mjs                            +3 −1
            ✗ Bash    node .deck-verify/measure.mjs                exit code 1 · 4s
            ⠋ Bash    node .deck-verify/measure.mjs                             12s
        """
        prefix = "      " if last else "  │   "
        shown = agent.recent[-count:] if count else ()
        rows: list[Text] = []
        if (earlier := agent.tools_used - len(shown)) > 0 and shown:
            rows.append(Text(f"{prefix}… {earlier} earlier", style="subtle"))
        for call in shown:
            if not call.done:
                glyph = Text(frame, style=BRAND)
            else:
                glyph = Text(DONE, style="ok") if call.ok else Text(FAILED, style="err")
            right = Text()
            if call.done and call.result:
                result = " ".join(call.result.split())
                right.append(ellipsize(result, 40), style="muted" if call.ok else "err")
            if call.elapsed >= 1:
                right.append(" · " if right.cell_len else "", style="subtle").append(
                    _duration(call.elapsed), style="subtle"
                )
            rows.append(self._row(glyph, _RunningTool(call.summary), right, indent=prefix))
        return rows

    def _row(self, glyph: Text, tool: _RunningTool, right: Text, indent: str = "") -> Text:
        """`✓ Edit    src/app.py ·········· +4 −1`, fitted to the terminal's width: dot
        leaders take the eye from what the call was on to its result, like a notebook index."""
        name = label = tool.name
        detail = self._detail(tool)
        width = self.console.width
        right = right[: max(width // 2, 10)]
        fixed = len(indent) + 2 + max(len(label), NAME_WIDTH) + 2
        room = width - fixed - (right.cell_len + 2 if right.cell_len else 0) - 1
        line = Text(indent).append_text(glyph).append(" ")
        line.append(label.ljust(NAME_WIDTH), style=tool_style(name))
        path = tool.args.get("path") if name in ("Read", "Edit", "Write", "Open") else None
        style = Style(color=MUTED) + (file_link(self._absolute(str(path))) if path else Style())
        line.append("  ").append(ellipsize(detail, max(room, 8)), style=style)
        if right.cell_len:
            gap = max(width - line.cell_len - right.cell_len - 1, 2)
            if gap >= 5:
                line.append(" ").append("·" * (gap - 2), style="subtle").append(" ")
            else:
                line.append(" " * gap)
            line.append_text(right)
        return line

    def _detail(self, tool: _RunningTool) -> str:
        """What the call was on: the summary's argument part, minus stats shown on the right."""
        detail = self._relative(split_summary(tool.summary)[1])
        if tool.name == "Edit":
            return _EDIT_STATS.sub("", detail)
        if tool.name == "Write":
            return _WRITE_STATS.sub("", detail)
        if tool.name == "Bash" and "\n" in (command := str(tool.args.get("command", "")).strip()):
            # a heredoc or script: its first line, not the body spilling over several rows
            first, *rest = command.splitlines()
            prefix = "unsandboxed: " if detail.startswith("unsandboxed: ") else ""
            return f"{prefix}{self._relative(first)} (+{len(rest)} lines)"
        if "\n" in detail.strip():  # a subagent's call comes as its summary alone: same idea
            first, *rest = [line for line in detail.strip().splitlines() if line.strip()]
            return f"{first.strip()} (+{len(rest)} lines)"
        return detail

    def _absolute(self, path: str) -> str:
        if self.scratch and path.startswith(f"{SCRATCH}/"):
            return f"{self.scratch}{path.removeprefix(f'{SCRATCH}/')}"
        return path if path.startswith(("/", "~")) or not self.root else f"{self.root}{path}"

    def _agent_line(
        self, update: SubagentUpdate, *, last: bool, glyph: Text, elapsed: float | None = None
    ) -> Text:
        """A subagent under its call: `└ ✓ reviewer  check the retry logic   haiku · 3 tools · 3s`.
        `elapsed` is live for a running one; updates only come when it does something."""
        right = Text()
        if update.model:
            right.append(_short_model(update.model), style="subtle").append(" · ", style="subtle")
        width = self.console.width
        if update.status in ("started", "working"):
            doing = _one_line(self._doing(update)) if update.status == "working" else "starting"
            right.append(ellipsize(doing, max(width // 4, 12)), style="muted").append(" · ", style="subtle")
        tools = update.tools_used
        took = update.elapsed if elapsed is None else elapsed
        right.append(f"{tools} tool{'s' if tools != 1 else ''} · {_duration(took)}", style="subtle")
        line = Text(f"  {'└' if last else '├'} ", style="subtle").append_text(glyph).append(" ")
        line.append(update.agent, style=tool_style("Agent")).append("  ")
        right = right[-max(width - line.cell_len - 12, 10) :]  # keep the end: tools and time
        room = width - line.cell_len - right.cell_len - 3
        line.append(ellipsize(" ".join(update.label.split()), max(room, 8)), style="muted")
        return line.append(" " * max(width - line.cell_len - right.cell_len - 1, 2)).append_text(right)

    def _running_for(self, result: ToolResult) -> _RunningTool | None:
        """The row a result belongs to: by call id (a parallel batch finishes in any
        order, and three WebSearches share a name), else the first by that name."""
        if result.id:
            return next((t for t in self._running if t.id == result.id), None)
        return next((t for t in self._running if t.name == result.name), None)

    def _finish_tool(self, result: ToolResult) -> None:
        tool = self._running_for(result)
        if tool is None:  # rejected before it was announced (unknown tool, bad arguments)
            tool = _RunningTool(result.name)
        else:
            self._running.remove(tool)
        if not self._tools_parallel and (
            waiting := next((item for item in self._running if not item.started), None)
        ):
            waiting.started = time.monotonic()
        glyph, right, under = self._outcome(tool, self._relative(result.output), result.is_error, result)
        children = self._children(tool) if tool.name in ("Agent", "Team") else []
        if children:  # finished agents fold into their call's row: what they used, not a line each
            right = _agents_summary(children, single=tool.name == "Agent")
            if any(child.status != "done" for child in children):
                glyph = Text(FAILED, style="err")
        elapsed = time.monotonic() - tool.started if tool.started else 0.0
        if elapsed >= 1:
            right.append(" · " if right.cell_len else "", style="subtle").append(
                _duration(elapsed), style="subtle"
            )
        lines: list[RenderableType] = [self._row(glyph, tool, right)]
        preview = (
            []
            if tool.summed_up
            else self._preview(tool, self._relative(result.output), result.is_error, result)
        )
        if preview:
            under = None  # the preview already shows the line that would go here
        body = preview or ([under] if under else [])
        if tool.note:
            # One line: seen in review, auto mode's reasoning wrapped to two under every call.
            credit = Text(ellipsize(tool.note, max(self.console.width - 6, 20)), style="subtle")
            credit.stylize("italic")
            body.append(credit)
        for i, line in enumerate(body):
            lines.append(Text("  ").append(f"{ELBOW} " if i == 0 else "  ", style="subtle").append_text(line))
        failed = [child for child in children if child.status != "done"]  # only these get a line
        for i, child in enumerate(failed):
            lines.append(self._agent_line(child, last=i == len(failed) - 1, glyph=Text(FAILED, style="err")))
        self._rows(Group(*lines))

    def _preview(
        self, tool: _RunningTool, output: str, is_error: bool, result: ToolResult | None = None
    ) -> list[Text]:
        """The first few lines of a command's or search's output (the last few, when a
        command failed: that's where the error is), then how many more there are."""
        if tool.name not in _PREVIEWED or output == _REJECTED or output.startswith("denied by"):
            return []
        lines = [line.rstrip() for line in output.strip().splitlines()]
        if tool.name == "Bash":  # the harness's own notes; the row says exit code / timeout
            lines = [
                line
                for line in lines
                if not (line.startswith("(") and line.endswith(")")) and not line.startswith("[tinyharness:")
            ]
        elif lines and _MATCH_HEADER.match(lines[0]):  # "3 match(es):" is on the row already
            lines = lines[1:]
        while lines and not lines[-1].strip():
            lines.pop()
        if not lines or lines == ["(no output)"]:
            return []
        if _sandbox_block(tool, output):
            return []  # the row names what was blocked; the traceback is for the model
        command = result.command_status if result else None
        ended_nonzero = command == "failed" if command is not None else bool(_EXIT_CODE.search(output))
        failed = is_error or (
            command in ("timeout", "stopped_early", "unknown")
            if command is not None
            else bool(_TIMEOUT.search(output))
        )
        failed = failed or bool(
            ended_nonzero
            and ((_is_test_command(tool) and not _tests_passed(output)) or _BUILD_FAILED.search(output))
        )
        shown = lines[-PREVIEW_LINES:] if failed or ended_nonzero else lines[:PREVIEW_LINES]
        room = max(self.console.width - 6, 20)
        out = [_preview_line(tool, _cut(line.expandtabs(4), room), failed) for line in shown]
        if (more := len(lines) - len(shown)) > 0:
            where = "above" if failed else "more"
            out.insert(
                0 if failed else len(out),
                Text(f"… {more} {where} line{'s' if more != 1 else ''}", style="subtle"),
            )
        return out

    def _children(self, tool: _RunningTool) -> list[SubagentUpdate]:
        """The finished subagents that belong to this Agent/Team call."""
        if tool.name == "Team":
            children, self._finished_agents = self._finished_agents, []
            return children
        label = " ".join(str(tool.args.get("description") or tool.args.get("prompt") or "").split())[:80]
        # The agent it ran: as asked for, or (left out) the default one its summary names.
        agent = tool.args.get("subagent_type") or split_summary(tool.summary)[1].partition(":")[0].strip()
        mine = [a for a in self._finished_agents if a.agent == agent and a.label == label]
        self._finished_agents = [a for a in self._finished_agents if a not in mine]
        return mine

    def _outcome(
        self, tool: _RunningTool, output: str, is_error: bool, result: ToolResult | None = None
    ) -> tuple[Text, Text, Text | None]:
        """(status glyph, what came of it, an optional line underneath)."""
        name, text = tool.name, output.strip()
        if output == _REJECTED:
            return Text(DENIED, style="warn"), Text("rejected", style="warn"), None
        if is_error and (review := _AUTO_REVIEW.match(text)):
            # Seen live: "denied by classifier: Pattern…" for a call that was only held
            # back, with the reason cut off. Say which it was, and show the reason in full.
            kind, concern = review.groups()
            what = {
                "held this call back": "held back",
                "denied this call": "denied",
                "couldn't run": "couldn't run",
            }
            return (
                Text(DENIED, style="warn"),
                Text(f"auto review {what[kind]}", style="warn"),
                Text(ellipsize(concern, 200), style="subtle"),
            )
        if is_error and text.startswith("denied by"):
            return Text(DENIED, style="warn"), Text(ellipsize(text, 60), style="warn"), None
        if is_error and name == "Read" and "file not found" in text.splitlines()[0]:
            # Looking for a file that isn't there is routine (the model checks for a README,
            # an AGENTS.md): the model gets the error; the user just sees it wasn't there.
            return Text(FAILED, style="subtle"), Text("not found", style="muted"), None
        if is_error:
            first = text.splitlines()[0] if text else "error"
            return (
                Text(FAILED, style="err"),
                Text("failed", style="err"),
                Text(ellipsize(first, 200), style="err"),
            )
        ok = Text(DONE, style="ok")
        detail = split_summary(tool.summary)[1]
        if name == "Edit" and (m := _EDIT_STATS.search(detail)):
            removed, added = int(m.group(1)), int(m.group(2))
            self._count_edit(tool, added, removed)
            return ok, _diff_stat(added, removed), None
        if name == "Write" and (m := _WRITE_STATS.search(detail)):
            self._count_edit(tool, int(m.group(1)), 0)
            return ok, _diff_stat(int(m.group(1)), 0), None
        if name == "Bash":
            return self._bash_outcome(tool, text, result)
        if name == "Read":
            return ok, Text(f"{len(text.splitlines())} lines", style="muted"), None
        if name in ("Agent", "Team"):
            return ok, Text(), None
        return ok, Text(ellipsize(_brief(name, text), 50), style="muted"), None

    def _bash_outcome(
        self, tool: _RunningTool, text: str, result: ToolResult | None = None
    ) -> tuple[Text, Text, Text | None]:
        lines = [line for line in text.splitlines() if line.strip() and not line.startswith("(")]
        last = lines[-1].strip() if lines else ""
        is_test = _is_test_command(tool)
        command = result.command_status if result else None
        moved = _MOVED.search(text)
        if command == "background" or (command is None and moved):
            # Seen in review: a command that hit its timeout and kept running as a job showed
            # "✓ Bash … 5s", as if it had finished.
            return (
                Text("·", style="subtle"),
                Text(
                    f"running in the background as {moved.group(1)}"
                    if moved
                    else "running in the background",
                    style="muted",
                ),
                None,
            )
        if command == "timeout" or (command is None and _TIMEOUT.search(text)):
            if is_test:
                self._turn.tests_passed = False
            return Text(FAILED, style="err"), Text("timed out", style="warn"), None
        if command == "unknown":
            if is_test:
                self._turn.tests_passed = False
            return Text(FAILED, style="err"), Text("exit code unknown", style="warn"), None
        if command == "stopped_early":
            if is_test:
                self._turn.tests_passed = False
            return Text(FAILED, style="err"), Text("stopped early", style="warn"), None
        m = _EXIT_CODE.search(text) if command is None else None
        if command == "failed" or m:
            code = result.exit_code if command is not None and result else int(m.group(1)) if m else None
            if blocked := _sandbox_block(tool, text):
                # The sandbox did its job; nothing crashed. The model has the full output.
                protected = blocked.group(1) == "protected_path"
                path = blocked.group(2)
                where = f" a write to {pretty_path(path)}" if path else " a write"
                under = None
                if protected:  # said every time: only the user can do this step
                    under = Text(
                        "git hooks, editor tasks and agent settings run code outside the sandbox: "
                        "changing them needs your approval",
                        style="subtle",
                    )
                elif not self._sandbox_explained:
                    self._sandbox_explained = True
                    under = Text(
                        "writes stay in the project and a private cache: other folders can hold "
                        "code that runs later, unsandboxed · /sandbox",
                        style="subtle",
                    )
                return Text(DENIED, style="warn"), Text(f"sandbox blocked{where}", style="warn"), under
            if is_test:
                # The tests' own result line, when there is one: a later step (`ls | grep x`)
                # can fail after they passed.
                self._turn.tests_passed = _tests_passed(text) if _RAN_TESTS.search(text) else False
                if not self._turn.tests_passed:
                    under = Text(ellipsize(last, 200), style="err") if last else None
                    return Text(FAILED, style="err"), Text(_test_failure_summary(text), style="err"), under
            if _GH_LOGIN_REQUIRED.search(text):
                return Text(FAILED, style="warn"), Text("GitHub login required", style="warn"), None
            if _BUILD_FAILED.search(text):
                return Text(FAILED, style="err"), Text("build failed", style="err"), None
            # The Bash tool completed normally and gave the model the exact subprocess
            # result. A nonzero child status is useful evidence, not a harness crash.
            under = Text(ellipsize(last, 200), style="muted") if last else None
            return Text("·", style="subtle"), Text(f"exit {code}", style="muted"), under
        if is_test and _RAN_TESTS.search(text) and not _tests_passed(text):
            # Seen live: Sonnet ran `pytest -q 2>&1 | tail -5`, which exits 0 after a failure,
            # and the row said "3 passed" in green over "1 failed, 3 passed".
            self._turn.tests_passed = False
            return Text(FAILED, style="err"), Text(_test_failure_summary(text), style="err"), None
        if is_test:
            self._turn.tests_passed = True
            if summary := _test_summary(text):  # the result on the row: `212 passed in 4.1s`
                tool.summed_up = True
                return Text(DONE, style="ok"), Text(summary, style="ok"), None
        if last:  # the output shows under the row
            return Text(DONE, style="ok"), Text(), None
        return Text(DONE, style="ok"), Text("no output", style="muted"), None

    def _count_agent_edit(self, summary: str) -> None:
        """Count a subagent's `Edit(path, -1/+3 lines)` or `Write(path, 11 lines)`."""
        name, detail = split_summary(summary)
        if name == "Edit" and (m := _EDIT_STATS.search(detail)):
            added, removed = int(m.group(2)), int(m.group(1))
        elif name == "Write" and (m := _WRITE_STATS.search(detail)):
            added, removed = int(m.group(1)), 0
        else:
            return
        counts = self._turn.files.setdefault(detail[: m.start()], [0, 0])
        counts[0] += added
        counts[1] += removed

    def _count_edit(self, tool: _RunningTool, added: int, removed: int) -> None:
        path = str(tool.args.get("path") or self._detail(tool))
        counts = self._turn.files.setdefault(path, [0, 0])
        counts[0] += added
        counts[1] += removed

    # -- events ---------------------------------------------------------------

    async def render(self, events: AsyncGenerator[Event, None]) -> None:
        self._turn = _Turn(
            started=time.monotonic(),
            usage_before=self._usage(),
            calls_before=self.meter.calls if self.meter is not None else 0,
        )
        self._note = self._phase = ""
        self._phase_ended = False
        self.offer = None
        self.wait(WAITING)
        self._start_live()
        try:
            async with aclosing(events) as stream:
                async for event in stream:
                    self.handle(event)
        finally:
            self._flush_text(everything=True)
            # Calls still running when the turn was stopped (Esc to send a message now, Ctrl+C):
            # seen live, a killed `sleep 60` row vanished, leaving no sign it had been running.
            for tool in self._running:
                self._rows(self._row(Text("■", style="warn"), tool, Text("stopped", style="subtle")))
            self._running.clear()
            self._agents.clear()
            self._agent_since.clear()
            self.stop_waiting()
            self._stop_live()

    def handle(self, event: Event) -> None:
        match event:
            case Reasoning(text=text):
                if self._thought_since is None:
                    self._thought_since = time.monotonic()
                self._thought.append(text)
                if self.show_thinking:
                    self._flush_thought()
                if self._activity == WAITING and not self._activity_detail:
                    self.wait(WAITING, "thinking")
            case ModelStuck(reason=reason, kind=kind):
                self._finish_thought()
                self._streaming = ""  # the stuck reply's unprinted text: discarded, as it was
                said = (
                    f"↻ The reply was cut off ({reason.rstrip('.')}). Asked again."
                    if kind == "dropped"
                    else f"↻ The model got stuck: {reason}. Stopped it and asked it to carry on."
                )
                self._block(Text(said, style="warn"))
                self.wait(WAITING)
            case MessageDelivered(text=text):
                self._flush_text(everything=True)
                shown = ellipsize(" ".join(text.split()), max(self.console.width - 30, 20))
                self._print(Text(f"  ↳ delivered to the agent: {shown}", style="subtle"))
                self._last_was_row = False
            case AssistantText(text=text):
                self._finish_thought()
                if text.strip():  # blank lines between tool-call pieces aren't an answer
                    self.stop_waiting()
                self._streaming += text
                self._note += text
                self._flush_text(everything=False)
            case ToolInputStreaming(name=name, chars=chars, target=target):
                # Reasoning is over: the model is writing a tool call (a whole file, maybe),
                # which shows nothing until it's complete. Say so, not "Thinking".
                self._finish_thought()
                self._flush_text(everything=True)
                label = self._writing_label(name, target)
                writing = label[:1].lower() + label[1:]
                self.wait(WAITING, f"{writing} · {tokens(chars)} chars" if chars >= 1000 else writing)
            case ToolUse(summary=summary, args=args):
                self._finish_thought()
                if self._activity_detail.startswith(_WRITING):
                    self.wait(WAITING)  # the call is complete: its row takes over
                # What it said before this call is what it's doing. The note covers that reply's
                # calls and the wait for their results; a later reply that calls tools without
                # a note has moved on to something it didn't announce, so the old note goes.
                if note := _phase(self._note):
                    self._phase = note
                elif self._phase_ended:
                    self._phase = ""
                self._phase_ended = False
                self._note = ""
                self._flush_text(everything=True)
                self._running.append(_RunningTool(summary, args, id=event.id))
                self._turn.tools += 1
            case PermissionDecision(allowed=True, source=source, reason=reason) if (
                source in _ALLOWED_BY and self._running
            ):
                label = _ALLOWED_BY[source]
                self._running[-1].note = f"{label} · {reason}" if reason else label
            case PermissionDecision():
                pass  # denials are shown with their result
            case ToolsDispatched(names=names, parallel=parallel):
                now = time.monotonic()
                waiting = [tool for tool in self._running if tool.name in names and not tool.started]
                for tool in waiting if parallel else waiting[:1]:
                    tool.started = now
                self._tools_parallel = parallel
                self.wait(f"Running {len(names)} tools" if parallel else f"Running {names[0]}")
            case ToolResult(name=("TodoWrite" | "Plan") as name, is_error=False):
                self._phase_ended = True
                self._running = [t for t in self._running if t.name != name]
            case ToolResult() as result:
                self._phase_ended = True
                running = self._running_for(result)
                self.last_output = (running.summary if running else result.name, result.output)
                self._finish_tool(result)
                if not self._running:
                    self.wait(WAITING)
            case SkillLoaded(name=name, tokens=n, how=how):
                self._flush_text(everything=True)
                why = {"command": "", "named": " · named in your message", "read": " · the model read it"}[
                    how
                ]
                self._print(Text(f"  ⎿ skill {name} loaded · {tokens(n)} tokens{why}", style="subtle"))
                self._last_was_row = False
            case TodosUpdated(todos=todos):
                self._block(
                    Group(
                        tool_line("Todos", "ok"),
                        Text("  ").append(f"{ELBOW} ", style="subtle").append(format_todos(todos)),
                    )
                )
                self.wait(WAITING)
            case PlanSaved(title=title, path=path, text=text, in_reply=in_reply):
                # The plan in full, where the user already is: plan mode's output to review.
                # One written in the reply between <plan> tags is on screen already.
                where = (
                    Text("  ")
                    .append(f"{ELBOW} ", style="subtle")
                    .append(pretty_path(path), style=Style(color=MUTED) + file_link(path))
                    .append(" · edit it to change the plan", style="subtle")
                )
                head = Group(tool_line(f"Plan  {title}", "ok"), where)
                self._block(head if in_reply else Group(head, Padding(markdown.render(text), (1, 0, 0, 4))))
                self.wait(WAITING)
            case ArtifactPresented(target=target, title=title, offer=True) if self.can_offer:
                # Keep earlier distinct offers visible when a turn presents another one.
                self._leave_offer()
                self.offer = (target, title or target)  # shown above the spinner until taken
            case ArtifactPresented(target=target, media_type=media_type, title=title):
                label = title or target
                style = (
                    Style(link=target) if target.startswith(("http://", "https://")) else file_link(target)
                )
                suffix = f" · {media_type}" if media_type else ""
                self._block(
                    Text("  ↗ ", style="ok")
                    .append("Artifact  ", style="bold")
                    .append(label, style=style)
                    .append(" · click to open", style="subtle")
                    .append(suffix, style="subtle")
                )
                self.wait(WAITING)
            case SubagentUpdate(id=run_id, status="started" | "working"):
                self._agents[run_id] = event
                self._agent_since.setdefault(run_id, time.monotonic() - event.elapsed)
            case SubagentUpdate(id=run_id):
                self._agents.pop(run_id, None)
                self._agent_since.pop(run_id, None)
                self._finished_agents.append(event)
                self._turn.agents += 1
                self._turn.agent_tools += event.tools_used
                # Seen live: two subagents changed files and the footer said "1 file +3 −1".
                for summary in event.edits:
                    self._count_agent_edit(summary)
            case TokenUsage():
                pass  # counted by the session's meter, which includes subagents
            case Compacted(kind=kind, count=n):
                self._block(Text(f"↻ {_COMPACTION_MESSAGES[kind].format(n=n)}", style="subtle"))
            case Done(reason=reason):
                self._finish_thought()
                self._flush_text(everything=True)
                for tool in self._running:
                    self._rows(self._row(Text("·", style="subtle"), tool, Text("skipped", style="subtle")))
                self._running.clear()
                for i, left in enumerate(self._finished_agents):  # ones no call claimed
                    ok = left.status == "done"
                    mark = Text(DONE if ok else FAILED, style="ok" if ok else "err")
                    self._print(self._agent_line(left, last=i == len(self._finished_agents) - 1, glyph=mark))
                self._finished_agents.clear()
                self.stop_waiting()
                self._leave_offer()
                self._done(reason)

    def take_offer(self) -> str | None:
        """The offered artifact for the key that opens it; success is reported by the caller."""
        if self.offer is None:
            return None
        target, _ = self.offer
        self.offer = None
        return target

    def opened_offer(self, target: str) -> None:
        """Report a successful launch after the system opener accepts it."""
        self._block(
            Text("  ↗ ", style="ok")
            .append("opened ", style="subtle")
            .append(Path(target).name or target, style="bold")
        )

    def _leave_offer(self) -> None:
        """The turn ended with the offer untaken: leave it in the scrollback as a link."""
        if self.offer is None:
            return
        target, title = self.offer
        self.offer = None
        self.handle(ArtifactPresented(target, title=title))

    def _finish_thought(self) -> None:
        """The model moved on from reasoning: show it, or just how long it took."""
        if self._thought_since is None:
            return
        elapsed = time.monotonic() - self._thought_since
        whole = "".join(self._thought)
        thought, rest = whole.strip(), whole[self._thought_printed :].strip()
        started = self._thought_printed > 0
        self._thought, self._thought_since, self._thought_printed = [], None, 0
        if thought:
            self.last_thought, self.last_thought_shown = thought, self.show_thinking
        if self.show_thinking and thought:
            if rest:
                self._print_thought(rest, first=not started)
        elif elapsed >= 1:  # seen in review: "∴ Thought for 0s" rows said nothing (ctrl+t still shows it)
            line = Text(f"∴ Thought for {_duration(elapsed)}", style="subtle")
            if thought:
                line.append(" · ctrl+t to show", style="subtle")
            self._block(line)

    def _flush_thought(self) -> None:
        """Print the reasoning's finished lines as they come, leaving only the line still being
        written to the live region. Seen live: the live region showed the last 8 lines, so a
        long thought lost its top while it streamed."""
        whole = "".join(self._thought)
        cut = whole.rfind("\n") + 1
        if cut <= self._thought_printed:
            return
        done = whole[self._thought_printed : cut].strip("\n")
        if done.strip():
            self._print_thought(done, first=self._thought_printed == 0)
        self._thought_printed = cut

    def _print_thought(self, text: str, *, first: bool) -> None:
        body = Padding(Text(text, style="thinking"), (0, 0, 0, 2))
        if first:
            self._block(Group(Text("∴ Thinking", style="subtle"), body))
        else:
            self._print(body)

    def _doing(self, update: SubagentUpdate) -> str:
        match update.phase:
            case "thinking":
                return "Thinking"
            case "waiting":
                return WAITING
            case "writing":
                return self._writing_label(update.tool, update.detail)
            case _:
                name, args = split_summary(update.detail)
                shown = f"{name}({_one_line(args)})" if args else update.detail
                return self._relative(shown)

    def _writing_label(self, name: str, target: str) -> str:
        """`Writing adobe-deck.html`, `Editing src/app.py`, `Writing a command`, `Preparing WebFetch`."""
        shown = ellipsize(self._relative(target), 60) if target else ""
        match name:
            case "Write":
                return f"Writing {shown}" if shown else "Writing a file"
            case "Edit":
                return f"Editing {shown}" if shown else "Editing a file"
            case "Bash":
                return "Writing a command"
            case _:
                return f"Preparing {name}"

    def _usage(self) -> Usage:
        if self.meter is None:
            return Usage()
        total = self.meter.total
        return Usage(total.input, total.cached, total.output, total.cost, total.reported)

    def _done(self, reason: str) -> None:
        if reason == "max_steps":
            self._block(
                Text("■ Stopped: reached the step limit. Say “continue” to keep going.", style="warn")
            )
        elif reason == "interrupted":
            self._block(Text("■ Stopped. What should it do instead?", style="warn"))
        elif reason == "plan_mode":
            self._block(
                Text("⏸ Plan mode kept it from making changes. ", style="warn").append(
                    "Press shift+tab to switch modes, then tell it to build.", style="muted"
                )
            )
        elif reason == "plan_ready":
            # The REPL asks whether to build it right after (Repl.hand_off_plan).
            self._block(Text("⏸ Plan ready for review.", style="ok"))
        if reason in ("stop", "plan_mode", "plan_ready", "awaiting_answer") and self._turn.tools:
            self._block(self.footer())

    def footer(self) -> Text:
        """`── 9s · 4 tools · 2 files +14 −3 · tests ✓ · 83k context · 2.1k out · $0.03`, or
        `128 tools (111 by 4 agents)` when agents did some of the work."""
        turn = self._turn
        line = Text("── ", style="subtle").append(_duration(time.monotonic() - turn.started), style="muted")
        dot = (" · ", "subtle")
        total = turn.tools + turn.agent_tools
        line.append(*dot).append(f"{total} tool{'s' if total != 1 else ''}", style="muted")
        if turn.agent_tools:
            n = turn.agents
            line.append(f" ({turn.agent_tools} by {n} agent{'s' if n != 1 else ''})", style="subtle")
        if turn.files:
            added = sum(a for a, _ in turn.files.values())
            removed = sum(r for _, r in turn.files.values())
            n = len(turn.files)
            line.append(*dot).append(f"{n} file{'s' if n != 1 else ''} ", style="muted")
            line.append_text(_diff_stat(added, removed))
        if turn.tests_passed is not None:
            line.append(*dot).append("tests ", style="muted")
            line.append(DONE if turn.tests_passed else FAILED, style="ok" if turn.tests_passed else "err")
        used = self._usage()
        spent = Usage(
            used.input - turn.usage_before.input,
            used.cached - turn.usage_before.cached,
            used.output - turn.usage_before.output,
        )
        # Not the sum of every call's input: each call re-sends the conversation, so that
        # grows with every step (see UsageMeter). The largest call, and what was produced.
        if self.meter is not None and (context := self.meter.largest_context(turn.calls_before)):
            line.append(*dot).append(f"{tokens(context)} context", style="subtle")
        if spent.output:
            line.append(*dot).append(f"{tokens(spent.output)} out", style="subtle")
        if used.cost is not None:
            cost = used.cost - (turn.usage_before.cost or 0)
            line.append(*dot).append(dollars(cost), style="muted")
        return line

    # -- permission prompt ----------------------------------------------------

    async def ask_permission(self, request: PermissionRequest) -> Decision:
        async with self.exclusive() if self.exclusive else contextlib.nullcontext():
            return await self._ask_permission(request)

    async def ask_questions(self, questions: list[AskQuestion]) -> list[str] | None:
        """The agent's questions (the Ask tool), one at a time; each answer stays on screen
        as one line. None if the user pressed Esc to answer in chat instead."""
        async with self.exclusive() if self.exclusive else contextlib.nullcontext():
            self._flush_text(everything=True)
            self._stop_live()
            self.console.print()
            answers: list[str] = []
            try:
                for number, question in enumerate(questions, start=1):
                    answer = await answer_question(question, number, len(questions))
                    if answer is None:
                        self._print(Text("  ⎿ answering in chat", style="subtle"))
                        return None
                    answers.append(answer)
                    self._print(
                        Text.assemble(("  ✓ ", "ok"), (question.header, "bold"), (" · ", "subtle"), answer)
                    )
                return answers
            finally:
                self._last_was_row = False
                self._start_live()

    async def _ask_permission(self, request: PermissionRequest) -> Decision:
        self._flush_text(everything=True)
        self._stop_live()
        self.console.print()
        decision = await approval.ask(self.console, request, self._relative(request.summary))
        if decision.remember and request.remember_label.startswith("allow all edits"):
            self._print(
                Text("  ⏵⏵ accepting edits for the rest of the session (shift+tab to change)", "brand")
            )
        elif decision.remember and request.remember_label:  # the one answer worth keeping on screen
            label = request.remember_label
            self._print(Text(f"  ✓ {label[0].upper()}{label[1:]}", style="muted"))
        self._last_was_row = False
        self._start_live()
        return decision


_PASSED = re.compile(r"\b\d+ passed\b[^=\n]*")
_UNITTEST_RAN = re.compile(r"^Ran (\d+) tests? in [\d.]+s\s*\n\s*\nOK\b", re.MULTILINE)
_FAILED_COUNT = re.compile(r"\b[1-9]\d* (?:failed|errors?)\b[^=\n]*")
_UNITTEST_FAILED = re.compile(r"^FAILED \(([^)]+)\)", re.MULTILINE)


def _test_summary(output: str) -> str:
    """A passing test run's result in a few words: pytest's and most runners' "N passed",
    or unittest's "Ran N tests ... OK"."""
    if m := _UNITTEST_RAN.search(output):
        return f"{m.group(1)} passed"
    found = _PASSED.findall(output)
    return found[-1].strip(" ,") if found else ""


def _test_failure_summary(output: str) -> str:
    """A semantic row label for a failed suite; the full error remains in its preview."""
    if found := _FAILED_COUNT.findall(output):
        return found[-1].strip(" ,")  # `1 failed, 3 passed in 0.02s`
    if match := _UNITTEST_FAILED.search(output):
        counts = [part.strip().replace("=", " ") for part in match.group(1).split(",")]
        return ", ".join(counts)
    return "tests failed"


def _one_line(text: str) -> str:
    """A status that must fit one row: a multi-line command or heredoc shows its first line
    and an ellipsis, not its body breaking the layout."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) <= 1:
        return " ".join(text.split())
    return f"{lines[0]} …"


def _cut(line: str, room: int) -> str:
    """Output cut at the end (a path is better cut in the middle; a line of output isn't)."""
    return line if len(line) <= room else line[: room - 1] + "…"


def _brief(name: str, text: str) -> str:
    """A tool's result in a few words, for the right-hand column."""
    first = summarize_output(name, text)
    if m := re.match(r"(\d+) total match\(es\) across (\d+) file", first):
        return f"{m.group(1)} matches in {m.group(2)} files"
    if m := re.match(r"(\d+) match\(es\)", first):
        return f"{m.group(1)} {'match' if m.group(1) == '1' else 'matches'}"
    return first.rpartition(" · ")[2]  # "https://… · 48,210 characters" → "48,210 characters"


def _agents_summary(children: list[SubagentUpdate], *, single: bool) -> Text:
    """`haiku-4.5 · 3 tools` for one agent; `4 agents · 147 tools` for a team."""
    tools = sum(child.tools_used for child in children)
    counted = f"{tools} tool{'s' if tools != 1 else ''}"
    if single and children[0].model:
        return Text(f"{_short_model(children[0].model)} · {counted}", style="subtle")
    n = len(children)
    return Text(f"{n} agent{'s' if n != 1 else ''} · {counted}", style="subtle")


_LINK = re.compile(r"\x1b\]8;[^\x07\x1b]*(?:\x07|\x1b\\)")


def without_links(ansi: str) -> str:
    """Drop clickable-link escapes (OSC 8), which prompt_toolkit would print as text."""
    return _LINK.sub("", ansi)


def _diff_stat(added: int, removed: int) -> Text:
    stat = Text()
    if added or not removed:
        stat.append(f"+{added}", style="diff.add")
    if removed:
        stat.append(" " if added else "").append(f"−{removed}", style="diff.del")
    return stat


def tokens(n: int) -> str:
    """950, 12.3k, 1.2M"""
    if n < 1000:
        return str(n)
    if n < 1_000_000:
        return f"{n / 1000:.1f}k".replace(".0k", "k")
    return f"{n / 1_000_000:.1f}M".replace(".0M", "M")


def dollars(amount: float) -> str:
    return "<$0.01" if 0 < amount < 0.005 else f"${amount:.2f}"


def _duration(seconds: float) -> str:
    if seconds < 10:
        return f"{seconds:.1f}s".replace(".0s", "s")
    if seconds < 60:
        return f"{seconds:.0f}s"
    return f"{int(seconds // 60)}m {int(seconds % 60)}s"


def _short_model(model: str) -> str:
    """The model id without a gateway's vendor prefix: "vendor/small-model" → "small-model"."""
    return model.rsplit("/", 1)[-1]
