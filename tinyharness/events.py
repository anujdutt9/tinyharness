"""Events streamed out of the agent loop.

Both the CLI and SDK consume the same stream:

    async for event in session.run("fix the failing test"):
        match event:
            case AssistantText(text=t): ...
            case ToolResult(name=n, output=o): ...
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from tinyharness.jobs import JobStatus


@dataclass(frozen=True)
class AssistantText:
    """A chunk of streamed model text."""

    text: str


@dataclass(frozen=True)
class ModelStuck:
    """The model's reply got stuck (repeating itself, or only blank output): it was stopped,
    and the model asked once to carry on. With `kind` "dropped", the reply was cut off by
    the provider or the network instead, and the model was asked again."""

    reason: str
    kind: str = "stuck"


@dataclass(frozen=True)
class MessageDelivered:
    """A message sent while the agent worked (`Session.steer`) reached it: the agent sees
    it from its next step on."""

    text: str


@dataclass(frozen=True)
class Reasoning:
    """The model is reasoning before it answers (not every reply does). `text` is the next
    piece of its reasoning when the provider shares it (as is, or as a summary); empty
    when it only says that it's reasoning."""

    text: str = ""


@dataclass(frozen=True)
class ToolInputStreaming:
    """The model is writing a tool call: its arguments stream in before the call is
    complete (writing a whole file can take minutes). `chars` is how much has arrived;
    `target` is the path, URL or command once it's in. Sent when a call starts and then
    about once per KB; `ToolUse` follows when it's complete."""

    name: str
    chars: int
    target: str = ""


@dataclass(frozen=True)
class ToolUse:
    """The model asked to call a tool (before the permission check)."""

    name: str
    args: dict[str, Any]
    summary: str
    id: str = ""  # the call's id: its ToolResult has the same one


@dataclass(frozen=True)
class PermissionDecision:
    """Outcome of the permission gate for one tool call."""

    tool: str
    allowed: bool
    source: str  # which layer decided: mode | rule | hook | classifier | prompt | ...
    reason: str = ""


@dataclass(frozen=True)
class ToolsDispatched:
    """Approved tool calls are about to run, concurrently if `parallel`."""

    names: list[str]
    parallel: bool


CommandStatus = Literal["ok", "failed", "timeout", "stopped_early", "background", "unknown"]


@dataclass(frozen=True)
class ToolResult:
    """A call's result, sent as soon as the call finishes: the calls of a parallel batch
    report in the order they finish (match them to their ToolUse by `id`)."""

    name: str
    output: str
    is_error: bool = False
    id: str = ""
    command_status: CommandStatus | None = None
    exit_code: int | None = None
    job_id: str | None = None
    job_status: JobStatus | None = None


@dataclass(frozen=True)
class SkillLoaded:
    """A skill's instructions joined the conversation: `how` is "command" (`/name` at the
    start of the message), "named" (the message names it) or "read" (the model read its
    SKILL.md). `tokens` is what it adds to the context."""

    name: str
    tokens: int
    how: Literal["command", "named", "read"]


@dataclass(frozen=True)
class TodosUpdated:
    """Report the current agent todo list."""

    todos: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class PlanSaved:
    """Plan mode's plan was written or revised: show it to the user."""

    title: str
    path: str
    text: str
    in_reply: bool = False  # it came from the reply (session.plan_in_reply), already on screen


@dataclass(frozen=True)
class ArtifactPresented:
    """A file or URL is available to the user without launching an external app. With
    `offer`, the user can open it from the UI (a keypress); nothing opens it otherwise."""

    target: str
    media_type: str = ""
    title: str = ""
    offer: bool = False


@dataclass(frozen=True)
class Compacted:
    """Context was reduced before the next model call."""

    kind: Literal["budget_cap", "microcompact", "summary"]
    count: int = 0


@dataclass(frozen=True)
class TokenUsage:
    """What one model call used, when the provider reports it. `cost` is in dollars,
    when known (reported by the provider, or from a price in the config or model list)."""

    model: str
    input: int
    cached: int
    output: int
    cost: float | None = None
    # The integer fields retain known contributions. An absent field has no complete total.
    reported: frozenset[str] = field(default=frozenset({"input", "cached", "output"}), compare=False)


SubagentStatus = Literal["started", "working", "done", "failed"]
# While "working": running a tool (`detail` is its summary), waiting for the model's next
# step, reasoning, or writing a tool call (`tool` is its name, `detail` its target).
SubagentPhase = Literal["tool", "waiting", "thinking", "writing"]


@dataclass(frozen=True)
class SubagentCall:
    """One of a subagent's tool calls, for showing what it has been doing."""

    summary: str  # e.g. "Bash(node .deck-verify/measure.mjs)"
    done: bool = False
    ok: bool = True
    result: str = ""  # the first line of what came back, shortened
    elapsed: float = 0.0  # seconds taken, or so far


@dataclass(frozen=True)
class SubagentUpdate:
    """Progress of a subagent or teammate while its Agent/Team call runs. These don't come
    through `session.run()` (the parent is waiting on the tool); they go to
    `SessionOptions.on_event` as they happen."""

    id: str  # unique per run
    agent: str  # the agent type, e.g. "explore"
    label: str  # what it was asked to do, shortened
    status: SubagentStatus
    detail: str = ""  # the tool it's running, or how it ended
    tools_used: int = 0
    elapsed: float = 0.0
    model: str = ""  # the model it runs on, e.g. "small-model"
    phase: SubagentPhase = "tool"
    tool: str = ""  # the tool call being written, when phase is "writing"
    recent: tuple[SubagentCall, ...] = ()  # its last few tool calls, oldest first
    log: str = ""  # its transcript (JSONL), written as it goes
    edits: tuple[str, ...] = ()  # its Edit and Write calls that worked, as summarized


@dataclass(frozen=True)
class Done:
    """Report why the current turn finished."""

    # plan_mode: in plan mode it tried to change something; it stopped there for the user
    # to switch modes (agent/loop.py PLAN_MODE_CALL)
    # awaiting_answer: asked questions (Ask), the user chose to answer them in chat
    reason: Literal["stop", "max_steps", "interrupted", "plan_mode", "plan_ready", "awaiting_answer"] = "stop"
    # The turn's id in the session log and the exported trace, so an app can find the trace of
    # one answer. Not compared: `event == Done()` asks how the turn ended, not which one it was.
    turn_id: str = field(default="", compare=False)
    # The trace this turn was exported as, empty when export is off. Every tracing backend can
    # look a trace up by this id; few can search for `turn_id`, which is an attribute of ours.
    trace_id: str = field(default="", compare=False)


Event = (
    AssistantText
    | MessageDelivered
    | ModelStuck
    | Reasoning
    | ToolInputStreaming
    | ToolUse
    | PermissionDecision
    | ToolsDispatched
    | ToolResult
    | SkillLoaded
    | TodosUpdated
    | PlanSaved
    | ArtifactPresented
    | Compacted
    | TokenUsage
    | SubagentUpdate
    | Done
)
