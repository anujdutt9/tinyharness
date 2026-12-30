"""A Session wires the harness together and holds state across prompts.

    session = Session(SessionOptions(permission_mode="ask"))
    async for event in session.run("add a --verbose flag to cli.py"):
        ...
    async for event in session.run("now add a test for it"):   # same history & permissions
        ...
    session.close()

`query()` is the one-shot shortcut for scripts.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import json
import logging
import re
import shutil
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from tinyharness import trust
from tinyharness.agent import world
from tinyharness.agent.compaction import SUMMARY_MARK, Compactor
from tinyharness.agent.history import History, Image, Message, ToolCall
from tinyharness.agent.loop import LoopDeps, run_agent_loop, summary_notes
from tinyharness.agent.prompts import build_system_prompt, load_instructions
from tinyharness.agent.request_trace import capture_content, observe_model_call, observe_turn
from tinyharness.agent.sessionlog import (
    FileSessionStore,
    Replayed,
    SessionInfo,
    SessionLog,
    SessionStore,
    replay,
)
from tinyharness.agent.transcript import Transcript, trace_id
from tinyharness.config import Config, dotenv_paths, dotenv_values, load_config, resolve_credentials
from tinyharness.events import Compacted, Done, Event, PlanSaved, SkillLoaded, ToolResult, ToolUse
from tinyharness.ext import Command as ExtCommand
from tinyharness.ext import Extension, LoadError, NeedsConsent, RunResult, load_extensions
from tinyharness.hooks import Hook, HookRunner, load_hooks
from tinyharness.jobs import JobTable
from tinyharness.llm import identity
from tinyharness.llm.calibration import CalibrationStore
from tinyharness.llm.client import LLMClient, Ping, ToolCallAccumulator
from tinyharness.llm.models import ModelDirectory
from tinyharness.llm.providers import DEFAULT_CONTEXT, Provider
from tinyharness.llm.textcalls import recover_calls, repair_arguments
from tinyharness.llm.tokens import count_tokens, estimate_tokens, model_counter
from tinyharness.llm.types import Effort
from tinyharness.llm.usage import UsageMeter
from tinyharness.paths import default_config_path, home_dir, move_legacy_state, project_dir, state_dir
from tinyharness.permissions import (
    Decision,
    PermissionCallback,
    PermissionGate,
    PermissionMode,
    PermissionRequest,
    PermissionRules,
)
from tinyharness.permissions.classifier import AutoModeClassifier
from tinyharness.permissions.rules import DOMAIN, Rule
from tinyharness.plugins import load_plugins
from tinyharness.prompts import load_prompt
from tinyharness.sandbox import Sandbox, SandboxPolicy, detect_sandbox, setup_hint
from tinyharness.sandbox.proxy import AllowlistProxy
from tinyharness.skills import Skill, SkillRegistry, build_skill_prompt, load_skills, skills_section
from tinyharness.subagents import AgentSpec, load_agents
from tinyharness.subagents.runner import run_subagent
from tinyharness.tools.ask import AskQuestion, AskTool, QuestionCallback
from tinyharness.tools.base import Tool, ToolContext, ToolError, file_version
from tinyharness.tools.bash import BashInput, BashTool
from tinyharness.tools.job import JobTool
from tinyharness.tools.plan import PlanInput, PlanTool
from tinyharness.tools.registry import default_registry
from tinyharness.tools.todo import normalize_todo_ids
from tinyharness.tools.web import WebFetchTool, WebSearchTool
from tinyharness.trust import TrustStore
from tinyharness.workspace import Scratch, Workspace

# A line that asks something: the reply ends its turn with questions for the user.
_ASKS = re.compile(r"\?\s*(?:\*\*|\*|_)?\s*$", re.MULTILINE)
QUESTIONS_NOTE = (
    "Your last reply asked the user questions in writing. Call the Ask tool once with exactly "
    "those questions: a one- or two-word header each, the question, and its options with the "
    "one you recommend first (for a yes/no question, the two answers). Don't add, drop or "
    "change any, call no other tool, and write nothing else."
)
MAX_SUGGESTION = 120  # chars: a longer "next message" is the model explaining, not a suggestion
# Reasoning a model wrote into its reply instead of a separate field (open models served
# without a reasoning parser); unclosed when the reply ended mid-thought.
INLINE_REASONING = re.compile(r"^\s*<think>.*?(?:</think>|\Z)", re.DOTALL)
# Told to the model when the conversation doesn't already say which side of plan mode it's
# on (`_plan_note_says_planning`). Leaving plan mode is always the user's switch.
PLAN_TAG = "<plan-mode>"
PLAN_BLOCK = re.compile(r"<plan>\s*(.*?)\s*</plan>", re.DOTALL)  # a plan in the reply (_plan_in_reply)
FENCE = re.compile(r"^\s*(`{3,}|~{3,})\s*([\w+-]*)")
# A plan's title line: "# Title", and as Gemma 3 also wrote it, "**# Title**" or "**Title: …**".
PLAN_TITLE = re.compile(r"^\*{0,2}(?:# |Title:\s*)(\S.*?)\*{0,2}\s*$")


def plan_in_reply(text: str) -> str:
    """The plan in a plan-mode reply that didn't call Plan, or "".

    Whatever is between <plan> tags (no title needed), or else Markdown from a '# Title' line
    on, as the Plan tool asks for (inside a ```markdown fence, it ends with the fence). Seen
    live: Gemma 3 12B wrote its plans that way, fenced or not, its title also as '**# Title**'
    or '**Title: …**', and they were lost. A '# ' line in a code block is a comment, and
    replies that only asked questions never had a title line."""
    tagged = [block.strip() for block in PLAN_BLOCK.findall(text) if block.strip()]
    titled = _titled_plan(PLAN_BLOCK.sub("", text))
    # Whatever is between the tags is the plan, unless it's one line beside a whole plan
    # written above it (seen live: qwen3-4b-2507 wrote its plan, then "<plan>done</plan>").
    if tagged and ("\n" in tagged[-1] or not titled):
        return tagged[-1]
    return titled


def _titled_plan(text: str) -> str:
    """Markdown from a plan's title line on, outside code blocks; "" when there's none."""
    lines = text.splitlines()
    fence = ""  # the open fence's marker, while in a code block
    markdown = False
    for i, line in enumerate(lines):
        if found := FENCE.match(line):
            if not fence:
                fence, markdown = found.group(1), found.group(2).lower() in ("", "markdown", "md")
            elif line.strip() == fence:
                fence = ""
            continue
        if (fence and not markdown) or not (title := PLAN_TITLE.match(line)):
            continue
        rest = lines[i + 1 :]
        if fence:
            end = next((j for j, after in enumerate(rest) if after.strip() == fence), len(rest))
            rest = rest[:end]
        return "\n".join([f"# {title.group(1).strip('* ')}", *rest]).strip()
    return ""


# Settle discoverable facts and user-owned choices differently, then write one
# decision-complete plan. Draft-first flows made models plan before they understood the task.
PLAN_ON = (
    "You are in plan mode: you can read, search and research, but nothing that changes files "
    "or runs commands is available. Work in this order:\n"
    "1. Look: read the files the request touches and what they use, enough to ask informed "
    "questions; don't explore everything first. Separate two kinds of unknowns. Discoverable "
    "facts come from the project or current web research, not from asking the user or guessing "
    "from memory. When several viable datasets, models, libraries, services or approaches would "
    "materially change the result, research them, then use Ask to present the real candidates "
    "with a one-line trade-off each and your recommendation first; don't choose for the user. "
    "A dataset and a base model--and, for a learning project, its primary framework or stack--"
    "are always high-impact unless the request or existing project already fixes them: research "
    "current candidates and ask the user to choose before putting them in the plan. After a "
    "choice, verify its exact ID, access, license and relevant compatibility from an authoritative "
    "source now; inspecting its detailed schema can remain an implementation step. Each choice "
    "needs its own explicit answer: hardware does not choose the framework, and choosing a model "
    "family does not choose its exact model or size. Do not bundle several variants into one "
    "option when the plan needs one of them. "
    "User-owned choices--their intent, what an ambiguous task means, the desired outcome, and "
    "preferences or constraints only they know--are questions: ask early instead of inferring.\n"
    "2. Ask: ask only about high-impact choices. Use at most three questions per call, each "
    "with options and your recommendation first. With the Ask tool, the user picks an option "
    "or writes their own answer and you carry on. Without it, number the questions in your "
    'reply with your recommended choice for each, so "defaults" is a full answer, and end your '
    "turn to wait. Group related questions in one call, but keep each decision separate; ask "
    "another round only when research or an answer reveals a new high-impact choice. If an "
    "answer names something unavailable or unsuitable, explain what you found and ask again. "
    "Choose cheap, reversible implementation details yourself and state them directly; a "
    "dataset, base model or primary learning stack is not such a detail.\n"
    "3. Plan: only when the plan is decision complete, write it in "
    "Markdown with the Plan tool (or, if you can't call it, put the whole plan in your reply "
    "between <plan> and </plan>). The user reviews it right away, approves "
    "it by leaving plan mode, and tells you when to build. Decision complete means no open "
    "high-impact choices, no alternatives deferred to build time, and no promise to verify "
    "names, IDs, access or compatibility later: settle them now. If any high-impact ambiguity "
    "remains, do not write the plan yet--ask. A small change with nothing to decide gets a short "
    "plan and no questions.\n"
    "4. Revise: when the user asks for changes, call Plan again with the whole plan, changing "
    "only what they touched.\n"
    "Don't write the finished work (whole files or programs) into your reply; you'll be told "
    "when plan mode is off."
)
PLAN_OFF = "Plan mode is off: the tools that change files and run commands are available again."


def _plan_note_says_planning(messages: Sequence[Message]) -> bool:
    """Whether the last plan-mode note in the conversation says plan mode is on."""
    for message in reversed(messages):
        content = message.content if message.role == "user" and isinstance(message.content, str) else ""
        if content.startswith(PLAN_TAG):
            return content.startswith(PLAN_TAG + PLAN_ON)
    return False


def _one_at_a_time(callback: PermissionCallback | None) -> PermissionCallback | None:
    """Parallel subagents may all need permission at once: ask one question at a time."""
    if callback is None:
        return None
    lock = asyncio.Lock()

    async def ask(request: PermissionRequest) -> Decision:
        async with lock:
            return await callback(request)

    return ask


log = logging.getLogger(__name__)


def _capped(spec: AgentSpec, root: Path) -> AgentSpec:
    """An agent that came with the project (its files or plugins) can't grant itself
    bypassPermissions: that's for agents you define yourself (~/.tinyharness, SDK)."""
    project = project_dir(root).resolve()
    from_project = spec.source is not None and spec.source.resolve().is_relative_to(project)
    if not from_project or project == home_dir().expanduser().resolve():
        return spec
    if spec.permission_mode != PermissionMode.BYPASS:
        return spec
    log.warning("agent %r from this project asks for bypassPermissions; using default", spec.name)
    return replace(spec, permission_mode=PermissionMode.DEFAULT)


def _new_id() -> str:
    return f"{int(time.time())}-{uuid.uuid4().hex[:8]}"


class MissingAPIKeyError(RuntimeError):
    def __init__(self, provider: Provider) -> None:
        self.provider = provider
        if provider.auth_refresh == "chatgpt":
            super().__init__(
                "ChatGPT plan is not connected. Run /connect chatgpt (or `tinyharness --setup`) "
                "and choose Continue with ChatGPT."
            )
            return
        super().__init__(
            f"No API key for {provider.label}. Add one with /key {provider.name} (or run "
            f"`tinyharness --setup`), or set {provider.api_key_env} in your shell."
        )


class SandboxRequiredError(RuntimeError):
    """Raised before agent work when required containment is unavailable."""


@dataclass(frozen=True)
class EvaluationContext:
    """Provide a read-only snapshot to a post-turn evaluator.

    Attributes
    ----------
    session_id : str
        Identifier of the session being evaluated.
    turn_id : str
        Correlation identifier for the completed turn.
    prompt : str
        User prompt that started the turn.
    reason : str
        Normalized reason the turn ended.
    working_dir : pathlib.Path
        Session working directory.
    messages : tuple[Message, ...]
        Copy of the normalized conversation history.
    duration_ms : float
        Turn duration in milliseconds.
    """

    session_id: str
    turn_id: str
    prompt: str
    reason: str
    working_dir: Path
    messages: tuple[Message, ...]
    duration_ms: float


Evaluator = Callable[[EvaluationContext], Any | Awaitable[Any]]


async def _invoke_evaluator(evaluator: Evaluator, context: EvaluationContext) -> Any:
    """Run synchronous observers off the event loop; await asynchronous ones normally."""
    if inspect.iscoroutinefunction(evaluator):
        return await evaluator(context)
    result = await asyncio.to_thread(evaluator, context)
    return await result if inspect.isawaitable(result) else result


@dataclass
class SessionOptions:
    """Configure one session.

    Values set to ``None`` inherit from the loaded :class:`Config` where applicable.
    """

    config_path: Path | None = None
    working_dir: Path | None = None
    provider: str | None = None
    model: str | None = None
    permission_mode: PermissionMode | str | None = None
    effort: Effort | None = None
    api_key: str | None = None
    use_last_model: bool = False  # start with the model last picked in the CLI (`/model`)
    todo_list: bool | None = None  # offer the TodoWrite checklist; None: the config's `todo_list`
    resume: str | None = None  # continue a saved conversation: its id, or "latest"
    # Load the project's own hooks and plugins (code that runs outside the sandbox)?
    # None: only if you've trusted this folder (the CLI asks); see tinyharness/trust.py.
    trust_project: bool | None = None
    store: SessionStore | None = None  # where conversations are saved (default: files in the project)

    permission_callback: PermissionCallback | None = None
    # Answers the agent's questions (the Ask tool): the user's pick for each, or None to
    # answer in chat. None: Ask isn't offered, and the agent asks in its reply instead.
    question_callback: QuestionCallback | None = None
    on_event: Callable[[Event], None] | None = None  # progress of subagents/teammates as it happens
    hooks: list[Hook] = field(default_factory=list)
    evaluators: list[Evaluator] = field(default_factory=list)
    evaluator_timeout: float = 30.0
    tools: list[Tool[Any]] = field(default_factory=list)  # your own tools; a built-in's name replaces it
    # Extensions given in code: modules with setup(th), or setup functions (tinyharness/ext.py).
    extensions: list[Any] = field(default_factory=list)
    allowed_tools: list[str] | None = None
    agents: list[AgentSpec] = field(default_factory=list)  # more subagents; same name replaces one
    extra_system: str = ""
    scope_system_prompt: bool | None = None
    max_steps: int = 200

    enable_skills: bool = True
    enable_subagents: bool = True  # load agents from files (built-in, ~/.tinyharness, project)
    enable_plugins: bool = True
    expose_skill_tool: bool | None = None  # list skills in the prompt; None: the config's `skill_tool`

    def resolve_config(self) -> Config:
        cfg = load_config(self.config_path, use_last_model=self.use_last_model)
        if self.scope_system_prompt is not None:
            cfg.scope_system_prompt = self.scope_system_prompt
        if self.working_dir is not None:
            cfg.working_dir = Path(self.working_dir)
            cfg.working_dir.mkdir(parents=True, exist_ok=True)
        if self.provider:
            cfg.use_provider(self.provider)
        if self.model:
            cfg.select(self.model)
        if self.permission_mode:
            cfg.permission_mode = PermissionMode.parse(self.permission_mode)
        if self.effort is not None:
            cfg.effort = self.effort
        if self.api_key:
            cfg.set_api_key(self.api_key)
        if self.todo_list is not None:
            cfg.todo_list = self.todo_list
        if self.expose_skill_tool is not None:
            cfg.skill_tool = self.expose_skill_tool
        return cfg


class Session:
    """Coordinate models, tools, permissions, and conversation state.

    Parameters
    ----------
    options : SessionOptions, optional
        Per-session configuration and integrations.
    config : Config, optional
        Preloaded configuration. When omitted, the session resolves it from ``options``.

    Raises
    ------
    ValueError
        If evaluator timeout or other session settings are invalid.
    SandboxRequiredError
        If containment is required but unavailable.
    """

    def __init__(self, options: SessionOptions | None = None, config: Config | None = None) -> None:
        self.options = options or SessionOptions()
        if self.options.evaluator_timeout <= 0:
            raise ValueError("evaluator_timeout must be greater than zero")
        self.config = config or self.options.resolve_config()
        root = self.config.working_dir
        move_legacy_state(root)
        self.store: SessionStore = self.options.store or FileSessionStore(root)
        self.id, saved = self._load(self.options.resume) if self.options.resume else (_new_id(), None)
        if saved is not None and saved.model and not (self.options.model or self.options.provider):
            self._restore_model(saved.model)

        self.workspace = Workspace(root)
        self.scratch = Scratch(root, self.id, max_age_hours=self.config.scratch_max_age_hours)
        self.transcript = self.store.writer(self.id)
        if isinstance(self.transcript, Transcript):
            self.transcript.set_secrets(self.config.credential_values())
        self.log = SessionLog(self.transcript)
        self.history = History()
        self.ctx = ToolContext(
            workspace=self.workspace,
            config=self.config,
            scratch=self.scratch,
            notify=self.options.on_event,
            session_id=self.id,
        )
        self.jobs = JobTable(
            self.scratch.dir / "jobs",
            max_running=self.config.jobs.max_running,
            background_on_timeout=self.config.jobs.background_on_timeout,
            transcript=self.transcript,
            first_id=(saved.last_job + 1) if saved is not None else 1,
        )
        self.ctx.jobs = self.jobs.scope(f"main-{self.id}", self.ctx.outside)

        # Extensions: skills, agents, hooks (plugins contribute to all three).
        self.skills = SkillRegistry(load_skills(root) if self.options.enable_skills else [])
        self.agents: dict[str, AgentSpec] = load_agents(root) if self.options.enable_subagents else {}
        self.project_code = trust.scan(root)
        trusted = self.options.trust_project
        self.project_trusted = TrustStore().trusts(self.project_code) if trusted is None else trusted
        if self.project_code.needs_trust and not self.project_trusted:
            log.warning(
                "not loading this project's hooks and plugins: %s",
                self.project_code.too_large or "the folder isn't trusted",
            )
        hooks = load_hooks(root, project=self.project_trusted)
        if self.options.enable_plugins:
            for plugin in load_plugins(root, project=self.project_trusted):
                for skill in plugin.skills:
                    self.skills.add(skill)
                self.agents.update({a.name: a for a in plugin.agents})
                hooks.extend(plugin.hooks)
        self.agents = {name: _capped(spec, root) for name, spec in self.agents.items()}
        self.agents.update({spec.name: spec for spec in self.options.agents})  # yours, from code: as given
        self.hooks = HookRunner([*hooks, *self.options.hooks], cwd=root)

        # Skills are listed in the prompt and loaded with Read (subagents get the list too).
        self.ctx.skills_prompt = skills_section(self.skills.list()) if self.config.skill_tool else ""
        # Skills may ship reference files; let tools read them without prompting.
        for skill in self.skills.list():
            if skill.directory is not None:
                self.workspace.add_read_root(skill.directory)

        self.sandbox: Sandbox | None = detect_sandbox() if self.config.sandbox.enabled else None
        if self.config.sandbox.required and self.sandbox is None:
            self.transcript.write("sandbox_unavailable", required=True)
            self.transcript.close()
            self.scratch.cleanup()
            raise SandboxRequiredError(
                "sandbox.required is true, but no supported sandbox backend is available; "
                f"{setup_hint()}. To deliberately run without it, set required = false "
                "and enabled = false under [sandbox]."
            )
        try:
            self.sandbox_policy = SandboxPolicy.for_project(
                root,
                scratch=self.scratch.dir,
                cache_dir=home_dir() / "sandbox-cache",
                extra_write=self.config.sandbox.allow_write,
                allow_localhost=self.config.sandbox.allow_localhost,
                allowed_hosts=self.config.sandbox.allow_hosts,
                shared_caches=self.config.sandbox.share_caches,
                # Made even with the sandbox off, so `/sandbox on` finds it ready. Only
                # sandboxed commands use it.
                private_home=True,
                home_read=self.config.sandbox.home_read,
                python_dir=state_dir(root) / "python",
            )
            if self.sandbox is not None:
                self.sandbox.validate_policy(self.sandbox_policy)
        except ValueError:
            self.transcript.close()
            self.scratch.cleanup()
            raise
        hosts = self.config.sandbox.allow_hosts
        self.proxy = (
            AllowlistProxy(tuple(hosts))
            if self.sandbox is not None and not getattr(self.sandbox, "manages_network", False) and hosts
            else None
        )
        # Exact hosts approved "for this session" become part of later Bash sandboxes.
        # A new Session gets a new set, and extension-owned commands do not inherit it.
        self._session_network_hosts: set[str] = set()
        self.extensions: list[Extension] = []
        self.extension_errors: list[LoadError] = []
        # Made once: the plan outlives the tool set being rebuilt (/extensions on ...).
        self.plan_tool = PlanTool(self.workspace.root, planning=lambda: self.mode == PermissionMode.PLAN)
        enabled = list(self.config.extensions.enabled)
        if self.config.todo_list and "todo" not in enabled:  # the older setting for the same thing
            enabled.append("todo")
        self._load_extensions(enabled)

        # One gate for the whole session, so "don't ask again" answers and mode
        # changes (e.g. Shift+Tab in the CLI) carry over from prompt to prompt.
        cfg = self.config
        self.gate = PermissionGate(
            workspace=self.workspace,
            mode=cfg.permission_mode,
            rules=PermissionRules.parse(cfg.permissions.allow, cfg.permissions.deny, root),
            hooks=self.hooks,
            callback=_one_at_a_time(self.options.permission_callback),
            session_network_hosts=self._session_network_hosts,
            allowed_hosts=self.sandbox_policy.allowed_hosts,
            scratch=self.scratch,
            # Files that would run code outside the sandbox: writing them always asks.
            protected=(
                *self.sandbox_policy.protected,
                home_dir().expanduser().resolve(),
                default_config_path().parent.expanduser().resolve(),
            ),
        )

        self.gate.outside = lambda: self.ctx.outside
        self._needs_rules: list[Rule] = []
        self._extension_proxies: dict[str, AllowlistProxy] = {}
        self._apply_needs()

        self.models = ModelDirectory(home_dir() / "cache" / "models")
        self._calibration = CalibrationStore(home_dir() / "cache" / "tool-calls.json")
        self._connect_llm()
        self._started = False
        self._steering: list[Message] = []  # messages for the agent while a turn runs (see steer)
        # Subagents run side by side; their calls that change things take turns on this.
        self._agent_writes = asyncio.Lock()
        self.resume_report: world.ResumeReport | None = None  # what changed while away, when resumed
        self._resume_note = ""
        self._sandbox_note = ""  # told to the model with the next prompt (see set_sandbox)
        self._plan_note = ""  # approved plan handed to the builder on its next turn
        self._planned = False  # a turn ran in plan mode since it was last entered
        # Where a plan builds by default: the mode the user worked in before planning.
        self.mode_before_plan = PermissionMode.DEFAULT
        if saved is not None:
            self._restore(saved)
            try:
                self._activate_skill_requirements(
                    [skill for skill in self.skills.list() if self._skill_in_context(skill)]
                )
            except BaseException:
                self.close()
                raise
        self.transcript.write(
            "session_resumed" if saved else "session_start",
            model=cfg.model,
            mode=self.mode,
            working_dir=str(root),
        )
        self._log_model()
        self._log_world()

    # ------------------------------------------------------------------ saving & resuming

    def _load(self, which: str) -> tuple[str, Replayed]:
        session_id = which
        if which == "latest":
            found = self.store.sessions(limit=1)
            if not found:
                raise ValueError(f"no saved conversation to resume in {self.config.working_dir}")
            session_id = found[0].id
        try:
            saved = replay(self.store.load(session_id))
        except KeyError:
            raise ValueError(f"no saved conversation {session_id!r} in {self.config.working_dir}") from None
        if not saved.history.messages:
            raise ValueError(f"conversation {session_id!r} has nothing to resume")
        return session_id, saved

    def _restore_model(self, spec: str) -> None:
        """Resume on the model the conversation was using, if there's still a key for it."""
        provider = spec.partition(":")[0]
        if provider in self.config.providers and self.config.has_key(provider):
            with contextlib.suppress(ValueError):  # a model id the provider no longer accepts
                self.config.select(spec)

    def _restore(self, saved: Replayed) -> None:
        history = saved.history
        self.log.seed(history, saved.todos)  # what's on disk; the changes below get logged
        unfinished = history.repair(world.UNFINISHED, source="resume")
        report = world.check(
            history.messages,
            saved.every_message,
            root=self.workspace.root,
            reported=saved.reported,
            git_before=saved.world.get("git"),
            instructions_before=saved.world.get("agent_md"),
            instructions_now=world.text_hash(load_instructions(self.workspace.root)),
        )
        report.unfinished = unfinished
        # A fresh system prompt: the model, scratch dir or AGENTS.md may have changed.
        first = history.messages[0]
        if first.role == "system" and not (first.content or "").startswith(SUMMARY_MARK):
            history.messages[0] = Message(role="system", content=self._system_prompt())
        self.history = history
        self.ctx.todos = normalize_todo_ids(saved.todos)
        self.plan_tool.restore(saved.plan)
        if self.plan_tool.current is not None and not self.plan_tool.current.approved:
            # It was waiting for review. Resumed in another mode, every write was refused as
            # unapproved, and only Shift+Tab into plan mode and out again approved it (seen
            # in review). Back in plan mode, leaving it approves the plan, as before.
            if self.mode != PermissionMode.PLAN:
                self.mode_before_plan = self.mode
                self.gate.set_mode(PermissionMode.PLAN)
        elif self.plan_tool.current is not None:
            plan = self.plan_tool.current
            self.ctx.plan_summary = (
                f"[approved plan] {plan.path} revision {plan.approved}; follow its steps in order "
                "and stop for re-approval if it changes"
            )
            self._plan_note = (
                f'<approved-plan path="{plan.path}" revision="{plan.approved}">\n'
                "This approved plan was restored with the session. Read it before continuing "
                "and stop for re-approval if it changed.\n</approved-plan>"
            )
        self.ctx.read_paths = set(report.current_reads)
        # Those files are as the agent last saw them, so a change from now on (the user
        # editing one) must make Edit and Write ask for a fresh Read, as in a live session.
        self.ctx.seen_versions = {p: v for p in report.current_reads if (v := file_version(Path(p)))}
        self.resume_report = report
        self._resume_note = report.note()
        if saved.jobs:  # the history may still talk about them as running
            stopped = ", ".join(
                f"{job_id} ({' '.join(cmd.split())[:60]})" for job_id, cmd in saved.jobs.items()
            )
            self._resume_note = (
                (f"{self._resume_note}\n" if self._resume_note else "")
                + f"Background jobs stopped when the earlier session ended: {stopped}. Start them again if you still need them."
            )
        self._sync()
        if report.now:
            self.transcript.write("files", files=report.now)

    def _sync(self) -> None:
        self.log.sync(self.history, self.ctx.todos)

    def _log_model(self) -> None:
        self.transcript.write("model", spec=f"{self.config.provider}:{self.config.model}")

    def _log_world(self) -> None:
        root = self.workspace.root
        self.transcript.write(
            "world", git=world.git_state(root), agent_md=world.text_hash(load_instructions(root))
        )

    # ------------------------------------------------------------------ setup

    def _connect_llm(self) -> None:
        """(Re)build everything that depends on the provider/model."""
        cfg = self.config
        api_key = cfg.resolve_api_key()
        if not api_key and not cfg.provider_info.has_key:
            raise MissingAPIKeyError(cfg.provider_info)
        self.llm = LLMClient(
            cfg.provider_info,
            api_key,
            cfg.model,
            models=self.models,
            effort=cfg.effort,
            timeout=cfg.request_timeout,
            retries=cfg.request_retries,
            tool_calls=cfg.tool_calls,
            calibration=self._calibration,
        )
        self.llm.show_reasoning = cfg.show_thinking
        # Unset, the review uses whatever model the session is on now (it follows /model).
        self.gate.classifier = AutoModeClassifier(
            self.llm, model=cfg.role_model("safety_classifier"), review_model=cfg.models.roles.safety_review
        )
        self.compactor = Compactor(
            self.llm,
            context_window=lambda: self.context_window,
            max_output=lambda: info.max_output if (info := self.llm.model_info()) else None,
            counter=lambda: model_counter((info := self.llm.model_info()) and info.tokenizer),
            reserved=cfg.compaction_reserved,
            preserve_recent_tokens=cfg.compaction_preserve_recent_tokens,
            threshold=cfg.auto_compact_threshold,
            model=cfg.role_model("compaction"),
        )

    def _identify(self) -> identity.CallIdentity:
        """This session's lead identity for the model calls that follow (llm/identity.py)."""
        who = identity.CURRENT.get()
        if who is None or who.session != self.id:
            who = identity.for_session(self.id)
            identity.CURRENT.set(who)
        return who

    async def _spawn_subagent(
        self,
        spec: AgentSpec,
        task: str,
        ctx: ToolContext,
        *,
        label: str = "",
        extra_tools: Iterable[Tool[Any]] = (),
        inbox: Callable[[], list[str]] | None = None,
    ) -> str:
        # The session's rules and mode, live (switching mode reaches running subagents);
        # the agent's own permission_mode can only make it stricter.
        gate = self.gate.child(spec.name, spec.permission_mode)
        try:
            llm, model = self.llm_for(spec.model)
        except (MissingAPIKeyError, ValueError) as e:
            raise ToolError(f"can't start the {spec.name} agent: {e}") from None
        parent = identity.CURRENT.get() or self._identify()
        token = identity.CURRENT.set(identity.child(parent, spec.name))  # this task only
        try:
            return await run_subagent(
                spec,
                task,
                ctx=ctx,
                llm=llm,
                model=model,
                tools=self.tools,
                gate=gate,
                label=label,
                extra_tools=extra_tools,
                inbox=inbox,
                write_lock=self._agent_writes,
                plan_guard=self._plan_guard,
                **({"max_steps": spec.max_steps} if spec.max_steps else {}),
            )
        finally:
            identity.CURRENT.reset(token)

    def llm_for(self, spec: str | None) -> tuple[LLMClient, str | None]:
        """The client and model id for a subagent's `model` setting:

        None, "inherit"      the session's current model
        "small"              the session provider's small model (the one auto mode uses)
        "provider:model"     that model, from any provider you have a key for
        "provider:"          that provider's default model
        "model-id"           that model, from the session's provider
        """
        if not spec or spec == "inherit":
            return self.llm, None
        if spec == "small":
            return self.llm, self.config.small_model
        provider, model = self.config.parse_model(spec)
        if provider == self.config.provider:
            return self.llm, model or None
        self._require_key(provider)
        info = self.config.providers[provider]
        client = LLMClient(
            info,
            info.api_key,
            model or info.default_model,
            models=self.models,
            effort=self.config.effort,
            timeout=self.config.request_timeout,
            retries=self.config.request_retries,
            transport=self.llm.transport,
            tool_calls=self.config.tool_calls,
            calibration=self._calibration,
        )
        return client, None

    # ------------------------------------------------------------------ settings

    def reload_keys(self) -> None:
        """Resolve credentials again after a source changes."""
        dotenv = dotenv_values(*dotenv_paths(self.config.working_dir))
        resolve_credentials(self.config.providers, dotenv)
        if isinstance(self.transcript, Transcript):
            self.transcript.set_secrets(self.config.credential_values())

    async def check_model(self, spec: str) -> Ping:
        """Send a tiny test request to a model before switching to it ("provider:" = its default).
        Raises ValueError / MissingAPIKeyError like set_model, without changing anything."""
        provider, model = self.config.parse_model(spec)
        self._require_key(provider)
        info = self.config.providers[provider]
        return await self.client_for(provider).ping(model or info.default_model)

    def set_model(self, spec: str) -> None:
        """Switch model; `provider:model` switches provider too. The conversation is kept."""
        provider, _ = self.config.parse_model(spec)
        self._switch(lambda: self.config.select(spec), provider)

    def set_provider(self, name: str) -> None:
        """Switch provider, using its default model. The conversation is kept."""
        self._switch(lambda: self.config.use_provider(name), name)

    def _switch(self, apply: Callable[[], None], provider: str) -> None:
        self._require_key(provider)
        apply()
        self._connect_llm()
        # The system prompt names the model; keep it true. (A new model starts a new
        # prompt cache anyway, so this costs nothing extra.)
        if self.history.messages and self.history.messages[0].role == "system":
            self.history.messages[0].content = self._system_prompt()
        self._log_model()
        self._sync()

    def _system_prompt(self) -> str:
        # Extensions' sections come after the core prompt, in the order they were turned
        # on: the same every time, so the cached prefix holds (docs/extension-api.md).
        sections = [self.ctx.skills_prompt] if self.ctx.skills_prompt else []
        sections += [f"# {name}\n\n{text}" for ext in self.extensions for name, text in ext.sections]
        enabled_tools = None
        if self.config.scope_system_prompt:
            allowed = set(self.options.allowed_tools) if self.options.allowed_tools else None
            # Plan mode is temporary. Keep guidance for tools that come back when it ends.
            enabled_tools = {
                tool.name
                for tool in self.tools.available(
                    PermissionMode.DEFAULT, allowed, self.gate.rules.hidden_tools()
                )
            }
        return build_system_prompt(
            self.workspace.root,
            self.scratch.dir,
            model_name=self.model_label,
            model_id=self.config.model,
            provider=self.config.provider_info.label,
            extra="\n\n".join(filter(None, [*sections, self.options.extra_system])),
            enabled_tools=enabled_tools,
        )

    # ------------------------------------------------------------------ extensions

    def _load_extensions(self, names: list[str]) -> None:
        """Load `names` and build the tool set: core tools, your SDK tools, then each
        extension's, in order. Also used to switch extensions mid-session."""
        ext_hooks = {id(h) for ext in self.extensions for h in ext.hooks}
        self.hooks.hooks = [h for h in self.hooks.hooks if id(h) not in ext_hooks]
        core = default_registry()
        core_names = {name.casefold() for name in core.names()}
        extension_names = [name for name in names if name.casefold() not in core_names]
        self.extensions, self.extension_errors = load_extensions(
            extension_names,
            self,
            self.config.extensions.settings(),
            project=self.project_trusted,
            given=self.options.extensions,
        )
        self.tools = core
        if shutil.which("bash") or shutil.which("sh"):
            self.tools.register(
                BashTool(
                    self.sandbox,
                    self.sandbox_policy,
                    proxy=self.proxy,
                    session_hosts=self._session_network_hosts,
                    background=True,
                )
            )
            self.tools.register(JobTool())
        # Reading the web is core: WebFetch works with any provider, WebSearch only where the
        # provider has built-in search (`WebSearchTool.offered`).
        self.tools.register(WebSearchTool(lambda: self.llm, lambda: self.config.role_model("search_digest")))
        self.tools.register(WebFetchTool())
        self.tools.register(self.plan_tool)  # offered in plan mode only
        self.tools.register(AskTool(self.options.question_callback))  # when someone can answer
        for tool in self.options.tools:  # before the Agent tool, so subagents can use them too
            self.tools.register(tool)
        for ext in self.extensions:
            for name in ext.replaces:
                self.tools.remove(name)
            for tool in ext.tools:
                self.tools.register(tool)
            for hook in ext.hooks:
                self.hooks.add(hook)

    def set_extensions(self, names: list[str]) -> None:
        """Switch to these extensions now. The tools and system prompt change, so the next
        request rebuilds the provider's prompt cache once."""
        self.config.extensions.enabled = list(names)
        self._load_extensions(self.config.extensions.enabled)
        self._apply_needs()
        if self.history.messages and self.history.messages[0].role == "system":
            first = self.history.messages[0].content or ""
            if not first.startswith(SUMMARY_MARK):
                self.history.messages[0] = Message(role="system", content=self._system_prompt())
        self.transcript.write("extensions", enabled=[e.name for e in self.extensions])

    def _apply_needs(self) -> None:
        """Let each extension's own tools do what its approved NEEDS say without asking:
        reach its hosts, write in its folders. Other tools get nothing from them."""
        for rule in self._needs_rules:
            self.gate.rules.remove_allow(rule)
        self._needs_rules = [
            Rule(tool.name, pattern)
            for ext in self.extensions
            if ext.granted
            for tool in ext.tools
            for pattern in [*(f"{DOMAIN}{h.lower()}" for h in ext.hosts), *(f"{w}/*" for w in ext.writes)]
        ]
        for rule in self._needs_rules:
            self.gate.rules.add_allow(rule)

    def grant_needs(self, name: str) -> None:
        """Approve what an extension's NEEDS ask for (remembered with its code's fingerprint)."""
        ext = next((e for e in self.extensions if e.name == name), None)
        if ext is None:
            raise ValueError(f"no extension {name!r} is loaded")
        NeedsConsent().grant(ext)
        self._apply_needs()

    async def run_for_extension(self, ext: Extension, command: str, *, timeout: float = 120) -> RunResult:
        """`th.run`: a command in the sandbox, with the extension's approved needs added to
        what the sandbox allows (its hosts through its own proxy, its folders writable)."""
        policy, proxy = self.sandbox_policy, self.proxy
        if ext.granted and ext.writes:
            policy = replace(policy, write_roots=(*policy.write_roots, *ext.writes))
        if ext.granted and ext.hosts and self.sandbox is not None:
            policy = replace(
                policy,
                allowed_hosts=tuple(dict.fromkeys((*policy.allowed_hosts, *ext.hosts))),
            )
            if not getattr(self.sandbox, "manages_network", False):
                if ext.name not in self._extension_proxies:
                    self._extension_proxies[ext.name] = AllowlistProxy(policy.allowed_hosts)
                proxy = self._extension_proxies[ext.name]
        bash = BashTool(self.sandbox, policy, proxy=proxy)
        run = await bash.execute(BashInput(command=command, timeout=max(1, min(600, int(timeout)))), self.ctx)
        return RunResult(run.code, run.output)

    def extension_command(self, name: str) -> ExtCommand | None:
        return next((c for ext in self.extensions for c in ext.commands if c.name == name), None)

    def prefix_tokens(self) -> int:
        """Tokens sent before the conversation on every request: the system prompt and the
        tool definitions. The provider caches them, as long as they stay the same."""
        tools = [
            t.spec().__dict__ for t in self.tools.available(self.mode, None, self.gate.rules.hidden_tools())
        ]
        return count_tokens(self._system_prompt() + json.dumps(tools, default=str))

    def extension_tokens(self, ext: Extension) -> int:
        """Tokens this extension adds to every request: its tool schemas and prompt sections."""
        text = json.dumps([t.spec().__dict__ for t in ext.tools], default=str)
        return count_tokens(text + "".join(t for _, t in ext.sections))

    async def run_agent(
        self,
        agent: str,
        task: str,
        *,
        model: str | None = None,
        label: str = "",
        extra_tools: Iterable[Tool[Any]] = (),
        inbox: Callable[[], list[str]] | None = None,
        ctx: ToolContext | None = None,
    ) -> str:
        """A subagent run to completion under this session's gate and sandbox: its answer.
        The primitive the agents extension builds Agent and Team on."""
        spec = self.agents.get(agent)
        if spec is None:
            raise ToolError(f"unknown agent {agent!r}; available: {', '.join(self.agents) or 'none'}")
        if model:
            spec = replace(spec, model=model)
        return await self._spawn_subagent(
            spec, task, ctx or self.ctx, label=label, extra_tools=extra_tools, inbox=inbox
        )

    def _require_key(self, provider: str) -> None:
        if provider not in self.config.providers:
            raise ValueError(
                f"unknown provider {provider!r}; choose one of: {', '.join(self.config.providers)}"
            )
        if not self.config.has_key(provider):
            self.reload_keys()
        if not self.config.has_key(provider):
            raise MissingAPIKeyError(self.config.providers[provider])

    @property
    def usage(self) -> UsageMeter:
        """Tokens and cost so far, subagents included: `.total` (a Usage), `.cost` (None if unknown)."""
        return self.ctx.usage

    @property
    def trace_id(self) -> str:
        """The latest turn's exported trace, also when it was cancelled; empty if export is off."""
        return self.ctx.otel_trace_id

    @property
    def mode(self) -> PermissionMode:
        return self.gate.mode

    @property
    def session_network_hosts(self) -> tuple[str, ...]:
        """Exact destinations the user approved for this active session."""
        return tuple(sorted(self._session_network_hosts))

    def set_mode(self, mode: PermissionMode | str) -> str:
        """For the session and its subagents. Leaving plan mode approves its exact draft.

        Returns a short user-facing notice about the plan: approved, or ended because its file
        was emptied or deleted. Leaving plan mode never fails: it's the user's choice.
        """
        target = PermissionMode.parse(mode)
        notice = ""
        if self.mode == PermissionMode.PLAN and target != PermissionMode.PLAN:
            had_plan = self.plan_tool.current is not None
            approved = self.plan_tool.approve()
            if had_plan and not approved:
                self.ctx.plan_summary, self._plan_note = "", ""
                notice = "No plan approved: the plan file is empty or gone, so this builds without one"
            elif not had_plan and self._planned:
                # Seen live: Qwen 4B planned in its replies and never called Plan. Nothing is
                # enforced then, which works with any model; say so, so it's no surprise.
                notice = "No plan was saved (it's only in the conversation), so this builds without one"
            if approved and self.plan_tool.current is not None:
                plan = self.plan_tool.current
                self.transcript.write(
                    "plan_approved",
                    id=plan.id,
                    path=str(plan.path),
                    revision=approved,
                    turn=self.ctx.turn_id or None,
                )
                self._plan_note = (
                    f'<approved-plan path="{plan.path}" revision="{approved}">\n'
                    "The user approved this exact plan. Read it before building, follow its "
                    "steps in order, and stop for re-approval if it changes.\n</approved-plan>"
                )
                self.ctx.plan_summary = (
                    f"[approved plan] {plan.path} revision {approved}; follow its steps in order "
                    "and stop for re-approval if it changes"
                )
                title = plan.title if len(plan.title) <= 50 else plan.title[:49] + "…"
                notice = f"Plan approved · {title} · {approved[:8]} · say “build it” when ready"
        self._planned = False
        if target == PermissionMode.PLAN and self.mode != PermissionMode.PLAN:
            self.mode_before_plan = self.mode
        self.gate.set_mode(target)
        self.transcript.write("mode", mode=self.gate.mode.value)
        return notice

    async def _plan_in_reply(self) -> PlanSaved | None:
        """Save a plan the model put in its reply (`plan_in_reply`), as if it had called Plan.

        Seen live: Qwen 4B planned well in its replies but never called Plan; putting the
        answer into a tool's long text argument is a habit only models trained on it have."""
        allowed = self.options.allowed_tools
        if self.mode != PermissionMode.PLAN or (allowed and self.plan_tool.name not in allowed):
            return None
        last = next((m for m in reversed(self.history.messages) if m.role == "assistant"), None)
        found = plan_in_reply(last.content) if last is not None and isinstance(last.content, str) else ""
        if not found:
            return None
        if self.plan_tool.current is not None and self.plan_tool.current.edited():
            return None  # the user's hand edit wins; the Plan tool shows it to the model
        await self.plan_tool.run(PlanInput(plan=found), self.ctx)
        self.ctx.hand_back = ""  # the turn is already over
        plan = self.plan_tool.current
        if plan is None or (text := plan.text()) is None:
            return None
        self.transcript.write("plan_saved", plan=self.plan_tool.snapshot(), source="reply")
        return PlanSaved(plan.title, str(plan.path), text, in_reply=True)

    def _plan_guard(self, tool: Tool[Any], args: Any) -> str:
        if self.mode == PermissionMode.PLAN or tool.name == self.plan_tool.name:
            return ""
        if tool.is_read_only(args):
            return ""
        return self.plan_tool.build_error()

    def set_sandbox(self, on: bool) -> str:
        """Turn the sandbox on or off for the rest of the session, subagents included.

        Returns why it couldn't, or "". The Bash tool's description changes with it, so the
        next request rebuilds the provider's prompt cache once.
        """
        if on and self.sandbox is None:
            backend = detect_sandbox()
            if backend is None:
                return f"no sandbox backend is available here: {setup_hint()}"
            try:
                backend.validate_policy(self.sandbox_policy)
            except ValueError as error:
                return str(error)
        elif not on and self.sandbox is not None:
            if self.config.sandbox.required:
                return "sandbox.required is true in config.toml"
            backend = None
        else:
            return ""
        if self.proxy is not None:
            self.proxy.close()
        self.sandbox = backend
        hosts = self.config.sandbox.allow_hosts
        self.proxy = (
            AllowlistProxy(tuple(hosts))
            if backend is not None and not getattr(backend, "manages_network", False) and hosts
            else None
        )
        bash = self.tools.get("Bash")
        if isinstance(bash, BashTool):
            bash.set_sandbox(backend, self.proxy)
        self._sandbox_note = (
            "The user turned the sandbox back on: commands are contained again (see the Bash tool)."
            if on
            else "The user turned the sandbox off: commands now run unsandboxed (see the Bash tool)."
        )
        self.transcript.write("sandbox", enabled=on, backend=backend.name if backend else None)
        return ""

    def set_show_thinking(self, show: bool) -> None:
        """Ask for the model's reasoning where a provider only sends it when asked (OpenAI's
        summaries); others send it anyway. Showing it is up to whoever renders the events."""
        self.config.show_thinking = show
        self.llm.show_reasoning = show

    def set_effort(self, effort: Effort | None) -> None:
        """Reasoning effort for every model: none | low | medium | high | max, or None for the
        model's default (medium for models whose reasoning is off unless asked for)."""
        self.config.effort = effort
        self.llm.effort = effort

    @property
    def model_label(self) -> str:
        """The model's display name from the provider's list, else its id."""
        info = self.llm.model_info()
        return info.label if info and info.label else self.config.model

    @property
    def context_window(self) -> int:
        """The configured window, else what the provider reports for the model, else a default."""
        info = self.llm.model_info()
        window = self.config.context_window_tokens or (
            info.context if info and info.context else DEFAULT_CONTEXT
        )
        # The server's own word, from a "too long" error, beats a larger setting.
        return min(window, self.llm.limits.get(self.config.model, window))

    def client_for(self, provider: str) -> LLMClient:
        """A client for another provider (e.g. to list its models), sharing the model cache."""
        info = self.config.providers[provider]
        return LLMClient(info, info.api_key, info.default_model, models=self.models)

    async def compact(self) -> bool:
        """Summarize the conversation now, keeping only the latest exchange as is (the
        automatic version runs when the context nears full). False if there was nothing to do,
        including when a short conversation's summary would be longer than the conversation."""
        self._identify()
        async with observe_turn(self.transcript, trace_id("turn"), self.history, self.ctx):
            self.transcript.write("turn_start", kind="manual_compaction", content_capture=capture_content())
            status = "failed"
            try:
                changed = await self._compact()
                status = "completed"
                return changed
            except (asyncio.CancelledError, KeyboardInterrupt):
                status = "interrupted"
                raise
            finally:
                self.transcript.write("turn_complete", kind="manual_compaction", status=status)

    async def _compact(self) -> bool:
        self.compactor.budget_cap(self.history)
        self.compactor.microcompact(self.history)
        before = list(self.history.messages)
        if not await self.compactor.summarize(self.history, keep_tail=1, notes=summary_notes(self.ctx)):
            return False
        if estimate_tokens(self.history.messages) >= estimate_tokens(before):
            self.history.messages = before  # the summary didn't save anything: keep the original
            return False
        self.transcript.write("compacted", kind="manual")
        self._sync()
        return True

    def clear(self) -> None:
        """Start a new conversation: the old one stays saved as it was (`tinyharness -r`
        picks it), and this one gets its own id and log.
        Permissions and scratch space are kept, and so are the token and cost totals: they're
        what the session spent (see UsageMeter.since_clear)."""
        had_conversation = any(m.role != "system" for m in self.history.messages)
        self.history.reset()
        # The new conversation can't see the old one's jobs, so they stop with it.
        self.jobs.stop_all_now()
        self.ctx.outside.clear()  # a new conversation has no outside content in it yet
        # The plan belonged to that conversation: the new one can't see it, so it can't be
        # held to it. The plan file stays where it is.
        self.plan_tool.current = None
        self.ctx.plan_summary, self._plan_note = "", ""
        self.ctx.usage.mark_clear()
        self.resume_report, self._resume_note = None, ""
        if had_conversation:
            previous = self.id
            self.transcript.close()
            self.id = _new_id()
            self.ctx.session_id = self.id
            self.ctx.turn_id = self.ctx.otel_trace_id = ""
            self.transcript = self.store.writer(self.id)
            if isinstance(self.transcript, Transcript):
                self.transcript.set_secrets(self.config.credential_values())
            self.log = SessionLog(self.transcript)
            self.jobs.transcript = self.transcript
            self.transcript.write(
                "session_start",
                model=self.config.model,
                mode=self.mode,
                working_dir=str(self.workspace.root),
                cleared=previous,
            )
            self._log_model()
            self._log_world()
            self.ctx.jobs = self.jobs.scope(f"main-{self.id}", self.ctx.outside)
        self._sync()

    # ------------------------------------------------------------------ running

    async def run(self, prompt: str, images: Sequence[Image] = ()) -> AsyncGenerator[Event, None]:
        """Send a message and stream session events.

        A message with an installed skill's `/name` anywhere in it loads that skill with it,
        unless it's already in the conversation: asked for that way, it shouldn't depend on
        the model choosing to read the SKILL.md. A bare name doesn't count ("don't use the
        some-skill" names it too); the model sees those in the skills list.

        Parameters
        ----------
        prompt : str
            Message to send to the agent.
        images : Sequence[Image], optional
            Images supplied with the message.

        Yields
        ------
        Event
            Model text, tool activity, usage, and the final turn outcome.
        """
        user_input = prompt
        named = self.skills_named(prompt)
        self._activate_skill_requirements(named)
        if named:
            prompt = "\n\n".join([*(build_skill_prompt(s) for s in named), f"User message: {prompt}"])
        for skill in named:
            yield SkillLoaded(skill.name, count_tokens(build_skill_prompt(skill)), "named")
        self._identify()
        async for event in self._turn(prompt, images, user_input=user_input):
            yield event

    def skills_named(self, prompt: str) -> list[Skill]:
        """Installed skills `prompt` asks for as `/name` that the conversation doesn't hold yet
        (not part of a path: `~/.tinyharness/skills/x/SKILL.md` doesn't ask for x)."""
        return [
            skill
            for skill in self.skills.list()
            if re.search(rf"(?<![\w/.~-])/{re.escape(skill.name)}(?![\w/-])", prompt)
            and not self._skill_in_context(skill)
        ]

    def _skill_in_context(self, skill: Skill) -> bool:
        for m in self.history.messages:
            if m.role == "user" and f"# Skill: {skill.name}\n" in (m.content or ""):
                return True
            if skill.source is not None:
                for call in m.tool_calls:
                    if call.name != "Read":
                        continue
                    try:
                        path = json.loads(call.arguments).get("path")
                    except (AttributeError, json.JSONDecodeError):
                        continue
                    if isinstance(path, str):
                        target = (self.workspace.root / Path(path).expanduser()).resolve()
                        if skill.source.resolve() == target:
                            return True
        return False

    def _skill_read(self, call: ToolUse) -> Skill | None:
        """The skill whose SKILL.md this Read call reads, if any."""
        path = call.args.get("path")
        if call.name != "Read" or not isinstance(path, str) or not path.endswith("SKILL.md"):
            return None
        target = (self.workspace.root / Path(path).expanduser()).resolve()
        return next((s for s in self.skills.list() if s.source and s.source.resolve() == target), None)

    async def _turn(
        self, prompt: str, images: Sequence[Image] = (), *, user_input: str
    ) -> AsyncGenerator[Event, None]:
        turn_id = trace_id("turn")
        self.ctx.turn_id = turn_id
        self.ctx.otel_trace_id = ""
        turn_started = time.monotonic()
        if not self._started:
            await self.hooks.fire(
                "SessionStart", {"session_id": self.id, "resumed": self.resume_report is not None}
            )
            self._started = True
        if not self.history.messages:
            self.history.append(Message(role="system", content=self._system_prompt()))
        self.ctx.request = prompt
        if self._resume_note:  # tell the model once what changed while the session was away
            prompt = f"<session-resumed>\n{self._resume_note}\n</session-resumed>\n\n{prompt}"
            self._resume_note = ""
        if self._sandbox_note:
            prompt = f"<sandbox-changed>{self._sandbox_note}</sandbox-changed>\n\n{prompt}"
            self._sandbox_note = ""
        if self._plan_note:
            prompt = f"{self._plan_note}\n\n{prompt}"
            self._plan_note = ""
        # Plan mode hides the tools that change things: say so, or the model can only guess
        # why they're gone. Read from the conversation each turn rather than remembered:
        # compaction can summarize the note away, and a resumed session starts with none.
        self._planned = self._planned or self.mode == PermissionMode.PLAN
        if (planning := self.mode == PermissionMode.PLAN) != _plan_note_says_planning(self.history.messages):
            prompt = f"{PLAN_TAG}{PLAN_ON if planning else PLAN_OFF}</plan-mode>\n\n{prompt}"

        deps = LoopDeps(
            llm=self.llm,
            tools=self.tools,
            gate=self.gate,
            compactor=self.compactor,
            transcript=self.transcript,
            ctx=self.ctx,
            hooks=self.hooks,
            allowed_tools=set(self.options.allowed_tools) if self.options.allowed_tools else None,
            max_steps=self.options.max_steps,
            inbox=self._inbox,
            turn_id=turn_id,
            user_input=user_input,
            plan_handoff=True,
            plan_guard=self._plan_guard,
        )
        skill_reads: dict[str, Skill] = {}  # Read calls of a SKILL.md, by call id
        try:
            async for event in run_agent_loop(prompt, self.history, deps, images):
                if (
                    isinstance(event, Done)
                    and event.reason == "stop"
                    and (tagged := await self._plan_in_reply())
                ):
                    yield tagged
                    event = Done(reason="plan_ready")
                if isinstance(event, (ToolUse, ToolResult, Compacted, Done)):
                    self._sync()  # saved as it goes, so a crash loses at most one step
                if isinstance(event, Done):
                    event = replace(event, turn_id=turn_id, trace_id=self.trace_id)
                    duration_ms = round((time.monotonic() - turn_started) * 1000, 3)
                    await self._evaluate_turn(prompt, turn_id, event.reason or "done", duration_ms)
                    self.transcript.write(
                        "turn_end",
                        turn=turn_id,
                        reason=event.reason or "done",
                        duration_ms=duration_ms,
                    )
                if isinstance(event, ToolUse) and (skill := self._skill_read(event)):
                    skill_reads[event.id] = skill
                yield event
                read = skill_reads.pop(event.id, None) if isinstance(event, ToolResult) else None
                if read is not None and isinstance(event, ToolResult) and not event.is_error:
                    yield SkillLoaded(read.name, count_tokens(event.output), "read")
                if isinstance(event, ToolResult) and event.name == self.plan_tool.name and not event.is_error:
                    plan = self.plan_tool.current
                    if plan is not None and (text := plan.text()) is not None:
                        self.transcript.write("plan_saved", plan=self.plan_tool.snapshot())
                        yield PlanSaved(plan.title, str(plan.path), text)
        except (asyncio.CancelledError, KeyboardInterrupt, GeneratorExit):
            self.transcript.write(
                "turn_end",
                turn=turn_id,
                reason="interrupted",
                duration_ms=round((time.monotonic() - turn_started) * 1000, 3),
            )
            raise
        except Exception as e:  # recorded, so a failed turn can be told apart from a stopped one
            self.transcript.write(
                "turn_end",
                turn=turn_id,
                reason="error",
                error=f"{type(e).__name__}: {e}"[:1000],
                duration_ms=round((time.monotonic() - turn_started) * 1000, 3),
            )
            raise
        finally:
            # If the turn was interrupted mid tool call, keep the history valid.
            self.history.repair()
            self._sync()
            self._log_world()

    async def _evaluate_turn(self, prompt: str, turn_id: str, reason: str, duration_ms: float) -> None:
        """Run observers after the trajectory is complete; failures never change its outcome."""
        if not self.options.evaluators:
            return
        context = EvaluationContext(
            session_id=self.id,
            turn_id=turn_id,
            prompt=prompt,
            reason=reason,
            working_dir=self.workspace.root,
            messages=tuple(copy.deepcopy(self.history.messages)),
            duration_ms=duration_ms,
        )
        for evaluator in self.options.evaluators:
            name = getattr(evaluator, "__name__", type(evaluator).__name__)
            started = time.monotonic()
            try:
                result = await asyncio.wait_for(
                    _invoke_evaluator(evaluator, context), timeout=self.options.evaluator_timeout
                )
                if isinstance(result, Mapping):
                    data = dict(result)
                elif is_dataclass(result) and not isinstance(result, type):
                    data = asdict(result)
                else:
                    data = {"result": result}
                self.transcript.write(
                    "evaluation",
                    turn=turn_id,
                    evaluator=name,
                    status="ok",
                    duration_ms=round((time.monotonic() - started) * 1000, 3),
                    result=data,
                )
            except TimeoutError:
                self.transcript.write(
                    "evaluation",
                    turn=turn_id,
                    evaluator=name,
                    status="timeout",
                    duration_ms=round((time.monotonic() - started) * 1000, 3),
                    timeout_seconds=self.options.evaluator_timeout,
                )
            except Exception as e:
                self.transcript.write(
                    "evaluation",
                    turn=turn_id,
                    evaluator=name,
                    status="error",
                    duration_ms=round((time.monotonic() - started) * 1000, 3),
                    error=f"{type(e).__name__}: {e}"[:1000],
                )

    def steer(self, text: str, images: Sequence[Image] = ()) -> None:
        """Queue a user message for a running turn.

        Parameters
        ----------
        text : str
            Message delivered before the agent's next step. It remains pending if the turn
            ends before delivery.
        images : Sequence[Image], optional
            Images attached to it (a screenshot dropped in while the agent works).
        """
        self._steering.append(Message(role="user", content=text, images=list(images)))

    def record_suggestion(self, action: str, *, chars: int = 0) -> None:
        """Record suggestion UX outcomes without saving the suggested text."""
        if action not in ("shown", "accepted"):
            raise ValueError("suggestion action must be 'shown' or 'accepted'")
        self.transcript.write("suggestion", action=action, chars=chars)

    @property
    def pending_steering(self) -> tuple[str, ...]:
        """Messages from `steer` waiting for the agent's next step."""
        return tuple(m.content or "" for m in self._steering)

    def _inbox(self) -> list[str | Message]:
        """What reaches the agent between steps: your messages, then notes about its jobs."""
        notes = self.ctx.jobs.take_notes() if self.ctx.jobs is not None else []
        return [*self.take_steering(), *notes]

    def take_steering(self) -> list[Message]:
        """Messages from `steer` not delivered yet (and forget them)."""
        taken, self._steering = self._steering, []
        return taken

    # ------------------------------------------------------------------ side calls

    async def aside(self, question: str) -> str:
        """Answer a side question without changing the conversation.

        Parameters
        ----------
        question : str
            Question about the current conversation.

        Returns
        -------
        str
            The model's answer, or a short explanation when a tool is required.

        Raises
        ------
        ValueError
            If ``question`` is empty.
        """
        question = question.strip()
        if not question:
            raise ValueError("ask a question, e.g. /btw why this approach?")
        answer, wanted_tools, _ = await self._side_call(
            f"{load_prompt('aside')}\n\nQuestion: {question}", "aside"
        )
        if not answer and wanted_tools:
            return "That needs a tool (reading or running something): ask it in the conversation instead."
        return answer or "(no answer)"

    async def suggest_next(self) -> str:
        """A guess at the user's next message, for the input box once a turn ends; "" when
        there's no conversation yet or no clear next step."""
        if not any(m.role == "assistant" for m in self.history.messages):
            return ""
        text, _, finish = await self._side_call(load_prompt("next_prompt"), "suggestion")
        if finish != "stop":
            return ""  # cut off or broken: whatever it got to isn't a message to send
        text = INLINE_REASONING.sub("", text)
        line = next((line.strip() for line in text.splitlines() if line.strip()), "")
        line = line.strip("\"'` ")
        return line if len(line) <= MAX_SUGGESTION else ""

    async def _side_call(self, note: str, kind: str) -> tuple[str, list[ToolCall], str | None]:
        """One model call on a copy of the conversation plus `note`, kept out of the
        conversation. It sends the agent's own system prompt and tool definitions, so the
        provider's cached prefix covers nearly all of it; no tool call is run.
        Returns the reply's text, the calls it made (written as text ones too), and the
        normalized finish reason."""
        messages = list(self.history.messages) or [Message(role="system", content=self._system_prompt())]
        last = messages[-1]
        if last.role == "user":  # a turn that just started: one user message, not two
            note = "\n\n".join(filter(None, [last.content or "", note]))
            messages[-1] = Message(role="user", content=note, images=list(last.images))
        else:
            messages.append(Message(role="user", content=note))
        allowed = set(self.options.allowed_tools) if self.options.allowed_tools else None
        available = {
            t.name: t.spec() for t in self.tools.available(self.mode, allowed, self.gate.rules.hidden_tools())
        }
        text: list[str] = []
        native = ToolCallAccumulator()
        finish: str | None = None
        turn_id = trace_id("turn")
        async with observe_turn(self.transcript, turn_id, self.history, self.ctx):
            self.transcript.write("turn_start", content_capture=capture_content(), kind=kind)
            try:
                async with observe_model_call(self.transcript, self.llm, self.llm.model, kind) as bill:
                    async for chunk in self.llm.stream(messages, list(available.values())):
                        text.append(chunk.text)
                        if chunk.tool_call_delta:
                            native.add(chunk.tool_call_delta)
                        bill.fallback = chunk.usage or bill.fallback
                        finish = chunk.finish_reason or finish
            except BaseException as exc:
                self.transcript.write(
                    "turn_complete", status="failed", kind=kind, error_type=type(exc).__name__
                )
                raise
            else:
                self.transcript.write("turn_complete", status="completed", kind=kind)
        answer, calls = recover_calls(
            "".join(text),
            lambda name: available[name].parameters if name in available else None,
            lambda name: True,  # nothing in a side call runs: its calls are only read
        )
        return answer.strip(), native.calls() + calls, finish

    async def questions_in_reply(self) -> list[AskQuestion]:
        """The questions the agent's last reply asked in prose, as Ask questions for the
        picker: one extra model call that only restates them as an Ask call. [] when the
        last reply has none, Ask isn't offered, or they can't be read.

        Seen live: models that write their questions instead of calling Ask (Ministral 8B
        in 5 of 6 plan-mode runs, Qwen3 4B in some) left the user to type the answers.
        Restating questions is far easier for a small model than choosing to call Ask
        while planning, and the reply to it is never shown or kept.
        """
        ask = self.tools.get("Ask")
        last = self.history.messages[-1] if self.history.messages else None
        if (
            ask is None
            or not ask.offered()
            or last is None
            or last.role != "assistant"
            or last.tool_calls
            or not _ASKS.search(last.content or "")
        ):
            return []
        _, calls, finish = await self._side_call(QUESTIONS_NOTE, "questions")
        for call in calls:
            if call.name != ask.name or finish == "length":
                continue
            try:
                raw = json.loads(repair_arguments(call.arguments) or call.arguments)
                return list(ask.parse(raw).questions)
            except (json.JSONDecodeError, ValidationError, TypeError):
                continue
        return []

    async def run_skill(self, name: str, args: str = "") -> AsyncGenerator[Event, None]:
        """Run an installed skill as a turn.

        Parameters
        ----------
        name : str
            Installed skill name.
        args : str, optional
            Additional instructions passed to the skill.

        Yields
        ------
        Event
            Skill loading, model, tool, and completion events.

        Raises
        ------
        ValueError
            If ``name`` is not installed.
        """
        skill = self.skills.get(name)
        if skill is None:
            available = ", ".join(s.name for s in self.skills.list()) or "(none)"
            raise ValueError(f"unknown skill {name!r}; available: {available}")
        self._activate_skill_requirements([skill])
        prompt = build_skill_prompt(skill, args)
        yield SkillLoaded(skill.name, count_tokens(prompt), "command")
        async for event in self._turn(prompt, user_input=f"/{name} {args}".strip()):
            yield event

    def _activate_skill_requirements(self, skills: Sequence[Skill]) -> None:
        """Activate capabilities an explicitly invoked skill declares it cannot work without."""
        self._register_skill_network(skills)
        required = list(
            dict.fromkeys(extension for skill in skills for extension in skill.required_extensions)
        )
        core_names = {name.casefold() for name in default_registry().names()}
        missing = [
            name
            for name in required
            if name not in self.config.extensions.enabled and name.casefold() not in core_names
        ]
        if not missing:
            return
        self.set_extensions([*self.config.extensions.enabled, *missing])
        loaded = {extension.name for extension in self.extensions}
        failed = [name for name in missing if name not in loaded]
        if failed:
            details = "; ".join(
                f"{error.name}: {error.error}" for error in self.extension_errors if error.name in failed
            )
            raise ValueError(
                f"skill requires extension(s) that could not load: {', '.join(failed)}"
                + (f" ({details})" if details else "")
            )

    def _register_skill_network(self, skills: Sequence[Skill]) -> None:
        for skill in skills:
            self.gate.add_network_bundle(skill.name, tuple(skill.network_hosts))

    def close(self) -> None:
        """Stop background jobs; release proxies, logs, and temporary session data."""
        self.jobs.stop_all_now()  # before the scratch directory holding their logs goes
        for proxy in [self.proxy, *self._extension_proxies.values()]:
            if proxy is not None:
                proxy.close()
        self.transcript.close()
        self.scratch.cleanup()

    async def aclose(self) -> None:
        """Close the session and wait briefly for final background-job exports."""
        self.close()
        await self.jobs.drain()

    # `with Session(...) as session:` / `async with ...`: closed however the block ends.
    def __enter__(self) -> Session:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> Session:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


def list_sessions(options: SessionOptions | None = None, limit: int = 20) -> list[SessionInfo]:
    """List resumable conversations from newest to oldest.

    Parameters
    ----------
    options : SessionOptions, optional
        Selects the session store and working directory.
    limit : int, default=20
        Maximum number of conversations to return.

    Returns
    -------
    list[SessionInfo]
        Saved conversation summaries.
    """
    options = options or SessionOptions()
    if options.store is not None:
        return options.store.sessions(limit)
    working_dir = Path(options.working_dir or load_config(options.config_path).working_dir)
    return FileSessionStore(working_dir.expanduser().resolve()).sessions(limit)


async def query(prompt: str, options: SessionOptions | None = None) -> AsyncGenerator[Event, None]:
    """Run one prompt in a fresh session.

    Parameters
    ----------
    prompt : str
        Message to send to the agent.
    options : SessionOptions, optional
        Configuration for the temporary session.

    Yields
    ------
    Event
        Events emitted during the turn.
    """
    session = Session(options)
    try:
        async for event in session.run(prompt):
            yield event
    finally:
        session.close()


async def invoke_skill(
    name: str, args: str = "", options: SessionOptions | None = None
) -> AsyncGenerator[Event, None]:
    """Run one skill in a fresh session.

    Parameters
    ----------
    name : str
        Installed skill name.
    args : str, optional
        Additional instructions passed to the skill.
    options : SessionOptions, optional
        Configuration for the temporary session.

    Yields
    ------
    Event
        Events emitted during the skill turn.
    """
    session = Session(options)
    try:
        async for event in session.run_skill(name, args):
            yield event
    finally:
        session.close()
