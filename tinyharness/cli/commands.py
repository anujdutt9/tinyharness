"""Slash commands for the REPL.

Adding a command is one decorated function:

    @command("/hello", "say hello", group="Session")
    def hello(repl: Repl, arg: str) -> None:
        repl.console.print("hi")

Commands that take a choice (/model, /mode, /provider) open a picker when run
without an argument.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from rich.markup import escape
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from tinyharness.cli.render import dollars, tokens
from tinyharness.cli.setup import add_key, connect_provider
from tinyharness.cli.theme import (
    LIGHT,
    MODE_HINT,
    MODE_LABEL,
    MODE_STYLE,
    THEME_SETTING,
    THEME_SOURCE,
    percent,
)
from tinyharness.cli.widgets import PaletteItem, ask, palette, pick
from tinyharness.config import forget_model, recent_models, remember_effort, remember_model, save_theme
from tinyharness.llm.types import Effort, ModelInfo
from tinyharness.paths import pretty_path
from tinyharness.permissions import PermissionMode
from tinyharness.sandbox import detect_sandbox, setup_hint
from tinyharness.security import redact
from tinyharness.session import MissingAPIKeyError, list_sessions

if TYPE_CHECKING:
    from tinyharness.cli.repl import Repl
    from tinyharness.llm.providers import Provider

Handler = Callable[["Repl", str], Awaitable[None] | None]


@dataclass(frozen=True)
class Command:
    name: str
    help: str
    handler: Handler
    usage: str = ""
    group: str = ""


COMMANDS: dict[str, Command] = {}


def command(
    name: str, help: str, *, group: str, usage: str = "", aliases: tuple[str, ...] = ()
) -> Callable[[Handler], Handler]:
    def register(fn: Handler) -> Handler:
        for n in (name, *aliases):
            COMMANDS[n] = Command(name, help, fn, usage, group)
        return fn

    return register


# --------------------------------------------------------------------- helpers


def _short(text: str, limit: int = 72) -> str:
    first = " ".join(text.split())
    return first if len(first) <= limit else first[: limit - 1] + "…"


def _grid(first_width: int | None = None) -> Table:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="muted", no_wrap=True, min_width=first_width)
    table.add_column()
    return table


def _ok(repl: Repl, message: str) -> None:
    """`message` may use rich markup. No automatic highlighting: it would color the
    digits in names like "Qwen3.8"."""
    repl.console.print(f"  [ok]✔[/] {message}", highlight=False)


def _fail(repl: Repl, message: str) -> None:
    repl.console.print(Text("  ✗ ", style="err").append(message))


# --------------------------------------------------------------------- session


@command("/help", "show commands and shortcuts", group="Session", aliases=("/?",))
def help_(repl: Repl, arg: str) -> None:
    groups: dict[str, list[Command]] = {}
    for cmd in dict.fromkeys(COMMANDS.values()):  # de-duplicate aliases, keep order
        groups.setdefault(cmd.group, []).append(cmd)
    if len(repl.session.skills):
        skill = Command("/<skill>", "run a skill (see /skills)", help_, "[args]", "Tools & skills")
        groups["Tools & skills"].append(skill)
    for ext in repl.session.extensions:
        for c in ext.commands:
            groups.setdefault("Extensions", []).append(
                Command(f"/{c.name}", f"{c.help} [subtle]({ext.name})[/]", help_, c.usage, "Extensions")
            )

    width = max(len(f"    {c.name} {c.usage}") for cmds in groups.values() for c in cmds)
    for group, cmds in groups.items():
        repl.console.print(Text(f"  {group}", style="brand"))
        table = _grid(width)
        for cmd in cmds:
            table.add_row(f"    [bold default]{cmd.name}[/] {cmd.usage}".rstrip(), cmd.help)
        repl.console.print(table)
        repl.console.print()

    repl.console.print(Text("  Shortcuts", style="brand"))
    table = _grid(width)
    for keys, what in [
        ("tab", "accept the gray suggestion or the highlighted command"),
        ("shift+tab", "switch permission mode"),
        ("alt+enter", "new line"),
        ("↑ / ↓", "previous messages"),
        ("ctrl+c", "stop the agent / clear the input"),
        ("ctrl+d", "exit"),
    ]:
        table.add_row(f"    [key]{keys}[/]", what)
    repl.console.print(table)


@command("/exit", "quit", group="Session", aliases=("/quit",))
def exit_(repl: Repl, arg: str) -> None:
    repl.running = False


@command("/clear", "start a fresh conversation (permissions are kept)", group="Session")
def clear(repl: Repl, arg: str) -> None:
    n = len(repl.session.history.messages)
    repl.session.clear()
    repl.context_used = 0.0
    repl.console.clear()
    _ok(repl, f"Cleared {n} message{'s' if n != 1 else ''}. Fresh start.")
    if n:
        repl.console.print("  [muted]The previous conversation is saved: tinyharness -r picks it.[/]")
    meter = repl.session.ctx.usage
    if meter.calls:  # the status bar's totals stay: they're the session's, not the conversation's
        spent = f"{tokens(meter.total.output)} out" + (
            f" · {dollars(meter.cost)}" if meter.cost is not None else ""
        )
        repl.console.print(f"  [muted]Session so far: {spent} (/cost for details)[/]")


@command("/sessions", "switch conversations", group="Session", usage="[search]")
async def sessions(repl: Repl, arg: str) -> None:
    """Choose a saved conversation without exposing its storage id."""
    found = list_sessions(repl.session.options, limit=50)
    if not found:
        repl.console.print("  [muted]No saved conversations in this project yet.[/]")
        return
    chosen = await palette(
        "Switch conversation",
        [
            PaletteItem(
                item.id,
                item.title,
                " · ".join(
                    part
                    for part in (
                        f"{item.messages} messages",
                        item.model.replace(":", " / ", 1) if item.model else "",
                        ("active in another window" if item.active and item.id != repl.session.id else ""),
                    )
                    if part
                ),
                keywords=f"{item.id} {item.model}",
            )
            for item in found
        ],
        current=repl.session.id,
        query=arg,
    )
    if chosen:
        repl.switch_session(chosen)


@command("/context", "show how much of the context window is used", group="Session")
def context(repl: Repl, arg: str) -> None:
    used = repl.session.compactor.used(repl.session.history)
    window = repl.session.context_window
    fraction = min(used / window, 1.0)
    width = 30
    filled = round(fraction * width)
    color = "ok" if fraction < 0.6 else "warn" if fraction < 0.85 else "err"
    bar = Text("  ").append("█" * filled, style=color).append("░" * (width - filled), style="subtle")
    bar.append(f"  {percent(fraction)}", style="bold")
    repl.console.print(bar)
    n = len(repl.session.history.messages)
    repl.console.print(f"  [muted]{used:,} of {window:,} tokens · {n} messages[/]")


@command("/jobs", "list background commands, or stop one", group="Session", usage="[stop <id>]")
async def jobs(repl: Repl, arg: str) -> None:
    """List background jobs or stop one by identifier."""
    table = repl.session.jobs
    action, _, job_id = arg.strip().partition(" ")
    if action == "stop":
        job = table.jobs.get(job_id.strip())
        if job is None or not job.running:
            repl.console.print(f"  [muted]No running job {escape(job_id.strip())!r}. /jobs lists them.[/]")
            return
        await table.stop(job)  # the agent gets a note that it stopped
        repl.console.print(f"  [ok]✓[/] Stopped {job.id} [muted]· {escape(job.short_command(60))}[/]")
        return
    if action:
        repl.console.print("  [muted]Usage: /jobs, or /jobs stop <id>[/]")
        return
    if not table.jobs:
        repl.console.print(
            "  [muted]No background jobs. The agent starts them for servers and long work; "
            "ctrl+b moves a running command to the background.[/]"
        )
        return
    rows = _grid(first_width=4)
    for job in table.jobs.values():
        style = "ok" if job.running else "muted"
        rows.add_row(
            f"[{style}]{job.id}[/]",
            f"{escape(job.short_command(60))} [muted]· {job.describe()} · {pretty_path(job.log)}[/]",
        )
    repl.console.print(Padding(rows, (0, 0, 0, 2)))
    if table.running():
        repl.console.print("  [muted]/jobs stop <id> stops one; the agent is told.[/]")


@command("/cost", "show tokens and cost for this session", group="Session")
def cost(repl: Repl, arg: str) -> None:
    meter = repl.session.ctx.usage
    if not meter.calls:
        repl.console.print("  [muted]No model calls yet.[/]")
        return
    total = meter.total
    sent = total.input + total.cached
    repl.console.print("  [bold]This session[/] [muted](since launch; /clear doesn't reset it)[/]")
    rows = _grid(first_width=16)
    rows.add_row("model calls", f"{meter.calls:,} [muted](subagents included)[/]")
    rows.add_row(
        "largest context", f"{meter.largest_context():,} tokens [muted](the most any one call sent)[/]"
    )
    rows.add_row(
        "output",
        f"{total.output:,} tokens [muted](what the model wrote, reasoning included)[/]"
        if total.known("output")
        else "unknown (incomplete usage)",
    )
    cached = (
        f" [muted]· {total.cached / sent:.0%} of it cache reads, billed at a fraction[/]"
        if sent and total.known("cached")
        else ""
    )
    rows.add_row(
        "input, all calls",
        f"{sent:,} tokens{cached}" if total.known("input") else "unknown (incomplete usage)",
    )
    if (
        (last := meter.last) is not None
        and last.known("cached")
        and last.known("input")
        and (last_in := last.input + last.cached)
    ):
        rows.add_row(
            "latest call", f"{last.cached / last_in:.0%} of its {last_in:,} input tokens read from the cache"
        )
    rows.add_row(
        "fixed prefix",
        f"{repl.session.prefix_tokens():,} tokens [muted](system prompt and tools, sent with every call)[/]",
    )
    if meter.cost is not None:
        note = (
            f" [muted]· {meter.unpriced} call(s) had no price and aren't included[/]"
            if meter.unpriced
            else ""
        )
        rows.add_row("cost", f"{dollars(meter.cost)}{note}")
    else:
        rows.add_row("cost", "[muted]unknown: missing usage or price (set prices under \\[pricing])[/]")
    if (since := meter.since_clear()) is not None:
        spent, calls = since
        line = f"{calls:,} call{'s' if calls != 1 else ''} · {tokens(spent.output)} out"
        if spent.cost is not None:
            line += f" · {dollars(spent.cost)}"
        rows.add_row("since /clear", line)
    repl.console.print(Padding(rows, (0, 0, 0, 2)))  # under the heading
    repl.console.print(
        "  [muted]Every call re-sends the whole conversation, so input adds up with each step; "
        "most of it is cached.[/]"
    )


@command(
    "/btw",
    "ask a side question; the answer isn't added to the conversation",
    group="Session",
    usage="<question>",
)
def btw(repl: Repl, arg: str) -> None:
    if not arg:
        repl.console.print(
            "  [muted]Usage: /btw <question>. It's answered from the conversation so far, without tools,\n"
            "  and works while the agent is busy; neither the question nor the answer is kept.[/]"
        )
        return
    repl.ask_aside(arg)


@command("/compact", "summarize the conversation so far to free up context", group="Session")
async def compact(repl: Repl, arg: str) -> None:
    session = repl.session
    before = session.compactor.used(session.history)
    try:
        if repl.turn_running:  # under the input box (`_IN_BACKGROUND`): a spinner would fight it
            repl.console.print("  [muted]Summarizing the conversation…[/]")
            done = await session.compact()
        else:
            with repl.console.status("[muted]Summarizing the conversation…[/]", spinner="dots"):
                done = await session.compact()
    except Exception as e:  # e.g. the model is rate-limited; the conversation is untouched
        _fail(repl, f"Couldn't compact: {e}")
        return
    if not done:
        repl.console.print("  [muted]Nothing to compact yet: the conversation is already short.[/]")
        return
    after = session.compactor.used(session.history)
    repl._measure_context()
    _ok(
        repl,
        f"Compacted: {before:,} → {after:,} tokens [muted]· now {percent(repl.context_used)} of context[/]",
    )


@command("/cwd", "show the working directory", group="Session")
def cwd(repl: Repl, arg: str) -> None:
    repl.console.print(f"  {repl.session.workspace.root}")


# --------------------------------------------------------------------- model & provider


@command("/model", "pick a model from the current provider", group="Model", usage="[model]")
async def model(repl: Repl, arg: str) -> None:
    repl.session.reload_keys()
    cfg = repl.session.config
    if arg:
        provider_name, requested = cfg.parse_model(arg)
        if provider_name != cfg.provider:
            _fail(
                repl,
                f"/model only shows {cfg.provider_info.label} models. "
                f"Switch to {cfg.providers[provider_name].label} with /provider first.",
            )
            return
        spec = requested
    else:
        spec = await _pick_model(repl, cfg.provider)
    if spec:
        await _switch(repl, spec)


async def _pick_model(repl: Repl, provider: str) -> str:
    """List models only from `provider`."""
    cfg = repl.session.config
    label = cfg.providers[provider].label
    current = cfg.model if provider == cfg.provider else ""
    # Only the listing under the spinner. Seen live: when it failed, the spinner kept
    # redrawing over the "Model" prompt that asked instead, and the line flickered.
    try:
        with repl.console.status(f"[muted]Loading {escape(label)} models…[/]", spinner="dots"):
            models = await repl.session.client_for(provider).list_models()
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        why = f"HTTP {status}" if status else type(error).__name__
        repl.console.print(
            f"  [warn]Couldn't list {escape(label)} models ({why}). Type a model name instead.[/]"
        )
        return await ask("Model", hint=current)
    if not models:
        repl.console.print(f"  [warn]{escape(label)} reports no models.[/]")
        return await ask("Model", hint=current)
    choices = [
        PaletteItem(
            item.id,
            item.label or item.id,
            f"{item.context // 1000:,}k context" if item.context else "",
            keywords=item.id,
        )
        for item in models
    ]
    return await palette(f"Choose a model · {label}", choices, current=current) or ""


@command(
    "/provider",
    "pick a provider (its default model, or the one you used last)",
    group="Model",
    usage="[name]",
)
async def provider(repl: Repl, arg: str) -> None:
    repl.session.reload_keys()
    cfg = repl.session.config
    name = arg or await palette(
        "Choose a provider",
        [PaletteItem(value, label) for value, label in _provider_options(repl)],
        cfg.provider,
    )
    if name and (model := await _model_for(repl, name)):
        await _switch(repl, f"{name}:{model}")


async def _model_for(repl: Repl, provider: str) -> str:
    """The model to use on `provider`: its default, else the one you used there last, else
    one you pick from its list. Seen live: local providers (Ollama, LM Studio) have no
    default, so switching to Ollama failed with the server's "model is required"."""
    if default := repl.session.config.providers[provider].default_model:
        return default
    used = next((spec.partition(":")[2] for spec in recent_models() if spec.startswith(f"{provider}:")), "")
    return used or await _pick_model(repl, provider)


def _provider_options(repl: Repl) -> list[tuple[str, str]]:
    cfg = repl.session.config
    width = max(len(p.label) for p in cfg.providers.values())
    return [
        (
            name,
            f"{p.label:<{width}}  "
            + (
                "model endpoint"
                if p.local or p.endpoint_setup
                else "✔ connected"
                if cfg.has_key(name)
                else "connect"
            ),
        )
        for name, p in cfg.providers.items()
    ]


async def _switch(repl: Repl, spec: str, *, asked_for_key: bool = False) -> None:
    """Check the model answers, then switch to it. `spec` is "provider:model" ("provider:" = its default).
    A provider without credentials offers its supported connection methods first."""
    session = repl.session
    try:
        with repl.console.status("[muted]Checking the model…[/]", spinner="dots"):
            check = await session.check_model(spec)
        if check.model_unusable:
            forget_model(spec)
            _fail(repl, f"Can't use that model: {check.message}")
            repl.console.print(f"  [muted]Still using {escape(session.model_label)}.[/]")
            return
        session.set_model(spec)
    except MissingAPIKeyError as e:
        if not asked_for_key and await _ask_to_connect(repl, e.provider):
            await _switch(repl, spec, asked_for_key=True)
            return
        _fail(repl, str(e))
        return
    except ValueError as e:
        _fail(repl, str(e))
        return
    remember_model(session.config.provider, session.config.model)
    repl._measure_context()  # the same conversation, measured against the new model's window
    window = f"{session.context_window // 1000:,}k context"
    label = escape(session.model_label)
    provider_label = escape(session.config.provider_info.label)
    _ok(repl, f"Using [bold]{provider_label} / {label}[/] [muted]· {window}[/]")
    if not check.ok:  # inconclusive (timeout, server error, ...): switched, but say so
        repl.console.print(f"  [warn]Couldn't confirm it responds ({escape(check.message)}).[/]")


async def _ask_to_connect(repl: Repl, info: Provider) -> bool:
    """Offer the provider's supported connection methods without leaving the session."""
    repl.console.print(f"\n  {info.label} is not connected. [muted]Press Esc to keep your current model.[/]")
    check = await connect_provider(repl.console, info, repl.session.config.providers)
    if check is None:
        return False
    repl.session.reload_keys()
    return True


@command("/connect", "connect or configure a model provider", group="Model", usage="[provider]")
async def connect(repl: Repl, arg: str) -> None:
    session = repl.session
    session.reload_keys()
    cfg = session.config
    name = arg or await pick("Connect which provider?", _provider_options(repl), cfg.provider)
    if not name:
        return
    if name not in cfg.providers:
        _fail(repl, f"Unknown provider {name!r}. Choose one of: {', '.join(cfg.providers)}")
        return
    info = cfg.providers[name]
    check = await connect_provider(repl.console, info, cfg.providers)
    if check is None:
        repl.console.print("  [muted]No change.[/]")
        return
    session.reload_keys()
    if name == cfg.provider:
        session.set_model(f"{cfg.provider}:{cfg.model}")
    if check.ok:
        _ok(repl, f"{info.label} is connected.")
    else:
        repl.console.print(f"  [warn]Connected, but couldn't confirm it works ({escape(check.message)}).[/]")


@command("/key", "add or replace a provider key saved in auth.json", group="Model", usage="[provider]")
async def key(repl: Repl, arg: str) -> None:
    session = repl.session
    session.reload_keys()
    cfg = session.config
    name = arg or await pick("Which provider's key?", _provider_options(repl), cfg.provider)
    if not name:
        return
    if name not in cfg.providers:
        _fail(repl, f"Unknown provider {name!r}. Choose one of: {', '.join(cfg.providers)}")
        return
    info = cfg.providers[name]
    if info.auth_refresh == "chatgpt":
        _fail(repl, "ChatGPT plan uses browser sign-in; run /connect chatgpt instead.")
        return
    if cfg.has_key(name):
        if info.api_key_source in ("environment", ".env"):
            repl.console.print(
                f"  [muted]{info.label} uses a key from {info.api_key_source}; auth.json can "
                "store a fallback but cannot override it.[/]"
            )
        else:
            repl.console.print(f"  [muted]{info.label} has a saved key; a new one replaces it.[/]")
    check = await add_key(repl.console, info, cfg.providers)
    if check is None:
        repl.console.print("  [muted]No change.[/]")
        return
    session.reload_keys()
    if name == cfg.provider:  # the running client has the old key: reconnect (conversation kept)
        session.set_model(f"{cfg.provider}:{cfg.model}")
    if info.api_key_source != "auth.json":
        _ok(repl, f"Saved {info.label} fallback; still using {info.api_key_source}.")
    elif check.ok:
        _ok(repl, f"{info.label} is ready.")
    else:
        repl.console.print(f"  [warn]Saved, but couldn't confirm it works ({escape(check.message)}).[/]")


@command("/whoami", "show provider, endpoint, model and API key source", group="Model")
def whoami(repl: Repl, arg: str) -> None:
    session, cfg = repl.session, repl.session.config
    table = _grid()
    key_source = {
        "environment": f"environment (${cfg.api_key_env})",
        ".env": "development .env",
        "auth.json": "~/.tinyharness/auth.json",
        "SDK override": "SessionOptions(api_key=...)",
    }.get(cfg.api_key_source, cfg.api_key_source)
    for label, value in [
        ("provider", f"{cfg.provider_info.label} ({cfg.provider})"),
        ("api", f"{cfg.provider_info.api} · {session.llm.endpoint}"),
        ("model", cfg.model),
        ("context", f"{session.context_window:,} tokens"),
        ("effort", session.llm.effort_for() or "model default"),
        (
            "key from",
            key_source or ("(none needed)" if not cfg.api_key_env else "(not set)"),
        ),
        ("key", redact(cfg.resolve_api_key())),
    ]:
        table.add_row(f"  {label}", escape(str(value)))
    repl.console.print(table)


@command("/ping", "check that the API key and model work", group="Model")
async def ping(repl: Repl, arg: str) -> None:
    with repl.console.status("[muted]Pinging…[/]", spinner="dots"):
        check = await repl.session.llm.ping()
    if check.ok:
        _ok(repl, f"{escape(repl.session.model_label)} answered · {check.message}")
    else:
        _fail(repl, f"{check.status or 'no answer'} — {check.message}")


_EFFORT_HELP = {
    "default": "the model's own choice (medium where reasoning is opt-in)",
    "none": "no reasoning, or the least the model allows: fastest",
    "low": "quick answers, least reasoning",
    "medium": "balanced",
    "high": "more reasoning for harder problems",
    "max": "the most the model offers",
}


@command(
    "/effort",
    "set how hard the model reasons",
    group="Model",
    usage="[default|none|low|medium|high|max]",
    aliases=("/think",),
)
async def effort(repl: Repl, arg: str) -> None:
    try:
        with repl.console.status("[muted]Checking model capabilities…[/]", spinner="dots"):
            await repl.session.llm.list_models()
    except Exception:
        pass  # the model may still work even when its optional catalog does not
    info = repl.session.llm.model_info()
    options = _effort_options(info)
    current = repl.session.config.effort or "default"
    choice = arg.lower() or await pick("Reasoning effort", options, current)
    if not choice:
        return
    if choice not in _EFFORT_HELP:
        _fail(repl, f"usage: /effort {'|'.join(_EFFORT_HELP)}")
        return
    allowed = {value for value, _ in options}
    if choice not in allowed:
        supported = ", ".join(value for value in allowed if value not in ("default", "none"))
        detail = f" Supported levels: {supported}." if supported else " It reports no effort control."
        _fail(repl, f"{escape(repl.session.model_label)} does not support {choice} effort.{detail}")
        return
    if choice not in ("default", "none") and _effort_unknown(info):
        repl.console.print(
            "  [warn]This endpoint does not advertise effort support; tinyharness will try "
            f"[bold]{choice}[/] because you selected it.[/]"
        )
    level: Effort | None = None if choice == "default" else choice  # type: ignore[assignment]
    repl.session.set_effort(level)
    remember_effort(level)
    _ok(repl, f"Reasoning effort set to [bold]{choice}[/]")


def _effort_unknown(info: ModelInfo | None) -> bool:
    return info is None or (info.reasoning is None and info.efforts is None)


def _effort_options(info: ModelInfo | None) -> list[tuple[str, str]]:
    levels: tuple[str, ...] = ("low", "medium", "high", "max")
    if info is not None and (info.reasoning is False or info.efforts == frozenset()):
        levels = ()
    elif info is not None and info.efforts is not None:
        levels = tuple(level for level in levels if level in info.efforts)
    options = [("default", f"{'default':<8} {_EFFORT_HELP['default']}")]
    options.append(("none", f"{'none':<8} {_EFFORT_HELP['none']}"))
    for level in levels:
        note = _EFFORT_HELP[level]
        if _effort_unknown(info):
            note += " · support not advertised; try only if you know the endpoint supports it"
        options.append((level, f"{level:<8} {note}"))
    return options


@command("/theme", "light, dark, or follow the terminal", group="Model", usage="[system|light|dark]")
async def theme(repl: Repl, arg: str) -> None:
    detected = "light" if LIGHT else "dark"
    labels = {
        "system": f"follow the terminal (now: {detected})",
        "light": "light background",
        "dark": "dark background",
    }
    choice = arg.lower() or await pick(
        "Theme", [(k, f"{k:<7} {v}") for k, v in labels.items()], THEME_SETTING
    )
    if not choice:
        return
    if choice not in labels:
        _fail(repl, "usage: /theme system|light|dark")
        return
    save_theme(choice)
    _ok(repl, f"Theme set to [bold]{choice}[/] [muted]· takes effect the next time you start tinyharness[/]")
    if THEME_SOURCE in ("TINYHARNESS_THEME", "config"):
        where = "TINYHARNESS_THEME" if THEME_SOURCE == "TINYHARNESS_THEME" else "theme in your config file"
        repl.console.print(f"  [warn]{where} is set to {THEME_SETTING}, which takes priority.[/]")


@command(
    "/output",
    "print the last tool call's full output, a running subagent's calls, or an open /btw answer",
    group="Session",
)
def output(repl: Repl, arg: str) -> None:
    if not repl.show_aside():
        repl.show_last_output()


@command("/thinking", "show or hide the model's reasoning (also ctrl+t)", group="Model", usage="[on|off]")
def thinking(repl: Repl, arg: str) -> None:
    choice = arg.lower()
    if choice not in ("", "on", "off"):
        _fail(repl, "usage: /thinking on|off")
        return
    repl.show_thinking(choice == "on" if choice else not repl.renderer.show_thinking)


# --------------------------------------------------------------------- permissions, tools, skills


@command("/mode", "pick the permission mode", group="Tools & skills", usage="[mode]")
async def mode(repl: Repl, arg: str) -> None:
    if not arg:
        options = [(m, f"{MODE_LABEL[m]:<13} {MODE_HINT[m]}") for m in PermissionMode]
        choice = await pick("Permission mode", options, repl.session.mode)
        if choice is None:
            return
        arg = choice
    if arg == PermissionMode.AUTO and not await repl.enter_auto_mode():
        repl.console.print(f"  [muted]Still in {MODE_LABEL[repl.session.mode]} mode.[/]")
        return
    try:
        notice = repl.session.set_mode(arg)
    except ValueError as e:
        _fail(repl, str(e))
        return
    m = repl.session.mode
    if notice:
        _ok(repl, notice)
    _ok(repl, f"Mode set to [bold {MODE_STYLE[m]}]{MODE_LABEL[m]}[/] [muted]· {MODE_HINT[m]}[/]")


@command("/tools", "list tools available to the model", group="Tools & skills")
def tools(repl: Repl, arg: str) -> None:
    table = _grid()
    for tool in repl.session.tools.available(repl.session.mode, None, repl.session.gate.rules.hidden_tools()):
        badge = "[subtle]read-only[/]" if tool.read_only else "[warn]asks[/]" if tool.needs_permission else ""
        table.add_row(f"  [bold default]{tool.name}[/]", f"{_short(tool.description, 64)}  {badge}")
    repl.console.print(table)


_CACHE_SCAN_FILES = 50_000
_CACHE_SCAN_SECONDS = 0.25


def _cache_summary(cache: Path) -> str:
    """Where the sandbox cache is, how big, and its largest parts (uv, pip, huggingface...)."""
    sizes: dict[str, int] = {}
    entries_seen = 0
    deadline = time.monotonic() + _CACHE_SCAN_SECONDS
    partial = False
    try:
        with os.scandir(cache) as children:
            for child in children:
                total = 0
                pending = [Path(child.path)]
                while pending and not partial:
                    current = pending.pop()
                    try:
                        if current.is_dir() and not current.is_symlink():
                            with os.scandir(current) as entries:
                                for entry in entries:
                                    entries_seen += 1
                                    if entry.is_dir(follow_symlinks=False):
                                        pending.append(Path(entry.path))
                                    else:
                                        with contextlib.suppress(OSError):
                                            total += entry.stat(follow_symlinks=False).st_size
                                    if entries_seen >= _CACHE_SCAN_FILES or time.monotonic() >= deadline:
                                        partial = True
                                        break
                        else:
                            entries_seen += 1
                            total += current.lstat().st_size
                    except OSError:
                        continue
                sizes[child.name] = total
                if partial:
                    break
    except OSError:
        if not sizes:
            return pretty_path(cache)
        partial = True
    if not sizes or (not partial and not sum(sizes.values())):
        return f"{pretty_path(cache)} [muted]· empty[/]"
    largest = sorted(sizes, key=sizes.__getitem__, reverse=True)[:4]
    parts = ", ".join(f"{name} {_bytes(sizes[name])}" for name in largest if sizes[name])
    qualifier = "at least " if partial else ""
    suffix = ", partial scan" if partial else ""
    return f"{pretty_path(cache)} [muted]· {qualifier}{_bytes(sum(sizes.values()))} ({parts}{suffix})[/]"


def _bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


_SANDBOX_CHOICES = [
    ("on", "on    commands write only in the project and reach only allowed hosts"),
    ("off", "off   commands run as you; deleting, sudo and credentials still ask"),
]


@command(
    "/sandbox",
    "turn the sandbox on or off, and show what commands can write, read and reach",
    group="Tools & skills",
    usage="[on|off]",
)
async def sandbox(repl: Repl, arg: str) -> None:
    """Show or change command isolation for the current session."""
    session = repl.session
    choice = arg.strip().lower()
    if choice not in ("", "on", "off"):
        _fail(repl, "usage: /sandbox [on|off]")
        return
    if not choice:
        picked = await pick("Sandbox", _SANDBOX_CHOICES, "on" if session.sandbox is not None else "off")
        if picked is None:
            return
        choice = picked
    if (choice == "on") != (session.sandbox is not None):
        if why := session.set_sandbox(choice == "on"):
            _fail(repl, f"Sandbox stays {'off' if session.sandbox is None else 'on'}: {why}.")
            return
        _ok(
            repl,
            f"Sandbox {choice} for this session [muted]· [sandbox] enabled in config.toml sets the default[/]",
        )
    if session.sandbox is None:
        repl.console.print(
            "  [warn]Sandbox off[/] [muted]· commands run as you and can reach any folder or host. "
            "Auto mode reviews them; deleting files, sudo, credentials and files that run code later "
            "(git hooks, editor settings) ask you.[/]"
        )
        if detect_sandbox() is None:  # not a choice: no backend can run here, so say why
            repl.console.print(f"  [muted]not available on this system: {escape(setup_hint())}[/]")
        return
    policy = session.sandbox_policy
    table = _grid(12)
    table.add_row("  [bold default]writes[/]", ", ".join(pretty_path(p) for p in policy.write_roots[:4]))
    table.add_row("  [bold default]reads[/]", "anything except credential files (.env, keys, auth.json)")
    if policy.home is not None:
        linked = session.config.sandbox.home_read
        table.add_row(
            "  [bold default]home[/]",
            "private to this session [muted]· settings tools write there are gone when it ends"
            + (f"; links {', '.join(linked)} (read-only)" if linked else "")
            + "[/]",
        )
    if policy.cache_dir is not None:
        table.add_row("  [bold default]cache[/]", _cache_summary(policy.cache_dir))
    if policy.shared_caches:
        table.add_row(
            "  [bold default]shared[/]",
            f"{', '.join(policy.shared_caches)} [muted]· written in your own caches, not a private copy[/]",
        )
    network = ", ".join(policy.allowed_hosts) or "none"
    table.add_row("  [bold default]network[/]", network)
    if session.session_network_hosts:
        table.add_row("  [bold default]session network[/]", ", ".join(session.session_network_hosts))
    repl.console.print(table)
    repl.console.print(
        "  [muted]Bash cannot disable containment. Allow a blocked exact host once or for the "
        "session; session approvals carry forward. Stable hosts: \\[sandbox] allow_hosts.[/]"
    )
    if policy.cache_dir is not None:
        repl.console.print(
            "  [muted]Downloads and builds made in the sandbox stay in its cache, apart from your own "
            "terminal's; a virtualenv made here may use a Python stored there. To share some: "
            '\\[sandbox] share_caches = ["uv", "pip", "npm", "huggingface", "torch"].[/]'
        )
    if session.ctx.outside:
        repl.console.print(
            f"  [warn]Outside content in this conversation:[/] {', '.join(session.ctx.outside[:5])} "
            "[muted]· calls that could send data out ask first, until /clear[/]"
        )
    if session.proxy is not None and session.proxy.denied:
        repl.console.print(
            f"  [muted]Blocked this session:[/] {', '.join(dict.fromkeys(session.proxy.denied))}"
        )


@command(
    "/extensions",
    "list extensions, or turn one on or off",
    group="Tools & skills",
    usage="[on|off|allow name]",
)
def extensions(repl: Repl, arg: str) -> None:
    from tinyharness.ext import builtin_names

    session = repl.session
    action, _, name = arg.partition(" ")
    name = name.strip()
    if action == "allow" and name:
        try:
            session.grant_needs(name)
        except ValueError as e:
            _fail(repl, str(e))
            return
        _ok(repl, f"{name} can now do what it needs [muted](remembered until it changes)[/]")
        return
    if action in ("on", "off") and name:
        names = [n for n in session.config.extensions.enabled if n != name]
        if action == "on":
            names.append(name)
        session.set_extensions(names)
        if action == "on" and name not in [e.name for e in session.extensions]:
            error = next((e.error for e in session.extension_errors if e.name == name), "not loaded")
            _fail(repl, f"{name}: {error}")
            return
        _ok(
            repl,
            f"{name} turned {action} for this session [muted]· the next request rebuilds the "
            f"prompt cache once. To keep it, list it under \\[extensions] enabled in config.toml[/]",
        )
        return
    if arg:
        _fail(repl, "usage: /extensions [on|off|allow name]")
        return
    table = _grid()
    for ext in session.extensions:
        cost = session.extension_tokens(ext)
        what = ", ".join(t.name for t in ext.tools) or "no tools"
        needs = ""
        if ext.needs:
            state = (
                "[subtle]approved[/]"
                if ext.granted
                else f"[warn]not approved: /extensions allow {ext.name}[/]"
            )
            needs = f"  [muted]needs {', '.join(ext.needs)}[/] · {state}"
        table.add_row(
            f"  [bold default]{ext.name}[/]",
            f"{_short(ext.description or what, 56)}  [subtle]+{cost:,} tokens per request[/]{needs}",
        )
    for err in session.extension_errors:
        table.add_row(f"  [bold default]{err.name}[/]", f"[error]not loaded: {err.error}[/]")
    if session.extensions or session.extension_errors:
        repl.console.print(table)
    off = [n for n in builtin_names() if n not in session.config.extensions.enabled]
    if off:
        repl.console.print(f"  [muted]Built in, off: {', '.join(off)} · /extensions on <name>[/]")
    elif not session.extensions:
        repl.console.print("  [muted]No extensions. Add one at[/] ~/.tinyharness/extensions/<name>.py")


@command("/skills", "find and choose a skill", group="Tools & skills", usage="[search]")
async def skills(repl: Repl, arg: str) -> None:
    found = repl.session.skills.list()
    if not found:
        repl.console.print(
            "  [muted]No skills yet. Add one at[/] ~/.tinyharness/skills/<name>/SKILL.md "
            "[muted]or run[/] tinyharness --import-skills"
        )
        return
    chosen = await palette(
        "Choose a skill",
        [
            PaletteItem(skill.name, f"/{skill.name}", _short(skill.description), skill.description)
            for skill in found
        ],
        query=arg,
        mark_current=False,
    )
    if chosen:
        repl._draft = f"/{chosen} "
        repl.console.print(
            f"  [muted]Ready: add what you want [bold]/{chosen}[/] to do, then press Enter.[/]"
        )
