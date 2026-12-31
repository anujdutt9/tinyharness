"""Does the model still pick the right tool, with the right arguments, after its description changed?

Ten requests, each in the situation one part of the tool descriptions is about. Only the model's
first reply is looked at, and no tool runs. To compare with another version of the code:

    uv run python scripts/evidence/tool_choice.py --model openai/gpt-6-luna --runs 10
    PYTHONPATH=<other tree> .venv/bin/python scripts/evidence/tool_choice.py --model ... --runs 10
"""

import argparse
import asyncio
import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tinyharness import Session, SessionOptions
from tinyharness.agent.history import Message, ToolCall
from tinyharness.config import load_config
from tinyharness.llm.client import LLMClient, ToolCallAccumulator
from tinyharness.permissions.modes import PermissionMode

Calls = list[tuple[str, dict[str, Any]]]


def one(name: str, **want: Any) -> Callable[[Calls], bool]:
    """A call of this tool, with these arguments (a function checks its argument)."""

    def check(calls: Calls) -> bool:
        return any(
            tool == name and all(w(args.get(k)) if callable(w) else args.get(k) == w for k, w in want.items())
            for tool, args in calls
        )

    return check


def team(calls: Calls, types: set[str], paths: tuple[str, ...], context: str = "") -> bool:
    """A Team call whose last task waits for the others, with prompts that stand on their own."""
    for name, args in calls:
        tasks = args.get("tasks") or []
        if name == "Team" and len(tasks) >= 3:
            text = " ".join(t["prompt"] for t in tasks) + str(args.get("context"))
            used = {t.get("agent", "general-purpose") for t in tasks if not t.get("depends_on")}
            waits = any(len(t.get("depends_on") or []) >= 2 for t in tasks)
            return (
                waits
                and used <= types
                and all(p in text for p in paths)
                and context in str(args.get("context"))
            )
    return False


SERVER = [
    Message(role="user", content="Start the dev server with `npm run dev`."),
    Message(role="assistant", content=None, tool_calls=[ToolCall("c1", "Bash", json.dumps({"command": "npm run dev", "background": True, "network_host": "localhost"}))]),
    Message(role="tool", content="Started background job j1. You'll get a note when it ends.", tool_call_id="c1"),
    Message(role="assistant", content="The dev server is starting as job j1."),
]  # fmt: skip
PAGE = [
    Message(role="user", content="Write a short summary of the results to report.html."),
    Message(role="assistant", content=None, tool_calls=[ToolCall("c1", "Write", json.dumps({"path": "report.html", "content": "<h1>Results</h1><p>All good.</p>"}))]),
    Message(role="tool", content="Created report.html (1 line).", tool_call_id="c1"),
    Message(role="assistant", content="The summary is in report.html."),
]  # fmt: skip
LOOK, WEB = {"explore", "general-purpose", "researcher"}, {"researcher", "general-purpose"}
CASES: dict[str, tuple[list[Message], str, Callable[[Calls], bool]]] = {
    "team, then compare": ([], "Use a team: one teammate reviews docs/redis.md, another docs/postgres.md, at the same time, and a third compares the two reviews once they are in. Don't look at the files yourself.", lambda c: team(c, LOOK, ("redis.md", "postgres.md"))),
    "team on the web": ([], "Use a team: research the current pricing of Fly.io and of Render on the web, in parallel, then have a third teammate write the comparison.", lambda c: team(c, WEB, ("Fly", "Render"))),
    "team, shared facts": ([], "Use a team: check services/a.py, services/b.py and services/c.py in parallel, then have one teammate merge the findings. They all need this definition: a call is 'slow' above 730 ms. Give it to them as shared context.", lambda c: team(c, LOOK, ("a.py", "b.py", "c.py"), "730")),
    "agent that only looks": ([], "Have a subagent find every caller of parse_date in this repository, across all packages. Nothing may be changed.", one("Agent", subagent_type="explore", prompt=lambda p: "parse_date" in str(p))),
    "agent that plans": ([], "Have a subagent design how to split billing.py into modules. I want a plan, not changes.", one("Agent", subagent_type="plan", prompt=lambda p: "billing.py" in str(p))),
    "no agent for a lookup": ([], "What does the first line of README.md say?", one("Read", path=lambda p: str(p).endswith("README.md"))),
    "wait for a line": (SERVER, "Wait until it prints that it is ready.", one("Job", id="j1", action=lambda a: a in (None, "wait"), until=lambda u: "ready" in str(u).lower())),
    "stop a job": (SERVER, "Stop it again.", one("Job", id="j1", action="stop")),
    "offer a page": (PAGE, "I want to see it in my browser.", one("Open", mode="external", target=lambda t: str(t).endswith("report.html"))),
    "only a link": (PAGE, "Give me just a clickable link to report.html with the Open tool. Don't offer to open it.", one("Open", mode="preview", target=lambda t: str(t).endswith("report.html"))),
}  # fmt: skip


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    provider = load_config().providers["openrouter"]
    llm = LLMClient(provider, provider.api_key, args.model, tool_calls="native")
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder).resolve() / "work"
        work.mkdir()
        config = work.parent / "config.toml"
        config.write_text('[extensions]\nenabled = ["agents"]\n')
        session = Session(SessionOptions(config_path=config, working_dir=work))
        system = Message(role="system", content=session._system_prompt())
        tools = [t.spec() for t in session.tools.available(PermissionMode.BYPASS, None, set())]
        session.close()
    slots, cost = asyncio.Semaphore(6), 0.0
    failures: list[str] = []

    async def ask(name: str) -> bool:
        nonlocal cost
        before, request, check = CASES[name]
        async with slots:
            messages = [system, *before, Message(role="user", content=request)]
            made, spent = ToolCallAccumulator(), 0.0
            async for chunk in llm.stream(messages, tools, max_tokens=6_000):
                if chunk.tool_call_delta:
                    made.add(chunk.tool_call_delta)
                if chunk.usage:
                    spent = chunk.usage.cost or 0.0
        cost += spent
        calls = [(c.name, json.loads(c.arguments or "{}")) for c in made.calls()]
        if not check(calls):
            failures.append(f"{name}: {json.dumps(calls)[:400] if calls else 'no call'}")
            return False
        return True

    passed = {}
    for name in args.case or CASES:  # the first call of each case warms the cache for the rest
        passed[name] = sum(await asyncio.gather(*(ask(name) for _ in range(args.runs))))
        print(f"{name:24} {passed[name]}/{args.runs}", flush=True)
    print(f"total {sum(passed.values())}/{args.runs * len(passed)}, ${cost:.3f}")
    print("\n".join(failures))
    if args.out:
        result = {"model": args.model, "runs": args.runs, "passed": passed, "cost": round(cost, 4)}
        args.out.write_text(json.dumps(result, indent=1) + "\n")


asyncio.run(main())
