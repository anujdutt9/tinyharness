"""Stress the agent core: real sessions, tools and files, on a scripted provider that misbehaves.

The provider is a fake chat-completions server behind the real HTTP client. It breaks replies the
ways real ones do (see FAULTS), enforces a context window, and rejects a conversation that breaks
the wire rules (each tool call answered once, right after its message). Its "model" keeps no
memory: it finds its task in the conversation and its progress on disk, so a task lost in a
summary, a call run twice or a result misplaced shows as a failed run.

    uv run python scripts/evidence/stress.py --seeds 40 --out docs/evidence/stress.json

Every fault is transient and at most two land in a row, so every run should finish its work.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import logging
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HOME = tempfile.mkdtemp(prefix="stress-home-")
os.environ["HOME"] = os.environ["TINYHARNESS_HOME"] = HOME

import httpx  # noqa: E402

import tinyharness.llm.client as client_module  # noqa: E402
from tinyharness.config import Config  # noqa: E402
from tinyharness.llm.providers import Provider, load_catalog  # noqa: E402
from tinyharness.session import Session, SessionOptions  # noqa: E402

TASK = re.compile(r"\[\[TASK (\{.*?\})\]\]")
FAULTS = (
    "http_500", "http_429", "http_529", "html_502", "connect", "drop_start", "drop_text", "drop_call",
    "no_finish", "stream_busy", "empty", "blank_finish", "cut_call", "bad_json", "wrong_tool",
    "text_call", "odd_events", "surrogate", "runaway",
)  # fmt: skip
SHAPES = ("plain", "index0", "object_args", "no_index", "same_ids", "split_args")
OVERFLOWS = (  # llama.cpp, vLLM, xAI-like, a gateway that says nothing useful about the size
    "the request exceeds the available context size, try increasing it",
    "This model's maximum context length is {limit} tokens. However, you requested {used} tokens.",
    "This model's maximum prompt length is {limit} but the request contains {used} tokens.",
    "litellm.ContextWindowExceededError: input is too long",
)


def result(name: str, i: int) -> str:
    return f"{name} step {i} ok"


class Drops(httpx.AsyncByteStream):
    """A reply body that breaks off partway."""

    def __init__(self, parts: list[bytes]) -> None:
        self.parts = parts

    async def __aiter__(self):
        for part in self.parts:
            yield part
        raise httpx.ReadError("connection reset by peer")


class World:
    """The provider, its model, and the rules every request must follow."""

    def __init__(self, work: Path, seed: int, *, rate: float, limit: int, listed: bool) -> None:
        self.work, self.rng = work, random.Random(seed)
        self.rate, self.limit, self.listed = rate, limit, listed
        self.shape = self.rng.choice(SHAPES)
        self.overflow = self.rng.choice(OVERFLOWS)
        self.row = 0  # faults in a row
        self.counts: collections.Counter[str] = collections.Counter()
        self.violations: list[str] = []
        self.serial = 0
        self.sent: dict[str, list[str]] = {}  # each conversation's messages, as last sent
        self.asked: collections.Counter[str] = collections.Counter()  # agents asked for, by name
        self.started: collections.Counter[str] = collections.Counter()
        self.rewrites = 0

    # ---- wire rules

    def check(self, body: dict[str, Any]) -> None:
        waiting: list[str] = []
        for m in body["messages"]:
            if m["role"] == "tool":
                if m.get("tool_call_id") not in waiting:
                    self.violations.append("a tool result that answers no call")
                else:
                    waiting.remove(m["tool_call_id"])
                continue
            if waiting:
                self.violations.append("a tool call without its result")
                waiting = []
            if m["role"] == "assistant":
                calls = m.get("tool_calls") or []
                waiting = [c["id"] for c in calls]
                if len(set(waiting)) != len(waiting) or not all(waiting):
                    self.violations.append("tool calls with the same id, or none, in one message")
                for c in calls:
                    try:
                        json.loads(c["function"]["arguments"])
                    except ValueError:
                        self.violations.append("past call with arguments that aren't JSON")
                if not calls and not (m.get("content") or "").strip():
                    self.violations.append("an empty assistant message")
        if waiting:
            self.violations.append("a tool call without its result")
        if body.get("tools"):
            now = [json.dumps(m, sort_keys=True) for m in body["messages"]]
            before = self.sent.get(now[0] + now[1]) or []
            # The lead may start an agent again: the same opening, and rightly nothing after it.
            # More fresh starts than it asked for are a conversation that lost its history.
            if len(now) == 2 and (name := self.agent(body)):
                self.started[name] += len(before) != 2
                if self.started[name] <= self.asked[name]:
                    before = []
            self.rewrites += now[: len(before)] != before  # the provider's cache is lost from there on
            self.sent[now[0] + now[1]] = now

    # ---- the model

    def agent(self, body: dict[str, Any]) -> str:
        """The name in a delegated agent's own task, or "" for the lead."""
        found = [f for f in TASK.findall(str(body["messages"][1]["content"])) if "\\" not in f]
        names = [task["name"] for f in found if "kids" not in (task := json.loads(f))]
        return names[0] if names else ""

    def left(self, task: dict[str, Any]) -> list[int]:
        return [i for i in range(task["n"]) if not (self.work / f"{task['name']}-{i}.txt").exists()]

    def finished(self, task: dict[str, Any]) -> bool:
        if "kids" in task:
            return all(self.finished(kid) for kid in task["kids"])
        return not self.left(task)

    def decide(self, body: dict[str, Any]) -> tuple[str, list[tuple[str, dict[str, Any]]]]:
        text = "\n".join(m["content"] if isinstance(m.get("content"), str) else "" for m in body["messages"])
        found = TASK.findall(text)
        if not found:
            return "LOST: no task in the conversation", []
        # An agent that can't delegate also sees the lead's task, as context: its own is a plain one.
        delegates = any(t["function"]["name"] in ("Agent", "Team") for t in body["tools"])
        tasks = [json.loads(f) for f in found if "\\" not in f]
        task = next((t for t in tasks if delegates or "kids" not in t), None)
        if task is None:
            return "LOST: only the lead's task is in the conversation", []
        if self.finished(task):
            return f"FINISHED {task['name']}", []
        if "kids" in task:
            open_kids = [k for k in task["kids"] if not self.finished(k)]
            prompt = lambda k: "Do this task. " + mark(k)  # noqa: E731
            self.asked.update(k["name"] for k in open_kids)
            if task["how"] == "team" and len(open_kids) > 1:
                rows = [
                    {"id": k["name"], "title": k["name"], "prompt": prompt(k),
                     "depends_on": [d for d in k.get("after", []) if d in {o["name"] for o in open_kids}]}
                    for k in open_kids
                ]  # fmt: skip
                return "Starting a team.", [("Team", {"goal": "all files", "tasks": rows})]
            return "Delegating.", [
                ("Agent", {"prompt": prompt(k), "description": k["name"]}) for k in open_kids
            ]
        todo = self.left(task)[: self.rng.choice((1, 1, 2, 3))]
        filler = "detail " * task.get("bulk", 0)
        calls: list[tuple[str, dict[str, Any]]] = [
            ("Write", {"path": f"{task['name']}-{i}.txt", "content": f"{result(task['name'], i)}\n{filler}"})
            for i in todo
        ]
        if todo[0] and self.rng.random() < 0.5:
            calls.insert(0, ("Read", {"path": f"{task['name']}-{todo[0] - 1}.txt"}))
        return "Working.", calls

    # ---- replies

    def events(self, text: str, calls: list[tuple[str, dict[str, Any]]], finish: str = "") -> list[Any]:
        out: list[Any] = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": text}}]}]
        for i, (name, args) in enumerate(calls):
            self.serial += 1
            dumped = json.dumps(args)
            call: dict[str, Any] = {"index": i, "id": f"call_{self.serial}", "type": "function"}
            if self.shape == "index0":
                call["index"] = 0
            elif self.shape == "no_index":
                del call["index"]
            elif self.shape == "same_ids":
                call["id"] = "call_0"
            if self.shape == "split_args":
                half = len(dumped) // 2
                out.append(delta({**call, "function": {"name": name, "arguments": dumped[:half]}}))
                out.append(delta({"index": i, "function": {"arguments": dumped[half:]}}))
            else:
                arguments = args if self.shape == "object_args" else dumped
                out.append(delta({**call, "function": {"name": name, "arguments": arguments}}))
        out.append(
            {
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": finish or ("tool_calls" if calls else "stop")}
                ]
            }
        )
        return out

    def reply(self, request: httpx.Request) -> httpx.Response:
        if not request.url.path.endswith("/chat/completions"):
            row = {"id": "m", **({"context_length": self.limit} if self.listed else {})}
            return (
                httpx.Response(200, json={"data": [row]})
                if request.url.path.endswith("models")
                else httpx.Response(404)
            )
        body = json.loads(request.content)
        self.counts["requests"] += 1
        self.check(body)
        used = len(request.content) // 4
        if used > self.limit:
            self.counts["overflow"] += 1
            message = self.overflow.format(limit=self.limit, used=used)
            return httpx.Response(400, json={"error": {"message": message}})
        summary = not body.get("tools")
        fault = ""
        if self.row < 2 and self.rng.random() < self.rate:
            fault = self.rng.choice(FAULTS)
        self.row = self.row + 1 if fault else 0
        if fault:
            self.counts[fault] += 1
        if (broken := self.broken(fault)) is not None:
            return broken
        if summary:
            text = body["messages"][-1]["content"] if isinstance(body["messages"][-1]["content"], str) else ""
            found = list(dict.fromkeys(f for f in TASK.findall(text) if "\\" not in f))
            self.counts["summaries"] += 1
            if not found:
                self.counts["summary_without_task"] += 1
            text, calls = "Goal: " + " ".join(f"[[TASK {f}]]" for f in found) + " Carry on.", []
        else:
            text, calls = self.decide(body)
        return self.send(fault, text, calls)

    def broken(self, fault: str) -> httpx.Response | None:
        """Faults that need no reply from the model."""
        if fault in ("http_500", "http_529"):
            return httpx.Response(int(fault[-3:]), json={"error": {"message": "Internal server error"}})
        if fault == "http_429":
            return httpx.Response(
                429, headers={"retry-after": "0"}, json={"error": {"message": "Rate limit"}}
            )
        if fault == "html_502":
            return httpx.Response(502, text="<html><body>Bad gateway</body></html>")
        if fault == "connect":
            raise httpx.ConnectError("connection refused")
        if fault == "drop_start":
            return httpx.Response(200, stream=Drops([]))
        if fault == "stream_busy":
            return sse([{"error": {"message": "Provider overloaded", "code": 503}}])
        if fault == "empty":
            return sse([{"choices": [{"delta": {}, "finish_reason": "stop"}]}])
        if fault == "blank_finish":
            return sse([{"choices": [{"delta": {"content": "\n"}, "finish_reason": "tool_calls"}]}])
        if fault == "runaway":
            return sse([{"choices": [{"delta": {"content": "again and again and "}}]}] * 1500)
        return None

    def send(self, fault: str, text: str, calls: list[tuple[str, dict[str, Any]]]) -> httpx.Response:
        events = self.events(text, calls)
        if fault in ("drop_text", "drop_call"):
            keep = events[:1] if fault == "drop_text" else events[:-1]
            return httpx.Response(200, stream=Drops([line(e) for e in keep]))
        if fault == "no_finish":
            return httpx.Response(200, content=b"".join(line(e) for e in events[:-1]))
        if fault == "cut_call":
            return sse(self.events(text, calls, finish="length"))
        if fault == "bad_json" and calls:
            name = calls[0][0]
            call = {"index": 0, "id": "bad", "function": {"name": name, "arguments": '{"path": "x", "conte'}}
            return sse([delta(call), {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}])
        if fault == "wrong_tool":
            return sse(self.events("", [("file_writer", {"file": "x"})]))
        if fault == "text_call" and calls:
            written = "\n".join(
                f"<tool_call>{json.dumps({'name': n, 'arguments': a})}</tool_call>" for n, a in calls
            )
            return sse(self.events(written, []))
        if fault == "odd_events":
            odd: list[Any] = [None, [], "ping", {"choices": None}, {"choices": []}, {"choices": [{"delta": None}]},
                              {"choices": [None]}, {"usage": None}, {"choices": [{"delta": {"tool_calls": [None]}}]}]  # fmt: skip
            return sse([*odd, *events])
        if fault == "surrogate":
            events[0]["choices"][0]["delta"]["content"] = text + " \ud83d"
        return sse(events)


def delta(call: dict[str, Any]) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}


def line(event: Any) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode()


def sse(events: list[Any]) -> httpx.Response:
    return httpx.Response(200, content=b"".join(map(line, events)) + b"data: [DONE]\n\n")


def mark(task: dict[str, Any]) -> str:
    return f"[[TASK {json.dumps(task)}]]"


def worker(name: str, n: int, bulk: int = 0, **more: Any) -> dict[str, Any]:
    return {"name": name, "n": n, "bulk": bulk, **more}


def workers(count: int, n: int, bulk: int = 0) -> list[dict[str, Any]]:
    return [worker(f"w{i}", n, bulk) for i in range(count)]


# name -> (task, the model's real window)
SCENARIOS: dict[str, tuple[dict[str, Any], int]] = {
    "single, short": (worker("a", 3), 100_000),
    "single, long": (worker("a", 120, 60), 100_000),
    "single, long, 24k window": (worker("a", 100, 300), 24_000),
    "one subagent": ({"name": "lead", "how": "agent", "kids": workers(1, 6)}, 100_000),
    "8 parallel agents": ({"name": "lead", "how": "agent", "kids": workers(8, 5)}, 100_000),
    "4 long agents, 24k window": ({"name": "lead", "how": "agent", "kids": workers(4, 40, 300)}, 24_000),
    "team with dependencies": (
        {"name": "lead", "how": "team", "kids": [
            *workers(4, 4), worker("join", 3, after=["w0", "w1", "w2", "w3"]), worker("last", 2, after=["join"])]},
        100_000),
    "swarm of 20": ({"name": "lead", "how": "team", "kids": workers(20, 3)}, 100_000),
}  # fmt: skip


def open_session(work: Path, world: World, resume: str | None = None) -> Session:
    config = Config(
        provider="gw", model="gw:m", working_dir=work, prompt_suggestions=False, tool_calls="native",
        providers={**load_catalog(), "gw": Provider(name="gw", base_url="http://stress.test/v1")},
        permission_mode="bypassPermissions", extensions={"enabled": ["agents"]},
    )  # fmt: skip
    session = Session(SessionOptions(resume=resume, working_dir=work), config=config)
    session.llm.transport = httpx.MockTransport(world.reply)
    return session


async def one(name: str, seed: int, *, rate: float, cancel: bool, listed: bool) -> dict[str, Any]:
    task, limit = SCENARIOS[name]
    work = Path(tempfile.mkdtemp(prefix="stress-work-"))
    world = World(work, seed, rate=rate, limit=limit, listed=listed)
    row: dict[str, Any] = {"scenario": name, "seed": seed, "shape": world.shape, "ok": False, "error": ""}
    started, last, compacted = time.monotonic(), "", 0
    session = open_session(work, world)

    async def turn(prompt: str) -> str:
        nonlocal last, compacted
        pieces: list[str] = []
        async for event in session.run(prompt):
            kind = type(event).__name__
            compacted += kind == "Compacted"
            if kind == "AssistantText":
                pieces.append(event.text)  # type: ignore[attr-defined]
        last = "".join(pieces)[-60:]
        return last

    try:
        if cancel:  # Ctrl+C at arbitrary moments, then resumed from disk each time
            for _ in range(3):
                running = asyncio.create_task(turn("Do this task. " + mark(task)))
                await asyncio.sleep(world.rng.uniform(0.005, 0.25))
                running.cancel()
                try:
                    await running
                except asyncio.CancelledError:
                    row["cancelled"] = row.get("cancelled", 0) + 1
                await session.aclose()
                session = open_session(work, world, resume="latest")
        await asyncio.wait_for(turn("Do this task. " + mark(task)), 120)
        first = world.finished(task)
        if not first:
            row["ended"] = [
                f"{m.role}: {(m.content or '')[:300]} {[c.arguments[:120] for c in m.tool_calls]}"
                for m in session.history.messages[-4:]
            ]
        # The session must still work after all that.
        await asyncio.wait_for(turn("Is it finished? " + mark(task)), 60)
        row["ok"] = first and "FINISHED" in last
        if not row["ok"]:
            row["error"] = f"files {'done' if first else 'missing'}; ended with {last!r}"
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {str(e)[:220]}"
    finally:
        leaked = [
            t for t in asyncio.all_tasks() if t is not asyncio.current_task() and "run_subagent" in repr(t)
        ]
        row["leaked"] = len(leaked)
        await session.aclose()
    wrong = [
        p.name for p in work.glob("*-*.txt")
        if p.read_text().split("\n")[0] != result(*(lambda n, i: (n, int(i)))(*p.stem.rsplit("-", 1)))
    ]  # fmt: skip
    row.update(
        violations=dict(collections.Counter(world.violations)), wrong_files=len(wrong), compactions=compacted,
        rewrites=world.rewrites, requests=world.counts["requests"], overflows=world.counts["overflow"], summaries=world.counts["summaries"],
        summary_without_task=world.counts["summary_without_task"],
        faults={k: v for k, v in world.counts.items() if k in FAULTS},
        seconds=round(time.monotonic() - started, 2),
    )  # fmt: skip
    if compacted == 0 and limit >= 100_000 and world.rewrites:
        row["violations"] = {
            **row["violations"],
            "earlier messages changed without compaction": world.rewrites,
        }
    row["ok"] = bool(row["ok"] and not row["violations"] and not wrong and not leaked)
    return row


async def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--rate", type=float, default=0.2, help="share of replies that are broken")
    parser.add_argument("--only", default="")
    parser.add_argument("--no-cancel", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    client_module.retry_delay = lambda *_: 0.0  # the waits are tested elsewhere
    try:
        import tinyharness.agent.loop as loop_module

        loop_module.retry_delay = lambda *_: 0.0  # type: ignore[attr-defined]
    except ImportError:
        pass
    rows = []
    for name in SCENARIOS:
        if args.only not in name:
            continue
        for seed in range(args.first, args.first + args.seeds):
            cancel = not args.no_cancel and seed % 4 == 3
            rows.append(await one(name, seed, rate=args.rate, cancel=cancel, listed=seed % 2 == 0))
        mine = [r for r in rows if r["scenario"] == name]
        good = sum(r["ok"] for r in mine)
        faults = sum(sum(r["faults"].values()) for r in mine)
        print(f"{name:28} {good:3}/{len(mine)} runs ok · {sum(r['requests'] for r in mine):6} requests · "
              f"{faults:5} faults · {sum(r['summaries'] for r in mine):4} summaries · "
              f"{sum(r['overflows'] for r in mine):4} overflows", flush=True)  # fmt: skip
    errors = collections.Counter(re.sub(r"\d+", "N", r["error"])[:150] for r in rows if r["error"])
    for error, n in errors.most_common(15):
        print(f"  {n:4} × {error}")
    for v, n in sum(
        (collections.Counter(r["violations"]) for r in rows), collections.Counter()
    ).most_common():
        print(f"  {n:4} × VIOLATION {v}")
    if args.out:
        args.out.write_text(
            json.dumps({"rate": args.rate, "seeds": args.seeds, "runs": rows}, indent=1) + "\n"
        )
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
