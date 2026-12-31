"""What prompt caching saves, from the provider's own token counts and bill.

Two sessions in a row on the same project, with the real system prompt and tools: three turns,
then a new session's first turn (another scratch folder), then a teammate's first turn (the same
system prompt, another task). Each run starts from a prefix nothing has cached before.

    uv run python scripts/evidence/caching.py --model openai/gpt-6-luna --out caching-luna.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import uuid
from pathlib import Path

from tinyharness.agent.history import Message
from tinyharness.agent.prompts import build_system_prompt
from tinyharness.config import load_config
from tinyharness.llm.client import LLMClient
from tinyharness.tools.registry import default_registry


async def ask(llm: LLMClient, messages: list[Message], tools: list) -> tuple[str, dict]:
    text, usage = "", None
    async for chunk in llm.stream(messages, tools, max_tokens=400):
        text += chunk.text
        usage = chunk.usage or usage
    assert usage is not None
    row = {"input": usage.input + usage.cached, "cached": usage.cached, "written": usage.cache_write,
           "output": usage.output, "cost": usage.cost}  # fmt: skip
    return text, row


async def run(model: str, api: str) -> list[dict]:
    provider = load_config().providers["openrouter"]
    if api != provider.api:
        key = provider.api_key
        provider = provider.model_copy(update={"api": api, "extra_body": {}})
        provider.set_api_key(key, "copied")
    llm = LLMClient(provider, provider.api_key, model, tool_calls="native")
    tools = [t.spec() for t in default_registry().available("default")]
    project = Path(tempfile.mkdtemp())
    (project / "AGENTS.md").write_text(f"Project {uuid.uuid4().hex}.\n" + "Keep functions small.\n" * 20)

    def system(scratch: str) -> Message:
        prompt = build_system_prompt(
            project, Path(f"/tmp/{scratch}"), model_name=model, model_id=model, provider="OpenRouter"
        )
        return Message(role="system", content=f"Nonce {project.name}.\n{prompt}")

    rows = []
    talk = [system("one")]
    for i, question in enumerate(("Reply with the word one.", "Now two.", "Now three.")):
        talk.append(Message(role="user", content=question))
        text, row = await ask(llm, talk, tools)
        talk.append(Message(role="assistant", content=text or "ok"))
        rows.append({"step": f"turn {i + 1}", **row})
    for step, scratch, task in (("new session", "two", "Reply with the word four."),
                                ("teammate", "two", "Reply with the word five.")):  # fmt: skip
        _, row = await ask(llm, [system(scratch), Message(role="user", content=task)], tools)
        rows.append({"step": step, **row})
    return rows


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--api", default="chat", help="chat or responses (OpenRouter serves both)")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    runs = await asyncio.gather(*(run(args.model, args.api) for _ in range(args.runs)))
    for i, step in enumerate(r["step"] for r in runs[0]):
        print(
            f"{step:12}",
            *(
                f"in {r[i]['input']:6} cached {r[i]['cached']:6} written {r[i]['written']:6} ${r[i]['cost']:.6f} |"
                for r in runs
            ),
        )
    print("total $", *(round(sum(s["cost"] for s in r), 6) for r in runs))
    if args.out:
        args.out.write_text(json.dumps({"model": args.model, "api": args.api, "runs": runs}, indent=1) + "\n")


asyncio.run(main())
