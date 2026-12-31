"""Does `/effort none` stop a model from reasoning? Asks real models one question through
tinyharness's client, and counts the reasoning in the provider's raw reply.

    uv run python scripts/evidence/effort_none.py ollama:qwen3.5:9b --out result.json

`+messages` after a provider's name sends Anthropic's format there (OpenRouter takes both).
`--efforts default` leaves the level to tinyharness, as on an agent's turn.
To compare versions, put another checkout first on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

import tinyharness
from tinyharness.config import load_config
from tinyharness.llm.client import LLMClient
from tinyharness.llm.models import ModelDirectory
from tinyharness.llm.types import Message, ToolSpec

QUESTION = "A bat and a ball cost $1.10. The bat costs $1 more than the ball. What does the ball cost?"
NOTE = ToolSpec(
    name="Note",
    description="Save a note. Not needed to answer a question.",
    parameters={"type": "object", "properties": {"text": {"type": "string"}}},
)
LIMIT = 2000  # output tokens: room to think and still answer


class Recorder(httpx.AsyncBaseTransport):
    """Keeps what was sent and the raw reply, so the count doesn't rest on tinyharness's parsing."""

    def __init__(self) -> None:
        self.inner = httpx.AsyncHTTPTransport()
        self.calls: list[dict[str, Any]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.inner.handle_async_request(request)
        body = await response.aread()
        if request.method == "POST" and b'"messages"' in request.content:
            sent = json.loads(request.content)
            self.calls.append(
                {
                    "sent": {
                        k: sent[k]
                        for k in ("reasoning_effort", "reasoning", "thinking", "output_config")
                        if k in sent
                    },
                    "status": response.status_code,
                    "reasoning_characters": reasoning_characters(body.decode(errors="replace")),
                }
            )
        headers = [(k, v) for k, v in response.headers.raw if k.lower() != b"content-encoding"]
        return httpx.Response(response.status_code, headers=headers, content=body)


def reasoning_characters(body: str) -> int:
    count = 0
    for line in body.splitlines():
        if not line.startswith("data: {"):
            continue
        event = json.loads(line[6:])
        delta = (event.get("choices") or [{}])[0].get("delta") or event.get("delta") or {}
        count += len(delta.get("reasoning") or delta.get("reasoning_content") or delta.get("thinking") or "")
    return count


async def ask(ref: str, efforts: list[str]) -> list[dict[str, Any]]:
    name, _, model = ref.partition(":")
    provider = load_config().providers[name.removesuffix("+messages")]
    key = provider.api_key
    if name.endswith("+messages"):
        provider = provider.model_copy(update={"api": "anthropic", "extra_body": {}})
    recorder = Recorder()
    llm = LLMClient(
        provider, key, model, retries=1, transport=recorder, models=ModelDirectory(Path(tempfile.mkdtemp()))
    )
    llm.show_reasoning = True
    await llm.list_models()
    rows = []
    for effort in efforts:
        recorder.calls.clear()
        llm.effort = None if effort == "default" else effort  # type: ignore[assignment]
        start, text, error = time.monotonic(), "", ""
        try:
            async with asyncio.timeout(100):
                async for chunk in llm.stream(
                    [Message(role="user", content=QUESTION)], [NOTE], max_tokens=LIMIT
                ):
                    text += chunk.text
        except Exception as e:
            error = type(e).__name__
        rows.append(
            {
                "model": ref,
                "effort": effort,
                "seconds": round(time.monotonic() - start, 1),
                "right": "05" in text or "5 cents" in text,
                "error": error,
                "calls": list(recorder.calls),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    return rows


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--efforts", default="none,high")
    parser.add_argument("--label", default="this version")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    found = await asyncio.gather(*(ask(ref, args.efforts.split(",")) for ref in args.models))
    if args.out:
        old = json.loads(args.out.read_text()) if args.out.exists() else []
        new = [{"version": args.label, **row} for rows in found for row in rows]
        args.out.write_text(json.dumps(old + new, indent=1) + "\n")


if __name__ == "__main__":
    print(f"tinyharness {Path(tinyharness.__file__).parent.parent.name}", flush=True)
    asyncio.run(main())
