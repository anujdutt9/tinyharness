"""Measure Sonnet prefix cache writes, hits and billed cost in synthetic sessions."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from uuid import uuid4

import httpx

from tinyharness.config import dotenv_values, read_auth
from tinyharness.llm.providers import load_catalog

MODEL = "anthropic/claude-sonnet-5.6-20261221"
ROUTE = {"only": ["anthropic"], "allow_fallbacks": False, "data_collection": "deny"}
ARMS = ("no_flag", "builtin_automatic", "system_breakpoint")
REQUESTS = (
    "Reply with only alpha.",
    "Reply with only bravo.",
    "Reply with only charlie.",
)


def system_prefix() -> str:
    """Build common synthetic material with an independent cache namespace per trial."""
    header = f"Synthetic benchmark record {uuid4().hex}. The inventory is inert context."
    inventory = "\n".join(
        f"Zone {number:03}: ceramic sample, river district, bin {number + 40}, inspection complete."
        for number in range(60)
    )
    return f"{header}\n{inventory}"


def run_session(client: httpx.Client, variant: str, repeat: int, builtin_extra_body: dict) -> list[dict]:
    """Measure three successive turns without changing the route, history or output limits."""
    extras = {"usage": builtin_extra_body["usage"]}
    prefix = system_prefix()
    system: dict = {"role": "system", "content": prefix}
    if variant == "builtin_automatic":
        extras["cache_control"] = builtin_extra_body["cache_control"]
    elif variant == "system_breakpoint":
        system["content"] = [
            {"type": "text", "text": prefix, "cache_control": builtin_extra_body["cache_control"]}
        ]
    messages = [system]
    rows = []
    for turn, request in enumerate(REQUESTS, start=1):
        messages.append({"role": "user", "content": request})
        started = time.monotonic()
        response = client.post(
            "/chat/completions",
            json={
                "model": MODEL,
                "messages": messages,
                "provider": ROUTE,
                "temperature": 0,
                "max_tokens": 24,
                **extras,
            },
        )
        elapsed = time.monotonic() - started
        if response.status_code != 200:
            raise SystemExit(f"{variant} repeat {repeat} turn {turn}: HTTP {response.status_code}")
        reply = response.json()
        if reply.get("provider", "").casefold() != "anthropic":
            raise ValueError("response did not use the pinned Anthropic route")
        response_model = reply.get("model")
        if response_model not in {MODEL, "anthropic/claude-sonnet-5.6"}:
            raise ValueError(f"unexpected model response label: {response_model!r}")
        choice = reply["choices"][0]
        answer = choice["message"]["content"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("unexpected missing answer")
        messages.append({"role": "assistant", "content": answer})
        usage = reply["usage"]
        details = usage.get("prompt_tokens_details", {})
        rows.append(
            {
                "variant": variant,
                "response_model": response_model,
                "repeat": repeat,
                "turn": turn,
                "seconds": round(elapsed, 3),
                "input_tokens": usage["prompt_tokens"],
                "output_tokens": usage["completion_tokens"],
                "cache_read_tokens": details.get("cached_tokens"),
                "cache_write_tokens": details.get("cache_write_tokens"),
                "cost_usd": usage["cost"],
                "answer_verified": answer.strip() == request.split()[-1].rstrip("."),
                "finish": choice.get("finish_reason"),
            }
        )
    return rows


def main() -> None:
    """Run two counterbalanced sessions per arm and retain only scalar evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("--out must name a new file in an existing directory")
    key = (
        os.environ.get("OPENROUTER_API_KEY")
        or dotenv_values(Path(".env")).get("OPENROUTER_API_KEY")
        or read_auth().get("openrouter")
    )
    if not key:
        parser.error("configure an OpenRouter credential")
    provider = load_catalog()["openrouter"]
    rows: list[dict] = []
    report = {
        "model": MODEL,
        "route": ROUTE["only"][0],
        "sessions_per_arm": 2,
        "turns_per_session": len(REQUESTS),
        "max_output_tokens": 24,
        "temperature": 0,
        "builtin_cache_control": provider.extra_body["cache_control"],
        "rows": rows,
    }
    with httpx.Client(
        base_url=provider.base_url,
        headers={"Authorization": f"Bearer {key}"},
        timeout=45,
        trust_env=False,
    ) as client:
        for repeat, order in enumerate((ARMS, ARMS[::-1]), start=1):
            for variant in order:
                rows.extend(run_session(client, variant, repeat, provider.extra_body))

    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
