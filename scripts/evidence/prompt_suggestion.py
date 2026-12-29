"""Check one GPT-6 Luna turn and its background suggestion in Langfuse."""

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx
from langfuse import observations

from tinyharness import Session, SessionOptions
from tinyharness.config import load_config, read_tracing


async def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = read_tracing()
    if not cfg.endpoint.endswith("/api/public/otel/v1/traces"):
        parser.error("Connect Langfuse before running")
    key = load_config().providers["openrouter"].api_key
    if not key:
        parser.error("Configure OpenRouter before running")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        project = root / "project"
        project.mkdir()
        home = root / "settings"
        home.mkdir()
        config = home / "config.toml"
        config.write_text('tool_calls = "native"\n')
        env = {
            "PATH": os.environ["PATH"],
            "TINYHARNESS_HOME": str(home),
            "OPENROUTER_API_KEY": key,
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": cfg.endpoint,
            "OTEL_EXPORTER_OTLP_TRACES_HEADERS": ",".join(f"{k}={v}" for k, v in cfg.headers.items()),
            "TH_TASK": "PR1 suggestion check",
        }
        with patch.dict(os.environ, env, clear=True):
            opts = SessionOptions(
                config_path=config, working_dir=project, model="openrouter:openai/gpt-6-luna"
            )
            async with Session(opts) as session:
                async for _ in session.run("Explain why tests should cover edge cases in one sentence."):
                    pass
                await session.suggest_next()
                local = [json.loads(line) for line in Path(session.transcript.path).read_text().splitlines()]
    starts = [r for r in local if r["event"] == "turn_start"]
    name = "tinyharness.prompt_suggestion"
    report = []
    with httpx.Client(
        base_url=cfg.endpoint.removesuffix("otel/v1/traces"), headers=cfg.headers, timeout=30
    ) as client:
        for start in starts:
            suggestion = start.get("kind") == "suggestion"
            trace_id = start["otel_trace_id"]
            spans = observations(client, trace_id, 3)
            [root_span] = [r for r in spans if not r["parentObservationId"]]
            [generation] = [r for r in spans if r["type"] == "GENERATION"]
            usage = next(r for r in local if r["event"] == "usage" and r["turn"] == start["turn"])
            stored = generation["usageDetails"]["total"]
            checks = {
                "root name": root_span["name"]
                == (name if suggestion else "invoke_agent PR1 suggestion check"),
                "session": all(s["sessionId"] == start["session"] for s in spans),
                "filter": all(
                    s["metadata"].get("attributes.tinyharness.background") is (True if suggestion else None)
                    for s in spans
                ),
                "tokens": stored == sum(usage.get(k, 0) for k in ("input", "cached", "output")),
                "cost": generation["metadata"].get("attributes.gen_ai.usage.cost") == usage["cost"],
            }
            report.append(
                {
                    "trace_id": trace_id,
                    "name": root_span["name"],
                    "spans": len(spans),
                    "tokens": stored,
                    "cost_usd": usage["cost"],
                    "checks": checks,
                }
            )
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return int(len(report) != 2 or not all(all(r["checks"].values()) for r in report))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run()))
