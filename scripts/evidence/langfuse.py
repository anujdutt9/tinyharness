"""Check stored Langfuse observations against a real CLI run in an isolated project.

Uses the saved Langfuse connection and OpenRouter. Costs money. Writes counts, not content.
"""

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx

from tinyharness.config import load_config, read_tracing

TASK = "Use Glob exactly once with pattern test_*.py. Then answer with the count only. Marker: violet-fern."
SOURCE = Path(__file__).resolve().parents[2]
MODES = ("metadata", "conversation", "full")


def observations(client: httpx.Client, trace: str, count: int, *, initial_delay: int = 8) -> list[dict]:
    """Allow for asynchronous ingestion."""
    items = []
    for delay in (initial_delay, 12, 16, 20, 24, 30, 30, 30):
        time.sleep(delay)
        response = client.get(
            "v2/observations",
            params={"traceId": trace, "fields": "core,basic,io,model,usage,metadata", "limit": 100},
        )
        if response.status_code == 429:
            wait = response.headers.get("Retry-After", "")
            time.sleep(int(wait) if wait.isdigit() else 60)
            continue
        response.raise_for_status()
        items = response.json()["data"]
        if len(items) >= count:
            return items
    raise RuntimeError(f"Only {len(items)} of {count} observations arrived for {trace}")


def private_file(path, flags):
    return os.open(path, flags, 0o600)


def run(
    source: Path,
    mode: str,
    model: str,
    client: httpx.Client,
    env: dict[str, str],
    *,
    canary: bool = False,
    saved_connection: tuple[str, dict[str, str]] | None = None,
) -> dict:
    """Compare the stored span roles, contents and usage with the local log."""
    with tempfile.TemporaryDirectory(prefix="th-observe-") as folder:
        root = Path(folder).resolve()
        work = root / "work"
        work.mkdir()
        for name in ("test_orchid.py", "test_cedar.py", "ignore.py"):
            (work / name).write_text("pass\n")
        sample = "sk-or-v1-" + secrets.token_hex(32) if canary else ""
        prompt = TASK + (f" Synthetic redaction test: {sample}" if sample else "")
        command = [sys.executable, "-m", "tinyharness", "-p", prompt, "--model", "openrouter:" + model]
        child_env = {
            **env,
            "PYTHONPATH": str(source),
            "TINYHARNESS_HOME": str(root / "home"),
            "HOME": str(root),
        }
        if saved_connection is not None:
            endpoint, headers = saved_connection
            child_env.pop("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
            child_env.pop("OTEL_EXPORTER_OTLP_TRACES_HEADERS")
            auth = root / "home" / "auth.json"
            auth.parent.mkdir()
            with open(auth, "x", opener=private_file) as f:
                json.dump({"tracing": {"endpoint": endpoint, "headers": headers, "content": "metadata"}}, f)
            changed = subprocess.run(
                [sys.executable, "-m", "tinyharness", "trace", "content", mode],
                cwd=work,
                env=child_env,
                capture_output=True,
                timeout=20,
            )
            if changed.returncode:
                raise RuntimeError("Could not update isolated saved connection")
        elif mode != "before":
            command.extend(["--trace-content", mode])
        done = subprocess.run(
            command,
            cwd=work,
            env=child_env,
            capture_output=True,
            timeout=120,
        )
        if done.returncode:
            raise RuntimeError(f"CLI exited {done.returncode}. Check the selected provider and connection.")
        [log] = (root / "home").glob("projects/*/sessions/*.jsonl")
        records = [json.loads(line) for line in log.read_text().splitlines()]
    trace = next(r["otel_trace_id"] for r in records if r.get("otel_trace_id"))
    print(mode, trace, flush=True)
    counts = Counter(r["event"] for r in records)
    rows = observations(
        client,
        trace,
        sum(
            counts[k]
            for k in (
                "turn_start",
                "model_call_start",
                "model_attempt_start",
                "tool_start",
                "permission_start",
            )
        ),
    )
    [agent] = [r for r in rows if not r["parentObservationId"]]
    tools = [r for r in rows if r["type"] == "TOOL"]
    chats = [r for r in rows if r["type"] == "GENERATION"]
    perms = [r for r in rows if "permission" in r["name"]]
    attempts = [r for r in rows if "attempt" in r["name"]]
    answer = next(r.get("text", "") for r in reversed(records) if r["event"] == "assistant").strip()
    raw = json.dumps(rows)
    visible = mode in ("conversation", "full")
    full = mode == "full"
    usage = [r for r in records if r["event"] == "usage"]
    total = sum(r.get("input", 0) + r.get("cached", 0) + r.get("output", 0) for r in usage)

    def paired(items):
        return sum(bool(r.get("input")) and bool(r.get("output")) for r in items)

    stored_tokens = sum((r.get("usageDetails") or {}).get("total", 0) for r in rows)
    checks = {
        "usage matches": stored_tokens == total > 0,
        "only requested payloads": all(
            not (r.get("input") or r.get("output"))
            for r in rows
            if not ((full and r["type"] in {"TOOL", "GENERATION"}) or (visible and r == agent))
        ),
        "correct answer": answer == "2",
        "one Glob": len(tools) == counts["tool_start"] == 1 and tools[0]["name"] == "Glob",
        "permission separate": len(perms) == 1 and perms[0]["type"] != "TOOL",
        "attempts numbered": len(attempts) == counts["model_attempt_start"]
        and all(r["name"].endswith(" 1") for r in attempts),
        "parentage": all(r["parentObservationId"] in {c["id"] for c in chats} for r in attempts),
        "root input": ("violet-fern" in str(agent["input"])) == visible,
        "root output": (bool(agent["output"]) and answer in str(agent["output"])) == visible,
        "model io": len(chats) == len(usage) and paired(chats) == (len(chats) if full else 0),
        "tool io": paired(tools) == int(full),
        "input marker": ("violet-fern" in raw) == visible,
        "file names": ("test_orchid.py" in raw) == full,
        "masked": env["OPENROUTER_API_KEY"] not in raw
        and all(v not in raw for v in client.headers.get_list("Authorization")),
    }
    if sample:
        checks["synthetic key masked"] = sample not in raw and "REDACTED" in str(agent["input"])
    print({k: v for k, v in checks.items() if not v}, flush=True)
    return {
        "mode": mode,
        **({"configured_once": True} if saved_connection is not None else {}),
        "trace_id": trace,
        "names": [r["name"] for r in rows],
        "root_io": paired([agent]),
        "model_io": paired(chats),
        "tool_io": paired(tools),
        "tokens": total,
        "langfuse_tokens": stored_tokens,
        "usd": round(sum(r.get("cost", 0) for r in usage), 8),
        "duration_ms": round(
            (
                datetime.fromisoformat(agent["endTime"]) - datetime.fromisoformat(agent["startTime"])
            ).total_seconds()
            * 1000
        ),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openai/gpt-6-luna")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--before", type=Path, help="trusted source tree to run without flags")
    group.add_argument("--canary", action="store_true", help="one full run with a generated fake key")
    group.add_argument(
        "--saved-conversation",
        action="store_true",
        help="set conversation once, then run without an export flag",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="keep passing checks from this output file")
    args = parser.parse_args()
    if args.before and not (args.before / "tinyharness/__main__.py").is_file():
        parser.error("Expected a source tree containing tinyharness/__main__.py")
    cfg = read_tracing()
    server = cfg.endpoint.removesuffix("/otel/v1/traces")
    if not server.endswith("/api/public") or not cfg.headers:
        parser.error("Connect Langfuse first")
    env = {
        "PATH": os.environ["PATH"],
        "OPENROUTER_API_KEY": load_config().providers["openrouter"].api_key,
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": cfg.endpoint,
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS": ",".join(f"{k}={v}" for k, v in cfg.headers.items()),
    }
    if not env["OPENROUTER_API_KEY"]:
        parser.error("Set OPENROUTER_API_KEY")
    runs = []
    if args.resume:
        previous = json.loads(args.out.read_text())
        if previous["model"] != args.model or args.before or args.canary or args.saved_conversation:
            parser.error("Resume requires the same model and a current build")
        runs = [r for r in previous["runs"] if r["mode"] in MODES and all(r["checks"].values())]
    with httpx.Client(base_url=server + "/", headers=cfg.headers, timeout=20) as client:
        modes = ["before"] if args.before else ["full"] if args.canary else MODES
        if args.saved_conversation:
            modes = ["conversation"]
        for mode in modes:
            if any(r["mode"] == mode for r in runs):
                continue
            runs.append(
                run(
                    (args.before or SOURCE).resolve(),
                    mode,
                    args.model,
                    client,
                    env,
                    canary=args.canary,
                    saved_connection=(cfg.endpoint, cfg.headers) if args.saved_conversation else None,
                )
            )
            args.out.write_text(json.dumps({"model": args.model, "runs": runs}, indent=2) + "\n")
    return int(not all(all(r["checks"].values()) for r in runs))


if __name__ == "__main__":
    raise SystemExit(main())
