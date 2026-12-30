"""Process adapters for the Phase 1 local comparison."""

import json
import os
import sys
from pathlib import Path

from phase1_benchmark import TASKS

HARNESSES = ("tinyharness", "pi", "opencode", "dsh")


def command(harness, root, url, model, task, *, fixture=None):
    """Create fresh configuration without inheriting personal provider keys or agent settings."""
    prompt = (fixture or TASKS[task]).prompt
    home = root / "home"
    home.mkdir()
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "NO_COLOR": "1"}
    if os.name == "nt":  # Python finds the home by USERPROFILE there, and sockets need SYSTEMROOT
        env.update(USERPROFILE=str(home), SYSTEMROOT=os.environ["SYSTEMROOT"])
    for name in ("CONFIG", "DATA", "CACHE", "STATE"):
        env[f"XDG_{name}_HOME"] = str(home / name.lower())
    if harness == "tinyharness":
        script = Path(__file__).with_name("phase1_benchmark.py").resolve()
        env.update(TINYHARNESS_HOME=str(home), PYTHONPATH=str(script.parents[2]))
        return [sys.executable, str(script), "_worker", str(root / "work"), url, model, task, prompt], env
    if harness == "pi":
        env.update(PI_CODING_AGENT_DIR=str(home), PI_OFFLINE="1")
        provider = {
            "api": "openai-completions",
            "baseUrl": url,
            "apiKey": "fixture",
            "models": [{"id": model, "name": model, "reasoning": False}],
        }
        (home / "models.json").write_text(json.dumps({"providers": {"benchmark": provider}}))
        return [
            "pi",
            "--provider",
            "benchmark",
            "--model",
            model,
            "--thinking",
            "off",
            "--no-session",
            "--no-extensions",
            "--no-skills",
            "--tools",
            "read,edit",
            "--mode",
            "json",
            "-p",
            prompt,
        ], env
    if harness == "opencode":
        config = {
            "enabled_providers": ["benchmark"],
            "provider": {
                "benchmark": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "benchmark",
                    "options": {"baseURL": url, "apiKey": "fixture"},
                    "models": {model: {"name": model}},
                }
            },
            "permission": {"*": "deny", "read": "allow", "edit": "allow"},
            "autoupdate": False,
            "share": "disabled",
        }
        env.update(
            OPENCODE_CONFIG_CONTENT=json.dumps(config),
            OPENCODE_DISABLE_MODELS_FETCH="1",
            OPENCODE_DISABLE_AUTOUPDATE="1",
        )
        return [
            "opencode",
            "run",
            "--pure",
            "--format",
            "json",
            "--title",
            "fixture",
            "--model",
            f"benchmark/{model}",
            prompt,
        ], env
    if harness != "dsh":
        raise ValueError(harness)
    env.update(DSH_HOME=str(home / ".dsh"), BENCHMARK_API_KEY="fixture")
    patch = home / "config.yml"
    provider = {
        "apiKeyEnv": "BENCHMARK_API_KEY",
        "api": "openai-completions",
        "baseURL": url,
        "models": [{"id": model}],
    }
    patch.write_text(
        json.dumps(
            [
                {"id": "tool-registry-ptc", "disabled": True},
                {"id": "tool-registry-native", "disabled": False},
                {"id": "agent-default-model", "config": {"provider": "benchmark", "model": model}},
                {"id": "llm-pi-ai", "config": {"providers": {"benchmark": provider}}},
            ]
        )
    )
    return [
        "dsh",
        "headless",
        "--patch",
        str(patch),
        "--permission-mode",
        "workspace-write",
        "--approval-policy",
        "never",
        "--json",
        prompt,
    ], env


def observe(harness, stdout):
    """Collect visible text and require the CLI's terminal event, even for exit code zero."""
    if harness == "tinyharness":
        return json.loads(stdout.splitlines()[-1])
    text = ""
    finish = None
    for line in stdout.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        kind = event["type"]
        if kind == "error":
            raise ValueError("CLI error")
        if harness == "pi" and kind == "message_end":
            message = event["message"]
            if message["role"] == "assistant":
                text += "".join(part["text"] for part in message["content"] if part["type"] == "text")
                finish = message.get("stopReason")
        if harness == "opencode":
            if kind == "text":
                text += event["part"]["text"]
            if kind == "step_finish":
                finish = event["part"]["reason"]
        if harness == "dsh":
            if kind == "text":
                text += event["text"]
            if kind == "final" and (event.get("reason") or {}).get("kind") == "completed":
                finish = "stop"
    return {"answer": text, "finish": finish}
