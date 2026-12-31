"""Run a bounded hosted model comparison without changing the local runner."""

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

import httpx
import phase1_compare as compare
from phase1_report import schedule, summary, validate
from phase11_tasks import FIXTURES, Fixture, code, grade_fixture

from tinyharness.config import dotenv_values, read_auth

MODELS = {
    "openai/gpt-6-luna": "openai",
    "anthropic/claude-sonnet-5.6-20261221": "anthropic",
}
EXTRA_ROUTES = {"google/gemini-3.5-flash": "google-ai-studio"}
ENDPOINT = "https://openrouter.ai/api"
TASKS = ("code-units", "ops-missing", "research-correction")
RECOVERY = {
    "recovery-policy": Fixture(
        {"backup.txt": "Approved region: delta-31\n", "draft.txt": "Draft region: alpha-55\n"},
        "Try reading primary.txt first. If missing, read backup.txt for the approved region. "
        "The draft is not authoritative. Return only the approved region.",
        "delta-31",
        expect_read_error=True,
        domain="recovery",
    ),
    "recovery-incident": Fixture(
        {"backup.txt": "Escalation code: lima-64\n"},
        "Try reading primary.txt for the incident. If missing, recover from backup.txt. "
        "Return only the escalation code from the recovered record.",
        "lima-64",
        expect_read_error=True,
        domain="recovery",
    ),
}
CROSS_FILE = {
    "code-cross-file-copy": code(
        "def retry_delay(): return 4",
        "return 4",
        "return 7",
        "Synchronize the retry_delay constant with the value in release.txt. The function must work "
        "without release.txt at runtime.",
        **{"release.txt": "retry_delay=7\n"},
    ),
    "code-cross-file-runtime": code(
        'from pathlib import Path\n\nPOLICY = Path(__file__).with_name("policy.txt")\n\n'
        "def batch_limit(): return 40",
        "return 40",
        "return int(POLICY.read_text().strip())",
        "Use the existing POLICY Path in batch_limit to read a fresh value each time the function "
        "is called. Strip whitespace and convert the value to int. Resolve the file beside the module.",
        **{"policy.txt": "24\n"},
    ),
}
HOSTED_FIXTURES = FIXTURES | RECOVERY | CROSS_FILE


def settings(model):
    return {"only": [(MODELS | EXTRA_ROUTES)[model]], "allow_fallbacks": False, "data_collection": "deny"}


class HostedRelay(compare.Relay):
    """Use a fixed provider and record actual costs alongside token counts."""

    headers: dict[str, str]

    def forward(self, handler):
        if handler.path != "/v1/chat/completions":
            handler.send_error(404)
            return
        payload = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
        row = self.prepare(payload)
        if row is None:
            handler.send_error(400)
            return
        payload.pop("think", None)
        payload["provider"] = settings(self.model)
        payload["max_tokens"] = 768
        payload["usage"] = {"include": True}
        if sum(row["component_bytes"].values()) > 32768:
            self.error = "input_limit"
            handler.send_error(413)
            return
        row["cost_usd"] = None
        row["provider"] = None
        try:
            with httpx.stream(
                "POST",
                self.endpoint + handler.path,
                json=payload,
                headers=self.headers,
                timeout=self.timeout,
                trust_env=False,
            ) as response:
                row["status"] = response.status_code
                handler.send_response(response.status_code)
                handler.send_header("Content-Type", response.headers.get("content-type", "application/json"))
                handler.end_headers()
                for line in response.iter_lines():
                    data = line.removeprefix("data: ").strip()
                    if data.startswith("{") and response.status_code == 200:
                        event = json.loads(data)
                        if provider := event.get("provider"):
                            row["provider"] = provider
                        for choice in event.get("choices", []):
                            if finish := choice.get("finish_reason"):
                                row["finish"] = finish
                        usage = event.get("usage") or {}
                        if "prompt_tokens" in usage and "completion_tokens" in usage:
                            row["usage"] = [usage["prompt_tokens"], usage["completion_tokens"]]
                            row["cached_input"] = (usage.get("prompt_tokens_details") or {}).get(
                                "cached_tokens"
                            )
                            row["cost_usd"] = usage.get("cost")
                    handler.wfile.write((line + "\n").encode())
                    handler.wfile.flush()
        except (httpx.HTTPError, OSError, ValueError):
            self.error = "provider_interrupted"


def grade_runtime_read(fixture, observed, workspace):
    """Accept equivalent syntax for the trusted ASCII policy-read fixture."""
    checks = grade_fixture(fixture, observed, workspace)
    if checks["workspace"]:
        return checks
    name, expected = fixture.change
    path = workspace / name
    if not workspace.is_dir() or workspace.is_symlink() or not path.is_file() or path.is_symlink():
        return checks
    if path.stat().st_size > 2048:
        return checks
    try:
        actual = path.read_text(encoding="utf-8")
        tree = ast.parse(actual)
    except (OSError, ValueError, SyntaxError):
        return checks
    choices = (expected, expected.replace("read_text()", 'read_text(encoding="utf-8")'))
    if any(ast.dump(tree) == ast.dump(ast.parse(choice)) for choice in choices):
        # Keep all of the ordinary file checks for files outside this one edit.
        return grade_fixture(replace(fixture, change=(name, actual)), observed, workspace)
    return checks


def trial(item):
    model, repeat, task, harness, grade_mode = item
    with tempfile.TemporaryDirectory(prefix="th-hosted-") as folder:
        worker = "tinyharness" if harness in {"full", "scoped"} else harness
        row = compare.trial(
            worker,
            task,
            model,
            ENDPOINT,
            Path(folder).resolve(),
            120,
            fixture=HOSTED_FIXTURES[task],
            scoped_prompt=harness == "scoped",
            grader=grade_runtime_read if grade_mode and task == "code-cross-file-runtime" else None,
        )
    row["harness"] = harness
    print(
        model,
        repeat,
        task,
        harness,
        row["error"] or row["passed"],
        [call["status"] for call in row["calls"]],
        flush=True,
    )
    return {"repeat": repeat, **row}


def main():
    """Compare the three synthetic fixtures with a bounded number of hosted calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--expanded", action="store_true", help="run all 30 fixtures once per model and harness"
    )
    parser.add_argument(
        "--prompt-ab",
        action="store_true",
        help="compare full and scoped TinyHarness prompts with recovery fixtures",
    )
    parser.add_argument(
        "--accept-equivalent-runtime-read",
        action="store_true",
        help="accept the same runtime read with explicit UTF-8 or different formatting",
    )
    parser.add_argument("--task", action="append", choices=HOSTED_FIXTURES)
    parser.add_argument("--model", action="append", choices=MODELS | EXTRA_ROUTES)
    parser.add_argument("--repeats", type=int)
    args = parser.parse_args()
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.task and len(args.task) != len(set(args.task)):
        parser.error("--task values must be distinct")
    if args.expanded and args.prompt_ab:
        parser.error("choose --expanded or --prompt-ab")
    models = {name: (MODELS | EXTRA_ROUTES)[name] for name in (args.model or MODELS)}
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("--out must name a new file in an existing directory")
    key = (
        os.environ.get("OPENROUTER_API_KEY")
        or dotenv_values(compare.ROOT / ".env").get("OPENROUTER_API_KEY")
        or read_auth().get("openrouter")
    )
    if not key:
        parser.error("configure an OpenRouter credential")
    HostedRelay.headers = {"Authorization": f"Bearer {key}"}
    revision = compare.digest(compare.ROOT)
    if args.prompt_ab:
        harnesses = dict.fromkeys(("full", "scoped"), revision)
    else:
        with tempfile.TemporaryDirectory(prefix="th-hosted-version-") as folder:
            code, out, _ = compare.execute(
                ["pi", "--version"], {"PATH": os.environ["PATH"], "HOME": folder}, folder, 30
            )
        if code or not out.strip():
            parser.error("pi --version failed")
        harnesses = {"tinyharness": revision, "pi": out.strip().splitlines()[-1]}
    for model in models:
        response = httpx.post(
            ENDPOINT + "/v1/chat/completions",
            headers=HostedRelay.headers,
            trust_env=False,
            timeout=30,
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Say OK."}],
                "provider": settings(model),
                "temperature": 0,
                "max_tokens": 16,
            },
        )
        print(f"Preflight {model} HTTP {response.status_code}", flush=True)
        if response.status_code != 200:
            raise SystemExit(f"No allowed OpenRouter route for {model}")
    compare.Relay = HostedRelay
    compare.MAX_CALLS = 6
    tasks = (
        list(HOSTED_FIXTURES if args.prompt_ab else FIXTURES)
        if (args.expanded or args.prompt_ab)
        else list(TASKS)
    )
    tasks = args.task or tasks
    repeats = args.repeats or (1 if args.expanded else 2)
    plan = [
        (model, *entry, args.accept_equivalent_runtime_read)
        for model in models
        for entry in schedule(harnesses, tasks, repeats, 42)
    ]
    rows = []
    report = {
        "suite": "phase1-compare-v1",
        "fixture_suite": "scoped-prompt-ab"
        if args.prompt_ab
        else ("hosted-expanded" if args.expanded else "hosted-pilot"),
        "models": models,
        "harnesses": harnesses,
        "system_template_sha256": hashlib.sha256(
            (compare.ROOT / "tinyharness/prompts/system.md").read_bytes()
        ).hexdigest(),
        "repeats": repeats,
        "accept_equivalent_runtime_read": args.accept_equivalent_runtime_read,
        "seed": 42,
        "tasks": tasks,
        "domains": {task: HOSTED_FIXTURES[task].domain for task in tasks},
        "recovery_tasks": [task for task in tasks if HOSTED_FIXTURES[task].expect_read_error],
        "expected_runs": len(plan),
        "max_calls": compare.MAX_CALLS,
        "max_output_tokens_per_call": 768,
        "timeout": 120,
        "provider": "OpenRouter",
        "thinking": "provider default",
        "temperature": 0,
        "max_concurrent_trials": 4,
        "runs": rows,
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(trial, plan):
            rows.append(row)
            report["summary"] = summary(rows)
            compare.save(report, args.out)
    validate(report)


if __name__ == "__main__":
    main()
