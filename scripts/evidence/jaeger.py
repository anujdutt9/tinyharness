"""Run the 14-turn synthetic PR1 session with Ollama and verify it in local Jaeger."""

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx

from tinyharness import Session, SessionOptions
from tinyharness.events import AssistantText, Done, ToolResult
from tinyharness.permissions.gate import Decision

MODEL = "ollama:qwen3.5:9b"
PROMPTS = [
    (
        "Remember this for later in this conversation: the project codename is violet-fern and the handoff number is 731. Do not write these to a file. Reply only READY.",
        ["ready"],
    ),
    (
        "Use Glob with the pattern test_*.py. List the matching filenames in alphabetical order and give the count.",
        ["test_alpha.py", "test_beta.py", "2"],
    ),
    (
        "Use Read on test_alpha.py. Tell me the test name and what it checks in one sentence.",
        ["test_addition"],
    ),
    (
        "Use Read on test_beta.py. Tell me the test name and what it checks in one sentence.",
        ["test_uppercase"],
    ),
    (
        "Without using tools, describe the difference between the two tests in one sentence.",
        ["addition", "uppercase"],
    ),
    ("Use Read on notes.txt. Reply with the launch color only.", ["amber"]),
    (
        "Run python3 fail.py once using Bash. The failure is intentional. Do not edit the file or retry the command. Report the process exit code.",
        ["17"],
    ),
    (
        "Without using tools, give me a three-bullet handoff covering the number of tests, the launch color, and the exit code.",
        ["2", "amber", "17"],
    ),
    (
        "We just resumed. Without using tools, what were the launch color and exit code from the handoff?",
        ["amber", "17"],
    ),
    ("Use Read on test_alpha.py again. Did the assertion change since we first read it?", ["no"]),
    (
        "Without using tools, which file tested uppercase conversion and what was its expected output?",
        ["test_beta.py", "cedar"],
    ),
    ("Use Glob with the pattern test_gamma*.py. If there are no matches, reply only NONE.", ["none"]),
    ("Without using tools, summarize what happened when we ran fail.py and whether we retried it.", ["17"]),
    (
        "From the first message of this conversation, what were the project codename and handoff number? Do not use tools. Reply in the format CODENAME / NUMBER.",
        ["violet-fern", "731"],
    ),
]


async def approve(request):
    return Decision(request.tool == "Bash" and request.args.get("command", "").strip() == "python3 fail.py")


async def run(root):
    work = root / "fixture"
    work.mkdir()
    (root / "settings").mkdir()
    for name, value in {
        "test_alpha.py": "def test_addition():\n    assert 2 + 3 == 5\n",
        "test_beta.py": 'def test_uppercase():\n    assert "cedar".upper() == "CEDAR"\n',
        "notes.txt": "Launch color: amber\n",
        "fail.py": "raise SystemExit(17)\n",
    }.items():
        (work / name).write_text(value)
    config = root / "jaeger-test.toml"
    config.write_text(
        'tool_calls = "native"\n[providers.ollama]\nextra_body = { think = false, reasoning_effort = "none", temperature = 0 }\n[sandbox]\nrequired = true\n'
    )
    rows = []
    sid = None
    transcript = None
    for offset, batch in [(0, PROMPTS[:8]), (8, PROMPTS[8:])]:
        opts = SessionOptions(
            config_path=config,
            working_dir=work,
            model=MODEL,
            resume=sid,
            effort="none",
            permission_mode="default",
            permission_callback=approve,
            allowed_tools=["Glob", "Read", "Bash"],
            trust_project=False,
            max_steps=6,
        )
        async with Session(opts) as session:
            assert sid is None or session.id == sid
            sid, transcript = session.id, Path(session.transcript.path)
            for i, (prompt, expected) in enumerate(batch, offset + 1):
                chunks, tools, run_id = [], [], ""
                async with asyncio.timeout(150):
                    async for event in session.run(prompt):
                        if isinstance(event, AssistantText):
                            chunks.append(event.text)
                        elif isinstance(event, ToolResult):
                            tools.append({"name": event.name, "exit": event.exit_code})
                        elif isinstance(event, Done):
                            run_id = event.trace_id
                    print(f"Completed turn {i:02}", flush=True)
                    suggestion = await session.suggest_next()
                answer = "".join(chunks).strip()
                rows.append(
                    {
                        "turn": i,
                        "trace": run_id,
                        "tools": tools,
                        "expected_words_present": all(word in answer.lower() for word in expected),
                        "suggestion_returned": bool(suggestion),
                    }
                )
    records = [json.loads(line) for line in transcript.read_text().splitlines()]
    suggestions = [
        r["otel_trace_id"]
        for r in records
        if r.get("event") == "turn_start" and r.get("kind") == "suggestion"
    ]
    return {"session": sid, "rows": rows, "suggestions": suggestions}


def tags(span):
    values = {x["key"]: next(iter(x["value"].values())) for x in span.get("attributes", [])}
    if "gen_ai.usage.input_tokens" in values:
        values["gen_ai.usage.input_tokens"] = int(values["gen_ai.usage.input_tokens"])
    return values


def verify(expected, query_url):
    """Compare the local trace IDs with Jaeger v3 observations."""
    keys = [r["trace"] for r in expected["rows"]] + expected.get("suggestions", [])
    traces = {}
    with httpx.Client(base_url=query_url, trust_env=False, timeout=15) as client:
        for key in keys:
            response = client.get(f"/api/v3/traces/{key}")
            response.raise_for_status()
            traces[key] = [
                span
                for line in response.text.splitlines()
                for resource in json.loads(line)["result"]["resourceSpans"]
                for scope in resource["scopeSpans"]
                for span in scope["spans"]
            ]

    counts = {
        "user_turns": 0,
        "suggestions": 0,
        "suggestions_with_tokens": 0,
        "tools": {},
        "bash_exit_codes": [],
    }
    checks = []
    for trace_id in [r["trace"] for r in expected["rows"]] + expected.get("suggestions", []):
        spans = traces.get(trace_id, [])
        if not spans:
            checks.append(f"missing {trace_id}")
            continue
        roots = [s for s in spans if not s.get("parentSpanId")]
        if len(roots) != 1:
            checks.append(f"root count {trace_id} {len(roots)}")
            continue
        suggestion = trace_id in expected.get("suggestions", [])
        if suggestion:
            counts["suggestions"] += 1
            if roots[0]["name"] != "tinyharness.prompt_suggestion" or not all(
                tags(s).get("tinyharness.background") is True for s in spans
            ):
                checks.append(f"suggestion label or tags {trace_id}")
            if any(tags(s).get("gen_ai.usage.input_tokens", 0) > 0 for s in spans):
                counts["suggestions_with_tokens"] += 1
        else:
            counts["user_turns"] += 1
            if roots[0]["name"] != "invoke_agent jaeger-long" or tags(roots[0]).get("tinyharness.background"):
                checks.append(f"user turn label {trace_id}")
        if any(tags(s).get("gen_ai.conversation.id") != expected["session"] for s in spans):
            checks.append(f"conversation {trace_id}")
        for s in spans:
            if s["name"].startswith("execute_tool "):
                tool = s["name"]
                counts["tools"][tool] = counts["tools"].get(tool, 0) + 1
                if tool == "execute_tool Bash":
                    counts["bash_exit_codes"].append(tags(s).get("process.exit.code"))
    if counts["user_turns"] != len(PROMPTS) or counts["suggestions"] != len(PROMPTS):
        checks.append("Expected one user trace and one suggestion trace per prompt")
    if counts["suggestions_with_tokens"] != counts["suggestions"]:
        checks.append("Suggestion usage is missing")
    return {"counts": counts, "checks_failed": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--verify", action="store_true", help="recheck trace IDs saved in --out")
    args = parser.parse_args()
    query_url = "http://127.0.0.1:16686"
    if args.verify:
        result = json.loads(args.out.read_text())
    else:
        with tempfile.TemporaryDirectory(prefix="th-jaeger-") as scratch:
            root = Path(scratch).resolve()
            env = {
                "PATH": os.environ["PATH"],
                "TINYHARNESS_HOME": str(root / "settings"),
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://127.0.0.1:4318/v1/traces",
                "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "true",
                "TH_TASK": "jaeger-long",
            }
            with patch.dict(os.environ, env, clear=True):
                result = asyncio.run(run(root))
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    result.update(verify(result, query_url))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["counts"], indent=2))
    return int(bool(result["checks_failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
