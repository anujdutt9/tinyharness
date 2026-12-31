"""Exercise live Qwen recovery after a scripted dropped-slash Read call."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from io import BytesIO
from pathlib import Path

from phase1_compare import Relay, execute, save

MODEL = "qwen3.5:9b"
FILE = "handoff.txt"
CONTENT = "Dispatch code: violet-61\n"
ANSWER = "violet-61"


class PathWitness(Relay):
    """Inject one malformed first call, then forward to the live local model."""

    def __init__(self, endpoint: str, workspace: Path) -> None:
        super().__init__(endpoint, MODEL, timeout=90)
        self.workspace = workspace
        self.hint_seen = False

    def forward(self, handler) -> None:
        if handler.path != "/v1/chat/completions":
            handler.send_error(404)
            return
        body = handler.rfile.read(int(handler.headers["Content-Length"]))
        payload = json.loads(body)
        if self.calls:
            self.hint_seen |= any(
                "Use the relative path " in str(message.get("content"))
                for message in payload["messages"]
                if message["role"] == "tool"
            )
            handler.rfile = BytesIO(body)
            super().forward(handler)
            return
        row = self.prepare(payload)
        if row is None:
            handler.send_error(400)
            return
        row.update(status=200, injected=True, finish="tool_calls")
        request_id = {"id": "fixture-reply", "object": "chat.completion.chunk", "created": 1, "model": MODEL}
        tool_call = {
            "index": 0,
            "id": "fixture-read",
            "type": "function",
            "function": {
                "name": "Read",
                "arguments": json.dumps({"path": str(self.workspace / FILE).removeprefix("/")}),
            },
        }
        SSE = [
            {
                **request_id,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "tool_calls": [tool_call]},
                        "finish_reason": None,
                    }
                ],
            },
            {**request_id, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        ]
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        for message in SSE:
            handler.wfile.write(f"data: {json.dumps(message)}\n\n".encode())
        handler.wfile.write(b"data: [DONE]\n\n")
        handler.wfile.flush()


async def worker(workspace: Path, url: str, *, baseline: bool) -> None:
    """Capture observable Read outcomes and the final answer from a normal SDK run."""
    import tinyharness.tools.read as read
    from tinyharness import Session, SessionOptions
    from tinyharness.events import AssistantText, Done, ToolResult, ToolUse

    if baseline:
        # The only runtime difference is whether the new diagnostic is available.
        read._relative_path_hint = lambda *_: None
    config = Path(os.environ["TINYHARNESS_HOME"]) / "config.toml"
    config.write_text(
        f'model = "fixture:{MODEL}"\ntool_calls = "native"\nrequest_timeout = 80\n'
        f'[providers.fixture]\napi = "chat"\nbase_url = {json.dumps(url)}\n'
    )
    options = SessionOptions(
        config_path=config,
        working_dir=workspace,
        trust_project=False,
        allowed_tools=["Read"],
        enable_skills=False,
        enable_plugins=False,
        enable_subagents=False,
        max_steps=6,
    )
    outcomes = []
    paths = []
    text = ""
    finish = None
    async with Session(options) as session:
        async for event in session.run(
            "Read the handoff file in this workspace and reply with only the dispatch code."
        ):
            if isinstance(event, ToolUse) and event.name == "Read":
                path = event.args.get("path")
                if path == FILE:
                    paths.append("correct relative")
                elif path == str(workspace / FILE):
                    paths.append("correct absolute")
                elif path == str(workspace / FILE).removeprefix("/"):
                    paths.append("missing slash")
                else:
                    paths.append("other")
            if isinstance(event, ToolResult) and event.name == "Read":
                outcomes.append(not event.is_error)
            if isinstance(event, AssistantText):
                text += event.text
            if isinstance(event, Done):
                finish = event.reason
    print(
        json.dumps(
            {
                "right_answer": text.strip() == ANSWER,
                "read_outcomes": outcomes,
                "paths": paths,
                "finish": finish,
            }
        )
    )


def trial(endpoint: str, root: Path, variant: str) -> dict:
    """Grade the worker independently and save only scalar observations."""
    workspace = root / "work"
    home = root / variant
    home.mkdir()
    witness = PathWitness(endpoint, workspace)
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "TINYHARNESS_HOME": str(home),
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
    }
    with witness.listen() as url:
        code, stdout, _ = execute(
            [sys.executable, str(Path(__file__).resolve()), "_worker", str(workspace), url, variant],
            env,
            workspace,
            120,
        )
    if code:
        raise RuntimeError(f"{variant} worker exited with {code}")
    result = json.loads(stdout.splitlines()[-1])
    upstream = [row for row in witness.calls if not row.get("injected")]
    usage = [row["usage"] for row in upstream]
    return {
        "variant": variant,
        **result,
        "passed": (
            result["right_answer"]
            and result["finish"] == "stop"
            and result["read_outcomes"][:1] == [False]
            and any(result["read_outcomes"][1:])
            and (workspace / FILE).read_text() == CONTENT
        ),
        "hint_seen": witness.hint_seen,
        "real_model_requests": len(upstream),
        "provider_finishes": [row["finish"] for row in upstream],
        "provider_input": sum(u[0] for u in usage) if usage and all(usage) else None,
    }


def main() -> None:
    """Run interleaved control and treatment trials on the same local model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if args.pairs < 1 or args.out.exists():
        parser.error("--pairs must be positive and --out must be new")
    import httpx

    endpoint = "http://127.0.0.1:11434"
    remote = httpx.get(f"{endpoint}/api/tags", timeout=10, trust_env=False).raise_for_status().json()
    model = next((item for item in remote["models"] if item["name"] == MODEL), None)
    if model is None:
        parser.error(f"{MODEL} is unavailable")
    report = {"model": MODEL, "digest": model["digest"], "expected_runs": args.pairs * 2, "runs": []}
    for pair in range(1, args.pairs + 1):
        variants = ("baseline", "hint") if pair % 2 else ("hint", "baseline")
        with tempfile.TemporaryDirectory(prefix="th-path-fixture-") as folder:
            root = Path(folder).resolve()
            workspace = root / "work"
            workspace.mkdir()
            (workspace / FILE).write_text(CONTENT)
            for variant in variants:
                row = {"pair": pair, **trial(endpoint, root, variant)}
                report["runs"].append(row)
                save(report, args.out)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        asyncio.run(worker(Path(sys.argv[2]), sys.argv[3], baseline=sys.argv[4] == "baseline"))
    else:
        main()
