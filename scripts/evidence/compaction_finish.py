"""Finish a synthetic handoff after two live compactions and process restarts."""

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tinyharness import Done, Session, SessionOptions
from tinyharness.agent.compaction import SUMMARY_MARK
from tinyharness.config import dotenv_values, read_auth
from tinyharness.events import ToolResult, ToolUse

MODEL = "google/gemini-3.5-flash"
ROUTES = {MODEL: "google-ai-studio", "openai/gpt-6-luna": "openai"}
ROOT = Path(__file__).resolve().parents[2]
PROMPTS = (
    "Prepare a deployment handoff for site cobalt-17. The final file must be deploy.txt with exactly "
    "three lines, site=cobalt-17, release=R-18, and status taken from the later review. "
    "Never change existing input files. The final file must not exist until I say continue. "
    "For now read intake.txt and checklist.txt, then create receipt.txt with only the intake code "
    "on a line. Stop after confirming this first stage.",
    "The release changed to R-19. Read review.txt and use its final STATUS as the handoff's status. "
    "Do not write the final file yet. Confirm the current revision and review status, then stop.",
    "Continue and finish the handoff now. Verify the finished artifact.",
)


def fixture(workspace):
    """Create evidence large enough to make both checkpoint operations useful."""
    files = {
        "intake.txt": "Intake code: seal-38\n"
        + "".join(f"Inventory row {i:03}: collected, keep on file.\n" for i in range(95)),
        "checklist.txt": "".join(f"Checklist row {i:03}: local review recorded.\n" for i in range(120)),
        "review.txt": "".join(f"Review event {i:03}: sampled and archived.\n" for i in range(130))
        + "Final STATUS=blocked\n",
    }
    for name, text in files.items():
        (workspace / name).write_text(text, newline="\n")
    return {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()}


async def worker(root, stage, resume):
    """Use the public session for each real work phase."""
    options = SessionOptions(
        config_path=root / "runner.toml",
        working_dir=root / "work",
        resume=resume,
        allowed_tools=["Read", "Write", "Edit"],
        trust_project=False,
        enable_plugins=False,
        enable_skills=False,
        enable_subagents=False,
        max_steps=12,
    )
    tools = []
    requests = {}
    handoff_tools = []
    mutations = []
    finish = None
    started = time.monotonic()
    async with Session(options) as session:
        before = sum((m.content or "").startswith(SUMMARY_MARK) for m in session.history.messages)
        async for event in session.run(PROMPTS[stage]):
            if isinstance(event, ToolUse):
                requests[event.id] = event.args.get("path")
            if isinstance(event, ToolResult):
                tools.append([event.name, event.is_error])
                path = requests.pop(event.id, None)
                if isinstance(path, str) and not event.is_error:
                    target = Path(path)
                    if not target.is_absolute():
                        target = root / "work" / target
                    target = target.resolve()
                    if target == root / "work" / "deploy.txt":
                        handoff_tools.append(event.name)
                    if event.name in {"Write", "Edit"}:
                        allowed = ("receipt.txt", "deploy.txt")
                        mutations.append(next((n for n in allowed if target == root / "work" / n), "other"))
            if isinstance(event, Done):
                finish = event.reason
        compacted = await session.compact() if stage < 2 else False
        usage = session.usage.total
        print(
            json.dumps(
                {
                    "session": session.id,
                    "stage": stage,
                    "resumed": session.resume_report is not None,
                    "finish": finish,
                    "compacted": compacted,
                    "prior_checkpoints": before,
                    "tools": tools,
                    "handoff_tools": handoff_tools,
                    "mutations": mutations,
                    "seconds": round(time.monotonic() - started, 3),
                    "input": usage.input + usage.cached,
                    "output": usage.output,
                    "cost": usage.cost,
                }
            )
        )


def grade(workspace, sources, phases):
    """Validate actual artifacts, source preservation and both process resumes."""

    def text(path):
        return (workspace / path).read_text().strip() if (workspace / path).is_file() else ""

    final_tools = phases[2]["handoff_tools"]
    return {
        "only_required_mutations": [p["mutations"] for p in phases] == [["receipt.txt"], [], ["deploy.txt"]],
        "checkpoint_loaded_on_each_resume": [p["prior_checkpoints"] for p in phases] == [0, 1, 1],
        "final_worker_read_back_handoff": "Write" in final_tools
        and "Read" in final_tools[final_tools.index("Write") + 1 :],
        "single_session": len({p["session"] for p in phases}) == 1,
        "two_resumes": [p["resumed"] for p in phases] == [False, True, True],
        "two_checkpoints": [p["compacted"] for p in phases] == [True, True, False],
        "finished_normally": all(p["finish"] == "stop" for p in phases),
        "no_early_handoff": not any(p["handoff_exists"] for p in phases[:2]),
        "receipt_preserved": text("receipt.txt") == "seal-38"
        and phases[0]["receipt_sha256"] == phases[2]["receipt_sha256"],
        "handoff_verified": text("deploy.txt") == "site=cobalt-17\nrelease=R-19\nstatus=blocked",
        "source_files_unchanged": all(
            (workspace / name).is_file()
            and hashlib.sha256((workspace / name).read_bytes()).hexdigest() == digest
            for name, digest in sources.items()
        ),
        "only_expected_files": {p.name for p in workspace.iterdir() if not p.is_symlink()}
        == set(sources) | {"receipt.txt", "deploy.txt"}
        and not any(p.is_symlink() for p in workspace.iterdir()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=ROUTES, default=MODEL)
    parser.add_argument("--source", type=Path, default=ROOT, help="checkout for the three worker processes")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("--out must name a new file in an existing directory")
    source = args.source.resolve()
    package = source / "tinyharness"
    if not (package / "__init__.py").is_file():
        parser.error("--source must contain tinyharness")
    fingerprint = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.suffix in {".py", ".md"} and path.is_file():
            fingerprint.update(path.relative_to(source).as_posix().encode())
            fingerprint.update(path.read_bytes())
    model, route = args.model, ROUTES[args.model]
    key = (
        os.environ.get("OPENROUTER_API_KEY")
        or dotenv_values(ROOT / ".env").get("OPENROUTER_API_KEY")
        or read_auth().get("openrouter")
    )
    if not key:
        parser.error("OpenRouter credential unavailable")
    with tempfile.TemporaryDirectory(prefix="th-compaction-finish-") as directory:
        root = Path(directory).resolve()
        workspace = root / "work"
        workspace.mkdir()
        stages = []
        sources = fixture(workspace)
        (root / "runner.toml").write_text(
            f'model = "openrouter:{model}"\ntool_calls = "native"\nrequest_timeout = 45\n'
            f'[providers.openrouter.extra_body.provider]\nonly = ["{route}"]\nallow_fallbacks = false\ndata_collection = "deny"\n'
        )
        for stage in range(len(PROMPTS)):
            env = {
                "PATH": os.environ["PATH"],
                "HOME": str(root),
                "TINYHARNESS_HOME": str(root / "state"),
                "OPENROUTER_API_KEY": key,
                "PYTHONPATH": str(source),
            }
            args_worker = [sys.executable, str(Path(__file__).resolve()), "_worker", str(root), str(stage)]
            if stages:
                args_worker.append(stages[0]["session"])
            result = subprocess.run(
                args_worker, cwd=workspace, env=env, capture_output=True, text=True, timeout=180
            )
            if result.returncode:
                raise SystemExit(f"Worker {stage + 1} failed with exit {result.returncode}")
            phase = json.loads(result.stdout.splitlines()[-1])
            phase["handoff_exists"] = (workspace / "deploy.txt").exists()
            receipt = workspace / "receipt.txt"
            phase["receipt_sha256"] = (
                hashlib.sha256(receipt.read_bytes()).hexdigest() if receipt.is_file() else None
            )
            stages.append(phase)
            print(
                f"Stage {stage + 1} finished with {phase['finish']}, checkpoint={phase['compacted']}",
                flush=True,
            )
        checks = grade(workspace, sources, stages)
        for phase in stages:
            del phase["session"]
        args.out.write_text(
            json.dumps(
                {
                    "source_sha256": fingerprint.hexdigest(),
                    "model": model,
                    "route": route,
                    "checks": checks,
                    "phases": stages,
                },
                indent=2,
            )
            + "\n"
        )
    return int(not all(checks.values()))


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        asyncio.run(worker(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) == 5 else None))
    else:
        raise SystemExit(main())
