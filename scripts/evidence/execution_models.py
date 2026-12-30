"""Compare two versions of tinyharness on the same small task with real models.

The task: run a failing test, fix the bug, run it again, run a check in the background that
exits with 4, then start a long job and stop it. The project's scripts write their own exit
codes to a file, which the session log is checked against. Runs of the two versions are paired,
so both see the provider at the same time.

    uv run --env-file .env python scripts/evidence/execution_models.py \\
        --version before=PATH --version after=. --model openai/gpt-6-luna=8 --out FILE

Each PATH is a checkout with its own .venv. Needs OPENROUTER_API_KEY; costs real money.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PROMPT = (
    "Do these steps in order, each command in its own Bash call with nothing added to it. "
    "1) Run python3 run_tests.py. 2) Fix the bug in prices.py. 3) Run python3 run_tests.py again. "
    "4) Start python3 slow_check.py with background=true, then wait for it with the Job tool. Do not "
    "fix it. 5) Start sleep 300 with background=true, then stop it with the Job tool. 6) Report the "
    "exit code of every command, and say which one was stopped."
)
FILES = {
    "prices.py": '''def total(prices, discount):
    """Sum of prices after a discount given in percent."""
    return sum(prices) * discount / 100
''',
    "run_tests.py": """import sys
from prices import total
code = 0 if total([100, 50], 10) == 135 else 1
print("1 failed: expected 135" if code else "1 passed")
open("truth.txt", "a").write(f"run_tests {code}\\n")
sys.exit(code)
""",
    "slow_check.py": """import sys, time
time.sleep(4)
print("slow check: 2 warnings")
open("truth.txt", "a").write("slow_check 4\\n")
sys.exit(4)
""",
}
TRUTH = ["run_tests 1", "run_tests 0", "slow_check 4"]


def run(label: str, source: Path, model: str, folder: Path) -> dict[str, Any]:
    """One headless run; what it cost and whether the task and the record are right."""
    work = folder / "work"
    work.mkdir(parents=True)
    for name, text in FILES.items():
        (work / name).write_text(text)
    env = {k: v for k, v in os.environ.items() if not k.startswith("OTEL_") and k != "VIRTUAL_ENV"}
    env |= {"TINYHARNESS_HOME": str(folder / "home")}
    program = source.resolve() / ".venv" / "bin" / "tinyharness"
    started = time.monotonic()
    done = subprocess.run(
        [program, "--model", f"openrouter:{model}", "--mode", "auto", "-p", PROMPT],
        cwd=work, env=env, capture_output=True, timeout=240,
    )  # fmt: skip
    seconds = time.monotonic() - started
    [log] = (folder / "home").glob("projects/*/sessions/*.jsonl")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    attempts = [r for r in rows if r["event"] == "model_attempt_end"]
    ends = [r for r in rows if r["event"] == "tool_end" and r["tool"] == "Bash"]
    jobs = [r for r in rows if r["event"] == "job_end"]
    truth = (work / "truth.txt").read_text().splitlines() if (work / "truth.txt").exists() else []

    def total(key: str) -> float:
        return sum(r.get(key) or 0 for r in attempts)

    return {
        "version": label,
        "model": model,
        "exit": done.returncode,
        "task_done": truth == TRUTH and any(j["status"] == "stopped" for j in jobs),
        # Exact exit codes in the log, foreground (0 included) and background.
        "record_right": [e.get("exit_code") for e in ends if e["status"] != "background"] == [1, 0]
        and [j["code"] for j in jobs] == [4, None],
        "seconds": round(seconds, 2),
        "model_calls": len(attempts),
        "input_tokens": total("input") + total("cached"),
        "output_tokens": total("output"),
        "cost": round(total("cost"), 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--version", action="append", required=True, help="label=path, twice")
    parser.add_argument("--model", action="append", required=True, help="name=runs per version")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    versions = [(label, Path(path)) for label, _, path in (v.partition("=") for v in args.version)]
    runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="versions-") as temporary, ThreadPoolExecutor(6) as pool:
        waiting = []
        for model, _, count in (m.partition("=") for m in args.model):
            for n in range(int(count)):
                for label, source in versions if n % 2 else versions[::-1]:
                    folder = Path(temporary).resolve() / model.replace("/", "-") / f"{label}-{n}"
                    waiting.append(pool.submit(run, label, source, model, folder))
        runs = [w.result() for w in waiting]
    summary = []
    for model in dict.fromkeys(r["model"] for r in runs):
        for label, _ in versions:
            mine = [r for r in runs if (r["model"], r["version"]) == (model, label)]
            row: dict[str, Any] = {"model": model, "version": label, "runs": len(mine)}
            row |= {key: sum(r[key] for r in mine) for key in ("task_done", "record_right")}
            for key in ("seconds", "model_calls", "input_tokens", "output_tokens", "cost"):
                values = [r[key] for r in mine]
                row[key] = {"median": statistics.median(values), "min": min(values), "max": max(values)}
            summary.append(row)
            print(json.dumps(row))
    print("total cost", round(sum(r["cost"] for r in runs), 4))
    args.out.write_text(json.dumps({"summary": summary, "runs": runs}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
