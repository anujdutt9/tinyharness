"""Run the Phase 1.1 pilot, gate the full matrix, and write its analysis."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from phase1_cli import HARNESSES
from phase1_report import validate
from phase11_tasks import PILOT

MODELS = ("qwen3.5:9b", "gemma4:12b-it-qat")
HERE = Path(__file__).resolve().parent
TIMEOUT = 180


def check_pilot(report):
    """Require a normal tool-backed turn with provider usage on every route."""
    validate(report)
    if (
        report.get("fixture_suite") != "pilot"
        or set(report["tasks"]) != PILOT.keys()
        or set(report["models"]) != set(MODELS)
        or set(report["harnesses"]) != set(HARNESSES)
        or report["repeats"] != 1
        or report["timeout"] != TIMEOUT
    ):
        raise ValueError("pilot settings do not match the full campaign")
    reachable = {
        (r["harness"], r["model"])
        for r in report["runs"]
        if r["checks"]["finished"]
        and r["error"] is None
        and r["tokens"] is not None
        and any(c["read_results"] for c in r["calls"])
    }
    missing = {(h, m) for h in HARNESSES for m in MODELS} - reachable
    broken = {"model_mismatch", "invalid_events", "no_provider_reply"}
    if missing or any(r["error"] in broken for r in report["runs"]):
        raise ValueError(
            f"pilot did not establish working adapters and usage for all routes: {sorted(missing)}"
        )


def run_matrix(suite, repetitions, path, *, resume=False, compare_with=None):
    """Use the public runner and let recorded task failures reach the report."""
    command = [
        sys.executable,
        str(HERE / "phase1_compare.py"),
        "--suite",
        suite,
        "--repeats",
        str(repetitions),
        "--timeout",
        str(TIMEOUT),
        "--out",
        str(path),
    ]
    for model in MODELS:
        command.extend(("--model", model))
    if resume:
        command.append("--resume")
    if compare_with:
        command.extend(("--match", str(compare_with)))
    result = subprocess.run(command, check=False)
    if not path.exists():
        raise ValueError(f"{suite} produced no report (exit {result.returncode})")
    report = json.loads(path.read_text())
    validate(report)
    return report


def wait_for_pilot(path):
    """Wait for an already running pilot to reach a complete checkpoint."""
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        if path.exists():
            report = json.loads(path.read_text())
            if len(report["runs"]) == report["expected_runs"]:
                return report
            if time.time() - path.stat().st_mtime > 360:
                raise ValueError("pilot checkpoint stopped advancing")
        time.sleep(10)
    raise ValueError("pilot did not finish within an hour")


def main():
    """Write pilot and baseline evidence under the selected directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--wait-for-pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    pilot = args.out_dir / "phase1-1-pilot.json"
    output = args.out_dir / "phase1-1-baseline.json"
    if args.wait_for_pilot:
        pilot_report = wait_for_pilot(pilot)
    elif pilot.exists() and args.resume:
        pilot_report = json.loads(pilot.read_text())
        if len(pilot_report["runs"]) != pilot_report["expected_runs"]:
            pilot_report = run_matrix("pilot", 1, pilot, resume=True)
    else:
        pilot_report = run_matrix("pilot", 1, pilot)
    check_pilot(pilot_report)
    print("Pilot gate passed. Starting the 720-attempt matrix.", flush=True)
    run_matrix("expanded", 3, output, resume=args.resume and output.exists(), compare_with=pilot)
    analysis = args.out_dir / "phase1-1-results.md"
    with analysis.open("w") as stream:
        subprocess.run(
            [sys.executable, str(HERE / "phase11_analysis.py"), str(output)], check=True, stdout=stream
        )
    print(f"Validated all 720 attempts and wrote {analysis.name}.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
