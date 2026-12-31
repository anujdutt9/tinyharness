"""Check a Phase 1 comparison and print matched task outcomes without rerunning models."""

import argparse
import json
import random
import statistics
from pathlib import Path


def schedule(harnesses, tasks, repeats, seed):
    """Rotate a seeded order to balance first position over each block."""
    order = list(harnesses)
    rng = random.Random(seed)
    rng.shuffle(order)
    cases = [(r + 1, task) for r in range(repeats) for task in tasks]
    rng.shuffle(cases)
    for i, (repeat, task) in enumerate(cases):
        offset = i % len(order)
        for harness in order[offset:] + order[:offset]:
            yield repeat, task, harness


def summary(runs):
    """Include all attempts, keeping missing usage out of token comparisons."""
    rows = []
    for model, harness in sorted({(r["model"], r["harness"]) for r in runs}):
        group = [r for r in runs if (r["model"], r["harness"]) == (model, harness)]
        complete = [r["tokens"] for r in group if r["tokens"] is not None]
        rows.append(
            {
                "model": model,
                "harness": harness,
                "attempts": len(group),
                "passed": sum(r["passed"] for r in group),
                "errors": sum(bool(r["error"]) for r in group),
                "median_seconds": round(statistics.median(r["seconds"] for r in group), 3),
                "calls": sum(len(r["calls"]) for r in group),
                "usage_complete": len(complete),
                "tokens": [sum(u[i] for u in complete) for i in range(2)]
                if len(complete) == len(group)
                else None,
            }
        )
    return rows


def validate(report, *, partial=False):
    """Refuse partial runs, inconsistent usage and scores that disagree with the checks."""
    if report["suite"] != "phase1-compare-v1":
        raise ValueError("expected a phase1-compare-v1 report")
    runs = report["runs"]
    plan = list(schedule(report["harnesses"], report["tasks"], report["repeats"], report["seed"]))
    expected = [(model, *item) for model in report["models"] for item in plan]
    actual = [(r["model"], r["repeat"], r["task"], r["harness"]) for r in runs]
    if (
        not expected
        or len(expected) != report["expected_runs"]
        or actual != (expected[: len(actual)] if partial else expected)
    ):
        raise ValueError("incomplete or unpaired run matrix")
    for row in runs:
        checks = row["checks"]
        if set(checks) != {"finished", "answer", "workspace", "read_recovery"}:
            raise ValueError("missing or unexpected grading checks")
        calls = row["calls"]
        if not row["error"] and not any(c["status"] == 200 for c in calls):
            raise ValueError("missing provider reply")
        if row["passed"] != (row["error"] is None and all(checks.values())):
            raise ValueError("score disagrees with checks")
        usage = [c["usage"] for c in calls]
        tokens = [sum(u[i] for u in usage) for i in range(2)] if usage and all(usage) else None
        if tokens != row["tokens"]:
            raise ValueError("token totals disagree with provider records")
    if summary(runs) != report["summary"]:
        raise ValueError("summary disagrees with attempts")


def render(report):
    """Compare every challenger with TinyHarness on the same task and repetition."""
    validate(report)
    for model in report["models"]:
        print(f"\n## {model}\n")
        rows = [r for r in report["runs"] if r["model"] == model]
        cases = {(r["task"], r["repeat"], r["harness"]): r for r in rows}
        print("| Harness | Passed | All repeats | Errors | Calls | Input | Output | Median s |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for item in report["summary"]:
            if item["model"] != model:
                continue
            name = item["harness"]
            reliable = sum(
                all(cases[task, r, name]["passed"] for r in range(1, report["repeats"] + 1))
                for task in report["tasks"]
            )
            prompt, completion = item["tokens"] or ("?", "?")
            print(
                f"| {name} | {item['passed']}/{item['attempts']} | {reliable}/{len(report['tasks'])} | "
                f"{item['errors']} | {item['calls']} | {prompt} | {completion} | {item['median_seconds']} |"
            )
        print()
        for row in rows:
            if not row["passed"]:
                reason = row["error"] or ", ".join(k for k, v in row["checks"].items() if not v)
                print(f"- {row['harness']} · {row['task']} · repeat {row['repeat']} · {reason}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    for path in parser.parse_args().reports:
        try:
            render(json.loads(path.read_text()))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            parser.error(f"{path}: {exc}")
