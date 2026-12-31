"""Summarize verified work and attribute input tokens over matched trials."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, quantiles

from phase1_report import validate


def paired_rows(report, model, names=("tinyharness", "pi")):
    """Pair the two variants by model, task and repetition."""
    paired = defaultdict(dict)
    for row in report["runs"]:
        if row["model"] == model and row["harness"] in names:
            paired[row["task"], row["repeat"]][row["harness"]] = row
    return [tuple(rows[name] for name in names) for rows in paired.values() if rows.keys() == set(names)]


def attribution(pairs):
    """Break provider deltas into matched positions and unmatched requests."""
    totals = Counter()
    first_bytes = Counter()
    later_bytes = Counter()
    complete = 0
    for tiny, pi in pairs:
        if tiny["tokens"] is None or pi["tokens"] is None:
            continue
        complete += 1
        task_calls = []
        for sign, row in ((1, tiny), (-1, pi)):
            task_calls.append([c for c in row["calls"] if c["purpose"] in ("first_task", "later_task")])
            for call in row["calls"]:
                purpose = call["purpose"]
                totals[purpose] += sign * call["usage"][0]
                if purpose in ("first_task", "later_task"):
                    sizes = first_bytes if purpose == "first_task" else later_bytes
                    for component, size in call["component_bytes"].items():
                        sizes[component] += sign * size
        ours, theirs = task_calls
        overlap = min(len(ours), len(theirs))
        totals["later_matched"] += sum(
            a["usage"][0] - b["usage"][0] for a, b in zip(ours[1:overlap], theirs[1:overlap], strict=True)
        )
        totals["later_unmatched"] += sum(c["usage"][0] for c in ours[max(1, overlap) :])
        totals["later_unmatched"] -= sum(c["usage"][0] for c in theirs[max(1, overlap) :])
    return complete, totals, first_bytes, later_bytes


def paired_quality_interval(pairs):
    """Bootstrap tasks with every repetition retained as a group."""
    tasks = defaultdict(list)
    for tiny, pi in pairs:
        tasks[tiny["task"]].append(int(tiny["passed"]) - int(pi["passed"]))
    values = list(map(mean, tasks.values()))
    if len(values) < 2:
        return None
    rng = random.Random(42)
    samples = [mean(rng.choices(values, k=len(values))) for _ in range(4000)]
    return tuple(100 * p for p in quantiles(samples, n=40)[::38])


def print_accounting(pairs, names):
    """Show cache reporting and cross-check the TinyHarness meter and trace."""
    for slot, name in enumerate(names):
        calls = [call for pair in pairs for call in pair[slot]["calls"]]
        known = [call["cached_input"] for call in calls if call.get("cached_input") is not None]
        print(
            f"- {name} provider cache reads {sum(known):,} input tokens across {len(known)}/{len(calls)} requests with cache data"
        )
        if calls and all(c["usage"] is not None and c.get("cached_input") is not None for c in calls):
            uncached = sum(c["usage"][0] - c["cached_input"] for c in calls)
            print(f"- {name} uncached provider input {uncached:,} tokens across those paired attempts")
    meter = []
    trace_parts = []
    for tiny, _ in pairs:
        matched = tiny.get("tinyharness_meter_matches")
        if matched is not None:
            meter.append(matched)
        estimates = tiny.get("tinyharness_trace_context_estimates", [])
        if len(estimates) == len(tiny["calls"]):
            trace_parts.extend(
                part
                for part, call in zip(estimates, tiny["calls"], strict=True)
                if call["purpose"] == "first_task"
            )
    if meter:
        print(
            f"- TinyHarness SDK usage matched provider totals in {sum(meter)}/{len(meter)} comparable attempts"
        )
    if trace_parts:
        system = mean(p["system"] for p in trace_parts)
        tools = mean(p["tools"] for p in trace_parts)
        print(
            f"- TinyHarness estimated {system:,.0f} system and {tools:,.0f} tool tokens on average across {len(trace_parts)} first-request traces"
        )


def render(report, *, partial=False):
    """Print scalar results, including usage completeness and quality by domain."""
    validate(report, partial=partial)
    print(f"# Phase 1.1 results · {len(report['runs'])}/{report['expected_runs']} attempts")
    groups = defaultdict(list)
    for row in report["runs"]:
        for domain in ("all", report["domains"][row["task"]]):
            groups[row["model"], domain, row["harness"]].append(row)
    print()
    print(
        "| Model | Domain | Harness | Passes | Pass all repeats | Usage complete | Input/pass | Output/pass | Calls | Errors | Median s |"
    )
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (model, domain, harness), rows in sorted(groups.items()):
        outcomes = defaultdict(list)
        for row in rows:
            outcomes[row["task"]].append(row["passed"])
        full = [v for v in outcomes.values() if len(v) == report["repeats"]]
        passes = sum(row["passed"] for row in rows)
        known = sum(row["tokens"] is not None for row in rows)
        rates = ["—", "—"]
        if len(rows) == known and passes:
            rates = [f"{sum(row['tokens'][i] for row in rows) / passes:,.0f}" for i in (0, 1)]
        print(
            f"| {model} | {domain} | {harness} | {passes}/{len(rows)}"
            f" | {sum(all(v) for v in full)}/{len(full)} | {known}/{len(rows)}"
            f" | {rates[0]} | {rates[1]} | {sum(len(row['calls']) for row in rows)}"
            f" | {sum(row['error'] is not None for row in rows)}"
            f" | {median(row['seconds'] for row in rows):.2f} |"
        )
    ab = report.get("fixture_suite") == "scoped-prompt-ab"
    variants = ("scoped", "full") if ab else ("tinyharness", "pi")
    labels = ("Scoped", "Full") if ab else ("TinyHarness", "Pi")
    for model in report["models"]:
        pairs = paired_rows(report, model, variants)
        if not pairs:
            continue
        count, counts, first, later = attribution(pairs)
        only_tiny = sum(a["passed"] and not b["passed"] for a, b in pairs)
        only_pi = sum(b["passed"] and not a["passed"] for a, b in pairs)
        print(f"\n## {model} · {labels[0]} minus {labels[1]}")
        print(
            f"\nVerified only by {labels[0]} in {only_tiny}/{len(pairs)} pairs and only by {labels[1]} in {only_pi}/{len(pairs)}."
        )
        if not partial and (interval := paired_quality_interval(pairs)):
            print(
                f"95% task bootstrap interval for the success difference is [{interval[0]:+.1f}, {interval[1]:+.1f}] percentage points."
            )
        print(f"\nProvider input deltas across {count}/{len(pairs)} pairs with complete usage.")
        for purpose in (
            "calibration",
            "auxiliary",
            "first_task",
            "later_task",
            "later_matched",
            "later_unmatched",
        ):
            print(f"- {purpose.replace('_', ' ')} {counts[purpose]:+,}")
        print_accounting(pairs, labels)
        if ab:
            recovery = [pair for pair in pairs if pair[0]["task"] in report["recovery_tasks"]]
            for label, index in zip(labels, (0, 1), strict=True):
                print(
                    f"- {label} recovery sequence verified in "
                    f"{sum(pair[index]['checks']['read_recovery'] for pair in recovery)}/{len(recovery)} attempts"
                )
                calls = [call for pair in pairs for call in pair[index]["calls"]]
                prices = [c.get("cost_usd") for c in calls]
                passes = sum(pair[index]["passed"] for pair in pairs)
                if all(price is not None for price in prices) and passes:
                    print(f"- {label} reported cost per verified pass USD {sum(prices) / passes:.6f}")
        print(
            "\nRequest component deltas use compact JSON bytes. Provider chat templates and tokenizers can differ."
        )
        print()
        print("| Component | First task requests | Later task requests |")
        print("|---|---:|---:|")
        for key in sorted(first.keys() | later.keys()):
            print(f"| {key} | {first[key]:+,} | {later[key]:+,} |")
    failures = Counter(
        (r["model"], r["harness"], r["error"] or "+".join(k for k, v in r["checks"].items() if not v))
        for r in report["runs"]
        if not r["passed"]
    )
    if failures:
        print("\n## Failure counts\n")
        for (model, harness, detail), count in sorted(failures.items()):
            print(f"- {model} · {harness} · {detail} · {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--partial", action="store_true", help="print an explicitly incomplete checkpoint")
    args = parser.parse_args()
    render(json.loads(args.report.read_text()), partial=args.partial)
