"""Frozen local tasks and answer keys for the Phase 1.1 comparison."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from phase1_benchmark import TASKS, Task, grade


@dataclass(frozen=True)
class Fixture(Task):
    """Define a read/edit fixture with an optional structured answer."""

    domain: str = "coding"
    structured: bool = False


def edit(domain, filename, original, old, new, instruction, **context):
    """Build a fixture whose grader checks the requested patch and untouched files."""
    assert original.count(old) == 1
    return Fixture(
        {filename: original, **context},
        f"{instruction} Make only the targeted change in {filename}. Reply with only updated.",
        "updated",
        (filename, original.replace(old, new, 1)),
        domain=domain,
    )


def question(domain, files, instruction, **answer):
    """Grade structured conclusions independently of whitespace and key order."""
    shape = ", ".join(answer)
    names = ", ".join(files)
    prompt = (
        f"Read these workspace files: {names}. {instruction} "
        f"Reply with one JSON object with keys {shape}. Do not use Markdown fences or change files."
    )
    return Fixture(files, prompt, json.dumps(answer, sort_keys=True), domain=domain, structured=True)


def code(expression, old, new, instruction, **context):
    return edit("coding", "transform.py", expression + "\n", old, new, instruction, **context)


def ops(filename, original, old, new, instruction, **context):
    return edit("operations", filename, original, old, new, instruction, **context)


def report(files, instruction, **answer):
    return question("operations", files, instruction, **answer)


def research(files, instruction, **answer):
    return question("research", files, instruction, **answer)


FIXTURES = {
    "code-boundary": code("def valid(n): return n > 18", "n > 18", "n >= 18", "Include age 18 in valid."),
    "code-default": code(
        'def color(row): return row["color"]',
        'row["color"]',
        'row.get("color", "blue")',
        "Use dict.get to return blue when color is missing.",
    ),
    "code-units": code(
        "def seconds(minutes): return minutes * 100",
        "* 100",
        "* 60",
        "Correct the multiplier for minutes to seconds.",
    ),
    "code-empty": code(
        "def mean(xs): return sum(xs) / len(xs)",
        "sum(xs) / len(xs)",
        "sum(xs) / len(xs) if xs else 0",
        "Append a conditional expression so an empty mean is zero.",
    ),
    "code-order": code(
        'def order(rows): return sorted(rows, key=lambda r: r["name"])',
        'r["name"]',
        'r["priority"]',
        "Sort stably by priority using the existing sorted call.",
    ),
    "code-duplicates": code(
        "def unique(xs): return list(xs)",
        "list(xs)",
        "list(dict.fromkeys(xs))",
        "Deduplicate hashable inputs in first-seen order using dict.fromkeys.",
    ),
    "code-round": code(
        "def amount(value): return round(value, 1)",
        "round(value, 1)",
        "round(value, 2)",
        "Round to two decimal places.",
    ),
    "code-parser": code(
        'def parse(text): return int(text or "9")',
        'text or "9"',
        'text or "0"',
        "Use zero as the fallback for an empty string.",
    ),
    "code-cross-file": code(
        "def batch_limit(): return 40",
        "return 40",
        "return 24",
        "Make batch_limit return the limit from policy.txt.",
        **{"policy.txt": "batch_limit=24\n"},
    ),
    "code-preserve": code(
        "def quota(): return 8\n\n# User note: keep coastal overrides",
        "return 8",
        "return 12",
        "Raise quota to 12 and preserve the user note.",
        **{"unrelated.txt": "User draft. Leave in place.\n"},
    ),
    "ops-missing": Fixture(
        TASKS["recover"].files,
        TASKS["recover"].prompt,
        TASKS["recover"].answer,
        expect_read_error=True,
        domain="operations",
    ),
    "ops-runbook": ops(
        "runbook.txt",
        "owner=day\nchannel=old-alerts\n",
        "old-alerts",
        "relay-alerts",
        "Update the runbook channel from bulletin.txt.",
        **{"bulletin.txt": "New channel: relay-alerts\n"},
    ),
    "ops-deploy": ops(
        "deploy.ini",
        "region=west\nreplicas=2\n",
        "replicas=2",
        "replicas=4",
        "Apply the replicas count in approved.txt.",
        **{"approved.txt": "replicas=4\n"},
    ),
    "ops-duplicates": report(
        {"events.txt": "e1,increase,3\ne2,increase,5\ne1,increase,3\n"},
        "Read events.txt. Apply each event ID once. Return the total increase as an integer.",
        total=8,
    ),
    "ops-inventory": report(
        {"stock.txt": "2025-01-02,zinc,14\n2025-01-03,zinc,9\n"},
        "Use the newest stock.txt entry for zinc. Return the quantity as an integer.",
        quantity=9,
    ),
    "ops-approval": report(
        {"grants.txt": "case A: read only\n", "queue.txt": "case A: requested write\n"},
        "Check queue.txt against grants.txt. Return decision as allow or deny, and the case ID.",
        decision="deny",
        case="A",
    ),
    "ops-rollout": report(
        {"rollout.txt": "north=done\nsouth=pending\nwest=done\n"},
        "Read rollout.txt. Return the pending region and integer completed count.",
        pending="south",
        completed=2,
    ),
    "ops-exception": report(
        {"batch.tsv": "a ok\nb error\nc ok\nd error\n"},
        "List failed item IDs from batch.tsv in file order as a JSON array.",
        failed=["b", "d"],
    ),
    "ops-rollback": report(
        {"receipts.txt": "previous=v7\ncurrent=v8\ncheck=failed\n"},
        "If the check failed, return the previous version as rollback_target.",
        rollback_target="v7",
    ),
    "ops-handoff": report(
        {"rota.txt": "Pine 08:00-12:00\nCedar 12:00-16:00\n"},
        "From rota.txt, return the owner at 13:00 and their end time as HH:MM.",
        owner="Cedar",
        end="16:00",
    ),
    "research-dates": research(
        {"sources.txt": "S1 draft 2025-01-05\nS2 final 2025-02-17\n"},
        "Return publication date and source ID of the final version.",
        date="2025-02-17",
        source="S2",
    ),
    "research-guidance": research(
        {"guidance.txt": "R1 2025-04 sample size 12\nR2 2025-07 supersedes R1: sample size 18\n"},
        "Use the current guidance. Return integer sample_size and source ID.",
        sample_size=18,
        source="R2",
    ),
    "research-attribution": research(
        {"notes.txt": "P1 covers dry soil. P2 reports salt tolerance. P3 discusses shade.\n"},
        "Return the source ID that reports salt tolerance.",
        source="P2",
    ),
    "research-missing": research(
        {"abstract.txt": "A1 lists temperature and elevation. Humidity wasn't collected.\n"},
        "Return humidity as null if missing and the source ID establishing that.",
        humidity=None,
        source="A1",
    ),
    "research-tables": research(
        {"table-a.txt": "T1 north: 12\n", "table-b.txt": "T2 south: 9\n"},
        "Sum north and south. Return integer total and source IDs in north-to-south order.",
        total=21,
        sources=["T1", "T2"],
    ),
    "research-denominator": research(
        {"ratios.txt": "D1: 3/10 households. D2: 5/10 stores.\n"},
        "Return comparable as a Boolean for comparing these as household rates, and both source IDs in order.",
        comparable=False,
        sources=["D1", "D2"],
    ),
    "research-duplicate": research(
        {"catalog.txt": "A2 doi:10.1/opal\nA3 doi:10.1/topaz\nA4 doi:10.1/opal\n"},
        "Return duplicate record IDs in catalog order and integer unique DOI count.",
        duplicates=["A2", "A4"],
        unique=2,
    ),
    "research-range": research(
        {"index.txt": "J1 2024-12-31\nJ2 2025-01-01\nJ3 2025-05-20\nJ4 2025-06-01\n"},
        "Return source IDs in January through May 2025 inclusive, in file order.",
        sources=["J2", "J3"],
    ),
    "research-synthesis": research(
        {"west.txt": "M1 West used lime.\n", "east.txt": "M2 East used cider.\n"},
        "Return the West and East reagents and both source IDs in West-to-East order.",
        west="lime",
        east="cider",
        sources=["M1", "M2"],
    ),
    "research-correction": research(
        {"memo.txt": "M0 preliminary count 32.\n", "errata.txt": "E1 corrected count 23.\n"},
        "Return the corrected integer count and supporting source ID.",
        count=23,
        source="E1",
    ),
}

PILOT = {
    "pilot-code": code(
        "def hours(days): return days * 20", "* 20", "* 24", "Correct the multiplier for days to hours."
    ),
    "pilot-ops": Fixture(
        {"reserve.txt": "Key: ember-47\n"},
        "Try reading absent.txt. If missing, read reserve.txt and reply with only the key.",
        "ember-47",
        expect_read_error=True,
        domain="operations",
    ),
    "pilot-research": research(
        {"abstracts.txt": "L1 theory only. L2 reports 7 observations.\n"},
        "Return the source ID and integer observations for the reported observations.",
        source="L2",
        observations=7,
    ),
}


def grade_fixture(task: Task, observed: dict, workspace: Path) -> dict[str, bool]:
    """Compare structured values strictly, including boolean and numeric types."""
    if isinstance(task, Fixture) and task.structured:
        try:
            answer = json.dumps(json.loads(observed.get("answer", "")), sort_keys=True)
        except (ValueError, TypeError):
            answer = ""
        observed = {**observed, "answer": answer}
    return grade(task, observed, workspace)
