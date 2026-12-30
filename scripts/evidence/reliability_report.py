"""Builds docs/evidence/reliability.html from the results in docs/evidence/reliability.json.

    uv run python scripts/evidence/reliability_report.py --merge <folder of results>   # new results
    uv run python scripts/evidence/reliability_report.py                               # the page only

Every figure on the page comes from the results; the text around them is in reliability.html.in.
"""

import argparse
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
DOCS = HERE.parents[1] / "docs" / "evidence"
KEEP = [
    "agent",
    "model",
    "task",
    "repeat",
    "done",
    "passed",
    "checks",
    "missed",
    "exit",
    "timed_out",
    "seconds",
    "memory_mb",
    "requests",
    "refused",
    "overflows",
    "over_budget",
    "input",
    "cached",
    "written",
    "output",
    "cost",
]


def merge(folder: Path) -> dict[str, Any]:
    """One file from what versus.py, versus_faults.py, stress.py and caching.py wrote."""
    runs: list[dict[str, Any]] = []
    tools: dict[str, str] = {}
    for path in sorted(folder.glob("bench/*.json")):
        report = json.loads(path.read_text())
        tools |= report["versions"]
        runs += [{k: r[k] for k in KEEP} for r in report["runs"]]
    runs.sort(key=lambda r: (r["model"], r["task"], r["agent"], r["repeat"]))
    faults = json.loads((folder / "faults.json").read_text())
    stress = {}
    for when in ("before", "after"):
        rows: dict[str, dict[str, int]] = {}
        for path in sorted(folder.glob(f"stress-{when}/*.json")):
            for run in json.loads(path.read_text())["runs"]:
                row = rows.setdefault(run["scenario"], dict.fromkeys(("runs", "ok", "requests", "faults"), 0))
                row["runs"] += 1
                row["ok"] += run["ok"]
                row["requests"] += run["requests"]
                row["faults"] += sum(run["faults"].values())
        stress[when] = rows
    caching = {
        f"{model}-{when}": json.loads((folder / f"cache-{model}-{when}.json").read_text())["runs"]
        for model in ("sonnet", "luna")
        for when in ("before", "after")
    }
    return {
        "versions": tools,
        "runs": runs,
        "cases": faults["cases"],
        "faults": faults["faults"],
        "harm": faults["harm"],
        "stress": stress,
        "caching": caching,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--merge", type=Path)
    args = parser.parse_args()
    data = DOCS / "reliability.json"
    if args.merge:
        data.write_text(json.dumps(merge(args.merge), indent=1) + "\n")
    page = (HERE / "reliability.html.in").read_text()
    compact = json.dumps(json.loads(data.read_text()), separators=(",", ":")).replace("</", "<\\/")
    (DOCS / "reliability.html").write_text(page.replace("/*DATA*/null", compact))


if __name__ == "__main__":
    main()
