"""Retry only fully provider-blocked pairs against the recorded prompt and runtime."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import phase11_hosted as hosted
from phase1_report import summary, validate

from tinyharness.config import dotenv_values, read_auth


def blocked_keys(report):
    """Return pairs rejected with HTTP 403 in both arms and without usage."""
    counts = Counter()
    for row in report["runs"]:
        calls = row["calls"]
        if row["error"] and row["tokens"] is None and calls and all(c["status"] == 403 for c in calls):
            counts[row["model"], row["repeat"], row["task"]] += 1
    return {key for key, count in counts.items() if count == len(report["harnesses"])}


def main():
    """Save a complete matrix with retry provenance and preserve the input report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("--out must name a new file in an existing directory")
    original = args.original.read_bytes()
    report = json.loads(original)
    validate(report)
    if report["fixture_suite"] != "scoped-prompt-ab":
        parser.error("expected a scoped-prompt A/B report")
    if set(report["harnesses"].values()) != {hosted.compare.digest(hosted.compare.ROOT)}:
        parser.error("use the frozen runtime from the original report")
    system = hosted.compare.ROOT / "tinyharness/prompts/system.md"
    if hashlib.sha256(system.read_bytes()).hexdigest() != report.get("system_template_sha256"):
        parser.error("use the original system prompt template")
    pending = blocked_keys(report)
    if not pending:
        parser.error("no pairs with two provider rejections")
    key = (
        os.environ.get("OPENROUTER_API_KEY")
        or dotenv_values(Path.cwd() / ".env").get("OPENROUTER_API_KEY")
        or read_auth().get("openrouter")
    )
    if not key:
        parser.error("configure the original OpenRouter credential")
    hosted.HostedRelay.headers = {"Authorization": f"Bearer {key}"}
    hosted.compare.Relay = hosted.HostedRelay
    hosted.compare.MAX_CALLS = report["max_calls"]
    slots = [
        (i, (*record, row["harness"], report["accept_equivalent_runtime_read"]))
        for i, row in enumerate(report["runs"])
        if (record := (row["model"], row["repeat"], row["task"])) in pending
    ]
    report["retry"] = {"original_sha256": hashlib.sha256(original).hexdigest(), "replaced_indices": []}
    with concurrent.futures.ThreadPoolExecutor(max_workers=report["max_concurrent_trials"]) as pool:
        for (index, _), corrected in zip(
            slots, pool.map(hosted.trial, (item for _, item in slots)), strict=True
        ):
            report["runs"][index] = corrected
            report["retry"]["replaced_indices"].append(index)
            report["summary"] = summary(report["runs"])
            hosted.compare.save(report, args.out)
    validate(report)
    if any(report["runs"][index]["error"] for index, _ in slots):
        raise SystemExit("Some retries failed. See the new report.")


if __name__ == "__main__":
    main()
