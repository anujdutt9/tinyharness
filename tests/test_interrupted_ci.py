"""Run the SDK demo through its normal entry point with real worker deaths."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(os.name != "posix", reason="the demo verifies POSIX SIGKILL")
def test_ci_demo_recovers_once_with_and_without_compaction(tmp_path):
    entry = Path(__file__).resolve().parents[1] / "examples" / "interrupted_ci" / "run.py"
    report = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(entry), "--model", "scripted", "--out", str(report)],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    short, long = json.loads(report.read_text())
    for run, files, compactions in (
        (short, ["cursor.py"], 0),
        (long, ["cursor.py", "retry.py", "sync_cli.py"], 1),
    ):
        assert run["sigkill"] and run["recovery"] == "applied"
        assert run["dispatched_edits"] == run["applied_edits"] == files
        assert run["compactions"] == compactions
        assert run["verified_files"] and run["final_exit"] == 0
    assert "Saved compacted history restored." in result.stdout
