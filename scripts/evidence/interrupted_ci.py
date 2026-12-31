"""Compare the SDK CI recovery demo against uninterrupted live-model controls."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "interrupted_ci" / "run.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ollama:qwen3.5:9b")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = []
    with tempfile.TemporaryDirectory(prefix="tinyharness-ci-evidence-") as temp:
        for scenario in ("short", "long"):
            for interrupted in (True, False):
                report = Path(temp) / "run.json"
                command = [
                    sys.executable,
                    str(EXAMPLE),
                    "--model",
                    args.model,
                    "--scenario",
                    scenario,
                    "--out",
                    str(report),
                ]
                if not interrupted:
                    command.append("--baseline")
                subprocess.run(command, check=True, timeout=900)
                results.extend(json.loads(report.read_text()))
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
