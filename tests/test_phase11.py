"""Check expanded fixtures and the accounting controls without live inference."""

import json
from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/evidence"))
    import phase11_tasks

    return phase11_tasks


def test_expanded_suite_has_30_distinct_tasks_and_three_repetitions(suite):
    from phase1_cli import HARNESSES
    from phase1_report import schedule

    assert Counter(task.domain for task in suite.FIXTURES.values()) == dict.fromkeys(
        ("coding", "operations", "research"), 10
    )
    assert suite.FIXTURES.keys().isdisjoint(suite.PILOT)
    matrix = list(schedule(HARNESSES, suite.FIXTURES, 3, 42))
    assert len(matrix) == len(set(matrix)) == 360
    assert Counter(name for _, _, name in matrix) == dict.fromkeys(HARNESSES, 90)


def test_every_fixture_accepts_expected_state_and_rejects_broken_controls(suite, tmp_path):
    for name, fixture in (suite.FIXTURES | suite.PILOT).items():
        workspace = tmp_path / name
        workspace.mkdir()
        for filename, text in fixture.files.items():
            (workspace / filename).write_bytes(text.encode())
        observed = {"finish": "stop", "answer": fixture.answer, "read_outcomes": [False, True]}
        if fixture.change:
            path, content = fixture.change
            assert not suite.grade_fixture(fixture, observed, workspace)["workspace"], name
            (workspace / path).write_bytes(content.encode())
        assert all(suite.grade_fixture(fixture, observed, workspace).values()), name
        if fixture.structured:
            assert all(filename in fixture.prompt for filename in fixture.files), name
            wrong = json.loads(fixture.answer)
            key = next(iter(wrong))
            wrong[key] = []
            assert not suite.grade_fixture(fixture, {**observed, "answer": json.dumps(wrong)}, workspace)[
                "answer"
            ], name
        else:
            assert not suite.grade_fixture(fixture, {**observed, "answer": "wrong"}, workspace)["answer"], (
                name
            )
        if fixture.expect_read_error:
            assert not suite.grade_fixture(fixture, {**observed, "read_outcomes": [True]}, workspace)[
                "read_recovery"
            ]


def test_relay_records_request_sizes_without_retaining_fixture_content(suite):
    from phase1_compare import Relay

    relay = Relay("", "model")
    tool = {"function": {"name": "read", "description": "fixture-secret"}}
    messages = [{"role": "system", "content": "fixture-secret"}, {"role": "user", "content": "hello"}]
    first = relay.prepare({"model": "model", "messages": messages, "tools": [tool]})
    assert first["purpose"] == "first_task"
    assert first["component_bytes"]["system"] > 0
    assert first["component_bytes"]["tools"] > 0
    assert first["component_bytes"]["tool"] == 0
    next_call = relay.prepare(
        {
            "model": "model",
            "messages": [*messages, {"role": "tool", "content": "fixture-secret"}],
            "tools": [tool],
        }
    )
    assert next_call["purpose"] == "later_task"
    assert next_call["component_bytes"]["system"] == first["component_bytes"]["system"]
    assert next_call["component_bytes"]["tool"] > 0
    assert "fixture-secret" not in json.dumps(relay.calls)


def test_token_attribution_reconciles_matched_and_unmatched_calls(suite):
    from phase11_analysis import attribution

    def row(values):
        return {
            "tokens": [sum(n for _, n in values), 0],
            "calls": [
                {"purpose": purpose, "usage": [n, 0], "component_bytes": {"system": 4}}
                for purpose, n in values
            ],
        }

    ours = row([("calibration", 15), ("first_task", 40), ("later_task", 45), ("later_task", 46)])
    pi = row([("first_task", 25), ("later_task", 29)])
    complete, totals, first, later = attribution([(ours, pi), ({**ours, "tokens": None}, pi)])
    assert complete == 1
    assert totals["first_task"] == 15
    assert totals["later_matched"] == 16
    assert totals["later_unmatched"] == 46
    assert totals["later_task"] == totals["later_matched"] + totals["later_unmatched"]
    assert sum(totals[key] for key in ("calibration", "auxiliary", "first_task", "later_task")) == 92
    assert first["system"] == 0 and later["system"] == 4


def test_cross_file_holdouts_distinguish_copying_from_runtime_reads(suite, tmp_path, monkeypatch):
    """Check that the oracle catches coupling to the current working directory."""
    import runpy

    from phase11_hosted import CROSS_FILE

    monkeypatch.chdir(tmp_path)
    for name, fixture in CROSS_FILE.items():
        workspace = tmp_path / name
        workspace.mkdir()
        for filename, text in fixture.files.items():
            (workspace / filename).write_text(text, newline="\n")
        path, expected = fixture.change
        source = workspace / path
        observed = {"finish": "stop", "answer": fixture.answer}
        assert not suite.grade_fixture(fixture, observed, workspace)["workspace"]
        source.write_text(expected, newline="\n")
        assert all(suite.grade_fixture(fixture, observed, workspace).values())
        functions = runpy.run_path(str(source))
        if "retry_delay" in functions:
            (workspace / "release.txt").unlink()
            assert functions["retry_delay"]() == 7
        else:
            assert functions["batch_limit"]() == 24
            (workspace / "policy.txt").write_text("17\n", newline="\n")
            assert functions["batch_limit"]() == 17


def test_runtime_fixture_grades_equivalent_utf8_reads_without_weakening_workspace_checks(suite, tmp_path):
    from phase11_hosted import CROSS_FILE, grade_runtime_read

    fixture = CROSS_FILE["code-cross-file-runtime"]
    name, expected = fixture.change
    for filename, contents in fixture.files.items():
        (tmp_path / filename).write_text(contents, newline="\n")
    result = {"finish": "stop", "answer": fixture.answer}
    path = tmp_path / name
    path.write_text(expected.replace("read_text()", 'read_text(encoding="utf-8")'), newline="\n")
    assert not suite.grade_fixture(fixture, result, tmp_path)["workspace"]
    assert all(grade_runtime_read(fixture, result, tmp_path).values())
    (tmp_path / "policy.txt").write_text("88\n", newline="\n")
    assert not grade_runtime_read(fixture, result, tmp_path)["workspace"]
    (tmp_path / "policy.txt").write_text("24\n", newline="\n")
    path.write_text(expected.replace("int(POLICY.read_text().strip())", "24"), newline="\n")
    assert not grade_runtime_read(fixture, result, tmp_path)["workspace"]


def test_compaction_finish_oracle_rejects_stale_final_release_and_missing_checkpoint(suite, tmp_path):
    from compaction_finish import fixture, grade

    sources = fixture(tmp_path)
    (tmp_path / "receipt.txt").write_text("seal-38\n")
    final = tmp_path / "deploy.txt"
    final.write_text("site=cobalt-17\nrelease=R-19\nstatus=blocked\n")
    phases = [
        {
            "session": "same-session",
            "resumed": i > 0,
            "compacted": i < 2,
            "prior_checkpoints": int(i > 0),
            "handoff_tools": ["Write", "Read"] if i == 2 else [],
            "mutations": [["receipt.txt"], [], ["deploy.txt"]][i],
            "finish": "stop",
            "handoff_exists": i == 2,
            "receipt_sha256": "unchanged",
        }
        for i in range(3)
    ]
    assert all(grade(tmp_path, sources, phases).values())
    phases[1]["mutations"].append("receipt.txt")
    assert not grade(tmp_path, sources, phases)["only_required_mutations"]
    phases[1]["mutations"].clear()
    final.write_text("site=cobalt-17\nrelease=R-18\nstatus=blocked\n")
    assert not grade(tmp_path, sources, phases)["handoff_verified"]
    phases[1]["prior_checkpoints"] = 0
    assert not grade(tmp_path, sources, phases)["checkpoint_loaded_on_each_resume"]
    phases[2]["handoff_tools"] = ["Read", "Write"]
    assert not grade(tmp_path, sources, phases)["final_worker_read_back_handoff"]


def test_retry_only_replaces_pairs_with_two_provider_rejections(suite):
    from retry_hosted_pairs import blocked_keys

    def row(task, harness, status, error=True):
        return {
            "model": "m",
            "repeat": 1,
            "task": task,
            "harness": harness,
            "calls": [{"status": status}],
            "error": "exit_1" if error else None,
            "tokens": None if error else [1, 1],
        }

    report = {
        "harnesses": ["full", "scoped"],
        "runs": [
            row("blocked", "full", 403),
            row("blocked", "scoped", 403),
            row("split", "full", 403),
            row("split", "scoped", 200, False),
            row("other", "full", 429),
            row("other", "scoped", 429),
        ],
    }
    assert blocked_keys(report) == {("m", 1, "blocked")}
