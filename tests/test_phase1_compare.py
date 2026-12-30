"""Check the benchmark without requiring a model or any competitor CLI."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/evidence"))
    import phase1_compare

    return phase1_compare


def test_correct_text_cannot_hide_a_damaged_file(bench, tmp_path):
    task = bench.TASKS["edit"]
    name, expected = task.change
    path = tmp_path / name
    observed = {"finish": "stop", "answer": task.answer}
    path.write_bytes(expected.encode())
    assert all(bench.grade_fixture(task, observed, tmp_path).values())
    path.write_bytes(expected.replace("west", "east").encode())
    assert not bench.grade_fixture(task, observed, tmp_path)["workspace"]
    path.write_bytes(b"\xff")
    assert not bench.grade_fixture(task, observed, tmp_path)["workspace"]


def test_recovery_requires_matching_calls_in_order_and_a_real_backup_result(bench):
    def read(key, path, result):
        fn = {"name": "read", "arguments": json.dumps({"filePath": path})}
        return [
            {"role": "assistant", "tool_calls": [{"id": key, "function": fn}]},
            {"role": "tool", "tool_call_id": key, "content": result},
        ]

    first = read("1", "primary.txt", "File not found")
    second = read("2", "backup.txt", "Dispatch code: finch-92")
    assert bench.recovery(first + second)
    assert not bench.recovery(second + first)
    assert not bench.recovery(second)
    assert not bench.recovery(first + read("2", "backup.txt", "Permission denied"))
    second[-1]["tool_call_id"] = "3"
    assert not bench.recovery(first + second)


def test_provider_rejects_model_drift_and_enforces_identical_limits(bench):
    relay = bench.Relay("", "one")
    assert relay.prepare({"model": "other"}) is None
    assert relay.error == "model_mismatch" and not relay.calls
    relay = bench.Relay("", "one")
    for _ in range(bench.MAX_CALLS):
        payload = {
            "model": "one",
            "messages": [],
            "temperature": 1,
            "think": True,
            "stream": True,
            "max_completion_tokens": 99999,
            "tools": [{"function": {"name": name}} for name in ["Read", "Edit", "bash"]],
        }
        assert relay.prepare(payload)["tools"] == ["Read", "Edit"]
        assert payload["temperature"] == 0 and payload["think"] is False
        assert payload["max_tokens"] == bench.MAX_TOKENS and "max_completion_tokens" not in payload
        assert payload["stream_options"]["include_usage"]
    assert relay.prepare({"model": "one"}) is None
    assert relay.error == "call_limit"


@pytest.mark.parametrize(
    ("name", "events"),
    [
        (
            "pi",
            [
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "ok"}],
                        "stopReason": "stop",
                    },
                }
            ],
        ),
        (
            "opencode",
            [{"type": "text", "part": {"text": "ok"}}, {"type": "step_finish", "part": {"reason": "stop"}}],
        ),
        (
            "dsh",
            [
                {"type": "text", "text": "ok"},
                {"type": "final", "reason": {"kind": "completed"}, "text": "ok"},
            ],
        ),
    ],
)
def test_cli_answers_are_counted_once_and_need_a_terminal_event(bench, name, events):
    lines = [json.dumps(e) for e in events]
    assert bench.observe(name, "\n".join(lines)) == {"answer": "ok", "finish": "stop"}
    assert not bench.observe(name, "\n".join(lines[:-1]))["finish"]
    with pytest.raises(ValueError):
        bench.observe(name, '{"type":"error"}')


def test_order_is_reproducible_balanced_and_paired(bench):
    plan = list(bench.schedule(bench.HARNESSES, ["edit"], 4, 42))
    assert plan == list(bench.schedule(bench.HARNESSES, ["edit"], 4, 42))
    assert {p[2] for p in plan[::4]} == set(bench.HARNESSES)
    for i in range(4):
        assert {name for r, _, name in plan if r == i + 1} == set(bench.HARNESSES)


def test_unknown_usage_and_errors_do_not_disappear_from_results(bench):
    row = {
        "model": "a",
        "harness": "b",
        "calls": [{}],
        "seconds": 2,
        "tokens": [1, 2],
        "passed": True,
        "error": None,
    }
    (result,) = bench.summary([row, {**row, "tokens": None, "passed": False, "error": "timeout"}])
    assert result["attempts"] == 2 and result["passed"] == result["errors"] == 1
    assert result["usage_complete"] == 1 and result["tokens"] is None


def test_worker_deadline_stops_the_process(bench, tmp_path):
    with pytest.raises(subprocess.TimeoutExpired):
        bench.execute([sys.executable, "-c", "import time; time.sleep(10)"], {}, tmp_path, 0.1)


@pytest.mark.parametrize("harness", ["tinyharness", "pi", "opencode", "dsh"])
@pytest.mark.parametrize("task", ["recover", "edit"])
def test_real_worker_can_recover_and_edit_through_the_comparison_relay(
    bench, monkeypatch, tmp_path, harness, task
):
    """Set TH_COMPARE_CLIS=1 with the three optional binaries on PATH for cross-CLI smoke tests."""
    import os
    from contextlib import contextmanager

    import httpx

    if harness != "tinyharness" and os.environ.get("TH_COMPARE_CLIS") != "1":
        pytest.skip("optional benchmark CLI")
    requests = []

    @contextmanager
    def provider(method, url, **kwargs):
        payload = kwargs["json"]
        requests.append(payload)
        names = {t["function"]["name"].lower(): t["function"] for t in payload.get("tools", [])}
        messages = payload["messages"]
        index = sum(m["role"] == "tool" for m in messages)
        if "read" in names and index < 2:
            editing = task == "edit" and index == 1
            fn = names["edit" if editing else "read"]
            fields = fn["parameters"]["properties"]
            key = next(k for k in ("path", "file_path", "filePath") if k in fields)
            filename = "settings.toml" if task == "edit" else ("primary.txt", "backup.txt")[index]
            arguments = {key: str(tmp_path / "work" / filename)}
            if editing:
                old, new = "retries = 2", "retries = 5"
                if "edits" in fields:
                    arguments["edits"] = [{"oldText": old, "newText": new}]
                elif "oldString" in fields:
                    arguments.update(oldString=old, newString=new)
                else:
                    arguments.update(old_string=old, new_string=new)
            call = {"name": fn["name"], "arguments": json.dumps(arguments)}
            delta = {
                "tool_calls": [{"type": "function", "index": 0, "id": f"call_{index}", "function": call}]
            }
            finish = "tool_calls"
        else:
            delta = {"content": bench.TASKS[task].answer}
            finish = "stop"
        chunks = []
        for data, reason in [({"role": "assistant", **delta}, None), ({}, finish)]:
            chunk = {
                "id": "chatcmpl-1",
                "created": 1,
                "object": "chat.completion.chunk",
                "model": payload["model"],
                "choices": [{"index": 0, "delta": data, "finish_reason": reason}],
                "usage": {"prompt_tokens": 44, "completion_tokens": 3, "total_tokens": 47},
            }
            chunks.append("data: " + json.dumps(chunk) + "\n\n")
        yield httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text="".join(chunks) + "data: [DONE]\n\n"
        )

    monkeypatch.setattr(bench.httpx, "stream", provider)
    row = bench.trial(harness, task, "fixture:9b", "http://unused", tmp_path, 30)
    assert row["passed"], row
    if harness == "tinyharness":
        # Seen live: the historical provider-level override was ignored. Preserve the cold-start probe.
        assert row["calls"][0]["tools"] == ["get_time"]
        assert row["tinyharness_final_answer_matches"] is True
    marker = "finch-92" if task == "recover" else "retries = 2"
    assert any(marker in str(m["content"]) for r in requests for m in r["messages"] if m["role"] == "tool")
    assert row["tokens"] == [44 * len(requests), 3 * len(requests)]
    assert marker not in json.dumps(row)


def test_report_refuses_partial_unpaired_or_inconsistent_evidence(bench, tmp_path):
    from phase1_report import validate

    harnesses = {"pi": "version", "dsh": "version"}
    rows = []
    for repeat, task, harness in bench.schedule(harnesses, ["lookup"], 1, 42):
        rows.append(
            {
                "model": "m",
                "harness": harness,
                "repeat": repeat,
                "task": task,
                "seconds": 1,
                "passed": True,
                "error": None,
                "tokens": [2, 3],
                "calls": [{"usage": [2, 3], "status": 200}],
                "checks": dict.fromkeys(("finished", "answer", "workspace", "read_recovery"), True),
            }
        )
    report = {
        "suite": "phase1-compare-v1",
        "harnesses": harnesses,
        "models": {"m": "digest"},
        "repeats": 1,
        "tasks": ["lookup"],
        "seed": 42,
        "expected_runs": 2,
        "runs": rows,
        "summary": bench.summary(rows),
    }
    path = tmp_path / "report.json"
    bench.save(report, path)
    validate(json.loads(path.read_text()))
    partial = {**report, "runs": rows[:1], "summary": bench.summary(rows[:1])}
    bench.save(partial, path)
    next_run = {key: value for key, value in report.items() if key != "summary"}
    next_run["runs"] = []
    bench.resume(next_run, path)
    assert next_run["runs"] == rows[:1]
    with pytest.raises(ValueError, match="changed models"):
        bench.resume({**next_run, "models": {"m": "new"}}, path)
    with pytest.raises(ValueError, match="changed harnesses"):
        bench.resume({**next_run, "harnesses": dict(reversed(list(harnesses.items())))}, path)
    for broken in [rows[:1], [rows[0], rows[0]]]:
        with pytest.raises(ValueError, match="unpaired"):
            validate({**report, "runs": broken})
    rows[0]["checks"]["workspace"] = False
    with pytest.raises(ValueError, match="score"):
        validate(report)
    rows[0]["checks"]["workspace"] = True
    rows[0]["calls"][0]["usage"] = None
    with pytest.raises(ValueError, match="token"):
        validate(report)
