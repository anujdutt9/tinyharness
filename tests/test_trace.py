import asyncio
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import httpx
import pytest

from test_adapters import ANTHROPIC_STREAM, Server, client, run, sse
from test_resume import options, turn
from tinyharness import Session
from tinyharness.agent import telemetry
from tinyharness.agent.history import History, Message, ToolCall
from tinyharness.agent.request_trace import BODY_LIMIT, Attempt, context_parts, observe_turn
from tinyharness.agent.telemetry import TurnTrace
from tinyharness.agent.transcript import TRACE_SCHEMA, Transcript, trace_scope
from tinyharness.cli.app import main
from tinyharness.cli.trace import read_trace, render_trace
from tinyharness.events import Done, ToolResult
from tinyharness.llm.usage import Usage, UsageMeter, read_usage
from tinyharness.paths import state_dir
from tinyharness.tools.bash import command_failure

FIXTURES = Path(__file__).parent / "fixtures" / "trace"


def test_report_calculations_keep_attempts_windows_and_overlapping_work_separate():
    """Seen in Windows CI: Node's stdin needs UTF-8 for the report's Unicode labels."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to verify the offline report's JavaScript calculations")
    html = render_trace([], "calculations")
    script = html.split("<script>\n", 1)[1].split("const run = parseRun(records);", 1)[0]
    checks = """
      const assert = require("node:assert/strict");
      const failed = {input: 12, cached: 0};
      const success = {input: 55, cached: 20, output: 5};
      const call = {last: success, attempts: [failed, success], usage: {cost: .10, costSource: "estimated"}};
      assert.equal(tokensOf(call, failed).total, 12);
      assert.equal(tokensOf(call, failed).cost, undefined);
      assert.equal(tokensOf(call, failed).output, undefined);
      assert.equal(tokensOf(call).cost, .10);
      const retry = {attempts:[failed, {}], last:{}, usage:{aggregate:true, input:12, cost:.02}};
      assert.equal(tokensOf(retry).cost, undefined);
      assert.equal(callTotals(retry)[0].total, 12);
      assert.equal(callTotals(retry)[0].cost, .02);
      assert.equal(callTotals(retry)[0].cached, undefined);
      const small = {last: {input: 20, cached: 0}, attempts: []};
      const peak = largestRequest([call, small], c => c === call ? 1000 : 30);
      assert.equal(peak.tokens, 75);
      assert.equal(peak.usable, 1000);
      const later = {last: {input: 5, cached: 0}, attempts: []};
      assert.equal(largestRequest([later, call], c => c === call ? null : 30, true).call, later);
      const timing = timeBreakdown(
        [{start: 0, duration: 100}], [{start: 0, duration: 60}],
        [{start: 40, duration: 40}, {start: 50, duration: 40}],
      );
      assert.deepEqual(timing, {duration: 100, model: 40, tools: 50, other: 10});
      const background = parseRun([
        {event:"tool_start", tool:"Bash", tool_call:"c", model_call:"m"},
        {event:"job_start", job:"j1", tool_call:"c", model_call:"m"},
        {event:"tool_end", tool:"Bash", tool_call:"c", model_call:"m", status:"background", job:"j1"},
        {event:"job_end", job:"j1", job_status:"exited", exit_code:7},
      ]);
      const launched = background.tools.get("m/c");
      assert.equal(toolFailed(launched), false);
      assert.equal(toolSummary(launched), "background j1 · exited · exit code 7");
      assert.equal(problemsOf([launched], []).length, 1);
    """
    stub = "const document = {getElementById: () => ({textContent: '{\"records\": []}'})};\n"
    subprocess.run([node, "-"], input=stub + script + checks, encoding="utf-8", check=True)


def test_trace_list_indexes_sessions_across_projects_without_reading_content(tmp_path, monkeypatch, capsys):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    with Transcript(work, "local") as log:
        log.write("user", text="private prompt")
    with Transcript(tmp_path, "other") as log:
        log.write("turn_start")
    main(["trace", "list"])
    listing = capsys.readouterr().out
    assert "local" in listing and "other" in listing and "private prompt" not in listing
    main(["trace", "list", "--project"])
    listing = capsys.readouterr().out
    assert "local" in listing and "other" not in listing
    main(["trace", "show", "other", "--json"])
    assert json.loads(capsys.readouterr().out)[0]["event"] == "turn_start"


async def test_the_model_sees_credential_file_results_but_the_log_does_not(tmp_path, monkeypatch):
    """Hiding them from the log once hid them from the model too, even "file not found", so it
    was told neither what a permitted read returned nor why a call had failed."""
    work = tmp_path / "work"
    work.mkdir()
    (work / ".env.local").write_text("CUSTOM_SETTING=opaque-value-from-file")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("TINYHARNESS_ALLOW_SECRET_READS", "1")
    monkeypatch.setenv("TINYHARNESS_TRACE_CONTENT", "1")
    with Session(options(work)) as session:
        calls = [("Read", '{"path": ".env.local"}'), ("Read", '{"path": ".env.missing"}')]
        await turn(session, "Read the files", calls, "Done.")
        seen = [m.content for m in session.history.messages if m.role == "tool"]
        path = session.transcript.path
    assert "opaque-value-from-file" in seen[0]
    assert "not found" in seen[1]
    assert "opaque-value-from-file" not in path.read_text()
    results = [row["result"] for row in read_trace(path) if row["event"] == "tool_result"]
    assert "Read succeeded" in results[0] and "Read failed" in results[1]
    with Session(options(work, resume="latest")) as resumed:
        kept = [m.content for m in resumed.history.messages if m.role == "tool"]
    assert "Read the file again if you need it" in kept[0]


async def test_captured_requests_hide_credential_results_that_compaction_cut_short(tmp_path, monkeypatch):
    monkeypatch.setenv("TINYHARNESS_TRACE_CONTENT", "1")
    result = Message(
        role="tool",
        tool_call_id="c1",
        content="     1\topaque first line\n     2\topaque last line",
        meta={"saved_as": "[not saved]"},
    )
    call = Message(role="assistant", tool_calls=[ToolCall("c1", "Read", "{}")])
    history = History([Message(role="user", content="go"), call, result])
    with Transcript(tmp_path, "hidden") as log:
        async with observe_turn(log, "turn_hidden", history):
            log.write("turn_start", content_capture=True)
            Attempt(log, "p", "m", [], [], {"input": result.content})
            Attempt(log, "p", "m", [], [], {"input": "summarize: …opaque last line"})
        assert result.to_record()["content"] == "[not saved]"
        path = log.path
    assert "opaque" not in path.read_text()
    assert "summarize: \\u2026[omitted" in path.read_text()


def test_trace_redacts_credential_text_before_writing_and_when_viewing_old_records(tmp_path):
    payload = "DB_PASSWORD=opaque-password\nBearer opaque-auth-value\n"
    with Transcript(tmp_path, "scrubbed") as log:
        log.write("turn_start", content_capture=True)
        log.write("user", text=payload)
    assert "opaque-" not in log.path.read_text()
    old = tmp_path / "old.jsonl"
    old.write_text(
        json.dumps({"event": "turn_start", "content_capture": True})
        + "\n"
        + json.dumps({"event": "user", "text": payload})
        + "\n"
    )
    assert "opaque-" not in render_trace(read_trace(old), "old")


async def test_resumed_placeholder_is_visible_in_the_request_without_changing_the_wire(tmp_path, monkeypatch):
    monkeypatch.setenv("TINYHARNESS_TRACE_CONTENT", "1")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    assistant = Message(role="assistant", tool_calls=[ToolCall("c1", "Read", "{}")])
    history = History([Message(role="user", content="read the file"), assistant])
    assert history.repair(source="resume") == 1
    history.append(Message(role="user", content="continue"))
    server = Server(ANTHROPIC_STREAM)
    baseline = Server(ANTHROPIC_STREAM)
    await run(client("anthropic", baseline), history.messages, tools=())
    with Transcript(tmp_path, "demo") as log:
        async with observe_turn(log, "turn_demo"):
            log.write("turn_start", content_capture=True)
            with trace_scope(model_call="call_demo"):
                await run(client("anthropic", server), history.messages, tools=())
        path = log.path
    assert server.requests == baseline.requests
    records = read_trace(path)
    start = next(row for row in records if row["event"] == "model_attempt_start")
    repaired = next(message for message in start["messages"] if message.get("synthetic"))
    assert repaired["synthetic"] == {
        "reason": "missing_result",
        "source": "resume",
        "assistant_id": assistant.id,
        "original_tool_call_id": "c1",
    }
    assert start["request"] == server.requests[0]
    end = next(row for row in records if row["event"] == "model_attempt_end")
    assert end["attempt"] == start["attempt"]
    assert end["first_text_ms"] is not None and end["response_events"]


async def test_attempt_ids_distinguish_retries_and_otlp_never_contains_content(tmp_path, monkeypatch):
    monkeypatch.setenv("TINYHARNESS_TRACE_CONTENT", "1")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://collector.test/v1/traces")
    requests, exported = [], []
    real_client = httpx.AsyncClient

    def collector(request):
        exported.append(json.loads(request.content))
        return httpx.Response(503)

    def transport(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(429, json={"error": {"message": "try again"}})
        usage = {"type": "message_delta", "delta": {}, "usage": {"input_tokens": 5, "output_tokens": 3}}
        return httpx.Response(200, text=ANTHROPIC_STREAM + sse(usage))

    def async_client(*args, **kwargs):
        if kwargs.get("trust_env") is False and "transport" not in kwargs:
            kwargs["transport"] = httpx.MockTransport(collector)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", async_client)
    llm = client("anthropic", Server(), retries=1)
    llm.transport = httpx.MockTransport(transport)
    with Transcript(tmp_path, "run") as log:
        async with observe_turn(log, "turn_test"):
            log.write("turn_start", content_capture=True)
            with trace_scope(model_call="call_test"):
                log.write("model_call_start", model="m1")
                await run(llm, [Message(role="user", content="never-export-this-text")], tools=())
                log.write("model_call_end", status="completed")
            log.write("turn_complete", status="stop")
        path = log.path
    records = read_trace(path)
    starts = [row for row in records if row["event"] == "model_attempt_start"]
    assert len({row["attempt"] for row in starts}) == 2
    assert len(requests) == 2
    assert len(exported) == 1
    spans = exported[0]["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == 4
    assert spans[2]["parentSpanId"] == spans[1]["spanId"]
    call, first, second = (_facts(span) for span in spans[1:])
    assert spans[1]["name"] == "chat m1" and spans[1]["kind"] == 3
    assert {spans[2]["name"], spans[3]["name"]} == {"tinyharness.attempt 1", "tinyharness.attempt 2"}
    assert spans[2]["status"] == {"code": 2, "message": "429"}  # some backends show only the message
    assert first["error.type"] == "429" and spans[2]["events"][0]["name"] == "tinyharness.retry"
    # Calls and attempts once both carried usage and a model, which backends count twice.
    assert call["gen_ai.usage.output_tokens"] > 0 and call["gen_ai.request.model"] == "m1"
    for attempt in (first, second):
        assert not any(
            key.startswith(("gen_ai.usage", "gen_ai.request", "gen_ai.response")) for key in attempt
        )
    assert "never-export-this-text" not in json.dumps(exported)
    assert starts[0]["attempt"] in json.dumps(exported)


async def test_session_resume_links_saved_repair_to_the_next_provider_attempt(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("TINYHARNESS_TRACE_CONTENT", "1")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    with Session(options(work)) as first:
        await turn(first, "run tests", "Starting.")
        original = Message(role="assistant", tool_calls=[ToolCall("c1", "Bash", '{"command":"pytest"}')])
        first.history.append(original)
        first._sync()
    server = Server(
        sse(
            {"type": "response.output_text.delta", "output_index": 0, "delta": "I will check the results."},
            {"type": "response.completed", "response": {"output": []}},
        )
    )
    with Session(options(work, resume="latest")) as resumed:
        resumed.llm = client("openai", server)
        [_ async for _ in resumed.run("Continue")]
        path = resumed.transcript.path
    records = read_trace(path)
    saved = next(row for row in records if row["event"] == "history_repair")
    assert saved["synthetic"]["assistant_id"] == original.id
    attempts = [row for row in records if row["event"] == "model_attempt_start"]
    assert any(any(message["id"] == saved["id"] for message in row["messages"]) for row in attempts)


def _viewer_checks(checks):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to verify the offline report's JavaScript")
    script = render_trace([], "x").split("<script>\n", 1)[1].split("const run = parseRun(records);", 1)[0]
    stub = "const document = {getElementById: () => ({textContent: '{\"records\": []}'})};\n"
    program = stub + script + 'const assert = require("node:assert/strict");\n' + checks
    subprocess.run([node, "-"], input=program, encoding="utf-8", check=True)


def test_report_puts_the_failure_that_mattered_before_the_one_the_run_got_past():
    """Seen live: the report said "1 error" about a search the model had already corrected,
    while the test run that never started was shown as ok."""
    _viewer_checks("""
      const tool = (name, status, args, extra) => ({key: name + args, name, status, args: {command: args}, ...extra});
      const missing = tool("Grep", "error", "flask", {error: "path not found"});
      const pytest = tool("Bash", "failed", "pytest", {exitCode: 1, result: "/Users/me/work/app/.venv/bin/python: No module named pytest\\n(exit code 1)"});
      const found = problemsOf([missing, tool("Grep", "ok", "src"), pytest, tool("Bash", "ok", "git diff")], []);
      assert.deepEqual(found.map(p => [p.name, p.recovered]), [["Bash pytest", false], ["Grep flask", true]]);
      assert.equal(found[0].why, "exit code 1 · …/python: No module named pytest");
      assert.equal(problemsOf([pytest, tool("Bash", "ok", "pytest")], [])[0].recovered, true);
      assert.equal(problemsOf([tool("Read", "ok", "a"), tool("Bash", "background", "sleep")], []).length, 0);
      assert.equal(toolSummary(tool("Bash", "background", "sleep")), "running in background");
    """)


def test_command_failure_reads_only_the_harness_note_on_the_last_line():
    assert command_failure("boom\n(exit code 2)") == ("nonzero_exit", 2)
    assert command_failure("x\n(timed out after 5s; the command was killed)") == ("timeout", None)
    assert command_failure("x\n(stopped early: it kept retrying a, which was refused)") == (
        "stopped_early",
        None,
    )
    assert command_failure("(exit code 2)\nthen fine") is None
    assert command_failure("60 passed") is None


async def test_a_failed_command_is_marked_failed_in_the_log_and_the_exported_trace(
    tmp_path, monkeypatch, collector
):
    """Seen live: `pytest` wasn't installed, the command exited 1, and the trace said ok."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("TH_TASK", "flask-5014")
    calls = [("Bash", '{"command": "echo private-output; exit 3"}'), ("Bash", '{"command": "true"}')]
    async with Session(options(tmp_path, permission_mode="bypassPermissions")) as session:
        await turn(session, "private-prompt", calls, "Done.")
        records = read_trace(session.transcript.path)
    ends = [r for r in records if r["event"] == "tool_end"]
    assert [(r["status"], r.get("exit_code")) for r in ends] == [("failed", 3), ("ok", 0)]
    spans = [s for s in collector.spans if s["name"] == "execute_tool Bash"]
    failed = next(s for s in spans if s.get("status", {}).get("code") == 2)
    assert _facts(failed)["error.type"] == "nonzero_exit" and int(_facts(failed)["process.exit.code"]) == 3
    root = next(s for s in collector.spans if "parentSpanId" not in s)
    assert root["name"] == "invoke_agent flask-5014"
    assert _facts(root)["mlflow.traceTag.mlflow.traceName"] == "flask-5014"
    assert "private" not in json.dumps(collector.spans)


def test_sessions_recorded_before_exit_codes_still_show_failed_commands(tmp_path):
    log = tmp_path / "old.jsonl"
    ids = {"turn": "t", "agent": "a", "model_call": "m", "tool_call": "c"}
    rows = [
        {"event": "turn_start", "turn": "t", "content_capture": False},
        {"event": "tool_end", **ids, "tool": "Bash", "status": "ok"},
        {"event": "tool_result", **ids, "tool": "Bash", "result": "private\n(exit code 1)"},
    ]
    log.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    end = next(r for r in read_trace(log) if r["event"] == "tool_end")
    assert (end["status"], end["exit_code"]) == ("failed", 1)
    assert "private" not in json.dumps(read_trace(log))


def test_trace_show_without_a_session_opens_the_latest_one_here(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TINYHARNESS_HOME", str(tmp_path / "home"))
    here, other = tmp_path / "here", tmp_path / "other"
    for number, (project, name) in enumerate([(here, "older"), (here, "newer"), (other, "elsewhere")]):
        path = state_dir(project) / "sessions" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"event": "turn_start", "turn": name}) + "\n")
        os.utime(path, (1000 + number, 1000 + number))
    main(["trace", "show", "--json", "--cwd", str(here)])
    shown = capsys.readouterr()
    assert json.loads(shown.out)[0]["turn"] == "newer" and "newer" in shown.err
    main(["trace", "show", "--json", "--cwd", str(tmp_path / "never-used")])
    assert json.loads(capsys.readouterr().out)[0]["turn"] == "elsewhere"


def test_viewer_only_discloses_enabled_content_and_escapes_transcripts(tmp_path):
    log = tmp_path / "sample.jsonl"
    rows = [
        {"event": "turn_start", "turn": "one", "content_capture": False},
        {"event": "user", "turn": "one", "text": "hidden-chat"},
        {"event": "turn_start", "turn": "two", "content_capture": True},
        {"event": "user", "turn": "two", "text": "</script><img src=x>"},
        {"event": "model_attempt_start", "turn": "two", "attempt": "attempt_selected"},
    ]
    log.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    records = read_trace(log)
    assert "text" not in records[1]
    html = render_trace(records, "sample")
    assert "</script><img" not in html
    destination = tmp_path / "report.html"
    main(["trace", "show", str(log), "--call", "attempt_selected", "--output", str(destination)])
    selected = destination.read_text(encoding="utf-8")
    assert selected == render_trace(records, "sample", "attempt_selected")
    assert '"selected": "attempt_selected"' in selected


def test_report_resolves_message_ids_only_for_turns_that_captured_content(tmp_path):
    """Seen live: the report listed each request as `role · id` hashes, unreadable without the text."""
    log = tmp_path / "messages.jsonl"
    message = {"role": "user", "content": "", "tool_calls": [], "tool_call_id": None, "meta": {"x": 1}}
    rows = [
        {"event": "turn_start", "turn": "off", "content_capture": False},
        {"event": "msg", "turn": "off", "message": {**message, "id": "m_off", "content": "private-text"}},
        {"event": "turn_start", "turn": "on", "content_capture": True},
        {"event": "msg", "turn": "on", "message": {**message, "id": "m_on", "content": "visible-text"}},
    ]
    log.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    records = read_trace(log)
    shown = [row["message"] for row in records if row["event"] == "msg"]
    assert shown == [
        {"id": "m_on", "role": "user", "content": "visible-text", "tool_calls": [], "tool_call_id": None}
    ]
    assert "private-text" not in render_trace(records, "messages")


async def test_trace_records_the_window_and_what_fills_each_request(tmp_path, monkeypatch):
    """Usage against the window and its breakdown are counts, so they are recorded without capture."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("TINYHARNESS_TRACE_CONTENT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    server = Server(
        sse(
            {"type": "response.output_text.delta", "output_index": 0, "delta": "Done."},
            {"type": "response.completed", "response": {"output": []}},
        )
    )
    with Session(options(work)) as session:
        session.llm = client("openai", server)
        [_ async for _ in session.run("summarize the repository")]
        path = session.transcript.path
    records = read_trace(path)
    start = next(row for row in records if row["event"] == "turn_start")
    assert 0 < start["context_usable"] <= start["context_window"]
    parts = next(row for row in records if row["event"] == "model_attempt_start")["context"]
    assert set(parts) == {"system", "tools", "user", "assistant", "tool_results"}
    assert parts["system"] > 0 and parts["tools"] > 0 and parts["user"] > 0
    assert "summarize the repository" not in json.dumps(records)


def test_context_parts_count_each_role_and_follow_compaction_rewrites():
    tool = Message(role="tool", tool_call_id="c1", content="x" * 400)
    conversation = [
        Message(role="user", content="hello there"),
        Message(role="assistant", tool_calls=[ToolCall("c1", "Read", '{"path": "a.py"}')]),
        tool,
    ]
    parts = context_parts("system prompt", conversation, [{"name": "Read"}])
    assert parts["tool_results"] > parts["user"] > 0 and parts["assistant"] > 0 and parts["tools"] > 0
    tool.content = "[stubbed]"  # compaction rewrites an old tool result in place
    assert context_parts("system prompt", conversation, None)["tool_results"] < parts["tool_results"]


def test_report_page_works_offline():
    """The report opens from a local file: it may load nothing from the network."""
    html = render_trace([], "empty")
    assert "default-src 'none'" in html
    assert "http://" not in html.replace("http://www.w3.org/2000/svg", "") and "https://" not in html


def test_schema_two_golden_fixtures_enforce_metadata_and_content_boundaries():
    metadata = read_trace(FIXTURES / "schema2_metadata.jsonl")
    attempt = next(row for row in metadata if row["event"] == "model_attempt_start")
    ended = next(row for row in metadata if row["event"] == "model_attempt_end")
    assert attempt["schema"] == TRACE_SCHEMA == 2
    assert "request" not in attempt and "response_events" not in ended
    assert ended["output"] == 7 and "input" not in ended and "cached" not in ended
    assert "must-not-leak" not in render_trace(metadata, "metadata")

    content = read_trace(FIXTURES / "schema2_content.jsonl")
    captured = next(row for row in content if row["event"] == "model_attempt_start")
    assert captured["request"]["api_key"] == "[omitted]"
    assert captured["request_redacted"] is True


def test_reader_refuses_a_future_trace_schema(tmp_path):
    path = tmp_path / "future.jsonl"
    path.write_text(json.dumps({"schema": TRACE_SCHEMA + 1, "event": "turn_start"}) + "\n")
    try:
        read_trace(path)
    except ValueError as error:
        assert "newer" in str(error)
    else:
        raise AssertionError("a future schema must not be interpreted as the current schema")


async def test_auxiliary_one_shot_has_its_own_logical_call_and_attempt(tmp_path, monkeypatch):
    monkeypatch.delenv("TINYHARNESS_TRACE_CONTENT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    llm = client("anthropic", Server(ANTHROPIC_STREAM))
    with Transcript(tmp_path, "aux") as log:
        async with observe_turn(log, "turn_aux"):
            log.write("turn_start", content_capture=False)
            await llm.one_shot("hello")
        path = log.path
    records = read_trace(path)
    call = next(row for row in records if row["event"] == "model_call_start")
    attempt = next(row for row in records if row["event"] == "model_attempt_start")
    assert call["kind"] == "auxiliary"
    assert attempt["model_call"] == call["model_call"]
    assert attempt["call_kind"] == "auxiliary"


async def test_telemetry_projection_failure_never_changes_the_local_run(tmp_path, monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://collector.test/v1/traces")

    def broken_observer(self, event, record):
        raise RuntimeError("projection bug")

    monkeypatch.setattr(TurnTrace, "observe", broken_observer)
    with Transcript(tmp_path, "isolated") as log:
        async with observe_turn(log, "turn_isolated"):
            log.write("turn_start", content_capture=False)
            log.write("turn_complete", status="completed")
        path = log.path
    assert [row["event"] for row in read_trace(path)] == ["turn_start", "turn_complete"]


def test_capture_redacts_private_fields_and_omits_oversized_requests(tmp_path, monkeypatch):
    monkeypatch.setenv("TINYHARNESS_TRACE_CONTENT", "1")
    with Transcript(tmp_path, "limits") as log:
        with trace_scope(turn="turn_limits"):
            log.write("turn_start", content_capture=True)
            Attempt(log, "provider", "model", [], [], {"api_key": "secret", "prompt": "hello"})
            Attempt(log, "provider", "model", [], [], {"prompt": "x" * (BODY_LIMIT + 1)})
        path = log.path
    starts = [row for row in read_trace(path) if row["event"] == "model_attempt_start"]
    assert starts[0]["request"]["api_key"] == "[omitted]" and starts[0]["request_redacted"]
    assert starts[1]["request_capture"] == "omitted_size_limit" and "request" not in starts[1]


def test_partial_usage_stays_unknown_and_mixed_cost_is_not_a_partial_total():
    usage = read_usage({"usage": {"output_tokens": 7}}, None)
    assert usage is not None and usage.known("output")
    assert not usage.known("input") and not usage.known("cached")
    zero = read_usage({"usage": {"input_tokens": 4, "cached_tokens": 0, "output_tokens": 1}}, None)
    assert zero is not None and zero.known("cached") and zero.cached == 0
    meter = UsageMeter()
    meter.add(Usage(input=10, cached=0, output=2, cost=0.01))
    meter.add(Usage(input=4, cached=0, output=1))
    assert meter.cost is None and meter.unpriced == 1


async def test_provider_normalization_explains_dropped_messages(tmp_path, monkeypatch):
    monkeypatch.delenv("TINYHARNESS_TRACE_CONTENT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    messages = [
        Message(role="user", content="hello"),
        Message(role="tool", tool_call_id="absent", content="orphan"),
        Message(role="assistant", content=""),
    ]
    with Transcript(tmp_path, "drops") as log:
        async with observe_turn(log, "turn_drops"):
            with trace_scope(model_call="call_drops"):
                await run(client("anthropic", Server(ANTHROPIC_STREAM)), messages, tools=())
        path = log.path
    start = next(row for row in read_trace(path) if row["event"] == "model_attempt_start")
    assert [item["reason"] for item in start["dropped_messages"]] == [
        "orphan_tool_result",
        "empty_assistant",
    ]


def test_large_trace_reader_and_renderer_stay_bounded(tmp_path):
    path = tmp_path / "large.jsonl"
    rows = [
        {
            "schema": TRACE_SCHEMA,
            "ts": f"2026-12-01T12:00:{index // 1000:02d}.{index % 1000:03d}000+00:00",
            "event": "model_attempt_end",
            "turn": "turn_large",
            "model_call": f"call_{index // 2}",
            "attempt": f"attempt_{index}",
            "status": "completed",
            "duration_ms": index % 100,
        }
        for index in range(5_000)
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    started = time.perf_counter()
    rendered = render_trace(read_trace(path), "large")
    elapsed = time.perf_counter() - started
    assert rendered.count('"event": "model_attempt_end"') == 5_000
    assert elapsed < 5, f"5,000 trace records took {elapsed:.2f}s to read and render"


def _facts(span):
    """A span's attributes as a plain dict."""
    facts = {}
    for item in span["attributes"]:
        (kind, value), *_ = item["value"].items()
        if kind == "arrayValue":
            value = [next(iter(v.values())) for v in value["values"]]
        facts[item["key"]] = int(value) if kind == "intValue" else value
    return facts


@pytest.fixture
def collector(monkeypatch):
    """An in-memory collector: `batches` holds the spans of each request it accepted."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://user:pw@collector.test/v1/traces")
    monkeypatch.setattr(telemetry, "_warned", set())
    real = httpx.AsyncClient

    class Collector:
        def __init__(self):
            self.batches, self.reply = [], httpx.Response(200, json={})

        @property
        def spans(self):
            return [span for batch in self.batches for span in batch]

        def __call__(self, request):
            if self.reply.is_success:
                body = json.loads(request.content)
                self.batches.append(body["resourceSpans"][0]["scopeSpans"][0]["spans"])
            return self.reply

    fake = Collector()

    def async_client(*args, **kwargs):
        if kwargs.get("trust_env") is False:
            kwargs["transport"] = httpx.MockTransport(fake)
        return real(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", async_client)
    return fake


async def test_exported_input_tokens_survive_a_provider_that_reports_no_cache_count(tmp_path, collector):
    """Without `cached_tokens` in the reply, input tokens were once left out altogether."""
    events = [
        {"id": "r1", "model": "m1", "choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 40,
                "completion_tokens": 9,
                "completion_tokens_details": {"reasoning_tokens": 6},
            },
        },
    ]
    with Transcript(tmp_path, "tokens") as log:
        async with observe_turn(log, "turn_tokens"):
            log.write("turn_start")
            await client("vllm", Server(sse(*events))).one_shot("hello")
            log.write("turn_complete", status="stop")
    root, call, attempt = collector.spans
    facts = _facts(call)
    assert facts["gen_ai.usage.input_tokens"] == 40 and facts["gen_ai.usage.output_tokens"] == 9
    assert facts["gen_ai.usage.reasoning.output_tokens"] == 6
    assert "gen_ai.usage.cache_read.input_tokens" not in facts  # unknown isn't zero
    assert facts["gen_ai.response.id"] == "r1" and facts["gen_ai.response.finish_reasons"] == ["stop"]
    assert attempt["parentSpanId"] == call["spanId"] and call["parentSpanId"] == root["spanId"]


async def test_malformed_calls_failures_and_evaluators_appear_in_the_exported_trace(
    tmp_path, monkeypatch, collector
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def judge(context):
        return {"passed": True, "characters": 5, "note": "private-note"}

    calls = [("Read", "{}"), ("private-tool", "{}"), ("Read", '{"path": "missing.py"}')]
    with Session(options(tmp_path, evaluators=[judge])) as session:
        await turn(session, "go", calls, "Done.")
    tools = [span for span in collector.spans if span["name"].startswith("execute_tool")]
    assert sorted((s["name"], _facts(s)["error.type"], s["status"]["code"]) for s in tools) == [
        ("execute_tool Read", "ToolError", 2),
        ("execute_tool Read", "invalid_arguments", 2),
        ("execute_tool unknown", "unknown_tool", 2),
    ]
    verdict = next(s for s in collector.spans if s["name"] == "tinyharness.evaluation judge")
    facts = _facts(verdict)
    assert facts["gen_ai.evaluation.score.label"] == "pass" and facts["gen_ai.evaluation.score.value"] == 1.0
    assert facts["tinyharness.evaluation.characters"] == 5
    assert "private" not in json.dumps(collector.spans)
    assert len({span["spanId"] for span in collector.spans}) == len(collector.spans)


async def test_finished_spans_are_sent_once_while_the_turn_is_still_running(tmp_path, monkeypatch, collector):
    monkeypatch.setattr(telemetry, "FLUSH_SECONDS", 0.05)
    with Transcript(tmp_path, "live") as log:
        async with observe_turn(log, "turn_live"):
            log.write("turn_start")
            log.write("tool_start", tool="Bash", tool_call="c1", model_call="call_1")
            log.write(
                "tool_end", tool="Bash", tool_call="c1", model_call="call_1", status="ok", duration_ms=1
            )
            for _ in range(100):
                if collector.batches:
                    break
                await asyncio.sleep(0.02)
            assert [span["name"] for span in collector.spans] == ["execute_tool Bash"]
            log.write("turn_complete", status="stop")
    assert [span["name"] for span in collector.spans] == ["execute_tool Bash", "invoke_agent tinyharness"]


@pytest.mark.parametrize("status", [401, 429, 500])
async def test_an_unreachable_collector_is_reported_once_without_its_credentials(
    tmp_path, caplog, collector, status
):
    collector.reply = httpx.Response(status)
    with Transcript(tmp_path, "down") as log:
        for number in range(2):
            async with observe_turn(log, f"turn_{number}"):
                log.write("turn_start")
                log.write("turn_complete", status="stop")
    warnings = [record.getMessage() for record in caplog.records if "traces" in record.getMessage()]
    assert len(warnings) == 1 and f"collector.test (HTTP {status})" in warnings[0]
    assert "pw" not in warnings[0]


async def test_a_slow_collector_is_never_sent_the_same_span_twice(tmp_path, monkeypatch, collector):
    """Seen live: MLflow took longer to reply than the exporter waited, so every span was sent
    again when the turn ended and each model call showed up twice."""
    monkeypatch.setattr(telemetry, "FLUSH_SECONDS", 0.05)
    names = []

    async def slow(request):
        spans = json.loads(request.content)["resourceSpans"][0]["scopeSpans"][0]["spans"]
        names.extend(span["name"] for span in spans)
        if len(names) == 1:
            await asyncio.sleep(0.3)  # still answering when the turn ends
        raise httpx.ReadTimeout("no reply", request=request)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_: real(transport=httpx.MockTransport(slow)))
    with Transcript(tmp_path, "slow") as log:
        async with observe_turn(log, "turn_slow"):
            log.write("turn_start")
            log.write("tool_start", tool="Bash", tool_call="c1", model_call="call_1")
            log.write(
                "tool_end", tool="Bash", tool_call="c1", model_call="call_1", status="ok", duration_ms=1
            )
            while not names:
                await asyncio.sleep(0.01)
            log.write("turn_complete", status="stop")
    assert sorted(names) == ["execute_tool Bash", "invoke_agent tinyharness"]


async def test_exported_cost_is_the_calls_price_once_even_after_a_retry(tmp_path, collector):
    with Transcript(tmp_path, "cost") as log:
        async with observe_turn(log, "turn_cost"):
            log.write("turn_start")
            with trace_scope(model_call="call_cost"):
                log.write("model_call_start", model="m1", provider="openrouter")
                for number, cost in enumerate((None, 0.25)):
                    attempt = Attempt(log, "openrouter", "m1", [], [], {})
                    attempt.response = {"input": 10, "output": 2, "cost": cost} if number else {}
                    attempt.end("completed" if number else "http_error")
                log.write("model_call_end", status="completed")
                log.write("usage", model="m1", input=10, output=2, cost=0.25, cost_source="reported")
            log.write("turn_complete", status="stop")
    costs = [f["gen_ai.usage.cost"] for f in map(_facts, collector.spans) if "gen_ai.usage.cost" in f]
    assert costs == [0.25]


@pytest.mark.parametrize(
    ("command", "expected_status", "expected_exit"),
    [
        ("true", "ok", 0),
        ("exit 3", "failed", 3),
        ("printf '(exit code 9)\\n'", "ok", 0),
        ("printf '(timed out after 1s; the command was killed)\\n'", "ok", 0),
    ],
)
async def test_command_outcomes_are_consistent_with_the_actual_process(
    tmp_path, monkeypatch, collector, command, expected_status, expected_exit
):
    """Seen live: a failed pytest command was marked ok. Output text is not process metadata."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path, permission_mode="bypassPermissions")) as session:
        events = await turn(session, "run", [("Bash", json.dumps({"command": command}))], "Done.")
        raw = [json.loads(line) for line in session.transcript.path.read_text().splitlines()]
        shown = read_trace(session.transcript.path)
    for records in (raw, shown):
        for kind in ("tool_end", "tool_result"):
            record = next(r for r in records if r["event"] == kind and r.get("tool") == "Bash")
            assert (record["status"], record.get("exit_code")) == (expected_status, expected_exit)
    span = next(s for s in collector.spans if s["name"] == "execute_tool Bash")
    assert _facts(span)["process.exit.code"] == expected_exit
    assert (span.get("status", {}).get("code") == 2) == (expected_status == "failed")
    result = next(e for e in events if isinstance(e, ToolResult))
    assert (result.command_status, result.exit_code) == (expected_status, expected_exit)
    assert not result.is_error  # the tool itself successfully collected the process's output


@pytest.mark.parametrize(
    ("args", "status", "command_status"),
    [
        ({"command": "sleep 30", "timeout": 1}, "failed", "timeout"),
        ({"command": "sleep 30", "background": True}, "background", "background"),
    ],
)
async def test_a_running_or_timed_out_command_has_no_final_exit_code(
    tmp_path, monkeypatch, collector, args, status, command_status
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path, permission_mode="bypassPermissions")) as session:
        session.jobs.background_on_timeout = False
        events = await turn(session, "run", [("Bash", json.dumps(args))], "Done.")
        records = read_trace(session.transcript.path)
    for kind in ("tool_end", "tool_result"):
        record = next(r for r in records if r["event"] == kind and r.get("tool") == "Bash")
        assert record["status"] == status and record["command_status"] == command_status
        assert "exit_code" not in record
    result = next(e for e in events if isinstance(e, ToolResult))
    assert result.command_status == command_status and result.exit_code is None
    span = next(s for s in collector.spans if s["name"] == "execute_tool Bash")
    assert _facts(span)["tinyharness.command.status"] == command_status
    assert "process.exit.code" not in _facts(span)
    assert (span.get("status", {}).get("code") == 2) == (status == "failed")


async def test_missing_process_exit_is_not_success(tmp_path, monkeypatch, collector):
    from tinyharness.tools.bash import BashTool, Execution

    async def unknown(*args, **kwargs):
        return Execution("opaque output", None, False, False, [], [])

    monkeypatch.setattr(BashTool, "execute", unknown)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path, permission_mode="bypassPermissions")) as session:
        events = await turn(session, "run", [("Bash", '{"command":"true"}')], "Done.")
        records = read_trace(session.transcript.path)
    result = next(e for e in events if isinstance(e, ToolResult))
    assert result.command_status == "unknown" and result.exit_code is None
    assert "exit code unknown" in result.output
    for row in records:
        if row["event"] in ("tool_end", "tool_result"):
            assert row["status"] == "failed" and row["error_type"] == "unknown_exit"
    span = next(s for s in collector.spans if s["name"] == "execute_tool Bash")
    assert span["status"]["code"] == 2 and "process.exit.code" not in _facts(span)


async def test_cancelled_tool_has_one_terminal_record(tmp_path, monkeypatch, collector):
    from test_resume import script
    from tinyharness.tools.bash import BashTool

    entered = asyncio.Event()

    async def blocked(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(BashTool, "execute", blocked)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path, permission_mode="bypassPermissions")) as session:
        script(session, [("Bash", '{"command":"sleep 30"}')], "Done.")

        async def consume():
            return [e async for e in session.run("run")]

        task = asyncio.create_task(consume())
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        rows = read_trace(session.transcript.path)
    ends = [r for r in rows if r["event"] == "tool_end"]
    assert len(ends) == 1 and ends[0]["status"] == "interrupted"
    assert ends[0]["error_type"] == "cancelled"
    span = next(s for s in collector.spans if s["name"] == "execute_tool Bash")
    assert _facts(span)["error.type"] == "cancelled"


@pytest.mark.parametrize("code", [0, 7])
async def test_large_output_does_not_change_process_status(tmp_path, monkeypatch, collector, code):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    command = f"printf '%100000s' x; printf '\\n(exit code 91)\\n'; exit {code}"
    async with Session(options(tmp_path, permission_mode="bypassPermissions")) as session:
        events = await turn(session, "run", [("Bash", json.dumps({"command": command}))], "Done.")
    result = next(e for e in events if isinstance(e, ToolResult))
    assert "omitted" in result.output
    assert result.exit_code == code and result.command_status == ("ok" if code == 0 else "failed")
    span = next(s for s in collector.spans if s["name"] == "execute_tool Bash")
    assert _facts(span)["process.exit.code"] == code


async def test_background_completion_correlates_across_turns(tmp_path, monkeypatch, collector):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path, permission_mode="bypassPermissions")) as session:
        events = await turn(session, "start", [("Bash", '{"command":"sleep 30","background":true}')], "Done.")
        launch = next(e for e in events if isinstance(e, ToolResult))
        job = next(iter(session.jobs.jobs.values()))
        events = await turn(session, "stop", [("Job", json.dumps({"id": job.id, "action": "stop"}))], "Done.")
        observed = next(e for e in events if isinstance(e, ToolResult))
        records = read_trace(session.transcript.path)
        await asyncio.sleep(0.05)
    start, end = (next(r for r in records if r["event"] == kind) for kind in ("job_start", "job_end"))
    assert launch.job_id == observed.job_id == start["job"] == end["job"]
    assert observed.job_status == end["job_status"] == "stopped"
    assert start["turn"] == end["turn"] and start["tool_call"] == end["tool_call"] == launch.id
    bash = next(s for s in collector.spans if s["name"] == "execute_tool Bash")
    completion = [s for s in collector.spans if s["name"] == "tinyharness.background_job"]
    assert len(completion) == 1
    assert completion[0]["traceId"] == bash["traceId"] and completion[0]["parentSpanId"] == bash["spanId"]
    assert _facts(completion[0])["tinyharness.job.status"] == "stopped"
    assert "status" not in completion[0]  # stopping a server on purpose is not an error


@pytest.mark.parametrize("code", [0, 7])
async def test_background_natural_exit_is_exported_once_after_launch_turn(
    tmp_path, monkeypatch, collector, code
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    # A file gates completion, so the subprocess cannot finish before the launch turn closes.
    command = f"while [ ! -f release ]; do sleep 0.02; done; exit {code}"
    async with Session(options(tmp_path, permission_mode="bypassPermissions")) as session:
        launch_events = await turn(
            session, "start", [("Bash", json.dumps({"command": command, "background": True}))], "Done."
        )
        launch = next(e for e in launch_events if isinstance(e, ToolResult))
        assert launch.command_status == "background" and launch.exit_code is None
        assert not any(s["name"] == "tinyharness.background_job" for s in collector.spans)
        (tmp_path / "release").touch()
        job = session.jobs.jobs[launch.job_id]
        await asyncio.wait_for(job.task, 5)
        # Observation may happen later, but completion export does not require another model turn.
        for _ in range(100):
            if any(s["name"] == "tinyharness.background_job" for s in collector.spans):
                break
            await asyncio.sleep(0.01)
        for _ in range(2):
            observed = await turn(session, "wait", [("Job", json.dumps({"id": job.id}))], "Done.")
            result = next(e for e in observed if isinstance(e, ToolResult))
            assert (result.job_status, result.exit_code, result.is_error) == ("exited", code, False)
        rows = read_trace(session.transcript.path)
    ends = [r for r in rows if r["event"] == "job_end"]
    assert len(ends) == 1 and ends[0]["exit_code"] == code
    observations = [r for r in rows if r["event"] == "tool_result" and r.get("tool") == "Job"]
    assert len(observations) == 2
    assert all(
        (r["job"], r["job_status"], r["exit_code"], r["status"]) == (job.id, "exited", code, "ok")
        for r in observations
    )
    completion = [s for s in collector.spans if s["name"] == "tinyharness.background_job"]
    assert len(completion) == 1
    bash = next(s for s in collector.spans if s["name"] == "execute_tool Bash")
    assert completion[0]["parentSpanId"] == bash["spanId"]
    assert completion[0]["traceId"] == bash["traceId"]
    assert _facts(completion[0])["process.exit.code"] == code
    assert (completion[0].get("status", {}).get("code") == 2) == (code != 0)
    assert "while [" not in json.dumps(collector.spans)


async def test_done_names_the_turn_in_the_log_and_the_exported_trace(
    tmp_path, monkeypatch, collector, capsys
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path)) as session:
        done = [(await turn(session, "hi", "Hello."))[-1] for _ in range(2)]
        path = session.transcript.path
    ids = [event.turn_id for event in done]
    assert len(set(ids)) == 2 and all(ids)
    assert ids == [r["turn"] for r in read_trace(path) if r["event"] == "turn_end"]
    roots = [_facts(s)["tinyharness.turn.id"] for s in collector.spans if "parentSpanId" not in s]
    assert sorted(roots) == sorted(ids)
    assert done[0] == Done()  # comparing how a turn ended still works
    assert [e.trace_id for e in done] == [s["traceId"] for s in collector.spans if "parentSpanId" not in s]
    main(["trace", "show", str(path), "--json", "--call", done[1].trace_id])
    assert {row["turn"] for row in json.loads(capsys.readouterr().out)} == {ids[1]}
    main(["trace", "show", str(path), "--json", "--call", ids[1]])
    assert {row["turn"] for row in json.loads(capsys.readouterr().out)} == {ids[1]}


def _response(usage=None, text="summary"):
    return sse(
        {
            "choices": [{"delta": {"content": text}, "finish_reason": "stop"}],
            **({"usage": usage} if usage is not None else {}),
        }
    )


_BILL = {
    "prompt_tokens": 17,
    "prompt_tokens_details": {"cached_tokens": 2},
    "completion_tokens": 3,
    "cost": 0.01,
}


@pytest.mark.parametrize(
    "first,second",
    [
        (None, _BILL),
        (_BILL, None),
        (_BILL, _BILL),
        (_BILL, {"prompt_tokens": 17, "completion_tokens": 3, "cost": 0.01}),
        ({"completion_tokens": 1}, _BILL),
        (None, None),
    ],
)
async def test_retries_do_not_inherit_usage_or_bill_the_same_response_twice(
    tmp_path, monkeypatch, collector, first, second
):
    """An overloaded stream reported usage, then a successful retry omitted it."""
    from tinyharness.events import TokenUsage

    monkeypatch.setattr("tinyharness.llm.client.retry_delay", lambda *_: 0)
    busy = sse(
        {"error": {"message": "upstream overloaded"}, "choices": [], **({"usage": first} if first else {})}
    )
    server = Server(busy, _response(second))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path, model="openai:gpt-4o")) as session:
        session.llm = client("openrouter", server)
        events = [e async for e in session.run("hello") if isinstance(e, TokenUsage)]
        raw = read_trace(session.transcript.path)
        assert len(server.requests) == 2
        assert session.usage.calls == len(events) == 1
        assert session.usage.largest_context() == (17 if _BILL in (first, second) else 0)
        totals = session.usage.total
    ends = [r for r in raw if r["event"] == "model_attempt_end"]
    assert [r.get("output") for r in ends] == [
        u.get("completion_tokens") if u else None for u in (first, second)
    ]
    assert len({r["model_call"] for r in ends}) == 1
    assert len([r for r in raw if r["event"] == "usage"]) == 1
    assert totals.output == events[0].output == sum(u["completion_tokens"] for u in (first, second) if u)
    assert ("output" in events[0].reported) == (second is not None)
    expected = 0.01 * (1 + int(first is not None)) if second and (not first or "cost" in first) else None
    assert events[0].cost == totals.cost == expected
    calls = [_facts(s) for s in collector.spans if s["name"].startswith("chat ")]
    assert len(calls) == 1
    assert calls[0].get("gen_ai.usage.cost") == expected
    if second and first == _BILL:
        assert calls[0]["gen_ai.usage.input_tokens"] == 34
        if "prompt_tokens_details" not in second:
            assert "gen_ai.usage.cache_read.input_tokens" not in calls[0]


async def test_manual_compaction_is_one_traced_and_metered_request(tmp_path, collector, monkeypatch):
    server = Server(_response(_BILL))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path, model="openai:gpt-4o")) as session:
        session.compactor.llm = client("openrouter", server)
        session.history.messages[:] = [
            Message(role=r, content="long " * 500)
            for r in ("system", "user", "assistant", "user", "assistant")
        ]
        assert await session.compact()
        assert session.usage.calls == len(server.requests) == 1
        assert session.usage.cost == 0.01
        rows = read_trace(session.transcript.path)
    names = ["model_call_start", "model_attempt_start", "model_attempt_end", "usage", "model_call_end"]
    records = [r for r in rows if r["event"] in names]
    assert [r["event"] for r in records] == names
    assert len({r["model_call"] for r in records}) == 1
    assert all(r["call_kind"] == "compaction" for r in records)
    assert sum(_facts(s).get("gen_ai.usage.input_tokens", 0) for s in collector.spans) == 17


async def test_parallel_classifier_and_search_have_distinct_purposes_and_share_the_meter(
    tmp_path, collector, monkeypatch
):
    from tinyharness.permissions.classifier import AutoModeClassifier
    from tinyharness.tools.web import WebSearchInput, WebSearchTool

    server = Server(*[_response(_BILL, '{"decision":"allow","reason":"ok"}')] * 3)
    llm = client("openrouter", server)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path, model="openai:gpt-4o")) as session:
        session._identify()
        async with observe_turn(session.transcript, "test", ctx=session.ctx):
            session.transcript.write("turn_start")
            await asyncio.gather(
                AutoModeClassifier(llm, None).classify("Read", {"path": "notes.txt"}),
                WebSearchTool(lambda: llm).run(WebSearchInput(query="weather"), session.ctx),
            )
            session.transcript.write("turn_complete", status="completed")
        rows = read_trace(session.transcript.path)
        assert session.usage.calls == len(server.requests) == 2
        assert session.usage.cost == 0.02
    uses = [r for r in rows if r["event"] == "usage"]
    assert {r["kind"] for r in uses} == {"classifier", "search_digest"}
    assert len({r["model_call"] for r in uses}) == 2
    assert sum(_facts(s).get("gen_ai.usage.input_tokens", 0) for s in collector.spans) == 34


async def test_nested_calibration_counts_once_and_keeps_the_agent_context_separate(
    tmp_path, collector, monkeypatch
):
    from tinyharness.llm.calibration import CalibrationStore

    server = Server(_response(_BILL), _response(_BILL))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path, model="openai:gpt-4o")) as session:
        session.llm = client("openrouter", server, calibration=CalibrationStore(tmp_path / "formats.json"))
        async for _ in session.run("hello"):
            pass
        rows = read_trace(session.transcript.path)
        assert session.usage.calls == len(server.requests) == 2
        assert session.usage.cost == 0.02
        assert session.usage.largest_context() == 17
    assert [r["kind"] for r in rows if r["event"] == "usage"] == ["calibration", "agent"]


def test_disjoint_partial_usage_does_not_become_known_zero():
    a = read_usage({"usage": {"prompt_tokens": 17}}, None)
    b = read_usage({"usage": {"completion_tokens": 2}}, None)
    assert not (a + b).known("input") and not (a + b).known("output")


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({"ENDPOINT": "http://b.test/api/public/otel"}, "http://b.test/api/public/otel/v1/traces"),
        ({"ENDPOINT": "http://b.test/"}, "http://b.test/v1/traces"),
        ({"ENDPOINT": "http://b.test", "TRACES_ENDPOINT": "http://t.test/x"}, "http://t.test/x"),
        ({"ENDPOINT": "http://b.test", "TRACES_ENDPOINT": " "}, "http://b.test/v1/traces"),
        ({}, ""),
    ],
)
def test_the_standard_endpoint_settings_are_read_the_standard_way(monkeypatch, settings, expected):
    """Seen live: with only the general endpoint set, as Langfuse's setup page says to do,
    nothing was exported and nothing said so."""
    for name, value in settings.items():
        monkeypatch.setenv(f"OTEL_EXPORTER_OTLP_{name}", value)
    assert telemetry.traces_endpoint() == expected


@pytest.mark.parametrize(("name", "value"), [("OTEL_SDK_DISABLED", "true"), ("OTEL_TRACES_EXPORTER", "none")])
async def test_the_standard_off_switches_stop_the_export(tmp_path, monkeypatch, collector, name, value):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv(name, value)
    async with Session(options(tmp_path)) as session:
        done = (await turn(session, "hi", "Hello."))[-1]
    assert not collector.spans
    assert done.turn_id and not done.trace_id  # no trace exists, so none is named


def test_headers_with_a_bearer_key_are_sent_whole(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://b.test")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "")  # empty means unset
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer sk-lf-a==,x-version=4")
    headers = telemetry._headers()
    assert headers["Authorization"] == "Bearer sk-lf-a==" and headers["x-version"] == "4"


async def test_async_shutdown_exports_one_killed_job_before_returning(tmp_path, monkeypatch, collector):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path, permission_mode="bypassPermissions")) as session:
        await turn(session, "start", [("Bash", '{"command":"sleep 30","background":true}')], "Done.")
        path = session.transcript.path
    ends = [r for r in read_trace(path) if r["event"] == "job_end"]
    spans = [s for s in collector.spans if s["name"] == "tinyharness.background_job"]
    assert len(ends) == len(spans) == 1
    assert _facts(spans[0])["tinyharness.job.status"] == ends[0]["job_status"] == "killed"


async def test_cancelled_model_preserves_partial_usage_and_closes_each_scope_once(
    tmp_path, monkeypatch, collector
):
    entered = asyncio.Event()

    class Partial(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield sse({"choices": [], "usage": _BILL}).encode()
            entered.set()
            await asyncio.Event().wait()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path, model="openai:gpt-4o")) as session:
        session.llm = client("openrouter", lambda request: httpx.Response(200, stream=Partial()))

        async def consume():
            return [e async for e in session.run("hello")]

        task = asyncio.create_task(consume())
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        rows = read_trace(session.transcript.path)
        assert session.usage.calls == 1 and session.usage.cost == 0.01
    for name in ("model_attempt_end", "model_call_end", "turn_complete"):
        assert [r["status"] for r in rows if r["event"] == name] == ["interrupted"]
    assert sum(_facts(s).get("gen_ai.usage.input_tokens", 0) for s in collector.spans) == 17


async def test_unreachable_collector_does_not_change_model_outcome_or_local_bill(
    tmp_path, monkeypatch, collector
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def refuse(self, request):
        raise httpx.ConnectError("offline", request=request)

    monkeypatch.setattr(type(collector), "__call__", refuse)
    async with Session(options(tmp_path, model="openai:gpt-4o")) as session:
        session.llm = client("openrouter", Server(_response(_BILL)))
        events = [e async for e in session.run("hello")]
        assert isinstance(events[-1], Done) and events[-1].reason == "stop"
        assert session.usage.calls == 1 and session.usage.cost == 0.01
        rows = read_trace(session.transcript.path)
    assert [r["cost"] for r in rows if r["event"] == "usage"] == [0.01]
    assert not collector.spans


async def test_stream_without_finish_keeps_partial_usage_and_terminal_records(
    tmp_path, monkeypatch, collector
):
    from tinyharness.llm.types import LLMError

    server = Server(sse({"choices": [{"delta": {"content": "partial"}}], "usage": _BILL}))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path, model="openai:gpt-4o")) as session:
        session.llm = client("openrouter", server)
        with pytest.raises(LLMError, match="incomplete response"):
            await session.aside("question")
        rows = read_trace(session.transcript.path)
        assert len(server.requests) == session.usage.calls == 1
        assert session.usage.cost == 0.01
    assert [r["status"] for r in rows if r["event"] == "model_attempt_end"] == ["incomplete"]
    assert [r["status"] for r in rows if r["event"] == "model_call_end"] == ["failed"]


async def test_one_tool_call_is_exported_as_one_tool_call(tmp_path, monkeypatch, collector):
    """Seen live: Langfuse showed two Glob calls for one, because the permission check
    carried the standard tool attributes and it takes any such span for a tool call."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path)) as session:
        await turn(session, "look", [("Glob", '{"pattern": "*"}')], "Done.")
    tools = [s for s in collector.spans if any(key.startswith("gen_ai.tool.") for key in _facts(s))]
    assert [s["name"] for s in tools] == ["execute_tool Glob"]
    check = next(_facts(s) for s in collector.spans if s["name"] == "tinyharness.permission Glob: allowed")
    assert check["tinyharness.tool.name"] == "Glob"
    assert check["tinyharness.tool.call.id"] == _facts(tools[0])["gen_ai.tool.call.id"]


async def _run_with_text(tmp_path, monkeypatch, *turns, prompt="look", **files):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-configured-key-000000")
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    for name, text in files.items():
        (tmp_path / name.replace("DOT", ".")).write_text(text)
    server = Server(*turns)
    async with Session(options(tmp_path, model="openai:gpt-4o")) as session:
        session.llm = client("openrouter", server)
        return [e async for e in session.run(prompt)]


def _call(name, **args):
    call = {"index": 0, "id": "c1", "function": {"name": name, "arguments": json.dumps(args)}}
    return sse({"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]})


async def test_every_step_carries_its_text_under_the_standard_names(tmp_path, monkeypatch, collector):
    """Seen live: Langfuse showed "undefined" for the input and output of every step."""
    turns = _call("Read", path="notes.txt"), _response(text="It says plum.")
    await _run_with_text(tmp_path, monkeypatch, *turns, prompt="what fruit?", **{"notes.txt": "plum\n"})
    spans = {name: [_facts(s) for s in collector.spans if s["name"].startswith(name)] for name in
             ("invoke_agent", "chat ", "execute_tool")}  # fmt: skip
    [root], [first, second], [tool] = spans.values()
    assert "what fruit?" in root["gen_ai.input.messages"]
    [answer] = json.loads(root["gen_ai.output.messages"])
    assert answer["parts"] == [{"type": "text", "content": "It says plum."}]
    [asked] = json.loads(first["gen_ai.output.messages"])
    assert asked["parts"][0]["arguments"] == {"path": "notes.txt"}
    sent = json.loads(second["gen_ai.input.messages"])
    assert [m["role"] for m in sent] == ["user", "assistant", "tool"]
    assert "plum" in sent[2]["parts"][0]["response"] and first["gen_ai.system_instructions"]
    assert "notes.txt" in tool["gen_ai.tool.call.arguments"] and "plum" in tool["gen_ai.tool.call.result"]


async def test_exported_text_is_masked_like_the_session_log(tmp_path, monkeypatch, collector):
    key = "sk-or-v1-" + "a1b2c3d4" * 8
    monkeypatch.setenv("TINYHARNESS_ALLOW_SECRET_READS", "1")
    turns = _call("Read", path=".env"), _response(text=f"the key is {key}")
    done = await _run_with_text(
        tmp_path, monkeypatch, *turns, prompt=f"use {key}", DOTenv="TOKEN=quiet-horse-battery-staple\n"
    )
    assert any("quiet-horse" in e.output for e in done if isinstance(e, ToolResult))  # the model saw it
    exported = json.dumps(collector.spans)
    assert "gen_ai.input.messages" in exported
    for secret in (key, "quiet-horse-battery-staple", "sk-test-configured-key-000000"):
        assert secret not in exported


async def test_a_long_conversation_is_exported_with_its_newest_messages(tmp_path, monkeypatch, collector):
    from tinyharness.agent import trace_text

    monkeypatch.setattr(trace_text, "CALL_CHARS", 600)
    monkeypatch.setattr(telemetry, "BATCH_CHARS", 1000)
    turns = _call("Read", path="big.txt"), _response(text="Done.")
    await _run_with_text(tmp_path, monkeypatch, *turns, prompt="p" * 500, **{"big.txt": "z" * 400})
    last = [_facts(s) for s in collector.spans if s["name"].startswith("chat ")][-1]
    sent = json.loads(last["gen_ai.input.messages"])
    assert "earlier messages left out" in sent[0]["parts"][0]["content"] and sent[-1]["role"] == "tool"
    assert len(collector.batches) > 1  # one oversized request would be refused whole
    ids = [s["spanId"] for s in collector.spans]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("level", ["conversation", "metadata"])
async def test_preview_excludes_tool_content_even_with_full_environment(
    level, tmp_path, monkeypatch, collector
):
    """Seen live: the Langfuse turn preview was undefined even for a completed reply."""
    monkeypatch.setenv("TINYHARNESS_TRACE_CONTENT", "1")
    monkeypatch.setenv(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "https://collector.test/api/public/otel/v1/traces"
    )
    token = telemetry.CONTENT_OVERRIDE.set(level)
    try:
        await _run_with_text(
            tmp_path,
            monkeypatch,
            _call("Read", path="hidden.txt"),
            _response(text="all done"),
            prompt="check it",
            **{"hidden.txt": "private payload"},
        )
    finally:
        telemetry.CONTENT_OVERRIDE.reset(token)
    [root] = [_facts(s) for s in collector.spans if "parentSpanId" not in s]
    assert root["langfuse.trace.name"] == "TinyHarness turn"
    assert root["tinyharness.turn.duration_ms"] > 0
    raw = json.dumps(collector.spans)
    assert "hidden.txt" not in raw and "private payload" not in raw
    assert "gen_ai.system_instructions" not in raw
    for name, marker in (("gen_ai.input.messages", "check it"), ("gen_ai.output.messages", "all done")):
        assert (marker in root.get(name, "")) == (level == "conversation")
        assert raw.count(name) == int(level == "conversation")


async def test_probe_with_only_tool_calls_has_a_masked_output(tmp_path, collector, monkeypatch):
    """Seen live: a native get_time calibration had input and no output in Langfuse."""
    from tinyharness.llm.calibration import CalibrationStore

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    server = Server(_call("get_time", timezone="UTC", api_key="sensitive-value"), _response())
    async with Session(options(tmp_path, model="openai:gpt-4o")) as session:
        session.llm = client("openrouter", server, calibration=CalibrationStore(tmp_path / "formats.json"))
        async for _ in session.run("hello"):
            pass
    [probe] = [
        _facts(s)
        for s in collector.spans
        if s["name"].startswith("chat ") and _facts(s).get("tinyharness.call.kind") == "calibration"
    ]
    assert "get_time" in probe["gen_ai.output.messages"]
    assert "UTC" in probe["gen_ai.output.messages"]
    assert "sensitive-value" not in json.dumps(collector.spans)


@pytest.mark.parametrize("level", ["conversation", "full"])
async def test_echoed_credential_file_value_stays_out_of_export(tmp_path, collector, monkeypatch, level):
    monkeypatch.setenv("TINYHARNESS_ALLOW_SECRET_READS", "1")
    token = telemetry.CONTENT_OVERRIDE.set(level)
    try:
        await _run_with_text(
            tmp_path,
            monkeypatch,
            _call("Read", path=".env"),
            _response(text="Found blue-bicycle-quiet"),
            DOTenv="TOKEN=blue-bicycle-quiet\n",
        )
    finally:
        telemetry.CONTENT_OVERRIDE.reset(token)
    raw = json.dumps(collector.spans)
    assert "Found" in raw and "blue-bicycle-quiet" not in raw


def test_cli_override_is_reset_after_failure(monkeypatch):
    from tinyharness.cli import app

    async def run(args, console):
        assert telemetry.CONTENT_OVERRIDE.get() == "metadata"
        raise KeyboardInterrupt

    monkeypatch.setattr(app, "run", run)
    with pytest.raises(SystemExit) as caught:
        main(["--trace-content", "metadata"])
    assert caught.value.code == 130 and telemetry.CONTENT_OVERRIDE.get() is None


async def test_export_header_values_are_masked_and_not_in_hook_environment(tmp_path, monkeypatch, collector):
    from tinyharness.security import sanitized_env

    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret-value-for-tracing")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x-key=opaque%20header%20value,other=123")
    assert not {"LANGFUSE_SECRET_KEY", "OTEL_EXPORTER_OTLP_TRACES_HEADERS"} & sanitized_env().keys()
    await _run_with_text(
        tmp_path, monkeypatch, _response(text="opaque header value"), prompt="secret-value-for-tracing"
    )
    raw = json.dumps(collector.spans)
    assert "opaque header value" not in raw and "secret-value-for-tracing" not in raw
    assert "gen_ai.input.messages" in raw and "gen_ai.output.messages" in raw


async def test_oversized_reply_is_replaced_with_valid_json(tmp_path, monkeypatch, collector):
    from tinyharness.agent import trace_text

    monkeypatch.setattr(trace_text, "CALL_CHARS", 200)
    await _run_with_text(tmp_path, monkeypatch, _response(text="x" * 300))
    [root] = [_facts(s) for s in collector.spans if "parentSpanId" not in s]
    [message] = json.loads(root["gen_ai.output.messages"])
    assert "too large" in message["parts"][0]["content"]


async def test_conversation_includes_skill_command_without_skill_body(tmp_path, collector, monkeypatch):
    from tinyharness.skills import Skill

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    token = telemetry.CONTENT_OVERRIDE.set("conversation")
    try:
        async with Session(options(tmp_path, model="openai:gpt-4o")) as session:
            session.skills.add(Skill("example", "Example", "private skill contents"))
            session.llm = client("openrouter", Server(_response(text="finished")))
            async for _ in session.run_skill("example", "argument"):
                pass
            assert any("private skill contents" in (m.content or "") for m in session.history.messages)
    finally:
        telemetry.CONTENT_OVERRIDE.reset(token)
    raw = json.dumps(collector.spans)
    assert "/example argument" in raw and "private skill contents" not in raw


def test_nested_turn_cannot_escalate_conversation_to_full(monkeypatch, collector):
    endpoint = telemetry.traces_endpoint()
    chosen = telemetry.CONTENT_OVERRIDE.set("conversation")
    parent = telemetry.ACTIVE_TRACE.set(TurnTrace(endpoint, "parent", object()))
    try:
        telemetry.CONTENT_OVERRIDE.reset(chosen)
        monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
        assert TurnTrace(endpoint, "child", object()).content == "metadata"
    finally:
        telemetry.ACTIVE_TRACE.reset(parent)


async def test_latest_trace_id_follows_the_turn_even_after_reconfiguration(tmp_path, monkeypatch, collector):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path)) as session:
        first = (await turn(session, "one", "hello"))[-1]
        monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
        assert first.trace_id and session.trace_id == first.trace_id
        second = (await turn(session, "two", "world"))[-1]
        monkeypatch.delenv("OTEL_SDK_DISABLED")
        assert second.trace_id == session.trace_id == ""


@pytest.mark.parametrize(("status", "expected"), [(401, 1), (413, 1), (503, 2)])
async def test_refused_batches_release_payloads_and_bound_retries(monkeypatch, status, expected):
    requests = []

    def refuse(request):
        requests.append(request)
        return httpx.Response(status)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_: real(transport=httpx.MockTransport(refuse)))
    trace = TurnTrace("https://collector.test/v1/traces", "turn_reject", object())
    trace.spans[trace.root] = {"name": "test", "fields": {}, "texts": {"gen_ai.input.messages": "payload"}}
    for _ in range(4):
        await trace._send(list(trace.spans))
    assert not trace.spans and len(requests) == expected


async def test_malformed_collector_cannot_fail_the_turn(tmp_path, monkeypatch, collector):
    collector.reply = httpx.Response(401)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "https://[bad")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    async with Session(options(tmp_path)) as session:
        assert isinstance((await turn(session, "hi", "Hello."))[-1], Done)


def test_cli_off_disables_export_without_changing_connection(monkeypatch, collector):
    from tinyharness.cli import app
    from tinyharness.config import read_tracing, save_tracing

    save_tracing("https://saved.test/v1/traces", {}, "full")

    async def run(args, console):
        assert not telemetry.traces_endpoint()
        assert not telemetry.exports_text()

    monkeypatch.setattr(app, "run", run)
    main(["--trace-content", "off"])
    assert telemetry.traces_endpoint()
    assert read_tracing().content == "full"


async def test_prompt_suggestions_are_distinct_filterable_traces(tmp_path, collector, monkeypatch):
    """Seen live: the session interleaved suggestions and user turns under the same label."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("TH_TASK", "example")
    monkeypatch.setenv(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "https://collector.test/api/public/otel/v1/traces"
    )
    server = Server(_response(_BILL, "Hello"), _response(_BILL, "Show me the tests"))
    async with Session(options(tmp_path, model="openai:gpt-4o")) as session:
        session.llm = client("openrouter", server)
        async for _ in session.run("hello"):
            pass
        assert await session.suggest_next() == "Show me the tests"
        assert session.usage.cost == 0.02

    roots = {s["name"]: s for s in collector.spans if "parentSpanId" not in s}
    assert set(roots) == {"invoke_agent example", "tinyharness.prompt_suggestion"}
    suggestion = roots["tinyharness.prompt_suggestion"]
    normal = roots["invoke_agent example"]
    assert suggestion["traceId"] != normal["traceId"]
    assert _facts(suggestion)["gen_ai.conversation.id"] == _facts(normal)["gen_ai.conversation.id"]
    assert "gen_ai.operation.name" not in _facts(suggestion)
    assert _facts(normal)["langfuse.trace.name"] == "example"
    assert "tinyharness.background" not in _facts(normal)

    spans = [s for s in collector.spans if s["traceId"] == suggestion["traceId"]]
    assert len(spans) == 3
    assert all(_facts(s)["langfuse.trace.name"] == "Prompt suggestion" for s in spans)
    assert all(_facts(s)["tinyharness.background"] is True for s in spans)
    assert all(_facts(s)["tinyharness.call.kind"] == "suggestion" for s in spans)
    [model] = [_facts(s) for s in spans if s["name"].startswith("chat ")]
    assert model["gen_ai.usage.cost"] == 0.01
