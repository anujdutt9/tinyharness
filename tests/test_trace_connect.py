"""`tinyharness trace connect`: a tracing tool set up once, by URL and keys."""

import base64
import http.server
import json
import os
import threading

import pytest

from tinyharness.agent import telemetry
from tinyharness.cli.trace import run_trace
from tinyharness.config import load_config, read_auth, read_tracing, save_tracing
from tinyharness.paths import auth_path


@pytest.fixture
def backend():
    """A tracing tool that wants Langfuse's keys, on a real port."""
    got, wanted = [], "Basic " + base64.b64encode(b"pk-lf-good:sk-lf-good").decode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ok = self.headers.get("Authorization") == wanted
            code = 404 if self.path != "/api/public/otel/v1/traces" else 200 if ok else 401
            if code == 200:
                got.append((dict(self.headers), body))
            self.send_response(code)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.url, server.got = f"http://127.0.0.1:{server.server_port}", got
    yield server
    server.shutdown()
    server.server_close()


def connect(*argv):
    with pytest.raises(SystemExit) as end:
        run_trace(["connect", *argv])
    return end.value.code


def langfuse(monkeypatch, url, secret="sk-lf-good"):
    monkeypatch.setenv("LANGFUSE_BASE_URL", url)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-good")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", secret)


def test_langfuse_needs_only_its_url_and_two_keys(monkeypatch, backend, capsys):
    langfuse(monkeypatch, backend.url + "/")
    assert connect("langfuse") == 0
    assert telemetry.traces_endpoint() == f"{backend.url}/api/public/otel/v1/traces"
    assert backend.got[0][0]["x-langfuse-ingestion-version"] == "4"
    assert "sk-lf-good" not in capsys.readouterr().out
    # Windows reports DOS read-only semantics through st_mode, rather than POSIX access bits.
    if os.name != "nt":
        assert auth_path().stat().st_mode & 0o077 == 0
    with pytest.raises(SystemExit):
        run_trace(["disconnect"])
    assert telemetry.traces_endpoint() == ""


def test_a_refused_key_is_said_at_once_and_not_saved(monkeypatch, backend, capsys):
    langfuse(monkeypatch, backend.url, secret="sk-lf-wrong")
    assert connect("langfuse") == 1
    out = capsys.readouterr().out
    assert "refused the key" in out and "Nothing saved" in out and "sk-lf-wrong" not in out
    assert not read_tracing().endpoint


def test_any_tool_connects_by_its_address(backend, capsys):
    key = base64.b64encode(b"pk-lf-good:sk-lf-good").decode()
    assert connect(f"{backend.url}/api/public/otel", "--header", f"Authorization=Basic {key}") == 0
    assert connect(backend.url) == 1 and "no trace receiver there" in capsys.readouterr().out
    assert connect("http://127.0.0.1:1") == 1 and "couldn't reach it" in capsys.readouterr().out
    assert connect("langfuze") == 1 and "langfuse" in capsys.readouterr().out
    assert (
        read_tracing().endpoint == f"{backend.url}/api/public/otel/v1/traces"
    )  # a failure keeps the old one


def test_a_saved_key_is_never_sent_to_an_address_from_the_environment(monkeypatch):
    save_tracing("http://saved.test/v1/traces", {"Authorization": "Basic c2VjcmV0LXNlY3JldA=="})
    assert telemetry._headers()["Authorization"].startswith("Basic ")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://other.test")
    assert telemetry.traces_endpoint() == "http://other.test/v1/traces"
    assert "Authorization" not in telemetry._headers()


def test_the_tracing_key_is_masked_in_logs_and_is_no_model_provider():
    save_tracing("http://saved.test/v1/traces", {"Authorization": "Basic c2VjcmV0LXNlY3JldA==", "v": "4"})
    values = load_config().credential_values().values()
    assert "Basic c2VjcmV0LXNlY3JldA==" in values and "4" not in values
    assert "tracing" not in read_auth()


def test_sending_text_is_a_choice_about_one_address(monkeypatch, backend, capsys):
    langfuse(monkeypatch, backend.url)
    assert connect("langfuse") == 0 and not telemetry.exports_text()  # nobody there to ask
    assert "Not included" in capsys.readouterr().out
    assert connect("langfuse", "--text") == 0 and telemetry.exports_text()
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://other.test")
    assert not telemetry.exports_text()
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    assert telemetry.exports_text()


def test_saved_capture_is_scoped_and_connection_is_frozen_per_turn(monkeypatch, backend):
    langfuse(monkeypatch, backend.url)
    assert connect("langfuse", "--trace-content", "conversation") == 0
    endpoint = telemetry.traces_endpoint()
    first = telemetry.TurnTrace(endpoint, "one", object())
    assert first.content == "conversation"
    save_tracing("https://new.test/v1/traces", {"Authorization": "Bearer other"}, "full")
    assert first.headers["Authorization"].startswith("Basic ")
    assert first.content == "conversation"
    stale = telemetry.TurnTrace(endpoint, "two", object())
    assert stale.content == "metadata" and "Authorization" not in stale.headers
    assert connect("langfuse", "--no-text") == 0 and read_tracing().content == "metadata"


def test_invalid_saved_consent_fails_closed_and_legacy_opt_in_is_preserved():
    import json

    save_tracing("https://saved.test/v1/traces", {})
    for settings, expected in [
        ({"text": True}, "full"),
        ({"text": "false"}, "metadata"),
        ({"text": True, "content": "invalid"}, "metadata"),
    ]:
        auth_path().write_text(
            json.dumps({"tracing": {"endpoint": "https://saved.test/v1/traces", **settings}})
        )
        assert read_tracing().content == expected


def test_interactive_setup_accepts_conversation_with_no_flag(monkeypatch, backend):
    from tinyharness.cli import connect as cli_connect

    async def accept_default(_title, _options, current=None, **_kwargs):
        assert current == "conversation"
        return current

    monkeypatch.setattr(cli_connect.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli_connect, "pick", accept_default)
    langfuse(monkeypatch, backend.url)
    assert connect("langfuse") == 0
    assert read_tracing().content == "conversation"


def test_change_saved_content_without_reconnecting(backend, capsys):
    endpoint = backend.url + "/v1/traces"
    save_tracing(endpoint, {"Authorization": "Bearer example"}, "conversation")
    with pytest.raises(SystemExit) as result:
        run_trace(["content", "metadata"])
    assert result.value.code == 0
    saved = read_tracing()
    assert saved.endpoint == endpoint
    assert saved.headers == {"Authorization": "Bearer example"}
    assert saved.content == "metadata"
    assert not backend.got
    with pytest.raises(SystemExit) as result:
        run_trace(["content"])
    assert result.value.code == 0
    assert "metadata" in capsys.readouterr().out
