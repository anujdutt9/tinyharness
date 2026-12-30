"""Capture first task requests and measure prompt/schema swaps on fixed hosted models."""

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

import httpx
import phase1_compare as compare
from phase11_hosted import ENDPOINT, MODELS, settings
from phase11_tasks import FIXTURES

from tinyharness.config import dotenv_values, read_auth


def sections(system, harness):
    text = "\n\n".join(m["content"] for m in system)
    if harness == "tinyharness":
        parts = re.split(r"(?m)^# ", text)
        result = {"Introduction": len(parts[0].encode())}
        for part in parts[1:]:
            title = part.splitlines()[0]
            result[title] = len(("# " + part).encode())
        return result
    result = {}
    span_pattern = r"<([a-z_]+)>\n.*?\n</\1>"
    for match in re.finditer(span_pattern, text, re.S):
        result[match.group(1)] = len(match.group().encode())
    result["preamble and separators"] = len(text.encode()) - sum(result.values())
    return result


def capture(harness, model):
    captured = []

    class Recorder(compare.Relay):
        def forward(self, handler):
            payload = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
            row = self.prepare(payload)
            if row is None:
                handler.send_error(400)
                return
            if row["purpose"] == "first_task":
                captured.append(payload)
            name = "function" if row["purpose"] == "calibration" else "stop"
            delta = {"role": "assistant", "content": "fixture response"}
            if name == "function":
                delta = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_probe",
                            "type": "function",
                            "function": {"name": "get_time", "arguments": '{"timezone":"UTC"}'},
                        }
                    ],
                }
            message = {
                "id": "chatcmpl-fixture",
                "created": 1,
                "object": "chat.completion.chunk",
                "model": model,
            }
            rows = [
                {**message, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                {
                    **message,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "tool_calls" if name == "function" else "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 16, "completion_tokens": 4, "total_tokens": 20},
                },
            ]
            payload = "".join(f"data: {json.dumps(item)}\n\n" for item in rows) + "data: [DONE]\n\n"
            row["status"], row["usage"] = 200, [16, 4]
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.end_headers()
            handler.wfile.write(payload.encode())

    original = compare.Relay
    compare.Relay = Recorder
    try:
        with tempfile.TemporaryDirectory(prefix="th-prompt-audit-") as folder:
            compare.trial(
                harness,
                "code-units",
                model,
                "http://unused",
                Path(folder).resolve(),
                25,
                fixture=FIXTURES["code-units"],
            )
    finally:
        compare.Relay = original
    (payload,) = captured
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    report = {}
    for model in MODELS:
        captured = {name: capture(name, model) for name in ("tinyharness", "pi")}
        system = {
            name: [m for m in payload["messages"] if m["role"] in ("system", "developer")]
            for name, payload in captured.items()
        }
        report[model] = {
            "wire_bytes": {name: compare.component_bytes(payload) for name, payload in captured.items()},
            "system_sections_bytes": {name: sections(messages, name) for name, messages in system.items()},
            "tool_schema_bytes": {
                name: {
                    tool["function"]["name"]: len(
                        json.dumps(tool, ensure_ascii=False, separators=(",", ":")).encode()
                    )
                    for tool in payload["tools"]
                }
                for name, payload in captured.items()
            },
        }
        if args.measure:
            key = (
                os.environ.get("OPENROUTER_API_KEY")
                or dotenv_values(compare.ROOT / ".env").get("OPENROUTER_API_KEY")
                or read_auth().get("openrouter")
            )
            if not key:
                raise SystemExit("OpenRouter credential unavailable")
            users = [m for m in captured["tinyharness"]["messages"] if m["role"] == "user"]
            counts = {}
            for system_name, profile in system.items():
                for tools_name, payload in captured.items():
                    response = httpx.post(
                        ENDPOINT + "/v1/chat/completions",
                        trust_env=False,
                        timeout=30,
                        headers={"Authorization": f"Bearer {key}"},
                        json={
                            "model": model,
                            "messages": profile + users,
                            "tools": payload["tools"],
                            "provider": settings(model),
                            "max_tokens": 16,
                            "tool_choice": "none",
                            "temperature": 0,
                        },
                    )
                    response.raise_for_status()
                    data = response.json()
                    assert data["provider"].casefold() == MODELS[model]
                    usage = data["usage"]
                    counts[f"{system_name} system + {tools_name} tools"] = usage["prompt_tokens"]
            report[model]["controlled_provider_input_tokens"] = counts
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
