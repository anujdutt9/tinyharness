"""Replay identical Phase 1 OTLP batches to Langfuse and MLflow, then read both back."""

from __future__ import annotations

import argparse
import base64
import json
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler
from math import isclose
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from langfuse import observations
from phase1_benchmark import TASKS, OpenRouterWitness, digest, run
from tracing import facts

MODEL = "openai/gpt-6-luna"
INPUT = "gen_ai.usage.input_tokens"
OUTPUT = "gen_ai.usage.output_tokens"
COST = "gen_ai.usage.cost"


class BackendWitness(OpenRouterWitness):
    """Preserve the exact wire batches while retaining the existing trace assertions."""

    def __init__(self) -> None:
        self.wire: list[bytes] = []
        super().__init__("https://openrouter.ai/api/v1", "")

    def _traces(self, to: BaseHTTPRequestHandler, body: bytes) -> None:
        self.wire.append(body)
        super()._traces(to, body)


def decode(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def langfuse_rows(client: httpx.Client, trace: str, count: int) -> list[dict]:
    """Normalize stored observations without saving any payload text."""
    return [
        {
            "id": row["id"],
            "parent": row["parentObservationId"],
            "trace": row["traceId"],
            "name": row["name"],
            "type": row["type"],
            "error": row["level"] == "ERROR",
            "attrs": {
                key.removeprefix("attributes."): decode(val)
                for key, val in decode(row.get("metadata") or {}).items()
            },
            "usage": row.get("usageDetails") or {},
            "cost": (row.get("costDetails") or {}).get("total"),
            "has_io": bool(row.get("input") or row.get("output")),
        }
        for row in observations(client, trace, count, initial_delay=4)
    ]


def mlflow_rows(client: httpx.Client, trace: str) -> tuple[list[dict], dict]:
    """Read back spans and the usage shown on the MLflow trace header."""
    ref = f"tr-{trace}"
    saved = client.get("ajax-api/3.0/mlflow/get-trace-artifact", params={"request_id": ref})
    saved.raise_for_status()
    info = client.get(f"ajax-api/3.0/mlflow/traces/{ref}")
    info.raise_for_status()
    metadata = info.json()["trace"]["trace_info"]["trace_metadata"]
    rows = []
    for row in saved.json()["spans"]:
        attrs = {key: decode(value) for key, value in row["attributes"].items()}
        rows.append(
            {
                "id": base64.b64decode(row["span_id"]).hex(),
                "parent": base64.b64decode(row["parent_span_id"]).hex() if row["parent_span_id"] else None,
                "trace": base64.b64decode(row["trace_id"]).hex(),
                "name": row["name"],
                "type": attrs.get("mlflow.spanType", "UNKNOWN"),
                "error": row["status"]["code"] == "STATUS_CODE_ERROR",
                "attrs": attrs,
                "has_io": bool(attrs.get("mlflow.spanInputs") or attrs.get("mlflow.spanOutputs")),
            }
        )
    return rows, {
        "usage": json.loads(metadata["mlflow.trace.tokenUsage"]),
        "cost": json.loads(metadata.get("mlflow.trace.cost") or "{}").get("total_cost"),
    }


def compare(
    sent: list[dict],
    stored: list[dict],
    *,
    backend: str,
    private_text: tuple[str, ...],
    header: dict | None = None,
) -> dict:
    """Check backend-visible fields against the independently verified OTLP batches."""
    expected = {s["spanId"]: s for s in sent}
    actual = {s["id"]: s for s in stored}
    chats = {sid for sid, s in expected.items() if s["name"].startswith("chat ")}
    tools = {sid for sid, s in expected.items() if s["name"].startswith("execute_tool ")}
    evaluation = {sid for sid, s in expected.items() if s["name"].startswith("tinyharness.evaluation ")}
    attrs = {sid: facts(s) for sid, s in expected.items()}
    attempts = {sid for sid, span in expected.items() if span["name"].startswith("tinyharness.attempt ")}
    by_span = all(
        actual.get(sid, {}).get("parent") == s.get("parentSpanId")
        and actual.get(sid, {}).get("trace") == s["traceId"]
        and actual.get(sid, {}).get("error") == (s.get("status", {}).get("code") == 2)
        for sid, s in expected.items()
    )
    input_tokens = sum(a.get(INPUT, 0) for a in attrs.values())
    output_tokens = sum(a.get(OUTPUT, 0) for a in attrs.values())
    if backend == "langfuse":
        shown_tokens = sum(row["usage"].get("total", 0) for row in stored)
        usage = shown_tokens == input_tokens + output_tokens and all(
            actual.get(sid, {}).get("usage", {}).get("total") == attrs[sid][INPUT] + attrs[sid][OUTPUT]
            for sid in chats
        )
        model_type = {"GENERATION"}
        cost_totals = [actual[sid]["cost"] for sid in chats if sid in actual]
        displayed_cost = (
            sum(cost_totals) if len(cost_totals) == len(chats) and None not in cost_totals else None
        )
    else:
        assert header is not None
        header_usage = header["usage"]
        shown_tokens = header_usage["input_tokens"] + header_usage["output_tokens"]
        usage = (header_usage["input_tokens"], header_usage["output_tokens"]) == (
            input_tokens,
            output_tokens,
        ) and all(
            (
                actual.get(sid, {}).get("attrs", {}).get(INPUT),
                actual.get(sid, {}).get("attrs", {}).get(OUTPUT),
            )
            == (attrs[sid][INPUT], attrs[sid][OUTPUT])
            for sid in chats
        )
        model_type = {"LLM", "CHAT_MODEL"}
        displayed_cost = header["cost"]
    expected_cost = sum(a.get(COST, 0) for a in attrs.values())
    recorded_cost = sum(row["attrs"].get(COST, 0) for row in stored)
    stored_attrs = json.dumps([row["attrs"] for row in stored])
    return {
        "spans": len(stored),
        "types": dict(Counter(row["type"] for row in stored)),
        "names": [row["name"] for row in stored],
        "errors": [row["name"] for row in stored if row["error"]],
        "tokens": shown_tokens,
        "provider_cost_attribute_usd": round(recorded_cost, 8),
        "cost_rollup_usd": round(displayed_cost, 8) if displayed_cost is not None else None,
        "checks": {
            "same_span_ids_and_hierarchy": len(stored) == len(sent)
            and actual.keys() == expected.keys()
            and by_span,
            "generation_and_tool_classification": chats
            == {r["id"] for r in stored if r["type"] in model_type}
            and tools == {r["id"] for r in stored if r["type"] == "TOOL"},
            "retry_http_status_matches": bool(attempts)
            and all(
                actual.get(sid, {}).get("attrs", {}).get("http.response.status_code")
                == attrs[sid].get("http.response.status_code")
                for sid in attempts
            ),
            "usage_matches": usage,
            "provider_cost_attribute_matches": expected_cost > 0
            and isclose(recorded_cost, expected_cost, abs_tol=1e-9),
            "cost_rollup_matches": displayed_cost is not None
            and isclose(displayed_cost, expected_cost, rel_tol=0, abs_tol=1e-8),
            "evaluator_result_matches": bool(evaluation)
            and all(
                actual.get(sid, {}).get("attrs", {}).get("tinyharness.evaluation.fixture_files_present")
                is True
                for sid in evaluation
            ),
            "metadata_has_no_payloads": not any(r["has_io"] for r in stored)
            and not any(text in stored_attrs for text in private_text),
        },
    }


def main() -> int:
    from tinyharness.config import read_tracing

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--mlflow", default="http://127.0.0.1:5600")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = read_tracing()
    if not cfg.endpoint.endswith("/api/public/otel/v1/traces") or not cfg.headers:
        parser.error("A saved Langfuse connection is required")
    if urlsplit(args.mlflow).hostname != "127.0.0.1":
        parser.error("Use a local MLflow server")
    witness = BackendWitness()
    sources = {"before": args.before.resolve(), "after": Path.cwd()}
    trials = []
    exports = []
    with (
        httpx.Client(base_url=args.mlflow + "/", timeout=20) as mlflow,
        httpx.Client(
            base_url=cfg.endpoint.removesuffix("otel/v1/traces"), headers=cfg.headers, timeout=20
        ) as lf,
    ):
        response = mlflow.post(
            "api/2.0/mlflow/experiments/create", json={"name": f"tinyharness-phase1-{time.time_ns()}"}
        )
        response.raise_for_status()
        experiment = response.json()["experiment_id"]
        version = mlflow.get("version")
        version.raise_for_status()
        for index, task in enumerate(TASKS):
            order = ("before", "after") if index % 2 == 0 else ("after", "before")
            for variant in order:
                start = len(witness.wire)
                span_start = len(witness.batches)
                with tempfile.TemporaryDirectory(prefix="th-backends-") as folder:
                    result = run(
                        sources[variant], witness, task, MODEL, Path(folder).resolve(), telemetry=True
                    )
                trial = {"variant": variant, **result}
                trials.append(trial)
                spans = [span for batch in witness.batches[span_start:] for span in batch]
                trial["trace_id"] = spans[0]["traceId"] if spans else None
                if spans:
                    for body in witness.wire[start:]:
                        for client, path, headers in (
                            (lf, "otel/v1/traces", {}),
                            (mlflow, "v1/traces", {"x-mlflow-experiment-id": experiment}),
                        ):
                            reply = client.post(
                                path, content=body, headers={"Content-Type": "application/json", **headers}
                            )
                            reply.raise_for_status()
                    exports.append((trial, spans))
                print(variant, task, "local spans", len(spans), flush=True)

        def readback(export: tuple[dict, list[dict]]) -> dict:
            trial, spans = export
            trace = trial["trace_id"]
            stored_mlflow, usage = mlflow_rows(mlflow, trace)
            stored_lf = langfuse_rows(lf, trace, len(spans))
            task = TASKS[trial["task"]]
            private_text = (task.prompt[:35], task.answer)
            return {
                "mlflow": compare(
                    spans, stored_mlflow, backend="mlflow", private_text=private_text, header=usage
                ),
                "langfuse": compare(spans, stored_lf, backend="langfuse", private_text=private_text),
            }

        with ThreadPoolExecutor(max_workers=2) as pool:
            for (trial, _), result in zip(exports, pool.map(readback, exports), strict=True):
                trial["stored"] = result
        passed = len(exports) == len(TASKS) and all(
            t["passed"]
            and (
                not t["otel_spans"]
                if t["variant"] == "before"
                else all(t["telemetry"].values())
                and all(all(s["checks"].values()) for s in t["stored"].values())
            )
            for t in trials
        )
        args.out.write_text(
            json.dumps(
                {
                    "model": MODEL,
                    "source_sha256": {name: digest(source) for name, source in sources.items()},
                    "mlflow_experiment": experiment,
                    "mlflow_version": version.text.strip(),
                    "passed": passed,
                    "trials": trials,
                },
                indent=2,
            )
            + "\n"
        )
        print("PASS" if passed else "CHECK RESULTS", flush=True)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
