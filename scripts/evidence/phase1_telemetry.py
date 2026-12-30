"""Check local records and exported OTLP against provider and SDK observations."""

from __future__ import annotations

import json
from collections import Counter
from math import isclose
from typing import Any

from tracing import facts


def check_telemetry(
    observed: dict[str, Any],
    rows: list[dict[str, Any]],
    replies: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    invalid: list[str],
    private_text: list[str],
) -> dict[str, bool]:
    """Grade trace coverage, relationships, totals and metadata isolation."""
    details = {span["spanId"]: (span, facts(span)) for span in spans}
    chats = [attributes for span, attributes in details.values() if span["name"].startswith("chat ")]
    attempts = [
        (span, attributes)
        for span, attributes in details.values()
        if span["name"].startswith("tinyharness.attempt ")
    ]
    successful_parents = {
        span.get("parentSpanId") for span, attrs in attempts if attrs.get("http.response.status_code") == 200
    }
    by_reply = {attrs.get("gen_ai.response.id"): attrs for attrs in chats}
    successful = [reply for reply in replies if reply["status"] == 200]
    measured = [reply for reply in successful if reply["usage"] is not None]
    all_usage = bool(successful) and len(measured) == len(successful)

    local_attempts = [row for row in rows if row["event"] == "model_attempt_end"]
    provider_statuses = Counter(reply["status"] for reply in replies)

    def ids(event: str, key: str) -> Counter:
        return Counter(row.get(key) for row in rows if row["event"] == event)

    costs = [reply["usage"].get("cost") for reply in measured]
    exported_cost = sum(attrs.get("gen_ai.usage.cost", 0) for _, attrs in details.values())
    exported_tools = Counter(
        (
            attrs.get("gen_ai.tool.call.id"),
            attrs.get("gen_ai.tool.name"),
            span.get("status", {}).get("code") == 2,
        )
        for span, attrs in details.values()
        if span["name"].startswith("execute_tool ")
    )
    roots = [span for span in spans if not span.get("parentSpanId")]
    tool_results = Counter(tuple(tool) for tool in observed.get("tools", []))
    payload = json.dumps(spans)
    return {
        "local_call_lifecycle": bool(local_attempts)
        and ids("model_call_start", "model_call")
        == ids("model_call_end", "model_call")
        == ids("usage", "model_call"),
        "local_attempt_lifecycle": bool(local_attempts)
        and ids("model_attempt_start", "attempt") == ids("model_attempt_end", "attempt")
        and Counter(row.get("http_status") for row in local_attempts) == provider_statuses
        and Counter(row.get("response_id") for row in local_attempts if row.get("http_status") == 200)
        == Counter(reply["id"] for reply in successful),
        "valid_otlp": bool(spans) and not invalid,
        "one_linked_trace": len(roots) == 1
        and len(details) == len(spans)
        and roots[0]["name"].startswith("invoke_agent")
        and all(span["traceId"] == observed.get("trace_id") for span in spans)
        and facts(roots[0]).get("tinyharness.turn.id") == observed.get("turn_id")
        and all(span.get("parentSpanId", span["spanId"]) in details for span in spans),
        "provider_attempts_and_retry": provider_statuses[503] == 1
        and Counter(attrs.get("http.response.status_code") for _, attrs in attempts) == provider_statuses
        and any(
            span.get("status", {}).get("code") == 2
            and attrs.get("http.response.status_code") == 503
            and span.get("parentSpanId") in successful_parents
            for span, attrs in attempts
        ),
        "reply_ids_and_token_counts": all_usage
        and len(by_reply) == len(chats) == len(measured)
        and all(
            reply["id"]
            and by_reply.get(reply["id"], {}).get("gen_ai.usage.input_tokens")
            == reply["usage"]["prompt_tokens"]
            and by_reply.get(reply["id"], {}).get("gen_ai.usage.output_tokens")
            == reply["usage"]["completion_tokens"]
            for reply in measured
        ),
        "usage_only_on_logical_calls": bool(chats)
        and all(
            span["name"].startswith("chat ")
            for span, attrs in details.values()
            if any(key.startswith("gen_ai.usage.") for key in attrs)
        ),
        "cost_matches_provider": bool(chats)
        and all_usage
        and (
            not any(cost is not None for cost in costs)
            or (None not in costs and isclose(exported_cost, sum(costs), rel_tol=0, abs_tol=1e-9))
        ),
        "tool_results_and_errors": bool(tool_results) and exported_tools == tool_results,
        "permissions_and_evaluator": bool(tool_results)
        and Counter(
            attrs.get("gen_ai.tool.call.id") or attrs.get("tinyharness.tool.call.id")
            for span, attrs in details.values()
            if span["name"].startswith("tinyharness.permission ")
        )
        == Counter(tool[0] for tool in observed.get("tools", []))
        and [
            attrs.get("tinyharness.evaluation.fixture_files_present")
            for span, attrs in details.values()
            if span["name"].startswith("tinyharness.evaluation")
        ]
        == [True],
        "metadata_omits_fixture_content": bool(spans) and not any(text in payload for text in private_text),
    }
