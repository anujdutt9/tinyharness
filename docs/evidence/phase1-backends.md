# Phase 1 Langfuse and MLflow readback

The same three GPT-6 Luna fixtures and injected HTTP 503 from the
[Phase 1 telemetry benchmark](phase1-benchmark.md#direct-telemetry-check-with-retries)
ran once per revision. The older revision passed all three tasks and produced no OTLP.
The current revision passed all three tasks and produced 41 spans. The benchmark's
loopback witness first checked the local log and OTLP against OpenRouter's responses.
It then posted the same OTLP bytes and trace IDs to the configured Langfuse project and
a new MLflow 3.19.0 experiment. This used six agent runs total, with each current run
feeding both backends. Both writes used metadata-only export.

[Raw backend results and trace IDs](phase1-backends-luna.json) ·
[Backend benchmark runner](../../scripts/evidence/phase1_backends.py)

## What both backends stored

| Fixture | Spans in each backend | Tokens in each backend | Provider-reported USD |
|---|---:|---:|---:|
| Lookup | 11 | 3,821 | 0.00028280 |
| Recover after the missing file | 15 | 5,837 | 0.00032113 |
| Edit configuration | 15 | 5,922 | 0.00035064 |
| Total | 41 | 15,580 | 0.00095457 |

The script independently queried the Langfuse v2 observations API, and the MLflow
trace metadata and span artifact APIs. All 48 backend assertions passed, eight for
each task in each backend.

- Both retained identical span IDs, parent relationships and error status. The injected
  HTTP 503 was an errored attempt under the same logical call as its successful retry.
  Recovery showed one failed Read and one successful Read.
- Langfuse stored 3 AGENT, 11 GENERATION and 5 TOOL observations. MLflow stored
  3 AGENT, 11 CHAT_MODEL and 5 TOOL spans. Attempts, permissions and evaluator
  results stayed distinct from tool executions. The evaluator's true verdict was
  present in each trace. The remaining 22 records use generic span types in both APIs.
- Langfuse's observation usage totals and MLflow's trace-header token totals matched the
  provider. Both retained the original per-generation cost attributes. The Langfuse
  observation rollups and MLflow trace-header cost rollups also matched within
  0.00000001 USD per trace. The raw result keeps both rollups separately.
- The stored agent, model and tool observations had no input/output payloads. The API
  results also omitted fixture prompt and answer markers from span attributes.

The readback checks persisted backend data and classifications. Browser rendering is
outside this run. Cancellation, background jobs and content modes are covered by the
[session checks](telemetry-sessions.md), [execution evidence](execution-correctness.md)
and [Langfuse capture tests](langfuse.md).

## Reproduce

Use a saved Langfuse connection with read access, an available local MLflow server
and an exported OpenRouter key. The run creates fresh synthetic traces and a new MLflow
experiment. It makes billed provider calls. See the [backend setup](../verified-backends.md).

```sh
baseline=$(mktemp -d)
git archive b944c71 tinyharness | tar -xf - -C "$baseline"
uv run --with opentelemetry-proto python scripts/evidence/phase1_backends.py \
  --before "$baseline" --mlflow http://127.0.0.1:5600 \
  --out docs/evidence/phase1-backends-luna.json
```
