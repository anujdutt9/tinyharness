# Model-call accounting

The session meter, local trace and exported spans should agree on what was billed.
The check uses the request count and usage sent by an independent HTTP fixture, then
compares a real model's replies with the SDK and MLflow.

## What changed

An auxiliary call could appear in a trace without reaching the session meter. Manual
compaction could send a request without recording a call at all. An overloaded stream
that reported usage could also pass those counters on to a retry that omitted usage.

Each HTTP attempt now starts with fresh counters. The client collects usage before an
attempt ends, including when a stream is interrupted. The enclosing logical call submits
one total to the existing meter. Calibration runs inside the original call with its own
counters. The original call's final response still determines the context size used for
compaction. The largest request is measured separately from the sum of retries.

A rejected request without usage adds no charge to the recorded sum. When a completed
reply omits usage, totals for missing fields stay unknown. Known contributions remain
in the individual attempt records. Only the logical model span carries usage in OTLP.

## Independent fixture

[Runner](../../scripts/evidence/accounting.py) · [Original](accounting-before.json) ·
[Local tracing](accounting-after.json) · [Local tracing and export](accounting-export.json)

Each configuration runs one warm-up and 40 measured turns. Every turn calls the fixture
twice with a Read in between. The final manual summary is measured separately. The fixture
returns 100 input and five output tokens on each call. The baseline is the source tree at
`b944c71`. The JSON files identify each checkout by a digest of its Python sources.

| Configuration | Median turn | Requests / metered calls | Summary requests / metered calls | Summary tokens counted |
|---|---:|---:|---:|---:|
| Original | 87.157 ms | 80 / 80 | 1 / 0 | 0 |
| Current, local only | 78.295 ms | 80 / 80 | 1 / 1 | 105 |
| Current, export on | 113.676 ms | 80 / 80 | 1 / 1 | 105 |

There were zero extra inference requests. The local-only median met the proposed 5% overhead
target on this fixture. Export added 35.381 ms over local tracing. No batches reached the
receiver with export off. It received 42 with export on, including warm-up and compaction.
Other work was running on the machine during measurements. These timings varied across runs.

The fixture measures harness work with instant answers. The loopback receiver acknowledges
batches without storing them. These timings do not measure hosted model latency, network
variability or dashboard processing. The runs are sequential on one Mac. Differences between
medians are descriptive. Scanning credentials once per record keeps redaction current across
key rotation without repeating the environment scan for every field.

## Real-model verification

The [tracing runner](../../scripts/evidence/tracing.py) records responses independently
of TinyHarness, injects a 503 and checks the raw OTLP batches against the OpenTelemetry
schema. It then reads back MLflow's spans and totals. The task includes a missing file,
a code change, a test and delegation. See [tracing methodology](tracing.md).

| Local Qwen 3.5 9B | Time | Logical calls / HTTP requests | Spans | Input | Output | Test USD | Checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Run 1](accounting-qwen.json) | 145.9 s | 10 / 11 | 38 | 47,760 | 871 | 0.056959 | 23/23 |
| [Run 2](accounting-qwen-repeat.json) | 185.8 s | 11 / 12 | 45 | 45,649 | 1,254 | 0.060107 | 23/23 |

Both runs solved the task. The server, session meter, exported trace and MLflow agreed on
the token counts. The first run preceded the final redaction optimization and mixed-cache
retry correction. The second used the updated code. Both forced-stop exercises delivered
three finished spans while the tool was still running. These are correctness checks on a
single workload. They do not provide a matched real-model overhead comparison.

Local Qwen has no provider bill. The cost check uses test prices of $2 per million
fresh input tokens, $0.50 per million cached input tokens and $10 per million output
tokens. The separate forced-stop exercise checks that completed spans were visible before
the process died. An abrupt kill can still lose unfinished work.

## Regression coverage and limits

[Trace tests](../../tests/test_trace.py) exercise complete and partial retry combinations,
parallel classifier and search calls, nested calibration, manual summarization, an interrupted
stream, an incomplete side call, collector errors and a final job during async shutdown.
[Redaction tests](../../tests/test_security.py) change a credential between records.
The async close deadline bounds delivery time. Synchronous close preserves the local log
but does not await the collector. Trace IDs permit lookup even if the client timed out
before the backend acknowledged the batch.

These runs cover local Chat Completions and MLflow 3.19. They do not establish a
performance guarantee across providers, verify external evaluator clients, validate
Langfuse, or show an improvement in task success.

## Reproduce

Run from the repository root with the project's development environment. The first
check is expected to exit 1 because the original code omits the summary.

```sh
base=$(mktemp -d)
git archive b944c71 tinyharness | tar xf - -C "$base"
uv run python scripts/evidence/accounting.py "$base" --out "$base/before.json"
uv run python scripts/evidence/accounting.py . --out "$base/after.json"
uv run python scripts/evidence/accounting.py . --export --out "$base/export.json"
uv run pytest -q tests/test_trace.py tests/test_security.py
```

With Ollama serving Qwen and MLflow listening locally, the following creates a separate
experiment and saves matching HTML and span files in a temporary directory. Use a fresh
directory for each repeat to avoid reusing reports.

```sh
out=$(mktemp -d)
uv run --with opentelemetry-proto python scripts/evidence/tracing.py \
  --base-url http://127.0.0.1:11434/v1 --model qwen3.5:9b \
  --mlflow http://127.0.0.1:5700 --runs 1 --skip-overhead \
  --out "$out/results.json" --reports "$out"
```

## Local verification

On macOS arm64 with Python 3.13.2, `env -u NO_COLOR uv run pytest -q --terminal -rs`
passed 1,609 tests. Four Sandbox Runtime tests were skipped because the runtime was
unavailable. All six terminal tests passed with Python's forkpty deprecation warning.
Ruff lint, formatting, mypy, an offline build and a clean-install CLI and SDK smoke
test passed. Cross-platform CI was not run. The second saved HTML report's own
calculations matched the provider and MLflow for 11 logical calls, 12 attempts,
45,649 input tokens and 1,254 output tokens.
