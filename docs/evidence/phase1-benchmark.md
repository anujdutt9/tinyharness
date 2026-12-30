# Phase 1 paired runtime benchmark

Historical results from the telemetry branch. See the [current rerun and four-harness comparison](phase1-compare.md) for follow-up work.

The Phase 1 tracing work has evidence for command outcomes, provider accounting, correlated
sessions, and backend delivery. Those checks include real models, but mostly use one scenario
per script. This benchmark gives the pre-tracing and current runtimes the same fixed suite,
repeats each case on two local models, and grades the work separately from the instrumentation.
See the [tracing](tracing.md), [accounting](accounting.md), [execution correctness](execution-correctness.md),
[Langfuse](langfuse.md), and [session and recovery](telemetry-sessions.md) evidence for those other scenarios.

[Runner](../../scripts/evidence/phase1_benchmark.py) · [Raw paired results](phase1-benchmark.json)

## Protocol

- Before is `b944c71` (the parent of the tracing change). After is `5218c0b`.
  The runner fingerprints the runtime source and obtains the model digests from Ollama.
- The suite is `phase1-v1`. Each model runs two attempts of each task per revision.
  Revisions alternate first position across tasks and repeats. Ollama gets one warm-up
  request per model outside the timed sample. Each attempt starts a new SDK session in a
  fresh workspace with an isolated config, the same native Read/Edit tools, thinking
  disabled at the Ollama request, an eight-step limit and a 180-second process limit.
- The three fixtures are a source lookup, recovery after reading a missing file, and a
  narrow edit that must preserve unrelated configuration. The verifier checks the answer,
  final workspace, normal stop reason and, for the recovery case, a failed read followed by
  a successful read. Its expected answer and expected end state live outside the agent's
  workspace. No existing project prompts, external inputs or user data are sent.
- The loopback recorder independently counts provider attempts and reported prompt and
  completion tokens. An accounting match requires agreement on all three. Trace coverage
  compares the recorded attempt count to the provider attempt count. The run also checks
  whether the SDK exposes a turn ID. The recorder stores scalar measurements and response
  metadata for verification. The saved results contain no provider reply IDs or conversation
  content. The case runs on local inference with no API charges or estimate of machine cost.

## Results

| Model | Revision | Tasks passed | Provider/meter matched | Provider attempts in trace | Turn ID | Median wall time |
|---|---|---:|---:|---:|---:|---:|
| qwen3.5:9b | before | 5/6 | 0/6 | 0/6 | 0/6 | 21.51 s |
| qwen3.5:9b | after | 3/6 | 6/6 | 6/6 | 6/6 | 21.95 s |
| gemma4:12b-it-qat | before | 6/6 | 0/6 | 0/6 | 0/6 | 31.60 s |
| gemma4:12b-it-qat | after | 6/6 | 6/6 | 6/6 | 6/6 | 27.64 s |

The baseline meter omitted one provider request in each of the 12 runs. Five baseline
runs had at least one reply without complete usage at the wire witness, so their full
provider token totals are unknown. In the seven baseline runs with complete totals, the
meter still disagreed with the provider. All 12 current runs matched request count and
token totals. The baseline measurement independently detects the difference. The
[calibration change](https://github.com/anujdutt9/tinyharness/commit/5218c0b) includes
reading the final usage chunk after the tool calibration result.

Every workspace had the expected contents at the end, and every turn stopped normally.
Gemma passed all tasks on both versions. On Qwen, the baseline missed one required recovery
sequence. The current version missed both recovery sequences and produced visible text
that failed exact matching on two runs, with one run failing both checks. The suite grades
the full streamed visible answer after trimming surrounding whitespace. These three
synthetic tasks and two attempts per case do not establish a quality regression or a
latency change. The clear improvement in this suite is complete instrumentation. This run
does not exercise OS sandboxing, long context, general coding, or hosted provider costs.


## GPT-6 Luna repeat

The same tasks, runner, source fingerprints, tools and grader were used for 12 trials
with `openai/gpt-6-luna` through OpenRouter. The route used provider-default reasoning
and a 1,024-token output cap per request. The local runs used Ollama with thinking
disabled, so latency and inference metrics are specific to each environment.
[Raw Luna results](phase1-benchmark-luna.json)

| Revision | Tasks passed | Provider/meter matched | Provider attempts in trace | Turn ID | Median wall time |
|---|---:|---:|---:|---:|---:|
| before | 6/6 | 0/6 | 0/6 | 0/6 | 3.05 s |
| after | 6/6 | 6/6 | 6/6 | 6/6 | 2.86 s |

Luna passed both attempts of all three tasks on both revisions. Before, one request per
trial lacked a complete usage record at the witness. After, all requests had usage and
the session totals matched it in all six trials. The hosted model did not reproduce the
Qwen task-pass difference in this small suite.

## Direct telemetry check with retries

The earlier paired runs checked the SDK meter, the number of local provider-attempt records
and whether the SDK returned a turn ID. The `--verify-telemetry` run also collects and
grades the actual OTLP payload. It injects one synthetic HTTP 503 before each task reaches
the provider, checks the successful retry, and adds an evaluator that verifies the fixture
files exist on disk. The agent's original task and grader are unchanged.
[Raw telemetry results](phase1-telemetry-luna.json) · [Trace assertions](../../scripts/evidence/phase1_telemetry.py)

| Check across the three GPT-6 Luna trials per revision | Before | After |
|---|---:|---:|
| Task passed | 3/3 | 3/3 |
| SDK meter and provider usage agree | 0/3 | 3/3 |
| Exported spans received | 0 | 41 |
| All 11 telemetry assertions passed | 0/3 | 3/3 |

The independent relay observed **11 successful replies**, 15,374 input
tokens, 205 output tokens and $0.00095357 in provider-reported usage charges
on the current revision. The trace matched response IDs and per-call token counts, and
the sum of exported charges agreed. The injected 503s are included in attempt coverage
and have no provider usage. The checks require the 503 and its retry to share a logical
parent, forbid usage fields on attempt spans, and verify local call and attempt lifecycles.
They match tool result IDs and error flags against the SDK (including the failed Read),
check permission records and the evaluation result, and verify that the SDK IDs resolve
to the collected trace with unique spans and no missing parents. OpenTelemetry's protobuf
schema validates the payload and the metadata export omits the fixture prompts and answers.

This run uses a loopback collector. The existing [trace export evidence](tracing.md) covers
MLflow storage and billing endpoint readback, nested agents, secret redaction and a kill
during a tool. [Langfuse evidence](langfuse.md), [session and cancellation checks](telemetry-sessions.md)
and [command lifecycle evidence](execution-correctness.md) cover those cases separately.
The telemetry-only regression suite passed 149 tests across tracing, trace connection,
redaction and calibration.

The same fixtures and retry were subsequently verified through stored observations and spans in both backends.
[Langfuse and MLflow readback](phase1-backends.md)

## Published comparisons worth running

| Benchmark | Reference | How to compare |
|---|---|---|
| SWE-rebench June 2026 (42 tasks) | AutoSE's paper publishes results for the same model families used here. On Qwen3.5 9B, AutoSE resolved 3/42, mini-swe-agent 5/42, and OpenHands 2/42. Each resolved 1/42 on Gemma 4 12B. The authors used 4-bit weights, llama.cpp with 128K context, a 48 GB GPU, Harbor and a three-hour limit. | Closest published small-model reference. Reproduce the serving configuration and task set, or pilot a fixed subset with mini-swe-agent rerun on the same machine. The low resolution rate means a handful of tasks could easily yield no useful separation. [AutoSE study and Table I](https://arxiv.org/html/2612.41927v1) |
| Six-task Terminal-Bench sample | Production Notes published three attempts per task with GLM-5.3-Flash via Ollama Cloud. Pi and Goose each got 15/18, and Genie got 18/18 after having studied failures on that sample. The authors report overlapping intervals and different machine contention across runs. | Run TinyHarness and a pinned Pi or Goose baseline via Harbor on the same version, tasks, provider and limits. Inspect the task scope before selecting cases. If we use a different model or task subset, rerun the baseline on that selection. [Sample comparison and invocation](https://productionnotes.dev/blog/fair-agent-harness-benchmark-terminal-bench/) · [Harbor custom agents](https://docs.harborframework.com/agents/custom-agents) |
| Seven deterministic engineering tasks | The same team reports a same-endpoint comparison with GLM-5.3-Flash, including OpenCode, Goose and mini-swe-agent. Several harnesses solved all seven. | Useful for a short smoke comparison of input tokens, model calls and wall time if the exact fixtures are available. Equal task completion makes it a weak quality ranking. [Seven-task comparison](https://productionnotes.dev/blog/benchmarking-ai-agent-harnesses-zero-config-lessons-go/) |
| Terminal-Bench 2.1 | Official, versioned leaderboards with named model and agent pairs. The maintainers revised 28 of the 89 tasks from 2.0, with substantial score changes. HarnessTax separately publishes same-model Pi, Codex and Claude Code comparisons on 2.0 and later benchmarks. | Use a pinned public release and official verifier. A predetermined subset makes a good local pilot with concurrent controls. Compare with the full leaderboard only after running the same full release and settings. [2.1 release and leaderboard](https://www.tbench.ai/news/terminal-bench-2-1) · [HarnessTax](https://arxiv.org/abs/2612.05657) |
| SkillsBench | The paper reports 87 tasks in eight domains, with curated skills and deterministic verifiers in matched skill-on and skill-off conditions. | Use it when the change under test concerns skill loading or autoresearch-produced skills. Match the skill treatment as well as the model. [SkillsBench](https://arxiv.org/abs/2602.12670) |

The current local runs use different tasks and serving settings from the published results,
including the studies using the same model families. A same-model head-to-head with locally hosted Pi or OpenCode can establish
a new comparable baseline. Pin model artifacts, reasoning and context settings, harness
versions, container and task revisions, budgets, and verifiers. Report infrastructure errors
and per-task paired outcomes separately from the aggregate result. No public benchmark was
executed in this Phase 1 run.

## Reproduce

With both models already installed in a running local Ollama server, run from the TinyHarness
checkout with its development environment. A baseline source archive avoids changing branches.

```sh
baseline=$(mktemp -d)
git archive b944c71 tinyharness | tar -xf - -C "$baseline"
uv run python scripts/evidence/phase1_benchmark.py \
  --before "$baseline" --after . \
  --model qwen3.5:9b --model gemma4:12b-it-qat --repeats 2 \
  --out docs/evidence/phase1-benchmark.json
```

Use `--task` to select a case. The runner updates the result file atomically after each trial.
An interrupted sequence retains its results so far and the expected run count. Model failures
are counted as failed tasks. Worker errors and wall-clock timeouts are also recorded explicitly.

For the Luna repeat, export the project's `OPENROUTER_API_KEY` and reuse the same baseline
archive. This mode makes billed API calls and sends only the synthetic benchmark fixtures.

```sh
uv run python scripts/evidence/phase1_benchmark.py \
  --before "$baseline" --after . --openrouter --model openai/gpt-6-luna --repeats 2 \
  --out docs/evidence/phase1-benchmark-luna.json
```

To reproduce the telemetry assertions, use the same baseline archive and OpenRouter key.
The optional OpenTelemetry schema package is the same one used by the trace evidence runner.

```sh
uv run --with opentelemetry-proto python scripts/evidence/phase1_benchmark.py \
  --before "$baseline" --after . --openrouter --model openai/gpt-6-luna \
  --repeats 1 --verify-telemetry --out docs/evidence/phase1-telemetry-luna.json
```
