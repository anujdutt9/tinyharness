# Phase 1 · Matched local harness comparison

[Runner](../../scripts/evidence/phase1_compare.py) · [CLI adapters](../../scripts/evidence/phase1_cli.py) ·
[Report validator](../../scripts/evidence/phase1_report.py) · [Tests](../../tests/test_phase1_compare.py)

## Two experiments with different questions

**Did the historical signal reproduce?** The [paired benchmark](phase1-benchmark.md)
and its telemetry and backend checks were recovered from the telemetry branch at
`29bf993`. That runner compares TinyHarness checkouts. Its historical hosted and
local result files are preserved. We did not rerun the hosted or backend studies.
The [new Qwen repeat](phase1-qwen-repeat.json) used `b944c71` and the runtime on
`b3ee0bd`, the same three fixtures and two attempts per task.

| TinyHarness revision | Task passes | Meter matched provider | Attempt coverage | Median seconds |
|---|---:|---:|---:|---:|
| Before tracing | 5/6 | 0/6 | 0/6 | 22.684 |
| Current checkout | 3/6 | 6/6 | 6/6 | 22.279 |

The earlier totals repeated. All 12 turns stopped normally with the expected
files. The current runtime missed one recovery sequence and failed exact
visible-answer matching twice. The older runtime missed one answer. The failure
mix changed from the original sample. Do not attribute the difference to tracing
without a larger paired experiment. The old meter excluded a provider call and
some old streams lacked complete usage. A missing match does not measure the
size of a billing error.

**Can we grade different harnesses the same way?** The comparison runner uses
the same fixtures and a fresh process, workspace and home for each attempt.
The model name must match at the relay. Model digests come from local Ollama.
Every adapter receives the same task text through its native entry point and
retains its own system prompt, message formatting and tool schemas. The runner
uses TinyHarness's SDK and the other three products' headless CLIs. This measures
the configured systems, including startup and helper calls.

## Reproduce

Use a development checkout and an already running local Ollama with the exact
tags below. The optional CLIs must be on PATH. The tested versions were
[Pi](https://pi.dev/) 1.12.0, [OpenCode](https://opencode.ai/docs/server/) 1.19.6
and [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness/tree/v0.4.0-rc.2)
0.4.0-rc.2, with Node 24.24.0 on Apple Silicon and Ollama 0.40.26. To install
the benchmark CLIs in a disposable directory with a compatible Node runtime, use the following commands. The measured run used separate temporary prefixes, disabled npm lifecycle scripts and selected the OpenCode native package binary directly.

```sh
tools=$(mktemp -d)
npm install --prefix "$tools" @earendil-works/pi-coding-agent@1.12.0 \
  opencode-ai@1.19.6 @deepseek-ai/dsh@0.4.0-rc.2
export PATH="$tools/node_modules/.bin:$PATH"
TH_COMPARE_CLIS=1 uv run python -m pytest tests/test_phase1_compare.py -q
uv run python scripts/evidence/phase1_compare.py \
  --model qwen3.5:9b --model gemma4:12b-it-qat --repeats 1 --out comparison.json
uv run python scripts/evidence/phase1_report.py comparison.json
```

The smoke tests emulate provider responses and require the workers to actually
read a missing file and its backup, then verify an edit in a separate trial.
They need no model weights or API keys.
The live comparison uses local inference. Omit the optional installs for a
TinyHarness-only run with `--harness tinyharness`. Repeat `--harness`, `--task`
or `--model` to select a subset. Defaults are all four harnesses, all three
tasks and two repeats. Increase repeats before investigating consistency.
The warm-up request per model is outside the measured sample.

To repeat the historical comparison independently:

```sh
baseline=$(mktemp -d)
git archive b944c71 tinyharness | tar -xf - -C "$baseline"
uv run python scripts/evidence/phase1_benchmark.py --before "$baseline" \
  --model qwen3.5:9b --repeats 2 --out repeat.json
```

## How a result earns a pass

- The worker must exit successfully and return a normal stop. Compare all visible assistant text, trimming surrounding whitespace only. Extra commentary fails exact match.
- Compare every expected file byte for byte and reject extra files, symlinks and corrupted data. The edit must preserve the unrelated region. The historical grader now also checks bytes and rejects symlinks.
- For recovery the paired runner uses TinyHarness read outcomes. The cross-harness runner looks for a request history with two matching read calls and tool results in order, a missing primary file and the expected backup content. This guards against guessing the answer. It depends on the CLI's representation of tool results and recognizable missing-file wording. It cannot prove the absence of later redundant reads.
- Report task failures separately from timeouts, model mismatches, malformed event streams and other execution errors. All attempts stay in the denominator. The runner returns nonzero for execution errors and exhausted call budgets. Ordinary wrong answers remain valid observations. The report command rejects incomplete matrices, unpaired attempts, missing checks, inconsistent totals and invalid summaries.

## Controls and boundaries

The relay forwards only local Chat Completions requests. It requests thinking off,
temperature zero and a uniform 1,024 output tokens per request, including auxiliary
requests. The model server ultimately controls how these settings are honored.
A ten-call limit and 180-second deadline apply to each attempt. TinyHarness's
worker also has an eight-step limit. The recovered configuration put
`tool_calls = "native"` under the provider instead of at the top level. Loading
the old file and a file without that entry both yielded `auto`. The cleaned-up
worker preserves that default. The cold-start probe is counted, and the
scripted test verifies it. Seed 42 shuffles task blocks and rotates
harness order. A single three-task pass cannot fully balance four positions.

The model sees native read and edit definitions plus TinyHarness's isolated
`get_time` calibration probe where applicable. Pi uses its tool allowlist.
OpenCode uses a pure run with read/edit permissions and a fixed title. DeepSeek
uses [headless mode](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/bundle/headless/README.md)
with native tool dispatch, workspace-write permissions and no interactive approvals.
The relay filters advertised schemas. This does **not** sandbox the host or make
permission policies equivalent. Use trusted CLIs and synthetic fixtures on an
isolated machine. This experiment does not evaluate containment.

Provider token counts include auxiliary calls, errors and retries when usage is
available. A missing usage record makes the aggregate unknown. No billing estimate
is assigned to local inference. Output contains scalar measurements, tool names,
model tags, hashes and versions. Raw prompts, tool output, home paths, answers and
credentials are excluded. Each trial updates the output atomically. Start a new
file for a second experiment. To recover progress after interruption, repeat
the original command with `--resume`. Completed attempts, including failures,
are retained. The worker restarts the unfinished fixture in a fresh directory.
This is safe for these disposable tasks only. The runner checks the saved
schedule, hashes, settings and summaries before continuing. Changing the
order of harnesses or models requires a new result file.

## Results

One attempt per task, three tasks per model and harness. Calls and tokens are
totals across all attempts. Wall time is the median of the three subprocesses.
Do not use this small sample to rank products or infer long-run reliability.

### Qwen 3.5 9B

[Raw Qwen attempts](phase1-compare-qwen.json)

| Harness | Passed | Calls | Input tokens | Output tokens | Median seconds |
|---|---:|---:|---:|---:|---:|
| TinyHarness | 2/3 | 12 | 22,746 | 742 | 19.234 |
| Pi | 3/3 | 8 | 10,751 | 462 | 10.729 |
| OpenCode | 3/3 | 8 | 26,358 | 558 | 81.202 |
| DeepSeek Harness | 3/3 | 11 | 13,576 | 3,376 | 46.359 |

All 12 answers and workspaces matched. TinyHarness missed the recovery check.
A scripted provider issued the required calls to all four adapters and all
four passed. That rules out a blanket inability to recognize those reads.
The retained Qwen records cannot distinguish an extra read from a different
failure sequence. The paired rerun uses the SDK's own outcome list, so its
recovery results are a separate signal.

**Where the input tokens went.** Each fresh TinyHarness session sent a 313-token
calibration request before its first task request. These three probes explain
939 of the 11,995 extra input tokens relative to Pi. The first task request
was consistently around 2,240 tokens versus 1,250 for Pi. Recovery also needed
one additional task request. Profile prompt sections and tool definitions
before tuning the loop, and compare cold and reused sessions separately.

DeepSeek's three tool-free calls consumed 2,928 of its 3,376 output tokens.
Two reached the imposed ceiling. OpenCode had long waits between the first
provider response and the next call. The cause was not isolated. Wall time
includes these waits and local machine variability. Never treat the recorded
times as pure model throughput.

The Qwen sample predates the addition of the runner hash and resume support.
It can be validated by the report command but cannot be resumed by the newer
runner. The shared task, model, sampling and tool settings remained unchanged.

### Gemma 4 12B IT QAT

[Raw Gemma attempts](phase1-compare-gemma.json)

| Harness | Passed | Calls | Input tokens | Output tokens | Median seconds |
|---|---:|---:|---:|---:|---:|
| TinyHarness | 3/3 | 12 | 20,674 | 1,034 | 28.850 |
| Pi | 3/3 | 9 | 11,334 | 1,053 | 21.021 |
| OpenCode | 3/3 | 9 | 26,567 | 376 | 72.318 |
| DeepSeek Harness | 2/3 | 19 | 25,641 | 2,067 | 45.563 |

DeepSeek Harness exhausted the ten-call allowance during the edit. The workspace
failed the check. All ten responses had usage, including the tool-free call.
The process returned a nonzero comparison status as intended. The next six
attempts still ran. A separate scripted control successfully edited the file
through each real CLI, including DeepSeek. The available records cannot isolate
why the live edit failed. TinyHarness passed the recovery check here.

### Interpretation and next experiment

All 24 attempts had complete provider token totals. Validate and print the
two matrices without running any models:

```sh
uv run python scripts/evidence/phase1_report.py \
  docs/evidence/phase1-compare-qwen.json docs/evidence/phase1-compare-gemma.json
```

These files came from separate one-model invocations. The Gemma runner hash
captures the code before removing the ignored provider setting. Both matrices
are complete. Reproduce with a new output file. The test suite also exercises
wrong files, malformed output, mismatched models, missing provider usage,
timeouts and invalid or interrupted reports. Some lightweight adapter checks
ran while live tests were in progress. The host was not reserved for timing.

**Next experiment.** Compare TinyHarness with Pi on a larger held-out task set
using the same models. Vary only one factor at a time within TinyHarness.
Start with a warmed calibration cache, then measure a shorter tool prefix and
the number of redundant reads. Record sanitized read classifications so
recovery failures can be diagnosed without storing file contents. Keep rejected
edits, helper calls and exact-answer misses in the denominator. Include a
frontier control before making recommendations about model size or routing.
