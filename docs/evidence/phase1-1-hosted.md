# Phase 1.1 · Sonnet and Luna comparison

TinyHarness and Pi passed all six attempts per hosted model on this small
matched suite. TinyHarness used more gross input tokens on both models.

[Raw records](phase1-1-hosted-pilot.json) · [Runner](../../scripts/evidence/phase11_hosted.py)

| Model | Harness | Passed | Input tokens | Input tokens per pass | Provider calls | Reported USD |
|---|---|---:|---:|---:|---:|---:|
| GPT-6 Luna | TinyHarness | 6/6 | 31,120 | 5,187 | 22 | 0.002005 |
| GPT-6 Luna | Pi | 6/6 | 14,857 | 2,476 | 16 | 0.001718 |
| Claude Sonnet 5.6 | TinyHarness | 6/6 | 53,641 | 8,940 | 22 | 0.117912 |
| Claude Sonnet 5.6 | Pi | 6/6 | 30,523 | 5,087 | 16 | 0.068346 |

Cost totals include measured inference attempts. The route preflights are
outside the measured sample. Each TinyHarness attempt started cold and sent
one calibration request. After calibration, both harnesses made the same
number of task calls at each matching position on both models.

| Extra TinyHarness input | Luna | Sonnet |
|---|---:|---:|
| Calibration | 534 | 2,592 |
| First task calls | 5,864 | 7,633 |
| Follow-ups at shared positions | 9,865 | 12,893 |
| Follow-ups beyond shared positions | 0 | 0 |
| Total | 16,263 | 23,118 |

TinyHarness sent about 4.2 kB more system guidance per first task call with
each hosted model. Its tool schemas were about 205 bytes smaller per call.
Those are serialized request sizes. Provider counts establish the token gap
by call position. Cached input changes the economics. Luna reported 18,685
cached TinyHarness input tokens and zero Pi cache reads in this pilot.
That left 12,435 uncached TinyHarness tokens versus 14,857 for Pi. Sonnet
reported zero cache reads for both. These observations apply to the measured
requests and routing.

Test scoping the system instructions to the available tools first. This
targets both initial and follow-up requests while keeping tool schemas and
the agent loop fixed. Retain permission and recovery guidance. Use verified
answers, workspace state and recovery behavior as separate checks. Test
calibration reuse separately. The early local comparison also shows extra
follow-up calls, which makes redundant reads and retries a separate
experiment for Qwen and Gemma. The hosted sample has only three distinct
tasks and cannot estimate the quality difference on the broader workload.

## Reproduce

Run with the pinned Pi version from the [local setup](phase1-compare.md#reproduce).
The pilot used OpenRouter Chat Completions, the OpenAI route for
[GPT-6 Luna](https://openrouter.ai/openai/gpt-6-luna) and the Anthropic route
for [Sonnet 5.6](https://openrouter.ai/anthropic/claude-sonnet-5.6-20261221).
Each trial used one of three synthetic fixtures, six requests maximum, a
768-token output limit per request, temperature zero and provider-default
reasoning. The runner used four concurrent trials. Local inference continued
during the hosted pilot, so these records do not establish a serial latency
comparison.

```sh
uv run python scripts/evidence/phase11_hosted.py --out hosted-pilot.json
uv run python scripts/evidence/phase11_analysis.py hosted-pilot.json
```

## Expanded hosted run

The [120-attempt run](phase1-1-hosted-expanded.json) used all 30 fixtures once
on each harness and model. All 120 attempts had complete provider usage and
cost records. Both providers used the pinned route. One repetition makes
this a check of task breadth, with repeatability still open.

| Model | Harness | Verified | Gross input | Uncached input | Gross input per verified pass | Reported USD |
|---|---|---:|---:|---:|---:|---:|
| GPT-6 Luna | TinyHarness | 30/30 | 144,786 | 62,406 | 4,826 | 0.010076 |
| GPT-6 Luna | Pi | 29/30 | 69,489 | 69,489 | 2,396 | 0.008232 |
| Claude Sonnet 5.6 | TinyHarness | 29/30 | 245,906 | 245,906 | 8,480 | 0.543962 |
| Claude Sonnet 5.6 | Pi | 29/30 | 138,776 | 138,776 | 4,785 | 0.314032 |

| Extra TinyHarness input | Luna | Sonnet |
|---|---:|---:|
| Calibration | 2,670 | 12,960 |
| First task requests | 29,332 | 38,166 |
| Follow-ups at shared positions | 44,303 | 56,004 |
| Follow-ups beyond the shared count | −1,008 | 0 |
| Total | 75,297 | 107,130 |

TinyHarness made 74 Luna task calls to Pi's 75 and tied Pi at 73 on Sonnet.
Measured excess came mainly from larger requests at the same call positions.
On first task requests, TinyHarness sent an average of 4,151 more system
bytes on Luna and 4,170 on Sonnet, with 205 fewer tool-schema bytes on both.
OpenAI's recorded cache reads reduced Luna's billed difference to about
22% in total and about 18% per verified pass. Sonnet showed no cache reads
on this run. Its billed cost per verified pass was about 73% higher.
Provider-reported charges totaled about USD 0.88, excluding preflights.

Use a capability-scoped prompt as the first experiment on both hosted
models. Compare input on shared call positions and measured cost per verified
pass, including cache reads. Then test persistent calibration separately.
Use local surplus calls to investigate loop behavior once the local matrix
finishes. Avoid a lower step budget as a shortcut because it can truncate
the work the benchmark intends to verify. Pair candidate and baseline on
each task, add repetitions and inspect any new answer, workspace or recovery
failure before changing a default.

```sh
uv run python scripts/evidence/phase11_hosted.py --expanded --out hosted-expanded.json
uv run python scripts/evidence/phase11_analysis.py hosted-expanded.json
```

## Controlled system prompt and tool-schema comparison

Captured the first task request for TinyHarness and Pi with the pinned
Read/Edit configuration and a scripted provider. Then sent four payloads per
model to the pinned hosted route. The user message stayed fixed. The system
message and native schema bundle were swapped independently. Tool execution
was disabled for these accounting probes. Actual task outcomes are in the
expanded run above.

| System message | Tool schemas | Luna provider input | Sonnet provider input |
|---|---|---:|---:|
| Pi | Pi | 868 | 1,809 |
| Pi | TinyHarness | 869 | 1,787 |
| TinyHarness | Pi | 1,842 | 3,104 |
| TinyHarness | TinyHarness | 1,843 | 3,082 |

The TinyHarness system message adds **974 Luna tokens** and **1,295 Sonnet
tokens** with either schema bundle. TinyHarness's native schemas add **1 Luna
token** and save **22 Sonnet tokens** with either system message. The combined
first-request deltas are 975 and 1,273 tokens respectively.

| Largest TinyHarness system sections | Bytes |
|---|---:|
| How to work | 2,074 |
| Artifacts and external capabilities | 1,336 |
| This session | 743 |
| Harness notes | 630 |
| Safety | 527 |

How to work and Artifacts account for 3,410 bytes, about 53% of the
TinyHarness system text. They include shell, network, external artifact and
progress guidance that can be scoped based on the available tools and
caller. The first candidate should keep permissions, verification and recovery
instructions and leave native schemas fixed. Session-path guidance and
resume notes are separate candidates for measurement. Pi's biggest section is
its documentation guide at 1,275 bytes. Its rules section is 403 bytes.
Section bytes rank the text contributors. The provider probe measures the
whole system-message effect and does not assign exact tokens to each section.

[Sanitized measurements](phase1-1-prompt-audit.json) ·
[Reproduction script](../../scripts/evidence/phase11_prompt_audit.py)

```sh
uv run python scripts/evidence/phase11_prompt_audit.py --measure
```

Omit `--measure` for the local byte audit without billed provider calls.
