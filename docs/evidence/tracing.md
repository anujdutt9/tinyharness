# Evidence: trace export

What the feature does is in [configuration](../configuration.md#inspecting-runs-and-exporting-traces).
This page is how we know it is correct. Raw results: [Sonnet 5.6](tracing-sonnet-5.6.json),
[GPT-6 Luna](tracing-gpt-6-luna.json), [Qwen 3.5 9B](tracing.json).
Script: [`scripts/evidence/tracing.py`](../../scripts/evidence/tracing.py).

## Result

In 9 runs on three real models, the exported trace matched the provider's own token counts on every
call: 410,655 input and 7,454 output tokens in total. In the 6 hosted runs the cost in the trace also
equals what OpenRouter's billing records say it charged ($0.135733). Every check passed in every run.
Export added about 17 ms to a turn.

## How it works

The session log is the only source. Each record written to it is also offered to the
exporter ([`agent/telemetry.py`](../../tinyharness/agent/telemetry.py)), which reads a fixed
list of metadata fields and builds spans named by the OpenTelemetry GenAI conventions, v0.1.0.
Finished spans are sent every 3 seconds, and the rest when the turn ends.

Two choices matter most for correct numbers:

- **Tokens and cost are only on `chat` spans.** A retried call has several HTTP requests, each
  its own `tinyharness.attempt` span. Backends add up every span that carries usage, so putting
  it on both would double the bill.
- **A span is never sent twice.** If a collector takes the data but is slow to reply, the
  exporter warns and moves on.

## How it was tested

- **Models:** `anthropic/claude-sonnet-5.6` and `openai/gpt-6-luna` through OpenRouter, and
  `qwen3.5:9b` run locally by Ollama. 3 runs each.
- **Data:** no public dataset. A small throwaway project: a file that doesn't exist, a one-line
  bug with a test, and a codename in a notes folder.
- **Task:** read the missing file, fix the bug, run the test, and have a subagent find the
  codename. One 503 error is injected in each run to force a retry.
- **Checked against:** a recorder between tinyharness and the provider keeps the token usage in each
  raw reply. For hosted models, the charge for each reply is then looked up in OpenRouter's
  records. Spans are matched to replies by response ID. MLflow 3.19 then reports what it stored,
  and OpenTelemetry's own schema validates each batch.

| Model | Run | Time | Model calls | Spans | Input tokens, provider / trace | Output tokens, provider / trace | Cost, billed / trace |
|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.6 | 1 | 16 s | 8 | 34 | 47,870 / 47,870 | 1,120 / 1,120 | $0.044264 / $0.044264 |
| Claude Sonnet 5.6 | 2 | 14 s | 8 | 36 | 56,271 / 56,271 | 1,124 / 1,124 | $0.044613 / $0.044613 |
| Claude Sonnet 5.6 | 3 | 12 s | 9 | 38 | 57,907 / 57,907 | 932 / 932 | $0.042196 / $0.042196 |
| GPT-6 Luna | 1 | 16 s | 11 | 42 | 39,358 / 39,358 | 650 / 650 | $0.001567 / $0.001567 |
| GPT-6 Luna | 2 | 14 s | 9 | 36 | 33,282 / 33,282 | 550 / 550 | $0.001458 / $0.001458 |
| GPT-6 Luna | 3 | 16 s | 10 | 40 | 39,181 / 39,181 | 648 / 648 | $0.001635 / $0.001635 |
| Qwen 3.5 9B, local | 1 | 131 s | 9 | 38 | 48,332 / 48,332 | 903 / 903 | $0.057522 / $0.057522 (test prices) |
| Qwen 3.5 9B, local | 2 | 133 s | 9 | 36 | 47,293 / 47,293 | 725 / 725 | $0.054775 / $0.054775 (test prices) |
| Qwen 3.5 9B, local | 3 | 98 s | 8 | 34 | 41,161 / 41,161 | 802 / 802 | $0.052444 / $0.052444 (test prices) |

"Trace" is the sum over every exported span. The local model is free, so its cost uses made-up
prices: that tests the arithmetic, not a bill. Its runs were made before the fix below.

### A bug these runs found

The first time a model is used, tinyharness sends one small request to learn how the model calls
tools. It hung up as soon as it saw the tool's name, before the provider had sent the token count.
The request can still be billed, but it had no tokens or cost in the trace. The local runs
missed this because the script's timing step had already made that request and cached the answer;
the hosted runs skip that step. Now the reply is read to the end, with a regression test in [`tests/test_calibration.py`](../../tests/test_calibration.py).

### Checks, each run

- every batch is valid OTLP
- every span sent once
- no span is missing its parent
- every model reply has its span
- token counts match on every call
- adding up the whole trace gives the real totals
- cost matches the provider's reply, or the real tokens at the set prices
- every HTTP request has its span
- the refused request is marked 503
- every tool that ran has its span
- the failed read is marked as an error
- the subagent sits under its Agent call
- the evaluator's result is there
- no file text, codename or task text was exported
- MLflow accepted every batch
- MLflow stored every span
- MLflow's own totals match
- hosted models only: cost matches the provider's billing record
- hosted models only: the API key was not exported or logged

### Does the test catch a broken exporter?

Yes. We put token usage back on the attempt spans in a scratch copy, the mistake described above, and ran the script once on the local model. It failed on: adding up the whole trace gives the real totals. The trace claimed 82,320 input tokens; the server had reported 41,160.

### Killed mid-run

One run per model was stopped with `SIGKILL` while a `sleep` was running. Each time 3 spans had already
arrived: `chat {model}`, `tinyharness.attempt`, `tinyharness.permission`. The running tool and the turn itself are lost, because a span is sent only once it has finished. The session log on disk still records that both started.

### Time added

With an instant canned model and a local collector, a turn with two model calls and one Read took a median of 84 ms with export off and 101 ms with it on (40 turns each, off first, one machine).

## In a backend

![A tinyharness turn in MLflow: a chat call with two attempts, then an Agent tool call with the explore subagent nested under it](tracing-mlflow.jpg)

A turn in MLflow, from an earlier run of a similar task: the first call has two attempts because
the first was refused, and the `explore` subagent sits under its `Agent` call.

## From an answer to its trace

A small chat app sent three messages to GPT-6 Luna, cancelled the last, and kept only the
conversation and turn IDs. Each turn ID found exactly one trace in MLflow, in the right
conversation, and only the cancelled one was marked as failed. OpenRouter had a record of both
answered messages under the provider reply ID. One run; it checks the link, not the answers.
Results: [trace-ids.json](trace-ids.json), script:
[`trace_ids.py`](../../scripts/evidence/trace_ids.py).

## In Langfuse

One run on Langfuse Cloud (US), connected with `tinyharness trace connect langfuse`: a question
answered by GPT-6 Luna with two model calls and one Glob, read off Langfuse's own page.

| | Langfuse | Session log | OpenRouter's bill |
|---|---|---|---|
| Cost, first call | $0.000716 | $0.000716425 | $0.000716425 |
| Cost, second call | $0.00021 | $0.00020996 | $0.00020996 |
| Tokens in all | 12k | 12,473 | 12,473 |

The second call read 5,641 tokens from the cache; counting those twice would have shown 18k.
Langfuse also showed two Glob calls where there was one: the permission check carried the standard
tool attributes, and Langfuse takes any span that has them for a tool call. The check now uses
tinyharness's own names. [Live Langfuse checks](langfuse.md) confirmed one tool per execution.

Every input and output read "undefined", because traces carried no text. They now can.

## The text of a run

One GPT-6 Luna run in a folder with a made-up `basket.txt`: read it, run a command that fails, and
answer. [`trace_text.py`](../../scripts/evidence/trace_text.py) sends it to MLflow twice, with text
and without, and compares what MLflow filled in with the file on disk and the session log
([results](trace-text.json)). tinyharness has no MLflow-specific code for this: both tools read the
same standard fields. Masking is covered by a scripted test (a key in the prompt, a `.env` file the
model read, the configured API key), which fails if the masking is taken out.

## Compared with v0.1.4

v0.1.4 had session logs but no trace export and no `tinyharness trace` command, so there are no
earlier numbers to compare with.

[Follow-up checks](telemetry-sessions.md) cover failed commands, cancellation, nested
agents, retries, session continuity and longer chats in Langfuse.

[Jaeger interoperability](jaeger.md) checks a local 14-turn session, including resume and the
prompt suggestion filter, through the standard OTLP/HTTP JSON endpoint.

## Not tested

- In Langfuse: background jobs and models
  that report reasoning tokens. Phoenix or any other hosted backend. Phoenix accepts only
  protobuf and needs an OpenTelemetry Collector in between.
- Anthropic's, OpenAI's and Gemini's own APIs. All three models here used the Chat Completions
  format; the other wire formats are covered by scripted tests only.
- The same task traced by another harness.
- A killed run never sends its top-level `invoke_agent` span, since that is sent when the turn
  ends. Some backends may show such a run oddly.
- How well the agent does the task. These runs measure whether the trace is right.

## Run it again

Hosted, with your own OpenRouter key (about $0.05 a run on Sonnet 5.6, under $0.01 on GPT-6 Luna).
Give `--out` a path to keep the committed results:

```bash
uv run --with opentelemetry-proto python scripts/evidence/tracing.py --provider openrouter --model openai/gpt-6-luna --runs 3 --out /tmp/tracing.json
```

Local, free:

```bash
uv run --with opentelemetry-proto python scripts/evidence/tracing.py --base-url http://127.0.0.1:11434/v1 --model qwen3.5:9b --runs 3
```

Add `--mlflow http://127.0.0.1:5600` to include a running MLflow server. The regression tests are
in [`tests/test_trace.py`](../../tests/test_trace.py).
