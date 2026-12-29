# PR1 Jaeger interoperability · 2026-12-29

TinyHarness sent standard OTLP/HTTP JSON directly to Jaeger 2.23.0 on Apple Silicon.
The test used the existing TinyHarness SDK and Ollama's local `qwen3.5:9b` model.
The runner configured the collector and capture level through the environment. No
TinyHarness implementation edits, collector adapter, or hosted model calls were
needed. The fixture contained two test files, a one-line note and a Python script
that exits with code 17.

## What Jaeger stored

| Check | Result |
|---|---|
| Scripted user turns | 14 distinct `invoke_agent jaeger-long` traces |
| Background work | 14 distinct `tinyharness.prompt_suggestion` traces |
| Suggestion accounting | All 14 had generation input token counts |
| Session continuity | All 28 traces used the same conversation ID across SDK close and resume after turn 8 |
| Final recall | `violet-fern / 731`, matching the first turn |
| Jaeger UI | The Span Name filter selected the 14 suggestion traces without matching user turns |

The checker reads each recorded trace ID through [Jaeger's v3 query API](https://www.jaegertracing.io/docs/2.23/architecture/apis/).
It checks the root name, shared conversation ID, `tinyharness.background=true` on
suggestion spans and the presence of generation usage. The same check would fail
if suggestion roots still used the user-turn name or lacked the background tag.
The browser check confirmed the filter returned 14 visible results.
[Recorded results](jaeger.json)

## Model differences and tool follow-ups

The original script was the same one used for the interactive Langfuse exercise.
This run used a different model and capture level, so it verifies collector
interoperability and grouping without using latency or answer quality to compare
the collectors.

- Qwen skipped the first read of `notes.txt` on turn 6, so its handoff and first
  resumed reply did not give the launch color. In a separate two-turn follow-up,
  a more explicit request produced a Read span and returned `amber`.
- On turn 7, Qwen ran `python3 fail.py; echo $?`. The model reported the script's
  exit code 17 and Jaeger recorded the enclosing shell's exit code 0. The follow-up
  ran the exact command `python3 fail.py` and recorded exit code 17.
- The test covers one local Jaeger instance and an in-memory store. It does not
  establish production retention or long-running collector availability.

## Trace links

These links point to the original workstation's local Jaeger instance. They work
while that instance is running with its traces in memory. The JSON result remains
available to reviewers after shutdown.

| What to inspect | Local Jaeger |
|---|---|
| Suggestion-only results | [14 matching traces](http://127.0.0.1:16686/search?end=1798577348899000&limit=20&lookback=1h&operation=tinyharness.prompt_suggestion&service=tinyharness&start=1798573748899000) |
| A background suggestion | [Last suggestion](http://127.0.0.1:16686/trace/127412578b0a3f8df9bef1afffcd74e7) |
| A user turn | [Final recall](http://127.0.0.1:16686/trace/0dd5aa47a9659fc1a72c8699bd7e877a) |
| Script exit 17 and enclosing shell exit 0 | [Original Bash call](http://127.0.0.1:16686/trace/73d39490c221e35d98b9f68c2848b273) |
| Direct Read | [Follow-up returning amber](http://127.0.0.1:16686/trace/8bd72f4cd7d5915f1579134c49c310e6) |
| Direct Bash command | [Follow-up exiting 17](http://127.0.0.1:16686/trace/4db047d402d2669e4cddbd64af761f6b) |

## Reproduce

Start [Jaeger 2.23.0](https://www.jaegertracing.io/docs/2.23/getting-started/)
with its OTLP/HTTP listener on localhost port 4318 and query UI on port 16686.
Start Ollama locally and make sure `ollama list` shows `qwen3.5:9b`.
The [runner](../../scripts/evidence/jaeger.py) creates a fresh fixture and settings
directory and requires an active command sandbox.

```sh
jaeger_result=$(mktemp -d)/jaeger.json
uv run python scripts/evidence/jaeger.py --out "$jaeger_result"
uv run python scripts/evidence/jaeger.py --verify --out "$jaeger_result"
```

The first command runs the model. The second reads stored traces without model
calls. In Jaeger, select **Service → tinyharness**, then **Span Name →
tinyharness.prompt_suggestion**, and click **Find Traces**.
