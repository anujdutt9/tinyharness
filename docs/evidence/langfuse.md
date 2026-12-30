# What appeared in Langfuse

On 2026-12-29 we compared eight synthetic runs on OpenRouter against the observations
stored by Langfuse Cloud v4. Each ran in a new home and working directory containing two
matching test files and one unrelated file. Each model answered 2 and executed Glob once.
The first generation checks native tool support on a cold start. Two more do the task.

| Model | Setting | Agent I/O | Generation I/O | Tool I/O | Tokens | USD | Agent ms |
|---|---|---:|---:|---:|---:|---:|---:|
| GPT-6 Luna | Before, default | 0 | 0/3 | 0/1 | 7,524 | 0.00053741 | 2,599 |
| GPT-6 Luna | Metadata | 0 | 0/3 | 0/1 | 7,540 | 0.00053860 | 3,092 |
| GPT-6 Luna | Conversation | 1 | 0/3 | 0/1 | 7,534 | 0.00053831 | 2,529 |
| GPT-6 Luna | Full | 1 | 3/3 | 1/1 | 7,528 | 0.00053779 | 3,164 |
| Claude Sonnet 5.6 | Metadata | 0 | 0/3 | 0/1 | 13,217 | 0.01866440 | 3,204 |
| Claude Sonnet 5.6 | Conversation | 1 | 0/3 | 0/1 | 13,219 | 0.01866940 | 3,814 |
| Claude Sonnet 5.6 | Full | 1 | 3/3 | 1/1 | 13,223 | 0.01867220 | 3,168 |
| GPT-6 Luna | Full, synthetic key | 1 | 3/3 | 1/1 | 7,650 | 0.00055632 | 2,753 |

I/O counts observations with both input and output. Cost comes from the CLI's usage
records. Time comes from the agent's stored start and end timestamps and excludes
ingestion lag. One sample per cell cannot establish overhead or latency improvements.
The before run used the uncommitted snapshot immediately before adding levels. It
already separated permissions from tools and numbered attempts. In the earlier UI
report, Langfuse had classified two observations as Glob for one execution. All eight
runs above had one TOOL and one separate permission decision. An outer trace row and
its agent can still appear together in the UI. The API returned only one root agent.

[Baseline](langfuse-before.json) · [GPT](langfuse-gpt.json) ·
[Sonnet](langfuse-sonnet.json) · [Synthetic key](langfuse-canary.json)

## Checks and failure cases

[The script](../../scripts/evidence/langfuse.py) retrieves the trace through the Langfuse
v2 observations API and checks parentage, counts, the answer against the fixture,
and where markers from the prompt and filesystem appear. Across all seven post-change
runs, summed Langfuse tokens matched the local usage records exactly. That assertion
was added after the baseline. A separate full run put a generated key-shaped value
in the prompt. The root input contained a redaction marker and the value was absent
across returned observations. Only aggregate results, trace IDs and span names are saved.

The first full test failed on a tool-only calibration reply. The API returned I/O
for just 2 of 3 generations. Capturing the probe's tool deltas fixed the missing output.
The regression test exercises a structured credential inside the call as well.
Initial debugging runs and two reads interrupted by API rate limits are excluded from
the comparison. The verifier now backs off and can resume from completed checks.

## Reproduce

Use a trusted Langfuse project with read access, a configured OpenRouter key, and
`tinyharness trace connect langfuse`. These commands make paid requests and send
synthetic data to both services. The script overrides content only for the child process.

```sh
uv run python scripts/evidence/langfuse.py --out /tmp/gpt.json
uv run python scripts/evidence/langfuse.py --model anthropic/claude-sonnet-5.6 --out /tmp/sonnet.json
uv run python scripts/evidence/langfuse.py --canary --out /tmp/canary.json
```

Use `--resume` with the same results file and model after an interrupted comparison.
For a default-only comparison, `--before` takes a trusted older source directory.
The original snapshot was uncommitted. The metadata row is the reproducible control.

See [session and recovery checks](telemetry-sessions.md) for the subsequent 80-turn evaluation.

## Configure once and run normally

Interactive connection setup highlights Conversation. In a follow-up test, the driver
copied the existing connection into an isolated home at metadata level, ran
`tinyharness trace content conversation` once, and called GPT-6 Luna without any
trace flags or OTLP environment settings. Langfuse showed the question and correct
answer on the agent. Model and tool observations had empty I/O. Langfuse and the
local log both counted 7,520 tokens, and the call cost $0.00053713.
[Result](langfuse-saved-conversation.json)

```sh
uv run python scripts/evidence/langfuse.py --saved-conversation --out /tmp/saved-conversation.json
```

Automated checks cover the interactive default, updating a saved level without a
collector request, and using `--trace-content off` with a configured destination.

## Prompt suggestions

A real GPT-6 Luna turn and its subsequent suggestion produced two traces in the
same session. The session tree displayed the agent turn and
`tinyharness.prompt_suggestion` separately. In Tracing, selecting **Prompt suggestion**
under **Trace Name** returned the suggestion's root, generation and HTTP attempt.
The generation retained its usage and cost. The API reported 3,781 tokens and
$0.000076295 for the suggestion, matching the local usage record.
[Result](langfuse-prompt-suggestion.json)

The terminology follows [Claude Code's prompt suggestion event](https://code.claude.com/docs/en/cli-reference).
The background attribute and OpenTelemetry span name are specific to TinyHarness.

```sh
uv run python scripts/evidence/prompt_suggestion.py --out /tmp/prompt-suggestion.json
```

## Scope

We inspected stored observations, without checking rendered pixels or the session
header's duration calculation. The exporter records agent duration explicitly.
The [content controls](../configuration.md#choose-what-leaves-your-machine) group related
fields to keep ordinary debugging simple. They use the same standard GenAI message and
tool fields for each collector. Langfuse gets an explicit trace label so the wrapper
can be distinguished from the agent. [Langfuse's mapping](https://langfuse.com/integrations/native/opentelemetry)
determines how those fields appear.

Scripted tests cover skill expansion, nested turns, oversized data, header changes,
credential echoes and exporter failures. The live runs used short successful turns.
They did not test those edge cases, other Langfuse versions or arbitrary secret formats.
Treat either content mode as sensitive.
