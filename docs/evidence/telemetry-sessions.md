# PR1 telemetry review · 2026-12-29

A successful export should tell the same story as the model server and the tools.
We ran 80 top-level turns in 25 isolated sessions against OpenRouter. Twelve turns
were controls with export disabled. For the other 68 we queried Langfuse Cloud US
by trace ID after ingestion. Costs below come from the provider's streamed usage.
The run files contain synthetic session and trace IDs, counts, timings and checks.
They contain no prompts, credentials or project paths.

## Short chats and growing context

[48 turn measurements](telemetry-chats.json) cover three fresh four-turn sessions
per setting on GPT-6 Luna. The starting mode rotated each round. Every session began
with a short question and a fact to remember, added two large synthetic messages,
then asked for the original fact. Requests grew from about 4,800 to 22,500 tokens,
including instructions, tools and replies. All 12 sessions recalled the correct word.

| Export | Median first turn, ms | Median fourth turn, ms | Median to Done, ms | Median after Done, ms | Tokens | USD |
|---|---:|---:|---:|---:|---:|---:|
| Off | 1,994 | 1,146 | 1,311 | 20 | 190,379 | 0.009832 |
| Metadata | 1,412 | 1,446 | 1,202 | 230 | 190,401 | 0.009834 |
| Conversation | 1,387 | 1,546 | 1,171 | 253 | 190,252 | 0.009799 |
| Full | 1,519 | 1,864 | 1,260 | 340 | 190,426 | 0.009837 |

First and fourth turn times include shutdown, with three samples each. The two
Done columns use all 12 turns per mode. Time to Done includes the model and local
work. After Done measures the remaining time until the SDK stream finished, including
the final export. Against the 20 ms control, median additional time after Done was
210 ms for metadata, 233 ms for conversation and about 320 ms for full. Full reached
768 ms in the slowest sample. Network latency and provider caching varied. These are
observations from this machine, not a service-level guarantee.

In metadata mode, neither the agent nor the generation had I/O. In conversation mode
a unique marker was visible on turn two only. Full mode included that marker in later
model inputs as expected. Each exported session grouped four distinct traces under
one Langfuse session. The disabled controls had no local export ID.

## Close, resume and recall

[Twenty-turn conversation](telemetry-resume.json) used GPT-6 Luna in conversation mode.
We closed the SDK session after turn ten and reopened it by ID. All 20 roots matched
the original session ID, each had a unique trace ID and the final answer recalled
the first turn. The second turn's marker stayed out of all later observations, including
after resume. This exercises persisted history and grouping within one Python process.

## Failed, retried, nested and interrupted work

[GPT-6 Luna](telemetry-gpt.json) and [Claude Sonnet 5.6](telemetry-sonnet.json)
ran each case once in full mode. [Final GPT rerun](telemetry-final.json) repeated
all four after hardening trace IDs and failed export handling. It also checked that
changing export settings after completion or cancellation leaves the trace ID intact.

| Scenario | What the stored trace had to show |
|---|---|
| Nonzero command | One Bash tool marked ERROR with exit code 17. The parent answered correctly and completed. |
| Provider retry | A loopback recorder returned one controlled HTTP 503 before forwarding to the real model. Two numbered attempts, one generation, one bill. |
| Nested agent | The Agent tool parented the child agent, which parented Read. The parent returned the synthetic file's word. |
| SDK cancellation | The driver cancelled after tool start during a foreground sleep. Exactly one interrupted Bash and an interrupted root, both ERROR, with no fabricated answer. |

Each verification checks the observation count, connected parent tree, unique IDs,
attempt parents, input and output policy, and agreement of the root's duration with
its timestamps within 2 ms. It compares token totals with a loopback recorder of
OpenRouter responses and local usage. A child counts under its parent's trace.
We measured 1,143,481 tokens and $0.142579 across all 80 turns including controls.

## Langfuse UI sign-off

Checked the rendered project in a signed-in browser. The metadata-only agent's
Input and Output panels were empty. Conversation mode rendered the user question
and answer `2`. Full mode showed the nested explore agent under Agent, its Read
under the child, and the formatted `note.txt` input and `saffron` output.

The retry tree showed attempt 1 as Error with detail `503`, followed by attempt 2
without an error. Bash's nonzero exit showed Error with detail `nonzero_exit` and
a separate allowed permission row. The cancellation marked both the agent and Bash
as errors. The nested trace header and root both showed 3.33 s. Session view grouped
all 20 resumed turns under one ID and showed 22.63 s and 269k tokens. The session
tree includes a trace wrapper above the root observation.

[The Jaeger run](jaeger.md) repeats the interactive 14-turn fixture with a local model and verifies the background suggestion filter.

## Regression evidence

Before the fixes, changing export configuration changed the ID returned for an
already finished turn. Repeated flushes retained refused payloads on HTTP 401, 413
and 503. All four regression cases failed before the fixes. The exporter now releases
permanent refusals and permits at most one later flush for transient failures while a
turn is active. It skips that retry when the receiver specifies Retry-After. A read
timeout is ambiguous and does not trigger a duplicate send. These collector failures
were exercised with a controlled HTTP transport. The live 503 tested provider retries.

The first full macOS run with optional Sandbox Runtime 0.0.84 exposed two failures.
A traceback echoed a marker from Python source even though the network connection
was blocked. The check now requires the exception branch to run. The runtime
also denied synthetic .env and auth.json files under the session-private pytest
directory. The policy now names both fixture files explicitly there. Project and
sibling credentials, including a lookalike pytest directory, remained blocked.
The final suite with terminal tests and both macOS backends passed 1,640 tests
with zero skips and six Python forkpty deprecation warnings.

## Reproduce

Use a trusted Langfuse project with read access and an OpenRouter key. The
[driver](../../scripts/evidence/telemetry_sessions.py) requires an active sandbox.
From the repository root, run the following with a fresh output directory. Model
runs cost money. Verification only reads the synthetic traces and updates the result
files. Run the same verification again after an interrupted lookup to reuse successes.

```sh
dest=$(mktemp -d)
uv run python scripts/evidence/telemetry_sessions.py --out "$dest/gpt.json"
uv run python scripts/evidence/telemetry_sessions.py --model anthropic/claude-sonnet-5.6 --out "$dest/sonnet.json"
uv run python scripts/evidence/telemetry_sessions.py --rounds 3 --out "$dest/chats.json"
uv run python scripts/evidence/telemetry_sessions.py --long-session --out "$dest/resume.json"
for report in gpt sonnet chats resume; do
  uv run python scripts/evidence/telemetry_sessions.py --verify --out "$dest/$report.json" || exit 1
done
uv run pytest -q --terminal -ra
```

The last command needs the optional srt executable and ripgrep on PATH for these
macOS checks. See [the initial comparison](langfuse.md) for calibration and redaction.
The live checks used OpenRouter's Chat Completions interface, synthetic content and
a single workstation. They do not establish Windows or Linux behavior, arbitrary
secret detection, direct provider parity, forced compaction or multi-day durability.
The API checks verify stored data independently of the web UI's rendering.
