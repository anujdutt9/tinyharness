# Compaction for long autonomous tasks

## What changed

When a summary input still exceeded its budget after shortening individual
messages, TinyHarness used a raw trailing slice. A long tool result could
crowd out the initial goal or leave the slice starting in the middle of a
tool result. This particularly affects a long autonomous turn with one
user request followed by many tool calls.

The summary input now reserves space for the first and latest user
messages being summarized and for current todos, running jobs, plan notes
and changed paths. It retains recent groups of tool calls and results in
their original order and marks omitted history. Oversized messages keep
both ends, where the request constraints and final test verdict often
appear. The checkpoint labels synthetic results as unknown and directs the
next agent to check the outcome before repeating a consequential action.

The summary template asks for current goals and constraints, verified
progress, unresolved state, artifacts, source references and one concrete
next action. It distinguishes observed results, pending work and unknown
outcomes. Repeated reads, drafts and superseded output can fall away
when they carry no active decision or unresolved failure. The earlier
summary remains separate from the newly summarized messages.

This changes the input and instructions for the summary call. The
existing cut between the summarized past and untouched recent history,
the saved session records, use of scratch files for earlier trimming,
and behavior when the summarizer returns empty text are unchanged.

## References

- Pi keeps structured goals, constraints, progress, decisions, next
  steps and file lists, and preserves a recent tail. TinyHarness keeps
  the existing headings and adds explicit verification and unknown-action
  guidance within them. [Pi compaction](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/compaction.md)
- OpenCode V2 replays a structured checkpoint plus a serialized tail
  and keeps the older durable messages. TinyHarness retains the original
  recent messages through its existing tail machinery. [OpenCode V2 compaction](https://opencode.mintlify.app/compaction)
- DeepSeek Harness can quote bounded whole tool steps or keep them as
  original messages. Its compaction backend also documents preserving
  the ends of large tool results. TinyHarness applies that principle to
  the summarizer input when space is tight. [DeepSeek compaction backend](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/compaction/compaction-basic/README.md)
- Harness² proposes edits to an execution harness and probes them under
  matched conditions. That is an evaluation precedent rather than a
  context-compaction implementation. Here the old and new compactors see
  the same synthetic history and the recovered state has an independent
  answer key. [Harness² paper](https://arxiv.org/html/2610.14224v1)

## Reproduce

Unit tests force transcript pressure, verify the original request and
latest correction stay visible, preserve a completed tool step and the
end of its output, and distinguish a synthetic result from a receipt.

The live fixture tests two successive compactions and then asks a real
model for the exact state a worker needs to continue. The synthetic
histories contain old reads, contradictory steering, a failed test with
its verdict at the end of a long output, an uncertain edit and a
running job. The verifier checks goal identity, destination, prohibition,
latest revision, observed test exit, job ID, next action and unknown edit
state against the fixture. It records the provider's own usage, elapsed
time and cost. The continuation does not execute tools. This is a synthetic
test of recovered execution state, with two cases and a single model.

```sh
baseline=$(mktemp -d)
git archive 130c5c7 tinyharness/agent/compaction.py tinyharness/prompts | tar -xf - -C "$baseline"
uv run pytest -q tests/test_compaction.py
uv run python scripts/evidence/autonomous_compaction.py --baseline "$baseline" --out compaction-result.json
```

The live script uses the configured OpenRouter credential and pins Gemini
3.5 Flash to Google AI Studio. It sends only synthetic history and saves
scores and provider accounting.

## Results

The baseline is commit `130c5c7`. Each variant ran two repetitions of both
tasks on Gemini 3.5 Flash through Google AI Studio. Each attempt included
two summary calls and one continuation, for **24 measured provider calls**.

| Metric | Baseline | Candidate |
|---|---:|---:|
| Continuations with all eight required fields | 0/4 | 4/4 |
| Correct continuation fields | 16/32 | 32/32 |
| Checkpoints written | 8/8 | 8/8 |
| Provider input tokens | 14,194 | 16,966 |
| Provider output tokens | 2,781 | 4,446 |
| Provider-reported USD | 0.04632 | 0.06546 |
| Median attempt seconds | 5.88 | 8.23 |

The baseline consistently missed the original site, the user's prohibition,
the revised target and the test exit code. The candidate retained all four
alongside the state both versions kept. The candidate used about 20% more
input tokens and 41% more billed cost in this forced-pressure fixture.
The test shows that useful state survived two checkpoints. It does not
establish those costs for a natural turn or verify that an agent executes
the continuation correctly with a real filesystem or approval workflow.

[Sanitized trial records](autonomous-compaction.json) ·
[Benchmark script](../../scripts/evidence/autonomous_compaction.py)

The 50 compaction tests, Ruff and mypy passed.

## End-to-end continuation with real file actions

The [end-to-end runner](../../scripts/evidence/compaction_finish.py) uses
the public SDK through three separate worker processes with one persisted
session ID. The stages read several synthetic source files, write an intake
receipt, compact, reopen the session, accept a new release target and a
review status, compact again, and reopen the session to finish. The last
worker receives only a continuation request and verifies the handoff by
reading it back with the actual tool.

The verifier checks that both resumes loaded a checkpoint, both compactions
completed, no handoff was written before approval to continue, the receipt
and all inputs were preserved, and the last stage wrote and read the planned
handoff. The final file must contain the original site, corrected release
and status from the review. The test of the verifier rejects an old release,
a missing loaded checkpoint and a read that occurs before the write.

| Model | Resumed after checkpoints | End-to-end checks | Worker time |
|---|---:|---:|---:|
| Gemini 3.5 Flash | 2/2 | 11/11 | 30.3 s |
| GPT-6 Luna | 2/2 | 11/11 | 26.1 s |

An initial Gemini run also finished the workflow before the verifier added
explicit checkpoint loading and read-back checks. These are real tool and
disk results on a staged synthetic task. The runner requests compaction at
two known boundaries. The test leaves automatic threshold detection and
unexpected process death outside this run.

[Gemini records](compaction-finish-gemini.json) · [Luna records](compaction-finish-luna.json) ·
[Initial Gemini run](compaction-finish.json)

```sh
uv run python scripts/evidence/compaction_finish.py --out compaction-finish-gemini.json
uv run python scripts/evidence/compaction_finish.py --model openai/gpt-6-luna --out compaction-finish-luna.json
```
