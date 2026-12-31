# Phase 1.1 benchmark plan

Run 30 distinct tasks three times on the [four benchmark CLIs](phase1-compare.md#reproduce)
with Qwen 3.5 9B and Gemma 4 12B IT QAT. This gives **720 measured
attempts**, 90 per harness per model. Use the existing three-task suite for
adapter checks and preserve its archived results.

## 1. Build and freeze the task suite

Add a versioned fixture manifest containing the prompt, starter files and
grading rules for each task. Keep expected results outside the worker's
workspace. Use synthetic data and frozen sources so every harness can run the
same task with native Read and Edit tools and no external services.

| Domain | Ten tasks |
|---|---|
| Coding | Boundary error, missing-value default, unit conversion, empty-input handling, stable sorting, duplicate handling, decimal rounding, parser fallback, cross-file configuration mismatch, preserving a concurrent user edit fixture |
| Operations | Missing primary record, stale runbook correction, deployment parameter reconciliation, duplicate event reconciliation, conflicting inventory entries, authorization scope check, partial rollout status, batch exception summary, rollback decision from receipts, maintenance-window handoff |
| Research | Conflicting publication dates, superseded guidance, claim-to-source attribution, missing evidence, table reconciliation, incompatible denominators, duplicate source detection, date-range filtering, two-source synthesis, evidence-backed correction |

Run code checks in the parent against the submitted workspace. Grade operations
with expected records and explicit scope checks. Use structured answers with
source IDs for research and check claims against the frozen corpus. Check
unrelated files for changes. Give each grader a known-good result and a broken
control that targets the expected failure. Freeze fixtures and graders after a
pilot on separate development tasks. Any later changes get a new suite version.

## 2. Make the full matrix reproducible

Extend the existing runner and validator to load the manifest and grade
multi-file workspaces. Pin model digests, CLI versions, inference settings,
tool policy, call ceiling and deadline. Set workload limits from the development
pilot and use the same limits across each matched block. Record any additional
harness limits that remain in effect. Counterbalance harness order within task
and repetition blocks and run one inference trial at a time.

Verify each adapter can run a lookup, recovery and edit through the relay before
launching the matrix. Keep fresh homes and workspaces for the main comparison.
Save completed attempts as they finish and verify resume after interruption.
Report all attempts, including budget exhaustion and infrastructure errors.
Verify the full matrix and reproduce summaries from raw measurements.

The prior 24 trials spent about 17.5 minutes in subprocesses. At that rate,
720 attempts take **about 9 hours** before setup and reporting. More complex
fixtures may take longer. Measure pilot throughput before estimating the full
run and checkpoint by task so an interrupted run retains its progress.

Publish per-domain and per-model pass rates, pass across all three repetitions,
input and output tokens per verified completion, provider calls, elapsed time,
and failure reasons. Use paired intervals over tasks, keeping repetitions
together. Report missing usage explicitly and keep those attempts in the
quality denominator.

## 3. Explain the input-token gap

The [Phase 1 records](phase1-compare.md) account for 21,335 more TinyHarness
input tokens than Pi across the six matched tasks.

| Request position | TinyHarness | Pi | Extra input tokens |
|---|---:|---:|---:|
| Calibration | 1,263 | 0 | 1,263 |
| First task request | 12,838 | 6,984 | 5,854 |
| Later task requests | 29,319 | 15,101 | 14,218 |
| Total | 43,420 | 22,085 | 21,335 |

Calibration explains about 6% of the observed gap. The first task requests
already differ by about 976 tokens per attempt. Later requests account for
two-thirds of the gap and include both repeated prefixes and conversation
growth. The current records cannot attribute that share to particular prompt
sections or redundant tool use.

Instrument the relay to record component sizes for system instructions, tool
schemas, task text, assistant messages and tool results. Report estimated
component tokens separately from provider totals. Include call purpose, stop
reason, repeated read counts and cache usage when supplied. Keep raw prompts,
arguments and tool output out of published records. Use the existing TinyHarness
request trace to cross-check prompt and tool breakdowns.

After capturing the baseline, test one change at a time on development tasks.

1. **Calibration.** Compare a fresh home with a prewarmed calibration cache.
   Measure both first-use cost and savings on subsequent sessions.
2. **Prompt and tools.** Shorten prompt sections and native tool descriptions
   separately. Preserve instructions the agent relies on for permissions,
   recovery and completion. Compare first-request and total input tokens.
3. **Follow-up calls.** Classify repeated reads, failed edits and extra recovery
   steps. Use those counts to select a targeted fix and test its effect on
   verified recovery as well as token use.
4. **Long tool output.** Test trimming on tasks that actually produce large
   results. Check whether savings survive extra reads and preserve constraints.

Freeze the strongest candidate and evaluate it on the untouched 30-task
matrix against the saved TinyHarness baseline with matching settings.
Prioritize changes that lower input tokens per verified completion while
preserving task and recovery pass rates. Report uncertainty and regressions
by model and domain before proposing a default change.

## Completion

The deliverables are the suite and grader controls, validated results for all
720 baseline attempts, a token attribution report, and measured results for
the selected efficiency changes. Put the reproduction commands, raw scalar
results and remaining limitations in the evidence docs.
