# Phase 1.1 · Expanded matched benchmark

The expanded suite evaluates 30 local file tasks on TinyHarness, Pi, OpenCode
and DeepSeek Harness. Each task runs three times on Qwen 3.5 9B and Gemma 4 12B
IT QAT. The 720-attempt baseline uses fresh session state for each attempt.

[Plan](phase1-1-plan.md) · [Fixtures and grading](../../scripts/evidence/phase11_tasks.py) ·
[Campaign runner](../../scripts/evidence/phase11_campaign.py) · [Analysis](../../scripts/evidence/phase11_analysis.py)

## Run and inspect

Install the pinned optional CLIs and Node version from the
[Phase 1 instructions](phase1-compare.md#reproduce). Start Ollama with both
model tags loaded and use a new output directory.

```sh
mkdir -p benchmark-output
uv run python scripts/evidence/phase11_campaign.py --out-dir benchmark-output
```

The runner first evaluates three development tasks on every harness and model.
It advances after validating all 24 records and observing a normally completed turn with a read result
and complete token usage on each harness and model pair. Task failures are
valid pilot observations. The full run checks
that the versions and inference limits still match the pilot. The report
retains wrong answers, wrong files, exhausted budgets and execution errors.

Use the same command with `--resume` after an interruption. Use
`--wait-for-pilot` when a separately started pilot is already writing
`phase1-1-pilot.json`. The campaign runs inference sequentially. The Phase 1
throughput estimate for the full matrix is about nine hours. Each attempt
has a 180-second deadline, a ten-request provider limit, and a 1,024-token
output cap per request. TinyHarness's worker also has its existing
eight-step limit. The relay uses temperature zero and requests thinking off.

```sh
uv run python scripts/evidence/phase11_analysis.py --partial benchmark-output/phase1-1-baseline.json
uv run python scripts/evidence/phase11_analysis.py benchmark-output/phase1-1-baseline.json
```

Omit `--partial` for a completed report. Analysis uses provider accounting
across matched task and repetition pairs. It tabulates input tokens for
calibration, auxiliary requests, the first task request and later requests.
It also distinguishes shared follow-up positions from surplus calls. Request
components are measured in compact JSON bytes. These sizes show which fields
grew. The provider's tokenizer and chat template determine their actual token
counts. The relay also records the provider's cached input count where supplied.

The suite grades targeted edits byte for byte and checks unrelated files.
Structured answers accept JSON whitespace and field order variation. The
coding fixtures therefore measure precise edits to small snippets. General
repository repair and behavioral testing are outside the scope of this suite.
The operations fixtures use frozen files, and research answers cite source IDs
from a local corpus. A file lookup with a missing primary also requires the
observed read and backup sequence.

Use verified completions and repeated success alongside tokens per verified
completion. A cheaper result that misses required files, instructions or
evidence still fails. Keep the baseline fixed before comparing any runtime
changes, and check pass rates by domain and model before adopting a candidate.

## Verification and performance criteria

The fixture tests accepted all 33 reference outcomes and rejected incorrect
answers and workspace changes. The original adapter tests ran through all
four real CLIs against a scripted provider. The repository suite passed
1,656 tests with 10 skips. Ruff, formatting and mypy passed.

The first pilot launch exposed a fixture issue. Several questions did not
identify their source files, so the read-only workers had no way to discover
them directly. The corrected pilot and expanded suite identify the files by
name. Results from the interrupted development run stay outside the baseline.

Before changing runtime defaults, compare a candidate with the frozen
TinyHarness baseline on the same task, model and repetition. Report pass-rate
deltas and task-level regressions even if the aggregate is unchanged. Use the
provider token totals for input per verified completion. Compare first versus
later requests, and check cache reads separately whenever the provider
reports them. TinyHarness's SDK meter and trace estimates provide a second view of provider totals and first-request components. Preserve permission enforcement, expected artifacts and recovery
behavior through the comparison.

## Live pilot results

The [24-attempt pilot](phase1-1-pilot.json) passed the adapter and accounting
gate and started the full matrix. All 24 attempts had complete provider usage.
Pilot tasks are outside the full suite. The measured process time was about
17.5 minutes, suggesting about 8.7 hours of process time for the full matrix
at the same pace.

| Harness | Qwen verified | Gemma verified | Total input tokens |
|---|---:|---:|---:|
| TinyHarness | 3/3 | 1/3 | 50,602 |
| Pi | 3/3 | 3/3 | 21,653 |
| OpenCode | 1/3 | 0/3 | 71,644 |
| DeepSeek Harness | 2/3 | 1/3 | 33,091 |

TinyHarness's two Gemma failures passed the workspace checks and failed the
answer checks. Its SDK meter matched all six provider records. OpenCode hit
the call limit on one Gemma edit. The remaining pilot failures came from
answer or recovery checks. All remain in the denominator.

| Where TinyHarness used more input than Pi | Extra provider tokens |
|---|---:|
| Calibration | 1,263 |
| First task requests | 5,945 |
| Later requests at shared positions | 12,391 |
| Additional later requests | 9,350 |
| Total | 28,949 |

After deducting provider-reported cache reads, TinyHarness used 14,741
uncached input tokens and Pi used 6,947. The first task requests carried
24,891 more bytes of TinyHarness system messages, while its tool schemas
were 1,230 bytes smaller. These are serialized component sizes. The token
counts above come directly from the provider. The first promising experiment
is to shorten system guidance for capabilities absent from the session,
especially shell and artifact instructions in Read/Edit sessions. Extra calls
are the second candidate. Compare both with the same frozen tasks and check
output and recovery failures before adopting either change.

The [baseline checkpoint](phase1-1-baseline.json) updates after each attempt.
After validating all 720 records, the campaign writes `phase1-1-results.md`
in the same directory. Use `--partial` while inference is still running.
