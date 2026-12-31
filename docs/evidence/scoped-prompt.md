# Capability-scoped system prompts

`scope_system_prompt = true` enables capability-scoped system guidance in a
TinyHarness config file. SDK callers can set
`SessionOptions(scope_system_prompt=True)`. The full prompt remains the default.

Both versions render from the same authored template. The scoped version
checks which registered tools the session can offer under its allowlist and
deny rules. Rules for Bash, Open and web lookup appear where the corresponding
tools apply. Setup for a shell-free session omits shell-specific runtime
details. Plan mode temporarily restricts dispatch and leaves the session
prompt stable. Model changes, extension changes and resume continue through
the existing prompt-building paths.

Tool definitions and runtime permission checks are shared by both variants.
The scoped version preserves verification, safety and resume guidance.
Tests compare the full rendering to a scoped rendering with all relevant
tools enabled, check a restricted SDK session and cover plan-mode stability.
A one-time byte comparison with the pre-change template also matched exactly.

## Paired hosted comparison

The same checkout ran both prompt versions on the pinned GPT-6 Luna and
Claude Sonnet 5.6 routes through OpenRouter. All 30 Phase 1.1 fixtures and two
additional recovery fixtures ran twice per variant and model for
256 attempts. Both variants used Read/Edit, a fresh home, native tool schemas,
a six-call limit, a 768-token output limit and temperature zero. Run order
was counterbalanced within matched cases with four concurrent workers.

The provider reported input, cache and billing totals. An independent grader
verified exact answers or structured responses, all expected files, and the
required missing-file and backup sequence on three recovery fixtures. The
reported cost per verified pass includes spend on attempts that failed.

[Runner](../../scripts/evidence/phase11_hosted.py) · [Results](scoped-prompt-ab.json)

```sh
uv run python scripts/evidence/phase11_hosted.py --prompt-ab --out scoped-results.json
uv run python scripts/evidence/phase11_analysis.py scoped-results.json
```

The hosted suite measures scoped behavior in a restricted session. The unit
tests cover retention of Bash, Open and recovery guidance, while the hosted
suite leaves full-capability approval, attachment and sandbox behavior for a
future live integration check. The option stays opt-in while those broader
cases and paired losses are evaluated.

## Results

All 256 attempts had complete provider usage and cost records. There were no
execution errors. Each row compares 64 attempts per variant on the same model.

| Model | Full verified | Scoped verified | Recovery sequences full → scoped | Input tokens full → scoped | Input reduction | Cost per verified pass reduction |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6 Luna | 62/64 | 62/64 | 6/6 → 6/6 | 312,809 → 230,985 | 26.2% | 18.3% |
| Claude Sonnet 5.6 | 62/64 | 62/64 | 6/6 → 6/6 | 531,677 → 414,642 | 22.0% | 19.9% |

Luna saved 511 provider input tokens on the first task request on average.
Sonnet saved 741. Luna's uncached input fell 23.9%. Sonnet reported zero cache
reads on both variants. The scoped median took 4.09 seconds on Luna and
5.15 seconds on Sonnet, versus 3.68 and 4.58 seconds for the full prompt.
The concurrent run does not show a latency benefit.

Sonnet had identical paired outcomes. Both versions failed the same two
structured research answers. On Luna, the scoped version passed both
research attempts the full prompt missed and failed both cross-file edits
the full prompt passed. The [focused Luna recheck](scoped-prompt-cross-file-recheck.json)
produced three passes with the full prompt and two with the scoped prompt.
One observed scoped output added a runtime read of the policy file. The
fixture requires the one-line constant change, and the additional relative
file dependency changes runtime behavior. The original grades stand.

The recovery checks and aggregate pass rates held in the measured suite.
The cross-file change is a reason to keep the full prompt as the default.
Before promotion, run more cross-file tasks that specify whether the value
should be copied or loaded at runtime, and verify the expected behavior
from a different working directory.

The full repository suite passed **1,655 tests**, with 16 skipped. Ruff,
formatting and mypy passed.

## Cross-file follow-up

The original fixture asks for a value from a reference file and expects an
existing constant to change. It leaves the timing of the file read implicit.
The revised scoped guidance preserves the way a value is supplied. It updates
an existing constant directly and supports live reads when the task asks for
them. The full prompt still renders byte-for-byte as before.

The follow-up adds two holdouts. One requires a constant copy that works
after the reference file is removed. One explicitly requires a fresh read of
a file beside the module. The unit-test oracle checks the known reference
code from a different working directory and verifies that a changed policy
is visible at runtime. The hosted runtime-read grader compares an approved
AST shape and accepts explicit UTF-8 on this ASCII fixture. It still rejects
a hardcoded value, a different path, or an unrelated file edit. It does not
execute model-generated code. The earlier byte-exact records remain unchanged.

A first revised rule still missed one Luna cross-file edit in its broad run.
A separate Sonnet diagnostic showed both prompt variants producing correct
runtime reads with explicit UTF-8, which the exact grader rejected. Both
models and both prompts subsequently passed all three runtime attempts
with the equivalent-code grader.

The latest [focused comparison](scoped-prompt-v3-cross-file.json) ran each
of the three cross-file tasks four times per model and variant. Both
variants passed all 32 explicit copy and live-read attempts. On the
original ambiguous fixture, Luna passed 1/4 with the full prompt and
3/4 with the scoped prompt. Sonnet passed 4/4 with both. A separate
[paired Luna diagnostic](scoped-prompt-v3-original-recheck.json) passed
2/3 with both variants. The same repeat failed for both, with each adding
a current-working-directory file dependency. These failures stay in the
reported outcomes.

The revised experiments used the same uncached Sonnet policy on both
arms. See the [separate Sonnet cache audit](phase11-sonnet-cache.md) for
measurements with the built-in OpenRouter cache marker.

The [first revised broad A/B](scoped-prompt-v2-ab.json) used the original
strict grader on 34 tasks, two repeats, two models and both prompt variants.
Luna passed 66/68 with the full prompt and 65/68 scoped. Sonnet passed 66/68
with the full prompt and 64/68 scoped. Each model and variant passed all
six recovery sequences. The scoped-only Sonnet losses were both the
runtime-read fixture. The [diagnostic recheck](scoped-prompt-v2-runtime-recheck.json)
observed the same valid explicit UTF-8 implementation from both variants.
The separate [equivalence retest](scoped-prompt-v2-runtime-equivalence.json)
accepted all 12 results using the revised grader. None of these changes
retroactively alter the first revised broad run's grades.

### Latest broad comparison and rollout

The [latest broad A/B](scoped-prompt-v3-ab.json) used the explicit
preserve-source rule and the equivalent-code runtime-read grader. It
recorded 272 attempted runs. OpenRouter reached the configured key's
spending limit near the end of Sonnet. Both variants received HTTP 403
for the same 19 pairs. These records are preserved and excluded from the
quality and usage calculations below. A separate key check confirmed the
configured limit was exhausted.

| Model | Valid pairs | Full verified | Scoped verified | Recovery full → scoped | Input full → scoped | Input saved | Cost per verified pass saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6 Luna | 68/68 | 64/68 | 65/68 | 6/6 → 6/6 | 337,396 → 257,770 | 23.6% | 19.1% |
| Claude Sonnet 5.6 | 49/68 | 47/49 | 47/49 | 5/5 → 5/5 | 411,742 → 327,938 | 20.4% | 18.3% |

The Luna scoped variant gained two research checks and lost one instance
of the original cross-file edit that the full prompt passed. The explicit
copy and live-read fixtures passed with both variants. Sonnet's completed
pairs had identical success outcomes. Its blocked pairs include one
recovery case, so its final recovery sample is incomplete.

The full prompt remains the default. The clearer edit guidance improved
the focused ambiguous fixture overall, and the explicit heldouts passed.
The remaining paired Luna workspace loss and the provider-blocked Sonnet
pairs prevent a no-regression conclusion.

```sh
uv run python scripts/evidence/phase11_hosted.py --prompt-ab \
  --accept-equivalent-runtime-read --out scoped-v3-results.json
```

### Completed Sonnet pairs

After the configured key regained headroom, the
[retry runner](../../scripts/evidence/retry_hosted_pairs.py) verified the
frozen runtime and system-template fingerprints, then replaced the 38
provider-rejected rows with new results on the original pin. The completed
matrix records the replaced indices and original report fingerprint.
It preserves the original report and all successful Luna and Sonnet rows.

| Variant | Sonnet verified | Sonnet recovery | Provider input | Reported USD |
|---|---:|---:|---:|---:|
| Full | 66/68 | 6/6 | 572,873 | 1.267206 |
| Scoped | 66/68 | 6/6 | 456,058 | 1.034286 |

The completed Sonnet V3 run saves 20.4% input and 18.4% reported cost per
verified pass under the same uncached benchmark policy. Paired pass/fail
outcomes agree on every Sonnet case.

[Completed A/B](scoped-prompt-v3-completed-ab.json) · [Original report with rejections](scoped-prompt-v3-ab.json)

### Cross-file acceptance retest

The final scoped edit guidance treats reference files as edit-time input
unless the user explicitly requests live data. It asks the model to check
the edited code preserves that distinction and any existing path resolution
before reporting completion. The rule depends on available tools, with no
model-name checks. The full-prompt control remains unchanged.

The [48-attempt focused A/B](scoped-prompt-v5-cross-file.json) ran the original
ambiguous fixture, the explicit constant-copy holdout and the explicit
runtime-read holdout four times each per prompt and model. The runtime
grader accepted equivalent syntax without relaxing the dependency contract.

| Model | Full verified | Scoped verified | Original fixture full → scoped | Input full → scoped |
|---|---:|---:|---:|---:|
| GPT-6 Luna | 10/12 | 12/12 | 2/4 → 4/4 | 82,813 → 60,810 |
| Claude Sonnet 5.6 | 12/12 | 12/12 | 4/4 → 4/4 | 123,135 → 100,123 |

Both prompts passed all explicit holdouts. The [earlier wording experiment](scoped-prompt-v4-cross-file.json)
left a paired loss on Luna and hit the six-call ceiling on several Gemini
attempts. Those records and the original ambiguous fixture remain in the
evidence. The final focused run resolves the observed cross-file loss.
It does not establish broad quality parity for the revised prompt, so the
default is still the full prompt.

```sh
uv run python scripts/evidence/phase11_hosted.py --prompt-ab \
  --accept-equivalent-runtime-read --task code-cross-file \
  --task code-cross-file-copy --task code-cross-file-runtime \
  --repeats 4 --out scoped-cross-file.json
```
