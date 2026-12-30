# Recover a coding agent after its worker dies

The Python SDK demo repairs a synthetic CI incident in a pull-request sync bot.
The short run fixes an inclusive cursor that emits duplicate events. The longer
run also repairs a missing rate-limit delay and a failed sync that reported
success to CI. This mirrors the workflow of diagnosing a failed CI check,
patching the branch, and rerunning the tests. See [GitHub's CI debugging
walkthrough](https://docs.github.com/en/copilot/tutorials/copilot-cookbook/debug-errors/diagnose-ci-test-failures).

## Run it

From a TinyHarness checkout on macOS or Linux with Ollama running:

```sh
ollama pull qwen3.5:9b
uv run python examples/interrupted_ci/run.py --scenario short
```

To record the longer run with the model used in the matched verification,
set `OPENROUTER_API_KEY` in your environment and run:

```sh
uv run python examples/interrupted_ci/run.py --scenario long --model openrouter:openai/gpt-6-luna
```

Use `--scenario both` to run the two demos back to back. Use `--baseline` for
the uninterrupted control and `--out results.json` to save timings, provider
attempts, edit counts, and verification results. Use `--model scripted` to
exercise the same process kills without inference. The fixture uses the Python
standard library and makes no GitHub requests.

To rerun the matched evidence campaign:

```sh
uv run python scripts/evidence/interrupted_ci.py --model openrouter:openai/gpt-6-luna --out interrupted-ci-results.json
```

Each scenario starts from a fresh fixture. The two arms use the same task,
model and production changes. The interruption arm adds a process replacement
and post-restart verification turn.

## Live verification

One run per arm on December 30, 2026. Each run started from a fresh fixture.
All four GPT-6 Luna runs passed the independent byte checks and CI. The two
interrupted runs resumed with exactly one unfinished tool call each.

| Scenario | Run | Edits applied | Saved compactions | Model attempts | Input / output tokens | Seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Short | SIGKILL and resume | 1 | 0 | 6 | 10,675 / 185 | 8.45 |
| Short | Uninterrupted | 1 | 0 | 5 | 8,365 / 173 | 4.58 |
| Long | SIGKILL and resume | 3 | 1 | 17 | 53,659 / 1,429 | 25.07 |
| Long | Uninterrupted | 3 | 1 | 16 | 50,919 / 1,543 | 29.44 |

Token totals come from usage reported with provider replies. Dollar charges
were outside this measurement. The single timings illustrate this run and
include process startup, inference and verification.

The local Qwen 3.5 9B short run also passed with one edit and real SIGKILL.
It took 177.44 seconds. A local long development run was stopped after an
automatic summary returned 3,611 tokens and the model attempted to read a
missing file. The demo now caps local replies at 768 tokens, including summaries.
The completed long live verification used the hosted model.

[Machine-readable results](interrupted-ci-results.json)

## What happens at the kill

1. The supervisor runs the original CI checks and records before and expected
   after fingerprints for the scoped edits outside the worker's conversation.
   The model gets the CI failure and the repair constraints.
2. The model uses the built-in `Edit` through an example wrapper. After that
   call returns, the wrapper pauses before TinyHarness receives the result.
   The supervisor sends `SIGKILL` and requires exit status `-SIGKILL`.
3. The supervisor checks the file directly. The expected bytes advance the
   milestone to verification. Original bytes make the edit eligible for a
   fresh dispatch. Any other bytes, a missing file, or a symbolic link stop
   recovery for review. The supervisor records the decision before restarting.
4. The new SDK worker resumes by session ID. It observes one unfinished tool
   call, checks the already-applied edit and runs the fixture's fixed test
   command. In the long run it also sees the summary saved by `Session.compact()`
   after milestone one, and completes the remaining fix.
5. The supervisor compares every file byte for byte, then runs the actual
   test suite again. It also checks the journal for one dispatch and one write
   per file. An extra write fails the check even if its bytes match.

The long run uses an explicit compaction at a milestone to make the boundary
repeatable on camera. The scope is a local worker on a running machine with a
single writer and known fixture changes. Shell jobs, remote side effects,
machine power loss, checkpoint-service failure, and recovery after a second
worker kill are outside this example. The temp workspace is removed when the
demo exits. The shareable result contains counts and fixture file names.

## Recording

**Suggested title** — I killed a coding agent mid-fix. It still got CI green.

Start with the short command and leave the terminal visible through four lines:
CI red, supervisor confirmed SIGKILL, disk verified, CI green. Keep the diff
on screen for a beat. Then run the long command and point out the saved
compaction and the restored summary before the final edit. The two runs can
be recorded separately. The terminal prints fixture filenames and milestones
without displaying model transcripts or credentials.
