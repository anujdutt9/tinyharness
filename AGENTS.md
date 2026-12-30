# AGENTS.md

tinyharness: a small, readable LLM agent harness (CLI + Python SDK) for coding and
general agent work, on any major provider. Read by development agents and tinyharness
itself. Every line here should change what you do.

## Commands
- Tests: `uv run pytest -q` (all must pass; ~30s). Terminal tests are opt-in:
  `uv run pytest -q --terminal tests/test_terminal.py`.
- Lint and types: `uv run ruff check . && uv run ruff format --check . && uv run mypy`.
- Run it: `uv run tinyharness` (interactive) or `uv run tinyharness -p "..." --model provider:model`.
- Session logs, for debugging real runs: `~/.tinyharness/projects/<project>/sessions/*.jsonl`
  (subagents in `sidechains/`). `turn_end`, `stuck`, `recovered_calls` and the `finish`
  field on `assistant` records say what happened.

## Where things are
- `agent/loop.py`: the agent loop. `agent/history.py`: messages, and `well_formed`, the
  normalization every request goes through. `agent/compaction.py`: context management.
- `llm/client.py`: HTTP, streaming, retries, stop-reason normalization.
  `llm/adapters/`: one per wire format (chat, responses, anthropic, gemini).
  `llm/textcalls.py`: repairing malformed or text-written tool calls.
- `tools/`: one file per tool. The core offers Read (text, PDFs, images), Write, Edit,
  Glob, Grep, Bash, Job, Open, WebFetch and WebSearch, plus Plan (plan mode) and Ask (when
  someone can answer); the rest are turned on through extensions. `prompts/system.md`:
  the core system prompt.
- `ext.py`: the extension API (`setup(th)`; docs/extension-api.md). `extensions/`: the
  built-in ones (todo, memory, agents). New features go here, not in the core.
- `sandbox/`: Seatbelt profile and `proxy.py`, the allowlist proxy that is a sandboxed
  command's only network. `permissions/`: the gate and modes.
- `subagents/`, `tools/team.py`: subagents and teams (the `agents` extension).
  `session.py`: ties it all together. `testing.py`: the scripted model for tests.

## Guarantees: don't break these
Each was a real failure; each has tests. A change that weakens one needs a reason.
1. Every tool call in the history gets exactly one result, right after its assistant
   message, whatever happens (Ctrl+C, errors, the step limit, compaction).
2. A reply's outcome comes from the normalized stop reason (`llm/types.py` FinishReason).
   Never run a tool call from a reply cut off at the output limit.
3. Earlier messages stay byte-identical unless compaction deliberately rewrites them,
   and the prefix (tools, then the system prompt with per-session facts last) is the
   same from call to call (prompt caching; people run this on their own vLLM servers).
4. Compaction always has a way out, including inside one long autonomous turn.
5. A tool error tells the model what to do next, not just what failed.
6. Adapters never look at model names; per-model behavior comes from the provider's
   model list or the provider config.
7. Provider flakiness (empty replies, dropped tool calls) is logged and handled
   generically, never with provider-specific workarounds.

## How to change things
- Treat TinyHarness as production software. Verify changes through normal entry points,
  including failures, cancellation, upgrades and documented defaults where relevant.
  Keep examples reproducible and review published evidence for sensitive data.
- Follow [CONTRIBUTING.md](CONTRIBUTING.md) for branch names, PR titles and descriptions,
  and release notes. Use the PR template when drafting.
- Fix the cause, from first principles; prefer removing a mechanism to adding one more.
  Before adding a special case, look for the existing mechanism it belongs in.
- Every fix gets a regression test named for the behavior; for a failure seen in real
  use, the docstring says what was seen ("Seen live: ...").
- Every user-visible change gets a line in `CHANGELOG.md`, written for users.
- When cutting a release, rename `Unreleased` to the version and release date, then add a
  new empty `Unreleased` section above it for subsequent changes.
- Comments say why, in plain words, matching the surrounding density. No new
  dependencies without asking.
- Public classes and functions use concise numpydoc docstrings. Keep obvious private
  helpers to a one-line summary; add sections only when they convey useful information.
- Before inventing an approach, check tinyharness's own mechanisms, then how established
  tools and standards handle it: learn from them, don't copy them, and record the reason
  for what tinyharness does differently.
- Verify with a real model before calling an agent-behavior change done: the test suite
  uses scripted models and can't show how a real one reacts.

## Evidence
- A user-visible feature ships with proof in `docs/evidence/<feature>.md`: how it works, how
  it was tested, results, and what wasn't tested. Link it from the PR and the release notes.
- Measure what matters for that feature (correctness, cost, tokens, time) on a real model and
  compare with the last release, the feature turned off, or another tool. Say how many runs.
- Check against something tinyharness didn't produce (the provider's own reply, the file on
  disk), and make sure the check fails on a broken version.
- Commit the script (`scripts/evidence/`) and its result file, so anyone can rerun it. No
  prompts, paths or keys from real sessions in either.

## Lessons
<!-- When corrected, add "When X, do Y". Newest first; delete what no longer applies. -->
- When you add an `except` around a block, check what else is raised inside it: a
  retry meant for stream errors once caught HTTP 4xx errors too and retried them.
- When a fix touches the loop, check every `continue` path for a way to loop forever or
  burn the step limit (notes the harness adds count as steps).
- When a model "keeps failing", read its session log before changing prompts: most
  "model" failures in the 2026-10 audit were the harness's.
