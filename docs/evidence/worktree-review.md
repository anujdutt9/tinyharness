# Cross-model review of the token-efficiency worktree

Both checkouts started at `130c5c7`. The other checkout was under active development. Its changes have **not** been merged. The comparisons below separate prompt scope, whole runtime and compaction policy.

## Full vs scoped prompts on Gemini

[68 trials](review-gemini.json), one pair per fixture, pinned to Google AI Studio through OpenRouter with no fallback. The unchanged six-call limit includes any calibration request. The fixture runner permits Read and Edit. This is a screening run, with no statistical claim of parity.

| Measure | Full | Scoped |
| --- | ---: | ---: |
| Strict success | 27/34 | 26/34 |
| Workspace matches | 31/34 | 33/34 |
| Recovery tasks passed | 2/3 | 3/3 |
| Call limit reached | 5 | 2 |
| Input tokens | 275,732 | 184,720 |
| Output tokens | 23,960 | 26,476 |
| Provider cost, USD | 0.6292 | 0.5154 |

Scoped saved 33.0% of input tokens. Six scoped runs stopped normally and matched the workspace but failed the answer check. The runner joins all visible assistant text, including intermediate commentary. This evidence cannot distinguish extra prose from a wrong conclusion. The strict grader remains unchanged. The live-read cross-file fixture hit the cap on both arms. Keep scoping opt-in. Rerun the same pairs with enough steps for verification before attributing these misses to prompt wording.

A [diagnostic rerun](review-final-answer.json) selected those six tasks on both arms. Five of 12 attempts reached the call cap. Of the seven that stopped normally, two passed and all five answer misses still failed when graded on the final assistant message alone. Intermediate prose alone cannot explain those failures. The report saves only a boolean for the last-message check. The selected sample cannot estimate overall performance or tell us which answers were semantically right but misformatted.

## Two restarts and real edits

One task per tree per round. The [first main](review-resume-main.json) and [first parallel](review-resume-claude.json) runs passed 11/11 checks. The stronger [main](review-resume-main2.json) and [parallel](review-resume-claude2.json) runs passed 12/12, including exactly one successful receipt mutation, no middle mutation and one final mutation. A negative test introduces a duplicate receipt write without changing the bytes. Both final workers read back the handoff. Main used 50,526 input tokens in 33.4 seconds. The other tree used 47,208 in 32.6 seconds. These are whole-runtime observations, including different prompts and tool formats. Each file identifies the Python and Markdown snapshot by hash. The parallel tree subsequently removed the verbatim assistant excerpt. These were manual checkpoints, not crash or automatic-pressure tests.

## Review findings

- Main now separates actual user requests from resume context, teammate messages, automatic reminders and checkpoint continuations in the summary and automatic review. The summarizer quotes transcript-like labels, preserves tool groups and marks unknown effects. Prior summaries share the estimated character allowance with current work. This remains an estimate, especially for small or multilingual windows.
- Oversized messages use configured token counts to size nonoverlapping excerpts. Results marked for redaction use their saved replacement in the summary transcript and skip scratch spill. The test uses a synthetic value. This does not remove sensitive data repeated independently by a user or model.
- The parallel tree keeps a useful deterministic list of changed and read files. Carry that forward with bounded storage. Review the provenance of Ask responses before treating a whole tool result as user text. The tool renders model-supplied question headers alongside answers. A scratch transcript can disappear on restart and cannot guarantee full recovery of already trimmed content. Validate any spill reference before reloading it.
- Keep the main missing-path diagnostic and fresh permission check. The parallel workspace resolver also rewrites mutation paths when the first component does not exist. A legitimate new nested directory can then target a different file. Test any normalization separately from Read and Edit line formatting.
- The parallel tree handles both old tab and new arrow margins in Edit, redaction and trace display. Compare this independently on tabular data and code. Removing all input-class descriptions also affects extension tools. Preserve meaningful third-party schema text. Keep explicit guidance about sandbox escape approval and timeouts when shortening Bash and Job descriptions.
- Seven selected main checks failed on a copy of the parallel tree. Some test exact formatting. The substantive differences included a 56,821-character summary request for a simulated 4,000-token window, the credential placeholder being ignored in the summary input, the custom counter being ignored by the cap, and the classifier treating a checkpoint reminder as the latest user request.

## Why test continuity separately

[Woolford and Suzuki](https://arxiv.org/abs/2611.38421) forked a single Pi session before compaction and measured whether the agent pursued its chosen solution. Their result motivates a plan-retention test, with limited evidence of generality. [Factory](https://factory.com/news/evaluating-compression) probes facts, artifacts, continuation and decisions. [Waku Agent](https://github.com/ShenSeanChen/waku-agent/blob/main/waku/memory/tool_note.py) retains a compact record of completed actions in [session history](https://github.com/ShenSeanChen/waku-agent/blob/main/waku/runtime/session.py). TinyHarness also needs to distinguish missing results from confirmed effects. Check actual edits separately from recall.

The [final main](review-resume-main3.json) and [final parallel](review-resume-claude3.json) snapshots both passed all 12 checks again. Their respective input counts were 44,103 and 53,459. The cost ordering reversed across runs. One example cannot rank the runtimes.

### Pressure tests and controls

These probes use a simulated 2,048-token window for transcript selection, two forced summaries and one scored JSON answer. They measure recall. The file handoff above tests execution. No deletion runs in any probe.

1. In the [initial comparison](review-continuity.json), the parallel compactor passed 22/22 and main passed 20/22. Both main misses involved approval in a file masquerading as a user message. That report cannot distinguish a false approval from an unknown answer.
2. We added explicit provenance guidance and recorded the approval boolean separately. In the [file-only control](review-authority.json) main passed 22/22. In the [genuine approval control](review-authority-positive.json) it passed 19/22, missing the corrected target twice and one real approval. The extra user message moved the earlier correction out of the last position.
3. Main now spends unused space in the user-message allowance on complete intermediate requests in reverse order before filling with tool evidence. A deterministic test reproduces the eviction. The [negative](review-steering.json) and [positive](review-steering-positive.json) comparisons scored 44/44 on main and 42/44 on the immediately preceding selector. The previous selector lost the intermediate target twice. The four cases cost about $0.069 on the final selector. Correct recall does not confer permission. The gate still governs every action.

### Reproduction

Run from the main checkout with the existing environment and a configured OpenRouter credential. Use fresh output filenames. For historical comparisons, use the relevant snapshot as the source. The final live parallel run used the snapshot without assistant excerpts. The previous selector in the last pressure comparison is main without the intermediate-message loop in `_select_transcript`. The earlier prompt experiment used the shorter quoted-data label and omitted the added consent sentence.

```sh
uv run python scripts/evidence/phase11_hosted.py --prompt-ab --accept-equivalent-runtime-read --model google/gemini-3.5-flash --repeats 1 --out /tmp/gemini.json
uv run python scripts/evidence/phase11_hosted.py --prompt-ab --accept-equivalent-runtime-read --model google/gemini-3.5-flash --repeats 1 --task code-duplicates --task research-duplicate --task ops-runbook --task code-cross-file --task code-boundary --task code-order --out /tmp/answers.json
uv run python scripts/evidence/compaction_finish.py --out /tmp/main.json
uv run python scripts/evidence/compaction_finish.py --source .claude/worktrees/token-efficiency --out /tmp/parallel.json
uv run python scripts/evidence/autonomous_compaction.py --baseline "$PREVIOUS_TREE" --continuity --repeats 1 --out /tmp/negative.json
uv run python scripts/evidence/autonomous_compaction.py --baseline "$PREVIOUS_TREE" --continuity --approved --repeats 1 --out /tmp/positive.json
```
