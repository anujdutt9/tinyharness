# Read recovery for paths with a missing leading slash

In a local Qwen run, a Read call used the absolute workspace path without
its leading slash. The workspace resolved that as a relative path, and the
error displayed the workspace prefix twice. The model had to infer what
was wrong before retrying.

Read now suggests a relative path when the requested path does not exist
and its components exactly match a slashless workspace prefix. It leaves
valid relative paths, ordinary missing files, absolute paths, and path
resolution unchanged. It does not inspect the suggested target. A new call
still resolves and checks permissions as usual.

## Evidence procedure

The targeted tests reproduce the malformed call, check that it reveals no
file contents or read-side effects, and verify that a separate relative
call succeeds. They also check that Read respects an existing relative
path of the same form and leaves other missing-path errors alone.

A loop test retries a symlink pointing outside the workspace. The retry
prompts independently and returns no contents when denied.

The model experiment injects the same malformed first tool call into a
normal TinyHarness SDK turn. Subsequent requests go to local
`qwen3.5:9b`. The control disables only the new hint. The two variants use
alternating order, fresh homes and the same synthetic workspace within
each pair. The witness checks that the hint crossed the wire in treatment
trials, while the runner checks tool outcomes, the final answer and the
file on disk. Input totals exclude the scripted first response. This
measures recovery from the malformed call. It does not estimate how
frequently Qwen generates such paths in normal use.

[Runner](../../scripts/evidence/qwen_read_path.py) · [Raw model results](qwen-read-path.json)

```sh
uv run python scripts/evidence/qwen_read_path.py --pairs 2 --out qwen-read-path.json
```

## Initial wording

An initial version explained the malformed path in prose and spelled out
the workspace-relative path. All six attempts recovered and returned the
right answer. The hint version made eight real model requests for 18,128
input tokens, compared with six requests and 13,421 tokens for the
control. Two hint attempts made one additional failed Read each. This
motivated the shorter exact-call wording. The small sample does not
establish a causal performance difference.

[Initial wording results](qwen-read-path-prose.json)

## Exact-call wording

A second version gave the model a pseudocode example of a Read call.
Both variants passed both attempts and used the relative path on their
first successful Read. The pseudocode variant made ten real model
requests for 21,753 input tokens. The control made four for 8,910.
Those extra requests did not correspond to additional Read results.
This motivated recording provider finish reasons in the plain-language
retest and avoiding function-call syntax in the diagnostic.

[Exact-call wording results](qwen-read-path-pseudocode.json)

## Short plain-language wording

| Variant | Verified recovery | Correct relative path on first retry | Real requests | Provider input tokens |
|---|---:|---:|---:|---:|
| Control | 1/2 | 1/2 | 8 | 18,861 |
| Hint | 2/2 | 2/2 | 10 | 21,838 |

In the failed control, the model tried another incorrect path before
reading the file. It printed the correct code but ended at the step
limit, which the verifier counts as a failure. Both hint runs used
the correct relative path immediately and ended normally. The hint
still used more requests and input in aggregate. Repeated stop
responses accounted for the extra requests in the hint runs without
producing additional Read results. The experiment supports the
diagnostic as a recovery aid on this fixture. It does not establish
a token saving or a broader pass-rate improvement.

The Read, permission and security suites passed 160 tests. A separate
loop test verified the corrected path still goes through an independent
permission check, and the final three focused Read cases passed.
