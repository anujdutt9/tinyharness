# Evidence: how commands really ended

How to use the viewer is in [configuration](../configuration.md#inspecting-runs-and-exporting-traces).
Raw results: [execution-correctness.json](execution-correctness.json).
Script: [`scripts/evidence/execution_correctness.py`](../../scripts/evidence/execution_correctness.py).

## The problem

In a real run, the agent's test command stopped with `No module named pytest`, and the trace
marked that step **ok**. A first fix read the outcome from the text the command printed, so a
command that worked but printed `(exit code 9)` was marked as failed. Background jobs never said
in the trace how they ended.

## Result

Each of the 16 cases compares what tinyharness reports with the exit code Python's `subprocess`
gets for the same command, in the session log, the SDK event and the exported trace.

| Version | Fully right |
|---|---|
| Reading the printed text (first fix, never released) | 0 of 16 |
| Real exit codes, foreground commands only | 13 of 16 |
| Now | 16 of 16 |

The 0 is a strict count: a case fails if any one record is wrong or lacks the exit code. The
harmful mistakes were four working commands reported as failed. One run each; the outcomes don't
vary.

## How it works

Bash knows the real exit code, so its result now carries it (`command_status` and `exit_code`),
and the terminal, SDK, session log, viewer and exporter all read that. A background job is linked
to the command that started it, and its end is exported even after that turn is over. Only sessions
recorded by older versions still have their outcome read from the text.

## With real models

The task: run a failing test, fix the bug, run it again, run a check in the background that exits
with 4, then start a long job and stop it. The scripts write their own exit codes to a file, which
the session log is checked against. "Before" is the code just before this change (the first fix),
run side by side with the new code through OpenRouter: 24 runs, $0.31. Medians:

| | GPT-6 Luna before | GPT-6 Luna now | Sonnet 5.6 before | Sonnet 5.6 now |
|---|---|---|---|---|
| Runs | 8 | 8 | 4 | 4 |
| Task done | 8 | 8 | 4 | 4 |
| Every exit code in the log | 0 | 8 | 0 | 4 |
| Time | 20.0 s | 18.7 s | 21.3 s | 20.9 s |
| Input tokens | 44,747 | 41,404 | 64,904 | 64,935 |
| Output tokens | 747 | 730 | 1,017 | 1,009 |
| Cost | $0.00140 | $0.00137 | $0.0365 | $0.0364 |

The change makes the record right and costs nothing measurable. The small differences in time and
tokens are noise: the ranges overlap, and the conversation the model sees was byte-for-byte the
same in both versions for a scripted session of eight calls. The "before" log left out exit code 0,
which is why no run was complete; it did mark the failed test as failed. Every run is in
[execution-correctness-models.json](execution-correctness-models.json); the script is
[`execution_models.py`](../../scripts/evidence/execution_models.py).

Four more runs, two per model, were exported to MLflow 3.19. Exit codes and job endings there
matched the file. The cost tinyharness recorded matched OpenRouter's billing records exactly; MLflow's
own cost total was empty for Sonnet 5.6, which its price list doesn't have. In a further run,
Ctrl+C during a command was recorded as interrupted; before, that step had no end.

## Limits

- `grep` with no match exits with 1 and is listed as a failure, though nothing is wrong.
- A failure hidden by the shell, such as `false; echo after`, exits with 0 and shows as ok.
- Without `TINYHARNESS_TRACE_CONTENT=1` the report has no command text, so it can't tell that a
  failed command later worked, and doesn't mark it "recovered".
- Synchronous close records running jobs locally without waiting for delivery. The CLI and async
  close now wait briefly for [final job exports](accounting.md).
- "Exit code unknown" is covered by a unit test with a simulated failure, not seen in a real run.
- MLflow is the only tracing backend tested.
- This shows that outcomes are reported correctly, not that agents solve more tasks.
