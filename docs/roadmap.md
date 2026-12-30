# TinyHarness roadmap

**Proposed direction · 30 December 2026 · main at `b3ee0bd` · package 0.1.4**

Win teams that have a working agent and need to trust it on the hundredth run.
Let them keep their framework, switch models, survive interruptions and prove what
changed in quality, risk and cost. Start with small and self-hosted models, where
every wasted context token and retry matters. Keep a frontier model as a control.

**The product demonstration** is one workflow run three ways. A Python script,
a LangGraph worker and an editor ask for the same repository fix. Kill the worker
just after it writes. Restart, reconcile the actual file, finish the tests and
show one change, one review decision and the total bill. Swap in a cheaper model
and show exactly which tasks now fail. A team should be able to try this on its
own fixtures without replacing its orchestration stack.

The primary measure is **independently verified completions per dollar at a fixed
review budget**, subject to safety and reliability gates. The [comparison rubric](roadmap-rubric.md)
defines the experiments, proposed thresholds and what would justify a leadership claim.
The [Phase 1 pilot](evidence/phase1-compare.md) measures three synthetic tasks. Broader rankings remain open.

## What to keep, finish and add

“Present” means a mechanism exists in this checkout. “Partial” identifies a gap in
the proposed use case. “New” means a deliverable we would need to build or integrate.

| Building block | Current evidence | Next increment |
|---|---|---|
| Provider and model portability | Present · [wire adapters](../tinyharness/llm/adapters/), [client](../tinyharness/llm/client.py), stop normalization, streaming and retries | Publish capability probes for tool calls, schema output, usage, cancellation and context limits. Report unsupported settings before spending money. Keep model names out of adapters. |
| Loop correctness | Present · [loop](../tinyharness/agent/loop.py), [history](../tinyharness/agent/history.py), [repair](../tinyharness/llm/textcalls.py), [runaway detection](../tinyharness/agent/runaway.py) | Fuzz event order and inject dropped streams, partial arguments and cancellation at every boundary. Measure how often a repair produces the intended action. |
| Long tasks | Partial · [compaction](../tinyharness/agent/compaction.py), spills, prefix caching and [resume checks](../tinyharness/agent/world.py) | Preserve an inspectable task ledger with goals, constraints, evidence and unresolved actions across compaction. Compare against current trimming under tight windows. |
| Authority and isolation | Present · [gate](../tinyharness/permissions/), [sandbox](../tinyharness/sandbox/), [trust](../tinyharness/trust.py) | Apply the same rules to imported tools and descendants. Expose effective containment and deny unattended work when a required capability is unavailable. Trusted Python extensions still run in process. |
| Workspaces and recovery | Partial · [workspace](../tinyharness/workspace/), [session log](../tinyharness/agent/sessionlog.py), synthetic results on resume | Distinguish an unknown effect from a skipped action. Add opt-in snapshots for managed edits, conflict checks before restore and separate worktrees for parallel writers. Never promise undo for arbitrary commands. |
| Embedding | Partial · [SessionOptions, Session and evaluators](../tinyharness/session.py), [typed events](../tinyharness/events.py), CLI print mode | Stable machine-readable outcomes, validated artifacts, approval correlation, cancellation and a versioned stdio binding. Preserve the Python API. |
| Accounting and limits | Partial · [attempt accounting](evidence/accounting.md), [command outcomes](evidence/execution-correctness.md), step limits and [OTLP](evidence/tracing.md) | Shared deadline, token and spend ceilings across child agents, retries, compaction and judges. Reserve before dispatch, settle actual usage, disclose overshoot and unknown charges. |
| Composition | Present · [extensions](extension-api.md), [skills](skills.md), [teams](../tinyharness/subagents/), [background processes](../tinyharness/jobs.py) | Versioned capabilities, isolated external tools, adapter conformance and typed handoffs. Measure team benefit against a single agent with the same total budget. |
| Framework interoperability | New · native SDK and storage hooks are the starting point | Publish a small run contract, reference adapters and a compatibility matrix. Add MCP, ACP and A2A at their respective boundaries. |
| Evaluation | Partial · [scripted model](../tinyharness/testing.py), per-turn evaluators and [evidence scripts](../scripts/evidence/) | Shared task manifest, independent graders, fault fixtures, paired comparisons, private holdouts and a cost report. |
| Personalization | Partial · [user and project notes](../tinyharness/extensions/memory.py) loaded at session start | Consent, retrieval, provenance, conflict resolution, expiry, correction and deletion across stores. |
| Continuous work | New · a live shell job and conversation resume are useful primitives | External trigger and queue examples, durable approval inbox, scoped identities, bounded wake-ups and human escalation. |
| Improvement and training | New · traces support diagnosis | Separate consented rollout export, offline harness experiments, policy evaluation and an external trainer bridge. |

### Evidence that changes the priorities

The [execution study](evidence/execution-correctness.md) got 16/16 deterministic
cases right and checked 24 real-model runs. The [session study](evidence/telemetry-sessions.md)
followed 80 turns. These establish useful instrumentation on specific workloads.
A successful command, a normal `Done` event and an accepted deliverable are three
different observations.

The [historical paired benchmark](evidence/phase1-benchmark.md) is restored.
The [Qwen rerun and matched comparison](evidence/phase1-compare.md) separate
provider accounting, exact answers, tool recovery and on-disk correctness.
Use these as a smoke test. Expand to unseen repositories and repeated trials
before drawing conclusions about relative quality or changing prompts.

## Architecture for bringing any framework

Keep the core responsible for model requests, history invariants, permission
enforcement, tool dispatch, usage and truthful outcomes. Use existing extension
points for optional behavior. The host owns workflow state, scheduling, duplicate
submissions, durable waits and business retries. A host can embed TinyHarness as
one step or expose its own agent as a delegated worker. Choose one owner of the
loop and one owner of retries at each boundary.

```text
Python app   LangGraph   Temporal   editor   remote agent
    |            |           |        |           |
    +------------+--- adapter boundary -----------+
                         |
             versioned run and event records
                         |
         Session -> model loop -> permission gate -> tools
             |             |                          |
        session store   usage and traces       native / MCP
             |
       independent verifier -> comparison report -> reviewed changes
```

### Proposed v1 contract

First implement the example using today's public SDK. Add fields only where an
adapter would otherwise parse prose or guess. Use JSON Schema for portable records,
generated types where useful and newline-delimited JSON for local processes.
Keep progress on the event stream and diagnostic text on stderr. Never expose raw
session files as the public protocol.

| Record | Minimum semantics |
|---|---|
| Capability exchange | Supported versions, event types, resume strength, tool and output schemas, budget enforcement, isolation and approval modes. Reject missing required capabilities before execution. |
| Request | Host task and submission IDs, session reference or new session, typed input and artifact references, model/config revision, allowed capabilities, limits and expected output schema. Resolve credentials in the host. |
| Event | Version, event ID, run, sequence, turn and parent IDs when available, type and typed payload. Deduplicate redelivery by event ID. Allow reconnect from a cursor only when backed by a durable store. |
| Action | Stable action ID, tool version, argument digest, effect category, scoped approval reference, dispatch state, observed outcome and optional external receipt. A provider tool-call ID alone cannot deduplicate retries. |
| Outcome | Turn reason, run state, unresolved actions, artifacts with digest and media type, usage completeness, trace reference and independent verification status. Preserve the original reason even when a verifier rejects the output. |

Example proposed record after restart, before checking the file.

```json
{"version":1,"event_id":"e17","run_id":"r4","seq":17,"turn_id":"t2","type":"action.recovered","payload":{"action_id":"a3","tool":"append_fixture","effect":"write","outcome":"unknown","next":"reconcile"}}
```

**Recovery rule.** Persist the approved intent before dispatch for stores claiming
durable recovery. If a receipt is missing after possible dispatch, block automatic
repetition. Reconcile against a file, remote receipt or idempotency key. Escalate
if the effect cannot be checked. Persist the resolution separately from the
synthetic history result. Never inject a second result for the same call.
Test process death separately from machine or storage failure. A log append alone
does not establish power-loss durability.

Approval binds the principal, action, arguments, workspace, policy revision and
expiry. A disconnect leaves a wait or explicit denial. A changed action needs a
fresh decision. A cancellation stops new dispatch, attempts to stop descendants
and reports outstanding effects. Unknown versions fail negotiation. Optional
fields can be ignored, unknown authority requests fail closed.

### Adapter sequence and limits

| Boundary | First proof | Then expand |
|---|---|---|
| Workflow host | [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) can restart a node. Prove re-entry looks up the same submission before doing work. | Temporal activity with host-owned retries, then Prefect, Dagster and n8n via the same process or service binding. |
| Agent framework | Wrap one run as a typed tool for the [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/running_agents/). Return pending approvals to the host. | Pydantic AI, Google ADK, Microsoft Agent Framework, CrewAI, LlamaIndex and [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview). Test the reverse direction separately. |
| Tools and skills | [MCP](https://modelcontextprotocol.io/specification/latest) client with namespaced tools, schema validation, bounded results and explicit trust. Audit [Agent Skills](https://agentskills.io/specification) import and precedence. | MCP server exposing a bounded run. Treat remote tool descriptions and content as untrusted. Never grant host credentials by inheritance. |
| Editors and agents | [ACP](https://agentclientprotocol.com/overview/introduction) for editor sessions, diffs, approvals and cancel. | [A2A](https://a2a-protocol.org/latest/specification/) for remote tasks, status and artifacts. Authenticate peers and narrow delegated authority. |
| Evaluation and training | [Harbor](https://harborframework.com/docs) adapter with an external grader and sanitized trajectory mapping. | Optional trainer and observability exporters. Keep trainer dependencies out of the default install. |

Publish each adapter's tested versions and direction. Mark capabilities **native,
emulated, unsupported or untested**. Certify basic execution, interactive control
and durable recovery separately. Every adapter must pass schema, error, cancellation,
usage and permission tests for its advertised profile. A remote agent with opaque
internal tools can only claim boundary enforcement. Offer a small adapter kit with
golden event streams so new frameworks can qualify without core edits.

## Research bets and reasons to stop

| Evidence | Experiment in TinyHarness | Stop or change direction when |
|---|---|---|
| [Pi](https://pi.dev/) emphasizes a small extensible core. [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) composes services through Cordis plugins. | Compare empty startup, prefix tokens, extension overhead and integration effort. Move optional policies into extensions. | A new abstraction has one consumer or forces plugin code into a trusted decision. |
| [OpenCode API](https://opencode.ai/docs/server/) and [Codex App Server](https://developers.openai.com/codex/app-server/) let multiple clients drive a runtime. | Prove the same approval and cancellation behavior in Python, stdio and one ACP client. | A persistent server adds no demonstrated need beyond local transport. |
| [Claude Code checkpoints](https://code.claude.com/docs/en/checkpointing), [Anthropic long-running work](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents) and [OpenAI harness engineering](https://openai.com/index/harness-engineering/) emphasize recoverable progress and observable environments. | Restart from a clean context, inspect the diff, run the app and verify one feature using an external test. | Restore overwrites concurrent user edits or summaries become the only evidence. |
| [Same Model, Different Harness](https://arxiv.org/abs/2608.26218) reports gains under context pressure. | Factor trimming, stall intervention and evidence retrieval independently at two context limits. | Cache misses, lost constraints or extra calls offset completion gains. |
| [OpenAI dots](https://openai.com/index/introducing-dots/) and [Claude Code scheduling](https://code.claude.com/docs/en/overview) make recurring work a product surface. | A host watches CI, deduplicates events, launches an isolated worker and drafts a daily exception digest. | False alerts or review minutes exceed the manual baseline. |
| [LongMemEval](https://arxiv.org/abs/2410.10813) tests updates and abstention across sessions. | Compare no memory, current notes and selective retrieval with contradictory and deleted preferences. | Stale or cross-project facts affect work, or context cost rises without better outcomes. |
| [Harness²](https://arxiv.org/abs/2610.14224) revises task behavior and learns from revisions. [GEPA](https://arxiv.org/abs/2507.19457) uses feedback to evolve prompts. | Compare one reviewed change with a human patch and equal-cost resampling. Include editor and selection calls. | Gains disappear on unseen repositories or after charging for search. A [community replication](https://github.com/google-research/harness2/issues/201) reported no measurable lift. [Budget discussion](https://github.com/google-research/harness2/issues/243) explains why controls matter. |
| [Agent Lightning](https://arxiv.org/abs/2508.03680) separates execution from training. [CoHARL](https://arxiv.org/abs/2610.36469) studies joint optimization. | Test a frozen model with improved harness, trained model with frozen harness and both together against unchanged controls. | Improvements depend on one grader, contaminate held-out data or reduce portability. |

These are design inputs and research hypotheses. Paper results and product
documentation do not establish that a change will help this harness.

## Delivery sequence

Time boxes are planning assumptions for a small team. Advance on evidence.
The evaluation track starts immediately and runs alongside the runtime work.

| Window | Deliverable and owner | Exit test |
|---|---|---|
| Weeks 1–2 | Runtime and evaluation maintainers · recover the paired runner, pin the baseline and write the SDK interruption example | Detect a deliberately duplicated action, a wrong file and a missing provider attempt. Publish the Qwen rerun including failures. |
| Weeks 3–6 | Runtime · expose remaining outcome gaps, enforce shared budgets, add durable dispatch evidence and version the stdio records | Worker death before dispatch, after effect and after receipt is distinguishable where evidence permits. Ambiguous cases stop safely. Approval disconnect and stale replies never authorize work. |
| Weeks 7–12 | Integrations · LangGraph, one non-Python caller, MCP client, ACP proof and adapter test kit | Same fixtures and outcome semantics across callers. Publish first Pi and OpenCode comparisons, cost curves and integration time. |
| Months 4–6 | Applications · scoped retrieval and a host-operated recurring worker. Research · offline harness proposals and context ablations | Run a two-week opt-in pilot. Demonstrate revocation, deletion, duplicate delivery, pause and restart. Publish negative results alongside wins. |
| Months 7–12 | Ecosystem · expand adapters by user demand, remote delegation and workspace recovery. Research · model routing, external training and joint experiments | Two independently maintained integrations pass conformance. Promote a learned change only after it clears the [release gates](roadmap-rubric.md). |
| Beyond | Operators · shared fleet controls, cross-device inbox, private model and harness upgrade comparisons | Build a dedicated service or UI only when existing clients cannot expose a demonstrated operator need. |

### First five changes to queue

1. **Expand the restored benchmark.** Add hidden code, operations and research fixtures with versioned graders. Repeat the matched comparison across model families and collect enough observations to estimate uncertainty.
2. **Build the crash example outside the core.** A parent process starts a child, approves an inert append and kills it after an independent witness observes the write. Resume via the public SDK. Cover denial, disconnect, redelivery and a second concurrent caller.
3. **Close the smallest demonstrated SDK gap.** Return unresolved action IDs and observed evidence without parsing a transcript. Exercise old logs, missing records and custom stores. Make weaker durability explicit.
4. **Publish the wire fixtures.** Round-trip events between Python and a second language, check incompatible versions, invalid output, cancellation and backpressure. Add cost ceilings before unattended trials.
5. **Ship a migration example.** Replace one node in an existing graph, preserve its checkpoint and review UI, then switch back. Record time, glue code, lost capabilities and the comparison report.

### Personalization and continuous operation

Keep separate stores for explicit preferences, project facts, episodic evidence
and proposed reusable procedures. Each entry carries owner, scope, source, time,
expiry and supersession. User corrections outrank inferences. Retrieved material
is data and cannot authorize an action. Retrieve only relevant entries under a
token cap after the stable prefix. Offer inspect, edit, forget and export. Test
deletion in notes, history, indexes and derived caches, and explain any retention
limits before enrollment. Never silently turn personal memory into training data.

Start with a read-only daily CI watcher. The host maps a trigger to a principal,
workspace, deduplication key, deadline and spend allowance. A lease prevents two
workers claiming the same event. Acknowledge receipt separately from completion.
Wake only on a schedule or event, coalesce duplicates, cap backlog and retry with
backoff. Recheck permissions on wake and before any write. Route uncertain actions
to an expiring inbox. Respect quiet hours, pause, revoke and emergency stop. Test
an offline weekend and a burst of repeated failures before adding more channels.

### Three distinct improvement loops

1. **Harness improvement, fixed model.** Cluster verified failures by cause. Propose a prompt, skill, context selection or tool-description diff in an isolated branch. Probe alternatives on development tasks. Record which change helped which model and why. Compare the best candidate on an untouched split and require review. Never edit the evaluator, permission gate, sandbox or spend rules.
2. **Decision policy, fixed executor.** Begin with rules for effort, model choice, context retrieval and when to verify. Log the allowed choices, selected action, selection probability when known, outcome and total cost. Test a small contextual bandit in simulation or on opt-in synthetic traffic. Reject unsupported offline estimates, shadow before live routing and defer to the baseline on low confidence. Include cache loss and fallback calls.
3. **Model improvement, fixed harness first.** Capture explicitly consented or synthetic episodes with versioned observations, actions, environment results, terminal grade, usage and policy version. Exclude secrets, private reasoning and raw production traces. Split by repository, user and time before optimization. Start with supervised fine-tuning on verified examples, then compare preference training and online RL on resettable environments with an external trainer. Collect fresh on-policy rollouts and token metadata when the algorithm requires them. A trace alone is insufficient.

For RL, make unauthorized actions and grader tampering disqualifying. Among valid
episodes reward independent completion first, then penalize avoidable spend and
review time within a fixed bound. Never reward skipping a necessary approval.
Test deceptive success text, deleting tests, unnecessary abstention and doing
nothing. Evaluate a 2×2 matrix of old/new harness and old/new model, including
a second model family for harness transfer. Charge development and training cost
against expected deployment volume. Promote via a versioned configuration,
small canary and immediate rollback to the pinned baseline on any gate breach.
