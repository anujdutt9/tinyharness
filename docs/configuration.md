# Configuration

tinyharness needs a connection to at least one provider. The first run asks where your
models come from, then offers the methods that provider supports. OpenRouter can open a
PKCE-protected browser sign-in (or display a one-time-code flow for a remote machine);
GitHub Copilot uses GitHub's device sign-in and the models included in that subscription.
ChatGPT plan uses Continue with ChatGPT for eligible Plus and Pro accounts, with no OpenAI
API key or API billing account required. OpenAI API is a separate provider choice. Other
hosted providers can use an API key, and a local server may need no credential.
Connections are checked before use and saved in `~/.tinyharness/auth.json`, readable only
by you and never by the agent's tools. `/connect` adds or replaces a connection, while
`/key` is the direct API-key path. `/provider` changes where models come from, then
`/model` lists only that provider's models and remembers your choice;
`~/.tinyharness/config.toml` holds any defaults you want.

The hosted choices include Anthropic (Claude), OpenAI API (GPT), ChatGPT plan, Google
(Gemini), OpenRouter, GitHub Copilot, xAI, DeepSeek, Mistral and Groq. A direct provider
connection uses that provider's API account unless setup explicitly offers subscription sign-in.

ChatGPT sign-in opens OpenAI in the system browser and returns to a loopback callback on
`127.0.0.1`. tinyharness validates the signed OpenID identity and granted plan permission,
then stores separate renewable profiles in `auth.json`; access, refresh and identity tokens
never enter the model context. `/connect chatgpt` can reconnect a saved account or add a
different account/workspace. Its model picker comes from that account's live plan catalog.

LiteLLM appears as a first-class gateway choice for company cost tracking, routing and
policy enforcement. Setup asks for the proxy's OpenAI-compatible `/v1` URL and optional
key, then loads its live model list and saves the connection. It works with local and
company-hosted LiteLLM Proxy deployments.

No configuration file is needed for these connections. On first run—and again from
`/connect`—local runtimes and gateways offer the standard or saved endpoint alongside an
“enter another endpoint” option. Reconfiguration can keep, replace or remove a saved
server key independently. The TOML examples below remain useful for reproducible team
defaults and advanced overrides.

Ollama, LM Studio, llama.cpp, vLLM and SGLang appear in setup with their standard localhost
ports. tinyharness asks the server for its live model list, lets you choose a model, and
checks it with a small request. When the standard endpoint cannot be reached, setup asks
for a remote/custom URL and optional server key and remembers them in the protected
`auth.json`. You can also set `base_url` in `[providers.<name>]`; explicit configuration
wins over the remembered endpoint.

For Ollama, discovery also reads `/api/show` for every installed model. Models that do not
accept native API tools automatically use tinyharness's text-tool compatibility mode, and
vision support is recorded from the same capability list.

One credential is resolved per provider. For API keys, precedence is an SDK `SessionOptions(api_key=...)`
override, the process environment, a development `.env`, then `auth.json`. `.env` is read
only from a tinyharness source checkout; installed CLI and SDK users do not pick up project
dotenv files. Saved and dotenv keys are not copied into `os.environ`. `/whoami` shows the
selected source without exposing the key.

Everything tinyharness keeps for you is in one folder, `~/.tinyharness/`:
`config.toml`, `auth.json`, your `skills/`, `agents/`, `plugins/` and `hooks.toml`, and
its own state and session logs. (Earlier versions used `~/.config/tinyharness/`; its
files are moved on the first run.) See
[`examples/config.toml`](https://github.com/anujdutt9/tinyharness/blob/main/examples/config.toml). API keys never go in the config file.

**Providers.** Each one is used through its own current API:

| API format | Providers |
|---|---|
| Anthropic Messages | Anthropic |
| OpenAI Responses | OpenAI API, ChatGPT plan, xAI |
| Gemini Interactions | Google Gemini |
| OpenAI Chat Completions | OpenRouter, DeepSeek, Mistral, Groq, and custom gateways |

GitHub Copilot is mixed-format: its live catalog declares whether each available model
uses Chat Completions, Responses or Anthropic Messages. LiteLLM uses its OpenAI-compatible
Chat Completions interface.

The Copilot connection uses GitHub device authorization, a short-lived Copilot service
token, and GitHub's live model
catalog. Auto, the only choice on Free and Student plans, is not a model id: tinyharness
asks GitHub which model Auto picks for the session and
sends that model. It keeps tinyharness's own agent loop, but these service endpoints are not a
documented standalone public model API and may require maintenance when GitHub changes
its Copilot clients.

[`llm/providers.toml`](https://github.com/anujdutt9/tinyharness/blob/main/tinyharness/llm/providers.toml) holds only how to connect to
each one. Models are listed live from the provider (cached for a day), and whatever
the provider reports about a model (context window, output limit, reasoning support)
is used as-is; nothing is special-cased by model name. When a provider doesn't say
(OpenAI doesn't publish context windows), a default applies, and if a request is
ever rejected as too long, the history is summarized and the request retried.

A gateway is one table in the config file:

```toml
model = "gateway:claude-sonnet-5"

[providers.gateway]
base_url = "https://llm.internal.example.com/v1"
api_key_env = "GATEWAY_API_KEY"
api = "chat"   # or "responses", "anthropic", "gemini"
```

**Prompt caching.** On by default, for every provider. Providers that cache on their own
(OpenAI, Gemini, DeepSeek, vLLM, llama.cpp) get requests whose beginning never changes;
those that need cache marks (Claude, some models behind a gateway) get them. On a gateway of
your own, `prompt_caching = "auto"` (the default) starts marking when the gateway reports cache
writes, `"on"` always marks, and `"off"` never does. A server that refuses the marks is asked
again without them. [Measurements](evidence/reliability.md#prompt-caching).

**Self-hosted models (vLLM, Ollama, llama.cpp, SGLang).** Any OpenAI-compatible
server is a provider; leave out `api_key_env` when it needs no key. tinyharness reads the
served models and their context windows from `/v1/models` (vLLM's `max_model_len`), so
compaction triggers at the server's real limit: once the history leaves less room than the
model's output limit (`max_output` in a `models` entry, else what the server lists, else
32,000 tokens; at most a quarter of the window, or 8,192 tokens where that is more, and never
over half). If no window is listed, or the wrong one, tinyharness learns it from the server's
first "too long" error and carries on. Servers started without a tool-call parser work too: the
tools are described in the prompt, and the model's calls are read from its text. Two more settings on a `models` entry help with
self-hosted models: `tokenizer = "<Hugging Face repo>"` counts tokens with the model's own
tokenizer (needs the `tokenizers` package: `tinyharness[tokens]`), so what compaction keeps
fits its budget; without it, counts are estimated and calibrated against the server's own
counts as the session goes. `images = false` says the model takes no image input (vLLM's
`--language-model-only`, a text-only model): images are sent as a note saying so instead. Left
unset, the first refusal of an image is enough; the model gets notes from then on. Agents can
run on different servers:

```toml
model = "local:planner"

[providers.local]
label = "vLLM on my GPU box"
base_url = "http://127.0.0.1:8000/v1"
# api_key_env = "VLLM_API_KEY"         # only if the server was started with --api-key
extra_body = { temperature = 0.2 }      # merged into every request
```

For tool use, start vLLM with `--enable-auto-tool-choice --tool-call-parser <parser>`
(e.g. `hermes` for Qwen2.5/Qwen3 instruct models, `qwen3_coder` for Qwen3-Coder). A server
without a tool-call parser works too: the first request to a model finds out how it calls
tools, and a model that writes its calls as text gets the tools in its prompt instead
(`tool_calls = "text"` forces it). An agent file can then pick a model with
`model: local:worker`.

Background model work is configured by role rather than one catch-all model:

```toml
[models.roles]
safety_classifier = "claude-haiku-4-5"  # auto mode's quick check
safety_review = "claude-sonnet-5"       # its careful second look; unset: the session's model
search_digest = "claude-haiku-4-5"
compaction = "claude-sonnet-5"
```

Role values are model IDs on the active provider. Do not include a provider prefix such
as `openai:`; cross-provider background roles are not supported in this release.
Unset classifier and search roles fall back to the active provider's `small_model` for
compatibility. An unset compaction role uses `compaction_model`, then the active model.
The same resolved compaction role is used by the lead and subagents.

`/effort` reads the active model's catalog metadata before showing its choices. When the
provider advertises exact effort levels, only those levels can be selected. A model that
advertises no reasoning control gets only `default` and `none`. Sparse self-hosted catalogs
are treated as unknown rather than unsupported: the other levels remain visible with a
warning and are sent only when the user deliberately selects one. A level chosen on one model
and missing on the next becomes the nearest level below it, or is left out if there is none.

Your choice is kept for the next time you start the CLI; `/effort default` clears it. `effort`
in `config.toml` comes first: with it set, `/effort` lasts for the session.

Without a choice, the model's own default stands. The exception is a model whose list says reasoning
is a setting on each request, as on OpenRouter and GitHub Copilot: it may be off unless asked for,
so the agent asks for `medium` if the model has it. A server that says nothing about effort is sent
nothing. The status line shows the level when it is known.

`none` tells the model not to reason. Gemini has no full off, so it gets its `minimal` level.
A model that always reasons gets `low` instead, and tinyharness remembers that for the session.

| Location | Contents |
|---|---|
| `~/.tinyharness/` | your skills, agents, plugins, `hooks.toml`, `AGENTS.md`; `projects/<project>/` holds each project's conversation logs and scratch files |
| `<project>/.tinyharness/` | project skills, agents, plugins and hooks: only what you put there, to commit and share. tinyharness never writes into your project |
| `<project>/AGENTS.md` | project instructions added to the system prompt |

## Inspecting runs and exporting traces

Open the latest session in this project, another one by ID, or the path to its JSONL file.

```sh
tinyharness trace show
tinyharness trace list
tinyharness trace list --project
tinyharness trace show SESSION_ID
tinyharness trace show SESSION_ID --call ID   # start at a turn, model call or attempt
tinyharness trace show SESSION_ID --json
tinyharness trace show SESSION_ID --output trace.html
```

The browser report works offline. When something failed, "What went wrong" comes first: steps
that never worked, then ones marked recovered. A command that exits with a code other than 0,
times out or is stopped early counts as failed, also in sessions recorded by older versions. It
is recovered only if the same command later succeeds; another tool is recovered once any later
call to it works. Some commands exit with 1 without anything being wrong, such as `grep` with
no match, and are listed too. The header sums up the run: duration, model
and tool calls, input tokens with the share read from cache, output and
reasoning tokens, peak context as a share of the usable window, and cost. The
run overview shows how much of the context window the largest request used,
how much was free before compaction would start, and how much is held back for
the reply. The step list shows what each model call did and groups the tools
it requested. Selecting a model call opens a Preview of its input and response,
with system instructions and earlier messages folded away. Expand the usage
summary for exact recorded token counts, cache usage, and the cost source.
Details shows timing and the estimated context breakdown. Retry rows show
their own usage. Synthetic
tool results created on interruption, resume, or while preparing a request are
marked and linked to the tool call they stand in for. Raw records stay
available as collapsible JSON. Trace schema 2 distinguishes logical calls from their individual
provider attempts and labels auxiliary calibration, classifier, compaction, and
side calls. Missing provider fields display as unknown, never as zero. For older
sessions, the report uses the model and tool records already present in the transcript.

Set `TINYHARNESS_TRACE_CONTENT=1` before a run to include message text, provider
request bodies, received streaming events, and tool details in the local report.
Request bodies and response events are limited to roughly 1 MiB each per
attempt. Redacted, unavailable, and truncated content is identified in the report.
The provider request body shows the serialized request. The message list shows
the normalized context just before adapter serialization, where adapters can
combine or reformat entries. Keep content capture off for sensitive runs.
When a tool acts on a recognized credential file, the model gets the result but
the session log keeps only a note that the call succeeded or failed, so a resumed
session has to read the file again. A model that repeats the contents in its own
words is still logged. TinyHarness masks configured credentials and common secret formats before writing
new local records. Arbitrary secrets in free text, encoded data, or files with
ordinary names may evade detection. Existing recordings are not rewritten.
Review any content-enabled report before sharing.

Use `/cost` or `session.usage` for session totals. They include subagents, manual
and automatic summaries, tool calibration, permission classifiers and web search digests.
A logical model call can make several HTTP attempts. The log has a separate
`model_attempt_end` for each one and a single `usage` record for the call when usage is
available or a reply completes. Count one level only. The peak context uses the largest
individual request. A retry with missing usage cannot inherit the previous response's bill.

The SDK's `TokenUsage` events describe agent calls. For example, check
`"cached" in event.reported` before treating `event.cached == 0` as a measured zero.
Use `session.usage.total.known("output")` before treating the accumulated output as complete.
A cost of `None` means the total is unknown. See [accounting checks](evidence/accounting.md).

### Send runs to a tracing tool

See [Verified tracing backends](verified-backends.md) for setup and results with Langfuse, Jaeger, and MLflow.

Connect once, and every run after that is sent there. For Langfuse:

```sh
tinyharness trace connect langfuse
```

It asks for the URL, public key and secret key (in Langfuse: project settings, API Keys), sends a
test trace, and saves the connection only if Langfuse accepts it. Choose the content level for this destination
when prompted. Press Enter for Conversation to share the question and final answer on normal runs.
Choose Metadata only for timings, usage and tool activity without message contents. In scripts,
set `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` for unattended setup,
which defaults to metadata.

Any other tool that takes OpenTelemetry traces as JSON connects by its address:

```sh
tinyharness trace connect http://127.0.0.1:5600 --header x-mlflow-experiment-id=0
```

The keys are kept in `~/.tinyharness/auth.json`, readable only by you. To stop, run
`tinyharness trace disconnect`; to skip export for one invocation, use `--trace-content off` or set `OTEL_SDK_DISABLED=true`.

The standard OpenTelemetry settings work too, and are used instead of the saved connection:
`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` is a full address, such as `http://localhost:4318/v1/traces`;
`OTEL_EXPORTER_OTLP_ENDPOINT` is a base that `/v1/traces` is added to. The exporter
uses OTLP/HTTP JSON with the HTTP client already used by the harness. This keeps
the install dependency-free beyond the existing runtime dependencies, while
retaining interoperability with collectors that accept OTLP JSON. It uses
`OTEL_EXPORTER_OTLP_TRACES_HEADERS` or falls back to `OTEL_EXPORTER_OTLP_HEADERS`.
Finished spans are sent every few seconds, so a long turn can be watched while it
runs. Spans always carry names, IDs, timings, token counts, cost, error types and
evaluators' numeric and pass/fail results. A collector that is down or slow never fails a
run, can hold up the end of a turn by at most 5 seconds, and is reported once as a
warning. Spans it hasn't received by then are not sent again later.

#### Choose what leaves your machine

After connecting, use `--trace-content` to change a single CLI invocation. In interactive
mode the choice covers the whole session. The flag alone never connects a collector.

```sh
tinyharness -p "How many test files are in this project?" --trace-content conversation
```

| Level | What Langfuse receives |
|---|---|
| `metadata` | Names, IDs, status, timing, tokens, cost and evaluation metrics. Empty previews can read `undefined`. |
| `conversation` | Metadata plus the original question and final answer on the top-level agent. Skill bodies, history, model and tool payloads stay out of their own previews. |
| `full` | Also model inputs and replies, including history, system instructions, tool arguments and results. This can include code, paths and command output. |

Use `tinyharness trace content` to see the saved level and `tinyharness trace content metadata`
to change it without reconnecting. Choose a level during scripted setup with
`tinyharness trace connect langfuse --trace-content conversation`. Built-in tools and tools
registered through the SDK use the same spans and capture rules.
The connect options `--text` and `--no-text` are aliases for full and metadata.
The run flag takes precedence over `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`,
which takes precedence over the saved choice. The environment values `true`, `1`,
`span_only` and `span_and_event` enable full content on spans. Set `false` for metadata.
An environment endpoint inherits neither the saved headers nor the saved content choice.
`TINYHARNESS_TRACE_CONTENT=1` controls the separate local report.

Use a trusted collector over HTTPS. Even a final answer can quote a file or secret.
Known credentials, common key patterns and recognized credential-file text are masked
on a best-effort basis. Arbitrary secrets, transformed values and personal data can
survive masking. Keep sensitive material out of labels such as `TH_TASK`, which are
metadata. Use `--trace-content metadata` to override a more permissive setting, or
`OTEL_SDK_DISABLED=true` to skip export entirely.

Text uses standard attributes such as `gen_ai.input.messages` and `gen_ai.tool.call.result`.
Images and separate reasoning blocks are omitted. Tool result previews have a 4,000-character
limit. Long inputs keep recent messages and oversized messages can be omitted. Inspect
the root agent for the whole turn, including `tinyharness.turn.duration_ms`, and select
a generation or tool for individual payloads. Permission and HTTP attempt spans carry
metadata at every level. See [Langfuse verification](evidence/langfuse.md).

Names and attributes follow the OpenTelemetry GenAI conventions, v0.1.0:

| Span | What it is |
|---|---|
| `invoke_agent {label}` | one turn, labelled with `TH_TASK` if set, else `tinyharness`; a subagent's is named after it and nests under its `Agent` call |
| `chat {model}` | one model call, with its token counts, cost and finish reason |
| `tinyharness.attempt {n}` | one HTTP request of that call; a retried call has several |
| `execute_tool {tool}` | one tool call, including one refused for invalid arguments; a failed command is an error with its `process.exit.code` |
| `tinyharness.background_job` | a background command, from its start until it ended |
| `tinyharness.permission {tool}: allowed` | the decision to allow or deny a call; not itself a tool call |
| `tinyharness.evaluation {name}` | one evaluator's result |

Background suggestions appear as `Prompt suggestion` traces in Langfuse, inside the
same session. In the Tracing view, use the **Trace Name** filter to include or exclude
them. Other OTLP collectors receive the root name `tinyharness.prompt_suggestion` and
the attribute `tinyharness.background=true` on its spans. Set `prompt_suggestions = false`
if you want to stop making the suggestion calls.

Token counts are only on `chat` spans, so adding up a trace counts each call once.
Cost is `gen_ai.usage.cost` in dollars, which is not part of the conventions but
which some backends read. Some tools (Phoenix, Weave) accept only protobuf: send to an
OpenTelemetry Collector and let it forward.

MLflow is the backend this is tested with (3.19). Start a server, then run tinyharness from a
second terminal and open the Traces tab at <http://127.0.0.1:5600>:

```sh
uvx mlflow server --port 5600
```

```sh
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:5600/v1/traces
export OTEL_EXPORTER_OTLP_TRACES_HEADERS=x-mlflow-experiment-id=0
tinyharness -p "..."
```

MLflow works out its own cost from its own price list and shows none for a model it doesn't know
(Claude Sonnet 5.6 in our test). The real cost is `gen_ai.usage.cost` on each `chat` span.

To tell runs apart in a backend, label them: `TH_TASK=flask-5014 tinyharness -p "..."`. The label
is exported as you wrote it, so keep private details out of it. In MLflow, turn on the "Trace
name" column to see it in the list.

Commands carry their real outcome in `command_status` (`ok`, `failed`, `timeout`, `stopped_early`,
`background` or `unknown`) and `exit_code`, in the session log and on the SDK's `ToolResult`. A
failed command is not a tool error, so `ToolResult.is_error` stays false: `grep` with no match exits
with 1 and nothing is broken. A background job has a `job_id`; its end is logged as `job_end` and
exported as a `tinyharness.background_job` span under the command that started it, an error only if
the job itself exited with a code other than 0. The CLI, `async with Session(...)` and
`await session.aclose()` allow up to five seconds for final job exports. Synchronous
`session.close()` stops the jobs and records their endings locally without waiting for delivery. A command that worked, or an agent that finished, doesn't prove the task
is done: use an [evaluator](extending.md#post-turn-evaluators) for that.

### What tinyharness leaves to other tools

tinyharness records what happened, shows a run locally and exports it in a standard format.
Storage, history, dashboards, alerts and shared access belong to a tracing backend such as MLflow.
Changing backends is a matter of configuration, and no vendor's SDK is needed.
Export is best effort; the session log is the complete record.

Viewing a trace reads the recording
without calling the model or running tools.


### Capability-scoped system prompts

Set `scope_system_prompt = true` at the top level to enable tool-specific
system guidance. The SDK can override it with
`SessionOptions(scope_system_prompt=True)`. The default uses the full prompt.
Scoping reflects the session's available tools, including the SDK allowlist
and tools hidden by fixed deny rules. A switch into plan mode keeps the same
prompt so the instructions still apply when tools return to the session.
