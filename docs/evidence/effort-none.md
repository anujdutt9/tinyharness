# `/effort none` turns reasoning off

`/effort none` (or `effort = "none"` in the config) used to send nothing. That is no change for a model
that reasons only when asked, but a model that reasons by default kept doing it.

## How it works

Each API is told in its own way: `reasoning_effort` or `reasoning.effort` `"none"` (chat and Responses),
`thinking: {"type": "disabled"}` (Anthropic), and `thinking_level: "minimal"` (Gemini, which has no full off).
A model that always reasons refuses this with a 400. tinyharness then asks for `low`, without ending the
turn, and remembers it for the session. The model's other levels keep working.

## Results

One question per run, `effort` at `none`. Reasoning is counted in the provider's raw reply, not in
what tinyharness parsed. The answer was right in every run.

| Model | Version | Runs | Reasoning, characters | Time |
|---|---|---|---|---|
| Qwen 3.5 9B, Ollama | before | 2 | 1,830 and 2,274 | 21 s and 34 s |
| Qwen 3.5 9B, Ollama | after | 3 | 0 | 11 s |
| Nemotron 3.5 Lightning, OpenRouter | after | 1 | 0 (1,020 at `high`) | 2.5 s |
| Claude Sonnet 5, OpenRouter's Anthropic API | after | 1 | setting accepted | 5.7 s |
| Claude Sonnet 5.5, both OpenRouter APIs | after | 1 each | refused, then `low` | 1.8 s, 1.9 s |
| Gemini 3.8 Flash, OpenRouter | after | 1 | refused, then `low` | 3.0 s |

In these runs Claude's replies showed no reasoning even at `high`, so they prove only which setting was
accepted. A later run of Sonnet 5 on OpenRouter's Anthropic API showed 256 characters at `high` and 0 at
`none`. On every hosted model `high` was still sent and accepted afterwards. The regression tests fail on
the version before the fix.

A refusal has to name the setting or say that reasoning can't be turned off. An unrelated error, such as a
bad tool name sent to Sonnet 5 at `none`, is reported as it is, and the session stays at `none`.

Two more checks, run once each by hand: Qwen fixed a one-line bug with its tools at `none`, without
reasoning, and Claude Sonnet 5 and Nemotron carried on after a switch from `high` to `none` in the middle
of a conversation with saved reasoning.

## The default level

With no choice made, a model keeps its own default. On OpenRouter reasoning is a setting on each request
and may be off, so an agent's turn asks for `medium` there, if the model has it. The same question, one
run each, with the level read from the request that was sent:

| Model, OpenRouter | Its list | Default sends | `none` sends |
|---|---|---|---|
| Claude Sonnet 5.5 | has medium, no `none` | `medium` | `low` |
| GPT-6.1 Sol | has medium, no `none` | `medium` | `low` |
| DeepSeek V4.1 Flash | no medium, has `none` | nothing | `none` |
| Mistral 5 Flash | no medium, no `none` | nothing | `low` |
| Nemotron 3.5 Lightning | no levels listed | `medium` | `none` |

The refusals in the first table came from a client without the model list. With it, as in a normal
session, tinyharness knows beforehand and skips the refused request.

This shows which level is sent, not whether coding results differ between levels. Claude through
Anthropic's own API is sent no level, as before; that has a scripted test only. OpenAI, a ChatGPT plan
and xAI follow the same rule.

## Validation errors

Some gateways include a copy of the request in a validation error. For structured errors with
`detail[].loc`, tinyharness checks the reported field path and ignores the echoed input. A failure
under `messages` cannot disable a setting with the same name at the top level. A strict server that
refuses the whole `reasoning` object still gets the request again without it.

The six unrelated-error cases failed before the fix and passed afterwards. They cover a missing
deployment and a nested message field across three effort paths. Each now makes one failed request
and sends the original settings on the next turn. Three more tests check that genuine refusals
still trigger fallback. A tenth checks that `/ping` keeps its output limit. These use simulated
HTTP 422 responses.

Two simulated Gemini requests tested an invalid output limit reported on the shared
`generation_config` object, once with HTTP 400 and once with HTTP 422. Both tests failed on
`499a9fe` because the client retried without the thinking level and output limit. With the fix,
the client reports the error once. The next request sends the corrected 500-token limit and
keeps `thinking_level` at `minimal`. Four more cases verify that a server explicitly rejecting
the whole `reasoning` object still gets a retry without it, at both `none` and `high` and with
both supported validation error codes.

After the fix, Qwen 3.5 9B on Ollama answered correctly in three live runs. Both `none` requests
returned zero reasoning characters in 7.5 seconds each. The intervening default request sent
`medium` and returned 1,861 reasoning characters in 21.6 seconds.

```bash
uv run pytest -q tests/test_reliability.py -k 'validation or refused_effort or whole_reasoning_object'
```

## Rerun it

```bash
uv run python scripts/evidence/effort_none.py ollama:qwen3.5:9b --efforts none,default,none --out result.json
```

The results are in [effort-none.json](effort-none.json).

## Not tested

Anthropic, OpenAI, Gemini and GitHub Copilot directly (covered by scripted tests only), DeepSeek's own API, whose
docs don't say whether it takes `none`, and vLLM, where a model may need its own chat-template setting.
