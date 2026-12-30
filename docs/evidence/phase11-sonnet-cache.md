# Sonnet prompt-cache audit

The earlier hosted runs measured Sonnet with the custom benchmark provider.
That provider sends Chat Completions requests through a relay that enables usage
reporting and pins Anthropic, but does not add `cache_control`. The built-in
OpenRouter provider adds automatic ephemeral prompt caching before each request.
The provider adapter merges this setting along with the rest of the built-in
profile. These settings define two distinct billing treatments.

[Built-in provider profile](../../tinyharness/llm/providers.toml) ·
[Hosted relay](../../scripts/evidence/phase11_hosted.py) ·
[OpenRouter prompt caching documentation](https://openrouter.ai/docs/guides/best-practices/prompt-caching)

## Reproduce

```sh
uv run python scripts/evidence/phase11_sonnet_cache.py --out sonnet-cache.json
```

The script makes 18 billed Chat Completions requests. It pins the
`anthropic/claude-sonnet-5.6-20261221` model variant and the Anthropic route
with fallback disabled. Each treatment gets two independent three-turn
conversations. Every conversation starts with a new synthetic prefix of the
same shape and sufficient length for this route. Turns advance sequentially so
the first response completes before any warm request. The request body differs
only in whether it supplies a cache marker and where that marker is placed.
Reported billing and usage come directly from OpenRouter. The evidence
contains measurements and no prompt contents or credentials.

- **No flag** uses the same cache policy as the original hosted benchmark.
- **Built-in automatic** copies the top-level `cache_control` from the
  checked-out built-in OpenRouter profile.
- **System breakpoint** places the same ephemeral marker at the end of the
  stable system block.

## Results

All 18 attempts returned the expected answer and reported complete usage.
The API labeled the response model `anthropic/claude-sonnet-5.6` on the
verified Anthropic route, after requesting the dated variant.

| Treatment | Answers | Input tokens | Cache reads | Cache writes | Billed USD | Savings vs no flag |
|---|---:|---:|---:|---:|---:|---:|
| No flag | 6/6 | 10,539 | 0 | 0 | 0.021578 | — |
| Built-in automatic | 6/6 | 10,563 | 6,990 | 3,549 | 0.010030 | 53.5% |
| System breakpoint | 6/6 | 10,551 | 6,902 | 3,451 | 0.010174 | 52.9% |

The automatic marker landed a cache read on all four warm turns. The first
turns cost about 24% more than the same stage without a flag. The follow-up
turns cost about 92% less. The explicit marker reused the system text on
follow-ups and sent subsequent messages as ordinary input. This comparison
measures two sessions per treatment on one route. The small difference
between automatic and explicit caching does not justify changing the built-in
policy. It also does not establish a latency benefit.

[Run log](phase11-sonnet-cache.json) ·
[Experiment script](../../scripts/evidence/phase11_sonnet_cache.py)

## What this changes about the hosted benchmark

The original hosted pilot, expanded hosted run and scoped-prompt A/B
recorded **zero Sonnet cache reads in all 658 provider calls**. Their prices
are valid for the custom uncached route. They do not estimate what a warm
session typically costs with TinyHarness's built-in OpenRouter profile.
The first request has a cache-write premium in the built-in profile, so a
single-call or constantly changing prefix can cost more. A stable multi-turn
session has an opportunity to save considerably.

Keep the cache policy fixed within a prompt A/B. For a production-cost
comparison, repeat both prompt variants with the same automatic marker and
pinned route, reporting gross input, cache reads, cache writes, first-turn
charges and total cost per verified pass. Use matched session lengths and
account for session-specific prompt changes. The synthetic cache experiment
does not measure either prompt variant's task quality or multi-session cache
reuse.
