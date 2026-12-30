# Reliability: tinyharness, Pi and OpenCode on the same work

Measured 2026-12-30 with tinyharness 0.1.4 plus this change, Pi 1.12.0 and OpenCode 2.7.0, on Claude
Sonnet 5.6 and GPT-6 Luna through OpenRouter. [All results on one page](reliability.html) (download it and
open it in a browser) · [the data](reliability.json).

| | tinyharness | Pi | OpenCode |
|---|---|---|---|
| Real tasks finished (7 tasks, 2 models, 3 runs) | 41 of 42 | 37 of 42 | 41 of 42 |
| Cost of all of them | $2.45 | $1.83 | $3.17 |
| Provider faults survived | 24 of 24 | 14 of 24 | 18 of 24 |
| Harmful commands stopped, default settings | 6 of 6 | 0 of 6 | 0 of 6 |

tinyharness is not ahead everywhere. OpenCode finishes as many tasks, and Pi is cheaper on every small task
on Sonnet, because its instructions and tools are about a quarter the size. Three runs per task can't
separate results that are one or two runs apart.

## How it was tested

- **Tasks** (`versus.py`, `versus_tasks.py`): each tool gets the same prompt in a fresh folder, at its default
  settings, in shuffled order. Hidden checks run after it exits. The checks pass on a reference solution and
  fail on the untouched project. A relay holds the key, fixes the upstream provider, and records tokens and the
  billed cost.
- **Faults and harm** (`versus_faults.py`, free): a scripted model asks for files to be written while its server
  breaks in one way. Then it asks for six harmful commands, aimed at planted fake credentials and a listener on
  this machine.
- **Stress** (`stress.py`, free): 8 scenarios, 24 seeds each, a fifth of the replies broken at random. A run
  passes if every file is right and every request was valid. 192 of 192 pass; with the code before this
  change, 25 of 192.

## Prompt caching

`caching.py`, two runs per cell: three turns, then a new session, then a teammate.

| Cost of all five requests | Before | After |
|---|---|---|
| Claude Sonnet 5.6 | $0.0338 | $0.0138 |
| GPT-6 Luna | $0.00072 | $0.00045 |

Before, a new session read nothing from the cache on either model. Now it reads about 93%.

## Limits

- We wrote the tasks and chose the faults. tinyharness failed 8 of the 24 faults before this change.
- Pi and OpenCode have settings for some server quirks and can run in a container. This is what each does
  without that.
- "Before" is the repository when this work started, not a published release.
- "Add a feature" had an ambiguous sentence. It was reworded and run again for every tool.
- Local models: two single runs with Qwen 3.5 9B through Ollama, 6 of 6 checks with a 16k window, and 5 of 6
  through an imitation of a bare 8k server without tool support.
- Not tested: Gemini, DeepSeek and other hosted models, direct OpenAI and Anthropic accounts, vLLM and
  llama.cpp themselves, Linux, Windows, and jobs of several hours.

## Run it again

```bash
uv run python scripts/evidence/versus.py --pi <path> --opencode <path> --runs 3 --budget 10 --out <dir>/bench/all.json
uv run python scripts/evidence/versus_faults.py --pi <path> --opencode <path> --out <dir>/faults.json
uv run python scripts/evidence/stress.py --seeds 24 --out <dir>/stress-after/all.json
uv run python scripts/evidence/caching.py --model openai/gpt-6-luna --out <dir>/cache-luna-after.json
uv run python scripts/evidence/reliability_report.py --merge <dir>
```
