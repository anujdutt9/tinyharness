# Shorter tool descriptions: tried and not kept

Measured 2026-12-30. Agent and Team repeat the list of agent types, and Agent, Team, Open and Job each explain
some things twice. Removing only the repeats saved 268 of about 4,860 tokens of instructions and tools (5%).
It was reverted, because GPT-6 Luna chose tools worse with the shorter text.

| First reply is the right call (GPT-6 Luna) | Full text | Trimmed |
|---|---|---|
| team, then compare | 50 of 50 | 50 of 50 |
| team on the web | 50 of 50 | 50 of 50 |
| team, shared facts | 144 of 150 | 223 of 250 |
| agent that only looks | 50 of 50 | 50 of 50 |
| agent that plans | 118 of 250 | 57 of 150 |
| no agent for a lookup | 232 of 250 | 130 of 150 |
| wait for a line | 50 of 50 | 50 of 50 |
| stop a job | 50 of 50 | 50 of 50 |
| offer a page | 40 of 40 | 40 of 40 |
| only a link | 40 of 40 | 40 of 40 |

The three cases with a difference were repeated until it was clear, so their run counts are higher. Each is worse
with the trimmed text (one-sided Fisher p between 0.01 and 0.05). Most misses are an extra search for a file before the
right call: not a wrong answer, but one more model call, which costs more than the tokens saved.

Claude Sonnet 5.6 made the right call 50 of 50 times with both. In whole tasks (`versus.py`: a bug, a question, a
feature, eight services) the trimmed text finished 16 of 16 on Sonnet and 32 of 32 on Luna, so those tasks alone
would not have shown the difference. Run `tool_choice.py` before changing a tool description.

[Results](tool-descriptions.json)

```bash
uv run python scripts/evidence/tool_choice.py --model openai/gpt-6-luna --runs 40
PYTHONPATH=<other tree> .venv/bin/python scripts/evidence/tool_choice.py --model openai/gpt-6-luna --runs 40
```

Not tested: other models, and trimming one description at a time with enough runs to say which edit did it.
