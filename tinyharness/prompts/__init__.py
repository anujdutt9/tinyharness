"""Prompt templates live next to this file as Markdown, so they can be read and
diffed on their own.

    load_prompt("system", model_name="Example Model", model_id="example-model", provider="Example")

Placeholders are `{name}` (lowercase identifiers only), so literal braces such as
JSON examples need no escaping. A missing variable is an error, which keeps an
unfilled `{placeholder}` from silently reaching the model.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from functools import cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent
AGENTS_DIR = PROMPTS_DIR / "agents"

# Keep tool-specific guidance beside the rest of the author-edited prompt.
# "+" requires all terms, "|" allows alternatives, and "!" checks that a tool is absent.
_TOOL_BLOCK = re.compile(r"<!-- tools: ([\w+|!]+) -->(.*?)<!-- /tools -->", re.S)
_PLACEHOLDER = re.compile(r"\{([a-z_][a-z0-9_]*)\}")


@cache
def _read(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def placeholders(name: str) -> set[str]:
    return set(_PLACEHOLDER.findall(_read(name)))


def load_prompt(name: str, *, enabled_tools: Collection[str] | None = None, **variables: object) -> str:
    """Read `prompts/<name>.md` and fill in its `{placeholders}`."""

    def applies(term: str) -> bool:
        if enabled_tools is None:
            return not term.startswith("!")
        if term.startswith("!"):
            return term[1:] not in enabled_tools
        return term in enabled_tools

    def include(match: re.Match[str]) -> str:
        options = match[1].split("|")
        return match[2] if any(all(applies(term) for term in option.split("+")) for option in options) else ""

    template = _TOOL_BLOCK.sub(include, _read(name))
    missing = placeholders(name) - variables.keys()
    if missing:
        raise KeyError(f"prompt {name!r} needs values for: {', '.join(sorted(missing))}")
    return _PLACEHOLDER.sub(lambda m: str(variables[m.group(1)]), template)
