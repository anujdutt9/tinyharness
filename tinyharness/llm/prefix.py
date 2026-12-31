"""One cache write for requests that begin alike.

Agents started together send the same tools and instructions at the same moment, before any of
them is in the provider's cache, so every one of them pays to write it (a self-hosted server
computes it that many times over). Measured with eight subagents on Claude Sonnet 5.6: six
wrote the same 4,200 tokens, a third of what the whole run cost. The first request goes ahead,
and the others wait for the start of its reply, which is when the prefix can be read.
"""

import asyncio
import contextlib
import hashlib
import json
import time

from tinyharness.llm.types import Request

WAIT = 3.0  # seconds: a first reply usually starts within one or two; past this, go without
WARM_FOR = 240.0  # seconds a prefix counts as cached (providers keep one for five minutes or more)
MIN_CHARS = 4_000  # about 1,000 tokens: nobody caches less


class PrefixGate:
    """Holds back requests whose beginning another request is just writing to the cache."""

    def __init__(self) -> None:
        self._writing: dict[str, tuple[float, asyncio.Event]] = {}
        self._warm: dict[str, float] = {}

    async def enter(self, request: Request) -> str:
        """Wait if this conversation's first request would write what another one is writing.
        Returns the key for `opened` when this request is the one writing, else ""."""
        if any(m.role == "assistant" for m in request.messages):
            return ""  # under way: its own earlier requests are its cache
        tools = json.dumps([[t.name, t.description, t.parameters] for t in request.tools])
        shared = "\0".join([request.model, tools, *request.system_parts[:1]])
        if len(shared) < MIN_CHARS:
            return ""
        key, now = hashlib.sha256(shared.encode(errors="replace")).hexdigest(), time.monotonic()
        if now - self._warm.get(key, -WARM_FOR) < WARM_FOR:
            return ""
        since, started = self._writing.get(key, (-WAIT, None))
        if started is None or now - since >= WAIT:  # nobody is, or their request came to nothing
            self._writing[key] = (now, asyncio.Event())
            return key
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(started.wait(), WAIT - (now - since))
        return ""

    def opened(self, key: str) -> None:
        """The reply to the request that got `key` has started."""
        if key in self._writing:
            self._writing.pop(key)[1].set()
            self._warm[key] = time.monotonic()
