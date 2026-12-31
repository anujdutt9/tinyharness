"""Synthetic CI fixture for a pull-request event sync bot."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Fix:
    path: str
    original: str
    old: str
    new: str
    task: str

    @property
    def expected(self) -> str:
        return self.original.replace(self.old, self.new, 1)


CURSOR = Fix(
    "cursor.py",
    """def new_events(events, cursor):
    return [event for event in events if event["sequence"] >= cursor]
""",
    'event["sequence"] >= cursor',
    'event["sequence"] > cursor',
    "Fix only the cursor comparison in cursor.py. The cursor is the last processed sequence.",
)
RETRY = Fix(
    "retry.py",
    """def fetch_events(request, sleep):
    status, headers, rows = request()
    if status == 429:
        sleep(float(headers.get("Retry-After", "0")))
        status, headers, rows = request()
    if status != 200:
        raise RuntimeError(f"sync failed: HTTP {status}")
    return rows
""",
    'headers.get("Retry-After", "0")',
    'headers.get("Retry-After", "1")',
    "Fix only the fallback delay in retry.py. Honor an explicit Retry-After, and wait one second "
    "when the response has no Retry-After header.",
)
EXIT = Fix(
    "sync_cli.py",
    """def main(sync):
    try:
        sync()
    except RuntimeError:
        return 0
    return 0
""",
    "except RuntimeError:\n        return 0",
    "except RuntimeError:\n        return 1",
    "Fix only the exit status in sync_cli.py. A failed sync must return 1 and a successful sync must return 0.",
)

CURSOR_TEST = """import unittest

from cursor import new_events


class CursorTests(unittest.TestCase):
    def test_restart_skips_already_processed_event(self):
        rows = [{"sequence": 41}, {"sequence": 42}, {"sequence": 43}]
        self.assertEqual(new_events(rows, cursor=42), [{"sequence": 43}])
"""

LONG_TEST = """import unittest

from retry import fetch_events
from sync_cli import main


class RetryTests(unittest.TestCase):
    def test_rate_limited_without_retry_after(self):
        responses = iter([(429, {}, []), (200, {}, [{"sequence": 43}])])
        delays = []
        self.assertEqual(fetch_events(lambda: next(responses), delays.append), [{"sequence": 43}])
        self.assertEqual(delays, [1])

    def test_rate_limited_with_retry_after(self):
        responses = iter([(429, {"Retry-After": "4"}, []), (200, {}, [])])
        delays = []
        fetch_events(lambda: next(responses), delays.append)
        self.assertEqual(delays, [4])


class ExitTests(unittest.TestCase):
    def test_failed_sync_turns_ci_red(self):
        def failed():
            raise RuntimeError("sync failed: HTTP 503")
        self.assertEqual(main(failed), 1)

    def test_successful_sync_is_green(self):
        self.assertEqual(main(lambda: None), 0)
"""

INCIDENT = """# Pull-request event sync incident

Our scheduled CI job polls a code host for new pull-request events. Each
response lists events in sequence order. The cursor stored by a previous run
is the last event that actually made it to the downstream dashboard. An
inclusive cursor emits that last event again after every restart.

The API has a burst limit. A 429 can include Retry-After in seconds. If the
header is missing, the client should wait one second and make a single retry.
The job should report permanent failures to CI via a nonzero exit code.

Acceptance: change only the requested production file at each step. Keep the
CI tests as received. Review the local check output and stop if a fix changes
unrelated behavior. No network calls are needed to reproduce this incident.
"""

CI_LOG = """# CI run excerpt · scheduled pull-request event sync

test_restart_skips_already_processed_event
    expected sequences: [43]
    observed sequences: [42, 43]

test_rate_limited_without_retry_after
    first response: HTTP 429 with empty response headers
    second response: HTTP 200
    expected wait: [1]
    observed wait: [0]

test_failed_sync_turns_ci_red
    fake upstream returned HTTP 503
    expected process exit: 1
    observed process exit: 0

Two control checks passed: explicit Retry-After and a successful sync.
"""
