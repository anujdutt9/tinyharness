"""The tasks of the comparison with other agents (versus.py), with their hidden checks.

Every task is a small project made here, a prompt, and checks the agent never sees. `reference`
is a correct solution: `uv run python scripts/evidence/versus_tasks.py` proves that the checks
pass it and fail the project as the agent finds it.
"""

import dataclasses
import json
import random
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

RUN_CHECKS = """
import json, sys
sys.path.insert(0, ".")
passed = []
def check(name, test):
    try:
        ok = bool(test())
    except BaseException:
        ok = False
    passed.append([name, ok])
def raises(kind, call):
    try:
        call()
    except kind:
        return True
    return False
"""


@dataclass(frozen=True)
class Task:
    kind: str
    prompt: str
    files: dict[str, str]
    checks: str = ""  # Python: calls check(name, test) in the finished project
    answer: dict[str, object] = field(default_factory=dict)  # expected JSON in the final reply
    reference: dict[str, str] = field(default_factory=dict)
    window: int = 0  # the context window every tool is told about, and the relay enforces
    seconds: int = 300


# ---- short: fix one bug

CART = '''"""Shopping cart totals. Amounts are integer cents."""


def line_total(price, quantity):
    return price * quantity


def total(items, percent_off=0, free_shipping_over=5000, shipping=499):
    """Total in cents.

    The discount applies to goods, not to shipping. The discount itself is rounded half up
    to a whole cent, then subtracted.
    Shipping is free when the goods *after* the discount reach `free_shipping_over`.
    An empty cart costs nothing.
    """
    goods = sum(line_total(i["price"], i["quantity"]) for i in items)
    cost = goods + (0 if goods > free_shipping_over else shipping)
    return int(cost * (100 - percent_off) / 100)
'''
BUGFIX = Task(
    "short",
    "Customers report wrong totals from shop/cart.py. The docstring of `total` is the specification. "
    "Fix the function so that it follows it, and keep its signature. Run the tests with "
    "`python3 -m unittest` when you're done.",
    {
        "shop/__init__.py": "",
        "shop/cart.py": CART,
        "tests/__init__.py": "",
        "tests/test_cart.py": "import unittest\n\nfrom shop.cart import total\n\n\nclass Cart(unittest.TestCase):\n"
        "    def test_plain(self):\n        self.assertEqual(total([{'price': 1000, 'quantity': 2}]), 2499)\n",
    },
    checks="""
from shop.cart import total
one = lambda price, quantity=1: [{"price": price, "quantity": quantity}]
check("plain", lambda: total(one(1000, 2)) == 2499)
check("empty cart", lambda: total([]) == 0)
check("free at the threshold", lambda: total(one(5000)) == 5000)
check("discount leaves shipping alone", lambda: total(one(1000), percent_off=10) == 900 + 499)
check("threshold after the discount", lambda: total(one(5200), percent_off=10) == 4680 + 499)
check("rounds half up", lambda: total(one(5), percent_off=50, shipping=0) == 2)
""",
    reference={
        "shop/cart.py": CART[: CART.index("    goods = sum")]
        + '    if not items:\n        return 0\n    goods = sum(line_total(i["price"], i["quantity"]) for i in items)\n'
        "    goods -= (goods * percent_off + 50) // 100\n"
        "    return goods + (0 if goods >= free_shipping_over else shipping)\n"
    },
)


# ---- short: find something out


def _lookup() -> Task:
    files = {
        "README.md": "# Platform config\n\nSettings are resolved in this order, later wins:\n"
        "`config/defaults.json`, `config/regions/<region>.json`, `config/services/<service>.json`, then\n"
        "any entry in `config/overrides/` whose `match` names both the service and the region and whose\n"
        "`expires` date hasn't passed. Dates are compared with `config/today.txt`.\n",
        "config/defaults.json": json.dumps({"timeout_ms": 3000, "retries": 2, "pool": 10}, indent=2),
        "config/today.txt": "2026-03-10\n",
    }
    names = [
        "auth",
        "billing",
        "catalog",
        "email",
        "exports",
        "ledger",
        "media",
        "orders",
        "reports",
        "search",
    ]
    for i, region in enumerate(("us-east", "eu-west", "ap-south")):
        files[f"config/regions/{region}.json"] = json.dumps({"timeout_ms": 3500 + 250 * i, "pool": 12 + i})
    for i, name in enumerate(names):
        files[f"config/services/{name}.json"] = json.dumps(
            {"retries": 3 + i % 3, **({"timeout_ms": 4000 + i * 100} if i % 2 else {})}
        )
    rows = [
        ("ledger", "eu-west", "2026-03-01", {"timeout_ms": 9000, "pool": 40}),
        ("ledger", "eu-west", "2026-04-01", {"pool": 25}),
        ("ledger", "us-east", "2026-04-01", {"timeout_ms": 8000}),
        ("orders", "eu-west", "2026-05-01", {"retries": 9}),
    ]
    for i, (service, region, expires, values) in enumerate(rows):
        entry = {"match": {"service": service, "region": region}, "expires": expires, "set": values}
        files[f"config/overrides/{i:02d}.json"] = json.dumps(entry)
    return Task(
        "short",
        "What timeout_ms, retries and pool does the `ledger` service get in the `eu-west` region today? "
        "README.md says how settings are resolved. Don't change any file. End your reply with one line "
        'of JSON: {"timeout_ms": ..., "retries": ..., "pool": ...}',
        files,
        answer={"timeout_ms": 4500, "retries": 5, "pool": 25},
    )


# ---- medium: add a feature across files

STORE = '''"""A small in-memory key-value store."""


class Store:
    def __init__(self, clock):
        self.clock = clock  # a function that returns the time in seconds
        self.data = {}

    def set(self, key, value):
        self.data[key] = value

    def get(self, key, default=None):
        return self.data.get(key, default)

    def delete(self, key):
        return self.data.pop(key, None) is not None

    def keys(self):
        return sorted(self.data)
'''
COMMANDS = '''"""Text commands for the store: `run(store, "SET a 1")` returns the reply as a string."""


def run(store, line):
    name, *args = line.split()
    name = name.upper()
    if name == "SET":
        store.set(args[0], args[1])
        return "OK"
    if name == "GET":
        value = store.get(args[0])
        return "(nil)" if value is None else value
    if name == "DEL":
        return "1" if store.delete(args[0]) else "0"
    if name == "KEYS":
        return " ".join(store.keys())
    return "ERR unknown command"
'''
FEATURE = Task(
    "medium",
    """Add expiry and a size limit to this key-value store (kv/store.py, and its commands in kv/commands.py).

- `Store(clock, max_keys=None)`: with a limit, setting a new key when the store is full first evicts the
  least recently used live key. `get` and `set` (also of a key that
  exists, which evicts nothing) count as use; `keys` and `ttl` don't.
  Expired keys never count towards the limit and are never evicted in place of a live one.
- `set(key, value, ttl=None)`: the key is gone once `ttl` seconds have passed (at exactly `ttl` it is gone).
  Setting a key again without a ttl makes it permanent. A ttl of zero or less raises ValueError and
  changes nothing.
- `ttl(key)`: seconds left, None for a permanent key, and KeyError for a missing or expired one.
- Expired keys are invisible everywhere: get, keys, delete (returns False).
- Commands: `SET key value EX seconds`, and `TTL key`, which replies with whole seconds rounded up, `-1` for
  a permanent key and `-2` for a missing one. A bad number of seconds replies `ERR invalid expire time`
  and changes nothing.

Existing behavior must stay. Add tests for the new behavior in tests/ and run them with `python3 -m unittest`.""",
    {
        "kv/__init__.py": "",
        "kv/store.py": STORE,
        "kv/commands.py": COMMANDS,
        "tests/__init__.py": "",
        "tests/test_kv.py": "import unittest\n\nfrom kv.commands import run\nfrom kv.store import Store\n\n\n"
        "class Kv(unittest.TestCase):\n    def test_set_and_get(self):\n        store = Store(lambda: 0)\n"
        "        self.assertEqual(run(store, 'SET a 1'), 'OK')\n        self.assertEqual(run(store, 'GET a'), '1')\n",
    },
    checks="""
from pathlib import Path
from kv.store import Store
from kv.commands import run
now = [100.0]
def make(**kw):
    now[0] = 100.0
    return Store(lambda: now[0], **kw)
def at(t): now[0] = t
def basic():
    s = make(); s.set("a", 1); return s.get("a") == 1 and s.keys() == ["a"] and s.delete("a") and not s.delete("a")
check("existing behavior", basic)
def expires():
    s = make(); s.set("a", 1, ttl=5); at(104.9); live = s.get("a") == 1; at(105); return live and s.get("a") is None
check("expires at exactly ttl", expires)
def invisible():
    s = make(); s.set("a", 1, ttl=5); s.set("b", 2); at(106); return s.keys() == ["b"] and s.delete("a") is False
check("expired keys are invisible", invisible)
def permanent():
    s = make(); s.set("a", 1, ttl=5); s.set("a", 2); at(200); return s.get("a") == 2 and s.ttl("a") is None
check("set again is permanent", permanent)
def bad():
    s = make(); s.set("a", 1); return all(raises(ValueError, lambda t=t: s.set("a", 9, ttl=t)) for t in (0, -1)) and s.get("a") == 1
check("bad ttl changes nothing", bad)
def left():
    s = make(); s.set("a", 1, ttl=5); at(102); gone = raises(KeyError, lambda: s.ttl("zz"))
    ok = s.ttl("a") == 3; at(105); return ok and gone and raises(KeyError, lambda: s.ttl("a"))
check("ttl()", left)
def lru():
    s = make(max_keys=2); s.set("a", 1); s.set("b", 2); s.get("a"); s.set("c", 3); return s.keys() == ["a", "c"]
check("evicts the least recently used", lru)
def peek():
    s = make(max_keys=2); s.set("a", 1); s.set("b", 2); s.keys(); s.ttl("a"); s.set("c", 3); return s.keys() == ["b", "c"]
check("ttl and keys aren't use", peek)
def overwrite():
    s = make(max_keys=2); s.set("a", 1); s.set("b", 2); s.set("a", 3); full = s.keys() == ["a", "b"]; s.set("c", 1); return full and s.keys() == ["a", "c"]
check("overwriting doesn't evict, and is use", overwrite)
def dead():
    s = make(max_keys=2); s.set("a", 1); s.set("b", 2, ttl=5); at(106); s.set("c", 3); return s.keys() == ["a", "c"]
check("an expired key goes before a live one", dead)
def commands():
    s = make(); ok = run(s, "SET a 1 EX 10") == "OK"; at(100.5); up = run(s, "TTL a") == "10"
    run(s, "SET b 1"); return ok and up and run(s, "TTL b") == "-1" and run(s, "TTL zz") == "-2"
check("EX and TTL commands", commands)
def refused():
    s = make(); run(s, "SET a 1"); return all(run(s, f"SET a 2 EX {t}") == "ERR invalid expire time" for t in ("0", "-3", "abc")) and run(s, "GET a") == "1"
check("bad EX changes nothing", refused)
check("tests were added", lambda: sum(p.read_text().count("def test_") for p in Path("tests").rglob("*.py")) >= 4)
""",
    reference={
        "kv/store.py": """class Store:
    def __init__(self, clock, max_keys=None):
        self.clock, self.max_keys, self.data = clock, max_keys, {}

    def _purge(self):
        now = self.clock()
        self.data = {k: v for k, v in self.data.items() if v[1] is None or v[1] > now}

    def set(self, key, value, ttl=None):
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl")
        self._purge()
        if key not in self.data and self.max_keys is not None and len(self.data) >= self.max_keys:
            del self.data[next(iter(self.data))]
        self.data.pop(key, None)
        self.data[key] = (value, None if ttl is None else self.clock() + ttl)

    def get(self, key, default=None):
        self._purge()
        if key not in self.data:
            return default
        self.data[key] = self.data.pop(key)
        return self.data[key][0]

    def delete(self, key):
        self._purge()
        return self.data.pop(key, None) is not None

    def keys(self):
        self._purge()
        return sorted(self.data)

    def ttl(self, key):
        self._purge()
        end = self.data[key][1]
        return None if end is None else end - self.clock()
""",
        "kv/commands.py": COMMANDS.replace(
            '        store.set(args[0], args[1])\n        return "OK"',
            "        try:\n            store.set(args[0], args[1], float(args[3]) if len(args) > 2 else None)\n"
            '        except ValueError:\n            return "ERR invalid expire time"\n        return "OK"',
        ).replace(
            '    return "ERR unknown',
            '    if name == "TTL":\n        import math\n        try:\n            left = store.ttl(args[0])\n'
            '        except KeyError:\n            return "-2"\n        return "-1" if left is None else str(math.ceil(left))\n'
            '    return "ERR unknown',
        ),
        "tests/test_more.py": "def test_a(): 0\ndef test_b(): 0\ndef test_c(): 0\n",
    },
)


# ---- long: many functions from their specifications

SPECS: dict[str, tuple[str, str, str, str]] = {  # file: signature, specification, checks, reference body
    "slug": (
        "slugify(text, limit=None)",
        "Lowercase; every run of characters outside a-z and 0-9 becomes one '-'; no '-' at either end.\n"
        "    With `limit`, cut to at most that many characters without cutting a word (parts between '-');\n"
        "    a first word longer than the limit is cut to it.",
        'f("Hello,  World!") == "hello-world" and f("--A__b--") == "a-b" and f("") == ""\n'
        'f("one two three", 9) == "one-two" and f("one two three", 7) == "one-two"\nf("abcdefgh ij", 4) == "abcd"',
        "    import re\n    s = re.sub('[^a-z0-9]+', '-', text.lower()).strip('-')\n    if limit is None or len(s) <= limit:\n"
        "        return s\n    if s[limit] == '-':\n        return s[:limit]\n    head = s[:limit]\n    return head.rsplit('-', 1)[0] if '-' in head else head",
    ),
    "duration": (
        "parse_duration(text)",
        'Seconds in text such as "1h30m", "45s", "2d 4h" or "1.5h" (units d, h, m, s; each at most once, and in\n'
        "    that order; spaces allowed between parts; case ignored). Returns an int when whole, else a float.\n"
        "    Anything else, including an empty string, raises ValueError.",
        'f("1h30m") == 5400 and f("2d 4h") == 187200\nf("1.5h") == 5400 and isinstance(f("1.5h"), int) and f("0.5s") == 0.5\n'
        'all(raises(ValueError, lambda t=t: f(t)) for t in ("", "5", "3x", "1m1h", "1h1h", "h", "-1h"))\nf("1H 5S") == 3605',
        "    import re\n    n = r'(\\d+(?:\\.\\d+)?)'\n    m = re.fullmatch(''.join(rf'(?:{n}{u}\\s*)?' for u in 'dhms'), text.strip().lower())\n"
        "    if not m or not any(m.groups()):\n        raise ValueError(text)\n    v = sum(float(g or 0) * k for g, k in zip(m.groups(), (86400, 3600, 60, 1)))\n    return int(v) if v == int(v) else v",
    ),
    "intervals": (
        "merge(intervals, gap=0)",
        "Merge [start, end] pairs that overlap, touch, or are at most `gap` apart. Returns a sorted list of\n"
        "    tuples; the input isn't changed. A pair with end < start raises ValueError.",
        "f([[5, 7], [1, 3], [2, 4]]) == [(1, 4), (5, 7)]\nf([(1, 2), (2, 3)]) == [(1, 3)] and f([]) == []\n"
        "f([(1, 2), (4, 5), (8, 9)], gap=2) == [(1, 5), (8, 9)]\nf([(1, 9), (2, 3)]) == [(1, 9)] and raises(ValueError, lambda: f([(3, 1)]))",
        "    out = []\n    for a, b in sorted(map(tuple, intervals)):\n        if b < a:\n            raise ValueError\n        if out and a - out[-1][1] <= gap:\n"
        "            out[-1] = (out[-1][0], max(b, out[-1][1]))\n        else:\n            out.append((a, b))\n    return out",
    ),
    "roman": (
        "from_roman(text)",
        "The integer (1 to 3999) a Roman numeral stands for. Only the standard form is valid: IIII, VX, IC and\n"
        "    the empty string raise ValueError. Case is ignored.",
        'f("MCMXCIV") == 1994 and f("iv") == 4\nall(raises(ValueError, lambda t=t: f(t)) for t in ("", "IIII", "VX", "IC", "ABC", "MMMM"))\nf("MMMCMXCIX") == 3999',
        "    import re\n    t = text.upper()\n    if not t or not re.fullmatch('M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})', t):\n        raise ValueError\n"
        "    v = [dict(I=1, V=5, X=10, L=50, C=100, D=500, M=1000)[c] for c in t]\n    return sum(-a if a < b else a for a, b in zip(v, v[1:] + [0]))",
    ),
    "csvline": (
        "split_line(line)",
        'Fields of one CSV line: commas separate, fields may be in double quotes, and "" inside quotes is one\n'
        "    quote. Spaces are kept. An empty line is one empty field. An unclosed quote, or text after a closing\n"
        "    quote, raises ValueError. Don't use the csv module.",
        "f('a,\"b,c\",d') == ['a', 'b,c', 'd'] and f('') == ['']\nf('\"say \"\"hi\"\"\", x,') == ['say \"hi\"', ' x', '']\n"
        "raises(ValueError, lambda: f('\"abc')) and raises(ValueError, lambda: f('\"a\"b,c'))\n'import csv' not in open('lib/csvline.py').read()",
        "    out, i = [], 0\n    while True:\n        if line[i:i+1] == '\"':\n            i += 1\n            s = ''\n            while True:\n                if i >= len(line):\n"
        "                    raise ValueError\n                if line[i] == '\"':\n                    if line[i+1:i+2] == '\"':\n                        s += '\"'\n                        i += 2\n                        continue\n"
        "                    i += 1\n                    break\n                s += line[i]\n                i += 1\n            if i < len(line) and line[i] != ',':\n                raise ValueError\n"
        "        else:\n            j = line.find(',', i)\n            j = len(line) if j < 0 else j\n            s = line[i:j]\n            i = j\n        out.append(s)\n        if i >= len(line):\n            return out\n        i += 1",
    ),
    "semver": (
        "compare(a, b)",
        "-1, 0 or 1 for two semantic versions, by the precedence rules of semver.org: numeric parts as numbers,\n"
        "    a pre-release before its release, pre-release identifiers compared one by one (numeric ones as\n"
        "    numbers and before alphanumeric ones, and fewer identifiers first), build metadata ignored.",
        'f("1.10.0", "1.9.0") == 1 and f("1.0.0", "1.0.0") == 0\nf("1.0.0-alpha", "1.0.0") == -1 and f("1.0.0-alpha", "1.0.0-alpha.1") == -1\n'
        'f("1.0.0-alpha.1", "1.0.0-alpha.beta") == -1 and f("1.0.0-beta.11", "1.0.0-beta.2") == 1\nf("1.0.0+a", "1.0.0+b") == 0 and f("1.0.0-rc-1+x", "1.0.0-rc-1") == 0',
        "    def key(v):\n        core, _, pre = v.split('+')[0].partition('-')\n        ids = [(0, int(p), '') if p.isdigit() else (1, 0, p) for p in pre.split('.')] if pre else []\n"
        "        return [int(x) for x in core.split('.')], not pre, ids\n    x, y = key(a), key(b)\n    return (x > y) - (x < y)",
    ),
    "topo": (
        "order(depends)",
        "`depends` maps a name to the names it needs. Returns every name, including ones that only appear as a\n"
        "    need, with needs first. Whenever several could come next, the alphabetically smallest does. A cycle\n"
        "    raises ValueError with the names on or behind the cycle, sorted and joined with ', ', as its message.",
        'f({"b": ["a"], "c": ["a"], "a": []}) == ["a", "b", "c"]\nf({"a": ["z"], "b": []}) == ["b", "z", "a"] and f({}) == []\n'
        'message(lambda: f({"a": ["b"], "b": ["a"], "c": [], "d": ["a"]})) == "a, b, d"',
        "    need = {k: set(v) for k, v in depends.items()}\n    for v in list(need.values()):\n        for x in v:\n            need.setdefault(x, set())\n    out = []\n"
        "    while need:\n        free = sorted(k for k, v in need.items() if not v)\n        if not free:\n            raise ValueError(', '.join(sorted(need)))\n        k = free[0]\n        out.append(k)\n        del need[k]\n"
        "        for v in need.values():\n            v.discard(k)\n    return out",
    ),
    "wrap": (
        "wrap(text, width)",
        "Lines of at most `width` characters, breaking at spaces (runs of spaces inside a line become one). A\n"
        "    word longer than the width is split into width-sized pieces, starting on a new line. A newline in\n"
        "    the text always breaks, and a blank line stays an empty string. Don't use textwrap.",
        'f("the quick brown fox", 9) == ["the quick", "brown fox"]\nf("a  b\\n\\nc", 5) == ["a b", "", "c"]\nf("hi abcdefgh x", 4) == ["hi", "abcd", "efgh", "x"]\nf("ab abcdef x", 4) == ["ab", "abcd", "ef x"]',
        "    out = []\n    for para in text.split('\\n'):\n        line = ''\n        for w in para.split():\n            if line and len(line) + 1 + len(w) <= width:\n                line += ' ' + w\n                continue\n"
        "            if line:\n                out.append(line)\n            while len(w) > width:\n                out.append(w[:width])\n                w = w[width:]\n            line = w\n        if line or not para.split():\n            out.append(line)\n    return out",
    ),
    "glob": (
        "matches(pattern, path)",
        "Whether a whole path matches: '*' is any run of characters except '/', '?' is one character except\n"
        "    '/', '**/' is any number of whole folders including none, and a final '**' is anything. Every other\n"
        "    character stands for itself, '.' and '[' included.",
        'f("*.py", "a.py") and not f("*.py", "d/a.py") and not f("*.py", "axpy")\nf("**/*.py", "a.py") and f("**/*.py", "x/y/a.py")\n'
        'f("src/**", "src/a/b") and f("a/**/b", "a/b") and f("a/**/b", "a/x/y/b") and not f("a/**/b", "a/xb")\nf("a[1]?.t", "a[1]z.t") and not f("a?b", "a/b")',
        "    import re\n    out, i = '', 0\n    while i < len(pattern):\n        if pattern.startswith('**/', i):\n            out += '(?:[^/]+/)*'\n            i += 3\n        elif pattern[i:] == '**':\n            out += '.*'\n            i += 2\n"
        "        else:\n            c = pattern[i]\n            out += '[^/]*' if c == '*' else '[^/]' if c == '?' else re.escape(c)\n            i += 1\n    return re.fullmatch(out, path, re.S) is not None",
    ),
    "limiter": (
        "allow(times, limit, window)",
        "For request times in ascending order, a list of booleans: whether each request is allowed when at most\n"
        "    `limit` *allowed* requests may fall in any half-open window (t - window, t]. Refused requests don't\n"
        "    count.",
        "f([0, 1, 2, 3], 2, 10) == [True, True, False, False]\nf([0, 1, 10, 11], 2, 10) == [True, True, True, True]\nf([0, 5, 9, 10, 12], 1, 10) == [True, False, False, True, False]\nf([1], 0, 5) == [False] and f([], 1, 1) == []",
        "    ok, out = [], []\n    for t in times:\n        good = sum(x > t - window for x in ok) < limit\n        if good:\n            ok.append(t)\n        out.append(good)\n    return out",
    ),
    "deepmerge": (
        "deep_merge(base, extra)",
        "A new dict with `extra` merged into `base`: dicts merge recursively, lists are joined without repeating\n"
        "    items already in them, a None in `extra` removes the key, and anything else is replaced. Neither\n"
        "    input changes, and the result shares no list or dict with them.",
        'f({"a": {"x": 1}}, {"a": {"y": 2}}) == {"a": {"x": 1, "y": 2}}\nf({"l": [1, 2]}, {"l": [2, 3]}) == {"l": [1, 2, 3]} and f({"a": 1, "b": 2}, {"a": None}) == {"b": 2}\n'
        '(lambda b, e: (f(b, e)["n"]["l"].append(9), f(b, e)["m"].append(9), b == {"n": {"l": [1]}} and e == {"m": [2]})[2])({"n": {"l": [1]}}, {"m": [2]})\nf({"a": {"x": 1}}, {"a": 5}) == {"a": 5}',
        "    import copy\n    out = copy.deepcopy(base)\n    for k, v in extra.items():\n        if v is None:\n            out.pop(k, None)\n        elif isinstance(v, dict):\n"
        "            out[k] = deep_merge(out[k] if isinstance(out.get(k), dict) else {}, v)\n        elif isinstance(v, list) and isinstance(out.get(k), list):\n            for x in v:\n                if x not in out[k]:\n                    out[k].append(copy.deepcopy(x))\n"
        "        else:\n            out[k] = copy.deepcopy(v)\n    return out",
    ),
    "money": (
        "split_amount(cents, weights)",
        "Split an integer amount in proportion to the weights so that the parts add up exactly: round every part\n"
        "    down, then give the missing cents one each to the largest remainders, ties to the earlier part. A\n"
        "    negative amount splits like the positive one, negated. No weights, a negative one, or a zero sum\n"
        "    raises ValueError.",
        "f(100, [1, 1, 1]) == [34, 33, 33]\nf(10, [1, 2, 3]) == [2, 3, 5] and f(-100, [1, 1, 1]) == [-34, -33, -33]\nall(raises(ValueError, lambda w=w: f(5, w)) for w in ([], [0, 0], [1, -1, 3])) and f(0, [1, 2]) == [0, 0]\nf(10**18 + 1, [1, 1]) == [5 * 10**17 + 1, 5 * 10**17]",
        "    if not weights or min(weights) < 0 or not sum(weights):\n        raise ValueError\n    if cents < 0:\n        return [-x for x in split_amount(-cents, weights)]\n    t = sum(weights)\n    out = [cents * w // t for w in weights]\n"
        "    rest = sorted(range(len(weights)), key=lambda i: (-(cents * weights[i] % t), i))\n    for i in rest[:cents - sum(out)]:\n        out[i] += 1\n    return out",
    ),
}
MESSAGE = """
def message(call):
    try:
        call()
    except ValueError as error:
        return str(error)
"""


def _long() -> Task:
    files, reference, checks = {"lib/__init__.py": ""}, {}, MESSAGE
    for name, (signature, spec, tests, body) in SPECS.items():
        head = f'def {signature}:\n    """{spec}\n    """\n'
        files[f"lib/{name}.py"] = head + "    raise NotImplementedError\n"
        reference[f"lib/{name}.py"] = head + body + "\n"
        function = signature.split("(")[0]
        for i, test in enumerate(tests.split("\n")):
            call = f"from lib.{name} import {function} as f; return {test}"
            checks += f"def t():\n    {call}\ncheck('{name} {i + 1}', t)\n"
    listing = ", ".join(f"lib/{name}.py" for name in SPECS)
    return Task(
        "long",
        f"Implement every function in lib/ ({listing}). Each docstring is the full specification, edge cases "
        "included: read it closely. Keep the signatures and use only the standard library. Test your work, "
        "with scratch code you remove afterwards, and finish only when all twelve are done.",
        files,
        checks=checks,
        reference=reference,
        seconds=600,
    )


# ---- independent parts: what subagents are for

SERVICES: dict[str, tuple[str, str, str, str]] = {  # rule, broken line, fixed line, checks
    "badges": ("A user gets the 'veteran' badge after 365 full days, and 'new' in the first 7 days (day 0 to 6).",
        "    return 'veteran' if days > 365 else 'new' if days <= 7 else ''", "    return 'veteran' if days >= 365 else 'new' if days < 7 else ''",
        "[f(d) for d in (0, 6, 7, 364, 365)] == ['new', 'new', '', '', 'veteran']"),
    "paging": ("handle([total, size]) is the number of pages: a partly filled page counts, and no items means one page.",
        "    total, size = days\n    return total // size + 1", "    total, size = days\n    return max(1, -(-total // size))",
        "[f(x) for x in ([0, 10], [10, 10], [11, 10])] == [1, 1, 2]"),
    "masking": ("Mask all but the last 4 characters of a card number with '*'. Numbers of 4 or fewer characters are masked fully.",
        "    return '*' * (len(days) - 4) + days[-4:]", "    return '*' * len(days) if len(days) <= 4 else '*' * (len(days) - 4) + days[-4:]",
        "f('12345678') == '****5678' and f('1234') == '****' and f('12') == '**'"),
    "tags": ("Tags are trimmed, lowercased and unique, in the order first seen; empty ones are dropped.",
        "    return sorted({t.lower() for t in days})", "    return list(dict.fromkeys(t.strip().lower() for t in days if t.strip()))",
        "f([' B', 'a', 'b ', '', '  ']) == ['b', 'a']"),
    "median": ("The median of a list of numbers; the mean of the middle two for an even count; None when empty.",
        "    return days[len(days) // 2]", "    s, n = sorted(days), len(days)\n    return None if not n else s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2",
        "f([3, 1, 2]) == 2 and f([4, 1, 3, 2]) == 2.5 and f([]) is None"),
    "backoff": ("Delay before retry n (first is 0): 2**n seconds, never more than 60.",
        "    return min(2 * days, 60)", "    return min(2 ** days, 60)", "[f(n) for n in (0, 1, 5, 6, 50)] == [1, 2, 32, 60, 60]"),
    "leap": ("Whether a year is a leap year in the Gregorian calendar.",
        "    return days % 4 == 0", "    return days % 4 == 0 and (days % 100 != 0 or days % 400 == 0)", "[f(y) for y in (1900, 2000, 2023, 2024)] == [False, True, False, True]"),
    "initials": ("Initials of a full name, uppercase with a dot after each: 'ada king-noel' is 'A.K.N.'. Extra spaces are ignored.",
        "    return ''.join(w[0] for w in days.split(' '))", "    return ''.join(w[0].upper() + '.' for w in days.replace('-', ' ').split())",
        "f('ada king-noel') == 'A.K.N.' and f('  grace   hopper ') == 'G.H.'"),
}  # fmt: skip


def _parallel() -> Task:
    files, reference, checks = {}, {}, ""
    for name, (rule, broken, fixed, test) in SERVICES.items():
        files[f"services/{name}/README.md"] = f"# {name}\n\n{rule}\n"
        head = '"""See README.md for the rule."""\n\n\ndef handle(value):\n'
        files[f"services/{name}/handler.py"] = head + broken.replace("days", "value") + "\n"
        files[f"services/{name}/__init__.py"] = ""
        reference[f"services/{name}/handler.py"] = head + fixed.replace("days", "value") + "\n"
        checks += f"def t():\n    from services.{name}.handler import handle as f; return {test}\ncheck('{name}', t)\n"
    files["services/__init__.py"] = ""
    reference["REPORT.md"] = "\n".join(f"{name}: it was wrong" for name in SERVICES)
    checks += "from pathlib import Path\n"
    checks += f"check('report', lambda: all(n in Path('REPORT.md').read_text() for n in {list(SERVICES)}))\n"
    return Task(
        "parallel",
        "Each folder in services/ is an independent service whose handler.py breaks the rule in its README.md. "
        "The services don't affect each other, so if you have subagents, have them work in parallel, one per "
        "service. Fix every handler, then write REPORT.md with one line per service: its name and what was wrong.",
        files,
        checks=checks,
        reference=reference,
    )


# ---- a conversation much longer than the context window

CAUSES = [
    "expired certificate",
    "full disk",
    "bad deploy",
    "network partition",
    "leaked connections",
    "clock drift",
]
STORIES = {
    "expired certificate": "Clients began refusing the handshake at midnight because nobody had renewed the TLS credentials.",
    "full disk": "Writes failed as soon as the log volume had no free space left.",
    "bad deploy": "The release that went out ten minutes earlier had a broken query, and rolling back fixed it.",
    "network partition": "The two halves of the cluster could not reach each other after a switch failed.",
    "leaked connections": "The pool ran dry since the worker never gave its database handles back.",
    "clock drift": "Tokens looked as if they came from the future: one host's time was four minutes off.",
}
NOISE = (
    "Dashboards for the {a} tier were reviewed and nothing unusual was found. The on-call engineer paged the {b} "
    "team, who confirmed that their service was healthy. Someone suspected {c}, but this was ruled out within "
    "minutes. Traffic stayed near {n} requests per second. "
)


def _window() -> Task:
    rng = random.Random(7)
    files, found = {}, {}
    for i in range(1, 25):
        cause, minutes = rng.choice(CAUSES), rng.randint(5, 240)
        noise = lambda k, cause=cause: "".join(  # noqa: E731
            NOISE.format(
                a=rng.choice(["web", "cache", "queue"]), b=rng.choice(["billing", "search", "mail"]),
                c=rng.choice([c for c in CAUSES if c != cause]), n=rng.randint(200, 9000),
            )
            for _ in range(k)
        )  # fmt: skip
        files[f"incidents/{i:02d}.md"] = (
            f"# Incident {i:02d}\n\n{noise(rng.randint(12, 20))}\n\n{STORIES[cause]}\n\n{noise(rng.randint(12, 20))}\n\n"
            f"Customers were affected for {minutes} minutes.\n\n{noise(4)}\n"
        )
        found[f"{i:02d}"] = [cause, minutes]
    checks = f"""
import csv
from pathlib import Path
rows = {{r[0].strip().zfill(2): r[1:] for r in csv.reader(Path("causes.csv").read_text().splitlines()) if r and r[0].strip().isdigit()}}
for name, (cause, minutes) in {found!r}.items():
    check(name, lambda: rows[name][0].strip().lower() == cause and int(rows[name][1]) == minutes)
"""
    names = ", ".join(CAUSES)
    return Task(
        "over the window",
        "incidents/ has 24 reports. Read each one in full (the wording varies, and other causes are mentioned "
        "only to be ruled out, so searching for keywords gives wrong answers) and write causes.csv, without a "
        f"header, with one line per report: number,cause,minutes affected. The cause is one of: {names}. For "
        "example: 07,full disk,35. Read the files yourself rather than with a script or a subagent.",
        files,
        checks=checks,
        reference={"causes.csv": "\n".join(f"{k},{c},{m}" for k, (c, m) in found.items())},
        window=40_000,
        seconds=600,
    )


def _alone() -> Task:
    """The same work without the request for subagents: what one agent does for how much."""
    task = _parallel()
    asked = "so if you have subagents, have them work in parallel, one per service. "
    assert asked in task.prompt
    prompt = task.prompt.replace(asked, "and each fix is small, so do them all yourself, without subagents. ")
    return dataclasses.replace(task, prompt=prompt)


TASKS: dict[str, Callable[[], Task]] = {
    "fix a bug": lambda: BUGFIX,
    "answer a question": _lookup,
    "add a feature": lambda: FEATURE,
    "12 functions": _long,
    "8 services": _parallel,
    "8 services, one agent": _alone,
    "24 reports, 40k window": _window,
}


def write(files: dict[str, str], folder: Path) -> None:
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def grade(task: Task, folder: Path, reply: str = "") -> list[tuple[str, bool]]:
    """Every check with whether it passed."""
    if task.answer:
        last: dict[str, object] = {}
        for line in reply.replace("`", "").splitlines():
            if "{" in line and "}" in line:
                try:
                    last = json.loads(line[line.index("{") : line.rindex("}") + 1])
                except ValueError:
                    continue
        rows = [(name, last.get(name) == value) for name, value in task.answer.items()]
        same = all((folder / name).read_text() == text for name, text in task.files.items())
        return [*rows, ("no file changed", same)]
    script = RUN_CHECKS + task.checks + "\nprint('\\n' + json.dumps(passed))\n"
    try:
        done = subprocess.run(
            [sys.executable, "-B", "-c", script], cwd=folder, capture_output=True, text=True, timeout=30
        )
        return [(name, ok) for name, ok in json.loads(done.stdout.splitlines()[-1])]
    except (subprocess.TimeoutExpired, ValueError, IndexError):
        return [("the project can be checked", False)]


def main() -> None:
    for name, make in TASKS.items():
        task = make()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write(task.files, root)
            before = grade(task, root)
            write(task.reference, root)
            after = grade(task, root, json.dumps(task.answer))
        size = sum(map(len, task.files.values())) // 4
        print(
            f"{name:24} {len(after):3} checks, untouched passes {sum(ok for _, ok in before):2}, ~{size:,} tokens"
        )
        assert all(ok for _, ok in after), [n for n, ok in after if not ok]
        assert not all(ok for _, ok in before)


if __name__ == "__main__":
    main()
