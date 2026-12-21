"""Certificates by the exact bytes they are about.

Two layers: the store committed with the compiler (read-only at build time), and a
per-user cache that builds add to. A hit saves the formal checker's run, never the
solvers': every rewrite is still refuted by both solvers in the build that applies it.
"""

import json
import os
from pathlib import Path
import tempfile

SCHEMA = "pare.x86opt.certs.v1"
ROOT = Path(__file__).resolve().parents[2]
COMMITTED = ROOT / "certs/x86opt_certs.json"


def user_cache():
    return Path(os.getenv("PARE_CACHE", Path.home() / ".cache/pare")).expanduser() / "x86opt/certs.json"


def _load(path):
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return data.get("certs", {}) if data.get("schema") == SCHEMA else {}


class Store:
    def __init__(self, committed=COMMITTED, cache=None):
        self.cache_path = Path(cache) if cache is not None else user_cache()
        self.fixed = _load(committed) if committed else {}
        self.local = _load(self.cache_path)
        self.fresh = {}

    def get(self, key):
        return self.fixed.get(key) or self.fresh.get(key) or self.local.get(key)

    def put(self, key, record):
        self.fresh[key] = record

    def save(self):
        """Merge what this process learned into the cache. Another build may be doing the same."""
        if not self.fresh:
            return
        merged = _load(self.cache_path)
        merged.update(self.fresh)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=self.cache_path.parent, delete=False) as tmp:
            json.dump({"schema": SCHEMA, "certs": merged}, tmp, indent=1, sort_keys=True)
        os.replace(tmp.name, self.cache_path)
        self.local, self.fresh = merged, {}


_SHARED = {}


def shared():
    """The store for this process: every unit of a build reads the same two files."""
    key = (str(COMMITTED), str(user_cache()), os.getenv("PARE_X86OPT_COMMITTED", "1"))
    if key not in _SHARED:
        _SHARED[key] = Store(committed=COMMITTED if key[2] != "0" else None)
    return _SHARED[key]


class Memory:
    """A store for tests: nothing is read from or written to disk."""

    def __init__(self):
        self.certs = {}

    def get(self, key):
        return self.certs.get(key)

    def put(self, key, record):
        self.certs[key] = record

    def save(self):
        pass
