"""Answers that depend only on their question, kept on disk between builds.

A table is named by what it holds and by a salt: a digest of the source files (and tool
versions) that compute its answers. Change any of them and the table is a new, empty
file, so an answer never outlives the code that gave it. Within a table a key is the
exact bytes of the question.

What may be kept this way is what is a pure function of its key: facts about an
instruction's bytes, both solvers' verdict on two byte sequences and a live set, the
cost model's prediction for a code body. None of it is trusted by an applied rewrite
beyond what the certificate store already is: a rewrite still needs its certificate from
the formal model, by the same exact bytes.

`PARE_X86OPT_MEMO=0` keeps everything in memory only.
"""

import hashlib
import os
from pathlib import Path
import pickle
import tempfile

_TABLES = {}


def directory():
    return Path(os.getenv("PARE_CACHE", Path.home() / ".cache/pare")).expanduser() / "x86opt"


def enabled():
    return os.getenv("PARE_X86OPT_MEMO", "1") != "0"


def digest(*parts):
    """A salt or a key from byte strings, text and files."""
    h = hashlib.blake2b(digest_size=16)
    for part in parts:
        if isinstance(part, Path):
            part = part.read_bytes()
        elif isinstance(part, str):
            part = part.encode()
        h.update(len(part).to_bytes(8, "little"))
        h.update(part)
    return h.digest()


class Table:
    def __init__(self, name, salt, path=None):
        self.name = name
        self.path = path if path is not None else directory() / f"{name}-{salt.hex()}.pickle"
        self.held = self._load() if enabled() else {}
        self.fresh = {}
        self.hits = self.misses = 0

    def _load(self):
        try:
            with open(self.path, "rb") as stream:
                data = pickle.load(stream)
            return data if isinstance(data, dict) else {}
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ValueError, ImportError):
            return {}

    def get(self, key, default=None):
        found = self.fresh.get(key)
        if found is None:
            found = self.held.get(key)
        if found is None:
            self.misses += 1
            return default
        self.hits += 1
        return found

    def put(self, key, value):
        self.fresh[key] = value

    def save(self):
        """Merge what this process learned into the file. Another build may be doing the same."""
        if not self.fresh or not enabled():
            self.held.update(self.fresh)
            self.fresh = {}
            return
        merged = self._load()
        merged.update(self.fresh)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("wb", dir=self.path.parent, delete=False) as tmp:
                pickle.dump(merged, tmp, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp.name, self.path)
        except OSError:
            pass                # a cache that cannot be written is only a slower build
        self.held, self.fresh = merged, {}


def table(name, salt):
    """One table per name and salt for the whole process."""
    key = (name, salt, str(directory()), enabled())
    if key not in _TABLES:
        _TABLES[key] = Table(name, salt)
    return _TABLES[key]


def save_all():
    for held in _TABLES.values():
        held.save()


def forget():
    """Drop every open table (tests point the cache somewhere else between cases)."""
    _TABLES.clear()
