"""Tier 0: what was found before, also "nothing was found".

The question is the key: width of the input, legal bytes, results for the legal bytes, features of the processor. Results for
illegal bytes are set to 0 first, so two functions that agree where it counts are one question.

Nothing in the book is believed. A program from it is run on all 256 bytes before anybody gets it, which takes microseconds. A
line that is damaged, or whose program is wrong, counts as absent. A "nothing" is good only for the engine that said it: a new
version of the engine asks again. The digest of a proof is only a pointer to it, `proofs.py` decides what is proved.

One line of JSON per answer, appended under a lock. The last line for a key wins.
"""
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path

from . import closed_form as C, program as P, tier2_search

ROOT = Path(__file__).resolve().parents[2]
WIDTH = 8


@dataclasses.dataclass(frozen=True)
class Entry:
    program: tuple | None  # None: nothing was found
    step: str = ""
    proof: str = ""
    version: str = ""

    @property
    def cost(self):
        return None if self.program is None else P.cost(self.program)


def clean(table, legal):
    return bytes(y if legal >> x & 1 else 0 for x, y in enumerate(table))


def key(table, legal=P.ALL, features=C.FEATURES, width=WIDTH):
    if width != WIDTH or len(table) != 256 or not 0 <= legal <= P.ALL:
        raise ValueError("only functions of one byte")
    return hashlib.sha256(b"\0".join([str(width).encode(), legal.to_bytes(32, "little"), clean(table, legal), " ".join(sorted(features)).encode()])).hexdigest()


class Book:
    def __init__(self, path=ROOT / "target/pare-opt-synth/answers.jsonl"):
        self.path, self.rows, self.refused = Path(path), {}, 0
        if self.path.exists():
            for line in self.path.read_bytes().splitlines():
                try:
                    r = json.loads(line)
                    self.rows[r["key"]] = Entry(None if r["program"] is None else P.parse(r["program"]), str(r["step"]), str(r["proof"]), str(r["version"]))
                except (ValueError, KeyError, TypeError, IndexError):
                    self.refused += 1

    def get(self, table, legal=P.ALL, features=C.FEATURES):
        """The entry, or None if the book does not know, or knows something that is wrong."""
        e = self.rows.get(key(table, legal, features))
        if e is None:
            return None
        if e.program is None:
            return e if e.version.split("+")[0] == C.version() else None
        if not P.check(e.program, table, legal) or not P.features(e.program) <= set(features):
            self.refused += 1
            return None
        return e

    def put(self, table, legal, features, entry):
        if entry.program is not None and not P.check(entry.program, table, legal):
            raise C.Wrong("this program does not compute the table")
        k = key(table, legal, features)
        line = json.dumps({"key": k, "width": WIDTH, "cost": entry.cost, "program": None if entry.program is None else P.text(entry.program), "step": entry.step, "proof": entry.proof, "version": entry.version})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            size = os.fstat(fd).st_size  # somebody may have died in the middle of a line
            whole = not size or os.pread(fd, 1, size - 1) == b"\n"
            os.write(fd, (b"" if whole else b"\n") + line.encode() + b"\n")
        finally:
            os.close(fd)
        self.rows[k] = entry


def solve(table, legal=P.ALL, features=C.FEATURES, book=None, search=False):
    """The shortest body that is known: from the book, else tier 1, else (offline only, with `search`) tier 2. None if every body
    is longer than `closed_form.BENCH`: then the loop stays scalar. The book learns the answer either way."""
    old = book.get(table, legal, features) if book is not None else None
    if old is not None and not (search and old.version != C.version() + "+2"):
        return None if old.program is None else C.Body(old.step, old.program)
    best, version = C.best(table, legal, features), C.version()
    if search:
        r = tier2_search.search(table, legal) if best is None or best.cost > 2 else None
        if r is not None and r.body is not None and (best is None or r.body.cost < best.cost):
            best = r.body
        if r is None or r.complete:
            version += "+2"
    if best is not None and best.verdict == "scalar":
        best = None
    if book is not None:
        book.put(table, legal, features, Entry(None, "", "", version) if best is None else Entry(best.program, best.step, "", version))
    return best
