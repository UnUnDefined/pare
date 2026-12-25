"""Every contract that a coverage run wrote: where it is, which are the same, and which regions each one runs.

`read` looks at each file once, in several processes, and keeps what it found in the proof cache if there is one: a file
with the same content has the same regions. The contracts themselves stay on disk until a worker needs them.
"""
import collections
import hashlib
import json
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pare_contract import proof_cache, region, schema  # noqa: E402


class Entry(NamedTuple):
    crate: str
    file: str
    at: int  # offset of the line
    length: int
    key: str  # digest of the contract without its metadata
    line: str  # digest of the whole line
    kind: str
    usable: bool
    guarded: bool
    module: str
    region: str
    function: str
    refers: tuple  # ids of the regions it runs


def look(job):
    """Runs in a worker: (crate, file, regions, what LLVM made of each function)."""
    crate, file = job
    data = Path(file).read_bytes()

    def entries():
        regions, final, at = [], [], 0
        for line in data.splitlines(keepends=True):
            here, at, c = at, at + len(line), json.loads(line)
            if "kind" in c:
                m = c["metadata"]
                key = hashlib.sha256(region.without_names(c).encode()).hexdigest()
                refers = [e["child" if e["kind"] == "loop_call" else "callee"] for e in c.get("effects", ()) if e["kind"] in schema.CALLS]
                regions.append([here, len(line), key, hashlib.sha256(line).hexdigest(), c["kind"], c["contract_complete"], schema.guarded(c), m["module"], m["region_id"], m["function"], refers])
            elif "is_vectorized" in c:
                final.append([c["module"], c["function"], "vectorized" if c["is_vectorized"] else "scalar"])
        return [regions, final]
    regions, final = proof_cache.answer(entries, "contracts in a file", hashlib.sha256(data).hexdigest())
    return crate, file, regions, final


class Corpus:
    def __init__(self, looked, kinds, fast=True):
        """`jobs`: every distinct contract of these kinds, `copies`: how often each of them was written, `regions`: how many
        there are of these kinds, usable or not. Without `fast` the guarded ones are left out."""
        self.places, self.final, self.copies, self.regions, self.jobs = {}, {}, collections.Counter(), 0, []
        self.digests, self.levels = {}, {}  # Entry -> what `deep` and `level` say
        for crate, file, regions, final in looked:
            for module, function, how in final:
                self.final[file, module, function] = how
            for *x, refers in regions:
                e = Entry(crate, file, *x, tuple(refers))
                self.places[file, e.module, e.region] = e
                self.regions += e.kind in kinds
                if e.kind in kinds and e.usable and (fast or not e.guarded):
                    self.copies[e.key] += 1
                    if self.copies[e.key] == 1:
                        self.jobs.append(e)
        self.jobs.sort(key=lambda e: -e.length)  # long ones first, so that the last worker is not the slowest

    def children(self, e):
        return [(name, self.places.get((e.file, e.module, name))) for name in e.refers]

    def classes(self, entries=None):
        """These entries (all jobs without them) in groups that are the same region apart from names, see monomorph_dedup.py."""
        from pare_contract import monomorph_dedup
        return monomorph_dedup.classes(self, self.jobs if entries is None else entries)

    def llvm(self, e):
        return self.final.get((e.file, e.module, e.function))

    def nested(self, e):
        """region id -> offset of its line, for the regions a contract runs, and those they run."""
        out, stack = {}, [e]
        while stack:
            for name, x in self.children(stack.pop()):
                if x is not None and name not in out:
                    out[name] = x.at
                    stack.append(x)
        return out

    def deep(self, e):
        """What `RegionContract.deep` is for this region."""
        if e not in self.digests:
            self.digests[e] = region.from_below(e, self.children, lambda x: x.region, lambda x, parts: region.deep_digest(x.key, parts))
        return self.digests[e]

    def level(self, e):
        """0 for a region that runs no other, else one more than the highest of those."""
        if e not in self.levels:
            self.levels[e] = region.from_below(e, self.children, lambda x: x.region, lambda x, parts: max((1 + n for n in parts.values() if type(n) is int), default=0))
        return self.levels[e]
