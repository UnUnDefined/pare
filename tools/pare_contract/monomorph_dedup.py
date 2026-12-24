"""One search for all copies of a generic function.

rustc writes `Vec<A>::push` and `Vec<B>::push` as two functions, and two crates that use the same loop have two contracts of it. Apart from names these are often the
same region, and a search for claims about one of them finds what a search for the other would find.

    from pare_contract import monomorph_dedup as dedup
    groups = corpus.classes(entries)                     # entries of corpus.py, the same region in each group
    for e, row in dedup.discover_class(jobs_of_a_group)  # the first is searched, the others get its claims to prove

How two regions are found to be the same: `rough` is a hash of the shape, quick and with no say. Of those that share one, `canonical_cache.canonical` writes the whole
region without names. Only equal text makes a class.

What is believed about a copy: nothing. Its contract is checked as always (verify.check_self). Each claim about the first is rewritten to the numbers of the copy
(canonical_cache.Words, there through the canonical numbers and back) and proved about the copy by hacks.gate with both solvers, as if a plug-in had thought of it.
`differs` compares the copy and all regions it runs with the canonical text by code of its own before that. If one of these fails, one claim does not get through, or the
first member left something open that the clock ended, the copy is searched like any other. So a mistake in here costs time, or a claim that a search would have
found, and never makes a proof.

EVIS_MONOMORPH_DEDUP=0 searches every region. EVIS_STRICT_DEDUP_RECHECK=1 also searches those copies for which nothing was found the first time.
"""
import collections
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pare_contract import canonical_cache as cc  # noqa: E402

M64 = (1 << 64) - 1
STATS = collections.Counter()  # what happened to the copies in this process


def enabled():
    return os.environ.get("EVIS_MONOMORPH_DEDUP") != "0"


# -- a rough hash ------------------------------------------------------------------------------------------------

ROUNDS = 3
COMMUTES = frozenset("add mul and or xor eq ne umin umax smin smax uadd_sat sadd_sat uadd_ov sadd_ov umul_ov".split())


def _mix(h, *xs):
    for x in xs:
        r = ((h << 23 | h >> 41) & M64 ^ x) * 0x9E3779B97F4A7C15 & M64
        h = r ^ r >> 32
    return h


_words = {}


def _word(s):
    if not isinstance(s, str):
        return 0
    if s not in _words:
        h = 0xCBF29CE484222325
        for c in json.dumps(s, ensure_ascii=False)[1:-1].encode():
            h = (h ^ c) * 0x100000001B3 & M64
        _words[s] = h
    return _words[s]


def rough(c):
    """A hash of what a region does, without names, numbers of nodes and facts. Regions with the same canonical text have the same one. 0 if there is none. The same number
    as `Rough::line` of evis_accel/src/canon_and_smt.rs."""
    try:
        return _rough(c) if isinstance(c, dict) and _word(c.get("kind")) else 0
    except (KeyError, IndexError, TypeError, AttributeError):
        return 0


def _rough(c):
    number = lambda x: x if type(x) is int and x >= 0 else None  # noqa: E731
    body = c.get("body") or {}
    nodes = body.get("nodes") or ()
    base = [_mix(1, _word(n["op"]), number(n.get("w")) or 0, _word(n.get("v")), _word(n.get("pred"))) for n in nodes]
    more = [(number(v.get("node")), number(v.get("def"))) for v in c.get("live_ins") or ()]
    phis = body.get("phis") or ()
    for p in phis:
        more += [(p["node"], number(p.get("init"))), (p["node"], number(p.get("next")))]
    old = base
    for _ in range(ROUNDS):
        new = []
        for h, n in zip(base, nodes):
            below = [old[a] for a in n.get("a") or ()]
            new.append(_mix(h, *(sorted(below) if n["op"] in COMMUTES else below)))
        for node, start in more:
            if start is not None and start < len(old):
                new[node] = _mix(new[node], old[start])
        old = new
    of = lambda i: old[i] if number(i) is not None and i < len(old) else 0  # noqa: E731
    effects, exits = c.get("effects") or (), c.get("exits") or ()
    acts = sum(_mix(11, _word(e.get("kind")), of(e.get("guard")), of(e.get("addr")), of(e.get("value")), number(e.get("bytes")) or 0) for e in effects) & M64
    ends = sum(_mix(13, _word(e.get("target_kind")), of(e.get("cond"))) for e in exits) & M64
    nexts = sum(_mix(17, of(p.get("next"))) for p in phis) & M64
    return max(1, _mix(7, _word(c["kind"]), len(effects), len(exits), acts, ends, nexts, of(body.get("backedge"))))


def rough_lines(data):
    """`rough` of each line of a JSONL text (bytes) that is not empty, by the library of evis_accel if it can be had."""
    if os.environ.get("EVIS_NO_ACCEL") != "1":
        try:
            import evis_accel
            return evis_accel.struct_hash_jsonl(data)
        except (ImportError, OSError, AttributeError, ValueError, subprocess.CalledProcessError):  # it could not be built or loaded
            pass
    return [rough(json.loads(line)) for line in data.splitlines() if line.strip()]


# -- classes -----------------------------------------------------------------------------------------------------

def family(contract, children=None):
    """The region in canonical words, or None if there is something in it that canonical_cache.py does not know."""
    try:
        return cc.canonical(contract, children or {})
    except cc.BROKEN:
        return None


def _lines(entries):
    """{entry: its line}. Each file is opened once."""
    by_file, out = collections.defaultdict(list), {}
    for e in entries:
        by_file[e.file].append(e)
    for file, some in by_file.items():
        with open(file, "rb") as f:
            for e in sorted(some, key=lambda e: e.at):
                f.seek(e.at)
                out[e] = f.read(e.length)
    return out


def classes(corpus, entries):
    """These entries in groups of the same region, in the order of the first of each. A region that has no canonical form is a group of its own."""
    entries = list(entries)
    if not enabled():
        return [[e] for e in entries]
    lines = _lines(entries)
    shapes = rough_lines(b"\n".join(lines[e].strip() for e in entries))
    if len(shapes) != len(entries):
        raise RuntimeError(f"{len(shapes)} hashes for {len(entries)} contracts")
    often, out = collections.Counter(shapes), {}
    for e, shape in zip(entries, shapes):
        key = None
        if shape and often[shape] > 1:
            f = family(json.loads(lines[e]), _children(e, corpus.nested(e)))
            key = f and f.key
        out.setdefault(key or (e.file, e.at), []).append(e)
    return list(out.values())


def _children(e, nested):
    out = {}
    if nested:
        with open(e.file, "rb") as f:
            for name, at in nested.items():
                f.seek(at)
                out[name] = json.loads(f.readline())
    return out


# -- the claims of one, for another ------------------------------------------------------------------------------

def differs(contract, children, fam):
    """None if `fam` says about this region and all it runs what they say about themselves. Else the difference."""
    why = cc.same_region(contract, fam.root)
    for name, x in fam.below.items():
        why = why or cc.same_region(children[name], x)
    return why


def carried(claim, here, there):
    """A claim (in words, as hacks.in_words has it) about the region of the family `here`, about the region of `there`. Only for equal text. Raises one of
    canonical_cache.BROKEN if it speaks of something that is not in the canonical text."""
    if here.text != there.text:
        raise ValueError("not the same region")
    return json.loads(json.dumps(cc.Words(there.root).claim(json.loads(json.dumps(cc.Words(here.root, here=False).claim(claim))))))


class _First:
    """In place of a canonical_cache.Store: what was found for the first member of a class, as long as this process works on it."""

    def __init__(self):
        self.known = {}

    def get(self, kind, key, code, limit, words, seeds=False):
        found = self.known.get(key)
        return found[1:] if found is not None and found[0] == words else None

    def put(self, kind, key, code, status, limit, words, answer=None, sketch=0):
        self.known[key] = words, status, answer


class Class:
    """Searches the first region it is given, and proves what was found there about the others."""

    def __init__(self, search=None):
        self.search, self.first = search, _First()

    def discover(self, contract, children, seen=None):
        """(what census.discover_region says about this region, how it came to that)."""
        from pare_contract import census
        search, found, searched = self.search or census.discover_region, None, []

        def look(c, below):
            from pare_contract import hacks
            told = [h for h in hacks.everything() if isinstance(h, cc._Told)] or found is not None and not hacks.everything()
            row = search(c, below, None if told else seen)
            if not told:
                searched.append(row)
            return row
        fam = family(contract, children) if enabled() else None
        if fam is None:
            STATS["not canonical" if enabled() else "off"] += 1
            return search(contract, children, seen), "searched"
        found = self.first.get("region", fam.key, None, 0, fam.text)
        if found is not None:
            why = differs(contract, children, fam)
            if why is not None:
                STATS["another region"] += 1
                return search(contract, children, seen), f"another region: {why}"
            if not found[1]["proofs"] and os.environ.get("EVIS_STRICT_DEDUP_RECHECK") == "1":
                STATS["searched again"] += 1
                return search(contract, children, seen), "nothing was found, searched again"
        row, how = cc.discover(contract, children, self.first, look, new=found is None)
        if searched and searched[-1]["overdue"]:  # the real clock had a say, so the next one may have more luck
            self.first.known.pop(fam.key, None)
        STATS[{"hit": "carried over", "miss": "searched"}.get(how, how)] += 1
        return row, {"hit": "carried over", "miss": "searched"}.get(how, how)


def discover_class(jobs):
    """Runs in a worker, in place of census.discover_one for each job of a class: [(entry, row)]. A job is what census.discover_all makes, (entry, {region id: offset
    of its line}, question for the proof cache, what pare-scan saw)."""
    from pare_contract import census, proof_cache
    mine, out = Class(), []
    for e, nested, question, seen in jobs:
        find = lambda: mine.discover(census.read_one(e), census.read_nested(e.file, nested), seen)[0]  # noqa: B023, E731
        out.append((e, proof_cache.answer(find, *question, keep=lambda r: not r["errors"] and not r["overdue"])))
    return out


def grouped(corpus, work):
    """Jobs of census.discover_all as jobs for `discover_class`."""
    of = {w[0]: w for w in work}
    return [[of[e] for e in some] for some in classes(corpus, [w[0] for w in work])]
