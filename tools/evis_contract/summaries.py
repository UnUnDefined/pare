"""Regions in the order in which they should be looked at, callees and inner loops first, and what each says to those that run it.

    for contract, bb, summary in summaries.bottom_up(contracts): ...

`order_regions_bottom_up` only sorts. `build_region_summary` puts what a blackboard knows about a region into the few words that its callers
need, together with a claim if one was proved about exactly this contract. A region of a cycle never gets a summary of itself, directly or
through others: whoever runs it finds none and assumes nothing. No solver is imported.
"""
import dataclasses
from typing import NamedTuple

from pare_contract import schema

from .blackboard import build_blackboard
from .types import FactBlackboard, Interval, RegionSummary

# Claims about everything a region does, the most useful one for a caller first.
CLAIMS = ("SameAs", "Law", "Named", "FloatLaw", "PiecewiseLaw", "CompositionalLaw", "MixerLaw", "VarlenLaw", "FloatNest")


class Graph(NamedTuple):
    order: list  # numbers of the contracts, each after all that it runs, cycles aside
    below: list  # for each contract the numbers of those that it runs
    recursive: frozenset  # numbers of the contracts that can come back to themselves
    missing: frozenset  # (module, region) that somebody runs and nobody describes


def region_key(c):
    m = c["metadata"]
    return m.get("module", ""), m["region_id"]


def runs(c):
    """Ids of the regions that this one runs as single steps, in order, each once."""
    return list(dict.fromkeys(e["child" if e["kind"] == "loop_call" else "callee"] for e in c.get("effects", ()) if e["kind"] in schema.CALLS))


def region_graph(contracts):
    """Who runs whom. A name means the region of the same module. If that module has none, as when functions of several crates were put
    together, it means the only other region of that name, and nothing if there are several."""
    contracts = list(contracts)
    here, names = {}, {}
    for i, c in enumerate(contracts):
        here.setdefault(region_key(c), i)
        names.setdefault(c["metadata"]["region_id"], []).append(i)
    below, missing = [], set()
    for c in contracts:
        module, mine = c["metadata"].get("module", ""), []
        for name in runs(c):
            i = here.get((module, name))
            if i is None and len(names.get(name, ())) == 1:
                i = names[name][0]
            if i is None:
                missing.add((module, name))
            else:
                mine.append(i)
        below.append(mine)
    order, recursive = _sorted(below)
    return Graph(order, below, frozenset(recursive), frozenset(missing))


def _sorted(below):
    """Tarjan's components without recursion: they come out with everything below them already out."""
    order, recursive = [], set()
    number, low, on, stack = {}, {}, set(), []
    for root in range(len(below)):
        if root in number:
            continue
        work = [(root, iter(below[root]))]
        number[root] = low[root] = len(number)
        stack.append(root)
        on.add(root)
        while work:
            i, rest = work[-1]
            for k in rest:
                if k not in number:
                    number[k] = low[k] = len(number)
                    stack.append(k)
                    on.add(k)
                    work.append((k, iter(below[k])))
                    break
                if k in on:
                    low[i] = min(low[i], number[k])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[i])
                if low[i] == number[i]:
                    part = []
                    while not part or part[-1] != i:
                        part.append(stack.pop())
                        on.discard(part[-1])
                    if len(part) > 1 or i in below[i]:
                        recursive.update(part)
                    order += sorted(part)  # inside a cycle nothing comes first, so the order of the input decides
    return order, recursive


def order_regions_bottom_up(contracts):
    """The same contracts, each after all that it runs. Regions that run each other stay together, in the order they came in."""
    contracts = list(contracts)
    return [contracts[i] for i in region_graph(contracts).order]


# -- one region ------------------------------------------------------------------------------------------------------------

def in_words(claim):
    """A claim as plain JSON values, the same ones as hacks.in_words gives, which cannot be imported without a solver."""
    if dataclasses.is_dataclass(claim):
        return {"claim": type(claim).__name__, **{f.name: in_words(getattr(claim, f.name)) for f in dataclasses.fields(claim)}}
    return [in_words(x) for x in claim] if isinstance(claim, (list, tuple)) else claim


def _claim(digest, proofs):
    """(kind, words) of the best claim that is proved about the contract with this digest and takes nothing for granted."""
    best = None
    for p in proofs:
        kind = type(p.candidate.claim).__name__
        if p.proved and p.digest == digest and not p.requires and kind in CLAIMS and (best is None or CLAIMS.index(kind) < CLAIMS.index(best[0])):
            best = kind, p.candidate.claim
    return (None, None) if best is None else (best[0], in_words(best[1]))


def _arguments(c, write):
    """Arguments through which memory is read or written. -1: any other memory. Constant tables and own stack slots do not count."""
    out = set()

    def add(o):
        x = c["objects"][o] if o >= 0 else {"kind": "unknown"}
        if x["kind"] != "alloca":
            out.add(x["arg"] if x["kind"] == "argument" and "arg" in x else -1)
    for e, r in zip(c["effects"], c["footprint"]["ranges"]):
        if e["kind"] in schema.CALLS:
            for o in e["writes" if write else "reads"]:
                add(o)
        elif r["kind"] != "lut":
            for s in schema.streams(e, r):
                if s.write is write:
                    add(s.object)
    return frozenset(out)


def _outputs(c):
    """What comes out: for a loop its nodes that are used behind it, for a function the nodes of each value it returns."""
    if c["kind"] == "loop":
        nodes = {k for x in c["exits"] for ks in x.get("live_outs", ()) for k in (ks if isinstance(ks, list) else [ks])}
        return [(k,) for k in sorted(nodes | {k for ks in c.get("direct_live_outs", ()) for k in ks})]
    return list(zip(*(c["exits"][i]["values"] for i in c["returns"])))


def _joined(xs):
    return Interval(xs[0].w, min(x.umin for x in xs), max(x.umax for x in xs), min(x.smin for x in xs), max(x.smax for x in xs))


def build_region_summary(contract, bb: FactBlackboard, proofs=()) -> RegionSummary:
    """`bb` is the blackboard of this contract. `proofs` are results of hacks.gate, those about other contracts are ignored. If the contract
    does not describe everything the region does, the summary says the worst about it."""
    c = contract
    kind, words = _claim(bb.digest, proofs)
    if not schema.full(c):
        return RegionSummary(bb.region_id, bb.digest, False, False, True, frozenset({-1}), frozenset({-1}), (), (), kind, words)
    reads, writes, outs = _arguments(c, False), _arguments(c, True), _outputs(c)
    known = bb.noundef.noundef_nodes if not bb.noundef.refused else frozenset()
    bounded = all(e.get("child_bounded", True) and e.get("callee_bounded", True) for e in c["effects"]) and (c["kind"] != "loop" or c["trip"]["trip_bounded"])
    return RegionSummary(
        bb.region_id, bb.digest, pure=not reads and not writes, bounded=bounded, can_panic=bb.cfg.has_panic_exit, reads_args=reads, writes_args=writes,
        noundef_outputs=tuple(all(n in known for n in ns) for ns in outs), output_intervals=tuple(_joined([bb.intervals[n] for n in ns]) for ns in outs),
        proved_claim_kind=kind, proved_claim_json=words, output_nodes=tuple(n for n, in outs) if c["kind"] == "loop" else ())


def bottom_up(contracts, post_opt=None, proofs=()):
    """Yields (contract, its blackboard, its summary), callees and inner loops first, and gives each blackboard the summaries of what its
    region runs. `post_opt`: (module, function) -> what LLVM made of it. `proofs`: of any regions."""
    contracts, proofs = list(contracts), list(proofs)
    g, done = region_graph(contracts), {}
    for i in g.order:
        c = contracts[i]
        module, name = c["metadata"].get("module", ""), c["metadata"].get("function")
        children = [done[k] for k in g.below[i] if k in done and k not in g.recursive]
        bb = build_blackboard(c, children, (post_opt or {}).get((module, name)))
        done[i] = build_region_summary(c, bb, proofs)
        yield c, bb, done[i]
