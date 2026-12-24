"""Regions in the order in which they should be looked at, callees and inner loops first, and what each says to those that run it.

    for contract, bb, summary in summaries.bottom_up(contracts): ...

`order_regions_bottom_up` only sorts, and `waves` puts regions that do not need each other side by side. `build_region_summary` puts what a
blackboard knows about a region into the few words that its callers need, together with a claim if one was proved about exactly this contract.
A region that can come back to itself, directly or through others, has no summary at all (None), and so whoever runs it assumes nothing. No
solver is imported. summary_verify.py is what puts a summary to use, and it believes none of these words before it has checked them.
"""
import dataclasses
import hashlib
import json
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
    parts: list = []  # the same numbers as `order`, those of one cycle together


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
    parts, recursive = _sorted(below)
    return Graph([i for p in parts for i in p], below, frozenset(recursive), frozenset(missing), parts)


def _sorted(below):
    """Tarjan's components without recursion: they come out with everything below them already out."""
    parts, recursive = [], set()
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
                    parts.append(sorted(part))  # inside a cycle nothing comes first, so the order of the input decides
    return parts, recursive


def order_regions_bottom_up(contracts):
    """The same contracts, each after all that it runs. Regions that run each other stay together, in the order they came in."""
    contracts = list(contracts)
    return [contracts[i] for i in region_graph(contracts).order]


def waves(contracts):
    """[[numbers of contracts]]: whatever a region runs stands in an earlier wave, unless it is in a cycle with it. Those of one wave can be worked
    on at the same time."""
    return waves_of(region_graph(contracts))


def waves_of(g):
    depth, out = {}, []
    for part in g.parts:
        at = 1 + max((depth[k] for i in part for k in g.below[i] if k in depth), default=-1)
        depth.update(dict.fromkeys(part, at))
        out += [[] for _ in range(at + 1 - len(out))]
        out[at] += part
    return out


# -- one region ------------------------------------------------------------------------------------------------------------

def in_words(claim):
    """A claim as plain JSON values, the same ones as hacks.in_words gives, which cannot be imported without a solver."""
    if dataclasses.is_dataclass(claim):
        return {"claim": type(claim).__name__, **{f.name: in_words(getattr(claim, f.name)) for f in dataclasses.fields(claim)}}
    return [in_words(x) for x in claim] if isinstance(claim, (list, tuple)) else claim


def _claim(digest, proofs):
    """(kind, words) of the best claim that is proved about the contract with this digest and takes nothing for granted. One that only describes
    the shape (tier `shape`: right, but too long to explain anything) comes last."""
    good = [p for p in proofs if p.proved and p.digest == digest and not p.requires and type(p.candidate.claim).__name__ in CLAIMS]
    p = min(good, key=lambda p: rank(type(p.candidate.claim).__name__, getattr(p, "summary", None)), default=None)
    return (None, None) if p is None else (type(p.candidate.claim).__name__, in_words(p.candidate.claim))


def rank(kind, summary):
    """The less, the more a proved claim is worth to whoever runs the region."""
    return (summary or {}).get("tier") == "shape", CLAIMS.index(kind)


def origins(c, node, below=None):
    """What the address `node` was made from by adding offsets and by choosing one of several pointers: {("argument", number), ("global", number),
    ("alloca", number)}. None if one of the ways leads anywhere else, such as to a pointer that was loaded. An object that the extractor calls
    `phi` or `select` has no better name in a contract, but its address does. `below(id)`: the contract of a nested loop, or None. A pointer that
    comes out of such a loop is looked for in there, and where it went in it goes on out here."""
    out, seen, regions, stack = set(), set(), {(): c}, [((), node)]  # a region is known by the calls that lead to it
    while stack:
        path, i = stack.pop()
        if (path, i) in seen:
            continue
        seen.add((path, i))
        if len(seen) > 4096:
            return None
        r = regions[path]
        if path:
            place = next((j for j, v in enumerate(r["live_ins"]) if v["node"] == i), None)
            if place is not None:
                stack.append((path[:-1], regions[path[:-1]]["effects"][path[-1]]["args"][place]))
                continue
        n = r["body"]["nodes"][i]
        op, x = n["op"], n.get("x")
        if op == "gep":
            stack.append((path, n["a"][0]))
        elif op == "ite":
            stack += [(path, k) for k in n["a"][1:]]
        elif op == "phi":
            stack += [(path, r["body"]["phis"][x][k]) for k in ("init", "next")]
        elif op == "call_out" and below is not None:
            found = next(((j, there) for j, e in enumerate(r["effects"]) if e["kind"] == "loop_call" for here, there in e["outs"] if here == i), None)
            inner = below(r["effects"][found[0]]["child"]) if found else None
            if inner is None or inner["kind"] != "loop" or not schema.full(inner) or len(inner["live_ins"]) != len(r["effects"][found[0]]["args"]):
                return None
            regions[*path, found[0]] = inner
            stack.append(((*path, found[0]), found[1]))
        elif path:
            return None
        elif op == "arg" and c.get("args") and c["args"][x]["ptr"]:
            out.add(("argument", x))
        elif op == "global":
            out.add(("global", x))
        elif op == "opaque" and any(o["kind"] == "alloca" and o.get("opaque") == x for o in c["objects"]):
            out.add(("alloca", x))
        else:
            return None
    return out


def touches(c, write, below=None):
    """What a region reads or writes: a set of ("argument", number), ("global", number in the contract) and ("unknown", None). Constant tables
    do not count, and neither do the stack slots of a function, which are gone when it returns. A loop, or a piece of a function, has none of its own:
    the slots are those of the function around it, which goes on using them, and there is no name for them that both know. `below` as in `origins`."""
    whole = c["kind"] not in ("loop", "straight_block")
    out = set()

    def add(o, node=None):
        x = c["objects"][o] if o >= 0 else {"kind": "unknown"}
        if x["kind"] == "argument" and "arg" in x:
            out.add(("argument", x["arg"]))
        elif x["kind"] == "global":
            out.add(("global", x["global"]))
        elif x["kind"] != "alloca" or not whole:
            out.update({("unknown", None)} if node is None or not whole or (found := origins(c, node, below)) is None else {f for f in found if f[0] != "alloca"})
    for e, r in zip(c["effects"], c["footprint"]["ranges"]):
        if e["kind"] in schema.CALLS:
            for o in e["writes" if write else "reads"]:
                add(o)
        elif r["kind"] != "lut":
            for s in schema.streams(e, r):
                if s.write is write:
                    add(s.object, s.addr)
    return out


def _arguments(c, write):
    """Arguments through which memory is read or written. -1: any other memory."""
    return frozenset(x if kind == "argument" else -1 for kind, x in touches(c, write))


def behaviour(c):
    """(pure, bounded, can panic, arguments it reads through, arguments it writes through), from the words of the contract alone."""
    if not schema.full(c):
        return False, False, True, frozenset({-1}), frozenset({-1})
    reads, writes = _arguments(c, False), _arguments(c, True)
    bounded = all(e.get("child_bounded", True) and e.get("callee_bounded", True) for e in c["effects"]) and (c["kind"] != "loop" or c["trip"]["trip_bounded"])
    panics = any(x["target_kind"] == "noreturn_panic" for x in c["exits"]) or any(e.get("can_panic") for e in c["effects"])
    return not reads and not writes, bounded, panics, reads, writes


def _outputs(c):
    """What comes out: for a loop its nodes that are used behind it, for a function the nodes of each value it returns."""
    if c["kind"] == "loop":
        nodes = {k for x in c["exits"] for ks in x.get("live_outs", ()) for k in (ks if isinstance(ks, list) else [ks])}
        return [(k,) for k in sorted(nodes | {k for ks in c.get("direct_live_outs", ()) for k in ks})]
    return list(zip(*(c["exits"][i]["values"] for i in c["returns"])))


def _joined(xs):
    return Interval(xs[0].w, min(x.umin for x in xs), max(x.umax for x in xs), min(x.smin for x in xs), max(x.smax for x in xs))


def build_region_summary(contract, bb: FactBlackboard, proofs=(), proved_claim=None) -> RegionSummary:
    """`bb` is the blackboard of this contract. `proofs` are results of hacks.gate, those about other contracts are ignored. `proved_claim`
    is (kind, words) of a claim that somebody has already picked from such results. If the contract does not describe everything the region does,
    the summary says the worst about it."""
    c = contract
    kind, words = proved_claim or _claim(bb.digest, proofs)
    pure, bounded, panics, reads, writes = behaviour(c)
    if not schema.full(c):
        return RegionSummary(bb.region_id, bb.digest, pure, bounded, panics, reads, writes, (), (), kind, words)
    outs = _outputs(c)
    known = bb.noundef.noundef_nodes if not bb.noundef.refused else frozenset()
    return RegionSummary(
        bb.region_id, bb.digest, pure=pure, bounded=bounded, can_panic=panics, reads_args=reads, writes_args=writes,
        noundef_outputs=tuple(all(n in known for n in ns) for ns in outs), output_intervals=tuple(_joined([bb.intervals[n] for n in ns]) for ns in outs),
        proved_claim_kind=kind, proved_claim_json=words, output_nodes=tuple(n for n, in outs) if c["kind"] == "loop" else ())


def fingerprint(some):
    """One digest for the summaries {region id: RegionSummary or None}, for the key of whatever was found out with their help."""
    plain = lambda x: sorted(x) if isinstance(x, frozenset) else [dataclasses.asdict(y) if dataclasses.is_dataclass(y) else y for y in x] if isinstance(x, tuple) else x  # noqa: E731
    said = {name: None if s is None else {f.name: plain(getattr(s, f.name)) for f in dataclasses.fields(s)} for name, s in some.items()}
    return hashlib.sha256(json.dumps(said, sort_keys=True).encode()).hexdigest()


def bottom_up(contracts, post_opt=None, proofs=()):
    """Yields (contract, its blackboard, its summary), callees and inner loops first, and gives each blackboard the summaries of what its
    region runs. The summary is None for a region that can come back to itself. `post_opt`: (module, function) -> what LLVM made of it.
    `proofs`: of any regions."""
    contracts, proofs = list(contracts), list(proofs)
    g, done = region_graph(contracts), {}
    for i in g.order:
        c = contracts[i]
        module, name = c["metadata"].get("module", ""), c["metadata"].get("function")
        children = [done[k] for k in g.below[i] if done.get(k) is not None]
        bb = build_blackboard(c, children, (post_opt or {}).get((module, name)))
        done[i] = None if i in g.recursive else build_region_summary(c, bb, proofs)
        yield c, bb, done[i]
