"""Candidates that need no kernel: closed edges, known bits, second versions of loops, and functions that are better off without SLP.

    hints.candidates(contracts, survey, workers) -> [OptCandidate]

    <survey>/hints/record-*.jsonl   tools/pare_opt_hints/planner.py      stage1_hints
    the contracts                   `side_by_side`                       stage3_anti_slp

A plan with one damaged hint is refused as a whole by evis_plan.cpp, so every hint is looked at here first (`complete`).
"""
import json
import tempfile
from collections import Counter
from pathlib import Path

from evis_opt import _context, adapters, plan_schema
from evis_opt.types import OptCandidate

KINDS = ("edge", "bit", "table", "version")
STIRS = ("xor", "shl", "lshr", "fshl", "fshr")


def candidates(contracts, survey, workers=1):
    ctx, survey, workers = _context.load(contracts), Path(survey), max(1, workers)
    records = {}
    if _context.files(survey / "hints", "record-*.jsonl"):
        from pare_opt_hints import planner
        records = planner.read_records(survey / "hints")
    prints = {}
    for (_, f), r in records.items():  # A function in two modules may have two. Not the last one of them: which one that is depends on the names of the files
        at = f, r.get("hook") or _context.EARLY
        prints[at] = min(prints.get(at, r["fingerprint"]), r["fingerprint"])
    return [*stage1(ctx, survey, records, workers), *anti_slp(ctx, {**prints, **_context.fp_index(survey)})]


# -- stage 1 --------------------------------------------------------------------------------------------------------------------

def stage1(ctx, survey, records, workers):
    wanted, late = ctx.functions("hints"), set()
    names = sorted(k for k in records if k[1] in wanted)
    if not names:
        return []
    from pare_opt_hints import planner

    def work(missing):
        left = set(missing)
        made = planner.plan(ctx.contracts, survey / "hints", workers, only={f for _, f in left}, **_context.knowing(planner.plan, ctx))
        said = made["summary"]
        if said["not_used"].get("out of time"):  # one region is enough: the function may lack hints. If nobody says which function, it may be any
            late.update(left.intersection(map(tuple, said["timed_out"])) if "timed_out" in said else left)
        return {k: f for f in made["functions"] if (k := (f["module"], f["function"])) in left}

    found = _context.remembered("evis-opt-hints", lambda: _context.depends(ctx, survey / "hints"), names, work, whole=lambda: not late, cache_missing=True, late=lambda: late)
    functions = []
    for k, f in found.items():
        if hints := complete(f, records[k], for_plugin=True):
            functions.append({**f, "hook": f.get("hook") or records[k].get("hook") or _context.EARLY, "hints": hints})
    if not functions:
        return []
    with tempfile.TemporaryDirectory(prefix="evis-hints-") as d:
        plan = Path(d, "hints.json")
        plan.write_text(planner.seal({"functions": functions}))
        return adapters.from_hints(plan, ctx.loops)


def complete(f, record, *, for_plugin=False):
    """Fill in missing fields and omit invalid hints. Only intermediate hints can use positional guard operations."""
    out, closed, blocks = [], set(), f["blocks"]
    for h in f["hints"]:
        if isinstance(h, dict):
            block, h = h.get("block"), {"requires": ["guard"] if h.get("kind") == "version" else [], **h}
            if not isinstance(h.get("tests"), str) and type(block) is int and 0 <= block < len(record["blocks"]):
                h["tests"] = record["blocks"][block].get("tests") or ""
        if why := plan_schema.hint_problem(h, blocks, closed, compact=not for_plugin):
            _context.note(f"a hint for {f['function']} is left out, the plugin would not read it: {why}: {json.dumps(h, sort_keys=True)[:200]}")
        else:
            out.append(h)
    return out


# -- stage 3 --------------------------------------------------------------------------------------------------------------------

def anti_slp(ctx, prints):
    """Functions that look as if LLVM's SLP pass made them slower. The rule is the one of `AntiSlpVeto` in evis_hints.cpp, read off the contract.

    It cannot see what SLP would really do. An entry without a fingerprint, or with the one that the function has right before SLP, switches
    the pass off at once. These have the one from the survey, which came earlier, so the plugin finds other code, and with EVIS_ANTI_SLP=auto (driver.py
    sets it) it tries SLP on a copy and decides by that. The entry is what makes pass 2 happen. No proof is needed: a pass that may be left out is left out.

    One entry for each function, for 64 bits if there is something of that width. Products of 32 bits count only where the trial comes: at the start of
    the vectorizer, as in a link, the fingerprint is the one that SLP finds, and whether vectors of 32-bit products pay is not to be seen from here."""
    out = {}
    for c in ctx.regions:
        function, hook, header = _context.slot_of(c)
        if not c["contract_complete"] or c["kind"] not in ("loop", "acyclic_function") or (function, hook) not in prints:
            continue
        bb = ctx.blackboard(c)
        if bb is not None and bb.cfg.has_float:
            continue  # `side_by_side` would find the same after a walk through all nodes
        w = 64
        n = side_by_side(c)
        ev = {"multiplications": n}
        if not n and c["kind"] == "loop" and hook == _context.EARLY:
            w, n = 32, side_by_side(c, 32)
            ev = {"multiplications": n}
        if not n and hook == _context.EARLY and (bw := byte_assembled_load(c)):
            w, n, ev = bw, 1, {"byte_assembled_load": bw}
        if n and w > max(out[function, hook].params["widths"] if (function, hook) in out else (0,)):
            m, header = c["metadata"], header if c["kind"] == "loop" else -1
            out[function, hook] = OptCandidate("evis_hints", "anti_slp", m.get("module", ""), function, adapters._HOOK[hook], prints[function, hook], header, m["region_id"], "", {"widths": [w], "mode": f"suppress_{w}"},
                                               None, "static:anti_slp_v1", ev, ctx.loops.facts(function, hook, header, data_exit=False))
    return list(out.values())


FEW_LANES = 4  # kFewLanes32 in evis_hints.cpp


def side_by_side(contract, width=64):
    """How many multiplications of this width are mixed with xor, shifts or rotations in a region, if two of them do not wait for each other. Else 0.

    64 bits: and what they give is multiplied again or carried into the next turn. Below AVX-512DQ a vector of such products takes seven instructions.
    32 bits: there is an instruction, which takes ten cycles and not three. So one of them has to lie on a chain that closes around the loop: it depends
    on a carried value which, some turns later, depends on it. And more than four at once are worth a vector."""
    from pare_contract import schema
    nodes, phis = contract["body"]["nodes"], contract["body"].get("phis", ())
    if any(n["op"] in schema.IEEE for n in nodes):
        return 0  # what SLP packs there may be worth more
    number = lambda i: int(nodes[i]["v"]) if nodes[i]["op"] == "const" else None  # noqa: E731
    users = [[] for _ in nodes]
    for i, n in enumerate(nodes):
        for a in n.get("a", ()):
            users[a].append(i)

    def small(i):
        """Is this less than 2^32 by the way it is made? Then one `pmuludq` does it."""
        n = nodes[i]
        args = n.get("a", ())
        if n["op"] == "zext":
            return nodes[args[0]]["w"] <= 32
        if n["op"] == "and":
            return any((v := number(a)) is not None and v < 1 << 32 for a in args)
        return n["op"] == "lshr" and (number(args[1]) or 0) >= 32 or n["op"] == "const" and number(i) < 1 << 32

    def slow(i):
        n = nodes[i]
        if n["op"] != "mul" or n["w"] != width:
            return False
        easy = lambda v: v is not None and any((v + d & (1 << width) - 1).bit_count() == 1 for d in (-1, 0, 1))  # noqa: E731  (a shift, and one addition)
        return not any(easy(number(a)) for a in n["a"]) and not (width == 64 and all(map(small, n["a"])))

    def products(i, deep=0):
        n = nodes[i]
        return 1 if n["op"] == "mul" else min(2, sum(products(a, deep + 1) for a in n["a"])) if n["op"] == "add" and deep < 8 else 0

    def mixed(i):
        stirs = lambda k: nodes[k]["op"] in STIRS  # noqa: E731
        return any(map(stirs, nodes[i]["a"])) or any(stirs(u) or nodes[u]["op"] == "add" and products(u) == 1 and any(map(stirs, users[u])) for u in users[i])

    rank, seen, two, chain, count = [0] * len(nodes), set(), False, False, 0
    for i, n in enumerate(nodes):  # operands come first in the table
        rank[i] = max((rank[a] for a in n.get("a", ())), default=0)
        if slow(i):
            if mixed(i):
                two, chain, count = two or rank[i] in seen, chain or rank[i] > 0, count + 1
                seen.add(rank[i])
            rank[i] += 1
    if width == 64:
        chain = chain or any(nodes[p["next"]]["w"] == 64 and rank[p["next"]] > 0 for p in phis)
        return count if two and chain else 0
    if not two or max(Counter(rank[i] - 1 for i in range(len(nodes)) if slow(i) and mixed(i)).values()) > FEW_LANES:
        return 0
    every, through = [0] * len(nodes), [0] * len(nodes)  # the carried values that a node depends on, one bit for each, and those with such a product on the way
    for i, n in enumerate(nodes):
        if n["op"] == "phi":
            every[i] = 1 << n["x"]
        for a in n.get("a", ()):
            every[i] |= every[a]
            through[i] |= through[a]
        if slow(i) and mixed(i):
            through[i] |= every[i]
    later = [every[p["next"]] for p in phis]  # what a carried value depends on after any number of turns
    for k in range(len(phis)):
        later = [x | later[k] if x >> k & 1 else x for x in later]
    closed = any(through[p["next"]] >> j & 1 and (i == j or later[j] >> i & 1) for i, p in enumerate(phis) for j in range(len(phis)))
    return count if closed else 0


def byte_assembled_load(contract):
    """Return 64 or 32 if the contract has a 4- or 8-byte OR-reduction tree of shifted 8-bit loads (mirroring `hasByteAssembledLoad` in evis_hints.cpp), else 0."""
    from pare_contract import schema
    nodes = contract["body"]["nodes"]
    if any(n["op"] in schema.IEEE for n in nodes):
        return 0
    number = lambda i: int(nodes[i]["v"]) if nodes[i]["op"] == "const" else None  # noqa: E731

    def byte_term(i, w):
        n = nodes[i]
        shift = 0
        if n["op"] == "shl" and n["w"] == w:
            s = number(n["a"][1])
            if s is None or s < 0 or s >= w or s % 8 != 0:
                return None
            shift, n = s, nodes[n["a"][0]]
        if n["op"] != "zext" or n["w"] != w:
            return None
        src = n["a"][0]
        return (shift, src) if nodes[src]["op"] == "load" and nodes[src]["w"] == 8 else None

    best = 0
    for i, n in enumerate(nodes):
        w = n.get("w")
        if n["op"] != "or" or w not in (32, 64) or w <= best:
            continue
        stack, leaves, seen = [i], [], set()
        while stack and len(leaves) <= 32:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            cn = nodes[cur]
            if cn["op"] == "or" and cn.get("w") == w:
                stack.extend(cn.get("a", ()))
            else:
                leaves.append(cur)
        shifts, loads = set(), set()
        for leaf in leaves:
            if (term := byte_term(leaf, w)) is not None:
                shifts.add(term[0])
                loads.add(term[1])
        if len(shifts) >= 4 and len(loads) >= 4:
            best = w
    return best
