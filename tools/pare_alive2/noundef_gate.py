"""What a claim about a region takes for granted about undef and poison, and whether the contract may be believed at all.

    python3 -B tools/pare_alive2/noundef_gate.py                 the unit tests
    ruling = noundef_gate.judge(contract, claim)                 only reads the JSON
    proof = noundef_gate.gate(region, candidate)                 in place of hacks.gate
    proof = noundef_gate.gate(region, candidate, bb=bb)          the same, and flags that evis_contract.blackboard has settled cost no solver

The checker (verify.py) takes every argument, loaded value and result of a call for one fixed number. In LLVM it can be undef,
which is another number each time it is looked at, or poison. That is safe for most claims, since the program is undefined as soon
as it branches on such a value. It is not safe in these places, and this file looks at nothing else:

  refused    a freeze of a value that may be undef or poison, and the contract does not say so. The checker would take the
             frozen value for the value itself, and two freezes for the same number
  refused    `range`, `nonnull` or `dereferenceable` on a value without `noundef`. A value that breaks it is poison, and a freeze gives any number
  refused    a replacement that computes with an undef or poison of its own. The contract has one word for both, and they are not the same
  requires   something is computed anew from a value that may be undef, and looks at it more than once. "x is initialized"
  requires   a replacement uses a value that may be poison where the original may not have cared: `select c, x, 0` hides a poisoned x
             if c is false, and `c * x` does not. The same words
  requires   the same for what the replacement computes: `select c, x +nuw 1, 0` hides an overflow, and `c * (x +nuw 1)` does not. "is not poison"
  requires   the proof leans on `or disjoint`, and that the two sides are disjoint does not follow from the rest
  requires   the proof leans on an index of insertelement being inside the vector, and that does not follow from the rest

`requires` is for whoever acts on the claim: it holds where these hold. A contract that says nothing about noundef (written
before the plugin did) is taken at its word, which is that nothing is promised.

Only a DeadGuard about an exit or an effect does not mind values that are looked at twice: its condition is branched on,
and a branch on undef is undefined behaviour. A Cover does not either: it is about one machine instruction, and a register holds one
number.
"""
import copy
import dataclasses
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from typing import NamedTuple

LARGEST_VECTOR = 64  # lanes


class Need(NamedTuple):
    kind: str  # "initialized", "defined", "disjoint" or "index"
    nodes: tuple  # the value; the operation; the two sides; the index and the number of lanes
    text: str


class Ruling(NamedTuple):
    refused: tuple = ()  # why the contract cannot be used for this
    requires: tuple = ()  # of Need

    ok = property(lambda self: not self.refused)


# -- reading the contract --------------------------------------------------------------------------

def _entry(c, n):
    """What the contract says about a value from outside, or None if there is no such place in it."""
    op, x = n["op"], n.get("x")
    if op == "call_out":
        nodes = c["body"]["nodes"]
        return next((e for e in c["effects"] if any(nodes[k] is n for k in e.get("returns", ()))), {})
    lists = {"arg": c.get("args") or (c.get("function") or {}).get("args") or [], "livein": c.get("live_ins", []), "phi": c["body"].get("phis", []),
             "load": c["effects"], "mem_result": c["effects"], "oload": (c.get("function") or {}).get("effects", [])}
    return (lists[op][x] if x < len(lists[op]) else {}) if op in lists else None


_SHIFT_OPS = {"shl", "lshr", "ashr", "ushl_sat", "sshl_sat"}  # schema.SHIFTS, which a test compares: the saturating ones have no flag that would say so
_BAD_OPS = {
    "undef", "opaque", "sdiv", "udiv", "srem", "urem",
    "insertelement", "extractelement", "freeze",
    "cttz", "ctlz", "abs",  # poison flag not recorded in contract
}


_PROMISES = {"nnan", "ninf"}  # the fast-math flags that make poison of a value, also on a phi. NaN and Inf are as good as any other number for noundef
_HARMLESS = {"reassoc", "nsz", "arcp", "contract", "afn", "maybe_undef"}  # and flags that make none


def _most(c, i):
    """No value of node i is above this, as far as its last operation says."""
    nodes, n = c["body"]["nodes"], c["body"]["nodes"][i]
    all_ones = (1 << n["w"]) - 1
    if n["op"] == "const":
        return int(n["v"]) & all_ones
    if n["op"] == "zext":
        return (1 << nodes[n["a"][0]]["w"]) - 1
    if n["op"] == "and":
        return min([all_ones, *(int(nodes[k]["v"]) & all_ones for k in n["a"] if nodes[k]["op"] == "const")])
    return all_ones


def _makes_poison(c, n):
    """May this operation give poison where none of its operands is any? A flag is a promise that nobody has checked. Operations on floating
    point count whatever their flags say: older contracts do not have those, and a conversion to an integer can be out of range without any."""
    from pare_contract import schema  # this file is also run by itself, and then finds that package only later
    op = n["op"]
    if n.get("f") or n.get("fmf") or op in _BAD_OPS or op in schema.IEEE:
        return True
    if op in _SHIFT_OPS:
        return _most(c, n["a"][1]) >= n["w"]
    return False


def _safe_phis(c):
    """Greatest fixed point of loop phis guaranteed never undef and never poison by induction over flag-free pure ops and noundef leaves."""
    phis = c["body"].get("phis") or ()
    if not phis:
        return set()
    nodes = c["body"]["nodes"]
    safe = set(range(len(phis)))

    def ok_node(idx, path):
        if idx in path:
            return False
        next_path = path | {idx}
        n = nodes[idx]
        op = n["op"]
        if op in ("const", "iter"):
            return True
        if op == "phi":
            return n["x"] in safe
        if op == "livein":
            e = _entry(c, n) or {}
            if e.get("noundef"):
                return True
            if e.get("def") is not None:
                return ok_node(e["def"], next_path)
            return False
        if "a" not in n:
            return _promised_leaf(c, idx) is True
        return not _makes_poison(c, n) and all(ok_node(k, next_path) for k in n["a"])

    changed = True
    while changed:
        changed = False
        for i in list(safe):
            ph = phis[i]
            if ph.get("noundef"):
                continue
            if _PROMISES.intersection(ph.get("fmf") or ()) or not (ok_node(ph["init"], set()) and ok_node(ph["next"], set())):
                safe.remove(i)
                changed = True
    return safe


def _promised_leaf(c, i):
    n = c["body"]["nodes"][i]
    if n["op"] == "undef":
        return False
    if n["op"] == "load" and c["footprint"]["ranges"][n["x"]]["kind"] == "lut" and c["globals"][c["effects"][n["x"]]["global"]]["bytes"] is not None:
        return True  # the bytes of the table are in the contract
    e = _entry(c, n)
    if e is None:
        return None if n["op"] in ("opaque", "loopout") else True
    if n["op"] == "livein" and not e.get("noundef") and e.get("def") is not None:  # what it is computed from, and by what: `add nuw` of two good values can be poison
        nodes = c["body"]["nodes"]
        return all(not _makes_poison(c, nodes[k]) if "a" in nodes[k] else _promised_leaf(c, k) is True for k in cone(c, [e["def"]]))  # no word on it is no promise
    return bool(e.get("noundef"))


def promised(c, i):
    """Is node i, which nothing here computes, never undef and never poison? None if the contract has no word on it."""
    n = c["body"]["nodes"][i]
    if n["op"] == "phi" and not (_entry(c, n) or {}).get("noundef"):
        if n["x"] in _safe_phis(c):
            return True
    return _promised_leaf(c, i)


def cone(c, roots, through_freeze=True):
    nodes, out, stack = c["body"]["nodes"], set(), [i for i in roots if i is not None and i >= 0]
    while stack:
        i = stack.pop()
        if i not in out:
            out.add(i)
            stack += nodes[i].get("a", ()) if through_freeze or nodes[i]["op"] != "freeze" else ()
    return out


def results(c):
    """The nodes that say what the region does."""
    out = [p["next"] for p in c["body"].get("phis", ())] + [p["init"] for p in c["body"].get("phis", ())]
    for e in c["effects"]:
        out += [e.get(k) for k in ("guard", "addr", "value" if e["kind"] == "store" else None, "val", "len", "dst", "src", "ptr", "lhs", "rhs") if k] + e.get("args", []) + e.get("exits", [])
    for x in c["exits"]:
        out += [x["cond"], *x.get("values", ()), *(k for ks in x.get("live_outs", ()) for k in (ks if isinstance(ks, list) else [ks]))]
    return [i for i in out if i is not None]


def uses(c, roots):
    """How often each node below the roots is looked at."""
    count = Counter(roots)
    for i in cone(c, roots):
        count.update(c["body"]["nodes"][i].get("a", ()))
    return count


def name(c, i):
    n = c["body"]["nodes"][i]
    e = _entry(c, n) or {}
    return f"{ {'arg': 'argument', 'livein': 'live-in', 'phi': 'carried value'}.get(n['op'], n['op'])} {n.get('x')}" + (f" (%{e['name']})" if e.get("name") else "")


# -- the rules -------------------------------------------------------------------------------------

def unmarked_freezes(c):
    """Freezes that the checker would see through although there may be nothing to see."""
    nodes, out, count = c["body"]["nodes"], [], None
    sure = {i for i, when in c["body"].get("no_poison_facts", ()) if nodes[when]["op"] == "const" and int(nodes[when]["v"])}  # else the program is undefined
    speaks = any("noundef" in x for x in (*c.get("args", ()), *c.get("live_ins", ()), *c["effects"], *c["body"].get("phis", ())))

    def open_(k):  # may a freeze of node k find nothing, because of what this node does?
        n = nodes[k]
        if n["op"] == "opaque":
            return c["body"]["opaque"][n["x"]] != "alloca"  # the address of a stack slot is one
        return n["op"] == "undef" or n["op"] != "freeze" and k not in sure and _makes_poison(c, n)
    for i, n in enumerate(nodes):
        if n["op"] != "freeze" or "maybe_undef" in nodes[n["a"][0]].get("f", ()):
            continue
        below = cone(c, n["a"], through_freeze=False)
        for k in sorted(below):
            if "a" not in nodes[k] and nodes[k]["op"] != "undef" and (promised(c, k) is False or promised(c, k) is None and not speaks):
                out.append(f"node {i} freezes {name(c, k)}, which may be undef or poison, and is not marked")
                break
        else:
            count = count or uses(c, results(c))
            if "x" not in n and count[i] > 1 and any(map(open_, below)):
                out.append(f"node {i} has no number and is used {count[i]} times: it may be more than one freeze")
    return out


def broken_promises(c):
    out = []
    for what, xs in (("argument", c.get("args") or (c.get("function") or {}).get("args") or ()), ("live-in", c.get("live_ins", ()))):
        for i, x in enumerate(xs):
            said = [k for k in ("range", "nonnull", "dereferenceable", "dereferenceable_or_null") if x.get(k)]
            if said and not x.get("noundef"):
                out.append(f"{what} {i} has {' and '.join(said)} without noundef: a value that breaks it is poison and not undefined behaviour")
    return out


def looked_at_twice(c, roots):
    """An `undef` that the contract has itself is not among them. In what is there already, one number for all its uses is as good as any other. A
    replacement must not have any, see `_judge`."""
    nodes, count = c["body"]["nodes"], uses(c, roots)
    return [Need("initialized", (i,), f"{name(c, i)} is initialized: it is used {count[i]} times and may be undef")
            for i in sorted(count) if count[i] > 1 and "a" not in nodes[i] and nodes[i]["op"] != "undef" and promised(c, i) is False]


MOST_WAYS = 2000


def numbers(c, same):
    """One number for each node. `same` gives equal terms of both contracts the same one, whatever flags they have. A load is told by its address and by
    what was written before it. Its place among the effects says nothing: that is another one as soon as the replacement looks into a table."""
    out, effects = [], c["effects"]

    def told(e, keys):
        found = [(k, e[k]) for k in keys if e.get(k) is not None]
        return (e["kind"], e.get("bytes"), *((k, out[i]) for k, i in found)) if all(i < len(out) for _, i in found) else None

    def which(n):
        x = n.get("x")
        if n["op"] == "global":
            return json.dumps(c["globals"][x], sort_keys=True)
        if n["op"] not in ("load", "mem_result"):
            return x
        e = effects[x]
        way = [told(e, ("addr",) if n["op"] == "load" else ("ptr", "lhs", "rhs", "src", "val", "len"))]
        way += [told(w, ("guard", "addr", "value", "val", "len", "dst", "src", "ptr", "lhs", "rhs")) for w in effects if w["kind"] != "load" and w["ord"] < e["ord"]]
        return tuple(way) if None not in way else ("nothing else is this", id(c), x)
    for n in c["body"]["nodes"]:
        out.append(same.setdefault((n["op"], n["w"], which(n), n.get("v"), *(out[k] for k in n.get("a", ()))), len(same)))
    return out


def own_poison(c, i):
    """What can make node i poison although nothing that it is computed from is: its flags, and "" for what the operation itself asks for."""
    n = c["body"]["nodes"][i]
    if "a" not in n or n["op"] == "freeze":
        return []
    bare = {k: v for k, v in n.items() if k not in ("f", "fmf")}
    return [f for f in (*n.get("f", ()), *(n.get("fmf") or ())) if f not in _HARMLESS] + [""] * _makes_poison(c, bare)


def ways(c, root, number, careful, given=frozenset()):
    """{leaf, or what can make a node poison: under which conditions of `select`s this value looks at it}, each a set of (condition, side) and
    more than `given`. `number`: see `numbers`. `careful`: an `and` or `or` of conditions may have been a select in LLVM, so nothing is said
    about its sides."""
    nodes, out = c["body"]["nodes"], {}
    stack, seen = [(root, given)], set()
    while stack and len(seen) < MOST_WAYS:
        i, when = stack.pop()
        n = nodes[i]
        if (i, when) in seen or n["op"] == "freeze" or careful and n["w"] == 1 and n["op"] in ("and", "or"):
            continue
        seen.add((i, when))
        for flag in own_poison(c, i):
            out.setdefault(("made", number[i], flag), {})[when] = i
        if "a" not in n:
            out.setdefault(("leaf", number[i]), {})[when] = i
        elif n["op"] == "ite":
            stack += [(n["a"][0], when), *((k, when | {(number[n["a"][0]], side)}) for side, k in enumerate(n["a"][1:]))]
        else:
            stack += [(k, when) for k in n["a"]]
    return out, not stack


def places(c, number):
    """[(which place it is, node, the conditions under which it is looked at)] for everything in `results`. Places of two contracts are the same if they
    have the same name: a result is told by its position, an access to memory by its kind and address."""
    nodes, out, count = c["body"]["nodes"], [], Counter()

    def if_(k):
        return frozenset() if nodes[k]["op"] == "const" and int(nodes[k]["v"]) else frozenset({(number[k], 0)})  # as the first side of a select

    def add(what, x, when):
        out.extend(((*what, j), i, when) for j, i in enumerate(x if isinstance(x, (list, tuple)) else [x]) if i is not None)
    for i, p in enumerate(c["body"].get("phis", ())):
        add(("phi", i, "next"), p["next"], frozenset())
        add(("phi", i, "init"), p["init"], frozenset())
    for e in c["effects"]:
        at = (e["kind"], *(number[e[k]] for k in ("addr", "dst", "src", "ptr", "lhs", "rhs") if k in e))
        count[at] += 1
        add(("effect", at, count[at], "guard"), e["guard"], frozenset())
        for k in ("addr", "value" if e["kind"] == "store" else None, "val", "len", "dst", "src", "ptr", "lhs", "rhs", "args", "exits"):
            if k in e:
                add(("effect", at, count[at], k), e[k], if_(e["guard"]))
    for x in c["exits"]:
        count[x["target_kind"]] += 1
        add(("exit", x["target_kind"], count[x["target_kind"]], "cond"), x["cond"], frozenset())
        add(("exit", x["target_kind"], "values"), x.get("values", ()), if_(x["cond"]))  # whichever of these exits it is
        add(("exit", x["target_kind"], "live_outs"), [k for ks in x.get("live_outs", ()) for k in (ks if isinstance(ks, list) else [ks])], if_(x["cond"]))
    return out


def lets_through(c, other):
    """What may be poison, and `other` lets it into a result where c may not look at it: values from outside, and operations that can make poison of good
    numbers. An operation of `other` is as good as the same one in c with the same flags. What c branches on first spoils everything."""
    same, bad = {}, set()
    mine, theirs = numbers(c, same), numbers(other, same)
    first = min(c["exits"], key=lambda x: x["ord"])["cond"] if c["exits"] else None
    always, old = ways(c, first, mine, True)[0] if first is not None else {}, {}
    for i, when in c["body"].get("no_poison_facts", ()):  # were it poison, the program would be undefined
        if c["body"]["nodes"][when].get("v") == "1":
            for flag in own_poison(c, i):
                always.setdefault(("made", mine[i], flag), {})[frozenset()] = i
    for place, r, given in places(c, mine):
        for leaf, looks in ways(c, r, mine, True, given)[0].items():
            old.setdefault((place, leaf), set()).update(looks)
    for place, s, given in places(other, theirs):
        found, all_of_them = ways(other, s, theirs, False, given)
        if not all_of_them:
            bad |= cone(other, [s], through_freeze=False)
            continue
        for leaf, looks in found.items():
            known = [*always.get(leaf, ()), *old.get((place, leaf), ())]
            bad |= {i for w, i in looks.items() if not any(x <= w for x in known)}
    nodes, out = other["body"]["nodes"], []
    for i in sorted(bad):
        if "a" not in nodes[i]:
            if promised(other, i) is False:
                out.append(Need("initialized", (i,), f"{name(other, i)} is initialized: it may be poison, and the original may not look at it"))
        elif own := own_poison(other, i):
            out.append(Need("defined", (i,), f"node {i} is not poison: it is `{' '.join([nodes[i]['op'], *filter(None, own)])}`, and the original may not look at it"))
    return out


def _kind(claim):
    return claim.get("claim") if isinstance(claim, dict) else type(claim).__name__


def _get(claim, key):
    return claim.get(key) if isinstance(claim, dict) else getattr(claim, key)


def judge(c, claim=None):
    """What can be said from the JSON alone. `claim` is one of hacks.py or laws.py, or its words (`hacks.in_words`). What cannot be read
    is refused."""
    try:
        return _judge(c, claim)
    except (KeyError, TypeError, IndexError, ValueError, AttributeError) as e:
        return Ruling((f"this is not a contract or not a claim: {type(e).__name__} {e}",), ())


def _judge(c, claim):
    refused = unmarked_freezes(c) + broken_promises(c)
    kind = _kind(claim) if claim is not None else None
    if kind == "SameAs":  # the other contract is what will be computed
        other = _get(claim, "contract")
        refused += [f"the replacement: {x}" for x in unmarked_freezes(other) + broken_promises(other)]
        refused += [f"the replacement: node {i} is undef or poison, and the contract does not say which"
                    for i in sorted(cone(other, results(other))) if other["body"]["nodes"][i]["op"] == "undef"]
        needs = looked_at_twice(other, results(other))
        needs += [n for n in lets_through(c, other) if n.nodes not in {x.nodes for x in needs}]
    elif kind == "Cover" or kind == "DeadGuard" and _get(claim, "what") != "node":
        needs = []
    else:
        needs = looked_at_twice(c, [_get(claim, "index")] if kind == "DeadGuard" else results(c))
    return Ruling(tuple(refused), tuple(needs))


# -- what a proof leans on ---------------------------------------------------------------------------

def overlaps(c):
    """[(node, flag, the condition as nodes to add, Need)] for each `or disjoint`."""
    out = []
    for i, n in enumerate(c["body"]["nodes"]):
        if n["op"] == "or" and "disjoint" in n.get("f", ()):
            a, b = n["a"]
            both = {"op": "and", "w": n["w"], "a": [a, b]}
            out.append((i, "disjoint", lambda at, w=n["w"], both=both: [both, {"op": "const", "w": w, "v": "0"}, {"op": "eq", "w": 1, "a": [at, at + 1]}],
                        Need("disjoint", (a, b), f"node {a} & node {b} == 0: node {i} is an `or disjoint` of them")))
    return out


def indexes(c):
    """The same for each index of an insertelement: the plugin compares `index + (2^w - lanes)`, which must not wrap, with constants."""
    nodes, out = c["body"]["nodes"], []
    value = lambda k: int(nodes[k]["v"]) % (1 << nodes[k]["w"]) if nodes[k]["op"] == "const" else None  # noqa: E731
    for i, n in enumerate(nodes):
        if n["op"] != "add" or n.get("f") != ["nuw"] or value(n["a"][1]) is None:
            continue
        w, (at, up) = n["w"], n["a"]
        lanes = (1 << w) - value(up)
        asked = [value(m["a"][1]) for m in nodes if m["op"] == "eq" and m["a"][0] == i]
        if 1 < lanes <= LARGEST_VECTOR and asked and all(v is not None and v >= value(up) for v in asked):
            out.append((i, "nuw", lambda new, w=w, at=at, lanes=lanes: [{"op": "const", "w": w, "v": str(lanes)}, {"op": "ult", "w": 1, "a": [at, new]}],
                        Need("index", (at, lanes), f"node {at} < {lanes}: it is an index into a vector of {lanes} lanes")))
    return out


def without(c, flags):
    """The contract without these flags, [(node, flag)]: nothing follows from them any more."""
    c = {**c, "body": {**c["body"], "nodes": list(c["body"]["nodes"])}}
    for i, flag in flags:
        n = dict(c["body"]["nodes"][i])
        n["f"] = [f for f in n["f"] if f != flag]
        if not n["f"]:
            del n["f"]
        c["body"]["nodes"][i] = n
    c["body"]["no_poison_facts"] = [[i, g] for i, g in c["body"]["no_poison_facts"] if "f" in c["body"]["nodes"][i]]
    return c


def plus(c, new):
    """The contract with more nodes at the end, and the number of the last one."""
    at = len(c["body"]["nodes"])
    return {**c, "body": {**c["body"], "nodes": [*c["body"]["nodes"], *new(at)]}}, at + len(new(at)) - 1


DISJOINT, INDEX = "zero_smt:known_bits_disjoint", "zero_smt:vec_index_range"  # why a flag needs no solver
AUDIT = Counter()  # under verify.STRICT_SMT: "agreed" or "open" for each flag that needs no solver, and what both solvers said about it


class Disagreement(AssertionError):
    """The blackboard says that a flag always holds, and there is an input for which it does not."""


def discharged(region, bb):
    """{node: evidence}: flags of `overlaps` and `indexes` that hold whatever anybody promised. `bb` is the blackboard of this very contract. Its
    bounds hold if what the contract says about itself is true, so that has to be proved first. They never use the flags they are about.
    A blackboard that was told something about the regions below, `child_summaries`, settles nothing: nobody has proved that here, nor that this
    region keeps what they take for granted."""
    if bb is None or not bb.usable or bb.child_summaries or bb.digest != region.digest or not region.check().ok:
        return {}
    return {**dict.fromkeys(bb.noundef.disjoint_or_discharged, DISJOINT), **dict.fromkeys(bb.noundef.vec_index_discharged, INDEX)}


def _told(c, i):
    """Does the blackboard know more about node i than a question about it says? Then a sample input need not be one that can occur: bounds of a
    carried value come from all turns so far, those of a live-in or a result from where it was computed, and samples do not keep to ranges."""
    nodes = c["body"]["nodes"]
    return any(n["op"] in ("loopout", "call_out") or e and (e.get("range") or e.get("def") is not None or n["op"] == "phi" and e.get("affine") is None)
               for n in (nodes[k] for k in cone(c, [i]) if "a" not in nodes[k]) for e in [_entry(c, n)])


def audit(asked, known, bare):
    """Asks both solvers about each flag of `known`, with none of the promises in the contract. "agreed": both have proved it. "open": they have
    not, and it rests on something that the question does not say, see `_told`. If there is an input that breaks any other, somebody is wrong."""
    from pare_contract import laws, verify
    true = verify.check_self(bare).ok  # what it says about itself, without the flags: every proof below begins with that
    for i, _, condition, need in asked:
        if i in known:
            longer, last = plus(bare, condition)
            claim = laws.DeadGuard("node", last, 1)
            answer = laws.check(longer, claim)
            if answer.reason.startswith("malformed"):  # an error on the way. Nobody has said anything about the flag then
                raise RuntimeError(f"{need.text}: {answer.reason}")
            if true and answer.ok:
                AUDIT["agreed", known[i]] += 1
            elif not _told(bare, i) and not laws.check(longer, claim, sure=False).ok:
                raise Disagreement(f"{need.text}: {known[i]}, and a sample input says otherwise")
            else:
                AUDIT["open", known[i]] += 1


def leans_on(region, candidate, ask, bb=None):
    """The Needs of a claim that was proved: a smallest set of these flags that the proof cannot do without, and of those the ones
    that do not follow from the rest of the contract. With `bb`, see `discharged`, only flags that it leaves open are asked about, and if there
    are none, nothing is. Under verify.STRICT_SMT all of them are asked about, and what `bb` says is compared with that."""
    from pare_contract import laws, verify
    c = region.contract
    asked = overlaps(c) + indexes(c)
    known = discharged(region, bb) if asked else {}

    def again(contract, claim):
        other = copy.copy(region)
        other.contract = contract
        return ask(other, dataclasses.replace(candidate, claim=claim)).proved
    if known and verify.STRICT_SMT:
        audit(asked, known, without(c, [(i, flag) for i, flag, _, _ in asked]))
    elif known:
        asked = [x for x in asked if x[0] not in known]
    bare = without(c, [(i, flag) for i, flag, _, _ in asked])
    if not asked or again(bare, candidate.claim):
        return ()
    gone, needs = [], []
    for i, flag, condition, need in asked:
        if again(without(c, [*gone, (i, flag)]), candidate.claim):
            gone.append((i, flag))
            continue
        longer, last = plus(bare, condition)
        if not again(longer, laws.DeadGuard("node", last, 1)):
            needs.append(need)
    return tuple(needs)


def gate(region, candidate, ask=None, bb=None):
    """hacks.gate, and what it does not look at. The answer is a hacks.ProofResult, with every Need in `requires`. `bb`: see `leans_on`. If
    nobody gives one, it is the one that a search in compile mode has left with the region."""
    from pare_contract import hacks
    bb = bb or hacks.blackboard.attached(region)
    ask = ask or hacks.gate
    ruling = judge(region.contract, candidate.claim)
    if not ruling.ok:
        return hacks.ProofResult(False, "undef and poison: " + "; ".join(ruling.refused[:3]), region.id, region.digest, candidate)
    p = ask(region, candidate)
    if not p.proved:
        return p
    needs = (*ruling.requires, *leans_on(region, candidate, ask, bb))
    return dataclasses.replace(p, requires=(*p.requires, *(n.text for n in needs))) if needs else p


# -- tests -----------------------------------------------------------------------------------------

class Rules(unittest.TestCase):
    ARG = {"w": 8, "ptr": False, "nonnull": False, "noundef": True, "noalias": False, "readonly": False, "dereferenceable": 0}

    def sketch(self, **more):
        import types
        from pare_contract import hacks
        return hacks.Sketch(types.SimpleNamespace(contract={"args": [{**self.ARG, **more}]}, id="rules"))

    def flagged(self, s, op, a, b, *flags, w=8):
        s.nodes.append({"op": op, "w": w, "a": [a, b], "f": list(flags)})
        return len(s.nodes) - 1

    def freeze(self, s, i, x=None):
        s.nodes.append({"op": "freeze", "w": s.nodes[i]["w"], "a": [i], **({} if x is None else {"x": x})})
        return len(s.nodes) - 1

    def ruling(self, contract, *claim):
        from pare_contract import hacks, laws, region
        r = region.RegionContract(contract)
        return gate(r, hacks.Candidate("test", laws.DeadGuard(*claim)))

    def test_a_freeze_of_what_may_be_undef(self):
        for noundef in (True, False):
            s = self.sketch(noundef=noundef)
            f, g = self.freeze(s, s.arg(0), 0), self.freeze(s, s.arg(0), 1)
            p = self.ruling(s.contract([f], s.node("ne", 1, f, g)), "exit", 1, 0)
            self.assertEqual(p.proved, noundef, p.reason)
            self.assertEqual("is not marked" in p.reason, not noundef, p.reason)

    def test_the_mark(self):
        """With it the checker gives each freeze a value of its own: one is equal to itself, two are not."""
        for two in (False, True):
            s = self.sketch(noundef=False)
            x = self.flagged(s, "smax", s.arg(0), s.const(8, 128), "inbounds", "maybe_undef")
            f, g = self.freeze(s, x, 0), self.freeze(s, x, 1)
            p = self.ruling(s.contract([f], s.node("ne", 1, s.node("add", 8, f, s.const(8, 1)), s.node("add", 8, g if two else f, s.const(8, 1)))), "exit", 1, 0)
            self.assertEqual((p.proved, judge(s.contract([f])).refused), (not two, ()), p.reason)

    def test_a_freeze_without_a_number(self):
        for x in (None, 0):
            s = self.sketch()
            f = self.freeze(s, self.flagged(s, "add", s.arg(0), s.const(8, 1), "nsw"), x)
            c = s.contract([s.node("xor", 8, f, s.node("shl", 8, f, s.const(8, 1)))])
            self.assertEqual(len(judge(c).refused), x is None)
            if x is None:  # were the sum poison, the program would be undefined: then all its freezes are the sum
                sum_ = s.nodes[f]["a"][0]
                c["body"]["no_poison_facts"] = [[sum_, s.const(1, 1)]]
                self.assertEqual(judge(c).refused, ())
                c["body"]["no_poison_facts"] = [[sum_, s.node("eq", 1, s.arg(0), s.const(8, 3))]]  # only sometimes
                self.assertEqual(len(judge(c).refused), 1)

    def test_what_is_no_contract(self):
        """It is refused, whatever is missing."""
        from pare_contract import hacks
        s = self.sketch()
        c = s.contract([s.arg(0)])
        for other in ({}, {"body": {}}, {**c, "effects": None}, {**c, "body": {**c["body"], "nodes": []}}, None):
            self.assertFalse(judge(c, hacks.SameAs(other)).ok, other)
        self.assertTrue(judge(c, hacks.SameAs(c)).ok)

    def test_a_range_without_noundef(self):
        for noundef in (True, False):
            s = self.sketch(noundef=noundef, range=["0", "100"])
            c = s.contract([s.arg(0)], s.node("ult", 1, s.const(8, 99), s.arg(0)))
            self.assertEqual(self.ruling(c, "exit", 1, 0).proved, noundef)

    def test_a_value_looked_at_twice(self):
        """2 * x may become x + x only if x is one number."""
        from pare_contract import hacks, region
        for noundef in (True, False):
            s, t = self.sketch(noundef=noundef), self.sketch(noundef=noundef)
            c, d = s.contract([s.node("shl", 8, s.arg(0), s.const(8, 1))]), t.contract([t.node("add", 8, t.arg(0), t.arg(0))])
            for one, other, needs in ((c, d, not noundef), (d, c, False)):
                p = gate(region.RegionContract(one), hacks.Candidate("test", hacks.SameAs(other)))
                self.assertTrue(p.proved, p.reason)
                self.assertEqual(any("argument 0 is initialized" in x for x in p.requires), needs, p.requires)

    def masked(self, noundef):
        """Two contracts with the same numbers: x where k < 7 and 0 elsewhere, as a select and as a mask."""
        import types
        from pare_contract import hacks
        args, out = [{**self.ARG, "noundef": noundef}, self.ARG], []
        for mask in (False, True):
            s = hacks.Sketch(types.SimpleNamespace(contract={"args": args}, id="rules"))
            low = s.node("ult", 1, s.arg(1), s.const(8, 7))
            out.append(s.contract([s.node("and", 8, s.node("sext", 8, low), s.arg(0)) if mask else s.node("ite", 8, low, s.arg(0), s.const(8, 0))]))
        return out

    def test_a_select_that_becomes_a_mask(self):
        """A select hides a poisoned x where it does not take it, and the mask does not. The other way round nothing is lost."""
        from pare_contract import hacks, independent_smt, region
        for noundef in (True, False):
            select, mask = self.masked(noundef)
            for one, other, needs in ((select, mask, not noundef), (mask, select, False), (select, select, False)):
                p = gate(region.RegionContract(one), hacks.Candidate("test", hacks.SameAs(other)))
                self.assertTrue(p.proved, p.reason)
                self.assertEqual(any("argument 0 is initialized" in x for x in p.requires), needs, p.requires)
                q = independent_smt.Claims(one)
                self.assertEqual(q.check("SameAs", {"contract": other})[0], "agreed")
                self.assertEqual(q.needs, ["arg 0 is initialized"] if needs else [])

    def test_what_a_disjoint_or_promises(self):
        """The two sides are apart because the program would be undefined otherwise. Or because they are, and then nobody has to say so."""
        for shift in (0, 1):
            s = self.sketch()
            x = s.node("shl", 8, s.arg(0), s.const(8, 1)) if shift else s.arg(0)
            y = self.flagged(s, "or", x, s.const(8, 1), "disjoint")
            c = s.contract([y], s.node("ne", 1, y, s.node("add", 8, x, s.const(8, 1))))
            c["body"]["no_poison_facts"] = [[y, s.node("const", 1, v="1")]]
            c["body"]["nodes"] = s.nodes
            p = self.ruling(c, "exit", 1, 0)
            self.assertTrue(p.proved, p.reason)
            self.assertEqual(any("or disjoint" in t for t in p.requires), not shift, p.requires)

    def test_one_of_two_is_enough(self):
        s = self.sketch()
        a, b = (self.flagged(s, "or", s.arg(0), s.const(8, k), "disjoint") for k in (1, 3))
        c = s.contract([s.node("add", 8, a, b)], s.node("eq", 1, s.node("and", 8, s.arg(0), s.const(8, 1)), s.const(8, 1)))
        c["body"]["no_poison_facts"] = [[i, s.node("const", 1, v="1")] for i in (a, b)]
        c["body"]["nodes"] = s.nodes
        p = self.ruling(c, "exit", 1, 0)
        self.assertTrue(p.proved, p.reason)
        self.assertEqual(len(p.requires), 1, p.requires)

    def test_an_index_past_the_end(self):
        for most in (4, 9):
            s = self.sketch(range=["0", str(most)])
            at = self.flagged(s, "add", s.arg(0), s.const(8, 252), "nuw")
            lane = s.node("ite", 8, s.node("eq", 1, at, s.const(8, 253)), s.const(8, 7), s.const(8, 9))
            c = s.contract([lane], s.node("ult", 1, s.const(8, 3), s.arg(0)))
            c["body"]["no_poison_facts"] = [[at, s.node("const", 1, v="1")]]
            c["body"]["nodes"] = s.nodes
            p = self.ruling(c, "exit", 1, 0)
            self.assertTrue(p.proved, p.reason)
            self.assertEqual(any("vector of 4 lanes" in t for t in p.requires), most > 4, p.requires)


if __name__ == "__main__":
    import ctypes
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    unittest.main()
