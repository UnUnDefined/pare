"""Read RegionContract JSON and re-check its structure without trusting the plugin.

A region is a loop, a whole function without loops, or a whole function whose loops are steps of their
own. A contract that claims to be complete is refused here unless every instruction has a role, every
node reference resolves to an earlier node of the right width, and program order is a total order.
Whether its claims are true is verify.check_self's question.

`region_mode` "guarded_fast_path" marks a region that is described only up to a call without a contract.
Each way to such a call is an exit of kind "fallback", and its condition is in `fallback_guard`. Such a
contract is complete for the fast path alone. `full` tells the two apart, and nothing may count or use
one as the other.
"""
import functools
import hashlib
import json
from pathlib import Path

REGION = "pare.region_contract.v2"
SUMMARY = "pare.process_summary.v1"
POST_OPT = "pare.llvm_post_opt.v1"

# op -> (argument widths, result width), W = the node's own width, "*" = any, "=" = same as each other
OPS = {}
for _op in ("add sub mul udiv sdiv urem srem shl lshr ashr and or xor umin umax smin smax uadd_sat usub_sat sadd_sat ssub_sat "
            "ushl_sat sshl_sat").split():
    OPS[_op] = "WW"
for _op in "eq ne ult ule ugt uge slt sle sgt sge uadd_ov usub_ov umul_ov sadd_ov ssub_ov smul_ov".split():
    OPS[_op] = "=="
for _op in "abs ctpop ctlz cttz bswap bitreverse freeze not".split():
    OPS[_op] = "W"
for _op in "zext sext trunc".split():
    OPS[_op] = "*"
OPS.update(fshl="WWW", fshr="WWW", ite="1WW", gep="WW", crc32c="W*")
# IEEE-754 numbers as their bits. Each such node lists its fast-math flags in `fmf`, [] if there are none. Not in OPS:
# those are the operators on integers, which formulas and the checker know.
IEEE = {}
for _op in "fadd fsub fmul fdiv frem minnum maxnum minimum maximum minimumnum maximumnum copysign".split():
    IEEE[_op] = "WW"
for _op in "fneg fabs sqrt ffloor fceil ftrunc fround froundeven".split():
    IEEE[_op] = "W"
for _op in "sitofp uitofp fptosi fptoui fptosi_sat fptoui_sat fpext fptrunc".split():
    IEEE[_op] = "*"
IEEE.update(fma="WWW", fmuladd="WWW", fcmp="==")
FAST = {"reassoc", "nnan", "ninf", "nsz", "arcp", "contract", "afn"}
PREDICATES = {"oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "ugt", "uge", "ult", "ule", "une", "uno"}
LEAVES = {"const", "livein", "phi", "load", "iter", "global", "undef", "arg", "opaque", "oload", "loopout", "exit",
          "mem_result", "call_exit", "call_out"}

# What an instruction with this role must have done: effect kinds, and whether exactly one of them.
ACTS = {"load": ({"load"}, True), "store": ({"store"}, True), "split_load": ({"load"}, False), "split_store": ({"store"}, False),
        "bulk": ({"load", "store", "bulk_copy_disjoint", "bulk_copy_overlap", "bulk_fill"}, False),
        "compare": ({"load", "mem_compare", "mem_find"}, False)}
CALLS = {"loop_call", "fn_call"}  # another region runs as one step: a nested loop, or a function of the module
KINDS = {"loop", "acyclic_function", "function", "straight_block"}  # the last one has loops
ROLES = {"phi", "inner_phi", "merge", "term", "address", "assume", "lifetime", "noalias_scope", "debug", "branch", "exit",
         "hint", "child", "panic_path", "alloca", "return", "call", "inlined_call", "fallback_path", *ACTS}

COPIES = {"bulk_copy_disjoint", "bulk_copy_overlap"}
BULK = COPIES | {"bulk_fill"}
# Where the bytes a region touches can lie. The first group bounds the whole region, the second does not.
EXTENT = {"affine", "invariant", "lut", "bounded_object", "bounded_range", "bounded_symbolic"}
NO_EXTENT = {"monotonic_cursor", "in_object", "opaque_addr"}


class SchemaError(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise SchemaError(message)


class Stream:
    """One address of an effect: `size` bytes, or as many as the term `length` says."""
    __slots__ = ("write", "addr", "size", "length", "range", "object", "offset", "glob")

    def __init__(self, write, addr, size, length, r, obj, offset, glob):
        self.write, self.addr, self.size, self.length = write, addr, size, length
        self.range, self.object, self.offset, self.glob = r, obj, offset, glob


def streams(e, r):
    """The addresses one effect uses, each with its own footprint record. A call has none."""
    kind = e["kind"]
    if kind in CALLS:
        return []
    first = (r, e["object"], e["object_offset"], e["global"])
    if kind in ("load", "store"):
        return [Stream(kind == "store", e["addr"], e["bytes"], None, *first)]
    out = [Stream(kind in BULK, e[{"mem_compare": "lhs", "mem_find": "ptr"}.get(kind, "dst")], None, e["len"], *first)]
    if kind in COPIES or kind == "mem_compare":
        out.append(Stream(False, e["src" if kind in COPIES else "rhs"], None, e["len"], r["second"],
                          e["second_object"], e["second_object_offset"], e["second_global"]))
    return out


def writes(e):
    return e["kind"] == "store" or e["kind"] in BULK or (e["kind"] in CALLS and bool(e["writes"]))


def global_name(c, x):
    """What tells global x of the contract from all others. Its name, but the constants of a release build often have
    none. Such a one is the same as itself in the same region and as nothing else, whatever it contains."""
    g = c["globals"][x]
    if g["name"]:
        return g["name"]
    m = c.get("metadata", {})
    said = json.dumps([m.get("module"), m.get("region_id"), x, g], sort_keys=True)
    return "\0unnamed " + hashlib.sha256(said.encode()).hexdigest()[:32]  # no name in LLVM contains a zero byte


def guarded(c):
    """Is this only the fast path of a region?"""
    return c.get("region_mode") == "guarded_fast_path"


def full(c):
    """Everything the region does, whatever happens."""
    return c["contract_complete"] and not guarded(c)


def results(e):
    """The nodes that stand for what a call gives back, in order: which way it left, then values."""
    return [*e["selectors"], *(e["returns"] if e["kind"] == "fn_call" else (o[0] for o in e["outs"]))]


def check_operator(op, w, got, where):
    """The widths `got` of the operands fit the operator and its result of w bits."""
    for shape, g in zip(OPS[op], got):
        need(shape != "W" or g == w, f"{where}: {op} operand width")
        need(shape != "1" or g == 1, f"{where}: {op} condition width")
    if OPS[op] == "==":
        need(w == 1 and got[0] == got[1], f"{where}: {op} widths")
    if op in ("zext", "sext"):
        need(got[0] < w, f"{where}: {op} must widen")
    if op == "trunc":
        need(got[0] > w, f"{where}: trunc must narrow")
    if op == "crc32c":
        need(w == 32 and got[1] in (8, 16, 32, 64), f"{where}: crc32c widths")


LOOSE = {"nuw", "nsw", "exact", "disjoint", "nneg", "samesign", "inbounds"}  # flags that make poison where they do not hold
SHIFTS = {"shl", "lshr", "ashr", "ushl_sat", "sshl_sat"}  # poison if the amount is too large


def unsure(c):
    """The `freeze` nodes that may stand for any value, because what they freeze may be poison or undefined. Read off the contract without a
    solver, for those who translate it a second time. In doubt the answer is yes: a flag that is not known to hold in every turn, a shift by an
    unknown amount, and what the contract does not write down (abs, ctlz and cttz can come with a promise). Loads, arguments and results of
    calls count as values."""
    nodes, live = c["body"]["nodes"], c.get("live_ins", ())
    kept = {i for i, g in c["body"]["no_poison_facts"] if nodes[g].get("v") == "1"}

    def open_(top):
        seen, stack = set(), [(top, True)]
        while stack:
            i, inside = stack.pop()
            if (i, inside) in seen:
                continue
            seen.add((i, inside))
            n = nodes[i]
            op, a = n["op"], n.get("a", ())
            if op == "livein" and live[n["x"]]["def"] is not None:
                stack.append((live[n["x"]]["def"], False))  # before the loop, where the facts about a turn say nothing
            if op == "freeze" or inside and i in kept:
                continue
            by = nodes[a[1]] if op in SHIFTS else None
            if op == "undef" or op in IEEE or op in ("abs", "ctlz", "cttz") or LOOSE.intersection(n.get("f", ())) or by and not (by["op"] == "const" and int(by["v"]) < n["w"]):
                return True
            stack += [(k, inside) for k in a]
        return False
    return {i for i, n in enumerate(nodes) if n["op"] == "freeze" and open_(n["a"][0])}


def has_float(c):
    """Does it compute with floating point? The checker takes such a result for any value at all, new each time."""
    return any(n["op"] in IEEE for n in c.get("body", {}).get("nodes", ()))


def straight(c):
    """Is it code without loops: a whole function, or a piece of one between its loops?"""
    return c["kind"] in ("acyclic_function", "straight_block")


def check_ieee(c, i, n, got):
    """A floating-point term says so, has a format, and lists its fast-math flags."""
    op, w = n["op"], n["w"]
    fmf = n.get("fmf")
    need(fmf is None or (len(set(fmf)) == len(fmf) and set(fmf) <= FAST), f"node {i}: fast-math flags")
    if op not in IEEE:
        need("pred" not in n and (fmf is None or op == "ite"), f"node {i}: {op} with floating-point attributes")
        return
    need(len(got) == len(IEEE[op]) and all(g == w for shape, g in zip(IEEE[op], got) if shape == "W"), f"node {i}: {op} operands")
    need(op != "fcmp" or w == 1 and got[0] == got[1], f"node {i}: fcmp widths")
    need(c["metadata"].get("has_float") is True and fmf is not None, f"node {i}: undeclared floating point")
    need((n.get("pred") in PREDICATES) == (op == "fcmp"), f"node {i}: predicate")
    for bits in [got[0]] * (op not in ("sitofp", "uitofp")) + [w] * (op != "fcmp" and not op.startswith("fpto")):
        need(bits in (16, 32, 64), f"node {i}: no format of {bits} bits")
    need(op != "fpext" or got[0] < w, f"node {i}: fpext must widen")
    need(op != "fptrunc" or got[0] > w, f"node {i}: fptrunc must narrow")


def check_undef(c, poisoned, used):
    """Undefined values that decide something are declared."""
    starts = [p["init"] for p in c["body"].get("phis", ())]
    need(c["metadata"]["undef_decides"] or not poisoned.intersection(used), "an undefined value decides something, and nobody says so")
    need(c["metadata"]["has_undef"] or not poisoned.intersection([*used, *starts]), "undeclared undefined values")


def check_nodes(c):
    nodes, body = c["body"]["nodes"], c["body"]
    effects = c.get("effects", ())
    sizes = {"livein": len(c.get("live_ins", ())), "phi": len(body.get("phis", ())), "load": len(effects),
             "mem_result": len(effects), "global": len(c["globals"]), "opaque": len(body["opaque"]),
             "exit": len(c.get("exits", ())), "oload": len(c.get("function", {}).get("effects", ())), "loopout": len(nodes)}
    for i, n in enumerate(nodes):
        op, w, args = n["op"], n["w"], n.get("a", [])
        need(isinstance(w, int) and 0 < w <= 256, f"node {i}: width")
        need(all(isinstance(a, int) and 0 <= a < i for a in args), f"node {i}: forward or missing reference")
        if op in LEAVES:
            need(not args, f"node {i}: leaf with arguments")
            need(op not in sizes or 0 <= n.get("x", -1) < sizes[op], f"node {i}: dangling {op}")
            need(op != "const" or 0 <= int(n["v"]) < 1 << w, f"node {i}: constant range")
            continue
        check_ieee(c, i, n, [nodes[a]["w"] for a in args])
        if op in IEEE:
            continue
        need(op in OPS and len(args) == len(OPS[op]), f"node {i}: operator {op}")
        check_operator(op, w, [nodes[a]["w"] for a in args], f"node {i}")


def check_range(c, s, ref):
    """The footprint record of one stream has the fields its kind promises, and promises no more."""
    r, kind, loop = s.range, s.range["kind"], c["kind"] == "loop"
    need(kind in EXTENT or kind in NO_EXTENT, f"unknown footprint {kind}")
    proved = kind in EXTENT and (kind != "affine" or not loop or c["trip"]["trip_bounded"])
    need(r["extent_proved"] is proved, f"footprint {kind} claims the wrong extent")
    need(r["is_affine"] == (kind in ("affine", "invariant")), f"{kind} footprint posing as affine")
    if kind == "lut":
        g = c["globals"][s.glob]
        need(s.glob >= 0 and not s.write and s.size and g["immutable"] and not (g["global_mutable"] or g["interposable"] or
             g["externally_initialized"] or g["thread_local"]) and g["definitive_initializer"], "table is not immutable")
    fields = {"affine": "base start stride", "invariant": "base start stride", "bounded_symbolic": "base start index bound",
              "monotonic_cursor": "start", "in_object": "base start", "bounded_range": "base"}.get(kind, "").split()
    for k in fields:
        ref(r[k], 64, k)
    if kind == "affine" and not loop:
        need(False, "affine footprint without a loop")
    if kind in ("lut", "bounded_object", "bounded_range"):
        need(0 <= r.get("offset_lo", 0) < r["offset_hi"], "empty footprint")
    if kind == "bounded_object":
        need(c["objects"][s.object]["kind"] in ("alloca", "global") and s.object >= 0, "object of unknown size")
    if kind == "bounded_symbolic":
        need(isinstance(r["inclusive"], bool) and 0 < r["scale"] <= 1 << 20, "bounded_symbolic scale")
    if kind == "monotonic_cursor":
        need(loop and 0 <= r["cursor_phi"] < len(c["body"]["phis"]) and 0 < r["scale"] <= 1 << 20 and
             0 <= r["max_advance"] <= 1 << 30, "monotonic_cursor")
        ref(r["base"], 64, "base") if r["base"] is not None else None
    return fields


def check_call(c, e, r, ref):
    """One region as a step of another. Returns the nodes only this call may have made."""
    nodes, loop = c["body"]["nodes"], e["kind"] == "loop_call"
    name = e["child"] if loop else e["callee"]
    need(c["kind"] != "acyclic_function" or not loop, "loop_call without a loop")
    need(isinstance(name, str) and name and name != c["metadata"]["region_id"], "a call without a target, or to itself")
    need(len(e["exits"]) == len(e["selectors"]) + 1 and r == {"kind": "child", "extent_proved": False}, "exits of a call")
    for n in e["args"]:
        ref(n, None, "argument")
    for n in e["exits"]:
        ref(n, 1, "exit")
    for n in e["selectors"]:
        ref(n, 1, "selector")
        need(nodes[n]["op"] == "call_exit", "selector")
    objects = [*e["reads"], *e["writes"]]
    if loop:
        for here, there in e["outs"]:
            ref(here, None, "call_out")
            need(nodes[here]["op"] == "call_out" and isinstance(there, int) and there >= 0, "call_out")
    else:
        for n in e["returns"]:
            ref(n, None, "returned value")
            need(nodes[n]["op"] == "call_out", "a returned value that something else computed")
        need(isinstance(e["can_panic"], bool) and isinstance(e["callee_bounded"], bool), "a call that does not say how it can end")
        need(len(e["selectors"]) == int(e["can_panic"]), "exits of a called function")  # it comes back, or it panics
        if e["can_panic"]:  # and then this region ends there as well
            need(any(x.get("in_call") == e["inst"] and x["cond"] == e["exits"][1] for x in c["exits"]), "the panic of a called function was dropped")
        objects += e["arg_objects"]
    need(all(isinstance(o, int) and -1 <= o < len(c["objects"]) for o in objects), "object of a call")
    return results(e)


def check_mode(c, ref):
    """A fast path says that it is one, names every way off it, and nothing else has such an exit."""
    away = [i for i, x in enumerate(c["exits"]) if x["target_kind"] == "fallback"]
    roles = {r[1] for r in c["accounting"]["roles"]}
    need(c.get("region_mode", "full") in ("full", "guarded_fast_path"), "region mode")
    if not guarded(c):
        need(not away and not c.get("has_fallback_exit") and "fallback" not in c and "fallback_guard" not in c and "fallback_path" not in roles,
             "a fallback exit in a region that claims to be whole")
        return
    f = c["fallback"]
    need(c["has_fallback_exit"] is True and away and f["exits"] == away and "fallback_path" in roles, "a fast path without a way off it")
    need(c["fallback_guard"] == [c["exits"][i]["cond"] for i in away], "fallback_guard is not the condition of the fallback exits")
    for n in c["fallback_guard"]:
        ref(n, 1, "fallback guard")
    need(f["instead_of"] and all(u["reason"] for u in f["instead_of"]), "a fast path that does not say what it leaves out")
    nodes, stays = c["body"]["nodes"], [c["body"]["backedge"]] if c["kind"] == "loop" else [c["exits"][i]["cond"] for i in c["returns"]]
    need(any(nodes[n]["op"] != "const" or nodes[n]["v"] != "0" for n in stays), "a fast path that goes nowhere")


def check_inlined(c):
    """Calls replaced by the body of the function. Each says so, and the list names the function."""
    listed = c["metadata"].get("inlined_calls", [])
    need(all(x["callee"] and x["instructions"] > 0 and x["depth"] > 0 for x in listed), "inlined call")
    need({x["inst"] for x in listed if x["depth"] == 1} == {i for i, r in enumerate(c["accounting"]["roles"]) if r[1] == "inlined_call"},
         "the inlined calls are not the ones in the accounting")


def check_effects(c, ref):
    nodes, acc, effects = c["body"]["nodes"], c["accounting"], c["effects"]
    need(acc["instructions"] == c["metadata"]["instructions"] == len(acc["roles"]) > 0, "instruction count")
    for entry in acc["roles"]:
        need(entry[1] in ROLES, f"instruction without a role: {entry}")
        for n in entry[2:]:
            ref(n)
    events = [e["ord"] for e in effects] + [x["ord"] for x in c["exits"]]
    need(len(set(events)) == len(events), "program order is not total")
    need([e["ord"] for e in effects] == sorted(e["ord"] for e in effects), "effects out of order")
    need(len(c["footprint"]["ranges"]) == len(effects), "footprint does not cover every effect")
    # Memory operations in the accounting and in the effect list must agree one to one, except that
    # inlined inner loops repeat an instruction and some instructions are several accesses.
    acted = {}
    for e in effects:
        acted.setdefault(e["inst"], []).append(e["kind"])
    for i, entry in enumerate(acc["roles"]):
        kinds, one = ACTS.get(entry[1], (set(), False))
        did = acted.pop(i, [])
        if entry[1] == "child":
            need(set(did) <= {"loop_call"} and len(did) <= 1, "a child loop with effects of its own")
            continue
        if entry[1] == "inlined_call":  # everything the called function does happens at this instruction
            continue
        if entry[1] == "call":
            need(set(did) == {"fn_call"} and (len(did) == 1 or c["metadata"]["inlined_inner_loops"]), f"instruction {i}: a call that is not in the effects")
            continue
        need(bool(did) == bool(kinds), f"instruction {i}: effect without instruction, or the reverse")
        need(set(did) <= kinds, f"instruction {i}: effect kind")
        need(not one or len(did) == 1 or c["metadata"]["inlined_inner_loops"], "an instruction appears twice in the effects")
    need(not acted, "effect without instruction")

    leaves, used = [], []
    for i, (e, r) in enumerate(zip(effects, c["footprint"]["ranges"])):
        kind = e["kind"]
        need(kind in ("load", "store", "mem_compare", "mem_find") or kind in CALLS or kind in BULK, f"unknown effect {kind}")
        need(e["volatile"] is False and e["atomic"] is False, "volatile or atomic access in a complete contract")
        ref(e["guard"], 1, "guard")
        used.append(e["guard"])
        if kind in CALLS:
            leaves += check_call(c, e, r, ref)
            used += [*e["args"], *e["exits"]]
            continue
        if kind in ("load", "store"):
            need(isinstance(e["bytes"], int) and e["bytes"] > 0, "access without a size")
            ref(e["value"], e["bytes"] * 8, "value")
            used.append(e["value"])
        else:
            ref(e["len"], 64, "len")
            used.append(e["len"])
            if kind in ("bulk_fill", "mem_find"):
                ref(e["val"], 8, "val")
                used.append(e["val"])
        if kind == "load":
            need(nodes[e["value"]]["op"] == "load" and nodes[e["value"]]["x"] == i, "a load that yields something else")
        if kind in ("mem_compare", "mem_find"):
            need(nodes[e["value"]]["op"] == "mem_result" and nodes[e["value"]]["x"] == i, "a comparison that yields something else")
        for s in streams(e, r):
            ref(s.addr, 64, "addr")
            need(-1 <= s.object < len(c["objects"]) and -1 <= s.glob < len(c["globals"]), "object")
            used.append(s.addr)
            used += [s.range[k] for k in check_range(c, s, ref)]
    made = [i for i, n in enumerate(nodes) if n["op"] in ("call_exit", "call_out")]
    need(sorted(leaves) == made and len({(nodes[i]["op"], nodes[i]["x"]) for i in made}) == len(made), "results of a call")
    for i, n in enumerate(nodes):
        if n["op"] in ("load", "mem_result"):
            need(effects[n["x"]].get("value") == i, f"node {i}: read from an effect that is none")
    stores = {i for i, e in enumerate(effects) if writes(e)}
    need(stores == {s for d in c["footprint"]["dependences"] for s in d["stores"]}, "store without dependence record")
    return used


def check_loop(c, ref):
    body, nodes, trip = c["body"], c["body"]["nodes"], c["trip"]
    for p in body["phis"]:
        w = nodes[p["node"]]["w"]
        for k in ("init", "next"):
            ref(p[k], w, k)
        if p["affine"]:
            ref(p["affine"]["start"], w, "affine")
            ref(p["affine"]["step"], w, "affine")
    ref(body["backedge"], 1, "backedge")
    # No count is fine, but only if the contract says so itself: such a loop may run forever. A count may
    # also hold only under a condition on entry, which is then written down. Alone it bounds nothing.
    need(trip["trip_kind"] in ("counted", "transition_only"), "trip kind")
    need(trip["trip_bounded"] is any(x["requires"] is None for x in trip["counted_exits"]), "trip_bounded")
    need((trip["trip_kind"] == "counted") == trip["trip_bounded"], "no computable trip count")
    if not trip["trip_bounded"]:
        need(trip["exact"] is None and trip["symbolic_max"] is None and trip["constant_max"] is None, "a count for a loop without one")
    for x in trip["counted_exits"]:
        ref(x["count"], None, "count")
        ref(x["requires"], 1, "requires") if x["requires"] is not None else None
        need(isinstance(x["exact"], bool) and x["source"], "trip count without provenance")
    for v in c["live_ins"]:
        need(v["dominates_header"], "live-in does not dominate the loop")
    used = [body["backedge"]] + [x["count"] for x in trip["counted_exits"]] + [p["next"] for p in body["phis"]]
    used += [x["requires"] for x in trip["counted_exits"] if x["requires"] is not None]
    return used + [p["affine"][k] for p in body["phis"] if p["affine"] for k in ("start", "step")]


def check_acyclic(c, ref):
    nodes, exits = c["body"]["nodes"], c["exits"]
    need(not any(n["op"] in ("phi", "livein", "iter") for n in nodes), "loop state without a loop")
    need(c["kind"] != "function" or c["metadata"]["inlined_inner_loops"] or any(e["kind"] == "loop_call" for e in c["effects"]) or
         any(r[1] in ("child", "fallback_path", "panic_path") for r in c["accounting"]["roles"]), "a function with loops that has none")
    need(all(n["x"] < len(c["args"]) and c["args"][n["x"]]["w"] == n["w"] for n in nodes if n["op"] == "arg"), "argument width")
    need(c["returns"] == [i for i, x in enumerate(exits) if x["target_kind"] == "return"] and c["returns"], "no return")
    shape = None
    for i in c["returns"]:
        for n in exits[i]["values"]:
            ref(n, None, "return value")
        got = [nodes[n]["w"] for n in exits[i]["values"]]
        need(shape in (None, got), "returns of different shapes")
        shape = got
    return []


def validate(c):
    need(c.get("schema") == REGION, "unknown schema")
    need(isinstance(c.get("contract_complete"), bool) and isinstance(c.get("unaccounted"), list), "missing verdict")
    need(c["contract_complete"] == (not c["unaccounted"]), "verdict disagrees with the unaccounted list")
    need(c.get("kind") in KINDS and c["metadata"]["region_id"], "unknown kind of region")
    if not c["contract_complete"]:
        return c
    nodes, loop = c["body"]["nodes"], c["kind"] == "loop"
    check_nodes(c)

    def ref(n, w=None, what=""):
        need(isinstance(n, int) and 0 <= n < len(nodes) and (w is None or nodes[n]["w"] == w), f"bad node reference {what}")

    for n in [i for pair in c["body"]["no_poison_facts"] + c["body"]["assumes"] for i in pair]:
        ref(n, None, "fact")
    # What is said about the state before the region cannot depend on what happens in it.
    inside = set()
    for i, n in enumerate(nodes):
        if n["op"] in ("phi", "load", "iter", "mem_result", "call_exit", "call_out", "exit", "loopout") or any(a in inside for a in n.get("a", ())):
            inside.add(i)
    before = list(c["body"]["entry_conditions"])
    if loop:
        before += [x[k] for x in c["trip"]["counted_exits"] for k in ("count", "requires") if x[k] is not None]
        before += [p["init"] for p in c["body"]["phis"]] + [p["affine"][k] for p in c["body"]["phis"] if p["affine"] for k in ("start", "step")]
        before += [v[k] for v in c["live_ins"] for k in ("node", "def") if v[k] is not None]
    for n in before:
        ref(n, None, "entry")
    need(not inside.intersection(before), "a fact about the entry depends on the region")
    need(c["exits"], "no exit")
    for x in c["exits"]:
        ref(x["cond"], 1, "exit condition")
        # A panic is an ordinary exit with a label. The label never removes it.
        need(x["target_kind"] in (("normal" if loop else "return"), "noreturn_panic", "fallback"), "exit target")
        need((x["target_kind"] == "noreturn_panic") == ("noreturn_callee" in x), "panic exit without its target")
        need("in_call" not in x or x["target_kind"] == "noreturn_panic" and c["accounting"]["roles"][x["in_call"]][1] in ("call", "inlined_call", "child"),
             "a panic in a call that is none")
    check_mode(c, ref)
    check_inlined(c)
    used = check_effects(c, ref) + (check_loop if loop else check_acyclic)(c, ref) + [x["cond"] for x in c["exits"]]
    names = [g["name"] for g in c["globals"] if g["name"]]
    need(len(set(names)) == len(names) and not any("\0" in n for n in names), "names of globals")
    for g in c["globals"]:
        need(g["bytes"] is None or (g["immutable"] and len(g["bytes"]) == 2 * g["size"]), "table bytes")
    # Each undefined value is one of its own: two that share a number would be taken for equal.
    ids = [n.get("x") for n in nodes if n["op"] == "undef"]
    need(None not in ids and len(set(ids)) == len(ids), "two undefined values in one")
    # Unless the contract says so, one may be an unread start value, a live-out or returned, never a decision or an effect.
    poisoned = set()
    for i, n in enumerate(nodes):
        if n["op"] == "undef" or any(a in poisoned for a in n.get("a", ())):
            poisoned.add(i)
    if "undef_decides" in c["metadata"]:  # written with PARE_CONTRACT_UNDEF=1
        check_undef(c, poisoned, used)
    else:
        need(not poisoned.intersection(used), "an undefined value decides something")
    return c


def validate_post_opt(d):
    need(d.get("schema") == POST_OPT, "unknown schema")
    kinds = [x["kind"] for x in d["loops"]]
    need(set(kinds) <= {"scalar", "vector", "remainder"}, "loop kind")
    need(d["scalar_loops"] == kinds.count("scalar") and d["remainder_loops"] == kinds.count("remainder") and
         d["vectorized_loops"] == len(kinds) - kinds.count("scalar"), "loop counts")
    need(0 <= d["vector_insns"] <= d["total_insns"], "instruction counts")
    need(d["is_vectorized"] is ("vector" in kinds if kinds else d["vector_insns"] > 0), "vectorized or not")
    return d


class Output:
    """Everything one or more compiler processes wrote."""

    def __init__(self):
        self.contracts, self.summaries, self.post_opt = [], [], []

    def __iter__(self):  # contracts, summaries = load(...)
        return iter((self.contracts, self.summaries))

    def __getitem__(self, i):
        return (self.contracts, self.summaries)[i]


_LOAD_SMALL_BYTES = 65536


def _load_stamp(path):
    """Cache key over file metadata `(path, mtime_ns, ctime_ns, size, ino)`; adds a fast blake2b tag for tiny test files."""
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    entries = [(str(f), s.st_mtime_ns, s.st_ctime_ns, s.st_size, s.st_ino) for f, s in ((f, f.stat()) for f in files)]
    if entries and sum(e[3] for e in entries) <= _LOAD_SMALL_BYTES:
        return tuple((*e, hashlib.blake2b(Path(e[0]).read_bytes(), digest_size=16).digest()) for e in entries)
    return tuple(entries)


@functools.lru_cache(maxsize=8)
def _load_cached(resolved, check, stamp):
    contracts, summaries, post_opt = [], [], []
    for entry in stamp:
        f = Path(entry[0])
        closed = False
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                if d.get("schema") == SUMMARY:
                    summaries.append(d)
                    closed = True
                elif d.get("schema") == POST_OPT:
                    post_opt.append(validate_post_opt(d) if check else d)
                else:
                    contracts.append(validate(d) if check else d)
        need(closed, f"{f}: no summary line, the compiler process did not finish writing")
    return tuple(contracts), tuple(summaries), tuple(post_opt)


def _clone_record(d):
    m = d.get("metadata")
    return {**d, "metadata": dict(m)} if isinstance(m, dict) else dict(d)


def clear_load_cache():
    """Drop the bounded in-memory `load()` cache."""
    _load_cached.cache_clear()


def load(path, check=True):
    """Plugin output from a file or a directory. Unpacks as (contracts, summaries), see Output."""
    path = Path(path)
    contracts, summaries, post_opt = _load_cached(str(path.resolve()), bool(check), _load_stamp(path))
    out = Output()
    out.contracts = [_clone_record(c) for c in contracts]
    out.summaries = [dict(s) for s in summaries]
    out.post_opt = [dict(p) for p in post_opt]
    return out
