"""Read LoopContract JSON and re-check its structure without trusting the plugin.

A contract that claims to be complete is refused here unless every instruction has a role, every
node reference resolves to an earlier node of the right width, and program order is a total order.
"""
import json
from pathlib import Path

LOOP = "pare.loop_contract.v1"
SUMMARY = "pare.process_summary.v1"

# op -> (argument widths, result width), W = the node's own width, "*" = any, "=" = same as each other
OPS = {}
for _op in "add sub mul udiv sdiv urem srem shl lshr ashr and or xor umin umax smin smax uadd_sat usub_sat sadd_sat ssub_sat".split():
    OPS[_op] = "WW"
for _op in "eq ne ult ule ugt uge slt sle sgt sge uadd_ov usub_ov umul_ov sadd_ov ssub_ov smul_ov".split():
    OPS[_op] = "=="
for _op in "abs ctpop ctlz cttz bswap bitreverse freeze not".split():
    OPS[_op] = "W"
for _op in "zext sext trunc".split():
    OPS[_op] = "*"
OPS.update(fshl="WWW", fshr="WWW", ite="1WW", gep="WW")
LEAVES = {"const", "livein", "phi", "load", "iter", "global", "undef", "arg", "opaque", "oload", "loopout", "exit"}
ROLES = {"phi", "inner_phi", "merge", "term", "address", "load", "store", "assume", "lifetime",
         "noalias_scope", "debug", "branch", "exit"}


class SchemaError(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise SchemaError(message)


def validate(c):
    need(c.get("schema") == LOOP, "unknown schema")
    need(isinstance(c.get("contract_complete"), bool) and isinstance(c.get("unaccounted"), list), "missing verdict")
    need(c["contract_complete"] == (not c["unaccounted"]), "verdict disagrees with the unaccounted list")
    if not c["contract_complete"]:
        return c
    nodes = c["body"]["nodes"]
    loop = c["kind"] == "loop"
    sizes = {"livein": len(c.get("live_ins", ())), "phi": len(c["body"].get("phis", ())),
             "load": len(c.get("effects", ())), "global": len(c["globals"]),
             "opaque": len(c["body"]["opaque"]), "exit": len(c.get("exits", ())),
             "oload": len(c.get("function", {}).get("effects", ())), "loopout": len(nodes)}
    for i, n in enumerate(nodes):
        op, w, args = n["op"], n["w"], n.get("a", [])
        need(isinstance(w, int) and 0 < w <= 256, f"node {i}: width")
        need(all(isinstance(a, int) and 0 <= a < i for a in args), f"node {i}: forward or missing reference")
        if op in LEAVES:
            need(not args, f"node {i}: leaf with arguments")
            need(op not in sizes or 0 <= n.get("x", -1) < sizes[op], f"node {i}: dangling {op}")
            need(op != "const" or 0 <= int(n["v"]) < 1 << w, f"node {i}: constant range")
            continue
        need(op in OPS and len(args) == len(OPS[op]), f"node {i}: operator {op}")
        got = [nodes[a]["w"] for a in args]
        for shape, g in zip(OPS[op], got):
            need(shape != "W" or g == w, f"node {i}: {op} operand width")
            need(shape != "1" or g == 1, f"node {i}: {op} condition width")
        if OPS[op] == "==":
            need(w == 1 and got[0] == got[1], f"node {i}: {op} widths")
        if op in ("zext", "sext"):
            need(got[0] < w, f"node {i}: {op} must widen")
        if op == "trunc":
            need(got[0] > w, f"node {i}: trunc must narrow")
    if not loop:
        return c

    def ref(n, w=None, what=""):
        need(isinstance(n, int) and 0 <= n < len(nodes) and (w is None or nodes[n]["w"] == w), f"bad node reference {what}")

    acc = c["accounting"]
    need(acc["instructions"] == c["metadata"]["instructions"] == len(acc["roles"]) > 0, "instruction count")
    for entry in acc["roles"]:
        need(entry[1] in ROLES, f"instruction without a role: {entry}")
        for n in entry[2:]:
            ref(n)
    events = [e["ord"] for e in c["effects"]] + [x["ord"] for x in c["exits"]]
    need(len(set(events)) == len(events), "program order is not total")
    need([e["ord"] for e in c["effects"]] == sorted(e["ord"] for e in c["effects"]), "effects out of order")
    need(len(c["footprint"]["ranges"]) == len(c["effects"]), "footprint does not cover every effect")
    # Memory operations in the accounting and in the effect list must agree one to one, except that
    # inlined inner loops repeat an instruction.
    acted = {e["inst"] for e in c["effects"]}
    if not c["metadata"]["inlined_inner_loops"]:
        need(len(acted) == len(c["effects"]), "an instruction appears twice in the effects")
        need(acted == {i for i, r in enumerate(acc["roles"]) if r[1] in ("load", "store")}, "effect without instruction")
    for e, r in zip(c["effects"], c["footprint"]["ranges"]):
        need(e["kind"] in ("load", "store") and acc["roles"][e["inst"]][1] == e["kind"], "effect kind")
        need(not e["volatile"] and not e["atomic"], "volatile or atomic access in a complete contract")
        ref(e["guard"], 1, "guard")
        ref(e["addr"], 64, "addr")
        ref(e["value"], e["bytes"] * 8, "value")
        need(r["kind"] in ("affine", "invariant", "lut", "bounded_object", "bounded_range"), "unbounded footprint")
        if r["kind"] == "lut":
            g = c["globals"][e["global"]]
            need(e["kind"] == "load" and g["immutable"] and not (g["global_mutable"] or g["interposable"] or
                 g["externally_initialized"] or g["thread_local"]) and g["definitive_initializer"], "table is not immutable")
        if r["kind"] in ("affine", "invariant"):
            for k in ("base", "start", "stride"):
                ref(r[k], 64, k)
    for g in c["globals"]:
        need(g["bytes"] is None or (g["immutable"] and len(g["bytes"]) == 2 * g["size"]), "table bytes")
    for p in c["body"]["phis"]:
        w = nodes[p["node"]]["w"]
        for k in ("init", "next"):
            ref(p[k], w, k)
        if p["affine"]:
            ref(p["affine"]["start"], w, "affine")
            ref(p["affine"]["step"], w, "affine")
    ref(c["body"]["backedge"], 1, "backedge")
    need(c["exits"] and c["trip"]["counted_exits"], "no exit, or no computable trip count")
    for x in c["trip"]["counted_exits"]:
        ref(x["count"], None, "count")
        need(isinstance(x["exact"], bool) and x["source"], "trip count without provenance")
    for x in c["exits"]:
        ref(x["cond"], 1, "exit condition")
    for v in c["live_ins"]:
        need(v["dominates_header"], "live-in does not dominate the loop")
    # An undefined value may be an unread start value or a live-out, never a decision or an effect.
    poisoned = set()
    for i, n in enumerate(nodes):
        if n["op"] == "undef" or any(a in poisoned for a in n.get("a", ())):
            poisoned.add(i)
    used = [c["body"]["backedge"]] + [x["cond"] for x in c["exits"]] + [x["count"] for x in c["trip"]["counted_exits"]]
    used += [e[k] for e in c["effects"] for k in ("guard", "addr", "value")] + [p["next"] for p in c["body"]["phis"]]
    used += [p["affine"][k] for p in c["body"]["phis"] if p["affine"] for k in ("start", "step")]
    used += [r[k] for r in c["footprint"]["ranges"] if r["kind"] in ("affine", "invariant") for k in ("base", "start", "stride")]
    need(not poisoned.intersection(used), "an undefined value decides something")
    stores = {i for i, e in enumerate(c["effects"]) if e["kind"] == "store"}
    need(stores == {s for d in c["footprint"]["dependences"] for s in d["stores"]}, "store without dependence record")
    return c


def load(path, check=True):
    """(contracts, summaries) from a file or a directory of plugin output."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    contracts, summaries = [], []
    for f in files:
        closed = False
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                if d.get("schema") == SUMMARY:
                    summaries.append(d)
                    closed = True
                else:
                    contracts.append(validate(d) if check else d)
        need(closed, f"{f}: no summary line, the compiler process did not finish writing")
    return contracts, summaries
