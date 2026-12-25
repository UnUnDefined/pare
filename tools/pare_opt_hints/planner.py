#!/usr/bin/env python3
"""From proofs about compiled code to a manifest that llvm-plugin/pare_hints.cpp can apply.

    python3 -B tools/pare_opt_hints/planner.py CONTRACTS RECORD hints.json [--workers N] [--budget S] [--cache DIR] [--tables] [--everywhere]
    python3 -B tools/pare_opt_hints/planner.py --recheck hints.json CONTRACTS RECORD

CONTRACTS is what libpare_contract.so wrote, RECORD what libpare_hints.so wrote in the same compiler run (PARE_HINTS_RECORD).

Nothing that is read here is believed. A plug-in proposes conditions that never change, `noundef_gate.gate` judges each of them, and only
what comes out of the gate with proved=True and without a condition attached (`requires == ()`) can become a hint. That gate is `hacks.gate`, and
it also finds out whether a proof takes the word of an `or disjoint` or of an index into a vector:

  edge   the way from one block to another is never taken. One proof for every exit of the contract that uses this way
  bit    a condition always has the same value, wherever it is computed
  table  a value that is chosen by branches is an entry of a small table. See tables.py. Only made if asked for (--tables): in every
         real function that got one, LLVM did better without it
  version   the ways out of a loop that panic are never taken if a test in front of the loop succeeds. This one has a condition, and
         the condition is part of the hint: the compiler makes a second copy of the loop, behind that very test. See versions.py

A proof about a fast path says nothing about what happens after the first call that has no contract, so it never becomes a hint. It
is counted and dropped. The same goes for everything that has no place of its own in the function: a panic inside a function that
was taken in, or code of which the compiler run did not say exactly where it is.

Edge hints need no assumption about what comes after the branch: if the way were taken, everything the proof used has happened
before. A bit may be known only because something later in the same turn would be undefined otherwise. That is as good, unless
something in between may never come back. So there are no bit hints in regions that run a nested loop or a function as a step.
"""
import argparse
import collections
import ctypes
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import acyclic_hacks, census, hacks, laws, region as regions, scan, schema, verify  # noqa: E402
from pare_opt_hints import tables, versions  # noqa: E402

SCHEMA = "pare.opt_hints.v1"
RECORD = "pare.hint_record.v1"
TIMEOUT_MS = 2000  # one question to a solver, as in census.py
PATIENT_MS = 30000  # when a known hint is proved again. The gate has the same words for "no time left" and for a counterexample
NO_LOOP = "region skipped: no loop in the function"
TOO_LARGE = "region skipped: too large"
# A region beyond one of these is not asked about: {what is counted: (the variable that sets another limit, the limit)}. 0 is no limit. Vector code that was written by
# hand has thousands of nodes in a few blocks, takes all the time there is, and gives no hint. The largest regions that gave one in Dev-84 have 104 blocks, 2615 nodes and
# 256 KB. The text alone says little: loops of num_bigint with nine hints each have 222 KB and 322 nodes. So 128 KB would be too low. See docs/fix_bench_infra_report.md.
LIMITS = {"blocks": ("EVIS_HINTS_MAX_REGION_BLOCKS", 200), "nodes": ("EVIS_HINTS_MAX_REGION_NODES", 4000), "bytes": ("EVIS_HINTS_MAX_REGION_BYTES", 384 << 10)}
LOOK, PLACED = ("loop", "acyclic_function", "function", "straight_block"), ("loop", "acyclic_function", "function")


class Refused(ValueError):
    """No hint comes of this, and why. `gate` is what the gate said, if it was asked."""

    def __init__(self, why, gate=None):
        super().__init__(why)
        self.gate = gate


class Proposer(acyclic_hacks.DeadGuardElim):
    """Same guesses, other limits: what an access does when it never happens is of no use here."""
    LIMIT = {"exit": 200, "effect": 0, "node": 40}


# -- what the compiler said about its functions ----------------------------------------------------------

def read_records(path):
    """{(module, function): record}. A function that is there twice and not the same is left out."""
    out, twice = {}, set()
    for f in sorted(Path(path).glob("record-*.jsonl")):
        for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
            if r["schema"] != RECORD:
                raise ValueError(f"{f}: not a record")
            key = r["module"], r["function"]
            if key in out and out[key] != r:
                twice.add(key)
            out[key] = r
    return {k: r for k, r in out.items() if k not in twice}


def places(contract, record):
    """(block, position) of every instruction of the region. Refuses if the opcodes there are not those of the contract."""
    m, blocks = contract["metadata"], record["blocks"]
    if contract["kind"] == "loop":
        found = [x for x in record["loops"] if x["header"] == m["header_block"] and x["depth"] == m["depth"]]
        if len(found) != 1:
            raise Refused("the loop is not in the record")
        order = found[0]["blocks"]
    elif contract["kind"] in PLACED:
        order = range(len(blocks))
    else:
        raise Refused("a piece of a function, whose instructions have no known place")
    at = [(b, i) for b in order for i in range(len(blocks[b]["ops"]))]
    if [blocks[b]["ops"][i] for b, i in at] != [r[0] for r in contract["accounting"]["roles"]]:
        raise Refused("the record is about other code than the contract")
    return at


def loop_of(contract):
    m = contract["metadata"]
    return {"loop": {"header": m["header_block"], "depth": m["depth"]}} if contract["kind"] == "loop" else {}


def edge(contract, record, index):
    """The way out that exit number `index` takes, as the place of a hint, and all exits that take it."""
    x = contract["exits"][index]
    if "in_call" in x:
        raise Refused("the panic is inside a called function")
    here, to, blocks = x["from_block"], x["to_block"], record["blocks"]
    if to is None:
        raise Refused("the way out is no branch")
    if not (0 <= here < len(blocks) and 0 <= to < len(blocks)) or "tests" not in blocks[here] or to not in blocks[here]["to"]:
        raise Refused("the record has no such branch")
    if blocks[here]["tests"].startswith("switch ") and blocks[to]["ops"] == ["unreachable"]:
        raise Refused("the branch already leads to unreachable")  # nothing to gain, and evis_hints.cpp would not do it
    if contract["kind"] in PLACED:
        last = [r for (b, i), r in zip(places(contract, record), contract["accounting"]["roles"]) if b == here and i == len(blocks[here]["ops"]) - 1]
        if len(last) != 1 or last[0][1] != "exit":
            raise Refused("the record is about other code than the contract")
    same = [i for i, y in enumerate(contract["exits"]) if (y["from_block"], y["to_block"]) == (here, to) and "in_call" not in y]
    return {"kind": "edge", "block": here, "to": to, "tests": blocks[here]["tests"], **loop_of(contract)}, same


def bits(contract, record, node, value):
    """Every instruction that computes this condition, as places of hints."""
    if any(e["kind"] in schema.CALLS for e in contract["effects"]):
        raise Refused("something in the region may not come back")
    blocks, home = record["blocks"], contract["metadata"]["header_block"] if contract["kind"] == "loop" else -1
    out = []
    for (b, i), role in zip(places(contract, record), contract["accounting"]["roles"]):
        if role[1] not in ("term", "merge") or role[2:] != [node] or blocks[b]["loop"] != home:  # in a nested loop it has several values
            continue
        tests = [t for p, t in blocks[b]["bits"] if p == i]
        if len(tests) == 1:
            out.append({"kind": "bit", "block": b, "at": i, "value": bool(value), "tests": tests[0], **loop_of(contract)})
    if not out:
        raise Refused("no instruction computes the condition")
    return out


# -- from claims to hints ---------------------------------------------------------------------------------

def prove(region, claim):
    """Through the gate, always. Returns the proof or says why there is no hint."""
    if type(claim) is not laws.DeadGuard:
        raise Refused("not a claim that a hint can be made of")
    p = noundef_gate.gate(region, hacks.Candidate("opt_hints", claim))
    if not p.proved:
        raise Refused("not proved", p.reason)
    if schema.guarded(region.contract):
        raise Refused("holds on the fast path only")
    if p.requires:
        raise Refused("takes something for granted", "; ".join(p.requires))
    if p.digest != region.digest or p.candidate.claim != claim:
        raise Refused("the proof is about something else")
    return p


def hints(region, record, claim):
    """The hints that one claim about a region is good for. The only way to make one."""
    c = region.contract
    if (record["module"], record["function"]) != (c["metadata"]["module"], region.function):
        raise Refused("the record is about other code than the contract")
    proofs = [prove(region, claim)]
    if claim.what == "exit":
        if claim.value:
            raise Refused("an exit that is always taken")
        place, same = edge(c, record, claim.index)
        proofs += [prove(region, laws.DeadGuard("exit", i, 0)) for i in same if i != claim.index]  # an unrolled loop leaves by one branch many times
        found = [dict(place, panic=c["exits"][claim.index]["target_kind"] == "noreturn_panic")]
    elif claim.what == "node":
        found = bits(c, record, claim.index, claim.value)
    else:
        raise Refused("an access that never happens")
    said = {"requires": [], "region": region.id, "contract": region.digest, "claims": [hacks.in_words(p.candidate.claim) for p in proofs],
            "solver_goals": sum(p.queries for p in proofs), "rewritten": sum(p.rewritten for p in proofs)}
    return [{**h, **said} for h in found]


def table(region, record, root, leaf, values):
    """The hint that a value (node `root`) is `values[leaf]`. Through the gate, about a copy of the contract that has this as a condition."""
    c = region.contract
    if (record["module"], record["function"]) != (c["metadata"]["module"], region.function):
        raise Refused("the record is about other code than the contract")
    if any(e["kind"] in schema.CALLS for e in c["effects"]):
        raise Refused("something in the region may not come back")
    blocks, nodes, home = record["blocks"], c["body"]["nodes"], c["metadata"]["header_block"] if c["kind"] == "loop" else -1
    at = [(b, i, role) for (b, i), role in zip(places(c, record), c["accounting"]["roles"]) if blocks[b]["loop"] == home]
    roots = [(b, i) for b, i, role in at if role[1:] == ["merge", root]]
    if nodes[leaf]["op"] == "arg":
        source = {"op": "arg", "w": nodes[leaf]["w"], "at": nodes[leaf]["x"]}
        if len(c["args"]) != record["args"]:  # a contract counts the parts of an argument
            raise Refused("the arguments are not numbered one by one")
    else:
        found = [(b, i) for b, i, role in at if role[1] in ("term", "merge", "load", "phi") and role[2:] == [leaf]]
        if not found:
            raise Refused("no instruction computes the number")
        source = {"op": "value", "w": nodes[leaf]["w"], "block": found[0][0], "at": found[0][1]}
    if not roots:
        raise Refused("no instruction computes the value")
    contract, claim = tables.stated(c, root, leaf, values)
    p = prove(regions.RegionContract(contract, None, region.regions).settled(), laws.DeadGuard("node", claim, 1))
    return {"kind": "table", "block": roots[0][0], "at": roots[0][1], "tests": f"phi i{nodes[root]['w']}", **loop_of(c), "w": nodes[root]["w"], "of": source, "values": [str(v) for v in values],
            "nodes": [root, leaf], "requires": [], "region": region.id, "contract": region.digest, "claims": [hacks.in_words(p.candidate.claim)], "solver_goals": p.queries, "rewritten": p.rewritten}


def version(region, record, gone=()):
    """The hint that makes a second copy of a loop, without the panics that a test in front of it rules out. `gone`: exits that other
    hints close anyway. Every claim goes through the gate, about a copy of the contract that takes the test for granted."""
    c = region.contract
    if (record["module"], record["function"]) != (c["metadata"]["module"], region.function):
        raise Refused("the record is about other code than the contract")
    if not versions.suitable(c):
        raise Refused("no loop to make two versions of")
    ways, proofs, copies = {}, {}, {}
    for i in versions.panics(c):
        try:
            place, same = edge(c, record, i)
        except Refused:
            continue
        if not set(same) <= set(gone):
            ways[place["block"], place["to"]] = {k: place[k] for k in ("block", "to", "tests")}, set(same)
    todo = sorted(i for _, same in ways.values() for i in same if i not in gone)
    if not todo:
        raise Refused("no panic left")

    def dead(copy, i):
        key = id(copy)
        if key not in copies:
            copies[key] = copy, regions.RegionContract(copy, None, {}).settled()
        try:
            proofs[key, i] = prove(copies[key][1], laws.DeadGuard("exit", i, 0))
        except Refused:
            return False
        return True
    found = versions.best(c, todo, dead)
    if not found:
        raise Refused("no test in front of the loop is known to do it")
    copy, guard, first, exits = found
    ways = [w for w, same in ways.values() if same <= {*exits, *gone}]
    if not ways:
        raise Refused("no test in front of the loop is known to do it")
    left = {x["from_block"] for i, x in enumerate(c["exits"]) if i not in exits and i not in gone}
    if not versions.worth(guard, first, len(ways), len(left)):
        raise Refused("proved, but not worth a second copy")
    last = [proofs[id(copy), i] for i in exits]
    m = c["metadata"]
    return {"kind": "version", "block": m["header_block"], "tests": f"loop of {m['blocks']}", **loop_of(c), "ways": ways, "guard": guard, **({} if first is None else {"first": first}), "requires": ["guard"], "panic": True,
            "all": len(ways) == len({(c["exits"][i]["from_block"], c["exits"][i]["to_block"]) for i in versions.panics(c) if i not in gone}), "region": region.id, "contract": region.digest,
            "claims": [hacks.in_words(p.candidate.claim) for p in last], "solver_goals": sum(p.queries for p in last), "rewritten": sum(p.rewritten for p in last)}


def name(module, function, h):
    """The same hint gets the same name in every run."""
    where = [module, function, h["kind"], h["block"], h.get("to"), h.get("at"), h.get("value")] + ([h["guard"], h["ways"], h.get("first")] if h["kind"] == "version" else [h["values"]] if h["kind"] == "table" else [])
    return "h" + hashlib.sha256(json.dumps(where).encode()).hexdigest()[:16]


def one_region(job):
    """Runs in a worker: (hints, why there are no others, seconds)."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    contract, children, record, budget, seen, twice, with_tables = job
    start, verify.TIMEOUT_MS, out, why = time.process_time(), TIMEOUT_MS, [], collections.Counter()

    def work():
        r = census.family(contract, children)
        r.scan = seen
        guesses = list(Proposer().propose_all(r))
        copy = twice and versions.suitable(contract) and versions.panics(contract)
        merges = {x[2] for x in contract["accounting"]["roles"] if x[:2] == ["phi", "merge"]} if contract["kind"] in PLACED else set()
        small = list(tables.candidates(contract, merges)) if with_tables else []
        if not guesses and not copy and not small:  # most regions. What nobody claims needs no proof
            return
        why["regions with a guess"] += 1
        r = r.settled()  # without the claims of LLVM that could not be proved
        if not r.check().ok:
            why["the contract does not hold"] += 1
            return
        for candidate in guesses:
            try:
                out.extend(hints(r, record, candidate.claim))
            except Refused as e:
                why[f"{candidate.claim.what}: {e}"] += 1
        for root, leaf, values in small:
            try:
                out.append(table(r, record, root, leaf, values))
            except Refused as e:
                why[f"table: {e}"] += 1
        if copy:
            try:
                # From the contract as it was written: a claim about the number of turns that is hard to prove there may be easy with the test.
                out.append(version(census.family(contract, children), record, {x["index"] for h in out if h["kind"] == "edge" for x in h["claims"]}))
            except Refused as e:
                why[f"version: {e}"] += 1
            except schema.SchemaError:
                why["version: the copy of the contract is not well formed"] += 1
    with verify.one_builder():
        late = census.limited(work, budget * (2 if twice and versions.suitable(contract) and versions.panics(contract) else 1))[1]
    why["out of time"] += late
    return contract["metadata"]["module"], contract["metadata"]["function"], out, dict(why), time.process_time() - start


def read_contracts(path):
    """(contract, the regions it runs) for every complete one."""
    return ((c, near) for c, near, _ in _with_sizes(path))


def _with_sizes(path):
    """The same, and how many bytes the contract has in its file."""
    for f in sorted(Path(path).glob("*.jsonl")):
        here = [(c, len(line.encode())) for line in f.read_text(encoding="utf-8").splitlines() if "kind" in (c := json.loads(line))]
        at = {(c["metadata"]["module"], c["metadata"]["region_id"]): c for c, _ in here}
        for c, size in here:
            if not c["contract_complete"] or c["kind"] not in LOOK:
                continue
            near, stack = {}, [c]
            while stack:
                x = stack.pop()
                for e in x["effects"]:
                    k = e.get("child" if e["kind"] == "loop_call" else "callee") if e["kind"] in schema.CALLS else None
                    y = at.get((c["metadata"]["module"], k))
                    if y is not None and k not in near and y["contract_complete"]:
                        near[k] = y
                        stack.append(y)
            yield c, near, size


def limits():
    """{what is counted: the most of it that a region may have}"""
    out = {}
    for what, (variable, most) in LIMITS.items():
        said = os.environ.get(variable) or str(most)
        if not re.fullmatch("[0-9]+", said):  # a typing mistake must not look like a measurement
            raise SystemExit(f"{variable}={said}: a number is needed, 0 for no limit")
        out[what] = int(said) or float("inf")
    return out


def too_large(contract, size, most):
    """`size`: its bytes. `most`: from `limits`"""
    return contract["metadata"]["blocks"] > most["blocks"] or len(contract["body"]["nodes"]) > most["nodes"] or size > most["bytes"]


def plain(symbol):
    """A symbol without the hashes of its crates: they depend on the flags of the compiler."""
    return re.sub(r"Cs[0-9a-zA-Z]+?_", "Cs_", symbol)


def pick(manifest, native, placebo, hints):
    """(the manifest with only those functions that a run says are better for it, what it says about each of them). The three are what every
    function cost by itself: {plain name: instructions}. The same simplification without a hint must not do as well, or the proofs have
    earned nothing. A function that never ran stays as it was. What a call costs that takes the place of a loop is not seen here."""
    rows = [{"function": f["function"], "native": n[0], "placebo": n[1], "hints": n[2], "kept": n[2] < min(n[:2])}
            for f in manifest["functions"] for n in [[x.get(plain(f["function"]), 0) for x in (native, placebo, hints)]] if any(n)]
    keep = {r["function"] for r in rows if r["kept"]}
    functions = [f for f in manifest["functions"] if f["function"] in keep]
    return {**manifest, "functions": functions, "summary": {**totals(functions), "picked_from": manifest["summary"]}}, rows


def totals(functions):
    kinds = collections.Counter(("panic edge" if h["panic"] else "other edge") if h["kind"] == "edge" else h["kind"] for f in functions for h in f["hints"])
    return {"hints": sum(kinds.values()), **kinds, "functions": len(functions)}


def looped(manifest, records):
    """The manifest without the functions in which no loop changes. A panic that is checked for once costs next to nothing, and every function
    that is compiled anew moves all the code behind it."""
    functions = [f for f in manifest["functions"] if any(in_a_loop(h, records[f["module"], f["function"]]) for h in f["hints"])]
    s, t = manifest["summary"], totals(functions)
    lost = {"hint dropped: no loop of the function changes": s["hints"] - t["hints"]}
    return {**manifest, "functions": functions, "summary": {**t, "asked": s["asked"], "cpu_seconds": s["cpu_seconds"], "not_used": {**s["not_used"], **lost}, **{k: s[k] for k in ("timed_out",) if k in s}}}


def loopless(record):
    """Whether `looped` drops all that could be found out about a function. No block of it is in a loop, and nobody makes a second version of a loop
    that the record does not have (`places`)."""
    return not record.get("loops") and all(b["loop"] < 0 for b in record["blocks"])


def seal(manifest):
    """The text of a manifest. Its checksum is that of the same text with 64 zeros in place of the checksum."""
    text = json.dumps({"schema": SCHEMA, "sha256": "0" * 64, **{k: v for k, v in manifest.items() if k not in ("schema", "sha256")}}, indent=1) + "\n"
    return text.replace("0" * 64, hashlib.sha256(text.encode()).hexdigest(), 1)


def opened(text):
    m = json.loads(text)
    if m.get("schema") != SCHEMA or seal(m) != text:
        raise Refused("the manifest was changed after it was written")
    return m


def in_a_loop(hint, record):
    """Whether a hint changes what is done again and again."""
    return hint["kind"] == "version" or record["blocks"][hint["block"]]["loop"] >= 0


def assemble(found, records):
    """One entry per function. Hints that say the same are one hint."""
    functions = {}
    for module, function, hs in found:
        for h in hs:
            functions.setdefault((module, function), {}).setdefault(name(module, function, h), h)
    out = []
    for (module, function), hs in sorted(functions.items()):
        r = records[module, function]
        out.append({"module": module, "function": function, "hook": r.get("hook", "optimizer_early"), "fingerprint": r["fingerprint"], "blocks": len(r["blocks"]), "hints": [{"id": i, **h} for i, h in sorted(hs.items())]})
    return out


def plan(contracts, record, workers=2, budget=12, only=None, log=lambda *_: None, twice=True, with_tables=False, everywhere=False):
    """The manifest as a dict. `only`: a set of functions to look at. `twice`: also hints that make a second copy of a loop.
    `with_tables`: also those that turn branches into a small table. `everywhere`: also in functions where no loop changes. Without it nobody is asked
    about a function that has no loop, and such a function is never late. The same goes for a region that is larger than LIMITS allow.
    If a region ran out of time, summary["timed_out"] has the [module, function] of every such region, sorted. What is said about these may lack something,
    and about all others it is complete."""
    records, jobs, seen, why, most = read_records(record), [], set(), collections.Counter(), limits()
    for c, near, size in _with_sizes(contracts):
        key = c["metadata"]["module"], c["metadata"]["function"]
        if only is not None and key[1] not in only:
            continue
        why["regions"] += 1
        if schema.guarded(c):
            why["region skipped: only its fast path is described"] += 1
        elif key not in records:
            why["region skipped: no record of the function"] += 1
        elif c["metadata"]["region_id"] + key[0] not in seen:
            seen.add(c["metadata"]["region_id"] + key[0])
            if not everywhere and loopless(records[key]):
                why[NO_LOOP] += 1
            elif too_large(c, size, most):
                why[TOO_LARGE] += 1
            else:
                jobs.append((c, near, records[key], budget))
    seen = {}
    # A scan has no say in what is true, and saves asking about what a run refuted. But other guesses are made with it than without, so what is
    # skipped counts here: whether there is a scan, and with it the hints of all others, must not depend on that.
    if jobs and scan.available() and len(jobs) + why[NO_LOOP] + why[TOO_LARGE] > 100:
        with tempfile.TemporaryDirectory(prefix="pare-scan-") as d:
            asked = Path(d, "asked.jsonl")
            asked.write_text("".join(json.dumps(c) + "\n" for c, *_ in jobs), encoding="utf-8")
            seen = scan.scan([asked], f"{d}/seen.jsonl", max(1, workers))
    jobs = [(*j, seen.get(regions.RegionContract(j[0]).digest), twice, with_tables) for j in jobs]
    found, late, cpu, start = [], set(), 0, time.monotonic()
    for i, (module, function, hs, no, seconds) in enumerate(census.in_processes(one_region, jobs, workers) if workers else map(one_region, jobs), 1):
        found.append((module, function, hs))
        why.update({k: v for k, v in no.items() if v})
        if no.get("out of time"):
            late.add((module, function))
        cpu += seconds
        if i % 1000 == 0:
            log(f"  {i} of {len(jobs)} regions, {time.monotonic() - start:.0f} s")
    functions = assemble(found, records)
    m = {"checker": hacks.proof_cache.checker(), "summary": {**totals(functions), "asked": len(jobs), "cpu_seconds": round(cpu, 1), "not_used": dict(why), **({"timed_out": sorted(map(list, late))} if late else {})}, "functions": functions}
    return m if everywhere else looped(m, records)


def recheck(manifest, contracts, record):
    """[(hint, what is wrong with it)] for a manifest from anywhere. Every claim goes through the gate again, and a hint has to be word
    for word what follows from its claims."""
    records, bad = read_records(record), []
    here = {(c["metadata"]["module"], c["metadata"]["region_id"]): (c, near) for c, near in read_contracts(contracts)}
    for f in manifest["functions"]:
        r = records.get((f["module"], f["function"]))
        for h in f["hints"]:
            try:
                if r is None or r["fingerprint"] != f["fingerprint"] or len(r["blocks"]) != f["blocks"]:
                    raise Refused("no record of this function")
                if (f["module"], h["region"]) not in here:
                    raise Refused("no contract of this region")
                region = census.family(*here[f["module"], h["region"]]).settled()
                if h["kind"] == "version":
                    gone = {x["index"] for y in f["hints"] if y["kind"] == "edge" and y["region"] == h["region"] for x in y["claims"]}
                    mine = [version(census.family(*here[f["module"], h["region"]]), r, gone)]
                elif h["kind"] == "table":
                    mine = [table(region, r, *h["nodes"], [int(v) for v in h["values"]])]
                else:
                    mine = hints(region, r, hacks.from_words(h["claims"][0]))
                mine = [dict(x, id=name(f["module"], f["function"], x)) for x in mine]
                fair = lambda x: {k: v for k, v in x.items() if k not in ("solver_goals", "rewritten")}  # noqa: E731  (how, not what)
                if fair(h) not in map(fair, mine):
                    raise Refused("the hint says more than its proof")
            except (Refused, KeyError, TypeError, IndexError, ValueError, schema.SchemaError) as e:
                bad.append((h.get("id"), repr(e) if not isinstance(e, Refused) else f"{e} ({e.gate})" if e.gate else str(e)))
    return bad


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recheck", type=Path, metavar="HINTS")
    p.add_argument("contracts", type=Path)
    p.add_argument("record", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--budget", type=float, default=12)
    p.add_argument("--cache", type=Path)
    p.add_argument("--tables", action="store_true")
    p.add_argument("--everywhere", action="store_true")
    a = p.parse_args(argv)
    if a.cache:
        os.environ["PARE_CONTRACT_CACHE"] = str(a.cache.resolve())
    if a.recheck:
        verify.TIMEOUT_MS = laws.DEAD_MS = PATIENT_MS
        bad = recheck(opened(a.recheck.read_text()), a.contracts, a.record)
        print("\n".join(f"{i}: {why}" for i, why in bad) or "every hint was proved again")
        return bool(bad)
    m = plan(a.contracts, a.record, a.workers, a.budget, log=lambda *x: print(*x, flush=True), with_tables=a.tables, everywhere=a.everywhere)
    a.out.write_text(seal(m))
    print(json.dumps(m["summary"], indent=1))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
