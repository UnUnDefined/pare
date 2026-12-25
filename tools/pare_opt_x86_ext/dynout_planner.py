#!/usr/bin/env python3
"""Which loops with a cursor and which copies get a fast way in front, what that costs, and the proof for each: contracts of layer 1 and a survey -> entries
of evis.plan.v1.

    python3 -B tools/pare_opt_x86_ext/dynout_planner.py <contracts> <survey> <plan> [--workers N] [--only name] [--copies] [--longest N]

Contracts and survey come from one module, see `planner.py`; the survey of `surveyDynOut` lies in `<survey>/dynout`. Nothing in it is believed. A loop is
planned if everything in `dynout_proofs.py` that its kind needs is proved:

  compact  the turn, the conditions in front, the block that asks who is kept, and the pieces that put eight elements side by side
  expand   the turn, the conditions in front, the block
  copy     the turn, the conditions in front, the two moves of 16 bytes, the kernel for copies within one area
  blocks   the two moves of 16 bytes, and with --longest the kernel for blocks. There is no turn to be proved: what stands there is
           llvm.memcpy or llvm.memmove, and the same bytes are copied
  partition  the turn, the conditions in front, a turn without its stores, and a piece for each output that puts four elements side by side

and if it pays, which nobody can know for sure: it depends on the data. docs/wave_g_t3_dynout_report.md has the times. Copies of areas that may overlap
are planned with --copies only, as in `planner.py`: LLVM has vectors for them, which are better for some lengths and distances.

EVIS_DYNOUT_COMPACT, EVIS_DYNOUT_COPIES, EVIS_DYNOUT_BLOCKS and EVIS_DYNOUT_PARTITION, 0 or 1, say which kinds are planned, as for `moving` in evis_opt/vec.py. There a kind that nobody names is
off. Here nothing changes if they are not set, because whoever calls this planner has asked for all kinds. Each row says what was set.

A compaction without a branch (`*out = x; out += keep`) is `steady`: it takes the same time whatever data keeps, and so does its kernel. evis_opt/vec.py plans those alone, and only for loops that are
long enough.

What comes out are `OptCandidate`s for the arbiter, or by `entries` lines of a plan without one.
"""
import argparse
import collections
import dataclasses
import functools
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
from evis_opt import plan_schema  # noqa: E402
from evis_opt.adapters import BYTES_PER_INSTRUCTION, KERNELS, LANES_ENTRY, LENGTH_TEST, STUB, Loops  # noqa: E402
from evis_opt.types import CostVector, OptCandidate  # noqa: E402
from pare_contract import region as regions, schema  # noqa: E402
from pare_opt_x86_ext import dynout_isa, dynout_proofs, kernels, machine, planner, proofs, turns  # noqa: E402
from pare_opt_x86_ext.machine import M  # noqa: E402

SWITCHES = {"compact": "EVIS_DYNOUT_COMPACT", "expand": "EVIS_DYNOUT_COPIES", "copy": "EVIS_DYNOUT_COPIES", "blocks": "EVIS_DYNOUT_BLOCKS", "partition": "EVIS_DYNOUT_PARTITION"}
APART = 4  # instructions that ask whether two areas are apart
LATCH = 2  # counting and jumping, once for each block
CURSOR = 1  # moving on, once for each eight elements
CALL = 20  # instructions of a call of memcpy for a few bytes: the call, asking for the length, the moves, the way back
ASKS = 2  # comparisons with their jumps in front of each block that is copied: fewer than 32 bytes? At least 16? See `lengthFirst` in the plugin
PAIR = 6  # uops that ask whether two areas of a partition are apart, counted in the machine code of eight loops
CUT_LEAST = 2  # turns of a partition from which its fast loop pays. That is measured: glidesort is faster with 2 than with 8, 16 or 32
HEAVY = 24, 32  # `HEAVY_ENTRY` and `HEAVY_TURNS` of the arbiter, which lets a loop with a dear entry go only if it makes many turns. A partition says so by itself, and is not refused
HOOK = {"optimizer_early": "OptimizerEarly", "vectorizer_start": "VectorizerStart"}
MOVES = (M.VMOVDQU, M.VMOVDQA, M.VMOVUPS, M.VMOVAPS, M.VMOVUPD, M.VMOVAPD, M.VMOVD, M.VMOVQ, M.MOV)
NOT_PROVED = ["areas with `ask` false are apart, and with slack nobody has written to the output yet: LLVM's analyses in the plugin", "that LLVM compiles these pieces in their new place as it did alone",
              "that nobody else knows the address of a buffer on the stack (`privateRoom` in the plugin)",
              "that the plugin freezes what it loads and what comes from outside, once for all uses: undef and poison are numbers for the proofs",
              "the branches around them, the copy of the loop and the values behind it: tested with compiled loops"]


# -- what it costs --------------------------------------------------------------------------------------------------------------

def spent(code, moving, registers=None):
    """Instructions that have to be done again each time, given what is another one each time. The rest is computed in front of the loop. `registers` points to values
    that lie in memory in the sample and in registers in the loop: what only brings them or puts them back is free."""
    base, info = iced.RegisterExt.full_register, machine._INFO
    again, out = set(moving), 0
    for i in dynout_isa.reached(code):
        if i.mnemonic in (M.VZEROUPPER, M.NOP, M.PUSH, M.POP, M.RET):
            continue
        used = info.info(i)
        reads, writes = ({base(u.register) for u in used.used_registers() if u.access in some} for some in (machine._READ, machine._WRITE))
        stores = any(m.access in machine._WRITE for m in used.used_memory())
        free = registers is not None and i.mnemonic in MOVES and base(i.memory_base) == registers
        if reads & again or stores or free:
            out += not free
            again |= writes
        else:
            again -= writes
    return out


R = iced.Register
STREAMS = (R.RDX, R.RCX, R.R8, R.R9)
KNOWN = ("const", "sym", "init", "start", "turn")  # formulas that nobody has to compute in front of a loop
LEAST = 2  # uops of the smaller one of two numbers: compare, and move if
CLAMP = 3  # the same with 2^56, a number that has to be brought into a register first. It keeps sizes from wrapping
SIGN = 2  # a signed number as an unsigned one with another zero. That one is as long as 2^56
COUNTS = 10  # instructions of a loop that keeps count of whether its kernel pays: two numbers more in each turn, asked in front of the kernel and set behind it


def asks(x, text):
    """Does the loop keep count of whether the kernel pays (`PreparedDynOut::asks` in the plugin)? An expansion does if data decides whether a turn is of the usual kind. Ways
    through a turn that all write the same elements are no reason for it."""
    return x["mode"] == "expand" and text["when"] is not None and text["nodes"][text["when"]]["op"] != "const"


def steady(x, contract):
    """Is this a compaction whose loop does the same for all data? It is a single block, so nothing branches but the end of a turn, and it writes in every turn, whether the element
    stays or not."""
    return x["mode"] == "compact" and x["about"].get("scribbles") is True and contract["metadata"].get("blocks") == 1


def front(t, mode):
    """Uops until a run knows that it has too few turns: the turns that each counter and each cursor allows (`turnsOf` in the plugin), the smallest of these numbers, and the
    test, which has one subtraction in it already. Counters and cursors begin at a number that the compiler knows, nearly always at zero, so a condition about nothing else is
    gone before the program runs. In front of a copy two things more stand before the first branch: the clamp, and everything that has to be true once."""
    d, out, some = t.d, 2 * bool(t.d["scribbles"]), 0
    begin = {x["first"] for k in ("slots", "cursors") for x in d.get(k, ())}
    for g, clock in [(g, "turn") for g in d["count"]] + [(g, "kept") for g in d["room"]]:
        c, known, step = t.counter(g, clock)
        if not (known := set(known) - begin):
            continue
        out += len(known) + (c != 0) - 1 + turns.dividing(step) + SIGN * (g["kind"] == "signed") + LEAST * bool(some)
        some += 1
        if clock == "kept" and (g["step"], g["most"]) != (1, 1):  # `turnsWithin`: less what the last block may take, over what a turn takes, and nothing if there is not even that
            out += 1 + LEAST + (1 + turns.dividing(g["step"]) if g["step"] else 0)
    return LENGTH_TEST + max(0, out + (CLAMP + once(t) if mode == "copy" else 0) - 1)


def once(t):
    """Uops of the conditions that have to be true once, whatever the length"""
    some = t.below([g["node"] for g in t.d["once"]])
    return len(t.d["once"]) + sum(t.nodes[i]["op"] not in KNOWN for i in some)


@functools.lru_cache(None)
def wide_size():
    """Bytes of the function that copies longer blocks"""
    kernel, before, after = dynout_proofs.wide_copy()
    return len(dynout_proofs.elf.assemble("copy", before + kernel + after)[0])


def price(x, turn, spec, codes, slack=False, longest=0, parsed=None):
    """What the arbiter wants to know. `spec`: the sample of a block, or none for copies. `longest`: as for `make`"""
    d, mode = turn, x["mode"]
    if mode in ("copy", "blocks"):
        if not all(isinstance(b, dict) for b in d["blocks"]):
            raise ValueError(turns.no_block(d["blocks"]))
        pieces = [len(dynout_isa.reached(codes[b["name"]])) for b in d["blocks"]]
        if mode == "copy":  # a turn is one byte. Only the kernel for long copies is a function of its own. The way there and the two moves stand in front of the loop
            short = front(turns.Turn(d["text"]), mode)
            entry = LANES_ENTRY + short - LENGTH_TEST
            size = (pieces[0] + short) * BYTES_PER_INSTRUCTION + STUB
            return CostVector(x["steps"], pieces[0] / 16, entry, 0, 16, size, True, short_exit_uops=short, inline_bytes=size, helper_bytes=KERNELS["copy"].size)
        # A turn is one of the loop around the calls. Nothing stands in front of that loop. Every block pays for the questions about its length, and one that is too
        # short or too long pays for them and then for its call. So that is what goes in vain, and nobody knows how often: a loop has to make enough turns that a
        # few blocks of the right length can be expected. The plugin does not count them. It is the arbiter that leaves out loops that are known to be shorter.
        about = x["about"]
        if turns.parse(d["text"]) != about or not isinstance(about.get("copies"), list) or not about["copies"] or any(k not in ("memcpy", "memmove") for k in about["copies"]):
            raise ValueError("inconsistent block copies")
        calls = len(about["copies"])
        test = (ASKS + bool(longest)) * calls  # is it too long for the kernel as well?
        each = max(pieces) * calls + test
        size = each * BYTES_PER_INSTRUCTION + STUB * calls * bool(longest)
        first = CostVector(CALL * calls, each, test, 0, 0, size, False, short_exit_uops=test, inline_bytes=size, helper_bytes=wide_size() if longest else 0)
        return dataclasses.replace(first, min_turns=max(16, 2 * first.breakeven))
    w, code = spec["lanes"], codes[spec["name"]]
    t = parsed if parsed is not None else turns.Turn(d["text"])
    if mode == "partition":  # every piece runs once for `lanes` steps. One turn stays one turn, or `lift` of them become one
        about, _ = dynout_proofs.cut_of(t)
        lift = about["lift"]
        each = LATCH + spent(code, STREAMS[:len(t.streams)], R.RSI)
        each += sum((CURSOR + spent(codes[n], (R.RDI, R.RSI, R.RDX), R.RDI)) * (len(o["vals"]) // w) for n, o in zip(spec["units"], about["targets"], strict=True))
        each += sum(p["group"] == -1 and int(p["always"]) != 0 for p in about["phis"]) * (lift > 1)  # a loop that was not unrolled does that in each turn, so its `steps` have it
        entry = LANES_ENTRY + PAIR * sum(x["ask"] for x in about["pairs"])
        if about["own"]:  # is there room, and the copy of the buffer
            entry += APART + sum(len(dynout_isa.reached(codes[spec["own"][k]])) - 1 for k in ("save", "back"))
        # `places_table` lives in `.rodata` (data, not I-cache executable code), matching `compact` below (`helper_bytes=0`).
        size = round((each + entry) * BYTES_PER_INSTRUCTION)
        return CostVector(x["steps"], each / lift, entry, 0, HEAVY[1] if entry > HEAVY[0] else CUT_LEAST * lift, size, False, short_exit_uops=LENGTH_TEST + 2, inline_bytes=size)
    each = LATCH + spent(code, STREAMS[:len(t.streams)], R.RSI if mode == "compact" else None)
    if mode == "compact":
        each += sum(CURSOR + spent(codes[n], (R.RDI, R.RSI, R.RDX), R.RDI) for n in spec["slack" if slack else "units"])
    counts, short = asks(x, t.d), front(t, mode)
    entry = LANES_ENTRY + APART * (sum(bool(s["ask"]) for s in t.streams) + bool(slack)) + 2 * counts + once(t) + short - LENGTH_TEST
    least = w if mode == "compact" else 4 * w if counts else 2 * w
    size = round((each + entry + COUNTS * counts + x["steps"]) * BYTES_PER_INSTRUCTION)
    return CostVector(x["steps"], each / w, entry, 0, least, size, False, short_exit_uops=short, inline_bytes=size, has_runtime_backoff=counts)


def width(x, turn, codes, force=None):
    """(sample, cost) of the number of turns at once, or None. More turns at once are cheaper as long as all of them are of the usual kind, and more expensive
    if not, and more turns are left over. Eight is nearly as good as sixteen for long inputs and better for short ones, so those that ask take
    eight; the others the narrowest that is nearly as good as the best one."""
    parsed = turns.Turn(turn["text"])
    costs = {b["lanes"]: (b, price(x, turn, b, codes, x["fresh"], parsed=parsed)) for b in turn["blocks"] if isinstance(b, dict)}
    if not costs:
        return None
    each = {w: c.kernel_uops_per_turn for w, (_, c) in costs.items()}
    if x["mode"] == "partition":  # nothing in the loop is a guess before, and nothing is one afterwards
        return next((c for w, c in costs.items() if force in (w, "any") or force is None and 1.25 * each[w] <= x["steps"]), None)
    if force not in (None, "any"):
        return costs.get(force)
    text = parsed.d
    good = [min(each)] if asks(x, text) else [w for w in each if each[w] <= 1.25 * min(each.values())]
    if force is None:  # a branch that data decides about is a wrong guess now and then, so for a loop with one it is enough to be as good
        branchless = text["scribbles"] or not x["forks"]
        good = [w for w in good if (1.5 if branchless else 1) * each[w] <= x["steps"]]
    return costs[min(good)] if good else None


# -- choosing and proving -------------------------------------------------------------------------------------------------------

def switched(mode):
    """(True or False if the environment says whether loops of this kind are planned, else None; the same in words). A typing mistake must not look like a measurement."""
    name = SWITCHES[mode]
    value = os.environ.get(name) or None
    if value not in (None, "0", "1"):
        raise SystemExit(f"{name}={value}: 0 or 1")
    return value and value == "1", f"{name}={value}" if value else f"{name} is not set"


def one_turn(job):
    machine.quiet()
    said, why = turns.answer(dynout_proofs.turn, job)
    return said or (None, why)


def one_proof(job):
    """One of the other proofs, or what went wrong with it"""
    machine.quiet()
    kind, args = job
    said, why = turns.answer(getattr(dynout_proofs, kind), args)
    return {"name": kind, "proved": False, "queries": 0, "seconds": 0, "why": why} if why else said


def gather(contracts, survey, only=None, refused=None, force=None):
    """[(contracts of this loop, loop of the survey, its turn, machine code, entrances, module)]. `refused` gets a row for each of the others."""
    known, out = {}, []
    for c in schema.load(contracts, check=False).contracts:
        if c["kind"] == "loop" and c["contract_complete"]:
            known.setdefault(planner.key(c), []).append(c)
    for m in kernels.survey(Path(survey) / "dynout"):
        mine = turns.selected(m, only, refused, force)
        if mine:
            names = {n for _, t in mine for b in t["blocks"] if isinstance(b, dict) for n in (b["name"], *b.get("units", ()), *b.get("slack", ()), *(b["own"][k] for k in ("save", "back") if "own" in b))}
            codes, enter = dynout_proofs.compiled(m["blocks"], names), proofs.functions(m["blocks"])
            out += [(known.get((x["function"], x["header"]), []), x, t, codes, enter, m) for x, t in mine]
    return out


def needed(x, turn, spec, codes, enter, longest):
    """[(kind, arguments)] of the proofs besides that of the turn"""
    text, mode = turn["text"], x["mode"]
    if mode == "blocks":
        return [("pair", (b["name"], codes[b["name"]])) for b in turn["blocks"]] + [("wide", ())] * bool(longest)
    head = spec["entrance_slack" if x["fresh"] else "entrance"]
    if mode == "partition":
        about, _ = dynout_proofs.cut_of(dynout_proofs.turn_of(text))
        if len(spec["units"]) != len(about["targets"]) or not all(n.startswith(dynout_proofs.four_name(o, about["groups"][o["group"]], about["wide"])) for n, o in zip(spec["units"], about["targets"])):
            raise ValueError("pieces for other outputs")
        if bool(about["own"]) != ("own" in spec) or about["own"] and spec["own"]["size"] != about["own"]:
            raise ValueError("pieces for another buffer")
        out = [("saved", (about["own"], codes[spec["own"]["save"]], codes[spec["own"]["back"]]))] if about["own"] else []
        return [("cut_entrance", (text, head, enter[head["name"]])), ("whole", (text, spec, codes[spec["name"]]))] + [("four", (n, codes[n])) for n in spec["units"]] + out
    out = [("entrance", (text, head, enter[head["name"]], x["fresh"]))]
    if mode == "copy":
        return out + [("pair", (spec["name"], codes[spec["name"]])), ("overlapping", ())]
    if mode == "expand":
        return out + [("expand", (text, spec, codes[spec["name"]]))]
    return out + [("front", (text, spec, codes[spec["name"]]))] + [("unit", (n, codes[n])) for n in spec["slack" if x["fresh"] else "units"]]


def region(contract):
    """What a plan says about a loop whose contract has no part in the proof"""
    r = regions.RegionContract(contract).settled()
    return {"region": r.id, "contract": r.digest, "goals": 0, "solver_queries": 0, "rewritten": 0}


def make(contracts, survey, workers=None, only=None, force=None, copies=False, longest=0):
    """(candidates, evidence by proof id, a row for every loop: the planned ones have an empty `why`, and all others a reason). `copies`: also copies of areas that may overlap. `longest`: blocks of 32 to so many
    bytes are copied by the kernel. `force`, for tests: this many turns at once, or "any" for the best number, whether it pays or not and
    whatever LLVM does itself."""
    rows, refused, wanted, loops = [], [], [], Loops(contracts)
    for found, x, turn, codes, enter, m in gather(contracts, survey, only, refused, force):
        mode = x["mode"]
        row = {"function": x["function"], "header": x["header"], "source": x.get("source", ""), "turn": x["turn"], "mode": mode, "slack": x["fresh"], "steps": x["steps"], "forks": x["forks"], "why": ""}
        rows.append(row)
        there = any(isinstance(b, dict) for b in turn["blocks"])
        try:
            on, row["switch"] = switched(mode)
            if mode in ("copy", "blocks"):
                choice = (turn["blocks"][0], price(x, turn, turn["blocks"][0], codes, longest=longest)) if there else None
            else:
                choice = width(x, turn, codes, force)
        except turns.MALFORMED as e:
            row["why"] = turns.unread(e)
            continue
        if on is False and force is None:
            row["why"] = f"loops of this kind are switched off: only with {SWITCHES[mode]}=1"
        elif mode == "copy" and not copies and not on and force is None:
            row["why"] = "areas that may overlap: only with --copies"
        elif x["vectorized"] and mode != "copy" and force is None:
            row["why"] = "LLVM vectorizes this loop itself"
        elif len(found) != 1:
            row["why"] = "no single contract"
        elif choice is None:
            row["why"] = "not cheaper" if there else turns.no_block(turn["blocks"])
        else:
            spec, cost = choice
            row["lanes"], row["cost"] = spec.get("lanes", 1), round(cost.kernel_uops_per_turn, 2)
            wanted.append((row, found[0], x, turn, codes, enter, m, spec, cost))
    ask = [w for w in wanted if w[0]["mode"] != "blocks"]
    checked = dict(zip((id(w[0]) for w in ask), planner.each(one_turn, [(c, x["about"], turn["text"]) for _, c, x, turn, *_ in ask], workers), strict=True))
    jobs = []
    for row, c, x, turn, codes, enter, m, spec, _ in wanted:
        facts, why = (region(c), None) if row["mode"] == "blocks" else checked[id(row)]
        row["turn_proof"] = facts
        row["why"] = why or ("" if facts else "the turn is not proved, and nobody says why")
        if facts:
            try:
                jobs += [(row, job) for job in needed(x, turn, spec, codes, enter, longest)]
            except turns.MALFORMED as e:
                row["why"] = turns.unread(e)
    first = {}  # each question once. The proof of the copy kernel shares itself out among processes, so it is not given to one of ours
    for i, (_, job) in enumerate(jobs):
        first.setdefault(planner.question(job), i)
    alone = [q for q in first if q[0] == "overlapping"]
    rest = [q for q in first if q not in alone]
    said = {q: one_proof(jobs[first[q]][1]) for q in alone}
    said |= dict(zip(rest, planner.each(one_proof, [jobs[first[q]][1] for q in rest], workers)))
    for row, job in jobs:
        r = said[planner.question(job)]
        row.setdefault("proofs", []).append(r)
        if not r["proved"]:
            row["why"] = row["why"] or f"not proved: {r['name']} {r.get('why') or 'no reason given'}"[:200]
    candidates, evidence = [], {}
    for row, c, x, turn, codes, enter, m, spec, cost in wanted:
        if row["why"]:
            continue
        hook = m.get("hook", "optimizer_early")
        more = {**{k: row[k] for k in ("function", "header", "source", "turn", "mode", "slack", "lanes", "cost", "steps", "forks", "turn_proof", "proofs")}, "module": m.get("module", ""), "not_proved_here": NOT_PROVED, **({"steady": True} if steady(x, c) else {})}
        proof = hashlib.sha256(json.dumps(more, sort_keys=True).encode()).hexdigest()
        evidence[proof] = more
        params = {"lanes": row["lanes"], "width": row["lanes"], "turn_sha256": x["turn"], "min": CUT_LEAST if x["mode"] == "partition" else cost.min_turns,
                  "dynout": {"mode": x["mode"], **({"slack": True} if x["fresh"] else {}), **({"longest": longest} if x["mode"] == "blocks" and longest else {})}}
        candidates.append(OptCandidate("evis_vec", "lanes", more["module"], x["function"], HOOK[hook], m["functions"][x["function"]], x["header"], row["turn_proof"]["region"], row["turn_proof"]["contract"],
                                       params, cost, proof, more, loops.facts(x["function"], hook, x["header"], data_exit=False)))
    candidates.sort(key=lambda c: (c.function, c.header_block))
    return candidates, evidence, rows + refused


# -- a plan ----------------------------------------------------------------------------------------------------------------------

def entries(candidates):
    """Lines for `stage2_lowering`, without asking the arbiter"""
    return [{"id": f"vec-dynout-{c.proof_id[:16]}-{c.header_block}", "engine": c.plan_engine, "kind": c.plan_kind, "function": c.function, "region": c.region_id, "hook": c.plan_hook, "ir_sha256": c.ir_fingerprint,
             "header": c.header_block, "priority": 0, "params": c.params, "proof": c.proof_id} for c in candidates]


def write_plan(path, candidates, vec_source, seq_kernels="0" * 64):
    """`seq_kernels` stands for the kernels of Engine B, and there is none of them in here"""
    plan = plan_schema.build_plan({"stage2_lowering": entries(candidates)}, vec_source, seq_kernels)
    plan_schema.write_plan(path, plan)
    return plan


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("contracts"), a.add_argument("survey"), a.add_argument("plan")
    a.add_argument("--workers", type=int, help="processes at once. Default: EVIS_WORKERS, which the CPU gate sets, else 2")
    a.add_argument("--only", default="", help="only functions with this in their name")
    a.add_argument("--copies", action="store_true", help="also copies of areas that may overlap")
    a.add_argument("--longest", type=int, default=0, help="copy blocks of 32 to so many bytes with a kernel. Default: leave them to memcpy, which was as fast")
    a = a.parse_args(argv)
    candidates, evidence, rows = make(a.contracts, a.survey, a.workers, lambda x: a.only in x["function"], copies=a.copies, longest=a.longest)
    write_plan(a.plan, candidates, kernels.evis_digest())
    proofs.publish(Path(a.plan).with_suffix(".proofs.json"), json.dumps({"entries": evidence, "loops": rows}, indent=1))
    print(f"{sum('turn' in r for r in rows)} loops with a cursor or a copy, {len(candidates)} planned")
    for r in rows:
        if not r["why"]:
            print(f"  {r['mode']:9} {r['lanes']:2} {'steps' if r['mode'] == 'partition' else 'turns'} at once, {r['cost']:5.2f} instructions for {r['steps']:3} steps  {r['function'][-60:]} {r['header']}  {r['source'][-50:]}")
    for k, n in collections.Counter(r["why"] for r in rows if r["why"]).most_common():
        print(f"{n:6} {k}")


if __name__ == "__main__":
    main(sys.argv[1:])
