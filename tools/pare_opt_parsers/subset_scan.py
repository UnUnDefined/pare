#!/usr/bin/env python3
"""Which loops get a search in front that skips bytes on which a turn only counts: contracts of layer 1 and a survey -> candidates for `seq_subset_scan`.

    EVIS_PLUGIN=<libevis.so> python3 -B tools/pare_opt_parsers/subset_scan.py <contracts> <survey> [-o plan.json] [--workers N] [--only name]

`<survey>/subset_scan.jsonl` is from `surveySubsetScan` in llvm-plugin/evis/evis_seq_subset_scan.cpp, `<survey>/seq/*.json` says at which place of the pipeline a function had
which fingerprint. Nothing in them is believed: a loop is planned if all of `subset_scan_proofs.py` holds for it. The set of bytes comes from the loop, and which kernel looks
for it depends on nothing but the set (`choose`). No byte is special here, and no function has a name.

A candidate says how many turns have to be left (`MIN`). With fewer, a few instructions run in front of the loop and nothing else. Where data can end the loop, the number of
turns that are left says nothing about how long the text is. There the first turns are copied in front of all that (`peel`), and a text that ends within them pays nothing.
Where the loop goes on behind a byte that is not in the set, it makes some turns of its own (`again`) and then searches once more, for as long as that pays: `first`, `ask` and
`cap` are the numbers of `CreditRule` in evis_seq_byterun.h. The loop itself is never changed.
"""
import argparse
import collections
import ctypes
import hashlib
import json
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from evis_opt import adapters, plan_schema, types  # noqa: E402
from pare_contract import census, region as regions, schema, verify  # noqa: E402
from pare_opt_parsers import kernels, subset_scan_proofs as proofs  # noqa: E402
from pare_opt_parsers.state_skip import lean, members, unknown  # noqa: E402
from pare_opt_x86 import byte_class  # noqa: E402
from pare_opt_x86.planner import No, show  # noqa: E402

SECONDS = 60  # for one loop
KIND = "seq_subset_scan"
# The first of these that can say it gets the set. Their cost for 32 bytes is in `adapters.CLASS`.
ORDER = byte_class.ORDERS["subset"]
MIN = {"sign": 16, "eq1": 16, "eq2": 16, "eq3": 16, "range": 16, "nib": 16, "high": 32, "low": 32, "full": 32}  # turns that have to be left
MIN_COPY = 32   # the same if the bytes are copied: the test of the areas and a second call make the entry one that `arbiter.HEAVY_ENTRY` calls heavy
# What an input pays that is too short: a subtraction for the turns that are left, and a comparison that is one uop with its branch. For each further counter that can end the
# loop another subtraction and a minimum. The push that a function without a call now makes to align its stack is not in here, and in no other count of this kind.
SHORT, SHORT_MORE = 2, 3
# Turns in front of the search if data can end the loop: a token of eight bytes and the byte behind it, which ends the loop. Measured with eight loops (`test_evis_subset_scan.py
# --times`): with four a token of 4 to 7 bytes took up to twice as long as before, and with eight one of 8 bytes, for then it is the search that finds out that nothing is left.
PEEL = 9
# The same if no byte outside the set lets the loop go on: such a search comes once, and a token of up to 15 bytes ends in front of it. Against 9 turns this is better for tokens that
# all have about the same length, and costs a third of the gain at 16 to 40 bytes (`test_evis_byterun.py --times`).
PEEL_SEARCH = 16
LONGEST = 96  # LLVM instructions in a turn that is copied. As in evis_seq_byterun.cpp
COPIED, INLINE = 1024, 1620  # what the plugin wants at most in all copies together, and bytes of machine code that the arbiter allows them (`COPIES_MAX`)
# Turns between two searches. One is enough, as the credit sees to it that a search which finds little is not tried again soon (`arbiter.AGAIN_MIN_BACKOFF`). Against eight turns that is
# up to 2.5 times as fast where 2% of the bytes or less stop a search, up to a fifth slower where 5 to 10% do, and the same from 20% on. And the function has seven copies of a turn less.
AGAIN = 1
CREDIT = {"first": 8, "ask": 8, "cap": 64}  # bytes
# Not for a copy that widens: two calls and a test of the areas against a turn of less than one cycle. It gained only if fewer than 1 in 50 bytes stopped it, and lost up to 6% if more did
COMES_BACK = ("none", "copy1")
COPYING = {"none": (0, 0), "copy1": (5 / 32, 12), "widen1to4": (5 / 8, 14)}  # copy_mode -> (instructions for each byte, for the test and the call)
NOT_PROVED = ["that areas which the loop reads through other pointers stay as they are: a turn on a byte of the set reads nothing else",
              "that the plugin finds the same loop, byte and set in the code: it does so on its own, for all 256 bytes, and refuses a plan that says otherwise",
              "the branches around the kernel and that LLVM compiles its calls as their convention says: tested with compiled loops"]


# -- a kernel for a set -----------------------------------------------------------------------------------------------------------

rows_for = byte_class.rows


def choose(idle):
    """(class, tables) for a set of bytes: the first in `ORDER` that can say it. There is always one, for `full` can say everything."""
    return byte_class.choose("subset", idle)


# -- one loop ----------------------------------------------------------------------------------------------------------------------

def one_turn(job):
    """(what is known about the turn, None) or (None, why not). Runs in a process of its own."""
    c, row = job

    def late(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, late)
    signal.setitimer(signal.ITIMER_REAL, SECONDS)
    try:
        r = regions.RegionContract(lean(c)).settled()
        needs = proofs.poison(r.contract)
        turn = proofs.Turn(r.contract, row)
        goals, stats = turn.prove()
        if not r.check().ok:
            raise No("the contract does not hold: " + "; ".join(r.check().problems[:2]))
        return {"goals": goals, "solver_queries": stats.queries, "rewritten": stats.rewritten, "contract": r.digest, "noundef": [list(x) for x in needs]}, None
    except No as e:
        return None, str(e)
    except TimeoutError:
        return None, f"not decided in {SECONDS} s"
    except (verify.Unsupported, KeyError, ValueError, IndexError, TypeError, AttributeError, RecursionError) as e:  # the last one: `poison` follows operands by calling itself
        return None, unknown(e)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def turns_in_front(row):
    """How many turns to peel. None if only counters end the loop: then the first test knows all. Also none if a turn cannot be copied or is too long, and the arbiter refuses
    such a loop."""
    if not row["leaves"] or not row["copyable"] or row["size"] > LONGEST:
        return 0
    return PEEL if row["goes_on"] or not fits(row, PEEL_SEARCH) else PEEL_SEARCH


def turns_between(row, mode, peel):
    """How many turns lead back to the search, behind `peel` in front of it. None if there is nothing to come back for, or if all copies together would be too much code."""
    return AGAIN if row["goes_on"] and mode in COMES_BACK and row["copyable"] and row["size"] <= LONGEST and fits(row, copied(peel, AGAIN)) else 0


def copied(peel, again):
    """Turns that are in the function once more. Where nothing is peeled, texts that are too short from the start have a loop of their own (`shortTextsApart` in the plugin)."""
    return peel + again + (again > 0 and not peel)


def fits(row, turns):
    return turns * row["size"] <= COPIED and inline(turns, adapters.SEARCH_SCALAR, row["size"]) <= INLINE


def inline(turns, scalar, size):
    """Bytes of machine code that stay in the function: the copies of the turns and the way to the search. `size`: LLVM instructions in a turn. As in `adapters`, half of them are
    free or a part of others."""
    return adapters.STUB + adapters._copies(turns, max(scalar, size / 2))


def price(name, rows, mode, scalar, least, peel, bounds, size, again=0):
    """What the arbiter wants to know. By count, from the source of the kernels, and without the way into the cold function and back, as in `adapters.from_parsers`:
    the gates were set with numbers like these. The search is a function of its own, but the copies of the turns in front of it and on the way back are not."""
    each, once = COPYING[mode]
    n, _ = adapters.CLASS[name]
    entry = adapters.GUARD + adapters.SEARCH_ENTRY + n + len(rows) + once
    short = 0 if peel else SHORT + SHORT_MORE * max(0, bounds - 1)  # the peeled turns are copies of the loop's own, with nothing added
    return types.CostVector(scalar, (adapters.SEARCH_LOOP + n) / 32 + each, entry, peel, least, inline(copied(peel, again), scalar, size), True, short_exit_uops=short)


def places(survey):
    """{(function, fingerprint): places of the pipeline at which it was seen}"""
    from evis_opt import _context
    out = collections.defaultdict(set)
    for (function, hook), ir in _context.fp_index(survey).items():
        out[function, ir].add(hook)
    return out


def gather(contracts, survey, only=None):
    """([(contract, row of the survey, hook)], why others were left out). One byte for each loop: the one that is copied, else the one with the largest set."""
    from evis_opt import _context
    found, seen, refused = collections.defaultdict(list), places(survey), collections.Counter()
    for c in schema.load(contracts, check=False).contracts:
        m = c["metadata"]
        if c["kind"] == "loop" and (only is None or only(c)):
            found[m.get("function"), m.get("hook") or _context.EARLY, m.get("header_block")].append(c)
    best = {}
    for row in _context.rows(Path(survey) / "subset_scan.jsonl"):
        hooks = seen.get((row["function"], row["ir"]), ())
        if len(hooks) != 1:
            refused["the function has no single fingerprint"] += 1
            continue
        hook, = hooks
        at = row["function"], hook, row["header"]
        if at not in found:
            refused["no contract" if only is None else "not asked for"] += 1
            continue
        if row["second"] == row["bytes"]:  # `sum += byte` has 256 groups of one byte. Which of them comes first says nothing about the loop
            refused["no set of bytes is larger than all others"] += 1
            continue
        if at in best:
            refused["another byte of this loop is better"] += 1
        best[at] = max(best.get(at, row), row, key=lambda x: (x["copy_mode"] != "none", x["bytes"]))
    out = []
    for at, row in sorted(best.items()):
        c = found[at]
        if len(c) != 1:
            refused["no single contract"] += 1
        elif not c[0]["contract_complete"]:  # one that is about a fast path alone (`schema.guarded`) has to be complete for that path. `validate` asks no more of the others
            refused["the contract is not complete"] += 1
        elif schema.has_float(c[0]):
            refused["floating point"] += 1
        else:
            out.append((c[0], row, at[1]))
    return out, refused


def make(contracts, survey, workers=1, only=None, least=None):
    """(candidates, evidence by proof id, Counter of refusals). `only`: a test on contracts. `least`: turns that have to be left, instead of `MIN`."""
    register()
    jobs, refused = gather(contracts, survey, only)
    loops, candidates, evidence = adapters.Loops(contracts), [], {}
    for (c, row, hook), (facts, why) in zip(jobs, _in_order([(c, row) for c, row, _ in jobs], workers)):
        if facts is None:
            refused[why[:110]] += 1
            continue
        m, idle, mode = c["metadata"], members(row["set"]), row["copy_mode"]
        name, rows = choose(idle)
        hexed = tuple(r.hex() for r in rows)
        try:
            done = proofs.ensure(proofs.needed(name, hexed, row["set"], mode))
        except No as e:
            refused[str(e)[:110]] += 1
            continue
        at = m["function"], hook, m["header_block"]
        about = loops.facts(*at, data_exit=row["leaves"] > 0, idle_bytes=len(idle))
        peel = turns_in_front(row)
        again = turns_between(row, mode, peel)
        cost = price(name, rows, mode, float(adapters.SEARCH_SCALAR), least or (MIN[name] if mode == "none" else max(MIN[name], MIN_COPY)), peel, row["bounds"], row["size"], again)
        params = dict(sorted({"loads": [row["loads"]], "class": name, "tables": list(hexed), "set": row["set"], "copy": mode, "min": cost.min_turns, "peel": peel, "outline": True, **({"again": again, **CREDIT} if again else {})}.items()))
        if mode == "widen1to4":
            params["widen"] = proofs.compiled()[0]
        more = {"claim": "a turn on one of these bytes counts" + (" and copies the byte" if mode != "none" else "") + ", and does nothing else", "idle": show(idle), "idle_bytes": len(idle), "turn": facts,
                "kernel": proofs.search_name(name, rows), "proofs": [{k: r[k] for k in ("name", "queries", "proved")} for r in done.values()], "moves": row["moves"], "copy": mode,
                "variable_stride": row["has_variable_stride_complement"], "bytes_that_end_the_loop": row["leaves"], "goes_on": row["goes_on"], "contract": facts["contract"], "module": row["module"], "function": m["function"], "demangled": m.get("demangled", ""),
                "source": m.get("source", ""), "not_proved_here": NOT_PROVED}
        proof = hashlib.sha256(json.dumps([*at, params, more], sort_keys=True).encode()).hexdigest()
        evidence[proof] = more
        candidates.append(types.OptCandidate("evis_seq", "subset_scan", row["module"], m["function"], adapters._HOOK[hook], row["ir"], m["header_block"], m["region_id"], facts["contract"], params, cost, proof,
                                             more, about))
    return candidates, evidence, refused


def _in_order(jobs, workers):
    """The answers of `one_turn`, in the order of the jobs. `census.in_processes` gives them as they come."""
    said = dict(census.in_processes(_numbered, list(enumerate(jobs)), workers)) if jobs else {}
    return [said[i] for i in range(len(jobs))]


def _numbered(job):
    return job[0], one_turn(job[1])


# -- a plan -------------------------------------------------------------------------------------------------------------------------

def register():
    """Makes this kind known to evis_opt, in this process. Goes away once types.py and plan_schema.py have these two lines themselves (WG-G.1)."""
    types.PLACES.setdefault(("evis_seq", "subset_scan"), ("stage2_lowering", "seq", KIND))
    plan_schema.KINDS["seq"].add(KIND)


def entries(candidates):
    """Lines for `stage2_lowering`, without asking the arbiter"""
    return [{"id": f"seq-subset-{c.proof_id[:16]}-{c.header_block}", "engine": c.plan_engine, "kind": c.plan_kind, "function": c.function, "region": c.region_id, "hook": c.plan_hook, "ir_sha256": c.ir_fingerprint,
             "header": c.header_block, "priority": 0, "params": c.params, "proof": c.proof_id} for c in candidates]


def write_plan(path, lines, vec_source="0" * 64):
    """`vec_source` stands for the kernels of Engine A, and there is none of them in here"""
    register()
    plan = plan_schema.build_plan({"stage2_lowering": lines}, vec_source, kernels.evis_digest())
    plan_schema.write_plan(path, plan)
    return plan


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("contracts"), a.add_argument("survey"), a.add_argument("-o")
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--only", default="", help="only functions with this in their name")
    a = a.parse_args(argv)
    found, evidence, refused = make(a.contracts, a.survey, a.workers, lambda c: a.only in (c["metadata"].get("function") or ""))
    for c in found:
        x = evidence[c.proof_id]
        print(f"{x['demangled'] or c.function} {c.region_id}: {c.params['class']}, copy {x['copy']}, idle {x['idle']}, {x['turn']['goals']} goals, from {c.params['min']} turns on")
    for why, n in refused.most_common():
        print(f"{n:5} {why}")
    if a.o:
        write_plan(a.o, entries(found))
        Path(a.o).with_suffix(".proofs.json").write_text(json.dumps(evidence, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
