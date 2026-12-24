#!/usr/bin/env python3
"""Which loops of Train apply a function to every byte? The question that decides whether a synthesizer is worth anything.

    python3 -B tools/pare_opt_synth/census.py look DIR OUT.json          one folder of contracts, no solver
    python3 -B tools/pare_opt_synth/census.py prove OUT.json             the maps in it, with both solvers
    python3 -B tools/pare_opt_synth/census.py report OUT.json ...        [--profile profile.json] [--json FILE]

Contracts come from `pare_contract/census.py coverage` (all code of a crate) or `pare_bench/runtime_bench.py` (the code that the
Train workloads run, with a profile). Train only: this file knows no other split.

A loop with a load of one byte and something that it writes lands in exactly one class:

  map, checked          what the synthesizer takes: one byte in, one byte out, at the same speed (`capture.py`)
  mixes bytes           a byte written depends on several that were read, or one that was read goes into several: hex, base32 and
                        base64, but also PNG filters, colour transforms and sorting. With a known function or a run-time table
  run-time table        a map, but the table is data of the program: there is no f to look at before it runs
  everything else       with the reason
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

SECONDS = 10  # per loop


def of_interest(c):
    """Cheap, on the JSON alone: a loop that loads single bytes and writes."""
    if c.get("kind") != "loop" or not c["contract_complete"]:
        return False
    return any(e["kind"] == "load" and e["bytes"] == 1 for e in c["effects"]) and any(e["kind"] == "store" or e["kind"].startswith("bulk") for e in c["effects"])


def group(shape):
    """The class of a loop, in the words of the report."""
    k = shape.kind
    if k in ("map", "checked"):
        return k
    if k.startswith("mixes bytes"):
        return "mixes bytes, run-time table" if "run time" in k else "mixes bytes, known function"
    if k == "the table is only known at run time":
        return "run-time table"
    return "other: " + k


def _late(*_):
    raise TimeoutError


def look(folder, out):
    """Rows for the loops of interest, one line of numbers for the rest."""
    from pare_opt_synth import capture
    signal.signal(signal.SIGALRM, _late)
    rows, count, final, seen = [], collections.Counter(), {}, {}
    for f in sorted(Path(folder).glob("*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for n, line in enumerate(fh):
                c = json.loads(line)
                if c["schema"] == "pare.llvm_post_opt.v1":
                    final[c["module"], c["function"]] = bool(c["is_vectorized"])
                    continue
                if c.get("kind") != "loop" or c["metadata"].get("on_demand"):
                    continue
                count["loops"] += 1
                count["with a contract"] += c["contract_complete"]
                if not of_interest(c):
                    continue
                count["bytes in, something out"] += 1
                m = c["metadata"]
                same = hashlib.sha256(json.dumps({**c, "metadata": None}, sort_keys=True).encode()).hexdigest()
                if same not in seen:
                    signal.setitimer(signal.ITIMER_REAL, SECONDS)
                    try:
                        seen[same] = capture.look(c)
                    except TimeoutError:
                        seen[same] = capture.Shape("not decided in time")
                    except (KeyError, ValueError, IndexError, ArithmeticError) as e:  # Unsupported is a ValueError
                        seen[same] = capture.Shape("error", note=repr(e)[:100])
                    finally:
                        signal.setitimer(signal.ITIMER_REAL, 0)
                s = seen[same]
                rows.append({"group": group(s), "why": s.kind, "note": s.note, "table": s.table.hex(), "legal": hex(s.legal), "lanes": s.lanes, "stride": s.stride, "contract": same[:16],
                             "function": m["demangled"], "symbol": m["function"], "module": m["module"], "region": m["region_id"], "source": m.get("source", ""), "guarded": c["region_mode"] != "full",
                             "file": f.name, "line": n})
    for r in rows:
        r["vectorized"] = final.get((r["module"], r["symbol"]))
    Path(out).write_text(json.dumps({"folder": str(folder), "count": count, "rows": rows}, indent=1))
    return rows


def prove(path):
    """`capture.prove` for every different map and checked map in a file of rows. The answer goes into the rows."""
    from pare_opt_synth import capture
    d, seen = json.loads(Path(path).read_text()), {}
    for r in d["rows"]:
        if r["group"] not in ("map", "checked"):
            continue
        if r["contract"] not in seen:
            with open(Path(d["folder"]) / r["file"], encoding="utf-8") as fh:
                c = json.loads(next(x for i, x in enumerate(fh) if i == r["line"]))
            shape, why = capture.prove(c)
            seen[r["contract"]] = why or ("proved" if shape.table.hex() == r["table"] and hex(shape.legal) == r["legal"] else "another function than the guess")
        r["proof"] = seen[r["contract"]]
    Path(path).write_text(json.dumps(d, indent=1))
    return collections.Counter(seen.values())


def weights(profile):
    """(module, region) -> (largest share of one workload in %, that workload)"""
    out = {}
    for w, p in json.loads(Path(profile).read_text())["workloads"].items():
        total, mine = max(1, sum(c[-1] for c in p["cells"])), collections.Counter()
        for *_, keys, inside, _, n in p["cells"]:
            for k in {*keys, *inside}:
                mine[k] += n
        for k, n in mine.items():
            module, region = k.split("|", 1)
            out[module, region] = max(out.get((module, region), (0, "")), (100 * n / total, w))
    return out


def report(paths, profile=None):
    """All rows together. A loop that several crates or functions contain counts once per place, and `different` counts contracts."""
    rows, count, share = [], collections.Counter(), weights(profile) if profile else {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        count.update(d["count"])
        rows += [{**r, "crate": Path(p).stem} for r in d["rows"]]
    for r in rows:
        r["share"], r["workload"] = share.get((r["module"], r["region"]), (0, ""))
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    table = [{"group": g, "loops": len(x), "different": len({r["contract"] for r in x}), "functions f": len({(r["table"], r["legal"]) for r in x}) if g in ("map", "checked") else None,
              "scalar": len([r for r in x if r["vectorized"] is False]), "executed": len([r for r in x if r["share"] > 0]), "hot": len([r for r in x if r["share"] >= 1])} for g, x in groups.items()]
    return {"count": count, "groups": sorted(table, key=lambda t: (t["group"].startswith("other"), -t["loops"])), "rows": rows}


def bodies(rows):
    """The number that decides: how short is the body for every function f that the maps of Train compute?"""
    from pare_opt_synth import closed_form as C
    out = {}
    for r in rows:
        if r["group"] in ("map", "checked"):
            out.setdefault((r["table"], r["legal"]), []).append(r)
    for (table, legal), x in out.items():
        table, legal, legal_text = bytes.fromhex(table), int(legal, 16), legal
        b, a = C.best(table, legal), C.best(table, legal, {"avx2"})
        yield {"loops": len(x), "different": len({r["contract"] for r in x}), "crates": sorted({r["crate"] for r in x}), "legal": bin(legal).count("1"), "gfni": b.cost, "avx2": a.cost, "step": b.step, "verdict": b.verdict,
               "share": max(r["share"] for r in x), "example": min((r["function"] for r in x), key=len), "table": table.hex(), "mask": legal_text}


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("look", "prove", "report")), a.add_argument("paths", nargs="+")
    a.add_argument("--profile"), a.add_argument("--json")
    a = a.parse_args(argv)
    if a.what == "look":
        rows = look(*a.paths)
        print(a.paths[1], dict(collections.Counter(r["group"] for r in rows).most_common(6)))
    elif a.what == "prove":
        for p in a.paths:
            print(p, dict(prove(p)))
    else:
        r = report(a.paths, a.profile)
        print(dict(r["count"]))
        print(f"{'class':58}{'loops':>7}{'different':>10}{'f':>5}{'scalar':>8}{'executed':>9}{'hot >=1%':>9}")
        for t in r["groups"]:
            print(f"{t['group'][:57]:58}{t['loops']:7}{t['different']:10}{t['functions f'] or '':>5}{t['scalar']:8}{t['executed']:9}{t['hot']:9}")
        seen = set()
        for x in sorted(r["rows"], key=lambda x: -x["share"]):
            if x["group"].startswith("other") or (x["contract"], x["function"]) in seen:
                continue
            seen.add((x["contract"], x["function"]))
            bytes_ = bin(int(x["legal"], 16)).count("1")
            print(f"  {x['group']:26} {x['share']:5.1f}% {x['workload']:14} {bytes_:4} legal {'vector' if x['vectorized'] else 'scalar':7} {x.get('proof', ''):8} {x['crate']:14} {x['function'][:80]} {x['source'][-34:]}")
        r["bodies"] = sorted(bodies(r["rows"]), key=lambda b: b["gfni"])
        short = [b for b in r["bodies"] if b["verdict"] == "accept"]
        print(f"different functions f: {len(r['bodies'])}, with a body of at most 18 instructions: {len(short)} (without gfni: {len([b for b in r['bodies'] if b['avx2'] <= 18])})")
        for b in r["bodies"]:
            print(f"  {b['gfni']:3} / {b['avx2']:3} instructions  step {b['step']}  {b['legal']:3} legal  {b['loops']:3} loops {b['different']:3} different  {b['share']:5.1f}%  {' '.join(b['crates']):30} {b['example'][:70]}")
        if a.json:
            Path(a.json).write_text(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
