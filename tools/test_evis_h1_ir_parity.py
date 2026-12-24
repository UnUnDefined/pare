#!/usr/bin/env python3
"""Engine A does what it did before Wave H1 took the formulas of its files together in `evis_vec_ir.h`: the same surveys, turns, blocks and lowered functions, to the letter, but for DELTAS.

    /home/micah/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_h1_ir_parity.py [Class ...]

    Surveys   every file that the survey writes: loops, refusals, the text and hash of each turn, the IR of its blocks and conditions
    Lowered   whole modules right after `evis-lower`, for every loop that has a turn, in all four modes and with 0 (a copy), 4, 8, 16 and 32 lanes. What LLVM's own passes would make of
              them afterwards is not compared: one `freeze` more is enough for another order of instructions

Compared with the library built from BEFORE, the commit that H1 started from, in target/wh-h1/base. Nothing is checked in as an expected result. The loops are those of the suites
of Engine A and the witnesses of `test_evis_h1_soundness.py`. DELTAS says what is meant to be different: the holes that H1b has closed. Whatever stands there has to happen at least once,
and nothing else may. Two of them, `freeze` and the assembly, are everywhere, so they are taken out of both sides before these are compared. The others are looked for in the turns, and only loops
that have one of them may come out differently.

Nothing here is proved: entries say "none, this is a test of the plugin".
"""
import collections
import concurrent.futures
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_summary_engine_wiring as calls  # noqa: E402
import test_evis_vec_bitops as bitops  # noqa: E402
import test_evis_vec_coldexit as coldexit  # noqa: E402
import test_evis_vec_dynout as dynout  # noqa: E402
import test_evis_vec_plugin as T  # noqa: E402  how `opt` runs, and the loops of vec_lanes and vec_copy
import test_evis_vec_reduce as reduce  # noqa: E402
import test_evis_vec_strided as strided  # noqa: E402
from evis_opt import plan_schema  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_opt_x86_ext import kernels, machine  # noqa: E402

BEFORE = "8961251"  # wave-g-complete
BASE = ROOT / "target/wh-h1"
once = functools.lru_cache(None)
MODES = {"vec": "lanes", "reduce": "reduce", "vec/coldexit": "coldexit", "vec/dynout": "dynout"}  # folder of the survey -> mode
WIDTHS = (0, 4, 8, 16, 32)
LOW, NO_VALUE = "data can end the loop before it reads the lowest byte of a block", "a freeze of a shift that may have no value"
DELTAS = {  # what is different, and with which words a loop may be refused that was lowered before
    "P0-1": ("the assembly touches memory and has an effect", ()),
    "P0-2": ("a turn that looks ahead says so, and the last turns stay with the loop", ("data can end the loop before the turn that reads what this one looks at",)),
    "P0-3": ("a read in front of the loop asks for everything that has to hold for any of its bytes", ()),
    "P0-4": ("a block that begins in front of what is read for certain is refused", (LOW,)),
    "P0-9": ("every load is frozen", ()),
    "P0-9 shifts": ("a freeze of a shift by too much is refused", (NO_VALUE,)),
    "P0-10b": ("the copy kernels are only for ELF and the System V convention", ("not an ELF target of the System V convention", "not an ELF target")),
    "P0-11": ("what data decides stays a choice", ()),
    "P1-4": ("a sum of many parts has no small upper bound", ("a table that may be smaller than what is read of it",)),
    "P1-5": ("a fused product anywhere in the loop asks for a processor that has one", ("the processor lacks AVX2 or FMA",)),
}
seen = collections.Counter()  # how often each of them happened


# -- the two libraries ----------------------------------------------------------------------------------------------------------

@once
def before():
    """libevis.so as it was. The sources come out of git, so that nobody has to keep them."""
    source = BASE / f"base-src-{BEFORE}"
    if not source.exists():
        some = BASE / f"base-src.{os.getpid()}"
        some.mkdir(parents=True)
        tar = subprocess.run(["git", "archive", BEFORE, "llvm-plugin"], cwd=ROOT, capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", some], input=tar, check=True)
        some.rename(source)
    r = T.run(["bash", source / "llvm-plugin/build_evis.sh", BASE / "base"], {"EVIS_BUILD_JOBS": os.environ.get("EVIS_WORKERS", "1")}, ok=False)
    if r.returncode:
        raise AssertionError(r.stderr[-4000:])
    return Path(r.stdout.split()[-1])


PLUGINS = {"before": before, "now": evis}


# -- the loops --------------------------------------------------------------------------------------------------------------------

@once
def witnesses():
    """The loops of `test_evis_h1_soundness.py`, as `modules` has them"""
    import test_evis_h1_soundness  # it uses this file
    out = {}
    for name, text in test_evis_h1_soundness.witnesses().items():
        path = T.WORK / f"{name}.in.ll"
        path.write_text(text)
        out[name] = (path, "evis-survey", "evis-lower,verify", T.EARLY)
    return out


def module(name):
    return witnesses().get(name) or modules()[name]


@once
def modules():
    """name -> (module, its passes with a survey, its passes with a plan, the hook)"""
    out = dict(witnesses())
    texts = {
        "reduce": reduce.module(*[f(op, w) for f in (reduce.plain, reduce.chosen, reduce.mixed) for op in reduce.OPS for w in reduce.WIDTHS], *reduce.shapes().values(), *[x for x, _ in reduce.refused().values()]),
        "coldexit": coldexit.module(*coldexit.ALL.values(), coldexit.SEVERAL),
        "dynout": dynout.module(*{**dynout.every_cursor(), **dynout.copies()}.values()),
        "witnesses": dynout.module(*map(dynout.begun_twice, dynout.witnesses().values()), dynout.ALLOC, dynout.MEMCPY),
    }
    for name, text in texts.items():
        path = T.WORK / f"{name}.in.ll"
        path.write_text(text)
        out[name] = (path, "evis-survey", "evis-lower,verify", T.EARLY)
    sources = {"plugin": T.loops().read_text(), "sums": T.SUMS, **{f"strided_{k}": v for k, v in strided.SOURCES.items()}, "bitops": bitops.source(), "calls": calls.RUST, "calls_refused": calls.REFUSED}
    for name, text in sources.items():
        path = T.WORK / f"parity_{name}.rs"
        path.write_text(text)
        for how, source in T.pipelines(path).items():
            if name == "plugin" or how == "default":
                out[f"{name}.{how}"] = (source, T.PASSES[how], None, T.HOOK[how])  # the survey in its place among the other passes
            if how == "lto":
                out[f"{name}.early"] = (source, "evis-survey", "evis-lower,verify", T.EARLY)  # that is what the passes in front of the hook have left
    return out


def folder(*names):
    d = T.WORK / "-".join(x.replace("/", "_") for x in names)
    d.mkdir(parents=True)
    return d


@once
def surveyed(which, name):
    """{file: text} of a survey"""
    d, (source, passes, _, _) = folder("survey", which, name), module(name)
    T.llvm("opt", f"-load-pass-plugin={PLUGINS[which]()}", f"-passes={passes}", "-disable-output", source, env={"EVIS_SURVEY": d, "EVIS_SURVEY_ENGINES": "vec"})
    return {str(f.relative_to(d)): f.read_text() for f in sorted(d.rglob("*")) if f.is_file()}


def turns(which, name):
    """[(mode, loop, hash of its function, key of the sources)] of all loops that have a turn"""
    out = []
    for file, text in surveyed(which, name).items():
        if file.endswith(".json"):
            m = json.loads(text)
            out += [(MODES[str(Path(file).parent)], x, m["functions"][x["function"]], m["kernels"]) for x in m["loops"] if "turn" in x]
    return out


def params(mode, lanes, x):
    """What the planner of this mode would write into the entry of the loop x"""
    if mode == "reduce":
        return {"width": lanes, "reductions": [{"op": r["op"], "width": r["width"]} for r in x["reductions"]]}
    if mode == "dynout":
        return {"width": lanes, "dynout": {"mode": x["mode"], **({"slack": True} if x["fresh"] else {}), **({"longest": 64} if x["mode"] == "blocks" else {})}}
    return {"cold": 1, "again": int(lanes == 16)} if mode == "coldexit" else {}


def planned(which, name, mode, lanes):
    """The entries for all these loops, or None if there are none"""
    found, hook = [x for x in turns(which, name) if x[0] == mode], module(name)[3]
    if not found or lanes == 0 and mode not in ("lanes", "dynout"):
        return None
    lines = [T.entry(x["function"], ir, x["header"], "vec_lanes" if lanes or mode != "lanes" else "vec_copy", hook, lanes=lanes, turn_sha256=x["turn"], min=lanes or 16, **params(mode, lanes, x)) for _, x, ir, _ in found]
    return plan_schema.build_plan({"stage2_lowering": lines}, found[0][-1], "0" * 64)


@once
def lowered(which, name, mode, lanes):
    """(the module after `opt` with this plan, what the library says about each entry)"""
    plan = planned(which, name, mode, lanes)
    if not plan:
        return None
    d, (source, _, passes, _) = folder("lower", which, name, mode, str(lanes)), module(name)
    plan_schema.write_plan(d / "plan.json", plan)
    T.llvm("opt", f"-load-pass-plugin={PLUGINS[which]()}", f"-passes={passes}", "-S", source, "-o", d / "out.ll", env={"EVIS_PLAN": d / "plan.json", "EVIS_LOG": d / "log"})
    return (d / "out.ll").read_text(), T.log(d / "log")


def cases():
    return [(name, mode, lanes) for name, x in modules().items() if x[2] for mode in MODES.values() for lanes in WIDTHS]


# -- what must be the same --------------------------------------------------------------------------------------------------------

def module_text(ir):
    """Without the name of the file that it came from. Everything else is compared, also every number in it."""
    return re.sub(r"^; ModuleID = .*$|^source_filename = .*$", "", ir, flags=re.M)


_ASM = re.compile(r"asm (?:sideeffect )?inteldialect \"vmovdqu \$0, ([xy]mmword) ptr (?:\[\$1\]|\$1)\", \"=x,(?:r|\*m,~\{memory\}),~\{dirflag\},~\{fpsr\},~\{flags\}\"\(ptr (?:elementtype\(<\d+ x i8>\) )?(%[\w.]+)\) #\d+")


def plain(function):
    """(a function without any `freeze`, with the assembly in one form, its unnamed values numbered again, how many it had of each)"""
    names, lines, freezes, asm = {}, [], 0, 0
    # `freezeLanes`: one freeze with a fence and a shuffle in front of it that keep LLVM from moving it, on a vector of floats
    function = re.sub(r"  (%[\w.]+) = bitcast (<\d+ x i\d+>) (%[\w.]+) to (<\d+ x float>)\n  (%[\w.]+) = (?:tail )?call \4 @llvm\.arithmetic\.fence\.\w+\(\4 \1\)(?: #\d+)?\n"
                      r"  (%[\w.]+) = shufflevector \4 \5, \4 poison, [^\n]*\n  (%[\w.]+) = freeze (<\d+ x float>) \6\n  (%[\w.]+) = shufflevector \8 \7, \8 poison, [^\n]*\n  (%[\w.]+) = bitcast \4 \9 to \2\n",
                      r"  \g<10> = freeze \2 \3\n", function)
    for line in function.splitlines():
        if m := re.match(r"  (%[\w.]+) = freeze .* (%[\w.]+|poison|undef|true|false|-?\d+)(?:, ![^\n]*)?$", line):
            names[m[1]] = names.get(m[2], m[2])
            freezes += 1
        else:
            lines.append(line)
    text, asm = _ASM.subn(r"asm vmovdqu \1 \2", re.sub(r"%[\w.]+", lambda m: names.get(m[0], m[0]), "\n".join(lines)))
    numbers = {}
    text = re.sub(r"%\d+\b", lambda m: numbers.setdefault(m[0], f"%{len(numbers)}"), re.sub(r"^(\d+):", r"%\1:", text, flags=re.M))
    text = re.sub(r"\s*; preds = [^\n]*", "", text)
    return text, freezes, asm


def functions(ir):
    """name -> its text, and "" -> all the rest of the module without the attributes of the assembly"""
    out, rest = {}, []
    for x in re.split(r"^(?=define )|(?<=^}\n)", module_text(ir), flags=re.M):
        if m := re.match(r'define [^\n]*?@("[^"]+"|[\w.$]+)\(', x):
            out[m[1]] = x
        else:
            rest.append(x)
    others = re.sub(r"^(?:; Function Attrs: [^\n]*\n)?declare [^\n]*@llvm\.arithmetic\.fence\.[^\n]*\n", "", "".join(rest), flags=re.M)
    out[""] = "\n".join(sorted(x for x in others.splitlines() if x.strip() and not x.startswith("attributes #")))
    return out


def groups(ir):
    """The same module with the attributes themselves where it has the number of a group: another group changes the numbers"""
    sets = dict(re.findall(r"^attributes (#\d+) = (\{.*\})$", ir, re.M))
    head, _, _ = ir.partition("\nattributes #")
    return re.sub(r"(?<=[ )])#\d+\b(?!\.)", lambda m: m[0] if _ASM.search(m.string[max(0, m.start() - 200):m.end()]) and m.string[:m.end()].rsplit("\n", 1)[-1].count("asm ") else sets.get(m[0], m[0]), head)


def named(ir):
    """The same module with what a node of metadata says where it has the number of the node: a loop that is lowered no more changes the numbers"""
    nodes = dict(re.findall(r"^(!\d+) = (.*)$", ir, re.M))

    def say(m, inside=()):
        return "!self" if m[0] in inside else re.sub(r"!\d+\b", lambda x: say(x, (*inside, m[0])), nodes[m[0]])
    return re.sub(r"^!\d+ = .*$", "", re.sub(r"^(?!!)[^\n]*!\d+\b[^\n]*$", lambda line: re.sub(r"!\d+\b", say, line[0]), ir, flags=re.M), flags=re.M)


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a.splitlines(), b.splitlines())):
        if x != y:
            return f"line {i + 1}:\n  before: {x[:600]}\n  now:    {y[:600]}"
    return f"{len(a.splitlines())} lines before, {len(b.splitlines())} now"


def loops(which, name):
    """{(mode, function, header): the loop} and {(mode, turn): its text} of a survey"""
    found, texts = {}, {}
    for file, text in surveyed(which, name).items():
        if file.endswith(".json"):
            m, mode = json.loads(text), MODES[str(Path(file).parent)]
            found.update({(mode, x["function"], x["header"]): x for x in m["loops"]})
            texts.update({(mode, k): v for k, v in m["turns"].items()})
    return found, texts


def ops(x):
    return collections.Counter(n["op"] for n in x["about"]["nodes"])


def pieces(x):
    """Does this loop read a part of what a turn reads in front of it in one piece, or several such pieces together?"""
    nodes = x["about"].get("nodes", ())
    cells = {(s["at"], s["bytes"]) for s in x["about"].get("slots", ()) if "at" in s}
    return any(n["op"] == "init" and (n["a"][0], n["w"] // 8) not in cells for n in nodes)


@once
def changed(name):
    """{(mode, function, header): which delta} for the loops that the new library sees in another way. Anything else that is different is a mistake"""
    (was, old), (now, new), out = loops("before", name), loops("now", name), {}
    for at in {**was, **now}:
        x, y = was.get(at, {}), now.get(at, {})  # a survey leaves out loops that no other engine asks about, and why depends on the reason
        if "turn" not in x and "turn" not in y:
            if x.get("why") != y.get("why") and not (y and any(z.get("why") in why for _, why in DELTAS.values() for z in (x, y))):
                raise AssertionError(f"{name}: {at}: {x.get('why')} before, {y.get('why')} now")
            continue
        if x == y:
            if "turn" in x and pieces(x) and at[0] == "lanes":
                out[at] = "P0-3"
            continue
        if "turn" not in y:
            what = [d for d, (_, why) in DELTAS.items() if y.get("why") in why]
            if len(what) != 1 or "turn" not in x:
                raise AssertionError(f"{name}: {at}: {x.get('why', 'a turn')} before, {y.get('why')} now")
            out[at] = what[0]
            continue
        less = {k: v for k, v in y["about"].items() if k != "lookahead"}
        if "lookahead" in y["about"] and x["about"] == less:
            out[at] = "P0-2"
        elif ops(y)["select"] > ops(x)["select"] and at[0] == "lanes" and {**x, "about": 0, "turn": 0} == {**y, "about": 0, "turn": 0}:
            out[at] = "P0-11"
        else:
            raise AssertionError(f"{name}: {at}: another turn\n  before: {json.dumps(x)[:1500]}\n  now:    {json.dumps(y)[:1500]}")
    return out


class Parity(unittest.TestCase):
    def same(self, before, now, what, skipped=()):
        """Two modules, function by function. Those in `skipped`, and what their blocks became, may be different"""
        was, new = (functions(groups(named(x) if skipped else x)) for x in (before, now))
        mine = lambda f: any(f == x or f.startswith((f"{x}.", f'"{x}.')) for x in skipped)  # noqa: E731
        idle = {f for f in was if skipped and f not in new and f.startswith("evis_vec_") and f not in now}  # a kernel that only they have called
        self.assertEqual([f for f in was if not mine(f) and f not in idle], [f for f in new if not mine(f)], what)
        for f in was:
            if mine(f) or f in idle or not f and skipped:
                continue
            (a, frozen, asm), (b, more, touching) = plain(was[f]), plain(new[f])
            if a != b:
                self.fail(f"{what}: {f}: {first_difference(a, b)}")
            self.assertEqual(asm, touching)
            if was[f] != new[f]:
                self.assertTrue(asm or more != frozen, f"{what}: {f}: {first_difference(was[f], new[f])}")
                seen.update({"P0-1": asm, "P0-9": more != frozen})


def fill(f, jobs):
    """Call the cached f for each of the jobs, several at a time. No job may stand there twice, and what f calls has to be in its cache already"""
    with concurrent.futures.ThreadPoolExecutor(T.JOBS) as pool:
        list(pool.map(lambda x: f(*x), jobs))


class Surveys(Parity):
    def test_every_file(self):
        found = {}
        for name in modules():
            with self.subTest(name):
                was, now = surveyed("before", name), surveyed("now", name)
                self.assertEqual(list(was), list(now))
                other = changed(name)
                (old, texts), (_, others) = loops("before", name), loops("now", name)
                gone = {x["turn"] for at, x in old.items() if other.get(at, "P0-3") != "P0-3"}
                self.assertEqual({k: v for k, v in texts.items() if k[1] not in gone and k in others}, {k: v for k, v in others.items() if k in texts})
                self.assertLessEqual({k[1] for k in texts} - {k[1] for k in others}, gone)
                for file in was:
                    if file.endswith(".ll"):
                        a, b = functions(groups(was[file])), functions(groups(now[file]))
                        both = {f for f in a if f in b} - {""}
                        self.assertTrue(all(any(t[:24] in f for t in gone) for f in set(a) - both - {""}), name)
                        self.same("\n".join(a[f] for f in a if f in both), "\n".join(b[f] for f in b if f in both), f"{name}: {file}")
            for mode, x, *_ in turns("now", name):
                found.setdefault(mode, set()).add(x["turn"])
        counts = {mode: len(x) for mode, x in found.items()}
        print(f"\n  turns: {counts}", file=sys.stderr)
        self.assertEqual(set(counts), set(MODES.values()))
        self.assertGreater(min(counts.values()), 15, counts)


class Lowered(Parity):
    def test_every_loop(self):
        fill(lowered, [(which, *case) for case in cases() for which in PLUGINS])
        done, refused = {}, collections.Counter()
        words = {w: d for d, (_, why) in DELTAS.items() for w in why}
        for case in cases():
            was, now = lowered("before", *case), lowered("now", *case)
            with self.subTest(case):
                other = {f: d for (mode, f, _), d in changed(case[0]).items() if mode == case[1]}
                self.assertTrue(was and now or was is now or all(d in ("P0-9 shifts", "P1-4", "P0-2") for d in other.values()) and other)
                if not was or not now:
                    continue
                skipped = set(other)
                for f, rows in was[1].items():
                    new = now[1].get(f)
                    if new == rows:
                        continue
                    if new is None:
                        self.assertIn(other.get(f), ("P0-9 shifts", "P1-4"), f)
                        continue
                    self.assertEqual(len(new), len(rows))
                    for (kind, action, why), (_, action2, why2) in zip(rows, new):
                        if (action, why) != (action2, why2):
                            self.assertEqual((kind in ("vec_lanes", "vec_copy"), action2), (True, "skipped"), f"{f}: {why2}")
                            self.assertIn(why2, words, f)
                            seen[words[why2]] += action == "lowered"
                            skipped.add(f)
                self.same(was[0], now[0], str(case), skipped)
                seen.update({d: 1 for f, d in other.items() if f in was[1]})
                refused.update((case[1], x[2]) for rows in now[1].values() for x in rows if x[1] != "lowered")
                done[case[1]] = done.get(case[1], 0) + sum(x[1] == "lowered" for rows in now[1].values() for x in rows)
        print(f"\n  loops that are lowered: {done}, and refused: {dict(refused)}\n  what is different: {dict(seen)}", file=sys.stderr)
        self.assertEqual(set(done), set(MODES.values()))
        self.assertGreater(min(done.values()), 30, done)
        self.assertEqual({d for d, n in seen.items() if n}, set(DELTAS))  # each of them, and no other


def begin(what):
    machine.quiet()
    T.WORK = BASE / f"{what}-{os.getpid()}"
    T.WORK.mkdir(parents=True)
    T.ext.WORK = T.WORK / "ext"
    T.ext.WORK.mkdir()
    assert kernels.LLVM.exists()
    for plugin in PLUGINS.values():
        plugin()


def end():
    if not os.environ.get("KEEP"):
        shutil.rmtree(T.WORK, ignore_errors=True)


def setUpModule():
    begin("parity")
    fill(surveyed, [(which, name) for name in modules() for which in PLUGINS])


tearDownModule = end


if __name__ == "__main__":
    unittest.main(verbosity=2)
