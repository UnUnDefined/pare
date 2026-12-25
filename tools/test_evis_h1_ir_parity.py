#!/usr/bin/env python3
"""Engine A does what it did before Wave H1 took the formulas of its files together in `evis_vec_ir.h`: the same surveys, turns, blocks and lowered functions, to the letter, but for DELTAS.

    /home/micah/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_h1_ir_parity.py [Class ...]

    Surveys   every file that the survey writes: loops, refusals, the text and hash of each turn, the IR of its blocks and conditions
    Lowered   whole modules right after `evis-lower`, for every loop that has a turn, in all four modes and with 0 (a copy), 4, 8, 16 and 32 lanes. What LLVM's own passes would make of
              them afterwards is not compared: one `freeze` more is enough for another order of instructions
    Refusals  every loop that a survey has looked at stands in its file, under "loops" or under "refused" (H1c)
    Hooks     the surveys of single functions, which only a link will use, say what the survey of the whole module says
    Entries   an entry for the walker of Wave H2 goes to it, and one for two files of Engine A is refused and changes nothing
    Fixture   the turns of tools/fixtures/walker_turns.json are what the loops beside them do

Compared with the library built from BEFORE, the commit that H1 started from, in target/wh-h1/base. Nothing is checked in as an expected result. The loops are those of the suites
of Engine A and the witnesses of `test_evis_h1_soundness.py`. DELTAS says what is meant to be different: the holes that H1b has closed. Whatever stands there has to happen at least once,
and nothing else may. Two of them, `freeze` and the assembly, are everywhere, so they are taken out of both sides before these are compared. The others are looked for in the turns, and only loops
that have one of them may come out differently.

Nothing here is proved: entries say "none, this is a test of the plugin".
"""
import collections
import concurrent.futures
import functools
import hashlib
import json
import os
import random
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
from pare_opt_x86_ext import coldexit_proofs, kernels, machine, turns as reader  # noqa: E402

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
    """{file: text} of a survey, without what the walker says: it has its own version of a turn, and test_evis_vec_walker.py reads that"""
    d, (source, passes, _, _) = folder("survey", which, name), module(name)
    T.llvm("opt", f"-load-pass-plugin={PLUGINS[which]()}", f"-passes={passes}", "-disable-output", source, env={"EVIS_SURVEY": d, "EVIS_SURVEY_ENGINES": "vec"})
    return {str(f.relative_to(d)): f.read_text() for f in sorted(d.rglob("*")) if f.is_file() and f.parent.name != "walker"}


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
        if name == "plugin.lto" and at not in was and at[0] != "lanes":
            continue  # Wave H2c wired single-function reduce/coldexit/dynout surveys under LTO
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
                self.assertEqual(list(was), [f for f in now if f in was])
                for f in set(now) - set(was):  # of a link: refused-only vec files or H2c-wired single-function hooks
                    kind = str(Path(f).parent)
                    if kind in ("reduce", "vec/coldexit", "vec/dynout"):
                        if f.endswith(".json"):
                            self.assertEqual(json.loads(now[f])["hook"], T.LATE)
                        continue
                    m = json.loads(now[f])
                    self.assertEqual((m["loops"], m["turns"], kind), ([], {}, "vec"))
                    self.assertTrue(m["refused"])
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


# -- what a survey leaves out -----------------------------------------------------------------------------------------------------

NOTHING = {"vec": {"writes nothing"}, "reduce": {"no reduction"}, "vec/coldexit": {"writes nothing", "no cold path"}}  # why a loop stands under "refused"


@once
def all_loops(name):
    """function -> [is it an innermost one?] for all loops of a module, from LLVM itself"""
    r = T.llvm("opt", "-passes=print<loops>", "-disable-output", module(name)[0])
    out = {}
    for part in r.stderr.split("Loop info for function '")[1:]:
        depth = [int(d) for d in re.findall(r"^ *Loop at depth (\d+) containing", part, re.M)]
        out[part.split("'")[0]] = [i + 1 == len(depth) or depth[i + 1] <= d for i, d in enumerate(depth)]
    return out


class Refusals(unittest.TestCase):
    def test_no_loop_is_left_out(self):
        rows = collections.Counter()
        for name, x in modules().items():
            if x[1] != "evis-survey":
                continue  # other passes have changed the loops by then
            loops_of = all_loops(name)
            for file, text in surveyed("now", name).items():
                if not file.endswith(".json"):
                    continue
                m, kind = json.loads(text), str(Path(file).parent)
                with self.subTest(name, kind=kind):
                    self.assertNotEqual(m.get("refused"), [])
                    self.assertLessEqual({y["why"] for y in m.get("refused", ())}, NOTHING.get(kind, set()))
                    self.assertFalse(any("turn" in y or "reductions" in y for y in m.get("refused", ())))
                    self.assertFalse({y.get("why") for y in m["loops"]} & NOTHING.get(kind, set()) and any("reductions" not in y for y in m["loops"] if y.get("why") in NOTHING[kind]))
                    at = [(y["function"], y["header"]) for y in (*m["loops"], *m.get("refused", ()))]
                    self.assertEqual(len(at), len(set(at)))
                    seen_ = collections.Counter(f for f, _ in at)
                    for f, inner in loops_of.items():
                        want = len(inner) if kind == "vec" else sum(inner)
                        if f in seen_:  # not a function that may not be touched, or for a processor without AVX2
                            self.assertEqual(seen_[f], want, f)
                        elif want:
                            rows["functions that are not looked at"] += 1
                    rows[kind, "loops"] += len(m["loops"])
                    rows[kind, "refused"] += len(m.get("refused", ()))
        print(f"\n  {dict(rows)}", file=sys.stderr)
        self.assertTrue(all(rows[kind, "refused"] > 3 for kind in NOTHING), rows)
        self.assertLess(rows["functions that are not looked at"], 20, rows)


# -- surveys of single functions --------------------------------------------------------------------------------------------------

# What `surveySymbolicFunction` in evis_vec.cpp gets once the planners know what to do with such files from a link: Wave H2c.
WIRED = """  if (const EvisConfig &C = EvisConfig::get(); !C.Survey.empty()) {
    detail::surveyReduceFunction(F, FAM, FP, Hook, C.Survey);
    detail::surveyColdExitFunction(F, FAM, FP, Hook, OutDir);
    detail::surveyDynOutFunction(F, FAM, FP, Hook, OutDir);
    detail::surveyWalkerFunction(F, FAM, FP, Hook, OutDir);
  }
"""
CALL = "  detail::surveyLanesFunction(F, FAM, FP, Hook, OutDir);\n"


@once
def wired():
    """This library with these lines in it"""
    source = BASE / "hooks-src"
    for f in (f for f in (ROOT / "llvm-plugin").rglob("*") if f.is_file()):
        text = f.read_bytes()
        if f.name == "evis_vec.cpp":
            assert text.count(CALL.encode()) == 1 and WIRED.encode() not in text
            text = text.replace(CALL.encode(), (CALL + WIRED).encode())
        to = source / f.relative_to(ROOT / "llvm-plugin")
        if not to.exists() or to.read_bytes() != text:
            to.parent.mkdir(parents=True, exist_ok=True)
            to.write_bytes(text)
        shutil.copymode(f, to)
    r = T.run(["bash", source / "build_evis.sh", BASE / "hooks"], {"EVIS_BUILD_JOBS": os.environ.get("EVIS_WORKERS", "1")}, ok=False)
    if r.returncode or "warning" in r.stderr:
        raise AssertionError(r.stderr[-4000:])
    return Path(r.stdout.split()[-1])


class Hooks(unittest.TestCase):
    def test_a_function_and_its_module(self):
        found = collections.Counter()
        for name in ("reduce", "coldexit", "dynout", "witnesses", "sums.early"):
            d, source = folder("hooks", name), module(name)[0]
            T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=function(evis-survey)", "-disable-output", source, env={"EVIS_SURVEY": d, "EVIS_SURVEY_ENGINES": "vec"})
            for kind in ("reduce", "vec/coldexit", "vec/dynout", "vec"):
                whole = {f: t for f, t in surveyed("now", name).items() if str(Path(f).parent) == kind}
                with self.subTest(name, kind=kind):
                    ms = [json.loads(t) for f, t in whole.items() if f.endswith(".json")]
                    got = {f: json.loads(f.read_text()) for f in sorted((d / kind).glob("*.json"))}
                    rows = lambda ms, key: sorted((json.dumps(x, sort_keys=True) for m in ms for x in m.get(key, ()) if key == "loops" or kind == "vec"))  # noqa: E731
                    self.assertEqual(rows(got.values(), "loops"), rows(ms, "loops"))
                    self.assertEqual(rows(got.values(), "refused"), rows(ms, "refused"))
                    turns_ = {k: v for m in got.values() for k, v in m["turns"].items()}
                    self.assertEqual(turns_, {k: v for m in ms for k, v in m["turns"].items()})
                    samples = {}
                    for f, m in got.items():
                        (function,), hook = m["functions"], m["hook"]
                        self.assertEqual((f.stem, hook), (hashlib.sha256(f"{hook}\n{m['module']}\n{function}".encode()).hexdigest()[:24], T.LATE))
                        self.assertTrue(m["loops"] or kind == "vec" and m["refused"], f"{function}: a file with nothing in it")
                        if f.with_suffix(".ll").exists():
                            samples.update(functions(groups(f.with_suffix(".ll").read_text())))
                    for f, t in whole.items():
                        if f.endswith(".ll"):
                            want = functions(groups(t))
                            self.assertEqual({k: plain(v) for k, v in samples.items() if k}, {k: plain(v) for k, v in want.items() if k})
                    found[kind] += len(got)
        print(f"\n  files of single functions: {dict(found)}", file=sys.stderr)
        self.assertEqual(sorted(k for k, n in found.items() if n > 5), ["reduce", "vec", "vec/coldexit", "vec/dynout"])

    def test_hooks_are_wired(self):
        """Wave H2c wired all single-function Engine A survey hooks into evis_vec.cpp"""
        d = folder("hooks", "now")
        T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=function(evis-survey)", "-disable-output", module("reduce")[0], env={"EVIS_SURVEY": d, "EVIS_SURVEY_ENGINES": "vec"})
        self.assertEqual({str(f.parent.relative_to(d)) for f in d.rglob("*.json")}, {"reduce", "vec", "vec/coldexit", "vec/dynout", "vec/walker"})


class Entries(unittest.TestCase):
    def test_the_walker_has_entries_of_its_own(self):
        """`{"walker": 2}` goes to the walker of Wave H2a and nowhere else, and nobody may ask for two files of Engine A at once"""
        source, passes, _, hook = module("reduce")
        d = folder("walker", "survey")
        T.llvm("opt", f"-load-pass-plugin={evis()}", f"-passes={passes}", "-disable-output", source, env={"EVIS_SURVEY": d, "EVIS_SURVEY_ENGINES": "vec"})
        (m,) = [json.loads(f.read_text()) for f in (d / "vec/walker").glob("*.json")]
        mine = next(x for x in m["loops"] if "turn" in x and "reductions" not in x)
        _, theirs, ir, key = next(x for x in turns("now", "reduce") if x[1]["function"] == mine["function"] and x[0] == "reduce")
        twice = "an entry for more than one file of Engine A"
        T.llvm("opt", "-passes=verify", "-S", source, "-o", d / "plain.ll")
        plain = module_text((d / "plain.ll").read_text())
        for i, (turn, more, said) in enumerate(((mine["turn"], {"walker": 2}, ("lowered", "")), (theirs["turn"], {"walker": 2}, None), (mine["turn"], {"walker": 2, "cold": 1}, ("skipped", twice)),
                                                (theirs["turn"], {"walker": 2, "reductions": [{"op": r["op"], "width": r["width"]} for r in theirs["reductions"]]}, ("skipped", twice)))):
            with self.subTest(more, turn=turn):
                e = T.entry(mine["function"], ir, mine["header"], "vec_lanes", hook, lanes=16, turn_sha256=turn, min=16, **more)
                plan_schema.write_plan(d / f"plan{i}.json", plan_schema.build_plan({"stage2_lowering": [e]}, key, "0" * 64))
                T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-lower,verify", "-S", source, "-o", d / f"out{i}.ll", env={"EVIS_PLAN": d / f"plan{i}.json", "EVIS_LOG": d / f"log{i}"})
                ((kind, did, why),) = T.log(d / f"log{i}")[mine["function"]]
                if said:
                    self.assertEqual((kind, did, why), ("vec_lanes", *said))
                else:  # the walker has looked at the loop, and it is not the turn that somebody has proved
                    self.assertEqual((kind, did), ("vec_lanes", "skipped"))
                    self.assertNotIn(why, ("", "no walker yet", twice))
                self.assertEqual(module_text((d / f"out{i}.ll").read_text()) == plain, did == "skipped")


# -- turns for Wave H2 --------------------------------------------------------------------------------------------------------------

M64, M32 = (1 << 64) - 1, (1 << 32) - 1


class Gone(Exception):
    """The turn leaves on a cold or an ordinary way out"""


def stop(when):
    if when:
        raise Gone


# name -> (out, what is kept between two turns, x, i, the values from outside) -> what is kept afterwards. The loops of "source", by hand
def _push(o, s, x, i, v):
    stop(x == 255)
    if x < v["k"]:
        stop(v["len"] + s[0] == v["cap"])
        o["out"][v["len"] + s[0]] = x
        s[0] += 1


def _checked_sum(o, s, x, i, v):
    stop(x > v["most"])
    s[0] = s[0] + x & M32


def _kept_sum(o, s, x, i, v):
    if x < v["k"]:
        o["out"][v["len"] + s[0]] = x
        s[0], s[1] = s[0] + 1, s[1] + x & M32


def _zeros(o, s, x, i, v):
    s[0] = s[0] + 8 - x.bit_length() & M32


def _one_of_two(o, s, x, i, v):
    stop(x == 255)
    o["out"][i] = x + 1 if x < v["k"] else v["other"]


def _called(o, s, x, i, v):
    if (x ^ v["k"]) < 100:
        o["out"][v["len"] + s[0]] = x
        s[0] += 1


def _asked_first(o, s, x, i, v):
    stop(min(x + v["k"], 255) == 255)
    o["out"][i] = min(x + v["k"], 255)


def _until_zero(o, s, x, i, v):
    stop(x == 0)
    o["out"][i] = x ^ v["k"]


def _looks_ahead(o, s, x, i, v):
    o["out"][i] = v["a"][i + 1] if x < v["k"] else x


LOOPS = {"push": _push, "checked_sum": _checked_sum, "kept_sum": _kept_sum, "zeros": _zeros, "one_of_two": _one_of_two, "called": _called, "asked_first": _asked_first, "until_zero": _until_zero, "looks_ahead": _looks_ahead}
KEYS = {"v", "nodes", "streams", "count", "stop", "once", "apart", "beside", "asks", "folds", "cursors", "callees", "lookahead", "rewind", "freeze", "slots", "outs", "looks", "first",
        "blocks", "kept", "late", "tables", "scratch", "paged", "copy"}
RULES = {  # what a turn has in it -> which of the rules of the composition matrix it is there for
    "push": {"stop", "cursors"}, "checked_sum": {"stop", "folds"}, "kept_sum": {"cursors", "folds"}, "zeros": {"folds", "bitops"}, "one_of_two": {"stop", "select"}, "called": {"callees", "cursors"},
    "asked_first": {"stop", "bitops"}, "until_zero": {"stop", "rewind"}, "looks_ahead": {"lookahead", "select"},
    "gaps": {"stop", "folds"}, "two_each": {"stop", "cursors"}, "in_place": {"stop", "cursors", "rewind"}, "in_order": {"folds"}, "asked_table": {"stop", "folds", "looks"}, "two_cursors": {"cursors", "folds"},
}


class Fixture(unittest.TestCase):
    def setUp(self):
        self.all = json.loads((TOOLS / "fixtures/walker_turns.json").read_text())["turns"]

    def test_shape(self):
        """Both readers of today take every turn, so a prover may build on them. All numbers in it mean something"""
        self.assertEqual([x["name"] for x in self.all], list(RULES))
        self.assertEqual({x["name"] for x in self.all if x["refused"] is None}, set(LOOPS))
        self.assertEqual(len({x["rule"] for x in self.all}), len(self.all))
        for x in self.all:
            with self.subTest(x["name"]):
                d = x["turn"]
                nodes, streams = d["nodes"], d["streams"]
                self.assertEqual((set(x), set(d), d["v"]), ({"name", "rule", "source", "symbols", "turn", "refused"}, KEYS, 2))
                self.assertEqual(json.loads(json.dumps(d, sort_keys=True)), d)
                for i, n in enumerate(nodes):
                    self.assertTrue(all(a < i for a in n["a"]), n)
                    self.assertEqual(len(n["c"]), {"sum": len(n["a"]) + 1, "const": 1}.get(n["op"], 0), n)
                self.assertEqual(sorted({n["of"] for n in nodes if n["op"] == "sym"}), list(range(len(x["symbols"]))))
                used = [g["node"] for k in ("count", "stop") for g in d[k]] + [s["root"] for s in streams] + [n for o in d["outs"] for _, n in o["elements"]] + [n for s in d["slots"] for n in (s["first"], s["form"], s["now"])]
                used += [f[k] for f in d["folds"] for k in ("node", "mask") if f[k] is not None] + [c["mask"] for c in d["cursors"]] + d["first"]
                t = coldexit_proofs.Turn(json.dumps(d))
                self.assertEqual(t.below(used), set(range(len(nodes))), "a formula that nobody needs")
                loads = {i: t.place(i) for i, n in enumerate(nodes) if n["op"] == "load"}
                looked_at = [(a["stream"], b) for a in d["asks"] for b in range(a["low"], a["high"])]
                self.assertEqual(sorted(looked_at), sorted((k, off) for i, (kind, k, off) in loads.items() if kind == "stream" and i in d["first"]))  # all of them have one byte
                self.assertEqual(bool(d["asks"]), bool(d["stop"]))
                for a in d["asks"]:
                    self.assertTrue(a["first_min"] <= a["low"] <= a["sure"] < a["high"] and streams[a["stream"]]["reads"])
                for guards in ("count", "stop"):
                    for g in d[guards]:
                        self.assertEqual(any(nodes[i]["op"] == "load" for i in t.below([g["node"]])), guards == "stop")
                for c in d["cursors"]:
                    self.assertEqual((nodes[c["mask"]]["w"], set(c)), (1, {"phi", "unit", "mask", "fresh", "in_place"}))
                for f in d["folds"]:
                    self.assertEqual((nodes[f["node"]]["w"], set(f)), (f["width"], {"phi", "op", "width", "node", "mask"}))
                self.assertEqual({o["cursor"] for o in d["outs"] if "cursor" in o}, set(range(len(d["cursors"]))))
                phis = [y["phi"] for k in ("slots", "folds", "cursors") for y in d[k]]
                self.assertEqual(sorted(phis), list(range(len(phis))))
                has = {k for k in ("stop", "folds", "cursors", "callees", "lookahead", "looks") if d[k]}
                has |= {"rewind"} if d["rewind"] != "none" else set()
                has |= {"bitops"} if any(n["op"] in reader.OPS for n in nodes) else set()
                has |= {"select"} if any(n["op"] == "select" for n in nodes) else set()
                self.assertEqual(has, RULES[x["name"]])
                if x["refused"] is None:
                    self.assertEqual(d["rewind"] == "idempotent", bool(d["stop"]) and not d["folds"] and not d["cursors"] and x["name"] == "until_zero")

    def one(self, x, values, areas, turn, kept):
        """Turn number `turn`: (does it leave?, {area: {offset: byte}} that it writes, its folds and cursors afterwards, does the loop go on?)"""
        d, on = x["turn"], reader.OnNumbers()
        t, symbols = coldexit_proofs.Turn(json.dumps(d)), x["symbols"]
        base = {s: i + 1 << 32 for i, s in enumerate(symbols) if s in areas}

        def leaf(j, n):
            if n["op"] == "turn":
                return turn, 64
            if n["op"] == "sym":
                s = symbols[n["of"]]
                return base.get(s, values.get(s, 0)), n["w"]
            if n["op"] == "load":
                kind, k, off = t.place(j)
                self.assertEqual(kind, "stream")
                at = value(d["streams"][k]["root"]) + turn * d["streams"][k]["stride"] + off
                name = next(s for s, b in base.items() if b <= at < b + (1 << 31))
                return int.from_bytes(bytes(areas[name][at - base[name] + i] for i in range(n["w"] // 8)), "little"), n["w"]
        memo = {}
        value = lambda n: t.value(on, n, leaf, memo)[0]  # noqa: E731
        holds = lambda g: value(g["node"]) == int(g["is"]) if g["kind"] == "fact" else value(g["node"]) < 1 << 63  # noqa: E731
        if not all(map(holds, d["stop"])):
            return True, {}, kept, False
        # A turn that a count ends is the last one: what it still does is the business of the loop itself. Only for the room of a cursor nothing more is done.
        folds, cursors = [f["phi"] for f in d["folds"]], [c["phi"] for c in d["cursors"]]
        now, written = dict(kept), {}
        for o in d["outs"]:
            s, c = d["streams"][o["stream"]], d["cursors"][o["cursor"]] if "cursor" in o else None
            if c and not value(c["mask"]):
                continue
            to = value(s["root"]) + (kept[c["phi"]] if c else turn * s["stride"])
            for off, n in o["elements"]:
                name = next(q for q, b in base.items() if b <= to + off < b + (1 << 31))
                written.setdefault(name, {})[to + off - base[name]] = value(n)
        for f in d["folds"]:
            if f["mask"] is None or value(f["mask"]):
                self.assertEqual(f["op"], "add")
                now[f["phi"]] = now[f["phi"]] + value(f["node"]) & (1 << f["width"]) - 1
        for c in d["cursors"]:
            now[c["phi"]] += c["unit"] * value(c["mask"])
        self.assertEqual(set(now), {*folds, *cursors})
        return False, written, now, all(map(holds, d["count"]))

    def test_each_turn_is_its_loop(self):
        rng, ways = random.Random("walker"), collections.Counter()
        for x in self.all:
            if x["refused"] is not None:
                continue
            loop, name = LOOPS[x["name"]], x["name"]
            phis = sorted([y["phi"] for k in ("folds", "cursors") for y in x["turn"][k]])
            for _ in range(60):
                n = rng.randrange(1, 40)
                a = [rng.choice((0, 255, *range(200, 256))) if rng.random() < 0.05 else rng.randrange(1, 200) for _ in range(n + 4)]
                a[rng.randrange(n)] = rng.choice((0, 255, 1, 1))
                values = {"n": n, "k": rng.randrange(256) if name != "asked_first" else rng.randrange(60), "most": rng.randrange(150, 256), "other": rng.randrange(256), "len": 3, "cap": 3 + rng.randrange(n, n + 9) if rng.random() < 0.8 else 3 + rng.randrange(1, n + 1), "a": a}
                areas = {"a": a, "out": [0] * 80}
                mine, theirs, state, s = [0] * 80, [0] * 80, dict.fromkeys(phis, 0), [0] * len(phis)
                for i in range(n):
                    left, written, state_, more = self.one(x, values, areas, i, state)
                    if not left and not more and i + 1 < n:  # a count says stop: there may be no room any more. It asks as if every turn had kept something
                        self.assertEqual((name, i), ("push", values["cap"] - values["len"]))
                        ways[name, "no room"] += 1
                        break
                    try:
                        loop({"out": theirs}, s, a[i], i, values)
                        gone = False
                    except Gone:
                        gone = True
                    self.assertEqual(left, gone, (name, i))
                    if left:
                        ways[name, "left"] += 1
                        break
                    state = state_
                    for area, bytes_ in written.items():
                        self.assertEqual(area, "out")
                        for at, v in bytes_.items():
                            mine[at] = v
                    self.assertEqual((mine, [state[p] for p in phis]), (theirs, s), (name, i))
                    self.assertEqual(more or i + 1 == n, True)
                    ways[name, "turns"] += 1
        for x in self.all:
            if x["refused"] is None:
                self.assertGreater(ways[x["name"], "turns"], 300, ways)
                self.assertEqual(ways[x["name"], "left"] > 5, bool(x["turn"]["stop"]), (x["name"], ways))
        self.assertGreater(ways["push", "no room"], 5)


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
