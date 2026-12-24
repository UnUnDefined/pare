#!/usr/bin/env python3
"""Tests of Engine A of libevis.so: `evis_vec.cpp`, `evis_vec_symbolic.cpp`, `evis_vec_pixel.cpp`. And of what E1-T05 changed in Python.

    /home/micah/work/pare-ood/pare_slot.py --slots 1 -- python3 -B tools/test_evis_vec_plugin.py [Class ...]

    Sources    the three files compile alone, with -Wall -Wextra -Werror. The copy kernel is the one that was proved
    Survey     the same turns, blocks and formulas as the two older plugins, to the letter
    Symbolic   vec_lanes and vec_copy by `opt`, under default<O3> and lto<O3>, for target-cpu=x86-64-v3. The same results as LLVM alone
    Pixel      vec_pixel from an entry and from the table of formulas, under both. The same results
    Several    functions with several loops, and values that another engine replaces in between
    Kernels    one copy of each kernel in a program, however many units bring it
    Planner    one proof for many copies, workers, files that are there as a whole, the shared cache, the fast tier

Which library: target/evis/libevis.so of this checkout, see evis_test_plugin.py.

Nothing here is proved: entries say "none, this is a test of the plugin".
"""
import concurrent.futures
import ctypes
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
from unittest import mock

import iced_x86 as iced

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_pare_opt_x86_ext as ext  # noqa: E402  the test loops, and the driver that compares two libraries
import test_pare_opt_x86_ext_ifconv as ifconv  # noqa: E402  the loops of B2-T2
from evis_opt import plan_schema  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_opt_pixel import codegen, planner as pixel_planner, refit  # noqa: E402
from pare_opt_x86_ext import kernels, machine, planner, proofs  # noqa: E402
from pare_x86_core import elf  # noqa: E402

PLUGIN = ROOT / "llvm-plugin"
MINE = ("evis/evis_vec.cpp", "evis/evis_vec_symbolic.cpp", "evis/evis_vec_pixel.cpp")
BASE = ROOT / "target/e1-vec-test"
WORK = BASE / str(os.getpid())
EARLY, LATE = "optimizer_early", "vectorizer_start"
HOOK = {"default": EARLY, "lto": LATE}
TEST = "none, this is a test of the plugin"
JOBS = proofs.workers()
once = functools.lru_cache(None)


def run(cmd, env=None, ok=True, **kw):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k != "RUSTFLAGS"}
    r = subprocess.run([str(x) for x in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600, **kw)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:400]}\n{r.stderr[-3000:]}")
    return r


def llvm(name, *args, env=None, ok=True):
    return run([kernels.LLVM / name, *args], {**ext.LIB, **(env or {})}, ok)


def together(*jobs):
    """Calls that do not depend on each other, as many at once as the gate allows"""
    with concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
        return [f.result() for f in [pool.submit(j) for j in jobs]]


# -- plans and logs --------------------------------------------------------------------------------------------------------------

def plan(name, lowering=(), pixels=(), source=None):
    """A sealed plan with these entries of "stage2_lowering" and "pixel_kernels\""""
    path = WORK / f"{name}.plan.json"
    plan_schema.write_plan(path, plan_schema.build_plan({"stage2_lowering": list(lowering), "pixel_kernels": list(pixels)}, source or vec_source(), "0" * 64))
    return path


@once
def vec_source():
    d = fresh("key")
    (d / "x.ll").write_text(IR % {"name": "x", "attributes": ""})
    return look(d / "x.ll", "evis-survey", "key")[0]["kernels"]


def entry(function, ir, header, kind, hook=EARLY, priority=1, engine="vec", **params):
    return {"id": f"{function}#{header}", "engine": engine, "kind": kind, "function": function, "region": f"{function}#{header}", "hook": hook, "ir_sha256": ir, "header": header, "priority": priority, "params": params, "proof": TEST}


def fresh(name):
    d = WORK / name
    d.mkdir(parents=True)
    return d


def log(path):
    """function -> [(kind, action, why)]"""
    out = {}
    for x in map(json.loads, path.read_text().splitlines()) if path.exists() else ():
        out.setdefault(x["function"], []).append((x["kind"], x["action"], x["why"]))
    return out


# -- what `opt` does ----------------------------------------------------------------------------------------------------------

IR = """target triple = "x86_64-unknown-linux-gnu"
define void @%(name)s(ptr %%p, i64 %%dist, i64 %%n) %(attributes)s {
entry:
  %%some = icmp ne i64 %%n, 0
  br i1 %%some, label %%loop, label %%end
loop:
  %%i = phi i64 [ 0, %%entry ], [ %%next, %%loop ]
  %%to = getelementptr i8, ptr %%p, i64 %%i
  %%back = sub i64 0, %%dist
  %%from = getelementptr i8, ptr %%to, i64 %%back
  %%x = load i8, ptr %%from, align 1
  store i8 %%x, ptr %%to, align 1
  %%next = add i64 %%i, 1
  %%more = icmp ult i64 %%next, %%n
  br i1 %%more, label %%loop, label %%end
end:
  ret void
}
"""
PASSES = {"default": "default<O3>", "lto": "lto<O3>"}


def look(source, passes, name, *more):
    """The modules of a survey of Engine A"""
    d = fresh(f"{name}.survey")
    llvm("opt", f"-load-pass-plugin={evis()}", f"-passes={passes}", "-disable-output", source, *more, env={"EVIS_SURVEY": d, "EVIS_SURVEY_ENGINES": "vec"})
    out = []
    for f in sorted((d / "vec").glob("*.json")):
        m = json.loads(f.read_text())
        m["blocks"] = f.with_suffix(".ll")
        out.append(m)
    return out


def look_pixels(source, passes, name):
    d = fresh(f"{name}.survey")
    llvm("opt", f"-load-pass-plugin={evis()}", f"-passes={passes}", "-disable-output", source, env={"EVIS_SURVEY": d, "EVIS_SURVEY_ENGINES": "pixel"})
    return [json.loads(x) for f in d.iterdir() for x in f.read_text().splitlines()]


def rewrite(source, passes, name, chosen, *more):
    """(bitcode, log) with this plan"""
    out = WORK / f"{name}.bc"
    llvm("opt", f"-load-pass-plugin={evis()}", f"-passes={passes},verify", source, "-o", out, *more, env={"EVIS_PLAN": chosen, "EVIS_LOG": WORK / f"{name}.log"})
    return out, log(WORK / f"{name}.log")


def library(bitcode):
    """A shared library of it"""
    base = bitcode.with_suffix("")
    llvm("llc", "-O3", "-relocation-model=pic", "-filetype=obj", bitcode, "-o", f"{base}.o")
    # Rust's panics are not there. No test gets to one, but every symbol has to have an address.
    missing = [x.split()[-1] for x in run(["nm", "--undefined-only", f"{base}.o"]).stdout.splitlines() if x.split()[-1].startswith("_R")]
    Path(f"{base}.c").write_text("".join(f"void {x}(void) {{ __builtin_trap(); }}\n" for x in missing))
    run(["gcc", "-shared", f"{base}.o", f"{base}.c", "-o", f"{base}.so"])
    return Path(f"{base}.so")


def bitcode(source, *more, cpu="x86-64-v3", crate="lib"):
    """What rustc gives to LLVM. It writes down the name of the processor and no features: that is where the older plugin saw no AVX2."""
    out = WORK / f"{source.stem}.{cpu}.in.bc"
    run([*ext.RUSTC, f"-Ctarget-cpu={cpu}", "-Cno-prepopulate-passes", "--emit=llvm-bc", f"--crate-type={crate}", f"--crate-name={source.stem}", source, "-o", out, *more])
    return out


def pipelines(source):
    """{pipeline: what goes into its last step}. A link gets modules that `lto-pre-link` has seen."""
    first = bitcode(source)
    pre = first.with_suffix(".pre.bc")
    llvm("opt", "-passes=lto-pre-link<O3>", first, "-o", pre)
    return {"default": first, "lto": pre}


def turns_of(modules):
    """[(loop, its turn, hash of its function)]"""
    return [(x, m["turns"][x["turn"]], m["functions"][x["function"]]) for m in modules for x in m["loops"] if "turn" in x]


def lanes_in(turn):
    return [b["lanes"] for b in turn["blocks"] if isinstance(b, dict)]


def entries(modules, hook, names=None, lanes=None, **params):
    """An entry for every loop: the copy kernel for copies, else a block of this many turns, or of as many as there is one for."""
    out = []
    for x, t, ir in turns_of(modules):
        if names is not None and x["function"] not in names:
            continue
        copy, some = t["copy"] and x["function"].startswith("copy_"), lanes_in(t)
        if copy or some and (lanes is None or lanes in some):
            out.append(entry(x["function"], ir, x["header"], "vec_copy" if copy else "vec_lanes", hook, lanes=0 if copy else lanes or max(some), turn_sha256=x["turn"], **params))
    return out


def text(path):
    return llvm("llvm-dis", path, "-o", "-").stdout


def body(ir, name):
    return re.search(rf"^define [^\n]*@{re.escape(name)}\(.*?^}}", ir, re.M | re.S)[0]


# -- Sources -------------------------------------------------------------------------------------------------------------------

class Sources(unittest.TestCase):
    def test_1_the_three_files_compile_alone(self):
        r = run(["bash", "llvm-plugin/build_evis.sh", "--compile-only", *(f"llvm-plugin/{f}" for f in MINE)], {"EVIS_BUILD_JOBS": JOBS}, ok=False, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertNotIn("warning", r.stderr)
        for f in MINE:
            self.assertRegex(r.stderr, rf"(?m)^ok .*{re.escape(f)}")

    def test_2_they_follow_the_rules_of_the_headers(self):
        for f in MINE:
            source = (PLUGIN / f).read_text()
            mine = {x for x in re.findall(r'^\s*#include\s+"([^"]+)"', source, re.M) if not x.startswith("llvm/")}
            with self.subTest(f):
                self.assertLessEqual(mine, {"evis_vec.h", "evis_vec_ir.h", "evis_common.h", "evis_digests.h"})
                self.assertNotRegex(source, r"\bgetenv\b|cl::opt|CommandLine\.h")

    def test_3_the_copy_kernel_is_the_proved_one(self):
        """`proofs.copy` reads the text in pare_x86_ext.cpp. Both files have to hold the same one."""
        kernel = lambda f: re.search(r'kCopy\w*(?:\[\])? = R"pare\((.*?)\)pare"', (PLUGIN / f).read_text(), re.S)[1]  # noqa: E731
        self.assertEqual(kernel("evis/evis_vec_symbolic.cpp"), kernel("pare_x86_ext.cpp"))


# -- Survey -------------------------------------------------------------------------------------------------------------------

# What the older plugin says otherwise, and why this one is right. Each of them has to happen.
REFUSED = {"rows4": "a pointer made from a number", "rows8": "a pointer made from a number"}  # Wave F.1: nobody knows which object it points into
REWORDED = {"a call": "a call of a function that is defined elsewhere", "an instruction: udiv": "a division by something that is not a constant", "an instruction: srem": "a division by something that is not a constant"}
CHOSEN = {"last_store_moves", "short_circuit"}  # Wave H1, P0-11: a choice stays a choice where the other form asks for the value that is not chosen
# Wave H1, P0-9: every load has its `freeze`. The blocks are compared without them


class Survey(unittest.TestCase):
    def test_turns_are_those_of_the_older_plugin(self):
        """Proofs are about the text of a turn and the machine code of its blocks. If both are the same, the proofs of pare_opt_x86_ext hold here. `REFUSED`, `REWORDED` and `CHOSEN` say
        where this plugin is stricter"""
        import test_evis_h1_ir_parity as parity  # only for the functions that compare text  # noqa: E402
        seen, frozen = set(), 0
        for source in (ext.loops(), ifconv.loops()):
            first, name = bitcode(source), source.stem
            old = fresh(f"{name}.old")
            _, new = together(lambda: llvm("opt", f"-load-pass-plugin={kernels.plugin()}", "-passes=default<O3>", "-disable-output", first, env={"PARE_X86_EXT_SURVEY": old}),
                              lambda: look(first, "default<O3>", f"{name}.new"))
            (was,), (now,) = [json.loads(f.read_text()) for f in old.glob("*.json")], new
            if not was["turns"]:  # the older plugin has no AVX2 with the name of a processor alone: B2-T4
                old = fresh(f"{name}.old_features")
                llvm("opt", "-passes=default<O3>", "-disable-output", f"-load-pass-plugin={kernels.plugin()}", bitcode(source, "-Ctarget-feature=+avx2,+fma", cpu="haswell"), env={"PARE_X86_EXT_SURVEY": old})
                new = look(WORK / f"{name}.haswell.in.bc", "default<O3>", f"{name}.new_features")
                (was,), (now,) = [json.loads(f.read_text()) for f in old.glob("*.json")], new
            self.assertGreater(len(was["turns"]), 15)
            theirs, mine = ([{k: v for k, v in x.items() if k not in ("access", "reductions")} for x in m["loops"]] for m in (was, now))
            self.assertEqual([(x["function"], x["header"]) for x in theirs], [(x["function"], x["header"]) for x in mine])
            other = {"was": set(), "now": set()}  # the turns that only one of them has
            for x, y in zip(theirs, mine):
                f = x["function"]
                if x != y:
                    with self.subTest(name, function=f):
                        seen.add(x.get("why") or f)
                        other["was"].add(x.get("turn"))
                        other["now"].add(y.get("turn"))
                        if f in CHOSEN:
                            choices = [sum(n["op"] == "select" for n in m["about"]["nodes"]) for m in (x, y)]
                            self.assertGreater(choices[1], choices[0])
                            self.assertEqual({**x, "about": 0, "turn": 0}, {**y, "about": 0, "turn": 0})
                        elif "turn" in x:
                            self.assertEqual((y["why"], "turn" in y), (REFUSED.get(f), False))
                        else:
                            self.assertEqual({**x, "why": REWORDED.get(x["why"])}, y)
            for side, m, n in (("was", was, now), ("now", now, was)):
                self.assertLessEqual(set(m["turns"]) - set(n["turns"]), other[side])
            both = set(was["turns"]) & set(now["turns"])
            self.assertGreater(len(both), 15)
            self.assertEqual({k: was["turns"][k] for k in both}, {k: now["turns"][k] for k in both})
            a, b = (parity.functions(parity.groups(f.read_text())) for f in (next(old.glob("*.ll")), now["blocks"]))
            gone, come = ({f for f in x if any(t and t[:24] in f for t in other[side])} | {""} for side, x in (("was", a), ("now", b)))
            self.assertEqual(set(a) - gone, set(b) - come)
            for f in set(a) - gone:
                with self.subTest(name, block=f):
                    (x, few, _), (y, many, _) = parity.plain(a[f]), parity.plain(b[f])
                    self.assertEqual(x, y)
                    self.assertGreaterEqual(many, few)
                    frozen += many > few
            self.assertEqual((now["hook"], len(now["kernels"])), (EARLY, 64))
        self.assertEqual(seen, {*REFUSED, *REWORDED, *CHOSEN})
        self.assertGreater(frozen, 50)

    def test_formulas_are_those_of_the_older_plugin(self):
        first = bitcode(TOOLS / "pare_opt_pixel/synthetic.rs", "-Cdebuginfo=1", crate="bin")
        file = WORK / "old_pixels.jsonl"
        _, now = together(lambda: llvm("opt", f"-load-pass-plugin={pixel_planner.plugin()}", "-passes=default<O3>", "-disable-output", first, env={"PARE_PIXEL_SURVEY": file}),
                          lambda: look_pixels(first, "default<O3>", "new_pixels"))
        was = [json.loads(x) for x in file.read_text().splitlines()]
        same = lambda rows: [{k: r.get(k) for k in ("module", "function", "action", "formula", "known", "line")} for r in rows]  # noqa: E731
        self.assertEqual(same(was), same(now))
        found = [r for r in now if r["formula"]]
        self.assertGreater(len(found), 15)
        for r in found:
            self.assertEqual((r["hook"], len(r["ir"]), type(r["header"]), r["why"]), (EARLY, 64, int, ""))

    def test_extension_points(self):
        """Reductions and the way a stream is reached are found and written down. No loop with a reduction is lowered."""
        source = WORK / "sums.rs"
        source.write_text(SUMS)
        m, = look(bitcode(source), "default<O3>", "sums")
        by = {x["function"]: x for x in m["loops"]}
        for name, op, width, identity in (("adds", "add", 32, 0), ("xors", "xor", 32, 0), ("ors", "or", 32, 0), ("ands", "and", 32, 2**32 - 1), ("least", "umin", 32, 2**32 - 1), ("largest", "smax", 32, 2**31)):
            with self.subTest(name):
                r = by[name]["reductions"]
                self.assertEqual([(x["op"], x["width"], int(x["identity"])) for x in r], [(op, width, identity)])
                self.assertIn("a carried value", by[name]["why"])
                self.assertNotIn("turn", by[name])
        self.assertNotIn("reductions", by["hashes"])  # the order matters
        self.assertNotIn("reductions", by["real"])    # and here it does as well, for nobody has allowed another one
        self.assertEqual({a["strategy"] for a in by["one"]["access"]}, {"contiguous"})
        self.assertEqual({(a["stride"], a["strategy"]) for a in by["three"]["access"]}, {(3, "frame_weave"), (1, "contiguous")})


SUMS = """
#![crate_type = "lib"]
unsafe fn get(s: *const u32, i: usize) -> u32 { s.add(i).read_unaligned() }
macro_rules! folds { ($($name:ident $first:expr, $x:ident, $y:ident => $e:expr;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(d: *mut u32, s: *const u32, n: usize) -> u32 {
    let mut $x = $first; for i in 0..n { let $y = get(s, i); d.add(i).write_volatile_or($y); $x = $e; } $x })* } }
trait Put { unsafe fn write_volatile_or(self, y: u32); }
impl Put for *mut u32 { #[inline(always)] unsafe fn write_volatile_or(self, y: u32) { self.write_unaligned(y.rotate_left(3) ^ 5) } }
folds! {
    adds 0u32, x, y => x.wrapping_add(y ^ 77); xors 0u32, x, y => x ^ y.wrapping_mul(3); ors 0u32, x, y => x | (y >> 3); ands !0u32, x, y => x & (y | 9);
    least !0u32, x, y => x.min(y ^ 3); largest 0u32, x, y => (x as i32).max((y ^ 3) as i32) as u32; hashes 7u32, x, y => x.wrapping_mul(31) ^ y;
}
#[no_mangle] pub unsafe extern "C" fn real(d: *mut f32, s: *const f32, n: usize) -> f32 { let mut x = 0f32; for i in 0..n { let y = s.add(i).read_unaligned(); d.add(i).write_unaligned(y * 2.0); x += y; } x }
#[no_mangle] pub unsafe extern "C" fn one(d: *mut u8, s: *const u8, n: usize) { for i in 0..n { *d.add(i) = (*s.add(i)).wrapping_mul(29).rotate_left(3) ^ 0x35; } }
#[no_mangle] pub unsafe extern "C" fn three(d: *mut u8, s: *const u8, n: usize) { for i in 0..n { *d.add(i) = ((*s.add(3 * i) as u32 * 77 + *s.add(3 * i + 1) as u32 * 150 + *s.add(3 * i + 2) as u32 * 29) >> 8) as u8; } }
"""


# -- Symbolic -----------------------------------------------------------------------------------------------------------------

@once
def loops():
    """The loops of `test_loops.rs` and those of B2-T2 in one file"""
    path = WORK / "loops.rs"
    path.write_text(ext.loops().read_text() + ifconv.SOURCE)
    return path


SHAPES = {**ext.SHAPES, **ifconv.SHAPES}


@once
def compiled():
    return pipelines(loops())


@once
def surveyed(how):
    return look(compiled()[how], PASSES[how], f"loops.{how}")


@once
def plain(how):
    out = WORK / f"plain.{how}.bc"
    llvm("opt", f"-passes={PASSES[how]}", compiled()[how], "-o", out)
    return library(out)


class Symbolic(unittest.TestCase):
    def same_results(self, how, chosen, name, last):
        """All of these are lowered, and nothing else changes."""
        out, said = rewrite(compiled()[how], PASSES[how], name, plan(name, chosen))
        if how == "lto":
            chosen = self.without_those_that_share_a_table(chosen, said)
        self.assertEqual({(f, k, a) for f, s in said.items() for k, a, _ in s}, {(e["function"], e["kind"], "lowered") for e in chosen}, said)
        so, _ = together(lambda: library(out), lambda: plain(how))
        calls, nans = ext.exact(self, plain(how), so, {n: SHAPES[n] for n in said}, last=last, seed=len(name))
        self.assertLessEqual(set(nans), ext.FLOATS | {"real4"})
        return text(out), so, calls

    def without_those_that_share_a_table(self, chosen, said):
        """A link sees one function after the other. A block loads a table as one vector, and then LLVM raises the alignment of the table. If the core
        takes the fingerprint of the next function that uses it only now, it is another one, and the entry is skipped: safe, but a pity. Taken as they are
        in the survey, before the first change, all are lowered. Here: whoever is skipped for that reason shares T32, and is lowered when it is alone."""
        late = {f for f, s in said.items() if any(why == "the function is not the one that was proved" for *_, why in s)}
        self.assertLessEqual(late, {"five_bits", "table32", "two_tables"})
        for f in late:
            some = [e for e in chosen if e["function"] == f]
            _, alone = rewrite(compiled()["lto"], PASSES["lto"], f"alone.{f}", plan(f"alone.{f}", some))
            self.assertEqual([a for _, a, _ in alone[f]], ["lowered"] * len(some), alone)
            del said[f]
        return [e for e in chosen if e["function"] not in late]

    def every_loop(self, how):
        chosen = entries(surveyed(how), HOOK[how], SHAPES)
        kinds = [e["kind"] for e in chosen]
        self.assertGreater(kinds.count("vec_lanes"), 40)
        self.assertGreaterEqual(kinds.count("vec_copy"), 2)
        ir, so, calls = self.same_results(how, chosen, f"all.{how}", 90)
        self.assertGreater(calls, 100_000)
        # A copy goes to the kernel, which stands in a COMDAT section of its own.
        self.assertRegex(ir, r'"\.section \.text\.(evis_vec_copy_[0-9a-f]{16}),\\22axG\\22,@progbits,\1,comdat"')
        self.assertRegex(ir, r'"\.weak evis_vec_copy_[0-9a-f]{16}"')
        self.assertRegex(ir, r'"\.hidden evis_vec_copy_[0-9a-f]{16}"')
        self.assertIn("call void @evis_vec_copy_", body(ir, "copy_window"))
        # Two ways that data chooses from: a blend. These functions have no branch on data in their fast loop.
        code = run(["objdump", "-d", "--no-show-raw-insn", "-Mintel", so]).stdout
        blends = {n for n in ifconv.SHAPES if n in {e["function"] for e in chosen} and "vpblendvb" in re.search(rf"^\w+ <{n}>:.*?(?=^\w+ <|\Z)", code, re.M | re.S)[0]}
        self.assertGreater(len(blends), 8, blends)
        print(f"\n  {PASSES[how]}: {len(chosen)} loops lowered, {len(blends)} with vpblendvb, {calls:,} calls with the same result", end="")

    def test_default(self):
        self.every_loop("default")

    def test_link(self):
        """Under lto<O3> the functions come by one at a time where the vectorizer starts. Surveys, hashes and entries are those of that place."""
        self.assertTrue(all(m["hook"] == LATE and len(m["functions"]) == 1 for m in surveyed("lto")))
        self.every_loop("lto")

    def test_every_width(self):
        total = {}
        for w in ext.WIDTHS:
            chosen = [e for e in entries(surveyed("default"), EARLY, SHAPES, w) if e["kind"] == "vec_lanes"]
            total[w] = len(chosen), self.same_results("default", chosen, f"w{w}", 60)[2]
        self.assertGreater(min(n for n, _ in total.values()), 25, total)
        print(f"\n  turns at once: (loops, calls) {total}", end="")

    def test_a_plan_for_the_other_place_does_nothing(self):
        """Entries for optimizer_early in a link: not even a line in the log."""
        _, said = rewrite(compiled()["lto"], PASSES["lto"], "elsewhere", plan("elsewhere", entries(surveyed("default"), EARLY, SHAPES)))
        self.assertEqual(said, {})

    def test_the_fewest_turns(self):
        """`min` of an entry is what the arbiter asks for. It never goes below what the code needs."""
        def asked(function, **params):
            chosen = entries(surveyed("default"), EARLY, {function}, **params)
            out, said = rewrite(compiled()["default"], "default<O3>", f"min.{function}.{params}", plan(f"min.{function}.{params}", chosen))
            self.assertEqual([a for _, a, _ in said[function]], ["lowered"], said)
            return {int(x) for x in re.findall(r"icmp ug[te] i64 [^,]+, (\d+)", body(text(out), function))} | {int(x) + 1 for x in re.findall(r"icmp ult i64 [^,]+, (\d+)", body(text(out), function))}
        self.assertTrue(asked("table256", min=77) & {76, 77, 78})
        self.assertFalse(asked("table256", min=1) & {76, 77, 78})
        self.assertTrue(asked("copy_window", min=99) & {98, 99, 100})

    def test_what_does_not_fit_is_left_alone(self):
        good, = entries(surveyed("default"), EARLY, {"table256"})
        other, = entries(surveyed("default"), EARLY, {"upper"})
        copy, = entries(surveyed("default"), EARLY, {"copy_window"})
        edit = lambda e, **p: {**e, "params": {**e["params"], **p}}  # noqa: E731
        cases = {"turn": edit(good, turn_sha256=other["params"]["turn_sha256"]), "no_turn": edit(good, turn_sha256=""), "lanes": edit(good, lanes=3), "many": edit(good, lanes=64), "negative": edit(good, lanes=-8), "none": edit(good, lanes=0),
                 "as_copy": {**edit(good, lanes=0), "kind": "vec_copy"}, "copy_with_lanes": edit(copy, lanes=32), "header": {**good, "header": 0}, "hash": {**good, "ir_sha256": "0" * 64}}
        without = plain("default").with_suffix(".bc")
        for (name, _), (out, said) in zip(cases.items(), together(*(functools.partial(rewrite, compiled()["default"], "default<O3>", f"bad.{n}", plan(f"bad.{n}", [e])) for n, e in cases.items()))):
            with self.subTest(name):
                self.assertEqual([a for s in said.values() for _, a, _ in s], ["skipped"], said)
                self.assertTrue(all(why for s in said.values() for *_, why in s))
                code = lambda f: re.sub(r"^; ModuleID.*\n", "", text(f))  # noqa: E731
                self.assertEqual(code(out), code(without))

    def test_the_processor(self):
        """-mcpu alone is enough for `opt`, too. Without AVX2 there is nothing."""
        d = fresh("cpu")
        for cpu, attributes, want in (("x86-64-v3", "", True), ("x86-64-v3", '"target-features"="-avx2"', False), ("x86-64-v2", "", False), ("x86-64", '"target-cpu"="x86-64-v3"', True)):
            (d / "x.ll").write_text(IR % {"name": "copy_x", "attributes": attributes})
            with self.subTest(f"{cpu} {attributes}"):
                found = turns_of(look(d / "x.ll", "default<O3>", f"cpu.{cpu}.{len(attributes)}", f"-mcpu={cpu}"))
                self.assertEqual(bool(found), want)
                if want:
                    x, _, ir = found[0]
                    name = f"cpu_out.{cpu}.{len(attributes)}"
                    out, said = rewrite(d / "x.ll", "default<O3>", name, plan(name, [entry("copy_x", ir, x["header"], "vec_copy", lanes=0, turn_sha256=x["turn"])]), f"-mcpu={cpu}")
                    self.assertEqual(said, {"copy_x": [("vec_copy", "lowered", "")]})
                    self.assertIn("call void @evis_vec_copy_", text(out))


# -- Pixel --------------------------------------------------------------------------------------------------------------------

PIXELS = """
#![crate_type = "lib"]
fn clamp(x: i32) -> u8 { if x < 0 { 0 } else if x > 255 { 255 } else { x as u8 } }
macro_rules! planes { ($($name:ident $a:literal $b:literal $c:literal $e:literal;)*) => { $(
#[no_mangle] pub unsafe extern "C" fn $name(d: *mut u8, s: *const u8, n: usize) {
    let (ys, us, vs) = (s, s.add(n), s.add(2 * n));
    for i in 0..n {
        let (y, u, v) = (*ys.add(i) as i32, *us.add(i) as i32 - 128, *vs.add(i) as i32 - 128);
        *d.add(3 * i) = clamp(y + ((v * $a + 32768) >> 16));
        *d.add(3 * i + 1) = clamp(y - ((u * $b + v * $c + 32768) >> 16));
        *d.add(3 * i + 2) = clamp(y + ((u * $e + 32768) >> 16));
    }
})* } }
planes! { jpeg 91881 22554 46802 116130; other 80000 20000 40000 100000; }
#[no_mangle] pub unsafe extern "C" fn sepia(d: *mut u8, s: *const u8, n: usize) {
    for i in 0..n {
        let (r, g, b) = (*s.add(3 * i) as u32, *s.add(3 * i + 1) as u32, *s.add(3 * i + 2) as u32);
        *d.add(3 * i) = ((r * 402 + g * 787 + b * 194) >> 10).min(255) as u8;
        *d.add(3 * i + 1) = ((r * 357 + g * 702 + b * 172) >> 10).min(255) as u8;
        *d.add(3 * i + 2) = ((r * 279 + g * 547 + b * 134) >> 10).min(255) as u8;
    }
}
"""


@once
def colours():
    path = WORK / "colours.rs"
    path.write_text(PIXELS)
    return pipelines(path)


def kernel(formula, least=16):
    """An entry of "pixel_kernels" that computes this formula"""
    return {"formula": formula, "asm": codegen.generate(refit.refit(refit.parse_kernel(formula))).text, "min": least, "proof": TEST}


class Pixel(unittest.TestCase):
    def same_results(self, a, b, name):
        """Lengths up to 100 and one long one; the source on top of the destination as well, turn by turn"""
        rng = random.Random(7)
        f, g = (getattr(ctypes.CDLL(str(x)), name) for x in (a, b))
        for f_ in (f, g):
            f_.restype, f_.argtypes = None, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        for n in [*range(100), 1000, 70001]:
            data = rng.randbytes(6 * n + 64) if n % 3 else bytes(rng.choice((0, 1, 127, 128, 254, 255)) for _ in range(6 * n + 64))
            for to, start in ((3 * n + 32, 0), (0, 3 * n + 32), (0, 0), (1, 0), (0, 5)):
                got = []
                for h in (f, g):
                    mem = ctypes.create_string_buffer(data, len(data))
                    base = ctypes.addressof(mem)
                    h(base + to, base + start, n)
                    got.append(mem.raw)
                self.assertEqual(got[0], got[1], (name, n, to, start))

    def in_a_pipeline(self, how):
        first, passes = colours()[how], PASSES[how]
        rows = {r["function"]: r for r in look_pixels(first, passes, f"colours.{how}") if r["formula"]}
        self.assertEqual(set(rows), {"jpeg", "other", "sepia"})
        self.assertEqual({r["hook"] for r in rows.values()}, {HOOK[how]})
        table = [kernel(r["formula"]) for r in rows.values()]
        named = [entry(f, r["ir"], r["header"], "vec_pixel", HOOK[how], formula=r["formula"], asm=k["asm"], min=16) for (f, r), k in zip(rows.items(), table)]
        without = WORK / f"colours.plain.{how}.bc"
        llvm("opt", f"-passes={passes}", first, "-o", without)
        (by_table, said), (by_entry, says), _ = together(lambda: rewrite(first, passes, f"table.{how}", plan(f"table.{how}", (), table)), lambda: rewrite(first, passes, f"entry.{how}", plan(f"entry.{how}", named)),
                                                         lambda: library(without))
        for what, out, x in (("table", by_table, said), ("entry", by_entry, says)):
            self.assertEqual({f: s for f, s in x.items()}, {f: [("vec_pixel", "lowered", "")] for f in rows}, what)
            ir = text(out)
            names = set(re.findall(r"^declare hidden void @(evis_pixel_[0-9a-f]{16})\(ptr", ir, re.M))
            self.assertEqual(len(names), 3, what)
            for n in names:
                self.assertIn(f'".section .text.{n},\\22axG\\22,@progbits,{n},comdat"', ir)
                self.assertIn(f'".weak {n}"', ir)
                self.assertIn(f'".hidden {n}"', ir)
            so = library(out)
            self.assertIn("ymm", run(["objdump", "-d", so]).stdout)
            for f in rows:
                self.same_results(without.with_suffix(".so"), so, f)
        return rows, named

    def test_default(self):
        rows, named = self.in_a_pipeline("default")
        first = colours()["default"]
        # An entry without a kernel of its own finds one in the table. `min` of the entry counts if it is larger.
        e = next(x for x in named if x["function"] == "sepia")
        short = {**e, "params": {"formula": e["params"]["formula"], "min": 333}}
        out, said = rewrite(first, "default<O3>", "short", plan("short", [short], [kernel(rows["sepia"]["formula"])]))
        self.assertEqual(said, {"sepia": [("vec_pixel", "lowered", "")]})
        self.assertRegex(body(text(out), "sepia"), r"icmp u\w\w i64 [^,]+, 33[234]")
        # The kernel of another formula
        wrong = {**e, "params": {**e["params"], "formula": rows["jpeg"]["formula"]}}
        _, said = rewrite(first, "default<O3>", "wrong", plan("wrong", [wrong]))
        self.assertEqual(said, {"sepia": [("vec_pixel", "skipped", "the formula of the loop is not the one of the kernel")]})

    def test_link(self):
        self.in_a_pipeline("lto")

    def test_no_avx2(self):
        first = bitcode(WORK / "colours.rs" if (WORK / "colours.rs").exists() else colours() and WORK / "colours.rs", cpu="x86-64-v2")
        rows = [r for r in look_pixels(first, "default<O3>", "colours.v2") if r["formula"]]
        self.assertEqual(len(rows), 3)
        out, said = rewrite(first, "default<O3>", "v2", plan("v2", (), [kernel(r["formula"]) for r in rows]))
        self.assertEqual({(a, why) for s in said.values() for _, a, why in s}, {("skipped", "the function is not compiled for AVX2")})
        self.assertNotIn("evis_pixel_", text(out))

    def test_a_program(self):
        """synthetic.rs compiled by rustc, as it is and in a link with fat LTO. It checks itself: all lengths up to 200 between pages that nobody may
        touch, all 2^24 colours, sources on top of targets."""
        source = TOOLS / "pare_opt_pixel/synthetic.rs"

        def build(how):
            d = fresh(f"synthetic.{how}")
            command = ["rustc", "--edition=2021", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=2", "--cap-lints=allow", *(["-Clto=fat"] if how == "lto" else []), f"-Zllvm-plugins={evis()}", source, "-o", d / "x"]
            run(command, {"EVIS_SURVEY": d / "s", "EVIS_SURVEY_ENGINES": "pixel"})
            rows = [json.loads(x) for f in (d / "s").iterdir() for x in f.read_text().splitlines()]
            rows = [r for r in rows if r["formula"] and r["hook"] == HOOK[how]]
            table = [kernel(t) for t in sorted({r["formula"] for r in rows}) if pixel_planner.kernel(t)[0]]
            run(command, {"EVIS_PLAN": plan(f"synthetic.{how}", (), table), "EVIS_LOG": d / "log"})
            said = log(d / "log")
            r = run([d / "x", "check"])
            return len(table), sum(a == "lowered" for s in said.values() for _, a, _ in s), r.stdout.endswith("all good\n")
        for how, (table, lowered, good) in zip(("default", "lto"), together(lambda: build("default"), lambda: build("lto"))):
            with self.subTest(how):
                self.assertTrue(good)
                self.assertGreater(table, 12)
                self.assertGreater(lowered, 12)
                print(f"\n  synthetic.rs, {how}: {lowered} loops lowered with {table} kernels, all colours right", end="")


# -- Several ------------------------------------------------------------------------------------------------------------------

THREE = """
loops! {
    three(d, s, n, a, b) {
        let m = n / 2;
        let mut i = 0usize;
        while i < m { let x = *s.add(i); *d.add(i) = if x < 100 { x.wrapping_mul(29).rotate_left(3) ^ a as u8 } else { x.wrapping_add(b as u8).wrapping_mul(7) }; i += 1; }
        while i < n { *d.add(i) = T256[*s.add(i) as usize] ^ (m as u8); i += 1; }
        let mut j = 0usize;
        while j < n { *d.add(n + j) = *d.add(j); j += 1; }
        i as u64 ^ (j as u64) << 20
    }
}
"""
# Engine B may put its test into every turn of the first loop. Then `%i` is another value for all that comes behind it. The second loop uses it, as
# a number and as a place to begin.
AFTER = """target triple = "x86_64-unknown-linux-gnu"
define i64 @after(ptr noalias %d, ptr noalias readonly %s, i64 %n, i64 %a, i64 %b) "target-cpu"="x86-64-v3" {
entry:
  br label %scan
scan:
  %i = phi i64 [ 0, %entry ], [ %i1, %next ]
  %in = icmp ult i64 %i, %n
  br i1 %in, label %look, label %mid
look:
  %p = getelementptr i8, ptr %s, i64 %i
  %c = load i8, ptr %p, align 1
  %stop = icmp slt i8 %c, 0
  br i1 %stop, label %mid, label %next
next:
  %i1 = add nuw i64 %i, 1
  br label %scan
mid:
  %some = icmp ult i64 START, %n
  br i1 %some, label %mix, label %end
mix:
  %j = phi i64 [ START, %mid ], [ %j1, %mix ]
  %q = getelementptr i8, ptr %s, i64 %j
  %x = load i8, ptr %q, align 1
  %t = trunc i64 NUMBER to i8
  %y = xor i8 %x, %t
  %z = mul i8 %y, 29
  %w = add i8 %z, %t
  %to = getelementptr i8, ptr %d, i64 %j
  store i8 %w, ptr %to, align 1
  %j1 = add nuw i64 %j, 1
  %more = icmp ult i64 %j1, %n
  br i1 %more, label %mix, label %end
end:
  ret i64 %i
}
"""


class Several(unittest.TestCase):
    def test_all_loops_of_a_function(self):
        """Every loop is understood before the first one is changed. `verify` runs behind each pipeline, and the plugin asks verifyFunction after every loop."""
        source = WORK / "three.rs"
        source.write_text(ext.loops().read_text().split("loops! {")[0] + THREE)
        for how, first in pipelines(source).items():
            with self.subTest(how):
                chosen, found = [], turns_of(look(first, PASSES[how], f"three.{how}"))
                self.assertGreaterEqual(len(found), 3)  # `lto-pre-link` makes two of the last one
                for x, t, ir in found:
                    lanes = lanes_in(t)
                    chosen.append(entry("three", ir, x["header"], "vec_copy" if t["copy"] else "vec_lanes", HOOK[how], lanes=0 if t["copy"] else max(lanes), turn_sha256=x["turn"]))
                self.assertEqual({e["kind"] for e in chosen}, {"vec_copy", "vec_lanes"})
                without = WORK / f"three.plain.{how}.bc"
                llvm("opt", f"-passes={PASSES[how]}", first, "-o", without)
                a = library(without)
                for order in (1, -1):  # from the first loop to the last, and the other way round
                    name = f"three.{how}.{order}"
                    out, said = rewrite(first, PASSES[how], name, plan(name, [{**e, "priority": 5 + order * k} for k, e in enumerate(chosen)]))
                    self.assertEqual([x for _, x, _ in said["three"]], ["lowered"] * len(chosen), said)
                    self.assertGreater(ext.exact(self, a, library(out), {"three": (2, 0, 1, 0, 0, (0,))}, last=256)[0] or 1, 0)

    def test_a_value_that_another_engine_replaces(self):
        ways = {"every_turn": {"every_turn": True, "peel": 0}, "once": {"every_turn": False, "peel": 0}, "peeled": {"every_turn": False, "peel": 4}, "peeled_again": {"every_turn": True, "peel": 4}}
        for start, number in (("0", "%i"), ("%i", "%a"), ("%i", "%i")):
            name = f"after.{start == '%i'}.{number[1:]}"
            d = fresh(name)
            (d / "after.ll").write_text(AFTER.replace("START", start).replace("NUMBER", number))
            (x, _, ir), = turns_of(look(d / "after.ll", "evis-survey", name))
            self.assertEqual(x["header"], 5)
            mix = entry("after", ir, 5, "vec_lanes", lanes=16, turn_sha256=x["turn"], priority=1)
            llvm("opt", "-passes=verify", d / "after.ll", "-o", d / "plain.bc")
            a = library(d / "plain.bc")
            for way, scan in ways.items():
                with self.subTest(f"from {start}, with {number}, {way}"):
                    both = [entry("after", ir, 1, "seq_scan", engine="seq", priority=2, loads=["2:0"], tables=[], min=16, **{"class": "sign"}, **scan), mix]
                    path = WORK / f"{name}.{way}.plan.json"
                    plan_schema.write_plan(path, plan_schema.build_plan({"stage2_lowering": both}, vec_source(), seq_kernels()))
                    out, said = rewrite(d / "after.ll", "evis-lower", f"{name}.{way}", path)
                    self.assertEqual(said, {"after": [("seq_scan", "lowered", ""), ("vec_lanes", "lowered", "")]})
                    self.assertIn("evis.fast", text(out))
                    self.same_results(a, library(out))

    def same_results(self, *libraries):
        both = [ctypes.CDLL(str(so)).after for so in libraries]
        for h in both:
            h.restype, h.argtypes = ctypes.c_uint64, [ctypes.c_void_p, ctypes.c_char_p, *[ctypes.c_uint64] * 3]
        for stop in (0, 1, 15, 16, 17, 40, 100, 255, 256):  # how far the scan goes
            data = bytes(200 if i == stop else (i * 37 + stop) % 128 for i in range(300))
            for n in range(0, 257, 3):
                got = []
                for h in both:
                    mem = ctypes.create_string_buffer(b"\x55" * 300, 300)
                    got.append((h(ctypes.addressof(mem), data, n, 91, 0), mem.raw))
                self.assertEqual(*got, (stop, n))
                self.assertEqual(got[0][0], min(stop, n))


@once
def seq_kernels():
    """`digests.seq_kernels` of the library. The core says in its message which one it wants, but only build_evis.sh writes it down."""
    return re.search(r'evisSeqKernelDigest\(\) \{ return "([0-9a-f]{64})"', (evis().parent / "obj/gen/evis_digests.cpp").read_text())[1]


# -- Kernels ------------------------------------------------------------------------------------------------------------------

class Kernels(unittest.TestCase):
    def test_one_copy_in_a_program(self):
        """Two units that both bring the kernels: linked as objects, and linked as bitcode. The older pixel plugin failed at the second."""
        d = fresh("units")
        formula = next(r["formula"] for r in look_pixels(colours()["default"], "default<O3>", "units.colours") if r["function"] == "sepia")
        units = []
        for name in ("copy_one", "copy_two"):
            (d / f"{name}.ll").write_text(IR % {"name": name, "attributes": '"target-cpu"="x86-64-v3"'})
            (x, _, ir), = turns_of(look(d / f"{name}.ll", "evis-survey", f"units.{name}"))
            out, said = rewrite(d / f"{name}.ll", "evis-lower,evis-vec-kernels", f"units.{name}", plan(f"units.{name}", [entry(name, ir, x["header"], "vec_copy", lanes=0, turn_sha256=x["turn"])], [kernel(formula)]))
            self.assertEqual(said, {name: [("vec_copy", "lowered", "")]})
            units.append(out)
        for o in units:
            llvm("llc", "-relocation-model=pic", "-filetype=obj", o, "-o", o.with_suffix(".o"))
        run(["gcc", "-shared", *(o.with_suffix(".o") for o in units), "-o", d / "objects.so"])
        llvm("llvm-link", *units, "-o", d / "linked.bc")
        library(d / "linked.bc")
        for so in ("objects.so", "linked.so"):
            with self.subTest(so):
                names = [x.split()[-1] for x in run(["nm", d / so]).stdout.splitlines() if re.search(r" [tTwW] evis_", x)]
                self.assertEqual(len(names), 2, names)
                self.assertEqual({re.sub(r"_[0-9a-f]{16}$", "", x) for x in names}, {"evis_vec_copy", "evis_pixel"})
                self.assertNotIn("evis_", run(["nm", "-D", d / so]).stdout)  # hidden
                f = ctypes.CDLL(str(d / so)).copy_two
                f.restype, f.argtypes = None, [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
                for dist in (*range(1, 40), 64, 100):
                    for n in (0, 1, 15, 16, 17, 31, 32, 33, 100, 500):
                        start, want = random.Random(dist).randbytes(dist), None
                        mem = ctypes.create_string_buffer(start + b"\xee" * (n + 64), dist + n + 64)
                        want = bytearray(start)
                        for _ in range(n):
                            want.append(want[-dist])
                        f(ctypes.addressof(mem) + dist, dist, n)
                        self.assertEqual(mem.raw, bytes(want) + b"\xee" * 64, (dist, n))

    def test_the_kernels_alone(self):
        """`evis-vec-kernels` writes into an empty module what a lowered program gets: that is what one can assemble and prove."""
        d = fresh("alone")
        (d / "empty.ll").write_text('target triple = "x86_64-unknown-linux-gnu"\n')
        rows = [r["formula"] for r in look_pixels(colours()["default"], "default<O3>", "alone.colours") if r["formula"]]
        table = [kernel(t) for t in rows]
        out, _ = rewrite(d / "empty.ll", "evis-vec-kernels", "alone", plan("alone", (), table))
        llvm("llc", "-filetype=obj", out, "-o", d / "x.o")
        want = {"evis_vec_copy_" + hashlib.sha256(re.search(r'R"pare\((.*?)\)pare"', (PLUGIN / MINE[1]).read_text(), re.S)[1].encode()).hexdigest()[:16]} | {"evis_pixel_" + hashlib.sha256(k["asm"].encode()).hexdigest()[:16] for k in table}
        self.assertEqual({x.split()[-1] for x in run(["nm", d / "x.o"]).stdout.splitlines() if " W " in x}, want)
        raw = d / "x.bin"
        for name, source in [(next(x for x in want if "copy" in x), kernels.copy_text()), *(("evis_pixel_" + hashlib.sha256(k["asm"].encode()).hexdigest()[:16], k["asm"]) for k in table)]:
            run(["objcopy", "-O", "binary", "-j", f".text.{name}", d / "x.o", raw])
            here, proved = instructions(raw.read_bytes()), instructions(elf.assemble("kernel", source)[0])
            self.assertGreater(len(proved[0]), 20)
            self.assertEqual(here, proved, name)


def instructions(code):
    """(what a kernel does, its tables). The proofs read what one assembler makes of the text, and a program has what LLVM makes of it. They fill gaps with
    different instructions, and LLVM swaps the operands of a sum if that saves a byte."""
    order = [i for i in iced.Decoder(64, code) if i.mnemonic != iced.Mnemonic.NOP]
    last = max(k for k, i in enumerate(order) if i.mnemonic == iced.Mnemonic.RET and all(j.code != iced.Code.INVALID for j in order[:k]))
    tables = (order[last].next_ip + 31) // 32 * 32
    number, text, out = {i.ip: k for k, i in enumerate(order)}, iced.Formatter(iced.FormatterSyntax.INTEL), []
    for i in order[:last + 1]:
        if i.op_count and i.op0_kind == iced.OpKind.NEAR_BRANCH64:
            out.append((text.format_mnemonic(i).replace("short", "").strip(), min(k for ip, k in number.items() if ip >= i.near_branch_target)))
            continue
        ops = [text.format_operand(i, k) for k in range(i.op_count)]
        if i.is_ip_rel_memory_operand:
            ops = [f"table+{i.ip_rel_memory_address - tables}" if i.op_kind(k) == iced.OpKind.MEMORY else x for k, x in enumerate(ops)]
        swaps = i.op_count == 3 and re.match(r"vp(add|and|or|xor|min|max|mull|mulh|madd(?!ub))", text.format_mnemonic(i))
        out.append((text.format_mnemonic(i), *ops[:1], *(sorted(ops[1:]) if swaps else ops[1:])))
    return out, code[tables:].rstrip(b"\0")


# -- Planner ------------------------------------------------------------------------------------------------------------------

class Planner(unittest.TestCase):
    def test_four_copies_need_one_proof(self):
        asked = []

        def answer(job):
            asked.append(job)
            return {"name": job[0], "proved": True, "queries": 1, "seconds": 0.0, "why": ""}
        jobs = [("copy", ()), ("elements", ()), ("entrance", ("one", {"name": "a"}, b"\1", False)), ("copy", ()), ("elements", ()), ("entrance", ("two", {"name": "a"}, b"\1", False)),
                ("copy", ()), ("elements", ()), ("entrance", ("one", {"name": "a"}, b"\1", False)), ("copy", ()), ("elements", ()), ("entrance", ("one", {"name": "a"}, b"\2", False))]
        with mock.patch.object(planner, "one_proof", answer), mock.patch.object(planner, "each", lambda task, some, workers, names=(): [task(j) for j in some]):
            said = planner.every_proof(jobs, 2, [str(i) for i in range(len(jobs))])
        self.assertEqual([x["name"] for x in said], [k for k, _ in jobs])
        self.assertEqual([j[0] for j in asked].count("copy"), 1)
        self.assertEqual([j[0] for j in asked].count("elements"), 1)
        self.assertEqual([j[1] for j in asked if j[0] == "entrance"], [jobs[2][1], jobs[5][1], jobs[11][1]])  # different arguments are different questions

    def test_a_library_with_four_copies(self):
        """The same with real loops, all the way through `make`."""
        found = [(c, x, t, codes, enter, m) for c, x, t, codes, enter, m in planner.gather(*ext.surveyed(), lambda x: x["function"] in ext.COPIES)]
        self.assertEqual(len(found), 4)
        asked = []

        def answer(job):
            asked.append(job[0])
            return {"name": job[0], "proved": True, "queries": 1, "seconds": 0.0, "why": ""}
        with mock.patch.object(planner, "gather", lambda *_: found), mock.patch.object(planner, "one_proof", answer), \
                mock.patch.object(planner, "each", lambda task, jobs, workers, names=(): [task(j) for j in jobs] if task is answer else [({"region": "r", "contract": "c"}, None)] * len(jobs)):
            made, evidence, _ = planner.make(None, None, force=0)
        self.assertEqual(sorted(e["function"] for e in made), sorted(ext.COPIES))
        self.assertEqual((asked.count("copy"), asked.count("elements")), (1, 1))
        self.assertTrue(all([p["name"] for p in x["proofs"]] == ["copy", "elements", "entrance"] for x in evidence.values()))

    def test_workers(self):
        for env, jobs, want in (({}, None, 2), ({"EVIS_WORKERS": "5"}, None, 5), ({"PARE_WORKERS": "3"}, None, 3), ({"EVIS_WORKERS": "4", "PARE_WORKERS": "3"}, None, 4), ({"EVIS_WORKERS": "0"}, None, 2), ({"EVIS_WORKERS": "x"}, None, 2), ({"EVIS_WORKERS": "5"}, 1, 1)):
            with self.subTest(f"{env} {jobs}"), mock.patch.dict(os.environ, env), mock.patch.object(proofs, "JOBS", jobs):
                for k in {"EVIS_WORKERS", "PARE_WORKERS", "PARE_JOBS"} - set(env):
                    os.environ.pop(k, None)
                self.assertEqual(proofs.workers(), want)

    def test_parts_of_the_copy_proof(self):
        self.assertEqual((len(proofs.COPY), set(proofs.COPY)), (34, {"cases", "far", *range(32)}))
        self.assertEqual(proofs.COPY[:16], (*range(1, 16), "far"))  # those that take longest come first
        out = fresh("proofs")
        with mock.patch.object(machine, "OUT", out), mock.patch.object(proofs, "COPY", ("cases", 0)), mock.patch.object(proofs, "artifact_cache", None):
            self.assertEqual(proofs.copy_known(), {})
            with mock.patch.object(proofs, "JOBS", 1):
                r = proofs.copy()
            self.assertTrue(r["proved"] and r["queries"] > 0, r)
            self.assertEqual(set(proofs.copy_known()), {"cases", 0})
            files = sorted((out / "proofs").iterdir())
            self.assertEqual(len(files), 2)
            files[0].write_text('{"name": "copy ca')  # as if somebody had been stopped while writing, before files were renamed into place
            self.assertEqual(len(proofs.copy_known()), 1)
            with mock.patch.object(proofs, "copy_part", side_effect=lambda x: {"name": f"copy {x}", "proved": False, "queries": 1, "seconds": 0, "why": "no"}), mock.patch.object(proofs, "JOBS", 1):
                self.assertFalse(proofs.copy()["proved"])

    def test_parts_side_by_side(self):
        """Real processes. They keep what they prove in the directory of this checkout, where it may be already."""
        with mock.patch.object(proofs, "COPY", ("cases", 0)), mock.patch.object(proofs, "copy_known", dict), mock.patch.object(proofs, "JOBS", 2):
            r = proofs.copy()
        self.assertTrue(r["proved"], r)

    def test_files_are_whole(self):
        d = fresh("publish")
        proofs.publish(d / "a/b", "one")
        proofs.publish(d / "a/b", "two")
        self.assertEqual((d / "a/b").read_text(), "two")
        with mock.patch.object(proofs.os, "replace", side_effect=OSError("full")), self.assertRaises(OSError):
            proofs.publish(d / "a/b", "three")
        self.assertEqual([(f.name, f.read_text()) for f in (d / "a").iterdir()], [("b", "two")])  # and nothing beside it

    def test_the_shared_cache(self):
        """`evis_cache` may be there or not. A result counts only if it says that this very thing was proved."""
        kept, out = {}, fresh("shared")
        cache = mock.Mock(get=lambda kind, k: kept.get((kind, json.dumps(k))), put=lambda kind, k, v: kept.__setitem__((kind, json.dumps(k)), v))
        config = mock.Mock(enabled=lambda: True, solver_fingerprint=lambda: "solvers")
        result = mock.Mock(verified=True, details={"queries": 3}, elapsed_ms=1000)
        prove = mock.Mock(return_value=result)
        with mock.patch.object(proofs, "artifact_cache", cache), mock.patch.object(proofs, "evis_cache_config", config):
            with mock.patch.object(machine, "OUT", out / "one"):
                first = proofs.remembered("x", "subject", prove)
            with mock.patch.object(machine, "OUT", out / "two"):  # another worktree
                self.assertEqual(proofs.remembered("x", "subject", prove), first)
                self.assertEqual(prove.call_count, 1)
                proofs.remembered("x", "another subject", prove)
                self.assertEqual(prove.call_count, 2)
            for k in kept:
                kept[k] = {**kept[k], "proved": False}
            with mock.patch.object(machine, "OUT", out / "three"):
                proofs.remembered("x", "subject", prove)
                self.assertEqual(prove.call_count, 3)
            self.assertEqual({k for k, _ in kept}, {"x86-ext"})
        with mock.patch.object(proofs, "artifact_cache", None), mock.patch.object(proofs, "evis_cache_config", None), mock.patch.object(machine, "OUT", out / "four"):
            proofs.remembered("x", "subject", prove)
            self.assertEqual(prove.call_count, 4)
            proofs.remembered("x", "subject", prove)
            self.assertEqual(prove.call_count, 4)

    def test_the_fast_tier(self):
        """`EVIS_TEST_TIER=fast` chooses less, the default is everything, and a word that nobody knows is an error."""
        ask = "import sys; sys.path.insert(0, 'tools'); import test_pare_opt_x86_ext as t; print(t.TIER, len(t.PLANNED), t.PLANNED <= set(t.SHAPES))"
        for env, want in (({}, "full"), ({"EVIS_TEST_TIER": "full"}, "full"), ({"EVIS_TEST_TIER": "fast"}, "fast")):
            with self.subTest(want):
                tier, count, inside = run([sys.executable, "-B", "-c", ask], env, cwd=ROOT).stdout.split()
                self.assertEqual((tier, inside), (want, "True"))
                self.assertEqual(int(count) == len(ext.SHAPES), want == "full")
        self.assertNotEqual(run([sys.executable, "-B", "-c", ask], {"EVIS_TEST_TIER": "quick"}, ok=False, cwd=ROOT).returncode, 0)


def setUpModule():
    machine.quiet()
    WORK.mkdir(parents=True)
    ext.WORK = WORK / "ext"
    ext.WORK.mkdir()


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
