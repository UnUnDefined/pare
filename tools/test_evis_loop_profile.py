#!/usr/bin/env python3
"""How often LLVM believes that a loop runs: loop_profile.evisprof next to the contracts, and what becomes of it.

    python3 /home/micah/work/pare-ood/pare_slot.py --fast-lane -- python3 -B tools/test_evis_loop_profile.py [Class ...]

    Written    a row for every loop that has a contract, at each of the three hooks, with the right numbers
    Unchanged  contracts, digests, code and the analyses of the pipeline are what they are without that file
    Read       `adapters.Loops` and `LoopFacts`: with the file, without it, with a broken one. No proof and no number of turns depends on it
    Kept       answers with costs in them are not kept when the way of counting changes
    Library    warnings, exports, and the same rows under ASan and UBSan
"""
import collections
import dataclasses
import functools
import json
import os
import re
import shutil
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_e2_adapters as e2  # noqa: E402  contracts by hand, and nothing of the user in the environment
import test_evis_vec_plugin as T  # noqa: E402  how `opt` runs with the library
from evis_opt import _context, adapters, arbiter, plan_schema  # noqa: E402
from evis_opt.types import CostVector, LoopFacts, OptCandidate  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_contract import region as regions  # noqa: E402

T.WORK = ROOT / f"target/h5-profile-test/work-{os.getpid()}"
FILE, SCHEMA = "loop_profile.evisprof", "evis.loop_profile.v1"
FLAGS = "calls,undef,float,blocks,function,locs,acyclic=400"
OLD = {"PARE_CONTRACT_CALLS": 1, "PARE_CONTRACT_UNDEF": 1, "PARE_CONTRACT_FLOAT": 1, "PARE_CONTRACT_BLOCKS": 1, "PARE_CONTRACT_FUNCTION": 1, "PARE_CONTRACT_LOCS": 1, "PARE_CONTRACT_ACYCLIC": 400}
KEYS = {"schema", "function", "hook", "header", "header_freq_milli", "backedge_ppm", "exit_ppms", "is_leaf", "has_pgo"}
once = functools.lru_cache(None)
COMPILING = threading.Lock()


# -- modules -----------------------------------------------------------------------------------------------------------------------------

def loop(name, body="", more="", prof="", tail="br i1 %more, label %loop, label %end"):
    """for (i = 0; i != n; ++i) { x = p[i]; body; p[i] = x + 1 }"""
    return f"""
define void @{name}(ptr noalias %p, ptr noalias %q, i64 %n) {prof} {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %end, !prof !1
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %{'on' if more else 'loop'} ]
  %at = getelementptr inbounds i8, ptr %p, i64 %i
  %x = load i8, ptr %at, align 1
  {body}
{more}  %y = add i8 %x, 1
  store i8 %y, ptr %at, align 1
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  {tail}
end:
  ret void
}}
"""


MODULE = """target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
declare void @outside(i8)
declare void @panic() cold noreturn
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare i8 @llvm.umax.i8(i8, i8)
""" + loop("plain") + loop("measured", prof="!prof !0", tail="br i1 %more, label %loop, label %end, !prof !2") + \
    loop("calls", "call void @outside(i8 %x)") + loop("own", "call void @plain(ptr %q, ptr %q, i64 4)") + \
    loop("small_intrinsics", "%z = call i8 @llvm.umax.i8(i8 %x, i8 3)\n  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %q, ptr align 1 %p, i64 16, i1 false)") + \
    loop("copies", "call void @llvm.memcpy.p0.p0.i64(ptr align 1 %q, ptr align 1 %p, i64 %n, i1 false)") + \
    loop("may_panic", "%bad = icmp eq i8 %x, 7\n  br i1 %bad, label %no, label %on", "no:\n  call void @panic()\n  unreachable\non:\n") + """
define i64 @nest(ptr noalias %p, i64 %n, i64 %m) {
entry:
  br label %rows
rows:
  %r = phi i64 [ 0, %entry ], [ %r1, %behind ]
  %s = phi i64 [ 0, %entry ], [ %s2, %behind ]
  br label %cells
cells:
  %c = phi i64 [ 0, %rows ], [ %c1, %cells ]
  %s1 = phi i64 [ %s, %rows ], [ %s2, %cells ]
  %k = add i64 %r, %c
  %at = getelementptr inbounds i64, ptr %p, i64 %k
  %x = load i64, ptr %at, align 8
  %s2 = xor i64 %s1, %x
  %c1 = add nuw i64 %c, 1
  %in = icmp ult i64 %c1, %m
  br i1 %in, label %cells, label %behind
behind:
  %r1 = add nuw i64 %r, 1
  %out = icmp ult i64 %r1, %n
  br i1 %out, label %rows, label %done
done:
  ret i64 %s2
}
define i64 @ways(ptr noalias %p, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %on ], [ %next, %on ], [ %next, %on ]
  %at = getelementptr inbounds i8, ptr %p, i64 %i
  %x = load i8, ptr %at, align 1
  %stop = icmp eq i8 %x, 0
  br i1 %stop, label %zero, label %on
on:
  %next = add nuw i64 %i, 1
  switch i8 %x, label %loop [ i8 1, label %loop
                              i8 2, label %loop
                              i8 3, label %three
                              i8 4, label %three ]
zero:
  ret i64 %i
three:
  ret i64 -1
}
define i64 @no_loop(i64 %x) {
  %y = mul i64 %x, 3
  ret i64 %y
}
define available_externally void @elsewhere(ptr %p, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %at = getelementptr inbounds i8, ptr %p, i64 %i
  store i8 1, ptr %at, align 1
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
end:
  ret void
}
!0 = !{!"function_entry_count", i64 100}
!1 = !{!"branch_weights", i32 2147483647, i32 1}
!2 = !{!"branch_weights", i32 999, i32 1}
"""

RUST = """
#![crate_type = "lib"]
#[no_mangle] pub fn total(xs: &[u32]) -> u64 { xs.iter().map(|&x| x as u64 * 3).sum() }
#[no_mangle] pub fn first(xs: &[u8], c: u8) -> usize { let mut i = 0; while i < xs.len() && xs[i] != c { i += 1 } i }
#[no_mangle] pub fn table(xs: &mut [u8], t: &[u8; 256]) { for x in xs { *x = t[*x as usize] ^ 1 } }
#[no_mangle] pub fn grid(out: &mut [f32], a: &[f32], w: usize) { for (r, row) in out.chunks_exact_mut(w).enumerate() { for (c, x) in row.iter_mut().enumerate() { *x = a[r] * a[c] + 0.5 } } }
#[no_mangle] pub fn words(s: &str) -> Vec<String> { s.split(' ').map(|w| w.to_uppercase()).collect() }
#[no_mangle] pub fn sorted(mut v: Vec<u64>) -> Vec<u64> { v.sort_unstable(); v.dedup(); v }
#[no_mangle] pub fn crc(xs: &[u8]) -> u32 { let mut c = !0u32; for &x in xs { c ^= x as u32; for _ in 0..8 { c = c >> 1 ^ (0xEDB88320 & (c & 1).wrapping_neg()) } } !c }
"""


def source(which):
    with COMPILING:  # two rustc for one file take each other's temporary files away
        return written(which)


@once
def written(which):
    T.WORK.mkdir(parents=True, exist_ok=True)
    if which == "rust":
        (T.WORK / "corpus.rs").write_text(RUST)
        return T.bitcode(T.WORK / "corpus.rs")
    (T.WORK / "module.ll").write_text(MODULE)
    return T.WORK / "module.ll"


Seen = collections.namedtuple("Seen", "folder rows lines err")


def look(which, passes, name, plugin=None, out="EVIS_CONTRACT_OUT", ok=True, args=(), **env):
    """What one run writes: the folder, the rows of the profile, and the lines of all .jsonl"""
    d = T.fresh(name)
    (d / "c").mkdir()
    env = {**({"EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": FLAGS} if out == "EVIS_CONTRACT_OUT" else {}), **env}
    r = T.llvm("opt", f"-load-pass-plugin={plugin or evis()}", f"-passes={passes}", "-disable-output", *args, source(which), env={out: d / "c", **env}, ok=ok)
    rows = [json.loads(x) for x in (d / "c" / FILE).read_text().splitlines()] if (d / "c" / FILE).exists() else []
    return Seen(d / "c", rows, [x for f in sorted((d / "c").glob("*.jsonl")) for x in f.read_bytes().splitlines()], r.stderr)


# name -> (passes, hook that the rows have to name, environment)
HOOKS = {"module": ("evis-contract", "optimizer_early", {}), "function": ("function(evis-contract)", "vectorizer_start", {}), "link": ("evis-contract-module", "full_lto_early", {"EVIS_CONTRACT_HOOK": "full_lto_early"}),
         "pipeline": ("default<O3>", "optimizer_early", {}), "at the end of a link": ("lto<O3>", "vectorizer_start", {})}


@once
def seen(which, how):
    passes, _, env = HOOKS[how]
    return look(which, passes, f"{which}.{how.replace(' ', '_')}", **env)


def loops_of(lines):
    return [c["metadata"] for c in map(json.loads, lines) if c.get("kind") == "loop"]


def at(rows, function, header=None):
    (x,) = [r for r in rows if r["function"] == function and header in (None, r["header"])]
    return x


# -- Written -----------------------------------------------------------------------------------------------------------------------------

class Written(unittest.TestCase):
    def test_a_row_for_every_contract(self):
        """Each loop with a contract has one row with the same function, hook and block, and there are no others"""
        for which in ("module", "rust"):
            for how, (_, hook, _) in HOOKS.items():
                with self.subTest(which, how=how):
                    s = seen(which, how)
                    want = collections.Counter((m["function"], m["hook"], m["header_block"]) for m in loops_of(s.lines))
                    self.assertEqual(collections.Counter((r["function"], r["hook"], r["header"]) for r in s.rows), want)
                    self.assertEqual({h for _, h, _ in want}, {hook})
                    self.assertGreaterEqual(len(want), 5)
                    for r in s.rows:
                        self.assertEqual((set(r), r["schema"]), (KEYS, SCHEMA))
                        self.assertTrue(all(type(r[k]) is int for k in ("header", "header_freq_milli", "backedge_ppm")) and type(r["is_leaf"]) is type(r["has_pgo"]) is bool, r)
                        self.assertTrue(0 <= r["backedge_ppm"] <= 10**6 and all(0 <= x <= 10**6 for x in r["exit_ppms"]))

    def test_numbers(self):
        rows = seen("module", "module").rows
        self.assertEqual({r["function"] for r in rows}, {"plain", "measured", "calls", "own", "small_intrinsics", "copies", "may_panic", "nest", "ways"})
        # Nobody measured: LLVM's 124 of 128. That makes 32 turns, and 32 times as many inside of them.
        x = at(rows, "plain")
        self.assertEqual((x["backedge_ppm"], x["exit_ppms"], x["has_pgo"]), (968750, [31250], False))
        self.assertAlmostEqual(x["header_freq_milli"], 32000, delta=100)
        outer, inner = sorted((r for r in rows if r["function"] == "nest"), key=lambda r: r["header"])
        self.assertAlmostEqual(outer["header_freq_milli"], 32000, delta=100)
        self.assertAlmostEqual(inner["header_freq_milli"] / outer["header_freq_milli"], 32, delta=0.1)
        # Measured: 999 of 1000.
        x = at(rows, "measured")
        self.assertEqual((x["backedge_ppm"], x["exit_ppms"], x["has_pgo"]), (999000, [1000], True))
        self.assertAlmostEqual(x["header_freq_milli"], 10**6, delta=2000)
        # Edges that go to one block are one way back, and a way out each.
        x = at(rows, "ways")
        self.assertEqual(len(x["exit_ppms"]), 3)
        for r in rows:  # whoever comes to the header comes back or leaves
            self.assertAlmostEqual(r["backedge_ppm"] + sum(r["exit_ppms"]), 10**6, delta=5, msg=r)
        # A way out that ends in a panic is one that nobody takes.
        self.assertLessEqual(min(at(rows, "may_panic")["exit_ppms"]), 1)

    def test_leaves(self):
        """What makes a function align its stack for a call: not an intrinsic that becomes an instruction, nor a panic, which has a cold block for itself"""
        said = {r["function"]: r["is_leaf"] for r in seen("module", "module").rows}
        self.assertEqual({f for f, leaf in said.items() if not leaf}, {"calls", "own", "copies"})

    def test_who_is_asked(self):
        """The mode `on_demand` has rows for what it has contracts for. The fast mode, an old environment and no environment have no such file, and whoever is off writes nothing"""
        (T.WORK / "some").mkdir(parents=True, exist_ok=True)
        (T.WORK / "some/filter").write_text("own\nno_loop\n")
        s = look("module", "evis-contract", "asked", EVIS_CONTRACT_MODE="on_demand", EVIS_CONTRACT_FILTER=T.WORK / "some/filter")
        self.assertEqual({r["function"] for r in s.rows}, {"own", "plain"})  # and what it calls
        self.assertEqual({r["function"] for r in s.rows}, {m["function"] for m in loops_of(s.lines)})
        self.assertEqual(look("module", "evis-contract", "fast", EVIS_CONTRACT_MODE="fast").rows, [])
        self.assertEqual(look("module", "evis-contract", "off", EVIS_CONTRACT_MODE="off").rows, [])
        s = look("module", "evis-contract", "old", out="PARE_CONTRACT_OUT", **OLD)
        self.assertEqual((s.rows, bool(s.lines)), ([], True))


# -- Unchanged ---------------------------------------------------------------------------------------------------------------------------

class Unchanged(unittest.TestCase):
    def test_contracts_byte_for_byte(self):
        """The same run with the variables of the old plugin writes no profile. All other files are the same, and so is what is computed from them"""
        for which in ("module", "rust"):
            for how in ("module", "function"):
                with self.subTest(which, how=how):
                    new, old = seen(which, how), look(which, HOOKS[how][0], f"{which}.{how}.without", out="PARE_CONTRACT_OUT", **OLD)
                    self.assertTrue(new.rows and not old.rows)
                    self.assertEqual(new.lines, old.lines)
                    of = lambda folder: [(r.id, r.digest) for r in regions.load(folder)]  # noqa: E731
                    with_it = of(new.folder)
                    self.assertTrue(with_it)
                    self.assertEqual(with_it, of(old.folder))
                    copy = T.fresh(f"{which}.{how}.removed")
                    for f in new.folder.glob("*.jsonl"):
                        shutil.copy(f, copy)
                    self.assertEqual(with_it, of(copy))  # the file next to them is not looked at

    def test_the_code_stays(self):
        text = lambda *more, env=None: re.sub(r"(?m)^; ModuleID.*$", "", T.llvm("opt", *more, "-S", source("rust"), "-o", "-", env=env).stdout)  # noqa: E731
        for passes in ("default<O3>", "lto<O3>"):
            d = T.fresh(f"code.{passes[:3]}")
            with_it = text(f"-load-pass-plugin={evis()}", f"-passes={passes}", env={"EVIS_CONTRACT_OUT": d, "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": FLAGS})
            self.assertTrue((d / FILE).exists())
            self.assertTrue(with_it == text(f"-passes={passes}"), passes)

    def test_no_analysis_of_the_pipeline(self):
        """It builds its own. LLVM would say so if a pass had asked for these two, and what it has in store afterwards would be another thing"""
        for how in ("module", "function", "link"):
            passes, _, env = HOOKS[how]
            err = look("module", passes, f"asks.{how}", args=("-debug-pass-manager",), **env).err
            self.assertIn("Running pass: ", err)
            self.assertNotRegex(err, "BranchProbabilityAnalysis|BlockFrequencyAnalysis")


# -- Read --------------------------------------------------------------------------------------------------------------------------------

def row(function="f", header=1, hook=e2.EARLY, **more):
    return {"schema": SCHEMA, "function": function, "hook": hook, "header": header, "header_freq_milli": 32000, "backedge_ppm": 968750, "exit_ppms": [31250], "is_leaf": True, "has_pgo": False, **more}


class Read(e2.Case):
    NOTHING = (None, None, False, False)

    def of(self, loops, function="f", header=1, hook=e2.EARLY):
        x = loops.facts(function, hook, header, data_exit=False)
        return x.header_freq_milli, x.backedge_ppm, x.is_leaf, x.has_pgo

    def put_rows(self, *rows, name=FILE):
        (self.contracts / name).write_text("".join((x if isinstance(x, str) else json.dumps(x)) + "\n" for x in rows))

    def test_with_and_without(self):
        self.write(e2.reads("f", 1), e2.reads("f", 5), e2.reads("g", 1, hook=e2.LATE))
        self.assertEqual(self.of(adapters.Loops(self.contracts)), self.NOTHING)
        self.assertEqual((self.of(adapters.Loops()), adapters.Loops(self.contracts).profile), (self.NOTHING, {}))
        self.put_rows(row(), row("g", hook=e2.LATE, header_freq_milli=7, is_leaf=False, has_pgo=True))
        loops = adapters.Loops(self.contracts)
        self.assertEqual(self.of(loops), (32000, 968750, True, False))
        self.assertEqual(self.of(loops, "g", hook=e2.LATE), (7, 968750, False, True))
        for where in (("f", 5), ("g", 1), ("h", 1)):  # another loop, another hook, a function without a contract
            self.assertEqual(self.of(loops, *where), self.NOTHING)
        self.assertEqual(LoopFacts(False, 1, 1, False).entry_freq_milli, None)
        self.assertEqual(loops.facts("f", e2.EARLY, 1, data_exit=False).entry_freq_milli, 1000)

    def test_a_broken_file(self):
        """It is about speed and nothing else, so what cannot be read is left out"""
        self.write(*(e2.reads(f, 1) for f in "abcdefghi"))
        self.put_rows("{", "[]", "7", "", row("a", header_freq_milli="9"), row("b", backedge_ppm=1000001), row("c", schema="evis.loop_profile.v2"), {k: x for k, x in row("d").items() if k != "is_leaf"},
                      row("e", header_freq_milli=-1), row("f", header=[1]), row("g", is_leaf=1), row("h"))
        loops = adapters.Loops(self.contracts)
        self.assertEqual({f for f in "abcdefghi" if self.of(loops, f) != self.NOTHING}, {"g", "h"})
        self.assertEqual(self.of(loops, "g")[2], False)
        (self.contracts / FILE).write_bytes(b"\xff\xfe\x00")
        self.assertEqual(adapters.Loops(self.contracts).profile, {})

    def test_two_modules(self):
        """The same function twice is one. If it is not the same nobody knows which one an entry of the plan is about"""
        self.write(e2.reads("f", 1), e2.reads("g", 1))
        self.put_rows(row(), row(), row("g"), row("g", header_freq_milli=1))
        loops = adapters.Loops(self.contracts)
        self.assertEqual((self.of(loops), self.of(loops, "g")), ((32000, 968750, True, False), self.NOTHING))
        self.put_rows(row("g", header_freq_milli=1), row("g"), row("g"), row())  # whatever the order
        self.assertEqual(self.of(adapters.Loops(self.contracts), "g"), self.NOTHING)

    def test_from_the_plugin(self):
        """What the plugin writes is what the arbiter gets, for every loop"""
        s = seen("rust", "module")
        loops = adapters.Loops(s.folder)
        self.assertEqual(set(loops.profile), {(r["function"], r["hook"], r["header"]) for r in s.rows})
        for r in s.rows:
            x = loops.facts(r["function"], r["hook"], r["header"], data_exit=False)
            self.assertEqual((x.header_freq_milli, x.backedge_ppm, x.is_leaf, x.has_pgo), tuple(r[k] for k in ("header_freq_milli", "backedge_ppm", "is_leaf", "has_pgo")))

    def test_the_context_and_its_digest(self):
        """A new profile makes a new context, and the digest that proofs and answers are kept by does not see it"""
        os.environ["EVIS_PLUGIN"] = str(self.plugin())
        for part in ("reduce", "seq"):
            self.put(part, hook=e2.EARLY, functions={"f": e2.IR}, tables={})
        self.write(e2.reads("f", 1))
        ctx = _context.load(self.contracts)
        before = [(str(d), d.of(("f", e2.EARLY, 1))) for d in (_context.depends(ctx, self.survey / part) for part in ("reduce", "seq"))]
        self.put_rows(row())
        new = _context.load(self.contracts)
        self.assertIsNot(ctx, new)
        self.assertEqual((self.of(ctx.loops), self.of(new.loops)), (self.NOTHING, (32000, 968750, True, False)))
        self.assertEqual(before, [(str(d), d.of(("f", e2.EARLY, 1))) for d in (_context.depends(new, self.survey / part) for part in ("reduce", "seq"))])
        self.assertEqual([c["metadata"]["region_id"] for c in ctx.regions], [c["metadata"]["region_id"] for c in new.regions])

    def test_an_answer_from_before(self):
        """Candidates come out of the cache with the facts of the day. `Loops.again` gives them those of this folder, or none"""
        self.write(e2.reads("f", 1))
        self.put_rows(row())
        old = LoopFacts(False, 1, 1, False, max_turns=9, header_freq_milli=5, backedge_ppm=5, has_pgo=True)
        c = OptCandidate("evis_vec", "lanes", "m", "f", "OptimizerEarly", e2.IR, 1, "f#L0", "", {"lanes": 8}, CostVector(8, 1, 8, 8, 16, 100, False), "1" * 64, {}, old)
        got = adapters.Loops(self.contracts).again(c)
        self.assertEqual(got, dataclasses.replace(c, loop=dataclasses.replace(old, header_freq_milli=32000, backedge_ppm=968750, is_leaf=True, has_pgo=False)))
        self.assertEqual(adapters.Loops().again(c).loop, dataclasses.replace(old, header_freq_milli=None, backedge_ppm=None, has_pgo=False))

    def test_it_says_nothing_about_turns(self):
        """Guesses decide between two things in one function. How many turns a loop makes, or has to make, never comes from them"""
        self.write(e2.reads("f", 1), e2.reads("f", 5, most=3))
        plain = [adapters.Loops(self.contracts).facts("f", e2.EARLY, h, data_exit=False).max_turns for h in (1, 5)]
        self.put_rows(row(header_freq_milli=2000, backedge_ppm=500000), row(header=5, header_freq_milli=10**9))
        self.assertEqual([adapters.Loops(self.contracts).facts("f", e2.EARLY, h, data_exit=False).max_turns for h in (1, 5)], plain)
        c = OptCandidate("evis_vec", "lanes", "m", "f", "OptimizerEarly", e2.IR, 1, "f#L0", "", {"lanes": 8}, CostVector(8, 1, 30, 8, 32, 100, False, short_exit_uops=0), "1" * 64, {}, LoopFacts(False, 1, 1, False))
        said = set()
        for freq, back in ((None, None), (1, 0), (2000, 500000), (32000, 968750), (10**9, 999999)):
            for pgo in (False, True):
                (d,) = arbiter.arbitrate([dataclasses.replace(c, loop=dataclasses.replace(c.loop, header_freq_milli=freq, backedge_ppm=back, has_pgo=pgo))]).decisions
                plan, _ = arbiter.make_plan(arbiter.ArbiterResult((d,)), "a" * 64, "b" * 64)
                said.add((d.verdict, d.min_turns, d.gates, d.score, plan_schema.canonical_json(plan)))
        self.assertEqual(len(said), 1)


# -- Kept --------------------------------------------------------------------------------------------------------------------------------

class Kept(e2.Case):
    def test_costs_that_are_out_of_date(self):
        """Some planners answer with whole candidates. If adapters.py or types.py count another way these are asked again. Others only prove, and are not"""
        os.environ["EVIS_NO_PROOF_CACHE"] = ""
        real, asked = _context._hashed, []

        def ask(kind):
            _context.remembered(kind, lambda: "the same contracts and survey", [("f", e2.EARLY, 1)], lambda missing: asked.append(kind) or {n: 1 for n in missing}, cache_missing=True)
            n, asked[:] = len(asked), []
            return n
        kinds = [f"evis-opt-{x}" for x in ("coldexit", "dynout", "walker", "varint", "vec", "seq", "parsers", "hints")]
        self.assertEqual([[ask(k) for k in kinds] for _ in range(2)], [[1] * 8, [0] * 8])
        with mock.patch.object(_context, "_hashed", lambda paths, root=None: "another" if len(paths) == len(_context.AFTERWARDS) else real(paths, root)):
            self.assertEqual([ask(k) for k in kinds], [1] * 4 + [0] * 4)
        self.assertEqual([ask(k) for k in kinds], [0] * 8)
        self.assertLessEqual({"evis_opt/adapters.py", "evis_opt/types.py"}, set(_context.AFTERWARDS))

    def test_the_names_are_those_that_are_used(self):
        """`vec.surveyed_by` and `seq.wave_g` make the names, and `subset_scan` is known by its folder"""
        used = set(re.findall(r'surveyed_by\(ctx, survey, "(\w+)"', (TOOLS / "evis_opt/vec.py").read_text())) | set(re.findall(r'wave_g\(ctx, "(\w+)"', (TOOLS / "evis_opt/seq.py").read_text()))
        self.assertEqual({f"evis-opt-{x}" for x in used - {"subset_scan"}}, _context.KEEPS_COSTS)


# -- Library -----------------------------------------------------------------------------------------------------------------------------

class Library(unittest.TestCase):
    def test_exports(self):
        text = (ROOT / "llvm-plugin/build_evis.sh").read_text()
        self.assertIn("-Wall -Wextra -Werror", text)
        for sanitize in (False, True):  # `evis` fails if there is a warning
            names = [x.split()[-1] for x in T.run(["nm", "-D", "--defined-only", evis(sanitize)]).stdout.splitlines()]
            self.assertEqual([x for x in names if not re.match(r"_?_(asan|ubsan|odr_asan)", x)], ["llvmGetPassPluginInfo"])

    def test_sanitized(self):
        """The same rows and the same contracts, with a library that watches its memory"""
        asan = T.run(["g++", "-print-file-name=libasan.so"]).stdout.strip()
        env = {"LD_PRELOAD": asan, "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
        so = evis(True)
        jobs = [(which, how) for which in ("module", "rust") for how in ("module", "function", "link")]
        got = T.together(*(functools.partial(look, which, HOOKS[how][0], f"asan.{which}.{how}", plugin=so, **env, **HOOKS[how][2]) for which, how in jobs))
        for (which, how), s in zip(jobs, got):
            self.assertNotRegex(s.err, "runtime error|AddressSanitizer")
            self.assertEqual((s.rows, s.lines), (seen(which, how).rows, seen(which, how).lines), (which, how))


if __name__ == "__main__":
    os.environ["PATH"] = f"{Path.home() / '.cargo/bin'}:{os.environ['PATH']}"
    os.environ.setdefault("RUSTUP_TOOLCHAIN", "nightly-2026-08-15")
    unittest.main(verbosity=2)
