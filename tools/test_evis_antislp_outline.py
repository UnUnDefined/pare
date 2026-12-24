#!/usr/bin/env python3
"""Chains of 32-bit products that SLP should not pack, versions of loops that LLVM does not need, and the way behind the gate of a parser as a cold function.

    python3 -B tools/test_evis_antislp_outline.py [-v] [class or test ...]
    EVIS_SEQ_TEST_ASAN=1 python3 -B tools/test_evis_antislp_outline.py        the same with AddressSanitizer and UndefinedBehaviorSanitizer in the plugin

`AntiSlp` and `Versions` load libevis.so into rustc's own `opt`, with the tools of test_evis_hints_plugin.py. `Stub` uses those of test_evis_seq_plugin.py, which links
Engine B with a plan reader of its own. Every program is also run, and has to compute what it computes without the plugin. `Planner` needs the older plugins, which
write the contracts that the planner proves something about.
"""
import ctypes as ct
import functools
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
HOME = ROOT / "target/wf5-test"
HOME.mkdir(parents=True, exist_ok=True)
_run = tempfile.TemporaryDirectory(prefix="run-", dir=HOME)  # several runs may go side by side
os.environ["EVIS_SEQ_TEST_WORK"] = str(Path(_run.name) / "seq")
import test_evis_hints_plugin as h  # noqa: E402
import test_evis_seq_plugin as q  # noqa: E402
from evis_opt import adapters, plan_schema  # noqa: E402
from pare_opt_hints import antislp  # noqa: E402

KIND = "asan" if q.ASAN else "plain"
U64, U32 = ct.c_uint64, ct.c_uint32

SOURCE = r"""
typedef unsigned char u8; typedef unsigned u32; typedef unsigned long u64;
extern void abort(void) __attribute__((noreturn));
static inline u32 rol32(u32 x, int k) { return x << k | x >> (32 - k); }
static inline u64 rol(u64 x, int k) { return x << k | x >> (64 - k); }
#define EACH for (u64 i = 0; i < n; ++i)
#define A 0x85ebca77u
#define B 0x9e3779b1u
#define TURN(v, x) v = rol32(v + (x) * A, 13) * B
#define IN u32 a = s[0], b = s[1], c = s[2], d = s[3];
#define OUT s[0] = a; s[1] = b; s[2] = c; s[3] = d;
/* Four lanes, each a chain around the loop. In the second one every turn also needs them one by one, so SLP has to take them out of the vector again. */
void chain(u32 *restrict s, const u32 *restrict p, u64 n) { IN EACH { TURN(a, p[4 * i]); TURN(b, p[4 * i + 1]); TURN(c, p[4 * i + 2]); TURN(d, p[4 * i + 3]); } OUT }
void chain_moves(u32 *restrict s, const u32 *restrict p, u64 n) { u32 e = s[4]; IN
    EACH { TURN(a, p[4 * i]); TURN(b, p[4 * i + 1]); TURN(c, p[4 * i + 2]); TURN(d, p[4 * i + 3]); e = rol32(e ^ a, 5) + b; e = rol32(e ^ c, 9) + d; } OUT s[4] = e; }
/* Eight lanes that go into one register as they are. */
void chain_wide(u32 *restrict s, const u32 *restrict p, u64 n) { u32 v[8]; for (int j = 0; j < 8; ++j) v[j] = s[j];
    EACH { TURN(v[0], p[8 * i]); TURN(v[1], p[8 * i + 1]); TURN(v[2], p[8 * i + 2]); TURN(v[3], p[8 * i + 3]);
           TURN(v[4], p[8 * i + 4]); TURN(v[5], p[8 * i + 5]); TURN(v[6], p[8 * i + 6]); TURN(v[7], p[8 * i + 7]); } for (int j = 0; j < 8; ++j) s[j] = v[j]; }
/* No loop, a sum of products, and products that are mixed and then only added up: no turn waits for a product of the one before. */
void pixels(u32 *restrict s, const u32 *restrict p) { s[0] = rol32(p[0] * A, 13) * B; s[1] = rol32(p[1] * A, 13) * B; s[2] = rol32(p[2] * A, 13) * B; s[3] = rol32(p[3] * A, 13) * B; }
void filter(u32 *restrict s, const u32 *restrict p, u64 n) { IN
#define TAP(v, j) v += p[4 * i + j] * 77 + p[4 * i + j + 4] * 151 + p[4 * i + j + 8] * 29
    EACH { TAP(a, 0); TAP(b, 1); TAP(c, 2); TAP(d, 3); } OUT }
void sums(u32 *restrict s, const u32 *restrict p, u64 n) { IN
#define SUM(v, j) { u32 x = p[4 * i + j]; x ^= x >> 15; x *= A; x ^= x >> 13; x *= B; v += x; }
    EACH { SUM(a, 0) SUM(b, 1) SUM(c, 2) SUM(d, 3) } OUT }
/* SLP is right about the floating point here, and it can only be left out for all of a function. */
void chain_floats(u32 *restrict s, const u32 *restrict p, u64 n, double *restrict x) { double e = x[0], f = x[1], g = x[2], k = x[3]; IN
    EACH { TURN(a, p[4 * i]); TURN(b, p[4 * i + 1]); TURN(c, p[4 * i + 2]); TURN(d, p[4 * i + 3]);
           e = e * 0.5 + 1.25; f = f * 0.5 + 2.5; g = g * 0.5 + 3.75; k = k * 0.5 + 5.0; } OUT x[0] = e; x[1] = f; x[2] = g; x[3] = k; }
void chain64(u64 *restrict s, const u64 *restrict p, u64 n) { u64 a = s[0], b = s[1], c = s[2], d = s[3];
#define TURN64(v, j) v = rol(v + p[4 * i + j] * 0xd6e8feb86659fd93ul, 31) * 0xa0761d6478bd642ful
    EACH { TURN64(a, 0); TURN64(b, 1); TURN64(c, 2); TURN64(d, 3); } OUT }

/* Three checks in each turn, and LLVM can tell before the loop in which turn each would fail. The divisions keep it to four turns at once, bytes are 32 or more. */
void few(double *restrict o, const double *restrict s, const double *restrict t, u64 n, u64 x, u64 y, u64 z) {
    EACH { if (i >= x) abort(); double v = s[i]; if (i >= y) abort(); double w = t[i]; if (i >= z) abort(); o[i] = (v * w + 1.0) / (w * w + 3.0) / (v * v + 2.0); } }
void many(u8 *restrict o, const u8 *restrict s, const u8 *restrict t, u64 n, u64 x, u64 y, u64 z) {
    EACH { if (i >= x) abort(); u8 v = s[i]; if (i >= y) abort(); u8 w = t[i]; if (i >= z) abort(); o[i] = (u8)((v ^ w) + 3); } }
/* Here LLVM cannot tell, so it makes no vectors without the version. */
void hidden(double *restrict o, const double *restrict s, const double *restrict t, u64 n, u64 x, u64 y, u64 z) {
    EACH { if ((i & z) >= x) abort(); double v = s[i]; if ((i & z) >= y) abort(); o[i] = (v * t[i] + 1.0) / (t[i] * t[i] + 3.0) / (v * v + 2.0); } }
"""
CHAINS = ("chain", "chain_moves")
FINE = ("pixels", "filter", "sums")


@functools.lru_cache(None)
def before(pipeline, cpu="x86-64-v3"):
    """As in test_evis_hints_plugin.py: what goes into that pipeline."""
    c, ll = h.WORK / f"wf5-{cpu}.c", h.WORK / f"wf5-{cpu}.ll"
    c.write_text(SOURCE)
    if not ll.exists():
        h.run(h.clang(), "-O3", f"-march={cpu}", "-w", "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-S", c, "-o", ll)
    if pipeline == "default<O3>":
        return ll
    out = ll.with_suffix(".pre.ll")
    h.run(h.llvm() / "bin/opt", "-passes=lto-pre-link<O3>", "-disable-loop-unrolling", "-vectorize-loops=false", "-vectorize-slp=false", "-S", ll, "-o", out)
    return out


@functools.lru_cache(None)
def native(pipeline, cpu="x86-64-v3"):
    return h.opt(None, before(pipeline, cpu), pipeline, f"wf5-{cpu}-{pipeline[:3]}-native")


def results(lib):
    rng, out = random.Random(9), []
    words = lambda n: h.array(U32, [rng.choice((0, 2**32 - 1, rng.getrandbits(32))) for _ in range(n)])  # noqa: E731
    for n in (0, 1, 2, 3, 7, 8, 33):
        p = words(8 * n + 16)
        for name in ("chain", "chain_wide", "filter", "sums", "pixels", "chain_moves", "chain_floats"):
            s, x = words(8), h.array(ct.c_double, [rng.uniform(-9, 9) for _ in range(4)])
            h.call(lib, name, s, p, *(() if name == "pixels" else (U64(n),)), *((x,) if name == "chain_floats" else ()), result=None)
            out += [bytes(s), bytes(x)]
        s = h.array(U64, [rng.getrandbits(64) for _ in range(4)])
        h.call(lib, "chain64", s, p, U64(n), result=None)
        out.append(bytes(s))
    for n in (0, 1, 3, 4, 5, 8, 31, 64, 200):
        for more in (0, 1, 40):  # no check fails, but the test in front of the loop may
            for name, kind in (("few", ct.c_double), ("many", ct.c_uint8), ("hidden", ct.c_double)):
                a, b = (h.array(kind, [rng.randrange(1, 200) for _ in range(256)]) for _ in range(2))
                o = h.array(kind, [0] * 256)
                last = 255 if name == "hidden" else n + more
                h.call(lib, name, o, a, b, U64(n), U64(n + more), U64(n + more), U64(last), result=None)
                out.append(bytes(o))
    return out


class AntiSlp(unittest.TestCase):
    def out(self, pipeline, name, cpu="x86-64-v3", **env):
        """(IR behind the pipeline, its functions, what the log says about each)"""
        name = f"{self.id().split('.')[-1]}-{pipeline[:3]}-{name}"
        log = h.WORK / f"{name}.jsonl"
        out = h.opt(KIND, before(pipeline, cpu), pipeline, name, EVIS_LOG=log, **env)
        return out, h.functions(out), {r["function"]: r for r in h.lines(log, engine="anti_slp")}

    def same(self, out, pipeline, cpu="x86-64-v3"):
        if cpu == "x86-64-v3":  # v4 may not run here
            self.assertEqual(results(h.library(out)), results(h.library(native(pipeline, cpu))))

    @h.everywhere
    def test_a_chain_around_a_loop(self, p):
        plain = h.functions(native(p))
        out, new, said = self.out(p, "both", EVIS_ANTI_SLP="32,64")
        for f in CHAINS:
            self.assertRegex(plain[f], h.WIDE[32], "SLP does not pack this, so the test says nothing")
            self.assertNotRegex(new[f], h.WIDE[32])
            r = said[f]
            self.assertEqual((r["what"], r["veto_reason"], r["packed_64"], r["loop_carried_32"], r["floats"]), ("without SLP", "32-bit products in a chain around a loop", 0, True, 0), r)
            self.assertGreater(r["packed_32"], 0)
            self.assertLessEqual(r["others"], 8 * r["packed_32"])
        self.assertGreaterEqual(said["chain_moves"]["crossings"], 4)
        self.assertLess(said["chain"]["crossings"], 4)  # as in real programs: everything is loaded and stored side by side
        self.assertEqual(said["chain"]["lanes_32"], 4)
        self.same(out, p)

    @h.everywhere
    def test_what_no_turn_waits_for(self, p):
        """Neither a straight line nor a sum is a chain. There a vector of products is worth what it seems to be."""
        plain, (out, new, said) = h.functions(native(p)), self.out(p, "both", EVIS_ANTI_SLP="32,64")
        for f in FINE:
            self.assertRegex(plain[f], h.WIDE[32], f)
            self.assertEqual(h.body(new[f]), h.body(plain[f]), f)
            self.assertNotIn(f, said)

    @h.everywhere
    def test_floating_point_and_many_lanes(self, p):
        plain, (_, new, said) = h.functions(native(p)), self.out(p, "both", EVIS_ANTI_SLP="32,64")
        for f, why in (("chain_floats", "SLP packs floating point too"), ("chain_wide", "SLP packs many lanes and moves little")):
            self.assertRegex(plain[f], h.WIDE[32], f)
            self.assertEqual(h.body(new[f]), h.body(plain[f]), f)
            self.assertEqual((said[f]["what"], said[f]["veto_reason"], said[f]["loop_carried_32"]), (why, "", True), said[f])
        self.assertGreater(said["chain_floats"]["floats"], 0)
        self.assertEqual(said["chain_wide"]["lanes_32"], 8)

    @h.everywhere
    def test_the_instruction_for_64_bits(self, p):
        """AVX-512DQ multiplies 64 bits in vectors. It does nothing for 32 bits: `vpmulld` stays as slow as it was."""
        for cpu, wide in (("x86-64-v3", True), ("x86-64-v4", False)):
            plain, (out, new, said) = h.functions(native(p, cpu)), self.out(p, cpu, cpu, EVIS_ANTI_SLP="32,64")
            self.assertRegex(plain["chain64"], h.WIDE[64], cpu)
            self.assertEqual(not h.WIDE[64].search(new["chain64"]), wide, cpu)
            self.assertEqual(said.get("chain64", {}).get("veto_reason", ""), "64-bit products without a vector instruction" if wide else "", cpu)
            self.assertRegex(plain["chain"], h.WIDE[32], cpu)
            self.assertNotRegex(new["chain"], h.WIDE[32], cpu)
            self.same(out, p, cpu)

    @h.everywhere
    def test_who_asks_for_32_bits(self, p):
        """`auto` is both widths (evis_common.h). With 64 bits alone, 32 bits take an entry of the plan that names the width."""
        plain = h.functions(native(p))
        for name, env, narrow, wide in (("auto", {"EVIS_ANTI_SLP": "auto"}, True, True), ("64", {"EVIS_ANTI_SLP": "64"}, False, True), ("32", {"EVIS_ANTI_SLP": "32"}, True, False), ("off", {"EVIS_ANTI_SLP": "off"}, False, False)):
            _, new, _ = self.out(p, name, **env)
            self.assertEqual(h.differ(plain, new), {*(CHAINS if narrow else ()), *(("chain64",) if wide else ())}, name)
        other = {"id": "s", "function": "chain", "hook": "vectorizer_start", "ir_sha256": "ab" * 32, "header": -1, "widths": [32], "mode": "suppress_32", "proof": "trial:t"}
        path = h.plan(f"wf5-ask-{p[:3]}", stage3_anti_slp=[other])
        _, new, said = self.out(p, "asked", EVIS_PLAN=path, EVIS_ANTI_SLP="64")  # another function than the plan means, so SLP is tried on a copy
        self.assertEqual((h.differ(plain, new), said["chain"]["entry"]), ({"chain", "chain64"}, ""))

    @h.everywhere
    def test_from_the_log_into_a_plan(self, p):
        """tools/pare_opt_hints/antislp.py entries: the next compiler does the same without a trial."""
        name = f"wf5-log-{p[:3]}"
        log = h.WORK / f"{name}.jsonl"
        first = h.functions(h.opt(KIND, before(p), p, name, EVIS_LOG=log, EVIS_ANTI_SLP="32,64"))
        base, made = h.plan(f"{name}-base"), h.WORK / f"{name}-made.json"
        self.assertEqual(antislp.main(["entries", str(log), "--into", str(base), "-o", str(made)]), 0)
        plan = json.loads(made.read_text())
        self.assertEqual(plan_schema.verify_plan(plan), (True, []))
        self.assertEqual({e["function"]: (e["widths"], e["mode"]) for e in plan["stage3_anti_slp"]}, {**{f: ([32], "suppress_32") for f in CHAINS}, "chain64": ([64], "suppress_64")})
        _, new, said = self.out(p, "planned", EVIS_PLAN=made)
        self.assertEqual({f: h.body(x) for f, x in new.items()}, {f: h.body(x) for f, x in first.items()})
        self.assertEqual({f: r["veto_reason"] for f, r in said.items()}, dict.fromkeys((*CHAINS, "chain64"), "the plan names it"))

    def test_rows_that_make_no_entry(self):
        row = {"schema": "pare.antislp.v1", "function": "f", "ir_sha256": "ab" * 32, "entry": "", "veto_reason": "32-bit products in a chain around a loop", "packed_32": 4, "loop_carried_32": True}
        good, no = antislp.entries([row, dict(row)])  # two units with the same function
        self.assertEqual((len(good), good[0]["widths"], good[0]["id"], no), (1, [32], "slp_0001", {}))
        for more in ({"veto_reason": ""}, {"entry": "slp_7"}, {"veto_reason": "the plan names it"}):
            self.assertEqual(antislp.entries([{**row, **more}]), ([], {}))
        self.assertEqual(antislp.entries([{**row, "ir_sha256": ""}])[0], [])
        self.assertEqual([list(x) for x in antislp.entries([row, {**row, "ir_sha256": "cd" * 32}])], [[], ["f"]])
        self.assertEqual(antislp.seen({"multiplications": 3, "floats": 1, "others": 2}),  # a line of the older plugin
                         {"packed_64": 3, "packed_32": 0, "loop_carried_32": False, "floats": 1, "others": 2, "crossings": 0, "veto_reason": ""})


class Versions(unittest.TestCase):
    """A second version of a loop is made for vectors. Where LLVM makes them anyway it has to save checks in the turns that are left over, or it is not made."""

    def entries(self, p):
        name = f"wf5-survey-{p[:3]}"
        where = h.WORK / name
        h.opt(KIND, before(p), p, f"{name}-out", EVIS_SURVEY=where)
        records, out = {r["function"]: r for f in (where / "hints").glob("record-*.jsonl") for r in h.lines(f)}, []
        op = h.op
        for f in ("few", "many", "hidden"):
            r = records[f]
            ways = [w for w in h.ways_out(r) if r["blocks"][w["block"]]["loop"] >= 0]
            home = h.loop_of(r, ways[0]["block"])
            size = len(next(x["blocks"] for x in r["loops"] if x["header"] == home["header"]))
            # 4 <= n, and n <= x, y and z: then i < x, y, z in every turn. i & z <= i.
            guard = [op("const", 64, v="4"), op("arg", 64, at=3), op("ule", 1, a=[0, 1]), op("arg", 64, at=4), op("ule", 1, a=[1, 3]), op("and", 1, a=[2, 4]),
                     op("arg", 64, at=5), op("ule", 1, a=[1, 6]), op("and", 1, a=[5, 7])]
            if f != "hidden":
                guard += [op("arg", 64, at=6), op("ule", 1, a=[1, 9]), op("and", 1, a=[8, 10])]
            self.assertEqual(len(ways), 2 if f == "hidden" else 3, f)
            hint = {"id": f"{f}#version", "kind": "version", "block": home["header"], "tests": f"loop of {size}", "ways": ways, "guard": guard, "first": 2, "loop": home, "requires": ["guard"]}
            out.append({"id": f"hint_{f}", "module": r["module"], "function": f, "hook": r["hook"], "ir_sha256": r["fingerprint"], "blocks": len(r["blocks"]), "hints": [hint], "proof": "bitwuzla+z3:by hand"})
        return out

    @h.everywhere
    def test_only_where_it_can_pay(self, p):
        plain = h.functions(native(p))
        for f in ("few", "many"):
            self.assertRegex(plain[f], r"<\d+ x (double|i8)>", f"LLVM does not vectorize {f} by itself")
        self.assertNotRegex(plain["hidden"], r"<\d+ x double>")
        name = f"wf5-versions-{p[:3]}"
        log = h.WORK / f"{name}.jsonl"
        out = h.opt(KIND, before(p), p, name, EVIS_PLAN=h.plan(name + "-plan", stage1_hints=self.entries(p)), EVIS_LOG=log)
        said = {k: v for r in h.lines(log, engine="hints") for k, v in r["hints"]}
        self.assertEqual(said, {"few#version": "LLVM vectorizes the loop as it is", "many#version": "applied", "hidden#version": "applied"})
        new = h.functions(out)
        self.assertEqual(h.body(new["few"]), h.body(plain["few"]))  # nothing is left of the trial
        self.assertRegex(new["hidden"], r"<4 x double>")
        self.assertEqual(results(h.library(out)), results(h.library(native(p))))


# -- the way behind the gate ---------------------------------------------------------------------------------------------------

QUOTED = r"""{ let (mut i, mut st, mut t) = (0, *s & 1, 0u64);
    while i < n { let b = *p.add(i); if st == 0 { if b == b'"' { st = 1; t += 1; } else if b == b';' { break } } else if b == b'"' { st = 0; } else if b == b'\n' { t += 100; } i += 1; }
    *s = st; *tags = t; i }"""
SEVERAL = r"let mut w = 0; while w < n { if *p.add(w) == 0 { break } w += 1; } "
COMMAS = r"for i in 0..n { let b = *p.add(i); if b == b'\x22' { q = !q; } else if b == b',' && !q { c += 1; } }"
PARSERS_RS = rf"""
type P = *const u8;
#[no_mangle] pub unsafe extern "C" fn quoted(p: P, n: usize, s: *mut u32, tags: *mut u64) -> usize {QUOTED}
#[no_mangle] pub unsafe extern "C" fn several(p: P, n: usize, s: *mut u32, tags: *mut u64) -> usize {{ {SEVERAL} let i = {QUOTED}; *tags ^= (w as u64) << 32; i }}
#[no_mangle] pub unsafe extern "C" fn copy_until(p: P, n: usize, out: *mut u8) -> usize {{ let mut i = 0; while i < n {{ let b = *p.add(i); if b == b'"' || b == b'\\' {{ break }} *out.add(i) = b; i += 1; }} i }}
#[no_mangle] pub unsafe extern "C" fn beside_float(p: P, n: usize, out: *mut u8, x: f64) -> f64 {{ let mut i = 0; while i < n {{ let b = *p.add(i); if b == b'"' || b == b'\\' {{ break }} *out.add(i) = b; i += 1; }} x * 3.0 + i as f64 }}
#[no_mangle] pub unsafe extern "C" fn commas(p: P, n: usize, s: *mut u8) -> u64 {{ let (mut q, mut c) = (*s & 1 != 0, 0u64); {COMMAS} *s = q as u8; c }}
#[no_mangle] pub unsafe extern "C" fn commas_several(p: P, n: usize, s: *mut u8) -> u64 {{ {SEVERAL} let (mut q, mut c) = (*s & 1 != 0, 0u64); {COMMAS} *s = q as u8; c ^ (w as u64) << 32 }}
"""
RUNS = ("quoted", "several", "copy_until", "beside_float")
BITS = ("commas", "commas_several")
STUB = {**{f: f"{f}.evis.parser_run" for f in RUNS}, **{f: f"{f}.evis.parser_bits" for f in BITS}}
SAVED = {"rbx", "rbp", "r12", "r13", "r14", "r15"}
VECTOR = re.compile(r"\bymm\d|\bvpshufb\b|\bv?pclmul")


def assembly(so):
    """{function: its instructions}"""
    text = subprocess.run(["objdump", "-d", "--no-show-raw-insn", "-M", "intel", str(so)], capture_output=True, text=True, check=True).stdout
    return {m[1]: [x.split("\t", 1)[1].strip() for x in m[2].splitlines() if "\t" in x] for m in re.finditer(r"^[0-9a-f]+ <([^>]+)>:\n(.*?)(?=\n\n|\Z)", text, re.M | re.S)}


def saves(code):
    """Registers of the caller that a function puts on the stack and takes back. `push` alone may be an argument of a call."""
    return {m[1] for x in code if (m := re.fullmatch(r"pop +(\w+)", x))} & SAVED


def first_saves(code):
    """Registers that every caller of the function pays for: saved up to the first branch, or right behind it."""
    first = next(i for i, x in enumerate(code) if x.startswith(("j", "ret")))
    return sum(x.startswith("push") for x in code[:first + 7])


def attributes(ir, name):
    """(the line of the definition, the attributes of its group)"""
    line = re.search(rf"^define [^\n]*@{re.escape(name)}\([^\n]*", ir, re.M)[0]
    return line, re.search(rf"^attributes #{re.search(r' #(\d+)', line)[1]} = {{ (.*) }}$", ir, re.M)[1]


class Stub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = d = q.folder("stub")
        cls.source = q.raw(d, "parsers", PARSERS_RS)
        cls.plain, _, cls.plain_ir = q.built(d, cls.source, "plain", env={"E1_DUMP": d / "early.ll"})
        cls.early = (d / "early.ll").read_text()
        cls.so, cls.said, cls.ir = q.built(d, cls.source, "stubs", cls.entries(cls.found(), cls.early))

    @classmethod
    def found(cls, name="s", **more):
        return q.surveyed(cls.d, cls.source, name, **more)["functions"]

    @staticmethod
    def entries(found, early, functions=(*RUNS, *BITS), **more):
        out = []
        for f in functions:
            if f in RUNS:
                loops = found[f]["loops"]
                if f in ("several", "quoted"):  # only the loop of the parser asks for a state
                    loops = [c for c in loops if c["asks"]]
                out += q.runs(f, loops, most=2 if f in ("several", "quoted") else 1, **more)
                continue
            names = list(dict.fromkeys(re.findall(r"^([\w.-]+):", "entry:\n" + q.body(early, f).split("\n", 1)[1], re.M)))
            at, phis = next((b, x) for b, x in q.blocks(q.body(early, f)).items() if any("= phi i1 " in y or "= phi i8 " in y for y in x) and any(b in y for y in x[-1:]) or sum(" = phi " in y for y in x) >= 3)
            phis = [y for y in phis if " = phi " in y]
            state = next(i for i, y in enumerate(phis) if re.search(r"= phi i[18] ", y))
            real = [n for n in names if n in q.blocks(q.body(early, f))]
            out.append({"function": f, "kind": "seq_parser_bits", "header": real.index(at), "loads": [0], "layers": 1, "states": "0;1", "codes": "0,1", "phis": str(state), **({"outline": True} if f == "commas" else {}), **more})
        return out

    def only_lowered(self, name, entries):
        """The IR right behind the rewrite, with no other pass after it."""
        plan = self.d / f"{name}.plan"
        plan.write_text(json.dumps(entries))
        q.opt(self.d / "early.ll", self.d / f"{name}.ir.ll", "e1-lower", env={"E1_PLAN": plan, "E1_LOG": self.d / f"{name}.ir.log"})
        return (self.d / f"{name}.ir.ll").read_text()

    def test_1_all_are_lowered(self):
        self.assertEqual({v for v in self.said.values()}, {("lowered", "")}, self.said)
        self.assertEqual(len(self.said), 8)  # two states each for `quoted` and `several`

    def test_2_one_call_and_nothing_else(self):
        """Everything behind the gate is in the stub, also the search, which is in line there."""
        ir = self.only_lowered("calls", self.entries(self.found("again"), self.early))
        for f, stub in STUB.items():
            with self.subTest(f):
                text = q.body(ir, f)
                if f == "quoted":  # the only loop of its function, and it goes on behind a run: a call for each run would cost more than it saves
                    self.assertNotIn("@" + stub, ir)
                    self.assertIn("inteldialect", text)
                    continue
                self.assertEqual(len(re.findall(rf"call [^\n]*@{re.escape(stub)}\(", text)), 1)
                for word in ("inteldialect", "@evis_seq_", "pclmulqdq", "<32 x i8>", "evis.scan", "evis.dry"):
                    self.assertNotIn(word, text)
                inside = q.body(ir, stub)
                self.assertNotIn("@evis_seq_", inside)
                self.assertRegex(inside, "inteldialect|pclmulqdq")

    def test_3_what_the_stub_is(self):
        for f, stub in STUB.items():
            if f == "quoted":
                continue
            with self.subTest(f):
                line, group = attributes(self.ir, stub)
                self.assertRegex(line, r"^define internal ")
                self.assertRegex(line, r" align 64\b")
                for word in ("cold", "noinline", "nounwind", '"evis-outlined"'):
                    self.assertRegex(group, rf"(^| ){word}( |$)")
                # preserve_most says nothing about vector registers, so it cannot be used where one is needed behind the call.
                self.assertEqual("preserve_mostcc" in line, f != "beside_float", line)
                call = re.search(rf"call [^\n]*@{re.escape(stub)}\(", q.body(self.ir, f))[0]
                self.assertEqual("preserve_mostcc" in call, f != "beside_float", call)

    def test_4_the_caller_in_machine_code(self):
        """It has none of the vector code and one call. A search saves no register more than without the plugin. The other loops carry more values than there are
        registers left beside a call, so LLVM saves some, but not before the first turns are over if the function has only this loop."""
        old, new = assembly(self.plain), assembly(self.so)
        for f, stub in STUB.items():
            if f == "quoted":
                continue
            with self.subTest(f):
                if f == "copy_until":
                    self.assertLessEqual(len(saves(new[f])), len(saves(old[f])), (saves(new[f]), saves(old[f])))
                if f not in ("several", "commas_several"):
                    self.assertEqual([first_saves(x[f]) for x in (old, new)], [0, 0])
                self.assertEqual([x for x in new[f] if VECTOR.search(x)], [])
                self.assertTrue(any(VECTOR.search(x) for x in new[stub]))
                self.assertEqual(sum(x.startswith("call") and stub in x for x in new[f]), 1)

    def test_5_copies_in_front_of_a_search(self):
        """Four, since each takes a place in the branch predictor and a search comes to the gate once. A loop that goes on keeps eight and eight."""
        copies = lambda ir, f: sum(bool(re.search(r"\.peel\d*$", b)) and any(" = phi " in x or "icmp" in x for x in y) for b, y in q.blocks(q.body(ir, f)).items())  # noqa: E731
        found = self.found("copies")
        full = self.only_lowered("peel8", self.entries(found, self.early, RUNS))
        two = self.only_lowered("peel2", self.entries(found, self.early, RUNS, peel=2, again=2))
        loop = {f: len([b for b in q.blocks(q.body(two, f)) if ".peel" in b]) for f in RUNS}
        for f, most in (("copy_until", 4), ("beside_float", 4)):
            self.assertEqual(len([b for b in q.blocks(q.body(full, f)) if ".peel" in b]), most // 2 * loop[f], f)
        for f in ("quoted", "several"):
            self.assertEqual(len([b for b in q.blocks(q.body(full, f)) if ".peel" in b]), 4 * loop[f], f)
        self.assertGreater(copies(full, "copy_until"), 0)

    def test_6_same_results(self):
        self.compare(self.plain, self.so, q.LENGTHS)

    def compare(self, plain, so, lengths):
        same, rng = q.Same(plain, so), random.Random(21)
        src, dst = same.src, same.dst
        for f in ("quoted", "copy_until"):
            q.compare_parser(same, f, rng, lengths)
        for n in lengths:
            for text in (*q.texts(rng, n), *q.texts(rng, n, b"abc,;\n", b'"')):
                at = q.spots(src, n, rng.randrange(4))
                same.call("several", (at, n, dst.lo, dst.lo + 8), (at, text), (dst.lo, bytes([rng.randrange(2), 0, 0, 0])))
                for f in BITS:
                    same.call(f, (at, n, dst.lo), (at, text), (dst.lo, bytes([rng.randrange(2)])))
                got = []
                for lib in same.libs:
                    ct.memset(dst.lo, 0xA5, dst.size)
                    ct.memmove(at, text, n)
                    lib.beside_float.restype, lib.beside_float.argtypes = ct.c_double, [ct.c_void_p, U64, ct.c_void_p, ct.c_double]
                    got.append((lib.beside_float(at, n, dst.hi - n, 1.5 + n), ct.string_at(dst.lo, dst.size)))
                self.assertEqual(got[0], got[1])

    def test_7_other_ways_to_get_there(self):
        """The last step of fat LTO, a processor with less, few copies and short runs, and `outline` for a loop that would stay in line."""
        found, early = self.found("ways"), self.early
        for name, entries, more in (
                ("short", self.entries(found, early, min=1, long=1, peel=1, again=1), {}),
                ("asked", self.entries(found, early, outline=True), {}),
                ("front", self.entries(found, early, RUNS, gate="preheader"), {}),
                ("v3", self.entries(self.found("v3", cpu="x86-64-v3"), early, RUNS), {"cpu": "x86-64-v3"})):
            with self.subTest(name):
                plain = self.plain if not more else q.built(self.d, self.source, f"{name}-plain", **more)[0]
                so, said, ir = q.built(self.d, self.source, name, entries, **more)
                self.assertEqual({v[0] for v in said.values()}, {"lowered"}, said)
                self.assertEqual("@quoted.evis.parser_run" in ir, name == "asked")
                self.compare(plain, so, q.LENGTHS[::5])
        found = self.found("lto", lto="whole")
        plain = q.built(self.d, self.source, "lto-plain", lto="whole")[0]
        so, said, ir = q.built(self.d, self.source, "lto", self.entries(found, early, RUNS), lto="whole")
        self.assertEqual({v[0] for v in said.values()}, {"lowered"}, said)
        for f in ("several", "copy_until", "beside_float"):
            self.assertRegex(ir, rf"(?m)^define internal [^\n]*@{f}\.evis\.parser_run\(")
        self.compare(plain, so, q.LENGTHS[::5])


# -- the planners --------------------------------------------------------------------------------------------------------------

def sealed(path, entries, evidence):
    """A plan in the format of the older planners."""
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()  # noqa: E731
    entries = [{**e, "digest": sha("".join(sorted(f"{k}={v}\n" for k, v in e.items() if k != "digest")))} for e in entries]
    path.write_text(json.dumps({"version": 1, "kernels": "k", "digest": sha("k\n" + "".join(e["digest"] + "\n" for e in entries)), "entries": entries}))
    path.with_suffix(".proofs.json").write_text(json.dumps(evidence))
    return path


class In(adapters.Loops):
    """Every loop is in a function with so many of them."""

    def __init__(self, count):
        super().__init__()
        self.loops = count

    def facts(self, function, hook, header, data_exit, **more):
        return adapters.LoopFacts(data_dependent_exit=data_exit, depth=1, function_loops=self.loops, llvm_vectorized=False, **more)


class Planner(unittest.TestCase):
    BASE = {"function": "f", "ir": "ab" * 32, "region": "f#1", "header": 1, "loads": "1:0", "proof": "p", "peel": 8, "again": 8, "min": 16, "alone": 48, "long": 16, "fold": 1}
    RUN = {**BASE, "kind": "run", "class": "eq2", "tables": "22" * 16 + "," + "5c" * 16, "set": "ff" * 32, "ways": "1"}
    BIT = {**BASE, "kind": "bits", "phis": "1", "layers": 1, "codes": "0,1", "states": "0;1", "min": 64}

    def test_the_price_of_a_stub(self):
        with tempfile.TemporaryDirectory(dir=HOME) as d:
            for e in (self.RUN, self.BIT):
                for loops, asked, apart in ((1, False, False), (1, True, True), (2, False, True)):
                    path = sealed(Path(d) / "parsers.json", [{**e, **({"outline": 1} if asked else {})}], {"p": {"marks": {"a": "22"}}})
                    c, = adapters.from_parsers(path, In(loops))
                    self.assertEqual((c.cost.outlined, c.params.get("outline")), (apart, True if apart else None), (e["kind"], loops, asked))
                    self.assertEqual(c.cost.code_size_bytes == 24, apart)
                    self.assertEqual(c.cost.peel_turns, 8)  # what the arbiter asks for. The plugin takes four for a search

    def test_vectors_of_whole_turns(self):
        e = {"function": "f", "ir": "ab" * 32, "region": "f#1", "header": 1, "kind": "lanes", "lanes": 8, "turn": "cd" * 32, "proof": "p"}
        with tempfile.TemporaryDirectory(dir=HOME) as d:
            path = sealed(Path(d) / "ext.json", [e], {"entries": {"p": {"steps": 10.0, "cost": 2.0}}})
            self.assertEqual([adapters.from_x86_ext(path, In(n))[0].cost.outlined for n in (1, 2)], [False, True])

    def test_what_the_planner_says_about_real_loops(self):
        """Contracts, proofs, and the older plugin, which has to accept the entries: a digest over text stands in each."""
        import test_pare_opt_parsers as old
        from pare_opt_parsers import state_skip
        old.WORK = Path(_run.name) / "parsers"
        b = old.built()
        runs = {}
        for e in b["runs"]:
            runs.setdefault(e["function"], set()).add(e.get("outline"))
        self.assertEqual({f: v for f, v in runs.items() if f in old.RUNS},
                         {"copy_until": {1}, "push_until": {1}, "five_states": {None}, "dfa_copy": {None}, "dfa_skip": {None}})  # a search, and what goes on behind a run
        self.assertEqual({e["function"]: e.get("outline") for e in b["bits"] if e["function"] in old.BITS}, dict.fromkeys(old.BITS))  # one loop each
        self.assertEqual({w for f in (*old.RUNS, *old.BITS) for w, _ in b["said"][f]}, {"lowered"})
        self.assertEqual(state_skip.outline({"a": 1}, 1), {"a": 1})
        self.assertEqual([state_skip.outline({}, *x) for x in ((2, True), (1, False), (3, False))], [{"outline": 1}] * 3)

    def test_loops_of_a_function(self):
        from pare_opt_parsers import state_skip
        loop = lambda f, hook, at: {"kind": "loop", "metadata": {"function": f, "hook": hook, "header_block": at}}  # noqa: E731
        n = state_skip.loops_of([loop("f", "optimizer_early", 1), loop("f", "optimizer_early", 1), loop("f", "vectorizer_start", 1), loop("f", "vectorizer_start", 4), loop("g", None, 2),
                                 {"kind": "acyclic_function", "metadata": {"function": "h"}}])
        self.assertEqual([n["f", "optimizer_early"], n["f", "vectorizer_start"], n["f"], n["g", "optimizer_early"], n["g"], n["h"]], [1, 2, 2, 1, 1, 0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
