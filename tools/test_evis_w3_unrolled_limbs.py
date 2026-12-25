#!/usr/bin/env python3
"""Rows of big numbers that a compiler has unrolled, 3 to 8 limbs: from C and Rust sources through the production planner, both solvers and the real libevis.so.

    python3 -B tools/evis_slot.py --slots 2 -- env EVIS_BUILD_JOBS=2 /home/micah/envs/simd-bridge/bin/python3 -B tools/test_evis_w3_unrolled_limbs.py -v

    Kernels     every text of inline assembly on disassembled bytes, and compiled functions as a whole
    Mutants     wrong flags, lost carries, wrong limbs, areas that overlap, surveys that lie
    Rows        what the plugin finds in C and Rust, in 128 bits and with compared carries, the proof of it, and old against new code on edge cases
    Refused     functions that look like a row and are none, poison, undef, memory that has changed
    Price       the cost table of adapters.py against counted instructions
    Production  bin/evis and bin/evis-cc: plan, record of refusals, a warm cache, and what becomes of rows that nobody looks at
    Sanitizer   the plugin with ASan and UBSan gives the same bitcode
"""
import collections
import concurrent.futures
import contextlib
import copy
import ctypes
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import z3 as z  # noqa: E402
from evis_opt import _context, adapters, arbiter, plan_schema, seq  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86 import kernels, limbs, limbs_unrolled as unrolled, limbs_unrolled_proofs as proofs, planner  # noqa: E402
from pare_opt_x86.proofs import LLVM  # noqa: E402
from pare_x86_core import inductive as I, model_check, solver, x86sem as X  # noqa: E402
from pare_x86_core.solver import bv, extract  # noqa: E402

WORK = ROOT / "target/w3-unrolled-limbs-test" / ("-".join(x for x in sys.argv[1:] if x[:1].isupper()) or "all")  # its classes can run at the same time
CLANG = Path(os.environ.get("EVIS_CLANG") or Path.home() / ".cache/pare-clang/clang-23.1.0/bin") / "clang"
WIDTHS, MASK = unrolled.SUPPORTED_WIDTHS, unrolled.MASK64
JOBS = int(os.environ.get("EVIS_BUILD_JOBS", "2"))
FLAGS = "calls,undef,float,blocks,function,locs,acyclic=400"  # what evis asks for in production
MAC, SUB = ("mac", "mac128", "macb"), ("sbbc", "sbbb", "sbb128", "sbbm")

C_HEAD = r"""#include <stdint.h>
typedef uint64_t u64; typedef unsigned __int128 u128;
/* mbedtls, bn_mul.h */
#define CORE { u128 r = *(s++) * (u128)b; u64 r0 = (u64)r, r1 = (u64)(r >> 64); r0 += c; r1 += (r0 < c); r0 += *d; r1 += (r0 < *d); c = r1; *(d++) = r0; }
static inline u64 mac(u64 *lo, u64 acc, u64 x, u64 y, u64 c) { u128 r = (u128)x * y; u64 r0 = (u64)r, r1 = (u64)(r >> 64); r0 += c; r1 += (r0 < c); r0 += acc; r1 += (r0 < acc); *lo = r0; return r1; }
static inline u64 mac128(u64 *lo, u64 acc, u64 x, u64 y, u64 c) { u128 r = (u128)x * y + acc + c; *lo = (u64)r; return (u64)(r >> 64); }
static inline u64 macb(u64 *lo, u64 acc, u64 x, u64 y, u64 c) { u128 r = (u128)x * y; u64 r0, r1; r1 = (u64)(r >> 64) + __builtin_add_overflow((u64)r, c, &r0); r1 += __builtin_add_overflow(r0, acc, &r0); *lo = r0; return r1; }
/* mbedtls_mpi_core_sub */
static inline u64 sbbc(u64 *lo, u64 a, u64 b, u64 c) { u64 z = a < c, t = a - c; c = (t < b) + z; *lo = t - b; return c; }
static inline u64 sbbb(u64 *lo, u64 a, u64 b, u64 c) { u64 t; u64 x = __builtin_sub_overflow(a, b, &t); u64 y = __builtin_sub_overflow(t, c, lo); return x | y; }
static inline u64 sbb128(u64 *lo, u64 a, u64 b, u64 c) { u128 r = (u128)a - b - c; *lo = (u64)r; return (u64)(r >> 64) & 1; }
static inline u64 sbbm(u64 *lo, u64 a, u64 b, u64 c) { u128 r = (u128)a - ((u128)b + (c >> 63)); *lo = (u64)r; return (u64)(r >> 64); }
"""


def c_width(n):
    turns = f"_Pragma(\"GCC unroll 8\") for (int %s = 0; %s < {n}; %s++) "
    out = f"u64 row_c_{n}(u64 *restrict d, const u64 *restrict s, u64 b) {{ u64 c = 0; {'CORE ' * n} return c; }}\n"
    out += f"u64 rowin_c_{n}(u64 *d, const u64 *s, u64 b, u64 c) {{ {'CORE ' * n} return c; }}\n"  # these two may overlap
    for k in MAC:
        out += (f"void mul_{k}_{n}(u64 *restrict out, const u64 *restrict a, const u64 *restrict b) {{ u64 t[{2 * n}] = {{0}};\n  {turns % ('i', 'i', 'i')} {{ u64 c = 0;\n"
                f"    {turns % ('j', 'j', 'j')} c = {k}(&t[i + j], t[i + j], a[j], b[i], c);\n    t[i + {n}] = c; }}\n  for (int i = 0; i < {2 * n}; i++) out[i] = t[i]; }}\n")
        out += f"u64 line_{k}_{n}(u64 *restrict out, const u64 *restrict x, const u64 *restrict a, u64 m, u64 c) {{ {turns % ('i', 'i', 'i')} c = {k}(&out[i], x[i], a[i], m, c); return c; }}\n"
    for k in SUB:
        out += f"u64 sub_{k}_{n}(u64 *restrict x, const u64 *restrict a, const u64 *restrict b) {{ u64 c = 0; {turns % ('i', 'i', 'i')} c = {k}(&x[i], a[i], b[i], c); return c; }}\n"
    return out


# Each has one mistake in the third of four limbs. A row in them has at most two limbs, or it is no row at all.
C_BAD = r"""
#define ROW4(one, bad) u64 c = 0; one(0) one(1) bad(2) one(3) return c;
#define GOOD(i) { u128 r = (u128)s[i] * b; u64 r0 = (u64)r, r1 = (u64)(r >> 64); r0 += c; r1 += (r0 < c); r0 += x[i]; r1 += (r0 < x[i]); c = r1; d[i] = r0; }
#define LOST(i) { u128 r = (u128)s[i] * b; u64 r0 = (u64)r, r1 = (u64)(r >> 64); r0 += c; r0 += x[i]; r1 += (r0 < x[i]); c = r1; d[i] = r0; }
#define LE(i) { u128 r = (u128)s[i] * b; u64 r0 = (u64)r, r1 = (u64)(r >> 64); r0 += c; r1 += (r0 <= c); r0 += x[i]; r1 += (r0 < x[i]); c = r1; d[i] = r0; }
#define OTHER(i) { u128 r = (u128)s[i] * b; u64 r0 = (u64)r, r1 = (u64)(r >> 64); r0 += c; r1 += (r0 < c); r0 += x[i]; r1 += (r0 < s[i]); c = r1; d[i] = r0; }
#define TWICE(i) { u128 r = (u128)s[i] * s[i]; u64 r0 = (u64)r, r1 = (u64)(r >> 64); r0 += c; r1 += (r0 < c); r0 += x[i]; r1 += (r0 < x[i]); c = r1; d[i] = r0; }
#define ARGS u64 *restrict d, const u64 *restrict x, const u64 *restrict s, u64 b
u64 bad_lost_4(ARGS) { ROW4(GOOD, LOST) }
u64 bad_le_4(ARGS) { ROW4(GOOD, LE) }
u64 bad_other_4(ARGS) { ROW4(GOOD, OTHER) }
u64 bad_twice_4(ARGS) { ROW4(GOOD, TWICE) }
#define SGOOD(i) { u64 a = x[i], z = a < c, t = a - c; c = (t < s[i]) + z; d[i] = t - s[i]; }
#define SAND(i) { u64 a = x[i], z = a < c, t = a - c; c = (t < s[i]) & z; d[i] = t - s[i]; }
#define SLOST(i) { u64 a = x[i], t = a - c; c = (t < s[i]); d[i] = t - s[i]; }
u64 bad_and_4(ARGS) { ROW4(SGOOD, SAND) }
u64 bad_borrow_4(ARGS) { ROW4(SGOOD, SLOST) }
/* a[] is read in front of the loop, and written in it. Reading it once more at the row gives something else. */
u64 stale_4(u64 *y, u64 *a, const u64 *restrict b, u64 n) {
  u64 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], c = 0;
  for (u64 i = 0; i < n; i++) { u64 m = b[i]; c = 0;
    c = mac128(&y[0], y[0], a0, m, c); c = mac128(&y[1], y[1], a1, m, c); c = mac128(&y[2], y[2], a2, m, c); c = mac128(&y[3], y[3], a3, m, c);
    a[i & 3] = c; }
  return c; }
/* the same without the last line: whether it is right depends on where y and a are */
u64 inloop_4(u64 *y, const u64 *a, const u64 *restrict b, u64 n) {
  u64 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], c = 0;
  for (u64 i = 0; i < n; i++) { u64 m = b[i]; c = 0;
    c = mac128(&y[0], y[0], a0, m, c); c = mac128(&y[1], y[1], a1, m, c); c = mac128(&y[2], y[2], a2, m, c); c = mac128(&y[3], y[3], a3, m, c); }
  return c; }
"""

RUST_HEAD = r"""
#[inline(always)] fn mac(acc: u64, a: u64, b: u64, c: u64) -> (u64, u64) { let t = acc as u128 + a as u128 * b as u128 + c as u128; (t as u64, (t >> 64) as u64) }
#[inline(always)] fn mac64(acc: u64, a: u64, b: u64, c: u64) -> (u64, u64) {
    let p = a as u128 * b as u128;
    let (lo, x) = (p as u64).overflowing_add(c);
    let (lo, y) = lo.overflowing_add(acc);
    (lo, ((p >> 64) as u64).wrapping_add(x as u64).wrapping_add(y as u64))
}
#[inline(always)] fn sbb(a: u64, b: u64, c: u64) -> (u64, u64) { let r = (a as u128).wrapping_sub(b as u128 + (c >> 63) as u128); (r as u64, (r >> 64) as u64) }
#[inline(always)] fn sbb64(a: u64, b: u64, c: u64) -> (u64, u64) { let z = (a < c) as u64; let t = a.wrapping_sub(c); (t.wrapping_sub(b), (t < b) as u64 + z) }
const P: [u64; 8] = [0xb9fe_ffff_ffff_aaab, 0x1eab_fffe_b153_ffff, 0x6730_d2a0_f6b0_f624, 0x6477_4b84_f385_12bf, 0x4b1b_a7b6_434b_acd7, 0x1a01_11ea_397f_e69a, 0x0f0e_0d0c_0b0a_0908, 0x7fff_ffff_0000_0001];
const INV: u64 = 0x89f3_fffc_fffc_fffd;
"""
RUST_WIDTH = r"""
#[no_mangle] pub extern "C" fn mul_rs_@(out: &mut [u64; 2 * @], a: &[u64; @], b: &[u64; @]) {
    let mut t = [0u64; 2 * @];
    for i in 0..@ { let mut c = 0; for j in 0..@ { let (lo, hi) = mac(t[i + j], a[j], b[i], c); t[i + j] = lo; c = hi; } t[i + @] = c; }
    *out = t;
}
#[no_mangle] pub extern "C" fn mul_rs64_@(out: &mut [u64; 2 * @], a: &[u64; @], b: &[u64; @]) {
    let mut t = [0u64; 2 * @];
    for i in 0..@ { let mut c = 0; for j in 0..@ { let (lo, hi) = mac64(t[i + j], a[j], b[i], c); t[i + j] = lo; c = hi; } t[i + @] = c; }
    *out = t;
}
#[no_mangle] pub extern "C" fn sub_rs_@(x: &mut [u64; @], a: &[u64; @], b: &[u64; @]) -> u64 { let mut c = 0; for i in 0..@ { (x[i], c) = sbb(a[i], b[i], c); } c }
#[no_mangle] pub extern "C" fn sub_rs64_@(x: &mut [u64; @], a: &[u64; @], b: &[u64; @]) -> u64 { let mut c = 0; for i in 0..@ { (x[i], c) = sbb64(a[i], b[i], c); } c }
#[no_mangle] pub extern "C" fn redc_rs_@(out: &mut [u64; 2 * @], t: &[u64; @], u: &[u64; @]) {
    let mut r = [0u64; 2 * @];
    r[..@].copy_from_slice(t);
    r[@..].copy_from_slice(u);
    let mut top = 0;
    for i in 0..@ {
        let k = r[i].wrapping_mul(INV);
        let mut c = 0;
        for j in 0..@ { let (lo, hi) = mac(r[i + j], k, P[j], c); r[i + j] = lo; c = hi; }
        let s = r[i + @] as u128 + c as u128 + top as u128;
        r[i + @] = s as u64;
        top = (s >> 64) as u64;
    }
    *out = r;
}
"""

BAD = re.findall(r"u64 (bad_\w+)\(", C_BAD)
SHARED = {}


def run(cmd, env=None, ok=True, timeout=600, cwd=None):
    base = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_"))}
    base.setdefault("RUSTUP_TOOLCHAIN", "nightly-2026-08-15")
    r = subprocess.run([str(x) for x in cmd], env=base | {k: str(v) for k, v in (env or {}).items()}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout, cwd=cwd)
    if ok and r.returncode:
        raise RuntimeError(f"{cmd[0]} exited {r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}")
    return r


class Module:
    """One module of LLVM IR: what the plugin finds in it, what the planner makes of that, and the old and the new code"""

    def __init__(self, name, bitcode):
        self.name, self.d, self.bc = name, WORK / name, bitcode
        self.env = {"LD_LIBRARY_PATH": SHARED["lib"]}
        for sub in ("contracts", "survey"):
            (self.d / sub).mkdir(parents=True, exist_ok=True)
        r = self.opt(self.bc, "survey.bc", EVIS_CONTRACT_MODE="full", EVIS_CONTRACT_OUT=self.d / "contracts", EVIS_CONTRACT_FLAGS=FLAGS, EVIS_SURVEY=self.d / "survey", EVIS_SURVEY_ENGINES="seq")
        assert not r.stderr, r.stderr
        self.rows, self.prints = {}, {}
        for f in sorted((self.d / "survey/seq").glob("*.json")):
            m = json.loads(f.read_text())
            if m["hook"] == _context.EARLY:
                self.rows |= m["unrolled_limbs"]
                self.prints |= {k: v if isinstance(v, str) else v["ir"] for k, v in m["functions"].items()}
        self.log = []
        self.entries, self.evidence, _ = planner.make(self.d / "contracts", self.d / "survey/seq", workers=JOBS, log=self.log)

    def opt(self, source, out, so=None, env=None, **more):
        return run([LLVM / "opt", f"-load-pass-plugin={so or SHARED['release']}", "-passes=default<O3>", source, "-o", self.d / out], env={**(env or self.env), **more})

    def contract(self, function, kind="acyclic_function"):
        return next(copy.deepcopy(c) for c in schema.load(self.d / "contracts", check=False).contracts if c.get("kind") == kind and c["metadata"]["function"] == function and c["metadata"]["hook"] == _context.EARLY)

    def everything(self, keep=lambda f, x: True):
        """Entries for all rows that the plugin would lower, whether they are proved and worth it or not: it has to be right by itself"""
        return [dict(function=f, header=h, limbs=0, mode="", proof="0" * 64) for f, rows in self.rows.items()
                for h in sorted({x["header"] if x["header"] >= 0 else x["block"] for x in rows if not x.get("why") and keep(f, x)})]

    def lower(self, entries, out, so=None, env=None, cpu=None):
        plan = plan_schema.build_plan({"stage2_lowering": [unrolled.build_evis_v1_entry(
            function=e["function"], hook=_context.EARLY, ir_sha256=self.prints[e["function"]], header=e["header"], region=f"{e['function']}#{i}", width=e["limbs"], mode=e["mode"],
            proof_id=e["proof"]) | {"id": f"t{i}"} for i, e in enumerate(entries)]}, "0" * 64, kernels.evis_digest())
        plan_schema.write_plan(self.d / f"{out}.json", plan)
        (self.d / f"{out}.log").unlink(missing_ok=True)
        r = self.opt(self.bc, f"{out}.bc", so, env, EVIS_PLAN=self.d / f"{out}.json", EVIS_LOG=self.d / f"{out}.log")
        assert not re.search("Sanitizer|runtime error", r.stderr), r.stderr[-3000:]
        log = self.d / f"{out}.log"
        return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []  # there is none without an entry

    def library(self, out, *flags):
        name = f"{out}{''.join(flags)}"
        run([LLVM / "llc", "-O3", "-mcpu=raptorlake", "-relocation-model=pic", "-function-sections", *flags, "-filetype=obj", self.d / f"{out}.bc", "-o", self.d / f"{name}.o"], self.env)
        run(["gcc", "-shared", self.d / f"{name}.o", "-o", self.d / f"{name}.so"])
        return self.d / f"{name}.so"


def instructions(lib):
    """{function: its instructions} from the machine code"""
    out, now = {}, None
    for line in run(["objdump", "-d", "-M", "intel", "--no-show-raw-insn", lib]).stdout.splitlines():
        if m := re.match(r"[0-9a-f]+ <(.+)>:", line):
            now = out.setdefault(m[1], [])
        elif now is not None and (m := re.match(r"\s+[0-9a-f]+:\s+(\S.*)", line)):
            now.append(m[1].strip())
    for f, lines in out.items():  # the padding behind a function
        while lines and re.match(r"(data16|cs|nop|xchg\s+ax,ax|int3)", lines[-1]):
            lines.pop()
    return out


def region(contract):
    return types.SimpleNamespace(contract=contract)


def setUpModule():
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    SHARED["lib"] = run(["rustc", "--print", "sysroot"]).stdout.strip() + "/lib"
    SHARED["release"] = kernels.build_plugin()
    (WORK / "c.c").write_text(C_HEAD + "".join(map(c_width, WIDTHS)))
    (WORK / "bad.c").write_text(C_HEAD + C_BAD)
    (WORK / "rs.rs").write_text('#![crate_type = "cdylib"]\n' + RUST_HEAD + "".join(RUST_WIDTH.replace("@", str(n)) for n in WIDTHS))
    for name in ("c", "bad"):
        run([CLANG, "-O3", "-march=raptorlake", "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-c", WORK / f"{name}.c", "-o", WORK / f"{name}.bc"])
    run(["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "-Ctarget-cpu=raptorlake", "-Cno-prepopulate-passes", "--emit=llvm-bc", WORK / "rs.rs", "-o", WORK / "rs.bc"])
    with concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
        for m in pool.map(lambda name: Module(name, WORK / f"{name}.bc"), ("c", "rs", "bad")):
            SHARED[m.name] = m


def tearDownModule():
    solver.close() if hasattr(solver, "close") else None


def edges(n, rng, more=10):
    odd = (0, 1, 2, 1 << 63, (1 << 63) - 1, MASK - 1, MASK)
    out = [[e] * n for e in odd] + [[MASK * (i & 1) for i in range(n)], [MASK * (~i & 1) for i in range(n)], [1] + [MASK] * (n - 1), [0] * (n - 1) + [MASK]]
    return out + [[rng.choice(odd) if rng.random() < 0.4 else rng.getrandbits(64) for _ in range(n)] for _ in range(more)]


def number(xs):
    return sum(x << 64 * i for i, x in enumerate(xs))


def words(x, n):
    return [x >> 64 * i & MASK for i in range(n)]


class Areas:
    """Places for numbers with a page behind them that nobody may touch"""

    def __init__(self, count):
        self.arenas = [model_check.Arena(1) for _ in range(count)]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for a in self.arenas:
            a.close()

    def put(self, i, xs):
        at = self.arenas[i].hi - 8 * len(xs)
        ctypes.memmove(at, b"".join(x.to_bytes(8, "little") for x in xs), 8 * len(xs))
        return at

    def get(self, i, n):
        raw = ctypes.string_at(self.arenas[i].hi - 8 * n, 8 * n)
        return [int.from_bytes(raw[8 * k:8 * k + 8], "little") for k in range(n)]


def call(lib, name, *args):
    f = getattr(lib, name)
    f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_uint64] * len(args)
    return f(*args)


# -- the kernels ----------------------------------------------------------------------------------------------------------------

def prove_shapes(part):
    """In a process of its own: [(name, areas, Bitwuzla, Z3, ms)] for every n-th text"""
    i, n = part
    out = []
    for s in proofs.ALL_SHAPES[i::n]:
        for registers in (False, True) if unrolled.fits_registers(s) else (False,):
            k = unrolled.synth_row(s, registers)
            for areas in ("disjoint", "same_base"):
                r = proofs.verify_shape(k, s, areas)
                if r.elapsed_ms >= 200:  # somebody else has the processor: once more
                    r = min(r, proofs.verify_shape(k, s, areas), key=lambda x: x.elapsed_ms)
                out.append((k.symbol, areas, r.bitwuzla_status, r.z3_status, r.elapsed_ms))
    for n in WIDTHS[i::n]:
        for mode, k in (("memory", unrolled.synth_unrolled_mem(n)), ("ssa", unrolled.synth_unrolled_ssa(n))):
            for areas in ("disjoint", "same_base"):
                r = proofs.verify_unrolled_row(k, n, mode, areas)
                out.append((k.symbol, areas, r.bitwuzla_status, r.z3_status, r.elapsed_ms))
    return out


def compiled_queries(code, op, n, first_borrow=False):
    """What is wrong with a compiled function (x[], a[], b[]) -> borrow, or (out[], x[], a[], m, c) -> carry. Not the text in the assembly: all of its bytes."""
    r = z.BitVecs("r0 r1 r2 r3 r4", 64)
    names = ("out", "x", "a")
    bnd = I.Bounded(I.Program(code, text_end=len(code)), f"compiled_{op}{n}", dict(zip((X.RDI, X.RSI, X.RDX, X.RCX, X.R8), r)),
                    [I.Region(name, p, 8 * n, word=8, writable=name == "out") for name, p in zip(names, r)])
    bnd.opaque_products = True
    (st,) = bnd.paths()
    first = lambda area, k: bnd.start.env.initial(area, 8 * k, 8)  # noqa: E731
    if op == "sub":
        c = z.BitVecVal(0, 1)
        for k in range(n):
            wide = z.ZeroExt(1, first("x", k)) - z.ZeroExt(1, first("a", k)) - z.ZeroExt(64, c)
            bnd.claim(f"limb{k}", st, st.env.read("out", 8 * k, 8) == extract(63, 0, wide))
            c = extract(64, 64, wide)
        bnd.claim("borrow", st, st.gpr[X.RAX] == (z.SignExt(63, c) if first_borrow else z.ZeroExt(63, c)))
        return bnd.queries()
    h, cf, of = r[4], z.BoolVal(False), z.BoolVal(False)
    for k in range(n):
        p = bnd.multiply(r[3], first("a", k))
        one = X.add_wide(first("x", k), h, cf)
        two = X.add_wide(extract(63, 0, one), extract(63, 0, p), of)
        bnd.claim(f"limb{k}", st, st.env.read("out", 8 * k, 8) == extract(63, 0, two))
        h, cf, of = extract(127, 64, p), X.msb(one), X.msb(two)
    bnd.claim("carry", st, st.gpr[X.RAX] == h + X.flag_bit(cf, 64) + X.flag_bit(of, 64))
    return bnd.queries()


def code_of(obj, function):
    """The bytes of a function that has a section of its own"""
    with tempfile.TemporaryDirectory(dir=WORK) as d:
        run(["objcopy", "-O", "binary", f"--only-section=.text.{function}", obj, f"{d}/x"])
        return Path(d, "x").read_bytes()


class Kernels(unittest.TestCase):
    def test_every_text_is_proved_on_its_bytes(self):
        with concurrent.futures.ProcessPoolExecutor(JOBS) as pool:
            got = [x for part in pool.map(prove_shapes, [(i, JOBS) for i in range(JOBS)]) for x in part]
        self.assertEqual(len(got), 2 * (12 + 24 + 16) + 24)  # mac, sub from memory, sub from registers; and the 12 of Wave 2C
        self.assertEqual({x[2:4] for x in got}, {("unsat", "unsat")}, [x for x in got if x[2:4] != ("unsat", "unsat")])
        worst = max(got, key=lambda x: x[4])
        print(f"{len(got)} proofs of kernels, the slowest {worst[0]} {worst[1]}: {worst[4]:.0f} ms", file=sys.stderr)
        self.assertLess(worst[4], 200, worst)

    def test_lemmas_and_compositions(self):
        got = proofs.ensure_kernels(shapes=[])["summary"]
        self.assertEqual({(x["bitwuzla"], x["z3"]) for x in got}, {("unsat", "unsat")})
        self.assertLessEqual({f"unrolled_composition_u{n}" for n in WIDTHS}, {x["name"] for x in got})

    def test_plugin_and_python_have_the_same_text(self):
        rows = [x for m in ("c", "rs", "bad") for some in SHARED[m].rows.values() for x in some if not x.get("why")]
        for x in rows:
            self.assertEqual(x["kernel"], unrolled.expected_digest(x))
        self.assertGreaterEqual(len({(x["op"], x["limbs"], x["mode"], x["in"], x["out"]) for x in rows}), 30)
        self.assertEqual({n: unrolled.mem_kernel_asm(n) for n in WIDTHS}, unrolled.extract_plugin_asm())

    def test_whole_compiled_functions(self):
        """The registers are those that LLVM has given out, and the moves around the row are in it as well"""
        m = SHARED["c"]
        wanted = [f"{kind}_{k}_{n}" for n in WIDTHS for kind, some in (("line", MAC), ("sub", SUB)) for k in some]
        log = m.lower(m.everything(lambda f, x: f in wanted), "whole")
        self.assertEqual(({x["action"] for x in log}, {x["function"] for x in log}), ({"lowered"}, set(wanted)))
        m.library("whole")
        slowest = 0
        for f in wanted:
            kind, k, n = f.split("_")
            code = code_of(m.d / "whole.o", f)
            r = solver.conclude(f, lambda: compiled_queries(code, "sub" if kind == "sub" else "mac", int(n), first_borrow=k == "sbbm"), budget_ms=30000)
            self.assertTrue(r.verified, r)
            slowest = max(slowest, r.elapsed_ms)
        print(f"{len(wanted)} compiled functions proved, the slowest in {slowest:.0f} ms", file=sys.stderr)


class Mutants(unittest.TestCase):
    def test_texts_that_are_wrong(self):
        with concurrent.futures.ProcessPoolExecutor(JOBS) as pool:
            got = {k: v for part in pool.map(proofs.check_row_mutants, [proofs.ALL_SHAPES[i::JOBS] for i in range(JOBS)]) for k, v in part.items()}
        self.assertEqual({k: v for k, v in got.items() if v != ("sat", "sat")}, {})
        kinds = collections.Counter(k.split("/")[1] for k in got)
        self.assertEqual(kinds, {"off_by_one_limb": 36, "wrong_flag": 36, "early_store_same_area": 36, "dropped_borrow": 24, "added_carry": 24, "borrow_in_ignored": 12, "borrow_out_dropped": 12,
                                 "flags_not_cleared": 12, "dropped_carry": 12, "last_carry_dropped": 12, "carry_in_ignored": 6, "overlap_by_two": 6})
        print(f"{len(got)} wrong texts, all of them sat in both solvers", file=sys.stderr)

    def test_old_mutants(self):
        got = proofs.check_adversarial_mutants()
        self.assertEqual((len(got), set(got.values())), (8, {("sat", "sat")}))

    def test_surveys_that_lie(self):
        m, total = SHARED["c"], collections.Counter()
        for c in schema.load(m.d / "contracts", check=False).contracts:
            f = c.get("metadata", {}).get("function")
            if c.get("kind") == "acyclic_function" and c["metadata"]["hook"] == _context.EARLY and f in m.rows:
                for name, said in proofs.check_survey_mutants(c, m.rows[f][-1]).items():
                    self.assertEqual(said, ("sat", "sat"), (f, name))
                    total[name] += 1
        self.assertEqual(set(total), {"limb_of_the_next_step", "other_side_of_the_next_step", "multiplier_is_a_limb", "one_comes_in", "sides_exchanged", "borrow_with_the_wrong_sign"})
        self.assertGreaterEqual(sum(total.values()), 250)

    def test_a_survey_that_points_to_other_instructions(self):
        m = SHARED["c"]
        c, row = m.contract("mul_mac_4"), m.rows["mul_mac_4"][0]
        for change, says in ((lambda x: x["steps"][1]["body"].__setitem__(0, [x["steps"][1]["body"][0][0] + 1, "mul"]), "in the survey"),
                             (lambda x: x["steps"].pop(), "without all of its limbs"),
                             (lambda x: x.update(kernel="0" * 64), "another text"),
                             (lambda x: x["steps"][1]["lows"][0][0].__setitem__(2, 100000), "no instruction"),
                             (lambda x: x.update(why="no"), "cannot lower")):
            bad = copy.deepcopy(row)
            change(bad)
            with self.assertRaisesRegex(proofs.UnrolledLimbsRejected, says):
                proofs.verify_rows(region(c), [bad])
        proofs.verify_rows(region(c), [row])


# -- rows in real code ------------------------------------------------------------------------------------------------------------

class Rows(unittest.TestCase):
    def found(self, m, f):
        return collections.Counter((x["op"], x["limbs"], x["mode"]) for x in m.rows.get(f, ()) if not x.get("why"))

    def test_c_every_width_and_way_to_write_a_carry(self):
        m = SHARED["c"]
        for n in WIDTHS:
            for f in (f"row_c_{n}", f"rowin_c_{n}"):
                self.assertEqual(self.found(m, f), {("mac", n, "memory"): 1}, f)
            for k in MAC:
                self.assertEqual(self.found(m, f"mul_{k}_{n}"), {("mac", n, "ssa"): n - 1}, k)
                self.assertEqual(self.found(m, f"line_{k}_{n}"), {("mac", n, "ssa"): 1}, k)
            for k in SUB:
                self.assertEqual(self.found(m, f"sub_{k}_{n}"), {("sub", n, "ssa"): 1}, k)
        idioms = {k: {x["idiom"] for n in WIDTHS for x in m.rows[f"{kind}_{k}_{n}"]} for kind, some in (("mul", MAC), ("sub", SUB)) for k in some}
        self.assertEqual(idioms, {"mac": {"carry64"}, "mac128": {"i128"}, "macb": {"carry64"}, "sbbc": {"carry64"}, "sbbb": {"overflow"}, "sbb128": {"i128"}, "sbbm": {"i128"}})

    def test_rust_every_width(self):
        m = SHARED["rs"]
        for n in WIDTHS:
            for f in (f"mul_rs_{n}", f"mul_rs64_{n}", f"redc_rs_{n}"):
                self.assertEqual({k[:2] for k in self.found(m, f)}, {("mac", n)}, f)
            for f in (f"sub_rs_{n}", f"sub_rs64_{n}"):
                self.assertEqual(self.found(m, f), {("sub", n, "ssa"): 1}, f)
        self.assertEqual({x["source"] for n in WIDTHS for x in m.rows[f"redc_rs_{n}"]}, {"constant"})

    def test_planner_proves_all_of_them(self):
        for name in ("c", "rs"):
            m = SHARED[name]
            made = {(e["function"], e["header"]) for e in m.entries if e.get("unrolled")}
            self.assertEqual(made, {(f, x["header"] if x["header"] >= 0 else x["block"]) for f, rows in m.rows.items() for x in rows})
            self.assertFalse([x for x in m.log if "unrolled" in x["family"]], m.log[:3])
            for e in m.entries:
                if e.get("unrolled"):
                    self.assertTrue(m.evidence[e["proof"]]["noundef_ok"])
                    self.assertGreater(m.evidence[e["proof"]]["solver_queries"], 0)

    def test_old_and_new_code_agree(self):
        """On edge cases, at the end of a page, also with a frame pointer, and where areas overlap if the source lets them"""
        rng = random.Random(20261225)
        for name in ("c", "rs"):
            m = SHARED[name]
            every = m.everything()
            log = m.lower(every, "all")
            self.assertEqual(collections.Counter(x["action"] for x in log), {"lowered": len(every)}, [x for x in log if x["action"] != "lowered"][:3])
            m.lower([], "plain")
            text = instructions(m.library("all"))
            count = lambda what: sum(x.split()[0] == what for lines in text.values() for x in lines)  # noqa: E731
            rows = [x for some in m.rows.values() for x in some]
            limbs_of = lambda op: sum(x["limbs"] for x in rows if x["op"] == op and x["mode"] == "ssa")  # noqa: E731
            self.assertGreaterEqual(min(count("mulx"), count("adcx"), count("adox")), limbs_of("mac"))
            self.assertGreaterEqual(count("sbb") + count("sub"), limbs_of("sub"))
            old, *new = (ctypes.CDLL(str(m.library(out, *flags))) for out, flags in (("plain", ()), ("all", ()), ("all", ("-frame-pointer=all",))))
            with Areas(3) as at:
                for n in WIDTHS:
                    numbers = edges(n, rng)
                    for lib in new:
                        self.compare(name, n, numbers, old, lib, at, rng)

    def compare(self, name, n, numbers, old, new, at, rng):
        for a, b in zip(numbers, [*reversed(numbers[3:]), *numbers[:3]]):
            for f in [f"mul_{k}_{n}" for k in MAC] if name == "c" else [f"mul_rs_{n}", f"mul_rs64_{n}"]:
                p, q, r = at.put(0, [7] * 2 * n), at.put(1, a), at.put(2, b)
                call(new, f, p, q, r)
                self.assertEqual(at.get(0, 2 * n), words(number(a) * number(b), 2 * n), f)
            for f in [f"sub_{k}_{n}" for k in SUB] if name == "c" else [f"sub_rs_{n}", f"sub_rs64_{n}"]:
                p, q, r = at.put(0, [7] * n), at.put(1, a), at.put(2, b)
                got = call(new, f, p, q, r)
                less = number(a) < number(b)
                self.assertEqual((at.get(0, n), got), (words(number(a) - number(b), n), MASK * less if f.startswith(("sub_sbbm", "sub_rs_")) else less), f)
            m, c = rng.choice(a), rng.choice(b)
            if name == "rs":
                said = []
                for lib in (old, new):
                    call(lib, f"redc_rs_{n}", at.put(0, [7] * 2 * n), at.put(1, a), at.put(2, b))
                    said.append(at.get(0, 2 * n))
                self.assertEqual(*said)
                continue
            want = number(a) + number(b) * m
            for f in [f"line_{k}_{n}" for k in MAC]:
                got = call(new, f, at.put(0, [7] * n), at.put(1, a), at.put(2, b), m, c)
                self.assertEqual((at.get(0, n), got), (words(want + c, n), (want + c) >> 64 * n), f)
            self.assertEqual((call(new, f"row_c_{n}", at.put(0, a), at.put(1, b), m), at.get(0, n)), (want >> 64 * n, words(want, n)))
            for shift in range(-n - 1, n + 2):  # rowin_c may get areas that overlap
                said = []
                for lib in (old, new):
                    p = at.put(0, a + b + a)
                    got = call(lib, f"rowin_c_{n}", p + 8 * n, p + 8 * (n + shift) if abs(shift) <= n else at.put(1, b), m, c)
                    said.append((got, at.get(0, 3 * n)))
                self.assertEqual(*said, (f"rowin_c_{n}", shift))


class Refused(unittest.TestCase):
    def test_one_mistake_and_it_is_no_row(self):
        m = SHARED["bad"]
        for f in BAD:
            self.assertEqual(m.contract(f)["metadata"]["function"], f)
            self.assertFalse([x for x in m.rows.get(f, ()) if x["limbs"] > 3], f)  # up to the mistake it may be one, and then it is right
        self.assertLessEqual({f for f in m.rows if f in BAD}, {"bad_other_4"})
        m.lower(m.everything(), "bad")
        m.lower([], "plain")
        old, new, rng = *(ctypes.CDLL(str(m.library(x))) for x in ("plain", "bad")), random.Random(3)
        with Areas(3) as at:
            for a, b in zip(edges(4, rng, 200), reversed(edges(4, rng, 200))):
                for f in BAD:
                    said = []
                    for lib in (old, new):
                        got = call(lib, f, at.put(0, [7] * 4), at.put(1, a), at.put(2, b), b[1])
                        said.append((got, at.get(0, 4)))
                    self.assertEqual(*said, f)

    def test_the_plugin_says_so_if_a_plan_names_them(self):
        m = SHARED["bad"]
        for more in (dict(limbs=4), dict(limbs=3, mode="memory"), dict(limbs=3, header=7)):
            (line,) = m.lower([dict(function="bad_other_4", header=0, mode="", proof="0" * 64) | more], "forged")
            self.assertEqual((line["action"], bool(line["why"])), ("skipped", True), line)

    def test_limbs_that_were_read_long_before(self):
        """The kernel in memory would read a[] again. Wave 2C did that, and looked only at the block of the row for somebody who writes there."""
        m, rng = SHARED["bad"], random.Random(5)
        log = m.lower(m.everything(), "loops")
        self.assertLessEqual({"stale_4", "inloop_4"}, {x["function"] for x in log if x["action"] == "lowered"})
        self.assertFalse([x for x in m.rows["stale_4"] if x["mode"] == "memory"])
        m.lower([], "plain")
        old, new = (ctypes.CDLL(str(m.library(x))) for x in ("plain", "loops"))
        with Areas(2) as at:
            for turn in range(40):
                y, a, b = ([rng.getrandbits(64) for _ in range(k)] for k in (4, 4, 6))
                for f in ("stale_4", "inloop_4"):
                    for shift in (None, 0, 1, 2, 3, -1, -2, -3):  # a[] somewhere else, or this many limbs behind y[]
                        said = []
                        for lib in (old, new):
                            p = at.put(0, a + y + a)
                            q = p + 16 * 0 + 8 * (4 + shift) if shift is not None else p + 64
                            got = call(lib, f, p + 32, q, at.put(1, b), turn % 7)
                            said.append((got, at.get(0, 12)))
                        self.assertEqual(*said, (f, shift, turn))

    def test_undef_and_poison(self):
        m = SHARED["c"]
        for f in ("mul_mac_4", "sub_sbbc_4", "row_c_4", "mul_mac128_6"):
            c, rows = m.contract(f), m.rows[f]
            self.assertTrue(proofs.verify_rows(region(c), rows)["noundef_ok"])
            inputs = proofs.step_queries(c, rows[0])[1]
            limb = next(i for i in inputs if c["body"]["nodes"][i]["op"] in ("load", "zext", "arg"))
            bad = copy.deepcopy(c)
            bad["body"]["nodes"][limb].update(op="undef", a=[])
            bad["body"]["nodes"][limb].pop("x", None)
            with self.assertRaisesRegex(proofs.UnrolledLimbsRejected, "undef|gate", msg=f):
                proofs.verify_rows(region(bad), rows)
            bad = copy.deepcopy(c)  # a number that the row computes on its way, and that may be poison
            at, name = next(x for x in rows[0]["steps"][1]["body"] if x[1] in ("mul", "sub"))
            inner = unrolled.Region(c).instruction([0, at, at, -1], name)
            bad["body"]["nodes"][inner].update(op="undef", a=[])
            with self.assertRaises(proofs.UnrolledLimbsRejected, msg=f):
                proofs.verify_rows(region(bad), rows)

    def test_the_gate_is_asked(self):
        m = SHARED["c"]
        c, rows = m.contract("mul_mac_4"), m.rows["mul_mac_4"]
        ruling = lambda ok, refused=(), requires=(): mock.Mock(ok=ok, refused=list(refused), requires=list(requires))  # noqa: E731
        need = mock.Mock(kind="noundef", nodes=[1], text="argument 1 has to be noundef")
        for r in (ruling(False, ["an unmarked freeze"]), ruling(True, requires=[need])):
            with mock.patch.object(proofs.noundef_gate, "judge", return_value=r), self.assertRaisesRegex(proofs.UnrolledLimbsRejected, "noundef_gate"):
                proofs.verify_rows(region(c), rows)

    def test_what_goes_into_a_row_is_frozen_or_promised(self):
        """A limb that the contract does not promise to be a number is used twice by the kernel, so it has to be one number"""
        m = SHARED["c"]
        m.lower(m.everything(lambda f, x: f.startswith(("line_", "sub_"))), "frozen")
        text = run([LLVM / "llvm-dis", m.d / "frozen.bc", "-o", "-"], m.env).stdout
        checked = 0
        for body in re.findall(r"^define [^\n]*@(?:line|sub)_\w+\(.*?^}", text, re.M | re.S):
            made = {x[1]: x[2] for x in re.finditer(r"^  (%[\w.]+) = (.*)$", body, re.M)}
            for operands in re.findall(r'asm (?:sideeffect )?[^"]*"[^"]*", "[^"]*"\((.*?)\)(?: #\d+)?(?:, |$)', body, re.M):
                for x in re.findall(r"i64 (?:noundef )?(%[\w.]+)", operands):
                    if x in made:  # else it is an argument, and those are noundef
                        self.assertRegex(made[x], r"^(freeze|load .*!noundef)", body[:200])
                        checked += 1
        self.assertGreater(checked, 100)

    def test_a_processor_without_adx(self):
        d = WORK / "noadx"
        d.mkdir(exist_ok=True)
        (d / "x.c").write_text(C_HEAD + c_width(4))
        run([CLANG, "-O3", "-march=haswell", "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-c", d / "x.c", "-o", d / "x.bc"])
        m = Module("noadx", d / "x.bc")
        log = m.lower(m.everything(), "forged")
        self.assertEqual(len(log), len(m.rows))
        self.assertEqual({(x["action"], "ADX" in x["why"]) for x in log}, {("skipped", True)}, log)
        self.assertNotIn("adcx", str(instructions(m.library("forged", "-mattr=-adx"))))


class Price(unittest.TestCase):
    def test_the_table_against_counted_instructions(self):
        errors, seen = [], set()
        for name in ("c", "rs"):
            m = SHARED[name]
            m.lower([], "p0")
            m.lower(m.everything(), "p1")
            old, new = instructions(m.library("p0")), instructions(m.library("p1"))
            for e in m.entries:
                if not e.get("unrolled") or e["mode"] != "ssa" or sum(x["function"] == e["function"] for x in m.entries) > 1:
                    continue
                rows = m.evidence[e["proof"]]["rows"]
                c, won = adapters.row_cost(rows), len(old[e["function"]]) - len(new[e["function"]])
                said = c.scalar_uops_per_turn - c.kernel_uops_per_turn
                seen |= {(r["op"], r["idiom"] if r["op"] == "sub" else r["source"]) for r in rows}
                errors.append((abs(said - won) / len(old[e["function"]]), e["function"], round(said), won))
                self.assertLessEqual(said, 1.25 * max(won, 0) + 8, errors[-1])  # it may not promise what is not there
        self.assertLess(sum(x[0] for x in errors) / len(errors), 0.12, sorted(errors)[-5:])
        self.assertLessEqual(set(adapters.ROW_LIMB) - {("mac", "slots")}, seen)

    def test_no_entry_and_no_turns(self):
        m = SHARED["c"]
        e = next(e for e in m.entries if e["function"] == "mul_mac_6")
        with tempfile.TemporaryDirectory() as d:
            kernels.write_plan(Path(d, "p.json"), [e])
            Path(d, "p.proofs.json").write_text(json.dumps(m.evidence))
            (c,) = adapters.from_x86(Path(d, "p.json"), _context.load(m.d / "contracts").loops)
        self.assertEqual((c.cost.entry_overhead_uops, c.cost.peel_turns, c.cost.min_turns, c.cost.inline_bytes), (0, 0, 1, 0))
        self.assertEqual({k: c.params[k] for k in ("unrolled", "limbs", "mode", "min")}, {"unrolled": True, "limbs": 6, "mode": "ssa", "min": 1})
        self.assertFalse([g for g in arbiter.gates(c) if not g.passed])

    def test_rows_in_memory_and_borrows_that_llvm_knows_do_not_pay(self):
        row = dict(op="mac", limbs=8, mode="memory", idiom="carry64", source="loads", slots=0, guard=False, out=True, **{"in": True})
        self.assertLess(adapters.row_cost([row]).steady, 1.5)
        row = dict(row, op="sub", mode="ssa", idiom="overflow")
        self.assertLessEqual(adapters.row_cost([row]).steady, 1.01)

    def test_loops_cost_what_they_did(self):
        k = adapters.KERNELS["limbs"]
        self.assertEqual((k.round, k.turns, k.entry, k.size, k.scalar, k.outlined), (46, 8, adapters.GUARD + 24, 327, 10.5, True))


# -- the commands that people use ---------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def caches():
    """Caches that nobody else has, so that the first run really asks"""
    with tempfile.TemporaryDirectory(dir=WORK) as d:
        yield {"EVIS_PROOF_CACHE": f"{d}/cache", "EVIS_CACHE_KEY": f"{d}/key", "EVIS_BACKEND": "libevis", "EVIS_PLUGIN": SHARED["release"], "EVIS_WORKERS": JOBS, "EVIS_PYTHON": sys.executable, "EVIS_STRICT": 1}


class Production(unittest.TestCase):
    def kept(self, folder):
        (f,) = Path(folder).rglob("evis_plan.json")
        side = json.loads(f.with_name("evis_plan.proofs.json").read_text())
        log = f.with_name("apply.jsonl")
        return json.loads(f.read_text()), side, [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

    def check(self, name, compile_it, wanted, dear):
        """`compile_it(env, out)`: through evis. The same twice, the second time from the cache."""
        said = []
        with caches() as env:
            for turn in ("cold", "warm"):
                d = WORK / f"production-{name}-{turn}"
                d.mkdir()
                compile_it({**env, "EVIS_KEEP": d / "kept"}, d / "x.o")
                plan, side, log = self.kept(d / "kept")
                rows = {e["function"]: e for e in plan["stage2_lowering"] if e["kind"] == "seq_limbs" and e["params"].get("unrolled")}
                self.assertEqual(set(rows), wanted)
                for e in rows.values():
                    self.assertEqual((e["params"]["limbs"], e["params"]["mode"]), (int(e["function"].split("_")[-1]), "ssa"))
                done = {x.get("id"): x for x in log}
                self.assertEqual({done[e["id"]]["action"] for e in rows.values()}, {"lowered"}, log)
                refused = {(x["function"], x["width"]): x for x in side["planner_refusals"] if x["family"] == "limbs_unrolled"}
                self.assertEqual({f for f, _ in refused}, dear)
                for x in refused.values():
                    self.assertEqual((x["stage"], x["hook"], bool(x["reason"]), bool(x["module"])), ("price_rejected", _context.EARLY, True, True), x)
                said.append((sorted(rows), sorted(refused)))
        self.assertEqual(*said)
        return WORK / f"production-{name}-cold/x.o"

    def test_c(self):
        source = WORK / "p.c"
        source.write_text(C_HEAD + c_width(4) + c_width(6))
        both = lambda *names: {f"{x}_{n}" for x in names for n in (4, 6)}  # noqa: E731
        out = self.check("c", lambda env, out: run([ROOT / "bin/evis-cc", "-O3", "-march=raptorlake", "-fPIC", "-c", source, "-o", out], env=env, cwd=out.parent),
                         both(*(f"mul_{k}" for k in MAC), *(f"line_{k}" for k in MAC), "sub_sbbc", "sub_sbb128", "sub_sbbm"), both("row_c", "rowin_c", "sub_sbbb"))
        run(["gcc", "-shared", out, "-o", out.with_suffix(".so")])
        lib, rng = ctypes.CDLL(str(out.with_suffix(".so"))), random.Random(1)
        with Areas(3) as at:
            for n in (4, 6):
                numbers = edges(n, rng)
                for a, b in zip(numbers, reversed(numbers)):
                    for k in MAC:
                        call(lib, f"mul_{k}_{n}", at.put(0, [7] * 2 * n), at.put(1, a), at.put(2, b))
                        self.assertEqual(at.get(0, 2 * n), words(number(a) * number(b), 2 * n))

    def test_rust(self):
        """A program: evis compiles and links it twice, and both say the same as the one of rustc alone"""
        source, calls = WORK / "p.rs", ""
        for n in (5, 6):
            calls += f"for _ in 0..200 {{ let (a, b) = (next::<{n}>(&mut s), next::<{n}>(&mut s)); let mut w = [0; {2 * n}]; let mut x = [0; {n}];\n"
            calls += "".join(f"  {f}_{n}(&mut w, &a, &b); h = mix(h, &w);\n" for f in ("mul_rs", "mul_rs64", "redc_rs")) + "".join(f"  h = mix(h, &[{f}_{n}(&mut x, &a, &b)]); h = mix(h, &x);\n" for f in ("sub_rs", "sub_rs64")) + "}\n"
        source.write_text(RUST_HEAD + "".join(RUST_WIDTH.replace("@", str(n)).replace("#[no_mangle]", "#[no_mangle] #[inline(never)]") for n in (5, 6)) + """
fn next<const N: usize>(s: &mut u64) -> [u64; N] { std::array::from_fn(|_| { *s = s.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f); match *s >> 61 { 0 => 0, 1 => u64::MAX, _ => *s ^ *s >> 29 } }) }
fn mix(h: u64, x: &[u64]) -> u64 { x.iter().fold(h, |h, x| (h ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(23)) }
fn main() { let (mut s, mut h) = (7, 1);
""" + calls + 'println!("{h:016x}"); }\n')
        args = ["--crate-name", "limbs", "--crate-type", "bin", "--edition=2021", "--emit=link", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "-Ctarget-cpu=raptorlake", source]
        run(["rustc", *args, "-o", WORK / "plain"])
        out = self.check("rs", lambda env, out: run([ROOT / "bin/evis", "rustc", *args, "-o", out], env=env, cwd=out.parent),
                         {"mul_rs_5", "sub_rs_5", "sub_rs_6", "sub_rs64_5", "sub_rs64_6"},
                         {"mul_rs_6", "mul_rs64_5", "mul_rs64_6", "redc_rs_5", "redc_rs_6"})  # the first three are rows in memory, in a loop that is still there
        self.assertEqual(run([out]).stdout, run([WORK / "plain"]).stdout)

    def candidates(self, m, **patches):
        """What seq.py gives to the arbiter, and what it writes down about the rest"""
        token = arbiter.pending_log.set(None)
        try:
            with caches() as mine, contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if not k.startswith("EVIS_")} | {k: str(v) for k, v in mine.items()}, clear=True))
                for name, new in patches.items():
                    stack.enter_context(mock.patch.object(planner, name, new))
                got = seq.kernels(_context.load(m.d / "contracts"), m.d / "survey", Path(stack.enter_context(tempfile.TemporaryDirectory())), JOBS)
                log = arbiter.pending_log.get()
                return got, log.refusals if log else []
        finally:
            arbiter.pending_log.reset(token)

    def test_every_row_ends_as_a_candidate_or_as_a_refusal(self):
        for name in ("c", "bad"):
            m = SHARED[name]
            got, refused = self.candidates(m)
            slots = {(f, x["header"] if x["header"] >= 0 else x["block"]) for f, rows in m.rows.items() for x in rows}
            self.assertEqual({(c.function, c.header_block) for c in got if c.params.get("unrolled")} | {(x["function"], x["header"]) for x in refused if x["family"] == "limbs_unrolled"}, slots)
            for x in refused:
                self.assertLessEqual({"family", "hook", "module", "function", "header", "source", "width", "stage", "reason", "origin"}, set(x))

    def test_dead_wiring_makes_noise(self):
        """As in Wave 2C: the planner drops what is no loop, and says nothing"""
        m = SHARED["c"]
        got, refused = self.candidates(m, make=lambda *_, **__: ([], {}, {}))
        self.assertEqual(got, [])
        self.assertEqual({x["function"] for x in refused}, set(m.rows))
        self.assertEqual({x["reason"] for x in refused}, {"the planner has not looked at rows that the plugin found"})


class Sanitizer(unittest.TestCase):
    def test_same_bitcode_and_nothing_to_complain_about(self):
        so = kernels.build_plugin(sanitize=True)
        env = {"LD_LIBRARY_PATH": SHARED["lib"], "LD_PRELOAD": run(["g++", "-print-file-name=libasan.so"]).stdout.strip(), "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
               "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1"}

        def one(name):
            m = SHARED[name]
            logs = [m.lower(m.everything(), f"san{i}", s, e) for i, (s, e) in enumerate(((None, None), (so, env)))]
            r = m.opt(m.bc, "san-survey.bc", so, env, EVIS_SURVEY=(m.d / "san"), EVIS_SURVEY_ENGINES="seq") if (m.d / "san").mkdir() is None else None
            said = {f.name: json.loads(f.read_text()).get("unrolled_limbs") for f in sorted((m.d / "san/seq").glob("*.json"))}
            return m, logs, r.stderr, said
        with concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
            for m, logs, stderr, said in pool.map(one, ("c", "rs", "bad")):
                self.assertNotRegex(stderr, "Sanitizer|runtime error")
                self.assertEqual(*logs)
                self.assertGreater(sum(x["action"] == "lowered" for x in logs[1]), 1)
                self.assertEqual((m.d / "san0.bc").read_bytes(), (m.d / "san1.bc").read_bytes())
                self.assertEqual(said, {f.name: json.loads(f.read_text()).get("unrolled_limbs") for f in sorted((m.d / "survey/seq").glob("*.json"))})


if __name__ == "__main__":
    unittest.main()
