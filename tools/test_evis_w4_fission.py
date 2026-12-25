#!/usr/bin/env python3
"""Tests of loops with an ordered recurrence that are taken apart: evis_vec_fission.cpp, fission_proofs.py, fission_planner.py.

    python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_w4_fission.py [Class ...]

    Sources    the file compiles alone, with -Wall -Wextra -Werror
    Corner     vpmulhrsw, by both solvers and by all 2^32 pairs of numbers on this processor
    Proofs     loops in C and in Rust: everything about each of them is proved, and each gets an entry in a plan
    Mutants    what is wrong is refuted: Bitwuzla and Z3 both answer `sat`, or the planner refuses
    Refused    loops that the plugin has to leave alone, sums of floating-point numbers among them
    Runs       the lowered loops give the same bytes as LLVM alone, for areas that overlap too. ASan and UBSan find nothing in the plugin
    Speed      they are faster by the clock
    Speech     gsm_speech of Val-Fresh v3, the whole program: the same checksum, less time

The plugin of this checkout may not know the new file yet: until evis_vec.cpp includes it, `wired` builds a copy of llvm-plugin under target/, with the lines of `GLUE` in it.
"""
import copy
import fcntl
import functools
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_plugin as T  # noqa: E402  (how it runs LLVM; its tests stay there)
from evis_opt import plan_schema  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86_ext import fission_planner, fission_proofs as F, kernels, machine, proofs  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv, conj  # noqa: E402
import z3 as z  # noqa: E402

BASE = ROOT / "target/w4-fission-test"
WORK = BASE / str(os.getpid())
CLANG = Path.home() / ".cache/pare-clang/clang-23.1.0/bin/clang"
SPEECH = Path.home() / ".cache/evis-val-fresh-v3/vendor/gsm-e719bc82e678"
MAIN = TOOLS / "evis_bench/val_fresh_v3_src/cc"
JOBS = proofs.workers()
once = functools.lru_cache(None)

# What the merge puts into files that belong to others: (file, [(before, after)])
GLUE = {
    "build_evis.sh": [('H_SEQ=("${H_COMMON[@]}"', 'H_VEC+=(evis/evis_vec_fission.h)\nH_SEQ=("${H_COMMON[@]}"')],
    "evis/evis_vec_fission.cpp": [('#include "evis_vec_ir.h"\n', '#include "evis_vec_fission.h"\n#include "evis_vec_ir.h"\n')],
    "evis/evis_vec.cpp": [
        ('#include "evis_vec_ir.h"\n', '#include "evis_vec_fission.h"\n#include "evis_vec_ir.h"\n'),
        ('  std::shared_ptr<detail::PreparedWalker> Walker;\n};', '  std::shared_ptr<detail::PreparedWalker> Walker;\n  std::shared_ptr<detail::PreparedFission> Fission;\n};'),
        ('DynOut, Walker, Unclear };', 'DynOut, Walker, Fission, Unclear };'),
        ('Walker = E.has("walker");', 'Walker = E.has("walker"), Fission = E.has("fission");'),
        ('+ DynOut + Walker;', '+ DynOut + Walker + Fission;'),
        ('Walker ? Family::Walker : Family::Lanes;', 'Walker ? Family::Walker : Fission ? Family::Fission : Family::Lanes;'),
        ('detail::prepareWalker(S, E)); break;\n', 'detail::prepareWalker(S, E)); break;\n  case Family::Fission: Done = bool(R.Fission = detail::prepareFission(S, E)); break;\n'),
        ('Known->Walker.get() : nullptr);\n', 'Known->Walker.get() : nullptr);\n  case Family::Fission: return detail::lowerFission(S, E, Known ? Known->Fission.get() : nullptr);\n'),
        ('    detail::surveyWalker(M, FAM, FP, Hook, OutDir);\n', '    detail::surveyWalker(M, FAM, FP, Hook, OutDir);\n    detail::surveyFission(M, FAM, FP, Hook, OutDir);\n'),
        ('    detail::surveyWalkerFunction(F, FAM, FP, Hook, OutDir);\n', '    detail::surveyWalkerFunction(F, FAM, FP, Hook, OutDir);\n    detail::surveyFissionFunction(F, FAM, FP, Hook, OutDir);\n')],
}


@once
def wired(sanitize=False):
    """The plugin with the new file in it"""
    if "evis_vec_fission.h" in (ROOT / "llvm-plugin/evis/evis_vec.cpp").read_text():
        return T.evis(sanitize)
    to = BASE / "wired/llvm-plugin"
    to.mkdir(parents=True, exist_ok=True)
    with open(BASE / "wired/lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for p in sorted((ROOT / "llvm-plugin").rglob("*")):
            if not p.is_file() or "target" in p.relative_to(ROOT / "llvm-plugin").parts:
                continue
            name, text = str(p.relative_to(ROOT / "llvm-plugin")), p.read_bytes()
            for a, b in GLUE.get(name, ()):
                if text.count(a.encode()) != 1:
                    raise AssertionError(f"{name} has changed: {a}")
                text = text.replace(a.encode(), b.encode())
            q = to / name
            if not q.exists() or q.read_bytes() != text:  # what has not changed is not compiled again
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_bytes(text)
                q.chmod(p.stat().st_mode)
        r = T.run(["bash", to / "build_evis.sh"], {"SANITIZE": int(sanitize), "PATH": os.environ["PATH"]} | ({"EVIS_BUILD_JOBS": JOBS}))
        if "warning" in r.stderr:
            raise AssertionError(r.stderr[-4000:])
        return Path(r.stdout.split()[-1])


# -- loops ---------------------------------------------------------------------------------------------------------------------------
# All of them are f(coefficients, state, n, input, output). Written for these tests, but for the shape of `lattice` and `analysis`, which is that of GSM 06.10.

C = r"""
#include <limits.h>
#include <stdint.h>
#include <string.h>
typedef int16_t w16; typedef int32_t w32;
static inline w16 sat(w32 x) { return x > 32767 ? 32767 : x < -32768 ? -32768 : x; }
static inline w32 sat32(int64_t x) { return x > INT_MAX ? INT_MAX : x < INT_MIN ? INT_MIN : x; }
static inline w16 mulrs(w16 a, w16 b) { return sat(((w32)a * b + 16384) >> 15); }
#define F(name) void name(const w16 *a, w16 *h, int n, const w16 *x, w16 *y)
/* the lattice of the decoder, with its own mending of the corner */
F(lattice) {
    while (n--) {
        w16 s = *x++;
        for (int i = 8; i--;) {
            w16 r = a[i], b = h[i];
            b = r == -32768 && b == -32768 ? 32767 : (w16)(((w32)r * b + 16384) >> 15);
            s = sat(s - b);
            r = r == -32768 && s == -32768 ? 32767 : (w16)(((w32)r * s + 16384) >> 15);
            h[i + 1] = sat(h[i] + r);
        }
        *y++ = h[0] = s;
    }
}
/* the side of the encoder, no mending */
F(analysis) {
    for (; n--; x++, y++) {
        w16 di = *x, sav = di;
        for (int i = 0; i < 8; i++) {
            w16 u = h[i], r = a[i]; h[i] = sav;
            w16 p = ((w32)r * di + 16384) >> 15; sav = sat(u + p);
            p = ((w32)r * u + 16384) >> 15; di = sat(di + p);
        }
        *y = di;
    }
}
F(ar) {
    for (int k = 0; k < n; k++) {
        w16 s = x[k];
        for (int i = 0; i < 8; i++) s = sat(s - mulrs(a[i], h[i]));
        memmove(h + 1, h, 7 * sizeof *h);
        h[0] = s; y[k] = s;
    }
}
/* the same, and the program says that nothing overlaps */
void ar_apart(const w16 *restrict a, w16 *restrict h, int n, const w16 *restrict x, w16 *restrict y) {
    for (int k = 0; k < n; k++) {
        w16 s = x[k];
        for (int i = 0; i < 8; i++) s = sat(s - mulrs(a[i], h[i]));
        memmove(h + 1, h, 7 * sizeof *h);
        h[0] = s; y[k] = s;
    }
}
/* the same, and it says that about its input alone */
void ar_some(const w16 *a, w16 *h, int n, const w16 *restrict x, w16 *y) {
    for (int k = 0; k < n; k++) {
        w16 s = x[k];
        for (int i = 0; i < 8; i++) s = sat(s - mulrs(a[i], h[i]));
        memmove(h + 1, h, 7 * sizeof *h);
        h[0] = s; y[k] = s;
    }
}
/* the oldest first, and a product that is cut off instead of rounded */
F(ar_oldest) {
    for (int k = 0; k < n; k++) {
        w16 s = x[k];
        for (int i = 7; i >= 0; i--) s = sat(s + (w16)(((w32)a[i] * h[i]) >> 15));
        for (int i = 7; i > 0; i--) h[i] = h[i - 1];
        h[0] = s; y[k] = s;
    }
}
/* a delay line, and a sum that saturates after each step */
F(fir) {
    for (int k = 0; k < n; k++) {
        for (int i = 7; i > 0; i--) h[i] = h[i - 1];
        h[0] = x[k];
        w16 s = 0;
        for (int i = 0; i < 8; i++) s = sat(s + mulrs(a[i], h[i]));
        y[k] = s;
    }
}
/* backwards */
F(ar_back) {
    for (int k = n - 1; k >= 0; k--) {
        w16 s = x[k];
        for (int i = 0; i < 8; i++) s = sat(s - mulrs(a[i], h[i]));
        for (int i = 7; i > 0; i--) h[i] = h[i - 1];
        h[0] = s; y[k] = s;
    }
}
/* six coefficients: two lanes without work */
F(ar6) {
    for (int k = 0; k < n; k++) {
        w16 s = x[k];
        for (int i = 0; i < 6; i++) s = sat(s - mulrs(a[i], h[i]));
        for (int i = 5; i > 0; i--) h[i] = h[i - 1];
        h[0] = s; y[k] = s;
    }
}
/* more than one vector of them */
F(ar16) {
    for (int k = 0; k < n; k++) {
        w16 s = x[k];
        for (int i = 0; i < 16; i++) s = sat(s - mulrs(a[i], h[i]));
        for (int i = 15; i > 0; i--) h[i] = h[i - 1];
        h[0] = s; y[k] = s;
    }
}
F(lattice10) {
    for (int k = 0; k < n; k++) {
        w16 s = x[k];
        for (int i = 10; i--;) { s = sat(s - mulrs(a[i], h[i])); h[i + 1] = sat(h[i] + mulrs(a[i], s)); }
        h[0] = s; y[k] = s;
    }
}
/* the state lives in the loop, and is wanted behind it */
F(ar_local) {
    w16 h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3], h4 = h[4], h5 = h[5], h6 = h[6], h7 = h[7];
    for (int k = 0; k < n; k++) {
        w16 s = x[k];
        s = sat(s - mulrs(a[0], h0)); s = sat(s - mulrs(a[1], h1)); s = sat(s - mulrs(a[2], h2)); s = sat(s - mulrs(a[3], h3));
        s = sat(s - mulrs(a[4], h4)); s = sat(s - mulrs(a[5], h5)); s = sat(s - mulrs(a[6], h6)); s = sat(s - mulrs(a[7], h7));
        h7 = h6; h6 = h5; h5 = h4; h4 = h3; h3 = h2; h2 = h1; h1 = h0; h0 = s; y[k] = s;
    }
    h[0] = h0; h[1] = h1; h[2] = h2; h[3] = h3; h[4] = h4; h[5] = h5; h[6] = h6; h[7] = h7;
}
/* 32 bits, four at once, products that wrap */
void ar32(const w32 *a, w32 *h, int n, const w32 *x, w32 *y) {
    for (int k = 0; k < n; k++) {
        w32 s = x[k];
        for (int i = 0; i < 4; i++) s = sat32((int64_t)s - (w32)((uint32_t)a[i] * (uint32_t)h[i]));
        h[3] = h[2]; h[2] = h[1]; h[1] = h[0]; h[0] = s; y[k] = s;
    }
}
"""
RUST = r"""
#![crate_type = "lib"]
#[inline(always)] fn mulrs(a: i16, b: i16) -> i16 { ((a as i32 * b as i32 + 0x4000) >> 15).clamp(-32768, 32767) as i16 }
#[inline(always)] fn ar8(a: &[i16; 8], h: &mut [i16; 8], x: &[i16], y: &mut [i16]) {
    for (x, y) in x.iter().zip(y) {
        let mut s = *x;
        for i in 0..8 { s = s.saturating_sub(mulrs(a[i], h[i])); }
        h.copy_within(0..7, 1);
        h[0] = s;
        *y = s;
    }
}
struct Lattice { r: [i16; 8], v: [i16; 9] }
impl Lattice {
    #[inline(always)] fn run(&mut self, x: &[i16], y: &mut [i16]) {
        for (x, y) in x.iter().zip(y.iter_mut()) {
            let mut s = *x;
            for i in (0..8).rev() {
                s = s.saturating_sub(mulrs(self.r[i], self.v[i]));
                self.v[i + 1] = self.v[i].saturating_add(mulrs(self.r[i], s));
            }
            self.v[0] = s;
            *y = s;
        }
    }
}
use core::slice::{from_raw_parts, from_raw_parts_mut};
#[unsafe(no_mangle)] pub unsafe extern "C" fn rs_ar8(a: &[i16; 8], h: &mut [i16; 8], n: i32, x: *const i16, y: *mut i16) {
    unsafe { ar8(a, h, from_raw_parts(x, n as usize), from_raw_parts_mut(y, n as usize)) }
}
#[unsafe(no_mangle)] pub unsafe extern "C" fn rs_lattice(r: &[i16; 8], v: &mut [i16; 9], n: i32, x: *const i16, y: *mut i16) {
    let mut l = Lattice { r: *r, v: *v };
    unsafe { l.run(from_raw_parts(x, n as usize), from_raw_parts_mut(y, n as usize)) }
    *v = l.v;
}
"""
IN_C = ("lattice", "analysis", "ar", "ar_apart", "ar_some", "ar_oldest", "fir", "ar_back", "ar6", "ar16", "lattice10", "ar_local", "ar32")
IN_RUST = ("rs_ar8", "rs_lattice")
DEAR = ("ar32",)  # proved and run here, and not planned: it would not gain enough
APART = ("ar_apart", "ar_some", *IN_RUST)  # it is not allowed to call them with areas that overlap


@once
def bitcode(which):
    """The module as the front end makes it"""
    d = WORK / which
    d.mkdir(parents=True, exist_ok=True)
    out = d / "raw.ll"
    if which == "c":
        (d / "x.c").write_text(C)
        T.run([CLANG, "-O3", "-march=x86-64-v3", "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-S", d / "x.c", "-o", out])
    else:
        (d / "x.rs").write_text(RUST)
        T.run(["rustc", "-O", "--edition=2021", "-Ctarget-cpu=x86-64-v3", "-Cno-prepopulate-passes", "-Cpanic=abort", "-Ccodegen-units=1", "--emit=llvm-ir", d / "x.rs", "-o", out])
    return out


def opt(source, *more, passes="default<O3>", sanitize=False, env=None):
    env = dict(env or {})
    if sanitize:
        env |= {"LD_PRELOAD": ":".join(T.run(["gcc", f"-print-file-name={x}"]).stdout.strip() for x in ("libasan.so", "libubsan.so")),
                "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1:detect_stack_use_after_return=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
    r = T.llvm("opt", f"-load-pass-plugin={wired(sanitize)}", f"-passes={passes}", source, *more, env=env)
    if r.stderr.strip():
        raise AssertionError(r.stderr[-3000:])


def looked(source, to, sanitize=False, contracts=True):
    """Survey and contracts of a module, in one run"""
    shutil.rmtree(to, ignore_errors=True)
    (to / "s").mkdir(parents=True), (to / "c").mkdir()
    more = {"EVIS_CONTRACT_OUT": to / "c", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks"} if contracts else {}
    opt(source, "-disable-output", sanitize=sanitize, env={"EVIS_SURVEY": to / "s", "EVIS_SURVEY_ENGINES": "vec", **more})
    return to


def modules(survey):
    return [json.loads(f.read_text()) for f in sorted((survey / "s/vec/fission").glob("*.json"))]


@once
def planned(which):
    """(survey, candidates, rows) of all that is proved about a module, also of loops that do not pay"""
    os.environ["EVIS_PLUGIN"] = str(wired())  # `kernels.evis_digest` reads what lies next to it
    machine.quiet()
    d = looked(bitcode(which), WORK / which / "look")
    found, _, rows = fission_planner.make(d / "c", d / "s/vec", JOBS, force=True)
    return d, found, rows


@once
def paid(which):
    """{function: why it is not planned if nobody forces it, "" if it is}"""
    d = planned(which)[0]
    return {r["function"]: r["why"] for r in fission_planner.make(d / "c", d / "s/vec", JOBS)[2]}


def lowered(source, survey, entries, to, sanitize=False):
    """The module with this plan, and the log"""
    plan = to / "plan.json"
    to.mkdir(parents=True, exist_ok=True)
    plan_schema.write_plan(plan, plan_schema.build_plan({"stage2_lowering": entries}, modules(survey)[0]["kernels"], "0" * 64))
    (to / "log").unlink(missing_ok=True)
    opt(source, "-S", "-o", to / "out.ll", passes="default<O3>,verify", sanitize=sanitize, env={"EVIS_PLAN": plan, "EVIS_LOG": to / "log"})
    return to / "out.ll", T.log(to / "log")


def unproved(survey, least=1, **params):
    """An entry for every loop that the plugin takes, for tests of the plugin alone"""
    out = []
    for m in modules(survey):
        for x in m["loops"]:
            if "turn" in x:
                lanes = json.loads(m["turns"][x.get("samples", x["turn"])]["text"])["lanes"]
                out.append(T.entry(x["function"], m["functions"][x["function"]], x["header"], "vec_lanes", hook=m["hook"], **{"fission": 1, "lanes": lanes, "turn_sha256": x["turn"], "min": least, **params}))
    return out


def library(ll, to):
    T.llvm("llc", "-O3", "-relocation-model=pic", "-filetype=obj", ll, "-o", f"{to}.o")
    T.run(["gcc", "-shared", "-Wl,--unresolved-symbols=ignore-all", f"{to}.o", "-o", f"{to}.so"])
    return Path(f"{to}.so")


@once
def libraries(which, always=False):
    """(what LLVM makes of it alone, the same with every proved loop lowered). `always`: also for runs that are shorter than the planner wants them"""
    survey, found, _ = planned(which)
    d = WORK / which / ("always" if always else "run")
    d.mkdir(parents=True, exist_ok=True)
    T.llvm("opt", "-passes=default<O3>", "-S", bitcode(which), "-o", d / "plain.ll")
    rows = fission_planner.entries(found)
    out, log = lowered(bitcode(which), survey, [{**e, "params": {**e["params"], "min": 1}} for e in rows] if always else rows, d)
    assert sum(a == "lowered" for x in log.values() for _, a, _ in x) == len(found), log
    return library(d / "plain.ll", d / "plain"), library(out, d / "lowered")


DRIVER = r"""
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef void (*fn)(const void *, void *, int, const void *, void *);
static uint64_t seed = 88172645463325252ull;
static uint32_t rnd(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed >> 20; }
static int w, unit;
static int32_t pick(int mode) {
    static const int32_t e16[] = {-32768, -32767, 32767, 32766, 0, 1, -1, 16384, -16384}, e32[] = {INT32_MIN, INT32_MAX, INT32_MIN + 1, 65536, 0, 1, -1, 46341, -65536};
    int32_t x = w == 16 ? (int16_t)rnd() : (int32_t)(rnd() << 16 ^ rnd());
    return mode == 1 || (mode == 2 && (rnd() & 1)) ? (w == 16 ? e16 : e32)[rnd() % 9] : mode == 3 ? x / 8 : x;
}
static void put(char *m, int i, int32_t x) { memcpy(m + i * unit, &x, unit); }
static int compare(fn f, fn g, const char *name, long rounds, int apart) {
    long wrong = 0, fast = 0, corner = 0;
    enum { ALL = 500 };
    static char a[ALL * 4], b[ALL * 4];
    for (long q = 0; q < rounds; q++) {
        int mode = q % 4, n = q % 32 == 9 ? 0 : 1 + rnd() % 60, clean = q & 4, C = 8, H = 40, X = 80, Y = 200, hit = 0;
        for (int i = 0; i < ALL; i++) put(a, i, pick(mode));
        for (int i = 0; i < 16; i++) {
            int32_t c = pick(mode);
            if (clean && w == 16 && c == -32768) c = -32767;
            hit |= w == 16 && c == -32768;
            put(a, C + i, c);
        }
        int lies = apart ? 0 : rnd() % 12;
        if (lies == 1) Y = X;
        if (lies == 2) Y = X + (int)(rnd() % 21) - 10;
        if (lies == 3) H = X + rnd() % 70 - 9;
        if (lies == 4) Y = H + rnd() % 19 - 9;
        if (lies == 5) Y = C + rnd() % 17 - 8;
        if (lies == 6) H = C + rnd() % 17 - 8;
        memcpy(b, a, sizeof a);
        f(a + C * unit, a + H * unit, n, a + X * unit, a + Y * unit);
        g(b + C * unit, b + H * unit, n, b + X * unit, b + Y * unit);
        fast += n && !hit && lies < 2, corner += hit;
        if (memcmp(a, b, sizeof a)) { if (!wrong++) fprintf(stderr, "%s: round %ld, n %d, lies %d\n", name, q, n, lies); }
    }
    printf("%s %ld %ld %ld %ld\n", name, rounds, wrong, fast, corner);
    return wrong != 0;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static int order(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }
static void measure(fn f, fn g, const char *name, int runs) {
    static const int ns[] = {4, 13, 40, 160};
    static const int16_t c16[16] = {-9000, 4000, -2500, 1500, -900, 600, -300, 150, -80, 40, -20, 10, -5, 3, -2, 1};
    static const int32_t c32[8] = {-3, 2, -1, 1};
    static int32_t x[1100], y[1100], h[32];
    static double t[2][99];
    for (int i = 0; i < 1100; i++) put((char *)x, i, (int16_t)rnd() / 16);
    for (int k = 0; k < 4; k++) {
        int n = ns[k], calls = 120000 / n;
        for (int q = -1; q < runs; q++) for (int s = 0; s < 2; s++) {
            memset(h, 0, sizeof h);
            double from = now();
            for (int i = 0; i < calls; i++) (s ? g : f)(w == 16 ? (const void *)c16 : c32, h, n, x, y);
            if (q >= 0) t[s][q] = (now() - from) / ((double)calls * n);
        }
        qsort(t[0], runs, sizeof(double), order), qsort(t[1], runs, sizeof(double), order);
        printf("%s %d %.4f %.4f %.4f %.4f %.4f %.4f\n", name, n, t[0][runs / 2], t[0][0], t[0][runs - 1], t[1][runs / 2], t[1][0], t[1][runs - 1]);
    }
}
int main(int argc, char **argv) { /* compare|time PLAIN LOWERED COUNT name[:w][!].. */
    void *p = dlopen(argv[2], RTLD_NOW), *l = dlopen(argv[3], RTLD_NOW);
    if (!p || !l) { puts(dlerror()); return 2; }
    int bad = 0;
    for (int i = 5; i < argc; i++) {
        int apart = strchr(argv[i], '!') != 0;
        w = strstr(argv[i], ":32") ? 32 : 16, unit = w / 8;
        argv[i][strcspn(argv[i], ":!")] = 0;
        fn f = (fn)dlsym(p, argv[i]), g = (fn)dlsym(l, argv[i]);
        if (!f || !g || f == g) { puts("no function"); return 2; }
        if (*argv[1] == 'c') bad |= compare(f, g, argv[i], atol(argv[4]), apart); else measure(f, g, argv[i], atoi(argv[4]));
    }
    return bad;
}
"""


@once
def driver():
    (WORK / "driver.c").write_text(DRIVER)
    T.run([CLANG, "-O2", "-w", WORK / "driver.c", "-o", WORK / "driver", "-ldl"])
    return WORK / "driver"


def named(which):
    return [n + (":32" if n == "ar32" else "") + ("!" if n in APART else "") for n in (IN_C if which == "c" else IN_RUST)]


def answers(queries):
    """{name: what Bitwuzla and Z3 say to it}, each question to both of them. `solver.decide` would find some models without any solver."""
    said = {}
    for name, text in solver.as_text([(n, q) for n, q in queries]):
        d = solver.dual(text)
        said[name] = d["bitwuzla"], d["z3"]
    return said


def text_of(which, name):
    """(text of the turn, machine code of the turn, of the test in front, LLVM IR of both)"""
    survey = planned(which)[0]
    for f in sorted((survey / "s/vec/fission").glob("*.json")):
        m = json.loads(f.read_text())
        for x in m["loops"]:
            if x["function"] == name and "turn" in x:
                t = m["turns"][x.get("samples", x["turn"])]
                codes, bodies = F.compiled(f.with_suffix(".ll"), set(t["samples"].values()) & set(F.bodies(f.with_suffix(".ll")))), F.bodies(f.with_suffix(".ll"))
                a, b = t["samples"]["turn"], t["samples"]["enter"]
                return t["text"], (a, codes[a]), (b, codes[b]), (bodies[a], bodies[b])
    raise AssertionError(f"no turn of {name}")


# -- tests ----------------------------------------------------------------------------------------------------------------------------------

class Sources(unittest.TestCase):
    def test_words(self):
        mine = [ROOT / "llvm-plugin/evis/evis_vec_fission.h", ROOT / "llvm-plugin/evis/evis_vec_fission.cpp", TOOLS / "pare_opt_x86_ext/fission_planner.py", TOOLS / "pare_opt_x86_ext/fission_proofs.py", Path(__file__)]
        for p in mine:
            text = p.read_text()
            self.assertNotRegex(text, "[\u2013\u2014]", p.name)

    def test_compiles_without_warnings(self):
        """`wired` compiles everything with -Wall -Wextra -Werror, and a warning of any kind is an error there"""
        self.assertIn("-Werror", (ROOT / "llvm-plugin/build_evis.sh").read_text())
        self.assertTrue(wired().is_file())


class Corner(unittest.TestCase):
    def test_both_solvers(self):
        machine.quiet()
        r = F.corner()
        self.assertTrue(r["proved"], r)
        self.assertGreaterEqual(r["queries"], 33)

    def test_without_the_question_both_find_it(self):
        """The rounded product with saturation is not vpmulhrsw. There is one pair of numbers, and both solvers find it."""
        _, lanes = F.product()
        x, y, r = lanes[3]
        wrong = r != F.OPS["mulrs_sat"](x, y)
        low = bv(1 << 15, 16)
        said = answers([("all pairs", wrong), ("another pair", conj(wrong, z.Not(conj(x == low, y == low)))), ("one is known", conj(wrong, y != low))])
        self.assertEqual(said, {"all pairs": ("sat", "sat"), "another pair": ("unsat", "unsat"), "one is known": ("unsat", "unsat")})

    def test_wrong_rounding(self):
        """No rounding at all, a bias that is too large by one, and one that is too small by one"""
        _, lanes = F.product()
        x, y, r = lanes[0]
        wide = z.SignExt(16, x) * z.SignExt(16, y)
        given = [x != bv(1 << 15, 16)]
        bad = {f"bias {k}": conj(*given, r != z.Extract(15, 0, (wide + bv(k, 32)) >> bv(15, 32))) for k in (0, 0x3FFF, 0x4001, 0x4000)}
        said = answers(list(bad.items()))
        self.assertEqual(said, {**{f"bias {k}": ("sat", "sat") for k in (0, 0x3FFF, 0x4001)}, "bias 16384": ("unsat", "unsat")})

    def test_every_pair_on_this_processor(self):
        d = WORK / "corner"
        d.mkdir(parents=True, exist_ok=True)
        (d / "x.c").write_text(r"""
#include <immintrin.h>
#include <stdio.h>
int main(void) {
    long wrong = 0, x = 0, y = 0;
    const __m256i step = _mm256_set_epi16(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0), half = _mm256_set1_epi32(16384);
    for (int a = -32768; a < 32768; a++) {
        const __m256i A = _mm256_set1_epi16(a), wide = _mm256_set1_epi32(a);
        for (int b = -32768; b < 32768; b += 16) {
            const __m256i B = _mm256_add_epi16(_mm256_set1_epi16(b), step);
            __m256i l = _mm256_mullo_epi32(wide, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(B))), h = _mm256_mullo_epi32(wide, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(B, 1)));
            l = _mm256_srai_epi32(_mm256_add_epi32(l, half), 15), h = _mm256_srai_epi32(_mm256_add_epi32(h, half), 15);
            const __m256i want = _mm256_permute4x64_epi64(_mm256_packs_epi32(l, h), 0xD8); /* saturates */
            const unsigned same = _mm256_movemask_epi8(_mm256_cmpeq_epi16(_mm256_mulhrs_epi16(A, B), want));
            if (same != 0xFFFFFFFFu) wrong += __builtin_popcount(~same) / 2, x = a, y = b + __builtin_ctz(~same) / 2;
        }
    }
    printf("%ld %ld %ld\n", wrong, x, y);
}
""")
        T.run([CLANG, "-O2", "-mavx2", d / "x.c", "-o", d / "x"])
        self.assertEqual(T.run([d / "x"]).stdout.split(), ["1", "-32768", "-32768"])


class Proofs(unittest.TestCase):
    def all_of(self, which, names):
        _, found, rows = planned(which)
        by = {r["function"]: r for r in rows}
        for name in names:
            with self.subTest(name):
                r = by[name]
                self.assertEqual(r["why"], "")
                self.assertGreater(r["turn_proof"]["queries"], 3)
                self.assertEqual([p["name"].split()[0] for p in r["proofs"]], ["hazard", "block", "entrance", "frozen", "frozen", "corner"])
                self.assertTrue(all(p["proved"] for p in r["proofs"]))
        self.assertEqual(sorted(c.function for c in found), sorted(names))
        for c in found:
            self.assertEqual(sorted(c.params), ["fission", "lanes", "min", "turn_sha256"])
            self.assertEqual(paid(which)[c.function], "not cheaper" if c.function in DEAR else "")
            if c.function not in DEAR:
                self.assertGreaterEqual(c.cost.steady, fission_planner.GAIN)
                self.assertLessEqual(c.params["min"], 13)  # gsm_speech has runs of 13 turns

    def test_c(self):
        self.all_of("c", IN_C)

    def test_rust(self):
        self.all_of("rust", IN_RUST)


class Mutants(unittest.TestCase):
    """Each of them is one mistake that somebody could make in the plugin, in its text or in its code."""

    def refuted(self, queries, *names):
        said = answers(queries)
        found = [n for n, a in said.items() if a == ("sat", "sat")]
        self.assertTrue(found, said)
        self.assertFalse([n for n, a in said.items() if sorted(a) == ["sat", "unsat"]], "the solvers do not agree")
        for name in names:
            self.assertTrue(any(name in n for n in found), (name, said))
        return said

    def whole(self, text, code, facts=True):
        """The questions about a block as they are, without any cuts"""
        turn = F.Turn(text)
        _, _, roots, leaves = F.ran(turn, *code)
        return F.Cuts(turn, roots, leaves, given=[g for _, g in F.least_never(turn, leaves.get)] if facts else []).whole()

    def changed(self, text, change):
        d = json.loads(text)
        change(d)
        return json.dumps(d)

    def test_the_corner_without_a_guard(self):
        """The coefficients are not asked: -32768 * -32768 is 32767 in the program and -32768 in the machine"""
        text, code, *_ = text_of("c", "ar")
        self.assertEqual(len(json.loads(text)["not_least"]), 8)
        self.refuted([q for q in self.whole(text, code, facts=False) if "area 2 byte 0" in q[0]])
        bare = self.changed(text, lambda d: d.update(not_least=[]))
        self.assertFalse(solver.conclude("bare", lambda: F.block_queries(F.Turn(bare), *code), {}).verified)

    def test_the_test_in_front_forgets_the_corner(self):
        """`analysis` has no coefficient to ask about, so its test does not. For a turn that needs that it is not enough."""
        text, _, enter, _ = text_of("c", "ar_oldest")
        need = self.changed(text, lambda d: d.update(not_least=[i for i, n in enumerate(d["nodes"]) if n["op"] == "cell" and n["object"] == 1][:1]))
        self.assertEqual(json.loads(text)["not_least"], [])
        self.refuted(list(F.entrance_queries(F.Turn(need), *enter)), "is not the least")

    def test_wrong_rounding(self):
        """The program cuts off, the machine rounds"""
        text, code, *_ = text_of("c", "ar")

        def cut(d):
            for n in d["nodes"]:
                n["op"] = {"mulrs_sat": "mulq"}.get(n["op"], n["op"])
        self.refuted([q for q in self.whole(self.changed(text, cut), code) if "area 2 byte 0" in q[0]])

    def test_another_order(self):
        """Saturating sums do not commute: the last two products of the chain the other way round"""
        text, code, *_ = text_of("c", "fir")

        def swap(d):
            last, other = [n for n in d["nodes"] if n["op"] == "mulrs_sat"][-2:]
            for i, j in zip(last["a"], other["a"]):
                x, y = d["nodes"][i], d["nodes"][j]
                self.assertEqual((x["op"], x["object"]), (y["op"], y["object"]))
                x["off"], y["off"] = y["off"], x["off"]
        out = json.loads(text)["outs"][0]
        self.refuted([q for q in self.whole(self.changed(text, swap), code) if f"area {out[0]} byte {out[1]}" in q[0]])

    def test_a_lane_that_needs_another_lane(self):
        """The new state of the lattice needs the sums of this turn. All at once in front of the chain it would find those of the last one."""
        text, *_ = text_of("c", "lattice")

        def early(d):
            kinds = [s["kind"] for s in d["steps"]]
            self.assertEqual(kinds, ["pack", "ladder", "pack", "pack"])
            d["steps"].insert(1, d["steps"].pop(2))
        self.refuted(list(F.hazard_queries(F.Turn(self.changed(text, early)))), "step 1")
        self.assertTrue(F.hazard(text)["proved"])

    def test_a_chain_in_one_step(self):
        """The links of a chain as lanes of one vector: each needs the one before it"""
        text, *_ = text_of("c", "ar")

        def flat(d):
            s = d["steps"][1]
            links = s["links"]
            first = [s["first"], *(to for *_, to in links[:-1])]
            d["steps"][1] = {"kind": "pack", "op": "ssubs", "mend": False, "a": first, "b": [p for _, p, _ in links], "nodes": [to for *_, to in links]}
        self.refuted(list(F.hazard_queries(F.Turn(self.changed(text, flat)))), "step 1")

    def test_areas_that_overlap(self):
        """`ar_some` is the same loop, and its program promises that nobody writes its input. Its test in front does not ask about that, and for `ar` that is wrong."""
        text, _, enter, _ = text_of("c", "ar")
        other, _, careless, _ = text_of("c", "ar_some")
        self.assertTrue(all(ask for *_, ask in json.loads(text)["apart"]))
        self.assertFalse(all(ask for *_, ask in json.loads(other)["apart"]))
        self.assertEqual({**json.loads(text), "apart": 0}, {**json.loads(other), "apart": 0})
        self.assertFalse(any(ask for *_, ask in json.loads(text_of("c", "ar_apart")[0])["apart"]))
        self.refuted([q for q in F.entrance_queries(F.Turn(text), *careless) if "/apart" in q[0]], "apart")

        def silent(d):
            d["apart"] = d["apart"][1:]
        with self.assertRaises(solver.Reject):  # and nobody may forget a pair in the text
            F.Turn(self.changed(text, silent))

    def test_too_many_turns(self):
        """One turn more than the loop has"""
        text, _, enter, _ = text_of("c", "ar_oldest")

        def more(d):
            d["trip"]["limit"]["c"] = "1"
        self.refuted(list(F.entrance_queries(F.Turn(self.changed(text, more)), *enter)), "turns")

    def test_a_number_that_is_not_frozen(self):
        """Without `freeze` the coefficient that is looked at in front and the one in the loop may be two numbers"""
        self.assertEqual(answers(F.once_queries(True)), {"looked at twice": ("unsat", "unsat")})
        self.refuted(list(F.once_queries(False)))
        *_, bodies = text_of("c", "ar")
        for body in bodies:
            self.assertTrue(F.frozen(body)["proved"])
            first = re.search(r"(%\S+) = freeze (<[^>]*>|\S+) (%\S+)", body)
            bad = re.sub(re.escape(first[1]) + r"(?![\w.])", lambda _: first[3], body.replace(first[0], ""))
            self.assertNotEqual(bad, body)
            self.assertFalse(F.frozen(bad)["proved"])
            self.assertFalse(F.frozen(re.sub(r" = (add|sub) ", r" = \1 nsw ", body, count=1) if re.search(" = (add|sub) ", body) else body + "\n %x = add nsw i16 0, 0")["proved"])

    def test_the_contract_of_another_loop(self):
        """One coefficient less, the other sign, another order: the text is not that of the loop"""
        survey, *_ = planned("c")
        m = modules(survey)[0]
        by = {x["function"]: x for x in m["loops"] if "turn" in x}
        known = {c["metadata"]["function"]: c for c in schema.load(survey / "c", check=False).contracts if c["kind"] == "loop"}
        for loop, other in (("ar", "ar6"), ("ar", "ar_oldest"), ("lattice", "analysis")):
            with self.subTest(loop=loop, other=other):
                facts, why = F.check(known[loop], by[other]["about"], m["turns"][by[other]["turn"]]["text"])
                self.assertIsNone(facts)
                self.assertTrue(why)

    def test_one_wrong_node(self):
        """Every single operation of the text matters: the contract refutes each change of one"""
        survey, *_ = planned("c")
        m = modules(survey)[0]
        x = next(x for x in m["loops"] if x["function"] == "ar_oldest")
        c = next(c for c in schema.load(survey / "c", check=False).contracts if c["kind"] == "loop" and c["metadata"]["function"] == "ar_oldest")
        text = m["turns"][x["turn"]]["text"]
        self.assertIsNotNone(F.check(c, x["about"], text)[0])
        ops = [i for i, n in enumerate(json.loads(text)["nodes"]) if "a" in n]
        for i in (ops[0], ops[len(ops) // 2], ops[-1]):
            def other(d, i=i):
                d["nodes"][i]["op"] = {"mulq": "mulhs", "sadds": "add"}[d["nodes"][i]["op"]]
            with self.subTest(i):
                facts, why = F.check(c, x["about"], self.changed(text, other))
                self.assertIsNone(facts)
                self.assertIn("something else", why)


NOT = r"""
typedef short w16;
static inline w16 sat(int x) { return x > 32767 ? 32767 : x < -32768 ? -32768 : x; }
/* why each of them is left alone stands in `Refused.WHY` */
void floats(const float *restrict a, float *restrict h, int n, const float *restrict x, float *restrict y) {
    for (int k = 0; k < n; k++) { float s = x[k]; for (int i = 0; i < 8; i++) s -= a[i] * h[i]; for (int i = 7; i; i--) h[i] = h[i - 1]; h[0] = y[k] = s; }
}
void float_lattice(const float *restrict a, float *restrict h, int n, const float *restrict x, float *restrict y) {
    for (int k = 0; k < n; k++) { float s = x[k]; for (int i = 8; i--;) { s -= a[i] * h[i]; h[i + 1] = h[i] + a[i] * s; } h[0] = y[k] = s; }
}
void uneven(const w16 *restrict a, volatile w16 *restrict h, int n, const w16 *restrict x, w16 *restrict y) {
    for (int k = 0; k < n; k++) { int s = x[k]; for (int i = 0; i < 8; i++) s = sat(s - (w16)((a[i] * h[i]) >> 15)); h[0] = s; y[k] = s; }
}
void sometimes(const w16 *restrict a, w16 *restrict h, int n, const w16 *restrict x, w16 *restrict y) {
    for (int k = 0; k < n; k++) { int s = x[k]; for (int i = 0; i < 8; i++) s = sat(s - (w16)((a[i] * h[i]) >> 15)); if (s > 5) h[k & 7] = s; y[k] = s; }
}
int early(const w16 *restrict a, w16 *restrict h, int n, const w16 *restrict x, w16 *restrict y) {
    for (int k = 0; k < n; k++) { int s = x[k]; for (int i = 0; i < 8; i++) s = sat(s - (w16)((a[i] * h[i]) >> 15)); h[7] = h[3]; h[3] = h[0]; h[0] = s; if (s == 77) return k; y[k] = s; }
    return -1;
}
void only_a_chain(const w16 *restrict a, w16 *restrict h, int n, const w16 *restrict x, w16 *restrict y) {
    for (int k = 0; k < n; k++) { int s = x[k]; for (int i = 0; i < 8; i++) s = sat(s - h[i]); h[0] = s; y[k] = s; }
}
void nothing_carried(const w16 *restrict a, w16 *restrict h, int n, const w16 *restrict x, w16 *restrict y) {
    for (int k = 0; k < n; k++) y[k] = sat(x[k] - a[0]);
}
void two_sizes(const w16 *restrict a, char *restrict h, int n, const w16 *restrict x, w16 *restrict y) {
    for (int k = 0; k < n; k++) { int s = x[k]; for (int i = 0; i < 8; i++) s = sat(s - (w16)((a[i] * *(w16 *)(h + i)) >> 15)); *(w16 *)h = s; y[k] = s; }
}
__attribute__((minsize)) void small(const w16 *restrict a, w16 *restrict h, int n, const w16 *restrict x, w16 *restrict y) {
    for (int k = 0; k < n; k++) { int s = x[k];
        s = sat(s - (w16)((a[0] * h[0]) >> 15)); s = sat(s - (w16)((a[1] * h[1]) >> 15)); s = sat(s - (w16)((a[2] * h[2]) >> 15)); s = sat(s - (w16)((a[3] * h[3]) >> 15));
        h[3] = h[2]; h[2] = h[1]; h[1] = h[0]; h[0] = s; y[k] = s; }
}
"""


class Refused(unittest.TestCase):
    NAMES = ("floats", "float_lattice", "uneven", "sometimes", "early", "only_a_chain", "nothing_carried", "two_sizes", "small")

    def test_all_of_them(self):
        d = WORK / "not"
        d.mkdir(parents=True, exist_ok=True)
        (d / "x.c").write_text(NOT)
        T.run([CLANG, "-w", "-O3", "-march=x86-64-v3", "-fno-vectorize", "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-S", d / "x.c", "-o", d / "raw.ll"])
        survey = looked(d / "raw.ll", d / "look", contracts=False)
        said = {x["function"]: x.get("why") for m in modules(survey) for x in [*m["loops"], *m.get("refused", ())]}
        for name in self.NAMES:
            with self.subTest(name):
                self.assertTrue(said.get(name), said.get(name, "not looked at"))
        self.assertIn("no numbers of 16 or 32 bits", said["floats"])  # docs/w4_fission_report.md: they do not gain enough

    def test_an_entry_that_is_not_right(self):
        """Another turn, another number of lanes, no minimum: the loop stays as it is, and the log says why"""
        survey = planned("c")[0]
        for name, change in (("turn", {"turn_sha256": "0" * 64}), ("lanes", {"lanes": 16}), ("least", {"min": 0})):
            with self.subTest(name):
                rows = [e for e in unproved(survey, **change) if e["function"] == "ar"]
                out, log = lowered(bitcode("c"), survey, rows, WORK / f"not-{name}")
                self.assertTrue(log["ar"] and all(a != "lowered" and why for _, a, why in log["ar"]), log)
                self.assertNotIn("evis.fission", out.read_text())


class Runs(unittest.TestCase):
    ROUNDS = 200_000

    def same(self, which):
        r = T.run([driver(), "compare", *libraries(which, always=True), self.ROUNDS, *named(which)], ok=False)
        rows = [line.split() for line in r.stdout.splitlines()]
        self.assertEqual((r.returncode, len(rows)), (0, len(named(which))), r.stdout + r.stderr)
        for name, rounds, wrong, fast, corner in rows:
            with self.subTest(name):
                self.assertEqual(int(wrong), 0)
                self.assertGreater(int(fast), self.ROUNDS // 8)  # through the fast loop
                self.assertTrue(name == "ar32" or int(corner) > self.ROUNDS // 10)  # with a coefficient of -32768

    def test_c(self):
        self.same("c")

    def test_rust(self):
        self.same("rust")

    def test_sanitizers(self):
        """The plugin with ASan and UBSan, in `opt`: it finds nothing, and makes the same survey and the same code"""
        for which in ("c", "rust"):
            with self.subTest(which):
                d = WORK / which / "sanitized"
                survey = planned(which)[0]
                again = looked(bitcode(which), d, sanitize=True, contracts=False)
                self.assertEqual([{k: v for k, v in m.items() if k != "kernels"} for m in modules(again)], [{k: v for k, v in m.items() if k != "kernels"} for m in modules(survey)])
                mine, theirs = (lowered(bitcode(which), s, unproved(s), d / name, sanitize=name == "asan") for s, name in ((again, "asan"), (survey, "release")))
                self.assertEqual(mine[0].read_text(), theirs[0].read_text())
                self.assertEqual(mine[1], theirs[1])


class Speed(unittest.TestCase):
    """By the clock, the two sides in turns. The numbers of the report come from a quiet machine; this only has to notice when nothing is gained."""

    def test_clock(self):
        for which in ("c", "rust"):
            r = T.run([driver(), "time", *libraries(which), 15, *(n for n in named(which) if n.split(":")[0] not in DEAR)])
            for line in r.stdout.splitlines():
                name, n, *t = line.split()
                old, new = float(t[1]), float(t[4])  # the fastest of 15: others may use the machine as well
                print(f"    {name:10} n={n:4} {float(t[0]):7.3f} -> {float(t[3]):6.3f} ns/sample, best {old:7.3f} -> {new:6.3f} = {old / new:.2f}x", file=sys.stderr)
                if int(n) >= 40:
                    with self.subTest(name, n=n):
                        self.assertGreater(old / new, 1.25 if "lattice" in name else 1.0)


class Speech(unittest.TestCase):
    FLAGS = ["-w", "-O3", "-march=x86-64-v3", "-mtune=native", "-ffunction-sections", "-std=gnu17", "-DNDEBUG", "-DSASR", "-DNeedFunctionPrototypes=1", "-fwrapv", f"-I{SPEECH}/inc", f"-I{SPEECH}/src", f"-I{MAIN}"]

    def test_the_whole_program(self):
        if not SPEECH.is_dir():
            self.skipTest("the sources of gsm are not here")
        os.environ["EVIS_PLUGIN"] = str(wired())
        d = WORK / "speech"
        d.mkdir(parents=True, exist_ok=True)
        others = [*(SPEECH / f"src/{x}.c" for x in ("add", "decode", "gsm_create", "gsm_destroy", "long_term", "rpe", "table")), MAIN / "gsm_speech.c"]
        T.together(*(lambda p=p: T.run([CLANG, *self.FLAGS, "-c", p, "-o", d / f"{p.stem}.o"]) for p in others))
        T.run([CLANG, *self.FLAGS, "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-S", SPEECH / "src/short_term.c", "-o", d / "raw.ll"])
        survey = looked(d / "raw.ll", d / "look")
        found, _, rows = fission_planner.make(survey / "c", survey / "s/vec", JOBS)
        self.assertTrue({"Short_term_synthesis_filtering"} <= {c.function for c in found}, [(r["function"], r["why"]) for r in rows])
        T.llvm("opt", "-passes=default<O3>", "-S", d / "raw.ll", "-o", d / "plain.ll")
        out, log = lowered(d / "raw.ll", survey, fission_planner.entries(found), d / "lowered")
        self.assertEqual({a for x in log.values() for _, a, _ in x}, {"lowered"}, log)
        for name, ll in (("plain", d / "plain.ll"), ("fast", out)):
            T.llvm("llc", "-O3", "-relocation-model=pic", "-function-sections", "-filetype=obj", ll, "-o", d / f"{name}-short_term.o")
            T.run([CLANG, *(d / f"{p.stem}.o" for p in others), d / f"{name}-short_term.o", "-o", d / name, "-lm"])
        said, times = {"plain": set(), "fast": set()}, {"plain": [], "fast": []}
        for _ in range(12):
            for name in times:
                r = T.run([d / name, "gsm_speech"], {"REPS": 60})  # stdout: checksum, stderr: name and nanoseconds
                said[name].add(r.stdout)
                times[name].append(float(r.stderr.split()[1]) / 1000)
        self.assertEqual(said["plain"], said["fast"])
        self.assertEqual(len(said["plain"]), 1)
        self.assertRegex(next(iter(said["plain"])), r"\b[0-9a-f]{16}\b")
        old, new = (min(times[k]) for k in ("plain", "fast"))
        print(f"    gsm_speech, {len(found)} loops: median {statistics.median(times['plain']):.1f} -> {statistics.median(times['fast']):.1f} us, best {old:.1f} -> {new:.1f} = {old / new:.2f}x", file=sys.stderr)
        self.assertGreater(old / new, 1.25)


def setUpModule():
    WORK.mkdir(parents=True, exist_ok=True)


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)  # made by this process, see WORK


if __name__ == "__main__":
    unittest.main(verbosity=2)
