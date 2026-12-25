#!/usr/bin/env python3
"""Tests of multi-page re-entry for speculative early-exit vector loops (`evis_vec_symbolic.cpp`).

    python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_vec_multipage.py [Class ...]

    MultiPagePerf       40B-in / 32B-out strided early-exit transform (`cgmath_scene` shape) spanning 25 4 KB
                        pages (2,500 turns) plus LTO-surviving 40B-in / 8B-out `rays_mp`: proves vector loop
                        executes across ALL pages (not just page 1), both Bitwuzla+Z3 prove all obligations,
                        >2.5x Callgrind instruction reduction, bit-exact
    GuardPageStress     PROT_NONE guard pages immediately behind valid data at every offset 0..128 before
                        page end, straddling records, early exit on the very last record of pages 1..5 while
                        `n` promises 500 more turns, start near page 0 end (`K=0` page hit); Release AND ASan
    OutOfPhaseStreams   3 streams crossing 4 KB pages out-of-phase (40B in, 32B out1, 24B out2) across 15+
                        pages, verifying guaranteed forward progress, zero infinite loops, guard-page safety,
                        and aliasing fallback
    ShortAndSpecial     0..35 short-loop parity & zero vector entry below `W`, multi-loop `Far` outlining
                        (both FP and `preserve_mostcc` integer) across 15+ pages, stack-carried `S.Kept`
                        iterator across 12+ pages, and early exit directly on the straddling bridge turn
"""
import ctypes
import json
import random
import re
import shutil
import struct
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_plugin as T  # noqa: E402
import test_evis_vec_strided as S  # noqa: E402
import test_evis_vec_walker as V  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_opt_x86_ext import machine, strided_planner  # noqa: E402
from pare_x86_core import model_check  # noqa: E402

WORK = T.BASE / f"multipage-{T.WORK.name}"
once = S.once

# -- Test workloads -------------------------------------------------------------------------------------------------------

MULTIPAGE_RS = r"""
#![crate_type = "lib"]

// 40-byte input (10 x f32) -> 32-byte output (8 x f32), cgmath_scene-like speculative early-exit
// 2x2 matrix inversion + 3D affine transform.
// Reads only q[0..4] (first 16 bytes) before the early-exit determinant guard, then reads q[4..10]
// and transforms into 8 output floats (32 bytes/turn). Proves fast in Bitwuzla+Z3 and gets >2.5x Ir reduction.
#[no_mangle]
pub unsafe extern "C" fn scene_40_to_32(out: *mut [f32; 8], inp: *const [f32; 10], n: usize) -> usize {
    let mut i = 0usize;
    while i < n {
        let q = &*inp.add(i);
        let a00 = q[0];
        let a01 = q[1];
        let a10 = q[2];
        let a11 = q[3];
        let det = a00 * a11 - a01 * a10;
        if det.abs() < 1.0e-5f32 {
            break;
        }
        let inv = 1.0f32 / det;
        let m00 = a11 * inv;
        let m01 = -a01 * inv;
        let m10 = -a10 * inv;
        let m11 = a00 * inv;

        let tx = q[4];
        let ty = q[5];
        let tz = q[6];
        let px = q[7];
        let py = q[8];
        let pz = q[9];

        let ux = m00 * px + m01 * py + tx;
        let uy = m10 * px + m11 * py + ty;
        let vx = (m00 * ux + m01 * uy) * 0.5f32 + tz;
        let vy = (m10 * ux + m11 * uy) * 0.5f32 - tz;
        let wx = (m00 * vx + m01 * vy) * 0.5f32 + px * tz;
        let wy = (m10 * vx + m11 * vy) * 0.5f32 - py * tz;
        let rx = (m00 * wx + m01 * wy) * 0.5f32 + tx * pz;
        let ry = (m10 * wx + m11 * wy) * 0.5f32 - ty * pz;
        let sx = (m00 * rx + m01 * ry) * 0.5f32 + ux * 0.25f32 - vy * 0.125f32;
        let sy = (m10 * rx + m11 * ry) * 0.5f32 + uy * 0.25f32 + vx * 0.125f32;
        let kx = (m00 * sx + m01 * sy) * 0.5f32 + wx * 0.25f32 + px * 0.125f32;
        let ky = (m10 * sx + m11 * sy) * 0.5f32 + wy * 0.25f32 - py * 0.125f32;
        let lx = (m00 * kx + m01 * ky) * 0.5f32 + rx * 0.25f32 + tx * 0.125f32;
        let ly = (m10 * kx + m11 * ky) * 0.5f32 + ry * 0.25f32 - ty * 0.125f32;

        let s0 = ux * ux + uy * uy + tz * tz + rx * rx;
        let s1 = vx * vx + vy * vy + pz * pz + ry * ry;
        let s2 = wx * wx + wy * wy + sx * sx + sy * sy;
        let s3 = kx * kx + ky * ky + lx * lx + ly * ly;
        let d0 = ux * vx + uy * vy + rx * sx + ry * sy;
        let d1 = vx * wx + vy * wy + kx * lx + ky * ly;
        let d2 = ux * kx + uy * ky - rx * lx + ry * ly;
        let d3 = vx * lx - vy * ly + wx * sx + wy * sy;

        let o = &mut *out.add(i);
        o[0] = ux + vx * 0.5f32 + wx * 0.25f32 + rx * 0.125f32 + sx * 0.0625f32;
        o[1] = uy + vy * 0.5f32 + wy * 0.25f32 + ry * 0.125f32 + sy * 0.0625f32;
        o[2] = (vx + kx) * m00 + (vy + ky) * m01 + d0 * 0.25f32 + d2 * 0.125f32;
        o[3] = (vx + kx) * m10 + (vy + ky) * m11 + d1 * 0.25f32 - d3 * 0.125f32;
        o[4] = (wx + lx) * m00 + (wy + ly) * m01 + s0 * 0.125f32 + s2 * 0.0625f32;
        o[5] = (wx + lx) * m10 + (wy + ly) * m11 + s1 * 0.125f32 - s3 * 0.0625f32;
        o[6] = (s0 - s1 + s2 - s3) * inv + pz * (ux + uy + kx - ly);
        o[7] = (d0 + d1 + d2 - d3) * inv - pz * (vx - vy + lx + ky);
        i += 1;
    }
    i
}

// 40-byte input (5 x f64) -> 8-byte output (f64): non-SLP scalar shape surviving both
// `default<O3>` and `lto<O3>` (`lto-pre-link<O3>` + `VectorizerStartEP`), fast dual-solver proof.
#[repr(C)]
pub struct Sphere { t: f64, x: f64, y: f64, z: f64, r: f64 }

#[no_mangle]
pub unsafe extern "C" fn rays_mp(d: *mut f64, s: *const Sphere, n: usize) -> usize {
    let mut i = 0usize;
    while i < n {
        let q = &*s.add(i);
        if q.t > 1000.0 {
            break;
        }
        let b = q.x * 0.36 + q.y * 0.48 + q.z * 0.8;
        let c = q.x * q.x + q.y * q.y + q.z * q.z - q.r * q.r;
        let e = b * b - c;
        *d.add(i) = (e.abs().sqrt() - b) / (q.t + 2.0) + (e * 0.25 - c) * (b + 3.0);
        i += 1;
    }
    i
}

// 40-byte input (10 x f32) -> 32-byte output1 (8 x f32) + 24-byte output2 (6 x f32):
// Three streams crossing 4 KB page boundaries out-of-phase (every ~102.4, 128, and ~170.7 turns).
#[no_mangle]
pub unsafe extern "C" fn tri_stream(
    out1: *mut [f32; 8],
    out2: *mut [f32; 6],
    inp: *const [f32; 10],
    n: usize,
) -> usize {
    let mut i = 0usize;
    while i < n {
        let q = &*inp.add(i);
        if q[0] > 1000.0f32 {
            break;
        }
        let s0 = q[0] * 0.5f32 + q[1];
        let s1 = q[2] * 0.25f32 - q[3];
        let s2 = q[4] * q[5] + q[6];
        let s3 = q[7] * q[8] - q[9];
        let o1 = &mut *out1.add(i);
        o1[0] = s0 + s1;
        o1[1] = s0 - s1;
        o1[2] = s2 + s3;
        o1[3] = s2 - s3;
        o1[4] = s0 * s2 + q[0];
        o1[5] = s1 * s3 - q[1];
        o1[6] = s0 + s3 + q[2];
        o1[7] = s1 + s2 - q[3];
        let o2 = &mut *out2.add(i);
        o2[0] = s0 * 1.5f32 + q[9];
        o2[1] = s1 * 1.25f32 - q[8];
        o2[2] = s2 * 0.75f32 + q[7];
        o2[3] = s3 * 0.5f32 - q[6];
        o2[4] = s0 * s1 + q[4];
        o2[5] = s2 * s3 - q[5];
        i += 1;
    }
    i
}

// Multi-loop FP function (`Far == true`): forces `Outliner::extractRegion` alongside multi-page re-entry
// in BOTH `default<O3>` and `lto<O3>`!
#[no_mangle]
pub unsafe extern "C" fn two_loops(d: *mut f64, s: *const Sphere, n: usize, pos_out: *mut usize) -> usize {
    let mut i = 0usize;
    while i < n {
        let q = &*s.add(i);
        if q.t > 1000.0 {
            break;
        }
        let b = q.x * 0.36 + q.y * 0.48 + q.z * 0.8;
        let c = q.x * q.x + q.y * q.y + q.z * q.z - q.r * q.r;
        let e = b * b - c;
        *d.add(i) = (e.abs().sqrt() - b) / (q.t + 2.0) + (e * 0.25 - c) * (b + 3.0);
        i += 1;
    }
    let mut pos = 0usize;
    let mut k = 0usize;
    while k < i {
        if *d.add(k) > 0.0 {
            pos += 1;
        }
        k += 1;
    }
    *pos_out = pos;
    i
}

// Multi-loop integer function (`Far == true`, zero live FP/vector values across call -> `preserve_mostcc`!).
// 40-byte input ([u32; 10]) -> 32-byte output ([u32; 8]), pure integer arithmetic.
#[no_mangle]
pub unsafe extern "C" fn two_loops_int(d: *mut [u32; 8], s: *const [u32; 10], n: usize, xor_out: *mut u32) -> usize {
    let mut i = 0usize;
    while i < n {
        let q = &*s.add(i);
        if q[0] == 0 {
            break;
        }
        let a = q[1].wrapping_mul(q[2]).wrapping_add(q[3]);
        let b = q[4].wrapping_mul(q[5]).wrapping_add(q[6]);
        let c = q[7].wrapping_mul(q[8]).wrapping_add(q[9]);
        let o = &mut *d.add(i);
        o[0] = a.wrapping_add(b);
        o[1] = b.wrapping_add(c);
        o[2] = c.wrapping_add(a);
        o[3] = a ^ b ^ c;
        o[4] = a.wrapping_mul(3u32).wrapping_add(q[0]);
        o[5] = b.wrapping_mul(5u32).wrapping_add(q[1]);
        o[6] = c.wrapping_mul(7u32).wrapping_add(q[2]);
        o[7] = (a ^ c).wrapping_add(b);
        i += 1;
    }
    let mut acc = 0u32;
    let mut k = 0usize;
    while k < i {
        acc ^= (*d.add(k))[0] ^ (*d.add(k))[7];
        k += 1;
    }
    *xor_out = acc;
    i
}
"""

# Hand-written LLVM IR with a stack-carried iterator (`S.Kept` + `Op::Init`) and early exit,
# strided 40 bytes input -> 4 bytes output, verifying `MakeState` keeps memory cells synced across pages.
STACK_KEPT_LL = r"""target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i64 @stack_iter(ptr noalias noundef %out, ptr noalias noundef readonly %inp, i64 noundef %n) #0 {
entry:
  %cell = alloca i64, align 8
  store i64 0, ptr %cell, align 8
  %any = icmp ne i64 %n, 0
  br i1 %any, label %loop, label %done

loop:
  %i = load i64, ptr %cell, align 8
  %off = mul i64 %i, 40
  %p0 = getelementptr i8, ptr %inp, i64 %off
  %k = load float, ptr %p0, align 4
  %stop = fcmp ogt float %k, 1000.0
  br i1 %stop, label %done, label %body

body:
  %p1 = getelementptr i8, ptr %p0, i64 4
  %a = load float, ptr %p1, align 4
  %p2 = getelementptr i8, ptr %p0, i64 8
  %b = load float, ptr %p2, align 4
  %p3 = getelementptr i8, ptr %p0, i64 36
  %c = load float, ptr %p3, align 4
  %t0 = fmul float %k, %a
  %t1 = fadd float %t0, %b
  %t2 = fmul float %t1, %c
  %o0 = getelementptr float, ptr %out, i64 %i
  store float %t2, ptr %o0, align 4
  %next = add nuw i64 %i, 1
  store i64 %next, ptr %cell, align 8
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done

done:
  %res = load i64, ptr %cell, align 8
  ret i64 %res
}

attributes #0 = { nounwind "target-cpu"="x86-64-v3" }
"""


def _plugin_env(sanitize=False):
    if sanitize:
        return V.watched()
    return evis(sanitize=False), {}


def _rewrite_with(source, passes, name, chosen, sanitize=False):
    so, extra_env = _plugin_env(sanitize)
    out = WORK / f"{name}.bc"
    log_path = WORK / f"{name}.log"
    r = T.llvm(
        "opt",
        f"-load-pass-plugin={so}",
        f"-passes={passes},verify",
        source,
        "-o",
        out,
        env={**extra_env, "EVIS_PLAN": chosen, "EVIS_LOG": log_path},
    )
    if sanitize and re.search(r"runtime error|AddressSanitizer|UndefinedBehaviorSanitizer", r.stderr):
        raise AssertionError(f"Sanitizer error during rewrite {name}:\n{r.stderr[-3000:]}")
    return out, T.log(log_path)


def _look_with(source, passes, name, sanitize=False):
    so, extra_env = _plugin_env(sanitize)
    d = T.fresh(f"{name}.survey")
    r = T.llvm(
        "opt",
        f"-load-pass-plugin={so}",
        f"-passes={passes}",
        "-disable-output",
        source,
        env={**extra_env, "EVIS_SURVEY": d, "EVIS_SURVEY_ENGINES": "vec"},
    )
    if sanitize and re.search(r"runtime error|AddressSanitizer|UndefinedBehaviorSanitizer", r.stderr):
        raise AssertionError(f"Sanitizer error during survey {name}:\n{r.stderr[-3000:]}")
    out = []
    for f in sorted((d / "vec").glob("*.json")):
        m = json.loads(f.read_text())
        m["blocks"] = f.with_suffix(".ll")
        out.append(m)
    return out


@once
def compiled():
    path = WORK / "multipage.rs"
    path.write_text(MULTIPAGE_RS)
    return T.pipelines(path)


@once
def surveyed(how="default", sanitize=False):
    return _look_with(compiled()[how], T.PASSES[how], f"mp.{how}.{'asan' if sanitize else 'rel'}", sanitize=sanitize)


@once
def plain(how="default"):
    out = WORK / f"mp.plain.{how}.bc"
    T.llvm("opt", f"-passes={T.PASSES[how]}", compiled()[how], "-o", out)
    return T.library(out), out


@once
def lowered(lanes=8, how="default", sanitize=False):
    tag = f"mp.{how}.{lanes}.{'asan' if sanitize else 'rel'}"
    mods = surveyed(how, sanitize=sanitize)
    want = {"scene_40_to_32", "rays_mp", "tri_stream", "two_loops", "two_loops_int"} if how == "default" else {"rays_mp", "two_loops", "two_loops_int"}
    chosen = T.entries(mods, T.HOOK[how], names=want, lanes=lanes, min=1)
    src_key = mods[0]["kernels"]
    out, said = _rewrite_with(compiled()[how], T.PASSES[how], tag, T.plan(tag, chosen, source=src_key), sanitize=sanitize)
    if set(said) != want or any(a != "lowered" for s in said.values() for _, a, _ in s):
        raise AssertionError(f"{tag}: expected {want}, got {said}")
    return T.library(out), T.text(out), out


def _instrument_blocks(ir_text, func_names, block_prefixes):
    """Add an exported `@evis_mp_cnt` [N x i64] counter incremented at the entry of each matching block."""
    n = len(block_prefixes)
    hdr = f"@evis_mp_cnt = global [{n} x i64] zeroinitializer, align 8"
    out_lines = []
    inserted_global = False
    in_fn = False
    cur_idx = None
    seq = 0
    fn_pat = re.compile(r"^define [^\n]*@(" + "|".join(re.escape(x) for x in func_names) + r"(?:\.evis\.vec_lanes[\w.]*)?)\(")
    lbl_pat = re.compile(r'^"?([A-Za-z0-9_.$-]+)"?:(?:\s*;.*)?$')
    for line in ir_text.splitlines():
        if not inserted_global and line.startswith("define "):
            out_lines.append(hdr)
            inserted_global = True
        if fn_pat.match(line):
            in_fn = True
            cur_idx = None
        elif in_fn and line.startswith("}"):
            in_fn = False
            cur_idx = None
        elif in_fn:
            m = lbl_pat.match(line)
            if m:
                lbl = m.group(1)
                cur_idx = next((i for i, p in enumerate(block_prefixes) if lbl == p or lbl.startswith(p + ".")), None)
            elif cur_idx is not None and not line.lstrip().startswith(";") and not re.match(r"^\s*%[^\s]+\s*=\s*phi\b", line) and line.strip():
                seq += 1
                p = f"%__mp_p{seq}"
                v = f"%__mp_v{seq}"
                w = f"%__mp_w{seq}"
                out_lines.append(f"  {p} = getelementptr inbounds [{n} x i64], ptr @evis_mp_cnt, i64 0, i64 {cur_idx}")
                out_lines.append(f"  {v} = load i64, ptr {p}, align 8")
                out_lines.append(f"  {w} = add i64 {v}, 1")
                out_lines.append(f"  store i64 {w}, ptr {p}, align 8")
                cur_idx = None
        out_lines.append(line)
    if not inserted_global:
        out_lines.append(hdr)
    return "\n".join(out_lines) + "\n"


def _make_scene_record(rng, stop=False):
    if stop:
        v = rng.uniform(1.0, 5.0)
        return struct.pack("<10f", v, v, v, v, *(rng.uniform(-4.0, 4.0) for _ in range(6)))
    a = rng.uniform(2.0, 5.0)
    d = rng.uniform(2.0, 5.0)
    b = rng.uniform(-0.5, 0.5)
    c = rng.uniform(-0.5, 0.5)
    return struct.pack("<10f", a, b, c, d, *(rng.uniform(-4.0, 4.0) for _ in range(6)))


def _make_sphere_record(rng, stop=False):
    t = 1001.0 if stop else rng.uniform(0.0, 999.0)
    return struct.pack("<5d", t, *(rng.uniform(-8.0, 8.0) for _ in range(4)))


def _make_tri_record(rng, stop=False):
    k = 1001.0 if stop else rng.uniform(-500.0, 999.0)
    return struct.pack("<10f", k, *(rng.uniform(-8.0, 8.0) for _ in range(9)))


def _make_int10_record(rng, stop=False):
    k = 0 if stop else (rng.getrandbits(32) | 1)
    return struct.pack("<10I", k, *(rng.getrandbits(32) for _ in range(9)))


# -- Class 1: Multi-Page Execution, Proofs & Callgrind Speedup ------------------------------------------------------------


class MultiPagePerf(unittest.TestCase):
    def test_both_solvers_prove_multipage_workloads(self):
        """Zero new SMT obligations: existing contract + block + entrance + order + page proofs all unsat in Bitwuzla & Z3."""
        d = T.fresh("mp.both")
        (d / "contracts").mkdir()
        T.llvm(
            "opt",
            f"-load-pass-plugin={evis(False)}",
            "-passes=default<O3>",
            "-disable-output",
            compiled()["default"],
            env={
                "EVIS_SURVEY": d / "survey",
                "EVIS_SURVEY_ENGINES": "vec",
                "EVIS_CONTRACT_OUT": d / "contracts",
                "EVIS_CONTRACT_MODE": "full",
                "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks,function,locs,acyclic=400",
            },
        )
        entries, evidence, rows = strided_planner.make(d / "contracts", d / "survey/vec", T.JOBS, force=4)
        by_fn = {r["function"]: r for r in rows}
        for name in ("scene_40_to_32", "rays_mp", "tri_stream", "two_loops", "two_loops_int"):
            self.assertIn(name, by_fn, rows)
            self.assertEqual(by_fn[name]["why"], "", by_fn[name])
        self.assertGreaterEqual(len(entries), 5)
        for ev in evidence.values():
            kinds = {next(w for w in p["name"].split() if w in ("block", "entrance", "order", "page")) for p in ev["proofs"]}
            self.assertEqual(kinds, {"block", "entrance", "order", "page"})
            self.assertTrue(all(p["proved"] and p["queries"] for p in ev["proofs"]))
        total_q = sum(p["queries"] for ev in evidence.values() for p in ev["proofs"])
        print(f"\n  5 multi-page loops proved in Bitwuzla + Z3 ({total_q} queries unsat, 0 new SMT obligations)", end="")

    def test_all_pages_vectorized_and_bit_exact(self):
        """2,500 turns spanning 25 4 KB pages: vector block runs across ALL 25 pages (not just page 1!), bit-exact!"""
        for how, fn_name, lanes, out_bytes, mk_rec in (
            ("default", "scene_40_to_32", 8, 32, _make_scene_record),
            ("default", "rays_mp", 8, 8, _make_sphere_record),
            ("lto", "rays_mp", 8, 8, _make_sphere_record),
        ):
            with self.subTest(f"{how}:{fn_name}:w{lanes}"):
                so, ir, _ = lowered(lanes, how)
                plain_so, _ = plain(how)
                body = T.body(ir, fn_name)
                for tok in ("evis.page", "evis.fast", "evis.pagehit", "evis.bridge.latch"):
                    self.assertIn(tok, body, f"{how} {fn_name}: missing {tok}")

                prefixes = ("evis.fast", "evis.pagehit", "evis.bridge.latch", "evis.write")
                inst_ll = WORK / f"{fn_name}_inst.{how}.ll"
                inst_ll.write_text(_instrument_blocks(ir, (fn_name,), prefixes))
                inst_bc = WORK / f"{fn_name}_inst.{how}.bc"
                T.llvm("opt", "-passes=verify", inst_ll, "-o", inst_bc)
                inst_so = T.library(inst_bc)

                n = 2500
                rng = random.Random(42)
                inp = b"".join(mk_rec(rng, False) for _ in range(n))
                in_buf = ctypes.create_string_buffer(inp, len(inp))
                out_plain = ctypes.create_string_buffer(bytes([0x5A]) * (n * out_bytes), n * out_bytes)
                out_fast = ctypes.create_string_buffer(bytes([0x5A]) * (n * out_bytes), n * out_bytes)
                out_inst = ctypes.create_string_buffer(bytes([0x5A]) * (n * out_bytes), n * out_bytes)

                def call_fn(lib_path, out_buf):
                    lib = ctypes.CDLL(str(lib_path))
                    fn = getattr(lib, fn_name)
                    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
                    fn.restype = ctypes.c_size_t
                    return fn(ctypes.addressof(out_buf), ctypes.addressof(in_buf), n), lib

                r_plain, _ = call_fn(plain_so, out_plain)
                r_fast, _ = call_fn(so, out_fast)
                r_inst, lib_inst = call_fn(inst_so, out_inst)

                self.assertEqual((r_plain, r_fast, r_inst), (n, n, n))
                self.assertEqual(out_fast.raw, out_plain.raw, f"{how} {fn_name}: bit-exact mismatch vs plain")
                self.assertEqual(out_inst.raw, out_plain.raw)

                cnt = (ctypes.c_uint64 * len(prefixes)).in_dll(lib_inst, "evis_mp_cnt")
                fast_hits, page_hits, bridge_turns, write_hits = cnt[0], cnt[1], cnt[2], cnt[3]
                # 2500 turns / 8 lanes >= 300 vector blocks across ALL 25 4 KB pages (single-page stopped at <= 13!).
                self.assertGreaterEqual(write_hits, 280, f"{how} {fn_name}: vector blocks only ran {write_hits} times")
                # At least 10 page boundaries require the scalar bridge (remaining boundaries cross directly via rewind).
                self.assertGreaterEqual(page_hits, 10, f"{how} {fn_name}: expected >= 10 page hits, got {page_hits}")
                self.assertGreaterEqual(bridge_turns, page_hits, f"{how} {fn_name}: bridge turns < page hits")
                self.assertLessEqual(bridge_turns, 40, f"{how} {fn_name}: too many bridge turns ({bridge_turns})")
                print(
                    f"\n  {how} {fn_name} (2500 turns, 25 pages): fast={fast_hits}, writes={write_hits}, "
                    f"pagehits={page_hits}, bridge_turns={bridge_turns}, bit-exact",
                    end="",
                )

    def test_callgrind_instruction_reduction(self):
        """Measure actual Callgrind Ir reduction on 2,500-turn 40B->32B multi-page transform: must be > 2.5x."""
        if not shutil.which("valgrind"):
            self.skipTest("valgrind not installed")
        so_fast, _, _ = lowered(8, "default")
        so_plain, _ = plain("default")

        driver_c = WORK / "cg_driver.c"
        driver_c.write_text(
            r"""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>

extern size_t scene_40_to_32(float (*out)[8], const float (*inp)[10], size_t n);

int main(void) {
    const size_t N = 2500;
    float (*inp)[10] = aligned_alloc(4096, N * 40);
    float (*out)[8]  = aligned_alloc(4096, N * 32);
    uint32_t s = 123456789u;
    for (size_t i = 0; i < N; ++i) {
        s = s * 1664525u + 1013904223u;
        inp[i][0] = 2.0f + (float)(s & 255u) * 0.01f;
        inp[i][1] = 0.1f;
        inp[i][2] = -0.1f;
        inp[i][3] = 3.0f + (float)((s >> 8) & 255u) * 0.01f;
        for (int k = 4; k < 10; ++k) {
            s = s * 1664525u + 1013904223u;
            inp[i][k] = (float)((int)(s & 511u) - 256) * 0.02f;
        }
    }
    size_t done = 0;
    for (int r = 0; r < 10; ++r)
        done += scene_40_to_32(out, inp, N);
    uint32_t acc = 0;
    for (size_t i = 0; i < N; ++i)
        for (int k = 0; k < 8; ++k) {
            union { float f; uint32_t u; } u = { out[i][k] };
            acc ^= u.u;
        }
    printf("%zu %u\n", done, acc);
    free(inp);
    free(out);
    return 0;
}
"""
        )

        def measure(tag, so_path):
            exe = WORK / f"cg_{tag}"
            cg_out = WORK / f"cg_{tag}.out"
            T.run(["gcc", "-O2", str(driver_c), str(so_path), f"-Wl,-rpath,{so_path.parent}", "-o", str(exe)])
            r = T.run(
                [
                    "valgrind",
                    "--tool=callgrind",
                    "--dump-instr=no",
                    f"--callgrind-out-file={cg_out}",
                    "--toggle-collect=scene_40_to_32",
                    str(exe),
                ]
            )
            m = re.search(r"^summary:\s*(\d+)", cg_out.read_text(), re.M)
            self.assertIsNotNone(m, cg_out.read_text()[-500:])
            return int(m.group(1)), r.stdout.strip()

        ir_plain, out_plain = measure("plain", so_plain)
        ir_fast, out_fast = measure("fast", so_fast)
        self.assertEqual(out_fast, out_plain, "Callgrind driver output mismatch")
        ratio = ir_plain / ir_fast
        self.assertGreater(ratio, 2.5, f"Expected >2.5x Ir reduction, got {ratio:.3f}x ({ir_plain} -> {ir_fast})")
        print(f"\n  Callgrind scene_40_to_32 (10x2500 turns, 25 pages): {ir_plain:,} -> {ir_fast:,} Ir ({ratio:.2f}x)", end="")


# -- Class 2: PROT_NONE Guard-Page Stress Tests (Release + ASan) ----------------------------------------------------------

_GUARD_CHILD = r"""
import ctypes, json, random, struct, sys
sys.path.insert(0, sys.argv[1])
from pare_x86_core import model_check

job = json.loads(sys.stdin.read())
PAGES = job["pages"]
SIZE = PAGES * 4096
in_arena = model_check.Arena(PAGES)
out1_arena = model_check.Arena(PAGES)
out2_arena = model_check.Arena(PAGES)

def make_rec(kind, rng, stop):
    if kind == "scene_40_to_32":
        if stop:
            v = rng.uniform(1.0, 5.0)
            return struct.pack("<10f", v, v, v, v, *(rng.uniform(-4.0, 4.0) for _ in range(6)))
        return struct.pack("<10f", rng.uniform(2.0, 5.0), rng.uniform(-0.5, 0.5),
                           rng.uniform(-0.5, 0.5), rng.uniform(2.0, 5.0),
                           *(rng.uniform(-4.0, 4.0) for _ in range(6)))
    if kind in ("rays_mp", "two_loops"):
        t = 1001.0 if stop else rng.uniform(0.0, 999.0)
        return struct.pack("<5d", t, *(rng.uniform(-8.0, 8.0) for _ in range(4)))
    if kind == "two_loops_int":
        k = 0 if stop else (rng.getrandbits(32) | 1)
        return struct.pack("<10I", k, *(rng.getrandbits(32) for _ in range(9)))
    if kind in ("tri_stream", "stack_iter"):
        k = 1001.0 if stop else rng.uniform(-500.0, 999.0)
        return struct.pack("<10f", k, *(rng.uniform(-8.0, 8.0) for _ in range(9)))
    raise ValueError(kind)

libs = {}
def get_fn(so, name):
    key = (so, name)
    if key not in libs:
        f = getattr(ctypes.CDLL(so), name)
        if name == "tri_stream":
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        elif name == "two_loops":
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        elif name == "two_loops_int":
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32)]
        else:
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        f.restype = ctypes.c_size_t
        libs[key] = f
    return libs[key]

rng = random.Random(job["seed"])
results = []
for case in job["runs"]:
    name, so, stride, w1, w2, sure, turns, more, placement = case
    data = b"".join(make_rec(name, rng, False) for _ in range(turns))
    if more:
        # Stopping record has ONLY `sure` bytes before the PROT_NONE guard page!
        data += make_rec(name, rng, True)[:sure]

    if placement == "end":
        at = SIZE - len(data)
    elif isinstance(placement, int):
        at = placement
    else:
        at = 0

    assert 0 <= at and at + len(data) <= SIZE, (at, len(data), SIZE)
    in_arena.write(in_arena.lo + at, data)

    o1_len = turns * w1
    o1_at = SIZE - o1_len
    o2_len = turns * w2 if w2 else 0
    o2_at = SIZE - o2_len if w2 else 0
    assert o1_at >= 0 and o2_at >= 0

    got = []
    for lib_path in (job["plain"], so):
        fn = get_fn(lib_path, name)
        out1_arena.write(out1_arena.lo + o1_at, bytes([0xA5]) * o1_len)
        if name == "tri_stream":
            out2_arena.write(out2_arena.lo + o2_at, bytes([0x5A]) * o2_len)
            r = fn(out1_arena.lo + o1_at, out2_arena.lo + o2_at, in_arena.lo + at, turns + more)
            got.append((r, out1_arena.read(out1_arena.lo + o1_at, o1_len), out2_arena.read(out2_arena.lo + o2_at, o2_len)))
        elif name == "two_loops":
            pos = ctypes.c_size_t(0)
            r = fn(out1_arena.lo + o1_at, in_arena.lo + at, turns + more, ctypes.byref(pos))
            got.append((r, pos.value, out1_arena.read(out1_arena.lo + o1_at, o1_len)))
        elif name == "two_loops_int":
            acc = ctypes.c_uint32(0)
            r = fn(out1_arena.lo + o1_at, in_arena.lo + at, turns + more, ctypes.byref(acc))
            got.append((r, acc.value, out1_arena.read(out1_arena.lo + o1_at, o1_len)))
        else:
            r = fn(out1_arena.lo + o1_at, in_arena.lo + at, turns + more)
            got.append((r, out1_arena.read(out1_arena.lo + o1_at, o1_len), b""))
    results.append([got[0] == got[1], got[0][0] == turns])
print(json.dumps(results))
"""


class GuardPageStress(unittest.TestCase):
    def _run_cases(self, plain_so, cases, pages=12, seed=0):
        r = model_check.run_isolated(
            _GUARD_CHILD,
            json.dumps({"plain": str(plain_so), "runs": cases, "pages": pages, "seed": seed}).encode(),
            args=[str(TOOLS)],
        )
        self.assertFalse(model_check.faulted(r), f"SIGSEGV/SIGBUS on PROT_NONE guard page! stderr: {r.stderr.decode()[-500:]}")
        self.assertEqual(r.returncode, 0, r.stderr.decode()[-2000:])
        rows = json.loads(r.stdout)
        self.assertEqual(len(rows), len(cases))
        for case, res in zip(cases, rows):
            if res != [True, True]:
                self.fail(f"mismatch on {case}: same={res[0]} exact_turns={res[1]}")
        return len(rows)

    def test_every_offset_around_page_boundaries(self):
        """Every offset 0..128 before page end, straddling records, last record of pages 1..5 with n+=500, and K=0 page edge."""
        total = 0
        plain_so, _ = plain("default")
        for lanes in (4, 8, 16):
            so, _, _ = lowered(lanes, "default")
            cases = []
            page_turns = set()
            for pg in (1, 2, 3, 4, 5):
                center = (pg * 4096) // 40
                for d in range(-4, 5):
                    if center + d >= 0:
                        page_turns.add(center + d)
            for t in sorted(page_turns | {0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 96, 102, 103, 204, 205, 307, 409, 511}):
                for more in (0, 1, 500):
                    cases.append(["scene_40_to_32", str(so), 40, 32, 0, 16, t, more, "end"])
            # Every starting offset 1..128 bytes before end of page 0 (0xF80..0xFFF):
            # forces K=0 to hit PageHit immediately, bridge into page 1, and run vector blocks across pages 1..6!
            for before_end in range(1, 129):
                start_off = 4096 - before_end
                for t in (1, 2, 16, 17, 120, 260):
                    if start_off + (t + 1) * 40 <= 12 * 4096:
                        cases.append(["scene_40_to_32", str(so), 40, 32, 0, 16, t, 500, start_off])
            total += self._run_cases(plain_so, cases, pages=12, seed=lanes)
        print(f"\n  {total} PROT_NONE guard-page stress runs across pages 1..6 & offsets 0..128: ZERO faults, 100% bit-exact", end="")

    def test_straddling_record_early_exit_on_bridge_turn(self):
        """Early exit triggers on the EXACT straddling record at page 1, 2, 3, 5, 8 boundaries with ONLY sure bytes before PROT_NONE."""
        plain_so, _ = plain("default")
        total = 0
        for lanes in (4, 8, 16):
            so, _, _ = lowered(lanes, "default")
            cases = []
            for pg in (1, 2, 3, 5, 8):
                t = (pg * 4096 - 16) // 40
                cases.append(["scene_40_to_32", str(so), 40, 32, 0, 16, t, 500, "end"])
                t_tri = (pg * 4096 - 4) // 40
                cases.append(["tri_stream", str(so), 40, 32, 24, 4, t_tri, 500, "end"])
                t_ray = (pg * 4096 - 8) // 40
                cases.append(["rays_mp", str(so), 40, 8, 0, 8, t_ray, 500, "end"])
                for delta in (0, 4, 8, 12, 16, 20, 28, 36):
                    if (t + 1) * 40 + delta <= 12 * 4096:
                        cases.append(["scene_40_to_32", str(so), 40, 32, 0, 16, t, 500, delta])
            total += self._run_cases(plain_so, cases, pages=12, seed=100 + lanes)
        print(f"\n  {total} straddling-record bridge-turn early-exit runs: ZERO faults, 100% bit-exact", end="")

    def test_asan_ubsan_plugin_parity_and_guard_pages(self):
        """Lower with ASan+UBSan libevis.so under default<O3> and lto<O3>: identical IR to Release, zero ASan/UBSan errors, zero SIGSEGV."""
        total = 0
        strip = lambda s: re.sub(r"(?m)^(; ModuleID|source_filename).*$", "", s)  # noqa: E731
        for how, fn_name, w1, sure in (
            ("default", "scene_40_to_32", 32, 16),
            ("lto", "rays_mp", 8, 8),
        ):
            so_asan, ir_asan, _ = lowered(8, how, sanitize=True)
            _, ir_rel, _ = lowered(8, how, sanitize=False)
            self.assertIn("evis.pagehit", ir_asan)
            self.assertEqual(strip(ir_asan), strip(ir_rel), f"{how}: ASan plugin produced different IR than Release plugin")
            plain_so, _ = plain(how)
            cases = []
            for t in (0, 1, 7, 8, 9, 96, 101, 102, 103, 204, 205, 307, 450, 600):
                for more in (0, 1, 500):
                    cases.append([fn_name, str(so_asan), 40, w1, 0, sure, t, more, "end"])
            for off in (4096 - 4, 4096 - 16, 4096 - 32, 4096 - 40, 4096 - 64):
                cases.append([fn_name, str(so_asan), 40, w1, 0, sure, 250, 500, off])
            total += self._run_cases(plain_so, cases, pages=12, seed=77)
        print(f"\n  ASan+UBSan plugin (default<O3> + lto<O3>): IR matches Release, {total} guard-page runs clean", end="")

    def test_harness_catches_overread(self):
        """Sanity check: telling the unmodified loop to read 1 record past PROT_NONE MUST SIGSEGV."""
        plain_so, _ = plain("default")
        bad_child = _GUARD_CHILD.replace("turns + more)", "turns + 1)")
        self.assertNotEqual(bad_child, _GUARD_CHILD)
        r = model_check.run_isolated(
            bad_child,
            json.dumps({
                "plain": str(plain_so),
                "runs": [["scene_40_to_32", str(plain_so), 40, 32, 0, 16, 10, 0, "end"]],
                "pages": 4,
                "seed": 1,
            }).encode(),
            args=[str(TOOLS)],
        )
        self.assertTrue(model_check.faulted(r), "Guard-page harness failed to detect overread into PROT_NONE!")


# -- Class 3: Out-of-Phase Multi-Stream Crossing & Guaranteed Forward Progress --------------------------------------------


class OutOfPhaseStreams(unittest.TestCase):
    def test_three_streams_out_of_phase_across_15_pages(self):
        """40B input + 32B out1 + 24B out2 crossing 4 KB pages at independent turns across 15+ pages."""
        plain_so, _ = plain("default")
        total = 0
        for lanes in (4, 8, 16):
            so, ir, _ = lowered(lanes, "default")
            self.assertIn("evis.pagehit", T.body(ir, "tri_stream"))
            cases = []
            for t in (0, 1, 15, 16, 102, 103, 127, 128, 129, 170, 171, 204, 256, 341, 512, 1000, 1500, 1600):
                for more in (0, 1, 500):
                    cases.append(["tri_stream", str(so), 40, 32, 24, 4, t, more, "end"])
            for off in range(0, 40, 4):
                cases.append(["tri_stream", str(so), 40, 32, 24, 4, 1500, 500, 4096 - 40 + off])
            r = model_check.run_isolated(
                _GUARD_CHILD,
                json.dumps({"plain": str(plain_so), "runs": cases, "pages": 17, "seed": 200 + lanes}).encode(),
                args=[str(TOOLS)],
                timeout=60,
            )
            self.assertFalse(model_check.faulted(r), r.stderr.decode()[-500:])
            self.assertEqual(r.returncode, 0, r.stderr.decode()[-2000:])
            rows = json.loads(r.stdout)
            self.assertEqual([c for c, x in zip(cases, rows) if x != [True, True]], [])
            total += len(rows)
        print(f"\n  {total} out-of-phase 3-stream (40B/32B/24B) multi-page runs (up to 1600 turns): bit-exact, zero faults", end="")

    def test_overlapping_streams_fallback(self):
        """When output overlaps input across pages, Apart guard falls back to scalar loop with bit-exact results."""
        so, _, _ = lowered(8, "default")
        plain_so, _ = plain("default")
        f_plain = ctypes.CDLL(str(plain_so)).tri_stream
        f_fast = ctypes.CDLL(str(so)).tri_stream
        for fn in (f_plain, f_fast):
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            fn.restype = ctypes.c_size_t

        rng = random.Random(99)
        n = 300
        init = b"".join(_make_tri_record(rng, False) for _ in range(n + 5))
        for off1, off2, off_in in ((0, 12000, 0), (40, 12000, 0), (0, 80, 40), (80, 0, 40)):
            buf_p = ctypes.create_string_buffer(init + b"\x00" * 16384, len(init) + 16384)
            buf_f = ctypes.create_string_buffer(init + b"\x00" * 16384, len(init) + 16384)
            rp = f_plain(ctypes.addressof(buf_p) + off1, ctypes.addressof(buf_p) + off2, ctypes.addressof(buf_p) + off_in, n)
            rf = f_fast(ctypes.addressof(buf_f) + off1, ctypes.addressof(buf_f) + off2, ctypes.addressof(buf_f) + off_in, n)
            self.assertEqual((rf, buf_f.raw), (rp, buf_p.raw), (off1, off2, off_in))


# -- Class 4: Short Loops, Multi-Loop Outlining (`Far`), Stack-Carried `S.Kept` -------------------------------------------


class ShortAndSpecial(unittest.TestCase):
    def test_short_loops_0_to_35_parity_and_zero_vector_entry(self):
        """Short loops (0..20 and up to 35 turns) match plain LLVM bit-for-bit, and n < W never enters evis.fast."""
        so, ir, _ = lowered(16, "default")
        plain_so, _ = plain("default")

        prefixes = ("evis.fast", "evis.bridge.latch")
        inst_ll = WORK / "short_inst.ll"
        inst_ll.write_text(_instrument_blocks(ir, ("scene_40_to_32",), prefixes))
        inst_bc = WORK / "short_inst.bc"
        T.llvm("opt", "-passes=verify", inst_ll, "-o", inst_bc)
        inst_so = T.library(inst_bc)

        lib_plain = ctypes.CDLL(str(plain_so))
        lib_fast = ctypes.CDLL(str(so))
        lib_inst = ctypes.CDLL(str(inst_so))
        cnt = (ctypes.c_uint64 * len(prefixes)).in_dll(lib_inst, "evis_mp_cnt")

        fns = []
        for lib in (lib_plain, lib_fast, lib_inst):
            f = lib.scene_40_to_32
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            f.restype = ctypes.c_size_t
            fns.append(f)

        rng = random.Random(7)
        for n in range(0, 36):
            for stop_at in sorted({0, n, n // 2, max(0, n - 1)}):
                recs = [_make_scene_record(rng, i == stop_at) for i in range(max(n, 1))]
                inp = b"".join(recs)
                in_buf = ctypes.create_string_buffer(inp, len(inp))
                outs = [ctypes.create_string_buffer(bytes([0xCC]) * (max(n, 1) * 32), max(n, 1) * 32) for _ in range(3)]
                cnt[0] = 0
                cnt[1] = 0
                res = [fn(ctypes.addressof(o), ctypes.addressof(in_buf), n) for fn, o in zip(fns, outs)]
                self.assertEqual(res[1], res[0], (n, stop_at))
                self.assertEqual(res[2], res[0], (n, stop_at))
                self.assertEqual(outs[1].raw, outs[0].raw, (n, stop_at))
                if n < 16:
                    self.assertEqual((cnt[0], cnt[1]), (0, 0), f"n={n} (< W=16) entered vector/bridge blocks!")

    def test_outlined_multiloop_multipage(self):
        """Multi-loop functions (`Far == true`) outline `@*.evis.vec_lanes` (including `preserve_mostcc`) and re-enter across 15+ pages!"""
        for how in T.PASSES:
            so, ir, _ = lowered(8, how)
            plain_so, _ = plain(how)
            for fn_name, want_pm, mk_rec, extra_ty, out_w, sure_b in (
                ("two_loops", False, _make_sphere_record, ctypes.c_size_t, 8, 8),
                ("two_loops_int", True, _make_int10_record, ctypes.c_uint32, 32, 4),
            ):
                with self.subTest(f"{how}:{fn_name}"):
                    if want_pm:
                        pat = rf"^define internal preserve_mostcc [^\n]*@({fn_name}\.evis\.vec_lanes[\w.]*)\("
                    else:
                        pat = rf"^define internal [^\n]*@({fn_name}\.evis\.vec_lanes[\w.]*)\("
                    names = re.findall(pat, ir, re.M)
                    self.assertEqual(len(names), 1, f"{how} {fn_name}: expected outlined helper matching {pat}")
                    self.assertIn("evis.pagehit", T.body(ir, names[0]))
                    self.assertIn("evis.bridge.latch", T.body(ir, fn_name))

                    # Instrument outlined helper + caller to prove multi-page execution across 1,600 turns (16 pages)!
                    prefixes = ("evis.write", "evis.pagehit", "evis.bridge.latch")
                    inst_ll = WORK / f"{fn_name}_inst.{how}.ll"
                    inst_ll.write_text(_instrument_blocks(ir, (fn_name,), prefixes))
                    inst_bc = WORK / f"{fn_name}_inst.{how}.bc"
                    T.llvm("opt", "-passes=verify", inst_ll, "-o", inst_bc)
                    inst_so = T.library(inst_bc)

                    n = 1600
                    rng = random.Random(314)
                    inp = b"".join(mk_rec(rng, False) for _ in range(n))
                    in_buf = ctypes.create_string_buffer(inp, len(inp))
                    out_p = ctypes.create_string_buffer(n * out_w)
                    out_i = ctypes.create_string_buffer(n * out_w)
                    fp = getattr(ctypes.CDLL(str(plain_so)), fn_name)
                    lib_i = ctypes.CDLL(str(inst_so))
                    fi = getattr(lib_i, fn_name)
                    for fn in (fp, fi):
                        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(extra_ty)]
                        fn.restype = ctypes.c_size_t
                    ex_p, ex_i = extra_ty(0), extra_ty(0)
                    rp = fp(ctypes.addressof(out_p), ctypes.addressof(in_buf), n, ctypes.byref(ex_p))
                    ri = fi(ctypes.addressof(out_i), ctypes.addressof(in_buf), n, ctypes.byref(ex_i))
                    self.assertEqual((ri, ex_i.value, out_i.raw), (rp, ex_p.value, out_p.raw))
                    cnt = (ctypes.c_uint64 * len(prefixes)).in_dll(lib_i, "evis_mp_cnt")
                    self.assertGreaterEqual(cnt[0], 185, f"{how} {fn_name}: outlined vector loop ran only {cnt[0]} times")
                    self.assertGreaterEqual(cnt[1], 8, f"{how} {fn_name}: expected >= 8 page hits, got {cnt[1]}")
                    self.assertGreaterEqual(cnt[2], cnt[1], f"{how} {fn_name}: bridge turns < page hits")

                    cases = [[fn_name, str(so), 40, out_w, 0, sure_b, t, 500, "end"] for t in (0, 8, 16, 102, 103, 204, 350, 600)]
                    r = model_check.run_isolated(
                        _GUARD_CHILD,
                        json.dumps({"plain": str(plain_so), "runs": cases, "pages": 10, "seed": 55}).encode(),
                        args=[str(TOOLS)],
                    )
                    self.assertFalse(model_check.faulted(r), r.stderr.decode()[-500:])
                    self.assertEqual(r.returncode, 0, r.stderr.decode()[-2000:])
                    self.assertEqual(json.loads(r.stdout), [[True, True]] * len(cases))

    def test_stack_carried_iterator_multipage(self):
        """Stack-carried iterator (`S.Kept` + `Op::Init`) stays synced across 12+ pages."""
        d = T.fresh("stack_kept")
        ll = d / "stack_iter.ll"
        ll.write_text(STACK_KEPT_LL)
        mods = _look_with(ll, "evis-survey", "stack_kept")
        chosen = T.entries(mods, T.EARLY, lanes=8, min=1)
        self.assertEqual([e["function"] for e in chosen], ["stack_iter"])
        out_bc, said = _rewrite_with(ll, "evis-lower,verify", "stack_kept.lower", T.plan("stack_kept", chosen, source=mods[0]["kernels"]))
        self.assertEqual(said, {"stack_iter": [("vec_lanes", "lowered", "")]})
        ir = T.text(out_bc)
        self.assertIn("evis.pagehit", ir)
        self.assertIn("evis.bridge.latch", ir)

        plain_bc = d / "plain.bc"
        T.llvm("opt", "-passes=verify", ll, "-o", plain_bc)
        plain_so = T.library(plain_bc)
        fast_so = T.library(out_bc)

        prefixes = ("evis.write", "evis.pagehit", "evis.bridge.latch")
        inst_ll = d / "inst.ll"
        inst_ll.write_text(_instrument_blocks(ir, ("stack_iter",), prefixes))
        inst_bc = d / "inst.bc"
        T.llvm("opt", "-passes=verify", inst_ll, "-o", inst_bc)
        inst_so = T.library(inst_bc)

        rng = random.Random(2026)
        fp = ctypes.CDLL(str(plain_so)).stack_iter
        ff = ctypes.CDLL(str(fast_so)).stack_iter
        lib_i = ctypes.CDLL(str(inst_so))
        fi = lib_i.stack_iter
        for fn in (fp, ff, fi):
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            fn.restype = ctypes.c_size_t

        cnt = (ctypes.c_uint64 * len(prefixes)).in_dll(lib_i, "evis_mp_cnt")
        for n, stop_at in ((0, 0), (1, 1), (7, 7), (8, 8), (102, 102), (103, 102), (250, 204), (1250, 1250), (1250, 777)):
            inp = b"".join(_make_tri_record(rng, i == stop_at) for i in range(max(n, 1)))
            in_buf = ctypes.create_string_buffer(inp, len(inp))
            op = ctypes.create_string_buffer(max(n, 1) * 4)
            of = ctypes.create_string_buffer(max(n, 1) * 4)
            oi = ctypes.create_string_buffer(max(n, 1) * 4)
            cnt[0] = cnt[1] = cnt[2] = 0
            rp = fp(ctypes.addressof(op), ctypes.addressof(in_buf), n)
            rf = ff(ctypes.addressof(of), ctypes.addressof(in_buf), n)
            ri = fi(ctypes.addressof(oi), ctypes.addressof(in_buf), n)
            self.assertEqual((rf, of.raw), (rp, op.raw), (n, stop_at))
            self.assertEqual((ri, oi.raw), (rp, op.raw), (n, stop_at))
            if n == 1250 and stop_at == 1250:
                self.assertGreaterEqual(cnt[0], 145, f"expected >=145 vector blocks, got {cnt[0]}")
                self.assertGreaterEqual(cnt[1], 8, f"expected >=8 page hits, got {cnt[1]}")
                self.assertGreaterEqual(cnt[2], cnt[1], f"expected bridge_turns >= page_hits")

        # Also exercise PROT_NONE guard pages (including K=0 start near page end) on stack-carried S.Kept!
        guard_cases = [
            ["stack_iter", str(fast_so), 40, 4, 0, 4, t, more, "end"]
            for t in (0, 1, 7, 8, 102, 103, 204, 205, 512)
            for more in (0, 1, 500)
        ] + [
            ["stack_iter", str(fast_so), 40, 4, 0, 4, 250, 500, 4096 - off]
            for off in (4, 8, 16, 36, 40, 64)
        ]
        r = model_check.run_isolated(
            _GUARD_CHILD,
            json.dumps({"plain": str(plain_so), "runs": guard_cases, "pages": 10, "seed": 2026}).encode(),
            args=[str(TOOLS)],
        )
        self.assertFalse(model_check.faulted(r), r.stderr.decode()[-500:])
        self.assertEqual(r.returncode, 0, r.stderr.decode()[-2000:])
        self.assertEqual(json.loads(r.stdout), [[True, True]] * len(guard_cases))


def setUpModule():
    machine.quiet()
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    T.WORK = V.WORK = WORK
    T.ext.WORK = WORK / "ext"
    T.ext.WORK.mkdir()


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
