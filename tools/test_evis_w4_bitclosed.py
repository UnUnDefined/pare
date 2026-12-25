#!/usr/bin/env python3
"""Comprehensive test suite for Wave-4 Track 4: seq_bitclosed (`pdep`/`tzcnt` Select & `lzcnt`/`tzcnt` Unary Prefix).

Covers:
  1. Formal verification (Bitwuzla + Z3 `unsat` on V2 algebraic lemmas, V1 all 40 compiled x86-64 ELF kernels across
     `x86-64-v3` and `raptorlake`, host CPU hardware `model_check`, and Anthropic `x86-model` AnTT+core).
  2. All 10 adversarial negative mutants (9 x86-64 ELF mutants returning `("sat", "sat")` in BOTH Bitwuzla & Z3,
     plus 1 WD-01 unfrozen-undef Layer-1 contract mutant rejected by `noundef_gate`).
  3. Synthetic C end-to-end discovery, V0 Layer-1 contract proofs, lowering, x86-64 disassembly inspection, and
     exhaustive edge-case native execution comparing scalar `-O3` vs `seq_bitclosed` across all 10 forms (32 & 64-bit).
  4. CPU feature-gate refusal (`-mno-bmi2 -mno-bmi -mno-lzcnt`) and structured `planner_refusals` (zero silent drops).
  5. Real open `Val-Fresh v3` `rsdict` (`RsDict::select1`/`select0`) and `alac` (`decode_rice_symbol`) Layer-1 proofs,
     lowering, and x86-64 instruction verification (when bitcode is built/present).
  6. ASan/UBSan verification strictly via `opt` (`LD_PRELOAD=libasan.so:libubsan.so`, NEVER via `rustc -Zllvm-plugins`).

Run via CPU slot gate:
    python3 tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_w4_bitclosed.py
"""
import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from evis_opt import arbiter  # noqa: E402
from pare_opt_x86 import bitclosed_planner, bitclosed_proofs, proofs  # noqa: E402

LLVM = proofs.LLVM
CLANG = Path.home() / ".cache/pare-clang/clang-23.1.0/bin/clang"
PLUGIN_DIR = Path("/tmp/w4_t4_plugin")


def _env_with_cargo():
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.cargo/bin'}:{env.get('PATH', '/usr/bin:/bin')}"
    env.setdefault("RUSTUP_TOOLCHAIN", "nightly-2026-08-15")
    return env


def ensure_test_plugins():
    """Returns `(rel_so, asan_so)` using `/tmp/w4_t4_plugin` test harness (never edits tracked repo files)."""
    rel_so = Path(os.environ["EVIS_BITCLOSED_PLUGIN"]) if os.environ.get("EVIS_BITCLOSED_PLUGIN") else PLUGIN_DIR / "rel/libevis_bitclosed.so"
    asan_so = PLUGIN_DIR / "asan/libevis_bitclosed.so"
    if rel_so.is_file() and asan_so.is_file():
        return str(rel_so), str(asan_so)
    raise RuntimeError(f"Expected built test plugins at {rel_so} and {asan_so}")


def _run(cmd, env=None, check=True):
    r = subprocess.run([str(x) for x in cmd], capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(map(str, cmd))}\nSTDOUT:\n{r.stdout[-1500:]}\nSTDERR:\n{r.stderr[-2500:]}")
    return r


def _asan_env():
    asan_lib = _run(["g++", "-print-file-name=libasan.so"]).stdout.strip()
    ubsan_lib = _run(["g++", "-print-file-name=libubsan.so"]).stdout.strip()
    env = _env_with_cargo()
    env["LD_PRELOAD"] = f"{asan_lib}:{ubsan_lib}"
    env["ASAN_OPTIONS"] = "detect_leaks=0:alloc_dealloc_mismatch=0"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    return env


# Comprehensive C benchmark/correctness kernel source covering ALL 10 forms (32 & 64-bit) + near-candidate side effect.
SYNTHETIC_C = r"""
#include <stdint.h>
#include <string.h>

// 1. select_blsr_mask 64-bit: while (r > 0) { x &= x - 1; r--; } return ctz(x)
__attribute__((noinline))
uint64_t c_select_blsr_u64(uint64_t x, uint64_t r) {
    while (r > 0) {
        x &= x - 1;
        r -= 1;
    }
    return x ? (uint64_t)__builtin_ctzll(x) : 64ULL;
}

// 2. select_blsr_mask 32-bit
__attribute__((noinline))
uint32_t c_select_blsr_u32(uint32_t x, uint32_t r) {
    while (r > 0) {
        x &= x - 1;
        r -= 1;
    }
    return x ? (uint32_t)__builtin_ctz(x) : 32U;
}

// 3. select_blsr_mask 64-bit bounded 0..64 (`rsdict` exact shape with `x ^= x & -x`)
__attribute__((noinline))
uint64_t c_select_blsr_bounded_u64(uint64_t code, uint64_t rank) {
    for (uint64_t i = 0; i < 64; ++i) {
        uint64_t t = code & (0ULL - code);
        if (rank == 0)
            return code ? (uint64_t)__builtin_ctzll(code) : 64ULL;
        rank -= 1;
        code ^= t;
    }
    return 64ULL;
}

// 4. select_blsr_mask 64-bit with x != 0 guard
__attribute__((noinline))
uint64_t c_select_blsr_zguard_u64(uint64_t x, uint64_t r) {
    while (r > 0 && x != 0) {
        x &= x - 1;
        r -= 1;
    }
    return x;
}

// 5. select_bitscan 64-bit (`for i in 0..64` select1)
__attribute__((noinline))
uint64_t c_select_bitscan1_u64(uint64_t x, uint64_t r) {
    for (uint64_t i = 0; i < 64; ++i) {
        if ((x >> i) & 1ULL) {
            if (r == 0) return i;
            r -= 1;
        }
    }
    return 64ULL;
}

// 6. select_bitscan 32-bit (`for i in 0..32` select0; disable full unroll so OptimizerEarly sees the loop)
__attribute__((noinline))
uint32_t c_select_bitscan0_u32(uint32_t x, uint32_t r) {
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < 32; ++i) {
        if (((x >> i) & 1U) == 0U) {
            if (r == 0) return i;
            r -= 1;
        }
    }
    return 32U;
}

// 7. unary_l1 64-bit capped (returns count in low 64, residual word via out ptr)
__attribute__((noinline))
uint64_t c_unary_l1_u64(uint64_t w, uint64_t max_k, uint64_t *rem_out) {
    uint64_t c = 0;
    while (c < max_k && (int64_t)w < 0) {
        c += 1;
        w <<= 1;
    }
    *rem_out = w;
    return c;
}

// 8. unary_l1 32-bit uncapped
__attribute__((noinline))
uint32_t c_unary_l1_u32(uint32_t w, uint32_t *rem_out) {
    uint32_t c = 0;
    while ((int32_t)w < 0) {
        c += 1;
        w <<= 1;
    }
    *rem_out = w;
    return c;
}

// 9. unary_l0 64-bit capped (no word != 0 guard -> w == 0 must return max_k!)
__attribute__((noinline))
uint64_t c_unary_l0_capped_u64(uint64_t w, uint64_t max_k, uint64_t *rem_out) {
    uint64_t c = 0;
    while (c < max_k && (int64_t)w >= 0) {
        c += 1;
        w <<= 1;
    }
    *rem_out = w;
    return c;
}

// 10. unary_l0 64-bit with word != 0 guard (w == 0 must return 0!)
__attribute__((noinline))
uint64_t c_unary_l0_zguard_u64(uint64_t w, uint64_t *rem_out) {
    uint64_t c = 0;
    while (w != 0 && (int64_t)w >= 0) {
        c += 1;
        w <<= 1;
    }
    *rem_out = w;
    return c;
}

// 11. unary_t1 64-bit capped
__attribute__((noinline))
uint64_t c_unary_t1_u64(uint64_t w, uint64_t max_k, uint64_t *rem_out) {
    uint64_t c = 0;
    while (c < max_k && (w & 1ULL)) {
        c += 1;
        w >>= 1;
    }
    *rem_out = w;
    return c;
}

// 12. unary_t0 32-bit capped
__attribute__((noinline))
uint32_t c_unary_t0_u32(uint32_t w, uint32_t max_k, uint32_t *rem_out) {
    uint32_t c = 0;
    while (c < max_k && (w & 1U) == 0U) {
        c += 1;
        w >>= 1;
    }
    *rem_out = w;
    return c;
}

// 13. unary_idx_l1 32-bit: C bit-cursor Rice unary decoder with cold refill & EOF check (exact `alac` shape)
typedef struct {
    const uint8_t *buf_ptr;
    uint64_t buf_len;
    uint32_t current;
    uint8_t current_len;
    uint8_t current_pos;
} BitReader32;

__attribute__((noinline))
uint32_t c_unary_idx_l1_u32(BitReader32 *r, uint32_t max_q) {
    uint32_t q = 0;
    if (max_q == 0) return 0;
    const uint8_t *bp = r->buf_ptr;
    uint64_t blen = r->buf_len;
    uint32_t cur = r->current;
    uint8_t clen = r->current_len;
    uint8_t pos = r->current_pos;
    for (;;) {
        uint64_t rem_bits = (blen << 3) + (uint64_t)(uint8_t)(clen - pos);
        if (rem_bits == 0) {
            r->buf_ptr = bp; r->buf_len = blen; r->current = cur; r->current_len = clen; r->current_pos = pos;
            return 0xFFFFFFFFU;
        }
        uint32_t shifted;
        if ((uint32_t)(32U - (uint32_t)pos) > 1U) {
            shifted = cur << (pos & 31U);
            pos = (uint8_t)(pos + 1U);
        } else {
            shifted = cur << (pos & 31U);
            uint32_t next_w = 0;
            uint8_t take = blen >= 4 ? 4 : (uint8_t)blen;
            if (take == 4) {
                uint32_t raw;
                memcpy(&raw, bp, 4);
                next_w = __builtin_bswap32(raw);
            } else {
                if (take >= 1) next_w |= ((uint32_t)bp[0]) << 24;
                if (take >= 2) next_w |= ((uint32_t)bp[1]) << 16;
                if (take >= 3) next_w |= ((uint32_t)bp[2]) << 8;
            }
            bp += take;
            blen -= take;
            cur = next_w;
            clen = (uint8_t)(take * 8);
            pos = 0;
        }
        r->current_pos = pos;
        if ((int32_t)shifted >= 0) {
            r->buf_ptr = bp; r->buf_len = blen; r->current = cur; r->current_len = clen;
            return q;
        }
        q += 1;
        if (q == max_q) {
            r->buf_ptr = bp; r->buf_len = blen; r->current = cur; r->current_len = clen;
            return q;
        }
    }
}

// 14. Near-candidate loop that MUST be refused (volatile side effect inside BLSR loop -> survey_rejected)
__attribute__((noinline))
uint64_t c_refused_volatile_blsr(uint64_t x, uint64_t r, volatile uint64_t *sink) {
    while (r > 0) {
        *sink = x;
        x &= x - 1;
        r -= 1;
    }
    return x;
}
"""


class BitReader32(ctypes.Structure):
    _fields_ = [
        ("buf_ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("buf_len", ctypes.c_uint64),
        ("current", ctypes.c_uint32),
        ("current_len", ctypes.c_uint8),
        ("current_pos", ctypes.c_uint8),
    ]


class TestW4Bitclosed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rel_so, cls.asan_so = ensure_test_plugins()
        os.environ["EVIS_BITCLOSED_PLUGIN"] = cls.rel_so

    def test_01_formal_proofs_and_mutants(self):
        """All 44 dual-solver proofs (V2 algebra + V1 40 ELF kernels + host CPU + x86-model + 10 mutants)."""
        rows = bitclosed_proofs.prove(plugin_so=self.rel_so, workers=2, include_model=True)
        self.assertEqual(len(rows), 44)
        for r in rows:
            self.assertTrue(r["proved"], f"Proof failed: {r}")
        mut_row = next(r for r in rows if "mutants" in r["name"])
        required_mutants = {
            "select_off_by_one_r",
            "select_missing_r_ge_64_guard",
            "select_missing_x_eq_0_guard",
            "select_wrong_r_eq_popcnt_exit",
            "unary_all_ones_shift64_ub",
            "unary_max_k_zero_mismatch",
            "unary_wrong_bit_polarity",
            "unary_idx_missing_refill_guard",
            "unary_l0_missing_zero_branch",
        }
        self.assertTrue(required_mutants <= set(mut_row["said"]), f"Missing required mutants: {required_mutants - set(mut_row['said'])}")
        for name, verdict in mut_row["said"].items():
            self.assertEqual(tuple(verdict), ("sat", "sat"), f"Mutant {name} not rejected by both solvers: {verdict}")
        self.assertTrue(mut_row["wd01"]["rejected"], f"WD-01 unfrozen undef mutant not rejected: {mut_row['wd01']}")

    def test_02_synthetic_c_e2e_proofs_lowering_and_execution(self):
        """Survey, V0 Layer-1 prove, lower, disassemble, and run exhaustive edge cases on all C bit-loop variants."""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            c_path = td / "bench.c"
            c_path.write_text(SYNTHETIC_C)
            bc_path = td / "bench.bc"
            contracts_dir = td / "contracts"
            survey_dir = td / "survey"
            plan_path = td / "plan.json"
            log_path = td / "lower.jsonl"
            contracts_dir.mkdir()
            survey_dir.mkdir()

            # Emit unoptimized O3-ready bitcode with target features (+bmi2 +bmi +lzcnt +popcnt)
            _run([CLANG, "-O3", "-march=raptorlake", "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-c", c_path, "-o", bc_path])

            # Extract Layer-1 contracts + survey at OptimizerEarly
            env = _env_with_cargo()
            env["EVIS_CONTRACT_OUT"] = str(contracts_dir)
            env["EVIS_BITCLOSED_SURVEY"] = str(survey_dir)
            _run([LLVM / "opt", f"-load-pass-plugin={self.rel_so}", "-passes=default<O3>", "-disable-output", bc_path], env=env)

            # Run planner & verify structured planner_refusals
            log = arbiter.PlannerLog()
            token = arbiter.pending_log.set(log)
            try:
                cands, evidence, rows = bitclosed_planner.make(
                    contracts_dir, survey_dir, workers=2, plugin_so=self.rel_so, default_hook="optimizer_early"
                )
            finally:
                arbiter.pending_log.reset(token)

            planned_fns = {c.function: c.params["form"] for c in cands}
            expected_forms = {
                "c_select_blsr_u64": "select_blsr_mask",
                "c_select_blsr_u32": "select_blsr_mask",
                "c_select_blsr_bounded_u64": "select_blsr_mask",
                "c_select_blsr_zguard_u64": "select_blsr_mask",
                "c_select_bitscan1_u64": "select_bitscan",
                "c_select_bitscan0_u32": "select_bitscan",
                "c_unary_l1_u64": "unary_l1",
                "c_unary_l1_u32": "unary_l1",
                "c_unary_l0_capped_u64": "unary_l0",
                "c_unary_l0_zguard_u64": "unary_l0",
                "c_unary_t1_u64": "unary_t1",
                "c_unary_t0_u32": "unary_t0",
                "c_unary_idx_l1_u32": "unary_idx_l1",
            }
            for fn, want_form in expected_forms.items():
                self.assertIn(fn, planned_fns, f"Function {fn} was not planned! Rows={[r for r in rows if r['function'] == fn]}")
                self.assertEqual(planned_fns[fn], want_form)

            # Near-candidate with volatile store MUST be refused cleanly in planner_refusals (zero silent drops!)
            vol_refs = [r for r in log.refusals if r["function"] == "c_refused_volatile_blsr"]
            self.assertEqual(len(vol_refs), 1, f"Expected structured refusal for c_refused_volatile_blsr, got {log.refusals}")
            self.assertEqual(vol_refs[0]["family"], "bitclosed")
            self.assertEqual(vol_refs[0]["stage"], "survey_rejected")

            # Write plan & compile BOTH baseline (-O3) and lowered shared libraries
            bitclosed_planner.write_plan(plan_path, cands, "0" * 64)
            base_bc = td / "base_opt.bc"
            opt_bc = td / "evis_opt.bc"
            _run([LLVM / "opt", "-passes=default<O3>", bc_path, "-o", base_bc])

            env_low = _env_with_cargo()
            env_low["EVIS_BITCLOSED_PLAN"] = str(plan_path)
            env_low["EVIS_BITCLOSED_LOG"] = str(log_path)
            _run([LLVM / "opt", f"-load-pass-plugin={self.rel_so}", "-passes=default<O3>", bc_path, "-o", opt_bc], env=env_low)

            lower_events = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
            lowered_fns = {e["function"] for e in lower_events if e["action"] == "lowered"}
            self.assertEqual(lowered_fns, set(expected_forms.keys()), f"Lowering log: {lower_events}")

            # Compile to shared objects and inspect disassembly for real PDEP / TZCNT / LZCNT instructions
            base_o, opt_o = td / "base.o", td / "opt.o"
            base_so, opt_so = td / "libbase.so", td / "libopt.so"
            _run([LLVM / "llc", "-O3", "-mcpu=raptorlake", "-relocation-model=pic", "-filetype=obj", base_bc, "-o", base_o])
            _run([LLVM / "llc", "-O3", "-mcpu=raptorlake", "-relocation-model=pic", "-filetype=obj", opt_bc, "-o", opt_o])
            _run([CLANG, "-shared", base_o, "-o", base_so])
            _run([CLANG, "-shared", opt_o, "-o", opt_so])

            dis = _run(["objdump", "-d", "-M", "intel", opt_o]).stdout
            self.assertIn("pdep", dis, "Lowered object missing PDEP instruction")
            self.assertIn("tzcnt", dis, "Lowered object missing TZCNT instruction")
            self.assertIn("lzcnt", dis, "Lowered object missing LZCNT instruction")

            # Also run ASan/UBSan on `opt` for kernels + survey + lower on this exact bitcode!
            env_asan = _asan_env()
            env_asan["EVIS_BITCLOSED_SURVEY"] = str(td / "asan_survey")
            env_asan["EVIS_BITCLOSED_PLAN"] = str(plan_path)
            _run([LLVM / "opt", f"-load-pass-plugin={self.asan_so}", "-passes=default<O3>", "-disable-output", bc_path], env=env_asan)

            # Exhaustive native differential testing: base_so vs opt_so across ALL edge cases!
            lb = ctypes.CDLL(str(base_so))
            lo = ctypes.CDLL(str(opt_so))

            u64, u32 = ctypes.c_uint64, ctypes.c_uint32
            p64, p32 = ctypes.POINTER(u64), ctypes.POINTER(u32)

            words64 = [
                0, 1, 2, 3, (1 << 63), (1 << 63) | 1, (1 << 64) - 1, (1 << 64) - 2,
                0x5555555555555555, 0xAAAAAAAAAAAAAAAA, 0xF00000000000000F, 0x00000000FFFFFFFF,
                0xFFFFFFFF00000000, 0x8000000000000000, 0x7FFFFFFFFFFFFFFF, 0xFF00FF00FF00FF00,
                0x0123456789ABCDEF, 0xFEDCBA9876543210,
            ]
            ranks = [0, 1, 2, 3, 7, 15, 31, 32, 33, 62, 63, 64, 65, 100]

            for fn in ("c_select_blsr_u64", "c_select_blsr_bounded_u64", "c_select_blsr_zguard_u64", "c_select_bitscan1_u64"):
                fb, fo = getattr(lb, fn), getattr(lo, fn)
                fb.argtypes = fo.argtypes = [u64, u64]
                fb.restype = fo.restype = u64
                for x in words64:
                    pc = x.bit_count()
                    for r in set(ranks + [max(0, pc - 1), pc, pc + 1]):
                        self.assertEqual(fo(x, r), fb(x, r), f"{fn}(x={x:#x}, r={r}) mismatch")

            for fn in ("c_select_blsr_u32", "c_select_bitscan0_u32"):
                fb, fo = getattr(lb, fn), getattr(lo, fn)
                fb.argtypes = fo.argtypes = [u32, u32]
                fb.restype = fo.restype = u32
                for x in words64:
                    x32 = x & 0xFFFFFFFF
                    pc = x32.bit_count()
                    for r in set([0, 1, 2, 15, 30, 31, 32, 33, max(0, pc - 1), pc, pc + 1, 32 - pc]):
                        self.assertEqual(fo(x32, r), fb(x32, r), f"{fn}(x={x32:#x}, r={r}) mismatch")

            for fn in ("c_unary_l1_u64", "c_unary_l0_capped_u64", "c_unary_t1_u64"):
                fb, fo = getattr(lb, fn), getattr(lo, fn)
                fb.argtypes = fo.argtypes = [u64, u64, p64]
                fb.restype = fo.restype = u64
                for w in words64:
                    for k in [0, 1, 2, 7, 31, 32, 63, 64, 65, 100]:
                        rb, ro = u64(0), u64(0)
                        cb, co = fb(w, k, ctypes.byref(rb)), fo(w, k, ctypes.byref(ro))
                        self.assertEqual((co, ro.value), (cb, rb.value), f"{fn}(w={w:#x}, k={k}) mismatch")

            for fn in ("c_unary_l0_zguard_u64",):
                fb, fo = getattr(lb, fn), getattr(lo, fn)
                fb.argtypes = fo.argtypes = [u64, p64]
                fb.restype = fo.restype = u64
                for w in words64:
                    rb, ro = u64(0), u64(0)
                    cb, co = fb(w, ctypes.byref(rb)), fo(w, ctypes.byref(ro))
                    self.assertEqual((co, ro.value), (cb, rb.value), f"{fn}(w={w:#x}) mismatch")

            fb, fo = lb.c_unary_l1_u32, lo.c_unary_l1_u32
            fb.argtypes = fo.argtypes = [u32, p32]
            fb.restype = fo.restype = u32
            for w in words64:
                w32 = w & 0xFFFFFFFF
                rb, ro = u32(0), u32(0)
                cb, co = fb(w32, ctypes.byref(rb)), fo(w32, ctypes.byref(ro))
                self.assertEqual((co, ro.value), (cb, rb.value), f"c_unary_l1_u32(w={w32:#x}) mismatch")

            fb, fo = lb.c_unary_t0_u32, lo.c_unary_t0_u32
            fb.argtypes = fo.argtypes = [u32, u32, p32]
            fb.restype = fo.restype = u32
            for w in words64:
                w32 = w & 0xFFFFFFFF
                for k in [0, 1, 2, 15, 31, 32, 33, 50]:
                    rb, ro = u32(0), u32(0)
                    cb, co = fb(w32, k, ctypes.byref(rb)), fo(w32, k, ctypes.byref(ro))
                    self.assertEqual((co, ro.value), (cb, rb.value), f"c_unary_t0_u32(w={w32:#x}, k={k}) mismatch")

            # Exhaustive test of c_unary_idx_l1_u32 across pos, cur_len, buf_len, refill boundaries, cap=9, EOF!
            fb, fo = lb.c_unary_idx_l1_u32, lo.c_unary_idx_l1_u32
            fb.argtypes = fo.argtypes = [ctypes.POINTER(BitReader32), u32]
            fb.restype = fo.restype = u32
            tail_bytes = (ctypes.c_uint8 * 16)(0xFF, 0xFF, 0x00, 0xAA, 0xFF, 0x7F, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x55, 0xFF, 0x80, 0x00)
            for cur in (0x00000000, 0xFFFFFFFF, 0xFFFFFF00, 0xFFFF0000, 0x80000000, 0xFE000000, 0xFF800000, 0x7FFFFFFF, 0xAAAAAAAA):
                for cur_len in (0, 8, 16, 24, 32):
                    for pos in (0, 1, 7, 15, 22, 23, 24, 29, 30, 31, 32):
                        if pos > cur_len:
                            continue
                        for blen in (0, 1, 4, 8):
                            for max_q in (0, 1, 5, 9):
                                rb = BitReader32(tail_bytes, blen, cur, cur_len, pos)
                                ro = BitReader32(tail_bytes, blen, cur, cur_len, pos)
                                qb = fb(ctypes.byref(rb), max_q)
                                qo = fo(ctypes.byref(ro), max_q)
                                self.assertEqual(
                                    (qo, ro.current, ro.current_len, ro.current_pos, ro.buf_len),
                                    (qb, rb.current, rb.current_len, rb.current_pos, rb.buf_len),
                                    f"c_unary_idx_l1_u32(cur={cur:#x}, len={cur_len}, pos={pos}, blen={blen}, max_q={max_q}) mismatch",
                                )

    def test_03_feature_gate_refusal_no_bmi2_no_lzcnt(self):
        """Without +bmi2/+bmi/+lzcnt, survey MUST refuse, planner MUST record `feature_rejected`, and lowering MUST NOT rewrite."""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            c_path = td / "nobmi.c"
            c_path.write_text(SYNTHETIC_C)
            bc_path = td / "nobmi.bc"
            contracts_dir = td / "contracts"
            survey_dir = td / "survey"
            contracts_dir.mkdir()
            survey_dir.mkdir()

            # Baseline x86-64: NO bmi, NO bmi2, NO lzcnt, NO popcnt!
            _run([CLANG, "-O3", "-march=x86-64", "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-popcnt",
                  "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-c", c_path, "-o", bc_path])

            env = _env_with_cargo()
            env["EVIS_CONTRACT_OUT"] = str(contracts_dir)
            env["EVIS_BITCLOSED_SURVEY"] = str(survey_dir)
            _run([LLVM / "opt", f"-load-pass-plugin={self.rel_so}", "-passes=default<O3>", "-disable-output", bc_path], env=env)

            log = arbiter.PlannerLog()
            token = arbiter.pending_log.set(log)
            try:
                cands, _, rows = bitclosed_planner.make(
                    contracts_dir, survey_dir, workers=2, plugin_so=self.rel_so, default_hook="optimizer_early"
                )
            finally:
                arbiter.pending_log.reset(token)

            self.assertEqual(len(cands), 0, f"Expected 0 candidates without +bmi2/+bmi/+lzcnt, got {cands}")
            feat_refs = [r for r in log.refusals if r["stage"] == "feature_rejected"]
            self.assertGreaterEqual(len(feat_refs), 12, f"Expected >=12 feature_rejected refusals, got {log.refusals}")
            self.assertTrue(all(r["family"] == "bitclosed" for r in feat_refs))

            # Even if a forged plan entry tries to force lowering on -mno-bmi2, lowerBitclosed MUST refuse and emit zero PDEP!
            forged = {
                "entries": [
                    {
                        "id": "forged-nobmi2",
                        "engine": "seq",
                        "kind": "seq_bitclosed",
                        "function": "c_select_blsr_u64",
                        "hook": "optimizer_early",
                        "header": next(r["header"] for r in rows if r["function"] == "c_select_blsr_u64"),
                        "params": {
                            "form": "select_blsr_mask",
                            "width": 64,
                            "kernel": bitclosed_proofs.digest("select_blsr_mask", 64, plugin_so=self.rel_so),
                        },
                    }
                ]
            }
            forged_plan = td / "forged.json"
            forged_plan.write_text(json.dumps(forged))
            log_path = td / "forged_log.jsonl"
            env_f = _env_with_cargo()
            env_f["EVIS_BITCLOSED_PLAN"] = str(forged_plan)
            env_f["EVIS_BITCLOSED_LOG"] = str(log_path)
            _run([LLVM / "opt", f"-load-pass-plugin={self.rel_so}", "-passes=default<O3>", "-disable-output", bc_path], env=env_f)
            events = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["action"], "skipped")
            self.assertIn("+bmi2", events[0]["why"])

            # ASan/UBSan check on feature-refused survey + skipped lower
            env_asan = _asan_env()
            env_asan["EVIS_BITCLOSED_SURVEY"] = str(td / "asan_nobmi")
            env_asan["EVIS_BITCLOSED_PLAN"] = str(forged_plan)
            _run([LLVM / "opt", f"-load-pass-plugin={self.asan_so}", "-passes=default<O3>", "-disable-output", bc_path], env=env_asan)

    def test_04_real_val_fresh_v3_rsdict_and_alac(self):
        """Real open Val-Fresh v3 `rsdict` (select1/select0) and `alac` (decode_rice_symbol): V0 proof, lowering, asm, ASan."""
        ir_root = Path("/tmp/w4_t4_ir")
        rsdict_bcs = list(ir_root.rglob("*rsdict*.no-opt.bc")) if ir_root.is_dir() else []
        alac_bcs = list(ir_root.rglob("*alac*.no-opt.bc")) if ir_root.is_dir() else []
        if not rsdict_bcs or not alac_bcs:
            self.skipTest("Val-Fresh v3 probe bitcode not present in /tmp/w4_t4_ir")

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for tag, bc_path, want_substr, want_form, want_insn in (
                ("rsdict", rsdict_bcs[0], "select1", "select_blsr_mask", "pdep"),
                ("alac", alac_bcs[0], "decode_rice_symbol", "unary_idx_l1", "lzcnt"),
            ):
                cdir, sdir = td / f"{tag}_contracts", td / f"{tag}_survey"
                cdir.mkdir()
                sdir.mkdir()
                plan_p, log_p, opt_bc, opt_o = td / f"{tag}_plan.json", td / f"{tag}_log.jsonl", td / f"{tag}_opt.bc", td / f"{tag}_opt.o"

                env = _env_with_cargo()
                env["EVIS_CONTRACT_OUT"] = str(cdir)
                env["EVIS_BITCLOSED_SURVEY"] = str(sdir)
                _run([LLVM / "opt", f"-load-pass-plugin={self.rel_so}", "-passes=default<O3>", "-disable-output", bc_path], env=env)

                cands, _, rows = bitclosed_planner.make(cdir, sdir, workers=2, plugin_so=self.rel_so, default_hook="optimizer_early")
                matched = [c for c in cands if want_substr in c.function and c.params["form"] == want_form]
                self.assertGreaterEqual(len(matched), 1, f"{tag}: expected proved candidate for {want_substr}, rows={rows}")

                bitclosed_planner.write_plan(plan_p, cands, "0" * 64)
                env_low = _env_with_cargo()
                env_low["EVIS_BITCLOSED_PLAN"] = str(plan_p)
                env_low["EVIS_BITCLOSED_LOG"] = str(log_p)
                _run([LLVM / "opt", f"-load-pass-plugin={self.rel_so}", "-passes=default<O3>", bc_path, "-o", opt_bc], env=env_low)
                events = [json.loads(line) for line in log_p.read_text().splitlines() if line.strip()]
                self.assertTrue(any(e["action"] == "lowered" and want_substr in e["function"] for e in events), f"{tag} log={events}")

                _run([LLVM / "llc", "-O3", "-mcpu=raptorlake", "-filetype=obj", opt_bc, "-o", opt_o])
                dis = _run(["objdump", "-d", "-M", "intel", opt_o]).stdout
                self.assertIn(want_insn, dis, f"{tag}: expected {want_insn} in lowered x86-64 disassembly")

                # ASan/UBSan check via `opt` (NEVER via rustc -Zllvm-plugins!)
                env_asan = _asan_env()
                env_asan["EVIS_BITCLOSED_SURVEY"] = str(td / f"asan_{tag}")
                env_asan["EVIS_BITCLOSED_PLAN"] = str(plan_p)
                _run([LLVM / "opt", f"-load-pass-plugin={self.asan_so}", "-passes=default<O3>", "-disable-output", bc_path], env=env_asan)


if __name__ == "__main__":
    unittest.main(verbosity=2)
