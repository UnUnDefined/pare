#!/usr/bin/env python3
"""Wave 3 Track 4 tests:
  Part A: C/C++ 32-bit unsigned index no-wrap guards (evis_clang_guard.cpp + apart_guard.py)
  Part B: Byte-assembled integer load Anti-SLP veto (evis_hints.cpp)
  Part C: seq_bitbuf_refill one-shot gate, MIN_BYTES=3 check, truthful cost model, refusal telemetry

    python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_w3_cc_nowrap_and_slp.py [-v] [Class ...]

Set SANITIZE=1 to run against the ASan + UBSan plugin (target/evis/asan/libevis.so).
"""
import atexit
import copy
import ctypes
import functools
import json
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import evis_test_plugin  # noqa: E402
from evis_opt import arbiter  # noqa: E402
from evis_opt.types import CostVector, LoopFacts, OptCandidate  # noqa: E402
from pare_clang import apart_guard, driver as clang_driver  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86 import bitbuf_planner, bitbuf_proofs, kernels  # noqa: E402

ASAN = os.environ.get("SANITIZE") == "1"
WORK = Path(tempfile.mkdtemp(prefix=f"w3t4-test-{os.getpid()}-", dir=str(ROOT / "target")))
atexit.register(lambda: shutil.rmtree(WORK, ignore_errors=True))
once = functools.lru_cache(None)


def _run(cmd, env=None, ok=True, **kw):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k not in ("RUSTFLAGS", "SANITIZE")}
    r = subprocess.run([str(x) for x in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}},
                       capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600, **kw)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:400]}\n{r.stderr[-3000:]}")
    return r


@once
def evis_plugin():
    return evis_test_plugin.evis(ASAN)


@once
def watched():
    """Environment needed when a host binary (opt/rustc) loads an ASan+UBSan plugin."""
    if not ASAN:
        return {}
    libs = " ".join(_run(["gcc", f"-print-file-name={x}"]).stdout.strip() for x in ("libasan.so", "libubsan.so"))
    return {
        "LD_PRELOAD": libs,
        "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0",
        "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
    }


def _compile_c_with_driver(src_path, work_dir, flags):
    """Run pare_clang.driver.compile_file, injecting watched() env & ASan plugin when SANITIZE=1."""
    plug = str(evis_plugin())
    orig_plugin = clang_driver.plugin
    orig_opt = clang_driver.opt
    try:
        clang_driver.plugin = lambda: plug
        if ASAN:
            w = watched()

            def opt_watched(ir, out, *, load=False, passes="default<O3>", flags=(), **env):
                extra = {**w, **env} if load else env
                return orig_opt(ir, out, load=load, passes=passes, flags=flags, **extra)

            clang_driver.opt = opt_watched
        return clang_driver.compile_file(src_path, work_dir, flags=flags)
    finally:
        clang_driver.plugin = orig_plugin
        clang_driver.opt = orig_opt


# ===================================================================================================
# Part A: C/C++ 32-Bit Unsigned Index No-Wrap Guards
# ===================================================================================================

PART_A_C_SOURCE = r"""
#include <stdint.h>

/* speexdsp-shaped read-only loop: 32-bit unsigned index arithmetic (mul + add - sub) feeding 4 contiguous float loads */
float interp_gather_u32(const float *table, const float *in, uint32_t n,
                        uint32_t base, uint32_t stride, uint32_t sub_off) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t idx = (uint32_t)(base + i * stride) - sub_off;
        float v = in[i];
        s0 += v * table[idx];
        s1 += v * table[idx + 1u];
        s2 += v * table[idx + 2u];
        s3 += v * table[idx + 3u];
    }
    return s0 + s1 + s2 + s3;
}

/* fann_run-shaped 24-byte struct array + modular stride-4 exit (i != n, i += 4) with 32-bit unsigned index masks */
struct Node24 {
    uint64_t a;
    uint64_t b;
    float value;
    uint32_t pad;
};

float stride4_u32_mask(const struct Node24 *neurons, const float *weights, unsigned int n) {
    float sum = 0.0f;
    unsigned int i = n & 3u;
    switch (i) {
    case 3: sum += weights[2] * neurons[2].value; /* fallthrough */
    case 2: sum += weights[1] * neurons[1].value; /* fallthrough */
    case 1: sum += weights[0] * neurons[0].value; /* fallthrough */
    case 0: break;
    }
    for (; i != n; i += 4u) {
        sum += weights[i]      * neurons[i].value
             + weights[i + 1u] * neurons[i + 1u].value
             + weights[i + 2u] * neurons[i + 2u].value
             + weights[i + 3u] * neurons[i + 3u].value;
    }
    return sum;
}

/* Untouched straight-line function: must be preserved identically by evis_clang_guard */
uint64_t untouched_scalar(uint64_t x, uint64_t y) {
    uint64_t z = (x ^ (y << 7)) + 0x9e3779b97f4a7c15ULL;
    return z ^ (z >> 29);
}
"""


def _extract_ir_function(ll_text, name):
    m = re.search(rf"^define [^\n]*@{re.escape(name)}\([^)]*\)[^{{]*\{{.*?^\}}", ll_text, re.M | re.S)
    return m.group(0) if m else None


class Node24(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint64), ("b", ctypes.c_uint64), ("value", ctypes.c_float), ("pad", ctypes.c_uint32)]


class PartANoWrapLemmas(unittest.TestCase):
    def test_nowrap_lemmas_both_solvers(self):
        rows = apart_guard.nowrap_lemmas()
        good = [(name, ok, exp) for name, ok, exp in rows if exp]
        bad = [(name, ok, exp) for name, ok, exp in rows if not exp]
        self.assertGreaterEqual(len(good), 7, f"expected >=7 positive no-wrap lemmas, got {len(good)}")
        self.assertGreaterEqual(len(bad), 3, f"expected >=3 adversarial negative no-wrap mutants, got {len(bad)}")
        for name, ok, exp in good:
            with self.subTest(lemma=name):
                self.assertTrue(ok, f"good lemma {name} was not proved by both solvers")
        for name, ok, exp in bad:
            with self.subTest(mutant=name):
                self.assertFalse(ok, f"negative mutant {name} was not refuted by both solvers")


class PartANoWrapEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = WORK / "part_a"
        cls.dir.mkdir(parents=True, exist_ok=True)
        cls.src = cls.dir / "nowrap_cases.c"
        cls.src.write_text(PART_A_C_SOURCE, encoding="utf-8")
        flags = ["-std=gnu17", "-DNDEBUG", "-march=x86-64-v3", "-fPIC"]
        cls.res = _compile_c_with_driver(cls.src, cls.dir, flags)
        clang_driver.plain(cls.src, cls.dir, flags=flags)

        clang_bin = str(clang_driver.clang() / "bin/clang")
        _run([clang_bin, "-O3", *flags, "-shared", str(cls.src), "-o", str(cls.dir / "libplain.so")])
        _run([clang_bin, "-O3", "-shared", str(cls.res["object"]), "-o", str(cls.dir / "libpare.so")])
        cls.lib_plain = ctypes.CDLL(str(cls.dir / "libplain.so"))
        cls.lib_pare = ctypes.CDLL(str(cls.dir / "libpare.so"))
        for lib in (cls.lib_plain, cls.lib_pare):
            lib.interp_gather_u32.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                                              ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
            lib.interp_gather_u32.restype = ctypes.c_float
            lib.stride4_u32_mask.argtypes = [ctypes.POINTER(Node24), ctypes.POINTER(ctypes.c_float), ctypes.c_uint32]
            lib.stride4_u32_mask.restype = ctypes.c_float
            lib.untouched_scalar.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
            lib.untouched_scalar.restype = ctypes.c_uint64

    def test_guards_proved_and_gathers_eliminated(self):
        self.assertIn("interp_gather_u32#0", self.res["guards"], f"guards={self.res['guards']} refused={self.res['guards_refused']}")
        self.assertIn("stride4_u32_mask#0", self.res["guards"], f"guards={self.res['guards']} refused={self.res['guards_refused']}")
        self.assertEqual(self.res["guards_refused"], {})
        self.assertEqual(self.res["guards"]["interp_gather_u32#0"]["noalias"], [])
        self.assertEqual(self.res["guards"]["stride4_u32_mask#0"]["noalias"], [])

        objdump = _run(["objdump", "-d", str(self.res["object"])]).stdout
        m = re.search(r"<interp_gather_u32\.pare\.fast\.0>:(.*?)(?:\n\n|\Z)", objdump, re.S)
        self.assertIsNotNone(m, "missing outlined fast copy interp_gather_u32.pare.fast.0")
        fast_asm = m.group(1)
        self.assertNotIn("vgather", fast_asm, f"vgather still present in guarded fast copy:\n{fast_asm}")
        self.assertRegex(fast_asm, r"vmovups|vfmadd|vmulps", f"expected vector float ops in fast copy:\n{fast_asm}")

    def test_untouched_function_preserved_verbatim(self):
        plain_ll = (self.dir / "plain.ll").read_text(encoding="utf-8")
        pare_ll = (self.dir / "pare.ll").read_text(encoding="utf-8")
        f_plain = _extract_ir_function(plain_ll, "untouched_scalar")
        f_pare = _extract_ir_function(pare_ll, "untouched_scalar")
        self.assertIsNotNone(f_plain)
        self.assertEqual(f_plain, f_pare, "untouched_scalar IR changed unexpectedly")
        for x, y in ((0, 0), (1, 2), (0xdeadbeefcafebabe, 0x0123456789abcdef)):
            self.assertEqual(self.lib_plain.untouched_scalar(x, y), self.lib_pare.untouched_scalar(x, y))

    def test_native_execution_edge_and_wraparound_cases(self):
        table = (ctypes.c_float * 512)(*[(i * 0.375 - 12.25) for i in range(512)])
        inp = (ctypes.c_float * 512)(*[((i % 19) * 0.25 + 0.5) for i in range(512)])
        weights = (ctypes.c_float * 512)(*[((i % 13) * 0.5 - 3.0) for i in range(512)])
        nodes = (Node24 * 512)(*[Node24(i, i * 3, (i % 23) * 0.25 - 2.0, 0) for i in range(512)])

        cases = [
            ("normal", 32, 10, 4, 2),
            ("trips_zero", 0, 10, 4, 2),
            ("trips_one", 1, 10, 4, 2),
            ("trips_three_below_min", 3, 10, 4, 2),
            ("step_zero", 32, 20, 0, 5),
            ("exact_u32_max_safe", 16, 0xFFFFFFF0, 1, 0xFFFFFFF0),
            ("u32_wraparound_add_mul", 16, 32, 0xFFFFFFFF, 0),
            ("u32_wraparound_crossing_max", 8, 0xFFFFFFFC, 1, 0xFFFFFFFC),
            ("sub_underflow_wrap", 8, 10, 0xFFFFFFFF, 0xFFFFFFFC),
            ("large_stride_wrap", 16, 40, 0xFFFFFFFE, 0),
        ]
        for label, n, base, stride, sub_off in cases:
            with self.subTest(case=label):
                got_plain = self.lib_plain.interp_gather_u32(table, inp, n, base, stride, sub_off)
                got_pare = self.lib_pare.interp_gather_u32(table, inp, n, base, stride, sub_off)
                self.assertEqual(struct.pack("<f", got_plain), struct.pack("<f", got_pare),
                                 f"{label}: plain={got_plain!r} pare={got_pare!r}")

        for n in (0, 1, 3, 4, 7, 8, 16, 65, 256):
            with self.subTest(stride4_n=n):
                got_plain = self.lib_plain.stride4_u32_mask(nodes, weights, n)
                got_pare = self.lib_pare.stride4_u32_mask(nodes, weights, n)
                self.assertEqual(struct.pack("<f", got_plain), struct.pack("<f", got_pare))

    def test_adversarial_nowrap_guard_mutants_refused(self):
        drafts, module_name = {}, None
        for p in (self.dir / "drafts").glob("*.json"):
            doc = json.loads(p.read_text(encoding="utf-8"))
            module_name = doc["name"]
            for loop_entry in doc.get("loops", []):
                drafts[loop_entry["id"]] = loop_entry
        self.assertIn("interp_gather_u32#0", drafts)
        self.assertIn("stride4_u32_mask#0", drafts)
        base_contracts = [c for c in schema.load(self.dir / "contracts-a", check=False).contracts
                          if c["metadata"]["module"] == module_name]

        def run_mutated_guard(draft_name, mutator, label):
            entry = copy.deepcopy(drafts[draft_name])
            contracts = copy.deepcopy(base_contracts)
            mutator(entry, contracts)
            with self.assertRaises(apart_guard.No, msg=f"adversarial mutant {label} was unexpectedly accepted") as cm:
                apart_guard.prove(entry, contracts)
            self.assertNotIn("malformed", str(cm.exception), f"mutant {label} hit schema error instead of semantic refusal: {cm.exception}")

        # Mutant 1 & 2: weaken guard contract conjunction to constant `true` (drops UINT32_MAX bound / DivOk check)
        def weaken_guard_to_true(entry, contracts):
            guard_name = entry["guard"]
            found = [c for c in contracts if c["metadata"]["function"] == guard_name and c["kind"] == "acyclic_function"]
            self.assertEqual(len(found), 1, f"guard contract for {guard_name} not found")
            nodes = found[0]["body"]["nodes"]
            changed = 0
            for i, n in enumerate(nodes):
                if n.get("op") in ("and", "ult", "ule", "eq", "ne") and n.get("w") == 1:
                    nodes[i] = {"op": "const", "w": 1, "v": "1"}
                    changed += 1
            self.assertGreater(changed, 0, f"no predicate nodes found in guard {guard_name}")

        run_mutated_guard("interp_gather_u32#0", weaken_guard_to_true, "drop_u32_bound")
        run_mutated_guard("stride4_u32_mask#0", weaken_guard_to_true, "drop_div_ok")

        # Mutant 3: perturb an address offset in the fast copy contract (breaks Bitwuzla+Z3 address equality proof)
        def perturb_fast_copy(entry, contracts):
            fast_name = entry["fast"]
            found = [c for c in contracts if c["metadata"]["function"] == fast_name and c["kind"] == "loop"]
            self.assertEqual(len(found), 1, f"fast contract for {fast_name} not found")
            changed = 0
            for n in found[0]["body"]["nodes"]:
                if n.get("op") == "const" and n.get("w") == 64 and n.get("v") == "4":
                    n["v"] = "8"
                    changed += 1
                    break
            self.assertEqual(changed, 1, "expected 64-bit constant 4 in fast loop contract")

        run_mutated_guard("interp_gather_u32#0", perturb_fast_copy, "fast_offset_mismatch")

        # Mutant 4: weaken a single no-wrap bound constant by +1 (0xFFFFFFFF -> 0x100000000 or 0xFFFF -> 0x10000)
        def off_by_one_u32_bound(entry, contracts):
            guard_name = entry["guard"]
            found = [c for c in contracts if c["metadata"]["function"] == guard_name and c["kind"] == "acyclic_function"]
            self.assertEqual(len(found), 1)
            changed = 0
            for n in found[0]["body"]["nodes"]:
                if n.get("op") == "const" and n.get("w") == 64 and n.get("v") in (str(0xFFFFFFFF), str(0xFFFF)):
                    n["v"] = str(int(n["v"]) + 1)
                    changed += 1
            self.assertGreater(changed, 0, f"expected 0xFFFFFFFF/0xFFFF bound constant in guard {guard_name}")

        run_mutated_guard("interp_gather_u32#0", off_by_one_u32_bound, "off_by_one_u32_bound")

        # Mutant 5: poison-bearing range/nonnull attribute without noundef on fast loop live-in -> refused by noundef_gate!
        def inject_poison_promise(entry, contracts):
            fast_name = entry["fast"]
            found = [c for c in contracts if c["metadata"]["function"] == fast_name and c["kind"] == "loop"]
            self.assertEqual(len(found), 1)
            li = next(x for x in found[0]["live_ins"] if x.get("ptr"))
            li["nonnull"] = True
            li["noundef"] = False

        run_mutated_guard("interp_gather_u32#0", inject_poison_promise, "poison_nonnull_without_noundef")


# ===================================================================================================
# Part B: Byte-Assembled Integer Load Anti-SLP Veto (evis_hints.cpp)
# ===================================================================================================

PART_B_RUST_SOURCE = r"""
#![allow(unused)]

// Positive 1: 8-byte LE load (etherparse::checksum::u64_16bit_word::add_slice exact shape)
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn pos_le8_etherparse(ptr: *const u8, len: usize) -> u64 {
    let slice = core::slice::from_raw_parts(ptr, len);
    let mut sum: u64 = 0;
    let end_64 = slice.len() - (slice.len() % 8);
    for i in (0..end_64).step_by(8) {
        let value = [
            *slice.get_unchecked(i),
            *slice.get_unchecked(i + 1),
            *slice.get_unchecked(i + 2),
            *slice.get_unchecked(i + 3),
            *slice.get_unchecked(i + 4),
            *slice.get_unchecked(i + 5),
            *slice.get_unchecked(i + 6),
            *slice.get_unchecked(i + 7),
        ];
        let (s, carry) = sum.overflowing_add(u64::from_le_bytes(value));
        sum = s + (carry as u64);
    }
    sum
}

// Positive 2: 8-byte BE load
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn pos_be8_checksum(ptr: *const u8, len: usize) -> u64 {
    let slice = core::slice::from_raw_parts(ptr, len);
    let mut sum: u64 = 0;
    let end_64 = slice.len() - (slice.len() % 8);
    for i in (0..end_64).step_by(8) {
        let value = [
            *slice.get_unchecked(i),
            *slice.get_unchecked(i + 1),
            *slice.get_unchecked(i + 2),
            *slice.get_unchecked(i + 3),
            *slice.get_unchecked(i + 4),
            *slice.get_unchecked(i + 5),
            *slice.get_unchecked(i + 6),
            *slice.get_unchecked(i + 7),
        ];
        let (s, carry) = sum.overflowing_add(u64::from_be_bytes(value));
        sum = s + (carry as u64);
    }
    sum
}

// Positive 3: 4-byte LE load
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn pos_le4_checksum(ptr: *const u8, len: usize) -> u32 {
    let slice = core::slice::from_raw_parts(ptr, len);
    let mut sum: u32 = 0;
    let end_32 = slice.len() - (slice.len() % 4);
    for i in (0..end_32).step_by(4) {
        let value = [
            *slice.get_unchecked(i),
            *slice.get_unchecked(i + 1),
            *slice.get_unchecked(i + 2),
            *slice.get_unchecked(i + 3),
        ];
        let (s, carry) = sum.overflowing_add(u32::from_le_bytes(value));
        sum = s + (carry as u32);
    }
    sum
}

// Positive 4: 4-byte BE load
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn pos_be4_checksum(ptr: *const u8, len: usize) -> u32 {
    let slice = core::slice::from_raw_parts(ptr, len);
    let mut sum: u32 = 0;
    let end_32 = slice.len() - (slice.len() % 4);
    for i in (0..end_32).step_by(4) {
        let value = [
            *slice.get_unchecked(i),
            *slice.get_unchecked(i + 1),
            *slice.get_unchecked(i + 2),
            *slice.get_unchecked(i + 3),
        ];
        let (s, carry) = sum.overflowing_add(u32::from_be_bytes(value));
        sum = s + (carry as u32);
    }
    sum
}

// Negative 1: non-contiguous byte offsets (gap: offset 7 replaced by 8) -> MUST NOT veto!
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn neg_gap_offsets(ptr: *const u8, len: usize) -> u64 {
    let slice = core::slice::from_raw_parts(ptr, len);
    let mut sum: u64 = 0;
    let end = slice.len() - (slice.len() % 16);
    for i in (0..end).step_by(16) {
        let value = [
            *slice.get_unchecked(i),
            *slice.get_unchecked(i + 1),
            *slice.get_unchecked(i + 2),
            *slice.get_unchecked(i + 3),
            *slice.get_unchecked(i + 4),
            *slice.get_unchecked(i + 5),
            *slice.get_unchecked(i + 6),
            *slice.get_unchecked(i + 8),
        ];
        let (s, carry) = sum.overflowing_add(u64::from_le_bytes(value));
        sum = s + (carry as u64);
    }
    sum
}

// Negative 2: duplicate shift amount (both byte 6 and byte 7 shifted by 48) -> MUST NOT veto!
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn neg_dup_shift(ptr: *const u8, len: usize) -> u64 {
    let slice = core::slice::from_raw_parts(ptr, len);
    let mut sum: u64 = 0;
    let end = slice.len() - (slice.len() % 8);
    for i in (0..end).step_by(8) {
        let w = (*slice.get_unchecked(i) as u64)
            | ((*slice.get_unchecked(i + 1) as u64) << 8)
            | ((*slice.get_unchecked(i + 2) as u64) << 16)
            | ((*slice.get_unchecked(i + 3) as u64) << 24)
            | ((*slice.get_unchecked(i + 4) as u64) << 32)
            | ((*slice.get_unchecked(i + 5) as u64) << 40)
            | ((*slice.get_unchecked(i + 6) as u64) << 48)
            | ((*slice.get_unchecked(i + 7) as u64) << 48);
        let (s, carry) = sum.overflowing_add(w);
        sum = s + (carry as u64);
    }
    sum
}

// Negative 3: intervening real memory store between byte loads -> MUST NOT veto!
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn neg_intervening_store(ptr: *const u8, out: *mut u8, len: usize) -> u64 {
    let mut sum: u64 = 0;
    let end = len - (len % 8);
    for i in (0..end).step_by(8) {
        let b0 = *ptr.add(i);
        let b1 = *ptr.add(i + 1);
        let b2 = *ptr.add(i + 2);
        let b3 = *ptr.add(i + 3);
        *out = b0;
        let b4 = *ptr.add(i + 4);
        let b5 = *ptr.add(i + 5);
        let b6 = *ptr.add(i + 6);
        let b7 = *ptr.add(i + 7);
        let (s, carry) = sum.overflowing_add(u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]));
        sum = s + (carry as u64);
    }
    sum
}

// Negative 4: plain floating-point 4-lane SLP -> MUST NOT veto!
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn neg_float_slp(ptr: *const f64, n: usize) -> u64 {
    let mut a = [1.0f64, 2.0, 3.0, 4.0];
    for i in 0..n / 4 {
        for j in 0..4 {
            a[j] = a[j] * 0.5 + *ptr.add(4 * i + j);
        }
    }
    a[0].to_bits() ^ a[1].to_bits() ^ a[2].to_bits() ^ a[3].to_bits()
}

// Negative 5: untouched scalar function
#[no_mangle]
#[inline(never)]
pub extern "C" fn neg_untouched_scalar(a: u64, b: u64) -> u64 {
    (a ^ b).wrapping_add(42)
}
"""


class PartBByteLoadAntiSlp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = WORK / "part_b"
        cls.dir.mkdir(parents=True, exist_ok=True)
        cls.src = cls.dir / "byteload_cases.rs"
        cls.src.write_text(PART_B_RUST_SOURCE, encoding="utf-8")
        cls.plug = str(evis_plugin())
        cls.plain_so = cls.dir / "plain.so"
        cls.evis_so = cls.dir / "evis.so"
        cls.log_file = cls.dir / "hints.jsonl"

        # Emit pre-O3 LLVM IR via rustc (never load ASan plugin into rustc, which has its own allocator),
        # then run opt + libevis.so -> llc -> clang -shared so both Release and SANITIZE=1 run cleanly!
        llvm_bin = clang_driver.llvm()
        sysroot = _run(["rustc", "--print", "sysroot"]).stdout.strip()
        lib_env = {"LD_LIBRARY_PATH": f"{sysroot}/lib"}
        raw_ll = cls.dir / "byteload_raw.ll"
        _run(["rustc", "--edition=2021", "--crate-type=lib", "-Copt-level=3", "-Cno-prepopulate-passes",
              "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", "--emit=llvm-ir", str(cls.src), "-o", str(raw_ll)])

        clang_bin = str(clang_driver.clang() / "bin/clang")
        for tag, use_plugin, so_out in (("plain", False, cls.plain_so), ("evis", True, cls.evis_so)):
            bc = cls.dir / f"{tag}.bc"
            obj = cls.dir / f"{tag}.o"
            cmd = [llvm_bin / "opt", "-mcpu=x86-64-v3", "-passes=default<O3>", str(raw_ll), "-o", str(bc)]
            env = dict(lib_env)
            if use_plugin:
                cmd = [llvm_bin / "opt", f"-load-pass-plugin={cls.plug}", "-mcpu=x86-64-v3", "-passes=default<O3>",
                       str(raw_ll), "-o", str(bc)]
                env.update({**watched(), "EVIS_ANTI_SLP": "auto", "EVIS_LOG": str(cls.log_file)})
            r = _run(cmd, env=env)
            if "runtime error:" in r.stderr or "AddressSanitizer" in r.stderr:
                raise AssertionError(f"sanitizer error in Part B opt:\n{r.stderr[-3000:]}")
            _run([llvm_bin / "llc", "-mcpu=x86-64-v3", "-O3", "-relocation-model=pic", "-filetype=obj", str(bc), "-o", str(obj)], env=lib_env)
            _run([clang_bin, "-O3", "-shared", str(obj), "-o", str(so_out)])

        cls.logs = []
        if cls.log_file.exists():
            for line in cls.log_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    cls.logs.append(json.loads(line))
        cls.plain_asm = _run(["objdump", "-d", str(cls.plain_so)]).stdout
        cls.evis_asm = _run(["objdump", "-d", str(cls.evis_so)]).stdout

    def _fn_asm(self, dump, name):
        m = re.search(rf"<{re.escape(name)}>:(.*?)(?:\n\n|\Z)", dump, re.S)
        return m.group(1) if m else ""

    def test_positive_byte_loads_vetoed_and_bit_exact(self):
        # Confirm LLVM 23 plain rustc really emits the 10-insn AVX2 SLP bloat on pos_le8_etherparse!
        plain_le8 = self._fn_asm(self.plain_asm, "pos_le8_etherparse")
        self.assertRegex(plain_le8, r"vpmovzxbq|vpsllvq",
                         f"expected plain rustc/LLVM 23 SLP to emit vpmovzxbq/vpsllvq on pos_le8_etherparse:\n{plain_le8}")

        by_fn = {r.get("function"): r for r in self.logs if r.get("engine") == "anti_slp"}
        for fn in ("pos_le8_etherparse", "pos_be8_checksum"):
            with self.subTest(fn=fn):
                evis_fn = self._fn_asm(self.evis_asm, fn)
                self.assertNotRegex(evis_fn, r"vpmovzxbq|vpsllvq|vpmovzxbd|vpsllvd",
                                    f"AVX2 byte-assembly SLP still present in {fn}:\n{evis_fn}")
                self.assertIn(fn, by_fn, f"expected anti_slp veto log for {fn}; logs={self.logs}")
                self.assertEqual(by_fn[fn].get("what"), "without SLP", f"unexpected log for {fn}: {by_fn[fn]}")
                self.assertEqual(by_fn[fn].get("veto_reason"), "byte-assembled integer load")
                self.assertTrue(by_fn[fn].get("byte_load"))
                self.assertGreaterEqual(by_fn[fn].get("packed_byte_load", 0), 1)

        # 4-byte LE/BE: detector must recognize byte_load=True; LLVM 23 may already keep them scalar (packed_byte_load=0) or veto if packed
        for fn in ("pos_le4_checksum", "pos_be4_checksum"):
            with self.subTest(fn=fn):
                evis_fn = self._fn_asm(self.evis_asm, fn)
                self.assertNotRegex(evis_fn, r"vpmovzxbq|vpsllvq|vpmovzxbd|vpsllvd",
                                    f"AVX2 byte-assembly SLP still present in {fn}:\n{evis_fn}")
                self.assertIn(fn, by_fn)
                self.assertTrue(by_fn[fn].get("byte_load"), f"4-byte load not recognized in {fn}: {by_fn[fn]}")
                self.assertIn(by_fn[fn].get("what"), ("without SLP", "SLP packs none of them"))

        # Bit-exact native execution check against plain rustc
        lp = ctypes.CDLL(str(self.plain_so))
        le = ctypes.CDLL(str(self.evis_so))
        buf = bytes((i * 73 + 19) & 0xFF for i in range(1024))
        for fn, restype in (("pos_le8_etherparse", ctypes.c_uint64), ("pos_be8_checksum", ctypes.c_uint64),
                            ("pos_le4_checksum", ctypes.c_uint32), ("pos_be4_checksum", ctypes.c_uint32)):
            fp, fe = getattr(lp, fn), getattr(le, fn)
            fp.argtypes = fe.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            fp.restype = fe.restype = restype
            for n in (0, 3, 4, 7, 8, 15, 64, 1024):
                self.assertEqual(fp(buf, n), fe(buf, n), f"{fn}(len={n}) mismatch")

    def test_negative_non_contiguous_store_float_not_vetoed(self):
        vetoed = {r["function"]: r for r in self.logs if r.get("engine") == "anti_slp" and r.get("what") == "without SLP"}
        for fn in ("neg_gap_offsets", "neg_dup_shift", "neg_intervening_store", "neg_float_slp", "neg_untouched_scalar"):
            with self.subTest(fn=fn):
                self.assertNotIn(fn, vetoed, f"negative case {fn} was falsely vetoed: {vetoed.get(fn)}")


# ===================================================================================================
# Part C: seq_bitbuf_refill Truthful Cost, One-Shot Gate, MIN_BYTES=3 & Refusal Telemetry
# ===================================================================================================

def _exec_bitbuf_kernel(code, a0, a1, a2, a3, a4, a5):
    """Map x86-64 machine code into an executable page and invoke it with System V AMD64 ABI."""
    page = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    try:
        page.write(code)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(page))
        fn = ctypes.CFUNCTYPE(ctypes.c_uint64,
                              ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                              ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64)(addr)
        return fn(a0, a1, a2, a3, a4, a5)
    finally:
        page.close()


class PartCBitbufOneShotAndMinBytes(unittest.TestCase):
    def test_min_bytes_proof_and_adversarial_mutant(self):
        self.assertEqual(bitbuf_proofs.MIN_BYTES, 3)
        self.assertEqual(bitbuf_proofs.MIN_BITS_NEED, 17)
        res = bitbuf_proofs.mutant("min_bytes off by one")
        self.assertEqual(res, ("sat", "sat"), f"min_bytes off-by-one mutant not refuted by BOTH solvers: {res}")

        tasks = [
            ("kernel", ("lsb", False, "raptorlake")),
            ("kernel", ("lsb", True, "raptorlake")),
            ("kernel", ("msb_skew", True, "raptorlake")),
        ]
        rows = bitbuf_proofs.prove(tasks, workers=2)
        self.assertEqual(len(rows), len(tasks))
        for row in rows:
            with self.subTest(task=row.get("name")):
                self.assertTrue(row.get("proved"), f"bitbuf proof failed: {row}")

    def test_direct_machine_code_min_bytes_and_alias_guard(self):
        # ABI from bitbuf_proofs.Kernel (reader / out layout is [u64 buf, u64 n, u64 ptr]):
        #   cell=False: i64 (in, left, buffer, n, target, out_ptr)  -> writes [buf, n, ptr] to out_ptr
        #   cell=True:  i64 (in, left, reader_ptr, n, target, skew) -> reads buf from reader_ptr[0], writes [buf, n, ptr]
        data = (ctypes.c_uint8 * 64)(*[(0xA0 + i) & 0xFF for i in range(64)])
        p_addr = ctypes.addressof(data)

        # 1) cell=False on lsb, msb, msb_top
        for form in ("lsb", "msb", "msb_top"):
            code = bitbuf_proofs.code_of(form, cell=False, cpu="raptorlake")
            out = (ctypes.c_uint64 * 3)(0x1111, 0x2222, 0x3333)
            out_addr = ctypes.addressof(out)
            for diff in (0, 1, 8, 9, 15, 16):
                with self.subTest(form=form, cell=False, below_min_diff=diff):
                    out[0], out[1], out[2] = 0x1111, 0x2222, 0x3333
                    k = _exec_bitbuf_kernel(code, p_addr, 32, 0xABCD, 8, 8 + diff, out_addr)
                    self.assertEqual(k, 0, f"{form}(cell=False) entered fast path on T-N={diff} (< 17)")
                    self.assertEqual(list(out), [0x1111, 0x2222, 0x3333])
            for want_k, diff in ((3, 17), (3, 24), (4, 25), (6, 48)):
                with self.subTest(form=form, cell=False, valid_k=want_k, diff=diff):
                    k = _exec_bitbuf_kernel(code, p_addr, 32, 0, 8, 8 + diff, out_addr)
                    self.assertEqual(k, want_k, f"{form} expected k={want_k} for diff={diff}, got {k}")
                    self.assertEqual(out[1], 8 + 8 * want_k)
                    self.assertEqual(out[2], p_addr + want_k)

        # 2) cell=True on all 4 forms (including msb_skew): verify MIN_BYTES AND alias-overlap check!
        for form in ("lsb", "msb", "msb_top", "msb_skew"):
            code = bitbuf_proofs.code_of(form, cell=True, cpu="raptorlake")
            skew = 3 if form == "msb_skew" else 0
            for diff in (0, 1, 8, 16):
                with self.subTest(form=form, cell=True, below_min_diff=diff):
                    rdr = (ctypes.c_uint64 * 3)(0x1122334455667788, 8, p_addr)
                    k = _exec_bitbuf_kernel(code, p_addr, 32, ctypes.addressof(rdr), 8, 8 + diff, skew)
                    self.assertEqual(k, 0, f"{form}(cell=True) entered fast path on T-N={diff} (< 17)")
                    self.assertEqual(list(rdr), [0x1122334455667788, 8, p_addr])

            for want_k, diff in ((3, 17), (3, 24), (4, 25), (6, 48)):
                with self.subTest(form=form, cell=True, valid_k=want_k, diff=diff):
                    rdr = (ctypes.c_uint64 * 3)(0, 8, p_addr)
                    k = _exec_bitbuf_kernel(code, p_addr, 32, ctypes.addressof(rdr), 8, 8 + diff, skew)
                    self.assertEqual(k, want_k, f"{form}(cell=True) expected k={want_k}, got {k}")
                    self.assertEqual(rdr[1], 8 + 8 * want_k)
                    self.assertEqual(rdr[2], p_addr + want_k)

            # Alias overlap: reader struct [r_addr, r_addr + 24) overlaps input window [p, p + 8) -> MUST return 0!
            with self.subTest(form=form, alias_overlap=True):
                rdr = (ctypes.c_uint64 * 3)(0xDEADBEEFCAFEBABE, 8, 0)
                r_addr = ctypes.addressof(rdr)
                rdr[2] = r_addr + 4
                k = _exec_bitbuf_kernel(code, r_addr + 4, 32, r_addr, 8, 48, skew)
                self.assertEqual(k, 0, f"{form}(cell=True) failed to reject overlapping reader/input window")
                self.assertEqual(rdr[0], 0xDEADBEEFCAFEBABE)

    def test_truthful_cost_model_no_round_artifact(self):
        self.assertFalse(hasattr(bitbuf_planner, "ROUND"), "fake ROUND = 0.25 cost artifact must be removed")
        for form, checks, stores, exp_be in (("lsb", 0, 0, 3), ("msb", 1, 3, 4), ("msb_top", 1, 3, 4), ("msb_skew", 0, 0, 4)):
            with self.subTest(form=form, checks=checks, stores=stores):
                c = bitbuf_planner.price({"form": form, "checks": checks, "stores": stores, "size": 16})
                self.assertGreaterEqual(c.steady, 2.0, f"steady too low: {c}")
                self.assertLessEqual(c.steady, 8.0, f"steady still inflated (ROUND artifact?): {c}")
                self.assertEqual(c.breakeven, exp_be, f"unexpected breakeven for truthful cost: {c}")

    def test_arbiter_oneshot_gate_and_refusal_telemetry(self):
        def mk_cand(fn, form="msb", checks=1, stores=3, depth=1, max_turns=None, entry=None, short_exit=None):
            cost = bitbuf_planner.price({"form": form, "checks": checks, "stores": stores, "size": 16})
            if entry is not None or short_exit is not None:
                cost = CostVector(
                    scalar_uops_per_turn=cost.scalar_uops_per_turn,
                    kernel_uops_per_turn=cost.kernel_uops_per_turn,
                    entry_overhead_uops=cost.entry_overhead_uops if entry is None else entry,
                    peel_turns=cost.peel_turns,
                    min_turns=cost.min_turns,
                    code_size_bytes=cost.code_size_bytes,
                    outlined=cost.outlined,
                    short_exit_uops=cost.short_exit_uops if short_exit is None else short_exit,
                    inline_bytes=cost.inline_bytes,
                    helper_bytes=cost.helper_bytes,
                )
            loop = LoopFacts(data_dependent_exit=False, depth=depth, function_loops=1, llvm_vectorized=False, max_turns=max_turns)
            return OptCandidate(
                engine="evis_seq", kind="bitbuf_refill", module="test_mod", function=fn,
                hook="OptimizerEarly", ir_fingerprint=f"fp_{fn}", header_block=0,
                region_id=f"r_{fn}", contract_digest=f"d_{fn}",
                params={"loads": 1, "form": form, "goal": "count", "offset": 0, "kernel": f"k_{form}", "min": cost.min_turns},
                cost=cost, proof_id=f"proof_{fn}", evidence={"function": fn, "source": "test.rs:10"}, loop=loop,
            )

        ok_alias = mk_cand("alias_refill", form="msb", checks=1, stores=3, depth=1)
        ok_nested = mk_cand("nested_skew", form="msb_skew", checks=0, stores=0, depth=2)
        res_ok = arbiter.arbitrate([ok_alias, ok_nested])
        for d in res_ok.decisions:
            self.assertEqual(d.verdict, arbiter.ACCEPTED, f"expected ACCEPTED for {d.candidate.function}: {d.gates}")
            self.assertEqual(arbiter._params(d)["min"], 8, f"bitbuf min should stay 8: {arbiter._params(d)}")
        self.assertEqual(res_ok.planner_refusals, ())

        bad_entry = mk_cand("too_heavy_entry", form="msb", entry=37.0)
        bad_turns = mk_cand("too_few_turns", form="lsb", checks=0, stores=0, max_turns=2)
        bad_nested = mk_cand("heavy_nested_guard", form="msb", depth=2, short_exit=12.0)
        res_bad = arbiter.arbitrate([bad_entry, bad_turns, bad_nested])
        for d in res_bad.decisions:
            self.assertEqual(d.verdict, arbiter.REJECTED, f"expected REJECTED for {d.candidate.function}")
        by_fn = {r["function"]: r for r in res_bad.planner_refusals}
        self.assertEqual(set(by_fn), {"too_heavy_entry", "too_few_turns", "heavy_nested_guard"})
        for fn, rec in by_fn.items():
            self.assertEqual(rec["family"], "bitbuf")
            self.assertEqual(rec["origin"], "arbiter")
            self.assertEqual(rec["stage"], "price_rejected")

    def test_bitbuf_planner_refusal_telemetry(self):
        sdir = WORK / "part_c_refusal"
        (sdir / "seq").mkdir(parents=True, exist_ok=True)
        cdir = sdir / "contracts"
        cdir.mkdir(exist_ok=True)
        (sdir / "seq" / "m.json").write_text(json.dumps({
            "kernels": kernels.digest(),
            "module": "mod_ref",
            "hook": "OptimizerEarly",
            "functions": {"fn_survey_refused": "fp_ref_1234"},
        }), encoding="utf-8")
        (sdir / "bitbuf.jsonl").write_text(json.dumps({
            "module": "mod_ref",
            "function": "fn_survey_refused",
            "ir": "fp_ref_1234",
            "header": 0,
            "why": "not a byte-at-a-time bit buffer",
            "form": "lsb",
        }) + "\n", encoding="utf-8")

        arbiter.pending_log.set(None)
        cands, evid, rows = bitbuf_planner.make(cdir, sdir)
        self.assertEqual(cands, [])
        self.assertEqual(len(rows), 1)
        log = arbiter.pending_log.get()
        arbiter.pending_log.set(None)
        self.assertIsNotNone(log, "expected bitbuf_planner.make() to populate arbiter.pending_log with survey refusal")
        self.assertEqual(len(log.refusals), 1)
        rec = log.refusals[0]
        self.assertEqual(rec["family"], "bitbuf")
        self.assertEqual(rec["origin"], "survey")
        self.assertEqual(rec["stage"], "survey_rejected")
        self.assertEqual(rec["function"], "fn_survey_refused")
        self.assertEqual(bitbuf_planner._refusal_stage(f"there are never at least {bitbuf_proofs.MIN_BYTES} turns", "planner"),
                         "trip_rejected")


if __name__ == "__main__":
    unittest.main()
