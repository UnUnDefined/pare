#!/usr/bin/env python3
"""Comprehensive Unit, Formal, Guard-Page, Adversarial-Trap, and E2E Rust-to-ELF Test Suite
for `pare_x86_bitpack` (Iter 15 Track 2).

Covers:
  * Family A (`BitPackSpec`): k in {1, 2, 4}, LSB/MSB, raw & validating, BMI2 PEXT /
    GFNI / nibble-add / nibble-xor / row-blend / arbitrary 256B LUT.
  * Family B (`BitUnpackSpec`): k in {1, 2, 4}, LSB/MSB, arbitrary 2^k alphabets,
    BMI2 PDEP + AVX2 VPSHUFB and pure-AVX2 fallback.
  * Family C (`BitPermSpec`): arbitrary 8x8 GF(2) affine maps (bit-reverse, 2-bit revcomp,
    nibble-swap, Gray code, bit-rotate, random invertible GF(2) matrices), forward &
    reversed, in-place `dst == src`, GFNI and pure-AVX2 nibble-split fallback.
  * Strict `PROT_NONE` guard-page native verification on unaligned buffers.
  * Hardened dual-solver Bitwuzla + Z3 `QF_BV` verification + Anthropic `x86-model/x86/antt`
    (`axioms: none`, `antt` + `antt-core --allow-native-ext nat --hashes`).
  * 20+ adversarial negative-control traps (closing EVERY Fable Iter 14 audit defect!).
  * End-to-End Rust -> LLVM-23 IR -> `ir_rewrite.rewrite` -> `pare-llvm compile-ll --verify`
    -> `proof.embed` -> linked ELF -> native differential + overlap-guard + `proof.linked`.
"""

from __future__ import annotations

import ctypes
from dataclasses import replace
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from pare_x86_bitpack.antt_cert import DEFAULT_CERT_DIR, certify_kernel_antt
from pare_x86_bitpack.ir_rewrite import (
    _parse_llvm_cstr,
    compute_effective_features,
    parse_immutable_byte_globals,
    rewrite,
)
from pare_x86_bitpack.proof import certify, digest, embed, linked, synth
from pare_x86_bitpack.smt_verify import VerificationError, verify_kernel
from pare_x86_bitpack.synth import (
    INVALID_CODE,
    BitKernel,
    BitPackSpec,
    BitPermSpec,
    BitUnpackSpec,
    _assemble_self_contained,
    bitpack_reference,
    bitperm_reference,
    bitunpack_reference,
    gf2_matrix_bit_reverse,
    gf2_matrix_chunk_reverse,
    gf2_matrix_from_rows,
    gf2_matrix_gray,
    gf2_matrix_rotate_left,
    synth_kernel,
)

PARE_LLVM = REPO_ROOT / "target" / "release" / "pare-llvm"
PAGE_SIZE = mmap.PAGESIZE


# ===========================================================================
# Helpers: Native Execution & PROT_NONE Guard-Page Harness
# ===========================================================================

_libc = ctypes.CDLL("libc.so.6")
_libc.mmap.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long
]
_libc.mmap.restype = ctypes.c_void_p
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.munmap.restype = ctypes.c_int
_libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_libc.mprotect.restype = ctypes.c_int

MAP_PRIVATE = 0x02
MAP_ANONYMOUS = 0x20
PROT_NONE = 0x0
PROT_READ = 0x1
PROT_WRITE = 0x2
PROT_EXEC = 0x4


def _exec_kernel_raw(kernel: BitKernel, dst_addr: int, src_addr: int, n_arg: int) -> int:
    sz = max(PAGE_SIZE, ((len(kernel.code_bytes) + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE)
    mem = mmap.mmap(-1, sz, prot=PROT_READ | PROT_WRITE | PROT_EXEC)
    try:
        mem.write(kernel.code_bytes)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mem))
        if kernel.family == "bitpack":
            fn = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)(addr)
            return int(fn(dst_addr, src_addr, n_arg))
        fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)(addr)
        fn(dst_addr, src_addr, n_arg)
        return 0
    finally:
        mem.close()


class _GuardedBuf:
    """Allocates `[RW data page(s) | PROT_NONE guard page]` so buffer ends at exact page boundary."""

    def __init__(self, n_bytes: int) -> None:
        self.n_bytes = n_bytes
        self.data_pages = max(1, (n_bytes + PAGE_SIZE - 1) // PAGE_SIZE)
        self.total_len = (self.data_pages + 1) * PAGE_SIZE
        ptr = _libc.mmap(None, self.total_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
        if ptr == ctypes.c_void_p(-1).value or ptr is None:
            raise OSError("mmap failed")
        self.base = ptr
        guard_addr = self.base + self.data_pages * PAGE_SIZE
        if _libc.mprotect(guard_addr, PAGE_SIZE, PROT_NONE) != 0:
            _libc.munmap(self.base, self.total_len)
            raise OSError("mprotect(PROT_NONE) failed")
        # Buffer ends at the EXACT last valid byte before PROT_NONE!
        self.ptr = guard_addr - n_bytes

    def write(self, data: bytes) -> None:
        assert len(data) == self.n_bytes
        if self.n_bytes > 0:
            ctypes.memmove(self.ptr, data, self.n_bytes)

    def read(self) -> bytes:
        if self.n_bytes == 0:
            return b""
        return ctypes.string_at(self.ptr, self.n_bytes)

    def close(self) -> None:
        if self.base:
            _libc.munmap(self.base, self.total_len)
            self.base = 0

    def __enter__(self) -> "_GuardedBuf":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


# Shared sample LUTs (constructed dynamically for testing — zero hardcoding in library!)
def _make_hex_lut() -> tuple[int, ...]:
    t = [INVALID_CODE] * 256
    for i in range(10):
        t[ord("0") + i] = i
    for i in range(6):
        t[ord("a") + i] = 10 + i
        t[ord("A") + i] = 10 + i
    return tuple(t)


def _make_2bit_alpha_lut() -> tuple[int, ...]:
    t = [INVALID_CODE] * 256
    for ch, c in [
        (ord("A"), 0), (ord("C"), 1), (ord("G"), 2), (ord("T"), 3),
        (ord("a"), 0), (ord("c"), 1), (ord("g"), 2), (ord("t"), 3),
    ]:
        t[ch] = c
    return tuple(t)


def _make_rowblend_lut() -> tuple[int, ...]:
    # Non-affine, non-nibble-separable 4-bit LUT over 3 active rows (hi in {2, 5, 9})
    t = [0] * 256
    for lo in range(16):
        t[(2 << 4) | lo] = (lo * 3 + 1) & 0xF
        t[(5 << 4) | lo] = ((lo * lo) ^ 7) & 0xF
        t[(9 << 4) | lo] = (15 - lo) & 0xF
    return tuple(t)


# ===========================================================================
# 1. Synthesis & Native Differential Oracle Tests (All 3 Families & Strategies)
# ===========================================================================


class TestSynthesisAndOracle(unittest.TestCase):
    def test_family_a_all_strategies(self) -> None:
        rng = random.Random(2026)
        rand_lut_2 = tuple(rng.randrange(4) for _ in range(256))
        lut_1bit = tuple((b >> 3) & 1 for b in range(256))
        lut_bin_val = tuple(0 if b == ord("0") else (1 if b == ord("1") else INVALID_CODE) for b in range(256))
        lut_2bit_raw = tuple((b >> 1) & 3 for b in range(256))
        lut_4bit_raw = tuple(b & 0xF for b in range(256))

        specs = [
            BitPackSpec(1, "lsb", lut_1bit, False),
            BitPackSpec(1, "msb", lut_1bit, False),
            BitPackSpec(1, "msb", lut_bin_val, True),
            BitPackSpec(2, "lsb", lut_2bit_raw, False, use_bmi2=True),
            BitPackSpec(2, "lsb", lut_2bit_raw, False, use_bmi2=False),
            BitPackSpec(2, "msb", lut_2bit_raw, False),
            BitPackSpec(2, "lsb", _make_2bit_alpha_lut(), True, use_gfni=True),
            BitPackSpec(2, "msb", _make_2bit_alpha_lut(), True, use_gfni=False),
            BitPackSpec(2, "lsb", rand_lut_2, False, use_bmi2=True, use_gfni=False),
            BitPackSpec(4, "lsb", lut_4bit_raw, False, use_bmi2=True),
            BitPackSpec(4, "msb", _make_hex_lut(), True),
            BitPackSpec(4, "lsb", _make_hex_lut(), True),
            BitPackSpec(4, "msb", _make_rowblend_lut(), False, use_bmi2=False, use_gfni=False),
        ]

        for sp in specs:
            k = synth_kernel(sp)
            g = sp.group_size
            valid_pool = [b for b in range(256) if (not sp.has_validation or sp.lut[b] != INVALID_CODE)]
            for ng in (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 32, 33, 65):
                src_data = bytes(valid_pool[(i * 11 + 5) % len(valid_pool)] for i in range(ng * g))
                s_buf = (ctypes.c_ubyte * max(1, len(src_data)))(*src_data)
                d_buf = (ctypes.c_ubyte * max(1, ng))(*([0xCC] * max(1, ng)))
                got_ret = _exec_kernel_raw(k, ctypes.addressof(d_buf), ctypes.addressof(s_buf), ng)
                exp_out, exp_ret = bitpack_reference(src_data, sp)
                self.assertEqual(got_ret, exp_ret, f"{sp.symbol} ng={ng}")
                self.assertEqual(bytes(d_buf[:ng]), exp_out, f"{sp.symbol} ng={ng}")
                if sp.has_validation and ng > 0:
                    bad_b = next(b for b in range(256) if sp.lut[b] == INVALID_CODE)
                    for bad_pos in sorted({0, ng * g // 2, ng * g - 1}):
                        mut = bytearray(src_data)
                        mut[bad_pos] = bad_b
                        s_buf = (ctypes.c_ubyte * len(mut))(*mut)
                        d_buf = (ctypes.c_ubyte * ng)(*([0xAA] * ng))
                        got_ret = _exec_kernel_raw(k, ctypes.addressof(d_buf), ctypes.addressof(s_buf), ng)
                        exp_out, exp_ret = bitpack_reference(bytes(mut), sp)
                        self.assertEqual(got_ret, exp_ret)
                        self.assertEqual(bytes(d_buf[:exp_ret]), exp_out)
                        self.assertEqual(bytes(d_buf[exp_ret:ng]), bytes([0xAA] * (ng - exp_ret)))

    def test_family_b_all_strategies(self) -> None:
        specs = [
            BitUnpackSpec(1, "lsb", (0, 1), use_bmi2=True),
            BitUnpackSpec(1, "msb", (0, 255), use_bmi2=True),
            BitUnpackSpec(1, "lsb", (ord("0"), ord("1")), use_bmi2=False),
            BitUnpackSpec(1, "msb", (0, 255), use_bmi2=False),
            BitUnpackSpec(2, "lsb", tuple(b"ACGT"), use_bmi2=True),
            BitUnpackSpec(2, "msb", (0, 85, 170, 255), use_bmi2=True),
            BitUnpackSpec(2, "lsb", tuple(b"ACGT"), use_bmi2=False),
            BitUnpackSpec(2, "msb", (0, 85, 170, 255), use_bmi2=False),
            BitUnpackSpec(4, "msb", tuple(b"0123456789abcdef"), use_bmi2=True),
            BitUnpackSpec(4, "lsb", tuple(b"0123456789ABCDEF"), use_bmi2=True),
            BitUnpackSpec(4, "msb", tuple(b"0123456789abcdef"), use_bmi2=False),
            BitUnpackSpec(4, "lsb", tuple(range(16)), use_bmi2=False),
        ]
        for sp in specs:
            k = synth_kernel(sp)
            g = sp.group_size
            for np in (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 32, 33, 65):
                src_data = bytes((i * 41 + 9) & 0xFF for i in range(np))
                s_buf = (ctypes.c_ubyte * max(1, np))(*src_data)
                d_buf = (ctypes.c_ubyte * max(1, np * g))(*([0xCC] * max(1, np * g)))
                _exec_kernel_raw(k, ctypes.addressof(d_buf), ctypes.addressof(s_buf), np)
                self.assertEqual(bytes(d_buf[: np * g]), bitunpack_reference(src_data, sp))

    def test_family_c_all_strategies_and_inplace(self) -> None:
        # Arbitrary non-trivial GF(2) matrix
        custom_mat = gf2_matrix_from_rows([0x85, 0x42, 0x21, 0x18, 0x0C, 0x06, 0x03, 0x91])
        specs = [
            BitPermSpec(gf2_matrix_bit_reverse(), 0x00, False, True),
            BitPermSpec(gf2_matrix_bit_reverse(), 0x00, True, True),
            BitPermSpec(gf2_matrix_chunk_reverse(2), 0xFF, True, True),
            BitPermSpec(gf2_matrix_chunk_reverse(4), 0x00, False, True),
            BitPermSpec(gf2_matrix_gray(), 0x00, False, True),
            BitPermSpec(gf2_matrix_rotate_left(3), 0x5A, False, True),
            BitPermSpec(custom_mat, 0x3C, False, True),
            BitPermSpec(custom_mat, 0x3C, True, False),
            BitPermSpec(gf2_matrix_bit_reverse(), 0x00, False, False),
            BitPermSpec(gf2_matrix_chunk_reverse(2), 0xFF, True, False),
        ]
        for sp in specs:
            k = synth_kernel(sp)
            for n in (0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 65, 131):
                src_data = bytes((i * 59 + 13) & 0xFF for i in range(n))
                s_buf = (ctypes.c_ubyte * max(1, n))(*src_data)
                d_buf = (ctypes.c_ubyte * max(1, n))(*([0xCC] * max(1, n)))
                _exec_kernel_raw(k, ctypes.addressof(d_buf), ctypes.addressof(s_buf), n)
                exp = bitperm_reference(src_data, sp)
                self.assertEqual(bytes(d_buf[:n]), exp)
                if not sp.reverse_bytes:
                    io_buf = (ctypes.c_ubyte * max(1, n))(*src_data)
                    _exec_kernel_raw(k, ctypes.addressof(io_buf), ctypes.addressof(io_buf), n)
                    self.assertEqual(bytes(io_buf[:n]), exp)


# ===========================================================================
# 2. Strict PROT_NONE Guard-Page Native Tests (Zero Over-Read / Over-Write!)
# ===========================================================================


class TestProtNoneGuardPages(unittest.TestCase):
    def test_guard_pages_all_three_families(self) -> None:
        # Family A (raw PEXT + validating hex)
        pack_specs = [
            BitPackSpec(2, "lsb", tuple((b >> 1) & 3 for b in range(256)), False, use_bmi2=True),
            BitPackSpec(4, "msb", _make_hex_lut(), True),
        ]
        for sp in pack_specs:
            k = synth_kernel(sp)
            g = sp.group_size
            pool = [b for b in range(256) if (not sp.has_validation or sp.lut[b] != INVALID_CODE)]
            for ng in (0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 65):
                src_bytes = bytes(pool[(i * 7 + 1) % len(pool)] for i in range(ng * g))
                with _GuardedBuf(len(src_bytes)) as sb, _GuardedBuf(ng) as db:
                    sb.write(src_bytes)
                    ret = _exec_kernel_raw(k, db.ptr, sb.ptr, ng)
                    exp_out, exp_ret = bitpack_reference(src_bytes, sp)
                    self.assertEqual(ret, exp_ret)
                    self.assertEqual(db.read(), exp_out)

        # Family B (BMI2 PDEP k=1,2,4)
        for sp in (
            BitUnpackSpec(1, "msb", (0, 255), use_bmi2=True),
            BitUnpackSpec(2, "lsb", tuple(b"ACGT"), use_bmi2=True),
            BitUnpackSpec(4, "msb", tuple(b"0123456789abcdef"), use_bmi2=True),
        ):
            k = synth_kernel(sp)
            g = sp.group_size
            for np in (0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 32, 33, 65):
                src_bytes = bytes((i * 29 + 3) & 0xFF for i in range(np))
                with _GuardedBuf(np) as sb, _GuardedBuf(np * g) as db:
                    sb.write(src_bytes)
                    _exec_kernel_raw(k, db.ptr, sb.ptr, np)
                    self.assertEqual(db.read(), bitunpack_reference(src_bytes, sp))

        # Family C (GFNI forward & reversed, plus pure AVX2)
        for sp in (
            BitPermSpec(gf2_matrix_bit_reverse(), 0x00, False, True),
            BitPermSpec(gf2_matrix_chunk_reverse(2), 0xFF, True, True),
            BitPermSpec(gf2_matrix_gray(), 0x00, False, False),
        ):
            k = synth_kernel(sp)
            for n in (0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 65, 129):
                src_bytes = bytes((i * 47 + 5) & 0xFF for i in range(n))
                with _GuardedBuf(n) as sb, _GuardedBuf(n) as db:
                    sb.write(src_bytes)
                    _exec_kernel_raw(k, db.ptr, sb.ptr, n)
                    self.assertEqual(db.read(), bitperm_reference(src_bytes, sp))


# ===========================================================================
# 3. Formal Verification (AnTT `axioms: none` + Dual-SMT Bitwuzla/Z3 + proof.py)
# ===========================================================================


class TestFormalVerificationAndCerts(unittest.TestCase):
    def test_committed_antt_seals_integrity(self) -> None:
        certs = sorted(DEFAULT_CERT_DIR.glob("*.antt_cert.json"))
        self.assertGreaterEqual(len(certs), 10, "expected >= 10 committed AnTT seals")
        for cpath in certs:
            cert = json.loads(cpath.read_text())
            self.assertTrue(cert["passed"], cpath.name)
            self.assertEqual(cert["axioms"], "none", cpath.name)
            self.assertGreater(cert["declarations_admitted"], 0, cpath.name)
            self.assertTrue(cert["statement_hashes"], cpath.name)
            self.assertTrue(cert["certified_instructions"], cpath.name)

    def test_certify_cold_warm_and_embed(self) -> None:
        specs = [
            BitPackSpec(2, "lsb", tuple((b >> 1) & 3 for b in range(256)), False, use_bmi2=True),
            BitUnpackSpec(2, "lsb", tuple(b"ACGT"), use_bmi2=True),
            BitPermSpec(gf2_matrix_bit_reverse(), 0x00, False, True),
            BitPermSpec(gf2_matrix_chunk_reverse(2), 0xFF, True, True),
        ]
        with tempfile.TemporaryDirectory(prefix="pare_bp_cache_") as td:
            old_cache = os.environ.get("PARE_CACHE")
            os.environ["PARE_CACHE"] = td
            try:
                kernels = {}
                for sp in specs:
                    info_cold = certify(sp, cert_dir=None)
                    self.assertFalse(info_cold["cache_hit"])
                    self.assertEqual(info_cold["machine"], {"bitwuzla": "unsat", "z3": "unsat"})
                    self.assertEqual(info_cold["antt"]["axioms"], "none")
                    info_warm = certify(sp, cert_dir=None)
                    self.assertTrue(info_warm["cache_hit"])
                    self.assertEqual(info_warm["sha256"], info_cold["sha256"])
                    kernels[sp.symbol] = synth(sp)
                obj_path = Path(td) / "embedded.o"
                embed(kernels, obj_path)
                self.assertTrue(obj_path.is_file())
            finally:
                if old_cache is None:
                    os.environ.pop("PARE_CACHE", None)
                else:
                    os.environ["PARE_CACHE"] = old_cache

    def test_antt_replay_live_without_dirtying_certs(self) -> None:
        # Test live AnTT replay with cert_dir=None on PEXT, PDEP, GFNI, and VPMADDUBSW
        for sp in (
            BitPackSpec(2, "lsb", tuple((b >> 1) & 3 for b in range(256)), False, use_bmi2=True),
            BitUnpackSpec(4, "msb", tuple(b"0123456789abcdef"), use_bmi2=True),
            BitPermSpec(gf2_matrix_chunk_reverse(2), 0xFF, True, True),
        ):
            k = synth_kernel(sp)
            res = certify_kernel_antt(k, cert_dir=None)
            self.assertTrue(res.passed)
            self.assertEqual(res.axioms, "none")
            self.assertIsNone(res.cert_json_path)
            self.assertGreaterEqual(len(res.semantic_proofs), 1)
            self.assertGreaterEqual(len(res.negative_feature_proofs), 1)


# ===========================================================================
# 4. 20 Adversarial Traps (Negative Controls — EVERY ONE MUST BE REJECTED!)
# ===========================================================================


def _make_trap_kernel(spec: BitPermSpec | BitPackSpec | BitUnpackSpec, asm_lines: list[str], feats: tuple[str, ...]) -> BitKernel:
    code, exec_end = _assemble_self_contained(spec.symbol, asm_lines)
    fam = "bitpack" if isinstance(spec, BitPackSpec) else ("bitunpack" if isinstance(spec, BitUnpackSpec) else "bitperm")
    return BitKernel(
        symbol=spec.symbol,
        family=fam,
        strategy="trap_mutant",
        spec=spec,
        code_bytes=code,
        code_sha256=digest(code),
        required_features=feats,
        asm_text="\n".join(asm_lines),
        metadata={"code_exec_end": exec_end},
    )


def _assert_smt_rejects(tc: unittest.TestCase, kernel: BitKernel, lengths: tuple[int, ...], label: str) -> None:
    try:
        res = verify_kernel(kernel, lengths=lengths, check_inplace=False)
    except VerificationError:
        return  # Hard rejection (bounds / alignment / feature / vzeroupper) — PASS!
    tc.assertFalse(res.verified, f"TRAP {label} WAS FALSELY ACCEPTED BY SMT VERIFIER!")


class TestAdversarialTraps(unittest.TestCase):
    def test_trap_01_corrupted_lut_bit(self) -> None:
        sp = BitPackSpec(2, "lsb", _make_2bit_alpha_lut(), True, use_gfni=True)
        k = synth_kernel(sp)
        mut = bytearray(k.code_bytes)
        # Flip 1 bit in the embedded `.Llut256` at 'A' (index 65)
        mut[len(mut) - 256 + ord("A")] ^= 1
        bad_k = replace(k, code_bytes=bytes(mut), code_sha256=digest(bytes(mut)))
        _assert_smt_rejects(self, bad_k, (1,), "01_corrupted_lut_bit")

    def test_trap_02_mutable_lut_global_m3(self) -> None:
        ir = '''
target triple = "x86_64-unknown-linux-gnu"
@T = internal global [4 x i8] c"ACGT", align 1
define void @f(ptr %dst, ptr %src, i64 %n) #0 {
start:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %in, %loop ]
  %p = getelementptr inbounds i8, ptr %src, i64 %i
  %b = load i8, ptr %p, align 1
  %b0 = and i8 %b, 3
  %z0 = zext i8 %b0 to i64
  %tp0 = getelementptr inbounds i8, ptr @T, i64 %z0
  %v0 = load i8, ptr %tp0, align 1
  %o0 = shl i64 %i, 2
  %dp0 = getelementptr inbounds i8, ptr %dst, i64 %o0
  store i8 %v0, ptr %dp0, align 1
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
attributes #0 = { "target-features"="+avx2,+bmi2,+gfni" }
'''
        _, sites, _, _ = rewrite(ir)
        self.assertEqual(sites, [], "Trap 02: mutable global LUT must be rejected!")

    def test_trap_03_weak_interposable_lut_global_m3(self) -> None:
        ir = '''
target triple = "x86_64-unknown-linux-gnu"
@T = weak constant [16 x i8] c"0123456789abcdef", align 1
define void @f(ptr %dst, ptr %src, i64 %n) #0 {
start:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %in, %loop ]
  %sp = getelementptr inbounds i8, ptr %src, i64 %i
  %b = load i8, ptr %sp, align 1
  %hi = lshr i8 %b, 4
  %lo = and i8 %b, 15
  %hz = zext i8 %hi to i64
  %lz = zext i8 %lo to i64
  %hp = getelementptr inbounds i8, ptr @T, i64 %hz
  %lp = getelementptr inbounds i8, ptr @T, i64 %lz
  %hv = load i8, ptr %hp, align 1
  %lv = load i8, ptr %lp, align 1
  %didx = shl i64 %i, 1
  %dp0 = getelementptr inbounds i8, ptr %dst, i64 %didx
  store i8 %hv, ptr %dp0, align 1
  %dp1 = getelementptr inbounds i8, ptr %dp0, i64 1
  store i8 %lv, ptr %dp1, align 1
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
attributes #0 = { "target-features"="+avx2,+bmi2,+gfni" }
'''
        _, sites, _, _ = rewrite(ir)
        self.assertEqual(sites, [], "Trap 03: weak interposable LUT must be rejected!")

    def test_trap_04_nonzero_offset_lut_global_m3(self) -> None:
        ir = '''
target triple = "x86_64-unknown-linux-gnu"
@T = internal constant [20 x i8] c"XXXX0123456789abcdef", align 1
define void @f(ptr %dst, ptr %src, i64 %n) #0 {
start:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %in, %loop ]
  %sp = getelementptr inbounds i8, ptr %src, i64 %i
  %b = load i8, ptr %sp, align 1
  %hi = lshr i8 %b, 4
  %lo = and i8 %b, 15
  %hz = zext i8 %hi to i64
  %lz = zext i8 %lo to i64
  %hp = getelementptr inbounds i8, ptr getelementptr inbounds (i8, ptr @T, i64 4), i64 %hz
  %lp = getelementptr inbounds i8, ptr getelementptr inbounds (i8, ptr @T, i64 4), i64 %lz
  %hv = load i8, ptr %hp, align 1
  %lv = load i8, ptr %lp, align 1
  %didx = shl i64 %i, 1
  %dp0 = getelementptr inbounds i8, ptr %dst, i64 %didx
  store i8 %hv, ptr %dp0, align 1
  %dp1 = getelementptr inbounds i8, ptr %dp0, i64 1
  store i8 %lv, ptr %dp1, align 1
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
attributes #0 = { "target-features"="+avx2,+bmi2,+gfni" }
'''
        _, sites, _, _ = rewrite(ir)
        self.assertEqual(sites, [], "Trap 04: nonzero offset LUT must be rejected!")

    def test_trap_05_wrong_gep_stride_m1(self) -> None:
        ir = '''
target triple = "x86_64-unknown-linux-gnu"
declare i8 @llvm.bitreverse.i8(i8)
define void @f(ptr %dst, ptr %src, i64 %n) #0 {
start:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %in, %loop ]
  %sp = getelementptr inbounds [2 x i8], ptr %src, i64 %i
  %b = load i8, ptr %sp, align 1
  %r = call i8 @llvm.bitreverse.i8(i8 %b)
  %dp = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %r, ptr %dp, align 1
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
attributes #0 = { "target-features"="+avx2,+bmi2,+gfni" }
'''
        _, sites, _, _ = rewrite(ir)
        self.assertEqual(sites, [], "Trap 05: [2 x i8] GEP with 1-byte load must be rejected!")

    def test_trap_06_sliding_i16_load_m1(self) -> None:
        ir = '''
target triple = "x86_64-unknown-linux-gnu"
define void @f(ptr %dst, ptr %src, i64 %n) #0 {
start:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %in, %loop ]
  %sp = getelementptr inbounds i8, ptr %src, i64 %i
  %w = load i16, ptr %sp, align 1
  %b = trunc i16 %w to i8
  %dp = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %b, ptr %dp, align 1
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
attributes #0 = { "target-features"="+avx2,+bmi2,+gfni" }
'''
        _, sites, _, _ = rewrite(ir)
        self.assertEqual(sites, [], "Trap 06: sliding i16 load must be rejected!")

    def test_trap_07_mismatched_iv_step_m2(self) -> None:
        ir = '''
target triple = "x86_64-unknown-linux-gnu"
declare i8 @llvm.bitreverse.i8(i8)
define void @f(ptr %dst, ptr %src, i64 %n) #0 {
start:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %in, %loop ]
  %j = phi i64 [ 0, %start ], [ %jn, %loop ]
  %sp = getelementptr inbounds i8, ptr %src, i64 %j
  %b = load i8, ptr %sp, align 1
  %r = call i8 @llvm.bitreverse.i8(i8 %b)
  %dp = getelementptr inbounds i8, ptr %dst, i64 %j
  store i8 %r, ptr %dp, align 1
  %in = add nuw nsw i64 %i, 1
  %jn = add nuw nsw i64 %j, 2
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
attributes #0 = { "target-features"="+avx2,+bmi2,+gfni" }
'''
        _, sites, _, _ = rewrite(ir)
        self.assertEqual(sites, [], "Trap 07: j+=2 vs i+=1 mismatched IV must be rejected!")

    def test_trap_08_missing_xor_uninit_gpr_c1(self) -> None:
        sp = BitPermSpec(gf2_matrix_bit_reverse(), 0x00, False, True)
        k = synth_kernel(sp)
        # Drop `xor ecx, ecx` so `rcx` starts at symbolic garbage!
        bad_asm = [ln for ln in k.asm_text.splitlines() if "xor ecx, ecx" not in ln]
        bad_k = _make_trap_kernel(sp, bad_asm, k.required_features)
        _assert_smt_rejects(self, bad_k, (1,), "08_uninit_gpr_c1")

    def test_trap_09_uninit_ymm_register_c1(self) -> None:
        sp = BitPermSpec(gf2_matrix_bit_reverse(), 0x00, False, True)
        # Drop `vpbroadcastq ymm8, xmm8` AND `vmovq xmm8, rax` -> reads uninitialized symbolic ymm8!
        bad_asm = [
            "    xor ecx, ecx",
            "    cmp rdx, 32",
            "    jb .Ldone",
            "    vmovdqu ymm0, ymmword ptr [rsi]",
            "    vgf2p8affineqb ymm0, ymm0, ymm8, 0x00",
            "    vmovdqu ymmword ptr [rdi], ymm0",
            ".Ldone:",
            "    vzeroupper",
            "    ret",
            "__pare_exec_end:",
        ]
        bad_k = _make_trap_kernel(sp, bad_asm, ("avx2", "gfni"))
        _assert_smt_rejects(self, bad_k, (32,), "09_uninit_ymm_c1")

    def test_trap_10_vmovdqa_unaligned_c4(self) -> None:
        sp = BitPermSpec(gf2_matrix_bit_reverse(), 0x00, False, True)
        k = synth_kernel(sp)
        bad_asm = [ln.replace("vmovdqu ymm0, ymmword ptr [rsi + rcx]", "vmovdqa ymm0, ymmword ptr [rsi + rcx]") for ln in k.asm_text.splitlines()]
        bad_k = _make_trap_kernel(sp, bad_asm, k.required_features)
        _assert_smt_rejects(self, bad_k, (32,), "10_vmovdqa_unaligned_c4")

    def test_trap_11_1byte_oob_read_c3(self) -> None:
        sp = BitPermSpec(gf2_matrix_bit_reverse(), 0x00, False, True)
        k = synth_kernel(sp)
        bad_asm = [ln.replace("byte ptr [rsi + rcx]", "byte ptr [rsi + rcx + 1]") for ln in k.asm_text.splitlines()]
        bad_k = _make_trap_kernel(sp, bad_asm, k.required_features)
        _assert_smt_rejects(self, bad_k, (1,), "11_oob_read_c3")

    def test_trap_12_1byte_oob_write_c3(self) -> None:
        sp = BitPermSpec(gf2_matrix_bit_reverse(), 0x00, False, True)
        k = synth_kernel(sp)
        bad_asm = [ln.replace("byte ptr [rdi + rcx], al", "byte ptr [rdi + rcx + 1], al") for ln in k.asm_text.splitlines()]
        bad_k = _make_trap_kernel(sp, bad_asm, k.required_features)
        _assert_smt_rejects(self, bad_k, (1,), "12_oob_write_c3")

    def test_trap_13_wrong_gfni_matrix_bit(self) -> None:
        sp = BitPermSpec(gf2_matrix_bit_reverse(), 0x00, False, True)
        k = synth_kernel(sp)
        wrong_mat = sp.matrix_qword ^ 1
        bad_asm = [ln.replace(f"0x{sp.matrix_qword:016x}", f"0x{wrong_mat:016x}") for ln in k.asm_text.splitlines()]
        bad_k = _make_trap_kernel(sp, bad_asm, k.required_features)
        _assert_smt_rejects(self, bad_k, (1, 32), "13_wrong_gfni_matrix_bit")

    def test_trap_14_missing_vzeroupper(self) -> None:
        sp = BitPermSpec(gf2_matrix_bit_reverse(), 0x00, False, True)
        k = synth_kernel(sp)
        bad_asm = [ln for ln in k.asm_text.splitlines() if "vzeroupper" not in ln]
        bad_k = _make_trap_kernel(sp, bad_asm, k.required_features)
        _assert_smt_rejects(self, bad_k, (32,), "14_missing_vzeroupper")

    def test_trap_15_wrong_pext_mask(self) -> None:
        sp = BitPackSpec(2, "lsb", tuple((b >> 1) & 3 for b in range(256)), False, use_bmi2=True)
        k = synth_kernel(sp)
        bad_asm = [ln.replace("0x0606060606060606", "0x0606060606060607") for ln in k.asm_text.splitlines()]
        bad_k = _make_trap_kernel(sp, bad_asm, k.required_features)
        _assert_smt_rejects(self, bad_k, (8,), "15_wrong_pext_mask")

    def test_trap_16_wrong_pdep_mask(self) -> None:
        sp = BitUnpackSpec(2, "lsb", tuple(b"ACGT"), use_bmi2=True)
        k = synth_kernel(sp)
        bad_asm = [ln.replace("0x0303030303030303", "0x0303030303030307") for ln in k.asm_text.splitlines()]
        bad_k = _make_trap_kernel(sp, bad_asm, k.required_features)
        _assert_smt_rejects(self, bad_k, (8,), "16_wrong_pdep_mask")

    def test_trap_17_validation_exit_missed(self) -> None:
        sp = BitPackSpec(2, "lsb", _make_2bit_alpha_lut(), True, use_gfni=True)
        k = synth_kernel(sp)
        # Drop `jnz .Lscalar` in the vector loop -> skips validation on 32B chunks!
        bad_asm = [ln for ln in k.asm_text.splitlines() if "jnz .Lscalar" not in ln]
        bad_k = _make_trap_kernel(sp, bad_asm, k.required_features)
        _assert_smt_rejects(self, bad_k, (8,), "17_validation_exit_missed")

    def test_trap_18_missing_feature_gates_and_m12_negation(self) -> None:
        # 18a: BMI2 kernel missing "bmi2" feature tag
        k_pext = synth_kernel(BitPackSpec(2, "lsb", tuple((b >> 1) & 3 for b in range(256)), False, use_bmi2=True))
        _assert_smt_rejects(self, replace(k_pext, required_features=()), (8,), "18a_missing_bmi2")
        # 18b: GFNI kernel missing "gfni" feature tag
        k_gfni = synth_kernel(BitPermSpec(gf2_matrix_bit_reverse(), 0x00, False, True))
        _assert_smt_rejects(self, replace(k_gfni, required_features=("avx2",)), (32,), "18b_missing_gfni")
        # 18c: AVX2 kernel missing "avx2" feature tag
        k_avx2 = synth_kernel(BitUnpackSpec(4, "msb", tuple(b"0123456789abcdef"), use_bmi2=False))
        _assert_smt_rejects(self, replace(k_avx2, required_features=()), (16,), "18c_missing_avx2")
        # 18d: Fable M12 transitive feature negation (`+avx2,+gfni,-avx` MUST disable `avx2`!)
        feats = compute_effective_features('"target-features"="+avx2,+bmi2,+gfni,-avx"')
        self.assertNotIn("avx2", feats)
        self.assertNotIn("avx", feats)

    def test_trap_19_non_gf2_affine_transform_m6(self) -> None:
        # `y = (x + 1)` is NOT GF(2)-affine!
        ir = '''
target triple = "x86_64-unknown-linux-gnu"
define void @f(ptr %dst, ptr %src, i64 %n) #0 {
start:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %in, %loop ]
  %sp = getelementptr inbounds i8, ptr %src, i64 %i
  %b = load i8, ptr %sp, align 1
  %y = add i8 %b, 1
  %dp = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %y, ptr %dp, align 1
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
attributes #0 = { "target-features"="+avx2,+bmi2,+gfni" }
'''
        _, sites, _, _ = rewrite(ir)
        self.assertEqual(sites, [], "Trap 19: non-GF(2)-affine `x + 1` must be rejected!")

    def test_trap_20_volatile_load_and_side_effect_call_s1l(self) -> None:
        ir = '''
target triple = "x86_64-unknown-linux-gnu"
declare i8 @llvm.bitreverse.i8(i8)
define void @f(ptr %dst, ptr %src, i64 %n) #0 {
start:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %in, %loop ]
  %sp = getelementptr inbounds i8, ptr %src, i64 %i
  %b = load volatile i8, ptr %sp, align 1
  %r = call i8 @llvm.bitreverse.i8(i8 %b)
  %dp = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %r, ptr %dp, align 1
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
attributes #0 = { "target-features"="+avx2,+bmi2,+gfni" }
'''
        _, sites, _, _ = rewrite(ir)
        self.assertEqual(sites, [], "Trap 20: volatile load must be rejected!")

    def test_trap_21_b1_validating_packer_page_guard_overstated_bound(self) -> None:
        # B1: Validating early-exit packer called with overstated n_groups=4096 when src ends
        # right after the first invalid group before a PROT_NONE guard page MUST NOT fault!
        hex_dec_bytes = bytearray([0xFF] * 256)
        for i in range(10):
            hex_dec_bytes[ord("0") + i] = i
        for i in range(6):
            hex_dec_bytes[ord("a") + i] = 10 + i
            hex_dec_bytes[ord("A") + i] = 10 + i
        tbl_cstr = "".join(f"\\{b:02X}" for b in hex_dec_bytes)
        ir = f'''
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
@HEX_DEC = private unnamed_addr constant [256 x i8] c"{tbl_cstr}", align 1
define i64 @b1_hex_decode(ptr %dst, ptr %src, i64 %n) #0 {{
entry:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %in, %latch ]
  %i2 = shl nuw i64 %i, 1
  %i21 = or disjoint i64 %i2, 1
  %p0 = getelementptr inbounds i8, ptr %src, i64 %i2
  %p1 = getelementptr inbounds i8, ptr %src, i64 %i21
  %a0 = load i8, ptr %p0, align 1
  %a1 = load i8, ptr %p1, align 1
  %z0 = zext i8 %a0 to i64
  %z1 = zext i8 %a1 to i64
  %t0 = getelementptr inbounds [256 x i8], ptr @HEX_DEC, i64 0, i64 %z0
  %t1 = getelementptr inbounds [256 x i8], ptr @HEX_DEC, i64 0, i64 %z1
  %h = load i8, ptr %t0, align 1
  %l = load i8, ptr %t1, align 1
  %hl = or i8 %h, %l
  %bad = icmp eq i8 %hl, -1
  br i1 %bad, label %err, label %latch
latch:
  %hs = shl i8 %h, 4
  %y = or i8 %hs, %l
  %q = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %y, ptr %q, align 1
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
err:
  ret i64 %i
exit:
  ret i64 %n
}}
attributes #0 = {{ nounwind "target-features"="+avx2,+bmi2,+gfni" }}
'''
        rw_text, sites, specs, _ = rewrite(ir)
        self.assertEqual(len(sites), 1, "B1 validating hex decoder should be rewritten with page guard")
        self.assertIn(".page:", rw_text, "B1 rewrite must emit 4 KiB page-chunking guard")
        env = dict(os.environ)
        env["PATH"] = "/home/micah/envs/simd-bridge/bin:/home/micah/.cargo/bin:/usr/local/bin:/usr/bin:/bin"
        with tempfile.TemporaryDirectory(prefix="pare_bp_b1_") as td:
            tdp = Path(td)
            ll_rw = tdp / "rw.ll"
            obj_rw = tdp / "rw.o"
            obj_emb = tdp / "emb.o"
            so_rw = tdp / "libb1.so"
            ll_rw.write_text(rw_text)
            r = subprocess.run(
                [str(PARE_LLVM), "compile-ll", str(ll_rw), "--verify", "-o", str(obj_rw)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, f"B1 compile-ll failed:\n{r.stderr}")
            embed(specs, obj_emb)
            subprocess.run(["cc", "-shared", "-o", str(so_rw), str(obj_rw), str(obj_emb)], check=True)
            lib = ctypes.CDLL(str(so_rw))
            fn = lib.b1_hex_decode
            fn.restype = ctypes.c_size_t
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            hexd = b"0123456789abcdef"
            # Test both single-page (0, 1, 15, 16, 17, 40, 100) and multi-page (2048, 2100) buffers
            # ending immediately before a PROT_NONE guard page, with overstated capacity n_groups=4096!
            for valid in (0, 1, 15, 16, 17, 40, 100, 2048, 2100):
                total = 2 * valid + 2
                src_bytes = bytes(hexd[(k * 7 + 3) % 16] for k in range(2 * valid)) + b"\x00\x00"
                with _GuardedBuf(total) as sb:
                    sb.write(src_bytes)
                    dst_buf = (ctypes.c_ubyte * 4096)(*([0xEE] * 4096))
                    got = int(fn(ctypes.addressof(dst_buf), sb.ptr, 4096))
                    self.assertEqual(got, valid, f"B1 overstated bound failed for valid={valid}")
                    exp_out, exp_ret = bitpack_reference(src_bytes, next(iter(specs.values())))
                    self.assertEqual(exp_ret, valid)
                    self.assertEqual(bytes(dst_buf[:valid]), exp_out)
                    self.assertEqual(bytes(dst_buf[valid:valid + 8]), bytes([0xEE] * 8))

    def test_trap_22_b2_load_after_store_disables_equal_ptrs(self) -> None:
        # B2: A reload of src[i] AFTER store to dst[i] must NOT get allow_equal_ptrs=True!
        ir = '''
target triple = "x86_64-unknown-linux-gnu"
define void @inv_pairs(ptr %dst, ptr %src, i64 %n) #0 {
entry:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %in, %loop ]
  %p0 = getelementptr inbounds i8, ptr %src, i64 %i
  %a0 = load i8, ptr %p0, align 1
  %x0 = xor i8 %a0, -1
  %q0 = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %x0, ptr %q0, align 1
  %a0b = load i8, ptr %p0, align 1
  %i1 = or disjoint i64 %i, 1
  %p1 = getelementptr inbounds i8, ptr %src, i64 %i1
  %a1 = load i8, ptr %p1, align 1
  %t = xor i8 %a1, %a0
  %t2 = xor i8 %t, %a0b
  %x1 = xor i8 %t2, -1
  %q1 = getelementptr inbounds i8, ptr %dst, i64 %i1
  store i8 %x1, ptr %q1, align 1
  %in = add nuw nsw i64 %i, 2
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
attributes #0 = { "target-features"="+avx2,+bmi2,+gfni" }
'''
        _, sites, _, _ = rewrite(ir)
        for s in sites:
            self.assertFalse(s["allow_equal_ptrs"], "B2: load-after-store must NEVER grant allow_equal_ptrs=True!")

    def test_trap_23_b3_ult_exit_with_step_gt_1_rejected(self) -> None:
        # B3: step-2 loop with `ult` exit runs ceil(n/2) iterations; MUST be rejected!
        ir = '''
target triple = "x86_64-unknown-linux-gnu"
define i64 @inv_step2(ptr %dst, ptr %src, i64 %n) #0 {
entry:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %in, %loop ]
  %p0 = getelementptr inbounds i8, ptr %src, i64 %i
  %a0 = load i8, ptr %p0, align 1
  %x0 = xor i8 %a0, -1
  %q0 = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %x0, ptr %q0, align 1
  %i1 = or disjoint i64 %i, 1
  %p1 = getelementptr inbounds i8, ptr %src, i64 %i1
  %a1 = load i8, ptr %p1, align 1
  %x1 = xor i8 %a1, -1
  %q1 = getelementptr inbounds i8, ptr %dst, i64 %i1
  store i8 %x1, ptr %q1, align 1
  %in = add nuw nsw i64 %i, 2
  %cont = icmp ult i64 %in, %n
  br i1 %cont, label %loop, label %exit
exit:
  %r = phi i64 [ 0, %entry ], [ %in, %loop ]
  ret i64 %r
}
attributes #0 = { "target-features"="+avx2,+bmi2,+gfni" }
'''
        _, sites, _, rej = rewrite(ir)
        self.assertEqual(sites, [], "B3: step > 1 with ult exit must be rejected!")
        self.assertGreater(rej["ult_exit_with_unroll"], 0)

    def test_trap_24_b4_llvm_cstr_backslash_unescape(self) -> None:
        # B4: LLVM IR c"..." prints literal backslash (0x5C) as `\\`!
        self.assertEqual(_parse_llvm_cstr(r"\\ab.\\/|-_+=<>[]*"), b"\\ab.\\/|-_+=<>[]*")
        self.assertEqual(_parse_llvm_cstr(r"\\41\\zz"), b"\\41\\zz")
        self.assertEqual(_parse_llvm_cstr(r"\5C\00\FF"), b"\\\x00\xff")
        self.assertIsNone(_parse_llvm_cstr(r"\zz"))
        self.assertIsNone(_parse_llvm_cstr("abc\\"))

    def test_trap_25_b5_quoted_side_effect_call_matching_intrinsic_substring(self) -> None:
        # B5: Side-effecting call `@"tick@llvm.assume"()` must NEVER match call allow-list!
        ir = '''
target triple = "x86_64-unknown-linux-gnu"
@cnt = global i64 0
define void @"tick@llvm.assume"() {
  %v = load i64, ptr @cnt
  %w = add i64 %v, 1
  store i64 %w, ptr @cnt
  ret void
}
define i64 @f(ptr %dst, ptr %src, i64 %n) #0 {
entry:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %in, %loop ]
  %sp = getelementptr inbounds i8, ptr %src, i64 %i
  %b = load i8, ptr %sp, align 1
  %y = xor i8 %b, -1
  %dp = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %y, ptr %dp, align 1
  call void @"tick@llvm.assume"()
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  %r = load i64, ptr @cnt
  ret i64 %r
}
attributes #0 = { "target-features"="+avx2,+bmi2,+gfni" }
'''
        _, sites, _, rej = rewrite(ir)
        self.assertEqual(sites, [], "B5: quoted side-effecting callee containing @llvm.assume must be rejected!")
        self.assertGreater(rej["unsupported_call"], 0)

    def test_trap_26_b6_narrow_table_gep_index_rejected(self) -> None:
        # B6: i4 GEP index into [256 x i8] table must be rejected!
        tbl_cstr = "".join(f"\\{(j & 15) if j < 16 else (15 - (j & 15)):02X}" for j in range(256))
        ir = f'''
target triple = "x86_64-unknown-linux-gnu"
@T = private unnamed_addr constant [256 x i8] c"{tbl_cstr}", align 1
define void @f(ptr %dst, ptr %src, i64 %n) #0 {{
entry:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %in, %loop ]
  %i2 = shl nuw i64 %i, 1
  %i21 = or disjoint i64 %i2, 1
  %p0 = getelementptr inbounds i8, ptr %src, i64 %i2
  %a0 = load i8, ptr %p0, align 1
  %n0 = trunc i8 %a0 to i4
  %t0 = getelementptr [256 x i8], ptr @T, i64 0, i4 %n0
  %c0v = load i8, ptr %t0, align 1
  %p1 = getelementptr inbounds i8, ptr %src, i64 %i21
  %a1 = load i8, ptr %p1, align 1
  %n1 = trunc i8 %a1 to i4
  %t1 = getelementptr [256 x i8], ptr @T, i64 0, i4 %n1
  %c1v = load i8, ptr %t1, align 1
  %h = shl i8 %c0v, 4
  %l = and i8 %c1v, 15
  %y = or disjoint i8 %h, %l
  %q = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %y, ptr %q, align 1
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}
attributes #0 = {{ "target-features"="+avx2,+bmi2,+gfni" }}
'''
        _, sites, _, _ = rewrite(ir)
        self.assertEqual(sites, [], "B6: narrow i4 GEP index into [256 x i8] table must be rejected!")

    def test_trap_27_b7_externally_initialized_constant_rejected(self) -> None:
        # B7: `externally_initialized constant` globals MUST NOT be treated as immutable LUTs!
        ir = '@T = local_unnamed_addr externally_initialized constant [16 x i8] c"0123456789abcdef", align 1\n'
        self.assertEqual(parse_immutable_byte_globals(ir), {}, "B7: externally_initialized global must be ignored!")

    def test_trap_28_b8_single_lut_lookup_no_bitwuzla_crash(self) -> None:
        # B8: Single LUT lookup previously emitted unary `(and x)` to Bitwuzla and crashed
        # the entire module rewrite! Verify BOTH an affine single-LUT (`x | 0x20` -> rewritten)
        # AND a non-affine single-LUT (`(x + 1) & 0xFF` -> cleanly rejected) alongside `bit_reverse`.
        fold_cstr = "".join(f"\\{(i | 0x20):02X}" for i in range(256))
        inc_cstr = "".join(f"\\{((i + 1) & 0xFF):02X}" for i in range(256))
        ir = f'''
target triple = "x86_64-unknown-linux-gnu"
@FOLD = private unnamed_addr constant [256 x i8] c"{fold_cstr}", align 1
@INC = private unnamed_addr constant [256 x i8] c"{inc_cstr}", align 1
declare i8 @llvm.bitreverse.i8(i8)
define void @fold_map(ptr %dst, ptr %src, i64 %n) #0 {{
entry:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %in, %loop ]
  %sp = getelementptr inbounds i8, ptr %src, i64 %i
  %b = load i8, ptr %sp, align 1
  %z = zext i8 %b to i64
  %tp = getelementptr inbounds [256 x i8], ptr @FOLD, i64 0, i64 %z
  %v = load i8, ptr %tp, align 1
  %dp = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %v, ptr %dp, align 1
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}
define void @inc_map(ptr %dst, ptr %src, i64 %n) #0 {{
entry:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %in, %loop ]
  %sp = getelementptr inbounds i8, ptr %src, i64 %i
  %b = load i8, ptr %sp, align 1
  %z = zext i8 %b to i64
  %tp = getelementptr inbounds [256 x i8], ptr @INC, i64 0, i64 %z
  %v = load i8, ptr %tp, align 1
  %dp = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %v, ptr %dp, align 1
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}
define void @bit_reverse(ptr %dst, ptr %src, i64 %n) #0 {{
entry:
  %c0 = icmp eq i64 %n, 0
  br i1 %c0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %in, %loop ]
  %sp = getelementptr inbounds i8, ptr %src, i64 %i
  %b = load i8, ptr %sp, align 1
  %r = call i8 @llvm.bitreverse.i8(i8 %b)
  %dp = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %r, ptr %dp, align 1
  %in = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}
attributes #0 = {{ "target-features"="+avx2,+bmi2,+gfni" }}
'''
        _, sites, _, rej = rewrite(ir)
        self.assertEqual([s["function"] for s in sites], ["fold_map", "bit_reverse"], "B8: affine single-LUT and bit_reverse must both rewrite cleanly!")
        self.assertGreater(rej["not_gf2_affine"], 0)


# ===========================================================================
# 5. End-to-End Rust -> LLVM-23 IR -> Rewrite -> pare-llvm --verify -> Linked ELF!
# ===========================================================================


RUST_E2E_SOURCE = r'''
#[no_mangle]
pub extern "C" fn e2e_pack_1bit_lsb(dst: *mut u8, src: *const u8, n_groups: usize) {
    unsafe {
        for i in 0..n_groups {
            let base = i * 8;
            let mut acc = 0u8;
            for m in 0..8 {
                acc |= (*src.add(base + m) & 1) << m;
            }
            *dst.add(i) = acc;
        }
    }
}

#[no_mangle]
pub extern "C" fn e2e_pack_2bit_lsb(dst: *mut u8, src: *const u8, n_groups: usize) {
    unsafe {
        for i in 0..n_groups {
            let b0 = (*src.add(i * 4) >> 1) & 3;
            let b1 = (*src.add(i * 4 + 1) >> 1) & 3;
            let b2 = (*src.add(i * 4 + 2) >> 1) & 3;
            let b3 = (*src.add(i * 4 + 3) >> 1) & 3;
            *dst.add(i) = b0 | (b1 << 2) | (b2 << 4) | (b3 << 6);
        }
    }
}

static HEX_DEC: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = 0;
    while i < 10 { t[b'0' as usize + i] = i as u8; i += 1; }
    let mut j = 0;
    while j < 6 { t[b'a' as usize + j] = (10 + j) as u8; t[b'A' as usize + j] = (10 + j) as u8; j += 1; }
    t
};

#[no_mangle]
pub extern "C" fn e2e_hex_decode(dst: *mut u8, src: *const u8, n_groups: usize) -> usize {
    unsafe {
        for i in 0..n_groups {
            let hi = HEX_DEC[*src.add(i * 2) as usize];
            let lo = HEX_DEC[*src.add(i * 2 + 1) as usize];
            if (hi | lo) == 0xFF {
                return i;
            }
            *dst.add(i) = (hi << 4) | lo;
        }
        n_groups
    }
}

static HEX_ENC: [u8; 16] = *b"0123456789abcdef";

#[no_mangle]
pub extern "C" fn e2e_hex_encode(dst: *mut u8, src: *const u8, n: usize) {
    unsafe {
        for i in 0..n {
            let b = *src.add(i);
            *dst.add(i * 2) = HEX_ENC[(b >> 4) as usize];
            *dst.add(i * 2 + 1) = HEX_ENC[(b & 0xF) as usize];
        }
    }
}

static ALPHA_2BIT: [u8; 4] = *b"ACGT";

#[no_mangle]
pub extern "C" fn e2e_unpack_2bit_lsb(dst: *mut u8, src: *const u8, n: usize) {
    unsafe {
        for i in 0..n {
            let b = *src.add(i);
            *dst.add(i * 4) = ALPHA_2BIT[(b & 3) as usize];
            *dst.add(i * 4 + 1) = ALPHA_2BIT[((b >> 2) & 3) as usize];
            *dst.add(i * 4 + 2) = ALPHA_2BIT[((b >> 4) & 3) as usize];
            *dst.add(i * 4 + 3) = ALPHA_2BIT[((b >> 6) & 3) as usize];
        }
    }
}

#[no_mangle]
pub extern "C" fn e2e_bit_reverse(dst: *mut u8, src: *const u8, n: usize) {
    unsafe {
        for i in 0..n {
            *dst.add(i) = (*src.add(i)).reverse_bits();
        }
    }
}

#[no_mangle]
pub extern "C" fn e2e_revcomp_2bit(dst: *mut u8, src: *const u8, n: usize) {
    unsafe {
        for i in 0..n {
            let b = *src.add(n - 1 - i);
            let r = ((b & 0x03) << 6) | ((b & 0x0C) << 2) | ((b & 0x30) >> 2) | ((b & 0xC0) >> 6);
            *dst.add(i) = r ^ 0xFF;
        }
    }
}
'''


class TestEndToEndRustToELF(unittest.TestCase):
    def test_e2e_rust_rewrite_verify_link_execute_and_audit(self) -> None:
        env = dict(os.environ)
        env["PATH"] = "/home/micah/envs/simd-bridge/bin:/home/micah/.cargo/bin:/usr/local/bin:/usr/bin:/bin"
        env["RUSTUP_TOOLCHAIN"] = "nightly-2026-08-15"

        with tempfile.TemporaryDirectory(prefix="pare_bp_e2e_") as td:
            tdp = Path(td)
            env["PARE_CACHE"] = str(tdp / "cache")
            os.environ["PARE_CACHE"] = str(tdp / "cache")

            rs_path = tdp / "e2e_kernels.rs"
            ll_orig = tdp / "orig.ll"
            ll_rw = tdp / "rewritten.ll"
            obj_orig = tdp / "orig.o"
            obj_rw = tdp / "rw.o"
            obj_emb = tdp / "emb.o"
            so_orig = tdp / "liborig.so"
            so_pare = tdp / "libpare.so"

            rs_path.write_text(RUST_E2E_SOURCE)
            subprocess.run(
                [
                    "rustc", "--edition=2021", "--crate-type=lib", "-O",
                    "-C", "target-cpu=native",
                    "-C", "llvm-args=-vectorize-loops=false",
                    "-C", "relocation-model=pic",
                    "--emit=llvm-ir", "-o", str(ll_orig), str(rs_path),
                ],
                env=env,
                check=True,
            )

            orig_text = ll_orig.read_text()
            rw_text, sites, specs, _rej = rewrite(orig_text)
            self.assertEqual(len(sites), 7, f"expected all 7 Rust functions rewritten, got {sites}")
            ll_rw.write_text(rw_text)

            # Verify BOTH original and rewritten IR via `pare-llvm compile-ll --verify`!
            for src_ll, dst_o in ((ll_orig, obj_orig), (ll_rw, obj_rw)):
                r = subprocess.run(
                    [str(PARE_LLVM), "compile-ll", str(src_ll), "--verify", "-o", str(dst_o)],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r.returncode, 0, f"compile-ll failed for {src_ll}:\n{r.stderr}")

            # Embed synthesized hidden COMDAT leaves and link both `.so` libraries
            embed(specs, obj_emb)
            subprocess.run(["cc", "-shared", "-o", str(so_orig), str(obj_orig)], check=True)
            subprocess.run(["cc", "-shared", "-o", str(so_pare), str(obj_rw), str(obj_emb)], check=True)

            # Load both `.so` libraries and differentially verify EVERY function across edge lengths!
            lib_o = ctypes.CDLL(str(so_orig))
            lib_p = ctypes.CDLL(str(so_pare))

            void_sig = (None, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t])
            size_sig = (ctypes.c_size_t, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t])

            for fname, (restype, argtypes), in_mul, out_mul in [
                ("e2e_pack_1bit_lsb", void_sig, 8, 1),
                ("e2e_pack_2bit_lsb", void_sig, 4, 1),
                ("e2e_hex_encode", void_sig, 1, 2),
                ("e2e_unpack_2bit_lsb", void_sig, 1, 4),
                ("e2e_bit_reverse", void_sig, 1, 1),
                ("e2e_revcomp_2bit", void_sig, 1, 1),
            ]:
                fo = getattr(lib_o, fname)
                fp = getattr(lib_p, fname)
                fo.restype, fo.argtypes = restype, argtypes
                fp.restype, fp.argtypes = restype, argtypes
                for n in (0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 65, 131):
                    src = bytes((i * 37 + 19) & 0xFF for i in range(n * in_mul))
                    s_buf = (ctypes.c_ubyte * max(1, len(src)))(*src)
                    do_buf = (ctypes.c_ubyte * max(1, n * out_mul))(*([0xCC] * max(1, n * out_mul)))
                    dp_buf = (ctypes.c_ubyte * max(1, n * out_mul))(*([0xCC] * max(1, n * out_mul)))
                    fo(ctypes.addressof(do_buf), ctypes.addressof(s_buf), n)
                    fp(ctypes.addressof(dp_buf), ctypes.addressof(s_buf), n)
                    self.assertEqual(bytes(dp_buf[: n * out_mul]), bytes(do_buf[: n * out_mul]), f"{fname} n={n}")

            # Test validating `e2e_hex_decode` on BOTH valid and invalid inputs!
            fo_hex = lib_o.e2e_hex_decode
            fp_hex = lib_p.e2e_hex_decode
            fo_hex.restype, fo_hex.argtypes = size_sig
            fp_hex.restype, fp_hex.argtypes = size_sig
            hex_chars = b"0123456789abcdefABCDEF"
            for ng in (0, 1, 2, 15, 16, 17, 32, 33, 65):
                src = bytearray(hex_chars[(i * 5 + 1) % len(hex_chars)] for i in range(ng * 2))
                for bad_idx in ([None] + ([0, ng, ng * 2 - 1] if ng > 0 else [])):
                    cur = bytearray(src)
                    if bad_idx is not None:
                        cur[bad_idx] = ord("Z")
                    s_buf = (ctypes.c_ubyte * max(1, len(cur)))(*cur)
                    do_buf = (ctypes.c_ubyte * max(1, ng))(*([0xEE] * max(1, ng)))
                    dp_buf = (ctypes.c_ubyte * max(1, ng))(*([0xEE] * max(1, ng)))
                    ro = fo_hex(ctypes.addressof(do_buf), ctypes.addressof(s_buf), ng)
                    rp = fp_hex(ctypes.addressof(dp_buf), ctypes.addressof(s_buf), ng)
                    self.assertEqual(rp, ro, f"hex_decode ng={ng} bad={bad_idx}")
                    self.assertEqual(bytes(dp_buf[:ng]), bytes(do_buf[:ng]), f"hex_decode bytes ng={ng} bad={bad_idx}")

            # Fable M4 Trap: Runtime Overlap Guard Test (`dst = src + 1` partial overlap!)
            # `e2e_bit_reverse` with `dst = src + 1` MUST fall back cleanly to scalar loop and match native!
            buf_o = (ctypes.c_ubyte * 100)(*[i & 0xFF for i in range(100)])
            buf_p = (ctypes.c_ubyte * 100)(*[i & 0xFF for i in range(100)])
            lib_o.e2e_bit_reverse(ctypes.addressof(buf_o) + 1, ctypes.addressof(buf_o), 80)
            lib_p.e2e_bit_reverse(ctypes.addressof(buf_p) + 1, ctypes.addressof(buf_p), 80)
            self.assertEqual(bytes(buf_p), bytes(buf_o), "overlap guard failed for dst = src + 1!")

            # Post-link ELF audit via `proof.linked()`!
            audited = list(linked(so_pare))
            self.assertEqual(len(audited), 7, f"expected 7 audited __pare_bp_* symbols, got {len(audited)}")
            for rec in audited:
                self.assertEqual(rec["proof"]["antt"]["axioms"], "none")
                self.assertEqual(rec["proof"]["machine"], {"bitwuzla": "unsat", "z3": "unsat"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
