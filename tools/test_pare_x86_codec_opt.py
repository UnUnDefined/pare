#!/usr/bin/env python3
"""Tests of `tools/pare_x86_codec_opt`.

    python3 tools/test_pare_x86_codec_opt.py            # everything, about 15 minutes cold
    python3 tools/test_pare_x86_codec_opt.py Rewriter   # one class

Needs: rustc nightly-2026-08-15, `target/release/pare-llvm`, GNU as/cc, z3, bitwuzla,
iced-x86, and for the certificate tests the AnTT checker and the x86 model.

Native code that may fault runs in a child process with core dumps off.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402

from pare_x86_codec_opt import (antt_cert, census, e2e, ir_rewrite, lz77_synth, native,  # noqa: E402
                                proof, shapes, smt_verify)
from pare_x86_core import features, x86sem  # noqa: E402
from pare_x86_core.solver import Reject  # noqa: E402

WORK = Path(os.getenv("PARE_CODEC_TEST_DIR", TOOLS.parent / "target" / "codec_opt_test"))
AVX2 = lz77_synth.synth_lz77_copy_avx2()
SSE = lz77_synth.synth_lz77_copy_sse()


def child(snippet: str, payload: bytes = b"", timeout: int = 1800):
    """Run `snippet` isolated; it prints one JSON line last."""
    run = native.run_isolated(snippet, payload, timeout)
    if run.returncode:
        raise AssertionError(f"child exited {run.returncode}: {run.stderr.decode()[-1500:]}")
    return json.loads(run.stdout.decode().strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# The kernels
# ---------------------------------------------------------------------------


class Tables(unittest.TestCase):
    def test_shuffle_controls_give_the_period(self):
        """Rows 1..31, applied the way the kernel applies them, give hist[t mod dist]."""
        rows = lz77_synth.table_rows()
        for dist in range(1, 32):
            hist = list(range(100, 100 + dist))
            want = [hist[t % dist] for t in range(32)]
            if dist < 16:
                h = lz77_synth.half_width(dist)
                x = hist[:h] + hist[dist - h:]            # the two overlapping loads
                x += [0] * (16 - len(x))
                got = [x[c & 15] if c < 0x80 else 0 for c in rows[dist]]
            else:
                lo, hi = hist[:16], hist[dist - 16:]
                ma, mb = rows[dist][:16], rows[dist][16:]
                top = [(hi[a & 15] if a < 0x80 else 0) | (lo[b & 15] if b < 0x80 else 0)
                       for a, b in zip(ma, mb)]
                got = lo + top
            self.assertEqual(got, want, dist)

    def test_steps_and_final_distances(self):
        for width in (16, 32):
            for dist, step in enumerate(lz77_synth.step_table(width)):
                if dist:
                    self.assertTrue(step % dist == 0 and width - dist < step <= width)
        for dist, row in enumerate(lz77_synth.final_distance_table()):
            for t, d in enumerate(row):
                if dist:
                    self.assertTrue(d % dist == 0 and d >= max(t, dist) and d < t + dist + (t == 0))

    def test_kernels_are_self_contained(self):
        for k in (AVX2, SSE):
            self.assertEqual(k.code_bytes[k.text_end:], lz77_synth.table_bytes())
            self.assertEqual(k.text_end % 32, 0)
            names = {x86sem.MNEMONIC[i.mnemonic] for i in
                     iced.Decoder(64, k.code_bytes[:k.text_end], ip=0)}
            self.assertFalse(names & {"CALL", "PUSH", "POP", "SYSCALL", "INT"})
        legacy = [i for i in iced.Decoder(64, SSE.code_bytes[:SSE.text_end], ip=0)]
        self.assertTrue(all(i.encoding == iced.EncodingKind.LEGACY for i in legacy))


class NativeKernels(unittest.TestCase):
    def test_guard_pages_every_distance_and_length(self):
        """dist 1..64 x len 0..257, source at a page start and destination at a page end."""
        out = child("""
import json
from pare_x86_codec_opt import lz77_synth as S, native as N
res = {}
for mk in (S.synth_lz77_copy_avx2, S.synth_lz77_copy_sse):
    k = mk()
    g = N.check_copy_grid(k.code_bytes, range(0, 65), range(0, 258))
    l = N.check_copy_grid(k.code_bytes, [1, 2, 3, 7, 8, 13, 16, 17, 31, 32, 33, 100, 1000, 4000],
                          [1000, 2047, 2048, 4095, 4096, 4097, 5000], seed=3)
    d = N.check_disjoint_gap(k.code_bytes, list(range(1, 200)) + [1000, 4000, 4096])
    o = N.check_copy_grid(k.code_bytes, range(1, 40), range(0, 80), code_offset=17)
    res[k.symbol] = [g["checks"], len(g["failures"]), l["checks"], len(l["failures"]),
                     d["checks"], len(d["failures"]), o["checks"], len(o["failures"])]
print(json.dumps(res))
""")
        for symbol, (grid, bad, long_, bad2, gap, bad3, odd, bad4) in out.items():
            self.assertEqual((bad, bad2, bad3, bad4), (0, 0, 0, 0), symbol)
            self.assertGreaterEqual(grid, 2 * 64 * 258)
            self.assertGreater(min(long_, gap, odd), 100)

    def test_the_harness_sees_one_byte_too_many(self):
        """A kernel whose last store is one byte long must fault or be seen, not pass."""
        bad = lz77_synth.variant("lz77_copy_avx2", [("    lea     r10, [rdx - 32]\n    xor     ecx, ecx",
                                                     "    lea     r10, [rdx - 31]\n    xor     ecx, ecx")])
        run = native.run_isolated("""
import sys, json
from pare_x86_codec_opt import native as N
r = N.check_copy_grid(sys.stdin.buffer.read(), [40], [64, 100])
print(json.dumps(len(r["failures"])))
""", bad.code_bytes)
        self.assertTrue(native.faulted(run) or json.loads(run.stdout.decode().splitlines()[-1]) > 0)


class Model(unittest.TestCase):
    def test_every_instruction_against_the_processor(self):
        out = child("""
import json
from pare_x86_codec_opt import lz77_synth as S
from pare_x86_core import model_check as M
res = {}
for mk in (S.synth_lz77_copy_avx2, S.synth_lz77_copy_sse):
    k = mk()
    r = M.check_instructions(M.encodings_of(k.code_bytes[:k.text_end]), trials=120)
    res[k.symbol] = [r["instructions"], r["runs"], r["mismatches"]]
print(json.dumps(res))
""")
        self.assertEqual(out[AVX2.symbol][2], [])
        self.assertEqual(out[SSE.symbol][2], [])
        self.assertGreaterEqual(out[AVX2.symbol][0], 80)
        self.assertGreaterEqual(out[SSE.symbol][0], 55)

    def test_the_processor_check_sees_a_wrong_model(self):
        out = child("""
import json
import z3 as z
from pare_x86_codec_opt import lz77_synth as S
from pare_x86_core import model_check as M, x86sem as X
real = X._add_flags
def wrong(st, a, b, r):
    real(st, a, b, r)
    st.flags["CF"] = z.BoolVal(False)
X._add_flags = wrong
X._EXEC[X._M.ADD] = X._arith("add")
k = S.synth_lz77_copy_sse()
r = M.check_instructions(M.encodings_of(k.code_bytes[:k.text_end]), trials=60)
print(json.dumps(r["mismatches"]))
""")
        self.assertTrue(any("add" in text for text, _ in out), out)

    def test_footprint_refuses_a_model_that_reads_too_little(self):
        prog = smt_verify.Program(AVX2.code_bytes, AVX2.text_end)
        real = x86sem._EXEC[iced.Mnemonic.MOVZX]

        def lazy(st, ins):                      # forgets the load: C3-style width/access bug
            st.set_reg(ins.op0_register, x86sem.bv(0, 32))
            return [(None, ins.next_ip)]
        x86sem._EXEC[iced.Mnemonic.MOVZX] = lazy
        try:
            with self.assertRaisesRegex(Reject, "footprint"):
                smt_verify.bounded_claims(prog, AVX2.text_end, 5, 9, smt_verify.SOURCE_BASES[0], "t")
        finally:
            x86sem._EXEC[iced.Mnemonic.MOVZX] = real

    def test_registers_start_symbolic(self):
        """C1: a kernel that reads a scratch register it never wrote is refused."""
        bad = lz77_synth.variant("lz77_copy_avx2", [(".Lpow2:\n    mov     ecx, 32\n", ".Lpow2:\n")])
        result = smt_verify.verify_lz77_kernel(bad, inductive=False, dists=(1,), lens=(64, 100))
        self.assertFalse(result.verified)
        self.assertIn("depends on data", result.details["error"])


# ---------------------------------------------------------------------------
# The proofs
# ---------------------------------------------------------------------------

MUTANTS = {
    # name: (family, edits, table patch, dists, lens)
    "broadcast reads the wrong byte": ("lz77_copy_avx2", [
        ("vpbroadcastb ymm0, byte ptr [rax]", "vpbroadcastb ymm0, byte ptr [rax + 1]")], None, (1,), (64,)),
    "broadcast of a word for dist 1": ("lz77_copy_avx2", [
        ("vpbroadcastb ymm0, byte ptr [rax]", "vpbroadcastw ymm0, word ptr [rax]")], None, (1,), (64,)),
    "store one byte past dst+len (period path)": ("lz77_copy_avx2", [
        ("    lea     r10, [rdx - 32]\n    xor     r11d, r11d", "    lea     r10, [rdx - 31]\n    xor     r11d, r11d")],
        None, (3,), (64, 65)),
    "store one byte past dst+len (far path)": ("lz77_copy_avx2", [
        ("    lea     r10, [rdx - 32]\n    xor     ecx, ecx", "    lea     r10, [rdx - 31]\n    xor     ecx, ecx")],
        None, (40,), (64,)),
    "load one byte before dst-dist": ("lz77_copy_avx2", [
        ("vmovdqu xmm1, xmmword ptr [rdi - 16]", "vmovdqu xmm1, xmmword ptr [rdi - 17]")], None, (16,), (32,)),
    "far load shifted by one": ("lz77_copy_avx2", [
        (".Lfloop:\n    vmovdqu ymm0, ymmword ptr [rax + rcx]", ".Lfloop:\n    vmovdqu ymm0, ymmword ptr [rax + rcx + 1]")],
        None, (64,), (64,)),
    "missing vzeroupper": ("lz77_copy_avx2", [
        ("    vmovdqu ymmword ptr [rdi + r10], ymm1\n    vzeroupper\n", "    vmovdqu ymmword ptr [rdi + r10], ymm1\n")],
        None, (3,), (64,)),
    "callee-saved register as scratch": ("lz77_copy_avx2", [
        ("    lea     r10, [rdx - 32]\n    xor     ecx, ecx", "    lea     r10, [rdx - 32]\n    mov     rbx, rdx\n    xor     ecx, ecx")],
        None, (40,), (64,)),
    "wrong step table entry": ("lz77_copy_avx2", [], lambda code, t: code.__setitem__(
        t + lz77_synth.STEP32_OFF + 3, 31), (3,), (64, 100)),
    "wrong shuffle control byte": ("lz77_copy_avx2", [], lambda code, t: code.__setitem__(
        t + 5 * 32 + 7, 1), (5,), (64,)),
    "final distance table says zero": ("lz77_copy_avx2", [], lambda code, t: code.__setitem__(
        t + lz77_synth.D16_OFF + 3 * 16, 0), (3,), (16,)),
    "period path taken too early": ("lz77_copy_avx2", [
        ("    cmp     rdx, 64\n    jb      .Lnear16", "    cmp     rdx, 32\n    jb      .Lnear16")], None, (3,), (33, 40)),
    "cmova turned into cmovb": ("lz77_copy_avx2", [("cmova   r9, rcx", "cmovb   r9, rcx")], None, (3,), (16, 20)),
    "aligned load": ("lz77_copy_avx2", [
        (".Lfloop:\n    vmovdqu ymm0, ymmword ptr [rax + rcx]", ".Lfloop:\n    vmovdqa ymm0, ymmword ptr [rax + rcx]")],
        None, (64,), (64,)),
    "write below the stack pointer": ("lz77_copy_avx2", [
        ("    mov     rax, rdi\n    sub     rax, rsi\n", "    mov     qword ptr [rsp - 8], rdi\n    mov     rax, rdi\n    sub     rax, rsi\n")],
        None, (3,), (8,)),
    "push and pop": ("lz77_copy_avx2", [
        ("    mov     rax, rdi\n    sub     rax, rsi\n", "    push    rbx\n    pop     rbx\n    mov     rax, rdi\n    sub     rax, rsi\n")],
        None, (3,), (8,)),
    "pair loads both before storing": ("lz77_copy_avx2", [
        ("    vmovdqu xmmword ptr [rdi], xmm0\n    vmovdqu xmm1, xmmword ptr [rax + rdx - 16]\n",
         "    vmovdqu xmm1, xmmword ptr [rax + rdx - 16]\n    vmovdqu xmmword ptr [rdi], xmm0\n")], None, (16,), (31,)),
    "byte loop does not advance its source": ("lz77_copy_avx2", [
        ("    mov     byte ptr [rdi], cl\n    inc     rax\n", "    mov     byte ptr [rdi], cl\n")], None, (3,), (9,)),
    "dist == 0 not filtered": ("lz77_copy_avx2", [
        ("    test    rsi, rsi\n    jz      .Lret\n", "")], None, (0,), (8, 64)),
    "imul in the address computation": ("lz77_copy_avx2", [
        ("    mov     r9, rsi\n    shl     r9, 5\n    vinserti128", "    imul    r9, rsi, 32\n    vinserti128")],
        None, (3,), (64,)),
    "legacy instruction with an aligned table operand": ("lz77_copy_ssse3", [
        ("    movdqu  xmm2, xmmword ptr [r8 + r9]\n    pshufb  xmm0, xmm2\n", "    pshufb  xmm0, xmmword ptr [r8 + r9]\n")],
        None, (3,), (16, 40)),
    "sse byte loop off by one": ("lz77_copy_ssse3", [
        ("    lea     r10, [rdx - 16]\n    xor     ecx, ecx", "    lea     r10, [rdx - 15]\n    xor     ecx, ecx")],
        None, (20,), (16, 40)),
}


class Proofs(unittest.TestCase):
    def test_bounded_grid_named_in_the_task(self):
        """dist 1..33 and len 0,1,7,15,16,17,31,32,33,64,65, both bases, both solvers."""
        for k in (AVX2, SSE):
            r = smt_verify.verify_lz77_kernel(k, inductive=False, dists=tuple(range(0, 34)),
                                              lens=smt_verify.SECOND_LENS)
            self.assertTrue(r.verified, r.details)
            self.assertEqual((r.bitwuzla_status, r.z3_status), ("unsat", "unsat"))
            self.assertEqual(r.details["queries"], 34)

    def test_induction_on_a_sample_of_cases(self):
        """The whole induction is run by the certification test; here a fast sample."""
        for k, cases in ((AVX2, (None, 0, 1, 3, 16, 31)), (SSE, (None, 0, 1, 7))):
            tasks = [("inductive", k, d, ()) for d in cases] + [("cases", k, None, ())]
            out = smt_verify.decide(smt_verify.build_queries(tasks, 8), stop_early=False)
            self.assertTrue(out["proved"], (k.symbol, out["failed"]))
            self.assertGreater(out["queries"], 800)

    def test_every_mutant_is_refused(self):
        for name, (family, edits, patch, dists, lens) in MUTANTS.items():
            with self.subTest(name):
                try:
                    mutant = lz77_synth.variant(family, edits, patch)
                    result = smt_verify.verify_lz77_kernel(mutant, inductive=False, dists=dists, lens=lens)
                except Reject:
                    continue
                self.assertFalse(result.verified, name)
                self.assertNotEqual((result.bitwuzla_status, result.z3_status), ("unsat", "unsat"))

    def test_mutants_change_what_the_processor_does(self):
        """The controls are real bugs: three of them, run natively, give wrong bytes."""
        codes = [lz77_synth.variant(*MUTANTS[n][:3]).code_bytes for n in (
            "wrong step table entry", "wrong shuffle control byte", "byte loop does not advance its source")]
        out = child("""
import sys, json
from pare_x86_codec_opt import native as N
blob = sys.stdin.buffer.read(); n = len(blob) // 3
print(json.dumps([len(N.check_copy_grid(blob[i*n:(i+1)*n], d, l)["failures"])
                  for i, (d, l) in enumerate((([3], [64, 100]), ([5], [64]), ([3], [9])))]))
""", b"".join(codes))
        self.assertTrue(all(count > 0 for count in out), out)

    def test_a_32_bit_loop_counter_passes_every_tested_length_and_fails_the_induction(self):
        """Wrong only from 4 GiB on.  No bounded length can see it; the invariant can."""
        bad = lz77_synth.variant("lz77_copy_avx2", [
            ("    add     rcx, 32\n    cmp     rcx, r10\n    jb      .Lfloop",
             "    add     ecx, 32\n    nop\n    cmp     rcx, r10\n    jb      .Lfloop")])
        ok = smt_verify.verify_lz77_kernel(bad, inductive=False, dists=(32, 64, 100), lens=(32, 64, 100, 257))
        self.assertTrue(ok.verified)
        out = smt_verify.decide(smt_verify.build_queries([("inductive", bad, None, ())], 2), stop_early=False)
        self.assertFalse(out["proved"])
        self.assertTrue(any("invariant" in name or "measure" in name for name in out["failed"]), out["failed"])

    def test_wrong_invariant_or_missing_cut_point_proves_nothing(self):
        labels = dict(AVX2.label_offsets)
        labels[".Lfloop"] = labels[".Lpair"]                  # the far loop is no longer cut
        shifted = lz77_synth.CodecKernel(**{**AVX2.__dict__, "label_offsets": labels})
        prog = smt_verify.Program(shifted.code_bytes, shifted.text_end)
        with self.assertRaisesRegex(Reject, "cut-point"):
            smt_verify.Context(shifted, prog, None, "far")

    def test_solvers_fail_closed(self):
        x = z.BitVec("x", 8)
        out = smt_verify.decide([("sat", x == 3), ("unsat", z.And(x == 3, x == 4))], stop_early=False)
        self.assertFalse(out["proved"])
        self.assertEqual(out["failed"], {"sat": ("sat", "sat")})
        with self.assertRaises(Reject):
            smt_verify.decide([("garbage", "(set-logic QF_BV)(assert (bvfoo))")])


# ---------------------------------------------------------------------------
# The IR rewriter, end to end
# ---------------------------------------------------------------------------

EXTRA = e2e.PRELUDE + """
static REF: [u32; 256] = table_reflected(0xEDB8_8320);
static mut LIVE: [u32; 256] = table_reflected(0xEDB8_8320);
#[no_mangle]
pub unsafe extern "C" fn stops_early(dst: *mut u8, src: *const u8, n: usize) -> usize {
    for i in 0..n { let b = *src.add(i); if b == 0 { return i; } *dst.add(i) = b; }
    n
}
#[no_mangle]
pub unsafe extern "C" fn every_other(dst: *mut u8, src: *const u8, n: usize) {
    for i in 0..n { *dst.add(2 * i) = *src.add(2 * i); }
}
#[no_mangle]
pub unsafe extern "C" fn backwards(dst: *mut u8, src: *const u8, n: usize) {
    let mut i = n;
    while i != 0 { i -= 1; *dst.add(i) = *src.add(i); }
}
#[no_mangle]
pub unsafe extern "C" fn mutable_table(dst: *mut u8, src: *const u8, n: usize, mut crc: u32) -> u32 {
    let t = &*core::ptr::addr_of!(LIVE);
    for i in 0..n { let b = *src.add(i); *dst.add(i) = b; crc = t[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8); }
    crc
}
#[no_mangle]
pub unsafe extern "C" fn poke(i: usize, v: u32) { (*core::ptr::addr_of_mut!(LIVE))[i & 255] = v; }
#[no_mangle]
pub unsafe extern "C" fn crc_decides(dst: *mut u8, src: *const u8, n: usize, mut crc: u32) -> u32 {
    for i in 0..n {
        let b = *src.add(i);
        *dst.add(i) = b;
        crc = REF[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
        if crc == 0x1234_5678 { break; }
    }
    crc
}
#[no_mangle]
pub unsafe extern "C" fn crc_is_stored(dst: *mut u8, src: *const u8, n: usize, mut crc: u32) -> u32 {
    for i in 0..n {
        let b = *src.add(i);
        crc = REF[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
        *dst.add(i) = b ^ (crc as u8);
    }
    crc
}
#[no_mangle]
pub unsafe extern "C" fn not_a_crc(dst: *mut u8, src: *const u8, n: usize, mut crc: u32) -> u32 {
    for i in 0..n {
        let b = *src.add(i);
        *dst.add(i) = b;
        crc = REF[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 7);
    }
    crc
}
"""


def function_text(text: str, name: str) -> re.Match:
    m = re.search(r"^define [^\n]*@" + re.escape(name) + r"\([^\n]*\{\n.*?^\}", text, re.M | re.S)
    assert m, name
    return m


def edit_function(text: str, name: str, pattern: str, replacement: str, count: int = 1) -> str:
    m = function_text(text, name)
    body, n = re.subn(pattern, replacement, m[0], count=0 if count < 0 else count, flags=re.M)
    assert n >= 1, (name, pattern)
    return text[:m.start()] + body + text[m.end():]


class Rewriter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = WORK / "rewriter"
        shutil.rmtree(cls.dir, ignore_errors=True)
        cls.built = e2e.build(shapes.SHAPES, cls.dir / "main")
        cls.text = cls.built.ir.read_text()

    def sites(self, text, **kw):
        new, sites, kernels, rejected = ir_rewrite.rewrite(text, **kw)
        return {s["function"]: s for s in sites}, kernels, rejected, new

    def test_sites_found_in_rustc_output(self):
        by = {s["function"]: s for s in self.built.sites}
        self.assertEqual({n: by[n]["family"] for n in by}, {
            "a_ptr": "A", "a_two": "A", "a_down": "A", "a_windows": "A",
            "b1_ref": "B1", "b1_c32": "B1", "b1_norm": "B1", "b2_ref": "B2'", "b2_norm": "B2'"})
        self.assertNotIn("a_checked", by)                    # its bounds checks leave a second exit
        self.assertEqual(by["b1_c32"]["poly"], "0x82f63b78")  # read off the table, not written here
        self.assertEqual(by["b1_norm"]["reflected"], False)
        self.assertIn(lz77_synth.SYMBOL_AVX2, self.built.kernels)

    def test_rewritten_module_passes_the_llvm_verifier(self):
        self.assertTrue((self.dir / "main" / "shapes.co.o").stat().st_size > 0)
        text = self.built.rewritten_ir.read_text()
        self.assertEqual(text.count("declare hidden void @__pare_co_lz77_copy("), 1)
        self.assertEqual(text.count("declare void @llvm.memset.p0.i64("), 1)   # not declared twice

    def test_native_equivalence_with_the_original_ir(self):
        out = child(f"""
import json
from pare_x86_codec_opt import shapes
pair = shapes.Pair({str(self.built.original)!r}, {str(self.built.rewritten)!r})
lens = list(range(0, 80)) + [95, 96, 97, 127, 128, 129, 255, 256, 257, 1000, 4096]
dists = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 63, 64, 65, 127, 128, 129, 200]
shapes.exercise(pair, lens, dists)
print(json.dumps([pair.checks, pair.failures[:5]]))
""")
        self.assertEqual(out[1], [])
        self.assertGreater(out[0], 30000)

    def test_guard_is_cheap_and_falls_back(self):
        """One guard block; the original loop is still there and is the other branch target."""
        text = self.built.rewritten_ir.read_text()
        body = function_text(text, "a_ptr")[0]
        guard = body[body.index("co.") :]
        self.assertRegex(body, r"icmp uge i64 %co\.\d+\.v\d+, 32")
        self.assertRegex(body, r"icmp uge i64 %co\.\d+\.v\d+, 64")
        self.assertRegex(body, r"icmp ule i64 %co\.\d+\.v\d+, 4")
        self.assertRegex(body, r"icmp ult i64 %co\.\d+\.v\d+, %co\.\d+\.v\d+")        # src below dst
        self.assertRegex(body, r"br i1 %co\.\d+\.v\d+, label %co\.\d+\.check, label %bb2")
        self.assertRegex(body, r"br i1 %co\.\d+\.v\d+, label %co\.\d+\.fast, label %bb2")
        self.assertIn("tail call void @__pare_co_lz77_copy(", guard)     # no stack object here
        head = "define void @f(ptr %p) #0 {\n"
        plain = ir_rewrite.Function(head, "start:\n  ret void\n", {})
        local = ir_rewrite.Function(head, "start:\n  %x = alloca i8, align 1\n  ret void\n", {})
        byval = ir_rewrite.Function(head.replace("ptr %p", "ptr byval([8 x i8]) %p"),
                                    "start:\n  ret void\n", {})
        self.assertEqual((plain.tail, local.tail, byval.tail), ("tail ", "", ""))

    def test_sse_function_gets_the_sse_kernel(self):
        built = e2e.build(shapes.SHAPES, self.dir / "sse", flags=(
            "-C", "target-feature=+ssse3,+sse4.1,+pclmulqdq"))
        self.assertIn(lz77_synth.SYMBOL_SSE, built.kernels)
        self.assertNotIn(lz77_synth.SYMBOL_AVX2, built.kernels)
        self.assertTrue(all(sym.endswith("_64") for sym in built.kernels if "crc32" in sym))
        out = child(f"""
import json
from pare_x86_codec_opt import shapes
pair = shapes.Pair({str(built.original)!r}, {str(built.rewritten)!r})
shapes.exercise(pair, list(range(0, 70)) + [255, 256, 257, 1000], [1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 100])
print(json.dumps([pair.checks, pair.failures[:5]]))
""")
        self.assertEqual(out[1], [])

    def test_baseline_function_is_left_alone(self):
        ll = e2e.rust_ir(shapes.SHAPES, self.dir / "base", "shapes", flags=())
        by, kernels, rejected, new = self.sites(ll.read_text(), prove=False)
        self.assertEqual((by, kernels), ({}, {}))
        self.assertEqual(new, ll.read_text())

    def test_feature_closure(self):
        on = features.enabled
        self.assertIn("ssse3", on("+avx2"))
        self.assertNotIn("avx2", on("+avx2,-avx"))
        self.assertNotIn("avx2", on("+avx2,-sse4.1"))
        self.assertNotIn("vpclmulqdq", on("+vpclmulqdq,+avx2,-pclmul"))
        self.assertEqual(on("+avx2,-avx2"), set())
        text = self.text.replace('"target-features"="', '"target-features"="-avx,', 1)
        text = re.sub(r'"target-features"="', '"target-features"="-avx,', text)
        by, kernels, _, _ = self.sites(text, prove=False)
        self.assertNotIn(lz77_synth.SYMBOL_AVX2, kernels)
        self.assertFalse(any("_128" in sym for sym in kernels))

    # -- traps: each must leave the function untouched ------------------------
    def refused(self, text: str, name: str):
        by, _, rejected, _ = self.sites(text, prove=True)
        self.assertNotIn(name, by, rejected)
        return rejected

    def test_trap_wrong_stride(self):
        text = edit_function(self.text, "a_two",
                             r"(getelementptr inbounds nuw i8, ptr %src\.sroa\.0\.05, i64) 8$", r"\1 16")
        self.refused(text, "a_two")

    def test_trap_volatile_and_atomic(self):
        self.refused(edit_function(self.text, "a_two", r"= load i8, ptr %_9\.3,", "= load volatile i8, ptr %_9.3,"), "a_two")
        self.refused(edit_function(self.text, "a_two", r"store i8 %_8\.3, ptr %_10\.2, align 1",
                                   "store atomic i8 %_8.3, ptr %_10.2 seq_cst, align 1"), "a_two")

    def test_trap_mutable_weak_or_offset_table(self):
        for old, new in ((r"3REF = internal unnamed_addr constant", "3REF = internal unnamed_addr global"),
                         (r"3REF = internal unnamed_addr constant", "3REF = weak_odr unnamed_addr constant"),
                         (r"3REF = internal unnamed_addr constant", "3REF = unnamed_addr constant")):
            text, n = re.subn(old, new, self.text)
            self.assertEqual(n, 1)
            self.refused(text, "b1_ref")
        ref = re.search(r"(@[-\w$.]*3REF) = ", self.text)[1]
        text = edit_function(self.text, "b1_ref", r"ptr " + re.escape(ref) + r", i64 %_16$",
                             f"ptr getelementptr (i8, ptr {ref}, i64 4), i64 %_16")
        self.refused(text, "b1_ref")
        tables = ir_rewrite.crc_tables(self.text)
        self.assertEqual(sorted((t.poly, t.reflected) for t in tables.values()),
                         [(0x04C11DB7, False), (0x82F63B78, True), (0xEDB88320, True)])
        flipped = re.sub(r'(3REF = internal unnamed_addr constant \[1024 x i8\] c"\\00\\00\\00\\00)\\96',
                         r"\1\\97", self.text)
        self.assertNotEqual(flipped, self.text)
        self.assertEqual(len(ir_rewrite.crc_tables(flipped)), 2)          # one wrong entry: not a table

    def test_trap_write_between_fill_and_loop(self):
        text = edit_function(self.text, "b2_ref",
                             r"(  tail call void @llvm\.memset\.p0\.i64\(ptr align 1 %out, i8 %val, i64 %n, i1 false\)\n)",
                             r"\1  store i8 0, ptr %out, align 1\n")
        rejected = self.refused(text, "b2_ref")
        self.assertIn("memory may be written between the fill and the loop", rejected)

    def test_trap_fill_of_another_byte_or_too_short(self):
        other = edit_function(self.text, "b2_ref", r"memset\.p0\.i64\(ptr align 1 %out, i8 %val,",
                              "memset.p0.i64(ptr align 1 %out, i8 7,")
        self.refused(other, "b2_ref")
        # A shorter fill is a run-time matter: the guard compares the lengths.
        body = function_text(self.built.rewritten_ir.read_text(), "b2_ref")[0]
        self.assertRegex(body, r"icmp ule i64 %co\.\d+\.v\d+, %n")

    def test_trap_attributes(self):
        group = re.search(r"@a_two\([^\n]*\) unnamed_addr #(\d+)", self.text)[1]
        for word in ("noimplicitfloat", "sanitize_address", "naked"):
            text = self.text.replace(f"attributes #{group} = {{ ", f"attributes #{group} = {{ {word} ", 1)
            self.assertNotEqual(text, self.text)
            self.refused(text, "a_two")
        self.assertEqual(self.sites(self.text.replace("x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"),
                                    prove=False)[0], {})
        self.assertEqual(self.sites(self.text.replace('"e-m:e-', '"E-m:e-', 1), prove=False)[0], {})

    def test_traps_from_rust(self):
        """Early exit, stride two, backwards, a table that can change, an accumulator that
        steers the loop or reaches the output, and a step that is not a CRC."""
        built = e2e.build(EXTRA, self.dir / "extra", name="extra")
        names = {s["function"] for s in built.sites}
        self.assertEqual(names & {"stops_early", "every_other", "backwards", "mutable_table",
                                  "crc_decides", "crc_is_stored", "not_a_crc"}, set(), built.rejected)

    def test_mutable_table_really_changes_the_answer(self):
        """Why the table must be constant: after `poke` the original loop follows the new table."""
        built = e2e.build(EXTRA, self.dir / "extra2", name="extra")
        out = child(f"""
import ctypes, json
res = []
for path in ({str(built.original)!r}, {str(built.rewritten)!r}):
    lib = ctypes.CDLL(path)
    lib.mutable_table.restype = ctypes.c_uint32
    lib.mutable_table.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    src = ctypes.create_string_buffer(bytes(range(200)), 200); dst = ctypes.create_string_buffer(200)
    a = lib.mutable_table(dst, src, 200, 1)
    for i in range(256):
        lib.poke(ctypes.c_uint64(i), ctypes.c_uint32(0x9E3779B9 * (i + 1) & 0xFFFFFFFF))
    res.append([a, lib.mutable_table(dst, src, 200, 1)])
print(json.dumps(res))
""")
        self.assertEqual(out[0], out[1])
        self.assertNotEqual(out[0][0], out[0][1])

    def test_idempotent_and_refuses_its_own_output(self):
        again = ir_rewrite.rewrite(self.built.rewritten_ir.read_text(), prove=False)
        self.assertEqual(again[1], [])

    def test_an_unproved_site_is_not_applied(self):
        real = ir_rewrite.holds
        ir_rewrite.holds = lambda claim, budget_ms=2000: True      # the hint says yes to everything
        try:
            text = edit_function(self.text, "a_two",
                                 r"(getelementptr inbounds nuw i8, ptr %src\.sroa\.0\.05, i64) 8$", r"\1 16")
            by, _, rejected, _ = self.sites(text, prove=True)
        finally:
            ir_rewrite.holds = real
        self.assertNotIn("a_two", by)
        self.assertIn("proof obligation not unsat in both solvers", rejected)


# ---------------------------------------------------------------------------
# Certification
# ---------------------------------------------------------------------------


@unittest.skipUnless(antt_cert.available(), "no AnTT checker or x86 model on this machine")
class Certification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = WORK / "certify"
        shutil.rmtree(cls.dir, ignore_errors=True)
        cls.dir.mkdir(parents=True)
        cls.env = dict(PARE_CACHE=str(cls.dir / "cache"), PARE_CODEC_OPT_KEY=str(cls.dir / "key"))
        cls.old = {k: os.environ.get(k) for k in cls.env}
        os.environ.update(cls.env)

    @classmethod
    def tearDownClass(cls):
        for k, v in cls.old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_1_antt_states_decoding_and_refuses_what_is_not_proved(self):
        for k in (AVX2, SSE):
            r = antt_cert.certify_decode(k, workdir=self.dir / ("antt-" + k.family))
            self.assertTrue(r.passed and r.axioms == "none", r.detail)
            self.assertEqual(r.statements, len(set(antt_cert.instructions(k))))
        text, _ = antt_cert.module_text(AVX2)
        self.assertNotIn("axiom", text)
        self.assertEqual(text.count("decodeBytes (baseline"), len(set(antt_cert.instructions(AVX2))))
        real = antt_cert.instructions
        try:                                           # an instruction cut short does not decode
            antt_cert.instructions = lambda k: [real(k)[0][:-1]] + real(k)[1:]
            self.assertFalse(antt_cert.certify_decode(AVX2, workdir=self.dir / "antt-cut").passed)
        finally:
            antt_cert.instructions = real
        real_text = antt_cert.module_text
        try:                                           # an axiom is not a proof
            def with_axiom(k):
                text, n = real_text(k)
                text = text.replace("seen : {A", "axiom pub cheat : (i : Instr) × (decodeBytes (baseline "
                                    "Mode.long64 []) [ 0x0F # 8 ] ≡ some i)\n\nseen : {A")
                return text.replace("all = seen ", "all = seen cheat (seen ", 1).rstrip() + ")\n", n
            antt_cert.module_text = with_axiom
            self.assertFalse(antt_cert.certify_decode(AVX2, workdir=self.dir / "antt-axiom").passed)
        finally:
            antt_cert.module_text = real_text

    def test_2_certify_runs_everything_then_hits_the_cache(self):
        for variant in ("avx2", "ssse3"):
            cold = proof.certify(proof.CopySpec(variant))
            self.assertFalse(cold["cache_hit"])
            self.assertEqual((cold["machine"]["bitwuzla"], cold["machine"]["z3"]), ("unsat", "unsat"))
            self.assertEqual(cold["machine"]["method"], "bounded+inductive")
            self.assertGreater(cold["machine"]["queries"], 5000)
            self.assertEqual(cold["antt"]["axioms"], "none")
            warm = proof.certify(proof.CopySpec(variant))
            self.assertTrue(warm["cache_hit"])
            self.assertEqual(warm["machine"], cold["machine"])

    def test_3_a_planted_or_edited_cache_entry_is_refused(self):
        info = proof.certify(proof.CopySpec("avx2"))
        path = next((self.dir / "cache" / "codec_opt").glob(f"{info['sha256']}-*.json"))
        saved = path.read_bytes()
        try:
            record = json.loads(saved)
            record["info"]["machine"]["queries"] += 1
            path.write_text(json.dumps(record, sort_keys=True))
            with self.assertRaisesRegex(ValueError, "invalid codec proof cache"):
                proof.certify(proof.CopySpec("avx2"))
            record = json.loads(saved)
            record["mac"] = "0" * 64                    # what someone without the key can write
            path.write_text(json.dumps(record, sort_keys=True))
            with self.assertRaisesRegex(ValueError, "invalid codec proof cache"):
                proof.certify(proof.CopySpec("avx2"))
        finally:
            path.write_bytes(saved)

    def test_4_certificate_is_about_these_bytes(self):
        self.assertEqual(proof.attestation(AVX2)["axioms"], "none")
        mutant = lz77_synth.variant(*MUTANTS["missing vzeroupper"][:3])
        with self.assertRaisesRegex(ValueError, "not about this kernel"):
            proof.attestation(mutant)
        with self.assertRaises(ValueError):
            proof._verify_decoded(AVX2.symbol, mutant.code_bytes)

    def test_5_embed_and_audit_of_a_linked_binary(self):
        obj = proof.embed({AVX2.symbol: proof.CopySpec("avx2"), SSE.symbol: SSE}, self.dir / "kernels.o")
        main = self.dir / "main.c"
        main.write_text("void __pare_co_lz77_copy(unsigned char*, unsigned long, unsigned long);\n"
                        "void __pare_co_lz77_copy_sse2(unsigned char*, unsigned long, unsigned long);\n"
                        "int main(void){unsigned char b[64]={1,2,3};__pare_co_lz77_copy(b+3,3,40);"
                        "__pare_co_lz77_copy_sse2(b+3,3,40);return b[42]!=1;}\n")
        binary = self.dir / "main"
        subprocess.run(["cc", "-O1", "-o", str(binary), str(main), str(obj)], check=True)
        self.assertEqual(subprocess.run([str(binary)]).returncode, 0)
        found = list(proof.linked(binary))
        self.assertEqual({f["symbol"] for f in found}, {AVX2.symbol, SSE.symbol})
        self.assertTrue(all(f["proof"]["machine"]["z3"] == "unsat" for f in found))
        data = bytearray(binary.read_bytes())
        at = bytes(data).index(AVX2.code_bytes)
        data[at + 0x13] ^= 1
        (self.dir / "patched").write_bytes(bytes(data))
        with self.assertRaisesRegex(ValueError, "unexpected linked codec kernel bytes"):
            list(proof.linked(self.dir / "patched"))
        with self.assertRaises(ValueError):
            proof.embed({AVX2.symbol: SSE}, self.dir / "bad.o")

    def test_6_crc_specs_go_to_their_own_prover(self):
        spec = proof.normalize_spec("__pare_ms_crc32_norm_04c11db7_128")
        self.assertEqual((spec.poly, spec.reflected, spec.width), (0x04C11DB7, False, 128))
        self.assertEqual(proof.synth(spec).symbol, spec.symbol)
        with self.assertRaises(ValueError):
            proof.normalize_spec("__pare_co_something_else")


class Hygiene(unittest.TestCase):
    def test_sweep_stays_in_the_training_split(self):
        for bad in ("/home/micah/work/pare-ood/val_targets/x.ll", "/home/micah/work/pare-ood/val16_harvest/a/b.ll",
                    "/home/micah/work/pare-ood/sealed_test/a.ll", "/home/micah/work/pare-ood/sealed_test_v2/a.ll",
                    "/home/micah/work/pare-ood/pare/x.ll", "/tmp/x.ll"):
            with self.assertRaises(PermissionError):
                census.train_only(Path(bad))
        self.assertEqual({p.name for p in census.HARVESTS}, {"train25_harvest", "train50_extra_harvest"})

    def test_nothing_is_keyed_on_a_crate_a_function_or_a_polynomial(self):
        package = TOOLS / "pare_x86_codec_opt"
        crates = ("yazi", "fdeflate", "snappy", "zune", "miniz", "flate2", "bzip2", "libbz2", "exrs",
                  "lz4", "calamine", "webp", "png", "gif")
        for name in ("ir_rewrite.py", "lz77_synth.py", "proof.py", "smt_verify.py"):
            source = (package / name).read_text().lower()
            self.assertFalse([c for c in crates if c in source], name)
            self.assertFalse(re.search(r"edb88320|04c11db7|4c11db7|82f63b78|1edc6f41", source), name)
        banned = "shoot" + "out"
        for path in list(package.glob("*.py")) + [Path(__file__)]:
            self.assertNotIn(banned, path.read_text().lower(), path.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
