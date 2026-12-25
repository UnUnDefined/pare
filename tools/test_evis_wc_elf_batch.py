#!/usr/bin/env python3
"""Wall-Clock Track 3: In-process ELF64 `.o` extractor, RIP-relative `.rodata*` relocator, and IR pruning tests.

    python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_wc_elf_batch.py
"""
import json
import os
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from pare_opt_x86_ext import (  # noqa: E402
    coldexit_proofs,
    dynout_proofs,
    elf_extract,
    fission_proofs,
    kernels,
    machine,
    proofs,
    reduce_proofs,
    turns,
    walker_proofs,
)
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv  # noqa: E402

IR_HEAD = (
    'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\n'
    'target triple = "x86_64-unknown-linux-gnu"\n'
)


def _symbolic_outputs(code, name, n_streams=2):
    ptrs = z.BitVecs(" ".join(["numbers", *(f"stream{i}" for i in range(n_streams))]), 64)
    areas = [machine.I.Region("numbers", ptrs[0], 64, word=8)]
    for i in range(n_streams):
        areas.append(machine.I.Region(f"stream{i}", ptrs[1 + i], 64, word=1, writable=(i == n_streams - 1)))
    proof = machine.I.Bounded(machine.I.Program(code), name, dict(zip(proofs.ARGS, ptrs)), areas)
    proof.start.env.regions["stack"] = machine.I.Region(
        "stack", proof.entry[machine.X.RSP] - bv(1016), 1016, writable=True, align=16, unset=lambda d: True
    )
    out = []
    for st in proof.paths():
        writes = sorted((at, st.env.read(at[0], at[1], 1).sexpr()) for at in st.env.written if at[0] != "stack")
        out.append((z.simplify(st.gpr[machine.X.RAX]).sexpr(), writes))
    return out


def _multi_const_ir(fn_name, seed=1, ret_i32=False):
    """AVX2 block touching .rodata.cst32, .rodata.cst16, .rodata.cst8, .rodata.cst4, plus shared constant reuse."""
    c32 = ", ".join(f"i32 {0x10203040 + seed * 17 + i * 0x01010101}" for i in range(8))
    c16 = ", ".join(f"i32 {0x05060708 + seed * 31 + i * 0x00100100}" for i in range(4))
    c_f64 = "0x3FF3C0CA4283DE1B"  # non-zero double constant -> .rodata.cst8
    c_f32 = "0x40490FDB00000000"  # pi -> .rodata.cst4
    ret_ty = "i32" if ret_i32 else "void"
    ret_stmt = "  ret i32 0" if ret_i32 else "  ret void"
    return (
        f'define {ret_ty} @{fn_name}(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" "target-features"="+avx2,+fma" {{\n'
        f"  %v = load <8 x i32>, ptr %1, align 1\n"
        f"  %a = add <8 x i32> %v, <{c32}>\n"
        f"  %b = xor <8 x i32> %a, <{c32}>\n"  # shared 32B constant
        f"  %lo = shufflevector <8 x i32> %b, <8 x i32> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n"
        f"  %lo2 = add <4 x i32> %lo, <{c16}>\n"
        f"  %lo3 = shufflevector <4 x i32> %lo2, <4 x i32> poison, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 0, i32 1, i32 2, i32 3>\n"
        f"  %c = xor <8 x i32> %b, %lo3\n"
        f"  store <8 x i32> %c, ptr %2, align 1\n"
        f"  %p8 = getelementptr i8, ptr %1, i64 32\n"
        f"  %d = load double, ptr %p8, align 1\n"
        f"  %d2 = fadd double %d, {c_f64}\n"
        f"  %o8 = getelementptr i8, ptr %2, i64 32\n"
        f"  store double %d2, ptr %o8, align 1\n"
        f"  %p4 = getelementptr i8, ptr %1, i64 40\n"
        f"  %f = load float, ptr %p4, align 1\n"
        f"  %f2 = fmul float %f, {c_f32}\n"
        f"  %o4 = getelementptr i8, ptr %2, i64 40\n"
        f"  store float %f2, ptr %o4, align 1\n"
        f"{ret_stmt}\n"
        f"}}\n"
    )


def _branching_const_ir(fn_name, seed=1):
    """Early-exit block with conditional branch + 32B and 16B constants (coldexit / walker shape)."""
    c32 = ", ".join(f"i32 {100 + seed * 13 + i * 7}" for i in range(8))
    return (
        f'define i32 @{fn_name}(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" "target-features"="+avx2" {{\n'
        f"  %v = load <8 x i32>, ptr %1, align 1\n"
        f"  %eq = icmp eq <8 x i32> %v, zeroinitializer\n"
        f"  %m = bitcast <8 x i1> %eq to i8\n"
        f"  %any = icmp ne i8 %m, 0\n"
        f"  br i1 %any, label %leave, label %go\n"
        f"leave:\n"
        f"  ret i32 1\n"
        f"go:\n"
        f"  %s = add <8 x i32> %v, <{c32}>\n"
        f"  store <8 x i32> %s, ptr %2, align 1\n"
        f"  ret i32 0\n"
        f"}}\n"
    )


def _imm_after_disp_ir(fn_name):
    """Generates RIP-relative memory operand WITH trailing 1-byte immediate (r_addend = -5, e.g. vcmpps/vpblendd)."""
    c_f32 = ", ".join(f"float 0x{0x3FF00000 + i * 0x10000:08X}00000000" for i in range(8))
    return (
        f'define void @{fn_name}(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" "target-features"="+avx2" {{\n'
        f"  %v = load <8 x float>, ptr %1, align 1\n"
        f"  %cmp = fcmp olt <8 x float> %v, <{c_f32}>\n"
        f"  %sel = select <8 x i1> %cmp, <8 x float> %v, <8 x float> zeroinitializer\n"
        f"  store <8 x float> %sel, ptr %2, align 1\n"
        f"  ret void\n"
        f"}}\n"
    )


def _plain_no_const_ir(fn_name, ret_i32=False):
    ret_ty = "i32" if ret_i32 else "void"
    ret_stmt = "  ret i32 0" if ret_i32 else "  ret void"
    return (
        f'define {ret_ty} @{fn_name}(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" "target-features"="+avx2" {{\n'
        f"  %v = load <8 x i32>, ptr %1, align 1\n"
        f"  %s = add <8 x i32> %v, %v\n"
        f"  store <8 x i32> %s, ptr %2, align 1\n"
        f"{ret_stmt}\n"
        f"}}\n"
    )


def _compact_table_ir(fn_name):
    """PIC lookup-table unit using RIP-relative LEA into `.rodata` (triggers conservative fallback)."""
    tbl = ", ".join(f"i8 {(i * 37 + 11) & 0xFF}" for i in range(64))
    return (
        f"@evis.test.tbl = private unnamed_addr constant [64 x i8] [{tbl}], align 32\n"
        f'define i64 @{fn_name}(ptr %0, ptr %1, i64 %2) nounwind "target-cpu"="x86-64-v3" "target-features"="+avx2" {{\n'
        f"  %idx = and i64 %2, 63\n"
        f"  %p = getelementptr inbounds [64 x i8], ptr @evis.test.tbl, i64 0, i64 %idx\n"
        f"  %b = load i8, ptr %p, align 1\n"
        f"  store i8 %b, ptr %1, align 1\n"
        f"  %r = zext i8 %b to i64\n"
        f"  ret i64 %r\n"
        f"}}\n"
    )


def _fission_turn_ir(fn_name):
    """Fission-like turn with vpmulhrsw (llvm.x86.avx2.pmul.hr.sw / smin/smax) + constant."""
    c16 = ", ".join(f"i16 {1000 + i * 111}" for i in range(8))
    return (
        f'define void @{fn_name}(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" "target-features"="+avx2" {{\n'
        f"  %v0 = load <8 x i16>, ptr %1, align 1\n"
        f"  %v = freeze <8 x i16> %v0\n"
        f"  %a = add <8 x i16> %v, <{c16}>\n"
        f"  %s = xor <8 x i16> %a, <i16 1, i16 2, i16 3, i16 4, i16 5, i16 6, i16 7, i16 8>\n"
        f"  store <8 x i16> %s, ptr %2, align 1\n"
        f"  ret void\n"
        f"}}\n"
    )


def _enter_ir(fn_name, k=8):
    return f"define i64 @{fn_name}(ptr %0) nounwind {{\n  ret i64 {k}\n}}\n"


def _build_synthetic_elf64(text_bytes, rodata_bytes, relocs, *, rodata_name=".rodata.cst32", rodata_flags=0x12, rodata_align=32, rodata_relocs=()):
    """Build a minimal valid x86-64 ELF64 `.o` file in memory to unit-test tricky relocation & alignment edge cases."""
    shstr_parts = [b"\x00"]
    def add_str(pool, s):
        off = sum(len(x) for x in pool)
        pool.append(s.encode() + b"\x00")
        return off

    str_parts = [b"\x00"]
    # Sections:
    # 0: NULL
    # 1: .text.fn
    # 2: <rodata_name>
    # 3: .symtab
    # 4: .strtab
    # 5: .shstrtab
    # 6: .rela.text.fn (optional)
    # 7: .rela<rodata_name> (optional)
    sh_name_text = add_str(shstr_parts, ".text.fn")
    sh_name_ro = add_str(shstr_parts, rodata_name)
    sh_name_sym = add_str(shstr_parts, ".symtab")
    sh_name_str = add_str(shstr_parts, ".strtab")
    sh_name_shstr = add_str(shstr_parts, ".shstrtab")
    sh_name_rela = add_str(shstr_parts, ".rela.text.fn")
    sh_name_ro_rela = add_str(shstr_parts, ".rela" + rodata_name)

    sym_fn = add_str(str_parts, "fn")
    sym_cst = add_str(str_parts, ".LCPI0_0")
    sym_ext = add_str(str_parts, "ext_sym")

    # Symbols: 0=NULL, 1=.LCPI0_0 (LOCAL NOTYPE in sec 2), 2=fn (GLOBAL FUNC in sec 1), 3=ext_sym (GLOBAL UNDEF)
    syms = b"".join([
        struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0),
        struct.pack("<IBBHQQ", sym_cst, (0 << 4) | 0, 0, 2, 0, 0),
        struct.pack("<IBBHQQ", sym_fn, (1 << 4) | 2, 0, 1, 0, len(text_bytes)),
        struct.pack("<IBBHQQ", sym_ext, (1 << 4) | 0, 0, 0, 0, 0),
    ])
    rela_bytes = b"".join(struct.pack("<QQq", r_off, (r_sym << 32) | r_type, r_add) for r_off, r_sym, r_type, r_add in relocs)
    ro_rela_bytes = b"".join(struct.pack("<QQq", r_off, (r_sym << 32) | r_type, r_add) for r_off, r_sym, r_type, r_add in rodata_relocs)
    strtab = b"".join(str_parts)
    shstrtab = b"".join(shstr_parts)

    # Assemble body after 64B header
    cur = 64
    blobs = []
    def place(b):
        nonlocal cur
        off = cur
        blobs.append(b)
        cur += len(b)
        return off

    off_text = place(text_bytes)
    off_ro = place(rodata_bytes)
    off_sym = place(syms)
    off_str = place(strtab)
    off_shstr = place(shstrtab)
    off_rela = place(rela_bytes)
    off_ro_rela = place(ro_rela_bytes) if rodata_relocs else 0

    shdrs = [
        struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_text, 1, 0x6, 0, off_text, len(text_bytes), 0, 0, 16, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_ro, 1, rodata_flags, 0, off_ro, len(rodata_bytes), 0, 0, rodata_align, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_sym, 2, 0, 0, off_sym, len(syms), 4, 2, 8, 24),
        struct.pack("<IIQQQQIIQQ", sh_name_str, 3, 0, 0, off_str, len(strtab), 0, 0, 1, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_shstr, 3, 0, 0, off_shstr, len(shstrtab), 0, 0, 1, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_rela, 4, 0, 0, off_rela, len(rela_bytes), 3, 1, 8, 24),
    ]
    if rodata_relocs:
        shdrs.append(struct.pack("<IIQQQQIIQQ", sh_name_ro_rela, 4, 0, 0, off_ro_rela, len(ro_rela_bytes), 3, 2, 8, 24))

    e_shoff = cur
    e_shnum = len(shdrs)
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        1, 62, 1, 0, 0, e_shoff, 0, 64, 0, 0, 64, e_shnum, 5,
    )
    return ehdr + b"".join(blobs) + b"".join(shdrs)


class AllSixSubfamiliesBitExact(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        p = mock.patch.object(machine, "OUT", self.d / "out")
        p.start()
        self.addCleanup(p.stop)

    def _ab_compiled(self, compiled_fn, ll_path, names=None, expect_zero_ld=True):
        """Run `compiled_fn` under EVIS_ELF_EXTRACT=0 vs =1 (both PRUNE=0 and PRUNE=1) and assert 100% byte equality."""
        with mock.patch.dict(os.environ, {"EVIS_ELF_EXTRACT": "0"}):
            ref = compiled_fn(ll_path, names)

        seen_cmds = []
        orig_run = machine.run

        def spy_run(*cmd, **kw):
            seen_cmds.append(str(cmd[0]))
            return orig_run(*cmd, **kw)

        with mock.patch.dict(os.environ, {"EVIS_ELF_EXTRACT": "1", "EVIS_ELF_PRUNE_IR": "0"}):
            with mock.patch.object(machine, "run", side_effect=spy_run):
                fast_noprune = compiled_fn(ll_path, names)
        if expect_zero_ld:
            self.assertNotIn("ld", seen_cmds, f"unexpected ld fallback: {seen_cmds}")
            self.assertNotIn("objcopy", seen_cmds, f"unexpected objcopy fallback: {seen_cmds}")

        seen_cmds.clear()
        with mock.patch.dict(os.environ, {"EVIS_ELF_EXTRACT": "1", "EVIS_ELF_PRUNE_IR": "1"}):
            with mock.patch.object(machine, "run", side_effect=spy_run):
                fast_prune = compiled_fn(ll_path, names)
        if expect_zero_ld:
            self.assertNotIn("ld", seen_cmds, f"unexpected ld fallback: {seen_cmds}")
            self.assertNotIn("objcopy", seen_cmds, f"unexpected objcopy fallback: {seen_cmds}")

        self.assertEqual(fast_noprune, ref)
        self.assertEqual(fast_prune, ref)
        return ref

    def test_vec_subfamily_bit_exact_and_zero_ld(self):
        ll = self.d / "vec.ll"
        ll.write_text(
            IR_HEAD
            + _multi_const_ir("pare_ext_mc_8", seed=1)
            + _imm_after_disp_ir("pare_ext_imm_8")
            + _plain_no_const_ir("pare_ext_plain_8")
            + _enter_ir("pare_enter_mc_8", 8)
            + _enter_ir("pare_page_mc_8", 0)
        )
        codes = self._ab_compiled(machine.compiled, ll)
        self.assertEqual(sorted(codes), ["pare_ext_imm_8", "pare_ext_mc_8", "pare_ext_plain_8"])
        # Subset call with pruning
        sub = self._ab_compiled(machine.compiled, ll, names=["pare_ext_imm_8"])
        self.assertEqual(sub["pare_ext_imm_8"], codes["pare_ext_imm_8"])

    def test_reduce_subfamily_bit_exact_and_zero_ld(self):
        ll = self.d / "reduce.ll"
        ll.write_text(
            IR_HEAD
            + _multi_const_ir("pare_ext_red_8", seed=2)
            + _multi_const_ir("pare_fold_red_8", seed=3)
            + _plain_no_const_ir("pare_ext_red_plain_8")
            + _enter_ir("pare_enter_red_8", 16)
        )
        codes = self._ab_compiled(reduce_proofs.compiled, ll)
        self.assertEqual(sorted(codes), ["pare_ext_red_8", "pare_ext_red_plain_8", "pare_fold_red_8"])

    def test_coldexit_subfamily_bit_exact_and_zero_ld(self):
        ll = self.d / "coldexit.ll"
        ll.write_text(
            IR_HEAD
            + _branching_const_ir("pare_coldexit_deadbeef_8", seed=4)
            + _branching_const_ir("pare_coldexit_cafebabe_16", seed=5)
            + _enter_ir("pare_coldexit_enter_deadbeef_8", 8)
            + _enter_ir("pare_coldexit_page_deadbeef_8", 0)
        )
        codes = self._ab_compiled(coldexit_proofs.compiled, ll)
        self.assertEqual(sorted(codes), ["pare_coldexit_cafebabe_16", "pare_coldexit_deadbeef_8"])

    def test_dynout_subfamily_pic_and_lea_table_fallback(self):
        ll_pure = self.d / "dynout_pure.ll"
        ll_pure.write_text(
            IR_HEAD
            + _multi_const_ir("pare_dynout_expand_a_8", seed=6, ret_i32=True)
            + _branching_const_ir("pare_dynout_front_a_8", seed=7)
            + _enter_ir("pare_enter_dyn_a", 8)
        )
        codes_pure = self._ab_compiled(dynout_proofs.compiled, ll_pure, expect_zero_ld=True)
        self.assertEqual(sorted(codes_pure), ["pare_dynout_expand_a_8", "pare_dynout_front_a_8"])

        # With a lookup-table unit using RIP-relative LEA into .rodata -> falls back transparently and stays bit-exact!
        ll_tbl = self.d / "dynout_tbl.ll"
        ll_tbl.write_text(
            IR_HEAD
            + _multi_const_ir("pare_dynout_expand_b_8", seed=8, ret_i32=True)
            + _compact_table_ir("pare_dynout_compact_1_0_avx2")
            + _enter_ir("pare_enter_dyn_b", 8)
        )
        codes_tbl = self._ab_compiled(dynout_proofs.compiled, ll_tbl, expect_zero_ld=False)
        self.assertEqual(sorted(codes_tbl), ["pare_dynout_compact_1_0_avx2", "pare_dynout_expand_b_8"])

    def test_walker_subfamily_pic_mixed_blocks_folds_units_and_ir_only(self):
        ll = self.d / "walker.ll"
        ll.write_text(
            IR_HEAD
            + _branching_const_ir("pare_walker_abcd1234_8", seed=9)
            + _multi_const_ir("pare_walker_fold_abcd1234_8", seed=10)
            + _enter_ir("pare_walker_enter_abcd1234_8", 8)
            + _enter_ir("pare_walker_page_abcd1234_8", 0)
            + _enter_ir("pare_walker_done_abcd1234_8_0", 0)
        )
        codes = self._ab_compiled(walker_proofs.compiled, ll, expect_zero_ld=True)
        self.assertEqual(sorted(codes), ["pare_walker_abcd1234_8", "pare_walker_fold_abcd1234_8"])

        # Also test walker bundle WITH a compact LEA unit
        ll2 = self.d / "walker_tbl.ll"
        ll2.write_text(ll.read_text() + _compact_table_ir("pare_walker_compact_1_0_avx2"))
        codes2 = self._ab_compiled(walker_proofs.compiled, ll2, expect_zero_ld=False)
        self.assertEqual(
            sorted(codes2),
            ["pare_walker_abcd1234_8", "pare_walker_compact_1_0_avx2", "pare_walker_fold_abcd1234_8"],
        )

    def test_fission_subfamily_bit_exact_and_zero_ld(self):
        ll = self.d / "fission.ll"
        ll.write_text(
            IR_HEAD
            + _fission_turn_ir("pare_fission_a1b2c3d4_turn")
            + _branching_const_ir("pare_fission_a1b2c3d4_enter", seed=11)
        )
        codes = self._ab_compiled(fission_proofs.compiled, ll, expect_zero_ld=True)
        self.assertEqual(sorted(codes), ["pare_fission_a1b2c3d4_enter", "pare_fission_a1b2c3d4_turn"])


class RelocationAndFallbackSoundness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)

    def _compile_and_compare(self, ir_text, fn_names, pic=False):
        ll = self.d / "case.ll"
        ll.write_text(IR_HEAD + ir_text)
        st = {}
        ref = elf_extract.compile_ll_to_blocks(
            ll, fn_names, llvm_dir=kernels.LLVM, run_cmd=machine.run,
            strip_fn=machine.strip_unreferenced_rodata, pic=pic, use_elf=False, prune_ir=False,
        )
        got = elf_extract.compile_ll_to_blocks(
            ll, fn_names, llvm_dir=kernels.LLVM, run_cmd=machine.run,
            strip_fn=machine.strip_unreferenced_rodata, pic=pic, use_elf=True, prune_ir=True, stats=st,
        )
        self.assertEqual(got, ref)
        return got, st

    def test_r_addend_minus5_immediate_after_disp32(self):
        """vcmpps with RIP-relative operand has a 1-byte imm8 after disp32, emitting r_addend = -5."""
        got, st = self._compile_and_compare(_imm_after_disp_ir("pare_ext_vcmp_8"), ["pare_ext_vcmp_8"], pic=False)
        self.assertEqual(st.get("extracted"), 1)
        self.assertEqual(st.get("fallback"), 0)
        # Verify at least one instruction has a RIP-relative load with an immediate operand
        insns = list(iced.Decoder(64, got["pare_ext_vcmp_8"], ip=0))
        self.assertTrue(any(i.is_ip_rel_memory_operand for i in insns))

    def test_external_call_falls_back_cleanly(self):
        ir = (
            "declare void @ext_helper(ptr)\n"
            'define void @pare_ext_call_8(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" {\n'
            "  call void @ext_helper(ptr %1)\n"
            "  ret void\n"
            "}\n"
        )
        _, st = self._compile_and_compare(ir, ["pare_ext_call_8"], pic=False)
        self.assertEqual(st.get("extracted"), 0)
        self.assertEqual(st.get("fallback"), 1)

    def test_tail_call_external_falls_back_cleanly(self):
        ir = (
            "declare void @ext_tail(ptr)\n"
            'define void @pare_ext_tail_8(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" {\n'
            "  tail call void @ext_tail(ptr %1)\n"
            "  ret void\n"
            "}\n"
        )
        _, st = self._compile_and_compare(ir, ["pare_ext_tail_8"], pic=False)
        self.assertEqual(st.get("extracted"), 0)
        self.assertEqual(st.get("fallback"), 1)

    def test_mutable_data_write_falls_back_cleanly(self):
        # 1. Real LLVM IR writing to a `.data` global: Elf64Object.extract_function must reject it (returns None).
        ir = (
            "@g_counter = global i32 42, align 4\n"
            'define void @pare_ext_mut_8(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" {\n'
            "  %v = load i32, ptr %1, align 4\n"
            "  store i32 %v, ptr @g_counter, align 4\n"
            "  ret void\n"
            "}\n"
        )
        ll = self.d / "mut.ll"
        ll.write_text(IR_HEAD + ir)
        machine.run(kernels.LLVM / "opt", "-passes=default<O3>", ll, "-o", self.d / "mut.bc")
        machine.run(kernels.LLVM / "llc", "-O3", "-function-sections", "-filetype=obj", self.d / "mut.bc", "-o", self.d / "mut.o")
        elf_obj = elf_extract.Elf64Object.from_bytes((self.d / "mut.o").read_bytes())
        self.assertIsNotNone(elf_obj)
        self.assertIsNone(elf_obj.extract_function("pare_ext_mut_8"))

        # 2. RIP-relative store instruction targeting `.rodata` (synthetic .o): pure-read check must reject it.
        # `mov [rip + disp32], eax; ret` -> 89 05 00 00 00 00 c3
        wr_elf = _build_synthetic_elf64(b"\x89\x05\x00\x00\x00\x00\xc3", bytes(32), [(2, 1, 2, -4)])
        self.assertIsNone(elf_extract.Elf64Object.from_bytes(wr_elf).extract_function("fn"))

    def test_switch_jump_table_falls_back_cleanly(self):
        # Distinct memory offsets & operations per case prevent opt -O3 from folding the switch into arithmetic.
        cases = "\n".join(f"    i32 {i}, label %c{i}" for i in range(8))
        ops = [
            "  %x0 = load i32, ptr %0, align 4\n  %r0 = add i32 %x0, 11\n  store i32 %r0, ptr %2, align 4\n  ret i32 10",
            "  %p1 = getelementptr i8, ptr %2, i64 4\n  store i32 99, ptr %p1, align 4\n  ret i32 20",
            "  %x2 = load i32, ptr %0, align 4\n  %r2 = mul i32 %x2, 37\n  %p2 = getelementptr i8, ptr %2, i64 8\n  store i32 %r2, ptr %p2, align 4\n  ret i32 30",
            "  %x3 = load i32, ptr %0, align 4\n  %r3 = xor i32 %x3, 123456\n  %p3 = getelementptr i8, ptr %2, i64 12\n  store i32 %r3, ptr %p3, align 4\n  ret i32 40",
            "  %x4 = load i32, ptr %0, align 4\n  %r4 = ashr i32 %x4, 3\n  %p4 = getelementptr i8, ptr %2, i64 16\n  store i32 %r4, ptr %p4, align 4\n  ret i32 50",
            "  %x5 = load i32, ptr %0, align 4\n  %r5 = sub i32 777, %x5\n  %p5 = getelementptr i8, ptr %2, i64 20\n  store i32 %r5, ptr %p5, align 4\n  ret i32 60",
            "  %x6 = load i32, ptr %0, align 4\n  %r6 = shl i32 %x6, 5\n  %p6 = getelementptr i8, ptr %2, i64 24\n  store i32 %r6, ptr %p6, align 4\n  ret i32 70",
            "  %x7 = load i32, ptr %0, align 4\n  %r7 = udiv i32 %x7, 3\n  %p7 = getelementptr i8, ptr %2, i64 28\n  store i32 %r7, ptr %p7, align 4\n  ret i32 80",
        ]
        blocks = "\n".join(f"c{i}:\n{body}" for i, body in enumerate(ops))
        ir = (
            'define i32 @pare_ext_jtbl_8(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" {\n'
            "  %v = load i32, ptr %1, align 4\n"
            f"  switch i32 %v, label %c0 [\n{cases}\n  ]\n"
            f"{blocks}\n"
            "}\n"
        )
        _, st = self._compile_and_compare(ir, ["pare_ext_jtbl_8"], pic=True)
        self.assertEqual(st.get("extracted"), 0)
        self.assertEqual(st.get("fallback"), 1)

    def test_synthetic_elf64_edge_cases_and_malformed_guards(self):
        # Valid vmovdqa ymm0, [rip + disp32]; ret  (8 bytes + 1 byte = 9 bytes; disp at offset 4)
        text_vmovdqa = b"\xc5\xfd\x6f\x05\x00\x00\x00\x00\xc3"
        cst32 = bytes(range(32))
        cst64 = bytes(range(64))

        # 1. Valid aligned 32-byte load at offset 0 -> extracts cleanly
        ok_elf = _build_synthetic_elf64(text_vmovdqa, cst32, [(4, 1, 2, -4)])
        obj = elf_extract.Elf64Object.from_bytes(ok_elf)
        self.assertIsNotNone(obj)
        extracted = obj.extract_function("fn")
        self.assertIsNotNone(extracted)
        self.assertEqual(extracted[32:64], cst32)

        # 2. Misaligned vmovdqa (offset 16 inside 64B .rodata.cst32) -> MUST return None
        misaligned = _build_synthetic_elf64(text_vmovdqa, cst64, [(4, 1, 2, 16 - 4)])
        self.assertIsNone(elf_extract.Elf64Object.from_bytes(misaligned).extract_function("fn"))

        # 3. Unknown / non-PC32 relocation type (R_X86_64_GOTPCRELX = 41) -> MUST return None
        got_rel = _build_synthetic_elf64(text_vmovdqa, cst32, [(4, 1, 41, -4)])
        self.assertIsNone(elf_extract.Elf64Object.from_bytes(got_rel).extract_function("fn"))

        # 4. Relocation targeting .rodata section that ITSELF has relocations (.rela.rodata) -> MUST return None
        rel_ro = _build_synthetic_elf64(text_vmovdqa, cst32, [(4, 1, 2, -4)], rodata_relocs=[(0, 2, 1, 0)])
        self.assertIsNone(elf_extract.Elf64Object.from_bytes(rel_ro).extract_function("fn"))

        # 5. Writable .rodata section (SHF_WRITE set) -> MUST return None
        wr_ro = _build_synthetic_elf64(text_vmovdqa, cst32, [(4, 1, 2, -4)], rodata_flags=0x3)
        self.assertIsNone(elf_extract.Elf64Object.from_bytes(wr_ro).extract_function("fn"))

        # 6. Non-.rodata section name (.data) -> MUST return None
        data_sec = _build_synthetic_elf64(text_vmovdqa, cst32, [(4, 1, 2, -4)], rodata_name=".data", rodata_flags=0x2)
        self.assertIsNone(elf_extract.Elf64Object.from_bytes(data_sec).extract_function("fn"))

        # 7. Unrelocated RIP-relative load (empty rela) -> MUST return None
        no_rel = _build_synthetic_elf64(text_vmovdqa, cst32, [])
        self.assertIsNone(elf_extract.Elf64Object.from_bytes(no_rel).extract_function("fn"))

        # 8. Out-of-bounds addend -> MUST return None
        oob = _build_synthetic_elf64(text_vmovdqa, cst32, [(4, 1, 2, 16)])
        self.assertIsNone(elf_extract.Elf64Object.from_bytes(oob).extract_function("fn"))

        # 9. Malformed / truncated ELF inputs -> from_bytes returns None cleanly
        self.assertIsNone(elf_extract.Elf64Object.from_bytes(b""))
        self.assertIsNone(elf_extract.Elf64Object.from_bytes(b"not an elf" * 10))
        self.assertIsNone(elf_extract.Elf64Object.from_bytes(ok_elf[:40]))


class SemanticAndDualSolverEquivalence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        p = mock.patch.object(machine, "OUT", self.d / "out")
        p.start()
        self.addCleanup(p.stop)

    def test_rules_digest_remains_deterministic(self):
        d1 = machine.rules_digest()
        d2 = machine.rules_digest()
        self.assertEqual(len(d1), 64)
        self.assertEqual(d1, d2)

    def test_symbolic_outputs_and_dual_solver_unsat_identical(self):
        fn = (
            'define void @pare_ext_xor_c_8(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" {\n'
            "  %v = load <8 x i32>, ptr %1, align 1\n"
            "  %s = xor <8 x i32> %v, <i32 305419896, i32 305419896, i32 305419896, i32 305419896, i32 305419896, i32 305419896, i32 305419896, i32 305419896>\n"
            "  store <8 x i32> %s, ptr %2, align 1\n"
            "  ret void\n"
            "}\n"
        )
        ll = self.d / "smt.ll"
        ll.write_text(IR_HEAD + _multi_const_ir("pare_ext_noise_8", seed=99) + fn + _enter_ir("pare_enter_xor_c_8"))
        with mock.patch.dict(os.environ, {"EVIS_ELF_EXTRACT": "0"}):
            ref = machine.compiled(ll)["pare_ext_xor_c_8"]
        with mock.patch.dict(os.environ, {"EVIS_ELF_EXTRACT": "1"}):
            got = machine.compiled(ll)["pare_ext_xor_c_8"]
        self.assertEqual(got, ref)
        self.assertEqual(_symbolic_outputs(got, "got"), _symbolic_outputs(ref, "ref"))

        turn_dict = {
            "streams": [
                {"root": 0, "stride": 4, "lo": 0, "hi": 4, "reads": True, "writes": False},
                {"root": 1, "stride": 4, "lo": 0, "hi": 4, "reads": False, "writes": True},
            ],
            "tables": [], "blocks": [], "slots": [], "kept": [], "scratch": [],
            "once": [], "count": [], "stop": [], "late": [], "paged": None, "apart": [], "copy": None,
            "outs": [{"stream": 1, "elements": [[0, 6]]}],
            "nodes": [
                {"op": "sym", "w": 64, "a": [], "c": []},
                {"op": "sym", "w": 64, "a": [], "c": []},
                {"op": "turn", "w": 64, "a": [], "c": []},
                {"op": "sum", "w": 64, "a": [0, 2], "c": [0, 1, 4]},
                {"op": "load", "w": 32, "a": [3], "c": []},
                {"op": "const", "w": 32, "a": [], "c": [0x12345678]},
                {"op": "xor", "w": 32, "a": [4, 5], "c": []},
            ],
        }
        spec = {"name": "pare_ext_xor_c_8", "lanes": 8, "numbers": []}
        turn_obj = turns.Turn(json.dumps(turn_dict))
        q_ref = proofs.block_queries(turn_obj, spec, ref)
        q_got = proofs.block_queries(turn_obj, spec, got)
        self.assertEqual([(n, q.sexpr()) for n, q in q_got], [(n, q.sexpr()) for n, q in q_ref])
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1"}):
            res = solver.conclude("elf_extract_xor", lambda: q_got, {}, budget_ms=20000)
        self.assertTrue(res.verified, res.details)


class BatchSpeedAndScale(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        p = mock.patch.object(machine, "OUT", self.d / "out")
        p.start()
        self.addCleanup(p.stop)

    def test_100_function_avx2_bundle_bit_exact_and_faster(self):
        """100 AVX2 blocks + 100 IR-only enter helpers: 100% byte-identical and strictly faster with 0 ld/objcopy calls."""
        parts = [IR_HEAD]
        for i in range(100):
            parts.append(_multi_const_ir(f"pare_ext_b{i:03d}_8", seed=i + 1))
            parts.append(_enter_ir(f"pare_enter_b{i:03d}_8", 8))
        ll = self.d / "batch100.ll"
        ll.write_text("".join(parts))

        t0 = time.perf_counter()
        with mock.patch.dict(os.environ, {"EVIS_ELF_EXTRACT": "0"}):
            ref = machine.compiled(ll)
        t_ref = time.perf_counter() - t0

        seen = []
        orig_run = machine.run
        def spy(*cmd, **kw):
            seen.append(str(cmd[0]))
            return orig_run(*cmd, **kw)

        t1 = time.perf_counter()
        with mock.patch.dict(os.environ, {"EVIS_ELF_EXTRACT": "1"}):
            with mock.patch.object(machine, "run", side_effect=spy):
                fast = machine.compiled(ll)
        t_fast = time.perf_counter() - t1

        self.assertEqual(len(ref), 100)
        self.assertEqual(fast, ref)
        self.assertNotIn("ld", seen)
        self.assertNotIn("objcopy", seen)
        self.assertLess(t_fast, t_ref, f"expected speedup: fast={t_fast:.3f}s vs ref={t_ref:.3f}s")


if __name__ == "__main__":
    unittest.main(verbosity=2)
