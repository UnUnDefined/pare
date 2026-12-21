"""Comprehensive test suite for `tools/pare_x86_egraph/` (45+ tests).

Covers:
1. Exact x86-64 SMT bitvector + tri-state RFLAGS semantics (partial regs,
   shift-by-0, shift OF>1, BZHI saturation, BEXTR, BMI1/BMI2, CMOV32, IMUL).
2. Bitwuzla + Z3 dual-solver UNSAT verification & subtle counterexample rejection.
3. Anthropic `x86-model` AnTT conformance oracle (`axioms: none`) across 137
   corner cases + secondary live native x86-64 hardware cross-check.
4. All 7 adversarial bug-injection checks caught by Anthropic's `x86-model`.
5. Real AnTT rewrite-pair certification (`axioms: none`), rejection of invalid
   pairs, and batch certification.
6. Flag-aware `egglog` e-graph superoptimizer: chained multi-step LEA/BMI1/BMI2/
   strength-reduction/flag-elim discovery, register-cycle safety, RSP SIB hazard,
   CPU feature gating, uiCA Raptor Lake checks, and real Train-50 binary scan.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

from iced_x86 import BlockEncoder, Code, Decoder, Instruction, MemoryOperand, Mnemonic, Register

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from pare_x86_egraph import (  # noqa: E402
    AnTTCertifier,
    BugConfig,
    CpuFeatures,
    EGraphSuperoptimizer,
    X86Semantics,
    build_corner_case_matrix,
    compare_uica,
    compute_liveness,
    estimate_uica,
    extract_basic_block_windows,
    inspect_x86_model,
    native_hardware_cross_check,
    verify_rewrite_dual_smt,
    verify_semantics_against_x86_model,
)
from pare_x86_egraph.train50_bench import scan_archive_paths  # noqa: E402


def enc(*insns: Instruction) -> bytes:
    be = BlockEncoder(64)
    for insn in insns:
        be.add(insn)
    return be.encode(0)


# ===========================================================================
# 1. Exact x86-64 SMT Semantics & Bitwuzla+Z3 Dual-Solver Soundness (16 tests)
# ===========================================================================

class TestX86SemanticsAndDualSMT(unittest.TestCase):
    def setUp(self):
        self.sem = X86Semantics()

    def test_01_partial_reg_32bit_zero_extends(self):
        code = enc(Instruction.create_reg_reg(Code.ADD_RM32_R32, Register.EAX, Register.ECX))
        regs, flags = self.sem.eval_concrete(code, {"rax": 0xDEADBEEF00000001, "rcx": 2})
        self.assertEqual(regs["rax"], 3)
        self.assertFalse(flags["zf"])
        self.assertFalse(flags["cf"])

    def test_02_partial_reg_16_and_8_preserve_upper_bits(self):
        c16 = enc(Instruction.create_reg_reg(Code.ADD_RM16_R16, Register.AX, Register.CX))
        r16, _ = self.sem.eval_concrete(c16, {"rax": 0xDEADBEEF12340001, "rcx": 0xFFFF})
        self.assertEqual(r16["rax"], 0xDEADBEEF12340000)

        c8l = enc(Instruction.create_reg_reg(Code.ADD_RM8_R8, Register.AL, Register.CL))
        r8l, _ = self.sem.eval_concrete(c8l, {"rax": 0xDEADBEEF123456FF, "rcx": 1})
        self.assertEqual(r8l["rax"], 0xDEADBEEF12345600)

        c8h = enc(Instruction.create_reg_reg(Code.ADD_RM8_R8, Register.AH, Register.CL))
        r8h, _ = self.sem.eval_concrete(c8h, {"rax": 0xDEADBEEF1234FF56, "rcx": 1})
        self.assertEqual(r8h["rax"], 0xDEADBEEF12340056)

    def test_03_shift_by_zero_preserves_all_flags(self):
        code = enc(Instruction.create_reg_reg(Code.SHR_RM64_CL, Register.RAX, Register.CL))
        fl_in = {"cf": True, "pf": True, "af": False, "zf": True, "sf": True, "of": True}
        for cnt in (0, 64, 128, 192):
            regs, fl = self.sem.eval_concrete(code, {"rax": 0x1234, "rcx": cnt}, fl_in)
            self.assertEqual(regs["rax"], 0x1234)
            for k in ("cf", "pf", "zf", "sf", "of"):
                self.assertEqual(fl[k], fl_in[k], f"flag {k} changed on shift by {cnt}")

    def test_04_shift_of_defined_only_for_count_1(self):
        code = enc(Instruction.create_reg_reg(Code.SHL_RM64_CL, Register.RAX, Register.CL))
        _, fl1 = self.sem.eval_concrete(code, {"rax": 0x8000000000000000, "rcx": 1})
        self.assertIs(fl1["of"], True)
        _, fl2 = self.sem.eval_concrete(code, {"rax": 0x8000000000000000, "rcx": 2})
        self.assertIsNone(fl2["of"])

    def test_05_inc_dec_preserve_cf(self):
        c_inc = enc(Instruction.create_reg(Code.INC_RM64, Register.RAX))
        for cf in (False, True):
            regs, fl = self.sem.eval_concrete(c_inc, {"rax": 0xFFFFFFFFFFFFFFFF}, {"cf": cf})
            self.assertEqual(regs["rax"], 0)
            self.assertIs(fl["cf"], cf)
            self.assertIs(fl["zf"], True)

    def test_06_bzhi_8bit_index_saturation(self):
        code = enc(Instruction.create_reg_reg_reg(Code.VEX_BZHI_R64_RM64_R64, Register.RAX, Register.RCX, Register.RDX))
        src = 0xFEDCBA9876543210
        r0, f0 = self.sem.eval_concrete(code, {"rcx": src, "rdx": 0})
        self.assertEqual(r0["rax"], 0)
        self.assertIs(f0["cf"], False)
        self.assertIs(f0["zf"], True)
        self.assertIsNone(f0["pf"])

        r64, f64 = self.sem.eval_concrete(code, {"rcx": src, "rdx": 64})
        self.assertEqual(r64["rax"], src)
        self.assertIs(f64["cf"], True)
        self.assertIs(f64["of"], False)

        r255, f255 = self.sem.eval_concrete(code, {"rcx": src, "rdx": 255})
        self.assertEqual(r255["rax"], src)
        self.assertIs(f255["cf"], True)

    def test_07_bextr_edge_controls_and_undef_sf(self):
        code = enc(Instruction.create_reg_reg_reg(Code.VEX_BEXTR_R64_RM64_R64, Register.RAX, Register.RCX, Register.RDX))
        r, f = self.sem.eval_concrete(code, {"rcx": 0xFEDCBA9876543210, "rdx": (12 << 8) | 4})
        self.assertEqual(r["rax"], (0xFEDCBA9876543210 >> 4) & 0xFFF)
        self.assertIs(f["cf"], False)
        self.assertIs(f["of"], False)
        self.assertIs(f["zf"], False)
        self.assertIsNone(f["sf"])
        self.assertIsNone(f["pf"])

    def test_08_cmov32_untaken_still_zero_extends(self):
        code = enc(Instruction.create_reg_reg(Code.CMOVE_R32_RM32, Register.EAX, Register.ECX))
        r, _ = self.sem.eval_concrete(code, {"rax": 0xDEADBEEF12345678, "rcx": 0x9999}, {"zf": False})
        self.assertEqual(r["rax"], 0x0000000012345678)

    def test_09_imul_overflow_flags_and_undef_zf(self):
        code = enc(Instruction.create_reg_reg(Code.IMUL_R64_RM64, Register.RAX, Register.RCX))
        _, f_ok = self.sem.eval_concrete(code, {"rax": 100, "rcx": 200})
        self.assertIs(f_ok["cf"], False)
        self.assertIs(f_ok["of"], False)
        self.assertIsNone(f_ok["zf"])
        _, f_ov = self.sem.eval_concrete(code, {"rax": 0x4000000000000000, "rcx": 4})
        self.assertIs(f_ov["cf"], True)
        self.assertIs(f_ov["of"], True)

    def test_10_dual_smt_proves_lea_vs_mov_shl_add(self):
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_u32(Code.SHL_RM64_IMM8, Register.RDX, 3),
            Instruction.create_reg_reg(Code.ADD_RM64_R64, Register.RDX, Register.RCX),
        )
        opt = enc(Instruction.create_reg_mem(Code.LEA_R64_M, Register.RDX, MemoryOperand(Register.RCX, Register.RAX, 8, 0)))
        res = verify_rewrite_dual_smt(orig, opt, live_out_regs=("rdx",), live_out_flags=())
        self.assertTrue(res.equivalent)
        self.assertEqual(res.solver, "both")

    def test_11_dual_smt_proves_shrx_when_flags_dead(self):
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_reg(Code.SHR_RM64_CL, Register.RDX, Register.CL),
        )
        opt = enc(Instruction.create_reg_reg_reg(Code.VEX_SHRX_R64_RM64_R64, Register.RDX, Register.RAX, Register.RCX))
        res = verify_rewrite_dual_smt(orig, opt, live_out_regs=("rdx",), live_out_flags=())
        self.assertTrue(res.equivalent)
        self.assertEqual(res.solver, "both")

    def test_12_dual_smt_rejects_shrx_when_cf_or_zf_live(self):
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_reg(Code.SHR_RM64_CL, Register.RDX, Register.CL),
        )
        opt = enc(Instruction.create_reg_reg_reg(Code.VEX_SHRX_R64_RM64_R64, Register.RDX, Register.RAX, Register.RCX))
        for fl in ("cf", "zf", "sf"):
            res = verify_rewrite_dual_smt(orig, opt, live_out_regs=("rdx",), live_out_flags=(fl,))
            self.assertFalse(res.equivalent)
            self.assertIsNotNone(res.counterexample)

    def test_13_dual_smt_catches_subtle_bzhi_vs_shift_mask_unsoundness(self):
        # Classic subtle bug: (1 << cl) - 1 & rax is NOT equivalent to `bzhi rdx, rax, rcx`
        # when rcx & 0xff >= 64 (e.g., rcx == 64)! Bitwuzla+Z3 MUST catch this!
        orig = enc(
            Instruction.create_reg_u32(Code.MOV_R32_IMM32, Register.EDX, 1),
            Instruction.create_reg_reg(Code.SHL_RM64_CL, Register.RDX, Register.CL),
            Instruction.create_reg(Code.DEC_RM64, Register.RDX),
            Instruction.create_reg_reg(Code.AND_RM64_R64, Register.RDX, Register.RAX),
        )
        opt = enc(Instruction.create_reg_reg_reg(Code.VEX_BZHI_R64_RM64_R64, Register.RDX, Register.RAX, Register.RCX))
        res = verify_rewrite_dual_smt(orig, opt, live_out_regs=("rdx",), live_out_flags=())
        self.assertFalse(res.equivalent)
        self.assertIsNotNone(res.counterexample)
        self.assertGreaterEqual(res.counterexample["rcx"] & 0xFF, 64)

    def test_14_dual_smt_rejects_32bit_vs_64bit_lea(self):
        orig = enc(Instruction.create_reg_mem(Code.LEA_R32_M, Register.EDX, MemoryOperand(Register.RAX, Register.RCX, 1, 0)))
        opt = enc(Instruction.create_reg_mem(Code.LEA_R64_M, Register.RDX, MemoryOperand(Register.RAX, Register.RCX, 1, 0)))
        res = verify_rewrite_dual_smt(orig, opt, live_out_regs=("rdx",), live_out_flags=())
        self.assertFalse(res.equivalent)

    def test_15_dual_smt_rejects_andn_when_pf_is_live(self):
        # `not; and` defines PF, whereas BMI1 `andn` leaves PF UNDEFINED!
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg(Code.NOT_RM64, Register.RDX),
            Instruction.create_reg_reg(Code.AND_RM64_R64, Register.RDX, Register.RCX),
        )
        opt = enc(Instruction.create_reg_reg_reg(Code.VEX_ANDN_R64_R64_RM64, Register.RDX, Register.RAX, Register.RCX))
        # ZF/SF/CF/OF match!
        res_ok = verify_rewrite_dual_smt(orig, opt, live_out_regs=("rdx",), live_out_flags=("zf", "sf", "cf", "of"))
        self.assertTrue(res_ok.equivalent)
        # PF is undefined in ANDN -> MUST REJECT!
        res_bad = verify_rewrite_dual_smt(orig, opt, live_out_regs=("rdx",), live_out_flags=("pf",))
        self.assertFalse(res_bad.equivalent)

    def test_16_dual_smt_adcx_adox_carry_independence(self):
        code = enc(
            Instruction.create_reg_reg(Code.ADCX_R64_RM64, Register.RAX, Register.RCX),
            Instruction.create_reg_reg(Code.ADOX_R64_RM64, Register.RDX, Register.RSI),
        )
        regs, fl = self.sem.eval_concrete(
            code,
            {"rax": 0xFFFFFFFFFFFFFFFF, "rcx": 1, "rdx": 5, "rsi": 7},
            {"cf": False, "of": True, "zf": True, "sf": False, "pf": False, "af": False},
        )
        self.assertEqual(regs["rax"], 0)
        self.assertEqual(regs["rdx"], 13)
        self.assertIs(fl["cf"], True)
        self.assertIs(fl["of"], False)
        self.assertIs(fl["zf"], True)  # Preserved!


# ===========================================================================
# 2. Anthropic `x86-model` AnTT Conformance Oracle & Bug Injection (13 tests)
# ===========================================================================

class TestX86ModelOracleAndCertifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_corner_case_matrix()

    def test_17_inspect_x86_model(self):
        info = inspect_x86_model()
        self.assertTrue(info["exists"])
        self.assertTrue(info["antt_bin_exists"])
        self.assertGreaterEqual(info["total_antt_files"], 400)
        self.assertGreaterEqual(info["total_antt_lines"], 100000)
        for mod in ("Arithmetic", "BitOps", "Move", "Shift"):
            self.assertIn(mod, info["general_insn_modules"])

    def test_18_full_137_corner_cases_conform_to_anthropic_x86_model_axioms_none(self):
        rep = verify_semantics_against_x86_model(self.cases, run_report=True)
        self.assertTrue(rep.ok, f"Rejected cases: {rep.rejected_cases}")
        self.assertEqual(rep.total_cases, len(self.cases))
        self.assertGreaterEqual(rep.total_cases, 130)
        self.assertEqual(rep.rejected, 0)
        self.assertEqual(rep.holes, 0)
        self.assertEqual(rep.axioms, "none")
        self.assertEqual(rep.rejected_cases, ())

    def test_19_native_hardware_secondary_cross_check(self):
        hw = native_hardware_cross_check(self.cases)
        self.assertTrue(hw["available"])
        self.assertEqual(hw["failed"], [])
        self.assertEqual(hw["passed"], len(self.cases))

    def test_20_bug_injection_shift0_flag_preserve(self):
        sub = [c for c in self.cases if c.name in ("shl64_cl_0", "shr64_cl_64", "sar64_cl_0", "ror64_cl_0")]
        rep = verify_semantics_against_x86_model(sub, bugs=BugConfig(skip_shift0_flag_preserve=True), run_report=False)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.rejected, 4)

    def test_21_bug_injection_shl_of_gt1(self):
        sub = [c for c in self.cases if c.name in ("shl64_cl_1", "shl64_cl_7", "shl64_cl_63")]
        rep = verify_semantics_against_x86_model(sub, bugs=BugConfig(wrong_shl_of_gt1=True), run_report=False)
        self.assertFalse(rep.ok)
        self.assertEqual(set(rep.rejected_cases), {"shl64_cl_7", "shl64_cl_63"})

    def test_22_bug_injection_32bit_zext(self):
        sub = [c for c in self.cases if c.name in ("add32_zext", "mov32_zext", "lea32_zext", "shrx32_zext")]
        rep = verify_semantics_against_x86_model(sub, bugs=BugConfig(skip_32bit_zext=True), run_report=False)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.rejected, 4)

    def test_23_bug_injection_bzhi_mask6(self):
        sub = [c for c in self.cases if c.name in ("bzhi64_idx_63", "bzhi64_idx_64", "bzhi64_idx_255", "bzhi32_idx_32")]
        rep = verify_semantics_against_x86_model(sub, bugs=BugConfig(wrong_bzhi_mask6=True), run_report=False)
        self.assertFalse(rep.ok)
        self.assertEqual(set(rep.rejected_cases), {"bzhi64_idx_64", "bzhi64_idx_255", "bzhi32_idx_32"})

    def test_24_bug_injection_inc_clears_cf(self):
        sub = [c for c in self.cases if c.name in ("inc64_wrap_cf1", "dec64_zero_cf1")]
        rep = verify_semantics_against_x86_model(sub, bugs=BugConfig(wrong_inc_clears_cf=True), run_report=False)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.rejected, 2)

    def test_25_bug_injection_cmov32_untaken_no_zext(self):
        sub = [c for c in self.cases if c.name in ("cmove32_untaken_zext", "cmove32_taken_zext")]
        rep = verify_semantics_against_x86_model(sub, bugs=BugConfig(wrong_cmov32_no_zext=True), run_report=False)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.rejected_cases, ("cmove32_untaken_zext",))

    def test_26_bug_injection_bextr_defined_sf(self):
        sub = [c for c in self.cases if c.name in ("bextr64_4_12", "bextr64_52_11")]
        rep = verify_semantics_against_x86_model(sub, bugs=BugConfig(wrong_bextr_defined_sf=True), run_report=False)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.rejected, 2)

    def test_27_antt_certifier_certifies_valid_rewrite_axioms_none(self):
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_u32(Code.SHL_RM64_IMM8, Register.RDX, 2),
            Instruction.create_reg_reg(Code.ADD_RM64_R64, Register.RDX, Register.RCX),
            Instruction.create_reg_i32(Code.ADD_RM64_IMM32, Register.RDX, 24),
        )
        opt = enc(Instruction.create_reg_mem(Code.LEA_R64_M, Register.RDX, MemoryOperand(Register.RCX, Register.RAX, 4, 24, 1)))
        cert = AnTTCertifier().certify_pair(orig, opt, live_out_regs=("rdx",), live_out_flags=(), try_symbolic=False)
        self.assertTrue(cert.certified)
        self.assertEqual(cert.axioms, "none")
        self.assertEqual(cert.holes, 0)
        self.assertEqual(cert.rejected, 0)

    def test_28_antt_certifier_rejects_invalid_rewrite(self):
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_reg(Code.SHR_RM64_CL, Register.RDX, Register.CL),
        )
        # Wrongly claim shrx preserves live CF!
        opt = enc(Instruction.create_reg_reg_reg(Code.VEX_SHRX_R64_RM64_R64, Register.RDX, Register.RAX, Register.RCX))
        cert = AnTTCertifier().certify_pair(orig, opt, live_out_regs=("rdx",), live_out_flags=("cf",), try_symbolic=False, run_report=False)
        self.assertFalse(cert.certified)
        self.assertGreater(cert.rejected, 0)

    def test_29_antt_batch_certifier(self):
        p1 = (
            "shrx",
            enc(Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
                Instruction.create_reg_reg(Code.SHR_RM64_CL, Register.RDX, Register.CL)),
            enc(Instruction.create_reg_reg_reg(Code.VEX_SHRX_R64_RM64_R64, Register.RDX, Register.RAX, Register.RCX)),
            ("rdx",), (),
        )
        p2 = (
            "andn",
            enc(Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
                Instruction.create_reg(Code.NOT_RM64, Register.RDX),
                Instruction.create_reg_reg(Code.AND_RM64_R64, Register.RDX, Register.RCX)),
            enc(Instruction.create_reg_reg_reg(Code.VEX_ANDN_R64_R64_RM64, Register.RDX, Register.RAX, Register.RCX)),
            ("rdx",), ("zf", "sf"),
        )
        batch = AnTTCertifier().certify_batch([p1, p2], run_report=True)
        self.assertTrue(batch["ok"])
        self.assertEqual(batch["axioms"], "none")
        self.assertEqual(batch["rejected"], 0)
        self.assertEqual(batch["holes"], 0)


# ===========================================================================
# 3. `egglog` E-Graph Machine-Code Superoptimizer & uiCA (17 tests)
# ===========================================================================

class TestEGraphSuperoptimizer(unittest.TestCase):
    def setUp(self):
        self.opt = EGraphSuperoptimizer(features=CpuFeatures())

    def test_30_multistep_4insn_to_single_lea(self):
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_u32(Code.SHL_RM64_IMM8, Register.RDX, 2),
            Instruction.create_reg_reg(Code.ADD_RM64_R64, Register.RDX, Register.RCX),
            Instruction.create_reg_i32(Code.ADD_RM64_IMM32, Register.RDX, 24),
        )
        res = self.opt.optimize_sequence(orig, live_out_regs=("rdx",))
        self.assertTrue(res.optimized)
        self.assertEqual(res.smt.solver, "both")
        self.assertEqual(res.uica["opt_insns"], 1)
        self.assertIn("lea", res.opt_asm)
        self.assertLess(res.uica["opt_cycles"], res.uica["orig_cycles"])

    def test_31_multistep_two_leas_plus_add_fuse_to_one_lea(self):
        orig = enc(
            Instruction.create_reg_mem(Code.LEA_R64_M, Register.RDX, MemoryOperand(Register.RAX, Register.NONE, 1, 8, 1)),
            Instruction.create_reg_mem(Code.LEA_R64_M, Register.RSI, MemoryOperand(Register.RCX, Register.NONE, 1, 16, 1)),
            Instruction.create_reg_reg(Code.ADD_RM64_R64, Register.RDX, Register.RSI),
        )
        res = self.opt.optimize_sequence(orig, live_out_regs=("rdx",))
        self.assertTrue(res.optimized)
        self.assertEqual(res.uica["opt_insns"], 1)
        self.assertIn("lea", res.opt_asm)
        self.assertIn("18h", res.opt_asm)

    def test_32_strength_reduction_imul5_plus_disp_to_lea(self):
        orig = enc(
            Instruction.create_reg_reg_i32(Code.IMUL_R64_RM64_IMM32, Register.RDX, Register.RAX, 5),
            Instruction.create_reg_i32(Code.ADD_RM64_IMM32, Register.RDX, 16),
        )
        res = self.opt.optimize_sequence(orig, live_out_regs=("rdx",))
        self.assertTrue(res.optimized)
        self.assertEqual(res.uica["opt_insns"], 1)
        self.assertIn("lea", res.opt_asm)

    def test_33_strength_reduction_imul9_minus_disp_to_lea(self):
        orig = enc(
            Instruction.create_reg_reg_i32(Code.IMUL_R64_RM64_IMM32, Register.RDX, Register.RAX, 9),
            Instruction.create_reg_i32(Code.SUB_RM64_IMM32, Register.RDX, 8),
        )
        res = self.opt.optimize_sequence(orig, live_out_regs=("rdx",))
        self.assertTrue(res.optimized)
        self.assertEqual(res.uica["opt_insns"], 1)
        self.assertIn("lea", res.opt_asm)

    def test_34_bmi2_shrx_shlx_sarx_rorx(self):
        cases = [
            (Code.SHR_RM64_CL, "shrx"),
            (Code.SHL_RM64_CL, "shlx"),
            (Code.SAR_RM64_CL, "sarx"),
        ]
        for sh_code, expect in cases:
            orig = enc(
                Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
                Instruction.create_reg_reg(sh_code, Register.RDX, Register.CL),
            )
            res = self.opt.optimize_sequence(orig, live_out_regs=("rdx",))
            self.assertTrue(res.optimized, f"failed for {expect}")
            self.assertIn(expect, res.opt_asm)
            self.assertEqual(res.uica["opt_insns"], 1)

        ror_orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_u32(Code.ROR_RM64_IMM8, Register.RDX, 13),
        )
        res_ror = self.opt.optimize_sequence(ror_orig, live_out_regs=("rdx",))
        self.assertTrue(res_ror.optimized)
        self.assertIn("rorx", res_ror.opt_asm)

    def test_35_bmi1_andn_blsi_blsr_blsmsk(self):
        andn_orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg(Code.NOT_RM64, Register.RDX),
            Instruction.create_reg_reg(Code.AND_RM64_R64, Register.RDX, Register.RCX),
        )
        r_andn = self.opt.optimize_sequence(andn_orig, live_out_regs=("rdx",))
        self.assertTrue(r_andn.optimized)
        self.assertIn("andn", r_andn.opt_asm)

        blsi_orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg(Code.NEG_RM64, Register.RDX),
            Instruction.create_reg_reg(Code.AND_RM64_R64, Register.RDX, Register.RAX),
        )
        r_blsi = self.opt.optimize_sequence(blsi_orig, live_out_regs=("rdx",))
        self.assertTrue(r_blsi.optimized)
        self.assertIn("blsi", r_blsi.opt_asm)

        blsr_orig = enc(
            Instruction.create_reg_mem(Code.LEA_R64_M, Register.RDX, MemoryOperand(Register.RAX, Register.NONE, 1, -1, 1)),
            Instruction.create_reg_reg(Code.AND_RM64_R64, Register.RDX, Register.RAX),
        )
        r_blsr = self.opt.optimize_sequence(blsr_orig, live_out_regs=("rdx",))
        self.assertTrue(r_blsr.optimized)
        self.assertIn("blsr", r_blsr.opt_asm)

        blsmsk_orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg(Code.DEC_RM64, Register.RDX),
            Instruction.create_reg_reg(Code.XOR_RM64_R64, Register.RDX, Register.RAX),
        )
        r_blsmsk = self.opt.optimize_sequence(blsmsk_orig, live_out_regs=("rdx",))
        self.assertTrue(r_blsmsk.optimized)
        self.assertIn("blsmsk", r_blsmsk.opt_asm)

    def test_36_32bit_shrx_and_lea_zero_extension(self):
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R32_RM32, Register.EDX, Register.EAX),
            Instruction.create_reg_reg(Code.SHR_RM32_CL, Register.EDX, Register.CL),
        )
        res = self.opt.optimize_sequence(orig, live_out_regs=("rdx",))
        self.assertTrue(res.optimized)
        self.assertIn("shrx edx", res.opt_asm)

    def test_37_algebraic_shift_and_mask_folding(self):
        orig = enc(
            Instruction.create_reg_u32(Code.SHL_RM64_IMM8, Register.RAX, 2),
            Instruction.create_reg_u32(Code.SHL_RM64_IMM8, Register.RAX, 3),
            Instruction.create_reg_i32(Code.AND_RM64_IMM32, Register.RAX, 0xFF0),
            Instruction.create_reg_i32(Code.AND_RM64_IMM32, Register.RAX, 0x0FF),
        )
        res = self.opt.optimize_sequence(orig, live_out_regs=("rax",))
        self.assertTrue(res.optimized)
        self.assertEqual(res.uica["opt_insns"], 2)

    def test_38_xor_cancellation_and_zero_idiom(self):
        orig = enc(
            Instruction.create_reg_reg(Code.XOR_RM64_R64, Register.RAX, Register.RCX),
            Instruction.create_reg_reg(Code.XOR_RM64_R64, Register.RAX, Register.RCX),
            Instruction.create_reg_reg(Code.SUB_RM64_R64, Register.RDX, Register.RDX),
        )
        res = self.opt.optimize_sequence(orig, live_out_regs=("rax", "rdx"))
        self.assertTrue(res.optimized)
        self.assertEqual(res.uica["opt_insns"], 1)
        self.assertIn("xor edx,edx", res.opt_asm)

    def test_39_redundant_test_elimination_through_mov_alias(self):
        orig = enc(
            Instruction.create_reg_reg(Code.AND_RM64_R64, Register.RAX, Register.RCX),
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_reg(Code.TEST_RM64_R64, Register.RDX, Register.RDX),
        )
        res = self.opt.optimize_sequence(orig, live_out_regs=("rax", "rdx"), live_out_flags=("zf", "sf", "cf", "of"))
        self.assertTrue(res.optimized)
        self.assertEqual(res.kind, "egraph_flag_elim")
        self.assertNotIn("test", res.opt_asm)

    def test_40_flag_aware_refuses_shrx_when_cf_live(self):
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_reg(Code.SHR_RM64_CL, Register.RDX, Register.CL),
        )
        res = self.opt.optimize_sequence(orig, live_out_regs=("rdx",), live_out_flags=("cf",))
        self.assertFalse(res.optimized)
        self.assertIn("smt_rejected", res.reason)

    def test_41_flag_preserving_prefix_plus_tail_optimization(self):
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_reg(Code.ADD_RM64_R64, Register.RDX, Register.RCX),
            Instruction.create_reg_reg(Code.CMP_RM64_R64, Register.RDX, Register.RSI),
        )
        res = self.opt.optimize_sequence(orig, live_out_regs=("rdx",), live_out_flags=("cf", "zf", "sf", "of"))
        self.assertTrue(res.optimized)
        self.assertEqual(res.kind, "egraph_prefix+flag")
        self.assertIn("lea rdx", res.opt_asm)
        self.assertIn("cmp rdx,rsi", res.opt_asm)

    def test_42_cpu_feature_gating_disables_bmi1_bmi2(self):
        no_bmi = EGraphSuperoptimizer(features=CpuFeatures(bmi1=False, bmi2=False))
        sh_orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_reg(Code.SHR_RM64_CL, Register.RDX, Register.CL),
        )
        r_sh = no_bmi.optimize_sequence(sh_orig, live_out_regs=("rdx",))
        self.assertNotIn("shrx", r_sh.opt_asm)

        andn_orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg(Code.NOT_RM64, Register.RDX),
            Instruction.create_reg_reg(Code.AND_RM64_R64, Register.RDX, Register.RCX),
        )
        r_andn = no_bmi.optimize_sequence(andn_orig, live_out_regs=("rdx",))
        self.assertNotIn("andn", r_andn.opt_asm)

    def test_43_multi_root_cycle_safe_codegen(self):
        # Swap + add: rax' = rcx + 4, rcx' = rax + 8 (cyclic register dependency!)
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_mem(Code.LEA_R64_M, Register.RAX, MemoryOperand(Register.RCX, Register.NONE, 1, 2, 1)),
            Instruction.create_reg_i32(Code.ADD_RM64_IMM32, Register.RAX, 2),
            Instruction.create_reg_mem(Code.LEA_R64_M, Register.RCX, MemoryOperand(Register.RDX, Register.NONE, 1, 4, 1)),
            Instruction.create_reg_i32(Code.ADD_RM64_IMM32, Register.RCX, 4),
        )
        res = self.opt.optimize_sequence(orig, live_out_regs=("rax", "rcx"))
        self.assertTrue(res.optimized)
        self.assertEqual(res.smt.solver, "both")
        self.assertLess(res.uica["opt_insns"], 5)

    def test_44_rsp_sib_index_hazard_avoided(self):
        # RSP cannot be scaled LEA index; optimizer must never emit invalid encoding!
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RSP),
            Instruction.create_reg_u32(Code.SHL_RM64_IMM8, Register.RDX, 2),
            Instruction.create_reg_reg(Code.ADD_RM64_R64, Register.RDX, Register.RAX),
        )
        res = self.opt.optimize_sequence(orig, live_out_regs=("rdx",))
        # Either safely declined or valid alternative verified by Bitwuzla+Z3
        if res.optimized:
            self.assertEqual(res.smt.solver, "both")
            self.assertFalse(any(i.is_invalid for i in Decoder(64, res.opt_bytes)))

    def test_45_uica_rkl_estimator_and_liveness_windowing(self):
        orig = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_reg(Code.SHR_RM64_CL, Register.RDX, Register.CL),
        )
        opt = enc(Instruction.create_reg_reg_reg(Code.VEX_SHRX_R64_RM64_R64, Register.RDX, Register.RAX, Register.RCX))
        cmp_res = compare_uica(orig, opt, arch="RKL")
        self.assertTrue(cmp_res["uica_available"])
        self.assertTrue(cmp_res["improved"])
        self.assertGreater(cmp_res["speedup"], 2.0)

        # Basic-block windowing extracts GPR sub-windows with exact flag liveness
        bb = enc(
            Instruction.create_reg_reg(Code.AND_RM64_R64, Register.RAX, Register.RCX),
            Instruction.create_reg_reg(Code.TEST_RM64_R64, Register.RAX, Register.RAX),
        )
        wins = extract_basic_block_windows(bb, exit_live_regs=("rax",), exit_live_flags=("zf",))
        self.assertEqual(len(wins), 1)
        self.assertEqual(wins[0][4], ("zf",))

    def test_46_train50_real_rlib_end_to_end(self):
        # Strictly Train-50 ONLY!
        rlib = Path("/home/micah/work/pare-ood/train50_extra_harvest/roxmltree/target-lib/release/libroxmltree.rlib")
        if not rlib.exists():
            self.skipTest("Train-50 rlib not present")
        rep = scan_archive_paths([rlib], max_windows_per_archive=60, max_rewrites_to_certify=2)
        self.assertGreater(rep["summary"]["unique_gpr_windows"], 10)
        self.assertGreater(rep["summary"]["verified_rewrites"], 0)
        if rep["antt_batch_certification"] is not None:
            self.assertTrue(rep["antt_batch_certification"]["ok"])
            self.assertEqual(rep["antt_batch_certification"]["axioms"], "none")

    def test_47_liveness_captures_implicit_mulx_and_div_reads(self):
        # MULX implicitly reads RDX; DIV implicitly reads RDX:RAX!
        code = enc(
            Instruction.create_reg_reg(Code.MOV_R64_RM64, Register.RDX, Register.RAX),
            Instruction.create_reg_reg_reg(Code.VEX_MULX_R64_R64_RM64, Register.R8, Register.R9, Register.RCX),
        )
        insns = list(Decoder(64, code))
        lv = compute_liveness(insns, exit_live_regs=("r8", "r9"))
        # After `mov rdx, rax` (index 0), `rdx` MUST be live because `mulx` implicitly reads `rdx`!
        self.assertIn("rdx", lv[0][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
