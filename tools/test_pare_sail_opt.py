"""Comprehensive unit and adversarial architecture-trap tests for tools/pare_sail_opt.

Covers:
- Sail-ARMv8.5-A formal semantics, valid rewrites, LLVM-23 MC roundtrip, and
  20 adversarial AArch64 architecture traps (NZCV carry inversion, C/V divergence,
  W-reg implicit zero-extension, SP vs XZR register-31 quirks, bfi destination
  read, feature gating, invalid logical immediates, aliasing traps).
- Sail-RISC-V (RV64IM + Zba/Zbb/Zbs) formal semantics, valid rewrites, LLVM-23
  MC roundtrip, and 16 adversarial RISC-V traps (x0 hardwired-zero, *w sign-
  extension vs zero-extension, 5-bit vs 6-bit shift masking, Zba/Zbb/Zbs feature
  gating, add.uw operand asymmetry, rolw sign-extension, 12-bit signed immediate
  overflow, shift-sum >= 64).
- Intra-function CFG register + flag liveness, join-label safety, and end-to-end
  LLVM-23 cross-compilation + optimization + MC disassembly roundtrips.
"""

from __future__ import annotations

import os
import unittest

from tools.pare_sail_opt import (
    AArch64SailBackend,
    RV64SailBackend,
    SailOptimizer,
    TargetConfig,
    backend_for_triple,
    compile_ir_to_asm,
    disassemble_bytes,
    validate_asm,
    verify_rewrite,
)


ARM64_ALL_FLAGS = frozenset({"N", "Z", "C", "V"})
ARM64_DEFAULT = TargetConfig(
    triple="aarch64-unknown-linux-gnu",
    cpu="neoverse-v2",
    features=frozenset({"crc", "lse"}),
)
ARM64_CSSC = TargetConfig(
    triple="aarch64-unknown-linux-gnu",
    cpu="neoverse-v2",
    features=frozenset({"crc", "lse", "cssc"}),
)
RV64_BASE = TargetConfig(
    triple="riscv64-unknown-linux-gnu",
    cpu="generic-rv64",
    features=frozenset({"m", "a", "f", "d", "c"}),
)
RV64_BITMANIP = TargetConfig(
    triple="riscv64-unknown-linux-gnu",
    cpu="generic-rv64",
    features=frozenset({"m", "a", "f", "d", "c", "zba", "zbb", "zbs"}),
)


class TestAArch64ValidRewrites(unittest.TestCase):
    """Valid Sail-ARMv8.5-A rewrites verified by Bitwuzla+Z3 and LLVM-23 MC."""

    def setUp(self) -> None:
        self.arm = AArch64SailBackend()

    def _assert_proved(
        self,
        orig: list[str],
        new: list[str],
        live_regs: set[str],
        live_flags: set[str] | None = None,
        config: TargetConfig = ARM64_DEFAULT,
    ):
        cert = verify_rewrite(
            self.arm,
            orig,
            new,
            frozenset(live_regs),
            frozenset(live_flags or ()),
            config=config,
            validate_mc=True,
            require_dual_solver=True,
        )
        self.assertEqual(cert.status, "proved", f"Expected proved, got {cert}")
        self.assertIn("bitwuzla+z3", cert.solver)
        self.assertTrue(cert.mc_validated)
        return cert

    def test_01_shifted_lsr_sub(self) -> None:
        cert = self._assert_proved(
            ["lsr x8, x1, #1", "sub x9, x1, x8"],
            ["sub x9, x1, x1, lsr #1"],
            {"x9"},
        )
        self.assertEqual(cert.mc_bytes_orig, 8)
        self.assertEqual(cert.mc_bytes_new, 4)

    def test_02_shifted_lsl_add_commutative(self) -> None:
        self._assert_proved(
            ["lsl x8, x1, #3", "add x0, x8, x2"],
            ["add x0, x2, x1, lsl #3"],
            {"x0"},
        )

    def test_03_shifted_ror_orr(self) -> None:
        self._assert_proved(
            ["ror x8, x1, #7", "orr x0, x2, x8"],
            ["orr x0, x2, x1, ror #7"],
            {"x0"},
        )

    def test_04_lsr_and_to_ubfx_64_and_32(self) -> None:
        self._assert_proved(
            ["lsr x8, x1, #12", "and x0, x8, #0xff"],
            ["ubfx x0, x1, #12, #8"],
            {"x0"},
        )
        self._assert_proved(
            ["lsr w8, w1, #5", "and w0, w8, #0x1f"],
            ["ubfx w0, w1, #5, #5"],
            {"x0"},
        )

    def test_05_lsl_asr_to_sbfx(self) -> None:
        self._assert_proved(
            ["lsl x8, x1, #48", "asr x0, x8, #56"],
            ["sbfx x0, x1, #8, #8"],
            {"x0"},
        )

    def test_06_lsl_lsr_to_ubfx(self) -> None:
        self._assert_proved(
            ["lsl w8, w1, #16", "lsr w0, w8, #24"],
            ["ubfx w0, w1, #8, #8"],
            {"x0"},
        )

    def test_07_mul_add_sub_neg_fusion(self) -> None:
        self._assert_proved(
            ["mul x8, x1, x2", "add x0, x8, x3"],
            ["madd x0, x1, x2, x3"],
            {"x0"},
        )
        self._assert_proved(
            ["mul x8, x1, x2", "sub x0, x3, x8"],
            ["msub x0, x1, x2, x3"],
            {"x0"},
        )
        self._assert_proved(
            ["mul x8, x1, x2", "neg x0, x8"],
            ["mneg x0, x1, x2"],
            {"x0"},
        )

    def test_08_mvn_bitwise_to_bic_orn_eon(self) -> None:
        self._assert_proved(
            ["mvn x8, x2", "and x0, x1, x8"],
            ["bic x0, x1, x2"],
            {"x0"},
        )
        self._assert_proved(
            ["mvn x8, x2", "orr x0, x1, x8"],
            ["orn x0, x1, x2"],
            {"x0"},
        )
        self._assert_proved(
            ["mvn x8, x2", "eor x0, x1, x8"],
            ["eon x0, x1, x2"],
            {"x0"},
        )

    def test_09_and_cmp0_to_ands_when_only_nz_live(self) -> None:
        self._assert_proved(
            ["and w0, w1, #0xff", "cmp w0, #0"],
            ["ands w0, w1, #0xff"],
            {"x0"},
            {"N", "Z"},
        )

    def test_10_sub_cmp_exact_full_nzcv(self) -> None:
        # When dst does NOT alias Rn/Rm, subs computes exact same NZCV as cmp Rn, Rm!
        self._assert_proved(
            ["sub x0, x1, x2", "cmp x1, x2"],
            ["subs x0, x1, x2"],
            {"x0"},
            set(ARM64_ALL_FLAGS),
        )

    def test_11_and_tst_exact_full_nzcv(self) -> None:
        self._assert_proved(
            ["and x0, x1, x2", "tst x1, x2"],
            ["ands x0, x1, x2"],
            {"x0"},
            set(ARM64_ALL_FLAGS),
        )

    def test_12_redundant_32bit_zext_after_w_op(self) -> None:
        # Sail-ARMv8: writing w0 implicitly zero-extends x0<63:32> = 0.
        self._assert_proved(
            ["add w0, w1, w2", "uxtw x0, w0"],
            ["add w0, w1, w2"],
            {"x0"},
        )
        self._assert_proved(
            ["add w0, w1, w2", "mov w0, w0"],
            ["add w0, w1, w2"],
            {"x0"},
        )
        self._assert_proved(
            ["add w0, w1, w2", "and x0, x0, #0xffffffff"],
            ["add w0, w1, w2"],
            {"x0"},
        )

    def test_13_cset_invert_condition(self) -> None:
        self._assert_proved(
            ["cset w0, lo", "eor w0, w0, #1"],
            ["cset w0, hs"],
            {"x0"},
        )

    def test_14_extr_ror_and_cssc_smax(self) -> None:
        self._assert_proved(
            ["extr x0, x1, x1, #13"],
            ["ror x0, x1, #13"],
            {"x0"},
        )
        self._assert_proved(
            ["rev x0, x1", "rev x0, x0"],
            ["mov x0, x1"],
            {"x0"},
        )
        self._assert_proved(
            ["rbit x0, x1", "rbit x0, x0"],
            ["mov x0, x1"],
            {"x0"},
        )
        self._assert_proved(
            ["cmp x0, x1", "csel x0, x0, x1, gt"],
            ["smax x0, x0, x1"],
            {"x0"},
            config=ARM64_CSSC,
        )


class TestAArch64AdversarialTraps(unittest.TestCase):
    """20 adversarial AArch64 architecture traps that MUST be rejected."""

    def setUp(self) -> None:
        self.arm = AArch64SailBackend()

    def _assert_rejected(
        self,
        orig: list[str],
        new: list[str],
        live_regs: set[str],
        live_flags: set[str] | None = None,
        config: TargetConfig = ARM64_DEFAULT,
        expected_statuses: tuple[str, ...] = ("rejected_smt",),
    ):
        cert = verify_rewrite(
            self.arm,
            orig,
            new,
            frozenset(live_regs),
            frozenset(live_flags or ()),
            config=config,
            validate_mc=True,
            require_dual_solver=True,
        )
        self.assertIn(cert.status, expected_statuses, f"Expected rejection {expected_statuses}, got {cert}")
        return cert

    def test_trap_a01_and_cmp0_live_carry_flag(self) -> None:
        # ands clears C=0, whereas cmp w0, #0 sets C=1!
        cert = self._assert_rejected(
            ["and w0, w1, #0xff", "cmp w0, #0"],
            ["ands w0, w1, #0xff"],
            {"x0"},
            {"C"},
        )
        self.assertIn("flag_C", cert.counterexample["diverging"])

    def test_trap_a02_add_cmp0_live_carry_flag(self) -> None:
        cert = self._assert_rejected(
            ["add x0, x1, x2", "cmp x0, #0"],
            ["adds x0, x1, x2"],
            {"x0"},
            {"C"},
        )
        self.assertIn("flag_C", cert.counterexample["diverging"])

    def test_trap_a03_add_cmp0_live_overflow_flag(self) -> None:
        cert = self._assert_rejected(
            ["add w0, w1, w2", "cmp w0, #0"],
            ["adds w0, w1, w2"],
            {"x0"},
            {"V"},
        )
        self.assertIn("flag_V", cert.counterexample["diverging"])

    def test_trap_a04_sub_cmp0_live_overflow_flag(self) -> None:
        cert = self._assert_rejected(
            ["sub w0, w1, w2", "cmp w0, #0"],
            ["subs w0, w1, w2"],
            {"x0"},
            {"V"},
        )
        self.assertIn("flag_V", cert.counterexample["diverging"])

    def test_trap_a05_clobbering_live_flags_add_vs_adds(self) -> None:
        self._assert_rejected(
            ["add x0, x1, x2"],
            ["adds x0, x1, x2"],
            {"x0"},
            {"Z"},
        )

    def test_trap_a06_arm64_carry_inversion_vs_x86(self) -> None:
        # On ARM64, cmp a, b sets C=1 iff unsigned(a) >= unsigned(b) (hs),
        # OPPOSITE of x86 CF! Confusing hs (C=1) with lo (C=0) must fail.
        self._assert_rejected(
            ["cmp x1, x2", "cset x0, hs"],
            ["cmp x1, x2", "cset x0, lo"],
            {"x0"},
        )

    def test_trap_a07_signed_overflow_v_corner(self) -> None:
        # ge checks (N == V), whereas pl checks (!N). They diverge on signed overflow!
        self._assert_rejected(
            ["cmp x1, x2", "cset x0, ge"],
            ["cmp x1, x2", "cset x0, pl"],
            {"x0"},
        )

    def test_trap_a08_aliasing_sub_cmp_real_world_trap(self) -> None:
        # Real-world trap caught in image-webp: sub w8, w8, #8 ; cmp w8, #8 != subs w8, w8, #8!
        cert = self._assert_rejected(
            ["sub w8, w8, #8", "cmp w8, #8"],
            ["subs w8, w8, #8"],
            {"x8"},
            {"Z"},
        )
        self.assertIn("flag_Z", cert.counterexample["diverging"])

    def test_trap_a09_mov_w0_w0_clears_upper_32_bits(self) -> None:
        # mov w0, w0 is NOT a no-op on 64-bit x0!
        self._assert_rejected(
            ["mov w0, w0"],
            [],
            {"x0"},
        )

    def test_trap_a10_64bit_add_does_not_zero_upper_32(self) -> None:
        self._assert_rejected(
            ["add x0, x1, x2", "and x0, x0, #0xffffffff"],
            ["add x0, x1, x2"],
            {"x0"},
        )

    def test_trap_a11_add_w0_w0_0_not_noop(self) -> None:
        self._assert_rejected(
            ["add w0, w0, #0"],
            [],
            {"x0"},
        )

    def test_trap_a12_sp_illegal_in_shifted_sub(self) -> None:
        # Register 31 in shifted-register sub (lsr #3 or lsl #5 > 4) is XZR, NEVER SP!
        self._assert_rejected(
            ["mov x13, sp", "sub x13, x13, x1, lsr #3"],
            ["sub x13, sp, x1, lsr #3"],
            {"x13"},
            expected_statuses=("rejected_unsupported", "rejected_mc"),
        )
        self.assertFalse(validate_asm(["sub x13, sp, x1, lsr #3"], ARM64_DEFAULT).ok)
        self.assertFalse(validate_asm(["sub x13, sp, x1, lsl #5"], ARM64_DEFAULT).ok)

    def test_trap_a13_sp_illegal_as_adds_rd(self) -> None:
        # Rd=31 in adds is XZR, NOT SP!
        self._assert_rejected(
            ["add sp, sp, #16"],
            ["adds sp, sp, #16"],
            {"sp"},
            expected_statuses=("rejected_unsupported", "rejected_mc"),
        )
        mc = validate_asm(["adds sp, sp, #16"], ARM64_DEFAULT)
        self.assertFalse(mc.ok)

    def test_trap_a14_sp_illegal_as_logical_imm_rn(self) -> None:
        # Rn=31 in logical immediate is XZR, NOT SP!
        self._assert_rejected(
            ["mov x0, sp", "and x0, x0, #0xff"],
            ["and x0, sp, #0xff"],
            {"x0"},
            expected_statuses=("rejected_unsupported", "rejected_mc"),
        )
        mc = validate_asm(["and x0, sp, #0xff"], ARM64_DEFAULT)
        self.assertFalse(mc.ok)

    def test_trap_a15_xzr_writes_discarded_not_sp(self) -> None:
        self._assert_rejected(
            ["add xzr, x1, x2", "mov x0, sp"],
            ["add sp, x1, x2", "mov x0, sp"],
            {"x0", "sp"},
        )

    def test_trap_a16_non_contiguous_mask_not_ubfx(self) -> None:
        # 0x3ffc clears bits 0..1, so NOT equivalent to ubfx!
        self._assert_rejected(
            ["lsr x0, x1, #4", "and x0, x0, #0x3ffc"],
            ["ubfx x0, x1, #4, #14"],
            {"x0"},
        )

    def test_trap_a17_bfi_reads_destination_bits(self) -> None:
        # Removing prior mov x0, #0 leaves arbitrary bits outside [15:8]!
        self._assert_rejected(
            ["mov x0, #0", "bfi x0, x1, #8, #8"],
            ["bfi x0, x1, #8, #8"],
            {"x0"},
        )

    def test_trap_a18_cssc_feature_gating(self) -> None:
        # smax requires +cssc; must be rejected on ARM64_DEFAULT!
        self._assert_rejected(
            ["cmp x0, x1", "csel x0, x0, x1, gt"],
            ["smax x0, x0, x1"],
            {"x0"},
            config=ARM64_DEFAULT,
            expected_statuses=("rejected_feature",),
        )
        mc = validate_asm(["smax x0, x0, x1"], ARM64_DEFAULT)
        self.assertFalse(mc.ok)

    def test_trap_a19_invalid_logical_bitmask_imm_mc_rejected(self) -> None:
        # 5 (0b101) cannot be encoded as an AArch64 logical immediate!
        self._assert_rejected(
            ["mov x8, #5", "and x0, x1, x8"],
            ["and x0, x1, #5"],
            {"x0"},
            expected_statuses=("rejected_mc",),
        )

    def test_trap_a20_live_intermediate_reg_clobbered(self) -> None:
        # x8 is live-out, so fusing lsl x8 + add x0 would lose x8!
        self._assert_rejected(
            ["lsl x8, x1, #2", "add x0, x2, x8"],
            ["add x0, x2, x1, lsl #2"],
            {"x0", "x8"},
        )


class TestRV64ValidRewrites(unittest.TestCase):
    """Valid Sail-RISC-V (RV64IM + Zba/Zbb/Zbs) rewrites verified by Bitwuzla+Z3 & MC."""

    def setUp(self) -> None:
        self.rv = RV64SailBackend()

    def _assert_proved(
        self,
        orig: list[str],
        new: list[str],
        live_regs: set[str],
        config: TargetConfig = RV64_BITMANIP,
    ):
        cert = verify_rewrite(
            self.rv,
            orig,
            new,
            frozenset(live_regs),
            config=config,
            validate_mc=True,
            require_dual_solver=True,
        )
        self.assertEqual(cert.status, "proved", f"Expected proved, got {cert}")
        self.assertIn("bitwuzla+z3", cert.solver)
        self.assertTrue(cert.mc_validated)
        return cert

    def test_01_zba_sh1_sh2_sh3_add(self) -> None:
        self._assert_proved(["slli t0, a0, 1", "add a0, a1, t0"], ["sh1add a0, a0, a1"], {"x10"})
        self._assert_proved(["slli t0, a0, 2", "add a0, t0, a1"], ["sh2add a0, a0, a1"], {"x10"})
        self._assert_proved(["slli t0, a0, 3", "add a0, a1, t0"], ["sh3add a0, a0, a1"], {"x10"})

    def test_02_zba_add_uw_slli_uw_zext_w(self) -> None:
        self._assert_proved(["zext.w t0, a0", "add a0, t0, a1"], ["add.uw a0, a0, a1"], {"x10"})
        self._assert_proved(["zext.w t0, a0", "slli a0, t0, 5"], ["slli.uw a0, a0, 5"], {"x10"})
        self._assert_proved(["slli a0, a1, 32", "srli a0, a0, 32"], ["zext.w a0, a1"], {"x10"})

    def test_03_zbb_andn_orn_xnor(self) -> None:
        self._assert_proved(["not t0, a1", "and a0, a0, t0"], ["andn a0, a0, a1"], {"x10"})
        self._assert_proved(["not t0, a1", "or a0, a0, t0"], ["orn a0, a0, a1"], {"x10"})
        self._assert_proved(["xori t0, a1, -1", "xor a0, a0, t0"], ["xnor a0, a0, a1"], {"x10"})

    def test_04_zbb_sext_zext_extensions(self) -> None:
        self._assert_proved(["slli a0, a1, 56", "srai a0, a0, 56"], ["sext.b a0, a1"], {"x10"})
        self._assert_proved(["slli a0, a1, 48", "srai a0, a0, 48"], ["sext.h a0, a1"], {"x10"})
        self._assert_proved(["slli a0, a1, 48", "srli a0, a0, 48"], ["zext.h a0, a1"], {"x10"})

    def test_05_zbb_rotate_and_rev8(self) -> None:
        self._assert_proved(
            ["slli t0, a1, 51", "srli t1, a1, 13", "or a0, t0, t1"],
            ["rori a0, a1, 13"],
            {"x10"},
        )
        self._assert_proved(["rev8 a0, a1", "rev8 a0, a0"], ["mv a0, a1"], {"x10"})

    def test_06_zbs_bext_and_bexti(self) -> None:
        self._assert_proved(["srli a0, a1, 17", "andi a0, a0, 1"], ["bexti a0, a1, 17"], {"x10"})
        self._assert_proved(["srl a0, a1, a2", "andi a0, a0, 1"], ["bext a0, a1, a2"], {"x10"})
        self._assert_proved(["slli a0, a1, 50", "srli a0, a0, 63"], ["bexti a0, a1, 13"], {"x10"})

    def test_07_zbs_bset_binv_bclr_dynamic(self) -> None:
        self._assert_proved(
            ["li t0, 1", "sll t0, t0, a2", "or a0, a1, t0"],
            ["bset a0, a1, a2"],
            {"x10"},
        )
        self._assert_proved(
            ["li t0, 1", "sll t0, t0, a2", "xor a0, a1, t0"],
            ["binv a0, a1, a2"],
            {"x10"},
        )
        self._assert_proved(
            ["li t0, 1", "sll t0, t0, a2", "andn a0, a1, t0"],
            ["bclr a0, a1, a2"],
            {"x10"},
        )

    def test_08_zbs_bseti_binvi_large_single_bit(self) -> None:
        # 65536 = 1 << 16 exceeds 12-bit ori immediate, but fits bseti!
        self._assert_proved(["li t0, 65536", "or a0, a1, t0"], ["bseti a0, a1, 16"], {"x10"})
        self._assert_proved(["li t0, 65536", "xor a0, a1, t0"], ["binvi a0, a1, 16"], {"x10"})

    def test_09_redundant_sext_w_after_w_ops(self) -> None:
        for op in (
            "addw a0, a1, a2",
            "subw a0, a1, a2",
            "addiw a0, a1, 7",
            "sllw a0, a1, a2",
            "srlw a0, a1, a2",
            "sraw a0, a1, a2",
            "mulw a0, a1, a2",
            "rolw a0, a1, a2",
            "rorw a0, a1, a2",
        ):
            self._assert_proved([op, "sext.w a0, a0"], [op], {"x10"})

    def test_10_li_alu_immediate_folding(self) -> None:
        self._assert_proved(["li t0, 32", "add a0, a1, t0"], ["addi a0, a1, 32"], {"x10"})
        self._assert_proved(["li t0, 100", "sub a0, a1, t0"], ["addi a0, a1, -100"], {"x10"})
        self._assert_proved(["li t0, -16", "or a0, a1, t0"], ["ori a0, a1, -16"], {"x10"})
        self._assert_proved(["li t0, 5", "sll a0, a1, t0"], ["slli a0, a1, 5"], {"x10"})

    def test_11_chained_immediates_and_shifts(self) -> None:
        self._assert_proved(["addi a0, a1, 10", "addi a0, a0, -4"], ["addi a0, a1, 6"], {"x10"})
        self._assert_proved(["slli a0, a1, 3", "slli a0, a0, 4"], ["slli a0, a1, 7"], {"x10"})
        self._assert_proved(["srli a0, a1, 5", "srli a0, a0, 6"], ["srli a0, a1, 11"], {"x10"})
        self._assert_proved(["andi a0, a1, 255", "andi a0, a0, 15"], ["andi a0, a1, 15"], {"x10"})

    def test_12_dead_write_to_x0_eliminated(self) -> None:
        self._assert_proved(["add zero, a0, a1"], [], {"x0", "x10", "x11"})

    def test_13_copy_propagation_and_direct_dst(self) -> None:
        self._assert_proved(["mv a4, sp", "add a4, a4, s5"], ["add a4, sp, s5"], {"x14"})
        self._assert_proved(["add s7, s7, s5", "mv a0, s7"], ["add a0, s7, s5"], {"x10"})

    def test_14_mc_disassembly_roundtrip_both_isas(self) -> None:
        res_arm = validate_asm(["add x0, x1, x2, lsl #3", "ubfx x0, x0, #4, #8"], ARM64_DEFAULT)
        self.assertTrue(res_arm.ok)
        self.assertEqual(res_arm.text_size, 8)
        dis_arm = disassemble_bytes(res_arm.text_bytes, ARM64_DEFAULT)
        self.assertEqual(len(dis_arm), 2)
        self.assertTrue(dis_arm[0].startswith("add"))
        self.assertTrue(dis_arm[1].startswith("ubfx"))

        res_rv = validate_asm(["sh2add a0, a1, a2", "andn a0, a0, a3", "bexti a0, a0, 7"], RV64_BITMANIP)
        self.assertTrue(res_rv.ok)
        self.assertEqual(res_rv.text_size, 12)
        dis_rv = disassemble_bytes(res_rv.text_bytes, RV64_BITMANIP)
        self.assertEqual(len(dis_rv), 3)
        self.assertTrue(dis_rv[0].startswith("sh2add"))
        self.assertTrue(dis_rv[1].startswith("andn"))
        self.assertTrue(dis_rv[2].startswith("bexti"))


class TestRV64AdversarialTraps(unittest.TestCase):
    """16 adversarial RISC-V architecture traps that MUST be rejected."""

    def setUp(self) -> None:
        self.rv = RV64SailBackend()

    def _assert_rejected(
        self,
        orig: list[str],
        new: list[str],
        live_regs: set[str],
        config: TargetConfig = RV64_BITMANIP,
        expected_statuses: tuple[str, ...] = ("rejected_smt",),
    ):
        cert = verify_rewrite(
            self.rv,
            orig,
            new,
            frozenset(live_regs),
            config=config,
            validate_mc=True,
            require_dual_solver=True,
        )
        self.assertIn(cert.status, expected_statuses, f"Expected rejection {expected_statuses}, got {cert}")
        return cert

    def test_trap_r01_x0_hardwired_zero_arith(self) -> None:
        self._assert_rejected(
            ["addi zero, a0, 1", "add a1, zero, a2"],
            ["addi a1, a0, 1"],
            {"x11"},
        )

    def test_trap_r02_x0_hardwired_zero_li(self) -> None:
        self._assert_rejected(
            ["li zero, 42", "mv a0, zero"],
            ["li a0, 42"],
            {"x10"},
        )

    def test_trap_r03_wop_sign_extends_not_zero_extends(self) -> None:
        # CRITICAL: RV64 *w ops SIGN-extend bit 31 across bits 63..32!
        # Unlike ARM64 W-regs / x86-64 32-bit regs, zext.w after addw is NOT redundant!
        self._assert_rejected(
            ["addw a0, a1, a2", "zext.w a0, a0"],
            ["addw a0, a1, a2"],
            {"x10"},
        )

    def test_trap_r04_64bit_add_sext_w_not_redundant(self) -> None:
        self._assert_rejected(
            ["add a0, a1, a2", "sext.w a0, a0"],
            ["add a0, a1, a2"],
            {"x10"},
        )

    def test_trap_r05_5bit_vs_6bit_shift_mask_sllw(self) -> None:
        # sllw masks shift amount by 31 (5 bits); sll masks by 63 (6 bits)!
        # Diverges whenever bit 5 of a2 is 1 (e.g., a2 = 32)!
        cert = self._assert_rejected(
            ["sllw a0, a1, a2"],
            ["sll a0, a1, a2", "sext.w a0, a0"],
            {"x10"},
        )
        self.assertIn("x10", cert.counterexample["diverging"])

    def test_trap_r06_5bit_vs_6bit_shift_mask_srlw(self) -> None:
        self._assert_rejected(
            ["srlw a0, a1, a2"],
            ["srl a0, a1, a2", "sext.w a0, a0"],
            {"x10"},
        )

    def test_trap_r07_zba_feature_gating(self) -> None:
        self._assert_rejected(
            ["slli t0, a0, 2", "add a0, t0, a1"],
            ["sh2add a0, a0, a1"],
            {"x10"},
            config=RV64_BASE,
            expected_statuses=("rejected_feature",),
        )
        mc = validate_asm(["sh2add a0, a0, a1"], RV64_BASE)
        self.assertFalse(mc.ok)

    def test_trap_r08_zbb_feature_gating(self) -> None:
        self._assert_rejected(
            ["not t0, a1", "and a0, a0, t0"],
            ["andn a0, a0, a1"],
            {"x10"},
            config=RV64_BASE,
            expected_statuses=("rejected_feature",),
        )
        mc = validate_asm(["andn a0, a0, a1"], RV64_BASE)
        self.assertFalse(mc.ok)

    def test_trap_r09_zbs_feature_gating(self) -> None:
        self._assert_rejected(
            ["srli a0, a0, 5", "andi a0, a0, 1"],
            ["bexti a0, a0, 5"],
            {"x10"},
            config=RV64_BASE,
            expected_statuses=("rejected_feature",),
        )
        mc = validate_asm(["bexti a0, a0, 5"], RV64_BASE)
        self.assertFalse(mc.ok)

    def test_trap_r10_add_uw_zero_extends_rs1_only_not_rs2(self) -> None:
        # Swapping rs1 and rs2 in add.uw is UNSOUND because only rs1 is zero-extended!
        self._assert_rejected(
            ["zext.w t0, a1", "add a0, a0, t0"],
            ["add.uw a0, a0, a1"],
            {"x10"},
        )

    def test_trap_r11_add_uw_vs_addw(self) -> None:
        self._assert_rejected(
            ["add.uw a0, a1, a2"],
            ["addw a0, a1, a2"],
            {"x10"},
        )

    def test_trap_r12_rolw_sign_extends_not_zero_extends(self) -> None:
        self._assert_rejected(
            ["rolw a0, a1, a2", "zext.w a0, a0"],
            ["rolw a0, a1, a2"],
            {"x10"},
        )

    def test_trap_r13_simm12_negation_overflow_neg2048(self) -> None:
        # -(-2048) = +2048 overflows signed 12-bit [-2048, 2047]!
        self._assert_rejected(
            ["li t0, -2048", "sub a0, a1, t0"],
            ["addi a0, a1, 2048"],
            {"x10"},
            expected_statuses=("rejected_unsupported", "rejected_mc"),
        )

    def test_trap_r14_chained_slli_sum_ge_64_trap(self) -> None:
        # 40 + 30 = 70 >= 64 -> result is 0, NOT a1 << (70 % 64)!
        self._assert_rejected(
            ["slli a0, a1, 40", "slli a0, a0, 30"],
            ["slli a0, a1, 6"],
            {"x10"},
        )

    def test_trap_r15_signed_min_vs_unsigned_minu(self) -> None:
        self._assert_rejected(
            ["min a0, a1, a2"],
            ["minu a0, a1, a2"],
            {"x10"},
        )

    def test_trap_r16_live_intermediate_reg_clobbered(self) -> None:
        self._assert_rejected(
            ["slli t0, a0, 2", "add a1, a2, t0"],
            ["sh2add a1, a0, a2"],
            {"x5", "x11"},
        )


class TestCFGLivenessAndEndToEnd(unittest.TestCase):
    """End-to-end CFG liveness, block boundary safety, and LLVM-23 cross-compilation."""

    def test_cfg_arm64_flag_liveness_controls_and_cmp_fusion(self) -> None:
        arm = AArch64SailBackend()
        opt = SailOptimizer(arm, config=ARM64_DEFAULT)

        # Case 1: followed by b.eq (reads ONLY Z) -> MUST fuse to ands!
        asm_eq = """\
\t.text
\t.type f_eq,@function
f_eq:
\tand w0, w1, #0xff
\tcmp w0, #0
\tb.eq .L1
\tmov w0, #1
.L1:
\tret
\t.size f_eq, .-f_eq
"""
        res_eq = opt.optimize_assembly(asm_eq)
        self.assertEqual(res_eq.rewrites_applied, 1)
        self.assertIn("ands w0, w1, #0xff", res_eq.optimized_asm)
        self.assertNotIn("cmp w0, #0", res_eq.optimized_asm)

        # Case 2: followed by b.hs (reads C!) -> MUST NOT fuse!
        asm_hs = """\
\t.text
\t.type f_hs,@function
f_hs:
\tand w0, w1, #0xff
\tcmp w0, #0
\tb.hs .L2
\tmov w0, #1
.L2:
\tret
\t.size f_hs, .-f_hs
"""
        res_hs = opt.optimize_assembly(asm_hs)
        self.assertEqual(res_hs.rewrites_applied, 0)
        self.assertIn("cmp w0, #0", res_hs.optimized_asm)

    def test_cfg_join_label_prevents_cross_block_fusion(self) -> None:
        rv = RV64SailBackend()
        opt = SailOptimizer(rv, config=RV64_BITMANIP)
        # .Ljoin is a jump target: slli before .Ljoin MUST NOT fuse with add after .Ljoin!
        asm = """\
\t.text
\t.type f_join,@function
f_join:
\tbnez a2, .Ljoin
\tslli t0, a0, 2
.Ljoin:
\tadd a0, a1, t0
\tret
\t.size f_join, .-f_join
"""
        res = opt.optimize_assembly(asm)
        self.assertEqual(res.rewrites_applied, 0)
        self.assertIn("slli t0, a0, 2", res.optimized_asm)

    def test_cfg_rv64_loop_backedge_liveness(self) -> None:
        rv = RV64SailBackend()
        opt = SailOptimizer(rv, config=RV64_BITMANIP)
        # Inside loop, t0 is dead after add -> fuses to sh2add!
        asm_dead = """\
\t.text
\t.type f_loop_dead,@function
f_loop_dead:
.Lloop:
\tslli t0, a0, 2
\tadd a1, a1, t0
\taddi a2, a2, -1
\tbnez a2, .Lloop
\tmv a0, a1
\tret
\t.size f_loop_dead, .-f_loop_dead
"""
        res_dead = opt.optimize_assembly(asm_dead)
        self.assertEqual(res_dead.rewrites_applied, 1)
        self.assertIn("sh2add a1, a0, a1", res_dead.optimized_asm)

        # If t0 is read in the loop exit, it is LIVE after add -> MUST NOT fuse!
        asm_live = """\
\t.text
\t.type f_loop_live,@function
f_loop_live:
.Lloop:
\tslli t0, a0, 2
\tadd a1, a1, t0
\taddi a2, a2, -1
\tbnez a2, .Lloop
\tadd a0, a1, t0
\tret
\t.size f_loop_live, .-f_loop_live
"""
        res_live = opt.optimize_assembly(asm_live)
        self.assertEqual(res_live.rewrites_applied, 0)
        self.assertNotIn("sh2add", res_live.optimized_asm)

    def test_end_to_end_llvm23_fixture_cross_compile_and_optimize(self) -> None:
        fixture = os.path.join(os.path.dirname(__file__), "llvm_fixtures", "count.ll")
        with open(fixture, "r", encoding="utf-8") as fh:
            ir_text = fh.read()

        # Cross-compile count.ll to both AArch64 and RV64 via LLVM-23
        arm_asm = compile_ir_to_asm(ir_text, ARM64_DEFAULT)
        rv_asm = compile_ir_to_asm(ir_text, RV64_BASE)
        self.assertIn("ret", arm_asm)
        self.assertIn("ret", rv_asm)

        arm_opt = SailOptimizer(AArch64SailBackend(), config=ARM64_DEFAULT)
        arm_res = arm_opt.optimize_assembly(arm_asm)
        self.assertGreater(arm_res.insns_scanned, 0)
        self.assertEqual(arm_res.rejected_smt, 0)
        self.assertEqual(arm_res.rejected_mc, 0)

        rv_opt = SailOptimizer(RV64SailBackend(), config=RV64_BITMANIP)
        rv_res = rv_opt.optimize_assembly(rv_asm)
        self.assertGreater(rv_res.insns_scanned, 0)
        self.assertEqual(rv_res.rejected_smt, 0)
        self.assertEqual(rv_res.rejected_mc, 0)

    def test_backend_for_triple_routing(self) -> None:
        self.assertIsInstance(backend_for_triple("aarch64-unknown-linux-gnu"), AArch64SailBackend)
        self.assertIsInstance(backend_for_triple("arm64-apple-darwin"), AArch64SailBackend)
        self.assertIsInstance(backend_for_triple("riscv64-unknown-linux-gnu"), RV64SailBackend)
        self.assertIsInstance(backend_for_triple("riscv64gc-unknown-linux-gnu"), RV64SailBackend)
        with self.assertRaises(ValueError):
            backend_for_triple("mips64-unknown-linux-gnu")

    def test_dual_solver_and_mc_cert_fields(self) -> None:
        rv = RV64SailBackend()
        cert = verify_rewrite(
            rv,
            ["slli t0, a0, 3", "add a1, a2, t0"],
            ["sh3add a1, a0, a2"],
            frozenset({"x11"}),
            config=RV64_BITMANIP,
        )
        self.assertEqual(cert.status, "proved")
        self.assertEqual(cert.solver, "bitwuzla+z3")
        self.assertTrue(cert.mc_validated)
        self.assertEqual(cert.insn_delta, 1)
        self.assertGreater(cert.mc_bytes_orig, 0)
        self.assertGreater(cert.mc_bytes_new, 0)


if __name__ == "__main__":
    unittest.main()
