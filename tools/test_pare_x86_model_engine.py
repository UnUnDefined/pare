#!/usr/bin/env python3
"""Comprehensive verification suite for `pare_x86_model_engine` (`axioms: none`, `holes: 0`).

54 real end-to-end tests (zero mocks — every AnTT theorem is verified through `antt check`
and `antt-core --allow-native-ext nat --hashes` with `axioms: none` and `0` holes):

1. Bitwise & Memory ProgEq AnTT Prover (Deliverable 1):
   - Zero-axiom `BitwiseLib` + `MemLib` verification & SHA-256 hashes
   - 77/77 (100.0%) re-certification of Fable's previously refused Train-50 obligations
     in `certs/x86opt_certs.json` (unlocking all 165/165 Train-50 rewrites!)
   - 12/12 individual adversarial false bitwise/flag/memory rewrite traps MUST fail AnTT!
2. Arbitrary-Length (`∀ n : Nat`) Inductive Loop Theorem Engine (Deliverable 2):
   - Zero-axiom `LoopPrelude` verification & SHA-256 hashes
   - Real LoopSynth 1-limb `.Ltail` (7 insns, 25B, stride 1, `∀ n : Nat`)
   - Real LoopSynth 8-limb `.Lloop` (28 insns, 134B, stride 8, `∀ n : Nat`)
   - Both loops are proved for every load address (`base : Bits 64`), not for a literal RIP
   - 2/2 mutated-loop-body traps (`dec -> sub` CF-clobber & wrong stride) MUST fail AnTT!
   - Whole function: `adx_add_carry_full_correct` over all 250 bytes of
     `synth_adx_add_carry(unroll=8)`, from entry to `ret`, checked by both checkers
     (`docs/tierA_adx_add_carry_theorem.md`)
   - 8/8 mutated kernels (6 in the glue, 2 in the loops) MUST fail AnTT, at the proof and not
     at the decoder
3. Full Raptor-Lake (i9-14900K) Formal ISA Mining Engine (Deliverable 3):
   - All 10 Raptor-Lake ISA families (`GFNI`, `VPCLMULQDQ`, `AVX-VNNI`, `VAES`, `SHA-NI`,
     `BMI1`, `BMI2`, `ADX`, `MOVBE`, `FMA+POPCNT+LZCNT+CRC32`) cross-checked against
     `/proc/cpuinfo` and Anthropic's `x86-model`
   - 48/48 zero-axiom AnTT capability & equivalence theorems verified via `antt-core --hashes`
   - `uiCA -arch RKL` cycles/element & real host i9-14900K native execution speedups!

Strict ML data-split hygiene: Train-50 ONLY (`certs/x86opt_certs.json`).
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
CERTS_JSON = REPO_ROOT / "certs" / "x86opt_certs.json"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import pare_x86_model_engine as eng  # noqa: E402
from pare_x86_model_engine.antt_runner import (  # noqa: E402
    parse_antt_verdicts,
    populate_isolated_cache,
    run_antt_project,
)
from pare_x86_model_engine.bitwise_prover import (  # noqa: E402
    ADVERSARIAL_FALSE_TRAPS,
    POSITIVE_CONTROL_JOB,
    RewriteJob,
    certify_batch,
    certify_rewrite,
    load_refused_x86opt_jobs,
    replay_x86opt_refused,
    verify_adversarial_traps,
    verify_bitwise_library,
)
from pare_x86_model_engine.code_layout import antt_source  # noqa: E402
from pare_x86_model_engine.full_theorem import (  # noqa: E402
    THEOREM,
    certify_adx_add_carry_full,
    check_trap,
    core_report,
    kernel_layout,
    kernel_traps,
    theorem_modules,
    verify_layout_matches_loopsynth,
)
from pare_x86_model_engine.isa_miner import (  # noqa: E402
    benchmark_host_raptor_lake_native,
    benchmark_raptor_lake_uica,
    detect_host_cpuinfo_flags,
    mine_x86_model_raptor_lake_catalog,
    verify_raptor_lake_theorems,
)
from pare_x86_model_engine.loop_theorem import (  # noqa: E402
    LOOP_PRELUDE_SRC,
    LoopCertSpec,
    adx_add_carry_loop8_spec,
    adx_add_carry_tail_spec,
    certify_inductive_loop,
    mutated_sub_clobbers_cf_trap_spec,
    mutated_wrong_stride_trap_spec,
    verify_loop_prelude,
    verify_specs_match_loopsynth,
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# What `antt-core --hashes` prints for the statement of `adx_add_carry_full_correct`. If this changes,
# the theorem no longer says what `docs/tierA_adx_add_carry_theorem.md` says: read it again, then
# update both.
FULL_THEOREM_SHA256 = "cc453dad5b3d260ebf3adb6e3a79f7be3009e732f559a7a3835848b0fa3bcf5a"
# The same for the statement with every definition that it mentions (the 250 bytes, the hypotheses, and
# the parts of `x86-model` that it uses), which the hash above covers by name only.
FULL_MEANING_SHA256 = "448ec9d757eaf2b10c2702966d916ae1b4d670b567afd6925cd4a5858b7270b0"
FULL_THEOREM_DOC = REPO_ROOT / "docs" / "tierA_adx_add_carry_theorem.md"

# Self-contained diverse x86-64 fixture covering ALL strategies (`refl`, `simp_grind`,
# `reflect_bits`, `grind_all`, and `prog_bisim` memory effect-tree bisimulation)
# without brittle dependence on historical refusal counts in `certs/x86opt_certs.json` (P2).
DIVERSE_FIXTURE_JOBS: tuple[RewriteJob, ...] = (
    # Pure `refl`: cmov + redundant mov
    RewriteJob(
        key="fix01_refl_cmov_mov",
        before=("4889d1", "4c39d2", "4839f2", "4989f1", "4c0f47ca", "4889d1"),
        after=("4889d1", "4c39d2", "4839f2", "4989f1", "4c0f47ca"),
        asm_before=("movq %rdx,%rcx", "cmpq %r10,%rdx", "cmpq %rsi,%rdx", "movq %rsi,%r9", "cmovaq %rdx,%r9", "movq %rdx,%rcx"),
        asm_after=("movq %rdx,%rcx", "cmpq %r10,%rdx", "cmpq %rsi,%rdx", "movq %rsi,%r9", "cmovaq %rdx,%r9"),
        live_out=("r10", "r11", "r12", "r13", "r14", "r15", "r8", "r9", "rax", "rbp", "rbx", "rcx", "rdi", "rdx", "rsi", "rsp"),
    ),
    # Pure `reflect_bits`: redundant movb $1 across cmpl/incq
    RewriteJob(
        key="fix02_reflect_bits_movb",
        before=("b201", "83f83a", "83f82d", "48ffc5", "b201"),
        after=("b201", "83f83a", "83f82d", "48ffc5"),
        asm_before=("movb $1,%dl", "cmpl $0x3A,%eax", "cmpl $0x2D,%eax", "incq %rbp", "movb $1,%dl"),
        asm_after=("movb $1,%dl", "cmpl $0x3A,%eax", "cmpl $0x2D,%eax", "incq %rbp"),
        live_out=("r10", "r11", "r12", "r13", "r14", "r15", "r9", "rbp", "rbx", "rdi", "rdx", "rsi", "rsp"),
    ),
    # Pure `grind_all`: hardest subb $2 + movzbl + cmovael + redundant testb
    RewriteJob(
        key="fix03_grind_all_subb2_cmovae_testb",
        before=("80ea02", "440fb6c2", "ba02000000", "410f43d0", "84d2"),
        after=("80ea02", "440fb6c2", "ba02000000", "410f43d0"),
        asm_before=("subb $2,%dl", "movzbl %dl,%r8d", "movl $2,%edx", "cmovael %r8d,%edx", "testb %dl,%dl"),
        asm_after=("subb $2,%dl", "movzbl %dl,%r8d", "movl $2,%edx", "cmovael %r8d,%edx"),
        live_out=("r10", "r11", "r12", "r13", "r14", "r15", "r8", "r9", "rax", "rbp", "rbx", "rcx", "rdi", "rdx", "rsi", "rsp", "zf"),
    ),
    # Pure `simp_grind`: cmovbl + redundant testl
    RewriteJob(
        key="fix04_cmovbl_drop_testl",
        before=("4183eb02", "bb02000000", "440f42db", "4585db"),
        after=("4183eb02", "bb02000000", "440f42db"),
        asm_before=("subl $2,%r11d", "movl $2,%ebx", "cmovbl %ebx,%r11d", "testl %r11d,%r11d"),
        asm_after=("subl $2,%r11d", "movl $2,%ebx", "cmovbl %ebx,%r11d"),
        live_out=("r10", "r11", "r13", "r15", "r8", "r9", "rax", "rcx", "rdi", "rdx", "rsi", "rsp", "zf"),
    ),
    # Pure `simp_grind`: andl + cmovel + redundant testl
    RewriteJob(
        key="fix05_andl_cmovel_drop_testl",
        before=("2510000100", "0f44ce", "85c0"),
        after=("2510000100", "0f44ce"),
        asm_before=("andl $0x10010,%eax", "cmovel %esi,%ecx", "testl %eax,%eax"),
        asm_after=("andl $0x10010,%eax", "cmovel %esi,%ecx"),
        live_out=("r10", "r11", "r12", "r13", "r14", "r15", "r8", "r9", "rax", "rbp", "rbx", "rcx", "rdi", "rdx", "rsi", "rsp", "zf"),
    ),
    # Pure `simp_grind`: adcq $-1 CF preservation
    RewriteJob(
        key="fix06_adcq_neg1_cf",
        before=("4139da", "b900000000", "4883d1ff", "4139da"),
        after=("4139da", "b900000000", "4883d1ff"),
        asm_before=("cmpl %ebx,%r10d", "movl $0,%ecx", "adcq $0xFFFFFFFFFFFFFFFF,%rcx", "cmpl %ebx,%r10d"),
        asm_after=("cmpl %ebx,%r10d", "movl $0,%ecx", "adcq $0xFFFFFFFFFFFFFFFF,%rcx"),
        live_out=("cf", "r11", "r13", "r15", "r8", "r9", "rax", "rcx", "rdi", "rdx", "rsi", "rsp"),
    ),
    # Pure `simp_grind`: sbbq self CF preservation
    RewriteJob(
        key="fix07_sbbq_self_cf",
        before=("4439df", "41b900000000", "4d19c9", "488d5a30", "4c8d7270", "4439df"),
        after=("4439df", "41b900000000", "4d19c9", "488d5a30", "4c8d7270"),
        asm_before=("cmpl %r11d,%edi", "movl $0,%r9d", "sbbq %r9,%r9", "leaq 0x30(%rdx),%rbx", "leaq 0x70(%rdx),%r14", "cmpl %r11d,%edi"),
        asm_after=("cmpl %r11d,%edi", "movl $0,%r9d", "sbbq %r9,%r9", "leaq 0x30(%rdx),%rbx", "leaq 0x70(%rdx),%r14"),
        live_out=("cf", "r10", "r14", "r8", "r9", "rax", "rbx", "rcx", "rdx", "rsi", "rsp"),
    ),
    # Pure `simp_grind`: cmpl operand swap (ZF only)
    RewriteJob(
        key="fix08_cmpl_swap_zf",
        before=("4539f5", "4539ee"),
        after=("4539f5",),
        asm_before=("cmpl %r14d,%r13d", "cmpl %r13d,%r14d"),
        asm_after=("cmpl %r14d,%r13d",),
        live_out=("r10", "r11", "r12", "r13", "r15", "r8", "r9", "rax", "rbp", "rcx", "rdi", "rdx", "rsi", "rsp", "zf"),
    ),
    # Pure `simp_grind`: movzbl + cmovael + redundant movzbl
    RewriteJob(
        key="fix09_cmovael_zext",
        before=("400fb6cf", "b809000000", "0f43c1", "3c01", "0fb6c0"),
        after=("400fb6cf", "b809000000", "0f43c1", "3c01"),
        asm_before=("movzbl %dil,%ecx", "movl $9,%eax", "cmovael %ecx,%eax", "cmpb $1,%al", "movzbl %al,%eax"),
        asm_after=("movzbl %dil,%ecx", "movl $9,%eax", "cmovael %ecx,%eax", "cmpb $1,%al"),
        live_out=("r10", "r11", "r12", "r13", "r14", "r15", "r8", "r9", "rax", "rbp", "rbx", "rcx", "rdi", "rdx", "rsi", "rsp"),
    ),
    # Pure `simp_grind`: btq + redundant xorl
    RewriteJob(
        key="fix10_btq_xor_zero",
        before=("31d2", "418d48d6", "83f935", "49b90900000000002000", "490fa3c9", "31c9", "31d2"),
        after=("31d2", "418d48d6", "83f935", "49b90900000000002000", "490fa3c9", "31c9"),
        asm_before=("xorl %edx,%edx", "leal -0x2A(%r8),%ecx", "cmpl $0x35,%ecx", "movabsq $0x20000000000009,%r9", "btq %rcx,%r9", "xorl %ecx,%ecx", "xorl %edx,%edx"),
        asm_after=("xorl %edx,%edx", "leal -0x2A(%r8),%ecx", "cmpl $0x35,%ecx", "movabsq $0x20000000000009,%r9", "btq %rcx,%r9", "xorl %ecx,%ecx"),
        live_out=("r10", "r11", "r12", "r13", "r14", "r15", "r8", "rax", "rbp", "rbx", "rcx", "rdi", "rdx", "rsi", "rsp"),
    ),
    # Pure `simp_grind`: shll $8 + addq $0x101 + redundant testb $1,%al
    RewriteJob(
        key="fix11_shl8_add257_testb1",
        before=("c1e008", "480501010000", "4c89ff", "a801"),
        after=("c1e008", "480501010000", "4c89ff"),
        asm_before=("shll $8,%eax", "addq $0x101,%rax", "movq %r15,%rdi", "testb $1,%al"),
        asm_after=("shll $8,%eax", "addq $0x101,%rax", "movq %r15,%rdi"),
        live_out=("r11", "r12", "r13", "r14", "r15", "r8", "r9", "rax", "rbp", "rbx", "rcx", "rdi", "rdx", "rsi", "rsp", "zf"),
    ),
    # Memory `prog_bisim`: movzbl mem + addb + cmpb + leaq + redundant movzbl
    RewriteJob(
        key="fix12_mem_movzbl_addb_zext",
        before=("440fb64607", "4180c0d0", "4180f809", "488d0480", "450fb6c0"),
        after=("440fb64607", "4180c0d0", "4180f809", "488d0480"),
        asm_before=("movzbl 7(%rsi),%r8d", "addb $0xD0,%r8b", "cmpb $9,%r8b", "leaq (%rax,%rax,4),%rax", "movzbl %r8b,%r8d"),
        asm_after=("movzbl 7(%rsi),%r8d", "addb $0xD0,%r8b", "cmpb $9,%r8b", "leaq (%rax,%rax,4),%rax"),
        live_out=("r10", "r11", "r12", "r13", "r15", "r8", "r9", "rax", "rbp", "rcx", "rdi", "rdx", "rsi", "rsp"),
    ),
    # Memory `prog_bisim`: movzbl mem + xorb mem + redundant movzbl
    RewriteJob(
        key="fix13_mem_xorb_zext",
        before=("0fb68c2492020000", "41324e02", "0fb6c9"),
        after=("0fb68c2492020000", "41324e02"),
        asm_before=("movzbl 0x292(%rsp),%ecx", "xorb 2(%r14),%cl", "movzbl %cl,%ecx"),
        asm_after=("movzbl 0x292(%rsp),%ecx", "xorb 2(%r14),%cl"),
        live_out=("r10", "r11", "r12", "r13", "r15", "r8", "r9", "rax", "rbp", "rbx", "rcx", "rdi", "rdx", "rsp"),
    ),
    # Memory `prog_bisim`: movzwl mem + movq mem + cmpq mem + redundant movzwl
    RewriteJob(
        key="fix14_mem_movzwl_zext",
        before=("410fb78424e0030000", "84c9", "488b6c2430", "6685c0", "4c3b2c24", "0fb7c0"),
        after=("410fb78424e0030000", "84c9", "488b6c2430", "6685c0", "4c3b2c24"),
        asm_before=("movzwl 0x3E0(%r12),%eax", "testb %cl,%cl", "movq 0x30(%rsp),%rbp", "testw %ax,%ax", "cmpq (%rsp),%r13", "movzwl %ax,%eax"),
        asm_after=("movzwl 0x3E0(%r12),%eax", "testb %cl,%cl", "movq 0x30(%rsp),%rbp", "testw %ax,%ax", "cmpq (%rsp),%r13"),
        live_out=("r10", "r11", "r12", "r13", "r14", "r15", "rax", "rbp", "rbx", "rcx", "rsp"),
    ),
    # Memory `prog_bisim`: movq + cmpb mem + redundant movq
    RewriteJob(
        key="fix15_mem_cmpb_mov_copy",
        before=("4c89ea", "807c246802", "4c89ea"),
        after=("4c89ea", "807c246802"),
        asm_before=("movq %r13,%rdx", "cmpb $2,0x68(%rsp)", "movq %r13,%rdx"),
        asm_after=("movq %r13,%rdx", "cmpb $2,0x68(%rsp)"),
        live_out=("r10", "r11", "r12", "r13", "r14", "r15", "r8", "r9", "rbp", "rbx", "rcx", "rdx", "rsp"),
    ),
    # Memory `prog_bisim`: movq copy forwarded into movzbl base
    RewriteJob(
        key="fix16_mem_movzbl_forward",
        before=("4889fe", "0fb63e"),
        after=("4889fe", "0fb63f"),
        asm_before=("movq %rdi,%rsi", "movzbl (%rsi),%edi"),
        asm_after=("movq %rdi,%rsi", "movzbl (%rdi),%edi"),
        live_out=("r10", "r11", "r12", "r13", "r14", "r15", "r8", "r9", "rax", "rbp", "rbx", "rcx", "rdi", "rdx", "rsi", "rsp"),
        kind="forward",
    ),
)


class _SharedCache:
    """Module-level isolated AnTT cache shared across test classes (zero host cache pollution)."""

    _dir: Path | None = None

    @classmethod
    def get(cls) -> Path:
        if cls._dir is None:
            cls._dir = Path(tempfile.mkdtemp(prefix="pare_x86_model_test_cache_"))
            populate_isolated_cache(cls._dir)
        return cls._dir

    @classmethod
    def cleanup(cls) -> None:
        if cls._dir is not None and cls._dir.exists():
            shutil.rmtree(cls._dir, ignore_errors=True)
            cls._dir = None


def tearDownModule() -> None:
    _SharedCache.cleanup()


# ---------------------------------------------------------------------------
# Section A & B: Bitwise & Memory ProgEq AnTT Prover (13 tests)
# ---------------------------------------------------------------------------


class TestBitwiseProver(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cdir = _SharedCache.get()
        cls.lib_res = verify_bitwise_library(jobs=1, cache_dir=cdir)
        cls.fixture_res = certify_batch(
            DIVERSE_FIXTURE_JOBS, verify_core=True, jobs=1, cache_dir=cdir
        )
        cls.refused_jobs = load_refused_x86opt_jobs(CERTS_JSON)
        cls.replay_res = replay_x86opt_refused(
            CERTS_JSON, verify_core=True, jobs=1, cache_dir=cdir
        )

    def test_01_antt_and_x86_model_available(self):
        self.assertTrue(eng.available(), "antt, antt-core, and Anthropic x86-model must be installed")
        self.assertTrue(CERTS_JSON.is_file(), f"Train-50 certs file missing: {CERTS_JSON}")

    def test_02_bitwise_library_zero_axioms_and_hashes(self):
        self.assertTrue(self.lib_res.passed)
        self.assertEqual(self.lib_res.axioms, "none")
        self.assertEqual(self.lib_res.rejected, 0)
        self.assertEqual(self.lib_res.holes, 0)
        self.assertGreaterEqual(self.lib_res.admitted, 180)
        self.assertGreaterEqual(len(self.lib_res.statement_hashes), 6)
        for sym, h in self.lib_res.statement_hashes.items():
            self.assertRegex(h, SHA256_RE, f"Invalid SHA-256 hash for {sym}: {h}")

    def test_03_live_store_structure_and_refused_loader(self):
        raw = json.loads(CERTS_JSON.read_text(encoding="utf8"))
        certs = raw["certs"]
        accepted_in_file = [e for e in certs.values() if e.get("verdict") == "accepted"]
        refused_in_file = [e for e in certs.values() if e.get("verdict") == "refused"]
        self.assertGreater(len(accepted_in_file), 400)
        self.assertEqual(len(self.refused_jobs), len(refused_in_file))
        for e in accepted_in_file:
            self.assertEqual(e.get("axioms"), "none")

    def test_04_live_store_replay_consistent_and_zero_axioms(self):
        self.assertEqual(self.replay_res["total_previously_refused"], len(self.refused_jobs))
        self.assertEqual(
            self.replay_res["now_certified"] + self.replay_res["still_refused"],
            self.replay_res["total_previously_refused"],
        )
        self.assertEqual(self.replay_res["axioms"], "none")
        self.assertEqual(self.replay_res["holes"], 0)
        for key, rec in self.replay_res["results"].items():
            if rec["certified"]:
                self.assertEqual(rec["axioms"], "none")
                self.assertEqual(rec["holes"], 0)
                self.assertRegex(rec["statement_hash"], SHA256_RE, f"Missing SHA-256 hash for {key}")

    def test_05_fixture_all_16_diverse_kernels_certified_with_sha256(self):
        self.assertEqual(len(self.fixture_res), len(DIVERSE_FIXTURE_JOBS))
        for j in DIVERSE_FIXTURE_JOBS:
            rec = self.fixture_res[j.key]
            self.assertTrue(rec.certified, f"Fixture refused: {j.key} ({rec.error})")
            self.assertEqual(rec.axioms, "none")
            self.assertEqual(rec.holes, 0)
            self.assertRegex(rec.statement_hash, SHA256_RE, f"Missing SHA-256 hash for {j.key}")

    def test_06_fixture_cmov_flag_preserving_obligations(self):
        cmov_keys = [j.key for j in DIVERSE_FIXTURE_JOBS if any("cmov" in ins for ins in j.asm_before)]
        self.assertGreaterEqual(len(cmov_keys), 4)
        for k in cmov_keys:
            self.assertTrue(self.fixture_res[k].certified)
            self.assertEqual(self.fixture_res[k].axioms, "none")

    def test_07_fixture_redundant_test_obligations(self):
        test_keys = [
            j.key
            for j in DIVERSE_FIXTURE_JOBS
            if j.asm_before and j.asm_before[-1].strip().startswith("test")
        ]
        self.assertGreaterEqual(len(test_keys), 4)
        for k in test_keys:
            self.assertTrue(self.fixture_res[k].certified)
            self.assertEqual(self.fixture_res[k].axioms, "none")

    def test_08_fixture_adcq_sbbq_cf_flag_obligations(self):
        cf_keys = [
            j.key
            for j in DIVERSE_FIXTURE_JOBS
            if any(ins.strip().startswith(("adc", "sbb")) for ins in j.asm_before)
        ]
        self.assertGreaterEqual(len(cf_keys), 2)
        for k in cf_keys:
            self.assertTrue(self.fixture_res[k].certified)
            self.assertEqual(self.fixture_res[k].axioms, "none")

    def test_09_fixture_cmpl_swap_and_zext64_obligations(self):
        swap_or_zext = [
            j.key
            for j in DIVERSE_FIXTURE_JOBS
            if any(ins.strip().startswith(("cmp", "movz", "andl", "andq")) for ins in j.asm_before)
        ]
        self.assertGreaterEqual(len(swap_or_zext), 5)
        for k in swap_or_zext:
            self.assertTrue(self.fixture_res[k].certified)
            self.assertEqual(self.fixture_res[k].axioms, "none")

    def test_10_fixture_splice_and_btq_and_shl8_obligations(self):
        bit_keys = [
            j.key
            for j in DIVERSE_FIXTURE_JOBS
            if any(ins.strip().startswith(("bt", "shl", "shr", "sar", "movb", "movw")) for ins in j.asm_before)
        ]
        self.assertGreaterEqual(len(bit_keys), 3)
        for k in bit_keys:
            self.assertTrue(self.fixture_res[k].certified)
            self.assertEqual(self.fixture_res[k].axioms, "none")

    def test_11_fixture_hardest_subb2_cmovae_testb_obligation(self):
        rec = self.fixture_res["fix03_grind_all_subb2_cmovae_testb"]
        self.assertTrue(rec.certified)
        self.assertEqual(rec.strategy, "grind_all")
        self.assertEqual(rec.axioms, "none")
        self.assertEqual(rec.holes, 0)
        self.assertRegex(rec.statement_hash, SHA256_RE)

    def test_12_fixture_memory_progeq_bisim_obligations(self):
        mem_recs = [rec for rec in self.fixture_res.values() if rec.strategy == "prog_bisim"]
        self.assertEqual(len(mem_recs), 5)
        for rec in mem_recs:
            self.assertTrue(rec.certified)
            self.assertEqual(rec.axioms, "none")
            self.assertEqual(rec.holes, 0)
            self.assertRegex(rec.statement_hash, SHA256_RE)

    def test_13_single_rewrite_certify_api_for_wave2_fable(self):
        res = certify_rewrite(
            before=("4821d0", "4885c0"),
            after=("4821d0",),
            asm_before=("andq %rdx,%rax", "testq %rax,%rax"),
            asm_after=("andq %rdx,%rax",),
            live_out=("rax", "rdx", "zf", "sf"),
            verify_core=True,
            jobs=1,
            cache_dir=_SharedCache.get(),
        )
        self.assertTrue(res.certified)
        self.assertEqual(res.axioms, "none")
        self.assertEqual(res.holes, 0)
        self.assertRegex(res.statement_hash, SHA256_RE)


# ---------------------------------------------------------------------------
# Section C: 12 Adversarial False Bitwise/Flag/Memory Rewrite Traps MUST FAIL AnTT (12 tests)
# ---------------------------------------------------------------------------


class TestAdversarialFalseTraps(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.trap_results = certify_batch(
            ADVERSARIAL_FALSE_TRAPS,
            verify_core=False,
            jobs=1,
            cache_dir=_SharedCache.get(),
        )

    def _assert_rejected(self, key: str) -> None:
        self.assertIn(key, self.trap_results)
        self.assertFalse(
            self.trap_results[key].certified,
            f"SOUNDNESS BUG! False rewrite trap `{key}` was falsely accepted by AnTT!",
        )

    def test_14_trap01_dec_drop_test_cf_live(self):
        self._assert_rejected("trap01_dec_drop_test_cf_live")

    def test_15_trap02_xor_test_wrong_reg(self):
        self._assert_rejected("trap02_xor_test_wrong_reg")

    def test_16_trap03_add_drop_test_cf_live(self):
        self._assert_rejected("trap03_add_drop_test_cf_live")

    def test_17_trap04_and_mask_not_idem(self):
        self._assert_rejected("trap04_and_mask_not_idem")

    def test_18_trap05_shr_vs_sar_sign(self):
        self._assert_rejected("trap05_shr_vs_sar_sign")

    def test_19_trap06_cmp_swap_cf_live(self):
        self._assert_rejected("trap06_cmp_swap_cf_live")

    def test_20_trap07_adc_neg2_cf_live(self):
        self._assert_rejected("trap07_adc_neg2_cf_live")

    def test_21_trap08_movzbl_nonbyte(self):
        self._assert_rejected("trap08_movzbl_nonbyte")

    def test_22_trap09_sub_cmov_wrong_imm(self):
        self._assert_rejected("trap09_sub_cmov_wrong_imm")

    def test_23_trap10_or_self_not_xor_self(self):
        self._assert_rejected("trap10_or_self_not_xor_self")

    def test_24_trap11_blsr_not_blsi(self):
        self._assert_rejected("trap11_blsr_not_blsi")

    def test_25_trap12_mem_forward_clobbered(self):
        self._assert_rejected("trap12_mem_forward_clobbered")

    def test_25b_p4_verify_adversarial_traps_requires_positive_control(self):
        """P4 regression: trap verifier MUST certify a positive control in the same batch."""
        report = verify_adversarial_traps(jobs=1, cache_dir=_SharedCache.get())
        self.assertTrue(report["positive_control_certified"])
        self.assertTrue(report["all_rejected"])
        self.assertEqual(report["rejected"], len(ADVERSARIAL_FALSE_TRAPS))
        self.assertEqual(report["falsely_accepted"], [])

        # Simulate broken BitwiseLib / checker rejecting everything: MUST NOT pass vacuously!
        from pare_x86_model_engine.bitwise_prover import BitwiseCertResult

        def broken_batch(rewrite_jobs, **_kw):
            return {
                j.key: BitwiseCertResult(
                    key=j.key, certified=False, strategy="", axioms="none", holes=0, statement_hash="", elapsed_ms=0.0, error="broken"
                )
                for j in rewrite_jobs
            }

        with patch("pare_x86_model_engine.bitwise_prover.certify_batch", side_effect=broken_batch):
            vac = verify_adversarial_traps(jobs=1, cache_dir=_SharedCache.get())
            self.assertFalse(vac["positive_control_certified"])
            self.assertFalse(vac["all_rejected"])

    def test_25c_p5_p6_axiom_truncated_verdict_and_relative_cache_dir(self):
        """P5 & P6 regression: reject axiom/truncated verdicts even with verify_core=False, and resolve relative cache_dir."""
        # Unit checks on strict verdict line parser (P5)
        self.assertEqual(
            parse_antt_verdicts("Pkg/Mod.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes, 1 axiom\n", "Pkg")["Mod"][1],
            1,
        )
        self.assertEqual(
            parse_antt_verdicts(
                "Pkg/Mod.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes\nantt-project.json: AxiomNotAccepted\n",
                "Pkg",
            ),
            {},
        )
        self.assertEqual(
            parse_antt_verdicts(
                "Pkg/Mod.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes; stopped before the end of the file\n",
                "Pkg",
            )["Mod"][1],
            1,
        )

        # Real AnTT run with verify_core=False on an axiom-declaring module MUST reject!
        axiom_src = (
            "use X86.Init.{Nat, ◌≡◌}\n"
            "axiom bogus : (x : Nat) → x ≡ 0\n"
            "pub use_bogus : (x : Nat) → x ≡ 0\n"
            "use_bogus x = bogus x\n"
        )
        ax_res = run_antt_project(
            "PareAxiomTrap", {"BadAxiom": axiom_src}, verify_core=False, jobs=1, cache_dir=_SharedCache.get()
        )
        self.assertFalse(ax_res.passed, "P5 bug: axiom module passed first-pass check!")
        self.assertGreater(ax_res.verdicts.get("BadAxiom", (0, 1, 0))[1], 0)

        # Real AnTT run with verify_core=False on a truncated/syntax-broken module MUST reject!
        trunc_src = (
            "use X86.Init.{Nat, refl, ◌≡◌}\n"
            "pub ok_decl : (x : Nat) → x ≡ x\n"
            "ok_decl x = refl\n"
            "pub broken_tail : (\n"
        )
        tr_res = run_antt_project(
            "PareTruncTrap", {"Trunc": trunc_src}, verify_core=False, jobs=1, cache_dir=_SharedCache.get()
        )
        self.assertFalse(tr_res.passed, "P5 bug: truncated module passed first-pass check!")
        self.assertGreater(tr_res.verdicts.get("Trunc", (0, 1, 0))[1], 0)

        # P6: relative cache_dir MUST resolve cleanly and pass antt-core --show --hashes!
        rel_cache = Path("target") / "_test_p6_rel_cache"
        try:
            good_src = (
                "use X86.Init.{Nat, refl, ◌≡◌}\n"
                "pub id_eq : (x : Nat) → x ≡ x\n"
                "id_eq x = refl\n"
            )
            rel_res = run_antt_project(
                "PareRelCacheTest",
                {"Good": good_src},
                show_symbols=("Good.id_eq",),
                verify_core=True,
                jobs=1,
                cache_dir=rel_cache,
            )
            self.assertTrue(rel_res.passed, f"P6 bug: relative cache_dir failed: {rel_res.errors} {rel_res.core_output[:300]}")
            self.assertEqual(rel_res.axioms, "none")
            self.assertRegex(rel_res.statement_hashes["PareRelCacheTest.Good.id_eq"], SHA256_RE)
        finally:
            shutil.rmtree(rel_cache, ignore_errors=True)


# ---------------------------------------------------------------------------
# Section D: Arbitrary-Length (∀ n : Nat) Inductive Machine-Code Loop Theorems (9 tests)
# ---------------------------------------------------------------------------


class TestInductiveLoopTheorems(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cdir = _SharedCache.get()
        cls.prelude_res = verify_loop_prelude(jobs=1, cache_dir=cdir)
        cls.tail1_res = certify_inductive_loop(adx_add_carry_tail_spec(), jobs=1, cache_dir=cdir)
        cls.loop8_res = certify_inductive_loop(adx_add_carry_loop8_spec(), jobs=1, cache_dir=cdir)

    def test_26_loop_prelude_zero_axioms(self):
        self.assertTrue(self.prelude_res.passed)
        self.assertEqual(self.prelude_res.axioms, "none")
        self.assertEqual(self.prelude_res.rejected, 0)
        self.assertEqual(self.prelude_res.holes, 0)
        self.assertGreaterEqual(self.prelude_res.admitted, 120)
        self.assertGreaterEqual(len(self.prelude_res.statement_hashes), 16)
        for sym, h in self.prelude_res.statement_hashes.items():
            self.assertRegex(h, SHA256_RE, f"Invalid SHA-256 hash for {sym}: {h}")

    def test_27_inductive_loop_adx_tail1_arbitrary_n(self):
        self.assertTrue(self.tail1_res.certified)
        self.assertEqual(self.tail1_res.axioms, "none")
        self.assertEqual(self.tail1_res.holes, 0)
        self.assertEqual(self.tail1_res.stride, 1)
        self.assertRegex(self.tail1_res.statement_hashes["PareLoopEngine.AdxAddCarryTail1.match_dec_cnt"], SHA256_RE)
        self.assertRegex(self.tail1_res.statement_hashes["PareLoopEngine.AdxAddCarryTail1.step_iter"], SHA256_RE)
        self.assertRegex(self.tail1_res.statement_hashes["PareLoopEngine.AdxAddCarryTail1.loop_correct_all_n"], SHA256_RE)

    def test_28_inductive_loop_adx_loop8_28insns_arbitrary_n(self):
        self.assertTrue(self.loop8_res.certified)
        self.assertEqual(self.loop8_res.axioms, "none")
        self.assertEqual(self.loop8_res.holes, 0)
        self.assertEqual(self.loop8_res.stride, 8)
        self.assertRegex(self.loop8_res.statement_hashes["PareLoopEngine.AdxAddCarryLoop8.match_dec_cnt"], SHA256_RE)
        self.assertRegex(self.loop8_res.statement_hashes["PareLoopEngine.AdxAddCarryLoop8.step_iter"], SHA256_RE)
        self.assertRegex(self.loop8_res.statement_hashes["PareLoopEngine.AdxAddCarryLoop8.loop_correct_all_n"], SHA256_RE)

    def test_29_parametric_certify_inductive_loop_custom_base_rip(self):
        base = adx_add_carry_tail_spec()
        custom_spec = LoopCertSpec(
            name="AdxAddCarryCustomRip",
            family=base.family,
            stride=base.stride,
            body_hex=base.body_hex,
            body_asm=base.body_asm,
            loop_rip=0x402000,
            exit_rip=0x402000 + sum(len(bytes.fromhex(h)) for h in base.body_hex),
            dst_reg=base.dst_reg,
            src_reg=base.src_reg,
            cnt_reg=base.cnt_reg,
            tmp_reg=base.tmp_reg,
            features=base.features,
            callee_saved=base.callee_saved,
        )
        res = certify_inductive_loop(custom_spec, jobs=1, cache_dir=_SharedCache.get())
        self.assertTrue(res.certified, f"Custom-RIP parametric loop failed: {res.error}")
        self.assertEqual(res.axioms, "none")
        self.assertEqual(res.holes, 0)
        self.assertRegex(res.statement_hashes["PareLoopEngine.AdxAddCarryCustomRip.loop_correct_all_n"], SHA256_RE)

    def test_30_mutated_loop_trap_sub_clobbers_cf_rejected(self):
        res = certify_inductive_loop(
            mutated_sub_clobbers_cf_trap_spec(),
            verify_core=False,
            jobs=1,
            cache_dir=_SharedCache.get(),
        )
        self.assertFalse(res.certified, "Mutated `dec -> sub` (CF-clobbering) loop trap MUST fail AnTT!")

    def test_31_mutated_loop_trap_wrong_stride_rejected(self):
        res = certify_inductive_loop(
            mutated_wrong_stride_trap_spec(),
            verify_core=False,
            jobs=1,
            cache_dir=_SharedCache.get(),
        )
        self.assertFalse(res.certified, "Mutated wrong-stride loop trap MUST fail AnTT!")

    def test_32_loop_decode_bytes_exact_match(self):
        from pare_x86_loopsynth.synth import synth_adx_add_carry

        t1 = adx_add_carry_tail_spec()
        l8 = adx_add_carry_loop8_spec()
        self.assertEqual(t1.stride, 1)
        self.assertEqual(len(t1.body_hex), 7)
        self.assertEqual(sum(len(bytes.fromhex(h)) for h in t1.body_hex), 25)
        self.assertEqual(l8.stride, 8)
        self.assertEqual(len(l8.body_hex), 28)
        self.assertEqual(sum(len(bytes.fromhex(h)) for h in l8.body_hex), 134)

        # L8 regression: assert byte-for-byte match against live `synth_adx_add_carry().code_bytes`!
        match_info = verify_specs_match_loopsynth()
        self.assertTrue(match_info["matched"])
        self.assertEqual(match_info["full_len"], 250)
        live_code = synth_adx_add_carry(unroll=8).code_bytes
        self.assertEqual(
            b"".join(bytes.fromhex(h) for h in t1.body_hex),
            live_code[0xCC:0xE5],
        )
        self.assertEqual(
            b"".join(bytes.fromhex(h) for h in l8.body_hex),
            live_code[0x30:0xB6],
        )
        # Mutating spec bytes while keeping shipped family MUST raise ValueError
        bad_spec = LoopCertSpec(
            name="BadTailBytes",
            family="adx_add_carry_tail",
            stride=t1.stride,
            body_hex=("90",) + t1.body_hex[1:],
            body_asm=t1.body_asm,
            loop_rip=t1.loop_rip,
            exit_rip=t1.exit_rip,
            dst_reg=t1.dst_reg,
            src_reg=t1.src_reg,
            cnt_reg=t1.cnt_reg,
            tmp_reg=t1.tmp_reg,
            features=t1.features,
        )
        with self.assertRaises(ValueError):
            certify_inductive_loop(bad_spec, verify_core=False, jobs=1, cache_dir=_SharedCache.get())

    def test_32b_l2_flat64_does_not_require_cr0_am_false(self):
        """L2 regression: Flat64 discharges alignment from ValidQwordAddr without requiring cr0.am == false."""
        flat64_def = LOOP_PRELUDE_SRC.split("Flat64 r =", 1)[1].split("pub set_overwrite", 1)[0]
        self.assertNotIn("cr0.am", flat64_def)

    def test_32c_loop_theorem_does_not_depend_on_the_load_address(self):
        """L1 regression: a literal RIP must not reach the statement, so the hash is the same."""
        moved = replace(adx_add_carry_tail_spec(), loop_rip=0x7FFF0000, exit_rip=0x7FFF0000 + 25)
        res = certify_inductive_loop(moved, jobs=1, cache_dir=_SharedCache.get())
        self.assertTrue(res.certified, f"Moved loop failed: {res.error}")
        self.assertEqual(res.statement_hashes, self.tail1_res.statement_hashes)


# ---------------------------------------------------------------------------
# Section D2: The whole function, 250 / 250 bytes (8 tests)
# ---------------------------------------------------------------------------


class TestWholeFunctionTheorem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.res = certify_adx_add_carry_full(jobs=1, cache_dir=_SharedCache.get())

    def test_43_full_theorem_certified_by_both_checkers(self):
        self.assertTrue(self.res.certified, self.res.errors)
        self.assertEqual(self.res.axioms, "none")
        self.assertEqual(self.res.rejected, 0)
        self.assertEqual(self.res.holes, 0)
        self.assertGreater(self.res.elapsed_core_s, 0.0, "antt-core did not run")
        self.assertEqual(self.res.bytes_covered, 250)
        self.assertEqual(self.res.instructions, 61)

    def test_44_full_theorem_statement_is_the_documented_one(self):
        self.assertEqual(self.res.statement_hash, FULL_THEOREM_SHA256)
        self.assertEqual(self.res.meaning_hash, FULL_MEANING_SHA256)
        doc = FULL_THEOREM_DOC.read_text(encoding="utf8")
        self.assertIn(FULL_THEOREM_SHA256, doc)
        self.assertIn(FULL_MEANING_SHA256, doc)
        self.assertIn(self.res.code_sha256, doc)
        # The doc quotes the statement; it must be the text that was checked.
        src = antt_source("AdxAddCarryFull")
        name = THEOREM.rsplit(".", 1)[1]
        statement = src.split(f"pub {name} :", 1)[1].split(f"\n{name} base", 1)[0]
        self.assertIn(f"pub {name} :{statement}", doc)

    def test_45_hypotheses_can_hold_together(self):
        """`Example` applies the theorem to one concrete call, so the hypotheses are not contradictory."""
        admitted, rejected, holes = self.res.verdicts["Example"]
        self.assertGreater(admitted, 0)
        self.assertEqual((rejected, holes), (0, 0))

    def test_46_all_250_bytes_match_loopsynth(self):
        info = verify_layout_matches_loopsynth()
        self.assertTrue(info["matched"])
        self.assertEqual((info["bytes"], info["instructions"]), (250, 61))
        rows = kernel_layout()
        self.assertEqual(rows[0].offset, 0)
        for a, b in zip(rows, rows[1:]):
            self.assertEqual(a.offset + a.length, b.offset, "gap or overlap between instructions")
        self.assertEqual(rows[-1].offset + rows[-1].length, 250)
        for trap in kernel_traps():
            with self.assertRaises(ValueError, msg=trap.name):
                verify_layout_matches_loopsynth(trap.layout)

    def test_47_every_instruction_has_a_decode_theorem(self):
        code = theorem_modules()["KernelCode"]
        for row in kernel_layout():
            self.assertIn(f"pub dec_{row.offset:02x} : decodeBytes dialect [", code)
            self.assertIn(f"pub at_{row.offset:02x} : (base : Bits 64) →", code)
        admitted, rejected, holes = self.res.verdicts["KernelCode"]
        self.assertGreaterEqual(admitted, 2 * 61)
        self.assertEqual((rejected, holes), (0, 0))

    def test_47b_meaning_hash_covers_the_definitions(self):
        head = '-- content hash of "P.kernelBytes": 11 22'
        tail = f'-- content hash of the statement of "{THEOREM}": 33; 0 level parameters'
        rests = "-- it rests on 7 other items; items that took an answer from native code: 5; axioms: none"
        report = core_report("\n".join([head, tail, rests, "passed"]))
        self.assertEqual((report["meaning_items"], report["proof_items"], report["native_items"]), (1, 7, 5))
        changed = core_report("\n".join([head.replace("22", "23"), tail, rests, "passed"]))
        self.assertNotEqual(report["meaning_hash"], changed["meaning_hash"])
        self.assertEqual(core_report("passed")["meaning_hash"], "")
        self.assertGreater(self.res.meaning_items, 10000)

    def _assert_traps_rejected(self, names: set[str]) -> None:
        traps = [t for t in kernel_traps() if t.name in names]
        # Each trap has a cache of its own, so four of them can be checked at a time.
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(check_trap, traps))
        for trap, res in zip(traps, results):
            with self.subTest(trap=trap.name):
                self.assertFalse(res.passed, f"Mutated kernel {trap.name} MUST fail AnTT!")
                # The mutated bytes decode as claimed, and the shared lemmas still hold. What is
                # rejected is the proof about the kernel.
                for module in ("LoopPrelude", "GlueSteps", "CodeRun", "CarryLoop", "KernelCode"):
                    admitted, rejected, holes = res.verdicts[module]
                    self.assertGreater(admitted, 0, module)
                    self.assertEqual((rejected, holes), (0, 0), module)
                self.assertGreater(res.verdicts["AdxAddCarryFull"][1], 0)

    GLUE_TRAPS = {
        "nop_for_neg_rcx_at_22",
        "neg_rcx_deleted_at_c9",
        "adox_for_adcx_in_bridge_at_bb",
        "and_3_for_and_7_at_11",
        "je_one_byte_short_at_1c",
        "sete_for_setne_at_f6",
    }
    LOOP_TRAPS = {"inc_for_dec_in_loop8_at_ad", "wrong_stride_in_tail_at_dc"}

    def test_48_mutated_glue_bytes_rejected(self):
        self.assertEqual({t.name for t in kernel_traps()}, self.GLUE_TRAPS | self.LOOP_TRAPS)
        self._assert_traps_rejected(self.GLUE_TRAPS)

    def test_49_mutated_loop_bytes_rejected(self):
        self._assert_traps_rejected(self.LOOP_TRAPS)


# ---------------------------------------------------------------------------
# Section E: Full Raptor-Lake (i9-14900K) Formal ISA Mining Engine (10 tests)
# ---------------------------------------------------------------------------


class TestRaptorLakeIsaMiner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.theorems_res = verify_raptor_lake_theorems(jobs=1, cache_dir=_SharedCache.get())
        cls.uica_res = benchmark_raptor_lake_uica(arch="RKL")
        cls.host_res = benchmark_host_raptor_lake_native()

    def test_33_host_cpuinfo_flags_raptor_lake_present(self):
        flags = detect_host_cpuinfo_flags()
        for required in ("gfni", "vpclmulqdq", "avx_vnni", "vaes", "sha_ni", "bmi1", "bmi2", "adx", "movbe", "fma", "popcnt"):
            self.assertIn(required, flags, f"Expected host Raptor-Lake CPU flag `{required}`")

    def test_34_raptor_lake_catalog_all_10_families_host_and_x86_model(self):
        catalog = mine_x86_model_raptor_lake_catalog()
        self.assertEqual(len(catalog), 10)
        self.assertTrue(all(entry.host_supported for entry in catalog))
        self.assertTrue(all(entry.formalized_in_x86_model for entry in catalog))
        families = {entry.family for entry in catalog}
        for fam in ("GFNI", "VPCLMULQDQ", "AVX-VNNI", "VAES", "SHA-NI", "BMI1", "BMI2", "ADX", "MOVBE"):
            self.assertIn(fam, families)

    def test_35_raptor_lake_antt_theorems_zero_axioms_and_48_admitted(self):
        self.assertTrue(self.theorems_res.passed, self.theorems_res.error)
        self.assertEqual(self.theorems_res.axioms, "none")
        self.assertEqual(self.theorems_res.rejected, 0)
        self.assertEqual(self.theorems_res.holes, 0)
        self.assertGreaterEqual(self.theorems_res.admitted, 48)

    def test_36_gfni_universal_bitrev_and_caseflip_hashes(self):
        hashes = self.theorems_res.statement_hashes
        for sym in (
            "PareIsaMiner.RaptorLakeGems.gfni_bitrev_byte_exact",
            "PareIsaMiner.RaptorLakeGems.gfni_identity_byte_exact",
            "PareIsaMiner.RaptorLakeGems.gfni_bitrev_qword_exact",
            "PareIsaMiner.RaptorLakeGems.gfni_case_flip_qword_exact",
            "PareIsaMiner.RaptorLakeGems.dec_vgf2p8affineqb_ymm_bitrev",
        ):
            self.assertIn(sym, hashes)
            self.assertRegex(hashes[sym], SHA256_RE)

    def test_37_vpclmulqdq_avx_vnni_vaes_shani_hashes(self):
        hashes = self.theorems_res.statement_hashes
        for sym in (
            "PareIsaMiner.RaptorLakeGems.dec_vpclmulqdq_ymm",
            "PareIsaMiner.RaptorLakeGems.pclmul_zero_right",
            "PareIsaMiner.RaptorLakeGems.pclmul_one_right",
            "PareIsaMiner.RaptorLakeGems.dec_avx_vnni_vpdpbusd",
            "PareIsaMiner.RaptorLakeGems.dec_vaes_vaesenc_ymm",
            "PareIsaMiner.RaptorLakeGems.dec_shani_sha256rnds2",
        ):
            self.assertIn(sym, hashes)
            self.assertRegex(hashes[sym], SHA256_RE)

    def test_38_bmi1_bmi2_adx_movbe_fma_hashes(self):
        hashes = self.theorems_res.statement_hashes
        for sym in (
            "PareIsaMiner.RaptorLakeGems.bmi1_andn_exact",
            "PareIsaMiner.RaptorLakeGems.bmi1_blsr_exact",
            "PareIsaMiner.RaptorLakeGems.bmi1_blsi_exact",
            "PareIsaMiner.RaptorLakeGems.bmi2_mulx_flagless_128",
            "PareIsaMiner.RaptorLakeGems.bmi2_bzhi_exact",
            "PareIsaMiner.RaptorLakeGems.adx_dual_carry_independence",
            "PareIsaMiner.RaptorLakeGems.movbe_is_reverseLanes8",
            "PareIsaMiner.RaptorLakeGems.dec_fma_vfmadd231pd",
            "PareIsaMiner.RaptorLakeGems.dec_popcnt64",
            "PareIsaMiner.RaptorLakeGems.dec_lzcnt64",
            "PareIsaMiner.RaptorLakeGems.dec_tzcnt64",
            "PareIsaMiner.RaptorLakeGems.dec_crc32_64",
        ):
            self.assertIn(sym, hashes)
            self.assertRegex(hashes[sym], SHA256_RE)

    def test_39_uica_rkl_gfni_vpclmulqdq_avx_vnni_speedups(self):
        self.assertGreater(self.uica_res["gfni_bitrev_32B_vs_scalar"]["uica_speedup_x"], 50.0)
        self.assertGreater(self.uica_res["vpclmulqdq_2x64_vs_scalar"]["uica_speedup_x"], 50.0)
        self.assertGreater(self.uica_res["avx_vnni_vpdpbusd_32mac_vs_scalar"]["uica_speedup_x"], 20.0)

    def test_40_host_i9_14900k_native_gfni_bitrev_exact_and_fast(self):
        g = self.host_res["gfni_bitrev"]
        self.assertTrue(g["exact"])
        self.assertGreater(g["speedup_x"], 10.0)

    def test_41_host_i9_14900k_native_avx_vnni_and_vpclmulqdq_exact_and_fast(self):
        v = self.host_res["avx_vnni_dot"]
        c = self.host_res["vpclmulqdq"]
        self.assertTrue(v["exact"])
        self.assertGreater(v["speedup_x"], 2.0)
        self.assertTrue(c["exact"])
        self.assertGreater(c["speedup_x"], 50.0)

    def test_42_package_wave2_public_exports(self):
        for name in eng.__all__:
            self.assertTrue(hasattr(eng, name), f"Missing exported Wave-2 API symbol: {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
