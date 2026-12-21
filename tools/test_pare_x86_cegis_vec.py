"""Comprehensive verification & adversarial trap suite for pare_x86_cegis_vec.

Covers:
  - Canonical 256-bit predicate & 256-byte transform specifications
  - Strict Train-50 data-split hygiene guards (blocks val/sealed paths)
  - General symbolic LLVM-23 IR lifting (global LUTs, switch, multi-block CFG,
    scan_until, scan_and_copy, lane_map, count_match, lane_reduce, parameterized)
    + adversarial IR rejection traps (mutable globals, calls, volatile/atomic,
    non-unit stride, stateful CRC, store-before-exit)
  - Multi-tier CEGIS AVX2 + GFNI synthesis & uiCA RKL cost ranking
    + adversarial non-uniform high-bit traps & missing feature traps
  - Native RX execution across all 6 loop kinds + overlapping dst=src+1 & src=dst+1
    aliasing traps + REAL Linux mmap/PROT_NONE guard-page tests across ALL 4,096 offsets
  - Dual-solver Bitwuzla + Z3 machine-code proofs + mutated byte / missing vzeroupper traps
  - Direct Anthropic x86-model/x86/antt (axioms: none) certifications + tamper traps
"""

from __future__ import annotations

import ctypes
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import random
import re
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from pare_x86_cegis_vec import (
    ALL_256_MASK,
    BytePredicate,
    ByteTransform,
    ExecutableKernel,
    LoopSpec,
    certify_kernel_antt,
    eval_lane_program_word,
    lift_loops_from_llvm_ir,
    parse_constant_byte_globals,
    run_guard_page_test_all_4096_offsets,
    synthesize_kernel,
    synthesize_predicate_plan,
    synthesize_transform_plan,
    uica_available,
    evaluate_loop_uica,
    verify_kernel_dual_smt,
    verify_lane_program_dual_smt,
    verify_lane_program_predicate,
    verify_lane_program_transform,
)
from pare_x86_cegis_vec.census_bench import _assert_train50_path
from pare_x86_cegis_vec import cegis_synth, proof


# ---------------------------------------------------------------------------
# Realistic LLVM-23 IR Fixtures (no crate/function name hardcoding)
# ---------------------------------------------------------------------------

IR_LUT256_SCAN = r'''
@tbl256 = internal constant [256 x i8] [i8 0, i8 1, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 1, i8 0, i8 0, i8 1, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 1, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 1, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 1, i8 1, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 1]

define i64 @lut_scan(ptr %buf, i64 %len) {
entry:
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %p = getelementptr inbounds nuw i8, ptr %buf, i64 %i
  %b = load i8, ptr %p, align 1, !noundef !1
  %z = zext i8 %b to i64
  %tp = getelementptr inbounds nuw i8, ptr @tbl256, i64 %z
  %v = load i8, ptr %tp, align 1
  %hit = icmp ne i8 %v, 0
  br i1 %hit, label %exit, label %latch
latch:
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %len
  br i1 %done, label %exit, label %loop
exit:
  %res = phi i64 [ 0, %entry ], [ %i, %loop ], [ %len, %latch ]
  ret i64 %res
}
'''

IR_SWITCH_DBG_SCAN = r'''
define i64 @xml_attr_scan(ptr %buf, i64 %len) {
entry:
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %exit, label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
    #dbg_value(i64 %i, !10, !DIExpression(), !11)
  %p = getelementptr inbounds nuw i8, ptr %buf, i64 %i
  %b = load i8, ptr %p, align 1
  switch i8 %b, label %latch [
    i8 38, label %exit
    i8 60, label %exit
    i8 13, label %exit
    i8 10, label %exit
    i8 9, label %exit
    i8 34, label %exit
  ]
latch:
  %next = add nuw nsw i64 %i, 1
  %done = icmp samesign eq i64 %next, %len
  br i1 %done, label %exit, label %hdr
exit:
  %res = phi i64 [ 0, %entry ], [ %i, %hdr ], [ %len, %latch ]
  ret i64 %res
}
'''

IR_SCAN_AND_COPY = r'''
define i64 @json_scan_copy(ptr %dst, ptr %src, i64 %len) {
entry:
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %exit, label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %sp = getelementptr inbounds nuw i8, ptr %src, i64 %i
  %b = load i8, ptr %sp, align 1
  %c1 = icmp ult i8 %b, 32
  %c2 = icmp eq i8 %b, 34
  %c3 = icmp eq i8 %b, 92
  %c12 = or i1 %c1, %c2
  %stop = or i1 %c12, %c3
  br i1 %stop, label %exit, label %latch
latch:
  %dp = getelementptr inbounds nuw i8, ptr %dst, i64 %i
  store i8 %b, ptr %dp, align 1
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %len
  br i1 %done, label %exit, label %hdr
exit:
  %res = phi i64 [ 0, %entry ], [ %i, %hdr ], [ %len, %latch ]
  ret i64 %res
}
'''

IR_SCAN_AND_LOWER = r'''
define i64 @scan_copy_lower(ptr %dst, ptr %src, i64 %len) {
entry:
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %exit, label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %sp = getelementptr inbounds nuw i8, ptr %src, i64 %i
  %b = load i8, ptr %sp, align 1
  %stop = icmp eq i8 %b, 0
  br i1 %stop, label %exit, label %latch
latch:
  %sub = add i8 %b, -65
  %is_up = icmp ult i8 %sub, 26
  %mask = select i1 %is_up, i8 32, i8 0
  %low = or i8 %b, %mask
  %dp = getelementptr inbounds nuw i8, ptr %dst, i64 %i
  store i8 %low, ptr %dp, align 1
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %len
  br i1 %done, label %exit, label %hdr
exit:
  %res = phi i64 [ 0, %entry ], [ %i, %hdr ], [ %len, %latch ]
  ret i64 %res
}
'''

IR_LANE_MAP_LOWER = r'''
define void @ascii_lower(ptr %dst, ptr %src, i64 %len) {
entry:
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %sp = getelementptr inbounds nuw i8, ptr %src, i64 %i
  %b = load i8, ptr %sp, align 1
  %s = add i8 %b, -65
  %u = icmp ult i8 %s, 26
  %m = select i1 %u, i8 32, i8 0
  %out = or i8 %m, %b
  %dp = getelementptr inbounds nuw i8, ptr %dst, i64 %i
  store i8 %out, ptr %dp, align 1
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %len
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
'''

IR_COUNT_AND_PARAM = r'''
define i64 @count_utf8_chars(ptr %buf, i64 %len) {
entry:
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %acc2, %loop ]
  %p = getelementptr inbounds nuw i8, ptr %buf, i64 %i
  %b = load i8, ptr %p, align 1
  %m = and i8 %b, -64
  %nc = icmp ne i8 %m, -128
  %z = zext i1 %nc to i64
  %acc2 = add i64 %acc, %z
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %len
  br i1 %done, label %exit, label %loop
exit:
  %r = phi i64 [ 0, %entry ], [ %acc2, %loop ]
  ret i64 %r
}

define i64 @count_eq_param(ptr %buf, i64 %len, i8 %needle) {
entry:
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %acc2, %loop ]
  %p = getelementptr inbounds nuw i8, ptr %buf, i64 %i
  %b = load i8, ptr %p, align 1
  %eq = icmp eq i8 %b, %needle
  %z = zext i1 %eq to i64
  %acc2 = add i64 %acc, %z
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %len
  br i1 %done, label %exit, label %loop
exit:
  %r = phi i64 [ 0, %entry ], [ %acc2, %loop ]
  ret i64 %r
}
'''


def _make_reduce_ir(op: str) -> str:
    return f'''
define i64 @red_{op}(ptr %buf, i64 %len, i64 %init) {{
entry:
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i64 [ %init, %entry ], [ %acc2, %loop ]
  %p = getelementptr inbounds nuw i8, ptr %buf, i64 %i
  %b = load i8, ptr %p, align 1
  %z = zext i8 %b to i64
  %acc2 = {op} i64 %acc, %z
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %len
  br i1 %done, label %exit, label %loop
exit:
  %r = phi i64 [ %init, %entry ], [ %acc2, %loop ]
  ret i64 %r
}}
'''


class TestPareX86CegisVec(unittest.TestCase):
    # =======================================================================
    # Group A: Canonical Spec & Data-Split Hygiene (5 tests)
    # =======================================================================

    def test_01_spec_256bit_predicate_roundtrip(self) -> None:
        rng = random.Random(101)
        bits = rng.getrandbits(256)
        p = BytePredicate(bits)
        self.assertEqual(p.bits256, bits)
        self.assertFalse(p.is_uniform_high())
        self.assertEqual(p.complement().complement(), p)
        lut = p.to_lut256()
        self.assertEqual(len(lut), 256)
        for b in range(256):
            self.assertEqual(bool(lut[b]), p.eval_byte(b))

    def test_02_spec_byte_transform_identity_and_custom(self) -> None:
        id_t = ByteTransform.identity()
        self.assertTrue(id_t.is_identity())
        self.assertIsNone(id_t.is_constant())
        c_t = ByteTransform.from_callable(lambda _: 0x5A)
        self.assertEqual(c_t.is_constant(), 0x5A)
        self.assertFalse(c_t.is_identity())

    def test_03_spec_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            BytePredicate(-1)
        with self.assertRaises(ValueError):
            BytePredicate(1 << 256)
        with self.assertRaises(ValueError):
            ByteTransform((0,) * 128)
        with self.assertRaises(ValueError):
            LoopSpec(kind="bogus")
        with self.assertRaises(ValueError):
            LoopSpec(kind="lane_reduce", reduce_op="mul")

    def test_04_spec_loop_spec_id_deterministic(self) -> None:
        p1 = BytePredicate.from_bytes([10, 13, 0x81, 0xFE])
        p2 = BytePredicate.from_bytes([10, 13, 0x81, 0xFF])
        s1 = LoopSpec(kind="scan_until", predicate=p1)
        s1b = LoopSpec(kind="scan_until", predicate=BytePredicate(p1.bits256))
        s2 = LoopSpec(kind="scan_until", predicate=p2)
        self.assertEqual(s1.spec_id(), s1b.spec_id())
        self.assertNotEqual(s1.spec_id(), s2.spec_id())

    def test_05_trap_data_split_hygiene_blocks_val_and_sealed(self) -> None:
        for bad in (
            "/home/micah/work/pare-ood/val_targets/foo.ll",
            "/home/micah/work/pare-ood/val16_harvest/bar.ll",
            "/home/micah/work/pare-ood/sealed_test/baz.ll",
            "/home/micah/work/pare-ood/sealed_test_v2/qux.ll",
        ):
            with self.assertRaises(PermissionError):
                _assert_train50_path(Path(bad))
        # Train-50 paths are allowed
        _assert_train50_path(Path("/home/micah/work/pare-ood/train25_harvest/httparse/a.ll"))
        _assert_train50_path(Path("/home/micah/work/pare-ood/train50_extra_harvest/roxmltree/b.ll"))

    # =======================================================================
    # Group B: General Symbolic LLVM-23 IR Lifter & Adversarial IR Traps (13 tests)
    # =======================================================================

    def test_06_lift_global_256byte_lut_scan_non_uniform_high(self) -> None:
        specs = lift_loops_from_llvm_ir(IR_LUT256_SCAN)
        self.assertEqual(len(specs), 1)
        s = specs[0]
        self.assertEqual(s.kind, "scan_until")
        self.assertTrue(s.uses_global_lut)
        self.assertTrue(s.has_non_uniform_high_bits)
        self.assertEqual(s.predicate.matching_bytes(), (1, 10, 13, 34, 128, 192, 193, 255))

    def test_07_lift_multi_block_switch_and_dbg_value(self) -> None:
        specs = lift_loops_from_llvm_ir(IR_SWITCH_DBG_SCAN)
        self.assertEqual(len(specs), 1)
        s = specs[0]
        self.assertEqual(s.kind, "scan_until")
        self.assertEqual(s.predicate.matching_bytes(), (9, 10, 13, 34, 38, 60))

    def test_08_lift_scan_and_copy_json_escape(self) -> None:
        specs = lift_loops_from_llvm_ir(IR_SCAN_AND_COPY)
        self.assertEqual(len(specs), 1)
        s = specs[0]
        self.assertEqual(s.kind, "scan_and_copy")
        self.assertTrue(s.metadata["is_identity_copy"])
        exp = BytePredicate.from_callable(lambda b: b < 32 or b == 34 or b == 92)
        self.assertEqual(s.predicate, exp)

    def test_09_lift_scan_and_transform_lowercase(self) -> None:
        specs = lift_loops_from_llvm_ir(IR_SCAN_AND_LOWER)
        self.assertEqual(len(specs), 1)
        s = specs[0]
        self.assertEqual(s.kind, "scan_and_copy")
        self.assertEqual(s.predicate.matching_bytes(), (0,))
        for b in range(1, 256):
            exp = b + 32 if 65 <= b <= 90 else b
            self.assertEqual(s.transform.eval_byte(b), exp)

    def test_10_lift_lane_map_to_ascii_lowercase(self) -> None:
        specs = lift_loops_from_llvm_ir(IR_LANE_MAP_LOWER)
        self.assertEqual(len(specs), 1)
        s = specs[0]
        self.assertEqual(s.kind, "lane_map")
        for b in range(256):
            self.assertEqual(s.transform.eval_byte(b), b + 32 if 65 <= b <= 90 else b)

    def test_11_lift_count_match_static_and_param(self) -> None:
        specs = lift_loops_from_llvm_ir(IR_COUNT_AND_PARAM)
        self.assertEqual(len(specs), 2)
        self.assertEqual(specs[0].kind, "count_match")
        self.assertEqual(specs[0].predicate, BytePredicate.from_callable(lambda b: (b & 0xC0) != 0x80))
        self.assertEqual(specs[1].kind, "count_match")
        self.assertEqual(specs[1].param_kind, "eq_byte")

    def test_12_lift_lane_reduce_all_four_ops(self) -> None:
        for op in ("add", "xor", "or", "and"):
            specs = lift_loops_from_llvm_ir(_make_reduce_ir(op))
            self.assertEqual(len(specs), 1)
            self.assertEqual(specs[0].kind, "lane_reduce")
            self.assertEqual(specs[0].reduce_op, op)
            self.assertTrue(specs[0].transform.is_identity())

    def test_13_trap_reject_mutable_global_table(self) -> None:
        mut_ir = IR_LUT256_SCAN.replace("internal constant [256 x i8]", "internal global [256 x i8]")
        self.assertEqual(parse_constant_byte_globals(mut_ir), {})
        self.assertEqual(lift_loops_from_llvm_ir(mut_ir), [])

    def test_14_trap_reject_call_inside_loop(self) -> None:
        ir = '''
define i64 @has_call(ptr %buf, i64 %len) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %p = getelementptr inbounds nuw i8, ptr %buf, i64 %i
  %b = load i8, ptr %p, align 1
  %c = call i1 @opaque_pred(i8 %b)
  br i1 %c, label %exit, label %latch
latch:
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %len
  br i1 %done, label %exit, label %loop
exit:
  ret i64 %i
}
'''
        self.assertEqual(lift_loops_from_llvm_ir(ir), [])

    def test_15_trap_reject_volatile_load(self) -> None:
        ir = IR_SCAN_AND_COPY.replace("load i8, ptr %sp", "load volatile i8, ptr %sp")
        self.assertEqual(lift_loops_from_llvm_ir(ir), [])

    def test_16_trap_reject_non_unit_stride(self) -> None:
        ir = '''
define void @stride_bitset(ptr %buf, i64 %len) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %idx = lshr exact i64 %i, 3
  %p = getelementptr inbounds nuw i8, ptr %buf, i64 %idx
  %b = load i8, ptr %p, align 1
  %b2 = or i8 %b, 1
  store i8 %b2, ptr %p, align 1
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %len
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
'''
        self.assertEqual(lift_loops_from_llvm_ir(ir), [])

    def test_17_trap_reject_stateful_crc_loop(self) -> None:
        ir = '''
@crc_tbl = internal constant [256 x i8] zeroinitializer
define i64 @crc_like(ptr %buf, i64 %len, i64 %init) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %crc = phi i64 [ %init, %entry ], [ %crc2, %loop ]
  %p = getelementptr inbounds nuw i8, ptr %buf, i64 %i
  %b = load i8, ptr %p, align 1
  %t = trunc i64 %crc to i8
  %x = xor i8 %b, %t
  %z = zext i8 %x to i64
  %tp = getelementptr inbounds nuw i8, ptr @crc_tbl, i64 %z
  %tv = load i8, ptr %tp, align 1
  %sh = lshr i64 %crc, 8
  %tz = zext i8 %tv to i64
  %crc2 = xor i64 %sh, %tz
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %len
  br i1 %done, label %exit, label %loop
exit:
  ret i64 %crc2
}
'''
        self.assertEqual(lift_loops_from_llvm_ir(ir), [])

    def test_18_trap_reject_store_before_early_exit(self) -> None:
        # Writes dst[i] BEFORE checking stop condition -> NOT scan_and_copy!
        ir = '''
define i64 @store_before_break(ptr %dst, ptr %src, i64 %len) {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %sp = getelementptr inbounds nuw i8, ptr %src, i64 %i
  %b = load i8, ptr %sp, align 1
  %dp = getelementptr inbounds nuw i8, ptr %dst, i64 %i
  store i8 %b, ptr %dp, align 1
  %stop = icmp eq i8 %b, 0
  br i1 %stop, label %exit, label %latch
latch:
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %len
  br i1 %done, label %exit, label %hdr
exit:
  ret i64 %i
}
'''
        self.assertEqual(lift_loops_from_llvm_ir(ir), [])

    # =======================================================================
    # Group C: CEGIS Multi-Tier AVX2 + GFNI Synthesizer & Feature Traps (13 tests)
    # =======================================================================

    def test_19_synth_tier0_sign_bit_and_single_bit(self) -> None:
        p_hi = BytePredicate.from_callable(lambda b: b >= 0x80)
        plan_hi = synthesize_predicate_plan(p_hi, use_uica=False)
        self.assertEqual(plan_hi.tier, "tier0_sign_bit")
        self.assertEqual(len(plan_hi.ops), 0)
        self.assertTrue(verify_lane_program_predicate(plan_hi, p_hi))

        p_bit2 = BytePredicate.from_callable(lambda b: bool(b & 0x04))
        plan_b2 = synthesize_predicate_plan(p_bit2, use_uica=False)
        self.assertEqual(plan_b2.tier, "tier0_single_bit_shift")
        self.assertEqual(len(plan_b2.ops), 1)
        self.assertTrue(verify_lane_program_predicate(plan_b2, p_bit2))

    def test_20_synth_tier1_exact_bytes_and_bitmask(self) -> None:
        p_utf8_cont = BytePredicate.from_callable(lambda b: (b & 0xC0) == 0x80)
        plan = synthesize_predicate_plan(p_utf8_cont, use_uica=False)
        self.assertLessEqual(len(plan.ops), 2)
        self.assertTrue(verify_lane_program_predicate(plan, p_utf8_cont))

        p_case_a = BytePredicate.from_callable(lambda b: (b & 0xDF) == ord("A"))
        plan2 = synthesize_predicate_plan(p_case_a, use_uica=False)
        self.assertLessEqual(len(plan2.ops), 2)
        self.assertTrue(verify_lane_program_predicate(plan2, p_case_a))

    def test_21_synth_tier1_wrapping_range_and_json_escape(self) -> None:
        # Wrapping range [0xF0..0xFF] U [0x00..0x10] = 2 ops!
        p_wrap = BytePredicate.from_callable(lambda b: b >= 0xF0 or b <= 0x10)
        plan_w = synthesize_predicate_plan(p_wrap, use_uica=False)
        self.assertEqual(len(plan_w.ops), 2)
        self.assertTrue(verify_lane_program_predicate(plan_w, p_wrap))

        p_json = BytePredicate.from_callable(lambda b: b < 0x20 or b == ord('"') or b == ord("\\"))
        plan_j = synthesize_predicate_plan(p_json, use_uica=True)
        self.assertTrue(verify_lane_program_predicate(plan_j, p_json))

    def test_22_synth_tier2a_ascii_and_tier2b_256_factor(self) -> None:
        p_xml = BytePredicate.from_callable(lambda b: b in (ord("&"), ord("<"), ord("\r"), ord("\n"), ord("\t"), ord('"')))
        plan_x = synthesize_predicate_plan(p_xml, use_uica=False)
        self.assertTrue(verify_lane_program_predicate(plan_x, p_xml))

        # Non-uniform 256-byte factorable class (distinct non-zero rows <= 8)
        p_f256 = BytePredicate.from_callable(lambda b: ((b & 0x0F) in (1, 3, 7, 15)) and ((b >> 4) in (0, 2, 5, 9, 12, 15)))
        self.assertFalse(p_f256.is_uniform_high())
        plan_f = synthesize_predicate_plan(p_f256, use_uica=False)
        self.assertEqual(plan_f.tier, "tier2b_256_factor_lut")
        self.assertTrue(verify_lane_program_predicate(plan_f, p_f256))

    def test_23_trap_tier2u_arbitrary_random_256bit_predicates(self) -> None:
        rng = random.Random(2026)
        for trial in range(10):
            p = BytePredicate(rng.getrandbits(256))
            self.assertFalse(p.is_uniform_high())
            plan = synthesize_predicate_plan(p, use_uica=False)
            self.assertTrue(
                verify_lane_program_predicate(plan, p),
                f"random 256-bit predicate trial {trial} failed verification",
            )

    def test_24_trap_single_flipped_high_bit_not_miscompiled_as_ascii(self) -> None:
        # Identical to ASCII whitespace on 0..127, EXCEPT byte 0x81 is True!
        for special_hi in (0x80, 0x81, 0xC0, 0xFE, 0xFF):
            p = BytePredicate.from_callable(
                lambda b, sh=special_hi: b in (0x09, 0x0A, 0x0D, 0x20, sh)
            )
            self.assertFalse(p.is_uniform_high())
            plan = synthesize_predicate_plan(p, use_uica=False)
            self.assertNotEqual(plan.tier, "tier2a_uniform_hi_nibble_lut")
            self.assertTrue(verify_lane_program_predicate(plan, p))

    def test_25_synth_transforms_lowercase_swapcase_hex_and_random_sbox(self) -> None:
        trs = [
            ByteTransform.from_callable(lambda b: b + 32 if 65 <= b <= 90 else b),
            ByteTransform.from_callable(lambda b: b - 32 if 97 <= b <= 122 else b),
            ByteTransform.from_callable(lambda b: b + 32 if 65 <= b <= 90 else (b - 32 if 97 <= b <= 122 else b)),
            ByteTransform.from_callable(lambda b: b - 48 if 48 <= b <= 57 else (b - 55 if 65 <= b <= 70 else (b - 87 if 97 <= b <= 102 else 0xFF))),
            ByteTransform(tuple(random.Random(777).sample(range(256), 256))),
        ]
        for tr in trs:
            plan = synthesize_transform_plan(tr, use_uica=False)
            self.assertTrue(verify_lane_program_transform(plan, tr))

    def test_26_trap_gfni_strictly_feature_gated(self) -> None:
        tr_rev = ByteTransform.from_callable(lambda b: int(f"{b:08b}"[::-1], 2))
        plan_gfni = synthesize_transform_plan(tr_rev, allowed_features=("avx2", "gfni"), use_uica=False)
        self.assertEqual(plan_gfni.tier, "tier3_gfni_affine")
        self.assertIn("gfni", plan_gfni.required_features)
        self.assertTrue(verify_lane_program_transform(plan_gfni, tr_rev))

        # WITHOUT gfni -> MUST NOT emit vgf2p8affineqb!
        plan_avx2 = synthesize_transform_plan(tr_rev, allowed_features=("avx2",), use_uica=False)
        self.assertNotIn("gfni", plan_avx2.required_features)
        self.assertTrue(all(op.opcode != "vgf2p8affineqb" for op in plan_avx2.ops))
        self.assertTrue(verify_lane_program_transform(plan_avx2, tr_rev))

    def test_27_trap_missing_avx2_rejected(self) -> None:
        p = BytePredicate.from_bytes([0])
        with self.assertRaises(ValueError):
            synthesize_predicate_plan(p, allowed_features=("sse4.2", "bmi1"))
        with self.assertRaises(ValueError):
            synthesize_kernel(LoopSpec(kind="scan_until", predicate=p), allowed_features=("sse4.2", "bmi1"))

    def test_28_trap_missing_bmi1_for_scan_until_rejected(self) -> None:
        p = BytePredicate.from_bytes([10])
        with self.assertRaises(ValueError):
            synthesize_kernel(LoopSpec(kind="scan_until", predicate=p), allowed_features=("avx2",))

    def test_29_trap_missing_popcnt_for_count_match_rejected(self) -> None:
        p = BytePredicate.from_bytes([10])
        with self.assertRaises(ValueError):
            synthesize_kernel(LoopSpec(kind="count_match", predicate=p), allowed_features=("avx2", "bmi1"))

    def test_30_trap_backward_loop_rejected_by_codegen(self) -> None:
        spec = LoopSpec(kind="scan_until", predicate=BytePredicate.from_bytes([32]), direction="backward")
        with self.assertRaises(ValueError):
            synthesize_kernel(spec)

    def test_31_uica_ranking_produces_measured_rkl_cycles(self) -> None:
        if not uica_available():
            self.skipTest("uiCA not installed")
        p = BytePredicate.from_callable(lambda b: b < 0x20 or b == ord('"') or b == ord("\\"))
        plan = synthesize_predicate_plan(p, use_uica=True, uica_arch="RKL")
        self.assertIsNotNone(plan.uica_cpi)
        self.assertGreater(plan.uica_cpi, 0.5)
        self.assertLess(plan.uica_cpi, 6.0)

    # =======================================================================
    # Group D: Native Execution, Aliasing Traps, & 4096-Offset Guard Pages (10 tests)
    # =======================================================================

    def test_32_native_exec_all_6_kinds_differential(self) -> None:
        rng = random.Random(12345)
        p_rand = BytePredicate(rng.getrandbits(256))
        tr_lower = ByteTransform.from_callable(lambda b: b + 32 if 65 <= b <= 90 else b)
        lengths = [0, 1, 2, 15, 31, 32, 33, 63, 64, 65, 131]

        # scan_until
        k_scan = synthesize_kernel(LoopSpec(kind="scan_until", predicate=p_rand), use_uica=False)
        with ExecutableKernel(k_scan) as ek:
            for n in lengths:
                data = bytes(rng.randrange(256) for _ in range(n))
                arr = (ctypes.c_ubyte * max(1, n))(*data)
                got = ek.fn(arr, n)
                exp = next((i for i, b in enumerate(data) if p_rand.eval_byte(b)), n)
                self.assertEqual(got, exp)

        # all_match
        k_all = synthesize_kernel(LoopSpec(kind="all_match", predicate=p_rand), use_uica=False)
        with ExecutableKernel(k_all) as ek:
            good_b = p_rand.matching_bytes()[0]
            bad_b = p_rand.complement().matching_bytes()[0]
            for n in lengths:
                arr = (ctypes.c_ubyte * max(1, n))(*([good_b] * n))
                self.assertEqual(ek.fn(arr, n), 1)
                if n > 0:
                    arr[n - 1] = bad_b
                    self.assertEqual(ek.fn(arr, n), 0)

        # count_match
        k_cnt = synthesize_kernel(LoopSpec(kind="count_match", predicate=p_rand), use_uica=False)
        with ExecutableKernel(k_cnt) as ek:
            for n in lengths:
                data = bytes(rng.randrange(256) for _ in range(n))
                arr = (ctypes.c_ubyte * max(1, n))(*data)
                self.assertEqual(ek.fn(arr, n), sum(1 for b in data if p_rand.eval_byte(b)))

        # scan_and_copy (with transform)
        k_sc = synthesize_kernel(LoopSpec(kind="scan_and_copy", predicate=p_rand, transform=tr_lower), use_uica=False)
        with ExecutableKernel(k_sc) as ek:
            for n in lengths:
                data = bytes(rng.randrange(256) for _ in range(n))
                s_arr = (ctypes.c_ubyte * max(1, n))(*data)
                d_arr = (ctypes.c_ubyte * max(1, n))(*([0xCC] * n))
                got_n = ek.fn(d_arr, s_arr, n)
                exp_n = next((i for i, b in enumerate(data) if p_rand.eval_byte(b)), n)
                self.assertEqual(got_n, exp_n)
                self.assertEqual(bytes(d_arr[:got_n]), bytes(tr_lower.eval_byte(b) for b in data[:exp_n]))
                self.assertEqual(bytes(d_arr[got_n:n]), bytes([0xCC] * (n - got_n)))

        # lane_map (random S-box!)
        sbox = ByteTransform(tuple(rng.sample(range(256), 256)))
        k_map = synthesize_kernel(LoopSpec(kind="lane_map", transform=sbox), use_uica=False)
        with ExecutableKernel(k_map) as ek:
            for n in lengths:
                data = bytes(rng.randrange(256) for _ in range(n))
                s_arr = (ctypes.c_ubyte * max(1, n))(*data)
                d_arr = (ctypes.c_ubyte * max(1, n))(*([0] * n))
                ek.fn(d_arr, s_arr, n)
                self.assertEqual(bytes(d_arr[:n]), bytes(sbox.eval_byte(b) for b in data))

        # lane_reduce (all 4 ops!)
        for op in ("add", "xor", "or", "and"):
            k_red = synthesize_kernel(LoopSpec(kind="lane_reduce", reduce_op=op, transform=tr_lower), use_uica=False)
            with ExecutableKernel(k_red) as ek:
                for n in lengths:
                    data = bytes(rng.randrange(256) for _ in range(n))
                    arr = (ctypes.c_ubyte * max(1, n))(*data)
                    init = 0xFF if op == "and" else 0x13
                    got = ek.fn(arr, n, init)
                    acc = init
                    for b in data:
                        v = tr_lower.eval_byte(b)
                        if op == "add":
                            acc = (acc + v) & ((1 << 64) - 1)
                        elif op == "xor":
                            acc ^= v
                        elif op == "or":
                            acc |= v
                        else:
                            acc &= v
                    self.assertEqual(got, acc)

    def test_33_native_exec_parameterized_kernels(self) -> None:
        data = b"abcdef0123456789" * 5 + b"Z" + b"0123"
        n = len(data)
        s_arr = (ctypes.c_ubyte * n)(*data)

        k_eq = synthesize_kernel(LoopSpec(kind="scan_until", param_kind="eq_byte"))
        with ExecutableKernel(k_eq) as ek:
            self.assertEqual(ek.fn(s_arr, n, ord("Z")), data.index(ord("Z")))
            self.assertEqual(ek.fn(s_arr, n, 0xFF), n)

        k_ne = synthesize_kernel(LoopSpec(kind="scan_until", param_kind="ne_byte"))
        with ExecutableKernel(k_ne) as ek:
            self.assertEqual(ek.fn(s_arr, n, ord("a")), 1)

        k_cnt = synthesize_kernel(LoopSpec(kind="count_match", param_kind="eq_byte"))
        with ExecutableKernel(k_cnt) as ek:
            self.assertEqual(ek.fn(s_arr, n, ord("0")), data.count(ord("0")))

        k_xor = synthesize_kernel(LoopSpec(kind="lane_map", param_kind="xor_byte"))
        d_arr = (ctypes.c_ubyte * n)()
        with ExecutableKernel(k_xor) as ek:
            ek.fn(d_arr, s_arr, n, 0x5A)
            self.assertEqual(bytes(d_arr), bytes(b ^ 0x5A for b in data))

    def test_34_trap_overlapping_dst_eq_src_plus_1_scan_and_copy(self) -> None:
        # Forward overlap dst = src + 1 MUST ripple byte-by-byte, NEVER corrupt via 32B vector!
        p_stop = BytePredicate.from_bytes([0x00])
        tr_inc = ByteTransform.from_callable(lambda b: (b + 1) & 0xFF)
        k = synthesize_kernel(LoopSpec(kind="scan_and_copy", predicate=p_stop, transform=tr_inc), use_uica=False)
        for n in (32, 64, 97):
            buf = bytearray([0x10] + [0x77] * n)
            ref = bytearray(buf)
            # Sequential reference: dst = buf[1..], src = buf[0..]
            exp_n = 0
            for i in range(n):
                b = ref[i]
                if p_stop.eval_byte(b):
                    break
                ref[i + 1] = tr_inc.eval_byte(b)
                exp_n += 1
            arr = (ctypes.c_ubyte * len(buf))(*buf)
            base = ctypes.addressof(arr)
            with ExecutableKernel(k) as ek:
                got_n = ek.fn(base + 1, base, n)
            self.assertEqual(got_n, exp_n)
            self.assertEqual(bytes(arr), bytes(ref))

    def test_35_trap_overlapping_src_eq_dst_plus_1_scan_and_copy(self) -> None:
        p_stop = BytePredicate.from_bytes([ord("!")])
        tr_lower = ByteTransform.from_callable(lambda b: b + 32 if 65 <= b <= 90 else b)
        k = synthesize_kernel(LoopSpec(kind="scan_and_copy", predicate=p_stop, transform=tr_lower), use_uica=False)
        buf = bytearray(b"X" + b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ!TAIL")
        n = len(buf) - 1
        ref = bytearray(buf)
        exp_n = 0
        for i in range(n):
            b = ref[i + 1]
            if p_stop.eval_byte(b):
                break
            ref[i] = tr_lower.eval_byte(b)
            exp_n += 1
        arr = (ctypes.c_ubyte * len(buf))(*buf)
        base = ctypes.addressof(arr)
        with ExecutableKernel(k) as ek:
            got_n = ek.fn(base, base + 1, n)
        self.assertEqual(got_n, exp_n)
        self.assertEqual(bytes(arr), bytes(ref))

    def test_36_trap_overlapping_dst_eq_src_plus_1_lane_map(self) -> None:
        tr_inc = ByteTransform.from_callable(lambda b: (b + 1) & 0xFF)
        k = synthesize_kernel(LoopSpec(kind="lane_map", transform=tr_inc), use_uica=False)
        n = 70
        buf = bytearray([5] + [0] * n)
        ref = bytearray(buf)
        for i in range(n):
            ref[i + 1] = tr_inc.eval_byte(ref[i])
        arr = (ctypes.c_ubyte * len(buf))(*buf)
        base = ctypes.addressof(arr)
        with ExecutableKernel(k) as ek:
            ek.fn(base + 1, base, n)
        self.assertEqual(bytes(arr), bytes(ref))

    def test_37_native_inplace_dst_eq_src_vector_path(self) -> None:
        tr_lower = ByteTransform.from_callable(lambda b: b + 32 if 65 <= b <= 90 else b)
        k = synthesize_kernel(LoopSpec(kind="lane_map", transform=tr_lower), use_uica=False)
        raw = b"HELLO_INPLACE_AVX2_VECTOR_PATH_TEST_1234567890_ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        arr = (ctypes.c_ubyte * len(raw))(*raw)
        base = ctypes.addressof(arr)
        with ExecutableKernel(k) as ek:
            ek.fn(base, base, len(raw))
        self.assertEqual(bytes(arr), raw.lower())

    def test_38_trap_scan_and_copy_zero_overwrite_past_stop_byte(self) -> None:
        p = BytePredicate.from_callable(lambda b: b < 0x20 or b == ord('"') or b == ord("\\"))
        k = synthesize_kernel(LoopSpec(kind="scan_and_copy", predicate=p, transform=ByteTransform.identity()), use_uica=False)
        n = 96
        with ExecutableKernel(k) as ek:
            for stop_pos in range(n):
                src = bytearray([ord("A")] * n)
                src[stop_pos] = ord('"')
                dst = bytearray([0xEE] * n)
                s_arr = (ctypes.c_ubyte * n)(*src)
                d_arr = (ctypes.c_ubyte * n)(*dst)
                got = ek.fn(d_arr, s_arr, n)
                self.assertEqual(got, stop_pos)
                self.assertEqual(bytes(d_arr[:stop_pos]), bytes([ord("A")] * stop_pos))
                self.assertEqual(bytes(d_arr[stop_pos:]), bytes([0xEE] * (n - stop_pos)))

    def test_39_guard_page_all_4096_offsets_scan_until_random_256(self) -> None:
        p = BytePredicate(random.Random(42).getrandbits(256))
        k = synthesize_kernel(LoopSpec(kind="scan_until", predicate=p), use_uica=False)
        stats = run_guard_page_test_all_4096_offsets(k)
        self.assertEqual(stats["offsets_tested"], 4096)
        self.assertGreaterEqual(stats["total_checks"], 8193)

    def test_40_guard_page_all_4096_offsets_scan_and_copy(self) -> None:
        p = BytePredicate.from_callable(lambda b: b < 0x20 or b == ord('"') or b == ord("\\"))
        tr = ByteTransform.from_callable(lambda b: b + 32 if 65 <= b <= 90 else b)
        k = synthesize_kernel(LoopSpec(kind="scan_and_copy", predicate=p, transform=tr), use_uica=False)
        stats = run_guard_page_test_all_4096_offsets(k)
        self.assertEqual(stats["offsets_tested"], 4096)
        self.assertGreaterEqual(stats["total_checks"], 8193)

    def test_41_guard_page_all_4096_offsets_lane_map_and_count_match(self) -> None:
        tr = ByteTransform.from_callable(lambda b: int(f"{b:08b}"[::-1], 2))
        k_map = synthesize_kernel(LoopSpec(kind="lane_map", transform=tr), allowed_features=("avx2", "gfni"), use_uica=False)
        s1 = run_guard_page_test_all_4096_offsets(k_map)
        self.assertEqual(s1["offsets_tested"], 4096)

        p = BytePredicate.from_callable(lambda b: (b & 0xC0) != 0x80)
        k_cnt = synthesize_kernel(LoopSpec(kind="count_match", predicate=p), use_uica=False)
        s2 = run_guard_page_test_all_4096_offsets(k_cnt)
        self.assertEqual(s2["offsets_tested"], 4096)

    # =======================================================================
    # Group E: Dual-Solver Bitwuzla + Z3 Formal Machine-Code Proofs & Traps (8 tests)
    # =======================================================================

    def test_42_dual_smt_lane_proofs_all_tiers(self) -> None:
        cases = [
            BytePredicate.from_callable(lambda b: b >= 0x80),  # tier0_sign_bit
            BytePredicate.from_callable(lambda b: bool(b & 0x08)),  # tier0_single_bit_shift
            BytePredicate.from_callable(lambda b: (b & 0xC0) == 0x80),  # tier1_single_range
            BytePredicate.from_callable(lambda b: b < 0x20 or b == ord('"') or b == ord("\\")),  # tier1_multi_range
            BytePredicate.from_callable(lambda b: b in (ord("&"), ord("<"), ord("\r"), ord("\n"), ord("\t"), ord('"'))),  # tier2
            BytePredicate(random.Random(314).getrandbits(256)),  # tier2u_universal_256_blend
            BytePredicate.from_callable(lambda b: ((b & 0x5A).bit_count() & 1) == 1),  # tier3_gfni_parity
        ]
        for p in cases:
            plan = synthesize_predicate_plan(p, allowed_features=("avx2", "bmi1", "popcnt", "gfni"), use_uica=False)
            res = verify_lane_program_dual_smt(plan, p)
            self.assertTrue(res.verified, f"lane proof failed for tier={plan.tier}: {res}")
            self.assertEqual(res.bitwuzla_status, "unsat")
            self.assertEqual(res.z3_status, "unsat")

    def test_43_dual_smt_mc_scan_until_non_uniform_256(self) -> None:
        p = BytePredicate(random.Random(42).getrandbits(256))
        k = synthesize_kernel(LoopSpec(kind="scan_until", predicate=p), use_uica=False)
        res = verify_kernel_dual_smt(k, lengths=(0, 1, 31, 32, 33))
        self.assertTrue(res.verified, str(res))
        self.assertEqual(res.bitwuzla_status, "unsat")
        self.assertEqual(res.z3_status, "unsat")

    def test_44_dual_smt_mc_scan_and_copy_with_aliasing_proof(self) -> None:
        p = BytePredicate.from_callable(lambda b: b < 0x20 or b == ord('"') or b == ord("\\"))
        k = synthesize_kernel(LoopSpec(kind="scan_and_copy", predicate=p, transform=ByteTransform.identity()), use_uica=False)
        res = verify_kernel_dual_smt(k, lengths=(0, 1, 31, 32), check_aliasing=True)
        self.assertTrue(res.verified, str(res))
        self.assertIn("fwd_overlap_n32", res.details["cases"])
        self.assertIn("bwd_overlap_n32", res.details["cases"])
        self.assertIn("inplace_n32", res.details["cases"])

    def test_45_dual_smt_mc_gfni_count_match_and_reduce(self) -> None:
        tr_rev = ByteTransform.from_callable(lambda b: int(f"{b:08b}"[::-1], 2))
        k_gf = synthesize_kernel(LoopSpec(kind="lane_map", transform=tr_rev), allowed_features=("avx2", "gfni"), use_uica=False)
        r_gf = verify_kernel_dual_smt(k_gf, lengths=(0, 1, 32, 33), check_aliasing=True)
        self.assertTrue(r_gf.verified, str(r_gf))

        p_u8 = BytePredicate.from_callable(lambda b: (b & 0xC0) != 0x80)
        k_cnt = synthesize_kernel(LoopSpec(kind="count_match", predicate=p_u8), use_uica=False)
        r_cnt = verify_kernel_dual_smt(k_cnt, lengths=(0, 1, 32, 33))
        self.assertTrue(r_cnt.verified, str(r_cnt))

        for op in ("add", "xor", "or", "and"):
            k_r = synthesize_kernel(LoopSpec(kind="lane_reduce", reduce_op=op, transform=ByteTransform.identity()), use_uica=False)
            r_r = verify_kernel_dual_smt(k_r, lengths=(0, 1, 31, 32, 33))
            self.assertTrue(r_r.verified, f"lane_reduce({op}) failed: {r_r}")

    def test_46_trap_dual_smt_rejects_mutated_lut_byte(self) -> None:
        p = BytePredicate(random.Random(42).getrandbits(256))
        k = synthesize_kernel(LoopSpec(kind="scan_until", predicate=p), use_uica=False)
        # Flip 1 bit inside the first 32B-aligned vector constant right after code_end!
        aligned_ro = (k.code_end + 31) & ~31
        bad = bytearray(k.code_bytes)
        bad[aligned_ro] ^= 0x01
        k_mut = replace(k, code_bytes=bytes(bad))
        res = verify_kernel_dual_smt(k_mut, lengths=(32,))
        self.assertFalse(res.verified)
        self.assertEqual(res.bitwuzla_status, "sat")
        self.assertEqual(res.z3_status, "sat")

    def test_47_trap_dual_smt_rejects_mutated_instruction_imm(self) -> None:
        tr_rev = ByteTransform.from_callable(lambda b: int(f"{b:08b}"[::-1], 2))
        k = synthesize_kernel(LoopSpec(kind="lane_map", transform=tr_rev), allowed_features=("avx2", "gfni"), use_uica=False)
        # Locate vgf2p8affineqb and flip its imm8 byte (last byte of that instruction)
        bad = bytearray(k.code_bytes)
        flipped = False
        for insn in k.decode_instructions():
            if "vgf2p8affineqb" in str(insn).lower():
                bad[insn.next_ip - 1] ^= 0x01
                flipped = True
                break
        self.assertTrue(flipped)
        k_mut = replace(k, code_bytes=bytes(bad))
        res = verify_kernel_dual_smt(k_mut, lengths=(32,), check_aliasing=False)
        self.assertFalse(res.verified)
        self.assertEqual(res.bitwuzla_status, "sat")
        self.assertEqual(res.z3_status, "sat")

    def test_48_trap_dual_smt_rejects_missing_vzeroupper(self) -> None:
        p = BytePredicate.from_bytes([0])
        k = synthesize_kernel(LoopSpec(kind="scan_until", predicate=p), use_uica=False)
        bad = bytearray(k.code_bytes)
        patched = False
        for insn in k.decode_instructions():
            if str(insn).lower() == "vzeroupper":
                for j in range(insn.ip, insn.next_ip):
                    bad[j] = 0x90  # NOP out vzeroupper!
                patched = True
        self.assertTrue(patched)
        k_mut = replace(k, code_bytes=bytes(bad))
        res = verify_kernel_dual_smt(k_mut, lengths=(32,))
        self.assertFalse(res.verified)

    def test_49_trap_dual_smt_rejects_single_high_bit_spec_mismatch(self) -> None:
        p1 = BytePredicate.from_callable(lambda b: b in (0x09, 0x0A, 0x0D, 0x20))
        p2 = BytePredicate(p1.bits256 ^ (1 << 0xFE))  # differs ONLY on high byte 0xFE!
        k1 = synthesize_kernel(LoopSpec(kind="scan_until", predicate=p1), use_uica=False)
        k_wrong_spec = replace(k1, spec=LoopSpec(kind="scan_until", predicate=p2))
        res = verify_kernel_dual_smt(k_wrong_spec, lengths=(32,))
        self.assertFalse(res.verified)
        self.assertEqual(res.bitwuzla_status, "sat")
        self.assertEqual(res.z3_status, "sat")

    # =======================================================================
    # Group F: Direct Anthropic x86-model/x86/antt (axioms: none) Certs (5 tests)
    # =======================================================================

    def test_50_antt_cert_avx2_universal_256_blend_axioms_none(self) -> None:
        p = BytePredicate(random.Random(42).getrandbits(256))
        k = synthesize_kernel(LoopSpec(kind="scan_until", predicate=p), use_uica=False)
        cert = certify_kernel_antt(k)
        self.assertTrue(cert.passed)
        self.assertEqual(cert.axioms, "none")
        self.assertGreaterEqual(len(cert.certified_instructions), 10)
        self.assertTrue(any("vpblendvb" in lbl for lbl in cert.certified_instructions))
        self.assertTrue(any("vpshufb" in lbl for lbl in cert.certified_instructions))
        self.assertTrue(any("tzcnt" in lbl for lbl in cert.certified_instructions))
        self.assertGreaterEqual(len(cert.negative_feature_proofs), 3)

    def test_51_antt_cert_gfni_affine_axioms_none_and_negative_proof(self) -> None:
        tr = ByteTransform.from_callable(lambda b: int(f"{b:08b}"[::-1], 2))
        k = synthesize_kernel(LoopSpec(kind="lane_map", transform=tr), allowed_features=("avx2", "gfni"), use_uica=False)
        cert = certify_kernel_antt(k)
        self.assertTrue(cert.passed)
        self.assertEqual(cert.axioms, "none")
        self.assertTrue(any("vgf2p8affineqb" in lbl for lbl in cert.certified_instructions))
        self.assertTrue(any("rejected_without_gfni" in p for p in cert.negative_feature_proofs))
        self.assertIn("gfni_bit_reverse_sem_check", cert.semantic_proofs)

    def test_52_antt_cert_count_match_popcnt_and_scan_copy(self) -> None:
        p_u8 = BytePredicate.from_callable(lambda b: (b & 0xC0) != 0x80)
        k_cnt = synthesize_kernel(LoopSpec(kind="count_match", predicate=p_u8), use_uica=False)
        c1 = certify_kernel_antt(k_cnt)
        self.assertTrue(c1.passed)
        self.assertEqual(c1.axioms, "none")
        self.assertTrue(any("popcnt" in lbl for lbl in c1.certified_instructions))

        p_json = BytePredicate.from_callable(lambda b: b < 0x20 or b == ord('"') or b == ord("\\"))
        tr_lo = ByteTransform.from_callable(lambda b: b + 32 if 65 <= b <= 90 else b)
        k_sc = synthesize_kernel(LoopSpec(kind="scan_and_copy", predicate=p_json, transform=tr_lo), use_uica=False)
        c2 = certify_kernel_antt(k_sc)
        self.assertTrue(c2.passed)
        self.assertEqual(c2.axioms, "none")
        self.assertTrue(any("vpaddb" in lbl for lbl in c2.certified_instructions))
        self.assertTrue(any("vpcmpgtb" in lbl for lbl in c2.certified_instructions))

    def test_53_trap_antt_rejects_tampered_kernel_bytes(self) -> None:
        tr = ByteTransform.from_callable(lambda b: int(f"{b:08b}"[::-1], 2))
        k = synthesize_kernel(LoopSpec(kind="lane_map", transform=tr), allowed_features=("avx2", "gfni"), use_uica=False)
        cert = certify_kernel_antt(k)
        bad = bytearray(k.code_bytes)
        for insn in k.decode_instructions():
            if "vgf2p8affineqb" in str(insn).lower():
                bad[insn.next_ip - 1] ^= 0x01
                break
        k_tampered = replace(k, code_bytes=bytes(bad))
        with self.assertRaises(ValueError):
            certify_kernel_antt(k_tampered, expected_code_bytes_hex=cert.certified_instructions)

    def test_54_end_to_end_lift_synth_smt_antt_native_pipeline(self) -> None:
        # Raw LLVM-23 IR -> Lift -> Synthesize -> Bitwuzla+Z3 -> AnTT (axioms: none) -> Native Exec!
        specs = lift_loops_from_llvm_ir(IR_LUT256_SCAN)
        self.assertEqual(len(specs), 1)
        spec = specs[0]
        self.assertTrue(spec.has_non_uniform_high_bits)

        kernel = synthesize_kernel(spec, allowed_features=("avx2", "bmi1", "popcnt", "gfni"), use_uica=True)
        smt_lane = verify_lane_program_dual_smt(kernel.predicate_plan, spec.predicate)
        self.assertTrue(smt_lane.verified)
        smt_mc = verify_kernel_dual_smt(kernel, lengths=(0, 1, 31, 32, 33))
        self.assertTrue(smt_mc.verified)
        cert = certify_kernel_antt(kernel)
        self.assertTrue(cert.passed and cert.axioms == "none")

        # Execute natively on input containing high byte 0xC0 (which IS a stop byte) and 0x81 (which is NOT!)
        payload = bytes([ord("a")] * 40 + [0x81, 0x82, 0xFE] + [0xC0] + [ord("z")] * 20)
        arr = (ctypes.c_ubyte * len(payload))(*payload)
        with ExecutableKernel(kernel) as ek:
            got = ek.fn(arr, len(payload))
        self.assertEqual(got, 43)

    # =======================================================================
    # Group G: Iter 14 Soundness Hardening Adversarial Traps (C1-C5, 6 tests)
    # =======================================================================

    @staticmethod
    def _mutate_kernel_asm(k, old: str, new: str, tag: str, count: int = 1):
        assert k.asm_source.count(old) >= 1, f"pattern not found for {tag}: {old!r}"
        asm = k.asm_source.replace(old, new, count)
        m = re.search(r"__pare_code_end_(\S+):", k.asm_source)
        assert m is not None
        sym = m.group(1)
        code, offsets = cegis_synth._assemble_kernel(sym, asm)
        return replace(
            k,
            asm_source=asm,
            code_bytes=code,
            code_end=offsets["__pare_code_end_" + sym],
            code_sha256=sha256(code).hexdigest(),
            text_offset_map=offsets,
            symbol="__pare_cv_test_mutant_" + tag,
        )

    def test_55_trap_c1_uninitialized_caller_saved_gpr_rejected(self) -> None:
        quote = BytePredicate.from_bytes([ord('"')])
        k_cnt = proof.kernel(LoopSpec("count_match", predicate=quote), ("avx2", "bmi1", "popcnt"))
        # Control passes
        self.assertTrue(verify_kernel_dual_smt(k_cnt, lengths=(32,), check_aliasing=False).verified)
        # C1 mutant: drop `xor eax, eax` so accumulator depends on arbitrary entry RAX
        m1 = self._mutate_kernel_asm(k_cnt, "    xor eax, eax\n", "", "c1_no_xor_eax")
        res = verify_kernel_dual_smt(m1, lengths=(32,), check_aliasing=False)
        self.assertFalse(res.verified)
        self.assertEqual(res.bitwuzla_status, "sat")
        self.assertEqual(res.z3_status, "sat")
        with self.assertRaises(ValueError):
            proof.machine(m1)

    def test_56_trap_c1_uninitialized_ymm_register_rejected(self) -> None:
        rnd = BytePredicate(int.from_bytes(sha256(b"audit").digest(), "little"))
        k_scan = proof.kernel(LoopSpec("scan_until", predicate=rnd), ("avx2", "bmi1", "popcnt"))
        self.assertTrue(verify_kernel_dual_smt(k_scan, lengths=(32,), check_aliasing=False).verified)
        zero_line = next(
            ln for ln in k_scan.asm_source.splitlines()
            if re.fullmatch(r"\s*vpxor (ymm\d+), \1, \1", ln)
        )
        m2 = self._mutate_kernel_asm(k_scan, zero_line + "\n", "", "c1_no_vpxor_ymm")
        res = verify_kernel_dual_smt(m2, lengths=(32,), check_aliasing=False)
        self.assertFalse(res.verified)
        self.assertEqual(res.bitwuzla_status, "sat")
        self.assertEqual(res.z3_status, "sat")
        with self.assertRaises(ValueError):
            proof.machine(m2)

    def test_57_trap_c2_scaled_and_displaced_lut_index_rejected(self) -> None:
        quote = BytePredicate.from_bytes([ord('"')])
        k_copy = proof.kernel(LoopSpec("scan_and_copy", predicate=quote), ("avx2", "bmi1", "popcnt"))
        self.assertTrue(verify_kernel_dual_smt(k_copy, lengths=(32,), check_aliasing=False).verified)
        for tag, replacement in (
            ("c2_scaled_lut", "    cmp byte ptr [r9 + rcx*2], 0\n"),
            ("c2_disp_pos256", "    cmp byte ptr [r9 + rcx + 256], 0\n"),
            ("c2_disp_neg1", "    cmp byte ptr [r9 + rcx - 1], 0\n"),
        ):
            mut = self._mutate_kernel_asm(k_copy, "    cmp byte ptr [r9 + rcx], 0\n", replacement, tag)
            res = verify_kernel_dual_smt(mut, lengths=(32,), check_aliasing=False)
            self.assertFalse(res.verified, f"{tag} was falsely verified")
            self.assertEqual(res.bitwuzla_status, "sat", tag)
            self.assertEqual(res.z3_status, "sat", tag)
            with self.assertRaises(ValueError):
                proof.machine(mut)

    def test_58_trap_c3_wide_scalar_memory_access_rejected(self) -> None:
        quote = BytePredicate.from_bytes([ord('"')])
        k_copy = proof.kernel(LoopSpec("scan_and_copy", predicate=quote), ("avx2", "bmi1", "popcnt"))
        # C3a: 2-byte WORD load reads 1 byte past group end at index 31
        m_load = self._mutate_kernel_asm(
            k_copy,
            "    movzx ecx, byte ptr [rsi + rax]\n",
            "    movzx ecx, word ptr [rsi + rax]\n    movzx ecx, cl\n",
            "c3_word_load",
        )
        res_load = verify_kernel_dual_smt(m_load, lengths=(32,), check_aliasing=False)
        self.assertFalse(res_load.verified)
        self.assertEqual(res_load.bitwuzla_status, "sat")
        self.assertEqual(res_load.z3_status, "sat")
        with self.assertRaises(ValueError):
            proof.machine(m_load)

        # C3b: 2-byte WORD store writes 1 byte past group end at index 31
        m_store = self._mutate_kernel_asm(
            k_copy,
            "    mov byte ptr [rdi + rax], cl\n",
            "    mov word ptr [rdi + rax], cx\n",
            "c3_word_store",
        )
        res_store = verify_kernel_dual_smt(m_store, lengths=(32,), check_aliasing=False)
        self.assertFalse(res_store.verified)
        self.assertEqual(res_store.bitwuzla_status, "sat")
        self.assertEqual(res_store.z3_status, "sat")
        with self.assertRaises(ValueError):
            proof.machine(m_store)

    def test_59_trap_c4_vmovdqa_unaligned_load_and_store_rejected(self) -> None:
        quote = BytePredicate.from_bytes([ord('"')])
        k_scan = proof.kernel(LoopSpec("scan_until", predicate=quote), ("avx2", "bmi1", "popcnt"))
        m_load = self._mutate_kernel_asm(
            k_scan, "vmovdqu ymm0, [rdi + rax]", "vmovdqa ymm0, [rdi + rax]", "c4_vmovdqa_load"
        )
        res_load = verify_kernel_dual_smt(m_load, lengths=(32,), check_aliasing=False)
        self.assertFalse(res_load.verified)
        self.assertEqual(res_load.bitwuzla_status, "sat")
        self.assertEqual(res_load.z3_status, "sat")
        with self.assertRaises(ValueError):
            proof.machine(m_load)

        tr_flip = ByteTransform.from_callable(lambda b: b ^ 0x5A)
        k_map = proof.kernel(LoopSpec("lane_map", transform=tr_flip), ("avx2", "bmi1", "popcnt"))
        store_line = next(ln for ln in k_map.asm_source.splitlines() if "vmovdqu [rdi + rax]," in ln)
        m_store = self._mutate_kernel_asm(
            k_map, store_line, store_line.replace("vmovdqu", "vmovdqa", 1), "c4_vmovdqa_store"
        )
        res_store = verify_kernel_dual_smt(m_store, lengths=(32,), check_aliasing=False)
        self.assertFalse(res_store.verified)
        self.assertEqual(res_store.bitwuzla_status, "sat")
        self.assertEqual(res_store.z3_status, "sat")
        with self.assertRaises(ValueError):
            proof.machine(m_store)

    def test_60_c5_proof_machine_subprocess_signal_retry_and_fail_closed(self) -> None:
        quote = BytePredicate.from_bytes([ord('"')])
        k_scan = proof.kernel(LoopSpec("scan_until", predicate=quote), ("avx2", "bmi1", "popcnt"))
        real_cmd = proof._machine_worker_cmd()

        # (a) Signal crash on attempt 1 + clean pass on attempt 2 -> retries once and succeeds!
        with tempfile.TemporaryDirectory() as td:
            counter_file = Path(td) / "count.txt"
            once_script = "\n".join([
                "import os, pathlib, resource, signal, sys",
                "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))",
                f"p = pathlib.Path({str(counter_file)!r})",
                "n = int(p.read_text()) if p.exists() else 0",
                "p.write_text(str(n + 1))",
                "data = sys.stdin.buffer.read()",
                "if n == 0:",
                f"    print({k_scan.code_sha256!r}, flush=True)",
                "    os.kill(os.getpid(), signal.SIGSEGV)",
                f"sys.path.insert(0, {str(TOOLS_DIR)!r})",
                "from pare_x86_cegis_vec.proof import _deserialize_kernel_for_worker, _machine_in_process",
                "print(_machine_in_process(_deserialize_kernel_for_worker(data)))",
            ])
            with patch.object(proof, "_machine_worker_cmd", return_value=[sys.executable, "-B", "-c", once_script]):
                retried = proof.machine(k_scan)
            self.assertTrue(retried)
            self.assertEqual(int(counter_file.read_text()), 2)

        # (b) Signal crash on BOTH attempts -> fails closed even with fake stdout, NEVER caches!
        with tempfile.TemporaryDirectory() as td:
            counter_file = Path(td) / "crash_count.txt"
            double_crash_script = (
                "import os, pathlib, resource, signal, sys; "
                "resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); "
                f"p = pathlib.Path({str(counter_file)!r}); "
                "n = int(p.read_text()) if p.exists() else 0; "
                "p.write_text(str(n + 1)); "
                "sys.stdin.buffer.read(); "
                f"print({k_scan.code_sha256!r}, flush=True); "
                "os.kill(os.getpid(), signal.SIGSEGV)"
            )
            cache_dir = Path(td) / "cache"
            with patch.dict(os.environ, {"PARE_CACHE": str(cache_dir)}):
                with patch.object(
                    proof, "_machine_worker_cmd", return_value=[sys.executable, "-B", "-c", double_crash_script]
                ):
                    with self.assertRaises(ValueError):
                        proof.certify(k_scan)
            self.assertEqual(int(counter_file.read_text()), 2)
            # Zero proof JSON files cached on crash!
            self.assertEqual(list(cache_dir.rglob("*.json")), [])

        # (c) Non-signal error exit -> fails immediately WITHOUT retry!
        with tempfile.TemporaryDirectory() as td:
            counter_file = Path(td) / "err_count.txt"
            err_script = (
                "import pathlib, sys; "
                f"p = pathlib.Path({str(counter_file)!r}); "
                "n = int(p.read_text()) if p.exists() else 0; "
                "p.write_text(str(n + 1)); "
                "sys.stdin.buffer.read(); "
                "sys.exit(1)"
            )
            with patch.object(proof, "_machine_worker_cmd", return_value=[sys.executable, "-B", "-c", err_script]):
                with self.assertRaises(ValueError):
                    proof.machine(k_scan)
            self.assertEqual(int(counter_file.read_text()), 1)

        # Sanity: real command works cleanly without retry
        self.assertEqual(real_cmd[0], sys.executable)


class TestInlineProofs(unittest.TestCase):
    def test_short_groups(self):
        from pare_x86_cegis_vec.shortstr import Body, features, Unsupported

        predicates = [
            BytePredicate.from_bytes([0]),
            BytePredicate.from_bytes([34, 255]),
            BytePredicate.from_bytes([34]).complement(),
            BytePredicate.from_bytes([0, 1]).complement(),
            BytePredicate.from_bytes(list(range(128))),
            BytePredicate.from_bytes(list(range(128, 256))),
        ]
        for kind in ("scan_until", "count_match"):
            specs = [LoopSpec(kind, predicate=p) for p in predicates]
            specs.extend(LoopSpec(kind, param_kind=k) for k in ("eq_byte", "ne_byte"))
            for spec in specs:
                body = Body("probe.", {}, spec, "%x" if spec.param_kind else None, features(""))
                body.swar("%src")
                self.assertNotIn("<16 x", "".join(body.lines))
                body.vector("%src")
                self.assertFalse(body.ssse3)
                self.assertTrue(all(p["bitwuzla"] == p["z3"] == "unsat" for p in body.proofs))
        for k in (1, 2, 3, 4):
            p = BytePredicate.from_callable(lambda b: b // 48 < k and b % 48 < 5)
            body = Body("probe.", {}, LoopSpec("scan_until", p), None, features(""))
            body.vector("%src")
            self.assertFalse(body.ssse3)
        for end in (128, 256):
            p = BytePredicate.from_callable(lambda b: b < end and b % 5 == 0)
            for flags in ("", "+avx2,-ssse3", "+ssse3,-sse2"):
                body = Body("probe.", {}, LoopSpec("scan_until", p), None, features(flags))
                with self.assertRaises(Unsupported):
                    body.vector("%src")
            body = Body("probe.", {}, LoopSpec("scan_until", p), None, features("+ssse3"))
            body.vector("%src")
            self.assertIn("llvm.x86.ssse3.pshuf.b.128", body.decls)

    def test_mutated_inline_operations_are_rejected(self):
        from pare_x86_cegis_vec import shortstr as short
        from pare_x86_loopsynth.proof import Reject

        spec = LoopSpec("scan_until", BytePredicate.from_bytes([17]))
        with patch.object(short, "H", short.H >> 8), self.assertRaises(Reject):
            short.Body("m.", {}, spec, None, {"sse2"}).swar("%p")
        with patch.object(cegis_synth, "_circular_runs", return_value=[(18, 1)]), self.assertRaises(
            Reject
        ):
            short.Body("m.", {}, spec, None, {"sse2"}).vector("%p")
        lut = LoopSpec("scan_until", BytePredicate.from_callable(lambda b: b % 7 == 0))
        correct = short.Body.lut

        def swapped(self, table, index):
            return correct(self, list(reversed(table)), index)

        with patch.object(short.Body, "lut", swapped), self.assertRaises(Reject):
            short.Body("m.", {}, lut, None, {"sse2", "ssse3"}).vector("%p")

    def test_swar_borrow_is_not_a_population_mask(self):
        import z3 as z
        from pare_x86_cegis_vec.shortstr import ONES, H, ctpop
        from pare_x86_loopsynth.proof import dual

        x = z.BitVec("word", 64)
        bad = (x - ONES) & ~x & H
        ref = sum(z.If(z.Extract(i + 7, i, x) == 0, z.BitVecVal(1, 64), 0) for i in range(0, 64, 8))
        s = z.Solver()
        s.add(ctpop(bad) != ref)
        result = dual("(set-logic QF_BV)\n" + s.sexpr(), False)
        self.assertEqual((result["bitwuzla"], result["z3"]), ("sat", "sat"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
