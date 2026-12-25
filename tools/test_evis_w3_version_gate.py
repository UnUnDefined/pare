#!/usr/bin/env python3
"""Tests for Wave 3 Track 2: version-hint gates (Rules 1-3) and stack-buffer Formulas::make."""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from pare_contract import schema  # noqa: E402
from pare_opt_hints import build, planner, versions  # noqa: E402
from pare_opt_x86_ext import kernels  # noqa: E402

PLUGIN_REL = ROOT / "target/evis/libevis.so"
PLUGIN_ASAN = ROOT / "target/evis/asan/libevis.so"


def make_loop_contract(
    *,
    extra_nodes=None,
    panic_conds=None,
    depth=1,
    header_block=2,
    panic_to_block=10,
    normal_to_block=4,
    extra_live_ins=None,
):
    """Build a minimal schema-valid pare.region_contract.v2 counted loop for unit-testing versions.py.

    Base nodes:
      0: const i64 0
      1: const i64 1
      2: livein i64 x=0 (arg 0: trip count n)
      3: livein i64 x=1 (arg 1: slice length len1)
      4: livein i64 x=2 (arg 2: slice length len2 / base)
      5: phi i64 x=0 (i = 0, step 1)
      6: add i64 5, 1 (i + 1)
      7: eq i1 6, 2 (latch exit: i + 1 == n)
      8: not i1 7 (backedge)
      9: load i32 x=0 (loaded u32 from memory inside loop)
     10: zext i64 9 (u32 -> u64, most = 2^32 - 1)
     11: const i64 255
     12: and i64 10, 11 (u8 masked index, most = 255)
     13: const i64 32767
     14: and i64 10, 13 (15-bit masked index, most = 32767)
     15: const i64 2147483647
     16: and i64 10, 15 (u31 masked index, most = 2^31 - 1)
     17: uge i1 5, 3 (panic cond: i >= len1 -> valid affine guard i < len1)
     18: uge i1 10, 4 (panic cond: zext(u32) >= len2 -> impossible guard 2^32-1 < len2)
     19: uge i1 12, 4 (panic cond: (u32 & 255) >= len2 -> valid guard 255 < len2)
     20: uge i1 14, 4 (panic cond: (u32 & 32767) >= len2 -> valid guard 32767 < len2)
     21: uge i1 16, 4 (panic cond: (u32 & 2^31-1) >= len2 -> impossible guard 2^31-1 < len2)
     22: const i1 1 (effect guard)
     23: livein i64 x=3 (arg 3: ptr p)
    """
    nodes = [
        {"op": "const", "w": 64, "v": "0"},
        {"op": "const", "w": 64, "v": "1"},
        {"op": "livein", "w": 64, "x": 0},
        {"op": "livein", "w": 64, "x": 1},
        {"op": "livein", "w": 64, "x": 2},
        {"op": "phi", "w": 64, "x": 0},
        {"op": "add", "w": 64, "a": [5, 1]},
        {"op": "eq", "w": 1, "a": [6, 2]},
        {"op": "not", "w": 1, "a": [7]},
        {"op": "load", "w": 32, "x": 0},
        {"op": "zext", "w": 64, "a": [9]},
        {"op": "const", "w": 64, "v": "255"},
        {"op": "and", "w": 64, "a": [10, 11]},
        {"op": "const", "w": 64, "v": "32767"},
        {"op": "and", "w": 64, "a": [10, 13]},
        {"op": "const", "w": 64, "v": "2147483647"},
        {"op": "and", "w": 64, "a": [10, 15]},
        {"op": "uge", "w": 1, "a": [5, 3]},
        {"op": "uge", "w": 1, "a": [10, 4]},
        {"op": "uge", "w": 1, "a": [12, 4]},
        {"op": "uge", "w": 1, "a": [14, 4]},
        {"op": "uge", "w": 1, "a": [16, 4]},
        {"op": "const", "w": 1, "v": "1"},
        {"op": "livein", "w": 64, "x": 3},
    ]
    if extra_nodes:
        nodes.extend(extra_nodes)

    live_ins = [
        {"node": 2, "kind": "argument", "arg": 0, "ptr": False, "dominates_header": True, "noundef": True, "def": None},
        {"node": 3, "kind": "argument", "arg": 1, "ptr": False, "dominates_header": True, "noundef": True, "def": None},
        {"node": 4, "kind": "argument", "arg": 2, "ptr": False, "dominates_header": True, "noundef": True, "def": None},
        {"node": 23, "kind": "argument", "arg": 3, "ptr": True, "dominates_header": True, "noundef": True, "def": None,
         "align": 4, "noalias": False, "nonnull": True, "readonly": True, "writeonly": False, "can_be_freed": False,
         "dereferenceable": 4, "dereferenceable_or_null": 4},
    ]
    if extra_live_ins:
        live_ins.extend(extra_live_ins)

    if panic_conds is None:
        panic_conds = [17]

    exits = []
    for idx, cond in enumerate(panic_conds):
        exits.append({
            "from_block": header_block,
            "to_block": panic_to_block + idx,
            "target_kind": "noreturn_panic",
            "noreturn_callee": "panic_bounds_check",
            "effects_on_the_way": False,
            "cond": cond,
            "ord": idx + 1,
            "effects_before": [0],
            "live_outs": [],
        })
    exits.append({
        "from_block": header_block + 1,
        "to_block": normal_to_block,
        "target_kind": "normal",
        "cond": 7,
        "ord": len(panic_conds) + 1,
        "effects_before": [0],
        "live_outs": [],
    })

    c = {
        "schema": schema.REGION,
        "kind": "loop",
        "contract_complete": True,
        "region_mode": "full",
        "has_fallback_exit": False,
        "metadata": {
            "module": "w3_test",
            "function": "test_fn",
            "demangled": "test_fn",
            "region_id": f"test_fn#L{header_block}",
            "hook": "optimizer_early",
            "opt_level": "3",
            "optsize": False,
            "header": f"#{header_block}",
            "header_block": header_block,
            "blocks": 3,
            "instructions": 4,
            "loop_index": 0,
            "depth": depth,
            "innermost": True,
            "loop_simplify_form": True,
            "rotated": True,
            "inlined_inner_loops": [],
            "inlined_calls": [],
            "has_undef": False,
            "undef_decides": False,
            "has_float": False,
        },
        "live_ins": live_ins,
        "trip": {
            "trip_kind": "counted",
            "trip_bounded": True,
            "exact": None,
            "symbolic_max": 2,
            "constant_max": None,
            "counted_exits": [{"block": header_block + 1, "count": 2, "exact": True, "source": "term", "requires": None}],
        },
        "direct_live_outs": [],
        "live_outs_made_at": [],
        "effects": [{
            "kind": "load",
            "ord": 0,
            "block": header_block,
            "inst": 1,
            "guard": 22,
            "volatile": False,
            "atomic": False,
            "per_iteration_noalias_metadata": False,
            "noundef": True,
            "addr": 23,
            "value": 9,
            "bytes": 4,
            "align": 4,
            "object": 0,
            "object_offset": 0,
            "global": -1,
            "load_after_store": False,
        }],
        "footprint": {
            "ranges": [{
                "kind": "invariant",
                "source": "term_linear",
                "is_affine": True,
                "extent_proved": True,
                "base": 23,
                "start": 0,
                "stride": 0,
                "start_bytes": 0,
                "stride_bytes": 0,
                "lo": 23,
                "hi": 23,
            }],
            "dependences": [],
        },
        "exits": exits,
        "accounting": {
            "instructions": 4,
            "roles": [["phi", "phi", 5], ["load", "load", 9], ["icmp", "term", 7], ["br", "exit"]],
        },
        "function": {"complete": False, "reason": ""},
        "body": {
            "phis": [{
                "node": 5,
                "ptr": False,
                "noundef": True,
                "made_at": [header_block, 0],
                "init": 0,
                "next": 6,
                "affine": {"start": 0, "step": 1, "source": "scev", "nuw": True, "nsw": False},
            }],
            "backedge": 8,
            "no_poison_facts": [],
            "assumes": [],
            "entry_conditions": [],
            "opaque": [],
            "nodes": nodes,
        },
        "objects": [{
            "kind": "argument",
            "identified": True,
            "dereferenceable": 4,
            "dereferenceable_or_null": 4,
            "can_be_freed": False,
            "align": 4,
            "noalias": False,
            "nonnull": True,
            "readonly": True,
            "writeonly": False,
        }],
        "globals": [],
        "unaccounted": [],
    }
    return schema.validate(c)


def make_chain_guard(n_ops, with_first=False):
    """Build a synthetic guard op list with exact `versions.operations(ops, first) == n_ops`."""
    # Start with arg0 (idx 0) and const 1 (idx 1), chain (n_ops - 1) adds, then 1 ult against arg1.
    assert n_ops >= 1
    ops = [
        {"op": "arg", "w": 64, "at": 0},
        {"op": "const", "w": 64, "v": "1"},
        {"op": "arg", "w": 64, "at": 1},
    ]
    cur = 0
    for _ in range(n_ops - 1):
        ops.append({"op": "add", "w": 64, "a": [cur, 1]})
        cur = len(ops) - 1
    ops.append({"op": "ult", "w": 1, "a": [cur, 2]})
    body_idx = len(ops) - 1
    if not with_first:
        return ops, None
    # Add a 3-op first check: ule(4, add(arg0, -1))
    ops.append({"op": "const", "w": 64, "v": "4"})
    c4 = len(ops) - 1
    ops.append({"op": "const", "w": 64, "v": str((1 << 64) - 1)})
    cm1 = len(ops) - 1
    ops.append({"op": "add", "w": 64, "a": [0, cm1]})
    n_minus_1 = len(ops) - 1
    ops.append({"op": "ule", "w": 1, "a": [c4, n_minus_1]})
    first_idx = len(ops) - 1
    ops.append({"op": "and", "w": 1, "a": [first_idx, body_idx]})
    return ops, first_idx


class Rule1UnreachableBoundTests(unittest.TestCase):
    def test_rejects_u32_and_u31_and_u32_plus_const_and_u61_add(self):
        # 1. u32::MAX (4294967295) from zext i32 -> i64
        c_u32 = make_loop_contract(panic_conds=[18])
        with self.assertRaisesRegex(versions.NoGuard, "unreachable"):
            versions.guard(c_u32, [0])

        # 2. u31::MAX (2147483647, varisat::schedule_step shape)
        c_u31 = make_loop_contract(panic_conds=[21])
        with self.assertRaisesRegex(versions.NoGuard, "unreachable"):
            versions.guard(c_u31, [0])

        # 3. 2^32 + 1 (lewton::BitpackCursor::read_huffman shape: zext(u32) + 2 >= len)
        c_u32_p2 = make_loop_contract(
            extra_nodes=[
                {"op": "const", "w": 64, "v": "2"},
                {"op": "add", "w": 64, "a": [10, 24]},
                {"op": "uge", "w": 1, "a": [25, 4]},
            ],
            panic_conds=[26],
        )
        with self.assertRaisesRegex(versions.NoGuard, "unreachable"):
            versions.guard(c_u32_p2, [0])

        # 4. base + (2^32 - 1) < len (fundsp::BigBlockAdapter shape: add(livein, zext(u32_load)))
        c_base_u32 = make_loop_contract(
            extra_nodes=[
                {"op": "add", "w": 64, "a": [3, 10]},  # len1 + zext(u32) -> extra = 2^32 - 1 added to livein
                {"op": "uge", "w": 1, "a": [24, 4]},
            ],
            panic_conds=[25],
        )
        with self.assertRaisesRegex(versions.NoGuard, "unreachable"):
            versions.guard(c_base_u32, [0])

    def test_exact_reach_boundaries(self):
        R = versions.REACH
        nodes = [
            {"op": "livein", "w": 64, "x": 0},              # 0: dynamic len
            {"op": "const", "w": 64, "v": str(R - 2)},      # 1
            {"op": "const", "w": 64, "v": str(R - 1)},      # 2
            {"op": "const", "w": 64, "v": str(R)},          # 3
            {"op": "const", "w": 64, "v": str((1 << 64) - 1)},  # 4: -1
            {"op": "ult", "w": 1, "a": [2, 0]},             # 5: (R-1) < len  => len >= R  (UNREACHABLE)
            {"op": "ule", "w": 1, "a": [3, 0]},             # 6: R <= len     => len >= R  (UNREACHABLE)
            {"op": "ult", "w": 1, "a": [1, 0]},             # 7: (R-2) < len  => len >= R-1 (REACHABLE)
            {"op": "ule", "w": 1, "a": [2, 0]},             # 8: (R-1) <= len => len >= R-1 (REACHABLE)
            {"op": "ult", "w": 1, "a": [0, 3]},             # 9: len < R (upper bound, REACHABLE)
            {"op": "not", "w": 1, "a": [9]},                # 10: !(len < R)  => len >= R  (UNREACHABLE)
            {"op": "ult", "w": 1, "a": [0, 2]},             # 11: len < R-1
            {"op": "not", "w": 1, "a": [11]},               # 12: !(len < R-1) => len >= R-1 (REACHABLE)
            {"op": "ule", "w": 1, "a": [0, 2]},             # 13: len <= R-1
            {"op": "not", "w": 1, "a": [13]},               # 14: !(len <= R-1) => len >= R (UNREACHABLE)
            {"op": "add", "w": 64, "a": [0, 4]},            # 15: len + (-1) (negative offset)
            {"op": "ult", "w": 1, "a": [15, 0]},            # 16: (len - 1) < len (REACHABLE)
            {"op": "add", "w": 64, "a": [0, 2]},            # 17: base + (R-1)
            {"op": "ult", "w": 1, "a": [17, 0]},            # 18: base + (R-1) < len (UNREACHABLE)
            {"op": "const", "w": 64, "v": str(1 << 62)},    # 19: sizes() overflow check
            {"op": "ult", "w": 1, "a": [0, 19]},            # 20: len < 2^62 (REACHABLE)
            {"op": "slt", "w": 1, "a": [2, 0]},             # 21: (R-1) <s len (UNREACHABLE)
            {"op": "slt", "w": 1, "a": [1, 0]},             # 22: (R-2) <s len (REACHABLE)
        ]
        self.assertTrue(versions._unreachable(nodes, 5))
        self.assertTrue(versions._unreachable(nodes, 6))
        self.assertFalse(versions._unreachable(nodes, 7))
        self.assertFalse(versions._unreachable(nodes, 8))
        self.assertFalse(versions._unreachable(nodes, 9))
        self.assertTrue(versions._unreachable(nodes, 10))
        self.assertFalse(versions._unreachable(nodes, 12))
        self.assertTrue(versions._unreachable(nodes, 14))
        self.assertFalse(versions._unreachable(nodes, 16))
        self.assertTrue(versions._unreachable(nodes, 18))
        self.assertFalse(versions._unreachable(nodes, 20))
        self.assertTrue(versions._unreachable(nodes, 21))
        self.assertFalse(versions._unreachable(nodes, 22))

    def test_allows_small_masks_and_constant_rhs_upper_bounds(self):
        # u8 index (most = 255) -> accepted
        c_u8 = make_loop_contract(panic_conds=[19])
        _, ops, _ = versions.guard(c_u8, [0])
        self.assertTrue(ops)

        # 15-bit FFT mask (most = 32767) -> accepted
        c_15 = make_loop_contract(panic_conds=[20])
        _, ops, _ = versions.guard(c_15, [0])
        self.assertTrue(ops)

        # Constant RHS upper bound (bzip2 shape: i + 62 < 2097183) -> accepted
        c_bzip = make_loop_contract(
            extra_nodes=[
                {"op": "const", "w": 64, "v": "62"},
                {"op": "add", "w": 64, "a": [5, 24]},
                {"op": "const", "w": 64, "v": "2097183"},
                {"op": "uge", "w": 1, "a": [25, 26]},
            ],
            panic_conds=[27],
        )
        _, ops, _ = versions.guard(c_bzip, [0])
        self.assertTrue(ops)

    def test_partial_recovery_drops_unreachable_exit_keeps_valid(self):
        # Exit 0: valid affine `i < len1`; Exit 1: unreachable `u32::MAX < len2`
        c = make_loop_contract(panic_conds=[17, 18], depth=1, panic_to_block=10)
        found = versions.best(c, [0, 1], lambda _copy, _exit: True)
        self.assertIsNotNone(found)
        _, _, _, kept = found
        self.assertEqual(kept, [0])


class Rule2SingleExitCapTests(unittest.TestCase):
    def test_single_exit_cap_and_multi_exit_cap(self):
        for n_ops, ways, exits_left, want in [
            (11, 1, 1, True),   # bzip2 valid single-exit
            (12, 1, 1, True),   # exact boundary SINGLE_EXIT_PER_WAY * 1
            (13, 1, 1, False),  # just over cap
            (18, 1, 1, False),  # naga::make_rule
            (20, 1, 1, False),  # naga::Validator::validate_impl
            (13, 2, 1, True),   # ml_kem::NttPolynomial::ntt_inverse
            (17, 2, 1, True),   # yazi::decode::inflate
            (24, 2, 1, True),   # exact boundary SINGLE_EXIT_PER_WAY * 2
            (25, 2, 1, False),  # over cap for 2 ways
            (5, 1, 2, True),    # multi-exit at PER_WAY * 1
            (6, 1, 2, False),   # multi-exit over PER_WAY * 1
            (10, 2, 2, True),   # multi-exit at PER_WAY * 2
            (11, 2, 2, False),  # multi-exit over PER_WAY * 2
        ]:
            ops, first = make_chain_guard(n_ops, with_first=False)
            self.assertEqual(versions.operations(ops, first), n_ops)
            self.assertEqual(
                versions.worth(ops, first, ways, exits_left),
                want,
                f"n_ops={n_ops} ways={ways} exits_left={exits_left}",
            )

    def test_first_part_excluded_from_single_exit_budget(self):
        ops_ok, first_ok = make_chain_guard(12, with_first=True)
        self.assertEqual(versions.operations(ops_ok, first_ok), 12)
        self.assertTrue(versions.worth(ops_ok, first_ok, 1, 1))

        ops_bad, first_bad = make_chain_guard(13, with_first=True)
        self.assertEqual(versions.operations(ops_bad, first_bad), 13)
        self.assertFalse(versions.worth(ops_bad, first_bad, 1, 1))


class Rule3LargeFunctionPartialNestedTests(unittest.TestCase):
    def test_rejects_partial_nested_in_large_function(self):
        # fancy_regex::vm::run shape: depth=2/3, panic target at block 662, only 1 of 2 panics provable
        for depth in (2, 3):
            c = make_loop_contract(panic_conds=[17, 19], depth=depth, header_block=50, panic_to_block=662)
            self.assertGreaterEqual(versions._function_span(c), versions.LARGE_FUNCTION_BLOCKS)
            found = versions.best(c, [0, 1], lambda _copy, i: i == 0)
            self.assertIsNone(found, f"depth={depth} should reject partial nested version in large fn")

    def test_allows_complete_nested_in_large_function(self):
        # yazi::decode::inflate / num_bigint::mac3_u64 shape: depth=3, large fn, ALL panics closed
        c = make_loop_contract(panic_conds=[17, 19], depth=3, header_block=50, panic_to_block=662)
        found = versions.best(c, [0, 1], lambda _copy, _i: True)
        self.assertIsNotNone(found)
        self.assertEqual(found[3], [0, 1])

    def test_allows_partial_at_depth1_or_small_function_and_exact_span_boundary(self):
        # Top-level (depth=1) in large function -> allowed
        c_top = make_loop_contract(panic_conds=[17, 19], depth=1, header_block=50, panic_to_block=662)
        found_top = versions.best(c_top, [0, 1], lambda _copy, i: i == 0)
        self.assertIsNotNone(found_top)
        self.assertEqual(found_top[3], [0])

        # Nested (depth=2) in small function (span = LARGE_FUNCTION_BLOCKS - 1) -> allowed
        # Note panic_to_block + 1 is max block index for 2 exits, so span = panic_to_block + 2
        just_under = versions.LARGE_FUNCTION_BLOCKS - 3
        c_small = make_loop_contract(panic_conds=[17, 19], depth=2, header_block=10, panic_to_block=just_under)
        self.assertEqual(versions._function_span(c_small), versions.LARGE_FUNCTION_BLOCKS - 1)
        found_small = versions.best(c_small, [0, 1], lambda _copy, i: i == 0)
        self.assertIsNotNone(found_small)
        self.assertEqual(found_small[3], [0])

        # Exact boundary (span == LARGE_FUNCTION_BLOCKS) -> rejected
        c_at = make_loop_contract(panic_conds=[17, 19], depth=2, header_block=10, panic_to_block=just_under + 1)
        self.assertEqual(versions._function_span(c_at), versions.LARGE_FUNCTION_BLOCKS)
        self.assertIsNone(versions.best(c_at, [0, 1], lambda _copy, i: i == 0))


class EndToEndRustVersionGateTests(unittest.TestCase):
    def test_rust_u32_index_rejected_while_affine_kept(self):
        src = """#![crate_type = "cdylib"]
#[no_mangle] #[inline(never)]
pub fn bad_u32_index(s: &[u32], idx: &[u32]) -> u64 {
    let mut acc = 0u64;
    for &k in idx {
        acc = acc.wrapping_mul(31).wrapping_add(s[k as usize] as u64);
    }
    acc
}
#[no_mangle] #[inline(never)]
pub fn good_affine_copy(s: &[u32], at: usize) -> u64 {
    let mut out = [0u32; 64];
    let o = &mut out[..std::hint::black_box(64)];
    let mut i = 0;
    while i < s.len() {
        o[at + i] = s[i];
        i += 1;
    }
    o.iter().fold(7u64, |t, &x| t.rotate_left(5) ^ x as u64)
}
"""
        with tempfile.TemporaryDirectory(prefix="evis-w3-gate-") as d:
            where = Path(d)
            rs = where / "t.rs"
            rs.write_text(src, encoding="utf-8")
            so = where / "t.so"
            build.rustc(rs, so, "record", where / "record", None, ("-Cpanic=unwind",))
            m = planner.plan(where / "record/contracts", where / "record/record", workers=2, everywhere=True)
            by_fn = {f["function"]: [h for h in f["hints"] if h["kind"] == "version"] for f in m["functions"]}
            self.assertEqual(by_fn.get("bad_u32_index", []), [], f"unexpected version hint on bad_u32_index: {by_fn}")
            self.assertEqual(len(by_fn.get("good_affine_copy", [])), 1, f"expected 1 version hint on good_affine_copy: {by_fn}")


class FormulasMakeParityAndHygieneTests(unittest.TestCase):
    IR = """target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @vec_constants_and_sums(ptr noalias %a, ptr noalias %b, ptr noalias %out, i64 %n) {
entry:
  %ok = icmp ugt i64 %n, 0
  br i1 %ok, label %loop, label %done
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %pa = getelementptr inbounds i64, ptr %a, i64 %i
  %pb = getelementptr inbounds i64, ptr %b, i64 %i
  %va = load i64, ptr %pa, align 8
  %vb = load i64, ptr %pb, align 8
  %x1 = add i64 %va, -1
  %x2 = xor i64 %x1, 3735928559
  %x3 = mul i64 %x2, 3
  %x4 = add i64 %x3, %vb
  %cond = icmp ult i64 %x4, 1000000
  %sel = select i1 %cond, i64 %x4, i64 0
  %outb = trunc i64 %sel to i8
  %po = getelementptr inbounds i8, ptr %out, i64 %i
  store i8 %outb, ptr %po, align 1
  %next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret void
}

define void @vec_early_exit(ptr noalias %in, ptr noalias %out, i64 %n) {
entry:
  %ok = icmp ugt i64 %n, 0
  br i1 %ok, label %loop, label %done
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %p = getelementptr inbounds i8, ptr %in, i64 %i
  %v = load i8, ptr %p, align 1
  %stop = icmp eq i8 %v, 0
  br i1 %stop, label %done, label %body
body:
  %w = xor i8 %v, 90
  %q = getelementptr inbounds i8, ptr %out, i64 %i
  store i8 %w, ptr %q, align 1
  %next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret void
}

define i32 @vec_reduce_and_bytes(ptr noalias %in, i64 %n) {
entry:
  %ok = icmp ugt i64 %n, 0
  br i1 %ok, label %loop, label %done
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %acc2, %loop ]
  %p = getelementptr inbounds i8, ptr %in, i64 %i
  %b = load i8, ptr %p, align 1
  %z = zext i8 %b to i32
  %m = mul i32 %z, 17
  %x = xor i32 %m, 255
  %acc2 = add i32 %acc, %x
  %next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  %res = phi i32 [ 0, %entry ], [ %acc2, %loop ]
  ret i32 %res
}
"""

    def test_formulas_make_has_zero_raw_ostream_or_tostring_calls(self):
        self.assertTrue(PLUGIN_REL.is_file(), f"missing {PLUGIN_REL}")
        nm = subprocess.run(["nm", str(PLUGIN_REL)], capture_output=True, text=True, check=True).stdout
        syms = [ln.split()[2] for ln in nm.splitlines() if "Formulas4make" in ln and " t " in f" {ln} "]
        self.assertEqual(len(syms), 1, f"expected 1 Formulas::make symbol, got {syms}")
        dis_raw = subprocess.run(
            ["objdump", "-d", f"--disassemble={syms[0]}", str(PLUGIN_REL)],
            capture_output=True, text=True, check=True,
        ).stdout
        dis = subprocess.run(["c++filt"], input=dis_raw, capture_output=True, text=True, check=True).stdout
        calls = [ln for ln in dis.splitlines() if re.search(r"\bcall\b", ln)]
        self.assertTrue(calls, "expected disassembled calls in Formulas::make")
        for ln in calls:
            self.assertNotIn("raw_ostream", ln, f"unexpected raw_ostream call: {ln}")
            self.assertNotIn("raw_string_ostream", ln, f"unexpected raw_string_ostream call: {ln}")
            self.assertNotIn("APInt::toString", ln, f"unexpected APInt::toString call: {ln}")

    def _run_survey(self, plugin, ir_text, asan=False):
        opt = kernels.LLVM / "opt"
        self.assertTrue(opt.is_file(), f"missing {opt}")
        with tempfile.TemporaryDirectory(prefix="evis-w3-ir-") as d:
            wd = Path(d)
            ll = wd / "in.ll"
            ll.write_text(ir_text, encoding="utf-8")
            survey = wd / "survey"
            env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_"))}
            env["EVIS_SURVEY"] = str(survey)
            env["EVIS_SURVEY_ENGINES"] = "vec"
            if asan:
                libasan = subprocess.run(["g++", "-print-file-name=libasan.so"], capture_output=True, text=True, check=True).stdout.strip()
                env["LD_PRELOAD"] = libasan
                env["ASAN_OPTIONS"] = "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1"
                env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            r = subprocess.run(
                [str(opt), f"-load-pass-plugin={plugin}", "-passes=evis-survey", "-disable-output", str(ll)],
                env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            out = {}
            for jf in sorted(survey.rglob("*.json")):
                # Key by directory (vec, reduce, vec/coldexit, vec/dynout, walker) since filename hashes temp path
                data = json.loads(jf.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "module" in data:
                    data["module"] = Path(data["module"]).name
                out[str(jf.parent.relative_to(survey))] = data
            return out

    def test_release_and_asan_survey_exact_parity(self):
        import test_evis_vec_coldexit as coldexit
        import test_evis_vec_reduce as reduce

        self.assertTrue(PLUGIN_REL.is_file(), f"missing {PLUGIN_REL}")
        self.assertTrue(PLUGIN_ASAN.is_file(), f"missing ASan plugin {PLUGIN_ASAN}")
        cases = {
            "reduce": reduce.module(reduce.plain("add", 32), reduce.chosen("xor", 8), reduce.mixed("or", 64)),
            "coldexit": coldexit.module(*list(coldexit.ALL.values())[:3]),
            "custom": self.IR,
        }
        total_turns = 0
        for label, ir_text in cases.items():
            rel = self._run_survey(PLUGIN_REL, ir_text, asan=False)
            asan = self._run_survey(PLUGIN_ASAN, ir_text, asan=True)
            self.assertEqual(rel, asan, f"{label}: Release and ASan/UBSan surveys diverged")
            for v in rel.values():
                if isinstance(v, dict):
                    total_turns += len(v.get("turns", {}))
                    total_turns += sum(1 for lp in v.get("loops", []) if isinstance(lp, dict) and "turn" in lp)
        self.assertGreaterEqual(total_turns, 6, f"expected >=6 surveyed turns exercising Formulas::make, got {total_turns}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
