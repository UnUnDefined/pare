#!/usr/bin/env python3
"""Wave 3 Track 5: canonical `.rodata` stripping, per-family code digests, compiled-block-bytes cache keys, and balanced dev84 worker shares.

    python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_w3_plan_speed.py
"""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from evis_bench import dev84  # noqa: E402
from evis_opt import _context  # noqa: E402
from pare_opt_x86_ext import coldexit_proofs, kernels, machine, proofs, reduce_proofs, turns, walker_proofs  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv  # noqa: E402

import test_evis_e2_adapters as e2  # noqa: E402

EARLY = _context.EARLY

IR_HEAD = 'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\ntarget triple = "x86_64-unknown-linux-gnu"\n'


def raw_link(ll_path, fn_name, pic=False):
    """Compile + link a single function WITHOUT `strip_unreferenced_rodata`, reproducing the pre-Track-5 binary."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        machine.run(kernels.LLVM / "opt", "-passes=default<O3>", ll_path, "-o", d / "k.bc")
        llc_args = ["-O3", "-function-sections", "-filetype=obj"] + (["-relocation-model=pic"] if pic else [])
        machine.run(kernels.LLVM / "llc", *llc_args, d / "k.bc", "-o", d / "k.o")
        (d / "one.ld").write_text("SECTIONS { .text 0 : SUBALIGN(32) { *(.text.%s) *(.rodata*) } /DISCARD/ : { *(*) } }" % fn_name)
        machine.run("ld", "--unresolved-symbols=ignore-all", "-T", d / "one.ld", "-e", fn_name, d / "k.o", "-o", d / "k.elf")
        machine.run("objcopy", "-O", "binary", "--only-section=.text", d / "k.elf", d / "k.bin")
        return (d / "k.bin").read_bytes()


def symbolic_outputs(code, name, n_streams=2):
    """Run `machine.I.Bounded` symbolically on `code` and return canonical Z3 sexprs of all written bytes and RAX."""
    ptrs = z.BitVecs(" ".join(["numbers", *(f"stream{i}" for i in range(n_streams))]), 64)
    areas = [machine.I.Region("numbers", ptrs[0], 64, word=8)]
    for i in range(n_streams):
        areas.append(machine.I.Region(f"stream{i}", ptrs[1 + i], 64, word=1, writable=(i == n_streams - 1)))
    proof = machine.I.Bounded(machine.I.Program(code), name, dict(zip(proofs.ARGS, ptrs)), areas)
    proof.start.env.regions["stack"] = machine.I.Region("stack", proof.entry[machine.X.RSP] - bv(1016), 1016, writable=True, align=16, unset=lambda d: True)
    out = []
    for st in proof.paths():
        writes = sorted(
            (at, st.env.read(at[0], at[1], 1).sexpr())
            for at in st.env.written
            if at[0] != "stack"
        )
        out.append((z.simplify(st.gpr[machine.X.RAX]).sexpr(), writes))
    return out


def _extra_rodata_ir(tag="extra"):
    """Unrelated function whose large vector constants bloat `.rodata*` and shift RIP-relative offsets (stored separately so opt -O3 cannot fold them)."""
    vecs = [
        f"<i32 {0x11110000 + i}, i32 {0x22220000 + i}, i32 {0x33330000 + i}, i32 {0x44440000 + i}, "
        f"i32 {0x55550000 + i}, i32 {0x66660000 + i}, i32 {0x77770000 + i}, i32 {0x88880000 + i}>"
        for i in range(1, 9)
    ]
    body = ["  %v0 = load <8 x i32>, ptr %0, align 1"]
    for i, vec in enumerate(vecs):
        body.append(f"  %p{i} = getelementptr i8, ptr %1, i64 {32 * i}")
        body.append(f"  %s{i} = xor <8 x i32> %v0, {vec}")
        body.append(f"  store <8 x i32> %s{i}, ptr %p{i}, align 1")
    body.append("  ret void")
    return f'define void @unrelated_rodata_{tag}(ptr %0, ptr %1) nounwind "target-cpu"="x86-64-v3" {{\n' + "\n".join(body) + "\n}\n"


def _addconst_block_ir(fn_name, features="+avx2"):
    """Vector block that loads a non-splat 32-byte constant from `.rodata` (`vmovdqa`/`vpaddd`) and writes output."""
    const_vec = "<i32 305419896, i32 591751049, i32 878082192, i32 1164413335, i32 1450744478, i32 1737075621, i32 2023406764, i32 19088743>"
    return (
        f'define void @{fn_name}(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" "target-features"="{features}" {{\n'
        f"  %v = load <8 x i32>, ptr %1, align 1\n"
        f"  %s = add <8 x i32> %v, {const_vec}\n"
        f"  store <8 x i32> %s, ptr %2, align 1\n"
        f"  ret void\n"
        f"}}\n"
    )


def _branching_block_ir(fn_name, features="+avx2"):
    """Early-exit block (as in coldexit/walker) with a conditional branch AND a `.rodata` constant load."""
    const_vec = "<i32 101, i32 202, i32 303, i32 404, i32 505, i32 606, i32 707, i32 808>"
    return (
        f'define i32 @{fn_name}(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" "target-features"="{features}" {{\n'
        f"  %v = load <8 x i32>, ptr %1, align 1\n"
        f"  %eq = icmp eq <8 x i32> %v, zeroinitializer\n"
        f"  %m = bitcast <8 x i1> %eq to i8\n"
        f"  %any = icmp ne i8 %m, 0\n"
        f"  br i1 %any, label %leave, label %go\n"
        f"leave:\n"
        f"  ret i32 1\n"
        f"go:\n"
        f"  %s = add <8 x i32> %v, {const_vec}\n"
        f"  store <8 x i32> %s, ptr %2, align 1\n"
        f"  ret i32 0\n"
        f"}}\n"
    )


def _verify_rodata_invariants(testcase, raw, stripped):
    """Assert decoded opcodes and loaded constant values are 100% byte-for-byte identical before vs after stripping."""
    def walk(buf):
        out, work = {}, [0]
        while work:
            ip = work.pop()
            if ip in out:
                continue
            ins = iced.Decoder(64, buf[ip:min(len(buf), ip + 15)], ip=ip).decode()
            testcase.assertFalse(ins.is_invalid)
            out[ip] = ins
            if ins.flow_control == iced.FlowControl.NEXT:
                work.append(ins.next_ip)
            elif ins.flow_control == iced.FlowControl.UNCONDITIONAL_BRANCH:
                work.append(ins.near_branch_target)
            elif ins.flow_control == iced.FlowControl.CONDITIONAL_BRANCH:
                work.extend((ins.near_branch_target, ins.next_ip))
        return out

    before, after = walk(raw), walk(stripped)
    testcase.assertEqual(sorted(before), sorted(after))
    for ip in sorted(before):
        a, b = before[ip], after[ip]
        testcase.assertEqual((a.code, a.len, a.is_ip_rel_memory_operand), (b.code, b.len, b.is_ip_rel_memory_operand))
        if a.is_ip_rel_memory_operand:
            sz = iced.MemorySizeExt.size(a.memory_size)
            testcase.assertEqual(
                raw[a.ip_rel_memory_address:a.ip_rel_memory_address + sz],
                stripped[b.ip_rel_memory_address:b.ip_rel_memory_address + sz],
            )
            testcase.assertEqual(b.ip_rel_memory_address % 32, 0)


class RodataStripping(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        p = mock.patch.object(machine, "OUT", self.d / "out")
        p.start()
        self.addCleanup(p.stop)

    def test_unrelated_rodata_padding_canonicalizes_identically(self):
        a_ll = self.d / "a.ll"
        b_ll = self.d / "b.ll"
        a_ll.write_text(IR_HEAD + _addconst_block_ir("pare_ext_addc_8"))
        b_ll.write_text(IR_HEAD + _extra_rodata_ir("pad") + _addconst_block_ir("pare_ext_addc_8"))

        raw_a = raw_link(a_ll, "pare_ext_addc_8")
        raw_b = raw_link(b_ll, "pare_ext_addc_8")
        self.assertNotEqual(raw_a, raw_b, "unstripped binaries must differ when unrelated .rodata is present")
        self.assertGreater(len(raw_b), len(raw_a))

        stripped_a = machine.compiled(a_ll)["pare_ext_addc_8"]
        stripped_b = machine.compiled(b_ll)["pare_ext_addc_8"]
        self.assertEqual(stripped_a, stripped_b, "stripped binaries must be byte-for-byte identical")
        self.assertEqual(machine.strip_unreferenced_rodata(stripped_a), stripped_a, "stripping must be idempotent")
        self.assertLess(len(stripped_b), len(raw_b))

        _verify_rodata_invariants(self, raw_a, stripped_a)
        _verify_rodata_invariants(self, raw_b, stripped_b)
        self.assertEqual(symbolic_outputs(raw_a, "raw_a"), symbolic_outputs(stripped_a, "stripped_a"))
        self.assertEqual(symbolic_outputs(raw_b, "raw_b"), symbolic_outputs(stripped_b, "stripped_b"))

    def test_no_rodata_referenced_strips_all_trailing_bytes(self):
        fn = (
            'define void @pare_ext_plain_8(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" {\n'
            "  %v = load <8 x i32>, ptr %1, align 1\n"
            "  %s = add <8 x i32> %v, %v\n"
            "  store <8 x i32> %s, ptr %2, align 1\n"
            "  ret void\n"
            "}\n"
        )
        a_ll, b_ll = self.d / "p_a.ll", self.d / "p_b.ll"
        a_ll.write_text(IR_HEAD + fn)
        b_ll.write_text(IR_HEAD + _extra_rodata_ir("unused") + fn)
        raw_b = raw_link(b_ll, "pare_ext_plain_8")
        a_code = machine.compiled(a_ll)["pare_ext_plain_8"]
        b_code = machine.compiled(b_ll)["pare_ext_plain_8"]
        self.assertEqual(a_code, b_code)
        self.assertLess(len(b_code), len(raw_b))
        self.assertEqual(symbolic_outputs(raw_b, "raw_b"), symbolic_outputs(b_code, "stripped_b"))

    def test_coldexit_walker_and_reduce_compiled_strip_rodata(self):
        # coldexit (branching)
        ca, cb = self.d / "ce_a.ll", self.d / "ce_b.ll"
        ca.write_text(IR_HEAD + _branching_block_ir("pare_coldexit_deadbeef_8"))
        cb.write_text(IR_HEAD + _extra_rodata_ir("ce") + _branching_block_ir("pare_coldexit_deadbeef_8"))
        raw_cb = raw_link(cb, "pare_coldexit_deadbeef_8")
        ce_a = coldexit_proofs.compiled(ca)["pare_coldexit_deadbeef_8"]
        ce_b = coldexit_proofs.compiled(cb)["pare_coldexit_deadbeef_8"]
        self.assertEqual(ce_a, ce_b)
        self.assertLess(len(ce_b), len(raw_cb))
        _verify_rodata_invariants(self, raw_cb, ce_b)
        self.assertEqual(symbolic_outputs(raw_cb, "ce_raw"), symbolic_outputs(ce_b, "ce_stripped"))

        # walker (PIC + branching)
        wa, wb = self.d / "wk_a.ll", self.d / "wk_b.ll"
        wa.write_text(IR_HEAD + _branching_block_ir("pare_walker_abcd1234_8"))
        wb.write_text(IR_HEAD + _extra_rodata_ir("wk") + _branching_block_ir("pare_walker_abcd1234_8"))
        raw_wb = raw_link(wb, "pare_walker_abcd1234_8", pic=True)
        wk_a = walker_proofs.compiled(wa)["pare_walker_abcd1234_8"]
        wk_b = walker_proofs.compiled(wb)["pare_walker_abcd1234_8"]
        self.assertEqual(wk_a, wk_b)
        self.assertLess(len(wk_b), len(raw_wb))
        _verify_rodata_invariants(self, raw_wb, wk_b)
        self.assertEqual(symbolic_outputs(raw_wb, "wk_raw"), symbolic_outputs(wk_b, "wk_stripped"))

        # reduce (block + fold)
        ra, rb = self.d / "rd_a.ll", self.d / "rd_b.ll"
        fold_fn = _addconst_block_ir("pare_fold_red_8")
        ra.write_text(IR_HEAD + _addconst_block_ir("pare_ext_red_8") + fold_fn)
        rb.write_text(IR_HEAD + _extra_rodata_ir("rd") + _addconst_block_ir("pare_ext_red_8") + fold_fn)
        rd_a = reduce_proofs.compiled(ra)
        rd_b = reduce_proofs.compiled(rb)
        self.assertEqual(rd_a, rd_b)

    def test_conservative_fallbacks(self):
        pad = b"\x00" * 64 + b"\xaa" * 64
        # 1. RIP-relative LEA: `lea rax, [rip + 0x20]; ret`
        lea = b"\x48\x8d\x05" + struct.pack("<i", 0x20) + b"\xc3" + pad
        self.assertEqual(machine.strip_unreferenced_rodata(lea), lea)

        # 2. RIP-relative WRITE: `mov [rip + 0x20], eax; ret`
        wr = b"\x89\x05" + struct.pack("<i", 0x20) + b"\xc3" + pad
        self.assertEqual(machine.strip_unreferenced_rodata(wr), wr)

        # 3. RIP-relative READ-WRITE: `add [rip + 0x20], eax; ret`
        rmw = b"\x01\x05" + struct.pack("<i", 0x20) + b"\xc3" + pad
        self.assertEqual(machine.strip_unreferenced_rodata(rmw), rmw)

        # 4. CALL instruction: `call +0x10; ret`
        call = b"\xe8" + struct.pack("<i", 0x10) + b"\xc3" + pad
        self.assertEqual(machine.strip_unreferenced_rodata(call), call)

        # 5. Unresolved tail call `jmp 0` (at ip=1: `nop; jmp 0` -> rel32 = -6)
        tail0 = b"\x90\xe9" + struct.pack("<i", -6) + pad
        self.assertEqual(machine.strip_unreferenced_rodata(tail0), tail0)

        # 6. Out-of-range RIP-relative load (disp points past end of buffer)
        oob = b"\x8b\x05" + struct.pack("<i", 0x4000) + b"\xc3" + b"\x00" * 16
        self.assertEqual(machine.strip_unreferenced_rodata(oob), oob)

        # 7. RIP-relative load targeting inside `.text` (target < code_end)
        # ip=0..5: `mov eax, [rip + 0]`, ip=6: `nop; nop; nop; nop; ret` (code_end=11, target=6 < 11)
        in_text = b"\x8b\x05" + struct.pack("<i", 0) + b"\x90\x90\x90\x90\xc3" + pad
        self.assertEqual(machine.strip_unreferenced_rodata(in_text), in_text)

        # 8. Misaligned aligned-load: `vmovdqa ymm0, [rip + disp]` targeting offset 0x30 (48 % 32 == 16 != 0)
        # vmovdqa ymm0, [rip+disp32] is 8 bytes (ip=0..8), ret is ip=8..9, next_ip=8; disp=0x28 -> target=0x30
        misaligned_avx = b"\xc5\xfd\x6f\x05" + struct.pack("<i", 0x28) + b"\xc3" + b"\x00" * 128
        self.assertEqual(machine.strip_unreferenced_rodata(misaligned_avx), misaligned_avx)

        # 9. Misaligned legacy-SSE 16-byte load: `paddd xmm0, [rip + disp]` targeting offset 0x28 (40 % 16 == 8 != 0)
        # 66 0f fe 05 <disp32> (8 bytes, next_ip=8), disp=0x20 -> target=0x28
        misaligned_sse = b"\x66\x0f\xfe\x05" + struct.pack("<i", 0x20) + b"\xc3" + b"\x00" * 128
        self.assertEqual(machine.strip_unreferenced_rodata(misaligned_sse), misaligned_sse)

        # 10. Empty and truncated (no `ret`)
        self.assertEqual(machine.strip_unreferenced_rodata(b""), b"")
        self.assertEqual(machine.strip_unreferenced_rodata(b"\x90\x90\x90"), b"\x90\x90\x90")

    def test_end_to_end_dual_solver_proof_equivalence(self):
        """Bitwuzla + Z3 prove the real block both before and after `.rodata` stripping with identical queries."""
        fn = (
            'define void @pare_ext_xor_8(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" {\n'
            "  %v = load <8 x i32>, ptr %1, align 1\n"
            "  %s = xor <8 x i32> %v, <i32 305419896, i32 305419896, i32 305419896, i32 305419896, i32 305419896, i32 305419896, i32 305419896, i32 305419896>\n"
            "  store <8 x i32> %s, ptr %2, align 1\n"
            "  ret void\n"
            "}\n"
        )
        ll_a, ll_b = self.d / "proof_a.ll", self.d / "proof_b.ll"
        ll_a.write_text(IR_HEAD + fn)
        ll_b.write_text(IR_HEAD + _extra_rodata_ir("proof") + fn)
        raw_b = raw_link(ll_b, "pare_ext_xor_8")
        stripped_a = machine.compiled(ll_a)["pare_ext_xor_8"]
        stripped_b = machine.compiled(ll_b)["pare_ext_xor_8"]
        self.assertEqual(stripped_a, stripped_b)
        self.assertLess(len(stripped_b), len(raw_b))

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
        spec = {"name": "pare_ext_xor_8", "lanes": 8, "numbers": []}
        turn_obj = turns.Turn(json.dumps(turn_dict))

        q_raw = proofs.block_queries(turn_obj, spec, raw_b)
        q_stripped_a = proofs.block_queries(turn_obj, spec, stripped_a)
        q_stripped_b = proofs.block_queries(turn_obj, spec, stripped_b)
        # All semantic (non-address-folding identity) claims are bit-exact identical between raw and stripped.
        non_id = lambda qs: [(n, q.sexpr()) for n, q in qs if not n.endswith("/identities")]  # noqa: E731
        self.assertEqual(non_id(q_raw), non_id(q_stripped_b))
        # Across differently padded modules, EVERY query including /identities is bit-exact identical after stripping.
        self.assertEqual([(n, q.sexpr()) for n, q in q_stripped_a], [(n, q.sexpr()) for n, q in q_stripped_b])

        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1"}):
            r_raw = solver.conclude("raw", lambda: q_raw, {}, budget_ms=20000)
            r_stripped = solver.conclude("stripped", lambda: q_stripped_b, {}, budget_ms=20000)
        self.assertTrue(r_raw.verified, r_raw.details)
        self.assertTrue(r_stripped.verified, r_stripped.details)


class PerFamilyCodeDigest(unittest.TestCase):
    def test_hints_isolated_from_vec_seq_parsers(self):
        hints_files = {p.relative_to(TOOLS).as_posix() for p in _context.family_sources("hints")}
        all_files = {p.relative_to(TOOLS).as_posix() for p in _context._planning()}
        self.assertLess(len(hints_files), 75)
        self.assertLess(len(hints_files), len(all_files) - 50)
        forbidden_prefixes = ("pare_opt_x86_ext/", "pare_opt_x86/", "pare_opt_parsers/", "pare_opt_pixel/", "pare_clang/", "pare_x86_core/", "pare_x86_audit/")
        self.assertEqual([f for f in hints_files if f.startswith(forbidden_prefixes)], [])
        self.assertNotIn("evis_opt/vec.py", hints_files)
        self.assertNotIn("evis_opt/seq.py", hints_files)
        self.assertIn("evis_opt/hints.py", hints_files)
        self.assertIn("pare_opt_hints/planner.py", hints_files)
        self.assertIn("evis_opt/_context.py", hints_files)

    def test_editing_vec_only_leaves_hints_digest_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(TOOLS, root / "tools", ignore=shutil.ignore_patterns("pare_bench", "*val3*", "*val4*", "*sealed*", "__pycache__", "target", "*.so"))

            def fam_hash(fam):
                return _context._hashed(_context.family_sources(fam, root), root)

            before = {f: fam_hash(f) for f in ("hints", "vec", "walker", "seq", "parsers", "clang_guard")}

            # Edit vec-only file -> hints, parsers, clang_guard unaffected; vec changes
            for target, expect_changed, expect_unchanged in (
                ("tools/pare_opt_x86_ext/planner.py", {"vec"}, {"hints", "parsers", "clang_guard"}),
                ("tools/pare_opt_x86_ext/walker_planner.py", {"walker"}, {"hints", "vec", "seq", "parsers", "clang_guard"}),
                ("tools/evis_opt/hints.py", {"hints"}, {"vec", "walker", "seq", "parsers", "clang_guard"}),
                ("tools/pare_opt_hints/planner.py", {"hints"}, {"vec", "walker", "seq", "parsers", "clang_guard"}),
                ("tools/evis_opt/_context.py", {"hints", "vec", "walker", "seq", "parsers", "clang_guard"}, set()),
                ("tools/pare_contract/schema.py", {"hints", "vec", "walker", "seq", "parsers", "clang_guard"}, set()),
            ):
                p = root / target
                old = p.read_bytes()
                try:
                    p.write_bytes(old + b"\n# edit\n")
                    after = {f: fam_hash(f) for f in before}
                    for f in expect_changed:
                        self.assertNotEqual(after[f], before[f], f"editing {target} must change {f}")
                    for f in expect_unchanged:
                        self.assertEqual(after[f], before[f], f"editing {target} must NOT change {f}")
                finally:
                    p.write_bytes(old)

    def test_ast_closure_covers_all_runtime_imports(self):
        """Every module under tools/ loaded at runtime by a family (outside AFTERWARDS) is in `family_sources(fam)`."""
        after = set(_context.AFTERWARDS) | {"pare_opt_x86/byte_class.py"}  # imported only by adapters.py (AFTERWARDS)
        families = {
            "hints": ["evis_opt.hints", "pare_opt_hints.planner"],
            "vec": ["evis_opt.vec", "pare_opt_x86_ext.planner", "pare_opt_x86_ext.strided_planner"],
            "reduce": ["evis_opt.vec", "pare_opt_x86_ext.reduce_planner"],
            "coldexit": ["evis_opt.vec", "pare_opt_x86_ext.coldexit_planner"],
            "dynout": ["evis_opt.vec", "pare_opt_x86_ext.dynout_planner"],
            "walker": ["evis_opt.vec", "pare_opt_x86_ext.walker_planner"],
            "clang_guard": ["evis_opt.vec", "pare_clang.apart_guard"],
            "seq": ["evis_opt.seq", "pare_opt_x86.planner", "pare_opt_x86.varint_planner"],
            "parsers": ["evis_opt.seq", "pare_opt_parsers.plan"],
            "subset_scan.jsonl": ["evis_opt.seq", "pare_opt_parsers.subset_scan"],
        }
        # `adapters.py` (in AFTERWARDS) imports `plan_schema.py` and `pare_opt_x86/__init__.py` as side-effects of importing `adapters`.
        adapter_side_effects = {"evis_opt/plan_schema.py", "pare_opt_x86/__init__.py"}
        for fam, mods in families.items():
            snippet = (
                "import importlib, json, sys; from pathlib import Path; "
                f"tools = Path({str(TOOLS)!r}).resolve(); sys.path.insert(0, str(tools)); "
                f"[importlib.import_module(m) for m in {mods!r}]; "
                "print(json.dumps(sorted(str(Path(m.__file__).resolve().relative_to(tools)) "
                "for m in list(sys.modules.values()) if getattr(m, '__file__', None) and Path(m.__file__).resolve().is_relative_to(tools))))"
            )
            r = subprocess.run([sys.executable, "-B", "-c", snippet], capture_output=True, text=True, check=True)
            loaded = set(json.loads(r.stdout)) - after - adapter_side_effects
            static = {p.relative_to(TOOLS).as_posix() for p in _context.family_sources(fam)}
            self.assertEqual(sorted(loaded - static), [], f"family {fam} missed runtime imports")


class CompiledBlockBytesCacheKey(e2.Case):
    def setUp(self):
        super().setUp()
        os.environ.pop("EVIS_NO_PROOF_CACHE", None)
        p = mock.patch.object(machine, "OUT", self.d / "blocks_out")
        p.start()
        self.addCleanup(p.stop)

    def _make_vec_build(self, tag, features, ll_body, f_extra=None, g_extra=None):
        contracts = self.d / tag / "contracts"
        survey = self.d / tag / "survey/vec"
        regions = [e2.reads("f_same", 1), e2.reads("f_other", 1)]
        for r in regions:
            r["metadata"]["target"] = {"cpu": "native", "features_attribute": features, "enabled": features.split(",")}
        e2.write_lines(contracts / "m.jsonl", [*regions, {"schema": e2.schema.SUMMARY}])
        survey.mkdir(parents=True)
        prints = {fn: hashlib.sha256(f"{tag}:{fn}:{features}".encode()).hexdigest() for fn in ("f_same", "f_other")}
        m = {
            "module": "m", "hook": EARLY, "functions": prints, "tables": {},
            "loops": [
                {"function": "f_same", "header": 1, "turn": "t_same"},
                {"function": "f_other", "header": 1, "turn": "t_other"},
            ],
            "turns": {
                "t_same": {"blocks": [{"name": "pare_ext_same_8", "lanes": 8}], "lanes": {"name": "pare_enter_same"}, **(f_extra or {})},
                "t_other": {"blocks": [{"name": "pare_ext_other_8", "lanes": 8}], "lanes": {"name": "pare_enter_other"}, **(g_extra or {})},
            },
        }
        (survey / "m.json").write_text(json.dumps(m))
        (survey / "m.ll").write_text(ll_body)
        return _context.load(contracts), survey, prints

    def _enter_ir(self, name, ret_val=8):
        return f"define i64 @{name}(ptr %0) nounwind {{\n  ret i64 {ret_val}\n}}\n"

    def test_identical_compiled_bytes_hit_cache_across_target_features_and_rodata_padding(self):
        ll_wall = (
            IR_HEAD
            + _addconst_block_ir("pare_ext_same_8", "+avx2,+gfni,+avxvnni,+vpclmulqdq")
            + _addconst_block_ir("pare_ext_other_8", "+avx2,+gfni,+avxvnni,+vpclmulqdq")
            + self._enter_ir("pare_enter_same", 8)
            + self._enter_ir("pare_enter_other", 8)
        )
        ll_count = (
            IR_HEAD
            + _extra_rodata_ir("shift")
            + _addconst_block_ir("pare_ext_same_8", "+avx2,-gfni,-avxvnni,-vpclmulqdq")
            + _addconst_block_ir("pare_ext_other_8", "+avx2,-gfni,-avxvnni,-vpclmulqdq")
            + self._enter_ir("pare_enter_same", 8)
            + self._enter_ir("pare_enter_other", 8)
        )
        self.assertNotEqual(ll_wall, ll_count)
        ctx_w, surv_w, prints_w = self._make_vec_build("wall64", "+avx2,+gfni", ll_wall)
        ctx_c, surv_c, prints_c = self._make_vec_build("count", "+avx2,-gfni", ll_count)

        names = [("f_same", EARLY, 1), ("f_other", EARLY, 1)]
        asked = []
        w_res = _context.remembered(
            "w3-vec-test", lambda: _context.depends(ctx_w, surv_w), names,
            lambda missing: asked.extend(missing) or {n: {"ir": prints_w[n[0]], "ok": True} for n in missing},
            cache_missing=True,
        )
        self.assertEqual(asked, names)
        asked.clear()
        c_res = _context.remembered(
            "w3-vec-test", lambda: _context.depends(ctx_c, surv_c), names,
            lambda missing: asked.extend(missing) or {n: {"ir": prints_c[n[0]], "ok": True} for n in missing},
            cache_missing=True,
        )
        self.assertEqual(asked, [], "100% cache hit when compiled x86-64 bytes match across target features + rodata shifts")
        self.assertEqual({k: v["ir"] for k, v in c_res.items()}, {n: prints_c[n[0]] for n in names})
        self.assertNotEqual(w_res[names[0]]["ir"], c_res[names[0]]["ir"])

    def test_different_compiled_bytes_miss_cache_for_changed_fn_only(self):
        diff_fn = (
            'define void @pare_ext_other_8(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" "target-features"="+avx2,-gfni" {\n'
            "  %v = load <8 x i32>, ptr %1, align 1\n"
            "  %s = sub <8 x i32> %v, <i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8>\n"
            "  store <8 x i32> %s, ptr %2, align 1\n"
            "  ret void\n"
            "}\n"
        )
        ll_a = IR_HEAD + _addconst_block_ir("pare_ext_same_8", "+avx2,+gfni") + _addconst_block_ir("pare_ext_other_8", "+avx2,+gfni") + self._enter_ir("pare_enter_same") + self._enter_ir("pare_enter_other")
        ll_b = IR_HEAD + _addconst_block_ir("pare_ext_same_8", "+avx2,-gfni") + diff_fn + self._enter_ir("pare_enter_same") + self._enter_ir("pare_enter_other")
        ctx_a, surv_a, prints_a = self._make_vec_build("a", "+avx2,+gfni", ll_a)
        ctx_b, surv_b, prints_b = self._make_vec_build("b", "+avx2,-gfni", ll_b)

        names = [("f_same", EARLY, 1), ("f_other", EARLY, 1)]
        _context.remembered("w3-vec-diff", lambda: _context.depends(ctx_a, surv_a), names, lambda missing: {n: {"ir": prints_a[n[0]]} for n in missing}, cache_missing=True)
        asked = []
        _context.remembered("w3-vec-diff", lambda: _context.depends(ctx_b, surv_b), names, lambda missing: asked.extend(missing) or {n: {"ir": prints_b[n[0]]} for n in missing}, cache_missing=True)
        self.assertEqual(asked, [("f_other", EARLY, 1)], "only the function whose compiled machine code changed must miss")

    def test_changed_entrance_ir_misses_cache(self):
        ll_a = IR_HEAD + _addconst_block_ir("pare_ext_same_8") + _addconst_block_ir("pare_ext_other_8") + self._enter_ir("pare_enter_same", 8) + self._enter_ir("pare_enter_other", 8)
        ll_b = IR_HEAD + _addconst_block_ir("pare_ext_same_8") + _addconst_block_ir("pare_ext_other_8") + self._enter_ir("pare_enter_same", 16) + self._enter_ir("pare_enter_other", 8)
        ctx_a, surv_a, _ = self._make_vec_build("ea", "+avx2", ll_a)
        ctx_b, surv_b, _ = self._make_vec_build("eb", "+avx2", ll_b)
        da, db = _context.depends(ctx_a, surv_a), _context.depends(ctx_b, surv_b)
        self.assertNotEqual(da.of(("f_same", EARLY, 1))[0], db.of(("f_same", EARLY, 1))[0])
        self.assertEqual(da.of(("f_other", EARLY, 1))[0], db.of(("f_other", EARLY, 1))[0])

    def test_walker_frozen_body_and_target_features(self):
        def make_walker(tag, features, frozen):
            contracts = self.d / tag / "contracts"
            survey = self.d / tag / "survey/vec/walker"
            r = e2.reads("w_fn", 1)
            r["metadata"]["target"] = {"cpu": "native", "features_attribute": features, "enabled": features.split(",")}
            e2.write_lines(contracts / "m.jsonl", [r, {"schema": e2.schema.SUMMARY}])
            survey.mkdir(parents=True)
            ir = hashlib.sha256(f"{tag}:{features}".encode()).hexdigest()
            m = {
                "module": "m", "hook": EARLY, "functions": {"w_fn": ir}, "tables": {},
                "loops": [{"function": "w_fn", "header": 1, "turn": "t0"}],
                "turns": {"t0": {"blocks": [{
                    "name": "pare_walker_abcd_8", "lanes": 8, "fold": None, "units": [],
                    "enter": {"name": "pare_walker_enter_abcd_8"}, "page": None, "done": [],
                }]}},
            }
            load_line = "  %v0 = load <8 x i32>, ptr %1, align 1\n  %v = freeze <8 x i32> %v0\n" if frozen else "  %v = load <8 x i32>, ptr %1, align 1\n"
            ll = (
                IR_HEAD
                + f'define i32 @pare_walker_abcd_8(ptr %0, ptr %1, ptr %2) nounwind "target-cpu"="x86-64-v3" "target-features"="{features}" {{\n'
                + load_line
                + "  store <8 x i32> %v, ptr %2, align 1\n  ret i32 0\n}\n"
                + "define i64 @pare_walker_enter_abcd_8(ptr %0) nounwind {\n  ret i64 8\n}\n"
            )
            (survey / "m.json").write_text(json.dumps(m))
            (survey / "m.ll").write_text(ll)
            return _context.load(contracts), survey

        ctx1, s1 = make_walker("w1", "+avx2,+gfni", True)
        ctx2, s2 = make_walker("w2", "+avx2,-gfni", True)
        ctx3, s3 = make_walker("w3", "+avx2,-gfni", False)
        d1, d2, d3 = (_context.depends(c, s) for c, s in ((ctx1, s1), (ctx2, s2), (ctx3, s3)))
        self.assertEqual(d1.of(("w_fn", EARLY, 1))[0], d2.of(("w_fn", EARLY, 1))[0], "walker target-feature diff with identical code & frozen body must hit")
        self.assertNotEqual(d2.of(("w_fn", EARLY, 1))[0], d3.of(("w_fn", EARLY, 1))[0], "removing freeze must change walker cache key even if machine code matches")

    def test_malformed_ll_falls_back_conservatively(self):
        ctx_a, surv_a, _ = self._make_vec_build("bad_a", "+avx2", "; not valid IR A")
        ctx_b, surv_b, _ = self._make_vec_build("bad_b", "+avx2", "; not valid IR B")
        da, db = _context.depends(ctx_a, surv_a), _context.depends(ctx_b, surv_b)
        self.assertNotEqual(da.of(("f_same", EARLY, 1))[0], db.of(("f_same", EARLY, 1))[0])


class Dev84WorkerRebalancing(unittest.TestCase):
    def test_planning_weights_and_order(self):
        self.assertEqual(dev84.PLANNING, {"train": 550, "val2": 400, "val": 330})
        order = sorted(dev84.PLANNING, key=dev84.PLANNING.get, reverse=True)
        self.assertEqual(order, ["train", "val2", "val"])

    def test_balanced_shares_on_three_splits(self):
        weights = sorted(dev84.PLANNING.values(), reverse=True)
        self.assertEqual(dev84.shares(3, 6, weights), [2, 2, 2])
        self.assertEqual(dev84.shares(2, 6, weights[:2]), [3, 3])
        self.assertEqual(dev84.shares(2, 6, weights[1:]), [3, 3])
        self.assertEqual(dev84.shares(3, 4, weights), [2, 2])

    def test_extreme_skew_transfers_worker(self):
        self.assertEqual(dev84.shares(3, 6, (800, 400, 400)), [3, 2, 1])
        self.assertEqual(dev84.shares(3, 6, (700, 400, 300)), [3, 2, 1])
        self.assertEqual(dev84.shares(3, 6, (659, 400, 330)), [2, 2, 2])

    def test_crew_balanced_start_and_redistribution(self):
        weights = sorted(dev84.PLANNING.values(), reverse=True)
        crew = dev84.Crew(6, weights)
        self.assertEqual([crew.take(i) for i in range(3)], [2, 2, 2])
        crew.give(2)
        crew.give(2)
        self.assertEqual(crew.take(2, 2), 6)
        crew.give(6)
        self.assertEqual(crew.free, 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
