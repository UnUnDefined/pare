"""Guard pages, linked AnTT replay, and fail-closed LLVM/solver boundaries."""
from contextlib import contextmanager
import ctypes as ct
import json
import mmap
import os
from pathlib import Path
import random
import re
import resource
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import z3 as z

from tools import pare_bce, pare_loop_tv
from tools.pare_tv import bv, llvm, prove, solver
from tools.test_pare_loop_tv import RAW

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import pare_wave10_pagesafe_rattle as wave
finally:
    sys.path.pop(0)


PAGE = 4096
READ, WRITE, EXEC = mmap.PROT_READ, mmap.PROT_WRITE, mmap.PROT_EXEC
LIBC = ct.CDLL(None, use_errno=True)
LIBC.mmap.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int, ct.c_long]
LIBC.mmap.restype = ct.c_void_p
LIBC.mprotect.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int]
LIBC.munmap.argtypes = [ct.c_void_p, ct.c_size_t]


def checked(rc):
    if rc:
        err = ct.get_errno()
        raise OSError(err, os.strerror(err))


@contextmanager
def mapping(pages, prot):
    size = PAGE * pages
    base = LIBC.mmap(None, size, prot, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
    checked(base == ct.c_void_p(-1).value)
    try:
        yield base
    finally:
        checked(LIBC.munmap(base, size))


@contextmanager
def leaf(kind):
    cert = wave.archive.checked()["bytes:" + kind]
    code = bytes.fromhex(cert["bytes_hex"])
    if len(code) > PAGE:
        raise ValueError("unexpected code size")
    types = [ct.c_void_p, ct.c_size_t]
    if kind in wave.lut.KINDS:
        types.append(ct.c_void_p)
    else:
        types.extend([ct.c_uint8] * len(wave.REGS[kind]))
    with mapping(1, READ | WRITE) as base:
        ct.memmove(base, code, len(code))
        checked(LIBC.mprotect(base, PAGE, READ | EXEC))
        yield ct.CFUNCTYPE(ct.c_size_t, *types)(base)


def inputs(kind):
    if kind in wave.lut.KINDS:
        size = wave.lut.SIZE[kind]
        table = (ct.c_uint8 * size)()
        table[7] = table[16 + 9] = 1
        table[size-32 + 13] = table[size-16 + 15] = 128
        return (table,), [253, 151]
    if kind == wave.scans.ASCII:
        return (), list(range(255, 127, -1))
    keys = list(range(253, 253-len(wave.REGS[kind]), -1))
    return tuple(keys), keys


def guard(kind):
    # Run each leaf in a child so a page fault names the offending kernel.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    args, hits = inputs(kind)
    with mapping(3, 0) as base, leaf(kind) as scan:
        data = base + PAGE
        checked(LIBC.mprotect(data, PAGE, READ | WRITE))
        for address in (None, base, data + PAGE):
            if scan(address, 0, *args) != 0:
                raise AssertionError((kind, "empty", address))
        ct.memset(data, 0, PAGE)
        ct.c_ubyte.from_address(data + PAGE - 1).value = hits[0]
        for off in range(PAGE):
            got = scan(data + off, 1_000_000, *args)
            if got != PAGE - 1 - off:
                raise AssertionError((kind, "trailing", off, got))
        for off in range(64):
            # All preceding bytes are hits. None may affect the result.
            ct.memset(data, hits[0], off)
            ct.memset(data + off, 0, 96)
            ct.c_ubyte.from_address(data + off + 63).value = hits[-1]
            got = scan(data + off, 96, *args)
            if got != 63:
                raise AssertionError((kind, "leading", off, got))
        ct.memset(data, 0, PAGE)
        for pos in range(PAGE):
            byte = ct.c_ubyte.from_address(data + pos)
            byte.value = hits[pos % len(hits)]
            if scan(data, 2**64 - 1, *args) != pos:
                raise AssertionError((kind, "max count", pos))
            byte.value = 0
        if kind in wave.lut.KINDS and scan(base, 0, base) != 0:
            raise AssertionError((kind, "protected empty table"))
        for n in range(516):
            if scan(data + PAGE - n, n, *args) != n:
                raise AssertionError((kind, "bounded miss", n))


class PageSafety(unittest.TestCase):
    def test_guard_pages(self):
        self.assertEqual(mmap.PAGESIZE, PAGE)
        for kind in wave.KINDS:
            with self.subTest(kind=kind):
                run = subprocess.run([sys.executable, "-m", "tools.test_pare_s1_soundness",
                                      "--guard", kind], cwd=wave.ROOT, capture_output=True, timeout=20)
                self.assertEqual(run.returncode, 0, run.stderr.decode())

    def test_every_length_and_alignment(self):
        rng = random.Random(10032)
        for kind in wave.KINDS:
            args, hits = inputs(kind)
            reference = bytes(int(i in hits) for i in range(256))
            with self.subTest(kind=kind), mapping(1, READ | WRITE) as page, leaf(kind) as scan:
                for align in range(64):
                    p = page + 64 + align
                    for n in range(516):
                        ct.memset(p-32, hits[0], n+64)
                        ct.memset(p, 0, n)
                        self.assertEqual(scan(p, n, *args), n, (kind, align, n, "padding"))
                        if n:
                            i = rng.randrange(n)
                            ct.c_ubyte.from_address(p+n-1).value = hits[0]
                            ct.c_ubyte.from_address(p+i).value = hits[i % len(hits)]
                            self.assertEqual(scan(p, n, *args), i, (kind, align, n, "first"))
                        data = rng.randbytes(n)
                        ct.memmove(p, data, n)
                        pos = data.translate(reference).find(b"\x01")
                        self.assertEqual(scan(p, n, *args), n if pos < 0 else pos,
                                         (kind, align, n, "random"))

    def test_dual_antt_replay_and_mutations(self):
        live = wave.archive.checked()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "verified"
            certs = wave.run(root)
            self.assertEqual(len(certs), len(wave.KINDS))
            for kind, cert in zip(wave.KINDS, certs):
                self.assertEqual(cert, live["bytes:" + kind])
                self.assertEqual(cert["axioms"], [])
                meta = json.loads((root / kind / "verification.json").read_text())
                self.assertGreaterEqual(len(meta["controls"]), 6)
                for row in meta["controls"]:
                    self.assertEqual((row["both"], row["proved"]), ("TypeMismatch", "TypeMismatch"))


HINT = dict(symbol="probe", block="loop", recommended_cert=prove.DELIM + "1")
ASSUME = b'call void @llvm.assume(i1 true) [ "dereferenceable"(ptr %p, i64 %n) ]'


def bundle(call=ASSUME):
    return b"declare void @llvm.assume(i1)\n" + RAW.replace(b"entry:", b"entry:\n  " + call)


def bounded(limit):
    return RAW.replace(b"ptr %p, i64 %n", b"ptr dereferenceable(96) %p, i64 %n").replace(
        b"entry:", b"""origin:
  %ok = icmp ule i64 %n, """ + str(limit).encode() + b"""
  br i1 %ok, label %entry, label %stop
stop:
  ret i64 0
entry:""")


class ExtentTests(unittest.TestCase):
    def test_inspection(self):
        with llvm.module(bounded(96)) as mod:
            fn = llvm.Function(mod, "probe")
            self.assertEqual([p.dereferenceable for p in fn.params], [96, 0, 0])
        with llvm.module(bundle()) as mod:
            fn = llvm.Function(mod, "probe")
            call = fn.blocks[fn.entry][0]
            self.assertEqual(call.dereferenceable_bundles, (tuple(fn.params[:2]),))
            with self.assertRaisesRegex(llvm.Reject, "untrusted_call"):
                _ = call.intrinsic

    def test_page_safe_is_byte_bound(self):
        self.assertEqual(set(prove.PAGE_SAFE), {"bytes:" + k for k in wave.KINDS})
        for key in prove.PAGE_SAFE:
            self.assertTrue(prove.page_safe(key))
        self.assertFalse(prove.page_safe("bytes:find_first_delim9"))
        self.assertTrue(pare_loop_tv.validate_candidates(RAW, [HINT])[0])
        with patch.object(prove, "CERT_TABLE") as table:
            table.read_bytes.return_value = b"bytes:find_first_delim1\tchanged\n"
            self.assertFalse(prove.page_safe(HINT["recommended_cert"]))

    def test_full_extent_required(self):
        with patch.dict(prove.PAGE_SAFE, clear=True):
            fixed = bundle(ASSUME.replace(b"%n", b"128")).replace(b"i64 %n, i8 %d", b"i8 %d")
            for ir in (bounded(96), bundle(), re.sub(rb"%n\b", b"128", fixed)):
                sites, info = pare_loop_tv.validate_candidates(ir, [HINT])
                self.assertTrue(sites, info)
            for ir in (RAW, bounded(97), bundle(ASSUME.replace(b"%n", b"64")),
                       bounded(96).replace(b"dereferenceable", b"dereferenceable_or_null"),
                       bundle(ASSUME + b"\n  call void @observe(i8 0)"),
                       bundle(ASSUME.replace(b"%p", b"%q")).replace(
                           b"ptr %p, i64 %n", b"ptr %q, ptr %p, i64 %n")):
                sites, info = pare_loop_tv.validate_candidates(ir, [HINT])
                self.assertFalse(sites)
                self.assertEqual(info["reasons"], {"unproved_dereferenceable": 1})

    def test_extent_tracks_final_subpointer(self):
        for offset in (16, 17, -1):
            gep = b"%start = getelementptr i8, ptr %p, i64 " + str(offset).encode()
            ir = bounded(80).replace(b"entry:", b"entry:\n  " + gep).replace(
                b"i8, ptr %p, i64 %i", b"i8, ptr %start, i64 %i")
            with patch.dict(prove.PAGE_SAFE, clear=True):
                sites, info = pare_loop_tv.validate_candidates(ir, [HINT])
                self.assertEqual(bool(sites), offset == 16, info)
                if not sites:
                    self.assertEqual(info["reasons"], {"unproved_dereferenceable": 1})

    def test_non_dominating_assume(self):
        ir = bundle(b"").replace(b"entry:", b"""origin:
  %odd = icmp eq i8 %d, 1
  br i1 %odd, label %partial, label %entry
partial:
  """ + ASSUME + b"""
  br label %entry
entry:""")
        with patch.dict(prove.PAGE_SAFE, clear=True):
            sites, info = pare_loop_tv.validate_candidates(ir, [HINT])
            self.assertFalse(sites)
            self.assertEqual(info["reasons"], {"unproved_dereferenceable": 1})



class SolverTests(unittest.TestCase):
    def setUp(self):
        bv._PROOFS.clear()
        self.addCleanup(bv._PROOFS.clear)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("PARE_TV_SOLVER", None)

    def test_default_cross_checks_simd_and_bce(self):
        ir = b"""
declare void @panic_bounds_check()
define void @probe(i64 %i) {
entry:
  %idx = and i64 %i, 15
  %safe = icmp ult i64 %idx, 16
  br i1 %safe, label %ok, label %bad
ok:
  ret void
bad:
  call void @panic_bounds_check()
  unreachable
}
"""
        with patch.object(solver, "_bitwuzla", wraps=solver._bitwuzla) as bw, \
                patch.object(solver, "_z3", wraps=solver._z3) as ref:
            sites, info = pare_loop_tv.validate_candidates(RAW, [HINT])
            self.assertTrue(sites, info)
            self.assertEqual(sites[0]["tv_proof"]["solver"], "bitwuzla+z3")
            plan = pare_bce.discover_bce_bytes(ir, allow_version_loop=False)
            self.assertEqual(plan["sites"][0]["proof"]["solver"], "bitwuzla+z3")
            self.assertEqual((bw.call_count, ref.call_count), (2, 2))
            for first, second in zip(bw.call_args_list, ref.call_args_list):
                self.assertIs(first.args[0], second.args[0])

    def test_sat_skips_reference(self):
        x = z.FreshBool()
        with patch.object(solver, "_z3", side_effect=AssertionError), \
                patch("z3.Solver.check", side_effect=AssertionError):
            with self.assertRaisesRegex(llvm.Reject, "bad"):
                solver.solve("auto", z.Or(z.Not(x == x), z.Not(x)), [(x, "bad")], 500)

    def test_disagreement_unknown_and_timeout(self):
        for name in solver.VERIFY:
            for verdict, ms, reason in ((z.sat, 1, "solver_disagreement"),
                                        (z.unknown, 1, "solver_unknown_or_timeout"),
                                        (z.unsat, 501, "solver_unknown_or_timeout")):
                with patch.object(solver, "_z3", return_value=solver.Result(verdict, ms)):
                    with self.assertRaisesRegex(llvm.Reject, reason):
                        solver.solve(name, z.BoolVal(False), [], 500)
        with patch.object(solver, "_bitwuzla", return_value=solver.Result(z.unknown, 1)):
            with self.assertRaisesRegex(llvm.Reject, "solver_unknown_or_timeout"):
                solver.solve("auto", z.BoolVal(False), [], 500)
        with patch.object(solver, "bw", None):
            with self.assertRaisesRegex(llvm.Reject, "unsupported_solver_op"):
                solver.solve("auto", z.BoolVal(False), [], 500)

    def test_real_z3_sat_in_later_disjunct(self):
        x, y = z.BitVecs("x y", 64)
        query = z.Or(z.And(x == 0, x == 1), z.And(x == 3, y == 5))
        with patch.object(solver, "_bitwuzla", return_value=solver.Result(z.unsat, 1)):
            with self.assertRaisesRegex(llvm.Reject, "solver_disagreement"):
                solver.solve("auto", query, [], 500)

    def test_disagreement_never_cached(self):
        proof = bv.Proof(500)
        proof.check(True, "ok")
        with patch.object(solver, "_z3", return_value=solver.Result(z.sat, 1)):
            with self.assertRaisesRegex(llvm.Reject, "solver_disagreement"):
                proof.prove("disagreement", 1)
        self.assertFalse(bv._PROOFS)

    def test_override_and_cache_isolation(self):
        for name in ("z3", "bitwuzla", "both", *solver.VERIFY):
            with patch.dict(os.environ, PARE_TV_SOLVER=name):
                proof = bv.Proof(500)
                proof.check(True, "ok")
                expected = "bitwuzla+z3" if name in solver.VERIFY else name
                self.assertEqual(proof.prove("same", 1)["solver"], expected)


class OpcodeTests(unittest.TestCase):
    def test_canonical(self):
        llvm._verify_opcodes()

    def test_tampering(self):
        for code in llvm.OPS.copy():
            with patch.dict(llvm.OPS, {code: "tampered"}):
                with self.assertRaisesRegex(RuntimeError, "opcode self-test"):
                    llvm._verify_opcodes()
        with patch.object(llvm, "PRED", llvm.PRED[::-1]):
            with self.assertRaisesRegex(RuntimeError, "predicate self-test"):
                llvm._verify_opcodes()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--guard"]:
        guard(sys.argv[2])
    else:
        unittest.main()
