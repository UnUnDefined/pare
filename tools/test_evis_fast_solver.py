#!/usr/bin/env python3
"""Tests of what made the proofs faster: they must still refuse everything that is wrong.

    python3 -B tools/test_evis_fast_solver.py [Class ...]

    Pruning    hypotheses that `pare_x86_codec_opt/smt_verify.py` leaves out: copy kernels still proved, and broken ones still refused
    Printing   the text that `solver.Printer` writes for terms over arrays, against what Z3 itself writes
    Worker     the child that answers one query after the other: mixed logics, crashes, no memory, forks, solvers that disagree
    Shared     `evis_cache`, if there is one: what is asked, kept and believed. A made up one here, and the real one if it is in the tree
    Keys       under what the proofs of `pare_opt_x86` are remembered: machine code, not the source of the plugin
    Tiers      EVIS_TEST_TIER, EVIS_WORKERS and PARE_WORKERS, and `test_pare_opt_x86.py` with the fast tier from start to end

Classes may run side by side. Nothing here reads or writes the shared cache of this user.
"""
import concurrent.futures
import contextlib
import ctypes
import functools
import io
import json
import multiprocessing
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import z3 as z  # noqa: E402
from pare_x86_codec_opt import lz77_synth, smt_verify  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv  # noqa: E402

WORK = ROOT / "target/evis-fast-solver-test"
YES, NO = ("unsat", "unsat"), ("sat", "sat")


def setUpModule():
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    os.environ["EVIS_NO_PROOF_CACHE"] = "1"  # the solvers have to be asked. `Shared` and `Keys` switch it off for themselves


CACHE = ("evis_cache", "evis_cache.config", "evis_cache.smt_cache", "evis_cache.artifact_cache")


def allowed():
    """The environment with caches on."""
    return mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if k not in ("EVIS_NO_PROOF_CACHE", "EVIS_FRESH_PROOFS")}, clear=True)


def unmerged():
    """As if there were no `evis_cache` in the tree."""
    return mock.patch.dict(sys.modules, dict.fromkeys(CACHE))


# -- hypotheses that are left out ------------------------------------------------------------------------------------------

BEFORE = {16: 43.8, 3: 115.9, 1: 112.1}  # seconds for these proofs with the code of d923131, one process, on this workstation
AVX2 = "lz77_copy_avx2"
MUTANTS = {  # what is wrong: (edits of the assembly, edit of the tables, distance or None for all that are far)
    "a store one byte behind the end, with a pattern": ([("    lea     r10, [rdx - 32]\n    xor     r11d, r11d", "    lea     r10, [rdx - 31]\n    xor     r11d, r11d")], None, 3),
    "a store one byte behind the end, far": ([("    lea     r10, [rdx - 32]\n    xor     ecx, ecx", "    lea     r10, [rdx - 31]\n    xor     ecx, ecx")], None, None),
    "a store that leaves out a byte": ([("    mov     byte ptr [rdi], cl\n    inc     rax\n", "    mov     byte ptr [rdi], cl\n")], None, 3),
    "a mask that takes the wrong byte": ([], lambda code, t: code.__setitem__(t + 5 * 32 + 7, 1), 5),
    "a mask for the next round that is off by one": ([], lambda code, t: code.__setitem__(t + lz77_synth.STEP32_OFF + 3, 31), 3),
    "a pattern made from the wrong byte": ([("vpbroadcastb ymm0, byte ptr [rax]", "vpbroadcastb ymm0, byte ptr [rax + 1]")], None, 1),
    "a load that starts one byte early": ([("vmovdqu xmm1, xmmword ptr [rdi - 16]", "vmovdqu xmm1, xmmword ptr [rdi - 17]")], None, 16),
    "a bound that is too low": ([("    cmp     rdx, 64\n    jb      .Lnear16", "    cmp     rdx, 32\n    jb      .Lnear16")], None, 3),
    "a counter of 32 bits": ([("    add     rcx, 32\n    cmp     rcx, r10\n    jb      .Lfloop", "    add     ecx, 32\n    nop\n    cmp     rcx, r10\n    jb      .Lfloop")], None, None),
}


def copy_queries(kernel, dist):
    return smt_verify.build_queries([("inductive", kernel, dist, ())], 1)


def refused(name):
    """(what is wrong, why it is not proved or None if it is, seconds). As few queries as it takes."""
    edits, patch, dist = MUTANTS[name]
    began = time.monotonic()
    kernel = lz77_synth.variant(AVX2, edits, patch)
    assert kernel.code_bytes != lz77_synth.synth_lz77_copy_avx2().code_bytes
    try:
        out = solver.decide(copy_queries(kernel, dist), jobs=1, budget_ms=20000)
        why = None if out["proved"] else out["failed"] or out["missing"]
    except solver.Reject as e:
        why = f"no such proof: {e}"
    return name, why, round(time.monotonic() - began, 1)


class Pruning(unittest.TestCase):
    def proved(self, dist):
        """copy_part(dist) of `pare_opt_x86_ext/proofs.py`, without what it remembers."""
        began = time.monotonic()
        queries = copy_queries(lz77_synth.synth_lz77_copy_avx2(), dist)
        out = solver.decide(queries, jobs=solver.workers(1), stop_early=False)
        seconds = time.monotonic() - began
        bad = len(out["failed"]) + len(out["missing"])
        print(f"copy_part({dist}): {out['queries']} queries, bad == {bad}, {seconds:.1f} s, {BEFORE[dist]} s before", flush=True)
        self.assertEqual((bad, out["proved"]), (0, True), out["failed"])
        self.assertGreater(out["queries"], 200)
        self.assertLess(seconds, 0.8 * BEFORE[dist])  # it is far less. This much is true on a busy machine as well
        return queries

    def test_copy_16(self):
        for name, text in self.proved(16):
            if "ymm0" not in text.rsplit("(assert", 1)[0] and "(Array " not in text:
                self.assertIn("(set-logic QF_BV)", text, name)

    def test_copy_3(self):
        self.proved(3)

    def test_copy_1(self):
        self.proved(1)

    def test_the_kernel_is_the_one_in_the_plugin(self):
        from pare_opt_x86_ext import kernels
        from pare_x86_core import elf
        self.assertEqual(elf.assemble("copy", kernels.copy_text())[0], lz77_synth.synth_lz77_copy_avx2().code_bytes)

    def test_broken_kernels_are_not_proved(self):
        with concurrent.futures.ProcessPoolExecutor(min(solver.workers(1), len(MUTANTS))) as pool:
            for name, why, seconds in pool.map(refused, MUTANTS):
                with self.subTest(name):
                    print(f"{name}: {seconds} s, {str(why)[:150]}", flush=True)
                    self.assertTrue(why, "a broken kernel was proved")
                    if isinstance(why, dict):  # and not only for lack of time
                        self.assertTrue(any("sat" in said for said in why.values()), why)

    def test_only_hypotheses_are_left_out(self):
        """Every obligation of a proof: the goal is the same as without pruning, nothing is added to the hypotheses, and none that is left out
        shares a kind of symbol with the goal."""
        seen, emit, left = [], smt_verify.Context.emit, 0
        with mock.patch.object(smt_verify.Context, "emit", lambda c, what, hyps, goal: (seen.append((c, what, list(hyps), goal)), emit(c, what, hyps, goal))[1]):
            count = len(smt_verify._task(("inductive", lz77_synth.synth_lz77_copy_avx2(), 16, ())))  # in this process
        self.assertGreaterEqual(len(seen), count - 1)  # that there is a path at all is asked elsewhere
        for c, what, hyps, goal in seen:
            kept = c.relevant(hyps, goal)
            ids = [h.get_id() for h in kept]
            self.assertEqual(ids, [h.get_id() for h in hyps if h.get_id() in set(ids)], what)
            mine = c.symbols(goal)
            for h in hyps:
                if h.get_id() not in ids:
                    left += 1
                    self.assertTrue(any(any(map(k, c.symbols(h))) and not any(map(k, mine)) for k in c.KINDS), (what, h))
        self.assertGreater(left, 100)

    def test_a_claim_that_needs_what_is_left_out_is_not_proved(self):
        """Leaving something out can lose a proof. It never makes one."""
        c = smt_verify.Context.__new__(smt_verify.Context)
        c.symbols = solver.Symbols()
        x, v, m = z.BitVec("x", 64), z.BitVec("p_ymm0", 256), z.Array("p_M", z.BitVecSort(64), z.BitVecSort(8))
        through_vector = [z.Extract(63, 0, v) == bv(3), x == z.Extract(63, 0, v)]
        through_memory = [m[bv(0)] == bv(3, 8), z.Extract(7, 0, x) == m[bv(0)]]
        for hyps, goal in ((through_vector, x == bv(3)), (through_memory, z.Extract(7, 0, x) == bv(3, 8))):
            self.assertEqual(solver.decide([("all", z.And(*hyps, z.Not(goal)))])["failed"], {})
            self.assertEqual(c.relevant(hyps, goal), [])
            self.assertEqual(solver.decide([("some", solver.conj(*c.relevant(hyps, goal), z.Not(goal)))])["failed"], {"some": NO})
        self.assertEqual(len(c.relevant([*through_vector, *through_memory, x == bv(1)], z.And(m[x] == bv(0, 8), v == bv(0, 256)))), 5)


# -- the text of a query ---------------------------------------------------------------------------------------------------

def random_terms(seed, arrays=True):
    """A claim over bit-vectors, and with `arrays` over memory too: stores, choices between two memories, memories that are equal."""
    rng = random.Random(seed)
    words = [z.BitVec(f"w{i}", 16) for i in range(3)]
    octets = [z.BitVec(f"b.{i}", 8) for i in range(2)]  # a name that needs bars
    memories = [z.Array(f"M{i}", z.BitVecSort(16), z.BitVecSort(8)) for i in range(2)] if arrays else []
    truths = [z.Bool("p")]
    for _ in range(9):
        w, u, b, d, p = rng.choice(words), rng.choice(words), rng.choice(octets), rng.choice(octets), rng.choice(truths)
        words.append(rng.choice([lambda: w + u, lambda: w - bv(rng.randrange(1 << 16), 16), lambda: z.Concat(b, d), lambda: z.LShR(w, u & bv(15, 16)), lambda: z.If(p, w, u), lambda: z.SignExt(8, b)])())
        octets.append(rng.choice([lambda: b ^ d, lambda: b + d, lambda: z.Extract(11, 4, w), lambda: b | d, lambda: ~b])())
        truths.append(rng.choice([lambda: z.ULT(w, u), lambda: b == d, lambda: z.And(p, w != u), lambda: z.Or(p, b < d), lambda: z.Not(p), lambda: z.Xor(p, w == u), lambda: z.Implies(p, b <= d)])())
        if arrays:
            m, n = rng.choice(memories), rng.choice(memories)
            memories.append(rng.choice([lambda: z.Store(m, w, b), lambda: z.If(p, m, n)])())
            octets.append(z.Select(rng.choice(memories), rng.choice(words)))
            truths.append(m == n)
    w, u, b, more = rng.choice(words), rng.choice(words), rng.choice(octets), []
    if arrays:
        more = [z.Select(memories[-1], w) != octets[0]]
    if seed % 3 == 1:  # something that nothing fulfils
        more.append(z.Select(z.Store(memories[-1], w, b), u - (u - w)) != b if arrays else (w ^ u) + ((w & u) << 1) != w + u)
    return z.And(rng.choice(truths), rng.choice(octets) != rng.choice(octets), *more)


def read_back(text, ctx=None):
    return z.And(*z.parse_smt2_string(text, ctx=ctx))


class Printing(unittest.TestCase):
    def test_arrays_are_written_as_z3_writes_them(self):
        """The same claim from both texts, for random claims: the same answers from both solvers, and no input tells them apart."""
        kinds, answers = set(), {YES: 0, NO: 0}
        for seed in range(60):
            term = random_terms(seed)
            ours, theirs = solver.Printer().query(term), solver._z3_text(term)
            self.assertTrue(ours.startswith("(set-logic QF_ABV)"), seed)
            kinds |= {k for k in ("select", "store", "(ite", "|b.0|", "(Array ") if k in ours}
            check = z.Solver()
            check.set(timeout=20000)
            check.add(read_back(ours) != read_back(theirs))
            self.assertEqual(check.check(), z.unsat, seed)
            rows = [tuple(solver.dual(text)[who] for who in ("bitwuzla", "z3")) for text in (ours, theirs)]
            self.assertEqual(rows[0], rows[1], seed)
            answers[rows[0]] += 1
        self.assertEqual(len(kinds), 5, kinds)
        self.assertGreater(min(answers.values()), 0, answers)

    def test_every_symbol_is_declared_once_with_its_sort(self):
        printer = solver.Printer()
        for seed in range(20):
            text = printer.query(random_terms(seed, arrays=seed % 2 == 0))  # one printer for all: it must not leave out what it said before
            names = re.findall(r"^\((?:declare|define)-fun (\S+) ", text, re.M)
            self.assertEqual(len(names), len(set(names)))
            read_back(text)
            self.assertEqual("(Array " in text, text.startswith("(set-logic QF_ABV)"))

    def test_what_it_cannot_write_is_left_to_z3(self):
        x, f = z.BitVec("x", 64), z.Function("f", z.BitVecSort(64), z.BitVecSort(8))
        deep = z.Array("deep", z.BitVecSort(8), z.ArraySort(z.BitVecSort(8), z.BitVecSort(8)))
        pair = z.Array("pair", z.BitVecSort(8), z.BitVecSort(8), z.BitVecSort(8))
        k = z.K(z.BitVecSort(64), bv(0, 8))
        for term in (z.And(f(x) != f(x + 1), x == x + 1), deep[bv(1, 8)][bv(2, 8)] == 3, pair[bv(1, 8), bv(2, 8)] == 3, z.And(k[x] != 0)):
            text = solver.Printer().query(term)
            self.assertEqual(text, solver._z3_text(term))


# -- the worker ------------------------------------------------------------------------------------------------------------

def one_by_one(text):
    """What both solvers say in this process: no worker, no logic chosen by us."""
    import bitwuzla
    general = z.Solver(ctx=z.Context())
    general.from_string(text)
    parser = bitwuzla.Parser(bitwuzla.TermManager(), bitwuzla.Options(), "smt2")
    parser.parse(text, True, False)
    return str(parser.bitwuzla().check_sat()), str(general.check())


def simple(k, holds=False):
    x = z.BitVec("x", 64)
    return solver.Printer().query(x == k if holds else z.And(x == k, x == k + 1))


def in_a_fork(k):
    """In a process that was forked from one with a worker: (answers, was it a new worker?)"""
    before = len(solver._WORKERS)
    rows = [tuple(solver._judge(simple(100 * k + i, i % 2), 10000)["answers"]) for i in range(6)]
    return rows == [NO if i % 2 else YES for i in range(6)], before, len(solver._WORKERS)


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@contextlib.contextmanager
def worker_with(*changes):
    """New workers run a program with these changes."""
    text = solver._WORKER
    for old, new in changes:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    solver.close_workers()
    said = io.StringIO()
    try:
        with mock.patch.object(solver, "_WORKER", text), contextlib.redirect_stderr(said):
            yield said
    finally:
        solver.close_workers()


class Worker(unittest.TestCase):
    def setUp(self):
        solver.close_workers()
        self.assertEqual(solver._WORKERS, [])

    tearDownClass = classmethod(lambda cls: solver.close_workers())

    def ask(self, text, budget_ms=20000):
        return tuple(solver._judge(text, budget_ms)["answers"])

    def test_many_mixed_queries_in_one_child(self):
        """120 queries of both logics in one child: the same answers as from solvers in this process that know nothing of the queries before."""
        texts = [solver.Printer().query(random_terms(seed, arrays=seed % 5 > 1)) for seed in range(120)]
        logics = [re.match(r"\(set-logic (\w+)\)", t)[1] for t in texts]
        self.assertGreaterEqual(min(logics.count(x) for x in ("QF_BV", "QF_ABV")), 40)
        got = [self.ask(t) for t in texts]
        (worker,) = solver._WORKERS
        self.assertEqual(worker.asked, len(texts))
        self.assertEqual(got, [one_by_one(t) for t in texts])
        self.assertGreaterEqual(min(got.count(YES), got.count(NO)), 5)
        self.assertEqual(set(got), {YES, NO})
        with mock.patch.dict(os.environ, {"EVIS_SOLVER_SERIAL": "1"}):  # and one solver after the other
            solver.close_workers()
            self.assertEqual([self.ask(t) for t in texts[:40]], got[:40])

    def test_the_solver_for_bits_agrees_with_the_general_one(self):
        """Hard enough to be no accident of preprocessing: sums, products and shifts of 6 bits, right and nearly right."""
        x, y, w = z.BitVecs("x y w", 6)
        same = {"distributes": x * (y + w) == x * y + x * w, "xor and and": x + y == (x ^ y) + ((x & y) << 1), "shift": z.LShR(x, 3) * 8 == x & 0x38, "square": (x + y) * (x - y) == x * x - y * y}
        wrong = {"no carry": x + y == (x ^ y) + (x & y), "one less": z.LShR(x, 3) * 8 == x & 0x30, "cube": x * x * x == x, "order": z.ULE(x, x + y)}
        for expect, claims in ((YES, same), (NO, wrong)):
            for name, claim in claims.items():
                text = solver.Printer().query(z.Not(claim))
                self.assertTrue(text.startswith("(set-logic QF_BV)"))
                self.assertEqual((self.ask(text), one_by_one(text)), (expect, expect), name)

    def test_a_text_that_is_not_of_its_logic(self):
        """Z3's solver for bit-vectors knows no functions and no arrays. A text that has them goes to the general one. If the text also names the
        wrong logic, there may be no answer, but never another one."""
        f = "(set-logic %s)\n(declare-fun x () (_ BitVec 8))\n(declare-fun f ((_ BitVec 8)) (_ BitVec 8))\n(assert (distinct (f x) (f (bvadd x #x01))))\n(assert (= x (bvadd x #x0%d)))\n(check-sat)\n"
        a = "(set-logic %s)\n(declare-fun M () (Array (_ BitVec 8) (_ BitVec 8)))\n(assert (distinct (select (store M #x01 #x02) #x0%d) (select M #x01) #x02))\n(check-sat)\n"
        for text, logic, k, expect in ((f, "QF_UFBV", 1, YES), (f, "QF_UFBV", 0, NO), (a, "QF_ABV", 1, YES), (a, "QF_ABV", 2, NO)):
            self.assertEqual(self.ask(text % (logic, k)), expect, text % (logic, k))
            try:
                self.assertEqual(self.ask(text % ("QF_BV", k)), expect)
            except solver.Reject:
                pass
        with worker_with(("z.SolverFor(logic[1], ctx=ctx) if logic and not beyond", "z.SolverFor(logic[1], ctx=ctx) if logic and (not beyond or 1 // 0)"),
                         ("parser.parse(query, True, False)", "parser.parse(query.replace('QF_BV', 'QF_ABV'), True, False)")):
            self.assertEqual(self.ask(simple(1)), YES)
            with self.assertRaisesRegex(solver.Reject, "ZeroDivisionError"):  # so this is where such a text is noticed
                self.ask(a % ("QF_BV", 1))

    def test_both_solvers_have_to_say_it(self):
        """One solver that calls everything proved, or finds nothing out, does not prove anything."""
        z3_says, bitwuzla_says = "answer = str(solver.check())", "return str(parser.bitwuzla().check_sat())"
        for old, new, wrong, right in ((z3_says, 'answer = "unsat"', ("sat", "unsat"), YES), (bitwuzla_says, 'return "unsat"', ("unsat", "sat"), YES),
                                       (z3_says, 'answer = "unknown"', ("sat", "unknown"), ("unsat", "unknown")), (bitwuzla_says, 'return "unknown"', ("unknown", "sat"), ("unknown", "unsat"))):
            with self.subTest(new), worker_with((old, new)):
                out = solver.decide([("wrong", simple(1, True)), ("right", simple(1))], stop_early=False)
                self.assertFalse(out["proved"])
                self.assertEqual(out["failed"], {"wrong": wrong} if right == YES else {"wrong": wrong, "right": right})
        self.assertTrue(solver.decide([("right", simple(1))])["proved"])

    def test_a_budget_ends_a_query(self):
        a, b, c = z.BitVecs("a b c", 64)
        text = solver.Printer().query(z.And(a * b * c == bv(0xFFFFFFFFFFFFFFC5), z.UGT(a, 1), z.UGT(b, 1), z.UGT(c, 1), z.ULT(a, bv(1 << 21)), z.ULT(b, bv(1 << 21)), z.ULT(c, bv(1 << 21))))
        began = time.monotonic()
        got = self.ask(text, 300)
        self.assertLess(time.monotonic() - began, 30)
        self.assertNotEqual(got, YES)
        self.assertEqual(self.ask(simple(5)), YES)

    def test_a_worker_that_is_killed_between_two_queries(self):
        self.assertEqual(self.ask(simple(1)), YES)
        (worker,) = solver._WORKERS
        os.kill(worker.process.pid, signal.SIGKILL)
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            self.assertEqual([self.ask(simple(2, True)), self.ask(simple(3))], [NO, YES])
        self.assertRegex(said.getvalue(), "died from signal 9, asking a new one once more")
        (other,) = solver._WORKERS
        self.assertNotEqual(other.process.pid, worker.process.pid)
        self.assertEqual(other.asked, 2)

    def test_a_crash_at_a_query(self):
        """Once: a new child is asked. Twice: there is no answer, and that is no proof. Afterwards it goes on."""
        flag = WORK / "crashed"
        WORK.mkdir(parents=True, exist_ok=True)
        flag.unlink(missing_ok=True)
        crash = "import signal; os.kill(os.getpid(), signal.SIGSEGV)"
        at = "    options = bz.Options()\n"
        with worker_with((at, f"    if '|boom|' in query and not os.path.exists({str(flag)!r}):\n        open({str(flag)!r}, 'w').close(); {crash}\n{at}")) as said:
            boom = z.BitVec("boom", 64)
            text = solver.Printer().query(z.And(boom == 1, boom == 2))
            self.assertEqual([self.ask(simple(1)), self.ask(text), self.ask(simple(2, True))], [YES, YES, NO])
            self.assertEqual(said.getvalue().count("died from signal 11"), 1)
        with worker_with((at, f"    if '|boom|' in query:\n        {crash}\n{at}")) as said:
            with self.assertRaisesRegex(solver.Reject, "died from signal 11"):
                self.ask(text)
            result = solver.conclude("boom", lambda: [("fine", simple(1)), ("boom", text)])
            self.assertEqual((result.verified, result.bitwuzla_status), (False, "error"))
            self.assertEqual(self.ask(simple(4)), YES)

    def test_a_query_that_needs_too_much_memory(self):
        """The address space is bounded, so the child gets an error and not the machine. It counts as no answer."""
        with worker_with(("    options = bz.Options()\n", "    if '|boom|' in query:\n        bytearray(1 << 40)\n    options = bz.Options()\n")) as said:
            boom = z.BitVec("boom", 64)
            self.assertEqual(self.ask(simple(1)), YES)
            with self.assertRaisesRegex(solver.Reject, "MemoryError"):
                self.ask(solver.Printer().query(z.And(boom == 1, boom == 2)))
            self.assertIn("asking a new one once more", said.getvalue())  # the first one was not new
            self.assertEqual(self.ask(simple(1)), YES)
        solver._judge(simple(1), 1000)
        (worker,) = solver._WORKERS
        limits = Path(f"/proc/{worker.process.pid}/limits").read_text()
        self.assertRegex(limits, rf"Max address space\s+{solver.MEMORY_LIMIT}\s")
        self.assertRegex(limits, r"Max core file size\s+0\s+0\s")
        self.assertEqual(os.stat(f"/proc/{worker.process.pid}/mem").st_uid, 0)  # not dumpable: then it belongs to root

    def test_a_text_that_is_no_smtlib(self):
        with self.assertRaises(solver.Reject):
            self.ask("(set-logic QF_BV)\n(assert (= x #x00))\n(check-sat)\n")
        self.assertEqual(self.ask(simple(1)), YES)

    def test_a_worker_retires(self):
        with mock.patch.object(solver._Worker, "MOST", 3):
            pids = []
            for i in range(7):
                self.assertEqual(self.ask(simple(i)), YES)
                pids += [w.process.pid for w in solver._WORKERS]
        self.assertEqual(len(set(pids)), 3)

    def test_a_forked_process_has_its_own(self):
        self.assertEqual(self.ask(simple(1)), YES)
        (worker,) = solver._WORKERS
        with concurrent.futures.ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("fork")) as pool:
            jobs = [pool.submit(in_a_fork, k) for k in range(4)]
            mine = [self.ask(simple(k, k % 2)) for k in range(30)]
            for good, before, after in (j.result() for j in jobs):
                self.assertTrue(good)
                self.assertEqual(after, 1)
        self.assertEqual(mine, [NO if k % 2 else YES for k in range(30)])
        self.assertEqual((solver._WORKERS, worker.asked), ([worker], 31))

    def test_nobody_is_left_behind(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1])\nfrom pare_x86_core import solver\n"
                "print(solver._judge('(set-logic QF_BV)(assert false)(check-sat)', 1000)['answers'], solver._WORKERS[0].process.pid)")
        said = subprocess.run([sys.executable, "-B", "-c", code, str(TOOLS)], capture_output=True, text=True, timeout=120, check=True).stdout
        self.assertIn("['unsat', 'unsat']", said)
        until = time.monotonic() + 10
        while alive(int(said.split()[-1])) and time.monotonic() < until:
            time.sleep(0.05)
        self.assertFalse(alive(int(said.split()[-1])))

    def test_several_at_a_time(self):
        queries = [(f"q{i}", simple(i)) for i in range(200)]
        out = solver.decide(queries, jobs=2)
        self.assertEqual((out["proved"], out["queries"]), (True, 200))
        self.assertLessEqual(len(solver._WORKERS), 2)
        out = solver.decide([*queries, ("no", simple(7, True))], jobs=2, stop_early=False)
        self.assertEqual((out["proved"], out["failed"], out["missing"]), (False, {"no": NO}, []))


# -- answers that all worktrees share ----------------------------------------------------------------------------------------

class Pretended:
    """`evis_cache` as far as the solver uses it, in memory."""

    def __init__(self):
        self.on, self.answers, self.values, self.asked, self.put, self.about = True, {}, {}, 0, 0, set()
        config = types.ModuleType("evis_cache.config")
        config.enabled = lambda: self.on
        config.solver_fingerprint = lambda extra=None: json.dumps(["these solvers", extra], sort_keys=True)
        smt, artifacts, package = (types.ModuleType(f"evis_cache{x}") for x in (".smt_cache", ".artifact_cache", ""))
        smt.config, package.__path__ = config, []
        smt.get_many, smt.put_many = self.get_many, self.put_many
        artifacts.get = lambda kind, key: self.values.get((kind, key))
        artifacts.put = lambda kind, key, value: self.values.__setitem__((kind, key), json.loads(json.dumps(value)))
        self.modules = {"evis_cache": package, "evis_cache.config": config, "evis_cache.smt_cache": smt, "evis_cache.artifact_cache": artifacts}

    def get_many(self, queries, mode, solver_fp):
        self.asked += len(queries)
        self.about.add((mode, solver_fp))
        return {i: self.answers[q, mode, solver_fp] for i, q in enumerate(queries) if (q, mode, solver_fp) in self.answers}

    def put_many(self, entries, mode, solver_fp):
        self.put += len(entries)
        for text, first, third, first_ms, third_ms in entries:
            assert (first, third) in (YES, NO) and first_ms >= 0 and third_ms >= 0, (first, third, first_ms, third_ms)
            self.answers[text, mode, solver_fp] = first, third


class Shared(unittest.TestCase):
    QUERIES = [*((f"yes{i}", simple(i)) for i in range(5)), ("no", simple(9, True))]

    def setUp(self):
        self.cache = Pretended()
        for x in (allowed(), mock.patch.dict(sys.modules, self.cache.modules)):
            x.start()
            self.addCleanup(x.stop)
        self.addCleanup(solver.close_workers)

    def decide(self, queries=QUERIES):
        """The outcome, and how many queries went to the solvers."""
        with mock.patch.object(solver, "_judge", side_effect=solver._judge) as judge:
            return solver.decide(queries, jobs=1, stop_early=False), judge.call_count

    def test_only_what_is_new_is_asked(self):
        (first, asked), (second, again) = self.decide(), self.decide()
        self.assertEqual((asked, again, self.cache.put), (6, 0, 6))
        self.assertEqual(first, second)
        self.assertEqual((first["proved"], first["failed"]), (False, {"no": NO}))
        third, asked = self.decide([*self.QUERIES[:5], ("new", simple(50))])
        self.assertEqual((third["proved"], third["missing"], asked), (True, [], 1))
        self.assertEqual({mode for mode, _ in self.cache.about}, {"dual_unsat"})
        self.assertEqual(len(self.cache.about), 1)

    def test_a_known_counterexample_ends_a_search_that_stops_early(self):
        self.decide([("no", simple(9, True))])
        with mock.patch.object(solver, "_judge", side_effect=AssertionError("asked")):
            out = solver.decide(self.QUERIES, jobs=1)
        self.assertEqual((out["proved"], out["failed"], len(out["missing"])), (False, {"no": NO}, 5))

    def test_it_is_not_there_when_it_is_off(self):
        cases = {"this variable": ({"EVIS_NO_PROOF_CACHE": "1"}, True), "its own switch": ({}, False)}
        for name, (env, on) in cases.items():
            with self.subTest(name), mock.patch.dict(os.environ, env):
                self.cache.on = on
                self.assertEqual(self.decide()[1], 6)
                self.assertEqual((self.cache.asked, self.cache.put), (0, 0))
        self.cache.on = True
        with unmerged():
            self.assertEqual(self.decide()[1], 6)
        self.assertEqual((self.cache.asked, self.cache.put), (0, 0))

    def test_fresh_proofs_ask_and_are_kept(self):
        self.decide()
        with mock.patch.dict(os.environ, {"EVIS_FRESH_PROOFS": "1"}):
            before = self.cache.asked
            self.assertEqual((self.decide()[1], self.cache.asked, self.cache.put), (6, before, 12))

    def test_half_an_answer_is_none(self):
        """Whatever a cache says that is not the same yes or no from both: the solvers are asked. And nothing like that is put there."""
        self.decide()
        for wrong in (("unsat", "unknown"), ("unsat", "sat"), ("unknown", "unknown"), ("proved", "proved"), ("unsat",)):
            self.cache.answers = dict.fromkeys(self.cache.answers, wrong)
            out, asked = self.decide()
            self.assertEqual((asked, out["failed"]), (6, {"no": NO}), wrong)
        self.cache.answers.clear()
        self.cache.put = 0
        with worker_with(("answer = str(solver.check())", 'answer = "unknown"')):
            self.assertEqual(self.decide()[1], 6)
        self.assertEqual((self.cache.put, self.cache.answers), (0, {}))

    def test_whole_proofs(self):
        folder = WORK / "kept"
        shutil.rmtree(folder, ignore_errors=True)
        value = {"proved": True, "queries": 3}
        with mock.patch.object(solver, "_KEPT", {}):
            self.assertIsNone(solver.recall("kind", "key", folder))
            solver.keep("kind", "key", folder, value)
            self.assertEqual(self.cache.values, {("kind", "key"): value})
            self.assertEqual([f.name for f in folder.iterdir()], ["key.json"])
        for gone in ("shared", "local", "both"):
            if gone != "local":
                self.cache.values.clear()
            if gone != "shared":
                (folder / "key.json").unlink(missing_ok=True)
            with self.subTest(gone=gone), mock.patch.object(solver, "_KEPT", {}):
                self.assertEqual(solver.recall("kind", "key", folder), None if gone == "both" else value)
                self.assertIsNone(solver.recall("other kind", "key", WORK / "nothing"))
            solver._KEPT.pop(("kind", "key"), None)
            if gone != "both":
                with mock.patch.object(solver, "_KEPT", {}):
                    solver.keep("kind", "key", folder, value)
        (folder / "key.json").write_text('{"proved": tr')
        self.cache.values.clear()
        with mock.patch.object(solver, "_KEPT", {}):
            self.assertIsNone(solver.recall("kind", "key", folder))
        with mock.patch.object(solver, "_KEPT", {}), mock.patch.dict(os.environ, {"EVIS_FRESH_PROOFS": "1"}):
            solver.keep("kind", "key", folder, value)
            self.assertEqual(solver.recall("kind", "key", folder), value)  # done by this process
            solver._KEPT.clear()
            self.assertIsNone(solver.recall("kind", "key", folder))

    @unittest.skipUnless((TOOLS / "evis_cache/smt_cache.py").exists(), "evis_cache is not merged yet")
    def test_the_real_one(self):
        """With a key and a folder of its own."""
        folder = WORK / "real"
        shutil.rmtree(folder, ignore_errors=True)
        with mock.patch.dict(sys.modules), mock.patch.dict(os.environ, {"EVIS_PROOF_CACHE": str(folder / "cache"), "EVIS_CACHE_KEY": str(folder / "key")}):
            for name in CACHE:
                del sys.modules[name]
            self.assertEqual([self.decide()[1], self.decide()[1]], [6, 0])
            with mock.patch.object(solver, "_KEPT", {}):
                solver.keep("kind", "key", folder / "local", {"proved": True})
                solver._KEPT.clear()
                (folder / "local/key.json").unlink()
                self.assertEqual(solver.recall("kind", "key", folder / "local"), {"proved": True})
        self.assertEqual(self.cache.asked, 0)


# -- under what a proof is remembered ------------------------------------------------------------------------------------------

@functools.cache
def x86():
    from pare_opt_x86 import proofs
    os.environ.setdefault("EVIS_USE_LIBEVIS", "0")  # `plugin_with` builds copies of the old plugin
    return proofs


def forget():
    p = x86()
    for f in (p.kernels.texts, p.scan_code, p.compiled, p.clobbers, p.instructions):
        getattr(f, "cache_clear", lambda: None)()


@contextlib.contextmanager
def plugin_with(change):
    """The kernels as they are in a copy of the plugin's source after `change`."""
    p = x86()
    folder = WORK / "llvm-plugin"
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(ROOT / "llvm-plugin", folder)
    source = folder / p.kernels.SOURCE.relative_to(ROOT / "llvm-plugin")
    text = source.read_text()
    changed = change(text)
    assert changed != text
    source.write_text(changed)

    @functools.cache
    def build():
        return subprocess.run(["bash", folder / "build_x86_lower.sh", WORK / "plugin"], check=True, capture_output=True, text=True).stdout.strip()
    with mock.patch.object(p.kernels, "SOURCE", source), mock.patch.object(p.kernels, "plugin", build):
        forget()
        try:
            yield
        finally:
            forget()
    forget()


class Keys(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = p = x86()
        p.kernels.plugin()
        forget()
        cls.keys = {t: p.proof_key(t) for t in p.TASKS}

    def test_an_edit_elsewhere_in_the_plugin_changes_no_key(self):
        """Comments, an empty line and a new function in the C++ around the kernels: another plugin, and the same proofs."""
        def edit(text):
            at = text.index("static const char kScan[]")
            return "// a new first line\n\n" + text[:at] + "// next to a kernel\n[[maybe_unused]] static int nobodyCallsThis(int x) { return x + 1; }\n" + text[at:] + "\n// the end\n"
        with plugin_with(edit):
            self.assertNotEqual(Path(self.p.kernels.SOURCE).read_bytes(), (ROOT / "llvm-plugin/pare_x86_lower.cpp").read_bytes())
            self.assertIn("evis-fast-solver-test", self.p.kernels.plugin())
            self.assertEqual({t: self.p.proof_key(t) for t in self.p.TASKS}, self.keys)

    def test_an_edit_of_a_kernel_changes_its_key_and_no_other(self):
        """A comment in the assembly changes nothing, an instruction in one class changes that class."""
        real = self.p.kernels.texts()
        old = "vpand ymm1, ymm1, ymm2"
        self.assertEqual(real["kClass_low"].count(old), 1)
        for new, changed in ((old + "  # the same", set()), ("vpor ymm1, ymm1, ymm2", {("scan", "low")})):
            with mock.patch.object(self.p.kernels, "texts", lambda: {**real, "kClass_low": real["kClass_low"].replace(old, new)}):
                self.p.scan_code.cache_clear()
                got = {t for t in self.p.TASKS if self.p.proof_key(t) != self.keys[t]}
            self.p.scan_code.cache_clear()
            self.assertEqual(got - {("cpu", None)}, changed, new)  # `cpu` is about the instructions of all kernels

    def test_one_byte_of_machine_code_changes_the_key(self):
        """For every proof that is about code: one bit in the first, a middle and the last byte."""
        subject, about = self.p.subject, 0
        for t in self.p.TASKS:
            real = subject(t)
            for i, data in enumerate(real if t[0] != "cpu" else real[:1]):
                about += 1
                for at in {0, len(data) // 2, len(data) - 1}:
                    other = [*real[:i], data[:at] + bytes([data[at] ^ 1]) + data[at + 1:], *real[i + 1:]]
                    with mock.patch.object(self.p, "subject", lambda _: other):
                        self.assertNotEqual(self.p.proof_key(t), self.keys[t], (t, i, at))
        self.assertGreater(about, 30)
        self.assertEqual([t for t in self.p.TASKS if not subject(t)], [("in_place", None)])  # the only one that is about no code
        t = next(t for t in self.p.TASKS if t[0] == "fold")
        first, second, *rest = subject(t)
        with mock.patch.object(self.p, "subject", lambda _: [first + second[:1], second[1:], *rest]):  # the same bytes, cut elsewhere
            self.assertNotEqual(self.p.proof_key(t), self.keys[t])

    def test_one_byte_of_a_compiled_fold(self):
        """The byte is changed where llc's output comes from, and only the proofs with that kernel are asked for again."""
        spec, real = self.p.FOLDS[0], self.p.compiled
        name = f"pare_crc_block_128_{self.p.spelled(spec, '_')}"
        code = real(spec)[name]
        with mock.patch.object(self.p, "compiled", lambda fold=None: {**real(fold), **({name: code[:9] + bytes([code[9] ^ 1]) + code[10:]} if fold == spec else {})}):
            got = {t for t in self.p.TASKS if t[0] == "fold" and self.p.proof_key(t) != self.keys[t]}
        self.assertEqual(got, {("fold", (spec, (128,)))})

    def test_the_prover_and_the_solvers_are_part_of_it(self):
        t = ("scan", "eq1")
        with mock.patch.object(solver, "solver_versions", lambda: "others"):
            self.assertNotEqual(self.p.proof_key(t), self.keys[t])
        with mock.patch.object(self.p, "prover", lambda kind: "other"):
            self.assertNotEqual(self.p.proof_key(t), self.keys[t])
        read = Path.read_bytes
        for name in ("solver.py", "x86sem.py", "proofs.py", "binary_check.py"):
            self.p.prover.cache_clear()
            with self.subTest(name), mock.patch.object(Path, "read_bytes", lambda f: read(f) + (b"#" if f.name == name else b"")):
                self.assertNotEqual(self.p.proof_key(t), self.keys[t])
        self.p.prover.cache_clear()
        self.assertEqual(self.p.proof_key(t), self.keys[t])
        self.assertEqual(len(set(self.keys.values())), len(self.keys))

    def test_a_broken_kernel_is_asked_for_and_refused(self):
        """`ensure` when everything is proved but one class, whose kernel was changed: one proof is done, it fails, and nothing may be planned."""
        real, out, rows = self.p.kernels.texts(), WORK / "x86", {t: {"name": str(t), "proved": True, "queries": 1, "seconds": 0, "why": ""} for t in self.p.TASKS}
        shutil.rmtree(out, ignore_errors=True)
        prove, asked = self.p.prove, []
        with allowed(), unmerged(), mock.patch.object(solver, "_KEPT", {}), mock.patch.object(self.p, "OUT", out), \
                mock.patch.object(self.p, "prove", lambda say=None, tasks=None: (asked.extend(tasks), prove(say, tasks))[1]):
            for t, row in rows.items():
                self.p.kept(t, row)
            self.assertEqual(len(list((out / "proofs").iterdir())), len(rows))
            self.assertEqual(self.p.ensure()["proofs"], list(rows.values()))
            solver._KEPT.clear()  # from the files alone
            self.assertEqual(self.p.ensure()["proofs"], list(rows.values()))
            self.assertEqual(asked, [])
            told = (out / "kernel_proofs.json").read_bytes()
            with mock.patch.object(self.p.kernels, "texts", lambda: {**real, "kClass_eq2": real["kClass_eq2"].replace("vpcmpeqb ymm2, ymm0, ymm4", "vpcmpeqb ymm2, ymm0, ymm3")}), \
                    mock.patch.object(self.p, "proof_key", self.without_cpu(self.p.proof_key)):
                self.p.scan_code.cache_clear()
                with self.assertRaisesRegex(SystemExit, "kernels without proof"):
                    self.p.ensure()
            self.p.scan_code.cache_clear()
            self.assertEqual(asked, [("scan", "eq2")])
            self.assertEqual((out / "kernel_proofs.json").read_bytes(), told)
            self.assertEqual(len(list((out / "proofs").iterdir())), len(rows))  # a refusal is not remembered
            with mock.patch.dict(os.environ, {"EVIS_FRESH_PROOFS": "1"}):
                solver._KEPT.clear()
                self.assertEqual([self.p.known(t) for t in self.p.TASKS], [None] * len(rows))

    def without_cpu(self, key):
        return lambda t: self.keys[t] if t == ("cpu", None) else key(t)

    def test_the_parsers_do_the_same(self):
        from pare_opt_parsers import proofs as p
        keys = {t: p.proof_key(t) for t in p.TASKS}
        self.assertEqual(len(set(keys.values())), len(keys))
        subject = p.subject
        for t in p.TASKS:
            real = subject(t)
            if real:
                with mock.patch.object(p, "subject", lambda _: [bytes([real[0][0] ^ 1]) + real[0][1:], *real[1:]]):
                    self.assertNotEqual(p.proof_key(t), keys[t], t)
        self.assertEqual({t[0] for t in p.TASKS if not subject(t)}, {"obligations", "product"})


# -- tiers and processes ---------------------------------------------------------------------------------------------------------

def python(code, *args, **env):
    clean = {k: v for k, v in os.environ.items() if k not in ("EVIS_WORKERS", "PARE_WORKERS", "PARE_BUILD_JOBS", "PARE_JOBS", "EVIS_TEST_TIER")}
    return subprocess.run([sys.executable, "-B", "-c", f"import sys; sys.path.insert(0, {str(TOOLS)!r})\n{code}", *args], env={**clean, **env}, capture_output=True, text=True, timeout=300)


class Tiers(unittest.TestCase):
    def test_who_says_how_many_processes(self):
        code = ("import test_pare_contract as c, test_pare_opt_x86 as t\nfrom pare_opt_x86 import proofs\nfrom pare_opt_parsers import proofs as parsers\nfrom pare_x86_core import solver\n"
                "print(solver.workers(1), proofs.JOBS, parsers.JOBS, t.JOBS, c.CORES)")
        for env, expect in (({}, "1 2 1 2 6"), ({"PARE_BUILD_JOBS": "3"}, "1 3 1 3 6"), ({"PARE_WORKERS": "2", "PARE_BUILD_JOBS": "1"}, "2 2 2 2 2"), ({"EVIS_WORKERS": "1", "PARE_WORKERS": "4"}, "1 1 1 1 1"),
                            ({"EVIS_WORKERS": "9"}, "9 9 9 9 6"), ({"EVIS_WORKERS": "many", "PARE_WORKERS": "0"}, "1 2 1 2 6")):
            r = python(code, **env)
            self.assertEqual((r.stdout.strip(), r.returncode), (expect, 0), (env, r.stderr[-1500:]))

    def test_real_crates_never_have_more_compilers_than_processes(self):
        code = ("import test_pare_contract as c\nseen = []\nc.census.dirty = c.census.checkout = lambda *a: ''\nc.census.export = lambda name, to: name\n"
                "c.census.cargo = lambda src, target, mode, out, jobs, host: (seen.append(jobs), (None,))[1]\nwidth, real = [], c.ThreadPoolExecutor\n"
                "c.ThreadPoolExecutor = lambda n: (width.append(n), real(n))[1]\nc.RealCrates.setUpClass()\nprint(*width, *set(seen), len(seen))")
        for workers, expect in (("1", "1 1 5"), ("2", "2 1 5"), ("3", "3 1 5"), ("4", "2 2 5"), ("6", "2 3 5")):
            r = python(code, EVIS_WORKERS=workers)
            self.assertEqual(r.stdout.strip(), expect, (workers, r.stderr[-1500:]))
            crates, jobs, _ = map(int, expect.split())
            self.assertLessEqual(crates * jobs, int(workers))

    def test_what_the_fast_tier_leaves_out(self):
        """By name, so that nothing gets lost on the way. Without a word everything runs."""
        code = """
import importlib, unittest
m = importlib.import_module(sys.argv[1])
def skipped(t):
    return getattr(getattr(t, t._testMethodName), "__unittest_skip__", False) or getattr(type(t), "__unittest_skip__", False)
tests = [t for s in unittest.defaultTestLoader.loadTestsFromModule(m) for t in s]
print(len(tests), *sorted({t.id().split(".", 1)[1] for t in tests if skipped(t)}))"""
        left = {"test_pare_opt_x86": {"FatLto.test_cargo_with_lto_true", "FatLto.test_rustc_with_lto_fat", "Kernels.test_a_fold_with_a_wrong_constant_is_not_proved", "Kernels.test_every_instruction_agrees_with_x86_model",
                                      "Refusals.test_an_old_processor_gets_no_kernel", "Refusals.test_changed_plans_are_refused", "Refusals.test_entries_that_do_not_fit_the_function_are_skipped"},
                "test_pare_contract": {"Calls", "Deep", "Discovery", "RealCrates", "Rewriter"}}
        for name, expect in left.items():
            counts, without = {}, {}  # some tests also need programs that may not be here
            for tier in ("", "full", "fast"):
                r = python(code, name, EVIS_TEST_TIER=tier)
                self.assertEqual(r.returncode, 0, r.stderr[-1500:])
                count, *some = r.stdout.split()
                counts[tier] = count
                without[tier] = {t if t.split(".")[0] not in expect else t.split(".")[0] for t in some}
            self.assertEqual(without[""], without["full"], name)
            self.assertEqual(without["fast"] - without["full"], expect, name)
            if name == "test_pare_contract":  # of one class a test stays
                every = python(code.replace("if skipped(t)", "if t.id().split('.')[1] == 'Deep' and not skipped(t)"), name, EVIS_TEST_TIER="fast").stdout.split()
                self.assertEqual(every[1:], ["Deep.test_the_proof_cache"])
            self.assertEqual(len(set(counts.values())), 1)
            self.assertNotEqual(python(code, name, EVIS_TEST_TIER="fats").returncode, 0)  # no silent choice

    def test_the_four_checksums_of_the_fast_tier(self):
        code = "import test_pare_opt_x86 as t\nprint(len(t.CRCS), *sorted({f\"{x['width']}:{x['order']}\" for x in t.CRCS.values()}), len({(x['width'], x['order'], x['poly']) for x in t.CRCS.values()}))"
        self.assertEqual(python(code, EVIS_TEST_TIER="fast").stdout.split(), ["10", "32:lsb", "32:msb", "64:lsb", "64:msb", "4"])
        self.assertEqual(python(code).stdout.split()[-1], "21")

    def test_pixel_proofs_in_several_processes(self):
        """The same records from two processes as from one, and nothing is proved a second time."""
        import test_pare_opt_pixel as samples
        from pare_opt_pixel import planner
        codes = {t: c for t, (c, _) in ((t, planner.kernel(t)) for t in sorted(map(str, samples.SAMPLES.values()), key=len)) if c}
        codes = dict(list(codes.items())[:2])
        self.assertEqual(len(codes), 2)
        got = []
        for workers in (1, 2):
            folder = WORK / f"pixel{workers}"
            shutil.rmtree(folder, ignore_errors=True)
            with allowed(), unmerged(), mock.patch.object(solver, "_KEPT", {}), mock.patch.object(planner, "CACHE", folder):
                got.append(planner.proved(codes, workers))
                with mock.patch.object(planner, "prove", side_effect=AssertionError("proved again")):
                    solver._KEPT.clear()
                    self.assertEqual(json.loads(json.dumps(got[-1])), planner.proved(codes, workers))
        plain = [{t: {k: v for k, v in r.items() if k in ("key", "formula", "proved", "why")} for t, r in g.items()} for g in got]
        self.assertEqual(plain[0], plain[1])
        self.assertEqual({r["proved"] for r in plain[0].values()}, {True})

    def test_lowering_with_the_fast_tier(self):
        """`test_pare_opt_x86.py` from start to end, with the proofs that are there."""
        env = {k: v for k, v in os.environ.items() if k != "EVIS_NO_PROOF_CACHE"}
        began = time.monotonic()
        r = subprocess.run([sys.executable, "-B", TOOLS / "test_pare_opt_x86.py"], env={**env, "EVIS_TEST_TIER": "fast", "PARE_X86_TEST_WORK": "evis-fast-solver-test/x86-fast"}, capture_output=True, text=True, timeout=1800)
        seconds = time.monotonic() - began
        print(f"test_pare_opt_x86.py, fast tier: {seconds:.0f} s, {r.stderr.strip().splitlines()[-1]}", flush=True)
        self.assertEqual(r.returncode, 0, r.stderr[-4000:])
        self.assertRegex(r.stderr, r"OK \(skipped=\d+\)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
