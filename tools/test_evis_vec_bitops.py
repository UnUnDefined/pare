#!/usr/bin/env python3
"""Tests of the single operations of Engine A (`evis_vec_bitops.cpp`, `bitops_isa.py`, `bitops_proofs.py`) and of the gates that Wave G added to the arbiter.

    python3 /home/micah/work/pare-ood/pare_slot.py --slots 1 -- python3 -B tools/test_evis_vec_bitops.py [Class ...]

Classes do not depend on each other and may run side by side: the library is built once, under a lock.
"""
import ctypes
import functools
import hashlib
import json
import mmap
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import z3 as z

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

BASE = ROOT / "target/wg-t4a-test"
PLUGIN = ROOT / "llvm-plugin"
os.environ["EVIS_PLUGIN"] = str(BASE / "libevis.so")  # `kernels.survey` asks it which sources a survey is from
os.environ["EVIS_NO_PROOF_CACHE"] = "1"  # `HERE` in proofs.py does not name bitops_isa.py yet, so nothing from here may reach other worktrees

import test_evis_vec_plugin as T  # noqa: E402  how `opt` runs with the library
from evis_opt import adapters, arbiter, plan_schema, types  # noqa: E402
from evis_opt.types import CostVector, LoopFacts, OptCandidate  # noqa: E402
from pare_opt_x86_ext import bitops_isa, bitops_proofs, kernels, machine, planner, turns  # noqa: E402
from pare_x86_core import solver  # noqa: E402

bitops_isa.install()  # also in every process that the planner starts: they load this file again
machine.OUT = BASE / "proofs" / hashlib.sha256(b"".join(Path(m.__file__).read_bytes() for m in (bitops_isa, bitops_proofs))).hexdigest()[:16]

SYSROOT = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True).stdout.strip()
once = functools.lru_cache(None)

# What WG-G.1 has to do in the two files that other tracks own. Here it is done to copies of them that git ignores.
DECLARED = """
// evis_vec_bitops.cpp
enum class BitopKind : uint8_t { BitReverse, Ctlz, Cttz, UAddSat, USubSat, SAddSat, SSubSat, UDiv, URem, SDiv, SRem };
struct BitopsOp {
  BitopKind Kind;
  unsigned Width;
  APInt Divisor; // of the last four. For the others 0
};
std::optional<BitopsOp> surveyBitopsOp(const Instruction &I, std::string &Why);
Value *emitBitopsOp(IRBuilder<> &B, const BitopsOp &Op, Value *X, Value *Y);
"""
GLUE = {
    "evis_vec.cpp": [
        ("Function *copyKernel(Module &M);                   // evis_vec_symbolic.cpp\n", "Function *copyKernel(Module &M);                   // evis_vec_symbolic.cpp\nunsigned bitopsSamples(Module &M);                 // evis_vec_bitops.cpp\n"),
        ("  detail::copyKernel(M);\n", "  if (detail::bitopsSamples(M))\n    return PreservedAnalyses::none();\n  detail::copyKernel(M);\n"),
    ],
    "evis_vec_symbolic.cpp": [
        ("llvm::Function *copyKernel(llvm::Module &M); // evis_vec.cpp needs it too\n}\n",
         "llvm::Function *copyKernel(llvm::Module &M); // evis_vec.cpp needs it too\n" + DECLARED + "}\nusing detail::BitopKind;\nusing detail::emitBitopsOp;\nusing detail::surveyBitopsOp;\n"),
        ("SIToFP, UIToFP, FCmp\n};", "SIToFP, UIToFP, FCmp,\n  BitReverse, Ctlz, Cttz, UAddSat, USubSat, SAddSat, SSubSat, UDiv, URem, SDiv, SRem // in the order of BitopKind. C[0] is the divisor\n};"),
        ('"sitofp", "uitofp", "fcmp"};', '"sitofp", "uitofp", "fcmp",\n                                "bitreverse", "ctlz", "cttz", "uadd_sat", "usub_sat", "sadd_sat", "ssub_sat", "udiv", "urem", "sdiv", "srem"};'),
        ("    case Op::UMax: R = APIntOps::umax(Of(0), Of(1)); break;\n    default: break;\n",
         "    case Op::UMax: R = APIntOps::umax(Of(0), Of(1)); break;\n    case Op::Ctlz:\n    case Op::Cttz: R = APInt(W, W); break;\n"
         "    case Op::UDiv: R = Of(0).udiv(X->C[0]); break;\n    case Op::URem: R = APIntOps::umin(Of(0), X->C[0] - 1); break;\n    default: break;\n"),
        ("  N call(CallBase &C, bool &Ok) {\n",
         "  N bitop(const Instruction &I, N X, N Y) { // see evis_vec_bitops.cpp. None of them can trap, so they may stand on a way that a turn does not take\n"
         "    std::string No;\n    auto O = surveyBitopsOp(I, No);\n    if (!O)\n      return fail(No);\n"
         "    const Op K = Op(unsigned(Op::BitReverse) + unsigned(O->Kind));\n"
         "    if (O->Kind >= BitopKind::UDiv)\n      return T.make(K, O->Width, {X}, O->Divisor);\n"
         "    return O->Kind >= BitopKind::UAddSat ? T.make(K, O->Width, {X, Y}) : T.make(K, O->Width, {X});\n  }\n"
         "  N call(CallBase &C, bool &Ok) {\n"),
        ("T.sub(T.order(Op::UMax, X, Y), Y) : fail(\"a saturated count\");", "T.sub(T.order(Op::UMax, X, Y), Y) : Y ? bitop(*I, X, Y) : nullptr;"),
        ("T.add(T.order(Op::UMin, X, T.notOf(Y)), Y) : fail(\"a saturated count\");\n",
         "T.add(T.order(Op::UMin, X, T.notOf(Y)), Y) : Y ? bitop(*I, X, Y) : nullptr;\n    case Intrinsic::sadd_sat:\n    case Intrinsic::ssub_sat: return Y ? bitop(*I, X, Y) : nullptr;\n"
         "    case Intrinsic::bitreverse:\n    case Intrinsic::ctlz:\n    case Intrinsic::cttz: return bitop(*I, X, nullptr);\n"),
        ("    case Instruction::Shl: return T.shl(X, Y);\n",
         "    case Instruction::UDiv:\n    case Instruction::URem:\n    case Instruction::SDiv:\n    case Instruction::SRem: return bitop(I, X, Y);\n    case Instruction::Shl: return T.shl(X, Y);\n"),
        ("    switch (X->K) {\n    case Op::Const: return constant(X->C[0]);\n",
         "    if (X->K >= Op::BitReverse) {\n"
         "      Value *P = A(0), *Q = X->A.size() > 1 ? A(1) : nullptr;\n"
         "      return emitBitopsOp(B, {BitopKind(unsigned(X->K) - unsigned(Op::BitReverse)), W, X->C.empty() ? APInt(W, 0) : X->C[0]}, P, Q);\n    }\n"
         "    switch (X->K) {\n    case Op::Const: return constant(X->C[0]);\n"),
    ],
}


def run(cmd, env=None, ok=True, **kw):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k != "RUSTFLAGS"}
    r = subprocess.run([str(x) for x in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600, **kw)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:400]}\n{r.stderr[-3000:]}")
    return r


def llvm(name, *args, env=None, ok=True):
    return run([kernels.LLVM / name, *args], {"LD_LIBRARY_PATH": f"{SYSROOT}/lib", **(env or {})}, ok)


def glued(name, text):
    for old, new in GLUE.get(name, ()):
        if text.count(old) != 1:
            raise AssertionError(f"{name}: this has to stand there once: {old}")
        text = text.replace(old, new)
    return text


@once
def evis(sanitize=False):
    """libevis.so with every file of this checkout and `GLUE`. A warning is an error."""
    import fcntl
    here = BASE / "tree/llvm-plugin"
    here.mkdir(parents=True, exist_ok=True)
    with open(BASE / "tree/lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        files = {str(f.relative_to(PLUGIN)): f.read_bytes() for d in ("evis", "src", "include") for f in (PLUGIN / d).iterdir() if f.is_file()}
        files |= {f: (PLUGIN / f).read_bytes() for f in ("build_evis.sh", "fetch_headers.sh")}
        files |= {f"evis/{n}": glued(n, files[f"evis/{n}"].decode()).encode() for n in GLUE}
        for f, b in files.items():
            if not (here / f).exists() or (here / f).read_bytes() != b:
                (here / f).parent.mkdir(parents=True, exist_ok=True)
                (here / f).write_bytes(b)
                (here / f).chmod(0o755 if f.endswith(".sh") else 0o644)
        env = {"EVIS_BUILD_JOBS": os.environ.get("EVIS_WORKERS", "1"), "RUSTUP_TOOLCHAIN": os.environ.get("RUSTUP_TOOLCHAIN", ""), **({"SANITIZE": "1"} if sanitize else {})}
        r = run(["bash", here / "build_evis.sh", BASE], env, ok=False)
    if r.returncode or "warning" in r.stderr:
        raise AssertionError(r.stderr[-4000:])
    return Path(r.stdout.split()[-1])


T.evis = evis
T.WORK = BASE / f"work-{os.getpid()}"


# -- what is asked for --------------------------------------------------------------------------------------------------------------

UNSIGNED = {8: [1, 2, 3, 5, 7, 10, 16, 35, 57, 121, 255]}
UNSIGNED |= {16: [*UNSIGNED[8], 10000], 32: [*UNSIGNED[8], 10000, 100000000]}
SIGNED = {8: [1, 2, 3, 5, 7, 10, 16, 35, 57, 121, -3, -10, -16, -128]}
SIGNED |= {16: [*SIGNED[8], 255, 10000, -32768], 32: [*SIGNED[8], 255, 10000, 100000000, -(1 << 31)]}
VECTORS = (128, 256)
BOTH = ["sat", "sat"]


def divisors(op, w):
    return (UNSIGNED if op[0] == "u" else SIGNED)[w]


def rows(w):
    """(operation, bits, lanes, divisor or 0) for every operation of this width, on registers of both sizes"""
    out = [(op, w, bits // w, 0) for bits in VECTORS if bits // w > 3 for op in bitops_isa.UNARY + bitops_isa.PAIRS]
    return out + [(op, w, bits // w, d) for bits in VECTORS for op in bitops_isa.DIVISIONS if w < 64 for d in divisors(op, w)]


@once
def built(some, cpu="x86-64-v3"):
    """({name: machine code}, a library with these samples)"""
    ir = bitops_proofs.samples(some, evis(), cpu)
    codes, _ = bitops_proofs.compiled(ir)
    return codes, loaded(ir)


def loaded(ir):
    d = Path(tempfile.mkdtemp(dir=T.WORK))
    (d / "k.ll").write_text(ir)
    llvm("opt", "-passes=default<O3>", d / "k.ll", "-o", d / "k.bc")
    return ctypes.CDLL(str(T.library(d / "k.bc")))


def edges(w):
    top = 1 << w
    some = {0, 1, 2, 3, 6, 7, 9, 10, 56, 57, 9999, 10000, 10001, top - 1, top - 2, top // 2, top // 2 - 1, top // 2 + 1, top - 57, top - 10000, *(1 << i for i in range(w)), *((1 << i) - 1 for i in range(w))}
    return sorted(x % top for x in some)


class Arena:
    """Memory with a page in front of it and one behind it that nobody may touch. What is put there ends at the last byte or begins at the first."""

    def __init__(self, pages=33):
        page = mmap.PAGESIZE
        self.map = mmap.mmap(-1, (pages + 2) * page)
        self.low, self.size = ctypes.addressof(ctypes.c_char.from_buffer(self.map)) + page, pages * page
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        if libc.mprotect(self.low - page, page, 0) or libc.mprotect(self.low + self.size, page, 0):
            raise OSError(ctypes.get_errno(), "mprotect")

    def put(self, data, high=True):
        ctypes.memset(self.low, 0xA5, self.size)
        at = self.low + self.size - len(data) if high else self.low
        ctypes.memmove(at, data, len(data))
        return at

    def all(self):
        return ctypes.string_at(self.low, self.size)


@once
def arenas():
    return Arena(), Arena(), Arena()


def packed(numbers, w):
    return b"".join((x % (1 << w)).to_bytes(w // 8, "little") for x in numbers)


def unpacked(data, w):
    return [int.from_bytes(data[i:i + w // 8], "little") for i in range(0, len(data), w // 8)]


def sampled(library, op, w, lanes, d, pairs):
    """What the machine code of a sample makes of these pairs of numbers, as many vectors as it takes"""
    f = library[bitops_proofs.label(op, w, lanes, d)]
    f.argtypes, f.restype = [ctypes.c_void_p] * 3, None
    pairs = pairs + [(0, 0)] * (-len(pairs) % lanes)
    size = lanes * w // 8
    x, y = (ctypes.create_string_buffer(packed(p, w), len(pairs) * w // 8 + 1) for p in zip(*pairs))
    r = ctypes.create_string_buffer(len(pairs) * w // 8 + 1)
    base = [ctypes.addressof(b) for b in (x, y, r)]
    for at in range(0, len(pairs) * w // 8, size):
        f(*(b + at for b in base))
    return pairs, unpacked(r.raw[:len(pairs) * w // 8], w)


def inputs(op, w, rng):
    """Every number of 8 and 16 bits, every pair of 8 bits; else the ends, and random numbers of every length"""
    any_ = lambda: rng.getrandbits(rng.randrange(1, w + 1)) if rng.random() < 0.7 else rng.choice(edges(w))  # noqa: E731
    if op in bitops_isa.PAIRS:
        return [(a, b) for a in range(256) for b in range(256)] if w == 8 else [(a, b) for a in edges(w) for b in edges(w)] + [(any_(), any_()) for _ in range(4000)]
    return [(a, 0) for a in (range(1 << w) if w <= 16 else edges(w) + [any_() for _ in range(6000)])]


# -- VO-0 ---------------------------------------------------------------------------------------------------------------------------

class Instructions(unittest.TestCase):
    """The rules of the executor against a second formulation, this processor and x86-model"""

    def test_agree(self):
        said = bitops_isa.agree()
        self.assertEqual([m for m, ok in said.items() if not ok], [])
        for n in "VPMULHUW VPMULHW VPMULUDQ VPMULDQ VPADDSB VPSUBSB VPADDSW VPSUBSW VPADDUSB VPSUBUSB VPADDUSW VPSUBUSW VPMOVZXDQ VPSHUFB VPBLENDVB VPBLENDD VPMULLD".split():
            self.assertIn(n, said)
        print(f"\n  {len(said)} instructions, two formulations of each agree in both solvers", end="")

    def test_mistakes_are_noticed(self):
        bad, rules = bitops_isa.wrong()
        said = bitops_isa.agree(rules, only=set(bad))
        self.assertEqual(said, {machine.X.MNEMONIC[m]: False for m in bad})

    def test_this_processor(self):
        r = bitops_isa.against_cpu()
        self.assertEqual(r["mismatches"], [])
        print(f"\n  {r['runs']} runs of {r['instructions']} forms", end="")


class Model(unittest.TestCase):
    def test_the_model(self):
        said, refused = bitops_isa.against_model((0, 1))
        self.assertEqual({k: v for k, v in said.items() if v}, {})
        self.assertTrue(all(refused.values()))
        print(f"\n  x86-model gets what this processor gets for {len(said)} lines, and refuses {len(refused)} wrong claims", end="")


# -- D0 and D2 ------------------------------------------------------------------------------------------------------------------------

class Theorems(unittest.TestCase):
    def test_every_divisor_of_the_list(self):
        n = 0
        for w in (8, 16, 32):
            for op in bitops_isa.DIVISIONS:
                for d in divisors(op, w):
                    with self.subTest(op=op, w=w, d=d):
                        r = bitops_proofs.theorem(op, w, d)
                        self.assertTrue(r["proved"], r)
                        n += r["queries"]
        print(f"\n  {n} queries, unsat in both solvers", end="")

    def test_any_other_divisor(self):
        """No list anywhere: divisors by chance, and those at the ends"""
        rng, done = random.Random(4), 0
        some = [("udiv", 32, (1 << 32) - 1), ("urem", 32, (1 << 31) + 1), ("sdiv", 32, (1 << 31) - 1), ("sdiv", 32, 1 - (1 << 31)), ("udiv", 16, 65535), ("sdiv", 16, -32767), ("udiv", 8, 254), ("srem", 8, -127)]
        while len(some) < 60:
            w, op = rng.choice((8, 16, 32, 32)), rng.choice(bitops_isa.DIVISIONS)
            d = rng.randrange(1, 1 << rng.randrange(1, w + (op[0] == "u")))
            some.append((op, w, -d if op[0] == "s" and rng.random() < 0.5 and d > 1 else d))
        for op, w, d in some:
            with self.subTest(op=op, w=w, d=d):
                r = bitops_proofs.theorem(op, w, d)
                self.assertTrue(r["proved"], r)
                done += 1
        print(f"\n  {done} divisors", end="")

    def test_the_formula_on_numbers(self):
        """The same formulas, calculated: a check of the reading of the theorem, not of the theorem"""
        rng = random.Random(1)
        for w in (8, 16, 32):
            for op in bitops_isa.DIVISIONS:
                for d in divisors(op, w):
                    x = z.BitVec("x", w)
                    run_ = solver.Evaluator([bitops_proofs.formula(op, w, d)(x)])
                    for a in edges(w) + [rng.getrandbits(w) for _ in range(40)]:
                        self.assertEqual(run_.run({"x": a})[0], bitops_isa.on_numbers(op, w, a, d), (op, w, d, a))

    def test_a_wrong_multiplier(self):
        """One more or one less than the right one, for any width and sign: the lemmas are false, and both solvers say so."""
        for signed, w, d in ((False, 32, 57), (False, 32, 10000), (False, 16, 57), (False, 32, 7), (True, 32, 57), (True, 32, -10), (True, 16, 10000)):
            right = (bitops_proofs.signed_magic if signed else bitops_proofs.magic)(w, d)[0]
            for m in (right + 1, right - 1):
                with self.subTest(signed=signed, w=w, d=d, m=m - right):
                    make = bitops_proofs.signed_queries if signed else bitops_proofs.unsigned_queries
                    try:
                        queries = list(make(w, d, m))
                    except solver.Reject:  # 2^K / d is not even reached
                        self.assertLess(m, right)
                        continue
                    said = {n: solver._judge(solver.as_text([(n, q)])[0][1], 20000)["answers"] for n, q in queries if n.startswith("low")}
                    self.assertIn(BOTH, list(said.values()), said)

    def test_what_is_refused(self):
        for op, w, d in (("udiv", 32, 0), ("sdiv", 32, 0), ("sdiv", 32, -1), ("srem", 8, -1), ("udiv", 8, 256), ("udiv", 64, 10), ("sdiv", 16, 1 << 15), ("mul", 32, 3), ("udiv", 24, 3)):
            with self.subTest(op=op, w=w, d=d), self.assertRaises(solver.Reject):
                bitops_proofs.theorem(op, w, d)


class Operators:
    """What the theorems call a division is bvudiv, bvurem, bvsdiv and bvsrem of the solvers. The largest questions of this file, so there are three parts."""

    def test_operator(self):
        some = [(op, w, d) for w in (16, 32) for op in bitops_isa.DIVISIONS for d in divisors(op, w) if self.mine(op, w, d)]
        for op, w, d in some:
            with self.subTest(op=op, w=w, d=d):
                r = bitops_proofs.operator(op, w, d)
                self.assertTrue(r["proved"], r)
        print(f"\n  {len(some)} operators", end="")


class Operators16(Operators, unittest.TestCase):
    mine = staticmethod(lambda op, w, d: w == 16)


class Operators32(Operators, unittest.TestCase):
    mine = staticmethod(lambda op, w, d: w == 32 and d != 255)


class Operators255(Operators, unittest.TestCase):
    mine = staticmethod(lambda op, w, d: (w, d) == (32, 255))


# -- D1 -------------------------------------------------------------------------------------------------------------------------------

class Samples:
    """Every operation as machine code: proved for all inputs, and run on this processor"""

    def test_proved(self):
        some, n = tuple(rows(self.w)), 0
        codes, _ = built(some)
        self.assertEqual(set(codes), {bitops_proofs.label(*r) for r in some})
        for op, w, lanes, d in some:
            with self.subTest(op=op, w=w, lanes=lanes, d=d):
                r = bitops_proofs.sample(op, w, lanes, d, codes[bitops_proofs.label(op, w, lanes, d)])
                self.assertTrue(r["proved"], r)
                n += 1
        print(f"\n  {n} pieces of machine code, for all inputs in both solvers", end="")

    def test_run(self):
        some, rng, n = tuple(rows(self.w)), random.Random(self.w), 0
        _, library = built(some)
        for op, w, lanes, d in some:
            pairs, got = sampled(library, op, w, lanes, d, inputs(op, w, rng))
            want = [bitops_isa.on_numbers(op, w, a, d if op in bitops_isa.DIVISIONS else b) for a, b in pairs]
            wrong = next(((p, g, x) for p, g, x in zip(pairs, got, want) if g != x), None)
            self.assertIsNone(wrong, (op, w, lanes, d))
            n += len(pairs)
        print(f"\n  {n} numbers calculated", end="")


class Samples8(Samples, unittest.TestCase):
    w = 8


class Samples16(Samples, unittest.TestCase):
    w = 16


class Samples32(Samples, unittest.TestCase):
    w = 32


class Samples64(Samples, unittest.TestCase):
    w = 64


class OtherSizes(unittest.TestCase):
    """Vectors that are smaller or larger than a register, which is what a block with other lanes gets"""

    def test_run(self):
        some = [(op, w, n, 0) for w, ns in ((8, (4, 8, 64)), (16, (4, 32)), (32, (16, 32)), (64, (2, 8, 16))) for n in ns for op in bitops_isa.UNARY + bitops_isa.PAIRS]
        some = tuple(some + [(op, w, n, d) for w, ns in ((8, (4, 8, 64)), (16, (4, 32)), (32, (16, 32))) for n in ns for op in bitops_isa.DIVISIONS for d in (7, 10, 57, *([-3] if op[0] == "s" else []))])
        (_, library), rng = built(some), random.Random(9)
        for op, w, lanes, d in some:
            pairs, got = sampled(library, op, w, lanes, d, inputs(op, min(w, 32), rng)[:3000])
            self.assertEqual(got, [bitops_isa.on_numbers(op, w, a, d if op in bitops_isa.DIVISIONS else b) for a, b in pairs], (op, w, lanes, d))

    def test_operands_are_frozen(self):
        """WD-01. An undefined operand that is used twice may be two numbers, so there is a freeze in front of the first use, and nothing uses the operand itself."""
        ir = bitops_proofs.samples([(op, 32, 8, 57 if op in bitops_isa.DIVISIONS else 0) for op in bitops_isa.OPS], evis())
        bodies = re.findall(r"^define [^{]*\{\n(.*?)^\}", ir, re.M | re.S)
        self.assertEqual(len(bodies), len(bitops_isa.OPS))
        for body in bodies:
            loads = re.findall(r"(%\S+) = load ", body)
            self.assertIn(len(loads), (1, 2))
            for name in loads:
                uses = [line for line in body.splitlines() if re.search(re.escape(name) + r"\b", line) and " = load " not in line]
                self.assertEqual([bool(re.search(r"= freeze ", line)) for line in uses], [True], body)


# -- VO-4 -------------------------------------------------------------------------------------------------------------------------------

def changed(row, change):
    """(machine code, library) of a sample with one mistake in it"""
    before = bitops_proofs.samples([row], evis())
    after = change(before)
    if after == before:
        raise AssertionError(f"nothing to change:\n{before}")
    codes, _ = bitops_proofs.compiled(after)
    return codes[bitops_proofs.label(*row)], loaded(after)


def one_more(op, w, d):
    """The multiplier in the text, one larger"""
    m = bitops_proofs._factor(w, d, op[0] == "s")

    def change(ir):
        texts = {f"splat (i64 {m})": f"splat (i64 {m + 1})", f"splat (i{w} {turns.signed(m, w)})": f"splat (i{w} {turns.signed(m + 1, w)})"}
        for old, new in texts.items():
            ir = ir.replace(old, new)
        return ir
    return change


class Mutants(unittest.TestCase):
    """One mistake each. Both solvers have to find an input where the machine code is wrong, and on this processor it has to be wrong there."""

    def refuted(self, row, change, near=False):
        op, w, lanes, d = row
        code, library = changed(row, change)
        self.assertFalse(bitops_proofs.sample(*row, code)["proved"])
        answers, found = bitops_proofs.refuted(*row, code, near)
        self.assertEqual(list(answers), BOTH, row)
        _, got = sampled(library, *row, [found] * lanes)
        right = bitops_isa.on_numbers(op, w, found[0], d if op in bitops_isa.DIVISIONS else found[1])
        self.assertNotEqual(got[0], right, (row, found))
        self.assertEqual(sampled(built((row,))[1], *row, [found] * lanes)[1][0], right)
        return found, got[0], right

    def test_multiplier(self):
        for d in (57, 10000):
            with self.subTest(d=d):
                (x, _), got, right = self.refuted(("udiv", 32, 8, d), one_more("udiv", 32, d), near=True)
                print(f"\n  M + 1 for x / {d}: {x} gives {got} instead of {right}", end="")
        for row in (("udiv", 16, 16, 57), ("udiv", 16, 16, 10000), ("sdiv", 16, 16, 57)):
            with self.subTest(row=row):
                self.refuted(row, one_more(row[0], 16, row[3]))

    def test_zeros_of_zero(self):
        """ctlz8(0) = 7"""
        def seven(ir):
            return re.sub(r"<i8 8, ", "<i8 7, ", ir)
        found, got, right = self.refuted(("ctlz", 8, 32, 0), seven)
        self.assertEqual((found[0], got, right), (0, 7, 8))

    def test_a_sum_that_wraps(self):
        for w, lanes in ((8, 32), (16, 16), (32, 8)):
            with self.subTest(w=w):
                def wraps(ir, w=w, lanes=lanes):
                    ir = re.sub(rf"call <{lanes} x i{w}> @llvm\.sadd\.sat\.v{lanes}i{w}\((<\d+ x i\d+>) (%\w+), <\d+ x i\d+> (%\w+)\)", r"add \1 \2, \3", ir)
                    return re.sub(r"select <\d+ x i1> %\w+, (<\d+ x i\d+>) %\w+, <\d+ x i\d+> (%\w+)", r"add \1 \2, zeroinitializer", ir)
                self.refuted(("sadd_sat", w, lanes, 0), wraps)
                most = (1 << w - 1) - 1
                _, got = sampled(changed(("sadd_sat", w, lanes, 0), wraps)[1], "sadd_sat", w, lanes, 0, [(most, 1)] * lanes)
                self.assertEqual(got[0], most + 1)

    def test_other_mistakes(self):
        """A shift by one place too many, a table with two entries that changed places, a mask of the wrong half"""
        def last_shift(ir):
            at = ir.rindex("lshr ")
            return ir[:at] + re.sub(r"splat \(i32 (\d+)\)", lambda m: f"splat (i32 {int(m[1]) + 1})", ir[at:], count=1)
        self.refuted(("udiv", 32, 8, 10), last_shift)
        self.refuted(("bitreverse", 16, 16, 0), lambda ir: ir.replace("<i8 0, i8 -128, ", "<i8 -128, i8 0, "))
        self.refuted(("srem", 32, 8, 16), lambda ir: ir.replace("splat (i32 -16)", "splat (i32 -32)"))


# -- loops, from Rust to machine code -----------------------------------------------------------------------------------------------------

TYPES = {8: "8", 16: "16", 32: "32", 64: "64"}
LIST_U, LIST_S = {8: (7, 10, 255), 16: (35, 10000), 32: (57, 10000, 100000000)}, {8: (10, -3), 16: (57, -10), 32: (3, 121, -10)}


def loops():
    """{name: (type of what is read, type of what is written, what a turn stores: x and y are read, k is an argument)}"""
    out = {}
    for w in TYPES:
        u, s = f"u{w}", f"i{w}"
        out |= {f"reverse_{w}": (u, u, "x.reverse_bits()"), f"clz_{w}": (u, u, f"x.leading_zeros() as {u}"), f"ctz_{w}": (u, u, f"x.trailing_zeros() as {u}")}
        out |= {f"{'u' if t is u else 's'}{op}_{w}": (t, t, f"x.saturating_{op}(y)") for t in (u, s) for op in ("add", "sub")}
        if w < 64:
            out |= {f"{name}_{w}_{abs(d)}{'m' if d < 0 else ''}": (t, t, f"x {c} ({d})") for t, ds in ((u, LIST_U[w]), (s, LIST_S[w])) for d in ds for name, c in ((f"{t[0]}div", "/"), (f"{t[0]}rem", "%"))}
    out |= {  # as they stand in programs: several operations, widths that change, arguments
        "mixed_digit": ("u32", "u8", "((x / 10000) % 10) as u8 + b'0'"),
        "mixed_clock": ("u32", "u32", "(x / 3600) << 16 | (x % 3600) / 60"),
        "mixed_gain": ("i16", "i16", "((x as i32 * 181 + y as i32) / 255) as i16"),
        "mixed_argument": ("u8", "u8", "x.saturating_add(k as u8).saturating_sub(y)"),
        "mixed_bits": ("u32", "u32", "(x.leading_zeros() + y.trailing_zeros()) ^ (x ^ y).reverse_bits()"),
        "mixed_choice": ("i32", "i32", "if x > y { x / 7 } else { y % 100 }"),
    }
    return out


def source():
    text = "#![crate_type = \"lib\"]\n"
    for name, (a, b, what) in loops().items():
        text += (f"#[no_mangle] pub unsafe extern \"C\" fn {name}(p: *const {a}, r: *const {a}, q: *mut {b}, n: usize, k: usize) {{\n"
                 f"    for i in 0..n {{ let (x, y) = (*p.add(i), *r.add(i)); *q.add(i) = {what}; let _ = (y, k); }}\n}}\n")
    # What ends a loop is a count that saturates, and so is an offset in it.
    return text + """#[no_mangle] pub unsafe extern "C" fn counted_tail(p: *const u32, r: *const u32, q: *mut u32, n: usize, k: usize) {
    let mut i = 0; while i < n.saturating_sub(k) { *q.add(i) = *p.add(i) / 57 ^ *r.add(i); i += 1; }
}
#[no_mangle] pub unsafe extern "C" fn counted_sum(p: *const u32, r: *const u32, q: *mut u32, n: usize, k: usize) {
    let mut i = k; while i < n.min(k.saturating_add(64)) { *q.add(i) = *p.add(i) % 10 ^ *r.add(i); i += 1; }
}
"""


@once
def program():
    (T.WORK / "bitloops.rs").write_text(source())
    return T.bitcode(T.WORK / "bitloops.rs")


@once
def watched():
    """(contracts, survey) of all loops, from one run of the library"""
    d = T.fresh("loops")
    (d / "contracts").mkdir()
    T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=default<O3>", "-disable-output", program(),
           env={"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec", "EVIS_CONTRACT_OUT": d / "contracts", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks,function,locs,acyclic=400"})
    return d / "contracts", d / "survey/vec"


@once
def alone():
    out = T.WORK / "loops.alone.bc"
    T.llvm("opt", "-passes=default<O3>", program(), "-o", out)
    return ctypes.CDLL(str(T.library(out)))


SIZES = (0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 200)


class Loops:
    """Contracts, survey, all proofs, plan, and the loop that comes out, against the one that LLVM makes and against plain integers"""

    def test_from_end_to_end(self):
        entries, evidence, seen = planner.make(*watched(), None, lambda x: re.match(self.names, x["function"]), "any")
        wanted = {n for n in [*loops(), "counted_tail", "counted_sum"] if re.match(self.names, n)}
        self.assertEqual({r["function"]: r["why"] for r in seen if r["why"]}, {})
        self.assertEqual({e["function"] for e in entries}, wanted)
        for e in evidence.values():
            self.assertTrue(all(p["proved"] and p["queries"] for p in e["proofs"]))
            self.assertGreater(e["turn_proof"]["goals"], 0)
        label = type(self).__name__
        chosen = [T.entry(e["function"], e["ir"], e["header"], "vec_lanes", e["hook"], lanes=e["lanes"], turn_sha256=e["turn"]) for e in entries]
        out, said = T.rewrite(program(), "default<O3>", label, T.plan(label, chosen))
        self.assertEqual({f: [a for _, a, _ in s] for f, s in said.items()}, {n: ["lowered"] for n in wanted})
        fast, calls, rng = ctypes.CDLL(str(T.library(out))), 0, random.Random(label)
        for n in sorted(wanted):
            calls += self.compared(fast, n, rng)
        print(f"\n  {len(wanted)} loops, {sum(p['queries'] for e in evidence.values() for p in e['proofs'])} queries unsat in both solvers, {calls} calls with the same result", end="")

    def compared(self, fast, name, rng):
        a, b, _ = loops().get(name, ("u32", "u32", ""))
        w, to, calls = int(a[1:]), int(b[1:]), 0
        runs = []
        for f in (alone()[name], fast[name]):
            f.argtypes, f.restype = [ctypes.c_void_p] * 3 + [ctypes.c_size_t] * 2, None
            runs.append(f)
        for n in (*SIZES, *((1 << w,) if w <= 16 else ())):
            for high in (True, False):
                x = list(range(1 << w)) if n == 1 << w else [rng.choice(edges(w)) if rng.random() < 0.4 else rng.getrandbits(w) for _ in range(n)]
                y = [rng.choice(edges(w)) if rng.random() < 0.4 else rng.getrandbits(w) for _ in range(n)]
                (first, second, third), got, k = arenas(), [], rng.randrange(0, 300)
                p, r = first.put(packed(x, w), high), second.put(packed(y, w), high)
                for f in runs:
                    q = third.put(bytes(n * to // 8), high)
                    f(p, r, q, n, k)
                    got.append(third.all())  # and nothing beside it was touched
                self.assertTrue(got[0] == got[1], (name, n, high))
                calls += 1
                want = self.by_hand(name, w, x, y)
                if want is not None:
                    at = len(got[1]) - n * to // 8 if high else 0
                    self.assertEqual(unpacked(got[1][at:at + n * to // 8], to), want, (name, n))
        return calls

    def by_hand(self, name, w, x, y):
        """The result of the loops with one operation, on integers"""
        op, *more = name.split("_")
        if op in ("mixed", "counted"):
            return None
        kind = {"reverse": "bitreverse", "clz": "ctlz", "ctz": "cttz", "irem": "srem", "idiv": "sdiv"}.get(op, f"{op}_sat" if op[1:] in ("add", "sub") else op)
        d = int(more[1].rstrip("m")) * (-1 if more[1][-1] == "m" else 1) if kind in bitops_isa.DIVISIONS else None
        return [bitops_isa.on_numbers(kind, w, a, b if d is None else d) for a, b in zip(x, y)]


class LoopsBits(Loops, unittest.TestCase):
    names = "reverse|clz|ctz"


class LoopsSaturated(Loops, unittest.TestCase):
    names = "[us](add|sub)"


class LoopsUnsigned(Loops, unittest.TestCase):
    names = "udiv|urem"


class LoopsSigned(Loops, unittest.TestCase):
    names = "idiv|irem"


class LoopsMixed(Loops, unittest.TestCase):
    names = "mixed|counted"


# -- what Engine A says no to ---------------------------------------------------------------------------------------------------------------

def bare(name, w, body, more=""):
    return f"""define void @{name}(ptr noundef %p, ptr noundef %q, i64 noundef %n, i{w} noundef %d) #0 {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %end
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %from = getelementptr inbounds i{w}, ptr %p, i64 %i
  %x = load i{w}, ptr %from, align 1
{body}
  %to = getelementptr inbounds i{w}, ptr %q, i64 %i
  store i{w} %y, ptr %to, align 1
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
end:
  ret void
}}
{more}"""


HEAD = 'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\ntarget triple = "x86_64-unknown-linux-gnu"\n'
REFUSED = {
    "minus_one": (32, "  %y = sdiv i32 %x, -1", "a signed division by -1"),
    "rest_minus_one": (8, "  %y = srem i8 %x, -1", "a signed division by -1"),
    "unknown": (32, "  %y = udiv i32 %x, %d", "a division by something that is not a constant"),
    "long": (64, "  %y = udiv i64 %x, 10", "a division of 64 bits"),
    "zero": (32, "  %y = udiv i32 %x, 0", "a division by zero"),
    "odd": (32, "  %t = trunc i32 %x to i24\n  %u = udiv i24 %t, 10\n  %y = zext i24 %u to i32", "a number of an odd size"),
}


class Refusals(unittest.TestCase):
    def survey(self, text, name):
        f = T.WORK / f"{name}.ll"
        f.write_text(HEAD + text + 'attributes #0 = { nounwind "target-cpu"="x86-64-v3" }\n')
        m, = T.look(f, "evis-survey", name)
        return {x["function"]: x for x in m["loops"]}

    def test_reasons(self):
        said = self.survey("\n".join(bare(n, w, body) for n, (w, body, _) in REFUSED.items()), "refused")
        for n, (_, _, why) in REFUSED.items():
            with self.subTest(n):
                self.assertNotIn("turn", said[n])
                self.assertIn(why, json.dumps(said[n]))

    def test_a_promise_is_not_needed(self):
        """`is_zero_poison`, `exact`: the loop is understood, and the block does not rely on them"""
        text = bare("promise", 32, "  %y = call i32 @llvm.ctlz.i32(i32 %x, i1 true)", "declare i32 @llvm.ctlz.i32(i32, i1)\n") + bare("exact", 32, "  %y = udiv exact i32 %x, 10")
        said = self.survey(text, "promises")
        self.assertTrue(all("turn" in x for x in said.values()), said)

    def test_samples(self):
        for op, w, d in (("sdiv", 32, -1), ("srem", 16, -1), ("udiv", 32, 0), ("sdiv", 64, 10), ("udiv", 24, 10), ("mul", 32, 3)):
            with self.subTest(op=op, w=w, d=d):
                self.assertNotIn("define", bitops_proofs.samples([(op, w, 8, d)], evis()))

    def test_divisors_that_do_not_fit(self):
        """Cut off they would be another number: 256 of 8 bits is 0, 266 is 10. The largest and the smallest that fit are taken."""
        for op, w, d in (("udiv", 8, 256), ("udiv", 8, 266), ("urem", 16, 65546), ("udiv", 32, -7), ("urem", 8, -1), ("sdiv", 8, 128), ("srem", 8, 266), ("sdiv", 32, 1 << 31), ("sdiv", 16, -32769)):
            with self.subTest(op=op, w=w, d=d):
                self.assertNotIn("define", bitops_proofs.samples([(op, w, 8, d)], evis()))
        for op, w, d in (("udiv", 8, 255), ("urem", 16, 65535), ("udiv", 32, (1 << 32) - 1), ("sdiv", 8, 127), ("sdiv", 8, -128), ("srem", 32, -(1 << 31))):
            with self.subTest(op=op, w=w, d=d):
                self.assertIn("define", bitops_proofs.samples([(op, w, 8, d)], evis()))

    def test_no_lanes(self):
        """Without a lane there is no question, and an empty list of questions would be a proof"""
        code = bytes.fromhex("c3")
        for lanes in (0, -1):
            with self.assertRaisesRegex(solver.Reject, "at least one lane"):
                bitops_proofs.lanes_of("udiv", 32, lanes, code)
            with self.assertRaisesRegex(solver.Reject, "at least one lane"):
                bitops_proofs.sample("udiv", 32, lanes, 10, code)


# -- the arbiter ------------------------------------------------------------------------------------------------------------------------------

LIMBS = dict(scalar_uops_per_turn=10.5, kernel_uops_per_turn=46 / 8, entry_overhead_uops=28, peel_turns=0, min_turns=32, code_size_bytes=327, outlined=True, short_exit_uops=2)
WAVE_G = {("evis_seq", "subset_scan"): ("stage2_lowering", "seq", "seq_subset_scan"), ("evis_seq", "varint_decode"): ("stage2_lowering", "seq", "seq_varint_decode"),
          ("evis_vec", "dynout"): ("stage2_lowering", "vec", "vec_dynout"), ("evis_vec", "dyn_copy"): ("stage2_lowering", "vec", "vec_dyn_copy")}


class Arbiter(unittest.TestCase):
    def setUp(self):
        # WG-G.1 writes these into types.py and plan_schema.py
        patch = unittest.mock.patch.dict(types.PLACES, WAVE_G)
        patch.start()
        self.addCleanup(patch.stop)

    def candidate(self, engine, kind, cost, loop, params=None):
        facts = LoopFacts(**{**dict(data_dependent_exit=False, depth=1, function_loops=3, llvm_vectorized=False), **loop})
        return OptCandidate(engine, kind, "m", "f", "OptimizerEarly", "c" * 64, 7, "f#L7", "", params or {}, CostVector(**cost), "d" * 64, {}, facts)

    def failed(self, *args, **more):
        c = self.candidate(*args, **more)
        (d,) = arbiter.arbitrate([c]).decisions
        out = [g.name for g in d.gates if not g.passed]
        self.assertEqual(d.verdict, "margin_rejected" if out else "accepted")
        return out

    def limbs(self, loop=None, **cost):
        return self.failed("evis_seq", "limbs", {**LIMBS, **cost}, {"depth": 2, **(loop or {})})

    def test_limbs_in_a_nest(self):
        """The numbers that `adapters.py` has for seq_limbs: 1.826 times in a loop within a loop"""
        k = adapters.KERNELS["limbs"]
        self.assertEqual((k.scalar, k.per_turn, k.entry, k.size, k.outlined), tuple(LIMBS[x] for x in ("scalar_uops_per_turn", "kernel_uops_per_turn", "entry_overhead_uops", "code_size_bytes", "outlined")))
        self.assertAlmostEqual(CostVector(**LIMBS).steady, 1.826, 3)
        self.assertEqual(self.limbs(), [])
        self.assertEqual(self.limbs(dict(depth=3)), [])

    def test_only_that_shape(self):
        self.assertEqual((arbiter.STEADY_MIN, arbiter.STEADY_NESTED, arbiter.STEADY_NESTED_OUTLINED), (1.5, 2.0, 1.75))
        only = ["steady_state"]
        self.assertEqual(self.limbs(outlined=False, code_size_bytes=100), only)
        self.assertEqual(self.limbs(short_exit_uops=3), only)
        self.assertIn("steady_state", self.limbs(short_exit_uops=None))
        self.assertIn("steady_state", self.limbs(dict(data_dependent_exit=True)))
        self.assertIn("steady_state", self.limbs(dict(data_dependent_exit=True), peel_turns=8))

    def test_where_the_line_is(self):
        for steady, inline, outlined in ((1.74, False, False), (1.75, False, True), (1.95, False, True), (1.99, False, True), (2.0, True, True)):
            cost = dict(scalar_uops_per_turn=4 * steady, kernel_uops_per_turn=4)
            with self.subTest(steady):
                self.assertEqual(self.limbs(**cost), [] if outlined else ["steady_state"])
                self.assertEqual(self.limbs(**cost, outlined=False, code_size_bytes=100), [] if inline else ["steady_state"])
        self.assertEqual(self.limbs(dict(depth=1), scalar_uops_per_turn=6, kernel_uops_per_turn=4, outlined=False, code_size_bytes=100), [])  # 1.5 without a nest, as before

    def test_the_other_gates_stay(self):
        self.assertEqual(self.limbs(dict(max_turns=31)), ["breakeven"])
        self.assertEqual(self.limbs(dict(llvm_vectorized=True)), ["llvm_vectorized"])

    SCAN = dict(scalar_uops_per_turn=6, kernel_uops_per_turn=0.4, entry_overhead_uops=18, peel_turns=0, min_turns=16, code_size_bytes=200, outlined=True, short_exit_uops=2)

    def scan(self, name, idle, depth=1, data=False, **cost):
        return self.failed("evis_seq", "subset_scan", {**self.SCAN, **cost}, dict(data_dependent_exit=data, idle_bytes=idle, depth=depth), {"class": name} if name else {})

    def test_subset_scan(self):
        for names, least in ((("range", "eq1", "eq2", "eq3", "nib", "sign"), 10), (("high", "low", "full", "rows", None), 32)):
            for name in names:
                with self.subTest(name):
                    self.assertEqual(self.scan(name, least), [])
                    self.assertEqual(self.scan(name, least - 1), ["short_runs"])
                    self.assertEqual(self.scan(name, None), ["short_runs"])
        self.assertEqual(self.scan("range", 62, outlined=False, code_size_bytes=100), ["short_runs"])
        self.assertEqual(self.scan("range", 62, short_exit_uops=3), ["short_runs"])
        self.assertEqual(self.scan("range", 62, short_exit_uops=None), ["short_runs"])
        self.assertEqual(self.scan("range", 62, depth=2), [])
        self.assertEqual(self.scan("range", 62, depth=2, scalar_uops_per_turn=0.78), [])  # 1.95 times, which is enough if data does not end the loop
        self.assertEqual(self.scan("range", 62, depth=2, scalar_uops_per_turn=0.78, data=True, peel_turns=8, short_exit_uops=0), ["steady_state"])

    def test_subset_scan_that_data_ends(self):
        """There the number of turns that are left says nothing about how long the text is. Nothing but copied turns in front makes up for that, whatever else is good."""
        for name in ("range", "eq1", "nib", "sign", "high"):
            for peel, short in ((0, 2), (0, 0), (1, 0), (3, 0)):
                with self.subTest(name, peel=peel, short=short):
                    self.assertEqual(self.scan(name, 200, data=True, peel_turns=peel, short_exit_uops=short), ["short_runs"])
            for peel in (4, 8):
                with self.subTest(name, peel=peel):
                    self.assertEqual(self.scan(name, 200, data=True, peel_turns=peel, short_exit_uops=0), [])
                    self.assertEqual(self.scan(name, 200, depth=2, data=True, peel_turns=peel, short_exit_uops=0), [])
                    self.assertEqual(self.scan(name, 9, data=True, peel_turns=peel, short_exit_uops=0), ["short_runs"])

    def test_varints_and_moving_outputs(self):
        for engine, kind in (("evis_seq", "varint_decode"), ("evis_vec", "dynout"), ("evis_vec", "dyn_copy")):
            base = dict(scalar_uops_per_turn=6, kernel_uops_per_turn=2, entry_overhead_uops=10, peel_turns=0, min_turns=16, code_size_bytes=400, outlined=True, short_exit_uops=2)
            ask = lambda loop=None, **cost: self.failed(engine, kind, {**base, **cost}, loop or {})  # noqa: B023, E731
            with self.subTest(kind):
                self.assertEqual(ask(), [])
                self.assertEqual(ask(scalar_uops_per_turn=3), [])
                self.assertEqual(ask(scalar_uops_per_turn=2.9), ["steady_state"])
                self.assertEqual(ask(dict(depth=2), scalar_uops_per_turn=3.5), [])
                self.assertEqual(ask(dict(depth=2), scalar_uops_per_turn=3.4), ["steady_state"])
                self.assertEqual(ask(short_exit_uops=3), ["short_runs"])
                self.assertEqual(ask(short_exit_uops=None), ["short_runs"])
                self.assertEqual(ask(outlined=False), ["code_size"])
                self.assertEqual(ask(outlined=False, code_size_bytes=160), [])
                self.assertEqual(ask(dict(data_dependent_exit=True)), [])
                self.assertEqual(ask(dict(data_dependent_exit=True), entry_overhead_uops=13), ["short_runs"])

    def test_the_order_does_not_change_for_older_kinds(self):
        self.assertEqual(arbiter._ORDER, (*plan_schema.TIE_BREAK[:2], "seq_crc32c_step", *plan_schema.TIE_BREAK[2:]))
        cost = dict(scalar_uops_per_turn=6, kernel_uops_per_turn=2, entry_overhead_uops=10, peel_turns=8, min_turns=16, code_size_bytes=100, outlined=True, short_exit_uops=2)
        some = [self.candidate(e, k, cost, {}) for e, k in (("evis_seq", "varint_decode"), ("evis_seq", "scan"))]
        for order in (some, some[::-1]):  # the same loop and the same score
            self.assertEqual([d.candidate.kind for d in arbiter.arbitrate(order).accepted], ["scan"])


# -- sanitizers ---------------------------------------------------------------------------------------------------------------------------------

class Sanitized(unittest.TestCase):
    """The plugin itself under ASan and UBSan: samples, refusals, survey, contracts and lowering"""

    def opt(self, *args, env=None):
        find = lambda n: run(["g++", f"-print-file-name={n}"]).stdout.strip()  # noqa: E731
        env = {"LD_LIBRARY_PATH": f"{SYSROOT}/lib", "LD_PRELOAD": f"{find('libasan.so')} {find('libubsan.so')}", "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1",
               "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1", **(env or {})}
        r = run([kernels.LLVM / "opt", f"-load-pass-plugin={evis(True)}", *args], env, ok=False)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertNotRegex(r.stderr, "AddressSanitizer|runtime error")
        return r

    def test_clean(self):
        d = T.fresh("sanitized")
        every = [r for w in (8, 16, 32, 64) for r in rows(w)] + [("udiv", 8, 5, 7), ("ctlz", 16, 3, 0), ("sdiv", 32, 7, 57), ("sdiv", 32, 8, -1), ("bitreverse", 8, 64, 0), ("urem", 16, 1, 10)]
        (d / "in.ll").write_text(bitops_proofs.asked(every))
        self.opt("-passes=evis-vec-kernels,verify", "-S", d / "in.ll", "-o", d / "out.ll")
        self.assertEqual((d / "out.ll").read_text().count("define void @evis_bitop"), len(set(every)) - 1)  # all but the division by -1
        (d / "no.ll").write_text(HEAD + "\n".join(bare(n, w, body) for n, (w, body, _) in REFUSED.items()) + 'attributes #0 = { nounwind "target-cpu"="x86-64-v3" }\n')
        self.opt("-passes=evis-survey", "-disable-output", d / "no.ll", env={"EVIS_SURVEY": d / "none", "EVIS_SURVEY_ENGINES": "vec"})
        self.opt("-passes=default<O3>", "-disable-output", program(), env={"EVIS_SURVEY": d / "survey", "EVIS_SURVEY_ENGINES": "vec"})
        (m,) = [json.loads(f.read_text()) for f in (d / "survey/vec").glob("*.json")]
        chosen = [T.entry(x["function"], m["functions"][x["function"]], x["header"], "vec_lanes", m.get("hook", "optimizer_early"), lanes=max(b["lanes"] for b in m["turns"][x["turn"]]["blocks"] if isinstance(b, dict)), turn_sha256=x["turn"])
                  for x in m["loops"] if "turn" in x]
        self.assertGreater(len(chosen), len(loops()) - 1)
        self.opt("-passes=default<O3>,verify", program(), "-o", d / "out.bc", env={"EVIS_PLAN": T.plan("sanitized", chosen, source=m["kernels"]), "EVIS_LOG": d / "log"})
        self.assertEqual({a for s in T.log(d / "log").values() for _, a, _ in s}, {"lowered"})


def setUpModule():
    machine.quiet()
    shutil.rmtree(T.WORK, ignore_errors=True)
    T.WORK.mkdir(parents=True)


def tearDownModule():
    solver.close_workers()
    shutil.rmtree(T.WORK, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
