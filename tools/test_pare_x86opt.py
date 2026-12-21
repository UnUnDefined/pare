#!/usr/bin/env python3
"""Tests and adversarial traps for the proof-carrying machine-code optimizer.

Three layers are exercised separately, because each must hold on its own:

- the bit-vector semantics, against this machine's processor and against both solvers;
- certificates, against Anthropic's formal x86 model in AnTT (skipped where it is absent);
- the engine, on assembly put through the compiler's own assembler.

A trap is a rewrite that looks profitable and is wrong, or a situation in which a sound
rewrite must still not be made. Every trap asserts a refusal.
"""
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import iced_x86 as ic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from pare_x86opt import antt, driver, memo, trees, uica, x86native  # noqa: E402
from pare_x86opt import x86sem as sem  # noqa: E402
from pare_x86opt.asmfile import Assembly, module_asm  # noqa: E402
from pare_x86opt.elfobj import Obj, differing_sections  # noqa: E402
from pare_x86opt.engine import Optimizer, Skip, analyse, bind  # noqa: E402
from pare_x86opt.isa import Unprovable, backend_for_triple  # noqa: E402
from pare_x86opt.store import COMMITTED, Memory, Store  # noqa: E402
from pare_x86opt.x86 import X86_64, decode_one  # noqa: E402
from pare_x86opt.x86native import Native  # noqa: E402

PARE_LLVM = Path(os.getenv("PARE_BIN_DIR", ROOT / "target/release")) / "pare-llvm"
HOST = set(Path("/proc/cpuinfo").read_text().split("flags", 1)[-1].split("\n", 1)[0].split()) \
    if Path("/proc/cpuinfo").exists() else set()
EVERY = "+bmi,+bmi2,+lzcnt,+popcnt,+adx,+movbe,+avx2"
ALL = frozenset(sem.GPRS) | frozenset(sem.FLAGS)
NO_FLAGS = frozenset(sem.GPRS)
REGISTER_MOVES = ("dead", "redundant", "forward", "fuse")     # everything but the memory move
ALIGNED = {"aligned": True, "bytes": 8, "stack": True}
PROBE = ".text.probe"


def have_llvm():
    return PARE_LLVM.is_file()


def assemble(text, features=EVERY):
    """Through rustc's own LLVM, exactly as the build driver does."""
    with tempfile.TemporaryDirectory() as tmp:
        ll, obj = Path(tmp) / "m.ll", Path(tmp) / "m.o"
        ll.write_text(module_asm(text))
        run = subprocess.run([PARE_LLVM, "compile-ll", ll, "-o", obj, "--cpu", "x86-64",
                              "--features", features], capture_output=True, text=True)
        if run.returncode:
            raise ValueError(run.stderr.strip()[-300:])
        return obj.read_bytes()


def code(*lines):
    """Decoded instructions for AT&T lines."""
    text = f'\t.section\t{PROBE},"ax",@progbits\n' + "".join(f"\t{line}\n" for line in lines)
    section, = [s for s in Obj(assemble(text)).sections if s.name == PROBE]
    return X86_64().decode(section.data)


def function(body, name="f", extra=""):
    lines = "\n".join(line if line.endswith(":") or line.startswith(".L") else "\t" + line
                      for line in body)
    return (f'\t.text\n\t.section\t.text.{name},"ax",@progbits\n\t.globl\t{name}\n'
            f"\t.type\t{name},@function\n{name}:\n\t.cfi_startproc\n{lines}\n"
            f".Lfunc_end_{name}:\n\t.size\t{name}, .Lfunc_end_{name}-{name}\n\t.cfi_endproc\n{extra}")


def optimize(body, *, features=frozenset(), isa=None, certificates="smt", moves=None, cost=False,
             extra="", rounds=1):
    """Run the engine on one function. Returns (optimizer, new assembly or None)."""
    text = function(body, extra=extra)
    isa = isa or X86_64()
    kwargs = dict(certificates=certificates, use_cost=cost, rounds=rounds,
                  workdir=Path(tempfile.mkdtemp(prefix="pare-x86opt-test-")))
    if moves:
        kwargs["moves"] = moves
    optimizer = Optimizer(isa, Memory(), **kwargs)
    result = optimizer.run(text, assemble(text), assemble, lambda symbol: frozenset(features))
    return optimizer, (result[0] if result else None)


def kept(text, needle):
    """The instruction is still an instruction line (a removed one becomes a comment)."""
    return any(needle in line and not line.lstrip().startswith("#") for line in text.split("\n"))


# --- the processor itself -------------------------------------------------------------------

CORPUS = """
addq %rcx,%rax; addl %ecx,%eax; addw %cx,%ax; addb %cl,%al; addb %ch,%ah; addq $-7,%rax; addl $0x7fffffff,%edx
subq %rcx,%rax; subl %esi,%edi; subw %cx,%ax; subb %dl,%bl; subq $1,%r9; cmpq %rcx,%rax; cmpl $5,%edx; cmpb $-1,%al
adcq %rcx,%rax; adcl %edx,%ebx; sbbq %rcx,%rax; sbbl %edx,%ebx; sbbb %cl,%al
andq %rcx,%rax; andl $0xff,%edx; andb %r9b,%cl; orq %rsi,%rdi; orl $1,%eax; xorq %rcx,%rax; xorl %eax,%eax; xorb %dl,%dh
testq %rax,%rax; testl %ecx,%edx; testb %cl,%cl; testb $0x80,%al
incq %rax; incl %ecx; incb %dl; decq %rax; decl %ecx; decw %dx; negq %rax; negl %ecx; negb %dl; notq %rax; notl %ecx
movq %rcx,%rax; movl %ecx,%eax; movw %cx,%ax; movb %cl,%al; movb %ch,%al; movq $-1,%rax; movl $7,%eax
movabsq $0x1122334455667788,%r10
movzbl %cl,%eax; movzwl %cx,%eax; movzbq %cl,%rax; movsbl %cl,%eax; movswq %cx,%rax; movslq %ecx,%rax; movsbw %cl,%ax
leaq (%rdi,%rsi),%rax; leaq 16(%rdi,%rsi,4),%rax; leal -1(%rcx,%r10),%edi; leaq (,%r11,8),%rax; leaw 3(%rax),%cx
shlq %cl,%rax; shll %cl,%eax; shlw %cl,%ax; shlb %cl,%al; shlq $3,%rax; shll $31,%eax; shlq $1,%rax; shlb $7,%dl
shrq %cl,%rax; shrl %cl,%eax; shrw %cl,%ax; shrb %cl,%al; shrq $52,%rdx; shrl $1,%eax
sarq %cl,%rax; sarl %cl,%eax; sarw %cl,%ax; sarb %cl,%al; sarq $63,%rax; sarl $1,%eax
rolq %cl,%rax; roll %cl,%eax; rolw %cl,%ax; rolb %cl,%al; rolq $5,%rax; roll $1,%eax
rorq %cl,%rax; rorl %cl,%eax; rorw %cl,%ax; rorb %cl,%al; rorq $9,%rax; rorl $1,%eax
shlxq %rcx,%rbx,%rax; shlxl %ecx,%ebx,%eax; shrxq %rcx,%rbx,%rax; sarxl %ecx,%ebx,%eax; rorxq $13,%rbx,%rax; rorxl $7,%ebx,%eax
andnq %rcx,%rbx,%rax; andnl %ecx,%ebx,%eax; blsrq %rcx,%rax; blsil %ecx,%eax; blsmskq %rcx,%rax
bzhiq %rcx,%rbx,%rax; bzhil %ecx,%ebx,%eax; bextrq %rcx,%rbx,%rax; bextrl %ecx,%ebx,%eax
tzcntq %rcx,%rax; tzcntl %ecx,%eax; lzcntq %rcx,%rax; lzcntw %cx,%ax; popcntq %rcx,%rax; popcntl %ecx,%eax
imulq %rcx,%rax; imull %ecx,%eax; imulq $-3,%rcx,%rax; imulw $1000,%cx,%ax
sete %al; setb %cl; setge %dl; setle %r9b; seto %al; setnp %bl; seta %al; setns %al
cmoveq %rcx,%rax; cmovbl %ecx,%eax; cmovgew %cx,%ax; cmovleq %rdx,%rbx; cmovsl %ecx,%eax; cmovael %ecx,%eax
bswapq %rax; bswapl %ecx; btq %rcx,%rax; btl $5,%eax; btw %cx,%ax
cltq; cwtl; cbtw; cqto; cltd; cwtd; xchgq %rcx,%rbx; xchgl %ecx,%ebx; xchgb %cl,%dl
"""


@unittest.skipUnless(have_llvm(), "needs target/release/pare-llvm")
class SemanticsAgainstTheProcessor(unittest.TestCase):
    """What the solvers reason about is what this machine does, wherever it is defined."""

    @classmethod
    def setUpClass(cls):
        lines = [x.strip() for row in CORPUS.strip().split("\n") for x in row.split(";") if x.strip()]
        cls.lines = lines
        cls.insns = code(*lines)
        assert len(cls.insns) == len(lines), (len(cls.insns), len(lines))

    def test_corpus_is_modelled(self):
        for line, insn in zip(self.lines, self.insns):
            with self.subTest(line):
                self.assertTrue(sem.modelled(insn.ins), line)

    @unittest.skipUnless({"bmi1", "bmi2", "abm", "popcnt"} <= HOST, "host lacks BMI or LZCNT")
    def test_matches_hardware(self):
        native, rng = Native(), random.Random(20261221)
        corners = [0, 1, 2, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF,
                   0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 1 << 32, (1 << 63) - 1,
                   1 << 63, (1 << 64) - 1]
        checked = undefined = 0
        for line, insn in zip(self.lines, self.insns):
            for _ in range(60):
                regs = {g: rng.choice(corners) if rng.random() < 0.5 else rng.getrandbits(64)
                        for g in sem.GPRS}
                regs["rsp"] = 0
                flags = {f: rng.random() < 0.5 for f in sem.FLAGS}
                want_r, want_f = sem.evaluate([insn.ins], regs, flags)
                got_r, got_f = native.run(insn.raw, regs, flags)
                for g in sem.GPRS:
                    if g != "rsp":
                        self.assertEqual(want_r[g], got_r[g], f"{line}: {g} from {regs} {flags}")
                for f in sem.FLAGS:
                    if want_f[f] is None:
                        undefined += 1
                    else:
                        checked += 1
                        self.assertEqual(want_f[f], got_f[f], f"{line}: {f} from {regs} {flags}")
        self.assertGreater(checked, 40000)
        self.assertGreater(undefined, 1000)     # undefined results are never predicted

    def test_kills_are_certain(self):
        """A location counts as overwritten only if no execution lets its old value through."""
        isa = X86_64()
        info = {line: isa.info(insn) for line, insn in zip(self.lines, self.insns)}
        flags = set(sem.FLAGS)
        self.assertFalse(info["shlq %cl,%rax"].kills & flags)       # a zero count keeps them
        self.assertTrue(flags <= info["shlq %cl,%rax"].uses)
        self.assertEqual(info["shlq $3,%rax"].kills & flags, flags)
        self.assertFalse(info["rolq %cl,%rax"].kills & flags)
        self.assertNotIn("rax", info["movb %cl,%al"].kills)          # the upper 56 bits survive
        self.assertNotIn("rax", info["movw %cx,%ax"].kills)
        self.assertIn("rax", info["movl %ecx,%eax"].kills)           # a 32-bit write clears the rest
        self.assertNotIn("rax", info["cmoveq %rcx,%rax"].kills)
        self.assertIn("rax", info["cmoveq %rcx,%rax"].uses)
        self.assertNotIn("cf", info["incq %rax"].kills)              # INC leaves CF alone
        self.assertNotIn("zf", info["btq %rcx,%rax"].kills)          # BT leaves ZF alone
        self.assertIn("rax", info["xorl %eax,%eax"].kills)
        scan = isa.info(code("bsfq %rcx,%rax")[0])                  # zero source: rax is kept
        self.assertNotIn("rax", scan.kills)
        self.assertIn("rax", scan.uses)
        memory = isa.info(code("shlq %cl,(%rbx)")[0])               # no semantics, same rule
        self.assertFalse(memory.kills & flags)

    def test_unmodelled_is_a_barrier_to_rewriting(self):
        isa = X86_64()
        for line in ("pushq %rax", "popq %rax", "callq *%rax", "retq", "syscall", "cpuid", "rep movsb",
                     "lock addq %rax,(%rdi)", "movq %rax,(%rdi)", "divq %rcx", "mulq %rcx",
                     "movq %fs:0,%rax", "vpaddd %ymm0,%ymm1,%ymm2", "xchgq %rax,(%rdi)", "pushfq",
                     "lahf", "std", "movq %rsp,%rbp", "leaq 8(%rsp),%rax", "addq $8,%rsp"):
            with self.subTest(line):
                insn, = code(line)
                self.assertFalse(isa.info(insn).pure, line)


# --- traps for the solvers -------------------------------------------------------------------

@unittest.skipUnless(have_llvm(), "needs target/release/pare-llvm")
class SolverTraps(unittest.TestCase):
    def setUp(self):
        self.isa = X86_64()

    def refused(self, before, after, live):
        with self.assertRaises(Unprovable):
            self.isa.prove(code(*before), code(*after) if after else [], frozenset(live))

    def proved(self, before, after, live):
        proof = self.isa.prove(code(*before), code(*after) if after else [], frozenset(live))
        self.assertEqual((proof["solvers"], proof["verdict"]), ("bitwuzla+z3", "unsat"))

    def test_each_live_flag_blocks_add_to_lea(self):
        """ADD sets all six status flags and LEA none: any one of them live forbids the fusion."""
        pair, lea = ["movq %rdi,%rax", "addq %rsi,%rax"], ["leaq (%rdi,%rsi),%rax"]
        self.proved(pair, lea, NO_FLAGS)
        for flag in sem.FLAGS:
            with self.subTest(flag=flag):
                self.refused(pair, lea, NO_FLAGS | {flag})

    def test_each_live_flag_blocks_deleting_a_compare(self):
        for flag in sem.FLAGS:
            with self.subTest(flag=flag):
                self.refused(["cmpq %rsi,%rdi"], [], {flag})
        self.proved(["cmpq %rsi,%rdi"], [], NO_FLAGS)

    def test_undefined_flag_is_never_equal_to_anything(self):
        """AF after AND and after TEST are both undefined: they need not agree."""
        pair, one = ["andb %r9b,%cl", "testb %cl,%cl"], ["andb %r9b,%cl"]
        self.proved(pair, one, ALL - {"af"})
        self.refused(pair, one, ALL)
        self.refused(["imulq %rcx,%rax"], ["imulq %rcx,%rax"], {"zf"})    # even against itself

    def test_32_bit_write_zero_extends(self):
        self.proved(["movl %eax,%eax", "movl %eax,%eax"], ["movl %eax,%eax"], ALL)
        self.refused(["movl %eax,%eax"], [], ALL)                 # the upper half may be set
        self.refused(["movq %rcx,%rax"], ["movl %ecx,%eax"], ALL)
        self.proved(["movl %ecx,%ecx", "movq %rcx,%rax"], ["movl %ecx,%ecx", "movl %ecx,%eax"], ALL)

    def test_8_and_16_bit_writes_preserve_the_rest(self):
        self.refused(["movb %cl,%al"], ["movzbl %cl,%eax"], ALL)
        self.refused(["movw %cx,%ax"], ["movzwl %cx,%eax"], ALL)
        self.refused(["movb %cl,%ah"], ["movb %cl,%al"], ALL)
        self.refused(["xorb %al,%al"], ["xorl %eax,%eax"], NO_FLAGS)
        self.proved(["xorl %eax,%eax", "movb %cl,%al"], ["movzbl %cl,%eax"], NO_FLAGS)

    def test_shift_by_zero_keeps_flags(self):
        """SHL by CL changes no flag when CL is zero: it is not SHLX plus dead flags."""
        pair, shlx = ["movq %rbx,%rax", "shlq %cl,%rax"], ["shlxq %rcx,%rbx,%rax"]
        self.proved(pair, shlx, NO_FLAGS)
        for flag in sem.FLAGS:
            with self.subTest(flag=flag):
                self.refused(pair, shlx, NO_FLAGS | {flag})
        # A compare before a variable shift stays visible through it.
        self.refused(["cmpq %rsi,%rdi", "shlq %cl,%rax"], ["shlq %cl,%rax"], {"rax", "zf"})
        # By a constant the flags are rewritten (AF, and OF past a count of one, undefined).
        self.proved(["cmpq %rsi,%rdi", "shlq $3,%rax"], ["shlq $3,%rax"], ALL - {"af", "of"})
        self.refused(["cmpq %rsi,%rdi", "shlq $3,%rax"], ["shlq $3,%rax"], ALL - {"af"})
        self.refused(["shlq $0,%rax"], ["shlq $1,%rax"], {"rax"})

    def test_shift_counts_are_masked_by_operand_size(self):
        self.refused(["shll %cl,%eax"], ["shlq %cl,%rax"], {"rax"})
        self.refused(["movl %ebx,%eax", "shll %cl,%eax"], ["shlxq %rcx,%rbx,%rax"], {"rax"})
        self.proved(["movl %ebx,%eax", "shll %cl,%eax"], ["shlxl %ecx,%ebx,%eax"], NO_FLAGS)

    def test_forwarding_a_32_bit_copy_into_a_64_bit_use(self):
        self.refused(["movl %esi,%r10d", "leaq (%r10,%rax),%r9"], ["movl %esi,%r10d", "leaq (%rsi,%rax),%r9"], ALL)
        self.proved(["movl %esi,%r10d", "leal 1(%r10),%r9d"], ["movl %esi,%r10d", "leal 1(%rsi),%r9d"], ALL)
        self.refused(["movq %rdi,%rcx", "addq %rcx,%rax"], ["addq %rdi,%rax"], ALL)   # rcx still live

    def test_wrong_constants_and_scales(self):
        self.refused(["leaq (%rdi,%rdx),%rax", "addq $16,%rax"], ["leaq 17(%rdi,%rdx),%rax"], NO_FLAGS)
        self.refused(["leaq (%rdi,%rdx),%rax", "decq %rax"], ["leaq 1(%rdi,%rdx),%rax"], NO_FLAGS)
        self.refused(["movq %rdi,%rax", "shlq $3,%rax"], ["leaq (,%rdi,4),%rax"], NO_FLAGS)
        self.refused(["movq %rdi,%rax", "rolq $5,%rax"], ["rorxq $5,%rdi,%rax"], NO_FLAGS)
        self.proved(["movq %rdi,%rax", "rolq $5,%rax"], ["rorxq $59,%rdi,%rax"], NO_FLAGS)

    def test_loads_must_stay_the_same_loads(self):
        """A load is an access the program made: it cannot be dropped, added or moved elsewhere."""
        self.refused(["movq (%rdi),%rax"], [], NO_FLAGS - {"rax"})
        self.refused(["movq (%rdi),%rax"], ["movq 8(%rdi),%rax"], NO_FLAGS - {"rax"})
        self.refused(["movq (%rdi),%rax"], ["movl (%rdi),%eax"], NO_FLAGS - {"rax"})
        self.refused(["movq (%rdi),%rax", "movq (%rdi),%rcx"], ["movq (%rdi),%rax", "movq %rax,%rcx"], ALL)
        self.proved(["movq %rdi,%rcx", "movq (%rcx),%rax"], ["movq %rdi,%rcx", "movq (%rdi),%rax"], ALL)

    def test_carry_chains(self):
        self.refused(["addq %rcx,%rax", "adcq %rdx,%rbx"], ["adcq %rdx,%rbx", "addq %rcx,%rax"], NO_FLAGS)
        self.refused(["addq $1,%rax"], ["incq %rax"], NO_FLAGS | {"cf"})    # INC keeps CF
        self.proved(["addq $1,%rax"], ["incq %rax"], ALL - {"cf"})
        self.refused(["subq %rcx,%rax", "sbbq %rdx,%rbx"], ["sbbq %rdx,%rbx"], {"rbx"})


# --- traps for the formal model --------------------------------------------------------------

@unittest.skipUnless(have_llvm() and antt.available(), "needs pare-llvm, AnTT and the x86 model")
class FormalModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.isa = X86_64()
        cls.work = Path(tempfile.mkdtemp(prefix="pare-x86opt-antt-"))

    def batch(self, cases):
        requests = [(code(*before), code(*after) if after else [], frozenset(live))
                    for before, after, live in cases]
        return self.isa.certify_many(requests, self.work / self.id().rsplit(".", 1)[-1])

    def test_certificates_have_no_axioms_and_name_their_strategy(self):
        results = self.batch([
            (["testb %cl,%cl", "addq %rcx,%rax"], ["addq %rcx,%rax"], ALL),               # dead flags
            (["cmpq %rsi,%rdi"], [], NO_FLAGS),
            (["leaq (%rdi,%rdx),%rax", "cmpq $-17,%rax", "leaq (%rdi,%rdx),%rax"],
             ["leaq (%rdi,%rdx),%rax", "cmpq $-17,%rax"], ALL - {"af"}),                   # repeated work
            (["movq %rdi,%rcx", "addq %rcx,%rax"], ["movq %rdi,%rcx", "addq %rdi,%rax"], ALL),   # copy
            (["movl %esi,%r10d", "leal 1(%r10),%r9d"], ["movl %esi,%r10d", "leal 1(%rsi),%r9d"], ALL),
            (["leaq (%rdi,%rdx),%rax", "addq $16,%rax"], ["leaq 16(%rdi,%rdx),%rax"], NO_FLAGS),
            (["leaq (%r9,%rdx),%rbx", "decq %rbx"], ["leaq -1(%r9,%rdx),%rbx"], NO_FLAGS),
            (["movq %rdi,%rax", "addq %rsi,%rax"], ["leaq (%rdi,%rsi),%rax"], NO_FLAGS),
        ])
        strategies = []
        for cert in results:
            self.assertNotIsInstance(cert, Unprovable, cert)
            self.assertEqual((cert.axioms, cert.verdict, cert.universal), ("none", "accepted", True))
            self.assertEqual(cert.spec["model"], "anthropic x86-model (x86/antt)")
            self.assertEqual(len(cert.theorem_sha256), 64)
            strategies.append(cert.detail["strategy"])
        self.assertEqual(strategies[:2], ["refl", "refl"])
        # Evaluation and linear arithmetic are asked first. What neither decides goes on to
        # the strategies that rewrite, so a copy forwarded into an addition may be either's.
        self.assertIn("omega", strategies)
        self.assertLessEqual(set(strategies), {"refl", "simp", "omega"})

    def test_model_refuses_what_is_wrong(self):
        """The same wrong rewrites as the solvers see, put to the formal model alone."""
        results = self.batch([
            (["testb %cl,%cl"], [], ALL),                                                  # live flags
            (["cmpq %rsi,%rdi"], [], NO_FLAGS | {"zf"}),
            (["cmpq %rsi,%rdi"], [], NO_FLAGS | {"cf"}),
            (["movq %rdi,%rcx", "addq %rcx,%rax"], ["addq %rdi,%rax"], ALL),               # rcx live
            (["movl %eax,%eax"], [], ALL),                                                 # zero extension
            (["movb %cl,%al"], ["movzbl %cl,%eax"], ALL),                                  # partial write
            (["movl %esi,%r10d", "leaq (%r10,%rax),%r9"], ["movl %esi,%r10d", "leaq (%rsi,%rax),%r9"], ALL),
            (["leaq (%rdi,%rdx),%rax", "addq $16,%rax"], ["leaq 17(%rdi,%rdx),%rax"], NO_FLAGS),
            (["leaq (%rdi,%rdx),%rax", "addq $16,%rax"], ["leaq 16(%rdi,%rdx),%rax"], NO_FLAGS | {"cf"}),
            (["movq %rdi,%rax", "addq %rsi,%rax"], ["leaq (%rdi,%rsi,2),%rax"], NO_FLAGS),
            (["xorl %eax,%eax"], ["movl $1,%eax"], NO_FLAGS),
            (["movq %rcx,%rax"], ["movq %rdx,%rax"], NO_FLAGS),
        ])
        for cert in results:
            self.assertIsInstance(cert, Unprovable)

    def test_bitwise_laws_decide_a_test_after_the_operation(self):
        """Evaluation alone cannot see that `x & x` is `x`. A zero-axiom law about the bitwise
        operations on natural numbers can: these were refused in Iter 12."""
        cases = [(["xorl %eax,%eax", "testl %eax,%eax"], ["xorl %eax,%eax"], ALL - {"af"}),
                 (["decq %rcx", "testq %rcx,%rcx"], ["decq %rcx"], NO_FLAGS | {"zf", "sf", "pf"}),
                 (["subq %rbx,%r15", "testq %r15,%r15"], ["subq %rbx,%r15"], NO_FLAGS | {"zf", "sf", "pf"})]
        for before, after, live in cases:
            self.isa.prove(code(*before), code(*after), frozenset(live))
        for cert in self.batch(cases):
            self.assertNotIsInstance(cert, Unprovable, cert)
            self.assertEqual((cert.axioms, cert.detail["strategy"]), ("none", "bits"))
        # The laws do not make a wrong rewrite true: with CF live the test is not redundant.
        wrong, = self.batch([(["decq %rcx", "testq %rcx,%rcx"], ["decq %rcx"], NO_FLAGS | {"cf"})])
        self.assertIsInstance(wrong, Unprovable)

    def test_what_the_model_cannot_decide_is_refused_not_assumed(self):
        """True, and proved by both solvers, but beyond every strategy, the ones that follow
        the effect tree included: no certificate, so no rewrite."""
        cases = [(["andb %r9b,%cl", "testb %cl,%cl"], ["andb %r9b,%cl"], ALL - {"af"}),
                 (["bswapq %rax", "bswapq %rax"], [], ALL),
                 (["imulq $3,%rax,%rcx"], ["leaq (%rax,%rax,2),%rcx"], NO_FLAGS)]
        for before, after, live in cases:
            self.isa.prove(code(*before), code(*after) if after else [], frozenset(live))
        for cert in self.batch(cases):
            self.assertIsInstance(cert, Unprovable)

    def test_cmov_decodes_in_the_model_and_the_first_strategies_leave_it(self):
        """CMOV is not in the model's baseline dialect, so the certificate names the feature.
        The model then branches on a flag it does not know, which evaluation does not follow:
        with the later strategies switched off, a window with a conditional move is refused
        as it was in Iter 13, and not by the decoder."""
        cmov, = code("cmovbl %ebp,%ebx")
        job = self.isa.job([cmov, cmov], [cmov], ALL)
        self.assertEqual(job.features, ("CMOV",))
        self.assertIn("Feature.cmov", antt.theorem(job))
        os.environ["PARE_X86OPT_TREES"] = "0"
        try:
            cert, = self.batch([(["cmovbl %ebp,%ebx", "cmpq %rsi,%rdi", "addq %rsi,%rdi"],
                                 ["cmovbl %ebp,%ebx", "addq %rsi,%rdi"], ALL)])
        finally:
            del os.environ["PARE_X86OPT_TREES"]
        self.assertIsInstance(cert, Unprovable)
        self.assertNotIn("in `p0`", str(cert))            # not the decoder any more

    def test_a_verdict_line_that_says_more_than_the_counts_is_no_acceptance(self):
        """The checker keeps "admitted" for a declaration that rests on an axiom it did not
        accept, and for a file it stopped reading. Neither may count as a checked theorem."""
        lines = {
            "A": "5 declaration(s) admitted, 0 rejected, 0 with holes",
            "B": "5 declaration(s) admitted, 0 rejected, 0 with holes; 4 from the cache ON TRUST, "
                 "neither elaborated nor checked again (--no-cache checks everything)",
            "C": "9 declaration(s) admitted (unchanged since it was last checked: loaded from the cache)",
            "D": "4 declaration(s) admitted, 1 rejected (unchanged since it was last checked)",
            "E": "1 declaration(s) admitted, 0 rejected, 0 with holes, 1 axiom",
            "F": "3 declaration(s) admitted, 0 rejected, 0 with holes; stopped before the end of the file",
            "G": "3 declaration(s) admitted, 0 rejected, 0 with holes, 2 with undetermined implicits",
            "H": "3 declaration(s) admitted, 0 rejected, 1 with holes",
        }
        output = "".join(f"Lib/{name}.antt: {line}\n" for name, line in lines.items())
        counted = antt.verdicts(output, "Lib")
        whole = {name for name, (admitted, rejected, holes) in counted.items()
                 if admitted and not rejected and not holes}
        self.assertEqual(whole, {"A", "B", "C"})
        self.assertEqual(set(counted), set(lines))        # each has a verdict: none is asked again
        self.assertEqual(antt.verdicts(output + "antt-project.json: AxiomNotAccepted: ...\n", "Lib"), {})

    def test_a_load_is_not_a_register_computation(self):
        """The model answers a load by asking the machine: the theorem's `ret` cannot hold."""
        cert, = self.batch([(["movq (%rdi),%rax", "movq (%rdi),%rax"], ["movq (%rdi),%rax"], ALL)])
        self.assertIsInstance(cert, Unprovable)

    def test_theorem_states_bytes_liveness_and_the_rest_of_the_machine(self):
        test, add = code("testb %cl,%cl", "addq %rcx,%rax")
        job = self.isa.job([test, add], [add], ALL)
        text = antt.theorem(job)
        self.assertIn("decodeBytes (baseline Mode.long64 []) [ 0x84 # 8, 0xC9 # 8 ]", text)
        self.assertIn("(rest t ≡ rest u)", text)
        self.assertIn("(t.rip ≡ r.rip + 2 # 64 + 3 # 64)", text)
        self.assertIn("(t.flags.cf ≡ u.flags.cf)", text)
        self.assertIn("Table.get t.gpr r31", text)
        self.assertEqual(text.count("cert true") + text.count("cert false"), 2)   # AF either way
        self.assertNotIn("axiom", text)
        self.assertNotIn("(t.flags.zf", antt.theorem(self.isa.job([test], [], NO_FLAGS)))


# --- traps for the proofs that follow the model's effect tree --------------------------------

@unittest.skipUnless(have_llvm() and antt.available() and trees.available(),
                     "needs pare-llvm, AnTT with antt-core, the x86 model and the proof generator")
class EffectTreeProofs(unittest.TestCase):
    """The two shapes of theorem in `trees`, each put to the formal model alone: steps for
    register windows (conditional moves, shifts, bit tests, bitwise identities), and a
    bisimulation of effect trees for windows that touch memory. Every proof is checked by
    `antt check` and then by the independent kernel."""

    @classmethod
    def setUpClass(cls):
        cls.isa = X86_64()
        cls.work = Path(tempfile.mkdtemp(prefix="pare-x86opt-trees-"))

    def batch(self, cases):
        requests = [(code(*before), code(*after) if after else [], frozenset(live))
                    for before, after, live in cases]
        return self.isa.certify_many(requests, self.work / self.id().rsplit(".", 1)[-1])

    def certified(self, cases, family, memory=False):
        for before, after, live in cases:       # true, by both solvers, before the model is asked
            self.isa.prove(code(*before), code(*after) if after else [], frozenset(live), memory=memory)
        for case, cert in zip(cases, self.batch(cases)):
            self.assertNotIsInstance(cert, Unprovable, (case, cert))
            self.assertEqual((cert.axioms, cert.verdict, cert.universal), ("none", "accepted", True))
            self.assertTrue(cert.detail["strategy"].startswith(family), (case, cert.detail))
            if family:
                self.assertEqual(cert.detail["checked_by"], "antt check, then antt-core")
            self.assertEqual(len(cert.theorem_sha256), 64)

    def refused(self, cases):
        for case, cert in zip(cases, self.batch(cases)):
            self.assertIsInstance(cert, Unprovable, case)

    def test_steps_decide_what_evaluation_and_arithmetic_left(self):
        """Refused in Iter 13, each for want of a strategy: a compare with its operands
        swapped, a conditional move in the window, an extension of what a conditional move
        already extended, an exclusive-or undone."""
        self.certified([
            (["cmpl %r14d,%r13d", "cmpl %r13d,%r14d"], ["cmpl %r14d,%r13d"], NO_FLAGS | {"zf"}),
            (["cmovbl %ebp,%ebx", "cmpq %rsi,%rdi", "addq %rsi,%rdi"], ["cmovbl %ebp,%ebx", "addq %rsi,%rdi"], ALL),
            (["cmovbl %ebp,%ebx", "movl %ebx,%ebx"], ["cmovbl %ebp,%ebx"], ALL),
            (["xorq %rcx,%rax", "xorq %rcx,%rax"], [], NO_FLAGS),
        ], "steps-")

    def test_steps_refuse_what_is_wrong(self):
        self.refused([
            # swapping a compare's operands keeps ZF and nothing else
            (["cmpl %r14d,%r13d", "cmpl %r13d,%r14d"], ["cmpl %r14d,%r13d"], NO_FLAGS | {"zf", "cf"}),
            (["cmpl %r14d,%r13d", "cmpl %r13d,%r14d"], ["cmpl %r14d,%r13d"], NO_FLAGS | {"zf", "sf"}),
            # a conditional move is neither a move nor the opposite condition
            (["cmovbl %ebp,%ebx"], ["movl %ebp,%ebx"], ALL),
            (["cmovbl %ebp,%ebx"], ["cmovael %ebp,%ebx"], ALL),
            (["cmovbl %ebp,%ebx"], [], ALL),              # it clears the upper half even when it does not move
            # ... and a 64-bit one does not clear it
            (["cmovbq %rbp,%rbx", "movl %ebx,%ebx"], ["cmovbq %rbp,%rbx"], ALL),
            # a shift's flags are those of its result only if it shifted
            (["shll %cl,%eax", "testl %eax,%eax"], ["shll %cl,%eax"], NO_FLAGS | {"zf"}),
            (["shll $1,%eax", "testl %eax,%eax"], ["shll $1,%eax"], NO_FLAGS | {"zf", "cf"}),
            (["btq $3,%rax", "btq $4,%rax"], ["btq $3,%rax"], NO_FLAGS | {"cf"}),
            (["xorq %rcx,%rax", "xorq %rdx,%rax"], [], NO_FLAGS),
            # reversing 32 bits twice is not nothing: it clears the upper half
            (["bswapl %eax", "bswapl %eax"], [], ALL),
        ])

    def test_an_undefined_flag_is_not_the_other_sides_undefined_flag(self):
        """AF is undefined after `and` and after `test`. The two sides resolve it apart (two
        oracles in the statement), so with AF live nothing may be dropped: the removed `test`
        would have left its own."""
        self.refused([(["andl %ecx,%eax", "testl %eax,%eax"], ["andl %ecx,%eax"], NO_FLAGS | {"af"}),
                      (["testl %eax,%eax", "testl %eax,%eax"], ["testl %eax,%eax"], NO_FLAGS | {"af"})])
        self.certified([(["testl %eax,%eax", "testl %eax,%eax"], ["testl %eax,%eax"], ALL - {"af"})], "")

    def test_bisimulation_drops_what_context_with_a_load_makes_redundant(self):
        """A byte loaded with zero extension is still a byte after a byte addition and a
        compare; a copy is still a copy after a load into a third register."""
        self.certified([
            (["movzbl 7(%rsi),%r8d", "addb $0xD0,%r8b", "cmpb $9,%r8b", "movzbl %r8b,%r8d"],
             ["movzbl 7(%rsi),%r8d", "addb $0xD0,%r8b", "cmpb $9,%r8b"], ALL),
            (["movq %rax,%rbx", "cmpq (%rsi),%rcx", "movq %rax,%rbx"], ["movq %rax,%rbx", "cmpq (%rsi),%rcx"], ALL),
            (["movq %rax,%rbx", "movq (%rsi),%rcx", "movq %rax,%rbx"], ["movq %rax,%rbx", "movq (%rsi),%rcx"], ALL),
        ], "bisim-tail")

    def test_bisimulation_refuses_what_is_wrong(self):
        self.refused([
            # a 32-bit addition in between: no longer a byte
            (["movzbl 7(%rsi),%r8d", "addl $0xD0,%r8d", "cmpb $9,%r8b", "movzbl %r8b,%r8d"],
             ["movzbl 7(%rsi),%r8d", "addl $0xD0,%r8d", "cmpb $9,%r8b"], ALL),
            # the load in between overwrites one side of the copy, or the other
            (["movq %rax,%rbx", "movq (%rsi),%rax", "movq %rax,%rbx"], ["movq %rax,%rbx", "movq (%rsi),%rax"], ALL),
            (["movq %rax,%rbx", "movq (%rsi),%rbx", "movq %rax,%rbx"], ["movq %rax,%rbx", "movq (%rsi),%rbx"], ALL),
            # a dropped load is a request the original made and the replacement does not
            (["movq (%rdi),%rax", "movq (%rdi),%rax"], ["movq (%rdi),%rax"], ALL),
            (["movq (%rdi),%rax", "xorl %eax,%eax"], ["xorl %eax,%eax"], NO_FLAGS),
            # a store dropped, or made of another register
            (["movq %rax,(%rdi)", "movq %rax,(%rdi)"], ["movq %rax,(%rdi)"], ALL),
            (["movq %rax,%rbx", "movq %rbx,(%rdi)"], ["movq %rax,%rbx", "movq %rcx,(%rdi)"], ALL),
        ])

    def test_a_copy_is_forwarded_into_any_instruction_that_touches_memory(self):
        """One proof for every instruction: run both from the state in which the copy's two
        registers are one term. Loads, stores, arithmetic on memory, indexed addresses."""
        self.certified([
            (["movq %rdi,%rax", "movq (%rax),%r12"], ["movq %rdi,%rax", "movq (%rdi),%r12"], ALL),
            (["movq %rdi,%rax", "movq %rcx,8(%rax)"], ["movq %rdi,%rax", "movq %rcx,8(%rdi)"], ALL),
            (["movq %rdi,%rax", "addq (%rax),%rdx"], ["movq %rdi,%rax", "addq (%rdi),%rdx"], ALL),
            (["movq %rdi,%rax", "cmpb $0,(%rax,%rcx)"], ["movq %rdi,%rax", "cmpb $0,(%rdi,%rcx)"], ALL),
            (["movq %rdi,%rax", "movq (%rax),%rax"], ["movq %rdi,%rax", "movq (%rdi),%rax"], ALL),
        ], "bisim-forward", memory=True)        # the solvers model a store only with memory

    def test_forwarding_refuses_what_is_wrong(self):
        self.refused([
            # a 32-bit copy is not the pointer
            (["movl %edi,%eax", "movq (%rax),%r12"], ["movl %edi,%eax", "movq (%rdi),%r12"], ALL),
            # another displacement, another register, another width, another value stored
            (["movq %rdi,%rax", "movq 8(%rax),%r12"], ["movq %rdi,%rax", "movq 16(%rdi),%r12"], ALL),
            (["movq %rdi,%rax", "movq (%rax),%r12"], ["movq %rdi,%rax", "movq (%rsi),%r12"], ALL),
            (["movq %rdi,%rax", "movq (%rax),%r12"], ["movq %rdi,%rax", "movl (%rdi),%r12d"], ALL),
            (["movq %rdi,%rax", "movq %rcx,8(%rax)"], ["movq %rdi,%rax", "movq %rdx,8(%rdi)"], ALL),
            (["movq %rdi,%rax", "movb %cl,(%rax)"], ["movq %rdi,%rax", "movb %ch,(%rdi)"], ALL),
        ])

    def test_statements_quantify_over_everything_and_assume_nothing(self):
        first, second = code("cmpl %r14d,%r13d", "cmpl %r13d,%r14d")
        job = self.isa.job([first, second], [first], NO_FLAGS | {"zf"})
        declarations, definitions = trees.steps_statement(job)
        cert = "\n".join(declarations["cert"])
        self.assertIn("(chP chQ : Nat → Nat → Bool) (aP aQ : Nat → Nat → Nat → Nat) (c : CpuModel) (r : Regs)", cert)
        for claim in ("(t.rip ≡ r.rip + 3 # 64 + 3 # 64)", "(u.rip ≡ r.rip + 3 # 64)", "(t.flags.zf ≡ u.flags.zf)",
                      "(Table.get t.gpr r31 ≡ Table.get u.gpr r31)", "(rest t ≡ rest u)", "≡ ret t)", "≡ ret u)"):
            self.assertIn(claim, cert)
        self.assertNotIn("t.flags.cf", cert)
        self.assertEqual(declarations["p1"], ["unfoldable pub p1 : (i : Instr) × (decodeBytes (baseline Mode.long64 "
                                              "[ Feature.cmov ]) [ 0x45 # 8, 0x39 # 8, 0xEE # 8 ] ≡ some i)"])
        self.assertEqual(definitions, {})
        load, add, cmp_, zext = code("movzbl 7(%rsi),%r8d", "addb $0xD0,%r8b", "cmpb $9,%r8b", "movzbl %r8b,%r8d")
        job = self.isa.job([load, add, cmp_, zext], [load, add, cmp_], ALL)
        declarations, definitions = trees.bisim_statement(job)
        # every CpuModel and every register state, no premise: not mode, not alignment, not faults
        self.assertEqual(declarations["cert"][0], "pub cert : (c : CpuModel) (r : Regs) → ProgEq LiveEq")
        self.assertIn("rawStep p3.0 4 c s3", declarations["cert"][1])
        self.assertTrue(definitions["LiveEq"].startswith("LiveEq t u = (t.rip ≡ u.rip + 4 # 64) × "))
        self.assertTrue(definitions["LiveEq"].endswith(" × (rest t ≡ rest u)"))
        for location in ("t.flags.cf", "t.flags.of", "Table.get t.gpr rsp", "Table.get t.gpr r8 ", "Table.get t.gpr r31"):
            self.assertIn(location, definitions["LiveEq"])

    def test_a_proof_must_state_what_this_pass_states(self):
        """The generator's text is taken only where its imports, its decode claims and its
        `cert` are this pass's own, and nothing is declared over a name the statement uses."""
        first, second = code("cmpl %r14d,%r13d", "cmpl %r13d,%r14d")
        asm = (["cmpl %r14d,%r13d", "cmpl %r13d,%r14d"], ["cmpl %r14d,%r13d"])
        job = self.isa.job([first, second], [first], NO_FLAGS | {"zf"})
        statement = trees.steps_statement(job)
        text = trees.steps_module(job, asm, "simp_grind")
        self.assertEqual(trees.vet(text, trees.STEP_HEADER, statement), text)
        live = "      × (t.flags.zf ≡ u.flags.zf)\n"
        self.assertIn(live, text)
        doctored = [
            text.replace(live, ""),                                             # a live flag left out
            text.replace("(rest t ≡ rest u)", "(rest t ≡ rest t)"),             # the rest of the machine
            text.replace("≡ ret u)", "≡ ret t)"),
            text.replace("0xEE # 8 ] ≡ some i)", "0xF5 # 8 ] ≡ some i)"),       # other bytes than asked
            text.replace("use X86.Machine.Prog\n", "use X86.Machine.Prog\nuse X86.Init.{Unit}\n"),
            text + "unfoldable pub rest : Regs → Regs\nrest r = r\n",           # the vocabulary, redefined
            text + "pub cert : Unit {0}\ncert = tt\n",                          # a second `cert`
            text.replace("pub cert :", "axiom pub trust : Unit {0}\n\npub cert :"),
            text.replace("(c : CpuModel) (r : Regs)\n    → (t u", "(c : CpuModel) (r : Regs) → r.flags.zf ≡ true\n    → (t u"),
        ]
        for n, wrong in enumerate(doctored):
            self.assertNotEqual(wrong, text, n)
            with self.assertRaises(Unprovable, msg=n):
                trees.vet(wrong, trees.STEP_HEADER, statement)
        copy, load = code("movq %rdi,%rax", "movq (%rax),%r12")
        direct, = code("movq (%rdi),%r12")
        job = self.isa.job([copy, load], [copy, direct], ALL)
        statement = trees.bisim_statement(job)
        text = trees.forward_module(job, ("rax", "rdi"))
        one = " × (Table.get t.gpr r12 ≡ Table.get u.gpr r12)"
        self.assertIn(one, text)
        for wrong in (text.replace(one, "", 1), text.replace("→ ProgEq LiveEq\n", "→ ProgEq (λ t u. Unit {0})\n")):
            self.assertNotEqual(wrong, text)
            with self.assertRaises(Unprovable):
                trees.vet(wrong, trees.FORWARD_HEADER, statement)
        # and the copy's registers are hints: wrong ones fail in the checker, not here
        results = trees.certify([(job, (["movq %rdi,%rax", "movq (%rax),%r12"], ["movq %rdi,%rax", "movq (%rdi),%r12"]),
                                  True, ("rax", "rsi"))], self.work / "wrong-hint")
        self.assertIsInstance(results[0], Unprovable)

    def test_a_changed_definition_under_the_statements_certifies_nothing(self):
        """`resolve`, `step`, `rawStep`, `rest` and `ProgEq` are what the statements mean. If
        the generator's copy of them changes, here to one that answers every processor choice
        "no", everything is refused until the change has been read and the digest renewed."""
        prover, _ = trees.engine()
        original = prover.PRELUDE_SRC
        case = [(["cmpl %r14d,%r13d", "cmpl %r13d,%r14d"], ["cmpl %r14d,%r13d"], NO_FLAGS | {"zf"})]
        try:
            prover.PRELUDE_SRC = original.replace("(f (ch kc))", "(f false)")
            self.assertNotEqual(prover.PRELUDE_SRC, original)
            trees._SUPPORT = None
            cert, = self.batch(case)
            self.assertIsInstance(cert, Unprovable)
            self.assertIn("vetted", str(cert))
        finally:
            prover.PRELUDE_SRC, trees._SUPPORT = original, None
        self.assertEqual(trees.vocabulary(prover), trees.PINS)

    def test_an_axiom_is_no_proof_and_the_second_checker_confirms_the_rest(self):
        """A `cert` that rests on an axiom reads "admitted" in the first checker's count. It
        is not confirmed. One sound module in the same run still is, by the kernel's own
        word: "axioms: none" and "passed"."""
        cheat = ("-- a claim with an axiom under it\nuse X86.Init.{Nat, ◌≡◌}\n\n"
                 "axiom pub trust : (x : Nat) → x ≡ 0\n\npub cert : (x : Nat) → x ≡ 0\ncert x = trust x\n")
        sound = ("-- a claim with a proof\nuse X86.Init.{Nat, refl, ◌≡◌}\n\n"
                 "pub cert : (x : Nat) → x ≡ x\ncert x = refl\n")
        self.assertEqual(trees._second_round({"Cheat": cheat}, self.work / "axiom"), set())
        self.assertEqual(trees._second_round({"Cheat": cheat, "Sound": sound}, self.work / "mixed"), {"Sound"})
        log = (self.work / "mixed" / "alone-1" / "kernel.log").read_text()
        self.assertIn("axioms: none", log)
        self.assertTrue(log.rstrip().endswith("passed"))

    def test_end_to_end_with_a_load_in_the_window(self):
        body = ["movzbl 7(%rsi),%r8d", "addb $0xD0,%r8b", "cmpb $9,%r8b", "movzbl %r8b,%r8d",
                "movq %r8,%rax", "retq"]
        optimizer, text = optimize(body, certificates="antt")
        self.assertFalse(kept(text, "movzbl %r8b,%r8d"))
        self.assertTrue(kept(text, "movzbl 7(%rsi),%r8d"))
        self.assertEqual(optimizer.stats["applied_without_certificate"], 0)
        strategies = [o["strategy"] for r in optimizer.rewrites for o in r["obligations"]]
        self.assertIn("bisim-tail", strategies)
        for rewrite in optimizer.rewrites:
            for obligation in rewrite["obligations"]:
                self.assertEqual((obligation["certificate"], obligation["axioms"]), ("accepted", "none"))
        # the same window with the byte fact broken: both solvers refute it, nothing is asked
        body[1] = "addl $0xD0,%r8d"
        optimizer, text = optimize(body, certificates="antt")
        self.assertTrue(text is None or kept(text, "movzbl %r8b,%r8d"))


# --- traps for the engine --------------------------------------------------------------------

class Costly(X86_64):
    """A cost model that dislikes every change."""

    def cost(self, before, after, loop=True):
        return {"arch": "test", "before": 1.0, "after": 2.0}


@unittest.skipUnless(have_llvm(), "needs target/release/pare-llvm")
class EngineTraps(unittest.TestCase):
    def test_removes_only_what_nothing_reads(self):
        optimizer, text = optimize(["cmpq %rsi,%rdi", "addq %rsi,%rdi", "movq %rdi,%rax", "retq"])
        self.assertEqual(optimizer.stats["applied_dead"], 1)
        self.assertFalse(kept(text, "cmpq"))
        self.assertTrue(kept(text, "addq"))

    def test_flags_are_live_at_return_unless_the_abi_is_opted_into(self):
        body = ["movq %rdi,%rax", "cmpq %rsi,%rdi", "retq"]
        optimizer, text = optimize(body)
        self.assertIsNone(text)
        optimizer, text = optimize(body, isa=X86_64(flags_dead_at_exit=True))
        self.assertFalse(kept(text, "cmpq"))

    def test_registers_are_live_at_calls_returns_and_jumps_out(self):
        for tail in (["retq"], ["callq *%r11", "retq"], ["jmp other@PLT"], ["jmpq *%r11"]):
            with self.subTest(tail=tail):
                optimizer, text = optimize(["movq %rdi,%rbx", "movq %rsi,%r12", "xorl %eax,%eax"] + tail,
                                           isa=X86_64(flags_dead_at_exit=True))
                self.assertIsNone(text)       # callee-saved or not, nothing here is provably dead

    def test_compare_before_variable_shift_survives(self):
        body = ["cmpq %rsi,%rdi", "shlq %cl,%rax", "je .Lz", "incq %rax", ".Lz:", "retq"]
        optimizer, text = optimize(body, isa=X86_64(flags_dead_at_exit=True))
        self.assertTrue(text is None or kept(text, "cmpq"))
        body[1] = "shlq $3,%rax"
        optimizer, text = optimize(body, isa=X86_64(flags_dead_at_exit=True))
        self.assertFalse(kept(text, "cmpq"))

    def test_liveness_follows_every_branch(self):
        body = ["cmpq %rsi,%rdi", "jmp .Lmid", ".Lback:", "sete %al", "retq", ".Lmid:",
                "movq %rdi,%rax", "jmp .Lback"]
        optimizer, text = optimize(body, isa=X86_64(flags_dead_at_exit=True))
        self.assertTrue(text is None or kept(text, "cmpq"))

    def test_loads_and_stores_are_never_removed(self):
        """The register moves never take a load or a store away. The memory move may drop a
        load that repeats one, and nothing else: no store, no load of something else."""
        body = ["movq (%rdi),%rax", "movq (%rdi),%rax", "cmpl $0,(%rsi)", "movq %rax,(%rdx)",
                "movq %rax,(%rdx)", "xorl %eax,%eax", "addq $1,%rax", "retq"]
        optimizer, text = optimize(body, isa=X86_64(flags_dead_at_exit=True), moves=REGISTER_MOVES)
        self.assertIsNone(text)
        self.assertEqual(optimizer.stats["applied"], 0)
        optimizer, text = optimize(body, isa=X86_64(flags_dead_at_exit=True))
        self.assertEqual((optimizer.stats["applied"], optimizer.stats["applied_reload"]), (1, 1))
        self.assertEqual(sum("movq (%rdi),%rax" in line and "removed" not in line
                             for line in text.split("\n")), 1)
        self.assertEqual(sum("movq %rax,(%rdx)" in line and "removed" not in line
                             for line in text.split("\n")), 2)
        self.assertTrue(kept(text, "cmpl"))

    def test_stack_and_red_zone_code_is_left_alone(self):
        body = ["movq %rdi,-8(%rsp)", "leaq -8(%rsp),%rax", "leaq -8(%rsp),%rax", "subq $24,%rsp",
                "addq $24,%rsp", "movq -8(%rsp),%rax", "retq"]
        optimizer, text = optimize(body, isa=X86_64(flags_dead_at_exit=True), moves=REGISTER_MOVES)
        self.assertIsNone(text)
        # With memory in the picture the reload may read the register that was stored. The
        # store, the address computations and the stack adjustments all stay.
        optimizer, text = optimize(body, isa=X86_64(flags_dead_at_exit=True))
        for line in ("movq %rdi,-8(%rsp)", "leaq", "subq", "addq"):
            self.assertTrue(text is None or kept(text, line))

    def test_unwind_directives_pin_their_instruction(self):
        free = ["xorl %ecx,%ecx", "movq %rdi,%rax", "xorl %ecx,%ecx", "retq"]
        optimizer, text = optimize(free)
        self.assertEqual(optimizer.stats["applied"], 1)
        pinned = ["xorl %ecx,%ecx", ".cfi_remember_state", "movq %rdi,%rax", "xorl %ecx,%ecx",
                  ".cfi_restore_state", "retq"]
        optimizer, text = optimize(pinned)
        self.assertIsNone(text)

    def test_relocated_instructions_are_left_alone(self):
        body = ["movl $external, %ecx", "movq external@GOTPCREL(%rip), %rcx", "xorl %ecx,%ecx",
                "leaq external(%rip), %rcx", "xorl %ecx,%ecx", "movq %rdi,%rax", "retq"]
        optimizer, text = optimize(body)
        for line in ("movl\t$external", "GOTPCREL", "leaq\texternal"):
            self.assertTrue(text is None or kept(text, line.split("\t")[-1]))

    def test_jump_table_function_still_validates(self):
        table = ('\t.section\t.rodata.f,"a",@progbits\n\t.p2align\t2, 0x0\n.LJTI0:\n'
                 "\t.long\t.La-.LJTI0\n\t.long\t.Lb-.LJTI0\n")
        body = ["cmpq %rsi,%rdi", "leaq .LJTI0(%rip), %rcx", "movslq (%rcx,%rdi,4), %rax",
                "addq %rcx,%rax", "jmpq *%rax", ".La:", "cmpq %rsi,%rdi", "xorl %eax,%eax", "retq",
                ".Lb:", "movl $1,%eax", "retq"]
        optimizer, text = optimize(body, extra=table)
        self.assertEqual(optimizer.stats["units_failed_validation"], 0)
        self.assertEqual(optimizer.stats["applied_dead"], 2)       # both compares are dead
        self.assertTrue(kept(text, "jmpq"))

    def test_everything_is_live_before_an_indirect_jump(self):
        optimizer, text = optimize(["cmpq %rsi,%rdi", "movq %rdi,%rbx", "jmpq *%rax"],
                                   isa=X86_64(flags_dead_at_exit=True))
        self.assertIsNone(text)

    def test_context_does_not_cross_a_label(self):
        """Two computations are one only if the second can be reached from nowhere else."""
        straight = ["leaq (%rdi,%rdx),%rax", "cmpq $-17,%rax", "ja .Lout",
                    "leaq (%rdi,%rdx),%rax", "addq %rax,%rsi", ".Lout:", "retq"]
        optimizer, text = optimize(straight, moves=("redundant",))
        self.assertEqual(optimizer.stats["applied_redundant"], 1)
        joined = straight[:3] + [".Ljoin:"] + straight[3:]
        optimizer, text = optimize(joined, moves=("redundant",))
        self.assertIsNone(text)
        clobbered = straight[:3] + ["incq %rdx"] + straight[3:]
        optimizer, text = optimize(clobbered, moves=("redundant",))
        self.assertIsNone(text)

    def test_missing_cpu_feature_blocks_new_instructions(self):
        body = ["movq %rbx,%rax", "shlq %cl,%rax", "addq %rax,%rdi", "movq %rdi,%rax", "retq"]
        optimizer, text = optimize(body, features=frozenset(), moves=("fuse",))
        self.assertIsNone(text)
        self.assertGreaterEqual(optimizer.stats["rejected_feature"], 1)
        optimizer, text = optimize(body, features=frozenset({"bmi2"}), moves=("fuse",))
        self.assertTrue(kept(text, "shlx"))
        body[1] = "rolq $7,%rax"
        optimizer, text = optimize(body, features=frozenset({"bmi", "lzcnt"}), moves=("fuse",))
        self.assertIsNone(text)                 # RORX is BMI2, whatever else is on

    def test_unprofitable_rewrite_is_rejected_by_the_cost_model(self):
        body = ["movq %rdi,%rax", "addq %rsi,%rax", "xorl %ecx,%ecx", "retq"]
        optimizer, text = optimize(body, moves=("fuse",), cost=True, isa=Costly())
        self.assertIsNone(text)
        self.assertEqual(optimizer.stats["rejected_cost"], 1)
        if uica.available():
            optimizer, text = optimize(body, moves=("fuse",), cost=True)
            self.assertEqual(optimizer.stats["rejected_cost"] + optimizer.stats["cost_accepted"], 1)

    def test_no_rewrite_may_read_what_the_original_did_not(self):
        class Wrong(X86_64):
            def fuse(self, a, b):
                return code("leaq (%r15,%rsi),%rax")       # reads r15, which the pair never did

        optimizer, text = optimize(["movq %rdi,%rax", "addq %rsi,%rax", "xorl %ecx,%ecx", "retq"],
                                   moves=("fuse",), isa=Wrong())
        self.assertIsNone(text)
        self.assertGreaterEqual(optimizer.stats["rejected_new_read"], 1)
        self.assertEqual(optimizer.stats["smt_proved_fuse"], 0)

    def test_wrong_suggestions_die_in_the_solvers(self):
        class Wrong(X86_64):
            def fuse(self, a, b):
                return code("leaq 1(%rdi,%rsi),%rax")

            def substitute(self, insn, old, new):
                return code("addq %rsi,%rax")[0]

        optimizer, text = optimize(["movq %rdi,%rax", "addq %rsi,%rax", "movq %rax,%rcx",
                                    "addq %rcx,%rdx", "xorl %ecx,%ecx", "retq"], isa=Wrong())
        self.assertIsNone(text)
        self.assertGreaterEqual(optimizer.stats["smt_refuted"], 1)
        self.assertEqual(optimizer.stats["smt_proved"], 0)

    def test_assembler_must_emit_what_was_proved(self):
        text = function(["cmpq %rsi,%rdi", "addq %rsi,%rdi", "movq %rdi,%rax", "retq"])
        start = assemble(text)

        def lying(source):
            # Past the first call, hand back an object in which another instruction changed too.
            return assemble(source.replace("addq\t%rsi,%rdi", "subq\t%rsi,%rdi")
                            .replace("addq %rsi,%rdi", "subq %rsi,%rdi"))

        optimizer = Optimizer(X86_64(), Memory(), certificates="smt", use_cost=False, rounds=1)
        self.assertIsNone(optimizer.run(text, start, lying, lambda s: frozenset()))
        self.assertEqual(optimizer.stats["units_failed_validation"], 1)

    def test_an_untouched_section_may_not_change(self):
        other = function(["movl $7,%eax", "retq"], name="g")
        text = function(["cmpq %rsi,%rdi", "addq %rsi,%rdi", "movq %rdi,%rax", "retq"]) + other
        start = assemble(text)
        optimizer = Optimizer(X86_64(), Memory(), certificates="smt", use_cost=False, rounds=1)
        result = optimizer.run(text, start, lambda s: assemble(s.replace("$7", "$8")), lambda s: frozenset())
        self.assertIsNone(result)
        self.assertIn("validation:untouched_section_changed:.text.g", optimizer.skips)
        optimizer = Optimizer(X86_64(), Memory(), certificates="smt", use_cost=False, rounds=1)
        _, new = optimizer.run(text, start, assemble, lambda s: frozenset())
        # The rewritten function's own bytes, and nothing else: it is filled back to its size,
        # so no symbol moves and even the unwind tables are the same.
        self.assertEqual(differing_sections(Obj(start), Obj(new)), [".text.f"])
        self.assertEqual(Obj(start).symbol_view(), Obj(new).symbol_view())
        old, fresh = (Obj(o).function("f")[0].data for o in (start, new))
        self.assertEqual(len(old), len(fresh))
        self.assertEqual(fresh[-3:], bytes([0xCC]) * 3)     # past the return, never reached

    def test_no_certificate_means_no_rewrite(self):
        """With certificates required and none obtainable, a rewrite both solvers proved stays out."""
        class Refusing(X86_64):
            def certify_many(self, requests, workdir):
                return [Unprovable("no checker")] * len(requests)

        body = ["cmpq %rsi,%rdi", "addq %rsi,%rdi", "movq %rdi,%rax", "retq"]
        optimizer, text = optimize(body, certificates="antt", isa=Refusing())
        self.assertIsNone(text)
        self.assertEqual((optimizer.stats["smt_proved"], optimizer.stats["refused"]), (1, 1))

    def test_data_in_a_function_body_declines_it(self):
        text = function(["cmpq %rsi,%rdi", ".byte 0x90", "addq %rsi,%rdi", "retq"])
        with self.assertRaises(Skip):
            bind(Assembly(text).functions[0], Obj(assemble(text)), X86_64())

    def test_unit_without_candidates_is_untouched(self):
        optimizer, text = optimize(["leaq (%rdi,%rsi),%rax", "retq"])
        self.assertIsNone(text)
        self.assertEqual(optimizer.stats["applied"], 0)

    @unittest.skipUnless(antt.available(), "needs AnTT and the x86 model")
    def test_end_to_end_with_formal_certificates(self):
        body = ["cmpq %rsi,%rdi", "leaq (%rdi,%rdx),%rax", "addq $16,%rax", "movq %rax,%rcx",
                "addq %rcx,%rsi", "xorl %ecx,%ecx", "movq %rsi,%rax", "retq"]
        optimizer, text = optimize(body, certificates="antt", rounds=2)
        self.assertGreaterEqual(optimizer.stats["applied"], 2)
        self.assertEqual(optimizer.stats["applied_without_certificate"], 0)
        for rewrite in optimizer.rewrites:
            for obligation in rewrite["obligations"]:
                self.assertEqual((obligation["certificate"], obligation["axioms"]), ("accepted", "none"))
                self.assertEqual(obligation["smt"]["solvers"], "bitwuzla+z3")


# --- memory: traps for the solvers -----------------------------------------------------------

@unittest.skipUnless(have_llvm(), "needs target/release/pare-llvm")
class MemorySolverTraps(unittest.TestCase):
    """With memory modelled: a load reads what was stored, the final memories must agree, and
    the rewritten code may make no access the original does not make."""

    def setUp(self):
        self.isa = X86_64()

    def refused(self, before, after, live=ALL, assume=()):
        with self.assertRaises(Unprovable):
            self.isa.prove(code(*before), code(*after) if after else [], frozenset(live),
                           memory=True, assume=assume)

    def proved(self, before, after, live=ALL, assume=()):
        proof = self.isa.prove(code(*before), code(*after) if after else [], frozenset(live),
                               memory=True, assume=assume)
        self.assertEqual((proof["solvers"], proof["verdict"]), ("bitwuzla+z3", "unsat"))

    def test_a_load_reads_what_was_stored(self):
        store, load = "movq %rax,8(%rsp)", "movq 8(%rsp),%rdx"
        self.proved([store, load], [store, "movq %rax,%rdx"])
        self.refused([store, load], [store, "movq %rcx,%rdx"])             # another register
        self.refused([store, "movq 16(%rsp),%rdx"], [store, "movq %rax,%rdx"])   # another slot
        self.refused([store, "movq 9(%rsp),%rdx"], [store, "movq %rax,%rdx"])    # one byte off
        self.proved(["movq 8(%rsp),%rax", load], ["movq 8(%rsp),%rax", "movq %rax,%rdx"])
        self.proved([store, "movq 8(%rsp),%rax"], [store])                 # the same register

    def test_widths(self):
        self.refused(["movl %eax,8(%rsp)", "movq 8(%rsp),%rdx"], ["movl %eax,8(%rsp)", "movq %rax,%rdx"])
        self.refused(["movl %eax,8(%rsp)", "movl 8(%rsp),%eax"], ["movl %eax,8(%rsp)"])   # upper half
        self.proved(["movl %eax,8(%rsp)", "movl 8(%rsp),%edx"], ["movl %eax,8(%rsp)", "movl %eax,%edx"])
        self.refused(["movb %al,8(%rsp)", "movl 8(%rsp),%edx"], ["movb %al,8(%rsp)", "movzbl %al,%edx"])

    def test_a_store_in_between_that_overlaps(self):
        store, load = "movq %rax,8(%rsp)", "movq 8(%rsp),%rdx"
        for between in ("movb $0,10(%rsp)", "movb $0,15(%rsp)", "movl $0,5(%rsp)", "movq %rcx,8(%rsp)",
                        "movw $7,7(%rsp)"):
            with self.subTest(between=between):
                self.refused([store, between, load], [store, between, "movq %rax,%rdx"])
        for between in ("movb $0,7(%rsp)", "movb $0,16(%rsp)", "movq %rcx,16(%rsp)", "movl $0,4(%rsp)"):
            with self.subTest(between=between):
                self.proved([store, between, load], [store, between, "movq %rax,%rdx"])

    def test_a_store_through_another_pointer_may_alias(self):
        load, store = "movq (%rdi),%rax", "movq %rcx,(%rsi)"
        before = [load, store, "movq (%rdi),%rdx"]
        after = [load, store, "movq %rax,%rdx"]
        self.refused(before, after)
        # Only as a premise from outside (a private frame) may the two be taken apart.
        self.proved(before, after, assume=((1, 0),))
        self.refused(["movq %rax,8(%rsp)", store, "movq 8(%rsp),%rdx"],
                     ["movq %rax,8(%rsp)", store, "movq %rax,%rdx"])

    def test_stores_may_not_be_dropped_reordered_or_added(self):
        a, b = "movq %rax,8(%rsp)", "movq %rcx,16(%rsp)"
        self.refused([a, b], [a])                                           # a live store dropped
        self.refused([a, "movq %rcx,8(%rsp)"], ["movq %rcx,8(%rsp)", a])    # another order, one slot
        self.refused([a], [a, b])                                           # a store added
        self.refused([a], [])
        self.refused(["movq %rax,8(%rsp)"], ["movl %eax,8(%rsp)"])          # narrowed

    def test_no_access_may_be_added_or_moved(self):
        """What the original did not read or write, the rewrite may not touch: it could fault."""
        self.refused(["movq %rax,%rcx"], ["movq (%rdi),%rcx"])
        self.refused(["movq (%rdi),%rax"], ["movq 8(%rdi),%rax"])
        self.refused(["movq (%rdi),%rax", "movq %rax,%rcx"], ["movq (%rdi),%rax", "movq (%rdi),%rcx", "nop"])
        self.refused(["movq 8(%rsp),%rax"], ["movq 8(%rsp),%rax", "movq %rax,8(%rsp)"])
        self.refused(["movl 8(%rsp),%eax"], ["movq 8(%rsp),%rax"], NO_FLAGS - {"rax"})   # widened

    def test_a_load_that_nothing_covers_may_not_be_dropped(self):
        """Its value may be dead. Its fault is not."""
        self.refused(["movq (%rdi),%rax", "xorl %eax,%eax"], ["xorl %eax,%eax"])
        self.refused(["movq (%rdi),%rax", "movq 8(%rdi),%rax"], ["movq 8(%rdi),%rax"])

    def test_a_store_of_what_is_there_already_stays(self):
        """Reading a page does not show that it can be written."""
        self.refused(["movq 8(%rsp),%rax", "movq %rax,8(%rsp)"], ["movq 8(%rsp),%rax"])


# --- memory: traps for the formal model ------------------------------------------------------

@unittest.skipUnless(have_llvm() and antt.memory_available(), "needs pare-llvm, AnTT and the x86 model")
class MemoryFormalModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.isa = X86_64()
        cls.work = Path(tempfile.mkdtemp(prefix="pare-x86opt-antt-mem-"))

    def batch(self, cases):
        requests = [(code(*before), code(*after), self.isa.tracked(), dict(ALIGNED, **facts))
                    for before, after, facts in cases]
        return self.isa.certify_many(requests, self.work / self.id().rsplit(".", 1)[-1])

    def test_memory_certificates_have_no_axioms(self):
        store, load = "movq %rbx,0x28(%rsp)", "movq 0x28(%rsp),%rsi"
        results = self.batch([
            ([store, load], [store, "movq %rbx,%rsi"], {}),                       # store to load
            (["movq %rax,8(%rsp)", "movq 8(%rsp),%rax"], ["movq %rax,8(%rsp)"], {}),
            (["movq 8(%rsp),%rax", "movq 8(%rsp),%rcx"], ["movq 8(%rsp),%rax", "movq %rax,%rcx"], {}),
            (["movq 8(%rsp),%rax", "movq 8(%rsp),%rax"], ["movq 8(%rsp),%rax"], {}),   # repeated load
            (["movl %eax,0x24(%rsp)", "movl 0x24(%rsp),%edx"], ["movl %eax,0x24(%rsp)", "movl %eax,%edx"],
             {"bytes": 4}),
            (["movq -0x18(%rbp),%r9", "movq -0x18(%rbp),%r14"], ["movq -0x18(%rbp),%r9", "movq %r9,%r14"], {}),
        ])
        for cert in results:
            self.assertNotIsInstance(cert, Unprovable, cert)
            self.assertEqual((cert.axioms, cert.verdict, cert.universal), ("none", "accepted", True))
            self.assertEqual(cert.detail["strategy"], "memory")
            self.assertIn("each slot is aligned to its size", cert.detail["premises"])
            self.assertEqual(len(cert.theorem_sha256), 64)

    def test_model_refuses_wrong_memory_rewrites(self):
        """Put to the formal model alone, each of these must fail to check."""
        store = "movq %rax,8(%rsp)"
        results = self.batch([
            ([store, "movq 16(%rsp),%rcx"], [store, "movq %rax,%rcx"], {}),        # wrong offset
            ([store, "movq 8(%rsp),%rcx"], [store, "movq %rdx,%rcx"], {}),         # wrong register
            (["movl %eax,8(%rsp)", "movq 8(%rsp),%rcx"], ["movl %eax,8(%rsp)", "movq %rax,%rcx"], {}),
            ([store, "movb $0,10(%rsp)", "movq 8(%rsp),%rcx"],
             [store, "movb $0,10(%rsp)", "movq %rax,%rcx"], {}),                   # overlapping store
            ([store, "movq %rcx,8(%rsp)"], ["movq %rcx,8(%rsp)", store], {}),      # stores swapped
            ([store, "movq %rcx,16(%rsp)"], [store], {}),                          # live store dropped
            (["movq 8(%rsp),%rax", "movq 16(%rsp),%rcx"], ["movq 8(%rsp),%rax"], {}),   # load dropped
            (["movq 8(%rsp),%rsp", "movq 8(%rsp),%rcx"], ["movq 8(%rsp),%rsp", "movq %rsp,%rcx"], {}),
        ])
        for cert in results:
            self.assertIsInstance(cert, Unprovable)
            self.assertIn("antt:", str(cert))

    def test_no_certificate_without_the_premise_or_the_lemma(self):
        store, load = "movq %rax,8(%rsp)", "movq 8(%rsp),%rcx"
        unaligned, unsupported, byte = self.batch([
            ([store, load], [store, "movq %rax,%rcx"], {"aligned": False}),
            (["movq 8(%rsp),%rax", "addq 8(%rsp),%rcx"], ["movq 8(%rsp),%rax", "addq %rax,%rcx"], {}),
            (["movb %al,8(%rsp)", "movzbl 8(%rsp),%ecx"], ["movb %al,8(%rsp)", "movzbl %al,%ecx"], {"bytes": 1}),
        ])
        self.assertIn("not known to be aligned", str(unaligned))
        self.assertIn("no memory lemma", str(unsupported))
        self.assertIsInstance(byte, Unprovable)

    def test_theorem_states_the_premise_the_faults_and_the_memory(self):
        store, load, copy = code("movq %rax,8(%rsp)", "movq 8(%rsp),%rcx", "movq %rax,%rcx")
        job = self.isa.job([store, load], [store, copy], self.isa.tracked())
        shapes = ([self.isa.shape(store), self.isa.shape(load)], [self.isa.shape(store), self.isa.shape(copy)])
        text = antt.memory_theorem(job, shapes)
        self.assertIn("Bits.toNat (ea r.gpr (some rsp) none (8 # 64)) % 8 ≡ 0", text)   # the premise
        self.assertIn("(la57 : Bool) (w : World)", text)                   # every fault pattern
        self.assertIn("(m : Contents)", text)                               # every memory
        self.assertIn("user la57 r", text)
        self.assertIn("seen (vP r)", text)
        self.assertNotIn("axiom", text)
        prelude = antt.memory_sources()["Prelude"]
        self.assertIn("Contents-write m bytes", prelude)                    # a store changes memory
        self.assertNotIn("axiom", prelude + antt.memory_sources()["Mem"])


# --- memory: traps for the engine ------------------------------------------------------------

FRAME = ["subq $24,%rsp"]
LEAVE = ["addq $24,%rsp", "retq"]


@unittest.skipUnless(have_llvm(), "needs target/release/pare-llvm")
class MemoryEngineTraps(unittest.TestCase):
    def reload(self, body, **kwargs):
        return optimize(body, moves=("reload",), **kwargs)

    def untouched(self, body, **kwargs):
        optimizer, text = self.reload(body, **kwargs)
        self.assertIsNone(text, text)
        self.assertEqual(optimizer.stats["applied"], 0)
        return optimizer

    def test_forwards_a_stored_register_and_drops_a_repeated_load(self):
        optimizer, text = self.reload(FRAME + ["movq %rax,8(%rsp)", "addq %rsi,%rcx", "movq 8(%rsp),%rdx"] + LEAVE)
        self.assertEqual(optimizer.stats["applied_reload"], 1)
        self.assertTrue(kept(text, "movq %rax,%rdx") and kept(text, "movq %rax,8(%rsp)"))
        optimizer, text = self.reload(FRAME + ["movq 8(%rsp),%rax", "addq %rax,%rcx", "movq 8(%rsp),%rax"] + LEAVE)
        self.assertEqual((optimizer.stats["applied_reload"], optimizer.stats["instructions_removed"]), (1, 1))
        # A store to another slot of the frame is no obstacle: displacements tell them apart.
        optimizer, text = self.reload(["subq $40,%rsp", "movq %rax,8(%rsp)", "movq %rcx,16(%rsp)",
                                       "movb $1,7(%rsp)", "movq 8(%rsp),%rdx", "addq $40,%rsp", "retq"])
        self.assertEqual(optimizer.stats["applied_reload"], 1)
        # Past a conditional branch that was not taken, into a block with no other entry.
        optimizer, text = self.reload(FRAME + ["movq %rax,8(%rsp)", "testq %rcx,%rcx", "je .Lout",
                                               "movq 8(%rsp),%rdx", ".Lout:"] + LEAVE)
        self.assertEqual(optimizer.stats["applied_reload"], 1)

    def test_address_taken_stack_slot(self):
        self.untouched(FRAME + ["leaq 8(%rsp),%rdi", "movq %rax,8(%rsp)", "movq %rcx,(%rdi)",
                                "movq 8(%rsp),%rdx"] + LEAVE)
        # Taken at all is enough: through another slot's address, or by a copy of rsp.
        self.untouched(FRAME + ["leaq 16(%rsp),%rdi", "movq %rax,8(%rsp)", "movq %rcx,-8(%rdi)",
                                "movq 8(%rsp),%rdx"] + LEAVE)
        self.untouched(FRAME + ["movq %rsp,%rdi", "movq %rax,8(%rsp)", "movq %rcx,8(%rdi)",
                                "movq 8(%rsp),%rdx"] + LEAVE)

    def test_address_taken_on_another_path(self):
        """Taken in a loop body that jumps back above the store: taken on some path to it."""
        body = FRAME + [".Ltop:", "movq %rax,8(%rsp)", "movq %rcx,(%rdi)", "movq 8(%rsp),%rdx",
                        "leaq 8(%rsp),%rdi", "decq %rsi", "jne .Ltop"] + LEAVE
        self.untouched(body)

    def test_a_private_frame_is_out_of_reach_of_other_pointers(self):
        body = FRAME + ["movq %rax,8(%rsp)", "movq %rcx,(%rsi)", "movq 8(%rsp),%rdx"] + LEAVE
        optimizer, text = self.reload(body)
        self.assertEqual((optimizer.stats["applied_reload"], optimizer.stats["memory_assumed_apart"]), (1, 1))
        # Not so for a slot above where the stack pointer stood at entry: that is the caller's,
        # and a pointer argument may well point there.
        self.untouched(["movq %rax,8(%rsp)", "movq %rcx,(%rsi)", "movq 8(%rsp),%rdx", "retq"])
        self.untouched(["movq %rax,(%rsp)", "movq %rcx,(%rsi)", "movq (%rsp),%rdx", "retq"])

    def test_partial_overlap(self):
        for between in ("movb $0,10(%rsp)", "movl $0,12(%rsp)", "movw $0,7(%rsp)", "movq %rcx,1(%rsp)"):
            with self.subTest(between=between):
                self.untouched(FRAME + ["movq %rax,8(%rsp)", between, "movq 8(%rsp),%rdx"] + LEAVE)

    def test_unknown_pointers_may_alias(self):
        self.untouched(["movq (%rdi),%rax", "movq %rcx,(%rsi)", "movq (%rdi),%rdx", "retq"])
        self.untouched(["movq (%rdi),%rax", "movq %rcx,8(%rdi,%rsi)", "movq (%rdi),%rdx", "retq"])
        self.untouched(["movq (%rdi),%rax", "addq $1,(%rsi)", "movq (%rdi),%rdx", "retq"])

    def test_calls_keep_nothing(self):
        for call in ("callq other@PLT", "callq *%r11"):
            with self.subTest(call=call):
                self.untouched(FRAME + ["movq %rbx,8(%rsp)", call, "movq 8(%rsp),%rdx"] + LEAVE)
                self.untouched(["movq (%rbx),%r12", call, "movq (%rbx),%r13", "retq"])

    def test_a_moved_stack_pointer_names_another_slot(self):
        store, load = "movq %rax,8(%rsp)", "movq 8(%rsp),%rdx"
        self.untouched([store, "pushq %rbx", load, "popq %rbx", "retq"])
        self.untouched([store, "subq $8,%rsp", load, "addq $8,%rsp", "retq"])
        self.untouched(["pushq %rbx", store, "popq %rbx", load, "retq"])
        # Moved by what is not a constant: nothing is known afterwards.
        self.untouched(FRAME + [store, "andq $-16,%rsp", load, "retq"])
        self.untouched(FRAME + [store, "subq %rcx,%rsp", load, "retq"])

    def test_below_the_red_zone_nothing_lasts(self):
        self.untouched(["movq %rax,-8(%rsp)", "addq $256,%rsp", "subq $256,%rsp", "movq -8(%rsp),%rdx", "retq"])
        self.untouched(["movq %rax,-200(%rsp)", "movq -200(%rsp),%rdx", "retq"])
        optimizer, text = self.reload(["movq %rax,-8(%rsp)", "addq %rsi,%rcx", "movq -8(%rsp),%rdx", "retq"])
        self.assertEqual(optimizer.stats["applied_reload"], 1)        # inside it, a leaf may rely on it

    def test_the_register_or_the_address_changed(self):
        self.untouched(FRAME + ["movq %rax,8(%rsp)", "movq %rcx,%rax", "movq 8(%rsp),%rdx"] + LEAVE)
        self.untouched(FRAME + ["movq %rax,8(%rsp)", "incl %eax", "movq 8(%rsp),%rdx"] + LEAVE)
        self.untouched(["movq (%rdi),%rax", "addq $8,%rdi", "movq (%rdi),%rdx", "retq"])
        self.untouched(["movq (%rdi,%rsi,8),%rax", "incq %rsi", "movq (%rdi,%rsi,8),%rdx", "retq"])
        self.untouched(["movq (%rax),%rax", "movq (%rax),%rdx", "retq"])

    def test_widths_must_match(self):
        self.untouched(FRAME + ["movl %eax,8(%rsp)", "movq 8(%rsp),%rdx"] + LEAVE)
        self.untouched(FRAME + ["movq %rax,8(%rsp)", "movl 8(%rsp),%edx"] + LEAVE)
        self.untouched(FRAME + ["movl %eax,8(%rsp)", "movl 8(%rsp),%eax"] + LEAVE)   # clears the upper half
        self.untouched(FRAME + ["movb %al,8(%rsp)", "movq 8(%rsp),%rdx"] + LEAVE)

    def test_facts_do_not_cross_a_label(self):
        self.untouched(FRAME + ["movq %rax,8(%rsp)", "testq %rcx,%rcx", ".Ljoin:", "movq 8(%rsp),%rdx",
                                "decq %rcx", "jne .Ljoin"] + LEAVE)
        # In a function with an indirect jump, no label has a known stack depth.
        self.untouched(FRAME + ["jmpq *%rdi", ".Ltarget:", "movq %rax,8(%rsp)", "movq 8(%rsp),%rdx"] + LEAVE)

    def test_barriers(self):
        for between in ("xchgq %rcx,(%rsi)", "mfence", "stosb %al,%es:(%rdi)", "vmovdqu %xmm0,(%rsp)",
                        "syscall", "cpuid"):
            with self.subTest(between=between):
                self.untouched(FRAME + ["movq %rbx,8(%rsp)", between, "movq 8(%rsp),%rdx"] + LEAVE)
        # A locked instruction keeps the whole function out of the optimizer's hands.
        text = function(FRAME + ["movq %rbx,8(%rsp)", "lock", "addq $1,(%rdi)", "movq 8(%rsp),%rdx"] + LEAVE)
        optimizer = Optimizer(X86_64(), Memory(), certificates="smt", use_cost=False, rounds=1)
        self.assertIsNone(optimizer.run(text, assemble(text), assemble, lambda s: frozenset()))

    def test_volatile_atomic_and_inline_assembly_functions_are_left_alone(self):
        """Machine code does not show which loads are volatile. The IR does."""
        ir = "\n".join([
            'define void @plain(ptr %p) #0 {', '  %v = load i64, ptr %p, align 8', '  ret void', '}',
            'define void @vol(ptr %p) #0 {', '  %v = load volatile i64, ptr %p, align 8', '  ret void', '}',
            'define void @rmw(ptr %p) #0 {', '  %v = atomicrmw add ptr %p, i64 1 seq_cst', '  ret void', '}',
            'define void @ordered(ptr %p) #0 {', '  %v = load atomic i64, ptr %p acquire, align 8', '  ret void', '}',
            'define void @fenced() #0 {', '  fence seq_cst', '  ret void', '}',
            'define void @raw() #0 {', '  call void asm "nop", ""()', '  ret void', '}',
            'define void @"atomic_fence_volatile_asm"(ptr %p) #0 {', '  call void @volatile.fence(ptr %p)',
            '  ret void', '}', ""])
        ordinary = driver.ordinary_memory(ir)
        self.assertEqual({k for k, v in ordinary.items() if v}, {"plain", "atomic_fence_volatile_asm"})
        self.assertEqual({k for k, v in ordinary.items() if not v}, {"vol", "rmw", "ordered", "fenced", "raw"})
        body = FRAME + ["movq %rax,8(%rsp)", "movq 8(%rsp),%rdx"] + LEAVE
        text = function(body)
        for known, expected in ((True, 1), (False, 0)):
            optimizer = Optimizer(X86_64(), Memory(), certificates="smt", use_cost=False, rounds=1,
                                  ordinary=lambda name, known=known: known)
            optimizer.run(text, assemble(text), assemble, lambda s: frozenset())
            self.assertEqual(optimizer.stats["applied_reload"], expected)

    def test_a_load_is_never_introduced(self):
        """A backend that suggests reading other memory instead: refused before any solver, or
        by the rule that the rewrite makes no access the original did not."""
        class Wrong(X86_64):
            def reload(self, insn, holder):
                return code("movq (%rsi),%rdx")[0]

        for between in ([], ["addq %rsi,%rcx"]):
            body = FRAME + ["movq %rax,8(%rsp)"] + between + ["movq 8(%rsp),%rdx"] + LEAVE
            optimizer = self.untouched(body, isa=Wrong())
            self.assertEqual(optimizer.stats["smt_proved"], 0)
            self.assertGreaterEqual(optimizer.stats["rejected_new_read"] + optimizer.stats["smt_refuted"], 1)

    def test_wrong_register_suggestions_die_in_the_solvers(self):
        class Wrong(X86_64):
            def reload(self, insn, holder):
                return code("movq %rcx,%rdx")[0]

        optimizer = self.untouched(FRAME + ["movq %rax,8(%rsp)", "addq %rcx,%rsi", "movq 8(%rsp),%rdx"] + LEAVE,
                                   isa=Wrong())
        self.assertEqual((optimizer.stats["smt_proved"], optimizer.stats["smt_refuted_reload"]), (0, 1))

    def test_an_unaligned_slot_is_proved_and_not_certified(self):
        body = FRAME + ["movq %rax,3(%rsp)", "movq 3(%rsp),%rdx"] + LEAVE
        optimizer, text = self.reload(body)                              # the solvers alone: yes
        self.assertEqual(optimizer.stats["applied_reload"], 1)
        if antt.memory_available():
            optimizer = self.untouched(body, certificates="antt")        # the formal model: no premise
            self.assertEqual((optimizer.stats["smt_proved_reload"], optimizer.stats["refused_reload"]), (1, 1))

    @unittest.skipUnless(antt.memory_available(), "needs AnTT and the x86 model")
    def test_end_to_end_with_memory_certificates(self):
        body = FRAME + ["movq %rdi,8(%rsp)", "addq %rsi,%rdx", "movq 8(%rsp),%rax", "movq 8(%rsp),%rcx"] + LEAVE
        optimizer, text = optimize(body, certificates="antt", moves=("reload",), rounds=2)
        self.assertEqual(optimizer.stats["applied_without_certificate"], 0)
        self.assertEqual(optimizer.stats["applied_reload"], 2)
        self.assertTrue(kept(text, "movq %rdi,%rax") and kept(text, "movq %rdi,8(%rsp)"))
        for rewrite in optimizer.rewrites:
            for obligation in rewrite["obligations"]:
                self.assertEqual((obligation["certificate"], obligation["axioms"], obligation["strategy"]),
                                 ("accepted", "none", "memory"))
                self.assertEqual(obligation["smt"]["solvers"], "bitwuzla+z3")


# --- layout: alignment filler ----------------------------------------------------------------

@unittest.skipUnless(have_llvm(), "needs target/release/pare-llvm")
class LayoutTraps(unittest.TestCase):
    """Shorter code ahead of an aligned label that is fallen into makes the assembler put in
    filler that runs. A rewrite is not worth that unless the block that runs it lost as much."""

    LOOP = [".p2align 4", ".Lloop:", "subq $1,%rcx", "jne .Lloop"]

    def test_filler_on_a_running_path_declines_the_rewrite(self):
        # The dead compare sits in a block ahead of the one that falls into the loop. Sixteen
        # bytes lead up to the label, so the original needs no filler there.
        body = ["cmpq %rsi,%rdi", "addq %rsi,%rdi", "jne .Lskip", "movq %rdi,%rax", "movl $1,%ecx",
                *self.LOOP, ".Lskip:", "retq"]
        text = function(body)
        view = bind(Assembly(text).functions[0], Obj(assemble(text)), X86_64())
        self.assertEqual(view.fills, [(0, 5)])
        optimizer, new = optimize(body, isa=X86_64(flags_dead_at_exit=True))
        self.assertIsNone(new)
        self.assertEqual((optimizer.stats["declined_alignment"], optimizer.stats["applied"]), (1, 0))
        self.assertEqual(optimizer.stats["units_failed_validation"], 0)

    def test_filler_is_paid_for_by_the_block_that_runs_it(self):
        body = ["addq %rsi,%rdi", "jne .Lskip", "cmpq %rsi,%rdi", "movq %rdi,%rax", "movl $1,%ecx",
                *self.LOOP, ".Lskip:", "retq"]
        optimizer, new = optimize(body, isa=X86_64(flags_dead_at_exit=True))
        self.assertEqual((optimizer.stats["declined_alignment"], optimizer.stats["applied_dead"]), (0, 1))
        again = bind(Assembly(new).functions[0], Obj(assemble(new)), X86_64())
        self.assertEqual(again.fills[0][0], 1)          # one filler instruction for one removed

    def test_an_unreachable_gap_absorbs_the_change(self):
        """After a jump nothing falls through: the layout behind it is put back for nothing."""
        body = ["cmpq %rsi,%rdi", "addq %rsi,%rdi", "jmp .Lloop", *self.LOOP, "movq %rdi,%rax", "retq"]
        text = function(body)
        before = Obj(assemble(text)).function("f")[0].data
        optimizer, new = optimize(body, isa=X86_64(flags_dead_at_exit=True))
        self.assertEqual((optimizer.stats["applied_dead"], optimizer.stats["declined_alignment"]), (1, 0))
        self.assertGreaterEqual(optimizer.stats["layout_pins"], 1)
        after = Obj(assemble(new)).function("f")[0].data
        self.assertEqual(len(before), len(after))
        self.assertEqual(before[16:], after[16:])       # the loop and all behind it: byte for byte
        self.assertIn(".org\t8, 0xcc", new)

    def test_a_short_jump_that_would_have_to_grow_keeps_the_gap_unpinned(self):
        # A short jump from the shifted stretch to just within reach behind the gap: restoring
        # the layout at the gap would push its target out of reach.
        registers = ("rcx", "rdx", "rbx", "rbp", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
        filler = [f"movabsq $0x1122334455667788,%{r}" for r in registers]      # 120 bytes, all live
        body = ["cmpq %rsi,%rdi", "addq %rsi,%rdi", "je .Lfar", "jmp .Lnext", ".Lnext:", *filler,
                "nop", "nop", "nop", ".Lfar:", "movq %rdi,%rax", "retq"]
        optimizer, new = optimize(body, isa=X86_64(flags_dead_at_exit=True))
        self.assertEqual(optimizer.stats["units_failed_validation"], 0)
        self.assertEqual((optimizer.stats["applied_dead"], optimizer.stats["layout_pins"]), (1, 0))
        # One byte more room and the gap can be pinned.
        optimizer, new = optimize(body[:-5] + body[-4:], isa=X86_64(flags_dead_at_exit=True))
        self.assertEqual((optimizer.stats["applied_dead"], optimizer.stats["layout_pins"]), (1, 1))

    def test_a_rewrite_that_makes_code_longer_is_not_taken(self):
        class Longer(X86_64):
            def fuse(self, a, b):
                return code("leaq 0x12345678(%rdi,%rsi),%rax")       # eight bytes for six

        optimizer, new = optimize(["movq %rdi,%rax", "addq %rsi,%rax", "xorl %ecx,%ecx", "retq"],
                                  moves=("fuse",), isa=Longer())
        self.assertIsNone(new)


# --- compile time: what is kept between builds ------------------------------------------------

@unittest.skipUnless(have_llvm(), "needs target/release/pare-llvm")
class KeptBetweenBuilds(unittest.TestCase):
    BODY = ["cmpq %rsi,%rdi", "leaq (%rdi,%rdx),%rax", "addq $16,%rax", "movq %rax,%rcx",
            "addq %rcx,%rsi", "xorl %ecx,%ecx", "movq %rsi,%rax", "retq"]

    def setUp(self):
        self.old = os.environ.get("PARE_CACHE")
        os.environ["PARE_CACHE"] = tempfile.mkdtemp(prefix="pare-x86opt-memo-")
        memo.forget()

    def tearDown(self):
        memo.save_all()
        memo.forget()
        if self.old is None:
            os.environ.pop("PARE_CACHE", None)
        else:
            os.environ["PARE_CACHE"] = self.old

    def build(self, **kwargs):
        optimizer, text = optimize(self.BODY, **kwargs)
        memo.save_all()
        memo.forget()           # the next build is another process
        return optimizer, text

    def test_verdicts_are_kept_and_give_the_same_result(self):
        first, text = self.build()
        self.assertGreater(first.stats["smt_queries"] + first.stats["refuted_by_execution"], 0)
        again, same = self.build()
        self.assertEqual((again.stats["smt_queries"], again.stats["refuted_by_execution"]), (0, 0))
        self.assertGreater(again.stats["smt_kept_proved"], 0)
        self.assertEqual(text, same)
        self.assertEqual(first.stats["applied"], again.stats["applied"])

    def test_a_change_of_semantics_starts_from_nothing(self):
        class Changed(X86_64):
            def semantics_id(self):
                return b"another semantics"

        self.build()
        other, _ = self.build(isa=Changed())
        self.assertGreater(other.stats["smt_queries"] + other.stats["refuted_by_execution"], 0)
        self.assertEqual(other.stats["smt_kept_proved"], 0)

    def test_only_refusals_may_be_kept(self):
        first, _ = self.build()
        text = function(self.BODY)
        optimizer = Optimizer(X86_64(), Memory(), certificates="smt", use_cost=False, rounds=1,
                              verdicts="refuted")
        optimizer.run(text, assemble(text), assemble, lambda s: frozenset())
        self.assertEqual(optimizer.stats["smt_kept_proved"], 0)            # proofs are made again
        self.assertEqual(optimizer.stats["smt_proved"], first.stats["smt_proved"])
        optimizer = Optimizer(X86_64(), Memory(), certificates="smt", use_cost=False, rounds=1,
                              verdicts="off")
        optimizer.run(text, assemble(text), assemble, lambda s: frozenset())
        self.assertEqual(optimizer.stats["smt_kept_proved"] + optimizer.stats["smt_kept_refuted"], 0)

    def test_a_table_is_its_name_and_its_salt(self):
        one = memo.table("smt", b"salt one")
        one.put(b"key", ("proved", {"ms": 1}))
        memo.save_all()
        memo.forget()
        self.assertEqual(memo.table("smt", b"salt one").get(b"key"), ("proved", {"ms": 1}))
        self.assertIsNone(memo.table("smt", b"salt two").get(b"key"))
        self.assertIsNone(memo.table("info", b"salt one").get(b"key"))
        os.environ["PARE_X86OPT_MEMO"] = "0"
        try:
            memo.forget()
            self.assertIsNone(memo.table("smt", b"salt one").get(b"key"))     # nothing read from disk
        finally:
            del os.environ["PARE_X86OPT_MEMO"]

    def test_facts_about_an_instruction_survive_the_round_trip(self):
        from pare_x86opt import x86
        insns = code("shlq %cl,%rax", "movq 8(%rsp),%rax", "movl %ecx,(%rdi,%rsi,4)", "jmp .+2", "retq")
        fresh = [x86._facts(i.raw) for i in insns]
        table = memo.table("info", b"round trip")
        for i, info in zip(insns, fresh):
            table.put(i.raw, info)
        memo.save_all()
        memo.forget()
        table = memo.table("info", b"round trip")
        self.assertEqual([table.get(i.raw) for i in insns], fresh)
        self.assertFalse(fresh[0].kills & set(sem.FLAGS))                  # still certain kills only
        self.assertEqual(fresh[1].transfer, ("load", "rax", 8, True))
        self.assertEqual(fresh[2].transfer, ("store", "rcx", 4, False))
        self.assertTrue(fresh[3].terminal and fresh[3].reach == (-128, 127) and fresh[4].terminal)


@unittest.skipUnless(have_llvm() and x86native.machine() is not None, "needs pare-llvm and an x86-64 host")
class ExecutionPrefilter(unittest.TestCase):
    """Running both sides on this processor can refuse a candidate early. It can never admit one."""

    def setUp(self):
        self.isa = X86_64()

    def differ(self, before, after, live=ALL):
        return self.isa.differ(code(*before), code(*after) if after else [], frozenset(live))

    def test_a_difference_is_found(self):
        self.assertTrue(self.differ(["addq $1,%rax"], ["addq $2,%rax"]))
        self.assertTrue(self.differ(["cmpq %rsi,%rdi"], [], {"zf"}))
        self.assertTrue(self.differ(["movl %eax,%eax"], []))
        self.assertFalse(self.differ(["cmpq %rsi,%rdi"], [], NO_FLAGS))
        self.assertFalse(self.differ(["leaq (%rdi,%rdx),%rax", "addq $16,%rax"], ["leaq 16(%rdi,%rdx),%rax"],
                                     NO_FLAGS))

    def test_loads_read_private_slots_not_where_registers_point(self):
        """Every register holds a random value. A load through one would fault at once."""
        for _ in range(20):
            self.assertTrue(self.differ(["movq (%rdi),%rax", "addq $1,%rax"], ["movq (%rdi),%rax", "addq $2,%rax"]))
            self.assertFalse(self.differ(["movq 8(%rsp),%rax", "cmpq (%rsi,%rdx,8),%rax", "movq 8(%rsp),%rcx"],
                                         ["movq 8(%rsp),%rax", "cmpq (%rsi,%rdx,8),%rax", "movq 8(%rsp),%rcx"]))

    def test_what_cannot_be_run_safely_is_not_run(self):
        self.assertFalse(self.differ(["addq $8,%rsp"], ["addq $16,%rsp"]))        # the stack pointer
        self.assertFalse(self.differ(["movq %rax,%rsp"], ["movq %rcx,%rsp"]))
        infos = [self.isa.info(i) for i in code("movq %rax,(%rdi)", "pushq %rax", "callq *%rax", "divq %rcx")]
        for info in infos:
            self.assertFalse(x86native.runnable([info]), info.text)

    def test_it_never_refuses_what_both_solvers_prove(self):
        store = Store(cache=Path(tempfile.mkdtemp()) / "none.json")
        for record in store.fixed.values():
            before = [decode_one(bytes.fromhex(h)) for h in record["before"]]
            after = [decode_one(bytes.fromhex(h)) for h in record["after"]]
            if record.get("memory"):
                continue
            self.assertFalse(self.isa.differ(before, after, frozenset(record["live_out"])), record["asm_before"])


# --- plumbing --------------------------------------------------------------------------------

@unittest.skipUnless(have_llvm(), "needs target/release/pare-llvm")
class Plumbing(unittest.TestCase):
    def test_assembly_round_trip_is_identical(self):
        text = function(["cmpq %rsi,%rdi", "jne .L1", "leaq (%rdi,%rsi),%rax", "retq", ".p2align 4",
                         ".L1:", "movl $external, %eax", "callq other@PLT", "retq"])
        first = assemble(text)
        self.assertEqual(differing_sections(Obj(first), Obj(assemble(text))), [])

    def test_bind_matches_lines_to_bytes_across_padding(self):
        text = function(["cmpq %rsi,%rdi", "jne .L1", "retq", ".p2align 4", ".L1:", "nop", "movl $1,%eax",
                         "data16", "leaq (%rdi),%rax", "retq"])
        view = bind(Assembly(text).functions[0], Obj(assemble(text)), X86_64())
        analyse(view, X86_64())
        self.assertEqual([b.info.text.split()[0] for b in view.bound],
                         ["cmpq", "jne", "retq", "nop", "movl", "leaq", "retq"])
        self.assertTrue(view.bound[5].pinned)

    def test_backend_registry(self):
        self.assertIsInstance(backend_for_triple("x86_64-unknown-linux-gnu"), X86_64)
        for triple in ("aarch64-unknown-linux-gnu", "riscv64gc-unknown-linux-gnu"):
            with self.assertRaises(ValueError):
                backend_for_triple(triple)

    def test_committed_certificates_hold(self):
        """Every certificate shipped with the compiler is about real instructions and is
        re-proved by both solvers. With AnTT present the accepted ones are re-checked too."""
        store = Store(cache=Path(tempfile.mkdtemp()) / "none.json")
        isa = X86_64()
        accepted = []
        for key, record in store.fixed.items():
            before = [decode_one(bytes.fromhex(h)) for h in record["before"]]
            after = [decode_one(bytes.fromhex(h)) for h in record["after"]]
            live = frozenset(record["live_out"])
            facts = record.get("memory")
            self.assertEqual(isa.cert_key(before, after, live, facts), key)
            isa.prove(before, after, live, memory=bool(facts))
            if record["verdict"] == "accepted":
                self.assertEqual((record["axioms"], record["universal"]), ("none", True))
                accepted.append((before, after, live, facts) if facts else (before, after, live))
        if accepted and antt.available() and os.getenv("PARE_X86OPT_SKIP_RECHECK") != "1":
            for cert in isa.certify_many(accepted, Path(tempfile.mkdtemp(prefix="pare-x86opt-recheck-"))):
                self.assertNotIsInstance(cert, Unprovable, cert)
        if COMMITTED.is_file():
            self.assertGreater(len(accepted), 0)


if __name__ == "__main__":
    unittest.main()
