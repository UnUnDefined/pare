#!/usr/bin/env python3
"""Tests and adversarial traps for the proof-carrying machine-code optimizer.

Three layers are exercised separately, because each must hold on its own:

- the bit-vector semantics, against this machine's processor and against both solvers;
- certificates, against Anthropic's formal x86 model in AnTT (skipped where it is absent);
- the engine, on assembly put through the compiler's own assembler.

A trap is a rewrite that looks profitable and is wrong, or a situation in which a sound
rewrite must still not be made. Every trap asserts a refusal.
"""
import ctypes
import mmap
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

from pare_x86opt import antt, uica  # noqa: E402
from pare_x86opt import x86sem as sem  # noqa: E402
from pare_x86opt.asmfile import Assembly, module_asm  # noqa: E402
from pare_x86opt.elfobj import Obj, differing_sections  # noqa: E402
from pare_x86opt.engine import Optimizer, Skip, analyse, bind  # noqa: E402
from pare_x86opt.isa import Unprovable, backend_for_triple  # noqa: E402
from pare_x86opt.store import COMMITTED, Memory, Store  # noqa: E402
from pare_x86opt.x86 import X86_64, decode_one  # noqa: E402

PARE_LLVM = Path(os.getenv("PARE_BIN_DIR", ROOT / "target/release")) / "pare-llvm"
HOST = set(Path("/proc/cpuinfo").read_text().split("flags", 1)[-1].split("\n", 1)[0].split()) \
    if Path("/proc/cpuinfo").exists() else set()
EVERY = "+bmi,+bmi2,+lzcnt,+popcnt,+adx,+movbe,+avx2"
ALL = frozenset(sem.GPRS) | frozenset(sem.FLAGS)
NO_FLAGS = frozenset(sem.GPRS)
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

class Native:
    """Run one instruction on this machine from a chosen register and flag state."""

    ORDER = sem.GPRS

    def __init__(self):
        self.memory = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
        self.base = ctypes.addressof(ctypes.c_char.from_buffer(self.memory))

    def stub(self, body):
        R = ic.Register
        regs = [R.RAX, R.RCX, R.RDX, R.RBX, None, R.RBP, R.RSI, R.RDI,
                R.R8, R.R9, R.R10, R.R11, R.R12, R.R13, R.R14, R.R15]
        enc = ic.Encoder(64)
        out = bytearray()

        def emit(ins):
            enc.encode(ins, 0)
            out.extend(enc.take_buffer())

        def slot(i):
            return ic.MemoryOperand(base=R.RDI, displ=8 * i, displ_size=1)

        saved = (R.RBX, R.RBP, R.R12, R.R13, R.R14, R.R15)
        for r in saved:
            emit(ic.Instruction.create_reg(ic.Code.PUSH_R64, r))
        emit(ic.Instruction.create_reg(ic.Code.PUSH_R64, R.RDI))             # the state pointer
        emit(ic.Instruction.create_mem(ic.Code.PUSH_RM64, slot(16)))
        emit(ic.Instruction.create(ic.Code.POPFQ))
        for i, r in enumerate(regs):
            if r not in (None, R.RDI):
                emit(ic.Instruction.create_reg_mem(ic.Code.MOV_R64_RM64, r, slot(i)))
        emit(ic.Instruction.create_reg_mem(ic.Code.MOV_R64_RM64, R.RDI, slot(7)))
        out.extend(body)
        # Nothing below touches the flags until they are saved.
        top = ic.MemoryOperand(base=R.RSP)
        emit(ic.Instruction.create_mem_reg(ic.Code.XCHG_RM64_R64, top, R.RDI))
        for i, r in enumerate(regs):
            if r not in (None, R.RDI):
                emit(ic.Instruction.create_mem_reg(ic.Code.MOV_RM64_R64, slot(i), r))
        emit(ic.Instruction.create(ic.Code.PUSHFQ))
        emit(ic.Instruction.create_reg(ic.Code.POP_R64, R.RAX))
        emit(ic.Instruction.create_mem_reg(ic.Code.MOV_RM64_R64, slot(17), R.RAX))
        emit(ic.Instruction.create_reg(ic.Code.POP_R64, R.RAX))              # the body's RDI
        emit(ic.Instruction.create_mem_reg(ic.Code.MOV_RM64_R64, slot(7), R.RAX))
        for r in reversed(saved):
            emit(ic.Instruction.create_reg(ic.Code.POP_R64, r))
        emit(ic.Instruction.create(ic.Code.RETNQ))
        return bytes(out)

    BITS = {"cf": 0, "pf": 2, "af": 4, "zf": 6, "sf": 7, "of": 11}

    def run(self, body, registers, flags):
        stub = self.stub(body)
        self.memory.seek(0)
        self.memory.write(stub)
        state = (ctypes.c_uint64 * 18)()
        for i, name in enumerate(self.ORDER):
            state[i] = registers[name]
        state[16] = 0x202 | sum(1 << self.BITS[f] for f in flags if flags[f])
        ctypes.CFUNCTYPE(None, ctypes.c_void_p)(self.base)(ctypes.addressof(state))
        out = {name: state[i] for i, name in enumerate(self.ORDER)}
        return out, {f: bool(state[17] >> bit & 1) for f, bit in self.BITS.items()}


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
        self.assertEqual(set(strategies) - {"refl"}, {"simp", "omega"})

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

    def test_what_the_model_cannot_decide_is_refused_not_assumed(self):
        """True, and proved by both solvers, but bitwise: no certificate, so no rewrite."""
        cases = [(["andb %r9b,%cl", "testb %cl,%cl"], ["andb %r9b,%cl"], ALL - {"af"}),
                 (["xorl %eax,%eax", "testl %eax,%eax"], ["xorl %eax,%eax"], ALL - {"af"})]
        for before, after, live in cases:
            self.isa.prove(code(*before), code(*after), frozenset(live))
        for cert in self.batch(cases):
            self.assertIsInstance(cert, Unprovable)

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
        body = ["movq (%rdi),%rax", "movq (%rdi),%rax", "cmpl $0,(%rsi)", "movq %rax,(%rdx)",
                "movq %rax,(%rdx)", "xorl %eax,%eax", "addq $1,%rax", "retq"]
        optimizer, text = optimize(body, isa=X86_64(flags_dead_at_exit=True))
        self.assertIsNone(text)
        self.assertEqual(optimizer.stats["applied"], 0)

    def test_stack_and_red_zone_code_is_left_alone(self):
        body = ["movq %rdi,-8(%rsp)", "leaq -8(%rsp),%rax", "leaq -8(%rsp),%rax", "subq $24,%rsp",
                "addq $24,%rsp", "movq -8(%rsp),%rax", "retq"]
        optimizer, text = optimize(body, isa=X86_64(flags_dead_at_exit=True))
        self.assertIsNone(text)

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
            self.assertEqual(isa.cert_key(before, after, live), key)
            isa.prove(before, after, live)
            if record["verdict"] == "accepted":
                self.assertEqual((record["axioms"], record["universal"]), ("none", True))
                accepted.append((before, after, live))
        if accepted and antt.available() and os.getenv("PARE_X86OPT_SKIP_RECHECK") != "1":
            for cert in isa.certify_many(accepted, Path(tempfile.mkdtemp(prefix="pare-x86opt-recheck-"))):
                self.assertNotIsInstance(cert, Unprovable, cert)
        if COMMITTED.is_file():
            self.assertGreater(len(accepted), 0)


if __name__ == "__main__":
    unittest.main()
