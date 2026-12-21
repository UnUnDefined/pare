"""Running register-only instruction sequences on this machine's own processor.

Two uses. The tests compare the bit-vector semantics with the hardware. And the
optimizer asks, before it calls the solvers: do these two sequences already differ on
some concrete state? Most candidates do, and a handful of executions says so in
microseconds where the solvers take milliseconds.

The second use can only refuse. A difference seen here drops the candidate; no
difference sends it on to both solvers and to the formal model exactly as before. So a
mistake in this file can lose a rewrite and cannot admit one.

Only sequences of modelled instructions that store nothing, leave the stack pointer
alone and do not branch are run, and only if this processor has every feature they need.
A load is not made from wherever its registers happen to point: its memory operand is
re-encoded to read a slot of our own, the k-th load of either sequence the k-th slot,
which is the solvers' own convention (a load is a value shared by position, and that the
two sequences load from equal addresses is theirs to prove). Anything else is declined,
and the caller goes to the solvers.
"""

import ctypes
import mmap
import os
from pathlib import Path
import platform
import random

import iced_x86 as ic

from . import x86sem as sem

ORDER = sem.GPRS
BITS = {"cf": 0, "pf": 2, "af": 4, "zf": 6, "sf": 7, "of": 11}
STATUS_MASK = sum(1 << b for b in BITS.values())
# iced's name for a CPUID feature -> its flag in /proc/cpuinfo. Baseline features need none.
HOST_FLAG = {"BMI1": "bmi1", "BMI2": "bmi2", "LZCNT": "abm", "POPCNT": "popcnt", "ADX": "adx",
             "MOVBE": "movbe", "CMOV": "cmov"}
BASELINE = {"INTEL8086", "INTEL186", "INTEL286", "INTEL386", "INTEL486", "X64"}
CORNERS = (0, 1, 2, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000,
           0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 1 << 32, (1 << 63) - 1, 1 << 63, (1 << 64) - 1)


def _stub_parts():
    """Code before and after the body: load every register and the flags from the state
    block that RDI points to, and store them back. RSP is the caller's throughout."""
    R = ic.Register
    regs = [R.RAX, R.RCX, R.RDX, R.RBX, None, R.RBP, R.RSI, R.RDI,
            R.R8, R.R9, R.R10, R.R11, R.R12, R.R13, R.R14, R.R15]
    enc = ic.Encoder(64)

    def emit(out, ins):
        enc.encode(ins, 0)
        out.extend(enc.take_buffer())

    def slot(i):
        return ic.MemoryOperand(base=R.RDI, displ=8 * i, displ_size=1)

    saved = (R.RBX, R.RBP, R.R12, R.R13, R.R14, R.R15)
    head, tail = bytearray(), bytearray()
    for r in saved:
        emit(head, ic.Instruction.create_reg(ic.Code.PUSH_R64, r))
    emit(head, ic.Instruction.create_reg(ic.Code.PUSH_R64, R.RDI))             # the state pointer
    emit(head, ic.Instruction.create_mem(ic.Code.PUSH_RM64, slot(16)))
    emit(head, ic.Instruction.create(ic.Code.POPFQ))
    for i, r in enumerate(regs):
        if r not in (None, R.RDI):
            emit(head, ic.Instruction.create_reg_mem(ic.Code.MOV_R64_RM64, r, slot(i)))
    emit(head, ic.Instruction.create_reg_mem(ic.Code.MOV_R64_RM64, R.RDI, slot(7)))
    # Nothing below touches the flags until they are saved.
    top = ic.MemoryOperand(base=R.RSP)
    emit(tail, ic.Instruction.create_mem_reg(ic.Code.XCHG_RM64_R64, top, R.RDI))
    for i, r in enumerate(regs):
        if r not in (None, R.RDI):
            emit(tail, ic.Instruction.create_mem_reg(ic.Code.MOV_RM64_R64, slot(i), r))
    emit(tail, ic.Instruction.create(ic.Code.PUSHFQ))
    emit(tail, ic.Instruction.create_reg(ic.Code.POP_R64, R.RAX))
    emit(tail, ic.Instruction.create_mem_reg(ic.Code.MOV_RM64_R64, slot(17), R.RAX))
    emit(tail, ic.Instruction.create_reg(ic.Code.POP_R64, R.RAX))              # the body's RDI
    emit(tail, ic.Instruction.create_mem_reg(ic.Code.MOV_RM64_R64, slot(7), R.RAX))
    for r in reversed(saved):
        emit(tail, ic.Instruction.create_reg(ic.Code.POP_R64, r))
    emit(tail, ic.Instruction.create(ic.Code.RETNQ))
    return bytes(head), bytes(tail)


class Native:
    """Run a register-only body on this machine from a chosen register and flag state."""

    ORDER = ORDER
    BITS = BITS
    SIZE = 1 << 16
    DATA = 1 << 15          # where the slots that loads are pointed at begin
    SLOTS = 32

    def __init__(self):
        self.memory = mmap.mmap(-1, self.SIZE, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
        self.base = ctypes.addressof(ctypes.c_char.from_buffer(self.memory))
        self.head, self.tail = _stub_parts()
        self.entry = self.base + len(self.head)         # where a body starts
        self.slots = (ctypes.c_uint64 * (2 * self.SLOTS)).from_buffer(self.memory, self.DATA)
        self.call = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(self.base)
        self.state = (ctypes.c_uint64 * 18)()
        self.pointer = ctypes.addressof(self.state)
        self.loaded = None

    def load(self, body):
        if body is not self.loaded:
            code = self.head + body + self.tail
            if len(code) > self.DATA:
                raise ValueError("body too long")
            self.memory.seek(0)
            self.memory.write(code)
            self.loaded = body

    def raw(self, body, values, flag_word):
        """`values`: sixteen register values in ORDER. Returns (values, flag word) after."""
        self.load(body)
        state = self.state
        state[0:16] = values
        state[16] = flag_word
        self.call(self.pointer)
        return state[0:16], state[17]

    def run(self, body, registers, flags):
        out, word = self.raw(body, [registers[name] for name in ORDER],
                             0x202 | sum(1 << BITS[f] for f in flags if flags[f]))
        return (dict(zip(ORDER, out)), {f: bool(word >> bit & 1) for f, bit in BITS.items()})


_HOST = None
_NATIVE = False     # None once it is known that code cannot be run here


def host_flags():
    global _HOST
    if _HOST is None:
        try:
            text = Path("/proc/cpuinfo").read_text()
            _HOST = frozenset(text.split("flags", 1)[-1].split("\n", 1)[0].split())
        except OSError:
            _HOST = frozenset()
    return _HOST


def machine():
    """The runner for this process, or None where code cannot be run (another
    architecture, or a system that forbids writable and executable memory)."""
    global _NATIVE
    if _NATIVE is False:
        _NATIVE = None
        if platform.machine() in ("x86_64", "AMD64") and os.getenv("PARE_X86OPT_PREFILTER", "1") != "0":
            try:
                _NATIVE = Native()
            except (OSError, ValueError, AttributeError):
                _NATIVE = None
    return _NATIVE


def runnable(infos):
    """Every instruction has semantics (so it stores nothing and faults on nothing but a
    load, which is redirected), keeps the stack pointer, and this processor has what it
    needs."""
    have = host_flags()
    for info in infos:
        if info.padding:
            continue
        if not info.modelled or info.barrier or info.branch or "rsp" in info.defs:
            return False
        for feature in info.features:
            if feature not in BASELINE and HOST_FLAG.get(feature) not in have:
                return False
    return True


def body(native, insns):
    """The sequence as bytes to run: as it is, but for loads, which read our slots. None if
    it cannot be put that way."""
    out, ip, slot = bytearray(), native.entry, 0
    for insn in insns:
        ins = insn.ins
        raw = insn.raw
        if ins.mnemonic != ic.Mnemonic.LEA and any(
                ins.op_kind(i) == ic.OpKind.MEMORY for i in range(ins.op_count)):
            if slot >= native.SLOTS:
                return None
            moved = ins.copy()
            moved.segment_prefix = ic.Register.NONE
            moved.memory_base = ic.Register.RIP
            moved.memory_index = ic.Register.NONE
            moved.memory_index_scale = 1
            moved.memory_displ_size = 8
            moved.memory_displacement = native.base + native.DATA + 16 * slot
            try:
                encoder = ic.Encoder(64)
                encoder.encode(moved, ip)
                raw = encoder.take_buffer()
            except Exception:       # a form the encoder will not write that way
                return None
            slot += 1
        out += raw
        ip += len(raw)
    return bytes(out), slot


def differ(before, after, infos, live, seed=0, rounds=6):
    """True if the two sequences, run from the same state, disagree on a live register or
    status flag. False if they agreed on every state tried, or could not be run."""
    native = machine()
    if native is None or not runnable(infos):
        return False
    p, q = body(native, before), body(native, after)
    if p is None or q is None or p[1] != q[1]:
        return False        # the solvers will say what a different set of loads means
    registers = [i for i, name in enumerate(ORDER) if name in live and name != "rsp"]
    mask = sum(1 << bit for name, bit in BITS.items() if name in live)
    rng = random.Random(seed)
    for _ in range(rounds):
        values = [rng.choice(CORNERS) if rng.random() < 0.4 else rng.getrandbits(64) for _ in ORDER]
        values[4] = 0       # the stub runs on the caller's stack pointer, whatever this says
        word = 0x202 | (rng.getrandbits(12) & STATUS_MASK)
        for k in range(p[1]):
            native.slots[2 * k] = rng.choice(CORNERS) if rng.random() < 0.3 else rng.getrandbits(64)
        p_values, p_word = native.raw(p[0], values, word)
        q_values, q_word = native.raw(q[0], values, word)
        if (p_word ^ q_word) & mask or any(p_values[i] != q_values[i] for i in registers):
            return True
    return False
