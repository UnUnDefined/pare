"""Memory accesses of x86-64 instructions, as cells a dataflow can reason about.

A cell is `size` bytes at `disp(base, index, scale)`. Two cells are compared only when
they are written the same way: same base, same index, same scale. Then they are the
same bytes, or overlap, or are disjoint, by their displacements alone, whatever the
registers hold (the span is far below 2^64, so wrap-around cannot make two distinct
displacements meet). Cells written differently are never claimed disjoint here: that
needs an argument about where the registers point, which is the caller's to make.
"""

from dataclasses import dataclass
from functools import lru_cache

import iced_x86 as ic

from . import x86sem as sem

A = ic.OpAccess
READS = (A.READ, A.COND_READ, A.READ_WRITE, A.READ_COND_WRITE)
WRITES = (A.WRITE, A.COND_WRITE, A.READ_WRITE, A.READ_COND_WRITE)
FACTORY = ic.InstructionInfoFactory()
M = ic.Mnemonic


@dataclass(frozen=True)
class Cell:
    base: str       # full register name, "" for none, "rip" for an absolute address
    index: str
    scale: int
    disp: int       # signed
    size: int       # bytes

    @property
    def frame(self):
        return (self.base, self.index, self.scale)

    @property
    def stack(self):
        return self.base == "rsp" and not self.index

    def overlaps(self, other):
        return self.disp < other.disp + other.size and other.disp < self.disp + self.size

    def covers(self, other):
        return self.disp <= other.disp and other.disp + other.size <= self.disp + self.size

    def shifted(self, delta):
        return Cell(self.base, self.index, self.scale, self.disp + delta, self.size)

    def __str__(self):
        inner = self.base + (f",{self.index},{self.scale}" if self.index else "")
        return f"{self.disp:#x}({inner})/{self.size}"


def _name(register):
    if register == ic.Register.NONE:
        return ""
    if ic.RegisterExt.is_ip(register):
        return "rip"
    return sem.REG_NAME[ic.RegisterExt.full_register(register)].lower()


@dataclass(frozen=True)
class Access:
    cell: object        # a Cell, or None when the address has no such description
    read: bool
    write: bool
    certain: bool       # not conditional (a masked move or a cmov's load is still certain)


@lru_cache(maxsize=65536)
def accesses(raw: bytes):
    """Every memory access of an instruction, implicit ones included."""
    ins = ic.Decoder(64, raw).decode()
    out = []
    for used in FACTORY.info(ins).used_memory():
        size = ic.MemorySizeExt.size(used.memory_size)
        described = (used.segment in (ic.Register.DS, ic.Register.SS, ic.Register.ES, ic.Register.CS,
                                      ic.Register.NONE)
                     and not used.vsib_size and size > 0
                     and all(r == ic.Register.NONE or ic.RegisterExt.is_ip(r)
                             or (r in sem.REG and sem.REG[r][2] == 64) for r in (used.base, used.index)))
        cell = None
        if described:
            disp = used.displacement
            disp -= (disp >> 63) << 64
            index = _name(used.index)
            cell = Cell(_name(used.base), index, used.scale if index else 0, disp, size)
        out.append(Access(cell, used.access in READS, used.access in WRITES,
                          used.access in (A.READ, A.WRITE, A.READ_WRITE)))
    return tuple(out)


# Moves that copy a register to memory or back and do nothing else.
GPR_MOVES = {M.MOV}
VECTOR_MOVES = {getattr(M, n) for n in (
    "MOVAPS", "MOVUPS", "MOVAPD", "MOVUPD", "MOVDQA", "MOVDQU", "VMOVAPS", "VMOVUPS", "VMOVAPD",
    "VMOVUPD", "VMOVDQA", "VMOVDQU", "VMOVDQA32", "VMOVDQA64", "VMOVDQU8", "VMOVDQU16",
    "VMOVDQU32", "VMOVDQU64", "MOVSS", "MOVSD", "VMOVSS", "VMOVSD", "MOVQ", "MOVD", "VMOVQ", "VMOVD",
) if hasattr(M, n)}


def sp_delta(ins, defs):
    """How the instruction moves the stack pointer, or None if that is not a constant."""
    if "rsp" not in defs:
        return 0
    if ins.flow_control in (ic.FlowControl.CALL, ic.FlowControl.INDIRECT_CALL):
        return 0            # the return address is pushed and popped again
    if ins.mnemonic == M.PUSH:
        return -ic.MemorySizeExt.size(ins.memory_size) if ins.op0_kind == ic.OpKind.MEMORY else -8
    if ins.mnemonic == M.POP:
        return 8
    if (ins.mnemonic in (M.ADD, M.SUB) and ins.op0_kind == ic.OpKind.REGISTER
            and ins.op0_register == ic.Register.RSP and ins.op1_kind in sem.IMMEDIATES):
        value = ins.immediate(1)
        value -= (value >> 63) << 64
        return value if ins.mnemonic == M.ADD else -value
    return None


def takes_frame_address(ins, uses, defs):
    """The instruction puts an address derived from rsp where later code can use it."""
    if ins.mnemonic == M.LEA:
        return ins.memory_base == ic.Register.RSP or ins.memory_index == ic.Register.RSP
    if "rsp" not in uses:
        return False
    if ins.flow_control != ic.FlowControl.NEXT or ins.mnemonic in (M.PUSH, M.POP):
        return (ins.mnemonic == M.PUSH and ins.op0_kind == ic.OpKind.REGISTER
                and ins.op0_register == ic.Register.RSP)
    if "rsp" in defs and sp_delta(ins, defs) is not None:
        return False
    # Reading rsp as a value. As the base of a memory operand it is only an address.
    return any(ins.op_kind(i) == ic.OpKind.REGISTER and ins.op_register(i) == ic.Register.RSP
               for i in range(ins.op_count))


def plain_move(ins):
    """("load" | "store", register) for a move between one register and one memory operand
    that has no mask and no other effect, else None."""
    if ins.mnemonic not in GPR_MOVES and ins.mnemonic not in VECTOR_MOVES:
        return None
    if ins.op_count != 2 or ins.has_op_mask or ins.is_broadcast:
        return None
    kinds = (ins.op0_kind, ins.op1_kind)
    if kinds == (ic.OpKind.REGISTER, ic.OpKind.MEMORY):
        return "load", ins.op0_register
    if kinds == (ic.OpKind.MEMORY, ic.OpKind.REGISTER):
        return "store", ins.op1_register
    return None
