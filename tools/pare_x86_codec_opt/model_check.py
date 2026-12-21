"""The hand-written semantics in `x86sem.py`, checked against the processor.

Every distinct instruction encoding of a kernel (branches aside) is executed
natively from random register, flag and memory states, inside a stub that loads
and saves the whole state, and the result is compared with what `x86sem.execute`
computes from the same state:

    15 general registers (rsp is not touched by any kernel instruction and is not
    loaded), 16 ymm registers in full, the six status flags the model defines, and
    the 4096 bytes around the memory operand.

Conditional branches are covered through `setcc` with the same condition code.

This is a test, not a proof.  It is the independent evidence that the formulas the
solvers were given describe this machine, for the instruction forms the kernels use.
"""

from __future__ import annotations

import ctypes
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import iced_x86 as iced
import z3 as z

from . import native
from . import x86sem as X
from .lz77_synth import CodecKernel

IN_GPR, IN_YMM, IN_FLAGS = 0x000, 0x100, 0x300
OUT_GPR, OUT_YMM, OUT_FLAGS, SAVED, CTX_SIZE = 0x400, 0x500, 0x700, 0x780, 0x1000
SLOT = 16
MAGIC_CTX, MAGIC_OUT = 0x11223344556677AA, 0x11223344556677BB
STATUS = {"CF": 0, "PF": 2, "AF": 4, "ZF": 6, "SF": 7, "OF": 11}
_REG64 = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
          "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")


def _template() -> Tuple[bytes, int]:
    lines = [".intel_syntax noprefix", ".text",
             "push rbx", "push rbp", "push r12", "push r13", "push r14", "push r15",
             f"movabs rax, {MAGIC_CTX:#x}", f"mov [rax + {SAVED}], rsp",
             f"push qword ptr [rax + {IN_FLAGS}]", "popfq"]
    lines += [f"vmovdqu ymm{i}, ymmword ptr [rax + {IN_YMM + 32 * i}]" for i in range(16)]
    lines += [f"mov {r}, [rax + {IN_GPR + 8 * i}]" for i, r in enumerate(_REG64) if i not in (0, 4)]
    lines += [f"mov rax, [rax + {IN_GPR}]", "slot:", f".fill {SLOT}, 1, 0x90",
              f"movabs ds:{MAGIC_OUT:#x}, rax", f"movabs rax, {MAGIC_CTX:#x}"]
    lines += [f"mov [rax + {OUT_GPR + 8 * i}], {r}" for i, r in enumerate(_REG64) if i not in (0, 4)]
    lines += ["pushfq", f"pop qword ptr [rax + {OUT_FLAGS}]"]
    lines += [f"vmovdqu ymmword ptr [rax + {OUT_YMM + 32 * i}], ymm{i}" for i in range(16)]
    lines += ["vzeroupper", f"mov rsp, [rax + {SAVED}]",
              "pop r15", "pop r14", "pop r13", "pop r12", "pop rbp", "pop rbx", "ret"]
    with tempfile.TemporaryDirectory() as td:
        src, obj, raw = Path(td) / "t.s", Path(td) / "t.o", Path(td) / "t.bin"
        src.write_text("\n".join(lines) + "\n")
        subprocess.check_call(["as", "--64", str(src), "-o", str(obj)])
        subprocess.check_call(["objcopy", "-O", "binary", "--only-section=.text", str(obj), str(raw)])
        names = subprocess.check_output(["nm", str(obj)], text=True)
        code = raw.read_bytes()
    slot = next(int(l.split()[0], 16) for l in names.splitlines() if l.endswith(" slot"))
    return code, slot


class ConcreteEnv:
    """Memory is one bytearray standing for [base, base + len)."""

    def __init__(self, memory: bytearray, base: int, code_delta: int):
        self.memory, self.base, self.code_delta, self.count = memory, base, code_delta, 0

    def fork(self):
        raise X.Reject("no forks in a concrete run")

    def tidy(self, value):
        return z.simplify(value)

    def fresh_bool(self, name: str):
        self.count += 1
        return z.Bool(f"{name}_{self.count}")

    def code_address(self, offset: int):
        return X.bv(self.code_delta + offset)

    def _at(self, addr, n: int, align: int) -> int:
        a = z.simplify(addr).as_long()
        X.require(a % align == 0 and 0 <= a - self.base <= len(self.memory) - n, "address")
        return a - self.base

    def load(self, st, addr, n, align, ip):
        at = self._at(addr, n, align)
        return X.bv(int.from_bytes(self.memory[at:at + n], "little"), n * 8)

    def store(self, st, addr, n, value, align, ip):
        at = self._at(addr, n, align)
        self.memory[at:at + n] = z.simplify(value).as_long().to_bytes(n, "little")


def distinct_instructions(kernel: CodecKernel) -> List[iced.Instruction]:
    seen, out = set(), []
    for ins in iced.Decoder(64, kernel.code_bytes[:kernel.text_end], ip=0):
        raw = kernel.code_bytes[ins.ip:ins.next_ip]
        if raw in seen or ins.mnemonic == iced.Mnemonic.NOP:
            continue
        seen.add(raw)
        out.append(ins)
    return out


_EDGE = (0, 1, 2, 15, 16, 31, 32, 0x7F, 0x80, 0xFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF,
         0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF)


def check_kernel(kernel: CodecKernel, trials: int = 200, seed: int = 0) -> Dict[str, object]:
    """Run every distinct non-branch instruction of `kernel`; return the mismatches."""
    rng = random.Random(seed)
    template, slot = _template()
    ctx = native.Arena(1)
    data = native.Arena(1)
    assert CTX_SIZE <= ctx.size
    mismatches: List[Tuple[str, str]] = []
    tested, runs, conditions = 0, 0, set()
    fmt = iced.Formatter(iced.FormatterSyntax.INTEL)
    try:
        for ins in distinct_instructions(kernel):
            raw = kernel.code_bytes[ins.ip:ins.next_ip]
            if ins.flow_control != iced.FlowControl.NEXT:
                if ins.is_jcc_short_or_near:
                    conditions.add(ins.condition_code)
                continue
            if X.MNEMONIC.get(ins.mnemonic, "").startswith("CMOV"):
                conditions.add(ins.condition_code)
            code = bytearray(template)
            code[slot:slot + len(raw)] = raw
            code = bytes(code).replace(MAGIC_CTX.to_bytes(8, "little"), ctx.lo.to_bytes(8, "little"))
            code = code.replace(MAGIC_OUT.to_bytes(8, "little"), (ctx.lo + OUT_GPR).to_bytes(8, "little"))
            exe = native.Executable(code)
            text = fmt.format(ins)
            tested += 1
            try:
                for trial in range(trials):
                    gpr = [rng.choice(_EDGE) if rng.random() < 0.3 else rng.getrandbits(64)
                           for _ in range(16)]
                    ymm = [rng.getrandbits(256) for _ in range(16)]
                    flags = {f: bool(rng.getrandbits(1)) for f in STATUS}
                    memory = bytearray(rng.getrandbits(8) for _ in range(data.size))
                    has_mem = any(ins.op_kind(i) == iced.OpKind.MEMORY for i in range(ins.op_count))
                    if has_mem and not ins.is_ip_rel_memory_operand:
                        target = data.lo + 1024 + rng.randrange(64)
                        base, index = ins.memory_base, ins.memory_index
                        rest = ins.memory_displacement
                        if index != iced.Register.NONE:
                            n = iced.RegisterExt.number(index)
                            gpr[n] = rng.randrange(512)
                            rest += gpr[n] * ins.memory_index_scale
                        gpr[iced.RegisterExt.number(base)] = (target - rest) & X.MASK64
                    # the model
                    env = ConcreteEnv(bytearray(memory), data.lo, exe.entry + slot - ins.ip)
                    st = X.State([X.bv(v) for v in gpr], [X.bv(v, 256) for v in ymm],
                                 {f: z.BoolVal(v) for f, v in flags.items()}, env)
                    X.execute(st, ins)
                    # the processor
                    block = bytearray(CTX_SIZE)
                    for i, v in enumerate(gpr):
                        block[IN_GPR + 8 * i:IN_GPR + 8 * i + 8] = v.to_bytes(8, "little")
                    for i, v in enumerate(ymm):
                        block[IN_YMM + 32 * i:IN_YMM + 32 * i + 32] = v.to_bytes(32, "little")
                    word = 0x202 | sum(1 << bit for f, bit in STATUS.items() if flags[f])
                    block[IN_FLAGS:IN_FLAGS + 8] = word.to_bytes(8, "little")
                    ctx.write(ctx.lo, bytes(block))
                    data.write(data.lo, bytes(memory))
                    ctypes.CFUNCTYPE(None)(exe.entry)()
                    runs += 1
                    out = ctx.read(ctx.lo, CTX_SIZE)
                    problems = []
                    for i in range(16):
                        if i == 4:
                            continue
                        got = int.from_bytes(out[OUT_GPR + 8 * i:OUT_GPR + 8 * i + 8], "little")
                        if got != z.simplify(st.gpr[i]).as_long():
                            problems.append(_REG64[i])
                    for i in range(16):
                        got = int.from_bytes(out[OUT_YMM + 32 * i:OUT_YMM + 32 * i + 32], "little")
                        if got != z.simplify(st.vec[i]).as_long():
                            problems.append(f"ymm{i}")
                    got_flags = int.from_bytes(out[OUT_FLAGS:OUT_FLAGS + 8], "little")
                    for f, bit in STATUS.items():
                        value = z.simplify(st.flags[f])
                        if z.is_true(value) or z.is_false(value):
                            if z.is_true(value) != bool(got_flags >> bit & 1):
                                problems.append(f)
                    if data.read(data.lo, data.size) != bytes(env.memory):
                        problems.append("memory")
                    if problems:
                        mismatches.append((text, ",".join(problems)))
                        break
            finally:
                exe.close()
        # condition codes, through setcc cl
        for cc in sorted(conditions):
            probe = next(i for i in (iced.Decoder(64, bytes([0x70 | n, 0]), ip=0).decode()
                                     for n in range(16)) if i.condition_code == cc)
            nibble = next(n for n in range(16)
                          if iced.Decoder(64, bytes([0x70 | n, 0]), ip=0).decode().condition_code == cc)
            code = bytearray(template)
            code[slot:slot + 3] = bytes([0x0F, 0x90 | nibble, 0xC1])
            code = bytes(code).replace(MAGIC_CTX.to_bytes(8, "little"), ctx.lo.to_bytes(8, "little"))
            code = code.replace(MAGIC_OUT.to_bytes(8, "little"), (ctx.lo + OUT_GPR).to_bytes(8, "little"))
            exe = native.Executable(code)
            tested += 1
            try:
                for word_bits in range(64):
                    flags = {f: bool(word_bits >> i & 1) for i, f in enumerate(STATUS)}
                    st = X.State([X.bv(0)] * 16, [X.bv(0, 256)] * 16,
                                 {f: z.BoolVal(v) for f, v in flags.items()},
                                 ConcreteEnv(bytearray(1), 0, 0))
                    want = z.is_true(X.condition(st, probe.condition_code))
                    block = bytearray(CTX_SIZE)
                    word = 0x202 | sum(1 << bit for f, bit in STATUS.items() if flags[f])
                    block[IN_FLAGS:IN_FLAGS + 8] = word.to_bytes(8, "little")
                    ctx.write(ctx.lo, bytes(block))
                    ctypes.CFUNCTYPE(None)(exe.entry)()
                    runs += 1
                    got = ctx.read(ctx.lo + OUT_GPR + 8, 1)[0]
                    if got != int(want):
                        mismatches.append((f"condition {cc}", f"flags {word:#x}"))
                        break
            finally:
                exe.close()
    finally:
        ctx.close()
        data.close()
    return dict(instructions=tested, runs=runs, mismatches=mismatches)
