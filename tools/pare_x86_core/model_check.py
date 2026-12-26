"""The hand-written semantics in `x86sem.py`, checked against the processor.

An instruction is executed once by the model on unconstrained registers, flags and
memory.  That gives one formula per register, flag, address and stored value.  Then,
for many random machine states, the instruction itself runs natively in a stub that
loads and saves the whole state, and every formula is evaluated on the same state
with Python integers (`solver.Evaluator`; no solver and no rewriter takes part):

    16 general registers, 16 ymm registers in full, the six status flags, the
    address of every access, and all bytes of the page around the operand.

A result the manual leaves undefined is a free symbol of the model; it is evaluated
at zero and at all ones, and only bits that agree are compared.  A few trials per
instruction run the model on constants instead, because it takes other branches
there (constant shuffle controls and multipliers).  Conditional jumps are covered
through `setcc` with the same condition code, `jrcxz` in `test_pare_x86_core.py`.

This is a test, not a proof.  It is the independent evidence that the formulas the
solvers are given describe this machine.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import mmap
import random
import signal
import subprocess
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import iced_x86 as iced
import z3 as z

from . import x86sem as X
from .elf import assemble
from .solver import (Evaluator, bv, default_jobs, in_processes, is_constant, python_child,
                     require)

PAGE = mmap.PAGESIZE
PROT_NONE = 0
_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_long]
_libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_MAP_FAILED = ctypes.c_void_p(-1).value
_KEEP_SIGNALS = frozenset((
    signal.SIGILL, signal.SIGTRAP, signal.SIGBUS, signal.SIGFPE, signal.SIGSEGV,
    signal.SIGKILL, signal.SIGSTOP,
))
_MASKED_SIGNALS = (
    frozenset(signal.valid_signals()) - _KEEP_SIGNALS
    if hasattr(signal, "valid_signals")
    else frozenset((signal.SIGPROF, signal.SIGALRM, signal.SIGCHLD))
)


# ---------------------------------------------------------------------------
# Native execution
# ---------------------------------------------------------------------------


def map_pages(size: int, prot: int) -> int:
    addr = _libc.mmap(None, size, prot, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
    if addr in (None, _MAP_FAILED):
        raise OSError(ctypes.get_errno(), "mmap failed")
    return addr


def protect(addr: int, size: int, prot: int) -> None:
    if _libc.mprotect(addr, size, prot):
        raise OSError(ctypes.get_errno(), "mprotect failed")


def unmap(addr: int, size: int) -> None:
    _libc.munmap(addr, size)


class Executable:
    """Machine code in a read+execute mapping, callable with the SysV convention."""

    def __init__(self, code: bytes, restype=None, argtypes: Sequence = (), offset: int = 0):
        self.size = (len(code) + offset + PAGE - 1) // PAGE * PAGE
        self.base = map_pages(self.size, mmap.PROT_READ | mmap.PROT_WRITE)
        ctypes.memmove(self.base + offset, code, len(code))
        protect(self.base, self.size, mmap.PROT_READ | mmap.PROT_EXEC)
        self.entry = self.base + offset
        self.call = ctypes.CFUNCTYPE(restype, *argtypes)(self.entry)

    def close(self) -> None:
        unmap(self.base, self.size)


class Arena:
    """`pages` accessible pages with an inaccessible page on each side."""

    def __init__(self, pages: int = 2):
        self.size = pages * PAGE
        self.raw = map_pages(self.size + 2 * PAGE, PROT_NONE)
        self.lo = self.raw + PAGE
        self.hi = self.lo + self.size
        protect(self.lo, self.size, mmap.PROT_READ | mmap.PROT_WRITE)
        self.view = (ctypes.c_ubyte * self.size).from_address(self.lo)

    def write(self, addr: int, data: bytes) -> None:
        ctypes.memmove(addr, data, len(data))

    def read(self, addr: int, n: int) -> bytes:
        return ctypes.string_at(addr, n)

    def close(self) -> None:
        unmap(self.raw, self.size + 2 * PAGE)


def run_isolated(snippet: str, payload: bytes = b"", timeout: int = 600,
                 args: Sequence[str] = ()) -> subprocess.CompletedProcess:
    """Native code that may fault runs here: a fault is a negative return code."""
    return python_child(snippet, payload, args, timeout, memory=8 << 30)


def faulted(run: subprocess.CompletedProcess) -> bool:
    return run.returncode in (-signal.SIGSEGV, -signal.SIGBUS)


# ---------------------------------------------------------------------------
# The stub: load a whole machine state, run one instruction, save the state
# ---------------------------------------------------------------------------

IN_GPR, IN_YMM, IN_FLAGS = 0x000, 0x100, 0x300
OUT_GPR, OUT_YMM, OUT_FLAGS, SAVED, CTX_SIZE = 0x400, 0x500, 0x700, 0x780, 0x800
SLOT = 16
STATUS = {"CF": 0, "PF": 2, "AF": 4, "ZF": 6, "SF": 7, "OF": 11}
_MAGIC_CTX, _MAGIC_OUT = 0x11223344556677AA, 0x11223344556677BB
_CODE, _CTX, _DATA = 0, 2 * PAGE, 4 * PAGE         # one mapping: rel32 reaches the data


@lru_cache(None)
def _template() -> Tuple[bytes, int]:
    regs = [(8 * i, r) for i, r in enumerate(X.GPR_NAMES) if r not in ("rax", "rsp")]
    lines = ["push rbx", "push rbp", "push r12", "push r13", "push r14", "push r15",
             f"movabs rax, {_MAGIC_CTX:#x}", f"mov [rax + {SAVED}], rsp",
             f"push qword ptr [rax + {IN_FLAGS}]", "popfq"]
    lines += [f"vmovdqu ymm{i}, ymmword ptr [rax + {IN_YMM + 32 * i}]" for i in range(16)]
    lines += [f"mov {r}, [rax + {IN_GPR + at}]" for at, r in regs]
    lines += [f"mov rsp, [rax + {IN_GPR + 32}]", f"mov rax, [rax + {IN_GPR}]",
              "slot:", f".fill {SLOT}, 1, 0x90",
              f"movabs ds:{_MAGIC_OUT:#x}, rax", f"movabs rax, {_MAGIC_CTX:#x}",
              f"mov [rax + {OUT_GPR + 32}], rsp", f"mov rsp, [rax + {SAVED}]"]
    lines += [f"mov [rax + {OUT_GPR + at}], {r}" for at, r in regs]
    lines += ["pushfq", f"pop qword ptr [rax + {OUT_FLAGS}]"]
    lines += [f"vmovdqu ymmword ptr [rax + {OUT_YMM + 32 * i}], ymm{i}" for i in range(16)]
    lines += ["vzeroupper", "pop r15", "pop r14", "pop r13", "pop r12", "pop rbp", "pop rbx", "ret"]
    code, offsets = assemble("stub", "\n".join(lines))
    return code, offsets["slot"]


class Machine:
    """The stub and one data page, each next to inaccessible pages."""

    def __init__(self) -> None:
        self.size = _DATA + 2 * PAGE
        self.base = map_pages(self.size, PROT_NONE)
        protect(self.base + _CTX, PAGE, mmap.PROT_READ | mmap.PROT_WRITE)
        protect(self.base + _DATA, PAGE, mmap.PROT_READ | mmap.PROT_WRITE)
        self.ctx, self.data = self.base + _CTX, self.base + _DATA
        code, self.slot = _template()
        code = code.replace(_MAGIC_CTX.to_bytes(8, "little"), self.ctx.to_bytes(8, "little"))
        self.code = code.replace(_MAGIC_OUT.to_bytes(8, "little"),
                                 (self.ctx + OUT_GPR).to_bytes(8, "little"))
        self.ip = self.base + self.slot
        self.call = ctypes.CFUNCTYPE(None)(self.base)

    def install(self, raw: bytes) -> None:
        code = bytearray(self.code)
        code[self.slot:self.slot + SLOT] = raw + b"\x90" * (SLOT - len(raw))
        protect(self.base, PAGE, mmap.PROT_READ | mmap.PROT_WRITE)
        ctypes.memmove(self.base, bytes(code), len(code))
        protect(self.base, PAGE, mmap.PROT_READ | mmap.PROT_EXEC)

    def run(self, state: Dict[str, int], memory: bytes) -> Tuple[Dict[str, int], bytes]:
        block = bytearray(CTX_SIZE)
        for i, name in enumerate(X.GPR_NAMES):
            block[IN_GPR + 8 * i:IN_GPR + 8 * i + 8] = state[name].to_bytes(8, "little")
        for i in range(16):
            block[IN_YMM + 32 * i:IN_YMM + 32 * i + 32] = state[f"ymm{i}"].to_bytes(32, "little")
        word = 0x202 | sum(state[f] << at for f, at in STATUS.items())
        block[IN_FLAGS:IN_FLAGS + 8] = word.to_bytes(8, "little")
        ctypes.memmove(self.ctx, bytes(block), CTX_SIZE)
        ctypes.memmove(self.data, memory, PAGE)
        self.call()
        out = ctypes.string_at(self.ctx, CTX_SIZE)
        word = int.from_bytes(out[OUT_FLAGS:OUT_FLAGS + 8], "little")
        got = {f: word >> at & 1 for f, at in STATUS.items()}
        for i, name in enumerate(X.GPR_NAMES):
            got[name] = int.from_bytes(out[OUT_GPR + 8 * i:OUT_GPR + 8 * i + 8], "little")
        for i in range(16):
            got[f"ymm{i}"] = int.from_bytes(out[OUT_YMM + 32 * i:OUT_YMM + 32 * i + 32], "little")
        return got, ctypes.string_at(self.data, PAGE)

    def close(self) -> None:
        unmap(self.base, self.size)


# ---------------------------------------------------------------------------
# The model's side
# ---------------------------------------------------------------------------


class RecordingEnv(X.Env):
    """Every access goes on a list; a load returns a new symbol."""

    def __init__(self, fold: bool = False):
        self.loads: List[tuple] = []
        self.stores: List[tuple] = []
        self.undefined: List[Tuple[str, int]] = []
        self.fold = fold

    def tidy(self, value):
        if self.fold:
            folded = z.simplify(value)
            return folded if is_constant(folded) else value
        return value

    def fresh(self, name: str, bits: Optional[int] = None):
        out = super().fresh(name, bits)
        self.undefined.append((out.decl().name(), bits or 1))
        return out

    def code_address(self, offset: int):
        return bv(offset)                    # instructions are decoded at their real address

    def load(self, st, addr, n, align, ip):
        out = z.BitVec(f"load{len(self.loads)}", n * 8)
        self.loads.append((addr, n, align))
        return out

    def store(self, st, addr, n, value, align, ip):
        self.stores.append((addr, n, align, value))


class Model:
    """The formulas of one instruction, for symbolic or for given registers."""

    def __init__(self, ins: iced.Instruction, state: Optional[Dict[str, int]] = None):
        self.env = RecordingEnv(fold=state is not None)
        if state is None:
            st = X.State.symbolic("", self.env)
        else:
            st = X.State([bv(state[n]) for n in X.GPR_NAMES],
                         [bv(state[f"ymm{i}"], 256) for i in range(16)],
                         {f: z.BoolVal(bool(state[f])) for f in X.FLAGS}, self.env)
        X.execute(st, ins)
        self.names = list(X.GPR_NAMES) + [f"ymm{i}" for i in range(16)] + list(X.FLAGS)
        terms = st.gpr + st.vec + [st.peek(f) for f in X.FLAGS]
        self.addresses = Evaluator([a for a, *_ in self.env.loads + self.env.stores])
        self.results = Evaluator(terms + [value for *_, value in self.env.stores])

    def predict(self, state: Dict[str, int], memory: bytes, base: int):
        """(expected registers and flags with their known bits, expected memory)."""
        places = self.addresses.run(state)
        values = dict(state)
        accesses = [(n, align) for _, n, align in self.env.loads]
        accesses += [(n, align) for _, n, align, _ in self.env.stores]
        for at, (n, align) in zip(places, accesses):
            require(at % align == 0 and 0 <= at - base <= PAGE - n, "address outside the page")
        for i, (_, n, _) in enumerate(self.env.loads):
            at = places[i] - base
            values[f"load{i}"] = int.from_bytes(memory[at:at + n], "little")
        runs = []
        for fill in ((0, -1) if self.env.undefined else (0,)):
            values.update({name: fill & ((1 << bits) - 1) for name, bits in self.env.undefined})
            runs.append(self.results.run(values))
        known = [~(a ^ b) for a, b in zip(runs[0], runs[-1])]
        after = bytearray(memory)
        for i, (_, n, _, _) in enumerate(self.env.stores):
            at = places[len(self.env.loads) + i] - base
            after[at:at + n] = runs[0][len(self.names) + i].to_bytes(n, "little")
        return {n: (v, k) for n, v, k in zip(self.names, runs[0], known)}, bytes(after)


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------

_EDGE = (0, 1, 2, 15, 16, 31, 32, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0x7FFFFFFF, 0x80000000,
         0xFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF)


def _random_state(rng: random.Random) -> Dict[str, int]:
    state = {n: rng.choice(_EDGE) if rng.random() < 0.4 else rng.getrandbits(64) for n in X.GPR_NAMES}
    for i in range(16):
        value = rng.getrandbits(256)
        if rng.random() < 0.3:              # equal, zero, extreme and saturating elements
            value = int.from_bytes(bytes(rng.choice((0, 1, 0x7F, 0x80, 0xFF)) for _ in range(32)), "big")
        state[f"ymm{i}"] = value
    state.update({f: rng.getrandbits(1) for f in STATUS})
    if rng.random() < 0.2:
        state["ymm1"] = state["ymm2"]
    return state


def _aim(ins: iced.Instruction, state: Dict[str, int], rng: random.Random, base: int) -> None:
    """Choose address registers so that the operand lies inside the data page."""
    state["rsp"] = base + 2048 + 8 * rng.randrange(64)
    if ins.is_ip_rel_memory_operand or not any(
            ins.op_kind(i) == iced.OpKind.MEMORY for i in range(ins.op_count)):
        return
    if ins.mnemonic == iced.Mnemonic.LEA:
        return
    number = lambda reg: X.GPR_NAMES[iced.RegisterExt.number(reg)]
    step = X.mem_bytes(ins) if _needs_alignment(ins) else 1
    target = base + 1024 + step * rng.randrange(64)
    offset, index = ins.memory_displacement, ins.memory_index
    if index != iced.Register.NONE:
        state[number(index)] = rng.randrange(512)
        offset += state[number(index)] * ins.memory_index_scale
    if ins.memory_base != iced.Register.NONE:
        require(index != ins.memory_base, "base and index are the same register")
        state[number(ins.memory_base)] = (target - offset) & X.MASK64


def _needs_alignment(ins: iced.Instruction) -> bool:
    if ins.encoding == iced.EncodingKind.LEGACY:
        return X.mem_bytes(ins) == 16 and ins.mnemonic != iced.Mnemonic.MOVDQU
    return ins.mnemonic == iced.Mnemonic.VMOVDQA


def _relocate(raw: bytes, ip: int, data: int) -> bytes:
    """Point a rip-relative operand at the data page: this code has no tables here."""
    decoder = iced.Decoder(64, raw, ip=ip)
    ins = decoder.decode()
    if not ins.is_ip_rel_memory_operand:
        return raw
    at = decoder.get_constant_offsets(ins).displacement_offset
    return raw[:at] + (data + 1024 - ins.next_ip).to_bytes(4, "little", signed=True) + raw[at + 4:]


def _run_quiet(machine: Machine, state: Dict[str, int], memory: bytes) -> Tuple[Dict[str, int], bytes]:
    """Run the native stub with async signals blocked so the kernel never pushes a signal frame onto `machine.data`."""
    old = signal.pthread_sigmask(signal.SIG_BLOCK, _MASKED_SIGNALS)
    try:
        return machine.run(state, memory)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


def check_instructions(encodings: Iterable[bytes], trials: int = 200, constant_trials: int = 6,
                       seed: int = 0) -> Dict[str, object]:
    """Run each encoding natively and through the model.  `mismatches` must come back empty."""
    rng = random.Random(seed)
    machine = Machine()
    formatter = iced.Formatter(iced.FormatterSyntax.INTEL)
    mismatches: List[Tuple[str, str]] = []
    tested, runs, conditions, seen = 0, 0, set(), set()
    try:
        for raw in encodings:
            raw = _relocate(raw, machine.ip, machine.data)
            ins = iced.Decoder(64, raw, ip=machine.ip).decode()
            if raw in seen or ins.mnemonic == iced.Mnemonic.NOP:
                continue
            seen.add(raw)
            if ins.is_jcc_short_or_near:
                conditions.add(ins.condition_code)
            if ins.flow_control != iced.FlowControl.NEXT:
                continue
            machine.install(raw)
            general = Model(ins)
            tested += 1
            for trial in range(trials + constant_trials):
                state = _random_state(rng)
                _aim(ins, state, rng, machine.data)
                memory = rng.randbytes(PAGE)
                model = general if trial < trials else Model(ins, state)
                want, after = model.predict(state, memory, machine.data)
                got, stored = _run_quiet(machine, state, memory)
                runs += 1
                wrong = [n for n, (v, k) in want.items() if (got[n] ^ v) & k]
                if stored != after:
                    wrong.append("memory")
                if wrong:
                    mismatches.append((formatter.format(ins), ",".join(wrong)))
                    break
        # Conditional jumps: their conditions, through `setcc cl` in all 64 flag states.
        probes = {iced.Decoder(64, bytes([0x70 | n, 0]), ip=0).decode().condition_code: n
                  for n in range(16)}
        for cc in sorted(conditions):
            raw = bytes([0x0F, 0x90 | probes[cc], 0xC1])
            machine.install(raw)
            model = Model(iced.Decoder(64, raw, ip=machine.ip).decode())
            tested += 1
            for word in range(64):
                state = _random_state(rng)
                state.update({f: word >> i & 1 for i, f in enumerate(STATUS)}, rsp=machine.data + 2048)
                want, _ = model.predict(state, bytes(PAGE), machine.data)
                got, _ = _run_quiet(machine, state, bytes(PAGE))
                runs += 1
                if got["rcx"] != want["rcx"][0]:
                    mismatches.append((f"condition {cc}", f"flags {word:#x}"))
                    break
    finally:
        machine.close()
    return dict(instructions=tested, runs=runs, mismatches=mismatches)


def encodings_of(code: bytes, reachable: Optional[Iterable[int]] = None) -> List[bytes]:
    """The distinct instruction encodings of a kernel, at `reachable` offsets or in all of `code`."""
    if reachable is None:
        reachable = [i.ip for i in iced.Decoder(64, code, ip=0)]
    out: Dict[bytes, None] = {}
    for ip in reachable:
        ins = iced.Decoder(64, code[ip:ip + 15], ip=ip).decode()
        out.setdefault(code[ip:ip + ins.len])
    return list(out)


# ---------------------------------------------------------------------------
# One line per instruction form the model accepts beyond what the kernels use
# ---------------------------------------------------------------------------


def forms() -> List[str]:
    """Assembly for every form `x86sem` models, so that none of them is untested."""
    out: List[str] = []
    regs = {8: ("bl", "r9b"), 16: ("bx", "r9w"), 32: ("ebx", "r9d"), 64: ("rbx", "r9")}
    ptr = {8: "byte", 16: "word", 32: "dword", 64: "qword", 128: "xmmword", 256: "ymmword"}
    mem = lambda bits: f"{ptr[bits]} ptr [rsi + 4*rdi + 24]"
    for bits, (a, b) in regs.items():
        for op in ("mov", "add", "adc", "sub", "sbb", "cmp", "and", "or", "xor", "test"):
            out += [f"{op} {a}, {b}", f"{op} {mem(bits)}, {b}", f"{op} {a}, 0x5a"]
            out += [] if op == "test" else [f"{op} {a}, {mem(bits)}"]
            out += [f"{op} {mem(bits)}, 0x15"]
        out += [f"xor {a}, {a}", f"sub {a}, {a}"]
        for op in ("inc", "dec", "neg", "not"):
            out += [f"{op} {a}", f"{op} {mem(bits)}"]
        for op in ("shl", "shr", "sar"):
            out += [f"{op} {a}, 1", f"{op} {a}, 5", f"{op} {b}, {bits - 1}", f"{op} {mem(bits)}, 3"]
        if bits > 8:
            out += [f"imul {a}, {b}", f"imul {a}, {mem(bits)}", f"imul {a}, {b}, 0x1234",
                    f"imul {a}, {b}, -3", f"cmovb {a}, {b}", f"cmovg {a}, {mem(bits)}",
                    f"movzx {a}, r9b", f"movsx {a}, {mem(8)}"]
            out += [f"{op} {a}, {src}" for op in ("tzcnt", "bsf", "popcnt") for src in (b, mem(bits))]
        if bits > 16:
            out += [f"{op} {a}, {src}" for op in ("adcx", "adox") for src in (b, mem(bits))]
            out += [f"movzx {a}, r9w", f"movsx {a}, {mem(16)}", f"lea {a}, [rsi + 8*rdi - 77]",
                    f"mulx {a}, {b}, {regs[bits][0]}", f"mulx {a}, {b}, {mem(bits)}",
                    f"mulx {a}, {a}, {b}", f"bswap {a}"]
    out += ["movsxd rbx, r9d", "movabs rbx, 0x123456789abcdef0", "push r9", "pop r9", "push rsp"]
    out += [f"set{cc} {dst}" for cc in ("o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p",
                                       "np", "l", "ge", "le", "g") for dst in ("r9b",)]
    out += [f"setb {mem(8)}"]
    plain = ["pand", "pandn", "por", "pxor", "pshufb", "pmaddwd", "pmaddubsw", "psadbw", "pmaxub",
             "pminub", "psubusb"]
    plain += [op + w for op in ("padd", "psub", "pcmpeq", "pcmpgt") for w in "bwdq"]
    plain += ["punpck" + half + w for half in "lh" for w in ("bw", "wd", "dq", "qdq")]
    shifts = [op + w for op in ("psll", "psrl") for w in "wdq"] + ["pslldq", "psrldq"]
    for op in plain:
        out += [f"{op} xmm3, xmm9", f"{op} xmm3, {mem(128)}", f"{op} xmm3, xmm3"]
        for r, bits in (("xmm", 128), ("ymm", 256)):
            out += [f"v{op} {r}3, {r}1, {r}2", f"v{op} {r}3, {r}1, {mem(bits)}",
                    f"v{op} {r}3, {r}1, {r}1"]
    for op in shifts:
        for count in (0, 3, 15, 16, 40, 63, 64, 200):
            out += [f"{op} xmm9, {count}", f"v{op} xmm3, xmm9, {count}", f"v{op} ymm3, ymm9, {count}"]
    for imm in (0x00, 0x01, 0x10, 0x11):
        out += [f"pclmulqdq xmm3, xmm9, {imm}", f"pclmulqdq xmm3, {mem(128)}, {imm}"]
        out += [f"vpclmulqdq {r}3, {r}1, {src}, {imm}" for r, bits in (("xmm", 128), ("ymm", 256))
                for src in (r + "2", mem(bits))]
    out += ["gf2p8affineqb xmm3, xmm9, 0x63", f"gf2p8affineqb xmm3, {mem(128)}, 0"]
    out += [f"vgf2p8affineqb {r}3, {r}1, {src}, 0xa5" for r, bits in (("xmm", 128), ("ymm", 256))
            for src in (r + "2", mem(bits))]
    for v in ("", "v"):
        out += [f"{v}movd xmm3, r9d", f"{v}movd ebx, xmm9", f"{v}movd xmm3, {mem(32)}",
                f"{v}movd {mem(32)}, xmm9", f"{v}movq xmm3, r9", f"{v}movq rbx, xmm9",
                f"{v}movq xmm3, xmm9", f"{v}movq xmm3, {mem(64)}", f"{v}movq {mem(64)}, xmm9",
                f"{v}pextrd ebx, xmm9, 2", f"{v}pextrd {mem(32)}, xmm9, 1", f"{v}pextrq rbx, xmm9, 1",
                f"{v}pmovmskb ebx, xmm9", f"{v}pshufd xmm3, xmm9, 0x1b", f"{v}pshufd xmm3, {mem(128)}, 0xb1"]
        for op in ("movdqu", "movdqa"):
            out += [f"{v}{op} xmm3, xmm9", f"{v}{op} xmm3, {mem(128)}", f"{v}{op} {mem(128)}, xmm9"]
        for op in ("pmovsxbw", "pmovzxbw"):
            out += [f"{v}{op} xmm3, xmm9", f"{v}{op} xmm3, {mem(64)}"]
    out += [f"{op} {dst}" for op in ("vmovdqu", "vmovdqa")
            for dst in ("ymm3, ymm9", f"ymm3, {mem(256)}", f"{mem(256)}, ymm9")]
    out += [f"{op} ymm3, {src}" for op in ("vpmovsxbw", "vpmovzxbw") for src in ("xmm9", mem(128))]
    out += ["vpmovmskb ebx, ymm9", "vpshufd ymm3, ymm9, 0x4e", f"vbroadcasti128 ymm3, {mem(128)}",
            "vinserti128 ymm3, ymm1, xmm2, 0", "vinserti128 ymm3, ymm1, xmm2, 1",
            f"vinserti128 ymm3, ymm1, {mem(128)}, 1", "vextracti128 xmm3, ymm9, 0",
            "vextracti128 xmm3, ymm9, 1", f"vextracti128 {mem(128)}, ymm9, 1",
            "vpblendvb ymm3, ymm1, ymm2, ymm9", "vpblendvb xmm3, xmm1, xmm2, xmm9",
            f"vpblendvb ymm3, ymm1, {mem(256)}, ymm9", "vzeroupper"]
    out += [f"vpbroadcast{w} {r}3, {src}" for w, bits in (("b", 8), ("w", 16), ("d", 32), ("q", 64))
            for r in ("xmm", "ymm") for src in ("xmm9", mem(bits))]
    return out


def check_forms(trials: int = 200, seed: int = 0) -> Dict[str, object]:
    """The hardware check over `forms()`; also names every modelled mnemonic no form covers."""
    code, _ = assemble("forms", "\n".join(forms()))
    encodings = encodings_of(code)
    covered = {iced.Decoder(64, raw, ip=0).decode().mnemonic for raw in encodings}
    control = {iced.Mnemonic.JMP, iced.Mnemonic.RET, iced.Mnemonic.JRCXZ, iced.Mnemonic.NOP}
    missing = sorted(X.MNEMONIC[m] for m in set(X._EXEC) - covered - control)
    return dict(check_parallel(encodings, trials, seed), untested=missing)


def _check_part(part: tuple) -> Dict[str, object]:
    encodings, trials, seed = part
    return check_instructions(encodings, trials, seed=seed)


def check_parallel(encodings: Sequence[bytes], trials: int = 200, seed: int = 0) -> Dict[str, object]:
    """`check_instructions` over processes; a native fault takes down its process, not this one."""
    jobs = default_jobs()
    rows = in_processes(_check_part, [(encodings[i::jobs], trials, seed + i) for i in range(jobs)])
    return dict(instructions=sum(r["instructions"] for r in rows), runs=sum(r["runs"] for r in rows),
                mismatches=[m for r in rows for m in r["mismatches"]])
