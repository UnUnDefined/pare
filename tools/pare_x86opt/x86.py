"""The x86-64 backend: iced-x86 for decoding and use/def facts, bit-vector
semantics for universally quantified equivalence, Anthropic's formal x86 model
in AnTT for certification, and uiCA for the cost of a change."""

from dataclasses import dataclass, field
from functools import lru_cache
import os
import sys
import time
from pathlib import Path

import iced_x86 as ic

from . import antt, uica, x86sem as sem
from .isa import Certificate, FormalISA, Info, Unprovable

_tools = str(Path(__file__).resolve().parents[1])
if _tools not in sys.path:
    sys.path.insert(0, _tools)
from pare_tv.llvm import Reject  # noqa: E402
from pare_tv.solver import solve  # noqa: E402

F = ic.RflagsBits
FLAG_BITS = {F.CF: "cf", F.PF: "pf", F.AF: "af", F.ZF: "zf", F.SF: "sf", F.OF: "of", F.DF: "df"}
X87_BITS = F.C0 | F.C1 | F.C2 | F.C3
KNOWN_BITS = F.CF | F.PF | F.AF | F.ZF | F.SF | F.OF | F.DF | X87_BITS
A = ic.OpAccess
FLOW = ic.FlowControl
CPUID = sem._names(ic.CpuidFeature)

# iced feature -> the LLVM target feature that must be enabled to emit it. A feature that is
# in neither table is never introduced by a rewrite.
BASELINE = {"INTEL8086", "INTEL186", "INTEL286", "INTEL386", "INTEL486", "X64", "CMOV"}
LLVM_FEATURE = {"BMI1": "bmi", "BMI2": "bmi2", "LZCNT": "lzcnt", "POPCNT": "popcnt",
                "ADX": "adx", "MOVBE": "movbe"}

SYSTEM = {getattr(ic.Mnemonic, n) for n in (
    "CPUID", "RDTSC", "RDTSCP", "RDPMC", "XGETBV", "RDRAND", "RDSEED", "RDPID", "RDFSBASE",
    "RDGSBASE", "WRFSBASE", "WRGSBASE", "SYSCALL", "SYSENTER", "LFENCE", "MFENCE", "SFENCE",
    "HLT", "UD2", "INT3", "ENDBR64", "ENDBR32", "XLATB", "LAHF", "SAHF", "PUSHFQ", "POPFQ",
    "CLD", "STD", "CLC", "STC", "CMC", "SERIALIZE", "PAUSE", "RDSSPQ", "RDSSPD", "LSL", "LAR",
    "VERR", "VERW",
) if hasattr(ic.Mnemonic, n)}
# The destination keeps its value when the source is zero on every processor that Intel and
# AMD ship, though Intel's manual calls it undefined. Hand-written code relies on that.
KEEPS_DESTINATION = {ic.Mnemonic.BSF, ic.Mnemonic.BSR}

# Flags survive these when the count is zero, which only the operand's value decides.
COUNTED = {getattr(ic.Mnemonic, n) for n in
           ("SHL", "SAL", "SHR", "SAR", "ROL", "ROR", "RCL", "RCR", "SHLD", "SHRD")}
STATUS = frozenset(sem.FLAGS)

SUBREG = {info: register for register, info in sem.REG.items()}   # (full, lo, width) -> register
FORMATTER = ic.Formatter(ic.FormatterSyntax.GAS)
FORMATTER.gas_show_mnemonic_size_suffix = True
FORMATTER.rip_relative_addresses = True
FACTORY = ic.InstructionInfoFactory()


@dataclass(frozen=True)
class Insn:
    raw: bytes
    ins: object = field(compare=False, hash=False)

    @property
    def text(self):
        return FORMATTER.format(self.ins)


def decode_one(raw: bytes) -> Insn:
    decoder = ic.Decoder(64, raw)
    ins = decoder.decode()
    if ins.is_invalid or ins.len != len(raw):
        raise ValueError("not one x86-64 instruction: " + raw.hex())
    return Insn(bytes(raw), ins)


def encode(ins) -> Insn:
    encoder = ic.Encoder(64)
    try:
        encoder.encode(ins, 0)
    except Exception as exc:  # iced raises a plain ValueError for an invalid form
        raise ValueError(str(exc)) from exc
    return decode_one(encoder.take_buffer())


def location(register):
    """The engine's name for the storage a register belongs to, or None for RIP and friends."""
    if register in sem.REG:
        return sem.REG[register][0]
    if register == ic.Register.NONE or ic.RegisterExt.is_ip(register):
        return None
    return sem.REG_NAME[ic.RegisterExt.full_register(register)].lower()


@lru_cache(maxsize=65536)
def _info(raw: bytes) -> Info:
    ins = decode_one(raw).ins
    facts = FACTORY.info(ins)
    uses, defs, kills = set(), set(), set()
    touches_sp = False
    for used in facts.used_registers():
        name = location(used.register)
        if name is None:
            continue
        touches_sp |= name == "rsp"
        access = used.access
        general = used.register in sem.REG
        whole = general and sem.REG[used.register][2] >= 32
        if access in (A.READ, A.COND_READ, A.READ_WRITE, A.READ_COND_WRITE):
            uses.add(name)
        if access in (A.WRITE, A.READ_WRITE, A.COND_WRITE, A.READ_COND_WRITE):
            defs.add(name)
            if access in (A.WRITE, A.READ_WRITE) and whole:
                kills.add(name)
            else:
                uses.add(name)      # the old contents survive in part, or on one path
    for bits, target in ((ins.rflags_read, uses),):
        target.update(FLAG_BITS[b] for b in FLAG_BITS if bits & b)
    written = ins.rflags_modified
    for b, name in FLAG_BITS.items():
        if written & b:
            defs.add(name)
            kills.add(name)         # written, cleared, set or undefined: the old value is gone
    flow = ins.flow_control
    direct = flow in (FLOW.CONDITIONAL_BRANCH, FLOW.UNCONDITIONAL_BRANCH)
    unknown_flags = (ins.rflags_modified | ins.rflags_read) & ~KNOWN_BITS
    barrier = (
        (flow != FLOW.NEXT and not direct) or ins.is_privileged or ins.is_string_instruction
        or ins.is_save_restore_instruction or ins.mnemonic in SYSTEM or bool(unknown_flags)
        or ins.code == ic.Code.INVALID
    )
    memory = bool(facts.used_memory()) or any(
        ins.op_kind(i) == ic.OpKind.MEMORY for i in range(ins.op_count)
    ) and ins.mnemonic not in (ic.Mnemonic.LEA, ic.Mnemonic.NOP)
    is_modelled = not barrier and not direct and sem.modelled(ins)
    # A kill must hold on every execution. Where there are semantics, they decide; elsewhere
    # the decoder's word is taken except for the one family known to write conditionally.
    if is_modelled:
        certain = sem.overwritten(ins)
        kills = {k for k in kills if k in certain or k not in sem.GPRS and k not in STATUS}
    elif ins.mnemonic in COUNTED:
        kills -= STATUS
    if ins.mnemonic in KEEPS_DESTINATION:
        kills -= {location(ins.op0_register)}
    uses |= defs - kills        # what is not certainly replaced may still be read later
    pure = (is_modelled and not memory and not touches_sp and not ins.is_stack_instruction
            and not ins.is_ip_rel_memory_operand and ins.mnemonic != ic.Mnemonic.NOP)
    features = frozenset(CPUID[f] for f in ins.cpuid_features())
    return Info(
        text=FORMATTER.format(ins), size=ins.len, uses=frozenset(uses), defs=frozenset(defs),
        kills=frozenset(kills), barrier=barrier, branch=direct,
        boundary=flow in (FLOW.CALL, FLOW.INDIRECT_CALL, FLOW.RETURN) and ins.mnemonic not in SYSTEM,
        conditional=flow == FLOW.CONDITIONAL_BRANCH, memory=memory, pure=pure,
        modelled=is_modelled, features=features,
        padding=ins.mnemonic == ic.Mnemonic.NOP or (ins.mnemonic == ic.Mnemonic.XCHG and ins.len == 2
                                                    and raw == b"\x66\x90"),
    )


def llvm_features(insn: Insn):
    """LLVM target features an instruction needs, or None if it may not be introduced at all."""
    needed = set()
    for name in _info(insn.raw).features:
        if name in BASELINE:
            continue
        if name not in LLVM_FEATURE:
            return None
        needed.add(LLVM_FEATURE[name])
    return frozenset(needed)


class X86_64(FormalISA):
    name = "x86_64"
    triples = ("x86_64-",)

    def __init__(self, *, flags_dead_at_exit=None, arch=None):
        if flags_dead_at_exit is None:
            flags_dead_at_exit = os.getenv("PARE_X86OPT_ABI_FLAGS", "live") == "dead"
        self.flags_dead_at_exit = flags_dead_at_exit
        self.arch = arch or os.getenv("PARE_X86OPT_UARCH", "RKL")

    # --- decoding and facts -------------------------------------------------
    def decode(self, code, ip=0):
        out = []
        decoder = ic.Decoder(64, code, ip=ip)
        offset = 0
        for ins in decoder:
            if ins.is_invalid:
                raise ValueError(f"undecodable bytes at +{offset:#x}")
            out.append(Insn(bytes(code[offset:offset + ins.len]), ins))
            offset += ins.len
        if offset != len(code):
            raise ValueError("trailing bytes")
        return out

    def info(self, insn):
        return _info(insn.raw)

    def exit_live(self):
        """Everything, unless the System V rule that status flags do not survive a call or
        return is opted into. DF always stays live."""
        live = set(sem.GPRS) | {"df"}
        if not self.flags_dead_at_exit:
            live |= set(sem.FLAGS)
        return frozenset(live)

    def tracked(self):
        return frozenset(sem.GPRS) | frozenset(sem.FLAGS)

    def same(self, a, b):
        """The same operation on the same operands. Where a target is a matter of layout
        (a jump, a call, a RIP-relative address), the assembler chose it again, and a jump
        may have changed between its short and near forms."""
        x, y = a.ins, b.ins
        near = (ic.OpKind.NEAR_BRANCH16, ic.OpKind.NEAR_BRANCH32, ic.OpKind.NEAR_BRANCH64)
        if x.op_count and x.op0_kind in near:
            return (bool(y.op_count) and y.op0_kind in near and x.mnemonic == y.mnemonic
                    and x.condition_code == y.condition_code)
        if x.code != y.code or x.len != y.len:
            return False
        if x.is_ip_rel_memory_operand or y.is_ip_rel_memory_operand:
            x, y = x.copy(), y.copy()
            x.memory_displacement = y.memory_displacement = 0
        return x == y

    # --- rewrite primitives for the engine's moves ---------------------------
    def copy_of(self, insn):
        """(destination, source) for a full-register copy `mov %src, %dst` of 32 or 64 bits."""
        ins = insn.ins
        if (ins.mnemonic != ic.Mnemonic.MOV or ins.op_count != 2
                or ins.op0_kind != ic.OpKind.REGISTER or ins.op1_kind != ic.OpKind.REGISTER
                or ins.op0_register not in sem.REG or ins.op1_register not in sem.REG):
            return None
        dst, src = sem.REG[ins.op0_register], sem.REG[ins.op1_register]
        if dst[2] < 32 or dst[0] == src[0] or "rsp" in (dst[0], src[0]):
            return None
        return dst[0], src[0]

    def substitute(self, insn, old, new):
        """Read `new` wherever the instruction read `old`. None if it also writes `old`."""
        ins = insn.ins
        if ins.is_ip_rel_memory_operand or ins.flow_control != FLOW.NEXT:
            return None
        facts = FACTORY.info(ins)
        if any(location(u.register) == old and u.access not in (A.READ, A.COND_READ)
               for u in facts.used_registers()):
            return None
        out = ins.copy()
        changed = False
        for i in range(ins.op_count):
            if ins.op_kind(i) == ic.OpKind.REGISTER and ins.op_register(i) in sem.REG:
                full, lo, width = sem.REG[ins.op_register(i)]
                if full == old:
                    if (new, lo, width) not in SUBREG:
                        return None
                    out.set_op_register(i, SUBREG[new, lo, width])
                    changed = True
        for attr in ("memory_base", "memory_index"):
            register = getattr(ins, attr)
            if register in sem.REG and sem.REG[register][0] == old:
                full, lo, width = sem.REG[register]
                setattr(out, attr, SUBREG[new, lo, width])
                changed = True
        if not changed:
            return None
        try:
            return encode(out)
        except ValueError:
            return None

    def fuse(self, a, b):
        """Single instructions that might stand for the pair `a; b`. Unverified suggestions."""
        pair = self.copy_of(a)
        if pair is None:
            return self.fold_address(a, b)
        dst, src = pair
        x, y = a.ins, b.ins
        width = sem.REG[x.op0_register][2]
        if (y.op_count != 2 or y.op0_kind != ic.OpKind.REGISTER or y.op0_register != x.op0_register):
            return []
        d, s = x.op0_register, x.op1_register
        wide = SUBREG[src, 0, 64]
        name = sem.MNEMONIC[y.mnemonic]
        out = []

        def lea(**memory):
            code = ic.Code.LEA_R64_M if width == 64 else ic.Code.LEA_R32_M
            out.append(ic.Instruction.create_reg_mem(code, d, ic.MemoryOperand(**memory)))

        immediate = y.op1_kind in sem.IMMEDIATES
        if name in ("SHL", "SHR", "SAR") and y.op1_kind == ic.OpKind.REGISTER and y.op1_register == ic.Register.CL:
            if src != "rcx" and dst != "rcx":
                code = getattr(ic.Code, f"VEX_{name}X_R{width}_RM{width}_R{width}")
                count = ic.Register.RCX if width == 64 else ic.Register.ECX
                out.append(ic.Instruction.create_reg_reg_reg(code, d, s, count))
        elif name in ("ROL", "ROR") and immediate:
            n = y.immediate(1) & (width - 1)
            right = n if name == "ROR" else (width - n) % width
            code = getattr(ic.Code, f"VEX_RORX_R{width}_RM{width}_IMM8")
            out.append(ic.Instruction.create_reg_reg_u32(code, d, s, right))
        elif name == "ADD" and y.op1_kind == ic.OpKind.REGISTER and y.op1_register in sem.REG:
            other = sem.REG[y.op1_register]
            if other[2] == width and other[0] not in (dst, "rsp"):
                lea(base=wide, index=SUBREG[other[0], 0, 64], scale=1)
        elif name in ("ADD", "SUB") and immediate:
            value = y.immediate(1)
            value -= (value >> 63) << 64
            value = -value if name == "SUB" else value
            if -(1 << 31) <= value < (1 << 31):
                lea(base=wide, displ=value, displ_size=1)
        elif name == "SHL" and immediate and y.immediate(1) in (1, 2, 3):
            lea(index=wide, scale=1 << y.immediate(1), displ_size=4)
        result = []
        for ins in out:
            try:
                result.append(encode(ins))
            except ValueError:
                pass
        return result

    def fold_address(self, a, b):
        """`lea M, r; add $c, r` as one `lea c+M, r`, and likewise for sub, inc and dec."""
        x, y = a.ins, b.ins
        if (x.mnemonic != ic.Mnemonic.LEA or x.is_ip_rel_memory_operand
                or x.segment_prefix != ic.Register.NONE or y.op_count < 1
                or y.op0_kind != ic.OpKind.REGISTER or y.op0_register != x.op0_register):
            return []
        name = sem.MNEMONIC[y.mnemonic]
        if name in ("INC", "DEC") and y.op_count == 1:
            delta = 1 if name == "INC" else -1
        elif name in ("ADD", "SUB") and y.op_count == 2 and y.op1_kind in sem.IMMEDIATES:
            delta = y.immediate(1)
            delta -= (delta >> 63) << 64
            delta = -delta if name == "SUB" else delta
        else:
            return []
        displacement = x.memory_displacement
        displacement -= (displacement >> 63) << 64
        total = displacement + delta
        if not -(1 << 31) <= total < (1 << 31):
            return []
        memory = ic.MemoryOperand(base=x.memory_base, index=x.memory_index,
                                  scale=x.memory_index_scale, displ=total, displ_size=1)
        try:
            return [encode(ic.Instruction.create_reg_mem(x.code, x.op0_register, memory))]
        except ValueError:
            return []

    def redundancy_hint(self, insn):
        """Instructions that are often no-ops in context: compares, extensions and masks."""
        ins = insn.ins
        name = sem.MNEMONIC.get(ins.mnemonic, "")
        if name in ("TEST", "CMP", "MOVZX", "MOVSX", "MOVSXD", "CDQE", "CWDE"):
            return True
        return name == "AND" and ins.op1_kind in sem.IMMEDIATES

    def render(self, insn):
        return "\t" + insn.text

    def required_features(self, insn):
        return llvm_features(insn)

    # --- the three verdicts ---------------------------------------------------
    def difference(self, before, after, live_out):
        try:
            return sem.difference([i.ins for i in before], [i.ins for i in after], live_out)
        except sem.Unmodelled as exc:
            raise Unprovable(f"unmodelled: {exc}") from exc

    def prove(self, before, after, live_out, timeout_ms=4000):
        formula = self.difference(before, after, live_out)
        if formula is None:
            raise Unprovable("memory_accesses_differ")
        try:
            used, ms = solve("both", formula, [], timeout_ms)
        except Reject as exc:
            raise Unprovable(f"smt: {exc}") from exc
        if used != "both":
            raise Unprovable("smt: single solver")
        return {"solvers": "bitwuzla+z3", "verdict": "unsat", "ms": round(ms, 3)}

    def certify(self, before, after, live_out, features, workdir) -> Certificate:
        return antt.certify([i.raw for i in before], [i.raw for i in after],
                            frozenset(live_out) & self.tracked(),
                            self.model_features(before + after), workdir,
                            choices=[self.undefined_results(i) for i in before + after])

    def job(self, before, after, live_out, extra=0):
        return antt.Job(tuple(i.raw for i in before), tuple(i.raw for i in after),
                        frozenset(live_out) & self.tracked(),
                        tuple(self.model_features(before + after)),
                        tuple(self.undefined_results(i) + extra for i in before + after))

    def cert_key(self, before, after, live_out):
        return self.job(before, after, live_out).key

    def certify_many(self, requests, workdir):
        """A whole batch of (before, after, live_out) in one checker run, every strategy
        side by side. Returns a Certificate or an Unprovable for each, in order."""
        out = [None] * len(requests)
        pending = list(range(len(requests)))
        for extra in (0, 1):
            if not pending:
                break
            jobs = {i: self.job(*requests[i], extra=extra) for i in pending}
            start = time.perf_counter()
            verdicts = antt.check_all(list(jobs.values()), Path(workdir) / f"batch-{extra}")
            seconds = (time.perf_counter() - start) / max(1, len(jobs))
            still = []
            for i, job in jobs.items():
                strategy, sha, why = verdicts[job.key]
                if strategy:
                    out[i] = antt.certificate(job, strategy, sha, seconds)
                else:
                    still.append(i)
                    if out[i] is None:
                        out[i] = Unprovable("antt: " + why)
            pending = still
        return out

    def prover_id(self):
        return antt.prover_id()

    def model_features(self, insns):
        names = set()
        for insn in insns:
            names |= {n for n in self.info(insn).features if n not in BASELINE}
        return sorted(names)

    def undefined_results(self, insn):
        """How many processor-defined choices the formal model asks about for this instruction.
        A wrong guess cannot certify anything: the theorem then fails to reach `ret`."""
        ins = insn.ins
        return 1 if ins.rflags_undefined or ins.mnemonic in (ic.Mnemonic.BSF, ic.Mnemonic.BSR) else 0

    def cost(self, before, after, loop=True):
        return {"arch": self.arch, "before": uica.predict(before, self.arch),
                "after": uica.predict(after, self.arch)}
