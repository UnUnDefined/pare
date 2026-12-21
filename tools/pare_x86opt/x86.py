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

from . import antt, memo, trees, uica, x86mem, x86native, x86sem as sem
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


def semantics_id():
    """What every fact and verdict computed here depends on besides its question: this
    backend's sources, the solver front end, and the libraries under them."""
    global _SEMANTICS
    if _SEMANTICS is None:
        here = Path(__file__).resolve().parent
        import bitwuzla
        import z3
        _SEMANTICS = memo.digest(
            here / "x86.py", here / "x86sem.py", here / "x86mem.py", here / "x86native.py",
            here / "isa.py", here.parent / "pare_tv/solver.py", here.parent / "pare_tv/llvm.py",
            getattr(ic, "__version__", "iced"), z3.get_version_string(),
            getattr(bitwuzla, "__version__", "bitwuzla"))
    return _SEMANTICS


_SEMANTICS = None
_INFO = None


@lru_cache(maxsize=None)
def _info(raw: bytes) -> Info:
    """Facts about one instruction's bytes. They are a function of the bytes and of this
    backend's sources, so they are kept across builds under that salt."""
    global _INFO
    if _INFO is None:
        _INFO = memo.table("info", semantics_id())
    table = _INFO
    found = table.get(raw)
    if found is None:
        found = _facts(raw)
        table.put(raw, found)
    return found


def _facts(raw: bytes) -> Info:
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
    # A kill must hold on every execution. Where there are semantics, they decide; elsewhere
    # the decoder's word is taken except for the one family known to write conditionally.
    certain = None
    if not barrier and not direct:
        try:
            certain = sem.overwritten(ins, among=kills)
        except sem.Unmodelled:
            pass
    is_modelled = certain is not None
    if is_modelled:
        kills = {k for k in kills if k in certain or k not in sem.GPRS and k not in STATUS}
    elif ins.mnemonic in COUNTED:
        kills -= STATUS
    if ins.mnemonic in KEEPS_DESTINATION:
        kills -= {location(ins.op0_register)}
    uses |= defs - kills        # what is not certainly replaced may still be read later
    pure = (is_modelled and not memory and not touches_sp and not ins.is_stack_instruction
            and not ins.is_ip_rel_memory_operand and ins.mnemonic != ic.Mnemonic.NOP)
    features = frozenset(CPUID[f] for f in ins.cpuid_features())
    accesses = tuple((a.cell, a.read, a.write) for a in x86mem.accesses(raw))
    # With memory in the picture a store has semantics too: the bytes it leaves there.
    with_memory = is_modelled
    if not is_modelled and not barrier and not direct and any(w for _, _, w in accesses):
        with_memory = sem.modelled(ins, memory=True)
    move = x86mem.plain_move(ins)
    transfer = ()
    if move and move[1] in sem.REG and sem.REG[move[1]][1] == 0 and len(accesses) == 1:
        full, _, width = sem.REG[move[1]]
        # Loading the cell into the register it was stored from changes nothing only if the
        # store took the whole register: a 32-bit load clears the upper half.
        transfer = (move[0], full, width // 8, move[0] == "load" or width == 64)
    return Info(
        accesses=accesses, transfer=transfer, sp_delta=x86mem.sp_delta(ins, defs),
        takes_frame=x86mem.takes_frame_address(ins, uses, defs), modelled_memory=with_memory,
        text=FORMATTER.format(ins), size=ins.len, uses=frozenset(uses), defs=frozenset(defs),
        kills=frozenset(kills), barrier=barrier, branch=direct,
        boundary=flow in (FLOW.CALL, FLOW.INDIRECT_CALL, FLOW.RETURN) and ins.mnemonic not in SYSTEM,
        conditional=flow == FLOW.CONDITIONAL_BRANCH, memory=memory, pure=pure,
        modelled=is_modelled, features=features,
        padding=ins.mnemonic == ic.Mnemonic.NOP or (ins.mnemonic == ic.Mnemonic.XCHG and ins.len == 2
                                                    and raw == b"\x66\x90"),
        terminal=flow in (FLOW.UNCONDITIONAL_BRANCH, FLOW.INDIRECT_BRANCH, FLOW.RETURN)
        or ins.mnemonic == ic.Mnemonic.UD2,
        reach=(-128, 127) if direct and ins.len == 2 else (),
        indirect=flow == FLOW.INDIRECT_BRANCH,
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
    def difference(self, before, after, live_out, memory=False, assume=()):
        try:
            if memory:
                return sem.memory_difference([i.ins for i in before], [i.ins for i in after],
                                             live_out, assume)
            return sem.difference([i.ins for i in before], [i.ins for i in after], live_out)
        except sem.Unmodelled as exc:
            raise Unprovable(f"unmodelled: {exc}") from exc

    def reload(self, insn, holder):
        """A register copy that leaves what the plain load `insn` leaves, given that the bytes
        it loads are the low bytes of `holder`. An unverified suggestion."""
        move = self.info(insn).transfer
        if not move or move[0] != "load" or move[2] not in (4, 8) or holder == "rsp":
            return None
        bits = move[2] * 8
        code = ic.Code.MOV_R64_RM64 if bits == 64 else ic.Code.MOV_R32_RM32
        try:
            return encode(ic.Instruction.create_reg_reg(code, SUBREG[move[1], 0, bits],
                                                        SUBREG[holder, 0, bits]))
        except ValueError:
            return None

    def operand(self, insn, holder):
        """The instruction reading `holder` where it read its memory operand. An unverified
        suggestion."""
        ins = insn.ins
        places = [i for i in range(ins.op_count) if ins.op_kind(i) == ic.OpKind.MEMORY]
        bits = ic.MemorySizeExt.size(ins.memory_size) * 8
        if (len(places) != 1 or ins.mnemonic == ic.Mnemonic.LEA or (holder, 0, bits) not in SUBREG
                or holder == "rsp"):
            return None
        out = ins.copy()
        setattr(out, f"op{places[0]}_kind", ic.OpKind.REGISTER)
        setattr(out, f"op{places[0]}_register", SUBREG[holder, 0, bits])
        try:
            return encode(out)
        except (ValueError, TypeError):
            return None

    def semantics_id(self):
        return semantics_id()

    def differ(self, before, after, live_out):
        """Run both on this processor from a few states. Only a difference is an answer."""
        seed = memo.digest(b"".join(i.raw for i in before), b"".join(i.raw for i in after))
        return x86native.differ(before, after, [self.info(i) for i in before + after],
                                frozenset(live_out) & self.tracked(),
                                seed=int.from_bytes(seed[:4], "little"))

    def prove(self, before, after, live_out, timeout_ms=4000, memory=False, assume=()):
        formula = self.difference(before, after, live_out, memory, assume)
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

    def cert_key(self, before, after, live_out, facts=None):
        if facts:
            return antt.memory_key(self.job(before, after, live_out), facts)
        return self.job(before, after, live_out).key

    def certify_many(self, requests, workdir):
        """A whole batch of (before, after, live_out) in one checker run, every strategy
        side by side. Returns a Certificate or an Unprovable for each, in order."""
        out = [None] * len(requests)
        pending = [i for i, request in enumerate(requests) if len(request) < 4 or not request[3]]
        memory = [i for i in range(len(requests)) if i not in pending]
        if memory:
            jobs = [(self.job(*requests[i][:3]), requests[i][3],
                     ([self.shape(x) for x in requests[i][0]], [self.shape(x) for x in requests[i][1]]))
                    for i in memory]
            for i, result in zip(memory, antt.certify_memory(jobs, Path(workdir) / "memory")):
                out[i] = result
        requests = [request[:3] for request in requests]
        # A register certificate says the code asks nothing of the rest of the machine. With a
        # load in it that is false whatever else holds, so the first four strategies are not
        # asked. And the model's tree for a conditional move branches on a flag it is not
        # told, which none of them follows: evaluating it only exhausts the checker. Both go
        # to the proofs that follow the model's effect tree (`trees`), with whatever the four
        # leave undecided.
        later = {}
        for i in list(pending):
            both = requests[i][0] + requests[i][1]
            if any(self.info(x).memory for x in both):
                later[i] = Unprovable("antt: a memory access in a register certificate")
                pending.remove(i)
            elif any(x.ins.condition_code != ic.ConditionCode.NONE
                     and sem.MNEMONIC.get(x.ins.mnemonic, "").startswith("CMOV") for x in both):
                later[i] = Unprovable("antt: a conditional move, whose tree branches on a flag")
                pending.remove(i)
        # Nearly every certificate is found by evaluation or by linear arithmetic. The two
        # strategies that rewrite are asked only for what those leave, and so is a second
        # count of processor-defined choices.
        for extra, strategies in ((0, ("refl", "omega")), (0, ("simp", "bits")),
                                  (1, ("refl", "omega")), (1, ("simp", "bits"))):
            if not pending:
                break
            jobs = {i: self.job(*requests[i], extra=extra) for i in pending}
            start = time.perf_counter()
            verdicts = antt.check_all(list(jobs.values()),
                                      Path(workdir) / f"batch-{extra}-{strategies[0]}", strategies)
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
        for i in pending:
            later[i] = out[i]
        for i, refusal in later.items():
            out[i] = refusal
        if later and os.getenv("PARE_X86OPT_TREES", "1") != "0":
            order = sorted(later)
            asked = []
            for i in order:
                before, after, _ = requests[i]
                asked.append((self.job(*requests[i]),
                              ([self.info(x).text for x in before], [self.info(x).text for x in after]),
                              any(self.info(x).memory for x in before + after),
                              self.copy_of(before[0]) if before else None))
            try:
                results = trees.certify(asked, Path(workdir) / "trees")
            except (Unprovable, OSError) as failure:
                results = [Unprovable(str(failure))] * len(asked)
            for i, result in zip(order, results):
                if isinstance(result, Certificate):
                    out[i] = result
                else:
                    reason = str(result)
                    out[i] = Unprovable(f"{later[i]}; {reason[6:] if reason.startswith('antt: ') else reason}")
        return out

    def shape(self, insn):
        """How a memory certificate may describe the instruction: a plain `mov` between a slot
        and a register or an immediate, or an instruction that touches no memory. None for
        anything else. A wrong description cannot certify: the theorem is about the bytes, as
        the model decodes them."""
        ins, info = insn.ins, self.info(insn)
        if not info.accesses:
            return {"kind": "reg"} if info.modelled and not info.memory else None
        cell = info.accesses[0][0]
        if (len(info.accesses) != 1 or cell is None or cell.base == "rip"
                or ins.mnemonic != ic.Mnemonic.MOV or ins.segment_prefix != ic.Register.NONE
                or ins.memory_segment not in (ic.Register.SS, ic.Register.DS)):
            return None
        out = {"bits": cell.size * 8, "base": cell.base, "disp": cell.disp,
               "index": (cell.index, cell.scale) if cell.index else (),
               "seg": "ss" if ins.memory_segment == ic.Register.SS else "ds"}
        if info.transfer:
            kind, register, size, _ = info.transfer
            if size != cell.size or (kind == "load" and size not in (4, 8)):
                return None
            return dict(out, kind=kind, reg=register)
        if ins.op0_kind == ic.OpKind.MEMORY and ins.op1_kind in sem.IMMEDIATES:
            return dict(out, kind="storeimm", imm=ins.immediate(1) & ((1 << (cell.size * 8)) - 1))
        return None

    def prover_id(self):
        return antt.prover_id()

    def model_features(self, insns):
        """What the formal model's decoder must be told the processor has. CMOV is part of
        every x86-64 processor and of none of the model's baseline dialect."""
        names = set()
        for insn in insns:
            names |= {n for n in self.info(insn).features if n not in BASELINE or n == "CMOV"}
        return sorted(names)

    def undefined_results(self, insn):
        """How many processor-defined choices the formal model asks about for this instruction.
        A wrong guess cannot certify anything: the theorem then fails to reach `ret`."""
        ins = insn.ins
        return 1 if ins.rflags_undefined or ins.mnemonic in (ic.Mnemonic.BSF, ic.Mnemonic.BSR) else 0

    def cost(self, before, after, loop=True):
        return {"arch": self.arch, "before": uica.predict(before, self.arch),
                "after": uica.predict(after, self.arch)}
