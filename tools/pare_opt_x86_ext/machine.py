"""The blocks of a survey as machine code, and the meaning of the instructions that `pare_x86_core` and `pare_x86_audit` lack."""
import collections
import ctypes
import functools
import hashlib
import importlib.util
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from pare_opt_x86_ext import kernels, turns  # noqa: E402
from pare_x86_audit import binary_check  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv, extract, from_bytes, require  # noqa: E402

X = binary_check.X  # x86sem with more instructions
_spec = importlib.util.spec_from_file_location("pare_x86_core.inductive_for_ext", ROOT / "tools/pare_x86_core/inductive.py")
I = sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)  # noqa: E741  a copy of its own, on top of that
_spec.loader.exec_module(I)
I.X = X
M, OK = iced.Mnemonic, iced.OpKind
OUT = ROOT / "target/pare-opt-x86-ext"
Z3 = turns.OnZ3()


# -- instructions -------------------------------------------------------------------------------------------------------

def lanes(v, w):
    return X.lanes(v, w)


def _put(st, ins, parts):
    st.set_vreg(ins.op0_register, from_bytes(parts), X.vex(ins))
    return X._fall(ins)


def _scalar_source(st, ins, i, w):
    """The lowest element of operand i, a register or w bits of memory."""
    if ins.op_kind(i) == OK.REGISTER:
        return extract(w - 1, 0, st.vreg(ins.op_register(i)))
    v = X.load(st, ins)
    require(v.size() == w, "scalar operand width")
    return v


def _packed(name, w):
    """vaddps and its family: one function per lane, named by the operation."""
    def run(st, ins):
        a, b = X._sources(st, ins)
        return _put(st, ins, [Z3.ieee(name, w, [x, y]) for x, y in zip(lanes(a, w), lanes(b, w))])
    return run


def _single(name, w):
    """vaddss and its family: the other lanes come from the first source."""
    def run(st, ins):
        require(X.vex(ins), "only VEX forms of scalar floating point")
        a = st.vreg(ins.op1_register)
        return _put(st, ins, [Z3.ieee(name, w, [extract(w - 1, 0, a), _scalar_source(st, ins, 2, w)]), extract(127, w, a)])
    return run


def _root(w):
    def run(st, ins):
        return _put(st, ins, [Z3.ieee("fsqrt", w, [x]) for x in lanes(X._vec_source(st, ins, 1, X.op_bits(ins, 0)), w)])
    return run


def _fused(order, w):
    """vfmaddXYZps a, b, c: X * Y + Z where 1, 2, 3 are a, b, c."""
    def run(st, ins):
        bits = X.op_bits(ins, 0)
        v = [st.vreg(ins.op0_register), st.vreg(ins.op1_register), X._vec_source(st, ins, 2, bits)]
        x, y, t = (lanes(v[int(k) - 1], w) for k in order)
        return _put(st, ins, [Z3.ieee("fma", w, list(p)) for p in zip(x, y, t)])
    return run


# vcmpps by immediate, as in `turns.FCMP`: less, greater, equal, unordered. Signalling or quiet makes no difference to the result.
CMP = {0: 4, 1: 1, 2: 5, 3: 8, 4: 11, 5: 14, 6: 10, 7: 7, 8: 12, 9: 9, 10: 13, 11: 0, 12: 3, 13: 6, 14: 2, 15: 15}


def _compare(w):
    def run(st, ins):
        a, b = X._sources(st, ins, 1)
        relation = CMP[ins.immediate(ins.op_count - 1) & 15]
        return _put(st, ins, [z.SignExt(w - 1, turns.compare(Z3, relation, x, y)) for x, y in zip(lanes(a, w), lanes(b, w))])
    return run


def _extreme(least, w):
    """vminps a, b: a < b ? a : b, and b if one of them is no number. For vmaxps the other way round."""
    def run(st, ins):
        a, b = X._sources(st, ins)
        less = lambda x, y: Z3.ieee("less", 1, [x, y] if least else [y, x]) == bv(1, 1)  # noqa: E731
        return _put(st, ins, [z.If(less(x, y), x, y) for x, y in zip(lanes(a, w), lanes(b, w))])
    return run


def _convert(name, source, target):
    """One element after the other, from the lower part of the source if that one is narrower."""
    def run(st, ins):
        bits = X.op_bits(ins, 0)
        if source <= target:
            need = bits // target * source
            v = X.load(st, ins) if ins.op1_kind == OK.MEMORY else extract(need - 1, 0, st.vreg(ins.op1_register))
            require(v.size() == need, "conversion width")
            return _put(st, ins, [Z3.ieee(name, target, [x]) for x in lanes(v, source)])
        v = X.load(st, ins) if ins.op1_kind == OK.MEMORY else st.vreg(ins.op1_register)
        out = [Z3.ieee(name, target, [x]) for x in lanes(v, source)]
        return _put(st, ins, out + [bv(0, bits - target * len(out))] if target * len(out) < bits else out)
    return run


def _blend(w):
    """vblendvps: the highest bit of each lane of the mask chooses."""
    def run(st, ins):
        a, b = X._sources(st, ins, 1)
        mask = st.vreg(ins.op_register(3))
        return _put(st, ins, [z.If(X.msb(m), y, x) for x, y, m in zip(lanes(a, w), lanes(b, w), lanes(mask, w))])
    return run


def _permute(w):
    """vpermd, vpermps: any lane of the last operand to any place. The numbers come from the first source."""
    def run(st, ins):
        order, v = X._sources(st, ins)
        table = lanes(v, w)
        return _put(st, ins, [X.mux(table, extract(2, 0, k)) for k in lanes(order, w)])
    return run


def _halves(st, ins):
    """vperm2i128: each half is one of four, or zero."""
    a, b = X._sources(st, ins, 1)
    k, four = ins.immediate(ins.op_count - 1), lanes(a, 128) + lanes(b, 128)
    return _put(st, ins, [bv(0, 128) if k >> s & 8 else four[k >> s & 3] for s in (0, 4)])


def _variable(w, op):
    """vpsllvd and its family: a count of its own for each lane."""
    def run(st, ins):
        a, n = X._sources(st, ins)
        return _put(st, ins, [op(x, k) for x, k in zip(lanes(a, w), lanes(n, w))])
    return run


def _dot(st, ins):
    """vpdpwssd: two signed products of 16 bits each, added to a sum of 32."""
    bits = X.op_bits(ins, 0)
    s, a, b = st.vreg(ins.op0_register), st.vreg(ins.op1_register), X._vec_source(st, ins, 2, bits)
    wide = lambda v: [z.SignExt(16, x) for x in lanes(v, 16)]  # noqa: E731
    p = [x * y for x, y in zip(wide(a), wide(b))]
    return _put(st, ins, [t + p[2 * i] + p[2 * i + 1] for i, t in enumerate(lanes(s, 32))])


def _absolute(w):
    def run(st, ins):
        return _put(st, ins, [z.If(X.msb(x), -x, x) for x in lanes(X._vec_source(st, ins, 1, X.op_bits(ins, 0)), w)])
    return run


def _saturated(w, op, signed):
    """vpaddusb and its family."""
    def one(x, y):
        wide = (z.SignExt if signed else z.ZeroExt)(2, x), (z.SignExt if signed else z.ZeroExt)(2, y)
        r = wide[0] + wide[1] if op == "add" else wide[0] - wide[1]
        low, top = (-(1 << w - 1), (1 << w - 1) - 1) if signed else (0, (1 << w) - 1)
        return extract(w - 1, 0, z.If(r > bv(top, w + 2), bv(top, w + 2), z.If(r < bv(low, w + 2), bv(low, w + 2), r)))
    return X._binary(X._each(w, one))


def _high(signed):
    """vpmulhw, vpmulhuw: the upper half of each product."""
    wide = z.SignExt if signed else z.ZeroExt
    return X._binary(X._each(16, lambda x, y: extract(31, 16, wide(16, x) * wide(16, y))))


def _rounded(st, ins):
    """vpmulhrsw"""
    a, b = X._sources(st, ins)
    out = [extract(16, 1, extract(31, 14, z.SignExt(16, x) * z.SignExt(16, y)) + bv(1, 18)) for x, y in zip(lanes(a, 16), lanes(b, 16))]
    return _put(st, ins, out)


def _mean(w):
    """vpavgb"""
    return X._binary(X._each(w, lambda x, y: extract(w, 1, z.ZeroExt(1, x) + z.ZeroExt(1, y) + bv(1, w + 1))))


def _signed_product(st, ins):
    """vpmuldq: the lower halves of 64-bit lanes as signed numbers."""
    a, b = X._sources(st, ins)
    return _put(st, ins, [z.SignExt(32, extract(31, 0, x)) * z.SignExt(32, extract(31, 0, y)) for x, y in zip(lanes(a, 64), lanes(b, 64))])


def _duplicate(w, odd):
    """vmovsldup, vmovshdup, vmovddup"""
    def run(st, ins):
        parts = lanes(X._vec_source(st, ins, 1, X.op_bits(ins, 0)), w)
        return _put(st, ins, [parts[i | 1 if odd else i & ~1] for i in range(len(parts))])
    return run


def _install():
    more = {M.VPERMD: _permute(32), M.VPERMPS: _permute(32), M.VPERM2I128: _halves, M.VPERM2F128: _halves, M.VPDPWSSD: _dot,
            M.VPMULHW: _high(True), M.VPMULHUW: _high(False), M.VPMULHRSW: _rounded, M.VPAVGB: _mean(8), M.VPAVGW: _mean(16), M.VPMULDQ: _signed_product,
            M.VMOVSLDUP: _duplicate(32, False), M.VMOVSHDUP: _duplicate(32, True),
            M.VCVTDQ2PS: _convert("sitofp", 32, 32), M.VCVTDQ2PD: _convert("sitofp", 32, 64), M.VCVTPS2PD: _convert("fpext", 32, 64), M.VCVTPD2PS: _convert("fptrunc", 64, 32),
            M.VUNPCKLPS: X._binary(X._unpack(32, False)), M.VUNPCKHPS: X._binary(X._unpack(32, True)), M.VUNPCKLPD: X._binary(X._unpack(64, False)), M.VUNPCKHPD: X._binary(X._unpack(64, True))}
    for w, d in ((32, "D"), (64, "Q")):
        more[getattr(M, "VPSLLV" + d)] = _variable(w, lambda x, k: x << k)
        more[getattr(M, "VPSRLV" + d)] = _variable(w, z.LShR)
    more[M.VPSRAVD] = _variable(32, lambda x, k: x >> k)
    for w, n in ((8, "B"), (16, "W"), (32, "D")):
        more[getattr(M, "VPABS" + n)] = _absolute(w)
        if w < 32:
            for op, name in (("add", "VPADD"), ("sub", "VPSUB")):
                more[getattr(M, name + "S" + n)] = _saturated(w, op, True)
                more[getattr(M, name + "US" + n)] = _saturated(w, op, False)
    for w, p in ((32, "S"), (64, "D")):
        for name in ("add", "sub", "mul", "div"):
            more[getattr(M, f"V{name.upper()}P{p}")] = _packed("f" + name, w)
            more[getattr(M, f"V{name.upper()}S{p}")] = _single("f" + name, w)
        more[getattr(M, "VSQRTP" + p)] = _root(w)
        more[getattr(M, "VCMPP" + p)] = _compare(w)
        more[getattr(M, "VMINP" + p)], more[getattr(M, "VMAXP" + p)] = _extreme(True, w), _extreme(False, w)
        more[getattr(M, "VBLENDVP" + p)] = _blend(w)
        more[getattr(M, "VBLENDP" + p)] = binary_check._select(w)
        for order, k in (("132", "132"), ("213", "213"), ("231", "231")):
            more[getattr(M, f"VFMADD{order}P{p}")] = _fused((k[0], k[1], k[2]), w)
    for k, run in more.items():
        X._EXEC.setdefault(k, run)
    return {k for k, run in more.items() if X._EXEC[k] is run}


ADDED = _install()
FLOAT = {k for k in ADDED if re.search(r"^V(ADD|SUB|MUL|DIV|SQRT|MIN|MAX|CMP)[PS][SD]$|^VCVT|^VFMADD", X.MNEMONIC.get(k, ""))}  # functions without a meaning


# -- blocks as machine code -----------------------------------------------------------------------------------------------

def run(*command, **more):
    r = subprocess.run([str(x) for x in command], capture_output=True, **more)
    if r.returncode:
        raise SystemExit(f"{command[0]}: {r.stderr.decode(errors='replace')[-2000:]}")
    return r.stdout


def compiled(path, names=None):
    """{function: machine code with the constants behind it} for the module of blocks at `path`, as LLVM compiles it for this
    processor. The target features stand in the functions, so both flavours of a build have blocks of their own."""
    text = Path(path).read_bytes()
    store = OUT / "blocks" / hashlib.sha256(text + Path(__file__).read_bytes()).hexdigest()[:24]
    names = [n for n in re.findall(r"^define [^@]*@(pare_ext_\w+)\(", text.decode(), re.M) if names is None or n in names]
    if all((store / n).exists() for n in names):
        return {n: (store / n).read_bytes() for n in names}
    store.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        run(kernels.LLVM / "opt", "-passes=default<O3>", path, "-o", d / "k.bc")
        run(kernels.LLVM / "llc", "-O3", "-function-sections", "-filetype=obj", d / "k.bc", "-o", d / "k.o")
        for n in names:
            (d / "one.ld").write_text("SECTIONS { .text 0 : SUBALIGN(32) { *(.text.%s) *(.rodata*) } /DISCARD/ : { *(*) } }" % n)
            run("ld", "-T", d / "one.ld", "-e", n, d / "k.o", "-o", d / "k.elf")
            run("objcopy", "-O", "binary", "--only-section=.text", d / "k.elf", d / "k.bin")
            (store / n).write_bytes((d / "k.bin").read_bytes())
    return {n: (store / n).read_bytes() for n in names}


_INFO = iced.InstructionInfoFactory()
_READ = (iced.OpAccess.READ, iced.OpAccess.READ_WRITE, iced.OpAccess.COND_READ, iced.OpAccess.READ_COND_WRITE)
_WRITE = (iced.OpAccess.WRITE, iced.OpAccess.READ_WRITE, iced.OpAccess.COND_WRITE, iced.OpAccess.READ_COND_WRITE)


def decode(code):
    """The instructions up to the return. Blocks have no branches."""
    out = []
    for ins in iced.Decoder(64, code, ip=0):
        if ins.is_invalid:
            raise ValueError("a block that cannot be decoded")
        if ins.flow_control == iced.FlowControl.RETURN:
            return out
        if ins.flow_control != iced.FlowControl.NEXT:
            raise ValueError("a block with a branch")
        out.append(ins)
    raise ValueError("a block without an end")


def cost(code, streams):
    """Instructions of a block that have to be done again for every block. What only depends on constants, on tables and on numbers
    from before the loop is computed in front of it, or folded into an operand, as long as there are registers."""
    ins = decode(code)
    base = iced.RegisterExt.full_register
    moving = {base(r) for r in (iced.Register.RSI, iced.Register.RDX, iced.Register.RCX, iced.Register.R8, iced.Register.R9)[:streams]}
    out = 0
    for i in ins:
        if i.mnemonic in (M.VZEROUPPER, M.NOP, M.PUSH, M.POP):
            continue
        used = _INFO.info(i).used_registers()
        reads, writes = {base(u.register) for u in used if u.access in _READ}, {base(u.register) for u in used if u.access in _WRITE}
        if reads & moving or any(m.access in _WRITE for m in _INFO.info(i).used_memory()):
            out += 1
            moving |= writes
        else:
            moving -= writes
    return out


def census(folder):
    """mnemonic -> how often, over all blocks of a survey, for those without a meaning here."""
    out = collections.Counter()
    for m in kernels.survey(folder):
        if m["blocks"].exists():
            for n, code in compiled(m["blocks"]).items():
                out.update(X.MNEMONIC.get(i.mnemonic, "?") for i in decode(code) if not X.modelled(i))
    return out


@functools.lru_cache(None)
def quiet():
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
