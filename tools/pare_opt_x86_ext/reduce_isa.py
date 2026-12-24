"""The instructions that fold a vector into one number: halves, shifts and shuffles that bring lanes together, minima, maxima, sums, moves.

LLVM makes them of `llvm.vector.reduce.*`. As in `ifconv_isa.py`, a rule from here is used where the executor has none, which is so for
VPHMINPOSUW, and for all others `agree` proves with both solvers that the rule in use and the one from here say the same for all inputs.
So the rules are written in another way on purpose: a lane is found by shifting the whole register, a sum is the bits without the
carries plus the carries. Minima, maxima, comparisons and blends stand in `ifconv_isa` already, in another way as well; they are taken
from there. `against_cpu` and `against_model` compare what is installed with this processor and with x86-model.

To be folded into `machine.py` and `meaning.py` when the tracks are merged.
"""
import iced_x86 as iced
import z3 as z

from pare_opt_x86_ext import ifconv_isa, machine, meaning
from pare_opt_x86_ext.machine import M, X
from pare_x86_core import elf, solver
from pare_x86_core.solver import bv, conj, extract, from_bytes, require

OK = iced.OpKind


def _down(x, bits, w):
    """w bits of a register from this place on: the whole register shifted, and its lowest bits"""
    return extract(w - 1, 0, z.LShR(x, bv(bits, x.size())))


def _write(st, ins, value):
    require(X.vex(ins), "only VEX forms")
    st.set_vreg(ins.op0_register, value, True)
    return X._fall(ins)


def _half(st, ins):
    """vextracti128"""
    value = _down(st.vreg(ins.op1_register), 128 * (ins.immediate(2) & 1), 128)
    if ins.op0_kind == OK.REGISTER:
        return _write(st, ins, value)
    X.store(st, ins, value)
    return X._fall(ins)


def _bytes_down(st, ins):
    """vpsrldq: every 128 bits as one number, shifted. From 16 bytes on nothing is left."""
    count = ins.immediate(2) & 255
    return _write(st, ins, from_bytes([z.LShR(x, bv(8 * count, 128)) if count < 16 else bv(0, 128) for x in X.lanes(st.vreg(ins.op1_register), 128)]))


def _shuffle(st, ins):
    """vpshufd: two bits of the immediate for each place, a lane of the same 128 bits"""
    k, v = ins.immediate(2), X._vec_source(st, ins, 1, X.op_bits(ins, 0))
    return _write(st, ins, from_bytes([_down(x, 32 * (k >> 2 * i & 3), 32) for x in X.lanes(v, 128) for i in range(4)]))


def _element(w):
    """vpextrb and its family: the number of the lane counts modulo how many there are. The rest of a larger register gets zeros."""
    def run(st, ins):
        value = _down(st.vreg(ins.op1_register), w * (ins.immediate(2) & 128 // w - 1), w)
        if ins.op0_kind == OK.REGISTER:
            size = iced.RegisterExt.size(ins.op0_register) * 8
            st.set_reg(ins.op0_register, z.ZeroExt(size - w, value) if size > w else value)
        else:
            X.store(st, ins, value)
        return X._fall(ins)
    return run


def _low(w):
    """vmovd, vmovq: the lowest lane, from or to anywhere. A vector register gets zeros above it."""
    def run(st, ins):
        mask = bv((1 << w) - 1, 128)
        if ins.op1_kind == OK.REGISTER:
            r = ins.op1_register
            x = st.vreg(r) & mask if iced.RegisterExt.is_vector_register(r) else z.Concat(bv(0, 128 - w), st.reg(r))
        else:
            x = z.Concat(bv(0, 128 - w), X.load(st, ins))
        if ins.op0_kind == OK.REGISTER and iced.RegisterExt.is_vector_register(ins.op0_register):
            return _write(st, ins, x)
        X.write_op(st, ins, extract(w - 1, 0, x))
        return X._fall(ins)
    return run


def _sum(w):
    """vpaddb and its family: x ^ y is the sum without the carries, x & y are the carries"""
    def run(st, ins):
        a, b = X._sources(st, ins)
        return _write(st, ins, from_bytes([(x ^ y) + ((x & y) << bv(1, w)) for x, y in zip(X.lanes(a, w), X.lanes(b, w))]))
    return run


def _least_word(st, ins):
    """vphminposuw: the least of eight words without a sign, behind it the number of the first lane that holds it, then zeros"""
    words = X.lanes(X._vec_source(st, ins, 1, 128), 16)
    least, at = words[0], bv(0, 3)
    for i, x in enumerate(words[1:], 1):
        less = z.ULT(x, least)
        least, at = z.If(less, x, least), z.If(less, bv(i, 3), at)
    return _write(st, ins, z.Concat(bv(0, 109), at, least))


def rules():
    """{mnemonic: what it does}"""
    out = {M.VEXTRACTI128: _half, M.VPSRLDQ: _bytes_down, M.VPSHUFD: _shuffle, M.VMOVD: _low(32), M.VMOVQ: _low(64), M.VPHMINPOSUW: _least_word}
    for w, n in ((8, "B"), (16, "W"), (32, "D"), (64, "Q")):
        out[getattr(M, "VPADD" + n)] = _sum(w)
        out[getattr(M, "VPEXTR" + n)] = _element(w)
        if w < 64:
            for name in ("VPMINU", "VPMINS", "VPMAXU", "VPMAXS"):
                out[getattr(M, name + n)] = ifconv_isa.RULES[getattr(M, name + n)]
    return {**out, **{m: ifconv_isa.RULES[m] for m in (M.VPCMPGTQ, M.VPBLENDVB, M.VBLENDVPD)}}


RULES = rules()
# What else LLVM puts into a fold: sums of bytes, copies of a number, other shuffles, and the last step in general registers.
OTHERS = {M.VPSADBW, M.VPXOR, M.VPOR, M.VPAND, M.VPCMPEQD, M.VPSRLW, M.VPSRLD, M.VPSRLQ, M.VPSHUFLW, M.VPUNPCKHQDQ, M.VPUNPCKHDQ, M.VPUNPCKLDQ, M.VPUNPCKLQDQ, M.VPBLENDW, M.VPBLENDD,
          M.VPBROADCASTB, M.VPBROADCASTW, M.VPBROADCASTD, M.VPBROADCASTQ, M.VPINSRB, M.VPINSRW, M.VPINSRD, M.VPINSRQ,
          M.ADD, M.XOR, M.OR, M.AND, M.CMP, M.NOT, M.MOVZX, M.MOVSX, M.CMOVB, M.CMOVA, M.CMOVL, M.CMOVG, M.CMOVAE, M.CMOVBE, M.CMOVGE, M.CMOVLE}
MOVES = {M.MOV, M.VMOVDQU, M.VMOVDQA, M.VMOVUPS, M.VMOVAPS, M.VZEROUPPER, M.RET, M.NOP}  # only the processor is asked about these
FOLDS = frozenset(RULES) | OTHERS | MOVES


def install():
    """The mnemonics that had no rule before and have one from here now"""
    new = {m for m in RULES if m not in X._EXEC}
    for m in new:
        X._EXEC[m] = RULES[m]
    return new


ADDED = install()


def unknown(code, table=None):
    """The mnemonics in this machine code that nothing was verified about. A proof does not start if there are any. `table`: only these
    count as known, else all that have a rule."""
    some = machine.decode(code)
    return sorted({X.MNEMONIC.get(i.mnemonic, "?") for i in some if not X.modelled(i) or table is not None and i.mnemonic not in table})


# -- every form of them ---------------------------------------------------------------------------------------------------

def forms(m):
    """Lines of assembly: registers of both sizes, memory, all immediates that make a difference and some that are out of range"""
    n = X.MNEMONIC[m].lower()
    if n == "vextracti128":
        return [f"{n} {to}, ymm2, {k}" for k in (0, 1, 2, 255) for to in ("xmm1", "xmmword ptr [rsi]")]
    if n == "vpsrldq":
        return [f"{n} {r}1, {r}2, {k}" for r in ("xmm", "ymm") for k in (*range(18), 255)]
    if n == "vpshufd":
        return [f"{n} xmm1, xmm2, {k}" for k in range(256)] + [f"{n} ymm1, ymm2, {k}" for k in (0, 27, 57, 78, 85, 177, 228, 238, 255)] + [f"{n} xmm1, xmmword ptr [rsi], 78", f"{n} ymm1, ymmword ptr [rsi], 57"]
    if n.startswith("vpextr"):
        w = {"b": 8, "w": 16, "d": 32, "q": 64}[n[-1]]
        size = {8: "byte", 16: "word", 32: "dword", 64: "qword"}[w]
        return [f"{n} {to}, xmm2, {k}" for k in (*range(128 // w), 128 // w, 255) for to in ("rcx" if w == 64 else "ecx", f"{size} ptr [rsi]")]
    if n in ("vmovd", "vmovq"):
        r, size = ("ecx", "dword") if n == "vmovd" else ("rcx", "qword")
        return [f"{n} xmm1, {r}", f"{n} {r}, xmm2", f"{n} xmm1, {size} ptr [rsi]", f"{n} {size} ptr [rsi], xmm2"] + ([f"{n} xmm1, xmm2"] if n == "vmovq" else [])
    if n == "vphminposuw":
        return [f"{n} xmm1, xmm2", f"{n} xmm1, xmmword ptr [rsi]"]
    last = {4: ", {r}4"}.get({"vpblendvb": 4, "vblendvpd": 4}.get(n), "")
    return [f"{n} {r}1, {r}2, {x}{last.format(r=r)}" for r in ("xmm", "ymm") for x in (f"{r}3", f"{r}word ptr [rsi]")]


def encoded(lines):
    code, _ = elf.assemble("forms", "\n".join(lines))
    out = [code[i.ip:i.ip + i.len] for i in iced.Decoder(64, code, ip=0)]
    require(len(out) == len(lines), "one instruction for each line")
    return out


class _Memory(X.Env):
    """One place in memory: what is read there is a symbol, what is written there is kept"""

    def __init__(self):
        self.at = z.BitVec("memory", 256)

    def load(self, st, addr, n, align, ip):
        return extract(8 * n - 1, 0, self.at)

    def store(self, st, addr, n, value, align, ip):
        self.at = z.Concat(extract(255, 8 * n, self.at), value) if n < 32 else value


def effect(rule, raw):
    """All that one instruction leaves behind, as one long word: general registers, vector registers, memory. No flags: none of these
    writes any, and `against_cpu` would see it."""
    st = X.State.symbolic("s", _Memory())
    rule(st, iced.Decoder(64, raw, ip=0).decode())
    return z.Concat(*st.gpr, *st.vec, st.env.at)


def agree(others=None, only=None):
    """{mnemonic: do both solvers say that our rule and the one in use do the same, in every form?} `others`: rules to compare with instead.
    What stands in the executor because it came from here is compared with what it is to mean, see `least_word`."""
    out = {}
    for m, rule in RULES.items():
        if only is not None and m not in only:
            continue
        theirs = (others or X._EXEC)[m]
        if m in ADDED and theirs is rule:
            out[X.MNEMONIC[m]] = solver.conclude("least word", lambda: list(least_word(rule)), {}, budget_ms=60000).verified
            continue
        lines = forms(m)
        pairs = [(line, effect(rule, raw), effect(theirs, raw)) for line, raw in zip(lines, encoded(lines))]
        question = [(f"{i} {line}", a != b) for i, (line, a, b) in enumerate(pairs)]
        out[X.MNEMONIC[m]] = solver.conclude(X.MNEMONIC[m], lambda q=question: q, {}, budget_ms=60000).verified
    return out


def least_word(rule):
    """The definition: it is one of the words, at the place given; no word is less; no word before that place is the same; nothing else is
    in the result."""
    (raw, _), v = encoded(forms(M.VPHMINPOSUW)), z.BitVec("symm2", 256)
    st = X.State.symbolic("s", _Memory())
    rule(st, iced.Decoder(64, raw, ip=0).decode())
    out, words = st.vec[1], X.lanes(extract(127, 0, v), 16)
    least, at = extract(15, 0, out), extract(18, 16, out)
    yield "above", extract(255, 19, out) != bv(0, 237)
    for i, x in enumerate(words):
        yield f"at {i}", conj(at == bv(i, 3), x != least)
        yield f"least {i}", z.ULT(x, least)
        yield f"first {i}", conj(z.UGT(at, bv(i, 3)), x == least)


def wrong():
    """Rules with one mistake each, for the tests: `agree` has to refuse every one of them."""
    bad = dict(RULES)

    def last_place(st, ins):  # the last of equal words instead of the first
        words = X.lanes(X._vec_source(st, ins, 1, 128), 16)
        least, at = words[0], bv(0, 3)
        for i, x in enumerate(words[1:], 1):
            less = z.ULE(x, least)
            least, at = z.If(less, x, least), z.If(less, bv(i, 3), at)
        return _write(st, ins, z.Concat(bv(0, 109), at, least))

    def across(st, ins):  # bytes from the upper half come down
        v = st.vreg(ins.op1_register)
        return _write(st, ins, z.LShR(v, bv(8 * min(ins.immediate(2) & 255, 32), v.size())))

    def with_sign(st, ins):  # a byte of 128 and more gets ones above it
        if ins.op0_kind != OK.REGISTER:
            return RULES[M.VPEXTRB](st, ins)
        st.set_reg(ins.op0_register, z.SignExt(24, _down(st.vreg(ins.op1_register), 8 * (ins.immediate(2) & 15), 8)))
        return X._fall(ins)

    def other_half(st, ins):
        value = _down(st.vreg(ins.op1_register), 128 * (~ins.immediate(2) & 1), 128)
        return _write(st, ins, value) if ins.op0_kind == OK.REGISTER else (X.store(st, ins, value), X._fall(ins))[1]
    bad.update({M.VPHMINPOSUW: last_place, M.VPSRLDQ: across, M.VPEXTRB: with_sign, M.VEXTRACTI128: other_half, M.VPADDW: RULES[M.VPADDB], M.VPMINSD: RULES[M.VPMINUD]})
    return {m: r for m, r in bad.items() if r is not RULES[m]}, bad


# -- the processor and x86-model ------------------------------------------------------------------------------------------

EDGES = (0, 1, 2, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, (1 << 63) - 1, 1 << 63, (1 << 64) - 1)


def with_edges(state, rng):
    """Every other time registers full of the least and the largest numbers, and with many lanes that are the same"""
    for i in range(16):
        if rng.random() < 0.5:
            w = rng.choice((8, 16, 32, 64))
            some = [rng.choice(EDGES) & (1 << w) - 1 for _ in range(rng.choice((1, 2, 3, 8)))]
            state[f"ymm{i}"] = sum(rng.choice(some) << at for at in range(0, 256, w))
    return state


def lines(mnemonics=None):
    """What x86-model is asked about: a line for each mnemonic, more where there are immediates or where moves go both ways"""
    names = sorted(X.MNEMONIC[m].lower() for m in (mnemonics or RULES.keys() | OTHERS))
    out = {n: x for n, x in meaning.formal([n for n in names if n != "vphminposuw" and not n.startswith("cmov") and n != "not"]).items() if x}
    more = {"vphminposuw": ["vphminposuw xmm1, xmm2"], "not": ["not ecx"], "vextracti128": ["vextracti128 xmm1, ymm2, 0"], "vmovd": ["vmovd ecx, xmm2"], "vmovq": ["vmovq rcx, xmm2", "vmovq xmm1, xmm2"],
            "vpshufd": ["vpshufd xmm1, xmm2, 238", "vpshufd xmm1, xmm2, 85"], "vpsrldq": ["vpsrldq xmm1, xmm2, 8", "vpsrldq xmm1, xmm2, 1"],
            "vpextrb": ["vpextrb ecx, xmm1, 15"], "vpextrw": ["vpextrw ecx, xmm1, 7"], "vpextrd": ["vpextrd ecx, xmm1, 3"], "vpextrq": ["vpextrq rcx, xmm1, 0"]}
    out = list(out.values()) + [x for n in names for x in more.get(n, ())]
    return out + [f"cmp rcx, r8; {n} rcx, r8" for n in names if n.startswith("cmov")]


def against_cpu(trials=60, seed=0, mnemonics=None):
    """Every form of every rule in use here, on random registers and memory and on the least and largest numbers"""
    mc = meaning.checker()
    draw = mc._random_state
    mc._random_state = lambda rng: with_edges(draw(rng), rng)
    todo = [raw for m in (mnemonics or RULES) for raw in encoded(forms(m))]
    return mc.check_instructions(todo, trials, seed=seed)


def against_model(part=(0, 1), count=3, seed=0, timeout=280, mnemonics=None):
    """({line: None or the complaint}, {line: was a wrong claim refused}): x86-model executes the bytes and has to get what this processor gets"""
    return meaning.model_says(lines(mnemonics)[part[0]::part[1]], f"Reduce{part[0]}", count, seed, timeout, lambda state, line, k: with_edges(state, __import__("random").Random(f"{seed}:{line}:{k}")))


assert machine.X is X
