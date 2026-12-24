"""The instructions of `evis_vec_bitops.cpp`, and what its eleven operations mean in a formula of the plugin.

INSTRUCTIONS. The executor has a rule for every one of them already. Each is written down here once more, in another way on purpose: a product
is taken with all its bits, a saturated sum with one bit more, a shift is a choice between slices, vpshufb moves the whole register. `agree` proves
with both solvers that the rule in use and the one from here say the same for all inputs, `against_cpu` and `against_model` compare what
is in use with this processor and with x86-model. Comparisons, minima, maxima and blends by a mask stand in `ifconv_isa` like that already.

OPERATIONS. `install` teaches `turns.Turn.compute` the nodes bitreverse, ctlz, cttz, uadd_sat, usub_sat, sadd_sat, ssub_sat, udiv, urem, sdiv and
srem: for machine code (`OnZ3`), for the contract of layer 1 (`OnTerms`: its own operators) and on plain integers (`OnNumbers`). A division in a
question about machine code is the formula with the multiplier, and only after `bitops_proofs.theorem` has shown that this is the division.

To be folded into `machine.py` and `turns.py` when the tracks are merged.
"""
import random

import iced_x86 as iced
import z3 as z

from pare_opt_x86_ext import ifconv_isa, machine, meaning, turns
from pare_opt_x86_ext.machine import M, X
from pare_x86_core import elf, solver
from pare_x86_core.solver import bv, extract, from_bytes, require

OK = iced.OpKind


# -- the instructions, written in another way -------------------------------------------------------------------------------------

def _put(st, ins, parts):
    require(X.vex(ins), "only VEX forms")
    st.set_vreg(ins.op0_register, from_bytes(parts), True)
    return X._fall(ins)


def _lanewise(w, one):
    def run(st, ins):
        a, b = X._sources(st, ins)
        return _put(st, ins, [one(x, y) for x, y in zip(X.lanes(a, w), X.lanes(b, w))])
    return run


def _product(signed, high):
    """All bits of the product, and half of them"""
    def one(x, y):
        w, wide = x.size(), z.SignExt if signed else z.ZeroExt
        return extract(w - 1, 0, z.LShR(wide(w, x) * wide(w, y), bv(w if high else 0, 2 * w)))
    return one


def _even_product(signed):
    """vpmuludq, vpmuldq: the lower half of each lane, moved to the top and back down again"""
    def low(x):
        up = bv(32, 64)
        return (x << up) >> up if signed else z.LShR(x << up, up)
    return lambda x, y: low(x) * low(y)


def _saturating(signed, add):
    """The result with one bit more. Without a sign that bit says that it did not fit. With a sign it does that if the bit below is another one."""
    def one(x, y):
        w, wide = x.size(), z.SignExt if signed else z.ZeroExt
        r = wide(1, x) + wide(1, y) if add else wide(1, x) - wide(1, y)
        top, low = extract(w, w, r), extract(w - 1, 0, r)
        if not signed:
            full = z.SignExt(w - 1, top)
            return low | full if add else low & ~full
        return z.If(top == extract(w - 1, w - 1, r), low, z.Concat(top, z.SignExt(w - 2, ~top)))
    return one


def _slice(x, k, kind):
    """x shifted by k places, k a number: a slice of x and what comes in from beside it"""
    w = x.size()
    top = extract(w - 1, w - 1, x)
    if k >= w:
        return z.SignExt(w - 1, top) if kind == "ra" else bv(0, w)
    if k == 0:
        return x
    if kind == "ll":
        return z.Concat(extract(w - 1 - k, 0, x), bv(0, k))
    return z.Concat(z.SignExt(k - 1, top) if kind == "ra" else bv(0, k), extract(w - 1, k, x))


def _shift(w, kind):
    """By an immediate, or by the lower 64 bits of a register or of memory. Every lane by the same number, and by w or more nothing of x is left."""
    def run(st, ins):
        bits = X.op_bits(ins, 0)
        x = X.lanes(st.vreg(ins.op1_register), w)
        if ins.op2_kind == OK.IMMEDIATE8:
            return _put(st, ins, [_slice(e, ins.immediate(2) & 255, kind) for e in x])
        count = extract(63, 0, X._vec_source(st, ins, 2, 128))
        out = [_slice(e, w, kind) for e in x]
        for k in range(w):
            out = [z.If(count == bv(k, 64), _slice(e, k, kind), o) for e, o in zip(x, out)]
        require(len(out) * w == bits, "a shift of another size")
        return _put(st, ins, out)
    return run


def _table(st, ins):
    """vpshufb: a byte of the same 128 bits, brought down by a shift of all of them, or 0"""
    a, b = X._sources(st, ins)
    out = []
    for row, at in zip(X.lanes(a, 128), X.lanes(b, 128)):
        for i in X.lanes(at, 8):
            byte = extract(7, 0, z.LShR(row, z.Concat(bv(0, 121), extract(3, 0, i), bv(0, 3))))
            out.append(byte & ~z.SignExt(7, extract(7, 7, i)))
    return _put(st, ins, out)


def _blend(st, ins):
    """vpblendd: bit i of the immediate takes lane i of the second source, by masks"""
    a, b = X._sources(st, ins, 1)
    k, n = ins.immediate(3), X.op_bits(ins, 0)
    mask = bv(sum(0xFFFFFFFF << 32 * i for i in range(n // 32) if k >> i & 1), n)
    return _put(st, ins, [(b & mask) | (a & ~mask)])


def _wider(w, to):
    """vpmovzx: the lowest elements, each with zeros above it"""
    def run(st, ins):
        n = X.op_bits(ins, 0) // to
        v = X.load(st, ins) if ins.op1_kind == OK.MEMORY else st.vreg(ins.op1_register)
        require(v.size() >= n * w, "a source of another size")
        return _put(st, ins, [p for i in range(n) for p in (extract(w * i + w - 1, w * i, v), bv(0, to - w))])
    return run


def _copies(w):
    """vpbroadcast and its family: the lowest element everywhere"""
    def run(st, ins):
        v = X.load(st, ins) if ins.op1_kind == OK.MEMORY else st.vreg(ins.op1_register)
        return _put(st, ins, [extract(w - 1, 0, v)] * (X.op_bits(ins, 0) // w))
    return run


def rules():
    """{mnemonic: what it does}"""
    out = {M.VPSHUFB: _table, M.VPBLENDD: _blend, M.VPMULUDQ: _lanewise(64, _even_product(False)), M.VPMULDQ: _lanewise(64, _even_product(True)),
           M.VPMULHUW: _lanewise(16, _product(False, True)), M.VPMULHW: _lanewise(16, _product(True, True)), M.VPMULLW: _lanewise(16, _product(True, False)), M.VPMULLD: _lanewise(32, _product(False, False)),
           M.VBROADCASTSS: _copies(32), M.VBROADCASTI128: _copies(128)}
    for w, n in ((8, "B"), (16, "W"), (32, "D"), (64, "Q")):
        out[getattr(M, "VPADD" + n)] = _lanewise(w, lambda x, y: x - ~y - bv(1, x.size()))
        out[getattr(M, "VPSUB" + n)] = _lanewise(w, lambda x, y: ~(~x + y))
        out[getattr(M, "VPBROADCAST" + n)] = _copies(w)
        if w > 8:
            out[getattr(M, "VPSLL" + n)], out[getattr(M, "VPSRL" + n)] = _shift(w, "ll"), _shift(w, "rl")
        if w in (16, 32):
            out[getattr(M, "VPSRA" + n)] = _shift(w, "ra")
        if w < 32:
            out[getattr(M, "VPAVG" + n)] = _lanewise(w, lambda x, y: (x | y) - z.LShR(x ^ y, bv(1, x.size())))
            for sign, signed in (("S", True), ("US", False)):
                out[getattr(M, "VPADD" + sign + n)], out[getattr(M, "VPSUB" + sign + n)] = _lanewise(w, _saturating(signed, True)), _lanewise(w, _saturating(signed, False))
        for to, t in ((16, "W"), (32, "D"), (64, "Q")):
            if to > w:
                out[getattr(M, f"VPMOVZX{n}{t}")] = _wider(w, to)
    for names, one in ((("VPAND", "VANDPS"), lambda x, y: ~(~x | ~y)), (("VPOR", "VORPS"), lambda x, y: ~(~x & ~y)), (("VPANDN", "VANDNPS"), lambda x, y: ~(x | ~y)), (("VPXOR", "VXORPS"), lambda x, y: (x | y) & ~(x & y))):
        out.update({getattr(M, n): _lanewise(64, one) for n in names})
    theirs = [f"VPCMP{x}{n}" for x in ("EQ", "GT") for n in "BWDQ"] + [f"VP{x}{n}" for x in ("MINU", "MAXU", "MINS", "MAXS") for n in "BWD"] + ["VPBLENDVB", "VBLENDVPS", "VBLENDVPD"]
    return {**out, **{getattr(M, n): ifconv_isa.RULES[getattr(M, n)] for n in theirs}}


RULES = rules()
MOVES = {M.MOV, M.VMOVD, M.VMOVQ, M.VMOVDQU, M.VMOVDQA, M.VMOVUPS, M.VMOVAPS, M.VMOVUPD, M.VMOVAPD, M.VZEROUPPER, M.RET, M.NOP, M.XCHG}  # only the processor is asked. The last one stands behind the end
KNOWN = frozenset(RULES) | MOVES


def unknown(code):
    """The mnemonics in this machine code that nothing was verified about. A proof does not start if there are any."""
    return sorted({X.MNEMONIC.get(i.mnemonic, "?") for i in machine.decode(code) if i.mnemonic not in KNOWN or not X.modelled(i)})


# -- every form of them -----------------------------------------------------------------------------------------------------------

def forms(m):
    """Lines of assembly: registers of both sizes, memory, all immediates that make a difference and some that are out of range"""
    n, sizes = X.MNEMONIC[m].lower(), ("xmm", "ymm")
    if n[:4] in ("vpsl", "vpsr"):
        w = {"w": 16, "d": 32, "q": 64}[n[-1]]
        return [f"{n} {r}1, {r}2, {k}" for r in sizes for k in (*range(w + 1), 255, "xmm3", "xmmword ptr [rsi]")]
    if n == "vpblendd":
        return [f"{n} ymm1, ymm2, ymm3, {k}" for k in range(256)] + [f"{n} xmm1, xmm2, xmm3, {k}" for k in (*range(16), 255)] + [f"{n} {r}1, {r}2, {r}word ptr [rsi], 10" for r in sizes]
    if n.startswith("vpmovzx"):
        part = {"b": 8, "w": 16, "d": 32, "q": 64}
        size = {16: "word", 32: "dword", 64: "qword", 128: "xmmword"}
        return [f"{n} {r}1, {x}" for r, bits in zip(sizes, (128, 256)) for x in ("xmm2", f"{size[bits // part[n[-1]] * part[n[-2]]]} ptr [rsi]")]
    if n == "vbroadcasti128":
        return [f"{n} ymm1, xmmword ptr [rsi]"]
    if "broadcast" in n:
        size = {"b": "byte", "w": "word", "d": "dword", "q": "qword", "s": "dword"}[n[-1]]
        return [f"{n} {r}1, {x}" for r in sizes for x in ("xmm2", f"{size} ptr [rsi]")]
    last = ", {r}4" if "blendv" in n else ""
    return [f"{n} {r}1, {r}2, {x}{last.format(r=r)}" for r in sizes for x in (f"{r}3", f"{r}word ptr [rsi]")]


def encoded(lines):
    code, _ = elf.assemble("forms", "\n".join(lines))
    out = [code[i.ip:i.ip + i.len] for i in iced.Decoder(64, code, ip=0)]
    require(len(out) == len(lines), "one instruction for each line")
    return out


class _Memory(X.Env):
    """What is read is a symbol. None of these writes any."""

    def load(self, st, addr, n, align, ip):
        return extract(8 * n - 1, 0, z.BitVec("memory", 256))


def effect(rule, raw):
    """({number: vector register}, all that must not change) after one instruction"""
    st = X.State.symbolic("s", _Memory())
    ins = iced.Decoder(64, raw, ip=0).decode()
    rule(st, ins)
    to = iced.RegisterExt.number(ins.op0_register)
    return st.vec[to], z.Concat(*st.gpr, *(v for i, v in enumerate(st.vec) if i != to))


def agree(others=None, only=None):
    """{mnemonic: do both solvers say that our rule and the one in use write the same, in every form?} `others`: rules to compare with instead"""
    out = {}
    for m, rule in RULES.items():
        if only is not None and m not in only:
            continue
        questions = []
        for line, raw in zip(lines := forms(m), encoded(lines)):
            (a, rest), (b, same) = effect(rule, raw), effect((others or X._EXEC)[m], raw)
            questions.append((f"{line}: other registers", rest != same))
            questions += [(f"{line}: bits from {k}", extract(k + 63, k, a) != extract(k + 63, k, b)) for k in range(0, 256, 64)]
        out[X.MNEMONIC[m]] = solver.conclude(X.MNEMONIC[m], lambda q=questions: q, {}, budget_ms=30000).verified
    return out


def wrong():
    """({mnemonic: a rule with one mistake}, all rules with these among them), for the tests: `agree` has to refuse every one."""
    signs = _lanewise(16, _product(True, True))

    def odd(st, ins):  # the upper halves
        a, b = X._sources(st, ins)
        return _put(st, ins, [z.ZeroExt(32, extract(63, 32, x)) * z.ZeroExt(32, extract(63, 32, y)) for x, y in zip(X.lanes(a, 64), X.lanes(b, 64))])

    def across(st, ins):  # indices up to 31
        a, b = X._sources(st, ins)
        return _put(st, ins, [extract(7, 0, z.LShR(a, z.ZeroExt(a.size() - 8, i & bv(a.size() // 8 - 1, 8)) << bv(3, a.size()))) & ~z.SignExt(7, extract(7, 7, i)) for i in X.lanes(b, 8)])

    def modulo(st, ins):  # vpsraw by 16 is a shift by 0
        return _put(st, ins, [_slice(e, (ins.immediate(2) if ins.op2_kind == OK.IMMEDIATE8 else 0) & 15, "ra") for e in X.lanes(st.vreg(ins.op1_register), 16)])
    bad = {M.VPMULHUW: signs, M.VPMULUDQ: odd, M.VPSHUFB: across, M.VPSRAW: modulo, M.VPADDSW: _lanewise(16, lambda x, y: x + y), M.VPSUBUSB: _lanewise(8, _saturating(True, False)),
           M.VPMULDQ: _lanewise(64, _even_product(False)), M.VPAVGB: _lanewise(8, lambda x, y: z.LShR(x + y, bv(1, 8)))}
    return bad, {**RULES, **bad}


# -- the processor and x86-model --------------------------------------------------------------------------------------------------

EDGES = (0, 1, 2, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, (1 << 63) - 1, 1 << 63, (1 << 64) - 1)


def with_edges(state, rng):
    """Every other time registers full of the least and the largest numbers, where products and saturated sums are at their ends"""
    for i in range(16):
        if rng.random() < 0.5:
            w = rng.choice((8, 16, 32, 64))
            state[f"ymm{i}"] = sum((rng.choice(EDGES) & (1 << w) - 1) << at for at in range(0, 256, w))
    return state


def lines(mnemonics=None):
    """What x86-model is asked about: a line for each mnemonic, one more for shifts by a register"""
    return [x for x in meaning.formal(sorted(X.MNEMONIC[m].lower() for m in (mnemonics or RULES))).values() if x]


def against_cpu(trials=40, seed=0, mnemonics=None):
    """Every form of every rule in use here, on random registers and memory and on the least and largest numbers"""
    mc = meaning.checker()
    draw = mc._random_state
    mc._random_state = lambda rng: with_edges(draw(rng), rng)
    return mc.check_instructions([raw for m in (mnemonics or RULES) for raw in encoded(forms(m))], trials, seed=seed)


def against_model(part=(0, 1), count=2, seed=0, timeout=280, mnemonics=None):
    """({line: None or the complaint}, {line: was a wrong claim refused}): x86-model executes the bytes and has to get what this processor gets"""
    return meaning.model_says(lines(mnemonics)[part[0]::part[1]], f"Bitops{part[0]}", count, seed, timeout, lambda state, line, k: with_edges(state, random.Random(f"{seed}:{line}:{k}")))


# -- the operations -----------------------------------------------------------------------------------------------------------------

UNARY = ("bitreverse", "ctlz", "cttz")
PAIRS = ("uadd_sat", "usub_sat", "sadd_sat", "ssub_sat")
DIVISIONS = ("udiv", "urem", "sdiv", "srem")
OPS = UNARY + PAIRS + DIVISIONS


def on_numbers(op, w, a, b=0):
    """The operation on integers from 0 to 2^w - 1, as the language reference of LLVM has it. `b` of a signed division: with its sign."""
    top, signed = (1 << w) - 1, turns.signed
    if op == "bitreverse":
        return int(f"{a:0{w}b}"[::-1], 2)
    if op == "ctlz":
        return w - a.bit_length()
    if op == "cttz":
        return (a & -a).bit_length() - 1 if a else w
    if op == "uadd_sat":
        return min(a + b, top)
    if op == "usub_sat":
        return max(a - b, 0)
    if op in ("sadd_sat", "ssub_sat"):
        r = signed(a, w) + signed(b, w) * (1 if op == "sadd_sat" else -1)
        return max(-(1 << w - 1), min(r, (1 << w - 1) - 1)) & top
    require(op in DIVISIONS and b, f"no operation: {op} by {b}")
    if op in ("udiv", "urem"):
        return a // b if op == "udiv" else a % b
    x = signed(a, w)
    q = abs(x) // abs(b) * (1 if (x < 0) == (b < 0) else -1)
    return (q if op == "sdiv" else x - q * b) & top


def on_bits(op, x, y=None):
    """All but the divisions, as a formula: what the operation is by definition, without anything clever"""
    w = x.size()
    if op == "bitreverse":
        return z.Concat(*(extract(i, i, x) for i in range(w)))
    if op in ("ctlz", "cttz"):  # the first one that is found wins, so it is asked last
        out = bv(w, w)
        for n in reversed(range(w)):
            at = w - 1 - n if op == "ctlz" else n
            out = z.If(extract(at, at, x) == bv(1, 1), bv(n, w), out)
        return out
    top, least = bv((1 << w) - 1, w), bv(1 << w - 1, w)
    if op == "uadd_sat":
        return z.If(z.ULT(x + y, x), top, x + y)
    if op == "usub_sat":
        return z.If(z.ULT(x, y), bv(0, w), x - y)
    require(op in ("sadd_sat", "ssub_sat"), f"no operation: {op}")
    a, b = z.SignExt(1, x), z.SignExt(1, y)
    r = a + b if op == "sadd_sat" else a - b
    return z.If(r > z.SignExt(1, ~least), ~least, z.If(r < z.SignExt(1, least), least, extract(w - 1, 0, r)))


def compute(on, op, w, c, a):
    """A node of the plugin: c[0] is the divisor, as a number without a sign"""
    if isinstance(on, turns.OnTerms):  # the contract knows all of them
        return on.b.apply(op, w, [*a, on.const(w, c[0])] if op in DIVISIONS else list(a))
    d = (c[0] if op in ("udiv", "urem") else turns.signed(c[0], w)) if op in DIVISIONS else None
    if isinstance(on, turns.OnNumbers):
        return on_numbers(op, w, a[0][0], d if d is not None else a[1][0] if len(a) > 1 else 0), w
    if d is None:
        return on_bits(op, *a)
    from pare_opt_x86_ext import bitops_proofs
    return bitops_proofs.proved(op, w, d)(a[0])


def install():
    """Rules for mnemonics that have none so far (there are none today), and the nodes above for `turns.Turn`. Doing it twice changes nothing."""
    new = {m for m in RULES if m not in X._EXEC}
    X._EXEC.update({m: RULES[m] for m in new})
    if not getattr(turns.Turn.compute, "bitops", False):
        before = turns.Turn.compute

        def both(self, on, n, a):
            return compute(on, n["op"], n["w"], [int(x) for x in n["c"]], a) if n["op"] in OPS else before(self, on, n, a)
        both.bitops = True
        turns.Turn.compute = both
    return new


assert machine.X is X
