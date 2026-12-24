"""The instructions that choose between two ways: blends, comparisons into masks, minima and maxima of whole numbers.

`proofs.py` calls `install`. A rule from here is used where the executor has none; where it has one, that one stays, and `agree` proves
with both solvers that the two say the same for all inputs. The rules are written on purpose in another way than the ones that exist: a
blend is masks with `and` and `or`, "less" is the sign of a difference with one more bit, "equal" is a difference without a bit. So the
agreement of the two says something. `meaning.py` compares whatever is installed with this processor and with x86-model.

To be folded into `machine.py` when the tracks are merged.
"""
import iced_x86 as iced
import z3 as z

from pare_opt_x86_ext import machine
from pare_opt_x86_ext.machine import M, X
from pare_x86_core import solver
from pare_x86_core.solver import bv, extract, from_bytes


def _sign(x):
    """A lane full of copies of the highest bit"""
    w = x.size()
    return z.SignExt(w - 1, extract(w - 1, w - 1, x))


def _below(x, y, signed):
    """x < y as one bit: the sign of x - y, which has room for it"""
    wide = z.SignExt if signed else z.ZeroExt
    w = x.size()
    return extract(w, w, wide(1, x) - wide(1, y))


def _same(x, y):
    """x = y as one bit: no bit of the difference is set"""
    d = x ^ y
    return ~extract(x.size() - 1, x.size() - 1, d | -d)


def _full(bit, w):
    return z.SignExt(w - 1, bit)


def _choose(mask, yes, no):
    return (yes & mask) | (no & ~mask)


def _write(st, ins, parts):
    st.set_vreg(ins.op0_register, from_bytes(parts), X.vex(ins))
    return X._fall(ins)


def _lanewise(w, one):
    def run(st, ins):
        a, b = X._sources(st, ins)
        return _write(st, ins, [one(x, y) for x, y in zip(X.lanes(a, w), X.lanes(b, w))])
    return run


def _blend(w):
    """The highest bit of each lane of the last operand takes the second source."""
    def run(st, ins):
        a, b = X._sources(st, ins, 1)
        mask = st.vreg(ins.op_register(3))
        return _write(st, ins, [_choose(_sign(m), y, x) for x, y, m in zip(X.lanes(a, w), X.lanes(b, w), X.lanes(mask, w))])
    return run


def rules():
    """{mnemonic: what it does}"""
    out = {M.VPBLENDVB: _blend(8), M.VBLENDVPS: _blend(32), M.VBLENDVPD: _blend(64)}
    for w, n in ((8, "B"), (16, "W"), (32, "D"), (64, "Q")):
        out[getattr(M, "VPCMPEQ" + n)] = _lanewise(w, lambda x, y, w=w: _full(_same(x, y), w))
        out[getattr(M, "VPCMPGT" + n)] = _lanewise(w, lambda x, y, w=w: _full(_below(y, x, True), w))
        if w == 64:
            continue  # AVX2 has no minimum of 64 bits
        for sign, signed in (("S", True), ("U", False)):
            out[getattr(M, "VPMIN" + sign + n)] = _lanewise(w, lambda x, y, w=w, s=signed: _choose(_full(_below(x, y, s), w), x, y))
            out[getattr(M, "VPMAX" + sign + n)] = _lanewise(w, lambda x, y, w=w, s=signed: _choose(_full(_below(x, y, s), w), y, x))
    return out


RULES = rules()


def install():
    """The mnemonics that had no rule before and have one from here now"""
    new = {m for m in RULES if m not in X._EXEC}
    for m in new:
        X._EXEC[m] = RULES[m]
    return new


ADDED = install()


# -- the same as what was there -------------------------------------------------------------------------------------------

class _Registers:
    """As much of a machine state as a rule for registers looks at"""

    def __init__(self):
        self.v = {}

    def vreg(self, r):
        n, w = iced.RegisterExt.number(r), 128 if iced.RegisterExt.is_xmm(r) else 256
        return extract(w - 1, 0, self.v.setdefault(n, z.BitVec(f"ymm{n}", 256)))

    def set_vreg(self, r, value, vex=True):
        self.v[iced.RegisterExt.number(r)] = z.ZeroExt(256 - value.size(), value) if value.size() < 256 else value


def _instruction(m, wide):
    """`m r1, r2, r3 (, r4)` with registers of 128 or 256 bits"""
    size = "YMM" if wide else "XMM"
    names, want = [n for n in dir(iced.Code) if n.startswith(f"VEX_{X.MNEMONIC[m]}_{size}_{size}_")], None
    for n in names:
        code = getattr(iced.Code, n)
        info = iced.OpCodeInfo(code)
        if info.mnemonic == m:
            want = code, info.op_count
    regs = [getattr(iced.Register, f"{size}{i}") for i in range(1, 5)]
    code, count = want
    return (iced.Instruction.create_reg_reg_reg_reg if count == 4 else iced.Instruction.create_reg_reg_reg)(code, *regs[:count])


def agree(others=None):
    """{instruction: do both solvers say that our rule and the one in use write the same?} `others`: rules to compare with instead"""
    out = {}
    for m, rule in RULES.items():
        for wide in (False, True):
            ins, results = _instruction(m, wide), []
            for run in (rule, (others or X._EXEC)[m]):
                st = _Registers()
                for k in range(1, 5):
                    st.vreg(getattr(iced.Register, f"YMM{k}"))
                run(st, ins)
                results.append(st.v[1])
            w = 8
            question = [(f"byte {i}", extract(8 * i + 7, 8 * i, results[0]) != extract(8 * i + 7, 8 * i, results[1])) for i in range(256 // w)]
            out[str(ins)] = solver.conclude(str(ins), lambda q=question: q, {}, budget_ms=20000).verified
    return out


def wrong():
    """Rules with one mistake each, for the tests: `agree` has to refuse every one of them."""
    bad = dict(RULES)
    bad[M.VPBLENDVB] = lambda st, ins: _write(st, ins, [_choose(_sign(m), x, y) for x, y, m in zip(*(X.lanes(v, 8) for v in (*X._sources(st, ins, 1), st.vreg(ins.op_register(3)))))])
    bad[M.VPCMPGTB] = _lanewise(8, lambda x, y: _full(_below(y, x, False), 8))
    bad[M.VPCMPEQD] = _lanewise(32, lambda x, y: _full(_same(x | bv(1, 32), y | bv(1, 32)), 32))
    bad[M.VPMINUB] = _lanewise(8, lambda x, y: _choose(_full(_below(x, y, True), 8), x, y))
    bad[M.VPMAXSD] = RULES[M.VPMINSD]
    return {m: r for m, r in bad.items() if r is not RULES[m]}, bad


assert machine.X is X
