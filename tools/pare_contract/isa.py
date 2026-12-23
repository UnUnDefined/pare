"""What some x86-64 instructions compute, as bit-vector terms.

Part of the checker: `laws.check_cover` proves a piece of code equal to one of these. Each entry takes the
builder, the width of the result, the inputs as terms, and constants (masks, tables, matrices). Inputs
narrower than the instruction are zero-extended and the result is cut to the width asked for, so that
one entry covers all operand sizes. tools/test_pare_contract.py compares every entry with the processor.

NATIVE lists what LLVM selects by itself from one or two IR operators. Finding one of those is no discovery.
"""
import functools

from .verify import mask

NATIVE = {"popcnt", "tzcnt", "lzcnt", "bswap", "rol", "andn", "blsi", "blsr", "blsmsk", "bzhi", "bextr", "min", "max", "abs", "cmov", "mulx", "adc", "sbb", "add_sat", "sub_sat"}

SCALAR = {"in_range", "bt", "andn", "mulx", "add_sat", "sub_sat", "absdiff", "adc_carry", "sbb_borrow"}  # one or two ordinary instructions, no detour


class Misfit(ValueError):
    pass


def need(ok, why):
    if not ok:
        raise Misfit(why)


def fit(b, t, w):
    """t cut or zero-extended to w bits."""
    return b.ext(t, 0, w) if t.w >= w else b.zext(t, w)


def _wide(*xs):
    """The operand size: 32 or 64 bits, whichever holds every input."""
    need(max(x.w for x in xs) <= 64, "inputs of at most 64 bits")
    return 64 if max(x.w for x in xs) > 32 else 32


def _lanes(b, x, n):
    need(x.w % n == 0, "a whole number of lanes")
    return [b.ext(x, i, n) for i in range(0, x.w, n)]


def _join(b, parts):
    return b.concat(*reversed(parts))


def _unary(op):
    def spec(b, w, a):
        x, = a
        return fit(b, b.apply(op, x.w, [x]), w)
    return spec


def _tzcnt(b, w, a):  # of the operand size n: n if the input is zero
    x, = a
    return fit(b, b.apply("cttz", max(x.w, 8), [fit(b, x, max(x.w, 8))]) if x.w >= 8 else b.apply("cttz", 32, [b.zext(x, 32)]), w)


def _rol(b, w, a, count=None):
    x, n = a[0], b.const(a[0].w, count) if count is not None else a[1]
    need(x.w in (8, 16, 32, 64) and w == x.w and len(a) == (1 if count is not None else 2), "rotation of a whole register")
    need(not x.w & (x.w - 1), "size")
    return b.apply("fshl", w, [x, x, fit(b, n, w)])


def _andn(b, w, a):
    x, y = a
    need(x.w == y.w, "equal widths")
    return fit(b, b.and_(b.inv(x), y), w)


def _low_bit(what):
    def spec(b, w, a):
        x, = a
        less = b.sub(x, b.const(x.w, 1))
        return fit(b, {"blsi": lambda: b.and_(x, b.scale(x, -1)), "blsr": lambda: b.and_(x, less), "blsmsk": lambda: b.xor(x, less)}[what](), w)
    return spec


def _bzhi(b, w, a):
    """Keeps the bits below position n[0:8]."""
    x, n = a
    n8 = fit(b, n, 8)
    keep = b.apply("sub", x.w, [b._mk("shl", x.w, [b.const(x.w, 1), fit(b, n8, x.w)]), b.const(x.w, 1)])
    return fit(b, b.ite(b.ult(n8, b.const(8, x.w)), b.and_(x, keep), x), w)


def _bextr(b, w, a, start, length):
    x, = a
    need(0 <= start and 0 < length and start + length <= x.w, "a field inside the register")
    return fit(b, b.ext(x, start, length), w)


def _pext(b, w, a, mask):
    """The bits of x chosen by the mask, packed together."""
    x, = a
    chosen = [i for i in range(x.w) if mask >> i & 1]
    need(chosen and not mask >> x.w and x.w <= 64, "mask")
    return fit(b, _join(b, [b.ext(x, i, 1) for i in chosen]), w)


def _pdep(b, w, a, mask):
    """The low bits of x, spread to the places the mask names."""
    x, = a
    need(mask and mask.bit_length() <= 64 and x.w <= 64, "mask")
    out, j = [], 0
    for i in range(64):
        out.append(fit(b, b.ext(x, j, 1), 1) if mask >> i & 1 and j < x.w else b.const(1, 0))
        j += mask >> i & 1
    return fit(b, _join(b, out), w)


def _mulx(b, w, a):
    x, y = a
    n = _wide(x, y)
    return fit(b, b.mul(fit(b, x, 2 * n), fit(b, y, 2 * n)), w)


def _adc(sign, part):
    def spec(b, w, a):
        x, y, c = a
        need(x.w == y.w and x.w in (8, 16, 32, 64) and c.w == 1, "two words and a carry")
        n = x.w
        total = b.combine(b.combine(b.zext(x, n + 1), 1, b.zext(y, n + 1), sign), 1, b.zext(c, n + 1), sign)
        return fit(b, b.ext(total, n, 1) if part else b.ext(total, 0, n), w)
    return spec


def _lanewise(op, n=None):
    def spec(b, w, a, lane=n):
        x, y = a
        need(x.w == y.w == w, "equal widths")
        lane_ = lane or w
        return _join(b, [b.apply(op, lane_, [p, q]) for p, q in zip(_lanes(b, x, lane_), _lanes(b, y, lane_))])
    return spec


def _pick(ops):
    def spec(b, w, a, signed=False, lane=None):
        need(len(a) == 2 and len({x.w for x in a} | {w}) == 1, "two inputs of equal widths")
        n = lane or w
        op = ops[bool(signed)]
        return _join(b, [b.apply(op, n, list(p)) for p in zip(*(_lanes(b, x, n) for x in a))])
    return spec


def _cmov(b, w, a):
    c, x, y = a
    need(c.w == 1 and x.w == y.w == w, "a condition and two words")
    return b.ite(c, x, y)


def _clmul(b, w, a, by=None):
    """pclmulqdq: product of polynomials over GF(2), 64 by 64 bits."""
    x = a[0]
    need(x.w <= 64, "64 bits")
    wide, out = fit(b, x, 128), b.const(128, 0)
    if by is not None:
        need(len(a) == 1 and 0 < by <= mask(64), "constant factor")
        for i in range(64):
            if by >> i & 1:
                out = b.xor(out, b.scale(wide, 1 << i))
        return fit(b, out, w)
    y = a[1]
    need(y.w <= 64 and len(a) == 2, "64 bits")
    need(min(x.w, y.w) > 1, "times a single bit is only a choice")
    for i in range(y.w):
        out = b.xor(out, b.ite(b.ext(y, i, 1), b.scale(wide, 1 << i), b.const(128, 0)))
    return fit(b, out, w)


def _affine(b, w, a, matrix, constant=0):
    """gf2p8affineqb on every byte: matrix[i] has the input bits whose parity is output bit i."""
    x, = a
    need(len(matrix) == 8 and all(0 <= r < 256 for r in matrix) and 0 <= constant < 256 and x.w % 8 == 0, "an 8 by 8 matrix")
    out = []
    for byte in _lanes(b, x, 8):
        for i, row in enumerate(matrix):
            bits = [b.ext(byte, j, 1) for j in range(8) if row >> j & 1]
            out.append(b.xor(*bits, b.const(1, constant >> i & 1)) if bits else b.const(1, constant >> i & 1))
    return fit(b, _join(b, out), w)


def _table16(b, values, x):
    from .laws import lookup
    need(len(values) == 16 and all(0 <= v < 256 for v in values), "16 bytes")
    return lookup(b, values, x, 8)


def _pshufb(b, w, a, table, nibble=None):
    """On every byte: 0 if its top bit is set, else table[low four bits]. With `nibble` the index is the low or the
    high half of the byte: pand, or psrlw and pand, come first."""
    x, = a
    x = fit(b, x, -(-x.w // 8) * 8)
    need(nibble in (None, "low", "high"), "which half")
    if nibble:
        at = 0 if nibble == "low" else 4
        return fit(b, _join(b, [_table16(b, table, b.ext(p, at, 4)) for p in _lanes(b, x, 8)]), w)
    return fit(b, _join(b, [b.ite(b.ext(p, 7, 1), b.const(8, 0), _table16(b, table, b.ext(p, 0, 4))) for p in _lanes(b, x, 8)]), w)


def _pshufb_pair(b, w, a, low, high, test=False, hit=None):
    """Two table lookups on the halves of each byte, combined with pand. With `test` the bytes are compared to 0
    (pcmpeqb, inverted), one bit per byte: the usual vector test for a set of bytes. With `hit` each byte of the
    set gives that number and the others 0 (pcmpeqb, pandn)."""
    x, = a
    need(x.w % 8 == 0, "whole bytes")
    both = [b.and_(_table16(b, low, b.ext(p, 0, 4)), _table16(b, high, b.ext(p, 4, 4))) for p in _lanes(b, x, 8)]
    if test:
        return fit(b, _join(b, [b.inv(b.eq(p, b.const(8, 0))) for p in both]), w)
    if hit is not None:
        need(0 < hit < 256, "a byte")
        return fit(b, _join(b, [b.ite(b.eq(p, b.const(8, 0)), b.const(8, 0), b.const(8, hit)) for p in both]), w)
    return fit(b, _join(b, both), w)


def _ternlog(b, w, a, imm):
    """vpternlog: any function of three bits, on every bit."""
    x, y, z = a
    need(x.w == y.w == z.w == w and 0 <= imm < 256, "three equal words")
    out = b.const(w, 0)
    for i in range(8):
        if imm >> i & 1:
            p, q, r = (t if i >> k & 1 else b.inv(t) for t, k in ((x, 2), (y, 1), (z, 0)))
            out = b.xor(out, b.and_(b.and_(p, q), r))  # at most one of the eight is 1 in any place
    return out


def _dot(b, w, terms, n):
    out = b.const(n, 0)
    for t in terms:
        out = b.add(out, t)
    return fit(b, out, w)


def _maddubs(b, w, a, weights):
    """pmaddubsw, pmaddwd with ones, and phaddd: unsigned bytes times small signed constants, added up. No
    intermediate 16-bit sum saturates with weights this small."""
    need(len(weights) == len(a) and 2 <= len(a) <= 32 and all(x.w == 8 for x in a) and all(-64 <= k < 64 for k in weights) and w <= 32, "bytes with weights from -64 to 63")
    return _dot(b, w, [b.scale(b.zext(x, 32), k) for x, k in zip(a, weights)], 32)


def _maddwd(b, w, a):
    """pmaddwd: products of signed 16-bit pairs, added up as 32 bits."""
    need(len(a) in (4, 8, 16) and all(x.w == 16 for x in a) and w <= 32, "pairs of 16 bits")
    return _dot(b, w, [b.mul(b.sext(x, 32), b.sext(y, 32)) for x, y in zip(a[::2], a[1::2])], 32)


def _sad(b, w, a):
    """psadbw: sum of the absolute differences of up to eight pairs of bytes."""
    need(len(a) % 2 == 0 and 2 <= len(a) <= 16 and all(x.w == 8 for x in a), "pairs of bytes")
    pairs = [(b.zext(x, 16), b.zext(y, 16)) for x, y in zip(a[::2], a[1::2])]
    return _dot(b, w, [b.ite(b.ult(x, y), b.sub(y, x), b.sub(x, y)) for x, y in pairs], 16)


def _sum_bytes(b, w, a):
    """psadbw against zero: the sum of the bytes of one word."""
    x, = a
    need(x.w in (16, 32, 64), "a word of bytes")
    return _dot(b, w, [b.zext(p, 16) for p in _lanes(b, x, 8)], 16)


def _avg(b, w, a, down=False):
    """pavgb, pavgw: (x + y + 1) >> 1 without losing the carry. `down` rounds down: the same on inverted bytes."""
    x, y = a
    need(x.w == y.w == w and w in (8, 16), "bytes or 16-bit words")
    wide = b.add(b.add(b.zext(x, w + 1), b.zext(y, w + 1)), b.const(w + 1, 0 if down else 1))
    return b.ext(wide, 1, w)


def _absdiff(b, w, a):
    """psubusb both ways and por: |x - y| of unsigned numbers."""
    x, y = a
    need(x.w == y.w == w, "equal widths")
    return b.ite(b.ult(x, y), b.sub(y, x), b.sub(x, y))


def _any_byte(test):
    """One bit: is there a byte in x like that? pcmpeqb or pmovmskb, then test."""
    def spec(b, w, a, **more):
        x = a[0]
        need(w == 1 and x.w % 8 == 0, "one bit out of whole bytes")
        if test == "equal":
            c = a[1] if len(a) > 1 else b.const(8, more.get("byte", 0))
            need(c.w == 8, "a byte")
            return b.any(b.eq(p, c) for p in _lanes(b, x, 8))
        return b.any(b.ext(p, 7, 1) for p in _lanes(b, x, 8))
    return spec


def _movmsk(b, w, a):
    """pmovmskb: the top bit of every byte."""
    x, = a
    need(x.w % 8 == 0 and x.w >= 16, "bytes")
    return fit(b, _join(b, [b.ext(p, 7, 1) for p in _lanes(b, x, 8)]), w)


def _in_range(b, w, a, lo, hi, inside=True):
    """One bit: lo <= x <= hi, as one subtraction and one unsigned comparison."""
    x, = a
    need(w == 1 and 0 <= lo <= hi <= mask(x.w), "a range")
    r = b.ule(b.sub(x, b.const(x.w, lo)), b.const(x.w, hi - lo))
    return r if inside else b.inv(r)


def _bit_test(b, w, a, mask):
    """bt with a constant word: is x one of the numbers below 64 whose bit is set? 0 for larger x."""
    from .laws import lookup
    x, = a
    need(w == 1 and 0 < mask < 1 << 64 and x.w >= 6, "a set of small numbers")
    low = lookup(b, [mask >> i & 1 for i in range(64)], b.ext(x, 0, 6), 1)
    return low if x.w == 6 else b.and_(low, b.eq(b.ext(x, 6, x.w - 6), b.const(x.w - 6, 0)))


def _crc32(b, w, a):
    x, y = a
    need(x.w == 32 and y.w in (8, 16, 32, 64) and w == 32, "crc32 operands")
    return b.apply("crc32c", 32, [x, y])


# A claim may name the following ones, but isa_cover.py does not look for them: they work on whole vectors, or on masks
# known only at run time, for which the two solvers together do not finish.

def _pext_any(b, w, a):
    """pext with a mask that is only known at run time."""
    x, m = a
    need(x.w == m.w == w and w in (32, 64), "two words")
    out, at = b.const(w, 0), b.const(w, 0)  # bit i goes to the place that the number of mask bits below i says
    for i in range(w):
        bit = b.and_(b.ext(x, i, 1), b.ext(m, i, 1))
        out = b.xor(out, b.apply("shl", w, [b.zext(bit, w), at]))
        at = b.add(at, b.zext(b.ext(m, i, 1), w))
    return out


def _pdep_any(b, w, a):
    x, m = a
    need(x.w == m.w == w and w in (32, 64), "two words")
    out, at = [], b.const(w, 0)
    for i in range(w):
        out.append(b.and_(b.ext(m, i, 1), b.ext(b.apply("lshr", w, [x, at]), 0, 1)))
        at = b.add(at, b.zext(b.ext(m, i, 1), w))
    return b.concat(*reversed(out))


def _crc32_of(n):
    def spec(b, w, a):
        x, y = a
        need(x.w == 32 and y.w == n and w == 32, f"a 32-bit state and {n} bits of data")
        return b.apply("crc32c", 32, [x, y])
    return spec


def _dpbusd(b, w, a):
    """vpdpbusd: to each 32-bit lane of the first input add four products of an unsigned and a signed byte, modulo 2^32."""
    s, x, y = a
    need(s.w == x.w == y.w == w and w % 32 == 0, "three vectors")
    out = []
    for lane in range(0, w, 32):
        total = b.ext(s, lane, 32)
        for i in range(lane, lane + 32, 8):
            total = b.add(total, b.mul(b.zext(b.ext(x, i, 8), 32), b.sext(b.ext(y, i, 8), 32)))
        out.append(total)
    return b.concat(*reversed(out))


def _phminposuw(b, w, a):
    """The smallest of eight unsigned 16-bit words, and above it the number of the first word that has this value."""
    x, = a
    need(x.w == 128 and w <= 128, "eight words")
    best, at = b.ext(x, 0, 16), b.const(3, 0)
    for i in range(1, 8):
        word = b.ext(x, 16 * i, 16)
        less = b.ult(word, best)
        best, at = b.ite(less, word, best), b.ite(less, b.const(3, i), at)
    return fit(b, b.concat(at, best), w)


def _pmulhrsw(b, w, a):
    """Product of signed 16-bit words as fractions, rounded: ((x * y >> 14) + 1) >> 1."""
    x, y = a
    need(x.w == y.w == w and w % 16 == 0, "two vectors")
    out = []
    for i in range(0, w, 16):
        p = b.mul(b.sext(b.ext(x, i, 16), 32), b.sext(b.ext(y, i, 16), 32))
        out.append(b.ext(b.add(b.ext(p, 14, 18), b.const(18, 1)), 1, 16))
    return b.concat(*reversed(out))


def _pshufb_any(b, w, a):
    """vpshufb with a table that is an input: sixteen bytes to choose from, per 128-bit lane, or 0 where bit 7 is set."""
    t, x = a
    need(t.w == x.w == w and w % 128 == 0, "a table and as many indices")
    out = []
    for i in range(0, w, 8):
        lane, pick = i // 128 * 128, b.ext(x, i, 8)
        row = [b.ext(t, lane + 8 * k, 8) for k in range(16)]
        for bit in range(4):
            row = [b.ite(b.ext(pick, bit, 1), hi, lo) for lo, hi in zip(row[::2], row[1::2])]
        out.append(b.ite(b.ext(pick, 7, 1), b.const(8, 0), row[0]))
    return b.concat(*reversed(out))


def _clmul_lanes(b, w, a, select=0):
    """vpclmulqdq: in each 128-bit lane, the product of one half of x and one half of y. Bits 0 and 4 of `select`."""
    x, y = a
    need(x.w == y.w == w and w % 128 == 0 and not select & ~0x11, "two vectors")
    halves = [(b.ext(x, i + 64 * (select & 1), 64), b.ext(y, i + 64 * (select >> 4), 64)) for i in range(0, w, 128)]
    return b.concat(*(_clmul(b, 128, list(h)) for h in reversed(halves)))


@functools.lru_cache(None)
def aes_sbox():
    """The inverse in GF(2^8), then the affine map of the standard."""
    def times(x, y):
        r = 0
        while y:
            r ^= x if y & 1 else 0
            x, y = x << 1 ^ (0x11B if x & 0x80 else 0), y >> 1
        return r
    out = []
    for x in range(256):
        inverse = next((y for y in range(256) if times(x, y) == 1), 0)
        out.append(functools.reduce(lambda r, k: r ^ (inverse << k | inverse >> 8 - k) & 255, range(1, 5), inverse) ^ 0x63)
    return bytes(out)


def _aesenc(b, w, a, last=False):
    """One round of AES encryption: ShiftRows, SubBytes, MixColumns (not in the last round), then xor with the round key."""
    x, k = a
    need(x.w == k.w == w == 128, "a block and a round key")
    double = lambda t: b.xor(b.concat(b.ext(t, 0, 7), b.const(1, 0)), b.ite(b.ext(t, 7, 1), b.const(8, 0x1B), b.const(8, 0)))  # noqa: E731
    state = [b.lut(aes_sbox(), 1, b.zext(b.ext(x, 8 * ((i + 4 * (i % 4)) % 16), 8), 64)) for i in range(16)]
    if not last:
        mixed = []
        for i in range(16):
            c = [state[i // 4 * 4 + (i + j) % 4] for j in range(4)]
            mixed.append(b.xor(double(c[0]), double(c[1]), c[1], c[2], c[3]))
        state = mixed
    return b.xor(b.concat(*reversed(state)), k)


def _sha256rnds2(b, w, a):
    """Two rounds of SHA-256. The inputs are C,D,G,H (`cdgh`, high to low), A,B,E,F (`abef`), and two words of message plus
    constant in the low half of the third. The result is the new A,B,E,F."""
    cdgh, abef, wk = a
    need(cdgh.w == abef.w == w == 128 and wk.w >= 64, "two halves of the state and two words")
    word = lambda t, i: b.ext(t, 32 * i, 32)  # noqa: E731
    turn = lambda t, *ns: b.xor(*(b.apply("fshr", 32, [t, t, b.const(32, n)]) for n in ns))  # noqa: E731
    (h, g, d, c), (f, e, b_, a_) = ([word(t, i) for i in range(4)] for t in (cdgh, abef))
    for i in range(2):
        choose = b.xor(b.and_(e, f), b.and_(b.inv(e), g))
        most = b.xor(b.and_(a_, b_), b.and_(a_, c), b.and_(b_, c))
        t = b.add(b.add(b.add(h, turn(e, 6, 11, 25)), choose), word(wk, i))
        a_, b_, c, d, e, f, g, h = b.add(t, b.add(turn(a_, 2, 13, 22), most)), a_, b_, c, b.add(d, t), e, f, g
    return b.concat(a_, b_, e, f)


SPECS = {
    "popcnt": _unary("ctpop"), "tzcnt": _tzcnt, "lzcnt": _unary("ctlz"), "bswap": _unary("bswap"), "rol": _rol, "andn": _andn,
    "blsi": _low_bit("blsi"), "blsr": _low_bit("blsr"), "blsmsk": _low_bit("blsmsk"), "bzhi": _bzhi, "bextr": _bextr, "pext": _pext, "pdep": _pdep,
    "mulx": _mulx, "adc": _adc(1, 0), "adc_carry": _adc(1, 1), "sbb": _adc(-1, 0), "sbb_borrow": _adc(-1, 1),
    "add_sat": _pick(("uadd_sat", "sadd_sat")), "sub_sat": _pick(("usub_sat", "ssub_sat")), "min": _pick(("umin", "smin")), "max": _pick(("umax", "smax")),
    "abs": _unary("abs"), "cmov": _cmov, "pclmulqdq": _clmul, "gf2p8affineqb": _affine, "pshufb": _pshufb, "pshufb_pair": _pshufb_pair, "vpternlog": _ternlog,
    "pmaddubsw": _maddubs, "pmaddwd": _maddwd, "psadbw": _sad, "psadbw_zero": _sum_bytes, "pavg": _avg, "absdiff": _absdiff,
    "paddb": _lanewise("add", 8), "psubb": _lanewise("sub", 8), "any_byte_equal": _any_byte("equal"), "any_byte_high": _any_byte("high"), "pmovmskb": _movmsk,
    "in_range": _in_range, "bt": _bit_test, "crc32": _crc32,
    "pext_any": _pext_any, "pdep_any": _pdep_any, "crc32_u8": _crc32_of(8), "crc32_u32": _crc32_of(32), "crc32_u64": _crc32_of(64), "vpdpbusd": _dpbusd,
    "vphminposuw": _phminposuw, "vpmulhrsw": _pmulhrsw, "vpshufb_lut16": _pshufb_any, "vpclmulqdq": _clmul_lanes, "aesenc": _aesenc, "sha256rnds2": _sha256rnds2,
}
