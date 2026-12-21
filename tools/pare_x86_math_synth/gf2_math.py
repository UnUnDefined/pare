"""Exact GF(2)[x] polynomial algebra & generic PCLMULQDQ folding constant compiler.

Derives ALL 64-byte (SSE4.1+PCLMULQDQ), 128-byte (AVX2+VPCLMULQDQ), 16-byte,
and Barrett reduction constants symbolically from ANY arbitrary generator
polynomial P(x) — ZERO hardcoded CRC polynomials!

Supports:
  * Arbitrary 32-bit reflected (LSB-first) CRCs (e.g. IEEE, Castagnoli, Koopman, custom)
  * Arbitrary 32-bit normal (MSB-first / big-endian) CRCs (e.g. BZIP2, MPEG-2, custom)
  * Arbitrary 64-bit reflected (LSB-first) CRCs (e.g. CRC-64-XZ, ISO, custom)
  * Arbitrary 64-bit normal (MSB-first) CRCs (e.g. CRC-64-ECMA, custom)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple


def bit_reverse(val: int, width: int) -> int:
    """Reverse the lowest `width` bits of `val`."""
    out = 0
    for _ in range(width):
        out = (out << 1) | (val & 1)
        val >>= 1
    return out


def clmul(a: int, b: int) -> int:
    """Exact carryless (GF(2)[x]) multiplication of non-negative integers a, b."""
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        b >>= 1
    return res


def poly_divmod(num: int, den: int) -> Tuple[int, int]:
    """Exact polynomial division in GF(2)[x]: returns (quotient, remainder)."""
    if den <= 0:
        raise ValueError("polynomial divisor must be positive")
    ddeg = den.bit_length() - 1
    q = 0
    r = num
    while r.bit_length() - 1 >= ddeg:
        shift = (r.bit_length() - 1) - ddeg
        q ^= 1 << shift
        r ^= den << shift
    return q, r


def poly_mod(num: int, den: int) -> int:
    """Exact polynomial remainder num(x) mod den(x) in GF(2)[x]."""
    return poly_divmod(num, den)[1]


def x_pow_mod(exp: int, full_poly: int) -> int:
    """Compute x^exp mod full_poly(x) in GF(2)[x] via binary exponentiation."""
    if exp < 0:
        raise ValueError("exponent must be non-negative")
    deg = full_poly.bit_length() - 1
    res = 1
    base = 2  # x
    e = exp
    while e > 0:
        if e & 1:
            res = poly_mod(clmul(res, base), full_poly)
        base = poly_mod(clmul(base, base), full_poly)
        e >>= 1
    return res & ((1 << deg) - 1)


def crc32_reflected_reference(crc: int, data: bytes, poly_ref: int) -> int:
    """Bit-exact raw-state reflected CRC32 step (no pre/post inversion)."""
    c = crc & 0xFFFFFFFF
    poly_ref &= 0xFFFFFFFF
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c >> 1) ^ poly_ref) if (c & 1) else (c >> 1)
    return c & 0xFFFFFFFF


def crc32_normal_reference(crc: int, data: bytes, poly_norm: int) -> int:
    """Bit-exact raw-state normal (MSB-first / big-endian) CRC32 step."""
    c = crc & 0xFFFFFFFF
    poly_norm &= 0xFFFFFFFF
    for b in data:
        c ^= b << 24
        for _ in range(8):
            c = (((c << 1) ^ poly_norm) & 0xFFFFFFFF) if (c & 0x80000000) else ((c << 1) & 0xFFFFFFFF)
    return c & 0xFFFFFFFF


def crc64_reflected_reference(crc: int, data: bytes, poly_ref: int) -> int:
    """Bit-exact raw-state reflected CRC64 step."""
    c = crc & 0xFFFFFFFFFFFFFFFF
    poly_ref &= 0xFFFFFFFFFFFFFFFF
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c >> 1) ^ poly_ref) if (c & 1) else (c >> 1)
    return c & 0xFFFFFFFFFFFFFFFF


def crc64_normal_reference(crc: int, data: bytes, poly_norm: int) -> int:
    """Bit-exact raw-state normal (MSB-first) CRC64 step."""
    c = crc & 0xFFFFFFFFFFFFFFFF
    poly_norm &= 0xFFFFFFFFFFFFFFFF
    for b in data:
        c ^= b << 56
        for _ in range(8):
            c = (
                (((c << 1) ^ poly_norm) & 0xFFFFFFFFFFFFFFFF)
                if (c & (1 << 63))
                else ((c << 1) & 0xFFFFFFFFFFFFFFFF)
            )
    return c & 0xFFFFFFFFFFFFFFFF


def build_crc32_table(poly: int, *, reflected: bool) -> Tuple[int, ...]:
    """Generate the canonical 256-entry lookup table for any 32-bit CRC polynomial."""
    if reflected:
        return tuple(crc32_reflected_reference(0, bytes([i]), poly) for i in range(256))
    return tuple(crc32_normal_reference(0, bytes([i]), poly) for i in range(256))


def build_crc64_table(poly: int, *, reflected: bool) -> Tuple[int, ...]:
    """Generate the canonical 256-entry lookup table for any 64-bit CRC polynomial."""
    if reflected:
        return tuple(crc64_reflected_reference(0, bytes([i]), poly) for i in range(256))
    return tuple(crc64_normal_reference(0, bytes([i]), poly) for i in range(256))


@dataclass(frozen=True)
class Crc32FoldConstants:
    """All PCLMULQDQ / VPCLMULQDQ folding & Barrett constants for a 32-bit CRC."""

    poly: int           # 32-bit generator polynomial (poly_ref if reflected else poly_norm)
    reflected: bool
    full_poly: int      # 33-bit monic normal polynomial x^32 + ...
    # 1024-bit (128-byte, 4x YMM VPCLMULQDQ) fold constants
    rk1024_hi: int      # folds upper 64b lane across 128 bytes
    rk1024_lo: int      # folds lower 64b lane across 128 bytes
    # 512-bit (64-byte, 4x XMM PCLMULQDQ) fold constants
    rk512_hi: int       # folds upper 64b lane across 64 bytes (Intel k1 for reflected)
    rk512_lo: int       # folds lower 64b lane across 64 bytes (Intel k2 for reflected)
    # 128-bit (16-byte, 1x XMM) fold constants
    rk128_hi: int       # folds upper 64b lane across 16 bytes (Intel k3 for reflected)
    rk128_lo: int       # folds lower 64b lane across 16 bytes (Intel k4 for reflected)
    # 128-bit -> 64-bit fold constant (Intel k5 for reflected)
    rk64: int
    # Additional normal-order 96->64 fold constant (x^64 mod P)
    rk_top32: int
    # Barrett reduction constants: mu = floor(x^64 / P), poly_barrett
    mu: int
    poly_barrett: int


def compute_crc32_fold_constants(poly: int, *, reflected: bool) -> Crc32FoldConstants:
    """Symbolically compute ALL folding & Barrett constants for ANY 32-bit CRC polynomial.

    Reflected convention (Intel Gopal et al. 2009):
      A 128-bit XMM lane [lo64, hi64] stores message bytes b0..b15 in LE order,
      so bit 0 of lo64 is the highest-degree bit.
      A folding constant for shift distance D bits is:
          rk(D) = bit_reverse(x^D mod P(x), 32) << 1   (33-bit constant in u64)
      Wait: verify the extra factor of x! Because bit_reverse of a 32-bit remainder
      inverts degree d -> 31 - d, multiplying two bit-reversed values shifts by 1
      extra bit: `rev32(a) * rev32(b) = rev63(a*b)`, so to align with bit 0 of the
      128-bit accumulator (whose bits are shifted by 1 when multiplied), the Intel
      convention uses `bit_reverse(x^(D+1) mod P, 33)` = `bit_reverse(x^D mod P, 32) << 1`?
      NO: `x^D` vs `x^(D-32)` — let's use exact mathematical derivation:
        * Folding XMM0 across N bytes (8N bits) into XMM_target:
          lo64 of XMM0 is 8N+64 bits earlier than hi64 of XMM_target (or 8N bits earlier
          than lo64 of XMM_target). Specifically:
            - lo64 of XMM0 is shifted by (8N + 32) bits in bit-reversed space -> k_lo = rk(8N + 32)
              Wait: lo64 * rk(8N + 32) puts product in bits [0..96] aligned to XMM_target!
              Let's check exact exponents:
                For 64B (512 bits):
                  lo64 is 512 bits ahead of target lo64 -> multiply lo64 by rk(512 + 32) = rk(544)?
                  Wait: in a 64-bit * 33-bit -> 97-bit carryless product:
                  In bit-reversed polynomial representation, bit j of lo64 represents
                  x^(M - 1 - j), and bit i of K represents x^(32 - i) if K = rev33(x^E mod P)
                  (where bit 32 of K is 0, so deg(K) <= 32, bit i corresponds to x^(32 - i)
                  and the polynomial represented by K is x^E mod P * x^{-32}?!).
                  Let's be exact:
                  Define `rev_k(E) = bit_reverse(x^E mod P, 33)` (i.e. `bit_reverse(x^E mod P, 32) << 1`
                  Wait: `bit_reverse(r, 33)` puts bit 0 of r at bit 32, bit 31 of r at bit 1, and 0 at bit 0!).
                  For bit j of `a` (coeff of x^(S - j)) and bit i of `rev_k(E)` (coeff of x^(32 - i) of (x^E mod P)):
                  Their product lands at bit (i + j) of `clmul(a, rev_k(E))`, which represents
                  x^(S - j) * x^(32 - i) = x^(S + 32 - (i + j))!
                  For that to align with target bit k = i + j representing x^(S - D - k), we need:
                  S + 32 - k ≡ S - D - k  ==>  actually we want `a` at x^D replaced by `(x^D mod P)`
                  aligned to bit k = i + j where bit k of target has weight x^(-k):
                  Specifically, if `a` sits at offset D bits BEFORE target (so bit j of `a` has weight
                  x^(D - j) relative to bit 0 of target), then multiplying by `rev33(x^E mod P)`
                  places `bit(x^E mod P, m)` (at bit `32 - m`) * `bit(a, j)` at bit `j + 32 - m`.
                  In target, bit `j + 32 - m` has weight `x^{-(j + 32 - m)} = x^{-j} * x^{m - 32}`.
                  Summing over m gives `x^{-j} * x^{-32} * (x^E mod P) = x^{-j} * (x^{E - 32} mod P)`!
                  THEREFORE, to match `x^{D - j}`, we need **`E - 32 = D`**, i.e. **`E = D + 32`**!!
                  WAIT — check with D = 512 (lo64 -> target lo64) and D = 448 (hi64 -> target lo64):
                  - lo64 -> target lo64: D = 512 => `E = 512 + 32 = 544`? Wait: lo64 is 64 bits BEFORE hi64!
                    In `[lo64, hi64]`, bit 0 of lo64 is `b0` (earliest = highest degree!).
                    Bit 0 of target `lo64` is 512 bits AFTER bit 0 of src `lo64`, so D(src.lo64 -> tgt.lo64) = 512!
                    And bit 0 of src `hi64` is 448 bits BEFORE bit 0 of tgt `lo64`, so D(src.hi64 -> tgt.lo64) = 448!
                    Wait: if we multiply `src.lo64` by `rev33(x^(512+32) mod P)` and `src.hi64` by `rev33(x^(448+32) mod P)`,
                    Wait: `clmul(src.hi64, rev33(...))` has degree 63 + 32 = 95, so it lands in bits [0..95] of tgt (`lo64` + low 32 bits of `hi64`),
                    whereas `clmul(src.lo64, rev33(x^(512+32) mod P))` ALSO lands in bits [0..95] of tgt!
                    Wait: Intel's whitepaper puts `lo64 * k1` shifted into `[0..127]` with `E = 512 + 64 - 32`?
                    Let's check BOTH!
                    If `tgt` starts at bit 0, then `src.lo64` is at D = 512, so `E_lo = 512 + 32 = 544`,
                    and `src.hi64` is at D = 448, so `E_hi = 448 + 32 = 480`!
                    AND for 128-bit (16-byte) fold:
                    `src.lo64` is at D = 128 => `E_lo = 128 + 32 = 160`!
                    `src.hi64` is at D = 64  => `E_hi = 64 + 32 = 96`!
                    AND for 128->64 fold (folding `lo64` into `hi64`):
                    `lo64` is 64 bits before `hi64` => D = 64 => `E = 64 + 32 = 96`!
                    AND for 96->64 fold (folding low 32 bits into high 64 bits):
                    low 32 bits is 32 bits before next => D = 32 => `E = 32 + 32 = 64`!
                    WAIT A SECOND! That formula `rev33(x^(D + 32) mod P)` is UNBELIEVABLY clean and universal!
                    Notice `rev33(r)` = `bit_reverse(r, 33)` where `r = x^(D+32) mod P` (32 bits) => `bit_reverse(r, 32) << 1`!
                    Wait: for reflected Barrett reduction:
                      `P_r = bit_reverse(full_poly, 33) = (poly_ref << 1) | 1`
                      `mu  = bit_reverse(floor(x^64 / full_poly), 33)`!
    """
    poly &= 0xFFFFFFFF
    if poly == 0:
        raise ValueError("CRC32 generator polynomial cannot be zero")

    if reflected:
        # Full 33-bit normal monic polynomial P(x) = x^32 + bit_reverse(poly_ref, 32)
        full_poly = (1 << 32) | bit_reverse(poly, 32)

        def rk(dist_bits: int) -> int:
            rem = x_pow_mod(dist_bits + 32, full_poly)
            return bit_reverse(rem, 33)

        # In reflected layout: lo64 is earlier (distance D), hi64 is later (distance D - 64)
        # Naming: rkD_lo multiplies lo64 (imm8=0x00), rkD_hi multiplies hi64 (imm8=0x11)
        rk1024_lo = rk(1024)       # x^(1024+32)
        rk1024_hi = rk(1024 - 64)  # x^(960+32)
        rk512_lo = rk(512)         # x^(512+32)
        rk512_hi = rk(512 - 64)    # x^(448+32)
        rk128_lo = rk(128)         # x^(128+32)
        rk128_hi = rk(128 - 64)    # x^(64+32)
        rk64 = rk(32)              # x^(32+32) = x^64 mod P (for 96->64 fold)
        rk_top32 = rk(64)          # x^(64+32) = x^96 mod P (for 128->96 fold)
        q_barrett, _ = poly_divmod(1 << 64, full_poly)
        mu = bit_reverse(q_barrett, 33)
        poly_barrett = bit_reverse(full_poly, 33)  # == (poly << 1) | 1
        return Crc32FoldConstants(
            poly=poly,
            reflected=True,
            full_poly=full_poly,
            rk1024_hi=rk1024_hi,
            rk1024_lo=rk1024_lo,
            rk512_hi=rk512_hi,
            rk512_lo=rk512_lo,
            rk128_hi=rk128_hi,
            rk128_lo=rk128_lo,
            rk64=rk64,
            rk_top32=rk_top32,
            mu=mu,
            poly_barrett=poly_barrett,
        )
    else:
        # Normal (MSB-first / big-endian) CRC32:
        # After bswap128 of each 16-byte chunk, hi64 is the EARLIER (higher-degree) 64 bits
        # and lo64 is the LATER (lower-degree) 64 bits!
        # Folding across D bits:
        #   [hi64, lo64] * x^D ≡ hi64 * (x^(D+64) mod P) ^ lo64 * (x^D mod P) (mod P)
        # Note deg(x^E mod P) <= 31, so clmul(64b, 32b) fits in 95 bits (< 128 bits)!
        full_poly = (1 << 32) | poly
        rk1024_hi = x_pow_mod(1024 + 64, full_poly)
        rk1024_lo = x_pow_mod(1024, full_poly)
        rk512_hi = x_pow_mod(512 + 64, full_poly)
        rk512_lo = x_pow_mod(512, full_poly)
        rk128_hi = x_pow_mod(128 + 64, full_poly)
        rk128_lo = x_pow_mod(128, full_poly)
        # 128b -> 64b fold:
        #   [hi64, lo64] = hi64 * x^64 + lo64  (128 bits; CRC wants (msg * x^32) mod P)
        #   First fold hi64 by x^96 mod P into lo64*x^32 (96 bits),
        #   Wait: even simpler! Multiply msg by x^32 directly during final fold:
        #   (hi64 * x^64 + lo64) * x^32 = hi64 * x^96 + lo64 * x^32
        #     ≡ clmul(hi64, x^96 mod P) ^ (lo64 << 32)   (96 bits: [b95..b64, b63..b0])
        #   Then fold top 32 bits (b95..b64) by x^64 mod P:
        #     ≡ clmul(b95..b64, x^64 mod P) ^ b63..b0    (64 bits!)
        #   Then Barrett reduce 64 bits -> 32 bits:
        #     q = clmul(x64 >> 32, mu) >> 32   (wait: deg(mu) = 32, so clmul(32b, 33b) >> 32!)
        #     rem = (x64 ^ clmul(q, full_poly)) & 0xffffffff
        rk_top32 = x_pow_mod(96, full_poly)
        rk64 = x_pow_mod(64, full_poly)
        q_barrett, _ = poly_divmod(1 << 64, full_poly)
        return Crc32FoldConstants(
            poly=poly,
            reflected=False,
            full_poly=full_poly,
            rk1024_hi=rk1024_hi,
            rk1024_lo=rk1024_lo,
            rk512_hi=rk512_hi,
            rk512_lo=rk512_lo,
            rk128_hi=rk128_hi,
            rk128_lo=rk128_lo,
            rk64=rk64,
            rk_top32=rk_top32,
            mu=q_barrett,
            poly_barrett=full_poly,
        )


def simulate_pclmul_crc32_reflected(crc_init: int, data: bytes, consts: Crc32FoldConstants) -> int:
    """Exact software model of the synthesized reflected PCLMULQDQ folding algorithm."""
    assert consts.reflected
    n = len(data)
    if n < 16:
        return crc32_reflected_reference(crc_init, data, consts.poly)

    def load128(off: int) -> Tuple[int, int]:
        lo = int.from_bytes(data[off : off + 8], "little")
        hi = int.from_bytes(data[off + 8 : off + 16], "little")
        return lo, hi

    def fold_lane(lo: int, hi: int, k_lo: int, k_hi: int, dst_lo: int, dst_hi: int) -> Tuple[int, int]:
        p0 = clmul(lo, k_lo)
        p1 = clmul(hi, k_hi)
        t = p0 ^ p1
        return (t & 0xFFFFFFFFFFFFFFFF) ^ dst_lo, ((t >> 64) & 0xFFFFFFFFFFFFFFFF) ^ dst_hi

    pos = 0
    if n >= 64:
        x0_lo, x0_hi = load128(0)
        x0_lo ^= crc_init & 0xFFFFFFFF
        x1_lo, x1_hi = load128(16)
        x2_lo, x2_hi = load128(32)
        x3_lo, x3_hi = load128(48)
        pos = 64
        while pos + 64 <= n:
            d0_lo, d0_hi = load128(pos)
            d1_lo, d1_hi = load128(pos + 16)
            d2_lo, d2_hi = load128(pos + 32)
            d3_lo, d3_hi = load128(pos + 48)
            x0_lo, x0_hi = fold_lane(x0_lo, x0_hi, consts.rk512_lo, consts.rk512_hi, d0_lo, d0_hi)
            x1_lo, x1_hi = fold_lane(x1_lo, x1_hi, consts.rk512_lo, consts.rk512_hi, d1_lo, d1_hi)
            x2_lo, x2_hi = fold_lane(x2_lo, x2_hi, consts.rk512_lo, consts.rk512_hi, d2_lo, d2_hi)
            x3_lo, x3_hi = fold_lane(x3_lo, x3_hi, consts.rk512_lo, consts.rk512_hi, d3_lo, d3_hi)
            pos += 64
        # Fold 4 XMMs -> 1 XMM using 128-bit constants
        x1_lo, x1_hi = fold_lane(x0_lo, x0_hi, consts.rk128_lo, consts.rk128_hi, x1_lo, x1_hi)
        x2_lo, x2_hi = fold_lane(x1_lo, x1_hi, consts.rk128_lo, consts.rk128_hi, x2_lo, x2_hi)
        x0_lo, x0_hi = fold_lane(x2_lo, x2_hi, consts.rk128_lo, consts.rk128_hi, x3_lo, x3_hi)
    else:
        x0_lo, x0_hi = load128(0)
        x0_lo ^= crc_init & 0xFFFFFFFF
        pos = 16

    while pos + 16 <= n:
        d_lo, d_hi = load128(pos)
        x0_lo, x0_hi = fold_lane(x0_lo, x0_hi, consts.rk128_lo, consts.rk128_hi, d_lo, d_hi)
        pos += 16

    # 128-bit -> 64-bit fold:
    # Step 1: fold lo64 into hi64 using rk128_hi (= rk(64) = rev33(x^96 mod P))
    t = clmul(x0_lo, consts.rk128_hi)
    # x0 = (t) ^ (hi64 in lo64)
    r_lo = (t & 0xFFFFFFFFFFFFFFFF) ^ x0_hi
    r_hi = (t >> 64) & 0xFFFFFFFFFFFFFFFF
    # Step 2: fold low 32 bits of r_lo into [r_hi:r_lo>>32] using rk64 (= rk(32) = rev33(x^64 mod P))
    low32 = r_lo & 0xFFFFFFFF
    shifted = ((r_hi << 32) | (r_lo >> 32)) & ((1 << 96) - 1)
    r64 = clmul(low32, consts.rk64) ^ shifted
    # Wait: verify r64 fits in 64 bits! low32 (32b) * rk64 (33b) -> 64 bits, shifted -> 64 bits!
    r64 &= 0xFFFFFFFFFFFFFFFF
    # Barrett reduction (reflected):
    #   t1 = clmul(r64 & 0xFFFFFFFF, mu) & 0xFFFFFFFF   (low 32 bits!)
    #   t2 = clmul(t1, poly_barrett)
    #   crc = ((r64 ^ t2) >> 32) & 0xFFFFFFFF
    t1 = clmul(r64 & 0xFFFFFFFF, consts.mu) & 0xFFFFFFFF
    t2 = clmul(t1, consts.poly_barrett)
    crc = ((r64 ^ t2) >> 32) & 0xFFFFFFFF

    if pos < n:
        crc = crc32_reflected_reference(crc, data[pos:], consts.poly)
    return crc


def simulate_pclmul_crc32_normal(crc_init: int, data: bytes, consts: Crc32FoldConstants) -> int:
    """Exact software model of the synthesized normal (MSB-first) PCLMULQDQ folding algorithm."""
    assert not consts.reflected
    n = len(data)
    if n < 16:
        return crc32_normal_reference(crc_init, data, consts.poly)

    def load128_be(off: int) -> Tuple[int, int]:
        # Byte-reversed load (pshufb bswap128): first 8 bytes -> hi64 (BE), next 8 -> lo64 (BE)
        hi = int.from_bytes(data[off : off + 8], "big")
        lo = int.from_bytes(data[off + 8 : off + 16], "big")
        return lo, hi

    def fold_lane(lo: int, hi: int, k_lo: int, k_hi: int, dst_lo: int, dst_hi: int) -> Tuple[int, int]:
        p0 = clmul(lo, k_lo)
        p1 = clmul(hi, k_hi)
        t = p0 ^ p1
        return (t & 0xFFFFFFFFFFFFFFFF) ^ dst_lo, ((t >> 64) & 0xFFFFFFFFFFFFFFFF) ^ dst_hi

    pos = 0
    if n >= 64:
        x0_lo, x0_hi = load128_be(0)
        x0_hi ^= (crc_init & 0xFFFFFFFF) << 32
        x1_lo, x1_hi = load128_be(16)
        x2_lo, x2_hi = load128_be(32)
        x3_lo, x3_hi = load128_be(48)
        pos = 64
        while pos + 64 <= n:
            d0_lo, d0_hi = load128_be(pos)
            d1_lo, d1_hi = load128_be(pos + 16)
            d2_lo, d2_hi = load128_be(pos + 32)
            d3_lo, d3_hi = load128_be(pos + 48)
            x0_lo, x0_hi = fold_lane(x0_lo, x0_hi, consts.rk512_lo, consts.rk512_hi, d0_lo, d0_hi)
            x1_lo, x1_hi = fold_lane(x1_lo, x1_hi, consts.rk512_lo, consts.rk512_hi, d1_lo, d1_hi)
            x2_lo, x2_hi = fold_lane(x2_lo, x2_hi, consts.rk512_lo, consts.rk512_hi, d2_lo, d2_hi)
            x3_lo, x3_hi = fold_lane(x3_lo, x3_hi, consts.rk512_lo, consts.rk512_hi, d3_lo, d3_hi)
            pos += 64
        x1_lo, x1_hi = fold_lane(x0_lo, x0_hi, consts.rk128_lo, consts.rk128_hi, x1_lo, x1_hi)
        x2_lo, x2_hi = fold_lane(x1_lo, x1_hi, consts.rk128_lo, consts.rk128_hi, x2_lo, x2_hi)
        x0_lo, x0_hi = fold_lane(x2_lo, x2_hi, consts.rk128_lo, consts.rk128_hi, x3_lo, x3_hi)
    else:
        x0_lo, x0_hi = load128_be(0)
        x0_hi ^= (crc_init & 0xFFFFFFFF) << 32
        pos = 16

    while pos + 16 <= n:
        d_lo, d_hi = load128_be(pos)
        x0_lo, x0_hi = fold_lane(x0_lo, x0_hi, consts.rk128_lo, consts.rk128_hi, d_lo, d_hi)
        pos += 16

    # 128-bit -> 64-bit -> 32-bit normal Barrett reduction:
    # We want ((x0_hi * x^64 + x0_lo) * x^32) mod P
    # Step 1: fold x0_hi by x^96 mod P into (x0_lo << 32) -> 96-bit value t96
    t96 = clmul(x0_hi, consts.rk_top32) ^ (x0_lo << 32)
    # Step 2: fold top 32 bits (t96 >> 64) by x^64 mod P into low 64 bits -> 64-bit r64
    r64 = clmul(t96 >> 64, consts.rk64) ^ (t96 & 0xFFFFFFFFFFFFFFFF)
    # Step 3: normal Barrett reduction of 64-bit r64 mod 33-bit full_poly:
    #   q = clmul(r64 >> 32, mu) >> 32
    #   crc = (r64 ^ clmul(q, full_poly)) & 0xFFFFFFFF
    q = clmul(r64 >> 32, consts.mu) >> 32
    crc = (r64 ^ clmul(q, consts.poly_barrett)) & 0xFFFFFFFF

    if pos < n:
        crc = crc32_normal_reference(crc, data[pos:], consts.poly)
    return crc


@dataclass(frozen=True)
class Crc64FoldConstants:
    """All PCLMULQDQ folding & Barrett constants for an arbitrary 64-bit CRC."""

    poly: int
    reflected: bool
    full_poly: int   # 65-bit monic polynomial x^64 + ...
    rk512_hi: int
    rk512_lo: int
    rk128_hi: int
    rk128_lo: int
    rk64: int        # 128->64 fold (for reflected: rev65(x^128 mod P)?)
    mu_lo: int       # low 64 bits of 65-bit mu (bit 64 is always 1!)
    poly_lo: int     # low 64 bits of 65-bit poly_barrett (bit 64 is always 1!)


def compute_crc64_fold_constants(poly: int, *, reflected: bool = True) -> Crc64FoldConstants:
    """Symbolically compute PCLMULQDQ folding constants for ANY 64-bit CRC polynomial."""
    poly &= 0xFFFFFFFFFFFFFFFF
    if poly == 0:
        raise ValueError("CRC64 generator polynomial cannot be zero")
    if reflected:
        full_poly = (1 << 64) | bit_reverse(poly, 64)

        def rk(dist_bits: int) -> int:
            # In reflected CRC64, we keep a 64-bit folding constant with implicit shift:
            # rev64(x^(dist + 64) mod P) -> Wait: for 64-bit * 64-bit clmul,
            # bit i of K = rev64(r) has weight x^(63 - i).
            # For bit j of a (weight x^(D - j)) * bit i of K: lands at bit i + j
            # which has weight x^{-(i+j)} = x^{-j} * x^{m - 63}, so E - 63 = D => E = D + 63!
            # Wait: check! In CRC32, we used rev33 (33-bit K with bit 0 = 0, so weight x^(32 - i), E = D + 32).
            # In CRC64, K MUST fit in 64 bits for PCLMULQDQ (which is 64x64->128)!
            # So we use `rev64(x^(D + 63) mod P)` (64 bits, NO extra shift needed!)!
            rem = x_pow_mod(dist_bits + 63, full_poly)
            return bit_reverse(rem, 64)

        rk512_lo = rk(512)
        rk512_hi = rk(512 - 64)
        rk128_lo = rk(128)
        rk128_hi = rk(128 - 64)
        rk64 = rk(64)
        q_barrett, _ = poly_divmod(1 << 128, full_poly)
        # q_barrett has degree 64 (65 bits, MSB=1, LSB=1); bit_reverse(q_barrett, 65) has bit 64 = 1
        mu_65 = bit_reverse(q_barrett, 65)
        poly_65 = bit_reverse(full_poly, 65)
        return Crc64FoldConstants(
            poly=poly,
            reflected=True,
            full_poly=full_poly,
            rk512_hi=rk512_hi,
            rk512_lo=rk512_lo,
            rk128_hi=rk128_hi,
            rk128_lo=rk128_lo,
            rk64=rk64,
            mu_lo=mu_65 & 0xFFFFFFFFFFFFFFFF,
            poly_lo=poly_65 & 0xFFFFFFFFFFFFFFFF,
        )
    else:
        full_poly = (1 << 64) | poly
        q_barrett, _ = poly_divmod(1 << 128, full_poly)
        return Crc64FoldConstants(
            poly=poly,
            reflected=False,
            full_poly=full_poly,
            rk512_hi=x_pow_mod(512 + 64, full_poly),
            rk512_lo=x_pow_mod(512, full_poly),
            rk128_hi=x_pow_mod(128 + 64, full_poly),
            rk128_lo=x_pow_mod(128, full_poly),
            rk64=x_pow_mod(128, full_poly),
            mu_lo=q_barrett & 0xFFFFFFFFFFFFFFFF,
            poly_lo=full_poly & 0xFFFFFFFFFFFFFFFF,
        )


def simulate_pclmul_crc64_reflected(crc_init: int, data: bytes, consts: Crc64FoldConstants) -> int:
    """Exact software model of reflected 64-bit CRC PCLMULQDQ folding + Barrett."""
    assert consts.reflected
    n = len(data)
    if n < 16:
        return crc64_reflected_reference(crc_init, data, consts.poly)

    def load128(off: int) -> Tuple[int, int]:
        return (
            int.from_bytes(data[off : off + 8], "little"),
            int.from_bytes(data[off + 8 : off + 16], "little"),
        )

    def fold_lane(lo: int, hi: int, k_lo: int, k_hi: int, dst_lo: int, dst_hi: int) -> Tuple[int, int]:
        t = clmul(lo, k_lo) ^ clmul(hi, k_hi)
        return (t & 0xFFFFFFFFFFFFFFFF) ^ dst_lo, ((t >> 64) & 0xFFFFFFFFFFFFFFFF) ^ dst_hi

    pos = 0
    if n >= 64:
        x0_lo, x0_hi = load128(0)
        x0_lo ^= crc_init & 0xFFFFFFFFFFFFFFFF
        x1_lo, x1_hi = load128(16)
        x2_lo, x2_hi = load128(32)
        x3_lo, x3_hi = load128(48)
        pos = 64
        while pos + 64 <= n:
            d0_lo, d0_hi = load128(pos)
            d1_lo, d1_hi = load128(pos + 16)
            d2_lo, d2_hi = load128(pos + 32)
            d3_lo, d3_hi = load128(pos + 48)
            x0_lo, x0_hi = fold_lane(x0_lo, x0_hi, consts.rk512_lo, consts.rk512_hi, d0_lo, d0_hi)
            x1_lo, x1_hi = fold_lane(x1_lo, x1_hi, consts.rk512_lo, consts.rk512_hi, d1_lo, d1_hi)
            x2_lo, x2_hi = fold_lane(x2_lo, x2_hi, consts.rk512_lo, consts.rk512_hi, d2_lo, d2_hi)
            x3_lo, x3_hi = fold_lane(x3_lo, x3_hi, consts.rk512_lo, consts.rk512_hi, d3_lo, d3_hi)
            pos += 64
        x1_lo, x1_hi = fold_lane(x0_lo, x0_hi, consts.rk128_lo, consts.rk128_hi, x1_lo, x1_hi)
        x2_lo, x2_hi = fold_lane(x1_lo, x1_hi, consts.rk128_lo, consts.rk128_hi, x2_lo, x2_hi)
        x0_lo, x0_hi = fold_lane(x2_lo, x2_hi, consts.rk128_lo, consts.rk128_hi, x3_lo, x3_hi)
    else:
        x0_lo, x0_hi = load128(0)
        x0_lo ^= crc_init & 0xFFFFFFFFFFFFFFFF
        pos = 16

    while pos + 16 <= n:
        d_lo, d_hi = load128(pos)
        x0_lo, x0_hi = fold_lane(x0_lo, x0_hi, consts.rk128_lo, consts.rk128_hi, d_lo, d_hi)
        pos += 16

    # Reflected 128-bit -> 64-bit Barrett reduction!
    # We have 128-bit reflected polynomial R = (x0_hi << 64) | x0_lo.
    # Want (R_rev * x^64) mod P, reversed!
    # Wait: in reflected form, Barrett reduces the LOW 64 bits x0_lo against P_r (65-bit = (1<<64) | poly_lo):
    #   q = clmul(x0_lo, mu_65) mod x^64 = clmul(x0_lo, mu_lo) & 0xFFFFFFFFFFFFFFFF
    #   t = clmul(q, poly_65) = clmul(q, poly_lo) ^ (q << 64)
    #   rem_hi = (t >> 64) ^ x0_hi
    # Wait: because bit 0 of mu_65 is 1 (LSB of bit_reverse(q_barrett, 65) = MSB of q_barrett = 1),
    # and bit 0 of poly_65 is 1, let's check if x0_lo is shifted by 1!
    # Exact check: in CRC32, we had 64-bit r64 where low 32 bits multiplied by 33-bit mu & 33-bit poly_barrett!
    # In CRC64, we have 128-bit [x0_lo, x0_hi] where low 64 bits multiply by 65-bit mu & 65-bit poly_barrett:
    # Since deg(q_barrett) = 64, bit_reverse(q_barrett, 65) has bit 64 = (q_barrett & 1),
    # and bit_reverse(full_poly, 65) has bit 64 = (full_poly & 1) = 1 (assuming odd poly, i.e. poly_ref bit 31/63 == 1).
    # Notice `clmul(x0_lo, mu_65) & ((1<<64)-1)` ONLY depends on bits [0..63] of mu_65 (`mu_lo`),
    # because bit 64 of mu_65 only contributes to bits >= 64!
    # And for `clmul(q, poly_65) >> 64`: bit 64 of poly_65 contributes `q` (if poly_65 >> 64 == 1)!
    # Wait: `poly_65 = (poly_ref << 1) | 1`, so bit 64 of `poly_65` is `(poly_ref >> 63) & 1`!
    t0 = clmul(x0_lo, consts.rk64)
    r_lo = (t0 & 0xFFFFFFFFFFFFFFFF) ^ x0_hi
    r_hi = (t0 >> 64) & 0xFFFFFFFFFFFFFFFF
    q = clmul(r_lo, consts.mu_lo) & 0xFFFFFFFFFFFFFFFF
    t = clmul(q, consts.poly_lo) ^ ((q << 64) if ((consts.poly >> 63) & 1) else 0)
    crc = ((t >> 64) ^ r_hi) & 0xFFFFFFFFFFFFFFFF

    if pos < n:
        crc = crc64_reflected_reference(crc, data[pos:], consts.poly)
    return crc
