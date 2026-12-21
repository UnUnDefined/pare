"""x86-64 AVX2 + BMI2 (PEXT/PDEP) + GFNI (VGF2P8AFFINEQB) Machine-Code Synthesizer.

Synthesizes self-contained, zero-relocation, position-independent x86-64 machine
code for three general bit-level kernel families (zero hardcoding of alphabets,
encodings, or crate/function names):

  * Family A (`BitPackSpec`):   k in {1, 2, 4}, LSB/MSB, arbitrary 256-entry
                                u8 -> Option<k-bit> LUT (optional validation).
  * Family B (`BitUnpackSpec`): k in {1, 2, 4}, LSB/MSB, arbitrary 2^k-entry
                                output alphabet via BMI2 `PDEP` + AVX2 `VPSHUFB`
                                (with pure-AVX2 fallback when BMI2 is absent).
  * Family C (`BitPermSpec`):   arbitrary 8x8 GF(2) affine map `y = A*x ^ c`
                                + optional byte-order reversal via GFNI
                                `VGF2P8AFFINEQB` + AVX2 `VPSHUFB`/`VPERM2I128`
                                (with pure-AVX2 nibble-split `VPSHUFB` fallback).

Every synthesized kernel:
  - Uses ONLY unaligned loads/stores (`vmovdqu`, scalar `mov`/`movzx`) so arbitrary
    unaligned buffers never fault.
  - Emits `vzeroupper` before every `ret` whenever 256-bit YMM registers are touched.
  - Preserves all System V AMD64 callee-saved GPRs (`rbx, rbp, r12..r15`) and `rsp`.
  - Contains all constant pools inline in `.text.<sym>` via RIP-relative addressing
    with ZERO relocations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple, Union

import iced_x86 as iced


INVALID_CODE = 0xFF


# ===========================================================================
# Exact GF(2)^8 Affine Algebra (Intel VGF2P8AFFINEQB Convention)
# ===========================================================================


def _parity8(x: int) -> int:
    return bin(x & 0xFF).count("1") & 1


def gf2_matrix_from_rows(rows: Sequence[int]) -> int:
    """Pack 8 row-bitmasks (row i -> bit i of output) into Intel GFNI 64-bit matrix.

    In Intel `VGF2P8AFFINEQB` (and Anthropic `X86.Arith.Crypto.Galois.matrixTimes`):
    byte `7 - i` (bits `[8*(7-i) .. 8*(7-i)+7]`) holds row `i` of matrix `A`,
    so `out_bit[i] = parity(row[i] & x) ^ imm8_bit[i]`.
    """
    if len(rows) != 8:
        raise ValueError(f"expected 8 rows, got {len(rows)}")
    q = 0
    for i, r in enumerate(rows):
        q |= (int(r) & 0xFF) << (8 * (7 - i))
    return q


def gf2_matrix_to_rows(matrix_qword: int) -> Tuple[int, ...]:
    """Unpack Intel GFNI 64-bit matrix into 8 row-bitmasks (row i -> output bit i)."""
    return tuple((matrix_qword >> (8 * (7 - i))) & 0xFF for i in range(8))


def gf2_affine_apply(matrix_qword: int, imm8: int, x: int) -> int:
    """Evaluate `y = A * x ^ imm8` over GF(2)^8 matching VGF2P8AFFINEQB."""
    x &= 0xFF
    out = 0
    for i in range(8):
        row = (matrix_qword >> (8 * (7 - i))) & 0xFF
        bit = _parity8(row & x) ^ ((imm8 >> i) & 1)
        out |= bit << i
    return out


def gf2_affine_from_table(table256: Sequence[int]) -> Optional[Tuple[int, int]]:
    """Symbolically extract `(matrix_qword, imm8)` if `table256` is GF(2)^8-affine.

    Verifies exact agreement across ALL 256 byte values (zero sampling!).
    Returns `(matrix_qword, imm8)` or `None` if not GF(2)-affine.
    """
    if len(table256) != 256:
        return None
    c = int(table256[0]) & 0xFF
    cols = [(int(table256[1 << j]) & 0xFF) ^ c for j in range(8)]
    rows = []
    for i in range(8):
        row = 0
        for j in range(8):
            if (cols[j] >> i) & 1:
                row |= 1 << j
        rows.append(row)
    mat = gf2_matrix_from_rows(rows)
    for x in range(256):
        if gf2_affine_apply(mat, c, x) != (int(table256[x]) & 0xFF):
            return None
    return (mat, c)


def gf2_affine_on_subset(
    lut: Sequence[int], valid_bytes: Sequence[int]
) -> Optional[Tuple[int, int]]:
    """Solve `A * x ^ c == lut[x]` over GF(2) on `valid_bytes` via Gaussian elimination.

    Works for ANY subset of bytes (e.g., ASCII valid alphabets). Returns exact
    `(matrix_qword, imm8)` iff every `x in valid_bytes` is matched with zero error.
    """
    if not valid_bytes:
        return (0, 0)
    # Solve 8 independent linear systems over GF(2), one per output bit i (9 unknowns: 8 row bits + c_i)
    rows = [0] * 8
    imm8 = 0
    for out_bit in range(8):
        # Build augmented rows over GF(2): bits 0..7 are row bits, bit 8 is constant c_i, bit 9 is RHS
        eqs = []
        for x in valid_bytes:
            rhs = (int(lut[x]) >> out_bit) & 1
            eqs.append((x & 0xFF) | (1 << 8) | (rhs << 9))
        # Gaussian elimination on columns 0..8
        pivots: List[Tuple[int, int]] = []
        r_idx = 0
        for col in range(9):
            piv = None
            for k in range(r_idx, len(eqs)):
                if (eqs[k] >> col) & 1:
                    piv = k
                    break
            if piv is None:
                continue
            eqs[r_idx], eqs[piv] = eqs[piv], eqs[r_idx]
            p_row = eqs[r_idx]
            for k in range(len(eqs)):
                if k != r_idx and ((eqs[k] >> col) & 1):
                    eqs[k] ^= p_row
            pivots.append((col, r_idx))
            r_idx += 1
        # Check consistency: any remaining row with 0 on cols 0..8 and 1 on col 9 -> inconsistent
        for k in range(r_idx, len(eqs)):
            if (eqs[k] & 0x1FF) == 0 and ((eqs[k] >> 9) & 1):
                return None
        # Extract one solution (free variables = 0)
        sol = [0] * 9
        for col, row_i in pivots:
            sol[col] = (eqs[row_i] >> 9) & 1
        row_mask = 0
        for j in range(8):
            if sol[j]:
                row_mask |= 1 << j
        rows[out_bit] = row_mask
        if sol[8]:
            imm8 |= 1 << out_bit
    mat = gf2_matrix_from_rows(rows)
    for x in valid_bytes:
        if gf2_affine_apply(mat, imm8, x) != (int(lut[x]) & 0xFF):
            return None
    return (mat, imm8)


def gf2_matrix_identity() -> int:
    return gf2_matrix_from_rows([1 << i for i in range(8)])


def gf2_matrix_bit_reverse() -> int:
    return gf2_matrix_from_rows([1 << (7 - i) for i in range(8)])


def gf2_matrix_chunk_reverse(k: int) -> int:
    """Reverse k-bit chunks inside each byte (k in {1, 2, 4, 8})."""
    if k not in (1, 2, 4, 8):
        raise ValueError(f"invalid chunk size k={k}")
    n_chunks = 8 // k
    rows = [0] * 8
    for c in range(n_chunks):
        src_c = n_chunks - 1 - c
        for b in range(k):
            rows[c * k + b] = 1 << (src_c * k + b)
    return gf2_matrix_from_rows(rows)


def gf2_matrix_rotate_left(r: int) -> int:
    r &= 7
    return gf2_matrix_from_rows([1 << ((i - r) & 7) for i in range(8)])


def gf2_matrix_gray() -> int:
    """Gray code `y = x ^ (x >> 1)`."""
    rows = [(1 << i) | ((1 << (i + 1)) if i < 7 else 0) for i in range(8)]
    return gf2_matrix_from_rows(rows)


# ===========================================================================
# Canonical Hashable Kernel Specifications
# ===========================================================================


@dataclass(frozen=True)
class BitPackSpec:
    """Family A: General k-bit-per-byte bit-packing specification (zero hardcoding).

    Packs `G = 8 // k` input bytes into each output byte:
      - `bit_order == "lsb"`: out[j] = sum_{m=0}^{G-1} lut[in[G*j+m]] << (k*m)
      - `bit_order == "msb"`: out[j] = sum_{m=0}^{G-1} lut[in[G*j+m]] << (8 - k*(m+1))
    When `has_validation=True`, any entry `lut[b] == INVALID_CODE (0xFF)` causes
    deterministic early stop at the first invalid group without clobbering `dst`
    at or past that group.
    """

    k: int
    bit_order: str
    lut: Tuple[int, ...]
    has_validation: bool = False
    use_bmi2: bool = True
    use_gfni: bool = True

    def __post_init__(self) -> None:
        if self.k not in (1, 2, 4):
            raise ValueError(f"BitPackSpec.k must be 1, 2, or 4, got {self.k!r}")
        if self.bit_order not in ("lsb", "msb"):
            raise ValueError(f"BitPackSpec.bit_order must be 'lsb' or 'msb', got {self.bit_order!r}")
        if len(self.lut) != 256:
            raise ValueError(f"BitPackSpec.lut must have 256 entries, got {len(self.lut)}")
        max_val = (1 << self.k) - 1
        for i, v in enumerate(self.lut):
            if not isinstance(v, int):
                raise ValueError(f"lut[{i}] must be int")
            if self.has_validation:
                if v != INVALID_CODE and not (0 <= v <= max_val):
                    raise ValueError(f"lut[{i}]={v} out of range 0..{max_val} or 0xFF")
            else:
                if not (0 <= v <= max_val):
                    raise ValueError(f"lut[{i}]={v} out of range 0..{max_val} (has_validation=False)")

    @property
    def group_size(self) -> int:
        return 8 // self.k

    @property
    def lut_hash12(self) -> str:
        return sha256(bytes(self.lut)).hexdigest()[:12]

    @property
    def symbol(self) -> str:
        val_tag = "val" if self.has_validation else "raw"
        isa_tag = f"b{int(self.use_bmi2)}g{int(self.use_gfni)}"
        return f"__pare_bp_pack_k{self.k}_{self.bit_order}_{val_tag}_{isa_tag}_{self.lut_hash12}"

    @property
    def abi_sig(self) -> str:
        return "usize(*mut u8, *const u8, usize)"


@dataclass(frozen=True)
class BitUnpackSpec:
    """Family B: General k-bit-per-byte bit-unpacking specification (zero hardcoding).

    Unpacks each packed input byte into `G = 8 // k` output bytes mapped through
    an arbitrary `2^k`-entry output `alphabet`:
      - `bit_order == "lsb"`: out[G*j + m] = alphabet[(in[j] >> (k*m)) & mask]
      - `bit_order == "msb"`: out[G*j + m] = alphabet[(in[j] >> (8 - k*(m+1))) & mask]
    """

    k: int
    bit_order: str
    alphabet: Tuple[int, ...]
    use_bmi2: bool = True

    def __post_init__(self) -> None:
        if self.k not in (1, 2, 4):
            raise ValueError(f"BitUnpackSpec.k must be 1, 2, or 4, got {self.k!r}")
        if self.bit_order not in ("lsb", "msb"):
            raise ValueError(f"BitUnpackSpec.bit_order must be 'lsb' or 'msb', got {self.bit_order!r}")
        expected_len = 1 << self.k
        if len(self.alphabet) != expected_len:
            raise ValueError(f"BitUnpackSpec.alphabet must have {expected_len} entries, got {len(self.alphabet)}")
        for i, v in enumerate(self.alphabet):
            if not isinstance(v, int) or not (0 <= v <= 255):
                raise ValueError(f"alphabet[{i}]={v} out of range 0..255")

    @property
    def group_size(self) -> int:
        return 8 // self.k

    @property
    def is_identity_alphabet(self) -> bool:
        return self.alphabet == tuple(range(1 << self.k))

    @property
    def alpha_hash12(self) -> str:
        return sha256(bytes(self.alphabet)).hexdigest()[:12]

    @property
    def symbol(self) -> str:
        isa_tag = "bmi2" if self.use_bmi2 else "avx2"
        alpha_hex = bytes(self.alphabet).hex()
        return f"__pare_bp_unpack_k{self.k}_{self.bit_order}_{isa_tag}_{alpha_hex}"

    @property
    def abi_sig(self) -> str:
        return "void(*mut u8, *const u8, usize)"


@dataclass(frozen=True)
class BitPermSpec:
    """Family C: General 8x8 GF(2) byte-bit affine permutation + optional buffer reversal.

    For each output index `i in 0..n`:
      - `reverse_bytes == False`: dst[i] = gf2_affine(matrix_qword, imm8, src[i])
      - `reverse_bytes == True`:  dst[i] = gf2_affine(matrix_qword, imm8, src[n - 1 - i])
    """

    matrix_qword: int
    imm8: int = 0
    reverse_bytes: bool = False
    use_gfni: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.matrix_qword, int) or not (0 <= self.matrix_qword <= 0xFFFFFFFFFFFFFFFF):
            raise ValueError(f"invalid matrix_qword: {self.matrix_qword!r}")
        if not isinstance(self.imm8, int) or not (0 <= self.imm8 <= 0xFF):
            raise ValueError(f"invalid imm8: {self.imm8!r}")

    @property
    def symbol(self) -> str:
        direction = "rev" if self.reverse_bytes else "fwd"
        isa_tag = "gfni" if self.use_gfni else "avx2"
        return f"__pare_bp_perm_{direction}_{isa_tag}_{self.matrix_qword:016x}_{self.imm8:02x}"

    @property
    def abi_sig(self) -> str:
        return "void(*mut u8, *const u8, usize)"


BitSpec = Union[BitPackSpec, BitUnpackSpec, BitPermSpec]


# ===========================================================================
# Reference Semantics (Python Oracle)
# ===========================================================================


def bitpack_reference(src: bytes, spec: BitPackSpec) -> Tuple[bytes, int]:
    """Reference implementation for Family A (`BitPackSpec`).

    Returns `(dst_bytes_written, valid_groups)`.
    """
    g = spec.group_size
    n_groups = len(src) // g
    out = bytearray()
    for grp in range(n_groups):
        base = grp * g
        acc = 0
        for m in range(g):
            code = spec.lut[src[base + m]]
            if spec.has_validation and code == INVALID_CODE:
                return (bytes(out), grp)
            shift = (spec.k * m) if spec.bit_order == "lsb" else (8 - spec.k * (m + 1))
            acc |= (code & ((1 << spec.k) - 1)) << shift
        out.append(acc & 0xFF)
    return (bytes(out), n_groups)


def bitunpack_reference(src: bytes, spec: BitUnpackSpec) -> bytes:
    """Reference implementation for Family B (`BitUnpackSpec`)."""
    g = spec.group_size
    mask = (1 << spec.k) - 1
    out = bytearray(len(src) * g)
    pos = 0
    for b in src:
        for m in range(g):
            shift = (spec.k * m) if spec.bit_order == "lsb" else (8 - spec.k * (m + 1))
            out[pos] = spec.alphabet[(b >> shift) & mask]
            pos += 1
    return bytes(out)


def bitperm_reference(src: bytes, spec: BitPermSpec) -> bytes:
    """Reference implementation for Family C (`BitPermSpec`)."""
    n = len(src)
    out = bytearray(n)
    if spec.reverse_bytes:
        for i in range(n):
            out[i] = gf2_affine_apply(spec.matrix_qword, spec.imm8, src[n - 1 - i])
    else:
        for i in range(n):
            out[i] = gf2_affine_apply(spec.matrix_qword, spec.imm8, src[i])
    return bytes(out)


# ===========================================================================
# Synthesized Kernel Container & GNU `as` Self-Contained Assembler
# ===========================================================================


@dataclass(frozen=True)
class BitKernel:
    symbol: str
    family: str  # "bitpack" | "bitunpack" | "bitperm"
    strategy: str
    spec: BitSpec
    code_bytes: bytes
    code_sha256: str
    required_features: Tuple[str, ...]
    asm_text: str
    metadata: Dict[str, object] = field(default_factory=dict)

    def decode_instructions(self) -> List[iced.Instruction]:
        """Decode ONLY executable instructions (stops at `.Lconst_pool` if marked)."""
        end = int(self.metadata.get("code_exec_end", len(self.code_bytes)))
        dec = iced.Decoder(64, self.code_bytes[:end], ip=0)
        return list(dec)


def _assemble_self_contained(symbol: str, asm_lines: Sequence[str]) -> Tuple[bytes, int]:
    """Assemble `.text.<symbol>` via `as --64`, verify ZERO relocations, return `(bytes, exec_end)`."""
    full_asm = "\n".join(
        [
            ".intel_syntax noprefix",
            f'.section .text.{symbol},"ax",@progbits',
            ".p2align 5",
            f".globl {symbol}",
            f".type {symbol},@function",
            f"{symbol}:",
            *asm_lines,
            f".size {symbol}, .-{symbol}",
            "",
        ]
    )
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        obj = tdp / "k.o"
        raw = tdp / "k.bin"
        r = subprocess.run(
            ["as", "--64", "-o", str(obj)],
            input=full_asm.encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if r.returncode != 0:
            raise RuntimeError(
                f"as failed for {symbol}:\n{r.stderr.decode(errors='replace')}\n--- ASM ---\n{full_asm}"
            )
        # Verify ZERO relocations in `.text.<symbol>`
        rel = subprocess.check_output(["readelf", "-r", str(obj)], text=True)
        if f".rela.text.{symbol}" in rel:
            raise RuntimeError(f"synthesized kernel {symbol} has unexpected relocations:\n{rel}")
        # Find `.L__pare_exec_end` offset if defined
        nm = subprocess.check_output(["nm", "-n", str(obj)], text=True)
        exec_end: Optional[int] = None
        for ln in nm.splitlines():
            parts = ln.split()
            if len(parts) == 3 and parts[2] == "__pare_exec_end":
                exec_end = int(parts[0], 16)
                break
        subprocess.run(
            ["objcopy", "-O", "binary", "-j", f".text.{symbol}", str(obj), str(raw)],
            check=True,
        )
        code = raw.read_bytes()
        if exec_end is None:
            exec_end = len(code)
        return code, exec_end


def _fmt_bytes(data: Sequence[int]) -> str:
    return ".byte " + ", ".join(f"0x{b & 0xFF:02x}" for b in data)


def _dup16_to_32(t16: Sequence[int]) -> List[int]:
    if len(t16) != 16:
        raise ValueError(f"expected 16 bytes, got {len(t16)}")
    return list(t16) + list(t16)


# ===========================================================================
# General Symbolic Byte-Map Decomposition (Zero Hardcoding!)
# ===========================================================================


@dataclass(frozen=True)
class _ValidationDecomp:
    """Exact bipartite validation predicate: `valid(b) <=> (v_lo[b&15] & v_hi[b>>4]) != 0`."""

    v_lo: Tuple[int, ...]  # 16 bytes
    v_hi: Tuple[int, ...]  # 16 bytes


def _decompose_validation(lut: Sequence[int]) -> Optional[_ValidationDecomp]:
    """Attempt exact 8-bit bipartite row-pattern cover for `lut[b] != INVALID_CODE`.

    Covers ANY alphabet with <= 8 distinct non-zero 16-bit low-nibble patterns
    (e.g. hex, DNA ACGTacgt, base32, base64, decimal, binary, octal, ASCII classes).
    """
    patterns: Dict[int, int] = {}
    row_pat = [0] * 16
    for hi in range(16):
        mask16 = 0
        for lo in range(16):
            if lut[(hi << 4) | lo] != INVALID_CODE:
                mask16 |= 1 << lo
        row_pat[hi] = mask16
        if mask16 != 0 and mask16 not in patterns:
            patterns[mask16] = len(patterns)
    if len(patterns) > 8:
        return None
    v_hi = [0] * 16
    v_lo = [0] * 16
    for hi in range(16):
        m = row_pat[hi]
        if m != 0:
            bit = 1 << patterns[m]
            v_hi[hi] = bit
    for m, idx in patterns.items():
        bit = 1 << idx
        for lo in range(16):
            if (m >> lo) & 1:
                v_lo[lo] |= bit
    # Exhaustive 256-byte verification
    for b in range(256):
        pred = (v_lo[b & 0xF] & v_hi[b >> 4]) != 0
        actual = lut[b] != INVALID_CODE
        if pred != actual:
            return None
    return _ValidationDecomp(v_lo=tuple(v_lo), v_hi=tuple(v_hi))


def _detect_direct_pext_mask(spec: BitPackSpec) -> Optional[int]:
    """Detect if `lut[b]` extracts `k` bits of `b` in ascending bit order (for direct `PEXT`).

    Checks ALL `C(8, k)` bit-subsets (at most 70 subsets!) across ALL 256 bytes.
    If `lut[b] == pext8(b, mask8)` for all `b in 0..255` (and not `has_validation`),
    returns the 8-bit `mask8` so 8 input bytes can be packed by ONE `PEXT` instruction!
    """
    if spec.has_validation:
        return None
    k = spec.k
    # Enumerate all 8-bit masks with popcount == k
    for m8 in range(1, 256):
        if bin(m8).count("1") != k:
            continue
        bit_positions = [i for i in range(8) if (m8 >> i) & 1]
        ok = True
        for b in range(256):
            val = 0
            for out_pos, src_pos in enumerate(bit_positions):
                if (b >> src_pos) & 1:
                    val |= 1 << out_pos
            if val != spec.lut[b]:
                ok = False
                break
        if ok:
            return m8
    return None


def _decompose_nibble_separable(
    lut: Sequence[int], valid_bytes: Sequence[int], mode: str
) -> Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    """Find 16-byte tables `(t_lo, t_hi)` such that `lut[b] == (t_lo[lo] OP t_hi[hi]) & 0xFF`
    for all `b in valid_bytes`, where `OP` is `"add"` or `"xor"`.

    Solved via BFS over connected components of the `(hi, lo)` bipartite graph
    and exhaustively verified on every `b in valid_bytes`.
    """
    adj_hi: Dict[int, List[Tuple[int, int]]] = {}
    adj_lo: Dict[int, List[Tuple[int, int]]] = {}
    for b in valid_bytes:
        hi, lo = b >> 4, b & 0xF
        v = int(lut[b]) & 0xFF
        adj_hi.setdefault(hi, []).append((lo, v))
        adj_lo.setdefault(lo, []).append((hi, v))
    t_hi: List[Optional[int]] = [None] * 16
    t_lo: List[Optional[int]] = [None] * 16

    for start_hi in sorted(adj_hi.keys()):
        if t_hi[start_hi] is not None:
            continue
        t_hi[start_hi] = 0
        queue: List[Tuple[str, int]] = [("hi", start_hi)]
        while queue:
            kind, idx = queue.pop(0)
            if kind == "hi":
                hv = t_hi[idx]
                assert hv is not None
                for lo, target in adj_hi.get(idx, ()):
                    want = (target ^ hv) if mode == "xor" else ((target - hv) & 0xFF)
                    if t_lo[lo] is None:
                        t_lo[lo] = want
                        queue.append(("lo", lo))
                    elif t_lo[lo] != want:
                        return None
            else:
                lv = t_lo[idx]
                assert lv is not None
                for hi, target in adj_lo.get(idx, ()):
                    want = (target ^ lv) if mode == "xor" else ((target - lv) & 0xFF)
                    if t_hi[hi] is None:
                        t_hi[hi] = want
                        queue.append(("hi", hi))
                    elif t_hi[hi] != want:
                        return None

    res_lo = tuple(0 if v is None else v for v in t_lo)
    res_hi = tuple(0 if v is None else v for v in t_hi)
    # Exhaustive verification on all valid bytes
    for b in valid_bytes:
        hi, lo = b >> 4, b & 0xF
        got = (res_lo[lo] ^ res_hi[hi]) if mode == "xor" else ((res_lo[lo] + res_hi[hi]) & 0xFF)
        if got != (int(lut[b]) & 0xFF):
            return None
    return (res_lo, res_hi)


# ===========================================================================
# Family A Synthesizer: General k-bit-per-byte Bit-Packing
# ===========================================================================


def _emit_scalar_bitpack_tail(
    asm: List[str],
    spec: BitPackSpec,
    *,
    has_vzeroupper: bool,
    table_label: str,
) -> None:
    """Emit exact byte-by-byte scalar tail for Family A (`BitPackSpec`).

    Register contract on entry to `.Lscalar`:
      rdi = dst_base, rsi = src_base, rdx = n_groups, rcx = current group index `g`
      r10 = &lut256 (loaded via lea r10, [rip + table_label])
    Returns `rax` = `first_bad_group` (or `n_groups` if all valid).
    """
    g = spec.group_size
    asm.append(".Lscalar:")
    asm.append("    cmp rcx, rdx")
    asm.append("    jae .Ldone")
    asm.append(f"    lea r10, [rip + {table_label}]")
    asm.append(".Lscalar_loop:")
    # Compute src offset = rcx * g
    if g == 2:
        asm.append("    lea r8, [rsi + rcx*2]")
    elif g == 4:
        asm.append("    lea r8, [rsi + rcx*4]")
    else:  # g == 8
        asm.append("    lea r8, [rsi + rcx*8]")
    asm.append("    xor r9d, r9d")
    for m in range(g):
        shift = (spec.k * m) if spec.bit_order == "lsb" else (8 - spec.k * (m + 1))
        asm.append(f"    movzx eax, byte ptr [r8 + {m}]")
        asm.append("    movzx eax, byte ptr [r10 + rax]")
        if spec.has_validation:
            asm.append(f"    cmp eax, {INVALID_CODE}")
            asm.append("    je .Ldone")
        if shift > 0:
            asm.append(f"    shl eax, {shift}")
        asm.append("    or r9d, eax")
    asm.append("    mov byte ptr [rdi + rcx], r9b")
    asm.append("    inc rcx")
    asm.append("    cmp rcx, rdx")
    asm.append("    jb .Lscalar_loop")
    asm.append(".Ldone:")
    asm.append("    mov rax, rcx")
    if has_vzeroupper:
        asm.append("    vzeroupper")
    asm.append("    ret")


def synth_bitpack(spec: BitPackSpec) -> BitKernel:
    """Synthesize x86-64 machine code for Family A (`BitPackSpec`).

    Automatically selects the fastest mathematically exact x86-64 strategy:
      1. `bmi2_direct_pext`: `k in {2, 4}`, LSB, no validation, direct bit-field ->
         4x unrolled `BMI2 PEXT` (`32 input bytes -> 8 or 16 output bytes` with zero YMM!).
      2. `avx2_gfni_pack` / `avx2_nibble_pack` / `avx2_rowblend_pack`:
         32 input bytes per vector iteration:
         - Map 32 bytes -> k-bit codes via `VGF2P8AFFINEQB` (GFNI) or `VPSHUFB` nibble
           decomposition (`t_lo[lo] +/^ t_hi[hi]`) or active-row `VPSHUFB` blend.
         - Optional validation via exact bipartite `(v_lo[lo] & v_hi[hi]) == 0` ->
           `vpcmpeqb` + `vpmovmskb` + `test/jnz .Lscalar` (exact prefix preservation!).
         - Pack 32 mapped bytes:
             * `k=1`: `vpshufb` (if MSB) + `vpsllw 7` + `vpmovmskb` -> `mov [dst], eax` (4B)
             * `k=2`: `vpmaddubsw` + `vpmaddwd` + `vpshufb` + `vpermd` -> `vmovq [dst], xmm0` (8B)
                      (or `BMI2 PEXT` with `0x0303030303030303` when `use_bmi2` & LSB!)
             * `k=4`: `vpmaddubsw` + `vpackuswb` + `vpermq 0xD8` -> `vmovdqu [dst], xmm0` (16B)
      3. `bmi2_lut_pext` (universal fallback for arbitrary random 256-entry LUTs):
         8-way LUT load into 64-bit register + `BMI2 PEXT` (if `use_bmi2` & LSB) or scalar!
    """
    g = spec.group_size
    groups_per_vec = 32 // g  # k=1 -> 4, k=2 -> 8, k=4 -> 16
    valid_bytes = [b for b in range(256) if (not spec.has_validation or spec.lut[b] != INVALID_CODE)]

    # --- Strategy 1: Direct BMI2 PEXT (zero vector map needed!) ---
    direct_m8 = _detect_direct_pext_mask(spec)
    if (
        direct_m8 is not None
        and spec.use_bmi2
        and spec.bit_order == "lsb"
        and spec.k in (2, 4)
        and not spec.has_validation
    ):
        # 8 input bytes -> 2 output bytes (k=2) or 4 output bytes (k=4) per PEXT!
        mask64 = sum(direct_m8 << (8 * i) for i in range(8))
        out_per_pext = 8 // g  # k=2 -> 2B, k=4 -> 4B
        groups_per_iter = 4 * out_per_pext  # 32 input bytes -> 8 (k=2) or 16 (k=4) groups
        asm = [
            "    xor ecx, ecx",
            f"    mov r11, 0x{mask64:016x}",
            f"    cmp rdx, {groups_per_iter}",
            "    jb .Lscalar",
            f"    lea r9, [rdx - {groups_per_iter}]",
            ".Lvec_loop:",
        ]
        if g == 4:
            asm.append("    lea r8, [rsi + rcx*4]")
        else:
            asm.append("    lea r8, [rsi + rcx*2]")
        for lane in range(4):
            asm.append(f"    mov rax, qword ptr [r8 + {lane * 8}]")
            asm.append("    pext rax, rax, r11")
            if out_per_pext == 2:
                asm.append(f"    mov word ptr [rdi + rcx + {lane * 2}], ax")
            else:
                asm.append(f"    mov dword ptr [rdi + rcx + {lane * 4}], eax")
        asm.extend(
            [
                f"    add rcx, {groups_per_iter}",
                "    cmp rcx, r9",
                "    jbe .Lvec_loop",
            ]
        )
        _emit_scalar_bitpack_tail(asm, spec, has_vzeroupper=False, table_label=".Llut256")
        asm.extend(
            [
                "__pare_exec_end:",
                ".p2align 5",
                ".Llut256:",
                _fmt_bytes(spec.lut),
            ]
        )
        code, exec_end = _assemble_self_contained(spec.symbol, asm)
        return BitKernel(
            symbol=spec.symbol,
            family="bitpack",
            strategy="bmi2_direct_pext",
            spec=spec,
            code_bytes=code,
            code_sha256=sha256(code).hexdigest(),
            required_features=("bmi2",),
            asm_text="\n".join(asm),
            metadata={
                "code_exec_end": exec_end,
                "pext_mask": mask64,
                "direct_m8": direct_m8,
            },
        )

    # --- Determine byte-mapping + validation strategy for 32-byte AVX2 vector loop ---
    val_decomp: Optional[_ValidationDecomp] = None
    if spec.has_validation:
        val_decomp = _decompose_validation(spec.lut)

    gf2_map = gf2_affine_on_subset(spec.lut, valid_bytes) if spec.use_gfni else None
    nibble_xor = _decompose_nibble_separable(spec.lut, valid_bytes, "xor")
    nibble_add = _decompose_nibble_separable(spec.lut, valid_bytes, "add") if nibble_xor is None else None

    # Check if we can do active-row vpshufb (<= 4 distinct non-zero high-nibble rows)
    active_rows = sorted({b >> 4 for b in valid_bytes if spec.lut[b] != 0})

    can_vec_validate = (not spec.has_validation) or (val_decomp is not None)
    map_kind: Optional[str] = None
    if can_vec_validate:
        if direct_m8 is not None and bin(direct_m8).count("1") == spec.k:
            # Check contiguous shift+mask `(b >> s) & ((1<<k)-1)`
            low_bit = (direct_m8 & -direct_m8).bit_length() - 1
            if direct_m8 == (((1 << spec.k) - 1) << low_bit):
                map_kind = "shift_mask"
        if map_kind is None and gf2_map is not None:
            map_kind = "gfni_affine"
        if map_kind is None and nibble_xor is not None:
            map_kind = "nibble_xor"
        if map_kind is None and nibble_add is not None:
            map_kind = "nibble_add"
        if map_kind is None and len(active_rows) <= 4:
            map_kind = "row_blend"

    # --- Universal fallback if LUT is completely random (no compact AVX2 decomposition) ---
    if map_kind is None:
        # Use unrolled 8-byte LUT lookup + BMI2 PEXT (when k in {2,4}, LSB, !has_validation, use_bmi2)
        # or clean scalar loop (always 100% sound for every possible 256-entry LUT!).
        if spec.use_bmi2 and spec.bit_order == "lsb" and spec.k in (2, 4) and not spec.has_validation:
            pext_mask = 0x0303030303030303 if spec.k == 2 else 0x0F0F0F0F0F0F0F0F
            out_per_pext = 8 // g
            asm = [
                "    xor ecx, ecx",
                f"    mov r11, 0x{pext_mask:016x}",
                "    lea r10, [rip + .Llut256]",
                f"    cmp rdx, {out_per_pext}",
                "    jb .Lscalar",
                f"    lea r9, [rdx - {out_per_pext}]",
                ".Lvec_loop:",
                f"    lea r8, [rsi + rcx*{g}]",
                "    xor eax, eax",
            ]
            # Load 8 bytes through LUT into r8 -> pack into rax, then PEXT
            for m in range(7, -1, -1):
                asm.append("    shl rax, 8")
                asm.append(f"    movzx r8d, byte ptr [rsi + rcx*{g} + {m}]")
                asm.append("    movzx r8d, byte ptr [r10 + r8]")
                asm.append("    or rax, r8")
            asm.append("    pext rax, rax, r11")
            if out_per_pext == 2:
                asm.append("    mov word ptr [rdi + rcx], ax")
            else:
                asm.append("    mov dword ptr [rdi + rcx], eax")
            asm.extend(
                [
                    f"    add rcx, {out_per_pext}",
                    "    cmp rcx, r9",
                    "    jbe .Lvec_loop",
                ]
            )
            _emit_scalar_bitpack_tail(asm, spec, has_vzeroupper=False, table_label=".Llut256")
            asm.extend(
                [
                    "__pare_exec_end:",
                    ".p2align 5",
                    ".Llut256:",
                    _fmt_bytes(spec.lut),
                ]
            )
            code, exec_end = _assemble_self_contained(spec.symbol, asm)
            return BitKernel(
                symbol=spec.symbol,
                family="bitpack",
                strategy="bmi2_lut_pext",
                spec=spec,
                code_bytes=code,
                code_sha256=sha256(code).hexdigest(),
                required_features=("bmi2",),
                asm_text="\n".join(asm),
                metadata={"code_exec_end": exec_end, "pext_mask": pext_mask},
            )
        # Pure scalar LUT fallback
        asm = ["    xor ecx, ecx"]
        _emit_scalar_bitpack_tail(asm, spec, has_vzeroupper=False, table_label=".Llut256")
        asm.extend(["__pare_exec_end:", ".p2align 5", ".Llut256:", _fmt_bytes(spec.lut)])
        code, exec_end = _assemble_self_contained(spec.symbol, asm)
        return BitKernel(
            symbol=spec.symbol,
            family="bitpack",
            strategy="scalar_lut",
            spec=spec,
            code_bytes=code,
            code_sha256=sha256(code).hexdigest(),
            required_features=(),
            asm_text="\n".join(asm),
            metadata={"code_exec_end": exec_end},
        )

    # --- Strategy 2: Full 32-Byte AVX2 (+ optional GFNI / BMI2) Vectorized Bit-Packing ---
    features: List[str] = ["avx2"]
    const_pool: List[Tuple[str, List[int]]] = []
    meta: Dict[str, object] = {}

    asm = [
        "    xor ecx, ecx",
        f"    cmp rdx, {groups_per_vec}",
        "    jb .Lscalar",
        f"    lea r9, [rdx - {groups_per_vec}]",
    ]

    # Preload constant YMM registers (ymm8..ymm15)
    # ymm15 = 0x0f repeated 32x (whenever nibble split or validation is used)
    need_0f = (val_decomp is not None) or (map_kind in ("nibble_xor", "nibble_add", "row_blend"))
    if need_0f:
        const_pool.append((".Lmask0f", [0x0F] * 32))
        asm.append("    vmovdqu ymm15, ymmword ptr [rip + .Lmask0f]")

    # Validation constants: ymm13 = v_lo, ymm14 = v_hi, ymm12 = zero
    if val_decomp is not None:
        const_pool.append((".Lvlo", _dup16_to_32(val_decomp.v_lo)))
        const_pool.append((".Lvhi", _dup16_to_32(val_decomp.v_hi)))
        asm.append("    vmovdqu ymm13, ymmword ptr [rip + .Lvlo]")
        asm.append("    vmovdqu ymm14, ymmword ptr [rip + .Lvhi]")
        asm.append("    vpxor ymm12, ymm12, ymm12")

    # Mapping constants (ymm8..ymm11)
    if map_kind == "shift_mask":
        assert direct_m8 is not None
        low_bit = (direct_m8 & -direct_m8).bit_length() - 1
        k_mask = (1 << spec.k) - 1
        const_pool.append((".Lkmask", [k_mask] * 32))
        asm.append("    vmovdqu ymm8, ymmword ptr [rip + .Lkmask]")
        meta["shift_bits"] = low_bit
    elif map_kind == "gfni_affine":
        assert gf2_map is not None
        mat_q, imm8 = gf2_map
        features.append("gfni")
        asm.append(f"    mov rax, 0x{mat_q:016x}")
        asm.append("    vmovq xmm8, rax")
        asm.append("    vpbroadcastq ymm8, xmm8")
        meta["gfni_matrix"] = mat_q
        meta["gfni_imm8"] = imm8
    elif map_kind in ("nibble_xor", "nibble_add"):
        pair = nibble_xor if map_kind == "nibble_xor" else nibble_add
        assert pair is not None
        t_lo, t_hi = pair
        const_pool.append((".Ltlo", _dup16_to_32(t_lo)))
        const_pool.append((".Lthi", _dup16_to_32(t_hi)))
        asm.append("    vmovdqu ymm8, ymmword ptr [rip + .Ltlo]")
        asm.append("    vmovdqu ymm9, ymmword ptr [rip + .Lthi]")
    elif map_kind == "row_blend":
        # Up to 4 active high-nibble rows: store each row's 16-byte LUT and row-id constant
        for idx, hi in enumerate(active_rows):
            row16 = [
                (0 if spec.lut[(hi << 4) | lo] == INVALID_CODE else spec.lut[(hi << 4) | lo])
                for lo in range(16)
            ]
            const_pool.append((f".Lrow{idx}", _dup16_to_32(row16)))
            const_pool.append((f".Lrid{idx}", [hi] * 32))

    # Packing constants (ymm6..ymm7)
    if spec.k == 1:
        if spec.bit_order == "msb":
            rev8 = [7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8]
            const_pool.append((".Lrev8", _dup16_to_32(rev8)))
            asm.append("    vmovdqu ymm6, ymmword ptr [rip + .Lrev8]")
    elif spec.k == 2:
        # Pair 4 bytes -> 1 byte via vpmaddubsw + vpmaddwd + vpshufb + vpermd
        m1 = [1, 4] * 16 if spec.bit_order == "lsb" else [4, 1] * 16
        # m2: 16-bit signed multipliers [1, 16] or [16, 1]
        m2_words = [1, 16] * 8 if spec.bit_order == "lsb" else [16, 1] * 8
        m2_bytes = list(struct.pack("<16h", *m2_words))
        shuf_pack4 = [0, 4, 8, 12, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80]
        permd_idx = list(struct.pack("<8I", 0, 4, 0, 0, 0, 0, 0, 0))
        const_pool.append((".Lm1", m1))
        const_pool.append((".Lm2", m2_bytes))
        const_pool.append((".Lshuf4", _dup16_to_32(shuf_pack4)))
        const_pool.append((".Lpermd", permd_idx))
        asm.append("    vmovdqu ymm6, ymmword ptr [rip + .Lm1]")
        asm.append("    vmovdqu ymm7, ymmword ptr [rip + .Lm2]")
        asm.append("    vmovdqu ymm10, ymmword ptr [rip + .Lshuf4]")
        asm.append("    vmovdqu ymm11, ymmword ptr [rip + .Lpermd]")
        meta["pmaddubsw_mul"] = 0x0401 if spec.bit_order == "lsb" else 0x0104
    elif spec.k == 4:
        m1 = [1, 16] * 16 if spec.bit_order == "lsb" else [16, 1] * 16
        const_pool.append((".Lm1", m1))
        asm.append("    vmovdqu ymm6, ymmword ptr [rip + .Lm1]")
        meta["pmaddubsw_mul"] = 0x1001 if spec.bit_order == "lsb" else 0x0110

    # --- Main 32-byte Vector Loop ---
    asm.append(".Lvec_loop:")
    asm.append(f"    lea r8, [rsi + rcx*{g}]")
    asm.append("    vmovdqu ymm0, ymmword ptr [r8]")

    # Compute nibbles if needed for validation or nibble/row mapping
    if need_0f:
        asm.append("    vpand ymm1, ymm0, ymm15")       # lo = b & 0x0f
        asm.append("    vpsrlw ymm2, ymm0, 4")
        asm.append("    vpand ymm2, ymm2, ymm15")       # hi = b >> 4

    # Optional validation check BEFORE any store!
    if val_decomp is not None:
        asm.append("    vpshufb ymm3, ymm13, ymm1")     # v_lo[lo]
        asm.append("    vpshufb ymm4, ymm14, ymm2")     # v_hi[hi]
        asm.append("    vpand ymm3, ymm3, ymm4")        # nonzero iff valid
        asm.append("    vpcmpeqb ymm3, ymm3, ymm12")    # 0xFF iff INVALID
        asm.append("    vpmovmskb eax, ymm3")
        asm.append("    test eax, eax")
        asm.append("    jnz .Lscalar")                  # branch to exact scalar prefix handler

    # Map 32 bytes -> k-bit codes in ymm0 (guaranteed in 0..(2^k - 1))
    if map_kind == "shift_mask":
        assert direct_m8 is not None
        low_bit = (direct_m8 & -direct_m8).bit_length() - 1
        if low_bit > 0:
            asm.append(f"    vpsrlw ymm0, ymm0, {low_bit}")
        asm.append("    vpand ymm0, ymm0, ymm8")
    elif map_kind == "gfni_affine":
        assert gf2_map is not None
        _, imm8 = gf2_map
        asm.append(f"    vgf2p8affineqb ymm0, ymm0, ymm8, 0x{imm8:02x}")
    elif map_kind == "nibble_xor":
        asm.append("    vpshufb ymm3, ymm8, ymm1")
        asm.append("    vpshufb ymm4, ymm9, ymm2")
        asm.append("    vpxor ymm0, ymm3, ymm4")
    elif map_kind == "nibble_add":
        asm.append("    vpshufb ymm3, ymm8, ymm1")
        asm.append("    vpshufb ymm4, ymm9, ymm2")
        asm.append("    vpaddb ymm0, ymm3, ymm4")
    elif map_kind == "row_blend":
        asm.append("    vpxor ymm0, ymm0, ymm0")
        for idx, _hi in enumerate(active_rows):
            asm.append(f"    vmovdqu ymm3, ymmword ptr [rip + .Lrow{idx}]")
            asm.append("    vpshufb ymm3, ymm3, ymm1")
            asm.append(f"    vmovdqu ymm4, ymmword ptr [rip + .Lrid{idx}]")
            asm.append("    vpcmpeqb ymm4, ymm2, ymm4")
            asm.append("    vpand ymm3, ymm3, ymm4")
            asm.append("    vpor ymm0, ymm0, ymm3")

    # Pack 32 mapped bytes in ymm0 -> groups_per_vec output bytes
    if spec.k == 1:
        if spec.bit_order == "msb":
            asm.append("    vpshufb ymm0, ymm0, ymm6")
        asm.append("    vpsllw ymm0, ymm0, 7")
        asm.append("    vpmovmskb eax, ymm0")
        asm.append("    mov dword ptr [rdi + rcx], eax")
    elif spec.k == 2:
        asm.append("    vpmaddubsw ymm0, ymm0, ymm6")
        asm.append("    vpmaddwd ymm0, ymm0, ymm7")
        asm.append("    vpshufb ymm0, ymm0, ymm10")
        asm.append("    vpermd ymm0, ymm11, ymm0")
        asm.append("    vmovq qword ptr [rdi + rcx], xmm0")
    elif spec.k == 4:
        asm.append("    vpmaddubsw ymm0, ymm0, ymm6")
        asm.append("    vpackuswb ymm0, ymm0, ymm0")
        asm.append("    vpermq ymm0, ymm0, 0xD8")
        asm.append("    vmovdqu xmmword ptr [rdi + rcx], xmm0")

    asm.extend(
        [
            f"    add rcx, {groups_per_vec}",
            "    cmp rcx, r9",
            "    jbe .Lvec_loop",
        ]
    )

    _emit_scalar_bitpack_tail(asm, spec, has_vzeroupper=True, table_label=".Llut256")

    # Constant pool
    asm.append("__pare_exec_end:")
    asm.append(".p2align 5")
    for lbl, bdata in const_pool:
        asm.append(f"{lbl}:")
        asm.append(_fmt_bytes(bdata))
    asm.append(".Llut256:")
    asm.append(_fmt_bytes(spec.lut))

    code, exec_end = _assemble_self_contained(spec.symbol, asm)
    meta["code_exec_end"] = exec_end
    meta["map_kind"] = map_kind
    return BitKernel(
        symbol=spec.symbol,
        family="bitpack",
        strategy=f"avx2_{map_kind}_k{spec.k}",
        spec=spec,
        code_bytes=code,
        code_sha256=sha256(code).hexdigest(),
        required_features=tuple(sorted(set(features))),
        asm_text="\n".join(asm),
        metadata=meta,
    )


# ===========================================================================
# Family B Synthesizer: General k-bit-per-byte Bit-Unpacking (BMI2 PDEP + AVX2)
# ===========================================================================


def _emit_scalar_bitunpack_tail(
    asm: List[str],
    spec: BitUnpackSpec,
    *,
    has_vzeroupper: bool,
) -> None:
    """Emit exact byte-by-byte scalar tail for Family B (`BitUnpackSpec`).

    Register contract on `.Lscalar`:
      rdi = dst_base, rsi = src_base, rdx = n_packed, rcx = current packed byte idx
    """
    g = spec.group_size
    mask = (1 << spec.k) - 1
    asm.append(".Lscalar:")
    asm.append("    cmp rcx, rdx")
    asm.append("    jae .Ldone")
    if not spec.is_identity_alphabet:
        asm.append("    lea r10, [rip + .Lalpha]")
    asm.append(".Lscalar_loop:")
    asm.append("    movzx r8d, byte ptr [rsi + rcx]")
    asm.append(f"    lea r9, [rdi + rcx*{g}]")
    for m in range(g):
        shift = (spec.k * m) if spec.bit_order == "lsb" else (8 - spec.k * (m + 1))
        asm.append("    mov eax, r8d")
        if shift > 0:
            asm.append(f"    shr eax, {shift}")
        asm.append(f"    and eax, {mask}")
        if not spec.is_identity_alphabet:
            asm.append("    movzx eax, byte ptr [r10 + rax]")
        asm.append(f"    mov byte ptr [r9 + {m}], al")
    asm.append("    inc rcx")
    asm.append("    cmp rcx, rdx")
    asm.append("    jb .Lscalar_loop")
    asm.append(".Ldone:")
    if has_vzeroupper:
        asm.append("    vzeroupper")
    asm.append("    ret")


def synth_bitunpack(spec: BitUnpackSpec) -> BitKernel:
    """Synthesize x86-64 machine code for Family B (`BitUnpackSpec`).

    Primary path (`use_bmi2=True`): `BMI2 PDEP` + `AVX2 VPSHUFB`
      - `k=1`: 4 packed bytes -> 4x `pdep r64, r64, 0x0101010101010101` (+ `bswap` if MSB)
               -> assemble `ymm0` -> `vpshufb` alphabet -> 32 output bytes!
      - `k=2`: 8 packed bytes -> 4x `pdep r64, r64, 0x0303030303030303`
               -> assemble `ymm0` -> `vpshufb` (rev4 if MSB) -> `vpshufb` alphabet -> 32 output bytes!
      - `k=4`: 16 packed bytes -> 4x `pdep r64, r64, 0x0F0F0F0F0F0F0F0F`
               -> assemble `ymm0` -> `vpshufb` (swap2 if MSB) -> `vpshufb` alphabet -> 32 output bytes!

    Fallback path (`use_bmi2=False`): Pure `AVX2` (`vpshufb` + shift/mask + `vpshufb` alphabet)
      - 32 output bytes per iteration using ONLY `AVX2` (zero BMI2 required!).
    """
    g = spec.group_size
    in_per_vec = 32 // g  # k=1 -> 4B, k=2 -> 8B, k=4 -> 16B
    alpha16 = list(spec.alphabet) + [0] * (16 - len(spec.alphabet))
    const_pool: List[Tuple[str, List[int]]] = []
    meta: Dict[str, object] = {}

    if spec.use_bmi2:
        pdep_mask = {
            1: 0x0101010101010101,
            2: 0x0303030303030303,
            4: 0x0F0F0F0F0F0F0F0F,
        }[spec.k]
        features = ("avx2", "bmi2")
        meta["pdep_mask"] = pdep_mask

        asm = [
            "    xor ecx, ecx",
            f"    cmp rdx, {in_per_vec}",
            "    jb .Lscalar",
            f"    lea r11, [rdx - {in_per_vec}]",
            f"    mov r10, 0x{pdep_mask:016x}",
        ]
        if not spec.is_identity_alphabet:
            const_pool.append((".Lalpha_vec", _dup16_to_32(alpha16)))
            asm.append("    vmovdqu ymm8, ymmword ptr [rip + .Lalpha_vec]")
        if spec.bit_order == "msb" and spec.k == 2:
            rev4 = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]
            const_pool.append((".Lrev", _dup16_to_32(rev4)))
            asm.append("    vmovdqu ymm9, ymmword ptr [rip + .Lrev]")
        elif spec.bit_order == "msb" and spec.k == 4:
            rev2 = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14]
            const_pool.append((".Lrev", _dup16_to_32(rev2)))
            asm.append("    vmovdqu ymm9, ymmword ptr [rip + .Lrev]")

        asm.append(".Lvec_loop:")
        # Unpack 4 x 8 output bytes into 4 GPRs via PDEP -> assemble ymm0
        # k=1: 1B per pdep, k=2: 2B per pdep, k=4: 4B per pdep
        load_sz = in_per_vec // 4
        for q_idx in range(4):
            off = q_idx * load_sz
            if load_sz == 1:
                asm.append(f"    movzx eax, byte ptr [rsi + rcx + {off}]")
            elif load_sz == 2:
                asm.append(f"    movzx eax, word ptr [rsi + rcx + {off}]")
            else:
                asm.append(f"    mov eax, dword ptr [rsi + rcx + {off}]")
            asm.append("    pdep rax, rax, r10")
            if spec.bit_order == "msb" and spec.k == 1:
                asm.append("    bswap rax")
            if q_idx == 0:
                asm.append("    vmovq xmm0, rax")
            elif q_idx == 1:
                asm.append("    vpinsrq xmm0, xmm0, rax, 1")
            elif q_idx == 2:
                asm.append("    vmovq xmm1, rax")
            else:
                asm.append("    vpinsrq xmm1, xmm1, rax, 1")
        asm.append("    vinserti128 ymm0, ymm0, xmm1, 1")
        if spec.bit_order == "msb" and spec.k in (2, 4):
            asm.append("    vpshufb ymm0, ymm0, ymm9")
        if not spec.is_identity_alphabet:
            asm.append("    vpshufb ymm0, ymm8, ymm0")
        asm.append(f"    lea r8, [rdi + rcx*{g}]")
        asm.append("    vmovdqu ymmword ptr [r8], ymm0")
        asm.extend(
            [
                f"    add rcx, {in_per_vec}",
                "    cmp rcx, r11",
                "    jbe .Lvec_loop",
            ]
        )
        _emit_scalar_bitunpack_tail(asm, spec, has_vzeroupper=True)
        asm.append("__pare_exec_end:")
        asm.append(".p2align 5")
        for lbl, bdata in const_pool:
            asm.append(f"{lbl}:")
            asm.append(_fmt_bytes(bdata))
        if not spec.is_identity_alphabet:
            asm.append(".Lalpha:")
            asm.append(_fmt_bytes(alpha16))
        code, exec_end = _assemble_self_contained(spec.symbol, asm)
        meta["code_exec_end"] = exec_end
        return BitKernel(
            symbol=spec.symbol,
            family="bitunpack",
            strategy=f"bmi2_pdep_avx2_k{spec.k}",
            spec=spec,
            code_bytes=code,
            code_sha256=sha256(code).hexdigest(),
            required_features=features,
            asm_text="\n".join(asm),
            metadata=meta,
        )

    # --- Pure AVX2 Fallback (no BMI2 required!) ---
    features = ("avx2",)
    asm = [
        "    xor ecx, ecx",
        f"    cmp rdx, {in_per_vec}",
        "    jb .Lscalar",
        f"    lea r11, [rdx - {in_per_vec}]",
    ]
    if not spec.is_identity_alphabet:
        const_pool.append((".Lalpha_vec", _dup16_to_32(alpha16)))
        asm.append("    vmovdqu ymm8, ymmword ptr [rip + .Lalpha_vec]")

    if spec.k == 1:
        # 4 input bytes -> replicate each byte 8x into 32 bytes, mask bit positions, compare != 0 -> 0/1
        # Lane 0 (bytes 0..15): bytes 0 (8x), 1 (8x); Lane 1 (bytes 16..31): bytes 2 (8x), 3 (8x)
        dup_shuf = ([0] * 8 + [1] * 8) + ([2] * 8 + [3] * 8)
        bits = [1 << m for m in range(8)] if spec.bit_order == "lsb" else [1 << (7 - m) for m in range(8)]
        const_pool.append((".Ldup", dup_shuf))
        const_pool.append((".Lbitmask", bits * 4))
        const_pool.append((".Lone", [1] * 32))
        asm.append("    vmovdqu ymm6, ymmword ptr [rip + .Ldup]")
        asm.append("    vmovdqu ymm7, ymmword ptr [rip + .Lbitmask]")
        asm.append("    vmovdqu ymm9, ymmword ptr [rip + .Lone]")
        asm.append(".Lvec_loop:")
        asm.append("    vpbroadcastd ymm0, dword ptr [rsi + rcx]")
        asm.append("    vpshufb ymm0, ymm0, ymm6")
        asm.append("    vpand ymm0, ymm0, ymm7")
        asm.append("    vpcmpeqb ymm0, ymm0, ymm7")
        asm.append("    vpand ymm0, ymm0, ymm9")
    elif spec.k == 2:
        # 8 input bytes -> 32 output bytes: split low/high 4B into lanes, replicate 4x, shift/mask via 4-way vpand/vpsrlw
        dup0 = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
        dup1 = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7]
        const_pool.append((".Ldup", dup0 + dup1))
        const_pool.append((".Lmask03", [0x03] * 32))
        # Use shift-amount per-position extraction via 4 masks + shifts, then OR
        shifts = [0, 2, 4, 6] if spec.bit_order == "lsb" else [6, 4, 2, 0]
        for slot in range(4):
            sel = [0xFF if (i % 4 == slot) else 0x00 for i in range(32)]
            const_pool.append((f".Lsel{slot}", sel))
        asm.append("    vmovdqu ymm6, ymmword ptr [rip + .Ldup]")
        asm.append("    vmovdqu ymm7, ymmword ptr [rip + .Lmask03]")
        asm.append("    vmovdqu ymm10, ymmword ptr [rip + .Lsel0]")
        asm.append("    vmovdqu ymm11, ymmword ptr [rip + .Lsel1]")
        asm.append("    vmovdqu ymm12, ymmword ptr [rip + .Lsel2]")
        asm.append("    vmovdqu ymm13, ymmword ptr [rip + .Lsel3]")
        asm.append(".Lvec_loop:")
        asm.append("    vpbroadcastq ymm1, qword ptr [rsi + rcx]")
        asm.append("    vpshufb ymm1, ymm1, ymm6")
        asm.append("    vpxor ymm0, ymm0, ymm0")
        for slot, sh in enumerate(shifts):
            if sh == 0:
                asm.append("    vpand ymm2, ymm1, ymm7")
            else:
                asm.append(f"    vpsrlw ymm2, ymm1, {sh}")
                asm.append("    vpand ymm2, ymm2, ymm7")
            asm.append(f"    vpand ymm2, ymm2, ymm{10 + slot}")
            asm.append("    vpor ymm0, ymm0, ymm2")
    else:  # k == 4
        # 16 input bytes -> 32 output bytes: vpmovzxbw/vinserti128 + low/high nibbles + vpunpcklbw/hbw
        const_pool.append((".Lmask0f", [0x0F] * 32))
        asm.append("    vmovdqu ymm7, ymmword ptr [rip + .Lmask0f]")
        asm.append(".Lvec_loop:")
        # Load 16 bytes into xmm1; put bytes 0..7 in lane 0, bytes 8..15 in lane 1 via vpermq!
        asm.append("    vmovdqu xmm1, xmmword ptr [rsi + rcx]")
        asm.append("    vpermq ymm1, ymm1, 0x50")  # lane0: q0,q0 -> wait: 0x50 = [0,0,1,1] so low 8B of lane0 = q0, low 8B of lane1 = q1!
        asm.append("    vpand ymm2, ymm1, ymm7")   # lo nibbles
        asm.append("    vpsrlw ymm3, ymm1, 4")
        asm.append("    vpand ymm3, ymm3, ymm7")   # hi nibbles
        if spec.bit_order == "lsb":
            # interleave (lo, hi) from low 8 bytes of each 128-bit lane!
            asm.append("    vpunpcklbw ymm0, ymm2, ymm3")
        else:
            # interleave (hi, lo) from low 8 bytes of each 128-bit lane!
            asm.append("    vpunpcklbw ymm0, ymm3, ymm2")

    if not spec.is_identity_alphabet:
        asm.append("    vpshufb ymm0, ymm8, ymm0")
    asm.append(f"    lea r8, [rdi + rcx*{g}]")
    asm.append("    vmovdqu ymmword ptr [r8], ymm0")
    asm.extend(
        [
            f"    add rcx, {in_per_vec}",
            "    cmp rcx, r11",
            "    jbe .Lvec_loop",
        ]
    )
    _emit_scalar_bitunpack_tail(asm, spec, has_vzeroupper=True)
    asm.append("__pare_exec_end:")
    asm.append(".p2align 5")
    for lbl, bdata in const_pool:
        asm.append(f"{lbl}:")
        asm.append(_fmt_bytes(bdata))
    if not spec.is_identity_alphabet:
        asm.append(".Lalpha:")
        asm.append(_fmt_bytes(alpha16))
    code, exec_end = _assemble_self_contained(spec.symbol, asm)
    meta["code_exec_end"] = exec_end
    return BitKernel(
        symbol=spec.symbol,
        family="bitunpack",
        strategy=f"avx2_pure_k{spec.k}",
        spec=spec,
        code_bytes=code,
        code_sha256=sha256(code).hexdigest(),
        required_features=features,
        asm_text="\n".join(asm),
        metadata=meta,
    )


# ===========================================================================
# Family C Synthesizer: General GF(2) Byte-Bit Permutation + Optional Reversal
# ===========================================================================


def synth_bitperm(spec: BitPermSpec) -> BitKernel:
    """Synthesize x86-64 machine code for Family C (`BitPermSpec`).

    Primary (`use_gfni=True`):  `GFNI VGF2P8AFFINEQB` + `AVX2` (32 bytes/iter!)
      - If `reverse_bytes=True`: `vpshufb` (rev16) + `vperm2i128 0x01` + `vgf2p8affineqb`!
      - Scalar tail uses XMM `vgf2p8affineqb` (zero 256B table needed!).
    Fallback (`use_gfni=False`): Pure `AVX2` nibble-split `VPSHUFB` (32 bytes/iter!)
      - Decomposes `A*x ^ c = (A*(x & 0xF) ^ c) ^ (A*(x & 0xF0))` into two 16-byte tables!
    """
    const_pool: List[Tuple[str, List[int]]] = []
    meta: Dict[str, object] = {
        "gfni_matrix": spec.matrix_qword,
        "gfni_imm8": spec.imm8,
        "reverse_bytes": spec.reverse_bytes,
    }
    rev16 = list(range(15, -1, -1))

    if spec.use_gfni:
        features: Tuple[str, ...] = ("avx2", "gfni")
        asm = [
            "    xor ecx, ecx",
            f"    mov rax, 0x{spec.matrix_qword:016x}",
            "    vmovq xmm8, rax",
            "    vpbroadcastq ymm8, xmm8",
        ]
        if spec.reverse_bytes:
            const_pool.append((".Lrev16", _dup16_to_32(rev16)))
            asm.append("    vmovdqu ymm9, ymmword ptr [rip + .Lrev16]")

        # 2x unrolled 64-byte GFNI main loop (saturates L1 store bandwidth!)
        asm.extend([
            "    cmp rdx, 64",
            "    jb .Lvec32_check",
            "    lea r9, [rdx - 64]",
            ".Lvec64_loop:",
        ])
        if spec.reverse_bytes:
            asm.extend([
                "    mov r8, rdx",
                "    sub r8, rcx",
                "    vmovdqu ymm0, ymmword ptr [rsi + r8 - 32]",
                "    vmovdqu ymm1, ymmword ptr [rsi + r8 - 64]",
                "    vpshufb ymm0, ymm0, ymm9",
                "    vpshufb ymm1, ymm1, ymm9",
                "    vperm2i128 ymm0, ymm0, ymm0, 0x01",
                "    vperm2i128 ymm1, ymm1, ymm1, 0x01",
                f"    vgf2p8affineqb ymm0, ymm0, ymm8, 0x{spec.imm8:02x}",
                f"    vgf2p8affineqb ymm1, ymm1, ymm8, 0x{spec.imm8:02x}",
                "    vmovdqu ymmword ptr [rdi + rcx], ymm0",
                "    vmovdqu ymmword ptr [rdi + rcx + 32], ymm1",
            ])
        else:
            asm.extend([
                "    vmovdqu ymm0, ymmword ptr [rsi + rcx]",
                "    vmovdqu ymm1, ymmword ptr [rsi + rcx + 32]",
                f"    vgf2p8affineqb ymm0, ymm0, ymm8, 0x{spec.imm8:02x}",
                f"    vgf2p8affineqb ymm1, ymm1, ymm8, 0x{spec.imm8:02x}",
                "    vmovdqu ymmword ptr [rdi + rcx], ymm0",
                "    vmovdqu ymmword ptr [rdi + rcx + 32], ymm1",
            ])
        asm.extend([
            "    add rcx, 64",
            "    cmp rcx, r9",
            "    jbe .Lvec64_loop",
            ".Lvec32_check:",
            "    lea r9, [rcx + 32]",
            "    cmp r9, rdx",
            "    ja .Lscalar",
        ])
        if spec.reverse_bytes:
            asm.extend([
                "    mov r8, rdx",
                "    sub r8, rcx",
                "    vmovdqu ymm0, ymmword ptr [rsi + r8 - 32]",
                "    vpshufb ymm0, ymm0, ymm9",
                "    vperm2i128 ymm0, ymm0, ymm0, 0x01",
            ])
        else:
            asm.append("    vmovdqu ymm0, ymmword ptr [rsi + rcx]")
        asm.extend([
            f"    vgf2p8affineqb ymm0, ymm0, ymm8, 0x{spec.imm8:02x}",
            "    vmovdqu ymmword ptr [rdi + rcx], ymm0",
            "    add rcx, 32",
            ".Lscalar:",
            "    cmp rcx, rdx",
            "    jae .Ldone",
            ".Lscalar_loop:",
        ])
        if spec.reverse_bytes:
            asm.append("    mov r8, rdx")
            asm.append("    sub r8, rcx")
            asm.append("    movzx eax, byte ptr [rsi + r8 - 1]")
        else:
            asm.append("    movzx eax, byte ptr [rsi + rcx]")
        asm.append("    vmovd xmm0, eax")
        asm.append(f"    vgf2p8affineqb xmm0, xmm0, xmm8, 0x{spec.imm8:02x}")
        asm.append("    vmovd eax, xmm0")
        asm.append("    mov byte ptr [rdi + rcx], al")
        asm.extend(
            [
                "    inc rcx",
                "    cmp rcx, rdx",
                "    jb .Lscalar_loop",
                ".Ldone:",
                "    vzeroupper",
                "    ret",
            ]
        )
        asm.append("__pare_exec_end:")
        if const_pool:
            asm.append(".p2align 5")
            for lbl, bdata in const_pool:
                asm.append(f"{lbl}:")
                asm.append(_fmt_bytes(bdata))
        code, exec_end = _assemble_self_contained(spec.symbol, asm)
        meta["code_exec_end"] = exec_end
        return BitKernel(
            symbol=spec.symbol,
            family="bitperm",
            strategy="gfni_affine_avx2",
            spec=spec,
            code_bytes=code,
            code_sha256=sha256(code).hexdigest(),
            required_features=features,
            asm_text="\n".join(asm),
            metadata=meta,
        )

    # --- Pure AVX2 Fallback: Nibble-split `VPSHUFB` (100% general for ANY 8x8 GF(2) affine map!) ---
    features = ("avx2",)
    t_lo = [gf2_affine_apply(spec.matrix_qword, spec.imm8, n) for n in range(16)]
    t_hi = [gf2_affine_apply(spec.matrix_qword, 0, n << 4) for n in range(16)]
    const_pool.append((".Ltlo", _dup16_to_32(t_lo)))
    const_pool.append((".Lthi", _dup16_to_32(t_hi)))
    const_pool.append((".Lmask0f", [0x0F] * 32))
    if spec.reverse_bytes:
        const_pool.append((".Lrev16", _dup16_to_32(rev16)))

    asm = [
        "    xor ecx, ecx",
        "    cmp rdx, 32",
        "    jb .Lscalar",
        "    lea r9, [rdx - 32]",
        "    vmovdqu ymm8, ymmword ptr [rip + .Ltlo]",
        "    vmovdqu ymm10, ymmword ptr [rip + .Lthi]",
        "    vmovdqu ymm15, ymmword ptr [rip + .Lmask0f]",
    ]
    if spec.reverse_bytes:
        asm.append("    vmovdqu ymm9, ymmword ptr [rip + .Lrev16]")

    asm.append(".Lvec_loop:")
    if spec.reverse_bytes:
        asm.append("    mov r8, rdx")
        asm.append("    sub r8, rcx")
        asm.append("    vmovdqu ymm0, ymmword ptr [rsi + r8 - 32]")
        asm.append("    vpshufb ymm0, ymm0, ymm9")
        asm.append("    vperm2i128 ymm0, ymm0, ymm0, 0x01")
    else:
        asm.append("    vmovdqu ymm0, ymmword ptr [rsi + rcx]")
    asm.extend(
        [
            "    vpand ymm1, ymm0, ymm15",
            "    vpsrlw ymm2, ymm0, 4",
            "    vpand ymm2, ymm2, ymm15",
            "    vpshufb ymm1, ymm8, ymm1",
            "    vpshufb ymm2, ymm10, ymm2",
            "    vpxor ymm0, ymm1, ymm2",
            "    vmovdqu ymmword ptr [rdi + rcx], ymm0",
            "    add rcx, 32",
            "    cmp rcx, r9",
            "    jbe .Lvec_loop",
            ".Lscalar:",
            "    cmp rcx, rdx",
            "    jae .Ldone",
            "    lea r10, [rip + .Ltlo]",
            "    lea r11, [rip + .Lthi]",
            ".Lscalar_loop:",
        ]
    )
    if spec.reverse_bytes:
        asm.append("    mov r8, rdx")
        asm.append("    sub r8, rcx")
        asm.append("    movzx eax, byte ptr [rsi + r8 - 1]")
    else:
        asm.append("    movzx eax, byte ptr [rsi + rcx]")
    asm.extend(
        [
            "    mov r8d, eax",
            "    and eax, 0x0f",
            "    shr r8d, 4",
            "    movzx eax, byte ptr [r10 + rax]",
            "    xor al, byte ptr [r11 + r8]",
            "    mov byte ptr [rdi + rcx], al",
            "    inc rcx",
            "    cmp rcx, rdx",
            "    jb .Lscalar_loop",
            ".Ldone:",
            "    vzeroupper",
            "    ret",
            "__pare_exec_end:",
            ".p2align 5",
        ]
    )
    for lbl, bdata in const_pool:
        asm.append(f"{lbl}:")
        asm.append(_fmt_bytes(bdata))

    code, exec_end = _assemble_self_contained(spec.symbol, asm)
    meta["code_exec_end"] = exec_end
    return BitKernel(
        symbol=spec.symbol,
        family="bitperm",
        strategy="avx2_nibble_vpshufb",
        spec=spec,
        code_bytes=code,
        code_sha256=sha256(code).hexdigest(),
        required_features=features,
        asm_text="\n".join(asm),
        metadata=meta,
    )


def synth_kernel(spec: BitSpec) -> BitKernel:
    """Dispatch synthesis by canonical spec type."""
    if isinstance(spec, BitPackSpec):
        return synth_bitpack(spec)
    if isinstance(spec, BitUnpackSpec):
        return synth_bitunpack(spec)
    if isinstance(spec, BitPermSpec):
        return synth_bitperm(spec)
    raise TypeError(f"unsupported BitSpec: {spec!r}")
