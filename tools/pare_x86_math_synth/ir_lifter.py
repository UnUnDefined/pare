"""General zero-hardcoding LLVM-23 IR lifters for wide-math, CRC/GF(2), and integer dot loops.

ZERO crate names, ZERO function names, and ZERO hardcoded CRC polynomials anywhere!
Extracts polynomials, bit-orders, limb widths, out-of-place vs in-place structure,
and integer operand widths/signedness purely symbolically from arbitrary LLVM-23 IR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .gf2_math import (
    build_crc32_table,
    build_crc64_table,
    crc32_normal_reference,
    crc32_reflected_reference,
)


REQUIRED_FEATURES: Dict[str, Tuple[str, ...]] = {
    "adx_sub_borrow_u64": (),
    "adx_sub_borrow_u32": (),
    "adx_add_carry_u64": ("adx",),
    "adx_add_carry_u32": ("adx",),
    "adx_add_carry_3slice_u64": ("adx",),
    "adx_add_carry_3slice_u32": ("adx",),
    "adx_sub_borrow_3slice_u64": (),
    "adx_sub_borrow_3slice_u32": (),
    "adx_mul_acc_u64": ("bmi2", "adx"),
    "adx_mul_acc_u32": ("bmi2", "adx"),
    "comba_2x_mul_acc_u64": ("bmi2", "adx"),
    "pclmul_crc32_reflected": ("sse4.1", "pclmulqdq"),
    "vpclmul_crc32_reflected": ("avx2", "vpclmulqdq"),
    "pclmul_crc32_normal": ("ssse3", "sse4.1", "pclmulqdq"),
    "vpclmul_crc32_normal": ("avx2", "vpclmulqdq"),
    "pclmul_crc64_reflected": ("sse4.1", "pclmulqdq"),
    "avx2_dot_i16_i32": ("avx2",),
    "avx2_dot_i8_i8_i32": ("avx2",),
    "avx2_dot_u8_i8_i32": ("avx2",),
    "avx2_dot_i8_u8_i32": ("avx2",),
    "avx2_dot_u8_u8_i32": ("avx2",),
}


def check_required_features(
    required: Iterable[str], available: Optional[Iterable[str]]
) -> bool:
    """Return True iff every required ISA extension is present in `available`."""
    if available is None:
        return True
    avail = {f.lower().strip() for f in available}
    return all(r.lower() in avail for r in required)


@dataclass(frozen=True)
class ExtractedCrcTable:
    """A symbolically discovered and algebraically verified GF(2) CRC table global."""

    global_symbol: str
    bits: int           # 16, 32, or 64
    reflected: bool     # True = LSB-first reflected, False = MSB-first normal
    poly: int           # Exact extracted generator polynomial (unsigned `bits`-bit)
    slice_by: int       # 1 for standard 256-entry table, 4/8/16 for slice-by-N
    table_entries: Tuple[int, ...]  # Verified 256-entry base table T0[0..255]


@dataclass
class DetectedMathLoop:
    """A structurally discovered wide-math, CRC/GF(2), or integer dot loop from LLVM IR."""

    family: str
    location: str
    required_features: Tuple[str, ...]
    unroll_detected: int = 1
    metadata: Dict[str, object] = field(default_factory=dict)


# ===========================================================================
# LLVM IR Constant Parsing Helpers
# ===========================================================================

def parse_llvm_cstr(escaped: str) -> bytes:
    """Decode an LLVM IR `c"..."` byte literal (handling `\\\\` and `\\XX` escapes)."""
    out = bytearray()
    i = 0
    n = len(escaped)
    while i < n:
        ch = escaped[i]
        if ch == "\\" and i + 1 < n:
            nxt = escaped[i + 1]
            if nxt == "\\":
                out.append(0x5C)
                i += 2
                continue
            if i + 2 < n:
                try:
                    out.append(int(escaped[i + 1 : i + 3], 16))
                    i += 3
                    continue
                except ValueError:
                    pass
        out.append(ord(ch))
        i += 1
    return bytes(out)


def verify_crc_table_entries(
    entries: Sequence[int], bits: int
) -> Optional[Tuple[int, bool]]:
    """Symbolically extract generator polynomial from a 256-entry table and verify ALL 256 entries.

    Returns `(poly, reflected)` if and only if ALL 256 entries satisfy the exact
    8-step GF(2) CRC recurrence with a non-zero polynomial; otherwise returns None.
    ZERO hardcoded polynomials!
    """
    if len(entries) != 256:
        return None
    mask = (1 << bits) - 1
    tbl = [int(x) & mask for x in entries]
    if tbl[0] != 0:
        return None

    # 1. Test reflected (LSB-first): T[128] = 1-bit shift of 0x80 => shifts right 7 times
    #    reaching 1, then final step shifts right 1 and XORs with poly_ref => T[128] == poly_ref!
    poly_ref = tbl[128]
    if poly_ref != 0:
        ok = True
        for i in range(256):
            c = i
            for _ in range(8):
                c = ((c >> 1) ^ poly_ref) if (c & 1) else (c >> 1)
            if (c & mask) != tbl[i]:
                ok = False
                break
        if ok:
            return poly_ref, True

    # 2. Test normal (MSB-first / big-endian): T[1] shifts 1<<(bits-8) left 7 times
    #    reaching 1<<(bits-1), then final step shifts left 1 and XORs with poly_norm => T[1] == poly_norm!
    poly_norm = tbl[1]
    msb = 1 << (bits - 1)
    shift_in = bits - 8
    if poly_norm != 0:
        ok = True
        for i in range(256):
            c = i << shift_in
            for _ in range(8):
                c = (((c << 1) ^ poly_norm) & mask) if (c & msb) else ((c << 1) & mask)
            if c != tbl[i]:
                ok = False
                break
        if ok:
            return poly_norm, False

    return None


def _count_verified_slices(
    raw: bytes, bits: int, poly: int, reflected: bool, base_tbl: Sequence[int]
) -> int:
    """Verify how many contiguous 256-entry slices satisfy the slice-by-N recurrence."""
    elem_bytes = bits // 8
    slice_bytes = 256 * elem_bytes
    total_slices = len(raw) // slice_bytes
    if total_slices <= 1:
        return 1
    fmt = "<256I" if bits == 32 else ("<256Q" if bits == 64 else "<256H")
    mask = (1 << bits) - 1
    prev = list(base_tbl)
    verified = 1
    for k in range(1, total_slices):
        cur = struct.unpack_from(fmt, raw, k * slice_bytes)
        ok = True
        for i in range(256):
            v = prev[i]
            if reflected:
                expected = ((v >> 8) ^ base_tbl[v & 0xFF]) & mask
            else:
                expected = (((v << 8) & mask) ^ base_tbl[(v >> (bits - 8)) & 0xFF]) & mask
            if cur[i] != expected:
                ok = False
                break
        if not ok:
            break
        verified += 1
        prev = list(cur)
    return verified


# Match from the definition through the *outermost* initializer. Never
# search forward for a byte array embedded in an unrelated aggregate.
_CONSTANT_DEF = (
    r"^(@[-a-zA-Z$._0-9]+)[ \t]*=[ \t]*"
    r"(?:(?:private|internal)\s+(?:dso_local\s+)?|dso_local\s+)"
    r"(?:(?:hidden|protected|default)\s+)?(?:(?:local_)?unnamed_addr\s+)?constant\s+"
)
_RE_GLOBAL_CSTR = re.compile(
    _CONSTANT_DEF + r'\[(\d+)\s+x\s+i8\]\s+c"([^"]+)"', re.M
)
_RE_GLOBAL_INT_ARR = re.compile(
    _CONSTANT_DEF + r'\[256\s+x\s+i(16|32|64)\]\s*\[([^\]]+)\]', re.M
)
_RE_GLOBAL_NESTED_INT_ARR = re.compile(
    _CONSTANT_DEF + r'\[(\d+)\s+x\s+\[256\s+x\s+i(32|64)\]\]\s*\[', re.M
)


def _typed_entries(body: str, bits: int) -> Tuple[int, ...]:
    entries = body.split(",")
    if len(entries) != 256 or not all(re.fullmatch(rf"\s*i{bits}\s+-?\d+\s*", e) for e in entries):
        return ()
    return tuple(int(e.split()[1]) & ((1 << bits) - 1) for e in entries)


def _nested_entries(text: str, match: re.Match) -> Tuple[Tuple[int, ...], ...]:
    """Consume exactly the declared slices, starting at offset zero."""
    count, bits = int(match[2]), int(match[3])
    if not 1 <= count <= 16:
        return ()
    row = re.compile(rf"\s*\[256\s+x\s+i{bits}\]\s*\[([^\]]+)\]\s*([,\]])")
    pos = match.end()
    slices = []
    for index in range(count):
        m = row.match(text, pos)
        if not m or m[2] != ("]" if index == count - 1 else ","):
            return ()
        entries = _typed_entries(m[1], bits)
        if not entries:
            return ()
        slices.append(entries)
        pos = m.end()
    return tuple(slices)


def extract_crc_tables_from_llvm_ir(ir_text: str) -> List[ExtractedCrcTable]:
    """Symbolically extract and algebraically verify all GF(2) CRC tables from LLVM IR."""
    found: List[ExtractedCrcTable] = []
    seen_syms = set()

    # 1. Raw byte-array globals `[N x i8] c"..."` (standard Rust/LLVM-23 lowering!)
    if ' x i8] c"' in ir_text:
        for m in _RE_GLOBAL_CSTR.finditer(ir_text):
            sym = m.group(1)
            sz = int(m.group(2))
            if sz < 512 or (sz % 512) != 0 or sz > 65536:
                continue
            raw = parse_llvm_cstr(m.group(3))
            if len(raw) != sz:
                continue

            # Try 32-bit base table (first 1024 bytes)
            matched = False
            if sz >= 1024 and (sz % 1024) == 0:
                t0 = struct.unpack_from("<256I", raw, 0)
                res = verify_crc_table_entries(t0, 32)
                if res is not None:
                    poly, reflected = res
                    slices = _count_verified_slices(raw, 32, poly, reflected, t0)
                    found.append(
                        ExtractedCrcTable(
                            global_symbol=sym,
                            bits=32,
                            reflected=reflected,
                            poly=poly,
                            slice_by=slices,
                            table_entries=tuple(t0),
                        )
                    )
                    seen_syms.add(sym)
                    matched = True

            # Try 64-bit base table (first 2048 bytes)
            if not matched and sz >= 2048 and (sz % 2048) == 0:
                t0 = struct.unpack_from("<256Q", raw, 0)
                res = verify_crc_table_entries(t0, 64)
                if res is not None:
                    poly, reflected = res
                    slices = _count_verified_slices(raw, 64, poly, reflected, t0)
                    found.append(
                        ExtractedCrcTable(
                            global_symbol=sym,
                            bits=64,
                            reflected=reflected,
                            poly=poly,
                            slice_by=slices,
                            table_entries=tuple(t0),
                        )
                    )
                    seen_syms.add(sym)
                    matched = True

            # Try 16-bit base table (512 bytes)
            if not matched and sz == 512:
                t0 = struct.unpack_from("<256H", raw, 0)
                res = verify_crc_table_entries(t0, 16)
                if res is not None:
                    poly, reflected = res
                    found.append(
                        ExtractedCrcTable(
                            global_symbol=sym,
                            bits=16,
                            reflected=reflected,
                            poly=poly,
                            slice_by=1,
                            table_entries=tuple(t0),
                        )
                    )
                    seen_syms.add(sym)

    # 2. Typed `[256 x i16/i32/i64]` constant arrays
    if "[256 x i" in ir_text:
        for m in _RE_GLOBAL_INT_ARR.finditer(ir_text):
            sym = m.group(1)
            if sym in seen_syms:
                continue
            bits = int(m.group(2))
            vals = _typed_entries(m[3], bits)
            res = verify_crc_table_entries(vals, bits)
            if res is not None:
                poly, reflected = res
                found.append(
                    ExtractedCrcTable(
                        global_symbol=sym,
                        bits=bits,
                        reflected=reflected,
                        poly=poly,
                        slice_by=1,
                        table_entries=tuple(vals),
                    )
                )
                seen_syms.add(sym)

        # Nested `[K x [256 x i32/i64]]`
        for m in _RE_GLOBAL_NESTED_INT_ARR.finditer(ir_text):
            sym = m.group(1)
            if sym in seen_syms:
                continue
            bits = int(m[3])
            rows = _nested_entries(ir_text, m)
            if not rows:
                continue
            vals = rows[0]
            res = verify_crc_table_entries(vals, bits)
            if res is not None:
                poly, reflected = res
                found.append(
                    ExtractedCrcTable(
                        global_symbol=sym,
                        bits=bits,
                        reflected=reflected,
                        poly=poly,
                        slice_by=_count_verified_slices(
                            b"".join(struct.pack("<256" + ("I" if bits == 32 else "Q"), *r) for r in rows),
                            bits, poly, reflected, vals,
                        ),
                        table_entries=tuple(vals),
                    )
                )
                seen_syms.add(sym)

    return found


# ===========================================================================
# Function Splitter
# ===========================================================================

_RE_DEFINE = re.compile(r'^define\b[^\n]*@([^\s(]+)\(([^)]*)\)[^{]*\{', re.M)


def _iter_llvm_functions(ir_text: str) -> List[Tuple[str, str, str]]:
    """Return list of `(func_name, args_text, body_text)` for every defined function."""
    funcs: List[Tuple[str, str, str]] = []
    for m in _RE_DEFINE.finditer(ir_text):
        name = m.group(1)
        args = m.group(2)
        start = m.end()
        end = ir_text.find("\n}\n", start)
        if end == -1:
            end = ir_text.rfind("}")
            if end < start:
                continue
        funcs.append((name, args, ir_text[start:end]))
    return funcs


def _split_basic_blocks(body: str) -> List[Tuple[str, str]]:
    """Split a function body into `(label, block_text)` pairs."""
    blocks: List[Tuple[str, str]] = []
    cur_label = "entry"
    cur_lines: List[str] = []
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        m_lbl = re.match(r'^([A-Za-z0-9_.$-]+):(?:\s*;.*)?$', s)
        if m_lbl:
            if cur_lines:
                blocks.append((cur_label, "\n".join(cur_lines)))
            cur_label = m_lbl.group(1)
            cur_lines = []
        else:
            cur_lines.append(s)
    if cur_lines:
        blocks.append((cur_label, "\n".join(cur_lines)))
    return blocks


def _is_loop_block(label: str, blk: str) -> bool:
    """Heuristic check for a basic block that is part of a loop (self-edge or phi+br)."""
    if f"label %{label}" in blk:
        return True
    return ("phi " in blk) and ("br " in blk)


# ===========================================================================
# Family 2: CRC/GF(2) Loop Lifter (Table-Driven + Bit-by-Bit)
# ===========================================================================

_RE_BITLOOP_XOR_CONST = re.compile(
    r'xor\s+i(32|64)\s+[^,\n]+,\s*(-?\d+)'
)
_RE_BITLOOP_AND_CONST = re.compile(
    r'and\s+i(32|64)\s+[^,\n]+,\s*(-?\d+)'
)


def _detect_bit_crc_in_block(blk: str) -> Optional[Tuple[int, bool, int]]:
    """Detect a tableless bit-by-bit CRC loop step and extract `(bits, reflected, poly)`.

    Requires an actual loop-carried CRC phi updated by conditional shift-xor with a
    polynomial constant (eliminating false positives like protobuf zigzag encoding!).
    """
    for bits in (32, 64):
        mask = (1 << bits) - 1
        # Must have a phi of width `bits` in the loop block
        if not re.search(rf'=\s*phi\s+i{bits}\b', blk):
            continue

        # 1. Reflected bit-by-bit:
        #    %s = lshr iW %c, 1
        #    %cond = trunc/and %c, 1  (or icmp ne (%c & 1), 0)
        #    %x = xor iW %s, POLY  (followed by select, OR masked via sub/and)
        m_lshr = re.search(rf'(%[^\s=]+)\s*=\s*lshr\s+i{bits}\s+(%[^\s,]+),\s*1\b', blk)
        if m_lshr:
            shifted_reg, src_reg = m_lshr.group(1), m_lshr.group(2)
            has_lsb = bool(
                re.search(rf'\band\s+i{bits}\s+{re.escape(src_reg)},\s*1\b', blk)
                or re.search(rf'\btrunc\s+i{bits}\s+{re.escape(src_reg)}\s+to\s+i1\b', blk)
            )
            if has_lsb:
                # Direct `xor iW %shifted, POLY` with select
                m_x = re.search(
                    rf'xor\s+i{bits}\s+{re.escape(shifted_reg)},\s*(-?\d+)', blk
                )
                if m_x and ("select i1" in blk or "br i1" in blk):
                    c = int(m_x.group(1)) & mask
                    if c > 0xFF and c != mask and bin(c).count("1") >= 3:
                        return (bits, True, c)
                # Branchless masked form: `%m = and iW %neg, POLY; xor iW %shifted, %m`
                m_a = re.search(rf'(%[^\s=]+)\s*=\s*and\s+i{bits}\s+%[^,\n]+,\s*(-?\d+)', blk)
                if m_a and re.search(
                    rf'xor\s+i{bits}\s+(?:{re.escape(shifted_reg)},\s*{re.escape(m_a.group(1))}|{re.escape(m_a.group(1))},\s*{re.escape(shifted_reg)})\b',
                    blk,
                ):
                    c = int(m_a.group(2)) & mask
                    if c > 0xFF and c != mask and bin(c).count("1") >= 3:
                        return (bits, True, c)

        # 2. Normal (MSB-first) bit-by-bit:
        #    %s = shl iW %c, 1
        #    %msb = icmp slt iW %c, 0  (or ashr iW %c, W-1)
        #    %x = xor iW %s, POLY  (followed by select, OR masked via and POLY)
        m_shl = re.search(
            rf'(%[^\s=]+)\s*=\s*shl\s+(?:nsw\s+|nuw\s+)*i{bits}\s+(%[^\s,]+),\s*1\b', blk
        )
        if m_shl:
            shifted_reg, src_reg = m_shl.group(1), m_shl.group(2)
            has_msb = bool(
                re.search(rf'\bicmp\s+slt\s+i{bits}\s+{re.escape(src_reg)},\s*0\b', blk)
                or re.search(rf'\bashr\s+i{bits}\s+{re.escape(src_reg)},\s*{bits - 1}\b', blk)
                or re.search(rf'\blshr\s+i{bits}\s+{re.escape(src_reg)},\s*{bits - 1}\b', blk)
            )
            if has_msb:
                m_x = re.search(
                    rf'xor\s+i{bits}\s+{re.escape(shifted_reg)},\s*(-?\d+)', blk
                )
                if m_x and ("select i1" in blk or "br i1" in blk):
                    c = int(m_x.group(1)) & mask
                    if c > 0xFF and c != mask and bin(c).count("1") >= 3:
                        return (bits, False, c)
                m_a = re.search(rf'(%[^\s=]+)\s*=\s*and\s+i{bits}\s+%[^,\n]+,\s*(-?\d+)', blk)
                if m_a and re.search(
                    rf'xor\s+i{bits}\s+(?:{re.escape(shifted_reg)},\s*{re.escape(m_a.group(1))}|{re.escape(m_a.group(1))},\s*{re.escape(shifted_reg)})\b',
                    blk,
                ):
                    c = int(m_a.group(2)) & mask
                    if c > 0xFF and c != mask and bin(c).count("1") >= 3:
                        return (bits, False, c)
    return None


def detect_crc_loops_from_llvm_ir(
    ir_text: str,
    *,
    available_features: Optional[Iterable[str]] = None,
    prefer_vpclmul: bool = False,
) -> Tuple[List[ExtractedCrcTable], List[DetectedMathLoop]]:
    """Symbolically detect all CRC/GF(2) tables and CRC loops in arbitrary LLVM-23 IR."""
    tables = extract_crc_tables_from_llvm_ir(ir_text)
    tbl_by_sym = {t.global_symbol: t for t in tables}
    detected: List[DetectedMathLoop] = []

    for fn_name, _args, body in _iter_llvm_functions(ir_text):
        # Skip if function already uses hardware pclmulqdq intrinsic!
        if "llvm.x86.pclmulqdq" in body:
            continue

        # 1. Table-driven CRC loop detection
        matched_table = False
        for sym, tbl in tbl_by_sym.items():
            if sym not in body:
                continue
            # Check for loop with table load + xor + byte shift
            if ("xor " in body) and ("load " in body) and ("br i1" in body):
                has_shift = (
                    ("lshr i32" in body and ", 8" in body)
                    or ("lshr i64" in body and ", 8" in body)
                    or ("shl " in body and ", 8" in body)
                    or ("lshr i32" in body and ", 24" in body)
                    or ("lshr i64" in body and ", 56" in body)
                    or ("lshr i16" in body and ", 8" in body)
                )
                if not has_shift:
                    continue
                if tbl.bits == 32:
                    if prefer_vpclmul and check_required_features(("avx2", "vpclmulqdq"), available_features):
                        fam = "vpclmul_crc32_reflected" if tbl.reflected else "vpclmul_crc32_normal"
                    else:
                        fam = "pclmul_crc32_reflected" if tbl.reflected else "pclmul_crc32_normal"
                elif tbl.bits == 64 and tbl.reflected:
                    fam = "pclmul_crc64_reflected"
                else:
                    fam = f"crc{tbl.bits}_{'reflected' if tbl.reflected else 'normal'}_table"
                req = REQUIRED_FEATURES.get(fam, ("sse4.1", "pclmulqdq"))
                if not check_required_features(req, available_features):
                    continue
                detected.append(
                    DetectedMathLoop(
                        family=fam,
                        location=fn_name,
                        required_features=req,
                        unroll_detected=tbl.slice_by,
                        metadata={
                            "source_kind": "table_driven",
                            "table_symbol": sym,
                            "bits": tbl.bits,
                            "reflected": tbl.reflected,
                            "poly": tbl.poly,
                            "poly_hex": hex(tbl.poly),
                            "slice_by": tbl.slice_by,
                        },
                    )
                )
                matched_table = True
                break

        if matched_table:
            continue

        # 2. Tableless bit-by-bit CRC loop detection
        if "xor " in body and ("lshr " in body or "shl " in body) and ("br i1" in body):
            for lbl, blk in _split_basic_blocks(body):
                if not _is_loop_block(lbl, blk):
                    continue
                bit_hit = _detect_bit_crc_in_block(blk)
                if bit_hit is not None:
                    bits, reflected, poly = bit_hit
                    if bits == 32:
                        if prefer_vpclmul and check_required_features(("avx2", "vpclmulqdq"), available_features):
                            fam = "vpclmul_crc32_reflected" if reflected else "vpclmul_crc32_normal"
                        else:
                            fam = "pclmul_crc32_reflected" if reflected else "pclmul_crc32_normal"
                    else:
                        fam = "pclmul_crc64_reflected" if reflected else "crc64_normal_bitloop"
                    req = REQUIRED_FEATURES.get(fam, ("sse4.1", "pclmulqdq"))
                    if not check_required_features(req, available_features):
                        continue
                    detected.append(
                        DetectedMathLoop(
                            family=fam,
                            location=f"{fn_name}::{lbl}",
                            required_features=req,
                            unroll_detected=1,
                            metadata={
                                "source_kind": "bit_by_bit",
                                "bits": bits,
                                "reflected": reflected,
                                "poly": poly,
                                "poly_hex": hex(poly),
                            },
                        )
                    )
                    break

    return tables, detected


# ===========================================================================
# Family 1: General Multi-Limb Carry/Borrow Lifter (u32 & u64)
# ===========================================================================

_RE_SUBBORROW = re.compile(r'@llvm\.x86\.subborrow\.(32|64)\(')
_RE_ADDCARRY = re.compile(r'@llvm\.x86\.addcarry\.(32|64)\(')
_RE_USUB_OVF = re.compile(r'@llvm\.usub\.with\.overflow\.i(32|64)\(')
_RE_UADD_OVF = re.compile(r'@llvm\.uadd\.with\.overflow\.i(32|64)\(')
_RE_LOAD_PTR = re.compile(r'load\s+i(?:32|64),\s*ptr\s+(%[^\s,]+)')
_RE_STORE_PTR = re.compile(r'store\s+i(?:32|64)\s+[^,\n]+,\s*ptr\s+(%[^\s,]+)')
_RE_GEP_BASE = re.compile(r'(%[^\s=]+)\s*=\s*getelementptr\b[^,\n]+,\s*ptr\s+(%[^\s,]+)')


def _classify_out_of_place(blk: str) -> bool:
    """Determine if a carry/borrow loop stores into a distinct 3rd buffer (out-of-place)."""
    gep_base: Dict[str, str] = {}
    for m in _RE_GEP_BASE.finditer(blk):
        gep_base[m.group(1)] = m.group(2)

    load_bases = {gep_base.get(p, p) for p in _RE_LOAD_PTR.findall(blk)}
    store_bases = {gep_base.get(p, p) for p in _RE_STORE_PTR.findall(blk)}
    if not store_bases or not load_bases:
        return False
    # Out-of-place if none of the stored base pointers are among the loaded base pointers
    # AND there are >= 2 distinct loaded pointers.
    return (len(load_bases) >= 2) and store_bases.isdisjoint(load_bases)


def detect_wide_math_loops_from_llvm_ir(
    ir_text: str,
    *,
    available_features: Optional[Iterable[str]] = None,
) -> List[DetectedMathLoop]:
    """Symbolically detect multi-limb carry/borrow and widening MAC loops in arbitrary LLVM-23 IR."""
    detected: List[DetectedMathLoop] = []

    for fn_name, _args, body in _iter_llvm_functions(ir_text):
        if "br " not in body:
            continue
        blocks = _split_basic_blocks(body)
        for lbl, blk in blocks:
            if not _is_loop_block(lbl, blk):
                continue

            # 1. Sub-borrow loops (`@llvm.x86.subborrow.{32,64}` or `@llvm.usub.with.overflow`)
            sb_hits = _RE_SUBBORROW.findall(blk) or _RE_USUB_OVF.findall(blk)
            if sb_hits and ("store i" in blk) and ("load i" in blk):
                bits = int(sb_hits[0])
                oop = _classify_out_of_place(blk)
                fam = (
                    f"adx_sub_borrow_3slice_u{bits}"
                    if oop
                    else f"adx_sub_borrow_u{bits}"
                )
                req = REQUIRED_FEATURES[fam]
                if check_required_features(req, available_features):
                    detected.append(
                        DetectedMathLoop(
                            family=fam,
                            location=f"{fn_name}::{lbl}",
                            required_features=req,
                            unroll_detected=len(sb_hits),
                            metadata={
                                "limb_bits": bits,
                                "op": "sub_borrow",
                                "out_of_place": oop,
                                "stride_bytes": bits // 8,
                            },
                        )
                    )
                continue

            # 2. Add-carry loops (`@llvm.x86.addcarry.{32,64}` or `@llvm.uadd.with.overflow`)
            ac_hits = _RE_ADDCARRY.findall(blk) or _RE_UADD_OVF.findall(blk)
            if ac_hits and ("store i" in blk) and ("load i" in blk):
                bits = int(ac_hits[0])
                oop = _classify_out_of_place(blk)
                fam = (
                    f"adx_add_carry_3slice_u{bits}"
                    if oop
                    else f"adx_add_carry_u{bits}"
                )
                req = REQUIRED_FEATURES[fam]
                if check_required_features(req, available_features):
                    detected.append(
                        DetectedMathLoop(
                            family=fam,
                            location=f"{fn_name}::{lbl}",
                            required_features=req,
                            unroll_detected=len(ac_hits),
                            metadata={
                                "limb_bits": bits,
                                "op": "add_carry",
                                "out_of_place": oop,
                                "stride_bytes": bits // 8,
                            },
                        )
                    )
                continue

            # 3. Widening u64 -> u128 multiply-accumulate (`adx_mul_acc_u64`)
            if (
                "zext i64" in blk
                and "to i128" in blk
                and "mul nuw i128" in blk
                and "lshr i128" in blk
                and ", 64" in blk
                and "store i64" in blk
            ):
                unroll = len(re.findall(r'\bmul nuw i128\b', blk))
                fam = "adx_mul_acc_u64"
                req = REQUIRED_FEATURES[fam]
                if check_required_features(req, available_features):
                    detected.append(
                        DetectedMathLoop(
                            family=fam,
                            location=f"{fn_name}::{lbl}",
                            required_features=req,
                            unroll_detected=max(1, unroll),
                            metadata={
                                "limb_bits": 64,
                                "op": "mul_acc",
                                "out_of_place": False,
                                "stride_bytes": 8,
                            },
                        )
                    )
                continue

            # 4. Widening u32 -> u64 multiply-accumulate (`adx_mul_acc_u32`)
            if (
                "zext i32" in blk
                and "to i64" in blk
                and ("mul nuw i64" in blk or "mul i64" in blk)
                and "lshr i64" in blk
                and ", 32" in blk
                and "store i32" in blk
            ):
                unroll = len(re.findall(r'\bmul (?:nuw )?i64\b', blk))
                fam = "adx_mul_acc_u32"
                req = REQUIRED_FEATURES[fam]
                if check_required_features(req, available_features):
                    detected.append(
                        DetectedMathLoop(
                            family=fam,
                            location=f"{fn_name}::{lbl}",
                            required_features=req,
                            unroll_detected=max(1, unroll),
                            metadata={
                                "limb_bits": 32,
                                "op": "mul_acc",
                                "out_of_place": False,
                                "stride_bytes": 4,
                            },
                        )
                    )
                continue

            # 5. Widening u32 -> u64 carry-add without intrinsic (`zext i32 -> i64`, `add i64`, `lshr 32`, `store i32`)
            if (
                "zext i32" in blk
                and "to i64" in blk
                and "add " in blk
                and "lshr i64" in blk
                and ", 32" in blk
                and "store i32" in blk
                and "mul " not in blk
            ):
                oop = _classify_out_of_place(blk)
                fam = "adx_add_carry_3slice_u32" if oop else "adx_add_carry_u32"
                req = REQUIRED_FEATURES[fam]
                if check_required_features(req, available_features):
                    detected.append(
                        DetectedMathLoop(
                            family=fam,
                            location=f"{fn_name}::{lbl}",
                            required_features=req,
                            unroll_detected=max(1, blk.count("store i32")),
                            metadata={
                                "limb_bits": 32,
                                "op": "add_carry",
                                "out_of_place": oop,
                                "stride_bytes": 4,
                            },
                        )
                    )
                continue

    return detected


# ===========================================================================
# Family 3: Bit-Exact Integer SIMD Dot / Multiply-Accumulate Lifter
# ===========================================================================

_RE_PHI_ACC = re.compile(r'(%[^\s=]+)\s*=\s*phi\s+i(32|64)\s+\[')
_RE_EXT_DEF = re.compile(
    r'(%[^\s=]+)\s*=\s*(sext|zext)\s+i(8|16)\s+(%[^\s]+)\s+to\s+i(32|64)'
)
_RE_MUL_DEF = re.compile(
    r'(%[^\s=]+)\s*=\s*mul\s+(?:nsw\s+|nuw\s+)*i(32|64)\s+(%[^\s,]+),\s*(%[^\s,]+|-?\d+)'
)
_RE_ADD_DEF = re.compile(
    r'(%[^\s=]+)\s*=\s*add\s+(?:nsw\s+|nuw\s+)*i(32|64)\s+(%[^\s,]+),\s*(%[^\s,]+)'
)
_RE_VEC_PHI_ACC = re.compile(r'(%[^\s=]+)\s*=\s*phi\s+<(\d+)\s+x\s+i(32|64)>\s+\[')
_RE_VEC_EXT_DEF = re.compile(
    r'(%[^\s=]+)\s*=\s*(sext|zext)\s+<(\d+)\s+x\s+i(8|16)>\s+(%[^\s]+)\s+to\s+<(\d+)\s+x\s+i(32|64)>'
)
_RE_VEC_MUL_DEF = re.compile(
    r'(%[^\s=]+)\s*=\s*mul\s+(?:nsw\s+|nuw\s+)*<(\d+)\s+x\s+i(32|64)>\s+(%[^\s,]+),\s*(%[^\s,]+)'
)
_RE_VEC_ADD_DEF = re.compile(
    r'(%[^\s=]+)\s*=\s*add\s+(?:nsw\s+|nuw\s+)*<(\d+)\s+x\s+i(32|64)>\s+(%[^\s,]+),\s*(%[^\s,]+)'
)


def detect_int_dot_loops_from_llvm_ir(
    ir_text: str,
    *,
    available_features: Optional[Iterable[str]] = None,
) -> List[DetectedMathLoop]:
    """Symbolically detect bit-exact integer dot-product / MAC loops in arbitrary LLVM-23 IR.

    Detects both scalar and sub-optimally auto-vectorized loops where an `i32` (or `i64`)
    accumulator phi sums products of sign- or zero-extended `i16`/`i8`/`u8` elements.
    """
    detected: List[DetectedMathLoop] = []

    for fn_name, _args, body in _iter_llvm_functions(ir_text):
        if "mul " not in body or "phi " not in body:
            continue
        for lbl, blk in _split_basic_blocks(body):
            if not _is_loop_block(lbl, blk):
                continue
            if "mul " not in blk or "add " not in blk:
                continue

            # --- Path A: Scalar integer dot / MAC loop ---
            exts: Dict[str, Tuple[int, bool, int]] = {}
            for m in _RE_EXT_DEF.finditer(blk):
                exts[m.group(1)] = (int(m.group(3)), m.group(2) == "sext", int(m.group(5)))
            phi_accs: Dict[str, int] = {}
            for m in _RE_PHI_ACC.finditer(blk):
                phi_accs[m.group(1)] = int(m.group(2))

            if exts and phi_accs:
                mul_prods: Dict[str, Tuple[int, bool, int, bool, int, bool]] = {}
                for m in _RE_MUL_DEF.finditer(blk):
                    res, acc_bits_s, lhs, rhs = m.group(1), int(m.group(2)), m.group(3), m.group(4)
                    ea = exts.get(lhs)
                    eb = exts.get(rhs)
                    if ea is not None and eb is not None:
                        mul_prods[res] = (ea[0], ea[1], eb[0], eb[1], acc_bits_s, False)
                    elif ea is not None and (rhs.startswith("%") or rhs.lstrip("-").isdigit()):
                        mul_prods[res] = (ea[0], ea[1], acc_bits_s, True, acc_bits_s, rhs.lstrip("-").isdigit())
                    elif eb is not None and (lhs.startswith("%") or lhs.lstrip("-").isdigit()):
                        mul_prods[res] = (eb[0], eb[1], acc_bits_s, True, acc_bits_s, lhs.lstrip("-").isdigit())

                if mul_prods:
                    acc_chain = set(phi_accs.keys())
                    matched_prods: List[Tuple[int, bool, int, bool, int, bool]] = []
                    for _ in range(4):
                        for m in _RE_ADD_DEF.finditer(blk):
                            res, _ab, lhs, rhs = m.group(1), int(m.group(2)), m.group(3), m.group(4)
                            if lhs in acc_chain and rhs in mul_prods:
                                acc_chain.add(res)
                                matched_prods.append(mul_prods[rhs])
                            elif rhs in acc_chain and lhs in mul_prods:
                                acc_chain.add(res)
                                matched_prods.append(mul_prods[lhs])

                    if matched_prods:
                        a_bits, a_signed, b_bits, b_signed, acc_bits, has_const = matched_prods[0]
                        if acc_bits == 32 and a_bits == 16 and b_bits == 16 and a_signed and b_signed:
                            fam = "avx2_dot_i16_i32"
                        elif acc_bits == 32 and a_bits == 8 and b_bits == 8:
                            ta = "i8" if a_signed else "u8"
                            tb = "i8" if b_signed else "u8"
                            fam = f"avx2_dot_{ta}_{tb}_i32"
                        else:
                            ta = f"{'i' if a_signed else 'u'}{a_bits}"
                            tb = f"{'i' if b_signed else 'u'}{b_bits}"
                            fam = f"int_dot_{ta}_{tb}_i{acc_bits}"

                        req = REQUIRED_FEATURES.get(fam, ("avx2",))
                        if check_required_features(req, available_features):
                            detected.append(
                                DetectedMathLoop(
                                    family=fam,
                                    location=f"{fn_name}::{lbl}",
                                    required_features=req,
                                    unroll_detected=max(1, len(mul_prods)),
                                    metadata={
                                        "a_bits": a_bits,
                                        "a_signed": a_signed,
                                        "b_bits": b_bits,
                                        "b_signed": b_signed,
                                        "acc_bits": acc_bits,
                                        "const_weight": has_const,
                                        "vectorized_ir": False,
                                    },
                                )
                            )
                        continue

            # --- Path B: Vectorized narrow-integer dot / MAC loop (e.g. <N x i16> -> <N x i32/i64>) ---
            vexts: Dict[str, Tuple[int, bool, int]] = {}
            for m in _RE_VEC_EXT_DEF.finditer(blk):
                vexts[m.group(1)] = (int(m.group(4)), m.group(2) == "sext", int(m.group(7)))
            vphis: Dict[str, int] = {}
            for m in _RE_VEC_PHI_ACC.finditer(blk):
                vphis[m.group(1)] = int(m.group(3))

            if vexts and vphis:
                vmuls: Dict[str, Tuple[int, bool, int, bool, int]] = {}
                for m in _RE_VEC_MUL_DEF.finditer(blk):
                    res, acc_bits_s, lhs, rhs = m.group(1), int(m.group(3)), m.group(4), m.group(5)
                    ea = vexts.get(lhs)
                    eb = vexts.get(rhs)
                    if ea is not None and eb is not None:
                        vmuls[res] = (ea[0], ea[1], eb[0], eb[1], acc_bits_s)
                    elif ea is not None:
                        vmuls[res] = (ea[0], ea[1], acc_bits_s, True, acc_bits_s)
                    elif eb is not None:
                        vmuls[res] = (eb[0], eb[1], acc_bits_s, True, acc_bits_s)
                if vmuls:
                    vchain = set(vphis.keys())
                    vmatched = []
                    for _ in range(3):
                        for m in _RE_VEC_ADD_DEF.finditer(blk):
                            res, _ab, lhs, rhs = m.group(1), int(m.group(3)), m.group(4), m.group(5)
                            if lhs in vchain and rhs in vmuls:
                                vchain.add(res)
                                vmatched.append(vmuls[rhs])
                            elif rhs in vchain and lhs in vmuls:
                                vchain.add(res)
                                vmatched.append(vmuls[lhs])
                    if vmatched:
                        a_bits, a_signed, b_bits, b_signed, acc_bits = vmatched[0]
                        if acc_bits == 32 and a_bits == 16 and b_bits == 16 and a_signed and b_signed:
                            fam = "avx2_dot_i16_i32"
                        elif acc_bits == 32 and a_bits == 8 and b_bits == 8:
                            fam = f"avx2_dot_{'i8' if a_signed else 'u8'}_{'i8' if b_signed else 'u8'}_i32"
                        else:
                            fam = f"int_dot_{'i' if a_signed else 'u'}{a_bits}_{'i' if b_signed else 'u'}{b_bits}_i{acc_bits}"
                        req = REQUIRED_FEATURES.get(fam, ("avx2",))
                        if check_required_features(req, available_features):
                            detected.append(
                                DetectedMathLoop(
                                    family=fam,
                                    location=f"{fn_name}::{lbl}",
                                    required_features=req,
                                    unroll_detected=max(1, len(vmuls)),
                                    metadata={
                                        "a_bits": a_bits,
                                        "a_signed": a_signed,
                                        "b_bits": b_bits,
                                        "b_signed": b_signed,
                                        "acc_bits": acc_bits,
                                        "vectorized_ir": True,
                                    },
                                )
                            )

    return detected


def detect_all_math_loops_from_llvm_ir(
    ir_text: str,
    *,
    available_features: Optional[Iterable[str]] = None,
    prefer_vpclmul: bool = False,
) -> Tuple[List[ExtractedCrcTable], List[DetectedMathLoop]]:
    """Run all three general LLVM-23 IR lifters on an arbitrary LLVM IR module."""
    tables, crc_loops = detect_crc_loops_from_llvm_ir(
        ir_text,
        available_features=available_features,
        prefer_vpclmul=prefer_vpclmul,
    )
    wide_loops = detect_wide_math_loops_from_llvm_ir(
        ir_text, available_features=available_features
    )
    dot_loops = detect_int_dot_loops_from_llvm_ir(
        ir_text, available_features=available_features
    )
    return tables, wide_loops + crc_loops + dot_loops
