"""x86-64 machine-code synthesizer for the overlapping LZ77 / RLE match copy.

    void __pare_co_lz77_copy(uint8_t *dst, uint64_t dist, uint64_t len)
    void __pare_co_lz77_copy_sse2(uint8_t *dst, uint64_t dist, uint64_t len)

Both compute exactly the sequential byte loop

    for i in 0..len { dst[i] = dst[i - dist] }

SysV AMD64: rdi = dst, rsi = dist, rdx = len.  Scratch: rax, rcx, r8..r11 and
xmm/ymm0..3.  No stack use beyond the return address, no callee-saved register is
written, `vzeroupper` precedes `ret` on every path that wrote a ymm register.

Contract (what the callers must establish and the proofs assume):

    dist + len <= 2^64 - 1

which any caller with a real buffer satisfies: there `dist <= dst` and
`dst + len <= 2^64 - 1`.  Loops are controlled by offsets from `dst`, never by
addresses, so nothing else about `dst` is needed.

`len == 0` and `dist == 0` return without touching memory.

Memory discipline, stricter than "inside [dst - dist, dst + len)":

  * every write is inside [dst, dst + len);
  * every read is inside [dst - dist, dst - dist + len), the bytes the byte loop
    itself reads.  When dist >= len that excludes the gap between the source and
    the destination, which may be unmapped when they are two allocations;
  * a destination byte is read only after it holds its final value.

Shape of the code (W is 32 for ymm, 16 for xmm):

  small     len < 16                    the byte loop itself
  far       dist >= W, len >= W         W-byte copies while cur < len - W, then one
                                        W-byte copy that ends exactly at len
  pair      dist >= 16, 16 <= len < 32  (AVX2 kernel only) two 16-byte copies
  near32    dist < 32, enough length    the period is built in ymm0 from exactly
                                        `dist` history bytes; stores of ymm0 advance
                                        by S = the largest multiple of dist <= 32;
                                        the last 32 bytes are copied from S behind
  near16    dist < 16, len >= 16        the same with xmm0, and the final copy comes
                                        from D bytes behind, D read from a table

The period tables are generated here from `dist` alone and are embedded after the
code, addressed RIP-relative.  Nothing in this file depends on a crate, a function
name or a particular input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
import subprocess
import tempfile
from typing import Dict, List, Tuple

SYMBOL_AVX2 = "__pare_co_lz77_copy"
SYMBOL_SSE = "__pare_co_lz77_copy_sse2"

# The byte loop is used below this length.  The IR rewriter never calls with less.
MIN_VECTOR_LEN = 16
# ymm period path for dist < 16 needs len >= 32 + S - dist; 64 covers every dist.
NEAR32_MIN_LEN = 64


@dataclass(frozen=True)
class CodecKernel:
    """An assembled kernel: exact bytes, label offsets and the table layout."""

    family: str
    symbol: str
    required_features: Tuple[str, ...]
    asm_source: str
    code_bytes: bytes
    code_sha256: str
    label_offsets: Dict[str, int] = field(default_factory=dict)
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def abi_sig(self) -> str:
        return "void(*mut u8, u64, u64)"

    @property
    def text_end(self) -> int:
        """Offset of the first table byte: instructions occupy [0, text_end)."""
        return int(self.metadata["table_offset"])


# ---------------------------------------------------------------------------
# Period tables
# ---------------------------------------------------------------------------


def half_width(dist: int) -> int:
    """Width of each of the two overlapping loads that cover `dist` history bytes."""
    h = 1
    while h * 2 <= dist:
        h *= 2
    return h


def pattern_index(dist: int, t: int) -> int:
    """Index into X = hist[0..h) ++ hist[dist-h..dist) of history byte t mod dist."""
    h = half_width(dist)
    m = t % dist
    return m if m < h else m + 2 * h - dist


def table_rows() -> List[List[int]]:
    """32 rows of 32 bytes, row index = dist.

    Rows 1..15: `vpshufb` control taking X to the first 32 bytes of the period.
    Rows 16..31: two 16-byte controls MA | MB.  With lo = hist[0..16) and
    hi = hist[dist-16..dist), bytes 16..31 of the period are
    pshufb(hi, MA) | pshufb(lo, MB).
    """
    rows = [[0] * 32]
    for dist in range(1, 16):
        rows.append([pattern_index(dist, t) for t in range(32)])
    for dist in range(16, 32):
        ma = [t + 32 - dist if 16 + t < dist else 0x80 for t in range(16)]
        mb = [16 + t - dist if 16 + t >= dist else 0x80 for t in range(16)]
        rows.append(ma + mb)
    return rows


def step_table(width: int) -> List[int]:
    """S(dist): the largest multiple of dist that is <= width (0 for dist 0)."""
    return [0] + [dist * (width // dist) for dist in range(1, 16)]


def final_distance_table() -> List[List[int]]:
    """D16[dist][t] = the least positive multiple of dist that is >= t, t = min(len-16, 15).

    Positive: with D = 0 the final copy would read destination bytes the byte
    loop never reads (those at and beyond len - dist).
    """
    rows = [[0] * 16]
    for dist in range(1, 16):
        rows.append([max(1, -(-t // dist)) * dist for t in range(16)])
    return rows


TABLE_ROWS_OFF = 0
STEP32_OFF = 32 * 32
STEP16_OFF = STEP32_OFF + 16
D16_OFF = STEP16_OFF + 16
TABLE_SIZE = D16_OFF + 16 * 16


def table_bytes() -> bytes:
    out: List[int] = []
    for row in table_rows():
        out.extend(row)
    out.extend(step_table(32))
    out.extend(step_table(16))
    for row in final_distance_table():
        out.extend(row)
    assert len(out) == TABLE_SIZE
    return bytes(out)


def _table_asm() -> str:
    data = table_bytes()
    lines = ["    .p2align 5", ".Ltab:"]
    for i in range(0, len(data), 16):
        lines.append("    .byte " + ",".join(str(b) for b in data[i:i + 16]))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Assembly text
# ---------------------------------------------------------------------------

_PROLOGUE = """\
    test    rdx, rdx
    jz      .Lret
    test    rsi, rsi
    jz      .Lret
    mov     rax, rdi
    sub     rax, rsi
    cmp     rdx, 16
    jb      .Lsmall
"""

_SMALL = """\
.Lsmall:
    movzx   ecx, byte ptr [rax]
    mov     byte ptr [rdi], cl
    inc     rax
    inc     rdi
    dec     rdx
    jnz     .Lsmall
.Lret:
    ret
"""


def _near16(vex: bool) -> str:
    """dist in 1..15, len >= 16.  rax = dst - dist.  Leaves through `ret`."""
    if vex:
        movd, movq, movdqu = "vmovd", "vmovq", "vmovdqu"
        unpck_d = "vpunpckldq xmm0, xmm0, xmm1"
        unpck_q = "vpunpcklqdq xmm0, xmm0, xmm1"
        shuf = "    vpshufb xmm0, xmm0, xmmword ptr [r8 + r9]\n"
    else:
        movd, movq, movdqu = "movd", "movq", "movdqu"
        unpck_d = "punpckldq xmm0, xmm1"
        unpck_q = "punpcklqdq xmm0, xmm1"
        # A legacy-SSE memory operand must be 16-aligned.  Load the control with
        # an unaligned move instead of relying on where the kernel is placed.
        shuf = ("    movdqu  xmm2, xmmword ptr [r8 + r9]\n"
                "    pshufb  xmm0, xmm2\n")
    return f"""\
.Lnear16:
    cmp     rsi, 8
    jae     .Ln8
    cmp     rsi, 4
    jae     .Ln4
    cmp     rsi, 2
    jae     .Ln2
    movzx   ecx, byte ptr [rax]
    {movd}  xmm0, ecx
    jmp     .Lshuf16
.Ln2:
    movzx   ecx, word ptr [rax]
    movzx   r8d, word ptr [rdi - 2]
    shl     r8d, 16
    or      ecx, r8d
    {movd}  xmm0, ecx
    jmp     .Lshuf16
.Ln4:
    {movd}  xmm0, dword ptr [rax]
    {movd}  xmm1, dword ptr [rdi - 4]
    {unpck_d}
    jmp     .Lshuf16
.Ln8:
    {movq}  xmm0, qword ptr [rax]
    {movq}  xmm1, qword ptr [rdi - 8]
    {unpck_q}
.Lshuf16:
    lea     r8, [rip + .Ltab]
    mov     r9, rsi
    shl     r9, 5
{shuf}    movzx   ecx, byte ptr [r8 + rsi + {STEP16_OFF}]
    lea     r10, [rdx - 16]
    xor     r11d, r11d
.Lloop16:
    {movdqu} xmmword ptr [rdi + r11], xmm0
    add     r11, rcx
    cmp     r11, r10
    jbe     .Lloop16
    mov     r9, r10
    mov     ecx, 15
    cmp     r9, rcx
    cmova   r9, rcx
    shl     rsi, 4
    add     rsi, r9
    movzx   ecx, byte ptr [r8 + rsi + {D16_OFF}]
    mov     rax, r10
    sub     rax, rcx
    {movdqu} xmm1, xmmword ptr [rdi + rax]
    {movdqu} xmmword ptr [rdi + r10], xmm1
    ret
"""


_AVX2_BODY = f"""\
    cmp     rsi, 32
    jae     .Lfar
    cmp     rsi, 16
    jae     .Lmid
    cmp     rdx, {NEAR32_MIN_LEN}
    jb      .Lnear16
    cmp     rsi, 8
    je      .Lp8
    ja      .Lp9
    cmp     rsi, 4
    je      .Lp4
    ja      .Lp5
    cmp     rsi, 2
    je      .Lp2
    ja      .Lp3
    vpbroadcastb ymm0, byte ptr [rax]
    jmp     .Lpow2
.Lp2:
    vpbroadcastw ymm0, word ptr [rax]
    jmp     .Lpow2
.Lp4:
    vpbroadcastd ymm0, dword ptr [rax]
    jmp     .Lpow2
.Lp8:
    vpbroadcastq ymm0, qword ptr [rax]
.Lpow2:
    mov     ecx, 32
    jmp     .Lrun32
.Lp3:
    movzx   ecx, word ptr [rax]
    movzx   r8d, word ptr [rdi - 2]
    shl     r8d, 16
    or      ecx, r8d
    vmovd   xmm0, ecx
    jmp     .Lshuf32
.Lp5:
    vmovd   xmm0, dword ptr [rax]
    vmovd   xmm1, dword ptr [rdi - 4]
    vpunpckldq xmm0, xmm0, xmm1
    jmp     .Lshuf32
.Lp9:
    vmovq   xmm0, qword ptr [rax]
    vmovq   xmm1, qword ptr [rdi - 8]
    vpunpcklqdq xmm0, xmm0, xmm1
.Lshuf32:
    lea     r8, [rip + .Ltab]
    mov     r9, rsi
    shl     r9, 5
    vinserti128 ymm0, ymm0, xmm0, 1
    vpshufb ymm0, ymm0, ymmword ptr [r8 + r9]
    movzx   ecx, byte ptr [r8 + rsi + {STEP32_OFF}]
    jmp     .Lrun32
.Lmid:
    cmp     rdx, 32
    jb      .Lpair
    vmovdqu xmm0, xmmword ptr [rax]
    vmovdqu xmm1, xmmword ptr [rdi - 16]
    lea     r8, [rip + .Ltab]
    mov     r9, rsi
    shl     r9, 5
    vpshufb xmm2, xmm1, xmmword ptr [r8 + r9]
    vpshufb xmm3, xmm0, xmmword ptr [r8 + r9 + 16]
    vpor    xmm2, xmm2, xmm3
    vinserti128 ymm0, ymm0, xmm2, 1
    mov     rcx, rsi
.Lrun32:
    lea     r10, [rdx - 32]
    xor     r11d, r11d
.Lloop32:
    vmovdqu ymmword ptr [rdi + r11], ymm0
    add     r11, rcx
    cmp     r11, r10
    jbe     .Lloop32
    mov     rax, r10
    sub     rax, rcx
    vmovdqu ymm1, ymmword ptr [rdi + rax]
    vmovdqu ymmword ptr [rdi + r10], ymm1
    vzeroupper
    ret
.Lfar:
    cmp     rdx, 32
    jb      .Lpair
    lea     r10, [rdx - 32]
    xor     ecx, ecx
.Lfloop:
    vmovdqu ymm0, ymmword ptr [rax + rcx]
    vmovdqu ymmword ptr [rdi + rcx], ymm0
    add     rcx, 32
    cmp     rcx, r10
    jb      .Lfloop
    vmovdqu ymm0, ymmword ptr [rax + r10]
    vmovdqu ymmword ptr [rdi + r10], ymm0
    vzeroupper
    ret
.Lpair:
    vmovdqu xmm0, xmmword ptr [rax]
    vmovdqu xmmword ptr [rdi], xmm0
    vmovdqu xmm1, xmmword ptr [rax + rdx - 16]
    vmovdqu xmmword ptr [rdi + rdx - 16], xmm1
    ret
"""

_SSE_BODY = """\
    cmp     rsi, 16
    jb      .Lnear16
    lea     r10, [rdx - 16]
    xor     ecx, ecx
.Lfloop:
    movdqu  xmm0, xmmword ptr [rax + rcx]
    movdqu  xmmword ptr [rdi + rcx], xmm0
    add     rcx, 16
    cmp     rcx, r10
    jb      .Lfloop
    movdqu  xmm0, xmmword ptr [rax + r10]
    movdqu  xmmword ptr [rdi + r10], xmm0
    ret
"""


def _assemble(symbol: str, asm_source: str) -> Tuple[bytes, Dict[str, int]]:
    """Assemble Intel-syntax text with GNU as; return .text bytes and label offsets."""
    with tempfile.TemporaryDirectory() as td:
        s_path = os.path.join(td, "kernel.s")
        o_path = os.path.join(td, "kernel.o")
        bin_path = os.path.join(td, "kernel.bin")
        # Local labels are renamed so `nm` reports them; they never leave this object.
        source = asm_source.replace(".L", "L_")
        with open(s_path, "w") as f:
            f.write(".intel_syntax noprefix\n.text\n"
                    f".globl {symbol}\n.type {symbol}, @function\n{symbol}:\n{source}\n")
        subprocess.check_call(["as", "--64", s_path, "-o", o_path])
        relocs = subprocess.check_output(["objdump", "-r", o_path], text=True)
        if "R_X86_64" in relocs:
            raise ValueError("kernel is not position independent: " + relocs)
        subprocess.check_call(
            ["objcopy", "-O", "binary", "--only-section=.text", o_path, bin_path])
        with open(bin_path, "rb") as f:
            code = f.read()
        names = subprocess.check_output(["nm", "-n", "--defined-only", o_path], text=True)
    offsets: Dict[str, int] = {}
    for line in names.splitlines():
        parts = line.split()
        if len(parts) == 3:
            name = parts[2]
            offsets[".L" + name[2:] if name.startswith("L_") else name] = int(parts[0], 16)
    return code, offsets


def _kernel(family: str, symbol: str, features: Tuple[str, ...], body: str,
            vex: bool) -> CodecKernel:
    return _finish(family, symbol, features,
                   _PROLOGUE + body + _near16(vex) + _SMALL + _table_asm(), vex)


def _finish(family: str, symbol: str, features: Tuple[str, ...], asm: str, vex: bool,
            table_patch=None) -> CodecKernel:
    code, offsets = _assemble(symbol, asm)
    table_off = offsets[".Ltab"]
    if code[table_off:] != table_bytes() or table_off % 32:
        raise ValueError("assembled table does not match the generated table")
    if table_patch is not None:
        patched = bytearray(code)
        table_patch(patched, table_off)
        code = bytes(patched)
    meta = dict(
        table_offset=table_off,
        table_rows_off=table_off + TABLE_ROWS_OFF,
        step32_off=table_off + STEP32_OFF,
        step16_off=table_off + STEP16_OFF,
        d16_off=table_off + D16_OFF,
        vector_bytes=32 if vex else 16,
        min_vector_len=MIN_VECTOR_LEN,
        near32_min_len=NEAR32_MIN_LEN,
    )
    return CodecKernel(
        family=family, symbol=symbol, required_features=features, asm_source=asm,
        code_bytes=code, code_sha256=hashlib.sha256(code).hexdigest(),
        label_offsets=offsets, metadata=meta,
    )


def synth_lz77_copy_avx2() -> CodecKernel:
    """AVX2 kernel: ymm copies and periods, VEX-128 for 16 <= len < 64 at dist < 16."""
    return _kernel("lz77_copy_avx2", SYMBOL_AVX2, ("avx2",), _AVX2_BODY, vex=True)


def synth_lz77_copy_sse() -> CodecKernel:
    """Legacy-SSE kernel.  `pshufb` makes SSSE3 the real requirement."""
    return _kernel("lz77_copy_ssse3", SYMBOL_SSE, ("ssse3",), _SSE_BODY, vex=False)


def variant(family: str, edits=(), table_patch=None) -> CodecKernel:
    """A kernel with its assembly text or its table edited.

    For the negative controls: the verifier must refuse what this returns.  Each
    edit is (old, new) and must apply exactly once.
    """
    base = synth_lz77_copy_avx2() if family == "lz77_copy_avx2" else synth_lz77_copy_sse()
    asm = base.asm_source
    for old, new in edits:
        if asm.count(old) != 1:
            raise ValueError(f"edit does not apply exactly once: {old!r}")
        asm = asm.replace(old, new)
    return _finish(base.family, base.symbol, base.required_features, asm,
                   family == "lz77_copy_avx2", table_patch)


def reference_copy(memory: bytearray, dst: int, dist: int, length: int) -> None:
    """The specification, on a Python buffer: the sequential byte loop."""
    if dist == 0:
        return
    for i in range(length):
        memory[dst + i] = memory[dst + i - dist]
