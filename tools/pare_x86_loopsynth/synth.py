"""Formal-ISA x86-64 Loop Synthesizer & Assembler.

Emits position-independent SysV x86-64 ABI machine-code kernels for:
  1. ``synth_adx_mul_acc``  — Dual-Carry-Chain ADX/BMI2 (mulx + adcx + adox)
                              multi-limb multiply-accumulate (4x or 8x unrolled).
  2. ``synth_adx_add_carry``— ADX (adcx + CF-preserving dec) multi-limb carry add
                              (8x unrolled).
  3. ``synth_avx2_ascii_mask`` — 32B/iter AVX2 vpshufb nibble-LUT ASCII bitmask
                              validator/scanner with page-safe scalar tail.

Assembles with GNU ``as --64``, extracts exact ``.text`` bytes, and validates
decoding with ``iced-x86``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import subprocess
import tempfile
from typing import Dict, Optional, Tuple

import iced_x86 as iced

from .detector import AsciiPredicate, REQUIRED_FEATURES


@dataclass(frozen=True)
class SynthesizedKernel:
    """Assembled, position-independent x86-64 machine-code kernel."""

    family: str
    symbol: str
    abi_sig: str
    required_features: Tuple[str, ...]
    asm_source: str
    hot_loop_asm: str  # Isolated hot inner loop for uiCA evaluation
    code_bytes: bytes
    code_sha256: str
    text_offset_map: Dict[str, int]
    metadata: dict

    def decode_instructions(self, code_end: Optional[int] = None) -> Tuple[iced.Instruction, ...]:
        """Decode instructions from ``code_bytes[:code_end]`` using iced-x86."""
        limit = code_end if code_end is not None else self.metadata.get("code_end", len(self.code_bytes))
        decoder = iced.Decoder(64, self.code_bytes[:limit], ip=0)
        insns = tuple(decoder)
        if any(i.is_invalid for i in insns):
            raise ValueError(f"invalid x86-64 instruction decoded in {self.symbol}")
        return insns

    def to_rust_global_asm(self) -> str:
        octets = ", ".join(str(b) for b in self.code_bytes)
        return (
            f'core::arch::global_asm!(r#"\n'
            f".text\n"
            f".p2align 5\n"
            f".globl {self.symbol}\n"
            f".hidden {self.symbol}\n"
            f".type {self.symbol}, @function\n"
            f"{self.symbol}:\n"
            f".byte {octets}\n"
            f".size {self.symbol}, .-{self.symbol}\n"
            f'"#);\n'
        )


def _assemble_text(symbol: str, asm_source: str) -> Tuple[bytes, Dict[str, int]]:
    """Assemble Intel-syntax x86-64 assembly and extract raw .text bytes + label offsets."""
    with tempfile.TemporaryDirectory() as td:
        s_path = os.path.join(td, "kernel.s")
        o_path = os.path.join(td, "kernel.o")
        bin_path = os.path.join(td, "kernel.bin")
        full_src = (
            ".intel_syntax noprefix\n"
            ".text\n"
            f".globl {symbol}\n"
            f".type {symbol}, @function\n"
            f"{symbol}:\n"
            + asm_source
            + "\n"
        )
        with open(s_path, "w") as f:
            f.write(full_src)
        subprocess.check_call(["as", "--64", s_path, "-o", o_path])
        subprocess.check_call(
            ["objcopy", "-O", "binary", "--only-section=.text", o_path, bin_path]
        )
        with open(bin_path, "rb") as f:
            code = f.read()
        nm_out = subprocess.check_output(["nm", "-n", "--defined-only", o_path], text=True)
        offsets: Dict[str, int] = {}
        for ln in nm_out.splitlines():
            parts = ln.split()
            if len(parts) >= 3:
                offsets[parts[2]] = int(parts[0], 16)
        return code, offsets


def compile_ascii_nibble_luts(pred: AsciiPredicate) -> Tuple[bytes, bytes, bool]:
    """Compile any 128-bit AsciiPredicate into exact 16-byte (lo_lut, hi_lut).

    Returns ``(lo_lut, hi_lut, invert_match)`` where:
      * ``invert_match == False`` (when ``pred.non_ascii_match == False``):
        ``(lo_lut[b & 0xF] & hi_lut[b >> 4]) != 0`` iff ``pred.eval_byte(b)`` is True.
      * ``invert_match == True`` (when ``pred.non_ascii_match == True``):
        ``(lo_lut[b & 0xF] & hi_lut[b >> 4]) == 0`` iff ``pred.eval_byte(b)`` is True.
    """
    invert = pred.non_ascii_match
    lo_lut = bytearray(16)
    hi_lut = bytearray(16)
    for h in range(8):
        hi_lut[h] = 1 << h
    for h in range(8, 16):
        hi_lut[h] = 0
    for lo in range(16):
        mask = 0
        for h in range(8):
            b = (h << 4) | lo
            val = pred.eval_byte(b)
            eff = (not val) if invert else val
            if eff:
                mask |= 1 << h
        lo_lut[lo] = mask
    return bytes(lo_lut), bytes(hi_lut), invert


def synth_adx_mul_acc(
    unroll: int = 8,
    symbol: Optional[str] = None,
) -> SynthesizedKernel:
    """Synthesize Dual-Carry-Chain ADX/BMI2 (mulx + adcx + adox) multiply-accumulate kernel.

    SysV ABI:
      ``uint64_t sym(uint64_t *acc, const uint64_t *b, uint64_t c, size_t len, uint64_t carry_in)``
      rdi=acc, rsi=b, rdx=c, rcx=len, r8=carry_in -> rax=carry_out.
    """
    if unroll not in (4, 8):
        raise ValueError(f"unsupported unroll factor {unroll}; expected 4 or 8")
    sym = symbol or f"pare_adx_mul_acc_u{unroll}"

    if unroll == 8:
        hot_loop = """.Lloop:
    mulx r9, r8, [rsi]
    mulx r10, r12, [rsi + 8]
    adcx r8, r15
    adox r8, [rdi]
    mov [rdi], r8
    mulx r14, r13, [rsi + 16]
    adcx r12, r9
    adox r12, [rdi + 8]
    mov [rdi + 8], r12
    mulx r15, r9, [rsi + 24]
    adcx r13, r10
    adox r13, [rdi + 16]
    mov [rdi + 16], r13
    mulx r10, r8, [rsi + 32]
    adcx r9, r14
    adox r9, [rdi + 24]
    mov [rdi + 24], r9
    mulx r14, r12, [rsi + 40]
    adcx r8, r15
    adox r8, [rdi + 32]
    mov [rdi + 32], r8
    mulx r15, r13, [rsi + 48]
    adcx r12, r10
    adox r12, [rdi + 40]
    mov [rdi + 40], r12
    mulx r9, r10, [rsi + 56]
    adcx r13, r14
    adox r13, [rdi + 48]
    mov [rdi + 48], r13
    adcx r10, r15
    adox r10, [rdi + 56]
    mov [rdi + 56], r10
    mov r15, r9
    adcx r15, r11
    adox r15, r11
    lea rsi, [rsi + 64]
    lea rdi, [rdi + 64]
    dec rcx
    jne .Lloop"""
        shift_amt = 3
        tail_mask = 7
    else:
        hot_loop = """.Lloop:
    mulx r9, r8, [rsi]
    mulx r10, r12, [rsi + 8]
    adcx r8, r15
    adox r8, [rdi]
    mov [rdi], r8
    mulx r14, r13, [rsi + 16]
    adcx r12, r9
    adox r12, [rdi + 8]
    mov [rdi + 8], r12
    mulx r15, r9, [rsi + 24]
    adcx r13, r10
    adox r13, [rdi + 16]
    mov [rdi + 16], r13
    adcx r9, r14
    adox r9, [rdi + 24]
    mov [rdi + 24], r9
    adcx r15, r11
    adox r15, r11
    lea rsi, [rsi + 32]
    lea rdi, [rdi + 32]
    dec rcx
    jne .Lloop"""
        shift_amt = 2
        tail_mask = 3

    asm_source = f"""    test rcx, rcx
    jne .Lnonempty
    mov rax, r8
    ret
.Lnonempty:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15, r8
    mov rbx, rcx
    and ebx, {tail_mask}
    shr rcx, {shift_amt}
    xor r11d, r11d
    test rcx, rcx
    jz .Ltail_check
    .p2align 4
{hot_loop}
.Ltail_check:
    test rbx, rbx
    jz .Ldone
.Ltail:
    mulx r9, r8, [rsi]
    adcx r8, r15
    adox r8, [rdi]
    mov [rdi], r8
    mov r15, r9
    adcx r15, r11
    adox r15, r11
    lea rsi, [rsi + 8]
    lea rdi, [rdi + 8]
    dec rbx
    jne .Ltail
.Ldone:
    mov rax, r15
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
"""
    code, offsets = _assemble_text(sym, asm_source)
    kernel = SynthesizedKernel(
        family="adx_mul_acc",
        symbol=sym,
        abi_sig="fn(*mut u64, *const u64, u64, usize, u64) -> u64",
        required_features=REQUIRED_FEATURES["adx_mul_acc"],
        asm_source=asm_source,
        hot_loop_asm=hot_loop,
        code_bytes=code,
        code_sha256=hashlib.sha256(code).hexdigest(),
        text_offset_map=offsets,
        metadata={"unroll": unroll, "code_end": len(code)},
    )
    kernel.decode_instructions()
    return kernel


def synth_adx_add_carry(
    unroll: int = 8,
    symbol: Optional[str] = None,
) -> SynthesizedKernel:
    """Synthesize ADX (adcx + CF-preserving dec) multi-limb carry-chain add kernel.

    SysV ABI:
      ``uint64_t sym(uint64_t *dst, const uint64_t *src, size_t len, uint64_t carry_in)``
      rdi=dst, rsi=src, rdx=len, rcx=carry_in -> rax=carry_out (0 or 1).
    """
    if unroll != 8:
        raise ValueError("adx_add_carry currently synthesizes unroll=8")
    sym = symbol or f"pare_adx_add_carry_u{unroll}"

    hot_loop = """.Lloop:
    mov r8, [rsi]
    adcx r8, [rdi]
    mov [rdi], r8
    mov r8, [rsi + 8]
    adcx r8, [rdi + 8]
    mov [rdi + 8], r8
    mov r8, [rsi + 16]
    adcx r8, [rdi + 16]
    mov [rdi + 16], r8
    mov r8, [rsi + 24]
    adcx r8, [rdi + 24]
    mov [rdi + 24], r8
    mov r8, [rsi + 32]
    adcx r8, [rdi + 32]
    mov [rdi + 32], r8
    mov r8, [rsi + 40]
    adcx r8, [rdi + 40]
    mov [rdi + 40], r8
    mov r8, [rsi + 48]
    adcx r8, [rdi + 48]
    mov [rdi + 48], r8
    mov r8, [rsi + 56]
    adcx r8, [rdi + 56]
    mov [rdi + 56], r8
    lea rsi, [rsi + 64]
    lea rdi, [rdi + 64]
    dec rdx
    jne .Lloop"""

    asm_source = f"""    test rdx, rdx
    jne .Lnonempty
    xor eax, eax
    test rcx, rcx
    setne al
    ret
.Lnonempty:
    mov r9, rdx
    and r9d, 7
    shr rdx, 3
    test rdx, rdx
    je .Ltail_init
    neg rcx
    .p2align 4
{hot_loop}
    mov eax, 0
    adcx rax, rax
    mov rcx, rax
.Ltail_init:
    test r9, r9
    je .Lret_rcx
    neg rcx
.Ltail:
    mov r8, [rsi]
    adcx r8, [rdi]
    mov [rdi], r8
    lea rsi, [rsi + 8]
    lea rdi, [rdi + 8]
    dec r9
    jne .Ltail
    mov eax, 0
    adcx rax, rax
    ret
.Lret_rcx:
    xor eax, eax
    test rcx, rcx
    setne al
    ret
"""
    code, offsets = _assemble_text(sym, asm_source)
    kernel = SynthesizedKernel(
        family="adx_add_carry",
        symbol=sym,
        abi_sig="fn(*mut u64, *const u64, usize, u64) -> u64",
        required_features=REQUIRED_FEATURES["adx_add_carry"],
        asm_source=asm_source,
        hot_loop_asm=hot_loop,
        code_bytes=code,
        code_sha256=hashlib.sha256(code).hexdigest(),
        text_offset_map=offsets,
        metadata={"unroll": unroll, "code_end": len(code)},
    )
    kernel.decode_instructions()
    return kernel


def synth_avx2_ascii_mask(
    pred: AsciiPredicate,
    symbol: Optional[str] = None,
) -> SynthesizedKernel:
    """Synthesize page-safe 32B/iter AVX2 vpshufb nibble-LUT ASCII mask kernel.

    SysV ABI:
      * ``mode == "all_match"``:
        ``uint8_t sym(const uint8_t *ptr, size_t len)`` -> 1 if all match, else 0.
      * ``mode == "find_first_mismatch"``:
        ``size_t sym(const uint8_t *ptr, size_t len)`` -> first mismatch index or len.
    """
    lo_lut, hi_lut, invert = compile_ascii_nibble_luts(pred)
    pred_tag = hashlib.sha256(
        lo_lut + hi_lut + bytes([int(invert)]) + pred.mode.encode()
    ).hexdigest()[:10]
    sym = symbol or f"pare_avx2_ascii_{pred.mode}_{pred_tag}"

    invert_vec_insn = "    not edx\n" if invert else ""
    tail_mismatch_jcc = "jnz" if invert else "jz"

    if pred.mode == "all_match":
        abi_sig = "fn(*const u8, usize) -> u8"
        vec_mismatch_block = """.Lvec_mismatch:
    vzeroupper
    xor eax, eax
    ret"""
        all_matched_block = """.Lall_matched:
    mov eax, 1
    ret"""
        tail_mismatch_block = """.Ltail_mismatch:
    xor eax, eax
    ret"""
    else:
        abi_sig = "fn(*const u8, usize) -> usize"
        vec_mismatch_block = """.Lvec_mismatch:
    tzcnt edx, edx
    add rax, rdx
    vzeroupper
    ret"""
        all_matched_block = """.Lall_matched:
    mov rax, rsi
    ret"""
        tail_mismatch_block = """.Ltail_mismatch:
    ret"""

    hot_loop = f""".Lvec_loop:
    vmovdqu ymm0, [rdi + rax]
    vpand ymm1, ymm0, ymm3
    vpsrlw ymm2, ymm0, 4
    vpand ymm2, ymm2, ymm3
    vpshufb ymm1, ymm4, ymm1
    vpshufb ymm2, ymm5, ymm2
    vpand ymm1, ymm1, ymm2
    vpcmpeqb ymm1, ymm1, ymm6
    vpmovmskb edx, ymm1
{invert_vec_insn}    test edx, edx
    jne .Lvec_mismatch
    add rax, 32
    cmp rax, r8
    jbe .Lvec_loop
.Lvec_mismatch:"""

    mask0f_bytes = ", ".join(["0x0f"] * 16)
    lo_bytes = ", ".join(f"0x{b:02x}" for b in lo_lut)
    hi_bytes = ", ".join(f"0x{b:02x}" for b in hi_lut)

    asm_source = f"""    xor eax, eax
    cmp rsi, 32
    jb .Ltail_check
    lea r8, [rsi - 32]
    vbroadcasti128 ymm3, xmmword ptr [rip + __pare_mask_0f]
    vbroadcasti128 ymm4, xmmword ptr [rip + __pare_lo_lut]
    vbroadcasti128 ymm5, xmmword ptr [rip + __pare_hi_lut]
    vpxor ymm6, ymm6, ymm6
    .p2align 4
.Lvec_loop:
    vmovdqu ymm0, [rdi + rax]
    vpand ymm1, ymm0, ymm3
    vpsrlw ymm2, ymm0, 4
    vpand ymm2, ymm2, ymm3
    vpshufb ymm1, ymm4, ymm1
    vpshufb ymm2, ymm5, ymm2
    vpand ymm1, ymm1, ymm2
    vpcmpeqb ymm1, ymm1, ymm6
    vpmovmskb edx, ymm1
{invert_vec_insn}    test edx, edx
    jne .Lvec_mismatch
    add rax, 32
    cmp rax, r8
    jbe .Lvec_loop
    vzeroupper
.Ltail_check:
    cmp rax, rsi
    jae .Lall_matched
    lea r9, [rip + __pare_lo_lut]
    lea r10, [rip + __pare_hi_lut]
.Ltail_loop:
    movzx ecx, byte ptr [rdi + rax]
    mov edx, ecx
    and edx, 15
    shr ecx, 4
    movzx edx, byte ptr [r9 + rdx]
    movzx ecx, byte ptr [r10 + rcx]
    test edx, ecx
    {tail_mismatch_jcc} .Ltail_mismatch
    inc rax
    cmp rax, rsi
    jb .Ltail_loop
{all_matched_block}
{tail_mismatch_block}
{vec_mismatch_block}
__pare_code_end:
    .p2align 4
__pare_mask_0f:
    .byte {mask0f_bytes}
__pare_lo_lut:
    .byte {lo_bytes}
__pare_hi_lut:
    .byte {hi_bytes}
"""
    code, offsets = _assemble_text(sym, asm_source)
    code_end = offsets.get("__pare_code_end", len(code) - 48)
    kernel = SynthesizedKernel(
        family="avx2_ascii_mask",
        symbol=sym,
        abi_sig=abi_sig,
        required_features=REQUIRED_FEATURES["avx2_ascii_mask"],
        asm_source=asm_source,
        hot_loop_asm=hot_loop,
        code_bytes=code,
        code_sha256=hashlib.sha256(code).hexdigest(),
        text_offset_map=offsets,
        metadata={
            "mode": pred.mode,
            "ascii_bits": hex(pred.ascii_bits),
            "non_ascii_match": pred.non_ascii_match,
            "lo_lut_hex": lo_lut.hex(),
            "hi_lut_hex": hi_lut.hex(),
            "invert": invert,
            "code_end": code_end,
            "data_tables": {
                "__pare_mask_0f": (offsets.get("__pare_mask_0f"), bytes([0x0F] * 16)),
                "__pare_lo_lut": (offsets.get("__pare_lo_lut"), lo_lut),
                "__pare_hi_lut": (offsets.get("__pare_hi_lut"), hi_lut),
            },
        },
    )
    kernel.decode_instructions(code_end=code_end)
    return kernel
