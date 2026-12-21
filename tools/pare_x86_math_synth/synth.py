"""Formal x86-64 machine-code synthesizers for wide-math, PCLMULQDQ CRC, and AVX2 integer dot.

Every synthesized kernel is assembled into position-independent raw x86-64 machine
code bytes (`.text` only, RIP-relative embedded constants where needed, zero external
relocations), strictly SysV AMD64 ABI compliant, strictly page-safe (never reads past
`ptr + len`), and emits `vzeroupper` on every exit touching 256-bit YMM registers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
import subprocess
import tempfile
from typing import Dict, Optional, Tuple

from .gf2_math import (
    compute_crc32_fold_constants,
    compute_crc64_fold_constants,
)


@dataclass(frozen=True)
class MathKernel:
    """An assembled x86-64 synthesized kernel ready for SMT, AnTT, uiCA, and execution."""

    family: str
    symbol: str
    required_features: Tuple[str, ...]
    unroll_factor: int
    elements_per_iter: int
    asm_source: str
    hot_loop_asm: str
    code_bytes: bytes
    code_sha256: str
    label_offsets: Dict[str, int] = field(default_factory=dict)
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_rust_global_asm(self) -> str:
        """Emit a self-contained Rust `core::arch::global_asm!` embedding raw verified bytes."""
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


def _mk_kernel(
    family: str,
    symbol: str,
    required_features: Tuple[str, ...],
    unroll_factor: int,
    elements_per_iter: int,
    asm_source: str,
    hot_loop_asm: str,
    metadata: Optional[Dict[str, object]] = None,
) -> MathKernel:
    code, offsets = _assemble_text(symbol, asm_source)
    return MathKernel(
        family=family,
        symbol=symbol,
        required_features=required_features,
        unroll_factor=unroll_factor,
        elements_per_iter=elements_per_iter,
        asm_source=asm_source,
        hot_loop_asm=hot_loop_asm,
        code_bytes=code,
        code_sha256=hashlib.sha256(code).hexdigest(),
        label_offsets=offsets,
        metadata=dict(metadata or {}),
    )


# ===========================================================================
# Family 1: Complete Multi-Limb Carry/Borrow Arithmetic (u32 & u64)
# ===========================================================================

def synth_adx_sub_borrow_u64(
    unroll: int = 8,
    symbol: Optional[str] = None,
) -> MathKernel:
    """Synthesize zero-spill multi-limb u64 borrow-sub (`dst[i] -= src[i] + borrow`).

    Uses `sbb` + `lea` + CF-preserving `dec` (and `jrcxz` for tail entry) so the
    borrow bit stays live in `CF` across ALL iterations with ZERO `setb`/`add 0xff`
    spills and ZERO callee-saved register pushes!

    SysV ABI:
      `uint64_t sym(uint64_t *dst, const uint64_t *src, size_t len, uint64_t borrow_in)`
      rdi=dst, rsi=src, rdx=len, rcx=borrow_in -> rax=borrow_out (0 or 1).
    """
    if unroll not in (4, 8):
        raise ValueError(f"unsupported unroll {unroll}; expected 4 or 8")
    sym = symbol or f"pare_adx_sub_borrow_u64_u{unroll}"
    shift = 3 if unroll == 8 else 2
    mask = unroll - 1
    regs = ("rax", "r10", "r11", "r9")

    loop_lines = [".Lloop:"]
    for i in range(unroll):
        reg = regs[i % len(regs)]
        off = f" + {8 * i}" if i > 0 else ""
        loop_lines.append(f"    mov {reg}, [rdi{off}]")
        loop_lines.append(f"    sbb {reg}, [rsi{off}]")
        loop_lines.append(f"    mov [rdi{off}], {reg}")
    loop_lines.append(f"    lea rdi, [rdi + {8 * unroll}]")
    loop_lines.append(f"    lea rsi, [rsi + {8 * unroll}]")
    loop_lines.append("    dec r8")
    loop_lines.append("    jne .Lloop")
    hot_loop = "\n".join(loop_lines)

    asm_source = f"""    mov r9, rcx
    mov r8, rdx
    shr r8, {shift}
    mov rcx, rdx
    and rcx, {mask}
    test r8, r8
    je .Ltail_setup
    neg r9
{hot_loop}
    jrcxz .Ldone
.Ltail:
    mov rax, [rdi]
    sbb rax, [rsi]
    mov [rdi], rax
    lea rdi, [rdi + 8]
    lea rsi, [rsi + 8]
    dec rcx
    jne .Ltail
.Ldone:
    setc al
    movzx eax, al
    ret
.Ltail_setup:
    neg r9
    jrcxz .Ldone
    jmp .Ltail"""

    return _mk_kernel(
        family="adx_sub_borrow_u64",
        symbol=sym,
        required_features=(),
        unroll_factor=unroll,
        elements_per_iter=unroll,
        asm_source=asm_source,
        hot_loop_asm=hot_loop,
        metadata={"limb_bits": 64, "op": "sub_borrow", "out_of_place": False},
    )


def synth_adx_sub_borrow_u32(
    unroll: int = 8,
    symbol: Optional[str] = None,
) -> MathKernel:
    """Synthesize zero-spill multi-limb u32 borrow-sub (`dst[i] -= src[i] + borrow`)."""
    if unroll not in (4, 8):
        raise ValueError(f"unsupported unroll {unroll}; expected 4 or 8")
    sym = symbol or f"pare_adx_sub_borrow_u32_u{unroll}"
    shift = 3 if unroll == 8 else 2
    mask = unroll - 1
    regs = ("eax", "r10d", "r11d", "r9d")

    loop_lines = [".Lloop:"]
    for i in range(unroll):
        reg = regs[i % len(regs)]
        off = f" + {4 * i}" if i > 0 else ""
        loop_lines.append(f"    mov {reg}, [rdi{off}]")
        loop_lines.append(f"    sbb {reg}, [rsi{off}]")
        loop_lines.append(f"    mov [rdi{off}], {reg}")
    loop_lines.append(f"    lea rdi, [rdi + {4 * unroll}]")
    loop_lines.append(f"    lea rsi, [rsi + {4 * unroll}]")
    loop_lines.append("    dec r8")
    loop_lines.append("    jne .Lloop")
    hot_loop = "\n".join(loop_lines)

    asm_source = f"""    mov r9d, ecx
    mov r8, rdx
    shr r8, {shift}
    mov rcx, rdx
    and rcx, {mask}
    test r8, r8
    je .Ltail_setup
    neg r9d
{hot_loop}
    jrcxz .Ldone
.Ltail:
    mov eax, [rdi]
    sbb eax, [rsi]
    mov [rdi], eax
    lea rdi, [rdi + 4]
    lea rsi, [rsi + 4]
    dec rcx
    jne .Ltail
.Ldone:
    setc al
    movzx eax, al
    ret
.Ltail_setup:
    neg r9d
    jrcxz .Ldone
    jmp .Ltail"""

    return _mk_kernel(
        family="adx_sub_borrow_u32",
        symbol=sym,
        required_features=(),
        unroll_factor=unroll,
        elements_per_iter=unroll,
        asm_source=asm_source,
        hot_loop_asm=hot_loop,
        metadata={"limb_bits": 32, "op": "sub_borrow", "out_of_place": False},
    )


def synth_adx_add_carry_u32(
    unroll: int = 8,
    symbol: Optional[str] = None,
) -> MathKernel:
    """Synthesize zero-spill multi-limb u32 ADX carry-add (`dst[i] += src[i] + carry`)."""
    if unroll not in (4, 8):
        raise ValueError(f"unsupported unroll {unroll}; expected 4 or 8")
    sym = symbol or f"pare_adx_add_carry_u32_u{unroll}"
    shift = 3 if unroll == 8 else 2
    mask = unroll - 1
    regs = ("eax", "r10d", "r11d", "r9d")

    loop_lines = [".Lloop:"]
    for i in range(unroll):
        reg = regs[i % len(regs)]
        off = f" + {4 * i}" if i > 0 else ""
        loop_lines.append(f"    mov {reg}, [rdi{off}]")
        loop_lines.append(f"    adcx {reg}, [rsi{off}]")
        loop_lines.append(f"    mov [rdi{off}], {reg}")
    loop_lines.append(f"    lea rdi, [rdi + {4 * unroll}]")
    loop_lines.append(f"    lea rsi, [rsi + {4 * unroll}]")
    loop_lines.append("    dec r8")
    loop_lines.append("    jne .Lloop")
    hot_loop = "\n".join(loop_lines)

    asm_source = f"""    mov r9d, ecx
    mov r8, rdx
    shr r8, {shift}
    mov rcx, rdx
    and rcx, {mask}
    test r8, r8
    je .Ltail_setup
    neg r9d
{hot_loop}
    jrcxz .Ldone
.Ltail:
    mov eax, [rdi]
    adcx eax, [rsi]
    mov [rdi], eax
    lea rdi, [rdi + 4]
    lea rsi, [rsi + 4]
    dec rcx
    jne .Ltail
.Ldone:
    setc al
    movzx eax, al
    ret
.Ltail_setup:
    neg r9d
    jrcxz .Ldone
    jmp .Ltail"""

    return _mk_kernel(
        family="adx_add_carry_u32",
        symbol=sym,
        required_features=("adx",),
        unroll_factor=unroll,
        elements_per_iter=unroll,
        asm_source=asm_source,
        hot_loop_asm=hot_loop,
        metadata={"limb_bits": 32, "op": "add_carry", "out_of_place": False},
    )


def synth_adx_mul_acc_u32(
    unroll: int = 8,
    symbol: Optional[str] = None,
) -> MathKernel:
    """Synthesize Dual-Carry-Chain 32-bit ADX/BMI2 (`mulx + adcx + adox`) multiply-accumulate.

    SysV ABI:
      `uint32_t sym(uint32_t *acc, const uint32_t *b, uint32_t c, size_t len, uint32_t carry_in)`
      rdi=acc, rsi=b, edx=c, rcx=len, r8d=carry_in -> eax=carry_out.
    """
    if unroll not in (4, 8):
        raise ValueError(f"unsupported unroll {unroll}; expected 4 or 8")
    sym = symbol or f"pare_adx_mul_acc_u32_u{unroll}"
    shift = 3 if unroll == 8 else 2
    mask = unroll - 1

    if unroll == 8:
        hot_loop = """.Lloop:
    mulx r9d, r8d, [rsi]
    mulx r10d, r12d, [rsi + 4]
    adcx r8d, r15d
    adox r8d, [rdi]
    mov [rdi], r8d
    mulx r14d, r13d, [rsi + 8]
    adcx r12d, r9d
    adox r12d, [rdi + 4]
    mov [rdi + 4], r12d
    mulx r15d, r9d, [rsi + 12]
    adcx r13d, r10d
    adox r13d, [rdi + 8]
    mov [rdi + 8], r13d
    mulx r10d, r8d, [rsi + 16]
    adcx r9d, r14d
    adox r9d, [rdi + 12]
    mov [rdi + 12], r9d
    mulx r14d, r12d, [rsi + 20]
    adcx r8d, r15d
    adox r8d, [rdi + 16]
    mov [rdi + 16], r8d
    mulx r15d, r13d, [rsi + 24]
    adcx r12d, r10d
    adox r12d, [rdi + 20]
    mov [rdi + 20], r12d
    mulx r9d, r10d, [rsi + 28]
    adcx r13d, r14d
    adox r13d, [rdi + 24]
    mov [rdi + 24], r13d
    adcx r10d, r15d
    adox r10d, [rdi + 28]
    mov [rdi + 28], r10d
    mov r15d, r9d
    adcx r15d, r11d
    adox r15d, r11d
    lea rsi, [rsi + 32]
    lea rdi, [rdi + 32]
    dec rcx
    jne .Lloop"""
    else:
        hot_loop = """.Lloop:
    mulx r9d, r8d, [rsi]
    mulx r10d, r12d, [rsi + 4]
    adcx r8d, r15d
    adox r8d, [rdi]
    mov [rdi], r8d
    mulx r14d, r13d, [rsi + 8]
    adcx r12d, r9d
    adox r12d, [rdi + 4]
    mov [rdi + 4], r12d
    mulx r15d, r9d, [rsi + 12]
    adcx r13d, r10d
    adox r13d, [rdi + 8]
    mov [rdi + 8], r13d
    adcx r9d, r14d
    adox r9d, [rdi + 12]
    mov [rdi + 12], r9d
    adcx r15d, r11d
    adox r15d, r11d
    lea rsi, [rsi + 16]
    lea rdi, [rdi + 16]
    dec rcx
    jne .Lloop"""

    asm_source = f"""    test rcx, rcx
    jne .Lnonempty
    mov eax, r8d
    ret
.Lnonempty:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15d, r8d
    mov rbx, rcx
    shr rcx, {shift}
    and rbx, {mask}
    xor r11d, r11d
    test rcx, rcx
    je .Ltail_check
{hot_loop}
.Ltail_check:
    test rbx, rbx
    je .Ldone
.Ltail:
    mulx r9d, r8d, [rsi]
    adcx r8d, r15d
    adox r8d, [rdi]
    mov [rdi], r8d
    mov r15d, r9d
    adcx r15d, r11d
    adox r15d, r11d
    lea rsi, [rsi + 4]
    lea rdi, [rdi + 4]
    dec rbx
    jne .Ltail
.Ldone:
    mov eax, r15d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret"""

    return _mk_kernel(
        family="adx_mul_acc_u32",
        symbol=sym,
        required_features=("bmi2", "adx"),
        unroll_factor=unroll,
        elements_per_iter=unroll,
        asm_source=asm_source,
        hot_loop_asm=hot_loop,
        metadata={"limb_bits": 32, "op": "mul_acc", "out_of_place": False},
    )


def synth_adx_3slice_carry_op(
    op: str = "add",
    limb_bits: int = 64,
    unroll: int = 8,
    symbol: Optional[str] = None,
) -> MathKernel:
    """Synthesize out-of-place 3-slice carry-add or borrow-sub (`out[i] = a[i] +- b[i] +- c`).

    SysV ABI:
      `uint{W}_t sym(uint{W}_t *out, const uint{W}_t *a, const uint{W}_t *b, size_t len, uint{W}_t carry_in)`
      rdi=out, rsi=a, rdx=b, rcx=len, r8=carry_in -> rax=carry_out (0 or 1).
    """
    if op not in ("add", "sub"):
        raise ValueError(f"unsupported op {op!r}; expected 'add' or 'sub'")
    if limb_bits not in (32, 64):
        raise ValueError(f"unsupported limb_bits {limb_bits}; expected 32 or 64")
    if unroll not in (4, 8):
        raise ValueError(f"unsupported unroll {unroll}; expected 4 or 8")

    family = f"adx_{'add_carry' if op == 'add' else 'sub_borrow'}_3slice_u{limb_bits}"
    sym = symbol or f"pare_{family}_u{unroll}"
    shift = 3 if unroll == 8 else 2
    mask = unroll - 1
    stride = limb_bits // 8
    insn = "adcx" if op == "add" else "sbb"
    req = ("adx",) if op == "add" else ()

    if limb_bits == 64:
        regs = ("rax", "r10", "r11")
        tail_reg = "rax"
        neg_op = "neg r8"
    else:
        regs = ("eax", "r10d", "r11d")
        tail_reg = "eax"
        neg_op = "neg r8d"

    loop_lines = [".Lloop:"]
    for i in range(unroll):
        reg = regs[i % len(regs)]
        off = f" + {stride * i}" if i > 0 else ""
        loop_lines.append(f"    mov {reg}, [rsi{off}]")
        loop_lines.append(f"    {insn} {reg}, [rdx{off}]")
        loop_lines.append(f"    mov [rdi{off}], {reg}")
    loop_lines.append(f"    lea rdi, [rdi + {stride * unroll}]")
    loop_lines.append(f"    lea rsi, [rsi + {stride * unroll}]")
    loop_lines.append(f"    lea rdx, [rdx + {stride * unroll}]")
    loop_lines.append("    dec r9")
    loop_lines.append("    jne .Lloop")
    hot_loop = "\n".join(loop_lines)

    asm_source = f"""    mov r9, rcx
    shr r9, {shift}
    and rcx, {mask}
    test r9, r9
    je .Ltail_setup
    {neg_op}
{hot_loop}
    jrcxz .Ldone
.Ltail:
    mov {tail_reg}, [rsi]
    {insn} {tail_reg}, [rdx]
    mov [rdi], {tail_reg}
    lea rdi, [rdi + {stride}]
    lea rsi, [rsi + {stride}]
    lea rdx, [rdx + {stride}]
    dec rcx
    jne .Ltail
.Ldone:
    setc al
    movzx eax, al
    ret
.Ltail_setup:
    {neg_op}
    jrcxz .Ldone
    jmp .Ltail"""

    return _mk_kernel(
        family=family,
        symbol=sym,
        required_features=req,
        unroll_factor=unroll,
        elements_per_iter=unroll,
        asm_source=asm_source,
        hot_loop_asm=hot_loop,
        metadata={"limb_bits": limb_bits, "op": op, "out_of_place": True},
    )


def synth_comba_2x_mul_acc_u64(
    unroll: int = 4,
    symbol: Optional[str] = None,
) -> MathKernel:
    """Synthesize 2x-blocked Comba (`mulx + adcx + adox`) multi-limb schoolbook/squaring step.

    Computes in a SINGLE memory pass over `acc[0..len]` and `b[0..len]`:
      `acc_new[0..len] + (rax + rdx * 2^64) * 2^(64*len)
          = acc_old[0..len] + b[0..len] * (c0 + c1 * 2^64)`

    SysV ABI:
      `__uint128_t sym(uint64_t *acc, const uint64_t *b, uint64_t c0, uint64_t c1, size_t len)`
      rdi=acc, rsi=b, rdx=c0, rcx=c1, r8=len -> rax=carry_lo, rdx=carry_hi.
    """
    if unroll not in (2, 4):
        raise ValueError(f"unsupported unroll {unroll}; expected 2 or 4")
    sym = symbol or f"pare_comba_2x_mul_acc_u64_u{unroll}"
    shift = 2 if unroll == 4 else 1
    mask = unroll - 1

    def emit_step(idx: int) -> str:
        off = f" + {8 * idx}" if idx > 0 else ""
        return (
            f"    mov rdx, [rsi{off}]\n"
            f"    mulx r9, r12, r10\n"
            f"    mulx r13, rax, r11\n"
            f"    adcx r12, [rdi{off}]\n"
            f"    adox r12, r14\n"
            f"    mov [rdi{off}], r12\n"
            f"    adcx r9, r15\n"
            f"    adox r9, rax\n"
            f"    adcx r13, rbp\n"
            f"    adox r13, rbp\n"
            f"    mov r14, r9\n"
            f"    mov r15, r13"
        )

    loop_body = "\n".join(emit_step(i) for i in range(unroll))
    hot_loop = (
        ".Lloop:\n"
        + loop_body
        + f"\n    lea rdi, [rdi + {8 * unroll}]\n"
        + f"    lea rsi, [rsi + {8 * unroll}]\n"
        + "    dec r8\n"
        + "    jne .Lloop"
    )

    asm_source = f"""    test r8, r8
    jne .Lnonempty
    xor eax, eax
    xor edx, edx
    ret
.Lnonempty:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r10, rdx
    mov r11, rcx
    mov rbx, r8
    shr r8, {shift}
    and rbx, {mask}
    xor r14d, r14d
    xor r15d, r15d
    xor ebp, ebp
    test r8, r8
    je .Ltail_check
{hot_loop}
.Ltail_check:
    test rbx, rbx
    je .Ldone
.Ltail:
{emit_step(0)}
    lea rdi, [rdi + 8]
    lea rsi, [rsi + 8]
    dec rbx
    jne .Ltail
.Ldone:
    mov rax, r14
    mov rdx, r15
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret"""

    return _mk_kernel(
        family="comba_2x_mul_acc_u64",
        symbol=sym,
        required_features=("bmi2", "adx"),
        unroll_factor=unroll,
        elements_per_iter=unroll,
        asm_source=asm_source,
        hot_loop_asm=hot_loop,
        metadata={"limb_bits": 64, "op": "comba_2x_mul_acc", "scalar_width": 2},
    )


# ===========================================================================
# Family 2: General Symbolic PCLMULQDQ / VPCLMULQDQ CRC Folding Synthesizers
# ===========================================================================

def synth_pclmul_crc32_reflected(
    poly_ref: int,
    *,
    use_vpclmul: bool = False,
    symbol: Optional[str] = None,
) -> MathKernel:
    """Synthesize a page-safe 64B/iter (PCLMULQDQ) or 128B/iter (VPCLMULQDQ) reflected CRC32 kernel."""
    consts = compute_crc32_fold_constants(poly_ref, reflected=True)
    poly_u32 = consts.poly & 0xFFFFFFFF
    mode = "vpclmul128" if use_vpclmul else "pclmul64"
    sym = symbol or f"pare_{mode}_crc32_ref_{poly_u32:08x}"

    if not use_vpclmul:
        hot_loop = """.Lloop64:
    movdqa xmm5, xmm0
    pclmulqdq xmm0, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm0, xmm5
    movdqu xmm6, [rsi]
    pxor xmm0, xmm6

    movdqa xmm5, xmm1
    pclmulqdq xmm1, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm1, xmm5
    movdqu xmm6, [rsi + 16]
    pxor xmm1, xmm6

    movdqa xmm5, xmm2
    pclmulqdq xmm2, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm2, xmm5
    movdqu xmm6, [rsi + 32]
    pxor xmm2, xmm6

    movdqa xmm5, xmm3
    pclmulqdq xmm3, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm3, xmm5
    movdqu xmm6, [rsi + 48]
    pxor xmm3, xmm6

    add rsi, 64
    sub rdx, 64
    cmp rdx, 64
    jae .Lloop64"""

        asm_source = f"""    mov eax, edi
    cmp rdx, 16
    jb .Lscalar_tail
    movd xmm7, eax
    cmp rdx, 64
    jb .Linit16

    movdqu xmm0, [rsi]
    pxor xmm0, xmm7
    movdqu xmm1, [rsi + 16]
    movdqu xmm2, [rsi + 32]
    movdqu xmm3, [rsi + 48]
    add rsi, 64
    sub rdx, 64
    cmp rdx, 64
    jb .Lfold64_to_16
    movdqa xmm4, [rip + .Lk512]
{hot_loop}
.Lfold64_to_16:
    movdqa xmm4, [rip + .Lk128]
    movdqa xmm5, xmm0
    pclmulqdq xmm0, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm0, xmm5
    pxor xmm1, xmm0

    movdqa xmm5, xmm1
    pclmulqdq xmm1, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm1, xmm5
    pxor xmm2, xmm1

    movdqa xmm5, xmm2
    pclmulqdq xmm2, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm2, xmm5
    pxor xmm3, xmm2
    movdqa xmm0, xmm3
    jmp .Lloop16_check

.Linit16:
    movdqu xmm0, [rsi]
    pxor xmm0, xmm7
    add rsi, 16
    sub rdx, 16
    movdqa xmm4, [rip + .Lk128]

.Lloop16_check:
    cmp rdx, 16
    jb .Lbarrett
.Lloop16:
    movdqa xmm5, xmm0
    pclmulqdq xmm0, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm0, xmm5
    movdqu xmm6, [rsi]
    pxor xmm0, xmm6
    add rsi, 16
    sub rdx, 16
    cmp rdx, 16
    jae .Lloop16

.Lbarrett:
    movdqa xmm1, xmm0
    psrldq xmm1, 8
    pclmulqdq xmm0, xmm4, 0x10
    pxor xmm0, xmm1

    movdqa xmm1, xmm0
    psrldq xmm1, 4
    pand xmm0, [rip + .Lmask32]
    pclmulqdq xmm0, [rip + .Lk64], 0x00
    pxor xmm0, xmm1

    movdqa xmm4, [rip + .Lbarrett_consts]
    movdqa xmm1, xmm0
    pand xmm0, [rip + .Lmask32]
    pclmulqdq xmm0, xmm4, 0x00
    pand xmm0, [rip + .Lmask32]
    pclmulqdq xmm0, xmm4, 0x10
    pxor xmm0, xmm1
    pextrd eax, xmm0, 1

.Lscalar_tail:
    test rdx, rdx
    je .Lret
    mov r8d, 0x{poly_u32:08x}
.Lbyte_loop:
    movzx ecx, byte ptr [rsi]
    xor eax, ecx
    mov r9d, 8
.Lbit_loop:
    mov ecx, eax
    shr eax, 1
    and ecx, 1
    neg ecx
    and ecx, r8d
    xor eax, ecx
    dec r9d
    jne .Lbit_loop
    inc rsi
    dec rdx
    jne .Lbyte_loop
.Lret:
    ret

    .p2align 4
.Lk512:
    .quad 0x{consts.rk512_lo:016x}
    .quad 0x{consts.rk512_hi:016x}
.Lk128:
    .quad 0x{consts.rk128_lo:016x}
    .quad 0x{consts.rk128_hi:016x}
.Lk64:
    .quad 0x{consts.rk64:016x}
    .quad 0x0000000000000000
.Lbarrett_consts:
    .quad 0x{consts.mu:016x}
    .quad 0x{consts.poly_barrett:016x}
.Lmask32:
    .quad 0x00000000ffffffff
    .quad 0x0000000000000000"""

        return _mk_kernel(
            family="pclmul_crc32_reflected",
            symbol=sym,
            required_features=("sse4.1", "pclmulqdq"),
            unroll_factor=4,
            elements_per_iter=64,
            asm_source=asm_source,
            hot_loop_asm=hot_loop,
            metadata={
                "poly": poly_u32,
                "reflected": True,
                "bits": 32,
                "use_vpclmul": False,
                "constants": consts.__dict__,
            },
        )
    else:
        hot_loop = """.Lloop128:
    vpclmulqdq ymm5, ymm0, ymm4, 0x00
    vpclmulqdq ymm0, ymm0, ymm4, 0x11
    vpxor ymm0, ymm0, ymm5
    vpxor ymm0, ymm0, [rsi]

    vpclmulqdq ymm5, ymm1, ymm4, 0x00
    vpclmulqdq ymm1, ymm1, ymm4, 0x11
    vpxor ymm1, ymm1, ymm5
    vpxor ymm1, ymm1, [rsi + 32]

    vpclmulqdq ymm5, ymm2, ymm4, 0x00
    vpclmulqdq ymm2, ymm2, ymm4, 0x11
    vpxor ymm2, ymm2, ymm5
    vpxor ymm2, ymm2, [rsi + 64]

    vpclmulqdq ymm5, ymm3, ymm4, 0x00
    vpclmulqdq ymm3, ymm3, ymm4, 0x11
    vpxor ymm3, ymm3, ymm5
    vpxor ymm3, ymm3, [rsi + 96]

    add rsi, 128
    sub rdx, 128
    cmp rdx, 128
    jae .Lloop128"""

        asm_source = f"""    mov eax, edi
    cmp rdx, 16
    jb .Lscalar_tail
    vmovd xmm7, eax
    cmp rdx, 128
    jb .Ltry64

    vmovdqu ymm0, [rsi]
    vpxor ymm0, ymm0, ymm7
    vmovdqu ymm1, [rsi + 32]
    vmovdqu ymm2, [rsi + 64]
    vmovdqu ymm3, [rsi + 96]
    add rsi, 128
    sub rdx, 128
    cmp rdx, 128
    jb .Lfold128_to_64
    vbroadcasti128 ymm4, [rip + .Lk1024]
{hot_loop}
.Lfold128_to_64:
    vbroadcasti128 ymm4, [rip + .Lk512]
    vpclmulqdq ymm5, ymm0, ymm4, 0x00
    vpclmulqdq ymm0, ymm0, ymm4, 0x11
    vpxor ymm0, ymm0, ymm5
    vpxor ymm2, ymm2, ymm0

    vpclmulqdq ymm5, ymm1, ymm4, 0x00
    vpclmulqdq ymm1, ymm1, ymm4, 0x11
    vpxor ymm1, ymm1, ymm5
    vpxor ymm3, ymm3, ymm1

    vextracti128 xmm1, ymm2, 1
    vmovdqa xmm0, xmm2
    vextracti128 xmm2, ymm3, 1
    vmovdqa xmm5, xmm3
    vmovdqa xmm3, xmm2
    vmovdqa xmm2, xmm5
    jmp .Lfold64_to_16

.Ltry64:
    cmp rdx, 64
    jb .Linit16
    vmovdqu xmm0, [rsi]
    vpxor xmm0, xmm0, xmm7
    vmovdqu xmm1, [rsi + 16]
    vmovdqu xmm2, [rsi + 32]
    vmovdqu xmm3, [rsi + 48]
    add rsi, 64
    sub rdx, 64

.Lfold64_to_16:
    vmovdqa xmm4, [rip + .Lk128]
    vpclmulqdq xmm5, xmm0, xmm4, 0x00
    vpclmulqdq xmm0, xmm0, xmm4, 0x11
    vpxor xmm0, xmm0, xmm5
    vpxor xmm1, xmm1, xmm0

    vpclmulqdq xmm5, xmm1, xmm4, 0x00
    vpclmulqdq xmm1, xmm1, xmm4, 0x11
    vpxor xmm1, xmm1, xmm5
    vpxor xmm2, xmm2, xmm1

    vpclmulqdq xmm5, xmm2, xmm4, 0x00
    vpclmulqdq xmm2, xmm2, xmm4, 0x11
    vpxor xmm2, xmm2, xmm5
    vpxor xmm0, xmm3, xmm2
    jmp .Lloop16_check

.Linit16:
    vmovdqu xmm0, [rsi]
    vpxor xmm0, xmm0, xmm7
    add rsi, 16
    sub rdx, 16
    vmovdqa xmm4, [rip + .Lk128]

.Lloop16_check:
    cmp rdx, 16
    jb .Lbarrett
.Lloop16:
    vpclmulqdq xmm5, xmm0, xmm4, 0x00
    vpclmulqdq xmm0, xmm0, xmm4, 0x11
    vpxor xmm0, xmm0, xmm5
    vpxor xmm0, xmm0, [rsi]
    add rsi, 16
    sub rdx, 16
    cmp rdx, 16
    jae .Lloop16

.Lbarrett:
    vpsrldq xmm1, xmm0, 8
    vpclmulqdq xmm0, xmm0, xmm4, 0x10
    vpxor xmm0, xmm0, xmm1

    vpsrldq xmm1, xmm0, 4
    vpand xmm0, xmm0, [rip + .Lmask32]
    vpclmulqdq xmm0, xmm0, [rip + .Lk64], 0x00
    vpxor xmm0, xmm0, xmm1

    vmovdqa xmm4, [rip + .Lbarrett_consts]
    vpand xmm2, xmm0, [rip + .Lmask32]
    vpclmulqdq xmm2, xmm2, xmm4, 0x00
    vpand xmm2, xmm2, [rip + .Lmask32]
    vpclmulqdq xmm2, xmm2, xmm4, 0x10
    vpxor xmm0, xmm0, xmm2
    vpextrd eax, xmm0, 1
    vzeroupper

.Lscalar_tail:
    test rdx, rdx
    je .Lret
    mov r8d, 0x{poly_u32:08x}
.Lbyte_loop:
    movzx ecx, byte ptr [rsi]
    xor eax, ecx
    mov r9d, 8
.Lbit_loop:
    mov ecx, eax
    shr eax, 1
    and ecx, 1
    neg ecx
    and ecx, r8d
    xor eax, ecx
    dec r9d
    jne .Lbit_loop
    inc rsi
    dec rdx
    jne .Lbyte_loop
.Lret:
    ret

    .p2align 5
.Lk1024:
    .quad 0x{consts.rk1024_lo:016x}
    .quad 0x{consts.rk1024_hi:016x}
.Lk512:
    .quad 0x{consts.rk512_lo:016x}
    .quad 0x{consts.rk512_hi:016x}
.Lk128:
    .quad 0x{consts.rk128_lo:016x}
    .quad 0x{consts.rk128_hi:016x}
.Lk64:
    .quad 0x{consts.rk64:016x}
    .quad 0x0000000000000000
.Lbarrett_consts:
    .quad 0x{consts.mu:016x}
    .quad 0x{consts.poly_barrett:016x}
.Lmask32:
    .quad 0x00000000ffffffff
    .quad 0x0000000000000000"""

        return _mk_kernel(
            family="vpclmul_crc32_reflected",
            symbol=sym,
            required_features=("avx2", "vpclmulqdq"),
            unroll_factor=4,
            elements_per_iter=128,
            asm_source=asm_source,
            hot_loop_asm=hot_loop,
            metadata={
                "poly": poly_u32,
                "reflected": True,
                "bits": 32,
                "use_vpclmul": True,
                "constants": consts.__dict__,
            },
        )


def synth_pclmul_crc32_normal(
    poly_norm: int,
    *,
    use_vpclmul: bool = False,
    symbol: Optional[str] = None,
) -> MathKernel:
    """Synthesize a page-safe 64B/iter (PCLMULQDQ) or 128B/iter (VPCLMULQDQ) normal (MSB-first) CRC32 kernel."""
    consts = compute_crc32_fold_constants(poly_norm, reflected=False)
    poly_u32 = consts.poly & 0xFFFFFFFF
    mode = "vpclmul128" if use_vpclmul else "pclmul64"
    sym = symbol or f"pare_{mode}_crc32_norm_{poly_u32:08x}"

    if not use_vpclmul:
        hot_loop = """.Lloop64:
    movdqa xmm5, xmm0
    pclmulqdq xmm0, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm0, xmm5
    movdqu xmm6, [rsi]
    pshufb xmm6, xmm7
    pxor xmm0, xmm6

    movdqa xmm5, xmm1
    pclmulqdq xmm1, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm1, xmm5
    movdqu xmm6, [rsi + 16]
    pshufb xmm6, xmm7
    pxor xmm1, xmm6

    movdqa xmm5, xmm2
    pclmulqdq xmm2, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm2, xmm5
    movdqu xmm6, [rsi + 32]
    pshufb xmm6, xmm7
    pxor xmm2, xmm6

    movdqa xmm5, xmm3
    pclmulqdq xmm3, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm3, xmm5
    movdqu xmm6, [rsi + 48]
    pshufb xmm6, xmm7
    pxor xmm3, xmm6

    add rsi, 64
    sub rdx, 64
    cmp rdx, 64
    jae .Lloop64"""

        asm_source = f"""    mov eax, edi
    cmp rdx, 16
    jb .Lscalar_tail
    movdqa xmm7, [rip + .Lbswap128]
    movd xmm6, eax
    pslldq xmm6, 12
    cmp rdx, 64
    jb .Linit16

    movdqu xmm0, [rsi]
    pshufb xmm0, xmm7
    pxor xmm0, xmm6
    movdqu xmm1, [rsi + 16]
    pshufb xmm1, xmm7
    movdqu xmm2, [rsi + 32]
    pshufb xmm2, xmm7
    movdqu xmm3, [rsi + 48]
    pshufb xmm3, xmm7
    add rsi, 64
    sub rdx, 64
    cmp rdx, 64
    jb .Lfold64_to_16
    movdqa xmm4, [rip + .Lk512]
{hot_loop}
.Lfold64_to_16:
    movdqa xmm4, [rip + .Lk128]
    movdqa xmm5, xmm0
    pclmulqdq xmm0, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm0, xmm5
    pxor xmm1, xmm0

    movdqa xmm5, xmm1
    pclmulqdq xmm1, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm1, xmm5
    pxor xmm2, xmm1

    movdqa xmm5, xmm2
    pclmulqdq xmm2, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm2, xmm5
    pxor xmm3, xmm2
    movdqa xmm0, xmm3
    jmp .Lloop16_check

.Linit16:
    movdqu xmm0, [rsi]
    pshufb xmm0, xmm7
    pxor xmm0, xmm6
    add rsi, 16
    sub rdx, 16
    movdqa xmm4, [rip + .Lk128]

.Lloop16_check:
    cmp rdx, 16
    jb .Lbarrett
.Lloop16:
    movdqa xmm5, xmm0
    pclmulqdq xmm0, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm0, xmm5
    movdqu xmm6, [rsi]
    pshufb xmm6, xmm7
    pxor xmm0, xmm6
    add rsi, 16
    sub rdx, 16
    cmp rdx, 16
    jae .Lloop16

.Lbarrett:
    movdqa xmm4, [rip + .Lk_final]
    movdqa xmm1, xmm0
    pclmulqdq xmm0, xmm4, 0x01
    pslldq xmm1, 4
    pxor xmm0, xmm1
    pand xmm0, [rip + .Lmask96]

    movdqa xmm1, xmm0
    pand xmm1, [rip + .Lmask64]
    pclmulqdq xmm0, xmm4, 0x11
    pxor xmm0, xmm1

    movdqa xmm4, [rip + .Lbarrett_consts]
    movdqa xmm1, xmm0
    psrldq xmm0, 4
    pclmulqdq xmm0, xmm4, 0x00
    psrldq xmm0, 4
    pclmulqdq xmm0, xmm4, 0x10
    pxor xmm0, xmm1
    movd eax, xmm0

.Lscalar_tail:
    test rdx, rdx
    je .Lret
    mov r8d, 0x{poly_u32:08x}
.Lbyte_loop:
    movzx ecx, byte ptr [rsi]
    shl ecx, 24
    xor eax, ecx
    mov r9d, 8
.Lbit_loop:
    mov ecx, eax
    add eax, eax
    sar ecx, 31
    and ecx, r8d
    xor eax, ecx
    dec r9d
    jne .Lbit_loop
    inc rsi
    dec rdx
    jne .Lbyte_loop
.Lret:
    ret

    .p2align 4
.Lbswap128:
    .byte 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
.Lk512:
    .quad 0x{consts.rk512_lo:016x}
    .quad 0x{consts.rk512_hi:016x}
.Lk128:
    .quad 0x{consts.rk128_lo:016x}
    .quad 0x{consts.rk128_hi:016x}
.Lk_final:
    .quad 0x{consts.rk_top32:016x}
    .quad 0x{consts.rk64:016x}
.Lbarrett_consts:
    .quad 0x{consts.mu:016x}
    .quad 0x{consts.poly_barrett:016x}
.Lmask96:
    .quad 0xffffffffffffffff
    .quad 0x00000000ffffffff
.Lmask64:
    .quad 0xffffffffffffffff
    .quad 0x0000000000000000"""

        return _mk_kernel(
            family="pclmul_crc32_normal",
            symbol=sym,
            required_features=("ssse3", "sse4.1", "pclmulqdq"),
            unroll_factor=4,
            elements_per_iter=64,
            asm_source=asm_source,
            hot_loop_asm=hot_loop,
            metadata={
                "poly": poly_u32,
                "reflected": False,
                "bits": 32,
                "use_vpclmul": False,
                "constants": consts.__dict__,
            },
        )
    else:
        hot_loop = """.Lloop128:
    vpclmulqdq ymm5, ymm0, ymm4, 0x00
    vpclmulqdq ymm0, ymm0, ymm4, 0x11
    vpxor ymm0, ymm0, ymm5
    vmovdqu ymm6, [rsi]
    vpshufb ymm6, ymm6, ymm7
    vpxor ymm0, ymm0, ymm6

    vpclmulqdq ymm5, ymm1, ymm4, 0x00
    vpclmulqdq ymm1, ymm1, ymm4, 0x11
    vpxor ymm1, ymm1, ymm5
    vmovdqu ymm6, [rsi + 32]
    vpshufb ymm6, ymm6, ymm7
    vpxor ymm1, ymm1, ymm6

    vpclmulqdq ymm5, ymm2, ymm4, 0x00
    vpclmulqdq ymm2, ymm2, ymm4, 0x11
    vpxor ymm2, ymm2, ymm5
    vmovdqu ymm6, [rsi + 64]
    vpshufb ymm6, ymm6, ymm7
    vpxor ymm2, ymm2, ymm6

    vpclmulqdq ymm5, ymm3, ymm4, 0x00
    vpclmulqdq ymm3, ymm3, ymm4, 0x11
    vpxor ymm3, ymm3, ymm5
    vmovdqu ymm6, [rsi + 96]
    vpshufb ymm6, ymm6, ymm7
    vpxor ymm3, ymm3, ymm6

    add rsi, 128
    sub rdx, 128
    cmp rdx, 128
    jae .Lloop128"""

        asm_source = f"""    mov eax, edi
    cmp rdx, 16
    jb .Lscalar_tail
    vbroadcasti128 ymm7, [rip + .Lbswap128]
    vmovd xmm6, eax
    vpslldq xmm6, xmm6, 12
    cmp rdx, 128
    jb .Ltry64

    vmovdqu ymm0, [rsi]
    vpshufb ymm0, ymm0, ymm7
    vpxor ymm0, ymm0, ymm6
    vmovdqu ymm1, [rsi + 32]
    vpshufb ymm1, ymm1, ymm7
    vmovdqu ymm2, [rsi + 64]
    vpshufb ymm2, ymm2, ymm7
    vmovdqu ymm3, [rsi + 96]
    vpshufb ymm3, ymm3, ymm7
    add rsi, 128
    sub rdx, 128
    cmp rdx, 128
    jb .Lfold128_to_64
    vbroadcasti128 ymm4, [rip + .Lk1024]
{hot_loop}
.Lfold128_to_64:
    vbroadcasti128 ymm4, [rip + .Lk512]
    vpclmulqdq ymm5, ymm0, ymm4, 0x00
    vpclmulqdq ymm0, ymm0, ymm4, 0x11
    vpxor ymm0, ymm0, ymm5
    vpxor ymm2, ymm2, ymm0

    vpclmulqdq ymm5, ymm1, ymm4, 0x00
    vpclmulqdq ymm1, ymm1, ymm4, 0x11
    vpxor ymm1, ymm1, ymm5
    vpxor ymm3, ymm3, ymm1

    vextracti128 xmm1, ymm2, 1
    vmovdqa xmm0, xmm2
    vextracti128 xmm2, ymm3, 1
    vmovdqa xmm5, xmm3
    vmovdqa xmm3, xmm2
    vmovdqa xmm2, xmm5
    jmp .Lfold64_to_16

.Ltry64:
    cmp rdx, 64
    jb .Linit16
    vmovdqu xmm0, [rsi]
    vpshufb xmm0, xmm0, xmm7
    vpxor xmm0, xmm0, xmm6
    vmovdqu xmm1, [rsi + 16]
    vpshufb xmm1, xmm1, xmm7
    vmovdqu xmm2, [rsi + 32]
    vpshufb xmm2, xmm2, xmm7
    vmovdqu xmm3, [rsi + 48]
    vpshufb xmm3, xmm3, xmm7
    add rsi, 64
    sub rdx, 64

.Lfold64_to_16:
    vmovdqa xmm4, [rip + .Lk128]
    vpclmulqdq xmm5, xmm0, xmm4, 0x00
    vpclmulqdq xmm0, xmm0, xmm4, 0x11
    vpxor xmm0, xmm0, xmm5
    vpxor xmm1, xmm1, xmm0

    vpclmulqdq xmm5, xmm1, xmm4, 0x00
    vpclmulqdq xmm1, xmm1, xmm4, 0x11
    vpxor xmm1, xmm1, xmm5
    vpxor xmm2, xmm2, xmm1

    vpclmulqdq xmm5, xmm2, xmm4, 0x00
    vpclmulqdq xmm2, xmm2, xmm4, 0x11
    vpxor xmm2, xmm2, xmm5
    vpxor xmm0, xmm3, xmm2
    jmp .Lloop16_check

.Linit16:
    vmovdqu xmm0, [rsi]
    vpshufb xmm0, xmm0, xmm7
    vpxor xmm0, xmm0, xmm6
    add rsi, 16
    sub rdx, 16
    vmovdqa xmm4, [rip + .Lk128]

.Lloop16_check:
    cmp rdx, 16
    jb .Lbarrett
.Lloop16:
    vpclmulqdq xmm5, xmm0, xmm4, 0x00
    vpclmulqdq xmm0, xmm0, xmm4, 0x11
    vpxor xmm0, xmm0, xmm5
    vmovdqu xmm6, [rsi]
    vpshufb xmm6, xmm6, xmm7
    vpxor xmm0, xmm0, xmm6
    add rsi, 16
    sub rdx, 16
    cmp rdx, 16
    jae .Lloop16

.Lbarrett:
    vmovdqa xmm4, [rip + .Lk_final]
    vpslldq xmm1, xmm0, 4
    vpclmulqdq xmm0, xmm0, xmm4, 0x01
    vpxor xmm0, xmm0, xmm1
    vpand xmm0, xmm0, [rip + .Lmask96]

    vpand xmm1, xmm0, [rip + .Lmask64]
    vpclmulqdq xmm0, xmm0, xmm4, 0x11
    vpxor xmm0, xmm0, xmm1

    vmovdqa xmm4, [rip + .Lbarrett_consts]
    vpsrldq xmm2, xmm0, 4
    vpclmulqdq xmm2, xmm2, xmm4, 0x00
    vpsrldq xmm2, xmm2, 4
    vpclmulqdq xmm2, xmm2, xmm4, 0x10
    vpxor xmm0, xmm0, xmm2
    vmovd eax, xmm0
    vzeroupper

.Lscalar_tail:
    test rdx, rdx
    je .Lret
    mov r8d, 0x{poly_u32:08x}
.Lbyte_loop:
    movzx ecx, byte ptr [rsi]
    shl ecx, 24
    xor eax, ecx
    mov r9d, 8
.Lbit_loop:
    mov ecx, eax
    add eax, eax
    sar ecx, 31
    and ecx, r8d
    xor eax, ecx
    dec r9d
    jne .Lbit_loop
    inc rsi
    dec rdx
    jne .Lbyte_loop
.Lret:
    ret

    .p2align 5
.Lbswap128:
    .byte 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
.Lk1024:
    .quad 0x{consts.rk1024_lo:016x}
    .quad 0x{consts.rk1024_hi:016x}
.Lk512:
    .quad 0x{consts.rk512_lo:016x}
    .quad 0x{consts.rk512_hi:016x}
.Lk128:
    .quad 0x{consts.rk128_lo:016x}
    .quad 0x{consts.rk128_hi:016x}
.Lk_final:
    .quad 0x{consts.rk_top32:016x}
    .quad 0x{consts.rk64:016x}
.Lbarrett_consts:
    .quad 0x{consts.mu:016x}
    .quad 0x{consts.poly_barrett:016x}
.Lmask96:
    .quad 0xffffffffffffffff
    .quad 0x00000000ffffffff
.Lmask64:
    .quad 0xffffffffffffffff
    .quad 0x0000000000000000"""

        return _mk_kernel(
            family="vpclmul_crc32_normal",
            symbol=sym,
            required_features=("avx2", "vpclmulqdq"),
            unroll_factor=4,
            elements_per_iter=128,
            asm_source=asm_source,
            hot_loop_asm=hot_loop,
            metadata={
                "poly": poly_u32,
                "reflected": False,
                "bits": 32,
                "use_vpclmul": True,
                "constants": consts.__dict__,
            },
        )


def synth_pclmul_crc64_reflected(
    poly_ref: int,
    *,
    symbol: Optional[str] = None,
) -> MathKernel:
    """Synthesize a page-safe 64B/iter PCLMULQDQ reflected CRC64 kernel for ANY 64-bit polynomial."""
    consts = compute_crc64_fold_constants(poly_ref, reflected=True)
    poly_u64 = consts.poly & 0xFFFFFFFFFFFFFFFF
    sym = symbol or f"pare_pclmul64_crc64_ref_{poly_u64:016x}"
    has_bit63 = bool((poly_u64 >> 63) & 1)

    hot_loop = """.Lloop64:
    movdqa xmm5, xmm0
    pclmulqdq xmm0, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm0, xmm5
    movdqu xmm6, [rsi]
    pxor xmm0, xmm6

    movdqa xmm5, xmm1
    pclmulqdq xmm1, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm1, xmm5
    movdqu xmm6, [rsi + 16]
    pxor xmm1, xmm6

    movdqa xmm5, xmm2
    pclmulqdq xmm2, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm2, xmm5
    movdqu xmm6, [rsi + 32]
    pxor xmm2, xmm6

    movdqa xmm5, xmm3
    pclmulqdq xmm3, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm3, xmm5
    movdqu xmm6, [rsi + 48]
    pxor xmm3, xmm6

    add rsi, 64
    sub rdx, 64
    cmp rdx, 64
    jae .Lloop64"""

    bit63_xor = "    pxor xmm2, xmm1\n" if has_bit63 else ""

    asm_source = f"""    mov rax, rdi
    cmp rdx, 16
    jb .Lscalar_tail
    movq xmm7, rax
    cmp rdx, 64
    jb .Linit16

    movdqu xmm0, [rsi]
    pxor xmm0, xmm7
    movdqu xmm1, [rsi + 16]
    movdqu xmm2, [rsi + 32]
    movdqu xmm3, [rsi + 48]
    add rsi, 64
    sub rdx, 64
    cmp rdx, 64
    jb .Lfold64_to_16
    movdqa xmm4, [rip + .Lk512]
{hot_loop}
.Lfold64_to_16:
    movdqa xmm4, [rip + .Lk128]
    movdqa xmm5, xmm0
    pclmulqdq xmm0, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm0, xmm5
    pxor xmm1, xmm0

    movdqa xmm5, xmm1
    pclmulqdq xmm1, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm1, xmm5
    pxor xmm2, xmm1

    movdqa xmm5, xmm2
    pclmulqdq xmm2, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm2, xmm5
    pxor xmm3, xmm2
    movdqa xmm0, xmm3
    jmp .Lloop16_check

.Linit16:
    movdqu xmm0, [rsi]
    pxor xmm0, xmm7
    add rsi, 16
    sub rdx, 16
    movdqa xmm4, [rip + .Lk128]

.Lloop16_check:
    cmp rdx, 16
    jb .Lbarrett
.Lloop16:
    movdqa xmm5, xmm0
    pclmulqdq xmm0, xmm4, 0x00
    pclmulqdq xmm5, xmm4, 0x11
    pxor xmm0, xmm5
    movdqu xmm6, [rsi]
    pxor xmm0, xmm6
    add rsi, 16
    sub rdx, 16
    cmp rdx, 16
    jae .Lloop16

.Lbarrett:
    movdqa xmm1, xmm0
    psrldq xmm1, 8
    pclmulqdq xmm0, [rip + .Lk64], 0x00
    pxor xmm0, xmm1

    movdqa xmm4, [rip + .Lbarrett_consts]
    movdqa xmm1, xmm0
    pclmulqdq xmm1, xmm4, 0x00
    movdqa xmm2, xmm1
    pclmulqdq xmm2, xmm4, 0x10
    psrldq xmm2, 8
{bit63_xor}    psrldq xmm0, 8
    pxor xmm0, xmm2
    movq rax, xmm0

.Lscalar_tail:
    test rdx, rdx
    je .Lret
    mov r8, 0x{poly_u64:016x}
.Lbyte_loop:
    movzx ecx, byte ptr [rsi]
    xor rax, rcx
    mov r9d, 8
.Lbit_loop:
    mov rcx, rax
    shr rax, 1
    and rcx, 1
    neg rcx
    and rcx, r8
    xor rax, rcx
    dec r9d
    jne .Lbit_loop
    inc rsi
    dec rdx
    jne .Lbyte_loop
.Lret:
    ret

    .p2align 4
.Lk512:
    .quad 0x{consts.rk512_lo:016x}
    .quad 0x{consts.rk512_hi:016x}
.Lk128:
    .quad 0x{consts.rk128_lo:016x}
    .quad 0x{consts.rk128_hi:016x}
.Lk64:
    .quad 0x{consts.rk64:016x}
    .quad 0x0000000000000000
.Lbarrett_consts:
    .quad 0x{consts.mu_lo:016x}
    .quad 0x{consts.poly_lo:016x}"""

    return _mk_kernel(
        family="pclmul_crc64_reflected",
        symbol=sym,
        required_features=("sse4.1", "pclmulqdq"),
        unroll_factor=4,
        elements_per_iter=64,
        asm_source=asm_source,
        hot_loop_asm=hot_loop,
        metadata={
            "poly": poly_u64,
            "reflected": True,
            "bits": 64,
            "use_vpclmul": False,
            "constants": consts.__dict__,
        },
    )


# ===========================================================================
# Family 3: Bit-Exact Integer SIMD Dot / Multiply-Accumulate (AVX2 vpmaddwd)
# ===========================================================================

def synth_avx2_dot_i16_i32(
    unroll: int = 4,
    symbol: Optional[str] = None,
) -> MathKernel:
    """Synthesize bit-exact AVX2 `vpmaddwd + vpaddd` i16*i16 -> i32 dot product.

    SysV ABI:
      `int32_t sym(const int16_t *a, const int16_t *b, size_t len)`
      rdi=a, rsi=b, rdx=len -> eax=dot_sum.
    """
    if unroll not in (2, 4):
        raise ValueError(f"unsupported unroll {unroll}; expected 2 or 4")
    sym = symbol or f"pare_avx2_dot_i16_i32_u{unroll}"
    elems_per_iter = 16 * unroll
    bytes_per_iter = 32 * unroll

    loop_lines = [".Lloop64:"]
    for k in range(unroll):
        off = f" + {32 * k}" if k > 0 else ""
        loop_lines.append(f"    vmovdqu ymm4, [rdi{off}]")
        loop_lines.append(f"    vpmaddwd ymm4, ymm4, [rsi{off}]")
        loop_lines.append(f"    vpaddd ymm{k}, ymm{k}, ymm4")
    loop_lines.append(f"    add rdi, {bytes_per_iter}")
    loop_lines.append(f"    add rsi, {bytes_per_iter}")
    loop_lines.append(f"    sub rdx, {elems_per_iter}")
    loop_lines.append(f"    cmp rdx, {elems_per_iter}")
    loop_lines.append("    jae .Lloop64")
    hot_loop = "\n".join(loop_lines)

    if unroll == 4:
        zero_accs = "    vpxor ymm0, ymm0, ymm0\n    vpxor ymm1, ymm1, ymm1\n    vpxor ymm2, ymm2, ymm2\n    vpxor ymm3, ymm3, ymm3"
        merge_accs = "    vpaddd ymm0, ymm0, ymm1\n    vpaddd ymm2, ymm2, ymm3\n    vpaddd ymm0, ymm0, ymm2"
    else:
        zero_accs = "    vpxor ymm0, ymm0, ymm0\n    vpxor ymm1, ymm1, ymm1"
        merge_accs = "    vpaddd ymm0, ymm0, ymm1"

    asm_source = f"""    xor eax, eax
    cmp rdx, 16
    jb .Lscalar_tail
{zero_accs}
    cmp rdx, {elems_per_iter}
    jb .Lloop16_check
{hot_loop}
{merge_accs}
.Lloop16_check:
    cmp rdx, 16
    jb .Lhsum
.Lloop16:
    vmovdqu ymm4, [rdi]
    vpmaddwd ymm4, ymm4, [rsi]
    vpaddd ymm0, ymm0, ymm4
    add rdi, 32
    add rsi, 32
    sub rdx, 16
    cmp rdx, 16
    jae .Lloop16
.Lhsum:
    vextracti128 xmm1, ymm0, 1
    vpaddd xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x11
    vpaddd xmm0, xmm0, xmm1
    vmovd eax, xmm0
    vzeroupper
.Lscalar_tail:
    test rdx, rdx
    je .Lret
.Lscalar_loop:
    movsx ecx, word ptr [rdi]
    movsx r8d, word ptr [rsi]
    imul ecx, r8d
    add eax, ecx
    add rdi, 2
    add rsi, 2
    dec rdx
    jne .Lscalar_loop
.Lret:
    ret"""

    return _mk_kernel(
        family="avx2_dot_i16_i32",
        symbol=sym,
        required_features=("avx2",),
        unroll_factor=unroll,
        elements_per_iter=elems_per_iter,
        asm_source=asm_source,
        hot_loop_asm=hot_loop,
        metadata={"a_bits": 16, "b_bits": 16, "a_signed": True, "b_signed": True, "acc_bits": 32},
    )


def synth_avx2_dot_i8_i32(
    *,
    a_signed: bool = True,
    b_signed: bool = True,
    unroll: int = 4,
    symbol: Optional[str] = None,
) -> MathKernel:
    """Synthesize bit-exact AVX2 `vpmov[sz]xbw + vpmaddwd + vpaddd` 8-bit -> i32 dot product."""
    if unroll not in (2, 4):
        raise ValueError(f"unsupported unroll {unroll}; expected 2 or 4")
    tag_a = "i8" if a_signed else "u8"
    tag_b = "i8" if b_signed else "u8"
    sym = symbol or f"pare_avx2_dot_{tag_a}_{tag_b}_i32_u{unroll}"
    elems_per_iter = 16 * unroll
    bytes_per_iter = 16 * unroll

    vext_a = "vpmovsxbw" if a_signed else "vpmovzxbw"
    vext_b = "vpmovsxbw" if b_signed else "vpmovzxbw"
    sext_a = "movsx" if a_signed else "movzx"
    sext_b = "movsx" if b_signed else "movzx"

    loop_lines = [".Lloop64:"]
    for k in range(unroll):
        off = f" + {16 * k}" if k > 0 else ""
        loop_lines.append(f"    {vext_a} ymm4, xmmword ptr [rdi{off}]")
        loop_lines.append(f"    {vext_b} ymm5, xmmword ptr [rsi{off}]")
        loop_lines.append("    vpmaddwd ymm4, ymm4, ymm5")
        loop_lines.append(f"    vpaddd ymm{k}, ymm{k}, ymm4")
    loop_lines.append(f"    add rdi, {bytes_per_iter}")
    loop_lines.append(f"    add rsi, {bytes_per_iter}")
    loop_lines.append(f"    sub rdx, {elems_per_iter}")
    loop_lines.append(f"    cmp rdx, {elems_per_iter}")
    loop_lines.append("    jae .Lloop64")
    hot_loop = "\n".join(loop_lines)

    if unroll == 4:
        zero_accs = "    vpxor ymm0, ymm0, ymm0\n    vpxor ymm1, ymm1, ymm1\n    vpxor ymm2, ymm2, ymm2\n    vpxor ymm3, ymm3, ymm3"
        merge_accs = "    vpaddd ymm0, ymm0, ymm1\n    vpaddd ymm2, ymm2, ymm3\n    vpaddd ymm0, ymm0, ymm2"
    else:
        zero_accs = "    vpxor ymm0, ymm0, ymm0\n    vpxor ymm1, ymm1, ymm1"
        merge_accs = "    vpaddd ymm0, ymm0, ymm1"

    asm_source = f"""    xor eax, eax
    cmp rdx, 16
    jb .Lscalar_tail
{zero_accs}
    cmp rdx, {elems_per_iter}
    jb .Lloop16_check
{hot_loop}
{merge_accs}
.Lloop16_check:
    cmp rdx, 16
    jb .Lhsum
.Lloop16:
    {vext_a} ymm4, xmmword ptr [rdi]
    {vext_b} ymm5, xmmword ptr [rsi]
    vpmaddwd ymm4, ymm4, ymm5
    vpaddd ymm0, ymm0, ymm4
    add rdi, 16
    add rsi, 16
    sub rdx, 16
    cmp rdx, 16
    jae .Lloop16
.Lhsum:
    vextracti128 xmm1, ymm0, 1
    vpaddd xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x11
    vpaddd xmm0, xmm0, xmm1
    vmovd eax, xmm0
    vzeroupper
.Lscalar_tail:
    test rdx, rdx
    je .Lret
.Lscalar_loop:
    {sext_a} ecx, byte ptr [rdi]
    {sext_b} r8d, byte ptr [rsi]
    imul ecx, r8d
    add eax, ecx
    inc rdi
    inc rsi
    dec rdx
    jne .Lscalar_loop
.Lret:
    ret"""

    return _mk_kernel(
        family=f"avx2_dot_{tag_a}_{tag_b}_i32",
        symbol=sym,
        required_features=("avx2",),
        unroll_factor=unroll,
        elements_per_iter=elems_per_iter,
        asm_source=asm_source,
        hot_loop_asm=hot_loop,
        metadata={"a_bits": 8, "b_bits": 8, "a_signed": a_signed, "b_signed": b_signed, "acc_bits": 32},
    )
