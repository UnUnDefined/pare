"""The kernel for y += x * m + carry over 64-bit limbs, and its proof for every length.

`kMulAcc` in the plugin has to be this very kernel: `proofs.mul_acc` compares the bytes, and `proofs.prover` hashes this file into the key of the proof.

    uint64_t kernel(uint64_t *y, const uint64_t *x, uint64_t m, size_t n, uint64_t carry)
    rdi = y, rsi = x, rdx = m, rcx = n, r8 = carry -> rax = the last carry

Eight limbs a turn with two carry chains (mulx, adcx, adox), then one limb a turn. The proof runs the decoded bytes through `pare_x86_core`, and needs
`unsat` from Bitwuzla and from Z3 on every query. It covers y and x apart and y = x. That accesses stay inside of the two numbers and that the registers
of the caller survive is part of it. Numbers that overlap in another way are not covered, so the plugin asks for that in front of the kernel.
"""
import dataclasses
import hashlib

from pare_x86_core import elf, x86sem as X
from pare_x86_core.inductive import LimbProof, LimbShape, Program
from pare_x86_core.solver import for_all_lengths

ASM = """    test rcx, rcx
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
    and ebx, 7
    shr rcx, 3
    xor r11d, r11d
    test rcx, rcx
    jz .Ltail_check
    .p2align 4
.Lloop:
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
    jne .Lloop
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
SHAPE = LimbShape("mul_acc", 64, out=X.RDI, a=X.RDI, b=X.RSI, n=X.RCX, carry=X.R8, scalar=X.RDX, chain=X.R15, group=8)
LENGTHS = (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 24, 25)  # where to look for a counterexample in numbers, once the proof for all lengths has failed


@dataclasses.dataclass(frozen=True)
class LimbKernel:
    symbol: str
    asm_source: str
    code_bytes: bytes
    code_sha256: str
    labels: dict


def assemble_limb_kernel(symbol: str, asm_source: str) -> LimbKernel:
    """Assemble an Intel-syntax limb kernel and bundle its bytes, SHA-256 digest, and label offsets."""
    code, labels = elf.assemble(symbol, asm_source)
    return LimbKernel(symbol, asm_source, code, hashlib.sha256(code).hexdigest(), labels)


def synth_adx_mul_acc():
    return assemble_limb_kernel("pare_adx_mul_acc_u8", ASM)


def verify_adx_mul_acc(kernel, aliasing="disjoint"):
    """y[0..n] += x[0..n] * m + carry, and the last carry is returned. For every n."""
    if aliasing not in ("disjoint", "same_base"):
        raise ValueError(f"unknown aliasing mode: {aliasing}")

    def prove(n):
        return LimbProof(Program(kernel.code_bytes), kernel.labels, SHAPE, same_base=aliasing == "same_base", length=n).run()
    return for_all_lengths(f"adx_mul_acc[{kernel.symbol},{aliasing}]", prove, LENGTHS, {"aliasing": aliasing, "code_sha256": kernel.code_sha256})
