// evis_seq_kernels.inc - the assembly of Engine B, in one place.
//
// FROZEN. The texts are those of pare_x86_lower.cpp and pare_x86_parsers.cpp, byte for byte. One name is new: `kCopy` of the
// parsers is `kParserCopy` here, because Engine A has a `kCopy` of its own (LZ77, in evis_vec_symbolic.cpp).
//
// C++: include it once per .cpp, inside `namespace evis::seq`. It opens no namespace and includes nothing.
// Python: tools/pare_opt_x86/kernels.py and tools/pare_opt_parsers/kernels.py read it with the pattern they have now,
//   ^static const char (k\w+)\[\] = R"pare\((.*?)\)pare";      (re.M | re.S)
// so every text starts in column 0 with `static const char k`.
//
// A plan is tied to these bytes: evisSeqKernelDigest() is the SHA-256 of this whole file followed by the four characters ir-2,
//   hashlib.sha256(Path("evis_seq_kernels.inc").read_bytes() + b"ir-2").hexdigest()
// A changed comment therefore makes old plans invalid as well.

// -- from pare_x86_lower.cpp -------------------------------------------------------------------------------------------

// A search that skips turns. In: rdi = address of the byte that the next turn reads, rsi = n >= 1 turns left.
// Out: rax = k <= n, and the bytes rdi[0 .. k) are all idle. Reads whole blocks of 32 bytes, each inside one page that
// holds a byte the loop itself reads. LLVM IR has no load that may pass the end of an object, hence assembly.
// @CLASS@ turns the block in ymm0 into eax = the bytes that are not idle, one bit each, and ZF = there are none.
static const char kScan[] = R"pare(
    mov ecx, edi
    and ecx, 4095
    cmp ecx, 4064
    ja 2f
    vmovdqu ymm0, ymmword ptr [rdi]
    @CLASS@
    jne 5f
    lea rcx, [rdi + 32]
    and rcx, -32
    jmp 3f
2:
    mov rcx, rdi
    and rcx, -32
    vmovdqa ymm0, ymmword ptr [rcx]
    @CLASS@
    shrx eax, eax, edi
    lea rcx, [rcx + 32]
    test eax, eax
    jne 5f
3:
    mov rdx, rcx
    sub rdx, rdi
    cmp rdx, rsi
    jae 6f
    vmovdqa ymm0, ymmword ptr [rcx]
    @CLASS@
    lea rcx, [rcx + 32]
    je 3b
    tzcnt eax, eax
    add rax, rdx
    jmp 7f
5:
    tzcnt eax, eax
7:
    cmp rax, rsi
    cmova rax, rsi
    jmp 8f
6:
    mov rax, rsi
8:
)pare";

// Rows of a table by the low half of a byte, one bit per high half. `low`: bytes from 0x80 on are idle and a set bit
// means stop; `high`: bytes from 0x80 on stop and a set bit means idle; `full`: any set, a set bit means stop.
static const char kClass_low[] = R"pare(
    vpsrlw ymm1, ymm0, 4
    vpshufb ymm2, ymm3, ymm0
    vpand ymm1, ymm1, ymm5
    vpshufb ymm1, ymm4, ymm1
    vpand ymm1, ymm1, ymm2
    vpcmpeqb ymm1, ymm1, ymm6
    vpmovmskb eax, ymm1
    xor eax, -1
)pare";
static const char kClass_high[] = R"pare(
    vpsrlw ymm1, ymm0, 4
    vpshufb ymm2, ymm3, ymm0
    vpand ymm1, ymm1, ymm5
    vpshufb ymm1, ymm4, ymm1
    vpand ymm1, ymm1, ymm2
    vpcmpeqb ymm1, ymm1, ymm6
    vpmovmskb eax, ymm1
    test eax, eax
)pare";
static const char kClass_full[] = R"pare(
    vpxor ymm1, ymm8, ymm0
    vpshufb ymm2, ymm3, ymm0
    vpshufb ymm1, ymm7, ymm1
    vpor ymm2, ymm2, ymm1
    vpsrlw ymm1, ymm0, 4
    vpand ymm1, ymm1, ymm5
    vpshufb ymm1, ymm4, ymm1
    vpand ymm1, ymm1, ymm2
    vpcmpeqb ymm1, ymm1, ymm6
    vpmovmskb eax, ymm1
    xor eax, -1
)pare";
// Up to three single bytes stop.
static const char kClass_eq1[] = R"pare(
    vpcmpeqb ymm1, ymm0, ymm3
    vpmovmskb eax, ymm1
    test eax, eax
)pare";
static const char kClass_eq2[] = R"pare(
    vpcmpeqb ymm1, ymm0, ymm3
    vpcmpeqb ymm2, ymm0, ymm4
    vpor ymm1, ymm1, ymm2
    vpmovmskb eax, ymm1
    test eax, eax
)pare";
static const char kClass_eq3[] = R"pare(
    vpcmpeqb ymm1, ymm0, ymm3
    vpcmpeqb ymm2, ymm0, ymm4
    vpor ymm1, ymm1, ymm2
    vpcmpeqb ymm2, ymm0, ymm5
    vpor ymm1, ymm1, ymm2
    vpmovmskb eax, ymm1
    test eax, eax
)pare";
// Idle: ymm3 <= byte <= ymm3 + ymm4, modulo 256.
static const char kClass_range[] = R"pare(
    vpsubb ymm1, ymm0, ymm3
    vpminub ymm2, ymm1, ymm4
    vpcmpeqb ymm1, ymm1, ymm2
    vpmovmskb eax, ymm1
    xor eax, -1
)pare";
// Bytes from 0x80 on stop.
static const char kClass_sign[] = R"pare(
    vpmovmskb eax, ymm0
    test eax, eax
)pare";

// acc[0..n) += b[0..n) * c + carry over 64-bit limbs, as a function: rdi = acc, rsi = b, rdx = c, rcx = n, r8 = carry,
// result = the carry. The text of `synth_adx_mul_acc(8)`. adcx and adox have no intrinsic.
static const char kMulAcc[] = R"pare(
    test rcx, rcx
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
)pare";

struct ScanClass {
  const char *Name, *Text;
  unsigned Tables;     // vector registers from ymm3 on that it wants
  const char *Clobber; // vector registers it changes
};
static const ScanClass kClasses[] = {
    {"low", kClass_low, 4, "~{ymm0},~{ymm1},~{ymm2}"},   {"high", kClass_high, 4, "~{ymm0},~{ymm1},~{ymm2}"},
    {"full", kClass_full, 6, "~{ymm0},~{ymm1},~{ymm2}"}, {"eq1", kClass_eq1, 1, "~{ymm0},~{ymm1}"},
    {"eq2", kClass_eq2, 2, "~{ymm0},~{ymm1},~{ymm2}"},   {"eq3", kClass_eq3, 3, "~{ymm0},~{ymm1},~{ymm2}"},
    {"range", kClass_range, 2, "~{ymm0},~{ymm1},~{ymm2}"}, {"sign", kClass_sign, 0, "~{ymm0}"}};

// -- from pare_x86_parsers.cpp -----------------------------------------------------------------------------------------

// The scan of pare_x86_lower.cpp with its loop on a cache line. In: rdi = the next byte, rsi = n >= 1 turns left. Out: rax =
// k <= n, and rdi[0 .. k) are all idle. Reads blocks of 32 bytes, each inside one page that holds a byte the loop reads.
static const char kRun[] = R"pare(
    mov ecx, edi
    and ecx, 4095
    cmp ecx, 4064
    ja 2f
    vmovdqu ymm0, ymmword ptr [rdi]
    @CLASS@
    jne 5f
    lea rcx, [rdi + 32]
    and rcx, -32
    jmp 3f
2:
    mov rcx, rdi
    and rcx, -32
    vmovdqa ymm0, ymmword ptr [rcx]
    @CLASS@
    shrx eax, eax, edi
    lea rcx, [rcx + 32]
    test eax, eax
    jne 5f
    .p2align 6
3:
    mov rdx, rcx
    sub rdx, rdi
    cmp rdx, rsi
    jae 6f
    vmovdqa ymm0, ymmword ptr [rcx]
    @CLASS@
    lea rcx, [rcx + 32]
    je 3b
    tzcnt eax, eax
    add rax, rdx
    jmp 7f
5:
    tzcnt eax, eax
7:
    cmp rax, rsi
    cmova rax, rsi
    jmp 8f
6:
    mov rax, rsi
8:
)pare";

// Stop: byte == ymm3[byte & 15]. Any set of stop bytes below 0x80 with different low halves.
static const char kClass_nib[] = R"pare(
    vpshufb ymm1, ymm3, ymm0
    vpcmpeqb ymm1, ymm1, ymm0
    vpmovmskb eax, ymm1
    test eax, eax
)pare";

// Copies rsi[0 .. rdx) to rdi, rdx >= 4. Every store lies inside rdi[0 .. rdx). Right if rdi - rsi is 0 or, unsigned, at
// least rdx: then no byte is overwritten before it was read. No label 0 or 1: LLVM takes 1b for a binary number.
static const char kParserCopy[] = R"pare(
    cmp rdx, 32
    jb 2f
    vmovdqu ymm1, ymmword ptr [rsi + rdx - 32]
    lea rcx, [rdx - 32]
    xor eax, eax
    .p2align 6
6:
    vmovdqu ymm0, ymmword ptr [rsi + rax]
    vmovdqu ymmword ptr [rdi + rax], ymm0
    add rax, 32
    cmp rax, rcx
    jb 6b
    vmovdqu ymmword ptr [rdi + rdx - 32], ymm1
    jmp 5f
2:
    cmp edx, 16
    jb 3f
    vmovdqu xmm0, xmmword ptr [rsi]
    vmovdqu xmm1, xmmword ptr [rsi + rdx - 16]
    vmovdqu xmmword ptr [rdi], xmm0
    vmovdqu xmmword ptr [rdi + rdx - 16], xmm1
    jmp 5f
3:
    cmp edx, 8
    jb 4f
    mov rax, qword ptr [rsi]
    mov rcx, qword ptr [rsi + rdx - 8]
    mov qword ptr [rdi], rax
    mov qword ptr [rdi + rdx - 8], rcx
    jmp 5f
4:
    mov eax, dword ptr [rsi]
    mov ecx, dword ptr [rsi + rdx - 4]
    mov dword ptr [rdi], eax
    mov dword ptr [rdi + rdx - 4], ecx
5:
)pare";
static constexpr int64_t kParserCopyMin = 4;

static const ScanClass kNib = {"nib", kClass_nib, 1, "~{ymm0},~{ymm1}"};
