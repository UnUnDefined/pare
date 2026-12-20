core::arch::global_asm!(
    r#"
.text
.p2align 6
pop4:
    xor eax,eax
    xor ecx,ecx
    jmp 2f
.p2align 5
1:
    popcnt r8,  [rdi+8*rcx]
    popcnt r9,  [rdi+8*rcx+8]
    popcnt r10, [rdi+8*rcx+16]
    popcnt r11, [rdi+8*rcx+24]
    add r8,r9
    add r10,r11
    add r8,r10
    add rax,r8
    add rcx,4
2:
    lea r8,[rcx+4]
    cmp r8,rsi
    jbe 1b
3:
    cmp rcx,rsi
    jae 4f
    popcnt r8,[rdi+8*rcx]
    add rax,r8
    inc rcx
    jmp 3b
4:
    ret
"#
);
unsafe extern "C" {
    fn pop4(a: *const u64, len: usize) -> usize;
}
