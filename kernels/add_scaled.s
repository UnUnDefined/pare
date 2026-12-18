# Derived from Rattle specs/AddScaled.antt, Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Adapted into explicit bytes. tools/verify.py checks the linked symbol
# against the upstream AnTT encoder. Letting an assembler pick e.g. short
# jumps or different register encodings would change this byte sequence.
.section .text.simd_bridge_add_scaled_avx2_v1,"ax",@progbits
.p2align 5
.globl simd_bridge_add_scaled_avx2_v1
.hidden simd_bridge_add_scaled_avx2_v1
.type simd_bridge_add_scaled_avx2_v1,@function
simd_bridge_add_scaled_avx2_v1:
.byte 0xc4,0xc1,0x79,0x6e,0xc8       # vmovd xmm1,r8d
.byte 0xc4,0xe2,0x7d,0x58,0xc9       # vpbroadcastd ymm1,xmm1
.byte 0xb8,0x00,0x00,0x00,0x00       # mov eax,0
# blocks
.byte 0x48,0x8d,0x48,0x08            # lea rcx,[rax+8]
.byte 0x48,0x3b,0xce                 # cmp rcx,rsi
.byte 0x0f,0x87,0x18,0x00,0x00,0x00  # ja singles
.byte 0xc4,0xe2,0x75,0x40,0x04,0x82  # vpmulld ymm0,ymm1,[rdx+rax*4]
.byte 0xc5,0xfd,0xfe,0x04,0x87       # vpaddd ymm0,ymm0,[rdi+rax*4]
.byte 0xc5,0xfc,0x11,0x04,0x87       # vmovups [rdi+rax*4],ymm0
.byte 0x48,0x8b,0xc1                 # mov rax,rcx
.byte 0xe9,0xdb,0xff,0xff,0xff       # jmp blocks
# singles
.byte 0x48,0x3b,0xc6                 # cmp rax,rsi
.byte 0x0f,0x83,0x15,0x00,0x00,0x00  # jae finish
.byte 0x41,0x8b,0xc8                 # mov ecx,r8d
.byte 0x0f,0xaf,0x0c,0x82            # imul ecx,[rdx+rax*4]
.byte 0x03,0x0c,0x87                 # add ecx,[rdi+rax*4]
.byte 0x89,0x0c,0x87                 # mov [rdi+rax*4],ecx
.byte 0x48,0xff,0xc0                 # inc rax
.byte 0xe9,0xe2,0xff,0xff,0xff       # jmp singles
# finish
.byte 0xc5,0xf8,0x77                 # vzeroupper
.byte 0xc3                           # ret
.size simd_bridge_add_scaled_avx2_v1,.-simd_bridge_add_scaled_avx2_v1
.previous
