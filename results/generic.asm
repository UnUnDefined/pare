0000000000019660 <simd_bridge_add_scaled_avx2_v1>:
   19660:	c4 c1 79 6e c8       	vmovd  xmm1,r8d
   19665:	c4 e2 7d 58 c9       	vpbroadcastd ymm1,xmm1
   1966a:	b8 00 00 00 00       	mov    eax,0x0
   1966f:	48 8d 48 08          	lea    rcx,[rax+0x8]
   19673:	48 3b ce             	cmp    rcx,rsi
   19676:	0f 87 18 00 00 00    	ja     19694 <simd_bridge_add_scaled_avx2_v1+0x34>
   1967c:	c4 e2 75 40 04 82    	vpmulld ymm0,ymm1,YMMWORD PTR [rdx+rax*4]
   19682:	c5 fd fe 04 87       	vpaddd ymm0,ymm0,YMMWORD PTR [rdi+rax*4]
   19687:	c5 fc 11 04 87       	vmovups YMMWORD PTR [rdi+rax*4],ymm0
   1968c:	48 8b c1             	mov    rax,rcx
   1968f:	e9 db ff ff ff       	jmp    1966f <simd_bridge_add_scaled_avx2_v1+0xf>
   19694:	48 3b c6             	cmp    rax,rsi
   19697:	0f 83 15 00 00 00    	jae    196b2 <simd_bridge_add_scaled_avx2_v1+0x52>
   1969d:	41 8b c8             	mov    ecx,r8d
   196a0:	0f af 0c 82          	imul   ecx,DWORD PTR [rdx+rax*4]
   196a4:	03 0c 87             	add    ecx,DWORD PTR [rdi+rax*4]
   196a7:	89 0c 87             	mov    DWORD PTR [rdi+rax*4],ecx
   196aa:	48 ff c0             	inc    rax
   196ad:	e9 e2 ff ff ff       	jmp    19694 <simd_bridge_add_scaled_avx2_v1+0x34>
   196b2:	c5 f8 77             	vzeroupper
   196b5:	c3                   	ret
   196b6:	cc                   	int3
   196b7:	cc                   	int3
   196b8:	cc                   	int3
   196b9:	cc                   	int3
   196ba:	cc                   	int3
   196bb:	cc                   	int3
   196bc:	cc                   	int3
   196bd:	cc                   	int3
   196be:	cc                   	int3
   196bf:	cc                   	int3

00000000000196c0 <simd_bridge::add_scaled>:
   196c0:	41 57                	push   r15
   196c2:	41 56                	push   r14
   196c4:	41 55                	push   r13
   196c6:	41 54                	push   r12
   196c8:	53                   	push   rbx
   196c9:	48 83 ec 10          	sub    rsp,0x10
   196cd:	48 8b 05 dc 43 04 00 	mov    rax,QWORD PTR [rip+0x443dc]        # 5dab0 <_DYNAMIC+0x300>
   196d4:	48 8b 00             	mov    rax,QWORD PTR [rax]
   196d7:	48 85 c0             	test   rax,rax
   196da:	74 18                	je     196f4 <simd_bridge::add_scaled+0x34>
   196dc:	66 85 c0             	test   ax,ax
   196df:	78 3c                	js     1971d <simd_bridge::add_scaled+0x5d>
   196e1:	48 83 c4 10          	add    rsp,0x10
   196e5:	5b                   	pop    rbx
   196e6:	41 5c                	pop    r12
   196e8:	41 5d                	pop    r13
   196ea:	41 5e                	pop    r14
   196ec:	41 5f                	pop    r15
   196ee:	ff 25 6c 43 04 00    	jmp    QWORD PTR [rip+0x4436c]        # 5da60 <_DYNAMIC+0x2b0>
   196f4:	44 89 c3             	mov    ebx,r8d
   196f7:	49 89 d4             	mov    r12,rdx
   196fa:	49 89 f6             	mov    r14,rsi
   196fd:	49 89 cd             	mov    r13,rcx
   19700:	49 89 ff             	mov    r15,rdi
   19703:	ff 15 af 43 04 00    	call   QWORD PTR [rip+0x443af]        # 5dab8 <_DYNAMIC+0x308>
   19709:	4c 89 ff             	mov    rdi,r15
   1970c:	4c 89 e9             	mov    rcx,r13
   1970f:	4c 89 f6             	mov    rsi,r14
   19712:	4c 89 e2             	mov    rdx,r12
   19715:	41 89 d8             	mov    r8d,ebx
   19718:	66 85 c0             	test   ax,ax
   1971b:	79 c4                	jns    196e1 <simd_bridge::add_scaled+0x21>
   1971d:	48 89 34 24          	mov    QWORD PTR [rsp],rsi
   19721:	48 89 4c 24 08       	mov    QWORD PTR [rsp+0x8],rcx
   19726:	48 39 ce             	cmp    rsi,rcx
   19729:	75 16                	jne    19741 <simd_bridge::add_scaled+0x81>
   1972b:	48 89 f1             	mov    rcx,rsi
   1972e:	48 83 c4 10          	add    rsp,0x10
   19732:	5b                   	pop    rbx
   19733:	41 5c                	pop    r12
   19735:	41 5d                	pop    r13
   19737:	41 5e                	pop    r14
   19739:	41 5f                	pop    r15
   1973b:	ff 25 67 43 04 00    	jmp    QWORD PTR [rip+0x44367]        # 5daa8 <_DYNAMIC+0x2f8>
   19741:	4c 8d 0d 48 1e 04 00 	lea    r9,[rip+0x41e48]        # 5b590 <anon.0ffe79ad234f55dc478b3370dc3ebb54.0.llvm.4650848073972608830+0x48>
   19748:	48 89 e6             	mov    rsi,rsp
   1974b:	48 8d 54 24 08       	lea    rdx,[rsp+0x8]
   19750:	31 ff                	xor    edi,edi
   19752:	31 c9                	xor    ecx,ecx
   19754:	ff 15 66 43 04 00    	call   QWORD PTR [rip+0x44366]        # 5dac0 <_DYNAMIC+0x310>
   1975a:	cc                   	int3
   1975b:	cc                   	int3
   1975c:	cc                   	int3
   1975d:	cc                   	int3
   1975e:	cc                   	int3
   1975f:	cc                   	int3

0000000000019760 <simd_bridge::reference>:
   19760:	48 83 ec 18          	sub    rsp,0x18
   19764:	48 89 74 24 08       	mov    QWORD PTR [rsp+0x8],rsi
   19769:	48 89 4c 24 10       	mov    QWORD PTR [rsp+0x10],rcx
   1976e:	48 39 ce             	cmp    rsi,rcx
   19771:	0f 85 b9 00 00 00    	jne    19830 <simd_bridge::reference+0xd0>
   19777:	48 85 f6             	test   rsi,rsi
   1977a:	0f 84 dd 00 00 00    	je     1985d <simd_bridge::reference+0xfd>
   19780:	48 83 fe 08          	cmp    rsi,0x8
   19784:	73 07                	jae    1978d <simd_bridge::reference+0x2d>
   19786:	31 c0                	xor    eax,eax
   19788:	e9 be 00 00 00       	jmp    1984b <simd_bridge::reference+0xeb>
   1978d:	48 b8 f8 ff ff ff ff 	movabs rax,0x1ffffffffffffff8
   19794:	ff ff 1f
   19797:	48 21 f0             	and    rax,rsi
   1979a:	66 41 0f 6e c0       	movd   xmm0,r8d
   1979f:	66 0f 70 c0 00       	pshufd xmm0,xmm0,0x0
   197a4:	48 8d 0c b5 00 00 00 	lea    rcx,[rsi*4+0x0]
   197ab:	00
   197ac:	48 83 e1 e0          	and    rcx,0xffffffffffffffe0
   197b0:	45 31 c9             	xor    r9d,r9d
   197b3:	66 0f 70 c8 f5       	pshufd xmm1,xmm0,0xf5
   197b8:	0f 1f 84 00 00 00 00 	nop    DWORD PTR [rax+rax*1+0x0]
   197bf:	00
   197c0:	f3 42 0f 6f 14 0a    	movdqu xmm2,XMMWORD PTR [rdx+r9*1]
   197c6:	f3 42 0f 6f 5c 0a 10 	movdqu xmm3,XMMWORD PTR [rdx+r9*1+0x10]
   197cd:	f3 42 0f 6f 24 0f    	movdqu xmm4,XMMWORD PTR [rdi+r9*1]
   197d3:	f3 42 0f 6f 6c 0f 10 	movdqu xmm5,XMMWORD PTR [rdi+r9*1+0x10]
   197da:	66 0f 70 f2 f5       	pshufd xmm6,xmm2,0xf5
   197df:	66 0f f4 d0          	pmuludq xmm2,xmm0
   197e3:	66 0f 70 d2 e8       	pshufd xmm2,xmm2,0xe8
   197e8:	66 0f f4 f1          	pmuludq xmm6,xmm1
   197ec:	66 0f 70 f6 e8       	pshufd xmm6,xmm6,0xe8
   197f1:	66 0f 62 d6          	punpckldq xmm2,xmm6
   197f5:	66 0f fe d4          	paddd  xmm2,xmm4
   197f9:	66 0f 70 e3 f5       	pshufd xmm4,xmm3,0xf5
   197fe:	66 0f f4 d8          	pmuludq xmm3,xmm0
   19802:	66 0f 70 db e8       	pshufd xmm3,xmm3,0xe8
   19807:	66 0f f4 e1          	pmuludq xmm4,xmm1
   1980b:	66 0f 70 e4 e8       	pshufd xmm4,xmm4,0xe8
   19810:	66 0f 62 dc          	punpckldq xmm3,xmm4
   19814:	66 0f fe dd          	paddd  xmm3,xmm5
   19818:	f3 42 0f 7f 14 0f    	movdqu XMMWORD PTR [rdi+r9*1],xmm2
   1981e:	f3 42 0f 7f 5c 0f 10 	movdqu XMMWORD PTR [rdi+r9*1+0x10],xmm3
   19825:	49 83 c1 20          	add    r9,0x20
   19829:	4c 39 c9             	cmp    rcx,r9
   1982c:	75 92                	jne    197c0 <simd_bridge::reference+0x60>
   1982e:	eb 28                	jmp    19858 <simd_bridge::reference+0xf8>
   19830:	4c 8d 0d 41 1d 04 00 	lea    r9,[rip+0x41d41]        # 5b578 <anon.0ffe79ad234f55dc478b3370dc3ebb54.0.llvm.4650848073972608830+0x30>
   19837:	48 8d 74 24 08       	lea    rsi,[rsp+0x8]
   1983c:	48 8d 54 24 10       	lea    rdx,[rsp+0x10]
   19841:	31 ff                	xor    edi,edi
   19843:	31 c9                	xor    ecx,ecx
   19845:	ff 15 75 42 04 00    	call   QWORD PTR [rip+0x44275]        # 5dac0 <_DYNAMIC+0x310>
   1984b:	8b 0c 82             	mov    ecx,DWORD PTR [rdx+rax*4]
   1984e:	41 0f af c8          	imul   ecx,r8d
   19852:	01 0c 87             	add    DWORD PTR [rdi+rax*4],ecx
   19855:	48 ff c0             	inc    rax
   19858:	48 39 c6             	cmp    rsi,rax
   1985b:	75 ee                	jne    1984b <simd_bridge::reference+0xeb>
   1985d:	48 83 c4 18          	add    rsp,0x18
   19861:	c3                   	ret
   19862:	cc                   	int3
   19863:	cc                   	int3
   19864:	cc                   	int3
   19865:	cc                   	int3
   19866:	cc                   	int3
   19867:	cc                   	int3
   19868:	cc                   	int3
   19869:	cc                   	int3
   1986a:	cc                   	int3
   1986b:	cc                   	int3
   1986c:	cc                   	int3
   1986d:	cc                   	int3
   1986e:	cc                   	int3
   1986f:	cc                   	int3
