00000000000192a0 <simd_bridge_add_scaled_avx2_v1>:
   192a0:	c4 c1 79 6e c8       	vmovd  xmm1,r8d
   192a5:	c4 e2 7d 58 c9       	vpbroadcastd ymm1,xmm1
   192aa:	b8 00 00 00 00       	mov    eax,0x0
   192af:	48 8d 48 08          	lea    rcx,[rax+0x8]
   192b3:	48 3b ce             	cmp    rcx,rsi
   192b6:	0f 87 18 00 00 00    	ja     192d4 <simd_bridge_add_scaled_avx2_v1+0x34>
   192bc:	c4 e2 75 40 04 82    	vpmulld ymm0,ymm1,YMMWORD PTR [rdx+rax*4]
   192c2:	c5 fd fe 04 87       	vpaddd ymm0,ymm0,YMMWORD PTR [rdi+rax*4]
   192c7:	c5 fc 11 04 87       	vmovups YMMWORD PTR [rdi+rax*4],ymm0
   192cc:	48 8b c1             	mov    rax,rcx
   192cf:	e9 db ff ff ff       	jmp    192af <simd_bridge_add_scaled_avx2_v1+0xf>
   192d4:	48 3b c6             	cmp    rax,rsi
   192d7:	0f 83 15 00 00 00    	jae    192f2 <simd_bridge_add_scaled_avx2_v1+0x52>
   192dd:	41 8b c8             	mov    ecx,r8d
   192e0:	0f af 0c 82          	imul   ecx,DWORD PTR [rdx+rax*4]
   192e4:	03 0c 87             	add    ecx,DWORD PTR [rdi+rax*4]
   192e7:	89 0c 87             	mov    DWORD PTR [rdi+rax*4],ecx
   192ea:	48 ff c0             	inc    rax
   192ed:	e9 e2 ff ff ff       	jmp    192d4 <simd_bridge_add_scaled_avx2_v1+0x34>
   192f2:	c5 f8 77             	vzeroupper
   192f5:	c3                   	ret
   192f6:	cc                   	int3
   192f7:	cc                   	int3
   192f8:	cc                   	int3
   192f9:	cc                   	int3
   192fa:	cc                   	int3
   192fb:	cc                   	int3
   192fc:	cc                   	int3
   192fd:	cc                   	int3
   192fe:	cc                   	int3
   192ff:	cc                   	int3

0000000000019300 <simd_bridge::add_scaled>:
   19300:	48 83 ec 18          	sub    rsp,0x18
   19304:	48 89 74 24 08       	mov    QWORD PTR [rsp+0x8],rsi
   19309:	48 89 4c 24 10       	mov    QWORD PTR [rsp+0x10],rcx
   1930e:	48 39 ce             	cmp    rsi,rcx
   19311:	75 0d                	jne    19320 <simd_bridge::add_scaled+0x20>
   19313:	48 89 f1             	mov    rcx,rsi
   19316:	48 83 c4 18          	add    rsp,0x18
   1931a:	ff 25 80 3b 04 00    	jmp    QWORD PTR [rip+0x43b80]        # 5cea0 <_DYNAMIC+0x2e0>
   19320:	4c 8d 0d 79 16 04 00 	lea    r9,[rip+0x41679]        # 5a9a0 <anon.0ffe79ad234f55dc478b3370dc3ebb54.0.llvm.1309109328833081614+0x48>
   19327:	48 8d 74 24 08       	lea    rsi,[rsp+0x8]
   1932c:	48 8d 54 24 10       	lea    rdx,[rsp+0x10]
   19331:	31 ff                	xor    edi,edi
   19333:	31 c9                	xor    ecx,ecx
   19335:	ff 15 6d 3b 04 00    	call   QWORD PTR [rip+0x43b6d]        # 5cea8 <_DYNAMIC+0x2e8>
   1933b:	cc                   	int3
   1933c:	cc                   	int3
   1933d:	cc                   	int3
   1933e:	cc                   	int3
   1933f:	cc                   	int3

0000000000019340 <simd_bridge::reference>:
   19340:	48 83 ec 18          	sub    rsp,0x18
   19344:	48 89 74 24 08       	mov    QWORD PTR [rsp+0x8],rsi
   19349:	48 89 4c 24 10       	mov    QWORD PTR [rsp+0x10],rcx
   1934e:	48 39 ce             	cmp    rsi,rcx
   19351:	0f 85 f6 00 00 00    	jne    1944d <simd_bridge::reference+0x10d>
   19357:	48 85 f6             	test   rsi,rsi
   1935a:	0f 84 1a 01 00 00    	je     1947a <simd_bridge::reference+0x13a>
   19360:	48 83 fe 08          	cmp    rsi,0x8
   19364:	73 07                	jae    1936d <simd_bridge::reference+0x2d>
   19366:	31 c0                	xor    eax,eax
   19368:	e9 fb 00 00 00       	jmp    19468 <simd_bridge::reference+0x128>
   1936d:	48 b9 c0 ff ff ff ff 	movabs rcx,0x1fffffffffffffc0
   19374:	ff ff 1f
   19377:	48 83 fe 40          	cmp    rsi,0x40
   1937b:	73 07                	jae    19384 <simd_bridge::reference+0x44>
   1937d:	31 c0                	xor    eax,eax
   1937f:	e9 90 00 00 00       	jmp    19414 <simd_bridge::reference+0xd4>
   19384:	49 89 f1             	mov    r9,rsi
   19387:	49 c1 e9 06          	shr    r9,0x6
   1938b:	48 89 f0             	mov    rax,rsi
   1938e:	48 21 c8             	and    rax,rcx
   19391:	62 d2 7d 48 7c c0    	vpbroadcastd zmm0,r8d
   19397:	45 31 d2             	xor    r10d,r10d
   1939a:	49 c1 e1 08          	shl    r9,0x8
   1939e:	66 90                	xchg   ax,ax
   193a0:	62 b2 7d 48 40 0c 12 	vpmulld zmm1,zmm0,ZMMWORD PTR [rdx+r10*1]
   193a7:	62 b2 7d 48 40 54 12 	vpmulld zmm2,zmm0,ZMMWORD PTR [rdx+r10*1+0x40]
   193ae:	01
   193af:	62 b2 7d 48 40 5c 12 	vpmulld zmm3,zmm0,ZMMWORD PTR [rdx+r10*1+0x80]
   193b6:	02
   193b7:	62 b2 7d 48 40 64 12 	vpmulld zmm4,zmm0,ZMMWORD PTR [rdx+r10*1+0xc0]
   193be:	03
   193bf:	62 b1 75 48 fe 0c 17 	vpaddd zmm1,zmm1,ZMMWORD PTR [rdi+r10*1]
   193c6:	62 b1 6d 48 fe 54 17 	vpaddd zmm2,zmm2,ZMMWORD PTR [rdi+r10*1+0x40]
   193cd:	01
   193ce:	62 b1 65 48 fe 5c 17 	vpaddd zmm3,zmm3,ZMMWORD PTR [rdi+r10*1+0x80]
   193d5:	02
   193d6:	62 b1 5d 48 fe 64 17 	vpaddd zmm4,zmm4,ZMMWORD PTR [rdi+r10*1+0xc0]
   193dd:	03
   193de:	62 b1 fe 48 7f 0c 17 	vmovdqu64 ZMMWORD PTR [rdi+r10*1],zmm1
   193e5:	62 b1 fe 48 7f 54 17 	vmovdqu64 ZMMWORD PTR [rdi+r10*1+0x40],zmm2
   193ec:	01
   193ed:	62 b1 fe 48 7f 5c 17 	vmovdqu64 ZMMWORD PTR [rdi+r10*1+0x80],zmm3
   193f4:	02
   193f5:	62 b1 fe 48 7f 64 17 	vmovdqu64 ZMMWORD PTR [rdi+r10*1+0xc0],zmm4
   193fc:	03
   193fd:	49 81 c2 00 01 00 00 	add    r10,0x100
   19404:	4d 39 d1             	cmp    r9,r10
   19407:	75 97                	jne    193a0 <simd_bridge::reference+0x60>
   19409:	48 39 c6             	cmp    rsi,rax
   1940c:	74 6c                	je     1947a <simd_bridge::reference+0x13a>
   1940e:	40 f6 c6 38          	test   sil,0x38
   19412:	74 54                	je     19468 <simd_bridge::reference+0x128>
   19414:	48 83 c1 38          	add    rcx,0x38
   19418:	49 89 c1             	mov    r9,rax
   1941b:	62 d2 7d 28 7c c0    	vpbroadcastd ymm0,r8d
   19421:	48 89 c8             	mov    rax,rcx
   19424:	48 21 f0             	and    rax,rsi
   19427:	66 0f 1f 84 00 00 00 	nop    WORD PTR [rax+rax*1+0x0]
   1942e:	00 00
   19430:	c4 a2 7d 40 0c 8a    	vpmulld ymm1,ymm0,YMMWORD PTR [rdx+r9*4]
   19436:	c4 a1 75 fe 0c 8f    	vpaddd ymm1,ymm1,YMMWORD PTR [rdi+r9*4]
   1943c:	c4 a1 7e 7f 0c 8f    	vmovdqu YMMWORD PTR [rdi+r9*4],ymm1
   19442:	49 83 c1 08          	add    r9,0x8
   19446:	4c 39 c8             	cmp    rax,r9
   19449:	75 e5                	jne    19430 <simd_bridge::reference+0xf0>
   1944b:	eb 28                	jmp    19475 <simd_bridge::reference+0x135>
   1944d:	4c 8d 0d 34 15 04 00 	lea    r9,[rip+0x41534]        # 5a988 <anon.0ffe79ad234f55dc478b3370dc3ebb54.0.llvm.1309109328833081614+0x30>
   19454:	48 8d 74 24 08       	lea    rsi,[rsp+0x8]
   19459:	48 8d 54 24 10       	lea    rdx,[rsp+0x10]
   1945e:	31 ff                	xor    edi,edi
   19460:	31 c9                	xor    ecx,ecx
   19462:	ff 15 40 3a 04 00    	call   QWORD PTR [rip+0x43a40]        # 5cea8 <_DYNAMIC+0x2e8>
   19468:	8b 0c 82             	mov    ecx,DWORD PTR [rdx+rax*4]
   1946b:	41 0f af c8          	imul   ecx,r8d
   1946f:	01 0c 87             	add    DWORD PTR [rdi+rax*4],ecx
   19472:	48 ff c0             	inc    rax
   19475:	48 39 c6             	cmp    rsi,rax
   19478:	75 ee                	jne    19468 <simd_bridge::reference+0x128>
   1947a:	48 83 c4 18          	add    rsp,0x18
   1947e:	c5 f8 77             	vzeroupper
   19481:	c3                   	ret
   19482:	cc                   	int3
   19483:	cc                   	int3
   19484:	cc                   	int3
   19485:	cc                   	int3
   19486:	cc                   	int3
   19487:	cc                   	int3
   19488:	cc                   	int3
   19489:	cc                   	int3
   1948a:	cc                   	int3
   1948b:	cc                   	int3
   1948c:	cc                   	int3
   1948d:	cc                   	int3
   1948e:	cc                   	int3
   1948f:	cc                   	int3
