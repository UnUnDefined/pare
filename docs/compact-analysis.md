# Why compact wins on short slices

The raw runs cited below as `results/...` are generated output and are kept only at the Git tag `archive/pre-cleanup-iter15`.

**Most compact wins came on inputs too short to reach its unrolled loop.** In the six-kernel run (`results/synthesis/README.md`), compact accounted for 83 of 123 direct training-leader wins on held-out data. Of those 83, 65 came at lengths 7, 15 and 31. At each of these lengths, compact handles the last seven words with one four-word vector and three scalar updates. The original Rust and Rattle paths each perform seven scalar iterations.

## What the linked executables contain

These observations come from the six linked holdout executables matching the archived `holdout_elf` hashes. The host was an AMD EPYC 9V74 running code built with rustc 1.100.1, LLVM 23.1.5 and `-C opt-level=3 -C target-cpu=native`. All six [original Rust loops](../examples/synthesis/src/lib.rs) already used SIMD.

| Path | Main loop per iteration | Cleanup | Instructions for 64 words of `scaled_add` in the main loop |
|---|---|---|---:|
| Original Rust | 4 × 16 words in ZMM registers | 8-word loop, then 0–7 scalar iterations | 15 |
| Rust compact | 8 × 8 words in YMM registers | 8-word loop, optional 4-word XMM vector, then 0–3 individually guarded updates | 27 |
| Rattle in this run | 1 × 8 words in a YMM register | 0–7 scalar iterations | 80 |

Counts include the loop controls for one, one and eight iterations respectively, excluding setup and cleanup. Cycle counts depend on the processor and workload. LLVM unrolled the compact source loop (`results/synthesis/kernel-01/generated.rs`) eightfold. Both Rust main loops start at 64 words. Rattle checks the remaining length and jumps back for each vector. Its wrapper also makes an indirect tail jump into the assembly function.

**A 256-bit vector can still use AVX-512 instructions.** All six compact functions broadcast the scalar directly from a general register before the vector loop. The direct register form below uses AVX-512F and AVX-512VL. A separate XMM broadcast runs when four-word cleanup is needed. Rattle broadcasts through XMM before even checking whether eight words remain.

```asm
vpbroadcastd ymm0,r8d
```

In `blend`, LLVM combined masking and merging with AVX-512 ternary logic. These two instructions compute one eight-word result with a folded memory operand for each input. The Rattle loop computes the complement of the invariant mask inside every iteration, then uses two ANDs and an OR.

```asm
vpand      ymm1,ymm0,YMMWORD PTR [rdx+rax*4]
vpternlogq ymm1,ymm0,YMMWORD PTR [rdi+rax*4],0xf2
```

The `saturating` compact path also uses `vpternlogq` to invert bits. In `distance`, Rattle reads each input twice for the maximum and minimum. Compact reuses the loaded pair. In `mix`, LLVM replaces multiplication by 31 with a shift and subtract. Rattle broadcasts 31 once and uses a vector multiply.

## What remains uncertain

The original functions also reserve 24 stack bytes and save both lengths for `assert_eq!` diagnostics. Compact uses `assert!` and avoids those stores on success. That difference and the shorter cleanup could both help small inputs. The timings do not isolate their contributions. Separating those effects would require matched assertion code and varying only the cleanup. A build targeting an AVX2-only CPU could also produce different code. For a new run, keep the executable with `--keep-elf` and inspect it with `objdump -Cd -Mintel path/to/kernel-01/trial`.

## What changed in the verified generator

The new linked body (`results/compact/kernel-01/disassembly.txt`) uses two arithmetic instructions with memory operands for each eight-word group in the main loop. For `scaled_add`, the first group begins with these instructions.

```asm
vpmulld ymm0,ymm5,YMMWORD PTR [rdx+rax*4]
vpaddd  ymm6,ymm0,YMMWORD PTR [rdi+rax*4]
```

The next seven groups use displacements of 32 through 224 bytes. Eight stores follow, one per result. Each 64-word iteration has 24 data instructions and five loop-control instructions. At the end of the eight-word cleanup loop, fewer than eight words remain. The new XMM operation accesses exactly 16 bytes when at least four words remain. Then up to three guarded scalar updates finish the job.

The matched benchmark (`results/compact/README.md`) shows a gain on inputs that never enter the wide loop. At seven words, the old code performs seven scalar updates. The new code uses one XMM update plus three scalar updates. At eight words, both use one full YMM vector and neither has a partial tail. This distinction helps explain why gains vary sharply between neighboring lengths. Costs for the proven assembly include its Rust wrapper and the actual generated instructions. The AnTT checkers never run inside the timed worker.
