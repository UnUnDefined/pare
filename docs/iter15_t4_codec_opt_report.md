# Iter 15 Track 4: fused-loop CRC splitting and overlapping match copy

Branch `feat/iter15-t4-codecopt`. Everything below was run on this machine (i9-14900K,
WSL2 `ml-workstation`, rustc 1.99.0-nightly / LLVM 23, Z3 4.16.0, Bitwuzla 0.11.1, x86-model
`3237c14`) on 2026-12-21, on Train-50 data only.

New files, all in `tools/pare_x86_codec_opt/` unless noted. Nothing outside them was touched.

| file | what it is |
|---|---|
| `lz77_synth.py` | the two match-copy kernels and their period tables |
| `x86sem.py` | hand-written semantics of the 41 mnemonics the kernels use, with a footprint check against iced-x86 |
| `smt_verify.py` | bounded and inductive proof over the decoded bytes, both solvers in child processes |
| `model_check.py` | every kernel instruction run on the processor against `x86sem.py` |
| `antt_cert.py`, `certs/*.json` | AnTT decode certificate, checked by `antt` and `antt-core` |
| `ir_rewrite.py` | lifter, validator and guarded rewriter for Family A and Family B |
| `proof.py` | `certify` / `embed` / `linked`, same interface as `pare_x86_math_synth/proof.py` |
| `native.py`, `e2e.py`, `shapes.py`, `bench.py`, `real_bench.py`, `census.py` | guard-page harness, Rust-to-ELF build, benchmarks, Train-50 sweep |
| `tools/test_pare_x86_codec_opt.py` | 41 tests |

## Bottom line

1. **Both kernels are proved for every length, not for a list of lengths.** For the AVX2 kernel
   13,315 obligations and for the SSSE3 kernel 7,397, each `unsat` in Bitwuzla and in Z3: with
   `dst`, `len` and memory symbolic, and `dist` symbolic on the far path and each constant
   0..31 on the period paths, every loop keeps an invariant, every access stays in the exact
   byte sets, a measure falls, and at `ret` memory is the byte loop's result. The same bytes
   are also run on 5,863 concrete (dist, len) cases per kernel against the literal byte loop.
2. **The bound on reads is stricter than the brief asked.** Reads stay inside
   `[dst - dist, dst - dist + len)`, the bytes the byte loop itself reads, and a destination
   byte is read only after it is written. The brief's bound (`offset + width <= len`) allows
   reads in the gap between a source and a destination that are two allocations. My first
   table had exactly such a read (a final copy with distance 0 at `len == 16`); the bounded
   checker refused it on its first run.
3. **A bug that no tested length can see is refused.** A far loop that counts in 32 bits is
   right below 4 GiB. It passes every bounded length and fails the induction. This is the M7
   lesson from Iter 14, as a test.
4. **The hand-written x86 model is still trusted, and it is checked three ways it was not in
   Iter 14:** every executed instruction's register, flag and memory footprint is compared
   with iced-x86's database; all 147 distinct kernel instruction encodings were run on the
   processor from random states against the model (21,018 runs, 0 mismatches); and both
   kernels were run natively against guard pages (81,160 calls, 0 failures).
5. **AnTT proves decoding and nothing else.** 110 and 68 statements, `axioms: none`,
   confirmed by `antt-core`: every instruction of each kernel, memory and VEX forms included,
   decodes in the formal model. No statement is about execution.
6. **The rewriter found 71 sites in Train-50, and all 34 rewritten modules pass
   `pare-llvm compile-ll --verify`.** Two are codec loops: the LZ77 match copy of
   `zune-inflate` (a dependency of exrs) and the run CRC of `libbz2-rs-sys` (a dependency of
   fastq-rs). The other 69 are scalar fallback loops of plain byte copies.
7. **LLVM 23 already splits a fill-plus-CRC loop.** It hoists the `memset` and leaves a CRC
   loop over a constant byte. That residue is what real code has, so Family B2 targets it.
8. **Speed, against LLVM 23 `-O3 -C target-cpu=native`:** match copy 1.1x to 118x from 64
   bytes at distances below 128; copy-plus-CRC and run-plus-CRC 10x to 79x from 64 bytes.
   On the real crates: bzip2 decode of run-heavy data 4.23 ms -> 3.57 ms (1.18x); nothing
   measurable on the other five workloads, where the fast path is not taken.
9. **Where it loses.** The kernel is slower than LLVM's unrolled byte loop on runs of 16 to 48
   bytes at most distances, so the guard is at 64 bytes (32 when the distance is at most 4),
   not at 16. A declined guard costs 0.1 to 0.9 ns per loop entry, and a rewritten leaf
   function pays a `push`/`pop` on every call.
10. **Gates:** 41 of 41 tests, 49 negative controls refused, 34 of 34 Train-50 modules verify.

## 1. The kernels

```
void __pare_co_lz77_copy(uint8_t *dst, uint64_t dist, uint64_t len)        AVX2, 1,888 bytes
void __pare_co_lz77_copy_sse2(uint8_t *dst, uint64_t dist, uint64_t len)   SSSE3, 1,600 bytes
```

Both compute `for i in 0..len { dst[i] = dst[i - dist] }`. `len == 0` and `dist == 0` return.
No stack use, no callee-saved register written, `vzeroupper` on every path that writes a ymm
register. The second kernel uses `pshufb`, so it is gated on SSSE3 despite its name.

| path | condition | how |
|---|---|---|
| small | `len < 16` | the byte loop |
| far | `dist >= W`, `len >= W` | W-byte copies while `cur < len - W`, then one W-byte copy ending exactly at `len` |
| pair (AVX2) | `dist >= 16`, `16 <= len < 32` | two 16-byte copies, the second after the first |
| near32 (AVX2) | `dist < 16`, `len >= 64`; or `16 <= dist < 32`, `len >= 32` | the period in `ymm0` from exactly `dist` history bytes (`vpbroadcastb/w/d/q` for 1, 2, 4, 8; two overlapping loads and `vpshufb` otherwise); stores advance by the largest multiple of `dist` that is at most 32; the last 32 bytes are copied from that many bytes behind |
| near16 | `dist < 16`, `len >= 16` | the same with `xmm0`; the last copy comes from D bytes behind, D from a table |

W is 32 for the AVX2 kernel and 16 for the SSSE3 one. The tables (shuffle controls, steps,
final distances, 1,312 bytes) are generated from `dist` alone and embedded after the code.

Loops are controlled by offsets from `dst`, never by addresses. The first version compared
addresses, and two obligations then took 15 to 90 s per solver, because the solver had to
reason about `dst + cur` against `dst + len - 32` with wrap-around. With offsets the slowest
obligation I timed took 4.3 s in Z3, and the contract shrinks to one line:
`dist + len <= 2^64 - 1`.

## 2. What is proved, and by what

| claim | by | rests on |
|---|---|---|
| for all `dst`, `len`, memory, and `dist`: the access discipline, the result, the frame, the ABI, termination | Bitwuzla and Z3, 13,315 + 7,397 queries | `x86sem.py`; the proof generator in `smt_verify.py` (cut-points, case split); iced-x86's decoding |
| the same on 5,863 concrete cases per kernel, against the literal byte loop | Bitwuzla and Z3, 50 queries per kernel | `x86sem.py`; iced-x86 |
| each instruction decodes in the formal model | `antt check`, then `antt-core`, `axioms: none` | AnTT's elaborator; native arithmetic |
| `x86sem.py` agrees with the processor on every kernel instruction | test: 21,018 native runs | this CPU |
| the kernels behave on the processor | test: guard pages | this CPU |
| a rewritten loop computes what the original did | Bitwuzla and Z3 for: the trip count, the byte addresses, the CRC step. Python for the rest | section 4 |
| the CRC kernels | `pare_x86_math_synth.proof.certify`, unchanged | that package |

**The inductive argument.** One context per case of `dist`: symbolic with `dist >= W`, or a
constant below W. A solver-checked obligation says the cases are exhaustive. Cut-points: the
head of the byte loop and of the far loop, and the compare after `store ; add` in each period
loop. `Program.require_cut` rejects a control-flow graph with a cycle that misses them. From
the entry and from each cut-point every path is executed symbolically to the next cut-point or
to `ret`. Obligations per path:

- each load inside `[dst - dist, dst - dist + len)` and below the written frontier, each store
  inside `[dst, dst + len)`, each table read inside the table;
- the invariant at arrival: register bindings, `cur` in range, for the period loops the 32 (or
  16) byte equalities that say `ymm0` is the period and matches the `dist` bytes behind `cur`;
- `M[dst + j] = M[dst + j - dist]` for all `j` below the bound, and `M[a] = M0[a]` for all `a`
  outside the destination;
- `len - cur` falls on a back edge; a branch pruned as infeasible is an obligation too;
- at `ret`: the result for all `j < len`, the frame, `rbx rbp rsp r12..r15`, no dirty ymm.

The two universal facts determine the final memory given the initial one, and the byte loop's
result satisfies them. That last step (two lines of induction on `j`) is on paper. The bounded
mode does not use it: it compares with the loop directly.

An invariant is a hint. A wrong one cannot be established, and a test moves a cut-point label
and expects a refusal.

**What is trusted in that argument.**

1. `x86sem.py`. Both solvers get formulas from this one executor.
2. iced-x86, for where instructions begin and what their operands are. AnTT confirms that the
   model decodes the same byte strings to some instruction. It does not compare operands.
3. The case split. A goal "for all j" is proved once per byte of each store on the path, with
   the index substituted, and once for "j in no store". That the cases are exhaustive is
   `x < n => x in {0..n-1}`, argued in a comment, not sent to a solver.
4. The path explorer and the obligation generator themselves.
5. The kernel image is not overlapped by the destination. The table is read as constants.
6. The contract `dist + len <= 2^64 - 1`. The rewriter's guard gives `src < dst` as
   addresses, and a store range that does not wrap is the original loop's own obligation.

**What is not trusted.** Z3's rewriter proposes concrete addresses, branch directions and
canonical forms of sums; each proposal is added as an identity for both solvers to confirm.
The in-process Z3 that prunes a branch or skips a store is an oracle whose every "yes" becomes
an obligation. A solver crash has no verdict: proof construction runs in a process pool, the
solvers in child processes with core dumps off and a 12 GiB address-space limit, and the stack
limit is never raised.

## 3. Verification results

| | AVX2 kernel | SSSE3 kernel |
|---|---:|---:|
| reachable instructions / distinct encodings | 146 / 110 | 73 / 68 |
| inductive obligations, all `unsat` twice | 13,315 | 7,397 |
| time, 12 workers | 267 s | 107 s |
| bounded cases (50 distances x 110 lengths, plus 33 x 11 at a second base) | 5,863 | 5,863 |
| AnTT statements, `axioms: none`, both checkers | 110 | 68 |
| instruction encodings run on the processor (150 states each) | 87 | 60 |
| native calls at guard pages: dist 0..64 x len 0..257, source at a page start and destination at a page end; lengths to 5,000; source and destination in two mappings with an unmapped page between; kernel loaded at an odd address | 40,580 | 40,580 |
| failures | 0 | 0 |

The bounded bases are odd (`0x100001`, `0x20001F`) and so is the kernel's own address, so an
instruction that needs alignment is refused there as well.

**Negative controls: 49, all refused.**

Kernel and proof (26): `vpbroadcastb` from the wrong byte; a word broadcast for `dist == 1`;
a store one byte past `dst + len` on the period path, on the far path, and in the SSSE3
kernel; a load one byte before `dst - dist`; a far load shifted by one; missing `vzeroupper`;
`rbx` written; a wrong step-table entry; a wrong shuffle control byte; a final-distance table
entry of zero; the period path entered at `len >= 32`; `cmova` turned into `cmovb`;
`vmovdqa`; a write below `rsp`; `push`/`pop`; the pair path loading both halves before
storing; a byte loop that does not advance its source; `dist == 0` not filtered; `imul` in an
address; a legacy instruction with an aligned table operand; a scratch register read before
it is written; the 32-bit loop counter (induction only); a model that drops a load (footprint
check); a moved cut-point. Three of the mutants were also run natively and give wrong bytes.

IR (23): stride two; a volatile load; an atomic store; a table that is `global`, `weak_odr`,
or external; a table read at offset 4; a table with one wrong entry; a write between the fill
and the loop; a fill of another byte; `noimplicitfloat`, `sanitize_address`, `naked`; another
target triple; a big-endian layout; and from Rust: an early exit, every other byte, a backward
copy, a `static mut` table (with a run that shows the original answer changes when the table
is written), an accumulator that steers the exit, an accumulator that reaches the stored
byte, a step that shifts by 7. Last: with the in-process hint forced to say yes to everything,
a wrong site is still not applied, because both solvers say `sat`.

## 4. The lifter and rewriter

A site is a loop of one basic block with one outside predecessor and one exit. Every
instruction must be on a whitelist (phi, integer arithmetic, byte `getelementptr`,
non-volatile non-atomic `load i8` / `store i8`, the table load, `icmp`, the branch). Values
are lifted to SMT terms in the iteration number `k`. Proved by both solvers, per site (11 to
18 obligations):

- the trip count N under its guard: iterations 0..N-2 continue and N-1 leaves;
- the j-th byte access of iteration k is at `first + m*k + j`, where m is the number of
  accesses per iteration. LLVM unrolls these loops by 4 or 8, so m is rarely 1;
- for Family B, the accumulator's update equals m table-driven byte steps over this
  iteration's bytes in order, with the table an uninterpreted function, and every table index
  is below 256.

Checked in Python, not by a solver: that accesses alternate load, store of that load; that
nothing computed from the accumulator reaches a store, an address, the branch or another phi;
that only closed-form values and the final accumulator are live after the loop; the table's
linkage and its 256 entries (`verify_crc_table_entries`, from which the polynomial is read);
per-function `target-features` with prerequisites closed and explicit removals winning; the
text surgery. The end-to-end tests are the evidence for these, and `LLVMVerifyModule` only
says the result is well formed.

| family | loop | fast path |
|---|---|---|
| A | load, store of that byte | `__pare_co_lz77_copy(dst, dst - src, bytes)` when `src < dst` |
| B1 | load, store, CRC step | match-copy kernel when `src < dst`, else `memmove`; then the CRC kernel over the destination |
| B2 | store of an invariant byte, CRC step | `memset`, then the CRC kernel |
| B2' | CRC step with an invariant byte, no store | the CRC kernel over the buffer of the `memset` that precedes the loop |

Why B1 needs no aliasing guard: every destination byte is stored once, so after the loop it
still holds the byte the step consumed, whatever the source overlapped. The CRC is taken over
the destination, never the source. The table cannot be written: it is `private` or `internal`
and `constant`.

B2' requires that the `memset` reaches the loop through blocks with one predecessor, ending
in a plain `br`, in which every line after it is pure. Lifetime markers are not accepted. That
the fill is of the same byte is part of the CRC-step proof. That it is long enough is a
run-time guard, because a loop entered with a longer count must keep its own semantics.

Shapes found in Train-50 IR before writing any of this (`target/fable15/recon/`): the
vectorizer's scalar fallback after a `diff.check` of `dist - 1 < 127`, unrolled by 8 with a
remainder loop; a pointer-induction form of the same; and `zune-inflate`'s
`windows(dist + 1)` loop, whose exit test is `dist < remaining`. The trip count handles
equality exits with a power-of-two stride and inequality exits with stride one. When the last
iteration cannot be proved to leave (a window size that could wrap to zero), the plan tests
that at run time and proves the rest.

Bounds-checked loops keep a second exit and are not sites.

## 5. Train-50 sweep

`python3 -m pare_x86_codec_opt.census`: 1,353 modules of 50 crates in `train25_harvest` and
`train50_extra_harvest`, 31 s.

| | |
|---|---:|
| modules rewritten | 34 |
| sites | 71 (70 A, 1 B2') |
| rewritten modules that pass `pare-llvm compile-ll --verify` | **34 of 34** |
| rewriter exceptions | 0 |

By crate: arrow-rs 1, bstr 4, calamine 6, crc32fast 4, exrs 8, fastq-rs 3, fxread 6,
highway-rs 8, http 4, image-gif 2, image-png 1, image-webp 6, ndarray 4, nom 1, rmp 4,
rust-base64 2, tiny-skia 2, uuid 1, yaml-rust2 4.

Read this table with care. 67 of the 70 Family A sites are the unrolled scalar fallback of a
plain `dst[i] = src[i]` copy that LLVM already vectorizes when the buffers are far apart. The
rewrite is sound there and seldom reached. The codec sites are two:
`DeflateDecoder::decode_deflate` in `zune-inflate` (Family A, the match copy) and
`BZ2_bzDecompressHelp` in `libbz2-rs-sys` (Family B2', polynomial `0x04c11db7` read from its
table). The crates the brief named (yazi, fdeflate, rust-snappy, image-png, image-gif,
image-webp, calamine) have no match-copy loop of this shape in their own code: they copy with
`copy_within`, chunked copies or bounds-checked loops.

Most frequent refusals among 2,443: a `getelementptr` that is not a byte step (413), a loop
with a second exit (295), a remainder loop of at most 31 iterations (262), a fill without an
accumulator (127, LLVM's own idiom).

## 6. Benchmarks

`python3 -m pare_x86_codec_opt.bench`: one C driver loads the library built from rustc's IR
and the one built from the rewritten IR (both through `pare-llvm compile-ll`), pinned to CPU
0, 22 rounds in ABBA order, medians in ns per call. Interquartile spread: median 3%, worst
15%. The guest's vCPUs are not physical cores, so differences of a few percent mean nothing.

**Match copy, `for i in 0..len { *dst.add(i) = *dst.sub(dist).add(i) }`, native -> pare:**

| dist | len 16 | len 64 | len 256 | len 4096 |
|---:|---|---|---|---|
| 1 | 4.2 -> 4.3 (0.97x) | 28.4 -> 3.4 (8.44x) | 194.0 -> 4.4 (43.96x) | 3625.1 -> 30.6 (118.33x) |
| 2 | 3.2 -> 3.3 (0.96x) | 17.5 -> 3.4 (5.20x) | 103.2 -> 4.4 (23.42x) | 1824.5 -> 30.4 (60.08x) |
| 3 | 2.8 -> 2.9 (0.94x) | 14.6 -> 5.5 (2.64x) | 72.6 -> 7.0 (10.30x) | 1258.6 -> 38.8 (32.45x) |
| 4 | 2.5 -> 2.7 (0.94x) | 11.3 -> 3.2 (3.55x) | 54.6 -> 4.3 (12.67x) | 969.2 -> 30.6 (31.72x) |
| 7 | 2.2 -> 2.6 (0.86x) | 9.4 -> 5.5 (1.71x) | 38.5 -> 7.0 (5.47x) | 632.7 -> 38.8 (16.31x) |
| 8 | 2.2 -> 2.5 (0.86x) | 8.6 -> 2.8 (3.04x) | 34.2 -> 3.9 (8.84x) | 541.3 -> 29.7 (18.25x) |
| 12 | 2.2 -> 2.5 (0.85x) | 7.1 -> 5.3 (1.33x) | 28.4 -> 6.9 (4.15x) | 489.0 -> 38.7 (12.63x) |
| 16 | 2.1 -> 2.5 (0.85x) | 6.5 -> 5.3 (1.22x) | 24.8 -> 7.4 (3.35x) | 389.5 -> 51.9 (7.50x) |
| 24 | 2.1 -> 2.5 (0.84x) | 6.1 -> 5.3 (1.14x) | 24.0 -> 6.9 (3.46x) | 379.5 -> 39.0 (9.73x) |
| 32 | 2.1 -> 2.5 (0.85x) | 6.0 -> 2.5 (2.43x) | 22.9 -> 3.5 (6.52x) | 370.4 -> 95.2 (3.89x) |
| 64 | 2.1 -> 2.5 (0.84x) | 6.1 -> 2.5 (2.44x) | 23.9 -> 3.5 (6.82x) | 369.6 -> 54.1 (6.83x) |
| 128 | 2.1 -> 2.6 (0.83x) | 3.7 -> 4.8 (0.76x) | 2.7 -> 2.7 (1.00x) | 29.4 -> 29.8 (0.98x) |
| 4096 | 2.1 -> 2.5 (0.84x) | 3.6 -> 4.8 (0.76x) | 2.8 -> 2.8 (1.00x) | 12.9 -> 13.3 (0.97x) |

- From 64 bytes and below distance 128, every cell is a gain: 1.14x to 118x. Distance 1 is
  where the byte loop is worst (each load waits for the previous store).
- At distance 128 and above LLVM's own vector loop runs in both arms.
- **The `len 16` column and the two 0.76x cells are losses.** No kernel runs in them. At 16
  bytes the guard declines (0.1 to 0.4 ns). Beyond that the rewritten function has a
  `push rbx` / `pop rbx` on every path, because the guard raised register pressure and LLVM
  did not shrink-wrap it; back-to-back calls then chain through that save. The kernel call
  itself is a tail call when the function has no stack object.
- The far path at `dist == 32`, `len == 4096` (3.89x) is the slowest long case: each 32-byte
  load straddles two stores still in the store buffer.

**Where the guard is, and why not at 16.** With the guard at 16 bytes, `len 16` cost 6.2 to
8.7 ns against 2.1 to 4.2 native (0.33x to 0.71x), and 24 to 48 bytes lost at most distances
of 7 and above (0.59x to 0.85x): LLVM's unrolled byte loop moves about 10 bytes per ns when
loads do not wait on stores, and the kernel's last copy reads bytes just written. A finer
grid (8 to 64 bytes, 12 distances) put the break-even at 64 bytes, and at 32 bytes for
distances up to 4. With that guard: 32 to 48 bytes at distance 1 to 4 gain 1.21x to 3.50x;
32 to 48 bytes at distance 7 and above run the original loop and pay the declined guard, 0.80x
to 0.96x of 4 to 7 ns. The claim "zero cost below the threshold" does not hold: it is 0.1 to
0.9 ns per loop entry.

**Fused loops over raw pointers, native -> pare:**

| loop | len 64 | len 256 | len 4096 | len 65536 |
|---|---|---|---|---|
| copy + CRC, reflected `0xedb88320` | 79.6 -> 7.6 (10.50x) | 323.6 -> 10.1 (32.03x) | 5007.4 -> 74.3 (67.37x) | 81053.9 -> 1761.5 (46.01x) |
| copy + CRC, normal `0x04c11db7` | 91.7 -> 7.5 (12.17x) | 356.7 -> 9.6 (37.03x) | 5646.6 -> 74.1 (76.16x) | 92632.5 -> 1789.6 (51.76x) |
| run + CRC, reflected | 90.1 -> 7.4 (12.12x) | 362.3 -> 9.7 (37.44x) | 5808.3 -> 74.8 (77.60x) | 93857.3 -> 1374.0 (68.31x) |
| run + CRC, normal | 91.7 -> 7.5 (12.26x) | 363.5 -> 9.6 (37.74x) | 5858.3 -> 73.9 (79.23x) | 94576.9 -> 1397.9 (67.66x) |

At 16 bytes both fall back and cost the same (19.9 -> 19.9, 22.8 -> 22.9); at 32 bytes 7.2x
and 8.8x. The polynomials are in the Rust test source only; the rewriter reads them off the
tables.

**Two real crates.** `python3 -m pare_x86_codec_opt.real_bench`. The driver is not wired to
this pass, so this was done at the IR level: a binary depending on `zune-inflate 0.2.54` and
`libbz2-rs-sys 0.2.8` is built by cargo with one codegen unit per crate; each crate's IR is
compiled as emitted and rewritten, the object in a copy of its rlib is replaced, and cargo's
link line is run again. 1 MiB of input per stream, the decoded output hashed in full, 22
alternating samples. A third binary with counting stand-ins reports the fast-path calls.

| codec | stream | native -> pare | output equal | fast path taken |
|---|---|---|---|---|
| inflate | prose | 1.200 ms -> 1.186 ms (1.012x) | yes | no |
| inflate | byte runs | 0.313 ms -> 0.315 ms (0.995x) | yes | no |
| inflate | table rows | 1.707 ms -> 1.722 ms (0.991x) | yes | no |
| bzip2 | prose | 18.641 ms -> 18.301 ms (1.019x) | yes | no |
| bzip2 | byte runs | **4.226 ms -> 3.573 ms (1.183x)** | yes | yes, mean run 184 bytes |
| bzip2 | table rows | 21.580 ms -> 21.146 ms (1.020x) | yes | no |

- One real gain: bzip2 decoding of run-heavy data, 18% faster.
- **The `zune-inflate` site is never taken on these streams.** Its byte loop is the decoder's
  slow path; the common matches go through chunked copies the crate wrote by hand. The site
  is real and the rewrite is sound, and it buys nothing here.
- The five rows without the fast path are within 2% either way, which is this harness's noise.

## 7. Where this differs from the brief

| brief | what was done, and why |
|---|---|
| fall back below 16 bytes, zero cost below | guard at 64 bytes, or 32 at distance <= 4: measured (section 6). The cost of a declined guard is small and not zero |
| reads with `offset + width <= len` | stricter: `<= len - dist`, and never an unwritten destination byte |
| 8/4/2/1-byte scalar tails; step `k * dist` up to 16 | no scalar tail above 16 bytes: the last W bytes are one overlapping copy. Period step up to 32. Fewer branches, and one invariant per loop |
| `dist >= 32` / `16 <= dist < 32` / small-dist classes | kept, plus a class by length: period paths need 64 (or 32, or 16) bytes so the final copy stays inside the source range |
| `__pare_co_lz77_copy_sse2` pure SSE2/SSSE3 | needs SSSE3 for `pshufb`; the rewriter requires `ssse3` |
| B2: `memset` plus CRC, or an O(log n) GF(2) repeat | `memset` plus the proved CRC kernel, in the fused form and in the form LLVM leaves. The O(log n) kernel was not built. It is the next thing worth building: `add_pair_to_block` in the same bzip2 crate has a constant-byte CRC loop with no fill to read from |
| AnTT proofs of the kernel | decode statements only (section 2). An execution theorem for a loop with vector loads is beyond what I could do here |
| real Train-50 workload where a family fires | done at the IR level for the two crates with codec sites. The pass is not in `pare_llvm_driver.py`, which this track may not touch |
| sweep yazi, fdeflate, rust-snappy, image-*, calamine for the copy shape | swept; they have none of their own (section 5) |
| LEA `base + index*scale + disp`, exact widths, symbolic registers, unaligned bases | all in `x86sem.py` and checked against iced-x86 and the processor; widths come from the encoding, not from a table of mine |

## 8. Things found on the way

- **A read outside my own bound in my first kernel.** `D16[d][0]` was 0, so at `len == 16`
  the final copy read `[dst, dst + 16)`. Inside the brief's bound, outside the byte loop's
  reads. Refused by the bounded checker before any native test saw it.
- **rustc/LLVM 23 crashes on `libbz2-rs-sys` under fat LTO with `target-cpu=native`**
  (`Cannot select: i64 = sign_extend v8i32` in `compress_block`). Not this pass. The real-crate
  benchmark is built without LTO for that reason.
- **`antt-core` sat idle once**, for seven minutes at 8% CPU on a job that takes three
  seconds. `certify_decode` now gives a run 300 s and asks once more.
- **Z3 prints `a!N` for its own `let` names.** A symbol of mine called `a!8` made Z3 emit text
  it could not read back. Symbols are named `a.8` now.
- **Bitwuzla's reader refuses a one-argument `and` or `or`**, which Z3 prints for a
  one-element list. `conj` and `disj` never build one.
- **Z3 crashed once in-process** (`free(): invalid pointer`) while I timed queries in a loop.
  Nothing that publishes a verdict runs Z3 in the publishing process.
- **Split hygiene.** Only Train-50 was read, built or run. One disclosure, as in Iter 13 and
  14: a plain `ls` of `/home/micah/work/pare-ood` printed the names of its entries, the
  validation and sealed directories among them. Nothing inside them was listed or read. The
  two crates of the real benchmark were built from the cargo registry; they are the versions
  the Train harvest's dependencies use.

## 9. For Wave 2

- Hook: `synthesize(source, ir, record, "codec_opt", ".pare-co.ll", rewrite, certify)`, then
  `embed(kernels, obj)` and `linked(binary)`, as for MathSynth. `kernels` maps a symbol to a
  `CopySpec` or a `Crc32Spec`; `certify` and `embed` take both.
- Run it after MathSynth. `pare_x86_math_synth.rewrite` returns a module untouched if it
  already contains `__pare_ms_`, and this pass adds such calls. This pass checks for an
  existing declaration before adding one.
- `rewrite` uses Z3 in-process for hints and one solver worker pool per module that has a
  site (about half a second). Isolate it if a crash there must not reach cargo.
- `certify` is cold once per cache: about 7 minutes for the AVX2 kernel and 3 for the SSSE3
  one on 12 workers. Entries carry an HMAC under `~/.config/pare/codec_opt.key`, outside
  `$PARE_CACHE`. A cache hit is still a matter of trust in whoever can read that key;
  `certify(spec, fresh=True)` ignores the cache.
- A rewritten function is no longer a leaf unless the call is in tail position.

## 10. Reproducing

```
python3 tools/test_pare_x86_codec_opt.py                                  # 41 tests, about 14 min
python3 -m pare_x86_codec_opt.census --out sweep.json                     # Train-50 sweep
python3 -m pare_x86_codec_opt.bench --out bench.json                      # paired wall clock
python3 -m pare_x86_codec_opt.real_bench --project DIR --out real.json    # DIR: a cargo build with link-args.txt
```

with `PYTHONPATH=tools`, `RUSTUP_TOOLCHAIN=nightly-2026-08-15` and `target/release/pare-llvm`
built. Scratch files of this session are under the ignored `target/fable15/`.
