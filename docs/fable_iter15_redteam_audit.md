# Iter 15 red-team audit: Tracks 1, 2 and 3

Branch `feat/iter15-fable-audit-t123`, from `feat/ood-unified` at `08eec30`. Run on 2026-12-21
on the i9-14900K workstation (WSL2 `ml-workstation`, rustc 1.99.0-nightly / LLVM 23.1), on
Train-50 data and synthetic reproducers only. Read-only: nothing under `tools/` or `src/` was
changed. Reproducers, harnesses and logs are under the ignored `target/fable15-audit/`.

A finding is listed only if I ran its reproducer and saw the wrong result. Track 1 I audited
myself. The IR rewriters of Tracks 2 and 3 were audited by two independent reviewers with their
own scratch directories; I re-ran every reproducer they reported, twice each, and all 14
reproduced identically both times.

## Read this first

1. **The machine-code proof gates of Tracks 2 and 3 were not audited.** That is the whole
   "does `smt_verify.py` / `proof.certify()` accept a wrong kernel" half of the brief, and the
   question of what the committed AnTT seals of those two tracks state. The reviewer for it was
   stopped by an automated safety filter three times (twice for bitpack, with two different
   briefs, once for pixel_math mid-run) and produced no result. I did not retry further and did
   not do that part myself. Nothing in this report says those gates are sound or unsound.
   Section 4 lists exactly what is open.
2. **This workstation has a failing CPU core, and it corrupts results in WSL.** Windows logged
   corrected machine checks on one core three times today, one of them during this audit. A
   test binary with no Pare code in it returned wrong answers and once died on a valid
   instruction. Section 5 has the evidence. Every defect below was therefore reproduced at
   least twice, and each of Track 1's zero-mismatch runs had a clean control run beside it.

## Bottom line

| track | verdict for Validation-16 | basis |
|---|---|---|
| `shortstr` (Track 1) | **GO** | No wrong code found: 1.43 billion differential checks on rustc output in 24 build configurations, 12.4 billion exhaustive 8-byte-word checks, 13 hand-written legal loops in 5 feature sets, all identical to the original, no fault. Feature gates hold at object level. One Medium (a lemma cache that can be written by hand), disclosed by its own report. |
| `pare_x86_bitpack` (Track 2) | **NO-GO** | Four wrong-code defects on rustc output. Two of them (B1, B3) reproduce under `PARE_AUTO=1` at plain `-Copt-level=3` and `2`. Three more on legal IR, one build break. Proof gate not audited. |
| `pare_x86_pixel_math` (Track 3) | **NO-GO** | Three wrong-code defects on rustc output. P3 is safe Rust, reproduces under `PARE_AUTO=1` at plain `-Copt-level=2`. One more on legal IR, two build breaks. Proof gate not audited. |

1. **Track 1 is the only one of the three whose rewriter is strict about memory.** It allows one source
   load per iteration, re-enters the original scalar loop for every exit, never reads past the
   declared length, and puts a page test in front of every read past the first stop byte. Each
   defect class found in Tracks 2 and 3 was tried against it and held (section 2).
2. **Every wrong-code defect in Tracks 2 and 3 is outside what their solver queries state.**
   The byte arithmetic that Bitwuzla and Z3 prove was right in every test, including
   exhaustive ones. The lifters around it have no memory order (B2, P1, P3, P4), no trip count
   (B3), no notion of which bytes the loop reads (B1), no tie between a buffer and the counter
   that walks it (P2), and trust a text parser for table contents (B4, B6, B7).
3. **The pass that decodes is the pass that over-reads.** B1 is on the authors' own
   `e2e_hex_decode` shape: a validating decoder called with a capacity bound and a terminator
   faults in the Pare build, because the leaf loads 32 source bytes before it validates any.
   The existing E2E test puts the invalid byte inside a fully mapped buffer and cannot see it.
4. **At plain `-Copt-level=3` pixel_math is nearly inert, and that is its main protection.**
   Its "already vectorized" gate leaves 0 sites on the 224 harvested Train-50 image modules
   (re-run by me; the Track 3 report's "22 live sites" predates the gate). The exposure is
   crates built at `2`, `s`, `z` or `1`, and the 8-point lifter, which the gate does not cover.
5. **Claims of "closed by construction" for the Iter-14 classes are partly wrong** in both new
   packages: the stride and feature checks held; the counter, table, aliasing and side-effect
   checks did not (section 6).

## 1. Confirmed defects

Paths are relative to the worktree. In B rows `ir_rewrite.py` and `synth.py` are the files in
`tools/pare_x86_bitpack/`, in P rows the ones in `tools/pare_x86_pixel_math/`. `t1`, `t2-ir`
and `t3-ir` are under `target/fable15-audit/`. Each reproducer is one script, run as
`bash <script>`, and prints `EXPECTED`, `OBSERVED` and a `VERDICT` line. "AUTO" means I also saw
it under `PARE_AUTO=1 PARE_STRICT=1`.

### Critical: wrong code on rustc output

| id | where | defect | needs | reproducer | expected (plain rustc) | observed (Pare) |
|---|---|---|---|---|---|---|
| B1 | `tools/pare_x86_bitpack/ir_rewrite.py:1981-1989`; leaf loads at `synth.py:959`, `:968-975` | A validating early-exit packer is replaced by one leaf call over the full count. The leaf loads 32 source bytes per step before validating, so it reads up to 30 bytes past the first invalid group. The original stops reading there. | `3`, `2`, `s`; AUTO at `3` and `2` | `t2-ir/repro_D1.sh` | `valid=40 ret=40 dsthash=a0293d72a4df0698` and 6 more lines, exit 0 | `FAULT: SIGSEGV in decoder`, exit 3 |
| B3 | `ir_rewrite.py:701-702`, `:714`; exit value at `:2033`, `:2062` | A loop with step U in {2,4,8} and exit test `i_next < n` runs `ceil(n/U)` times. The rewrite hands `n` to the leaf and replaces the live-out `i_next` by `n`. For `n` not a multiple of U the last partial block is not processed and the returned index is wrong. | `3`, `2`, `s`, vectorizers on or off; AUTO at `3` and `2` | `t2-ir/repro_D3.sh` | `inv_step2 n=33 ret=34 dst[n-1]=5c dst[n]=57` | `inv_step2 n=33 ret=33 dst[n-1]=5c dst[n]=ee` (same for n=47, 65) |
| B4 | `ir_rewrite.py:134-147` (`_parse_llvm_cstr`) | LLVM prints a backslash byte in `c"..."` as two backslashes. The unescaper does not know that form. With two such bytes the length still comes out right and the pass trusts a table with other contents. | `-Cno-vectorize-*` or `-Copt-level=s`; AUTO at `s` | `t2-ir/repro_D4.sh` | `nib_glyphs n=48 5c5c616162622e2e5c5c2f2f...` | `nib_glyphs n=48 5c5cabab2e2e5c5c5c5c2f2f...` (the leaf symbol itself carries the wrong alphabet) |
| B2 | `ir_rewrite.py:968-976`, `:1085`, `:1964-1968` | Every load of one source offset shares one symbol, whatever stores lie between. With `dst == src`, which the guard lets through, a reload after the store sees the new byte in the original and the old byte in the model. Contrived source: it needs a reload that cancels algebraically. | `-Cno-vectorize-*` or `-Copt-level=s`; AUTO at `s` | `t2-ir/repro_D2.sh` | `inv_pairs dst==src n=64 fe08f016e224d432...` (odd bytes unchanged) | `inv_pairs dst==src n=64 fef7f0e9e2dbd4cd...` (every byte inverted) |
| P3 | `tools/pare_x86_pixel_math/ir_rewrite.py:1341-1345`, `:1380-1384`, `:1881-1886`, `:1896-1911` | The 8-point lifter files a store to the input block in a side table that nothing reads. The rewritten function is one kernel call and no longer performs those stores. Safe Rust. | plain `2`, `s`, `z`, `1`, `3` with vectorizers off; AUTO at `2`; not plain `3` | `t3-ir/repro_D3.sh` | `x after call = [0, -20, 30, 4, -5, 60, 7, -1]` | `x after call = [100, -20, 30, 4, -5, 60, 7, -8]` |
| P2 | `ir_rewrite.py:1653-1669` | With a counter that starts at `%start`, the guard adds `start * stride` to every buffer, including buffers the loop walks with their own pointer or a second counter from 0. The kernel works `start` elements away from the loop. | `s`; `3` with vectorizers and runtime unrolling off; AUTO at `s` | `t3-ir/repro_D2.sh` | `gray_from(start=5,end=21) dst[0..24] = [80, 95, 110, ...]`; fault test: `no fault` | `dst[0..24] = [165, 165, 165, 165, 165, 80, 95, ...]`; fault test: `FAULT: SIGSEGV on the guard page behind src` |
| P1 | `ir_rewrite.py:1018`, `:1711-1714`, `:596-621`, `:877-887` | The Swizzle4 fast path is taken for `dst == src` because the kernel is in-place safe. The loop need not be: one that writes `q[0]` and later reads `p[0]` in the same iteration becomes a true permutation. | `s`, `1`, `3` with vectorizers off; AUTO at `s` | `t3-ir/repro_D1.sh` | `in-place n=16 first 3 pixels [17, 10, 17, 24, ...]` | `in-place n=16 first 3 pixels [17, 10, 3, 24, ...]` |

B1 only faults when the caller's buffer really ends before `n` groups (raw pointer, capacity
bound, terminator). With a safe `&[u8]` the extra reads stay inside the slice. Destination
bytes and return values were right in all 3,744 invalid-byte placements tried.

### High: wrong code on legal IR

Hand-written modules that pass `pare-llvm compile-ll --verify`. Not reached from rustc output
as far as found.

| id | where | defect | reproducer | expected (original IR) | observed (rewritten IR) |
|---|---|---|---|---|---|
| B5 | `tools/pare_x86_bitpack/ir_rewrite.py:756-762`, `:802-804` (same pattern at `:1324-1336`, `:1593-1610`, `:1725`) | The allow-list for calls is a substring search. A side-effecting `call void @"tick@llvm.assume"()` passes it and is then skipped like the intrinsic; the fast path drops the calls. | `t2-ir/repro_D5.sh` | `fit n=33 ret=255` | `fit n=33 ret=190` (`ret` counts the calls) |
| B6 | `ir_rewrite.py:360-378`, index width at `:541-563` | For a table GEP whose index type is narrower than the table (i4 into `[256 x i8]`), keys are truncated to the index width and the bounds side condition is skipped. | `t2-ir/repro_D6.sh` | `fit n=16 ret=0 dst=3b90eff22168958c` | `dst=1d6226f4b7a4b148` |
| B7 | `ir_rewrite.py:156-163` | A table marked `externally_initialized constant` is taken as immutable and its IR initializer is baked into the leaf. LLVM itself will not fold loads from such a global. | `t2-ir/repro_M2.sh` | `fit n=16 ret=0 dst=af227331201cfbd8` | `dst=4b71a338d3872068` |
| P4 | `tools/pare_x86_pixel_math/ir_rewrite.py:1341-1345`, `:1385-1388` | Stack slots are a dict keyed by exact `(base, offset, width)`. A narrower store over part of an earlier wider one lands under another key and a later wide load returns the stale value. `proof.certify` then returns unsat/unsat, because the kernel does match the wrong spec. | `t3-ir/repro_H1.sh` | `out: 22136 22137 22138 ...` | `out: 305419896 305419897 305419898 ...` |

### High: a proof gate that accepts a false mutant

No entries, and that is not a finding of soundness. This class was **not audited** for Tracks
2 and 3 (section 4). Track 1 added no machine-code gate: its inline paths are LLVM IR, and the
32-byte AVX2 leaf gate is Iter 14's, unchanged.

### Medium

| id | where | defect | reproducer | observed |
|---|---|---|---|---|
| B8 | `tools/pare_x86_bitpack/ir_rewrite.py:1006-1011` | A loop with exactly one constant-table lookup sends `(and x)` to Bitwuzla, whose parser raises; only `Reject` is caught. Strict builds fail; non-strict builds lose every bitpack site in the module. Hit by `dst[i] = TABLE[src[i]]` at `-Copt-level=s`. | `t2-ir/repro_M1.sh` | `PARE_STRICT=1 build exit=1: RuntimeError: Pare failed ... during bitpack: got 1`; non-strict: 0 `__pare_bp` symbols linked |
| P5 | `tools/pare_x86_pixel_math/ir_rewrite.py:1519-1524`, `:1538-1548`, `:1869`; raised at `synth.py:269-270` | Rows ending in `>> 31` reach `LinearTransform8Spec`, which raises a plain `ValueError`. Strict builds fail at plain `-Copt-level=2`; non-strict builds lose the whole unit's sites. | `t3-ir/repro_M1.sh` | `PARE_STRICT=1 build exit 1: ... row_shift and col_shift must be in 0..30` |
| P6 | `ir_rewrite.py:371-374`, `:432-452`, `:1672` | A loop whose exit bound is computed inside the loop is lifted, "proved" as `affine_pixel_planar_1to1` and rewritten; the guard uses the bound before its definition. Only LLVM's verifier stops it. Strict builds fail at plain `2` and `3`. | `t3-ir/repro_M2.sh` | `pare-llvm: Instruction does not dominate all uses!`; non-strict: the site stays in `.pare-ir.json` with no leaf linked |
| S1 | `tools/pare_x86_cegis_vec/ir_rewrite.py:36-57` | The IR lemma cache holds nothing a solver produced: file name and content follow from the query text and public hashes. A file written by hand makes `prove()` return unsat/unsat for a satisfiable query with no solver call. Every new inline proof goes through it. Same class as Iter-14 C8; the Track 1 report says the cache "remains trusted local state". | `t1/repro_T1M1_ir_cache.sh` | cold: `rejected, Reject false lemma`; seeded: `{'bitwuzla': 'unsat', 'z3': 'unsat', ...} solver calls: 0` |

In B8, P5 and P6 the non-strict binary's output equals native: they fail closed.

### What would close each one

- **B1:** give the leaf only bytes the loop is known to read: a page test before each 32-byte
  load, as Track 1 does, or a premise that the whole source span is readable.
- **B2, P1:** a load that follows a store in the block is a new value unless the two are
  proved disjoint; grant the equal-pointer exception only when every load precedes every store.
- **B3:** accept a `<` exit only for step 1, or compute the real trip count.
- **B4, B6, B7:** one string parser that knows `\\`; reject index types narrower than the
  table and `externally_initialized`.
- **B5:** match intrinsic names exactly.
- **P2:** offset only the buffers the loop indexes with the counter.
- **P3, P4:** reject any store that is not to the output block; model stack slots by byte.
- **B8, P5, P6:** turn solver and spec exceptions into rejections; require the bound to be
  defined outside the loop.

## 2. Verified solid

### Track 1: `shortstr.py`, `pare_x86_cegis_vec/ir_rewrite.py`, `pare_x86_loopsynth/ir_tv.py`

Harness: `target/fable15-audit/t1/` (`shapes.rs`, `harness.rs`, `build.sh`, `run.sh`). The
harness is always built by plain rustc and compares each call with a volatile scalar loop; the
same harness against a plain-rustc library is the control. A positive control with four
planted defects (wrong index, one-byte over-read, one-byte over-write, speculative store) is
caught on all four (`positive_control.sh`).

- **rustc output, 24 configurations, 0 mismatches, 0 faults in 1,429,541,160 checks.** 67
  shapes (39 scans returning index, `Option`, `bool`, pointer, sub-slice or found byte; 3 with
  a nonzero start; 11 counts; 10 maps; 4 copy-until-stop). Opt levels 1, 2, 3, s, z;
  vectorizers on and off; `native`, `x86-64`, `x86-64-v2`, `x86-64-v3`, `+ssse3` only, `+avx2`
  only, `-avx2`, `-ssse3`, `-sse2`; `-Cpanic=abort -Coverflow-checks=on`; `-Cdebuginfo=2`;
  CEGIS and LoopSynth isolated, LoopSynth alone, and `PARE_AUTO=1`. Per configuration:
  lengths 0..130 and 15 longer ones, 64 distances from the buffer end to a `PROT_NONE` page,
  a hit at 27 structured positions or none with random bytes after it, 400,000 random short
  strings per needle, declared lengths that overstate the mapping (hit at 0..70, 0..33 mapped
  bytes after it, length up to `usize::MAX`), maps and copies in place, shifted by up to 100
  bytes either way, and with canaries around the destination. 64 of the 67 shapes were
  rewritten in at least one configuration, 1,061 site instances: 667 `scan_until`, 126
  `count_match`, 84 `lane_map`, 62 `scan_and_copy`, 114 `find_first_mismatch`, 8 `all_match`;
  443 with a direct index return, 350 with a tail version, 218 with the 1..7 byte unroll, 512
  inline-only.
- **SWAR borrow and sign edges: every 8-byte word over a 9-symbol alphabet** (`0x00`, `0x01`,
  `0x7f`, `0x80`, `0xff`, the needle and its neighbours) for every scan and count shape, as
  the whole buffer and inside longer ones: 3,102,979,890 cases per configuration in 4
  configurations (AVX2, vectorizers off, `-sse2` where only the SWAR loop exists, LoopSynth
  alone), 0 mismatches. Equality, inequality, two-character, ASCII, count and complement
  forms are all in it.
- **Legal IR that rustc rarely emits** (`probe.ll.tmpl`, `probe.sh`): 13 loops with a bound
  counter and an address counter that start apart, a pointer bound with an integer address,
  a count with an initial value, three-block and switch scans with two different exits, a
  combined single-block exit, a trip count loaded from memory, a constant pointer bound, and
  maps and copies whose load and store use different counters. All 13 accepted; original and
  rewritten modules agree on 94,153,419 observations in each of 5 feature sets, including
  overstated bounds and overlap.
- **Scalar unrolling (1..7 bytes)** fires only behind the preheader's own `n == 0` test on a
  `noundef` length, loads byte `i` only after byte `i-1` continued and `n != i`: seen in the
  emitted IR and covered by the overstated-bound cells above.
- **Feature gates.** `-ssse3`: 56 inline sites, all `['sse2']`; 0 `pshufb`/`vpshufb` and 0
  `ymm` in the whole library. `-sse2`: no SIMD instruction at all. `-avx2`: `vpshufb` on xmm,
  0 `ymm`, no leaf. `+avx2` without BMI1 or POPCNT: leaves only for copy and map. A CPU name
  without a feature list (`x86-64-v3`) is treated as baseline: 56 inline sites, 0 leaves.
  `+avx2,-avx`, `-avx,+avx2`, `-sse3,+ssse3`, `+avx2,-ssse3` all resolve to SSE2 only.
- **The Track 2 and 3 defect classes, tried on Track 1** (`mutants.sh`): 17 of 17 mutants
  refused, both controls accepted. A reload of the source after the store, a second store, a
  store to the source or to a third buffer, a `<` exit with step 1 or 2, a plain call and one
  named like an intrinsic, volatile and atomic accesses, a bound reloaded in the loop, a table
  index narrower than the table, an `externally_initialized` or mutable table, an i16 load at
  byte stride, a `[2 x i8]` stride, a byte load in the latch. Counter starts: each address
  takes its own counter's start (the probes above). Table text: its parser mis-reads a
  backslash too, but always to a shorter list, which is dropped: of 20,000 random tables,
  16,312 with a backslash were all dropped and 0 were kept with wrong bytes
  (`lut_parse_check.sh`).
- **With `-Cdebuginfo=2` neither rewriter fires at all** (0 sites, "unsupported shape").
- **The authors' unit suites pass here:** `test_pare_x86_cegis_vec.py` 63 of 63,
  `test_pare_x86_loopsynth.py` 46 of 46. The two E2E suites were not re-run.

One thing that is not a soundness matter: a 32-byte group that straddles a page boundary sends
the rest of the buffer to the scalar loop, with no way back into the group loop.

### Track 2: bitpack IR rewriter (reviewer's runs)

Each accepted case: original against rewritten module, same harness, 39 lengths with source
and destination ending at a `PROT_NONE` page, 310 overlap placements, 60 exact-adjacency
placements. I re-ran one of the five batteries (tables, GF(2), validation, pointer counters):
41 cases accepted and identical, 31 rejected, 3 accepted and different, and those 3 are B1, B4
and B6.

- **Stride and element size:** 10 of 12 mutants rejected (`[2 x i8]`, `[4 x i8]`, i16 loads or
  stores at byte stride, sliding window, i32-stride destination); 2 legitimate shapes
  accepted, 0 mismatches.
- **Counter:** 16 of 17 mutants rejected (step 3, two counters with different steps, nonzero
  start, down-counting, lane offsets not 0..U-1, `src[2i]`); the 17th is legitimate.
- **Table linkage and offset:** 15 rejected (mutable, `weak`, `linkonce`,
  `available_externally`, external, 512-byte, `[2 x [256 x i8]]`, nonzero leading index,
  128-entry with an unmasked index). Contents are another matter: B4, B6, B7.
- **Overlap guard:** re-proved with Z3 against a 128-bit reference for 9 emitted variants. No
  wrap, no off-by-one at adjacency. In-place pack, in-place unpack and reversal take the
  original loop. The only hole is the equal-pointer exception (B2).
- **Validating early exit:** one invalid byte at each of 936 positions in 4 loop shapes: return
  value and the whole destination identical in 3,744 runs. No partial group, no write past the
  failing group. Reads past it: B1.
- **GF(2) lifter:** 8 non-affine functions rejected (`x+1`, `x*3`, saturating add, a table
  affine on 255 of 256 inputs, a function of two bytes); 31 affine cases including asymmetric
  matrices, GFNI and AVX2 leaves, forward and reversed, 0 mismatches. The affine check is a
  solver proof over all 256 inputs.
- **Extra effects:** 12 rejected (second store, volatile, atomic, third buffer, accumulator,
  live-outs). Not B5.
- **Feature gating:** 57 attribute and triple variants; every accepted leaf's decoded
  instruction set is inside the function's features.
- **Train-50, static:** of 23,829 candidate tables in 1,353 harvested modules, 0 are kept with
  wrong bytes; 595 are dropped (lost coverage).

### Track 3: pixel_math IR rewriter (reviewer's runs; aliasing and premultiply suites re-run by me, output identical)

The pass fires at `-Copt-level=1`, `s`, and any level with both vectorizers off. At plain `2`
and `3` every loop suite had 0 sites.

- **Arithmetic, exhaustively.** 28 three-plane affine variants over all 2^24 triples, 16
  one-plane over all 256 inputs, 22 premultiply variants over all 2^16 `(x, a)` pairs, 26
  scanline variants over 2^16 or 2^24, 11 FIR2 variants over 2^16: 0 mismatches. Not matched,
  and left alone: `lshr` on a possibly negative sum, `/ 256` for `>> 8`, i16 and u16 wrapping
  arithmetic, `(x*a)/255`, `(x*a+127)/255`, bias 256 and above, round-up three-input average,
  Paeth, saturating ops, `min` or `max` alone.
- **Stride and channel count:** 53 shapes; 3-of-4 bytes with 3-byte output, bytes 1..2 only,
  sliding windows, padded structs rejected. The only difference is P2.
- **Tails:** 14 kernels, n = 0..70, each buffer ending exactly at a `PROT_NONE` page and
  starting right after one: 0 faults, 0 mismatches. The 3-byte RGB loads and stores do not
  over-read or over-write.
- **Overlap:** `dst = input + k` for k in -24..24 and every input equal to `dst` in turn, up
  to 191,345 calls per build: 0 mismatches. The PNG unfilter recurrence (`left = dst - bpp`)
  always takes the scalar loop. In-place 3-to-4 and 4-to-3 never take the fast path. The only
  in-place hole is P1.
- **8-point lifter:** 32 functions, 3,011 vectors including `i32::MIN/MAX`: 0 mismatches.
  Product terms, saturation, a clamp in the middle, per-row shifts, i16 stage truncation are
  not matched. Linearity is proved by both solvers over all inputs, not inferred from probes.
  Its memory model is P3 and P4. The 8x8 separable kernel is unreachable from IR (the lifter
  only builds `separable_2d=False`).
- **Vectorized-skip gate:** 124 scalar loops inside vectorized functions (unroller prologues)
  still reached the lifter; 0 were accepted, 100 of them by an unrelated rule ("secondary
  counter must start at 0"). The gate held, by a different check than the W2a report names.
- **Feature gating:** 8 target configurations; nothing rewritten without AVX2 or with
  `+avx2,-avx`.

## 3. Trusted base, stated plainly

### Track 1

- **The 63 AnTT statements say nothing about emitted code.** They are 21 instruction forms
  times three facts: encodes to these bytes, these bytes decode to it, does not encode without
  the feature. Confirmed on a cold cache: `axioms: none`, 6.0 s. All are legacy SSE encodings
  with fixed registers (`xmm0`, `xmm1`, `rax`, `[rdi]`); one is an aligned `movdqa` load that
  the emitter never asks for. Byte for byte, 0 of the 21 occur among the 9,160 instructions of
  the native Pare-built library, 0 in the baseline build, 0 in the `-ssse3` build, 1 (`pshufb
  xmm0, xmm1`, 12 times) in the `+ssse3` build. On an AVX host LLVM emits VEX forms, and in
  one table scan a `vgf2p8affineqb`. No statement mentions a load from the buffer, a loop, a
  page test or a result. The module docstring says as much.
- **A warm cache skips the checker.** `inline_certificate`
  (`tools/pare_x86_cegis_vec/proof.py:289-317`) compares the cached file with a pinned hash:
  0.2 ms, no AnTT run.
- **LLVM's lowering of the emitted IR** (`llc -O`, no IR optimization after the rewrite) is
  trusted. The Rust-side validator (`src/bin/llvm/loopsynth.rs`) checks leaf calls and is not
  run at all for inline-only modules.
- **The emitted control flow is not what is proved.** `bounds`, `whole_page`, `reduction`,
  `schedule` and the short-scan lemma are hand-written models of the CFG, proved once per
  shape. That the CFG matches them rests on reading and on the runs in section 2.
- **Reads past the first stop byte** stay inside the declared length and inside the page of a
  byte the original loop reads. For a raw pointer with an overstated bound they are outside
  the Rust object. No fault in any overstated-bound case; this is fault safety, not provenance.
- **The lemma cache** (S1).

### Tracks 2 and 3

- **What the IR-side proof states:** for one iteration of the matched block, the stored bytes
  equal the spec applied to free symbols standing for the loaded bytes, for all inputs, by
  both solvers. Plus one loop-independent interval lemma that is not tied to the emitted guard
  text. Not stated: memory order within the iteration, the trip count, which bytes are read,
  which addresses a base denotes, calls. Every wrong-code defect above lives there.
- **Table contents** come from a regular-expression parser of printed IR.
- **Machine code, by the authors' own account:** decoded kernels are checked by a hand-written
  Python x86 model at bounded lengths (bitpack: to 129 bytes for Family C, 66 to 72 for A and
  B), with no induction; AnTT seals cover encodings, feature gates and concrete evaluations of
  single instructions, not a kernel; the proof cache is "a trust boundary". None of this was
  tested by this audit.

### All three

- **The machine** (section 5): solver verdicts, caches, seals and test results computed on it.

## 4. Not audited

For `pare_x86_bitpack` and `pare_x86_pixel_math`: `smt_verify.py`, `proof.py` (`certify`,
caches, `embed`, `linked`), `antt_cert.py` and the committed seals. Open, with nothing run:

- uninitialized registers and flags, addressing and `LEA`, operand widths, alignment
  (Iter-14 C1 to C4, S3L);
- whether any checked length enters each loop's back edge (M7, S2L);
- wrong `pext`/`pdep` masks, GFNI matrices, rounding, shift and clamp mutants; the pixel_math
  "sound accelerations" (the pack lemma, the ring congruence for 8x8, the memory word cache);
- whether the committed seals check with `axioms: none`, and what they state.

Three things the IR reviewers noticed while reading, which nobody ran: pixel_math
`proof.py:461-475` appears to count a publicly computable cache record as a hit; its
`_decoded_lengths` are 0, 1, 7, 8, 9, 15, 16, 17 (plus 31, 32, 33 for three kernels), which,
if they are bytes, never enter a 64-byte unrolled body; and `_check_inplace` covers Swizzle4,
premultiply and affine 1-to-1 while `ir_rewrite.py:917` also grants the in-place exemption to
`add_wrap` and `sub_wrap`. Treat these as leads, not findings.

Also not done: native runs at lengths of 2^31 and above for Tracks 2 and 3 (guards proved
symbolically only); `Option`/`Result` return shapes and k=1, k=2 validating packers at the
rustc level; LTO and Cargo builds; a native differential test of a Train-50 function.

## 5. The workstation has a failing CPU core

- **Windows hardware-error log** (`Microsoft-Windows-WHEA-Logger`, event 19, "corrected
  hardware error, Processor Core"): 14 events since 2026-09-03, 8 of them since 12-13, three
  on 12-21 at 08:29, 12:48 and 13:25 (the last during this audit). Types "Internal parity
  error" and "Translation Lookaside Buffer Error". Always Processor APIC ID 32 or 33.
- **A binary with no Pare code miscomputes.** The Track 1 control (plain-rustc harness and
  library, single thread, fixed inputs) returned 1 or 2 wrong results out of 146.5 million
  calls in 4 of 15 runs with address randomization on, close together in time, and once then
  died with `trap invalid opcode` at an address that holds a valid `cmp` instruction. 12 of 12
  runs under `setarch -R` were clean. 648 parallel sha256 runs over a fixed 1 GiB file agreed.
  Script: `target/fable15-audit/common/hw_check2.sh`.
- **The guest kernel log** has dozens of segfault, general-protection and invalid-opcode lines
  in 7 hours for Z3, Bitwuzla, CPython, libc, LLVM and antt-core. Some are deliberate
  guard-page tests. Jumps to address 0 in `antt-core` and into data in solver libraries are
  not. One reviewer saw a cold certification die twice (`verifier exited -11`, then `-6`;
  the audit's 6 GiB memory cap may also explain that one), the other an `antt-core` failure
  that passed on retry.

What follows from it:

- The "intermittent solver crash under load" recorded since Iter 13 is most likely this, not a
  solver bug. The VM restart during Iter 14 may have been too.
- A transient fault makes a spurious mismatch or a crash. It does not make a wrong rewrite
  agree with its original 1.4 billion times. The clean results stand. The first exhaustive
  SWAR run did show a mismatch and a SIGSEGV on the Pare build; the control showed the same
  kind on rerun, and the run was repeated clean with randomization off.
- A defect that is real reproduces every time. All 15 here did, twice.
- For the project: a wrong `unsat`, a wrong cached proof or a wrong seal computed on this core
  cannot be excluded. Both solvers failing the same way on one query is unlikely; caches and
  seals persist whatever was computed. Validation-16 numbers from this machine can carry
  spurious failures. Re-running on healthy hardware, or at least twice, is the cheap answer.

I changed no system setting.

## 6. Where the reports and what I found differ

| claim | found |
|---|---|
| T2 report: Iter-14 classes M1, M2, M3, M4, M6, M12, S1L "closed by construction" | M1 (stride) and M12 (features) held. M2 holds for step equality, not for the trip count (B3). M3 holds for linkage and offset, not for contents (B4, B6, B7). M4: the guard is sound, the equal-pointer exception is not (B2). S1L: not for B5, and it does not cover the leaf's block reads (B1). |
| T3 report 3.3: "rejects loops with decoupled counters"; "in-place fast path only for proven in-place-safe kernels" | P2; true of the kernels and still wrong for the loop (P1). The header claim of complete loop-body consumption does not hold for the 8-point path (P3). |
| T3 report section 4: 22 live Train-50 sites in 10 modules | 0 modules with sites at HEAD over the same 224 files (`t3-ir/train_scan.sh`). The W2a report says the same for default builds. |
| T1 report | Accurate where checked: 63 statements, `axioms: none`; suites 63 and 46; its trusted-base paragraph matches section 3. |
| the brief: worktree ready to run | `target/release` had no `pare-ir`; `cargo build --release --locked` was needed (build output only). |

Split hygiene: only Train-50 directories (`train25_harvest`, `train50_extra_harvest`) and
synthetic sources were read or built. Nothing named validation or sealed was listed, read or
built, and the parent directory was never listed.

## 7. Reproducing

```
A=target/fable15-audit
bash $A/t2-ir/repro_D1.sh          # B1; likewise D2 (B2), D3 (B3), D4 (B4), D5 (B5), D6 (B6), M2 (B7), M1 (B8)
bash $A/t3-ir/repro_D3.sh          # P3; likewise D2 (P2), D1 (P1), H1 (P4), M1 (P5), M2 (P6)
bash $A/t1/repro_T1M1_ir_cache.sh  # S1
bash $A/common/auto_check.sh       # B1 to B4 under PARE_AUTO=1
bash $A/t1/build.sh native-o3-iso iso -Copt-level=3 -Ctarget-cpu=native && bash $A/t1/run.sh native-o3-iso
bash $A/t1/swar.sh native-o3-iso -Copt-level=3 -Ctarget-cpu=native
bash $A/t1/probe.sh full "+sse2,+sse3,+ssse3,+sse4.1,+sse4.2,+avx,+avx2,+bmi,+popcnt"
bash $A/t1/totals.sh               # one line per Track 1 configuration
bash $A/t1/mutants.sh              # Track 1 against the Track 2 and 3 defect classes
bash $A/t1/lut_parse_check.sh; bash $A/t1/antt_scope.sh; bash $A/t1/antt_match.sh
bash $A/common/hw_check2.sh        # section 5
```

My re-runs of the reviewers' reproducers are in `target/fable15-audit/logs/verify-t2-ir.log`
and `verify-t3-ir.log`; Track 1 logs are `logs/t1-*.log`.
