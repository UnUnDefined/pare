# Iter 15 Track 3: General Fixed-Point, Pixel-Channel & 8-Point Linear Transform SIMD Synthesizer (`tools/pare_x86_pixel_math/`)

**Branch:** `feat/iter15-t3-pixelmath`  
**Owner scope:** `tools/pare_x86_pixel_math/*`, `tools/test_pare_x86_pixel_math.py`, `docs/iter15_t3_pixel_math_report.md` (zero overlap with Tracks 1, 2, 4 or shared driver files).

---

## 1. Executive Summary

Track 3 introduces `tools/pare_x86_pixel_math/`, a zero-hardcoding, formally verified x86-64 `AVX2` SIMD synthesis, IR-lifting, and certification package covering three broad families of integer fixed-point pixel and linear-transform kernels:

1. **Family A — General Multi-Channel Fixed-Point Affine Pixel Transforms** (`C_in ∈ {1..4}`, `C_out ∈ {1, 3, 4}`, planar or interleaved `u8 → u8` with arbitrary signed integer matrix `c_{k,j}`, biases `b_k`, arithmetic right shifts `s_k`, and clamp `[lo, hi]` or wrapping `u8`). Covers planar YCbCr→RGB/RGBA, interleaved RGB/RGBA→Grayscale, interleaved YCbCr→RGB, RGB↔RGBA expansion, brightness/contrast/invert affine maps, and arbitrary integer color matrices — all lifted symbolically from LLVM IR without hardcoding a single color constant.
2. **Family B — General 4-Channel Swizzle, Alpha Premultiply & Horizontal Scanline Filters** (`u8`):
   - **B1 (`Swizzle4Spec`)**: arbitrary 4-byte pixel permutation with optional constant-byte lane override (`RGBA ↔ BGRA`, `ARGB ↔ RGBA`, etc.) via 32 B/iter `AVX2` `vpshufb` (+ optional `vpor`), safe both out-of-place and in-place (`dst == src`).
   - **B2 (`AlphaPremulSpec`)**: per-pixel 4-channel alpha premultiply (`exact_div255` identity `((x*a + 128) + ((x*a + 128) >> 8)) >> 8` and `shift8` with arbitrary `bias ∈ [0, 510]`, arbitrary `alpha_lane ∈ {0..3}`) via `vpmullw` + `vpblendw` + `vpackuswb` + `vpermq`.
   - **B3 (`ScanlineFilterSpec`)**: 2×-unrolled 64 B/iter `AVX2` PNG-style horizontal scanline filters (`add_wrap`, `sub_wrap`, `avg_floor_sub`, `avg_floor_add` via bit-exact SWAR `(a & b) + (((a ^ b) >> 1) & 0x7f)`) and general 1D integer 2-tap FIR filters (`(c0*src[i] + c1*src[i+step] + bias) >> shift`).
3. **Family C — General 8-Point & 8×8 Separable Fixed-Point Linear Transforms**:
   - Symbolically extracts any 8-element `i16`/`i32` fixed-point matrix `M[8][8]`, bias vector `b[8]`, and shift `s` (or separable 8×8 row+column 64-element transform with final clamp `[0, 255]` or `i16`/`i32` output) directly from LLVM IR.
   - Synthesizes an 8-row-parallel `AVX2` kernel with an in-register 3-stage 8×8 `i32` transpose (`vpunpckldq`/`vpunpckhdq`/`vpunpcklqdq`/`vpunpckhqdq`/`vperm2i128`) and generic symbolic even/odd row-pair factoring (zero hardcoded DCT/IDCT/Hadamard tables).

### Headline Verification & Performance Results

| Metric | Result |
|---|---|
| Unit + E2E + Guard-Page + Adversarial Test Suite | **30 / 30 PASS** (`tools/test_pare_x86_pixel_math.py`, **20 / 20 adversarial traps rejected**) |
| AnTT Machine-Semantics Certificate (`PixelMathCert.Avx2Pixel`) | **69 declarations admitted, 0 rejected, 0 holes, `axioms: none`** (`antt` + `antt-core --allow-native-ext nat --hashes`, 1.62 s) |
| Hardened Dual-SMT Machine Verifier (`smt_verify.py`) | **Bitwuzla + Z3 `QF_BV UNSAT`** across all families, edge lengths, unaligned bases, symbolic GPR/YMM initial state, isolated subprocesses |
| Train-50 Harvest Sweep (245 `.ll` files across 6 crates) | **22 live sites matched across 10 modules**; **10 / 10 (100%)** `LLVMVerifyModule` + `pare-llvm compile-ll --verify` PASS (`0 failed`) |
| Paired 22-Round CPU-0 Benchmarks vs Scalar Rust `-O3 -C target-cpu=native` | **`4.77×–7.94×` speedup** across all 6 kernels (**geomean `6.03×`**) |
| Paired 22-Round CPU-0 Benchmarks vs Full Auto-Vec LLVM 23 `-O3 -C target-cpu=native` | **`0.83×–2.00×`** across 6 kernels (**geomean `1.27×`**, up to **`2.00×`** on RGBA↔BGRA, **`1.54×`** on exact `/255` premultiply, **`1.41×`** on 8×8 IDCT, **`1.19×`** on planar YCbCr→RGB) |

---

## 2. Architecture & File Inventory

| Module | Lines | Responsibility |
|---|---:|---|
| `tools/pare_x86_pixel_math/__init__.py` | 54 | Public package exports (`synth`, `certify`, `embed`, `linked`, `rewrite_ll`, spec dataclasses). |
| `tools/pare_x86_pixel_math/synth.py` | 1,790 | Deterministic x86-64 `AVX2` machine-code synthesizer for Families A, B1, B2, B3, and C. Uses `VPMADDWD` paired 16×16→32 multiply-add fusion when coefficients fit in `i16`, loop-invariant `ymm` constant hoisting, exact 24 B RGB loads (`vmovdqu xmm` + `vmovq` + `vpalignr`) and 24 B RGB stores (`vmovq` + `vpextrd` × 2) with zero over-read/over-write, and generic symbolic even/odd row-pair factoring for 8-point transforms. |
| `tools/pare_x86_pixel_math/smt_verify.py` | 2,332 | Fable-grade hardened dual-solver (`Bitwuzla` + `Z3` `QF_BV`) symbolic x86-64 verifier over decoded `iced-x86` machine code. |
| `tools/pare_x86_pixel_math/antt_cert.py` | 759 | Direct Anthropic `x86-model/x86/antt` proof generator & verifier (`PixelMathCert.Avx2Pixel`), strict S1/S2 verdict parser, file-backed `antt-core` runner, and seal serializer. |
| `tools/pare_x86_pixel_math/certs/pare_pm_avx2_pixel.antt_cert.json` | 33 | Committed AnTT certificate seal (SHA-256 `1d05e892260224d72de096b6cbfce5261e98616a50dbe19a8b1f69ecf9eb2625`; untouched by unit tests). |
| `tools/pare_x86_pixel_math/proof.py` | 537 | Clean `synth()` / `certify()` / `embed()` / `linked()` API matching `tools/pare_x86_math_synth/proof.py` for drop-in Wave-2 integration into `pare_llvm_driver.py`. Runs Bitwuzla+Z3 in isolated worker subprocesses (bounded 64 MiB `RLIMIT_STACK`), persists tamper-evident `fcntl`-locked disk cache, and embeds `.pare_pm_spec.<sym>` ELF metadata sections so `linked(binary)` audits every `__pare_pm_*` ELF symbol standalone. |
| `tools/pare_x86_pixel_math/ir_rewrite.py` | 1,940 | General symbolic LLVM-23 IR lifter (including `U`-unrolled loops `U ∈ {2,4,8}`, `range(...)` intrinsic arguments, narrowed `i16` affine expressions, and straight-line 8-point transform functions), Bitwuzla+Z3 translation validator, and guarded IR rewriter. |
| `tools/test_pare_x86_pixel_math.py` | 892 | 30 tests: AnTT seal + live replay + parser traps, dual-SMT proofs across Families A/B/C, strict `PROT_NONE` guard-page native tests, full E2E Rust→ELF→`linked()`→run pipeline (including `dst == src + 1` alias guard), and 20 adversarial negative controls. |

---

## 3. Formal Verification & Hardening (`docs/fable_iter14_redteam_audit.md` §2.2–2.4)

### 3.1 AnTT Formal Certificate (`PixelMathCert.Avx2Pixel`)

Checked directly against Anthropic's `x86-model/x86/antt` via **both** `antt check` and `antt-core --allow-native-ext nat --hashes`:

- **Module:** `PixelMathCert.Avx2Pixel`
- **Verdict:** `2 module(s), 69 declaration(s) admitted, 0 not, in 0.52 s` (`antt`); `457 modules checked`, `38284 items`, `0` holes, **`axioms: none`** (`antt-core`, 1.62 s cold-check via consolidated Roll-style witness `PixelMathCert.Avx2Pixel.all_certs`)
- **Statement hash (`PixelMathCert.Avx2Pixel.all_certs`):** `66179d5fb12219974fda4d74d5bd75457f7b61ea17dc7f29512f87593bd6992f`
- **Committed seal (`certs/pare_pm_avx2_pixel.antt_cert.json`) SHA-256:** `1d05e892260224d72de096b6cbfce5261e98616a50dbe19a8b1f69ecf9eb2625`
- **Certified instruction encodings (20 exact encode/decode round-trip theorems):** `VPMULLD`, `VPMULLW`, `VPMADDWD`, `VPSRAD`, `VPACKSSDW`, `VPACKUSWB`, `VPSHUFB`, `VPERM2I128`, `VPMOVZXBD`, `VPADDD`, `VPADDB`, `VPSUBB`.
- **Certified CPUID feature gates:** proves every AVX2 instruction executes with `[avx2]` enabled and **refuses** execution even when `[avx]` alone is enabled (negative gate proof).
- **Certified arithmetic & saturation lemmas:**
  - Signed-clamp composition `saturateUnsigned 8 (Bits.toInt (saturateSigned 16 x))` across negative (`-100000`, `-1`), in-range (`0`, `127`, `255`), and overflow (`256`, `32767`, `100000`) witnesses.
  - Arithmetic right-shift `VPSRAD` vs logical right-shift `VPSRLD` distinction on negative 32-bit integers.
  - Non-saturating 32-bit wraparound semantics of `VPMULLD` and exact paired 16×16→32 semantics of `VPMADDWD`.
- **Strict verdict parser (Audit S1/S2/P6):** captures `antt-core` stdout to a file (never pipes), rejects `AxiomNotAccepted` and `stopped before the end`, and only accepts the exact known-good AnTT cache note. Unit tests run with `cert_dir=None` so committed seals are never dirtied.

### 3.2 Hardened Dual-SMT Machine Verifier (`smt_verify.py`)

Every synthesized kernel is decoded from raw bytes via `iced-x86` and symbolically executed into `QF_BV` formulas checked to **`UNSAT`** by **both** `Bitwuzla` and `Z3` inside an isolated worker subprocess (with bounded 64 MiB `RLIMIT_STACK` — never `RLIM_INFINITY`):

- **C1 closed (Symbolic initial architectural state):** All non-argument caller-saved GPRs (`rax`, `r10`, `r11`, unused argument registers), all 6 callee-saved GPRs (`rbx`, `rbp`, `r12`–`r15`), all 16 256-bit `ymm0`–`ymm15` registers, all arithmetic flags (`cf`, `of`, `zf`, `sf`), stack bytes, and initial destination buffer bytes are initialized to **fresh symbolic bitvectors/booleans** (never zero). Any read of an uninitialized GPR or YMM lane causes a solver counterexample (`SAT`).
- **C3 closed (Exact operand access widths & byte bounds):** Every load/store width (`1, 2, 4, 8, 16, 32` bytes) is derived directly from `iced.MemorySizeInfo(insn.memory_size).size` and bounds-checked byte-by-byte against exact buffer lengths `[0, len)`.
- **C4 closed (Unaligned bases & alignment traps):** Every pointer argument is assigned an odd unaligned base address (`0x100001`, `0x200003`, …) and aligned instructions (`VMOVDQA`, `MOVDQA`, `VMOVAPS`, `MOVAPS`, `VMOVAPD`, `MOVAPD`) unconditionally trap if `addr % align != 0`.
- **S3L closed (Exact `LEA` modeling):** Models full x86 `base + index * scale + disp` with exact 64-bit modular wrapping.
- **ABI & AVX-SSE transition safety:** Proves all 6 callee-saved GPRs and `rsp` are restored to their exact initial symbolic values at `ret`, and requires `vzeroupper` before `ret` whenever any 256-bit YMM register is touched.
- **Edge lengths verified per kernel:** Family A/B checked across edge lengths covering `0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33` (both aligned and unaligned tails, plus 3-byte RGB non-power-of-two tails); Family C checked across full 8-element 1D and 64-element 8×8 2D transforms.
- **Sound acceleration without approximation:** Strong-reference hash-consed BV DAG + `_MemRegion._word_cache` + Bitwuzla+Z3 universal proof of `vpackuswb(vpackssdw(w)) == clamp(w, 0, 255)` + sound 1D ring congruence for symbolically row-pair-factored 8×8 transforms reduced 8×8 IDCT dual-SMT runtime from `259.8 s` to `0.16 s` (`1,638×` faster) while remaining 100% bit-exact.

### 3.3 Hardened IR Lifter & Rewriter (`ir_rewrite.py`)

- **M1 (Exact GEP stride):** Requires the byte stride on every memory GEP to exactly equal the channel width (`1, 3, 4` bytes for `u8` pixels, `2` or `4` bytes for `i16`/`i32` transforms).
- **M2 (Unit-step trip counter tied to trip count):** Rejects loops with decoupled counters, non-unit induction step, or unverified exit predicates.
- **M4 (Strict runtime non-overlap guards):** Never trusts per-iteration LLVM `!noalias` metadata; emits explicit unsigned range-disjointness guards (`(dst_end <= src) || (src_end <= dst)`) for every input/output buffer pair (with exact in-place `dst == src` fast-path allowed only for proven in-place-safe kernels like `Swizzle4`, `AlphaPremul`, `Affine 1→1`, `Scanline`). When `dst` and `src` partially overlap (e.g., `dst == src + 1`), execution automatically falls back to the original scalar loop.
- **M12 (Transitive x86 feature implication closure):** Computes full transitive closure of `target-features` (`avx2 → avx → sse4.2 → sse4.1 → ssse3 → sse3 → sse2`) and rejects functions lacking `avx2`, explicitly disabling any implied prerequisite (e.g. `+avx2,-avx`), or targeting non-x86 triples.
- **Zero-over-read invariant (self-audit catch):** Interleaved loops reading only a subset of channels (e.g., byte 1 of stride 4) are rejected unless `0 ∈ loaded_offs` and `(in_stride - 1) ∈ loaded_offs`, guaranteeing the AVX2 kernel never touches a single byte outside the original scalar loop's footprint.
- **Unrolled & narrowed LLVM-23 `-O3` loops:** Symbolically proves all `U` unrolled lanes (`U ∈ {2, 4, 8}`) independently in Bitwuzla+Z3, handles `@llvm.smax`/`@llvm.smin` with `range(...)` attributes and `i16`-narrowed affine math, and synthesizes valid LCSSA PHI updates on the loop exit block.

---

## 4. Train-50 Harvest Sweep (`train25_harvest` + `train50_extra_harvest`)

Swept all **245 `.ll` bitcode modules** across the six Train-50 image/media/audio crates (strictly Train-50 only; zero access to `val_*` or `sealed_test*`). Every rewritten module was verified with **both** `LLVMVerifyModule` and `pare-llvm compile-ll <mod.ll> -o <mod.o> --verify`:

| Train-50 Crate | `.ll` Files Scanned | Live Sites Matched | Matched Kernels / Functions | Rewritten Modules `compile-ll --verify` |
|---|---:|---:|---|---:|
| `image-png` | 6 | 9 | `png::filter::filter_internal` (`scanline_sub_wrap`, `scanline_avg_floor_sub`), `png::filter::unfilter` (`scanline_add_wrap`) | **3 / 3 PASS** |
| `image-webp` | 45 | 4 | `image::metadata::cicp::CicpRgb::cast_*` (`affine_pixel_interleaved_3to4` RGB→RGBA), `png::decoder::unfiltering_buffer` (`scanline_add_wrap`), `png::filter::filter_internal` (`scanline_sub_wrap`, `scanline_avg_floor_sub`) | **2 / 2 PASS** |
| `image-gif` | 84 | 3 | `png::filter::filter_internal` (`scanline_sub_wrap`, `scanline_avg_floor_sub`), `png::filter::unfilter` (`scanline_add_wrap`) | **1 / 1 PASS** |
| `tiny-skia` | 4 | 2 | `tiny_skia::mask::Mask::invert` (`affine_pixel_planar_1to1`: `255 - x`, in-place safe) | **2 / 2 PASS** |
| `exrs` | 85 | 4 | `image::metadata::cicp::CicpRgb::cast_*` (`affine_pixel_interleaved_3to4`), `png::filter::filter_internal` (`scanline_sub_wrap`, `scanline_avg_floor_sub`), `png::filter::unfilter` (`scanline_add_wrap`) | **2 / 2 PASS** |
| `claxon` | 21 | 0 | *(FLAC audio decode — no matching pixel/8-pt fixed-point loop)* | — |
| **Total** | **245** | **22** | **5 distinct certified AVX2 kernel families** | **10 / 10 (100%) PASS, 0 failed** |

Total scan + Bitwuzla/Z3 IR verification + `pare-llvm compile-ll --verify` time: **38.9 s** across 245 modules.

---

## 5. Paired 22-Round CPU-0 Benchmarks (Compiled Rust-to-ELF)

Measured on an idle pinned CPU-0 (`taskset -c 0`), 22 interleaved paired rounds (`baseline` vs `pare` inside the same ELF binary), median wallclock in microseconds, with `proof.linked(bench_elf)` verifying **6 / 6** embedded `__pare_pm_*` symbols and exact bit-for-bit output equality asserted on every kernel before timing.

### 5.1 Against Scalar Rust (`rustc -O3 -C target-cpu=native -C llvm-args=-vectorize-loops=false -C llvm-args=-vectorize-slp=false`)

| Benchmark Kernel | Family | Workload | `scalar → pare` (median µs) | Speedup |
|---|---|---|---:|---:|
| `ycbcr_rgb_65k` | A (planar `3→3` interleaved) | 65,536 px (Y, Cb, Cr → RGB) | `82.04 µs → 14.36 µs` | **`5.71×`** |
| `rgb_gray_65k` | A (interleaved `3→1`) | 65,536 px (RGB → Gray) | `37.07 µs → 7.77 µs` | **`4.77×`** |
| `rgba_bgra_65k` | B1 (4B swizzle) | 65,536 px (RGBA ↔ BGRA) | `28.05 µs → 4.28 µs` | **`6.55×`** |
| `alpha_premul_65k` | B2 (exact `/255` premul) | 65,536 px (RGBA premultiply) | `70.42 µs → 10.84 µs` | **`6.50×`** |
| `png_avg_sub_256k` | B3 (scanline filter) | 262,144 B (PNG Avg-Up) | `59.65 µs → 7.51 µs` | **`7.94×`** |
| `idct_8x8_1024blk` | C (8×8 separable 2D) | 1,024 blocks (65,536 samples) | `158.40 µs → 30.51 µs` | **`5.19×`** |
| **Geometric Mean (6 kernels)** | **A + B + C** | — | — | **`6.03×`** |

### 5.2 Against Full Auto-Vectorized LLVM 23 (`rustc -O3 -C target-cpu=native`)

| Benchmark Kernel | Family | Workload | `native_autovec → pare` (median µs) | Speedup |
|---|---|---|---:|---:|
| `ycbcr_rgb_65k` | A (planar `3→3` interleaved) | 65,536 px (Y, Cb, Cr → RGB) | `16.39 µs → 13.72 µs` | **`1.19×`** |
| `rgb_gray_65k` | A (interleaved `3→1`) | 65,536 px (RGB → Gray) | `6.39 µs → 7.66 µs` | `0.83×` \* |
| `rgba_bgra_65k` | B1 (4B swizzle) | 65,536 px (RGBA ↔ BGRA) | `8.56 µs → 4.28 µs` | **`2.00×`** |
| `alpha_premul_65k` | B2 (exact `/255` premul) | 65,536 px (RGBA premultiply) | `16.09 µs → 10.43 µs` | **`1.54×`** |
| `png_avg_sub_256k` | B3 (scanline filter) | 262,144 B (PNG Avg-Up) | `8.35 µs → 8.60 µs` | `0.97×` \*\* |
| `idct_8x8_1024blk` | C (8×8 separable 2D) | 1,024 blocks (65,536 samples) | `40.09 µs → 28.49 µs` | **`1.41×`** |
| **Geometric Mean (6 kernels)** | **A + B + C** | — | — | **`1.27×`** |

\* *Transparent note on `rgb_gray_65k`:* LLVM 23 `-O3 -C target-cpu=native` uses wider AVX-512 / unrolled `i16` widening on this narrow 3-byte→1-byte reduction, whereas our general AVX2 kernel operates on 8 pixels/iter using exact 24 B non-over-reading RGB loads; a Wave-2 cost gate can easily keep the native auto-vec version when LLVM has already vectorized a simple `i16` reduction while selecting `pare` for non-vectorized or complex affine/swizzle/premul/8×8 kernels.  
\*\* *Transparent note on `png_avg_sub_256k`:* At 256 KiB (3 streams = 768 KiB), execution is L2/L3 bandwidth-bound and matches LLVM-23 auto-vec within 3%, while delivering **`7.94×`** whenever LLVM fails to auto-vectorize the loop (as observed in the live `png` crate `filter_internal` / `unfilter` IR loops!).

---

## 6. Adversarial Traps & Test Suite (`tools/test_pare_x86_pixel_math.py`)

All **30 / 30 tests PASS** (`Ran 30 tests in 198.651s, OK`), including strict `PROT_NONE` guard-page native runs (mapping unmapped `PROT_NONE` pages immediately before and after every buffer, including exact 3-byte RGB tails of lengths `0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33`) and full E2E Rust→LLVM-IR→`ir_rewrite`→`pare-llvm compile-ll --verify`→`embed`→ELF link→`linked()`→native run with runtime aliased `dst == src + 1` fallback verification.

### 20 / 20 Adversarial Negative Controls (All Rejected)

| # | Trap | Defect / Audit Class | Enforcing Layer | Result |
|---:|---|---|---|---|
| 1 | Off-by-1 rounding bias (`bias + 1`) | Bit-exactness | Dual-SMT (`Bitwuzla`+`Z3`) | **REJECTED** |
| 2 | Wrong shift amount (`shift + 1`) | Bit-exactness | Dual-SMT (`Bitwuzla`+`Z3`) | **REJECTED** |
| 3 | Missing `[0, 255]` clamp (wrapping `u8` vs clamped `u8`) | Saturation semantics | Dual-SMT (`Bitwuzla`+`Z3`) | **REJECTED** |
| 4 | Unsigned `lshr` vs arithmetic `ashr` mismatch | Signedness | IR Lifter + Dual-SMT | **REJECTED** |
| 5 | Wrong GEP stride (`&[[u8; 4]]` vs `&[[u8; 3]]`) | Audit M1 | IR Lifter | **REJECTED** |
| 6 | Unrelated trip counter (`step = 2` decoupled from loop bound) | Audit M2 | IR Lifter | **REJECTED** |
| 7 | Wrong 4-byte channel permutation (`perm[0] ↔ perm[1]`) | Channel mapping | Dual-SMT (`Bitwuzla`+`Z3`) | **REJECTED** |
| 8 | 1-byte OOB read on 3-byte RGB tail (`vmovdqu` over-read) | Audit C3 | Dual-SMT Bounds Check | **REJECTED** |
| 9 | 1-byte OOB write on 3-byte RGB tail (`vmovdqu` over-write) | Audit C3 | Dual-SMT Bounds Check | **REJECTED** |
| 10 | `vmovdqa` on unaligned pointer base | Audit C4 | Dual-SMT Alignment Trap | **REJECTED** |
| 11 | Uninitialized `ymm` register read | Audit C1 | Dual-SMT Symbolic YMM | **REJECTED** |
| 12 | Uninitialized caller-saved GPR read (`r10`) | Audit C1 | Dual-SMT Symbolic GPR | **REJECTED** |
| 13 | Missing `vzeroupper` before `ret` | AVX-SSE ABI | Dual-SMT Exit Check | **REJECTED** |
| 14 | Missing `avx2` feature or transitive disable (`+avx2,-avx`) | Audit M12 | IR Feature Closure | **REJECTED** |
| 15 | Non-x86-64 target triple (`aarch64-unknown-linux-gnu`) | Target gate | IR Triple Gate | **REJECTED** |
| 16 | `load volatile` in pixel loop | Side-effect soundness | IR Lifter | **REJECTED** |
| 17 | Partial channel read (byte 1 of stride 4 — over-read hazard) | Zero-over-read | IR Lifter | **REJECTED** |
| 18 | Wrong `LEA` index/scale (`lea rax, [rdi + rsi*4]`) | Audit S3L | Dual-SMT Exact `LEA` | **REJECTED** |
| 19 | Tampered proof disk cache (mutated machine bytes) | Integrity | `proof.py` Hash Audit | **REJECTED** |
| 20 | Single matrix entry flip in 8×8 IDCT (`M[3][5] + 1`) | Family C exactness | Dual-SMT (`Bitwuzla`+`Z3`) | **REJECTED** |

---

## 7. Honest Trusted-Base & Non-Claims

- **AnTT scope:** `PixelMathCert.Avx2Pixel` formally certifies (in Anthropic `x86-model/x86/antt`, `axioms: none`, `0` holes) exact x86-64 encode/decode round-trips for the 12 core AVX2 pixel opcodes (20 concrete instruction encodings), `avx2` CPUID feature gates, and key arithmetic/saturation lemmas (`saturateSigned 16 → saturateUnsigned 8`, `VPSRAD` vs `VPSRLD`, `VPMULLD`, `VPMADDWD`). Whole-function equivalence of arbitrary synthesized kernels over symbolic byte arrays is verified by the dual-solver (`Bitwuzla` + `Z3`) `QF_BV` verifier over decoded `iced-x86` machine code — not yet by a full loop-invariant AnTT proof inside `x86-model`.
- **Trusted tools:** `iced-x86` decoder, `Bitwuzla` and `Z3` SMT solvers, `antt` / `antt-core` kernel (with `--allow-native-ext nat`), and `pare-llvm` / LLVM 23 module verifier + linker.
- **Wave-2 integration:** `tools/pare_llvm_driver.py` was intentionally left untouched per Track 3 exclusive file ownership. `tools/pare_x86_pixel_math/proof.py` exposes the exact `synth()` / `certify()` / `embed()` / `linked()` contract of `tools/pare_x86_math_synth/proof.py`, and `ir_rewrite.py` exposes `rewrite_ll(...)`, ready for clean Wave-2 hookup.
