# Iter 15 Track 2: General Symbolic Bit-Packing, Bit-Unpacking & Bit-Permutation Synthesizer (`pare_x86_bitpack`)

Branch: `feat/iter15-t2-bitpack`
Machine: Intel Core i9-14900K (native `AVX2`, `BMI2`, `GFNI`), WSL2 `ml-workstation`, `rustc 1.99.0-nightly` / LLVM 23.1, Anthropic `x86-model/x86/antt` (`antt` + `antt-core --allow-native-ext nat --hashes`), `Bitwuzla` + `Z3` (`QF_BV`).
ML Split Hygiene: **Train-50 ONLY** (`train25_harvest` + `train50_extra_harvest`). Zero validation or sealed test directories were listed, read, built, or touched.

---

## 1. Architecture & Zero-Hardcoding Symbolic Synthesis

`tools/pare_x86_bitpack/` implements an end-to-end symbolic lifter, x86-64 machine-code synthesizer, Fable-grade hardened dual-SMT verifier, Anthropic `x86-model` AnTT certifier, and guarded LLVM-23 IR rewriter with **zero hardcoded crate names, function names, or byte alphabets**:

| Module | Role |
|---|---|
| `tools/pare_x86_bitpack/synth.py` | Self-contained, zero-relocation x86-64 `AVX2` + `BMI2` (`PEXT`/`PDEP`) + `GFNI` (`VGF2P8AFFINEQB`) synthesizer with automatic algebraic decomposition and pure-`AVX2` fallbacks |
| `tools/pare_x86_bitpack/smt_verify.py` | Fable-grade hardened dual-solver (`Bitwuzla` + `Z3` `QF_BV`) symbolic executor over decoded `iced-x86` machine code |
| `tools/pare_x86_bitpack/antt_cert.py` | Direct Anthropic `x86-model/x86/antt` certifier (`antt` + `antt-core --allow-native-ext nat --hashes`, `axioms: none`, `0` holes) covering instruction encodings, negative CPUID feature gates, and kernel-specific semantic theorems |
| `tools/pare_x86_bitpack/ir_rewrite.py` | General LLVM-23 SSA symbolic lifter (single-block, unrolled `U ∈ {1,2,4,8}`, SLP `<N x i8>`, validating 2-block early-exit, and `phi ptr` slice-iterator loops), Bitwuzla+Z3 translation validator, and guarded IR rewriter |
| `tools/pare_x86_bitpack/proof.py` | Fail-closed `synth()` / `certify()` / `embed()` / `linked()` boundary matching `tools/pare_x86_math_synth/proof.py`, running SMT verification inside an isolated memory-bounded worker subprocess |
| `tools/pare_x86_bitpack/certs/` | 14 committed AnTT certificate seals (`axioms: none`, verified by `antt-core`) |
| `tools/test_pare_x86_bitpack.py` | 28-test suite: all 3 families × strategies, `PROT_NONE` guard pages, AnTT + dual-SMT, 20 adversarial traps, and E2E Rust-to-ELF + `proof.linked()` |

### Three General Bit-Level Families

1. **Family A — General `k`-bit-per-byte Bit-Packing (`BitPackSpec`, `k ∈ {1, 2, 4}`, `lsb`/`msb`, optional validation exit):**
   - Automatically decomposes any arbitrary 256-entry `u8 -> Option<k-bit>` LUT lifted from LLVM IR without hardcoding:
     * **Direct `BMI2 PEXT` (`bmi2_direct_pext`):** Exhaustively checks all `C(8, k)` bit-subsets across all 256 byte values; when `lut[b] == pext8(b, m8)` (`k ∈ {2, 4}`, LSB, non-validating), synthesizes 4× unrolled `pext r64, r64, mask64` (32 input bytes → 8 or 16 output bytes).
     * **GF(2) Affine + Bipartite Validation (`avx2_gfni_affine_k*`):** Solves `A*x ⊕ c == lut[x]` over `GF(2)` via Gaussian elimination on all valid bytes → single `vgf2p8affineqb` maps 32 bytes at once!
     * **Nibble-Separable + Bipartite Validation (`avx2_nibble_xor_k*` / `avx2_nibble_add_k*`):** Solves `lut[b] == t_lo[lo] (+/^) t_hi[hi]` on the `(hi, lo)` bipartite graph (automatically synthesizing hex decoding `'0'..'9','a'..'f','A'..'F'` with zero hardcoding!), combined with exact 8-bit bipartite validation `(v_lo[lo] & v_hi[hi]) != 0` via `vpshufb + vpand + vpcmpeqb + vpmovmskb`.
     * **Active-Row Blend (`avx2_row_blend_k*`) & Universal `BMI2` LUT Fallback (`bmi2_lut_pext` / `scalar_lut`):** Guarantees 100% completeness for arbitrary 256-entry LUTs.
   - Vector packing back-ends: `k=1` → `vpsllw 7 + vpmovmskb` (32B → 4B); `k=2` → `vpmaddubsw + vpmaddwd + vpshufb + vpermd` (32B → 8B); `k=4` → `vpmaddubsw + vpackuswb + vpermq 0xD8` (32B → 16B).
   - Validating ABI returns exact `first_bad_group` without clobbering `dst[first_bad_group..]`, allowing the IR wrapper to resume the original scalar loop at the exact failing group for bit-exact error/panic preservation.

2. **Family B — General `k`-bit-per-byte Bit-Unpacking (`BitUnpackSpec`, `k ∈ {1, 2, 4}`, `lsb`/`msb`, arbitrary `2^k`-entry alphabet):**
   - Primary (`BMI2 + AVX2`): 4× `pdep r64, r64, mask64` (`0x0101...`, `0x0303...`, `0x0F0F...`) + `bswap`/`vpshufb` order fixup + single `vpshufb` alphabet lookup (32 output bytes per iteration).
   - Fallback (pure `AVX2`, no `BMI2`): `vpbroadcastd`/`vpbroadcastq`/`vpermq` + bit-select / `vpunpcklbw` + `vpshufb` alphabet lookup.

3. **Family C — General 8×8 GF(2) Byte-Bit Affine Permutation & Buffer Reversal (`BitPermSpec`):**
   - Extracts `(matrix_qword, imm8)` directly from any LLVM IR byte transform via exact 256-entry GF(2) basis extraction + dual-solver `Bitwuzla + Z3` equivalence proof (rejecting non-affine transforms like `x + 1`).
   - Primary (`GFNI + AVX2`): 2× unrolled 64-byte/iter `vgf2p8affineqb` (+ `vpshufb` + `vperm2i128` for `reverse_bytes=True`) + 32-byte cleanup + XMM `vgf2p8affineqb` scalar tail.
   - Fallback (pure `AVX2`, no `GFNI`): Exact nibble-split decomposition `A*x ⊕ c = (A*(x & 0xF) ⊕ c) ⊕ (A*(x & 0xF0))` using two 16-byte `vpshufb` tables.

---

## 2. Fable-Grade Formal Verification & Soundness Hardening

Every defect class identified in `docs/fable_iter14_redteam_audit.md` (§2.2–2.4) is closed by construction and pinned by 20 adversarial negative controls:

- **C1 (No zero-initialized registers):** `smt_verify.py` initializes ALL non-argument caller-saved GPRs (`rax, rcx, r8..r11`), ALL callee-saved GPRs (`rbx, rbp, r12..r15`), and ALL 16 256-bit YMM registers (`ymm0..ymm15`) to fresh symbolic `BitVec`s, and proves callee-saved GPRs + `rsp` identically restored at `ret` (Traps 08, 09).
- **C2 & S3L (Exact addressing & `LEA`):** Full 64-bit `base + index*scale + disp` (including RIP-relative) for both memory ops and `LEA`, with explicit SMT bounds proofs on symbolic constant-pool reads (never silently masking `& 0xFF`).
- **C3 (Exact operand widths):** Exact `1, 2, 4, 8, 16, 32` byte load/store widths checked byte-by-byte against `[SRC_BASE, SRC_BASE + src_len)`, `[DST_BASE, DST_BASE + dst_len)`, read-only `[CODE_BASE, CODE_BASE + code_len)`, and stack (Traps 11, 12).
- **C4 (Unaligned bases & strict alignment checks):** Verifies on deliberately unaligned bases `SRC_BASE = 0x100001`, `DST_BASE = 0x200003` (plus in-place `0x100001` for forward Family C) and strictly rejects aligned ops (`vmovdqa`/`movdqa`) on unaligned addresses (Trap 10).
- **C5 / S7L (Worker isolation & bounded memory):** `proof.py` runs `smt_verify.py` inside a fresh worker subprocess capped at 4 GiB `RLIMIT_AS` (never setting `RLIMIT_STACK` unlimited). Both `Bitwuzla` and `Z3` consume the identical closed SMT-LIB2 `QF_BV` query and both must return `"unsat"`.
- **M1, M2, M3, M4, M6, M12, S1L (IR soundness):** Enforces contiguous GEP stride == load/store width (Traps 05, 06), synchronized IV step == unroll factor `U` (Trap 07), immutable non-interposable constant LUT globals at offset 0 (Traps 02, 03, 04), explicit runtime overlap guards never trusting per-iteration `!noalias` (verified E2E on `dst = src + 1`), dual-SMT GF(2) affine proof rejecting `x + 1` (Trap 19), full transitive x86 feature negation closure `+avx2,-avx` (Trap 18), and rejection of volatile/atomic ops (Trap 20).
- **AnTT (`antt_cert.py` + `certs/`):** 14 sealed certificates checked by BOTH `antt` (Fable S1/S2 exact full-line verdict parsing, rejecting `AxiomNotAccepted` and truncated parses) and `antt-core --allow-native-ext nat --hashes` (output written to file, fixing P6), proving `axioms: none`, `0` holes, exact encode/decode round-trips, negative CPUID feature gates (`bmi2`, `gfni`, `avx2`, `avx`), and **kernel-specific semantic theorems** (`Bits.pext` on actual `pext_mask`, `Bits.pdep` on actual `pdep_mask`, `AffineInput-transform` on actual `(matrix_qword, imm8)`, and `PmaddOp-apply` on actual `vpmaddubsw` multiplier).
- **VZEROUPPER & ISA Feature Audit:** Rejects any kernel leaving upper YMM state dirty at `ret` (Trap 14) or executing any instruction whose ISA feature is missing from `kernel.required_features` (Trap 18).

### Honest Trusted-Base Accounting
- Machine-code functional equivalence is proved by dual-solver `Bitwuzla + Z3` over our Python x86-64 symbolic executor across bounded lengths covering empty, scalar-only, 1× vector, 1×+tail, and 2× vector backedge+tail (up to 129 bytes for Family C, 66–72 input/output bytes for Families A & B), complemented by native differential + `PROT_NONE` guard-page testing up to 131+ groups.
- AnTT certificates prove instruction encode/decode round-trips, negative CPUID feature gates, and concrete semantic evaluations of `Bits.pext`, `Bits.pdep`, `AffineInput-transform`, and `PmaddOp-apply` against Anthropic's formal x86-64 model with `axioms: none` (they do not yet prove a quantified `∀ n` loop equivalence theorem inside AnTT).

---

## 3. Train-50 Harvest Sweep (`train25_harvest` + `train50_extra_harvest`)

Swept all **1,353** harvested `.ll` files across Train-50 (strictly Train-50 only) in 103.2 s:

| Train-50 Crate | Function | Discovered Family & Kernel | `pare-llvm compile-ll --verify` |
|---|---|---|---|
| `ndarray` (`array-6200befd27e1581a.ll`) | `ArrayRef<bool>::bitxor` | Family C (`BitPermSpec`: `mat=0x0102040810204080, imm8=0x01`, GFNI) | **PASS** |
| `tiny-skia` (`tiny_skia-679c214b90fd99f4.ll`) | `tiny_skia::mask::Mask::invert` | Family C (`BitPermSpec`: `mat=0x0102040810204080, imm8=0xff`, GFNI) | **PASS** |
| `tiny-skia` (`tiny_skia-06c4ac2fb632bb67.ll`) | `tiny_skia::mask::Mask::invert` | Family C (`BitPermSpec`: `mat=0x0102040810204080, imm8=0xff`, GFNI) | **PASS** |
| `fxread` (`fxread-2ace9f97ae9bfce1.ll`) | `fxread::record::Record::rev_comp` | Family C (`BitPermSpec`: `mat=0x0302040812204080, imm8=0x15`, GFNI) | **PASS** |
| `fxread` (`fxread-7ae4ffababedc75e.ll`) | `fxread::record::Record::rev_comp` | Family C (`BitPermSpec`: `mat=0x0302040812204080, imm8=0x15`, GFNI) | **PASS** |
| `fxread` (`fxread-962dd418e494685c.ll`) | `fxread::record::Record::rev_comp` | Family C (`BitPermSpec`: `mat=0x0302040812204080, imm8=0x15`, GFNI) | **PASS** |

- **6 / 6 (100%)** rewritten Train-50 modules passed `LLVMVerifyModule` + `pare-llvm compile-ll --verify`.
- Notably, on `fxread::record::Record::rev_comp`, our general symbolic GF(2) lifter automatically discovered the non-trivial 8×8 GF(2) affine transformation `mat = 0x0302040812204080, imm8 = 0x15` (which maps ASCII `'A'<->'T'`, `'C'<->'G'`, `'a'<->'t'`, `'c'<->'g'`) directly from LLVM-23 SSA IR with zero hardcoding, proved it bit-exact via Bitwuzla + Z3, and compiled it to a 64-byte/iter `VGF2P8AFFINEQB` kernel!

---

## 4. Clean Paired CPU-0 Wallclock Benchmarks (`native -O3 → pare`, 22 Rounds)

Measured on quiet CPU-0 (`taskset -c 0`, Intel Core i9-14900K, 64 KiB working set, 300 inner iterations × 22 alternating paired rounds, median `us/call`), comparing **full LLVM-23 `-O3 -C target-cpu=native`** (auto-vectorization enabled) against **`pare_x86_bitpack`** compiled Rust-to-ELF kernels:

| Family | Rust Kernel | Synthesized ISA Strategy | Native `-O3` → Pare (`us`) | Speedup | Bit-Exact |
|---|---|---|---:|---:|:---:|
| A (`k=1`) | `bench_pack_1bit_lsb` | `AVX2` (`vpsllw + vpmovmskb`) | `2.820 → 0.823` | **3.43×** | OK |
| A (`k=2`) | `bench_pack_2bit_raw` | `BMI2` (`4× pext 0x0606...`) | `1.947 → 1.442` | **1.35×** | OK |
| A (`k=2`, val) | `bench_pack_2bit_val` | `GFNI + AVX2` (`vgf2p8affineqb + vpmaddubsw + vpmaddwd`) | `10.836 → 1.736` | **6.24×** | OK |
| A (`k=4`, val) | `bench_pack_4bit_hex_val` | `AVX2` (`nibble-add + vpmaddubsw + vpackuswb`) | `11.847 → 1.901` | **6.23×** | OK |
| B (`k=1`) | `bench_unpack_1bit_msb` | `BMI2 + AVX2` (`4× pdep + bswap + vpshufb`) | `9.926 → 3.413` | **2.91×** | OK |
| B (`k=2`) | `bench_unpack_2bit_lsb` | `BMI2 + AVX2` (`4× pdep + vpshufb`) | `15.994 → 2.204` | **7.26×** | OK |
| B (`k=4`) | `bench_unpack_4bit_hex` | `BMI2 + AVX2` (`4× pdep + vpshufb`) | `15.708 → 2.370` | **6.63×** | OK |
| C (fwd) | `bench_perm_bitrev` | `GFNI + AVX2` (`2×64B vgf2p8affineqb`) | `0.884 → 0.950` | `0.93×`* | OK |
| C (rev) | `bench_perm_revcomp_2bit` | `GFNI + AVX2` (`vpshufb + vperm2i128 + vgf2p8affineqb`) | `1.515 → 0.871` | **1.74×** | OK |
| C (GF2) | `bench_perm_gf2_scramble` | `GFNI + AVX2` (`2×64B vgf2p8affineqb`) | `0.866 → 0.986` | `0.88×`* | OK |

*\*Note:* On `bench_perm_bitrev` and `bench_perm_gf2_scramble`, LLVM-23 `-O3 -C target-cpu=native` already auto-vectorizes raw-pointer forward loops into 4×-unrolled `vgf2p8affineqb` / AVX2 at the ~70 GB/s L1 bandwidth ceiling (vs `18.86 us` scalar → `0.986 us` GFNI = **19.1×** over scalar loops that LLVM cannot vectorize, such as slice-checked or pointer-aliased loops). On validating bit-packing (Family A), alphabet-mapped bit-unpacking (Family B), and reversed 2-bit reverse-complement (Family C), `pare_x86_bitpack` beats full LLVM-23 `-O3 -C target-cpu=native` by **1.74× to 7.26×**!

---

## 5. Verification Gates

- `tools/test_pare_x86_bitpack.py`: **28 / 28 PASS (100%)** (synthesis oracle across all strategies, `PROT_NONE` guard pages, 14 committed AnTT seals + live replay, isolated Bitwuzla+Z3 dual-SMT, 20 adversarial traps, and full E2E Rust-to-ELF + `pare-llvm compile-ll --verify` + overlap guard + `proof.linked()`).
- Committed AnTT seals under `tools/pare_x86_bitpack/certs/`: **14 / 14 `axioms: none`, `0` holes**, verified by `antt` and `antt-core --allow-native-ext nat --hashes`.
- Zero overlap with Tracks 1, 3, 4: only new files under `tools/pare_x86_bitpack/`, `tools/test_pare_x86_bitpack.py`, and `docs/iter15_t2_bitpack_report.md`.
