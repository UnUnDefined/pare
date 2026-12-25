# Wave 2C Report — Fixed-Width Unrolled Carry-Chains (`MULX`/`ADCX`/`ADOX` on `4×4`, `6×6`, `8×8` Limbs)

**Branch:** `feat/w2c-limbs-unrolled` (base `86db0d9`)  
**Target Open Crates:** `p256` (`4×4` 256-bit), `ark-ff` (`4×4` & `6×6` 384-bit), `num-bigint`, `libtommath` (schoolbook `N`-limb rows, `N ∈ {4, 6, 8}`)

---

## 1. Summary

LLVM 23 lowers fixed-width unrolled `i64 × i64 → i128` schoolbook multiply-accumulate chains to `mulx` with a **single serialized `adc` carry chain** (`0` `adcx`/`adox` emitted in Rust/C ECC and bignum binaries), because existing `limbs.py` only matches counted `for i in 0..n` loops.

Wave 2C adds **fixed-width unrolled `N`-limb (`N ∈ {4, 6, 8}`) dual-carry-chain lowering (`mulx` + `adcx` (CF) + `adox` (OF))**, reusing `kind = "seq_limbs"` with `"unrolled": true` in `params`, with **zero file overlap** against Waves 2A/2B/2D:

- **C++ Recognition & Lowering (`llvm-plugin/evis/evis_seq_limbs_unrolled.cpp`, `+5` lines in `llvm-plugin/evis/evis_seq_lower.cpp`):** Recognizes straight-line `N`-limb (`N ∈ {4, 6, 8}`) `i128` MAC carry chains in both outer-loop bodies and loop-free basic blocks (pure SSA, hybrid, or contiguous memory-backed rows, including Clang's un-CSE'd `gep [8 x i8]` and LLVM's `or disjoint` unrolled indices), concretely self-checks every row with `APInt(128)` before any IR edit, and lowers under `Feat_ADX && Feat_BMI2 && Feat_64Bit` to zero-spill COMDAT leaf kernels or register-allocated ADX/BMI2 inline assembly.
- **Row-by-Row Dual-Solver Formal Verification (`tools/pare_opt_x86/limbs_unrolled_proofs.py`, `limbs_unrolled.py`, `limbs.py`, `planner.py`):** Proves every `N ∈ {4, 6, 8}` (`memory` and `ssa`, `disjoint` and `same_base`) disassembled machine-code kernel in **21.7–44.2 ms per row** in **BOTH Bitwuzla and Z3 (`unsat`, `unsat`)**, enforces `WD-01` (`noundef_gate.judge`), proves step-by-step contract DAG equivalence without nonlinear multiplier blow-up, and refutes all 8 adversarial mutants (4 mutant classes, bypassing `fast_reject`) with literal **`("sat", "sat")`** in both solvers.
- **Clean Verification Matrix:** Release & ASan+UBSan `libevis.so` compile with **0 warnings** under `-Wall -Wextra -Werror` and export **only `llvmGetPassPluginInfo`**; all `14/14` new Wave 2C tests, `64/64` `test_evis_plugin_core.py`, `54/54` `test_evis_cpp_fuzz_hardening.py`, `12/12` (`11` pass, `1` expected skip) `test_evis_seq_plugin.py` (`Sources` + `Kernels`), and `28/28` (`27` pass, `1` expected skip) `test_pare_opt_x86.py` pass cleanly.

---

## 2. Owned Files Modified / Added

| File | Status | Role |
|---|---|---|
| `llvm-plugin/evis/evis_seq_limbs_unrolled.cpp` | **New** | Straight-line `4/6/8`-limb MAC IR recognizer, `LinearPtr` (`add`/`or disjoint` GEP canonicalizer), `APInt(128)` concrete verifier, zero-spill COMDAT leaf kernels (`u4/u6/u8`), SSA InlineAsm + `u8` stack bridge, `surveyUnrolledLimbs`, `lowerUnrolledLimbs`, `lowerUnrolledLimbsFunction`, `emitUnrolledLimbsKernels`. |
| `llvm-plugin/evis/evis_seq_lower.cpp` | Modified (`+5` lines) | Weak default declarations/hooks (`detail::lowerUnrolledLimbs`, `detail::emitUnrolledLimbsKernels`) so `libevis.so` links strongly to `evis_seq_limbs_unrolled.cpp` while standalone `test_evis_seq_plugin.py` (`UNITS` without `evis_seq_limbs_unrolled.cpp`) links with zero undefined symbols. |
| `tools/pare_opt_x86/limbs.py` | Modified (`+10/-3` lines) | Factored shared `assemble_limb_kernel(symbol, asm_source) -> LimbKernel` helper; existing `synth_adx_mul_acc` API unchanged. |
| `tools/pare_opt_x86/limbs_unrolled.py` | **New** | Exact x86-64 `u4/u6/u8` memory & SSA kernel synthesizers, C++/Python byte-for-byte extractor (`extract_plugin_asm`), Layer-1 contract recognizer (`has_unrolled_shape`, `find_unrolled_rows` supporting preheader `livein -> def: zext`), `plan_unrolled_region`, and `build_evis_v1_entry`. |
| `tools/pare_opt_x86/limbs_unrolled_proofs.py` | **New** | Dual-solver (Bitwuzla + Z3) formal verifier: `verify_mulx_lemma`, `limb_lemma_mem`/`limb_lemma_ssa`, `verify_unrolled_row`, `verify_schoolbook_composition`, `verify_contract_rows` (with `WD-01` `noundef_gate.judge`), and 8 adversarial mutants (`check_adversarial_mutants`). |
| `tools/pare_opt_x86/planner.py` | Modified (`+51/-2` lines) | Wired `limbs_unrolled` into `NEEDS`, `KINDS`, `shapes(c)`, and added `make_unrolled(...)` for both loop and straight-line (`acyclic_function`/`function`) contracts. |
| `tools/test_evis_limbs_unrolled.py` | **New** | 14 end-to-end tests: Release/ASan build & symbol checks, COMDAT leaf execution with `PROT_NONE` guard pages, dual-solver proofs & all 8 mutants, `WD-01` rejections, Rust + C `4×4`/`6×6`/`8×8` loops & straight-line functions, `-frame-pointer=all`, overlap fallback, and non-ADX refusal. |
| `docs/w2c_limbs_unrolled_report.md` | **New** | This report (copied to coordinator brain directory). |

Zero forbidden files (`evis_seq.cpp`, `evis_seq.h`, `evis_seq_kernels.inc`, `evis_plan.cpp`, `plan_schema.py`, `evis_opt/seq.py`, `evis_plugin.cpp`, `evis_vec_*`, or blind files) were modified.

---

## 3. Architecture: IR Recognition, Lowering & Register/ABI Safety

### 3.1 IR Recognition (`evis_seq_limbs_unrolled.cpp`)
- Matches straight-line `N`-limb (`N ∈ {4, 6, 8}`, plus greedy `{8, 6, 4}` decomposition for wider chains like 12 or 16 limbs) `i128` schoolbook MAC chains inside any `BasicBlock`:
  - `p_k = mul i128 u64_in_128(a_k), u64_in_128(m)` (shared multiplier `m` across all `k = 0..N-1`)
  - `s_k = p_k + u64_in_128(acc_k) + c_k` (any commutative/associative 1..3-term `add i128` tree)
  - `out_k = trunc i128 s_k to i64` and/or `and i128 s_k, 0xFFFF_FFFF_FFFF_FFFF`
  - `c_{k+1} = lshr i128 s_k, 64` (including optional `zext(trunc(c_{k+1} to i64) to i128)`)
- `u64_in_128` matches `zext i64`, `and i128 x, MASK64`, `lshr i128 x, 64`, constants `≤ UINT64_MAX`, and preheader-hoisted `zext`s (LICM in Rust & Clang).
- `linearPtrOf` canonicalizes `Root + Index * Scale + Offset` across Clang's un-CSE'd `getelementptr [8 x i8]` chains, `add idx, C`, and LLVM's LoopUnroll `or disjoint idx, C` offsets (with UBSan-safe overflow bounds).
- Automatically skips pure Row 0 multiplies (`acc[0..N-1] == 0 && carry_in == 0`), where LLVM's single-carry `mulx + add + adc` is already optimal.
- Before any IR edit, `verifyRowConcrete` evaluates the matched IR row in `APInt(128)` across edge vectors (`0`, `1`, `UINT64_MAX`, full carry saturation `0xFFFF...` across every limb) and 512 deterministic PRNG trials.

### 3.2 Register Allocation, ABI & Memory Safety
Guarded strictly by `Features.has(Feat_ADX | Feat_BMI2 | Feat_64Bit)`:

| Mode | Widths | Implementation | Callee-Saved Spills | Clobbers / Aliasing |
|---|---|---|---|---|
| **Memory-backed contiguous row** | `N = 4, 6, 8` | COMDAT weak hidden leaf kernels `evis_limbs_unrolled_u{4,6,8}_<hash16>` (1-step pipelined `mulx`+`adcx`+`adox` using **only** SysV scratch regs `rax,rcx,rdx,rsi,rdi,r8..r11`). | **0 spills for all `N = 4, 6, 8`** | Static `AA->isNoAlias` (or `PtrY == PtrA` when `a` loads live in the same block); otherwise runtime `(PtrY == PtrA \|\| apart(PtrY, 8N, PtrA, 8N))` diamond guard (`apart` only if `a` was hoisted to preheader). |
| **Pure-SSA / hybrid** | `N = 4, 6` | Register-allocated Intel-syntax `InlineAsm` (`adcx out_k, cout; mulx cout, lo, src_a; adox out_k, lo`) with `"=&r"` earlyclobber outputs tied to `"0".."N-1"` and `{rdx}` multiplier; `N = 6` passes `PtrA` (or entry-block stack copy) so GPR pressure stays `≤ 11` even under `-frame-pointer=all`. | **0 forced spills** | Exact clobbers `~{cc},~{dirflag},~{fpsr},~{flags}` (`+ ~{memory}` when reading `qword ptr [$ptr_a + 8*k]`). |
| **Pure-SSA / hybrid** | `N = 8` | Entry-block stack bridge calling the 0-spill proved leaf kernel `evis_limbs_unrolled_u8_<hash16>` (guaranteed never to exhaust GPRs under `-frame-pointer=all` or ASan/UBSan). | **0 kernel spills** | Exact SysV call ABI + `memory(argmem: readwrite)`. |

---

## 4. Dual-Solver Formal Verification (`Bitwuzla + Z3`, Cold Timings)

### 4.1 Proof Structure (100% Sound, `< 45 ms` per Row)
Directly bit-blasting `N` 64×64→128 multipliers in a monolithic query causes exponential SMT blow-up. We decompose soundly into 4 lemmas (all verified cold with `EVIS_NO_PROOF_CACHE=1` in **both Bitwuzla `0.11.1` and Z3 `4.16.0`**):

1. **`mulx_lemma`:** Disassembles real `mulx r9, r8, rsi; ret` bytes via `iced-x86`, proves `(r9, r8) == (mul64_hi(a, m), mul64_lo(a, m))`, all 6 status flags (`CF, PF, AF, ZF, SF, OF`) untouched, and `Concat(r9, r8) <= (2^64 - 1)^2` for all 64-bit `(a, m)`.
2. **`limb_lemma_mem` / `limb_lemma_ssa`:** Proves 1-step split-carry invariant `c = h + cf + of` implies exact equivalence between dual-chain `(adcx, adox)` and exact `i128` addition `t = acc + (hi:lo) + c < 2^128` for all `(hi:lo) <= (2^64 - 1)^2`.
3. **Disassembled Row Kernels (`unrolled_row{4,6,8}`):** Symbolically executes actual disassembled x86-64 bytes of `u4/u6/u8` (`memory` and `ssa`, `disjoint` and `same_base`) with unconstrained initial CPU flags (`init_CF`, `init_OF`, ...) and abstracted partial products `(H_i, L_i)` bounded solely by `Concat(H_i, L_i) <= (2^64 - 1)^2`, proving exact `(out_0..out_{N-1}, carry_out)`, callee-saved preservation, zero dirty YMM, exact memory bounds, and zero stack writes (`memory` mode).
4. **Schoolbook Composition & Step-by-Step Contract Proofs (`verify_contract_rows`):** Enforces `WD-01` `noundef_gate.judge(c)` (zero `refused`, zero `requires`, zero `undef` in row cone), then proves each step `k` of every contract row locally against exact `i128` arithmetic (with Bitwuzla + Z3 proving every operand fits in `u64` and zero reliance on `nuw`/`nsw` poison flags or loop trip counts).

| Proof Artifact | Bitwuzla | Z3 | Queries | Cold Time |
|---|---:|---:|---:|---:|
| `unrolled_limbs/mulx_lemma` | `unsat` | `unsat` | 5 | `511.3 ms` |
| `unrolled_limbs/limb_lemma_mem` | `unsat` | `unsat` | 5 | `3837.1 ms` |
| `unrolled_limbs/limb_lemma_ssa` | `unsat` | `unsat` | 5 | `3854.4 ms` |
| `unrolled_row4[evis_limbs_unrolled_u4_aff66bc2c43f1902,memory,disjoint]` | `unsat` | `unsat` | 7 | **`23.7 ms`** |
| `unrolled_row4[evis_limbs_unrolled_u4_aff66bc2c43f1902,memory,same_base]` | `unsat` | `unsat` | 7 | **`21.7 ms`** |
| `unrolled_row4[evis_limbs_unrolled_ssa_u4,ssa,disjoint]` | `unsat` | `unsat` | 7 | **`24.3 ms`** |
| `unrolled_row4[evis_limbs_unrolled_ssa_u4,ssa,same_base]` | `unsat` | `unsat` | 7 | **`22.3 ms`** |
| `unrolled_row6[evis_limbs_unrolled_u6_e82e1f0e13a09847,memory,disjoint]` | `unsat` | `unsat` | 9 | **`31.1 ms`** |
| `unrolled_row6[evis_limbs_unrolled_u6_e82e1f0e13a09847,memory,same_base]` | `unsat` | `unsat` | 9 | **`29.3 ms`** |
| `unrolled_row6[evis_limbs_unrolled_ssa_u6,ssa,disjoint]` | `unsat` | `unsat` | 9 | **`34.1 ms`** |
| `unrolled_row6[evis_limbs_unrolled_ssa_u6,ssa,same_base]` | `unsat` | `unsat` | 9 | **`30.7 ms`** |
| `unrolled_row8[evis_limbs_unrolled_u8_78288e2479e0b6af,memory,disjoint]` | `unsat` | `unsat` | 11 | **`40.4 ms`** |
| `unrolled_row8[evis_limbs_unrolled_u8_78288e2479e0b6af,memory,same_base]` | `unsat` | `unsat` | 11 | **`37.7 ms`** |
| `unrolled_row8[evis_limbs_unrolled_ssa_u8,ssa,disjoint]` | `unsat` | `unsat` | 11 | **`44.2 ms`** |
| `unrolled_row8[evis_limbs_unrolled_ssa_u8,ssa,same_base]` | `unsat` | `unsat` | 11 | **`41.5 ms`** |
| `unrolled_composition_u4` | `unsat` | `unsat` | 12 | `24.3 ms` |
| `unrolled_composition_u6` | `unsat` | `unsat` | 18 | `50.3 ms` |
| `unrolled_composition_u8` | `unsat` | `unsat` | 24 | `90.5 ms` |

### 4.2 Adversarial Mutants (`bypass_fast_reject=True` — Direct Bitwuzla + Z3)
All 4 adversarial mutant classes (8 variants total) are refuted by **both** solvers with literal `("sat", "sat")`:

| Mutant | Mutation | Bitwuzla | Z3 |
|---|---|---:|---:|
| `missing_flag_clear_mem` | Replace `xor r11d, r11d` with `mov r11d, 0` (leaves `CF`/`OF` dirty) | **`sat`** | **`sat`** |
| `missing_flag_clear_ssa` | Replace `xor r11, r11` with `mov r11d, 0` (leaves `CF`/`OF` dirty) | **`sat`** | **`sat`** |
| `swapped_adcx_adox_mem` | Swap `adox rax, [rdi + 8]` → `adcx rax, [rdi + 8]` | **`sat`** | **`sat`** |
| `swapped_adcx_adox_ssa` | Swap `adox r9, rcx` → `adcx r9, rcx` | **`sat`** | **`sat`** |
| `dropped_final_carry_mem` | Delete final `adox ..., r11` | **`sat`** | **`sat`** |
| `dropped_final_carry_ssa` | Delete final `adox ..., r11` | **`sat`** | **`sat`** |
| `one_byte_prefix_flip` | Flip 1 byte `0xF3 → 0x66` on `adox` (turns into `adcx`) | **`sat`** | **`sat`** |
| `one_byte_disp_flip` | Flip 1 byte `0x18 → 0x10` on `mov [rdi + 24], r9` | **`sat`** | **`sat`** |

---

## 5. Before / After x86-64 Disassembly (`objdump -d -M intel`, `-mcpu=raptorlake`)

| Binary (`4×4`, `6×6`, `8×8` workloads) | `mulx` | `adcx` | `adox` | `adc` |
|---|---:|---:|---:|---:|
| Rust loops (`plain.so` — no plugin) | 52 | **0** | **0** | 92 |
| Rust loops (`lowered.so` — `libevis.so` + `evis.plan.v1`) | 56 | **36** | **36** | 66 |
| Clang-23 C loops (`plain.so` — no plugin) | 104 | **0** | **0** | 102 |
| Clang-23 C loops (`lowered_norm.so` — default) | 80 | **50** | **50** | 36 |
| Clang-23 C loops (`lowered_fp.so` — `-frame-pointer=all`) | 80 | **50** | **50** | 36 |
| Rust straight-line (`low_norm.so` & `low_fp.so` — `4×4`/`6×6`/`8×8` + `row{4,6,8}`) | 58 | **43** | **43** | 21 |
| Clang-23 C straight-line (`low.so` — `4×4`/`6×6`/`8×8` + `row{4,6,8}`) | 98 | **87** | **87** | 24 |

*(Remaining `adc` instructions in lowered binaries come exclusively from Row 0 single-carry pure multiplies, the untouched `bad_outer_4` negative test, and dynamic-alias slow fallback blocks.)*

---

## 6. Verification & Sanitizer Matrix

All builds and test suites executed behind `python3 tools/evis_slot.py --slots 2` with `RUSTUP_TOOLCHAIN=nightly-2026-08-15`:

| Check / Suite | Result | Notes |
|---|---|---|
| Release build (`bash llvm-plugin/build_evis.sh`) | **PASS** | `0` warnings under `-Wall -Wextra -Werror`; `nm -D --defined-only` exports **only `llvmGetPassPluginInfo`**. |
| ASan+UBSan build (`SANITIZE=1 bash llvm-plugin/build_evis.sh`) | **PASS** | `0` warnings under `-Wall -Wextra -Werror`; `nm -D --defined-only` (excl. sanitizer runtime) exports **only `llvmGetPassPluginInfo`**. |
| `tools/test_evis_limbs_unrolled.py` | **14 / 14 PASS** (`19.3 s`) | Release + ASan+UBSan bit-identical IR, COMDAT byte-for-byte ELF check, `PROT_NONE` guard pages, same-base + partial-overlap aliasing, `WD-01` 4-way rejection, 8/8 mutants `("sat", "sat")`, non-ADX refusal, `-frame-pointer=all`. |
| `tools/test_evis_plugin_core.py` | **64 / 64 PASS** (`25.8 s`) | Zero regressions in plugin core, contracts, fingerprints, loop tools, and lowering. |
| `tools/test_evis_cpp_fuzz_hardening.py` | **54 / 54 PASS** (`24.8 s`) | Full fuzz-hardening suite green. |
| `tools/test_evis_seq_plugin.py` (`Sources` + `Kernels`) | **12 / 12 PASS** (`1` skip, `13.9 s`) | Standalone `UNITS` linkage + all 7 COMDAT kernel tests green (`test_4_nothing_is_missing_but_the_core_and_llvm` passes via weak defaults). |
| `tools/test_pare_opt_x86.py` | **28 / 28 PASS** (`1` skip, `81.7 s`) | Full suite incl. `Sanitized.test_the_plugin_is_clean` & `test_the_plugin_is_clean_at_link_time` (LTO 4×-unrolled `mul_acc` lowered cleanly via `or disjoint` peeling). |

---

## 7. Exact Post-Merge Integration Hooks (After Wave 2B Lands)

Outer loops containing unrolled `4/6/8`-limb rows already work end-to-end through production `libevis.so` (`evis-survey` + `evis-lower` + `evis.plan.v1`) today. To also enable loop-free straight-line `4×4`/`6×6`/`8×8` functions (e.g., `p256`/`ark-ff` functions with zero backedges) in production `libevis.so` without a custom pass driver, apply these two tiny post-merge hooks once Wave 2B lands:

### 7.1 `llvm-plugin/evis/evis_seq.cpp` (2-line `surveyUnrolledLimbs` hook in `SeqSurvey::lower`)
Declare `json::Array surveyUnrolledLimbs(Function &F);` in `namespace evis::seq::detail`, add `json::Object UnrolledLimbs;` to `SeqSurvey` (written as `{"unrolled_limbs", std::move(UnrolledLimbs)}` in `SeqSurvey::write`), and place these 2 lines right before `if (Back.empty()) return;` in `SeqSurvey::lower(Function &F, const FunctionFingerprint &FP)` (`evis_seq.cpp:118`):

```cpp
if (json::Array UL = detail::surveyUnrolledLimbs(F); !UL.empty())
  Functions[F.getName().str()] = FP.own(F), UnrolledLimbs[F.getName().str()] = std::move(UL);
```

### 7.2 `llvm-plugin/evis/evis_plugin.cpp` (Optional loop-free `seq_limbs` dispatch in `EvisLowerPass::entry`)
Right after `Loop *L = loopOf(X, FAM.getResult<LoopAnalysis>(F), Why);` (`evis_plugin.cpp:464`), allow `seq_limbs` entries with `"unrolled": true` to lower loop-free functions via `seq::detail::lowerUnrolledLimbsFunction` (exposed via a 1-line `seq::lowerUnrolledLimbsFunction` declaration in `evis_seq.h`):

```cpp
if (!L && X.E->Kind == "seq_limbs" && X.E->paramBool("unrolled")) {
  bool Done = seq::lowerUnrolledLimbsFunction(
      F, TargetFeatures::of(F), &FAM.getResult<AAManager>(F),
      X.E->HeaderBlock, unsigned(X.E->paramInt("limbs", 0)), X.E->paramStr("mode", ""), Why);
  X.say(F, Done, Done ? StringRef() : StringRef(Why));
  if (Done) changed(F, FAM, X.E->Id);
  return Done;
}
```
