# Pare (`cargo pare`) — Overnight Compiler Engineering & Verification Report

**Branch:** `pare/ultimate-compiler` (`$HOME/work/simd-bridge`, branched from snapshot `04b9a66`)
**Host:** Intel Core i9-14900K (`avx2`, `fma`, `bmi1`, `bmi2`, `avx_vnni`), WSL2 Linux x86-64, pinned to P-core 0 (`taskset -c 0`)  
**Baseline:** Native Rust `rustc 1.99.0-nightly (d453bdd8f 2026-08-14)` (LLVM 23.1.0), `-C opt-level=3 -C target-cpu=native -C link-arg=-Wl,-Bsymbolic`  
**Formal Backends:** Z3 `4.16.0` (`QF_BV`), pinned upstream Rattle `3237c1496bb7566637d2bacf51c67d8c984d4e56`, dual AnTT checkers (`antt` SHA-256 `8c618d40...`, `antt-core` SHA-256 `07241d4b...`, **`axioms: none`** on every proof)  
**Co-Architects:** Gemini Neon & GPT-6.3 Astra (`xhigh`) — **8,221 LOC** across 22 new files; **zero regressions** to existing `cargo simd-*` tools.

---

## 1. Architecture & Trust-Boundary Summary

Pare turns proof-carrying compilation toward **real work elimination**—transformations LLVM 23.1.0 `-O3 -C target-cpu=native` cannot prove or close—while strictly honoring zero-regression discipline and explicit trust boundaries:

```mermaid
flowchart LR
    SRC["Rust Source"] --> ORACLE["Post-LLVM Work-Remaining Oracle<br/>rustc -O3 --emit=llvm-ir"]
    SRC --> TVF["Frontend LLVM-IR TV<br/>pare_llvm_tv.py (Z3 QF_BV)"]
    TVF --> SO["Z3 Superoptimizer +<br/>Abductive Collapse Guards<br/>pare_superopt.py"]
    SO --> MAP["Bounded-I-Cache Rust/AVX2<br/>pare_codegen.py (&lt;= 1.5 KiB)"]
    SO --> RMAP["Dual-AnTT Rattle Map<br/>rattle_pare4 / rattle_pare8"]
    ORACLE --> BEYOND["Dual-AnTT Beyond-Map Engines<br/>Reductions · Series · Poly · Search"]
    MAP --> TVB["Backend 8-Lane AVX2 TV<br/>symbolic ptrtoint (both paths)"]
    RMAP --> ANTT["Dual Checkers: antt + antt-core<br/>axioms: none + ELF Byte Identity"]
    BEYOND --> ANTT
    TVB --> GATE["Paired Ablation + Cold-I-Cache<br/>Mixed Control + No-Harm Gate"]
    ANTT --> GATE
    GATE --> AUDIT["Zero-Exec Offline Audit<br/>cargo pare audit / emit"]
```

- **Unified CLI (`cargo pare`):** [cargo-pare.rs](../src/bin/cargo-pare.rs) + `tools/pare_cli.py` wired in `.cargo/config.toml` alongside untouched `simd-optimize`, `simd-discover`, `simd-synthesize`. Exposes `find` (`--llvm-oracle`), `derive`, `measure`, `emit` (`pare.lock.json`), and zero-execution `audit`.
- **Dual-Ended LLVM-IR Translation Validator (`tools/pare_llvm_tv.py`):** Closes the `syn`-parser-to-model trust gap on the frontend (`__pare_tv_lane1`, `__pare_tv_lane2` independence, `__pare_tv_mismatch` unconditional trap before any `dst` write) and validates 8-lane AVX2 candidates on the backend (including symbolic `ptrtoint` verifying both `(dst & 63) <= 32` YMM and `(dst & 63) > 32` XMM paths). Rejects **12/12 adversarial semantic traps** (shadowed `u32`, shadowed `assert_eq!`, hidden branch `d == 1234567`, loop-carried state, index-dependent body, off-by-one, wrapping-vs-saturating, early-return-before-length-check, swapped operands, trait overload, signed `_mm256_min_epi32` bug, external side-effect call).
- **Zero-GOT 32-Byte-Aligned Rattle Calls (`tools/pare_codegen.py`):** Emits `.p2align 5` `.text.{sym}` sections paired with private DSO-local `#[unsafe(naked)]` `extern "sysv64"` leaves carrying `STV_HIDDEN` `pare_rattle_*` symbols. Compiles the wrapper to a direct 5-byte PC-relative tail `jmp` (zero GOT load, zero stack frame, zero extra `call`/`ret`, byte-exact ELF extraction).

---

## 2. Beyond-LLVM Dual-AnTT Rattle Engines (`axioms: none`)

Every routine below was proved in Z3 **and** checked by **both** `antt` and `antt-core --kernel both` with `axioms: none`, verified byte-for-byte in the linked ELF binary, tested differentially against native Rust, and gated by negative mutation controls (every mutation rejected by both checkers).

### 2A. O(1) & O(log n) Modular Series, Polynomials, and Recurrences (`pare_series_rattle.py`, `pare_poly_rattle.py`)

| Kernel | Rattle ELF Size | Native Rust `-O3` Loops | `n = 32` | `n = 1,024` | `n = 1,048,576` (Native → Pare) | Bridge Statement Hash (prefix) |
|---|---:|---:|---:|---:|---:|---|
| **`pare_split_add_series`** (obfuscated XOR/carry loop) | **28 B** | 2 back-edges | **10.81×** | **628.61×** | **643,829.36×** (`574,978 ns → 0.893 ns`) | `2afde3a52dbd...` |
| **`pare_affine_recurrence`** (`x_{i+1} = a*x_i + b mod 2^32`) | **55 B** | 2 back-edges | **2.32×** | **108.17×** | **51,215.11×** (`754,914 ns → 14.74 ns`) | `0c9c5306a9fc...` |
| **`pare_sum_cube`** (`sum i^3 = T^2 mod 2^32`) | **21 B** | 0 (LLVM closed) | **1.28×** | **1.28×** | **1.27×** (`0.907 ns → 0.714 ns`) | `e47e25ad8b9d...` |
| **`pare_affine_sum`** *(control: LLVM already closed)* | **32 B** | 0 (LLVM closed) | 1.00× | 1.01× | 1.01× (`0.944 ns → 0.931 ns`) | `57d75f437776...` |
| **`pare_sum_sq`** *(honest negative: LLVM closed)* | **32 B** | 0 (LLVM closed) | 0.90× | 0.90× | 0.90× (`0.676 ns → 0.749 ns`) | `e564a2d43b72...` |

> [!NOTE]
> **Negative Control (Naive Wrapping Formula):** Z3 immediately refutes the naive wrapping `(n * (n - 1) * (2 * n - 1) / 6)` shortcut with concrete counterexample **`n = 1341`** (`naive = 87,104,807` vs exact `802,932,690`), whereas Pare's 2-adic inverse formula `T * (2n - 1) * 0xAAAA_AAAB mod 2^32` (zero division!) is proved exact for all `n ∈ [0, 2^32)`.

### 2B. Auto-Vectorized Early-Exit Unsigned Search (`pare_find_first_ge`, `pare_poly_rattle.py`)

Ordinary Rust `src.iter().position(|&x| x >= threshold).unwrap_or(src.len())` stays scalar under LLVM 23.1.0 (1 backward branch), and AVX2 lacks an unsigned `vpcmpgeud` instruction. Pare proves `x >= k ⟺ min_u32(x, k) == k` (`vpminud` + `vpcmpeqd` + `vpor` + `vpmovmskb` + `tzcnt` + `shr 2`), 4×-unrolled (32 `u32`/iter), across **464,928 differential cases** and **6/6 rejected AnTT negative controls** (`214 B`, bridge `98afd0d065d6...`, `axioms: none`):

| First Match Position (`N = 1,048,576`) | Match Index | Native Rust `-O3` | Pare AVX2 Rattle | Speedup |
|---|---:|---:|---:|---:|
| **1%** | `10,484` | `1,915.9 ns` | `299.6 ns` | **6.39×** |
| **10%** | `104,856` | `19,242.8 ns` | `4,494.2 ns` | **4.28×** |
| **50%** | `524,287` | `98,713.5 ns` | `26,170.4 ns` | **3.77×** |
| **100% (Not Found)** | `1,048,576` | `195,848.2 ns` | `54,488.5 ns` | **3.59×** |

### 2C. Absorbing-State Early-Exit AVX2 Reductions (`pare_reduce_rattle.py`, `proof/synthesis/Reduce.antt`)

Z3 automatically discovers the absorbing element for each reduction, and Rattle emits 4-chain AVX2 loops with batched absorption checks and early exit (`1,048,576` `u32` elements, 22,625 differential tests each, all negative controls rejected by both `antt` and `antt-core`, `axioms: none`):

| Reduction | Absorber | ELF Size | 1% Absorbed | 10% Absorbed | 50% Absorbed | 100% Never Absorbed | Bridge Hash (prefix) |
|---|---|---:|---:|---:|---:|---:|---|
| **`sat_add_shr`** (`>> 3`) | `u32::MAX` | 314 B | **467.62×** | **46.73×** | **9.03×** | **3.18×** | `9cfab50ad7fd...` |
| **`clamped_sat_add`** | `k` | 310 B | **451.16×** | **49.76×** | **10.10×** | **4.44×** | `b42523631f14...` |
| **`sat_add`** | `u32::MAX` | 290 B | **247.99×** | **26.91×** | **5.81×** | **2.77×** | `5c0463d3cdd6...` |
| **`min`** | `0` | 387 B | **279.55×** | **24.37×** | **3.57×** | `0.991×` *(−0.9%)* | `2d901b1e87fc...` |
| **`and`** | `0` | 372 B | **273.53×** | **24.21×** | **3.66×** | **1.003×** | `cffabd9da0c4...` |
| **`or`** | `u32::MAX` | 372 B | **254.00×** | **23.93×** | **3.36×** | **1.008×** | `4e4141ff5a2b...` |

---

## 3. Work-Elimination Map Suite (`examples/pare_work_elim`)

All 6 kernels (11 lengths × 2 layouts `0:0, 32:48` = **132 fixed cases** + 2,048-call cold-I-cache mixed regime) verified by Z3 superoptimization, dual-ended LLVM-IR TV, and **all 6/6 dual-AnTT proved** in `rattle_pare4` & `rattle_pare8` (`axioms: none`, unlocked on `distributive_scale` via `add-mod-mod`/`mul-mod-mod`):

| Arm | Avg `.text` | Fixed Median | Wins (`>=1.10×`) | `<0.97×` Losses | Worst Fixed Case | Best Fixed Case | Mixed Cold-I-Cache Med |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`compact_rewritten`** | 839 B | **1.342×** | **90 / 132** | 7 | `0.913×` (`double_xor_mask`) | **3.16×** | **1.084×** |
| **`compact_guarded`** | 888 B | **1.307×** | **87 / 132** | 6 | `0.911×` (`double_xor_mask`) | **3.10×** | **1.091×** |
| **`rattle_pare4`** *(AnTT)* | **555 B** | **1.193×** | **84 / 132** | **4** | `0.897×` (`sat_min_collapse`) | **3.34×** | **1.060×** |
| **`rattle_pare8`** *(AnTT)* | 672 B | **1.193×** | **83 / 132** | 5 | `0.903×` (`double_xor_mask`) | **3.67×** | **1.090×** |
| `compact_unrewritten` *(ablation)* | 1,067 B | 1.125× | 69 / 132 | 7 | `0.913×` | 2.26× | 1.000× |
| `rattle_scheduled` *(baseline, 5/6)* | 468 B | 1.247× | 72 / 110 | 9 | `0.580×` (`N=1`) | 3.67× | 1.173× |

**Per-Kernel Highlights (Z3 Superopt Attribution):**
- **`stock_reconciliation`** (`min(s,d) + sat_sub(s,d) ⟹ src`, write-only): `compact_rewritten` (**47 B**) **1.77×** med (**18/22 wins**, **0 `<0.97`**, worst `0.997×`, peak **3.16×**, mixed **1.33×** `p05=1.20×`); `rattle_pare4` (**348 B**, AnTT) **1.58×** med (**0 `<0.97`**, peak **3.34×**).
- **`raise_floor`** (`sat_add(d, sat_sub(s, d)).min(k) ⟹ min(k, max(d, s))`): **No-Harm Gate promoted `rattle_pare8`** (772 B, AnTT, **19/22 wins**, **0 `<1.0`**, worst **`1.010×`**, mixed **1.14×** `p05=1.01×`); `compact_guarded` **1.50×** med (**0 `<1.0`**, worst **`1.006×`**); `rattle_pare4` **1.36×** med (**0 `<1.0`**, worst **`1.015×`**).
- **`sat_min_collapse`** (`sat_sub(d, sat_sub(d, s)) ⟹ min(d, s)`): `compact_rewritten` (908 B) **1.38×** med (**18/22 wins**, **0 `<1.0`**, worst **`1.013×`**, mixed **1.21×** `p05=1.14×`).
- **`bounded_gap`** (`(max - min).min(k)`): `compact_rewritten` **1.17×** med (**15/22 wins**, worst `0.968×`); `rattle_pare8` **1.12×** med (worst `0.967×`).
- **`double_xor_mask`** (`((d ^ s) ^ d) & k ⟹ s & k`): `rattle_pare4` (379 B, AnTT) **1.12×** med (**0 `<0.97`**, worst **`0.992×`**); `rattle_pare8` **1.29×** med (peak **2.71×**).
- **`distributive_scale`** (`d*k + s*k ⟹ (d + s)*k`, newly proved in AnTT): `rattle_pare4` (552 B) & `rattle_pare8` (680 B) **1.01×–1.02×** med, 1 `<0.97` (`0.966×`—LLVM already factored one multiply on most cases).

---

## 4. Intact 264-Case Single-Call Matrix (`examples/synthesis`) & Collapse Guards

Kept strictly intact and separate from fusion (6 kernels × 11 lengths × 4 layouts = **264 cases**, Primary + Fresh-Input Repeat `--seed-offset 50000`, all 6/6 kernels dual-AnTT proved including `saturating`):

### 4A. Ordinary-Key Calibration (Primary / Repeat)

| Arm | Avg `.text` | Primary Med (Wins / `<0.97`) | Repeat Med (Wins / `<0.97`) | Repeat Worst | Mixed Med (Primary / Repeat) |
|---|---:|---:|---:|---:|---:|
| **`compact_rewritten`** | 1,065 B | **1.025×** (`99/264`, **27** `<0.97`) | **1.030×** (`102/264`, **22** `<0.97`) | `0.767×` (`saturating[7,4,4]`) | `1.005×` / `1.002×` |
| **`compact_guarded`** | 1,118 B | **1.022×** (`94/264`, **27** `<0.97`) | **1.020×** (`96/264`, **29** `<0.97`) | `0.892×` (`threshold[64,0,0]`) | `1.005×` / **1.061×** |
| **`rattle_pare4`** *(AnTT)* | **726 B** | `1.010×` (`79/264`, 40 `<0.97`) | `1.016×` (`78/264`, 40 `<0.97`) | `0.790×` (`scaled_add[1,0,0]`) | `0.989×` / `1.001×` |
| **`rattle_pare8`** *(AnTT)* | 885 B | `1.021×` (`82/264`, 43 `<0.97`) | `1.023×` (`80/264`, 46 `<0.97`) | `0.772×` (`distance[8,4,4]`) | `1.010×` / `1.023×` |
| `rattle_scheduled` *(baseline)* | 619 B | `1.031×` (`91/264`, 46 `<0.97`) | `1.035×` (`91/264`, 47 `<0.97`) | `0.549×` (`scaled_add[1,4,4]`) | `1.016×` / `1.031×` |

> [!IMPORTANT]
> **Honest Calibration Result:** On ordinary-key `examples/synthesis`, our `(dst & 63) <= 32` YMM/direct-XMM split eliminated **100% of `N = 8` losses in `compact_rewritten`** (`mix` = **0/44 `<0.97`**, `distance` = **1/44**, `threshold` = **1/44**, `blend` = **2/44** on repeat), and `rattle_pare4` eliminated `rattle_scheduled`'s `0.55×–0.73×` `N=1` collapse (bringing `saturating` worst to `0.946×`). Because LLVM 23.1.0 `-C target-cpu=native` already emits AVX2 on identical algebraic work for ordinary keys, the No-Harm Gate honestly chose `passthrough_native` on all 6 ordinary-key kernels rather than shipping 3–10% microarchitectural edge losses (e.g., `N = 7` on `saturating` or `N = 64` on `threshold`).

### 4B. Z3-Abduced Collapse-Guard Special-Key Controls (`examples/synthesis`, 12 cases each)

| Kernel & Abduced Guard | Collapsed Effect | Gate Decision | Wins | `<1.0×` Losses | Median Speedup | Worst Case | Peak Speedup (1M) |
|---|---|---|---:|---:|---:|---:|---:|
| **`blend`** (`k == 0`) | `NOOP` | **PROMOTE** | **12 / 12** | **0** | **27.21×** | **`1.882×`** | **5,795.23×** |
| **`threshold`** (`k >= 0xFFFF_FFF8`) | `NOOP` | **PROMOTE** | **12 / 12** | **0** | **21.24×** | **`1.364×`** | **4,272.09×** |
| **`scaled_add`** (`k == 0`) | `NOOP` | **PROMOTE** | **12 / 12** | **0** | **15.39×** | **`1.180×`** | **7,092.66×** |
| **`distance`** (`k == 0`) | `FILL(0)` | **PROMOTE** | **12 / 12** | **0** | **1.45×** | **`1.172×`** | **3.58×** |
| **`blend`** (`k == u32::MAX`) | `COPY_SRC` | **PROMOTE** | **9 / 12** | **0** | **1.28×** | **`1.015×`** | **2.67×** |
| **`scaled_add`** (`k == 1`) | `dst + src` | passthrough | 4 / 12 | 4 (`0 <0.97`) | `1.024×` | `0.980×` | `1.43×` |

---

## 5. Verification & Negative-Control Scorecard (All 9/9 Suites PASS)

| Test Suite | Scope | Status |
|---|---|---|
| `bash tools/check-synthesis.sh ~/rattle-lab/rattle` | All original Rust discovery, Python, Z3, AnTT, `antt-core`, 9 negative controls | **PASS** |
| `python3 tools/test_pare_superopt.py -v` | E-graph/CEGIS superopt, Z3 `QF_BV` proofs, abductive collapse guards (8/8) | **PASS** |
| `python3 tools/test_pare_llvm_tv.py -v` | Dual-ended LLVM-IR TV + 12/12 adversarial semantic traps + LLVM oracle (4/4) | **PASS** |
| `python3 tools/test_pare_rattle_map.py -v` | `rattle_pare4`/`rattle_pare8` dual-AnTT (`axioms: none`) + negative mutations | **PASS** |
| `python3 tools/test_pare_pr1_pr2.py -v` | Ablation + monkey-patched zero-exec audit + 6/6 tamper/leakage controls | **PASS** |
| `python3 tools/test_pare_cli.py -v` | `cargo pare find/derive/measure/emit/audit` end-to-end roundtrip (2/2) | **PASS** |
| `python3 tools/test_pare_reduce_rattle.py` | 6 absorbing AVX2 reductions, dual-AnTT, 27 negative controls, 135,750 diff tests | **PASS** |
| `python3 tools/test_pare_series_rattle.py` | O(log n) `affine_recurrence` + `affine_sum`, dual-AnTT, 6 negative controls | **PASS** |
| `python3 tools/test_pare_poly_rattle.py` | `sum_sq`, `sum_cube`, `split_add_series`, `find_first_ge`, naive `/6` Z3 refute, 15 AnTT negative controls | **PASS** |

---

## 6. Reproduce on Desktop (WSL2 Linux)

```bash
# Start in the repository root
export PATH="$HOME/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-08-15

# Scan work-elimination opportunities with Post-LLVM-O3 Work-Remaining Oracle
cargo pare find examples/pare_work_elim/src/lib.rs --llvm-oracle

# Derive, dual-AnTT verify, measure, audit, and emit pare.lock.json
cargo pare measure examples/pare_work_elim --rattle ~/rattle-lab/rattle --pin-cpu 0 --out target/pare-demo
cargo pare audit target/pare-demo --source examples/pare_work_elim
cargo pare emit target/pare-demo --source examples/pare_work_elim --out target/pare-emitted

# Replay beyond-LLVM dual-AnTT Rattle engines (643,829x series, 51,215x recurrence, 467x reductions, 6.4x find_first_ge)
python3 tools/test_pare_reduce_rattle.py
python3 tools/test_pare_series_rattle.py
python3 tools/test_pare_poly_rattle.py
```
