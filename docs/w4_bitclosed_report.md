# Wave-4 Track 4: Closed-Form Bit-Manipulation Loops (`seq_bitclosed`)

## 1. Overview & Owned Deliverables

Track 4 implements `seq_bitclosed` in Engine B: a general, formally verified LLVM 23 pass, planner, and dual-solver proof stack that recognizes and lowers two classic families of bit-manipulation loops to branchless `O(1)` closed-form x86-64 bit-manipulation sequences (`pdep`/`tzcnt` and `lzcnt`/`tzcnt`), with **zero crate/function name matching**, explicit CPU target-feature gating (`+bmi2`, `+bmi`, `+lzcnt`, `+popcnt`), mandatory `WD-01` (`noundef_gate` + `freeze`) soundness, and structured `planner_refusals` (zero silent drops).

### Strictly Disjoint New Files (6 Owned Files, 0 Tracked Files Modified)
1. [`llvm-plugin/evis/evis_seq_bitclosed.h`](../llvm-plugin/evis/evis_seq_bitclosed.h) — Public header exporting `kBitclosedKind`, `surveyBitclosedFunction`, `lowerBitclosedLoop`, `emitBitclosedKernels`, `badBitclosedParams`, and `detail::*`.
2. [`llvm-plugin/evis/evis_seq_bitclosed.cpp`](../llvm-plugin/evis/evis_seq_bitclosed.cpp) — LLVM 23 recognizers, shared closed-form IR kernel builders (both inline lowering and standalone `evis_seq_bitclosed_*` kernel emission), CPU feature gates, `WD-01` `freeze` insertion, and JSONL survey output (`<survey>/bitclosed.jsonl`).
3. [`tools/pare_opt_x86/bitclosed_proofs.py`](../tools/pare_opt_x86/bitclosed_proofs.py) — Dual-solver (`Bitwuzla` + `Z3`) V0/V1/V2 formal verifier, private `x86sem` extension with shrinking-remainder `PDEP`, live CPU `model_check`, Anthropic `x86-model` (`AnTT` + `antt-core`) verification, and 10 adversarial negative mutants.
4. [`tools/pare_opt_x86/bitclosed_planner.py`](../tools/pare_opt_x86/bitclosed_planner.py) — Survey reader, Layer-1 contract proof orchestrator, truthful `O(1)` `CostVector` model, `evis.plan.v1` entry generator, and structured `planner_refusals` (`family="bitclosed"`).
5. [`tools/test_evis_w4_bitclosed.py`](../tools/test_evis_w4_bitclosed.py) — End-to-end verification suite covering all 44 formal proofs, all 10 adversarial mutants, 13 C bit-loop variants (exhaustive differential edge-case execution), `-mno-bmi2/-mno-bmi/-mno-lzcnt` feature-gate refusals, real open `Val-Fresh v3` `rsdict` & `alac` lowering, and ASan/UBSan checks via `opt`.
6. [`docs/w4_bitclosed_report.md`](w4_bitclosed_report.md) — This report and post-merge glue checklist.

---

## 2. General Closed-Form Families & Target-Feature Gates

All 10 forms are implemented and formally proved for both **32-bit** and **64-bit** words (**20 standalone IR kernels** `evis_seq_bitclosed_<form>_w{32,64}_<digest16>`):

| Family | Form(s) | Scalar Loop Shapes Recognized (C & Rust) | Closed Form (`W ∈ {32, 64}`) | Required Target Features |
| :--- | :--- | :--- | :--- | :--- |
| **Select (BLSR)** | `select_blsr_mask` | `while (r > 0) { x &= x - 1; r--; }` (pre-update & `LoopRotate` post-update), `x ^= x & -x` / `x & ~(x & -x)`, bounded `for i in 0..B` (e.g., `rsdict::RsDict::select1`/`select0`), optional `x != 0` guard | `(r < W) ? pdep(~0 << (r & (W-1)), x) : 0` (`@llvm.pdep.i{32,64}` -> `shlx` + `pdep` + `cmp` + `cmovb`; outer `cttz` fuses directly to `tzcnt`) | `+64bit`, `+bmi`, `+bmi2` (+`+popcnt` if rank counter live-out under `x == 0` guard) |
| **Select (Bitscan)** | `select_bitscan` | `for i in 0..B { if ((x >> i) & 1) { if (r == 0) return i; r--; } }` (`select1` and `select0` polarity, `(x >> i) & 1`, `x & (1 << i)`, shifting `x >>= 1`, folded `i < B - 1`) | `dep = (r < W) ? pdep(1 << (r & (W-1)), x_eff) : 0; found = dep != 0; pos = tzcnt(dep)` | `+64bit`, `+bmi`, `+bmi2` (+`+popcnt` if exhaust exit uses remaining rank) |
| **Unary (Word-Shifting)** | `unary_l1`, `unary_l0`, `unary_t1`, `unary_t0` | Leading/trailing 1s/0s `while ((w & bit) && c < cap) { c++; w <<= 1; }` (pre-shift & `LoopRotate` post-shift, capped & uncapped, explicit `w != 0` / folded `icmp sgt w, 0`, folded `(w & 2) == 0`) | `run = lzcnt/tzcnt(ones ? ~w : w)`; `step = min(run, cap)` (with `(w == 0) ? (zero_guard ? 0 : cap) : min(run, cap)` for `l0`/`t0`); `w_out = (step >= W) ? 0 : shift(w, step)` (zero shift-by-width UB) | `+64bit`, `+lzcnt` (leading) or `+bmi` (trailing) |
| **Unary (Bit-Cursor)** | `unary_idx_l1`, `unary_idx_l0`, `unary_idx_t1`, `unary_idx_t0` | Indexed bit-cursor unary loops `w << (pos & (W-1))` with cold refill diamond and EOF guard (e.g., `alac::dec::decode_rice_symbol` and C Rice/Golomb decoders) | Under guarded fast path (`pos < min(refill_limit, cur_len)`, `cur_len <= W`, `buf_len < 2^60`), `run = lzcnt/tzcnt(ones ? ~(w << pos) : (w << pos))`; `status ∈ {0: fallback, 1: term inside avail, 2: cap reached inside avail}`, falling back to the untouched scalar loop across refill/EOF boundaries | `+64bit`, `+lzcnt` (leading) or `+bmi` (trailing) |

### Soundness & Diagnostics Guarantees
- **LLVM 23 `pdep` Lowering:** Emits target-independent `@llvm.pdep.i{32,64}` (`Intrinsic::pdep`), gated strictly on `TargetFeatures::has(Feat_64Bit | Feat_BMI | Feat_BMI2)` so non-BMI2 targets refuse cleanly rather than lowering to a slow software expansion.
- **`WD-01` Poison/Undef Gate:** Every loop-entry value consumed multiple times in closed-form code is wrapped in `freeze` (`freezeIfNeeded`). In `bitclosed_proofs.check`, `noundef_gate.judge(contract)` is mandatory and rejects any contract carrying non-frozen `undef` or unproved poison flags.
- **Zero Silent Drops (`planner_refusals`):** Every refused candidate or near-candidate is emitted to `arbiter.pending_log.refusals` with `family="bitclosed"` and stage `feature_rejected`, `survey_rejected`, `missing_contract`, `proof_rejected`, or `kernel_rejected`.

---

## 3. Formal Verification Results (Bitwuzla + Z3 + `x86-model` + CPU)

Every positive proof obligation returns **`unsat` in BOTH Bitwuzla and Z3**; every adversarial mutant returns **`sat` in BOTH Bitwuzla and Z3** (or WD-01 rejection).

### Summary Table (`bitclosed_proofs.py` — 44 / 44 Passed)

| Proof Category | Count | SMT Obligations / Runs | Cold Wall Time | Bitwuzla | Z3 | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V2 Algebraic & Inductive Lemmas** (`algebra`) | 1 | 67 SMT queries | 1.0–1.3 s | `67 unsat` | `67 unsat` | **PROVED** |
| **V1 Compiled x86-64 ELF Kernels** (`10 forms × 2 widths × 2 CPUs`: `x86-64-v3`, `raptorlake`) | 40 | 376 SMT queries (`7–11`/kernel) | 0.0–0.1 s each | `376 unsat` | `376 unsat` | **PROVED** |
| **Host CPU Hardware Check** (`model_check`, i9-14900K) | 1 | 131 unique insns / 26,986 runs | 3.0–4.0 s | — | — | **0 mismatches** |
| **Anthropic `x86-model` (`AnTT` + `antt-core`)** (`pdep_any` 64/32, `tzcnt` 64/32, `lzcnt` 64/32, `blsr` 64) | 1 | 14 claims (7 pos + 7 spoiled neg) | 5.6–9.3 s | — | — | **7/7 agreed, 7/7 spoiled refused** |
| **Adversarial Negative Mutants** (`mutants`) | 1 | 9 ELF mutants + 1 WD-01 mutant | 0.4–0.6 s | `9 sat` | `9 sat` | **10/10 refused** |
| **Total Standalone Kernel & Theory Proofs** | **44** | **452 SMT + 14 AnTT + 26,986 CPU** | **7.1–11.4 s** | **100%** | **100%** | **44 / 44 PROVED** |

### Key Verified Inductive & Boundary Theorems (V2 + V1)
- **PDEP Bit-Exact Encoding & Inductive Step:** Direct equivalence `pdep_bv == pdep_textbook_bv` on `w8/w16`, complete recursive bit characterization (`pdep_bit0_def`, `pdep_shift1_rec`) on `w32/w64`, BLSR equivalences (`x ^ (x & -x) == x & (x - 1)` and `x & ~(x & -x) == x & (x - 1)`), popcount exhaustion induction (`popcnt(x & (x - 1)) + 1 == popcnt(x)` and `popcnt(x) == 0 <=> x == 0`), `select_blsr_mask` inductive step + `cttz(pdep(~0 << r, x)) == cttz(pdep(1 << r, x))`, and `select_bitscan` bit-index inductive step.
- **Unary Shift & Bit-Cursor Soundness:** Base (`cap == 0`, terminating bit first), inductive step (`cap > 0` + matching bit), all-ones shift-by-width (`word == ~0, cap >= W => word_out == 0`, zero shift-by-64 UB), all-zeros (`word == 0` with and without `HasZeroGuard`), `unary_idx` guard & refill-boundary soundness, and `alac`-style EOF non-wrap (`cur_len <= W && buf_len < 2^60 && pos < cur_len => (buf_len << 3) != -(cur_len - pos)`).
- **V0 Layer-1 Contract Proofs (`check(region, row)`):** Verified with dual solvers + `noundef_gate` on:
  - Open `Val-Fresh v3` `rsdict-0.0.8`: `RsDict::select0` (headers 4, 35) and `RsDict::select1` (headers 4, 37) — **4 / 4 proved & lowered** to `pdep` + `tzcnt`.
  - Open `Val-Fresh v3` `alac-0.5.0`: `alac::dec::decode_rice_symbol` (header 1) — **1 / 1 proved & lowered** (proving all cold refill loads/stores/`memcpy` and EOF exit are provably dead under `H_fast`) to `shlx` + `not` + `lzcnt`.
  - Synthetic C suite: **13 / 13 positive functions proved & lowered** across all forms (32-bit & 64-bit), with exhaustive native differential testing matching scalar `-O3` bit-for-bit on every edge case (`x = 0, ~0, 1<<63`, `r = 0..100`, `r = popcnt-1/popcnt/popcnt+1`, `max_k = 0..100`, and all `BitReader32` refill/EOF boundaries).

### Adversarial Negative Mutant Results (`10 / 10` Caught)

| # | Mutant Name | Injected Defect | Bitwuzla | Z3 | Verdict |
| :-: | :--- | :--- | :---: | :---: | :---: |
| 1 | `select_off_by_one_r` | `pdep(~0 << (r + 1), x)` off-by-one rank | `sat` | `sat` | **REFUSED** |
| 2 | `select_missing_r_ge_64_guard` | Drops `r < 64` guard (`shlx` wraps `r == 64` to `0`) | `sat` | `sat` | **REFUSED** |
| 3 | `select_missing_x_eq_0_guard` | `select_bitscan` sets `found = (r < 64)` instead of `dep != 0` | `sat` | `sat` | **REFUSED** |
| 4 | `select_wrong_r_eq_popcnt_exit` | `select_bitscan` returns `pos = 0` instead of `64` when `dep == 0` | `sat` | `sat` | **REFUSED** |
| 5 | `unary_all_ones_shift64_ub` | Drops `step >= 64 ? 0 : shl` guard (`word == ~0` shifts by 0) | `sat` | `sat` | **REFUSED** |
| 6 | `unary_max_k_zero_mismatch` | Clamps `cap` to `>= 1` so `cap == 0` returns `step == 1` | `sat` | `sat` | **REFUSED** |
| 7 | `unary_wrong_bit_polarity` | Uses `lzcnt(word)` instead of `lzcnt(~word)` for `unary_l1` | `sat` | `sat` | **REFUSED** |
| 8 | `unary_idx_missing_refill_guard` | Tests `run < cap` instead of `run < min(cap, avail)` | `sat` | `sat` | **REFUSED** |
| 9 | `unary_l0_missing_zero_branch` | Returns `min(64, cap)` instead of `cap` when `word == 0, cap > 64` | `sat` | `sat` | **REFUSED** |
| 10 | `wd01_non_frozen_undef_input` | Layer-1 contract with unfrozen `undef` / `nsw` poison flag | WD-01 gate | WD-01 gate | **REFUSED** |

---

## 4. Build, Feature-Gate & ASan/UBSan Verification

- **Compiler Cleanliness:** `llvm-plugin/evis/evis_seq_bitclosed.cpp` compiles cleanly under LLVM 23 with `-std=c++17 -O2 -Wall -Wextra -Werror` in both Release and `SANITIZE=1` (`-fsanitize=address,undefined -fno-sanitize=vptr -fno-sanitize-recover=undefined`).
- **ASan/UBSan Verification (via `opt` ONLY, never via `rustc -Zllvm-plugins=.../asan/libevis.so`):** Preloading `libasan.so:libubsan.so` with `ASAN_OPTIONS=detect_leaks=0:alloc_dealloc_mismatch=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` passed with **0 ASan/UBSan findings** across:
  1. `evis-bitclosed-kernels` (all 20 IR kernels + `verify`),
  2. Survey + lowering of all 13 synthetic C functions (`test_02`),
  3. Survey + forced-plan refusal on `-march=x86-64 -mno-bmi -mno-bmi2 -mno-lzcnt -mno-popcnt` (`test_03`),
  4. Survey + lowering on real `rsdict-0.0.8` and `alac-0.5.0` LLVM bitcode (`test_04`).
- **Feature-Gate & `planner_refusals` Tests (`test_03`):** Compiling with `-mno-bmi -mno-bmi2 -mno-lzcnt -mno-popcnt` produces **0 planned candidates**, records structured `family="bitclosed", stage="feature_rejected"` refusals for every candidate loop (zero silent drops), and skips forced lowering with explicit `target lacks +bmi2/+bmi` reason. Volatile side-effect near-candidates record `stage="survey_rejected"`.
- **Unit Test Suite:** `python3 -B tools/test_evis_w4_bitclosed.py` — **4 / 4 tests PASS (`1.48 s`)**.

---

## 5. Live Benchmarks: Callgrind Ir & Exclusive P-Core Wall-Clock Timings

Measured on **Intel Core i9-14900K** (Rust `nightly-2026-08-15`, Clang 23.1.0, `-O3 -Ctarget-cpu=native` / `-march=native` for wall-clock; Valgrind Callgrind `--toggle-collect=work_<name>` with `-Ctarget-feature=-gfni,-avxvnni,-vpclmulqdq,-sha` / `-march=skylake` for Ir; P-core timing pinned via `taskset -c 0`, `REPS=31`, 3 interleaved alternating rounds under `evis_slot.py --exclusive`).

| Benchmark | Language / Form(s) | Checksum (Plain == Evis) | Plain Ir | `seq_bitclosed` Ir | Ir Speedup (Delta) | Plain Wall (ms) | `seq_bitclosed` Wall (ms) | Wall Speedup (Delta) |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | :---: |
| **`rsdict_positions`** (Val-Fresh v3) | Rust / `select_blsr_mask` w64 | `d178b0cb4d7906a0` (exact) | 9,302,988 | 8,847,729 | **1.051x (-4.9%)** | 0.7426 | 0.7000 | **1.061x (-5.7%)** |
| **`alac_residuals`** (Val-Fresh v3) | Rust / `unary_idx_l1` w32 | `92aaa24405c0f256` (exact) | 28,700,494 | 26,537,216 | **1.082x (-7.5%)** | 1.8323 | 1.3472 | **1.360x (-26.5%)** |
| **`c_select_blsr`** (100k queries) | C / `select_blsr_mask` w64 | `a74620d80c642232` (exact) | 5,782,833 | 1,781,112 | **3.247x (-69.2%)** | 0.9026 | 0.0788 | **11.460x (-91.3%)** |
| **`c_select_bitscan`** (100k queries) | C / `select_bitscan` w64 | `a74620d80c642232` (exact) | 17,434,035 | 1,600,018 | **10.896x (-90.8%)** | 6.4466 | 0.0642 | **100.455x (-99.0%)** |
| **`c_unary_shift`** (100k symbols) | C / `unary_l1` w64 | `818891015d1e48ae` (exact) | 7,193,296 | 2,756,411 | **2.610x (-61.7%)** | 0.7415 | 0.1059 | **7.005x (-85.7%)** |
| **`c_unary_cursor`** (65.5k Rice sym) | C / `unary_idx_l1` w32 | `cd52ec1d2893f2ff` (exact) | 8,326,764 | 6,073,135 | **1.371x (-27.1%)** | 0.5462 | 0.2752 | **1.985x (-49.6%)** |

### Benchmark Analysis
- **`alac_residuals` (`1.360x` / `-26.5%` wall-clock, `-17.2%` Ir inside `decode_rice_symbol`):** Replacing the per-bit unary loop (`12.58M -> 10.42M` Ir in `decode_rice_symbol`) with a single `shlx + not + lzcnt` fast path eliminates unpredictable branch mispredictions on random Rice run lengths (`0..4` ones per symbol), yielding a **36% real-world wall-clock speedup** on the full ALAC audio decoder!
- **`rsdict_positions` (`1.061x` / `-5.7%` wall-clock, `-4.9%` Ir):** Both inlined `select1_raw` loops inside `RsDict::select1` (headers 4 and 37) compile down to a 2-instruction `pdep rax, rdx, [rax+0x98]; tzcnt rdx, rax` sequence. Because `Val-Fresh v3`'s `rsdict_positions` constructs a 25%-density bitmap (`rng.next() & rng.next()`), ~95% of `RsDict::select1` instructions spend time in the binomial enumerative-coding table loop (`enum_code::select1`), while the remaining ~5% in uncompressed `select1_raw` blocks are completely eliminated. On dense bitmaps or standalone rank/select (`c_select_blsr`, `c_select_bitscan`), `seq_bitclosed` eliminates **69–91% of all instructions**.

---

## 6. Post-Merge Coordinator Glue Checklist (~25 Lines Across 7 Files)

All 6 track files are 100% self-contained and require zero edits to existing files prior to merge. Post-merge wiring takes ~2 minutes across 7 files:

### 1. `llvm-plugin/build_evis.sh` (1 line — line 88)
Add `evis/evis_seq_bitclosed.h` to `H_SEQ` (`evis_seq_bitclosed.cpp` already matches `evis/evis_seq*.cpp` -> `SEQ`):
```bash
H_SEQ=("${H_COMMON[@]}" evis/evis_seq.h evis/evis_seq_byterun.h evis/evis_seq_bitclosed.h evis/evis_seq_kernels.inc)
```

### 2. `llvm-plugin/evis/evis_seq.cpp` (5 lines — lines 52, 115, 146, 215)
```cpp
// In namespace detail (line 52):
bool lowerBitclosed(LoopSite &S);                                     // evis_seq_bitclosed.cpp
void surveyBitclosed(Function &F, StringRef Print, StringRef OutDir); // appends lines to <OutDir>/bitclosed.jsonl
void emitBitclosedKernels(Module &M);

// In lowerSingle (line 115):
  else if (E.Kind == "seq_bitclosed")
    Done = detail::lowerBitclosed(S);

// In SeqSurvey::lower (line 146):
  detail::surveyBitclosed(F, FP.own(F), EvisConfig::get().Survey);

// In EvisSeqKernelsPass::run (line 215):
  detail::emitBitclosedKernels(M);
```

### 3. `llvm-plugin/evis/evis_plan.cpp` (8 lines — lines 259, 264)
Note: `evis_plan.cpp` belongs to build group `COMMON` (not `SEQ`), so validate `seq_bitclosed` params inline right next to `seq_bitbuf_refill` without adding a cross-group header include:
```cpp
// In isKind (line 259):
  return Kind == "seq_crc32c_step" || Kind == "seq_subset_scan" || Kind == "seq_varint_decode" ||
         Kind == "seq_bitbuf_refill" || Kind == "seq_bitclosed" || (Kind.starts_with("seq_") && is_contained(kTieBreak, Kind));

// At top of badParams (line 264):
  if (Kind == "seq_bitclosed") {
    const StringRef Form = P.getString("form").value_or("");
    const bool KnownForm = Form == "select_blsr_mask" || Form == "select_bitscan" ||
                           Form == "unary_l1" || Form == "unary_l0" || Form == "unary_t1" || Form == "unary_t0" ||
                           Form == "unary_idx_l1" || Form == "unary_idx_l0" || Form == "unary_idx_t1" || Form == "unary_idx_t0";
    const auto W = P.getInteger("width");
    if (!KnownForm) return "params: no such closed-form bit-manipulation form";
    if (!W || (*W != 32 && *W != 64)) return "params: width is not 32 or 64";
    return misfit(P.get("kernel"), Want::Hash) ? "params: kernel hash is missing or malformed" : nullptr;
  }
```

### 4. `tools/evis_opt/plan_schema.py` (1 word — line 33)
```python
UNNAMED = {"seq_crc32c_step", "seq_subset_scan", "seq_varint_decode", "seq_bitbuf_refill", "seq_bitclosed"}
```

### 5. `tools/evis_opt/types.py` (1 word — line 19)
Add `"bitclosed"` to the `("evis_seq", k)` tuple in `PLACES`:
```python
    **{("evis_seq", k): (_LOW, "seq", f"seq_{k}") for k in ("scan", "limbs", "hex_decode", "hex_encode", "adler4", "crc32c", "crc32c_step", "crc_fold", "vec_prefix", "subset_scan", "varint_decode", "bitbuf_refill", "bitclosed")},
```

### 6. `tools/evis_opt/arbiter.py` (8 lines — lines 236, 249)
Add a dedicated O(1) closed-form branch right next to `seq_bitbuf_refill` (so bounded loops like `alac`'s `cap = 9` are not blocked by `FEWEST_TURNS = 16` or scalar `PEEL = 8`):
```python
    elif kind == "seq_bitclosed":
        why = []
        if cost.entry_overhead_uops > 16:
            why.append(f"closed-form entry of {cost.entry_overhead_uops:g} uops exceeds 16 uop budget")
        if nested and nested_short > SHORT_EXIT_NESTED:
            why.append(f"an entry guard of {nested_short:g} uops for every turn of the outer loop")
        out.append(Gate("breakeven", not why, "; ".join(why) or f"O(1) closed-form bit-manipulation ({cost.entry_overhead_uops:g} uops total)"))
```
And on line 249:
```python
    if loop.data_dependent_exit and kind not in LENGTH_FIRST and kind != "seq_bitclosed":
```

### 7. `tools/evis_opt/seq.py` (10 lines — lines 32, 185)
```python
# In candidates() (line 32): add *bitcloseds(ctx, survey, workers)

# Below bitbufs() (line 185):
def bitcloseds(ctx, survey, workers):
    """Closed-form bit-manipulation loops (`pdep`/`tzcnt` select and `lzcnt`/`tzcnt` unary prefix)."""
    rows = [r for r in _context.rows(survey / "bitclosed.jsonl") if not r.get("why")]
    prints = _context.fp_index(survey) if rows else {}
    names = [(r["function"], hook, r["header"]) for r in rows for (name, hook), ir in prints.items() if (name, ir) == (r["function"], r["ir"]) and not ctx.refused(name, hook, r["header"])]

    def make(left):
        from pare_opt_x86 import bitclosed_planner, proofs
        proofs.JOBS, functions = workers, {f for f, *_ in left}
        found = bitclosed_planner.make(ctx.contracts, survey, workers=workers, only=lambda f: f in functions)[0]
        return [c for c in found if (c.function, c.plan_hook, c.header_block) in left]
    return wave_g(ctx, "bitclosed", "bitclosed", names, make, survey / "bitclosed.jsonl", survey / "seq",
                  ready=lambda made, loops: adapters._ready(made, "evis_seq", "bitclosed", ("form", "width", "kernel"), loops))
```
