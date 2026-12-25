# Wave 3 Track 2 Report — Version-Hint Gates & Stack-Buffer `Formulas::make`

**Branch:** `feat/w3-t2-hints-ir` (base `3354f5f`)  
**Owned files touched:**
- `tools/pare_opt_hints/versions.py`
- `llvm-plugin/evis/evis_vec_ir.cpp`
- `tools/test_evis_w3_version_gate.py` (new)
- `docs/w3_version_gate_report.md` (new)

---

## 1. Summary of Changes

### A. Version-Hint Gates (`tools/pare_opt_hints/versions.py`)

1. **Rule 1 — Unreachable Runtime Lower-Bound Filter (`REACH = 1 << 16`):**
   - **Problem:** When a loop indexes a slice using a value loaded from memory (`u16`, `u31`, `u32`, or a shifted `u64`), `Guess.path()` bounds it using the static type maximum `self.most(j)` (`65,535`, `2^31 - 1`, `2^32 - 1`, `2^59 - 1`, `2^61 - 1`, `2^62 - 1`), emitting runtime entry guards like `len > 4,294,967,295` or `len > 65,535`. These guards are never taken at runtime, yet LLVM compiles and optimizes the dead cloned loop, inflating prologue spills and instruction counts (`naga_shaders +58.5K` Ir, `varisat_queens +37.1K` Ir, `lewton::BitpackCursor::read_huffman +79.8K` Ir; 65/147 Dev-84 and 135/211 Val-Fresh-v2 version hints dead).
   - **Fix:** Added `_lower_bound()` and `_unreachable()` checked in `guard()` across `(*g.first, *some)`, raising `NoGuard("an unreachable bound")` whenever a guard requires a dynamic runtime value to reach `>= REACH` (covering `ult`/`ule` with constant or non-wrapping `add(..., const)` LHS, negated `not(ult/ule)` with constant RHS, and signed `slt`/`sle`, while explicitly ignoring two's-complement negative offsets like `-1`/`-2` and constant-RHS upper bounds like `sizes()` overflow checks `expr < 2^62` or `bzip2`'s `idx + 62 < 2,097,183`).
   - **Threshold Selection (`1 << 16` vs `1 << 24`):** Tested both empirically on open Dev-84 workloads (`roxmltree`, `bzip2_compress`, `daachorse_build`, `yazi_decompress`, `yazi_compress`) and Val-Fresh-v2:
     - `1 << 16` (`65,536`) rejects every `u16::MAX` (`len > 65535`), `u21::MAX` (`regex-automata::shuffle_states`), `u31::MAX`, `u32::MAX`, and shifted-`u64` dead bound while keeping every `u8` (255), 15-bit FFT/deflate (`<= 32,767`), and constant-RHS upper bound (`bzip2` `2,097,183`) intact.
     - On `roxmltree`, `1 << 16` improves over `1 << 24` by **`-48,072` Ir** (`235,450,868 -> 235,402,796`) by dropping 11 dead `NamespaceId(u16)` `ult(65535, len)` guards, with **0 Ir difference** on `bzip2_compress`, `daachorse_build`, `yazi_decompress`, `yazi_compress`, `mlkem_roundtrip`, `lewton_decode`, `naga_shaders`, `varisat_queens`, and `fancy_repeats`.

2. **Rule 2 — Single-Exit Guard Complexity Cap (`SINGLE_EXIT_PER_WAY = 12`):**
   - **Problem:** `worth()` previously returned `True` unconditionally whenever `exits_left == 1`, allowing giant switch/branch guards like `naga::make_rule` (18 ops, 1 way) and `naga::Validator::validate_impl` (20 ops, 1 way).
   - **Fix:** Updated `worth()` to `operations(guard, first) <= (SINGLE_EXIT_PER_WAY if exits_left == 1 else PER_WAY) * ways`.
   - **Impact:** Drops `naga::make_rule` (18 > 12) and `naga::Validator::validate_impl` (20 > 12) while keeping every real winner intact (`ml_kem::ntt` 9 ops/1 way, `ml_kem::ntt_inverse` 13 ops/2 ways <= 24, `daachorse::push_block` 8 ops/1 way, `yazi::inflate` 17 ops/2 ways <= 24, `num_bigint::ntt` 14 ops/2 ways <= 24, `bzip2` 11 ops/1 way).

3. **Rule 3 — Partial Nested-Loop Versioning Gate in Large Functions (`LARGE_FUNCTION_BLOCKS = 256`) & `fancy_regex::vm::run` Ablation:**
   - **Experimental Ablation on Open `fancy_repeats` (`fancy_regex::vm::run`, 682 blocks, 4 switches, 24 loops):**

     | Arm | Hints on `fancy_regex::vm::run` | `fancy_repeats` Ir | Delta vs Plain | Ratio | Stack Frame |
     |---|---|---:|---:|---:|---|
     | Plain (`-O3`) | none | `31,544,369` | `0` | `1.0000×` | `0x388` |
     | `no-vm-hints` | 0 on `vm::run` | `31,544,369` | `+0` | `1.0000×` | `0x388` |
     | `placebo` | cleanup only | `31,512,877` | `-31,492` | `1.0010×` | `0x388` |
     | `only-version` | 2 `version` (`hdr=50`, `658`, `all=False`) | `31,644,797` | `+100,428` | `0.9968×` | `0x388` |
     | `noversions` (`PARE_HINTS_VERSIONS=0`) | 6 `edge` + 5 `bit` | `31,798,436` | `+254,067` | `0.9920×` | `0x398` |
     | `only-edge` / `only-bit` | 6 `edge` or 5 `bit` alone | `31,798,436` | `+254,067` | `0.9920×` | `0x398` |
     | Baseline Evis (`3354f5f`) | 2 `version` + 6 `edge` + 5 `bit` | `31,930,356` | `+385,987` | `0.9879×` | `0x398` |

   - **Causal Finding:**
     - The 2 `version` hints (`hdr=50` at depth 3 and `hdr=658` at depth 2) cause **`+131,920` Ir** (`34.2%` of the `+386K` regression). Both perform **partial panic elimination (`all=False`)**: they close `unwrap_failed` while leaving `panic_bounds_check` open inside the cloned loop, so LLVM cannot vectorize or replace the loop with `memcpy` while still paying code bloat and extra live ranges inside the 682-block VM loop.
     - The remaining **`+254,067` Ir** and the `0x388 -> 0x398` (`+16B`) frame inflation come strictly from the **6 `edge` + 5 `bit` hints** on the 5 tiny UTF-8 inner loops (`blocks 107, 155, 204, 252, 269`), which are emitted by unowned `tools/pare_opt_hints/planner.py` and applied by unowned `llvm-plugin/evis/evis_hints.cpp` (flagged for a follow-up track outside W3-T2 file ownership).
   - **Fix in `versions.py`:** In `_best()`, if closing all panics `todo` fails and the loop is nested (`depth >= 2`) inside a large enclosing function (`_function_span(contract) >= LARGE_FUNCTION_BLOCKS`, inferred deterministically from block indices in the contract), refuse partial subset versioning (`return None`). Complete panic elimination (`len(exits) == len(todo)`) remains fully allowed at all depths and function sizes (preserving `yazi::decode::inflate`, `num_bigint::mac3_u64`, `ml_kem`, `bzip2`), as does partial versioning at `depth == 1` or in functions with span `< 256`.

### B. Stack-Buffer `Formulas::make` (`llvm-plugin/evis/evis_vec_ir.cpp`)
- Replaced `std::string Key; raw_string_ostream OS(Key);` and `toString(X, 16, false)` in `Formulas::make` with stack-buffered `SmallString<128> Buf`, `std::to_chars` (`appendDec`), and local stack hex formatters (`appendHex` lowercase `0x...` for `(const void *)V`, `appendAPIntHex` uppercase hex for `APInt` of any width, zero `raw_ostream` or `APInt::toString` calls).
- Verified **100% byte-for-byte identical keys** (preserving exact `std::map` iteration order in `Formulas::values()`), **0 calls** to `raw_ostream` / `raw_string_ostream` / `APInt::toString` in `Formulas::make` disassembly, and **0 diffs** across all Engine A surveys and lowered IR modules against `3354f5f`.

---

## 2. Build, Symbol Hygiene & Test Verification

All builds and heavy tests ran under `tools/evis_slot.py --slots 2` (`EVIS_BUILD_JOBS=2`, `RUSTUP_TOOLCHAIN=nightly-2026-08-15`).

| Build / Suite | Result | Details |
|---|---|---|
| Release `target/evis/libevis.so` | **PASS** | 0 warnings (`-Wall -Wextra -Werror`); exports `llvmGetPassPluginInfo` only |
| ASan+UBSan `target/evis/asan/libevis.so` | **PASS** | 0 warnings (`-Wall -Wextra -Werror`); exports `llvmGetPassPluginInfo` only |
| `tools/test_evis_w3_version_gate.py` (NEW) | **12/12 PASS** (1.1s) | Rules 1/2/3 boundaries, partial recovery, Rust E2E `u32` vs affine, `objdump` zero-`raw_ostream`, Release vs ASan/UBSan survey parity |
| `tools/test_pare_opt_hints.py` | **38/38 PASS** (134.5s) | Full hints planner & runtime execution suite (`REACH = 1 << 16`) |
| `tools/test_evis_vec_ir_memo.py` | **2/2 PASS** (0.02s) | Deep diamond DAG & inner-cycle memoization guards |
| Exact IR Parity vs base `3354f5f` | **0 diffs** | **797 survey files / 888 turns** and **140 lowered `(module, mode, width)` cases** 100% byte-for-byte identical to `3354f5f` |
| `tools/test_evis_h1_ir_parity.py` | **7/8 classes PASS** | `Surveys` (744 turns), `Hooks` (700 files), `Refusals`, `Entries`, `Fixture` all PASS; `Lowered` vs Wave G (`8961251`) differs only on pre-existing Wave 2G `evis.page` multi-page re-entry |

---

## 3. Live Open-Workload Verification

### A. Val-Fresh-v2 Rust Workloads (Isolated Callgrind Count Build vs Plain `-O3`)

| Workload | Baseline Evis (`3354f5f`) | Patched Evis (W3-T2) | Net Recovery | Checksum |
|---|---:|---:|---:|---|
| **`naga_shaders`** | `+58,548` Ir (`0.9966×`) | **`+50` Ir (`1.0000×`)** | **`-58.5K` Ir** (regression eliminated) | `de89cf64005f45fb` exact |
| **`varisat_queens`** | `+37,109` Ir (`0.9958×`) | **`-16,818` Ir (`1.0019×`)** | **`-53.9K` Ir** (now faster than plain) | `494e1224aed0a83d` exact |
| **`fancy_repeats`** | `+385,987` Ir (`0.9879×`) | **`+254,067` Ir (`0.9920×`)** | **`-131.9K` Ir** (100% of version-hint drag removed; exact match to `PARE_HINTS_VERSIONS=0`) | `9aeeb4e259ed6788` exact |
| **`lewton_decode`** | `-2,608,617` Ir (`1.0778×`) | **`-2,688,406` Ir (`1.0803×`)** | **`-79.8K` Ir** (`read_huffman` drag removed) | `7c20f496ef6d9d21` exact |
| **`mlkem_roundtrip`** | `-3,036,000` Ir (`1.1173×`) | **`-3,036,720` Ir (`1.1173×`)** | **100% intact** | `6a215e3e0de98fb8` exact |

### B. Dev-84 Open Workloads (`dev84.py --mode dev`, `REACH = 1 << 16` vs `1 << 24`)

| Workload | Split | `REACH = 1 << 24` | **`REACH = 1 << 16` (Selected)** | Wall-Clock (`1 << 16`) | Result |
|---|---|---:|---:|---:|---|
| **`yazi_decompress`** | `train` | `5,145,217` (`x1.193`) | **`5,145,217` (`x1.193`)** | `x1.068` faster | `same` |
| **`yazi_compress`** | `train` | `8,204,839` (`x1.147`) | **`8,204,839` (`x1.147`)** | `x1.011` | `same` |
| **`roxmltree`** | `train` | `235,450,868` (`x1.003`) | **`235,402,796` (`x1.003`, `-48.1K` Ir better)** | `x1.004` | `same` |
| **`daachorse_build`** | `val2` | `32,274,007` (`x1.005`) | **`32,274,007` (`x1.005`)** | `x0.991` | `same` |
| **`bzip2_compress`** | `val` | `43,761,126` (`x1.001`) | **`43,761,126` (`x1.001`)** | `x0.988` | `same` |
