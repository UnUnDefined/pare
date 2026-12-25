# C5b Fixes Report: `seq_scan` Selectivity & Bloat Cap, Fail-Loud Planner Errors, and Absorbing-Zero Byte-128 Lowering

**Branch:** `feat/fix-c5b-seqscan-and-failloud` (base `6483c9c`)  
**Owned files touched:** `llvm-plugin/evis/evis_seq_lower.cpp`, `tools/evis_opt/adapters.py`, `tools/evis_opt/arbiter.py`, `tools/evis_opt/plan.py`, `tools/evis_cli/driver.py`, `tools/test_evis_arbiter_cli.py`, `tools/test_evis_c5b_fixes.py`, `docs/fix_c5b_report.md`

---

## 1. Summary of Fixes

### Fix 1 — `seq_scan` selectivity gate, inline corner check, and per-function inline bloat cap
**Files:** `tools/evis_opt/adapters.py`, `tools/evis_opt/arbiter.py`

1. **Idle byte count from proved tables (`adapters._skipped`)**:
   - Computes `idle_bytes` directly from the proved `class` + `tables` via `pare_opt_x86.byte_class.skipped` rather than trusting human-only evidence text.
   - Validates table shape (16-byte rows and exact row counts for `eq1`/`eq2`/`eq3`), returning `None` on malformed/incomplete tables so the arbiter rejects unknown sets cleanly instead of crashing or over-counting.
2. **Minimum idle-byte selectivity (`arbiter.narrow`, `IDLE_MIN = 64`)**:
   - Rejects data-dependent-exit `seq_scan` loops skipping fewer than 64 of the 256 byte values (or an unknown count) unless a real PGO profile (`has_pgo=True`) measures average runs of at least `peel_turns + needed_turns(cost)`.
   - Non-data-exit folds (`data_dependent_exit=False`) are unaffected.
   - In `_Round.margins()`, if a `seq_scan` candidate on a slot fails `narrow`, any `seq_subset_scan` on the same slot that also fails `narrow` is rejected (`since any other byte ends this loop`), closing the bypass where narrow terminating scans re-entered under `seq_subset_scan`. Standalone `seq_subset_scan` loops (where the loop continues after non-idle bytes) retain their `IDLE_SHORT_TEST = 10` threshold.
3. **Cold inline scan check (`arbiter.off_the_way`, `CLEAN_UP = 1`)**:
   - In single-loop functions (`outlined=False`), emitting an inline AVX2 scan causes LLVM to insert `vzeroupper` on function return/call paths even when the scan is rarely entered.
   - Rejects inline `seq_scan` when `entry_freq_milli * entry_overhead_uops / 1000 <= CLEAN_UP (1)`. Outlined scans and loops without frequency data are unaffected; using `entry_freq_milli` keeps the check independent of LLVM's static trip-count guess.
4. **Per-function inline bloat cap (`arbiter._Round.crowds` / `_Round.settled`, `SCANS_MAX = COPIES_MAX = 1620`)**:
   - Bounds total `inline_bytes` across all winning `seq_scan` candidates in a `(function, hook)` (when `>= 2` scans win) to `1620` bytes, greedily keeping scans with highest `kernel_gain` (falling back to arbiter `score` when any frequency is unknown, with deterministic `header_block` tie-breaking).
   - Rejected scans are marked `margin_rejected` (`function_size`) and `loops()` is re-solved so displaced competitors or inner loops can win the freed slot.

### Fix 2 — Fail-loud planner error handling
**Files:** `tools/evis_cli/driver.py`, `tools/evis_opt/plan.py`

- **Per-planner isolation (`driver.PARTS`, `_apart`, `attempt`)**: Wraps every sub-planner inside `evis_opt.vec`, `evis_opt.seq`, and `evis_opt.hints` individually (verified against engine `candidates()` ASTs in tests). A bug in one sub-planner never silently empties its whole engine or masquerades as "0 candidates".
- **Mistake vs. intentional refusal (`refusals`, `worker_died`, `broke_down`, `Broken`)**: Distinguishes deliberate refusals (`Failed`, `Unavailable`, `PlanError`, `AdapterError`, ordinary `SystemExit`) from internal defects (`TypeError`, `AttributeError`, `ImportError`, etc., plus repeated worker crashes recorded in `pare_contract.census.CRASHES` and hard worker hangs matching `census.HARD`).
- **Default (`evis build` / `evis-cc`) behavior**: Keeps candidates proved by healthy sibling planners, emits a loud `[evis ERROR]` banner plus a single-line JSON `planner_error` record (`diagnostic`, `crate`, `planner`, `mistake`, `error`, `says`, `where`) on `stderr` (deduplicated per `(planner, error, where)`), writes `planner_errors.json` in the work directory, and persists `planner_errors` in `<artifact>.evis-lock.json`. `driver.say()` also emits the banner if called while handling an active internal exception so `evis-cc` cannot hide mistakes.
- **Strict / offline planning (`EVIS_STRICT=1` and `tools/evis_opt/plan.py` unconditionally)**: Re-raises the original exception (or `Broken` for crashed/hung workers) annotated with `.planner` and a note, prints the banner with traceback (`plan.py` adds `"There is no plan."`), writes no plan file, and exits non-zero.

### Fix 3 — Absorbing-zero evaluation in `Turn::eval` for byte `0x80`
**File:** `llvm-plugin/evis/evis_seq_lower.cpp`

- Added `Turn::staysZero(const Instruction &I, Operand Op)` handling absorbing-zero identities when the other operand is unknown/non-linear:
  - `And`, `Mul`: either operand constant `0` -> constant `0`.
  - `Shl`, `LShr`, `AShr`: LHS operand constant `0` -> constant `0`.
- Fixes varint-style loops (`v |= ((b & 127) as u64) << shift`) where byte `0x80` folds `b & 127` to `0`, which previously failed in `evis_seq_lower.cpp` with `"byte 128 changes a value that is not a counter"` despite the planner's sound proof.
- **Soundness audit**:
  - `widthOf` restricts `Turn::eval` to scalar integers `<= 128` bits (no vectors or pointers).
  - None of `And`/`Mul`/`Shl`/`LShr`/`AShr` can trap or trigger immediate UB in LLVM IR (division/remainder opcodes are intentionally excluded).
  - When the non-zero operand is `poison` or shift amount `>= W`, the source instruction evaluates to `poison`, and concrete `0` is a valid LLVM refinement (`0 ⊑ poison`, preserved through `freeze` and downstream uses).

---

## 2. Open-Corpus Impact Data (`train_cc` and Dev-84)

### `train_cc` callgrind measurements (`target/c5b/ccfn1.txt`, `target/c5b/enc2.txt`) and `keep` plan replay
- **`nanopb_wire`**:
  - Baseline (`6483c9c`): `127,139,621 -> 127,800,076` (`x0.9948`) due to two `seq_scan` regressions: `pb_check_proto3_default_value` (`+488,875` instrs, `n=1` zero scan) and `encode_basic_field` (`+171,580` instrs, inline AVX2 scan causing `27,630` `vzeroupper`s before `ret` + `16,000` before `call pb_encode_varint` while the AVX2 scan body ran `0` times).
  - After `narrow`: `127,139,621 -> 127,311,201` (`x0.9987`), eliminating the entire `+488,875` regression in `pb_check_proto3_default_value`.
  - After `off_the_way` (verified by replaying `target/c5b/keep` plans): rejects inline `seq_scan` on `encode_basic_field#43` (`entry_freq_milli ≈ 10` per 1,000 calls), allowing outlined `seq_subset_scan` (`outlined=True`) to take the loop without inserting `vzeroupper` on hot return paths.
- **`cjson_doc`**: drops 3 narrow `seq_scan`s (`n=15..33` in `parse_value` and `cJSON_ParseWithLengthOpts`), improving `9,436,563 -> 9,434,836` (`x1.1103 -> x1.1105`) while retaining `print_string_ptr.evis.parser_run` (`-1,220,258` instrs) and wide `cJSON_Minify` (`n=254`).
- **`stb_vorbis_audio`**: drops 5 `n=1` `seq_scan`s (`6 -> 1`), maintaining `x1.0030` (`inverse_mdct` vectorization intact).
- **`tre_regex` / `wren_vm`**: unchanged (`x1.0000` / `x0.9999`), dropping one narrow scan in `tre_compile`.

### Dev-84 cached-plan arbiter replay (`target/c5b/dry.py`)
Replaying the updated arbiter over all 1,724 cached decisions across Dev-84 (`train`, `val`, `val2` for both `count` and `wall64`):

| Transition | Count | Notes |
|---|---:|---|
| Unchanged | 1,602 | All wide-set winners preserved (`csv_core`, `http`, `json_rust`, `pulldown_cmark`, `hex`, `base32`, `adler2`, `roxmltree`, `urlencoding`) |
| `seq_scan`: `accepted -> margin_rejected` | 78 | Narrow sets `n=1..63` (`vbyte` `n=1`, `csv_core`/`simplecss`/`url_parse`/`toml` digits `n=8..22`, `libflate`/`jpeg_decoder`/`StaticHuffmanDataModel` `n=1`, `http`/`idna`/`simple_dns` `n=26..63`) |
| `seq_subset_scan`: `superseded -> margin_rejected` | 24 | Blocked from bypassing narrow `seq_scan` on the same loop |
| `seq_scan`: `accepted -> superseded` | 2 | `jpeg_decoder` `decode_internal#977` yields to higher-value hints once narrow companion scans drop |
| `seq_scan`: `superseded -> margin_rejected` | 2 | Narrow `n=1` scan in `ruzstd` `HuffmanTable::build_decoder` |
| `edge` / `version` hints: `inside_replaced_loop -> accepted` | 16 | 12 `edge` + 4 `version` hints unlocked after narrow `n=1` scans are rejected |

---

## 3. Build, Symbol, and Test Verification

All commands executed inside `/home/micah/work/pare-ood/wt-fix-c5b` with `RUSTUP_TOOLCHAIN=nightly-2026-08-15-x86_64-unknown-linux-gnu`, `/home/micah/envs/simd-bridge/bin/python3 -B`, wrapped in `tools/evis_slot.py --slots 2`.

| Check | Result | Details |
|---|---|---|
| `bash llvm-plugin/build_evis.sh --compile-only llvm-plugin/evis/evis_seq_lower.cpp` | **PASS** | 0 warnings under `-Wall -Wextra -Werror` (5.5 s) |
| `bash llvm-plugin/build_evis.sh` | **PASS** | Built `target/evis/libevis.so` |
| `nm -D --defined-only target/evis/libevis.so` | **PASS** | Single exported symbol: `00000000001e4130 W llvmGetPassPluginInfo` |
| `tools/test_evis_c5b_fixes.py -v` | **33 / 33 PASS** | `Narrow` (7), `Crowds` (8), `Loud` (12), `Byte128` (6, real `rustc` + `libevis.so` + guard-page `mprotect` checks); 2.5 s |
| `tools/test_evis_arbiter_cli.py -v` | **67 PASS, 2 SKIP** (69 run) | Includes `test_a_planner_that_breaks_down` and `idle_bytes` adapter check; 2 legacy `EndToEnd` tests skipped (unproved legacy x86 checkout); 8.7 s |
| `tools/test_evis_e2_adapters.py` | **51 / 51 PASS** | 2.0 s |
| `tools/test_evis_seq_plugin.py` | **44 / 44 PASS** | Full Engine B lowering, LTO, frozen-header, and `-Wall -Wextra -Werror` checks; 31.3 s |
| `tools/test_evis_subset_scan.py` | **43 / 43 PASS** | Includes ASan + UBSan sanitized `libevis.so` test; 30.4 s |

**Total across all 5 suites:** **240 tests run — 238 passed, 2 skipped, 0 failed, 0 errors.**
