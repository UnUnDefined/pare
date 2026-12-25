# Wave 3 Track 5: Planner Cache & `.rodata` Stripping Speedup Report

## Summary

Wave 3 Track 5 eliminates four independent bottlenecks that caused redundant SMT proving and worker starvation during `dev84.py` planning across `wall64` and `count` builds, while fixing the stale `test_evis_p11a_planner.py` mock target:

1. **Canonical `.rodata` stripping (`machine.strip_unreferenced_rodata`)** removes unreferenced module-level constants from per-block flat binaries and repacks referenced constants in canonical first-seen IP order at 32-byte alignment, eliminating false cache misses caused by unrelated `.rodata` offset shifts between `wall64` and `count`.
2. **Per-family AST code digests (`_context.family_sources` / `_context.code(family)`)** isolate planner cache keys to each family's verified import closure (`hints`: 59 files vs 135 total), preventing edits to vector or sequential planners from invalidating hints proofs.
3. **Compiled-block-bytes second-pass cache keys (`_context._block_key` / `Depends.of`)** replace raw `.ll` hashing with a digest over the post-stripping compiled x86-64 machine code and referenced IR entrance/page/done/unfrozen bodies for each function's turns, sharing cached verdicts across target-feature attributes whenever LLVM emits identical machine code while still distinguishing genuinely target-specific codegen (e.g., GFNI `vgf2p8affineqb` vs AVX2 `vpsrlw`+`vpand`).
4. **Shared worker rebalancing (`dev84.py`)** updates `PLANNING` weights to measured timings (`{"train": 550, "val2": 400, "val": 330}`) and guards the `[2, 2, 2] -> [3, 2, 1]` shift with `max(weights) >= 2 * min(weights)`, giving the three splits an even `[2, 2, 2]` worker split instead of starving `val` on 1 worker.
5. **`p11a` test fix (`test_evis_p11a_planner.py:206`)** updates `Remembered.test_one_way_that_broke` to patch `proofs.cuts.conclude` (matching commit `df677f6`).

---

## 1. Canonical `.rodata` Stripping (`tools/pare_opt_x86_ext/machine.py`)

### Root Cause
`one.ld` links `*(.text.%s) *(.rodata*)` into a flat binary starting at address `0`. Because every block pulls in the entire module's `.rodata`, unrelated constants from other functions shift RIP-relative displacements (`[3320h] -> [3380h]`) between `wall64` and `count`, changing both the machine-code bytes and the SMT query keys even when the block's instructions and loaded constants are bit-identical.

### Implementation & TCB Soundness Invariants
`strip_unreferenced_rodata(code: bytes) -> bytes` is implemented once in `tools/pare_opt_x86_ext/machine.py` and wired into `compiled()` in:
- `tools/pare_opt_x86_ext/machine.py` (also updated to link only `todo` blocks and publish atomically via `mkstemp` + `os.replace`)
- `tools/pare_opt_x86_ext/coldexit_proofs.py`
- `tools/pare_opt_x86_ext/reduce_proofs.py`
- `tools/pare_opt_x86_ext/walker_proofs.py` *(see Merge Glue below for the 1-line hook in `dynout_proofs.py`)*

The stripper enforces strict bit-exact preservation with conservative fallback to raw `code` on any unexpected pattern:
- **Reachable CFG walk from `ip = 0`:** Supports both straight-line blocks and acyclic branching DAGs (`coldexit` / `walker`). Falls back untouched on invalid instructions, calls, indirect jumps, tail-call jumps to `0`, out-of-range branch targets, overlapping instructions, or missing `RET`.
- **Read-only RIP-relative constant loads only:** Falls back untouched on RIP-relative `LEA` (where pointer value/arithmetic could matter), any RIP-relative write or read-modify-write, EIP-relative addressing, non-LEGACY/VEX encodings, displacement sizes other than 4 bytes, or targets outside `[code_end, len(code)]`.
- **Alignment soundness (`RegionEnv._check` invariant):** `RegionEnv` enforces alignment checks (`delta % align == 0`) for aligned SIMD loads (`MOVDQA`/`VMOVDQA`/`MOVAPS`/`VMOVAPS`/`MOVAPD`/`VMOVAPD` and legacy 16-byte SSE loads). Relocating a *misaligned* aligned load to a 32-byte-aligned slot would turn a failing proof into a passing one; therefore, if `target % req_align != 0`, `strip_unreferenced_rodata` immediately falls back to returning raw `code` untouched.
- **Canonical packing & self-verification:** Referenced `(target, mem_size)` slices are assigned 32-byte-aligned slots after `align32(code_end)` in canonical first-seen IP order (deduplicated by exact `(target, size)` range, with no wasted trailing padding after the final constant), `disp32` is patched in place, and a mandatory post-patch decode verifies that every reachable instruction opcode/mnemonic/operand structure and every loaded constant byte matches the original binary bit-for-bit before returning.

### Measured Impact on Real `train` (`wall64` vs `count`) Corpus Blocks
Across all 691 shared compiled blocks in the `train` split (`wall64` vs `count`):

| Subfamily | Shared Blocks | Raw Identical (`wall64 == count`) | Post-Strip Identical (`wall64 == count`) | Total Compiled Bytes (Raw → Stripped) |
|---|---:|---:|---:|---:|
| `vec` (`pare_ext_*`) | 278 | 237 / 278 (85.3%) | **261 / 278 (93.9%)** | 299,417 B → 142,473 B (**-52.4%**) |
| `vec/coldexit` (`pare_coldexit_*`) | 104 | 104 / 104 (100.0%) | **104 / 104 (100.0%)** | 18,688 B → 16,224 B (**-13.2%**) |
| `vec/walker` (`pare_walker_*`) | 309 | 241 / 309 (78.0%) | **299 / 309 (96.8%)** | 323,244 B → 48,305 B (**-85.1%**) |
| **Total (`train`)** | **691** | **582 / 691 (84.2%)** | **664 / 691 (96.1%)** | **641,349 B → 207,002 B (-67.7%)** |

82 previously-polluted blocks became bit-identical across flavours, leaving only the 27 blocks where LLVM genuinely emitted different target-specific instructions (e.g., GFNI `vgf2p8affineqb` on `wall64` vs AVX2 on `count`).

---

## 2. Per-Family Code Digest & Compiled-Block-Bytes Cache Key (`tools/evis_opt/_context.py`)

### Per-Family AST Dependency Closure
Previously, `_context.code()` hashed all 135 files in `_planning()` for every planner family. We added `_FAMILY_GRAPH`, `family_sources(family, root=None)`, and optional `family` support to `code(family=None)` (preserving zero-argument `code()` and `code.__wrapped__()` compatibility, plus a `_CODE` sentinel so test mocks of `_context.code` override all families):

| Family / Subfamily | Files Hashed (vs 135 total) |
|---|---:|
| `hints` | **59** |
| `clang_guard` | **60** |
| `parsers` | **82** |
| `subset_scan.jsonl` | **84** |
| `coldexit`, `reduce` | **87** |
| `vec` | **89** |
| `dynout` | **97** |
| `seq` | **100** |
| `walker` | **106** |

- Parent-package `__init__.py` files and `evis_accel` Rust/build sources are automatically included whenever a module under them is reachable.
- Unknown families fall back conservatively to full `_planning()`.
- A runtime-vs-static subprocess import audit in `tools/test_evis_w3_plan_speed.py` verifies `0` missing imported files across every family in `_FAMILY_GRAPH`.

### Compiled-Block-Bytes Second-Pass Cache Key
Previously, `Depends._rows()` hashed raw `blocks.read_bytes()` (the `.ll` file), which embeds target-feature attributes (`+gfni,+avxvnni,+vpclmulqdq` vs `-gfni,-avxvnni,-vpclmulqdq`) and caused 0% outer cache hits between `wall64` and `count` for compiled vector loops.

Now, for compiled subfamilies (`vec`, `reduce`, `coldexit`, `dynout`, `walker`):
- `Depends._rows()` records lightweight `blk_info` without invoking LLVM during `prints()`.
- `Depends.of(name)` lazily compiles each `(subfamily, blocks.ll)` bundle once per `PlanContext` and computes `_block_key(...)` over **only** the artifacts referenced by that function's `used` turns:
  - Post-stripping compiled x86-64 bytes for `name`, `fold`, `units`, and `slack`.
  - Extracted IR bodies (without target-feature headers) for `lanes`, `copy`, `enter`, `page`, `entrance`, `entrance_slack`, and `done`.
  - Parameter names + IR body lines (`_frozen_text_hash`) for `walker` blocks (matching the exact inputs read by `walker_proofs.unfrozen`).
- Any unknown subfamily, missing artifact, or compilation error falls back conservatively to the raw `.ll` SHA-256.

---

## 3. Worker Rebalancing (`tools/evis_bench/dev84.py`)

- Updated `PLANNING` from stale `{"val2": 630, "train": 465, "val": 465}` to measured weights `{"train": 550, "val2": 400, "val": 330}`.
- Guarded the `[2, 2, 2] -> [3, 2, 1]` shift in `shares()` with `len(set(weights)) > 1 and max(weights) >= 2 * min(weights)`:
  - Standard three-split weights `(550, 400, 330)` now receive an even **`[2, 2, 2]`** allocation (eliminating the 1-worker bottleneck on `val`), while genuinely skewed weights (`>= 2x`, e.g., `(800, 400, 400)` or `(400, 390, 130)`) still shift to `[3, 2, 1]`.

---

## 4. Verification & Test Results

### New & Updated Test Suites
- **`tools/test_evis_w3_plan_speed.py` (NEW): 17/17 PASSED** (5.7 s)
  - `RodataStripping`: canonicalization across unrelated `.rodata` padding, bit-exact decoded instruction & constant comparison, branching DAG compaction, conservative fallback on RIP-relative `LEA`, RIP-relative writes, calls/jumps to `0`, misaligned aligned-loads (`VMOVDQA`/`VMOVAPS`), and end-to-end **Bitwuzla+Z3 dual-solver proof equivalence** before vs after stripping (including full `smt_cache` hit on `/identities` between differently-padded stripped modules).
  - `PerFamilyCodeDigest`: `hints` isolation from `vec`/`seq`/`parsers`/`x86_ext` edits, invalidation on shared/hints edits, and live subprocess import coverage verification (`missing == []` for all 10 families).
  - `CompiledBlockBytesCacheKey`: identical compiled x86-64 bytes across different LLVM target attributes produce identical `Depends.of()` keys; genuinely different compiled machine code produces distinct keys; IR `enter`/`page`/`done` changes invalidate keys; `prints()` performs zero LLVM compilation; unknown families fall back to raw `.ll`.
  - `Dev84WorkerRebalancing`: `PLANNING` weights, `[2, 2, 2]` allocation for 3 splits on 6 workers, and `[3, 2, 1]` preservation under `>= 2x` skew.
- **`tools/test_evis_p11a_planner.py`: 28/28 PASSED** (45.6 s) — `Remembered.test_one_way_that_broke` fixed and passing.

### Existing Regression Suites
- `tools/test_evis_e2_adapters.py`: **51/51 PASSED**
- `tools/test_evis_p10a_hints_cache.py`: **17/17 PASSED**
- `tools/test_evis_dev84.py` (`EVIS_TEST_TIER=fast`): **55/55 PASSED** (1 full-tier skipped)
- `tools/test_evis_wg0b_dev84_speed.py` (`Planning Timer Seeds Plans Compilers Hygiene`): **28/28 PASSED**
- `tools/test_evis_infra5.py Flavours` (`EVIS_TEST_TIER=full`): **1/1 PASSED** — real `rustc` + `libevis.so` `wall64` (162.6 s) → `count` (**0.9 s**); `count` plan and `.proofs.json` **100% byte-identical** to empty-cache scratch run; `hex_encode` properly re-proved because LLVM emits GFNI `vgf2p8affineqb` on `wall64` vs AVX2 on `count`.
- `tools/test_evis_vec_coldexit.py`, `tools/test_evis_vec_reduce.py`, `tools/test_pare_opt_x86_ext.py`, `tools/test_evis_walker_proofs.py` (`EVIS_TEST_TIER=fast`): **180/181 non-skipped PASSED** (only failure is pre-existing Wave 2 strided walker gap test `test_evis_walker_proofs.py:1375`).
- `tools/test_evis_cache.py`, `test_evis_slot_and_cache_hardening.py`, `test_evis_loop_profile.py`, `test_evis_refusal_diagnostics.py`, `test_evis_summary_engine_wiring.py`, `test_evis_p12_hints_speed.py`: **180/182 non-skipped PASSED** (the 2 failures are pre-existing on unmodified files: `test_evis_cache.py:361` `SmtCache.links` and `test_evis_loop_profile.py:423` `evis-opt-bitbuf`).

### Real `dev84.py --only adler2,csv_core` Sanity & Speedup Check
- `dev84.py --only adler2,csv_core --steps survey,plan --plugin target/evis/libevis.so --workers 2`:
  - Total `plan` step (`wall64` + `count` with Track 5 cache): **73.15 s** (vs **615.84 s** with `EVIS_NO_PROOF_CACHE=1`).
  - Planning `count` directly after `wall64` (warm Track 5 cache): **0.48 s** vs **65.17 s** from a fresh empty cache (**135.8× faster**).
  - Accepted `count` plan verification: **16 entries**, `verify_plan == (True, [])`, **16,419 B vs 16,419 B**, **100% canonically identical** (`0` lines of diff) to empty-cache scratch planning (and **100% raw byte-identical** between `dev84` warm run and direct warm run).

---

## 5. Merge-Glue Action Items (Non-Owned Files)

Per track file-ownership rules, the following non-owned files were **not** modified on this branch and should be updated during Wave 3 merge glue:

1. **1-line `.rodata` stripping hook in `tools/pare_opt_x86_ext/dynout_proofs.py`** *(owned by Track 3)*:
   - Wrap the assembled bytes in `dynout_proofs.compiled()` (or `assembled()`): `machine.strip_unreferenced_rodata(code)` (note that `compact` units using RIP-relative `LEA` automatically fall back untouched, and `_context._block_key()` already hashes whatever `dynout_proofs.compiled()` returns).
2. **Update 3 stale hardcoded `[3, 2, 1]` / `val2`-max assertions in non-owned `dev84` tests:**
   - `tools/test_evis_p11b_pool.py:73-75` (`Shares.test_the_three_splits`): asserts `max(dev84.PLANNING) == "val2"` and `shares(3, 6, weights) == [3, 2, 1]` → update to `"train"` and `[2, 2, 2]`.
   - `tools/test_evis_p11b_pool.py:224` (`Plans.test_the_last_split_gets_all_workers`): asserts `{"val2": (3, 3, 3), "train": (2, 2, 2), "val": (1, 1, 1)}` → update to `{"train": (2, 2, 2), "val2": (2, 2, 2), "val": (2, 2, 2)}`.
   - `tools/test_evis_infra5.py:547` (`Order.test_the_timed_build_first`): asserts `[at[s, "wall64"][2] for s in order] == [3, 2, 1]` → update to `[2, 2, 2]`.
   - *(Note: `tools/test_evis_infra5.py:361` (`Flavours`) does **not** need changes — it already passes 100% because `hex_encode` genuinely emits GFNI on `wall64` and AVX2 on `count`.)*
