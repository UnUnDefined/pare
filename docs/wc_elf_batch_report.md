# Wall-Clock Track 3: In-Process ELF64 `.o` Extractor & Batched Block Compilation

## Summary

Eliminated per-function `ld -T one.ld` + `objcopy -O binary` OS subprocess spawns (up to 600+ spawns per crate) and redundant IR-only function compilation across all six vectorization subfamilies (`vec`, `reduce`, `coldexit`, `dynout`, `walker`, `fission`) by introducing a self-contained pure-Python x86-64 ELF64 `.o` object reader, `R_X86_64_PC32` `.rodata*` relocator, canonical constant packer, and safe IR pruner in [`tools/pare_opt_x86_ext/elf_extract.py`](../tools/pare_opt_x86_ext/elf_extract.py).

- **100.000% bit-exact output:** `0 / 3,047` byte mismatches across 50 largest unique Dev-84 (`train`/`val`/`val2`) `.ll` bundles and `0` mismatches across all 6 subfamilies (non-PIC and PIC), preserving 100% warm-cache compatibility for `smt_cache`, `proofs.remembered`, and `_context.Depends.of`.
- **98.95% of `ld` + `objcopy` subprocesses eliminated:** `6,094 -> 64` spawns across the 3,047-function Dev-84 audit (the remaining 32 functions / 64 spawns are PIC `LEA` lookup-table compaction units that transparently take the sound fallback path).
- **2.35x full-module speedup** (`18.77s -> 7.99s` across 50 large Dev-84 bundles; up to **4.08x** on `reduce` and **2.96x** on `walker`).
- **4.48x–9.35x planner-subset speedup** when `compiled(path, names=subset)` requests a filtered subset of candidate blocks (`walker`: **9.35x**, `coldexit`: **8.14x**, `vec`: **4.48x**).

---

## Phase 1: Profiling Breakdown (Pre-Change)

Profiling the reference pipeline (`opt -passes=default<O3>` -> `llc -O3 -function-sections -filetype=obj` -> per-function `ld` + `objcopy` + `strip_unreferenced_rodata`) on real Dev-84 `.ll` bundles showed that `ld` + `objcopy` dominated wall-clock time:

| Bundle | Functions | PIC | Total | `opt` | `llc` | `ld` | `objcopy` | `strip` | `ld + objcopy` Share |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `val/walker` | 425 | yes | 953.1 ms | 70.0 ms | 77.6 ms | 517.0 ms | 268.7 ms | 19.7 ms | **82.4%** |
| `val/reduce` | 24 | no | 57.1 ms | 5.4 ms | 7.5 ms | 27.1 ms | 15.8 ms | 1.2 ms | **75.1%** |
| `val2/coldexit` | 136 | no | 400.4 ms | 65.2 ms | 73.7 ms | 163.7 ms | 88.6 ms | 9.2 ms | **63.0%** |
| `val2/vec` | 180 | no | 788.9 ms | 166.2 ms | 263.9 ms | 217.9 ms | 116.9 ms | 23.9 ms | **42.4%** |

In addition, auditing all 638 unique Dev-84 `.ll` files revealed that **22%–70%** of `define` functions in those modules are IR-only entrance/page/done helpers (`pare_walker_done_*`, `pare_walker_enter_*`, `pare_coldexit_enter_*`, `pare_enter_*`) that are never compiled to machine code yet were still being passed through `opt -O3` and `llc -O3`.

A relocation census of 4,235 real compiled functions across 75 Dev-84 `.ll` files showed that **100%** of relocations in compiled blocks are `R_X86_64_PC32` targeting `.rodata` or `.rodata.cst{4,8,16,32}`.

---

## Phase 2: Architecture & Soundness Guarantees

### 1. In-Process ELF64 `.o` Extractor (`Elf64Object`)
After a single `opt` + `llc -O3 [-relocation-model=pic] -function-sections -filetype=obj` invocation produces `k.o`:
1. `Elf64Object.from_bytes()` parses ELF64 headers, section table, `.symtab`/`.strtab`, `.text.<fn>` sections, and `.rela.*`/`.rel.*` indices once using only Python's `struct` module (zero external dependencies).
2. `extract_function(fn_name)` verifies:
   - Unique `SHT_PROGBITS | SHF_ALLOC` `.text.<fn_name>` section with symbol `fn_name` at `st_value == 0`.
   - Every relocation in `.rela.text.<fn_name>` is `R_X86_64_PC32` (`type == 2`), targets a read-only `SHT_PROGBITS | SHF_ALLOC` `.rodata*` section (not `SHF_WRITE`, not itself relocated by `.rela.rodata*`), and references a `STT_NOTYPE`/`STT_OBJECT`/`STT_SECTION` symbol.
   - Exact control-flow walk from IP `0` mirroring `machine.strip_unreferenced_rodata` (no calls, indirect/out-of-range branches, traps, or overlapping instructions; requires `RETURN`).
   - Exact 1-to-1 bijection between `.rela.text.<fn_name>` relocations and pure-read RIP-relative memory operands (`VEX`/`LEGACY`, non-`LEA`, non-VSIB, size in `{1,2,4,8,16,32}`, exact alignment checks matching `SUBALIGN(32)` and `SHF_MERGE`).
   - Exact x86-64 PC-relative offset computation: `ro_off = st_value + r_addend + (ins.next_ip - disp_pos)` (handling both `r_addend = -4` and instructions with trailing immediates such as `vcmpps` where `r_addend = -5`, as well as non-zero intra-section offsets).
   - Canonical packing of deduplicated constants at 32-byte alignment after `align32(code_end)` in first-seen IP order, patching `disp32` in place, followed by post-patch `iced_x86` decode self-verification.
3. **Conservative Soundness Fallback:** On any violation (external call `R_X86_64_PLT32`, GOT reloc, `.data` write, jump table `.rela.rodata`, RIP-relative `LEA` lookup table such as `pare_dynout_compact_*` / `pare_walker_compact_*`, alignment violation, or malformed ELF), `extract_function()` returns `None` and `compile_ll_to_blocks()` falls back transparently to the exact reference `ld -T one.ld` + `objcopy -O binary` + `strip_unreferenced_rodata` path.

### 2. Safe Non-Target IR Pruning (`prune_ir_for_names`)
When `EVIS_ELF_PRUNE_IR=1` (default), `prune_ir_for_names()` drops unreferenced `define @other(...) { ... }` blocks not in `todo` before `opt` + `llc`. It conservatively skips pruning if any kept chunk references a dropped function, if any target function references a module-level global (e.g., `@evis.compact.*` / `@evis.partition.*` tables), or if IR syntax is unexpected. If any function still falls back after pruning, the full `.ll` is recompiled for the fallback function so raw `.rodata*` remains 100% bit-identical to the unpruned reference path (`prune_recompiles = 0` across all Dev-84 benchmarks).

### 3. Environment Toggles & Subfamily Wiring
- `EVIS_ELF_EXTRACT=1` (default ON) vs `0` (forces reference `ld` + `objcopy` path).
- `EVIS_ELF_PRUNE_IR=1` (default ON) vs `0` (disables IR pruning).
- Wired cleanly into all six owned `compiled()` / `assembled()` entry points:
  - `tools/pare_opt_x86_ext/machine.py::compiled`
  - `tools/pare_opt_x86_ext/coldexit_proofs.py::compiled`
  - `tools/pare_opt_x86_ext/reduce_proofs.py::compiled`
  - `tools/pare_opt_x86_ext/dynout_proofs.py::assembled` & `compiled` (PIC; already had `strip_unreferenced_rodata`)
  - `tools/pare_opt_x86_ext/walker_proofs.py::compiled` (PIC; also removed redundant double `strip_unreferenced_rodata` pass)
  - `tools/pare_opt_x86_ext/fission_proofs.py::compiled`
- All six entry points also avoid re-reading freshly compiled files back from disk and include `elf_extract.cache_salt()` in the on-disk block cache path so `EVIS_ELF_EXTRACT=0` vs `1` never cross-contaminate cache entries while returned machine-code bytes remain 100% identical.

---

## Phase 3: Verification & Benchmarks

### 1. Real Dev-84 Full-Module `compiled(path)` Benchmark (`EVIS_ELF_EXTRACT=0` vs `1`)
Top 10 largest unique `.ll` files per subfamily across `train`/`val`/`val2` (50 files, **3,047 functions**):

| Subfamily | Files | Functions | Ref (`=0`) | Ref `ld/obj` | Fast (`=1`) | Fast `ld/obj` | Speedup | Byte Mismatches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `coldexit` | 10 | 372 | 2,211.8 ms | 744 | 836.3 ms | 0 | **2.64x** | **0** |
| `dynout` | 10 | 93 | 457.8 ms | 186 | 231.8 ms | 32 | **1.98x** | **0** |
| `reduce` | 10 | 160 | 660.6 ms | 320 | 161.8 ms | 0 | **4.08x** | **0** |
| `vec` | 10 | 1,238 | 8,639.0 ms | 2,476 | 4,461.3 ms | 0 | **1.94x** | **0** |
| `walker` | 10 | 1,184 | 6,796.1 ms | 2,368 | 2,298.4 ms | 32 | **2.96x** | **0** |
| **Total** | **50** | **3,047** | **18,765.3 ms** | **6,094** | **7,989.6 ms** | **64** | **2.35x** | **0** |

### 2. Real Dev-84 Planner-Subset `compiled(path, names=20%_subset)` Benchmark
Top 5 largest `.ll` files per subfamily requesting a 20% subset (realistic planner call pattern after turn filtering):

| Subfamily | Files | Subset Fns | Ref (`=0`) | Fast (`=1`) | Speedup | Byte Mismatches |
|---|---:|---:|---:|---:|---:|---:|
| `vec` | 5 | 140 | 3,156.1 ms | 704.0 ms | **4.48x** | **0** |
| `coldexit` | 5 | 45 | 1,065.4 ms | 130.9 ms | **8.14x** | **0** |
| `walker` | 5 | 126 | 1,318.0 ms | 140.9 ms | **9.35x** | **0** |

### 3. Test Suite Results
All tests executed under `tools/evis_slot.py --slots 2`:

| Test Suite | Passed | Failed | Notes |
|---|---:|---:|---|
| `tools/test_evis_wc_elf_batch.py` (NEW) | **15** | 0 | All 6 subfamilies, PIC/non-PIC, multi-const `.rodata.cst{4,8,16,32}`, `r_addend=-5`, synthetic ELF64 & real IR fallbacks, dual-solver `unsat`, 100-fn AVX2 speed check |
| `tools/test_evis_w3_plan_speed.py` | **17** | 0 | `.rodata` stripping, AST import closure (`elf_extract.py` tracked), cache key equivalence, dual-solver proof equivalence |
| `tools/test_evis_vec_cuts.py` | **50** | 0 | Full cut/block/float/fast solver suite |
| `tools/test_evis_w4_fission.Corner` | **4** | 0 | Fission `vpmulhrsw` corner proofs & CPU check (plugin-building suites in `test_evis_w4_fission`/`test_evis_w4_semantic_partition` are gated on pre-existing `build_evis.sh` header-list check outside this track's file ownership) |
| **Total** | **86** | **0** | **0 regressions** |
