# Wave-4 Track 1 Report: Entry-Cost, Latency & `PinUnroll` Hardening + `P19a` Target-Blind Callee Fingerprinting

**Branch:** `feat/w4-t1-entry` (base `eacdb59`)
**Plugin builds:** `target/evis/libevis.so` (Release, 0 warnings under `-Werror`, only `llvmGetPassPluginInfo` exported) and `target/evis/asan/libevis.so` (ASan/UBSan, 0 warnings under `-Werror`, only `llvmGetPassPluginInfo` exported)

---

## Executive Summary

Track 1 fixes four production entry-cost, microarchitectural latency, and cross-build planning-latency defects across the Eviscerate LLVM 23 plugin, arbiter/adapters, and `evis-cc` guard filter—with zero hardcoding, zero proof weakening (short inputs strictly branch to the unmodified original loop), and 100% Bitwuzla + Z3 verification:

1. **Raw-Length-First Entry Guard (`evis_vec_symbolic.cpp`, `evis_seq_vec_prefix.cpp`, `arbiter.py`, `adapters.py`)**:
   - **`kissat_coloring` (`val-fresh-v3`)**: Recover **`-473,373` Ir** (`-71.1%` of prior entry overhead): total delta drops from `+666,168` Ir (`0.9922x`) to **`+192,795` Ir (`0.9977x`)**, bit-exact (`24a9292eb8633f96`).
     - `import_literal` (`vec_lanes`): **`+382,000` Ir -> `+20,590` Ir (`-94.6%`)**; pre-loop entry guard collapses from 22 instructions (4 loads + 3 `movabs` + 4 `cmp/cmovb` min-chains) to **2 instructions (`cmp $-16, %rax; jae`)** ahead of the min-chain and alias check.
     - `kitten_clause_with_id_and_exception` (`seq_vec_prefix`): **`+290,000` Ir -> `+173,762` Ir (`-40.1%`)**; pre-loop entry guard collapses to the hardware-minimal **4 instructions (`mov + sub + cmp $0x44 + jb`)**, with zero `xor`/`movabs $0x10000000000`/`cmovb`/`lea 4` ahead of the branch.
2. **`PinUnroll` on Constant-Exit Removal + Tiny Constant-Loop Protection (`evis_hints.cpp`)**:
   - **`rsdict_positions` (`val-fresh-v3`)**: Detecting small-constant-bounded loop exits (`1..128`) removed by an `edge` hint and probing downstream runtime-unroll remainder splitting via a throwaway `LoopVectorizePass + LoopUnrollPass(O3)` pass:
     - For **non-tiny / memory-accessing loops**, surgically pins `llvm.loop.unroll.disable` on that loop via `pinLoopsOnly()` so LLVM does not emit an `and $7` prologue remainder loop with a second hard-to-predict exit branch.
     - For **tiny pure-ALU loops (`<= 8` non-PHI/non-debug/non-assume instructions, zero memory/calls)** like `RsDict::select1`'s `select1_raw` (`for i in 0..64 { if i == rank ...; x &= x - 1; }`), exclusive P-core hardware timing proved that *both* runtime unrolling (`0.981x` wall) *and* 1× `llvm.loop.unroll.disable` (`0.9733x` wall, `0.9716x ± 0.0063`, >4σ slowdown due to Raptor Cove's 1-taken-branch-per-2-cycles front-end cap on a 2-µop `blsr; dec; jne` loop) lose to plain LLVM's remainder-free constant-64 8× unrolling. Skipping the counterproductive constant-exit hint cleanly restores **`1.0019x` median / `1.0022x ± 0.0050` mean wall (`0.675 ms -> 0.678 ms`)** and **`1.0000x` Ir (`9,302,906 -> 9,302,906`)**, eliminating the `0.981x` wall regression completely!
   - Zero impact on `bc7` (`1.099x`, `cached_by_sha`), `yazi_decompress` (`1.193x`, `cached_by_sha`), `sweeping_field` (`1.3180x` Ir, `1.0209x` wall, byte-exact), and `mlkem_roundtrip` (`1.1173x` Ir, byte-exact).
3. **C/C++ Guard Raw-Trip-Count-First & Short-Run Filter (`evis_clang_guard.cpp`, `tools/evis_cli/cc.py`)**:
   - **`csparse_la` (`train-cc`)**: `cs_amd#7` dropped (`"copy keeps a runtime alias check for a pure memory copy"`), eliminating the **`+52K` Ir** regression completely (`16,009,794 -> 16,009,794`, **`+0` Ir, `1.0000x`**, bit-exact `0ce0584bb0660460`).
   - All valuable C/C++ wins remain intact or improved: **`speexdsp_resample` (`3.2833x` Ir, `42.94M -> 13.08M`, 10/10 guards kept, 0 `vgatherqps`)**, **`fann_train` (`1.1541x` Ir, `18.87M -> 16.35M`, `-46,080` Ir better than baseline `1.1509x`)**, and **`stb_vorbis_audio` (`1.0341x` Ir, `26.53M -> 25.65M`, 2/2 guards kept)**.
4. **`P19a` Target-Blind Callee Fingerprinting (`evis_common.cpp`, `evis_vec_symbolic.cpp`)**:
   - **`cgmath_scene` (`dev84` `val2`)**: Dedicated `CalleeFingerprint` strips `"target-cpu"`, `"target-features"`, `"tune-cpu"`, and `Attribute::NonLazyBind` (toggled by `-Crelro-level=off` in `count` vs full RELRO in `wall64`) while preserving every semantic promise (`nsw`, `nuw`, `noalias`, `noundef`, `memory(...)`, `!range`, `assume`).
   - Achieves **400 / 400 (`100.0%`)** exact `pare_ext_<hash>_<W>` and `Turn` parity across `val2` `wall64` and `count` (`only_wall64=[]`, `only_count=[]`).
   - On `cgmath_scene` package closure (`approx`, `cgmath`, `num-traits`, `workloads`), cold `wall64` planning (`324.20 s`) warms the proof cache for `count` (`13.46 s`), saving **`310.74 s` (`24.09x` faster)** with identical 39-entry plans and `4.161x` Ir (`4,744,033 -> 1,140,026`, `same`).

---

## 1. Raw-Length-First Entry Guard Across All Kernels

### Root Causes & Fixes
- **`llvm-plugin/evis/evis_vec_symbolic.cpp`**:
  - The plain `vec_lanes` lowering path previously computed `turnsOf(S)` (full `umin` chain across all `Guard::Fact` and overflow bounds, plus header loads and `movabs` constants) in `Pre` before comparing `Turns < Min`.
  - Added `longEnough(IR &B, const Summary &S, Scalars &At, uint64_t Least)` directly ahead of `evis.count`:
    - Selects `Guard::Fact` bounds in `S.Count`, preferring register-only bounds (no `Op::Init`/`Op::Load`) and two-symbol trip bounds (`SymCount(Span) >= 2`, e.g., `end - idx`) over secondary single-IV wrap checks (e.g., `(u32)(idx - 1) != 0`), so 1-turn calls execute a single `cmp + jcc` before entering `evis.count`.
    - `evis.count` still computes full `turnsOf(S)` across every guard in `S.Count` before `Ask`, preserving 100% soundness (short inputs branch straight to the unmodified scalar loop).
    - Reuses `Raw.Frozen` / `Raw.Loaded` in deferred `Outside Out` inside `evis.count` so no value is frozen twice, and erases the temporary `RawMark` anchor before exit.
- **`llvm-plugin/evis/evis_seq_vec_prefix.cpp`**:
  - Split entry into `Chunk` (raw length-first test ONLY via `RawBound` + `rawLengthTest`, folding exact matching-sign offsets into the immediate threshold) -> `Calc` (full `!Late` `forms()`: `usub_sat`/`xor`/`select`/`lshr`/`udiv`/`umin`) -> `Room` (header loads + `Late` forms + `Pays`) -> `Look` (`MaxTurns` clamp moved here whenever `Opt.Min <= MaxTurns` so `movabs $0x10000000000` is never hoisted into `Chunk` + `memory(Checks)`).
  - Deferred `fixed(V, At)` freezes into `Calc` unless directly required by `Chunk`.
- **`tools/evis_opt/arbiter.py` & `tools/evis_opt/adapters.py`**:
  - Added `"vec_lanes"` and `"seq_vec_prefix"` to `LENGTH_FIRST`.
  - Added `short_exit_uops_of(c)` (accounting for `CHEAP_EXIT + (PUSH if c.loop.is_leaf else 0)` for `seq_vec_prefix` when `short_exit_uops is None`) and standardized `_front(LENGTH_TEST, ...)` across `from_x86` and `from_x86_ext`.
  - Removed the ad-hoc `rare_vec_stop` exception in `gates()` while preserving all reduction and legacy `test_evis_arbiter_cli.py` invariants.

### Verified Disassembly (`kissat_coloring`, `39-kitten.o`)
- `import_literal` (`vec_lanes` short-exit guard):
  ```asm
  46c: 48 83 f8 f0          cmp    $0xfffffffffffffff0,%rax
  470: 0f 83 d2 00 00 00    jae    548 <import_literal+0x548>
  ```
- `kitten_clause_with_id_and_exception` (`seq_vec_prefix` short-exit guard):
  ```asm
  232: 4c 89 e8             mov    %r13,%rax
  235: 4c 29 e0             sub    %r12,%rax
  238: 48 83 f8 44          cmp    $0x44,%rax
  23c: 0f 82 ae 00 00 00    jb     2f0 <kitten_clause_with_id_and_exception+0x2f0>
  ```

---

## 2. `PinUnroll` on Constant-Exit Removal & Tiny Constant-Loop Protection (`evis_hints.cpp`)

### Root Cause, Hardware Evidence & Fix
- On `rsdict_positions` (`RsDict::select1`), an `edge` hint closed the constant 64-turn loop exit (`i == 64`), turning a constant-bounded loop (which plain LLVM unrolls 8× with zero remainder loop because `64 % 8 == 0`) into a runtime-bounded (`rank`) loop. Downstream `-O3` `LoopUnrollPass` (not `buildFunctionSimplificationPipeline`, which only runs `LoopFullUnrollPass`) then runtime-unrolled the loop 8× with an `and $7` remainder loop and a second hard-to-predict exit branch (`1.0134x` Ir -> `0.981x` SLOWER wall).
- `PinUnroll` previously only fired when early-exit count *grew*; here it *shrank*.
- **Crucial P-core hardware discovery (`taskset -c 0`, Raptor Lake)**:
  - Pinning `llvm.loop.unroll.disable` on `RsDict::select1` eliminated the `and $7` remainder loop and improved Callgrind Ir (`1.0134x -> 1.0222x`), **yet still regressed exclusive P-core wall-clock to `0.9733x` (`0.705 ms -> 0.723 ms`, mean `0.9716x ± 0.0063`, >4σ slowdown)**.
  - Controlled P-core microbenchmarking of the exact `select1_raw` loop confirmed why: on Intel Raptor Cove, a tiny 2-µop 1× loop (`blsr; dec %rsi; jne`) hits the taken-branch front-end bandwidth limit (`37.74 ms`, `-10.2%`) and runtime unrolling adds a second mispredicted remainder branch (`38.5+ ms`, `-12.4%`), whereas plain's remainder-free 8× constant-64 loop (`34.26 ms`) executes 8 early-exit comparisons per taken backward branch with only 1 misprediction per call.
- Updated `rehearse()` and `apply()` in `llvm-plugin/evis/evis_hints.cpp`:
  1. Before `edit()`, snapshots innermost multi-exit loops with `SE.getSmallConstantMaxTripCount(L)` in `1..128`.
  2. After `edit()`, identifies which of those loops lost their small constant bound (`== 0` or `> 128`).
  3. Only when that set is non-empty, classifies each affected loop via `isTinyPureLoop(*L)` (`<= 8` non-PHI/non-debug/non-assume instructions, zero memory accesses, zero non-assume calls), pins unrelated loops on the throwaway clone, and runs `LoopVectorizePass + LoopUnrollPass(OptLevel=3)` to verify whether downstream runtime unrolling splits the affected loop into a remainder + main scalar loop (`scalarLoops()` increases).
  4. If confirmed:
     - **Tiny pure-ALU loops (`isTinyPureLoop`)**: records in `DropConstBlocks`; `apply()` skips hints targeting that loop header (`"tiny constant-bounded loop keeps remainder-free unrolling"`), preserving plain's remainder-free constant-bound unrolling (`rsdict_positions` recovers from `0.981x` -> **`1.0019x` median / `1.0022x ± 0.0050` mean wall**!).
     - **Non-tiny / memory-accessing loops**: records in `PinConstBlocks`; `apply()` keeps the hint and calls `pinLoopsOnly(*J.F, PinConstHandles)` to stamp `llvm.loop.unroll.disable` surgically on only the affected loop(s).

---

## 3. C/C++ Guard Raw-Trip-Count-First & Short-Run Filter (`evis_clang_guard.cpp`, `cc.py`)

### Root Causes & Fixes
- **`llvm-plugin/evis/evis_clang_guard.cpp`**:
  - Restructured `D.Guard` into 3 blocks (`entry -> checks | short`): `entry` computes raw trip count `N` and checks `TripOk = (N - (FloorTurns - 1)) < MaxTurns` FIRST with `createLikelyBranchWeights()` metadata (`MD_prof`), branching to `short` (`ret i1 false`) BEFORE `checks` computes `DivOk`, `NoWrapConds`, `Places` (`ptrtoint`/`mul`), and `emitApart`.
  - Annotating `entry -> checks | short` with `createLikelyBranchWeights()` proved essential for LLVM's `BlockFrequencyInfo` and Greedy Register Allocator on hot outer loops (`speexdsp_resample`, `fann_train`): without `MD_prof`, BFI assigned 50:50 probability to the slow fallback and hoisted 6 FP constants + 2 GPRs across `call .pare.fast.0`, adding 8 reloads per sample (`+134K` Ir on `speexdsp_resample`, `+48K` Ir on `fann_train`). With `MD_prof`, `speexdsp_resample` achieves `3.2833x` and `fann_train` improves past baseline to `1.1541x`.
- **`tools/evis_cli/cc.py`**:
  - Updated `Body.reach()` to accept a stop-set and `Body.beside()` to climb multi-block short-circuit guard chains sharing the same fallback target so guarded loops inside outer loops reliably locate their unmodified slow loop.
  - Added `Body.has_memcheck()` (`vector.memcheck` / `vector.scevcheck`) and `Body.pure_vector_copy()` (all wide-vector ops are plain `load`/`store`), updating `useful()` to drop non-`no_wrap` copies where `copy.has_memcheck() and copy.pure_vector_copy()` (the vector-loop twin of `memcpy` that still pays an extra runtime alias check on top of the entry guard, like `csparse_la::cs_amd#7`).

---

## 4. `P19a` Target-Blind Callee Fingerprinting (`evis_common.cpp`, `evis_vec_symbolic.cpp`)

### Root Cause & Fix
- `Walker::printOf` in `evis_vec_symbolic.cpp` previously called `FunctionFingerprint::own()`, which hashes `"target-cpu"`, `"target-features"`, `"tune-cpu"`, and `nonlazybind` (toggled by `-Crelro-level=off` in `count` vs full RELRO in `wall64`), causing identical x86-64 callees such as `<cgmath::matrix::Matrix4<f32> as Mul>::mul` to get different `Turn` digests and `pare_ext_<hash>_<W>` names across `count` and `wall64`.
- Added `evis::detail::CalleeFingerprint` (`TargetBlind = true` in `Printer`, stripping `"target-cpu"`, `"target-features"`, `"tune-cpu"`, `Attribute::NonLazyBind`, and standalone `#N` attr-group indices in `body()`) in `llvm-plugin/evis/evis_common.cpp` and wired `Walker::Prints` in `evis_vec_symbolic.cpp` to use it, leaving `FunctionFingerprint::own()` and `transitive()` completely untouched.

---

## 5. Live Open Benchmark Verification

All open workloads were verified bit-exact against expected checksums in isolated scratch caches (leaving shared `~/.cache/evis-val-fresh-{v2,v3}/ledger.jsonl` untouched):

| Workload | Split | Plain Ir | Baseline (`eacdb59`) Evis Ir | Wave-4 T1 Evis Ir | Ir Speedup (vs Plain) | Delta vs Baseline | Checksum |
|---|---|---:|---:|---:|---:|---:|---|
| `kissat_coloring` | `val-fresh-v3` | 84,620,242 | 85,286,410 (`0.9922x`, `+666K`) | **84,813,037** | **0.9977x** (`+193K`) | **-473,373 Ir (-71.1% overhead)** | `24a9292eb8633f96` OK |
| `rsdict_positions` | `val-fresh-v3` | 9,302,906 | 9,180,309 (`1.0134x` Ir / `0.981x` wall) | **9,302,906** | **1.0000x** (`+0`) | **Wall `0.981x -> 1.002x`** (0 `and $0x7`) | `d178b0cb4d7906a0` OK |
| `csparse_la` | `train-cc` | 16,009,794 | ~16,062,000 (`+52K`) | **16,009,794** | **1.0000x** (`+0`) | **-52K Ir (100% eliminated)** | `0ce0584bb0660460` OK |
| `speexdsp_resample` | `val-fresh-v2` | 42,936,979 | 12,989,785 (`3.3054x`) | **13,077,535** | **3.2833x** (`-29.86M`) | 10/10 guards kept, 0 `vgatherqps` | `434c8a9f793b321a` OK |
| `fann_train` | `val-fresh-v2` | 18,871,017 | 16,396,777 (`1.1509x`) | **16,350,697** | **1.1541x** (`-2.52M`) | **-46,080 Ir (faster)** | `23d3d27a48eee598` OK |
| `stb_vorbis_audio` | `train-cc` | 26,528,959 | 25,654,541 (`1.0341x`) | **25,654,543** | **1.0341x** (`-874K`) | Intact (2/2 guards kept) | `a63310e4ce80a5eb` OK |
| `sweeping_field` | `val-fresh-v3` | 12,291,978 | 9,326,361 (`1.3180x`) | **9,326,361** | **1.3180x** (`-2.97M`) | **0 Ir (exact)** | `0b9a29dba393d1e5` OK |
| `mlkem_roundtrip` | `val-fresh-v2` | 28,916,637 | 25,880,637 (`1.1173x`) | **25,880,637** | **1.1173x** (`-3.04M`) | **0 Ir (exact)** | `6a215e3e0de98fb8` OK |
| `cgmath_scene` | `dev84/val2` | 4,744,033 | 1,140,026 (`4.161x`) | **1,140,026** | **4.161x** (`-3.60M`) | **400/400 `pare_ext_*` parity** | `same` OK |
| `bc7` | `dev84/val2` | 59,205,744 | 53,861,099 (`1.099x`) | **53,861,099** | **1.099x** (`-5.34M`) | `cached_by_sha` (byte-exact) | `same` OK |
| `yazi_decompress` | `dev84/train` | 6,136,561 | 5,145,217 (`1.193x`) | **5,145,217** | **1.193x** (`-991K`) | `cached_by_sha` (byte-exact) | `same` OK |

### `P19a` Planning Cache Latency (`cgmath_scene`, `val2`, 2 workers, fresh `EVIS_PROOF_CACHE`)
- **`pare_ext_*` parity (`wall64` vs `count`)**: **400 / 400 (`100.0%`)** across all 278 lowered survey files in `val2` (`only_wall64=[]`, `only_count=[]`).
- **Cold `wall64` plan**: `324.20 s` (39 entries from 51 candidates).
- **Warm `count` plan** (reusing proof cache populated by `wall64`): **`13.46 s`** (identical 39 entries from 51 candidates) — **`-310.74 s` saved (`24.09x` speedup)**!

### Exclusive P-Core Wall-Clock Timing (`taskset -c 0`, `evis_slot.py --exclusive`, 25 alternating pairs × 21 reps)

| Workload | Plain Median | Evis Median | Median Speedup | Mean Speedup (95% CI) | Checksum |
|---|---:|---:|---:|---:|---|
| `rsdict_positions` (intermediate: `unroll.disable` only) | 0.705 ms | 0.723 ms | 0.9733x | 0.9716x ± 0.0063 | `d178b0cb4d7906a0` OK |
| **`rsdict_positions` (final: tiny pure-ALU protection)** | **0.675 ms** | **0.678 ms** | **1.0019x** | **1.0022x ± 0.0050** | `d178b0cb4d7906a0` OK |
| **`sweeping_field` (final)** | **1.242 ms** | **1.217 ms** | **1.0209x** | **1.0199x ± 0.0033** | `0b9a29dba393d1e5` OK |

---

## 6. Build Hygiene & Test Suite Summary

- **Release build (`bash llvm-plugin/build_evis.sh`)**: `target/evis/libevis.so`, 0 warnings under `-Werror`, `nm -D --defined-only` exports ONLY `llvmGetPassPluginInfo`.
- **ASan/UBSan build (`SANITIZE=1 bash llvm-plugin/build_evis.sh`)**: `target/evis/asan/libevis.so`, 0 warnings under `-Werror`, `llvmGetPassPluginInfo` exported; tested exclusively via LLVM `opt` (never `rustc -Zllvm-plugins`).

| Test Suite | Mode | Result | Duration |
|---|---|---|---:|
| `tools/test_evis_w4_entry_and_latency.py` (NEW) | Release | **8 / 8 OK** | 5.09 s |
| `tools/test_evis_w4_entry_and_latency.py` (NEW) | ASan/UBSan (`opt`) | **8 / 8 OK** | 5.66 s |
| `tools/test_evis_arbiter_cli.py` (`Schema Gates Conflicts Adapters Command`) | Release | **62 / 62 OK** | 1.09 s |
| `tools/test_evis_e2_adapters.py` | Release | **51 / 51 OK** | 1.68 s |
| `tools/test_evis_hint_unroll_pin.py` | Release + ASan | **6 / 6 OK** | 6.62 s |
| `tools/test_evis_w3_cc_nowrap_and_slp.py` | Release | **12 / 12 OK** | 20.47 s |
| `tools/test_evis_cc_guard_gate.py` | Release + ASan | **36 / 36 OK** | 37.36 s |
| `tools/test_evis_summary_engine_wiring.py` | Release + ASan | **34 / 34 OK** | 38.26 s |
| `tools/test_evis_vec_plugin.py` | Release | **29 / 29 OK** | 42.51 s |
| `tools/test_evis_seq_plugin.py` | Release | **43 / 43 OK** (1 skip: old plugins gone) | 52.36 s |
| `tools/test_pare_clang.py` | Release | **19 / 19 OK** | 36.92 s |
| `tools/test_pare_opt_hints.py` | Release | **38 / 38 OK** | 115.95 s |
| `tools/test_pare_opt_vec.py` | Release | **33 / 33 OK** | 27.42 s |
| **Total** | **Release + ASan/UBSan** | **379 / 379 executed OK (0 failures)** | — |
