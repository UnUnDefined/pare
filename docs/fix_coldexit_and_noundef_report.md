# ColdExit C++ Fuzz Hardening & `noundef_gate` Iterative DAG Memoization Report

- **Branch**: `feat/fix-coldexit-and-noundef` (based on `d738878`)
- **Worktree**: `/home/micah/work/pare-ood/wt-fix-coldexit-and-noundef`
- **Strictly Owned Files Modified**:
  - `llvm-plugin/evis/evis_vec_coldexit.cpp`
  - `tools/pare_alive2/noundef_gate.py`
  - `tools/test_evis_cpp_fuzz_hardening.py`
  - `docs/fix_coldexit_and_noundef_report.md`
- **Note on `tools/test_evis_soundness_wd.py`**: No file named `tools/test_evis_soundness_wd.py` exists in the repository; the WD soundness suite is `tools/test_pare_soundness_wd.py`, which loads `noundef_gate.Rules` directly via `load_tests()`. Adding the new adversarial DAG/cycle/deep-chain tests to `noundef_gate.Rules` inside owned `tools/pare_alive2/noundef_gate.py` executes them automatically in both `tools/pare_alive2/noundef_gate.py` and `tools/test_pare_soundness_wd.py` (raising it from 44 to 48 tests) without modifying any unowned file or introducing duplicate test files.
- **Unowned / Blind Files Untouched**: All headers, all other C++ files (`evis_seq_parsers.cpp`, etc.), all other `tools/*.py` files, and all blind benchmarks (`val3*`, `val4*`, `sealed_test*`, `tools/pare_bench`) are completely untouched.

---

## 1. Hardening `llvm-plugin/evis/evis_vec_coldexit.cpp` (11 Fixes)

Mirrored the `a9cce20` hardening patterns from `evis_vec_symbolic.cpp` and `evis_vec_walker.cpp` across every cloned hazard in `evis_vec_coldexit.cpp`:

1. **Boolean DAG Exponential Hang (`Walker::known` & `Walker::require`)**:
   - Added `DenseMap<N, N> KnownMemo` with an `O(1)` fast path when `Known.empty()`, invalidated on `Known[X] = Is` in `require()` and cleared in `run()`.
   - Added `SmallDenseSet<std::pair<N, unsigned>, 8> Seen` revisit guard overload in `require()` (`#include "llvm/ADT/DenseSet.h"`).
   - **Impact**: `conditions_again` dropped from `>5s` (`2^45` hang) to **0.02s Release / 0.15s ASan**; `lattice_again` dropped from `>5s` (`2^45` hang) to **0.05s Release / 0.45s ASan** (raw) and **0.32s Release / 0.95s ASan** (O3).
2. **Signed `int64_t` Overflow UB & `-O2` Loop UB (`Walker::farOffset`, `readCell`, `writeCell`, `read`, `write`, `run`, `Summary::place`, `Summary::among`)**:
   - Added `Walker::farOffset(int64_t)` (`|Off| > 2^56`) and rejected far offsets in `readCell()`, `writeCell()` (now returning `bool`, propagated in `write()`), and `Summary::place()`.
   - Replaced signed loop bounds in `readCell()` with `unsigned K = 0; K < Bytes`, cast `int64_t(C.Bytes)` / `int64_t(Bytes)` in `readCell()`, `writeCell()`, and `Summary::reads()`.
   - Replaced signed subtraction/addition with wrap-safe unsigned arithmetic in `Walker::read()` (`uint64_t(W.Off) - uint64_t(Off)`), `Walker::write()` (`int64_t(uint64_t(Off) + I)`), `Walker::run()` Pointers-vs-Numbers overlap check (`uint64_t(X.Off) - uint64_t(Y.Off) < Y.Bytes || uint64_t(Y.Off) - uint64_t(X.Off) < X.Bytes`), and `Summary::among()` (`uint64_t(*D) + X->W / 8 <= Y->W / 8`).
   - **Impact**: `ends_again` (full `INT64_MIN`/`INT64_MAX`) now passes in **0.03–0.06s Release / 0.15–0.24s ASan** with zero UBSan findings.
3. **Scalable Vector Load Assertion (`Summary::Summary`)**:
   - Checked `TS.isFixed()` before calling `TS.getFixedValue()` when populating `Sizes` for `LoadInst` (protects against scalable vector loads in dead/untaken blocks inside coldexit loops).
4. **Pointer / Type / GEP / PHI Precondition Guards**:
   - `Walker::outer`: sized `APInt Off` with `DL.getIndexTypeSizeInBits(V->getType())` and widened/truncated via `Off.sextOrTrunc(64)`.
   - `Walker::gep`: added `!G->getType()->isPointerTy()` before `G->collectOffset(...)` (blocks scalar-pointer vector-index GEP assertions).
   - `Walker::arrive`: skipped `undef` incoming values on unsupported-type inner PHIs (`bits(P.getType()) == 0`) and refused non-undef unsupported-type PHIs instead of constructing bogus 1-bit `Op::Sym`.
   - `Summary::readable`: added defensive `!X.T[0].first->V ||` null guard prior to `->getType()->isPointerTy()`.

### Promoted & Added Fuzz Regressions (`tools/test_evis_cpp_fuzz_hardening.py`)
- Promoted **`conditions_again`**, **`lattice_again`**, and **`ends_again`** out of `ELSEWHERE` into full passing end-to-end `@case` tests (leaving only unowned `bytes_again` for `evis_seq_parsers.cpp` in `ELSEWHERE`).
- Added **`coldexit_hardening`** directly exercising direct-store coldexit loops with scalable vector dead loads, scalar-pointer vector-index GEPs, unsupported-type `undef` inner PHIs, `INT64_MAX`/`INT64_MIN` pointer-vs-number overlap, and far fixed-cell accesses (passes in **0.01–0.02s Release / 0.08–0.14s ASan**).

---

## 2. Iterative Memoization & Cycle-Safe Fixed Point in `tools/pare_alive2/noundef_gate.py`

### Bugs Fixed
1. **`_safe_phis` / `ok_node` Exponential Blowup & `RecursionError`**:
   - Previously, `ok_node(idx, path)` recursed over `n["a"]` and `livein["def"]` passing `next_path = path | {idx}` with no memoization, causing `O(2^depth)` hangs on shared diamonds (>20 levels) and Python `RecursionError` on deep linear chains.
   - Replaced with iterative explicit-stack 3-state DFS `_ok_node(c, root, safe_phis, memo)` using `visiting` (active stack) + `memo` (`True`/`False`). Because every internal node is a pure conjunction over its operands/def-link, a node is safe iff its entire reachable subgraph (stopping at `phi` leaves) is acyclic and locally safe; any frame on `stack` when a cycle or unsafe node is encountered can reach that cycle or unsafe node from any entry path, so unwinding `stack` with `memo[f_idx] = False` and caching `memo[idx] = True` only on complete child success is exact and never over-approximates a cycle as safe.
   - Split `_safe_phis(c)` into two `O(V + E)` phases:
     - **Phase 1**: Static validation of `fmf`, pre-loop `init` (evaluated against `base_safe = {i | ph.noundef}`, closing ungrounded `init = phi` self-cycles without `noundef`), and local/acyclic `next` (evaluated against `all_phis`).
     - **Phase 2**: Exact greatest fixed point via `O(V + E)` reverse-dependency BFS from dropped phis (`rev`, `phi_users`, `next_users`).
2. **`_promised_leaf` Unmemoized Recursion on `livein` `def` Chains**:
   - Previously, `_promised_leaf(c, i)` called `_promised_leaf(c, k)` recursively without memoization or cycle detection over `cone(c, [e["def"]])`, causing `2^N` blowup on `livein` diamonds and `RecursionError` on deep or cyclic `livein` defs.
   - Routed `livein` `def` resolution through iterative `_ok_node(c, i, base_safe, ok_memo)`, making it `O(V + E)` and cycle-safe.
3. **Avoided Redundant `_safe_phis` Recomputations**:
   - Added optional `safe_phis` and `ok_memo` parameters to `promised()` and reused them lazily per call inside `unmarked_freezes()`, `looked_at_twice()`, and `lets_through()`.

### New Adversarial Soundness & Speed Tests (`noundef_gate.Rules`, also executed by `test_pare_soundness_wd.py`)
- `test_safe_phis_deep_diamond_dag` (**6.22 ms**): 60-level shared diamond in both `init` and `next` (noundef-rooted safe, non-noundef-rooted unsafe, `add nuw`-poisoned unsafe).
- `test_safe_phis_deep_linear_chain_no_recursion_error` (**2.92 ms**): 1,500-deep linear chain in both `init` and `next` (no `RecursionError`, exact safe/unsafe soundness).
- `test_safe_phis_cycles_soundness` (**1.02 ms**): self-init cyclic phi without `noundef` (unsafe) vs with `noundef=True` (safe), mutual 2-phi cycle with/without `noundef` init, node-level cycle reachable through shared diamonds & safe siblings (unsafe), 500-phi reverse dependency chain (unsafe, `<0.5s`), 60-level `livein` `def` diamond, and cyclic `livein` `def` (`L0 -> L1 -> L0`, unsafe, no `RecursionError`).
- `test_safe_phis_matches_reference_oracle_on_random_graphs` (**6.26 ms**): 200 random cyclic/DAG contracts cross-checked against a naive recursive reference oracle (100% agreement).

---

## 3. Build, Symbol Export & Test Verification

All builds and tests were run sequentially behind `/home/micah/envs/simd-bridge/bin/python3 -B tools/evis_slot.py --slots 2` with `RUSTUP_TOOLCHAIN=nightly-2026-08-15`:

- **Release build (`llvm-plugin/build_evis.sh`)**: Compiled with `-Wall -Wextra -Werror` — **0 warnings** (`7.2s`).
  - `nm -D --defined-only target/evis/libevis.so`:
    ```
    00000000001f7af0 W llvmGetPassPluginInfo
    ```
    Confirmed **ONLY `llvmGetPassPluginInfo`** is exported.
- **ASan + UBSan build (`SANITIZE=1 llvm-plugin/build_evis.sh`)**: Compiled with `-Wall -Wextra -Werror` — **0 warnings** (`14.4s`).

| Verification Suite | Result | Duration | Notes |
|---|---:|---:|---|
| `tools/test_evis_cpp_fuzz_hardening.py` | **54 / 54 OK** | 26.37s | `conditions_again`, `lattice_again`, `ends_again` promoted + `coldexit_hardening` added (Release 2 MB stack + ASan+UBSan) |
| `tools/pare_alive2/noundef_gate.py` | **14 / 14 OK** | 0.25s | 4 new adversarial DAG/linear/cycle/oracle tests (`1–6 ms` each) |
| `tools/test_pare_soundness_wd.py` | **48 / 48 OK** | 60.98s | Runs full WD soundness + Alive2 + Refine + all 14 `noundef_gate.Rules` tests |
| `tools/test_evis_contract_hardening.py` | **46 / 46 OK** | 121.63s | Full TCB contract hardening suite |
| `tools/test_evis_vec_coldexit.py` | **76 / 76 OK** | 69.75s | Includes 312 coldexit proofs, Runs4/8/16/32, Mutants, Rust, `Sanitized.test_the_plugin`, `SeveralLoops.test_the_plugin_with_asan` |
| `tools/test_evis_h1_ir_parity.py` | **8 / 8 OK** | 15.33s | Zero parity/digest drift across 83 lowered coldexit loops & 593 survey loops |
| `tools/test_evis_tcb_h2b.py` | **21 / 21 OK** | 26.10s | Includes `Phis.test_a_promise_on_a_phi` (`_safe_phis`) |
| `tools/test_evis_blackboard_wiring.py` | **45 / 45 OK** | 156.87s | Corpus-wide `noundef_gate._safe_phis` & `_promised_leaf` parity with `blackboard.py` |
| `tools/test_evis_plugin_core.py` | **64 / 64 OK** | 29.52s | Includes `-Wall -Wextra -Werror` & `test_one_symbol_goes_out` |
| `llvm-stress` fuzz sweep (`seeds 1..50`, Release + ASan+UBSan) | **50 / 50 seeds (100 / 100 runs) OK** | 1.70s | `EVIS_SURVEY_ENGINES=all`, `x86-64-v3`, 0 crashes / assertions / UBSan |
| **Total** | **362 / 362 unit tests (+ 14 standalone `noundef_gate` overlap) + 50 / 50 fuzz seeds** | | **0 failures, 0 warnings, 0 ASan/UBSan errors** |
