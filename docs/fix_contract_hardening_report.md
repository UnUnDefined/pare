# TCB Contract Verifier Hardening Report

Branch `feat/fix-contract-hardening`, based on `10ac373`. Local commit only (nothing pushed).
Scope strictly limited to `tools/pare_contract/*`, `tools/test_evis_contract_hardening.py`, and `docs/fix_contract_hardening_report.md` (`tools/test_evis_wave_f_soundness.py` remained unmodified and all 41/41 tests pass).

## Executive Summary

An adversarial audit and hardening pass over `tools/pare_contract/` uncovered and fixed **3 direct TCB soundness bugs** (`opaque`/`loopout` `freeze` undef-propagation, per-node nondeterminism for LLVM's `fmuladd`/`minnum`/`maxnum`, and `ConcreteMemory.find` silent truncation/64-bit wraparound), closed **fail-closed `RecursionError` handling & proof-cache poisoning** (`TOO_DEEP`), eliminated **exponential `O(2^n)` DAG traversals and Python stack overflows** across the term rewriter, prover, digest/level calculators, and discovery helpers, fixed **hash-seed nondeterminism** and **`@lru_cache`-on-method object retention**, and fixed **worker hang and file-descriptor/zombie leaks** in `census.py`.

Zero soundness checks were weakened; all `WD-01` `noundef`/poison invariants and IEEE-754 semantics were strictly preserved or tightened.

---

## Every TCB & Reliability Bug Fixed

### 1. TCB Soundness: `freeze` of `opaque` and `loopout` values (`verify.py`)
- **File & symbol**: `tools/pare_contract/verify.py` (`Region.no_value`, line 1135).
- **Bug at `10ac373`**: `noundef_gate.promised(self.c, j)` returns `None` (not `False`) for `"opaque"` and `"loopout"` leaves. `Region.no_value` only checked `n["op"] in IEEE or n["op"] == "undef"` and `promised(...) is False`, falling through to `gone[j] = None` ("never undef/poison"). Consequently, two separate `freeze` instructions over an unmodeled `opaque` value (e.g. an opaque call) or a `loopout` value were unsoundly treated as equal (`freeze(x) == freeze(x)`), even though each `freeze` of an `undef`/poison value picks an independent arbitrary value in LLVM.
- **Fix**: Treat `n["op"] in ("undef", "loopout")` and any `n["op"] == "opaque"` whose entry in `body.opaque` is not `"alloca"` (stack slot addresses are guaranteed non-undef/non-poison) as `gone[j] = b.const(1, 1)`. Every one of the 15 leaf ops in `schema.LEAVES` is now accounted for fail-closed.
- **Test**: `Open.test_two_freezes_of_a_value_nobody_explains` (fails on `10ac373`, passes now) and `Open.test_still_two_freezes`.

### 2. TCB Soundness: Per-Instruction Nondeterminism for `fmuladd`, `minnum`, `maxnum` (`float_laws.py`, `float_independent.py`)
- **Files & symbols**:
  - `tools/pare_contract/float_laws.py` (`OPEN`, `FEW`, `OnBitwuzla.may`, `OnZ3.left_open`, `OnBitwuzla.ieee`, `OnBitwuzla.extreme`, `OnZ3.extreme`, `OnZ3.rounded`)
  - `tools/pare_contract/float_independent.py` (`UNDECIDED`, `meaning`, `operation`, `picked`, `Turn.node`, `Formula.as_in_the_code`)
- **Bug at `10ac373`**: Both the primary dual-solver checker (`OnBitwuzla` + `OnZ3`) and the independent SMT-LIB2 translator (`float_independent.py`) represented LLVM's underspecified floating-point choices — whether `fmuladd` fuses to FMA or rounds twice, which signed zero `minnum`/`maxnum` picks on `(+0.0, -0.0)`, and whether `minnum`/`maxnum` propagates a signaling NaN — with a **single global uninterpreted function** shared across all instructions in a region. Two separate `fmuladd(x, y, z)` or `minnum(x, y)` nodes with the same operands were therefore unsoundly proved bit-identical (`FloatDeadGuard` on `one != two` was proved dead!).
- **Fix**: Give every contract node `j` with `op in OPEN` its own independent per-node uninterpreted function (`@j` in `float_laws.py`, `_j` in `float_independent.py`). Claim formulas (`FloatLaw`, `FloatIdentity`, `FloatEqual`) match the node's choice function when operands match syntactically (or semantically across the first `FEW = 8` nodes of the same `(op, width)`), while distinct contract nodes remain completely independent.
- **Tests**: `Rounding.test_two_fmuladds_need_not_agree`, `Rounding.test_two_minnums_need_not_agree` (both fail on `10ac373`, pass now), `Rounding.test_still_the_same_number`, `Rounding.test_still_decided`, `Rounding.test_still_a_formula_for_each`, `Rounding.test_still_neither_fma_nor_two_steps`, and full `test_pare_float_laws.py` (31/31).

### 3. TCB Soundness: `ConcreteMemory.find` Truncation & 64-bit Address Wrap (`verify.py`)
- **File & symbol**: `tools/pare_contract/verify.py` (`ConcreteMemory.find`, lines 2101–2104).
- **Bug at `10ac373`**:
  1. `self.data[at + i]` omitted `& mask(64)`, raising `KeyError` when a concrete `memchr`-style search wrapped across `2^64 - 1 -> 0`.
  2. When `most > self.LIMIT` (1 MiB) and the target byte was not in the first `LIMIT` bytes, `find` silently returned `(0, [], n)` ("not found") instead of refusing, fabricating a concrete result when the match lay beyond `LIMIT`.
- **Fix**: Mask `at + i & mask(64)` (consistent with `_bytes`/`_put`) and raise `Unsupported("length")` if `most > self.LIMIT` without a match.
- **Tests**: `Searches.test_a_search_in_a_long_text`, `Searches.test_a_search_across_the_end_of_memory`.

### 4. Fail-Closed `RecursionError` Handling & Anti-Cache-Poisoning (`verify.py`, `hacks.py`, `region.py`, `laws.py`)
- **Files & symbols**: `verify.py` (`TOO_DEEP`, `deep`, `on_its_own`, `check_self`, `check_here`, `_check_self`, `_check_twice`), `hacks.py` (`_gate`, `_decide`), `region.py` (`_checked`, `RegionContract.check`), `laws.py` (removed duplicate `deep`, imports `verify.deep`).
- **Bug at `10ac373`**: Deep contracts could raise unhandled `RecursionError` inside `check_self`, `on_its_own`, or `hacks.gate`, crashing worker processes and dropping sibling jobs. Furthermore, stack-depth failures depend on the caller's stack depth and must never be memoized or persisted to `proof_cache`.
- **Fix**:
  - Centralized `verify.deep()` raising Python's recursion limit to `max(old, 20000)` with guaranteed restoration in `finally`.
  - Caught `RecursionError` at `verify.on_its_own`, `verify._check_self`, and `hacks._gate`, always returning fail-closed `False` with `verify.TOO_DEEP`.
  - Prevented caching `TOO_DEEP` everywhere: skipped `_checks` in `verify.check_self`/`check_here`, passed `keep=lambda r: r.problems != [verify.TOO_DEEP]` to `proof_cache.answer` in `region._checked` (plus `_checked.cache_clear()` in `RegionContract.check`), and passed `keep=lambda p: verify.TOO_DEEP not in p.reason` to `proof_cache.answer` and guarded `cache.put` in `hacks._decide`.
- **Tests**: `Whole.test_too_deep_is_an_answer` (including active on-disk `PARE_CONTRACT_CACHE` non-persistence check), `Whole.test_too_deep_to_compare`.

### 5. Exponential `O(2^n)` DAG Blowup & Stack-Overflow Hardening (`terms.py`, `verify.py`, `laws.py`, `region.py`, `corpus.py`, `bits.py`, `branches.py`, `fingerprint.py`)
- **`terms.py`**:
  - Added iterative bottom-up `_from_below` and depth-switched `_down` (`NEST = 40`) for `Builder.ext` (`THROUGH`, `_cuts`) and `Builder.eq` (`_opens`, `_is`, memoized `self.same`), preventing `RecursionError` on 3,000-deep `or`/`and`/`ite`/`xor`/`lin`/`concat` chains.
  - Rewrote `Builder._both` iteratively via `_from_below` with `(x.id, y.id)` DAG memoization and a shared nested budget (`PAIRS = 1024`, tracked by `self.sums`/`self.room`); when exceeded, returns `None` and `_lin` keeps the un-distributed linear combination soundly.
- **`verify.py`**:
  - Added `taken`/`seen` DAG deduplication to `_literals`, `_alternatives`, and new `_all_of(goal)`.
  - Replaced recursive disjunction peeling in `_prove` with an iterative `while True` loop.
  - Made `linear(t)` in `_by_slices` and `value(t)` in `by_truth_table` iterative post-order traversals (no `RecursionError` on 1,800–3,000-deep checksums and circuits).
- **`laws.py`**: Added `seen` DAG deduplication to `Reader`'s `and`/`or` flattening and `Reader._flat`.
- **`region.py` & `corpus.py`**:
  - Implemented cycle-aware iterative DP `region.from_below` (keying on `(id(x), over & met(x))`) and routed `RegionContract.deep`, `Corpus.deep`, and `Corpus.level` through it — turning `O(2^n)` call-graph DAG traversal into linear time while preserving exact digests and levels on cyclic and self-recursive graphs.
  - Replaced `@functools.lru_cache(None)` on `Corpus.deep` and `Corpus.level` methods with per-instance `self.digests`/`self.levels` dicts so `Corpus` instances are garbage-collected promptly.
- **`bits.py`, `branches.py`, `fingerprint.py`**:
  - `bits.Steps._leaves`: iterative with `PARTS = 256` cap (returns `None` on exponential shared-sum DAGs).
  - `branches.aim`: shared `room = [ASIDE]` (`256`) budget across recursive calls.
  - `fingerprint.Turn._repairs`: iterative with `(n, truth)` `seen` set and extracted `_solved`.
- **Tests**: `Walks` (8 tests), `Searches` (3 DAG tests), `Whole` (4 end-to-end deep/shared tests), `Families` (3 digest/level tests including 150 random cyclic graphs), `Stable.test_no_cache_that_keeps_objects_alive`.

### 6. Hash-Seed Determinism & Worker Lifecycle Hygiene (`std_summaries.py`, `census.py`)
- **`std_summaries.py`**: Sorted unregistered memory-touch difference set (`sorted(touched[w] - allowed, key=str)`) for `PYTHONHASHSEED`-invariant diagnostics.
- **`census.py`**:
  - Added `Worker.gone(seconds)` (`GRACE = 10.0`) using `multiprocessing.connection.wait([sentinel], seconds)` plus bounded `exitcode` polling and `self.process.join()` once reaped — preventing indefinite hangs when a rogue worker closes its pipes and stays alive, while still releasing `multiprocessing`'s sentinel pipe fd.
  - Updated `in_processes` `finally:` to send `SIGKILL` to all remaining live workers and reap/close every worker via `w.kill()`, leaving zero zombie processes and zero leaked file descriptors on early iterator termination (`break`).
- **Tests**: `Workers.test_a_worker_that_hangs_up_and_stays`, `Workers.test_nothing_is_left_of_an_early_end`, `Stable.test_still_the_same_with_every_hash_seed`.

---

## Verification & Test Results

All test commands were executed strictly sequentially through `tools/evis_slot.py --slots 2` using `/home/micah/envs/simd-bridge/bin/python3 -B` and `RUSTUP_TOOLCHAIN=nightly-2026-08-15-x86_64-unknown-linux-gnu` after all final edits.

| Suite | Result | Counts | Duration |
|---|---|---|---|
| `tools/test_evis_contract_hardening.py` | **PASS** | **46 / 46** | 101.9 s |
| `tools/test_evis_wave_f_soundness.py` | **PASS** | **41 / 41** | 2.4 s |
| `tools/test_pare_soundness_wd.py` | **PASS** | **44 / 44** | 41.3 s |
| `tools/test_evis_h1_soundness.py` | **PASS** | **18 / 18** | 3.5 s |
| `tools/test_evis_tcb_h2a_soundness.py` | **PASS** | **25 / 25** | 30.3 s |
| `tools/test_evis_tcb_layer1_soundness.py` | **PASS** | **19 / 19** | 5.6 s |
| `tools/test_pare_contract.py --fast --workers 1` | **PASS** | **89 / 89** active (166 total, 77 skipped) | 351.4 s |
| `tools/test_pare_float_laws.py --workers 1` | **PASS** | **31 / 31** | 341.1 s |
| `tools/test_pare_independent_smt.py` | **PASS** | **15 / 15** | 24.5 s |
| `tools/test_pare_canonical_cache.py` | **PASS** | **40 / 40** | 31.1 s |
| `tools/test_pare_contract_cpp_ext.py` (`Vectors`, `Blocks`, `Undefined`, `Floats`, `System`, `Unchanged`) | **PASS** | **48 / 48** | 15.3 s |
| **Total active contract & TCB soundness tests** | **PASS** | **416 / 416** | — |

### Negative-Control Verification Against Baseline `10ac373`
Spot-checked the newly added/updated hardening tests directly against unmodified `10ac373` (`target/t12/base`):
- `Walks.test_a_deep_checksum`: **FAILS on `10ac373`** (`RecursionError` in `linear(t)`), **PASSES here** (with real Bitwuzla+Z3 slice queries).
- `Whole.test_too_deep_is_an_answer`: **FAILS on `10ac373`** (unhandled `RecursionError` + cache check), **PASSES here**.
- `Open.test_two_freezes_of_a_value_nobody_explains`: **FAILS on `10ac373`** (unsoundly proves `freeze(opaque) == freeze(opaque)` and misses `loopout`), **PASSES here**.
- `Rounding.test_two_fmuladds_need_not_agree`: **FAILS on `10ac373`** (unsoundly proves twin `fmuladd`s equal), **PASSES here**.
- `Rounding.test_two_minnums_need_not_agree`: **FAILS on `10ac373`** (unsoundly proves twin `minnum`/`maxnum`s equal), **PASSES here**.

---

## Notes & Follow-Up Observations

1. **Pre-existing `test_pare_std_summaries.py` failure (unchanged from `10ac373`)**: Running `tools/test_pare_std_summaries.py` yields 11/13 pass and 2 failures on `<std::path::Components as Iterator>::next` (`Unsupported('an undefined value reaches memory')` when concrete execution evaluates `freeze(smax(load[noundef=False], ...))`). Verified directly against baseline `10ac373` (`target/t12/base`), which produces the exact same error. `Region.no_value` was intentionally not weakened to paper over this.
2. **Out-of-scope DAG memoization in `tools/pare_alive2/noundef_gate.py`**: Baseline probes noted that `_safe_phis` / `ok_node` in `tools/pare_alive2/noundef_gate.py` can traverse shared DAG subexpressions exponentially on deeply shared phi chains (>20 levels). Left untouched because `tools/pare_alive2/*` is outside this branch's owned file set; recommended as a small follow-up memoization patch.
3. **`test_pare_contract_cpp_ext.py::RealCrates`**: Skipped because it rebuilds 5 full Cargo crates to test `llvm-plugin/pare_contract.cpp`, which was not modified on this branch; all 6 unit/system test classes (48/48) passed.
