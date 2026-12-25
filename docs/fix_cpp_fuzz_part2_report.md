# C++ Fuzz & ASan/UBSan Part-2 Hardening Report (`libevis.so`)

- **Branch**: `feat/fix-cpp-fuzz-part2` (based on `38b71c0`)
- **Worktree**: `/home/micah/work/pare-ood/wt-fix-cpp-fuzz-part2`
- **Strictly Owned Files Modified**:
  - `llvm-plugin/evis/evis_vec_symbolic.cpp`
  - `llvm-plugin/evis/evis_vec_walker.cpp`
  - `llvm-plugin/evis/evis_vec_pixel.cpp`
  - `llvm-plugin/evis/evis_common.cpp`
  - `tools/test_evis_cpp_fuzz_hardening.py`
  - `docs/fix_cpp_fuzz_part2_report.md`
- **Frozen / Unowned Files Untouched**: All headers (`evis_common.h`, `evis_digests.h`, `evis_contract.h`, `evis_hints.h`, `evis_seq.h`, `evis_seq_kernels.inc`, `evis_vec.h`), `evis_vec_coldexit.cpp`, `evis_seq_parsers.cpp`, `evis_seq_byterun.*`, `evis_seq_lower.cpp`, and all other `tools/*.py` files are completely untouched.

---

## 1. Real C++ Bugs Fixed (27 Hardening Fixes across 4 Owned Files)

### A. `llvm-plugin/evis/evis_vec_symbolic.cpp` (8 Fixes)

1. **`Walker::guess` (`llvm-stress` seeds 20 & 88 crash — `APInt::operator==` assertion, lines 587–606)**:
   - **Bug**: `Walker::guess` accepted any pre-loop `StoreInst` whose `getTypeStoreSize` equaled `Bytes` without verifying that the stored `ConstantInt`'s bit width equaled `8 * Bytes` (e.g., `store i1 true` and `store i8 1` both have store size 1 byte, or `store i7` and `store i8`). Comparing `*First != C->getValue()` aborted on `Assertion 'BitWidth == RHS.BitWidth && "Comparison requires equal bit widths"' failed`, and a single `store i1` installed a 1-bit `S.Form` for an 8-bit slot. Additionally, `DL.getTypeStoreSize(...) != Bytes` asserted on scalable vector stores, and `APInt O(64, 0)` violated `stripAndAccumulateConstantOffsets` preconditions on non-default address-space pointers (e.g., `ptr addrspace(270)`).
   - **Fix**: Verified `Root->V && Root->V->getType()->isPointerTy()`, `DL.getTypeStoreSize(...) != TypeSize::getFixed(Bytes)`, `S->getPointerOperand()->getType() == Root->V->getType()`, sized `APInt O` with `DL.getIndexTypeSizeInBits(...)` with `O.getSignificantBits() <= 64`, and required `C->getBitWidth() == 8 * Bytes`.
   - **Regression Test**: `guess_mixed_widths` + 200-seed `llvm-stress` sweep (including seeds 20 & 88 on both Release and ASan+UBSan).

2. **`Walker::known`, `Walker::require`, `Walker::learn` — Exponential boolean DAG hangs (`conditions_again`, `lattice_again`, lines 390, 474–545, 1185, 1192, 1350)**:
   - **Bug**: Shared boolean DAGs (`and`/`or` 45 levels deep or 8-level lattices) caused `2^45` redundant recursive evaluations in `known()`, `require()`, and `learn()`.
   - **Fix**: Added `DenseMap<N, N> KnownMemo` with an `O(1)` fast path when `Known.empty() && Here.empty()`, invalidated whenever `Known`/`Here` changes (`run`, `require`, `learn`, `fork`), and added `SmallDenseSet<std::pair<N, unsigned>, 8> Seen` cycle/revisit guards in `require()` and `learn()`.

3. **`Walker::readCell`, `Walker::writeCell`, `Walker::read`, `Walker::write`, `Summary::place` — Signed `int64_t` overflow UB & `-O2` infinite loop (`ends_again`, lines 621–705, 1649)**:
   - **Bug**: `Off + int64_t(Bytes)` / `int64_t(I) + Off` overflowed `int64_t` on `INT64_MAX`/`INT64_MIN` offsets (`signed integer overflow: 1 + 9223372036854775807` and `0 - -9223372036854775808`), and under `-O2` signed loop-bound UB in `readCell`/`writeCell` turned `for (int64_t At = Off; At < Off + Bytes; ++At)` into an infinite loop.
   - **Fix**: Added `Walker::farOffset(int64_t)` (`|Off| > 2^56`), rejected far offsets in `readCell`, `writeCell` (returning `bool`, propagated in `write`), and `Summary::place`, iterated `unsigned K = 0; K < Bytes`, and used wrap-safe unsigned arithmetic (`uint64_t(W.Off) - uint64_t(Off)`, `int64_t(uint64_t(Off) + I)`).

4. **`Walker::outer` — Non-default address-space `APInt` bit width (lines 453–455)**:
   - **Fix**: Sized `APInt Off` using `DL.getIndexTypeSizeInBits(V->getType())` and converted via `Off.sextOrTrunc(64)`.

5. **`Walker::gep` — Scalar-pointer vector-index GEP assertion (line 747)**:
   - **Fix**: Added `!G->getType()->isPointerTy()` before `G->collectOffset(...)`.

6. **`Walker::arrive` — Bogus 1-bit `Op::Sym` for `undef` unsupported-type inner PHIs (lines 1206–1212)**:
   - **Fix**: Skipped creating `Op::Sym` when `bits(P.getType()) == 0` on `undef` PHI incoming values.

7. **`Walker::reduction` — Exponential `2^45` DAG hang in reduction detection (lines 1416–1426)**:
   - **Fix**: Added `SmallPtrSet<N, 16> Seen` and immediate bailout on `++Met > 1` or revisiting an `Open` node.

8. **`Summary::Summary` — Scalable vector `LoadInst` `getFixedValue()` assertion (lines 1624–1630)**:
   - **Fix**: Checked `TS.isFixed()` before calling `TS.getFixedValue()` when populating `Sizes` (for untaken/dead blocks containing scalable vector loads).

---

### B. `llvm-plugin/evis/evis_vec_walker.cpp` (8 Fixes; Shared Lines 50–125 Untouched)

9. **`Walker::peel` — Exponential `2^45` hang on select accumulator diamonds (`accumulators_again`, lines 1379–1435)**:
   - **Bug**: `acc = c ? acc + x : acc + y` chained 45 times caused `2^45` recursive calls in `peel()`.
   - **Fix**: Added per-call `DenseMap<N, std::optional<Part>> Memo` memoization. `accumulators_again` dropped from `>6s` timeout to **`0.01s` (Release raw) / `0.06s` (ASan raw)**.

10. **`Walker::moved` — Exponential `2^45` hang on select cursor diamonds (lines 1325–1356)**:
    - **Fix**: Memoized `Op::Select` subgraphs in `DenseMap<N, N> Memo`.

11. **`Walker::known`, `Walker::require`, `Walker::learn` — Exponential boolean DAG hangs (lines 223, 311–406, 1123, 1130, 1295)**:
    - **Fix**: Added `KnownMemo` (cleared on any `Known`/`Here` mutation) and `Seen` sets in `require()` and `learn()`.

12. **`Walker::readCell`, `Walker::writeCell`, `Walker::read`, `Walker::write`, `Walker::run`, `Reader::place`, `Reader::visit`, `Reader::written` — Signed `int64_t` overflow UB (`ends_again`, lines 465–557, 1582, 1638, 1768)**:
    - **Fix**: Added `farOffset(int64_t)` guards, `bool writeCell`, unsigned delta/addition in `read`/`write`, unsigned wrap-safe overlap test in `Pointers`/`Numbers`, and `uint64_t(*D) + X->W / 8 <= Y->W / 8` in `Reader::visit`.

13. **`Walker::outer` — Non-default address-space `APInt` bit width (lines 290–292)**:
    - **Fix**: Sized `APInt Off` with `DL.getIndexTypeSizeInBits(V->getType())` + `Off.sextOrTrunc(64)`.

14. **`Walker::gep` — Scalar-pointer vector-index GEP assertion (line 606)**:
    - **Fix**: Checked `!G->getType()->isPointerTy()` before `collectOffset`.

15. **`Walker::arrive` — Unsupported-type `undef` inner PHI guard (lines 1144–1150)**:
    - **Fix**: Skipped creating `Op::Sym` when `bits(P.getType()) == 0`.

16. **`Reader::read` — Scalable vector `LoadInst` `getFixedValue()` assertion in `P.Sizes` (lines 2052–2058)**:
    - **Fix**: Checked `TS.isFixed()` before `TS.getFixedValue()`.

---

### C. `llvm-plugin/evis/evis_vec_pixel.cpp` (9 Fixes)

17. **`Reader::read` & `Trial::get` — 2 MB thread stack overflow (`steps_again`, lines 1034–1245, 1433–1521)**:
    - **Bug**: Deep sequential expression chains (3000 steps) recursed on the C++ call stack in both `Reader::read` and `Trial::get`, crashing with `SIGSEGV` (`exit code -11`) on `rustc`'s 2 MB thread stack.
    - **Fix**: Rewrote both `Reader::read` and `Trial::get` to explicit heap stacks with `OnStack` cycle guards while preserving exact left-to-right evaluation and `Why` diagnostics. `steps_again` went from `SIGSEGV` to **`0.68s` O3 / `0.03s` raw (Release)** and **`0.90s` O3 / `0.16s` raw (ASan)**.

18. **`Walk::both` — Exponential `2^47` `Tests` vector explosion (`conditions_again`, lines 352–359)**:
    - **Bug**: Merging `B.Tests` into `R.Tests` without deduplication or cap caused exponential vector growth across diamond boolean conditions.
    - **Fix**: Deduplicated `Exit` entries and capped `R.Tests.size()` at `64`.

19. **`Form` / `Atom` / `Word` / `floorOf` / `clampOf` / `reduced` — `__int128` overflow, SIGFPE divide-by-zero, and formula tree blowup (lines 663–965, 1289–1385)**:
    - **Bug**: Chained `lshr` / `udiv` merged nested floors via `Inner->D * D` without checking overflow (wrapping `__int128` to `0` and crashing with SIGFPE); `Mul` multiplied large unsigned constants directly into `__int128`; uncached `Atom::span()` and unbounded `Atom::Text` / `Form::T` allowed exponential tree/string growth.
    - **Fix**: Added checked `safeAdd`/`safeSub`/`safeMul` (`kLim = 2^126`) with `Form::Bad` / `Atom::Bad` propagation, guarded nested floor merge with `Inner->D <= kHuge / D`, centered `Mul` constants into signed `[-2^(W-1), 2^(W-1)-1]`, cached `Atom::Bounds` (`O(1)` `span()`), and capped `Atom::Depth <= 32`, `Atom::Text.size() <= 8192`, and `Form::T.size() <= 64`.

20. **`Walk::load` & `Walk::store` — Scalable vector `getTypeStoreSize` assertion (lines 479–522)**:
    - **Fix**: Checked `widthOf(...)` before calling `DL.getTypeStoreSize(...)`.

21. **`Walk::inside` — Signed `int64_t` overflow on extreme alloca offsets (lines 465–466)**:
    - **Fix**: Verified `All->getFixedValue() <= uint64_t(INT64_MAX) && Size <= All->getFixedValue() && uint64_t(P.second) <= All->getFixedValue() - Size`.

22. **`Walk::get` & `Walk::gep` — Non-default address-space `APInt` width and vector GEP guard (lines 303–307, 368)**:
    - **Fix**: Sized `APInt Off` with `DL.getIndexTypeSizeInBits(V->getType())` + `sextOrTrunc(64)` and checked `G.getType()->isPointerTy()` in `Walk::gep`.

23. **`Reader::input` & `PixelLoop::formulas` — `C + J` offset overflow guard (lines 1248, 1746)**:
    - **Fix**: Rejected offsets with `C > INT64_MAX - 8 || C < INT64_MIN + 8`.

24. **`PixelLoop::guess` — Non-default address-space `APInt` width (lines 1564–1567)**:
    - **Fix**: Checked pointer type equality, sized `APInt Off` with `DL.getIndexTypeSizeInBits(...)`, and checked `Off.getSignificantBits() <= 64`.

25. **`PixelLoop::turn` — `i256` constant PHI entering `Pins` and bit-width mismatch (lines 1606, 1619, 1628, 1641–1650)**:
    - **Fix**: Rejected `!Out || Out == H`, `!widthOf(...) || widthOf(...) > 64`, and verified bit-width equality before comparing `APInt` values against `Pins`.

---

### D. `llvm-plugin/evis/evis_common.cpp` (2 Fixes — `calls_again`)

26. **Runtime-dispatched x86-64 SHA-NI + 4 KiB L1 staging buffer (`FastSha256`, lines 166–329)**:
    - **Bug**: `FunctionFingerprint::transitive` over a 6,000-function chain (`calls_again`) hashes ~1.28 GB total across 6,001 functions via unbuffered small `llvm::SHA256::update` calls.
    - **Fix**: Added `FastSha256` with a 4 KiB staging buffer and runtime-detected (`__builtin_cpu_supports("sha") && __builtin_cpu_supports("sse4.1")`) FIPS 180-4 SHA-NI compression (`sha256CompressNI` with register-immediate round constants, zero ASan global-table shadow overhead) and automatic fallback to `llvm::SHA256`.

27. **Module-wide sorted `TransitiveIndex` with iterative Tarjan SCC reachability bitsets & contiguous `FlatLines` coalescing (lines 749–1225)**:
    - **Bug**: Each `transitive(F)` call independently ran BFS over up to 6,000 functions, looked up `OwnCache` in `std::map` (`O(N^2 log N)`), sorted all reachable callee names (`O(N^2 log N)`), and performed 18 million scattered per-line string copies/hash updates.
    - **Fix**: For modules with `M.size() > 128` (and unique names), built a reusable per-thread `TransitiveIndex` (invalidated on `FunctionFingerprint` construction, and single-entry invalidated in `forget()` / `passing()`). When deep call graphs trigger (`Count >= 64`, bounded to `<= 32 MiB`), iterative Tarjan SCC computes exact 64-bit-word reachability bitsets and packs sorted `"\n<name> <digest>"` lines into one contiguous `FlatLines` buffer, coalescing contiguous 1-bit runs into bulk zero-copy SHA-256 updates.
    - **Exactness & Speed**: Verified 100% bit-for-bit identical SHA-256 digests against `HashSlow` across chains, diamonds, 2-cycles, 5-cycles, self-loops, and external declarations (`test_transitive_fingerprint_equivalence` + `test_evis_plugin_core.py Fingerprints`). `calls_again` dropped from `7.71s` Release / `>15s` ASan to **`1.23s` O3 / `1.12s` raw (Release)** and **`4.08s` O3 / `3.20s` raw (ASan)** — passing all 4 pipelines under the `5.0s` limit!

---

## 2. Build & Export Verification (`-Wall -Wextra -Werror`)

- **Release**: `llvm-plugin/build_evis.sh` -> `target/evis/libevis.so` (4.8M), **0 warnings**.
  - Export verification (`nm -D --defined-only target/evis/libevis.so`):
    ```
    00000000001f7520 W llvmGetPassPluginInfo
    ```
    Confirmed **ONLY `llvmGetPassPluginInfo`** is exported.
- **ASan + UBSan**: `SANITIZE=1 llvm-plugin/build_evis.sh` -> `target/evis/asan/libevis.so` (207M), **0 warnings**.

---

## 3. Verification Test Results (192 / 192 Passed + 200 / 200 `llvm-stress` Seeds)

All builds and tests were executed sequentially under `tools/evis_slot.py --slots 2` with `/home/micah/envs/simd-bridge/bin/python3 -B` and `RUSTUP_TOOLCHAIN=nightly-2026-08-15-x86_64-unknown-linux-gnu`:

| Test Suite | Result | Duration | Notes |
|---|---:|---:|---|
| `tools/test_evis_cpp_fuzz_hardening.py` | **50 / 50 OK** | 24.81s | Promoted `accumulators_again`, `steps_again`, `calls_again` + added `guess_mixed_widths`, `walker_cursor_and_reduction_diamonds`, `pixel_formula_extremes`, `test_symbolic_walker_and_pixel_hardening`, `test_transitive_fingerprint_equivalence` (Release 2 MB stack + ASan+UBSan) |
| `tools/test_evis_vec_walker.py` | **35 / 35 OK** | 103.23s | Includes `Sanitized.test_the_plugin`, `Shared.test_both_files_say_the_same`, `Proved.test_loops`, `Proved.test_rust`, `Times`, `Overlap`, `Blocks` |
| `tools/test_evis_vec_plugin.py` | **29 / 29 OK** | 84.35s | Includes `Pixel.*`, `Symbolic.test_every_width` (1,236,508 calls), `Symbolic.test_link` (1,213,121 calls), `Survey.*`, `Sources.*` |
| `tools/test_evis_vec_fmuladd.py` | **14 / 14 OK** | 27.97s | Full `fmuladd` survey, SMT proofs, and compiled-loop verification |
| `tools/test_evis_plugin_core.py` | **64 / 64 OK** | 29.02s | Includes `-Wall -Wextra -Werror`, `test_one_symbol_goes_out`, `Fingerprints.*`, `Contracts.*`, `Pipeline.*`, `Rustc.*` |
| `llvm-stress` fuzz sweep (`seeds 1..200`, `x86-64-v3`) | **200 / 200 OK** | 11.30s | Includes `seed=20` and `seed=88` on both Release and ASan+UBSan (`0` crashes, `0` assertions, `0` UBSan) |
| **Total** | **192 / 192 unit tests + 200 / 200 fuzz seeds** | | **0 failures, 0 warnings, 0 ASan/UBSan errors** |

---

## 4. Remaining Findings in Unowned Files (Not Modified Here)

Strict file ownership kept these files untouched; the 4 remaining full-pipeline cases stay in `ELSEWHERE` in `tools/test_evis_cpp_fuzz_hardening.py` (while the owned-file fixes for `conditions`, `lattice`, and `ends` are directly verified in `Hardening.test_symbolic_walker_and_pixel_hardening`):

1. **`llvm-plugin/evis/evis_vec_coldexit.cpp` (UNOWNED — cloned `Walker`/`Summary` logic from `evis_vec_symbolic.cpp`)**:
   - `evis_vec_coldexit.cpp:262` (`known`) & `:275` (`require`): Unmemoized `2^45` exponential hang on `conditions_again` and `lattice_again`.
   - `evis_vec_coldexit.cpp:360` (`readCell`), `:380` (`writeCell`), `:407` (`read`: `0 - INT64_MIN`), `:435` (`write`: `1 + INT64_MAX`): Signed `int64_t` overflow UB and `-O2` loop UB on `ends_again` and `pixel_alloca_far`.
   - `evis_vec_coldexit.cpp:971` (`Summary::Summary`): Unchecked `getFixedValue()` assertion on scalable vector `LoadInst` in untaken blocks (`guess_scalable`).
   - Recommendation: Apply the exact same memoization (`KnownMemo` + `Seen`), `farOffset` + unsigned offset arithmetic, and `TS.isFixed()` guards to `evis_vec_coldexit.cpp` in a follow-up patch.
2. **`llvm-plugin/evis/evis_seq_parsers.cpp` (UNOWNED — owned by a parallel sibling)**:
   - `evis_seq_parsers.cpp:501–549`: Quadratic/slow per-byte scan across 600 loads (`bytes_again`).
