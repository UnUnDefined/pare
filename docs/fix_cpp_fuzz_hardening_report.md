# C++ Fuzz & ASan/UBSan Hardening Report (`libevis.so`)

- **Branch**: `feat/fix-cpp-fuzz-hardening` (based on `6483c9c`)
- **Worktree**: `/home/micah/work/pare-ood/wt-fix-cpp-fuzz`
- **Strictly Owned Files Modified**:
  - 7 `llvm-plugin/evis/*.cpp` files: `evis_clang_guard.cpp`, `evis_contract.cpp`, `evis_seq_subset_scan.cpp`, `evis_seq_vec_prefix.cpp`, `evis_vec_dynout.cpp`, `evis_vec_ir.cpp`, `evis_vec_reduce.cpp`
  - 6 `llvm-plugin/src/*.cpp` files: `callgraph.cpp`, `control_flow.cpp`, `footprint.cpp`, `ir_lift.cpp`, `loops.cpp`, `terms.cpp`
  - New regression/fuzz harness: `tools/test_evis_cpp_fuzz_hardening.py`
  - Report: `docs/fix_cpp_fuzz_hardening_report.md`
- **Frozen / Unowned Files Untouched**: All headers (`*.h`) and `evis_seq_kernels.inc` are completely untouched.

---

## 1. Real C++ Bugs Fixed (27 Hardening Fixes across 13 Files)

### A. Soundness Bug (Miscompilation Risk)

1. **`llvm-plugin/evis/evis_clang_guard.cpp` — `Maker::contentOf` (lines 256–262)**:
   - **Bug**: The 100-instruction lookback loop checked `if (!Left--) break;` inside the inner reverse-instruction loop. When a block had more than 100 instructions, `Left` was post-decremented from `0` to `UINT_MAX` on `break`, making the outer loop condition `for (BasicBlock *B = At; B && Left; B = B->getSinglePredecessor())` remain true. The pass skipped the remaining instructions at the start of `At` (including intervening stores!) and continued scanning predecessor blocks, reusing a stale pre-store `%old` load as the cell's value.
   - **Fix**: Check `if (!Left) break;` before `--Left;`, stopping both the inner and outer loops cleanly when the 100-instruction budget is exhausted.
   - **Regression Test**: `Hardening.test_the_guard_reads_a_cell_again_behind_a_store` (`padding` in `{0, 50, 98, 99, 100, 101, 150, 300}`, `store` in `{False, True}` on both Release and ASan; previously failed for `padding >= 99, store=True`).

2. **`llvm-plugin/evis/evis_clang_guard.cpp` — `Maker::same` & `Maker::hulls` (lines 241–250, 448–453)**:
   - **Bug**: `same()` initialized `APInt A(64, 0), C(64, 0)` without checking that `X` and `Y` share the same pointer type / address space, and `hulls()` hardcoded 64-bit `APInt Off(64, 0)`. In `contentOf`, a prior load from a non-default address space (e.g., `ptr addrspace(270)` 32-bit pointers on x86-64, or `wasm32` 32-bit pointers) violated `Value::stripAndAccumulateConstantOffsets`'s index-bitwidth precondition and risked cross-address-space pointer comparison.
   - **Fix**: Reject mismatched or non-pointer types in `same()` and size offset `APInt`s with `DL.getIndexTypeSizeInBits(...)` in both `same()` and `hulls()`.
   - **Regression Test**: `other_address_spaces` (`@guard_as270`) and `other_targets` (`wasm32`).

### B. Crashes, Assertions & Stack Overflows (2 MB `rustc` Thread Stack)

3. **`llvm-plugin/evis/evis_seq_vec_prefix.cpp` — `Prefix::form` `Instruction::Shl` (line 363)**:
   - **Bug**: `if (auto *N = dyn_cast<ConstantInt>(I->getOperand(1)); N && N->getZExtValue() < 16)` called `APInt::getZExtValue()` on arbitrary-width integer constants (e.g., `shl i128 %w, 18446744073709551616`), aborting with `Assertion 'getActiveBits() <= 64 && "Too many bits for uint64_t"' failed`.
   - **Fix**: Check `N->getValue().ult(16)` before calling `N->getZExtValue()`.
   - **Regression Test**: `odd_integers` (`@wide_shift`).

4. **`llvm-plugin/evis/evis_contract.cpp` — `EvisContractPass` loop-order SCEV priming (lines 806–812)**:
   - **Bug**: Contracts extract loops in reverse preorder (`All.size() - 1` down to `0`) so children precede parents. In functions with hundreds of sequential loops (`many_loops_that_cannot_be_guarded`, 600 loops), asking `ScalarEvolution` about loop `N-1` first caused LLVM's `ScalarEvolution::computeBackedgeTakenCount` / `isBasicBlockEntryGuardedByCond` to recurse across all preceding loops (~6 KB/frame), overflowing `rustc`'s 2 MB stack with `SIGSEGV` (`exit code -11`).
   - **Fix**: When `All.size() > 64`, prime `SE.getBackedgeTakenCount(L)` in forward preorder (`All`) so each loop's predecessor counts are cached before reverse-order extraction begins.
   - **Verification**: `many_loops_that_cannot_be_guarded` (`release raw` 2 MB stack) went from `SIGSEGV` (`exit code -11`, 2.14s) to `0.90s ok`; `asan raw` went from timeout (`>5s`) to `2.55s ok`.

5. **`llvm-plugin/src/callgraph.cpp` — `CallGraphInfo::small` iterative worklist (lines 106–187)**:
   - **Bug**: `CallGraphInfo::small` recursed directly on the C++ call stack across direct call chains (`c0 -> c1 -> ... -> c4000`), risking stack overflow on `rustc`'s 2 MB thread stack.
   - **Fix**: Replaced recursion with an explicit heap `SmallVector<Callee *, 8> Work` stack. When an unvisited (`Callee::Open`) callee `Y` is encountered, `Y` is pushed onto `Work`, `X`'s scratch fields (`Own`, `Weight`, `Allocas`, `Panics`, `Order`, `Reached`, `Cold`, `Small = Open`) are cleanly reset, and `X` resumes once `Y` is resolved. (Safe against cycles because `judge()` rejects intra-SCC edges.)
   - **Regression Test**: `chain_of_calls` (700 calls on `O3`/`raw`, 4000 calls on `contracts`).

### C. Signed Integer Overflow Undefined Behavior (UBSan)

6. **`llvm-plugin/evis/evis_clang_guard.cpp` — `Maker::hulls` (lines 437, 451–453, 473, 570–571)**:
   - **Bug**: `int64_t End = Off + int64_t(D.Cells[I].Bytes)` overflowed `int64_t` (UBSan: `signed integer overflow: 9223372036854775807 + 8 cannot be represented in type 'long int'`) when a GEP offset was near `INT64_MAX`/`INT64_MIN`.
   - **Fix**: Reject cells with `Off.getSignificantBits() > 48` (returning `bool` from `hulls()` and propagating failure in `make()`), ensuring `Off + Bytes`, `X.Hi + 32`, and `H.Hi - H.Lo` cannot overflow `int64_t`.
   - **Regression Test**: `ends_of_the_numbers`.

7. **`llvm-plugin/evis/evis_vec_reduce.cpp` — `Walker::load` & `Walker::store` (lines 214, 237)**:
   - **Bug**: `if (*D < int64_t(X.Val->W / 8) && -*D < int64_t(W / 8))` negated `*D` directly, causing signed integer overflow UB when `*D == INT64_MIN`.
   - **Fix**: Rewrite `-*D < int64_t(W / 8)` as `*D > -int64_t(W / 8)` (and identically for `Val->W / 8`).
   - **Regression Test**: `ends_of_the_numbers`.

8. **`llvm-plugin/evis/evis_vec_dynout.cpp` — `Walker::meet`, `placed`, `PreparedDynOut::expand` (lines 368, 686, 882)**:
   - **Bug**: Three `INT64_MIN` negation/abs UB sites:
     - `meet`: `-D < int64_t(B)` overflowed on `D == INT64_MIN`.
     - `placed`: `std::abs(P.Off) <= 4096` overflowed on `P.Off == INT64_MIN`.
     - `expand`: `std::max(Down, -D)` overflowed on `D == INT64_MIN`.
   - **Fix**:
     - `meet`: `D > -int64_t(B)`.
     - `placed`: `P.Off >= -4096 && P.Off <= 4096`.
     - `expand`: `D < -64 ? 65 : -D` (trips the `> 64` rejection without negating `INT64_MIN`).
   - **Regression Test**: `ends_of_the_numbers`.

### D. Infinite Loops on Dead-Code Pointer Cycles

9. **`llvm-plugin/evis/evis_vec_dynout.cpp` (`freshRoom`, line 1464), `llvm-plugin/src/control_flow.cpp` (`ownSlot`, line 458; `panic`, line 518), `llvm-plugin/src/ir_lift.cpp` (`under`, lines 40–60; `stable`, line 71; `evalMemory`, line 610)**:
   - **Bug**: Valid LLVM IR in unreachable blocks may contain self-referential pointers (`%w = getelementptr inbounds i8, ptr %w, i64 1`) referenced by reachable PHIs. Passing `MaxLookup = 0` (meaning unlimited) to `getUnderlyingObject` / `getUnderlyingObjects` and looping unboundedly in `Extractor::under` caused infinite loops (`>10s` hang on `code_nobody_reaches`).
   - **Fix**: Bounded all `getUnderlyingObject` / `getUnderlyingObjects` calls with `4096` (`MaxUp = 4096`), bounded the `Seg` loop in `Extractor::under` to `MaxUp` steps, and bounded the outer inlined-argument stripping loop to `Round > MaxInline` while stopping immediately once `Ptr == Obj && getUnderlyingObject(Obj, 1) == Obj`.
   - **Regression Test**: `code_nobody_reaches`.

### E. Exponential & High-Degree Polynomial Hangs

10. **`llvm-plugin/evis/evis_vec_ir.cpp` — `LeanTerms::peel` (lines 844–891)**:
    - **Bug**: Repeated `acc = c ? acc + x : acc + y` chains created a DAG of `Op::Select` nodes with the accumulator in both arms (`2^45` traversal paths), hanging `accumulator_diamond`.
    - **Fix**: Memoized `Op::Select` nodes in `DenseMap<N, N> Chosen` per `peel()` call.

11. **`llvm-plugin/evis/evis_vec_reduce.cpp` — `Walker::require` (lines 129–154)** and **`llvm-plugin/evis/evis_vec_dynout.cpp` — `Walker::require` (lines 297–322)**:
    - **Bug**: Boolean condition DAGs sharing subexpressions across 45 levels caused `2^45` redundant recursive calls in `require(X, Is)`, hanging `condition_diamond`.
    - **Fix**: Memoized visited `(N, bool)` pairs in `SmallDenseSet<std::pair<N, unsigned>, 8> Seen` (returning `true` on revisit; any `false` aborts the entire call immediately).

12. **`llvm-plugin/evis/evis_vec_dynout.cpp` — `Walker::decides` (lines 245–262)**:
    - **Bug**: Unmemoized DFS over a 45-level shared expression DAG hung `cursor_diamond` in both `O3` and `raw`.
    - **Fix**: Added `SmallPtrSet<N, 16> Seen`; revisit returns `nullptr` because any non-null finding immediately returns up the stack.

13. **`llvm-plugin/evis/evis_seq_vec_prefix.cpp` — `Prefix::linear` (lines 236, 298–311)**:
    - **Bug**: `fibonacci_growth` (`x[k+1] = x[k] - x[k-1]`) caused `2^24` recursive evaluations in `linear(V, Depth)`.
    - **Fix**: Memoized `(Value *, unsigned Depth)` results in `DenseMap<std::pair<Value *, unsigned>, std::optional<Lin>> Known` (cleared at `Depth == 0` when `Steps` may have updated), preserving exact cutoff semantics.

14. **`llvm-plugin/evis/evis_seq_subset_scan.cpp` — `surveySubsetScan` & `readsAnything` (lines 605–613, 656–668)**:
    - **Bug**: Running the 256-byte symbolic `Probe` on every `i8` load dominating all latches caused quadratic/minute-long hangs on unrolled loops with 100+ byte loads (`many_bytes_in_a_turn`), even though any loop with `>= 2` non-constant-table loads dominating all latches is guaranteed to fail `Probe::load`.
    - **Fix**: Added `readsAnything(LoadInst, Loop)` (which returns `true` only when `entry()` is mathematically guaranteed to fail), pre-counted `Anything` across latch-dominating loads, skipped the loop immediately when `Anything >= 2`, and skipped constant-table loads when `Anything == 1`.

15. **`llvm-plugin/evis/evis_clang_guard.cpp` — `Maker::refused` pre-filter (lines 188–191, 226–238, 779–796)**:
    - **Bug**: `EvisClangGuardPass::run` constructed a full `CloneRehearsal` (cloning the entire function) for every innermost loop before checking cheap rejection predicates (`unwelcome`, no stores, non-cloneable, unwind). On functions with 600 non-guardable loops (`many_loops_that_cannot_be_guarded`), this caused quadratic function cloning.
    - **Fix**: Factored `Maker::refused(*L)` and cached it per innermost loop header before the loop, skipping rehearsal (while preserving exact `"this loop has been guarded before"` precedence via `!taken(N)`).

16. **`llvm-plugin/src/loops.cpp` — `Extractor::innerLoop` nested unroll work cap (lines 14–40)**:
    - **Bug**: Five nested 60-iteration loops (`nested_constant_turns`, `60^5 = 7.78e8` iterations) passed `T <= MaxInnerTrip` individually and whose folding terms never hit `MaxNodes`, hanging `inlineInner`.
    - **Fix**: Computed total nested instruction executions `Work` in preorder with `MaxNested = 65536`; innermost loops are unaffected (`Y->isInnermost() || Work <= MaxNested`), while exploding multi-level nests fall back cleanly to `callChild(Y)`.

17. **`llvm-plugin/src/loops.cpp` — `Extractor::linear` memoization (lines 285–404)**:
    - **Bug**: Fibonacci sum DAGs (`fibonacci_sums`, 60 levels) caused `2^60` paths in `Extractor::linear`.
    - **Fix**: Added depth-keyed memoization `DenseMap<std::pair<int, unsigned>, std::pair<bool, Linear>> Known`, activated lazily after `++Steps > 256` so typical small queries pay zero map overhead.

18. **`llvm-plugin/src/loops.cpp` — `Extractor::trip` exit-condition index (lines 738–759)**:
    - **Bug**: For each literal in `implied(Backedge)`, `trip()` linearly scanned all `Exits` and recomputed `conjuncts({Y.Cond})` (`O(|implied| * |Exits| * |conjuncts|)` -> `900^3` hang on `ladder_out`).
    - **Fix**: Lazily indexed `C -> &Y` once in `std::optional<DenseMap<int, const ExitEdge *>> Says` (preserving last-exit-wins semantics) and used `Says->lookup(Leave)`.

19. **`llvm-plugin/src/footprint.cpp` — `Extractor::advance` memoization (lines 241–287)**:
    - **Bug**: `ite` chains sharing subexpressions caused `2^16` redundant traversals in `advance(N, P, Most, Depth)`.
    - **Fix**: Memoized `(int M, unsigned Depth)` in `DenseMap<std::pair<int, unsigned>, std::pair<bool, APInt>> Known`.

20. **`llvm-plugin/src/control_flow.cpp` — `undefinedFrom` memoization (lines 478–489, 535–536)**:
    - **Bug**: Multi-layer switches with 60 cases jumping to two targets (`switches_to_nowhere`) caused `60^7` recursive calls in `undefinedFrom(B, Depth)`.
    - **Fix**: Memoized proven-true `(const BasicBlock *, unsigned Depth)` states in `SmallDenseSet<std::pair<const BasicBlock *, unsigned>, 8> Known`.

21. **`llvm-plugin/src/terms.cpp` — `Graph::lor` incremental pairwise reduction (lines 8–37)**:
    - **Bug**: On a join block with 1500 predecessors (`ladder_to_the_latch`), `Graph::lor` restarted its nested `(I, J)` scan from `I = 0` after every single merge (`O(N^3)`).
    - **Fix**: Maintained the prefix-settled invariant `[0, I)`: after merging `(I, J)`, only the newly modified element `L[I]` is rechecked against `K in [0, I)` in exact index order, reducing runtime to `O(N^2)` with identical merge order.

22. **`llvm-plugin/src/terms.cpp` — `Extractor::implied` memoization (lines 562–584)**:
    - **Bug**: Layered `and`-over-`or` lattices (`boolean_lattice`, 8 levels) caused `20^6` recursive evaluations of `implied(N, Depth)`.
    - **Fix**: Memoized `(int N, unsigned Depth)` results in `DenseMap<std::pair<int, unsigned>, SmallVector<int, 8>> Known`.

---

## 2. Build, Symbol Export & Behavioral Equivalence Verification

### Builds (`-Wall -Wextra -Werror`)
- **Release**: `bash llvm-plugin/build_evis.sh` -> `target/evis/libevis.so` (4.7M), 0 warnings.
  - Export verification (`nm -D --defined-only target/evis/libevis.so`):
    ```
    00000000001ec9a0 W llvmGetPassPluginInfo
    ```
    Confirmed ONLY `llvmGetPassPluginInfo` is exported.
- **ASan + UBSan**: `SANITIZE=1 bash llvm-plugin/build_evis.sh` -> `target/evis/asan/libevis.so` (205M), 0 warnings.

### Zero-Regression Corpus Equivalence (`target/fz/compare.py`)
- Compared full survey JSON, contracts, `evis_clang_guard` drafts, and output LLVM IR between base `6483c9c` and hardened `libevis.so` on real C/C++ and Rust modules (masking only the expected `kernels` digest):
  - `O3` pipeline: **38 / 38 modules identical** (651 files, 45.3 MB; 10.6s -> 10.0s).
  - `raw` (`lto-pre-link<O3>`) pipeline: **38 / 38 modules identical** (661 files, 70.2 MB).

---

## 3. Verification Test Results (296 / 296 Passed)

All builds and test runs were executed under `tools/evis_slot.py --slots 2` with `/home/micah/envs/simd-bridge/bin/python3 -B` and `RUSTUP_TOOLCHAIN=nightly-2026-08-15-x86_64-unknown-linux-gnu`:

| Test Suite | Result | Duration | Notes |
|---|---:|---:|---|
| `tools/test_evis_cpp_fuzz_hardening.py` | **42 / 42 OK** | 21.57s | Both Release (2 MB stack) and ASan+UBSan across `O3`, `raw`, `contracts`, `guard`; includes `wide_shift` (`shl i128`) and `guard_as270` (`addrspace(270)`) |
| `tools/test_evis_vec_ir_memo.py` | **2 / 2 OK** | 0.02s | 40-deep diamond DAG (0.014s) & empty-block inner cycle (0.008s) |
| `tools/test_evis_plugin_core.py` | **64 / 64 OK** | 38.71s | Includes `-Wall -Wextra -Werror`, `test_one_symbol_goes_out`, contracts, plans, LTO, `vec_prefix`, multi-threaded `rustc` |
| `tools/test_evis_hints_plugin.py` | **55 / 55 OK** | 47.03s | Full Stage-0 `evis_clang_guard` & `evis_hints` verification |
| `tools/test_evis_subset_scan.py` | **43 / 43 OK** | 27.73s | Includes `-Wall -Wextra -Werror`, forbidden-page tests, SMT proofs, and ASan+UBSan `Sanitized.test_plugin` |
| `tools/test_evis_vec_reduce.py` | **23 / 23 OK** | 39.42s | Reduction survey, lowering, and verification |
| `tools/test_evis_vec_dynout.py` | **67 / 67 OK** | 53.29s | Dynamic-output filter/compact/copy survey, lowering, and benchmarks |
| **Total** | **296 / 296 OK** | | **0 failures, 0 warnings, 0 ASan/UBSan errors** |

---

## 4. Open Findings in Unowned Files (Not Modified Here)

Strict file ownership kept these files untouched; they are tracked in `ELSEWHERE` in `tools/test_evis_cpp_fuzz_hardening.py` (enabled with `EVIS_FUZZ_ALL=1`) plus one `llvm-stress` assertion crash observed during fuzzing:

1. **`llvm-plugin/evis/evis_vec_symbolic.cpp:578` (`Walker::guess`) — Assertion Crash (`llvm-stress` seeds 20 & 88)**:
   - Reproduces on both Release and ASan+UBSan (`raw` pipeline) with `llvm-stress -seed=20` and `-seed=88`:
     `APInt.h:1066: bool llvm::APInt::operator==(const llvm::APInt&) const: Assertion 'BitWidth == RHS.BitWidth && "Comparison requires equal bit widths"' failed`.
2. **`llvm-plugin/evis/evis_vec_symbolic.cpp:678` (`write`) — Signed Integer Overflow UB (`ends_again`)**:
   - UBSan: `signed integer overflow: 1 + 9223372036854775807 cannot be represented in type 'long int'`.
3. **`llvm-plugin/evis/evis_vec_symbolic.cpp:482` (`known`) — Exponential Hang (`conditions_again`, `lattice_again`)**:
   - Unmemoized traversal over shared boolean DAGs (`2^45` paths).
4. **`llvm-plugin/evis/evis_vec_walker.cpp:1345–1383` (`peel`) — Exponential Hang (`accumulators_again`)**:
   - Unmemoized `Select` peeling (`2^45` paths).
5. **`llvm-plugin/evis/evis_vec_pixel.cpp` (`Walk`, `Reader`) — Exponential Hang & Stack Overflow (`conditions_again`, `steps_again`)**:
   - Unmemoized expression walk (`evis_vec_pixel.cpp:301–400`) and deep recursion in `Reader` (`3000` sequential steps overflow 2 MB stack).
6. **`llvm-plugin/evis/evis_seq_parsers.cpp:501–549` — Quadratic/Slow Scan (`bytes_again`)**:
   - Pairwise `Lin` comparisons across 600 loads per byte in `surveyParsersModule`.
7. **`llvm-plugin/evis/evis_common.cpp` (`FunctionFingerprint::transitive`) — Slow/Quadratic Call-Chain Hashing (`calls_again`)**:
   - Transitive fingerprint computation over a 6000-deep call chain.
