# ByteRun Parser-State Credit Fix (`feat/fix-byterun-parser-credit`)

## 1. Root Cause

Prior to this fix (`HEAD` `6483c9c`), `emitGatedRuns` applied the stateless linear-credit `Purse` mechanism uniformly to both stateless byte loops and stateful multi-state parsers (`seq_parser_run`).

In `Purse`, every visit to the gate credits `K - Ask` (clamped to `Cap`) and permanently exits to the scalar tail `evis.rest` as soon as the balance drops below `0`. While appropriate for loops where only the current byte decides, `Purse` has a structural failure mode on multi-state parsers (e.g. `quoted`, `five_states`, `modes`, `automaton`, `csv_core`):

1. When a parser enters a **non-kernel state** (or hits a burst of dense stops in a state with a kernel), each gate visit yields `K = 0` (or `K < Ask`), draining the credit balance in `O(1)` visits.
2. Once the balance goes negative, `Purse` jumps to `evis.rest` **permanently** for the remainder of the call.
3. Even if the parser subsequently transitions back into a kernel-accelerated state for thousands or millions of idle bytes, the AVX2 scan kernel is never reached again.

## 2. Design & C++ Changes

Owned files modified:
- `llvm-plugin/evis/evis_seq_byterun.h`
- `llvm-plugin/evis/evis_seq_byterun.cpp`
- `llvm-plugin/evis/evis_seq_parsers.cpp`
- `tools/test_evis_byterun.py`
- `tools/test_pare_opt_parsers_gate.py`

### 2.1 Split Credit Policy: `Purse` (Stateless) vs `Patience` (Stateful)
- **Stateless loops** (`!AsksState`): keep `Purse` (`evis.credit`: `sub`, `llvm.smin`, `icmp sge 0`, `add`), with credit settled on the way back through `Back` copies so short tails pay zero arithmetic.
- **Stateful loops** (`AsksState`): use **`Patience`** (2-competitive exponential backoff that never permanently gives up):
  - At the gate, `Now` tracks the number of wait rounds to execute if the visit fails to produce a useful skip (`K < Ask` or a non-kernel miss).
  - A productive visit (`K >= Ask`) follows the normal `Again`-turn return path back to the gate and resets `Now = 1`, paying zero backoff arithmetic on the fast path.
  - A miss or short skip (`K < Ask`) enters the `Round` wait loop (`Left = Now`), executes `Now * PerRound` scalar turns with the loop's original bounds checks intact, then executes `evis.wait`: `Fewer = Left - 1; if (Fewer == 0) { Now = Now << 1; goto Gate; } else goto Round`.
  - After an $N$-byte non-kernel run or dense-stop burst, `Patience` pays only $O(\log N)$ gate visits and overshoots a subsequent transition back into a kernel state by at most $N$ bytes before immediately fast-forwarding at full AVX2 speed and resetting `Now = 1`.

### 2.2 Bug Fixes & Microarchitectural Refinements Found During Audit
1. **Missing `AsksState` detection for `Bound::Invariant` state guards (`evis_seq_parsers.cpp`)**:
   - Previously, `R.AsksState` checked only `M->Dry || !M->Held.empty() || !W->Picks.empty()`.
   - Parsers guarded by a range/invariant check on a header PHI whose next state does not fold to a constant (e.g., `if st < 2` in 3-state `modes`) had `Dry = false`, `Held = {}`, `Picks = {}`, and were misclassified as stateless `Purse`!
   - Added `StateBound`: any `Bound::Invariant` referencing a loop header PHI now sets `R.AsksState = true`.
2. **Empty header-PHI crash fix (`evis_seq_byterun.cpp`)**:
   - `wayBack`, `shortTextsApart`, and `emitByteRun` indexed `R.Phis[0]->getIncomingBlock(0u)`, which would trigger an OOB access on loops with zero header PHIs (e.g., pure memory-state loops).
   - Replaced all three with `R.First->getSinglePredecessor()` (and `Front.First->getSinglePredecessor()`).
3. **Adaptive wait-round size (`PerRound`)**:
   - The earlier `kRound = 8` prototype caused LLVM LICM to hoist 7 loop-invariant end bounds (`n-1..n-7`) and spill them to the stack on every byte in multi-block parsers, bloating `Round` ~15x and regressing 50% dense stops to `0.91–0.94x`.
   - Using `PerRound = (L.getNumBlocks() == 1) ? 1u : 4u` (`kRoundMulti = 4`) keeps single-block branchless wait loops (`automaton`, `dfa_skip`) in a single 64-byte cache line (`1, 2, 4, 8, ...` turns), while amortizing latch branches in multi-block parsers (`quoted`, `modes`, `five_states`, `csv_core`: `4, 8, 16, 32, ...` turns) without register spills.
4. **Branch-weight & loop-alignment fix (`G.P.Test` + peeled exits)**:
   - Without `!prof` on peeled prologue exits, LLVM BFI estimated $0.5^8 \approx 0.0024$ entry frequency at `evis.gate`. Furthermore, reusing `Purse`'s `likely(1, 7)` weight on `G.P.Test` caused LLVM `LoopRotate`/`JumpThreading` to assign `{0, 1}` (0% probability) to the outer gate backedge for `Patience`, leaving `Round` unaligned (`0xfbf` in `modes`, `0x19eb` in `quoted`) while 64-byte-aligning the `<16`-byte epilogue `P.Rest`.
   - Adding `(15, 1)` peeled-exit weights and flipping `G.P.Test` to `likely(7, 1)` for `Waits` (keeping `likely(1, 7)` for `Purse`, where `P.Rest` is the dense-stop loop) restored 64-byte alignment and register priority to `Round`, lifting `modes` 5–50% geomean from `0.98x` to `1.01x` and `quoted` from `1.09x` to `1.16x`.
5. **`emitRowsOf` LICM barrier for table-driven DFAs (`evis_seq_byterun.cpp`)**:
   - With `Round` forming a depth-2 inner loop inside the outer `Gate` loop, LLVM hoisted all eight `<32 x i8>` `d.class` loads out of `Gate` and spilled/reloaded 6 YMM registers around `evis.scan` (`47` `vmov`s in `dfa_skip`).
   - A zero-instruction `InlineAsm("", "=r,0", sideeffect=true)` barrier on `Table` keeps the 256-byte table loads inside `evis.scan`, memory-folding them directly into `vpcmpeqb` (`8` `vmov`s) and beating `HEAD` on every `dfa_skip` instruction-count case.

## 3. Correctness, Safety & Hygiene Audit

| Check | Result |
|---|---|
| Strict wrapping arithmetic on credit/wait (`NO nsw/nuw`) | Verified in C++ and emitted IR (`Shape.test_the_arithmetic`): `Purse` (`add`, `sub`, `smin`) and `Patience` (`sub 1`, `shl 1`) emit zero `nsw`/`nuw` flags. Even after 64 consecutive misses (`Now = 1 << 64 == 0`), `Left - 1` wraps to `UINT64_MAX` (`> 0`), safely staying in the original bounds-checked scalar loop until EOF without UB. |
| `PROT_NONE` guard-page safety | Verified across **28,662,400** calls in `test_evis_byterun.py` (`Results` + `Shape`) and **83,538+** calls in `test_pare_opt_parsers_gate.py` (`Edges`), with inputs/outputs directly abutting `PROT_NONE` pages. All peeled copies in `Round` preserve the original loop bounds checks; `evis_seq_kernels.inc` is completely untouched. |
| Zero new SMT obligations | Confirmed: `evis_seq_kernels.inc` and all proof obligations are unchanged. `Patience` only schedules the original scalar loop body (`wayBack`) around the existing proven scan gate. |
| Compiler warnings (`-Wall -Wextra -Werror`) | **0 warnings** in both Release (`target/evis/libevis.so`) and ASan/UBSan (`SANITIZE=1`, `target/evis/asan/libevis.so`) builds. |
| Dynamic symbol exports (`nm -D --defined-only`) | Exports **ONLY** `llvmGetPassPluginInfo` (both Release and ASan/UBSan). |
| Kernel digests (`VEC_KEY` / `SEQ_KEY`) | **Unchanged**: `VEC_KEY = c480bfab9e8d7317f377fa4674375ae134ef114a92dcfcf74f69f3bd93379285`, `SEQ_KEY = ad7efc26d5c73691841d046e4945e71e9b475fac08c47f1bf1179898765b620e`. |

## 4. Benchmark & Test Results

### 4.1 `dev84.py` (`csv_core`, `url_parse`, `--mode dev --workers 2`)

Measured with `tools/evis_bench/dev84.py --plugin target/evis/libevis.so --plan target/fbc/plans/same/{split}-{flavour}.json --only csv_core,url_parse --steps build,count,time,report --mode dev --workers 2`:

| Workload | Split | Build | Instructions (`prev -> newest`) | Wall-Clock (`ms`, `prev -> newest`) | 95% CI / Verdict | Output |
|---|---|---|---:|---:|---|---|
| `csv_core` | train | HEAD (`6483c9c`) | `6,235,219 -> 4,120,640` (`x1.513`) | `0.303 -> 0.151` (`x2.010`) | `±0.062` faster | `same` |
| `csv_core` | train | Interim (`kRound=8`) | `6,235,219 -> 4,038,320` (`x1.544`) | — | — | `same` |
| `csv_core` | train | **Final Fix** | **`6,235,219 -> 3,906,462` (`x1.596`)** | **`0.284 -> 0.139` (`x2.043`)** | **`±0.126` faster** | **`same`** |
| `url_parse` | val | HEAD (`6483c9c`) | `11,381,485 -> 11,261,485` (`x1.011`) | `0.482 -> 0.496` (`x0.971`) | `±0.020` slower | `same` |
| `url_parse` | val | **Final Fix** | **`11,381,485 -> 11,261,485` (`x1.011`)** | **`0.496 -> 0.497` (`x0.997`)** | **`±0.020` neutral (0 slower)** | **`same`** |

- **`csv_core` improvement vs `HEAD`**: **-214,178 instructions** (`x1.513 -> x1.596`, `+5.5%` instruction speedup) and `x2.043` wall-clock speedup.
- **`url_parse`**: exact instruction parity (`x1.011`), wall-clock neutral (`x0.997`, `0` slower).

### 4.2 Stop-Density Sweep & Stateful Recovery (`tools/test_evis_byterun.py`)

Selected `credit1` (`again=1`, `first=8, ask=8, cap=64`) speedup ratios vs plain LLVM (`--times` + `test_stateful_stop_density_and_recovery`):

| Loop | Mode | 50% stops | 20% stops | 10% stops | 5% stops | 5–50% Geomean | 2% stops | 1% stops | 0% stops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `quoted` | `Patience` (4/rd) | `0.96x` | `1.06x` | `1.12x` | `1.49x` | **`1.16x`** | `2.15x` | `3.76x` | `21.79x` |
| `modes` | `Patience` (4/rd) | — | — | — | — | **`1.01x`** | — | — | — |
| `automaton` | `Patience` (1/rd) | `1.02x` | `0.99x` | `1.15x` | `2.04x` | **`1.26x`** | `4.31x` | `8.02x` | `39.57x` |
| `escapes` | `Purse` | `0.99x` | `0.85x` | `1.01x` | `1.41x` | `1.05x` | `1.59x` | `2.37x` | `14.09x` |
| `marks` | `Purse` | `1.00x` | `1.00x` | `0.99x` | `1.15x` | `1.03x` | `1.58x` | `2.71x` | `22.62x` |
| `copying` | `Purse` | `1.00x` | `1.00x` | `1.03x` | `1.48x` | `1.11x` | `4.10x` | `7.50x` | `81.89x` |

Long non-kernel run followed by kernel run recovery (wall-clock speedup over plain LLVM on `1500` non-kernel + `12000` kernel bytes):
- `modes` (3-state `Bound::Invariant` guard): **`3.78x`** (vs ~`1.0x` under old `Purse`).
- `quoted` (single-state kernel on `st == 0`, non-kernel on `st == 1`): **`4.97x`** (vs ~`1.0x` under old `Purse`).

### 4.3 Automated Test Suite Summary

| Suite | Build | Result | Notes |
|---|---|---|---|
| `tools/test_evis_byterun.py` | Release (`target/evis/libevis.so`) | **17 / 17 PASS** | Includes `Shape` (`Purse` + `Patience` IR & no `nsw`/`nuw`), `Visits` (35,801 visits + `modes`/`quoted` non-kernel->kernel recovery & alternating cycles), `Results` (28.66M guard-page calls), `Times` (5–50% density + recovery). |
| `tools/test_evis_byterun.py` | ASan/UBSan (`EVIS_ASAN=1`, `target/evis/asan/libevis.so`) | **14 / 14 PASS** (3 `Times` skipped by design) | Zero ASan/UBSan errors across all IR/visit/28.66M guard-page tests. |
| `tools/test_pare_opt_parsers_gate.py` | Release (`target/evis/libevis.so`) | **19 / 19 PASS** | Includes `Credit.test_runs_that_come_again_are_found_again`, `Credit.test_long_non_kernel_run_still_fast_forwards` (`five_states` single & 3x alternating non-kernel->kernel recovery), and 83,538 guard-page edge calls. |
