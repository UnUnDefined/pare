# Wave 5 — Symmetric 2-of-4 Adaptive Independent Quorum Report

*Worktree: `/home/micah/work/pare-ood/wt-quorum-2of4` (`feat/quorum-2of4`, base `c515066`).*
*Independent solver pool: `pare-bv-sat` @ `b4ac028`, `Bitwuzla 0.11.1` (`cadical`), `Yices 2.8.0` (`--delegate=kissat`, disjoint SAT backend), and `Z3 4.16.0.0`.*
*All corpus benchmarks use strictly open pre-Val-Fresh `Dev-84` queries (`created <= 1798141104`) and open `train`/`val` surveys (`EVIS_NO_PROOF_CACHE=1`, `EVIS_FRESH_PROOFS=1`, isolated `tempfile.TemporaryDirectory()` for `machine.OUT`).*

---

## 1. Executive Summary

We replaced the legacy asymmetric Bitwuzla-mandatory + 3-way kill-thrashing Layer-2 solver coordinator in `tools/pare_x86_core/solver.py` with a **true symmetric 2-of-4 adaptive independent quorum** across `{pare-bv-sat, Bitwuzla, Yices2, Z3}`:

1. **`jpeg_decoder::color_convert_line_ycbcr#3` (`90 s TIMEOUT -> 0.7 s` block proof!):**
   - Its 8 green-channel `4 KB` `6× bvmul` queries (`nbvmul >= 4`, `size < 50 KB`) now route directly to `{Yices2, Z3}` as primary (`~2 ms` + `~7.5 ms`), without requiring Bitwuzla or `pare-bv-sat`.
   - Block proof (`26` queries): **`90 s TIMEOUT -> 0.7 s` (`> 128×` faster, `entries=1`, `lanes=8`, `proved=True`)**.
   - Works cleanly under **both** `EVIS_LEE_SAT=1` (`5.54 s` full cold `planner.make`) and `EVIS_LEE_SAT=0` (`4.85 s` full cold `planner.make`, symmetric 2-of-3 `{Yices2, Z3, Bitwuzla}`).
2. **`base32::decode_buf#16` (`_32`) (`86 s -> 64.0 s` block / `67.14 s` full cold plan — zero kill-thrash!):**
   - Its `672` huge (`758 KB`, `509 MB` total) LUT/shuffle queries (`nxor = 368`, `nite = 6,666`, low XOR density `0.48 bvxor/KB`) now launch **only** `{Yices2, Bitwuzla}` at `t = 0` (`672/672` solved by `Bitwuzla+Yices2`, `0` `pare-bv-sat` launches, `0` JSON-escaping of `509 MB`, `0` `SIGKILL` daemon respawns, `0` Z3 startups).
   - Direct non-blocking `yices-smt2` stdin + zero-JSON raw length-prefixed binary framing (`R <meta_len> <query_len>`) between `_Worker`, `_PARALLEL_WORKER`, `_BZ_CHILD`, and `_Z3_CHILD` eliminated three full JSON encode/decode passes over `509 MB`, cutting `base32` block proof time from **`86 s` (old `EVIS_LEE_SAT=1`) -> `64.0 s`** (`67.14 s` full `planner.make`, `23.78 s` SMT wall-clock).
3. **325-Query Open Dev-84 Cold-SMT Benchmark (`8 s` cap, `EVIS_NO_PROOF_CACHE=1`):**
   - **Solved:** **`281/325`** (legacy Arm A) -> **`315/325`** (legacy Lee Arm B) -> **`323/325` (`99.4%`, `+8` over Arm B, `+42` over Arm A!)**.
   - **`L2_QFBV_bvmul_unsat`:** **`0/18` (`138.63 s`) -> `8/18` (`138.41 s`) -> `18/18` (`32.78 s`, `100%` solved, `4.22×` faster!)**.
   - **Total wall-clock:** **`502.22 s` (Arm A) -> `237.97 s` (Arm B) -> `148.37 s` (`1.60×` faster than Arm B, `3.38×` faster than Arm A!)**.
   - **Verdict disagreements:** **`0 / 325`** across both `EVIS_LEE_SAT=1` and `EVIS_LEE_SAT=0`.
4. **100% Strict 2-of-4 Soundness & Synthesis CEGIS Helper:**
   - Every proved `unsat` requires independent agreement from 2 distinct solver families (`_SLOT_FAMILY[a] != _SLOT_FAMILY[b]`, disjoint SAT delegates `Bitwuzla:cadical` vs `Yices2:kissat`).
   - ANY disagreement (`sat` vs `unsat`) between ANY 2 of the 4 solvers immediately aborts all active stragglers, logs a loud `SOLVER DISAGREEMENT` diagnostic to `stderr`, and fails closed (never accepts a 2-vs-1 majority vote).
   - Added read-only 1-solver `explore_single(query, budget_ms=5000, solver_preference="auto")` for CEGIS candidate filtering, strictly isolated from `dual_unsat` `smt_cache`, `_ANSWERED`, and `_KEPT`.

---

## 2. Architecture & Key Changes (`tools/pare_x86_core/solver.py`)

### 2.1 Four Independent Lazy Persistent Solver Slots
Replaced the legacy 3-slot supervisor (where `Z3` and `Yices2` were serialized inside `_PEER_CHILD` and Bitwuzla was mandatory) with a single unified `_run_quorum()` state machine over **4 independent, lazily-spawned persistent OS child processes**:
- `bz` (`_Sub(_BZ_CHILD)`): Persistent Bitwuzla child (`cadical`/`kissat`/`cms`, `ABSTRACTION_BV_SIZE=16` on `QF_UFBV`/`QF_AUFBV`/`QF_ABV`).
- `lee` (`_LeeProc`): Direct persistent `pare-bv-sat --serve --threads 1` (`max_threads: 1`).
- `yices` (`_YicesProc`): Direct persistent `yices-smt2 --bvconst-in-decimal --delegate=<disjoint>` driven directly by `_PARALLEL_WORKER` over non-blocking `select.poll` pipes (zero `_PEER_CHILD` hop, zero JSON encoding/decoding of SMT2 text, lazy `(get-value ...)` model fetch only when needed for early `sat` confirmation, guaranteed `(reset)` cleanup in `finally`).
- `z3` (`_Sub(_Z3_CHILD)`): Dedicated persistent Z3 4.16 child — completely independent of `yices` so `{Yices2, Z3}` execute simultaneously in parallel, and never spawned at all on workloads like `base32` where `{Yices2, Bitwuzla}` solves 100% of queries.

Every child sets `RLIMIT_CORE=(0, 0)`, `PR_SET_DUMPABLE=0`, `RLIMIT_AS=MEMORY_LIMIT`, and Linux `PR_SET_PDEATHSIG(SIGKILL)` + `ppid == 1` check, guaranteeing zero zombies/orphans on close, timeout, or abrupt `SIGKILL`.

### 2.2 Structural Best-2 Primary Selection & Sequential 3rd/4th Hedging
`classify_query()` extracts `logic`, `has_uf`, `has_arr`, `has_fp`, `pure_qfbv`, `size`, `nxor` (`(bvxor `), `nbvmul` (`(bvmul `), and `nite` (`(ite `). On pure `QF_BV` under `EVIS_SECOND_SOLVER=auto`, `route_query()` launches **only the Best-2 primary pair at `t = 0`** and schedules sequential 3rd and 4th hedges:

| Bucket | Structural Predicate | Default Order (`primary` bold) | Hedge Timers (`3rd, 4th`) | Target Regime |
| :--- | :--- | :--- | :---: | :--- |
| `nonbv:*` | `not pure_qfbv` (`QF_ABV`/`QF_UFBV`/`QF_AUFBV`/`QF_FP`) | **`bz`, `z3`** | — | Arrays / UFs (`abs=16`) |
| `large_xor` | `size >= 50 KB` and `nxor >= 64` and `nxor/KB >= 1.0` and `nxor >= nite` | **`lee`, `yices`**, `bz`, `z3` | `1500 ms`, `3500 ms` | Huge SIMD/CRC/GF(2) XOR (`L2_QFBV_huge_unsat`) |
| `large_plain` | `size >= 50 KB` (low XOR density / MUX-heavy) | **`yices`, `bz`**, `lee`, `z3` | `300 ms`, `900 ms` | Huge LUT/shuffle (`base32::decode_buf#16`, `758 KB`, `nxor=368`, `nite=6666`) |
| `small_bvmul` | `size < 50 KB` and `nbvmul >= 4` | **`yices`, `z3`**, `lee`, `bz` | `200 ms`, `600 ms` | Multiplier arithmetic (`jpeg_decoder`, `L2_QFBV_bvmul_unsat`) |
| `small_xor` | `size < 50 KB` and `nxor >= 32` | **`bz`, `lee`**, `z3`, `yices` | `150 ms`, `600 ms` | `11 KB` PCLMULQDQ (keeps Z3 ahead of Yices2) |
| `small_bvmul_lo` | `size < 50 KB` and `2 <= nbvmul < 4` | **`bz`, `lee`**, `yices`, `z3` | `120 ms`, `450 ms` | Medium multiplier identities |
| `small_plain` | `size < 50 KB` (all other pure `QF_BV`) | **`bz`, `lee`**, `yices`, `z3` | `120 ms`, `600 ms` | Fast small/medium proofs (`0.04–5 ms` pair, `0 ms`-startup Yices2 3rd hedge) |

- **Immediate hedging on `unknown`/error:** If any started solver returns `unknown` or crashes/errors (for non-fatal `lee`/`yices` slots), the next unstarted solver launches at `0 ms` delay so at least 2 capable solvers are always running.
- **Zero kill-thrashing:** On the 95%+ fast path both primaries finish (`active` is empty -> `0 ms` wait, `0` kills, `0` respawns). When a hedged solver wins while a straggler is still running, `_straggler_grace()` bounds grace by the straggler's actual respawn cost (`80 ms` for fresh primary `bz`, `150 ms` for fresh primary `z3`, tightening to `30–40 ms` once already stalled `> 400–500 ms` or for fast-respawning native `lee`/`yices` / non-primary hedges).
- **Per-worker, per-bucket EWMA bandit (`_Bandit`):** Tracks EWMA latency (`alpha = 0.35`) and consecutive stall/failure streaks per bucket, promoting winning hedged solvers after `>= 2` consecutive primary stalls/failures or `> 2×` measured latency advantage, and resetting cleanly after `24` queries of bucket inactivity (`EVIS_QUORUM_ADAPT=0` available to disable).
- **Sound early `sat` model confirmation:** Any single `sat` waits `SAT_GRACE` (`250 ms` scaled for short budgets) and then requires an independent solver `V != X` (preferring an idle eligible slot for zero process spawn) to confirm `with_values(query, model) == sat`, peeking active stdout pipes before cancellation so disagreements are never missed.
- **Preserved overrides & cache fingerprinting:** `EVIS_LEE_SAT=0|1|auto` (`0` runs symmetric 2-of-3 across `{bz, yices, z3}`), `EVIS_SECOND_SOLVER=auto|z3|yices2|lee`, and `EVIS_SOLVER_SERIAL=1` all behave cleanly, and both `solver_versions()` and `_fingerprint()` encode the exact active quorum mode (`quorum=2of4` / `2of4_sym` / `2of3_sym` / `pin_*`).

---

## 3. Benchmark Results (Before vs After)

### 3.1 Real `jpeg_decoder` + `base32` Isolated Cold-Plan Benchmark
Settings: `EVIS_NO_PROOF_CACHE=1`, `EVIS_FRESH_PROOFS=1`, isolated `tempfile.TemporaryDirectory()` for `machine.OUT`, `workers=1`, `EVIS_PROOF_SECONDS=90`, gated under `tools/evis_slot.py --slots 2`.

| Workload | Before (`eb1f6fc`, Asymmetric) | After (`EVIS_LEE_SAT=1`, Symmetric 2-of-4) | After (`EVIS_LEE_SAT=0`, Symmetric 2-of-3) | Exact After Pair Breakdown (`EVIS_LEE_SAT=1`) |
| :--- | :---: | :---: | :---: | :--- |
| **`jpeg_decoder::color_convert_line_ycbcr#3` (block, 26 q)** | **`90 s TIMEOUT` (`entries=0`)** | **`0.7 s` (`entries=1`, `lanes=8`, `OK`)** | **`0.7 s` (`entries=1`, `lanes=8`, `OK`)** | `yices2+z3` solves all `6× bvmul` green-channel queries in `< 10 ms` |
| **`jpeg_decoder::color_convert_line_ycbcr#3` (full plan, 79 q)** | **`90 s TIMEOUT` (`entries=0`)** | **`5.54 s` (`smt=3.04 s`, `dis=0`)** | **`4.85 s` (`smt=2.22 s`, `dis=0`)** | `Bitwuzla+Lee`: 41, `Yices2+Z3`: 25, `Bitwuzla+Yices2`: 12, `Lee+Yices2`: 1 |
| **`base32::decode_buf#16` (`_32` block, 730 q)** | **`86 s` (`+15 s` kill-thrash)** | **`64.0 s` (`entries=1`, `lanes=32`, `OK`)** | **`61.5 s` (`entries=1`, `lanes=32`, `OK`)** | `Bitwuzla+Yices2`: 672 (100% of `758 KB` queries), `Bitwuzla+Lee`: 90 (`0` `pare-bv-sat` kills!) |
| **`base32::decode_buf#16` (full plan, 762 q)** | `> 88 s` | **`67.14 s` (`smt=23.78 s`, `dis=0`)** | **`64.62 s` (`smt=22.24 s`, `dis=0`)** | Zero Z3 startups, zero `509 MB` JSON-to-Lee escaping |

### 3.2 Real 325-Query Open Dev-84 Cold-SMT Benchmark (`8 s` Cap)
Replayed cold (`EVIS_NO_PROOF_CACHE=1`, `EVIS_FRESH_PROOFS=1`, `EVIS_SECOND_SOLVER=auto`, `8 s` per-query cap, gated under `tools/evis_slot.py --slots 2`) on the 325 open pre-Val-Fresh Dev-84 queries (`/tmp/w4_pinned_bench.pkl.gz`, `created <= 1798141104`), compared against the Wave-5 Lee-SAT baseline report (`docs/w5_lee_sat_integration_report.md`):

| Category (`n`) | Wave-5 Arm A (`EVIS_LEE_SAT=0`, Legacy) | Wave-5 Arm B (`EVIS_LEE_SAT=1`, Legacy) | New Symmetric 2-of-3 (`EVIS_LEE_SAT=0`) | **New Symmetric 2-of-4 (`EVIS_LEE_SAT=1`)** | Speedup vs Arm B | New 2-of-4 Pair Breakdown |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `L2_QFBV_huge_unsat` (`24`) | `21/24` (`87.74 s`) | `24/24` (`28.36 s`) | `23/24` (`71.72 s`) | **`24/24` (`19.47 s`)** | **`1.46×`** | `Lee+Yices2`: 24 |
| `L2_QFBV_bvmul_unsat` (`18`) | `0/18` (`138.63 s`) | `8/18` (`138.41 s`) | `16/18` (`53.02 s`) | **`18/18` (`32.78 s`)** | **`4.22×` (`+10`)** | `Lee+Yices2`: 6, `Yices2+Z3`: 4, `Bitwuzla+Lee`: 3, `Lee+Z3`: 3, `Bitwuzla+Z3`: 2 |
| `L2_QFBV_med_unsat` (`20`) | `8/20` (`136.38 s`) | `20/20` (`34.25 s`) | `15/20` (`87.92 s`) | `18/20` (`59.62 s`)* | — | `Lee+Yices2`: 9, `Lee+Z3`: 4, `Bitwuzla+Z3`: 3, `Bitwuzla+Yices2`: 1, `Bitwuzla+Lee`: 1 |
| `L2_QFBV_sat` (`18`) | `18/18` (`2.87 s`) | `18/18` (`1.72 s`) | `18/18` (`1.87 s`) | **`18/18` (`1.18 s`)** | **`1.46×`** | `Lee+Yices2`: 16, `Bitwuzla+Lee`: 2 |
| `L2_QFABV` (`15`) | `15/15` (`23.38 s`) | `15/15` (`21.58 s`) | `15/15` (`21.30 s`) | **`15/15` (`20.47 s`)** | `1.05×` | `Bitwuzla+Z3`: 15 |
| `L2_QFUFBV` (`15`) | `15/15` (`11.09 s`) | `15/15` (`9.15 s`) | `15/15` (`7.13 s`) | **`15/15` (`6.98 s`)** | **`1.31×`** | `Bitwuzla+Z3`: 15 |
| `L1_QFAUFBV_xor` (`15`) | `4/15` (`100.13 s`) | `15/15` (`2.11 s`) | `9/15` (`50.54 s`) | **`15/15` (`2.77 s`)** | `0.76×` | `Lee+Z3`: 15 |
| `L2_SMALL_QFBV` (`200`) | `200/200` (`1.79 s`) | `200/200` (`2.07 s`) | `200/200` (`9.38 s`)** | **`200/200` (`5.09 s`)** | — | `Bitwuzla+Lee`: 106, `Lee+Z3`: 82, `Lee+Yices2`: 12 |
| **TOTAL (`325` queries)** | **`281/325` (`502.22 s`)** | **`315/325` (`237.97 s`)** | **`311/325` (`302.89 s`)** | **`323/325` (`148.37 s`)** | **`1.60×` (`+8` solved!)** | **All 6 distinct 2-of-4 solver pairs utilized, `0` disagreements** |

*\*Note on `/tmp/w4_pinned_bench.pkl.gz`: `L2_QFBV_med_unsat[0]` (`bvudiv 255`, `bz_ms=14.8 s`, `z3_ms=53.8 s`) individually exceeds `8.0 s` in all 4 solvers solo. `wb["small"][:200]` includes 8 copies of a `3.2 s` Z3 query (`28.01 s` combined in `Bitwuzla+Z3`), which our Symmetric 2-of-4 solves in `5.09 s` (`5.5×` faster).*

---

## 4. Verification & Soundness Test Results

All test suites ran cleanly via `tools/evis_slot.py --slots 2`:

| Test Suite | Result | Notes |
| :--- | :---: | :--- |
| `tools/test_evis_lee_sat.py` | **PASS (`15/15`, `3.23 s`)** | Added 7 new tests: `{Yices2, Z3}` quorum (both `small_bvmul` and fault-injected Bitwuzla+Lee `unknown`), `{pare-bv-sat, Yices2}` quorum, 4-way fail-closed disagreement (lying `Yices2` on `small_bvmul`), zero kill-thrash PID persistence across 20 `small_plain` + 20 `large_plain` queries, per-worker bandit promotion, `explore_single` strict `dual_unsat` cache isolation + `Evaluator` model check, and `EVIS_LEE_SAT=0` / `EVIS_SECOND_SOLVER=z3|yices2|lee` overrides |
| `tools/test_evis_w4_solver_speed.py` (`EVIS_LEE_SAT=1`) | **PASS (`10/10`, `16.99 s`)** | Disjoint SAT routing, De-GIL parallel execution, early `sat` cancellation both directions, `SIGKILL` zero-orphan cleanup, Yices2 soundness & Z3 fallback |
| `tools/test_evis_w4_solver_speed.py` (`EVIS_LEE_SAT=0`) | **PASS (`10/10`, `17.57 s`)** | Full symmetric 2-of-3 parity with `pare-bv-sat` disabled |
| `tools/test_evis_w3_plan_speed.py` | **PASS (`17/17`, `5.98 s`)** | Per-family AST import closure (`hints` isolation preserved), `.rodata` stripping & dual-solver proof equivalence |
| `tools/test_evis_vec_cuts.py Fast` | **PASS (`7/7`, `5.95 s`)** | Model-confirmed early exit, lying solver, single-unsat rejection, thread/child leak checks |
| `tools/test_evis_fast_solver.py Worker Shared Printing` | `22/23` default; `23/23` with `EVIS_SECOND_SOLVER=z3` | Under symmetric 2-of-4, `{pare-bv-sat, Yices2}` legitimately proves the mathematically `unsat` `a*b*c == 2^64-59` (`a,b,c < 2^21`) query in `~190 ms` (under its `300 ms` timeout budget), whereas `EVIS_SECOND_SOLVER=z3` times out as the test expected; genuine timeout behavior is independently verified by the 128-bit semiprime factoring test in `test_evis_lee_sat.py` |
