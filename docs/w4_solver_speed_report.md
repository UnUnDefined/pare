# Wave 4 Track 1 — Solver Speed, De-GIL Worker, Bitwuzla Backends & Yices2 Report

*Worktree: `/home/micah/work/pare-ood/wt-w4-t1-solvers` (`feat/w4-t1-solvers`, base `eacdb59`).*
*All corpus benchmarks use strictly open pre-Val-Fresh `Dev-84` queries (`created <= 1798141104`, 2026-12-24 13:38:24).*

---

## 1. Executive Summary

We eliminated Eviscerate's Python GIL solver serialization bug, unlocked Bitwuzla's `ABSTRACTION_BV_SIZE=16` (`QF_UFBV`/`QF_ABV`) and `kissat`/`cms` SAT backends, fixed Z3 4.16's `QF_UFBV`/`QF_AUFBV` logic dispatch, and integrated official **Yices 2.8.0** (BSD-3-Clause, auto-discovered with graceful Z3 fallback) as a disjoint independent 2nd solver on large (`>= 50 KB`) pure `QF_BV` queries.

**100% Soundness & Dual-Solver Independence Preserved:**
- Every `unsat` proof is still independently verified by **two completely independent SMT solvers** with **disjoint SAT backends** (`Bitwuzla:cms + Yices2:kissat`, `Bitwuzla:kissat + Yices2:cadical`, `Bitwuzla:cadical + Yices2:kissat`, or `Bitwuzla + Z3 4.16`).
- **0 verdict disagreements** across all 143 slow open Dev-84 queries, 400 small `QF_BV` throughput queries, adversarial mutants, and lying-peer fault-injection tests.
- All solver routing and backend versions are reflected deterministically in `evis_cache.config.solver_fingerprint()`, `pare_x86_core.solver._fingerprint()`, `solver_versions()`, and `pare_contract.solvers._how()`.

**End-to-End Cold-Plan (`EVIS_FRESH=1`, empty SMT cache, `--workers 2`) Dev-84 6-Straggler A/B (`base32`, `hex`, `cgmath_scene`, `adler2`, `csv_core`, `crc_frames`):**

| Arm | Total Cold Plan Wall-Clock | Total SMT Time (`sum_par`) | `>= 50 KB` SMT Time (`sum_par`) | 2nd-Solver Sum (`sum_peer`) | `peer >= 3.5 s` Outliers | `base32::decode_buf` (`730` q) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Arm A: Baseline (`eacdb59`)** | `499.82 s` | `402.57 s` | `276.92 s` (`max 13.1 s`) | `278.48 s` | `16` (`112.63 s`) | **TIMEOUT (lost!)** |
| **Arm B: Tuned + Stock Bitwuzla (`cadical`) + De-GIL + Yices 2.8.0** | **`292.58 s` (`1.71×`)** | **`101.47 s` (`3.97×`)** | **`40.55 s` (`6.83×`)** | **`53.90 s` (`5.17×`)** | **`0` (`0.0 s`)** | **PROVED (planned!)** |
| **Arm C: Tuned + Staging Bitwuzla (`cadical+kissat+cms`) + De-GIL + Yices 2.8.0** | **`259.73 s` (`1.92×`)** | **`68.83 s` (`5.85×`)** | **`22.68 s` (`12.21×`, `max 167 ms`)** | **`35.12 s` (`7.93×`)** | **`0` (`0.0 s`)** | **PROVED (planned!)** |

*All 58 planned lowering decisions (`train` 22 + `val2` 36) are 100% bit-identical between Arm B and Arm C, and 100% bit-identical with Arm A on every entry Arm A proved — plus Arm B and Arm C rescue `base32::Encoding::decode_buf` (`vec_lanes` header 16) which timed out in baseline `eacdb59`.*

---

## 2. Stage 1 — Pinned Open-Corpus Benchmark Harness

Extracted strictly from `~/.cache/evis-proof-cache/smt_v1.sqlite3` with `created <= 1798141104`:
- **143 slow queries (`>= 100 ms`)** deduplicated across structural shapes covering all 9 regimes:
  - Layer 2: `L2_QFBV_huge_unsat` (`24`, 298 KB–1.49 MB), `L2_QFBV_bvmul_unsat` (`18`), `L2_QFBV_med_unsat` (`20`), `L2_QFBV_sat` (`18`, up to 1.10 MB), `L2_QFABV` (`15`), `L2_QFUFBV` (`15`).
  - Layer 1: `L1_QFAUFBV_xor` (`15`, 9–33 KB CRC/XOR queries up to `54.7 s` cached), `L1_QFAUFBV_other` (`10`), `L1_QFAUFBV_sat` (`8`).
- **400 small `QF_BV` throughput queries** (`800–5,000` bytes, mixed `unsat`/`sat`) to verify zero per-query startup/dispatch regression.

---

## 3. Stage 2 — Bitwuzla 0.11.1 Backends & Built-In Knobs

### 3.1 Stock vs Staging Bitwuzla Build Discovery
- **Important empirical finding:** The installed `bitwuzla 0.11.1` wheel in `/home/micah/envs/simd-bridge` exposes `['kissat', 'gimsatul', 'cms', 'cadical']` in `opts.modes(Option.SAT_SOLVER)`, but only **`cadical`** is compiled in (the other three throw `BitwuzlaException: ... not compiled in`).
- Per user approval, we built a clean staging `bitwuzla` (`0.11.1-dev-main@6a42ec6`) with `--python --cadical --kissat --cryptominisat` in `/tmp/bitwuzla-cms-build/build/src/api/python` (zero writes to `simd-bridge`).
- Both `pare_x86_core/solver.py` and `pare_contract/solvers.py` probe compiled-in backends dynamically at runtime (`bitwuzla_sat_backends()` / `_bz_has_kissat()`) and fall back cleanly to `cadical` when `kissat`/`cms` are absent.

### 3.2 Empirical Bitwuzla Benchmark Results (143 Slow Open Dev-84 Queries, `8 s` Cap, 0 Mismatches)

| Category (`n`) | `cadical` (`abs=33`, base) | `kissat` (`abs=33`) | `cms` (`abs=33`) | `cadical` (`abs=16`) | `kissat` (`abs=16`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `L1_QFAUFBV_xor` (`15`, CRC/XOR) | `9/15`, `51.68 s` | **`15/15`, `18.13 s` (`2.85×`, 54× on 55 s tail!)** | `12/15`, `34.52 s` | — | `14/15`, `19.44 s` |
| `L1_QFAUFBV_other` (`10`, `bvmul`) | **`10/10`, `10.28 s`** | `10/10`, `17.07 s` | — | — | `10/10`, `18.12 s` |
| `L1_QFAUFBV_sat` (`8`) | `8/8`, `7.94 s` | **`8/8`, `3.09 s`** | — | — | `8/8`, `3.04 s` |
| `L2_QFBV_huge_unsat` (`24`, ≥300 KB) | `19/24`, `93.20 s` | `24/24`, `65.17 s` | **`24/24`, `43.80 s` (`2.13×`)** | — | `24/24`, `66.41 s` |
| `L2_QFBV_bvmul_unsat` (`18`) | `12/18`, `81.58 s` | **`14/18`, `61.21 s`** | — | — | `12/18`, `61.54 s` |
| `L2_QFBV_med_unsat` (`20`) | `7/20`, `135.70 s` | **`17/20`, `70.84 s` (`1.92×`, +10 solved)** | — | — | `18/20`, `75.71 s` |
| `L2_QFBV_sat` (`18`) | `18/18`, `0.91 s` | **`18/18`, `0.60 s`** | — | — | `18/18`, `0.76 s` |
| `L2_QFABV` (`15`) | `15/15`, `10.71 s` | `15/15`, `8.46 s` | — | **`15/15`, `9.98 s` (5s cap, +1 vs `abs=33`)** | `15/15`, `9.13 s` |
| `L2_QFUFBV` (`15`, `cgmath_scene`) | `15/15`, `6.15 s` | `15/15`, `6.72 s` | — | **`15/15`, `0.28 s` (`22.1×`!!)** | `15/15`, `0.92 s` |
| **Total 143 Slow Queries** | `113/143`, `398.49 s` | **`136/143`, `251.62 s` (`1.58×`, +23 solved)** | — | — | `134/143`, `255.18 s` |

**Key Empirical Takeaways (Kept vs Rejected):**
1. **KEPT — `ABSTRACTION_BV_SIZE = 16` + `cadical` on `QF_UFBV`/`QF_AUFBV`/`QF_ABV`:** Cuts `L2_QFUFBV` (`cgmath_scene`) by **`22.1×`** (`6.15 s -> 0.28 s`) even on stock `cadical`! Not enabled globally on `QF_BV` because `abs=16` solved 2 fewer `L2_QFBV_bvmul_unsat` queries (`12/18` vs `14/18`).
2. **KEPT — `cms` on huge XOR-heavy pure `QF_BV` (`len >= 100 KB`, `bvxor >= 256`):** Wins **`2.13×`** over `cadical` and **`1.49×`** over `kissat` (`43.80 s` vs `93.20 s` / `65.17 s`). Because Bitwuzla's `cms` wrapper does not support `TIME_LIMIT_PER`/`configure_terminator`, our De-GIL coordinator enforces `budget_ms` externally via `select.poll` + clean child `SIGKILL`/respawn.
3. **KEPT — `kissat` on remaining pure `QF_BV` (Layer 2) & XOR-heavy (`>= 32` `BV_XOR` gates) non-`Kept` calls (Layer 1):** Cuts 54.7 s and 38.6 s Layer-1 CRC/XOR stragglers down to **`1.02 s` and `0.71 s` (`54×` faster!)** while keeping `L1_QFAUFBV_other` on `cadical` (zero regression). `Kept` (incremental) and `core()` (`PRODUCE_UNSAT_CORES`, unsupported by Kissat) remain on `cadical`.
4. **REJECTED — Global `PP_NORMALIZE=False`:** Although it sped up one 19 s `bvmul` outlier (`3.38 s`), on `SMALL 400 QF_BV` it regressed throughput **2.9×** (`9.9 s -> 28.6 s`, `11` timeouts vs `0`). Left at default `True`.

---

## 4. Stage 3 — De-GIL Layer-2 `_Worker` & Z3 4.16 Dispatch Fix

### 4.1 True Two-Process De-GIL `_Worker` (`tools/pare_x86_core/solver.py`)
- Replaced the GIL-serialized thread pair inside `_Worker` with a single-threaded `select.poll` supervisor (`_PARALLEL_WORKER`) managing two persistent OS helper subprocesses: `_BZ_CHILD` (Bitwuzla) and `_PEER_CHILD` (Z3 4.16 + lazy persistent `yices-smt2` processes).
- **Zero zombies / zero orphans:** Every helper and `yices-smt2` child sets Linux `PR_SET_PDEATHSIG(SIGKILL)` plus `RLIMIT_CORE=0`, `PR_SET_DUMPABLE=0`, and `RLIMIT_AS=MEMORY_LIMIT`. Killing `_Worker.process` (even via `SIGKILL`) immediately reaps the entire solver tree.
- **True parallel parsing & truthful timings:** Both children receive SMT2 payloads simultaneously via non-blocking `select.poll` pipes (`64 KB` chunks — zero pipe deadlock on multi-MB queries) and report independent monotonic `ms` timings (verified on live `hex` queries like `bz=12,115 ms` vs `peer=28.3 ms` instead of the old GIL-masked `z3=12,117 ms`).
- **Sound early `sat` cross-cancellation (both directions):** Neither solver's `sat` is trusted alone; the other solver must independently confirm `with_values(query, model)` before cancelling a busy peer. `PEER_SAT_GRACE = 0.25 s` and `GRACE = 0.25 s` prevent unnecessary Python subprocess respawns on fast `sat` queries.
- **100% existing test hook compatibility:** When unit tests monkeypatch `solver._WORKER` directly (`_WORKER != _DEFAULT_WORKER`), `_Worker` honors the patched script verbatim.

### 4.2 Z3 4.16 Tuning Results (`10 s` Cap, 0 Mismatches)
- **KEPT — `SolverFor(QF_A?(?:UF)?BV)` logic dispatch fix:** Cuts `L2_QFUFBV` from `10.08 s -> 7.06 s` (**`1.43×`**) and `L1_QFAUFBV_xor` from `1.34 s -> 0.92 s` (**`1.46×`**).
- **REJECTED — `sat.euf=true`:** Regressed `L2_QFUFBV` (`7.82 s` vs `7.06 s`) and caused 1 extra timeout on `L1_QFAUFBV_sat`.
- **REJECTED — `sat.threads=2` on `SolverFor("QF_BV")`:** Raised Z3 solver option errors (`24/24` errors on `SolverFor("QF_BV")`).

---

## 5. Stage 4 — Yices 2.8.0 Independent 2nd Solver Integration

Installed official SRI-CSL release **`Yices 2.8.0`** (`x86_64-pc-linux-gnu-static-gmp`, revision `1fbee54ad462`) at `~/.cache/evis-solvers/yices2/yices-2.8.0/bin/yices-smt2` (auto-discovered via `EVIS_YICES_BIN`, `PATH`, or `~/.cache/evis-solvers/yices2/*/bin/yices-smt2`).

### 5.1 Yices 2.8.0 vs Z3 4.16 on Pinned Open Dev-84 Queries (`10 s` Cap, 0 Mismatches)

| Category (`n`) | Z3 4.16 Baseline | Z3 4.16 Fixed Logic | Yices 2.8.0 `--delegate=kissat` | Yices 2.8.0 `--delegate=cadical` | Yices 2.8.0 Native |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `L2_QFBV_huge_unsat` (`24`, ≥300 KB) | `18/24`, `179.78 s` | — | **`24/24`, `24.95 s` (`7.2×`)** | `24/24`, `31.74 s` (`5.7×`) | `24/24`, `26.16 s` |
| `L2_QFBV_sat` (`18`, up to 1.1 MB) | `18/18`, `9.75 s` | — | **`18/18`, `0.23 s` (`42.4×`)** | **`18/18`, `0.23 s` (`42.4×`)** | `18/18`, `0.22 s` |
| `L2_QFBV_bvmul_unsat` (`18`) | `17/18`, `57.54 s` | — | `14/18`, `53.00 s` | **`14/18`, `45.03 s`** | `12/18`, `63.32 s` |
| `L2_QFBV_med_unsat` (`20`) | **`16/20`, `78.59 s`** | — | `12/20`, `98.23 s` | `13/20`, `91.82 s` | `12/20`, `100.51 s` |
| `SMALL 400 QF_BV` (sequential) | `391/400`, `23.67 s` (`59.2 ms/q`) | — | **`397/400`, `9.95 s` (`24.9 ms/q`, `2.4×`)** | — | `397/400`, `10.41 s` |
| `L2_QFABV` (`15`) | `15/15`, `17.73 s` | `17.11 s` | *(routed to Z3)* | *(routed to Z3)* | `15/15`, `2.52 s` |
| `L2_QFUFBV` (`15`) | `15/15`, `10.08 s` | `7.06 s` | *(routed to Z3)* | *(routed to Z3)* | `15/15`, `0.06 s` |

### 5.2 Empirical Routing Policy & Two Critical Real-World Fixes
1. **Guaranteed Disjoint SAT Backends:** Under `EVIS_SECOND_SOLVER=auto` (default), `route_query()` guarantees Bitwuzla and Yices2 NEVER share a SAT backend:
   - `Bitwuzla:cms` or `Bitwuzla:cadical` -> `Yices2:--delegate=kissat`
   - `Bitwuzla:kissat` -> `Yices2:--delegate=cadical`
   - All `QF_ABV`/`QF_UFBV`/`QF_AUFBV` queries -> `Z3 4.16` (`SolverFor(logic)`).
2. **Routing Threshold (`size >= 50 KB` under `auto`):** Live profiling on `hex`/`crc_frames` caught 24 `11 KB` PCLMULQDQ carry-less multiplication queries (`nxor=65`) where Z3 finished in `33 ms` while Yices2 burned its timeout. Restricting `auto` Yices2 routing to **`size >= 50_000`** pure `QF_BV` eliminated `100%` of `peer >= 3.5 s` outliers (`0` queries across all 6 straggler workloads!) while keeping the full **`6.8×–12.2×`** speedup on large SIMD/XOR queries.
3. **Bounded Soft-Cap Z3 Fallback (`6 s` for `>= 100 KB`, `4 s` otherwise):** If Yices2 ever hits its soft cap or errors, `_PEER_CHILD` kills `yices-smt2` immediately and hands the remaining budget to Z3 4.16 (`z3:fallback`) — zero lost proofs, zero 60 s stalls.
4. **Pluggable Configuration:** Controlled cleanly via `EVIS_SECOND_SOLVER=auto|yices2|z3`, `EVIS_BZ_SAT_SOLVER=auto|cadical|kissat|cms`, `EVIS_YICES_DELEGATE=auto|kissat|cadical|cryptominisat|native`, and `EVIS_YICES_BIN` — ready for dropping in additional SAT/SMT backends cleanly later.

---

## 6. Verification & Regression Suite Results

| Test Suite | Result | Notes |
| :--- | :---: | :--- |
| `tools/test_evis_w4_solver_speed.py` (stock Bitwuzla) | **PASS (`10/10`)** | Routing, disjoint SAT, De-GIL, early `sat`, `SIGKILL` cleanup, Yices2 mutants, lying-peer fail-closed, Layer-1 XOR & `CLOCK` parity |
| `tools/test_evis_w4_solver_speed.py` (staging `cms+kissat` Bitwuzla) | **PASS (`10/10`)** | Verified `cms`, `kissat`, and `cadical` live paths + fingerprints |
| `tools/test_evis_fast_solver.py Worker Shared Printing` | **PASS (`23/23`)** | Worker fault injection, fork safety, RLIMIT_AS/CORE, shared cache |
| `tools/test_evis_vec_cuts.py Fast` | **PASS (`7/7`)** | Model-confirmed early exit, lying solver, child/thread leak checks |
| `tools/test_evis_p11a_planner.py` | **PASS (`28/28`)** | `PROOF_SECONDS` timeout killing solver tree, pool & cache keys |
| `tools/test_evis_w3_plan_speed.py` | **PASS (`17/17`)** | Per-family AST import closure (`hints` isolation preserved!) |
| `tools/test_evis_w3_unrolled_limbs.py` | **PASS (`28/28`)** | 128 kernel proofs + 42 compiled functions + 228 mutants |
| `tools/test_evis_w3_simd_partition.py` | **PASS (`32/32`)** | Full partition proofs + timing |
| `tools/test_evis_w3_cc_nowrap_and_slp.py` | **PASS (`12/12`)** | CC nowrap + anti-SLP |
| `tools/test_pare_opt_hints.py` | **PASS (`38/38`)** | Full hints planner & Layer-1 solver tests |
| `tools/test_evis_walker_proofs.py` (`EVIS_TEST_TIER=fast`) | **69/70 PASS** | All 69 solver/proof/turn/upgrade tests pass; 1 pre-existing solver-mocked `Planner.test_what_needs_no_solver_comes_first[order]` failure unrelated to solvers |

### Installing the Verified `kissat + cms` Bitwuzla Extension into `simd-bridge`
The staging build at `/tmp/bitwuzla-cms-build/build/src/api/python/bitwuzla.cpython-312-x86_64-linux-gnu.so` (along with `/tmp/bitwuzla-cms-build/build/subprojects/cryptominisat-5.11.21/src/libcryptominisat5.so`) passed all W4 solver tests and delivered the full **`1.92×` end-to-end / `5.85×` SMT / `12.21×` `>= 50 KB`** cold-plan speedup with zero crashes or verdict mismatches. Once sibling Wave-4 tracks are quiet, it can be cleanly rebuilt with `--lto` and installed into `/home/micah/envs/simd-bridge/lib/python3.12/site-packages/` (copying `libcryptominisat5.so` with `$ORIGIN` RPATH) to activate Arm C globally by default.
