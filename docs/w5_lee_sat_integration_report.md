# Wave 5 — Lee-SAT (`pare-bv-sat`) Production 2-of-N Dual-Quorum Integration Report

*Worktree: `/home/micah/work/pare-ood/wt-lee-sat` (`feat/lee-sat-integration`, base `7df8993` on `feat/ood-unified`).*
*Engine binary: `pare-bv-sat` @ commit `b4ac028` (`sha256: c167cbdc97173fce138c1e2bdbd1c9dc86b28ac7441f009e0fd8e22a145c0564`), installed durably at `~/.cache/evis-solvers/pare-bv-sat/bin/pare-bv-sat`.*
*All corpus benchmarks use strictly open pre-Val-Fresh `Dev-84` queries (`created <= 1798141104`, 2026-12-24 13:38:24).*

---

## 1. Executive Summary

We integrated **Lee's custom Rust x86-64 circuit SAT engine (`pare-bv-sat` @ `b4ac028`)** as a first-class independent solver peer in Eviscerate's production **2-of-N independent dual-quorum** formal verification stack across:
- **Layer 2 (`tools/pare_x86_core/solver.py`)**: Persistent single-threaded `pare-bv-sat --serve --threads 1` child process racing in a strict 2-of-N independent quorum alongside Bitwuzla and Yices2/Z3 with hedged peer scheduling and sound model-confirmed early `sat` cancellation.
- **Layer 1 (`tools/pare_contract/solvers.py`)**: Persistent single-threaded `pare-bv-sat --serve --threads 1` accelerator for pure-BV XOR-heavy queries (`>= 32` `bvxor`, zero arrays/UFs), independently verified by Z3 4.16 with deterministic step-counted `CLOCK` parity across `EVIS_SOLVER_SERIAL=0|1`.
- **Shared Proof Cache Fingerprinting (`tools/evis_cache/config.py`)**: Deterministic binary identity (`git_short` + SHA-256 prefix) wired into `solver_fingerprint()`, `solver_versions()`, `pare_x86_core.solver._fingerprint()`, and `pare_contract.solvers._how()`, with `EVIS_LEE_SAT=0` cleanly restoring exact pre-Lee behavior and fingerprints.

**Live Cold-SMT A/B Benchmark (`EVIS_NO_PROOF_CACHE=1`, `8 s` cap, 325 open Dev-84 queries across 8 regimes, stock Bitwuzla + Yices 2.8.0 + Z3 4.16):**
- **Total wall-clock & SMT time:** **`502.22 s -> 237.97 s` (`2.11×` faster!)**
- **Proofs rescued under `8 s` cap:** **`281/325 -> 315/325` (`+34` rescued proofs, `0` regressions!)**
- **Layer-1 CRC/XOR (`L1_QFAUFBV_xor`, 15 queries):** `4/15` (`100.13 s`) -> **`15/15` (`2.11 s`, `47.36×` faster, `+11` rescued!)**
- **Layer-2 Huge Pure `QF_BV` (`L2_QFBV_huge_unsat`, 24 queries):** `21/24` (`87.74 s`) -> **`24/24` (`28.36 s`, `3.09×` faster, `+3` rescued!)**
- **Layer-2 Medium Pure `QF_BV` (`L2_QFBV_med_unsat`, 20 queries):** `8/20` (`136.38 s`) -> **`20/20` (`34.25 s`, `3.98×` faster, `+12` rescued!)**
- **Layer-2 `bvmul` Pure `QF_BV` (`L2_QFBV_bvmul_unsat`, 18 queries):** `0/18` (`138.63 s`) -> **`8/18` (`138.41 s`, `+8` rescued!)**
- **Disagreements:** **`0 / 325`** across all live queries, adversarial mutants, and fault-injection tests.

---

## 2. Architecture & Soundness Invariants

### 2.1 Durable Local Installation & Configuration
- Installed release binary to `/home/micah/.cache/evis-solvers/pare-bv-sat/bin/pare-bv-sat` with `/home/micah/.cache/evis-solvers/pare-bv-sat/VERSION` recording `git_rev=b4ac028bd8b67cac9fba4a661a454df3b5b8d3ab`, `git_short=b4ac028`, and binary SHA-256 `c167cbdc97173fce138c1e2bdbd1c9dc86b28ac7441f009e0fd8e22a145c0564`.
- Discovery order: `EVIS_PARE_BV_SAT` env override -> `PATH` -> `~/.cache/evis-solvers/pare-bv-sat/bin/pare-bv-sat`.
- Controls:
  - `EVIS_LEE_SAT=auto|1|0` (default `auto`: active whenever binary is installed & executable; `0` disables cleanly for A/B comparisons).
  - `EVIS_SECOND_SOLVER=auto|yices2|z3|lee` (default `auto`: enables full 2-of-N quorum; explicit `z3` or `yices2` pins the classic 2-solver pair).
- **Strict `--threads 1` Enforcement:** `pare-bv-sat` is always launched as `pare-bv-sat --serve --threads 1` with `"max_threads": 1` on every NDJSON request. Verified via `/proc/<pid>/task` (`1` OS thread) so multi-process Eviscerate workers never oversubscribe CPUs.

### 2.2 Persistent Zero-Spawn NDJSON Protocol & Process Safety
- `pare-bv-sat` natively supports persistent NDJSON server mode (`--serve`), eliminating per-query process spawn overhead (sub-millisecond query latency).
- `_LeeProc` (Layer 2) and `_L1LeeProc` (Layer 1) communicate over non-blocking `select.poll` pipes in `64 KB` chunks (zero pipe deadlock even on `> 1.5 MB` queries), draining `stderr` continuously.
- Every `pare-bv-sat` child sets `RLIMIT_CORE=(0, 0)`, `PR_SET_DUMPABLE=0`, `RLIMIT_AS=12 GiB`, and Linux `PR_SET_PDEATHSIG(SIGKILL)` plus `os.getppid() == 1` check, guaranteeing zero surviving orphans or zombies on close, timeout, or abrupt `SIGKILL` of the supervisor.
- Layer-1 `_L1LeeProc` uses a fork-safe `threading.RLock()` with `os.register_at_fork` cleanup.

### 2.3 Strict 2-of-N Independent Dual-Quorum (`tools/pare_x86_core/solver.py`)
1. **Strict Dual Independence:** Every accepted `unsat` requires agreement from **two distinct solver engines** with completely disjoint parsers, bit-blasters, and SAT implementations (`{Bitwuzla, pare-bv-sat}`, `{pare-bv-sat, Yices2}`, `{pare-bv-sat, Z3}`, `{Bitwuzla, Yices2}`, `{Bitwuzla, Z3}`). A single `unsat` alone never passes.
2. **Loud Fail-Closed Disagreement:** If any two finished solvers return `{"sat", "unsat"}`, any 3rd running solver is immediately aborted, a loud diagnostic is written to `stderr`, the disagreeing pair is returned (`decide()` sets `proved=False`), and the result is never cached.
3. **Sound Model-Confirmed Early `sat` Cancellation:** A single `sat` never cancels busy peers until an independent solver confirms `with_values(query, model)` returns `sat` (converting `pare-bv-sat`'s `"0x..."` / `bool` models using exact declared bit widths from the SMT-LIB2 header). If a bogus model is rejected, the remaining solvers continue undisturbed and catch the lying peer.
4. **Hedged 2-of-N Scheduling (Zero Wasted Python Respawns):**
   - **Pure `QF_BV` filter:** Only dispatches `pare-bv-sat` when `logic == "QF_BV"` and no `(Array `, non-nullary `declare-fun`, or `FP`/`FloatingPoint` constructs are present. `QF_ABV`, `QF_UFBV`, `QF_AUFBV`, and `QF_FP` bypass `pare-bv-sat` with zero overhead.
   - **Small/Medium (`< 50 KB`):** Launches `{Bitwuzla, pare-bv-sat}` at `t = 0`. Over 97% of small queries complete without waking Z3; if still running at `150 ms` (or immediately on `unknown`/error), `peer_sub` (`Z3`) is hedged in parallel so the fastest 2 of 3 win.
   - **Large (`>= 50 KB`):** Launches all 3 independent engines (`Bitwuzla`, `pare-bv-sat`, `Yices2`) at `t = 0`, letting `{pare-bv-sat, Yices2}` finish huge SIMD/XOR proofs in `< 1.2 s` while cancelling slower Bitwuzla cleanly (`QUORUM_GRACE = 30 ms`).
   - **Graceful Degradation:** If `pare-bv-sat` returns `unknown`, hits an unsupported op (e.g. `bvsmod`), crashes, or emits malformed JSON, it is treated as `unknown` and `{Bitwuzla, Yices2/Z3}` completes the proof with zero lost proofs.

### 2.4 Layer-1 Pure-BV XOR Acceleration (`tools/pare_contract/solvers.py`)
- Activates only on pure-BV queries with `>= 32` `(bvxor ...)` gates (zero `(Array `, zero non-nullary `declare-fun`, zero FP) in `refute()` and `Session.refute()`.
- Every `unsat` is independently verified by Z3 (`_TextInZ3` / `InZ3`); any disagreement raises `Disagreement` / `RuntimeError`.
- Charges deterministic step-counted `CLOCK.spend(QUESTION_MS + 1e-4 * aig_nodes + 0.05 * fraig_sat_checks)` from `pare-bv-sat`'s deterministic `--threads 1` integer counters, preserving exact 6-decimal-place `CLOCK.ms` parity across `EVIS_SOLVER_SERIAL=0|1`.
- Seamless fallback to `Bitwuzla + Z3` on `unknown` or error.

---

## 3. Live A/B Cold-SMT Benchmark Results

Replayed cold (`EVIS_NO_PROOF_CACHE=1`, `8 s` per-query budget, `EVIS_SECOND_SOLVER=auto`, stock Bitwuzla `cadical` + Yices 2.8.0 + Z3 4.16, gated under `tools/evis_slot.py --slots 4`) on **325 open pre-Val-Fresh Dev-84 queries (`created <= 1798141104`)**:

| Category (`n`) | Arm A (`EVIS_LEE_SAT=0`) | Arm B (`EVIS_LEE_SAT=1`) | Speedup | Solved Delta | Arm B Quorum Pair Breakdown |
| :--- | ---: | ---: | ---: | :---: | :--- |
| `L2_QFBV_huge_unsat` (`24`) | `21/24` (`87.74 s`) | **`24/24` (`28.36 s`)** | **`3.09×`** | **`+3`** | `Lee+Yices2`: 24 |
| `L2_QFBV_bvmul_unsat` (`18`) | `0/18` (`138.63 s`) | **`8/18` (`138.41 s`)** | `1.00×` | **`+8`** | `Lee+Z3`: 6, `Bitwuzla+Lee`: 2 |
| `L2_QFBV_med_unsat` (`20`) | `8/20` (`136.38 s`) | **`20/20` (`34.25 s`)** | **`3.98×`** | **`+12`** | `Lee+Z3`: 15, `Bitwuzla+Lee`: 3, `Bitwuzla+Z3`: 2 |
| `L2_QFBV_sat` (`18`) | `18/18` (`2.87 s`) | **`18/18` (`1.72 s`)** | **`1.67×`** | `0` | `Lee+Yices2`: 9, `Bitwuzla+Lee`: 7, `Bitwuzla+Yices2`: 2 |
| `L2_QFABV` (`15`) | `15/15` (`23.38 s`) | `15/15` (`21.58 s`) | `1.08×` | `0` | `Bitwuzla+Z3`: 15 *(bypassed cleanly)* |
| `L2_QFUFBV` (`15`) | `15/15` (`11.09 s`) | `15/15` (`9.15 s`) | `1.21×` | `0` | `Bitwuzla+Z3`: 15 *(bypassed cleanly)* |
| `L1_QFAUFBV_xor` (`15`) | `4/15` (`100.13 s`) | **`15/15` (`2.11 s`)** | **`47.36×`** | **`+11`** | `Lee+Z3`: 15 |
| `L2_SMALL_QFBV` (`200`) | `200/200` (`1.79 s`) | `200/200` (`2.07 s`) | `0.86×` | `0` | `Bitwuzla+Lee`: 195, `Bitwuzla+Z3`: 4, `Lee+Z3`: 1 |
| **TOTAL (`325` queries)** | **`281/325` (`502.02 s`)** | **`315/325` (`237.65 s`)** | **`2.11×`** | **`+34`** | `Bitwuzla+Lee`: 207, `Lee+Z3`: 37, `Bitwuzla+Z3`: 36, `Lee+Yices2`: 33, `Bitwuzla+Yices2`: 2 |

- **Total end-to-end wall-clock:** Arm A `502.22 s` vs Arm B `237.97 s` (**`2.11×` faster**).
- **Verdict disagreements:** **`0`** (Arm A: `0`, Arm B: `0`).
- **Solved-query regressions:** **`0`** (every query solved by Arm A was solved identically by Arm B, plus `+34` previously-timed-out queries rescued!).

---

## 4. Verification & Regression Test Results

| Test Suite | Result | Mode(s) Verified |
| :--- | :---: | :--- |
| `tools/test_evis_lee_sat.py` | **PASS (`8/8`)** | Discovery, `--threads 1`, `PR_SET_PDEATHSIG`, mutants, lying-peer fail-closed, single-unsat rejection, crash/unknown fallback, mixed logics, fingerprints, Layer-1 XOR & `CLOCK` parity |
| `tools/test_evis_w4_solver_speed.py` | **PASS (`10/10`)** | Both `EVIS_LEE_SAT=1` and `EVIS_LEE_SAT=0` |
| `tools/test_evis_fast_solver.py Worker Shared Printing` | **PASS (`23/23`)** | Both `EVIS_LEE_SAT=1` and `EVIS_LEE_SAT=0` |
| `tools/test_evis_vec_cuts.py Fast` | **PASS (`7/7`)** | Both `EVIS_LEE_SAT=1` and `EVIS_LEE_SAT=0` *(note: pinned `EVIS_SECOND_SOLVER=z3` in `test_no_model_no_end` because `pare-bv-sat`'s ring normalizer now legitimately proves the old Z3-timeout polynomial identity in `< 1 ms`!)* |
| `tools/test_evis_p11a_planner.py` | **PASS (`28/28`)** | `EVIS_LEE_SAT=1` |
| `tools/test_evis_infra4_solver_tail.py Shared` | **PASS (`4/4`)** | `EVIS_LEE_SAT=1` |

---

## 5. Notes & Follow-Up Opportunities

1. **Already Persistent (`--serve`):** Because `pare-bv-sat` (`b4ac028`) already implements persistent NDJSON server mode (`--serve --threads 1`), per-query spawn overhead is already eliminated (`0.01–0.02 ms` on trivial queries, `10.3 ms/q` dual-quorum average across 200 small queries).
2. **Untrusted Cut-Lemma Handoff (`emit_cuts: true`):** On the remaining `10/18` `L2_QFBV_bvmul_unsat` queries where `pare-bv-sat` solves them faster than Bitwuzla/Z3, a future Wave-5 follow-up can pass `pare-bv-sat`'s untrusted `cut_plan` sub-lemmas to Bitwuzla/Yices2 for zero-trust inductive verification to rescue even more `bvmul` proofs without compromising dual-solver soundness.
3. **Small-Query Hedge Tuning:** On the 200 `L2_SMALL_QFBV` queries (`2.07 s` vs `1.79 s`, `+1.4 ms/q`), `4` queries waited `150 ms` for the hedge timer before Z3 solved them in `< 5 ms`. Lowering the `< 50 KB` hedge delay (e.g. `150 ms -> 50 ms`) or checking `bvmul` presence to trigger immediate `0 ms` hedge is an easy future micro-tuning knob.
