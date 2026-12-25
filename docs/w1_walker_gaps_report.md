# Wave 1: Refusal `"refuted"` vs `"timeout"` Diagnostics & Sparse-Stride Order/Gap Proofs for `walker` and `coldexit`

Branch: `feat/w1-walker-gaps` (base `1ff9490`)

## Summary

Two surgical upgrades with zero soundness compromise:

1. **Accurate `"refuted"` vs `"timeout"` refusal classification (`tools/evis_opt/vec.py`, `tools/pare_opt_x86_ext/coldexit_proofs.py`, `tools/pare_opt_x86_ext/walker_proofs.py`, `tools/test_evis_refusal_diagnostics.py`):**
   - `vec.refusal_stage(row)` previously checked timeout markers before checking solver verdicts, mislabeling counterexample refutations as `"timeout"` whenever another solver returned `unknown` or hit a budget limit (e.g. Bitwuzla `unknown` / timeout paired with Z3 `sat`, as on `cgmath_scene`).
   - Added structured + text verdict inspection (`_verdict_has`, `_solver_records`, `_has_sat`, `_has_timeout`) across the loop row, `details`, `turn_proof`, and all failed `proofs` entries.
   - `refusal_stage(row)` now emits **`"refuted"`** whenever **any** solver returned `sat` (or a counterexample/refutation is recorded), reserving **`"timeout"`** strictly for genuine solver budget expiry or structured `unknown` verdicts with zero `sat`.
   - Strict token matching (`_SAT_TOKEN`, `_REFUTED_WORD`, `_UNKNOWN_VERDICT`) avoids false positives on `unsat`, `uadd_sat`, `usub.sat`, `llvm.uadd.sat.i8`, `saturating`, `"not refuted"`, `"no counterexample"`, or English `"unknown"`.
   - Added `coldexit_proofs._remembered(...)` (used by both `coldexit_proofs` and `walker_proofs` solver-backed proofs) to record `bitwuzla_status` and `z3_status` on `proved: False` solver rows and persist them into `x86-ext-not`, while leaving `proved: True` rows, cache keys, and accepted plans completely untouched (`_context.py` required no changes; accepted `plan_sha256` `d5cc19f02165aede90bf8ccffa89572db35aff4cc3039482841097a88071654e` matches byte-for-byte cold and warm).

2. **Sparse-stride order & per-byte gap proofs for `walker` and `coldexit` (`tools/pare_opt_x86_ext/coldexit_proofs.py`, `tools/pare_opt_x86_ext/walker_proofs.py`, `tools/pare_opt_x86_ext/coldexit_planner.py`, `tools/pare_opt_x86_ext/walker_planner.py`, `tools/test_evis_walker_gaps.py`):**
   - Previously, `walker_proofs.order_queries` and `coldexit_proofs.order_queries` unconditionally called dense `proofs.order_queries`, which rejected sparse-stride turns (`"elements with gaps or twice"` at `proofs.py:899`) even though both LLVM lowering plugins (`evis_vec_lower.cpp`, `evis_vec_coldexit.cpp`) already emit scalar lane-by-lane stores/loads that respect inter-element gaps and clamp `turnsOf` to `FAR = 1 << 50` when `abs(stride) > 64`.
   - Added `_needs_strided_order(turn)` and `is_sparse(turn)` (plus `_without_cursors(turn)` in `walker_proofs` so loops with **both** a filtered cursor output and a sparse non-cursor output are handled cleanly).
   - **Order proofs:** `coldexit_proofs.order_queries` and `walker_proofs.order_queries` validate `0 < abs(stride) <= LONGEST_STEP` (`4096`) and delegate sparse / `FAR`-stride turns to `strided_proofs.order_queries`, proving in 64-bit modular arithmetic (with both Bitwuzla and Z3 `unsat`) that no two turns write the same byte (`own bytes`), no turn reads what an earlier or later turn writes (`loads of later turns`, `loads of earlier turns`), and no single turn writes the same byte twice. Dense turns retain `proofs.order_queries` unchanged.
   - **Block per-byte read/write/gap proofs:** Extended `_Watched` to track `writes` alongside `reads`. For sparse turns, `ran()` opens `AROUND` bounds (`word=1`, `writable=True`) on non-cursor streams, and `block_queries()` emits `coldexit_proofs.sparse_stream_claims(...)` mirroring `strided_proofs._questions`:
     - `reads of stream k`: every loaded byte lies within `strided_proofs.loaded(turn, k, w)` (exact loaded offsets, allowing LLVM-coalesced short intra-frame reads between loaded bytes only for `0 < stride <= 16`, never outside bounds or across negative/far strides).
     - `writes of stream k`: every stored byte lies strictly within `strided_proofs.together(strided_proofs.stored(turn, k), step, w)` (zero gap bytes ever writable).
     - `gaps of stream k`: every byte outside `writes_allowed` holds its exact initial value after the block finishes.
     - Applies `strided_proofs.Sums` canonicalization (with every algebraic identity verified as a `sums i` query by both solvers) on sparse blocks.
     - For `walker`, non-stream outputs (`acc_out`, `kept_out`, `masks`, `vals`) retain strict `other_written == other_promised` checking.
   - **Entrance, beside, plain & done turn limits:** Aligned `Check.plain()`, `beside_queries()`, `entrance_queries()`, and `walker_proofs.done_queries()` with `strided_proofs.most(turn)` (`1 << 50` for `abs(stride) > 64`, `1 << 56` otherwise), eliminating 64-bit `MOST * d` wraparound when `abs(stride) >= 128` and using multiplication-free `inside` decomposition for sparse/negative/far strides.
   - **Planner wiring & unchanged gates:** Added `coldexit_planner.static(job)` mirroring `walker_planner.static(job)` for fast static rejection of duplicate writes / invalid strides before spawning solver workers. All profitability gates (`>= 1.5x` / cost model), `WD-01` (`noundef`) checks, and dual-solver Bitwuzla+Z3 `unsat` obligations remain 100% intact.

## Adversarial Mutant & Soundness Verification (`tools/test_evis_walker_gaps.py`)

Every adversarial mutant below was tested against **both** `walker` and `coldexit` sparse blocks with `solver.decide(..., stop_early=False)` and asserted **`("sat", "sat")`** in **both Bitwuzla and Z3**:

| Mutant Category | Coverage (`coldexit` & `walker`) | Expected & Observed Verdict (Bitwuzla, Z3) |
| --- | --- | --- |
| 1-byte gap overwrite (constant write) | Positive stride (`+1`, `+11`), negative stride (`-1`, `-15`), far stride (`+63`) | `writes of stream k`: `("sat", "sat")`, `gaps of stream k`: `("sat", "sat")` |
| 1-byte silent-race gap read+writeback | Read gap byte `+63` and write back its exact original value | `reads of stream k`: `("sat", "sat")`, `writes of stream k`: `("sat", "sat")` |
| 1-byte gap store inside guarded `act:` path | Data-guarded (`stop`) sparse output; rollback stays `unsat` | `writes of stream k`: `("sat", "sat")`, `gaps of stream k`: `("sat", "sat")` |
| 1-byte shifted output field (`+4 -> +5`) | Compiled IR-to-x86 shift into inter-element gap | `writes of stream k`, `gaps of stream k`, `stream k byte 4`: all `("sat", "sat")` |
| Out-of-order writes (swapped lanes 0 & 1) | Exact same allowed bytes written, wrong lane order | `writes`/`gaps` `unsat`; `stream k byte 4` & `byte 20`: `("sat", "sat")` |
| Sparse order hazards | Cross-turn write overlap (`stride=2`), RAW/WAR (`stride=4`), within-turn duplicate write | `own bytes 0` & `loads of later/earlier turns 0`: `("sat", "sat")`; duplicate rejected statically |
| Refusal diagnostics integration | Real refuted mutant via `coldexit_proofs.block` & `walker_proofs.block` (cold & warm) | `bitwuzla_status="sat"`, `z3_status="sat"`, `vec.refusal_stage(...) == "refuted"` (even alongside a timeout flag) |

Positive end-to-end execution tests compiled and ran all 4 `coldexit` and 5 `walker` sparse loops (stride 12, 16, -16, 128, data-guarded + sparse output, in-place + fold, and simultaneous cursor + sparse output) inside dual-sided `PROT_NONE` guard-page `model_check.Arena` buffers with sentinel gap bytes verified bit-identical to scalar LLVM and 100% untouched.

## Verification

Environment: WSL2 `ml-workstation`, Python 3.12.16 (`/home/micah/envs/simd-bridge/bin/python3 -B`), `RUSTUP_TOOLCHAIN=nightly-2026-08-15`, every suite executed behind `tools/evis_slot.py --slots 2`:

| Suite | Result | Duration |
| --- | --- | ---: |
| `tools/test_evis_walker_gaps.py` (NEW) | **11/11 PASS** | 11.2 s |
| `tools/test_evis_refusal_diagnostics.py` | **20/20 PASS** | 1.9 s |
| `tools/test_evis_vec_walker.py` | **35/35 PASS** (29/37 IR + 12/18 Rust loops proved) | 115.0 s |
| `tools/test_evis_vec_coldexit.py` | **76/76 PASS** (312 proofs + Rust end-to-end) | 67.2 s |
| `tools/test_evis_p11a_planner.py` | **28/28 PASS** | 45.4 s |
| `tools/test_evis_planners_hardening.py` | **54/54 PASS** | 70.9 s |
| `machine.rules_digest()` import-order check | **PASS** (identical across 6 import orders) | < 1 s |

**Total: 224/224 tests passed, 0 failures, 0 skips.**

## Changed Files (Strictly Owned Only)

- `tools/evis_opt/vec.py`
- `tools/pare_opt_x86_ext/coldexit_proofs.py`
- `tools/pare_opt_x86_ext/walker_proofs.py`
- `tools/pare_opt_x86_ext/coldexit_planner.py`
- `tools/pare_opt_x86_ext/walker_planner.py`
- `tools/test_evis_refusal_diagnostics.py`
- `tools/test_evis_walker_gaps.py` (new)
- `docs/w1_walker_gaps_report.md` (new, copied to brain)
