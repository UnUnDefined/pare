# Vector planner refusal diagnostics

The arbiter result and `evis_plan.proofs.json` now expose `planner_refusals` separately from `arbiter_decisions`. Each row identifies the routed family, hook, module, function, header, source, width, origin and stage. The reason retains the planner or gate wording. Width is null before a width is known. Stages include `timeout`, `proof_failed`, `no_block`, `price_rejected`, `wd01_vetoed` and `llvm_vectorized`.

Ordinary, strided, reduction, walker, coldexit and dynout rows follow the existing routing and proof attempts. A failed width remains visible after a successful retry. The cache stores rows with negative verdicts or mixed results and reads legacy empty verdicts without re-solving. The key calculation is unchanged. The usual source digest still tracks edits. The cache's existing fingerprint checks take priority if a diagnostic cannot be safely reused.

The driver copies candidate lists, so the vector engine passes a context-local log to the next arbitration. The result owns the snapshot used at write time. A new compilation clears any unconsumed log. `plan.make` writes a companion for an empty plan. The existing CLI shortcut in `driver.plan` still returns before arbitration when **all** engines offer nothing.

## Plan comparison against d738878

I compiled the seven Infra5 Rust loops plus a byte add and a table lookup with libevis. I replayed the same surveys with the same underlying proof cache on the base and patched code. Both plan files matched byte for byte. Winners, candidate decisions, counts, evidence and HMACs matched. Cold and warm patched companions also matched byte for byte.

| Build | Winners | Refusal rows | Plan SHA-256 on both versions |
| --- | ---: | ---: | --- |
| wall64 | 5 | 6 | `156a43f2276e70b2e83b8eec601d0924dc1bf9c10f0b8c3f475c85ff97b618a2` |
| count | 6 | 4 | `7392f875efbcad576310b3bad29fe1e51cbfde59d1313ba137d15eda262738ec` |

## Verification

WSL2 `ml-workstation`, Python 3.12.16, `RUSTUP_TOOLCHAIN=nightly-2026-08-15`. Each suite ran through `/home/micah/envs/simd-bridge/bin/python3 -B tools/evis_slot.py --slots 2 -- /home/micah/envs/simd-bridge/bin/python3 -B`. The regression suites ran in a temporary checkout copy excluding blind paths. No planner or gate was replaced for the Rust comparison.

| Suite | Result |
| --- | --- |
| test_evis_refusal_diagnostics | 16/16 passed |
| test_evis_p11a_planner | 28/28 passed |
| test_evis_p11b_pool | 34/34 passed with development catalog fixture |
| test_evis_infra5 | 34/34 passed with development catalog fixture |
| test_evis_infra6 | 49/49 passed with cached development sources and a source-key fixture |
| test_evis_planners_hardening | 54/54 passed |
| test_evis_engine_b_planners_hardening | 55/55 passed |
| test_evis_arbiter_cli | 68/69 passed on both versions, no skips after verifying 29 legacy kernel proofs |

Without the excluded catalog, P11b reported 17 errors including subtests and cleanup, Infra5 reported 11 errors and Infra6 failed its nested smoke test. For P11b and Infra5 an in-memory catalog used the 84 workload names and splits from cached train, val and val2 programs, with placeholders for crate and result. Infra6 used `EVIS_INFRA6_CACHED_SOURCES=1` and its nested adapter test used the cached training package's source key. These runs do not validate the excluded manifests.

`Command.test_cache_places` failed identically at line 843 on both versions. Clearing proofs leaves `smt_v1.sqlite3.lock`. The cache-clear code is outside this change. Additional checks passed in `test_evis_c5b_fixes.Loud` (12), `test_evis_e2_adapters.Vec` (5) and three Wave G call-price and switch tests (unused benchmark imports stubbed).
