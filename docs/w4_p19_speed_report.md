# P19 planner and benchmark infrastructure

Base `eacdb59`, branch `feat/w4-t6-p19`. All measurements below use private fixtures on `ml-workstation` with Python 3.12.16. No corpus score or end-to-end speedup was measured.

| Change | Observed result |
| --- | --- |
| P19b | Two cold bitbuf searches, zero on a target and IR change, one after editing one function's offset. The cached candidate picked up the current IR. A changed contract also missed. |
| P19c | Weights 700, 555, 390 give train, val, val2 three, two, one workers. Allocations used the whole budget for 1–64 workers and 1–6 jobs. Three parallel fixture plans and their evidence files matched the serial bytes. |
| P19d | On a private four-slot gate with legacy locks, a two-slot fast job passed an exclusive waiter aged 600 seconds while two slots were held. After the holder exited, a second fast job waited until after exclusive execution. |
| P19e | Six workers gave successive active wrappers 6, 3, 2 at launch and the lone tail 6. A single-worker budget stayed at 1. Failed runs removed their entries and the next wrapper reclaimed a killed process's entry. |
| Lock diagnostics | The CLI fixture produced two empty duplicate skips. Normalization removed both, retained six distinct or explained skips and preserved the applied entry and plan. |

## Implementation limits

- Bitbuf keys use the planner's validated module, IR and hook join. The normal per-function cache still tracks contracts, callees, solver versions, code, costs and plugin inputs.
- The driver asks engines serially and temporarily replaces module functions. The standalone planner forks the ordered vector and sequential engines together. Hints run in the parent so the existing timeout observer sees them. Sequential planning can reclaim completed hint workers. Running phases cannot resize. A single worker, a threaded caller or an absent hint survey uses the original path.
- Use `--fast --slots 2` for short builds. This opt-in uses normal capacity, with a 45-second CLI limit. The existing extra lane is separate. An already-running older gate will keep its original reservations.
- Rust shares are snapshots. A later arrival cannot shrink a running wrapper's allocation, so their sum can temporarily exceed the launch budget. With `--only`, the evis arm uses the selected library and owner packages plus `workloads_fresh`. Unrelated dependencies still compile with rustc. Filtered builds have distinct cache keys. The C/C++ path already selects whole programs and their translation units.

## Duplicate origin

At the base revision, `llvm-plugin/evis/evis_seq_vec_prefix.cpp:1399` writes the detail record at lines 1480–1498 (`applied` at 1485, `why` at 1494, no `action`). The same lowering reports success through `llvm-plugin/evis/evis_plugin.cpp:502` and `:213`. In `tools/evis_cli/driver.py:449–452`, the lock writer drops the detail schema and applied flag, then groups every missing action under skipped. Val-Fresh now atomically cleans matching empty duplicates before publishing its own build. Standalone CLI locks and previously published builds are outside this fix.

## Verification

The shared gate ran each suite with `/home/micah/envs/simd-bridge/bin/python3 tools/evis_slot.py --slots 2 --` and the same interpreter. The new file passed **16/16** in 2.379 s. Existing selections passed **126/130**.

| Existing suite | Selection | Passed |
| --- | --- | ---: |
| `test_evis_slot.py` | All | 39/39 |
| `test_evis_slot_and_cache_hardening.py` | Depth, Stop, State | 25/25 |
| `test_evis_e2_adapters.py` | Cache, Context, Hints, Seq, Command | 37/37 |
| `test_evis_wg0b_dev84_speed.py` | Planning.test_the_shares | 1/1 |
| `test_evis_val_fresh.py` | Workers, Compilation, Orders, two Rust wrapper plumbing tests | 11/12 |
| `test_evis_w3_plan_speed.py` | RodataStripping, CompiledBlockBytesCacheKey, hints isolation, AST coverage, Dev84WorkerRebalancing | 13/16 |

The Track 5 suite here is `test_evis_w3_plan_speed.py`. Its tree-copy test was excluded to keep the run scoped. Lines 560, 566 and 579 assert the superseded weights or the old 2/2/2 allocation. The Rust fixture at `test_evis_val_fresh.py:664` expects fixed 2/2 for dependencies. It observed 6/3 at successive launches, 6 for the driver and 1 throughout the single-worker run. These four assertions remain in unowned files.
