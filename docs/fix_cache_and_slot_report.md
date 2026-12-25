# Cache and slot verification

Verified locally on `feat/fix-cache-and-slot-infra` from base `06f521464cc1`. All **143 tests passed** with no failures, errors or skips.

| Suite in `tools/` | Passed |
| --- | ---: |
| `test_evis_slot_and_cache_hardening.py` | 55 |
| `test_pare_x86_audit.py` | 22 |
| `test_evis_infra6.py` | 49 |
| `test_evis_p10a_hints_cache.py` | 17 |

## What changed

- **Slot gate.** An incoming `EVIS_SLOT_DEPTH` above 8 exits 2 before locking or launching. The limit can only be lowered. Bounded tests also dropped both the counter and ticket. The gate recovered the active parent from PID and start time. It reclaims dead leases, handles a replaced lock, forwards signals to detached workers and reaps adopted children. After SIGKILL, discovery outside recorded process groups depends on a readable ticket.
- **Cache.** Atomic publication protects artifacts and blobs. The key is synced before publication. An empty key disables caching until an operator restores or removes it. Empty SQLite files initialize normally. Quarantine requires two processes, an exclusive repair lock and a failed integrity recheck. Writers revalidate conflicting rows inside the transaction. Tests covered WAL with a 60 s busy timeout, a shortened timeout for forced contention, 12 concurrent clients and 40 killed writers.
- **Runner and audit.** Cancellation stops suites and their workers. The runner ignores corrupt timings and reports stale selectors. Audits reject missing builds, invalid revisions, empty selections, repeated crashes and wrong scan results. Reports and stamps publish atomically. The CRC test builds the default plugin on demand.

## Verification conditions

Each suite ran separately with `RUSTUP_TOOLCHAIN=nightly-2026-08-15-x86_64-unknown-linux-gnu` and `python3 tools/evis_slot.py --slots 2 -- /home/micah/envs/simd-bridge/bin/python3 -B tools/<suite> -v`.

Infra6 used `EVIS_INFRA6_CACHED_SOURCES=1` and read-only generated development fixtures, covering 84 workloads in each of two builds. A temporary Python import and file guard denied restricted catalog access for Infra6 and hints. The nested adapter exercised its unavailable-survey path. Its 51 tests ran sharded and whole and are excluded from the totals above.

Of 70 Train functions, runtime checks agreed on 52, lacked inputs for 1, left 10 unsupported and timed out on 7. Of 26 proof attempts, 15 succeeded, 9 were unsupported and 2 timed out. No disagreement or refutation was reported for the original functions.
