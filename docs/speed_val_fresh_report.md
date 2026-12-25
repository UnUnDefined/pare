# Val-Fresh build scheduling

The supplied six-worker profile spent 1,883.8 of 2,156 seconds building and 267 seconds linking 576 layouts. The 1.8× validation and 3.5× C/C++ speedups remain targets. No full blind score was run or added to the Val-Fresh ledger.

## Scheduling

- Val-Fresh orders all uncached C/C++ translation units by decreasing source size, with `count` first for the same file. The last successful compile links its program in the original object order and publishes `.ready`. Build times include queue wait.
- Each compiler gets one prover at saturation. When fewer files remain, the scheduler divides the lane budget by the number of unfinished files and caps new allocations at the free slots. Running compilers keep their allocation.
- With six workers, C/C++ gets two and Rust gets four. Cargo runs `count` then `wall`, reclaiming the full budget for the next flavour if C/C++ has finished. Six Rust workers allow three dependency builds with two provers each. The final crate still gets the entire Rust budget.
- `train_cc.machinery()` keeps its cache, compiler environment and `cc_program` interface. Concurrent calls with the full budget share a pool. Single-worker calls run inline in the training runner’s existing pool. That runner still controls which programs it submits, so global ordering across the entire roster applies only to Val-Fresh.
- Val-Fresh links each missing program-folder and seed pair once with `lld --threads=1`. It stages all hard links before `builds.calm()` for 24 final orders or up to six dev orders. The final clock stays serial on CPU 0 by default.

## Verification

WSL2 `ml-workstation`, Python 3.12.16, `RUSTUP_TOOLCHAIN=nightly-2026-08-15`. Each run used the simd-bridge Python with `-B` on both sides of `tools/evis_slot.py --slots 2 --`.

| Suite | Result |
| --- | --- |
| `tools/test_evis_val_fresh.py` | 35 passed |
| `tools/test_evis_train_cc.py` | 18 passed |
| `tools/test_imports.py` | Both checks passed for 269 sources and 268 module imports |

The direct runs skipped one Val-Fresh test and three training tests because this worktree lacks a built plugin. The totals above include full reruns with the default plugin path redirected in memory to `../pare/target/evis/libevis.so` at the same base commit. Import discovery excluded the prohibited paths and one test importing a prohibited module. The import pool was capped at two.

For a byte comparison, the runner from `d738878` and the new runner built toy Rust, C and mixed C/C++ programs in separate temporary caches with two workers. All 12 cache keys and base binaries matched across revisions for `count` and `wall` in both plain and real-plugin builds. All 144 seeded wall binaries matched byte for byte (three programs × two arms × 24 seeds).
