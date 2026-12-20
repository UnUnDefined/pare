# Blind Rust library evaluation

**Zero automatic replacements across three repositories.** The frozen scanner analyzed 1,226 natural loops in four public libraries and found ten single-delimiter loops. All ten were internal to Needletail. The 51-certificate inventory has no matching single-delimiter leaf. No eligible call boundary reached the linker, so there is no paired throughput result, speedup, tie, or linked Pare leaf to audit on this set.

## Freeze and inputs

Pare commit `58f6de4988d14d963120d2339e3ac5d34d43f388` froze the compiler, the store, the development snapshot and stories15M before cloning. All three predeclared projects built on the pinned nightly, so no substitution was needed. The evaluation added a [driver](heldout_eval.py) and evidence only. The source, tool and certificate trees remained byte-identical to the freeze. SHA-256 checks of both release binaries also passed after scanning.

| Repository | Shallow checkout | Library packages | Reproduction lock |
|---|---|---|---|
| [BurntSushi/rust-csv](https://github.com/BurntSushi/rust-csv/tree/05612e87e6e92910d40d7214b70952b8434fef9b) | `05612e87e6e92910d40d7214b70952b8434fef9b` | csv-core 0.1.13, csv 1.4.0 | [Cargo.lock](heldout_evidence/rust-csv.lock) |
| [onecodex/needletail](https://github.com/onecodex/needletail/tree/e91d6f1849829f23e4422c370f209d619017b025) | `e91d6f1849829f23e4422c370f209d619017b025` | needletail 0.7.4 | [Cargo.lock](heldout_evidence/needletail.lock) |
| [RoaringBitmap/roaring-rs](https://github.com/RoaringBitmap/roaring-rs/tree/59b856672f0b3745e37c40326e0ffc46f7a98a3c) | `59b856672f0b3745e37c40326e0ffc46f7a98a3c` | roaring 0.12.0 | [Cargo.lock](heldout_evidence/roaring-rs.lock) |

None of the clones shipped a root Cargo.lock. The driver copied each workspace into Pare's ignored target directory, generated its lock there, and compiled unmodified sources with the release profile and default features. Each upstream checkout had empty `git status --porcelain` and an empty diff before and after evaluation.

## Cold discovery

The library links below contain raw findings, symbol names, blocks, IR digests, automatic entries, law records and release test counts. The width columns use the frozen scanner's 256-bit, 128-bit and scalar classifications. They describe IR widths. Actual CPU instructions were not measured. Scan time is the internal `pare-ir` reading and analysis time. Wall time includes the entire pinned `cargo pare scan` invocation, including Cargo and Python startup. Library compilation and the separate automatic matching pass are excluded.

| Library | LLVM IR bytes | Functions | Scan ms | Wall ms | Loops | AVX2 | SSE2 | Scalar | Findings | Z3 laws | Wraps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [csv-core](heldout_evidence/csv-core.json) | 882,080 | 26 | 1.329 | 126.563732 | 22 | 0 | 0 | 22 | 0 | 0 | 0 |
| [csv](heldout_evidence/csv.json) | 2,027,351 | 72 | 2.202 | 78.965514 | 37 | 0 | 0 | 37 | 0 | 0 | 0 |
| [needletail](heldout_evidence/needletail.json) | 3,401,272 | 135 | 5.044 | 88.125917 | 82 | 17 | 1 | 64 | 10 | 0 | 0 |
| [roaring](heldout_evidence/roaring.json) | 8,361,885 | 329 | 23.093 | 108.826960 | 1,085 | 261 | 29 | 795 | 0 | 0 | 0 |
| Total | 14,672,588 | 562 | 31.668 | 402.482123 | 1,226 | 278 | 30 | 918 | 10 | 0 | 0 |

Each package had a fresh process and absent law cache. OS page caches were left alone. The two CSV libraries together accounted for 2,909,431 bytes, 59 scalar loops and 3.531 ms of internal scan time. The timer values are single observations. The frozen memoized Z3 pass received **zero** fold expressions, so there were no queries, cache hits, timeouts, proved merges, absorbers or other algebraic laws.

## Every finding and miss

Both CSV libraries and Roaring yielded no recognized classes. Needletail yielded only `bytes:find_first_delim1`. Each cell below represents one scalar, one-byte-per-iteration early exit. The first column of findings uses block `bb23.i.i` and the second uses `bb23.i.i.i.i.i`.

| FASTQ reader over stdin | get_error_pos | FastxReader::next |
|---|---|---|
| XZ | space (32) | LF (10) |
| bzip2 | space (32) | LF (10) |
| multi-gzip | space (32) | LF (10) |
| Zstandard | space (32) | LF (10) |
| Uncompressed | space (32) | LF (10) |

The local cost gate marked all ten actionable. The enclosing error-position definitions are `internal fastcc void` and the reader methods are `internal void`. They include work beyond the search. No three- or four-delimiter reinterpretation, pinned adapter, shadow edits or held-out-specific code was used. A lack of matches in these library IR files does not rule out opportunities in downstream monomorphizations, alternate features or other compiler versions.

## Upstream release tests

All four packages ran the full upstream release suite independently of replacement eligibility. These are native correctness checks. No wrapped test count or performance ratio is inferred from them.

| Library | Passed | Failed | Ignored | Exit |
|---|---:|---:|---:|---:|
| csv-core | 102 | 0 | 0 | 0 |
| csv | 321 | 0 | 21 | 0 |
| needletail | 61 | 0 | 0 | 0 |
| roaring | 716 | 0 | 3 | 0 |
| Total | 1,200 | 0 | 24 | |

The first CSV release invocation had 142 passes and 41 failures before doctests. Its [example helper](https://github.com/BurntSushi/rust-csv/blob/05612e87e6e92910d40d7214b70952b8434fef9b/tests/tests.rs#L362-L376) walks the executable's ancestors for a directory named `debug`. The retry used an isolated target directory ending in `debug` with `examples` pointing to its `release/examples` subdirectory. All executables still used the release profile. No source or manifest changed. The table counts the complete retry once.

## Reproduction

Use the report commit and an empty `target/heldout` directory. Run from the Pare repository root in WSL2 on x86-64 Linux. The original host used an i9-14900K, CPU 0, rustc 1.99.0-nightly d453bdd8f, Cargo eb98b54bc, Python 3.12.16 and Z3 4.16.0. Use a fresh sibling directory for the three shallow checkouts. If a default branch has moved, fetch the listed SHA with depth 1 and check it out detached before running the driver.

```sh
export PATH="/home/micah/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-08-15 BENCH_CPU=0
mkdir -p ../heldout
git clone --depth 1 https://github.com/BurntSushi/rust-csv.git ../heldout/rust-csv
git clone --depth 1 https://github.com/onecodex/needletail.git ../heldout/needletail
git clone --depth 1 https://github.com/RoaringBitmap/roaring-rs.git ../heldout/roaring-rs
git diff --exit-code 58f6de4988d14d963120d2339e3ac5d34d43f388 -- src tools certs
cargo build --release --locked --bin pare-ir --bin pare-rustc --bin cargo-pare
python3 benchmarks/ood_real_projects/heldout_eval.py
```

The driver checks revision and cleanliness, reuses the exported dependency locks, and runs `cargo rustc --release --locked --lib -p PACKAGE -- --emit=llvm-ir,link -Ctarget-cpu=native` in a private workspace with one output directory per library. It invokes `cargo pare scan` on that directory with an independent cache and a 3,000 ms per-fold budget, then `pare_wrap_gen.py --auto` on the identical IR with native CPU flags. Both steps use `taskset -c 0`. The driver runs `cargo test --release --locked -p PACKAGE` separately. Existing completed scans are reused when resuming the same run. Reproduction writes fresh timing and test evidence to `heldout_evidence/`, so use a disposable Pare checkout to preserve the published observations.
