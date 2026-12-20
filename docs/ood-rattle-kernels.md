# Verified AVX2 kernels for byte scans, DNA, dot products and max

[The standalone delta](../certs/ood_certs_delta.json) contains ten linked symbols and nine distinct code sequences. Two keys upgrade the old dot products. The old and new u7 names have the same instruction bytes and bridge statement. Both were linked and checked independently. The base certificate files are unchanged.

## Calling contracts

Use Linux x86-64 SysV and check AVX2 before dispatch. Hamming also requires POPCNT. The delta gives the exact argument order and widths. The caller supplies valid ranges for the indicated counts, with writable memory for each destination. The Rattle bridges specify address bounds, stack layout and memory conditions. These are kernel certificates. Selecting them for a source loop, proving that loop meets their preconditions and deciding when to dispatch are separate integration steps.

* `scan:prefix_add_u8_s1` through `s4` take a mutable pointer and a byte count. At index `i >= s`, add the **decoded** byte at `i - s` modulo 256. All four kernels process a partial last pixel. For the exact [png 0.18.0 Sub implementation](https://docs.rs/crate/png/0.18.0/source/src/filter.rs) on a buffer with an incomplete pixel, pass `len - len % s`. On a valid PNG row that is just `len`. The test checks this convention, the full recurrence and a zero-padded PNG row separately for every length from 0 through 515 at 32 offsets. Each 16-byte block uses VPALIGNR with a zero operand and VPADDB at doubling distances. VPSHUFB selects the incoming channel sums for the next block. In RGB the selector cycles through lanes 13, 14 and 15.
* `lut:iupac_revcomp_u8` takes **source first**, then disjoint destination and byte count. The old `lut:dna_revcomp` has different semantics and argument order. The new transform masks with 0xd0 to classify the two ASCII ranges, looks up XOR deltas in two 16-byte tables and preserves case. U, nonletters and high-bit bytes pass through. AnTT checks every byte with `eq_of_all_below`. Z3 independently checked the formula. The Rust test runs [bio 3.0.0 revcomp](https://docs.rs/crate/bio/3.0.0/source/src/alphabets/dna.rs) on every octet in every vector lane and in the scalar tail.
* `bytes:hamming_u8` accepts two readable pointers and one common byte count. Four equality masks and POPCNT count equal positions per 128 bytes. Subtracting the total from the length gives the exact number of unequal positions. The test calls [bio 3.0.0 hamming](https://docs.rs/crate/bio/3.0.0/source/src/alignment/distance.rs).
* `ai:dot_u8_i8_i32` accepts all u8 values. **Both u7 keys require every left-hand byte to be at most 127.** Only then does the proof exclude saturation in VPMADDUBSW. The result wraps modulo 2³². The u8 loop processes 64 elements per iteration and cleans up 32 using two widened vectors. The u7 loop processes 128 and can repeat its one-vector cleanup three times. Both leave fewer than 32 scalar products.
* `reduce:max` accepts a u32 pointer, element count and initial u32. Empty input returns the initial value. The vector loop combines 128 words with VPMAXUD and can exit when any stripe reaches `u32::MAX`.

## Verification

The pinned upstream is `3237c1496bb7566637d2bacf51c67d8c984d4e56`. The AnTT front end admitted all ten bridges with `0 rejected, 0 with holes`. Every replay reported `kernel: new`, `kernel: proved`, `axioms: none` and `passed`. The project enables the native extensions `nat,char,string`. The model, enabled native extensions, binary extraction and execution environment remain part of the trust assumptions.

| Checker | SHA-256 |
| --- | --- |
| antt | `8c618d405cd4e29b3361215f5a753d8efbc207cee8b44ddf6f44396640abc692` |
| antt-core | `07241d4bc08dd594f9d24d0646826a98d1ddaaa26446ed61cb20d95763942238` |

Each positive check compares the extracted executable symbol with Rattle assembly. The bridge statement includes the literal extracted byte list. Semantic controls exclude the bridge during replay so a byte mismatch cannot explain the rejection. Each ELF control flips the final symbol byte in memory, re-extracts the damaged symbol and checks the encoding theorem. All 72 mutations were refused by the front end and by each core kernel. No mutated ELF was executed.

| Key | Bytes | Core items | Rejected mutations | Differential cases | Guard-page cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ai:dot_u7_i8_i32` | 265 | 7362 | 7 | 17159 | 1204 |
| `ai:dot_u7_i8_vpmaddubsw` | 265 | 7362 | 7 | 17159 | 1204 |
| `ai:dot_u8_i8_i32` | 273 | 7363 | 7 | 17159 | 1204 |
| `bytes:hamming_u8` | 181 | 7401 | 6 | 33571 | 1204 |
| `lut:iupac_revcomp_u8` | 333 | 6816 | 6 | 16768 | 1204 |
| `reduce:max` | 387 | 6824 | 7 | 22625 | — |
| `scan:prefix_add_u8_s1` | 170 | 6776 | 8 | 17028 | 1204 |
| `scan:prefix_add_u8_s2` | 160 | 6779 | 8 | 17028 | 1204 |
| `scan:prefix_add_u8_s3` | 180 | 6779 | 8 | 17028 | 1204 |
| `scan:prefix_add_u8_s4` | 150 | 6778 | 8 | 17028 | 1204 |

## Native comparisons

One serial run on an Intel Core i9-14900K in WSL2, pinned to logical CPU 8, used rustc 1.99.0-nightly (d453bdd8f, LLVM 23.1.0) with `--edition=2024 -C opt-level=3 -C target-cpu=native`. The numbers are medians in nanoseconds per call. Each ratio divides unrounded native time by kernel time. These are hot-buffer microbenchmarks. Inputs and outputs are allocated before timing. Application throughput and the cost of validating the u7 input range are outside these measurements.

The byte and dot benchmarks rotate execution order over 12 samples with black-boxed inputs and outputs. PNG uses the crate's Sub function forced inline with a constant stride and 4,096 pixels. A second baseline directly indexes the preceding decoded byte. Rustc emitted VPADDB for RGBA. The reverse-complement baseline uses the upstream table with initialization hoisted and a preallocated destination. Hamming uses the upstream iterator. Dots use a native wrapping multiply-add loop with a runtime length.

| Kernel | Elements | Native ns | Pare ns | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `dot_u7_i8_i32` | 32 | 2.387 | 1.972 | 1.2102× |
| `dot_u7_i8_i32` | 288 | 14.274 | 3.696 | 3.8624× |
| `dot_u7_i8_i32` | 2048 | 100.424 | 16.946 | 5.9260× |
| `dot_u7_i8_i32` | 65536 | 3208.867 | 841.065 | 3.8152× |
| `dot_u7_i8_i32` | 2097152 | 103020.008 | 55712.406 | 1.8491× |
| `dot_u7_i8_vpmaddubsw` | 32 | 2.458 | 2.070 | 1.1876× |
| `dot_u7_i8_vpmaddubsw` | 288 | 14.529 | 3.792 | 3.8316× |
| `dot_u7_i8_vpmaddubsw` | 2048 | 101.106 | 17.451 | 5.7938× |
| `dot_u7_i8_vpmaddubsw` | 65536 | 3231.926 | 839.846 | 3.8482× |
| `dot_u7_i8_vpmaddubsw` | 2097152 | 103024.891 | 64913.555 | 1.5871× |
| `dot_u8_i8_i32` | 32 | 2.365 | 2.048 | 1.1548× |
| `dot_u8_i8_i32` | 288 | 14.298 | 7.221 | 1.9801× |
| `dot_u8_i8_i32` | 2048 | 100.489 | 50.085 | 2.0064× |
| `dot_u8_i8_i32` | 65536 | 3185.890 | 1591.858 | 2.0014× |
| `dot_u8_i8_i32` | 2097152 | 104314.266 | 58617.992 | 1.7796× |
| `hamming_u8` | 2048 | 168.429 | 18.693 | 9.0105× |
| `hamming_u8` | 65536 | 5580.406 | 908.231 | 6.1443× |
| `hamming_u8` | 2097152 | 175578.008 | 59895.156 | 2.9314× |
| `iupac_revcomp_u8` | 2048 | 514.043 | 53.969 | 9.5248× |
| `iupac_revcomp_u8` | 65536 | 16714.928 | 1662.704 | 10.0529× |
| `iupac_revcomp_u8` | 2097152 | 537002.266 | 69488.945 | 7.7279× |
| `prefix_add_u8_s1` | 4096 | 807.408 | 203.051 | 3.9764× |
| `prefix_add_u8_s1` vs indexed recurrence | 4096 | 810.120 | 203.051 | 3.9897× |
| `prefix_add_u8_s2` | 8192 | 918.403 | 326.215 | 2.8153× |
| `prefix_add_u8_s2` vs indexed recurrence | 8192 | 1000.531 | 326.215 | 3.0671× |
| `prefix_add_u8_s3` | 12288 | 1343.422 | 472.143 | 2.8454× |
| `prefix_add_u8_s3` vs indexed recurrence | 12288 | 2586.722 | 472.143 | 5.4787× |
| `prefix_add_u8_s4` | 16384 | 1006.563 | 488.915 | 2.0588× |
| `prefix_add_u8_s4` vs indexed recurrence | 16384 | 834.439 | 488.915 | 1.7067× |

Max uses 11 alternating samples of 32 calls over 1,048,576 words. The baseline is Rust's unsigned max fold. The early-exit results depend on the first absorbing value. The last row has no such value and reads the full array.

| First maximum | Native ns | Pare ns | Speedup |
| --- | ---: | ---: | ---: |
| 1% | 67599.062 | 244.844 | 276.091× |
| 10% | 70581.469 | 2925.250 | 24.128× |
| 50% | 59731.281 | 18201.969 | 3.282× |
| Absent | 60567.531 | 53405.406 | 1.134× |

## Replay and merge

Run in this worktree on the pinned WSL2 image. The two crate archives are fetched on first use into `target/oracle` and checked against pinned SHA-256 digests. The scripts compile the relevant Rust functions directly from these sources. Use a fresh output directory for each run.

```bash
export PATH="/home/micah/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
mkdir -p target/tmp
export TMPDIR="$PWD/target/tmp"
out=$(mktemp -d "$PWD/target/ood-XXXXXXXX")
for family in prefix_bytes iupac_lut fp_ai reduce; do
    python -B "tools/test_pare_${family}_rattle.py" \
        --rattle /home/micah/rattle-lab/rattle --out "$out" || exit 1
done
python -B tools/pare_ood_rattle.py --artifacts "$out" --delta "$out/delta.json"
cmp "$out/delta.json" certs/ood_certs_delta.json
python -B tools/test_merge_ood_certs.py
python -B tools/merge_ood_certs.py --out "$out/merged"
cargo run --locked --release --bin pare-fast -- --certs "$out/merged/pare_certs.tsv" --verify-all
```

The output for each symbol retains the generated AnTT source, cache, checker logs, per-mutation logs, Rust source, disassembly, executable, benchmark results and verification metadata. The harvest step reassembles the code and compares it to the linked ELF bytes. The JSON includes the byte, checker and bridge statement hashes. The merge helper expects a trusted local delta and checks integrity and collisions. It does not replay proofs.

To update the live store after integration, run `python -B tools/merge_ood_certs.py` without `--out` and rebuild `pare-fast` to embed the new TSV. In the test merge, 43 certificates became 51. Repeating the merge was idempotent. Both builds passed the 44 emitted-module execution checks and rejected all 14 decoys and three tampering cases.
