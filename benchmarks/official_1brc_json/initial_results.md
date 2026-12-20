# Pare official language-speed baseline · Track 1

**Pare reduced full 1BRC time by 0.90% on this run.** Native Rust took 235.717 ms for 10 million rows and Pare took 233.586 ms. The largest gain came from searching a 4 MiB string, at **18.13×**. CSV took **22.1% longer** with Pare. The effect of delimiter density is large enough to reverse the result for JSON.

## CPU 0 measurements

Times are medians of 12 samples in milliseconds. Parentheses show the median absolute deviation in milliseconds. Speedup is native time divided by Pare time. GB/s uses decimal units and counts logical input bytes once. The final column counts paired rounds in which Pare took less time.

| Workload | Bytes | Native ms (MAD) | Pare ms (MAD) | Speedup | Native GB/s | Pare GB/s | Pare wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full 1BRC, 10M rows | 140,672,675 | 235.7166 (1.1437) | 233.5862 (0.6397) | 1.009× | 0.597 | 0.602 | 10/12 |
| 1BRC LF count | 140,672,675 | 12.6165 (0.1509) | 6.9347 (0.0983) | 1.819× | 11.150 | 20.285 | 12/12 |
| 1BRC first non-ASCII offset | 140,672,675 | 28.0737 (0.0904) | 6.6500 (0.0476) | 4.222× | 5.011 | 21.154 | 12/12 |
| NDJSON raw delimiters | 33,554,432 | 25.8586 (0.1587) | 23.1546 (0.2443) | 1.117× | 1.298 | 1.449 | 12/12 |
| Long JSON string through closing quote | 4,194,305 | 1.3805 (0.0196) | 0.0761 (0.0016) | 18.131× | 3.038 | 55.086 | 12/12 |
| CSV count, boundaries and ASCII | 33,554,432 | 26.9786 (0.1141) | 32.9459 (0.1356) | 0.819× | 1.244 | 1.018 | 0/12 |

**Rust standard library.** On the same all-ASCII weather buffer, `buf.is_ascii()` took 6.9647 ms (MAD 0.1474), or 20.198 GB/s. Its time divided by Pare's was **1.047×**. It returns a Boolean. Both offset implementations returned 140,672,675, the end of the buffer. The 4.222× figure compares two exact-offset implementations.

**One-billion-row projection.** Multiplying each full 10M median by 100 gives **23.572 s native** and **23.359 s Pare**. Only 10M rows were measured. This extrapolation assumes unchanged throughput on roughly 14.07 GB, includes the fixed sorting and formatting cost 100 times, and excludes storage I/O. The small end-to-end difference warrants a quiet-core repeat before drawing conclusions.

## Why short searches differ

| Diagnostic | Bytes per hit | Native ms (MAD) | Pare ms (MAD) | Speedup | Pare wins |
|---|---:|---:|---:|---:|---:|
| 1BRC delimiters alone | 7.034 | 164.6346 (0.5156) | 127.4662 (0.6698) | 1.292× | 12/12 |
| Ordinary NDJSON records only | 8.548 | 21.6574 (0.2984) | 22.4121 (0.1391) | 0.966× | 0/12 |
| Comma every 8 bytes, 32 MiB | 8 | 15.0115 (0.0624) | 25.7496 (0.1517) | 0.583× | 0/12 |
| Comma every 256 bytes, 32 MiB | 256 | 14.2620 (0.0851) | 2.2802 (0.0799) | 6.255× | 12/12 |

* The 32 MiB NDJSON corpus averaged 9.770 bytes per raw hit. Removing its last record, which contains a long string, changed a 1.117× win to a 3.5% time penalty. The 4 MiB scan reused the same payload 32 times per sample. Its 55.086 GB/s is warm-cache throughput.
* The CSV corpus averaged 7.332 bytes per raw hit and required 4,576,462 suffix searches. Pare lost all 12 rounds despite the separate LF count and ASCII passes. For fixed 8-byte gaps Pare took 71.5% longer. The fixed 256-byte case favored Pare by 6.255×.
* The 128-byte entry check tests **remaining slice length**. The caller passes the whole unconsumed suffix, so almost every short hit still enters the vector path. Inspection of the linked executable and `tools/pare_bytes_rattle.py` shows four delimiter broadcasts, four 32-byte loads, 16 vector comparisons and mask reduction before first-hit selection. At an 8-byte stride successive 128-byte windows overlap by 120 bytes. The Pare wrapper also stays out of line. Rustc inlined the native JSON predicate and used a constant bit test. These observations explain plausible costs without attributing a measured number of cycles to any one instruction.
* Mean spacing alone cannot predict the winner. The irregular weather delimiters favored Pare even though the predictable 8-byte control favored native. Full aggregation also parses temperatures, hashes and compares names, probes the table and updates stats. The delimiter-only time cannot be subtracted from the full time to assign costs.
* Native LF counting already uses vector comparisons and widened counters. Pare counts mask bits with POPCNT. The native offset search checks individual bytes, which helps explain the larger difference on an all-ASCII input.

**Next experiments.** Prioritize a certified iterator that returns a mask of all hits per block so callers can consume several positions before scanning again. Test a one-vector first probe and constant-delimiter specialization against the 8-byte and 256-byte controls. For CSV, evaluate combining LF and high-bit detection with boundary masks. Recheck full 1BRC after every change, including the cost of hashing and parsing.

## Scope and verification

The [1BRC specification](https://github.com/gunnarmorling/1brc) and [station generator](https://github.com/gunnarmorling/1brc/blob/main/src/main/java/dev/morling/onebrc/CreateMeasurements.java) informed this scaled deterministic workload. It uses 152 ASCII station names averaging 8.232 bytes, station-dependent temperatures in tenths from −99.9 to 99.9 °C and exactly 10,000,000 LF-terminated records. The input exceeds the reported 36 MiB L3. The clock covers two delimiter searches per row, signed parsing, an open-addressed table with exact key bytes, min/max/sum/count, sorting, one-decimal output with ties toward positive infinity, and hashing. Generation, file I/O, verification and printing are outside timing.

Both paths matched every sorted station and integer statistic, the complete rendered output and FNV-1a-64 `cb46f633db279ad0`. The oracle accumulated by generator ID, independently of parsing and hashing. A separate Python pass over identically generated inputs independently reproduced all 152 formatted outputs, parsed all 48,407 NDJSON records and checked all 337,210 eight-column CSV rows. Ordinary posts span 40–180 bytes. NDJSON visits all 3,434,570 raw commas, colons, double quotes and LF bytes, including punctuation in strings. CSV recognizes quoted commas and doubled quotes. Its three passes count as one input for GB/s.

Untimed checks compared every delimiter offset against direct enumeration. All warm-up and timed outputs matched, including all 32 repetitions in each long-string batch. Boundary tests covered empty and unaligned buffers, high bytes, vector thresholds and rounding ties. I independently recomputed all 10 TSV rows from the archived samples. No sample was discarded.

## Reproduction and compiler audit

```bash
# Start in the repository root
BENCH_CPU=0 benchmarks/official_1brc_json/run.sh
```

* Recorded on 2026-12-20 at 13:18 CST in WSL2 `ml-workstation`, Intel Core i9-14900K, Linux 6.18.58.1-microsoft-standard-WSL2, logical CPU 0 via `taskset`. WSL one-minute load was 0.46 before and 0.58 after. Physical core exclusivity and fixed frequency were not established.
* Base branch `pare/ultimate-compiler` at `44a49a14ec8679b49cd4df6fa5b6080deeffe126`. Rustc 1.99.0-nightly `d453bdd8f`, LLVM 23.1.0, toolchain `nightly-2026-08-15`. Rustc compiled the safe benchmark and unchanged native kernels with `--edition=2024 -C opt-level=3 -C target-cpu=native`. Both paths used the same callers and resident data. One warm-up preceded 12 alternating paired rounds. The ASCII comparison used all six three-way orderings twice.
* Pare-Fast consumed the identical `kernels.rs`. The lock recorded **0.228 ms** (228 µs) internally through module emission and **3/3 verified hits, zero cache misses, `axioms: []` on every entry**. The compiler subprocess took **0.940067 ms** including startup and lock output. Rustc compilation is separate. The 31-certificate integrity check took 0.185 ms. The TSV and JSON manifest agreed with empty axiom lists. The audit checked existing certificate digests without replaying proofs.
* Pare emits `#[link_section]`, which Rust 2024 rejects. Only the unedited generated modules and their re-export library used edition 2021 with the same optimization and CPU settings. The benchmark contains no handwritten assembly. The linked executable contained the three exact certified byte sequences for `find_delim4`, `find_non_ascii` and `count_byte`.
* The evidence lives in `benchmarks/official_1brc_json/initial/`. It includes `results.tsv`, `samples.tsv` with 252 batch durations and execution order, `pare.lock.json`, `environment.txt` with build hashes, and `corpus-check.txt` with input and output SHA-256 digests. See the adjacent benchmark README for generation seeds and validation commands.
