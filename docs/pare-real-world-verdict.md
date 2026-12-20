# Pare benchmark notes

These are selected single-threaded experiments on an Intel Core i9-14900K under WSL. The tests use ordinary Rust as input to the optimizer. The generated modules contain unsafe assembly wrappers. AnTT checks the kernel specifications under the stated assumptions. The benchmark harnesses and calling applications sit outside those proofs.

## Rust libraries

The [crate comparison](../benchmarks/real_crates_shootout/initial_results.md) uses real libraries and generated data. The [individual timings](../benchmarks/real_crates_shootout/initial/results.tsv) include 15 rounds per variant.

| Workload | Pare | Comparison | Interpretation |
|---|---:|---:|---|
| Collect all semicolon and LF offsets in 32 MiB of weather rows | 4.92 ms | 14.59 ms with memchr2_iter | 2.96× speedup, identical positions |
| Parse 32 MiB of typed JSON records, one per line | 30.671 ms | 30.818 ms with streaming memchr | Similar application performance |
| Find the first delimiter in 4 MiB | 56.88 GB/s | 61.13 GB/s with memchr3 | Library faster |
| Uppercase 32 MiB in place | 15.82 GB/s | 15.14 GB/s with the standard library | Within 5% |

Indexing finds raw punctuation, including punctuation inside strings. Parsing must also interpret escaping and decode fields. A direct serde_json stream took 27.428 ms and accepts different record boundaries.

## Llama inference

The [stories15M report](../benchmarks/real_llm_stories15m/initial_results.md) compares the same prepared weights and layout within each pair. Both implementations generated the same 256 token IDs and identical FP32 logits within each pair.

| Q8 row width | Native Rust tokens/s | Pare tokens/s | Throughput change |
|---|---:|---:|---:|
| 288 | 992.66 | 866.16 | −12.74% |
| 320 with zero padding | 904.00 | 1,311.83 | +45.11% |

The experimenter selected the padding. This result combines an application layout choice with the availability of a specialized routine. The separate upstream C runs used different quantization or timing conventions. For compilation, the four cached matches took 262 µs internally. Building the Pare executable separately took about 2.66 seconds.

## Weather aggregation

The [v1.1 fixture](../benchmarks/official_v1_1_leap/main.rs) measures a simplified in-memory aggregation. Its 36 station names share 28 hash buckets. For example, Nairobi, Lisbon and London share one bucket. The function returns global totals and extremes. Its 2.49× ratio applies only to that reduced workload. It cannot establish a per-station speedup or a billion-row time.

A separate check used the [original 10-million-row fixture](../benchmarks/official_1brc_json/main.rs) with 152 stations, full key comparisons, per-station statistics and sorted output. It compared each call to records maintained independently by the input generator. All output matched, including the original report hash. Median in-memory times over 12 calls on logical CPU 14 were 210.14 ms for the original single-hit Rust implementation, 183.37 ms for streaming memchr and 166.92 ms for the manually integrated Pare batch indexer. The comparison includes the change in scanning strategy. See the [reproduction harness and raw samples](../benchmarks/weather_check/README.md).

## Reproduction limits

Older reports describe the source and machine used at measurement time. Some historical development commit IDs refer to the prepublication branch. The [v1.0 baseline](pare-official-baseline.md) and some of its auditors expect the earlier 31-record store. For the current store, start with the commands in the [project README](../README.md). The benchmark suites use trusted local code and some download dependencies or model files. Inspect their scripts before running.
