# Real-project results on the i9-14900K

**The 0.97× audit failed on 4 of 39 bstr cases.** The six large ASCII cases improved by 1.524× to 1.643×. All small and UTF-8 cases cleared the gate. All 39 cases matched output hashes. No speedup is claimed for PNG, bio or Candle.

Measurements used WSL2, logical CPU 0, rustc 1.99.0-nightly d453bdd8f, opt-level 3 and target-cpu native. The run used 20 alternating pairs for bstr and 20 samples per baseline-only case. See the [full statistics](results.csv), [raw counts and nanoseconds](samples.jsonl) and [upstream revisions, test counts, LLVM definitions and ELF evidence](evidence.json). Each raw row records arrays of [iterations, elapsed nanoseconds] in chronological round order. The first pair runs baseline first.

## bstr

Each cell gives baseline → wrapped median ns per call and the median of the 20 paired ratios. The ratio of the displayed medians can differ. Bold cells fail the gate.

| Corpus | Bytes | ByteSlice::is_ascii | to_str | to_str_lossy |
|---|---:|---:|---:|---:|
| empty | 0 | 1.35 → 1.08 (1.216×) | 1.90 → 1.36 (1.401×) | 7.72 → 6.97 (1.094×) |
| Sherlock-tiny | 69 | **4.94 → 5.00 (0.958×)** | **7.00 → 7.12 (0.944×)** | 8.79 → 8.98 (1.007×) |
| Sherlock-small | 664 | 9.59 → 7.82 (1.252×) | 12.60 → 10.34 (1.247×) | 13.68 → 9.87 (1.370×) |
| Sherlock-huge | 594915 | 6,540.45 → 4,219.19 (1.568×) | 6,457.61 → 3,916.47 (1.643×) | 6,780.23 → 4,062.96 (1.624×) |
| Subtitles en-tiny | 40 | **4.75 → 5.77 (0.895×)** | 7.64 → 6.19 (1.192×) | **9.02 → 9.88 (0.960×)** |
| Subtitles en-small | 1000 | 13.39 → 8.70 (1.508×) | 15.50 → 9.80 (1.593×) | 17.77 → 11.05 (1.511×) |
| Subtitles en-huge | 512000 | 5,579.33 → 3,451.40 (1.524×) | 5,619.87 → 3,336.86 (1.631×) | 5,396.08 → 3,542.50 (1.569×) |
| Subtitles ru-tiny | 40 | 1.41 → 1.13 (1.222×) | 44.07 → 31.65 (1.334×) | 43.41 → 33.94 (1.289×) |
| Subtitles ru-small | 1000 | 1.41 → 1.11 (1.264×) | 1,042.54 → 974.30 (1.106×) | 1,080.84 → 961.34 (1.139×) |
| Subtitles ru-huge | 512000 | 1.38 → 1.11 (1.215×) | 913,692.70 → 780,185.95 (1.136×) | 847,936.48 → 742,657.11 (1.070×) |
| Subtitles zh-tiny | 40 | 1.45 → 1.12 (1.214×) | 37.43 → 35.70 (1.060×) | 41.28 → 37.20 (1.107×) |
| Subtitles zh-small | 924 | 1.56 → 1.10 (1.441×) | 1,260.39 → 1,106.77 (1.129×) | 1,112.12 → 1,143.68 (1.007×) |
| Subtitles zh-huge | 512000 | 1.36 → 1.13 (1.208×) | 656,348.76 → 632,916.85 (1.032×) | 624,376.19 → 628,606.83 (1.008×) |

Both separately calibrated thresholds were 256 bytes. On ASCII inputs of 40 or 69 bytes the wrapper takes its original-function branch. Even the short dispatch can be measurable. The 16-pair pilot also flagged English tiny is_ascii (0.842×). The final run used longer batches and moved the zero-result instruction off the ordinary ASCII path. No cases were omitted. Mixed text can still pay for a scan before the original validator. Differences on early exits or delegated paths cannot be attributed to the AVX2 leaf.

### Integration evidence

* The upstream suite passed 48 unit and 196 documentation tests, with 6 upstream ignores. Four retained doctest executables used the ASCII wrapper and sixteen used the validation wrapper. All 172 upstream Criterion smoke cases passed. The harness-free bench contained both wrappers. Its cold object build took 28.799 ms and its ELF check 93.338 ms.
* The 195-byte leaf had SHA-256 `5f23873a32826bad4a64ee08f2bfb797919a54668291f24cc11b80f425f20144` at executable file offset 347908 in the paired driver and 7177048 in the upstream bench. The store and the selected entry had empty axiom lists. The Rust dispatch, thresholds, return layout and fallback behavior are outside the machine-code proof.
* For the benchmark driver, the separate IR discovery and rlib binding step took 9.567 ms. This excludes rustc's IR emission, which both consumers share. The single builds emitting both IR and executables took 162.144 ms baseline and 239.492 ms Pare, including a 10.110 ms audit. These single measurements include compiler variation.
* Isolated link-producing rustc invocations on a warm dependency build used 16 alternating pairs on CPU 0. The cold object cost 29.230 ms. Warm medians were 189.424 ms baseline and 237.748 ms wrapped, with a **48.586 ms median paired increase**. Plan and certificate checks took 3.190 ms, object cache lookup including compiler identity 7.856 ms, and ELF audit 8.797 ms. The remaining wall time includes interpreter startup and rustc variation. The measurement covers the entire consumer compilation and link.
* Against direct /bin/true execution over 200 balanced pairs per case, the median added process time was 0.290 ms for a probe, 0.290 ms for a dependency, 0.288 ms for a build script and 0.290 ms for a proc macro.

## ABI and baseline measurements

| Boundary | Observed x86-64 LLVM type | Consequence |
|---|---|---|
| bstr ASCII | `i64 (ptr, i64)` | RDI/RSI in, RAX out. The upstream is_ascii benchmark uses the inherent slice method. The paired driver explicitly calls the bstr trait. |
| bstr validation | `void (ptr sret([24 x i8]), ptr, i64)` | RDI is the output pointer, RSI/RDX the slice. The adapter uses the original bstr::Utf8Error type. |
| PNG unfilter | `void (i8, i8, ptr, i64, ptr, i64)` | DIL, SIL, RDX, RCX, R8, R9. Private RowFilter is internal fastcc. Public benchable_apis uses Filter. Sub is 1 in this build. Only the public boundary is interposable. |
| Both Hamming functions | `i64 (ptr, i64, ptr, i64)` | RDI, RSI, RDX, RCX. SIMD widens a u32 result. Unequal lengths must preserve the panic. |
| bio reverse complement | `internal fastcc void (ptr, ptr, i64)` | The caller specializes a slice and writes the 24-byte Vec result through the first pointer. No external relocation exists. |
| Candle floating dots | `void (ptr, ptr, ptr, i64)` | Inlined VecOps methods reach CPU helpers with two input pointers, an f32 output pointer and length. Half formats narrow the returned value in the caller. |
| Candle BlockQ8_0 dot | `float (i64, ptr, i64, ptr, i64)` | RDI, RSI, RDX, RCX, R8 in and XMM0 out. Each repr(C) block holds a half scale and 32 signed bytes, 34 bytes total. The AVX2/FMA helper is inlined inside the trait function. |

The following are medians for the upstream implementations. The PNG and Hamming routing tests used counted scalar test doubles only. No substitutes were used in timing.

* **PNG** passed 118 tests with 1 ignore per configuration. The default-performance Sub rows at 1, 2, 3, 4, 6 and 8 bytes per pixel took 862.74, 967.23, 1,506.55, 1,084.92, 1,440.30 and 975.10 ns. Decoding kodim02.png took 2.382 ms.
* **Rust-bio** passed 691 tests with 3 ignores in both supported configurations. Diverse 5,000-base inputs took 426.98 ns scalar, 47.58 ns SIMD and 1,528.03 ns for reverse complement. On 25 million bases the corresponding times were 3.522, 2.151 and 13.127 ms. The optional generic-simd build failed in locked bytecount 0.6.9.
* **Candle** passed 252 tests with 2 ignores. Its own Q8_0 path took 3.89, 5.76, 13.53 and 31.26 ns for 64, 128, 256 and 512 elements.
