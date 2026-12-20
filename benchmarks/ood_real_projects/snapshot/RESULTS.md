# Pare on unmodified Rust projects

**176/176 paired cases passed the 0.97× gate.** The paired audit passed. Candle has 16 native measurements and no eligible substitution.

Intel(R) Core(TM) i9-14900K, CPU 0, rustc 1.99.0-nightly (d453bdd8f 2026-08-14), `-C opt-level=3 -C target-cpu=native -Zmin-function-alignment=64`. Each configuration used 20 serial rounds. The baseline ran first on odd rounds. Speedup is the median of same-round baseline time divided by Pare time. A value below 1 is slower even when it passes the gate. Smaller changes can reflect layout or noise.

The store contained 51 certificates with empty axiom lists. Only the leaves listed for each workload were retained. The post-link audit extracted their bytes and compared each SHA-256 against the store. All paired output hashes agreed.

[Full precision and spread](results.csv) · [Iterations and elapsed nanoseconds](samples.jsonl) · [Tests, revisions, signatures and ELF evidence](evidence.json) · [Reproduction](../README.md)

## Upstream release gates

| Package | Configuration | Passed | Ignored |
|---|---|---:|---:|
| bstr | bench | 172 | — |
| bstr | default | 244 | 6 |
| rust-bio | default | 691 | 3 |
| rust-bio | generic-simd | bytecount Mask::to_int (E0599) | — |
| rust-bio | runtime-dispatch-simd | 691 | 3 |
| image-png | benchmarks | 118 | 1 |
| image-png | benchmarks,unstable | 118 | 1 |
| image-png | benchmarks,zlib-rs | 118 | 1 |
| image-png | default | 118 | 1 |
| candle | default | 252 | 2 |

The bstr bench count covers Criterion smoke checks. The optional generic SIMD configuration of Rust-bio is listed separately from its default tests.

## bstr · default

**39/39 passed.** Linked `bytes:find_first_non_ascii`.

- `validate` used the 32–127 B path when eligible and a bulk threshold of 256 B.
- `ascii` used the 32–127 B path when eligible and a bulk threshold of 319 B.

Empty and initial high-bit exits can bypass the leaf. Mixed input delegates to the upstream validator. See the [alignment investigation](../README.md).

| Case | Bytes | Native ns | Pare ns | Paired ratio | Gate |
|---|---:|---:|---:|---:|---|
| empty/is_ascii | 0 | 0.9871 | 0.7826 | 1.25490× | PASS |
| empty/to_str | 0 | 1.4933 | 1.2539 | 1.18603× | PASS |
| empty/to_str_lossy | 0 | 6.6599 | 6.0814 | 1.07972× | PASS |
| opensubtitles2018-en-huge-ascii/is_ascii | 512000 | 4389.3305 | 2848.5428 | 1.52995× | PASS |
| opensubtitles2018-en-huge-ascii/to_str | 512000 | 4362.7331 | 2859.2578 | 1.54638× | PASS |
| opensubtitles2018-en-huge-ascii/to_str_lossy | 512000 | 4331.5274 | 2814.6385 | 1.52125× | PASS |
| opensubtitles2018-en-small-ascii/is_ascii | 1000 | 11.1619 | 9.2533 | 1.19663× | PASS |
| opensubtitles2018-en-small-ascii/to_str | 1000 | 11.9079 | 9.8619 | 1.21101× | PASS |
| opensubtitles2018-en-small-ascii/to_str_lossy | 1000 | 13.5148 | 9.9573 | 1.35728× | PASS |
| opensubtitles2018-en-tiny-ascii/is_ascii | 40 | 3.7084 | 2.1615 | 1.72051× | PASS |
| opensubtitles2018-en-tiny-ascii/to_str | 40 | 5.0081 | 3.8677 | 1.30960× | PASS |
| opensubtitles2018-en-tiny-ascii/to_str_lossy | 40 | 8.0355 | 6.6316 | 1.19879× | PASS |
| opensubtitles2018-ru-huge-utf8/is_ascii | 512000 | 1.1724 | 1.1290 | 1.06548× | PASS |
| opensubtitles2018-ru-huge-utf8/to_str | 512000 | 667177.3750 | 668633.1818 | 0.99854× | PASS |
| opensubtitles2018-ru-huge-utf8/to_str_lossy | 512000 | 680480.5455 | 673638.2083 | 1.01382× | PASS |
| opensubtitles2018-ru-small-utf8/is_ascii | 1000 | 1.1725 | 1.1396 | 1.03059× | PASS |
| opensubtitles2018-ru-small-utf8/to_str | 1000 | 841.3411 | 852.8909 | 1.00039× | PASS |
| opensubtitles2018-ru-small-utf8/to_str_lossy | 1000 | 838.9946 | 845.5704 | 1.01071× | PASS |
| opensubtitles2018-ru-tiny-utf8/is_ascii | 40 | 1.1798 | 1.1479 | 1.02331× | PASS |
| opensubtitles2018-ru-tiny-utf8/to_str | 40 | 27.6008 | 27.0421 | 1.00178× | PASS |
| opensubtitles2018-ru-tiny-utf8/to_str_lossy | 40 | 28.0851 | 27.9902 | 0.99373× | PASS |
| opensubtitles2018-zh-huge-utf8/is_ascii | 512000 | 1.1738 | 1.1143 | 1.05331× | PASS |
| opensubtitles2018-zh-huge-utf8/to_str | 512000 | 561185.6905 | 557766.8214 | 1.00852× | PASS |
| opensubtitles2018-zh-huge-utf8/to_str_lossy | 512000 | 562349.3571 | 558805.7500 | 1.00946× | PASS |
| opensubtitles2018-zh-small-utf8/is_ascii | 924 | 1.1703 | 1.1508 | 1.02087× | PASS |
| opensubtitles2018-zh-small-utf8/to_str | 924 | 1004.0861 | 1014.4725 | 0.98594× | PASS |
| opensubtitles2018-zh-small-utf8/to_str_lossy | 924 | 1007.4648 | 1010.0870 | 1.00339× | PASS |
| opensubtitles2018-zh-tiny-utf8/is_ascii | 40 | 1.1674 | 1.1196 | 1.03925× | PASS |
| opensubtitles2018-zh-tiny-utf8/to_str | 40 | 31.8690 | 31.9758 | 1.00648× | PASS |
| opensubtitles2018-zh-tiny-utf8/to_str_lossy | 40 | 35.2951 | 34.1034 | 1.04304× | PASS |
| sherlock-holmes-huge-ascii/is_ascii | 594915 | 5079.0222 | 3400.4769 | 1.47261× | PASS |
| sherlock-holmes-huge-ascii/to_str | 594915 | 5102.9770 | 3384.2255 | 1.48681× | PASS |
| sherlock-holmes-huge-ascii/to_str_lossy | 594915 | 5057.2973 | 3383.3193 | 1.50900× | PASS |
| sherlock-holmes-small-ascii/is_ascii | 664 | 8.5468 | 8.3313 | 1.01997× | PASS |
| sherlock-holmes-small-ascii/to_str | 664 | 9.6116 | 8.6768 | 1.11432× | PASS |
| sherlock-holmes-small-ascii/to_str_lossy | 664 | 11.4356 | 9.0277 | 1.27629× | PASS |
| sherlock-holmes-tiny-ascii/is_ascii | 69 | 3.9255 | 2.4816 | 1.56895× | PASS |
| sherlock-holmes-tiny-ascii/to_str | 69 | 5.8711 | 4.6246 | 1.27670× | PASS |
| sherlock-holmes-tiny-ascii/to_str_lossy | 69 | 8.1234 | 6.8181 | 1.18112× | PASS |

## rust-bio · default

**10/10 passed.** Linked `bytes:hamming_u8`, `lut:iupac_revcomp_u8`.

Hamming uses ELF interposition. Reverse complement uses an explicitly opted-in temporary copy of the benchmark caller. The full byte alphabet passed an upstream complement comparison. All allocations within the API remain timed.

The SIMD API remains upstream in both arms. Below, the baseline SIMD time is divided by the time for the certified scalar replacement in the same round. This compares two APIs. The regression gate checks each API against itself. See also the [earlier replacement of both APIs](bio_both_adapters.json).

| Case | Pare relative to upstream SIMD |
|---|---:|
| distance-5000/hamming/diverse | 0.87487× |
| distance-5000/hamming/equal | 0.78691× |
| fasta-25M/hamming/diverse | 0.98806× |
| fasta-25M/hamming/equal | 0.93101× |

| Case | Bytes | Native ns | Pare ns | Paired ratio | Gate |
|---|---:|---:|---:|---:|---|
| distance-5000/hamming/diverse | 5000 | 416.9278 | 52.8980 | 7.91535× | PASS |
| distance-5000/hamming/equal | 5000 | 420.7739 | 51.3634 | 8.17189× | PASS |
| distance-5000/revcomp | 5000 | 1458.1579 | 143.1883 | 10.07470× | PASS |
| distance-5000/simd_hamming/diverse | 5000 | 45.9874 | 46.8097 | 0.98364× | PASS |
| distance-5000/simd_hamming/equal | 5000 | 40.3129 | 40.2682 | 1.00341× | PASS |
| fasta-25M/hamming/diverse | 25000000 | 3516878.5556 | 2040926.3229 | 1.69454× | PASS |
| fasta-25M/hamming/equal | 25000000 | 2715433.7455 | 974695.8258 | 2.79665× | PASS |
| fasta-25M/revcomp | 25000000 | 10459003.5000 | 4667724.3333 | 2.24781× | PASS |
| fasta-25M/simd_hamming/diverse | 25000000 | 2068762.7714 | 2026336.8819 | 1.00586× | PASS |
| fasta-25M/simd_hamming/equal | 25000000 | 938036.8530 | 917652.4962 | 0.99140× | PASS |

## rust-bio · runtime-dispatch-simd

**10/10 passed.** Linked `bytes:hamming_u8`, `lut:iupac_revcomp_u8`.

Hamming uses ELF interposition. Reverse complement uses an explicitly opted-in temporary copy of the benchmark caller. The full byte alphabet passed an upstream complement comparison. All allocations within the API remain timed.

The SIMD API remains upstream in both arms. Below, the baseline SIMD time is divided by the time for the certified scalar replacement in the same round. This compares two APIs. The regression gate checks each API against itself. See also the [earlier replacement of both APIs](bio_both_adapters.json).

| Case | Pare relative to upstream SIMD |
|---|---:|
| distance-5000/hamming/diverse | 0.88489× |
| distance-5000/hamming/equal | 0.92894× |
| fasta-25M/hamming/diverse | 0.97887× |
| fasta-25M/hamming/equal | 0.99694× |

| Case | Bytes | Native ns | Pare ns | Paired ratio | Gate |
|---|---:|---:|---:|---:|---|
| distance-5000/hamming/diverse | 5000 | 415.3539 | 51.7194 | 8.00274× | PASS |
| distance-5000/hamming/equal | 5000 | 417.4366 | 59.2639 | 7.03036× | PASS |
| distance-5000/revcomp | 5000 | 1441.6137 | 142.9113 | 10.06735× | PASS |
| distance-5000/simd_hamming/diverse | 5000 | 45.8144 | 45.9165 | 0.99611× | PASS |
| distance-5000/simd_hamming/equal | 5000 | 55.2129 | 55.4025 | 0.98828× | PASS |
| fasta-25M/hamming/diverse | 25000000 | 3485502.0000 | 2061124.3500 | 1.69074× | PASS |
| fasta-25M/hamming/equal | 25000000 | 2654862.2841 | 960976.7784 | 2.77782× | PASS |
| fasta-25M/revcomp | 25000000 | 10308502.5000 | 4895254.3333 | 2.13512× | PASS |
| fasta-25M/simd_hamming/diverse | 25000000 | 1999831.9542 | 2017220.8750 | 1.00276× | PASS |
| fasta-25M/simd_hamming/equal | 25000000 | 933551.7801 | 928848.7274 | 1.02170× | PASS |

## image-png · benchmarks

**39/39 passed.** Linked `scan:prefix_add_u8_s1`, `scan:prefix_add_u8_s2`, `scan:prefix_add_u8_s3`, `scan:prefix_add_u8_s4`.

Only public Sub calls for complete rows with bpp 1–4 can use the new kernels. The 15 private decoder paths had a median ratio of 1.00114× (0.98770× to 1.02042×). Their calls stay inside the library.

| Case | Bytes | Native ns | Pare ns | Paired ratio | Gate |
|---|---:|---:|---:|---:|---|
| Avg/1 | 4096 | 3199.1108 | 3210.6818 | 0.99632× | PASS |
| Avg/2 | 8192 | 3400.5076 | 3397.6655 | 0.99828× | PASS |
| Avg/3 | 12288 | 3940.8024 | 3939.4369 | 0.99826× | PASS |
| Avg/4 | 16384 | 6003.5305 | 5980.7575 | 1.00184× | PASS |
| Avg/6 | 24576 | 6071.9301 | 6044.3754 | 1.00172× | PASS |
| Avg/8 | 32768 | 5973.9555 | 5999.6154 | 0.99795× | PASS |
| Paeth/1 | 4096 | 5732.8997 | 5747.2564 | 0.99447× | PASS |
| Paeth/2 | 8192 | 12552.1986 | 12557.7988 | 0.99682× | PASS |
| Paeth/3 | 12288 | 12784.9080 | 12826.8979 | 0.99942× | PASS |
| Paeth/4 | 16384 | 11539.9587 | 11503.6308 | 1.00531× | PASS |
| Paeth/6 | 24576 | 14925.4154 | 14935.0306 | 1.00145× | PASS |
| Paeth/8 | 32768 | 17746.1917 | 17844.0110 | 0.99202× | PASS |
| Sub/1 | 4096 | 807.9955 | 206.2474 | 3.91106× | PASS |
| Sub/2 | 8192 | 916.4350 | 320.2598 | 2.84932× | PASS |
| Sub/3 | 12288 | 1359.5396 | 475.4223 | 2.86322× | PASS |
| Sub/4 | 16384 | 1021.2749 | 471.0482 | 2.17054× | PASS |
| Sub/6 | 24576 | 1288.4839 | 1290.8638 | 0.99661× | PASS |
| Sub/8 | 32768 | 877.4695 | 879.8953 | 0.99822× | PASS |
| Up/1 | 4096 | 29.8992 | 30.0358 | 0.99303× | PASS |
| Up/2 | 8192 | 59.4391 | 59.9207 | 0.98263× | PASS |
| Up/3 | 12288 | 104.9910 | 105.0300 | 0.99968× | PASS |
| Up/4 | 16384 | 139.6939 | 139.8038 | 0.99275× | PASS |
| Up/6 | 24576 | 317.3390 | 317.5754 | 0.99587× | PASS |
| Up/8 | 32768 | 544.1674 | 543.3034 | 1.00365× | PASS |
| decode/Exoplanet_Phase_Curve_(Diagram).png | 24883200 | 18625228.0000 | 18621486.5000 | 1.00235× | PASS |
| decode/Exoplanet_Phase_Curve_(Diagram)_indexed_gimp.png | 24883200 | 4630122.4167 | 4637023.3333 | 1.01106× | PASS |
| decode/Fantasy_Digital_Painting.png | 6633504 | 14387158.5000 | 14337692.5000 | 1.00032× | PASS |
| decode/Lohengrin_-_Illustrated_Sporting_and_Dramatic_News.png | 11197384 | 15002931.7500 | 14889964.2500 | 0.99808× | PASS |
| decode/Transparency.png | 360000 | 49953.8043 | 48423.2770 | 1.01937× | PASS |
| decode/kodim02.png | 1179648 | 2190993.0000 | 2164936.3333 | 1.00212× | PASS |
| decode/kodim07.png | 1179648 | 2819112.0000 | 2809798.5000 | 1.00114× | PASS |
| decode/kodim17.png | 1179648 | 2102027.3333 | 2102536.3333 | 0.99820× | PASS |
| decode/kodim23.png | 1179648 | 2083787.0000 | 2085165.5833 | 0.99748× | PASS |
| decode/lorem_ipsum_oxipng.png | 1497870 | 405442.4444 | 413721.9722 | 0.99287× | PASS |
| decode/lorem_ipsum_screenshot.png | 1997160 | 746154.6000 | 730921.6778 | 1.01125× | PASS |
| decode/paletted-zune.png | 13842432 | 6094886.4000 | 6122464.3000 | 0.98770× | PASS |
| decode/tango-icon-address-book-new-128-rsvg-convert.png | 65536 | 65913.4215 | 64540.8916 | 1.02042× | PASS |
| decode/tango-icon-address-book-new-16.png | 1024 | 4310.2806 | 4245.0050 | 1.01521× | PASS |
| decode/tango-icon-address-book-new-32.png | 4096 | 7761.5322 | 7748.2808 | 0.99185× | PASS |

## image-png · benchmarks,unstable

**39/39 passed.** Linked `scan:prefix_add_u8_s1`, `scan:prefix_add_u8_s2`, `scan:prefix_add_u8_s3`, `scan:prefix_add_u8_s4`.

Only public Sub calls for complete rows with bpp 1–4 can use the new kernels. The 15 private decoder paths had a median ratio of 0.99986× (0.97241× to 1.01918×). Their calls stay inside the library.

| Case | Bytes | Native ns | Pare ns | Paired ratio | Gate |
|---|---:|---:|---:|---:|---|
| Avg/1 | 4096 | 3213.1290 | 3213.5676 | 0.99825× | PASS |
| Avg/2 | 8192 | 3397.5890 | 3399.8334 | 0.99825× | PASS |
| Avg/3 | 12288 | 3936.5750 | 3934.2768 | 1.00016× | PASS |
| Avg/4 | 16384 | 6005.1055 | 6002.8682 | 0.99862× | PASS |
| Avg/6 | 24576 | 6037.8964 | 6044.1235 | 0.99671× | PASS |
| Avg/8 | 32768 | 5962.4081 | 5952.7013 | 1.00434× | PASS |
| Paeth/1 | 4096 | 5745.7666 | 5744.2682 | 0.99785× | PASS |
| Paeth/2 | 8192 | 12555.9052 | 12509.0043 | 1.00059× | PASS |
| Paeth/3 | 12288 | 12791.7685 | 12772.1427 | 0.99852× | PASS |
| Paeth/4 | 16384 | 11531.0496 | 11565.9889 | 0.99798× | PASS |
| Paeth/6 | 24576 | 15008.8083 | 15058.8056 | 0.99559× | PASS |
| Paeth/8 | 32768 | 17880.0068 | 17863.2943 | 1.00105× | PASS |
| Sub/1 | 4096 | 807.9105 | 206.0420 | 3.93439× | PASS |
| Sub/2 | 8192 | 917.3053 | 320.0476 | 2.86959× | PASS |
| Sub/3 | 12288 | 1350.4926 | 477.6490 | 2.82841× | PASS |
| Sub/4 | 16384 | 1027.6833 | 469.9301 | 2.18347× | PASS |
| Sub/6 | 24576 | 1294.1525 | 1303.6076 | 0.99623× | PASS |
| Sub/8 | 32768 | 874.3574 | 880.0521 | 0.99919× | PASS |
| Up/1 | 4096 | 29.9180 | 29.9706 | 0.99825× | PASS |
| Up/2 | 8192 | 59.8692 | 59.7410 | 1.00578× | PASS |
| Up/3 | 12288 | 104.3499 | 104.7724 | 1.00197× | PASS |
| Up/4 | 16384 | 139.3654 | 140.0012 | 0.99878× | PASS |
| Up/6 | 24576 | 319.1097 | 322.9651 | 0.99594× | PASS |
| Up/8 | 32768 | 543.9949 | 543.2273 | 1.00117× | PASS |
| decode/Exoplanet_Phase_Curve_(Diagram).png | 24883200 | 18695155.0000 | 18688960.5000 | 1.00015× | PASS |
| decode/Exoplanet_Phase_Curve_(Diagram)_indexed_gimp.png | 24883200 | 4711380.9167 | 4626086.3333 | 1.00211× | PASS |
| decode/Fantasy_Digital_Painting.png | 6633504 | 14437163.0000 | 14395967.0000 | 0.99986× | PASS |
| decode/Lohengrin_-_Illustrated_Sporting_and_Dramatic_News.png | 11197384 | 15139172.5000 | 14992265.7500 | 0.99468× | PASS |
| decode/Transparency.png | 360000 | 50214.8113 | 49232.6296 | 1.01918× | PASS |
| decode/kodim02.png | 1179648 | 2199270.3333 | 2196674.3333 | 0.99307× | PASS |
| decode/kodim07.png | 1179648 | 2830504.7500 | 2818717.0000 | 0.99896× | PASS |
| decode/kodim17.png | 1179648 | 2102663.5000 | 2102311.0000 | 0.99409× | PASS |
| decode/kodim23.png | 1179648 | 2091353.0000 | 2073439.1667 | 1.00770× | PASS |
| decode/lorem_ipsum_oxipng.png | 1497870 | 405479.5278 | 419767.8596 | 0.97241× | PASS |
| decode/lorem_ipsum_screenshot.png | 1997160 | 742402.0000 | 738391.6000 | 1.00220× | PASS |
| decode/paletted-zune.png | 13842432 | 6035495.4000 | 6043319.9000 | 1.00264× | PASS |
| decode/tango-icon-address-book-new-128-rsvg-convert.png | 65536 | 64798.8604 | 64485.9768 | 0.99710× | PASS |
| decode/tango-icon-address-book-new-16.png | 1024 | 4261.7780 | 4283.7428 | 0.99916× | PASS |
| decode/tango-icon-address-book-new-32.png | 4096 | 7716.9104 | 7702.5046 | 1.00476× | PASS |

## image-png · benchmarks,zlib-rs

**39/39 passed.** Linked `scan:prefix_add_u8_s1`, `scan:prefix_add_u8_s2`, `scan:prefix_add_u8_s3`, `scan:prefix_add_u8_s4`.

Only public Sub calls for complete rows with bpp 1–4 can use the new kernels. The 15 private decoder paths had a median ratio of 1.00103× (0.98071× to 1.02425×). Their calls stay inside the library.

| Case | Bytes | Native ns | Pare ns | Paired ratio | Gate |
|---|---:|---:|---:|---:|---|
| Avg/1 | 4096 | 3226.6129 | 3215.9471 | 1.00445× | PASS |
| Avg/2 | 8192 | 3417.1068 | 3421.6927 | 1.00065× | PASS |
| Avg/3 | 12288 | 3940.7795 | 3957.9412 | 0.99832× | PASS |
| Avg/4 | 16384 | 6025.6037 | 6004.3177 | 1.00026× | PASS |
| Avg/6 | 24576 | 6028.7117 | 6067.7514 | 0.99164× | PASS |
| Avg/8 | 32768 | 6018.0195 | 5999.5931 | 1.00177× | PASS |
| Paeth/1 | 4096 | 5740.4367 | 5766.4610 | 0.99491× | PASS |
| Paeth/2 | 8192 | 12604.4831 | 12617.0487 | 1.00183× | PASS |
| Paeth/3 | 12288 | 12877.1366 | 12841.7452 | 1.00184× | PASS |
| Paeth/4 | 16384 | 11564.9224 | 11535.0030 | 1.00243× | PASS |
| Paeth/6 | 24576 | 15095.0531 | 14968.0408 | 1.00235× | PASS |
| Paeth/8 | 32768 | 17918.4926 | 17791.3047 | 1.00377× | PASS |
| Sub/1 | 4096 | 807.3325 | 204.9874 | 3.94222× | PASS |
| Sub/2 | 8192 | 921.2254 | 321.0070 | 2.86880× | PASS |
| Sub/3 | 12288 | 1352.3400 | 475.9696 | 2.83894× | PASS |
| Sub/4 | 16384 | 1022.9898 | 473.0242 | 2.17164× | PASS |
| Sub/6 | 24576 | 1294.3139 | 1296.0274 | 0.99818× | PASS |
| Sub/8 | 32768 | 883.0404 | 878.4653 | 1.00822× | PASS |
| Up/1 | 4096 | 29.9087 | 29.9556 | 0.99929× | PASS |
| Up/2 | 8192 | 59.5337 | 59.5500 | 0.99845× | PASS |
| Up/3 | 12288 | 105.6255 | 105.0552 | 1.00135× | PASS |
| Up/4 | 16384 | 140.3564 | 139.6689 | 1.00711× | PASS |
| Up/6 | 24576 | 318.9048 | 317.6711 | 1.00575× | PASS |
| Up/8 | 32768 | 541.2614 | 543.3672 | 0.99650× | PASS |
| decode/Exoplanet_Phase_Curve_(Diagram).png | 24883200 | 18545576.5000 | 18544478.5000 | 0.99898× | PASS |
| decode/Exoplanet_Phase_Curve_(Diagram)_indexed_gimp.png | 24883200 | 4705038.3333 | 4632517.5000 | 1.02425× | PASS |
| decode/Fantasy_Digital_Painting.png | 6633504 | 14497578.0000 | 14510607.5000 | 1.00192× | PASS |
| decode/Lohengrin_-_Illustrated_Sporting_and_Dramatic_News.png | 11197384 | 14917592.0000 | 14932241.5000 | 1.00103× | PASS |
| decode/Transparency.png | 360000 | 48835.1723 | 49277.5165 | 0.98987× | PASS |
| decode/kodim02.png | 1179648 | 2178912.8333 | 2184437.3333 | 0.98638× | PASS |
| decode/kodim07.png | 1179648 | 2876098.2500 | 2840986.5000 | 1.01567× | PASS |
| decode/kodim17.png | 1179648 | 2107675.8333 | 2097046.5000 | 1.00536× | PASS |
| decode/kodim23.png | 1179648 | 2066791.3333 | 2109747.3333 | 0.99105× | PASS |
| decode/lorem_ipsum_oxipng.png | 1497870 | 405568.4444 | 410652.3889 | 0.99968× | PASS |
| decode/lorem_ipsum_screenshot.png | 1997160 | 726300.4394 | 739847.7500 | 0.98779× | PASS |
| decode/paletted-zune.png | 13842432 | 6117842.5000 | 6043761.5250 | 1.00898× | PASS |
| decode/tango-icon-address-book-new-128-rsvg-convert.png | 65536 | 65297.2603 | 65446.1681 | 1.00948× | PASS |
| decode/tango-icon-address-book-new-16.png | 1024 | 4268.3974 | 4359.2827 | 0.98071× | PASS |
| decode/tango-icon-address-book-new-32.png | 4096 | 7784.2218 | 7744.4969 | 1.01941× | PASS |

## candle · default

The optimized upstream FP32, f16, bf16 and scaled Q8_0 dots remain unchanged. No certificate matched their complete semantics. A paired speedup is undefined.

| Case | Native ns |
|---|---:|
| bf16/128 | 24.3941 |
| bf16/256 | 45.8921 |
| bf16/512 | 84.1623 |
| bf16/64 | 13.0600 |
| f16/128 | 7.1736 |
| f16/256 | 12.3010 |
| f16/512 | 22.9331 |
| f16/64 | 4.9295 |
| f32/128 | 5.1610 |
| f32/256 | 8.4768 |
| f32/512 | 14.5519 |
| f32/64 | 3.7371 |
| q8_0/128 | 5.6195 |
| q8_0/256 | 13.2356 |
| q8_0/512 | 30.9571 |
| q8_0/64 | 3.7144 |
