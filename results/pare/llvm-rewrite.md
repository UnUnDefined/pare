# Native LLVM loop integration

Measured locally on WSL2 with an Intel Core i9-14900K. All times are wall times.
The driver used rustc 1.99.0-nightly d453bdd8f, LLVM 23.1.0, GNU binutils 2.42
and Python 3.12.16. Run `python3 tools/test_pare_llvm_rewrite.py` at
`b68d33cd77019d120b7ffbc617b03fc3efea056e` to repeat the [experiment](../../docs/llvm-rewrite.md).
The script writes all nine samples per case and each audit to the printed target directory.

The build flags were `-Copt-level=3 -Ctarget-cpu=native -Zmin-function-alignment=64 -Ccodegen-units=1`. The multi-CGU control used four codegen units.

## Release tests

| Train checkout | Git revision | Round trip | Rewritten | Ignored by upstream |
|---|---|---:|---:|---:|
| image-png | `6f79aaacd121e63c31290917a93052df807c29ac` | 118/118 | 118/118 | 1 |
| bstr | `cb7e1d40741ce6415233d1cd4e211c0cae179165` | 244/244 | — | 6 |

Both checkouts were clean before and after. PNG passed 102 unit tests,
8 integration tests and 8 doctests. The unit-test executable itself includes
the four rewritten loops. The integration tests and decoder use the replaced
library. The compiler emitted the internal fastcc function
`_RNvNtCseY8mzSi0zEA_3png6filter8unfilter`. The guards use a 128-byte threshold.

## Library compile overhead

Each row is one library CGU. Times include subprocess startup. The scan
includes compiling witnesses, and the rewrite includes parsing, validation,
CFG editing and printing. Codegen includes a fresh parse and validation.
The last column excludes rustc, archive manipulation and linking.

| Case | Scan ms | Rewrite ms | Codegen ms | Rewrite + codegen ms |
|---|---:|---:|---:|---:|
| bstr round trip | — | 0.000000 | 117.155371 | 117.155371 |
| PNG round trip | — | 0.000000 | 532.726247 | 532.726247 |
| PNG loops | 154.832102 | 134.825774 | 562.947027 | 697.772801 |
| Private loops | 57.047872 | 11.591806 | 20.029630 | 31.621436 |

### Isolated command timings

After Cargo finished, I replayed the same library IR and plan seven times
on CPU 0. Each command started a new process. Every object had the same
SHA-256 as the corresponding object read back from the tested archive.
The last column is the median of the paired totals, so the individual
medians need not sum to it.

| Case | Rewrite median ms | Codegen median ms | Paired total median ms |
|---|---:|---:|---:|
| bstr round trip | — | 118.546584 | 118.546584 |
| PNG round trip | — | 349.190818 | 349.190818 |
| PNG loops | 73.858088 | 344.883710 | 420.510310 |

## Full decoder

Nine runs pinned to CPU 0, alternating order. Each file's median covers
decoder construction, header parsing and `next_frame` into a reusable buffer.
Native, round trip and rewritten use the same harness, inputs and flags.
The originals row sums the 15 per-file medians. The last two images use the
3840 × 2160 Exoplanet diagram re-encoded with Sub, adding opaque alpha
for RGBA. The test inflates the IDAT stream and checks every row's filter.
The decoded bytes across all 17 images matched in all three modes.

| Image | Sub rows | Native ms | Round trip ms | Rewritten ms | Native / rewritten |
|---|---:|---:|---:|---:|---:|
| Exoplanet_Phase_Curve_(Diagram).png | 76/2160 | 19.539471 | 19.381191 | 18.854544 | 1.0363× |
| Exoplanet_Phase_Curve_(Diagram)_indexed_gimp.png | 0/2160 | 2.761544 | 2.648978 | 2.634066 | 1.0484× |
| Fantasy_Digital_Painting.png | 1/1486 | 15.200512 | 14.806347 | 14.832779 | 1.0248× |
| Lohengrin_-_Illustrated_Sporting_and_Dramatic_News.png | 0/3982 | 15.576328 | 15.941326 | 15.336253 | 1.0157× |
| Transparency.png | 15/300 | 0.051334 | 0.053938 | 0.050827 | 1.0100× |
| kodim02.png | 10/512 | 2.244428 | 2.331989 | 2.256768 | 0.9945× |
| kodim07.png | 2/512 | 3.023860 | 3.041197 | 2.903777 | 1.0414× |
| kodim17.png | 768/768 | 2.148687 | 2.151809 | 2.056902 | 1.0446× |
| kodim23.png | 1/512 | 2.142284 | 2.161838 | 2.158525 | 0.9925× |
| lorem_ipsum_oxipng.png | 0/534 | 0.303518 | 0.305407 | 0.312826 | 0.9702× |
| lorem_ipsum_screenshot.png | 47/534 | 0.746786 | 0.815285 | 0.771881 | 0.9675× |
| paletted-zune.png | 0/2253 | 5.055690 | 5.081452 | 4.944007 | 1.0226× |
| tango-icon-address-book-new-128-rsvg-convert.png | 15/128 | 0.062037 | 0.062657 | 0.063061 | 0.9838× |
| tango-icon-address-book-new-16.png | 3/16 | 0.004399 | 0.004370 | 0.004417 | 0.9959× |
| tango-icon-address-book-new-32.png | 3/32 | 0.007856 | 0.008056 | 0.008016 | 0.9800× |
| **15 originals** | 941/15889 | 68.868734 | 68.795840 | 67.188649 | 1.0250× |
| Sub RGB | 2160/2160 | 8.506306 | 8.354262 | 6.414506 | 1.3261× |
| Sub RGBA | 2160/2160 | 8.762539 | 8.575689 | 7.821314 | 1.1203× |

Only 941 of the 15,889 original rows explicitly select Sub. The decoder can
also treat first-row Paeth as Sub. On a separate nine-run measurement with
identical executable hashes and flags, the original set took 68.115716 ms
native and 69.423933 ms rewritten (0.9812×). The large Sub files measured
1.2982× for RGB and 1.1402× for RGBA in that run. The mixed corpus results
vary around parity. The consistent gain was on the large all-Sub inputs.

Concatenated pixel SHA-256 is `d2b67d9032c53297881cf0e584893ff0a42a9553b1834b12426b1cfc44f74b2b`.

## Private loops and bstr

Each private-loop run processes 1 MiB 64 times. The bstr control calls
`ByteSlice::is_ascii` on 1 MiB 1024 times. Time is per run.

| Case | Native ms | Pare ms | Native / Pare |
|---|---:|---:|---:|
| ascii | 14.293734 | 0.719007 | 19.8798× |
| hamming | 6.184594 | 1.600830 | 3.8634× |
| sub1 | 14.199823 | 3.634109 | 3.9074× |
| sub2 | 8.627856 | 2.991528 | 2.8841× |
| bstr_ascii | 10.511689 | 10.714136 | 0.9811× |

The bstr round trip measured 1.0102× in the other run. The 406 bytes of
`bstr::ascii::first_non_ascii_byte` were identical across native and round-trip
executables, with SHA-256 `b47cdd25f2b9dcb54ffd08dd82876ef7434e75c3e1479986cc19421745c9382d`.

The synthetic tests cover all lengths through 512, every possible first
non-ASCII position, every pair of Hamming lengths through 512, 32 scan
alignments, chunk tails and the untouched reverse arm. Two separate
members were replaced in the four-CGU build. The direct-link control
exercises four private const-generic specializations.

## ELF audit

All 51 leaves in the archive passed the code SHA-256, length, axiom and
alignment checks. Each linked leaf below had an empty axiom list, a 32-byte
aligned address and a direct call in the executable. Addresses and file
offsets are decimal. The negative controls included changing a linked byte.

Archive SHA-256 is `e1c83966b6d629307c96745f3f8e17a679a8303a5a2657631c25b381f877ddc0`.

Decoder ELF SHA-256 is `12b45338ccc31d8b256de6cd5a7583c0b9cc6e15a579e718d8ac10769bcbf4ed`.

| Symbol | Address | Offset | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| `__pare_prefix_add_u8_s1` | 607904 | 603808 | 170 | `3e2990e5d00bdf96b253a31655756f3675d8cd7969dde5cb39085376f7d19418` |
| `__pare_prefix_add_u8_s2` | 608096 | 604000 | 160 | `bddebd987c74b71ed0a952fe5bd7889d1b7173d1065f95899853009a54503f01` |
| `__pare_prefix_add_u8_s3` | 608256 | 604160 | 180 | `a04b0e560b9020eda96bc811faca8f7e164d997286823ad4e4dcedb8184b77bb` |
| `__pare_prefix_add_u8_s4` | 608448 | 604352 | 150 | `f955f71a197bd31f808d6d61233141fca6bc84d6d8b31bacdac5b33320385542` |

Private crate ELF SHA-256 is `4fafbc71bde2787e328a55bb0c5c03b0d8dba1177275b16e2283fd47ff3d9729`.

| Symbol | Address | Offset | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| `__pare_find_first_non_ascii` | 342656 | 338560 | 264 | `f163cfcd6974af3571b456d394887ed0828769ebbd06961a0f86c1c8ff435fd8` |
| `__pare_hamming_u8` | 342944 | 338848 | 181 | `cda0f12f9a105cf9f3c02554587f31e3c86d3a2bbb7db8cb2a6e2abbd810bae7` |
| `__pare_prefix_add_u8_s1` | 343136 | 339040 | 170 | `3e2990e5d00bdf96b253a31655756f3675d8cd7969dde5cb39085376f7d19418` |
| `__pare_prefix_add_u8_s2` | 343328 | 339232 | 160 | `bddebd987c74b71ed0a952fe5bd7889d1b7173d1065f95899853009a54503f01` |
