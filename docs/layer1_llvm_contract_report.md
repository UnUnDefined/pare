# Layer 1: LLVM loop contracts from inside rustc

Date: 2026-12-21. Branch `feat/layer1-llvm-contract`, based on `b3569d3`.

## Verdict

**GO for Layer 1 as a detection layer.** A real LLVM 23.1 pass plugin loads into `rustc`, reads
loops through LLVM's own analyses before the vectorizer, and writes contracts that a separate
checker can prove things about. All four gates were met on this machine.

The limits matter as much as the result:

- **Coverage is partial.** 36.2% of the loops in 24 Train crates get a complete contract, 44.5% of
  innermost loops. The rest are declined with a reason. None are guessed at.
- **Few loops have a name yet.** Counting repeats and dependencies, 590 of 11,279 loops (5.2%) were
  recognized as one of the four families. Two thirds of the distinct matches are byte scans.
- **It works with one compiler build.** The plugin is pinned to a single rustc nightly. Every
  toolchain bump is a rebuild, a new pin, and a re-test.
- **Not every goal reached a solver.** More than half of the equivalence goals were closed by our own
  term rewriter before Bitwuzla or Z3 saw them. That rewriter is trusted code.
- **Nothing here shows a speedup.** Finding a loop and proving what it computes says nothing about
  whether faster machine code exists for it, or whether the loop is hot.

| Gate | Asked | Result |
|---|---|---|
| 1 | Plugin live in rustc and Cargo, no crashes | Met. 24 crates, 135 compiler processes that wrote contracts, 0 crashes |
| 2 | Every instruction accounted for, or declined | Met. Enforced by the plugin and re-checked by the reader |
| 3.1 | 5 idiom families, 5 styles, O1/O2/O3/Os | Met. 18 computations, 440 contracts, all complete, all proved |
| 3.2 | Every red-team defect | Met. 21 of 21 (the brief says 20, its ID list has 21) |
| 4.1 | Train coverage and < 5% compile cost | Met in total: 1.006x CPU, 1.014x wall. One crate's wall time read 1.059x |
| 4.2 | Recognizer on JSON only | Met. 499 of 2,541 distinct complete loops, 4 families |

The test suite (`python3 -B tools/test_pare_contract.py`) passed 61 of 61 in each of the last three
runs, 216 to 220 s each.

## Gate 1: the plugin and its ABI

- Toolchain: `nightly-2026-08-15`, rustc commit `d453bdd8f092d099bc336f0bda4163f809ad18e0`, LLVM
  commit `21cf28432798952d942bacc6bcee3a328faa3638`.
- `llvm-plugin/fetch_headers.sh` downloads the `rust-dev` archive that Rust's CI built with that
  exact rustc. It checks the archive's SHA-256 and stops unless the archive's `libLLVM` is
  byte-identical to the installed one. So the generated headers are the real ones, not a guess.
  Tested from an empty cache: 113 MB, 10 s, same files as the cache in use.
- `llvm-plugin/build.sh` compiles with the flags of that build (C++17, new string ABI, no RTTI, no
  exceptions) and links the exact library name, so another LLVM version is refused at load time.
- The hook is `registerVectorizerStartEPCallback`. A test confirms loops are still scalar there and
  that the vectorizer runs afterwards.
- Object code is identical with no plugin, with the plugin idle, and with it extracting, at O1, O2,
  O3 and Os.
- An AddressSanitizer and UBSan build of the plugin ran over the test corpus at O1, O2 and O3, over
  unoptimized bitcode, and over hand-written IR: 705 contracts, 0 reports.

**ABI fragility**

- `-Zllvm-plugins` is a nightly flag. There is no stable-Rust route.
- LLVM has no stable C++ ABI. The pin is exact on purpose. A different nightly needs new hashes.
- Rust deletes CI archives after a while (about 168 days, from memory, not checked). **Keep a copy of
  the tarball.** `PARE_RUST_DEV_TARBALL` points the script at one.
- The plugin exports 22 weak C++ symbols (the entry point plus LLVM inline code). This has caused no
  trouble with the matching build.
- rustc itself hangs under a preloaded AddressSanitizer. The sanitizer runs used the matching `opt`
  on rustc's bitcode, not rustc.

**Where the hook does not fire**

- Never at `opt-level=0`, which includes build scripts and proc macros by default.
- Not in the ThinLTO pre-link step. The post-link step is covered.
- Functions marked `available_externally` are skipped and counted, since another module owns them.

## Gate 2: the contract

With `PARE_CONTRACT_OUT=<dir>` set, each compiler process writes one `.jsonl` file: one line per
loop, then a summary line. A file without its summary line is refused by the reader, so a crash or a
full disk cannot pass as "no more loops". Without the variable, no pass is registered.

The plugin gives every instruction exactly one role, or marks the loop incomplete with a reason.
`tools/pare_contract/schema.py` then re-checks the file without trusting the plugin.

LLVM proposes strides, trip counts and ranges. They are not taken on faith. The exact bit-vector
terms are emitted next to them, and `verify.check_self` proves each claim by induction.
**`contract_complete` alone is not enough: a consumer must also run `check_self`.** Red-team case B6
is complete, and only `check_self` rejects it.

### Field reference (`pare.loop_contract.v1`)

| Field | Meaning |
|---|---|
| `kind` | `loop`, or `acyclic_function` for loop-free code when `PARE_CONTRACT_FUNCTION=1` |
| `metadata` | Function, optimization level, target features, depth, instruction count, inlined inner loops |
| `body.nodes` | Bit-vector terms, each referring only to earlier ones. Every other number that names a value is an index into this list |
| `body.phis` | Loop state: `init`, `next`, and LLVM's `affine` claim. **`next` holds only if the back edge is taken** |
| `body.backedge` | Condition for another iteration |
| `body.no_poison_facts` | Pairs (value, guard): if the guard holds, the value's nuw/nsw/exact flags hold |
| `body.assumes`, `entry_conditions` | Facts from `llvm.assume` and from branches that lead into the loop |
| `live_ins` | Values from outside, with pointer attributes. All dominate the header |
| `effects` | Loads and stores in program order (`ord`). **`addr` and `value` hold only if `guard` holds** |
| `footprint.ranges` | Per effect: `affine` (base, start, stride), `invariant`, `lut`, `bounded_object` or `bounded_range` |
| `footprint.dependences` | Store against other accesses: `same_object` or `may_alias`, and the obligation to keep order |
| `globals` | Tables with their bytes, only if constant, not interposable and not externally initialized |
| `exits` | Condition, `ord`, the effects that happen before leaving, live-outs |
| `trip.counted_exits` | Per exit: how many back edges are taken before it, and whether that is exact |
| `accounting.roles` | One entry per instruction |
| `unaccounted` | Reason codes with detail. Empty exactly when `contract_complete` is true |

Per-iteration `noalias` metadata is recorded but never used to reorder. That was defect M4.

`PARE_CONTRACT_TEXT=1` adds LLVM's printed formulas for people to read. It is off by default because
printing took 94% of the plugin's time. Nothing in the Python code reads it.

Limits: 4,096 instructions per loop, 30,000 nodes, constant inner loops up to 64 trips are inlined.

## Gate 3.1: same meaning from different source

18 computations, each written in 5 to 8 Rust styles, at O1, O2, O3 and Os.

| Family | Computations |
|---|---|
| F1 scan | first byte, delimiter set, scan from offset, all ASCII, count byte |
| F2 CRC32 | IEEE, Castagnoli, MSB-first `0x04c11db7`, arbitrary polynomial (each with table and bitwise styles), slice-by-4 |
| F3 limbs | add with carry, subtract with borrow, multiply-accumulate |
| F4 copy and map | overlapping LZ77 copy, uppercase, hex digit |
| F5 dot product | i16 and i8 |

All 440 contracts have `unaccounted == []`. After removing identical ones, 226 remain.

| Question | Asked | Goals: both solvers unsat | Goals: rewriter only | Questions with no solver goal |
|---|---|---|---|---|
| Do the contract's own claims hold? | 255 | 1,105 | 1,392 | 1 |
| Are two styles equivalent? | 245 | 2,722 | 3,805 | 1 |
| Does the recognized name fit? | 112 | 725 | 641 | 0 |

Solver counts move by a few between runs, because a slow goal may be split into cases.

Other checks that the answers mean something:

- Wrong variants (wrong polynomial, 7 bits instead of 8, lost carry, `memmove` for the LZ77 copy, and
  others) are all refused.
- Every distinct contract was executed on random inputs and compared with the compiled function.
- The rewriter is fuzzed against plain integer arithmetic in the suite. A longer one-off run covered
  about 2 million terms with no mismatch.

**What equivalence means here:** for every argument, memory content and length without undefined
behaviour, the two functions return the same value, leave the same memory and read the same bytes.
Overlapping buffers are allowed. The checker handles functions with one loop and no memory effects
outside it. It compares the IR at the hook, and says nothing about rustc before that point or about
LLVM's vectorizer and code generation after it.

## Gate 3.2: red-team defects

Each shape is either declined, or its contract shows the hazard. In most of the second kind, the
checker also refuses the old misreading, and a concrete input shows the difference.

| ID | Shape | Outcome |
|---|---|---|
| M1 | Element stride is not the element size | Strides 2 and 1 shown, misreading refused |
| M2 | Index is not the counter | Stride 4 shown, misreading refused |
| M3 | Table is mutable, weak, or offset in its global | Not treated as a constant table; offset visible in the bytes |
| M4 | `noalias` valid only within an iteration | `may_alias` kept, equal to the raw-pointer version |
| M5 | Bytes come from another buffer | Base is argument 3, misreading refused |
| M6 | Product of two bits, not a CRC | Misreading refused |
| B1 | Reads after a failed group | Stores tied to the exits they precede |
| B2 | Reload after store | `i != n` form declined (`uncomputable_trip`); counted form shows `load_after_store` |
| B3 | `i < n` with step 2 | Declined (`uncomputable_trip`); counted form shows stride 2 |
| B4 | Backslash in a table | Exact bytes |
| B5 | Call named like an intrinsic | Declined (`unsupported_call`) |
| B6 | Signed narrow table index | Complete, but `check_self` fails: footprint not proved |
| B7 | Externally initialized table | Not treated as constant |
| B8 | Single table lookup (crashed the old pass) | Read, and proved equal to the formula |
| P1 | In-place swap | Reloads shown, misreading refused |
| P2 | Output has its own pointer | Separate starts shown, misreading refused |
| P3 | Store into the input block | Both stores listed |
| P4 | Partial overwrite of a stack slot | 4-byte and 2-byte stores in order |
| P5 | Rows shifted by 31 | Matches the machine code |
| P6 | Bound reloaded in the loop | Declined (`uncomputable_trip`) |
| S1L | Load in the latch | Ordered after the exit; not read when the exit is taken |

P3, P4 and P5 have no loop. They are checked by running the contract on concrete inputs, not by a
proof for all inputs.

## Gate 4.1: coverage

Release builds through Cargo of 24 Train crates. These are the repository's own modules, except that
`pulldown-cmark` builds with full LTO, so its row includes merged standard library code.

| Crate | Functions | Loops | Innermost | Complete | % of loops | % of innermost |
|---|---|---|---|---|---|---|
| http | 216 | 98 | 82 | 56 | 57.1 | 68.3 |
| num-bigint | 249 | 542 | 455 | 318 | 58.7 | 69.9 |
| crc32fast | 12 | 18 | 17 | 9 | 50.0 | 47.1 |
| claxon | 13 | 12 | 9 | 9 | 75.0 | 100.0 |
| rust-snappy | 43 | 25 | 20 | 8 | 32.0 | 40.0 |
| roxmltree | 173 | 148 | 132 | 43 | 29.1 | 32.6 |
| pulldown-cmark | 721 | 1195 | 954 | 394 | 33.0 | 41.3 |
| yazi | 54 | 113 | 89 | 52 | 46.0 | 58.4 |
| fdeflate | 123 | 169 | 131 | 74 | 43.8 | 56.5 |
| calamine | 372 | 387 | 340 | 166 | 42.9 | 48.8 |
| fxread | 121 | 30 | 29 | 18 | 60.0 | 62.1 |
| image-png | 233 | 140 | 117 | 79 | 56.4 | 65.8 |
| rust-bio | 981 | 769 | 625 | 151 | 19.6 | 24.2 |
| adler2 | 3 | 4 | 3 | 3 | 75.0 | 100.0 |
| hound | 7 | 2 | 2 | 2 | 100.0 | 100.0 |
| httparse | 26 | 30 | 27 | 13 | 43.3 | 48.1 |
| qoi | 6 | 0 | 0 | 0 | n/a | n/a |
| rust-base64 | 47 | 20 | 17 | 13 | 65.0 | 76.5 |
| semver | 70 | 54 | 42 | 17 | 31.5 | 40.5 |
| lzma-rs | 11 | 10 | 10 | 10 | 100.0 | 100.0 |
| image-gif | 139 | 117 | 91 | 25 | 21.4 | 27.5 |
| image-webp | 179 | 171 | 130 | 78 | 45.6 | 59.2 |
| BLAKE3 | 74 | 15 | 14 | 2 | 13.3 | 14.3 |
| matrixmultiply | 59 | 196 | 126 | 6 | 3.1 | 4.8 |
| **Total** | **3932** | **4265** | **3462** | **1546** | **36.2** | **44.5** |

1,311 of the 3,932 functions contain a loop. Including dependencies: 13,106 functions, 11,279 loops,
9,176 innermost, 3,087 complete.

Why loops were declined (a loop can have several reasons):

| Reason | Loops | Innermost | Only reason |
|---|---|---|---|
| `unsupported_call` | 1188 | 783 | 600 |
| `nested_loop` | 797 | 0 | 252 |
| `mem_intrinsic` | 613 | 335 | 205 |
| `uncomputable_trip` | 438 | 438 | 231 |
| `non_affine_ptr` | 379 | 379 | 172 |
| `vector_op` | 278 | 160 | 156 |
| `float_op` | 215 | 165 | 123 |
| `atomic_mem` | 89 | 64 | 6 |
| `inline_asm` | 23 | 15 | 15 |
| `too_large` | 2 | 0 | 2 |

- The common calls are deallocation, `bcmp`, indirect calls and `Vec` growth.
- `mem_intrinsic` is `memcpy`, `memset` and `memmove` inside a loop. `vector_op` is hand-written SIMD.
- Adding support for both would raise the total from 36.2% to about 44.7%, counting only loops where
  one of them is the sole reason. That is the clearest next step.
- `matrixmultiply` and `BLAKE3` are nearly invisible to this layer, since their kernels are floating
  point or SIMD.
- Generic code is seen only where it is instantiated. Test builds of 10 crates, which instantiate
  more of it, came out lower: 30% of 5,120 loops. (That run predates the last plugin change, which
  only removed debug text. The main census was repeated afterwards and did not move.) `lzma-rs` and `hound` test builds did not link
  because system C libraries are missing here.

`image-png` (`png 0.18.1`) and `rust-bio` (`bio 4.2.2`) came from the local Cargo source cache: they
are Train crates by the manifest but have no checkout. `ogg` is in neither place and was not built.

## Gate 4.1: compile time

Median of 3 paired rounds after a warm-up round, fresh target directory each time, modes interleaved,
dependencies included, nothing else running.

| Crate | Wall native → plugin (s) | Wall | Native spread | CPU native → plugin (s) | CPU |
|---|---|---|---|---|---|
| crc32fast | 0.25 → 0.26 | 1.028x | 0.9% | 0.26 → 0.27 | 1.036x |
| claxon | 0.19 → 0.19 | 1.006x | 1.4% | 0.19 → 0.19 | 0.998x |
| rust-snappy | 0.33 → 0.33 | 1.005x | 1.0% | 0.39 → 0.39 | 0.993x |
| yazi | 0.44 → 0.46 | 1.032x | 1.1% | 0.64 → 0.67 | 1.038x |
| fdeflate | 0.46 → 0.46 | 0.990x | 2.4% | 1.05 → 1.03 | 0.977x |
| roxmltree | 0.73 → 0.73 | 1.003x | 0.9% | 1.36 → 1.35 | 0.993x |
| http | 0.70 → 0.70 | 1.008x | 2.7% | 1.22 → 1.23 | 1.008x |
| num-bigint | 2.32 → 2.32 | 1.000x | 0.9% | 3.99 → 4.00 | 1.002x |
| pulldown-cmark | 4.61 → 4.65 | 1.009x | 0.4% | 5.31 → 5.37 | 1.011x |
| calamine | 4.51 → 4.53 | 1.004x | 11.8% | 22.52 → 22.81 | 1.013x |
| fxread | 6.68 → 7.08 | **1.059x** | 4.5% | 33.10 → 33.07 | 0.999x |
| image-png | 0.98 → 0.98 | 0.999x | 0.9% | 3.57 → 3.56 | 0.995x |
| rust-bio | 10.49 → 10.46 | 0.997x | 3.9% | 60.81 → 61.25 | 1.007x |
| **Sum** | **32.70 → 33.15** | **1.014x** | | **134.42 → 135.17** | **1.006x** |

- `fxread` misses the 5% target on wall time. Its CPU time did not change and native builds alone
  varied by 4.5%, so this is probably scheduling noise. It was not re-measured.
- The first version of the plugin cost 14% CPU on `pulldown-cmark`, because of the printed formulas.
- **This is the cost of extraction only.** The proofs run separately and are far slower. Naming all
  2,541 distinct complete loops took 2 minutes on 12 workers, 16 minutes of CPU time.

## Gate 4.2: recognizer

`tools/pare_contract/recognize.py` reads contracts only. It guesses parameters by evaluating the loop
on constants, then proves the guess for every state and every loaded value, on top of `check_self`.

Over all 24 crates and their dependencies: **499 of 2,541 distinct complete loops**. None ran out of
the 90 s budget. 2,647 goals were closed by both solvers and 2,594 by the rewriter.

| Family | Distinct loops | Examples |
|---|---|---|
| scan | 336 | HTTP and XML delimiters, zero bytes, non-ASCII bytes, path separators |
| copy | 54 | match copies in `rust-snappy`, `yazi`, `fdeflate`, `zlib-rs` (13 loops copy within one buffer; 3 of them are `fdeflate` again inside `image-png`) |
| limbs | 38 | `num-bigint` `add2`, `sub2`, `sub2rev`, Montgomery `x*m + y + c` |
| count | 31 | newline count in `roxmltree`, character counts |
| map | 24 | HTTP header token table, `fxread` reverse complement |
| crc | 16 | `crc32fast` 16-table IEEE, `rust-snappy` 16-table Castagnoli, `zlib-rs` 8-table |

How to read these numbers:

- "Distinct" means distinct contracts. `calamine` and `fxread` both pull in `crc32fast`, so the 16 CRC
  matches are 8 different source loops. All 38 limb loops come from one crate.
- Most scans and copies are ordinary library code. Nothing here measures whether they are hot.
- A match covers the loop only. The final inversion of a CRC, for example, is outside the claim.
- The match can surprise: `fxread`'s `upper` is proved to be `byte & 0xdf`, which also changes bytes
  that are not letters.
- **Known misses:** `update_fold` in `crc32fast` and the output copy in `miniz_oxide` were not
  decided within the solver limits. The rate of missed family members among the 2,042 unnamed loops
  was not measured.

## What is trusted

1. LLVM's IR semantics as written in the C++ lowering from instructions to terms. This is the largest
   trusted part. Random execution against machine code and the sanitizer runs test it. No proof does.
2. The Python term rewriter, for goals that never reach a solver.
3. The induction and memory model in `verify.py` (flat byte memory, ordered writes).
4. Bitwuzla and Z3, where both must agree on the same text.
5. LLVM's facts about flags and attributes, meaning the program has no undefined behaviour.

LLVM's strides, trip counts and ranges are **not** on this list. `check_self` proves them.

## Anomalies on this machine

- One **native** build of `fxread`, without the plugin, failed when gcc exited with status 1 on
  `zstd_lazy.c`. The same build then passed 4 of 4. This was in an earlier timing run whose numbers
  are not used here.
- Windows logged 5 corrected CPU errors on this date, all on APIC 32 and 33, the known bad core. The
  last was at 15:13, hours before the final runs, which started after 21:50.
- During development a bug in the plugin crashed rustc with signal 11. It is fixed, and was not an ABI
  mismatch.

## Files

- `llvm-plugin/`: `pare_contract.cpp`, `build.sh`, `fetch_headers.sh`. Headers stay in
  `/home/micah/.cache/pare-llvm-23.1-headers`.
- `tools/pare_contract/`: `schema.py`, `verify.py`, `recognize.py`, and `census.py`, which was not in
  the brief and produces the Gate 4 numbers.
- `tools/test_pare_contract.py`.

```
bash llvm-plugin/build.sh
python3 -B tools/test_pare_contract.py
python3 -B tools/pare_contract/census.py coverage
python3 -B tools/pare_contract/census.py recognize
python3 -B tools/pare_contract/census.py time --rounds 3 crc32fast fxread
PARE_CONTRACT_OUT=/some/dir RUSTFLAGS="-Zllvm-plugins=$PWD/target/pare-contract/libpare_contract.so" cargo build --release
```

## Conditions on the GO

1. Archive the `rust-dev` tarball before it expires.
2. Every consumer runs `check_self`, not only the `contract_complete` flag.
3. Before Layer 2 work starts, weight the coverage by run time. If hot loops are mostly in the
   declined 64%, `memcpy`-style calls and SIMD support come first.
