# Train IR discovery · 20 December 2026

## What changed with consumers

The library builds produced 27,130 loops. The 142 unit and integration test modules contributed 49,565 more. For example, QOI went from 0 loops in its library to 103 in its test modules, Hound from 2 to 179, Prost from 2 to 16,425 and ndarray from 20 to 7,584. The test modules include instantiated generic dependencies, test code and some repeated library code. These are emitted loop instances. They do not measure execution frequency or the number of unique source loops.

**33 loops passed the structural gate.** Five library and 27 test instances in needletail expose the complete position of a single-byte delimiter. One bitpacking test instance exposes a zero-seeded, in-place prefix sum of 128 u32 elements. Only the prefix sum has a matching key in the 51-entry certificate store at the base revision. An installed key still requires proof, ABI and target checks before substitution. This run made no substitutions.

## Full Train scan

Each row combines every primary library and test module of a single Train repository. MB is decimal, with six places to preserve exact bytes. Time is the sum of the scanner's three-decimal `scan_ms` values from individual release processes with `--json --census`. It covers IR reading, recognition and finding serialization. It excludes startup, Cargo, external JSON processing, Z3 and output writes. These are single observations on a shared workstation, without a forced disk cache flush.

| Train ID | .ll MB | Scan ms | Loops | Findings | Actionable | can_rewrite_loop | Z3 laws |
|---|---:|---:|---:|---:|---:|---:|---:|
| bstr | 27.518599 | 27.467 | 353 | 33 | 33 | 0 | 0 |
| httparse | 7.725022 | 10.333 | 57 | 0 | 0 | 0 | 0 |
| rust-csv | 44.092078 | 44.327 | 311 | 2 | 2 | 0 | 0 |
| pulldown-cmark | 25.644221 | 44.067 | 1035 | 19 | 19 | 0 | 0 |
| image-png | 19.911089 | 47.550 | 942 | 38 | 38 | 0 | 0 |
| tiny-skia | 12.197527 | 25.295 | 278 | 0 | 0 | 0 | 0 |
| hound | 4.272749 | 8.628 | 181 | 0 | 0 | 0 | 0 |
| qoi | 2.232577 | 5.410 | 103 | 0 | 0 | 0 | 0 |
| rust-bio | 68.708806 | 164.313 | 4365 | 33 | 21 | 0 | 3 |
| needletail | 14.414477 | 32.908 | 530 | 64 | 64 | 32 | 0 |
| lz4_flex | 27.462267 | 22.858 | 238 | 2 | 2 | 0 | 0 |
| fdeflate | 4.505587 | 11.121 | 354 | 2 | 1 | 0 | 2 |
| rust-base64 | 15.809249 | 34.529 | 819 | 18 | 15 | 0 | 0 |
| rust-snappy | 1.443617 | 1.731 | 26 | 0 | 0 | 0 | 0 |
| arrow-rs | 226.049163 | 428.542 | 9168 | 527 | 396 | 0 | 19 |
| roaring-rs | 111.441753 | 238.914 | 7412 | 65 | 11 | 0 | 0 |
| bitpacking | 105.797385 | 103.649 | 179 | 6 | 6 | 1 | 0 |
| prost | 377.295795 | 677.575 | 16427 | 1 | 1 | 0 | 0 |
| candle | 201.075432 | 487.836 | 22837 | 2056 | 62 | 0 | 22 |
| ndarray | 102.890506 | 210.063 | 7604 | 179 | 8 | 0 | 2 |
| statrs | 24.696981 | 57.522 | 2016 | 48 | 10 | 0 | 2 |
| crc32fast | 3.382318 | 7.574 | 232 | 0 | 0 | 0 | 0 |
| BLAKE3 | 2.336859 | 4.662 | 80 | 0 | 0 | 0 | 0 |
| petgraph | 8.539100 | 15.445 | 1079 | 0 | 0 | 0 | 0 |
| clap | 3.242104 | 3.671 | 69 | 0 | 0 | 0 | 0 |
| **Sum** | 1442.685261 | 2715.990 | 76695 | 3093 | 689 | 33 | 50 |

A law is one proved absorber or merge for a distinct typed recurrence within the row. A merge counts once even when it required several queries. The rows sum to 50 laws. Deduplicating across the corpus gives **34 distinct laws on 20 recurrences**, comprising 14 absorbers and 20 merges, with zero timeouts. The counts include folds that LLVM already vectorized. The solver memo key includes the step, word width, solver version, search implementation hashes and timeout. The solver budget is 3,000 ms per unique step.

| Build | Modules | .ll MB | Scan ms | Loops | Scalar | 128-bit | Findings | Actionable | Bound | Distinct laws |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lib | 25 | 313.757539 | 673.738 | 27130 | 16910 | 1707 | 2307 | 276 | 5 | 24 |
| tests | 142 | 1128.927722 | 2042.252 | 49565 | 38730 | 4496 | 786 | 413 | 28 | 22 |
| Both | 167 | 1442.685261 | 2715.990 | 76695 | 55640 | 6203 | 3093 | 689 | 33 | 34 |

## Which loops occur most often

The scanner counts natural loops, including enclosing loops. It attempts recognition on innermost loops. The optional census counts innermost scalar and 128-bit loops with each opcode pattern, including loops whose effects or address arithmetic prevent recognition. Rows overlap. Width is the scanner's IR heuristic, with 256 bits or more in the wide bucket. A scalar or narrow remainder of a wide loop is ineligible, as is an overflow-flag reduction.

| Pattern in innermost loop | Scalar | 128-bit |
|---|---:|---:|
| Byte load | 5458 | 1622 |
| i32 store | 5011 | 402 |
| Scalar byte comparison | 2990 | 44 |
| Byte store | 2841 | 80 |
| Double load | 2172 | 160 |
| Overflow intrinsic | 1809 | 53 |
| Double multiply or FMA | 778 | 80 |
| 64-bit population count | 40 | 3 |

- **Checked maps** account for 396 actionable findings in arrow-arith, 198 per mode. The totals include 80 signed 64-bit additions, 112 signed 64-bit subtractions, 28 each of signed 32-bit addition and subtraction, 8 unsigned additions, 4 unsigned subtractions and 136 generic maps. Unsigned carry and borrow comparisons explain the six extra cases per mode over the earlier intrinsic-only count. The 92 overflow reductions have no early exit. A failure edge, error spills or multiple results preclude a simple loop replacement.
- **Byte searches** account for 171 actionable single-key scans, led by needletail (64), rust-bio (21) and pulldown-cmark (19). Bstr supplies 26 non-ASCII searches, including 12 narrow loops. Image-png supplies 24 in-place byte prefixes across six strides. Some prefixes begin with a nonzero carry or resume a prior sweep. Calling a zero-seeded kernel on that range would change results.
- **Floating point** includes 40 f64 dot products, 17 actionable across statrs (9), candle-core (4) and ndarray (4). The 13 f64 SAXPY and 3 f64 affine matches were wide loops or their remainders. The f64 ReLU recognizer was exercised by generated controls only. Discovery preserves the distinction between FMA and separate multiply/add in the metadata. Reassociation and contraction need independent authorization.
- **Bitsets** account for 48 direct and 6 AND population-count reductions in roaring. All 54 were wide or resumed wide work. The OR, XOR and AND-NOT reductions matched generated controls. Several in-place SIMD implementations in the real IR instead count bytes after a bitcast and have additional stores. Those do not satisfy the pure i64 reduction rule. No narrow bitset speedup is inferred.
- **Folds** account for 2,142 findings, only one actionable. A 64-bit step in statrs reassociates to an additive summary with item map `x*x*x - x`. Z3 checked the original step against that map. The tuple controls cover min/max, sum with sum of squares, and Adler32. The Adler proof checks concatenation identities with a length and two differences over integers before reduction modulo 65,521. The recognizer requires byte inputs and the reduced initial state (1, 0). Tuple and mapped-square controls are excluded from the Train counts.

## How to read a rewrite candidate

Every actionable hit has a `rewrite_spec`. A rejected candidate can have partial bindings. Missing blocks and missing result PHIs are JSON null. Block names omit the IR label sigil. Register names retain it. Typed operands include immediate constants when the IR specializes a parameter. Pointer operands are ordered by kernel role, followed by length and scalar parameters. In-place scans have one pointer, maps place the destination first, and the reverse-complement table needs all 256 bytes to match before it can select the IUPAC key.

The gate checks for a unique entry edge and a clean exit, correct length units, complete streams, zero origins and seeds, compatible alias evidence and no unbound users outside the loop. A conditional empty-slice guard can bypass the loop to the same exit. A search may pass through a private comparison and assume block on its way to the result PHI. An additional live-out, an unresolved bound or an unhandled multi-exit shape keeps the flag false. Conservative exclusions include vector bodies, arbitrary folds and checked maps with error paths.

This example is from a needletail library loop.

```json
{
  "can_rewrite_loop": true,
  "cert_available": false,
  "cert_key": "bytes:find_first_delim1",
  "exit_bb": "bb16",
  "header_bb": "bb23.i.i",
  "noalias_safe": true,
  "preheader_bb": "bb2.i",
  "result_phi": {
    "incoming": "%i.sroa.0.07.i.i",
    "incoming_bb": "bb5.i4",
    "name": "%ret.sroa.5.1.i",
    "ty": "i64"
  },
  "ssa_args": [
    {
      "name": "%_17.i",
      "ty": "ptr"
    },
    {
      "name": "%_0.sroa.3.0.i",
      "ty": "i64"
    },
    {
      "name": "32",
      "ty": "i8"
    }
  ]
}
```

`cert_key` is the canonical lookup key. `cert_available` checks its presence in the embedded TSV. The base store lacks `bytes:find_first_delim1`, the new bitsets, checked maps and f64 keys. `can_rewrite_loop` describes structural binding only. A consumer must fail closed if it cannot validate the key and its exact semantics. A null `result_phi` is expected for an in-place operation with no escaping value.

## Controls and isolation

Petgraph and clap_lex had zero findings across 1,079 and 69 loops respectively. The LZ4 library had zero across 26 loops. In the 212 LZ4 test loops, two genuine line-reader instantiations load one byte, compare it to decimal 10, advance by one on a miss and expose the index on a hit. The test suite verifies those witnesses in the IR. Both are counted and both fail the rewrite gate. Across these three controls there were **zero observed false positives and zero structurally eligible loops**.

The audit returned `[]` for Train names, application symbol literals and symbol or hint predicates. A separate control renames every generated definition and drops comments, then compares classes, blocks and bindings. Optimized Rust controls run with native code generation and with both vectorizers disabled. Textual fixtures also cover exact signed/unsigned intrinsics, 128-bit versus 256-bit ctpop, changed table bytes, extra exits and live-outs, nonzero starts and ambiguous aliasing.

The only manifest edits are the three Train package selectors. All 25 original checkouts passed read-only Git status and revision checks. Cargo worked in temporary source copies. No Validation or Sealed Test repository was accessed.

All local checks passed on the implementation at `2390d5e`. The locked Cargo suite passed 8 tests including the doctest. The IR suite passed 13 tests, the fold search suite passed 8, and the fast suite verified 51 certificates, ran 44 generated kernels and rejected all 14 decoys and 3 tamper cases. Both rustfmt and Clippy with warnings denied passed. Replaying every distinct step with fresh solvers reproduced the stored results. Constant substitutions can reject a candidate with a counterexample. They cannot prove a law.

## Reproduction

The implementation is on `feat/iter3-train25-ir`, based on `feat/ood-unified` at `671eee1`. The run used WSL2 x86-64 on an Intel Core i9-14900K, Rust nightly 2026-08-15 (rustc d453bdd8f, LLVM 23.1.0), Python 3.12.16 and Z3 4.16.0.

```powershell
wsl -d ml-workstation -- bash -c '
export PATH="/home/micah/envs/simd-bridge/bin:$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin"
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
cd /home/micah/work/pare-ood/wt-iter3-ir
python tools/pare_train_monomorph.py --mode all
cargo test --locked
python tools/test_pare_ir.py
python tools/test_pare_fast.py
python tools/test_fold_search.py
cargo fmt --check
cargo clippy -- -D warnings
'
```

Use `--mode scan` to reuse the recorded inputs or `--mode build` to rebuild only. The table uses the final scan of the rebuilt inputs with the updated solver. The default uses four concurrent repositories and five Cargo jobs per repository. The script accepts only Train IDs, never clones, and checks Git status with optional locks disabled before and after work. Both modes use release optimization, native CPU for the primary units, and release LTO disabled. The library uses `cargo rustc --lib`. A workspace wrapper adds `--emit=llvm-ir,link` only to primary test units of `cargo test --tests --no-run`. No test executable is run during the harvest.

Build scope follows the manifest selectors and Cargo's default members. Petgraph's front package has almost no implementation code, so its test build also selects the same workspace's petgraph-core with `test-utils`. The private Hound manifest omits the example-only cpal dependency because ALSA development files are absent. The private QOI copy skips the C-reference harness `test_gen.rs` and libqoi because the checkout lacks the submodule header. Five QOI test modules still compiled.

The sibling `train25_harvest/<id>/monomorph/` directory holds compiler logs, `inputs.json`, the isolated target directory and `discovery.json` with each finding and solver transcript. The shared summary is `train25_harvest/train25-monomorph.json`. The solver cache is `train25_harvest/train25-laws.json`. The following table records source revisions and separates the two scans. Paired values are library / test totals.

| Train ID | Revision | Test modules | MB | Scan ms | Loops | Findings | Actionable | Bound | Z3 laws |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bstr | `cb7e1d40741c` | 1 | 4.511 / 23.008 | 4.076 / 23.391 | 64 / 289 | 8 / 25 | 8 / 25 | 0 / 0 | 0 / 0 |
| httparse | `d84af9628947` | 2 | 0.166 / 7.559 | 0.688 / 9.645 | 24 / 33 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| rust-csv | `05612e87e6e9` | 2 | 2.027 / 42.065 | 2.293 / 42.034 | 37 / 274 | 0 / 2 | 0 / 2 | 0 / 0 | 0 / 0 |
| pulldown-cmark | `a9dc6d936412` | 6 | 6.544 / 19.100 | 13.463 / 30.604 | 362 / 673 | 10 / 9 | 10 / 9 | 0 / 0 | 0 / 0 |
| image-png | `6f79aaacd121` | 4 | 2.510 / 17.402 | 8.088 / 39.462 | 214 / 728 | 19 / 19 | 19 / 19 | 0 / 0 | 0 / 0 |
| tiny-skia | `3f723f61b255` | 2 | 5.090 / 7.108 | 12.120 / 13.175 | 239 / 39 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| hound | `9a11bf0f8229` | 1 | 0.124 / 4.149 | 0.270 / 8.358 | 2 / 179 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| qoi | `81c14c4b637c` | 5 | 0.039 / 2.194 | 0.104 / 5.306 | 0 / 103 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| rust-bio | `1493d647a97e` | 2 | 7.921 / 60.787 | 20.765 / 143.548 | 830 / 3535 | 8 / 25 | 2 / 19 | 0 / 0 | 0 / 3 |
| needletail | `e91d6f184982` | 4 | 2.017 / 12.398 | 5.012 / 27.896 | 82 / 448 | 10 / 54 | 10 / 54 | 5 / 27 | 0 / 0 |
| lz4_flex | `f0be2c9aad80` | 3 | 0.359 / 27.103 | 1.012 / 21.846 | 26 / 212 | 0 / 2 | 0 / 2 | 0 / 0 | 0 / 0 |
| fdeflate | `a13ea986916c` | 1 | 1.914 / 2.591 | 4.850 / 6.271 | 162 / 192 | 1 / 1 | 0 / 1 | 0 / 0 | 2 / 2 |
| rust-base64 | `0695a61d83f5` | 3 | 0.371 / 15.438 | 1.101 / 33.428 | 23 / 796 | 0 / 18 | 0 / 15 | 0 / 0 | 0 / 0 |
| rust-snappy | `29fcab53647b` | 1 | 1.419 / 0.025 | 1.685 / 0.046 | 26 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| arrow-rs | `84c8e82d859f` | 1 | 80.151 / 145.899 | 159.405 / 269.137 | 3728 / 5440 | 244 / 283 | 198 / 198 | 0 / 0 | 0 / 19 |
| roaring-rs | `59b856672f0b` | 37 | 8.362 / 103.080 | 23.635 / 215.279 | 1085 / 6327 | 31 / 34 | 0 / 11 | 0 / 0 | 0 / 0 |
| bitpacking | `bb6341a3e160` | 1 | 51.462 / 54.336 | 48.307 / 55.342 | 10 / 169 | 0 / 6 | 0 / 6 | 0 / 1 | 0 / 0 |
| prost | `894f4a7f9c41` | 1 | 0.184 / 377.112 | 0.361 / 677.214 | 2 / 16425 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 0 |
| candle | `e3e84bdddd71` | 18 | 133.518 / 67.558 | 352.849 / 134.987 | 19715 / 3122 | 1959 / 97 | 26 / 36 | 0 / 0 | 22 / 2 |
| ndarray | `53df84ade302` | 38 | 0.247 / 102.644 | 0.740 / 209.323 | 20 / 7584 | 0 / 179 | 0 / 8 | 0 / 0 | 0 / 2 |
| statrs | `55dfea2d53cd` | 2 | 3.545 / 21.152 | 10.315 / 47.207 | 438 / 1578 | 17 / 31 | 3 / 7 | 0 / 0 | 2 / 2 |
| crc32fast | `3daff451e52e` | 2 | 0.336 / 3.046 | 0.799 / 6.775 | 21 / 211 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| BLAKE3 | `3d2992d47ca4` | 1 | 0.500 / 1.837 | 1.170 / 3.492 | 11 / 69 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| petgraph | `926546ca7a02` | 2 | 0.000 / 8.539 | 0.013 / 15.432 | 0 / 1079 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| clap | `275db34ea9ac` | 2 | 0.442 / 2.800 | 0.617 / 3.054 | 9 / 60 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
