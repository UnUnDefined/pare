# Batch 2, Track 3: 64-bit multiplications out of vectors, and hints under fat LTO

Branch `feat/b2-hints-antislp`, based on `wave-d-complete`. 2026-12-24. Not pushed.

## Result

- **`seahash` (Val-1): 0.0409 -> 0.0186 ms (2.10x).** Streaming `seahash`, `xxh64` and `twox-hash`: 2.30x to 2.55x. No source change, no manifest, no crate name or constant in the rule.
- **The `xxh64` workload does not get faster: 0.0533 -> 0.0533 ms (1.00x).** The 1.15x of Wave C came from `xxh32`, which the same workload calls. One-shot `xxh64` was scalar already. An opt-in rule for 32-bit multiplications gives 0.0533 -> 0.0389 ms (1.37x). It is off by default.
- **`metrohash`: 1.00x.** LLVM does not pack it, so there is nothing to prevent.
- **No false trigger.** In the Train program 0 of 1,438 functions have other machine code. In the Val-1 program 2 of 1,722 do, and both are hash functions the plugin named.
- **Hints work under fat LTO.** Two crates, 2 hints planned, 2 applied, both panics gone.
- One test of another track now has an outdated expectation, see "For the merge".

## Times

CPU 0, `-align-all-functions=6`, relro, random link orders. The multiplier is native time / new time, from the mean ratio over the orders. Every timed run also had to compute the recorded result.

### Targets

| | prev -> newest | multiplier | ratio, 95% interval |
|---|---|---|---|
| `seahash` (Val-1 workload) | 0.0409 -> 0.0186 ms | **2.10x** | 0.476 [0.463, 0.489] |
| `seahash`, streaming | 0.0447 -> 0.0177 ms | **2.55x** | 0.392 [0.390, 0.394] |
| `seahash`, one-shot | 0.0390 -> 0.0171 ms | **2.28x** | 0.439 [0.434, 0.444] |
| `xxhash-rust` `xxh64`, streaming | 0.0287 -> 0.0124 ms | **2.30x** | 0.434 [0.431, 0.437] |
| `twox-hash` 1.6.3, streaming | 0.0293 -> 0.0124 ms | **2.33x** | 0.429 [0.427, 0.432] |
| `xxh64` (Val-1 workload) | 0.0533 -> 0.0533 ms | 1.00x | 1.001 [0.997, 1.005] |
| `xxh64`, one-shot | 0.0134 -> 0.0133 ms | 1.00x | 1.000 [0.995, 1.003] |
| `metrohash` 64 / 128, streaming | 0.0106 -> 0.0107 / 0.0109 -> 0.0108 ms | 1.00x | 1.003 / 1.003 |

The workloads had 12 orders of 24 rounds, the streaming programs 10 orders of 20 rounds. The streaming programs are new (`antislp.py streams`), because no Val-1 workload feeds a hasher in pieces.

Wave C measured 1.48x for `seahash` with `-C no-vectorize-slp` for the whole program. I get more and did not find out why. Alignment and load differ between the two runs.

### Controls

`idle` is the A/A arm: the plugin is loaded, the rule is off, the code is that of native.

| | prev -> newest | ratio, 95% interval | `idle` |
|---|---|---|---|
| `adler2` | 0.1920 -> 0.1920 ms | 0.999 [0.995, 1.003] | 1.004 |
| `ruzstd` | 0.6585 -> 0.6545 ms | 1.003 [0.995, 1.011] | 1.003 |
| `nalgebra` | 0.0545 -> 0.0563 ms | 0.997 [0.975, 1.016] | 1.011 |
| `base32` | 0.6765 -> 0.6764 ms | 1.004 [0.992, 1.014] | |
| `json_rust` | 0.1632 -> 0.1663 ms | 0.995 [0.961, 1.026] | |
| `murmur3` | 0.1425 -> 0.1417 ms | 0.994 [0.979, 1.009] | |
| `ahash` | 0.0405 -> 0.0411 ms | 1.002 [0.992, 1.015] | |
| `claxon` | 0.5084 -> 0.5047 ms | 1.005 [0.973, 1.034] | |

The last five had 10 orders of 16 rounds and no A/A arm. The comparison of the machine code says more than these times: the code of the controls is the same. The one exception is `ruzstd`, which contains `twox-hash`.

### Opt-in: 32-bit multiplications

`PARE_HINTS_ANTISLP_WORDS=1`, arm `words`. `vpmulld` exists, but takes about ten cycles.

| | prev -> newest | multiplier |
|---|---|---|
| `xxh32`, one-shot | 0.0344 -> 0.0248 ms | 1.39x |
| `xxh64` (Val-1 workload, half of it is `xxh32`) | 0.0533 -> 0.0389 ms | 1.37x |

The brief asked for 64 bits only, so this stays off. `seahash`, `adler2`, `ruzstd` and `nalgebra` show no loss with it. The other workloads were built with it but not timed.

## Machine code

| | before | after |
|---|---|---|
| `seahash::buffer::State::hash` | 6 `vpmuludq`, 32 `imul` | 0, 40 `imul` |
| `seahash::SeaHasher::write` | 6 `vpmuludq`, 22 `imul` | 0, 30 `imul` |
| `xxhash_rust::Xxh64::update` | 24 `vpmuludq` | 0, 32 `imul` |
| `twox_hash::XxHash64::write` | 24 `vpmuludq` | 0, 32 `imul` |

In the Val-1 program `Xxh64::update` and `SeaHasher::write` were also changed, but the linker drops them there because nothing calls them.

## How it works

**The switch.** LLVM asks registered callbacks before it runs an optional pass on a function. The plugin answers "no" for `SLPVectorizerPass` on the chosen function. No attribute, no metadata and no instruction is added. The loop vectorizer has already run, and every other function gets its SLP pass.

I did not use the attribute `noimplicitfloat`. To my knowledge SLP respects it, but the loop vectorizer and the code generator do too, so it would cost more than it should. I did not test it.

**The rule.** All four must hold:

1. x86-64 without AVX-512DQ. LLVM's own processor table is asked, with the function's `target-cpu` and `target-features`, so `-C target-cpu=x86-64-v3` works.
2. One block has two such multiplications that do not wait for each other, each mixed with xor, shift or rotate, and their results are multiplied again or carried into the next turn of the loop.
3. SLP, run on a throwaway copy of the function at that very moment, really does pack such multiplications.
4. It packs no floating point there, and at most 13 other operations per vector multiplication. The 13 is an estimate from latencies and not tuned.

Multiplications of 32-bit values (one `vpmuludq`) and by constants next to a power of two do not count.

**Why step 3 and the chain in step 2.** My first rule was looser and also fired on `claxon`'s predictor, a sum of products, for no gain (1.008x). Now sums of products are out. The trial keeps the plugin away from code that only looks right: in Train it ran on 1 function, in Val-1 on 11, of which 4 were changed.

**On or off.** On whenever the plugin is loaded, except while recording and in placebo builds. `PARE_HINTS_ANTISLP=0` turns it off. `PARE_HINTS_ANTISLP_LOG=<file>` says what was tried and why. In the build tools it is on in the arms `hints`, `antislp`, `words` and `combined`, and off in the arms used for comparison.

## Fat LTO

- Hints now also register at `VectorizerStart` and are used there if `OptimizerEarly` did not come before. That is the case in a fat link.
- There the pass gets one function at a time. A fingerprint covers the function as it is now and its callees as they were when first seen, always before any hint changed them. So recording and applying see the same.
- Test with two crates and `-C lto=fat`: 429 functions recorded, each once, 2 hints planned, 2 applied, one per crate. The machine code has no panic left and the results are the same.
- If one constant changes in a function that a hinted function calls, the hint is refused.
- The multiplication rule works there too. Of the two test functions with lanes, LLVM packs one in a fat link, and that one becomes scalar.

## Checks

| | |
|---|---|
| Workload results | 50 Train runs and 56 Val-1 runs (native and new), 0 wrong |
| `seahash`, own tests | 17 of 17, same as native |
| `xxhash-rust`, own tests | 8 of 10, same as native. The two that fail are doc tests (`lib.rs` line 19, `xxh3.rs` line 74) and fail without the plugin too |
| `test_pare_opt_hints.py` | 38 of 38, twice |
| `test_pare_opt_hints_antislp.py` | 23 of 23, twice |
| AddressSanitizer, UBSan | 322 runs of `opt`, 0 errors, broken manifests and the fat LTO pipeline included |
| Plugin build | no warnings |

I did not run `ir_refine.py` or Alive2. The rule changes no IR, it leaves out an optional optimization, so there is no pair of programs to compare.

## For the merge

- **`tools/test_pare_thinlto.py:75` expects 0 hint records under fat LTO** ("a gap to close"). This track closes that gap. I ran it: it now sees 437 hint records. It must have failed before as well, because it also expects 0 functions in the x86 survey and finds 169, which comes from a plugin I did not change. The file belongs to another track, so I left it alone.
- Other tools that load `libpare_hints.so` without asking for anything now get the rule by default. For a pure comparison they need `PARE_HINTS_ANTISLP=0`.

## Limits

- Measured on one processor, an i9-14900K, with other tracks running (load 7 to 8.5). No AMD, and no processor with AVX-512DQ, where the rule does nothing by design.
- The decision is per function. If a hash is inlined into a function with other integer code that SLP packs well, that is lost too, up to the limit of 13.
- Whether the results depend on each other is judged within one block. Chains across blocks are missed, which is safe and loses speed.
- Compile time of the trial was not measured.
- Fat LTO was tested on two small crates and not on a real project.

## Use

```
python3 -B tools/pare_opt_hints/antislp.py export
python3 -B tools/pare_opt_hints/antislp.py build val native      # also: idle, antislp, words, and train
python3 -B tools/pare_opt_hints/antislp.py time seahash xxh64
python3 -B tools/pare_opt_hints/antislp.py code                  # which functions have other machine code
python3 -B tools/pare_opt_hints/antislp.py streams               # streaming hashers
python3 -B tools/pare_opt_hints/antislp.py tests seahash xxhash-rust
```
