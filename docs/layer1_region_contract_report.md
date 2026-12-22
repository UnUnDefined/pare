# Layer 1: from loop contracts to region contracts

Date: 2026-12-22. Branch `feat/layer1-region-contract`, based on `412353d`. Earlier report:
`docs/layer1_llvm_contract_report.md`.

## Verdict

The plugin now describes regions of any shape: loops with or without a known trip count, nested loops,
and functions without loops. Everything goes through one checker and one gate.

| Measure | Before | After |
|---|---|---|
| Loops with a complete contract, 24 Train crates | 1,546 of 4,265 (36.2%) | **2,893 (67.8%)** |
| Innermost loops | 1,542 of 3,462 (44.5%) | **2,518 (72.7%)** |
| Functions without loops, up to 400 instructions | no contract the checker could test | 734 of 2,592 (28.3%) |
| Executed instructions inside a complete contract, 12 workloads | 27.5% | **65.5%** |
| The same, in functions LLVM left scalar | 38.1% | **59.9%** |
| Loops recognized by name | 499 of 2,541 distinct | 568 of 5,937 distinct |
| CPU time of the recognizer | 972 s | 675 s, for 2.3 times as many loops |
| Compile time with the plugin | 1.014x wall, 1.006x CPU | 1.009x CPU. Wall is noise: 0.96x and 1.03x in two measurements |
| Tests | 61 | 85, passed in two runs in a row |

What to keep in mind:

- **A third of the runtime is still not covered.** The main reason is calls to ordinary functions, 22.5
  points of the missing 34.5. That is the next thing to build.
- **A complete contract is a description, not a speedup.** Only 3.6% of the executed instructions are in
  loops the recognizer can name. No faster code was generated or measured here.
- **`contract_complete` is still not enough.** Of 7,222 distinct complete contracts, 195 make a claim
  that the checker refuses. Consumers must go through the gate, or call `check_self`.
- **Loops without a bound have only a one-step meaning.** 737 of the 2,893 are `transition_only`. The
  contract says what each turn does, not how many there are.
- **The plugin still works with one nightly only**, `nightly-2026-08-15`.

## What a region contract says

Schema `pare.region_contract.v2`. The version was raised: the reader refuses v1 files.

| Topic | What is new |
|---|---|
| Functions without loops | `kind: "acyclic_function"`, with roles, effects, footprints, exits and returns like a loop. On for all with `PARE_CONTRACT_FUNCTION=1`, for small ones with `PARE_CONTRACT_ACYCLIC=<instructions>`, for a list of names with `PARE_CONTRACT_HOT=<file>` |
| Trip count | `trip_kind` is `counted` only if some count holds without conditions. Otherwise `transition_only` with `trip_bounded: false`, and `counted_exits` is empty or each entry has a `requires` condition |
| Where counts come from | The plugin's own terms first, LLVM's SCEV second. Neither is trusted |
| Footprints | New kinds `bounded_symbolic`, `monotonic_cursor`, `in_object`, `opaque_addr`. The last three say openly that the extent of the whole loop is unknown |
| Panics | Exits marked `noreturn_panic` with the function they call. Never dropped |
| Bulk memory | `bulk_copy_disjoint`, `bulk_copy_overlap` (`memmove`), `bulk_fill`, `mem_compare`, `mem_find`. `bcmp`, `memcmp` and `memchr` count only if LLVM's own library table says so, never by name |
| Nested loops | The outer loop has a `loop_call`: values in, values out, exits, what it reads and writes. Declined as `incomplete_child_loop` if the inner loop is not complete |
| Vectors | Fixed integer vectors up to 256 bits are split into lanes |
| After the vectorizer | A separate `pare.llvm_post_opt.v1` line per function: which loops LLVM turned into vector code |

The post-vectorizer pass only reads. Object files are byte-identical with no plugin, an idle plugin and
an extracting plugin, at O1, O2, O3 and Os. The sources for that test now include the new shapes.

## Plugging in a new proof

```python
from pare_contract import hacks, region

class MyHack(hacks.RegionHack):
    name = "my_hack"
    def accepts(self, r):  return not r.is_loop and r.complete      # cheap look
    def propose(self, r):  return hacks.Candidate(self.name, hacks.SameAs(my_contract(r)))

for r in region.load("contracts/"):
    result = hacks.prove(r, [MyHack()])     # a ProofResult, or None
```

- `region.py` gives loops and functions the same interface, finds the contracts of nested loops, and
  attaches what LLVM made of the function.
- `hacks.gate` is the only code that returns `proved=True`. It validates the JSON, runs `check_self` on
  the region and on the candidate, then needs Bitwuzla and Z3 to agree.
- A plug-in that overrides `verify` is refused when the class is created. `prove` calls the gate itself
  in any case. This stops mistakes, not hostile code: Python cannot contain a plug-in that patches the
  checker.
- A candidate can make two kinds of claim: `SameAs` (this contract can replace the region, functions
  without loops only) and `Named` (this loop belongs to a known family). A third kind needs a reviewed
  change to the gate.

Two plug-ins ship with it:

| Plug-in | What it does | Result |
|---|---|---|
| `Families` | The existing recognizer behind the gate | 568 distinct loops |
| `SmallTable` | Proof of concept without loops. A function whose arguments have at most 10 bits is a table: run it on every input, propose the table, prove it | 8 of 8 synthetic functions (hex digits and classes as in `uuid`). On real code it accepts 8 of 1,285 distinct functions and proves 6 |

`SmallTable` shows that the interface works. It is not useful by itself: six small functions, such as
`ilog2` in `libm`, is all it finds in 24 crates.

## Coverage by crate

Release builds of the repositories' own modules, 135 compiler processes that wrote contracts, 0 crashes,
0 changed files in the checkouts.

| Crate | Loops | Complete before | Complete now | % | Innermost % | Loop-free functions | Complete |
|---|---|---|---|---|---|---|---|
| http | 98 | 56 | 78 | 79.6 | 84.1 | 156 | 63 |
| num-bigint | 542 | 318 | 451 | 83.2 | 84.4 | 105 | 32 |
| crc32fast | 18 | 9 | 9 | 50.0 | 47.1 | 4 | 0 |
| claxon | 12 | 9 | 12 | 100.0 | 100.0 | 7 | 2 |
| rust-snappy | 25 | 8 | 18 | 72.0 | 75.0 | 36 | 14 |
| roxmltree | 148 | 43 | 89 | 60.1 | 63.6 | 115 | 15 |
| pulldown-cmark | 1195 | 394 | 795 | 66.5 | 73.6 | 418 | 48 |
| yazi | 113 | 52 | 88 | 77.9 | 79.8 | 42 | 18 |
| fdeflate | 169 | 74 | 130 | 76.9 | 82.4 | 86 | 32 |
| calamine | 387 | 166 | 288 | 74.4 | 80.3 | 247 | 47 |
| fxread | 30 | 18 | 24 | 80.0 | 82.8 | 100 | 37 |
| adler2 | 4 | 3 | 4 | 100.0 | 100.0 | 2 | 0 |
| hound | 2 | 2 | 2 | 100.0 | 100.0 | 5 | 0 |
| httparse | 30 | 13 | 22 | 73.3 | 81.5 | 15 | 2 |
| qoi | 0 | 0 | 0 | n/a | n/a | 6 | 0 |
| rust-base64 | 20 | 13 | 16 | 80.0 | 76.5 | 36 | 3 |
| semver | 54 | 17 | 36 | 66.7 | 81.0 | 52 | 4 |
| lzma-rs | 10 | 10 | 10 | 100.0 | 100.0 | 9 | 0 |
| image-gif | 117 | 25 | 82 | 70.1 | 71.4 | 90 | 33 |
| image-webp | 171 | 78 | 148 | 86.5 | 90.0 | 124 | 62 |
| BLAKE3 | 15 | 2 | 3 | 20.0 | 21.4 | 61 | 13 |
| matrixmultiply | 196 | 6 | 103 | 52.6 | 59.5 | 14 | 0 |
| image-png | 140 | 79 | 117 | 83.6 | 87.2 | 194 | 71 |
| rust-bio | 769 | 151 | 368 | 47.9 | 52.0 | 668 | 238 |
| **Total** | **4265** | **1546** | **2893** | **67.8** | **72.7** | **2592** | **734** |

With dependencies: 7,166 of 11,279 loops (3,087 before).

| Why declined | Loops before | Now | Only reason now |
|---|---|---|---|
| `unsupported_call` | 1188 | 1050 | 942 |
| `nested_loop` (now `incomplete_child_loop`) | 797 | 103 | 101 |
| `mem_intrinsic` | 613 | 0 | |
| `uncomputable_trip` | 438 | 0 | |
| `non_affine_ptr` | 379 | 0 | |
| `vector_op` | 278 | 29 | 29 |
| `float_op` | 215 | 188 | 153 |
| `atomic_mem` | 89 | 83 | 10 |
| `inline_asm` | 23 | 16 | 16 |
| `undef_value`, `use_before_definition` | | 13 | 11 |
| `too_large` | 2 | 0 | |

Functions without loops are declined mostly for calls (1,781 of 1,858).

Of the 2,893 complete loops, 1,788 have a proven extent for every access. In the others at least one
access is `in_object`, `monotonic_cursor` or `opaque_addr`.

## Do the contracts hold?

`check_self` ran on every distinct complete contract of the 24 crates and their dependencies.

| Kind | Distinct | Proved as written | Refused | Proved once those claims are dropped | Over 30 s |
|---|---|---|---|---|---|
| Loop, counted | 4,379 | 4,155 | 159 | 144 | 65 |
| Loop, transition only | 1,558 | 1,518 | 34 | 33 | 6 |
| Function without loops | 1,285 | 1,283 | 2 | 2 | 0 |
| **Total** | **7,222** | **6,956 (96.3%)** | **195** | **179** | **71** |

- Most refusals (101) are a count that is exact only if a length does not wrap around. Refusing is right.
- 12 are loops whose entry facts contradict each other. The ones I opened are dead code that LLVM did not
  remove.
- `verify.settle` returns a contract without its unproved claims. It never changes what the region
  computes, and the result is checked again.
- 61,199 goals were closed by the rewriter and 15,860 by both solvers.

**Independent tests of the checker.** These were one-off runs, and the scripts are not in the repository.

| Test | Size | Result |
|---|---|---|
| Execute accepted loop contracts on made-up integers and compare every turn with the claims | 5,673 loops, 2.66 million turns, 2.26 million counts, 6.1 million footprints | 0 violations. 1,140 loops never got a valid input |
| Corrupt one claim per loop, then ask `check_self` and execute | 5,099 wrong-looking claims | 57 accepted, none of them broken by execution |
| Compare each `loop_call` with the inner loop's own contract | 1,104 loops | 0 disagreements |

I looked at 12 of the 57 accepted ones. All were true statements, such as a looser bound or a stride in a
loop that never takes a second turn.

**Sanitizers.** The plugin built with AddressSanitizer and UBSan ran under the matching `opt`: 83 runs,
12,831 contracts, covering loop-free code, nested loops, bulk memory, vectors, non-affine addresses and
five whole crates. 0 errors. `llvm-plugin/sanitize.py` repeats it in under a minute.

## Red-team defects

All 21 pass. Three used to be declined and are now described, so their tests were made stronger:

| ID | Shape | Now |
|---|---|---|
| B2 | Bound reloaded after a store | `transition_only`. Every invariant count and every stride-1 claim injected into it is refused. The twin with a fixed bound is shown to differ |
| B3 | `i < n` with step 2 | The same, with a twin that has the right stride |
| P6 | Bound loaded in the loop | The same |
| B5 | A function that is only named `bcmp` | Still `unsupported_call` |
| B6 | Signed narrow table index | Still complete, still refused by `check_self` |

## Where the runtime goes

Callgrind on 12 workloads from 10 crates without hand-written SIMD, built at O3 for `x86-64-v3`. Percent
of the instructions executed outside libc. `roxmltree` runs with `allow_dtd: true`.

| Workload | Scalar code | Covered before | Covered now | of which in loops | in loop-free functions | Scalar part covered |
|---|---|---|---|---|---|---|
| `adler2` | 0.0 | 99.8 | 99.9 | 99.9 | 0.0 | n/a |
| `siphasher` | 100.0 | 81.7 | 81.7 | 81.7 | 0.0 | 81.7 |
| `uuid` | 0.0 | 5.3 | 45.6 | 5.3 | 40.3 | n/a |
| `http` | 55.7 | 37.7 | 53.4 | 51.4 | 2.0 | 54.4 |
| `semver` | 85.0 | 13.3 | 58.9 | 58.3 | 0.6 | 69.3 |
| `roxmltree` | 3.2 | 3.8 | 11.1 | 11.0 | 0.1 | 2.3 |
| `pulldown_cmark` | 65.2 | 25.6 | 29.7 | 29.5 | 0.3 | 39.6 |
| `qoi_decode` | 0.0 | 0.4 | 100.0 | 100.0 | 0.0 | n/a |
| `qoi_encode` | 0.0 | 0.0 | 100.0 | 100.0 | 0.0 | n/a |
| `yazi_compress` | 95.2 | 33.7 | 79.7 | 79.7 | 0.0 | 83.2 |
| `yazi_decompress` | 0.1 | 2.3 | 99.7 | 99.7 | 0.0 | n/a |
| `image_gif` | 99.9 | 26.0 | 26.1 | 26.0 | 0.0 | 26.1 |
| **Mean, equal weight** | **42.0** | **27.5** | **65.5** | **61.9** | **3.6** | **59.9** |

The 12 workloads execute 210 complete contracts. 202 pass `check_self` as written, and all 210 once their
unproved claims are dropped. So the covered share is also the proved share.

What is missing, on average: declined for a call 22.5 points (plus 2.5 together with inline assembly or
atomics), code outside the loops of a function that has loops 8.6, precompiled standard library 0.9.

| Hottest declined region | Share of its workload | Blocked by |
|---|---|---|
| `roxmltree` `_normalize_attribute` | 64% | `drop_glue`, `consume_reference`, `Vec` growth |
| `image_gif` `weezl` `advance`, two loops | 45% and 24% | one call to `Table::reconstruct` |
| `uuid` `try_parse` | 21% | `decode_hex32`, a loop-free helper |
| `pulldown_cmark` `parse_line` | 16% | allocation |
| `semver` `from_str` | 13% | `drop_glue`, `next_code_point` |

How this was measured, and where it can be off:

- An instruction belongs to a loop if its source position, with the inlining chain, occurs in that loop.
  Columns are not available on the machine side, so two pieces of code on one line can be confused. If
  several loops fit, all must be complete.
- "Scalar" means fewer than 3 SIMD instructions in the whole function. That is the rule of the earlier
  profile, and it is coarse.
- "Before" uses the same binary and rule, with the old plugin deciding which loops are complete. The old
  plugin also printed loop-free functions, without roles or footprints and with no self check, so they
  count as not covered. That matters mostly for `uuid` (40 points).
- libc is left out. It is 22% of `http`, 27% of `yazi_decompress`, and at most 11% elsewhere.

## Recognizer

| | Before | After |
|---|---|---|
| Distinct complete loops | 2,541 | 5,937 |
| Recognized | 499 | 568 |
| copy, count, crc, limbs, map, scan | 54, 31, 16, 38, 24, 336 | 75, 32, 19, 49, 24, 369 |
| CPU time | 972 s | 675 s |
| Wall time, 12 workers | 124 s | 113 s |
| CPU time per loop | 0.38 s | 0.11 s |

- On the loops that were already there, CPU time fell from 972 s to about 415 s.
- Guesses are now tested by a plain integer evaluator on sample values before any solver starts. The final
  proof is unchanged: full `check_self`, both solvers.
- Every loop recognized before is still recognized. One copy now has a stronger description.
- Loops that can panic match again, with the panic listed in `requires`. 8 matches are loops without a
  trip count, and "the loop ends" is an explicit requirement there.
- 3 loops, all copies of `miniz_oxide`'s `transfer`, run out of the 90 s budget. They cost 276 of the 675 s.
- The rate of recognition went down, from 20% to 10%, because the new loops are more varied.

## Compile time

Median of 3 rounds after a warm-up, fresh target directory each time, modes interleaved, nothing else
running. Same 13 crates as before.

| Crate | Wall native → plugin (s) | Wall | CPU native → plugin (s) | CPU |
|---|---|---|---|---|
| crc32fast | 0.26 → 0.27 | 1.075x | 0.26 → 0.28 | 1.066x |
| claxon | 0.19 → 0.19 | 1.013x | 0.19 → 0.19 | 0.990x |
| rust-snappy | 0.33 → 0.34 | 1.010x | 0.39 → 0.39 | 1.009x |
| yazi | 0.45 → 0.46 | 1.029x | 0.65 → 0.67 | 1.025x |
| fdeflate | 0.46 → 0.46 | 1.014x | 1.05 → 1.07 | 1.024x |
| roxmltree | 0.72 → 0.74 | 1.016x | 1.34 → 1.40 | 1.042x |
| http | 0.70 → 0.70 | 1.011x | 1.24 → 1.26 | 1.010x |
| num-bigint | 2.32 → 2.37 | 1.020x | 4.00 → 4.13 | 1.032x |
| pulldown-cmark | 5.31 → 4.80 | 0.904x | 5.40 → 5.54 | 1.028x |
| calamine | 4.49 → 4.65 | 1.034x | 22.72 → 23.22 | 1.022x |
| fxread | 6.79 → 6.68 | 0.984x | 33.17 → 32.77 | 0.988x |
| image-png | 0.99 → 0.98 | 0.994x | 3.59 → 3.60 | 1.001x |
| rust-bio | 11.39 → 10.50 | 0.922x | 61.16 → 61.93 | 1.013x |
| **Sum** | **34.38 → 33.13** | **0.964x** | **135.16 → 136.45** | **1.009x** |

The wall column of that run is not usable as it stands: identical native builds of `pulldown-cmark` differed by
15% and of `rust-bio` by 9%, which makes the plugin look like a speedup. Those two and `crc32fast` were
repeated with 5 rounds:

| Crate | Wall native → plugin (s) | Wall | Native spread | CPU native → plugin (s) | CPU |
|---|---|---|---|---|---|
| crc32fast | 0.26 → 0.26 | 1.020x | 2.1% | 0.27 → 0.27 | 1.030x |
| pulldown-cmark | 4.64 → 4.78 | 1.032x | 1.7% | 5.39 → 5.53 | 1.026x |
| rust-bio | 10.57 → 11.28 | 1.067x | 10.2% | 60.88 → 61.91 | 1.017x |

- CPU time is the reliable number: 0.9% in the main run, 1.1% with the repeated rows. That is under the 5% limit.
- With the repeated rows the wall sum is 32.90 → 33.89 s (1.030x). `rust-bio` alone read 0.92x once and 1.07x once,
  so on that crate I cannot say more than "within noise".
- `crc32fast` read 7% over in the main run, 0.02 s on a build of 0.26 s, and 2 to 3% when repeated.
- The old plugin cost 0.6% CPU. The new one does more and costs a little more.
- This is extraction only. Proving everything it wrote took 8 minutes with 24 worker processes.

## What is trusted

1. The C++ lowering from LLVM instructions to terms. It grew a lot. Vectors, bulk memory and nested loops
   are tested against machine code and hand-written twins, not proved.
2. The Python rewriter, which closes 4 of 5 goals alone.
3. The memory and induction model in `verify.py`.
4. Bitwuzla and Z3, where both must agree.
5. LLVM's flags and attributes, meaning the program has no undefined behaviour.
6. For a `loop_call`: that the inner loop ends. The outer contract is about what happens if it does.

LLVM's strides, counts, ranges and alias claims are not trusted.

## Limits

- `SameAs` works for functions without loops. There is no general proof that one loop can replace another
  through the gate. `verify.equivalent` still covers functions with a single loop.
- An outer loop treats the results of an inner loop as unknown. It is sound, but it cannot yet prove much
  about a loop nest as a whole.
- Floating point, atomics, inline assembly and scalable vectors are declined.
- Code between the loops of a function has no contract of its own.
- Solver time is uneven. 71 contracts did not finish in 30 s.

## What to build next

Calls to functions that have a complete contract themselves. `uuid`, `semver` and `image_gif` are blocked by
exactly that, and `loop_call` already has the shape such a record needs. After that, straight-line code
between loops.

## Anomalies on this machine

- **The CPU crashed solver processes.** Six Python workers died during this work, inside Bitwuzla and
  once inside Z3. The crash dumps show states the running code cannot produce: "invalid opcode" on a plain
  `mov`, a memory fault on an instruction that only compares registers, and copy loops whose end pointer
  does not belong to the buffer just allocated. That points to the i9-14900K, which is already known to be
  unstable, and not to a solver or this code. Windows logged no hardware error for them.
- One of these crashes broke a full test run: 1 test failed and 102 errors followed, because Python gives up
  on a whole worker pool when one process dies. The suite and the census now report the crash and ask the
  open questions again. A crash never counts as an answer. The two runs in a row were made after that. The first
  of them (264 s) lost one worker this way and still answered every question; the second (211 s) lost none.
- The kernel log shows dozens of crashes since the last boot, most of them before this work. The machine needs
  a BIOS and microcode update or a new CPU. Until then, repeat anything surprising.
- The first runtime build exposed a real plugin bug: a function summary that was given up halfway left
  dangling references, and the reader refused the file. It is fixed and has a test that fails without
  the fix.

## Commands

```
bash llvm-plugin/build.sh
python3 -B tools/test_pare_contract.py
python3 -B tools/pare_contract/census.py coverage
python3 -B tools/pare_contract/census.py check --budget 30
python3 -B tools/pare_contract/census.py recognize
python3 -B tools/pare_contract/census.py runtime
python3 -B tools/pare_contract/census.py time --rounds 3 crc32fast fxread
python3 -B llvm-plugin/sanitize.py
python3 -B tools/pare_contract/hacks.py <contracts directory>
```
