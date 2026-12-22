# Layer 1: discovery that is proved

Date: 2026-12-22. Branch `feat/layer1-general-discovery`, based on `5ca0b80`. Earlier report:
`docs/layer1_region_contract_report.md`.

## Verdict

Before, discovery meant six hand-written loop families and one table plug-in. Now five general plug-ins say what
a region computes, and one gate proves it or throws it away. None of them uses a crate name, a function name, IR or
source. Scrambling every name in 97 real regions changed none of their 112 proofs.

| Measure, 24 Train crates and 12 workloads | Before | After |
|---|---|---|
| Distinct complete loops described in full | 568 of 5,937 (9.6%) | **4,031 of 5,937 (67.9%)** |
| The same without trivial ones ("it only counts") | 568 of 5,937 (9.6%) | **3,880 of 5,937 (65.4%)** |
| Loops where only the shape is known | not reported | 1,337 (22.5%) |
| Distinct functions without loops described in full | 6 of 1,285 (0.5%) | 970 of 1,285 (75.5%), 383 (29.8%) without trivial ones |
| Executed instructions in described regions, mean of 12 workloads | 3.6% | **40.0%** |
| The same, counting only code LLVM left scalar | 0.3% | **53.4%** |
| Panics proved unreachable that LLVM had kept | not looked for | 353, in 253 regions |
| Damaged claims accepted that a concrete run contradicts, out of 25,292 | not measured | **0** |
| CPU time for all 7,222 regions | 688 s | 12,026 s (11 minutes with 18 workers) |

Read this before quoting the numbers:

- **A description is not a speedup.** "Described in full" means: every value the loop carries follows a proved
  law, and every formula that goes into it is short. No faster code was generated, and nothing was timed.
- **Most described loops are small.** 87% of them have at most 20 instructions. A lot of them are things like
  "copy", "search for a byte" or "walk a linked list". True, but nobody would write a paper about it.
- **The biggest hot spots stay unexplained:** both `qoi` workloads (about 100% of their time), the main loop of inflate
  (61% of `yazi_decompress`), and most of `roxmltree` and `image_gif`, where calls keep the code out of any contract.
- **46% of the described loops are in functions that LLVM already vectorized.** The tables keep the two apart.

## What can be claimed now

The gate in `hacks.py` still does the same three things: validate the contract, prove everything the contract says
about itself, prove the claim with Bitwuzla and Z3 both answering `unsat`. New are three kinds of claims, defined and
proved in `laws.py`:

| Claim | Says | Written by |
|---|---|---|
| `Law` | Everything one turn of a loop does. Each carried value has a law: reduction, affine step modulo 2^w, constant matrix, GF(2) matrix, finite state machine, add-rotate-xor rounds, carry chain, and a few more. Stores, exits and results are formulas over the data of the turn | `algebra.py`, and `StraightLine` in `acyclic_hacks.py` for functions without loops |
| `Cover` | A piece of an expression graph equals one x86-64 instruction for every input, with these constants | `isa_cover.py` |
| `DeadGuard` | An exit is never taken, an access never happens, a condition never changes | `acyclic_hacks.py` |

`BranchlessCodec` needs no new claim. It hands over a shorter contract and uses `SameAs`, which existed.

The proposers may guess as wildly as they like. They run the region on concrete numbers with `fingerprint.py`, solve
for the constants and write a claim. The checker reads only the claim's laws and constants. What it reports, such as
the polynomial of a CRC or the set of bytes a loop stops at, is computed from the proved terms and not copied from the
claim.

`fingerprint.py` is that evaluator. It needs no solver, changes nothing in the checker and also gives every complete region a
signature: pure or stateful, how it touches memory, what LLVM made of the function, and which properties its outputs *seem* to
have. "Seem" is all it is good for. It can rule a guess out, never in. On 698 regions it agreed with the checker's own terms every time.

**Tiers.** *Identified*: all laws proved, no formula with more than 4 kinds of operations, at most 16 in total, no
nested loop inside. *Shape*: all laws proved, but some formula is long. *Nothing*: at least one carried value has no law.

## Loops

| Property | Described in full: scalar | vectorized | Only the shape |
|---|---|---|---|
| search | 755 | 449 | 327 |
| compare | 148 | 204 | 56 |
| copy | 111 | 239 | 16 |
| map | 40 | 309 | 116 |
| fill, index fill | 61 | 250 | 3 |
| chase (the next value is loaded through the last) | 188 | 22 | 239 |
| running value | 63 | 77 | 12 |
| polynomial | 130 | 6 | 45 |
| sum, sum of sums, count, dot product | 139 | 120 | 45 |
| scatter, update by index, masked store | 201 | 41 | 148 |
| or, product and its variants | 74 | 50 | 20 |
| cursor (moves by an amount that depends on the data) | 36 | 12 | 129 |
| GF(2) matrix | 21 | 5 | 3 |
| carry chain, limbs | 18 | 4 | 0 |
| 25 rarer ones, among them filter, min, max, argmin, argmax, add-rotate-xor | 79 | 28 | 92 |
| trivial: counting only, free-running | 119 | 32 | 86 |
| **All** | **2,183** | **1,848** | **1,337** |
| No law for some carried value, or no proved contract | | | 569 |

"Scalar" and "vectorized" are LLVM's result for the whole function that contains the loop, not for the loop alone.
The property is one word for the most telling part. The proof itself lists every formula.

What the general laws find that the six families could not: matrices over GF(2) beyond a plain CRC, such as the rolling
hashes in deflate and the five interleaved CRCs in `zlib-rs`; Adler-32, also unrolled 16 times; SipHash rounds with
their rotation constants, from the additions, rotations and xors alone; decimal and hexadecimal number parsing as
polynomials with factor 10 and 16; filters, histograms, argmin and argmax.

Two things the table hides:

- `few values` means that a carried value only ever takes a handful of values and the next one has a short formula.
  I had called this "state machine" at first. It is only called that when there is a table that says where each
  input leads. Real ones are rare in Train: one loop, `scan_listitem` in `pulldown-cmark`, with 5 states and 3 classes of input bytes.
- 800 of the described loops have no known trip count. The law says what each turn does, not that the loop ends.

## Functions without loops

| Property | Described in full: scalar | vectorized | Only the shape |
|---|---|---|---|
| formula | 341 | 21 | 30 |
| unrolled map (the same formula at 4 or more places) | 17 | 4 | 0 |
| trivial | 557 | 30 | 0 |
| **All** | **915** | **55** | **30** |

`trivial` means at most one operation. More than half of what is "described in full" here is of that kind.

## One instruction instead of many

1,692 pieces were proved equal to one instruction. Most of them are nothing special:

| Kind | Pieces | Regions | In functions LLVM left scalar |
|---|---|---|---|
| **Cross-domain: scalar code, instruction from another world** | **568** | **371** | **420** |
| `pshufb_pair` | 467 | 321 | 380 |
| `pavg` | 38 | 4 | 0 |
| `pshufb` | 25 | 21 | 21 |
| `pclmulqdq` | 15 | 6 | 15 |
| `pext` | 13 | 13 | 0 |
| `any_byte_equal`, `gf2p8affineqb`, `crc32`, `vpternlog` | 10 | 8 | 4 |
| The source is vector code already (`pmovmskb`, `any_byte_high`, ...) | 69 | 56 | 1 |
| Scalar idioms (`in_range` 606, `bt` 154, `sbb_borrow` 44, `absdiff` 1) | 805 | 514 | 605 |
| One LLVM operation (`blsr`, `rol`, `bextr`, `min`, saturating add, ...) | 250 | 156 | 17 |

What is behind the interesting rows:

- `pshufb_pair` is the usual way to test a byte for membership in a set with two 16-entry tables. It says that
  the set can be tested that way, which is not true of every set. For one byte at a time it is no gain. It pays only
  if the loop around it is vectorized.
- `pclmulqdq`: the slicing tables of `crc32fast` equal a carryless multiplication by a constant that was
  computed from the table.
- `gf2p8affineqb`: complementing a DNA base in `fxread`, `b ^ (b & 2 ? 4 : 21)`, is an affine map over GF(2).
- `pshufb` with one table: UTF-8 sequence lengths in `encoding_rs` and `cfb` depend only on the high nibble (inlined code from the standard library in the second case).
- `pext` rows are all the same piece, the sign bits of 8 bytes in the standard library's `is_ascii`.
- `in_range`, `bt`, `sbb_borrow` and the "one IR operation" rows are what every compiler does. They are reported
  so that nobody takes them for discoveries.

## Panics that cannot happen

353 panics in 253 regions can never happen, and neither can 34 other exits and 22 memory accesses. Another 194 conditions always have
the same value. By crate, with dependencies: `rust-bio` 150, `num-bigint` 80, `calamine` 51, `pulldown-cmark` 21, `image-gif` 13, and
38 in seven others.

These are guards that LLVM still had when the plugin ran, which is before the vectorizer. A later pass may remove some
of them. The largest group is in `rust-bio` and its dependencies. A guard is only called dead if
both solvers prove it from what the contract states about the start of the region. If there is one input that reaches the
panic, there is a counterexample and nothing is claimed.

## Shorter equivalents

42 functions without loops got a shorter equivalent, 18 of them at least 25% shorter, counted in operations of the contract. The best
three: `zip::cp437::to_char` from 770 to 3 (a match with 256 arms is one table load), `StandardHeader::as_str` in `http` from 482 to 167,
`Encoding::new_variant_decoder` in `encoding_rs` from 78 to 36. LLVM has a pass of its own that turns a `switch` into a table and
runs after the point where the plugin looks. It will find part of this by itself. I did not measure which part.

## Runtime

Instructions executed in the 12 pure-Rust workloads, counted by callgrind, percent of the code outside libc:

| Workload | In a complete contract | Described before | Described now | Of scalar code: before | now |
|---|---|---|---|---|---|
| adler2 | 99.9 | 0.0 | **99.8** | no scalar code | |
| siphasher | 81.7 | 0.0 | **81.7** | 0.0 | 81.7 |
| uuid | 45.6 | 0.0 | **45.6** | no scalar code | |
| http | 53.4 | 6.2 | **51.3** | 0.0 | 50.9 |
| semver | 58.9 | 0.0 | **32.6** | 0.0 | 38.3 |
| roxmltree | 11.1 | 0.0 | 3.2 | 0.0 | 2.3 |
| pulldown_cmark | 29.7 | 1.6 | **24.5** | 2.2 | 35.2 |
| qoi_decode | 100.0 | 0.0 | 0.4 | no scalar code | |
| qoi_encode | 100.0 | 0.0 | 0.0 | no scalar code | |
| yazi_compress | 79.7 | 0.0 | **77.8** | 0.0 | 81.3 |
| yazi_decompress | 99.7 | 35.9 | 37.3 | 0.0 | 0.0 |
| image_gif | 26.1 | 0.0 | **26.1** | 0.0 | 26.1 |
| **Mean, equal weight** | 65.5 | **3.6** | **40.0** | **0.3** | **53.4** |

The scalar means are the mean share of described scalar code divided by the mean share of scalar code, as in the last report.

Hot regions that are new:

| Workload | Share | Region | What is proved |
|---|---|---|---|
| adler2 | 67.8 + 32.1 | `Adler32::write_slice` L2, L1 | sum of sums |
| siphasher | 67.8 + 13.9 | SipHash-2-4 and 1-3, inlined | add-rotate-xor rounds with their rotations |
| uuid | 40.3 | `call_uuid_encode` | the same formula for every output byte |
| uuid | 5.3 | `decode_hex32` | collects errors with `or` |
| http | 14.7 + 13.6 | `PathAndQuery::from_shared` L0, L1 | search that remembers one position |
| http | 10.4 | `call_http_one` L0 | "did any byte match" |
| http | 6.4 | `Uri::from_shared` L2 | search |
| semver | 19.3 | `build_identifier` L1 | search |
| semver | 12.8 | `numeric_identifier` L0 | decimal number, factor 10 |
| roxmltree | 2.0 | `consume_reference` L1 | search |
| pulldown_cmark | 21.0 | `escape_html_scalar` L1 | search in a byte class |
| yazi_compress | 44.0 | `Dictionary::find_match` L1 | walks the hash chain |
| yazi_compress | 27.2 | `deflate` L2 | rolling hash, a matrix over GF(2) |
| yazi_compress | 4.9 + 1.3 | `deflate` L5, `find_match` L2 | Adler-32, compare |
| image_gif | 23.4 + 2.6 | `weezl` decoder L4, L5 | scatter |

Still not explained:

| Workload | Share | Region | Why |
|---|---|---|---|
| qoi_encode, qoi_decode | 100.0, 99.6 | main loops, about 150 instructions | six cases per pixel, coupled through a 64 entry table in memory |
| yazi_decompress | 60.8 | `inflate` L10, 233 instructions | bit buffer and Huffman tables, too many cases for a short formula |
| roxmltree | 64.3 | `_normalize_attribute` | no contract, it calls other functions |
| image_gif | 44.7 + 23.7 | `weezl` `advance` L2, L1 | no contract, they call other functions |
| semver | 13.4 + 11.9 | `identifier` L1, L0 | no law for one value, one formula too long |
| roxmltree | 5.4 | `skip_name` | shape only, UTF-8 decoding in the loop |

## Why I believe it

1. **The gate was not weakened.** `check_self` got stricter, see below. All 103 tests pass twice in a row: the 85 old ones,
   with the 21 red-team traps, and 18 new ones. The old tests check
   what they checked before; only their solver calls moved into worker processes.
2. **Second opinion without solvers.** `audit.py` uses neither the checker's terms nor a solver. It runs the contract on
   concrete memory, single turns and whole walks from the entry, and compares with its own reading of each claim. It
   shares the evaluator with the proposers, and a separate test compares that evaluator with the checker.
   It could compare 4,160 of 8,447 claims, on 1.26 million samples, and
   found no contradiction.
3. **Damaged claims.** The audit then changes each proved claim: a bit of a matrix, a factor, an operator, a table
   entry, a rotation. Of 25,292 damaged claims the gate refused 23,090. It accepted 2,202, and for none of
   them does a sample disagree: they are true as well, for example because nothing reads the changed table entry, or because the
   other guard is dead too. **A wrong claim got through 0 times.**
4. **The instructions are what the processor does.** Every definition in `isa.py` that this CPU can run was compared with
   the real instruction. `vpternlog` needs AVX-512, which this CPU lacks, so it was compared with its published definition only.
5. **Look-alikes.** 12 functions differ from a known one in a single detail: one bit of a CRC polynomial, factor 11
   for 10, one transition, one rotation, a lost carry. None gets the description of the original.
6. **No names.** The tests strip all names from the contracts before discovery starts. Another test reads the source of
   every module and refuses regular expressions, subprocesses and IR files. For 97 regions of the Train crates I replaced
   all names of functions, modules, files and tables by random ones: same 112 proofs.

## A gap in the base that this work found

`check_self` proved for functions that exactly one exit is taken, but not for loops. A loop contract with overlapping exits, or with a
case that is neither an exit nor another turn, would have passed. No contract of the plugin was
wrong that way: all 7,178 contracts that pass still pass, and none of the 44 others was refused for this reason (23 of them ran out of time). The rule now holds for loops too, with a test that breaks every exit in turn.

Two mistakes of my own that the audit and the review of the results caught before this commit:

- A law about a loop that never takes its back edge holds for no reason. One loop in `pulldown-cmark` was "described" that
  way. Such laws are now refused.
- `c ? x : 0` counted as a carryless multiplication by a one-bit number. It no longer does.

## Limits

- **One turn at a time.** A law describes what a turn does with the memory it finds. Whether it can read what an
  earlier turn stored is stated with each proof ("no", "yes" or "possible"), not solved.
- **Formula-only claims have no second opinion.** If a loop carries nothing but its counter, or for functions without
  loops, the description is the checker's own formula. The audit has nothing to compare it with: 4,287 of 8,447 claims.
- **Conditions.** 2,359 of the 4,031 descriptions hold without any condition. The others say in `requires` what they take for
  granted: that the loop ends (869), or that a turn is described as it finds memory (902).
- **"Possible instruction" is not "profitable instruction".** `Cover` ignores cost, registers and latency.
- **Budgets.** Each plug-in gets 20 s of wall time per region. 62 regions ran out in some plug-in. On a slower or
  busier machine the numbers will be a little lower. They can never be wrong because of that, only missing.
- **Regions that do not pass.** 44 loops have a contract that is not proved in time or not at all, even without the
  optional claims. Nothing is said about them.
- **What unseen crates will show.** I looked at Train only, and nothing here predicts the 16 unseen crates. Laws like copy, search, sum and map should carry over. The share of described
  runtime will depend on where the hot code is: 40% is a mean of workloads between 0% (`qoi`) and 100% (`adler2`).
- Floating point, atomics and calls are still outside of any contract.

## Cost

| | Old recognizer, measured again today | Now |
|---|---|---|
| Regions | 5,937 loops | 5,937 loops and 1,285 functions |
| CPU time | 688 s | 12,026 s |
| Wall time | 113 s with 12 workers | 677 s with 18 workers |

This is 17 times the CPU time. More than half, 6,642 s, is `check_self`, which the old number left out. The laws take 2,552 s, dead guards
1,571 s, instructions 311 s, codecs 124 s, the old families 216 s. The solvers closed 45,510 goals and the rewriter 92,208. The gate
refused 5,470 candidates. The concrete evaluator needs about 4 microseconds per input.

## The machine

The i9-14900K crashed solver processes again. Once CaDiCaL inside Bitwuzla stopped on an internal inconsistency, on a
formula that had passed many times before and has passed since. That happened in the main process of the test suite and took the run with it.
The tests now run every solver call in a worker, and a dead worker's questions are asked again. Workers are also not dumpable any
more and end with their parent, so a crash cannot stall WSL or leave processes behind.

## Commands

```
python3 -B tools/test_pare_contract.py
python3 -B tools/pare_contract/census.py coverage
python3 -B tools/pare_contract/census.py discover [--every N] [--budget S] [crate ...]
python3 -B tools/pare_contract/census.py audit [--every N]
python3 -B tools/pare_contract/census.py runtime
python3 -B tools/pare_contract/hacks.py <contracts directory>
```

`hacks.py` prints every proof but has no time limit per region. For whole crates use `census.py discover`.
