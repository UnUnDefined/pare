# Wave D, Track 8: canonical cache for cold builds

Branch `feat/wd-canonical-cache`, based on `be2e14e`. Train and Val-1 only. Val-2, Val-3, Val-4 and the sealed set were not opened.

## The short version

**The cache is sound, but cold builds on new crates do not get faster in practice.** New crates mostly contain new code, and a better hash does not change that.

| question | before -> now |
|---|---|
| cold discovery, hot Val-1 regions, store warmed on Train only | 1,164.5 -> 1,185.4 CPU s (0.98x, inside the noise; counted directly, the gain is about 3%) |
| regions of the whole Val-1 build already known from Train | 5.0% -> 7.5% |
| the same for hot regions | 0.1% -> 0.4% |
| discovery on the 376 distinct regions that do match | 358 -> 174 CPU s (2.06x) |
| false hits | 0 |
| hits of the idiom book on hot Val-1 regions | 0 of 735 |

What is worth merging is the **narrow cache key**: editing a plug-in no longer throws away proofs that have nothing to do with it, and editing anything a proof
depends on still does. I would leave the shared store off by default, and not use the idiom book.

## What was built

1. **Narrow cache key** (`proof_cache.py`). The key of a stored proof now covers the files that can have a say in that proof, read off the
   source with Python's own parser. Nothing is listed by hand.
2. **Canonical form** (`canonical_cache.py`). Two regions, or two solver questions, that differ only in names, numbering, order of
   operands or facts about unrelated values get the same hash.
3. **Shared store** (`canonical_cache.py`). One SQLite file keeps claims that were proved, "nothing found", and "no answer within this limit".
4. **Idiom book.** About 110 common Rust loops, compiled and proved once, as a JSON file that any store can take in.

It is all off by default. `PARE_CONTRACT_CANONICAL=<file>` turns it on for `census.py runtime`, for regions and for solver questions.

## Why a wrong hit cannot make a wrong proof

- **Regions.** The store holds claims, and a claim is only a suggestion. On a hit it is rewritten to the numbers of the new region and goes
  through the normal gate there, with Bitwuzla and Z3. A wrong entry, a hash collision or a bad renumbering costs time and nothing else.
  If one claim fails, the whole normal search runs.
- **Before that,** the full canonical text is compared (not only the hash), and separate code walks both regions side by side to check
  the renumbering.
- **Solver questions** are different: here `unsat` is believed without asking again. Such an entry must be signed, come from the same
  solver code, versions and settings, match in full text, and pass a second comparison. The proof cache already
  trusts its own signed entries in the same way.
- **Seeds** (the idiom book) are unsigned, so only their claims are used, never their "nothing found".

**What it costs:** a hit saves the search, and the proof itself is still paid for. This is slower than trusting the store, and it is the reason
there is nothing to trust.

## The cache key

Before, every key covered every file of `tools/pare_contract`, so any edit threw away every proof.

| what is stored | files in its key, of 30 | an edit here no longer matters |
|---|---|---|
| self check of a contract | 9 | every plug-in, `laws`, `hacks`, `claims` |
| proof of a plain law, `SameAs`, `Cover`, composition | 15 | `mixers`, `varlen`, `float_laws`, `branches`, `algebra`, `isa_cover`, `scan` |
| proof of a mixer or variable-length law | 20 | `float_laws`, `isa_cover`, `scan` |
| proof of a float law | 19 | `mixers`, `varlen`, `isa_cover`, `scan` |
| result of a full search over a region | 27 | `independent_smt`, `std_summaries` |

A composed claim also gets the files of every claim inside it. The last row is a real limit: a search asks every plug-in, so editing any plug-in
runs the searches again. The proofs inside them are kept.

Working out the keys takes about 1 CPU second, once per run.

One hole was found and closed on the way. The first version of the narrow key read the source files when a kind of question first came up.
Had somebody edited a checker file during a run, a proof made by the old code could have been filed under the new code. Now all files are read
once at the start, and an answer is only kept if the files behind it are still untouched. A test edits a file in a running process.

**Limit:** a name that is put together at run time and looked up in some other object would be missed. I found no code in the package that does this today.
Methods picked by data inside a class are covered, and `importlib`, `eval` and the like make all files count.

## Measurements

### How often is it the same code?

Store warmed on Train only, then looked up from Val-1.

| | same raw text (old key) | same canonical text |
|---|---|---|
| hot regions of Val-1 (735) | 1 (0.1%) | 3 (0.4%) |
| whole Val-1 build (8,087 regions) | 401 (5.0%) | 608 (7.5%) |
| the same, each raw text counted once | 339 of 7,287 (4.7%) | 519 of 7,287 (7.1%) |

Inside the Train build, 6,108 regions are 5,698 distinct raw texts and 4,913 canonical ones. Among the 439 hot Train regions it is 439 and 430.
The extra hits are mostly shared dependencies: memchr, itoa, serde, SipHash from core, Vec code from alloc.

Being less strict would not help. If all pointer promises and aliasing facts were ignored, which would be unsound, only 26 more distinct regions would match.

### Time

**Hot regions of Val-1, cold.** The store has seen the 439 hot Train regions (1,732 CPU seconds to fill, 26 MB) and is read only. Every region is
searched twice, without and with the store, each time in a new process and without the proof cache.

| 735 hot Val-1 regions | CPU seconds |
|---|---|
| no store | 1,164.5 |
| store with raw keys (at most) | 1,163.7 (1.00x) |
| store with canonical keys | 1,185.4 (0.98x) |

**So there is no speedup here.** The small loss is noise: 123 regions run twice *without* any store took 173.6 s and then 217.8 s.

To get below the noise, the seconds spent on looking and the solver seconds spared were counted directly, for the 467 regions
that were run last:

| 467 regions, 772 CPU seconds without the store | seconds |
|---|---|
| looking up solver questions, and bringing new ones into the form of the store | -16.8 |
| canonical form of the regions | -3.8 |
| solver work spared (219 answers) | +33.0 |
| three whole regions found | +11.3 |
| **net** | **+23.7 (about 3%, 1.03x)** |

31 of the 33 seconds are questions on which the solvers had already given up in Train. Not trying those again is what pays. Reused proofs
(`unsat`) spared about 1 second, because the ones that repeat are easy.

10 of the 735 regions end with another result with the store. In 7 of them a plug-in ran out of time in one of the two runs. The number of explained regions
is the same (657 and 657).

**Whole build.** 608 of the 8,087 regions match something in Train, and these are 376 distinct ones. Discovery on the 376 took 358 CPU seconds without and 174 with the store (2.06x).
345 of them were hits (317 -> 130 s). The others:

- 25: the existing plug-in `isa_cover` crashes on the region in Train, and results with an error are not stored.
- 5: one claim is about a value that nothing uses. The canonical form leaves that value out, so nothing is stored for the region.
- 1: the gate refused a claim, see below.

Counted for all 608 regions, 226 CPU seconds are spared. A random sample of 240 regions puts the whole build at about 9,000 CPU seconds (95% range 6,000 to 12,700), so
that is **2 to 4%**. The present proof cache already spares up to 233 seconds here from raw matches alone, because it does not prove them again. What only the
canonical hash finds adds about 114 seconds, a little over 1%.

### Are the hits right?

- **Solver answers.** 261 answers from Train were reused on hot Val-1 regions. The 168 of them that say yes or no were asked again from scratch: 85 of 85 `unsat`
  confirmed by both Bitwuzla and Z3, 83 of 83 `sat` confirmed. **0 false answers.** The other 93 say "no answer in time", which can only make a proof fail.
  Asked again with the same limit, the solvers did find a proof in 3 of these 93 cases. So a stored "no answer" can cost a proof now and then.
- **Whole regions.** In a second run nothing was reused from the solvers, so every claim on a hit was proved from scratch on the Val-1 region by Bitwuzla and Z3. All 345 hits
  passed, with 408 claims. 303 of them carry claims, and 42 say "nothing found". **0 false hits.** 344 ended exactly like a normal search. The last one got a
  different but also proved law.
- **The refused one** (a loop in memchr) fell back to the normal search and got its usual result. Tried three more times, the same claim passed twice and failed
  once, so the renumbering is right. The most likely cause is the time limit of the solvers.

### Idiom book

The book holds 239 regions from about 110 common Rust loops (slices, CRC, Adler, hex, byte scans, UTF-8, varints and so on). 224 of them carry proved
claims. It is 1.46 MB of JSON and took 145 CPU seconds to make.

**It does not work.** It matches 0 of the 735 hot regions of Val-1 and 6 of all 8,087 (2 distinct ones, both buffer growth code). Only one of
those two was missing from Train.

Loosening the match does not rescue it: without pointer facts it is the same 6, and comparing only the operations and their order still gives 0 hot matches.
The optimizer unrolls, inlines and merges a real loop with the code around it, so a textbook version of the loop ends up as different code.
A useful book would have to be made from popular crates as they are really built.

## Tests

`tools/test_pare_canonical_cache.py` was run twice through the CPU gate: **40 of 40 passed both times** (79 s and 43 s).

- **Keys.** Every one of the 30 files is changed by one random byte, one at a time. The key changes exactly when the file takes part in that kind of proof.
- **Same code, other crate.** Eight Rust functions are compiled in two crates under other names, in another order and next to other tables. All get the same hash.
  Renumbered at random, at least 97% must match: two values that nothing tells apart can end up in either order, which costs a hit and nothing else.
- **Near-duplicates.** Ten pairs of Rust functions that differ in one thing (signedness, width, promised no-overflow, constant, operand order, one table
  byte, aliasing), and single edits of `nsw`, `nuw`, `exact`, `disjoint`, `noundef`, width and signed operations. All get another hash.
- **One change anywhere.** More than 5,000 single changes to numbers, flags, operations, promises and table bytes in real contracts. Each one
  changes the canonical text, or the region is turned down, or the field is on a short written list of names and positions that mean nothing.
- **Wrong entries.** Forged, unsigned, damaged and swapped entries never lead to a proof.
- **Shared use.** Several processes write to one store at once. A locked or damaged store counts as empty.

Three existing tests that touch the changed code were run as well and pass: `test_pare_contract.py test_the_proof_cache`, `test_pare_float_laws.py -k test_wired` and
`test_pare_mixers_varlen.py -k test_one_gate`. They ran before the last edit of `canonical_cache.py`, which is only loaded when the store is turned on;
`proof_cache.py` has not changed since. The full contract audit was not run on this branch.

## What is not done

- **The goal of instant hits on new crates was not reached.** The reason is in the code of the crates: 92.5% of the regions of Val-1 match nothing in
  Train, even without names, numbers and order.
- **The use of the narrow key in daily work was not timed.** The tests show which edits keep which proofs, not how many minutes that saves.
- **The timing is noisy.** The machine was shared and the solver limits are wall-clock time, so load changes both times and results.
- **A store that keeps learning during the Val-1 run** was not measured.
- **Crash for the owner of `isa_cover.py`:** line 52 fails with `ValueError: not enough values to unpack (expected 2, got 0)`, for example on `num_integer`'s
  `Roots::sqrt::go` (15 instructions, floats). The region loses its `isa_cover` claims with or without a store.
- **Possible next step:** the store does not know which independent part of a question was impossible. Knowing it would have spared about 10 s instead of 5 s in a
  sample of 123 hot Val-1 regions (174 s). I do not think that is worth the extra code.

## Patches for the owners of other files

These files belong to other tracks, so nothing was changed there. The patch has not been run.

`tools/pare_bench/runtime_bench.py`, in `prove_one`, so that the benchmark uses the store too:

```python
    from pare_contract import canonical_cache
    path = os.environ.get("PARE_CONTRACT_CANONICAL")
    if path:
        canonical_cache.remember_questions(canonical_cache.opened(path))
        row = canonical_cache.discover(*job[1:], canonical_cache.opened(path))[0]
    else:
        row = census.discover_region(*job[1:])
```
