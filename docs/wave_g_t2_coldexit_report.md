# Wave G, Track 2: loops with a cold way out

A loop that may panic, or call something to make room, can now run W turns at a time. The fast loop holds none of the panics and none of the
calls. They stay in the original loop, which still makes every turn that leads to one. It is proved from the contract down to the machine code,
and tested through the real passes of the plugin. It is not wired into `libevis.so` yet. That is `WG-G.1`, and the steps are at the end.

| | |
|---|---|
| Test loops proved, lowered and run | 18 of 18, each with 4, 8, 16 and 32 lanes |
| Real rustc program | 7 of 7 loops lowered (forced, whether it pays or not), same output, 180 real panics with the same text, place and payload |
| Solvers | Bitwuzla and Z3 both say `unsat` to every obligation, and both `sat` to every mutant |
| The toolchain's own library | 417 loops with a cold way out in std, alloc, core, gimli and miniz_oxide: 3 understood, 1 proved and lowered, **0 accepted by the arbiter**. See "Real code" |

## What it does

**Cold blocks.** `isColdBailoutBlock` looks at the shape and at attributes only: a block that ends in `unreachable` or calls something that
does not return, an invoke that no longer leads back into the loop, or a call that a turn can go around. A test renames everything that the loops
call, once to harmless names and once to `core_panicking_...`: the turns and the cold blocks are the same.

**Class 1, a counter or a fixed value decides** (`i < len`, `len == cap`). The number of turns until it happens is computed in front of the
loop. The fast loop does not ask again.

**Class 2, data decides** (`x + k` overflows, `index < table.len()`). A block has two phases. The first loads what the guards of its W turns
need and asks all of them at once. If one fails, the block has stored nothing and has not looked anything up, and the original loop does these
turns again. The second phase does the lookups, the arithmetic and the stores.

**Coming back.** A cold call that returns to the loop (`Vec::push` growing) goes back to the test in front, with `again: 1`. If that is in vain 8
times in a row the loop stays with the original code. The count starts anew whenever the fast loop has done something.

**What the first phase may read.** A turn that never takes place may have no memory. So a block reads only bytes that share a page with a byte that
its first turn reads in any case. A block that would run into the next page moves back by a few turns instead, which is harmless, since no turn reads
what the loop writes.

## The proofs

| | What is proved | Where |
|---|---|---|
| CI-1 | The turn is the one of the contract, complete or fast path only. No exit fires in a turn of the fast loop: each one is a question of its own, those of `fallback.exits` first. | `check`, `shut` |
| CI-2 | On the bytes of a block: a guard that fires is seen, a block that says so has stored nothing, and one that does not has done exactly its W turns | `block` |
| CI-3 | A block that leaves has made no lookup and no load that belongs to the second phase. Every lookup is that of one of its turns. No call, system call, trap or division anywhere in it. | `block`, `harmless` |
| CI-4 | No guard fires in any turn before the computed number, without wrapping. Written areas are apart from the tables. Moving back at the end of a page stays within turns that were made. | `entrance`, `page`, `order` |
| CI-5 | WD-01: whatever is looked at twice is initialized, by the contract or by a guard that every turn asks | `undefined` |

Both solvers have to agree. If one has no answer, the loop is not planned.

The executor lacked `VTESTPS` and `VTESTPD`. They have rules now, compared with this processor on random data (200 rounds each), and a rule
with the wrong width is caught.

**Mutants.** Each is wrong in one way, and both solvers find a counterexample:

1. A block that stores its first lane before it leaves.
2. A block that looks into the table before it asks. Also: a load of the second phase in front of the guard, and one lane that is not asked.
3. `cap - len` turns without asking whether `len <= cap`. Also: nobody asks whether a table is apart from what is written, and three wrong page rules.
4. The guard in front of the growing call is left out, with a contract of the fast path only.

Beyond these, 17 wrong descriptions of a turn are refused.

**Not proved, only tested:** that LLVM compiles a block in its place as it did alone, the branches around it, the values after the loop, coming back
behind a cold call, and LLVM's own answers about which pointers are apart.

## Tests

`tools/test_evis_vec_coldexit.py`, 68 tests, run twice without a failure. The first run had no stored proof to use and took 162 s and 158 s in two halves
side by side, the second one 23 s and 29 s. It makes 268 proofs for blocks, code in front and pages.

- The loops of the brief: two slices with bounds checks and a landing pad, `checked_add` at 8 and 32 bits, a table with bounds check at 8 and 32 bits,
  `Vec::push`. And twelve more: other overflow checks, two guards, 64-bit indexes, a slice that may have ended already, arrays that nobody says are apart, a loop
  in a loop, a cold call that comes back for some data, a lookup with arithmetic around it, `Vec<u32>`, a growing guard with `>=`.
- Panics in lane 0, 1, 7, 8, 15, 31 and 33, at 4, 8, 16 and 32 lanes: the same panic, `dst[0..k)` as computed by Python, everything from `k` on untouched.
- `idx[W-1] = 1000000` with the table ending at a page that may not be touched, and five other bad indexes: a clean way out.
- Arrays across pages, all lengths up to 2W+2, areas that overlap at 11 distances, slices with `from >= len`.
- `Vec::push` from no room at all up to 3500 elements: every growing call sees the same vector, and a counter shows that the fast loop does nearly
  all turns between them.
- AddressSanitizer and UBSan: the plugin itself, and the compiled loops with memory from `malloc`, 3000 rounds. The loads of the first phase are
  written in assembly, so ASan does not see those. For them there are the proofs and the pages.
- `tools/test_imports.py` passes. The C++ file compiles without a warning under `-Wall -Wextra -Werror`.

## Speed

Nanoseconds for a call from Python with 256 and 4096 elements, least of 400, on a busy machine. About 330 of them are the call. Left LLVM -O3, right ours.

| Loop | Lanes | 256 | 4096 |
|---|---|---|---|
| `add8`: `checked_add`, 8 bits | 32 | 377 / 328 | 1137 / 482 |
| `add32`: two arrays, 32 bits | 16 | 401 / 363 | 1168 / 863 |
| `mul16` | 16 | 417 / 344 | 1904 / 770 |
| `sadd32`, `ssub32` | 32 | 400 / 363 | 1193 / 1091 and 1208 / 1169, but 1225 / 918 and 1231 / 924 in the run before |
| `guards`: two guards | 32 | 400 / 337 | 1552 / 550 |
| `worked`: lookup and arithmetic | 16 | 426 / 397 | 1883 / 1132 |
| `push`, `pushge`, enough room | 32 | 450 / 360 | 2055 / 508 |
| `push32`, enough room | 16 | 479 / 401 | 2329 / 1095 |
| `rows`: 4 times | 32 | 533 / 357 | 3397 / 796 |

With 64 elements there is no difference. Without the call this is 1.1 to 10 times as fast for 4096 elements. It is a first look at small loops in the cache, not
a benchmark.

## Real code

The library of the Rust toolchain carries bitcode. In 2270 functions of five of its crates there are 417 loops with a cold way out. 3 were understood, and one is
proved and lowers: `Big32x40::mul_pow2` in `core`. But the arbiter refuses that one, since its 162 bytes are over the limit of 160 for code in a function with
another loop. The other two were refused by WD-01, because the contract does not say that what they read is initialized. The
reasons for the rest, most frequent first:

| Loops | Reason |
|---|---|
| 157 | carries a value that is neither a counter nor the last one of something |
| 81 | `llvm.lifetime` markers in the loop |
| 44 | data decides where the loop writes |
| 35 | divides |
| 16 | data chooses between two ordinary ways |
| 81 | others, 20 reasons |

So on this code the engine finds next to nothing. The loops were counted and not read one by one. What it does for the benchmark crates is not known, since
they were off limits here. The lifetime markers may be worth a look: these are 81 loops that were given up on at the first one, and
nobody knows how many would get any further.

## Findings for the merge

1. **Part of this was there already.** The older `vec_lanes` takes `push`, `pushge`, `push32`, `add8` and `rows` of the test loops, and it has a better score for four of
   them. For a vector that grows this score misleads: from no room at all the older entry does 0 of 3000 turns in the fast loop, the new one 2720. So
   `coldexit_planner.merged` leaves the older entry out where a cold call comes back. New in this track are six of the others: `add32`, `mul16`, `sadd32`, `ssub32`,
   `guards` and `worked`.
2. **Lookups alone do not pay.** With a third of the instructions, the block for `out[i] = tbl[idx[i]]` was up to 17% slower than the loop. The likely
   cause is taking each index out of a vector and putting each entry back in, but that was not looked into. The planner now charges 6 per lookup, and refuses `table8`, `table32`, `index64` and
   `mayalias`. They are proved and tested, and only used if forced. A lookup with five operations around it is 1.6 times as fast, and planned.
3. **The arbiter needs to know what a panic is.** Its `short_runs` gate refuses every loop that data may end. Its own definition says that an error exit
   does not count, so the survey now says `usual: true` only if data can end the turns on a way from which the program goes on. With that, all
   test loops pass but `rare`, which calls something and goes on. That refusal is right: nobody knows how often it happens.
4. **The blueprint is out of date about the router and the planner.** `planner.gather` already lets fast-path contracts pass. In the router it is
   `alone` (`router.py`, line 90) that keeps them out. The candidates of this track do not ask the router.
5. **The older wiring tests used `evis_vec.cpp`, which rustc never runs.** The surveys and rewrites of a real build are in `evis_plugin.cpp`. The steps
   below are for that file, and the test applies exactly these steps to a copy.
6. LLVM 23 vectorizes `checked` and `slice` itself, and the planner leaves such loops alone. The tests force them.

## Differences from the brief and the blueprint

1. "`cap < len` gives `FastTurns == 0`" holds for guards that compare order. With `len == cap` the count is large if `cap < len`, and rightly: the
   guard does not fire then. What is proved is that no guard fires before the computed turn.
2. The first phase uses loads in assembly. With ordinary loads LLVM may assume more about the memory than is true for turns that do not take place.
3. An entry is `vec_lanes` with `cold: 1` and `again`, because `evis.plan.v1` has a closed list of kinds.
4. The survey goes to `<survey>/vec/coldexit`, so that the older planner does not take these blocks for its own.
5. No crates were run with `dev84.py`. The brief forbids the checkouts of benchmark crates.
6. `Terms`, `Maker` and `turnsUntil` are copies from `evis_vec_symbolic.cpp`, which this track may not touch. They belong in a shared header.

## Limits

- Refused: a loop that writes what its guards read; a load that only happens behind the first of two data guards; data that chooses between two
  ordinary ways; a value from the turn before, other than counters; strides in the first phase other than one element after the other.
- An array that begins within one block of the end of a page goes through the original loop entirely, unless a cold call returns in between. That is 0.2% of
  places for 8 bytes and 3% for 128.
- The last turn is always made by the original loop.
- Fat LTO: `surveyColdExit` takes a module, so loops are only surveyed at OptimizerEarly.
- Only innermost loops, at most 16 numbers written per turn.

## For WG-G.1

`WIRING` in the test file holds steps 1 to 5 as text to find and text to put there, each found exactly once in today's `evis_plugin.cpp`. All tests run with it.
`build_evis.sh` needs nothing: it takes every `evis/evis_vec*.cpp`, and the key of the engine covers it.

1. `evis_plugin.cpp`, before the first `namespace evis {`:

   ```cpp
   namespace evis::vec::detail { // evis_vec_coldexit.cpp
   struct PreparedColdExit;
   void surveyColdExit(llvm::Module &M, llvm::FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, llvm::StringRef Hook, llvm::StringRef OutDir);
   std::shared_ptr<PreparedColdExit> prepareColdExit(LoopSite &S, const LoweringEntry &E);
   bool lowerColdExit(LoopSite &S, const LoweringEntry &E, const PreparedColdExit *Known);
   } // namespace evis::vec::detail
   ```

   They may go into `evis_vec.h` instead. The test also declares `isColdBailoutBlock` and lists the cold blocks (`listCold`). Leave that out.
2. `EvisSurveyPass::run(Module &)`: `if (asked(Engine_Vec))` gets braces, and behind `surveySymbolic(...)`

   ```cpp
   vec::detail::surveyColdExit(M, FAM, P.of(schemeOf(Engine_Vec)), HookOptimizerEarly, C.surveyPath(Engine_Vec));
   ```

3. `struct Spot`, behind `Known`:

   ```cpp
   std::shared_ptr<vec::detail::PreparedColdExit> Cold; // instead of `Known`, for an entry with "cold"
   ```

4. `EvisLowerPass::prepare`:

   ```cpp
   if (X.E->has("cold"))
     X.Cold = vec::detail::prepareColdExit(S, *X.E);
   else
     X.Known = vec::prepareSymbolic(S, *X.E);
   ...
   if (!X.Known && !X.Cold)
   ```

5. `EvisLowerPass::entry`: `Done = X.E->has("cold") ? vec::detail::lowerColdExit(S, *X.E, X.Cold.get()) : isSymbolic(*X.E) ? ...`
6. `tools/evis_opt/vec.py`, `candidates`:

   ```python
   from pare_opt_x86_ext import coldexit_planner
   cold = coldexit_planner.make(ctx.contracts, survey / "vec", workers)[0]
   return [*coldexit_planner.merged(lanes(ctx, survey, Path(d), workers), cold), *pixels(...), *guards(...)]
   ```

   They are ordinary `OptCandidate`s, and arbiter and schema take them as they are. The router does not have to change. If it is to be asked for these loops, `alone` in
   `router.py` must not count for them.
7. `tools/pare_opt_x86_ext/machine.py`: take over the rules for `VTESTPS` and `VTESTPD` (`RULES` in `coldexit_proofs.py`). Until then importing `coldexit_proofs` adds
   them for the process.
8. In the test, remove the steps from `WIRING` that the plugin does by then, and keep `listCold`, or drop `ColdBlocks`.
9. Later: move `Terms`, `Maker`, `turnsUntil` into a header, and give `surveyColdExit` a form for one function, for fat LTO.
