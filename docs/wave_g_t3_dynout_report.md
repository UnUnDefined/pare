# Wave G, Track 3: loops whose output does not keep step with their input

Filters, escaping, and copies of a length that is only known at run time now have a fast way in Engine A. All test loops are proved, lowered and run. It is
not wired into `libevis.so` yet. That is `WG-G.1`, and the steps are at the end.

| | |
|---|---|
| Test suite | 57 of 57 tests pass, `tools/test_imports.py` passes |
| Test loops | 27 loops with a cursor and 4 copies, all proved by Bitwuzla and Z3, lowered, same result and same memory as the original |
| Ordinary Rust through real rustc | 23 loops: 15 understood, 12 planned, 11 accepted by the arbiter, all lowered, same output |
| Mutants | all 4 of the brief, both solvers answer `sat` to each |
| Compiler, sanitizers | 0 warnings under `-Wall -Wextra -Werror`, nothing from ASan or UBSan |
| Speed | 13x for a filter that keeps half, **down to 0.76x for one that keeps 5%**. See "Speed" |
| Dev-84 | **not run.** What this gains in real programs is not known |

## What it does

**Compaction** (`if keep(x) { out[k] = x; k += 1 }`), elements of 1, 2 or 4 bytes. Eight turns at once: a mask says who is kept, a table of 256 rows puts them side by
side, and exactly as many bytes are written as the loop itself would write. A filter may write into its own input, as `Vec::retain` does. Whole vectors are written
(`slack`) only into memory that the function has just been given and that nobody has written to. The plugin decides that again by itself: a plan that
asks for it elsewhere is refused.

**Expansion**, 1 to 4 elements per turn: escaping, Latin-1 and UTF-16 to UTF-8, RGB to RGBA. If all turns of a block are of the usual kind, they are done at once. If
one is not, nothing has been written, and the original loop goes on.

**Copies**, `dst[i] = dst[i - distance]`, `memcpy` and `memmove`. The length is asked first. 16 to 31 bytes are two overlapping moves in place. From 32 bytes on
a match calls the kernel that Engine A already has. Everything shorter stays with the original code.

The original loop always stays and does at least the last turn.

## The proofs

| | What is proved |
|---|---|
| Turn | The turn is the one of the contract of layer 1. No data can make it leave the loop while the guards hold. |
| VC-0 | The rules for instructions agree with this processor and with x86-model, stores included. Tests on chosen numbers, not proofs. |
| VC-1 | The conditions in front are enough: room, areas apart, no wrapping, for every place that the cursor could have reached |
| VC-2 | Each of the 256 masks by itself, on the machine code with its table: the right elements, the right count, no other byte changed |
| VC-3 | A block of an expansion does all its turns, or says no and has written nothing |
| VC-4 | The two moves for every length from 16 to 31 at every distance, and the kernel for blocks by induction |
| VC-5 | Two swapped table entries, a byte behind the end, a store before the question, two moves at distance 8: `sat` from both |

Besides the mutants, 22 wrong descriptions of a turn and 9 turns of another loop are refused.

**Not proved, only tested:** LLVM's answers about which pointers are apart and about fresh memory, that LLVM compiles a block in its place as it did alone, the
branches around it and the values behind the loop.

## Tests

The suite ran once with stored proofs: 26 tests in 58 s, 27 in 43 s, and the 4 timing tests in 2 s. A run without stored proofs was cut off by the
restart. Until then 43 of these tests had passed in it, with none failing. **So there is no complete run from nothing.** Missing in it are the
classes `Slack`, `FromRust`, `Sanitized`, `Refused` and `Plans`. The sources are the same since, except for two lines of dead code taken out of the
test file.

- Lengths 0 to 65, 257 and 4096, with 0, 3, 50, 97 and 100% kept. The output ends at a page that may not be touched, and all other memory is compared with a pattern.
- All 256 masks for 1, 2 and 4 bytes, for the pieces alone and in loops.
- Copies: distances -65 to 64 and three larger ones, lengths 0 to 129 and three larger ones. Areas that overlap, in both directions.
- Eight loops compiled by rustc from Rust source, with bounds checks and unwinding.

## Speed

LLVM -O3 alone against -O3 behind Engine A, least of 40 runs, small loops in the cache, on a machine that was busy with other tracks. Not a benchmark.

| Loop | Case | Before | After | |
|---|---|---|---|---|
| `keep8` | 4096 elements, 50% kept | 8041 ns | 609 ns | 13.2x |
| | 95% kept | 747 | 589 | 1.27x |
| | **5% kept** | 526 | 614 | **0.86x** |
| `keep32` | 4096 elements, 50% kept | 7440 | 574 | 13.0x |
| | **5% kept** | 488 | 582 | **0.84x** |
| `fresh32` (slack) | 4096 elements, 5 / 50 / 95% kept | 640 / 7827 / 1003 | 255 / 300 / 315 | 2.5x / 26x / 3.2x |
| `escape` | 4096 elements, nothing to escape | 996 | 230 | 4.3x |
| | 64 elements, nothing to escape | 23.1 | 9.7 | 2.4x |
| | **16 elements, nothing to escape** | 6.4 | 7.0 | **0.91x** |
| | **4096 elements, 10% / 50% escaped** | 2821 / 8540 | 3114 / 9446 | **0.91x / 0.90x** |
| `match` | 16 to 31 bytes from 32 or more away | 3.8 | 1.7 | 2.2x |
| | 1000 bytes from 1 to 15 away | 232 | 23 | 10x |
| | 1 to 15 bytes; 32 to 63 bytes from close by | 2.8 to 8.6 | 2.7 to 8.8 | 0.98x to 1.03x |
| `records` (`memcpy`) | 16 to 31 bytes | 46.7 | 18.9 | 2.5x |
| | 1 to 15 bytes; 64 to 255 bytes | 60.3; 85.8 | 62.3; 86.9 | 0.97x; 0.99x |

**Where it loses.** The branch of the original loop is nearly free if it is easy to guess. Filters that keep 5% and write exactly were slower in seven of eight
measurements, the worst at 0.76x (`retain16`, in an earlier run). An expansion loses about 10% from 10% unusual data on. The planner cannot see the
data, so it plans these loops anyway, and the arbiter accepts them.

## Ordinary Rust

23 loops, written as people write them, through real rustc with the glue below. 12 are planned: 5 filters with a slice or a raw pointer, the loop inside of
`Vec::retain`, 4 encoders, 2 joins. The arbiter refuses the one in `Vec::retain`: 306 bytes in a function with two loops. The older planner of Engine A takes none
of the 23, so nothing competes. What is not planned:

| Loops | Reason |
|---|---|
| `collect`, `extend`, the first loop of `Vec::retain` (4) | data can end the loop, and what the turns behind it read may not be there |
| filter and escape with `Vec::push` (2) | a turn that ends in an unusual way: `push` may grow |
| a match with `Vec::push` (1) | a load of an unusual kind |
| indices of `f32` above a bound (1) | floating point |
| matches in a slice or by pointer (2) | areas that may overlap: only with `--copies` |
| RGB to RGBA (1) | LLVM vectorizes it itself |

So the most idiomatic filters, `push` and `collect`, are the ones that it does not take.

## Differences from the brief and the blueprint

1. No Dev-84 subset was run, and none of the speedups expected there has been checked.
2. An entry is `vec_lanes` with `dynout: {mode}` among its parameters, because `evis.plan.v1` has a closed list of kinds. The plugin already accepts `vec_dynout` and
   `vec_dyn_copy` too.
3. The survey goes to `<survey>/vec/dynout`, so that the older planner does not take these blocks for its own.
4. The kernel for `memcpy` from 32 bytes on is proved and tested, but off (`--longest`). The planner's help says that `memcpy` was as fast. The numbers behind
   that were not kept.
5. Copies that may overlap are off (`--copies`), as in the older planner. In the table above they never lost more than 2%.
6. `kParserCopy` stands in `evis_vec_dynout.cpp` a second time. A test compares the two texts.

## For WG-G.1

Steps 1 to 6 were applied to a copy of today's `evis_plugin.cpp`. Each text to replace was found exactly once, it built without a warning, and the 23 loops above went
through it. For step 7 the same calls were made from a script. The committed test still hooks in through `evis_vec.cpp`, which rustc never runs.
`build_evis.sh` needs nothing: it takes every `evis/evis_vec*.cpp`.

1. `evis_plugin.cpp`, before the first `namespace evis {`:

   ```cpp
   namespace evis::vec::detail { // evis_vec_dynout.cpp
   struct PreparedDynOut;
   void surveyDynOut(llvm::Module &M, llvm::FunctionAnalysisManager &FAM, const FunctionFingerprint &FP, llvm::StringRef Hook, llvm::StringRef OutDir);
   std::shared_ptr<PreparedDynOut> prepareDynOut(LoopSite &S, const LoweringEntry &E);
   bool lowerDynOut(LoopSite &S, const LoweringEntry &E, const PreparedDynOut *Known);
   } // namespace evis::vec::detail
   ```

2. `EvisSurveyPass::run(Module &)`: `if (asked(Engine_Vec))` gets braces, and behind `surveySymbolic(...)`

   ```cpp
   vec::detail::surveyDynOut(M, FAM, P.of(schemeOf(Engine_Vec)), HookOptimizerEarly, C.surveyPath(Engine_Vec));
   ```

3. `struct Spot`, behind `Known`:

   ```cpp
   std::shared_ptr<vec::detail::PreparedDynOut> DynOut; // instead of `Known`, for an entry with "dynout"
   ```

4. `EvisLowerPass::prepare`, instead of `X.Known = vec::prepareSymbolic(S, *X.E);`

   ```cpp
   if (X.E->has("dynout"))
     X.DynOut = vec::detail::prepareDynOut(S, *X.E);
   else
     X.Known = vec::prepareSymbolic(S, *X.E);
   ```

5. The same function: `if (!X.Known)` becomes `if (!X.Known && !X.DynOut)`.
6. `EvisLowerPass::entry`:

   ```cpp
   Done = X.E->has("dynout") ? vec::detail::lowerDynOut(S, *X.E, X.DynOut.get()) : isSymbolic(*X.E) ? ...
   ```

   With Track 2 in the same places: ask for `"cold"` and `"dynout"` one after the other, and step 5 becomes `!X.Known && !X.Cold && !X.DynOut`.
7. `tools/evis_opt/vec.py`, `candidates`: one more term in the list.

   ```python
   from pare_opt_x86_ext import dynout_planner
   *dynout_planner.make(ctx.contracts, survey / "vec", workers)[0]
   ```

   They are ordinary `OptCandidate`s. Arbiter and schema take them as they are, and a missing survey gives none.
8. `tools/pare_opt_x86_ext/meaning.py` and `machine.py`: take over what `dynout_isa.install` adds, which is `movzx` from a second byte (`movzx edx, dh`), addresses for `vmovaps`, and
   the lines for x86-model. Until then, importing `dynout_isa` changes `meaning` and the executor for the whole process.
9. If the kinds `vec_dynout` and `vec_dyn_copy` are wanted: `KINDS` and `TIE_BREAK` in `plan_schema.py`, `PLACES` in `types.py`, the list in `evis_plan.cpp`, and `isSymbolic` in
   `evis_plugin.cpp`. The plugin compares `TIE_BREAK` word for word, so both sides change together. Nothing needs this.

To decide in G.1:

- **Exact filters on data that is rarely kept.** Without a profile they can lose up to a quarter. Either accept that or plan them only where a profile
  or a branch weight says that the data is mixed.
- **`copies=True`.** Run `lz4_decompress` and `lzfse_compress` with it first.
- **Fat LTO.** `surveyDynOut` takes a module, so nothing is surveyed at VectorizerStart. It needs a form for one function.
