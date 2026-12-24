# Wave F Track 4: summaries of callees and inner loops, contracts of a whole fat LTO link

Branch `feat/wf-summaries-lto`, based on `wave-e-unified-complete`. Only the 12 files of this track are changed.

## Result

- The merged module of a fat LTO link can be described as a whole, callees first, before the link optimizes it. The rest of the link gives byte for byte the same code.
- Calls and inner loops name the arguments they read and write also when the pointer walks, comes out of a phi, or is moved by the outer loop. Before, these were "anywhere" or a phi without a name.
- A caller can use what is proved about a callee, in three guarded ways (below). Each has a positive test in which Bitwuzla and Z3 both say `unsat`, and tests in which it has to refuse.
- `census` works bottom-up in waves and hands summaries upward, so what is explained about a callee is not looked for again.

**Not in force yet.** Files that were frozen for this track have to call it: `evis_plugin.cpp`, and `hacks.py` or `verify.py` (Wave F.1). The tests put both in place themselves. Until then nothing gets faster and no score changes, so there is no number for either here.

### A real program

`pare-scan` from this repository, built by cargo with `lto = "fat"`, std included, with the library as Wave F.1 will wire it:

| | |
|---|---|
| Machine code without the library, with it, with it writing contracts | the same three times (SHA-256 of the disassembly) |
| Build time | 8.7 s, 8.6 s, 10.9 s (one run each, on a busy machine) |
| Contracts | 7,176, of which 4,162 are complete. All say `full_lto_early`, none is written twice |
| Waves | 9, no cycle among the regions that are described |

The merged module of the same program, given to the library from before this track and to the one of now:

| | Before | Now |
|---|---|---|
| Contracts, complete ones | 7,176, 4,162 | the same |
| Calls of functions that write "anywhere" (of 826) | 50 | 23 |
| Calls of functions that read "anywhere" | 428 | 371 |
| Nested loops that write "anywhere" (of 1,363) | 32 | 43 |
| Nested loops that read "anywhere" | 391 | 387 |
| Regions whose writes are all known by argument | 925 | 971 |
| Regions that `region.check` of the same version refuses for what a call leaves out (of 1,186) | 0 | 0 |
| Time in `opt` | 0.96 s | 0.96 s |

One row goes the wrong way, on purpose. In whole functions the old extractor named a pointer that the inner loop loads anew in each of its turns, as if it were one object. That is "anywhere" now. In loops nothing was lost, and 52 nested loops are named better.
Mode 2 loses nothing by it, since it refuses such a callee anyway.

**Extractor and `region.check` belong together.** Contracts of the old library under the new check: 94 of the 1,186 are refused. The other way round: 16. So contracts that are kept from before have to be extracted again. Until then those regions count as unproved, never as proved wrongly.

Two contracts of this program (`Check::every`) are not valid by `schema.py`: "the inlined calls are not the ones in the accounting". The old library writes the same two. They are refused, not misread. Not fixed here.

## The extractor (C++)

**`evis_contract.cpp`.** `fullLinkContract(Level)` makes the module pass for `FullLinkTimeOptimizationEarly`. It always builds a `CallGraphInfo` with `AtOnce = true`, goes through `Order`, and writes `"hook": "full_lto_early"`.
With `opt` it is tested through `EVIS_CONTRACT_HOOK=full_lto_early` and `-passes=evis-contract-module`.

- *Twice.* `ExtractedModules` remembers the module. The entry belongs to the pipeline's `ModuleAnalysisManager` and goes away with it, so a later module at the same address is not mistaken for the old one. The function pass keeps quiet about such a module.
- *Analysis cache.* After the pass, dominator tree, loops, SCEV, alias analysis and memory SSA run again for every function exactly as if nobody had looked. LLVM keeps `TargetIR`, `TargetLibraryInfo`, the two metadata alias analyses and the assumption cache on any invalidation. They hold nothing about the code, or keep themselves up to date.

**`callgraph.cpp`, `loops.cpp`.** `pointees` follows a pointer through any chain of GEPs, casts, phis and selects. If all ways end at arguments, globals or stack slots, all of them are listed. If one ends elsewhere, such as at a loaded pointer, it is still "anywhere".

| Access | Before | Now |
|---|---|---|
| `fill` writes through a pointer that walks from argument 0 | anywhere | argument 0 |
| `either` reads through a phi of arguments 0 and 1 | anywhere | arguments 0 and 1 |
| Inner loop writes a row that the outer loop moves along argument 1 | a phi without a name | argument 1, and LLVM says `no_alias` against argument 0 |
| Pointer loaded from memory | anywhere | anywhere |

Three things are different from the brief:

- `Callee` has no new fields, since `contract_internal.h` is not a file of this track. `nonnull` and `noalias` are in `args` of the callee's contract, `can_panic` and `callee_bounded` at the call, `immutable` in `globals`. They were right already, and a test checks them now.
- `stripAndAccumulateConstantOffsets` is not used. `getUnderlyingObject` drops all offsets, and an access record has no place for one.
- A pointer that goes through a phi of a function that was copied into its caller stays "anywhere". That is decided in `ir_lift.cpp`.

## Using a summary (`summary_verify.py`)

`vouch` believes no word of a `RegionSummary`. The digest has to fit, effects, panics and termination are worked out again from the contract, all contracts below have to pass `check`, the claim goes through `hacks.gate` again, and bounds are proved again by both solvers. Nothing that can come back to itself gets through.

| Mode | What the caller gets | Only if |
|---|---|---|
| 1 | The results as terms over what was passed | Pure, cannot panic, bounded. `SameAs`, `Law` or `FloatLaw` is proved with `requires == ()`. All that the callee takes for granted is proved at the call |
| 2 | Loads through an object that the call cannot reach see the old memory | `-1` is not in `writes_args`, and the caller's contract says `no_alias`, and nothing else, for this object against every object that is written |
| 3 | Bounds of the results, and `noundef` | Cannot panic. All that the callee takes for granted is proved at the call. `noundef_gate` itself finds the outputs initialized |

"Proved at the call" means from the entry facts of the caller and the guard of the call, `unsat` in both solvers. If anything is missing, the call stays the black box it was: any result, `memory.forget()`.

Where this ends:

- **`no_alias` is LLVM's word**, as everywhere in this layer. No solver proves it. Mode 2 rests on it, for the one turn it is said about: nothing is carried into the next turn.
- **Mode 2 does not help a `Law` today.** The law checkers use a memory in which every load is a new unknown. It helps where the real `verify.Memory` is used: the induction of `check_self`, or a `SummaryRegion` directly.
- Mode 2 needs every write to go through an argument. Writes to a global or through a loaded pointer count as `-1`.
- `noundef` can only be handed on at an `fn_call`, and only if all results are initialized. The contract has one mark per call and none for the results of a nested loop. `noundef_gate` is unchanged.
- A claim of tier `shape` (right, but too long to explain anything; the limit is 4 operations) is enough for Mode 1, since the terms are exact. It is not enough as a part of a `CompositionalLaw`, and `known_parts` leaves it out.

## Bottom-up discovery

- The extractor works strictly callees first. The file is not quite in that order: the loops of a function stand outer before inner, and a function that is too long to be asked for by itself comes right after its first caller (16 of 826 calls). Both were so before. `summaries.py` sorts.
- `summaries.waves`: Tarjan's components, a cycle counts as one. A region that can come back to itself has the summary `None`.
- `census.discover_all` works wave by wave. A claim goes into a summary only if it requires nothing. If it requires something, the caller asks for itself as before.
- `branches.inside` takes parts from `child_summaries` first and falls back to `in_full(child)`. The gate proves them again as parts of the `CompositionalLaw`.
- `region.check` now also refuses a nested loop that leaves out an argument or global it uses, and a summary that contradicts the call. To find out where a pointer comes from, it follows it through nested loops into their contracts.
- `std_summaries.exported()` gives the pure helpers of core and std as `RegionSummary`, the same class.

## Tests

`tools/test_evis_summaries_lto.py`: 38 tests, twice in a row without a failure (50 s and 13 s), without a proof cache.

| Class | Tests | What |
|---|---|---|
| `Objects` | 6 | What calls and nested loops are said to read and write, and that a call that leaves out half of it is refused |
| `FatLto` | 5 | Order, hook, asked twice, analysis cache, LLVM's own `lto<O3>` pipeline (same IR), and `rustc -C lto=fat` with 8 units and std (same machine code) |
| `Order` | 6 | Cycles, waves, the pipeline of `census`, `shape`, and that nothing changes without summaries |
| `Formula` | 9 | Mode 1 |
| `Memory` | 8 | Mode 2 |
| `Results` | 4 | Mode 3 |

Mode 1 unlocks a `Law`: the loop `crc = f(crc ^ x)` is one matrix over GF(2) per turn, which nobody can say without knowing `f`. With one bit of the matrix wrong it is refused.

Existing suites on the final code, with the base commit next to it wherever something failed:

| Suite | Result | Base commit |
|---|---|---|
| `test_evis_plugin_core.py` | 64 of 64 | not needed |
| `test_pare_soundness_wd.py` | 44 of 44 | not needed |
| `test_evis_blackboard_router.py` | 49 of 49 | not needed |
| `test_pare_std_summaries.py` | 2 of 13 fail | the same 2, with the same text |
| `test_pare_contract.py` | 3 of 166 fail, in both full runs | the same 3 fail there, but not all in one run (below) |

**`test_pare_std_summaries.py`.** Both failures are about `std::path::Components::next`: "an undefined value reaches memory" when the contract is run on numbers.

**`test_pare_contract.py`.** Run alone, all three tests pass on both commits, twice each.

- `Recognizer.test_corpus` for `add_carry` and `sub_borrow` (style `pointer`) also fails in the full run of the base commit. The contracts it reads are the same byte for byte.
- `Discovery.test_reductions_are_associative` for `usub_sat` at 32 bits passed in the one full run of the base commit. In a run of only `Calls`, `Corpus`, `Deep` and `Discovery` it fails on both commits. The test helper `job_rows` calls `census.discover_region`, which sets `verify.TIMEOUT_MS` to 2000 and leaves it there for all later jobs of that worker.
  With 2 s this proof fails every time, with 60 s it goes through in 4 s, on both commits with the same count of steps, and no file of this track runs in it. Why the base commit got through once is not explained.
- The first two probably have the same cause. That was not checked. `discover_region` could put the limit back when it is done; that is not changed here.

Refused, as they have to be: `f` and `g` that call each other, a callee that writes through a loaded pointer, `A` and `B` that may be the same (`sat` in both solvers), a missing or contradicted `no_alias`, an argument that may be null or out of range, a callee that can panic, a claim that requires something, and summaries in which any one word is false.

## For Wave F.1

1. `evis_plugin.cpp`: declare `EvisContractPass fullLinkContract(OptimizationLevel L);` in `evis::contract`, and at `FullLinkTimeOptimizationEarly`, if `Me->describes()`, `MPM.addPass(contract::fullLinkContract(L));`. The exact text is `GLUE` in `tools/test_evis_summaries_lto.py`, where a copy of the plugin is built with it.
2. Summaries in proofs. The tests do it like this (`with_summaries`), and it needs no change to `verify.py`:

   ```python
   with summary_verify.wired(), summary_verify.about(region):
       hacks.gate(summary_verify.strengthened(region).region, candidate)
   ```

   All of `hacks.gate` has to be inside, for it makes the key of the proof cache, and that key has to name the summaries. If `verify.Region._call` is to hand over by itself instead, `Region.step` has to as well (it gives the memory its objects and adds the bounds to the facts), `_PLAIN_CALL` and `_PLAIN_STEP` have to be the old bodies, or it calls itself forever, `_wired` has to be true, and `about(region)` is still needed: a `verify.Region` only knows its contract.
3. `proof_cache.py`: add `evis_contract/*.py` to `_outside()`. Proofs are remembered by the code of `pare_contract` alone. For now `region.TAKEN` pins what `check` uses by its hash, a test holds the two together, and the key of a region with summaries in force contains the code of `evis_contract`.
4. **Decide before wiring 1: fat LTO plans can lose their contracts.** Once the link pass runs, no `vectorizer_start` contracts are written for that module. Kernels are still put in at the vectorizer, where the code has other blocks and fingerprints. `plan_schema.py` (`HOOKS`), `evis_plan.cpp` and `evis_opt/types.py` only know the two old names, and `test_evis_plugin_core.py::test_fat_lto` expects `vectorizer_start`. Either plans for fat LTO also learn to be made at the start of the link, or the function pass goes on writing and the new contracts are only for proofs about callees.
