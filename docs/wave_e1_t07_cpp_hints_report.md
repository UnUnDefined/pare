# Wave E.1, Track 7: Engine C of `libevis.so` (`evis_hints.cpp`, `evis_clang_guard.cpp`)

Branch `feat/e1-cpp-hints`, based on `wave-e0-headers-frozen` (b74585f). Four new files, nothing else was edited.

## Result

- Both files compile through `build_evis.sh --compile-only` with no warning (`-Wall -Wextra -Werror`), about 5 s each, and implement everything in `evis_hints.h`.
- `tools/test_evis_hints_plugin.py` ran twice in full through `pare_slot.py --slots 1`: 55 tests, all passed, 36.6 s and 35.4 s. 26 of them are repeats with ASan and UBSan.
- With the same input and the old variable names, the new code gives the same IR and the same log fields as `libpare_hints.so`, and the same drafts as `libpare_clang_guard.so`.
- **Tested against local stand-ins, not the real core.** No branch has `evis_common.cpp`, `evis_plan.cpp`, `evis_loop_utils.cpp` or `evis_plugin.cpp` yet. The stubs are in `target/e1-hints-test/core/` and are not committed. On a branch with neither these nor `evis_plugin.cpp`, only the compile check and the test of LLVM alone run, and the other 52 tests are skipped.
- No speed was measured in this track.

## What has to happen at the merge

1. **`evis_plugin.cpp` needs the wiring in `ENTRY`** (at the top of the test file). That is the code the tests ran with:

   | Place | Passes |
   |---|---|
   | OptimizerEarly, not in the ThinLTO pre-link step | `EvisClangGuardPass`, then `EvisHintsPass` (only records in front of a full link) |
   | VectorizerStart | `EvisHintsPass` with `Link` if OptimizerEarly did not come, then `EvisAntiSlpPass` |
   | FullLinkTimeOptimizationLast | `EvisHintsLinkEndPass`, `EvisTracePass` |
   | OptimizerLast | `EvisTracePass` |

   Engines A and B go behind the guard. `registerAntiSlpVeto` is called once per `PassBuilder`, and the pass gets the object it returns.
2. **`adapters.from_hints` (Track 9) always writes the hook `optimizer_early`.** Hints recorded in a fat link are therefore refused ("proved at another place of the pipeline"). The records now carry `"hook"`; the adapter has to pass it on.
3. **Old guard drafts have to be made and proved again.** The guards and copies are the same, but the copy is moved out by `evis::Outliner` now, which aligns it, so its hash is another one. The prover (`apart_guard.py` with Bitwuzla and Z3) was not run on the new drafts here. The `noalias` lists in the tests are written by hand.
4. Run the test again. As soon as `evis_plugin.cpp` exists it builds and loads the real library by itself.

## How it behaves

**Hints**
- A plan entry has to name the right function, block count, fingerprint and hook. Entries from a manifest of the old planner have no hook and are judged by the fingerprint.
- Block numbers outside the function, and the same way out named twice, give "malformed".
- Survey records carry the new fingerprint, records asked for by `PARE_HINTS_RECORD` the old one. The schema is still `pare.hint_record.v1`.
- Every edit is made on a clone first. With `EVIS_FAULT_INJECT=1` all five hinted functions are refused and the module comes out byte for byte as without the plugin.

**Anti-SLP**
- The rule is the one of B2-T3. The new `MinExtractInsert` is only logged (`crossings`, `many_crossings`) and decides nothing, since B2-T3 measured without it.
- An entry of `stage3_anti_slp` with an empty `ir_sha256` holds for any version of the function. One with a hash is compared at VectorizerStart. The log gives that hash.
- Functions marked `evis-outlined` and those with a loop marked `evis.lowered` keep their SLP pass, whatever the plan or the trial says.
- With a fat link the compiler step has an SLP pass too, and packs the lanes there. The plugin has to be loaded in both steps, or the link finds the damage already done. There is a test for the two steps together.

**Guards**
- `Outliner` marks what it moves out as `evis-outlined`, which makes `isFunctionEligible` refuse it. The pass takes that mark off the fast copy, otherwise Engines A and B would never look at it.
- Entries are first filtered by the digest of the module, since two C files can have a static function of the same name.
- Two more reasons to refuse: "this loop has been guarded before", and "no such parameter", which used to end the compiler.
- `EVIS_CLANG_GUARD=draft` without a survey folder prints a message and does nothing.

## What was tested

The input is C, compiled by clang 23.1.0 and run through the `opt` of LLVM 23.1. The results are linked, called, and compared with a build without the plugin.

| Part | Checked |
|---|---|
| Hints, `default<O3>` and `lto<O3>` | edge, bit, table and two versioned loops applied; one of them becomes a loop with `<8 x i32>` that LLVM does not make by itself; all flags; rollback; 15 entries that do not fit, each refused for the expected reason; recording changes nothing; nothing is rewritten in front of a link |
| Anti-SLP, both pipelines | 64-bit lanes stay scalar; 32-bit only if asked; loops that SLP packs well are unchanged; moved out and lowered functions are skipped; functions with packed floating point or much else keep SLP; AVX-512DQ is left alone; plan entries with a right, a wrong and no hash |
| Guards, `default<O3>` | drafts; finished drafts with `noalias` and vectors; overlapping buffers, and a buffer that lies on its own length; the survey of the hints sees the copies in the same run; wrong module, draft or parameter; rollback |
| Trace, both pipelines | a line for each loop that came out of a versioned one, vectorized or not; no name left in the IR without a trace |
| Old plugins | the same IR for five sets of flags and the fault switch, the same records, logs and drafts |

To see whether the tests notice mistakes, nine were put into a copy of the plugins, one at a time: the check for kernels, the two limits of the anti-SLP rule, fingerprint, hook, the mark on the copy, `and` turned into `or` in the guard, draft hash, and parameter check. Seven were noticed at once. The two limits (floating point, much else) were not, so a test was added, and now all nine are.

Not covered: guards in the pre-link step of a fat link, Rust input, and more than one module in a link.
