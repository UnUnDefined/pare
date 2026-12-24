# TCB H1: soundness of the Layer 1 contracts

Branch `feat/tcb-h1-layer1-soundness`, based on `e3a43cd`. Changed: nine files in `llvm-plugin/src/`, one new test file, this report.

## Result

All ten P0 findings are fixed in the plugin. The reproducers go through the real `opt`, the real `libevis.so` and every judge (`verify.py` with Bitwuzla and Z3, `noundef_gate.py`, `independent_smt.py`).

| Test file as committed | Base plugin | This branch |
|---|---|---|
| 19 tests | fails, 68 failed checks | all pass, 7.6 s |
| Wrong claims that some judge proves (F-01 to F-09) | 46 | 1, see "Still open" |
| Right claims that some judge does not prove | 7 | 0 |

Every wrong case has a right one beside it that differs in little, so refusing everything would fail too.

## What was wrong and what the plugin does now

"False" counts wrong claims proved with the base plugin. F-10 has tests of its own.

| | False | Was | Now |
|---|---|---|---|
| F-01 | 4 | `and`/`or` hid poison of one side, as `select` does | Values keep `and` as `and`. Conditions of paths are built apart, with `ite` where an undefined value is involved |
| F-02 | 16 | Folding dropped what makes a term poison (`trunc(zext nneg)`, `255 +nuw 1`, equal arms under a poison condition) | Folds only if nothing is lost. A constant that breaks its own flag is `undef` |
| F-03 | 2 | Reading one lane depended on all lanes | Only the lane that is read. An index past the end is poison |
| F-04 | 5 | Division by zero, and lowest number by -1, were SMT-LIB numbers | Each division says as an assumption that neither happens |
| F-05 | 4 | GEP flags were lost on wide or several indices | Truncation, product and each sum carry `nuw`/`nusw` |
| F-06 | 7 | Broken promises on inlined arguments were ignored at the call, and for `dereferenceable` | Function and call site both count |
| F-07 | 1 | `dereferenceable` was believed without `noundef` | Needs `noundef`. Dropped if something in the region may free the memory |
| F-08 | 5 | `ctlz`/`cttz`/`abs` ignored their poison flag, `memcpy` was read as `memmove` | Result is undefined for that input. `memcpy` says that the ranges are equal or apart |
| F-09 | 2 | A bare `unreachable` was read as a panic. Volatile, atomic and escaped stores before a panic were missed | It is undefined to go there. Such stores count as effects |
| F-10 | own tests | A cycle with two entries was summarized as a straight line | `irreducible_cfg`, no summary of the function. The loop inside keeps its contract |

Fixed on the way, with tests: lengths over 64 bits, operand bundles of `llvm.assume`, values that the slow path of a guarded loop needs, targets that are big-endian or have no 64-bit pointers.

No new operators and no change to the schema.

## Checks on the final sources

| | |
|---|---|
| Build | `-Wall -Wextra -Werror`, 0 warnings. The key matched the sources, so the build of 12:52 was reused |
| Exports (`nm -D --defined-only`) | only `llvmGetPassPluginInfo` |
| `test_evis_tcb_layer1_soundness.py` | 19 of 19 |
| `test_evis_plugin_core.py` | 64 of 64 |
| `test_pare_soundness_wd.py` | 44 of 44 |
| `test_imports.py` | 2 of 2 |

From the session before the restart, same sources: `test_evis_vec_plugin`, `_vec_reduce`, `_vec_strided`, `_summaries_lto`, `_e2_adapters`, `_seq_fixes_and_cc` and `_blackboard_router` pass in full.

**Two suites are red, and they are red on the base commit too.** I ran the failing tests on an unchanged copy of `e3a43cd`: same tests, same messages.

- `test_evis_hints_plugin.py`, 6 failures: `test_a_processor_that_can` (4), `test_hints` (2)
- `test_evis_seq_plugin.py`, 8 failures: `test_4_folds` (3), `test_5_out_of_line_with_several_loops` (1), `Together` (4)

`libevis.so.lower_key` is the same before and after, so the engines themselves did not change.

## Effect on real code

286 bitcode files of the Rust toolchain's own libraries, old plugin against new:

| Mode | Contracts that differ and are complete before or after | Complete on one side only |
|---|---|---|
| full | 756 | 0 |
| default | 170 | 0 |

In full mode 324 of the 756 have more assumptions, 202 guarded loops have more results, 27 have an `undef` that was not there, and 5 exits now have effects before the panic. How many contracts there were in total was not saved.

An earlier build of the same day (before the last edits to `terms.cpp` and `control_flow.cpp`) was also compared by what discovery proves on the 756: no law lost (138 algebra, 24 piecewise, 2 loop families on both sides), and proofs that a panic cannot happen went from 193 to 220. This was not repeated with the final build.

## Still open

1. **`independent_smt.py` never reads `effects_on_the_way`.** It still agrees to `maybe_a_panic` (F-09), where one way is a panic and the other is `unreachable`. The gate, `noundef_gate` and `verify.py` refuse it. The test lists this exception by name in `BLIND`. The file belongs to another track, and until it is fixed its "agreed" is not enough by itself.
2. **Loops do not say that `ctlz(x, true)` is poison for 0.** Only code without loops does. As before, nobody exchanges a whole loop on the strength of it.
3. **Not run on the final sources:** the reproducers under ASan and UBSan (`EVIS_TCB_ASAN=1`), Dev-84, and any timing.
4. **`test_pare_contract.py` and `test_evis_blackboard_wiring.py` were cut off by the restart.** Neither had a failure up to there, but that was only 47 of 148 and 28 of 45 tests. They should be run at the merge.

## For the merge

`libevis.so.extract_key` changes, so stored contracts and everything keyed on them are made again once. The first run after the merge is a cold one.
