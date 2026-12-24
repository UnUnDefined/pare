# Wave F Track 3: blackboard, router and float lemmas are in use

Branch `feat/wf-blackboard-fp`, based on `wave-e-unified-complete`. The twelve files of this track and this report, nothing else.

## Result

- **Router.** With `mode="compile"`, 623 of 1,266 regions (49.2 %) are skipped before anything is asked: no solver, no check of the contract, no sample input. The census is the default and does not even build a blackboard.
- **Same proofs.** On 58 regions searched in both modes, compile mode finds exactly the proofs that the census finds with the same plug-ins, word for word. CPU time 13.1 s for the census, 4.1 s for compile mode, both without a proof cache.
- **Nothing lost.** Where the router lets a proved loop family go, the planner of kernels has no kernel for it either (8 loops), or the function is built for size (49 loops). No dead edge is lost.
- **`recognize(c, bb)`** gives the same guesses on all 931 distinct contracts and the same proved answers on all 238 that can belong to a family. It tries 339 of 1,428 finders.
- **`_promised_leaf` is closed.** 236 of the 529 live-ins that it used to call promised no longer are.
- **Flags without a solver.** Under `STRICT_SMT`, Bitwuzla and Z3 confirm all 383 discharged `or disjoint` flags in regions that can be proved at all. 0 disagreements, 0 left open.
- **Strict floating point.** Five loops that were refused before are now proved on their machine code: `x * 2.0` in both widths, the same with `abs` and with a select, and `fma(x, -y, -k)`. The two loops that show the bits of a result to integers are still refused.

**Not measured:** what this does to the compile time of a real crate. Nothing sets `EVIS_DISCOVERY_MODE=compile` yet, and the command that would (`evis_cli/driver.py`) belongs to another track.

## Two mistakes found on the way

1. **The blackboard overlooked `x.to_bits() >> 31`.** It took every shift by a constant for lanes being packed, so the sign of a NaN could reach an integer unnoticed. That could have allowed a lemma that keeps "a NaN" but not its bits. It now keeps track of how wide a number is, and only whole numbers may move. Of 23 contracts with floats that I compared, one changes its answer: the loop that does just that.
2. **Kept proofs did not depend on the lemmas.** `proof_cache.py` hashes only `pare_contract/`. A change of `fp_lemmas.py`, `blackboard.py` or `noundef_gate.py` would have left old answers in place. `hacks.py` now registers these files. Proof caches start cold once because of that.

## Hook A: router

| What | Where |
|---|---|
| `attach_blackboard(region, child_summaries=None)` | `blackboard.py`. Kept with the region, by the digest of the contract and of what is said about its children. `attached(region)` never returns a stale one. |
| `RouteDecision.run_smt`, `wanted_hacks(decision)` | `router.py`. The table `NEEDS` lists the plug-ins for each pass. A pass that is not listed gets all of them. |
| `Search(region, mode)`, `discover(region, hacks, mode)` | `hacks.py`. The argument, else `EVIS_DISCOVERY_MODE`, else `census`. Any other word is an error. |
| `recognize(contract, bb=None)` | `recognize.py`. A blackboard of another contract is ignored. |

A region that is only routed to `hints.edge` or `hints.version` is asked about dead guards and nothing else. A plug-in that the router has never heard of is always asked.

**Strides.** If LLVM names no stride for a write, or its claim was dropped because nobody could prove it, the address itself is read as a sum of counters: `base + 5 * i` moves by 5. I took the claim away from 172 writes on the corpora. The same stride comes back for 165, none for 7, a wrong one for 0. An index times an index, times an argument, masked, or widened from a counter that can wrap stays without a stride.

## Hook B: undef and poison

`_promised_leaf` now walks all of a live-in's definition: flags, fast-math flags, `cttz`, `ctlz`, `abs`, divisions, `freeze`, and shifts that are not by a constant in range. All four cases of the Wave E report are closed. Compared with the old gate on 1,156 contracts, no claim is newly refused, and 13 regions list more conditions (621 before, 636 now).

`noundef_gate.leans_on(..., bb)` drops discharged flags before it asks. If none are left, it asks nothing. This needs a true contract, a usable blackboard of this very contract, and `STRICT_SMT` off.

Under `STRICT_SMT` nothing is dropped. Every discharged flag goes to both solvers, on a contract without any such flag:

| Discharged flags | Number |
|---|---|
| In distinct regions of the corpora | 445 |
| In regions whose contract does not check, so they are never dropped | 62 |
| Asked about | 383 |
| Proved by both solvers | 383 |

An input that breaks a discharged flag raises `Disagreement`, and a question that fails with an error raises too. There is no vector index in these regions, so that path is only tested by hand-written contracts.

`verify.Region(..., discharged_disjoint=...)` leaves out facts that follow anyway. Leaving out a fact can only make less provable, so no proof rests on that list. If the check fails without them, it is done again with them.

**Who gains from this today:** the check in compile mode and `noundef_gate.gate`. `hacks.gate` never asked about these flags, so discovery saves nothing there.

## Hook C: strict IEEE-754

`canonical_fp_node` rewrites with proved lemmas only. New is `fma(-x, y, z) = fma(x, -y, z)`, which `machine.py` needed for `vfnmadd`:

| Width | Bitwuzla | Z3 |
|---|---|---|
| f16, f32, f64 | `unsat` | `unsat` |
| The same without the second minus sign | `sat` | `sat` |

Z3 does not finish f64 as it stands. Both sides multiply the same two significands. The test proves that they are the same, then puts any number in place of the product. What holds for any number holds for the real one.

A lemma that keeps a NaN but not its bits is used only where nobody looks at those bits:

- `float_laws.py`: if the blackboard says so for the contract. Lemmas that only Bitwuzla confirms are tried last, and the summary names them as `used_alone`.
- `pare_opt_x86_ext`: if `turn_observes_nan_payload(turn)` says so for the loop, and `nan_bits_decide` for the machine code. Whatever is not clear counts as looking.

"A NaN each" counts as equal only for results of arithmetic. Loads, copies, signs and everything else are compared bit by bit. Each proof records which of the two was used, and which lemmas.

| Loop, AVX2 and FMA | Answer |
|---|---|
| `x - k`, `x - y`, `(x + k) / 8.0`, `fma(x, -y, y)`, `fma(k, -x, y)` | proved |
| `x * 2.0` (f32), `(x - k) * 2.0` (f64), `fma(x, -y, -k)` | proved, refused before |
| `x + 0.0`, `(x + y) + k`, `(x + y) + y`, `x + (y + y)` | proved, each against its own code |
| `(x * 2.0).to_bits() ^ 0x55`, `(x * 2.0).to_bits() >> 31` | refused |
| code of `x + (y + y)` for the loop `(x + y) + y`, and the reverse | `sat` |
| code of `x - y` for the loop `x + y`, and the reverse | `sat` |

`x + 0.0 = x`, `x * 0.0 = 0.0` and `(x + y) + z = x + (y + z)` are `sat` in both solvers at f16 and f32, and none of them is ever used. With the observer forced to say "somebody looks", the newly proved loops are refused again.

## Tests

All through `pare_slot.py`, on a busy machine.

| Suite | Tests | Time | Result |
|---|---|---|---|
| `test_evis_blackboard_wiring.py`, first run | 45 | 176 s | OK |
| `test_evis_blackboard_wiring.py`, second run | 45 | 173 s | OK |
| `test_evis_blackboard_router.py` | 49 | 54 s | OK |
| `test_pare_soundness_wd.py` | 44 | 12 s | OK |
| `EVIS_TEST_TIER=fast test_pare_opt_x86_ext.py` | 16 | 20 s | OK, 4 skipped, as before this work |
| `noundef_gate.py` | 10 | 0.2 s | OK |
| `test_pare_float_laws.py` Encoders, Formulas, Code | 18 | 74 s | OK |
| `EVIS_TEST_TIER=fast test_pare_opt_x86_ext_ifconv.py` | 16 | 253 s | OK |
| `test_evis_cache.py` | 36 | 20 s | OK |
| `test_evis_e2_adapters.py` | 50 | 1 s | OK |
| `test_imports.py` | 2 | 10 s | OK |
| `test_pare_contract.py` Hacks, Regions, Schema, Recognizer, Verifier, Rewriter, Frozen, Discovery, Corpus, Calls | 106 | 724 s | OK |

The parts of the new test do not depend on each other, so names can go to several processes. Four tests of the AVX2 suite only run in the full tier or need the full proof of the copy kernel. I did not run the full tier, nor the classes Plugin, RedTeam, RealCrates, Scanner, Names and Deep of `test_pare_contract.py`.

## For the merge

- Set `EVIS_DISCOVERY_MODE=compile`, or pass `mode="compile"`, where the compiler driver starts discovery. Audits must leave it alone.
- `Search.region.check()` is false for a skipped region because nobody has checked it. Look at `skipped_by_router` before counting it as unsound.
- If a new pass gets a name in `router.py`, give it a line in `NEEDS`. Without one it is asked everything, which is safe and slow.
- The rules about NaN live in two places on purpose: `blackboard.py` for contracts, `turns.py` for loops and machine code. A change of one is no change of the other.
