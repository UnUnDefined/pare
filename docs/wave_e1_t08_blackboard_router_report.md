# Wave E.1 Track 8: fact blackboard, float lemmas, router, region summaries

Branch `feat/e1-blackboard`, based on `wave-d-complete`. New files only, nothing in `tools/pare_contract/` was touched.

## Result

- `build_blackboard`: median 0.23 ms, p95 0.81 ms, no solver. **Two of 1,266 regions take longer than the 5 ms target** (about 9 ms, both in `fdeflate`, 1,745 and 1,237 nodes).
  Best of five for each region, since the machine was busy.
- `route`: median 0.008 ms, p95 0.017 ms, longest 0.021 ms.
- 624 of 1,266 regions (49.3 %) need no solver in compile mode. Of the loops alone it is 178 of 520 (34.2 %).
- No idiom on the list is missed: 23 functions at `-O2` and `-O3`, 46 of 46 ask the right pass.
- The planners of Wave D were asked about what the router skips (550 pairs of loop and planner). They give a kernel for none of it, except where the skip is on purpose (6 in functions built for size, 2 where LLVM already has vectors).
- `or disjoint`: 457 of 460 discharged without a solver. Variable `insertelement` indexes: there is none in these regions, so 0 of 0. That path is only tested by hand-written contracts.
- All ten Tier 1 and Tier 2 float lemmas are proved by Bitwuzla and by Z3 at f16, f32 and f64.

Nothing uses these modules yet. Whether compile time really drops is therefore not measured: 49.3 % counts regions, not solver seconds.

## What is there

| File | Content |
|---|---|
| `tools/evis_contract/types.py` | Frozen records: `FactBlackboard`, `RegionSummary`, `RoutePlan`, `RouteConfig` and their parts |
| `tools/evis_contract/blackboard.py` | `build_blackboard(contract, children=(), post_opt=None)`, passes A to E |
| `tools/evis_contract/fp_lemmas.py` | `normalize_fp_op(op, w, args, allow_arith_nan=True, allow_alone=False)` |
| `tools/evis_contract/router.py` | `route(bb, mode="compile" or "census", config=DEFAULT)` |
| `tools/evis_contract/summaries.py` | `order_regions_bottom_up`, `build_region_summary`, `bottom_up` |
| `tools/test_evis_blackboard_router.py` | 49 tests |

## Are the bounds right?

| Check | Amount | Outside |
|---|---|---|
| Random expressions, 200 inputs each (8, 16, 32, 64 bits, 50 operators) | 600 expressions, 3,145,800 values | 0 |
| Every operator on 4-bit operands within random bounds | 219,513 results | 0 |
| Random loops, 25 starts, up to 40 turns | 400 loops, 275,800 turns | 0 |
| Real regions on random inputs, poison followed | 756 regions, 29,033 turns, 1,410,571 values | 0 |
| Bounds proved for all inputs by Bitwuzla and Z3, through `hacks.gate` | 165 edge cases, 60 random expressions | 0 |

Real regions were run up to 200 nodes. In 99 more no random input met the conditions on entry, so nothing was checked there. The meaning of the operators in the tests is written on its own, not taken from `blackboard.py`. 7,696 of the 9,729 bounds in the first row say more than "any value".

`range`, `nonnull` and flags are only used where the contract makes breaking them undefined. `or disjoint` and the index of an `insertelement` are never used as facts, since they are what is to be shown.

After importing and running the blackboard, the router, the summaries and the lemmas in a fresh process, neither `z3` nor `bitwuzla` is loaded.

## Recall

| Idiom | Pass | -O2 / -O3 |
|---|---|---|
| base32 (static table, passed table) | `vec.lanes` | yes |
| hex encode (both tables), hex decode | `seq.hex` | yes |
| adler (four lanes) | `seq.adler` | yes |
| crc32, crc64 lsb and msb | `seq.crc` | yes |
| csv field | `seq.scan` | yes |
| csv with quotes, json string | `seq.parser_skip` | yes |
| jpeg to rgb and rgba, clamp, grey, red and blue swapped | `vec.pixel` | yes |
| `Vec::push` (3 forms) | `vec.vec_prefix` | yes |
| dead guard (panic, table, no loop) | `hints.edge` | yes |

Of the loop corpus of `test_pare_contract.py` at `-O3`, 68 spellings in 11 groups should get a pass of their own, and all 68 do. In 20 more LLVM has vectors, and the vector pass is left out on purpose.

Misses that these checks found, all fixed:

- Found by the list: `Vec::push` was skipped when the vector is not a local one, and for a new empty vector.
- Found by comparing with the planners: pixel loops without a clamp, that is channels swapped, bytes negated, grey as `(77r + 150g + 29b) >> 8`.
- Found by the plug-in for dead edges: selects inside a loop that repeat a test made on entry. The rule for them costs about 43 more regions, asking about every select about 145.

`crc_fold` was left out of that comparison, since one question can take ten minutes. The dead edge comparison covers 343 regions that are not asked.

## Regions without a solver, by source

| Source | Loops | Functions | No loops | Pieces between loops |
|---|---|---|---|---|
| Train: adler2, qoi, fdeflate | 48 of 188 | 29 of 42 | 93 of 109 | 211 of 211 |
| Corpus of `test_pare_contract.py` | 105 of 233 | 15 of 220 | 14 of 14 | |
| Idioms, red, beyond, guard | 25 of 99 | 44 of 96 | 40 of 54 | |

Without the pieces between loops, which no pass takes anyway, it is 413 of 1,055 (39.1 %). The Train crates were compiled from exported copies, and their checkouts are unchanged.

## Float lemmas

46 questions per width, all `unsat` from both solvers, with IEEE rounding to nearest even. The slowest took about 10 s (Z3, f64 division). With a NaN whose bits are looked at, only the two Tier 1 rules are left. Another order of a sum, `x + 0.0`, `fma` as two steps, a common factor and division by 3 are never rewritten, and both solvers have a counterexample for each at f16. Exchanging operands (`ALONE`) is off unless asked for.

## A gap in `noundef_gate.py`, not fixed here

`noundef_gate._safe_phis` calls a carried value "never poison" in four cases where it can be:

1. `cttz`, `ctlz` with the poison flag: the plugin does not write the flag down.
2. `abs`, for the same reason.
3. `nnan` and `ninf`: they are in `fmf`, and the gate only looks at `f`.
4. A live-in whose definition is, say, `add nuw`.

The likely effect is a missing "x is initialized" in `requires`. I have no example of a false proof. The blackboard is stricter in all four cases. The file belongs to another track, so this needs a decision there.

## Differences from the blueprint

- `constant_trip_max` counts turns, one more than `trip.constant_max`.
- `llvm_vectorized` is `None` if a function has vector and scalar loops.
- An address loaded from memory is no reason to skip for lookups of up to 1 MiB, for cursors, and for loops with a push.
- `vec.vec_prefix` is also asked if the data decides when the loop ends, `vec.pixel` also without a clamp if LLVM has no vectors, and `hints.edge` also for selects.
- Bounds that keep growing are widened one by one after three rounds. Over 2,000 nodes, carried values that are no counters get none.
- `copysign` is not rewritten.
- Regions of a cycle get no summary of each other. Whoever calls one assumes nothing.
- New fields with defaults: `usable`, `has_internal_branches`, `has_value_facts`, `has_informed_select`, `output_nodes`.

If `bb.usable` is false, the contract is incomplete or ends at a fallback call. Its bounds must not be used in a proof.

## Running it

The compiled contracts are kept in `target/evis-blackboard-tests`. The first run needs `rustc` and `cargo`.

```
/home/micah/work/pare-ood/pare_slot.py -- python3 -B tools/test_evis_blackboard_router.py --workers 1
```

All 49 tests passed in two full passes on the final code, each pass as nine separate jobs through the gate (45 s limit each). Together that is
about 70 s of work. `tools/test_imports.py` passes too. A run of the whole file as a single job was queued behind 34 others and not waited for.
