# Wave H2b and P11a: the walker's prover, live rule digests, and a limit for every proof

Branch `feat/wave-h2b-walker-prover-and-p11a`, on top of Wave H1 (`b0e7b47`). Nothing pushed.

| Deliverable | State |
|---|---|
| D1 walker prover, 11 obligations, wiring | Done. All 9 allowed turns of the fixture and 2 more are proved at every width by Bitwuzla and Z3. **Tested on blocks that the test writes itself**, because H2a's C++ is not there yet |
| D2 live `rules_digest()`, WG-5 upgrades | Done. The 4x4 `f64` inverse proves in 1.5 s (4 lanes) and 3.0 s (8 lanes) without a cache |
| D3 90 s limit, remembered refusals, continuous pool | Done on made-up slow proofs. `applicate_color_2bpp` was not reproduced and Dev-84 was not run, so the saved minutes are not measured |
| Bonus `reversed8` | Done. The two tests that were red on the base are green |

## Decisions for you

1. **The 90 s limit loses a few proofs that exist today.** Of 21,061 proofs in the shared cache, 5 took longer than 90 s (the longest 149.9 s: `block pare_ext_7d78fcc8f202d8294d551e37_8`). They will now time out unless `EVIS_PROOF_SECONDS` is higher. A timeout also depends on how busy the machine is, and it is remembered until `EVIS_FRESH=1` or `EVIS_FRESH_PROOFS=1`.
2. **Filters in the walker are on by default.** Plain filters (`EVIS_DYNOUT_COMPACT`) are off because they lose when data keeps few elements. The spec gives the walker a back-off for that on H2a's side. If H2a ships without it, set `EVIS_WALKER=0` or filter out turns with cursors.
3. **The first run after the merge is cold.** `proofs.py` changed and every key now has the rules in it, so no older proof is found.

## What H2a has to write

The full text is in the docstring of `walker_proofs.py`. `Sample` in the test writes exactly this and can serve as a model. In `<survey>/vec/walker/*.ll`, for each width W:

| Function | Meaning |
|---|---|
| `i32 pare_walker_<x>_<W>(ptr numbers, acc_in, acc_out, kept_in, kept_out, vals, masks, stream<k>.., table<k>..)` | One block; each pointer only if it is used. Not 0: a turn leaves because of its data, nothing is stored, `acc_out == acc_in`, `kept_out == kept_in` |
| `void pare_walker_fold_<x>_<W>(acc_in, init_in, scalar_out)` | All lanes and the first value into one |
| `i64 pare_dynout_compact_<size>_<half>_<cpu>(vals, out, mask)` | As today. `slack` units are refused |
| `i64 pare_walker_enter_<x>_<W>(ptr numbers)` | Turns for the fast loop: 0 or at least W, and `lookahead + 1` stay with the loop |
| `i64 pare_walker_page_<x>_<W>(ptr numbers)` | Turns to go back; W or more means leave. Never goes back if `rewind` is `none` |
| `i64 pare_walker_done_<x>_<W>_<phi>(ptr numbers)` | What each slot and cursor phi goes on with. **New, and required** |

Each entry of `blocks` is `{"name", "lanes", "numbers", "args", "asks", "enter", "page", "fold", "units", "done"}`. The lanes of each fold start at a multiple of 32 bytes. Every load of program memory goes into a `freeze` and nowhere else.

## The eleven obligations and what breaks them

| | Broken on purpose | Found by |
|---|---|---|
| 1 turn | wrong guard, mask, room, operation, stored value, start value (9 cases) | both solvers `sat` |
| 2 seen | wrong value stored or kept, a turn that reads what an earlier one wrote | both `sat` |
| 3 rollback | fold before Ask, cursor moved on Leave, store before Ask | both `sat` |
| 4 early | a lane left out of the guard, a block that leaves for nothing | both `sat` |
| 5 page | one page further, `first_min` one page off, goes back too far or where it may not | both `sat` |
| 6 done | wrong mask, all turns counted, wrong unit, one turn too many | both `sat` |
| 7 fold | wrong identity, `+0.0` for `-0.0` with real IEEE rounding, a lane used twice | both `sat` |
| 8 compact | count one too high, a byte behind the last, two table numbers swapped | both `sat` |
| 9 entrance | `lookahead` off by one, areas not compared, fewer turns than a block has | both `sat` |
| 10 undefined | a range without `noundef` in the caller, an unmarked freeze in the callee | refused, no solver |
| 11 frozen | a load without `freeze`, one that is also used directly, one wider than its elements | refused, no solver |

The solvers get these questions as text, so the quick check with sample values cannot answer in their place. 10 and 11 are about undef, which machine code does not have, so there is nothing to ask a solver.

**One lemma has only one solver behind it.** For `f64`, Z3 does not confirm `x + y = y + x` in 40 s; Bitwuzla does. The repo already treats it that way (`fp_lemmas.ALONE`), and each proof that uses it says so under `"fp"`.

**Refused on purpose:** filters that write into their own input, state in memory, filters that write every element and only then decide, a float sum unless every `fadd` on the way has `reassoc`.

## Wiring

- `vec.py`: `walked` adds walker candidates, only for loops that no other `vec_lanes` candidate has. `EVIS_WALKER` (default 1) switches it. Without `<survey>/vec/walker` nothing changes.
- `adapters.from_walker` refuses an entry that also has `cold`, `dynout` or `reductions`, as the plugin does.
- `vec.inside` takes a `checker`, so walker turns can follow calls into a function with its own contract.
- **Remembered plans:** `_context.depends` treats `vec/walker` as family `vec`, like `coldexit` and `dynout`. A new plugin makes it plan again. A new cost in `adapters.py` or `types.py` does not, for any of the three: `MAKES_COSTS` in `_context.py` (not mine) leaves them out. That can give stale costs, never a wrong proof.

## D2: keys

`machine.rules_digest()` is worked out anew each time (about 4 ms): every rule in `X._EXEC` with its code and what it was made from, plus the files behind them. It is the same for different import orders. It is in the key of every proof, refusal and turn, together with both solvers. One changed rule changes all 12 kinds of keys in the test.

Already true on the base: the stack limit in `proofs.py` was 4,088, `OnZ3.call` sorted operands, `strided_proofs.block` used the NaN lemmas, and `vec.following` was gone. New: `summaries=` and `blackboards=` on `planner.make` and `walker_planner.make`. `turns.py` and `strided_proofs.py` did not need a change.

## D3: P11a

- **Limit:** each proof has `EVIS_PROOF_SECONDS` (90). Its solvers are ended with it. A process stuck inside a library is ended a little later from outside. This also covers the planners that I do not own. The copy kernel is exempt.
- **Remembered:** refusals and timeouts, for the same code, rules, solvers, budget and limit. Not crashes, lost memory or broken pipes.
- **Pool:** remembered answers are found before any process starts, a free worker gets the next job at once, and a worker above `EVIS_WORKER_MAX_RSS_MB` (2048) is replaced between two jobs.

## `reversed8`

Bitwuzla stalled on the question whether two areas are apart when one runs backwards: signed offsets, with both root pointers still in the formula. Now offsets count from the first byte, and one pointer is replaced by what it must be if the addresses are equal. That replacement is a query of its own (`pointer a b`), so nothing is taken on trust. The 42 `apart` queries of the test library take Bitwuzla 4.6 s in total. A distance that is too short is still `sat`.

## Checks

The seven suites, final code, 54 s side by side:

| Suite | Result |
|---|---|
| `test_evis_walker_proofs` (new) | 52 tests, OK |
| `test_evis_p11a_planner` (new) | 26 tests, OK |
| `test_evis_wg_g2_regressions`, `test_evis_summary_engine_wiring`, `test_evis_e2_adapters`, `test_imports` | OK |
| `test_evis_vec_bitops` | OK except `Arbiter.test_subset_scan` |

**`Arbiter.test_subset_scan` is red on the base too** (same 5 cases on a clean copy of `b0e7b47`). It is about the limit for short scans in `arbiter.py`. That suite has no classes named Plans or Rules, so I ran all of them.

Also run, all OK:

- `test_evis_vec_reduce` and `test_evis_vec_strided`, whole
- `test_evis_vec_coldexit`: `Proofs`, `Mutants`, `Plans`, `Rust`, `SeveralLoops`, `Rewriting`
- `test_evis_vec_dynout`: `Rules`, `Spoiled`, `Witnesses`, `Mutants`, `Plans`, `Refused`
- `test_pare_opt_x86_ext`: `Proofs`, `Exact` (both red on the base because of `reversed8`), `Refusals`, `Meaning`
- `test_evis_vec_plugin`: `Planner`, `Kernels`
- `test_evis_wg_g1_integration`: `Keys`, `Shipped`, `Choices`, `Library`

The last one runs the real driver and found a bug of mine that the seven suites did not: a contract that layer 1 had declined stopped the whole build. Fixed, with a test.

Not run:

- Dev-84, and any timing of compiled code
- `test_evis_vec_coldexit`: `Runs4`, `Runs8`, `Runs16`, `Runs32`, `ColdBlocks`, `Surveys`, `Instructions`, `Sanitized`
- `test_evis_vec_dynout`: `Everything`, `SixteenAtOnce`, `ThirtyTwoAtOnce`, `Masks`, `Slack`, `Copies`, `WideCopies`, `FromRust`, `Sources`, `Sanitized`, `Times`
- `test_pare_opt_x86_ext`: `Random`, `Nothing`, `Sanitized`
- `test_evis_wg_g1_integration`: `Sanitized`
- `test_evis_vec_plugin`: all other classes
