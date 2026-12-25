# Wave H4: one search emitter for Engine B, re-entry by credit, two guesses removed

Branch `feat/wave-h4-byterun-credit`, from `852becd`. Three commits, nothing pushed.

| Commit | What |
|---|---|
| H4a `9431d98` | `evis_seq_byterun.{h,cpp}` holds what `lower`, `parsers` and `subset_scan` each had for themselves, `byte_class.py` is the one catalog of byte classes. IR and log identical to `852becd` |
| H4b `1ca1332` | A search comes back after a stop while its credit lasts (`again = 8`). Searches that data ends have 16 turns in front |
| H4c, this commit | `TEXT`/`words()` and the name matcher `grows()` are gone |

`SEQ_KEY` (`ad7efc26...`) and `VEC_KEY` (`803aadff...`) are unchanged. Only files on your list were touched.

## Please look at

1. **The ranking is not strictly the one in the spec.** `(|Set|, -class_cost, loop_order)` alone made `http` slower: 1.029x to 0.918x in instructions, 1.030x to 0.955x in time. It took sets that are idle only in one state of the loop (`80-ff`, once a "maybe not UTF-8" flag is set) over smaller ones that are always idle. So a set that asks for no state goes first, and inside each group the order is the one you gave. With that `http` is at 1.042x in instructions and 1.034x in time (H4b: 1.035x).
2. **`>= 4x` at `again = 1` holds only where a turn is expensive**: `copying` 4.0 to 4.3x, `automaton` 3.9 to 4.1x. The others get 1.3 to 2.4x, because 20 stops in 1000 bytes are 20 calls. The test asks for 4x from the better of the two and 3.6x from the other.
3. **Stops in 2 to 20% of the bytes can cost time.** With credit, `escapes` is at 0.85x with 20% stops and `widening` at 0.83 to 0.90x from 20% down to 2%, which is why its planner asks for none. `stored` is at 0.76 to 0.90x from 20% to 5%, but it was before the credit too. In what I looked at, LLVM had placed the blocks of the fallback loop badly. Not fixed.
4. **16 turns in front are not a gain everywhere.** They meet your `>= 0.99x`, but `word` was better with 9 turns (2.0x against 1.6x at 9 to 15 bytes, 3.4x against 2.1x at 16 to 40). `until` gains at 1 to 15 bytes and loses at 16 to 40 (3.0x against 1.8x). One constant, `PEEL_SEARCH` in `subset_scan.py`.
5. **Credit is live for subset scans only.** `adapters.from_parsers` drops `first/ask/cap` until H5, so parser runs still come back the old way. The x86 planner (`seq_scan`) emits no credit, although the emitter can do it.

## How the credit works (H4b)

Each visit adds the turns it skipped and takes `ask` away, and the sum is cut at `cap`. While it is not negative and enough turns are left, the way back to the gate stays open; otherwise the untouched loop runs to its end. At least one turn of the loop itself lies between two visits, so there is always progress. All sums wrap, without `nsw` or `nuw`. Defaults: `first` 8, `ask` 8, `cap` 64.

- `seq_subset_scan` comes back only if some byte outside the set keeps the loop going. Its planner leaves the credit out for widening copies, where it measured slower.
- A text with too few turns for a search goes through a copy of its own. Without it, 9 to 15 bytes were up to 20% slower.

Times as fast as LLVM's loop, 1000 bytes:

| | 50% stop, `again` 8 | 2% stop, one visit | 2%, `again` 8 | 2%, `again` 1 |
|---|---|---|---|---|
| copying | 1.00 | 1.06 | 3.59 | 3.99 |
| automaton | 1.05 | 1.21 | 2.98 | 4.08 |
| quoted | 0.96 | 1.12 | 2.00 | 2.39 |
| escapes | 0.99 | 1.03 | 1.47 | 1.60 |
| marks | 1.01 | 1.01 | 1.39 | 1.57 |
| stored | 0.99 | 1.06 | 1.34 | 1.27 |
| widening | 0.99 | 1.01 | 0.90 | 0.91 |

With 50% stops the mean is 1.00x, and 0.99x in an earlier run. Your `>= 0.98x` holds for the mean and not for `quoted` alone (0.96x); the test allows a single loop 0.93x. Tokens of 9 to 15 bytes: `word` 1.5 to 1.6x, `until` 1.5 to 2.2x.

**Texts of 1 to 8 bytes pay 1 to 2.5 cycles** in 5 of the 21 test loops that come back (0.81 to 1.02x of LLVM's loop, or 0.85 to 0.97x of H4a). Both copies share the way out, and LLVM saves up to three registers for it. The test limits how many loops may do that.

## The two guesses (H4c)

**`state_skip.py`.** Beside the ranking there is one more rule: if a proof refuses a set, the next one for the same way is tried. Before, the loop got nothing.

Changed plans on Dev-84, H4b against H4c:

| Split | Programs | Loops planned differently | Programs with other instruction counts |
|---|---|---|---|
| Train | 25 | 2, both in `http::uri::PathAndQuery::from_shared` (`seq_scan` to `seq_parser_run`) | `http` 1.029x to 1.042x |
| Val-1 | 28 | 3 in `icu_provider::DataMarkerAttributes` (nothing to `seq_parser_run`) | none |
| Val-2 | 31 | none, in one of the two builds | not counted |

For Val-2 only the plan for the timing build was made. The one for the counting build was stuck in one solver query for over ten minutes, with the sources of H4b as well, and I stopped both. So "0 regressions" is shown for 53 of the 84 programs, and for the rest only that their plan is the same in one build.

The plans are from just before the last fix to the growth detector below. It changes the log only, and `http` was planned again after it.

`state_skip` itself now offers 33 more loops on Train than before. The arbiter leaves all but these two out.

**`evis_seq_vec_prefix.cpp`.** The five points of the spec, with two additions that real code needs. For point 4, a loop that loads the buffer address afresh in every turn counts too: that is what a plain `&mut Vec` argument gives, without a header phi. And an address that comes through a phi of equal addresses is recognised. A read-only argument can not grow anything.

The answer decides which loops are logged, not what is rewritten. On Train 171 loops grow a buffer, 168 by name. Three are no longer found and six are new, for example `VecDeque::grow` and `BytesMut::reserve_inner`. No rewrite changes because of it.

`test_evis_byterun.py Grown`: eight loops that grow a buffer, seven that miss one point each, among them calls named `grow_one`. With all names swapped the answers are the same.

## Checks

One pass on the final code, all green: 171 tests, 1 skipped (`bench_x86.py` had not been run). Release and ASan builds have no warnings and export only `llvmGetPassPluginInfo`.

| Suite | Tests | | Suite | Tests |
|---|---|---|---|---|
| `test_evis_byterun` | 15, and 13 again with ASan | | `test_pare_opt_parsers` | 24 |
| `test_evis_seq_plugin` | 44 | | `test_pare_opt_parsers_gate` | 15 |
| `test_evis_subset_scan` | 43 | | `test_pare_opt_x86` | 28 |
| `test_imports` | 2 | | | |


Also green, since they use the changed planner: `test_evis_infra6` (`Watchdog`, `Hygiene`), `test_evis_antislp_outline`, `test_evis_e2_adapters`, `test_evis_blackboard_wiring`, 132 tests.

- **Without a credit** in the plan: same IR and log as `852becd` for 106 plans (checked at H4b), and for fixed IR by digest (part of the suite).
- **Visits**: 35,702 visits exactly as the rule says.
- **Results**: about 27 million calls bit-exact between forbidden pages, at all alignments, with a stop at every index from 0 to 64. A second time with the plugin under ASan and UBSan.

Dev-84 was compared by instruction counts. Program times were taken for six Train programs only, on a machine that was in use.
