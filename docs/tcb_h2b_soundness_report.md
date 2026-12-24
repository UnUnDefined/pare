# TCB-H2b: soundness of Engine B, Engine C and the poison gate

Branch `feat/tcb-h2b-seq-hints-poison`, from `5e19e3b`, 2026-12-24. Not pushed.

All nine findings and both small cleanups are fixed. Each finding has a reproducer in `tools/test_evis_tcb_h2b.py` next to a correct case that
still has to go through. The suite has 21 tests and takes 4 s. On `5e19e3b` the same file gives 48 failures.

**One listed suite is red:** `test_evis_hints_plugin.py`, one test in both pipelines. It compares the new plugin with the old `pare_hints.cpp`,
which still has HGP-01. See "Needs a decision".

## What was wrong and what happens now

| Item | File | Before | Now |
|---|---|---|---|
| P0-1 | `evis_seq_lower.cpp`, `scan`, `looseLoad` | The code generator did not know that the assembly reads memory. `llc -O3` moved the loose load in front of an earlier store | `~{memory}` and a side effect. `finalize-isel` shows `sideeffect mayload maystore` |
| P0-5a | the same file, `limbs` | 2^61 limbs are 0 bytes modulo 2^64, and 0 bytes are apart from everything | Turns are clamped to 2^56. The loop does the rest |
| P0-7 | `evis_seq_parsers.cpp`, `Walk::load`, `Model::memory`, `needed`, `dryRun` | A value was passed on to a load over a store that may go to the same place. The dry run then followed the wrong pointer | A value is only passed on over stores that are known to be apart. Loads that only the dry run does are checked too |
| HGP-01 | `evis_hints.cpp` | With `EVIS_HINTS_FLAGS=assume`, a bit that can be poison was assumed | The assumption is only made if the bit is never undef or poison. The constant is put in either way, so no hint is lost |
| HGP-02 | `pare_opt_hints/planner.py` | `hacks.gate` does not say when a proof leans on `or disjoint` or on a vector index | `prove()`, the only call site, uses `noundef_gate.gate` and refuses with "takes something for granted" |
| HGP-04 | `noundef_gate.py`, `_safe_phis` | `phi nnan` and `phi ninf` counted as never poison | They do not. `blackboard.py` starts from the same set, so it is closed there too (tested) |
| HGP-05 | `unmarked_freezes` | Only operations with a flag in `f` counted as makers of poison | Every operation that `_makes_poison` knows |
| HGP-06 | `lets_through`, `_judge` | Only values from outside were followed, not operations. `undef` was skipped | Operations that can make poison are followed too, and what the original hides becomes a condition of the proof. `undef` in a replacement is refused |
| HGP-07 | `broken_promises` | `dereferenceable` without `noundef` was believed | Refused, also `dereferenceable_or_null`. With `noundef` nothing changes |
| cleanup | `independent_smt.py`, `same_as` | Did not read `effects_on_the_way` | Answers "unsupported" |
| cleanup | `test_pare_canonical_cache.py` | `setUp` did not copy `evis_contract` | It does |

Seen live on the old code: the loose load returns the old byte, both parser loops end in SIGSEGV, and `mul_acc` leaves other numbers behind.

For `scan` I could show the missing flags in the output of `finalize-isel`, but not a wrong order in the final assembly.

## One more hole, found on the way

`lets_through` told loads apart by their place in the list of effects. As soon as a replacement looks into a table, or loads in another order, the
places no longer match, and a hidden load could pass for one that the original always looks at. Loads are now told by their address and by what was
written before them. The test is "the other load".

## What it costs

Measured with the old and the new gate on 128 regions of the corpus in `test_pare_contract.py`:

- 211 proofs that are no replacements (`Law`, `Cover`, `DeadGuard`, `Named` and others): no change.
- 35 `SameAs` proofs: 32 are still without a condition, 3 now have one (`all_token`, `decode_two`, `encode_four`).

In those three, a `gep inbounds` or `add nsw` stands behind a condition that the replacement writes in another way, and the gate does not ask a solver
whether the two are equal. `evis_contract/summaries.py` and `summary_verify.py` do not use proofs with a condition.

A shift by an amount that is visibly short enough (`zext`, or `and` with a constant) no longer counts as a maker of poison. Without that, 6 of the 35
would have had a condition.

Not measured: Dev-84, and how many parser loops in real crates are refused because of P0-7.

## Where the audit differs from what I found

- **HGP-06, `undef`:** the gate did not approve that pair. `verify.replaces` refuses any replacement with an unknown value. The new rule is a second lock.
- **HGP-07:** exploit A is already stopped, because the plugin writes no `dereferenceable` without `noundef` since TCB-H1. `verify.replaces` stops
  exploit B, because it wants equal arguments. `verify.py` is unchanged.
- **HGP-04:** a replacement cannot contain a loop, so `phi nnan` could not get in that way. The way through unmarked freezes was open.
- **P0-5a:** of the sizes I tried, only 2^61 + 1 with a distance of 8 bytes gave other memory. A program with that many limbs runs into a page
  fault anyway.

## Checks

Release build: no warnings with `-Wall -Wextra -Werror`.

| Suite | Result |
|---|---|
| `test_evis_tcb_h2b.py` | 21 OK, also `Assembly`, `Limbs` and `Parsers` with a plugin built with ASan and UBSan |
| `test_pare_soundness_wd.py` | 44 OK. In a first run next to other suites, one question to Z3 ran out of time |
| `test_evis_hints_plugin.py` | 54 of 55, see below |
| `test_pare_opt_hints.py` | 38 OK |
| `test_pare_opt_parsers_gate.py` | 14 OK |
| `test_pare_canonical_cache.py` | 40 OK |
| `test_evis_tcb_h2a_soundness.py` | 25 OK |
| `test_imports.py` | 2 OK |

Not on the list, but they use the same code: `test_evis_seq_plugin` (44), `test_evis_blackboard_router` (49), `test_evis_blackboard_wiring` (45),
`test_evis_tcb_layer1_soundness` (19), `test_pare_independent_smt` (15), `test_evis_summary_engine_wiring` (22) and `test_evis_summaries_lto` (38) are
OK. `test_evis_wave_f_soundness` has 39 of 40: `test_a_region_that_is_never_left` fails on `5e19e3b` in the same way.

`test_pare_contract.py` was not run.

## Needs a decision

`LikeTheOldPlugins.test_hints` wants the same text from `libevis.so` and from the old `libpare_hints.so`. With `assume` they now differ: the old one
assumes a bit that is computed from a C load without `!noundef` and that only a `select` looks at. That is HGP-01. Neither file is mine, so I changed
neither. Either

1. take `("assume", {"PARE_HINTS_ASSUME": 1}), ` out of the list in `tools/test_evis_hints_plugin.py`, `test_hints`. With that line gone, the classes
   `LikeTheOldPlugins` and `Hints` pass (tried on a copy in memory). This is what I would do.
2. or make the same fix in `llvm-plugin/pare_hints.cpp:860`, if anybody still builds the old plugin.

## Still open

- **P0-1, third site:** `Lanes::bytes()` in `evis_vec_symbolic.cpp` has the same assembly without `~{memory}`. The file belongs to a sibling track. The
  fix is the same line as in `looseLoad`.
- **`independent_smt.lets_through`** has the gaps of HGP-06 and the one with the loads. It agrees, without a condition, to all five wrong pairs that
  `noundef_gate` now stops. The brief allowed one to three lines in that file.
- **`llvm-plugin/pare_hints.cpp`** still has HGP-01.
- `BLIND` in `tools/test_evis_tcb_layer1_soundness.py` excuses `independent_smt` for a panic path that does more. That is no longer needed.
- The keys of proofs contain `noundef_gate.py` and `independent_smt.py`, and `lower_key` contains the plugin's sources. The first run after the merge
  is cold.
