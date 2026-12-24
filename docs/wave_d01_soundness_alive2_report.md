# Wave D, Track 1: undef and poison in the contracts, and a refinement checker for LLVM IR

Branch `feat/wd-soundness-alive2`, from `be2e14e`. Nothing pushed.

## In short

* **The holes in the contracts are closed.** Of 41 small programs, 20 have a panic that must stay. The old plugin let 10 of those be
  proved away. The new one lets none, and all 21 panics that really are dead are still proved dead.
* **Real code hardly notices.** 171 of the 439 hot Train regions with a contract got another contract, and no region lost its contract.
  One formula is gone (json_rust, 0.17% of its workload), rightly so. No claim that a panic is dead was lost on a hot region, so I know
  of no wrong rewrite in Train that came from these holes.
* **There is now a checker for rewritten LLVM IR.** It catches all 30 wrong rewrites of a known list and accepts all 30 right ones. On
  the functions that the hint pass really changes in 14 Train crates it found nothing wrong. It gave a full or bounded yes for 33 of
  90, and no answer for the other 57. Read it as an alarm with gaps. It is no proof of the pass.
* **One step is left for the merge.** `hacks.gate` does not ask the new gate helper yet, because its files belong to other branches. The
  patch is ready.

## What was wrong

LLVM has values that are no number. `undef` is another number each time it is looked at. `poison` spoils whatever is computed from
it. Neither is undefined behaviour until the program branches on it, or loads through it, or passes it as `noundef`. `freeze` turns
both into some number, and every `freeze` may pick another one. The contract said none of this. Research report D4 found three
places where that made a proof false. This branch found more.

| # | what the contract said | why it is false | found by |
|---|---|---|---|
| 1 | `range` and `nonnull` of arguments and live-ins, always | without `noundef` a value that breaks them is poison, and a freeze makes any number of it | D4 |
| 2 | two freezes of the same value are the same term | each may pick another number | D4 |
| 3 | `freeze undef` is one unknown number, wherever it stands | the same | D4 |
| 4 | an `insertelement` past the end changes nothing | the whole vector is poison | D4 asked, confirmed here |
| 5 | `llvm.expect` is a freeze | it hands poison on | here |
| 6 | a freeze of what the last turn of a loop left is that value | it may have been poison | here |
| 7 | `range` on the result of a call, without `noundef` | as 1 | here |
| 8 | a freeze of a value from before the loop is the same in every turn, so it can bound the trip count | it is made anew in every turn | here |
| 9 | `align` of a pointer without `noundef` | as 1 | here |

With the plugin of `be2e14e`, ten of the test cases below gave a false proof, and `independent_smt.py` agreed with every one of the
ten. It reads the same JSON, so it could not know better. That is worth remembering: two translators of one contract do not check the
contract.

What a false proof does. It says a panic cannot happen when it can. If the panic is taken out and the value is used afterwards, the
program goes on with a number the test was there to stop. If nothing uses the value afterwards, taking the panic out is legal by
LLVM's rules even then, since the freeze may be taken to have picked a number that passes. `test_pare_soundness_wd.py` checks both.

## What changed

**The plugin** (`ir_lift.cpp`, `json_emit.cpp`, new `ir_lift.h`)

* `range`, `nonnull` and `align` are written only where the value is known to be neither undef nor poison.
* Every argument, live-in, load, call result and carried value has `noundef: true` or `false`.
* Each freeze of something that may be undef has a number of its own and is marked. The mark is made so that `terms.py`, unchanged,
  gives it a fresh symbol. `tools/pare_alive2/INTEGRATION.md` explains how.
* A freeze inside a loop is a new number in every turn, and no trip count is claimed from it.
* `insertelement` and `extractelement` past the end are poison in the terms too.
* `dereferenceable` is dropped for loops and pieces if LLVM says that the memory can be freed. `can_be_freed` says the stricter fact.
* LLVM 23's byte types (`b8`) are declined, with the reason `byte_type`.

**The second translator** (`independent_smt.py`) no longer takes the plugin's word for it. It uses a range only next to `noundef`, works
out by itself which leaves may be undef, refuses a freeze without a number that is used twice, knows `exact`, and lists what a claim
needs (`arg 0 is initialized`, two sides of an `or disjoint` that do not overlap) in `needs`.

**The gate helper** (`tools/pare_alive2/noundef_gate.py`) stands in front of `hacks.gate`. It refuses contracts that promise too much, and
turns the rest into conditions: a value looked at twice has to be initialized, a `select` that hides a poisoned value may only become a
mask if that value is initialized, the sides of an `or disjoint` have to be apart, an index has to be inside the vector. The last two
are only named if the proof really needs them and they do not follow from the rest. A claim that it cannot read is refused.
`hacks.gate` does not call it yet, since `verify.py` and its tests belong to another branch. The patch is in the folder and was
tried on a copy: with all three merge patches the 51 tests of the gate, the schema, the plugin and discovery pass, and so do the 29 new tests that use
the plugin or the gate. The rest of `test_pare_contract.py` was not run on that copy, so run it once after the merge.

**The refinement checker** (`tools/pare_alive2/ir_refine.py`) reads two `.ll` files, before and after, and knows nothing of contracts or
of the plugin. It runs both functions on symbols, up to 4 turns of each loop, and asks Bitwuzla and Z3 whether the second can do anything
that the first cannot. Real functions have too many paths for that. So `parts.py` cuts them at blocks that both versions share, starts
each part from any state, and asks whether both arrive at the next cut with the same values and memory. If every way through every part
is covered, the answer holds for any number of turns. If a loop had to be followed turn by turn, it says for how many. Only a
difference seen from the start of the whole function is called wrong.
**Alive2.** `build_alive2.sh` builds it in `~/.cache/pare-alive2` for rustc's LLVM 23.1, without root (commit a68009c). It serves as a second
opinion on `ir_refine.py`, with which it shares nothing but Z3. It agrees on 57 of the 60 known rewrites. It lets three wrong ones pass:

* `range_without_noundef`: a panic on a frozen value is dropped. Alive2 asks "can the first function return as well?" and "can it return the
  same number?" one after the other, and the freeze may choose anew each time.
* `slot_that_a_call_sees` and `slot_that_a_call_changes`: a function that is called gets the address of a stack slot. Alive2 neither compares
  what is in the slot at the call, nor lets the callee write there. Both are open TODOs in its `ir/memory.cpp`.

The first is the very mistake of hole 1. So Alive2 alone would not have been enough here.

## Results

**Tests**, all on the final code

| what | result |
|---|---|
| plugin build | no warnings |
| `test_pare_soundness_wd.py` | 44 of 44, in four runs |
| `test_pare_independent_smt.py` | 15 of 15 |
| `test_pare_contract.py` | 162 of 162, run in nine parts |
| the 41 programs, both translators | 0 false proofs (old plugin: 10), 0 true ones lost |

The 41 programs cover all nine rows of D4's table, and also `nuw`, `exact`, `nonnull` of a live-in, `or disjoint`, `insertelement` past
the end, and `select` against `and`.

**How far Train was exposed.** Of 6108 regions with a contract, 439 are hot (0.1% or more of some workload).

| the contract had | hot | all |
|---|---|---|
| `range` or `nonnull` without `noundef` | 17 | 134 |
| `align` without `noundef` | 5 | 58 |
| a freeze of something that may be undef | 9 | 84 |
| two freezes or more (csv_core, json_rust) | 7 | 15 |
| an `or disjoint` | 87 | 756 |
| a value that may be undef, looked at twice | 248 | 2940 |

The hottest exposed region is the decode loop of weezl, 23.4% of its workload. A plain rule "no `noundef`, no `range`" would have hit
116 hot regions. In 99 of them the range may stay, because a value outside it makes the program undefined anyway.

**What closing the holes cost.** All 171 hot regions with a changed contract were proved again with the old and the new one. 169 gave the
same. `work_json_rust#S2` lost a formula that looked through a freeze of a byte that may be undef; its formula in pieces is still
there. `work_qoi_encode#L2` differed once and not in four repeats of each, so that was load on the machine. The gate helper saw 555
proved claims: it refused none and put a condition on 210.

**Real rewrites.** 14 Train crates, 106 hints. "Pass alone" is what the hint pass writes, "with cleanup" is after LLVM tidied it up. A
function that comes out the same both times is counted once, under "pass alone".

| | pass alone | with cleanup |
|---|---|---|
| functions that changed | 49 | 41 |
| wrong | 0 | 0 |
| right for any number of turns | 18 | 7 |
| right for one or two turns | 4 | 4 |
| no answer: out of time, too many paths, solvers | 22 | 28 |
| no answer: atomics are not modelled | 5 | 2 |

Alive2, with the same functions and the same time, called none wrong. It confirmed 6 of the 33 and settled 2 that mine left open (both
crc32fast `update_fold`). The rest was too long for it or not supported.

**Can the checker see a mistake in real code?** In the accepted functions (pass alone) I turned 80 comparisons round, one at a time. 29 were
called wrong, 45 lost their yes, and 6 were still accepted. I read the code of those 6:

* 3 are no mistakes (claxon `predict_fixed`): they guard a check that can never fail, so both versions do the same.
* 2 need more turns than the checker can manage. httparse shows it in the 4th turn, and the limit of 400 paths is reached in the 3rd.
  roxmltree shows it only for a number of nine digits or more. That is from reading the code: with 11 turns and ten times the time
  the checker still answered for one turn only.
* 1 hangs (claxon `predict_lpc_low_order` with an empty buffer). A check that follows a few turns cannot tell a hang from a long loop.

All 6 were answers for one or two turns. No turned comparison got a yes for any number of turns.

## What this does not show

* **The gate is not wired in.** Until `merge_gate.patch` is in, claims do not carry their conditions, and a contract from an older plugin
  is believed. The new plugin itself is safe without it.
* **57 of 90 real answers are missing**, and they are the big functions: decoders, matchers, table builders. The pass may be wrong
  there and this checker would not say so.
* **8 of the 33 yeses are for one or two turns.** The three real mistakes above show what that can miss. A hang can pass.
* **Kernels in machine code are out of reach.** This reads LLVM IR only. The assembly kernels have their own proofs.
* **Two translators of one contract do not check the contract.** `independent_smt.py` is now suspicious of undef and poison. If the
  plugin gets the program itself wrong, both still agree. `ir_refine.py` and Alive2 read the IR and would be the ones to notice.
* **The model has edges.** Pointers are numbers, `noalias` is ignored, floating point is an unknown function. Apart from the limits on
  turns, these should lead to false alarms or no answer, but I have only the 60 known rewrites and the 80 planted mistakes to show for it.
* **Train only.** I opened no blind or sealed file, so nothing here says how often the holes occur elsewhere.
* The table of nine holes is what D4 and I found by looking. There is no argument that it is complete.

## How to run it

    python3 -B tools/test_pare_soundness_wd.py                       everything
    python3 -B tools/pare_alive2/pipeline.py --mode full             the cases as a table
    python3 -B tools/pare_alive2/ir_refine.py before.ll after.ll     one rewrite, `--parts` for a real function
    bash tools/pare_alive2/build_alive2.sh                           Alive2, needed by one test
    python3 -B tools/pare_alive2/train_audit.py --help               the Train audit

On this machine each of them behind `pare_slot.py`.
