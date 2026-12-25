# Wave 4 Track 3: loops with an ordered recurrence, taken apart

Date: 2026-12-25. Branch `feat/w4-t3-fission`, based on `eacdb59`. Engine A of `libevis.so`, its prover and its planner.

## Verdict

**GO for 16-bit fixed-point filters. Built, proved, lowered and tried with the real drivers. NO-GO for floating point and for 32-bit integers, both measured.**

| | Result |
|---|---|
| `gsm_speech`, lowered by the pass, whole program | 787.4 us [766.3 834.2] to 406.9 us [400.1 433.2], **1.94x**, 24 starts |
| The same, compiled by the real `evis-cc` in a merged copy | 781.9 us [766.5 811.1] to 405.6 us [400.4 470.2], **1.93x**, 24 starts |
| Instructions of the whole program under Callgrind, `evis-cc` | 20.45 M to 4.72 M, **4.33x fewer** |
| `Short_term_synthesis_filtering` alone, n = 13 to 1024 | **2.46x to 2.53x** (2.53x at n = 40, 2.53x at 160) |
| A crate with two filters in Rust, `evis build` in the merged copy | 50.7 ms to 24.7 ms, **2.05x** (not timed alone on the machine) |
| Fourteen other filters in C and Rust that the planner takes | 1.13x to 3.28x from 13 turns on |

Read this before quoting the numbers:

- **It does nothing until somebody merges it.** No file of others is changed. The diff is at the end: two files of the plugin and one line of mine, five files of the planner.
- **One of these edits is a decision, in `arbiter.py`.** As it is, the arbiter turns all of these loops down: "an entry of 58 uops is too much for 16 turns". Its rule
  is made for cheap turns. Here one turn is 100 to 270 steps, so the entry is earned back within two or three.
- **One real program.** `gsm_speech` is from Val-Fresh v3, which is open now, so this is no blind result. I have not run Dev-84 or any blind split, and I do not
  know how many other real loops have this shape. The rest are loops that I wrote for the tests.

## Stage 3A: is it worth it?

### Why LLVM and the engines so far leave these loops alone

One sample of the GSM decoder (`i` from 7 down to 0, `rrp` the reflection coefficients, `v` the state):

```
s    = sat(s - round(rrp[i] * v[i]))        each s needs the one before it
v[i+1] = sat(v[i] + round(rrp[i] * s))      needs the s of this step
```

What depends on what:

```
v[0..7] (last sample) -> 8 products  at once            vpmulhrsw
x, 8 products         -> 8 subtractions, one after the other, saturating after each: the order is the result
8 partial sums        -> 8 products  at once            vpmulhrsw
v[0..7], 8 products   -> 8 additions at once            vpaddsw
                      -> v[1..8], and v[0] = the last sum
```

`v[i+1]` is written in the same step in which `v[i]` is read, and the next step reads `v[i-1]`. So inside of one sample all first products read only the state of the
sample before. That is the whole trick. 16 of the 32 operations, the expensive ones, are done in two instructions, and only eight cheap ones keep an order.

`vpmulhrsw` gives `(a * b + 16384) >> 15`, and the program wants that saturated. They differ for one pair of all 2^32: -32768 times -32768, where the register says -32768
and the program 32767. The GSM source tests for this pair, too.

By `llvm-mca` for Alder Lake, one sample: 301 instructions and 56 cycles as it was, bound by how much the processor can do at once. Taken apart: 25 instructions and 22 cycles, bound by the
chain. The clock says 59 and 24.

### By hand, before anything was built

i9-14900K, one P-core, nobody else on the machine (`evis_slot.py --exclusive --pin-cpu 4`), 31 runs, the two sides in turns. Nanoseconds per sample, median [fastest slowest]. The
version by hand was first compared with the loop as it is: 400,000 calls with extreme numbers, 325,945 of them through the vectors, 6,558,779 saturated samples, and 600,000 with buffers
that overlap. No difference.

| Loop | n | scalar | by hand | |
|---|---:|---:|---:|---:|
| GSM synthesis | 13 | 10.508 [10.474 13.683] | 4.269 [4.243 4.545] | 2.46x |
| | **40** | 10.584 [10.556 11.211] | 4.200 [4.168 4.244] | **2.52x** |
| | 120 | | | 2.52x |
| | **160** | 10.485 [10.464 10.741] | 4.171 [4.142 4.220] | **2.51x** |
| | 1024 | | | 2.51x |
| Direct form with 8 taps | 13 | 4.958 | 2.816 | 1.76x |
| | **40** | 4.969 [4.800 5.116] | 2.771 [2.736 2.853] | **1.79x** |
| | **160** | 4.935 [4.782 5.392] | 2.727 [2.708 2.849] | **1.81x** |
| | 1024 | | | 1.82x |

The bar was 1.25x at n = 160 and 0.98x at n = 40. **GO.** The whole program: 767.0 us [763.5 799.0] to 403.5 us [400.8 415.6], 1.90x.

`gsm_speech` calls the filter with 13, 14, 13 and 120 samples for each frame. So a quarter of all samples is in runs of 13 or 14, and a kernel that wants 16 or 32 turns loses that quarter.

### Floating point: NO-GO

The brief asks for products at once and sums in the order of the source. That is exact, and I measured it, with the same method:

| Loop, f32, 8 taps | n = 40 | n = 160 |
|---|---:|---:|
| Lattice | 0.46x | 0.46x |
| Direct form, newest value first | 1.00x | 0.99x |
| Direct form, newest value last | 1.08x | 1.10x |

The scalar loop does not wait for its products either, they are done long before the sums need them. What takes the time is the chain of sums, four cycles each, and that is what has to keep its
order. In a lattice every step needs the one before it, so taking it apart only adds the way into and out of the vectors. All of it is below 1.25x, so **the pass refuses floating point**, and
there is no proof with uninterpreted operations, because there is nothing to prove. A test makes sure that it refuses.

## Stage 3B: what is built

`evis_vec_fission.cpp` knows no program and no name. It executes one turn on symbols and gets a formula for every number that the turn leaves behind. Then:

1. **Lanes.** Which operation on which two numbers makes this one? It tries them out on numbers instead of looking at the instructions, so it does not matter how a program spells a rounded product
   or a saturated sum. Known are 22 operations, among them `vpmulhrsw`, `vpmullw`, `vpmulhw`, `vpmulld`, `vpaddsw`, `vpsubsw` and their unsigned forms, minimum, maximum and shifts.
2. **Schedule.** Packs of the same operation, and chains, in an order in which every number is there before it is needed. A chain does its links in the order of the source. If the links in between are
   needed later, as in a lattice, they stay in the lanes.
3. **State.** Cells that keep their address are in registers from turn to turn. Cells that LLVM has already put in registers are found too, also 16 bits in a wider register.
4. **In front.** First the number of turns alone, before anything is read. Then: are the buffers apart, where one of them is written and LLVM does not know it already? And is no
   coefficient -32768, where that matters? If one of them says no, the loop runs as it was. If the factor is no coefficient, the pair is mended in the vector instead.
5. Everything from outside goes through `freeze` (WD-01), and no operation of the pass promises anything (`nsw` and the like).

Taken: forward and backward, 4 to 16 taps and lattices of 4 to 10 stages (more than 8 take more than one vector), values wanted behind the loop, C and Rust, 16 and 32 bits.
Left alone, each with a reason in the survey: floating point, stores that only some turns do, volatile, loops with another way out, turns without a chain, buffers of two widths, `minsize`.

### What is proved

For every loop, by Bitwuzla and Z3, both `unsat`. The machine code is what LLVM makes of the turn, read back from the ELF file.

| Proof | What it says | GSM synthesis | GSM analysis | 8 taps |
|---|---|---:|---:|---:|
| turn | One turn of the Layer 1 contract leaves what the lanes say, in every byte, and the loop has that many turns | 12 questions, 1.7 s | 8, 0.2 s | 8, 2.1 s |
| hazard | No lane needs what another lane of the same vector makes, and chains keep their order | 5 | 7 | 3 |
| block | The machine code of the turn does the same for all data, and touches no other byte | 13, 2.1 s | 14, 0.4 s | 9, 1.2 s |
| entrance | If the test in front lets a run in: number of turns, buffers apart, no coefficient -32768 | 22, 1.5 s | 12, 0.6 s | 22, 0.8 s |
| frozen | Everything from outside is frozen, nothing is promised (this one reads the code, no solver) | yes | yes | yes |
| corner | `vpmulhrsw` for all pairs but one, that pair, and the mended form, in all eight lanes | 33, about 9 s | the same | the same |

All 15 loops of the test file are proved as well, 13 in C and 2 in Rust, among them 16 taps and a lattice of 10 stages. The last
run asked both solvers for everything, with nothing remembered: 1 to 6 seconds for each loop, and 39 for `ar_back`. On this processor, all 2^32 pairs were tried too: exactly one is different.

Eight products one after the other are too much for any solver. So the terms are cut: a subterm that has the values of a lane on some random numbers is claimed to be that lane, and stands for a new symbol
from there on. The random numbers only say what to claim, both solvers prove every claim, and the rest follows by induction over the size of the terms. A claim that fails is taken out, and then there may be no proof.

**Not proved, only tested:** that LLVM compiles the turn in its place as it did alone, and the branches around it. LLVM's alias analysis is believed where the test in front does not ask about two buffers.

### Mistakes that have to be found

`Mutants` in the test file. For the first eight, Bitwuzla and Z3 both answer `sat`:

| Mistake | |
|---|---|
| The coefficients are not asked about -32768 | both find the pair |
| The test in front forgets a coefficient | both `sat` |
| The program cuts off, the machine rounds. Also a bias of 0, 0x3FFF, 0x4001 instead of 0x4000 | both `sat` |
| The last two links of the chain in the other order | both `sat`, saturating sums do not commute |
| The sums of the new state in front of the chain that they need (RAW between lanes) | both `sat` |
| The chain as one vector | both `sat` |
| The test in front does not ask whether input and state overlap | both `sat` |
| One turn too many | both `sat` |
| A number without `freeze` | refused by `frozen`, and both find two different numbers |
| The contract of another loop, or one wrong operation (three were tried) | no proof |

### What runs

- 15 loops, 200,000 calls each, with extreme numbers, every length from 0 to 60, buffers that overlap in every way for those that allow it. Every kernel is entered from the first turn on for this. **No difference.**
- The lowered GSM filters: 400,000 calls, 6,039 of them with -32768 on both sides, no difference. `gsm_speech` has the checksum `0ecab2fdd90d0d13` in all builds.
- ASan and UBSan, in `opt`: nothing found, and the same code and survey as the release build, byte for byte.
- `-Wall -Wextra -Werror`: no warning.
- One build with sanitizers stopped with an internal error of GCC. The same file built twice after that without a change. This machine has a core that makes such mistakes.

## The clock, for the code that the pass makes

As above: exclusive, CPU 4, 31 runs in turns. "Model" is what the planner expects.

| Loop | n | scalar | pass | |
|---|---:|---:|---:|---:|
| `Short_term_synthesis_filtering` | 13 | 10.717 [10.503 11.144] | 4.362 [4.210 5.244] | 2.46x |
|  | 40 | 10.652 [10.570 11.182] | 4.218 [4.158 4.480] | 2.53x |
|  | 160 | 10.526 [10.467 11.517] | 4.168 [4.122 4.564] | 2.53x |
|  | 1024 | 10.469 [10.440 12.923] | 4.156 [4.125 4.440] | 2.52x |
| 8 taps, the loop of Stage 3A | 13 | 4.973 [4.866 5.237] | 2.904 [2.884 3.142] | 1.71x |
|  | 40 | 4.948 [4.818 5.353] | 2.844 [2.823 2.983] | 1.74x |
|  | 160 | 4.984 [4.777 5.657] | 2.777 [2.745 2.975] | 1.79x |
|  | 1024 | 4.921 [4.710 5.029] | 2.776 [2.740 2.827] | 1.77x |

The loops of the tests, median nanoseconds per sample at n = 160, and how many times as fast at each length:

| Loop | scalar | pass | n = 4 | 13 | 40 | 160 | model |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lattice`: lattice of 8 stages, C | 11.762 | 4.155 | 2.65x | 2.78x | 2.81x | 2.83x | 2.72x |
| `analysis`: the encoder's lattice, C | 7.044 | 4.753 | 1.28x | 1.40x | 1.46x | 1.48x | 2.27x |
| `ar`: 8 taps, C | 5.255 | 2.798 | 1.82x | 1.82x | 1.85x | 1.88x | 1.81x |
| `ar_apart`: the same with `restrict` | 4.864 | 2.836 | 1.92x | 1.70x | 1.70x | 1.72x | 1.56x |
| `ar_some`: the same, `restrict` on the input alone | 5.243 | 2.796 | 1.79x | 1.83x | 1.84x | 1.88x | 1.81x |
| `ar_oldest`: oldest value first, product cut off | 7.490 | 3.485 | 1.00x | 2.10x | 2.11x | 2.15x | 1.28x |
| `fir`: FIR, sum saturates after each step | 4.732 | 1.443 | 1.94x | 2.64x | 3.03x | 3.28x | 3.52x |
| `ar_back`: 8 taps, backwards | 4.919 | 2.824 | 1.91x | 1.70x | 1.72x | 1.74x | 1.81x |
| `ar6`: 6 taps | 4.587 | 2.527 | 1.25x | 1.61x | 1.75x | 1.82x | 1.58x |
| `ar16`: 16 taps | 7.684 | 4.495 | 1.95x | 1.76x | 1.71x | 1.71x | 2.35x |
| `lattice10`: lattice of 10 stages | 8.258 | 4.692 | 1.86x | 1.82x | 1.76x | 1.76x | 2.93x |
| `ar_local`: 8 taps, state in local variables | 3.219 | 2.836 | 1.53x | 1.26x | 1.19x | 1.13x | 1.78x |
| `rs_ar8`: 8 taps, Rust | 8.436 | 2.839 | 2.53x | 2.79x | 2.88x | 2.97x | 1.54x |
| `rs_lattice`: lattice of 8 stages, Rust | 11.953 | 4.289 | 2.69x | 2.76x | 2.80x | 2.79x | 1.96x |
| `ar32`: 4 taps of 32 bits, forced | 3.575 | 6.203 | 0.55x | 0.57x | 0.58x | 0.58x | 0.54x |

What it shows:

- No planned loop is slower at any of these lengths, also not at 4 turns, where the entry has to pay for itself at once. `ar_oldest` is planned from 6 turns on, so nothing changes at 4.
- **32 bits: NO-GO, on one loop.** `vpmulld` takes ten cycles, and AVX2 has no saturating sum for 32 bits. Forced, `ar32` runs at 0.55x to 0.58x. The model expects 0.54x and the planner turns it down.
- The model is a rough one. It is close for eight of the fifteen, expects too little of `ar_oldest` and of Rust, and too much of `analysis`, `ar16`, `lattice10` and `ar_local`, which gain
  1.48x, 1.71x, 1.76x and 1.13x at n = 160 instead of 1.8x to 2.9x. It has not taken a loop that got slower, and has not refused one that would have gained.
- A clock probe in the timing script printed a number that cannot be, so I give no clock speed for this run. The scalar times agree with those of Stage 3A to within 2%.

## Merge

The diff below is what I ran in a copy: 15 loops through the tests, `gsm_speech` with `evis-cc`, a crate with `evis build`. `evis_plugin.cpp`, `evis_plan.cpp`, `plan_schema.py` and `types.py` need nothing: an entry is a `vec_lanes` with the parameter `fission`.

What to know:

1. **`arbiter.py` is the decision.** `least_turns` takes the minimum of the planner for these loops, 4 turns or more, and `heavy_entry` allows an entry that costs less than one turn as before. Without
   it nothing is lowered. If you would rather not touch the arbiter, let the planner say 32 turns: then `gsm_speech` keeps a quarter of its samples as they were.
2. New files in `tools/pare_opt_x86_ext` make the remembered proofs of that package stale once.
3. `EVIS_FISSION=0` switches the family off.
4. This branch builds as it is, and then `libevis.so` has the pass without a way in. `evis_vec_fission.cpp` includes its own header only after the merge, because `build_evis.sh` refuses
   headers that it does not list. The diff does both.
5. `tools/test_evis_w4_fission.py` builds a copy of the plugin with the C++ part of the diff as long as `evis_vec.cpp` does not include the header. After the merge it takes the normal one.
6. Suites that were here before, with and without the diff: `test_evis_arbiter_cli.py` 69 of 69 both times. `test_evis_c5b_fixes.py` 31 of 33 both times. The two that fail,
   `test_every_planner_has_a_name_here` (`bitbufs` is missing) and `test_adapters_count_the_bytes`, are about the sequence engine and not about this pass. I ran no other old suite.

```diff
--- a/llvm-plugin/build_evis.sh
+++ b/llvm-plugin/build_evis.sh
@@ -87,2 +87,3 @@
 [ ! -f "$HERE/evis/evis_vec_kernels.inc" ] || H_VEC+=(evis/evis_vec_kernels.inc)
+H_VEC+=(evis/evis_vec_fission.h)
 H_SEQ=("${H_COMMON[@]}" evis/evis_seq.h evis/evis_seq_byterun.h evis/evis_seq_kernels.inc)
--- a/llvm-plugin/evis/evis_vec.cpp
+++ b/llvm-plugin/evis/evis_vec.cpp
@@ -9,2 +9,3 @@
 // with "walker" to evis_vec_walker.cpp. Any other "vec_lanes" and "vec_copy" is for evis_vec_symbolic.cpp.
+#include "evis_vec_fission.h"
 #include "evis_vec_ir.h"
@@ -48,3 +49,3 @@
 
-struct PreparedSymbolic { // one of the five
+struct PreparedSymbolic { // one of the six
   std::shared_ptr<detail::PreparedLanes> Lanes;
@@ -54,2 +55,3 @@
   std::shared_ptr<detail::PreparedWalker> Walker;
+  std::shared_ptr<detail::PreparedFission> Fission;
 };
@@ -57,10 +59,10 @@
 namespace {
-enum class Family : uint8_t { Lanes, Reduce, ColdExit, DynOut, Walker, Unclear };
+enum class Family : uint8_t { Lanes, Reduce, ColdExit, DynOut, Walker, Fission, Unclear };
 // Each parameter names one file. An entry with two of them is for nobody.
 Family familyOf(const LoweringEntry &E) {
-  const bool Reduce = E.has("reductions"), ColdExit = E.has("cold"), DynOut = E.has("dynout"), Walker = E.has("walker");
-  const int Named = Reduce + ColdExit + DynOut + Walker;
+  const bool Reduce = E.has("reductions"), ColdExit = E.has("cold"), DynOut = E.has("dynout"), Walker = E.has("walker"), Fission = E.has("fission");
+  const int Named = Reduce + ColdExit + DynOut + Walker + Fission;
   if (Named > 1 || (Named && E.Kind != "vec_lanes"))
     return Family::Unclear;
-  return Reduce ? Family::Reduce : ColdExit ? Family::ColdExit : DynOut ? Family::DynOut : Walker ? Family::Walker : Family::Lanes;
+  return Reduce ? Family::Reduce : ColdExit ? Family::ColdExit : DynOut ? Family::DynOut : Walker ? Family::Walker : Fission ? Family::Fission : Family::Lanes;
 }
@@ -78,2 +80,3 @@
   case Family::Walker: Done = bool(R.Walker = detail::prepareWalker(S, E)); break;
+  case Family::Fission: Done = bool(R.Fission = detail::prepareFission(S, E)); break;
   case Family::Unclear: S.fail(kUnclear); break;
@@ -90,2 +93,3 @@
   case Family::Walker: return detail::lowerWalker(S, E, Known ? Known->Walker.get() : nullptr);
+  case Family::Fission: return detail::lowerFission(S, E, Known ? Known->Fission.get() : nullptr);
   case Family::Unclear: break;
@@ -104,2 +108,3 @@
     detail::surveyWalker(M, FAM, FP, Hook, OutDir);
+    detail::surveyFission(M, FAM, FP, Hook, OutDir);
   }
@@ -116,2 +121,3 @@
     detail::surveyWalkerFunction(F, FAM, FP, Hook, OutDir);
+    detail::surveyFissionFunction(F, FAM, FP, Hook, OutDir);
   }
--- a/llvm-plugin/evis/evis_vec_fission.cpp
+++ b/llvm-plugin/evis/evis_vec_fission.cpp
@@ -21,2 +21,3 @@
 // know. The merge does both: docs/w4_fission_report.md.
+#include "evis_vec_fission.h"
 #include "evis_vec_ir.h"
--- a/tools/pare_opt_x86_ext/proofs.py
+++ b/tools/pare_opt_x86_ext/proofs.py
@@ -66,3 +66,3 @@
 # These choose what to ask, or measure and test what came out. No proof goes through them, and nothing that proves imports them: there is a test for that.
-APART = frozenset(("__init__", "bench_ext", "crate_tests", "micro", "coldexit_planner", "dynout_planner", "reduce_planner", "strided_planner", "walker_planner"))
+APART = frozenset(("__init__", "bench_ext", "crate_tests", "micro", "coldexit_planner", "dynout_planner", "fission_planner", "reduce_planner", "strided_planner", "walker_planner"))
 # Every other file of this package has a say in what is proved, whichever of them a proof goes through, and a new one has it from its first day on.
--- a/tools/evis_opt/adapters.py
+++ b/tools/evis_opt/adapters.py
@@ -442,2 +442,7 @@
 
+def from_fission(made, loops=NOTHING):
+    """A turn that is taken apart: what its lanes can do at once, and a chain that keeps its order"""
+    return _ready(made, "evis_vec", "lanes", ("lanes", "turn_sha256", "min", "fission"), loops)
+
+
 def from_parsers(path, loops=NOTHING):
--- a/tools/evis_opt/vec.py
+++ b/tools/evis_opt/vec.py
@@ -602,6 +602,7 @@
       EVIS_WALKER           (1)  0 leaves all of them out. Without a folder <survey>/vec/walker, which only a plugin with that pass writes, there are none anyway"""
-    if not _context.switch("EVIS_WALKER", True) or not (survey and _context.files(survey / "vec/walker")):
-        return others
-    taken = {(c.function, c.plan_hook, c.header_block) for c in others if c.plan_kind == "vec_lanes" and not arbiter.blind(c)}
-    return [*others, *surveyed_by(ctx, survey, "walker", "pare_opt_x86_ext.walker_planner", workers, taken=taken)]
+    for family, name in (("walker", "EVIS_WALKER"), ("fission", "EVIS_FISSION")):
+        if _context.switch(name, True) and survey and _context.files(survey / "vec" / family):
+            taken = {(c.function, c.plan_hook, c.header_block) for c in others if c.plan_kind == "vec_lanes" and not arbiter.blind(c)}
+            others = [*others, *surveyed_by(ctx, survey, family, f"pare_opt_x86_ext.{family}_planner", workers, taken=taken)]
+    return others
 
@@ -611,2 +612,4 @@
     blocks for the turn that is enough, as long as the contract does not break the rules about undef."""
+    if family == "fission":
+        return bool((turn or {}).get("samples")) and not ctx.refused(*at)
     if family != "walker":
--- a/tools/evis_opt/arbiter.py
+++ b/tools/evis_opt/arbiter.py
@@ -71,2 +71,7 @@
 
+def least_turns(c):
+    """`needed_turns`. For a loop that is taken apart the number of its planner: a turn as before is worth more than the whole entry, and runs of a dozen turns are what such loops get"""
+    return max(c.cost.min_turns, 2 * c.cost.breakeven) if "fission" in c.params else needed_turns(c.cost)
+
+
 def inline_bytes(cost):
@@ -151,2 +156,4 @@
     counts the loops of the function itself (4 lanes: an entry of 19 uops for 16 turns)."""
+    if "fission" in c.params:  # not for a handful of cheap turns: one of these is 100 to 250 uops
+        return max(HEAVY_ENTRY, c.cost.scalar_uops_per_turn)
     return SHORT_EXIT if "reductions" in c.params and not c.cost.outlined else HEAVY_ENTRY
@@ -236,3 +243,3 @@
     else:
-        turns, why = needed_turns(cost), []
+        turns, why = least_turns(c), []
         if loop.max_turns is not None and loop.max_turns < turns:
@@ -322,3 +329,3 @@
         c = self.all[i]
-        turns = (c.cost.min_turns if c.plan_kind == "seq_bitbuf_refill" else needed_turns(c.cost)) if i in self.gates else None
+        turns = (c.cost.min_turns if c.plan_kind == "seq_bitbuf_refill" else least_turns(c)) if i in self.gates else None
         self.said[i] = ArbiterDecision(c, verdict, reason, self.gates.get(i, ()), self.score.get(i), turns, None if winner is None else self.all[winner].label)
@@ -557,3 +564,3 @@
         else:
-            family = next((name for key, name in (("reductions", "reduction"), ("walker", "walker"), ("cold", "coldexit"), ("dynout", "dynout"))
+            family = next((name for key, name in (("reductions", "reduction"), ("walker", "walker"), ("fission", "fission"), ("cold", "coldexit"), ("dynout", "dynout"))
                            if key in c.params), "strided" if "instructions" in c.evidence else "ordinary")
--- a/tools/evis_opt/_context.py
+++ b/tools/evis_opt/_context.py
@@ -326,3 +326,3 @@
 # So are these, though it does not show from their folder: that one is also read for answers without a cost. The names are those that `remembered` is given.
-KEEPS_COSTS = {"evis-opt-coldexit", "evis-opt-dynout", "evis-opt-walker", "evis-opt-varint"}
+KEEPS_COSTS = {"evis-opt-coldexit", "evis-opt-dynout", "evis-opt-walker", "evis-opt-fission", "evis-opt-varint"}
 
@@ -392,3 +392,3 @@
 
-_SUBFAMILIES = frozenset(("coldexit", "dynout", "walker"))
+_SUBFAMILIES = frozenset(("coldexit", "dynout", "walker", "fission"))
 # Shared infrastructure every planner depends on (without walking `_context.py`'s cross-family `native()`/`_built()` imports).
@@ -410,3 +410,3 @@
         ("evis_opt/vec.py", "pare_opt_x86_ext/planner.py", "pare_opt_x86_ext/strided_planner.py"),
-        ("pare_opt_pixel/planner.py", "pare_clang/apart_guard.py", "pare_opt_x86_ext/coldexit_planner.py", "pare_opt_x86_ext/dynout_planner.py", "pare_opt_x86_ext/walker_planner.py", "pare_opt_x86_ext/reduce_planner.py"),
+        ("pare_opt_pixel/planner.py", "pare_clang/apart_guard.py", "pare_opt_x86_ext/coldexit_planner.py", "pare_opt_x86_ext/dynout_planner.py", "pare_opt_x86_ext/walker_planner.py", "pare_opt_x86_ext/fission_planner.py", "pare_opt_x86_ext/reduce_planner.py"),
     ),
@@ -431,2 +431,7 @@
         (),
+    ),
+    "fission": (
+        ("evis_opt/_context.py", "evis_opt/vec.py"),
+        ("pare_opt_x86_ext/fission_planner.py",),
+        (),
     ),
```

## Open

- **`ar_back` is close to the limit.** The proof of its test in front takes 36 s of the 45 s that a proof gets, because the areas of a loop that runs backwards make hard sums for the
  solvers. On a busy machine it may not be done in time. Then the loop is not planned, and nothing wrong happens.
- `EVIS_NO_PROOF_CACHE=1` does not cover the finished proofs under `target/pare-opt-x86-ext`. Whoever wants to see them all again has to call the solvers past `proofs.remembered`.
- Dev-84 and the blind splits have not been run.
- A filter is only seen if LLVM unrolls its inner loop. It does that for a lattice of 10 stages and not for one of 12, and then the outer loop is not looked at.
- The model could be better, see above. The arbiter wants 1.5x, so `analysis` and `ar_local` are only taken because the model expects more than they give. Both still gain.
- A loop that has been taken apart waits for its chain. Eight saturating sums are eight cycles, and nothing exact gets below that.
