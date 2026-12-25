# W1: four upgrades of Engine A in C++

- Branch `feat/w1-engine-a-cpp`, based on `1ff9490`, worktree `/home/micah/work/pare-ood/wt-w1-engine-a-cpp`.
- Files changed: `evis_vec_symbolic.cpp`, `evis_vec_lower.cpp`, `evis_vec_walker.cpp`, `evis_vec_coldexit.cpp`, `evis_vec_dynout.cpp`, `evis_vec_reduce.cpp`, `evis_vec_pixel.cpp` (all in `llvm-plugin/evis/`), the new tests `tools/test_evis_vec_strided_speculative.py` and `tools/test_evis_vec_split_streams.py`, and this report. Nothing else.
- No proof obligation and no cost threshold was changed.

## What you need to know first

1. **Upgrade 3 has no effect in real plans yet.** The plugin splits the streams and both solvers prove the result, but the planner refuses every split loop: "a turn uses more bytes than the plugin says". `Areas.place` in `tools/pare_opt_x86_ext/planner.py` takes the first stream with the same root and step and does not look at the offset. That file is not mine, so it is unchanged. The change it needs is below.
2. **None of the named real programs was measured** (`fst_build`, `jpeg_decoder`, `ruzstd`, `libflate`, `cgmath_scene`, `fft_filter`, `fft_spectrum`, `oniguruma_logs`). The harness that builds them is in `tools/pare_bench`, which is off limits, and the source of `fft_filter` is in the blind Val-Fresh set, which I did not open. All results are for test loops of the same shape.

### The change that `planner.py` needs

```diff
     def place(self, addr):
         b, tidy, at = self.b, self.c.tidy, self.said.at
+        near = None
         for k, s in enumerate(self.t.streams):
             d = tidy(b.sub(addr, b.add(at(s["root"]), b.scale(self.said.k, s["stride"]))))
             if d.op == "const":
-                return "stream", k, turns.signed(d.val, 64)
+                off = turns.signed(d.val, 64)
+                if s["lo"] <= off < s["hi"]:
+                    return "stream", k, off
+                near = near or ("stream", k, off)
+        if near:
+            return near
```

An address in no part still gets the old answer, so the old refusals keep their text. The tests use the same logic (class `Parts` in `test_evis_vec_split_streams.py`), passed in through `turn_of`. `Proved.test_the_planner_as_it_is` accepts the refusal of today and the proof after the change.

I ran the diff in memory, with proof folders of its own, and `planner.py` on disk is unchanged. With it the planner proves all 8 split loops, and these stay green: `test_evis_vec_strided.py`, `test_evis_vec_plugin.py`, `test_evis_vec_fmuladd.py`, and the classes of the two new tests that use the planner. The other planner suites were not run with it.

## 1. Constant pointers are numbers

`detail::constantAddress` in `evis_vec_symbolic.cpp` stands where each of the six files had its null check. It gives a number for null, for `inttoptr (i64 N to ptr)`, and for a constant distance to either, through `ConstantFoldCastOperand(Instruction::PtrToInt, ...)` with `DL.getIntPtrType`.

It gives nothing for globals and for other address spaces, and it needs integral pointers of 64 bits.

Tested: `vec`, `walker`, `reduce`, `coldexit` and `dynout` all put the slice at address 8 with no symbol left for it, and a loop at address 8 is proved against its contract. `pixel` uses the same function; a pixel loop whose source is itself a constant address was refused before and still is.

## 2. Records with an early exit

In speculative mode `gather()` now loads one element per turn, with `vmovd` or `vmovq` in assembly, if the element has 4 or 8 bytes, fits into a step, and the step is positive. The page guard counts these bytes like any others.

| Loop | Record | Steps before | uops with a block | Planner |
|---|---|---|---|---|
| `rays` (f64 sphere, 40 bytes) | 40 | 33 | 14.69 | taken, 2.2x |
| `rays4` (f32) | 20 | 33 | 13.0 | taken, 2.5x |
| `mixed` (f32 and f64) | 40 | 21 | | not cheaper |
| `last` (u64) | 24 | 7 | | not cheaper |

- 12 blocks (4 loops with 4, 8 and 16 lanes): 420 queries, all `unsat` in Bitwuzla and Z3. This includes `block`, `entrance`, `order` and `page`.
- 7,392 runs with the last record at the end of a page and `PROT_NONE` behind it, while `n` promises up to 500 more: no fault, same results.
- Refused, with the reason checked: records too far apart for the page rule, overlapping writes, backward steps, writes into what is read, elements of 2 bytes, and a block whose lowest byte is read only after the test.

What stays refused:

- Integer formulas that the plugin splits into bytes (nested sums, xors or shifts). They ask for loads of 1 byte.
- Loops that test the first and last field of a record and read one in between only after the test. The plugin builds a block, but `planner.Check.readable` refuses it. If the loop in `cgmath_scene` has this shape, it stays locked.

## 3. Parts of one array

`Summary::separate` finds the largest number of turns `M` from constant bounds and checks that number in the program's own arithmetic. It then cuts the accesses with the same root and step where the gap is at least `|step| * (M - 1)`. It acts only if the group does not work as one stream, so other loops keep their turn text. Parts that are only read stay together. The check at run time that streams are apart is unchanged.

| Loop | Steps before | uops with a block | Ratio | Planner, with the change above |
|---|---|---|---|---|
| `fly5` (butterfly, records of 20 bytes) | 20 | 12.88 | 1.55x | taken |
| `until` (f64 halves, early exit) | 21 | 4.0 | 5.25x | taken |
| `until4` (f32 halves, early exit) | 21 | 2.0 | 10.50x | taken |
| `fly32`, `edge`, `down`, `four`, `fly_f64` | | | | left to LLVM, which vectorizes them itself |

- LLVM already handles the plain butterflies. The gain is in records with gaps and in loops with an early exit.
- All 8 loops go from contract to plan with 293 queries, all `unsat` in both solvers. All 29 blocks are proved.
- Spoiled versions are caught: a wrong sum, more turns than there are, and halves that are nearer give `sat` in both solvers. A pointer to the wrong half is rejected.
- 6,124 runs between two `PROT_NONE` pages, with the early exit at every turn: the same bytes as LLVM alone.
- Still one stream, and refused as before: 130 turns at distance 128, halves that overlap, and a number of turns that is not constant. The last includes `n.min(128)`, so a butterfly with a variable length gains nothing.

## 4. Short loops and `vzeroupper`

In `evis_vec_lower.cpp` a new block, `evis.short`, asks one subtraction and one comparison per loop bound before anything else. If there are too few turns, the program goes straight to the scalar loop. `vzeroupper` now stands in `evis.end`, and on the edges that leave the vector code early.

Checked on the machine code of all 37 walker loops with 8, 16 and 32 lanes:

- The way of a loop that is too short has no `vzeroupper` and no `ymm` register.
- No call or return is reached with full upper halves.
- 0 to 64 turns give the same results as LLVM alone. With fewer turns than lanes, no block that prepares vectors runs.

Extra instructions per call compared with LLVM alone, for 3 turns (callgrind, 8 lanes):

| Loop | Before | Now |
|---|---|---|
| `checked_sum` | 44 | 18 |
| `keep8` | 23 | 15 |
| `zeros` | 16 | 10 |
| `until_zero` | 8 | 3 |
| `swapped` | 8 | 3 |

With 200 turns the counts differ from before by at most 4 instructions. These are counts, not times.

Details that differ from the brief:

- If the fast loop can be entered again, `vzeroupper` in `evis.end` would force constants to be reloaded each time. When there is an untouched copy of the loop, it stands on the edges that leave the loop for good. Without such a copy it is left to LLVM.
- A loop inside another loop without calls is left to LLVM as well.
- `lower()` in `evis_vec_symbolic.cpp` has its own entry code and did not get this upgrade, since the brief names only `evis_vec_lower.cpp`.

## Checks

Release and ASan+UBSan builds: 0 warnings with `-Wall -Wextra -Werror`, and both export only `llvmGetPassPluginInfo`.

| Check | Result |
|---|---|
| `test_evis_vec_strided_speculative.py` (new) | 19 of 19 |
| `test_evis_vec_split_streams.py` (new) | 24 of 24 |
| `test_evis_cpp_fuzz_hardening.py`, Release and ASan+UBSan | 54 of 54 |
| `test_evis_vec_plugin.py` | 29 of 29 |
| `test_evis_vec_walker.py` | 35 of 35 |
| `test_evis_vec_coldexit.py` | 76 of 76 |
| `test_evis_vec_fmuladd.py` | 14 of 14 |
| `test_pare_opt_pixel.py` | 19 of 19 |
| `test_evis_plugin_core.py` | 64 of 64 |
| `llvm-stress` seeds 1 to 50, Release and ASan+UBSan, `O3` and `raw` | 200 of 200 runs |
| also: `test_evis_vec_strided.py`, `test_evis_vec_reduce.py`, `test_evis_vec_dynout.py` | 39 of 39, 23 of 23, 67 of 67 |

The new tests also put their loops through the sanitizer build of the plugin: 90 loops rewritten, the same code as from Release.

Not run: Dev-84, any blind set, and timings. The digest of the vector engine is new, so existing plans have to be made again.
