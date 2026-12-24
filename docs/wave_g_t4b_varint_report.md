# Wave G, Track 4b: numbers with a variable length in the sequence engine

Loops that read numbers of one to ten bytes, where the highest bit of a byte says that another one follows, can now take up to 16 numbers at a time.
The code finds these loops, proves them from the contract down to the machine code, and lowers them. It is not wired into `libevis.so` yet. That is
WG-G.1, and the steps are at the end.

| | |
|---|---|
| Kind | `seq_varint_decode`, engine `seq` |
| Forms | a loop over bytes in a loop over numbers, and one loop with the bytes written out |
| What happens to a number | stored (32 or 64 bits), added or xored to a sum (32 or 64 bits) |
| Test loops proved, lowered and run | 16 of 16. 10 loops that look alike and do something else (20 with both widths) stay as they were |
| Solvers | Bitwuzla and Z3 both say `unsat` to all 8345 questions about the kernels, for all 256 masks and all 4 kernels |
| Speed on long streams of 1 to 4 byte numbers | 2.9 to 4.0 times as fast per loop on average, 1.26 times for the worst pair of a loop and a stream |
| Not measured | any real crate or workload. I was not to touch those, so whether a hot loop in the corpus qualifies is open |

**The limit that matters most:** after the first number of five or more bytes, the rest of that call runs in the old loop. The request asks for that,
and it is safe, but a stream with a few long numbers in it gains nothing (0.98 to 1.07x).

## What a loop has to do

`evis_seq_varint.cpp` does not match a pattern. It executes one turn of the loop for a number of 1, 2, 3 and 4 bytes. The continuation bits are fixed and
the seven other bits of each byte are symbols. The loop qualifies if

- the bytes are read one after the other, and each only after the one before said that it follows,
- what is stored, added or xored is the sum of `(b_t & 0x7f) << 7t`, whichever way the program writes that,
- all other values that go from turn to turn move with the bytes or with the numbers,
- nothing but tests on counters can end the loop at such a number. They may be joined (`&&`), or behind a `min` like that of `iter().take(5)`.

What the loop does with longer numbers, with an overflow and with a number that is cut off is never looked at, because the loop still does that itself.

If one turn is understood and something else does not fit, the survey has the loop with the reason, and the planner prints it. Common loops that are refused:
signed numbers (zigzag), differences that are summed up, a stop at zero, a `Vec::push` that may allocate, a decoder that is a call and was not inlined. Of
these only the stop at zero is in the survey. In the others the turn itself is not understood, and they are left out without a word.

## What runs instead

The loop stays. In front of it goes a length test: 2 instructions for a sum, 7 for a store, since that has two lengths. With 16 bytes to read, more if
the loop's own tests want more, and 16 places left the kernel is called. It does as many numbers as it can, and the loop goes on from there with moved counters.

The kernel is a function of its own (weak, hidden, in a COMDAT, aligned to 64 bytes, `preserve_most`), written as assembler text in the module, so what the
assembler makes of the text for the proof is what is in the program. A test compares the two. Each has 544 to 608 bytes of code and 4656 bytes of tables.
For each load of 16 bytes:

1. Sixteen numbers of one byte are widened and written at once.
2. Four numbers of two, of three or of four bytes are taken without a look into the table.
3. Everything else goes through `VARINT_LUT[256]`: how many numbers, how many bytes, where each byte goes. Then the shifts of the request.

## Differences from the request

1. **`in_end - in >= 16` does not prove that 16 bytes can be read.** The counter of the program may be larger than the memory if the loop always stops earlier,
   and loops over raw pointers have no length at all. So the kernel also asks that the 16 bytes are in the page of the next byte, which the loop surely
   reads. Near the end of a page it takes one number byte by byte. Both are proved, and the test with closed pages covers them.
2. **Exact writes.** The table for stores has the last two numbers twice, so two overlapping stores write 2, 3 or 4 numbers and nothing behind them.
3. **Short ways for equal numbers** (1 and 2 above). With the table alone, streams of only 2, 3 or 4 byte numbers ran at 0.52 to 1.5 times the old speed,
   because every table entry has to wait for the one before. Now the worst of them is 2.0 times as fast.
4. **Four kernels**: `decode_u32`, `decode_u64`, `sum_add`, `sum_xor`. The names end in 16 digits of the SHA-256 of the text.
5. **The front costs more than 2 instructions for stores**: two limits, and one push and pop to align the stack. `short_exit_uops` is 9 for stores and 3 for
   sums. The blueprint wants 2. The gates of today (12, and 10 in a nested loop) let both pass.
6. **Overlap.** If LLVM cannot tell that input and output are apart, that is tested behind the length test. If they are too close, the kernel is told
   that there are no places left, and takes nothing. For raw pointers without a length, each number needs four bytes of input free of the output.
7. A plan entry has the SHA-256 of the kernel text. The plugin derives everything else again and skips an entry that does not fit.

## The proofs

| | What is proved | Questions |
|---|---|---|
| V0, contract | One turn of the layer 1 contract, with the loop inside if there is one, takes a number of k = 1..4 bytes: it reads these k bytes and no other, moves by k, stores or sums exactly the number, and does nothing else. The flags that LLVM puts on operations (`nuw`, `inbounds`, ..) are thrown away first | 45 to 1431 per loop |
| V1, kernel | For each of the 256 masks and all other bits of 16 bytes: it goes on by the numbers and bytes of the first complete numbers, writes exactly `count` of them, or if there is none stops with nothing changed. It reads nothing outside of the 16 bytes, and those only within the page | 1784, 1784, 2756, 1784 |
| V1, frame | The way in and out, the registers that `preserve_most` keeps, the 16 single bytes, the edge of a page | 46, 46, 70, 47 |
| V2, bound | The one limit that the plugin computes is never larger than what any of the loop's tests allows, for 6 kinds of tests, 3 kinds of `min`, and 5 steps to join two tests, at 32 and 64 bits | 28 |
| Mutants | `VARINT_LUT[0x05]` with one more in the bytes, the count or a shuffle index: `sat` in both, for all 4 kernels. Also 7 changes of the code of each store kernel, and a store of 4 lanes for 3 numbers | 12, 14, 1 |
| WD-01 | `noundef_gate.judge` on the contract of each loop and the loop inside. Only values that the kernel reads once, or that are frozen in front, may be undef | all 16 loops |

Every question went to both solvers, and both had to agree. What the instructions mean comes from the shared `x86sem.py`. 143 instructions of the kernels
were compared with this processor (28890 runs, no difference), and 46 lines agree with x86-model, which also refuses a wrong claim for each.

**Not proved, only tested:**

- that LLVM passes arguments and results and keeps registers as `preserve_most` says,
- the code that `lowerVarint` puts around the call: it emits the terms that V2 is about, but nobody checks the emitted IR against them,
- that the five steps of V2 add up to the bound for many tests. Each step is proved, putting them together is an argument by hand,
- that input and output are apart, where LLVM's alias analysis says so.

## Speed

ns for a number, before and after. Streams of 200,000 numbers, so long that the processor cannot learn them. Best of 7 rounds, i9-14900K, other jobs
running. "Before" is the same loop from `rustc -O3 -C target-cpu=x86-64-v3`.

| Loop | 1 byte | 2 bytes | 3 bytes | 4 bytes | 1 to 2 | 1 to 4 | 90% 1 byte | 1 in 51 has 5 |
|---|---|---|---|---|---|---|---|---|
| nested, store u32 | 0.50 / 0.06 | 0.83 / 0.28 | 1.24 / 0.30 | 1.60 / 0.30 | 2.82 / 0.79 | 4.31 / 1.20 | 1.01 / 0.65 | 4.58 / 4.70 |
| nested, store u64 | 0.48 / 0.14 | 0.83 / 0.28 | 1.22 / 0.30 | 1.66 / 0.30 | 2.93 / 0.81 | 4.36 / 1.15 | 1.03 / 0.65 | 4.58 / 4.67 |
| nested, raw pointers u32 | 0.39 / 0.06 | 0.61 / 0.27 | 0.89 / 0.30 | 1.13 / 0.29 | 2.47 / 0.78 | 4.11 / 1.13 | 0.80 / 0.63 | 4.22 / 4.25 |
| nested, add u64 | 0.45 / 0.04 | 0.82 / 0.29 | 1.21 / 0.32 | 1.43 / 0.28 | 3.16 / 0.81 | 4.53 / 1.12 | 1.13 / 0.65 | 4.72 / 4.44 |
| unrolled, store u32 | 0.36 / 0.07 | 0.59 / 0.28 | 0.88 / 0.30 | 1.16 / 0.30 | 2.86 / 0.80 | 4.17 / 1.12 | 1.02 / 0.65 | 4.37 / 4.39 |
| unrolled, store u64 | 0.36 / 0.14 | 0.58 / 0.28 | 0.89 / 0.30 | 1.13 / 0.30 | 3.00 / 0.82 | 4.30 / 1.16 | 0.91 / 0.63 | 4.54 / 4.46 |
| unrolled, xor u32 | 0.37 / 0.04 | 0.54 / 0.25 | 0.80 / 0.28 | 1.07 / 0.29 | 2.72 / 0.79 | 4.29 / 1.14 | 0.93 / 0.65 | 4.31 / 4.27 |
| range over all 16 loops | 2.6 to 12x | 2.0 to 4.0x | 2.9 to 4.9x | 3.7 to 6.3x | 3.1 to 3.9x | 3.5 to 4.3x | 1.26 to 1.90x | 0.98 to 1.07x |

Short calls, middle of the loops of each sort, in ns for a call (`+` is slower than before):

| Numbers in a call | 1 | 4 | 8 | 16 | 24 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| stores, 1 to 2 bytes | +0.3 | +0.2 | +0.8 | +0.6 | -29.5 | -50.3 | -120 | -232 |
| stores, 90% 1 byte | +0.3 | +0.3 | +0.6 | +1.7 | -5.5 | -9.7 | -28.3 | -53.3 |
| stores, the first has 5 bytes | +0.4 | +0.4 | +0.2 | +1.6 | +3.2 | +3.8 | +8.2 | +8.7 |
| sums, 1 to 2 bytes | +0.2 | -0.2 | -1.3 | -15.2 | -31.1 | -50.9 | -117 | -248 |

So this is not free of regressions in the strict sense. A call with fewer than about 20 numbers pays up to 1.7 ns, and a store loop whose first number is
a long one is 2 to 4% slower. Differences below about 1 ns are within the noise of this machine.

**The price for the arbiter** is fitted to this table: `16 + half of the LLVM instructions` for a number in the loop, against 12.7 in the kernel. That gives
2.3 to 3.2x, below the measured average of each loop. All 16 loops pass the five gates of today. It is a price for inputs whose lengths vary, and the
planner cannot know if they do. For streams of mostly single bytes it is too high.

## Tests

`tools/test_evis_seq_varint.py` has 23 tests. It copies the plugin to `target/wg-t4b-test/tree`, adds the glue below, builds a real `libevis.so` and compiles
real Rust with it.

- All 256 masks, in front and behind other numbers. Numbers of 1, 2, 3, 4, 5 and 10 bytes, cut off numbers, numbers that never end, random bytes. The result, the
  position, the output and the bytes around it have to be those of the loop as it was, and every seventh run is also compared with Python.
- Input that ends at a closed page and output that ends at another one, and the same with closed pages in front. Every number of numbers from 0 to 79.
- Output that overlaps the input at 30 distances.
- Plans with another use, width, kernel or place are skipped, and so are plans for the look-alike loops and for a processor without AVX2.

Runs of the final code, each in two parts side by side (`Plugin Programs` and `Kernels Model Turns`):

| Run | Result |
|---|---|
| With the proof cache | 23 of 23, 27 s and 18 s |
| `EVIS_NO_PROOF_CACHE=1`, everything proved again | 23 of 23, 94 s and 88 s |
| `SANITIZE=1`, plugin with ASan and UBSan | 23 of 23, 34 s and 19 s, no finding |
| `tools/test_imports.py` | passes |

The file compiles with `-Wall -Wextra -Werror` in the normal build and in the one with sanitizers.

rustc has an allocator of its own and hangs when ASan is loaded in front of it, even for `rustc --version`. With `SANITIZE=1` the tests therefore run the
plugin in `opt` with `default<O3>`, on IR from rustc.

## What could come next

1. **Go on after a long number.** The test in front of the loop could be in the header (`PreheaderFork` with `EveryTurn`), with a pause after a call that took
   nothing. That would help 64 bit streams with a few large numbers. Without the pause, streams of only long numbers would get slower.
2. **Two table entries for one load.** The entry covers 8 of the 16 bytes. A second one could make "mostly 1 byte" faster, the weakest stream.
3. Zigzag and running sums as further uses of the numbers. Both are common in real formats.

## For WG-G.1

The C++ glue is `GLUE` in the test file, word for word, and the tests run it.

1. `evis_seq.cpp`, next to `bool lowerParserBits(LoopSite &S);`:
   ```cpp
   bool lowerVarint(LoopSite &S); // evis_seq_varint.cpp
   json::Array surveyVarint(Function &F);
   void emitVarintKernels(Module &M);
   ```
2. `evis_seq.cpp`, `lowerSingle`, behind the branch with `detail::lowerParserBits(S)`:
   ```cpp
   else if (E.Kind == "seq_varint_decode")
     Done = detail::lowerVarint(S);
   ```
3. `evis_seq.cpp`, `SeqSurvey`, in place of `if (!Back.empty()) Functions[F.getName().str()] = FP.own(F);`:
   ```cpp
   if (Back.empty()) // there is nothing to plan in it
     return;
   Functions[F.getName().str()] = FP.own(F);
   if (json::Array Found = detail::surveyVarint(F); !Found.empty())
     Varint[F.getName().str()] = std::move(Found);
   ```
   The survey that is written gets `{"varint", std::move(Varint)}` behind `{"holes", std::move(Holes)}`, and the reset gets `Varint = json::Object()`.
4. `evis_seq.h`, behind the member `Parsers`: `llvm::json::Object Varint; // name -> [{"header", "form", "load", "sink", "width"}]`
5. `evis_seq.cpp`, `EvisSeqKernelsPass::run`, behind `detail::emitParserKernels(M);`: `detail::emitVarintKernels(M);`
6. `evis_plan.cpp`, `kTieBreak`: `"seq_varint_decode"` behind `"seq_hex_encode"`. **In the same commit** as step 7: the plugin compares this list with the one in
   the plan word for word, and refuses every plan if they differ.
7. `plan_schema.py`: the same in `TIE_BREAK`. `KINDS["seq"]` follows from it. `types.py`:
   `PLACES["evis_seq", "varint_decode"] = ("stage2_lowering", "seq", "seq_varint_decode")`
8. `evis_opt/seq.py`: `candidates, evidence, rows = varint_planner.make(contracts, survey, workers)`. They are `OptCandidate`s with a price, so an adapter
   `from_varint` has nothing left to do. The first call proves the kernels, 20 to 40 s, later ones take that from the proof cache.
9. `router.py`: a rule of the kind `has_varint_shape` must let both forms through, also the outer loop of a nest, whose own body may have no load at all.
10. `build_evis.sh` needs nothing. It finds the file by itself.
11. Remove `GLUE` and the lines about `NEW` from the test once this is done. The tests also pass if the glue is there already.

## Files

`llvm-plugin/evis/evis_seq_varint.cpp`, `tools/pare_opt_x86/varint_proofs.py`, `tools/pare_opt_x86/varint_planner.py`, `tools/test_evis_seq_varint.py`, and this
report. Nothing else was changed.

```
S="python3 /home/micah/work/pare-ood/pare_slot.py --slots 1 --"
$S python3 -B tools/test_evis_seq_varint.py                          # all tests
EVIS_NO_PROOF_CACHE=1 $S python3 -B tools/test_evis_seq_varint.py    # prove everything again
SANITIZE=1 $S python3 -B tools/test_evis_seq_varint.py               # plugin with ASan and UBSan
$S python3 -B tools/test_evis_seq_varint.py --bench                  # the first table, 22 s
$S python3 -B tools/test_evis_seq_varint.py --short                  # the second one, 14 s
$S python3 -B tools/pare_opt_x86/varint_proofs.py                    # only the proofs
```
