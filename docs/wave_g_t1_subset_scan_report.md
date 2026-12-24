# Wave G, Track 1: skipping bytes on which a turn only counts (`seq_subset_scan`)

Some loops over bytes do almost nothing for most bytes and real work for a few. `str::chars()` is the usual case: a byte below 128 is one step and one count,
any other starts a sequence of two to four bytes. `seq_scan` needs a loop whose address moves by one in every turn, so it leaves these alone. This kind takes
them: in front of the loop, AVX2 skips the first run of easy bytes, and then the untouched loop goes on at the first byte that is not one of them.

It is not wired into `libevis.so` yet. That is WG-G.1, and the exact lines are at the end.

| | |
|---|---|
| Test loops proved, lowered and run | 19 of 19: 7 over the characters of a string, 12 over bytes. All nine classes, all three ways of copying |
| Solvers | Bitwuzla and Z3 both say `unsat` to every obligation, and `sat` to every wrong version |
| Short input | the same speed on average (0.99x to 1.01x), but not +2 instructions, see below |
| One long run of easy bytes | 5.2x at 40 bytes, 27x at 1000 bytes (geometric mean over 18 loops) |
| A text with a stop now and then | **little: 1.04x at 1000 bytes with 2% stops, 1.00x with 10%.** Only the first run is skipped |
| Real programs | **almost nothing.** 11 of 512 loops pass the arbiter, and one of 84 programs changes: `css`, 0.3% fewer instructions and no difference in time that can be measured |

## What it does

```
turns = how many turns no counter ends
if (turns >= min) {              // a cold function of its own
  k = how many of the next `turns` bytes are easy, before the first that is not
  copy those k bytes, if the loop does and if source and target are apart. Else k = 0
}
every carried value moves on by k turns
the loop, as it was
```

- **Which bytes.** The plugin runs one turn for each of the 256 values of the byte, on linear forms. Bytes with the same steps, the same exits and the same copy are
  one group, and the largest group is taken. A byte whose turn is not understood (a call, another load, a value that depends on it) is not in the set.
- **No tie.** If two groups are the largest, the loop is refused. The first run over real programs showed why: `sum += byte` has 256 groups of one byte, the zero came
  first, and 45 of the 56 loops that the arbiter had accepted were searches for a run of zeros. The price is that a loop with two equal halves is refused too.
- **Which kernel.** The first of `sign, eq1, eq2, eq3, range, nib, high, low, full` that can say the set. Nothing else is asked: no byte is special, and a test
  looks for constants of that kind in the code.
- **Copies.** None, a byte to a byte (the copy that the parsers have), or a byte to 32 bits (new: `evis_seq_widen1to4`, `vpmovzxbd`, eight at a time).
- **`min`.** 16 turns for sign, eq1 to eq3, range and nib, 32 for high, low, full, and 32 for all loops that copy.

Two choices of mine:

1. The task gave no number for `nib`. It is as cheap as `eq2`, and at 18 bytes it is 5.5x faster than the loop in the test, so it has 16.
2. Loops that copy have 32 even where the class has 16. The arbiter calls their entry heavy and would refuse them with less. This costs something: with 16,
   `c_decode` was 1.2x to 1.5x faster between 17 and 28 bytes.

`nib` needs fewer instructions than `eq2`, `eq3` and `range` (4 against 5, 7 and 5 for 32 bytes). The task put it behind them, and so does the code.

## The proofs

| | What is proved | Where |
|---|---|---|
| SD-1 | By the contract of layer 1: a turn on any byte of the set reads that byte, moves every carried value by its constant and the address by one, writes nothing but the copy, calls nothing, and leaves only where a counter says so. Nothing is claimed about the other bytes, so `monotonic_cursor` addresses are fine. Both solvers also have to say `sat` to the premises, or the proof would be about nothing | `Turn` |
| SD-2 | Behind the test in front of a copy, no byte that is still to be read has been written, and 4k does not wrap. The number of turns that `evis::Bound` computes is one that no counter cuts short, for 8, 16, 32 and 64 bits, both directions, steps 1, 2 and 4 | `apart`, `length` |
| SD-3 | The tables stop at a byte exactly if it is not in the set, for all 256. The machine code of the whole search function: right result, no page that the loop does not read, stack and all registers but rax given back, no dirty ymm. The kernel that widens: every k >= 4 by induction, and once more for each k from 4 to 40 with memory byte by byte | `tables`, `Search`, `Widen`, `widen_each` |
| SD-4 | `noundef_gate`: what it refuses is not planned, and what it asks for is either a byte that the kernel looks at once or a value that is frozen in front of the loop. k turns at once are k turns modulo 2^w. The same claim with `nuw` is refuted | `poison`, `moves` |

SD-5, wrong versions. Both solvers say `sat` to each:

| Mutant | Found by |
|---|---|
| 1. A stop byte in the set (6 loops) | SD-1 |
| 2. A counter or flag that changes on 0x0a, with 0x0a in the set (3 loops) | SD-1 |
| 3. One flipped bit in a nibble table (5 tables) | SD-3 |
| 4. A widening kernel that reads one byte too far, writes one number too far, or runs one block too long | SD-3. Run in front of a forbidden page, each of them also dies, and the right one does not |
| Also: wrong steps, a set that is off by one byte, no test of the areas, a count that is one too large, `nuw` on the moved values, two registers popped in the wrong order | the proof it belongs to |

The bytes that are proved are the bytes that run: the test takes each kernel out of the compiled program and compares. `as` and LLVM write the filler
between code (`nop`) differently, so there the comparison is by instruction, and for one search the proof is done over the program's own bytes. The kernel that
widens is LLVM IR. `llc` makes two versions of it, depending on whether the `opt` pipeline ran over it, and both are proved.

The instructions agree with this processor on random inputs, and those of the widening kernel also with x86-model (12 cases, and 12 wrong claims refused).

Not proved, only tested: that the plugin finds the same loop and set in the code as the planner did in the contract (it works them out again and refuses a plan
that says otherwise), the branches around the kernel, and that LLVM compiles the calls as their convention says.

## What it costs

Cycles per call, loops aligned to 64 bytes in both versions, lower quartile of 41 runs. 18 loops, without `c_find`, which the arbiter refuses.

| Bytes | Stops | Mean | Worst loop | Best loop |
|---:|---:|---:|---:|---:|
| 4 | 0% | 0.99x | 0.94x | 1.1x |
| 9 | 0% | 1.00x | 0.93x | 1.1x |
| 15 | 0% | 1.01x | **0.77x** | 1.3x |
| 18 | 0% | 1.54x | 0.97x | 5.5x |
| 18 | 50% | 0.96x | **0.64x** | 1.1x |
| 24 | 0% | 1.87x | 0.98x | 7.8x |
| 24 | 50% | 0.97x | **0.70x** | 1.1x |
| 40 | 0% | 5.2x | 1.8x | 12.5x |
| 40 | 2% | 1.7x | 1.2x | 3.9x |
| 40 | 10% | 1.08x | 0.92x | 1.4x |
| 1000 | 0% | 27.5x | 4.6x | 144x |
| 1000 | 2% | 1.04x | 1.02x | 1.1x |
| 1000 | 10% | 1.00x | 0.99x | 1.0x |

- **It can lose.** An input just above `min` that stops at once pays the whole entry and gets nothing: up to 36% slower for one call of 18 bytes.
- **0.77x at 15 bytes** is one loop (`c_width`, 15 against 20 cycles). It never reaches the kernel. I did not find out why; the loop has the same instructions.
- Without the alignment, single short cases move by up to 35% in both directions, because the functions lie elsewhere. The means do not.

**"+2 instructions" is not what happens.** In front of a short input stand a subtraction for the number of turns, a comparison and a branch: 3 instructions. A
function that made no call before also has to align its stack for the one it could make now: a push and its counterpart, in 16 of the 19 loops. No function saves
more callee-saved registers than before, and no vector register is touched on that way.

**The cold function costs 1 to 2 cycles.** Where nothing is copied it only calls the search and returns. I built it because the task asks for it. With
`"outline": false` the search is called directly, which was 1.69x instead of 1.54x at 18 bytes. Worth a look in G.1.

**LLVM no longer unrolls one kind of loop.** A loop of a single block (`b_space`) was unrolled eight times before and is not any more. In the measurements that made
no difference at 1000 bytes (0.99x to 1.03x) and up to 0.70x at 24 bytes with 50% stops.

## Limits

- **Only the first run of each entry into the loop is skipped.** After the first stop the scalar loop does all the rest. The blueprint has a way back into the search
  as an option. It would put a test into every turn of a loop that is supposed to stay as it is, so I left it out. For long texts with a stop now and then this
  is what decides, and most real text is like that.
- A loop that no counter ends (`while *p != 0`) is refused: nobody can say in front of it whether it is short.
- **The arbiter refuses loops that a byte can end** (`c_find`), because it wants eight turns peeled first and here there are none. That is right on the numbers above.
- Any set from 1 byte up is taken, as asked, if no other is as large. There is no guess about how often its bytes come, so a set of rare bytes pays the entry for nothing.
- AVX2, BMI and BMI2, x86-64 ELF. One byte per loop. Atomic and volatile loads are left alone.
- The probe takes 0.20 ms per loop on average and 0.34 ms for the slowest of 21, so the goal of less than 0.3 ms holds on average and not for every loop.
- 3 of 512 real loops are refused because the shared reader of contracts trips over a field that is missing (`KeyError: 'bytes'`). I did not touch that file.

## Tests

`tools/test_evis_subset_scan.py`, 34 tests, two full runs on the final code, both clean: once with the proof cache (13 s and 19 s for the two halves side by side) and once with
`EVIS_NO_PROOF_CACHE=1` (244 s and 238 s). `tools/test_imports.py` passes.

- Lengths 0, 1, 7, 15, 16, 31, 32, 33, 63, 64, 129 and 4097, with 0% to 100% stops, against the same loops without the plugin. Strings have sequences of 2, 3 and 4 bytes.
- All lengths from 1 to 129 with the first stop at 0, 1, 15, 31, 32, 33 and n-1, with `src + n` and `dst + 4n` (`dst + n` for the byte copy) at the start of a forbidden page: 0 faults.
- Copies whose areas overlap, at 24 distances.
- A counter shows that the search runs from `min` turns on, and never below.
- 11 changed plans, each refused by the plugin with its reason.
- `SANITIZE=1`: no report from ASan or UBSan, and the same IR comes out.
- `-Wall -Wextra -Werror`: 0 warnings.

## Real programs

Dev-84, all 84 programs of Train, Val-1 and Val-2, with `make` and the arbiter and nothing else in the plan:

| | Train | Val-1 | Val-2 | All |
|---|---:|---:|---:|---:|
| Loops in the survey | 222 | 220 | 70 | 512 |
| Refused: a tie | 22 | 25 | 4 | 51 |
| Refused: the contract does not carry it | 7 | 11 | 1 | 19 |
| Proved | 193 | 184 | 65 | **442** |
| Refused by the arbiter: a byte can end the loop (`short_runs`) | 185 | 172 | 57 | 414 |
| Accepted | 0 | 6 | 5 | **11** |

(The arbiter has more than one reason for some loops: `breakeven` 87 times, `llvm_vectorized` 25 times.)

**With the arbiter.** All 11 loops were lowered and all 84 results are the same. Ten of the loops are in code that these programs hardly or never run (`toml`,
`simple_dns`, `icu_collections`), so nothing changes there. `css` goes from 33,590,085 to 33,484,605 instructions. The time of the four programs that have
these crates did not move: 0.98x to 1.00x, on a busy machine. `dns_parse` was reported as 1.5% slower with exactly the same number of instructions, so that is where the code
lies and not what it does.

**Without the arbiter**, as a test: all 442 proved loops were lowered, the plugin refused none, and all 84 results are the same. As an optimization it is a loss, 1.4% more
instructions on average:

| Better | | Worse | |
|---|---:|---|---:|
| `http` | 1.13x | `css` | 0.48x |
| `json_rust` | 1.10x | `urlencoding` | 0.70x |
| `toml` | 1.01x | `url_parse` | 0.81x |

So the arbiter is right in general, and wrong about `http` and `json_rust`.

`seahash` (0.59x) and `ruzstd` (0.999x) also have other counts in both runs. That is the anti-SLP engine of the same plugin: with an empty plan the numbers are the same to
the last digit. They are not in the 1.4%.


## WG-G.1: what to wire

`WIRING` in the test has the C++ part as exact replacements, and all tests above ran with it. `evis_seq.cpp`:

```cpp
// next to the other declarations in namespace detail, behind emitParserKernels
bool lowerSubsetScan(LoopSite &S);
void surveySubsetScan(Function &F, StringRef Print, StringRef OutDir);
void emitSubsetWidenKernel(Module &M);

// in the dispatcher, behind lowerParserBits
else if (E.Kind == "seq_subset_scan")
  Done = detail::lowerSubsetScan(S);

// in the survey, where Functions[...] = FP.own(F) is
detail::surveySubsetScan(F, FP.own(F), EvisConfig::get().Survey);

// in EvisSeqKernelsPass, behind emitParserKernels(M)
detail::emitSubsetWidenKernel(M);
```

`evis_plan.cpp`, in `isKind`, or the loader refuses the whole plan. The brief did not mention this one:

```cpp
return Kind == "seq_crc32c_step" || Kind == "seq_subset_scan" || ...
```

Python. Until the first two lines are there, `subset_scan.register()` adds them in memory:

```python
# evis_opt/types.py, in PLACES
("evis_seq", "subset_scan"): (_LOW, "seq", "seq_subset_scan"),
# evis_opt/plan_schema.py, KINDS["seq"]. Not in TIE_BREAK: the plugin compares that list word for word
| {"seq_crc32c_step", "seq_subset_scan"}
# evis_opt/seq.py, one more term in the list that candidates() returns
*subset_scan.make(ctx.contracts, survey, workers)[0]
```

`make(contracts, survey, workers, only, least)` gives `(candidates, evidence by proof id, Counter of refusals)`. `survey` is the folder that holds
`subset_scan.jsonl` and `seq/`. The candidates go through the arbiter as they are, and a test sends the arbiter's own plan through the plugin.
The line for `seq.py` was tried on the contracts of Val-2, but not inside `seq.py`.

To decide in G.1:

1. Whether this kind is worth wiring in as it is. It is correct and it does no harm, but on Dev-84 it does next to nothing.
2. Whether loops that a byte can end should get eight peeled turns. That is what 414 of 442 loops are refused for. `http` and `json_rust` show that there is something to
   win, `css` and `urlencoding` show what it costs without them. I would do this first.
3. Whether to add the way back into the search, for long texts with a stop now and then.
4. `outline` for loops that copy nothing.
