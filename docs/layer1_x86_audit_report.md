# Layer 1 against real x86: does the machine code keep the contract?

Date: 2026-12-22. Branch `feat/par-x86-audit`, based on `6466479`. New files only: `tools/pare_x86_audit/`,
`tools/test_pare_x86_audit.py`, this report. Nothing that belongs to the other tracks was changed.

## Verdict

**The contracts hold up. In the functions I could check there is no miscompile and no contract that contradicts its machine
code.** So no gold medal: every disagreement I chased turned out to be a promise that LLVM relies on and the contract does not mention, or a hole in my own checker.

| Question | Answer |
|---|---|
| Compiled functions run against their contract | **512 of 617** agree on every input, 0 differ, 105 could not be run |
| Loop-free functions proved for all inputs, both solvers | **138 of 264** (130 outright, 8 only with a promise the contract lacks) |
| Damaged code or damaged contracts that slipped through | **0 of 711** |
| `isa.py` against x86-model and the processor | **43 of 43** right, 12 of 12 candidates right |
| May a kernel replace the loop? | CRC **8 of 8** loops, copy **16 of 19**, ADX **7 of 27**, search **3 of 145** |

Read this before quoting the numbers:

- **138 of 264 is about half.** Most of the rest cannot be attempted yet: 50 functions call something with a loop or without a
  contract, 26 read a constant whose bytes the contract leaves out.
- **The 512 agreeing functions are only tested,** on 48 made-up inputs for most of them.
- **8 proofs and 16 runs need help.** They pass only if the source keeps promises that the contract never states. The
  source does keep them, but a consumer of the contract cannot know that.
- **Search is the bad news.** The kernel computes the right thing for 90 real loops and may be used for 3. The contract never says how long
  the slice is, and the AVX2 kernel reads past the byte it finds.
- **Two of the kernel names in the brief do not exist** on any branch: `avx2_byte_search` and `lz77_overlap_copy`. I audited the real ones:
  `loopsynth.synth_avx2_ascii_mask` (mode `find_first_mismatch`) and `codec_opt.synth_lz77_copy_avx2`. For `vpclmul_crc32` I took
  `math_synth.synth_pclmul_crc32_reflected`. Only ADX has a theorem in AnTT, the other three are proved by solvers.

## 1. The contract against the bytes (`binary_check.py`)

The contract is taken from LLVM IR in the middle of the pipeline. The bytes come from the linked ELF file. In between lie the
rest of the optimizer, instruction selection, register allocation and the linker, so a mistake on either side shows.

**Run:** the bytes are called natively with made-up arguments and memory, and the contract is executed on the same input. Results, panics,
every byte of memory and the callee-saved registers have to match. Loops and calls are included.

**Proof:** for functions without loops, every path of the bytes against the contract, for all inputs. Bitwuzla and Z3 both have to agree.
What has to match: results, all of memory, which panic, saved registers, the stack, and that the code touches no memory the contract does not list.

What I compiled: the 12-workload program and 17 Train crates on their own (more than the 3 to 5 asked for, they build in half a minute).

| | Functions |
|---|---|
| Complete contract | 777 |
| Inlined everywhere, so there are no bytes of their own | 87 |
| Gone or renamed in the final IR | 25 |
| **With an address in an ELF file** | **665** |
| Without exact duplicates (same contract, same bytes) | **617** |

| | Functions | Agree | Agree given promises | No legal input found | Not possible | Differ |
|---|---|---|---|---|---|---|
| Run, no loops | 264 | 221 | 16 | 6 | 21 | **0** |
| Run, with loops | 296 | 275 | 0 | 18 | 3 | **0** |
| Run, loop contract only | 57 | 0 | 0 | 0 | 57 | **0** |

22,426 inputs were compared, 4,387 of them ended in a panic on both sides. In the 57 functions of the last row the contract covers the
loop but has no whole-function form, so the code before the loop cannot be executed.

| Proof, functions without loops | 264 |
|---|---|
| Proved | **130** |
| Proved given promises | 8 |
| Out of time (15 s) | 23 |
| Refuted, explained below | 7 |
| Not possible | 96 |

The 138 proofs took 4,077 goals to both solvers and 5,424 by rewriting.

### The 7 refuted proofs are missing facts

All 7 agree with their machine code when run on inputs that respect the promise.

- **yazi `Encoder::set_level`, `stream_into_buf`, `stream_into_vec`** (5 cases in two builds). The counterexample puts a value like 2 into a `bool`.
  LLVM's IR has `!range {0, 2}` on that load, the contract does not. With the promise `set_level` is proved (it needs more than the 15 s when
  the machine is busy). For the other two the counterexample goes away, but the full proof does not finish.
- **getopts, `size_hint` of a mapped slice iterator** (2 cases). The length is `(end - start) / size`, marked `exact`. The contract keeps the mark
  on the operator but never says that the division has no remainder. With the promise the solvers run out of time.

One case that looked like a real bug: **`sort4_stable` in `gif`** stored other bytes than the contract said. The input had source and
destination one byte apart. The source copies with `copy_nonoverlapping`, so LLVM may reorder, and does. The contract writes the
`memcpy` out as loads followed by stores, which is right for `memmove`, and loses "these do not overlap".

### What stands in the way of the other proofs

| Functions | Reason |
|---|---|
| 50 | the contract calls a function with a loop, or one without a contract |
| 26 | a constant whose contents the contract does not give |
| 8 | a bulk write of unknown extent on the stack |
| 2 each | a table with a computed index; rotation by a register; a pointer to one of several locals; a table index without a bound; too many paths |
| 1 each | `vtestps`; a stack write at a computed place |

**What the shared `x86sem.py` lacks.** Only 42 of the 138 proofs get by with it. My package loads a private copy and adds what is
missing, so the shared file is untouched. By number of functions that need it: `call` 60, operands relative to `rsp` 20, `vmovups` 15,
jump tables 15, `movups` 12, `vxorps` 10, `xorps` 8, `pinsrw`, `vpinsrw` and `vpmovzxwd` 4 each, `vpermq` and `vmovaps` 3 each, some `mov` forms 3,
`bt`, `vpblendd`, `vpermpd`, `movaps`, `packssdw`, `packsswb` 2 each, then `lzcnt`, `movbe`, `movss`, `vmovss`, `vpinsrb`, `vpmovzxdq`,
`vpackssdw`, `vpacksswb`, `vpmaxud`, `vpminud`, `packuswb` and one `shl` form, once each. All 458 forms of the extended executor were run
against the processor (21,068 runs, 0 mismatches).

### Damage has to be noticed

Three random changes to each of the 122 functions whose proof is quick.

| | Tried | Caught by both | Only by the proof | Only by running | No effect, proved | Refused | Slipped through |
|---|---|---|---|---|---|---|---|
| One bit of the machine code | 366 | 203 | 36 | 57 | 47 | 23 | **0** |
| One operator or constant of the contract | 345 | 240 | 85 | 0 | 20 | 0 | **0** |

"No effect" means both solvers prove that the damaged version still does the same, and running it agrees. Typical is a bit that picks another
encoding of the same instruction. "Refused" means the damaged bytes hold an instruction the checker does not model. In the tests, every
single bit of three small functions is turned over as well, and a function that is wrong for one input in 2^64 is caught by the proof
while running it finds nothing.

## 2. `isa.py` against x86-model (`isa_x86model_check.py`)

**All 43 definitions are right on everything I tried.** 66 cases, each one decoded and executed inside x86-model, accepted by AnTT and checked
again by `antt-core` (no axioms), and compared with this processor on 2,000 random inputs. For every case a control claim with one wrong bit was
refused. The only gap: `vpternlog` could not run on the processor, which has no AVX-512. The model accepts it.

These are tests on chosen numbers, not proofs. A formula that is wrong for a rare input could still pass.

**Not every entry is an instruction.** That is no error, but the file calls itself "what some x86-64 instructions compute", and its note
"one or two ordinary instructions" is optimistic for `bt`, `absdiff` and `in_range`, which take three to five.

| Kind | Entries |
|---|---|
| One instruction (16) | `popcnt tzcnt lzcnt bswap andn blsi blsr blsmsk bzhi mulx vpternlog psadbw paddb psubb pmovmskb crc32` |
| One instruction, one operand is or may be a constant (7) | `rol pclmulqdq bextr pext pdep gf2p8affineqb psadbw_zero` |
| **Always a sequence (12)** | `adc adc_carry sbb sbb_borrow` (the carry has to get into the flag, 2 to 3), `cmov` (3 with test and move), `pmaddwd` (2: the entry sums four products, the instruction two), `absdiff` (3), `any_byte_high` (3), `in_range` (3), `any_byte_equal` (5), `bt` (5 with the range test), `pshufb_pair` (6, or 10 as a test) |
| **One instruction or a sequence (8)** | `add_sat sub_sat min max abs`: one for vectors, 3 for scalars. `pavg`: 4 when rounding down. `pshufb`: 2 to 3 when a nibble is picked first. `pmaddubsw`: 2 for sums of four bytes |

For every sequence the state after each instruction was checked in the model too, not only the final result.

**Ready for `isa.py`:** `CANDIDATE_ISA_SPECS` has 12 definitions in the same form: `pext_any`, `pdep_any` (mask as a variable), `crc32_u8`, `crc32_u32`,
`crc32_u64`, `vpdpbusd`, `vphminposuw`, `vpmulhrsw`, `vpshufb_lut16`, `vpclmulqdq`, `aesenc` (and the last round), `sha256rnds2`. 17 cases, all single
instructions, all agree with the model and with the processor. `pext`, `pdep` and `pshufb` exist in `isa.py` with constant masks
and tables, hence the new names. To adopt them: copy the functions, add the dictionary to `SPECS`.

## 3. Preconditions (`precondition_audit.py`)

`recognize.py` finds these families among 692 distinct Train loops. There is no separate `gf2` family, GF(2) loops are found as `crc`.

| | ADX add with carry | CRC folding | Copy (overlap allowed) | AVX2 search |
|---|---|---|---|---|
| Family in `recognize.py` | `limbs` | `crc` | `copy` | `scan` |
| Regions | 27 | 8 | 19 | 145 |
| Compute what the kernel computes | 7 | 8 | 19 | 90 |
| **Kernel may be used** | **7** | **8** | **16** | **3** |
| of these without any test but the processor check | 0 | 8 | 0 | 3 |

The other limb loops subtract (18), or add in another shape (2). The other searches look for a byte only known at run time (43) or run
backwards (12).

Now the single preconditions, for the 124 regions where the kernel computes the same:

| Preconditions | ADX | CRC | Copy | Search | All |
|---|---|---|---|---|---|
| Proved by Bitwuzla and Z3, or by rewriting | 49 | 16 | 102 | 10 | **177** |
| Read off the contract, whose form is proved | 28 | 48 | 94 | 326 | **496** |
| LLVM says so, not checked again | 0 | 0 | 1 | 0 | **1** |
| One test at run time | 7 | 0 | 27 | 0 | **34** |
| Test for the processor feature | 7 | 8 | 6 | 32 | **53** |
| **Missing from the contract** | 0 | 0 | 9 | **172** | **181** |

**Tried out as well:** the real kernel bytes against the contract on 1,220 inputs in all 34 usable regions, guards respected: 0 differ.

5 of the 692 loops gave no answer in 100 seconds (2 in `yazi`, 2 in `fdeflate`, 1 in `num-bigint`), 488 belong to none of the four families.

### The ADX theorem, hypothesis by hypothesis

`adx_add_carry_full_correct` asks for the following. "Loop" means that both solvers derive it from the contract of a real `num-bigint` loop.

| Hypothesis | Where it comes from |
|---|---|
| `Operands`: `dst`, `src` 8-aligned | loop: LLVM's accesses are `align 8` |
| `Operands`: below 2^47, no wrapping | loop: it touches every limb, Linux maps nothing above. By induction, both solvers |
| `Operands`: `dst` writable, `src` readable | loop: it touches exactly these bytes |
| `carryIn < 2` | loop: the value before the first turn is 0 or 1 |
| **`NoClobber dst src len`** | **one test at run time**, see below. In 6 other loops LLVM already knows it |
| no panic, no early exit, no other effect | form of the contract |
| `Flat64`, code address, arguments in `rdi rsi rdx rcx`, return address | operating system, loader, calling convention. No loop can say anything about these |
| `SlotApart`: the return address is not in `dst` | safety of the Rust program |

`Flat64` leaves out 5-level paging (LA57). On such a machine the theorem says nothing.

### The exact guards

- **ADX:** `is_x86_feature_detected!("adx") && (dst - src - 1) as usize >= 8 * len - 1`. That one compare is the same as
  `dst <= src || src + 8 * len <= dst`, proved both ways. The IR already has `!alias.scope`/`!noalias` on these accesses. In
  `AddAssign` the scope is declared before the loop, so the promise covers all of it and would replace the compare. A scope that is declared inside
  a loop covers one iteration only, so the plugin has to look at the place of the declaration.
- **ADX, with the guard broken on purpose:** 0 of 218 inputs gave another result. Kernel and loop both go limb by limb in the same order. So
  the sum in the theorem needs `NoClobber`, and replacing the loop probably does not. A theorem that says "the same as the loop"
  should get by without the overlap test. Nobody has proved that yet.
- **Copy:** `(dst - src) <= usize::MAX - len`, needed in 4 loops, proved in 14. If the loop moves 8 or 24 bytes at a time and nothing says that the buffers
  are apart, also `(dst - src - 1) as usize >= 7` or `>= 23` (2 loops). These guards matter: 97 of 160 inputs that break them give another
  result. In `yazi`, `snap` and `fdeflate` the bounds checks inside the loop have to move in front of it as well: one or two more
  compares, listed per region in `preconditions_all.json`.
- **CRC:** only `is_x86_feature_detected!` for `avx2`, `vpclmulqdq` and `sse4.1`. Everything else is proved.
- **Search:** no guard can help. The size of the slice is not in the contract, so there is nothing to compare with.

**Search, tried out:** I put the byte that stops an `httparse` loop at the end of a page, with nothing mapped behind it. The loop returns, the kernel dies
with SIGSEGV. The 3 loops where it is safe search in an array whose size LLVM knows. A kernel that reads only aligned 32-byte
blocks would never cross into an unmapped page and would need no size.

## Facts missing from `pare_contract.cpp`, most useful first

1. **The size of the slice behind a search.** Blocks 87 of the 90 search loops.
2. **`!range` of loads.** A `bool` is 0 or 1, a `char` is below 0x110000. Blocks proofs in yazi, gif and `CowStr::from`.
3. **`!alias.scope` and `!noalias`,** where the scope is declared outside the loop. Seen and ignored today. Costs an overlap test in all
   7 ADX loops.
4. **Contents of constants** that hold addresses or relocations. Blocks 26 proofs.
5. **"These do not overlap" from `memcpy`.** The written-out form cannot be told from `memmove`.
6. **That `exact` and `nuw` hold for values that are stored or returned.** The marks are there, the promise is given only for addresses.
7. **All panics of a call.** An `in_call` exit names one of several.
8. **A count for loops that step by a fixed amount past the end,** such as the 16-byte copy in `snap`.

## Bugs found on the way

- **Plugin:** for `Block::new` in `claxon` the accounting of a complete function names nodes 47 and 48 of a table with 46 entries. `schema.py`
  refuses the contract, so nothing wrong gets through. The only one of its kind.
- **Shared `x86sem.py`, a small soundness hole:** `[eip + disp]` (prefix 67) is accepted as `[rip + disp]`. The processor cuts the address to 32 bits,
  and the real instruction crashes. No compiler and none of our synthesizers emits it, so no result is affected. Fix: refuse
  `memory_base == EIP` in `effective_address`. I left it alone because the file is not mine.
- **`verify.smtlib` gives up on tables whose index is not a narrow zero-extended value.** That looks like "not proved". I rewrite such lookups before asking.
- **In my own checker, found by its own checks:** a far call was executed like a near one (one flipped bit away from `call [rip+x]`), and Z3
  sometimes returns a wrong model when its time limit strikes. Both are fixed: far calls are refused, every generated input is checked.

## What this does not show

- A mistake that plugin and backend make in the same way stays invisible. So does anything outside the 617 functions, above all the loops
  whose surroundings have no complete contract.
- Loops are only run, not proved.
- The proofs trust the calling convention, LLVM's rules for undefined behaviour, `memcpy` and its relatives, and that no other thread
  interferes. Panic messages, unwinding and timing are not looked at.
- `recognize.py` misses a carry that LLVM keeps in one bit after the loop. In the tests I name the family by hand for that loop.
- Speed was not measured. "May use it" does not mean "is worth it".

## How to run it

```
python3 -B tools/pare_x86_audit/binary_check.py build            # half a minute, cargo -j2, git archive of the checkouts
python3 -B tools/pare_x86_audit/binary_check.py run              # 10 minutes, two workers
python3 -B tools/pare_x86_audit/binary_check.py mutate           # 5 minutes, after run
python3 -B tools/pare_x86_audit/isa_x86model_check.py            # 2 minutes
python3 -B tools/pare_x86_audit/precondition_audit.py            # 8 minutes, after build
python3 -B tools/test_pare_x86_audit.py                          # 3 minutes, 21 tests
```

Every one takes names of builds or cases to do less. Results land in `target/x86-audit/*.json`. No `sealed_test` or `val` crate was used, and
all Train checkouts are clean.
