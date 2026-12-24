# Wave F, Track 2: fields of records, columns of matrices, long and negative steps

Branch `feat/wf-vec-strided`, based on `wave-e-unified-complete`. Not pushed.

## Result

`vec_lanes` now lowers loops whose turns write some bytes of a record and leave the others alone. The four old refusals are gone for them:
"leaves gaps in what it writes", "parts of large or backward elements", "an element with a gap behind it", "writes large or backward elements in
parts". Steps may be negative and up to 4096 bytes long.

- A block never stores a byte that a turn does not store. There is no `vpmaskmov`, and no writing back of what was there.
- Both solvers prove every block here: what it loads, what it stores, every stored byte, and that any other byte is unchanged.
- Butterflies over eight rows, steps of 16 and 32 bytes, `i16` and `i32`, go from contract to proof to plan to machine code through the real
  `libevis.so`, and give the results of LLVM alone. That includes full eight-point ones. The planner was told to do eight rows at once.
- In functions with several loops the block becomes a function of its own, and the caller keeps the tests and a call.
- `test_evis_vec_strided.py`: 38 of 38, three times, once with every cache off. `test_evis_vec_plugin.py`: 29 of 29 on the final source. The build has 0 warnings under `-Wall -Wextra -Werror`.

What it does not do yet is in "Limits" below. The most important one: LLVM vectorizes most of these butterflies by itself, so without a measurement
the planner leaves them alone.

## The plugin (`evis_vec_symbolic.cpp`)

`Summary` splits what a turn writes into spans and those into numbers of 8, 4, 2 and 1 bytes that do not overlap. It refuses "writes further than a
step", "steps that are too long" (more than 4096) and "writes too many numbers in a turn" (more than 32).

`classifyAccess` decides for each stream and element:

| Strategy | When | Code |
|---|---|---|
| `Contiguous` | the element is as large as the step | as before |
| `FrameWeave` | step 1 to 16 forward. To store, the turn has to own every byte of the step | as before |
| `GatherScatter` | everything else | loads of 4 and 8 bytes: `vpgatherdd`, `vpgatherdq` with constant indices, scale 1, full mask. Loads of 1 and 2 bytes: one load each and an insert. Stores: one extract and one store of the exact size each |

`readsBack` replaces the old test for turns that read what earlier ones wrote. It works on exact spans, with steps of both signs. The conditions in
front compare the convex hulls of the streams, which is on the safe side when there are gaps. With a step of more than 64 bytes the fast loop does at
most 2^50 turns instead of 2^56, because 2^56 such steps could go around the address space.

The text of a turn, which is what gets hashed, has not changed for the older loops. Their hashes and proofs stay valid.

### Functions with several loops

After the rewrite, `evis.enter`, `evis.fast` and `evis.end` go through the frozen `Outliner::extractRegion` with the suffix `evis.vec_lanes` and
`preserve_mostcc`. Both functions go through `verifyFunction`. The state after the last fast turn is computed in the caller, so the only thing the
block returns is the number of turns. If LLVM cannot extract the region, the block stays where it is.

Bytes of three functions from the tests, under `default<O3>`:

| Function | Inner loops after unrolling | Before | After | Moved out |
|---|---|---|---|---|
| `rows`, two streams | 3 | 915 | 1,255 | 2,191 |
| `until`, data ends the loop | 3 | 192 | 471 | 843 |
| `counts`, a state goes on | 2 | 1,320 | 1,240 | 637 |

The first two callers grow by 93 and 113 bytes for each loop. The third gets smaller, since LLVM then makes less of the old loop. The call is a small
part of the growth. The rest are the tests in front (enough turns, streams apart) and the state behind, which stay in the caller. So the goal of about
24 bytes was not reached.

## Instructions (`strided_isa.py`)

All eight gathers, with 128 and 256 bits. The top bit of each lane of the mask decides, indices have a sign, and the address is computed in 64 bits. Every
selected lane asks for permission to read, and a lane whose mask is a symbol counts as selected. The mask is zero afterwards, and so is the upper
half of a 128-bit result. If two of result, mask and index are the same register, the rule refuses (#UD). A segment prefix, RSP as the base and a
missing base are refused, too.

| Compared with | What | Result |
|---|---|---|
| this processor | 192 encodings (16 forms, scales 1, 2, 4, 8, three displacements), 2,304 runs. 1,656 with partial masks, 1,300 with negative indices, 926 with unselected lanes that point into pages without access | 0 differ |
| x86-model | 64 claims about registers, 48 about #UD | all accepted, no axioms. 4 of 4 wrong claims are refused |
| repeated registers | 48 encodings on this processor | 48 times SIGILL |
| three spoiled rules | indices without a sign, mask not cleared, upper half kept | each is noticed |

## Proofs (`strided_proofs.py`)

Every query is a counterexample and has to be `unsat` in Bitwuzla and in Z3.

| Proof | Queries |
|---|---|
| order | in 64 bits, for all turns s < t below the limit: no two turns store the same byte, none loads what an earlier one stored, none loads what a later one stores |
| entrance | the conditions in front allow only turns that the loop does, and streams that are apart. Every byte of every turn lies between the first and the last turn |
| block | `reads`: no instruction loads a byte that no turn loads. `writes`: none stores a byte that no turn stores. `stream k byte n`: each stored byte is what the turns store. `gaps`: any byte that no turn stores holds what it held |

What a turn loads and stores comes from the text of the turn. It does not come from the block or from what the plugin says about its strategy. For
`reads` and `writes` the executor lets the code go up to 4096 bytes beyond a stream, so that it is the solvers who say no.

Two things were needed to make this decidable:

- **Order and entrance.** Steps like -24, 20 and 2000 times an unknown turn ran out of time. The products are symbols now, and what is said about them
  (a difference of products is the product of a difference, how large it can be, its sign) has queries of its own. Each takes 0.1 s or less.
- **Sums of products.** A turn has `(a + b) * 4433 - b * 15137`, the compiler has `a * 4433 - b * 10704`. Neither solver sees that below a shift.
  `Sums` gives both sides one form: a constant for each part, shifts to the left as products, `(x << 13) | 1024` as a sum, and constants modulo
  2^n where only n bits are used later. Each rewriting is a query as well, so nothing about it has to be believed.

Both solvers prove all blocks of 62 loops with 4, 8 and 16 turns: 186 blocks, 62 orders, 62 entrances, 7,168 queries, about 125 s of solver time in all.

| Full eight-point butterfly | 4 rows | 8 rows | 16 rows |
|---|---|---|---|
| `i16`, records of 18 bytes | 256 queries, 3.4 s | 279, 10.3 s | 397, 10.3 s |
| `i32`, records of 36 bytes | 177 queries, 2.1 s | 209, 4.3 s | 314, 7.3 s |

## What is worth it (`strided_planner.py`)

Elements without neighbours cost the same in a block as in the loop. A gather counts as 5 uops, a stored element as 2 (extract and store), an
inserted one as 2. The loop as it is counts as its operations, but never as more than the instructions that LLVM has for it. `steady` is the quotient
that the arbiter compares with 1.5:

| Loop | Best `steady` |
|---|---|
| `eight32`, all eight points, `i32`, step 32 | 6.73 |
| `eight16`, all eight points, `i16`, step 32 | 3.15 |
| `columns32`, four of eight columns, step 32 | 2.49 |
| `columns16`, four of eight columns, step 16 | 2.32 |
| `turned16`, four of eight columns with less work, step 16 | 1.83 |
| `copies_field` | 1.38 |
| `copies_two` | 1.08 |
| `copies_half` | 0.97 |

No rule mentions copies. The numbers keep them out. These are counts and no measured times.

## Tests (`test_evis_vec_strided.py`)

| Part | What |
|---|---|
| Instructions | the table above |
| Order | a step of 2 or 3 bytes with 4 written gives `(sat, sat)` for `own bytes`, and the plugin refuses such a loop. The same for turns that read what others write, and for steps over 4096 |
| Blocks | all blocks proved. Spoiled ones: a byte written into a gap is `(sat, sat)` for `writes` and `gaps`, and the byte that was there written back is still `(sat, sat)` for `writes`. A gather one byte too far is `(sat, sat)` for `reads`. A gather whose result is its mask is refused |
| Guarded | `[no access, data, no access]`. Steps 6, 12, 16, 24, 32, 64 and 128 in both directions, elements of 1, 2, 4 and 8 bytes, 4, 8 and 16 turns, the first byte at the lower page or the last byte at the upper one. 162 blocks called directly (324 runs) and 1,126 calls of whole rewritten functions (2,252 runs): no fault, and every byte between is as before. Two spoiled blocks show that the harness notices both |
| Whole | rewritten functions against LLVM alone, under `default<O3>` and `lto<O3>`: columns, two streams on top of each other at all kinds of distances, data that ends the loop, blocks that were moved out |
| Planned | contracts, survey, proofs, plan, lowering and results, all with the real library. `adapters.from_x86_ext` and the arbiter read the plan |

An element of 8 bytes does not fit into a step of 6. That one combination is not in the grid.

| Run | Result | Time |
|---|---|---|
| `test_evis_vec_strided.py`, first | 38 of 38 | 63 s, one slot |
| the same, second | 38 of 38 | 50 s, one slot |
| the same, with finished proofs set aside and `EVIS_NO_PROOF_CACHE=1` | 38 of 38, 318 proofs made again | 125 s, two slots |
| `test_evis_vec_plugin.py` on the final C++ source | 29 of 29 | 67 s, one slot |

`EVIS_NO_PROOF_CACHE=1` alone does not make a run fresh: `proofs.known` still reads `target/pare-opt-x86-ext/proofs`. The first two runs took the
block proofs from there. The third did not.

`Planned` alone: 907 queries, `unsat` in both solvers, and 1,290 calls with the results of LLVM alone. `Whole`: 18,440 calls with the same results.

## Limits

- **LLVM is often there first.** It vectorizes most of these butterflies itself. Unless a number of turns is forced, the planner says "LLVM vectorizes this loop
  itself". Only `turned16`, where LLVM found nothing, is planned without force (14.75 uops a turn instead of 24). Whether our blocks are faster than LLVM's has not been measured.
- **A turn is a row here.** In a column pass where one turn does a whole column, the eight written rows are 16 or 32 bytes apart and the step is 2 or
  4. Such a turn writes further than its step, and the check that this track was asked to have refuses that. The tests have the other form: a turn
  does one record and writes its columns, and a block does eight records.
- **Loops that data can end** still refuse gathers. A turn that is never reached could lie in a page that is not there.
- **Frames read gaps.** With a step of 1 to 16 forward, a load may take bytes between two that the turns load. It did before, and the 29 older tests
  need the same text and code. Fewer than 16 bytes lie between, so the page is one that the loop uses. The proof shows that the bytes change
  nothing. LLVM reads them as undefined if another thread writes them.
- **The alignment of the stores is 1.** The summary does not keep the alignment of the original store. 1 is always right, and unaligned stores cost
  the same here within a cache line.
- **The order proof is stricter than the plugin.** A loop that reads what later turns write can be lowered, but `loads of earlier turns` is `sat`, so it
  is never planned.
- A turn of a gather block still ends in scalar stores, so what a block wins depends on the work between load and store.

## For the merge

1. `tools/evis_opt/adapters.py`: `from_x86_ext` passes `outlined=False` for `lanes`. For functions with more than one loop that is no longer true.
   As long as it stays, the arbiter's limit of 160 bytes refuses those blocks although they are outlined. The loops that this was asked for wait
   for that line, and they were not run here.
2. `strided_planner.make` has the interface of `planner.make` and takes only the loops for which `strided_proofs.sparse` is true. `planner.make`
   refuses the ones with gaps. A loop with a long step and no gaps, such as `eight32`, may come out of both, so keep one entry for each loop. The two
   were not run together here.
3. `strided_isa.install()` runs on import and adds the gathers to the executor in `machine.py`.
