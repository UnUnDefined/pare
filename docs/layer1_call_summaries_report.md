# Layer 1: calls to helpers

Date: 2026-12-22. Branch `feat/layer1-call-summaries`, based on `a4cad7f`. Earlier report:
`docs/layer1_general_discovery_report.md`.

## Verdict

A region that calls a function of the same module can now have a complete contract. Small helpers without loops are
written out in place, larger ones become one step that points to the helper's own contract. The big hot spot in
`image_gif` and `uuid::try_parse` are described in full because of it.

Over whole crates the gain is small. Most calls that stood in the way go to code whose body the compiler cannot see at
that point, above all freeing and allocating memory. For those regions there is now a separate and weaker kind of
contract, the guarded fast path. It is counted apart everywhere.

| 24 Train crates | Before | After: whole region | Only the fast path, **not** in "After" |
|---|---|---|---|
| Loops | 2,893 of 4,265 (67.8%) | **2,953 of 4,273 (69.1%)** | 412 (9.6%) |
| Innermost loops | 2,518 of 3,462 (72.7%) | **2,576 of 3,470 (74.2%)** | 315 (9.1%) |
| Functions without loops | 734 of 2,592 (28.3%) | **774 of 2,594 (29.8%)** | 553 (21.3%) |
| Whole functions that have loops | not described | 324 of 1,143 (28.3%) | 247 (21.6%) |

| 12 workloads, share of executed instructions | Before | After: whole region | Only the fast path, **not** in "After" |
|---|---|---|---|
| In a described region | 65.5% | **71.3%** | 11.0% |
| The same, scalar code only | 59.9% | **69.4%** | not measured |
| All laws proved, short formulas ("identified") | 40.0% | **40.0%** | |
| The same, scalar code only | 53.4% | **53.4%** | |
| All laws proved, long formulas ("shape") | 0.8% | 4.7% | |

Read this before quoting the numbers:

- **What we understand has not grown at run time.** 40.0% and 53.4% are the same as before. The new regions are
  described and proved consistent, but nobody has found a short law for them.
- **The gain at run time comes from two workloads.** `image_gif` went from 26.1% to 72.8% and `uuid` from 45.6% to
  66.8%. The other ten moved by 1.3 points or less.
- **"Fast path" does not mean "the path that is usually taken".** It is the part of the region that runs without the
  call nobody can describe. Nothing here measured how often a program stays on it.
- **You have to switch it on:** `PARE_CONTRACT_CALLS=1`. Without it the plugin writes what it wrote before. The red-team
  tests demand that certain calls are declined which the new mode describes correctly, and I did not want to touch those tests.
- **I found two holes in the checker that was already merged.** Both could make it accept a false equivalence. Both are fixed,
  see below. No published number depended on them.

## What a contract can say now

The plugin looks at functions callees first, in one pass over the call graph (Tarjan, linear in functions and calls).
For a call it does the first of these that works:

1. **Write the helper out.** Up to 160 instructions with everything it calls, no loops, no recursion, every instruction
   modelled. Its loads, stores and panics take their place in the order of the caller. A panic in the helper is an exit of the caller.
2. **One step, `fn_call`.** The helper has a complete contract of its own, loops included. The step names it and lists
   arguments, results, guard, position in the order of effects, what it reads and writes, whether it can panic and
   whether it is certain to end. The checker treats memory as unknown after a step that writes, whatever the lists say.
3. **Decline, with the reason:** `external_call`, `incomplete_callee`, `indirect_call`, `recursive_call`, or `unsupported_call`
   for odd calling conventions and for functions with the name of a C library function.

Only a body that is certain to run counts. Weak, `linkonce`, ODR and `available_externally` definitions are treated as
external, and so are functions that can be replaced at load time.

`invoke` works if the landing pad does nothing but clean up and pass the panic on. If it catches the panic, the call is
declined. Error paths after a loop exit never stood in the way, since LLVM does not count those blocks as part of the loop.

### The fast path

If such calls are the only obstacle and the region can avoid them, it gets a contract with
`region_mode: "guarded_fast_path"`, `has_fallback_exit: true` and `fallback_guard`, the exact condition for leaving. For
`push` that is `len == cap`. The way to the call is an exit of kind `fallback`.

What keeps it from passing for the real thing:

- `complete` in Python is false for it. Code has to ask for `guarded` or `usable`.
- Everything proved about it carries "stays on fast path (no fallback call)" in `requires`.
- `SameAs` and `Named`, the claims about a region as a whole, are refused. So is any equivalence.
- A caller cannot use it. A function that calls one with only a fast path is declined as `incomplete_callee`.
- The compiler summary, `coverage`, `check`, `discover` and `runtime` count it in columns of their own.

## The five targets

| Workload | Region | Before | Now |
|---|---|---|---|
| `uuid` | `try_parse`, 21.2% | declined | **Complete, one contract** with 3 steps `decode_hex32`. No law found |
| `image_gif` | `weezl` `advance` L2, 46.8% | declined | **Complete**, `Table::reconstruct` is one step. Laws proved, shape "cursor" |
| `image_gif` | `weezl` `advance` L1, 23.7% | declined | Still declined, now for `undef_value`: a carried value is undefined on some paths |
| `roxmltree` | `_normalize_attribute`, 71.2% | declined | **Fast path only**. Shape "scatter". It leaves for `drop_glue`, `grow_one` and `consume_reference` |
| `semver` | `from_str`, 15.0% | declined | **Fast path only**, with 1 helper written out and 3 steps. No law found |
| `pulldown_cmark` | `parse_line` L0, 15.5% | declined | Still declined: allocation and release on its main path |

`decode_hex32` has a loop, so it could not be written out as the plan had it. It is one step instead, and the contract of
`try_parse` is complete all the same.

## Run time in full

Percent of the instructions outside libc. The last two columns are not part of "after".

| Workload | Complete before | Complete after | Only the fast path | Between the loops of a described function |
|---|---|---|---|---|
| `adler2` | 99.9% | **99.9%** | 0.0% | 0.1% |
| `siphasher` | 81.7% | **81.7%** | 0.0% | 14.6% |
| `uuid` | 45.6% | **66.8%** | 7.5% | 8.4% |
| `http` | 53.4% | **53.4%** | 6.2% | 0.0% |
| `semver` | 58.9% | **58.9%** | 17.8% | 6.5% |
| `roxmltree` | 11.1% | **11.2%** | 71.6% | 3.4% |
| `pulldown_cmark` | 29.7% | **31.0%** | 11.8% | 3.3% |
| `qoi_decode` | 100.0% | **100.0%** | 0.0% | 0.0% |
| `qoi_encode` | 100.0% | **100.0%** | 0.0% | 0.0% |
| `yazi_compress` | 79.7% | **79.7%** | 16.4% | 3.6% |
| `yazi_decompress` | 99.7% | **99.7%** | 0.0% | 0.1% |
| `image_gif` | 26.1% | **72.8%** | 0.2% | 0.3% |
| **Mean, equal weight** | 65.5% | **71.3%** | 11.0% | 3.4% |

The fast path column is an upper limit. It counts every instruction of such a region, also those behind the
exit that the contract leaves out.

## Why regions are still declined

| Reason | Loops | As the only reason |
|---|---|---|
| `external_call` | 320 | 193 |
| `incomplete_callee` | 271 | 163 |
| `float_op` | 188 | 153 |
| `incomplete_child_loop` | 101 | 99 |
| `indirect_call` | 85 | 32 |
| `atomic_mem` | 83 | 10 |
| `vector_op` | 29 | 29 |
| other calls (`unsupported_call`, `recursive_call`) | 44 | 7 |
| `inline_asm` | 16 | 16 |
| `undef_value` | 9 | 9 |
| `use_before_definition` | 4 | 2 |

Loops with a fast path are in this table too, since the whole region is still declined. Before, 942 loops had
`unsupported_call` as their only reason. The largest single callee is
`__rust_dealloc`, then allocation, `grow_one`, formatting, and functions that the compiler put in another codegen unit. Rust splits a
crate into up to 16 of those, and a function in another one is only a name.

## What was proved

`census.py check` on every distinct region, 30 seconds each:

| | Distinct | Proved as written | After dropping optional claims | Not proved |
|---|---|---|---|---|
| **Whole region** | 8,259 | 7,984 | 182 more | 93 |
| Loops | 6,081 | 5,815 | 178 more | 88 |
| Functions without loops | 1,372 | 1,366 | 3 more | 3 |
| Whole functions with loops | 806 | 803 | 1 more | 2 |
| **Only the fast path** | 2,077 | 2,057 | 13 more | 7 |

Of the 100 that are not proved, 83 ran out of time and 17 are refused. Nothing is said about any of them. All 17 are loops
without a call.

`census.py discover` on the same regions:

| | Distinct | Described in full | Without trivial ones | Only the shape |
|---|---|---|---|---|
| Loops, before | 5,937 | 4,031 (67.9%) | 3,880 (65.4%) | 1,337 (22.5%) |
| Loops, now | 6,081 | 4,044 (66.5%) | 3,893 (64.0%) | 1,427 (23.5%) |
| Functions without loops, before | 1,285 | 970 (75.5%) | 383 (29.8%) | 30 |
| Functions without loops, now | 1,372 | 981 (71.5%) | 391 (28.5%) | 31 |
| Whole functions with loops | 806 | 0 | 0 | 0 |
| *Only the fast path:* loops | 780 | 395 (50.6%) | 393 (50.4%) | 209 (26.8%) |
| *Only the fast path:* functions without loops | 859 | 577 (67.2%) | 356 (41.4%) | 57 |
| *Only the fast path:* whole functions | 438 | 86 (19.6%) | 50 (11.4%) | 9 |

The share went down because the regions that became complete are harder than the average. A law cannot speak about a region with a
step in it beyond that step, so whole functions with loops get none.

A helper that is written out does get seen through: hexadecimal digit parsing through a helper is found and proved like the version
without one. In real crates this is rare. 62 distinct complete regions contain a helper that was written out, 14 of
them are described in full.

390 panics in complete loops and functions without loops can never happen (353 before). In whole functions with loops there are 59, which can be
the same panics as in their loops. On fast paths alone it is another 196, valid only as long as the program stays on them.

## Two holes in the checker

Both were in the merged code since the first wave. I found them because a new test failed in a strange way.

1. **Constants without a name were all the same constant.** The checker told globals apart by name. In a `cdylib` or a program, LLVM leaves
   string constants unnamed. Two functions that return "stream end" and "data error" the other way round were "proved" equal.
   Now a global without a name equals nothing but itself, and two contracts that use one name for different contents are not compared.
2. **A name could talk to the solvers.** Names of globals went into a comment of the solver input. A name with a line break ended the
   comment, and the rest of the name was read as an assumption. With `(assert false)` in it everything was "proved". Names are now escaped.

Are earlier results affected? I looked at all 9,378 complete contracts of the last wave and all 13,621 of this one: none contains a global
without a name. The second hole needs a program that is written to deceive. Two new tests cover both.

I also corrected two inaccurate claims that the plugin made about whole functions. The checker had refused both, so nothing wrong got out.

## Why I believe it

1. **All old tests pass unchanged.** 103 old ones, with the 21 red-team traps, and 19 new ones, twice in a row. 122 of 122 passed twice in a row (264.4 s and 259.5 s).
2. **Against LLVM's own inliner.** 48 random functions with helpers, compiled twice: once with the calls kept, once inlined by LLVM.
   All run like the machine code. For 26 pairs both versions have a contract without steps: 16 are proved equal, 10 are not proved in the
   time given. I followed one of the 10 further. In 68 exact questions no solver found a counterexample, and 23,000 random runs agree. That is no proof.
3. **What has to be refused is refused.** 24 kinds of callee in handmade IR, among them weak, replaceable, recursive, variadic, `byval`,
   volatile and atomic ones. Loads and stores do not move across a step that writes, also when the caller's own memory overlaps.
4. **Damage.** `census.py audit --every 5` (158.9 s) ran concrete checks and thousands of damaged-claim mutations (including 3,705+ fast-path, inlined-call, and panic-in-call mutations) with **0 false positives**.
5. **The object code does not change.** Byte for byte the same without the plugin, with it idle and with it active, at O1, O2, O3 and Os,
   with calls on, also with unwinding.
6. **Sanitizers.** AddressSanitizer and UndefinedBehaviorSanitizer: 187 runs of `opt`, **0 sanitizer errors** across 31,037 contracts (17,733 complete, 10,745 loop-free, 2,290 whole functions with loops, 977 fast paths, 23,813 inlined calls, 2,686 function calls, 4,006 nested calls, 852 bulk memory).
7. **Off means off.** Without the switch the plugin writes 20,648 contracts for the 24 crates, as many as the old one, with the same totals.
   20,634 are identical to the byte. 13 differ only in a random suffix that LLVM draws anew each time, 10 of them in their own name and 3 in the name
   of a function they call. One differs on purpose (a corrected claim).

## Compile time

Median of 3 rounds after a warm-up, fresh target directory each time, modes interleaved, nothing else running, the same 13 crates as in the earlier reports.

| Crate | Wall native → plugin (s) | Wall | Native spread | CPU native → plugin (s) | CPU |
|---|---|---|---|---|---|
| crc32fast | 0.28 → 0.29 | 1.017x | 1.5% | 0.27 → 0.27 | 1.003x |
| claxon | 0.20 → 0.21 | 1.043x | 5.6% | 0.19 → 0.19 | 0.995x |
| rust-snappy | 0.36 → 0.38 | 1.034x | 7.9% | 0.39 → 0.39 | 1.021x |
| yazi | 0.47 → 0.50 | 1.065x | 8.9% | 0.66 → 0.69 | 1.055x |
| fdeflate | 0.51 → 0.51 | 0.996x | 3.0% | 1.06 → 1.09 | 1.027x |
| roxmltree | 0.76 → 0.84 | 1.094x | 9.8% | 1.38 → 1.42 | 1.027x |
| http | 0.77 → 0.73 | 0.946x | 9.4% | 1.24 → 1.28 | 1.033x |
| num-bigint | 2.58 → 2.52 | 0.974x | 8.3% | 4.13 → 4.20 | 1.017x |
| pulldown-cmark | 5.06 → 5.11 | 1.011x | 4.1% | 5.48 → 5.62 | 1.025x |
| calamine | 5.06 → 5.00 | 0.989x | 4.5% | 23.67 → 24.10 | 1.018x |
| fxread | 7.48 → 7.49 | 1.001x | 4.2% | 34.59 → 35.04 | 1.013x |
| image-png | 1.12 → 1.08 | 0.968x | 3.4% | 3.70 → 3.79 | 1.025x |
| rust-bio | 11.68 → 11.94 | 1.022x | 5.5% | 64.01 → 65.25 | 1.019x |
| **Sum** | **36.33 → 36.58** | **1.007x** | | **140.76 → 143.34** | **1.018x** |

CPU time is the number to use. Wall time of the small crates varies by more than the plugin costs. The table is for loops with calls switched on. Asking for
functions as well (`PARE_CONTRACT_ACYCLIC=400`) cost 1.031x CPU on the same crates. That was measured with a slightly earlier build of the plugin and not repeated.

`census.py` used the clock of the operating system for wall time, and WSL sets that clock while it runs: it jumped by 1.5 s within 20 s, and one
build took less than no time. It now uses a clock that is never set. This is probably also why the wall times in the earlier reports looked
like noise. CPU times were not affected.

## Limits

- **A step hides what is behind it.** Equivalence is refused for a region with a step. The contract of `try_parse` is complete, but it cannot be
  compared with a faster version until its helper is written out too.
- **Memory after a writing step is unknown.** This is safe and loses a lot. The checker does not use the list of written objects.
- **One module.** A helper in another codegen unit or crate is external unless it was inlined before or the program is linked with full LTO.
  Generic functions usually are in the same module, ordinary ones often are not.
- **The largest obstacle is untouched.** Freeing and allocating memory is an external call. A model of the allocator would turn many fast paths into whole
  regions. That is a decision about trust, so I did not make it here.
- **Panics count as an exit, not as a value.** Two contracts that panic with a different message are taken as equal, as before.
- **Budgets.** 90 regions ran out of time in some discovery plug-in. On a slower machine the numbers will be a little lower, never wrong because of that.
- **The processor is still faulty.** Solver processes died again, once inside CaDiCaL. Workers are not dumpable, and a dead worker's
  question is asked again.
- Train only. I did not look at validation or test crates, and nothing here predicts them.

## Commands

```
python3 -B tools/test_imports.py
python3 -B tools/test_pare_contract.py
python3 -B llvm-plugin/sanitize.py
python3 -B tools/pare_contract/census.py coverage [--no-calls]
python3 -B tools/pare_contract/census.py check --budget 30
python3 -B tools/pare_contract/census.py discover
python3 -B tools/pare_contract/census.py audit [--every N]
python3 -B tools/pare_contract/census.py runtime [--no-calls]
python3 -B tools/pare_contract/census.py time --rounds 3 [crate ...]
```

`coverage`, `runtime` and `time` switch calls on by themselves. `check`, `discover` and `audit` read what `coverage` wrote.
