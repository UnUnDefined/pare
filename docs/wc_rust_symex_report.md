# Native symbolic execution and query writing for cold planning

Branch `feat/wc-rust-symex`, base `7df8993`. Work of 2026-12-25.

## Result

| Six programs together | Python | native | factor |
|---|---:|---:|---:|
| Python CPU that is not solving | 912.7 s | 252.1 s | **3.6** |
| of that: x86 execution, terms, query text, processor checks | 742.8 s | 74.6 s | **10.0** |
| wall time with the solver answers known | 1148.1 s | 527.8 s | **2.2** |
| wall time cold, everything empty, 4 workers | 1322.3 s | 1195.7 s | **1.11** |

- **The part that this track is about is 10 times faster, and the whole cold plan is 11% faster.** The difference is solving. In the native cold runs the solver processes take 2983 of 3695 CPU seconds, and the planner waits for them. Only `base32` gains much (231 to 170 s); `crc_frames` and `cgmath_scene` gain 1 to 2%.
- Every query text is the same byte for byte in both modes and every term is the same node of Z3, so both solvers are asked exactly what they were asked before. Plans are the same for all six programs.
- A faster SAT backend now helps the wall time directly, more than any further work on the Python side.

## 1. Where the seconds were

Six programs, each planned alone with one worker. The answers of the solver processes came from an earlier run, so nearly everything that is measured is the time around them. Every Python process was sampled each 5 ms of its own CPU time (SIGPROF), including the workers that prove blocks. Both modes ran at the same time on the same machine and both had the `libevis_accel.so` that existed before this work (it speeds up `canon_smt2`), so the comparison does not count that twice.

    python3 -B tools/evis_accel/plan_bench.py prepare
    python3 -B tools/evis_accel/plan_bench.py run --split base32 --symex 0 --workers 1 --sample --answers CACHE --library LIB --out DIR
    python3 -B tools/evis_accel/plan_bench.py show DIR

| Group | Python, s | share of what is not solving | native, s | factor |
|---|---:|---:|---:|---:|
| b  terms -> text, symbols, numbers, GF(2) identities | 461.6 | 50.6% | 36.6 | 12.6 |
| solving in this process (Bitwuzla and Z3 as libraries) | 273.5 |  | 281.3 | 1.0 |
| a  rules against this processor (check_instructions) | 204.5 | 22.4% | 17.6 | 11.6 |
| c  Layer 1: contracts, laws, guesses, without solving | 102.4 | 11.2% | 108.2 | 0.9 |
| a  symbolic execution of x86, with the terms it makes | 49.3 | 5.4% | 12.0 | 4.1 |
| d  JSON | 48.4 | 5.3% | 50.0 | 1.0 |
| b  other terms of Z3 (specifications, simplify) | 27.4 | 3.0% | 8.4 | 3.2 |
| d  other: files, digests, start of processes | 19.1 | 2.1% | 19.1 | 1.0 |
| all | 1186.2 | | 533.4 | 2.22 |
| without solving | 912.7 | 100% | 252.1 | 3.62 |

The letters are those of the brief: (a) x86 symbolic execution, (b) terms of Z3 and SMT-LIB text, (c) Layer 1, (d) the rest.

What the profile says, and where it differs from the brief:

1. **The symbolic executor itself was never the problem.** `x86sem.py`, `machine.py` and `inductive.py`, with all the terms they make, are one of the small groups. Rewriting the executor in Rust would have gained little and would have made a second model of x86 to trust.
2. **The big groups are readers of terms** (printer, free symbols, numeric evaluation, `affine_zero`), all of them walks over z3-py objects, one call through ctypes for each small question, **and `check_instructions`**, which tries every instruction of the kernels up to 300 times on the processor and works out its formula in Python each time. That second one was not in the brief.
3. **Not all of the "190.9 s of non-SAT Python" was Python.** Layer 1 calls Bitwuzla and Z3 as libraries inside the planner process. The cache counts only what solver processes do, so this solving looked like Python overhead. It is the largest group that is left.

## 2. What was built

    tools/evis_accel/src/z3.rs      the functions of libz3, found in the library that z3-py has already loaded (dladdr + dlopen NOLOAD)
    tools/evis_accel/src/dag.rs     a term as a flat array of typed nodes, operands first, each subterm once; printer, free symbols, affine identities
    tools/evis_accel/src/eval.rs    the same array as a program on numbers of any width, 16 inputs at once for fast_reject
    tools/evis_accel/src/cpu.rs     check_instructions: random state, aimed operands, formulas, one run on the processor, comparison
    tools/evis_accel/src/terms.rs   34 functions of z3-py and 4 of solver.py for plain operands, as built-in functions
    tools/evis_accel/src/py.rs      the CPython 3.12 module, written against the C API by hand
    tools/pare_x86_core/smt_emit.py the switch, the comparison mode, and what takes the place of which Python
    tools/evis_accel/plan_bench.py  the measurements of this report

`rustc` alone, no crates, no warnings, one library (`target/evis_accel/libevis_accel.so`, the one that was there before, now with more in it). `x86sem.py` got two calls: `smt_emit.install()` before it takes names from `solver.py`, `smt_emit.attach()` at its end.

**No second arena.** The brief suggested a hash-consed DAG of bit vectors in Rust with its own SMT-LIB writer. That would make queries that are only equivalent to the old ones, and equivalence would have to be shown for each. Instead the native code reads the terms of Z3 where they lie and makes new ones through the same libz3, with the same calls in the same order. Z3 is still the only place where terms live, so "the same" can be checked exactly: same bytes, same node.

**The flat array** (`Dag` in dag.rs) is what `pare-bv-sat` could start from: `nodes[i]` has operator, sort, and for extractions the bounds; its operands are earlier nodes. Nothing uses it for circuits yet.

    EVIS_RUST_SYMEX=1        native. The default if the library is there or can be built, otherwise 0
    EVIS_RUST_SYMEX=0        the Python reference, not a line of it changed
    EVIS_RUST_SYMEX=verify   both, each answer compared. A difference ends the process (`Differs` is no `Exception`, so no proof can take it for a refusal)

What the native code does not know (functions, floating point, operands that need a conversion, other Z3 contexts where it matters) it leaves to the Python it stands for.

## 3. Why it can be trusted

- **Queries**: byte-identical text, so the caches and both solvers see no difference.
- **`check_instructions`** is part of the evidence for the x86 model, so it got the strictest rule: the same generator (MT19937, bit for bit), so the same random states as in Python. It stops before the first trial that does not agree, and Python repeats that trial and reports it. Six wrong rules (a flipped result bit, `sar` for `shr`, `sub` for `add`, signed for unsigned, wrong lanes, and one that is wrong only when an operand is 0) are found at the same trial with the same message in both modes.
- **Changes are noticed.** The library has the digest of its sources in it, `smt_emit.py` names that digest, and `smt_emit.py` is part of every proof key. In the other direction `REFERENCES` has the digests of the Python that the native code stands for. If someone changes `Printer` in `solver.py`, the native code steps aside and says so until someone has compared the two again.
- **Whole plans in verify mode.** All six programs were planned with every native answer compared with Python: each term, each text, each trial on the processor. No difference, and the same plans as in Python mode. (`base32` needed `EVIS_PROOF_SECONDS=600` for this: with everything done twice, one block passes the normal time limit.)
- **The questions of the cold runs.** The caches of the cold runs hold 15,047 questions in Python mode and 15,045 in native mode. Every question of the native runs is also in the Python runs. The other two are one and the same question of Layer 1, in `crc_frames` and in `cgmath_scene`. The order of Layer 1's questions was recorded in both modes to find out why: in the native run the two questions before it came out of the cache, since another planner process had asked them already, and in the Python run they did not. The solver that Layer 1 keeps in its process then has another history, and it answers the next question itself, which leaves no entry. The head of `solvers.py` describes this effect. The native code has no part in judging contracts (its counters stay at 0 there).

## 4. Before and after

Same runs as in section 1, solver answers known:

| Program | wall before, s | after | factor | CPU before, s | after | not solving before, s | after | factor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base32` | 202.5 | 54.9 | 3.69 | 209.7 | 55.4 | 187.1 | 39.5 | 4.74 |
| `hex` | 141.7 | 52.1 | 2.72 | 146.7 | 52.6 | 131.4 | 34.4 | 3.82 |
| `adler2` | 127.6 | 47.6 | 2.68 | 132.1 | 48.0 | 115.9 | 30.4 | 3.81 |
| `csv_core` | 183.8 | 101.8 | 1.81 | 191.4 | 105.1 | 132.5 | 44.8 | 2.96 |
| `crc_frames` | 241.6 | 143.9 | 1.68 | 253.1 | 148.1 | 169.3 | 56.2 | 3.01 |
| `cgmath_scene` | 250.9 | 127.5 | 1.97 | 263.9 | 133.4 | 176.4 | 46.7 | 3.78 |
| sum | 1148.1 | 527.8 | 2.18 | 1196.9 | 542.6 | 912.7 | 252.1 | 3.62 |

CPU is the planner and the workers that prove blocks. "Not solving" is the sampled part of it without calls that solve something.

Cold, with empty caches for solvers and proofs, four workers, both modes of a program at the same time (inside one ticket for 8 slots; the pair of `base32` had two tickets for 4 slots, started together):

| Program | wall before, s | after | saved, s | factor | Python CPU before, s | after | factor | solver CPU before, s | after | queries before | after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base32` | 231.2 | 170.0 | 61.1 | 1.36 | 285.2 | 94.2 | 3.03 | 475 | 482 | 3034 | 3034 |
| `hex` | 200.3 | 180.1 | 20.1 | 1.11 | 208.2 | 87.0 | 2.39 | 446 | 485 | 2070 | 2070 |
| `adler2` | 199.9 | 182.1 | 17.8 | 1.10 | 177.1 | 77.4 | 2.29 | 472 | 495 | 1861 | 1861 |
| `csv_core` | 191.3 | 172.6 | 18.8 | 1.11 | 252.5 | 157.3 | 1.61 | 419 | 448 | 2462 | 2462 |
| `crc_frames` | 237.8 | 234.3 | 3.5 | 1.01 | 265.6 | 141.4 | 1.88 | 512 | 503 | 2782 | 2781 |
| `cgmath_scene` | 261.9 | 256.6 | 5.3 | 1.02 | 287.2 | 155.0 | 1.85 | 624 | 570 | 2838 | 2837 |
| sum | 1322.3 | 1195.7 | 126.6 | 1.11 | 1475.7 | 712.2 | 2.07 | 2947 | 2983 |

These are single pairs on a shared machine. A difference of 1 or 2% in the wall time of one program is within what such a run varies; the CPU columns are steadier.

## 5. Tests

`tools/test_evis_wc_rust_symex.py`: 36 tests, all passed, about 20 s when the classes run side by side.

| Class | Tests | What it shows |
|---|---:|---|
| Build | 3 | no warnings, the unit tests of the sources, a library from other sources is not used |
| References | 3 | the Python that the native code stands for is unchanged, and what happens if it is not |
| Memory | 5 | 12,000 sessions and 10,000 rounds of terms leave nothing behind, terms outlive their makers, other contexts, valgrind sees no bad access |
| Terms | 5 | each replaced function on random and edge operands: same node, same class, same error |
| Walkers | 6 | texts byte for byte, symbols, affine identities, numbers against Python and against Z3's own rewriter |
| Processor | 5 | all instruction forms (more than 500), same random numbers, wrong rules are found, signals wait |
| Mutants | 4 | 15 right kernels and a memmove `unsat` in both solvers; 29 kernels with a mistake and 10 rewrites without their condition `sat` in both |
| Contracts | 1 | 118 cases of undef and poison in Layer 1, 74 of them wrong: same verdicts in all modes, 0 false proofs |
| Modes | 4 | the switch, any order of imports, a changed native answer is noticed, real kernels in verify mode |

The mistakes in the kernels: another lane width, a wrong shift count, a wrong lane, the other half of `vpclmulqdq`, signed for unsigned and the reverse, signed for unsigned overflow, a flipped bit of a blend mask, an undefined flag, loads and stores that overlap, a store one byte off. The rewrites lack the condition that makes the old value no poison (`nuw`, `nsw`, `exact`, a shift past the width, one poisoned lane, an undefined value that is read twice).

Existing suites, on the final code in a copy with the one-word build fix of section 7:

| Suite | Tests | Failed | Failed on the base |
|---|---:|---:|---:|
| `test_evis_w3_plan_speed.py` | 17 | 0 | |
| `test_evis_vec_cuts.py` | 50 | 0 | |
| `test_evis_fast_solver.py` | 36 | 0 | |
| `test_evis_p11a_planner.py` | 28 | 0 | |
| `test_pare_opt_hints.py` | 38 | 0 | 0 |
| `test_evis_e2_adapters.py` | 51 | 0 | |
| **the six of the brief** | **220** | **0** | |
| `test_pare_x86_core.py` | 39 | 0 | |
| `test_evis_accel.py` | 11 (1 skipped) | 0 | |
| `test_evis_infra4_solver_tail.py` | 11 | 0 | |
| `test_pare_opt_x86_ext_isa.py` | 45 (1 skipped) | 0 | |
| `test_evis_wg0a_discovery_speed.py` | 45 | 1 | the same one |
| `test_evis_walker_proofs.py` | 65 | 1 | the same one |
| `test_evis_prover_hardening.py` | 35 | 3 | the same three |
| `test_pare_opt_x86_ext.py` | 16 | 3 | the same three |

An empty last column means that the suite was not run on the base, since nothing failed. The eight failures were run on the untouched base too and fail there with the same assertions. In the worktree itself, without the build fix, all of `test_pare_opt_hints.py` but one test and two tests of `test_evis_fast_solver.py` fail, because `build_evis.sh` refuses to build.

## 6. Found on the way

- **A proof that was close to its limit.** In the cold Python run the block of `base32` `decode_buf` took 88 s of the 90 s that a wide block may take. A little more load and the plan would silently have lost this loop. In native mode it took 37 s.
- **A signal can make a right instruction look wrong.** The instruction under test runs with its test value in `rsp`, which points into the data page. A signal that arrives at that moment makes the kernel write about 1.5 KB of signal frame there, and `check_instructions` reports a wrong memory. One baseline run for `hex` ended this way (`mov [rdi],rax`, "memory"), most likely because of the sampler of `plan_bench.py`. A stub that takes longer shows it directly: 115 of 999 signals changed the page. This can only refuse a right proof, never accept a wrong one. The native loop now holds signals back; `model_check.py` still has the gap, and two lines with `signal.pthread_sigmask` would close it there.
- **JSON** is one of the larger groups that are left. Each planner parses the same contracts again in `schema.load`. Remembering the parsed file by path, size and time would save most of it. Not my file.

## 7. For the merge

1. `llvm-plugin/build_evis.sh` does not build at the base commit: `evis/evis_seq_bitclosed.cpp` includes `evis/evis_seq_bitclosed.h`, and `H_SEQ` (line 88) does not list it. All tests that need the plugin were run in a copy with that one word added. The owner of `llvm-plugin/` has to add it.
2. After a merge that touches `Printer`, `Symbols`, `Evaluator`, `extract` or the other names in `smt_emit.PARTS`, the native code turns itself off and prints why. Then: `EVIS_RUST_SYMEX=verify`, `tools/test_evis_wc_rust_symex.py`, and put in what `python3 -m pare_x86_core.smt_emit` prints (in `tools/`).
3. All kernel proofs are made once more after the merge, since `tools/pare_x86_core` is part of their keys. Keys also differ between modes 0 and 1, because `machine.functions_of` lists functions of Python and not built-in ones. So proof ids and `plan_sha256` differ between the modes; what is lowered does not.
4. Without `rustc` and without the library everything runs as before, in Python.

## 8. Limits

- CPython 3.12 without debug flags only. On any other Python mode 1 is the same as mode 0.
- While searching for the switch of the proof cache, one search also went through `tools/pare_bench` and showed two lines of `runtime_bench.py` about environment variables, and it listed the name of `test_evis_val_fresh_v4.py`. No program, number or list of a blind split was seen, and nothing here uses them.
- The timings come from a machine that other tracks used at the same time. Pairs ran side by side, so ratios are better evidence than single numbers.
- What is left on the Python side, about 252 s for the six programs: 108 s of Layer 1 (guesses, fingerprints, schema checks, spread over many functions), 50 s of JSON, 37 s of work on questions about blocks: building them, cutting them up, `fast_reject`, text (`parts_of`, `equal_parts`, `narrow` in `pare_opt_x86_ext/proofs.py` are the next candidates), and 18 s of processor checks. No single function is worth native code in the trusted part any more.
