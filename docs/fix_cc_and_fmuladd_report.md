# Track 7: guards for `memcpy` and `memset` in evis-cc, and `llvm.fmuladd` in Engine A

2026-12-25, branch `feat/fix-cc-memcpy-and-fmuladd`, based on `6483c9c`.

1. **The guard gate stays as strict as it was.** Keeping a guard because its copy became `memcpy` or `memset` gives no measurable gain in `cjson_doc` or `tre_regex`, because neither program ever runs these loops. When they do run, with sizes as they occur in practice, the guard costs 1.4% to 5.8% more instructions.
2. **Engine A can now read `llvm.fmuladd` and makes one fused product of it, but no loop gains from this yet.** The lanes are proved by Bitwuzla and Z3 if the contract says `fma`. The planner that is shipped refuses all 7 test loops, because one line in `tools/pare_opt_x86_ext/planner.py` is missing. That file was not mine to change. Until then nothing with `fmuladd` is lowered, so nothing unproved gets out.

## Fix 1: the guard gate

### The question

C5a's gate keeps a guard only if its copy holds a kernel, or vector code that the loop itself does not have. That dropped five guards whose copy had become a library call: two in cJSON (`print_value`, only `memset`) and three in tre (`tre_tnfa_run_backtrack`, only `memcpy`). The rule under test also kept a guard if the copy had become such a call and the loop beside it had not. It keeps exactly these five, and no other guard in the 12 programs of `train_cc` has such a copy, so the rule could not touch the other ten.

### On `train_cc`

`train_cc.py run --mode final --only cjson_doc,tre_regex`, plain / evis, so above 1 evis is better. Both runs gave the same results as the plain programs.

| | strict (kept) | with the rule |
|---|---:|---:|
| cjson_doc, time | x1.277 +-0.019 | x1.272 +-0.010 |
| cjson_doc, instructions | 9,436,563 | 9,413,338 |
| tre_regex, time | x0.992 +-0.021 | x0.978 +-0.029 |
| tre_regex, instructions | 247,625,959 | 247,625,986 |

Plain needs 10,477,136 and 247,626,402 instructions.

The two evis builds against each other, 24 random orders, strict time / time with the rule: cjson_doc x1.004 +-0.021, tre_regex x1.005 +-0.046. No difference can be seen.

- **The guarded copies run 0 times in both programs.** `cjson_doc` prints with `cJSON_PrintUnformatted`, which never indents. `tre_regex` has no pattern with a back-reference, and only those use the backtracking matcher.
- **So C5a's step from x1.245 to x1.229 was not lost work in these loops.** What remains is noise, and where code and strings lie in memory. The 23,225 instructions between the two builds of cjson all lie in glibc's `strcmp` and `strncmp`, whose cost depends on the address of a string.
- **The bar in the spec.** cjson_doc is above x1.24 either way. tre_regex is below x0.995 either way, at x0.992 and x0.978. Both count as flat, and evis changes only 443 of its 247 million instructions.

### Programs that do reach the loops

A small driver calls the same two libraries, 16 random orders:

| | instructions, strict | with the rule | strict time / time with the rule | copies entered |
|---|---:|---:|---:|---:|
| `cJSON_Print`, 2 levels deep | 2,615,931 | 2,655,901 (1.5% more) | x0.979 +-0.046 | 0 |
| `cJSON_Print`, 6 levels deep | 2,918,350 | 2,958,569 (1.4% more) | x0.981 +-0.046 | 0 |
| `cJSON_Print`, 40 levels deep | 5,560,225 | 4,451,428 (20% fewer) | x1.416 +-0.060 | 4,848 |
| tre with a back-reference | 3,119,438 | 3,300,798 (5.8% more) | x0.924 +-0.151 | 0 |

The copy is entered from 32 turns on. cJSON writes one tab per level, and tre copies a few tags per pattern. So the comparisons in front of the loop are normally all that runs. Only JSON that is nested 32 levels deep or more gains. The instruction counts are clear, while the times of the three losing rows are all within the noise.

The rule is therefore not in the code. `useful()` has the reason in its docstring, and the tests hold it: a copy with only `memcpy`, `memset` or `memmove` is dropped, a kernel or a vector loop next to such a call still keeps the guard, and real loops like those of cJSON and tre are compiled and compared with clang.

## Fix 2: `llvm.fmuladd`

### What it means, and who already knew

LLVM leaves open whether `fmuladd` rounds once or twice. On x86 the code generator rounds once if the processor has FMA, and twice if not. Rounding once is always allowed.

| place | `llvm.fmuladd` |
|---|---|
| contract (`src/classify.cpp`) | operation of its own, `fmuladd` |
| laws and both float checkers (`float_laws.py`, `float_independent.py`) | modelled correctly: one rounding or two, nobody says which |
| Engine A (`evis_vec_symbolic.cpp`, `evis_vec_walker.cpp`) | refused before, now `Op::FMA` |
| proof of the lanes (`tools/pare_opt_x86_ext/planner.py`, `Loop.real`) | **a function that nothing is known about, so it never equals the `fma` of the lanes** |

### What changed

- `fmuladd` becomes `Op::FMA` if both the loop's function and the kernel's function have FMA. Without FMA the loop is refused, since the scalar code would round twice there.
- The walker had checked AVX2 but never FMA. A block with `llvm.fma` could therefore have been made for a processor without it, with one library call per lane. That is refused now too.
- Unfused `mul` + `add` is never produced for a `fmuladd`.

### Proofs

Done twice: with the contract rewritten so that `fmuladd` reads `fma` (this is in the tests), and with the missing line itself in a scratch copy of the tree. The proof caches were empty.

| | planner as shipped | with the line below |
|---|---:|---:|
| loops that become lanes (`float` and `double`, sums, early exits, Horner, a negated product) | 0 of 6 | 6 of 6 |
| filter loop of the walker | 0 of 1 | 1 of 1 |

- **Machine code:** 21 proofs for the 6 loops, with 80 questions that both Bitwuzla and Z3 answer with `unsat`, on the disassembled x86-64 bytes and with IEEE-754 rounding.
- **Compiled loops:** the only products in them are fused ones. 198 calls give the same bits as LLVM's own code. In 1,684 of the elements two roundings would have given another number, so an unfused product would have been noticed.
- **Walker:** the filter loop is proved, lowered, and gives the same results.

With the planner as it is shipped, none of these loops is taken. The same loops written with `fma` are all proved. A contract with `fmul` + `fadd` is refused against fused lanes, so the check does see the difference.

### The follow-up for the owner of `planner.py`

Last line of `Loop.real` in `tools/pare_opt_x86_ext/planner.py`:

```python
return on.ieee({"sqrt": "fsqrt", "fmuladd": "fma"}.get(op, op), w, a)
```

- `walker_proofs.py` and `evis_opt/vec` use the same `Loop`, so this one line covers both engines. `evis_contract.cpp` and `verify.py` need no change.
- It is sound: the lanes do one of the two things that LLVM allows. On a processor with FMA it is also what the scalar loop does, so the bits stay the same. The plugin refuses all others.
- Loop proofs in the cache become stale, because the file is part of their key.
- `tools/test_evis_vec_fmuladd.py` stays green with and without the line. `Planned` prints how many loops the planner takes, and asks for both solvers' `unsat` on each of them.
- `evis_vec_coldexit.cpp` still refuses both `llvm.fma` and `llvm.fmuladd`.

### nanoflann

`nanoflann_kdtree` gets no kernel and no speedup. I compiled it with the missing line too, and that does not change it: the only thing applied is still one anti-SLP hint in `main`. The `searchLevel` loops are no longer refused for `fmuladd` in the two engines I changed. The next reasons are:

- data decides between two ways through a loop that has a loop inside
- a call of a function that is defined elsewhere (`addPoint`)
- a turn that always leaves

The leaves hold about 10 points at most, so even a proved kernel would have short runs.

### `train_cc`, old plugin against new

All 144 objects of the 12 programs are the same bytes with the old plugin and the new one, when both compile the sources from the same path. The same 52 plan items are applied and the same guards stay. So nothing regresses, and nothing gains either. (Three lock files name a hint differently. That name is a hash that includes the random name of a temporary folder.)

## Two claims in the spec that did not hold

- Rust's `mul_add` gives `llvm.fma`, not `llvm.fmuladd`, and Engine A handled that already. `fmuladd` comes from C and C++, where clang contracts `a * b + c` within one expression.
- `cjson_doc` did not lose a faster loop when its two guards were dropped. It never runs those loops, see above.

## Tests

| suite | result |
|---|---|
| `test_evis_cc_guard_gate.py` | 35 passed |
| `test_evis_vec_fmuladd.py` (new) | 14 passed |
| `test_evis_vec_walker.py` | 35 passed, the timing class alone |
| `test_evis_vec_plugin.py` | 29 passed |
| `test_evis_h1_ir_parity.py`, `test_evis_h1_soundness.py` | 8 and 18 passed |
| `test_evis_walker_proofs.py`, `test_evis_infra5.py` | 70 and 34 passed |
| `test_evis_wave_f_soundness.py` | **39 of 40 passed, 1 is red and was red before** |

- **The red test** is `Endings.test_a_region_that_is_never_left`. It fails the same way on `6483c9c`, 3 of 3 times. The region's own check says "hypotheses are contradictory" where the test expects it to pass. It has nothing to do with this branch, and somebody should look at it.
- **Build:** no warnings under `-Wall -Wextra -Werror`, and only `llvmGetPassPluginInfo` is exported.
- **Not run:** Dev-84, `tools/evis_test.py`, and `train_cc` timings for the ten programs whose objects did not change.
