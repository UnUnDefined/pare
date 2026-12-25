# Wave 3 Track 1: unrolled rows of big numbers, now in production

Date: 2026-12-25. Branch `feat/w3-t1-limbs`, based on `3354f5f`. Engine B of `libevis.so`, its prover, planner and cost model.

## Verdict

**The unrolled rows now fire in the normal pipeline. `bls_curve` needs 1.32 times fewer instructions (34,929,254 to 26,481,333) and runs about
1.14 times as fast, with the same checksum. `mbedtls_verify` does not change at all, and this track cannot change it. `num_bigint` is as before.**

Read this before quoting the numbers:

- **`mbedtls_verify` stays at x1.00, and no unrolled row fires there.** The brief expected the 8-limb body of `mbedtls_mpi_core_mla` to be hot. P-384 has 6
  limbs, so this body runs 0 times: all 33,510 calls go through the one-limb tail loop. `mbedtls_mpi_core_sub` is a one-limb loop too. The 8-limb row
  is found and proved, and then refused by price (1.04x, 1.5x needed).
- **C rows that do pay fire in production on my own test functions**, through `evis-cc`. No open C program that gains from them is known to me.
- **The time of `bls_curve` is less sure than the count**: 11 rounds in turns on one core, with some other load on the machine. Fastest round x1.135, median x1.158.
- **`G1Projective::double` (8% of `bls_curve`) is still refused.** Its contract is not complete: it calls `ConstantTimeEq::ct_eq`, which ends in the volatile read of
  `subtle::black_box`. This is the biggest gain left here.
- **Two suites stay red.** One needs a one-line edit in a file that I do not own. The other fails the same two tests on the base commit. See "Tests".

## What was broken and what is there now

| Before | Now |
|---|---|
| `make_unrolled` was called only by its test | `planner.make` plans rows and loops together, and `seq.py` asks for both |
| Refused rows left no trace | Each one is a line in `planner_refusals`, with a stage and a reason. Rows that the plugin found and nobody planned are reported as well |
| The adapter dropped `unrolled`, `limbs` and `mode` | They reach the plan and the lowering |
| Rows were priced like a loop with a guard (entry 28, 32 turns) | One "turn" is all rows of the region once, entry 0. Looped `seq_limbs` cost what they did |
| Only `i128` carries, all rows of a function with one width | 3 to 8 limbs, each row with its own width, three ways to write a carry |

**The survey names the instructions, and the proof is about these.** The plugin says for each limb which instructions make the product, the sum and the
carry. Python looks up the same instructions in the Layer 1 contract, compares the opcode at each position, and proves their formulas. So
there is no second pattern matcher that could disagree, and the prover does not need to know an idiom.

**Three ways to write a carry**, for multiply-accumulate and for subtraction: 128-bit arithmetic with `lshr 64`, compares (`icmp`), and
`llvm.uadd.with.overflow` or `llvm.usub.with.overflow`. They become `mulx`/`adcx`/`adox` or one `sbb` chain:

| Function (6 limbs) | Instructions before | after |
|---|---:|---:|
| `bls12_381` `Fp::mul` | 490 | 351 |
| `bls12_381` `Fp::square` (rows of 3, 4, 5 and 6 limbs) | 440 | 337 |
| C, 6 x 6 limbs with compares | 241 | 162 |
| C, subtraction with compares | 49 | 21 |
| C, subtraction with `__int128` | 52 | 21 |

LLVM already makes one `sbb` per limb of `llvm.usub.with.overflow`. Those rows are proved and then refused by price (1.00x). Rows whose
accumulator is in memory save at most about 1.2x, so they are refused by price as well.

**A soundness hole of Wave 2C is closed.** If limbs were loaded in another block, the kernel read them again at the row, and only stores in the
row's own block were checked. A write in between gave a wrong result. Now each write in the function is checked (`test_limbs_that_were_read_long_before`).

## The proofs

Everything below is proved in both Bitwuzla and Z3, on bytes that were assembled and disassembled again. The limit was 200 ms.

| Limbs | Multiply-accumulate, slowest | Subtraction, slowest | Wave 2C kernels and composition, slowest |
|---:|---:|---:|---:|
| 3 | 21.9 ms | 14.5 ms | 18.2 ms |
| 4 | 30.7 ms | 18.5 ms | 27.3 ms |
| 5 | 37.7 ms | 26.1 ms | 44.1 ms |
| 6 | 46.6 ms | 31.5 ms | 46.0 ms |
| 7 | 53.6 ms | 32.2 ms | 93.5 ms |
| 8 | 52.1 ms | 31.3 ms | 116.2 ms |

- **137 proofs with 1,130 questions, all `unsat` in both.** Products are symbols that are only known to be at most `(2^64 - 1)^2`. Limbs, the carry that comes
  out, saved registers, memory bounds and overlapping areas are part of it.
- **42 whole compiled functions** are proved too, with the registers that LLVM chose. The slowest took 32 to 37 ms.
- **Undef and poison:** the `noundef` gate is asked for each row. A limb that may be undef is accepted only where the plugin freezes it.
  Undef made inside a row refuses the row.
- **Rows in memory** also have to have their limbs side by side at the same address for reading and writing. That is proved from the contract.

| Wrong on purpose | How many | Bitwuzla, Z3 |
|---|---:|---|
| Kernels: wrong flag, dropped or added carry or borrow, neighbouring limb, store before the last read, areas that overlap by two limbs | 228 | sat, sat |
| The 8 mutants of Wave 2C | 8 | sat, sat |
| Surveys that lie: limb of the next step, exchanged sides, wrong sign, a carry from nowhere | 282 | sat, sat |

Broken C functions, undef limbs, and buffers that may overlap are refused, each with a reason.

**What the proof does not cover:** the second pass of the plugin finds the rows again. It has to be the same module (hash), and it tries old and
new code on edge cases and 512 random inputs, but this step has no proof.

## Live runs

`val_fresh_v2.py` refuses builds with evis on purpose. I did not change that. A small script of my own built only the two workloads named in the
brief, with only the crate `bls12_381` and the files of mbedtls going through evis. No other workload of that set was built with evis or measured.

| Workload | Instructions, plain | With evis | | Same result |
|---|---:|---:|---:|---|
| `bls_curve` | 34,929,254 | 26,481,333 | x1.319 | yes, `c02c39ac0bdce22a` |
| `mbedtls_verify` | 20,970,870 | 20,970,870 | x1.000 | yes, `c2a41b4a68179b0b` |
| `num_bigint` (`dev84.py --only`) | 58,917,765 | 44,425,283 | x1.326 | yes, `35210` |

- **`bls_curve`**: 28 `seq_limbs` entries in the plan, 28 lowered, 0 skipped. `Fp::mul` (65% of the program) is x1.40, `Fp::square` x1.31,
  `G1Projective::add` x1.29, `G1Projective::double` x1.00.
- **Refused in `bls12_381`:** 19 functions with an incomplete contract (8 call `black_box`, 5 `ct_eq`, 3 a loop in `mul_by_x`, 2 an `invert` that is itself
  incomplete, 1 is too large), 3 by price (1.44x, 1.46x and 1.49x, 1.5x needed),
  1 row where contract and survey name different instructions, 1 row with a value that the contract does not know.
- **`num_bigint`**: byte for byte the same program that another worktree built and measured before this one existed. So the looped kernel did not regress.
  Both `seq_limbs` loops are lowered. Its time (x1.174) comes from that earlier measurement.

## The cost model

The table `ROW_LIMB` in `adapters.py` says how many instructions LLVM needs for a limb. It is fitted over 84 functions, 48 of them from `bls12_381`, with a mean
error of 11%. `bls12_381` is therefore not a blind test of the prices. A test counts instructions in my own functions again and fails above a mean error of 12%.

## Tests

`libevis.so` builds with `-Wall -Wextra -Werror` without a warning, as Release and with ASan and UBSan.

| Suite | Result |
|---|---|
| `test_evis_w3_unrolled_limbs` (new) | 28 of 28, with the production path for C and Rust and the run under ASan and UBSan |
| `test_evis_limbs_unrolled` (Wave 2C) | 13 of 14, see below |
| `test_evis_seq_plugin` | 44, 1 of them skipped |
| `test_evis_e2_adapters` / `refusal_diagnostics` / `infra5` | 51 / 20 / 34 |
| `test_evis_engine_b_planners_hardening` / `seq_bitbuf` / `cpp_fuzz_hardening` | 55 / 25 / 54 |
| `test_pare_opt_x86` / `test_evis_tcb_h2b` | 28 (1 skipped) / 21 |
| `test_evis_arbiter_cli`, `infra6`, `seq_fixes_and_cc`, `wave_f_soundness` | green, run class by class |
| `test_evis_wg_g1_integration` | 15 of 17, the same 2 fail on the base commit (`moved_again`) |
| `test_evis_plugin_core` | does not link, with the same error on the base commit (its stub engines lack `lowerUnrolledLimbsFunction`) |

The brief names `test_evis_w2c_limbs_unrolled.py` and `test_evis_opt_plan.py`. Neither exists. I ran `test_evis_limbs_unrolled.py` for the first, and the planner and
arbiter suites above for the second. The whole Dev-84 set was not run.

## For the merge

1. `tools/test_evis_limbs_unrolled.py`, `test_plugin_asm_matches_python_byte_for_byte`: it expects the widths `[4, 6, 8]`. The plugin now has `[3, 4, 5, 6, 7, 8]`. One line.
2. `test_evis_plugin_core` needs a stub for `evis::seq::lowerUnrolledLimbsFunction`. That is older than this track.
3. Contracts have to be taken with `locs` in `EVIS_CONTRACT_FLAGS`, as production does. Without it no row gets into a plan, and `planner_refusals` says why.

## What could come next

- A summary for `subtle::black_box`, which stands behind `G1Projective::double` and up to 14 more of the refused functions.
- For `mbedtls_verify`: a looped kernel for one-limb subtraction with borrow, and the reason why the tail loop of `mbedtls_mpi_core_mla` "may be undef". Both are work
  on the looped planner, not on rows.
