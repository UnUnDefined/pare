# WG-G.1: all six Wave G engines in one `libevis.so`

Branch `feat/wg-g1-unified-integration`, on top of `5e19e3b`. Not pushed.

## Result

- All six engines are in `target/evis/libevis.so` and work in a real `evis rustc` compilation: subset scans, cold exits, data-dependent output, bit operations,
  varint decoding, calls inside a turn. So does `seq_parser_bits`, which was dead.
- One Rust program has a loop for each of them. Every loop is planned, proved, lowered and gives the same output as plain rustc.
- The build has no warnings under `-Wall -Wextra -Werror`, and the library exports only `llvmGetPassPluginInfo`.
- The audit findings F-01 to F-07 are closed. Each has a regression test, except F-06, whose key is tested in `Keys`.
- **Dev-84 was not run.** Nothing here says how fast real programs are now.

## Two bugs that only the real driver showed

1. **Every widening scan was refused in real compilations.** The kernel's name is a hash of its printed text. rustc throws away value names and `opt` keeps them, so the
   kernel that was proved had another name than the one in the program. The suite only used `opt` and never saw it. `widenKernel` now prints without names.
2. **`seq_parser_bits` was dead for a second reason.** The arbiter asked for a `pause` that nobody writes. Besides that, `seq.py` never asked the planner for these loops.

## Decisions to check

| Switch | Default | Why |
|---|---|---|
| `EVIS_DYNOUT_COMPACT` | 0 | as asked: filters lose at 5% kept |
| `EVIS_DYNOUT_COPIES` | 1 | as asked. Covers wide copies, copied blocks and `expand` |
| `EVIS_PARSER_BITS` | **0** | **my choice.** `docs/wave_d04_parser_skip_report.md` measured 1.28x more instructions for `http` with it. The arbiter and the engine are ready |

- A value other than 0 or 1 ends the run. All three are read by Dev-84's plan key, which hashes every `EVIS_*` variable that steers a plan.
- `seq_parser_bits` needs `pclmulqdq`, which `x86-64-v3` does not include. The planner now refuses such loops, so a good `seq_parser_run` entry is no longer pushed out by
  one that the plugin skips.
- `short_exit_uops` for `seq_varint_decode` and the other length-first kinds: up to half of a scalar turn, never more than 12 (10 if nested), never less than 2.
  `seq_subset_scan` stays at one test (2), since texts are short more often than not.

## What was done

**Proof cache and instruction rules**

- `proofs.HERE` is every file of `tools/pare_opt_x86_ext` except eight that prove nothing (planners of single families, benchmarks). A new file counts from its first day.
  A test follows all imports of the provers and fails if one is not hashed. Another changes each file and checks that the key changes.
- Keys also have both solver versions, `STRICT_SMT` and `TIMEOUT_MS`.
- All instruction rules are in `machine.py`, all meanings in `turns.py` and `meaning.py`. No module changes another one when it is imported. `VTESTPS`, `VTESTPD` and
  `movzx reg, dh` are there for everybody.
- Operands of commutative float operations are sorted by term. The 4x4 `f64` inverse is proved in seconds. Blocks with gaps use the NaN lemmas too. The stack is 4,088
  bytes everywhere.

**Plan format:** two new kinds, checked the same way in `plan_schema.py` and `evis_plan.cpp`. A test sends the same broken entries to both. `TIE_BREAK` and `kTieBreak` are
unchanged.

**C++:** `evis_vec.cpp` picks the file by the parameter of the entry (`reductions`, `cold`, `dynout`, or none) and refuses an entry that has two of them. Surveys are in
`<survey>/vec/coldexit` and `<survey>/vec/dynout`, and plain `vec` cache keys do not depend on them. `evisVecSourceKey()` covers all `evis_vec*` files.
`evisSeqKernelDigest()` is unchanged: varint entries carry the hash of their kernel, and the widening kernel has its hash in its name.

**Arbiter:** the real `again` and `long` replace `pause`. Reductions reported `short_exit_uops=2` whatever they do in front; they now report what they pay, and a nested
one has to get by with one test. That is how `fst::Node::new` got through (H21, 4.3% more instructions). Whether the loss is gone was **not measured**.
`STEADY_NESTED_OUTLINED` and `_outlined` are untouched.

**Audit of WG-5**

| | Fix |
|---|---|
| F-01 | the fingerprint of every traced callee is in the hashed text of the turn. Tested with `nsw`, `nuw`, `exact`, `disjoint`, `assume`, `!range`, and `memcpy` against `memmove`: an old plan is skipped |
| F-02 | `va_arg` is refused, no unchecked cast |
| F-03 | `noundef_gate` is asked about the caller's loop in `planner.check` and `vec.inside`, and `has_blocks` no longer goes around it. Our plugin leaves such promises out today, so the test writes one into the contract |
| F-04 | a callee may read only what it was given, or constants. **Loops that read a mutable global themselves are not changed**, only callees |
| F-05 | constants are searched to any depth for `inttoptr` |
| F-06 | the simplified second proof in `vec.py` is gone, both solvers get the same question. Settings and solver versions are in the key |
| F-07 | `noduplicate` is refused, `hints.py` looks up the blackboard by the digest of the contract |

**Tests:** the six suites have no copied sources any more. `tools/evis_test_plugin.py` builds and returns the real library, with ASan if asked.
`tools/test_evis_wg_g1_integration.py` is new.

## Limits

- LLVM vectorizes most plain loops with single bit operations by itself. The new operations pay where it cannot, for example behind a call.
- `retain`-like filters larger than the inline limit (306 bytes in the test) are still refused by the arbiter.
- `push32` in the cold suite goes to `seq_vec_prefix`, which scores higher.
- rustc hangs with ASan in front of it, so the sanitizer runs use `opt` on the bitcode that rustc makes.

## Checks

| Suite | Tests | Red |
|---|---|---|
| `test_evis_wg_g1_integration` | 16 | 0 |
| `test_evis_subset_scan` | 41 | 0 |
| `test_evis_vec_coldexit` | 76 | 0 |
| `test_evis_vec_dynout` | 67 | 0 |
| `test_evis_vec_bitops` | 45 | 0 |
| `test_evis_seq_varint` | 24 | 0 |
| `test_evis_summary_engine_wiring` | 28 | 0 |
| `test_evis_arbiter_cli` | 62 | 0 |
| `test_evis_e2_adapters` | 51 | 1 |
| `test_evis_blackboard_router` | 49 | 0 |
| `test_evis_wave_f_soundness` | 40 | 1 |
| `test_imports` | 2 | 0 |
| **all** | **501** | **2**, both also red on the base |

This pass ran on the committed sources, split by class, and a script checked that no class was left out. The questions of all proofs were built again. Solver answers to
identical questions came from the shared solver cache. ASan and UBSan had no complaint, in `opt` with the instrumented library: survey and lowering of the integration
program, and the sanitizer tests of the six suites.

**Red here and in an untouched copy of the base, not fixed:**

| Test | Why |
|---|---|
| `test_evis_e2_adapters` `Dev84.test_the_planner` | `'Run' object has no attribute 'splits'` |
| `test_evis_wave_f_soundness` `Endings.test_a_region_that_is_never_left` | the checker now says "hypotheses are contradictory" where the test wants a yes. Probably the stricter `verify.py` of INFRA-4 |
| `test_evis_seq_fixes_and_cc`, six in `Plans` | `'Run' object has no attribute 'splits'` or `'parts'` |
| `test_evis_vec_plugin` `Survey.test_turns_are_those_of_the_older_plugin` | the same two hashes differ on the base |
| `test_pare_opt_x86_ext`, two tests | `reversed8` is not proved: one question takes Bitwuzla more than its 40 s. The planner of the base refuses it for the same reason (the tests themselves did not finish there). The loop is left alone |

**Neighbouring suites that are green:** `test_evis_seq_plugin` 44, `test_evis_vec_strided` 39, `test_evis_vec_reduce` 23, `test_pare_opt_parsers` 24,
`test_pare_opt_parsers_gate` 14, `test_pare_opt_x86` 28 (1 skipped), `test_pare_opt_x86_ext_ifconv` 16, `test_pare_opt_pixel` 19, `test_pare_x86_audit` 21,
`test_pare_opt_x86_ext_isa` 45 (1 skipped). They ran once. Three of them found something, and only what had failed was repeated after the fix: the audit suite wants every rule of
`binary_check.py` compared with the processor, and `vmovsd` and `crc32`, which moved there, were not (they agree); the harness of `test_evis_seq_plugin` did not know the two new
files (this suite was repeated as a whole); one list in the instruction suite was out of date.

Two tests of `test_evis_arbiter_cli` only run if the kernels of the old plugin are proved here and `EVIS_PYTHON` names a Python with z3. They were run that way and pass.

**Not run:** Dev-84, any timing of real crates, `test_pare_opt_x86_v3_crc`.
