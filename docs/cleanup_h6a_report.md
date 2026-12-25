# H6a: the four old packages are gone

Branch `feat/cleanup-h6a`, based on `73d433c`. Local commits only. No file under `llvm-plugin/`, `tools/evis_opt/`, `tools/evis_cli/` or `tools/evis_bench/` changed.

## What was deleted

| Path | Files | Lines |
|---|---|---|
| `tools/pare_x86_math_synth/` | 16 | 8,680 |
| `tools/pare_x86_model_engine/` | 13 | 7,234 |
| `tools/pare_x86_loopsynth/` | 12 | 3,185 |
| `tools/pare_x86_codec_opt/` | 14 | 3,574 |
| `tools/test_pare_math_ir_rewrite.py` | 1 | 1,346 |
| `tools/test_pare_x86_codec_opt.py` | 1 | 734 |
| `tools/test_pare_x86_loopsynth.py` | 1 | 605 |
| `tools/test_pare_x86_math_synth.py` | 1 | 1,037 |
| `tools/test_pare_x86_model_engine.py` | 1 | 932 |
| together | 60 | 27,327 |

1,305 of these lines live on in three moved files. `git diff -M --shortstat` for the code: 78 files changed, 532 insertions(+), 26368 deletions(-).

`grep` finds none of the four package names under `tools/` any more (without `pare_bench`, which was not opened).

## What moved

- `antt_runner.py` is now `pare_x86_core/antt_runner.py`, unchanged. Six callers point there.
- `lz77_synth.py` and `smt_verify.py` of the codec package are now `pare_x86_core/lz77_copy.py` and `lz77_proof.py`. Only the import between them changed.
- `pare_opt_x86/limbs.py` is new, 127 lines: the 8-limb multiply-accumulate kernel and its proof, and nothing else from `pare_x86_loopsynth`. It assembles to the same 327 bytes as the old code and as `kMulAcc` in the plugin.

## Proof keys

I recorded which files a proof loads and which files its key hashes, before and after.

- **Limb proof:** `prover("mul_acc")` hashes `limbs.py`. The old key left out `detector.py`, which the old code did load. That gap is gone with the package.
- **Copy proof:** `_code()` no longer names the deleted folders. Both LZ77 files are in it through `pare_x86_core/*.py`, and in the local key as well.
- **Plan keys:** `evis_opt/_context.sources()` finds all four files by itself.

**All kernel proofs get new keys once,** because every key hashes all of `pare_x86_core/`. Old proofs are not found again. The first plan after the merge proves them again. Answers of the solvers to single queries are still found, since those keys have only the text of the query. One cost stays: an edit to `antt_runner.py` or the LZ77 files now makes all kernel proofs stale, not only the copy proof.

## Callers and tests

- **`precondition_audit.py`** looks at the kernels that ship: `mul_acc`, `scan`, `crc_fold` and `lz77_copy`. The old 64-bit adder, its list of hypotheses and the old AVX2 search are gone. The old search crashed when the byte it looked for was the last one of a page. The shipped scan is now shown to survive that, on a real loop of httparse.
- **`test_pare_x86_core.py`** uses the shipped kernels. I took over the tests of the moved code from the deleted suites: LZ77 tables, 22 broken LZ77 kernels, the bounded grid, and what counts as accepted by AnTT.
- **`test_pare_opt_x86.py`** works out its one folding constant itself. I checked that it is the same number.
- `evis_test.py` lost its five entries, and the README map its four rows.

What is no longer tested: 32-bit limbs, borrow chains, dot products, and the older CRC and ASCII kernels. None of them ships.

## One bug that was there before

`3a5181f` took the second argument away from `proofs.variables`, but two calls in `coldexit_proofs.py` still passed it. So a block with a table and a cold exit died with a `TypeError`. Two tests of `test_evis_walker_proofs.py` failed on the base commit for that reason, with three errors. I dropped the argument in both places, in a commit of its own.

## Tests

All behind the gate, with `nightly-2026-08-15`. The base numbers are from an untouched copy of `73d433c`.

| Suite | Base | Now |
|---|---|---|
| `test_imports.py`, 263 files, without `pare_bench` and the blind splits | not run | 2 of 2, no import error |
| `test_pare_x86_core.py` | 47 of 47 | 46 of 46 (another set of tests, see above) |
| `test_pare_x86_audit.py` | 21 of 21 | 22 of 22 |
| `test_evis_fast_solver.py` | 43 of 43 | 43 of 43 |
| `test_evis_p11a_planner.py` | 28 of 28 | 28 of 28 |
| `test_evis_walker_proofs.py`, whole | 68 of 70, 3 errors | 70 of 70 |
| `test_pare_opt_x86.py`, full tier | 27 of 28, 1 skipped | 27 of 28, 1 skipped |
| `test_evis_infra5.py` (plan keys) | not run | 34 of 34 |
| `test_evis_infra6.py` (digests by symbol) | not run | 49 of 49 |
| `test_evis_vec_coldexit.py` | not run | 76 of 76 |
| `test_pare_opt_pixel.py` | not run | 19 of 19 |

Two checks beside the suites:

- `proofs.copy()` proves the shipped copy kernel again with the moved code: all 34 parts, 13,779 queries, both solvers, 41 s. Most answers came from the shared cache of single queries.
- Each of the five functions outside of the audit that call the moved AnTT runner ran on a few cases. x86-model agrees with the processor on all of them and refuses every wrong claim.

Not run: Dev-84, and the long suites of `pare_opt_x86_ext` and `pare_opt_parsers`. No code that chooses or lowers a kernel changed, apart from the fix above. That fix can let a cold-exit loop through that used to fail with an error, so Dev-84 should run once after the merge.

## Left over

- **Core code without a user:** `ScanProof` and `CrcProof` in `inductive.py`, the add and subtract forms of `LimbProof`, `llvm_ir.py` and `reference_copy` have neither a caller nor a test now. `llvm_cstr.py`, `features.py`, `elf.embed`, `elf.audit` and `cache.verifier_digest` are only used by their tests. All of them are candidates for the next phase. Taking them out makes all kernel proofs stale once more, so it is cheapest to do it before those are proved again.
- **Comments in C++:** `evis_vec_symbolic.cpp:80` and `pare_x86_ext.cpp:73` still name `pare_x86_codec_opt/lz77_synth.py`. The brief forbids C++ changes.
- **Rust:** `src/bin/pare-llvm.rs` still has the check for the output of the old `loopsynth` pass.
- **README:** the text above the repository map still describes the old passes. `docs/tierA_adx_add_carry_theorem.md` describes a theorem whose files are only in the history now (`73d433c`).
