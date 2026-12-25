# Pixel, LTO and EVIS hardening

Verified locally on 2026-12-25. Branch `feat/fix-pixel-lto-and-evis-opt`, starting from `b7cdcf059260d6efcebcce1a709592dee06c4e51`.

## Fixes

- Pixel proofs retain the lane fit used by generated code and check when a rounding shortcut is valid. Claims that share a label are checked separately. Empty proofs, mismatched code, malformed formulas and missing or malformed solver answers are rejected. Five previously refused kernels now pass both Bitwuzla and Z3.
- Proof keys cover the active instruction rules, decoder and assembler. Timing keys include the plugin sources and build flags. ThinLTO checks the compiler, manifest, lockfile and options before reusing builds, and invalidates old link orders when inputs change. The tools replace shared plans and timing files atomically.
- EVIS checks hint operations, pixel entries, guard parameters and anti-SLP modes, identifies damaged survey rows, and protects source files when filtering pre-link records. The planner requires full version guards. Python still supports round-tripping bare arbiter candidates.
- Clang uses distinct work directories, checks downloads before installation and rejects incomplete timing results. The scheduling tests check longest-first order, initial worker allocation of 3/2/1 and the six-worker ceiling.

## Local verification

| Suite under `tools/` | Passed |
| --- | ---: |
| `test_evis_infra5.py` | 34/34 |
| `test_evis_seq_fixes_and_cc.py` | 27/27 |
| `test_evis_wg0b_dev84_speed.py` | 52/52 |
| `test_evis_pixel_lto_hardening.py` | 54/54 |
| `test_pare_opt_pixel.py` | 19/19 |
| `test_evis_lto_survey.py` | 25/25 |
| **Total** | **211/211** |

No failures, errors or skips. Each suite ran separately in WSL with the following environment and command, where `suite` is a filename from the table.

```sh
export RUSTUP_TOOLCHAIN=nightly-2026-08-15-x86_64-unknown-linux-gnu
export PATH=/home/micah/envs/simd-bridge/bin:/home/micah/.cargo/bin:$PATH
export TMPDIR="$PWD/target/t13" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
unset EVIS_TEST_TIER
python3 tools/evis_slot.py --slots 2 -- /home/micah/envs/simd-bridge/bin/python3 -B "tools/$suite"
```

Four additional checks passed for hint completion, schema round-tripping, hint export and link order alignment. They are excluded from the total.

## Verification limits

`TwoSteps.test_and_was_not_before` passed but printed a planner `TimeoutError` in both full runs and in a separate rerun with `EVIS_PROOF_SECONDS=120`. This negative test disables post-link filtering for one plan comparison. The timeout means the difference could reflect an unfinished proof. The normal-path tests independently confirmed that filtering gives the same plan as the linked module alone and that the cross-crate loop was lowered.

The earlier logs for the separate `test_pare_thinlto.py` suite and its baseline both show 169 surveyed functions where the test expects zero. The x86 plugin registers a fat-LTO survey at `VectorizerStart`. That assertion is outside the owned files and unchanged. The six-suite total excludes it.
