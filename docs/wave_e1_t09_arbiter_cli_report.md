# Wave E.1, Track 9: cost arbiter, `evis.plan.v1` and the `evis` command

Branch `feat/e1-arbiter-cli`, based on `wave-d-complete` (9abe5ac). Only new files. Nothing in `tools/pare_*`, `llvm-plugin/` or `src/` was edited.

## Result

- The arbiter, the plan format, the adapters for the six older planners and the three commands work.
- `libevis.so` does not exist yet, so nothing here has run with it. The full way (survey, proofs, arbiter, signed plan, second pass, lock file) was tested with the Wave D plugins as a stand-in, once through Cargo and once through `evis-cc`. In both, a CRC-32C loop became the CRC32 instruction and the results stayed equal.
- No speed was measured in this track. The costs that feed the gates are instruction counts and, for the scalar loops, estimates.

## What is there

| File | What it does |
|---|---|
| `tools/evis_opt/plan_schema.py` | `canonical_json`, `sha256` of entries and plan, `build_plan`, `verify_plan`, `read_plan`, HMAC |
| `tools/evis_opt/types.py` | `CostVector`, `LoopFacts`, `OptCandidate`, `ArbiterDecision`, `ArbiterResult` |
| `tools/evis_opt/arbiter.py` | five gates, one winner per loop, nesting, hints, writer of `evis_plan.json` and `evis_plan.proofs.json` |
| `tools/evis_opt/adapters.py` | older plans to candidates, one unified plan, and the winners back to the older plugins |
| `tools/evis_cli/driver.py` | two passes around one rustc, choice of the plugin, lock file, audit |
| `tools/evis_cli/cc.py` | drop-in for clang 23 |
| `tools/evis_cli/main.py`, `cache_cmd.py` | the subcommands |
| `bin/evis`, `bin/evis-cc`, `bin/evis-c++` | the programs. The last is a link to the second |

```
RUSTC_WRAPPER=/path/to/bin/evis cargo build --release
evis build --release [--report] [--strict] [--align64] [--no-cache]
evis plan-verify evis_plan.json
evis audit target/release/app
evis cache status | clear | prune
CC=/path/to/bin/evis-cc CXX=/path/to/bin/evis-c++ make
```

`evis bench` and `evis census` hand over to other programs of the repository. `tools/evis_bench/dev84.py` is not on this branch, and `evis bench` says so and ends with status 1. It refuses the blind splits.

## The plan

The keys, the order of the sections, the arbiter block and the formula of `plan_sha256` are the frozen ones. I compared them with `evis_common.h` in the header track's worktree (not committed when I read it): the formula, the canonical text, the names of the digests and the variables of the plugin agree.

Points for the C++ loader:

- A known text with its digest is in `Schema.test_canonical_text`. DEL is written `\u007f`, `/` stays as it is, characters above U+FFFF are surrogate pairs, keys are sorted by code point.
- Refused: floats, integers beyond 64 bits, lone surrogates, duplicate keys.
- `plan_sha256` does not cover the `arbiter` block. It also stays the same when an entry moves over the border between two neighbouring sections. `verify_plan` closes both by checking the block and the fields of each section. The C++ loader should do the same.
- The keys of the plan are frozen, so the HMAC is in `evis_plan.proofs.json`. The key comes from `EVIS_CACHE_KEY` or `~/.config/evis/cache.key`. It is never created here, and a file that others can read is refused.

## The arbiter

Gates: steady state 1.5x (2.0x nested), break-even, short runs, code size, LLVM already vectorizes. All five are asked every time, so the record names everything that is wrong. After that: one winner for each function, hook and header, up to four `seq_parser_run` that read the same byte, nothing inside a loop that is replaced, and no hint inside such a loop. The outcome does not depend on the order of the candidates.

Taken literally, the gates have consequences that you should know before the merge:

- Limb loops inside an outer loop fail (about 1.8x, where 2.0x is asked for, and an entry of 28 uops).
- CRC folding, the scans of the classes low, high, full and eq3, and all parser runs are larger than 160 bytes. In a function with more than one loop they pass only if the C++ side outlines them.
- The smallest number of turns rises: limbs from 4 to 16, CRC-32C from 8 to 16.
- `vec_lanes` and `vec_copy` get a `min` parameter only if more turns are needed than one block has. The C++ side has to honour it.

Decisions of mine where the blueprint left room:

- `CostVector` has one more optional field, `short_exit_uops`, so that the limit of 12 or 10 uops applies to the peeled path.
- The two blueprints name the variables differently. I took those of the C++ one (`EVIS_PLAN`, `EVIS_SURVEY`, `EVIS_LOG`).
- Pixel kernels were accepted at 1.05x before, and the blueprint asks for 1.15x. Unless a measurement says so, they do not count as faster than LLVM's vector code.
- `seq_crc32c_step` is a kind but is missing in the frozen tie-break list. It comes after all others.

## Bugs that the tests with real builds found

1. Python closes open files when it starts a program, so rustc lost Cargo's jobserver. Fixed.
2. `evis build` set `CARGO_ENCODED_RUSTFLAGS`, and Cargo then ignores `build.rustflags` in `.cargo/config.toml`. A `target-cpu=native` there would have been lost without a word. The flags are now added with `--config`. With `target.*.rustflags` in that file Cargo ignores ours instead: the build is right, but files that are already built are not made again.
3. The Cargo of our nightly puts libraries into `release/build/<package>/<hash>/out`. `evis audit` looked only into `deps`. It now knows both.
4. `EVIS_ENGINES=vec` would have reached the plugin and switched its contract engine off. The choice is now made in the plan alone, and no `EVIS_*` or `PARE_*` variable from outside reaches the compiler.

## Tests

All through `pare_slot.py`, one job at a time, one worker.

| What | Result |
|---|---|
| `tools/test_evis_arbiter_cli.py`, run 1 | 61 tests, OK, none skipped, 8.8 s |
| `tools/test_evis_arbiter_cli.py`, run 2, same files | 61 tests, OK, none skipped, 9.5 s |
| `tools/test_imports.py`, in five parts that cover all files | OK |

54 of the 61 need no compiler: plan format, gates, conflicts, adapters, commands. They change every value and every character of a plan file in turn, and `verify_plan` has to notice. Five start the programs in `bin/` with real rustc, Cargo and clang. The last two are the full way described above.

The end-to-end tests skip themselves in a checkout without proved kernels. Here I copied `kernel_proofs.json` and `folds/` from the main checkout's `target/pare-opt-x86` into the git-ignored `target/` of this worktree. The key over the sources of the proofs is the same in both. So those kernels were not proved anew in this track.

**One slip:** an early smoke run of `evis-cc` compiled three of the older plugins outside the CPU gate. Everything heavy after that went through `pare_slot.py`.

## Limits, and what is left for the integration

- **Engines.** With `libevis.so` the driver asks `evis_opt.vec`, `evis_opt.seq` and `evis_opt.hints` for `candidates(contracts, survey, workers)`. Those modules belong to other tracks. Until they exist nothing is optimized, and the result is what plain rustc makes.
- **Clang guards.** With `libevis.so`, `evis-cc` does not draft guards yet. That needs one more pass before the survey. With the older plugins it does.
- **Hints and kernels in one function.** The fingerprint of a kernel is taken after the hints. A survey without hints does not match then, and the kernel is left out. Never wrong, only lost.
- **Older plugins.** The backend `legacy` covers `pare_x86_lower` and `pare_x86_ext`. On this branch they see only features that are named one by one, so `-C target-cpu=x86-64-v3` finds no CRC32 instruction and `native` does. Batch 2 Track 4 has the fix.
- **`evis-cc` by default.** Without `libevis.so` it uses the older plugins only if their kernels are already proved in this checkout. They always run the passes of `-O3`, also under `-O2`.
- **`RUSTC_WRAPPER=evis cargo build`** in a folder with finished files rebuilds nothing, because Cargo does not look at the wrapper. `evis build` does force it.
- **Not done:** a filter by profile. Hints are not weighed by cost. The older pixel survey names no loop, so such kernels go into `pixel_kernels` and cannot be compared with others for the same loop.
