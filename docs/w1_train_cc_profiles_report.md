# W1 · Function profiles and saved compiler diagnostics

`train_cc.py run` now reports the hottest functions in both arms. On the existing
`cjson_doc` binaries, the original and updated runners produced the same checksum
(`0ba3b53ed56ceef7`) and exact instruction counts. The dev run reported **same**,
with one of one results matching and no errors.

| Arm | Original Ir | Profiled Ir | Hottest function | Self Ir | Share | Top 12 coverage |
|---|---:|---:|---|---:|---:|---:|
| plain | 10,477,136 | 10,477,136 | `print_string_ptr` | 3,026,796 | 28.89% | 82.75% |
| evis | 9,427,699 | 9,427,699 | `parse_string` | 2,853,597 | 30.27% | 79.25% |

## Reading the JSON

The schema remains `evis.train_cc.run.v1`. Each successfully counted workload adds
`plain_functions` and `evis_functions`. Both lists contain up to 12 entries in
descending order of positive self Ir. Each entry has `name`, integer `ir` and
`share`, the fraction `ir / plain_ir` or `ir / evis_ir`. Omitted functions still
contribute to the denominator. Self costs exclude inclusive call edges. These
are function-level counts, so an inlined loop can contribute to its caller.

The runner profiles the existing `count` binary once per cache miss. It shares
`admit`'s instruction dump, stub naming and `vf.shares` parser. The full count
comes from the same Callgrind summary or totals field as `vf.counted`. The
checksum comes from that execution. The existing comparison against both arms
and the manifest is unchanged. Compact results under `cache()/profiles` use the
binary hash, input path, Valgrind version and workload name. Older totals-only
cache entries stay intact.

## Saved diagnostics

With `EVIS_KEEP` unset, compiler output stays under `cache()/keep`, normally
`~/.cache/evis-train-cc/keep`. `EVIS_TRAIN_CC_CACHE` moves the cache root.
`EVIS_KEEP=DIR` selects a destination, including a relative path resolved from
the launch directory. An empty value or `0` disables saving. Look under
`evis-<source>-*/` for `*/contracts/*.jsonl`, `*/survey/` and, when the compiler
produces a plan, `evis_plan.json`.

A fresh build saves its diagnostics during compilation. For a previously
cached build, the first use of a new destination replays compilation in a
temporary directory with the existing per-source tasks and worker budget.
A lock and markers under `keep/.builds` prevent duplicate replays. Removing
individual survey files leaves the marker intact. Choose a fresh destination
to regenerate a set. Retaining compiler work directories uses extra disk space.

The original executable remains the one measured. During development, rebuilding
a cached evis executable from another worktree changed the source path embedded
in its harness and produced 9,412,797 Ir instead of 9,427,699. Replayed diagnostics
therefore describe a new compilation of the same sources and flags. For an audit
that requires artifacts from the exact measured build, start with a fresh
`EVIS_TRAIN_CC_CACHE`. In a separate fresh cache, both counters agreed on
10,493,480 plain Ir and 9,412,797 evis Ir with the same checksum.

## Local verification

Tested on WSL2 `ml-workstation` at base `1ff9490`, with clang 23.1.0 and
Valgrind 3.22.0. This worktree had no local plugin. The sibling checkout at
the same commit supplied `libevis.so` (SHA-256
`a34898f264ed7191c3dc607140aa47b450193049f6c88a87f1d1f5e07950c239`).
All checks ran through the two-slot gate. The main commands were

```bash
export RUSTUP_TOOLCHAIN=nightly-2026-08-15 PYTHONDONTWRITEBYTECODE=1
unset EVIS_KEEP EVIS_TRAIN_CC_CACHE
py=/home/micah/envs/simd-bridge/bin/python3
gate=("$py" -B tools/evis_slot.py --slots 2 -- "$py" -B)
plugin=../pare/target/evis/libevis.so
EVIS_PLUGIN="$plugin" "${gate[@]}" tools/test_evis_train_cc.py -v
"${gate[@]}" tools/evis_bench/train_cc.py run --mode dev --only cjson_doc \
    --out /tmp/w1_train_cc_smoke.json --plugin "$plugin"
"${gate[@]}" tools/evis_bench/train_cc.py admit --only cjson_doc
```

- All 21 training tests passed, including real C and C++ comparisons against
  `vf.counted`, a checksum mismatch, profile cache reuse, overrides, opt-outs
  and concurrent requests for the same saved build.
- All 12 open plain workloads independently matched `vf.counted` and their
  manifest checksums. The cJSON admission check passed.
- The smoke test returned 12 functions per arm. Contracts, surveys and plans
  were present for the library and harness. The temporary JSON was deleted.
  A fresh-cache check verified four saved compiler directories across the two
  build flavours and zero replays.
- `tools/test_imports.py` passed 270 syntax checks and 220 module imports.
  An in-memory source filter pruned the excluded paths before traversal.
  The runtime check also excluded 49 modules that depend on `corpus` or
  `runtime_bench` from the excluded directory. Their syntax was checked.
