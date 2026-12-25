# Runtime loop shares and refusal coverage

On 2026-12-25, Callgrind measured all **124 open workloads**. All 124 result checksums matched. The available diagnostics identified **10 machine loops across eight Rust workloads** by source location. **No group reached four workloads** with a measured loop match. The broadest group was the short-run threshold for `seq_subset_scan`, with three workloads and 3.05 percentage points across them.

## Measurements

| Corpus | Workloads | Function rows | Machine loops | Workloads with matched refusals |
|---|---:|---:|---:|---:|
| Dev-84 | 84 | 2,358 | 1,294 | 8 |
| train_cc | 12 | 825 | 758 | 0 |
| Val-Fresh v1 | 28 | 2,455 | 1,987 | 0 |
| Total | 124 | 5,638 | 4,039 | 8 |

A row counts once per workload. The roster has 101 Rust, 17 C and six C++ workloads. A few examples show the hottest measured loop in each program, independent of whether a compiler refused it.

| Workload | Language | Machine header | Loop Ir | Workload Ir | Share |
|---|---|---|---:|---:|---:|
| adler2 | Rust | `0x137850` | 3,168,000 | 4,675,217 | 67.76% |
| timsort_records | C++ | `0x234a` | 5,827,228 | 17,287,206 | 33.71% |
| roaring_setops | Rust | `0x558190` | 11,449,412 | 50,334,024 | 22.75% |
| cjson_doc | C | `0x8a00` | 1,609,662 | 10,477,136 | 15.36% |

All 84 Dev-84 totals matched the cached plain count for the same binary. All 12 train_cc totals and 27 of 28 Val-Fresh totals matched admission. The final run of `pco_telemetry` counted 55,877,879 instructions versus 55,878,114 at admission. Repeating the same cached binary gave slightly different counts with the same checksum. Each share uses its own run's denominator.

## Largest matched refusals

| Workload | Function | Machine header | Loop Ir | Share | What the log says |
|---|---|---|---:|---:|---|
| hex | encode_to_slice_inner | `0xcab30` | 1,613,824 | 29.10% | LLVM already vectorizes this loop |
| url_parse | parse_host | `0xf8d3f` | 765,000 | 6.72% | The subset scan exceeds the code size budget |
| http | HeaderName::from_bytes | `0x135060` | 114,000 | 1.41% | The scan skips 52 bytes and needs 64 |
| css | parse_more | `0x96a10` | 278,768 | 0.83% | The scan skips five bytes and needs 64 |
| pulldown_cmark | parse_fenced_code_block | `0x10c6b7` | 112,374 | 0.81% | The scan skips one byte and needs 10 |

The snapshot contained 7,756 records from 106 companions. The 96 Dev-84 companions predate structured refusals, so their evidence and failed arbiter gates supply the reasons. The ten train_cc companions include 48 structured refusals, all with empty source locations. There was no Val-Fresh keep directory. Coverage limits what the four-workload test can establish. A refusal can describe one attempted width even when another succeeded. Instruction share does not predict speedup.

## How attribution works

- `loop_shares.py` reads `corpus_tiers.json` and the two open manifests. It selects completed plain Dev-84 count builds, preferring those with saved counts, and the newest pure admission build for C/C++ and Val-Fresh, with pure count as fallback. It checks the binary digest before execution. A missing program, ambiguous input directory or mismatched checksum gets a diagnostic and a nonzero exit.
- A private instance of the existing Val-Fresh Callgrind helper writes a temporary trace under `/tmp` and removes it. Dev-84 needs the mangled work-function toggle and its original environment. Adding `LD_BIND_NOW` changed two Dev-84 counts in `memcpy`. The admission reader independently checks the self Ir denominator against the trace totals.
- Function costs exclude inclusive call records. Loop costs sum the executed instruction counts in each natural loop of the workload executable. Taken jumps and residual fall-through flow reconstruct the executed control-flow graph. The traversal closes each back edge over its predecessors and skips cycles with multiple entries. Outer loops include inner loops. System libraries contribute to the denominator and the function table. The trace only covers paths taken by these inputs.
- The count for a recovered machine body is an integer sum. Mapping it back to an LLVM loop is less certain. A saved survey or a diagnostic must match the exact function and a unique header or latch source line in both directions. An attached site must agree on LLVM header and available hook, module and source. Inlining, cloning and missing debug information limit this join. The ten matches above use diagnostic source locations. Unresolved sites appear separately with whole-function context and receive no loop credit.
- `refusal_report.py` groups by stage, family and normalized reason. Numbers and fingerprints become placeholders while types such as `i32` stay distinct. It ranks loops by their fraction of workload Ir. Group totals add the largest matching share per workload to avoid counting multiple attempts or nested loops twice. The four-workload threshold counts distinct workloads before truncation. JSON includes each group's per-workload peaks and languages.

## Reproduce

Run in the WSL worktree with Python 3.12.16, Valgrind 3.22.0 and base `1ff9490`. Both commands print to stdout. These shell variables keep the JSON in memory.

```bash
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
py=/home/micah/envs/simd-bridge/bin/python3
runcheck() { "$py" -B tools/evis_slot.py --slots 2 -- "$py" -B "$@"; }

runcheck tools/test_evis_loop_shares.py
runcheck tools/evis_bench/refusal_report.py --corpus all --markdown --top 3
runcheck tools/evis_bench/loop_shares.py --corpus train_cc --only cjson_doc --top 3
profiles=$(runcheck tools/evis_bench/loop_shares.py --corpus all --json)
runcheck tools/evis_bench/refusal_report.py --shares - --corpus all --top 10 --markdown <<<"$profiles"
```

Use `--keep DIR` for an existing open EVIS_KEEP directory or one crate. The profiler includes relevant saved survey sites in its JSON. The report accepts repeatable `--diagnostics FILE` for individual plan companions, JSONL telemetry or selected open artifact entries. Explicit inputs replace discovery. The tool reads artifact JSON as diagnostic text only, never authenticates a proof, never loads a cache key and never scans the shared proof cache. Old negative entries without reasons are counted and skipped. Neither command builds, downloads, plans, solves or updates a ledger.

Without `--shares`, the report uses existing plain function counts. The cache-only smoke exited 0, with 84 function profiles and zero loop profiles. Other cached count summaries contain only totals. Use the full measurement above to rank loops. The profiler's `--cached-only` mode also skips Callgrind. Its JSON preserves every measured row regardless of `--top`.

## Verification

- All 11 unit and integration tests passed, including real cached `adler2`, branch graphs, formatting, aggregation across languages, saved surveys, legacy entries, scope, checksums and missing data. Fixture snapshots check contents and modification times of the proof cache, ledger and surrounding directories. The read-only fixtures forbid subprocesses.
- Both CLI entry points ran in sequence under the two-slot wrapper with JSON passed in memory. The run verified the totals and coverage above.
- `tools/test_imports.py` passed with the source list filtered in memory before descent. The import guard disabled the excluded benchmark path in each child. Syntax passed for all 273 open Python files. Of 272 import targets, 49 depend on the excluded benchmark helpers (45 import `corpus`, four import `runtime_bench`). The remaining 223 imports passed. No test runner files were edited.
