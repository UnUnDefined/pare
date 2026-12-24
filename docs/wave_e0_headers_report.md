# Wave E.0: the frozen interface of libevis.so

Branch `feat/e0-headers-pch`, based on `d923131`. Ten new files, no existing file changed.

The headers, the kernel registry and the build script are ready for `E1-T04` to `E1-T07`. All headers compile without a warning, alone and behind the precompiled header. The engines themselves do not exist yet, so the build script was tested with stubs in their place.

**The precompiled header saves less than the blueprint hoped:** about 0.8 s of 4.8 s on `src/loops.cpp`. The fast rebuilds come from the shared object cache and from the split into small files.

## What each track includes

| Track file | Header |
|---|---|
| `evis_common.cpp`, `evis_plan.cpp`, `evis_loop_utils.cpp` | `evis_common.h`, `evis_digests.h` |
| `evis_contract.cpp` | `evis_contract.h`, `src/*.h` |
| `evis_vec.cpp`, `evis_vec_symbolic.cpp`, `evis_vec_pixel.cpp` | `evis_vec.h` |
| `evis_seq.cpp`, `evis_seq_lower.cpp`, `evis_seq_parsers.cpp` | `evis_seq.h`, and `evis_seq_kernels.inc` inside `namespace evis::seq` |
| `evis_hints.cpp`, `evis_clang_guard.cpp` | `evis_hints.h` |
| `evis_plugin.cpp` | all of them but `src/*.h` |

`evis_common.h` does not include `evis_digests.h`. Whoever needs a digest includes it.

`build_evis.sh` refuses a file that includes a project header outside its row, because an edit of that header would go unnoticed. A new `evis/*.cpp` whose name fits no row has to be added to `group()` in the script.

## Building

```
llvm-plugin/build_evis.sh                                    # target/evis/libevis.so, prints the path
llvm-plugin/build_evis.sh --compile-only evis/evis_vec.cpp   # one track, before the others are merged
llvm-plugin/build_evis.sh --pch-only
SANITIZE=1 llvm-plugin/build_evis.sh                         # target/evis/asan/libevis.so
```

- Run it under `pare_slot.py`. It starts one compiler unless `EVIS_BUILD_JOBS`, `EVIS_WORKERS` or `PARE_WORKERS` says more, never more than 4.
- `-Werror` is on. `EVIS_WERROR=0` turns warnings back into warnings, for `--compile-only` alone.
- The fast lane stops a job after 45 s. A complete first build takes longer than that, so use `--slots 1` for it. Objects that are done stay in the cache, so a stopped build goes on where it was.
- Objects and precompiled headers that nobody has used for 14 days are deleted, at most once a day and never while a build runs.
- `libevis.so` exports `llvmGetPassPluginInfo` and nothing else.

## What was checked

With g++ 13.3 and the flags of the brief, `-Wall -Wextra -Werror` included. Everything ran through the CPU gate while other tracks were busy, so read the times as rough.

| Check | Result |
|---|---|
| Each of the 6 headers, alone and with the precompiled header | 0 errors, 0 warnings |
| Precompiled header, first build | 11 to 13 s, 375 MB |
| The same, already there | 0.10 s (goal: under 0.5 s) |
| Two builds that need it at the same moment | made once, both use it |
| `evis_seq_kernels.inc` in a dummy file | 0 warnings; all 13 texts and `kClasses[]` equal to the old plugins |
| The 13 files of `src/` with the new flags | 0 warnings, 2.3 to 5.8 s each |
| Real `src/` linked with stubs for `evis/` | links with lld, loads in LLVM 23.1's `opt` |
| Nothing changed | 0.09 s |
| `evis_seq_lower.cpp` edited (stub) | that file and `evis_digests.cpp`, 2.1 s |
| `evis_vec.h` edited (stubs) | the 3 files of Engine A and `evis_plugin.cpp`, 7.2 s |
| A second worktree with the same files | nothing compiled but the digests, 0.3 s |
| `SANITIZE=1` (stubs) | builds and links, 42 s. Not loaded into a program yet |

With the real engines an edit will cost more than with the stubs, because the time then goes into the code itself. `pare_x86_parsers.cpp` with its 2428 lines takes about 14 s today.

**Why the precompiled header saves so little:** loading it costs about 1.5 s per file. In an empty file, 82% of the time goes into instantiating templates that the header left open, and g++ 13 has no option to do that once (clang has one). On `src/loops.cpp` it takes 4.8 s without and 4.0 s with it. A file that includes little is faster without it, which is why `evis_digests.cpp` is compiled that way.

Not checked: whether the signatures suit every line of the engines, which only the four tracks can show. If one does not fit, change it here for all of them, not in one track.

## Where the headers differ from the blueprint

The blueprint's signatures did not fit the current code in these places.

1. **`FunctionFingerprint`** has const methods with a cache inside. The survey functions take it as `const &` and could not have called the blueprint's version. It also knows the schemes of the old plans (`PareX86`, `PareHints`), `passing()` for fat LTO, and `forget()`.
2. **`LoopGuard::TurnGate`** takes `(L, DT, LI, Where, Peel, Again)`, as the parser gate of Batch 2 Track 5 does now. The blueprint had the older form with a counter.
3. **`evis::vec::prepareSymbolic`** is new, and `lowerSymbolic` takes its result. The old plugin understands all loops of a function before it rewrites the first. **`E1-T04`: `EvisLowerPass` has to call it for every `vec_lanes` and `vec_copy` entry before any rewrite.**
4. **Surveys under fat LTO** needed `pixelFormula`, `surveyPixelFunction`, `EvisVecKernelsPass` and `SeqSurvey`.
5. **Anti-SLP** is a veto on the pass (`registerAntiSlpVeto`), as in Batch 2 Track 3, not a barrier in the IR. `evis_plugin.cpp` calls it once per `PassBuilder` and hands the result to the pass. `MinExtractInsert` stays in the config, but Track 3 measured without such a threshold: log it, do not act on it.
6. **`EvisHintsPass`** has `Rewrite` and `Link`, and there is an `EvisHintsLinkEndPass` for the end of a fat LTO link. The contract passes have constructors and a `ContractState`.
7. **`EvisConfig::surveyPath(engine)`** gives every engine its own folder. Three of the old plugins use the same file name for a module and would overwrite each other.
8. **`TargetFeatures::Mask`** is 0 unless the target is x86-64 and not x32. LLVM's `64bit` feature is also on for an i386 triple with a 64-bit CPU.
9. **`canonicalJson`** is defined as Python's `json.dumps(sort_keys=True, separators=(",", ":"))`, with ASCII escapes. Numbers that are not integers are refused.
10. **Old plans of `pare_x86_ext`** are refused even with `EVIS_LEGACY_ENV=1`. They name the hash of `pare_x86_ext.cpp` itself.

In the registry, the parsers' `kCopy` and `kCopyMin` are now `kParserCopy` and `kParserCopyMin`, because Engine A has a `kCopy` too. `kClasses[]` has the same 8 classes as before; the parsers' ninth, `nib`, stands apart as `kNib`.

## Digests

- `vec_source`: SHA-256 of one line `<name> <sha256>` for each of `evis_vec.h`, `evis_vec.cpp`, `evis_vec_symbolic.cpp`, `evis_vec_pixel.cpp`, `evis_common.h`, `evis_loop_utils.cpp`.
- `seq_kernels`: SHA-256 of the bytes of `evis_seq_kernels.inc` followed by `ir-2`.
- `plan_sha256`: SHA-256 over `vec_source`, `seq_kernels` and the hash of each entry, one a line, stages in the order 0, 1, pixel, 2, 3.

## Known gaps

- **Engine B kernels written in LLVM IR** are covered by `seq_kernels` only through the tag. Whoever changes what one of them computes has to raise `SEQ_IR` in `build_evis.sh`, or old plans stay valid.
- **`libevis.so.extract_key`** covers `src/*`, `evis_contract.*`, `evis_common.*` and `llvm-config.h`, as the brief asks. It does not notice a change of compiler flags, or of where `evis_plugin.cpp` puts the contract pass. `arch_blackboard_cache_blueprint.md` wants the flags in it.
- **`plan_sha256`** does not cover the `arbiter` block. That block only chooses among entries that are proved one by one.
- **Python side, not changed here:** both `kernels.py` (`tools/pare_opt_x86`, `tools/pare_opt_parsers`) need the new path, the parsers' one also the new name `kParserCopy` and another way to read the version tag, which it now takes from the text of `pare_x86_parsers.cpp`.
