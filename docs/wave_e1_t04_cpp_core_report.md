# Wave E.1, Track 4: the core of `libevis.so`

Branch `feat/e1-cpp-core`, based on `wave-e0-headers-frozen` (b74585f). Seven new files, no existing file changed, not pushed.

## Result

- The five core files match the frozen headers and compile with 0 warnings under `-Wall -Wextra -Werror`.
- `tools/test_evis_plugin_core.py` ran twice through `pare_slot.py --slots 1`: 64 of 64 tests passed both times, 39 s each.
- **The three engines are stubs in these tests.** The real `evis_vec*`, `evis_seq*` and `evis_hints*` come from T05 to T07. No real kernel has run through this core yet, and no program was made faster here.
- **Fast mode is only 1.6x faster than full mode**, because it hashes every function that has a loop. With many tiny functions it is slower than full mode. Numbers and a proposal are below.

| File | Lines | What it does |
|---|---|---|
| `llvm-plugin/evis/evis_common.cpp` | 1046 | CPU features, SHA-256, canonical JSON, fingerprints, environment, log |
| `llvm-plugin/evis/evis_plan.cpp` | 927 | loads `evis.plan.v1` and the older plans, refuses anything doubtful |
| `llvm-plugin/evis/evis_loop_utils.cpp` | 698 | tools for changing loops |
| `llvm-plugin/evis/evis_contract.cpp` | 1047 | contracts: `full`, `fast`, `on_demand` |
| `llvm-plugin/evis/evis_plugin.cpp` | 735 | entry point, order of the passes, survey, lowering |
| `tools/test_evis_plugin_core.py` | 2007 | tests, with the stubs as strings |

## What was checked

| Requirement | How |
|---|---|
| One exported symbol | `nm -D --defined-only` shows only `llvmGetPassPluginInfo` |
| CPU features | `x86-64-v3`, `native`, `-avx2`, empty triple, `i386`, x32, Clang IR without `+64bit`. `native` is compared with what Linux reports. LLVM's second table (TargetParser) gives the same masks |
| Canonical JSON | the hand-written case of T09 and 1,800 random values, byte for byte against `plan_schema.py` |
| Signed plans | a plan sealed in Python loads in C++. Changing any single value is refused. With correctly renewed digests, 25 kinds of bad content are still refused, entries moved between sections included |
| A refused plan | leaves the output of `default<O3>` and `lto<O3>` as it is without the plugin |
| Contracts | byte for byte equal to `libpare_contract.so` on more than 5,000 lines: alone, in the pipeline and in a link, with and without calls. The 41 WD-01 `undef`/`poison` cases as well |
| `on_demand` | same content as `full` for what is listed, plus what stands inside of it or is referred to |
| Changed loops | compiled and run against the originals. Loop bounds are tried for all 8-bit inputs |
| Lowering | preparing all loops before the first change, one entry per loop, no nested overlap, up to four parsers on one load, wrong fingerprint, second run |
| Fat LTO | survey a link, plan, link again. Plans for the other place in the pipeline do nothing |
| rustc | contracts and surveys leave the assembly unchanged. Eight units in parallel write whole lines |

Checked once by hand, not part of the test file: the two old fingerprint schemes equal those of the original `libpare_x86_lower.so` and `libpare_hints.so` on all 569 functions tried.

## Fast mode

113 loops of a Rust test program, contract pass and its analyses, best of five:

| Mode | Time | Instructions in the pass | Output |
|---|---|---|---|
| `fast` | 7.3 ms | 133 M | 76 KB |
| `full` without calls | 11.4 ms | 88 M | 1.0 MB |
| `full` with everything | 18.5 ms | 137 M | 2.2 MB |

- 98% of the instructions of `fast` go into `function_fp`. The facts themselves take 2.5 M, about 35 times fewer than `full` without calls.
- With 4,000 tiny functions `fast` takes 272 ms and `full` without calls 220 ms.
- The clear gain is the output, which is 14 to 29 times smaller for Python to read.
- `fast` asks LLVM for the dominator tree and the loops only. A test checks that.
- Proposal: if the router can do without `function_fp`, or with a cheaper hash, `fast` gets its speed. The field is in the frozen header, so I left it.

## Bugs found on the way

- **Fingerprints were quadratic.** LLVM walks over all globals of a module whenever it starts to print. Printing instruction by instruction took 6.3 s for 4,000 functions. Each function is now printed once, which takes 0.27 s. A test guards this. The old `pare_hints` scheme prints the same way and still has that cost, for old plans only.
- **LLVM's JSON parser misreads some characters.** It reads `\ud840\udc00` (U+20000) as U+10000. A correctly signed plan with such a name would have been refused. The loader now writes these pairs out before LLVM parses them.

## Where this differs from the brief or the headers

1. The guard against our own pipelines is the frozen `InternalPipelineScope` (a `thread_local` counter), not a bool named `g_InEvisInternalPipeline`. It also works when scopes are nested.
2. A missing plan section counts as empty, as the frozen header says. Python refuses such a plan.
3. `canonicalJson` cannot tell `-1.0` from `-1`, because LLVM does not keep the difference. The plan loader checks the text itself and refuses fractions.
4. `emitApart` may say "not apart" if one area is empty. The header calls it exact for all inputs. The error is on the safe side.
5. In a compile for a later fat link, functions are surveyed but not rewritten. In front of a ThinLTO link nothing happens.
6. When several old plans are given and one is refused, the others still count, as with the separate plugins. Plans of `pare_x86_ext` are always refused.
7. `full` without calls now runs as a module pass at `optimizer_early`. The old variables without calls keep the old place in front of the vectorizer.

## For the merge

- Pixel entries in `stage2_lowering` need the parameters `formula`, `asm` and `min`, or a matching entry in `pixel_kernels`.
- `full_plan()` in `tools/test_evis_arbiter_cli.py` has hints without `tests` and `to`. C++ refuses that plan, Python accepts it.
- `LoopSite.SE` is always null. The headers name nobody who uses it.
- The test file always builds with its own stubs, also when the real engines are there. The complete library needs a test of its own after the merge.
- The list in `pare::vectorIntrinsic` is a copy from `pare_contract.cpp`. A test fails if the two differ.

## Running it

```
pare_slot.py --slots 1 -- python3 -B tools/test_evis_plugin_core.py
pare_slot.py --fast-lane -- python3 -B tools/test_evis_plugin_core.py Plans Lower
```

Stubs and libraries are written to `target/e0-core-test/`, which git ignores.
