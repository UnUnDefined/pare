# Layer 1: summaries of Rust's precompiled library

Date: 2026-12-23. Branch `feat/p2-std-summaries`, based on `020c878`. Earlier report: `docs/layer1_unified_discovery_report.md`.

## Verdict

83 functions of `core`, `alloc`, `std` and libc now have a tested entry. Regions that stopped at a call to one of them can be
extracted again with the call described: 134 regions became whole and 43 got a fast path or a longer one, out of 18,694.

At run time this captures more code. It does not help us understand more of it.

| Share of executed instructions, mean | Before | Calls to std described | The library's own code counted too |
|---|---|---|---|
| Train (25), whole regions | 71.95% | 72.35% | 73.00% |
| Train, explained | 50.83% | **50.83%** | 51.14% |
| Train, only a fast path (**not** in "whole") | 14.26% | 13.86% | 13.86% |
| Val-1 (28), whole regions | 42.24% | 45.70% | 46.26% |
| Val-1, explained | 19.68% | **19.68%** | 19.95% |
| Val-1, only a fast path (**not** in "whole") | 22.09% | 19.18% | 19.18% |

Read this before quoting the numbers:

- **The Val-1 gain is one workload.** `wildmatch` went from 4.4% to 100% whole. Without it, describing calls moves Val-1 from 43.64%
  to 43.69%.
- **`wildmatch` is not better understood.** 4.4% of it was explained before, and 4.4% is now. The rest is described from start to end, and no prover finds
  a full law for it. Before, another 12.2% was in pieces that had a law. The whole region replaces those pieces, so that share is now 0.
- **The small gain in "explained" (+0.3 points on both) comes from the library functions themselves**, such as `from_utf8`, which now count as regions.
  The callers add nothing measurable.
- **The premise of this task does not hold.** Std functions that can be described are the third largest blocker. The allocator is first by far.

## What stands in the way

Percent of executed instructions in regions stopped by each cause alone, summed over all 53 workloads:

| Cause | Only a fast path | Nothing |
|---|---|---|
| Allocator | 518.3 | 77.9 |
| Code from other crates | 230.6 | 177.5 |
| Structure (loops or control flow the extractor declines) | 4.0 | 174.2 |
| **Std functions that can be described** | **96.0** | **15.7** |

Panics are not in the table. The extractor already turned calls that never return into exits.

## How it works

No summary is written by hand. The rlibs of the installed toolchain contain the LLVM bitcode their machine code was made from. The
existing extractor describes that bitcode like any other, so the summary of `from_utf8` is the contract of the real `from_utf8`.

What is written by hand is the registry: symbol, ABI, which memory is touched, what the caller must guarantee. If the bitcode
disagrees with an entry, that summary is not used.

| Kind | Entries | Meaning |
|---|---|---|
| `complete` | 37 | Everything the function does. Only these are used to extend a region |
| `noreturn` | 38 | Panics and aborts. Tested: message, and that they never come back |
| `allocates` | 5 | The allocator. A region that calls it is never complete |
| `builtin` | 3 | `memcmp`, `bcmp`, `memchr`, which the extractor knew already. Listed so that this is tested too |

**The JSON of a contract is not enough.** A declined contract contains no body, and a fast path ends at the call. What comes after the call is
not in the file. So `enrich_contract(contract)` alone refuses, and says why. It needs the `*.no-opt.bc` that `rustc -Csave-temps` leaves.
It repeats LLVM's pipeline up to the point where the extractor runs, adds the verified bodies, and extracts again.

An extended region is only returned if:

1. it says more than the old one,
2. symbol, types and passing attributes of every call match exactly,
3. every library function it runs has passed its test,
4. the result passes `schema.validate` and `verify.check_self`. One of the 177 had to drop a claim nobody could prove. It is marked.

`metadata["std_summaries"]` lists what was used and says `complete` or `guarded_fast_path`. The second always requires `FAST_PATH`.

## Results

| Regions | Train | Val-1 | Together |
|---|---|---|---|
| Nothing before, whole now | 36 | 21 | 57 |
| Fast path before, whole now | 51 | 26 | 77 |
| Nothing before, fast path now | 14 | 9 | 23 |
| Fast path before, longer fast path now | 18 | 2 | 20 |

Three functions do most of the work: `memchr_aligned` (in 84 regions), `from_utf8` (58), `memrchr_aligned` (18). No other is in more than 5.

Proofs in these 177 regions, unconditional and fast path only kept apart:

| Regions with | Unconditional, before | after | Fast path only, before | after |
|---|---|---|---|---|
| `DeadGuard` | 0 | **53** | 60 | 13 |
| `Cover` | 0 | **27** | 30 | 20 |
| `Law` | 0 | **24** | 59 | 9 |
| `PiecewiseLaw` | 0 | 0 | 4 | 1 |
| `CompositionalLaw` | 0 | 0 | 55 | 0 |

There are unconditional proofs where there were none, but they are partial. **Of the 134 regions that became whole, one is explained** (a
small loop in `wildmatch`). Before, 75 of the 177 had an explanation that held on the fast path. Now 4 do. The old explanation covered a short
path, and the new contract covers everything, including a loop over bytes that nobody has a law for. If you want those fast path
laws, keep the old contract next to the new one. The counts vary by a few from run to run, because the provers have a time limit.

The workloads you named:

| Workload | Whole: before, calls, library too | Explained | What was extended |
|---|---|---|---|
| `humantime` | 13.2, 13.5, 15.8 | 1.6, 1.6, 3.5 | 3 functions that parse dates, whole |
| `serde_json_parse` | 29.7, 29.7, 41.2 | 25.1, 25.1, 28.8 | 2 loops in `pointer`. The gain is the library's own code |
| `http` | 53.4, 53.4, 54.1 | 51.3, 51.3, 51.4 | 11 regions, 8 whole |
| `roxmltree` | 11.2, 11.2, 12.5 | 4.4, 4.4, 5.6 | 4 regions, 2 whole |
| `tinyjson` | 24.1, 24.1, 24.4 | 6.3, 6.3, 6.6 | none |
| `semver` | 58.9, no change | 58.9 | 19 regions, all whole |
| `xml_rs` | 8.7, no change | 8.5 | 9 regions, 8 whole, and a loop of the workload, fast path |
| `toml` | 41.3, no change | 40.9 | 3 loops that print an error |
| `fst_build` | 18.1, no change | 13.2 | 1 function that prints an error |

Others that moved when calls were described: `uuid` 66.8 to 74.3, `pulldown_cmark` 31.0 to 33.1, `url_parse` 41.6 to 42.8, `json_rust` 60.4 to 60.7.

## How it was tested

- **Every entry against the compiled function:** 83 of 83, 21,588 calls. Result, panic message and every byte of memory agree, at the same
  addresses. Nothing is skipped. Buffers start with random bytes and end at an unmapped page.
- **Undefined bytes are counted, not compared.** Some functions leave a value undefined, such as the number that comes with `None`. The contract says
  so, and there is nothing to compare.
- **Against definitions that share nothing with Rust:** UTF-8 from the Unicode table, searching, counting and printing numbers with Python.
- **Compiled callers:** a small crate, 2,102 calls, agrees with the extended contracts.
- **Wrong results:** every returned value changed and every store left out, 196 cases. 193 are noticed. One makes no difference (it writes a 0 over a 0).
  **Two stores in `Components::next` are not tested**, because no path I tried reaches them.
- **Mistakes planted inside:** 100. The real functions expose 91, the solvers 1, and 1 is proven to make no difference. 7 are noticed by nobody. For 6 of
  them I can see why they do no harm: a shortcut that is taken less often, a bit that is always 0, a search step that the next one makes up for.
  The seventh, in `to_lower`, made no difference for 4,608 characters from the blocks with upper and lower case and 16,775 random ones.
- **Refusals:** any difference in ABI, unknown or misspelled symbols, overlapping buffers, broken preconditions, a summary that failed its test, an
  allocator call presented as complete.

The planted mistakes were worth it. One in `to_upper` went unnoticed because no test used `a` to `z`. The summary was right, the test was too weak. All
of ASCII is in it now.

## What it does not show

- **Extended regions of real crates were not run against their compiled code.** They pass `check_self`, and the method was compared with compiled code on the
  small crate only.
- **The repeated pipeline is not proved identical to the original build.** Without added bodies it gives 18,273 of 18,694 contracts byte for byte. The
  other 421 differ in some detail, none in whether it is complete.
- **Helpers inside the library are tested only through the functions that call them.**
- **Everything belongs to this exact toolchain.** With another one the symbols do not match, and nothing is extended.

## Left out

`list` prints all of these with the reason.

- `reserve`, `finish_grow`, `grow_one`: they call the allocator. The extractor already stops there with a fast path, and a summary could add nothing honest.
- `strlen` and `memrchr` of libc: no bitcode to take them from, and no region of any workload calls them.
- `memcpy`, `memmove`, `memset`: never external calls here, and the extractor knows them.
- `next_code_point`, `run_utf8_validation`, `encode_utf8`, `as_bytes`, `SlicePartialEq`: always inlined, so no call is left.
- Parsing of floats: described, but it cannot be compared bit for bit with what we have.
- Formatting through `Formatter`: calls the writer through a pointer that can do anything.

## Cost

With 3 workers: 18 s to test all entries, once per toolchain. 31 s to extend Train (41 modules) and 29 s for Val-1 (101 modules), checks included.
Most of that is repeating the pipeline: 78 CPU seconds, against 27 for extracting with the summaries. Inside the plugin that part would not be needed.

New proofs took 102 CPU seconds, once.

## Wiring it in

I changed no existing file. Two ways:

- **In the benchmark, a few lines:** add `-Csave-temps` to the build flags, then pass the loaded contracts and the build directory to
  `summarize_external_calls(contracts, target_dir)`. It returns the same list with some contracts replaced.
- **In the plugin, faster:** link `library().bodies` into a clone of the module before extraction. The plugin must then treat those bodies as
  exact, and the clone must not end up in the build.

Both need a rule for which contract to keep. Mine keeps the old one if the new one says less, which happens for 5 regions in `roxmltree`, `serde_json` and `url`.

## What I would do next

1. **The allocator, if you accept an assumption.** It holds back more than five times as much as std on fast paths. It cannot be proved
   from code we have, so it would be a stated model, and that is your decision.
2. **Bodies from other crates.** Second largest, and the method here should carry over, because those crates are compiled in the same build.
3. **A law for "find a byte" and "is valid UTF-8" as one step.** Without it, whole regions stay unexplained, as in this report.

More std functions are not worth adding. With every body in the library linked in, 136 regions would become whole. We have 134.

## Reproduce

```
export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-08-15
PY=/home/micah/envs/simd-bridge/bin/python3
$PY -B tools/pare_contract/std_summaries.py list
$PY -B tools/pare_contract/std_summaries.py verify --workers 3
$PY -B tools/test_pare_std_summaries.py -v          # about 3 minutes
$PY -B tools/test_pare_std_summaries.py --measure   # about 14 minutes the first time, then 4 to 6
```

The machine: WSL restarted once during the night, at about 04:46, cause unknown. The measurement and the tests ran after that. I kept to 3 workers, except
for 19 seconds when two of my runs overlapped and it was 5.
