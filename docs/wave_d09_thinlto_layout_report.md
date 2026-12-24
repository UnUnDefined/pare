# Wave D, Track 9: ThinLTO and code layout

Date: 2026-12-23. Branch `feat/wd-thinlto-layout`, based on `be2e14e`. New files only: `tools/pare_thinlto/`, `tools/test_pare_thinlto.py` and this report. No plugin, no prover and no benchmark file was changed.

**How to read the numbers:** always `prev -> newest (multiplier)`, and the multiplier is newest divided by prev. For coverage, above 1x is better. For time, instructions and spread, below 1x is better.

## The short version

**ThinLTO does not open the blocked code. Aligned functions do make the benchmark calmer.**

- **ThinLTO opens 0.15 of the 5.81 points** that only calls into other crates block on Train. Complete contracts rise 72.0% -> 73.4% (1.019x), but nearly all of that comes from std, which is compiled along. What blocks us are entry points of parsers with hundreds of instructions, and LLVM does not inline those.
- **`-import-instr-limit=300` changes nothing**, and 100 is LLVM's default anyway.
- **No replaceable body ever reaches Pare.** LLVM drops the copies from other crates before our hook runs. ThinLTO is safe to use with all three plugins as they are.
- **Speed on the ten most blocked workloads: Pare gains nothing in any mode** (1.005x without LTO, 0.993x and 1.006x with ThinLTO, each about ±2%). Over all 25 Pare executes 0.831x the instructions without LTO and 0.879x with ThinLTO. It is less because `hex` loses its encode kernel.
- **Compile time:** ThinLTO costs 7% to 18% more CPU time than no LTO for native code. Pare adds 30% to 47% on top in either mode, once the proofs exist.
- **Correctness:** 2,929 of 2,929 tests of 14 crates give the same outcome with Pare, without LTO and with ThinLTO. No wrong result in any workload.
- **Fat LTO is the better lever, but the plugins are not ready for it.** Kernels and hints see zero functions there, and the contract plugin loses 10 points to a wrong order. With both fixed I estimate 72.0% -> 78.4% complete contracts (1.09x).
- **A trap that has nothing to do with LTO:** with `-C target-cpu=x86-64-v3` every AVX2 kernel is skipped without a word. See section 6, item 3.
- **`-align-all-functions=6` takes out 31% to 74% of the spread between link orders** in four of six workloads, for 1.9% more code. It is no speedup: two of the four get 1% to 2% slower. With aligned inner loops on top (arm C) the three Train rows get faster, 0.973x, and that deserves a test on all 25.
- **The stopping module works and does not pretend.** On this crowded machine it never reached ±0.8% within 32 orders, and it says so in every result.

## What in the brief did not hold

- **`toml`, `url_parse` and `urlencoding` are Val-1, not Train.** I measured them, because the layout study is about noise and reads no contract. The recommendation about alignment rests on the Train rows alone (`http`, `roxmltree`, and the control `json_rust`).
- **"7.7 points blocked by other crates" is a number over 53 workloads.** On Train alone it is 8.60 points, and only 5.81 of these are stopped by nothing else. The rest also needs the allocator or something from std.
- **`toml` is not noisy.** Once a process repeats its work until about 20 ms are filled, 32 orders differ no more than 32 copies of one program do.

# Part A: ThinLTO

## 1. Which hook fires, and what Pare sees there

A probe plugin and the three real ones looked at a program of two small crates, under every kind of LTO. The same facts are pinned in the test suite.

| | no LTO | ThinLTO | fat LTO |
|---|---|---|---|
| Hook that all three plugins use | `OptimizerEarly` | `OptimizerEarly`, phase `ThinLTOPostLink` | **none.** Only `VectorizerStart` fires after the link |
| contract plugin | works | works | works, through `VectorizerStart`, with a flaw (section 6) |
| x86 kernels, hints | work | work | **see 0 functions** |
| Functions seen (fixture: 14 of its own) | 14 | 553 in 21 modules, std is compiled as well | 437 in 1 module |
| Written twice, because the hook also fires before the link | 0 | 0 | 0 |
| Copies from other crates (`available_externally`) at that hook | 0 | **0** | 0 |

**No replaceable body can reach Pare.** ThinLTO does copy functions of other crates into the calling module: 142 copies with a limit of 100, 223 with 300. LLVM throws the copies away before `OptimizerEarly`. What was inlined by then has become part of the caller and is ordinary code.
What was not inlined is an unknown call again. So nothing has to be trusted, and it also means that **copying alone opens nothing. Only inlining does.** The filter for such copies in the contract and hint plugins never had anything to skip. It should stay, as a guard.

**Limit 300 does not help, because the inliner has a limit of its own.** At `-O3` LLVM inlines up to a cost of 250. A function of 200 instructions is copied with limit 300, judged too expensive, and thrown away. In the fixture 300 opened no caller that 100 had not opened. 100 is also LLVM's default, so `-import-instr-limit=100` changes nothing.

**Threads are safe.** rustc optimizes modules in several threads of one process. With two jobs the three plugins wrote byte for byte what they wrote with one.

## 2. How much code opens up

Mean over the 25 Train workloads, each with the same weight, in % of the instructions outside libc. Without LTO this harness gives what Wave B published (57.03 against 57.00 explained), so the two can be compared.

| | no LTO | ThinLTO 100 | ThinLTO 300 |
|---|---|---|---|
| **whole** (complete contract) | 72.02 | 72.02 -> 73.39 (1.019x) | 72.02 -> 73.40 (1.019x) |
| **explained** | 57.03 | 57.03 -> 58.39 (1.024x) | 57.03 -> 58.40 (1.024x) |
| **firm** (without the weakest kind of claim) | 54.80 | 54.80 -> 56.14 (1.025x) | 54.80 -> 56.14 (1.025x) |
| stopped by another crate, among other things | 8.60 | 8.60 -> 8.93 (1.038x) | same as 100 |
| **stopped by another crate and nothing else** | 5.81 | **5.81 -> 5.66 (0.974x)** | same as 100 |
| stopped by std and nothing else | 0.43 | 0.43 -> 0.07 (0.163x) | same as 100 |
| stopped by the allocator and nothing else | 6.64 | 6.64 -> 6.44 (0.970x) | same as 100 |

**ThinLTO opens 0.15 of the 5.81 points.** The gain of 1.4 points comes from elsewhere: std is compiled again with the program, so its small functions are inlined and the larger ones get contracts.

The ten workloads with the most code stopped by other crates, whole %:

| Workload | touched by other crates, no LTO | no LTO -> ThinLTO 100 | what stands in the way |
|---|---|---|---|
| `lz4_decompress` | 97.1% | 2.4 -> 2.4 (1.000x) | two `#[cold] #[inline(never)]` helpers in `lz4_flex` |
| `xml_rs` | 29.1% | 8.7 -> 8.8 (1.013x) | `Lexer::dispatch_char`, a large state machine |
| `http` | 24.7% | 53.3 -> 60.4 (1.132x) | `Bytes::split_off`, `Bytes::copy_from_slice` |
| `uuid` | 17.3% | 66.8 -> 71.9 (1.076x) | `Uuid::parse_str` |
| `pulldown_cmark` | 15.3% | 30.9 -> 36.5 (1.182x) | `unicase` tables, the parser |
| `claxon` | 12.6% | 87.0 -> 88.7 (1.019x) | `predict_fixed` and others, and the allocator |
| `csv_core` | 8.9% | 77.0 -> 76.9 (0.999x) | `Reader::read_field` |
| `semver` | 6.4% | 59.2 -> 60.8 (1.027x) | `Version::parse` |
| `json_rust` | 1.8% | 60.5 -> 67.0 (1.109x) | almost nothing left |
| `image_gif` | 1.4% | 97.6 -> 97.6 (1.000x) | almost nothing left |

Mean of these ten: 54.33 -> 57.09 (1.051x) whole, 45.40 -> 48.27 (1.063x) explained, 45.27 -> 48.15 (1.064x) firm. Limit 300 differs from limit 100 by at most 0.01 points in any mean.

These are entry points of parsers with hundreds of instructions, or functions whose author forbade inlining. No import limit reaches either.

**What would open them.** Of the 5.81 points, 3.90 call only functions that already have a complete contract in their own crate. A summary handed from crate to crate would be enough there, without LTO and without inlining. But do not read too much into that: **3.89 of the 3.90 points are `lz4_decompress` alone.** Everywhere else the called function has no complete contract in its own crate either.

**Forcing the inliner does not work either.** With limit 300 and three times LLVM's inlining threshold (`-inline-threshold=750`) the fixture's 200-instruction function does get inlined. On the real program complete contracts go down, 73.40% -> 73.02% (0.995x), code stopped by other crates alone goes 5.66 -> 5.84 points, and `.text` grows from 1,164 to 1,596 kB (1.37x). Bigger functions are harder to describe, and more of them are too long.

**Fat LTO is the better lever, once the plugins are ready for it.** There is only one module, so other crates block nothing any more. Today complete contracts still fall, 72.02% -> 68.35% (0.949x), because of a flaw in the plugin: under fat LTO it runs function by function, and a caller that comes before its callee finds the loops of the callee not yet described. 10.03 points are lost to this order and to nothing else. Visited in the right order, fat LTO should give about 72.0% -> 78.4% (1.09x). That is an estimate and not a measurement.

## 3. What it does to speed

**Instructions**, geometric means. Pare here means proved hints and the kernels of the safe default in one build, without a profile. It is always compared with native code of the same LTO mode.

| | no LTO | ThinLTO 100 | ThinLTO 300 |
|---|---|---|---|
| Pare against native, the 10 blocked workloads | 0.999x | 1.000x | 1.000x |
| Pare against native, all 25 | **0.831x** | **0.879x** | 0.879x |
| of that without any proof (placebo) | 0.998x | 1.000x | 1.000x |
| ThinLTO against no LTO, native, the 10 | | 0.969x | 0.969x |
| ThinLTO against no LTO, native, all 25 | | 0.987x | 0.987x |

- **On the ten workloads this was about, Pare gains nothing in any mode.** No code opened there that a kernel or a hint applies to.
- The mean over all 25 comes from six programs: `hex` 0.103x, `adler2` 0.182x, `num_bigint` 0.716x, `yazi_compress` 0.876x, `yazi_decompress` 0.879x, `lz4_compress` 0.966x. ThinLTO keeps all of them but one.
- **`hex` loses its encode kernel under ThinLTO: 0.103x -> 0.412x.** The loop is the same, but it is now inlined into its caller, where the digit table is a known constant. The planner looks for two reads of an unknown table and answers "not two table lookups". The proof should be easy, and the pattern has to learn it.
- ThinLTO itself saves native code 1.3% of the instructions, most in `semver` (0.894x), `http` (0.915x) and `uuid` (0.929x).

**Time.** Sixteen programs: the ten blocked ones and the six where Pare saves instructions. Each was linked in 32 random orders, and all six builds of an order took turns. The ± is half of the 95% interval over the orders. The goal was ±0.8% and no program reached it, because the machine was busy (section 10). So read this table as precise to about 2%.

| The most blocked | Pare / native, no LTO | Pare / native, ThinLTO 100 | Pare / native, ThinLTO 300 | native, no LTO -> ThinLTO 100 |
|---|---|---|---|---|
| `lz4_decompress` | 1.022x ±0.042 | 0.995x ±0.023 | 1.018x ±0.027 | 0.088 -> 0.089 ms (1.019x ±0.033) |
| `xml_rs` | 1.007x ±0.027 | 0.993x ±0.030 | 0.998x ±0.026 | 8.76 -> 8.42 ms (0.961x ±0.030) |
| `http` | 1.002x ±0.044 | 0.980x ±0.034 | 0.985x ±0.023 | 0.514 -> 0.463 ms (0.908x ±0.025) |
| `uuid` | 1.009x ±0.020 | 0.990x ±0.014 | 0.992x ±0.008 | 0.267 -> 0.256 ms (0.957x ±0.016) |
| `pulldown_cmark` | 0.996x ±0.019 | 1.005x ±0.022 | 1.028x ±0.019 | 1.51 -> 1.53 ms (1.009x ±0.017) |
| `claxon` | 0.997x ±0.015 | 0.990x ±0.015 | 0.997x ±0.010 | 0.597 -> 0.588 ms (0.987x ±0.014) |
| `csv_core` | 1.010x ±0.015 | 1.003x ±0.019 | 1.016x ±0.015 | 0.385 -> 0.383 ms (0.995x ±0.015) |
| `semver` | 0.999x ±0.032 | 0.994x ±0.021 | 0.997x ±0.031 | 0.283 -> 0.243 ms (**0.863x** ±0.018) |
| `json_rust` | 1.013x ±0.018 | 1.004x ±0.015 | 1.013x ±0.017 | 0.186 -> 0.178 ms (0.959x ±0.023) |
| `image_gif` | 0.992x ±0.049 | 0.970x ±0.049 | 1.015x ±0.042 | 179 -> 174 ms (0.986x ±0.095, too noisy to use) |
| **geometric mean** | **1.005x** | **0.993x** | **1.006x** | **0.963x** |

| Where Pare saves instructions | Pare / native, no LTO | Pare / native, ThinLTO 100 | Pare / native, ThinLTO 300 | native, no LTO -> ThinLTO 100 |
|---|---|---|---|---|
| `hex` | **0.144x** ±0.007 | 0.511x ±0.009 | 0.509x ±0.009 | 0.242 -> 0.243 ms (1.004x ±0.010) |
| `adler2` | **0.236x** ±0.006 | 0.237x ±0.006 | 0.236x ±0.006 | 0.220 -> 0.219 ms (0.994x ±0.009) |
| `yazi_decompress` | 0.846x ±0.036 | 0.919x ±0.025 | 0.923x ±0.025 | 0.308 -> 0.283 ms (0.921x ±0.044) |
| `num_bigint`, second try | 0.821x ±0.017 | 0.823x ±0.019 | 0.810x ±0.013 | 3.96 -> 3.93 ms (0.994x ±0.018) |
| `lz4_compress` | 0.996x ±0.020 | 0.992x ±0.022 | 0.981x ±0.019 | 0.151 -> 0.153 ms (1.013x ±0.017) |
| `yazi_compress` | 1.002x ±0.013 | 1.001x ±0.016 | 1.002x ±0.019 | 1.012 -> 1.002 ms (0.990x ±0.013) |
| **geometric mean** | **0.536x** | **0.671x** | **0.667x** | **0.985x** |

- **On the blocked workloads the clock says the same as the instruction count: nothing.** Of these 30 intervals 28 contain 1. The two others (`csv_core` and `pulldown_cmark` with limit 300) are 2% to 3% slower, and with limit 100, which gives nearly the same code, they are not. By chance alone one or two of 30 should miss.
- **ThinLTO alone makes these ten about 4% faster**, mostly `semver` and `http`. That is LLVM's work and not Pare's.
- **Four programs are clearly faster with Pare: `hex`, `adler2`, `num_bigint`, `yazi_decompress`.** The other two only save instructions: `yazi_compress` executes 12% fewer and takes the same time.
- **`num_bigint` had to be timed twice.** The first try gave 0.966x ±0.092. Most of its 32 orders said about 0.8x, but ten in a row said 0.93x to 1.57x, and with ThinLTO most of the same ten were off as well. So it was the machine and not the layout. In that try native code took 7.8 ms, in the second one 3.9 ms.
- **The gain of a kernel depends on the state the processor is in.** `adler2` is normally at 0.25x. When native code runs 1.8x slower than usual, the ratio is 0.46x on one processor and 0.21x on another. My guess is an E-core in one case and a shared P-core in the other. From inside WSL I cannot tell. A single number for "how much faster" hides this.
- The other nine Train workloads were not timed. There the instruction count moves by less than 0.1%, except for `hound` (0.973x without LTO). The placebo shows the same 0.973x there, so no proof is behind it.

## 4. Compile time

The Train program with its 25 workloads, built from nothing with one job, five rounds. In CPU seconds, first the best of five and then the median. The same build takes up to 1.8 times as long from one round to the next (native with limit 300: 36.4 to 66.8), so small differences here mean little.

| | no LTO | ThinLTO 100 | ThinLTO 300 |
|---|---|---|---|
| native, best | 32.0 | 32.0 -> 37.8 (1.18x) | 32.0 -> 36.4 (1.14x) |
| native, median | 39.1 | 39.1 -> 41.8 (1.07x) | 39.1 -> 42.9 (1.10x) |
| native -> with contracts written, best | 32.0 -> 47.6 (1.49x) | 37.8 -> 58.9 (1.56x) | 36.4 -> 89.9 (2.47x) |
| the same, median | 39.1 -> 60.6 (1.55x) | 41.8 -> 69.8 (1.67x) | 42.9 -> 96.1 (2.24x) |
| native -> with the finished plan applied, best | 32.0 -> 46.0 (1.44x) | 37.8 -> 49.1 (1.30x) | 36.4 -> 53.0 (1.46x) |
| the same, median | 39.1 -> 57.4 (1.47x) | 41.8 -> 57.2 (1.37x) | 42.9 -> 56.4 (1.31x) |
| `.text`, native | 1,163 kB | 1,163 -> 1,196 kB (1.03x) | 1,163 -> 1,199 kB (1.03x) |
| `.text`, native -> Pare | 1,163 -> 1,167 kB (1.004x) | 1,196 -> 1,201 kB (1.004x) | 1,199 -> 1,204 kB (1.004x) |

- ThinLTO costs 7% to 18% more CPU time than no LTO. The limit makes no visible difference for native code.
- Limit 300 makes writing the contracts slower in all five rounds (90 to 102 s against 59 to 85 s) and brings nothing for it.
- Applying a finished plan costs 30% to 47% on top of a native build.
- **Finding the proofs is what really costs, and it is not in the table.** Done once from an empty store, contracts took 684 CPU seconds without LTO and 843 with ThinLTO 100, and the hints another 172 and 177. After that they come from the store.
- The build that writes contracts produces the same machine code as the native one, byte for byte, in all three modes.

## 5. The crates' own tests

In each mode every suite ran once native and once with every hint and every kernel that could be proved in the crate and in what it depends on. Compared are the outcome of every single test and the number of suites.

| Crate | tests that pass | no LTO: outcome, hints + kernels | ThinLTO 100: outcome, hints + kernels |
|---|---|---|---|
| `pulldown-cmark` | 1,452 | same, 73 + 263 | same, 41 + 791 |
| `roxmltree` | 315 | same, 7 + 7 | same, 13 + 47 |
| `json` | 220 | same, 9 + 24 | same, 9 + 95 |
| `http` | 208 | same, 28 + 22 | same, 29 + 50 |
| `num-bigint` | 204 | same, 191 + 4 | same, 545 + 1 |
| `xml-rs` | 147 | same, 50 + 21 | same, 78 + 589 |
| `csv-core` | 102 | same, 0 + 4 | same, 0 + 2 |
| `lz4_flex` | 74 | same, 25 + 0 | same, 28 + 0 |
| `uuid` | 62 | same, 0 + 0 | same, 0 + 0 |
| `claxon` | 46 | same, 11 + 14 | same, 21 + 14 |
| `semver` | 38 | same, 1 + 12 | same, 1 + 70 |
| `base32` | 26 | same, 1 + 0 | same, 0 + 0 |
| `hex` | 25 | same, 1 + 1 | same, 0 + 0 |
| `adler2` | 10 | same, 0 + 4 | same, 0 + 1 |
| **all 14** | **2,929** | **2,929 of 2,929** | **2,929 of 2,929** |

With limit 300 I ran four crates only (`hex`, `adler2`, `num-bigint`, `semver`): 277 of 277 the same. All 25 Train workloads compute the right result in every mode and in every arm, and every timed run was checked as well.

What this does not show:

- 40 more tests fail here natively (24 in `claxon`, 16 in `xml-rs`). They fail in the same way with Pare.
- **Under ThinLTO nearly all kernels in these suites are scans (1,659 of 1,660).** The kernels that bring the speed, `hex_decode` and `limbs`, do not occur in a single one of the ThinLTO suites. They run only in the 25 workloads.
- Hints and kernels go into the crate and its real dependencies. The test functions, std, and packages that only the tests use stay native. In `hex` I left out the test that compares the version with the README, because it brings `regex` and `syn` along.

## 6. What Batch 2's unified emitter has to handle

In order of what they cost. I changed none of this, since the plugins belong to other tracks.

1. **Fat LTO: kernels and hints never run.** They register `OptimizerEarly` only, and fat LTO fires that before the link, never after. They have to register `VectorizerStart` as well, as the contract plugin does. That hook works on one function at a time, so an emitter there must not add helper functions to the module.
2. **Fat LTO: the contract plugin meets callers before callees** and then calls the callee incomplete. That costs 10.03 points. The first visit to a module should describe all its functions, callees first.
3. **The kernel plugin does not understand `-C target-cpu`.** It looks for `+avx2` in the attribute `target-features`. rustc writes that for `-C target-cpu=native`, but for `-C target-cpu=x86-64-v3` it writes only the name of the CPU. **With v3 every AVX2 kernel is skipped ("the function is not compiled for AVX2"), without a word on the screen.** This has nothing to do with LTO. It should ask LLVM's `TargetSubtargetInfo`. I passed `-C target-feature=+avx2,+bmi,+bmi2,+adx,+64bit` instead.
4. **Functions of std stay without kernels under ThinLTO.** std was compiled for plain x86-64, and its functions keep that attribute when they are compiled again. The same check refuses them, and there it is right. (Read in the code, not measured.)
5. **A name is no key.** 11 of 1,433 function names occur in several modules, and 10 of these with different code (without LTO: 18 of 2,089, 11 different). The x86 planner looks functions up by name only and plans nothing for a name with two fingerprints. That is safe and loses kernels. The key should be module and name.
6. **Names change more often.** ThinLTO renames private functions that another module needs (`.llvm.<hash>`: 56 with limit 100, 137 with 300). The hash belongs to the whole module, so any edit in it makes plans for these functions stale.
7. **A kernel can be lost by inlining** (`hex`, section 3).
8. **Everything gets bigger.** A program of 14 functions becomes 553, because std comes along. Proving hints for all of it is a waste. The harness proves them only for functions that make up 0.05% of some workload.
9. **The process summary of the contract plugin names one module**, although one rustc process now optimizes dozens. Harmless, but do not use it as a key.
10. **The guard against running twice should name both phases.** The plugins skip `ThinLTOPreLink`. rustc uses that phase before a fat link too, so nothing runs twice today. A toolchain that uses `FullLTOPreLink` would break this.

What already works: ThinLTO after the link, plugin order, threads, and what a user gets by default (`lto = false` with 16 units, which is ThinLTO inside one crate).

# Part B: layout

## 7. How much does the order of functions matter?

Six workloads, no Pare in any build. Every arm was linked in the same 32 random orders, and every order ran 31 times, in a random sequence over all arms, pinned to processor 0, with an environment of random size. That is about 4,000 runs per workload.

- **A** is LLVM's default (functions at multiples of 16).
- **B** adds `-align-all-functions=6` (multiples of 64).
- **C** is B plus `-x86-experimental-pref-innermost-loop-alignment=6`.
- **S** is the check of the clock: 32 copies of one program of arm A. Whatever S shows is noise of this machine and not layout.

Spread of the 32 orders (standard deviation, relative to the mean), and how many random orders it takes until the 95% interval of the mean is ±1%:

| Workload | | A | B | C | S, noise alone |
|---|---|---|---|---|---|
| `http` (Train) | sd | 1.86% | 1.86 -> 1.08 (0.58x) | 1.86 -> 0.93 (0.50x) | 0.88% |
| | IQR / min to max | 2.50% / 8.53% | 1.14% / 4.54% | 1.45% / 3.88% | 1.42% / 3.11% |
| | orders for ±1% | 14 | 5 | 4 | 3 |
| `roxmltree` (Train) | sd | 2.33% | 2.33 -> 1.60 (0.69x) | 2.33 -> 1.44 (0.62x) | 1.71% |
| | IQR / min to max | 3.48% / 8.69% | 2.14% / 7.31% | 1.63% / 6.52% | 2.00% / 6.52% |
| | orders for ±1% | 21 | 10 | 8 | 12 |
| `json_rust` (Train, control) | sd | 2.68% | 2.68 -> 1.50 (0.56x) | 2.68 -> 1.37 (0.51x) | 0.95% |
| | IQR / min to max | 3.88% / 9.90% | 1.53% / 6.59% | 1.80% / 4.72% | 1.47% / 3.35% |
| | orders for ±1% | 28 | 9 | 8 | 4 |
| `urlencoding` (Val-1) | sd | **5.22%** | 5.22 -> 1.36 (0.26x) | 5.22 -> 0.97 (0.19x) | 0.90% |
| | IQR / min to max | 3.33% / **21.22%** | 1.68% / 5.59% | 1.33% / 4.47% | 0.90% / 4.54% |
| | orders for ±1% | 105 | 8 | 4 | 4 |
| `url_parse` (Val-1) | sd | 2.70% | 2.70 -> 2.18 (0.81x, not certain) | 2.70 -> 2.20 (0.82x, not certain) | 0.69% |
| | IQR / min to max | 2.47% / 11.81% | 2.96% / 10.30% | 2.68% / 8.67% | 0.96% / 3.04% |
| | orders for ±1% | 28 | 19 | 19 | 2 |
| `toml` (Val-1) | sd | 0.66% | 0.66 -> 0.65 (0.98x, nothing) | 0.66 -> 0.70 (1.06x, nothing) | 0.66% |
| | IQR / min to max | 1.01% / 2.64% | 0.66% / 2.86% | 0.81% / 3.43% | 0.68% / 3.03% |
| | orders for ±1% | 2 | 2 | 2 | 2 |

"Not certain" and "nothing" mean that the 95% interval of the ratio, drawn over the orders, contains 1.

Time, mean over the 32 orders, with a 95% interval over the orders:

| Workload | A -> B | A -> C |
|---|---|---|
| `http` | 0.342 -> 0.345 ms (1.011x, 1.004 to 1.018) | 0.342 -> 0.336 ms (0.984x, 0.978 to 0.991) |
| `roxmltree` | 12.43 -> 12.69 ms (1.021x, 1.011 to 1.031) | 12.43 -> 12.02 ms (0.967x, 0.958 to 0.975) |
| `json_rust` | 0.134 -> 0.129 ms (0.965x, 0.954 to 0.976) | 0.134 -> 0.130 ms (0.968x, 0.958 to 0.978) |
| `urlencoding` | 0.203 -> 0.185 ms (0.913x, 0.895 to 0.932) | 0.203 -> 0.209 ms (1.030x, 1.012 to 1.051) |
| `url_parse` | 0.517 -> 0.518 ms (1.002x, 0.991 to 1.014) | 0.517 -> 0.489 ms (0.945x, 0.935 to 0.957) |
| `toml` | 1.445 -> 1.441 ms (0.998x, 0.994 to 1.001) | 1.445 -> 1.444 ms (1.000x, 0.996 to 1.003) |
| **geometric mean, Train rows** | **0.998x** | **0.973x** |
| geometric mean, all six | 0.984x | 0.982x |

Size of `.text`: Train program 1,163 -> 1,185 kB with B (1.019x) and 1,163 -> 1,218 kB with C (1.048x). Val-1 program 1,050 -> 1,078 kB (1.026x) and 1,050 -> 1,116 kB (1.062x).

**What this says.**

- **Aligned functions remove most of the noise that comes from the order**, in four of the five workloads that have any. On the Train rows the number of orders for ±1% falls from 63 to 24 with B and to 20 with C.
- **B is not free of side effects.** It makes `http` and `roxmltree` 1% to 2% slower and `json_rust` 3.5% faster. Alignment picks one layout for everybody, and that layout can be a good one or a bad one.
- **C is faster on all three Train rows.** Three workloads are no proof, and `urlencoding` gets 3% slower. This needs all 25 before anybody calls it a speedup.
- **The precompiled std is not aligned by either flag** without LTO. What is left of the noise can come from there.
- **An old number holds.** "Link order moves times by up to 21%" is `urlencoding` in arm A: 21.22% between the best and the worst of 32 orders. With B it is 5.59%.
- **The mean of S against A means nothing.** S is one order, so its mean is the luck of that order.

## 8. Why the time moves

For the hottest functions I looked at where each of the 32 orders put them relative to a 64-byte line (offset 0, 16, 32 or 48), and how much of the variance in arm A this explains. I tried the two to four hottest functions of each workload, and the table shows the one that explains most:

| Workload | Function | explains | time at offset 0, relative to the mean | chance |
|---|---|---|---|---|
| `urlencoding` | `dec::decode_binary` | **87.9%** | **0.906x**, the fast spot (32 is 1.045x) | 0.0005 |
| `json_rust` | `DumpGenerator::write_json` | 55.6% | 0.986x (32 is 1.032x) | 0.0005 |
| `roxmltree` | `parse::_normalize_attribute` | 53.7% | **1.029x, the slow spot** (16 is 0.979x) | 0.0005 |
| `http` | `PathAndQuery::from_shared` | 34.0% | **1.021x, the slow spot** (16 is 0.989x) | 0.002 |
| `url_parse` | `Parser::parse_path` | 20.6% | 1.021x | 0.024, nothing certain after four tries |
| `toml` | `parse_document` | 15.0% | 0.996x | 0.066, so nothing |

**This explains arm B well.** `-align-all-functions=6` puts every function at offset 0. Where 0 is the fast spot the program gets faster (`urlencoding`, `json_rust`), where it is the slow spot it gets slower (`roxmltree`, `http`). The direction and rough size match in all four. So B is no optimization. It pins the dice.

In `url_parse` no single function explains much, and that is the workload where alignment hardly helps. What else moves it (branches that share a predictor entry, pages) I did not find out.

**The stack is mostly innocent.** One program, one order, 16 sizes of the environment, 31 rounds each: five of the six workloads show nothing that repeats beyond 1%. `http` does (sd 1.42%, 1.22% repeatable). Turning address randomization off (`setarch -R`) does not make anything reliably calmer: `http` 1.42 -> 1.93%, `roxmltree` 2.86 -> 4.19%, `urlencoding` 1.13 -> 0.71%. The harness gives every run a random size, so this ends up in the average and not in the result.

## 9. How this was measured, and what I had to throw away

- **A single run of these workloads is too short for the clock.** `http` takes 0.35 ms. My first version timed one run per process, and 32 copies of the *same* program spread by 11.6%. Now a process repeats its work for about 20 ms and prints the first run and the median of the others.
- **Medians do not work on this machine.** About a third of all runs take 1.4 to 1.7 times as long, with nothing in between. It looks like an E-core or a shared P-core, which cannot be checked from inside WSL. An order is therefore described by the time that a fifth of its runs stay below. I chose that on arm S alone, before looking at A, B and C again: its spread fell from 7.0% to 1.7%.
- All tables above come from the last method. The results of the two earlier ones were thrown away.
- **The first run in a process is much noisier** (page faults, empty caches). It is recorded as `cold`. `tools/pare_bench` times the first run, so its published times contain that noise.

## 10. The adaptive stopping module

`tools/pare_thinlto/adaptive_layout.py`, 204 lines, only the standard library.

```python
from pare_thinlto import adaptive_layout as al
r = al.compare({"native": al.Orders(target_a, "na", folder), "pare": al.Orders(target_b, "pa", folder)}, al.Clock(name, data, expected_result), target=0.008)
r["ratio"]["pare"]   # {"mean": ..., "half_width": ..., "spread": ...}
r["converged"]       # False if it ran out of orders. It never pretends
```

- **The unit is the order, not the run.** 1,000 runs of one build measure the luck of that build very precisely.
- It links a new random order, times all arms in it, and stops when the half-width of the 95% interval of every ratio is below the target **at two looks in a row**, with at least 8 orders.
- After the first 8 orders it computes how many rounds per order are worth their time (Kalibera and Jones 2013).
- In simulation the interval contains the true ratio in at least 92% of 400 trials, although the rule looks again and again. The test suite pins this.
- A run that lost the processor to something else is repeated. That is decided by counting context switches, without looking at the time, so it cannot favour an arm.

**How it did in practice.** I ran the rule over the recorded runs of section 7 (at most 32 orders):

| Workload | A -> C, ±2% | A -> C, ±0.8% | B -> C, both arms with aligned functions, ±0.8% |
|---|---|---|---|
| `toml` | stops at 12 | stops at 20 | stops at 16 |
| `http` | 12 | 28 | 20 |
| `json_rust` | 16 | not within 32 (±1.1%) | 24 |
| `urlencoding` | not within 32 (±2.1%) | not within 32 (±2.1%) | 32 |
| `roxmltree` | 12 | not within 32 (±0.9%) | not within 32 (±0.81%) |
| `url_parse` | 16 | not within 32 (±1.1%) | not within 32 (±1.0%) |

- **±0.8% is a hard target.** With LLVM's default alignment 32 orders are enough for two of six workloads. If both arms are built with `-align-all-functions=6`, they are enough for four. ±2% usually takes 12 to 16 orders.
- **In the live runs of section 3 it never stopped early: 0 of 16.** Other agents used most of the machine that evening, and the ratio of one order had a standard deviation of 5.7% (median). At that level ±0.8% would take about 190 orders. 32 orders give ±2%, and that is what the tables there show. Every one of these results is marked as not converged.
- **My advice:** build both arms with `-align-all-functions=6` for a comparison, use ±2% for a first look, and ask for ±0.8% only on a quiet machine. But then check a win once more with the default alignment, because that is what users run.

## 11. Slips and limits

- **Blindness:** two of my text searches over `tools/` also ran through files of the Val-2 benchmark. I had not excluded them. The first printed the names of two files, the second printed nothing from them. I opened none and used nothing from them.
- **CPU gate:** builds, proofs, benchmarks and the full test suite went through `pare_slot.py`. A few unit tests of under a second and short scripts that read results did not.
- **Interrupted jobs:** several background workers were stopped by a time limit of two hours or by me. Every step saves its results one by one and went on from there. Compile times taken while the machine was overloaded were thrown away and taken again.
- **Not measured:** hints chosen by a profile, `lto = "fat"` with working kernels, AMD processors, and layout on more than six workloads.

## 12. How to run it again

Every line goes through `pare_slot.py --`. Results land in `target/pare-thinlto/`, and a step that was interrupted goes on where it stopped.

```
H="python3 -B tools/pare_thinlto/thinlto_harness.py"
$H build MODE native survey      # MODE: off, thin100, thin300
$H cover MODE                    # coverage
$H build fat native survey && $H reach fat   # complete contracts only, the same for inline1
$H build MODE pare placebo       # proves the plan first
$H count MODE                    # instructions
$H clock off,thin100,thin300 hex adler2 ...
$H tests MODE hex adler2 ...     # the crates' own tests
$H compile off,thin100,thin300 0 # one round of compile times
python3 -B tools/pare_thinlto/hooks.py
python3 -B tools/pare_thinlto/layout_study.py build train A B C
python3 -B tools/pare_thinlto/layout_study.py measure http
python3 -B tools/pare_thinlto/report.py
python3 -B tools/test_pare_thinlto.py
```

The test suite ran twice in a row on the final code: 31 of 31 passed both times, in 21 seconds each. Only `report.py`, which prints the tables, was changed after that.
