# Layer 2A: proved facts back into the compiler

Track 6, branch `feat/p2-opt-compiler-hints`, 2026-12-23. Based on 020c878.

## The short version

Layer 1 proves things about compiled Rust that LLVM 23 does not know. This work hands such facts back to `rustc` and measures what happens.

- **It works, and it is safe so far.** 53 real workloads (25 Train, 28 Val) built with hints give the right result every time. 1,323 tests from 12 crates also pass, exactly those that pass without hints.
- **Fewer instructions, in a few places.** Five workloads execute 2% to 14% fewer instructions because of proofs. The best are yazi_decompress (0.861x) and yazi_compress (0.876x). jpeg_decoder (0.955x) is the best on Val, which nothing was tuned on.
- **On the clock much less is left.** yazi_decompress and jpeg_decoder are about 3% faster. yazi_compress runs 12% fewer instructions in the same time. bzip2_decompress is 2% to 4% slower. Everything else is too small to tell from chance. Over all 53 workloads the average is 1.000x.
- **Most crates do not change.** 32 of 53 workloads execute the same number of instructions, to within 0.05%. Panics are rarely what makes a well written crate slow. Even deleting every panic branch by force, without any proof, helped only about a third of the Train workloads.
- **One kind of hint is useless today.** Small tables fired 10 times on Val, never in hot code, and made the functions they touched slightly slower.
- **Sibling tracks were running during the timings.** The load was 12 to 14 in the first two passes and 3 to 9 in the last one, on 32 threads. The instruction counts are exact and do not depend on that. The times should be measured again on a quiet machine after the merge.

## How it works

1. `rustc` runs once with both plugins only watching. The contract plugin writes contracts, the hint plugin writes a fingerprint of every function.
2. `planner.py` guesses what might be useful and sends every guess through `hacks.gate`. Only what Bitwuzla and Z3 both prove becomes a hint. The result is `hints.json`, with a checksum.
3. `rustc` runs again. `libpare_hints.so` compares each function with its fingerprint, applies the hints, and lets LLVM simplify the changed functions once more.

| Hint | What it does | Condition | Train | Val |
|---|---|---|---|---|
| Edge (H1) | A way out of a branch that is never taken is removed, with the panic behind it if there is one | none | 339 (230 panics) | 294 (231 panics) |
| Bit (H1) | A condition that never changes becomes a constant | none | 8 | 14 |
| Table (H2) | A chain of branches over a small number becomes one table load | none | 0 | 10 |
| Loop copy (H3) | A second copy of a loop without its panics, behind a test in front of the loop | the test itself | 52 | 65 |

The loop copy is the only hint that relies on a condition. The planner proves "if this exact test succeeds, these panics cannot happen". The pass emits that exact test. If it fails, the old loop runs, unchanged. So no check is ever dropped.

What Layer 1 proves only for a fast path (1,601 regions) is counted and skipped. It never becomes a hint.

## Results

Instructions are Callgrind counts inside the workload. Times are paired runs on CPU 0, the four builds in turn, every other round backwards. 400 rounds per workload (250 or 40 for the five longest), median ratio with a 95% interval. The ratio compares runs of the same round, so it is not exactly the quotient of the two medians next to it.

**Placebo** is the control that matters. It simplifies the same functions once more and applies no hint. Whatever the placebo gains is not due to a proof.

| Workload | Split | Hints in code it runs | Instructions, native -> hints | Placebo | Without loop copies | Time in ms, native -> hints | 95% interval |
|---|---|---|---|---|---|---|---|
| yazi_decompress | Train | 13 | 6,135,841 -> 5,281,745 (0.861x) | 1.006x | 0.987x | 0.295 -> 0.285 (0.969x) | 0.961 to 0.980 |
| yazi_compress | Train | 14 | 9,424,891 -> 8,256,792 (0.876x) | 1.002x | 1.000x | 0.724 -> 0.724 (0.996x) | 0.990 to 1.000 |
| jpeg_decoder | Val | 12 | 118,285,209 -> 112,953,505 (0.955x) | 1.001x | 1.004x | 5.470 -> 5.309 (0.971x) | 0.966 to 0.975 |
| lz4_compress | Train | 5 | 1,560,486 -> 1,507,650 (0.966x) | 0.995x | 0.966x | 0.169 -> 0.167 (0.987x) | 0.982 to 0.994 |
| bmp | Val | 2 | 5,956,890 -> 5,809,437 (0.975x) | 1.000x | 0.975x | 0.292 -> 0.294 (1.004x) | 0.995 to 1.012 |
| bzip2_decompress | Val | 8 | 17,579,908 -> 17,703,141 (1.007x) | 1.026x | 0.967x | 1.629 -> 1.711 (1.043x) | 1.035 to 1.047 |
| num_bigint | Train | 22 | 62,100,540 -> 61,705,503 (0.994x) | 0.997x | 0.994x | 3.240 -> 3.240 (0.999x) | 0.997 to 1.003 |
| http | Train | 3 | 8,030,686 -> 8,017,353 (0.998x) | 1.000x | 0.998x | 0.327 -> 0.324 (0.988x) | 0.983 to 0.994 |
| json_rust | Train | 3 | 3,053,347 -> 3,050,201 (0.999x) | 1.000x | 0.999x | 0.144 -> 0.138 (0.962x) | 0.959 to 0.968 |
| rkyv | Val | 1 | 2,487,986 -> 2,485,982 (0.999x) | 1.000x | 0.999x | 0.170 -> 0.169 (0.994x) | 0.989 to 1.003 |
| roxmltree | Train | 13 | 237,075,343 -> 236,872,555 (0.999x) | 0.999x | 0.999x | 12.972 -> 12.012 (0.925x) | 0.918 to 0.933 |
| fst_query | Val | 3 | 26,227,226 -> 25,951,285 (0.989x) | 0.989x | 0.989x | 1.468 -> 1.469 (0.999x) | 0.995 to 1.006 |
| claxon | Train | 3 | 7,239,618 -> 7,141,286 (0.986x) | 0.986x | 0.986x | 0.423 -> 0.421 (0.998x) | 0.991 to 1.007 |
| toml | Val | 7 | 21,054,831 -> 20,995,743 (0.997x) | 0.997x | 0.997x | 1.642 -> 1.638 (0.996x) | 0.989 to 1.004 |
| hound | Train | 1 | 13,299,952 -> 12,519,946 (0.941x) | 0.941x | 0.941x | 0.727 -> 0.711 (0.979x) | 0.972 to 0.983 |
| url_parse | Val | 3 | 11,387,350 -> 10,728,875 (0.942x) | 0.942x | 0.942x | 0.518 -> 0.505 (0.974x) | 0.969 to 0.979 |
| serde_json_write | Val | 2 | 10,322,252 -> 10,015,504 (0.970x) | 0.970x | 0.970x | 0.603 -> 0.590 (0.987x) | 0.974 to 0.995 |
| nalgebra | Val | 1 | 734,840 -> 736,839 (1.003x) | 1.003x | 1.003x | 0.045 -> 0.046 (1.012x) | 0.997 to 1.029 |
| tinyjson | Val | 3 | 28,047,564 -> 27,939,658 (0.996x) | 0.996x | 0.996x | 1.727 -> 1.728 (1.001x) | 0.996 to 1.008 |
| libflate_decompress | Val | 7 | 5,761,995 -> 5,526,442 (0.959x) | 0.959x | 0.959x | 0.373 -> 0.365 (0.982x) | 0.978 to 0.986 |
| bzip2_compress | Val | 50 | 44,268,119 -> 44,143,350 (0.997x) | 0.992x | 0.997x | 4.357 -> 4.432 (1.014x) | 1.010 to 1.017 |

The rows are sorted by what the proofs do, that is hints against placebo. The other 32 workloads are in the appendix.

**How to read the times.** A program can get faster or slower just because its code moves to another address. That is worth up to 7% here, in both directions, and it repeats in every run, so the narrow intervals do not show it. I checked this for the largest changes in the appendix. postcard takes 1.01x with the placebo and 1.07x with hints, and its hot function is the same machine code in both, only at another address. wildmatch takes 1.07x with all hints and 0.99x without loop copies, again with the same machine code for its hot function. The same goes for xml_rs (1.05x). In nine out of ten cases the unchanged workloads stay within 3%. A time ratio inside that range says nothing about the hints.

The workloads that the proofs changed most, timed in three separate passes:

| Workload | Time, three passes | Verdict |
|---|---|---|
| yazi_decompress | 0.946x, 0.964x, 0.969x | about 3% to 5% faster |
| jpeg_decoder | 0.981x, 0.971x, 0.971x | about 2% to 3% faster |
| lz4_compress | 0.990x, 0.990x, 0.987x | perhaps 1% faster |
| yazi_compress | 1.011x, 1.002x, 0.996x | no gain, in spite of 12% fewer instructions |
| bmp | 1.002x, 0.997x, 1.004x | no gain |
| num_bigint | 0.998x, 1.002x, 0.999x | no gain |
| bzip2_decompress | 1.025x, 1.015x, 1.043x | 2% to 4% slower |

The likely reason for yazi_compress: a bounds check that never fails is predicted, and the processor does it next to the real work. Taking it away saves instructions and hardly any time. In yazi_decompress LLVM also finds more to do with the clean loops: `inflate` gets 91 instructions on 256-bit registers where the placebo has 51. jpeg_decoder has no vector code in that function in either build. It gains from fewer checks per pixel.

### Why the winners win

- **yazi_compress**: `find_match` compares bytes with three bounds checks per turn. One test in front of the loop replaces all three. The function drops from 4,623,638 to 3,434,785 instructions (0.743x).
- **yazi_decompress**: ten loop copies in `inflate`, mostly byte copies with two checks per byte. 4,389,560 -> 3,503,696 (0.798x).
- **jpeg_decoder**: one loop copy in `upsample_row`. 16,135,200 -> 10,292,400 (0.638x). This is a Val crate, and nothing was tuned on Val.
- **lz4_compress** and **bmp**: panics and branches that can never happen, removed for good. No test at run time.
- **num_bigint**: small. One dead branch in `from_radix_digits_be` takes that function from 396,010 to 237,546 (0.600x), but it is under 1% of the run. The hot loop, `montgomery`, barely moves.

### What got worse, and why

- **bzip2_decompress**: the proofs without a condition help (0.967x). The four loop copies in `decompress` then cost more than they save and take it to 1.007x. The likely reason is that these loops run only a few turns, so the test in front does not pay. On the clock that is 1.04x, against 0.99x without the loop copies. The placebo is as slow (1.04x), so part of it may be the extra simplification. My cost rule was chosen on Train and gets this one wrong. I left it that way, because fixing it now would be tuning on Val.
- **bzip2_compress**: 0.997x with hints, but 0.992x with the placebo. The hints cost 0.5% here.
- **nalgebra**: 1.003x, the same as the placebo. The extra simplification does it.
- **Tables (H2)**: `lookup_ml_code` in ruzstd 1,380 -> 1,818, `lookup_ll_code` 1,332 -> 1,610, `Marker::from_u8` in jpeg_decoder 4,932 -> 5,480. LLVM handles such chains better than one load does. On Train no table passes the cost rule at all.

### Gains that are not ours

roxmltree is 0.925x on the clock with the same number of instructions. The placebo already gets 0.948x, so most of that has nothing to do with proofs. json_rust (0.962x, placebo 0.984x) is a similar case.

In instructions, url_parse (0.942x), hound (0.941x), libflate_decompress (0.959x), serde_json_write (0.970x), claxon (0.986x) and fst_query (0.990x) gain just as much with the placebo. They profit from a second round of LLVM's own simplification at this place in the pipeline. That may be worth a look, but no proof is involved.

### Why most of the rest is flat

- 10 of the 32 flat workloads spend at least 99% of their instructions in functions that contain no panic at all: adler2, siphasher, uuid, sha1, murmur3, xxh64, xxh3_keys, ahash, itoa, glam. There is nothing to remove.
- In most others the panics are there but cost next to nothing. The processor predicts them, and LLVM had no better code waiting behind them. The ceiling below shows that.
- In a few it would pay, and the proof is out of reach. In hex the panic depends on the data. csv_core needs an invariant of its state table. postcard needs the length of a varint loop.
- serde_json_parse and seq_io spend 64% and 39% of their instructions in malloc, memcpy and other code that was compiled before, which the plugin never sees.

As a ceiling I deleted every panic branch in the Train crates by force, which is unsound and was only a measurement. Best cases: yazi_decompress 0.758x, roxmltree 0.856x, yazi_compress 0.871x, hex 0.911x. So yazi_compress is already at its ceiling, and yazi_decompress gets a bit more than half of what is possible. roxmltree and hex are open. For more than half of the Train workloads even this changed less than 1%.

## What the compiler really deleted

From the statistics of the pass, over the functions it changed:

| Over all changed functions | Train, native -> hints | Val, native -> hints |
|---|---|---|
| Calls that end in a panic | 1,114 -> 1,044 (0.937x) | 1,209 -> 1,137 (0.940x) |
| Branches | 9,012 -> 8,943 (0.992x) | 8,671 -> 8,672 (1.000x) |
| LLVM instructions | 93,320 -> 93,937 (1.007x) | 93,681 -> 93,774 (1.001x) |
| Blocks | 17,249 -> 17,094 (0.991x) | 17,935 -> 17,677 (0.986x) |
| Branches, without loop copies | 8,725 -> 8,462 (0.970x) | 8,161 -> 8,017 (0.982x) |
| Hints applied / skipped | 395 / 4 | 381 / 2 |

Loop copies add code, so the hints build ends up with more instructions in the binary, even though it executes fewer.

## Checks

- **Right results.** All 53 workloads compute the known result in every build: 262 runs, 0 wrong.
- **The crates' own tests.** 1,323 tests from 12 crates, 2,395 hints applied in those builds, and the outcome of every test is the same as without hints. Crates: bmp, claxon, fst, jpeg-decoder, json-rust, libbzip2-rs, lz4_flex, num-bigint, roxmltree, semver, tinyjson, yazi. In claxon 24 more tests fail in both builds, because the tools `flac` and `metaflac` and a sample file are missing here. The tests of hound, wildmatch, postcard and rust-url cannot be built offline on this machine. I did not run the test suites of the other crates, because proving everything in a large test build takes many minutes. Their workloads are covered by the line above.
- **Tests of this package.** `tools/test_pare_opt_hints.py`, 30 tests, run twice, all green. They run every 32-bit input through one hinted loop, the first 2^24 through the other functions with unconditional hints, and both sides of the test in front of every loop copy.
- **Refused, as it should be.** A changed manifest, a hint for other code, a changed constant or callee, a branch that tests something else, a loop test that lets too much through, a table with one wrong entry, a fast-path proof, a loop copy that claims to need no test, a hint listed twice, numbers out of range.
- **The png trap.** The planner looks at `png::adam7::expand_pass_splat`, where the table is read at `T[i - 1]`. The exit that can be taken is not hinted.
- **No manifest, no change.** Without the environment variables the output of `rustc` is byte for byte the same.
- **Sanitizers.** The pass ran 486 times under ASan and UBSan with four random seeds, on the test sources and three crates. That includes damaged manifests and more than 10,000 applied hints that nobody proved. They may do anything to the program, but not break the compiler. The final code is clean. Earlier runs found bugs 2 and 3 below. libLLVM itself is not instrumented.
- **Proved twice.** `planner.py --recheck` proved all 782 hints of the measured builds again, without a cache, twice in a row. My first attempts refused a handful of them, a different set each time. The cause was the time budget of a single question. In every such case both solvers confirm the hint when they get more time, and no counterexample turned up. A completely new plan without a cache gives 384 of the 399 Train hints and 382 of the 383 Val hints, plus 7 others, for the same reason.
- `verifyFunction` runs on a trial copy first, then on the real function. No real build had a rejection.

## Bugs this found

All of them were in my own code. Number 1 and 4 hit real crates. None of them produced a wrong hint or wrong code.

1. **Use after free in the pass.** If a branch and its condition both had a hint, the pass deleted the condition too early and `rustc` crashed on `icu_provider`. Fixed, with a regression test.
2. **The same edge listed twice in a manifest crashed the compiler.** The planner never writes that. The sanitizer run found it with damaged manifests. The pass now refuses such a file.
3. **A position of 2^31 or more in a manifest overflowed.** Also found by the sanitizer run, also refused now.
4. **The planner stopped on roxmltree's test build.** A trial contract still claimed a proven memory range after its trip count was dropped. The schema check of Layer 1 caught it. Fixed, with a regression test.

The gate also did its job on me: my first shortcut for loop tests was wrong for loops with zero turns, and the solvers refused it.

## What you have to trust

- The solvers, the Layer 1 extractor, and LLVM itself.
- The recorder and the pass (about 1,100 lines of C++). They match places in the code to places in the proof.
- **The manifest.** The checksum protects against damage, not against someone who forges a file and its checksum. `planner.py --recheck` proves a manifest again from the contracts.

## Limits

- It needs two compiler runs with the same flags and paths. A changed function, or a changed function it calls, loses its hints until the next plan. Panic messages contain source paths, so moving the source has the same effect.
- Planning takes 252 s for the Train crates and 155 s for the Val crates with 3 workers, or 126 s and 81 s with a warm proof cache.
- Every region has a time budget. On a busy machine a few proofs do not finish, and those hints are missing from that plan. That costs speed, never correctness.
- `llvm.assume` is implemented and off by default. On Train it was sometimes better and sometimes worse, with no clear gain.
- Not used at `-O0` and not in the ThinLTO pre-link step.
- The four builds of a split are one program each, so the deleted panics are counted per split and not per workload.

## Next steps, in this order

1. Measure the times again on a quiet machine.
2. Give the cost rule for loop copies an idea of how many turns a loop runs. bzip2_decompress is the test case, but choose the rule on Train.
3. Switch tables off, or only allow them where LLVM leaves a real chain of branches in hot code.
4. Let the gate say whether it found a counterexample or ran out of time. Today it uses the same words for both.
5. State invariants for tables, for csv_core.

## How to run it

```
python3 -B tools/pare_opt_hints/bench_hints.py record          # both plugins watch
python3 -B tools/pare_opt_hints/bench_hints.py plan            # prove, write hints.json
python3 -B tools/pare_opt_hints/bench_hints.py arms            # native, placebo, facts, hints
python3 -B tools/pare_opt_hints/bench_hints.py check           # right results?
python3 -B tools/pare_opt_hints/bench_hints.py count           # Callgrind
python3 -B tools/pare_opt_hints/bench_hints.py time --rounds 400
python3 -B tools/test_pare_opt_hints.py                        # the tests
python3 -B tools/pare_opt_hints/sanitize.py                    # the pass under ASan and UBSan
```

## Appendix: the 32 workloads that did not change

| Workload | Split | Hints in code it runs | Instructions, native -> hints | Time in ms, native -> hints | 95% interval |
|---|---|---|---|---|---|
| ruzstd | Val | 17 | 9,695,499 -> 9,691,470 (1.000x) | 0.590 -> 0.591 (1.000x) | 0.992 to 1.007 |
| wildmatch | Val | 1 | 14,124,861 -> 14,121,345 (1.000x) | 0.745 -> 0.795 (1.068x) | 1.063 to 1.073 |
| pulldown_cmark | Train | 36 | 13,837,225 -> 13,836,205 (1.000x) | 1.028 -> 1.020 (0.991x) | 0.983 to 0.995 |
| xml_rs | Train | 4 | 125,959,239 -> 125,957,093 (1.000x) | 6.174 -> 6.509 (1.054x) | 1.047 to 1.060 |
| image_gif | Train | 4 | 1,703,798,221 -> 1,703,794,871 (1.000x) | 106.945 -> 107.635 (1.004x) | 0.997 to 1.021 |
| base32 | Train | 1 | 15,966,949 -> 15,966,945 (1.000x) | 0.596 -> 0.608 (1.016x) | 1.010 to 1.026 |
| adler2 | Train | 0 | 4,675,217 -> 4,675,217 (1.000x) | 0.180 -> 0.184 (1.021x) | 1.014 to 1.030 |
| siphasher | Train | 0 | 5,099,626 -> 5,099,626 (1.000x) | 0.280 -> 0.280 (0.998x) | 0.996 to 1.001 |
| uuid | Train | 0 | 1,808,036 -> 1,808,036 (1.000x) | 0.192 -> 0.192 (0.999x) | 0.996 to 1.003 |
| semver | Train | 0 | 5,838,026 -> 5,838,026 (1.000x) | 0.216 -> 0.215 (0.990x) | 0.985 to 0.995 |
| qoi_decode | Train | 0 | 96,076,631 -> 96,076,631 (1.000x) | 9.306 -> 9.462 (1.016x) | 1.009 to 1.020 |
| qoi_encode | Train | 0 | 127,957,686 -> 127,957,686 (1.000x) | 11.027 -> 11.240 (1.022x) | 1.016 to 1.026 |
| lz4_decompress | Train | 0 | 2,731,520 -> 2,731,520 (1.000x) | 0.091 -> 0.090 (0.994x) | 0.991 to 0.996 |
| csv_core | Train | 0 | 6,235,216 -> 6,235,216 (1.000x) | 0.313 -> 0.310 (0.989x) | 0.985 to 0.992 |
| hex | Train | 0 | 5,898,564 -> 5,898,564 (1.000x) | 0.199 -> 0.198 (0.992x) | 0.977 to 1.008 |
| sha1 | Train | 0 | 5,319,557 -> 5,319,557 (1.000x) | 0.199 -> 0.197 (0.996x) | 0.993 to 0.998 |
| murmur3 | Train | 0 | 2,091,002 -> 2,091,002 (1.000x) | 0.128 -> 0.127 (0.989x) | 0.986 to 0.993 |
| postcard | Train | 0 | 5,486,742 -> 5,486,742 (1.000x) | 0.435 -> 0.466 (1.072x) | 1.064 to 1.082 |
| fst_build | Val | 0 | 34,132,844 -> 34,132,844 (1.000x) | 3.158 -> 3.142 (0.996x) | 0.984 to 1.008 |
| percent_encoding | Val | 0 | 9,609,314 -> 9,609,314 (1.000x) | 0.927 -> 0.931 (0.997x) | 0.992 to 1.006 |
| serde_json_parse | Val | 3 | 13,726,232 -> 13,726,232 (1.000x) | 1.040 -> 1.042 (1.005x) | 0.993 to 1.014 |
| xxh64 | Val | 0 | 376,127 -> 376,127 (1.000x) | 0.053 -> 0.053 (1.001x) | 0.997 to 1.004 |
| xxh3_keys | Val | 0 | 971,398 -> 971,398 (1.000x) | 0.055 -> 0.054 (0.997x) | 0.989 to 1.006 |
| ahash | Val | 0 | 515,424 -> 515,424 (1.000x) | 0.039 -> 0.040 (1.017x) | 1.012 to 1.025 |
| bio_seq | Val | 0 | 14,414,336 -> 14,414,336 (1.000x) | 1.017 -> 1.001 (0.984x) | 0.978 to 0.988 |
| seq_io | Val | 0 | 3,710,214 -> 3,710,214 (1.000x) | 0.145 -> 0.144 (0.988x) | 0.969 to 1.014 |
| itoa | Val | 0 | 7,426,520 -> 7,426,520 (1.000x) | 0.576 -> 0.573 (0.995x) | 0.990 to 1.001 |
| glam | Val | 0 | 2,184,033 -> 2,184,033 (1.000x) | 0.161 -> 0.157 (0.998x) | 0.989 to 1.006 |
| urlencoding | Val | 0 | 4,350,739 -> 4,350,739 (1.000x) | 0.195 -> 0.194 (1.002x) | 0.991 to 1.012 |
| seahash | Val | 2 | 202,843 -> 202,843 (1.000x) | 0.035 -> 0.037 (1.015x) | 1.002 to 1.034 |
| unsigned_varint | Val | 0 | 5,971,270 -> 5,971,270 (1.000x) | 0.330 -> 0.331 (1.005x) | 1.000 to 1.011 |
| humantime | Val | 0 | 19,965,193 -> 19,965,193 (1.000x) | 0.967 -> 0.980 (1.015x) | 1.006 to 1.021 |
