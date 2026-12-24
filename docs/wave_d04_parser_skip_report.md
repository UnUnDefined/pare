# Wave D, Track 4: skipping runs inside one parser state, and 64 turns at a time for small states

Date: 2026-12-24. Branch `feat/wd-parser-skip`, based on `be2e14e`. New files only: `llvm-plugin/pare_x86_parsers.cpp`,
`llvm-plugin/build_x86_parsers.sh`, `tools/pare_opt_parsers/`, `tools/test_pare_opt_parsers.py`, this report.

All ratios are new / old. Below 1 is better.

## Verdict

**D2's stop rule is met.** It asks for `csv_core` and `json_rust` both below 0.93x in time over 24 random link orders.

| | Limit | Time, orders 1 to 24 | 95% interval | Slower than before in | |
|---|---|---|---|---|---|
| `csv_core` | 0.93x | 0.356 -> 0.199 ms (**0.554x**) | 0.537 to 0.564 | 0 of 24 orders | met, by far |
| `json_rust` | 0.93x | 0.175 -> 0.149 ms (**0.852x**) | 0.832 to 0.870 | 1 of 24 orders | met |

Three more sets of 24 orders agree: 0.559x to 0.568x and 0.849x to 0.881x. "Before" is what plain rustc makes. D2 does not say which baseline it means.

Read this before quoting the numbers:

- **`csv_core` is the real win.** The older layer gets nothing out of it, because its tables exist only at run time and the loop copies while it scans.
- **Most of the `json_rust` gain is not new.** The older layer (2B) alone gives 0.90x to 0.93x. This layer against that one is 0.937x (0.901 to 0.987). Against
  that baseline `json_rust` would miss the limit.
- **`roxmltree` and `pulldown_cmark` gain 1% to 8%, often within the noise.** `xml_rs` and `toml` gain nothing.
- **It makes some other programs worse.** Without a profile `urlencoding` runs 1.136x and `http` 1.086x the instructions. Over all 25 Train programs the geometric mean is 0.976x,
  over all 28 of Val-1 it is **1.006x, a small loss**. So this layer must not be on by default. It needs a profile or a better gate.
- **The prefix-XOR engine is fast in my own loops and useless in real ones so far.** On 1 MB of quotes, comments or escaped strings it takes 0.06x to 0.09x of the
  time. No program that I measured gains from it, and most of the loss of `http` is its doing.

## Results

Rust `-C opt-level=3 -C target-cpu=native` against the same with this layer. Instructions are Callgrind counts. Times are medians: per link order the median
of 11 runs on CPU 0, then the median over 24 random orders (`--shuffle-sections=.text*=SEED`, the same seeds for both). The multiplier is
the median of the 24 ratios, the interval is a 95% bootstrap interval of that median. Every program returned the same result as before.

| Workload | Instructions | Time, orders 1 to 24 | 95% interval | Best and worst single order |
|---|---|---|---|---|
| `csv_core` | 6,235,219 -> 4,238,387 (0.680x) | 0.356 -> 0.199 ms (0.554x) | 0.537 to 0.564 | 0.486 to 0.746 |
| `json_rust` | 3,052,477 -> 2,592,306 (0.849x) | 0.175 -> 0.149 ms (0.852x) | 0.832 to 0.870 | 0.568 to 1.066 |
| `pulldown_cmark` | 13,884,494 -> 12,614,852 (0.909x) | 1.379 -> 1.244 ms (0.924x) | 0.866 to 0.965 | 0.636 to 1.257 |
| `roxmltree` | 237,028,996 -> 227,385,682 (0.959x) | 31.250 -> 30.272 ms (0.992x) | 0.933 to 1.014 | 0.805 to 1.124 |
| `xml_rs` | 125,955,636 -> 125,955,660 (1.000x) | 15.439 -> 15.450 ms (0.997x) | 0.954 to 1.037 | 0.800 to 1.336 |
| `toml` (Val-1) | 21,199,241 -> 21,206,229 (1.000x) | 2.286 -> 2.352 ms (1.007x) | 0.891 to 1.146 | 0.677 to 1.437 |

All sets that I measured on the final code, none left out:

| Workload | Orders 1 to 24 | The same again | Orders 25 to 48 | The same again |
|---|---|---|---|---|
| `csv_core` | 0.554x (0.537 to 0.564) | 0.568x (0.539 to 0.578) | 0.564x (0.548 to 0.585) | 0.559x (0.541 to 0.575) |
| `json_rust` | 0.852x (0.832 to 0.870) | 0.849x (0.822 to 0.884) | 0.881x (0.832 to 0.895) | 0.860x (0.845 to 0.870) |
| `pulldown_cmark` | 0.924x (0.866 to 0.965) | 0.943x (0.909 to 1.046) | 0.983x (0.897 to 1.054) | 0.950x (0.884 to 1.000) |
| `roxmltree` | 0.992x (0.933 to 1.014) | 0.962x (0.934 to 1.000) | 0.941x (0.921 to 0.976) | 0.962x (0.940 to 0.999) |
| `xml_rs` | 0.997x (0.954 to 1.037) | 0.970x (0.927 to 1.024) | 0.990x (0.961 to 1.038) | 1.020x (0.996 to 1.059) |

- **The milliseconds of `roxmltree` and `xml_rs` above are about twice too high.** In the third set they were 15.717 -> 15.067 ms and 7.986 -> 7.986 ms. My guess is that
  another job shared CPU 0 in the other sets, which hits programs that run for longer than a time slice. I did not check that. The short programs show the same times in all sets.
- **The noise is large.** `xml_rs` runs the same number of instructions in both builds, to within 24, and still ranges from 0.732x to 1.398x over single orders. Do not read anything into one order, or into a
  difference of 2%.

Where the instructions went:

| Function | Instructions |
|---|---|
| `csv_core` `Reader::read_field` | 5,421,389 -> 3,424,557 (0.632x) |
| `json` `Parser::parse` | 1,096,662 -> 792,768 (0.723x) |
| `json` `write_json`, inner copy | 560,878 -> 336,532 (0.600x) |
| `json` `write_json`, outer copy | 166,738 -> 234,520 (**1.407x, worse**) |
| `pulldown_cmark` `escape_html_scalar` | 3,108,402 -> 1,820,328 (0.586x) |
| `roxmltree` `_normalize_attribute`, two copies | 153,550,782 -> 143,841,312 (0.937x) |

### Next to the older layer

`pare_x86_lower` (Layer 2B) already skips bytes that are idle in all states. Here it lowers everything that it can prove, as this layer does.

| Workload | Instructions, older layer | Instructions, this layer | Time, older layer | Time, this layer | This layer / older layer, time |
|---|---|---|---|---|---|
| `csv_core` | 1.000x | 0.680x | 0.999x | 0.559x | **0.554x** (0.528 to 0.579) |
| `json_rust` | 0.871x | 0.849x | 0.902x | 0.860x | 0.937x (0.901 to 0.987) |
| `pulldown_cmark` | 0.934x | 0.909x | 1.009x | 0.950x | 0.939x (0.897 to 0.964) |
| `roxmltree` | 0.999x | 0.959x | 1.004x | 0.962x | 0.973x (0.940 to 1.016) |
| `xml_rs` | 1.000x | 1.000x | 1.005x | 1.020x | 1.044x (0.992 to 1.084) |

Orders 25 to 48, all three builds in turn. In the set before that one the older layer had `json_rust` at 0.926x (0.888 to 0.957). Its own report has `toml` at 0.935x of the instructions
when a profile picks the loops. This layer does not get there.

### Other programs

This layer lowers every loop that it can prove, without a profile. So it also changes programs that are no parsers.

| | Programs | Better | Worse | Geometric mean of all, instructions |
|---|---|---|---|---|
| Train, with the five parsers | 25 | 4 | 2: `http` 1.086x, `semver` 1.006x | 0.976x |
| Val-1, with `toml` | 28 | 0 | 4: `urlencoding` 1.136x, `url_parse` 1.032x, `rkyv` 1.017x, `humantime` 1.006x | **1.006x** |

The others stay within 0.05%. All results are the same as before. Where the extra instructions are:

| Function | Instructions | Rewrite |
|---|---|---|
| `http` `PathAndQuery::from_shared` | 2,068,003 -> 2,647,991 (1.280x) | prefix-XOR, two loops |
| `urlencoding` `append_string` | 2,365,780 -> 2,713,350 (1.147x) | runs |
| `urlencoding` `decode_binary` | 1,668,589 -> 1,913,670 (1.147x) | runs |
| `url` `Parser::parse_path` | 2,268,298 -> 2,588,050 (1.141x) | runs |

The countdown to the gate costs something on every turn, also when no run is ever found. My reading is that the strings here are too short to pay that back. I did not measure their lengths.
I counted instructions for these programs and took no times.

### Prefix-XOR on whole buffers

My own loops, one call per buffer, against what LLVM makes of the same Rust.

| Bytes | Commas outside of quotes | Bytes in line comments | Marks outside of strings with escapes (2 layers) |
|---|---|---|---|
| 16 | 8 -> 10 ns (**1.250x, slower**) | 10 -> 11 ns (**1.100x, slower**) | 15 -> 14 ns (0.933x) |
| 64 | 26 -> 8 ns (0.308x) | 31 -> 10 ns (0.323x) | 64 -> 20 ns (0.312x) |
| 256 | 114 -> 13 ns (0.114x) | 153 -> 16 ns (0.105x) | 278 -> 33 ns (0.119x) |
| 4,096 | 1,349 -> 103 ns (0.076x) | 2,092 -> 178 ns (0.085x) | 4,200 -> 387 ns (0.092x) |
| 1,048,576 | 487,929 -> 42,123 ns (0.086x) | 700,591 -> 38,667 ns (0.055x) | 1,121,275 -> 79,080 ns (0.071x) |

At 1 MB that is 13 to 27 GB/s. The times at 16 and 64 bytes are a few nanoseconds, so read them as "no gain, maybe a loss" and "about a third".

**Why real parsers gain nothing.** They return after each field or token, so there is no loop over the whole buffer. What the planner found in real code:

| Loop | Layers | What happens |
|---|---|---|
| `http` `PathAndQuery::from_shared`, 2 loops | 1 | the function gets **1.280x** more expensive. The kernel only starts at 48 bytes, the countdown runs always |
| `roxmltree` `parse_start_tag` | 1 | LLVM makes vector code of it by itself. With line numbers in the build it is left alone |
| `toml_writer`, the check of a key | 2 and 3 | `toml` stays at 1.000x. Keys are short |

So state machines with three layers do exist in code that I did not write. In Train another 42 loops were left to LLVM's own vector code, and in 45 the kernel would hand most turns
back to the loop.

## How it works

No loop is replaced. After 8 ordinary turns the loop passes a gate. The gate does K turns at once and goes back into the untouched loop with its
counters moved on. A loop that ends after 2 to 8 bytes never reaches it.

**Runs in one state** (`state_skip.py`). In front of a run the program does the next turn once more without its stores. If the state changes, or
the turn would leave, it gives up. That is also how tables that exist only at run time are checked: class, transition and "has output" are read for the state
the parser is really in. Then a scan finds K, with the cheapest class test that fits: 1 to 3 compares, a sign or range test, one or two table lookups, or
a class built from the loop's own 256 entries. If the loop copies, exactly K bytes are copied in blocks of 32, 16 and 8, and only if
`dst - src` is 0 or at least K, unsigned. That is stricter than the block size that the task asked for.

**Small states** (`prefix_xor.py`). `s' = (s & k(x)) ^ c(x)` per bit, up to three bits, 64 bytes per round with one `pclmulqdq` and one addition per
bit. The first byte that the loop treats in some other way ends the kernel, and the loop takes over there.

**Nothing is named.** Neither planner contains the name of a format. A test looks for them.

In Train the planners prove 114 loops: 107 that skip, 5 that copy, 2 with bits. 13 use a table that exists only at run time. All 114 are lowered.

## What is proved, tested or assumed

| Claim | Status |
|---|---|
| Each of the 114 loops: an idle byte keeps the state, stays in the loop, and writes nothing or its copy | proved per loop from Layer 1's contract |
| O1 to O5 of the prefix-XOR law | 73 queries proved, 10 spoiled ones refused, both by Z3 (0.44 s) **and** Bitwuzla (0.67 s) |
| Machine code of the kernels: scans (9 classes), exact copy, product, table rows, 5 bit laws | proved for all inputs by both solvers, about 2 minutes |
| Broken kernels, wrong laws, missing preconditions | refused |
| Meaning of the kernels' 367 instructions | agrees with this processor in 111,092 runs. 56 forms that use registers only, `pclmulqdq`, `adc` and the vector compares among them, also agree with x86-model in AnTT, which refused 56 wrong claims |
| No byte read or written outside, input and output that overlap | tested: 25,857 calls between pages without access |
| Number of turns left until a counter matters | **derived by the plugin and tested, not proved** |
| The LLVM IR that the plugin emits around the kernels | **tested, not proved** |
| LLVM compiles a bit law inside a program to the code that was proved outside of it | **trusted.** Only the results are tested. For scans and copies a test finds the proved instructions in my test program |
| The plugin itself | clean under ASan and UBSan |

- Under one second holds for each solver. Both together take 1.1 s. The machine code proofs are extra and are cached.
- The sanitizers check the plugin, not the parsers: they do not see into inline assembler. For the emitted code the pages without access do that job.
- The plugin does not trust a plan. It derives each entry again from the IR and compares a fingerprint. Forged and altered plans were
  refused or did no harm.
- I found one gap in my own proof on the way: a value that was neither counter, load nor input was taken to stay the same from turn to
  turn. Such loops (7 in Train) are refused now. No number here is from before that fix.

## Tests

`tools/test_pare_opt_parsers.py`: 24 tests, run twice, all pass both times. I ran it class by class, because in one piece it takes about 8 minutes. After that only `crate_tests.py`
changed (so that all tests of `csv` and `xml` can run), which the test file does not use. The build has no warnings.

The crates' own suites, each compiled without and with every proved loop lowered. Every test had the same outcome in both.

| Suite | Tests passed | Lowered: runs, bits |
|---|---|---|
| `csv-core` | 102 | 10, 0 |
| `csv` | 183 | 29, 0 |
| `json` | 220 | 20, 0 |
| `roxmltree` | 315 | 20, 2 |
| `xml` | 149 | 29, 0 |
| `pulldown-cmark` | 1,452 | 126, 0 |
| `pulldown-cmark-escape` | 4 | 1, 0 |
| `toml_parser` | 199 | 62, 0 |
| `toml` | 1,437 | 103, 4 |
| `serde_json` | 148 | 62, 1 |
| `seq_io` | 46 | 144, 0 |
| **Together** | **4,255** | |

The lowered loops include dependencies and the tests themselves, and some count more than once. In three suites the plugin turned down 5 entries of the plan, because it could not
see that a table has 256 bytes.

## Limits

- **Short runs cost.** The gate is a guess about what comes next, and counting down to it is not free. The median run is 2 bytes in
  `csv_core` and 4 in `json_rust` (numbers from D2). The gain comes from the few long runs.
- **The defaults were compared on Train** with four other settings and stayed because none was better beyond noise. So Train is not a blind test. No
  blind set was opened.
- **State machines written as `match` with constant next states** can turn into control flow that Layer 1 refuses. My test loops with two and three
  layers are written with booleans for that reason.
- **Loops that LLVM vectorises itself are left alone** (they got slower otherwise). The check needs line numbers; without debug info such a
  loop may still be rewritten.
- **`pare_x86_lower` and this plugin cannot both change the same function.** Merging the two gates is open.
- **`xml_rs` works per character** through several calls. No loop over bytes, nothing to skip.

## What I would do next

1. Merge the two layers, so that a function gets the better of both. For `json` the older one is better in `write_json` and this one in `parse`.
2. Use a profile, or choose a build without the gate when the input is short. That is where the losses are.
3. Do not apply prefix-XOR to real programs until a target reads whole buffers. Its proofs and kernels can stay.

## How to run it

```
bash llvm-plugin/build_x86_parsers.sh
python3 -B tools/test_pare_opt_parsers.py
python3 -B tools/pare_opt_parsers/bench.py --split train --seeds 1-24 --rounds 11     # build, count, time
python3 -B tools/pare_opt_parsers/bench.py --split train --steps micro
python3 -B tools/pare_opt_parsers/crate_tests.py
```
