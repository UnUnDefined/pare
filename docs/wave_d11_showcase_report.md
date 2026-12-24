# Wave D, Track 11: the showcase pack

Date: 2026-12-23. Branch `feat/wd-realworld-showcase`, based on `be2e14e`. Everything was measured today on this machine, while up to four other heavy jobs ran in WSL and
other programs kept Windows busy. My own results are `prev -> newest (multiplier)`, and above 1x is better unless it says otherwise.

## The short version

- **One command works end to end.** `python3 -B tools/pare_showcase/run_showcase.py --all --markdown-out README.md` builds, proves, compares outputs, counts, times and
  writes the tables between two marks in the file.
- **On `be2e14e` 4 of 14 workloads get faster and 10 do not change.** Hex 36.6 -> 21.6 ms (1.69x), Adler-32 4.59 -> 3.36 ms (1.37x), a textbook CRC-32C 28.2 -> 1.86 ms (15.2x) and
  modular powers of 4,000-bit numbers 78.6 -> 72.0 ms (1.09x). The first three are far from any doubt. The last one is small: 1.02x to 1.17x, with 1.16x fewer instructions.
- **All outputs are right.** 14 workloads in 3 builds, and every timed run once more, against recorded SHA-256 values. 0 wrong.
- **Compiler hints add almost nothing here today.** They save 1 to 2.5% of the instructions in the JPEG row and in both big-integer rows. The 3% they save in JSON writing shows up in
  the placebo as well, so no proof earned it. No row becomes a win because of them.
- **Wave C is worth waiting for, but not for every row.** In a preview, CRC-32 and CRC-64 are about 20x faster and HTTP heads 1.3x. JSON, Markdown and TOML stay flat.
- **Do not put the mean on the front page.** Over all 14 rows it is 1.28x, and the textbook CRC-32C loop makes most of that. Over the 11 rows with real crates it is 1.07x.
- **Run it again on a quiet machine before anything goes into the README.** The absolute times are 7 to 25% longer than in a calmer run two
  hours earlier, and the build times are not reliable at all.

## The tables, as the runner writes them

### Time

| Workload | Crate | `cargo build --release` → Pare | `cargo build --release` → Pare with compiler hints | Throughput, Pare |
|---|---|---:|---:|---:|
| Hex, 16 MiB encoded and decoded again | `hex` | **36.6 ms → 21.6 ms (1.69×)** | **36.6 ms → 21.8 ms (1.68×)** | 458 MB/s → 775 MB/s |
| Adler-32 (zlib) of 32 MiB | `adler2` | **4.59 ms → 3.36 ms (1.37×)** | **4.59 ms → 3.42 ms (1.34×)** | 7.31 GB/s → 9.99 GB/s |
| CRC-32 (zip, PNG) of 16 MiB | textbook loop¹ | 28.5 ms → 28.3 ms (1.01×) | 28.5 ms → 28.1 ms (1.01×) | 589 MB/s → 593 MB/s |
| CRC-32C (iSCSI, ext4) of 16 MiB | textbook loop¹ | **28.2 ms → 1.86 ms (15.20×)** | **28.2 ms → 1.95 ms (14.51×)** | 594 MB/s → 9.03 GB/s |
| CRC-64 (xz) of 16 MiB | textbook loop¹ | 28.2 ms → 28.2 ms (1.00×) | 28.2 ms → 28.4 ms (0.99×) | 595 MB/s → 595 MB/s |
| Write an 8 MiB page of API logs as JSON | `serde_json` | 13.4 ms → 13.9 ms (0.96×) | 13.4 ms → 13.2 ms (1.01×) | 628 MB/s → 603 MB/s |
| Parse the same page | `serde_json` | 32.3 ms → 32.4 ms (1.00×) | 32.3 ms → 32.7 ms (0.99×) | 260 MB/s → 259 MB/s |
| Markdown to HTML, 8 MiB of READMEs and doc comments | `pulldown-cmark` | 52.9 ms → 53.3 ms (0.99×) | 52.9 ms → 51.6 ms (1.03×) | 158 MB/s → 157 MB/s |
| Parse 8 MiB of Cargo.toml and Cargo.lock files | `toml` | 108.7 ms → 117.2 ms (0.93×) | 108.7 ms → 110.3 ms (0.99×) | 77 MB/s → 72 MB/s |
| Parse 8 MiB of HTTP request heads | `http`² | 18.7 ms → 18.4 ms (1.02×) | 18.7 ms → 18.9 ms (0.99×) | 450 MB/s → 457 MB/s |
| Unpack a zlib archive, 8 MiB of source code | `yazi` | 8.45 ms → 8.87 ms (0.95×) | 8.45 ms → 8.67 ms (0.97×) | 993 MB/s → 946 MB/s |
| 100,000!, Fibonacci(2,000,000), a matrix to the 60,000 | `num-bigint` | 40.8 ms → 41.1 ms (0.99×) | 40.8 ms → 38.9 ms (1.05×) | n/a |
| Are 2^4219-1, 2^4253-1 and 2^4423-1 prime? Fermat's test | `num-bigint` | **78.6 ms → 72.0 ms (1.09×)** | **78.6 ms → 68.5 ms (1.15×)** | n/a |
| Decode two photos, 4.1 megapixels | `jpeg-decoder` | 40.7 ms → 43.3 ms (0.94×) | 40.7 ms → 42.3 ms (0.96×) | 303 MB/s → 286 MB/s |
| **Geometric mean of the rows with a crate** |  | **1.07×** | **1.09×** |  |
| **Geometric mean of all rows** |  | **1.28×** | **1.29×** |  |

More than 1× is faster. Bold: faster in 24 random link orders with 95% confidence, and not just moved to other addresses. Both sides are compiled for this processor (`-C target-cpu=native`, one codegen unit). Same sources, no profile, no annotations. Every output is identical, byte for byte.

¹ Written for this table, one table lookup per byte. Programs that care use `crc32fast` or the like, with SIMD by hand.

² The crate checks and stores the parts of a request. It has no parser, so the showcase finds the lines and the colons itself, with `position` from the standard library.

**These crates were picked, not drawn.** Pare was developed on them, and its kernels were made for loops like those of `hex` and `adler2`. On crates that nobody had looked at before, the same kernels have so far changed almost nothing: see `docs/wave_b_unified_scorecard.md`.

<details><summary>95% intervals</summary>

| Workload | Pare | Pare with compiler hints |
|---|---:|---:|
| Hex, 16 MiB encoded and decoded again | 1.598× to 1.838× | 1.482× to 1.867× |
| Adler-32 (zlib) of 32 MiB | 1.238× to 1.470× | 1.221× to 1.456× |
| CRC-32 (zip, PNG) of 16 MiB | 0.980× to 1.021× | 0.985× to 1.028× |
| CRC-32C (iSCSI, ext4) of 16 MiB | 14.451× to 15.823× | 13.968× to 14.872× |
| CRC-64 (xz) of 16 MiB | 0.968× to 1.023× | 0.972× to 1.013× |
| Write an 8 MiB page of API logs as JSON | 0.842× to 1.055× | 0.927× to 1.113× |
| Parse the same page | 0.904× to 1.187× | 0.864× to 1.210× |
| Markdown to HTML, 8 MiB of READMEs and doc comments | 0.915× to 1.074× | 0.952× to 1.117× |
| Parse 8 MiB of Cargo.toml and Cargo.lock files | 0.876× to 0.999× | 0.928× to 1.039× |
| Parse 8 MiB of HTTP request heads | 0.892× to 1.086× | 0.869× to 1.060× |
| Unpack a zlib archive, 8 MiB of source code | 0.902× to 1.051× | 0.873× to 1.051× |
| 100,000!, Fibonacci(2,000,000), a matrix to the 60,000 | 0.892× to 1.082× | 0.913× to 1.134× |
| Are 2^4219-1, 2^4253-1 and 2^4423-1 prime? Fermat's test | 1.023× to 1.171× | 1.061× to 1.231× |
| Decode two photos, 4.1 megapixels | 0.893× to 1.022× | 0.902× to 1.044× |

</details>

### Instructions executed

| Workload | `cargo build --release` → Pare | `cargo build --release` → Pare with compiler hints | `cargo build --release` → Placebo |
|---|---:|---:|---:|
| Hex, 16 MiB encoded and decoded again | 386.4 M → 69.3 M (5.57×) | 386.4 M → 69.3 M (5.57×) | 386.4 M → 386.4 M (1.00×) |
| Adler-32 (zlib) of 32 MiB | 28.4 M → 10.9 M (2.60×) | 28.4 M → 10.9 M (2.60×) | 28.4 M → 28.4 M (1.00×) |
| CRC-32 (zip, PNG) of 16 MiB | 90.2 M → 90.2 M (1.00×) | 90.2 M → 90.2 M (1.00×) | 90.2 M → 90.2 M (1.00×) |
| CRC-32C (iSCSI, ext4) of 16 MiB | 90.2 M → 2.9 M (31.26×) | 90.2 M → 2.9 M (31.26×) | 90.2 M → 90.2 M (1.00×) |
| CRC-64 (xz) of 16 MiB | 90.2 M → 90.2 M (1.00×) | 90.2 M → 90.2 M (1.00×) | 90.2 M → 90.2 M (1.00×) |
| Write an 8 MiB page of API logs as JSON | 128.1 M → 128.1 M (1.00×) | 128.1 M → 124.1 M (1.03×) | 128.1 M → 124.1 M (1.03×) |
| Parse the same page | 591.6 M → 591.6 M (1.00×) | 591.6 M → 591.6 M (1.00×) | 591.6 M → 591.6 M (1.00×) |
| Markdown to HTML, 8 MiB of READMEs and doc comments | 529.0 M → 529.0 M (1.00×) | 529.0 M → 528.3 M (1.00×) | 529.0 M → 528.9 M (1.00×) |
| Parse 8 MiB of Cargo.toml and Cargo.lock files | 1,256.2 M → 1,256.2 M (1.00×) | 1,256.2 M → 1,253.0 M (1.00×) | 1,256.2 M → 1,253.2 M (1.00×) |
| Parse 8 MiB of HTTP request heads | 348.4 M → 348.4 M (1.00×) | 348.4 M → 348.3 M (1.00×) | 348.4 M → 348.4 M (1.00×) |
| Unpack a zlib archive, 8 MiB of source code | 87.6 M → 87.6 M (1.00×) | 87.6 M → 87.2 M (1.00×) | 87.6 M → 88.9 M (0.99×) |
| 100,000!, Fibonacci(2,000,000), a matrix to the 60,000 | 577.9 M → 577.9 M (1.00×) | 577.9 M → 567.6 M (1.02×) | 577.9 M → 577.7 M (1.00×) |
| Are 2^4219-1, 2^4253-1 and 2^4423-1 prime? Fermat's test | 1,129.4 M → 977.7 M (1.16×) | 1,129.4 M → 954.3 M (1.18×) | 1,129.4 M → 1,146.3 M (0.99×) |
| Decode two photos, 4.1 megapixels | 658.1 M → 657.3 M (1.00×) | 658.1 M → 650.1 M (1.01×) | 658.1 M → 658.5 M (1.00×) |

Counted by Callgrind, without reading the input and writing the result. More than 1× is fewer. In the placebo LLVM simplifies the functions that got facts once more, without the facts. What the hints gain there as well is not due to a proof.

### Build time

|  | Clean build of everything | Processor time | Once more when the code changes: look and prove |
|---|---:|---:|---:|
| Pare | 24.6 s → 24.4 s (0.99×) | 24.5 s → 24.3 s (0.99×) | 0.8 min |
| Pare with compiler hints | 24.6 s → 32.3 s (1.31×) | 24.5 s → 32.3 s (1.32×) | 6.8 min |

Best of 3 clean builds with one job. The slowest took up to 3.5 times as long. Here more than 1× is slower. The proofs in the last column ran on one core.

### What was proved

| Build | Kernel | Loops | Instructions that rustc did not use there | Facts for LLVM |
|---|---|---:|---|---|
| Pare | multiply and add of 64-bit limbs | 2 | `adcx` `adox` `mulx` | none |
|  | Adler-32, four lanes | 2 | `vpmaddubsw` `vpshufb` `vpslld` |  |
|  | hex encoding | 1 | `vpor` `vpshufb` `vpsllw` `vpsrlw` |  |
|  | CRC-32C | 1 | `crc32b` `crc32q` |  |
|  | hex decoding | 1 | `vgf2p8affineqb` `vpackuswb` `vpaddb` `vpand` `vpcmpeqb` `vpcmpeqd` `vpmaddubsw` `vpor` `vpshufb` `vpxor` |  |
| Pare with compiler hints | multiply and add of 64-bit limbs | 4 | `adcx` `adox` `mulx` `vxorps` | 423 facts, 38 of them second copies of loops |
|  | hex decoding | 2 | `vgf2p8affineqb` `vpackuswb` `vpaddb` `vpand` `vpcmpeqb` `vpcmpeqd` `vpmaddubsw` `vpor` `vpshufb` `vpxor` |  |
|  | Adler-32, four lanes | 2 | `vpmaddubsw` `vpshufb` `vpslld` |  |
|  | hex encoding | 1 | `vpor` `vpshufb` `vpsllw` `vpsrlw` |  |
|  | CRC-32C | 1 | `crc32b` `crc32q` |  |

Each loop, each fact and each kernel was proved for all inputs by Bitwuzla and by Z3 (17 of 17 kernel proofs). In front of a loop goes a test, and the original loop stays for everything else. No fast-math, no hint by hand. What the proof of a kernel is about: for byte searches and limbs the very machine code in the program, for the others the machine code that LLVM makes of the kernel alone. In a program LLVM compiles those once more, together with the code around them, and that step is trusted and tested.

Known to be open: the gate can be fooled in three ways by values that LLVM calls poison or undef (a `range` without `noundef`, two `freeze` of one value, an undef that is read twice). Nobody has yet counted how often that happens in real programs.

x86 code by hand that is in both builds: `memchr`, `num-bigint`, `zmij`.

Intel(R) Core(TM) i9-14900K, Linux 6.18.58.1-microsoft-standard-WSL2, pinned to one processor. rustc 1.99.0-nightly (d453bdd8f 2026-08-14). Pare at `be2e14e+`. Again: `python3 -B tools/pare_showcase/run_showcase.py --all`

## Which rows will move after the merges

**Wave C is measured, as a preview.** I put `feat/wc-hints-h3-cost-and-combine` (`1422ff2`) and `feat/wc-peeled-scans-vpclmul` (`4592de7`) together in a scratch folder and ran the same pack.
All 42 outputs were right and 29 of 29 kernel proofs went through. It used 12 link orders with two rounds back to back, on processor 4. `feat/wc-float-mixer-codec-kernels` is not in it.

| Workload | Instructions, safe | Time, safe | Time, with hints | 95% interval, safe | What to expect |
|---|---:|---:|---:|---:|---|
| CRC-32 | 90.2 -> 5.0 M (18.1x) | 26.5 -> 1.22 ms (21.7x) | 26.5 -> 1.18 ms (22.5x) | 19.6x to 26.2x | jumps, carry-less multiplication |
| CRC-64 | 90.2 -> 5.0 M (18.1x) | 26.7 -> 1.19 ms (22.5x) | 26.7 -> 1.33 ms (20.1x) | 19.4x to 25.0x | jumps, the same kernel |
| HTTP heads | 348.4 -> 268.4 M (1.30x) | 14.8 -> 11.3 ms (1.31x) | 14.8 -> 11.4 ms (1.29x) | 1.05x to 1.48x | faster, peeled byte searches |
| Inflate | 87.4 -> 87.4 M (1.00x) | 7.49 -> 7.37 ms (1.02x) | 7.49 -> 6.98 ms (1.07x) | 0.98x to 1.08x | hints save 9% of the instructions, the gain in time is not certain (0.98x to 1.13x) |
| JSON writing | 128.1 -> 116.6 M (1.10x) | 10.9 -> 11.3 ms (0.96x) | 10.9 -> 11.9 ms (0.92x) | 0.84x to 1.09x | fewer instructions, no gain in time |
| TOML | 1,256.9 -> 1,217.0 M (1.03x) | 93.4 -> 92.0 ms (1.01x) | 93.4 -> 93.3 ms (1.00x) | 0.96x to 1.08x | flat |
| Markdown | 529.0 -> 521.4 M (1.01x) | 46.6 -> 46.6 ms (1.00x) | 46.6 -> 48.9 ms (0.95x) | 0.94x to 1.10x | flat |
| JSON parsing | 591.6 -> 591.6 M (1.00x) | 28.3 -> 29.5 ms (0.96x) | 28.3 -> 28.8 ms (0.98x) | 0.83x to 1.19x | flat |

Hex, Adler-32, CRC-32C and modular powers do the same as today, and JPEG and the other big-integer row stay flat. Most of the HTTP gain is in loops of the showcase itself: the crate has no
parser, so the app finds the lines with `position`. That is ordinary Rust, but say so if the row is quoted.

**Wave D is not measured,** because most of its branches are not finished. What I can give is the most each could reach, if instructions stood for time and the function became free:

| Track | Where it could act | Share of the baseline's instructions | At most |
|---|---|---:|---:|
| Pixel colour | `color_convert_line_ycbcr` in JPEG | 45% | 1.8x |
| Parser skip | `skip_to_escape` in JSON parsing | 7% | 1.08x |
| Parser skip | the lexer and `decode_basic_string` in TOML | 19% | 1.2x |
| Map synthesis | `HeaderName::from_bytes` in HTTP | 5% | 1.05x |
| `Vec::push` with a safe prefix | inlined, so the profile does not show it | n/a | n/a |

JPEG is the row to watch. For the others I would promise nothing.

## What I found on the way

- **Big integers: the limb kernel misses the common multiplication loop.** `mac_digit` in `num-bigint` keeps its carry in a `u128`, and the kernel wants a 64-bit carry. Only the Montgomery loops
  behind modular powers fit, which is why the pack has a Fermat test. The gap matters less than it sounds for large numbers: factorials, Fibonacci and matrix powers spend about 80% of
  their instructions in the crate's number-theoretic transform and 8% in that multiplication.
- **Safe mode leaves out byte searches on this commit,** 169 proved loops in this program. That is on purpose, and it is why JSON, Markdown, TOML and HTTP execute exactly the same instructions today.
- **Adler-32 probably waits for memory.** 2.6x fewer instructions become 1.37x less time, at 10 GB/s.
- **TOML reads 0.93x with an interval that ends at 0.999x,** with the same instructions. Among 28 intervals at 95% one or two such rows are what chance gives. The table does not call it slower.

## How it is measured

- **Same sources, same flags.** Both sides are `cargo build --release` with `-C target-cpu=native` and one codegen unit. Pare adds its plugins and nothing else.
- **Outputs.** The program writes its whole output to a pipe and Python takes the SHA-256, so the program under test does not check itself. The tests also compare the baseline with other
  implementations: Python's `zlib`, `binascii`, `json`, `tomllib`, integers and `pow`. For Markdown and JPEG Python has nothing to compare with, so there only the form is checked.
- **Link orders.** Each one moves all functions to other addresses, which alone can change a time by 20%. The best run stands for an order, the median over the orders for the program.
- **Bold** needs two things: the 95% interval lies above 1, and the program executes other instructions.
- **Counted builds differ a little.** Valgrind 3.22 does not know GFNI, AVX-VNNI and VPCLMULQDQ, so rustc may not use them in the counted build.
- **Clock.** `Instant` under WSL2 ran up to 5% off here (15.000 s against 15.258 s). The program reads `CLOCK_MONOTONIC_RAW`.
- **The crates** are exported with `git archive` at the commits in `tools/pare_bench/manifest.json`, or cloned if there is no checkout. No checkout was changed. Nothing large is committed.

## What went wrong, and what I changed because of it

- **The first timing run was useless.** Both rounds of a link order ran back to back, so one burst of outside load hit both, and unchanged code read anywhere from 0.6x to 1.8x. Now all orders
  run once, then all again, three times. I changed the method because of the absolute times and before I had the new ones. The four wins had the same size in the first run, but there modular powers
  were not certain (0.85x to 1.47x).
- **The first counts were wrong.** They included writing out the result, which the times leave out. For JSON parsing that was a quarter of the count. Now it is two repetitions minus one.
- **Build times could not be measured today.** The table shows the best of three builds. A second try, pinned to processor 0, gave 42.2 -> 49.9 s (1.18x) for safe and 42.2 -> 53.5 s (1.27x) with
  hints. A third I stopped, because Windows was at 100% on all processors. What holds: with hints a build takes about 1.3x as long. For safe I only know that it is somewhere between 1.0x and 1.2x.
- **One test was flaky, and it failed once.** It wanted hex to be 1.5x faster in three link orders and got 1.32x under full load. It now uses CRC-32C and asks for 4x, where the real effect is 15x.
  Every full run after that passed.
- **The runner could have destroyed the README.** With `--markdown-out README.md` and no marks in the file it would have replaced everything. Now it refuses before it builds anything.

## What I would not claim in the README

- **"Pare makes Rust programs faster."** These crates were picked. Pare was developed on them, and its hex and Adler kernels were made for loops like theirs. On the blind split Val-2 the safe
  mode found nothing to replace (1.000x), and all rewrites together cost 1.3% (`docs/wave_b_unified_scorecard.md`).
- **"15x faster CRC-32C."** True for a textbook loop. Programs that care use crates with SIMD by hand, and I did not compare with those.
- **"Everything is proved."** Three ways to fool the gate with poison and undef are open on this commit. The C++ of the plugins is trusted, and so is LLVM when it compiles the hex, Adler and
  CRC kernels inside a program. The tables say so. When the soundness track is merged, take the line `OPEN` out of `run_showcase.py`, after checking that all three are closed.
- **"Pure Rust."** `memchr`, `zmij` and `num-bigint` contain x86 code by hand, in both builds. The tables name them.

## After the merges

1. Put `<!-- pare-showcase: begin -->` and `<!-- pare-showcase: end -->` into `README.md`. I did not touch it.
2. On a quiet machine: `python3 -B tools/pare_showcase/run_showcase.py --all --markdown-out README.md --json-out showcase.json`. Allow about an hour the first time, most of it for timing,
   counting and new kernel proofs. Without the marks the command stops at once and leaves the file alone.
3. If a wrong byte comes out, the run stops and writes no table.

## Files and tests

| File | What it is |
|---|---|
| `tools/pare_showcase/run_showcase.py` | The one command |
| `tools/pare_showcase/showcase_app/` | One small Rust program with the 14 workloads. No SIMD. The only `unsafe` reads the clock |
| `tools/pare_showcase/keep_link.sh` | Keeps the linker inputs, so that the same objects can be linked in another order |
| `tools/pare_showcase/golden.json` | SHA-256 of 8 inputs and 14 outputs |
| `tools/test_pare_showcase.py` | 34 tests: 16 on numbers and tables, 11 on outputs, 7 on the real command |

**Test status.** The full suite passed four times in a row under `pare_slot.py`, 33 of 33 each time, and a short `--all` with two link orders went through in one piece. After that came one last change,
the refusal above, with one more test. On that final code the 16 quick tests pass. The two full runs on it are still waiting for a processor slot.
