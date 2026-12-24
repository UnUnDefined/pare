# Wave D, Track 13: porting the hottest Python loops to Rust

Branch `feat/wd-hot-rust-accel`, based on `be2e14e`. 2026-12-24.

## Short answer

- **Do not wire the Rust library in now.** It is correct and builds in 0.75 s, but it saves 3% of discovery time on `be2e14e`, and about nothing (97.5 -> 97.0 s) on top of Wave C Track 3.
- **The largest Python hot spot was not slow Python. It was the same work done again and again.** A 70-line cache in plain Python gave 1.14x. Wave C Track 3 (`feat/wc-discovery-speed`) had already fixed the same spot in the same way, so nothing is left to merge there either.
- **Compile friction is no argument against Rust here.** One file, no crates, plain `rustc`: 0.76 s clean, 0.75 s after a one-line edit.
- **Python is 41 to 45% of discovery on this base, and 35% after Wave C.** If all of it cost nothing, discovery would be 1.8x faster here and 1.5x faster after Wave C. That is the ceiling for any port.

## 1. Where the time goes

Slice: the three hottest regions with a contract from each of the 25 Train workloads, 75 regions in all. Every region runs as in `runtime_bench.py --fresh` (20 s per plug-in, empty proof cache, `pare-scan` on).

| | CPU s | share |
|---|---|---|
| Bitwuzla and Z3 deciding | 119.0 | 58% |
| building solver terms | 1.2 | 1% |
| CPython | 84.2 | 41% |

CPython by what it is doing, from a look at the stack every 4 ms (cProfile makes small functions look too expensive):

| share of CPython | what |
|---|---|
| 22.8% | `laws.Reader.size`: counting the kinds of operations in a formula |
| 17.8% | `terms.Builder.rebuild`: replacing and rewriting terms |
| 16.8% | samples: `verify.falsified`, `Inputs.truth`, `Inputs.column` |
| 5.2% | building terms elsewhere |
| 4.5% | `verify._literals` |
| 3.3% | `fingerprint._repair` and `_choose` |
| 2.2% | `symbols`, `large`, `more_than`, `closure` |
| 2.0% | JSON |
| 1.4% | `schema.validate` |
| 1.0% | truth tables |
| 23.0% | everything else, spread thin |

No SMT-LIB text shows up: discovery hands terms to the solvers directly.

<details><summary>Top 15 Python functions in cProfile (284 s in all, inflated by the profiler)</summary>

| function | calls | own s | with callees s |
|---|---|---|---|
| `laws.shape` (inside `size`) | 8,879,570 | 12.5 | 33.4 |
| `terms._raw` | 12,087,297 | 7.4 | 11.4 |
| `terms.rebuild` | 1,143,793 | 6.9 | 31.5 |
| `laws.operands` | 6,048,990 | 6.5 | 10.9 |
| `terms.column` | 511,939 | 6.2 | 18.3 |
| `terms.xor` | 5,719,674 | 5.1 | 12.7 |
| `terms.evaluate_all` | 1,973,547 | 4.2 | 6.7 |
| `terms.inv` | 5,492,409 | 2.9 | 21.3 |
| `terms.symbols` | 6,389,180 | 2.6 | 3.4 |
| `terms.const` | 7,569,639 | 2.5 | 8.9 |
| `terms.mask` | 28,074,278 | 2.5 | 2.5 |
| `terms.more_than` | 19,661 | 1.9 | 3.3 |
| `terms.truth` | 4,100,693 | 1.8 | 19.1 |
| `terms.closure` | 109,710 | 1.8 | 2.8 |
| `fingerprint._repair` | 55,505 | 1.8 | 4.0 |

</details>

## 2. What was built, and what was not

- **Samples, in Rust** (`tools/evis_accel/src/lib.rs`, 436 lines, no crates): `falsified`, `where`, `truth`, `column`. Values up to 128 bits are worked out in Rust. Symbols, memory bytes and wider values still come from Python, on request and in the old order.
- **`size`, in Python** (`remember.py`, 72 lines): a cache that is dropped when a term it has looked at gets a new reading.
- **`rebuild`, not ported.** It is 1.1 million tiny calls that make new terms through the trusted rewriter. A port would mean moving the whole rewriter to Rust, and every proof depends on it.

What runs in Rust cannot make a false proof by itself: samples only refuse claims and pick what to try. One exception: `verify.satisfiable` takes a sample as evidence that the hypotheses can hold together.

## 3. Speed

**All 75 regions**, variants taking turns region by region, each in a fresh process, five parts side by side on pinned cores, one round:

| | wall s | CPython s |
|---|---|---|
| Python (`be2e14e`) | 177.2 | 82.3 |
| cache only | 177.2 -> 155.7 (1.14x) | 82.3 -> 59.8 (1.38x) |
| Rust only | 177.2 -> 171.7 (1.03x) | 82.3 -> 77.3 (1.06x) |
| both | 177.2 -> 148.1 (1.20x) | 82.3 -> 56.3 (1.46x) |

About 4 s of the gain of "both" is solver time that happened to be lower in that run. Without it: 1.17x.

**The 64 regions of at most 4 s each, CPU 0, mean of two rounds:** 38.1 -> 37.2 s (1.02x) with both. Nearly all the gain is in a few heavy regions. In `work_hound#L1` the `varlen` plug-in goes from 17.8 to 6.7 s, and to 7.0 s with the cache alone.

**On top of Wave C Track 3** (scratch export of `feat/wc-discovery-speed`, same 75 regions, Rust samples only):

| | wall s | CPython s |
|---|---|---|
| Python | 97.5 | 35.1 |
| Rust samples | 97.5 -> 97.0 (1.00x) | 35.1 -> 32.8 (1.07x) |

**The functions alone**, on the same recorded calls:

| | calls | speedup |
|---|---|---|
| samples (Rust) | 351,818 | 2.0x |
| `size` (Python cache) | 1,203,256 | 4.4x |

**Why Rust gives only 2x there.** With few rows (a Builder starts with 12), the call into the library and sending it new terms cost as much as the arithmetic. Same 4,000 operators, by number of rows:

| rows | Python | Rust, terms known | Rust, terms not sent yet |
|---|---|---|---|
| 12 | 8 to 10 ms | 5 to 6 ms (1.3 to 1.8x) | 15 to 18 ms (0.5x, slower) |
| 100 | 44 to 51 ms | 7 to 9 ms (6x) | 17 to 34 ms (1.5 to 2.6x) |
| 1000 | 490 to 570 ms | 18 ms (27 to 31x) | 26 to 31 ms (16 to 19x) |

**Compile time** (`rustc -C opt-level=3`, three runs each):

| | s |
|---|---|
| clean | 0.76 |
| after a one-line edit | 0.75 |
| `-C target-cpu=native` | 0.86 |

There is no incremental mode in this build, so an edit costs the same as a clean build.

## 4. Is it exact?

Two plain Python runs (one in a single process, one in four parts) already differ on 3 of the 75 regions. The limits are in seconds, so the results depend on the moment. So "same result" from two ordinary runs proves little. Three checks instead:

1. **Step by step (`tape.py`).** The Python run is recorded with every solver answer. The accelerated run is answered from the tape under a fixed clock and has to ask the same questions in the same order. **75 of 75 regions identical**: 22,481 solver steps, 280,359 terms with the same numbers, same samples, same proofs, 57 explained and 54 firm in both. A control on 46 regions, Python against Python, also shows 0 differences.
2. **Live solvers on the Wave C code**, where limits count steps and runs repeat: 75 of 75 rows identical.
3. **Random inputs** (`tools/test_evis_accel.py`): over 170,000 single results on edge values, every operator, widths 1 to 128 and results up to 256 bits; 30 random term graphs while rows are added; alarms in the middle of a call; memory given back. Poison, undef and aliasing have no operators of their own at this level: they are symbols and conditions, covered by checks 1 and 2.

The new test file passes, 11 of 11, twice in a row on the final code. With the accelerator on, these existing tests pass too: `test_pare_mixers_varlen.py` (21, 2 skipped) and `RedTeam`, `Verifier`, `Frozen`, `Hacks`, `Rewriter` of `test_pare_contract.py` (44).

**One open point.** In the timing run on `be2e14e`, the verdicts in one of the five parts (16 regions) were not all the same as in the Python run, with any of the three faster variants. The script saved only that they differed, not where or how often. I repeated all 16 regions, 3 to 4 times each in Python and with both speedups, and every verdict was the same. A time limit is the likely cause, since the step-by-step check shows no difference, but I have not proved that. `turns` now prints the regions that differ.

**Bugs found and fixed on the way:** endless recursion when a Builder is unknown to the library, an endless loop on constants wider than 128 bits, and builds that broke each other when several workers started at once. Each has a test now.

## 5. Eviscerate on its own accelerator

Our extractor reads `lib.rs` without trouble: 172 regions, 135 with a complete contract, 67 of 76 loops complete. I asked discovery about the 18 complete loops in `fast`, `truth` and `all`: all 18 are explained (17 identified, 1 composed).

## 6. If you want it anyway

Off unless `EVIS_ACCEL=1`. In `census.in_processes`, after `hacks.everything()`:

```python
    if os.environ.get("EVIS_ACCEL") == "1":
        import evis_accel
        evis_accel.install()
```

In `proof_cache.checker`, replace the `for` line, so that stored answers are dropped when the accelerator changes:

```python
    for f in (*sorted(HERE.glob("*.py")), *(HERE.parent / "evis_accel" / x for x in ("__init__.py", "remember.py", "src/lib.rs"))):
```

`runtime_bench.checker` keeps a hash of its own and needs the same files. I tried the first two changes in a scratch copy: 38 regions, same verdicts, accelerator active in the worker. `install()` leaves the cache out by itself when it finds the one from Wave C.

## 7. What I would do next

- **Merge Wave C Track 3. Leave this library unwired.** `tape.py` is worth keeping: it shows whether any later "pure speedup" really changes nothing.
- **No more small ports through `ctypes`.** They pay only with hundreds of rows per call.
- **The one port that could matter is the whole term layer** (Builder, `rebuild`, samples and `size` together), so that the border is crossed rarely. The ceiling after Wave C is 1.5x, and it means rewriting trusted code. I would first try to ask the solvers less: they are now about two thirds of the time.

## Not done

- No full-corpus run, as agreed.
- The other classes of `test_pare_contract.py` were not run with the accelerator on.
- The step-by-step check ran before two last edits: `build.sh` (the build race) and the line that skips the cache on Wave C code. Neither changes what is computed on this base. The new tests and the existing suites ran after them.
- The work took about 55 minutes, not 30. Most of the extra went into the parity check and the comparison with Wave C.

## Run it again

```
bash tools/evis_accel/build.sh
python3 -B tools/evis_accel/bench.py pick <Train profile.json of runtime_bench.py>
python3 -B tools/evis_accel/bench.py turns --modes python,cache,rust,both --part 0/5
python3 -B tools/evis_accel/bench.py parity --part 0/4
python3 -B tools/test_evis_accel.py
```

No existing file was changed.
