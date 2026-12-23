# Layer 1: a native scanner in front of the solvers

Date: 2026-12-22. Branch `feat/par-rust-eval`, based on `6466479`.

## Verdict

`pare-scan` reads all region contracts of the 24 Train crates, runs every distinct region on made-up inputs and writes down
what might be worth a proof. That takes **3.9 s** with 6 threads. The same work in Python takes 185 s with 6 processes.

| 24 Train crates, 188 MB, 10,336 distinct regions | Python | pare-scan | Ratio |
|---|---|---|---|
| Time by the clock (6 workers) | 185 s | **3.9 s** | **47 times** |
| Processor time | 1,082 s | **21.1 s** | **51 times** |

The Python side of this comparison is everything it does before it calls a solver: reading and hashing (`census.distinct`),
`fingerprint.signature`, and the samples of `DeadGuardElim`, `ISACover` and `algebra.Finder`. The solver was replaced by its answers from
the last discovery run. Both sides ran one after the other on a busy machine. In quieter moments the scan takes 2.9 to 3.0 s. One pass over
all 64 inputs of a region, conditions included, takes 1.8 microseconds in the median and about 5 on average.

`pare-scan` proves nothing and is not trusted. What it refutes, it refutes with an input that meets the contract's own conditions.
What it lets through still goes to `hacks.gate`.

Nothing that was proved before is lost. All 1,172 dead guards, 2,426 laws with carried values and 3,008 instruction covers of the
last discovery run are still among its proposals.

One target was missed: a clean offline release build of all three programs takes 4 to 6 s with `-j4`, depending on what else the machine
does, and not 2 to 3 s. `pare-rustc` and `pare-llvm` alone still build in about 0.6 s. Switching off thin LTO would save 0.6 s and make
the scan about 7% slower, so I left it on.

## What is left for a solver

| | Possible questions | After pare-scan | Pruned |
|---|---|---|---|
| Guards (exits, accesses, choices and the tests they are made of) | 139,917 | 6,884 | **95.1%** |
| Pieces compared with instructions | 465,783 | 8,775 | **98.1%** |

Some of the 8,775 pieces fit more than one instruction, so there are 11,530 instructions to try. The summary of the tool counts those and
prints 97.5%.

These percentages compare with no filter at all. Python already filters with samples of its own before it calls a solver, so
the honest gain in solver calls is smaller:

| Claims that reach the solver | Python's samples | Of these true | pare-scan | Pruned |
|---|---|---|---|---|
| Dead guards | 12,804 | 1,162 | 2,764 | **78.4%** |
| Instructions | 5,727 | 3,008 | 3,296 | **42.4%** |

The guards gain most because `pare-scan` solves for the inputs that would refute a guard, where Python only hopes to hit them. Of the
3,296 instruction claims that are left, 3,008 are true, so there is little more to gain.

I did not connect `pare-scan` to `hacks.py`, which belongs to another track. So these are counted calls, not measured solver time.

## What a record says

One line of JSON per distinct region, `pare.scan_result.v1`:

- **Where**: digest (the same as in `census.py`), file and offset of the first copy, number of copies, what LLVM made of the function
  (`vectorized`, `scalar` or `null` if it was inlined away), and the regions it calls with their digests.
- **`guards`**: exits, effects and nodes that were never true or never false. `panics` lists which exits are panics. If `tested` is
  false, fewer than 8 legal inputs were found, the lists are empty and nothing may be skipped.
- **`laws`**: for each carried value, and each group of values that depend on each other, the laws no legal turn contradicts:
  reductions, affine with factor or matrix modulo 2^w, GF(2) with its matrix, bitwise, carry, finite state machine with its states,
  hash rounds, bit reservoirs, previous value, pure iteration. `can: null` means no input went round the loop again, so anything is possible.
- **`covers`**: pieces that answer like one instruction, with its constants. 26 kinds turned up, most often `in_range`, `pshufb_pair`, `bt`,
  `bextr` and `blsr`. `popcnt`, `tzcnt`, `lzcnt`, `bswap`, `pdep` and `bzhi` never did: LLVM has already made one operation of them, and a piece needs
  at least four or a table.
- **`byte_maps`**: outputs that depend on one byte, with all 256 values and which lookups can compute them.
- **`paths`**: the combinations of exits and choices that were seen, and how often. This is the input for laws by cases.

## How it was checked

`python3 -B tools/test_pare_scan_fast.py` takes about 20 s and compares with the Python code on the same inputs:

| Check | Compared | Differences |
|---|---|---|
| Generated regions: every operator and flag at 24 widths from 1 to 256 bits, tables, memory promises | 394 regions, 995,584 node values | **0** |
| Real regions, on inputs made by either side | 1,000 regions, 16,520,890 node values | **0** |
| Do the inputs meet the contract's conditions? | 171,320 runs, all of those above | **0** |
| Digest, copies, position, children, final code of the whole corpus against `census.py` | 10,336 regions | **0** |
| Every reported instruction, computed by `isa.SPECS` on 40 inputs of its own | 11,530 | **0** |
| Proved claims that would be filtered out | 6,606 | **0** |

`cargo test --workspace`: 41 tests, 34 of them new. Every operator is computed in two independent ways and compared. The law tester, the
GF(2) solver, the nibble tables and the instruction matcher have tests of their own. `cargo clippy --workspace --all-targets -- -D warnings` and
`cargo fmt --check` are clean. 2,100 damaged contracts were refused or scanned without a crash. A build with overflow checks gives the same
results on 2,523 regions.

Two mistakes this turned up on the way, both fixed:

- A law's constants were first read off at the unit of the operator, as Python does, even if that input is illegal. That refutes true
  laws. Now only legal turns count.
- Offsets of table lookups were left out of the pieces, which hid every `pclmulqdq` in `crc32fast`.

## Limits

- **"Nothing lost" is measured, not proved.** It holds for what earlier runs proved about these 24 crates. The argument behind it is that only
  legal inputs refute, and that the conditions agree with Python's on every run compared.
- **Few inputs for some regions.** For 46 regions no 8 legal inputs were found, and for 44 loops none that goes round again. Those are passed on
  unfiltered.
- **Laws are filtered weakly.** 93% of the carried values keep at least one possible law, because `affine` and `reduce` often fit loops
  whose terms depend on conditions. The list says what to try, not what is likely.
- **"Survives" for an instruction means** the same instruction at the same node with the same inputs. Constants were compared by behaviour, not as text.
- **The schema has no `select`, `lut`, `concat` or `bulk_*` nodes**, which the task mentioned. A select is `ite`, a table is a `load` with a `lut` range, and
  `bulk_*` are effects. All of those are covered.
- **Timing.** Other jobs were running on the same machine, so the clock times are noisy. Processor time is steadier.
- **A contract it cannot read** gets no record. It is named on standard error and the exit code is 1. That did not happen on this corpus.
- Train only. I did not look at validation or test crates.

## Commands

```
cargo build --release --offline --bin pare-scan
target/release/pare-scan <directory or file>... [--jobs N] [--out results.jsonl] [--summary]
python3 -B tools/test_pare_scan_fast.py [directory] [--regions N] [--found discovered.json]
python3 -B tools/test_pare_scan_fast.py --benchmark
```

The code is in `src/bin/pare-scan.rs` and `src/scan/`. It has no dependencies. It uses AVX2 if the processor has it, with the same results.
