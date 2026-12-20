# Can Pare optimize a loop it has no named rule for?

The experiment starts from two [development functions](../../examples/fold_discovery/balance.rs) and nine [independently written test functions](../../examples/fold_discovery/heldout.rs). All eleven produced zero matches in the original fast path. A separate author wrote the test set to the input grammar before the first implementation was frozen at `c0cbefb`. We first opened the test inputs after that commit. The later timing controls were designed after inspecting that run, so this is a development evaluation on synthetic examples.

## What the compiler found

Consider a balance reduced by unsigned charges, with a minimum reserve. Applying one charge cannot reduce the balance below the reserve. Once there, subsequent charges cannot change it. The solver found something else useful. Two charges can be added with saturation and applied as one. This permits block processing even though the original update itself is not associative.

The [frontend](../../tools/fold-front/src/main.rs) accepts standalone public functions with one shared u32 slice, an initial value and at most one additional scalar parameter. It checks for a forward loop updating a single accumulator. It rejects unsupported expressions, shadowing, hidden writes, assertions and unresolved file contexts. Rust type-checks the accepted functions. The frontend is a conservative syntax filter and remains trusted.

For update F, the [search](../../tools/pare_fold_search.py) tries constants and the invariant as stopping values, and ten binary operators as ways to merge inputs. Z3 looks for counterexamples to these equations over 32-bit words, including overflow. Every accepted law requires an unsatisfiable counterexample query.

```text
F(stop, x)        = stop
F(F(s, x), y)     = F(s, merge(x, y))
merge(merge(x,y), z) = merge(x, merge(y,z))
```

Induction gives the result for successive nonempty blocks in order. The first item initializes each block. Empty slices preserve the original seed. There is no assumption that padding or reordering is harmless. The compiler can use an early exit, Rust batches of 32 or 256 words, or an existing Rattle reduction for saturating addition, minimum, bitwise AND or bitwise OR. A Rattle block uses one seed and up to 256 additional words.

AnTT covers the stored primitive under its own assumptions. The driver checks that primitive's actual linked bytes. The solver checks the scalar laws. Neither proves the entire source translation or the composed Rust wrapper. The original 41 records remain unchanged.

## How selection works

Only run discovery on trusted source and local plans. The command builds and runs a comparison harness. For each candidate, 1,056 inputs include empty slices, offsets, edge values and lengths around the dispatch and batch boundaries. All timed return values are checked too. Short slices below 1,024 words use the original loop.

With `--measure`, training and confirmation use different seeds and lengths. In each phase, 18 cases each get five inputs in both timing orders. Batch counts are calibrated separately. Divide elapsed nanoseconds by repetitions for each side before computing the median paired speedup. The twelve medium and large cases require a geometric mean of at least 1.10×, a worst case at least 0.90× and two cases with at least 1.10× and eight wins in ten pairs. Short cases veto a choice if the ratio falls below 0.90× and the median penalty exceeds 5 ns. Only the winning training candidate can be confirmed. A confirmation failure keeps the source native.

A solver-generated input holds the state fixed away from the stop for an entire scan. Without a witness an early-exit plan stays native. This matters for retained flags, where a simple early exit initially looked good until the forced scan exposed a slowdown. The final two repeatable selections on the nine test functions were inventory and retained flags. A third, max excursion, passed in one of three selection runs. Six functions yielded at least one useful law, two yielded none and one with an assertion was rejected. The deliberately wrapping balance control also stayed native.

See [selection 1](selection-1.json), [selection 2](selection-2.json) and [selection 3](selection-3.json) for individual decisions, identities and machine details. These include all tested functions, including losses. Selections 1 and 2 used `018522b`. Selection 3 used `7784e07`, which also vetoes inconclusive full-scan controls. The three selections used the same kernels for the three functions timed below.

## Full-scan comparison

We compared the three consistently selected functions to the original code and to separate hand-optimized Rust. These functions were chosen after selection. They cannot estimate how much faster an arbitrary application will run.

Each input contains 65,539 unsigned words. The cost workloads start at the maximum u32 balance and use charges in 0 through 255. Total charges stay below the available balance. The flags workload preserves a high bit that the required mask lacks. No early exit can fire. [The driver](compare.rs) checks independent results, including a bit-by-bit reference for flags. The manual versions use wider sums over blocks or apply the required mask once after a bitwise reduction.

An i9-14900K under shared WSL ran one thread pinned to logical CPU 14. Rust 1.99.0-nightly used LLVM 23.1.0, opt-level 3 and target-cpu native. Six warmups preceded 30 measured rounds with balanced execution order, 16 calls per batch and different input data per round. Each CSV reports total nanoseconds per batch. Runs 1 and 3 used the first selection, 2 and 4 used the second, and 5 used the third. Native balance time varied considerably between builds. The README reports the full range of medians.

[Run 1](run-1.csv) · [Run 2](run-2.csv) · [Run 3](run-3.csv) · [Run 4](run-4.csv) · [Run 5](run-5.csv)

## Reproduction

From the repository root, use Python 3.10+ with z3-solver 4.16.0.0, recent Rust, Cargo and x86-64 Linux with AVX2. Adjust the CPU number if needed. The first command recomputes the existing medians. The rest run the experiment in new output directories.

```sh
python3 benchmarks/fold_discovery/compare.py
out=$(mktemp -d)
cargo pare discover examples/fold_discovery/balance.rs --out "$out/balance" --measure --pin-cpu 0
cargo pare discover examples/fold_discovery/heldout.rs --out "$out/heldout" --measure --pin-cpu 0
python3 benchmarks/fold_discovery/compare.py --balance "$out/balance" --heldout "$out/heldout" --out "$out/new.csv" --cpu 0
```

If your CPU or selection differs, the last command refuses to force the reported variants. See each `discovery.json` for details and the corresponding `fold-*/pairs.csv` for all timings. Each accepted function gets a separate module in `selected/`. Rejected functions stay in the original project and do not appear in that directory.

To reuse a successful plan, pass its printed path to `--reuse` with a new `--out`. Matching uses the typed loop, compiler, CPU description, target flags and tool digests. A cache hit skips search and tuning but recompiles and checks the generated module against the new function. Hashes check integrity. Only use plans you trust. The cache cannot predict the performance of a new input distribution.

```sh
cargo test --locked --manifest-path tools/fold-front/Cargo.toml
python3 -m unittest tools/test_fold_search.py tools/test_pare_folds.py tools/test_pare_v2.py
```
