# SIMD Bridge design and acceptance criteria

**Question.** Can a Cargo program call a SIMD routine whose exact linked bytes agree with the Rattle assembler, while retaining a checkable argument for what the routine computes?

**Decision to make.** Keep verification and performance as independent gates. Only recommend adoption after both pass for a named workload, machine and Rust configuration. A successful proof check alone says nothing about speed.

## Scope

The first experiment imports an existing Rattle `asm fn` with a public proof. LLVM already vectorizes the corresponding Rust loop, making it a demanding control. The second experiment derives four more bodies and proofs, then auto-tunes the choice for an explicit workload. Opt-in Rust intrinsics and const-generic versions extend the search outside the proof boundary. The implementation depends on AnTT for formal checks and avoids the full Rattle bootstrap. A third experiment discovers loops across Rust projects and synthesizes new SIMD kernels, contracts and tests for a bounded family of unsigned integer transforms. General translation validation and source rewriting remain future work.

The source of record is [Anthropic's assembly example](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tests/programs/assembly). The proof checker uses that Git revision. Input files and the checker must come from a trusted checkout.

## Contract

```rust
fn add_scaled(dst: &mut [u32], src: &[u32], scale: u32)
```

For equal lengths `n`, each index `i < n` must satisfy

```text
dst_after[i] = (dst_before[i] + scale × src_before[i]) mod 2^32
```

The source is unchanged. Neither array may be accessed outside its range. All values of `scale` are valid. Empty input does no memory access through either pointer. Unequal lengths panic in Rust before the first write. The assembly theorem assumes equal lengths and does not cover that panic.

The Rust reference uses wrapping arithmetic. Tests additionally compute the mathematical result in `u64` and truncate once. Even (2³² − 1)² + (2³² − 1) fits.

## The boundary

The target is a normal x86-64 Linux ELF process using the System V calling convention. Each assembly leaf has no calls, data references outside its inputs, stack scratch space, relocations inside its body or dependence on its own absolute address. All jumps are internal. An explicit five-word interface avoids relying on Rust slice layout.

| At entry | Meaning | Obligation |
|---|---|---|
| RDI | Destination pointer | Exclusive access to n live u32 elements |
| RSI | Destination length | Count in elements |
| RDX | Source pointer | Shared access to n initialized u32 elements |
| RCX | Source length | Must equal RSI even though the code reuses RCX |
| R8D | Scale | Low 32 bits only |
| RSP | Return address | RSP mod 16 = 8 on entry, normal stack, preserved on return |

The caller supplies disjoint arrays for nonempty slices. Each byte length fits a signed pointer offset. Neither address plus its length wraps. The proof model separately requires appropriate register widths, memory contents, separation from its modeled 1 KiB frame and valid stack bounds. System V's red zone is only 128 bytes. None of these leaves uses that scratch frame. **Do not generalize this adapter to routines using the model's full frame.**

Runtime dispatch tests AVX2 support, including OS support for vector state as detected by Rust. All five assembly wrappers use that gate, including the scalar control. Only AVX2 support is required by the vector leaves. The experimental AVX-512F wrapper has its own feature gate. Other platforms and the `portable` feature take the ordinary Rust path. A binary globally compiled with `target-cpu=native` may require that CPU throughout.

## Evidence chain

1. **Select a body.** Start from upstream `specs/AddScaled.antt`, `specs/Lib.antt` and `proofs/AddScaled.antt`. The last is mounted as module `Rattle.Proof`. Leave the original intact for the base case. For the [other four](proof/variants/README.md), alter the instruction list and matching proof steps in a temporary copy. Keep the specification, checker and bridge statement fixed.
2. **Link once.** Rust embeds a fixed encoding in a hidden function in an executable section. LLVM compiles the wrapper. It does not optimize or reassemble the inner instructions from mnemonics.
3. **Read the actual artifact.** In the final unstripped ELF, resolve exactly one named function with expected size and visibility. Require an allocated, executable, nonwritable section with a consistent file-backed RX mapping. Reject declared text relocations. Compare the extracted bytes' SHA-256 with the reviewed pin. A green result here is an identity check only.
4. **Bind the proof to that artifact.** Insert the extracted octets into [Bridge.antt](proof/Bridge.antt). Check all modules, including the upstream proof. The theorem groups three claims about the same body.
   - Rattle's `assemble false` on this instruction list reduces to the actual byte list. The boolean disables AVX-512.
   - Under the stated `Layout` conditions, the five argument positions and range conditions meet the model's `Passes` predicate.
   - For equal lengths the assembly body satisfies `Implements` for `IsScaledSum` in Rattle's assembly model. It covers the loops present in that body and the saved registers under the model's entry assumptions.
5. **Test the seams.** Run both Rust paths and independent arithmetic checks. Run protected-page tests with read-only source memory, guard pages before and after, varying offsets and destination canaries. Mutate the linked artifact in memory without executing it. A mismatch, missing symbol, incompatible file or failed proof must fail the relevant check.
6. **Measure separately.** Compare the exact checked kernel with optimized Rust at the same target settings, including dispatch, call and length checks. Report raw pairs and losses. A faster result against a generic CPU baseline alone is insufficient to claim an LLVM miss.

### What remains trusted

The proof's machine is the Rattle assembly model. Its encoder equality ties the model's program to bytes. A formal argument that the x86 CPU executes those bytes according to that model would additionally need the applicable [backend refinement](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/compiler/backend/refinement), with its environment assumptions discharged for Rust. The upstream whole-program theorem excludes foreign code.

The Rust source, its reference's agreement with the formula, compiler, actual arguments, symbol resolution, loader, execution path, CPU and memory state are outside this proof. The file inspector assumes conventional linker metadata and trusted build inputs. It does not attest live code or authenticate third-party binaries. Trust also includes the AnTT checker, its native primitives and upstream definitions. Both Rattle and AnTT are unaudited research previews with known limitations.

## Original single-kernel experiment

Use a release build with the default target and one tuned to this host. Record compiler version, flags, processor, raw timings, ELF identities and proof status. The benchmark uses opaque function pointers, warmup, 12 alternating paired batches per size, equal repetition counts within each pair and an equality check outside the timer. Speedup is the median of reference time divided by candidate time for each pair. The ratio of the displayed time medians may differ.

For a first screening, flag only named sizes with **at least 1.10× median speedup and at least 10 of 12 wins against native Rust**. Empty calls are overhead controls. A flag calls for confirmation on independent runs and real workloads. It does not authorize automatic substitution. Reject a general replacement if it regresses common sizes or misses the native target. Never rely on these exploratory timings for a production decision.

## Source discovery

The discovery front end inventories loops across a source tree. It can run independently of the optimizer. The [Rust scanner](tools/discover/src/main.rs) uses `syn` to parse each file. The [driver](tools/discovery.py) walks inputs, joins optional compiler diagnostics, ranks findings and routes matching operations to the tuner.

### Coverage and location

- Scan a named Rust file or recursively walk a directory. A manifest selects its parent directory. Exclude symlink entries and directories named `.git`, `.hg`, `.svn`, `.deps`, `node_modules` and `target`. Files outside the tree referenced by `#[path]` or `include!` require their own scan. All other in-tree Rust files are eligible, including tests, examples and unused modules.
- Inspect parseable source before macro expansion, conditional compilation, type checking or inlining. Count opaque macros separately. Record file errors and retain discoveries from the remaining files. A file error fails the command and prevents tuning.
- Explicit loops are language constructs. In addition, count selected iterator consumer names with matching arity, including calls in closures and methods. These can be unrelated user-defined methods. A lazy `map` alone is insufficient. The scanner reports syntactic containment, which can differ from runtime nesting.
- Locations are one-based with an exclusive end. The file path is relative to the scan root. The function name follows inline modules, types and enclosing functions. Features are observations about syntax in the current loop. An assignment, a branch or the absence of an `unsafe` block cannot establish data independence, cost or safety.

### LLVM evidence

A source-only scan never builds the target. `--llvm` invokes `cargo rustc --release` in the trusted project with `-C target-cpu=native -C debuginfo=1 -C codegen-units=1 -C remark=loop-vectorize` on the requested target. This is a diagnostic build whose code generation may differ from deployment. A saved log can instead supply rustc notes, Cargo JSON, rustc JSON or explicit LLVM vectorizer messages. Use logs from the same source revision.

Assign a remark to the innermost unambiguous containing loop using the source path, line and column. If the column is missing, only a unique containing loop on that line qualifies. Preserve unattributed diagnostics in `unmatched_remarks`. Colocated or inlined code can make source attribution imprecise.

| LLVM status | Interpretation |
|---|---|
| `missed` | A missed vectorization was reported at this location. |
| `vectorized` | LLVM explicitly reported a vectorized loop here. |
| `mixed` | Both outcomes were reported, possibly for different instances. |
| `analysis` | An explanation or interleaving remark was available without a definitive attributed outcome. |
| `unknown` | No diagnostic was attributable to this site. |

Put matches for the existing contract first. Within each group, order misses, mixed results, analysis, unknowns and vectorized sites, then prefer arithmetic and break ties by location. This order helps review. Profiling is required to establish runtime importance.

### Built-in optimizer handoff

The [matcher](tools/discover/src/pattern.rs) recognizes a whole function with one `&mut [u32]`, one `&[u32]` and a `u32` scale, an unconditional length assertion and one of three loop forms. It accepts a zero-based full range, a unit-step zero-based `while` with a length bound, or zipped mutable destination and immutable source iterators. The body must use explicit wrapping addition and multiplication with corresponding indices or paired values. Changed offsets, ordinary or saturating arithmetic, side effects and missing length guards are outside this matcher.

Every match is provisional. For example, module imports can change the meaning of a name or assertion macro. The scanner neither resolves those names nor verifies the original function, even if both AnTT checkers pass. It never rewrites callers. A full scan with at least one match allows `--tune` to run the existing benchmark once against the reference using the specified workload. No target code enters the timing worker. Look for `discovery.json` at the output root and the normal policy and measurements under `tuning/`. A plain scan with no matches succeeds. A requested tuning run with no matches exits 1. The strict benchmark gate continues to use exit 2.

## Automatic SIMD synthesis

`cargo simd-synthesize PATH` invokes the same scanner as `cargo simd-optimize --synthesize --discover PATH`. Synthesis is opt-in. The `candidate` field describes the original built-in operation only. New transforms have an `ir` field with input roles, original parameter order and a normalized expression. Rejected sites have an `unsupported` reason. No project source is rewritten. A partial scan, an unmatched explicit selection, a failed test or a requested proof failure returns a nonzero status.

### Source and arithmetic contract

1. Accept a simple safe function returning unit with a destination `&mut [u32]`, optional source `&[u32]` and optional `u32` parameter in any order. Require an unconditional equal-length assertion for two slices. Accept a full zero-based indexed `for`, a zero-based unit-step `while`, an explicit zipped pair or mutable iteration over a single destination. Reject offsets, externally visible effects and nonlocal values.
2. Inline up to eight immutable local bindings into one final assignment to the current element. Reject mutable or shadowed locals. Limit expanded expressions to 63 nodes and 16 levels. The scanner recognizes syntax before type checking. Names such as `u32`, assertion macros and methods must resolve as intended in the actual project.
3. Evaluate each expression using only the current source and old destination values, the scalar argument and integer constants. Arithmetic is unsigned. Explicit wrapping addition, subtraction and multiplication reduce after each operation. Saturating addition and subtraction clamp to the `u32` range. Ordinary arithmetic with potentially different overflow semantics is rejected.
4. Support bitwise AND, OR, XOR, complement, unsigned min/max, literal shifts below 32, wrapping shifts and rotations by a literal modulo 32. Expand constant nonzero rotations into complementary shifts and OR. Represent complement as XOR with `u32::MAX`. Preserve the order of noncommutative operands. The generated Rust interface checks lengths before writing. The exact panic message can differ.
5. Feed only validated trees to code generation. The default worker executes the reconstructed expression. `--against-source` also includes a trusted standalone Rust file as a module and invokes the public top-level function as the baseline. This tests the actual function on the measured inputs. Its dependency graph, feature configuration and surrounding project can still differ from deployment.

### Generation and correctness checks

- [Rust emitter](tools/synth_codegen.py) generates a scalar reference, AVX2, AVX2 with a four-word cleanup and up to three scalar lanes, four-vector unrolling, a destination-alignment prefix and an AVX-512F masked tail. Vector code reuses identical intermediate values and implements saturation with unsigned min/max. Probe the CPU before entering a target-feature function. By default unknown layouts use the Rust fallback in tuned mode. An untuned run defaults to checked assembly when available, otherwise unrolled AVX2.
- [Z3 queries](tools/synth_smt.py) ask for a counterexample to per-lane equivalence between the scalar tree and the vector plan. Separate obligations check a generic partition of 64-bit indices into complete blocks of 4, 8, 16 and 32 words and a tail. `--prove` requires an unsatisfiable answer for every query. The model assumes valid slices and independent lanes. The prefix and tail obligations model index arithmetic, including mask construction. The solver does not inspect Rust source semantics, vector code generation, actual pointers or machine instructions.
- [Assembly emitter](proof/synthesis/README.md) handles two slices and up to six binary operations after expansion. It emits a mathematical contract, scalar and eight-lane instruction lists, loop proofs and an encoding theorem. With `--rattle`, run both pinned AnTT checkers on the body whose bytes match the first linked symbol before execution. Require identical symbol bytes after each rebuild. Unsupported cases get a recorded reason and continue with Rust candidates unless `--require-rattle` is set. That flag excludes intrinsic and hybrid candidates from training and both policy tables. The differential tests and direct holdout controls still exercise them when available.
- [Native worker](tools/synth_driver.rs) compares the original or reconstructed Rust, every candidate and both policy entry points to a widened arithmetic oracle. Check edge values, unequal lengths for two slices, destination canaries, all pairs of word-aligned residues modulo 64, empty inputs and lengths around block boundaries. On x86-64 glibc Linux, also test read-only input and inaccessible pages bordering each buffer. The harness adapts in-place operations to its two-slice test signature using a dummy source. Repeat the matrix after freezing a tuned policy. During timing, compare each whole batch against the iterated oracle outside the clock.

### Compact Rattle assembly

Keep the original map specification and five-word System V interface. In compact mode, reuse duplicate reads, fold memory operands into arithmetic where supported, and justify operand exchanges by commutativity. Reserve working registers and persistent broadcasts before assigning independent vector results. Emit eight groups of eight words per main iteration, reducing to four groups if register pressure requires it. Finish with complete eight-word vectors, one optional four-word XMM operation and up to three scalar steps with no scalar back edge. The generated proof establishes bounds and the completed prefix for each store. See [the proof details](proof/synthesis/README.md).

Each assembly variant has a distinct hidden symbol, byte digest and checker record. Both must pass before executing a dual-variant worker. The auditor can narrow an application check to one retained symbol. It always checks the entire archive and any saved trial. With `--rattle` the tuning default is `both` (original and compact). The untuned default is `compact`. The `--rattle-variant` option accepts one form or `compare` for compact and scheduled together.

### Scheduled Rattle assembly and short inputs

- Retain the same elementwise contract. Allocate disjoint vector temporaries for concurrent groups, preserving invariant broadcasts and previous live results. Issue the same instruction across each batch before moving to its next stage. Generate read obligations in issue order and store the results in increasing address order.
- Subtract one group width from the source length once. A borrow skips the wide loop. Otherwise each batch increments the index and re-enters only when it is at most the precomputed limit. A complete prefix equal to the slice length skips cleanup. Process the remainder in 16-word groups, then at most one eight-word step, one four-word step and three single words.
- For a load masked by the complement of the scalar argument, allow `vandn` with a proved complement identity. Keep the original XOR-based mathematical specification.
- Generate a distinct `apply_hybrid` entry point when scheduled assembly exists. Preserve argument order and check lengths before any writes. For 0–15 words, dispatch on the exact length and evaluate the original scalar expression in safe Rust. For larger inputs, perform the usual platform and feature checks before calling the scheduled symbol. The proof covers only the assembly branch under its entry conditions. Record the cutoff in `run.json` and identify the active branch in each timing row.

### Workload specialization

With `--specialize --tune`, generate a direct `apply_specialized` with the same signature as the source. Handle one word before the main switch and preserve the equal-length check on every branch. On AVX2 CPUs use two four-word operations for length eight, constant Rust loops for other lengths below 16 and fixed AVX2 loops for up to 64 distinct requested lengths from 16 through 511 in ascending order. Use compact AVX2 for the remaining short lengths. At 512 or more, align destination stores with a scalar prefix, process four vectors per block and clean up the tail. Extra fixed arms cost binary space. Other CPUs can use the Rust reference. Where scheduled assembly is available, also measure `peeled`, which processes up to seven leading words in Rust at lengths of at least 512 and passes the remaining slices to the unchanged scheduled body.

Pool per-call policy choices by nonzero length below 512. Require a strict majority of the requested layouts to pass the applicable per-layout training gate and rank qualifying candidates by median layout ratio. Confirm and validate each frozen length choice by the same majority rule using the normal thresholds. This choice also applies to layouts unseen for that length. A majority can hide regressions. Report every layout separately in the holdout, with no pooling of win counts. For longer inputs and for all cached decisions, keep the exact layout keys. The direct measurements remain available under `--require-rattle`, which restricts the policy candidates to assembly.

### Four-update fusion

`tools/fuse.py` consumes a full scheduled run against original trusted Rust. Require a scalar parameter, two slices and a pure independent per-lane update. Generate a separate module with `apply_four(dst, src, keys)` in this fixed order. Require equal lengths before writing. The source must stay unchanged and no intermediate destination may be read by the caller. This is an explicit API for a repeated operation. It never infers that a sequence of user calls may be reordered.

- Let `F(d,s,k)` denote the extracted lane expression. Try parameter reducers using concrete counterexamples as a filter. Require Z3 to show that `F(F(d,s,a),s,b) = F(d,s,combine(a,b))` for all 32-bit inputs before using any reducer. Compose the identity three times from left to right. The resulting one-key call uses the hybrid entry point. If no rule applies or a proof is inconclusive, evaluate all four updates in order within one pass.
- For unsigned saturating addition of a wrapping product, compute four wrapping products of the source by prefix sums of keys. A low sum carries exactly when it falls below its previous value. Accumulate the no-carry masks and add the old destination last. Output the final sum for lanes with no carry and the maximum word elsewhere. Prove low-product distributivity, saturating commutativity and associativity, and the no-carry step for any prior mask. On AVX-512F at length 16 or above, handle the last 1–15 words with masked loads and a masked store. Otherwise use the four-step AVX2 or scalar code.
- With `--factor`, recognize `(d << h) + C * g(s,k)` where `g` is independent of the destination and all operations wrap. Set `q = 2^h` and compute `d*q^4 + C*(q^3*g0 + q^2*g1 + q*g2 + g3)` modulo 2^32. Prove the shift conversion and polynomial identity over four arbitrary words. Reduce every coefficient before emitting code, including those that become zero. LLVM chooses the vectorization of this Rust loop.
- Run both AnTT checkers on the scheduled symbol in each new executable before timing. Verify that its bytes match the parent run. Some paths never enter the symbol. The proof covers the scheduled body under its preconditions. Z3 checks identities in the extracted model. Compiler lowering, feature tests, the Rust wrappers and their correspondence to the original program still need testing and review.

Measure `apply_four`, an ordinary Rust loop applying the four operations per element and four scheduled calls against four separate original Rust calls. Pass the same four runtime keys to each, with the same buffers and repetitions. Verify one call and every repeated batch against the iterated oracle. For the comparison with already fused Rust, separately divide its elapsed time by the generated elapsed time within each round. These are interleaved controls in the same experiment. The four-update `--require-all` gate only counts generated fusion against four original calls. Its result is independent of the single-call dispatch gate.

### Timing and policy

Use the [training and confirmation thresholds](#decision-process) below with the native Rust driver. The policy key omits source alignment for in-place transforms. First rank the direct implementations on training batches. Send qualified choices through confirmation and validation twice, once with the per-call dispatch cost and once with the lookup outside the timed batches. A candidate can qualify for one mode and fail the other. Freeze both tables before holdout. Where there is no choice for length one, `apply` handles that fallback inline. A failed holdout never changes the table.

| Holdout mode | What is timed |
|---|---|
| `dispatch` | `apply` makes a decision on every call, including misses. |
| `specialized` | Time the direct Rust and AVX2 length switch. |
| `peeled` | Time the alignment prefix and scheduled assembly suffix together. |
| `cached` | Time the function pointer captured by `select` after a single lookup using the independently validated cached table. A reference remains a fallback even if it times well. |
| `best_simd` | Time the training leader directly for each key, including keys where all candidates lost. A candidate can run a scalar tail for short inputs. |
| `rattle` | Call the original generated assembly directly. |
| `rattle_compact` | Call the verified unrolled AVX2 assembly with four-word cleanup directly. |
| `rattle_scheduled` | Call the rescheduled, verified AVX2 assembly directly, including short lengths. |
| `hybrid` | Time the exact-length Rust shortcut below 16 words and the wrapper around scheduled assembly otherwise. |
| `compact` | Call the corresponding Rust intrinsic kernel directly under the same native CPU flags. |

Only `dispatch` counts toward the synthesis `--require-all` gate. The CSV records paired wins, median time ratios, outcomes, selected implementation and evidence. The charts aggregate by the median of layout ratios and count individual layout wins. `tools/audit_synthesis.py` reconstructs decisions from raw timings and checks artifact hashes. Replay with `--prove` or `--rattle PATH` to redo the formal checks. Use `--kernel kernel-01 --elf PATH` to check a linked consumer. Hashes detect inconsistencies in a trusted archive and cannot authenticate a third-party report. The [trust boundary](#what-remains-trusted) applies throughout.

## Built-in automatic kernel selection

The optimizer searches a fixed registry of five Rattle encodings. The upstream loop handles eight words at once. The derived versions process 16 or 32 at once, use scalar instructions alone, or peel up to seven words from a Rust destination to reach a 32-byte boundary before the 32-word loop. All SIMD variants have scalar cleanup. The alignment proof allows both branches for arbitrary addresses. The code uses unaligned vector accesses even after peeling.

An optional experimental registry also includes an AVX2 loop with short tails, a four-vector block loop, an alignment prefix, AVX-512F masks if available and a specialized Rust loop for each requested length from 1 to 128. These Rust choices pass through the same arithmetic tests and timing gates. They have no AnTT evidence. The 7- and 128-element specializations are represented in the full differential matrix. Every timed specialization gets its own arithmetic checks in the worker.

### Measurement

An input key is `(element count, source address mod 64, destination address mod 64)`. It must have nonnegative length up to 16,777,216 and byte offsets from 0 to 60 divisible by four. An invocation accepts up to 4,096 unique keys. Every generated match has an ordinary Rust default. There is no extrapolation to neighboring sizes. The separate `selected` policy resolves a function pointer once per shape. The `dispatch` policy pays for its match inside every timed call. A directly called, inlined, compile-time-sized loop can behave differently.

The native worker is a temporary Cargo application compiled with `-C target-cpu=native -C opt-level=3`. It checks the result after every batch against a widened arithmetic oracle. For repetitions `r`, the effective factor is `(r × scale) mod 2^32`. Batches start from the same contents on the same addresses. Both sides use opaque function pointers. Calibration targets a fixed duration using native Rust, and each pair gets identical repetitions. Pair order alternates, candidate order rotates, and the score is the median of the individual time ratios `native_ns / choice_ns`. The score must meet both the ratio and win-count thresholds.

### Decision process

1. Test release-mode native code and inspect every linked assembly symbol before timing each worker. Pins are trusted inputs. With `--rattle`, both checkers also run on the frozen final worker before the holdout. A checker failure stops the run before policy export.
2. **Train.** Use six pairs targeting 0.5 ms per batch. Exclude zero lengths. Require at least 1.05× and five wins. Rank survivors by median ratio, breaking ties by win count and then registry order.
3. **Confirm.** Compile both policies with the leading candidate per surviving key. Measure each mode separately on fresh data in another process using 12 pairs targeting 1 ms per batch. Require at least 1.10× and 10 wins. Discard choices that fail for each mode independently.
4. **Validate.** Compile the reduced matches and repeat the confirmation criteria with new operands and allocation padding. Dropped choices cannot return. This helps catch changes in branch costs and address sensitivity.
5. **Hold out.** Recompile the pruned policies and measure both modes on all keys in a fourth process. Keep the same 1.10× and 10/12 criteria. Record wins, unconfirmed choices and fallbacks, including their losses. This phase never rewrites the module. A failed check against this final data means the corresponding dispatch choice should be reviewed before use.
6. **Report.** `--require-all` exits 2 if any case in either mode falls short. Zero-length controls always use the Rust fallback and fail this strict condition. Report nonempty cases separately as well. Without this flag, a successfully completed experiment exits 0 regardless of speed. The short smoke mode uses four training pairs and six pairs per later stage, shortened batches and the same fractional win requirements. It supplies no performance recommendation.

The holdout changes data and allocation padding while keeping the measured keys and machine fixed. Repeated calls favor hot branches. No claim is made about cold caches, mixed lengths, different alignments, different machines or inline code. These gates screen for promising choices and do not bound statistical error. To use a result, measure the actual application and rerun the checkers on its unstripped ELF. Replaying a CSV or comparing hashes does not establish proof validity.

## Extending the optimizer to other operations

1. Profile a real Cargo application and capture LLVM loop-vectorization remarks alongside disassembly. Select a measured, CPU-bound loop where native Rust lacks profitable SIMD. Exclude allocation, I/O, callbacks, shared mutable state, problematic aliasing and unwinding.
2. Freeze a total integer specification and test the original function against it. Prove agreement with the Rust source separately before claiming translation equivalence. Floating-point reassociation requires its own accuracy contract.
3. Extend the existing generator to the new operation with a bounded set of instruction lists. Candidates may change only code and proofs. Fix the contract, entry assumptions, checker, benchmark and safety policy outside that search.
4. Reject unchecked bodies, unreviewed memory access, stack scratch, external calls and unmatched encodings. Run each surviving candidate in isolation. Require the formal, integration and timing gates above.
5. Produce a reviewable patch and evidence for every target. Preserve the Rust fallback. Recheck the final linked bytes on every build. Do not publish a blanket claim about the containing Rust program.
