# SIMD Bridge · experiment 01

**Question.** Can a Cargo program call a SIMD routine whose exact linked bytes agree with the Rattle assembler, while retaining a checkable argument for what the routine computes?

**Decision to make.** Keep verification and performance as independent gates. Only recommend adoption after both pass for a named workload, machine and Rust configuration. A successful proof check alone says nothing about speed.

## Scope

Start with one existing, hand-written Rattle `asm fn` whose proof is public. It is a useful control because LLVM can already vectorize the Rust loop. We can test the bridge separately from the harder problem of discovering better algorithms. This version has no optimizer for arbitrary Rust code, no generated Rust intrinsics and no dependence on the full Rattle bootstrap.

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

The target is a normal x86-64 Linux ELF process using the System V calling convention. The sole leaf has no calls, data references outside its inputs, stack scratch space, relocations inside its body or dependence on its own absolute address. All jumps are internal. An explicit five-word interface avoids relying on Rust slice layout.

| At entry | Meaning | Obligation |
|---|---|---|
| RDI | Destination pointer | Exclusive access to n live u32 elements |
| RSI | Destination length | Count in elements |
| RDX | Source pointer | Shared access to n initialized u32 elements |
| RCX | Source length | Must equal RSI even though the code reuses RCX |
| R8D | Scale | Low 32 bits only |
| RSP | Return address | RSP mod 16 = 8 on entry, normal stack, preserved on return |

The caller supplies disjoint arrays for nonempty slices. Each byte length fits a signed pointer offset. Neither address plus its length wraps. The proof model separately requires appropriate register widths, memory contents, separation from its modeled 1 KiB frame and valid stack bounds. System V's red zone is only 128 bytes. This leaf never uses that scratch frame. **Do not generalize this adapter to routines using the model's full frame.**

Runtime dispatch tests AVX2 support, including OS support for vector state as detected by Rust. This specific leaf uses AVX and AVX2 instructions. This is not a check for all x86-64-v3 features. Other platforms and the `portable` feature take the ordinary Rust path. A binary globally compiled with `target-cpu=native` may require that CPU throughout.

## Evidence chain

1. **Select a body.** Use the unchanged upstream `specs/AddScaled.antt`, `specs/Lib.antt` and `proofs/AddScaled.antt`. The last is mounted as module `Rattle.Proof`. Keep the specification independent of the candidate byte stream.
2. **Link once.** Rust embeds a fixed encoding in a hidden function in an executable section. LLVM compiles the wrapper. It does not optimize or reassemble the inner instructions from mnemonics.
3. **Read the actual artifact.** In the final unstripped ELF, resolve exactly one named function with expected size and visibility. Require an allocated, executable, nonwritable section with a consistent file-backed RX mapping. Reject declared text relocations. Compare the extracted bytes' SHA-256 with the reviewed pin. A green result here is an identity check only.
4. **Bind the proof to that artifact.** Insert the extracted octets into [Bridge.antt](proof/Bridge.antt). Check all modules, including the upstream proof. The theorem groups three claims about the same body.
   - Rattle's `assemble false` on this instruction list reduces to the actual byte list. The boolean disables AVX-512.
   - Under the stated `Layout` conditions, the five argument positions and range conditions meet the model's `Passes` predicate.
   - For equal lengths the assembly body satisfies `Implements` for `IsScaledSum` in Rattle's assembly model. The proof covers the vector loop, the scalar remainder and saved registers under the model's entry assumptions.
5. **Test the seams.** Run both Rust paths and independent arithmetic checks. Run protected-page tests with read-only source memory, guard pages before and after, varying offsets and destination canaries. Mutate the linked artifact in memory without executing it. A mismatch, missing symbol, incompatible file or failed proof must fail the relevant check.
6. **Measure separately.** Compare the exact checked kernel with optimized Rust at the same target settings, including dispatch, call and length checks. Report raw pairs and losses. A faster result against a generic CPU baseline alone is insufficient to claim an LLVM miss.

### What remains trusted

The proof's machine is the Rattle assembly model. Its encoder equality ties the model's program to bytes. A formal argument that the x86 CPU executes those bytes according to that model would additionally need the applicable [backend refinement](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/compiler/backend/refinement), with its environment assumptions discharged for Rust. The upstream whole-program theorem excludes foreign code.

The Rust source, its reference's agreement with the formula, compiler, actual arguments, symbol resolution, loader, execution path, CPU and memory state are outside this proof. The file inspector assumes conventional linker metadata and trusted build inputs. It does not attest live code or authenticate third-party binaries. Trust also includes the AnTT checker, its native primitives and upstream definitions. Both Rattle and AnTT are unaudited research previews with known limitations.

## Measurement and admission

Use a release build with the default target and one tuned to this host. Record compiler version, flags, processor, raw timings, ELF identities and proof status. The benchmark uses opaque function pointers, warmup, 12 alternating paired batches per size, equal repetition counts within each pair and an equality check outside the timer. Speedup is the median of reference time divided by candidate time for each pair. The ratio of the displayed time medians may differ.

For a first screening, flag only named sizes with **at least 1.10× median speedup and at least 10 of 12 wins against native Rust**. Empty calls are overhead controls. A flag calls for confirmation on independent runs and real workloads. It does not authorize automatic substitution. Reject a general replacement if it regresses common sizes or misses the native target. Never rely on these exploratory timings for a production decision.

## Automatic discovery

1. Profile a real Cargo application and capture LLVM loop-vectorization remarks alongside disassembly. Select a measured, CPU-bound loop where native Rust lacks profitable SIMD. Exclude allocation, I/O, callbacks, shared mutable state, problematic aliasing and unwinding.
2. Freeze a total integer specification and test the original function against it. Prove agreement with the Rust source separately before claiming translation equivalence. Floating-point reassociation requires its own accuracy contract.
3. Generate a bounded set of instruction lists, for example alternative unroll factors. Candidates may change only code and proofs. Fix the contract, entry assumptions, checker, benchmark and safety policy outside that search.
4. Reject unchecked bodies, unreviewed memory access, stack scratch, external calls and unmatched encodings. Run each surviving candidate in isolation. Require the formal, integration and timing gates above.
5. Produce a reviewable patch and evidence for every target. Preserve the Rust fallback. Recheck the final linked bytes on every build. Do not publish a blanket claim about the containing Rust program.
