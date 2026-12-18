# Rattle expression synthesis

`tools/synth_rattle.py` lowers a tree of up to six binary operations over unsigned 32-bit words. Leaves are `dst` (the old output element), `src`, `k` (one scalar argument), or a u32 literal. For example, `["sat_add", "dst", ["mul", "src", "k"]]` first wraps the product to 32 bits and then saturates the addition.

| Operators | Semantics |
| --- | --- |
| `add`, `sub`, `mul` | Wrap modulo 2³² at each operation |
| `xor`, `and`, `or` | Bitwise |
| `min`, `max` | Unsigned comparison |
| `shl`, `shr` | Logical shift by a literal count modulo 32 |
| `sat_add`, `sat_sub` | Clamp to the unsigned 32-bit range |

The backend renders a pointwise specification directly from the expression. It separately selects AVX2 instructions for eight lanes and scalar instructions for the remainder. It processes the subtree requiring more registers first while preserving operand order. Each distinct broadcast is initialized once.

AVX2 lacks saturating arithmetic on 32-bit lanes. For M = 2³² − 1, the vector loop computes `min(a, M - b) + b` or `max(a, b) - b`. The scalar loop uses the carry or borrow flag to select the saturated result. [Word.antt](Word.antt) proves these identities and the unsigned comparison rules.

## Compact AVX2

The [original](../../results/synthesis/kernel-01/antt/assembly/specs/AddScaled.antt) and [compact](../../results/compact/kernel-01/compact/antt/assembly/specs/AddScaled.antt) variants share the same pointwise contract. This project generates Rattle assembly through its AnTT definitions and assembler. It does not change the upstream compiler or translate LLVM machine code back into Rattle.

- The compact instruction selector keeps repeated reads in registers and uses a memory operand when possible. For commutative operations it can exchange the operands. Each exchange adds a specialized arithmetic or bitwise lemma to the lane proof.
- [The wide loop](../../tools/synth_wide.py) checks the full group bound once. All eight vectors read the old inputs before the first store. Each store extends the proved prefix by eight words. The generator uses four groups when the available registers cannot retain eight independent results. The six benchmarks all fit eight groups.
- [The cleanup](../../tools/synth_four.py) first uses the original eight-lane loop until fewer than eight words remain. If four words fit, `narrow` selects real 128-bit memory accesses and arithmetic. The low four lanes of each broadcast inherit the eight-lane invariant. A whitelist rejects operations without supported narrowing. At the exit, fewer than four words remain. Three guarded scalar steps finish the prefix and return.
- The encoder uses VEX instructions. Native Rust can use additional CPU features even when the source uses 256-bit intrinsics. The new program is proved from its own instruction list and actual bytes. The proof makes no assertion that LLVM produced the same instruction sequence.

## Scheduled AVX2

The [schedule](../../tools/synth_wide.py) traces the vector operands of one group. It renames the scratch registers for each independent group and issues the same stage across a batch. Broadcasts remain fixed. Once a batch finishes, only the final result registers stay reserved. The generator allocates fewer simultaneous groups for expressions with extra temporaries. It emits each `within` obligation in the new memory-access order. All loads precede the first store of the batch of results proved by `fills`.

In the [rotated loop](../../tools/synth_guard.py), `rcx` initially contains the source length. Equal lengths let us subtract the width once, branch to cleanup on borrow and retain the last valid starting index. The mutually recursive `by_batch` and `by_gate` proofs establish the next prefix and guard. `by_remaining` permits an immediate return when the destination is complete. A separate proof checks the paired 16-word loop. Its exit bound makes the last eight-word vector a single guarded step. The XMM and scalar paths retain the existing proof structure.

For `x & !k`, the generated `invert_word` lemma uses AnTT's `bit_xor-two-pow-sub-one` to justify the model's complement operation in `vandn`. Compact and scheduled scalar lowering explicitly narrow a memory subtrahend or bitwise operand when a direct operand would expose a wider natural number in the model.

The generated Rust `apply_hybrid` bypasses the assembly call below 16 words. Tests compare every small length with a widened oracle. Above the cutoff, the same scheduled symbol and byte checks apply. The wrapper and its cutoff remain outside the assembly proof.

## Checking the result

From the repository root, with the pinned checkout and both AnTT checkers built, run

```sh
python3 proof/synthesis/check.py /path/to/upstream
```

This builds a separate Rust consumer for a saturating transform, verifies its linked bytes with both checkers and exercises the direct and cached interfaces. It also checks two generated expressions covering all twelve operators. Four negative controls separately change a scalar instruction, a vector instruction, a specification constant and a byte of the encoding. Three more controls change the final wide load offset, the four-lane arithmetic and the final scalar update. Two more change a scheduled product register and the precomputed loop bound. Each must fail at its intended proof step.

A second Rust consumer checks source-first argument order without a scalar argument, tiny and scheduled paths at lengths 0–80, canaries, and mismatched lengths. The test audits its retained scheduled ELF symbol and confirms that strict training excludes hybrid and intrinsic candidates.

The checked theorem relates the generated Rattle body to the generated `IsMap` specification for equal-length slices under the model's entry conditions. It also checks that Rattle's assembler produces the supplied bytes. The standalone test supplies assembler output. The synthesis driver also compares that output to the linked ELF symbol. Keep the expression, generated sources and byte digest together because the theorem statement refers to definitions by name.

Extracting a Rust expression, translating it into the specification, establishing the caller's memory and CPU preconditions, and the fidelity of the machine model to real hardware remain trust boundaries. The proof gives no speed guarantee.
