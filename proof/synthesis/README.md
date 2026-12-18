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

## Checking the result

From the repository root, with the pinned checkout and both AnTT checkers built, run

```sh
python3 proof/synthesis/check.py /path/to/upstream
```

This builds a separate Rust consumer for a saturating transform, verifies its linked bytes with both checkers and exercises the direct and cached interfaces. It also checks two generated expressions covering all twelve operators. Four negative controls separately change a scalar instruction, a vector instruction, a specification constant and a byte of the encoding. Three more controls change the final wide load offset, the four-lane arithmetic and the final scalar update. Each must fail at its intended proof step.

The checked theorem relates the generated Rattle body to the generated `IsMap` specification for equal-length slices under the model's entry conditions. It also checks that Rattle's assembler produces the supplied bytes. The standalone test supplies assembler output. The synthesis driver also compares that output to the linked ELF symbol. Keep the expression, generated sources and byte digest together because the theorem statement refers to definitions by name.

Extracting a Rust expression, translating it into the specification, establishing the caller's memory and CPU preconditions, and the fidelity of the machine model to real hardware remain trust boundaries. The proof gives no speed guarantee.
