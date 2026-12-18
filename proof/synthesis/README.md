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

## Checking the result

From the repository root, with the pinned checkout and both AnTT checkers built, run

```sh
python3 proof/synthesis/check.py /path/to/upstream
```

This builds a separate Rust consumer for a saturating transform, verifies its linked bytes with both checkers and exercises the direct and cached interfaces. It also checks two generated expressions covering all twelve operators. Four negative controls separately change a scalar instruction, a vector instruction, a specification constant and a byte of the encoding. Each must fail at its intended proof step.

The checked theorem relates the generated Rattle body to the generated `IsMap` specification for equal-length slices under the model's entry conditions. It also checks that Rattle's assembler produces the supplied bytes. The standalone test supplies assembler output. The synthesis driver also compares that output to the linked ELF symbol. Keep the expression, generated sources and byte digest together because the theorem statement refers to definitions by name.

Extracting a Rust expression, translating it into the specification, establishing the caller's memory and CPU preconditions, and the fidelity of the machine model to real hardware remain trust boundaries. The proof gives no speed guarantee.
