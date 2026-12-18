"""Unroll independent AVX2 groups while keeping the proof's memory order explicit.

Adapted from Rattle's AddScaled proof (Copyright 2026 Anthropic PBC,
SPDX-License-Identifier: Apache-2.0). All loads precede the first store so
the lane equations see the original contents of each disjoint group.
"""

from synth_rattle import _instructions, _replace, _vector_rules


def _chunk(vector, group, reg):
    # Keep one result per group alive across the remaining computations.
    # Only the last expression instruction defines the final result.
    ops = [
        op.replace("rax size32 0)", f"rax size32 {32 * group})") for op in vector.ops
    ]
    if len(ops) > 1:
        words = ops[-2].split()
        dst = 1 if words[0] == "vmov" else 2
        if words[dst] != ops[-1].split()[-1]:
            raise ValueError("expected final vector result before store")
        words[dst] = str(reg)
        ops[-2] = " ".join(words)
        ops[-1] = ops[-1].rsplit(" ", 1)[0] + f" {reg}"
    return ops[:-1], ops[-1]


def add_wide(body, proof, vector):
    # 0..4 are working registers. At most eight broadcasts occupy 5..12.
    # In the final group we can also reuse the low result register.
    available = list(range(5 + len(vector.splats), 16 - len(vector.reuse)))
    copies = 8 if len(available) >= 7 else 4
    results = available[: copies - 1] + [0]
    width = 8 * copies
    ops = [
        "label wide",
        f"lea rcx (at rax {width})",
        "cmp rcx (reg rsi)",
        "jcc above blocks",
    ]
    stores = []
    for group, reg in enumerate(results):
        compute, store = _chunk(vector, group, reg)
        ops.extend(compute)
        stores.append(store)
    ops.extend(stores)
    ops.extend(["mov rax (reg rcx)", "jmp wide"])
    body = _replace(
        body, "abbrev pub blocks", "abbrev pub wide : ℕ\nwide = 3\n\nabbrev pub blocks"
    )
    body = _replace(
        body, "    ∷ label blocks", _instructions(ops) + "    ∷ label blocks"
    )
    body = _replace(body, "eight elements at a time", f"groups of {width}, then eight")
    if not proof:
        return body, proof

    # The operations visit source and destination in group order. The
    # stores advance IsFilled in steps of eight, each proved lane by lane.
    starts = ["i" + " + 8" * k for k in range(copies)]
    reads = [(area, start) for start in starts for area in vector.accesses[:-1]]
    writes = [(0, start) for start in starts]
    accesses = "".join(
        f"              within {area} ({start}) omega (\n"
        for area, start in reads + writes
    )
    filled = "now.filled"
    for start in starts:
        equation = ", ".join(_vector_rules(vector)).replace("i + k", f"{start} + k")
        filled = f"""(fills {filled} (λ k is_in.
                         simp ({equation}) omega))"""
    spreads = "".join(f"spread{reg} " for reg in vector.splats.values())
    head = proof[
        proof.index("    by_blocks :") : proof.index(
            "        run\n", proof.index("    by_blocks :")
        )
    ]
    head = head.replace("by_blocks", "by_wide").replace(
        "From this blocks", "From this wide"
    )
    lemma = (
        head
        + f"""        run
          (λ _. by_blocks (suc left) i _ _ is_enough {spreads}(record {{
            kept = now.kept;
            registers = now.registers;
            has_scale = now.has_scale;
            has_source = now.has_source;
            filled = now.filled;
          }}),
            λ has_more.
              let fits : i + {width} ≤ length to = grind_qf in
{accesses}                by_wide left ({starts[-1]} + 8) _ _ omega {spreads}(record {{
                    kept = now.kept;
                    registers = omega;
                    has_scale = now.has_scale;
                    has_source = now.has_source;
                    filled = {filled};
                }})){")" * len(reads + writes)}

"""
    )
    proof = _replace(
        proof,
        "use blocks, body, code, singles",
        "use wide, blocks, body, code, singles",
    )
    proof = _replace(proof, "  pub implements :", lemma + "  pub implements :")
    return body, _replace(proof, "by_blocks entry omega", "by_wide entry omega")
