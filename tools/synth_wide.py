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


def _rename(op, regs, group):
    """Rename only vector operands, preserving shift counts and byte offsets."""
    words = op.replace("rax size32 0)", f"rax size32 {32 * group})").split()
    if words[0] == "vstore":
        words[-1] = regs[words[-1]]
    elif words[0] == "vmov":
        words[1] = regs[words[1]]
    else:
        words[2], words[3] = regs[words[2]], regs[words[3]]
        if words[4] == "(vreg":
            words[5] = regs[words[5][:-1]] + ")"
    return " ".join(words)


def _scheduled(vector, copies):
    """Issue a stage across independent vectors before starting the next.

    Broadcasts stay live for the whole function. Within a batch every
    vector gets its own scratch registers. Between batches only the result
    registers survive, since the proof requires all stores at the end.
    """
    stages = vector.ops[:-1]
    store = vector.ops[-1]
    invariant = {r: r for r in vector.splats.values()}
    free = [str(r) for r in range(16) if str(r) not in invariant]
    scratch = sorted({op.split()[1 if op.startswith("vmov ") else 2] for op in stages})
    if not stages:  # A broadcast can be stored directly.
        return [_rename(store, invariant, g) for g in range(copies)], []
    loads = iter(vector.accesses[:-1])
    areas = [next(loads) if "(vaddress " in op else None for op in stages]
    if next(loads, None) is not None:
        raise ValueError("unexpected vector memory access")
    ops, stores, reads = [], [], []
    while len(stores) < copies:
        first = len(stores)
        count = min(len(free) // len(scratch), copies - first)
        if count == 0:
            raise ValueError("insufficient AVX2 registers for scheduled batch")
        pool = iter(free)
        batch = [
            (g, invariant | {reg: next(pool) for reg in scratch})
            for g in range(first, first + count)
        ]
        for op, area in zip(stages, areas):
            for group, regs in batch:
                ops.append(_rename(op, regs, group))
                if area is not None:
                    reads.append((area, group))
        for group, regs in batch:
            stores.append(_rename(store, regs, group))
            free.remove(regs[store.split()[-1]])
    return ops + stores, reads


def _width(vector):
    # 0..4 are working registers. At most eight broadcasts occupy 5..12.
    # In the final group we can also reuse the low result register.
    available = list(range(5 + len(vector.splats), 16 - len(vector.reuse)))
    return 64 if len(available) >= 7 else 32


def add_wide(body, proof, vector, scheduled=False):
    width = _width(vector)
    copies = width // 8
    ops = [
        "label wide",
        f"lea rcx (at rax {width})",
        "cmp rcx (reg rsi)",
        "jcc above blocks",
    ]
    if scheduled:
        instructions, loads = _scheduled(vector, copies)
        ops.extend(instructions)
    else:
        first = 5 + len(vector.splats)
        results = [*range(first, first + copies - 1), 0]
        stores = []
        for group, reg in enumerate(results):
            compute, store = _chunk(vector, group, reg)
            ops.extend(compute)
            stores.append(store)
        ops.extend(stores)
        loads = [(area, g) for g in range(copies) for area in vector.accesses[:-1]]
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

    lemma = _loop_proof(proof, vector, width, loads)
    proof = _replace(
        proof,
        "use blocks, body, code, singles",
        "use wide, blocks, body, code, singles",
    )
    proof = _replace(proof, "  pub implements :", lemma + "  pub implements :")
    return body, _replace(proof, "by_blocks entry omega", "by_wide entry omega")


def _loop_proof(proof, vector, width, loads):
    copies = width // 8
    # Prove reads in their actual issue order, including folded loads. The
    # stores advance IsFilled in steps of eight, each proved lane by lane.
    starts = ["i" + " + 8" * k for k in range(copies)]
    reads = [(area, starts[g]) for area, g in loads]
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
    return (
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


def finish_schedule(body, proof, vector):
    """Rotate the main loop and schedule the shorter YMM cleanup."""
    from synth_guard import rotate

    body, proof = rotate(body, proof, _width(vector))
    # Below one wide iteration, keep two independent vectors in flight,
    # followed by at most one 8-word step. The final step needs no backedge.
    pair, loads = _scheduled(vector, 2)
    body = _replace(body, "then eight", "then sixteen, then eight")
    body = _replace(
        body,
        "abbrev pub blocks",
        "abbrev pub last_eight : ℕ\nlast_eight = 10\n\nabbrev pub blocks",
    )
    ops = [
        "label blocks",
        "lea rcx (at rax 16)",
        "cmp rcx (reg rsi)",
        "jcc above last_eight",
        *pair,
        "mov rax (reg rcx)",
        "jmp blocks",
        "label last_eight",
    ]
    body = _replace(body, _instructions(["jmp blocks"]), "")
    body = _replace(body, _instructions(["label blocks"]), _instructions(ops))
    if not proof:
        return body, proof

    # Turn the old loop into a single guarded step, with <16 remaining on
    # entry. Reuse exactly the same lane and safety proof for two vectors.
    spreads = "".join(f"spread{r} " for r in vector.splats.values())
    narrow = "".join(f"(λ k is_in. spread{r} k omega) " for r in vector.splats.values())
    start = proof.index("    by_blocks :")
    end = proof.index("    by_remaining :", start)
    tail = proof[start : proof.index("    by_blocks zero", start)]
    tail += proof[proof.index("    by_blocks (suc left)", start) : end]
    tail = _replace(tail, "(left i : ℕ)", "(i : ℕ)")
    tail = _replace(tail, "length to < i + left", "length to < i + 16")
    tail = _replace(tail, "by_blocks (suc left)", "by_blocks")
    tail = _replace(
        tail,
        f"by_blocks left (i + 8) _ _ omega {spreads}(record",
        f"by_fours (i + 8) _ _ omega {narrow}(record",
    )
    tail = tail.replace("blocks", "last_eight")
    pairs = _loop_proof(proof, vector, 16, loads)
    pairs = _replace(
        pairs,
        "λ _. by_blocks (suc left) i _ _ is_enough",
        "λ fewer. by_last_eight i _ _ grind_qf",
    )
    pairs = pairs.replace("wide", "blocks")
    proof = proof[:start] + tail + pairs + proof[end:]
    return body, _replace(
        proof, "remaining, blocks, body", "remaining, blocks, last_eight, body"
    )
