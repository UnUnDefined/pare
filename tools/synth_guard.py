"""Rotate the wide loop so only one branch remains in its hot path.

The generated proof specializes Rattle's AddScaled loop invariant
(Copyright 2026 Anthropic PBC, SPDX-License-Identifier: Apache-2.0).
"""

import re
import textwrap

from synth_rattle import _replace


def rotate(body, proof, width):
    """Use the incoming source count in rcx to precompute the last valid index."""
    # Equal slice lengths give rcx == rsi on entry. The borrow from
    # subtracting width skips the whole loop when no group fits. Otherwise
    # rcx is invariant through all batches, including the final comparison.
    body = _replace(
        body,
        "abbrev pub wide",
        """abbrev pub batch : ℕ
batch = 7

abbrev pub gate : ℕ
gate = 8

abbrev pub remaining : ℕ
remaining = 9

abbrev pub wide""",
    )
    imports = "from RattleAssembly.Notation use\n    "
    words = body.split(imports)[1].splitlines()[0]
    body = _replace(
        body,
        imports + words,
        imports + ", ".join(sorted(set(words.split(", ")) | {"sub", "below", "add"})),
    )
    body = _replace(
        body,
        f"""    ∷ lea rcx (at rax {width})
    ∷ cmp rcx (reg rsi)
    ∷ jcc above blocks""",
        f"""    ∷ sub rcx (imm {width})
    ∷ jcc below blocks
    ∷ label batch""",
    )
    body = _replace(
        body,
        """    ∷ mov rax (reg rcx)
    ∷ jmp wide""",
        f"""    ∷ add rax (imm {width})
    ∷ label gate
    ∷ cmp rcx (reg rax)
    ∷ jcc above_or_equal batch
    ∷ label remaining
    ∷ cmp rax (reg rsi)
    ∷ jcc above_or_equal finish""",
    )
    if not proof:
        return body, proof

    proof = _replace(
        proof, "use wide, blocks", "use wide, batch, gate, remaining, blocks"
    )
    proof = _replace(proof, "r8, rax, rdi", "r8, rax, rcx, rdi")
    start = proof.index("    by_wide :")
    stop = proof.index("  pub implements :", start)
    main = proof[start:stop]
    header = main[: main.index("    by_wide zero")]
    regs = re.findall(r"s\.vector (\d+)", header)
    spreads = "".join(f"spread{reg} " for reg in regs)
    unused = "_ " * len(regs)
    invariant = _replace(
        header,
        "        → Progress",
        f"""        → s.general rcx + {width} ≡ length to
        → Progress""",
    )
    record = """(record {
            kept = now.kept;
            registers = now.registers;
            has_scale = now.has_scale;
            has_source = now.has_source;
            filled = now.filled;
          })"""
    remaining = (
        header.replace("wide", "remaining")
        + f"""    by_remaining left i s c is_enough {spreads}now =
        let registers = now.registers in
        run
          (λ is_done. by_finish i _ _ grind_qf now.kept now.filled,
           λ _. by_blocks left i _ _ is_enough {spreads}{record})

"""
    )
    # The two mutually recursive blocks consume one unit of proof fuel
    # per edge. A batch requires at least width words, so its extra unit
    # in the length bound is safe even in the zero-fuel base case.
    gate = (
        invariant.replace("wide", "gate")
        + f"""    by_gate zero i s c is_enough {unused}_ now = absurd (omega now.registers)
    by_gate (suc left) i s c is_enough {spreads}limit now =
        let registers = now.registers in
        run
          (λ has_more. by_batch left i _ _ grind_qf {spreads}grind_qf limit {record},
           λ _. by_remaining (suc left) i _ _ is_enough {spreads}{record})
"""
    )
    batch = _replace(
        invariant,
        "        → s.general rcx",
        f"""        → i + {width} ≤ length to
        → s.general rcx""",
    ).replace("wide", "batch")
    batch = _replace(batch, "length to < i + left", "length to < i + left + 1")
    batch += f"""    by_batch zero i s c is_enough {unused}fits _ now = absurd (omega now.registers)
    by_batch (suc left) i s c is_enough {spreads}fits limit now =
        let registers = now.registers in
        run (
"""
    # Reuse add_wide's memory-access obligations and exact lane equations.
    tail = main[main.index("              within") :]
    batch += _replace(
        _replace(tail, "by_wide left", "by_gate left"),
        f"omega {spreads}(record",
        f"omega {spreads}limit (record",
    )
    initial = _replace(
        header,
        "        → Progress",
        """        → i ≡ 0
        → s.general rcx ≡ length to
        → Progress""",
    )
    initial += f"""    by_wide left i s c is_enough {spreads}first count now =
        let registers = now.registers in
        run
          (λ _. by_blocks left i _ _ is_enough {spreads}{record},
           λ has_more. by_batch left i _ _ omega {spreads}grind_qf grind_qf {record})

"""
    proof = (
        proof[:start]
        + remaining
        + "    mutual\n"
        + textwrap.indent(gate + "\n" + batch, "  ")
        + initial
        + proof[stop:]
    )
    return body, _replace(
        proof,
        "          (record {\n            kept = refl;",
        "          refl omega\n          (record {\n            kept = refl;",
    )
