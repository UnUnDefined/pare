"""Insert one four-u32 XMM step and optionally unroll the scalar remainder.

The generated AnTT proof specializes the existing eight-lane proof from
Rattle's tests/programs/assembly (Copyright 2026 Anthropic PBC,
SPDX-License-Identifier: Apache-2.0).
"""


def _once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"expected one cleanup anchor {before!r}")
    return text.replace(before, after)


# These operations map to Vector.copy, put_all, integers or shift_lanes.
# RattleAssembly.Notation.narrow uses bits128 in every one of these
# cases. Guard additions to the instruction set because the notation
# silently leaves an instruction unchanged if it has no narrow form.
_NARROW = {
    "vmov",
    "vstore",
    "vpmull",
    "vpadd",
    "vpsub",
    "vpmaxu",
    "vpminu",
    "vpsll",
    "vpsrl",
    "vxor",
    "vand",
    "vandn",
    "vor",
}


def add_four(body: str, proof: str, vector) -> tuple[str, str]:
    """Apply to the synthesized eight-lane sources. Use proof="" for export."""
    if any(op.split()[0] not in _NARROW for op in vector.ops):
        raise ValueError("unrecognized instruction in XMM cleanup")
    body = body.replace(
        "and then the rest one by one", "then four, then single elements"
    )
    body = _once(
        body,
        "abbrev pub singles",
        "abbrev pub fours : ℕ\nfours = 4\n\nabbrev pub singles",
    )
    body = _once(body, "jcc above singles", "jcc above fours")
    ops = [
        "label fours",
        "lea rcx (at rax 4)",
        "cmp rcx (reg rsi)",
        "jcc above singles",
        *(f"narrow ({op})" for op in vector.ops),
        "mov rax (reg rcx)",
        "label singles",
    ]
    body = _once(body, "    ∷ label singles", "\n".join(f"    ∷ {op}" for op in ops))
    if not proof:
        return body, proof

    # Keep the existing lane equation and one 'within' obligation per access.
    # Only the length and continuation change. The step falls through directly
    # to singles, so there is no loop or new recursion on the cleanup path.
    proof = _once(
        proof,
        "use blocks, body, code, singles",
        "use blocks, body, code, singles, fours",
    )
    start = proof.index("    by_blocks :")
    end = proof.index("\n\n", start)
    main = proof[start:end]
    head = main[: main.index("    by_blocks zero ")]
    head = head.replace("by_blocks :", "by_fours :").replace(
        "k < 8 → lane", "k < 4 → lane"
    )
    head = _once(head, "From this blocks", "From this fours")
    names = "".join(f"spread{reg} " for reg in vector.splats.values())
    step = main[main.index("    by_blocks (suc left)") :]
    step = _once(step, "by_blocks (suc left)", "by_fours left")
    step = _once(step, "by_singles (suc left)", "by_singles left")
    step = _once(step, "i + 8 ≤ length to", "i + 4 ≤ length to")
    step = _once(
        step,
        f"by_blocks left (i + 8) _ _ omega {names}(record",
        "by_singles left (i + 4) _ _ omega (record",
    )

    # Every broadcast is initialized for eight lanes, hence for the low four.
    spreads = "".join(
        f"(λ k is_in. spread{reg} k omega) " for reg in vector.splats.values()
    )
    main = _once(
        main,
        "by_singles (suc left) i _ _ is_enough (record",
        f"by_fours (suc left) i _ _ is_enough {spreads}(record",
    )
    return body, proof[:start] + head + step + "\n\n" + main + proof[end:]


# The final scalar store leaves the index register unchanged. Finish needs only
# the complete prefix and the preserved registers.
_FINISH = """    by_finish : (i : ℕ) (s : Registers) (c : Contents)
        → i ≡ length to
        → saved s ≡ saved (registers_at entry)
        → IsFilled i (λ j. get_or to j 0) wanted (c 0)
        → From this finish s c
    by_finish i s c done kept filled =
        run (kept, tt,
          (λ j is_in. filled.below j omega ∙ sym (get_or-tabulated _ wanted j is_in), tt))

"""


def _guarded_word(label, following, count, accesses, equation):
    within = "".join(f"              within {area} i omega (\n" for area in accesses)
    if following:
        step = f"""by_{following} (i + 1) _ _ omega (record {{
                      kept = now.kept;
                      registers = omega;
                      has_scale = now.has_scale;
                      has_source = now.has_source;
                      filled = {equation};
                    }})"""
    else:
        step = f"by_finish (i + 1) _ _ omega now.kept ({equation})"
    return f"""    by_{label} : (i : ℕ) (s : Registers) (c : Contents)
        → length to < i + {count + 1}
        → Progress entry i s c
        → From this {label} s c
    by_{label} i s c remaining now =
        let registers = now.registers in
        run
          (λ is_done. by_finish i _ _ grind_qf now.kept now.filled,
            λ has_more.
              let fits : i < length to = grind_qf in
{within}                    {step}{")" * (len(accesses) + 1)}

"""


def add_singles(body: str, proof: str, scalar) -> tuple[str, str]:
    """Unroll the residual 0..3 words. Invoke this after add_four."""
    # Even in export-only mode, fail closed if called on the wrong body.
    # Before the XMM pass, the scalar path can have up to seven words left.
    if body.count("    ∷ label fours\n") != 1 or body.count("    ∷ jmp singles\n") != 1:
        raise ValueError("apply add_singles once after add_four")
    labels = ["singles", "last_two", "last_one"]
    body = _once(
        body,
        "abbrev pub finish",
        """abbrev pub last_two : ℕ
last_two = 5

abbrev pub last_one : ℕ
last_one = 6

abbrev pub finish""",
    )
    steps = []
    for label in labels:
        steps.extend(
            [f"label {label}", "cmp rax (reg rsi)", "jcc above_or_equal finish"]
        )
        steps.extend(scalar.ops)
        if label != "last_one":
            steps.append("inc rax")
    first = body.index("    ∷ label singles")
    end = body.index("    ∷ label finish", first)
    body = body[:first] + "".join(f"    ∷ {op}\n" for op in steps) + body[end:]
    if not proof:
        return body, proof

    proof = _once(
        proof,
        "code, singles, fours",
        "code, singles, fours, last_two, last_one, finish",
    )
    start = proof.index("    by_singles :")
    end = proof.index("    by_fours :", start)
    singles = proof[start:end]
    first = singles.index("fills now.filled")
    equation = singles[first : singles.index(";", first)]
    lemmas = _FINISH
    for i in reversed(range(len(labels))):
        next_label = labels[i + 1] if i + 1 < len(labels) else None
        lemmas += _guarded_word(labels[i], next_label, 3 - i, scalar.accesses, equation)

    # Establish concrete remainder bounds at the YMM and XMM exits. No
    # additional assumption about input length enters the public theorem.
    end_fours = proof.index("    by_blocks :", end)
    fours = proof[end:end_fours]
    fours = _once(fours, "(left i : ℕ)", "(i : ℕ)")
    fours = _once(fours, "length to < i + left", "length to < i + 8")
    fours = _once(fours, "by_fours left i s c is_enough", "by_fours i s c remaining")
    fours = _once(
        fours,
        "λ _. by_singles left i _ _ is_enough",
        "λ no_four. by_singles i _ _ grind_qf",
    )
    fours = _once(fours, "by_singles left (i + 4)", "by_singles (i + 4)")
    rest = _once(
        proof[end_fours:],
        "λ _. by_fours (suc left) i _ _ is_enough",
        "λ no_eight. by_fours i _ _ grind_qf",
    )
    return body, proof[:start] + lemmas + fours + rest
