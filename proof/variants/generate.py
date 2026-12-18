"""Derive 2x and 4x AVX2 loops and a scalar control, including proof steps.

Adapted from Rattle's tests/programs/assembly (Copyright 2026 Anthropic PBC,
SPDX-License-Identifier: Apache-2.0). The variants retain the upstream
scalar loop, public contract and entry assumptions.
"""

from pathlib import Path


def once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"expected one upstream anchor: {before!r}")
    return source.replace(before, after)


def instructions(copies):
    # Keep register 1 for the broadcast. Schedule all the products, then
    # all the sums, before any store. This makes the lanes independent.
    registers = [0, 2, 3, 4][:copies]
    ops = [
        "label wide",
        f"lea rcx (at rax {copies * 8})",
        "cmp rcx (reg rsi)",
        "jcc above blocks",
    ]
    for i, reg in enumerate(registers):
        ops.append(
            f"vpmull size32 {reg} 1 (vaddress (indexed rdx rax size32 {32 * i}))"
        )
    for i, reg in enumerate(registers):
        ops.append(
            f"vpadd size32 {reg} {reg} (vaddress (indexed rdi rax size32 {32 * i}))"
        )
    for i, reg in enumerate(registers):
        ops.append(f"vstore (indexed rdi rax size32 {32 * i}) {reg}")
    ops.extend(["mov rax (reg rcx)", "jmp wide"])
    return "".join(f"    ∷ {op}\n" for op in ops)


def wide_lemma(copies):
    # Prove each access separately. The earlier stores extend the prefix
    # known to satisfy IsScaledSum, one group of eight at a time.
    starts = ["i" + " + 8" * i for i in range(copies)]
    accesses = "".join(
        f"              within {area} ({start}) omega (\n"
        for area in [1, 0, 0]
        for start in starts
    )
    filled = "now.filled"
    for start in starts:
        filled = f"""(fills {filled} (λ k is_in.
                          simp (lane-joined, is_spread, now.has_source,
                              now.filled.above ({start} + k) omega, mul-mod-mod)
                            omega))"""

    return f"""    by_wide : (left i : ℕ) (s : Registers) (c : Contents)
        → length to < i + left
        → ((k : ℕ) → k < 8 → lane size32 k (s.vector 1) ≡ scale)
        → Progress entry i s c
        → From this wide s c
    by_wide zero i s c is_enough _ now = absurd (omega now.registers)
    by_wide (suc left) i s c is_enough is_spread now =
        let registers = now.registers in
        run
          (λ _. by_blocks (suc left) i _ _ is_enough is_spread (record {{
            kept = now.kept;
            registers = now.registers;
            has_scale = now.has_scale;
            has_source = now.has_source;
            filled = now.filled;
          }}),
            λ has_more.
              let fits : i + {8 * copies} ≤ length to = grind_qf in
{accesses}                by_wide left ({starts[-1]} + 8) _ _ omega is_spread (record {{
                    kept = now.kept;
                    registers = omega;
                    has_scale = now.has_scale;
                    has_source = now.has_source;
                    filled = {filled};
                }})){")" * (3 * copies)}

"""


def transform(project: Path, copies: int):
    if copies == 0:
        return scalar(project)
    if copies not in (2, 4):
        raise ValueError("use 0 for scalar or 2 or 4 for AVX2")
    body = project / "src/assembly/specs/AddScaled.antt"
    source = body.read_text(encoding="utf8")
    source = once(
        source,
        "eight elements at a time, and then the rest one by one.",
        f"groups of {copies * 8}, then eight, then single elements.",
    )
    source = once(
        source,
        "abbrev pub blocks",
        "abbrev pub wide : ℕ\nwide = 3\n\nabbrev pub blocks",
    )
    label = "    ∷ label blocks"
    source = once(source, label, instructions(copies) + label)
    body.write_text(source, encoding="utf8")

    proof = project / "src/Proof.antt"
    if proof.exists():
        source = proof.read_text(encoding="utf8")
        source = once(source, "code, singles", "code, singles, wide")
        anchor = "  pub implements :"
        source = once(source, anchor, wide_lemma(copies) + anchor)
        source = once(source, "by_blocks entry omega", "by_wide entry omega")
        proof.write_text(source, encoding="utf8")


def scalar(project: Path):
    # Reuse the existing scalar remainder loop as the only loop. No SIMD
    # broadcast or vzeroupper is needed, including on an empty input.
    body = project / "src/assembly/specs/AddScaled.antt"
    source = body.read_text(encoding="utf8")
    source = once(
        source,
        "in AVX2: eight elements at a time, and then the rest one by one.",
        "without SIMD setup, for short inputs.",
    )
    begin = source.index("    Instruction, above,")
    end = source.index("from std.List")
    source = (
        source[:begin]
        + """    Instruction, above_or_equal, add, cmp, imm, imul, inc, indexed, jcc, jmp, label,
    mem, mov, narrow, r8, rax, rcx, rdi, rdx, reg, ret, rsi, size32, store
"""
        + source[end:]
    )
    source = once(source, "abbrev pub blocks : ℕ\nblocks = 0\n\n", "")
    begin = source.index("    vmovd 1 r8")
    end = source.index("    ∷ label singles")
    source = source[:begin] + "    mov rax (imm 0)\n" + source[end:]
    source = once(source, "    ∷ vzeroupper\n", "")
    body.write_text(source, encoding="utf8")

    proof = project / "src/Proof.antt"
    if proof.exists():
        source = proof.read_text(encoding="utf8")
        source = (
            source[: source.index("    by_blocks :")]
            + source[source.index("  pub implements :") :]
        )
        for unused in [", lane-joined", "lane, ", "blocks, ", ", mul-mod-mod"]:
            source = once(source, unused, "")
        begin = source.index("        by_blocks entry omega")
        end = source.index("          (record {", begin)
        source = (
            source[:begin]
            + "        by_singles entry omega (suc (length to)) 0 _ _ omega\n"
            + source[end:]
        )
        proof.write_text(source, encoding="utf8")
