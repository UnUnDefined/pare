"""Peel the destination to a 32-byte boundary before the four-vector loop.

Derived from tests/programs/assembly (Copyright 2026 Anthropic PBC,
SPDX-License-Identifier: Apache-2.0). Both paths use the same contract.
"""

from pathlib import Path

from generate import once, transform as unroll


def transform(project: Path):
    unroll(project, 4)
    body = project / "src/assembly/specs/AddScaled.antt"
    source = body.read_text(encoding="utf8")
    source = once(source, "above_or_equal, add,", "above_or_equal, add, and, equal,")
    source = once(
        source, "abbrev pub wide", "abbrev pub peel : ℕ\npeel = 4\n\nabbrev pub wide"
    )
    anchor = "    ∷ label wide"
    source = once(
        source,
        anchor,
        """    ∷ label peel
    ∷ lea rcx (indexed rdi rax size32 0)
    ∷ and rcx (imm 31)
    ∷ jcc equal wide
    ∷ cmp rax (reg rsi)
    ∷ jcc above_or_equal finish
    ∷ narrow (mov rcx (reg r8))
    ∷ narrow (imul rcx (mem (indexed rdx rax size32 0)))
    ∷ narrow (add rcx (mem (indexed rdi rax size32 0)))
    ∷ store size32 (indexed rdi rax size32 0) rcx
    ∷ inc rax
    ∷ jmp peel
"""
        + anchor,
    )
    body.write_text(source, encoding="utf8")

    proof = project / "src/Proof.antt"
    if proof.exists():
        source = proof.read_text(encoding="utf8")
        source = once(source, "code, singles, wide", "code, singles, wide, peel")
        anchor = "  pub implements :"
        source = once(source, anchor, PEEL + anchor)
        source = once(source, "by_wide entry omega", "by_peel entry omega")
        proof.write_text(source, encoding="utf8")


# The alignment branch only selects a path. The wide loop also supports
# unaligned accesses, so the proof does not need to assume any alignment.
PEEL = """    by_peel : (left i : ℕ) (s : Registers) (c : Contents)
        → length to < i + left
        → ((k : ℕ) → k < 8 → lane size32 k (s.vector 1) ≡ scale)
        → Progress entry i s c
        → From this peel s c
    by_peel zero i s c is_enough _ now = absurd (omega now.registers)
    by_peel (suc left) i s c is_enough is_spread now =
        let registers = now.registers in
        run
          (λ _. by_wide (suc left) i _ _ is_enough is_spread (record {
            kept = now.kept;
            registers = now.registers;
            has_scale = now.has_scale;
            has_source = now.has_source;
            filled = now.filled;
          }),
            λ _.
              (λ is_done. run (now.kept, tt,
                  (λ j is_in. now.filled.below j grind_qf ∙ sym (get_or-tabulated _ wanted j is_in),
                  tt)),
                λ has_more.
                  let fits : i < length to = grind_qf in
                  within 1 i omega (
                    within 0 i omega (
                      within 0 i omega (
                        by_peel left (i + 1) _ _ omega is_spread (record {
                          kept = now.kept;
                          registers = omega;
                          has_scale = now.has_scale;
                          has_source = now.has_source;
                          filled = fills now.filled λ k is_in.
                              let first : i + k ≡ i = omega in
                              rw (lane-first size32 k _ is_in, first, mod-mod (s.general r8) _,
                                  now.has_scale, now.has_source i, now.filled.above i omega)
                                omega;
                        }))))))

"""
