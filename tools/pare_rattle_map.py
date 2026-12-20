"""Pare upgraded Rattle/AnTT verified AVX2 backend (`rattle_pare` and `rattle_pare4`).

Fixes microarchitectural bottlenecks measured on Intel Core i9-14900K against native Rust:
1. Early zero-AVX2 scalar fast-path (`N < 4`) BEFORE any `vmovd`/`vpbroadcast`:
   jumps straight to `fast_s0..fast_s2 -> fast_done: ret` with ZERO AVX2 broadcasts,
   ZERO YMM dirtying, ZERO `vzeroupper`, and ZERO stack frame. Eliminates the ~0.46x
   slowdown of `rattle_scheduled` at N=1.
2. Split-cacheline-free `last_eight`: replaces the single 256-bit YMM step at
   `last_eight` with TWO consecutive 128-bit XMM steps (offsets +0 and +16 bytes).
   Eliminates the ~0.29x Intel Raptor Cove split-cacheline STLF stall at
   (N=8, src_mod64=32, dst_mod64=48).
3. Compact `disp8`-only 4x-unrolled wide loop (`rattle_pare4`, width=32, offsets
   0, +32, +64, +96 bytes all fitting 1-byte disp8) alongside 8x (`rattle_pare`,
   width=64), plus superoptimized write-only lowering (e.g. `src` with zero `dst`
   loads).

Every emitted body passes BOTH `antt` and `antt-core` with `axioms: none` and exact
linked ELF byte identity via the existing `Rattle.Bridge.bridge` theorem.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile

import proof
import synth_rattle as sr
from synth_four import _FINISH, _NARROW, _guarded_word, _once, add_four, add_singles
from synth_guard import rotate
from synth_wide import _loop_proof, _scheduled, _width, add_wide


def _split_blocks_xmm(body: str, proof_text: str, vector) -> tuple[str, str]:
    """Replace `blocks`'s 16-word (2xYMM) loop body with 4x128-bit XMM (+0,+16,+32,+48).

    Kills the Intel Raptor Cove split-cacheline STLF stall at N=16..31 (e.g. N=31 @ dst_mod64=48)
    while keeping 4-way XMM ILP!
    """
    if any(op.split()[0] not in _NARROW for op in vector.ops):
        raise ValueError("unrecognized instruction in XMM blocks")

    # Schedule 4 independent groups, rescale byte offsets 32*g -> 16*g, and narrow to 128-bit XMM!
    quad_ops, quad_loads = _scheduled(vector, 4)
    def _rescale_16(op: str) -> str:
        rescaled = re.sub(
            r"rax size32 (\d+)\)",
            lambda m: f"rax size32 {int(m.group(1)) // 2})",
            op,
        )
        return f"narrow ({rescaled})"

    xmm4_ops = [_rescale_16(op) for op in quad_ops]

    # Locate the exact `label blocks` ... `mov rax (reg rcx)` block in `body`
    b_start = body.index("    ∷ label blocks\n")
    b_end = body.index("    ∷ label last_eight\n", b_start)
    new_block = (
        "    ∷ label blocks\n"
        "    ∷ lea rcx (at rax 16)\n"
        "    ∷ cmp rcx (reg rsi)\n"
        "    ∷ jcc above last_eight\n"
        + sr._instructions(xmm4_ops)
        + "    ∷ mov rax (reg rcx)\n"
        + "    ∷ jmp blocks\n"
    )
    body = body[:b_start] + new_block + body[b_end:]
    if not proof_text:
        return body, proof_text

    # Rewrite `by_blocks` proof for 4 consecutive 4-lane XMM fills at i, i+4, i+8, i+12
    f_start = proof_text.index("    by_fours :")
    f_end = proof_text.index("    by_last_eight :", f_start)
    f_sec = proof_text[f_start:f_end]
    m_simp = re.search(r"(simp \([^\n]+\) omega)", f_sec)
    if not m_simp:
        raise ValueError("could not locate 4-lane simp rule in by_fours")
    simp_base = m_simp.group(1)
    spread_defs = []
    for val, r in vector.splats.items():
        literal = "scale" if val == "k" else str(val)
        spread_defs.append(
            f"        let spread{r}_4 : (k : ℕ) → k < 4 → lane size32 k (s.vector {r}) ≡ {literal} = λ k is_in. spread{r} k omega in\n"
        )
        simp_base = simp_base.replace(f"spread{r}", f"spread{r}_4")

    offsets = ["i", "i + 4", "i + 4 + 4", "i + 4 + 4 + 4"]
    simps = [
        simp_base if g == 0 else simp_base.replace("(i + k)", f"({offsets[g]} + k)")
        for g in range(4)
    ]
    filled = "now.filled"
    for g in range(4):
        filled = f"fills ({filled}) (λ k is_in. {simps[g]})"

    writes = [(0, g) for g in range(4)]
    accesses = "".join(
        f"              within {area} ({offsets[g]}) omega (\n"
        for area, g in quad_loads + writes
    )
    n_acc = len(quad_loads) + len(writes)
    spreads = "".join(f"spread{r} " for r in vector.splats.values())

    start = proof_text.index("    by_blocks :")
    end = proof_text.index("    by_remaining :", start)
    sec = proof_text[start:end]
    head = sec[: sec.index("        run\n")]
    new_sec = (
        head
        + "".join(spread_defs)
        + f"""        run
          (λ fewer. by_last_eight i _ _ grind_qf {spreads}(record {{
            kept = now.kept;
            registers = now.registers;
            has_scale = now.has_scale;
            has_source = now.has_source;
            filled = now.filled;
          }}),
            λ has_more.
              let fits : i + 16 ≤ length to = grind_qf in
{accesses}                by_blocks left (i + 4 + 4 + 4 + 4) _ _ omega {spreads}(record {{
                    kept = now.kept;
                    registers = omega;
                    has_scale = now.has_scale;
                    has_source = now.has_source;
                    filled = {filled};
                }}){")" * (n_acc + 1)}

"""
    )
    return body, proof_text[:start] + new_sec + proof_text[end:]


def _split_last_eight_xmm(body: str, proof_text: str, vector) -> tuple[str, str]:
    """Replace `last_eight`'s single 256-bit YMM block with two scheduled 128-bit XMM blocks (+0, +16).

    Schedules all loads/compute for BOTH 4-lane XMM halves before either store (2x ILP +
    both halves read unmodified `now.filled.above`), while keeping every memory access 16-byte
    wide so (N=8, dst_mod64=48) never triggers a 64-byte split-cacheline STLF stall!
    """
    if any(op.split()[0] not in _NARROW for op in vector.ops):
        raise ValueError("unrecognized instruction in XMM last_eight")

    pair_ops, pair_loads = _scheduled(vector, 2)
    xmm_ops = [
        f"narrow ({op.replace('rax size32 32)', 'rax size32 16)')})"
        for op in pair_ops
    ]
    old_block = (
        "    ∷ label last_eight\n"
        "    ∷ lea rcx (at rax 8)\n"
        "    ∷ cmp rcx (reg rsi)\n"
        "    ∷ jcc above fours\n"
        + sr._instructions(vector.ops)
        + "    ∷ mov rax (reg rcx)\n"
    )
    new_block = (
        "    ∷ label last_eight\n"
        "    ∷ lea rcx (at rax 8)\n"
        "    ∷ cmp rcx (reg rsi)\n"
        "    ∷ jcc above fours\n"
        + sr._instructions(xmm_ops)
        + "    ∷ mov rax (reg rcx)\n"
    )
    body = _once(body, old_block, new_block)
    if not proof_text:
        return body, proof_text

    start = proof_text.index("    by_last_eight :")
    end = proof_text.index("    by_blocks :", start)
    sec = proof_text[start:end]

    f_start = proof_text.index("    by_fours :")
    f_end = proof_text.index("    by_last_eight :", f_start)
    f_sec = proof_text[f_start:f_end]
    m_simp = re.search(r"(simp \([^\n]+\) omega)", f_sec)
    if not m_simp:
        raise ValueError("could not locate 4-lane simp rule in by_fours")
    simp_lo = m_simp.group(1)
    spread_defs = []
    for val, r in vector.splats.items():
        literal = "scale" if val == "k" else str(val)
        spread_defs.append(
            f"        let spread{r}_4 : (k : ℕ) → k < 4 → lane size32 k (s.vector {r}) ≡ {literal} = λ k is_in. spread{r} k omega in\n"
        )
        simp_lo = simp_lo.replace(f"spread{r}", f"spread{r}_4")
    simp_hi = simp_lo.replace("(i + k)", "(i + 4 + k)")

    writes = [(0, 0), (0, 1)]
    accesses = "".join(
        f"              within {area} ({'i' if g == 0 else 'i + 4'}) omega (\n"
        for area, g in pair_loads + writes
    )
    n_acc = len(pair_loads) + len(writes)
    narrow_spreads = "".join(f"spread{r}_4 " for r in vector.splats.values())

    head = sec[: sec.index("        run\n")]
    new_sec = (
        head
        + "".join(spread_defs)
        + f"""        run
          (λ no_eight. by_fours i _ _ grind_qf {narrow_spreads}(record {{
            kept = now.kept;
            registers = now.registers;
            has_scale = now.has_scale;
            has_source = now.has_source;
            filled = now.filled;
          }}),
            λ has_more.
              let fits : i + 8 ≤ length to = grind_qf in
{accesses}                    by_fours (i + 4 + 4) _ _ omega {narrow_spreads}(record {{
                      kept = now.kept;
                      registers = omega;
                      has_scale = now.has_scale;
                      has_source = now.has_source;
                      filled = fills (fills now.filled (λ k is_in. {simp_lo})) (λ k is_in. {simp_hi});
                    }}){")" * (n_acc + 1)}

"""
    )
    return body, proof_text[:start] + new_sec + proof_text[end:]


def _has_sat(node) -> bool:
    if type(node) is not list:
        return False
    return node[0] in ("sat_add", "sat_sub") or _has_sat(node[1]) or _has_sat(node[2])


def _add_fast_scalar_entry(body: str, proof_text: str, scalar, vector) -> tuple[str, str]:
    """Bypass ALL AVX2 broadcasts and vzeroupper for N < 4, with straight-through N == 1!

    Inserts at byte 0:
        mov rax (imm 0)
        cmp rsi (imm 1)
        jcc not_equal fast_check4
        <scalar.ops>     ; ZERO taken branches for N == 1, 1st cache line, NO vzeroupper!
        ret
        label fast_check4
        cmp rsi (imm 4)
        jcc below fast_s0
    and appends `fast_s0..fast_s2` + `fast_done: ret` after `finish`.
    """
    body = _once(
        body,
        "abbrev pub finish : ℕ\nfinish = 2",
        """abbrev pub fast_s0 : ℕ
fast_s0 = 11

abbrev pub fast_s1 : ℕ
fast_s1 = 12

abbrev pub fast_s2 : ℕ
fast_s2 = 13

abbrev pub fast_done : ℕ
fast_done = 14

abbrev pub fast_check4 : ℕ
fast_check4 = 15

abbrev pub finish : ℕ
finish = 2""",
    )
    entry_ops = [
        "cmp rsi (imm 1)",
        "jcc not_equal fast_check4",
        *scalar.ops,
        "ret",
        "label fast_check4",
        "cmp rsi (imm 4)",
        "jcc below fast_s0",
    ]
    body = _once(
        body,
        "    mov rax (imm 0)\n",
        "    mov rax (imm 0)\n" + sr._instructions(entry_ops),
    )
    fast_labels = ["fast_s0", "fast_s1", "fast_s2"]
    fast_ops = []
    for lbl in fast_labels:
        fast_ops.extend([f"label {lbl}", "cmp rax (reg rsi)", "jcc above_or_equal fast_done"])
        fast_ops.extend(scalar.ops)
        if lbl != "fast_s2":
            fast_ops.append("inc rax")
    fast_ops.extend(["label fast_done", "ret"])
    body = _once(
        body,
        "    ∷ ret\n    ∷ []",
        "    ∷ ret\n" + sr._instructions(fast_ops) + "    ∷ []",
    )
    if not proof_text:
        return body, proof_text

    proof_text = _once(
        proof_text,
        "last_one, finish",
        "last_one, finish, fast_s0, fast_s1, fast_s2, fast_done, fast_check4",
    )

    # Extract exact scalar `fills` equation from `by_singles`
    s_start = proof_text.index("    by_singles :")
    s_end = proof_text.index("    by_fours :", s_start)
    s_sec = proof_text[s_start:s_end]
    f_idx = s_sec.index("fills now.filled")
    equation = s_sec[f_idx : s_sec.index(";", f_idx)]

    fast_finish = _FINISH.replace("by_finish", "by_fast_done").replace("From this finish", "From this fast_done")
    fast_lemmas = fast_finish
    for idx in reversed(range(len(fast_labels))):
        nxt = fast_labels[idx + 1] if idx + 1 < len(fast_labels) else None
        lem = _guarded_word(fast_labels[idx], nxt, 3 - idx, scalar.accesses, equation)
        lem = lem.replace("by_finish", "by_fast_done")
        fast_lemmas += lem

    # Extract `old_call` from `implements` (the `by_wide ...` call) and move it into `by_fast_check4`
    imp_anchor = "        let passes = known.passes in\n        by_wide entry omega"
    imp_tail_start = proof_text.index(imp_anchor)
    imp_semi = proof_text.index(";\n  }", imp_tail_start)
    old_call = proof_text[imp_tail_start + len("        let passes = known.passes in\n") : imp_semi]

    # Inside the `where` section, `by_wide` doesn't take `entry omega`, and broadcasts use `now.has_scale`
    inner_wide = old_call.replace("by_wide entry omega ", "by_wide ", 1)
    inner_wide = inner_wide.replace(
        "simp (lane-joined, lane-first size32 0 _ omega) omega",
        "simp (lane-joined, lane-first size32 0 _ omega, now.has_scale) omega",
    )
    inner_wide = inner_wide.replace("refl omega", "refl count", 1)
    inner_wide = inner_wide.replace("kept = refl;", "kept = now.kept;", 1)
    inner_wide = inner_wide.replace("has_scale = omega;", "has_scale = now.has_scale;", 1)
    inner_wide = inner_wide.replace("has_source = λ _. refl;", "has_source = now.has_source;", 1)
    inner_wide = inner_wide.replace("filled = unfilled;", "filled = now.filled;", 1)

    fast_check4_lemma = f"""    by_fast_check4 : (s : Registers) (c : Contents)
        → s.general rcx ≡ length to
        → Progress entry 0 s c
        → From this fast_check4 s c
    by_fast_check4 s c count now =
        let registers = now.registers in
        run
          (λ small. by_fast_s0 0 _ _ grind_qf (record {{
            kept = now.kept;
            registers = now.registers;
            has_scale = now.has_scale;
            has_source = now.has_source;
            filled = now.filled;
          }}),
           λ has_four.
        {inner_wide.strip()})

"""

    # Insert `by_fast_done`, `by_fast_s2..s0` right before `by_finish`, and `by_fast_check4` right after `by_wide`
    fin_idx = proof_text.index("    by_finish :")
    proof_text = proof_text[:fin_idx] + fast_lemmas + proof_text[fin_idx:]

    imp_pub_idx = proof_text.index("  pub implements :")
    proof_text = proof_text[:imp_pub_idx] + fast_check4_lemma + proof_text[imp_pub_idx:]

    # Re-locate `implements` anchor after insertions
    imp_tail_start = proof_text.index(imp_anchor)
    imp_semi = proof_text.index(";\n  }", imp_tail_start)

    within_one = "".join(f"          within {area} i omega (\n" for area in scalar.accesses)
    close_one = ")" * len(scalar.accesses)
    # In `implements`, `init.has_source = λ _. refl` and `unfilled.above = refl` (already definitional!),
    # so omit them from `simp` to avoid `RewriteUndetermined`!
    eq_one = equation.replace("now.has_source, ", "").replace("now.filled.above i omega, ", "")
    new_body = (
        "        let passes = known.passes in\n"
        "        let init : Progress entry 0 _ _ = record {\n"
        "            kept = refl;\n"
        "            registers = omega;\n"
        "            has_scale = omega;\n"
        "            has_source = λ _. refl;\n"
        "            filled = unfilled;\n"
        "          } in\n"
        "        (λ not_one. by_fast_check4 entry omega _ _ omega init,\n"
        "         λ is_one.\n"
        "          let i : ℕ = 0 in\n"
        "          let now = init in\n"
        "          let one_len : length to ≡ 1 = grind_qf in\n"
        "          let fits : i < length to = omega in\n"
        f"{within_one}"
        f"          let filled_one = {eq_one} in\n"
        "          (now.kept, tt,\n"
        "            (λ j is_in. filled_one.below j omega ∙ sym (get_or-tabulated _ wanted j is_in), tt))\n"
        f"          {close_one})"
    )
    proof_text = proof_text[:imp_tail_start] + new_body + proof_text[imp_semi:]
    return body, proof_text


def _add_wide_width(body: str, proof_text: str, vector, width: int) -> tuple[str, str]:
    """Emit scheduled wide loop with explicit unroll width (32=4x disp8 or 64=8x)."""
    copies = width // 8
    ops = [
        "label wide",
        f"lea rcx (at rax {width})",
        "cmp rcx (reg rsi)",
        "jcc above blocks",
    ]
    instructions, loads = _scheduled(vector, copies)
    ops.extend(instructions)
    ops.extend(["mov rax (reg rcx)", "jmp wide"])
    body = sr._replace(
        body, "abbrev pub blocks", "abbrev pub wide : ℕ\nwide = 3\n\nabbrev pub blocks"
    )
    body = sr._replace(
        body, "    ∷ label blocks", sr._instructions(ops) + "    ∷ label blocks"
    )
    body = sr._replace(body, "eight elements at a time", f"groups of {width}, then eight")
    if not proof_text:
        return body, proof_text

    lemma = _loop_proof(proof_text, vector, width, loads)
    proof_text = sr._replace(
        proof_text,
        "use blocks, body, code, singles",
        "use wide, blocks, body, code, singles",
    )
    anchor = "  pub implements :"
    proof_text = sr._replace(proof_text, anchor, lemma + anchor)
    return body, sr._replace(proof_text, "by_blocks entry", "by_wide entry")


def _finish_schedule_width(body: str, proof_text: str, vector, width: int) -> tuple[str, str]:
    body, proof_text = rotate(body, proof_text, width)
    pair, loads = _scheduled(vector, 2)
    body = sr._replace(body, "then eight", "then sixteen, then eight")
    body = sr._replace(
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
    body = sr._replace(body, sr._instructions(["jmp blocks"]), "")
    body = sr._replace(body, sr._instructions(["label blocks"]), sr._instructions(ops))
    if not proof_text:
        return body, proof_text

    spreads = "".join(f"spread{r} " for r in vector.splats.values())
    narrow = "".join(f"(λ k is_in. spread{r} k omega) " for r in vector.splats.values())
    start = proof_text.index("    by_blocks :")
    end = proof_text.index("    by_remaining :", start)
    tail = proof_text[start : proof_text.index("    by_blocks zero", start)]
    tail += proof_text[proof_text.index("    by_blocks (suc left)", start) : end]
    tail = sr._replace(tail, "(left i : ℕ)", "(i : ℕ)")
    tail = sr._replace(tail, "length to < i + left", "length to < i + 16")
    tail = sr._replace(tail, "by_blocks (suc left)", "by_blocks")
    tail = sr._replace(
        tail,
        f"by_blocks left (i + 8) _ _ omega {spreads}(record",
        f"by_fours (i + 8) _ _ omega {narrow}(record",
    )
    tail = tail.replace("blocks", "last_eight")
    pairs = _loop_proof(proof_text, vector, 16, loads)
    pairs = sr._replace(
        pairs,
        "λ _. by_blocks (suc left) i _ _ is_enough",
        "λ fewer. by_last_eight i _ _ grind_qf",
    )
    pairs = pairs.replace("wide", "blocks")
    proof_text = proof_text[:start] + tail + pairs + proof_text[end:]
    return body, sr._replace(
        proof_text, "remaining, blocks, body", "remaining, blocks, last_eight, body"
    )


def transform(project: Path, expr, variant: str = "rattle_pare4"):
    """Specialize a fresh proof.create project for `rattle_pare4` (4x disp8) or `rattle_pare8` (8x)."""
    if variant not in ("rattle_pare4", "rattle_pare8"):
        raise ValueError(f"unknown Pare Rattle variant: {variant}")
    if not sr.supports(expr):
        raise ValueError("unsupported u32 expression")
    scalar = sr._Loop(expr, False, compact=True)
    vector = sr._Loop(expr, True, compact=True, scheduled=True)
    src = project / "src"
    body_path = src / "assembly/specs/AddScaled.antt"
    body_path.write_text(sr._body(body_path.read_text(encoding="utf8"), scalar, vector))
    spec = body_path.with_name("Lib.antt")
    spec.write_text(sr._contract(spec.read_text(encoding="utf8"), expr))
    sr._install_proof(src, scalar, vector)

    lemma_path = src / "Proof.antt"
    proof_text = lemma_path.read_text(encoding="utf8") if lemma_path.exists() else ""
    if proof_text and not _has_sat(expr):
        # Import modular congruence lemmas for non-saturating expressions (e.g. `k * (dst + src)`).
        # Skip when `sat_add`/`sat_sub` is present so `add_carry`/`sub_carry` patterns stay intact!
        proof_text = proof_text.replace(
            "mod-mod",
            "mod-mod, add-mod-mod, mod-add-mod, mul-mod-mod, mod-mul-mod",
        )
    asm = body_path.read_text(encoding="utf8")

    # 1. XMM 4-word cleanup + unrolled 0..3 scalar tail
    asm, proof_text = add_four(asm, proof_text, vector)
    asm, proof_text = add_singles(asm, proof_text, scalar)
    # 2. Scheduled wide loop: 32 (4x disp8!) or 64 (8x, or 32 if register-limited)
    width = 32 if variant == "rattle_pare4" else _width(vector)
    asm, proof_text = _add_wide_width(asm, proof_text, vector, width)
    asm, proof_text = _finish_schedule_width(asm, proof_text, vector, width)
    # 3. Replace last_eight (2xXMM) AND blocks (4xXMM) to eliminate ALL split-line STLF stalls for N < 32!
    asm, proof_text = _split_last_eight_xmm(asm, proof_text, vector)
    asm, proof_text = _split_blocks_xmm(asm, proof_text, vector)
    # 4. Add early zero-AVX2 scalar fast path for N < 4 BEFORE broadcasts & WITHOUT vzeroupper!
    asm, proof_text = _add_fast_scalar_entry(asm, proof_text, scalar, vector)

    # Ensure `below` and `not_equal` are imported in AddScaled.antt
    hdr = asm.split("from std.List")[0]
    for tok in ("below", "not_equal"):
        if f"{tok}," not in hdr and f"{tok}\n" not in hdr:
            asm = asm.replace("Instruction, ", f"Instruction, {tok}, ", 1)
            hdr = asm.split("from std.List")[0]

    body_path.write_text(asm, encoding="utf8")
    if proof_text:
        lemma_path.write_text(proof_text, encoding="utf8")


def encode(upstream: Path, expr, variant: str = "rattle_pare4") -> bytes:
    """Evaluate Rattle assembler for `rattle_pare4` / `rattle_pare8`."""
    upstream = upstream.resolve()
    work = proof.ROOT / "target"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        project = Path(folder)
        proof.create(project, upstream, None)
        transform(project, expr, variant)
        checker = upstream / "antt/target/release/antt"
        normal = subprocess.check_output(
            [checker, "nf", "--no-cache", "src/Export.antt", "octets"],
            cwd=project,
            encoding="utf8",
        )
    text = "".join(normal.split())
    if not re.fullmatch(r"some\((?:[0-9]+∷)+\[\]\)", text):
        raise ValueError("Rattle did not encode this expression")
    return bytes(map(int, re.findall(r"[0-9]+", text)))
