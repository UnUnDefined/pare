"""AVX2 nibble populations over four vectors, with an optional fused bitwise op."""

import pare_series_rattle as shared

import proof

POP, AND, OR, XOR, ANDNOT = KINDS = tuple(
    op + "popcnt_u64" for op in ("", "and_", "or_", "xor_", "andnot_")
)
OPS = {
    AND: ("and", "bit_and"),
    OR: ("or", "bit_or"),
    XOR: ("xor", "bit_xor"),
    ANDNOT: ("andn", "bit_and"),
}


def abi(kind):
    ptrs = "src: *const u64" if kind == POP else "a: *const u64, b: *const u64"
    return ptrs + ", len: usize -> usize"


def instructions(kind):
    table = bytes(i.bit_count() for i in range(16))
    n = "rsi" if kind == POP else "rdx"
    ops = ["mov rcx (imm 0)", "vxor size64 0 0 (vreg 0)", "vxor size64 11 11 (vreg 11)"]
    for reg, row in [(9, table[:8]), (7, table[8:])]:
        ops += [f"mov r8 (imm {int.from_bytes(row, 'little')})", f"vmovq {reg} r8"]
    ops += [
        "vpunpckl size64 9 9 (vreg 7)",
        "vinsert 9 9 9",
        "mov r8 (imm 15)",
        "vmovd 10 r8",
        "vpbroadcast size8 10 (vreg 10)",
        "label 0",
        "lea r8 (at rcx 16)",
        f"cmp r8 (reg {n})",
        "jcc above 1",
    ]
    a, b = ("rsi", "rdi") if kind == ANDNOT else ("rdi", "rsi")
    for j in range(4):
        ops.append(f"vmov {j + 1} (vaddress (indexed {a} rcx size64 {32 * j}))")
        if kind != POP:
            ops.append(
                f"v{OPS[kind][0]} size64 {j + 1} {j + 1} (vaddress (indexed {b} rcx size64 {32 * j}))"
            )
    for r in range(1, 5):
        ops += [
            f"vpsrl size64 {r + 4} {r} 4",
            f"vand size8 {r} {r} (vreg 10)",
            f"vand size8 {r + 4} {r + 4} (vreg 10)",
            f"vpshufb {r} 9 (vreg {r})",
            f"vpshufb {r + 4} 9 (vreg {r + 4})",
            f"vpadd size8 {r} {r} (vreg {r + 4})",
        ]
    ops += [
        "vpadd size8 1 1 (vreg 2)",
        "vpadd size8 3 3 (vreg 4)",
        "vpadd size8 1 1 (vreg 3)",
        "vpsadbw 1 1 (vreg 11)",
        "vpadd size64 0 0 (vreg 1)",
        "mov rcx (reg r8)",
        "jmp 0",
        "label 1",
        "vpermq 1 0 78",
        "vpadd size64 0 0 (vreg 1)",
        "vpermq 1 0 177",
        "vpadd size64 0 0 (vreg 1)",
        "vmovq_out rax 0",
        "label 2",
        f"cmp rcx (reg {n})",
        "jcc above_or_equal 3",
        f"mov r8 (mem (indexed {a} rcx size64 0))",
    ]
    if kind != POP:
        op = "andn r8 r8" if kind == ANDNOT else OPS[kind][0] + " r8"
        ops.append(f"{op} (mem (indexed {b} rcx size64 0))")
    return ops + [
        "popcnt r8 (reg r8)",
        "add rax (reg r8)",
        "inc rcx",
        "jmp 2",
        "label 3",
        "vzeroupper",
        "ret",
    ]


def bridge(kind):
    from pare_wave3_rattle import word_bridge

    return word_bridge("a" if kind == POP else "a b", 8, no_wrap=True)


def bitset_proof(kind):
    single = kind == POP
    args = "a" if single else "a b"
    ptrs = "" if single else "pointer size64 n (λ i. b i % 2 ^ 64) none,"
    end = "" if single else " × (e.general rsi + 8 * n < 2 ^ 64)"
    reg = "rsi" if single else "rdx"
    rp = "" if single else " × (s.general rsi ≡ e.general rsi)"
    src = "" if single else "\n    second : (j : ℕ) → c 1 j ≡ b j % 2 ^ 64"
    keep = "first = p.first;" + ("" if single else " second = p.second;")
    init = "" if single else " second = λ _. refl;"
    order = [0] if single else [1, 0] if kind == ANDNOT else [0, 1]
    item = "(a i % 2 ^ 64)"
    extra = ""
    if not single:
        op = OPS[kind][1]
        extra = (
            f"from Prim.Native.Nat use {op}\nfrom native.Bits use {op}-mod-two-pow\n"
        )
        if kind == ANDNOT:
            extra += "from RattleAssembly.Operands use invert\nfrom Rattle.Bitset use cut_not\n"
            item = f"(bit_and (invert size64 (b i % 2 ^ 64)) {item})"
        else:
            item = f"({op} {item} (b i % 2 ^ 64))"
    sources = "p.first" if single else "p.first, p.second"
    simp = sources
    if not single:
        simp += f", {op}-mod-two-pow"
        if kind == ANDNOT:
            simp += ", cut_not"
    indices = ["i" + " + 4" * j for j in range(4)]
    loads = "\n            ".join(
        f"within {area} ({i}) omega (" for i in indices for area in order
    )
    tail = "".join(f"within {area} i omega (" for area in order)
    lanes = "\n                    ".join(
        [f"(λ j h. simp (lane-joined, {simp}, mod-mod))"] * 4
    )
    return f"""from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
{extra}from RattleAssembly.Calls use Computes, Entry, Passed, pointer, registers_at, saved, scalar, word
from RattleAssembly.Proofs.Lanes use lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, joined, lane, rax, rcx, rdi, {"rdx, " if not single else ""}rsi, size64
from RattleAssembly.Scalar use ones
from RattleAssembly.Vector use total
from Rattle.Bitset use limit, no_wrap, Empty, batch, empty, horizontal, mask, next, reference, stripes, table
from Rattle.Code use code
from native.Bits use bit_xor_self
from native.Nat use mod-mod
from std.List use List, [], ◌∷◌
from std.Option use none, some
from std.Path use ap, refl, ◌∙◌, ◌≡◌

mod _ ({args} : ℕ → ℕ) (n : ℕ) where
  abbrev pub call : List Passed
  call = [ pointer size64 n (λ i. a i % 2 ^ 64) none, {ptrs} scalar (word size64 n) ]

  abbrev item : ℕ → ℕ
  item i = ones 64 {item}

  abbrev pub answer : ℕ
  answer = reference item n

  abbrev pub mathematical : ℕ
  mathematical = total n item

  pub exact : n < 2 ^ 58 → answer ≡ mathematical
  exact = no_wrap item n (λ i. limit 64 {item})

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi){rp}
        × (s.general {reg} ≡ n) × (s.general rcx ≡ i) × i ≤ n
    first : (j : ℕ) → c 0 j ≡ a j % 2 ^ 64{src}

  mod _ (e : Entry) (bounds : (e.general rdi + 8 * n < 2 ^ 64){end} × 8 * n < 2 ^ 63) where
    abbrev this : Job
    this = job code call (some (word size64 answer)) e

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → s.general rax ≡ reference item i → From this 2 s c
    singles zero i s c fuel p acc = absurd (omega p.regs)
    singles (suc left) i s c fuel p acc =
        let regs = p.regs in
        run (λ done.
            let end : i ≡ n = grind_qf in
            run (p.kept, acc ∙ ap (reference item) end, tt),
          λ more.
            let fits : i < n = grind_qf in
            {tail}
              singles left (i + 1) _ _ omega (record {{
                kept = p.kept; regs = omega; {keep} }})
                (rw (next item i, acc, {sources})){")" * (len(order) + 1)}

    finish : (i : ℕ) (s : Registers) (c : Contents) → Progress e i s c
        → stripes (s.vector 0) ≡ reference item i → From this 1 s c
    finish i s c p inv =
        run (singles (suc n) i _ _ omega (record {{
          kept = p.kept; regs = p.regs; {keep} }}) (horizontal _ ∙ inv))

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → stripes (s.vector 0) ≡ reference item i
        → s.vector 9 ≡ table → s.vector 10 ≡ mask → Empty (s.vector 11) → From this 0 s c
    blocks zero i s c fuel p inv t m z = absurd (omega p.regs)
    blocks (suc left) i s c fuel p inv t m z =
        let regs = p.regs in
        run (λ short. finish i _ _ (record {{ kept = p.kept; regs = regs; {keep} }}) inv,
          λ more.
            let room : i + 16 ≤ n = grind_qf in
            {loads}
              blocks left (i + 4 + 4 + 4 + 4) _ _ omega (record {{
                kept = p.kept; regs = omega; {keep} }})
                (rw (t, m) (batch item i (s.vector 0) _ _ _ _ (s.vector 11) inv z
                    {lanes})) t m z{")" * (len(order) * 4 + 1)}

  pub implements : Computes code call (some (word size64 answer))
  unfolding lane joined
  implements = begin omega λ e known.
      let h = known.passes in
      blocks e omega (suc n) 0 _ _ omega (record {{
        kept = refl; regs = omega; first = λ _. refl;{init} }})
        (empty _ λ j h. simp (bit_xor_self) omega) refl refl
        (λ j h. simp (bit_xor_self) omega)
"""


def modules(kind):
    return {
        "Code": shared.code_module(instructions(kind)),
        "Proof": bitset_proof(kind),
        "Bitset": (proof.ROOT / "proof/synthesis/Bitset.antt").read_text(),
    }


def mutations(kind):
    yield "mask", "implements", "mov r8 (imm 15)", "mov r8 (imm 14)"
    yield "high", "blocks", "vpsrl size64 5 1 4", "vpsrl size64 5 1 3"
    yield "lookup", "blocks", "vpshufb 1 9 (vreg 1)", "vpshufb 1 9 (vreg 5)"
    yield "fold", "finish", "vpermq 1 0 78", "vpermq 1 0 177"
    yield "tail", "singles", "popcnt r8 (reg r8)", "tzcnt r8 (reg r8)"
    if kind != POP:
        op = next(s for s in instructions(kind) if "size64 1 1 (vaddress" in s)
        yield (
            "fusion",
            "blocks",
            op,
            op.replace(op.split()[0], "vor" if kind == AND else "vand"),
        )
