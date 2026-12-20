#!/usr/bin/env python3
"""Verify source-first, case-preserving DNA revcomp and byte Hamming distance."""

import pare_fp_ai_rattle as fp
import pare_lut_rattle as lut
import pare_ood_rattle as ood
import z3

import proof

DNA, HAM = KINDS = ("iupac_revcomp_u8", "hamming_u8")
ABI = {
    DNA: "(src: *const u8, dst: *mut u8, len: usize)",
    HAM: "(a: *const u8, b: *const u8, len: usize) -> usize",
}
TABLES = (
    bytes([0, 21, 20, 4, 12, 0, 0, 4, 12, 0, 0, 6, 0, 6, 0, 0]),
    bytes([0, 0, 11, 0, 21, 0, 20, 0, 0, 11, 0, 0, 0, 0, 0, 0]),
    lut.TABLES[2],
)


def prove_delta():
    # Separate scalar spec from the packed constants and AnTT model.
    x = z3.BitVec("x", 8)
    spec = x
    for a, b in zip(b"AGCTYRWSKMDVHBN", b"TCGARYWSMKHBDVN"):
        for case in (0, 32):
            spec = z3.If(x == a + case, b + case, spec)
    out = x
    for tag, table in zip((64, 80), TABLES):
        for j, delta in enumerate(table):
            out = out ^ z3.If((x & 0xDF) == tag + j, z3.BitVecVal(delta, 8), 0)
    fp.shared.prove("case-preserving delta for all 256 bytes", out == spec)


def transform():
    # Share the two high-nibble predicates and lookups. XOR preserves case.
    return lut.dna_lookup() + ["vxor size8 0 0 (vreg 2)"]


def dna_mutations():
    for name, target, edits in lut.dna_mutations(TABLES):
        for old, new in edits.items():
            yield name, target, old, new
    yield "tag", "implements", "mov rcx (imm 208)", "mov rcx (imm 80)"


def hamming_ops():
    ops = [
        "mov rax (imm 0)",
        "mov rcx (imm 0)",
        "label 0",
        "lea r11 (at rcx 128)",
        "cmp r11 (reg rdx)",
        "jcc above 2",
    ]
    for j in range(4):
        ops += [
            f"vmov {j} (vaddress (indexed rdi rcx size8 {32 * j}))",
            f"vpcmpeq size8 {j} {j} (vaddress (indexed rsi rcx size8 {32 * j}))",
        ]
    return ops + [
        *(f"vpmovmsk size8 r{8 + j} {j}" for j in range(4)),
        *(f"popcnt r{j} (reg r{j})" for j in range(8, 12)),
        "add r8 (reg r9)",
        "add r10 (reg r11)",
        "add r8 (reg r10)",
        "add rax (reg r8)",
        "add rcx (imm 128)",
        "jmp 0",
        "label 2",
        "cmp rcx (reg rdx)",
        "jcc above_or_equal 3",
        "movzx size8 r10 (mem (indexed rdi rcx size8 0))",
        "mov r11 (imm 0)",
        "cmp_low size8 r10 (mem (indexed rsi rcx size8 0))",
        "setcc equal r11",
        "add rax (reg r11)",
        "inc rcx",
        "jmp 2",
        "label 3",
        "sub rdx (reg rax)",
        "mov rax (reg rdx)",
        "vzeroupper",
        "ret",
    ]


def hamming_mutations():
    yield "mask", "blocks", "vpmovmsk size8 r9 1", "vpmovmsk size8 r9 0"
    yield "weight", "blocks", "popcnt r8 (reg r8)", "popcnt r8 (reg r9)"
    yield "stride", "blocks", "add rcx (imm 128)", "add rcx (imm 96)"
    yield "tail", "singles", "setcc equal r11", "setcc not_equal r11"
    yield "invert", "singles", "sub rdx (reg rax)", "add rdx (reg rax)"


HAMMING = (
    fp.COMMON
    + """
from RattleAssembly.State use rcx, size8, joined, lane
from RattleAssembly.Vector use mask
from Rattle.Bytes use View, four_masks, partition, sign_mask, tally, tally_bound, tally_start, tally_step, window
from native.Bool use eqb
from std.Bool use Bool, not
from std.Path use sym

mod _ (a b : ℕ → ℕ) (n : ℕ) where
  abbrev pub call : List Passed
  call = [ pointer size8 n (λ i. a i % 256) none,
           pointer size8 n (λ i. b i % 256) none, scalar (word size64 n) ]

  abbrev same : ℕ → Bool
  same i = eqb (a i % 256) (b i % 256)

  abbrev pub answer : ℕ
  answer = tally (λ j. not (same j)) n

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ e.general rsi)
        × (s.general rdx ≡ n) × (s.general rcx ≡ i) × i ≤ n
    count : s.general rax ≡ tally same i
    first : (j : ℕ) → c 0 j ≡ a j % 256
    second : (j : ℕ) → c 1 j ≡ b j % 256

  mod _ (e : Entry) (bounds : (e.general rdi + n < 2 ^ 64)
      × (e.general rsi + n < 2 ^ 64) × n < 2 ^ 63) where
    abbrev this : Job
    this = job code call (some (word size64 answer)) e

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → From this 2 s c
    singles zero i s c fuel p = absurd (omega p.regs)
    singles (suc left) i s c fuel p =
        let regs = p.regs in
        run (λ done.
            let end : i ≡ n = grind_qf in
            let total = rw end at p.count in
            run (p.kept, omega (partition same n), tt),
          λ more.
            let fits : i < n = grind_qf in
            within 0 i omega (within 1 i omega (
              singles left (i + 1) _ _ omega (record {
                kept = p.kept; regs = omega; first = p.first; second = p.second;
                count = rw (p.first i, p.second i, p.count, tally_step same i)
                    (grind_qf (tally_bound same i));
              }))))

    compare : (i : ℕ) (s : Registers) (c : Contents) (k : ℕ)
        → Progress e i s c
        → let u = joined size8 32 λ j. c 0 (k + j) in
          let v = joined size8 32 λ j. c 1 (k + j) in
          View (joined size8 32 λ j. mask size8 (eqb (lane size8 j u) (lane size8 j v))) (window same k)
    compare i s c k p j h = simp (lane-joined, sign_mask, p.first, p.second, mod-mod)

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → From this 0 s c
    blocks zero i s c fuel p = absurd (omega p.regs)
    blocks (suc left) i s c fuel p =
        let regs = p.regs in
        run (λ short. singles (suc n) i _ _ omega (record {
              kept = p.kept; regs = regs; first = p.first; second = p.second; count = p.count }),
          λ more.
            let room : i + 128 ≤ n = grind_qf in
            within 0 i omega (within 1 i omega (
            within 0 (i + 32) omega (within 1 (i + 32) omega (
            within 0 (i + 64) omega (within 1 (i + 64) omega (
            within 0 (i + 96) omega (within 1 (i + 96) omega (
              blocks left (i + 128) _ _ omega (record {
                kept = p.kept; regs = omega; first = p.first; second = p.second;
                count = four_masks same i _ _ _ _ _ omega p.count
                    (compare i s c i p) (compare i s c (i + 32) p)
                    (compare i s c (i + 64) p) (compare i s c (i + 96) p);
              }))))))))))

  pub implements : Computes code call (some (word size64 answer))
  implements = begin omega λ e known.
      let h = known.passes in
      blocks e omega (suc n) 0 _ _ omega (record {
        kept = refl; regs = omega; count = sym (tally_start same); first = λ _. refl; second = λ _. refl })
"""
)


def plan(kind):
    folder = proof.ROOT / "proof/synthesis"

    def modules(*names):
        return {k: (folder / f"{k}.antt").read_text() for k in names}

    if kind == DNA:
        prove_delta()
        mods = modules("Lut", "IupacLut")
        mods["Proof"] = lut.dna_proof(src_first=True, module="IupacLut")
        return (
            lut.dna_ops(TABLES, transform, src_first=True),
            mods,
            lambda code: lut.dna_bridge(code, src_first=True),
            dna_mutations(),
        )
    if kind == HAM:
        mods = modules("Bytes")
        mods["Proof"] = HAMMING
        return (
            hamming_ops(),
            mods,
            lambda _: fp.bridge(fp.U8, result_bits=64),
            hamming_mutations(),
        )
    raise ValueError(kind)


def main():
    from test_pare_iupac_lut_rattle import rust

    upstream, out, kinds = ood.arguments(KINDS)
    for kind in kinds:
        ops, modules, bridge, mutants = plan(kind)
        ood.build(
            upstream,
            out / kind,
            kind,
            ABI[kind],
            ops,
            modules,
            bridge,
            rust(kind),
            mutants,
        )


if __name__ == "__main__":
    main()
