#!/usr/bin/env python3
"""Prove byte-strided full-slice prefix scans, including partial final pixels."""

import pare_ood_rattle as ood
import pare_scan_rattle as scan
from pare_fp_ai_rattle import expand

import proof

KINDS = {f"prefix_add_u8_s{s}": s for s in range(1, 5)}
ABI = "(ptr: *mut u8, len: usize)"


def distances(stride):
    d = stride
    while d < 16:
        yield d
        d *= 2


def mask(stride):
    return bytes(16 - stride + j % stride for j in range(16))


def instructions(stride):
    row = mask(stride)
    ops = ["mov rax (imm 0)", "vmovd 0 rax", "vmovd 1 rax"]
    if stride == 3:
        for j in (0, 1):
            half = int.from_bytes(row[8 * j : 8 * j + 8], "little")
            ops += [f"mov rcx (imm {half})", f"vmovq {4 + j} rcx"]
        ops += ["narrow (vpunpckl size64 4 4 (vreg 5))"]
    else:
        word = int.from_bytes(row[:4], "little")
        ops += [f"mov rcx (imm {word})", "vmovd 4 rcx", "vpbroadcast size32 4 (vreg 4)"]
    ops += [
        "cmp rsi (imm 16)",
        "jcc below 2",
        "label 0",
        "narrow (vmov 2 (vaddress (indexed rdi rax size8 0)))",
    ]
    for d in distances(stride):
        ops += [
            f"narrow (vpalignr {16 - d} 3 2 (vreg 0))",
            "narrow (vpadd size8 2 2 (vreg 3))",
        ]
    return ops + [
        "narrow (vpadd size8 2 2 (vreg 1))",
        "narrow (vpshufb 1 2 (vreg 4))",
        "narrow (vstore (indexed rdi rax size8 0) 2)",
        "add rax (imm 16)",
        "lea rcx (at rax 16)",
        "cmp rsi (reg rcx)",
        "jcc above_or_equal 0",
        "label 2",
        "cmp rax (reg rsi)",
        "jcc above_or_equal 3",
        "mov rcx (imm 0)",
        f"cmp rax (imm {stride})",
        "jcc below 4",
        "mov rdx (reg rax)",
        f"sub rdx (imm {stride})",
        "movzx size8 rcx (mem (indexed rdi rdx size8 0))",
        "label 4",
        "movzx size8 rdx (mem (indexed rdi rax size8 0))",
        "add rcx (reg rdx)",
        "store size8 (indexed rdi rax size8 0) rcx",
        "inc rax",
        "jmp 2",
        "label 3",
        "vzeroupper",
        "ret",
    ]


TEMPLATE = """from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌+◌, ◌-◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use Argument, Implements, passed, unique_slice, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved
from RattleAssembly.Proofs.Filling use
    IsFilled, fills, get_or-tabulated, is_tabulated, length-tabulated, tabulated, unfilled
from RattleAssembly.Proofs.Lanes use lane-first, lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, joined, lane, rax, rcx, rdi, rsi, size8
from Rattle.Code use body, code
from Rattle.PrefixBytes use Carry, advance, at, completed, double, initial, periodic, prefix, prior, start, step
from native.Bool use eq_of_all_below
from native.List use get_or, length
from std.List use List, [], ◌∷◌
from std.Option use none
from std.Path use refl, sym, ◌∙◌, ◌≡◌

abbrev selector : ℕ
selector = @MASK@

indices : (k : ℕ) → k < 16 → at selector k ≡ 16 - @S@ + k % @S@
unfolding lane
indices = eq_of_all_below 16 (at selector) (λ k. 16 - @S@ + k % @S@) refl

mod _ (dst : List ℕ) where
  abbrev input : ℕ → ℕ
  input j = get_or dst j 0

  abbrev pub wanted : ℕ → ℕ
  wanted = prefix @S@ input

  abbrev pub arguments : List Argument
  arguments = [ unique_slice (unsigned size8) dst ]

  abbrev call : List Passed
  call = passed arguments (tabulated (length dst) wanted, tt)

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ length dst)
        × (s.general rax ≡ i) × i ≤ length dst
    filled : IsFilled i input wanted (c 0)

  mod _ (e : Entry) (base : e.general rdi + length dst < 2 ^ 64)
      (short : length dst < 2 ^ 63) where
    abbrev this : Job
    this = job code call none e

    consume : (i : ℕ) (s : Registers) (c : Contents) → i < length dst
        → Progress e i s c → s.general rcx ≡ prior @S@ input i
        → ((t : Registers) (m : Contents) → Progress e (i + 1) t m → From this 2 t m)
        → From this 4 s c
    consume i s c room p value go =
        let regs = p.regs in
        run (within 0 i omega (within 0 i omega (
            go _ _ (record {
              kept = p.kept; regs = omega;
              filled = fills p.filled λ k bound.
                  let first : i + k ≡ i = omega in
                  rw (lane-first size8 k _ bound, first, step @S@ input omega i,
                      p.filled.above i omega, value) omega;
            }))))

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → length dst < i + fuel
        → Progress e i s c → From this 2 s c
    singles zero i s c fuel p = absurd (omega p.regs)
    singles (suc left) i s c fuel p =
        let regs = p.regs in
        run (λ done.
            run (p.kept, tt,
                (λ j bound. p.filled.below j grind_qf ∙ sym (get_or-tabulated _ wanted j bound), tt)),
          λ more.
            let room : i < length dst = grind_qf in
            (λ early.
                consume i _ _ room (record { kept = p.kept; regs = regs; filled = p.filled })
                  grind_qf (λ t m. singles left (i + 1) t m omega),
             λ late.
                let enough : @S@ ≤ i = grind_qf in
                within 0 (i - @S@) omega (
                    consume i _ _ room (record { kept = p.kept; regs = regs; filled = p.filled })
                      (rw (p.filled.below (i - @S@) omega) grind_qf)
                      (λ t m. singles left (i + 1) t m omega))))

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents)
        → length dst < i + fuel → i + 16 ≤ length dst
        → Progress e i s c → s.vector 0 ≡ 0 → s.vector 4 ≡ selector
        → Carry @S@ input i (s.vector 1) → From this 0 s c
    blocks zero i s c fuel room p z m acc = absurd omega
    blocks (suc left) i s c fuel room p z m acc =
        let regs = p.regs in
        let v = joined size8 16 λ k. c 0 (i + k) in
        let out = λ (k : ℕ). wanted (i + k) in
        let a = start @S@ input omega i (s.vector 1) v acc
            (λ k h. rw (lane-joined size8 k 16 _ h, p.filled.above (i + k) omega)) in
        @STAGES@
        let result = completed out (s.vector 1) @WIDTH@ _ omega @LAST@ in
        let next = advance @S@ input omega omega i _ selector indices result in
        run (within 0 i omega (within 0 i omega (
            (λ more. blocks left (i + 16) _ _ omega grind_qf
                (record { kept = p.kept; regs = omega; filled = fills p.filled (rw z result) })
                z m (rw (z, m) next),
             λ done. singles (suc (length dst)) (i + 16) _ _ omega
                (record { kept = p.kept; regs = omega; filled = fills p.filled (rw z result) })))))

  pub implements : Implements body arguments none
      (λ _ left. (i : ℕ) → i < length dst → get_or left.0 i 0 ≡ wanted i)
  unfolding lane joined
  implements = record {
    result = tt;
    left = (tabulated (length dst) wanted, tt);
    is_valid = (tt, ((length-tabulated _ _, λ i h. rw (get_or-tabulated _ wanted i h) omega), tt));
    is_allowed = get_or-tabulated _ wanted;
    is_only = λ _ others valid each.
        let same = is_tabulated _ wanted others.0 valid.1.0.0 each in (refl, λ i. (same i, tt));
    computes = begin omega λ e known.
        let h = known.passes in
        (λ few. singles e omega omega (suc (length dst)) 0 _ _ omega
            (record { kept = refl; regs = omega; filled = unfilled }),
         λ enough. blocks e omega omega (suc (length dst)) 0 _ _ omega grind_qf
            (record { kept = refl; regs = omega; filled = unfilled })
            refl refl (initial @S@ input omega));
  }
"""


def theorem(stride):
    stages = []
    prev = "a"
    for d in distances(stride):
        stages.append(f"""let stage{d} = double out (s.vector 1) {d} _ omega
            (periodic {stride} input i (s.vector 1) {d} acc (λ k lo hi. omega)) {prev} in""")
        prev = f"stage{d}"
    # VPBROADCASTD fills both halves. VPSHUFB consumes only the low half.
    selector = mask(stride) * (1 if stride == 3 else 2)
    return expand(
        TEMPLATE,
        S=stride,
        MASK=int.from_bytes(selector, "little"),
        STAGES="\n        ".join(stages),
        WIDTH=2 * d,
        LAST=prev,
    )


def mutations(s):
    first = int.from_bytes(mask(s)[: 8 if s == 3 else 4], "little")
    yield "phase", "implements", f"mov rcx (imm {first})", f"mov rcx (imm {first ^ 1})"
    yield (
        "distance",
        "blocks",
        f"narrow (vpalignr {16 - s} 3 2 (vreg 0))",
        f"narrow (vpalignr {15 - s} 3 2 (vreg 0))",
    )
    yield (
        "carry",
        "blocks",
        "narrow (vpadd size8 2 2 (vreg 1))",
        "narrow (vpadd size8 2 2 (vreg 0))",
    )
    yield (
        "selector",
        "blocks",
        "narrow (vpshufb 1 2 (vreg 4))",
        "narrow (vpshufb 1 2 (vreg 0))",
    )
    yield "stride", "blocks", "add rax (imm 16)", "add rax (imm 15)"
    yield "predecessor", "singles", f"sub rdx (imm {s})", f"sub rdx (imm {s + 1})"
    yield "tail", "consume", "add rcx (reg rdx)", "sub rcx (reg rdx)"


def plan(kind):
    stride = KINDS[kind]
    mods = {
        "PrefixBytes": (proof.ROOT / "proof/synthesis/PrefixBytes.antt").read_text(),
        "Proof": theorem(stride),
    }
    return (
        instructions(stride),
        mods,
        lambda _: scan.scan_bridge(1),
        mutations(stride),
    )


def main():
    from test_pare_prefix_bytes_rattle import rust

    upstream, out, kinds = ood.arguments(KINDS)
    for kind in kinds:
        ops, modules, bridge, mutants = plan(kind)
        ood.build(
            upstream,
            out / kind,
            kind,
            ABI,
            ops,
            modules,
            bridge,
            rust(KINDS[kind]),
            mutants,
        )


if __name__ == "__main__":
    main()
