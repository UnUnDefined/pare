"""Generate binary64 SysV maps and their exact per-element Rattle proofs."""

import pare_fp_ai_rattle as fp
import pare_series_rattle as shared

import proof

SAXPY, AFFINE, RELU = KINDS = ("fma_saxpy_f64", "fma_affine_f64", "fma_relu_f64")


def abi(kind):
    return "dst: *mut f64, src: *const f64, len: usize, alpha: f64" + (
        "" if kind == SAXPY else ", bias: f64"
    )


def instructions(kind):
    ops = ["mov rax (imm 0)", "vpbroadcast size64 0 (vreg 0)"]
    if kind != SAXPY:
        ops.append("vpbroadcast size64 1 (vreg 1)")
    if kind == RELU:
        ops.append("vxor size64 6 6 (vreg 6)")
    for label, count in [(0, 4), (1, 1)]:
        ops += [
            f"label {label}",
            f"lea rcx (at rax {4 * count})",
            "cmp rcx (reg rdx)",
            f"jcc above {label + 1}",
        ]
        for j in range(count):
            reg = (8 if kind == SAXPY else 2) + j
            ops.append(f"vmov {reg} (vaddress (indexed rsi rax size64 {32 * j}))")
            if kind == SAXPY:
                ops.append(f"vmov {2 + j} (vaddress (indexed rdi rax size64 {32 * j}))")
        for j in range(count):
            if kind == SAXPY:
                ops.append(f"vfmadd231pd {2 + j} {8 + j} (vreg 0)")
            else:
                ops.append(
                    f"on_floats (fused false false roles132) width64 {2 + j} 1 (vreg 0)"
                )
            if kind == RELU:
                ops.append(f"on_floats greatest width64 {2 + j} {2 + j} (vreg 6)")
        ops += [
            f"vstore (indexed rdi rax size64 {32 * j}) {2 + j}" for j in range(count)
        ]
        ops += ["mov rax (reg rcx)", f"jmp {label}"]
    ops += [
        "label 2",
        "cmp rax (reg rdx)",
        "jcc above_or_equal 3",
        "vmovsd 8 (indexed rsi rax size64 0)",
        "vmovsd 2 (indexed rdi rax size64 0)"
        if kind == SAXPY
        else "vpbroadcast size64 2 (vreg 1)",
        "vfmadd231sd 2 8 (vreg 0)",
    ]
    if kind == RELU:
        ops.append("narrow (on_floats greatest width64 2 2 (vreg 6))")
    return ops + [
        "vstoresd (indexed rdi rax size64 0) 2",
        "inc rax",
        "jmp 2",
        "label 3",
        "vzeroupper",
        "ret",
    ]


def code_module(ops):
    if not any("roles132" in op for op in ops):
        return shared.code_module(ops)
    code = shared.code_module(ops)
    names = ["fused", "roles132"] + (["greatest"] if "greatest" in code else [])
    for name in [*names, "false", "width64"]:
        code = code.replace(", " + name, "")
    return (
        f"from RattleAssembly.Floats use {', '.join(names)}\n"
        "from RattleAssembly.Operands use width64\nfrom std.Bool use false\n" + code
    )


def bridge(kind):
    args = ["alpha"] if kind == SAXPY else ["alpha", "bias"]
    return fp.expand(
        fp.BRIDGE,
        RESULTBITS=64,
        IMPORT="",
        CALLS="",
        STATE=", lane",
        OPTION=", none",
        PARAMS=" " + " ".join(args),
        SIZE=8,
        FLOATS="".join(
            f"\n  {x}_bits : lane size64 0 (e.vector {j}) ≡ {x}"
            for j, x in enumerate(args)
        ),
        ARGS="".join(f"(h.{x}_bits, " for x in args),
        CLOSE=")" * len(args),
        RESULT="none",
    )


VECTOR = """
    @NAME@ : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → From this @LABEL@ s c
    @NAME@ zero i s c fuel p = absurd (omega p.regs)
    @NAME@ (suc left) i s c fuel p =
        let regs = p.regs in
        run (λ short. @NEXT@ (suc left) i _ _ fuel (record {
              kept = p.kept; regs = regs; spread = p.spread; source = p.source;@KEEP@
              filled = p.filled }),
          λ more.
            let fits : i + @N@ ≤ n = grind_qf in
            @LOADS@
              @NAME@ left (@INDEX@) _ _ omega (record {
                kept = p.kept; regs = omega; spread = p.spread; source = p.source;@KEEP@
                filled = @FILLED@;
              }))@END@
"""

PROOF = (
    fp.COMMON.replace("size32, ", "")
    + """
from RattleAssembly.Calls use float
from RattleAssembly.Proofs.Lanes use lane-first, lane-lt
from RattleAssembly.State use lane
from native.Nat use mod-eq_of_lt
from RattleAssembly.Proofs.Filling use IsFilled, fills, unfilled
from Rattle.Float64 use fused64@IMPORT@

mod _ (dst src : ℕ → ℕ) (n alpha@BIAS@ : ℕ) where
  abbrev pub wanted : ℕ → ℕ
  wanted i = @WANTED@

  abbrev pub call : List Passed
  call = [ pointer size64 n dst (some wanted), pointer size64 n src none,
      scalar (word size64 n), scalar (float size64 alpha)@ARG@ ]

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ e.general rsi)
        × (s.general rdx ≡ n) × (s.general rax ≡ i) × i ≤ n
    spread : (k : ℕ) → k < 4 → lane size64 k (s.vector 0) ≡ alpha@EXTRA@
    source : (j : ℕ) → c 1 j ≡ src j
    filled : IsFilled i dst wanted (c 0)

  mod _ (e : Entry) (bounds : (e.general rdi + 8 * n < 2 ^ 64)
      × (e.general rsi + 8 * n < 2 ^ 64) × 8 * n < 2 ^ 63) where
    abbrev this : Job
    this = job code call none e

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → From this 2 s c
    singles zero i s c fuel p = absurd (omega p.regs)
    singles (suc left) i s c fuel p =
        let regs = p.regs in
        @HAVE@run (λ done. run (p.kept, tt, (λ j h. p.filled.below j grind_qf, tt)),
          λ more.
            let fits : i < n = grind_qf in
            let small : 0 < 2 = omega in
            let wide : 0 < 4 = omega in
            within 1 i omega (
            @ADDEND@within 0 i omega (
              singles left (i + 1) _ _ omega (record {
                kept = p.kept; regs = omega; spread = p.spread; source = p.source;@KEEP@
                filled = fills p.filled λ k in_range.
                  let first : i + k ≡ i = omega in
                  rw (lane-first size64 k _ in_range, first)
                    (simp (lane-joined, lane-first size64 0 (src i) omega,
                      p.source, p.spread@SCALAR@, mod-mod));
              }))))@CLOSE@
@VECTORS@
  pub implements : Computes code call none
  implements = begin omega λ e known.
      let h = known.passes in
      let a : lane size64 0 (e.vector 0) ≡ alpha = h.1.1.1.0 in
      blocks e omega (suc n) 0 _ _ omega (record {
        kept = refl; regs = omega; source = λ _. refl; filled = unfilled;
        spread = λ k is_in. lane-joined size64 k 4 _ is_in ∙
          mod-eq_of_lt (lane-lt size64 0 (e.vector 0)) ∙ a;@INIT@
      })
"""
)


def fp_proof(kind):
    bias, relu = kind != SAXPY, kind == RELU
    wanted = "fused64 (src i) alpha " + ("bias" if bias else "(dst i % 2 ^ 64)")
    extra = init = keep = ""
    if bias:
        extra += "\n    bias_in : (k : ℕ) → k < 4 → lane size64 k (s.vector 1) ≡ bias"
        keep += " bias_in = p.bias_in;"
        init += """
        bias_in = λ k is_in. lane-joined size64 k 4 _ is_in ∙
          mod-eq_of_lt (lane-lt size64 0 (e.vector 1)) ∙ h.1.1.1.1.0;"""
    if relu:
        extra += "\n    clear : (k : ℕ) → k < 4 → lane size64 k (s.vector 6) ≡ 0"
        keep += " clear = p.clear;"
        init += "\n        clear = λ k h. simp (lane-joined, bit_xor_self);"

    def vector(label, name, following, count):
        indices = ["i" + " + 4" * j for j in range(count)]
        accesses = [(area, i) for i in indices for area in ([1] if bias else [1, 0])]
        accesses += [(0, i) for i in indices]
        fill = "p.filled"
        for i in indices:
            addend = "p.bias_in" if bias else f"p.filled.above ({i} + k) omega"
            if relu:
                addend += ", p.clear"
            fill = (
                f"fills ({fill})\n                  (λ k h. simp (lane-joined, p.source, "
                f"p.spread, {addend}))"
            )
        return fp.expand(
            VECTOR,
            NAME=name,
            LABEL=label,
            NEXT=following,
            KEEP=keep,
            N=count * 4,
            INDEX="i" + " + 4" * count,
            FILLED=fill,
            LOADS="\n            ".join(
                f"within {a} ({i}) omega (" for a, i in accesses
            ),
            END=")" * len(accesses),
        )

    return fp.expand(
        PROOF,
        BIAS=" bias" if bias else "",
        IMPORT=", positive\nfrom native.Bits use bit_xor_self" if relu else "",
        WANTED=f"positive ({wanted})" if relu else wanted,
        INIT=init,
        KEEP=keep,
        EXTRA=extra,
        ARG=", scalar (float size64 bias)" if bias else "",
        HAVE="let bias_mod : bias % 2 ^ 64 ≡ bias = omega (p.bias_in 0 omega, lane-lt size64 0 (s.vector 1)) in\n        "
        if bias
        else "",
        ADDEND="" if bias else "within 0 i omega (\n            ",
        CLOSE="" if bias else ")",
        SCALAR=(
            (", p.clear" if relu else "") + ", bias_mod, p.bias_in"
            if bias
            else ", lane-first size64 0 (dst i) omega, p.filled.above i omega"
        ),
        VECTORS=vector(1, "cleanup", "singles", 1) + vector(0, "blocks", "cleanup", 4),
    )


def modules(kind):
    return {
        "Code": code_module(instructions(kind)),
        "Proof": fp_proof(kind),
        "Float64": (proof.ROOT / "proof/synthesis/Float64.antt").read_text(),
    }


def mutations(kind):
    yield "stride", "blocks", "lea rcx (at rax 16)", "lea rcx (at rax 15)"
    yield "cleanup", "cleanup", "lea rcx (at rax 4)", "lea rcx (at rax 3)"
    yield "tail", "singles", "vfmadd231sd 2 8 (vreg 0)", "vaddsd 2 8 (vreg 0)"
    if kind == SAXPY:
        yield "fma", "blocks", "vfmadd231pd 5 11 (vreg 0)", "vmulpd 5 11 (vreg 0)"
    else:
        op = "on_floats (fused false false roles132) width64 5 1 (vreg 0)"
        yield "bias", "blocks", op, op.replace("5 1", "5 0")
    if kind == RELU:
        op = "on_floats greatest width64 5 5 (vreg 6)"
        yield "relu", "blocks", op, op.replace("vreg 6", "vreg 0")
