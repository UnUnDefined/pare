#!/usr/bin/env python3
"""Build, prove, mutate and benchmark Pare AVX2 dot products and fused f32 maps.

Run python -B tools/pare_fp_ai_rattle.py all in the pinned simd-bridge venv.
Outputs go to fresh per-kernel directories under /var/tmp/pare-wave2/fp_ai.
The AnTT loops follow RattleAssembly.Proofs.Running and Rattle's AddScaled
example (Copyright 2026 Anthropic PBC, SPDX-License-Identifier: Apache-2.0).
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import kernel
import pare_bytes_rattle as checks
import pare_series_rattle as shared
import z3

import proof

ROOT = Path("/var/tmp/pare-wave2/fp_ai")
I16, U8, SAXPY, RELU, U7, U7_I32 = KINDS = (
    "dot_i16_i32",
    "dot_u8_i8_i32",
    "fma_saxpy_f32",
    "fma_relu_f32",
    "dot_u7_i8_vpmaddubsw",
    "dot_u7_i8_i32",
)
RESTRICTED = (U7, U7_I32)
DOTS = (I16, U8, *RESTRICTED)
ABI = {
    U7_I32: "(a: *const u8, b: *const i8, len: usize) -> i32",
    U7: "(a: *const u8, b: *const i8, len: usize) -> i32",
    I16: "(a: *const i16, b: *const i16, len: usize) -> i32",
    U8: "(a: *const u8, b: *const i8, len: usize) -> i32",
    SAXPY: "(dst: *mut f32, src: *const f32, len: usize, alpha: f32)",
    RELU: "(dst: *mut f32, src: *const f32, len: usize, scale: f32, bias: f32)",
}


def instructions(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    if kind in DOTS:
        return dot_ops(kind)
    relu = kind == RELU
    ops = ["mov rax (imm 0)", "vpbroadcast size32 0 (vreg 0)"]
    if relu:
        ops += ["vpbroadcast size32 1 (vreg 1)", "vxor size32 6 6 (vreg 6)"]
    ops += ["label 0", "lea rcx (at rax 32)", "cmp rcx (reg rdx)", "jcc above 1"]
    # Load every source and addend before stores, exposing four independent FMAs.
    for j in range(4):
        ops += [
            f"vmov {(2 if relu else 8) + j} (vaddress (indexed rsi rax size32 {32 * j}))"
        ]
        if not relu:
            ops += [f"vmov {2 + j} (vaddress (indexed rdi rax size32 {32 * j}))"]
    for j in range(4):
        if relu:
            # roles132 consumes the source, leaving the broadcast bias live.
            ops += [
                f"on_floats (fused false false roles132) width32 {2 + j} 1 (vreg 0)",
                f"on_floats greatest width32 {2 + j} {2 + j} (vreg 6)",
            ]
        else:
            ops += [f"vfmadd231ps {2 + j} {8 + j} (vreg 0)"]
    ops += [f"vstore (indexed rdi rax size32 {32 * j}) {2 + j}" for j in range(4)]
    ops += [
        "mov rax (reg rcx)",
        "jmp 0",
        "label 1",
        "cmp rax (reg rdx)",
        "jcc above_or_equal 2",
        "vmovss 8 (indexed rsi rax size32 0)",
        "vpbroadcast size32 2 (vreg 1)"
        if relu
        else "vmovss 2 (indexed rdi rax size32 0)",
        "vfmadd231ss 2 8 (vreg 0)",
    ]
    if relu:
        ops += ["narrow (on_floats greatest width32 2 2 (vreg 6))"]
    return ops + [
        "vstoress (indexed rdi rax size32 0) 2",
        "inc rax",
        "jmp 1",
        "label 2",
        "vzeroupper",
        "ret",
    ]


def code_module(ops):
    code = shared.code_module(ops)
    if "greatest" in code:
        # These names belong to Floats and Operands, outside Notation.
        widths = ["width32", "width64"] if "width64" in code else ["width32"]
        for name in ("false", "fused", "greatest", "roles132", *widths):
            code = code.replace(", " + name, "")
        code = (
            "from RattleAssembly.Floats use fused, greatest, roles132\n"
            f"from RattleAssembly.Operands use {', '.join(widths)}\n"
            "from std.Bool use false\n" + code
        )
    return code


def expand(template, **values):
    return re.sub(r"@([A-Z]+)@", lambda match: str(values[match[1]]), template)


# A direct Calls.Computes contract quantifies over *bits*, including signaling
# NaNs. The SysV pointers are thin and share a single count in rdx. The
# writable pointer's after-function specifies every stored 32-bit word.
COMMON = """from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Calls use Computes, Entry, Passed, pointer, registers_at, saved, scalar, word
from RattleAssembly.Proofs.Lanes use lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, rax, rdi, rdx, rsi, size32, size64
from Rattle.Code use code
from native.Nat use mod-mod
from std.List use List, [], ◌∷◌
from std.Option use none, some
from std.Path use refl, ◌∙◌, ◌≡◌
"""

FP = (
    COMMON
    + """
from RattleAssembly.Calls use float
from RattleAssembly.Proofs.Lanes use lane-first, lane-lt
from RattleAssembly.State use lane
from native.Nat use mod-eq_of_lt
from std.Bool use false
@RELUIMPORT@from RattleAssembly.Floats use fusing
from RattleAssembly.Operands use width32
from RattleAssembly.Proofs.Filling use IsFilled, fills, unfilled

mod _ (dst src : ℕ → ℕ) (n alpha@BIAS@ : ℕ) where
  -- fusing evaluates mul_add binary32 once, using result's ordered NaNs.
  abbrev pub wanted : ℕ → ℕ
  wanted i = @WANTED@

  abbrev pub call : List Passed
  call = [ pointer size32 n dst (some wanted), pointer size32 n src none,
      scalar (word size64 n), scalar (float size32 alpha)@ARG@ ]

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ e.general rsi)
        × (s.general rdx ≡ n) × (s.general rax ≡ i) × i ≤ n
    spread : (k : ℕ) → k < 8 → lane size32 k (s.vector 0) ≡ alpha@EXTRA@
    source : (j : ℕ) → c 1 j ≡ src j
    filled : IsFilled i dst wanted (c 0)

  mod _ (e : Entry) (bounds : (e.general rdi + 4 * n < 2 ^ 64)
      × (e.general rsi + 4 * n < 2 ^ 64) × 4 * n < 2 ^ 63) where
    abbrev this : Job
    this = job code call none e

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → From this 1 s c
    singles zero i s c fuel p = absurd (omega p.regs)
    singles (suc left) i s c fuel p =
        let regs = p.regs in
        @HAVE@run (λ done. run (p.kept, tt, (λ j h. p.filled.below j grind_qf, tt)),
          λ more.
            let fits : i < n = grind_qf in
            let small : 0 < 4 = omega in
            let wide : 0 < 8 = omega in
            within 1 i omega (
            @ADDEND@within 0 i omega (
              singles left (i + 1) _ _ omega (record {
                kept = p.kept; regs = omega; spread = p.spread; source = p.source;@KEEP@
                filled = fills p.filled λ k in_range.
                  let first : i + k ≡ i = omega in
                  rw (lane-first size32 k _ in_range, first)
                    (simp (lane-joined, lane-first size32 0 (src i) omega,
                      p.source, p.spread@SCALAR@, mod-mod));
              }))))@CLOSE@

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → From this 0 s c
    blocks zero i s c fuel p = absurd (omega p.regs)
    blocks (suc left) i s c fuel p =
        let regs = p.regs in
        run (λ short. singles (suc left) i _ _ fuel (record {
              kept = p.kept; regs = regs; spread = p.spread; source = p.source;@KEEP@
              filled = p.filled }),
          λ more.
            let fits : i + 32 ≤ n = grind_qf in
            @LOADS@
              blocks left (i + 8 + 8 + 8 + 8) _ _ omega (record {
                kept = p.kept; regs = omega; spread = p.spread; source = p.source;@KEEP@
                filled = @FILLED@;
              }))@END@

  pub implements : Computes code call none
  implements = begin omega λ e known.
      let h = known.passes in
      let a : lane size32 0 (e.vector 0) ≡ alpha = h.1.1.1.0 in
      blocks e omega (suc n) 0 _ _ omega (record {
        kept = refl; regs = omega; source = λ _. refl; filled = unfilled;
        spread = λ k is_in. lane-joined size32 k 8 _ is_in ∙
          mod-eq_of_lt (lane-lt size32 0 (e.vector 0)) ∙ a;@INIT@
      })
"""
)


def fp_proof(kind):
    relu = kind == RELU
    term = "bias" if relu else "(dst i % 2 ^ 32)"
    fused = f"fusing false false width32 (src i % 2 ^ 32) alpha {term} % 2 ^ 32"
    indices = ["i" + " + 8" * j for j in range(4)]
    accesses = [(area, i) for i in indices for area in ([1] if relu else [1, 0])]
    accesses += [(0, i) for i in indices]
    fill = "p.filled"
    for i in indices:
        addend = "p.clear, p.bias_in" if relu else f"p.filled.above ({i} + k) omega"
        fill = (
            f"fills ({fill})\n                  (λ k h. simp (lane-joined, p.source, "
            f"p.spread, {addend}))"
        )
    return expand(
        FP,
        RELUIMPORT="from native.Bits use bit_xor_self\nfrom RattleAssembly.Floats use greatest, on_floats\n"
        if relu
        else "",
        HAVE="let bias_mod : bias % 2 ^ 32 ≡ bias = omega (p.bias_in 0 omega, lane-lt size32 0 (s.vector 1)) in\n        "
        if relu
        else "",
        BIAS=" bias" if relu else "",
        WANTED=f"on_floats greatest width32 0 ({fused}) 0 % 2 ^ 32" if relu else fused,
        ARG=", scalar (float size32 bias)" if relu else "",
        EXTRA="""
    bias_in : (k : ℕ) → k < 8 → lane size32 k (s.vector 1) ≡ bias
    clear : (k : ℕ) → k < 8 → lane size32 k (s.vector 6) ≡ 0"""
        if relu
        else "",
        INIT="""
        bias_in = λ k is_in. lane-joined size32 k 8 _ is_in ∙
          mod-eq_of_lt (lane-lt size32 0 (e.vector 1)) ∙ h.1.1.1.1.0;
        clear = λ k h. simp (lane-joined, bit_xor_self);"""
        if relu
        else "",
        KEEP=" bias_in = p.bias_in; clear = p.clear;" if relu else "",
        ADDEND="" if relu else "within 0 i omega (\n            ",
        CLOSE="" if relu else ")",
        SCALAR=(
            ", p.clear, bias_mod, p.bias_in"
            if relu
            else ", lane-first size32 0 (dst i) omega, p.filled.above i omega"
        ),
        LOADS="\n            ".join(
            f"within {area} ({i}) omega (" for area, i in accesses
        ),
        FILLED=fill,
        END=")" * len(accesses),
    )


def dot_ops(kind):
    width = 16 if kind == I16 else 8
    ops = ["mov rcx (imm 0)"] + [f"vxor size32 {j} {j} (vreg {j})" for j in range(4)]
    count = 128 if kind in RESTRICTED else 64
    if kind in RESTRICTED:
        ops += ["mov r11 (imm 1)", "vmovd 5 r11", "vpbroadcast size16 5 (vreg 5)"]
    ops += ["label 0", f"lea r8 (at rcx {count})", "cmp r8 (reg rdx)", "jcc above 1"]

    def accumulate(j):
        offset = 32 * j if kind != U8 else 16 * j
        a = f"(vaddress (indexed rdi rcx size{width} {offset}))"
        b = f"(vaddress (indexed rsi rcx size{width} {offset}))"
        if kind == I16:
            chunk = [f"vmov 4 {a}", f"vpmaddwd 4 4 {b}"]
        elif kind in RESTRICTED:
            chunk = [f"vmov 4 {a}", f"vpmaddubsw 4 4 {b}", "vpmaddwd 4 4 (vreg 5)"]
        else:
            chunk = [
                f"vpmovzx size8 4 {a}",
                f"vpmovsx size8 5 {b}",
                "vpmaddwd 4 4 (vreg 5)",
            ]
        return chunk + [f"vpadd size32 {j} {j} (vreg 4)"]

    for j in range(4):
        ops += accumulate(j)
    ops += ["mov rcx (reg r8)", "jmp 0", "label 1"]
    if kind != I16:
        # Up to three 32-byte runs after the 128-byte restricted loop.
        ops += ["lea r8 (at rcx 32)", "cmp r8 (reg rdx)", "jcc above 4"]
        ops += accumulate(0)
        if kind == U8:
            ops += accumulate(1)
        ops += ["mov rcx (reg r8)", "jmp 1", "label 4"]
    ops += [
        "vpadd size32 0 0 (vreg 1)",
        "vpadd size32 2 2 (vreg 3)",
        "vpadd size32 0 0 (vreg 2)",
    ]
    for move in ("vextract 1 0", "narrow (vpshufd 1 0 78)", "narrow (vpshufd 1 0 177)"):
        ops += [move, "narrow (vpadd size32 0 0 (vreg 1))"]
    load = "movsx" if kind == I16 else "movzx"
    return ops + [
        "vmovd_out rax 0",
        "label 2",
        "cmp rcx (reg rdx)",
        "jcc above_or_equal 3",
        f"{load} size{width} r9 (mem (indexed rdi rcx size{width} 0))",
        f"movsx size{width} r10 (mem (indexed rsi rcx size{width} 0))",
        "narrow (imul r9 (reg r10))",
        "narrow (add rax (reg r9))",
        "inc rcx",
        "jmp 2",
        "label 3",
        "vzeroupper",
        "ret",
    ]


DOT = (
    COMMON
    + """
from RattleAssembly.State use rcx, size@W@
from native.Bits use bit_xor_self
from std.Path use ap, sym
@UIMPORT@from Rattle.FloatAI use @BATCH@@EXTRA@, empty, horizontal, next, @PAIR@, prod@W@, reference, start, @TAIL@, total

mod _ (a b : ℕ → ℕ) (n : ℕ) where
  abbrev pub call : List Passed
  call = [ pointer size@W@ n (λ i. a i % @MODULUS@) none,
           pointer size@W@ n (λ i. b i % 2 ^ @W@) none, scalar (word size64 n) ]

  abbrev item : ℕ → ℕ
  item i = prod@W@ (@LEFT@) (b i)

  abbrev pub answer : ℕ
  answer = reference item n

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ e.general rsi)
        × (s.general rdx ≡ n) × (s.general rcx ≡ i) × i ≤ n
    first : (j : ℕ) → c 0 j ≡ a j % @MODULUS@
    second : (j : ℕ) → c 1 j ≡ b j % 2 ^ @W@@ONES@

  mod _ (e : Entry) (bounds : (e.general rdi + @SIZE@ * n < 2 ^ 64)
      × (e.general rsi + @SIZE@ * n < 2 ^ 64) × @SIZE@ * n < 2 ^ 63) where
    abbrev this : Job
    this = job code call (some (word size32 answer)) e

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → s.general rax % 2 ^ 32 ≡ reference item i → From this 2 s c
    singles zero i s c fuel p acc = absurd (omega p.regs)
    singles (suc left) i s c fuel p acc =
        let regs = p.regs in
        run (λ done.
            let end : i ≡ n = grind_qf in
            run (p.kept, acc ∙ ap (reference item) end, tt),
          λ more.
            let fits : i < n = grind_qf in
            within 0 i omega (
            within 1 i omega (
              singles left (i + 1) _ _ omega (record {
                kept = p.kept; regs = omega; first = p.first; second = p.second@KEEP@ })
                (rw (next item i, ← acc, p.first i, p.second i)
                  (@TAIL@ (s.general rax) (a i) (b i))))))

    finish : (i : ℕ) (s : Registers) (c : Contents) → Progress e i s c
        → total (s.vector 0) (s.vector 1) (s.vector 2) (s.vector 3) ≡ reference item i
        → From this @FINISH@ s c
    finish i s c p inv =
        run (singles (suc n) i _ _ omega (record {
          kept = p.kept; regs = p.regs; first = p.first; second = p.second@KEEP@ })
          (horizontal (s.vector 0) (s.vector 1) (s.vector 2) (s.vector 3) ∙ inv))

@CLEANUP@    blocks : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c
        → total (s.vector 0) (s.vector 1) (s.vector 2) (s.vector 3) ≡ reference item i
        → From this 0 s c
    blocks zero i s c fuel p inv = absurd (omega p.regs)
    blocks (suc left) i s c fuel p inv =
        let regs = p.regs in
        run (λ short. @REMAINDER@ (record {
              kept = p.kept; regs = regs; first = p.first; second = p.second@KEEP@ }) inv,
          λ more.
            let room : i + @COUNT@ ≤ n = grind_qf in@READS@
            @LOADS@
              blocks left (i + @COUNT@) _ _ omega (record {
                kept = p.kept; regs = omega; first = p.first; second = p.second@KEEP@ })
                (@BATCH@ item i (s.vector 0) (s.vector 1) (s.vector 2) (s.vector 3) _ _ _ _ inv
                  @LANES@))))))))))

  pub implements : Computes code call (some (word size32 answer))
  implements = begin omega λ e known.
      let h = known.passes in
      blocks e omega (suc n) 0 _ _ omega (record {
        kept = refl; regs = omega; first = λ _. refl; second = λ _. refl@INIT@ })
        (empty _ _ _ _
          @ZERO@ ∙ sym (start item))
"""
)


CLEANUP = """
    cleanup : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c
        → total (s.vector 0) (s.vector 1) (s.vector 2) (s.vector 3) ≡ reference item i
        → From this 1 s c
    cleanup zero i s c fuel p inv = absurd (omega p.regs)
    cleanup (suc left) i s c fuel p inv =
        let regs = p.regs in
        run (λ short. finish i _ _ (record {
              kept = p.kept; regs = regs; first = p.first; second = p.second@KEEP@ }) inv,
          λ more.
            let room : i + 32 ≤ n = grind_qf in@READS@
            @LOADS@
              cleanup left (i + 32) _ _ omega (record {
                kept = p.kept; regs = omega; first = p.first; second = p.second@KEEP@ })
                (@STEP@ item i (s.vector 0) (s.vector 1) (s.vector 2) (s.vector 3) @OUTPUT@ inv
                  @LANES@)@END@)

"""


def dot_proof(kind):
    width = 16 if kind == I16 else 8
    u7 = kind in RESTRICTED
    count = 128 if u7 else 64
    starts = ["i"] + [f"(i + {j * count // 4})" for j in (1, 2, 3)]

    def prove_lane(i):
        if u7:
            return f"""(λ j h. rw (lane-joined size32 j 8 _ h, left_bits, right_bits,
                    quad7 a b (s.vector 5) {i} j h p.ones))"""
        return f"""(λ j h. rw (lane-joined size32 j 8 _ h, pair{width} (c 0) (c 1) {i} j h)
                    (simp (p.first, p.second, mod-mod)))"""

    reads = (
        """
            let left_bits : c 0 ≡ (λ k. a k % 128) = λ t k. p.first k t in
            let right_bits : c 1 ≡ (λ k. b k % 2 ^ 8) = λ t k. p.second k t in"""
        if u7
        else ""
    )

    def proof_steps(parts):
        return {
            "READS": reads,
            "KEEP": "; ones = p.ones" if u7 else "",
            "LOADS": "\n            ".join(
                f"within {area} {i} omega (" for i in parts for area in (0, 1)
            ),
            "LANES": "\n                  ".join(map(prove_lane, parts)),
        }

    cleanup = ""
    if kind != I16:
        parts = starts[: 1 if u7 else 2]
        cleanup = expand(
            CLEANUP,
            STEP="cleanup7" if u7 else "cleanup8",
            OUTPUT="_" if u7 else "_ _",
            END=")" * (2 * len(parts)),
            **proof_steps(parts),
        )
    return expand(
        DOT,
        W=width,
        SIZE=width // 8,
        COUNT=count,
        UIMPORT="from RattleAssembly.State use lane, size16\nfrom RattleAssembly.Proofs.Lanes use lane-first\n"
        if u7
        else "",
        MODULUS="128" if u7 else f"2 ^ {width}",
        LEFT="a i % 128" if u7 else "a i",
        BATCH="batch128" if u7 else "batch",
        EXTRA=", cleanup7" if u7 else ", cleanup8" if cleanup else "",
        PAIR="quad7" if u7 else f"pair{width}",
        TAIL="tail7" if u7 else f"tail{width}",
        ONES="\n    ones : (k : ℕ) → k < 16 → lane size16 k (s.vector 5) ≡ 1"
        if u7
        else "",
        INIT=";\n        ones = λ k h. simp (lane-joined, lane-first size16 0 _ omega) omega"
        if u7
        else "",
        FINISH=4 if cleanup else 1,
        CLEANUP=cleanup,
        REMAINDER="cleanup (suc n) i _ _ omega" if cleanup else "finish i _ _",
        **proof_steps(starts),
        ZERO="\n          ".join(["(λ j h. simp (lane-joined, bit_xor_self))"] * 4),
    )


BRIDGE = (
    """from Prim.Native.Nat use ℕ, ◌%◌, ◌*◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.Code use body, code
from Rattle.Linked use linked_bytes
from Rattle.Proof use call, implements@IMPORT@
from RattleAssembly.Calls use Computes, Entry, Passes@CALLS@
from RattleAssembly.State use rdi, rdx, rsi, rsp, size@RESULTBITS@@STATE@
from RattleAssembly.Encoding use assemble
from std.Bool use false
from std.List use [], ◌∷◌
from std.Option use some@OPTION@
from std.Path use refl, ◌≡◌
"""
    + shared.ENCODING
    + """
-- Thin SysV pointers. IsEntry adds memory contents, separation and width bounds.
pub record Layout (e : Entry) (n@PARAMS@ : ℕ) : Type 0 where
  first_end : e.general rdi + @SIZE@ * n < 2 ^ 64
  second_end : e.general rsi + @SIZE@ * n < 2 ^ 64
  size : @SIZE@ * n < 2 ^ 63
  count : e.general rdx ≡ n@FLOATS@
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : (a b : ℕ → ℕ) (n@PARAMS@ : ℕ)
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) → Layout e n@PARAMS@ → Passes e (call a b n@PARAMS@) 0 0)
    × Computes code (call a b n@PARAMS@) @RESULT@
bridge a b n@PARAMS@ = (encoding,
    (λ e h. ((h.first_end, h.size), ((h.second_end, h.size), (h.count,
        @ARGS@(h.alignment, h.frame, (omega h.stack_end, omega))@CLOSE@)))),
    implements a b n@PARAMS@)
"""
)


def bridge(kind, *, result_bits=32):
    fp = kind in (SAXPY, RELU)
    args = ["alpha", "bias"] if kind == RELU else ["alpha"] if fp else []
    return expand(
        BRIDGE,
        RESULTBITS=result_bits,
        IMPORT="" if fp else ", answer",
        CALLS="" if fp else ", word",
        STATE=", lane" if fp else "",
        OPTION=", none" if fp else "",
        PARAMS="".join(" " + x for x in args),
        SIZE=4 if fp else 2 if kind == I16 else 1,
        FLOATS="".join(
            f"\n  {x}_bits : lane size32 0 (e.vector {j}) ≡ {x}"
            for j, x in enumerate(args)
        ),
        ARGS="".join(f"(h.{x}_bits, " for x in args),
        CLOSE=")" * len(args),
        RESULT="none" if fp else f"(some (word size{result_bits} (answer a b n)))",
    )


def assemble(out):
    normal = subprocess.check_output(
        [checks.BINS / "antt", "nf", "--no-cache", "src/Export.antt", "octets"],
        cwd=out,
        text=True,
    )
    if not re.fullmatch(r"some\((?:[0-9]+∷)+\[\]\)", "".join(normal.split())):
        raise ValueError(f"Rattle assembler refused code: {normal[:120]}")
    return bytes(map(int, re.findall(r"[0-9]+", normal)))


def prove_int(out=None):
    """Discharge the pair laws against a wider mathematical sum, including wrap."""
    results = {}

    def check(name, claim):
        solver = z3.Solver()
        solver.set(timeout=30000)
        solver.add(z3.Not(claim))
        if out is not None:
            (out / f"{name}.smt2").write_text(solver.to_smt2())
        verdict = solver.check()
        if verdict != z3.unsat:
            raise AssertionError(f"{name}: {verdict} {solver.reason_unknown()}")
        results[name] = str(verdict)

    # A and B are packed little-endian dwords. Evaluate vpmaddwd lane-wise
    # in 32 bits and compare to the low bits of a non-overflowing 64-bit dot.
    def extend(x, n):
        return z3.SignExt(n - x.size(), x)

    def low32(x):
        return z3.Extract(31, 0, x)

    def half(v, k):
        return z3.Extract(16 * k + 15, 16 * k, v)

    def madd(a, b):
        return sum(extend(half(a, k), 32) * extend(half(b, k), 32) for k in range(2))

    a, b, acc = z3.BitVecs("a b acc", 32)
    exact = sum(extend(half(a, k), 64) * extend(half(b, k), 64) for k in range(2))
    check("pmaddwd", acc + madd(a, b) == low32(extend(acc, 64) + exact))
    check(
        "madd_ones",
        madd(a, z3.BitVecVal(0x00010001, 32))
        == extend(half(a, 0), 32) + extend(half(a, 1), 32),
    )
    mins = z3.BitVecVal(0x80008000, 32)
    check("double_min", madd(mins, mins) == 0x80000000)

    x, y, s, t = z3.BitVecs("x y s t", 8)
    wide_a = z3.Concat(z3.ZeroExt(8, y), z3.ZeroExt(8, x))
    wide_b = z3.Concat(extend(t, 16), extend(s, 16))
    dot = z3.ZeroExt(56, x) * extend(s, 64) + z3.ZeroExt(56, y) * extend(t, 64)
    check("widen_u8_i8", acc + madd(wide_a, wide_b) == low32(extend(acc, 64) + dot))
    # vpmaddubsw saturates. The smaller domain is safe, the full one is not.
    u, v, p, q = z3.Ints("u v p q")
    pair = u * p + v * q
    allowed = z3.And(
        0 <= u, u <= 127, 0 <= v, v <= 127, -128 <= p, p <= 127, -128 <= q, q <= 127
    )
    sat = z3.If(pair < -32768, -32768, z3.If(pair > 32767, 32767, pair))
    check(
        "u7_safe",
        z3.Implies(allowed, z3.And(pair >= -32512, pair <= 32258, sat == pair)),
    )
    for val, limit in [(127, 32767), (-128, -32768)]:
        check(
            f"u8_saturates_{val}",
            z3.Implies(
                z3.And(u == 255, v == 255, p == val, q == val),
                z3.And(sat == limit, sat != pair),
            ),
        )
    return results


def mutations(kind):
    """Each edit is a valid instruction. Keep Proof.antt and its spec fixed."""
    if kind in DOTS:
        if kind in RESTRICTED:
            yield "instruction", "blocks", "vpmaddubsw 4 4", "vpmaddwd 4 4"
        else:
            yield "instruction", "blocks", "vpmaddwd 4 4", "vpmull size32 4 4"
        yield (
            "width",
            "blocks",
            "vpadd size32 0 0 (vreg 4)",
            "vpadd size16 0 0 (vreg 4)",
        )
        yield (
            "accumulator",
            "blocks",
            "vpadd size32 1 1 (vreg 4)",
            "vpadd size32 1 0 (vreg 4)",
        )
        if kind != I16:
            yield "cleanup-bound", "cleanup", "lea r8 (at rcx 32)", "lea r8 (at rcx 31)"
            yield (
                "cleanup-product",
                "cleanup",
                "vpadd size32 0 0 (vreg 4)",
                "vpsub size32 0 0 (vreg 4)",
            )
        yield "tail", "singles", "add rax (reg r9)", "sub rax (reg r9)"
    elif kind == RELU:
        fma = "on_floats (fused false false roles132) width32 2 1"
        yield "instruction", "blocks", fma, "vmulps 2 1"
        yield "width", "blocks", fma, fma.replace("width32", "width64")
        yield "accumulator", "blocks", fma, fma.replace("2 1", "2 6")
        yield "tail", "singles", "vfmadd231ss 2 8", "vaddss 2 8"
    else:
        yield "instruction", "blocks", "vfmadd231ps 2 8", "vmulps 2 8"
        yield "width", "blocks", "vfmadd231ps 2 8", "vfmadd231pd 2 8"
        yield "accumulator", "blocks", "vfmadd231ps 2 8", "vfmadd231ps 3 8"
        yield "tail", "singles", "vfmadd231ss 2 8", "vaddss 2 8"


def controls(kind, out, found):
    results = {}

    def reject(name, target, changed, module, edit):
        # This harness replays original proof objects with only Code or
        # Linked replaced. For Code mutants it excludes the encoding proof.
        detail = checks.reject(out, name, target, changed, module)
        results[name] = {
            "antt": "rejected",
            "antt-core": "rejected",
            "edit": edit,
            "evidence": detail,
        }

    ops = instructions(kind)
    for name, target, old, new in mutations(kind):
        changed = ops.copy()
        start = ops.index("label 1") if target == "cleanup" else 0
        pos = next(j for j in range(start, len(ops)) if old in ops[j])
        changed[pos] = ops[pos].replace(old, new)
        reject(name, target, code_module(changed), "Code", [ops[pos], changed[pos]])
    damaged = bytearray((out / "bench").read_bytes())
    damaged[found.offset + len(found.code) - 1] ^= 1
    altered = kernel.extract(damaged, ("pare_" + kind).encode(), len(found.code))
    if found.code == altered.code:
        raise AssertionError("mutation missed the ELF symbol")
    reject(
        "elf",
        "encoding",
        shared.linked_module(altered.code),
        "Linked",
        "last byte xor 1",
    )
    return results


def certify(kind, out, expected):
    symbol = "pare_" + kind
    elf = (out / "bench").read_bytes()
    found = kernel.extract(elf, symbol.encode(), len(expected))
    if found.code != expected:
        raise ValueError("ELF differs from Rattle assembly")
    (out / "src/Linked.antt").write_text(shared.linked_module(found.code))
    (out / "src/Bridge.antt").write_text(
        bridge(kind).replace("LINKED_BYTES", ", ".join(map(str, found.code)))
    )
    cache = out / "cache"
    cache.mkdir()
    bins = checks.BINS
    front = checks.checked(out, out / "antt.log", [bins / "antt", "check", "src"])
    for name in (out / "src").glob("*.antt"):
        name = name.stem
        if name == "Lib":
            continue
        if not re.search(
            rf"src/{name}\.antt: [1-9]\d* declaration\(s\) admitted, 0 rejected, 0 with holes",
            front,
        ):
            raise ValueError(f"incomplete {name} AnTT proof")
    core = checks.checked(
        out,
        out / "antt-core.log",
        [
            bins / "antt-core",
            "--kernel",
            "both",
            *shared.CORE_ARGS,
            "--show",
            "Rattle.Bridge.bridge",
            "--hashes",
            cache,
        ],
    )
    statement = re.search(
        r'content hash of the statement of "Rattle.Bridge.bridge": ([0-9a-f]{64})', core
    )
    if not statement or not all(
        s in core for s in ("kernel: new", "kernel: proved", "axioms: none", "\npassed")
    ):
        raise ValueError("missing dual axiom-free bridge verdict")

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    meta = {
        "symbol": symbol,
        "abi": ABI[kind],
        "size": len(found.code),
        "offset": found.offset,
        "symbol_sha256": checks.digest(found.code),
        "elf_sha256": checks.digest(elf),
        "bridge_statement": statement[1],
        "proof_oantt_sha256": digest(cache / "Rattle.Proof.oantt"),
        "bridge_oantt_sha256": digest(cache / "Rattle.Bridge.oantt"),
        "rattle": proof.REV,
        "antt_sha256": digest(bins / "antt"),
        "antt_core_sha256": digest(bins / "antt-core"),
        "axioms": [],
        "native_extensions": shared.EXT.split(","),
        "rustflags": shared.RUST_FLAGS,
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True),
        "z3": z3.get_version_string(),
        "kernels": ["new", "proved"],
    }
    return found, meta


def build_rust(kind, out, code):
    from test_pare_fp_ai_rattle import rust

    symbol = "pare_" + kind
    (
        out / "generated.rs"
    ).write_text(f"""// Linux SysV. Caller must provide AVX2{", FMA" if kind in (SAXPY, RELU) else ""}
// and valid input ranges. A writable output must be disjoint from the input.\n{("// Requires a[i] <= 127 for all i < len." if kind in RESTRICTED else "")}
core::arch::global_asm!(r#"
.text
.p2align 6
.globl {symbol}
.hidden {symbol}
.type {symbol}, @function
{symbol}:
.byte {", ".join(map(str, code))}
.size {symbol}, .-{symbol}
"#);
unsafe extern "C" {{
    pub fn {symbol}{ABI[kind]};
}}
""")
    (out / "main.rs").write_text(rust(kind))
    binaries = [("bench", shared.RUST_FLAGS, [symbol, "native"])]
    if kind in (SAXPY, RELU):
        binaries[0][2].append("unfused")
        binaries.append(
            ("default", ["--edition=2024", "-C", "opt-level=3"], ["native", "unfused"])
        )
    for binary, flags, names in binaries:
        checks.checked(
            out, out / f"{binary}.build.log", ["rustc", *flags, "main.rs", "-o", binary]
        )
        for name in names:
            listing = checks.checked(
                out,
                out / f"{binary}.{name}.asm",
                ["objdump", "-d", "-Mintel", "--disassemble=" + name, binary],
            )
            if f"<{name}>:" not in listing:
                raise ValueError(f"missing {name} disassembly")
        checks.checked(out, out / f"{binary}.relocs", ["objdump", "-R", binary])
        if binary == "default":
            checks.checked(out, out / "default.nm", ["nm", "-n", binary])
            checks.checked(
                out,
                out / "default.fmaf.asm",
                ["objdump", "-d", "-Mintel", "--disassemble=fmaf", binary],
            )


def synthesize(kind, upstream=shared.UPSTREAM, out=None):
    if upstream.resolve() != shared.UPSTREAM.resolve():
        raise ValueError(f"use the pinned checkout {shared.UPSTREAM}")
    ops = instructions(kind)
    out = (out or ROOT / kind).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"expected empty output directory: {out}")
    mods = {"Code": code_module(ops), "Export": shared.EXPORT}
    if kind in DOTS:
        laws = prove_int(out)
        mods["FloatAI"] = (proof.ROOT / "proof/synthesis/FloatAI.antt").read_text()
        mods["Proof"] = dot_proof(kind)
    else:
        laws = {}
        mods["Proof"] = fp_proof(kind)
    shared.project(upstream, out, mods)
    code = assemble(out)
    (out / "code.bin").write_bytes(code)
    build_rust(kind, out, code)
    found, meta = certify(kind, out, code)
    print(kind, len(code), "bytes", meta["bridge_statement"], flush=True)
    meta["integer_laws"] = laws
    meta["source_sha256"] = {
        src.name: checks.digest(src.read_bytes())
        for src in sorted((out / "src").glob("*.antt"))
    }
    if kind in RESTRICTED:
        meta["precondition"] = "a[i] <= 127 for each i < len"
    if kind in (SAXPY, RELU):
        meta["fp_mode"] = "binary32, nearest ties to even, masked exceptions, FTZ=DAZ=0"
    meta["negative"] = controls(kind, out, found)
    run = checks.checked(
        out, out / "bench.log", ["taskset", "-c", "8", "./bench", "--bench"]
    )
    print(
        "\n".join(line for line in run.splitlines() if not line.startswith("sample "))
    )
    if (
        "cpu=8\n" not in run
        or "guarded=1204 " not in run
        or run.count("bytes=") != (5 if kind in (U8, *RESTRICTED) else 3)
    ):
        raise ValueError("incomplete differential or measurement run")
    meta["bench"] = [
        dict(pair.split("=") for pair in line.split())
        for line in run.splitlines()
        if not line.startswith("sample ")
    ]
    (out / "verification.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out, found


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=(*KINDS, "all"))
    parser.add_argument("--out", type=Path, help="empty directory, or parent for all")
    args = parser.parse_args()
    if args.kind == "all":
        for key in KINDS:
            synthesize(key, out=(args.out or ROOT) / key)
    else:
        synthesize(args.kind, out=args.out)
