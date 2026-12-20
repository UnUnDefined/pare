#!/usr/bin/env python3
"""Compile modular polynomial sums and unsigned first-match search to Rattle.

Uses the pinned assembler, ELF extractor, project and proof replay machinery
from pare_series_rattle. All generated files live outside the source tree.
"""

import re
import subprocess
import tempfile
from pathlib import Path

import pare_series_rattle as shared
import z3

KINDS = ("sum_sq", "sum_cube", "split_add_series", "find_first_ge")
INV3 = 0xAAAAAAAB
MASK = (1 << 32) - 1


def verify_poly(kind):
    """Separate word-level parity and carry identities from ring normalization."""
    n, x, a, b = z3.BitVecs("n x a b", 32)
    zero = z3.BitVecVal(0, 32)

    def factors(m):
        return m, z3.LShR(m, 1), (m - 1) | 1

    def closed(m, half, odd):
        t = half * odd
        if kind == "sum_sq":
            return t * (2 * m - 1) * INV3
        if kind == "sum_cube":
            return t * t
        return x + a * t + b * m

    if kind == "sum_sq":
        shared.prove("inverse of 3", 3 * z3.BitVecVal(INV3, 32) == 1)
    if kind == "split_add_series":
        shared.prove("split carry", (x ^ b) + ((x & b) << 1) == x + b)
    base = x if kind == "split_add_series" else zero
    shared.prove(f"{kind} base", closed(*factors(zero)) == base)
    for p in (0, 1):
        q = z3.LShR(n, 1)
        m = 2 * q + p
        here = m, q, m - 1 + p
        after = m + 1, q + p, m + 1 - p
        shared.prove(
            f"{kind} factors parity {p}",
            z3.Implies(
                z3.And(n != MASK, n & 1 == p),
                z3.And(
                    *(u == v for u, v in zip(factors(n) + factors(n + 1), here + after))
                ),
            ),
        )
        term = {"sum_sq": m * m, "sum_cube": m * m * m, "split_add_series": a * m + b}[
            kind
        ]
        shared.prove(
            f"{kind} successor parity {p}", closed(*after) == closed(*here) + term
        )


TRI_CODE = """narrow (mov rax (reg rdi))
narrow (shr rax 1)
lea r8 (at rdi (minus 1))
narrow (or r8 (imm 1))
narrow (imul rax (reg r8))
"""

SUFFIX = {
    "sum_sq": f"""lea rdi (indexed rdi rdi size8 (minus 1))
narrow (imul rax (reg rdi))
narrow (imul_imm rax (reg rax) {INV3})
ret""",
    "sum_cube": """narrow (imul rax (reg rax))
ret""",
    "split_add_series": """narrow (imul rax (reg rdx))
narrow (imul rcx (reg rdi))
narrow (add rax (reg rsi))
narrow (add rax (reg rcx))
ret""",
}

# Use a multiple of 2^32 so subtraction stays exact even at zero. The
# successor and doubling lemmas account for it before reducing modulo 2^32.
TRI_PROOF = """from Prim.Native.Nat use
    suc, zero, ℕ, bit_or, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌/◌, ◌^◌
from native.Bits use bit_and-two-pow-sub-one, bit_or-add-bit_and
from std.Logic use inl, inr, ◌⊎◌
from std.Path use ap, refl, ◌≡◌
from RattleAssembly.Body use Argument, Implements, by_value, passed, unsigned
from RattleAssembly.Calls use Passed
from RattleAssembly.Proofs.Running use begin
from RattleAssembly.State use rdi, size32
from Rattle.Code use body
from native.Nat use mod-mod, mod-add-mod, add-mod-mod, mul-mod-mod, mod-mul-mod
from std.List use List, [], ◌∷◌
from std.Option use some

abbrev tri : ℕ → ℕ
tri n = n / 2 * (n + 2 ^ 32 - 1 + n % 2)

odd_factor : (m n : ℕ) → m % 2 ^ 32 ≡ n
    → bit_or ((m + 0 + (2 ^ 64 - 1)) % 2 ^ 64 % 2 ^ 32) 1 ≡ (n + 2 ^ 32 - 1 + n % 2) % 2 ^ 32
odd_factor m n cut =
    let x = (m + 0 + (2 ^ 64 - 1)) % 2 ^ 64 % 2 ^ 32 in
    omega (bit_and-two-pow-sub-one 1 x, bit_or-add-bit_and x 1)

tri_step : (n : ℕ) → (tri (suc n) ≡ tri n + n) ⊎ (tri (suc n) ≡ tri n + n + 2 ^ 32)
tri_step n =
    let cases : (n % 2 ≡ 0) ⊎ (n % 2 ≡ 1) = omega in
    let q = n / 2 in
    elim cases [
      | inl even ↦
          let lo : n + 2 ^ 32 - 1 + n % 2 ≡ n + 4294967295 = omega in
          let hi : suc n + 2 ^ 32 - 1 + suc n % 2 ≡ n + 4294967297 = omega in
          let same : suc n / 2 ≡ q = omega in
          inl (rw (lo, hi, same) omega)
      | inr odd_case ↦
          let lo : n + 2 ^ 32 - 1 + n % 2 ≡ n + 4294967296 = omega in
          let hi : suc n + 2 ^ 32 - 1 + suc n % 2 ≡ n + 4294967296 = omega in
          let more : suc n / 2 ≡ q + 1 = omega in
          inr (rw (lo, hi, more) omega)
    ]
"""

POWERS = """
twice : (n : ℕ) → 2 * tri n + n ≡ n * n + 2 * (n / 2) * 2 ^ 32
twice n =
    let cases : (n % 2 ≡ 0) ⊎ (n % 2 ≡ 1) = omega in
    elim cases [
      | inl even ↦
          let lo : n + 2 ^ 32 - 1 + n % 2 ≡ n + 4294967295 = omega in
          let h : 2 * (n / 2) ≡ n = omega in
          rw lo (omega (ap (λ m. m * n) h))
      | inr odd ↦
          let lo : n + 2 ^ 32 - 1 + n % 2 ≡ n + 4294967296 = omega in
          let h : 2 * (n / 2) + 1 ≡ n = omega in
          rw lo (omega (ap (λ m. m * n) h))
    ]

abbrev pub arguments : ℕ → List Argument
arguments n = [ by_value (unsigned size32) n ]

abbrev pub call : ℕ → List Passed
call n = passed (arguments n) tt

pub reference : ℕ → ℕ
reference zero = 0
reference (suc n) = (reference n + @TERM@) % 2 ^ 32

abbrev formula : ℕ → ℕ
formula n = @FORMULA@ % 2 ^ 32

closed : (n : ℕ) → reference n ≡ formula n
unfolding reference
closed zero = refl
closed (suc n) =
    @STEP@
    elim (tri_step n) [
      | inl even ↦ rw (closed n, even) omega
      | inr odd ↦ rw (closed n, odd) omega
    ]

pub implements : (n : ℕ) → Implements body (arguments n) (some (unsigned size32))
    (λ y _. y ≡ reference n)
implements n = record {
  result = reference n;
  left = tt;
  is_valid = (omega (closed n), tt);
  is_allowed = refl;
  is_only = λ _ _ _ same. (same, refl);
  computes = begin omega λ e known.
      let h = known.passes in
      let cut : n % 2 ^ 32 ≡ n = omega in
      (refl, rw (h.0, cut, closed n, odd_factor (e.general rdi) n h.0)
        (simp (mod-mod, mul-mod-mod, mod-mul-mod) @MACHINE@), tt);
}
"""

SPLIT_IMPORTS = """from Prim.Native.Nat use bit_xor, bit_and
from native.Bits use bit_xor-add-bit_and
"""
SPLIT = """
abbrev pub arguments : (n x a b : ℕ) → List Argument
arguments n x a b = [ by_value (unsigned size32) n, by_value (unsigned size32) x,
    by_value (unsigned size32) a, by_value (unsigned size32) b ]

abbrev pub call : (n x a b : ℕ) → List Passed
call n x a b = passed (arguments n x a b) tt

abbrev split : ℕ → ℕ → ℕ
split x t = (bit_xor x t + (2 * bit_and x t) % 2 ^ 32) % 2 ^ 32

split_step : (x t : ℕ) → split x t ≡ (x + t) % 2 ^ 32
split_step x t = omega (bit_xor-add-bit_and x t)

pub reference : (n x a b : ℕ) → ℕ
reference zero x a b = x % 2 ^ 32
reference (suc n) x a b = split (reference n x a b) ((a * n + b) % 2 ^ 32)

closed : (n x a b : ℕ)
    → reference n x a b ≡ (x + n * b + tri n * a) % 2 ^ 32
unfolding reference
closed zero x a b = omega
closed (suc n) x a b =
    elim (tri_step n) [
      | inl even ↦ rw (split_step, closed n x a b, even) omega
      | inr odd ↦ rw (split_step, closed n x a b, odd) omega
    ]

pub implements : (n x a b : ℕ)
    → Implements body (arguments n x a b) (some (unsigned size32))
        (λ y _. y ≡ reference n x a b)
implements n x a b = record {
  result = reference n x a b;
  left = tt;
  is_valid = (omega (closed n x a b), tt);
  is_allowed = refl;
  is_only = λ _ _ _ same. (same, refl);
  computes = begin omega λ e known.
      let h = known.passes in
      let cut : n % 2 ^ 32 ≡ n = omega in
      (refl,
        rw (h.0, h.1.0, h.1.1.0, h.1.1.1.0, cut, closed n x a b, odd_factor (e.general rdi) n h.0)
          (simp (mod-mod, mod-add-mod, add-mod-mod, mul-mod-mod, mod-mul-mod) omega),
        tt);
}
"""

POWER_BRIDGE = (
    shared.BRIDGE
    + """from Rattle.Proof use arguments, call, implements, reference
from std.List use [], ◌∷◌
"""
    + shared.ENCODING
    + """
pub record Layout (e : Entry) (n : ℕ) : Type 0 where
  count : e.general rdi % 2 ^ 32 ≡ n
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : (n : ℕ)
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) → Layout e n → Passes e (call n) 0 0)
    × Implements body (arguments n) (some (unsigned size32)) (λ y _. y ≡ reference n)
bridge n = (encoding,
    (λ e h. (h.count, (h.alignment, h.frame, (omega h.stack_end, omega)))),
    implements n)
"""
)


def poly_proof(kind):
    if kind == "split_add_series":
        return SPLIT_IMPORTS + TRI_PROOF + SPLIT, shared.SERIES_BRIDGE.replace(
            "e.general rdi ≡ n", "e.general rdi % 2 ^ 32 ≡ n"
        )
    if kind == "sum_cube":
        term = "n * n * n"
        formula = "tri n * tri n"
        step = "let h = ap (λ t. t * n) (twice n) in"
        machine = "omega"
    else:
        term = "n * n"
        formula = f"tri n * (2 * n + 4294967295) * {INV3}"
        step = "let h = twice n in"
        machine = """(let factor : (e.general rdi + e.general rdi * 1 + (2 ^ 64 - 1)) % 2 ^ 64 % 2 ^ 32
                ≡ (2 * n + 4294967295) % 2 ^ 32 = omega in
            rw (← mod-mul-mod, ← mul-mod-mod (tri n), factor, mul-mod-mod, mod-mul-mod) omega)"""
    return TRI_PROOF + POWERS.replace("@TERM@", term).replace(
        "@FORMULA@", formula
    ).replace("@STEP@", step).replace("@MACHINE@", machine), POWER_BRIDGE


def search_code():
    ops = [
        "mov rax (imm 0)",
        "cmp rsi (imm 32)",
        "jcc below 2",
        "vmovd 7 rdx",
        "vpbroadcast size32 7 (vreg 7)",
        "label 0",
    ]
    for v in range(4):
        ops.append(f"vpminu size32 {v} 7 (vaddress (indexed rdi rax size32 {32 * v}))")
        ops.append(f"vpcmpeq size32 {v} {v} (vreg 7)")
    ops += [
        "label 1",
        "vor size32 4 0 (vreg 1)",
        "vor size32 5 2 (vreg 3)",
        "vor size32 4 4 (vreg 5)",
        "vpmovmsk size8 r8 4",
        "test r8 r8",
        "jcc not_equal 3",
        "add rax (imm 32)",
        "lea r9 (at rax 32)",
        "cmp rsi (reg r9)",
        "jcc above_or_equal 0",
        "label 2",
        "cmp rax (reg rsi)",
        "jcc above_or_equal 5",
        "narrow (mov r8 (mem (indexed rdi rax size32 0)))",
        "narrow (cmp r8 (reg rdx))",
        "jcc above_or_equal 5",
        "inc rax",
        "jmp 2",
        "label 5",
        "vzeroupper",
        "ret",
        "label 3",
    ]
    # The aggregate tells us a match exists, but its lowest bit need
    # not belong to the earliest vector. Resolve in address order.
    for v in range(3):
        ops += [
            f"vpmovmsk size8 r8 {v}",
            "test r8 r8",
            "jcc not_equal 6",
            "add rax (imm 8)",
        ]
    return ops + [
        "vpmovmsk size8 r8 3",
        "label 6",
        "tzcnt r8 (reg r8)",
        "shr r8 2",
        "add rax (reg r8)",
        "vzeroupper",
        "ret",
    ]


MASKS = """from Prim.Native.Nat use bit_and, bit_or, suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌/◌, ◌<◌, ◌≤◌, ◌^◌
from RattleAssembly.Operands use is_negative
from RattleAssembly.Proofs.Bits use trailing_zeros-with_bits, with_bits-cong
from RattleAssembly.Proofs.Lanes use lane-joined, lane-lane
from RattleAssembly.Proofs.Masks use has_bit-with_bits
from RattleAssembly.Scalar use trailing_zeros
from RattleAssembly.State use joined, lane, size32, size8
from RattleAssembly.Vector use mask, with_bits
from native.Bits use bit_and_self
from native.Bool use eqb
from std.Bool use Bool, false, not, true, ◌||◌
from std.Logic use inl, inr, ◌⊎◌
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

abbrev pub View : ℕ → (ℕ → Bool) → Type 0
View v f = (j : ℕ) → j < 8 → lane size32 j v ≡ mask size32 (f j)

abbrev pub either : (ℕ → Bool) → (ℕ → Bool) → ℕ → Bool
either f g j = f j || g j

abbrev pub union : ℕ → ℕ → ℕ
union v w = joined size32 8 λ j. bit_or (lane size32 j v) (lane size32 j w)

or_mask : (a b : Bool)
    → bit_or (mask size32 a) (mask size32 b) % 2 ^ 32 ≡ mask size32 (a || b)
or_mask true true = refl
or_mask true false = refl
or_mask false true = refl
or_mask false false = refl

pub combine : (v w : ℕ) (f g : ℕ → Bool) → View v f → View w g → View (union v w) (either f g)
combine v w f g a b j bound =
    rw (lane-joined size32 j 8 _ bound, a j bound, b j bound, or_mask)

abbrev signs : ℕ → ℕ → Bool
signs v j = is_negative size8 (lane size8 j v)

abbrev pub bits : ℕ → ℕ
bits v = with_bits 32 (signs v)

abbrev pub fired : ℕ → Bool
fired v = not (eqb (bit_and (bits v) (bits v)) 0)

abbrev pub Empty : (ℕ → Bool) → Type 0
Empty f = (j : ℕ) → j < 8 → f j ≡ false

abbrev sign_byte : ℕ → Bool → Bool
sign_byte i b = is_negative size8 (lane size8 i (mask size32 b))

byte : (b : Bool) (i : ℕ) → i < 4 → sign_byte i b ≡ b
unfolding lane
byte true zero h = refl
byte false zero h = refl
byte true (suc zero) h = refl
byte false (suc zero) h = refl
byte true (suc (suc zero)) h = refl
byte false (suc (suc zero)) h = refl
byte true (suc (suc (suc zero))) h = refl
byte false (suc (suc (suc zero))) h = refl
byte b (suc (suc (suc (suc n)))) h = absurd omega

reading : (v : ℕ) (f : ℕ → Bool) → View v f → (j : ℕ) → j < 32 → signs v j ≡ f (j / 4)
reading v f view j bound =
    let split : 4 * (j / 4) + j % 4 ≡ j = omega in
    let eq = lane-lane size8 size32 4 (j % 4) (j / 4) v refl omega in
    let at = rw split at eq in
    rw (← at, view (j / 4) omega, byte _ _ omega)

no_bits : (f : ℕ → Bool) → ((i : ℕ) → i < 32 → f i ≡ false) → with_bits 32 f ≡ 0
unfolding with_bits
no_bits f all = with_bits-cong 32 f (λ _. false) all

pub clear : (v : ℕ) (f : ℕ → Bool) → View v f → fired v ≡ false → Empty f
unfolding with_bits
clear v f view miss j bound =
    let z : bits v ≡ 0 = grind_qf only (miss, bit_and_self (bits v)) in
    let h = has_bit-with_bits 32 (signs v) (4 * j) omega in
    let none = has_bit-with_bits 32 (λ _. false) (4 * j) omega in
    let eq : 4 * j / 4 ≡ j = omega in
    sym (ap f eq) ∙ sym (reading v f view (4 * j) omega) ∙ sym h ∙ rw z none

pub silent : (v : ℕ) (f : ℕ → Bool) → View v f → Empty f → fired v ≡ false
silent v f view empty =
    let z = no_bits (signs v) λ j h. reading v f view j h ∙ empty _ omega in
    rw z

abbrev pub index : ℕ → ℕ
index v = trailing_zeros 64 (bits v) / 4

pub first : (v : ℕ) (f : ℕ → Bool) → View v f → fired v ≡ true
    → (index v < 8) × (f (index v) ≡ true) × ((j : ℕ) → j < index v → f j ≡ false)
first v f view taken =
    let t = trailing_zeros 64 (bits v) in
    let found = trailing_zeros-with_bits 32 32 (signs v) in
    let cases : (t < 32) ⊎ (32 ≤ t) = omega in
    elim cases [
      | inl inside ↦
          (omega, sym (reading v f view t inside) ∙ found.1 inside,
            λ j bound.
              let eq : 4 * j / 4 ≡ j = omega in
              sym (ap f eq) ∙ sym (reading v f view (4 * j) omega) ∙ found.0 (4 * j) omega omega)
      | inr outside ↦
          let z = no_bits (signs v) λ i b. found.0 i omega b in
          let bad = rw z at taken in absurd (grind_qf only bad)
    ]
"""

SEARCH = """from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use Argument, Implements, by_value, passed, shared_slice, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved, word
from RattleAssembly.Proofs.Lanes use lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, lane, r8, rax, rdx, rdi, rsi, size32, size64
from RattleAssembly.Vector use mask
from Rattle.Code use body, code
from Rattle.Masks use Empty, View, bits, clear, combine, either, fired, first, index, silent, union
from native.Bool use eqb, leb, ltb
from native.List use get_or, length
from std.Bool use Bool, cond, false, true
from std.List use List, [], ◌∷◌
from std.Logic use inl, inr, ◌⊎◌
from std.Option use some
from std.Path use refl, ◌≡◌

abbrev pub arguments : List ℕ → ℕ → List Argument
arguments src k = [ shared_slice (unsigned size32) src, by_value (unsigned size32) k ]

abbrev pub call : List ℕ → ℕ → List Passed
call src k = passed (arguments src k) tt

-- The unsigned min-then-equal test, with both lane truncations.
compare : (x k : ℕ) → x < 2 ^ 32 → k < 2 ^ 32
    → mask size32 (eqb (cond (ltb k (x % 2 ^ 32)) k (x % 2 ^ 32) % 2 ^ 32) k)
        % 2 ^ 32 ≡ mask size32 (leb k x)
compare x k a b = grind_qf

mod _ (src : List ℕ) (k : ℕ) where
  abbrev at : ℕ → ℕ
  at j = get_or src j 0

  abbrev Before : ℕ → Type 0
  Before i = (j : ℕ) → j < i → at j < k

  abbrev pub Spec : ℕ → Type 0
  Spec i = (i ≤ length src) × Before i × (i < length src → k ≤ at i)

  record Answer : Type 0 where
    pos : ℕ
    correct : Spec pos

  scan : (fuel i : ℕ) → length src < i + fuel → i ≤ length src → Before i → Answer
  scan zero i enough bound before = absurd omega
  scan (suc n) i enough bound before =
      let cases : (i ≡ length src) ⊎ (i < length src) = omega in
      elim cases [
        | inl end ↦ record { pos = i; correct = (bound, before, λ h. absurd omega) }
        | inr more ↦
            let split : (k ≤ at i) ⊎ (at i < k) = omega in
            elim split [
              | inl present ↦ record { pos = i; correct = (bound, before, λ _. present) }
              | inr absent ↦ scan n (i + 1) omega omega (λ j earlier.
                  let cases : (j < i) ⊎ (j ≡ i) = omega in
                  elim cases [
                    | inl b ↦ before j b
                    | inr e ↦ rw e absent
                  ])
            ]
      ]

  least : (i j : ℕ) → Spec i → Spec j → i ≤ j
  least i j a b =
      let cases : (i ≤ j) ⊎ (j < i) = omega in
      elim cases [
        | inl le ↦ le
        | inr lt ↦ absurd (omega (a.1 j lt, b.2 (omega a.0)))
      ]

  abbrev hits : ℕ → ℕ → Bool
  hits i j = leb k (at (i + j))

  mod _ (r : ℕ) (spec : Spec r) where
    skip : (i : ℕ) → i ≤ r → i + 8 ≤ length src → Empty (hits i) → i + 8 ≤ r
    skip i before room empty =
        let cases : (i + 8 ≤ r) ⊎ (r < i + 8) = omega in
        elim cases [
          | inl ge ↦ ge
          | inr lt ↦
              let e : i + (r - i) ≡ r = omega in
              let absent = empty (r - i) omega in
              absurd (grind_qf only (rw e at absent, spec.2 omega))
        ]

    locate : (i v : ℕ) → i ≤ r → i + 8 ≤ length src → View v (hits i) → fired v ≡ true
        → i + index v ≡ r
    locate i v before room view taken =
        let h = first v (hits i) view taken in
        let bound = h.0 in
        let cases : (i + index v < r) ⊎ (i + index v ≡ r) ⊎ (r < i + index v) = omega in
        elim cases [
          | inl lt ↦ absurd (grind_qf only (h.1, spec.1 _ lt))
          | inr rest ↦ elim rest [
              | inl eq ↦ eq
              | inr gt ↦
                  let e : i + (r - i) ≡ r = omega in
                  let absent = h.2 (r - i) omega in
                  absurd (grind_qf only (rw e at absent, spec.2 omega))
            ]
        ]

    record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
      kept : saved s ≡ saved (registers_at e)
      regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ length src)
          × (s.general rax ≡ i) × (s.general rdx % 2 ^ 32 ≡ k) × i ≤ r
      source : (j : ℕ) → c 0 j ≡ at j

    record Four (s : Registers) (i : ℕ) : Type 0 where
      a : View (s.vector 0) (hits i)
      b : View (s.vector 1) (hits (i + 8))
      c : View (s.vector 2) (hits (i + 16))
      d : View (s.vector 3) (hits (i + 24))

    abbrev combined : Registers → ℕ
    combined s = union (union (s.vector 0) (s.vector 1)) (union (s.vector 2) (s.vector 3))

    abbrev any : ℕ → ℕ → Bool
    any i = either (either (hits i) (hits (i + 8))) (either (hits (i + 16)) (hits (i + 24)))

    all_four : (s : Registers) (i : ℕ) → Four s i → View (combined s) (any i)
    all_four s i h = combine _ _ _ _ (combine _ _ _ _ h.a h.b) (combine _ _ _ _ h.c h.d)

    advance : (s : Registers) (i : ℕ) → Four s i → i ≤ r → i + 32 ≤ length src
        → fired (combined s) ≡ false → i + 32 ≤ r
    advance s i h start room miss =
        let none = clear _ _ (all_four s i h) miss in
        let a = skip i start omega λ j b. grind_qf only (none j b) in
        let b = skip (i + 8) omega omega λ j b. grind_qf only (none j b) in
        let c = skip (i + 16) omega omega λ j b. grind_qf only (none j b) in
        let d = skip (i + 24) omega omega λ j b. grind_qf only (none j b) in
        omega

    mod _ (e : Entry) (base : e.general rdi + 4 * length src < 2 ^ 64)
        (valid : (j : ℕ) → j < length src → at j < 2 ^ 32) (small : k < 2 ^ 32) where
      abbrev this : Job
      this = job code (call src k) (some (word size64 r)) e

      finish : (i v : ℕ) (s : Registers) (c : Contents)
          → saved s ≡ saved (registers_at e) → s.general rax ≡ i → s.general r8 ≡ bits v
          → i ≤ r → i + 8 ≤ length src → View v (hits i) → fired v ≡ true → From this 6 s c
      finish i v s c kept acc m before room view taken =
          let exact = locate i v before room view taken in
          run (kept, rw (acc, m) (omega (spec.0, exact)), tt)

      pinpoint : (i : ℕ) (s : Registers) (c : Contents)
          → Progress e i s c → Four s i → i + 32 ≤ length src
          → fired (combined s) ≡ true → From this 3 s c
      pinpoint i s c p four room hit =
          let regs = p.regs in
          run (λ a. finish i _ _ _ p.kept omega refl omega omega four.a a,
            λ no_a.
              let a = clear _ _ four.a no_a in
              let next = skip i omega omega a in
              (λ b. finish (i + 8) _ _ _ p.kept omega refl omega omega four.b b,
                λ no_b.
                  let b = clear _ _ four.b no_b in
                  let next2 = skip (i + 8) omega omega b in
                  (λ d. finish (i + 16) _ _ _ p.kept omega refl omega omega four.c d,
                    λ no_c.
                      let z = clear _ _ four.c no_c in
                      let next3 = skip (i + 16) omega omega z in
                      let present : fired (s.vector 3) ≡ true =
                        let cases : (fired (s.vector 3) ≡ true) ⊎ (fired (s.vector 3) ≡ false) =
                              grind_qf in
                        elim cases [
                          | inl last ↦ last
                          | inr no_d ↦
                              let d = clear _ _ four.d no_d in
                              let bad = silent _ _ (all_four s i four)
                                (λ j h. grind_qf only (a j h, b j h, z j h, d j h)) in
                              absurd (grind_qf only (hit, bad))
                        ] in
                      finish (i + 24) _ _ _ p.kept omega refl omega omega four.d present)))

      singles : (fuel i : ℕ) (s : Registers) (c : Contents) → length src < i + fuel
          → Progress e i s c → From this 2 s c
      singles zero i s c fuel p = absurd (omega (p.regs, spec.0))
      singles (suc left) i s c fuel p =
          let regs = p.regs in
          let size = spec.0 in
          run (λ done. run (p.kept, grind_qf, tt),
            λ more.
              let room : i < length src = grind_qf in
              let fit = valid i room in
              let src_i = p.source i in
              within 0 i omega (
                (λ taken.
                    let end : i ≡ r =
                      let cases : (i ≡ r) ⊎ (i < r) = omega in
                      elim cases [
                        | inl e ↦ e
                        | inr lt ↦ absurd (grind_qf (spec.1 i lt))
                      ] in
                    run (p.kept, omega, tt),
                  λ miss.
                    let more : i < r =
                      let cases : (i ≡ r) ⊎ (i < r) = omega in
                      elim cases [
                        | inl e ↦ absurd (grind_qf (rw (← e) at (spec.2 (omega))))
                        | inr lt ↦ lt
                      ] in
                    singles left (i + 1) _ _ omega
                      (record { kept = p.kept; regs = omega; source = p.source }))))

      abbrev Splat : Registers → Type 0
      Splat s = (j : ℕ) → j < 8 → lane size32 j (s.vector 7) ≡ k

      check : (i : ℕ) (s : Registers) (c : Contents)
          → Progress e i s c → Four s i → Splat s → i + 32 ≤ length src
          → ((t : Registers) → Progress e (i + 32) t c → Splat t → i + 64 ≤ length src
              → From this 0 t c)
          → From this 1 s c
      check i s c p four key room go =
          let regs = p.regs in
          run (λ hit. pinpoint i _ _ (record { kept = p.kept; regs = regs; source = p.source })
              (record { a = four.a; b = four.b; c = four.c; d = four.d }) room hit,
            λ miss.
              let next = advance s i four omega room miss in
              (λ more. go _ (record { kept = p.kept; regs = omega; source = p.source })
                  key grind_qf,
                λ done. singles (suc (length src)) (i + 32) _ _ omega
                  (record { kept = p.kept; regs = omega; source = p.source })))

      blocks : (fuel i : ℕ) (s : Registers) (c : Contents)
          → length src < i + fuel → i + 32 ≤ length src → Progress e i s c
          → Splat s → From this 0 s c
      blocks zero i s c fuel room p key = absurd omega
      blocks (suc left) i s c fuel room p key =
          let regs = p.regs in
          run (within 0 i omega (
            within 0 (i + 8) omega (
            within 0 (i + 16) omega (
            within 0 (i + 24) omega (
              check i _ _ (record { kept = p.kept; regs = regs; source = p.source })
                (record {
                  a = λ j h. simp (lane-joined, key, p.source) (compare _ _ (valid _ omega) small);
                  b = λ j h. simp (lane-joined, key, p.source) (compare _ _ (valid _ omega) small);
                  c = λ j h. simp (lane-joined, key, p.source) (compare _ _ (valid _ omega) small);
                  d = λ j h. simp (lane-joined, key, p.source) (compare _ _ (valid _ omega) small);
                }) key room
                (λ t next same more. blocks left (i + 32) t c omega omega next same))))))

  pub implements : 4 * length src < 2 ^ 63
      → ((j : ℕ) → j < length src → at j < 2 ^ 32) → k < 2 ^ 32
      → Implements body (arguments src k) (some (unsigned size64)) (λ y _. Spec y)
  unfolding lane
  implements size valid small =
      let ans = scan (suc (length src)) 0 omega omega (λ j h. absurd omega) in
      let spec = ans.correct in
      record {
        result = ans.pos;
        left = tt;
        is_valid = (omega spec.0, tt);
        is_allowed = spec;
        is_only = λ y _ _ h. (omega (least y _ h spec, least _ y spec h), refl);
        computes = begin omega λ e known.
            let h = known.passes in
            let base : e.general rdi + 4 * length src < 2 ^ 64 = omega in
            (λ short. singles ans.pos spec e base valid small (suc (length src)) 0 _ _ omega
                (record { kept = refl; regs = omega; source = λ _. refl }),
              λ long. blocks ans.pos spec e base valid small (suc (length src)) 0 _ _ omega grind_qf
                (record { kept = refl; regs = omega; source = λ _. refl })
                (λ j bound. simp (lane-joined) omega));
      }
"""


SEARCH_BRIDGE = (
    shared.BRIDGE
    + """from Prim.Native.Nat use ◌*◌
from RattleAssembly.State use size64
from Rattle.Proof use arguments, call, implements, Spec
from native.List use get_or, length
from std.List use List, [], ◌∷◌
"""
    + shared.ENCODING
    + """
pub record Layout (e : Entry) (src : List ℕ) (k : ℕ) : Type 0 where
  src_end : e.general rdi + 4 * length src < 2 ^ 64
  count : e.general rsi ≡ length src
  threshold : e.general rdx % 2 ^ 32 ≡ k
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : (src : List ℕ) (k : ℕ)
    → 4 * length src < 2 ^ 63
    → ((j : ℕ) → j < length src → get_or src j 0 < 2 ^ 32)
    → k < 2 ^ 32
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) → Layout e src k → Passes e (call src k) 0 0)
    × Implements body (arguments src k) (some (unsigned size64)) (λ i _. Spec src k i)
bridge src k size valid small = (encoding,
    (λ e h. ((h.src_end, size), (h.count, (h.threshold,
        (h.alignment, h.frame, (omega h.stack_end, omega)))))),
    implements src k size valid small)
"""
)

SEARCH_RS = """#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(src: &[u32], threshold: u32) -> usize {
    src.iter().position(|&x| x >= threshold).unwrap_or(src.len())
}

fn main() {
    let mut seed = 0x378c44;
    let mut count = 0;
    let mut data = vec![0u32; 4112];
    for offset in 0..16 {
        for n in (0..=129).chain([255,256,257,4095,4096]) {
            let src = &mut data[offset..offset+n];
            for x in src.iter_mut() { *x = random(&mut seed); }
            for k in [0,1,0x7fff_ffff,0x8000_0000,u32::MAX,random(&mut seed)] {
                assert_eq!(native(src,k),generated::apply(src,k));
                count += 1;
            }
            // Every first match, including a miss. A later match in a lower
            // lane of a later vector must never win the priority test.
            for k in [1,0x8000_0000,u32::MAX] {
                src.fill(k-1);
                for i in (0..=n).rev() {
                    if i < n { src[i] = k; }
                    assert_eq!(generated::apply(src,k), i,"n={n} offset={offset} k={k}");
                    assert_eq!(native(src,k),i);
                    count += 1;
                    if n > 257 && i+64 <= n { break; }
                }
            }
        }
    }
    println!("differential={count} passed");
    const N: usize = 1 << 20;
    let k = 0x8000_0000;
    let mut src: Vec<u32> = (0..N).map(|_| random(&mut seed) & (k-1)).collect();
    for pct in [1,10,50,100] {
        let pos = if pct == 100 { N } else { N*pct/100-1 };
        if pos < N { src[pos] = k; }
        assert_eq!(native(&src,k),pos);
        assert_eq!(generated::apply(&src,k),pos);
        measure(&format!("pct={pct} index={pos}"), (32,32),
            || native(black_box(&src),black_box(k)),
            || generated::apply(black_box(&src),black_box(k)));
        if pos < N { src[pos] = 0; }
    }
}
"""

POLY_RS = """#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(@PARAMS@) -> u32 {
    let mut acc = @START@;
    for i in 0..n {
        @STEP@
    }
    acc
}

fn oracle(@PARAMS@) -> u32 {
    let n = n as u128;
    let t = n * n.saturating_sub(1) / 2;
    (@ORACLE@) as u32
}

fn main() {
    let mut seed = 0xda5e55;
    let edges = [0u32,1,2,3,1291,65535,65536,65537,0x7fff_ffff,0x8000_0000,
                 0x8000_0001,u32::MAX-1,u32::MAX];
    for i in 0..10000 {
        let n = if i < 5000 { i } else if i < 5013 { edges[i as usize-5000] }
                else { random(&mut seed) };
        @EXTRA@
        let actual = generated::apply(@ARGS@);
        assert_eq!(oracle(@ARGS@),actual,"n={n}");
        if i < 5000 { assert_eq!(native(@ARGS@),actual); }
    }
    println!("differential=5000 wide_oracle=10000 passed");
    for n in [32u32,1024,1048576] {
        let runs = @RUNS@;
        measure(&format!("n={n}"), (runs,200000),
            || native(@BENCH@), || generated::apply(@BENCH@));
    }
}
"""


def polynomial_bench(kind):
    params, args, bench = "n: u32", "n", "black_box(n)"
    extra, start = "", "0u32"
    runs = "200000"
    if kind == "split_add_series":
        params += ", init: u32, slope: u32, offset: u32"
        args += ", init, slope, offset"
        bench += ",black_box(123),black_box(1664525),black_box(1013904223)"
        start = "init"
        extra = "let (init,slope,offset) = (random(&mut seed),random(&mut seed),random(&mut seed));"
        step = """let term = slope.wrapping_mul(i).wrapping_add(offset);
        let x = acc ^ term;
        let c = (acc & term) << 1;
        acc = x.wrapping_add(c);"""
        oracle = "init as u128 + t * slope as u128 + n * offset as u128"
        runs = "(4_000_000/n as usize).max(4)"
    elif kind == "sum_sq":
        step = "acc = acc.wrapping_add(i.wrapping_mul(i));"
        oracle = "t * (2*n).saturating_sub(1) / 3"
    else:
        step = "acc = acc.wrapping_add(i.wrapping_mul(i).wrapping_mul(i));"
        oracle = "t*t"
    rust = (
        POLY_RS.replace("@PARAMS@", params)
        .replace("@ARGS@", args)
        .replace("@BENCH@", bench)
        .replace("@STEP@", step)
        .replace("@START@", start)
        .replace("@EXTRA@", extra)
        .replace("@ORACLE@", oracle)
        .replace("@RUNS@", runs)
    )
    return (params, params, args), shared.MEASURE + rust


def verify_search():
    x, k = z3.BitVecs("x k", 32)
    shared.prove("unsigned ge", (z3.If(z3.ULT(k, x), k, x) == k) == z3.UGE(x, k))
    # A comparison expands to a nibble. The first nonzero nibble must
    # beat every later lane, including lower-numbered lanes in later vectors.
    lanes = [z3.Bool(f"lane{i}") for i in range(32)]
    first = pos = z3.IntVal(32)
    masks = []
    for v in range(4):
        masks.append(
            z3.Concat(
                *[
                    z3.If(lanes[8 * v + j], z3.BitVecVal(15, 4), z3.BitVecVal(0, 4))
                    for j in reversed(range(8))
                ]
            )
        )
    for i in reversed(range(32)):
        first = z3.If(lanes[i], i, first)
    for v in reversed(range(4)):
        t = z3.IntVal(32)
        for j in reversed(range(32)):
            t = z3.If(z3.Extract(j, j, masks[v]) == 1, j, t)
        pos = z3.If(masks[v] != 0, v * 8 + t / 4, pos)
    combined = masks[0] | masks[1] | masks[2] | masks[3]
    shared.prove("first in 32", z3.If(combined == 0, 32, pos) == first)


def build_search(upstream, out):
    """The shared builder fixes the result to u32. Search returns a full usize."""
    verify_search()
    upstream = upstream.resolve()
    out = (
        Path(tempfile.mkdtemp(prefix="pare_search-")) if out is None else out.resolve()
    )
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"expected an empty output directory: {out}")
    print(out)
    modules = {
        "Code": shared.code_module(search_code()),
        "Export": shared.EXPORT,
        "Masks": MASKS,
        "Proof": SEARCH,
    }
    shared.project(upstream, out, modules)
    normal = subprocess.check_output(
        [
            upstream / "antt/target/release/antt",
            "nf",
            "--no-cache",
            "src/Export.antt",
            "octets",
        ],
        cwd=out,
        text=True,
    )
    text = "".join(normal.split())
    if not re.fullmatch(r"some\((?:[0-9]+∷)+\[\]\)", text):
        raise ValueError(f"Rattle assembler returned {text[:120]}")
    code = bytes(map(int, re.findall(r"[0-9]+", text)))
    symbol = "pare_find_first_ge"
    wrapper = shared.wrapper(
        symbol,
        code,
        "src: *const u32, len: usize, threshold: u32",
        "src: &[u32], threshold: u32",
        "src.as_ptr(), src.len(), threshold",
        True,
    )
    wrapper = wrapper.replace("-> u32", "-> usize").replace(
        'detected!("avx2")',
        'detected!("avx2") && std::is_x86_feature_detected!("bmi1")',
    )
    (out / "generated.rs").write_text(wrapper)
    (out / "main.rs").write_text(
        shared.MEASURE.replace("FnMut() -> u32", "FnMut() -> usize") + SEARCH_RS
    )
    subprocess.run(
        ["rustc", *shared.RUST_FLAGS, "main.rs", "-o", "bench"], cwd=out, check=True
    )
    return out, shared.check_linked(out, upstream, symbol, code, SEARCH_BRIDGE)


def synthesize(kind, upstream=shared.UPSTREAM, out=None):
    if kind not in KINDS:
        raise ValueError(kind)
    if kind == "find_first_ge":
        return build_search(upstream, out)
    verify_poly(kind)
    theorem, bridge = poly_proof(kind)
    abi, rust = polynomial_bench(kind)
    return shared.build(
        upstream,
        out,
        "pare_" + kind,
        (TRI_CODE + SUFFIX[kind]).splitlines(),
        {"Proof": theorem},
        bridge,
        abi,
        rust,
    )


if __name__ == "__main__":
    args = shared.cli(KINDS)
    synthesize(args.kind, args.rattle, args.out)
