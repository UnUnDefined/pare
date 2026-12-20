#!/usr/bin/env python3
"""Lower the two v2 u32 models to linked, axiom-free RattleAssembly kernels.

Run python tools/test_pare_scan_rattle.py to also check mutations, differential
cases and native code generation. All generated files go to a fresh directory.
"""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from types import MappingProxyType

import pare_discover_v2 as discover
import pare_ir_v2 as ir
import pare_series_rattle as series
from pare_poly_rattle import POWER_BRIDGE as FIB_BRIDGE

# M = [[a,b],[b,a+b]] in ECX, EDX. (x,y) in EAX, ESI. The common
# square uses three multiplies. Odd counts also apply M to the pair.
# If n's low halfword is zero, begin with M^65536 and the upper half.
FIB_CODE = """narrow (xor rax (reg rax))
lea rsi (at rax 1)
narrow (mov rcx (reg rax))
narrow (mov rdx (reg rsi))
test_imm size16 (reg rdi) 65535
jcc not_equal 0
narrow (shr rdi 16)
narrow (mov rcx (imm 3091400418))
narrow (mov rdx (imm 832827963))
label 0
test_imm size8 (reg rdi) 1
jcc not_equal 2
label 1
lea r8 (indexed rdx rcx size16 0)
narrow (imul r8 (reg rdx))
narrow (imul rcx (reg rcx))
narrow (imul rdx (reg rdx))
narrow (add rcx (reg rdx))
narrow (mov rdx (reg r8))
narrow (shr rdi 1)
narrow (cmp rdi (imm 0))
jcc not_equal 0
ret
label 2
narrow (mov r8 (reg rax))
narrow (imul rax (reg rcx))
narrow (mov r9 (reg rsi))
narrow (imul r9 (reg rdx))
narrow (add rax (reg r9))
narrow (imul r8 (reg rdx))
narrow (imul rsi (reg rcx))
narrow (add rsi (reg r8))
narrow (add rsi (reg r9))
jmp 1"""

FIB_PROOF = """from Prim.Native.Nat use suc, zero, ℕ, bit_and, ◌%◌, ◌*◌, ◌+◌, ◌/◌, ◌<◌, ◌^◌
from Rattle.Code use body, code
from RattleAssembly.Body use Argument, Implements, by_value, passed, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved, word
from RattleAssembly.Proofs.Running use Contents, Job, From, begin, job, run
from RattleAssembly.State use Registers, rax, rdi, rdx, rcx, rsi, size32
from native.Bits use bit_and-two-pow-sub-one, bit_xor-eq-zero_iff
from native.Nat use mod-mod, mod-add-mod, add-mod-mod, mod-mul-mod
from std.List use List, [], ◌∷◌
from std.Option use some
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

abbrev pub arguments : ℕ → List Argument
arguments n = [ by_value (unsigned size32) n ]

abbrev pub call : ℕ → List Passed
call n = passed (arguments n) tt

abbrev pub w : ℕ
w = 2 ^ 32

-- Rust loop with wrapping addition, returning the first register.
pub fib : (n x y : ℕ) → ℕ
fib zero x y = x % w
fib (suc n) x y = fib n y ((x + y) % w)

abbrev pub reference : ℕ → ℕ
reference n = fib n 0 1

fits : (n x y : ℕ) → fib n x y < w
unfolding fib
fits zero x y = omega
fits (suc n) x y = fits n y ((x + y) % w)

abbrev first : (x y a b : ℕ) → ℕ
first x y a b = (x * a + y * b) % w

abbrev second : (x y a b : ℕ) → ℕ
second x y a b = (y * a + x * b + y * b) % w

-- Apply M(a,b) exactly n times by ordinary iteration.
power : (n x y a b : ℕ) → ℕ
power zero x y a b = x % w
power (suc n) x y a b = power n (first x y a b) (second x y a b) a b

source : (n x y : ℕ) → x < w → y < w → power n x y 0 1 ≡ fib n x y
unfolding fib power
source zero x y small_x small_y = refl
source (suc n) x y small_x small_y =
    let fst : first x y 0 1 ≡ y = omega in
    let snd : second x y 0 1 ≡ (x + y) % w = omega in
    rw (fst, snd) (source n _ _ small_y omega)

abbrev aa : (a b : ℕ) → ℕ
aa a b = (a * a + b * b) % w

abbrev bb : (a b : ℕ) → ℕ
bb a b = ((b + a * 2) * b) % w

-- Modular products can be normalized independently inside a dot product.
dot : (x y a b : ℕ) → first (x % w) (y % w) a b ≡ first x y a b
dot x y a b =
    rw (← mod-add-mod (x % w * a) w (y % w * b),
        ← add-mod-mod _ (y % w * b) w, mod-mul-mod, mod-mul-mod,
        mod-add-mod, add-mod-mod)

cross : (x y a b : ℕ) → second (x % w) (y % w) a b ≡ second x y a b
cross x y a b =
    rw (← mod-add-mod (y % w * a + x % w * b) w (y % w * b),
        dot y x a b, ← add-mod-mod _ (y % w * b) w, mod-mul-mod,
        mod-add-mod, add-mod-mod)

sq_first : (x y a b : ℕ)
    → first (first x y a b) (second x y a b) a b ≡ first x y (aa a b) (bb a b)
sq_first x y a b =
    let flip : (u v : ℕ) → first x y u v ≡ first u v x y = λ u v. omega in
    rw (dot, flip, dot) omega

sq_second : (x y a b : ℕ)
    → second (first x y a b) (second x y a b) a b ≡ second x y (aa a b) (bb a b)
sq_second x y a b =
    let flip : (u v : ℕ) → second x y u v ≡ second u v x y = λ u v. omega in
    rw (cross, flip, cross) omega

pairs : (q x y a b : ℕ)
    → power (q + q) x y a b ≡ power q x y (aa a b) (bb a b)
unfolding power
pairs zero x y a b = refl
pairs (suc q) x y a b =
    let twice : suc q + suc q ≡ suc (suc (q + q)) = omega in
    rw (twice, sq_first x y a b, sq_second x y a b) (pairs q _ _ a b)

-- LEA forms b + 2*a modulo 2^64. IMUL takes its low word.
scaled : (a b : ℕ)
    → ((b + a * 2 + 0) % 2 ^ 64 % w * (b % w)) % w ≡ bb (a % w) (b % w)
scaled a b =
    let low : (b + a * 2 + 0) % 2 ^ 64 % w ≡ (b % w + a % w * 2) % w = omega in
    rw (low, mod-mul-mod)

-- Collapse a whole zero halfword. Every coefficient, including both
-- machine immediates, is checked by reduction and the same pairs lemma.
abbrev jump : (k a b : ℕ) → ℕ × ℕ
jump zero a b = (a, b)
jump (suc k) a b = jump k (aa a b) (bb a b)

skip : (k q a b : ℕ)
    → power (q * 2 ^ k) 0 1 a b ≡ power q 0 1 (jump k a b).0 (jump k a b).1
skip zero q a b = let same : q * 2 ^ 0 ≡ q = omega in rw same
skip (suc k) q a b =
    let h : q * 2 ^ suc k ≡ q * 2 ^ k + q * 2 ^ k = omega in
    ap (λ j. power j 0 1 a b) h ∙ pairs (q * 2 ^ k) 0 1 a b ∙ skip k q (aa a b) (bb a b)

mod _ (n : ℕ) (e : Entry) where
  abbrev this : Job
  this = job code (call n) (some (word size32 (reference n))) e

  abbrev state : (s : Registers) (i : ℕ) → ℕ
  state s i = power i (s.general rax % w) (s.general rsi % w)
      (s.general rcx % w) (s.general rdx % w)

  abbrev count : Registers → ℕ
  count s = s.general rdi % w

  abbrev Ready : (fuel : ℕ) → Type 0
  Ready fuel = (s : Registers) (c : Contents)
      → count s < fuel
      → saved s ≡ saved (registers_at e)
      → state s (count s) ≡ reference n
      → From this 0 s c

  square : (fuel : ℕ) → Ready fuel → (s : Registers) (c : Contents)
      → count s < suc fuel
      → saved s ≡ saved (registers_at e)
      → state s (count s / 2 + count s / 2) ≡ reference n
      → From this 1 s c
  unfolding power
  square fuel again s c enough kept inv =
      let q = count s / 2 in
      let small : q % w ≡ q = omega in
      run (λ more.
          let pos : 0 < q % w = grind_qf in
          again _ _ omega kept
            ((simp (mod-mod, mod-add-mod, add-mod-mod)
                (rw (small, scaled (s.general rcx) (s.general rdx))
                  (sym (pairs q (s.general rax % w) (s.general rsi % w)
                    (s.general rcx % w) (s.general rdx % w))))) ∙ inv),
        λ end.
          let empty : q % w ≡ 0 = grind_qf in
          let zero_count : q + q ≡ 0 = omega in
          (kept, (rw (← inv, zero_count) omega), tt))

  loop : (fuel : ℕ) → Ready fuel
  unfolding power
  loop zero s c enough kept inv = absurd omega
  loop (suc fuel) s c enough kept inv =
      let low = s.general rdi % 256 in
      let q = count s / 2 in
      run (λ odd.
          let one : bit_and low 1 ≡ 0 → ⊥ = grind_qf in
          let eq : suc (q + q) ≡ count s = omega (bit_and-two-pow-sub-one 1 low) in
          run (square fuel (loop fuel) _ _ enough kept
             (simp (mod-mod, mod-add-mod, add-mod-mod) (ap (state s) eq ∙ inv))),
        λ even.
          let nil : bit_and low 1 ≡ 0 = grind_qf in
          let eq : q + q ≡ count s = omega (bit_and-two-pow-sub-one 1 low) in
          square fuel (loop fuel) _ _ enough kept (rw eq inv))

pub implements : (n : ℕ)
    → Implements body (arguments n) (some (unsigned size32)) (λ y _. y ≡ reference n)
implements n = record {
  result = reference n;
  left = tt;
  is_valid = (fits n 0 1, tt);
  is_allowed = refl;
  is_only = λ _ _ _ same. (same, refl);
  computes = begin omega λ e known.
      let h = known.passes in
      let r = e.general rax % w in
      let clear = (bit_xor-eq-zero_iff r r).1 refl in
      let start = source n 0 1 omega omega in
      (λ normal. loop n e (suc n) _ _ omega refl (rw (h.0, clear) start),
       λ aligned.
          let low = e.general rdi % 65536 in
          let nil : bit_and low 65535 ≡ 0 = grind_qf in
          let q = n / 65536 in
          let eq : n ≡ q * 65536 = omega (bit_and-two-pow-sub-one 16 low) in
          let cut : q % w ≡ q = omega in
          loop n e (suc n) _ _ omega refl
            (rw (h.0, clear, cut)
              (sym (skip 16 q 0 1) ∙ ap (λ j. power j 0 1 0 1) (sym eq) ∙ start)));
}
"""


def scan_code():
    # YMM0 stays zero. YMM1 holds the running sum in all lanes. YMM2
    # selects lane 7, and the mask in YMM8 selects bytes of the pair sum.
    ops = [
        "mov rax (imm 0)",
        "vmovd 0 rax",
        "vmovd 1 rax",
        "narrow (mov rdx (imm 7))",
        "vmovd 2 rdx",
        "vpbroadcast size32 2 (vreg 2)",
        f"narrow (mov rdx (imm {0x07060504}))",
        "vmovd 8 rdx",
        "vpbroadcast size32 8 (vreg 8)",
        "vpcmpeq size32 9 0 (vreg 0)",
        "vpunpckl size64 8 9 (vreg 8)",
        "cmp rsi (imm 32)",
        "jcc below 1",
        "label 0",
    ]
    for offset in (0, 32, 64, 96):
        addr = f"(indexed rdi rax size32 {offset})"
        ops += [
            f"vmov 5 (vaddress {addr})",
            # Pair scans, then two independent four-word scans.
            "vpsll size64 6 5 32",
            "vpadd size32 5 5 (vreg 6)",
            "vpshufb 6 5 (vreg 8)",
            "vpadd size32 5 5 (vreg 6)",
            # Move the low sum into just the upper half.
            "vpshufd 6 5 255",
            "vinsert 6 0 6",
            "vpadd size32 5 5 (vreg 6)",
            # Broadcast this group's sum BEFORE adding the incoming carry.
            # Only one vpaddd per group lies on the carry dependency chain.
            "vpermd 7 2 (vreg 5)",
            "vpadd size32 5 5 (vreg 1)",
            "vpadd size32 1 1 (vreg 7)",
            f"vstore {addr} 5",
        ]
    return ops + [
        "add rax (imm 32)",
        "lea rcx (at rax 32)",
        "cmp rsi (reg rcx)",
        "jcc above_or_equal 0",
        "label 1",
        "vmovd_out rdx 1",
        "vzeroupper",
        "label 2",
        "cmp rax (reg rsi)",
        "jcc above_or_equal 3",
        "narrow (add rdx (mem (indexed rdi rax size32 0)))",
        "store size32 (indexed rdi rax size32 0) rdx",
        "inc rax",
        "jmp 2",
        "label 3",
        "ret",
    ]


SCAN_PROOF = """from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌/◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use Argument, Implements, passed, unique_slice, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved
from RattleAssembly.Proofs.Filling use
    IsFilled, fills, get_or-tabulated, is_tabulated, length-tabulated, tabulated, unfilled
from RattleAssembly.Proofs.Lanes use
    joined-bytes, joined-cong, joined-lanes, lane-first, lane-lane, lane-joined, lane-lt
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, stored, within
from RattleAssembly.State use Registers, joined, lane, rax, rdi, rdx, rsi, size32, size64, size8
from RattleAssembly.Vector use look_up, in_blocks, picked
from Rattle.Code use body, code
from native.Bool use ltb
from native.List use get_or, length
from native.Nat use mod-mod, add-mod-mod, mod-add-mod
from std.Bool use cond
from std.List use List, [], ◌∷◌
from std.Logic use inl, inr, ◌⊎◌
from std.Option use none
from std.Path use refl, sym, ◌∙◌, ◌≡◌

abbrev at32 : ℕ → ℕ → ℕ
at32 v k = lane size32 k v

-- Low to high bytes of each 128-bit half are ff x 8 and 04 05 06 07 twice.
abbrev mask : ℕ
mask = joined size64 4 λ j. cond (ltb (j % 2) 1) 18446744073709551615 506097522981602564

abbrev pair_shift : ℕ → ℕ
pair_shift v = joined size64 4 λ k. (lane size64 k v * 2 ^ 32) % 2 ^ 64

abbrev pair_sum : ℕ → ℕ
pair_sum v = joined size8 32 (in_blocks look_up v mask)

eight : (P : ℕ → Type 0) → P 0 → P 1 → P 2 → P 3 → P 4 → P 5 → P 6 → P 7
    → (k : ℕ) → k < 8 → P k
eight P p0 p1 p2 p3 p4 p5 p6 p7 k bound =
    let split : (k ≡ 0) ⊎ (k ≡ 1) ⊎ (k ≡ 2) ⊎ (k ≡ 3)
        ⊎ (k ≡ 4) ⊎ (k ≡ 5) ⊎ (k ≡ 6) ⊎ (k ≡ 7) = omega in
    elim split [
      | inl e ↦ rw e p0
      | inr (inl e) ↦ rw e p1
      | inr (inr (inl e)) ↦ rw e p2
      | inr (inr (inr (inl e))) ↦ rw e p3
      | inr (inr (inr (inr (inl e)))) ↦ rw e p4
      | inr (inr (inr (inr (inr (inl e))))) ↦ rw e p5
      | inr (inr (inr (inr (inr (inr (inl e)))))) ↦ rw e p6
      | inr (inr (inr (inr (inr (inr (inr e)))))) ↦ rw e p7
    ]

-- VPSLLQ makes (0,x0,0,x2,...) without a second shuffle.
shift_one : (v k : ℕ) → k < 8 → at32 (pair_shift v) k ≡ cond (ltb (k % 2) 1) 0 (at32 v (k - 1))
unfolding lane
shift_one v = eight _
    (rw (← lane-lane size32 size64 2 0 0 _ refl omega,
         lane-joined size64 0 4 _ omega) omega)
    (rw (← lane-lane size32 size64 2 1 0 _ refl omega,
         lane-joined size64 0 4 _ omega) omega)
    (rw (← lane-lane size32 size64 2 0 1 _ refl omega,
         lane-joined size64 1 4 _ omega) omega)
    (rw (← lane-lane size32 size64 2 1 1 _ refl omega,
         lane-joined size64 1 4 _ omega) omega)
    (rw (← lane-lane size32 size64 2 0 2 _ refl omega,
         lane-joined size64 2 4 _ omega) omega)
    (rw (← lane-lane size32 size64 2 1 2 _ refl omega,
         lane-joined size64 2 4 _ omega) omega)
    (rw (← lane-lane size32 size64 2 0 3 _ refl omega,
         lane-joined size64 3 4 _ omega) omega)
    (rw (← lane-lane size32 size64 2 1 3 _ refl omega,
         lane-joined size64 3 4 _ omega) omega)

-- VPSHUFB distributes the low pair sum to both words of the next pair.
abbrev pairs : ℕ → ℕ → ℕ
pairs v k = cond (ltb (k % 4) 2) 0 (at32 v (k / 4 * 4 + 1))

shift_two : (v : ℕ) → pair_sum v ≡ joined size32 8 (pairs v)
unfolding lane joined
shift_two v = rw (joined-bytes size32 8 (in_blocks look_up v mask))
    (joined-cong size32 8 (λ i. joined size8 4 λ k. in_blocks look_up v mask (4 * i + k)) (pairs v)
        (eight _ refl refl (joined-lanes size8 4 4 v) (joined-lanes size8 4 4 v)
            refl refl (joined-lanes size8 20 4 v) (joined-lanes size8 20 4 v)))

abbrev plus : ℕ → ℕ → ℕ
plus a b = joined size32 8 λ k. at32 a k + at32 b k

abbrev halves : ℕ → ℕ
halves v = let p = plus v (pair_shift v) in plus p (pair_sum p)

abbrev crossing : ℕ → ℕ
crossing v =
    0 % 2 ^ 128 + 2 ^ 128 * ((joined size32 8 λ k. at32 v (picked 255 k)) % 2 ^ 128)

abbrev scan : ℕ → ℕ
scan v = plus (halves v) (crossing (halves v))

abbrev perm : ℕ → ℕ → ℕ
perm idx v = joined size32 8 λ k. at32 v (at32 idx k % 8)

upper : (v k : ℕ) → k < 4
    → at32 (0 % 2 ^ 128 + 2 ^ 128 * (v % 2 ^ 128)) (4 + k) ≡ at32 v k
unfolding lane
upper v = λ k bound.
    let cases : (k ≡ 0) ⊎ (k ≡ 1) ⊎ (k ≡ 2) ⊎ (k ≡ 3) = omega in
    elim cases [
      | inl e ↦ rw e omega
      | inr (inl e) ↦ rw e omega
      | inr (inr (inl e)) ↦ rw e omega
      | inr (inr (inr e)) ↦ rw e omega
    ]

cross : (v k : ℕ) → k < 8 → at32 (crossing v) k ≡ cond (ltb k 4) 0 (at32 v 3)
unfolding lane
cross v = eight _ omega omega omega omega
    (rw (upper _ 0 omega, lane-joined size32 0 8 _ omega) omega)
    (rw (upper _ 1 omega, lane-joined size32 1 8 _ omega) omega)
    (rw (upper _ 2 omega, lane-joined size32 2 8 _ omega) omega)
    (rw (upper _ 3 omega, lane-joined size32 3 8 _ omega) omega)

-- The reference wraps at every addition, independent of the vector grouping.
pub prefix : (ℕ → ℕ) → ℕ → ℕ → ℕ
prefix f x zero = x
prefix f x (suc n) = (prefix f x n + f n) % 2 ^ 32

step : (f : ℕ → ℕ) (x n : ℕ)
    → prefix f x (n + 1) ≡ (prefix f x n + f n) % 2 ^ 32
unfolding prefix
step f x n = let next : n + 1 ≡ suc n = omega in rw next

lane_step : (v k : ℕ) → k < 8 → at32 (scan v) k ≡ prefix (at32 v) 0 (suc k)
unfolding prefix
lane_step v =
    let b0 : 0 < 8 = omega in
    let b1 : 1 < 8 = omega in
    let b2 : 2 < 8 = omega in
    let b3 : 3 < 8 = omega in
    let b4 : 4 < 8 = omega in
    let b5 : 5 < 8 = omega in
    let b6 : 6 < 8 = omega in
    let b7 : 7 < 8 = omega in
    eight _
      (simp (shift_one, shift_two, lane-joined, cross, add-mod-mod, mod-add-mod) omega)
      (simp (shift_one, shift_two, lane-joined, cross, add-mod-mod, mod-add-mod) omega)
      (simp (shift_one, shift_two, lane-joined, cross, mod-mod, add-mod-mod, mod-add-mod) omega)
      (simp (shift_one, shift_two, lane-joined, cross, mod-mod, add-mod-mod, mod-add-mod) omega)
      (simp (shift_one, shift_two, lane-joined, cross, mod-mod, add-mod-mod, mod-add-mod) omega)
      (simp (shift_one, shift_two, lane-joined, cross, mod-mod, add-mod-mod, mod-add-mod) omega)
      (simp (shift_one, shift_two, lane-joined, cross, mod-mod, add-mod-mod, mod-add-mod) omega)
      (simp (shift_one, shift_two, lane-joined, cross, mod-mod, add-mod-mod, mod-add-mod) omega)

small : (f : ℕ → ℕ) (n : ℕ) → prefix f 0 n < 2 ^ 32
unfolding prefix
small f zero = omega
small f (suc n) = omega

mod _ (dst : List ℕ) where
  abbrev input : ℕ → ℕ
  input j = get_or dst j 0

  abbrev total : ℕ → ℕ
  total = prefix input 0

  abbrev pub wanted : ℕ → ℕ
  wanted i = total (i + 1)

  -- The untouched suffix supplies the next eight original words.
  mod _ (i v : ℕ) (load : (k : ℕ) → k < 8 → at32 v k ≡ input (i + k) % 2 ^ 32) where
    advance : (k : ℕ) → k ≤ 8
        → (total i + prefix (at32 v) 0 k) % 2 ^ 32 ≡ total (i + k)
    unfolding prefix
    advance zero bound =
        let start : i + 0 ≡ i = omega in
        rw start (omega (small input i))
    advance (suc k) bound =
        let next : i + suc k ≡ (i + k) + 1 = omega in
        rw (next, step input 0 (i + k), ← advance k omega, load k omega)
          (simp (add-mod-mod, mod-add-mod) omega)

    stores : (carry : ℕ) → ((k : ℕ) → k < 8 → at32 carry k ≡ total i)
        → (k : ℕ) → k < 8 → at32 (plus (scan v) carry) k ≡ wanted (i + k)
    stores carry all k bound =
        let end : i + k + 1 ≡ i + suc k = omega in
        rw (lane-joined size32 k 8 _ bound, all k bound, lane_step v k bound, end,
            ← advance (suc k) bound) omega

    carried : (carry idx : ℕ)
        → ((k : ℕ) → k < 8 → at32 carry k ≡ total i)
        → ((k : ℕ) → k < 8 → at32 idx k ≡ 7)
        → (k : ℕ) → k < 8 → at32 (plus carry (perm idx (scan v))) k ≡ total (i + 8)
    carried carry idx all last k bound =
        rw (lane-joined size32 k 8 _ bound, all k bound, lane-joined size32 k 8 _ bound,
            last k bound, lane_step v 7 omega, ← advance 8 omega) omega

  -- A group of eight transforms the live accumulator and filled prefix.
  record Part (i carry : ℕ) (mem : ℕ → ℕ) : Type 0 where
    acc : (k : ℕ) → k < 8 → at32 carry k ≡ total i
    filled : IsFilled i input wanted mem

  part : (i carry idx : ℕ) (mem : ℕ → ℕ)
      → ((k : ℕ) → k < 8 → at32 idx k ≡ 7)
      → Part i carry mem
      → let v = joined size32 8 λ k. mem (i + k) in
        Part (i + 8) (plus carry (perm idx (scan v)))
            (stored size32 i 8 (plus (scan v) carry) mem)
  part i carry idx mem last p =
      let v = joined size32 8 λ k. mem (i + k) in
      let load : (k : ℕ) → k < 8 → at32 v k ≡ input (i + k) % 2 ^ 32 =
          λ k bound. rw (lane-joined size32 k 8 _ bound, p.filled.above (i + k) omega) in
      record {
        acc = carried i v load carry idx p.acc last;
        filled = fills p.filled (stores i v load carry p.acc);
      }

  abbrev pub arguments : List Argument
  arguments = [ unique_slice (unsigned size32) dst ]

  abbrev call : List Passed
  call = passed arguments (tabulated (length dst) wanted, tt)

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ length dst)
        × (s.general rax ≡ i) × i ≤ length dst
    filled : IsFilled i input wanted (c 0)

  mod _ (e : Entry) (base : e.general rdi + 4 * length dst < 2 ^ 64) where
    abbrev this : Job
    this = job code call none e

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → length dst < i + fuel
        → Progress e i s c → s.general rdx % 2 ^ 32 ≡ total i → From this 2 s c
    singles zero i s c fuel p acc = absurd (omega p.regs)
    singles (suc left) i s c fuel p acc =
        let regs = p.regs in
        run (λ done.
            run (p.kept, tt,
                (λ j bound. p.filled.below j grind_qf ∙ sym (get_or-tabulated _ wanted j bound), tt)),
          λ more.
            let room : i < length dst = grind_qf in
            within 0 i omega (
              within 0 i omega (
                singles left (i + 1) _ _ omega (record {
                  kept = p.kept;
                  regs = omega;
                  filled = fills p.filled λ k bound.
                      let first : i + k ≡ i = omega in
                      rw (lane-first size32 k _ bound, first, step input 0 i,
                          p.filled.above i omega, ← acc) omega;
                })
                (rw (step input 0 i, p.filled.above i omega, ← acc) omega))))

    finish : (i : ℕ) (s : Registers) (c : Contents)
        → Progress e i s c → at32 (s.vector 1) 0 ≡ total i → From this 1 s c
    finish i s c p acc =
        run (singles (suc (length dst)) i _ _ omega
            (record { kept = p.kept; regs = p.regs; filled = p.filled })
            (rw (← acc) (omega (lane-lt size32 0 (s.vector 1)))))

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents)
        → length dst < i + fuel → i + 32 ≤ length dst
        → Progress e i s c → s.vector 0 ≡ 0 → s.vector 8 ≡ mask
        → ((k : ℕ) → k < 8 → at32 (s.vector 2) k ≡ 7)
        → ((k : ℕ) → k < 8 → at32 (s.vector 1) k ≡ total i)
        → From this 0 s c
    blocks zero i s c fuel room p z m last acc = absurd omega
    blocks (suc left) i s c fuel room p z m last acc =
        let regs = p.regs in
        let a = part i (s.vector 1) (s.vector 2) (c 0) last
            (record { acc = acc; filled = p.filled }) in
        let b = part (i + 8) _ (s.vector 2) _ last a in
        let d = part (i + 8 + 8) _ (s.vector 2) _ last b in
        let result = part (i + 8 + 8 + 8) _ (s.vector 2) _ last d in
        run (within 0 i omega (within 0 i omega (
          within 0 (i + 8) omega (within 0 (i + 8) omega (
          within 0 (i + 8 + 8) omega (within 0 (i + 8 + 8) omega (
          within 0 (i + 8 + 8 + 8) omega (within 0 (i + 8 + 8 + 8) omega (
            (λ more.
                blocks left (i + 8 + 8 + 8 + 8) _ _ omega grind_qf
                    (record { kept = p.kept; regs = omega;
                        filled = rw (z, m) result.filled })
                    z m last (rw (z, m) result.acc),
             λ done.
                finish (i + 8 + 8 + 8 + 8) _ _
                    (record { kept = p.kept; regs = omega;
                        filled = rw (z, m) result.filled })
                    (rw (z, m) (result.acc 0 omega))))))))))))

  pub implements : Implements body arguments none
      (λ _ left. (i : ℕ) → i < length dst → get_or left.0 i 0 ≡ wanted i)
  unfolding prefix lane joined
  implements = record {
    result = tt;
    left = (tabulated (length dst) wanted, tt);
    is_valid = (tt, ((length-tabulated _ _, λ i bound.
        rw (get_or-tabulated _ wanted i bound) (small input (i + 1))), tt));
    is_allowed = get_or-tabulated _ wanted;
    is_only = λ _ others valid each.
        let same = is_tabulated _ wanted others.0 valid.1.0.0 each in (refl, λ i. (same i, tt));
    computes = begin omega λ e known.
        let h = known.passes in
        (λ short.
            finish e omega 0 _ _ (record { kept = refl; regs = omega; filled = unfilled }) refl,
         λ enough.
            blocks e omega (suc (length dst)) 0 _ _ omega grind_qf
                (record { kept = refl; regs = omega; filled = unfilled })
                refl refl (λ k bound. rw (lane-joined size32 k 8 _ bound))
                (λ k bound. omega));
  }
"""

SCAN_BRIDGE_TEMPLATE = series.BRIDGE + """from Prim.Native.Nat use ◌*◌
from Rattle.Proof use arguments, implements, wanted
from RattleAssembly.Body use passed
from native.List use get_or, length
from std.List use List, [], ◌∷◌
from std.Option use none

pub encoding : assemble false body.code ≡ some linked_bytes
encoding = refl

pub record Layout (e : Entry) (dst : List ℕ) : Type 0 where
  dst_end : e.general rdi + @SIZE@ * length dst < 2 ^ 64
  dst_size : @SIZE@ * length dst < 2 ^ 63
  count : e.general rsi ≡ length dst
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : (dst : List ℕ)
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) (after : List ℕ) → Layout e dst
        → Passes e (passed (arguments dst) (after, tt)) 0 0)
    × Implements body (arguments dst) none
        (λ _ left. (i : ℕ) → i < length dst → get_or left.0 i 0 ≡ wanted dst i)
bridge dst = (encoding,
    (λ e after h. ((h.dst_end, h.dst_size), (h.count,
        (h.alignment, h.frame, (omega h.stack_end, omega))))),
    implements dst)
"""


def scan_bridge(element_bytes):
    return SCAN_BRIDGE_TEMPLATE.replace("@SIZE@", str(element_bytes))


SCAN_BRIDGE = scan_bridge(4)


FIB_RS = """
#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(n: u32) -> u32 {
    let (mut a, mut b) = (0u32, 1u32);
    for _ in 0..n {
        let next = a.wrapping_add(b);
        a = b;
        b = next;
    }
    a
}

// Independent oracle. MSB-first doubling with no compressed matrix or skip.
fn doubling(n: u32) -> u32 {
    let (mut a, mut b) = (0u32, 1u32);
    for bit in (0..32).rev() {
        let even = a.wrapping_mul(b.wrapping_mul(2).wrapping_sub(a));
        let odd = a.wrapping_mul(a).wrapping_add(b.wrapping_mul(b));
        (a, b) = if (n >> bit) & 1 == 0 {
            (even, odd)
        } else {
            (odd, even.wrapping_add(odd))
        };
    }
    a
}

fn main() {
    let mut seed = 0x1234abba;
    let (mut a, mut b) = (0u32, 1u32);
    for i in 0u32..65536 {
        assert_eq!(generated::apply(i), a, "scalar at {i}");
        (a, b) = (b, a.wrapping_add(b));
        let n = i << 16;
        for j in [n.wrapping_sub(1), n, n + 1, random(&mut seed)] {
            assert_eq!(generated::apply(j), doubling(j), "doubling at {j}");
        }
    }
    println!("differential=327680 passed");
    // Show both sides of a zero low halfword as well as the aligned case.
    for n in [(1 << 20) - 1, 1 << 20, (1 << 20) + 1] {
        measure(&format!("n={n}"), (32, 131072),
            || native(black_box(n)), || generated::apply(black_box(n)));
    }
}
"""

SCAN_RS = """
mod generated;
use std::{hint::black_box, time::Instant};

#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(dst: &mut [u32]) {
    let mut acc = 0u32;
    for x in dst.iter_mut() {
        acc = acc.wrapping_add(*x);
        *x = acc;
    }
}

fn main() {
    let mut seed = 0x42c0ffee_u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut cases = 0;
    for n in (0..=129).chain([255, 256, 257, 511, 512, 513, 4095, 4096, 4097]) {
        let mut data = vec![0xdeadbeef_u32; n + 48];
        for offset in 16..32 {
            for mode in 0..5 {
                for (i, x) in data[offset..offset+n].iter_mut().enumerate() {
                    *x = match mode {
                        0 => random(),
                        1 => u32::MAX,
                        2 => i as u32,
                        3 => if i % 2 == 0 { u32::MAX } else { 1 },
                        _ => 0,
                    };
                }
                let mut expected = data.clone();
                native(&mut expected[offset..offset+n]);
                generated::apply(&mut data[offset..offset+n]);
                assert_eq!(data, expected, "n={n}, offset={offset}, mode={mode}");
                cases += 1;
            }
        }
    }
    for j in 0..97 {
        let mut data = [0u32; 97];
        data[j] = 1;
        generated::apply(&mut data);
        for (i, &v) in data.iter().enumerate() {
            assert_eq!(v, (j <= i) as u32);
        }
        cases += 1;
    }
    println!("differential={cases} passed");
    const N: usize = 1 << 20;
    let initial: Vec<_> = (0..N).map(|_| random()).collect();
    let mut storage = vec![0u32; N + 16];
    let pos = storage.as_ptr().align_offset(64);
    let dst = &mut storage[pos..pos+N];
    let mut expected = initial.clone();
    for _ in 0..34 { native(&mut expected); }
    // Use the very same buffer, reset and warm it outside both timed regions.
    let mut t = [[0.0f64; 11]; 2];
    for i in 0..11 {
        for j in [i % 2, 1 - i % 2] {
            let run: fn(&mut [u32]) = black_box(if j == 0 { native } else { generated::apply });
            dst.copy_from_slice(&initial);
            run(dst);
            run(dst);
            let start = Instant::now();
            for _ in 0..32 { run(black_box(dst)); }
            t[j][i] = start.elapsed().as_secs_f64() * 1e9 / 32.0;
            assert_eq!(dst, expected);
        }
    }
    for row in &mut t { row.sort_by(f64::total_cmp); }
    println!("n={N} native={:.3}ns pare={:.3}ns speedup={:.3}x",
             t[0][5], t[1][5], t[0][5] / t[1][5]);
}
"""


# These are the two exact loop shapes covered by the scalar AnTT contracts.
# Associativity or an inferred matrix alone cannot identify a certified body.
MODELS = MappingProxyType({
    "fib_mod32": ir.LoopIR(
        ir.Scalar.U32,
        (ir.Param("n", ir.Role.VALUE),),
        ir.Recurrence(
            "n", (ir.State("a", 0, "b"), ir.State("b", 1, ("add", "a", "b"))), "a"
        ),
    ),
    "prefix_sum_u32": ir.LoopIR(
        ir.Scalar.U32,
        (ir.Param("dst", ir.Role.MUT),),
        ir.Scan("dst", "s", 0, ("add", "s", "dst")),
    ),
})
KINDS = tuple(MODELS)
_BY_FINGERPRINT = {ir.fingerprint_ir(node): key for key, node in MODELS.items()}
FIB_ABI = ("n: u32", "n: u32", "n")
TARGET = "x86_64-unknown-linux-gnu"


def _scan_wrapper(code):
    wrapper = series.wrapper(
        "pare_prefix_sum_u32", code, "dst: *mut u32, len: usize", "dst: &mut [u32]",
        "dst.as_mut_ptr(), dst.len()", True,
    )
    if wrapper.count(" -> u32") != 2:
        raise ValueError("unexpected shared wrapper ABI")
    return wrapper.replace(" -> u32", "")


def compile_cached(node: ir.LoopIR, index: ir.VerifiedIndex) -> str | None:
    """Emit a Rust module from audited bytes for a supported v2 model.

    The caller selects an authenticated manifest for the compilation target.
    A miss leaves the original loop in place. No toolchain or solver runs.
    """
    scope = index.scope
    if (scope.backend, scope.target, scope.abi) != ("rattle", TARGET, "sysv"):
        return None
    kind = _BY_FINGERPRINT.get(ir.fingerprint_ir(node))
    if kind is None or (kind == "prefix_sum_u32" and "avx2" not in scope.features):
        return None
    code = index.lookup(node)
    if code is None:
        return None
    if kind == "fib_mod32":
        return series.wrapper("pare_fib_mod32", code, *FIB_ABI, False)
    return _scan_wrapper(code)


def _build_scan(upstream, out):
    """The general series consumer returns u32. A mutable scan returns ()."""
    symbol = "pare_prefix_sum_u32"
    if out is None:
        out = Path(tempfile.mkdtemp(prefix=symbol + "-"))
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"expected an empty output directory: {out}")
    print(out)
    series.project(upstream, out, {
        "Code": series.code_module(scan_code()),
        "Export": series.EXPORT,
        "Proof": SCAN_PROOF,
    })
    normal = subprocess.check_output(
        [upstream / "antt/target/release/antt", "nf", "--no-cache", "src/Export.antt", "octets"],
        cwd=out, text=True,
    )
    text = "".join(normal.split())
    if not re.fullmatch(r"some\((?:[0-9]+∷)+\[\]\)", text):
        raise ValueError(f"Rattle assembler returned {text[:120]}")
    code = bytes(map(int, re.findall("[0-9]+", text)))
    (out / "generated.rs").write_text(_scan_wrapper(code))
    (out / "main.rs").write_text(SCAN_RS)
    subprocess.run(["rustc", *series.RUST_FLAGS, "main.rs", "-o", "bench"], cwd=out, check=True)
    return out, series.check_linked(out, upstream, symbol, code, SCAN_BRIDGE)


def _replay(upstream, out, node):
    """Independently replay both the scalar contract and the concrete byte bridge."""
    path = out / "verification.json"
    pending = path.rename(out / "series-verification.json")
    record = json.loads(pending.read_text())
    args = [
        upstream / "antt/target/release/antt-core", "--kernel", "both",
        "--show", "Rattle.Proof.implements", "--show", "Rattle.Bridge.bridge",
        "--hashes", *series.CORE_ARGS, out / "cache",
    ]
    run = subprocess.run(args, cwd=out, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = run.stdout
    (out / "antt-core-both.log").write_text(log)
    run.check_returncode()
    hashes = dict(re.findall(
        r'content hash of the statement of "([^"]+)": ([0-9a-f]{64})', log
    ))
    if (
        set(re.findall(r"^kernel: (\w+)", log, re.M)) != {"new", "proved"}
        or log.count("axioms: none") != 2
        or not log.rstrip().endswith("passed")
        or hashes.get("Rattle.Bridge.bridge") != record["bridge_statement"]
    ):
        raise AssertionError("incomplete or inconsistent core replay")
    record.update(
        backend="rattle",
        target=TARGET,
        abi="sysv",
        kernels=["new", "proved"],
        implements_statement=hashes["Rattle.Proof.implements"],
        bridge_oantt_sha256=hashlib.sha256((out / "cache/Rattle.Bridge.oantt").read_bytes()).hexdigest(),
        canonical_ir=ir.canonical_json(node),
        ir_sha256=ir.fingerprint_ir(node),
        features=["avx2"] if isinstance(node.body, ir.Scan) else [],
    )
    pending.write_text(json.dumps(record, indent=2) + "\n")
    pending.replace(path)


def synthesize(kind, upstream=series.UPSTREAM, out=None):
    """Generate a fresh artifact for one fixed model. Solver results never enter the proof."""
    if kind not in MODELS:
        raise ValueError(kind)
    upstream = upstream.resolve()
    node = MODELS[kind]
    body = node.body
    if isinstance(body, ir.Scan):
        if not discover.discover_associativity(
            body.step, body.acc, body.dst, "third", node.scalar.bits
        ):
            raise ValueError("scan step is not associative")
        out, found = _build_scan(upstream, out)
    else:
        transition = discover.discover_affine_or_matrix_recurrence(
            {s.name: s.step for s in body.states}, node.scalar.bits
        )
        if transition is None or transition.matrix != ((0, 1), (1, 1)):
            raise ValueError("unexpected state transition")
        out, found = series.build(
            upstream, out, "pare_fib_mod32", FIB_CODE.splitlines(),
            {"Proof": FIB_PROOF}, FIB_BRIDGE, FIB_ABI,
            series.MEASURE + FIB_RS,
        )
    _replay(upstream, out, node)
    return out, found


if __name__ == "__main__":
    args = series.cli(KINDS)
    synthesize(args.kind, args.rattle, args.out)
