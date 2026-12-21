"""Dual-AnTT AVX2 searches with one aligned source block per decision.

The memory argument starts at the aligned block, while the actual incoming
RDI points off bytes into it. The logical count is independent of the area.
Finishes proves execution from those actual registers with read rights only
through the block of the first match (or of the last byte on a miss).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import pare_bytes_rattle as scans
import pare_cert_archive as archive
import pare_cert_store as store
import pare_series_rattle as shared
import pare_wave3_rattle as wave3
import pare_wave4_rattle as wave4
import pare_wave6_rattle as lut
import pare_wave7_rattle as wave7
import pare_wave8_rattle as wave8

ROOT = wave3.ROOT
REGS = {**scans.KEYS, wave8.KIND: wave8.REGS}
KINDS = (scans.ONE, wave8.KIND, scans.THREE, scans.DELIM, scans.ASCII, *lut.KINDS)


def abi(kind):
    if kind in lut.KINDS:
        return lut.abi(kind)
    extra = "".join(f", d{i}: u8" for i in range(len(REGS[kind])))
    if kind == scans.ONE:
        extra = ", needle: u8"
    return f"src: *const u8, len: usize{extra} -> usize"


def unroll(kind):
    return {scans.ONE: 4, scans.ASCII: 4, wave8.KIND: 2}.get(kind, 0)


def instructions(kind):
    kind = kind.removeprefix("bytes:")
    ops = ["cmp rsi (imm 0)", "jcc equal 5"]
    if kind in lut.KINDS:
        ops += wave7.setup(kind)
        classify = wave7.classify(kind)[1:] + wave7.mask(3, "r10")
    else:
        classify = []
        for j, reg in enumerate(REGS[kind]):
            ops += [f"vmovd {8+j} {reg}", f"vpbroadcast size8 {8+j} (vreg {8+j})"]
            classify.append(f"vpcmpeq size8 {1+j} 0 (vreg {8+j})")
            if j:
                classify.append(f"vor size8 1 1 (vreg {1+j})")
        classify += [f"vpmovmsk size8 r10 {int(bool(REGS[kind]))}"]
    # Amortize the length check, never the hit check. Even within the
    # 128-byte path a miss is required before each following load.
    width = 32 * unroll(kind)
    group = [f"cmp rsi (imm {width})", "jcc below 8", f"lea r11 (at rsi {2**64-width})",
             "cmp r11 (reg rax)", "jcc below 8", "label 7"]
    exits = []
    for j in range(unroll(kind)):
        addr = f"(vaddress (indexed rdi rax size8 {32*j}))"
        group += [f"vmov 0 {addr}", *classify, "test r10 r10", f"jcc not_equal {20+j if j else 6}"]
        if j:
            exits += [f"label {20+j}", f"lea rax (at rax {32*j})", "jmp 6"]
    group += [f"add rax (imm {width})", "cmp r11 (reg rax)", "jcc above_or_equal 7",
              "cmp rax (reg rsi)", "jcc above_or_equal 5"]
    if not width:
        group = []
    # Shift just the first mask, with AVX2 rather than adding a BMI2 requirement.
    ops += [
        "mov rcx (reg rdi)", "and rcx (imm 31)", "mov r11 (reg rdi)", "sub r11 (reg rcx)",
        "vmovd 13 rcx", "mov rax (imm 0)", "label 1",
        "vmov 0 (vaddress (at r11 0))", *classify,
        "vmovd 12 r10", "vpsrlv size32 12 12 (vreg 13)", "vmovd_out r10 12",
        "test r10 r10", "jcc not_equal 6",
        "mov rax (imm 32)", "sub rax (reg rcx)", "cmp rax (reg rsi)", "jcc above_or_equal 5",
        *group, "label 8", "vmov 0 (vaddress (indexed rdi rax size8 0))", *classify,
        "test r10 r10", "jcc not_equal 6", "add rax (imm 32)",
        "cmp rax (reg rsi)", "jcc below 8",
        "label 5", "mov rax (reg rsi)", "vzeroupper", "ret",
        "label 6", "tzcnt r10 (reg r10)", "add rax (reg r10)",
        "cmp rax (reg rsi)", "jcc above_or_equal 5", "vzeroupper", "ret", *exits,
    ]
    if kind == scans.ONE:
        ops = [op.replace("vmov 0 (vaddress", "vpcmpeq size8 1 8 (vaddress")
               for op in ops if op != "vpcmpeq size8 1 0 (vreg 8)"]
    return ops


# Keep the variable-width mask arithmetic separate from symbolic execution.
COMMON = """from Prim.Native.Nat use bit_and, min, suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌/◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Proofs.Bits use trailing_zeros-with_bits, with_bits-cong, with_bits-suc
from RattleAssembly.Proofs.Lanes use lane-first, lane-joined
from RattleAssembly.Proofs.Masks use has_bit-with_bits, with_bits-lt
from RattleAssembly.Scalar use trailing_zeros
from RattleAssembly.State use joined, lane, size32
from RattleAssembly.Vector use with_bits
from Rattle.Bytes use first, first_spec, window
from native.Bits use bit_and_self
from native.Bool use eqb
from native.Nat use div-div-eq-div-mul, div-le_self, div-one, min-eq_left, pow-succ'
from std.Bool use Bool, cond, false, not, true
from std.Logic use inl, inr, ◌⊎◌
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

shift : (d w : ℕ) (f : ℕ → Bool)
    → with_bits (d + w) f / 2 ^ d ≡ with_bits w (λ j. f (d + j))
shift zero w f =
    let same : zero + w ≡ w = omega in
    rw (same, div-one) (with_bits-cong w _ _ λ j h. ap f omega)
shift (suc d) w f =
    let same : suc d + w ≡ suc (d + w) = omega in
    let rest = with_bits (d + w) (λ j. f (suc j)) in
    let half : (cond (f 0) 1 0 + 2 * rest) / 2 ≡ rest = grind_qf in
    rw (same, with_bits-suc (d + w) f, pow-succ' 2 d, ← div-div-eq-div-mul, half,
        shift d w (λ j. f (suc j))) (with_bits-cong w _ _ λ j h. ap f omega)

-- vmovd + vpsrlvd + vmovd. Only the low dword reaches the mask test.
abbrev pub shifted : ℕ → ℕ → ℕ
shifted m d = lane size32 0 (joined size32 8 λ j.
    lane size32 j (m % 2 ^ 32) / 2 ^ min (lane size32 j (d % 2 ^ 32)) 32)

pub trim : (m d : ℕ) (f : ℕ → Bool) → d < 32 → m ≡ with_bits 32 f
    → shifted m d ≡ with_bits (32 - d) (λ j. f (d + j))
trim m d f small same =
    let width : d + (32 - d) ≡ 32 = omega in
    let bound : m < 2 ^ 32 = omega (with_bits-lt 32 f) in
    let low : lane size32 0 (m % 2 ^ 32) ≡ m = rw (lane-first size32 0 _ omega) omega in
    let count : lane size32 0 (d % 2 ^ 32) ≡ d = rw (lane-first size32 0 _ omega) omega in
    let cut : min d 32 ≡ d = min-eq_left omega in
    let reduced : m / 2 ^ d % 2 ^ 32 ≡ m / 2 ^ d = omega (div-le_self m (2 ^ d)) in
    rw (lane-joined size32 0 8 _ omega, low, count, cut, reduced, same)
       (rw width at (shift d (32 - d) f))

zeros : (w : ℕ) → with_bits w (λ _. false) ≡ 0
unfolding with_bits
zeros zero = refl
zeros (suc w) = rw (zeros w) omega

abbrev pub fired : ℕ → Bool
fired m = not (eqb (bit_and m m) 0)

abbrev pub pos : ℕ → ℕ
pos m = trailing_zeros 64 m

pub record Decision (f : ℕ → Bool) (n i w m : ℕ) : Type 0 where
  pub found : fired m ≡ true → pos m < w × min (i + pos m) n ≡ first f n
  pub miss : fired m ≡ false → (i + w ≤ first f n) ⊎ (first f n ≡ n)

pub decide : (f : ℕ → Bool) (n i w m : ℕ) → i ≤ first f n → w ≤ 32
    → m ≡ with_bits w (window f i) → Decision f n i w m
decide f n i w m before small same =
    let g = window f i in
    let spec = first_spec f n in
    let width : w + (64 - w) ≡ 64 = omega in
    let loc = rw (width, ← same) at (trailing_zeros-with_bits w (64 - w) g) in
    let all : w ≤ pos m → m ≡ 0 = λ h.
        same ∙ with_bits-cong w g (λ _. false) (λ j b. loc.0 j omega b) ∙ zeros w in
    let low : (j : ℕ) → j < w → g j ≡ true → first f n ≤ i + j = λ j h yes.
        let order : (first f n ≤ i + j) ⊎ (i + j < first f n) = omega in
        elim order [
          | inl le ↦ le
          | inr lt ↦ absurd (grind_qf only (yes, spec.1 _ lt)) ] in
    let high : (k : ℕ) → ((j : ℕ) → j < k → g j ≡ false)
          → (i + k ≤ first f n) ⊎ (first f n ≡ n) = λ k no.
        let choice : (i + k ≤ first f n) ⊎ (first f n ≡ n) ⊎
            ((first f n < i + k) × (first f n < n)) = omega spec.0 in
        elim choice [
          | inl le ↦ inl le
          | inr (inl end) ↦ inr end
          | inr (inr inside) ↦
              let eq : i + (first f n - i) ≡ first f n = omega in
              let clear = rw eq at (no (first f n - i) (omega inside.0)) in
              absurd (grind_qf only (clear, spec.2 inside.1)) ] in
    record {
      found = λ taken.
          let bound : pos m < w =
              grind_qf (bit_and_self m, all) in
          let above = low (pos m) bound (loc.1 bound) in
          let below = high (pos m) (λ j h. loc.0 j h omega) in
          (bound, grind_qf (spec.0, below));
      miss = λ miss.
          let empty : m ≡ 0 = grind_qf only (bit_and_self m, miss) in
          high w (λ j h.
            sym (has_bit-with_bits w g j h) ∙
            rw (← same, empty, ← zeros w) (has_bit-with_bits w (λ _. false) j h));
    }

-- Cover exactly the blocks intersecting the scalar prefix.
abbrev pub last : ℕ → ℕ → ℕ
last n answer = min (n - 1) answer

abbrev pub span : ℕ → ℕ → ℕ → ℕ
span off n answer = cond (eqb n 0) 0 (32 * ((off + last n answer) / 32 + 1))

pub room : (off n answer i : ℕ) → i < n → i ≤ answer → (off + i) % 32 ≡ 0
    → off + i + 32 ≤ span off n answer
room off n answer i live before aligned = grind_qf

pub page : (base p a : ℕ) → base % 32 ≡ 0 → base ≤ p → p < base + 32
    → base ≤ a → a < base + 32 → a / 4096 ≡ p / 4096
page base p a aligned lo hi start end = omega
"""


PROOF = """from Prim.Native.Nat use min, suc, zero, ℕ, ◌%◌, ◌+◌, ◌-◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Calls use Entry, IsEntry, Passed, found_in, pointer, registers_at, saved, scalar, word
from RattleAssembly.Proofs.Bits use with_bits-cong
from RattleAssembly.Proofs.Lanes use lane-joined
from RattleAssembly.Proofs.Running use Contents, Finishes, From, Job, job, run, within
from RattleAssembly.State use Registers, joined, lane, r10, r11, rax, rcx, rdi, rsi, set_general, size8, size64
from Rattle.Bytes use first, first_spec, window
from Rattle.Code use code
from Rattle.Common use decide, pos, room, span, trim
from native.Bits use bit_and-two-pow-sub-one
from native.List use get_or
from std.Bool use Bool
from std.List use List, [], ◌∷◌
from std.Option use none, some
from std.Path use ap, refl, ◌∙◌, ◌≡◌
@IMPORTS@
mod _ (src : List ℕ) (off n : ℕ) @PARAMS@ where
  abbrev at : ℕ → ℕ
  at j = get_or src j 0
@TABLE@
  abbrev test : ℕ → Bool
  test x = @TEST@

  abbrev pub hit : ℕ → Bool
  hit i = test (at (off + i))

  abbrev pub answer : ℕ
  answer = first hit n

  abbrev pub cap : ℕ
  cap = span off n answer

  abbrev pub call : List Passed
  call = [ pointer size8 cap at none, scalar (word size64 n)@PASSED@ ]

  -- Area 0 is based at the aligned address. Restore the actual SysV
  -- pointer for execution. The other registers and saved set are unchanged.
  abbrev pub start : Entry → Registers
  start e = set_general rdi (e.general rdi + off) (registers_at e)

  abbrev pub this : Entry → Job
  this e = job code call (some (word size64 answer)) e

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi + off) × (s.general rsi ≡ n) × (s.general rax ≡ i)
    source : (j : ℕ) → c 0 j ≡ at j
@KEYS@
  mod _ (e : Entry) (aligned : e.general rdi % 32 ≡ 0)
      (base : e.general rdi + cap < 2 ^ 64)
      (small : off < 32) (size : n < 2 ^ 64)
      (valid : (j : ℕ) → j < cap → at j < 256) @EXTRA@ where
    finish : (i w : ℕ) (s : Registers) (c : Contents) → saved s ≡ saved (registers_at e)
        → s.general rax ≡ i → s.general rsi ≡ n → i + w < 2 ^ 64
        → pos (s.general r10) < w × min (i + pos (s.general r10)) n ≡ answer
        → From (this e) 6 s c
    finish i w s c kept acc len fit h =
        let low = h.0 in
        let result = h.1 in
        run (λ over. run (kept, grind_qf, tt), λ under. (kept, grind_qf, tt))

    windows : (fuel i : ℕ) (s : Registers) (c : Contents)
        → n < i + fuel → i < n → i ≤ answer → (off + i) % 32 ≡ 0
        → Progress e i s c → Keys s → From (this e) 8 s c
    windows zero i s c fuel live before align p key = absurd omega
    windows (suc left) i s c fuel live before align p key =
        let regs = p.regs in
        let enough = room off n answer i live before align in
        let k = off + i in
@LOAD@
        let mask_eq = correct ∙ with_bits-cong 32 _ (window hit i)
            (λ j h. ap (λ a. test (at a)) omega) in
        let decision = decide hit n i 32 _ before omega mask_eq in
        run (within 0 k omega (
          λ taken. finish i 32 _ _ p.kept omega omega omega (decision.found taken),
          λ miss.
            let clear = decision.miss miss in
            (λ more. windows left (i + 32) _ _ omega grind_qf grind_qf omega
                 (record { kept = p.kept; regs = omega; source = p.source }) @KEEP@,
             λ end. run (p.kept, grind_qf (first_spec hit n), tt))))

@GROUPS@
    initial : (s : Registers) (c : Contents) → 0 < n → Progress e 0 s c → Keys s
        → s.general r11 ≡ e.general rdi → s.general rcx ≡ off → s.vector 13 ≡ off % 2 ^ 32
        → From (this e) 1 s c
    initial s c live p key ptr count shift =
        let regs = p.regs in
        let enough : 32 ≤ cap = grind_qf in
        let k : ℕ = 0 in
@LOAD@
        let mask_eq = trim _ off (λ j. test (at (k + j))) small correct ∙
              with_bits-cong (32 - off) _ (window hit 0) (λ j h. ap (λ a. test (at a)) omega) in
        let decision = decide hit n 0 (32 - off) _ omega omega mask_eq in
        run (within 0 0 omega (
          λ taken. finish 0 (32 - off) _ _ p.kept omega omega omega
              (rw shift (decision.found (rw shift at taken))),
          λ miss.
            let clear = decision.miss (rw shift at miss) in
            (λ end. run (p.kept, grind_qf (first_spec hit n), tt),
             λ more. @DISPATCH@)))

  pub execute : (e : Entry) → e.general rdi % 32 ≡ 0 → off < 32 → n < 2 ^ 64
      → ((j : ℕ) → j < cap → at j < 256) @VALID@
      → IsEntry e call → Finishes (this e) code (start e) (found_in e call)
  unfolding lane
  execute e aligned small size valid @ARGS@ known =
      let h = known.passes in
      let word_len = known.are_words rsi in
      let base : e.general rdi + cap < 2 ^ 64 = omega in
      let count : e.general rsi ≡ n = omega in
      let spec = first_spec hit n in
      run (λ empty. run (refl, grind_qf spec.0, tt),
           λ live.
             let nonempty : 0 < n = grind_qf in
             let enough : 32 ≤ cap = grind_qf in
             let offset = bit_and-two-pow-sub-one 5 (e.general rdi + off) in
             @SETUP@
             initial e aligned base small size valid @ARGS@ _ _ nonempty
               (record { kept = refl; regs = omega; source = λ _. refl })
               @INIT@ omega omega omega@CLOSE@)
"""


def specialize(kind):
    if kind in lut.KINDS:
        tables = wave7.tables(kind)
        size = lut.SIZE[kind]
        extra = ("from Prim.Native.Nat use bit_or\nfrom Rattle.Nibbles use merge, merged\n"
                 if kind == lut.TWO else "")
        source = lut.proof(kind)
        keys = wave7.section(source, "    record Tables", "    finish :").replace("Tables", "Keys")
        keys = "\n".join(line[2:] for line in keys.splitlines())
        formula = wave7.section(source, "        let x = ", "        run (within 0 i")
        formula = formula.replace("let correct", "let inverted").replace("window hit i", "λ j. test (at (k + j))")
        formula += f"""        let correct = (rw (key.m, {tables['REWRITE']}) inverted) ∙
              with_bits-cong 32 _ _ (view (λ j. test (at (k + j)))) in"""
        return dict(PARAMS="(lut : List ℕ)", NAMES="lut",
                    TABLE="  abbrev table : ℕ → ℕ\n  table j = get_or lut j 0\n",
                    IMPORTS=extra + """from native.Bits use bit_xor_self
from native.Bool use eqb
from std.Bool use not
from Rattle.Nibbles use byte, classify, duplicate, invert, low_mask, plane, row, select, view""",
                    TEST="not (eqb (" + wave7.section(source, "  value x = ", "\n\n  abbrev hit").split(" = ")[1] + ") 0)",
                    PASSED=f", pointer size8 {size} table none",
                    KEYS=keys, EXTRA=f"(valid_table : (j : ℕ) → j < {size} → table j < 256)",
                    VALID=f"→ ((j : ℕ) → j < {size} → table j < 256)", ARGS="valid_table",
                    SETUP=tables["LOADS"], CLOSE=tables["CLOSE"], KEEP=tables["KEEP"],
                    INIT="(record { m = refl; z = λ j b. rw (lane-joined size8 j 32 _ b, bit_xor_self); "
                         + tables["INIT"] + " })", FORMULA=formula)
    regs = REGS[kind]
    names = " ".join(f"d{j}" for j in range(len(regs)))
    data = dict(IMPORTS="", PARAMS=f"({names} : ℕ)" if names else "", NAMES=names,
                TABLE="", PASSED="".join(f", scalar (word size8 d{j})" for j in range(len(regs))),
                EXTRA="", VALID="", ARGS="", SETUP="", CLOSE="")
    if not regs:
        data["IMPORTS"] = "from native.Bool use leb"
        return dict(data, TEST="leb 128 x", KEYS="  abbrev Keys : Registers → Type 0\n  Keys _ = Unit",
                    KEEP="tt", INIT="tt", FORMULA="""        let correct = with_bits-cong 32
              (λ j. leb 128 (lane size8 j v)) (λ j. test (at (k + j)))
              (λ j h. rw (load j h)) in""")
    fields, init, keep = [], [], []
    for j in range(len(regs)):
        fields.append(f"    k{j} : (l : ℕ) → l < 32 → lane size8 l (s.vector {8+j}) ≡ d{j}")
        init.append(f"k{j} = λ l bound. simp (lane-joined) omega")
        keep.append(f"k{j} = key.k{j}")
        leaf = f"(equality _ _ d{j} _ load key.k{j})"
        test = f"({test} || eqb x d{j})" if j else "eqb x d0"
        view = f"(combine _ _ _ _ {view} {leaf})" if j else leaf
    data["IMPORTS"] = "from native.Bool use eqb\nfrom std.Bool use ◌||◌\nfrom Rattle.Bytes use combine, equality"
    if kind == scans.ONE:
        data["IMPORTS"] = "from native.Bool use eqb\nfrom Rattle.Bytes use matches"
        test, view = "eqb d0 x", "(matches _ _ d0 _ load key.k0)"
    return dict(data, TEST=test, KEYS="  record Keys (s : Registers) : Type 0 where\n" + "\n".join(fields),
                KEEP="(record { " + "; ".join(keep) + " })",
                INIT="(record { " + "; ".join(init) + " })",
                FORMULA=f"        let correct = with_bits-cong 32 _ _ {view} in")


def groups(count, load, keep):
    state = "(record { kept = p.kept; regs = omega; source = p.source }) " + keep
    tail = "windows (suc n) (32 - off) _ _ omega grind_qf grind_qf omega " + state
    if not count:
        return "", tail
    width = count * 32
    dispatch = f"""(λ short. {tail}, λ long.
                 let full : {width} ≤ n = grind_qf in
                 (λ partial. {tail}, λ large.
                   groups (suc n) (32 - off) _ _ omega grind_qf grind_qf omega {state} omega))"""
    # Each continuation is inside the preceding miss branch. The aligned
    # address and room in the *physical* area are recovered anew per load.
    body = f"""
    groups : (fuel i : ℕ) (s : Registers) (c : Contents)
        → n < i + fuel → i + {width} ≤ n → i ≤ answer → (off + i) % 32 ≡ 0
        → Progress e i s c → Keys s → s.general r11 + {width} ≡ n → From (this e) 7 s c
    groups zero i s c fuel live before align p key limit = absurd omega
    groups (suc left) i s c fuel live before align p key limit =
        let regs = p.regs in
        run (
"""
    for j in range(count):
        offset = f"(i + {32*j})"
        finish = f"finish {offset} 32 _ _ p.kept omega omega omega (decision.found taken)"
        if j:
            finish = f"run ({finish})"
        body += f"""        let here : {offset} ≤ answer = grind_qf in
        let enough = room off n answer {offset} omega here omega in
        let k = off + {offset} in
{load}
        let mask_eq = correct ∙ with_bits-cong 32 _ (window hit {offset})
            (λ j h. ap (λ a. test (at a)) omega) in
        let decision = decide hit n {offset} 32 _ here omega mask_eq in
        within 0 k omega (λ taken. {finish}, λ miss.
        let clear = decision.miss miss in
"""
    body += f"""        (λ more. groups left (i + {width}) _ _ omega grind_qf grind_qf omega {state} omega,
         λ tail. (λ end. run (p.kept, grind_qf (first_spec hit n), tt),
             λ short. windows left (i + {width}) _ _ omega grind_qf grind_qf omega {state})))""" + ")" * count
    return body, dispatch


def proof(kind):
    args = specialize(kind)
    args["LOAD"] = """        let v = joined size8 32 (λ j. c 0 (k + j)) in
        let load : (j : ℕ) → j < 32 → lane size8 j v ≡ at (k + j) =
            λ j h. rw (lane-joined size8 j 32 _ h, p.source) (omega (valid (k + j) omega)) in
""" + args["FORMULA"]
    args["GROUPS"], args["DISPATCH"] = groups(unroll(kind), args["LOAD"], args["KEEP"])
    return scans.expand(PROOF, **args)


def modules(kind):
    parts = dict(Code=shared.code_module(instructions(kind)), Common=COMMON,
                 Bytes=(ROOT / "proof/synthesis/Bytes.antt").read_text(), Proof=proof(kind))
    if kind in lut.KINDS:
        parts["Nibbles"] = lut.NIBBLES
    return parts


def bridge(kind):
    args = specialize(kind)
    names = "src off n " + args["NAMES"]
    return f"""from Prim.Native.Nat use ℕ, ◌%◌, ◌+◌, ◌/◌, ◌<◌, ◌≤◌, ◌^◌
from Rattle.Code use body
from Rattle.Common use last, page
from Rattle.Linked use linked_bytes
from Rattle.Proof use answer, call, cap, execute, hit, start, this
from Rattle.Bytes use First, first_spec, unique
from RattleAssembly.Calls use Entry, IsEntry, found_in
from RattleAssembly.Encoding use assemble
from RattleAssembly.Proofs.Running use Finishes
from RattleAssembly.State use rdi
from native.List use get_or
from std.Bool use false
from std.List use List, [], ◌∷◌
from std.Option use some
from std.Path use refl, ◌≡◌
{shared.ENCODING}
pub bridge : (src : List ℕ) (off n : ℕ) {args["PARAMS"]}
    → off < 32 → n < 2 ^ 64
    → ((j : ℕ) → j < cap {names} → get_or src j 0 < 256)
    {args["VALID"].replace("table j", "get_or lut j 0")}
    → let result = answer {names} in
      let matches = hit {names} in
      (assemble false body.code ≡ some [ LINKED_BYTES ])
      × First matches n result
      × ((other : ℕ) → First matches n other → other ≡ result)
      × ((e : Entry) → e.general rdi % 32 ≡ 0 → IsEntry e (call {names})
          → Finishes (this {names} e) body.code (start {names} e) (found_in e (call {names})))
      × ((base p a : ℕ) → base % 32 ≡ 0 → base ≤ p → p < base + 32
          → base ≤ a → a < base + 32 → a / 4096 ≡ p / 4096)
      × ((base j : ℕ) → base % 32 ≡ 0 → j < cap {names}
          → (base + off) / 4096 ≤ (base + j) / 4096
          × (base + j) / 32 ≤ (base + off + last n result) / 32
          × (base + j) / 4096 ≤ (base + off + last n result) / 4096)
bridge {names} small size valid {args["ARGS"]} =
    (encoding, first_spec _ _, unique _ _,
     (λ e aligned known. execute {names} e aligned small size valid {args["ARGS"]} known),
     page, λ base j aligned bound. grind_qf)
"""


def mutations(kind):
    kind = kind.removeprefix("bytes:")
    yield "alignment", "execute", "and rcx (imm 31)", "and rcx (imm 15)"
    yield "empty", "execute", "cmp rsi (imm 0)", "cmp rsi (imm 1)"
    yield "prefix", "initial", "vpsrlv size32 12 12 (vreg 13)", "vpsllv size32 12 12 (vreg 13)"
    yield "stride", "windows", "add rax (imm 32)", "add rax (imm 33)"
    if unroll(kind):
        width = 32 * unroll(kind)
        yield "group-stride", "groups", f"add rax (imm {width})", f"add rax (imm {width-1})"
    yield "priority", "finish", "tzcnt r10 (reg r10)", "popcnt r10 (reg r10)"
    if kind in lut.KINDS:
        yield "table", "execute", "mov r8 (imm 15)", "mov r8 (imm 14)"
    elif REGS[kind]:
        j = len(REGS[kind]) - 1
        yield "key", "execute", f"vmovd {8+j} {REGS[kind][j]}", f"vmovd {8+j} rsi"


def harness(kind):
    # Paired hot-buffer timing and an independent native differential oracle.
    if kind in lut.KINDS:
        keys = ", table.as_ptr()"
        predicate = "table.chunks_exact(32).any(|t| t[(b&15) as usize] & t[16+(b>>4) as usize] != 0)"
    else:
        values = list(range(251, 251 + len(REGS[kind])))
        keys = "".join(f", {x}" for x in values)
        predicate = " || ".join(f"b == {x}" for x in values) or "b >= 128"
    return f"""
#[unsafe(no_mangle)]
#[inline(never)]
fn native(src: &[u8], table: &[u8]) -> usize {{
    src.iter().position(|&b| {predicate}).unwrap_or(src.len())
}}

fn main() {{
    let mut table = [0u8; {lut.SIZE.get(kind, 0)}];
    for row in table.chunks_exact_mut(32) {{
        row[11] = 1;
        row[31] = 1;
    }}
    let run = |a: &[u8]| unsafe {{ KERNEL(black_box(a.as_ptr()), black_box(a.len()){keys}) }};
    let mut storage = [251u8; 640];
    for off in 0..64 {{
        for n in 0..=515 {{
            storage.fill(251);
            let a = &mut storage[off..][..n];
            a.fill(0);
            assert_eq!(run(a), n);
            if n > 0 {{
                a[n-1] = 251;
                a[(off*7 + n*13) % n] = 251;
                assert_eq!(run(a), native(a, &table));
            }}
        }}
    }}
    println!("differential=passed");
    if std::env::args().nth(1).as_deref() == Some("bench") {{
        let n = 16384;
        let mut data = vec![0; n+64];
        let a = aligned(&mut data, n);
        assert_eq!(run(a), n);
        let ns = median((0..31).map(|_| time(8192, &mut || run(a))).collect());
        println!("GB/s={{:.3}}", n as f64/ns);
    }}
}}
"""


def verify(root, kind, previous):
    # Use the live ABI and symbol, including the pre-Wave-3 bare names.
    key = "bytes:" + kind
    symbol = previous["symbol"]
    if previous["abi_sig"] != abi(kind) or previous["family"] != "bytes":
        raise ValueError(f"unexpected ABI for {key}")
    out = root / kind
    out.mkdir()
    shared.project(shared.UPSTREAM, out, dict(Export=shared.EXPORT, **modules(kind)))
    code = wave3.fp.assemble(out)
    (out / "code.bin").write_bytes(code)
    wave3.compile_rust(out, symbol, abi(kind), code, harness(kind))
    found = shared.check_linked(out, shared.UPSTREAM, symbol, code, bridge(kind), both=True)
    wave4.build_object(out)
    factory = sys.modules[__name__]
    controls = wave3.controls(out, factory, key, found, symbol)
    wave3.audit_controls(out, factory, key, controls)
    if "differential=passed" not in scans.checked(out, out / "test.log", ["./bench"]):
        raise ValueError("native differential test failed")
    path = out / "verification.json"
    meta = json.loads(path.read_text())
    meta.update(abi=abi(kind), family="bytes", controls=controls)
    path.write_text(json.dumps(meta, indent=2) + "\n")
    cert = store._extract_beyond_cert(key, "bytes", abi(kind), out, symbol)
    if (not cert or bytes.fromhex(cert["bytes_hex"]) != code
            or meta["elf_sha256"] != scans.digest((out / "bench").read_bytes())):
        raise ValueError(f"changed ELF for {key}")
    return cert


def run(root, export=False):
    root.mkdir(parents=True, exist_ok=False)
    old = archive.checked()
    with ThreadPoolExecutor(max_workers=4) as pool:
        certs = list(pool.map(lambda k: verify(root, k, old["bytes:" + k]), KINDS))
    if export:
        if archive.checked() != old:
            raise ValueError("store changed during verification")
        old.update({c["cert_key"]: c for c in certs})
        store.write_store(ROOT / "certs", old)
        if archive.checked() != old:
            raise ValueError("store round-trip failed")
    return certs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "export"))
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    run(options.out.resolve(), options.action == "export")
