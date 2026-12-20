#!/usr/bin/env python3
"""Generate, link and dual-check Pare's AVX2 byte transforms and histogram.

Run python -B tools/pare_lut_rattle.py in the simd-bridge environment.
The generated Rust module is self-contained. No Cargo build is required.
"""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import kernel
import pare_cert_store
import pare_series_rattle as shared
import z3
from pare_bytes_rattle import BINS, checked, digest, reject

import proof

ROOT = Path("/var/tmp/pare-wave2/lut")
COUNT, UPPER, DNA = KINDS = ("count_bytes4", "ascii_to_upper", "dna_revcomp")
SYMBOL = {
    COUNT: "pare_count_dna4",
    UPPER: "pare_ascii_to_upper",
    DNA: "pare_dna_revcomp",
}
ABI = {
    COUNT: "src: *const u8, len: usize, c0: u8, c1: u8, c2: u8, c3: u8, out4: *mut usize",
    UPPER: "dst: *mut u8, len: usize",
    DNA: "dst: *mut u8, src: *const u8, len: usize",
}

# The two rows are indexed by the low nibble. Zero means copy the input byte.
TABLES = (
    b"\x00TVGH\x00\x00CD\x00\x00M\x00KN\x00",
    b"\x00\x00YSAABW\x00R" + bytes(6),
    bytes(reversed(range(16))),
)


def dna_lookup():
    # YMM0 is input and output. Ignore case (bit 5) but reject aliases in
    # other ASCII ranges and high-bit bytes, even for a valid low nibble.
    return [
        "vand size8 1 0 (vreg 11)",
        "vpshufb 2 8 (vreg 0)",
        "vpshufb 3 9 (vreg 0)",
        "vpcmpeq size8 4 1 (vreg 12)",
        "vpcmpeq size8 5 1 (vreg 13)",
        "vand size8 2 2 (vreg 4)",
        "vand size8 3 3 (vreg 5)",
        "vor size8 2 2 (vreg 3)",
    ]


def dna_transform():
    return dna_lookup() + [
        "vpcmpeq size8 1 2 (vreg 14)",
        "vand size8 0 0 (vreg 1)",
        "vor size8 0 2 (vreg 0)",
    ]


def dna_ops(tables=TABLES, transform=dna_transform, *, src_first=False):
    src, dst = ("rdi", "rsi") if src_first else ("rsi", "rdi")
    ops = ["mov rax (imm 0)"]
    if transform is dna_transform:
        ops.append("vmovd 14 rax")
    for reg, row in enumerate(tables, 8):
        for dest, half in ((reg, row[:8]), (7, row[8:])):
            ops += [
                f"mov rcx (imm {int.from_bytes(half, 'little')})",
                f"vmovq {dest} rcx",
            ]
        ops += [f"vpunpckl size64 {reg} {reg} (vreg 7)", f"vinsert {reg} {reg} {reg}"]
    for reg, value in enumerate((208, 64, 80), 11):
        ops += [
            f"mov rcx (imm {value})",
            f"vmovd {reg} rcx",
            f"vpbroadcast size8 {reg} (vreg {reg})",
        ]
    return ops + [
        "cmp rdx (imm 32)",
        "jcc below 2",
        "label 0",
        "sub rdx (imm 32)",
        f"vmov 0 (vaddress (indexed {src} rdx size8 0))",
        "vpermq 0 0 78",
        "vpshufb 0 0 (vreg 10)",
        *transform(),
        f"vstore (indexed {dst} rax size8 0) 0",
        "add rax (imm 32)",
        "cmp rdx (imm 32)",
        "jcc above_or_equal 0",
        "label 2",
        "cmp rdx (imm 0)",
        "jcc equal 3",
        "dec rdx",
        f"movzx size8 rcx (mem (indexed {src} rdx size8 0))",
        "vmovd 0 rcx",
        *transform(),
        "vmovd_out rcx 0",
        f"store size8 (indexed {dst} rax size8 0) rcx",
        "inc rax",
        "jmp 2",
        "label 3",
        "vzeroupper",
        "ret",
    ]


def dna_mutations(tables=TABLES):
    for name, row, bit in (("lut", 0, 8), ("shuffle", 2, 0)):
        n = int.from_bytes(tables[row][:8], "little")
        yield (
            name,
            "implements",
            {f"mov rcx (imm {n})": f"mov rcx (imm {n ^ (1 << bit)})"},
        )
    yield "permute", "blocks", {"vpermq 0 0 78": "vpermq 0 0 228"}
    yield "tail", "singles", {"vmovd_out rcx 0": "vmovd_out rcx 2"}


def dna_proof(*, src_first=False, module="Lut"):
    dst = "unique (array (unsigned size8) (length dst)) dst"
    src = "shared (array (unsigned size8) (length src)) src"
    return expand_dna(
        """from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌+◌, ◌-◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use Argument, Implements, array, by_value, passed, shared, unique, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved
from RattleAssembly.Proofs.Filling use
    IsFilled, fills, get_or-tabulated, is_tabulated, length-tabulated, tabulated, unfilled
from RattleAssembly.Proofs.Lanes use lane-first, lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, joined, lane, rax, rdi, rdx, rsi, size8, size32, size64
from Rattle.Code use body, code
from Rattle.Lut use order, reverse, reversed, splat
from Rattle.@MODULE@ use complement, hi, lo, small, translate, translated
from native.List use get_or, length
from native.Nat use mod-eq_of_lt
from std.List use List, [], ◌∷◌
from std.Option use none
from std.Path use refl, sym, ◌∙◌, ◌≡◌

record Tables (s : Registers) : Type 0 where
  a : s.vector 8 ≡ lo
  b : s.vector 9 ≡ hi
  perm : s.vector 10 ≡ order
  tag : s.vector 11 ≡ splat 208
  first : s.vector 12 ≡ splat 64
  second : s.vector 13 ≡ splat 80
@ZERO@

-- The tail uses the very same table operations on the low byte only.
single : (x : ℕ) → x < 256 → (k : ℕ) → k < 1
    → lane size8 k (lane size32 0 (translate (x % 2 ^ 32)) % 256) ≡ complement x
single x byte k h =
    let low : lane size8 0 (x % 2 ^ 32) ≡ x = rw (lane-first size8 0 _ omega) omega in
    let one = rw low at (translated (x % 2 ^ 32) 0 omega) in
    rw (lane-first size8 k _ h, lane-first size32 0 _ omega)
        (rw (← one, lane-first size8 0 _ omega) omega)

mod _ (dst src : List ℕ) where
  abbrev input : ℕ → ℕ
  input j = get_or src j 0

  abbrev pub wanted : ℕ → ℕ
  wanted i = complement (input (length src - 1 - i))

  abbrev before : ℕ → ℕ
  before j = get_or dst j 0

  -- Fixed-count arrays let the SysV boundary share a single length word.
  abbrev pub arguments : List Argument
  arguments = [ @ARGS@, by_value (unsigned size64) (length src) ]

  abbrev call : List Passed
  call = passed arguments (tabulated (length dst) wanted, tt)

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ e.general rsi)
        × (s.general rax ≡ i) × (s.general rdx + i ≡ length src)
    source : (j : ℕ) → c @SRC@ j ≡ input j
    filled : IsFilled i before wanted (c @DST@)
    tables : Tables s

  mod _ (same : length dst ≡ length src) (short : length src < 2 ^ 63)
      (valid : (j : ℕ) → j < length src → input j < 256) where

    block : (i : ℕ) (mem : ℕ → ℕ) → i + 32 ≤ length src
        → ((j : ℕ) → mem j ≡ input j)
        → let v = joined size8 32 λ j. mem (length src - i - 32 + j) in
          (k : ℕ) → k < 32 → lane size8 k (translate (reverse v)) ≡ wanted (i + k)
    block i mem room src_at k h =
        let pos : length src - i - 32 + (31 - k) ≡ length src - 1 - (i + k) = omega in
        rw (translated _ k h, reversed _ k h, lane-joined size8 (31 - k) 32 _ omega,
            src_at, pos, mod-eq_of_lt (valid (length src - 1 - (i + k)) omega))

    mod _ (e : Entry) (base : e.general @DSTREG@ + length dst < 2 ^ 64)
        (end : e.general @SRCREG@ + length src < 2 ^ 64) where
      abbrev this : Job
      this = job code call none e

      singles : (fuel i : ℕ) (s : Registers) (c : Contents)
          → length src < i + fuel → Progress e i s c → From this 2 s c
      singles zero i s c fuel p = absurd (omega p.regs)
      singles (suc left) i s c fuel p =
          let regs = p.regs in
          let t = p.tables in
          run (λ done.
              run (p.kept, tt, (λ j h. p.filled.below j grind_qf ∙ sym (get_or-tabulated _ wanted j h), tt)),
            λ more.
              let room : i < length src = grind_qf in
              let j = length src - 1 - i in
              within @SRC@ j omega (within @DST@ i omega (
                singles left (i + 1) _ _ omega (record {
                  kept = p.kept; regs = omega; source = p.source;
                  tables = record { a = t.a; b = t.b; perm = t.perm; tag = t.tag;
                    first = t.first; second = t.second@KEEP@ };
                  filled = fills p.filled λ k h.
                      let first : i + k ≡ i = omega in
                      rw (t.a, t.b, t.tag, t.first, t.second@USE@, first, p.source j)
                          (single _ (valid j omega) k h);
                }))))

      blocks : (fuel i : ℕ) (s : Registers) (c : Contents)
          → length src < i + fuel → i + 32 ≤ length src → Progress e i s c → From this 0 s c
      blocks zero i s c fuel room p = absurd omega
      blocks (suc left) i s c fuel room p =
          let regs = p.regs in
          let t = p.tables in
          let lanes = block i (c @SRC@) room p.source in
          run (within @SRC@ (length src - i - 32) omega (within @DST@ i omega (
            (λ more. blocks left (i + 32) _ _ omega grind_qf (record {
                kept = p.kept; regs = omega; source = p.source;
                tables = record { a = t.a; b = t.b; perm = t.perm; tag = t.tag;
                    first = t.first; second = t.second@KEEP@ };
                filled = fills p.filled (rw (t.a, t.b, t.tag, t.first, t.second@USE@, t.perm) lanes);
              }),
             λ done. singles (suc (length src)) (i + 32) _ _ omega (record {
                kept = p.kept; regs = omega; source = p.source;
                tables = record { a = t.a; b = t.b; perm = t.perm; tag = t.tag;
                    first = t.first; second = t.second@KEEP@ };
                filled = fills p.filled (rw (t.a, t.b, t.tag, t.first, t.second@USE@, t.perm) lanes);
              })))))

    pub implements : Implements body arguments none
        (λ _ left. (i : ℕ) → i < length dst → get_or left.0 i 0 ≡ wanted i)
    unfolding lane joined
    implements = record {
      result = tt;
      left = (tabulated (length dst) wanted, tt);
      is_valid = (tt, ((length-tabulated _ _, λ i h.
          rw (get_or-tabulated _ wanted i h) (small _ (valid (length src - 1 - i) omega))), tt));
      is_allowed = get_or-tabulated _ wanted;
      is_only = λ _ others v each.
          let same = is_tabulated _ wanted others.0 v.1.0.0 each in (refl, λ i. (same i, tt));
      computes = begin omega λ e known.
          let h = known.passes in
          (λ few. singles e omega omega (suc (length src)) 0 _ _ omega
              (record { kept = refl; regs = omega; source = λ _. refl; filled = unfilled;
                tables = record { a = refl; b = refl; perm = refl; tag = refl;
                    first = refl; second = refl@INIT@ } }),
           λ enough. blocks e omega omega (suc (length src)) 0 _ _ omega grind_qf
              (record { kept = refl; regs = omega; source = λ _. refl; filled = unfilled;
                tables = record { a = refl; b = refl; perm = refl; tag = refl;
                    first = refl; second = refl@INIT@ } }));
    }
""",
        src_first,
        MODULE=module,
        ZERO="  z : s.vector 14 ≡ splat 0" if module == "Lut" else "",
        KEEP="; z = t.z" if module == "Lut" else "",
        INIT="; z = refl" if module == "Lut" else "",
        USE=", t.z" if module == "Lut" else "",
        ARGS=", ".join((src, dst) if src_first else (dst, src)),
    )


def expand_dna(text, src_first, **fields):
    fields.update(
        SRC=int(not src_first),
        DST=int(src_first),
        SRCREG="rdi" if src_first else "rsi",
        DSTREG="rsi" if src_first else "rdi",
    )
    return re.sub(r"@([A-Z]+)@", lambda m: str(fields[m[1]]), text)


def dna_bridge(code, *, src_first=False):
    return expand_dna(
        f"""from Prim.Native.Nat use ℕ, ◌%◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.Code use body
from Rattle.Linked use linked_bytes
from Rattle.Proof use arguments, implements, wanted
from RattleAssembly.Body use Implements, passed
from RattleAssembly.Calls use Entry, Passes
from RattleAssembly.Encoding use assemble
from RattleAssembly.State use rdi, rdx, rsi, rsp
from native.List use get_or, length
from std.Bool use false
from std.List use List, [], ◌∷◌
from std.Option use none, some
from std.Path use refl, ◌≡◌
{shared.ENCODING}
pub record Layout (e : Entry) (dst src : List ℕ) : Type 0 where
  dst_end : e.general @DSTREG@ + length dst < 2 ^ 64
  src_end : e.general @SRCREG@ + length src < 2 ^ 64
  count : e.general rdx ≡ length src
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : (dst src : List ℕ)
    → length dst ≡ length src → length src < 2 ^ 63
    → ((j : ℕ) → j < length src → get_or src j 0 < 256)
    → (assemble false body.code ≡ some [ {", ".join(map(str, code))} ])
    × ((e : Entry) (after : List ℕ) → Layout e dst src
        → Passes e (passed (arguments dst src) (after, tt)) 0 0)
    × Implements body (arguments dst src) none
        (λ _ left. (i : ℕ) → i < length dst → get_or left.0 i 0 ≡ wanted dst src i)
bridge dst src same short valid = (encoding,
    (λ e after h. ((omega h.@FIRST@_end, omega), ((omega h.@SECOND@_end, omega), (h.count,
        (h.alignment, h.frame, (omega h.stack_end, omega)))))),
    implements dst src same short valid)
""",
        src_first,
        FIRST="src" if src_first else "dst",
        SECOND="dst" if src_first else "src",
    )


def count_ops():
    # SysV argument seven is above the return address. Keep the four keys
    # in YMM registers (including the tail), freeing r8..r11 for counts.
    ops = ["mov rax (imm 0)"]
    for v, key in enumerate(("rdx", "rcx", "r8", "r9"), 8):
        ops += [f"vmovd {v} {key}", f"vpbroadcast size8 {v} (vreg {v})"]
    ops += [f"mov r{v} (imm 0)" for v in range(8, 12)]
    ops += ["cmp rsi (imm 64)", "jcc below 2", "label 0"]
    for j in range(2):
        ops += [f"vmov {3 + 4 * j} (vaddress (indexed rdi rax size8 {32 * j}))"]
        ops += [
            f"vpcmpeq size8 {4 * j + k} {8 + k} (vreg {3 + 4 * j})" for k in range(4)
        ]
    # Concatenate disjoint 32-bit masks before a single POPCNT per key.
    ops += ["label 1"]
    for k in range(4):
        ops += [
            f"vpmovmsk size8 rcx {k}",
            f"vpmovmsk size8 rdx {4 + k}",
            "shl rdx 32",
            "add rdx (reg rcx)",
            "popcnt rdx (reg rdx)",
            f"add r{8 + k} (reg rdx)",
        ]
    ops += [
        "add rax (imm 64)",
        "lea rcx (at rax 64)",
        "cmp rsi (reg rcx)",
        "jcc above_or_equal 0",
        "label 2",
        "cmp rax (reg rsi)",
        "jcc above_or_equal 3",
        "movzx size8 rdx (mem (indexed rdi rax size8 0))",
    ]
    for v in range(8, 12):
        ops += [
            f"vmovd_out rcx {v}",
            "cmp_low size8 rcx (reg rdx)",
            "mov rcx (imm 0)",
            "setcc equal rcx",
            f"add r{v} (reg rcx)",
        ]
    ops += ["inc rax", "jmp 2", "label 3", "mov rcx (mem (at rsp 8))"]
    ops += [f"store size64 (at rcx {8 * k}) r{8 + k}" for k in range(4)]
    return ops + ["vzeroupper", "ret"]


def count_mutations():
    yield "mask", "advance", {"vpmovmsk size8 rdx 7": "vpmovmsk size8 rdx 6"}
    yield "counter", "advance", {"add r11 (reg rdx)": "add r10 (reg rdx)"}
    yield "tail", "tail", {"vmovd_out rcx 11": "vmovd_out rcx 10"}
    yield (
        "output",
        "finish",
        {"store size64 (at rcx 24) r11": "store size64 (at rcx 24) r10"},
    )


def count_proof():
    return """from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌/◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use Argument, Implements, array, by_value, passed, shared_slice, unique, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved, word_at
from RattleAssembly.Proofs.Lanes use lane-joined
from RattleAssembly.Proofs.Masks use with_bits-lt
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, stored, within
from RattleAssembly.Scalar use ones
from RattleAssembly.Vector use mask
from RattleAssembly.State use Registers, joined, lane, r8, r9, r10, r11, rax, rdi, rsi, rsp, size8, size32, size64
from Rattle.Bytes use View, add_mask, bits, signs, sign_mask, tally, tally_bound, tally_step, tally_start
from Rattle.Code use body, code
from native.Bool use eqb
from native.Nat use mod-eq_of_lt, pow-suc
from native.List use get_or, length
from std.Bool use Bool, cond
from std.List use List, [], ◌∷◌
from std.Logic use inl, inr, ◌⊎◌
from std.Option use none
from std.Path use refl, sym, ◌≡◌

four : (P : ℕ → Type 0) → P 0 → P 1 → P 2 → P 3 → (k : ℕ) → k < 4 → P k
four P a b c d k bound =
    let cases : (k ≡ 0) ⊎ (k ≡ 1) ⊎ (k ≡ 2) ⊎ (k ≡ 3) = omega in
    elim cases [
      | inl e ↦ rw e a
      | inr (inl e) ↦ rw e b
      | inr (inr (inl e)) ↦ rw e c
      | inr (inr (inr e)) ↦ rw e d
    ]

-- The two independent 32-bit movemasks form a single 64-bit popcnt input.
split : (n x y : ℕ) → x < 2 ^ n
    → ones (n + 32) (x + y * 2 ^ n) ≡ ones n x + ones 32 y
unfolding ones
split zero x y bound =
    let same : x + y * 2 ^ 0 ≡ y = omega in rw same omega
split (suc n) x y bound =
    let width : suc n + 32 ≡ suc (n + 32) = omega in
    let scale = pow-suc 2 n in
    let low : (x + y * 2 ^ suc n) % 2 ≡ x % 2 = rw scale omega in
    let high : (x + y * 2 ^ suc n) / 2 ≡ x / 2 + y * 2 ^ n = rw scale omega in
    rw (width, low, high, split n (x / 2) y omega) omega

extend : (x : ℕ) → x < 2 ^ 32 → ones 64 x ≡ ones 32 x
extend x bound =
    let empty : ones 32 0 ≡ 0 = unfold ones in refl in
    let same : x + 0 * 2 ^ 32 ≡ x = omega in
    omega (rw same at (split 32 x 0 bound))

abbrev merged : ℕ → ℕ → ℕ
merged a b = ((bits b * 2 ^ 32) % 2 ^ 64 + bits a) % 2 ^ 64

packed : (a b : ℕ) → ones 64 (merged a b) ≡ ones 64 (bits a) + ones 64 (bits b)
packed a b =
    let left = with_bits-lt 32 (signs a) in
    let right = with_bits-lt 32 (signs b) in
    let exact : merged a b ≡ bits a + bits b * 2 ^ 32 = omega in
    rw (exact, split 32 _ _ left, extend _ left, extend _ right)

mod _ (src : List ℕ) where
  abbrev hit : ℕ → ℕ → Bool
  hit k j = eqb k (get_or src j 0)

  abbrev total : ℕ → ℕ → ℕ
  total k = tally (hit k)

  abbrev Flags : ℕ → ℕ → ℕ → Type 0
  Flags k i v = View v (λ j. hit k (i + j))

  abbrev Splat : ℕ → ℕ → Type 0
  Splat k v = (j : ℕ) → j < 32 → lane size8 j v ≡ k

  mod _ (short : length src < 2 ^ 63) where
    pair : (k i x a b : ℕ) → i + 64 ≤ length src → x ≡ total k i
        → Flags k i a → Flags k (i + 32) b
        → (x + ones 64 (merged a b)) % 2 ^ 64 ≡ total k (i + 64)
    pair k i x a b room prefix left right =
        let f = hit k in
        let combine : i + 32 + 32 ≡ i + 64 = omega in
        let first = add_mask f i a left in
        let second = rw combine at (add_mask f (i + 32) b right) in
        omega only (prefix, first, second, room, short, tally_bound f (i + 64), packed a b)

    single : (k i x b v : ℕ) → i < length src → x ≡ total k i
        → b ≡ get_or src i 0 → b < 256 → Splat k v
        → (x + (0 + cond (eqb (lane size32 0 v % 256) (b % 256)) 1 0)) % 2 ^ 64 ≡ total k (i + 1)
    unfolding lane
    single k i x b v room prefix byte range splat =
        let low : lane size32 0 v % 256 ≡ k = omega (splat 0 omega) in
        rw (low, mod-eq_of_lt range, byte, prefix, tally_step (hit k) i)
          (grind_qf only (tally_bound (hit k) i, room, short))

  mod _ (c0 c1 c2 c3 : ℕ) (old : List ℕ) where
    abbrev pub arguments : List Argument
    arguments = [ shared_slice (unsigned size8) src,
                  by_value (unsigned size8) c0, by_value (unsigned size8) c1,
                  by_value (unsigned size8) c2, by_value (unsigned size8) c3,
                  unique (array (unsigned size64) 4) old ]

    abbrev pub answer : List ℕ
    answer = [ total c0 (length src), total c1 (length src),
               total c2 (length src), total c3 (length src) ]

    abbrev pub call : List Passed
    call = passed arguments (answer, tt)

    record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
      kept : saved s ≡ saved (registers_at e)
      regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ length src)
          × (s.general rax ≡ i) × (s.general rsp ≡ e.general rsp) × i ≤ length src
      stack : c 3 0 ≡ word_at e 6
      source : (j : ℕ) → c 0 j ≡ get_or src j 0
      n0 : s.general r8 ≡ total c0 i
      n1 : s.general r9 ≡ total c1 i
      n2 : s.general r10 ≡ total c2 i
      n3 : s.general r11 ≡ total c3 i
      k0 : Splat c0 (s.vector 8)
      k1 : Splat c1 (s.vector 9)
      k2 : Splat c2 (s.vector 10)
      k3 : Splat c3 (s.vector 11)

    mod _ (short : length src < 2 ^ 63)
        (bytes : (j : ℕ) → j < length src → get_or src j 0 < 2 ^ 8) where
      fits : (k : ℕ) → total k (length src) < 2 ^ 64
      fits k = omega (tally_bound (hit k) (length src))

      mod _ (e : Entry) (bounds : e.general rdi + length src < 2 ^ 64)
          (output : word_at e 6 + 32 < 2 ^ 64) (stack_end : e.general rsp + 16 < 2 ^ 64) where
        abbrev this : Job
        this = job code call none e

        finish : (s : Registers) (c : Contents)
            → Progress e (length src) s c → From this 3 s c
        unfolding stored lane
        finish s c p =
            let regs = p.regs in
            let stack = p.stack in
            run (within 3 0 omega (
              within 1 0 omega (
              within 1 1 omega (
              within 1 2 omega (
              within 1 3 omega (
                p.kept, tt,
                (four _ (omega (p.n0, fits c0)) (omega (p.n1, fits c1))
                       (omega (p.n2, fits c2)) (omega (p.n3, fits c3)), tt)))))))

        tail : (fuel i : ℕ) (s : Registers) (c : Contents) → length src < i + fuel
            → Progress e i s c → From this 2 s c
        tail zero i s c fuel p = absurd (omega p.regs)
        tail (suc left) i s c fuel p =
            let regs = p.regs in
            run (λ done.
                let end : i ≡ length src = grind_qf in
                finish _ _ (rw (← end) (record {
                  kept = p.kept; regs = regs; stack = p.stack; source = p.source;
                  n0 = p.n0; n1 = p.n1; n2 = p.n2; n3 = p.n3;
                  k0 = p.k0; k1 = p.k1; k2 = p.k2; k3 = p.k3;
                })),
              λ more.
                let room : i < length src = grind_qf in
                let fit = rw (← p.source i) at (bytes i room) in
                within 0 i omega (
                  tail left (i + 1) _ _ omega (record {
                    kept = p.kept; regs = omega; stack = p.stack; source = p.source;
                    n0 = single short c0 i _ _ _ room p.n0 (p.source i) fit p.k0;
                    n1 = single short c1 i _ _ _ room p.n1 (p.source i) fit p.k1;
                    n2 = single short c2 i _ _ _ room p.n2 (p.source i) fit p.k2;
                    n3 = single short c3 i _ _ _ room p.n3 (p.source i) fit p.k3;
                    k0 = p.k0; k1 = p.k1; k2 = p.k2; k3 = p.k3;
                  })))

        advance : (i : ℕ) (s : Registers) (c : Contents)
            → i + 64 ≤ length src → Progress e i s c
            → Flags c0 i (s.vector 0) → Flags c0 (i + 32) (s.vector 4)
            → Flags c1 i (s.vector 1) → Flags c1 (i + 32) (s.vector 5)
            → Flags c2 i (s.vector 2) → Flags c2 (i + 32) (s.vector 6)
            → Flags c3 i (s.vector 3) → Flags c3 (i + 32) (s.vector 7)
            → ((t : Registers) → i + 64 + 64 ≤ length src
                → Progress e (i + 64) t c → From this 0 t c)
            → From this 1 s c
        advance i s c room p a b d f g h j k go =
            let regs = p.regs in
            let u = pair short c0 i _ _ _ room p.n0 a b in
            let v = pair short c1 i _ _ _ room p.n1 d f in
            let w = pair short c2 i _ _ _ room p.n2 g h in
            let x = pair short c3 i _ _ _ room p.n3 j k in
            run (λ more. go _ grind_qf (record {
                  kept = p.kept; regs = omega; stack = p.stack; source = p.source;
                  n0 = u; n1 = v; n2 = w; n3 = x;
                  k0 = p.k0; k1 = p.k1; k2 = p.k2; k3 = p.k3;
                }),
                λ done. tail (suc (length src)) (i + 64) _ _ omega (record {
                  kept = p.kept; regs = omega; stack = p.stack; source = p.source;
                  n0 = u; n1 = v; n2 = w; n3 = x;
                  k0 = p.k0; k1 = p.k1; k2 = p.k2; k3 = p.k3;
                }))

        compare : (i : ℕ) (s : Registers) (c : Contents) (offset k w : ℕ)
            → Progress e i s c → Splat k w → offset + 32 ≤ length src
            → let v = joined size8 32 λ j. c 0 (offset + j) in
              Flags k offset (joined size8 32 λ j. mask size8 (eqb (lane size8 j w) (lane size8 j v)))
        compare i s c offset k w p wide room j bound =
            rw (lane-joined size8 j 32 _ bound, sign_mask, wide j bound,
                lane-joined size8 j 32 _ bound, p.source, mod-eq_of_lt (bytes (offset + j) omega))

        blocks : (fuel i : ℕ) (s : Registers) (c : Contents)
            → length src < i + fuel → i + 64 ≤ length src
            → Progress e i s c → From this 0 s c
        blocks zero i s c fuel room p = absurd omega
        blocks (suc left) i s c fuel room p =
            let regs = p.regs in
            run (within 0 i omega (
              within 0 (i + 32) omega (
                advance i _ c room (record {
                    kept = p.kept; regs = regs; stack = p.stack; source = p.source;
                    n0 = p.n0; n1 = p.n1; n2 = p.n2; n3 = p.n3;
                    k0 = p.k0; k1 = p.k1; k2 = p.k2; k3 = p.k3;
                  })
                  (compare i s c i _ _ p p.k0 omega) (compare i s c (i + 32) _ _ p p.k0 omega)
                  (compare i s c i _ _ p p.k1 omega) (compare i s c (i + 32) _ _ p p.k1 omega)
                  (compare i s c i _ _ p p.k2 omega) (compare i s c (i + 32) _ _ p p.k2 omega)
                  (compare i s c i _ _ p p.k3 omega) (compare i s c (i + 32) _ _ p p.k3 omega)
                  (λ t more. blocks left (i + 64) t c omega more))))

      pub implements : Implements body arguments none (λ _ y. y.0 ≡ answer)
      unfolding lane joined
      implements = record {
        result = tt;
        left = (answer, tt);
        is_valid = (tt, ((refl, four _ (fits c0) (fits c1) (fits c2) (fits c3)), tt));
        is_allowed = refl;
        is_only = λ _ _ _ same. (refl, λ i. (same i, tt));
        computes = begin omega λ e known.
            let h = known.passes in
            let base : e.general rdi + length src < 2 ^ 64 = omega in
            let out : word_at e 6 + 32 < 2 ^ 64 = omega in
            let sp : e.general rsp + 16 < 2 ^ 64 = omega in
            (λ small. tail e base out sp (suc (length src)) 0 _ _ omega (record {
                  kept = refl; regs = omega; stack = refl; source = λ _. refl;
                  n0 = sym (tally_start (hit c0)); n1 = sym (tally_start (hit c1));
                  n2 = sym (tally_start (hit c2)); n3 = sym (tally_start (hit c3));
                  k0 = λ j b. simp (lane-joined) omega; k1 = λ j b. simp (lane-joined) omega;
                  k2 = λ j b. simp (lane-joined) omega; k3 = λ j b. simp (lane-joined) omega;
                }),
              λ long. blocks e base out sp (suc (length src)) 0 _ _ omega grind_qf (record {
                  kept = refl; regs = omega; stack = refl; source = λ _. refl;
                  n0 = sym (tally_start (hit c0)); n1 = sym (tally_start (hit c1));
                  n2 = sym (tally_start (hit c2)); n3 = sym (tally_start (hit c3));
                  k0 = λ j b. simp (lane-joined) omega; k1 = λ j b. simp (lane-joined) omega;
                  k2 = λ j b. simp (lane-joined) omega; k3 = λ j b. simp (lane-joined) omega;
                }));
      }
"""


def count_bridge(code):
    return f"""from Prim.Native.Nat use ℕ, ◌%◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.Code use body
from Rattle.Linked use linked_bytes
from Rattle.Proof use answer, arguments, call, implements
from RattleAssembly.Body use Implements
from RattleAssembly.Calls use Entry, Passes, word_at
from RattleAssembly.State use r8, r9, rcx, rdi, rdx, rsi, rsp
from RattleAssembly.Encoding use assemble
from native.List use get_or, length
from std.Bool use false
from std.List use List, [], ◌∷◌
from std.Option use none, some
from std.Path use refl, ◌≡◌
{shared.ENCODING}
pub record Layout (e : Entry) (src : List ℕ) (c0 c1 c2 c3 : ℕ) : Type 0 where
  src_end : e.general rdi + length src < 2 ^ 64
  count : e.general rsi ≡ length src
  arg0 : e.general rdx % 256 ≡ c0
  arg1 : e.general rcx % 256 ≡ c1
  arg2 : e.general r8 % 256 ≡ c2
  arg3 : e.general r9 % 256 ≡ c3
  out_end : word_at e 6 + 32 < 2 ^ 64
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 16 < 2 ^ 64

pub bridge : (src : List ℕ) (c0 c1 c2 c3 : ℕ) (old : List ℕ)
    → length src < 2 ^ 63
    → ((j : ℕ) → j < length src → get_or src j 0 < 2 ^ 8)
    → (assemble false body.code ≡ some [ {", ".join(map(str, code))} ])
    × ((e : Entry) → Layout e src c0 c1 c2 c3 → Passes e (call src c0 c1 c2 c3 old) 0 0)
    × Implements body (arguments src c0 c1 c2 c3 old) none
        (λ _ y. y.0 ≡ answer src c0 c1 c2 c3 old)
bridge src c0 c1 c2 c3 old short valid = (encoding,
    (λ e h. ((omega h.src_end, omega), (h.count, (h.arg0, (h.arg1, (h.arg2, (h.arg3,
      ((omega h.out_end, omega), (h.alignment, h.frame, (omega h.stack_end, omega)))))))))),
    implements src c0 c1 c2 c3 old short valid)
"""


def upper_ops():
    # Add 31 to map a..z to -128..-103. The exclusive signed bound is -102.
    ops = ["mov rax (imm 0)", "cmp rsi (imm 128)", "jcc below 2"]
    for v, val in enumerate((31, 154, 32), 8):
        ops += [
            f"mov rdx (imm {val})",
            f"vmovd {v} rdx",
            f"vpbroadcast size8 {v} (vreg {v})",
        ]
    ops.append("label 0")
    for v in range(4):
        addr = f"(indexed rdi rax size8 {32 * v})"
        ops += [
            f"vmov {v} (vaddress {addr})",
            f"vpadd size8 {v + 4} {v} (vreg 8)",
            f"vpcmpgt size8 {v + 4} 9 (vreg {v + 4})",
            f"vand size8 {v + 4} {v + 4} (vreg 10)",
            f"vpsub size8 {v} {v} (vreg {v + 4})",
            f"vstore {addr} {v}",
        ]
    return ops + [
        "add rax (imm 128)",
        "lea rdx (at rax 128)",
        "cmp rsi (reg rdx)",
        "jcc above_or_equal 0",
        "label 2",
        "cmp rax (reg rsi)",
        "jcc above_or_equal 3",
        "movzx size8 r10 (mem (indexed rdi rax size8 0))",
        "lea rdx (at r10 (minus 32))",
        "lea rcx (at r10 (minus 97))",
        "cmp rcx (imm 26)",
        "cmov below r10 (reg rdx)",
        "store size8 (indexed rdi rax size8 0) r10",
        "inc rax",
        "jmp 2",
        "label 3",
        "vzeroupper",
        "ret",
    ]


def upper_mutations():
    yield "bound", "implements", {"mov rdx (imm 154)": "mov rdx (imm 153)"}
    yield "bit", "implements", {"mov rdx (imm 32)": "mov rdx (imm 16)"}
    yield "tail", "singles", {"cmp rcx (imm 26)": "cmp rcx (imm 25)"}


def upper_proof():
    return """from Prim.Native.Nat use bit_and, suc, zero, ℕ, ◌%◌, ◌+◌, ◌-◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use Argument, Implements, passed, unique_slice, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved
from RattleAssembly.Operands use signed_less
from RattleAssembly.Proofs.Filling use
    IsFilled, fills, get_or-tabulated, is_tabulated, length-tabulated, tabulated, unfilled
from RattleAssembly.Proofs.Lanes use lane-first, lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, stored, within
from RattleAssembly.State use Registers, joined, lane, rax, rdi, rsi, size8
from RattleAssembly.Vector use mask
from Rattle.Code use body, code
from native.Bool use leb, ltb
from native.List use get_or, length
from native.Nat use mod-eq_of_lt
from std.Bool use Bool, cond, false, true, ◌&&◌
from std.List use List, [], ◌∷◌
from std.Option use none
from std.Path use refl, sym, ◌∙◌, ◌≡◌

abbrev pub upper : ℕ → ℕ
upper x = cond (leb 97 x && leb x 122) (x - 32) x

case_bit : (b : Bool) → bit_and (mask size8 b % 256) 32 % 256 ≡ cond b 32 0
case_bit true = refl
case_bit false = refl

vector_byte : (x : ℕ) → x < 256
    → (x + 256 - cond (signed_less size8 ((x + 31) % 256) 154) 32 0) % 256 ≡ upper x
vector_byte x byte = grind_qf

scalar_byte : (x : ℕ) → x < 256
    → cond (ltb ((x + 0 + (2 ^ 64 - 97)) % 2 ^ 64) 26)
        ((x + 0 + (2 ^ 64 - 32)) % 2 ^ 64) x % 256 % 256 ≡ upper x
scalar_byte x byte = grind_qf

record Splat (s : Registers) : Type 0 where
  bias : (k : ℕ) → k < 32 → lane size8 k (s.vector 8) ≡ 31
  limit : (k : ℕ) → k < 32 → lane size8 k (s.vector 9) ≡ 154
  delta : (k : ℕ) → k < 32 → lane size8 k (s.vector 10) ≡ 32

-- One unrolled iteration reads, transforms and writes 32 bytes before the next load.
abbrev block : Registers → ℕ → ℕ
block s v =
    let w = joined size8 32 λ k. lane size8 k v + lane size8 k (s.vector 8) in
    let m = joined size8 32 λ k.
        mask size8 (signed_less size8 (lane size8 k w) (lane size8 k (s.vector 9))) in
    let d = joined size8 32 λ k. bit_and (lane size8 k m) (lane size8 k (s.vector 10)) in
    joined size8 32 λ k. lane size8 k v + 256 - lane size8 k d

mod _ (dst : List ℕ) where
  abbrev input : ℕ → ℕ
  input i = get_or dst i 0

  abbrev pub wanted : ℕ → ℕ
  wanted i = upper (input i)

  abbrev pub arguments : List Argument
  arguments = [ unique_slice (unsigned size8) dst ]

  abbrev call : List Passed
  call = passed arguments (tabulated (length dst) wanted, tt)

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ length dst)
        × (s.general rax ≡ i) × i ≤ length dst
    filled : IsFilled i input wanted (c 0)

  mod _ (small : length dst < 2 ^ 63) (valid : (j : ℕ) → j < length dst → input j < 256) where
    part : (i : ℕ) (s : Registers) (mem : ℕ → ℕ)
        → Splat s → i + 32 ≤ length dst → IsFilled i input wanted mem
        → let v = joined size8 32 λ k. mem (i + k) in
          IsFilled (i + 32) input wanted (stored size8 i 32 (block s v) mem)
    part i s mem key room p =
        fills p λ k h.
            let byte = valid (i + k) omega in
            rw (lane-joined size8 k 32 _ h, lane-joined size8 k 32 _ h,
                lane-joined size8 k 32 _ h, lane-joined size8 k 32 _ h,
                lane-joined size8 k 32 _ h, lane-joined size8 k 32 _ h,
                key.bias k h, key.limit k h, key.delta k h,
                p.above (i + k) omega, mod-eq_of_lt byte, case_bit) (vector_byte _ byte)

    mod _ (e : Entry) (base : e.general rdi + length dst < 2 ^ 64) where
      abbrev this : Job
      this = job code call none e

      singles : (fuel i : ℕ) (s : Registers) (c : Contents) → length dst < i + fuel
          → Progress e i s c → From this 2 s c
      singles zero i s c fuel p = absurd (omega p.regs)
      singles (suc left) i s c fuel p =
          let regs = p.regs in
          run (λ done.
              run (p.kept, tt, (λ j h. p.filled.below j grind_qf ∙ sym (get_or-tabulated _ wanted j h), tt)),
            λ more.
              let room : i < length dst = grind_qf in
              within 0 i omega (within 0 i omega (
                singles left (i + 1) _ _ omega (record {
                  kept = p.kept;
                  regs = omega;
                  filled = fills p.filled λ k h.
                      let first : i + k ≡ i = omega in
                      rw (lane-first size8 k _ h, first, p.filled.above i omega)
                          (scalar_byte _ (valid i room));
                }))))

      blocks : (fuel i : ℕ) (s : Registers) (c : Contents)
          → length dst < i + fuel → i + 128 ≤ length dst
          → Progress e i s c → Splat s → From this 0 s c
      blocks zero i s c fuel room p key = absurd omega
      blocks (suc left) i s c fuel room p key =
          let regs = p.regs in
          let a = part i s (c 0) key omega p.filled in
          let b = part (i + 32) s _ key omega a in
          let d = part (i + 32 + 32) s _ key omega b in
          let result = part (i + 32 + 32 + 32) s _ key omega d in
          run (within 0 i omega (within 0 i omega (
            within 0 (i + 32) omega (within 0 (i + 32) omega (
            within 0 (i + 32 + 32) omega (within 0 (i + 32 + 32) omega (
            within 0 (i + 32 + 32 + 32) omega (within 0 (i + 32 + 32 + 32) omega (
              (λ more. blocks left (i + 32 + 32 + 32 + 32) _ _ omega grind_qf
                  (record { kept = p.kept; regs = omega; filled = result })
                  (record { bias = key.bias; limit = key.limit; delta = key.delta }),
               λ done. singles (suc (length dst)) (i + 32 + 32 + 32 + 32) _ _ omega
                  (record { kept = p.kept; regs = omega; filled = result })))))))))))

    pub implements : Implements body arguments none
        (λ _ left. (i : ℕ) → i < length dst → get_or left.0 i 0 ≡ wanted i)
    unfolding lane joined
    implements = record {
      result = tt;
      left = (tabulated (length dst) wanted, tt);
      is_valid = (tt, ((length-tabulated _ _, λ i bound.
          rw (get_or-tabulated _ wanted i bound) (grind_qf (valid i bound))), tt));
      is_allowed = get_or-tabulated _ wanted;
      is_only = λ _ others v each.
          let same = is_tabulated _ wanted others.0 v.1.0.0 each in (refl, λ i. (same i, tt));
      computes = begin omega λ e known.
          let h = known.passes in
          (λ short. singles e omega (suc (length dst)) 0 _ _ omega
              (record { kept = refl; regs = omega; filled = unfilled }),
           λ enough. blocks e omega (suc (length dst)) 0 _ _ omega grind_qf
              (record { kept = refl; regs = omega; filled = unfilled })
              (record {
                bias = λ k h. rw (lane-joined size8 k 32 _ h);
                limit = λ k h. rw (lane-joined size8 k 32 _ h);
                delta = λ k h. rw (lane-joined size8 k 32 _ h);
              }));
    }
"""


def upper_bridge(code):
    return (
        """from Prim.Native.Nat use ℕ, ◌%◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.Code use body
from Rattle.Linked use linked_bytes
from Rattle.Proof use arguments, implements, wanted
from RattleAssembly.Body use Implements, passed
from RattleAssembly.Calls use Entry, Passes
from RattleAssembly.Encoding use assemble
from RattleAssembly.State use rdi, rsi, rsp
from std.Bool use false
from std.Option use some
from std.Path use refl, ◌≡◌
from native.List use get_or, length
from std.List use List, [], ◌∷◌
from std.Option use none
"""
        + shared.ENCODING
        + """
pub record Layout (e : Entry) (dst : List ℕ) : Type 0 where
  dst_end : e.general rdi + length dst < 2 ^ 64
  dst_size : length dst < 2 ^ 63
  count : e.general rsi ≡ length dst
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : (dst : List ℕ)
    → length dst < 2 ^ 63 → ((j : ℕ) → j < length dst → get_or dst j 0 < 256)
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) (after : List ℕ) → Layout e dst
        → Passes e (passed (arguments dst) (after, tt)) 0 0)
    × Implements body (arguments dst) none
        (λ _ left. (i : ℕ) → i < length dst → get_or left.0 i 0 ≡ wanted dst i)
bridge dst size valid = (encoding,
    (λ e after h. ((omega h.dst_end, omega h.dst_size), (h.count,
        (h.alignment, h.frame, (omega h.stack_end, omega))))),
    implements dst size valid)
""".replace("LINKED_BYTES", ", ".join(map(str, code)))
    )


def prove_algebra(out):
    """Save the negation of each claim, check it and require a definite UNSAT."""
    out.mkdir()
    results = {}

    def prove(name, claim):
        solver = z3.SolverFor("QF_BV")
        solver.set(timeout=30000)
        solver.add(z3.Not(claim))
        (out / f"{name}.smt2").write_text(solver.to_smt2())
        status = solver.check()
        if status != z3.unsat:
            reason = solver.model() if status == z3.sat else solver.reason_unknown()
            raise AssertionError(f"{name}: {status} {reason}")
        results[name] = str(status)

    def u8(n):
        return z3.BitVecVal(n, 8)

    def mask(pred):
        return z3.If(pred, u8(255), u8(0))

    x = z3.BitVec("x", 8)
    lower = z3.And(z3.UGE(x, 97), z3.ULE(x, 122))
    signed = u8(154) > x + 31
    prove("signed_range", signed == lower)
    expected = z3.If(lower, x - 32, x)
    prove("uppercase", x - (mask(signed) & 32) == expected)
    wide = z3.ZeroExt(56, x)
    tail = z3.If(z3.ULT(wide - 97, 26), wide - 32, wide)
    prove("uppercase_tail", tail == z3.ZeroExt(56, expected))

    # A symbolic register covers each of the four independent keys, with
    # arbitrary high bits. No assumption that the four bytes are distinct.
    raw = z3.BitVec("raw_argument", 64)
    key = z3.Extract(7, 0, raw)
    splat = z3.RepeatBitVec(32, z3.Extract(7, 0, z3.Extract(31, 0, raw)))
    lanes = [z3.BitVec(f"lane{i}", 8) for i in range(32)]
    equal = [
        mask(v == z3.Extract(8 * i + 7, 8 * i, splat)) for i, v in enumerate(lanes)
    ]
    signs = z3.Concat(*(z3.Extract(7, 7, b) for b in reversed(equal)))
    packed = z3.ZeroExt(32, signs)
    pop = sum(z3.ZeroExt(63, z3.Extract(i, i, packed)) for i in range(64))
    tally = sum(
        z3.ZeroExt(63, z3.If(v == key, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)))
        for v in lanes
    )
    prove("broadcast_movemask_popcnt", pop == tally)
    low, high = z3.BitVecs("mask_lo mask_hi", 32)
    merged = (z3.ZeroExt(32, high) << 32) + z3.ZeroExt(32, low)
    prove("merge_movemasks", merged == z3.Concat(high, low))

    def ones(word):
        return sum(z3.ZeroExt(6, z3.Extract(j, j, word)) for j in range(word.size()))

    prove("packed_popcnt", ones(z3.Concat(high, low)) == ones(low) + ones(high))
    prove("count_tail", (z3.Extract(7, 0, z3.Extract(31, 0, splat)) == x) == (key == x))
    i, n, acc, a, b = z3.BitVecs("i n acc first second", 64)
    prove(
        "count_no_wrap",
        z3.Implies(
            z3.And(
                z3.ULE(acc, i),
                z3.ULE(i, n),
                z3.ULT(n, 1 << 63),
                z3.ULE(i + 64, n),
                z3.ULE(a, 32),
                z3.ULE(b, 32),
            ),
            z3.And(z3.ULE(acc, acc + a + b), z3.ULE(acc + a + b, i + 64)),
        ),
    )

    def pshufb(table, control):
        # Intel's bit 7 zeroing rule is independent of bits 4, 5 and 6.
        value = u8(0)
        for idx, byte in enumerate(table):
            value = z3.If((control & 15) == idx, byte, value)
        return z3.If(z3.ULT(control, 128), value, u8(0))

    lo, hi, order = ([u8(v) for v in row] for row in TABLES)
    tag = x & 0xD0
    hit = (pshufb(lo, x) & mask(tag == 64)) | (pshufb(hi, x) & mask(tag == 80))
    comp = hit | (x & mask(hit == 0))
    ref = x
    for c, y in zip(b"ACGTUMRWSYKVHDBN", b"TGCAAKYWSRMBDHVN", strict=True):
        ref = z3.If(z3.Or(x == c, x == c + 32), u8(y), ref)
    prove("iupac_all_bytes", comp == ref)
    # Each 64-bit group is selected by its own pair of immediate bits.
    swap = [lanes[8 * ((78 >> (2 * (j // 8))) & 3) + j % 8] for j in range(32)]
    reverse = [
        pshufb(swap[0:16] if j < 16 else swap[16:32], order[j % 16]) for j in range(32)
    ]
    prove("permq_pshufb", z3.Concat(*reverse) == z3.Concat(*reversed(lanes)))
    lane = z3.BitVec("k", 64)
    prove(
        "reverse_address",
        z3.Implies(
            z3.And(
                z3.ULE(i, n), z3.ULT(n, 1 << 63), z3.ULE(i + 32, n), z3.ULT(lane, 32)
            ),
            z3.And(
                n - i - 32 + (31 - lane) == n - 1 - (i + lane),
                z3.ULT(n - i - 32 + (31 - lane), n),
            ),
        ),
    )
    return results


GENERATORS = {
    COUNT: (count_ops, count_proof, count_bridge, count_mutations, "Bytes"),
    UPPER: (upper_ops, upper_proof, upper_bridge, upper_mutations, None),
    DNA: (dna_ops, dna_proof, dna_bridge, dna_mutations, "Lut"),
}


def assemble(out, kind):
    ops, spec, _, _, library = GENERATORS[kind]
    out.mkdir()
    modules = {"Code": shared.code_module(ops()), "Export": shared.EXPORT}
    if library:
        modules[library] = (proof.ROOT / f"proof/synthesis/{library}.antt").read_text()
    modules["Proof"] = spec()
    shared.project(shared.UPSTREAM, out, modules)
    nf = subprocess.check_output(
        [BINS / "antt", "nf", "--no-cache", "src/Export.antt", "octets"],
        cwd=out,
        text=True,
    )
    if not re.fullmatch(r"some\((?:[0-9]+∷)+\[\]\)", "".join(nf.split())):
        raise ValueError(f"Rattle refused {kind}: {nf[:120]}")
    code = bytes(map(int, re.findall("[0-9]+", nf)))
    (out / "code.bin").write_bytes(code)
    return code


def controls(out, kind, elf, found):
    ops, _, _, mutations, _ = GENERATORS[kind]
    original = ops()
    results = []
    # reject checks the named declaration and replays the original proof
    # objects with just the mutated module replaced. Code tests omit Bridge.
    for name, target, edits in mutations():
        changed = original.copy()
        for before, after in edits.items():
            if changed.count(before) != 1:
                raise ValueError(f"non-unique mutation site {before}")
            changed[changed.index(before)] = after
        record = reject(out, name, target, shared.code_module(changed), "Code")
        results.append(dict(record, edits=edits))

    # The damaged executable lives only in memory and is never run.
    damaged = bytearray(elf)
    damaged[found.offset + len(found.code) - 1] ^= 1
    linked = kernel.extract(bytes(damaged), SYMBOL[kind].encode(), len(found.code)).code
    if linked == found.code:
        raise AssertionError("ELF flip missed the function")
    record = reject(out, "elf-byte", "encoding", shared.linked_module(linked), "Linked")
    results.append(dict(record, edits={"last symbol byte": "xor 1"}))
    return results


def certify(out, kind, code, elf):
    symbol = SYMBOL[kind]
    found = kernel.extract(elf, symbol.encode(), len(code))
    if found.code != code:
        raise ValueError(f"linked {symbol} differs from Rattle assembly")
    _, _, bridge, _, library = GENERATORS[kind]
    (out / "src/Linked.antt").write_text(shared.linked_module(found.code))
    (out / "src/Bridge.antt").write_text(bridge(found.code))
    cache = out / "cache"
    cache.mkdir()
    front = checked(out, out / "antt.log", [BINS / "antt", "check", "src"])
    for name in ("Code", "Linked", "Proof", "Bridge", library):
        if name and not re.search(
            rf"src/{name}\.antt: [1-9]\d* declaration\(s\) admitted, 0 rejected, 0 with holes",
            front,
        ):
            raise AssertionError(f"missing complete {name} proof for {kind}")
    core = checked(
        out,
        out / "antt-core.log",
        [
            BINS / "antt-core",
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
        term in core
        for term in ("kernel: new", "kernel: proved", "axioms: none", "\npassed")
    ):
        raise AssertionError(f"missing dual axiom-free verdict for {kind}")
    return {
        "symbol": symbol,
        "abi_sig": ABI[kind],
        "size": len(code),
        "elf_offset": found.offset,
        "symbol_sha256": digest(found.code),
        "elf_sha256": digest(elf),
        "bridge_statement": statement[1],
        "proof_sha256": digest((cache / "Rattle.Proof.oantt").read_bytes()),
        "bridge_sha256": digest((cache / "Rattle.Bridge.oantt").read_bytes()),
        "antt_sha256": digest((BINS / "antt").read_bytes()),
        "antt_core_sha256": digest((BINS / "antt-core").read_bytes()),
        "rattle": proof.REV,
        "axioms": [],
        "controls": controls(out, kind, elf, found),
    }


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def verify(out: Path, benchmark: bool = True) -> str:
    from test_pare_lut_rattle import build_native, measure_native

    out = out.resolve()
    if not out.is_relative_to(ROOT):
        raise ValueError(f"keep artifacts under {ROOT}")
    out.mkdir(exist_ok=True, parents=True)
    if any((out / name).exists() for name in (*KINDS, "smt", "bench")):
        raise ValueError(f"choose an unused artifact directory under {ROOT}")
    lemmas = prove_algebra(out / "smt")
    print(f"{len(lemmas)} Z3 negations unsatisfiable, assembling in {out}", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        code = dict(
            zip(
                (SYMBOL[k] for k in KINDS),
                pool.map(lambda k: assemble(out / k, k), KINDS),
                strict=True,
            )
        )
    exe = build_native(out, code)
    elf = exe.read_bytes()

    def check(kind):
        directory = out / kind
        result = certify(directory, kind, code[SYMBOL[kind]], elf)
        print(
            f"{kind} {result['size']} B, no axioms, {len(result['controls'])} mutations refused",
            flush=True,
        )
        return result

    with ThreadPoolExecutor(max_workers=3) as pool:
        kernels = dict(zip(KINDS, pool.map(check, KINDS), strict=True))
    if exe.read_bytes() != elf:
        raise AssertionError("ELF changed after proof")
    native = measure_native(out, benchmark)
    if exe.read_bytes() != elf:
        raise AssertionError("ELF changed during native checks")
    harvested = []
    for kind, data in kernels.items():
        directory = out / kind
        shutil.copy2(exe, directory / "bench")
        save_json(directory / "verification.json", data)
        entry = pare_cert_store._extract_beyond_cert(
            f"lut:{kind}", "lut", ABI[kind], directory, SYMBOL[kind]
        )
        if not entry or bytes.fromhex(entry["bytes_hex"]) != code[SYMBOL[kind]]:
            raise AssertionError(f"certificate round-trip failed for {kind}")
        harvested.append(entry)
    save_json(out / "harvest.json", harvested)
    sources = (
        "tools/pare_lut_rattle.py",
        "tools/test_pare_lut_rattle.py",
        "proof/synthesis/Lut.antt",
        "proof/synthesis/Bytes.antt",
        "tools/pare_bytes_rattle.py",
        "tools/pare_series_rattle.py",
        "tools/kernel.py",
        "tools/proof.py",
        "tools/pare_cert_store.py",
        "benchmarks/official_clbg/fasta.rs",
    )
    manifest = {
        "head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=proof.ROOT,
            text=True,
        ).strip(),
        "rattle": proof.REV,
        "z3": z3.get_version_string(),
        "lemmas": lemmas,
        "elf_sha256": digest(elf),
        "results_sha256": digest((out / "results.txt").read_bytes()),
        "sources": {s: digest((proof.ROOT / s).read_bytes()) for s in sources},
        "kernels": kernels,
    }
    save_json(out / "manifest.json", manifest)
    summary = proof_report(out, manifest) + "\n" + native
    (out / "report.md").write_text(summary)
    return summary


def proof_report(out, meta):
    kernels = meta["kernels"]
    negative = sum(len(data["controls"]) for data in kernels.values())
    rows = [
        "# Pare v1.1 AVX2 byte kernels",
        "",
        (
            f"AnTT accepted all three linked kernels. Both Core kernels passed with "
            f"`axioms: none`. All {negative} negative controls failed at their intended declarations. "
            f"The verified executables and certificate inputs are in `{out}`."
        ),
        "",
        "| Certificate directory | SysV symbol | Bytes | ELF offset |",
        "|---|---|---:|---:|",
    ]
    for kind, data in kernels.items():
        rows.append(
            f"| `{kind}` | `{data['symbol']}` | {data['size']} | {data['elf_offset']} |"
        )
    rows += [
        "",
        "## Functional contracts",
        "",
        (
            "- **Histogram** reads two 32-byte vectors per iteration. Four independent equality "
            "comparisons per vector feed eight movemasks. For each key the code packs the masks "
            "into one 64-bit word, takes its population count and adds to r8–r11. The tail loads "
            "one byte at a time. The stack holds argument seven, a pointer to the four output words. "
            "Equal keys produce equal counts."
        ),
        (
            "- **Uppercase** processes four 32-byte vectors per iteration in place. Wrapping "
            "addition by 31 maps a–z to signed −128 through −103. A signed comparison with −102, "
            "mask by 32 and subtraction change only these bytes. The tail uses a conditional move."
        ),
        (
            "- **Reverse complement** consumes the source from the end. VPERMQ 0x4e swaps halves "
            "and VPSHUFB reverses each half. Two more shuffles index the low and high tables. "
            "The tag `x & 0xd0` selects 0x40 or 0x50 and a zero result preserves the input. "
            "The mapping `ACGTUMRWSYKVHDBN → TGCAAKYWSRMBDHVN` also accepts lowercase input. "
            "All other values, including LF and high-bit bytes, retain their value at the reversed "
            "position. The tail applies the same lookup to one loaded byte."
        ),
        "",
        (
            "The proofs cover lengths below 2⁶³, including zero, and the exact output for every "
            "valid input. Mutable ranges must be disjoint from other arguments. The reverse "
            "complement requires equal lengths. The generated `pare_lut.rs` provides safe Rust "
            "wrappers with CPU checks. The Rattle machine model, native extensions "
            "(`nat,char,string`), ELF metadata and caller preconditions remain trust boundaries."
        ),
        "",
        "## Proof and byte identity",
        "",
        (
            "Each bridge relates the functional contract and SysV layout to the literal bytes "
            "extracted by `tools/kernel.py` from the linked ELF. Each directory has a copy of "
            "`bench`, `verification.json`, the AnTT project, fresh cache and transcripts. "
            "The existing `pare_cert_store._extract_beyond_cert` reader round-tripped all three "
            "entries into `harvest.json`. The repository store and its registration list were left unchanged."
        ),
        "",
        f"- Repository base `{meta['head']}`",
        f"- Pinned Rattle `{meta['rattle']}`",
        f"- ELF SHA-256 `{meta['elf_sha256']}`",
        f"- AnTT SHA-256 `{kernels[COUNT]['antt_sha256']}`",
        f"- AnTT Core SHA-256 `{kernels[COUNT]['antt_core_sha256']}`",
    ]
    for kind, data in kernels.items():
        rows += [
            "",
            f"### `{data['symbol']}({data['abi_sig']})`",
            "",
            f"- Symbol SHA-256 `{data['symbol_sha256']}`",
            f"- Bridge statement hash `{data['bridge_statement']}`",
            f"- Proof object SHA-256 `{data['proof_sha256']}`",
            f"- Bridge object SHA-256 `{data['bridge_sha256']}`",
        ]
    rows += [
        "",
        "## Independent checks",
        "",
        (
            f"Z3 {meta['z3']} found all {len(meta['lemmas'])} negated bit-vector claims "
            f"unsatisfiable. The replay files in `smt/` cover {', '.join(meta['lemmas'])}. "
            "AnTT proves the table mapping by evaluating all 256 inputs and establishes the "
            "shuffle position for each lane. Its proofs use no Z3 assumptions."
        ),
        "",
        (
            "The semantic controls replace only the instruction module and omit the bridge "
            "during Core replay. The ELF control flips the last symbol byte in memory and "
            "re-extracts it for the encoding theorem. The damaged image is never run. "
            "Core's dual mode stops at the first rejection, so the proved kernel runs again "
            "separately. The per-kernel JSON records the exact edits."
        ),
        "",
        "| Kernel | Mutation | Declaration | AnTT | Core new | Core proved |",
        "|---|---|---|---|---|---|",
    ]
    for kind, data in kernels.items():
        for c in data["controls"]:
            rows.append(
                f"| {kind} | {c['name']} | `{c['target']}` | {c['antt']} | {c['both']} | {c['proved']} |"
            )
    rows += [
        "",
        "## Reproduction on ml-workstation",
        "",
        "A repeat run uses a fresh subdirectory and keeps the original certificate inputs.",
        "",
        "```sh",
        "cd /path/to/simd-bridge",
        'export PATH="$HOME/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"',
        "export RUSTUP_TOOLCHAIN=nightly-2026-08-15",
        "python -B tools/pare_lut_rattle.py",
        "```",
        "",
    ]
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help=f"fresh directory under {ROOT}")
    args = parser.parse_args()
    out = args.out or ROOT
    if not args.out and any((ROOT / f).exists() for f in (*KINDS, "smt", "bench")):
        out = Path(tempfile.mkdtemp(prefix="run-", dir=ROOT))
    summary = verify(out)
    report = out.resolve() / "report.md"
    if out.resolve() == ROOT:
        report = ROOT.parent / "lut_report.md"
        report.write_text(summary)
    print(summary)
    print(f"Report saved to {report}")


if __name__ == "__main__":
    main()
