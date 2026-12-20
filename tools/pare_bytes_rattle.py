#!/usr/bin/env python3
"""Generate, link and verify AVX2 byte scanners in the pinned Rattle model.

Run python -B tools/pare_bytes_rattle.py in the simd-bridge venv. The generated
pare_bytes.rs is a standalone Rust module. The report identifies its directory.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import kernel
import pare_series_rattle as shared
import z3

import proof

DELIM, ASCII, COUNT = KINDS = (
    "find_first_delim4",
    "find_first_non_ascii",
    "count_byte",
)
THREE = "find_first_delim3"
ONE = "find_first_delim1"
KEYS = {
    ONE: ("rdx",),
    THREE: ("rdx", "rcx", "r8"),
    DELIM: ("rdx", "rcx", "r8", "r9"),
    ASCII: (),
    COUNT: ("rdx",),
}
PARTS = ("i", "(i + 32)", "(i + 64)", "(i + 96)")


def instructions(kind):
    count = kind == COUNT
    index = "rcx" if count else "rax"
    ops = ["mov rax (imm 0)"]
    if count:
        ops.append("mov rcx (imm 0)")
    gate = ["cmp rsi (imm 128)", "jcc below 7" if kind in (ASCII, ONE) else "jcc below 2"]
    if kind != ONE:
        ops += gate
    for v, reg in enumerate(KEYS[kind], 8):
        ops += [f"vmovd {v} {reg}", f"vpbroadcast size8 {v} (vreg {v})"]
    if kind == ONE:
        ops += gate  # The cleanup also needs the broadcast.
    ops += ["label 0"]
    for v in range(4):
        mem = f"(vaddress (indexed rdi {index} size8 {v * 32}))"
        if count or kind == ONE:
            ops.append(f"vpcmpeq size8 {v} 8 {mem}")
        else:
            ops.append(f"vmov {v} {mem}")
    if kind == THREE:
        for v in range(4):
            ops += [
                f"vpcmpeq size8 4 {v} (vreg 8)",
                f"vpcmpeq size8 5 {v} (vreg 9)",
                f"vpcmpeq size8 {v} {v} (vreg 10)",
                "vor size8 4 4 (vreg 5)",
                f"vor size8 {v} 4 (vreg {v})",
            ]
    if kind == DELIM:
        for v in range(4):
            # Keep four result vectors. Temporaries 4..6 hold the other comparisons.
            ops += [f"vpcmpeq size8 {4 + j} {v} (vreg {8 + j})" for j in range(3)]
            ops += [
                f"vpcmpeq size8 {v} {v} (vreg 11)",
                "vor size8 4 4 (vreg 5)",
                f"vor size8 {v} 6 (vreg {v})",
                f"vor size8 {v} 4 (vreg {v})",
            ]
    ops += ["label 1"]
    if count:
        ops += [f"vpmovmsk size8 r{8 + j} {j}" for j in range(4)]
        ops += [f"popcnt r{r} (reg r{r})" for r in range(8, 12)]
        ops += [
            "add r8 (reg r9)",
            "add r10 (reg r11)",
            "add r8 (reg r10)",
            "add rax (reg r8)",
        ]
    else:
        ops += [
            "vor size8 4 0 (vreg 1)",
            "vor size8 5 2 (vreg 3)",
            "vor size8 4 4 (vreg 5)",
            "vpmovmsk size8 r10 4",
            "test r10 r10",
            "jcc not_equal 3",
        ]
    ops += [
        f"add {index} (imm 128)",
        f"lea r11 (at {index} 128)",
        "cmp rsi (reg r11)",
        "jcc above_or_equal 0",
    ]
    if kind in (ASCII, ONE):
        load = "vmov 7" if kind == ASCII else "vpcmpeq size8 7 8"
        # After four-vector blocks, cover a partial final window by revisiting
        # only bytes already proved clear. No load can cross the slice end.
        ops += [
            "label 7", "lea r11 (at rax 32)", "cmp rsi (reg r11)", "jcc below 2",
            "label 8", f"{load} (vaddress (indexed rdi rax size8 0))",
            "vpmovmsk size8 r10 7", "test r10 r10", "jcc not_equal 6",
            "add rax (imm 32)", "cmp rax (reg rsi)", "jcc above_or_equal 5",
            "lea r11 (at rax 32)", "cmp rsi (reg r11)", "jcc above_or_equal 8",
            "mov rax (reg rsi)", "sub rax (imm 32)", "jmp 8",
        ]
    ops += [
        "label 2",
        f"cmp {index} (reg rsi)",
        "jcc above_or_equal 5",
    ]
    if count:
        ops += [
            "mov r11 (imm 0)",
            "cmp_low size8 rdx (mem (indexed rdi rcx size8 0))",
            "setcc equal r11",
            "add rax (reg r11)",
        ]
    else:
        ops.append("movzx size8 r10 (mem (indexed rdi rax size8 0))")
        if kind == ASCII:
            ops += ["cmp r10 (imm 128)", "jcc above_or_equal 5"]
        for reg in KEYS[kind]:
            ops += [f"cmp_low size8 r10 (reg {reg})", "jcc equal 5"]
    ops += [f"inc {index}", "jmp 2", "label 5", "vzeroupper", "ret"]
    if not count:
        # The lowest set bit in the union can come from a later vector.
        ops += ["label 3"]
        for v in range(3):
            ops += [
                f"vpmovmsk size8 r10 {v}",
                "test r10 r10",
                "jcc not_equal 6",
                "add rax (imm 32)",
            ]
        ops += [
            "vpmovmsk size8 r10 3",
            "label 6",
            "tzcnt r10 (reg r10)",
            "add rax (reg r10)",
            "vzeroupper",
            "ret",
        ]
    return ops


def parameters(kind):
    if kind == ONE:
        return ("d0",)
    if kind == THREE:
        return ("d0", "d1", "d2")
    return (
        ("d0", "d1", "d2", "d3") if kind == DELIM else ("k",) if kind == COUNT else ()
    )


def expand(template, **subs):
    return re.sub(r"@([A-Z_]+)@", lambda m: subs[m[1]], template)


def scanner(kind):
    keys = parameters(kind)
    args = " ".join(("src", *keys))
    args_t = "(src : List ℕ)" + (f" ({' '.join(keys)} : ℕ)" if keys else "")
    if keys:
        condition = (
            "((eqb (at j) d0 || eqb (at j) d1) || (eqb (at j) d2 || eqb (at j) d3))"
        )
        # Two levels of ORs, each proved by composition of lane views.
        leaf = "(equality _ _ _ _ (load OFFSET omega) key.k{})"
        a, b, c, d = [leaf.format(i) for i in range(4)]
        view = (
            f"combine _ _ _ _ (combine _ _ _ _ {a} {b})\n"
            f"                       (combine _ _ _ _ {c} {d})"
        )
        if kind == THREE:
            condition = "((eqb (at j) d0 || eqb (at j) d1) || eqb (at j) d2)"
            view = f"combine _ _ _ _ (combine _ _ _ _ {a} {b}) {c}"
        if kind == ONE:
            condition = "eqb d0 (at j)"
            view = a.replace("equality", "matches")
        splat = """record Splat (s : Registers) : Type 0 where
""" + "\n".join(
            f"      k{j} : (l : ℕ) → l < 32 → lane size8 l (s.vector {8 + j}) ≡ d{j}"
            for j in range(len(keys))
        )
        keep = "record { " + "; ".join(f"k{j} = key.k{j}" for j in range(len(keys))) + " }"
        cut = """let load : (k : ℕ) → k + 32 ≤ length src → (j : ℕ) → j < 32
            → lane size8 j (joined size8 32 λ l. c 0 (k + l)) ≡ at (k + j) =
          λ k n j h. rw (lane-joined size8 j 32 _ h, p.source) (omega (valid (k + j) omega)) in"""
        init = (
            "record { "
            + ";\n                  ".join(
                f"k{j} = λ l bound. simp (lane-joined) omega" for j in range(len(keys))
            )
            + " }"
        )
    else:
        condition = "leb 128 (at j)"
        view = "λ j h. rw (lane-joined size8 j 32 _ h, p.source, cut _ omega)"
        cut = "let cut : (j : ℕ) → j < length src → at j % 2 ^ 8 ≡ at j = λ j h. omega (valid j h) in"
        splat = "abbrev Splat : Registers → Type 0\n    Splat _ = Unit"
        keep = init = "tt"
    tail = """singles left (i + 1) _ _ omega (record {
                kept = p.kept; regs = omega; source = p.source;
                before = advance hit i p.before grind_qf
              })"""
    for j in reversed(range(len(keys) or 1)):
        tail = f"(λ found{j}. run (p.kept, done grind_qf, tt), λ miss{j}.\n              {tail})"
    return expand(
        SCANNER,
        EXTRA_IMPORTS="""from Prim.Native.Nat use ◌-◌
from RattleAssembly.Body use by_value
from RattleAssembly.State use joined, rdx
from Rattle.Bytes use matches
from native.Bool use eqb""" if kind == ONE else (
            """from RattleAssembly.Body use by_value
from RattleAssembly.State use joined, r8, r9, rcx, rdx
from Rattle.Bytes use combine, equality
from native.Bool use eqb
from std.Bool use ◌||◌"""
            if keys
            else "from native.Bool use leb\nfrom Prim.Native.Nat use ◌-◌\nfrom RattleAssembly.State use joined"
        ),
        PARAMS=args_t,
        TYPES="ℕ → " * len(keys),
        ARGS=args,
        VALUES="".join(f", by_value (unsigned size8) {x}" for x in keys),
        HIT=condition,
        GPRS="".join(
            f" × (s.general {reg} % 2 ^ 8 ≡ {x})" for x, reg in zip(keys, KEYS[kind])
        ),
        WINDOWS=windows(kind) if kind in (ONE, ASCII) else "",
        REST_KEY=f" ({keep})" if kind == ONE else "",
        START_KEY=f" ({init})" if kind == ONE else "",
        REMAINDER="remainder" if kind in (ASCII, ONE) else "singles",
        SPLAT=splat,
        KEEP=keep,
        INIT=init,
        TAIL=tail,
        VALID="".join(f" → {x} < 2 ^ 8" for x in keys),
        SMALL=" _" * len(keys),
        CUT=cut,
        VIEWS="\n              ".join(
            f"{name} = {view.replace('OFFSET', off)};"
            for name, off in zip("abcd", PARTS)
        ),
    )


def windows(kind):
    keyed = kind == ONE
    return expand(
        WINDOWS,
        TYPE=" → Splat s" if keyed else "",
        KEY=" key" if keyed else "",
        COPY=" (record { k0 = key.k0 })" if keyed else "",
        VIEW="""let load : (j : ℕ) → j < 32
            → lane size8 j (joined size8 32 λ l. c 0 (i + l)) ≡ at (i + j) =
              λ j h. rw (lane-joined size8 j 32 _ h, p.source, cut _ omega) in
        let view = matches _ _ _ _ load key.k0 in""" if keyed else
        """let view : View (joined size8 32 λ j. c 0 (i + j)) (window hit i) =
              λ j h. rw (lane-joined size8 j 32 _ h, p.source, cut _ omega) in""",
    )


WINDOWS = """
    windows : (fuel i : ℕ) (s : Registers) (c : Contents)
        → length src < i + fuel → i + 32 ≤ length src → Progress e i s c@TYPE@ → From this 8 s c
    windows zero i s c fuel room p@KEY@ = absurd omega
    windows (suc left) i s c fuel room p@KEY@ =
        let regs = p.regs in
        let cut : (j : ℕ) → j < length src → at j % 2 ^ 8 ≡ at j = λ j h. omega (valid j h) in
        @VIEW@
        run (within 0 i omega (
          λ taken. finish i _ _ _ p.kept omega refl p.before room view taken,
          λ miss.
            let next = skip hit i (i + 32) refl p.before (clear _ _ view miss) in
            (λ end.
              let last : i + 32 ≡ length src = grind_qf in
              let answer = unique hit (length src) (i + 32) (room, next, λ lt. absurd omega) in
              run (p.kept, omega, tt),
            λ more.
              let room_after : i + 32 < length src = grind_qf in
              (λ full. windows left (i + 32) _ _ omega grind_qf (record {
                  kept = p.kept; regs = omega; source = p.source; before = next })@COPY@,
               λ overlap.
                  let tail : length src < i + 64 = grind_qf in
                  windows left (length src - 32) _ _ omega omega (record {
                    kept = p.kept; regs = omega; source = p.source; before = λ j h. next j omega })@COPY@))))

    remainder : (fuel i : ℕ) (s : Registers) (c : Contents) → length src < i + fuel
        → Progress e i s c@TYPE@ → From this 7 s c
    remainder fuel i s c bound p@KEY@ =
        let regs = p.regs in
        run (λ short. singles fuel i _ _ bound (record {
                kept = p.kept; regs = regs; source = p.source; before = p.before }),
             λ enough. windows fuel i _ _ bound grind_qf (record {
                kept = p.kept; regs = regs; source = p.source; before = p.before })@COPY@)
"""

SCANNER = """from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use Argument, Implements, passed, shared_slice, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved, word
from RattleAssembly.Proofs.Lanes use lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, lane, r10, rax, rdi, rsi, size8, size64
from Rattle.Bytes use First, Four, Free, View, advance, bits, clear, combined, exact,
    fired, first, first_spec, last_hit, skip, skip_all, unique, window
from Rattle.Code use body, code
@EXTRA_IMPORTS@
from native.List use get_or, length
from std.Bool use Bool, true
from std.List use List, [], ◌∷◌
from std.Option use some
from std.Path use refl, ◌≡◌

abbrev pub arguments : List ℕ → @TYPES@List Argument
arguments @ARGS@ = [ shared_slice (unsigned size8) src@VALUES@ ]

abbrev pub call : List ℕ → @TYPES@List Passed
call @ARGS@ = passed (arguments @ARGS@) tt

mod _ @PARAMS@ where
  abbrev at : ℕ → ℕ
  at j = get_or src j 0

  abbrev hit : ℕ → Bool
  hit j = @HIT@

  abbrev pub Spec : ℕ → Type 0
  Spec i = First hit (length src) i

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ length src)
        × (s.general rax ≡ i) × (i ≤ length src)@GPRS@
    source : (j : ℕ) → c 0 j ≡ at j
    before : Free hit i

  mod _ (e : Entry) (base : e.general rdi + length src < 2 ^ 64)
      (valid : (j : ℕ) → j < length src → at j < 2 ^ 8)
      (small : length src < 2 ^ 63) where
    abbrev this : Job
    this = job code (call @ARGS@) (some (word size64 (first hit (length src)))) e

    finish : (i v : ℕ) (s : Registers) (c : Contents)
        → saved s ≡ saved (registers_at e) → s.general rax ≡ i → s.general r10 ≡ bits v
        → Free hit i → i + 32 ≤ length src → View v (window hit i) → fired v ≡ true → From this 6 s c
    finish i v s c kept acc m before room view taken =
        let found = exact hit (length src) i v before room view taken in
        run (kept, rw (acc, m) (omega (found, (first_spec hit (length src)).0)), tt)

    pinpoint : (i : ℕ) (s : Registers) (c : Contents)
        → Progress e i s c → Four hit i s → i + 128 ≤ length src
        → fired (combined s) ≡ true → From this 3 s c
    pinpoint i s c p four room taken =
        let regs = p.regs in
        run (λ found. finish i _ _ _ p.kept omega refl p.before omega four.a found,
          λ no_a.
            let a = clear _ _ four.a no_a in
            let one = skip hit i (i + 32) refl p.before a in
            (λ found. finish (i + 32) _ _ _ p.kept omega refl one omega four.b found,
              λ no_b.
                let b = clear _ _ four.b no_b in
                let two = skip hit (i + 32) (i + 64) omega one b in
                (λ found. finish (i + 64) _ _ _ p.kept omega refl two omega four.c found,
                  λ no_c.
                    let z = clear _ _ four.c no_c in
                    let three = skip hit (i + 64) (i + 96) omega two z in
                    finish (i + 96) _ _ _ p.kept omega refl three omega four.d
                      (last_hit hit i s four taken a b z))))

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → length src < i + fuel
        → Progress e i s c → From this 2 s c
    singles zero i s c fuel p = absurd (omega p.regs)
    singles (suc left) i s c fuel p =
        let regs = p.regs in
        run (λ end.
            let last : i ≡ length src = grind_qf in
            run (p.kept, rw regs.2 (unique hit _ i (omega, p.before, λ lt. absurd omega)), tt),
          λ more.
            let room : i < length src = grind_qf in
            let fit = valid i room in
            let src_i = p.source i in
            let done : hit i ≡ true → s.general rax ≡ first hit (length src) =
              λ h. rw regs.2 (unique hit _ i (omega, p.before, λ _. h)) in
            within 0 i omega (
              @TAIL@))

    @SPLAT@
@WINDOWS@

    check : (i : ℕ) (s : Registers) (c : Contents)
        → Progress e i s c → Four hit i s → Splat s → i + 128 ≤ length src
        → ((t : Registers) → Progress e (i + 128) t c → Splat t → i + 256 ≤ length src
            → From this 0 t c)
        → From this 1 s c
    check i s c p four key room go =
        let regs = p.regs in
        run (λ taken. pinpoint i _ _ (record {
              kept = p.kept; regs = regs; source = p.source; before = p.before })
            (record { a = four.a; b = four.b; c = four.c; d = four.d }) room taken,
          λ miss.
            let next = skip_all hit i s four p.before miss in
            (λ more. go _ (record {
                  kept = p.kept; regs = omega; source = p.source; before = next })
                (@KEEP@) grind_qf,
              λ done. @REMAINDER@ (suc (length src)) (i + 128) _ _ omega
                (record { kept = p.kept; regs = omega; source = p.source; before = next })@REST_KEY@))

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents)
        → length src < i + fuel → i + 128 ≤ length src → Progress e i s c
        → Splat s → From this 0 s c
    blocks zero i s c fuel room p key = absurd omega
    blocks (suc left) i s c fuel room p key =
        let regs = p.regs in
        @CUT@
        run (within 0 i omega (
          within 0 (i + 32) omega (
          within 0 (i + 64) omega (
          within 0 (i + 96) omega (
            check i _ _ (record { kept = p.kept; regs = regs; source = p.source; before = p.before })
            (record {
              @VIEWS@
            }) (@KEEP@) room
            (λ t next same more. blocks left (i + 128) t c omega omega next same))))))

  pub implements : length src < 2 ^ 63
      → ((j : ℕ) → j < length src → at j < 2 ^ 8)@VALID@
      → Implements body (arguments @ARGS@) (some (unsigned size64)) (λ y _. Spec y)
  unfolding lane
  implements size valid@SMALL@ =
      let spec = first_spec hit (length src) in
      record {
        result = first hit (length src);
        left = tt;
        is_valid = (omega spec.0, tt);
        is_allowed = spec;
        is_only = λ y _ _ h. (unique hit _ y h, refl);
        computes = begin omega λ e known.
            let h = known.passes in
            let base : e.general rdi + length src < 2 ^ 64 = omega in
            (λ short. @REMAINDER@ e base valid size (suc (length src)) 0 _ _ omega
                (record { kept = refl; regs = omega; source = λ _. refl; before = λ j b. absurd omega })@START_KEY@,
              λ long. blocks e base valid size (suc (length src)) 0 _ _ omega grind_qf
                (record { kept = refl; regs = omega; source = λ _. refl; before = λ j b. absurd omega })
                (@INIT@));
      }
"""


COUNT_PROOF = """from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use Argument, Implements, by_value, passed, shared_slice, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved, word
from RattleAssembly.Proofs.Lanes use lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.Scalar use ones
from RattleAssembly.Vector use mask
from RattleAssembly.State use Registers, joined, lane, rax, rcx, rdi, rdx, rsi, size8, size64
from Rattle.Bytes use View, add_mask, bits, sign_mask, tally, tally_bound, tally_start, tally_step
from Rattle.Code use body, code
from native.Bool use eqb
from native.Nat use mod-eq_of_lt
from native.List use get_or, length
from std.Bool use Bool
from std.List use List, [], ◌∷◌
from std.Option use some
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

abbrev pub arguments : List ℕ → ℕ → List Argument
arguments src k = [ shared_slice (unsigned size8) src, by_value (unsigned size8) k ]

abbrev pub call : List ℕ → ℕ → List Passed
call src k = passed (arguments src k) tt

abbrev pub hit : List ℕ → ℕ → ℕ → Bool
hit src k i = eqb k (get_or src i 0)

abbrev pub Spec : List ℕ → ℕ → ℕ → Type 0
Spec src k y = y ≡ tally (hit src k) (length src)

mod _ (src : List ℕ) (k : ℕ) (short : length src < 2 ^ 63)
    (bytes : (j : ℕ) → j < length src → get_or src j 0 < 2 ^ 8) (byte : k < 2 ^ 8) where
  abbrev total : ℕ → ℕ
  total = tally (hit src k)

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ length src)
        × (s.general rcx ≡ i) × (s.general rdx % 2 ^ 8 ≡ k) × i ≤ length src
    count : s.general rax ≡ total i
    source : (j : ℕ) → c 0 j ≡ get_or src j 0

  mod _ (e : Entry) (bounds : e.general rdi + length src < 2 ^ 64) where
    abbrev this : Job
    this = job code (call src k) (some (word size64 (total (length src)))) e

    tail : (fuel i : ℕ) (s : Registers) (c : Contents) → length src < i + fuel
        → Progress e i s c → From this 2 s c
    tail zero i s c fuel p = absurd (omega p.regs)
    tail (suc left) i s c fuel p =
        let regs = p.regs in
        run (λ done.
            let end : i ≡ length src = grind_qf in
            run (p.kept, p.count ∙ ap total end, tt),
          λ more.
            let enough : i < length src = grind_qf in
            within 0 i omega (
              tail left (i + 1) _ _ omega (record {
                kept = p.kept;
                regs = omega;
                count = rw (p.source i, regs.3, p.count, tally_step (hit src k) i)
                    (grind_qf only (tally_bound (hit src k) i, enough, short));
                source = p.source;
              })))

    abbrev Flags : ℕ → ℕ → Type 0
    Flags v i = View v (λ j. hit src k (i + j))

    abbrev weight : ℕ → ℕ
    weight v = ones 64 (bits v)

    -- Each of the four masks counts a disjoint 32-byte interval.
    batch : (i a b d h x : ℕ) → i + 128 ≤ length src → x ≡ total i
        → Flags a i → Flags b (i + 32) → Flags d (i + 64) → Flags h (i + 96)
        → (x + (((weight a + weight b) % 2 ^ 64 + (weight d + weight h) % 2 ^ 64) % 2 ^ 64)) % 2 ^ 64
            ≡ total (i + 128)
    batch i a b d h x room prefix first second third fourth =
        let f = hit src k in
        let ab : i + 32 + 32 ≡ i + 64 = omega in
        let ad : i + 64 + 32 ≡ i + 96 = omega in
        let ah : i + 96 + 32 ≡ i + 128 = omega in
        let e1 = add_mask f i a first in
        let e2 = rw ab at (add_mask f (i + 32) b second) in
        let e3 = rw ad at (add_mask f (i + 64) d third) in
        let e4 = rw ah at (add_mask f (i + 96) h fourth) in
        omega only (prefix, room, short, e1, e2, e3, e4, tally_bound f (i + 128))

    abbrev Broadcast : Registers → Type 0
    Broadcast s = (j : ℕ) → j < 32 → lane size8 j (s.vector 8) ≡ k

    advance : (i : ℕ) (s : Registers) (c : Contents)
        → i + 128 ≤ length src → Progress e i s c → Broadcast s
        → Flags (s.vector 0) i → Flags (s.vector 1) (i + 32)
        → Flags (s.vector 2) (i + 64) → Flags (s.vector 3) (i + 96)
        → ((t : Registers) → i + 128 + 128 ≤ length src
            → Progress e (i + 128) t c → Broadcast t → From this 0 t c)
        → From this 1 s c
    advance i s c room p wide first second third fourth go =
        let regs = p.regs in
        let next = batch i _ _ _ _ _ room p.count first second third fourth in
        run (λ more.
            go _ grind_qf (record {
              kept = p.kept; regs = omega; count = next; source = p.source;
            }) wide,
          λ done. tail (suc (length src)) (i + 128) _ _ omega (record {
              kept = p.kept; regs = omega; count = next; source = p.source;
            }))

    compare : (i : ℕ) (s : Registers) (c : Contents) (offset : ℕ)
        → Progress e i s c → Broadcast s → offset + 32 ≤ length src
        → let v = joined size8 32 λ j. c 0 (offset + j) in
          Flags (joined size8 32 λ j. mask size8 (eqb (lane size8 j (s.vector 8)) (lane size8 j v))) offset
    compare i s c offset p wide room j bound =
        rw (lane-joined size8 j 32 _ bound, sign_mask, wide j bound,
            lane-joined size8 j 32 _ bound, p.source, mod-eq_of_lt (bytes (offset + j) omega))

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents)
        → length src < i + fuel → i + 128 ≤ length src
        → Progress e i s c → Broadcast s → From this 0 s c
    blocks zero i s c fuel room p wide = absurd omega
    blocks (suc left) i s c fuel room p wide =
        let regs = p.regs in
        run (within 0 i omega (
          within 0 (i + 32) omega (
          within 0 (i + 64) omega (
          within 0 (i + 96) omega (
            advance i _ c room (record {
                kept = p.kept; regs = regs; count = p.count; source = p.source;
              }) wide
              (compare i s c i p wide omega)
              (compare i s c (i + 32) p wide omega)
              (compare i s c (i + 64) p wide omega)
              (compare i s c (i + 96) p wide omega)
              (λ t more. blocks left (i + 128) t c omega more))))))

  pub implements : Implements body (arguments src k) (some (unsigned size64)) (λ y _. Spec src k y)
  unfolding lane joined
  implements = record {
    result = total (length src);
    left = tt;
    is_valid = (omega (tally_bound (hit src k) (length src)), tt);
    is_allowed = refl;
    is_only = λ _ _ _ same. (same, refl);
    computes = begin omega λ e known.
        let h = known.passes in
        let base : e.general rdi + length src < 2 ^ 64 = omega in
        let start = sym (tally_start (hit src k)) in
        (λ small. tail e base (suc (length src)) 0 _ _ omega (record {
              kept = refl; regs = omega; count = start; source = λ _. refl;
            }),
          λ long. blocks e base (suc (length src)) 0 _ _ omega grind_qf (record {
              kept = refl; regs = omega; count = start; source = λ _. refl;
            })
            (λ j bound. simp (lane-joined) omega));
  }
"""


def bridge(kind, linked):
    """Bind the actual linked byte list, SysV layout and unique result in one theorem."""
    keys = parameters(kind)
    regs = KEYS[kind]
    args = " ".join(("src", *keys))
    params = "(src : List ℕ)" + (f" ({' '.join(keys)} : ℕ)" if keys else "")
    layout = "".join(
        f"\n  arg_{k} : e.general {r} % 2 ^ 8 ≡ {k}" for k, r in zip(keys, regs)
    )
    passed = "(h.alignment, h.frame, (omega h.stack_end, omega))"
    for key in reversed(keys):
        passed = f"(h.arg_{key}, {passed})"
    valid = "".join(f" → {k} < 2 ^ 8" for k in keys)
    small = "".join(f" valid_{k}" for k in keys)
    imports = ", ".join((*regs, "rdi", "rsi", "rsp", "size64"))
    return f"""from Prim.Native.Nat use ℕ, ◌%◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.Code use body
from Rattle.Linked use linked_bytes
from Rattle.Proof use arguments, call, implements, Spec
from RattleAssembly.Body use Implements, unsigned
from RattleAssembly.Calls use Entry, Passes
from RattleAssembly.State use {imports}
from RattleAssembly.Encoding use assemble
from native.List use get_or, length
from std.Bool use false
from std.List use List, [], ◌∷◌
from std.Option use some
from std.Path use refl, ◌≡◌
{shared.ENCODING}
pub record Layout (e : Entry) {params} : Type 0 where
  src_end : e.general rdi + length src < 2 ^ 64
  count : e.general rsi ≡ length src{layout}
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : {params}
    → length src < 2 ^ 63
    → ((j : ℕ) → j < length src → get_or src j 0 < 2 ^ 8){valid}
    → (assemble false body.code ≡ some [ {", ".join(map(str, linked))} ])
    × ((e : Entry) → Layout e {args} → Passes e (call {args}) 0 0)
    × Implements body (arguments {args}) (some (unsigned size64)) (λ i _. Spec {args} i)
bridge {args} size valid{small} = (encoding,
    (λ e h. ((omega h.src_end, omega), (h.count, {passed}))),
    implements {args} size valid{small})
"""


BINS = shared.UPSTREAM / "antt/target/release"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def assemble(out, kind):
    out.mkdir()
    shared.project(
        shared.UPSTREAM,
        out,
        {
            "Code": shared.code_module(instructions(kind)),
            "Export": shared.EXPORT,
            "Bytes": (proof.ROOT / "proof/synthesis/Bytes.antt").read_text(),
            "Proof": COUNT_PROOF if kind == COUNT else scanner(kind),
        },
    )
    normal = subprocess.check_output(
        [BINS / "antt", "nf", "--no-cache", "src/Export.antt", "octets"],
        cwd=out,
        text=True,
    )
    if not re.fullmatch(r"some\((?:[0-9]+∷)+\[\]\)", "".join(normal.split())):
        raise ValueError(f"Rattle refused {kind}: {normal[:120]}")
    code = bytes(map(int, re.findall(r"[0-9]+", normal)))
    (out / "code.bin").write_bytes(code)
    return code


RUST_API = r"""//! Pare byte scanners for Linux x86-64. Generated by pare_bytes_rattle.py.
//! Each search returns the slice length when there is no matching byte.

mod raw {
    unsafe extern "C" {
        pub(super) fn find_first_delim4(
            p: *const u8, n: usize, a: u8, b: u8, c: u8, d: u8
        ) -> usize;
        pub(super) fn find_first_non_ascii(p: *const u8, n: usize) -> usize;
        pub(super) fn count_byte(p: *const u8, n: usize, needle: u8) -> usize;
    }
}

// The slice provides the exact readable range for each SysV call.
#[inline]
pub fn find_first_delim4(src: &[u8], d0: u8, d1: u8, d2: u8, d3: u8) -> usize {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1"));
    unsafe { raw::find_first_delim4(src.as_ptr(), src.len(), d0, d1, d2, d3) }
}
#[inline]
pub fn find_first_non_ascii(src: &[u8]) -> usize {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1"));
    unsafe { raw::find_first_non_ascii(src.as_ptr(), src.len()) }
}
#[inline]
pub fn count_byte(src: &[u8], needle: u8) -> usize {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt"));
    unsafe { raw::count_byte(src.as_ptr(), src.len(), needle) }
}
"""


def rust_module(code):
    """A self-contained module. The test binary links this exact source."""
    parts = [RUST_API]
    for kind, octets in code.items():
        rows = [
            ".byte " + ", ".join(map(str, octets[i : i + 16]))
            for i in range(0, len(octets), 16)
        ]
        parts.append(f"""
core::arch::global_asm!(r#"
.text
.p2align 6
.globl {kind}
.hidden {kind}
.type {kind}, @function
{kind}:
{chr(10).join(rows)}
.size {kind}, .-{kind}
"#);
""")
    return "".join(parts)


def checked(cwd, log, command, expected=0):
    res = subprocess.run(
        command,
        check=False,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=dict(os.environ, ANTT_CACHE_DIR=str(cwd / "cache")),
    )
    log.write_text(res.stdout)
    if res.returncode != expected:
        raise RuntimeError(
            f"{log} exit {res.returncode}, expected {expected}\n{res.stdout[:1800]}"
        )
    return res.stdout


def certify(out, kind, found):
    (out / "src/Linked.antt").write_text(shared.linked_module(found.code))
    (out / "src/Bridge.antt").write_text(bridge(kind, found.code))
    # A new private cache each time, then independent replay of every exported term.
    cache = out / "cache"
    cache.mkdir()
    front = checked(out, out / "antt.log", [BINS / "antt", "check", "src"])
    for name in ("Proof", "Bridge", "Bytes"):
        if not re.search(
            rf"src/{name}\.antt: [1-9]\d* declaration\(s\) admitted, 0 rejected, 0 with holes",
            front,
        ):
            raise AssertionError(f"missing complete {name} proof for {kind}")
    log = checked(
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
        r'content hash of the statement of "Rattle.Bridge.bridge": ([0-9a-f]{64})', log
    )
    if not statement or not all(
        term in log
        for term in ("kernel: new", "kernel: proved", "axioms: none", "\npassed")
    ):
        raise AssertionError(f"missing dual axiom-free verdict for {kind}")
    return {
        "symbol": kind,
        "bytes": len(found.code),
        "elf_offset": found.offset,
        "code_sha256": digest(found.code),
        "statement": statement[1],
        "proof_sha256": digest((cache / "Rattle.Proof.oantt").read_bytes()),
        "bridge_sha256": digest((cache / "Rattle.Bridge.oantt").read_bytes()),
        "axioms": [],
    }


def mutations(kind):
    """Mutate well-formed instructions. Prove against the unchanged functional spec."""
    if kind == COUNT:
        yield "needle", "implements", {"vmovd 8 rdx": "vmovd 8 rcx"}
        # Pure permutation preserves a sum. Duplicate a chunk, omitting the last.
        yield (
            "coverage",
            "blocks",
            {"indexed rdi rcx size8 96": "indexed rdi rcx size8 64"},
        )
        yield "mask", "advance", {"vpmovmsk size8 r11 3": "vpmovmsk size8 r11 2"}
        yield "popcnt", "advance", {"popcnt r8 (reg r8)": "tzcnt r8 (reg r8)"}
        yield "tail", "tail", {"setcc equal r11": "setcc not_equal r11"}
    else:
        if kind == ONE:
            yield "needle", "implements", {"vmovd 8 rdx": "vmovd 8 rcx"}
            yield "tail", "singles", {"cmp_low size8 r10 (reg rdx)": "cmp_low size8 r10 (reg rcx)"}
            yield "overlap", "windows", {"sub rax (imm 32)": "sub rax (imm 31)"}
            yield "cleanup", "windows", {"vpmovmsk size8 r10 7": "vpmovmsk size8 r10 0"}
        elif kind == THREE:
            yield "delimiter", "implements", {"vmovd 10 r8": "vmovd 10 rcx"}
            yield "tail", "singles", {"cmp_low size8 r10 (reg r8)": "cmp_low size8 r10 (reg rcx)"}
        elif kind == DELIM:
            yield "delimiter", "implements", {"vmovd 11 r9": "vmovd 11 r8"}
            yield (
                "tail",
                "singles",
                {"cmp_low size8 r10 (reg r9)": "cmp_low size8 r10 (reg r8)"},
            )
        else:
            yield "window", "windows", {"vpmovmsk size8 r10 7": "vpmovmsk size8 r10 0"}
            yield "overlap", "windows", {"sub rax (imm 32)": "sub rax (imm 31)"}
            yield "threshold", "singles", {"cmp r10 (imm 128)": "cmp r10 (imm 127)"}
            yield "tail", "singles", {"inc rax": "dec rax"}
        a, b = "vpmovmsk size8 r10 0", "vpmovmsk size8 r10 1"
        yield "order", "pinpoint", {a: b, b: a}
        yield "mask", "check", {"vpmovmsk size8 r10 4": "vpmovmsk size8 r10 0"}
        yield "pinpoint", "finish", {"tzcnt r10 (reg r10)": "popcnt r10 (reg r10)"}


def reject(out, name, target, changed, module):
    """Require both a surface refusal and a kernel type error in the intended theorem."""
    theorem = "Bridge" if module == "Linked" else "Proof"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        d = Path(tmp)
        shutil.copyfile(out / "antt-project.json", d / "antt-project.json")
        shutil.copytree(out / "src", d / "src")
        (d / f"src/{module}.antt").write_text(changed)
        front = checked(
            d,
            out / f"{name}.antt.log",
            [BINS / "antt", "check", "--no-advice", f"src/{theorem}.antt"],
            1,
        )
        reason = re.search(
            rf"(TypeMismatch|TacticRefused|NoProofFound|RewriteNoOccurrence): .*?in `{target}`",
            front,
        )
        if not reason:
            raise AssertionError(f"wrong surface rejection for {name}\n{front[:900]}")

        # Replay original terms with *only* the changed definition substituted.
        # For semantic mutants exclude Bridge: a byte mismatch would be insufficient.
        terms = d / "terms"
        terms.mkdir()
        for obj in (out / "cache").glob("*.oantt"):
            if module == "Code" and obj.name == "Rattle.Bridge.oantt":
                continue
            if obj.name == f"Rattle.{module}.oantt":
                obj = d / "cache" / obj.name
            os.link(obj, terms / obj.name)
        # --kernel both stops at the first rejection. Exercise proved separately too.
        for mode in ("both", "proved"):
            core = checked(
                d,
                out / f"{name}.{mode}.log",
                [BINS / "antt-core", "--kernel", mode, *shared.CORE_ARGS, terms],
                1,
            )
            expected = "new" if mode == "both" else "proved"
            if f"kernel: {expected}" not in core or not re.search(
                rf"TypeMismatch: in the check of `Rattle\.{theorem}\.{target}(?:\.|`)",
                core,
            ):
                raise AssertionError(
                    f"wrong core rejection for {name} {mode}\n{core[:900]}"
                )
        return {
            "name": name,
            "target": target,
            "antt": reason[1],
            "both": "TypeMismatch",
            "proved": "TypeMismatch",
        }


def controls(out, kind, elf, found):
    results = []
    ops = instructions(kind)
    for name, target, changes in mutations(kind):
        for site in changes:
            if sum(op.count(site) for op in ops) != 1:
                raise AssertionError(f"non-unique mutation site {site}")
        pattern = re.compile("|".join(map(re.escape, changes)))
        changed = shared.code_module(
            [pattern.sub(lambda m, edits=changes: edits[m[0]], op) for op in ops]
        )
        result = reject(out, name, target, changed, "Code")
        results.append(dict(result, edits=changes))

    # Never execute a damaged binary. Re-read the flipped byte through the ELF parser.
    damaged = bytearray(elf)
    damaged[found.offset + len(found.code) - 1] ^= 1
    linked = kernel.extract(bytes(damaged), kind.encode(), len(found.code)).code
    if linked == found.code:
        raise AssertionError("missed the symbol")
    result = reject(out, "elf-byte", "encoding", shared.linked_module(linked), "Linked")
    results.append(dict(result, edits={"last byte": "xor 1"}))
    return results


def prove_algebra(out):
    """Independent QF_BV checks. Save each negated claim for direct Z3 replay."""
    out.mkdir()
    results = {}

    def prove(name, claim):
        solver = z3.SolverFor("QF_BV")
        solver.set(timeout=30000)
        solver.add(z3.Not(claim))
        (out / f"{name}.smt2").write_text(solver.to_smt2())
        status = solver.check()
        if status != z3.unsat:
            why = solver.model() if status == z3.sat else solver.reason_unknown()
            raise AssertionError(f"{name}: {status}, {why}")
        results[name] = str(status)

    def msb(byte):
        return z3.Extract(7, 7, byte) == 1

    def cmp(a, b):
        return z3.If(a == b, z3.BitVecVal(255, 8), z3.BitVecVal(0, 8))

    def mask(lanes):
        return z3.Concat(*(z3.Extract(7, 7, b) for b in reversed(lanes)))

    x, y, z, w = z3.BitVecs("x y z w", 8)
    raw = z3.BitVecs("rdx rcx r8 r9", 64)
    keys = [z3.Extract(7, 0, r) for r in raw]
    a, b, c, d = [cmp(x, z3.Extract(7, 0, z3.Extract(31, 0, r))) for r in raw]
    prove("delimiter", msb((a | b) | (c | d)) == z3.Or(*(x == k for k in keys)))
    prove(
        "ascii",
        msb((x | y) | (z | w)) == z3.Or(*(z3.UGE(t, 128) for t in (x, y, z, w))),
    )
    prove("sign_union", msb(x | y) == z3.Or(msb(x), msb(y)))

    # Arbitrary masks cover both raw ASCII inputs and the equality flags.
    masks = z3.BitVecs("m0 m1 m2 m3", 32)
    m0, m1, m2, m3 = masks
    prove("skip_128", ((m0 | m1) | (m2 | m3) == 0) == z3.And(*(m == 0 for m in masks)))

    def ctz(v):
        pos = z3.BitVecVal(v.size(), 8)
        for j in reversed(range(v.size())):
            pos = z3.If(z3.Extract(j, j, v) == 1, z3.BitVecVal(j, 8), pos)
        return pos

    answer = z3.BitVecVal(128, 8)
    for j in reversed(range(4)):
        answer = z3.If(masks[j] != 0, 32 * j + ctz(z3.ZeroExt(32, masks[j])), answer)
    prove("address_order", answer == ctz(z3.Concat(m3, m2, m1, m0)))

    lanes = [z3.BitVec(f"x{i}", 8) for i in range(32)]
    packed = z3.ZeroExt(32, mask([cmp(keys[0], t) for t in lanes]))
    population = sum(z3.ZeroExt(63, z3.Extract(j, j, packed)) for j in range(64))
    scalar = sum(
        z3.If(t == keys[0], z3.BitVecVal(1, 64), z3.BitVecVal(0, 64)) for t in lanes
    )
    prove("popcnt", population == scalar)
    i, n, acc, a, b, c, d = z3.BitVecs("i n acc a b c d", 64)
    prove(
        "tally_128",
        z3.Implies(
            z3.And(
                z3.ULE(acc, i),
                z3.ULE(i, n),
                z3.ULT(n, 1 << 63),
                z3.ULE(i + 128, n),
                *(z3.ULE(t, 32) for t in (a, b, c, d)),
            ),
            z3.And(
                z3.ULE(acc, acc + ((a + b) + (c + d))),
                z3.ULE(acc + ((a + b) + (c + d)), i + 128),
            ),
        ),
    )
    return results


def proof_report(out, meta):
    rows = [
        "# Pare AVX2 byte kernels",
        "",
        (
            "All three linked functions passed `antt check src` and `antt-core --kernel both` "
            f"(new and proved), with `axioms: none`. Artifacts are in `{out}`."
        ),
        "",
        "## Proofs and linked bytes",
        "",
        (
            "The two search specifications require a result at most the slice length, "
            "no earlier matching byte, and a match at any in-bounds result. The counter "
            "equals a scalar sum of equality indicators over the whole slice. "
            "Each proof covers the empty slice, guarded vector loads, scalar cleanup, "
            "and a 64-bit result for valid bytes and lengths below 2⁶³."
        ),
        "",
        (
            "The proof relates a Rattle instruction list to that specification. "
            "The bridge theorem includes the linked byte literal and SysV argument layout. "
            "`tools/kernel.py` extracted identical bytes from the executable used for timing."
        ),
        "",
        "| Symbol | Bytes | ELF offset | SHA-256 of symbol |",
        "|---|---:|---:|---|",
    ]
    for item in meta["kernels"]:
        rows.append(
            f"| `{item['symbol']}` | {item['bytes']} | {item['elf_offset']} | "
            f"`{item['code_sha256']}` |"
        )
    for item in meta["kernels"]:
        rows += [
            "",
            f"### `{item['symbol']}`",
            "",
            f"- Bridge statement hash from AnTT Core `{item['statement']}`",
            f"- SHA-256 of `Rattle.Proof.oantt` `{item['proof_sha256']}`",
            f"- SHA-256 of `Rattle.Bridge.oantt` `{item['bridge_sha256']}`",
        ]
    rows += [
        "",
        "## Independent checks",
        "",
        (
            f"Z3 {meta['z3']} returned `unsat` for the negations of all "
            f"{len(meta['lemmas'])} bit-vector lemmas in `smt/` "
            f"({', '.join(meta['lemmas'])}). These checks supply no axioms to AnTT."
        ),
        "",
        (
            "Each instruction mutation was checked against the original functional proof, "
            "without the encoding theorem. For counting, reordering vectors preserves "
            "the sum, so the coverage mutation duplicates one load and omits another. "
            "For each ELF control the last byte of the symbol "
            "was flipped in a copy of the executable and extracted again for the encoding proof. "
            "AnTT Core replayed the original proof terms with only the changed module "
            "replaced. Its dual mode stops on the first refusal, so the proved kernel "
            "also ran separately. All rows below were rejected."
        ),
        "",
        "| Kernel | Mutation | Refused declaration | antt | Core new / proved |",
        "|---|---|---|---|---|",
    ]
    for item in meta["kernels"]:
        for r in item["controls"]:
            rows.append(
                f"| `{item['symbol']}` | {r['name']} | `{r['target']}` | "
                f"{r['antt']} | {r['both']} / {r['proved']} |"
            )
    rows += [
        "",
        "## Reproduction and scope",
        "",
        f"- Simd-bridge base `{meta['head']}` and Rattle `{meta['rattle']}`",
        f"- Executable SHA-256 `{meta['elf_sha256']}`",
        f"- Standalone Rust module SHA-256 `{meta['module_sha256']}`",
        (
            "- Load the generated `pare_bytes.rs` as `mod pare_bytes;` on Linux x86-64. "
            "The benchmark imports this same module. A new executable needs its own ELF check."
        ),
        (
            "- The run directory contains the generated AnTT projects, checker logs, "
            "proof caches, Rust harness, linked disassembly and "
            "`verification.json` with checker and source digests and exact mutations."
        ),
        (
            "- The trusted boundary includes the Rattle x86 model, native extensions "
            "(`nat,char,string`), ELF metadata, CPU support (AVX2, BMI1 and POPCNT), "
            "and Rust caller preconditions. The Rust baselines and timing ratios are empirical."
        ),
        "",
        "```sh",
        "cd /path/to/simd-bridge",
        'export PATH="$HOME/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"',
        "export RUSTUP_TOOLCHAIN=nightly-2026-08-15",
        "python -B tools/pare_bytes_rattle.py",
        "```",
        "",
    ]
    return "\n".join(rows)


def verify(out: Path, benchmark: bool = True) -> str:
    """Build all three functions into one ELF, proving it before executing it."""
    from concurrent.futures import ThreadPoolExecutor

    from test_pare_bytes_rattle import build_native, measure_native

    out = out.resolve()
    if out.is_relative_to(proof.ROOT) and not out.is_relative_to(proof.ROOT / "target"):
        raise ValueError("choose an artifact directory outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"expected a fresh output directory: {out}")
    print(f"Artifacts in {out}", flush=True)
    lemmas = prove_algebra(out / "smt")
    code = {kind: assemble(out / kind, kind) for kind in KINDS}
    module = out / "pare_bytes.rs"
    module.write_text(rust_module(code))
    exe = build_native(out)
    elf = exe.read_bytes()

    def check(kind):
        found = kernel.extract(elf, kind.encode(), len(code[kind]))
        if found.code != code[kind]:
            raise ValueError(f"linked {kind} differs from Rattle assembly")
        data = certify(out / kind, kind, found)
        data["controls"] = controls(out / kind, kind, elf, found)
        print(
            f"{kind} {data['bytes']} B, axioms: none, "
            f"{len(data['controls'])} negative controls rejected",
            flush=True,
        )
        return data

    with ThreadPoolExecutor(max_workers=3) as pool:
        kernels = list(pool.map(check, KINDS))
    sources = [
        "tools/pare_bytes_rattle.py",
        "tools/test_pare_bytes_rattle.py",
        "proof/synthesis/Bytes.antt",
        "tools/kernel.py",
        "tools/pare_series_rattle.py",
    ]
    meta = {
        "head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=proof.ROOT
        ).strip(),
        "rattle": proof.REV,
        "elf_sha256": digest(elf),
        "module_sha256": digest(module.read_bytes()),
        "z3": z3.get_version_string(),
        "lemmas": lemmas,
        "kernels": kernels,
        "sources": {path: digest((proof.ROOT / path).read_bytes()) for path in sources},
        "checkers": {
            name: digest((BINS / name).read_bytes()) for name in ("antt", "antt-core")
        },
    }
    (out / "verification.json").write_text(json.dumps(meta, indent=2) + "\n")
    if exe.read_bytes() != elf:
        raise AssertionError("executable changed after proof")
    native = measure_native(out, benchmark)
    report = proof_report(out, meta) + "\n" + native
    (out / "report.md").write_text(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="fresh directory for proof and test artifacts"
    )
    parser.add_argument(
        "--report", type=Path, default=Path("/tmp/pare-phase1/bytes_report.md")
    )
    args = parser.parse_args()
    report = args.report.resolve()
    if report.is_relative_to(proof.ROOT) and not report.is_relative_to(proof.ROOT / "target"):
        parser.error("choose a report path outside the repository")
    report.parent.mkdir(parents=True, exist_ok=True)
    out = args.out or Path(tempfile.mkdtemp(prefix="bytes-", dir=report.parent))
    summary = verify(out)
    report.write_text(summary)
    print(summary)
    print(f"Report saved to {report}")


if __name__ == "__main__":
    main()
