"""Wave 7 machine-code families and linked AnTT proofs for pare-tune."""

import argparse
import importlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pare_bytes_rattle as scans
import pare_cert_archive as archive
import pare_cert_store as store
import pare_tune as tune
import pare_series_rattle as shared
import pare_wave3_rattle as wave3
import pare_wave6_rattle as old

ONE, TWO = old.KINDS
DELIM = scans.ONE
COUNT = "count_nibble_lut"
KINDS = (ONE, TWO, COUNT)
FAMILIES = (*KINDS, DELIM)
ROOT = old.ROOT
SIZE = {**old.SIZE, COUNT: 32}


def abi(kind):
    if kind == DELIM:
        return wave3.identity(kind, scans)[1]
    return old.abi(ONE if kind == COUNT else kind)


def narrow(ops):
    return [f"narrow ({op})" for op in ops]


def setup(kind, xmm=False):
    rows = [f"narrow (vmov {8+k//16} (vaddress (at rdx {k})))" for k in range(0, SIZE[kind], 16)]
    if xmm:
        return rows + [
            "mov r8 (imm 15)",
            "vmovd 6 r8",
            "narrow (vxor size8 7 7 (vreg 7))",
            "narrow (vpshufb 6 6 (vreg 7))",
        ]
    return (
        rows
        + [f"vinsert {r} {r} {r}" for r in range(8, 8 + len(rows))]
        + ["mov r8 (imm 15)", "vmovd 6 r8", "vpbroadcast size8 6 (vreg 6)", "vxor size8 7 7 (vreg 7)"]
    )


def classify(kind, index="rax", offset=0, dst=3, shift_first=True):
    ops = [
        f"vmov 0 (vaddress (indexed rdi {index} size8 {offset}))",
        "vpsrl size16 2 0 4",
        "vand size8 1 0 (vreg 6)",
        "vand size8 2 2 (vreg 6)",
        f"vpshufb {dst} 8 (vreg 1)",
        "vpshufb 4 9 (vreg 2)",
        f"vand size8 {dst} {dst} (vreg 4)",
    ]
    if not shift_first:
        ops[1], ops[2] = ops[2], ops[1]
    if kind == TWO:
        ops += [
            "vpshufb 4 10 (vreg 1)",
            "vpshufb 5 11 (vreg 2)",
            "vand size8 4 4 (vreg 5)",
            f"vor size8 {dst} {dst} (vreg 4)",
        ]
    return ops


def mask(v, reg="r8"):
    return [f"vpcmpeq size8 {v} {v} (vreg 7)", f"vpmovmsk size8 {reg} {v}", f"narrow (not {reg})"]


def short_path(kind):
    # Rattle's byte broadcast is YMM-only. A shuffle by zeros splats the
    # low byte inside XMM without ever writing an upper half.
    if kind == DELIM:
        init = ["vmovd 8 rdx", "narrow (vxor size8 7 7 (vreg 7))", "narrow (vpshufb 8 8 (vreg 7))"]
        body = narrow(["vpcmpeq size8 3 8 (vaddress (indexed rdi rax size8 0))", "vpmovmsk size8 r8 3"])
    else:
        init = setup(kind, True)
        body = narrow(classify(kind) + mask(3)[:2]) + ["xor r8 (imm 65535)"]
    return [
        "label 10",
        *init,
        "label 11",
        *body,
        "test r8 r8",
        "jcc not_equal 12",
        "add rax (imm 16)",
        "cmp rax (reg rsi)",
        "jcc above_or_equal 13",
        "mov rax (reg rsi)",
        "sub rax (imm 16)",
        "jmp 11",
        "label 12",
        "tzcnt r8 (reg r8)",
        "add rax (reg r8)",
        "label 13",
        "ret",
    ]


def search(kind, unroll=2, shift_first=True, layout="compact"):
    if unroll not in (1, 2, 4) or layout not in ("compact", "peel", "inline"):
        raise ValueError("unsupported loop shape")
    original = old.instructions(kind)
    scalar = original[original.index("label 2") : -3]
    scalar = [op.replace("equal 5", "equal 13") for op in scalar]
    prefix = ["mov rax (imm 0)", "cmp rsi (imm 32)", "jcc below 14"]
    small = ["label 14", "cmp rsi (imm 16)", "jcc below 2"] + short_path(kind) + scalar
    width = 32 * unroll
    windows = original[original.index("label 8") : original.index("label 2")]
    if unroll == 1:
        main = []
    else:
        # The combined mask is only an absence test. On hit, reuse the
        # single-window path starting at the first byte of this block.
        windows.insert(windows.index("cmp rax (reg rsi)"), "label 9")
        main = [f"cmp rsi (imm {width})", "jcc below 8", "label 0"]
        for lane in range(unroll):
            main += classify(kind, "rax", 32 * lane, 12 + lane, shift_first)
        main += ["vor size8 12 12 (vreg 13)"]
        if unroll == 4:
            main += ["vor size8 14 14 (vreg 15)", "vor size8 12 12 (vreg 14)"]
        main += [
            *mask(12, "r9"),
            "test r9 r9",
            "jcc not_equal 8",
            f"add rax (imm {width})",
            f"lea r11 (at rax {width})",
            "cmp rsi (reg r11)",
            "jcc above_or_equal 0",
            "jmp 9",
        ]
    if layout == "peel" and main:
        # Keep the common 32..64 byte call on the fall-through path.
        check = windows.index("jcc above_or_equal 8")
        windows[check] = "jcc above 15"
        main = ["label 15", f"lea r11 (at rax {width})", "cmp rsi (reg r11)", "jcc below 8"] + main[2:]
        main, windows = windows, main
    elif layout == "compact" and main:
        main[1] = "jcc above_or_equal 0"
        main, windows = main[:2] + windows, main[2:]
    return prefix + setup(kind) + main + windows + ["label 5", "vzeroupper", "ret"] + small


def peeled(kind, unroll=2):
    ops = search(kind, unroll, layout="peel")
    for amount in (16, 32):
        i = ops.index(f"sub rax (imm {amount})")
        ops[i - 1 : i + 1] = [f"lea rax (at rsi {2**64-amount})"]
    # Hoist the empty check and use a single conditional back edge.
    ops.insert(ops.index("label 2") + 3, "label 16")
    return ops[:-1] + ["cmp rax (reg rsi)", "jcc below 16", "ret"]


def fallthrough(kind, window=True):
    ops = peeled(kind)
    # XOR already set ZF. Return immediately on the exact 16-byte miss.
    ops.pop(ops.index("xor r8 (imm 65535)") + 1)
    end = ops.index("jcc above_or_equal 13")
    ops[end : end + 1] = ["jcc below 18", "ret", "label 18"]
    if window:
        end = ops.index("jcc above_or_equal 5")
        ops[end : end + 1] = ["jcc below 17", "vzeroupper", "ret", "label 17"]
        j = ops.index("label 5")
        del ops[j : j + 3]
    return ops


def xor_window(kind):
    ops = fallthrough(kind, window=False)
    i = ops.index("narrow (not r8)")
    ops[i : i + 2] = ["narrow (xor r8 (imm 4294967295))"]
    return ops


def delimiter(limit=True):
    ops = scans.instructions(DELIM)
    ops[1:1] = ["cmp rsi (imm 32)", "jcc below 14"]
    if limit:
        ops[ops.index("label 0") : ops.index("label 0")] = ["mov rcx (reg rsi)", "sub rcx (imm 128)"]
        at = ops.index("lea r11 (at rax 128)")
        ops[at : at + 2] = ["cmp rcx (reg rax)"]
    # Keep the cleanup after a YMM block separate from the pure scalar path.
    return (
        ops
        + ["label 14", "cmp rsi (imm 16)", "jcc below 15"]
        + short_path(DELIM)
        + [
            "label 15",
            "cmp rax (reg rsi)",
            "jcc above_or_equal 13",
            "label 16",
            "cmp_low size8 rdx (mem (indexed rdi rax size8 0))",
            "jcc equal 13",
            "inc rax",
            "cmp rax (reg rsi)",
            "jcc below 16",
            "ret",
        ]
    )


def count(unroll=1, sad=False):
    # SAD reduces eight 0/1 bytes per qword every iteration, so there is
    # no byte counter overflow even for arbitrarily large input slices.
    if unroll not in (1, 2):
        raise ValueError("unsupported count stride")
    width = 32 * unroll
    ops = ["mov rax (imm 0)", "mov rcx (imm 0)", f"cmp rsi (imm {width})", "jcc below 2", *setup(COUNT)]
    if sad:
        ops += ["vxor size8 12 12 (vreg 12)", "vpcmpeq size8 13 7 (vreg 7)"]
    ops.append("label 0")
    for lane in range(unroll):
        ops += classify(COUNT, "rcx", 32 * lane)
        reg = f"r{8+lane}"
        if sad:
            ops += [
                "vpcmpeq size8 3 3 (vreg 7)",
                "vpsub size8 3 3 (vreg 13)",
                "vpsadbw 3 3 (vreg 7)",
                "vpadd size64 12 12 (vreg 3)",
            ]
        else:
            ops += [*mask(3, reg), f"popcnt {reg} (reg {reg})", f"add rax (reg {reg})"]
    ops += [
        f"add rcx (imm {width})",
        f"lea r11 (at rcx {width})",
        "cmp rsi (reg r11)",
        "jcc above_or_equal 0",
    ]
    if sad:
        ops += [
            "vextract 1 12",
            "narrow (vpadd size64 1 1 (vreg 12))",
            "narrow (vpshufd 2 1 78)",
            "narrow (vpadd size64 1 1 (vreg 2))",
            "vmovq_out rax 1",
        ]
    original = old.instructions(ONE)
    scalar = original[original.index("label 2") : original.index("jcc not_equal 5")]
    return (
        ops
        + ["vzeroupper"]
        + [op.replace("rax", "rcx") for op in scalar]
        + ["jcc equal 4", "inc rax", "label 4", "inc rcx", "jmp 2", "label 5", "ret"]
    )


def variants(kind):
    if kind == COUNT:
        yield "popcnt1", 32, count()
        yield "popcnt2", 64, count(2)
        yield "sad1", 32, count(sad=True)
        yield "sad2", 64, count(2, sad=True)
    elif kind == DELIM:
        yield "original", 128, scans.instructions(kind)
        yield "xmm", 128, delimiter(False)
        yield "limit", 128, delimiter()
    else:
        yield "original", 32, old.instructions(kind)
        yield "xmm1", 32, search(kind, 1)
        for n in ([2, 4] if kind == ONE else [2]):
            yield f"xmm{n}", 32 * n, search(kind, n)
            yield f"low{n}", 32 * n, search(kind, n, False)
            yield f"inline{n}", 32 * n, search(kind, n, layout="inline")
            yield f"peel{n}", 32 * n, search(kind, n, layout="peel")
            yield f"lea{n}", 32 * n, peeled(kind, n)
        yield "short", 64, fallthrough(kind, window=False)
        yield "both", 64, fallthrough(kind)
        yield "xor", 64, xor_window(kind)


def timing(kind):
    from test_pare_wave7_rattle import harness

    code = harness(kind).split("fn main()")[0] + r"""
#[inline(never)]
fn sample(f: Leaf, a: &[u8], t: &[u8], reps: usize) -> f64 {
    time(reps, &mut || call(f, black_box(a), black_box(t)))
}

fn main() {
    let leaves: &[Leaf] = &[@LEAVES@];
    for &f in leaves { differential(f); }
    let mut t = [0; SIZE];
    if SIZE != 0 {
        for b in 0usize..128 {
            if b < 32 || b == 38 || b == 60 || b == 127 {
                t[b & 15] |= 1 << (b >> 4);
                t[16 + (b >> 4)] = 1 << (b >> 4);
            }
        }
    }
    for n in [@LENGTHS@] {
        let mut storage: Vec<_> = words(n+64, 391).iter().map(|&x| {
            let b = x as u8;
            if !COUNT && (b < 32 || b == 38 || b == 60 || b == 127) { b'A' } else { b }
        }).collect();
        let a = &*aligned(&mut storage, n);
        let answer = reference(a, &t);
        for &f in leaves { assert_eq!(call(f, a, &t), answer); }
        let reps = (24_000_000/n).clamp(16, 400_000);
        for (i, &f) in leaves.iter().enumerate().skip(1) {
            let base = leaves[0];
            sample(base, a, &t, reps);
            sample(f, a, &t, reps);
            print!("{i} {n}");
            for round in 0..@ROUNDS@ {
                let run = |g| sample(g, a, &t, reps);
                let (x,y) = if round%2 == 0 { (run(base), run(f)) }
                            else { let y = run(f); (run(base), y) };
                print!(" {x:.7},{y:.7}");
            }
            println!();
            @SCALAR@
        }
    }
}
"""
    scalar = r"""
            if n <= 31 {
                assert_eq!(native(a), answer);
                print!("s{i} {n}");
                for round in 0..@ROUNDS@ {
                    let scalar = || time(reps, &mut || native(black_box(a)));
                    let simd = || sample(f, a, &t, reps);
                    let (x,y) = if round%2 == 0 { (scalar(), simd()) }
                                else { let y = simd(); (scalar(), y) };
                    print!(" {x:.7},{y:.7}");
                }
                println!();
            }"""
    return code.replace("@SCALAR@", scalar if kind in old.KINDS else "")


def count_proof():
    common = old.proof(ONE)
    return (
        common.split("  abbrev pub Spec")[0]
        .replace("r8, rax,", "rcx, rax,")
        .replace(
            "from Rattle.Bytes use First, Free, advance, bits, clear, exact, fired, first, first_spec, skip, unique, window",
            "from Rattle.Bytes use add_mask, tally, tally_bound, tally_start, tally_step, window",
        )
        .replace("from std.Path use refl", "from std.Path use ap, refl, ◌∙◌")
        + COUNT_PROOF
    )


COUNT_PROOF = """  abbrev total : ℕ → ℕ
  total = tally hit

  abbrev pub Spec : ℕ → Type 0
  Spec i = i ≡ tally hit (length src)

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ length src)
        × (s.general rcx ≡ i) × (i ≤ length src) × (s.general rdx ≡ e.general rdx)
    source : (j : ℕ) → c 0 j ≡ at j
    lut_at : (j : ℕ) → c 1 j ≡ table j
    count : s.general rax ≡ total i

  mod _ (e : Entry) (base : e.general rdi + length src < 2 ^ 64)
      (end_table : e.general rdx + 32 < 2 ^ 64)
      (valid : (j : ℕ) → j < length src → at j < 2 ^ 8)
      (valid_table : (j : ℕ) → j < 32 → table j < 2 ^ 8)
      (small : length src < 2 ^ 63) where
    abbrev this : Job
    this = job code call (some (word size64 (total (length src)))) e

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → length src < i + fuel
        → Progress e i s c → From this 2 s c
    singles zero i s c fuel p = absurd (omega p.regs)
    singles (suc left) i s c fuel p =
        let regs = p.regs in
        run (λ end.
            let last : i ≡ length src = grind_qf in
            run (p.kept, p.count ∙ ap total last, tt),
          λ more.
            let room : i < length src = grind_qf in
            let fit = valid i room in
            let src_i = p.source i in
            let low = bit_and-two-pow-sub-one 4 (c 0 i) in
            let bound = tally_bound hit i in
            let step = tally_step hit i in
            within 0 i omega (
              within 1 (0 + at i % 16) omega (
              within 1 (16 + at i / 16) omega (
              λ miss.
                let no : eqb (value (at i)) 0 ≡ true = simp p.lut_at at miss in
                run (singles left (i + 1) _ _ omega (record {
                  kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at;
                  count = grind_qf (p.count)
                })),
              λ found.
                let yes : hit i ≡ true = grind_qf only (simp p.lut_at at found) in
                run (singles left (i + 1) _ _ omega (record {
                  kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at;
                  count = grind_qf (p.count)
                }))))))

    record Tables (s : Registers) : Type 0 where
      m : s.vector 6 ≡ low_mask
      z : (j : ℕ) → j < 32 → byte (s.vector 7) j ≡ 0
      lo : s.vector 8 ≡ row table 0
      hi : s.vector 9 ≡ row table 16

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents)
        → length src < i + fuel → i + 32 ≤ length src → Progress e i s c → Tables s → From this 0 s c
    blocks zero i s c fuel room p key = absurd omega
    blocks (suc left) i s c fuel room p key =
        let regs = p.regs in
        let v = joined size8 32 (λ j. c 0 (i + j)) in
        let load : (j : ℕ) → j < 32 → byte v j ≡ at (i + j) =
            λ j h. rw (lane-joined size8 j 32 _ h, p.source) (omega (valid (i + j) omega)) in
        let x = plane v (row table 0) (row table 16) in
        let correct = invert x (s.vector 7) (window hit i) key.z
            (λ j h. rw (classify v table 0 j h (λ a b. valid_table _ omega), load j h)) in
        let step = add_mask hit i _ (view (window hit i)) in
        let bound = tally_bound hit (i + 32) in
        run (within 0 i omega (
          λ more. blocks left (i + 32) _ _ omega grind_qf (record {
              kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at;
              count = rw (key.m, key.lo, key.hi, correct, p.count) omega })
              (record { m = key.m; z = key.z; lo = key.lo; hi = key.hi }),
          λ done. singles left (i + 32) _ _ omega (record {
              kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at;
              count = rw (key.m, key.lo, key.hi, correct, p.count) omega })))

  pub implements : length src < 2 ^ 63
      → ((j : ℕ) → j < length src → at j < 2 ^ 8)
      → ((j : ℕ) → j < 32 → table j < 2 ^ 8)
      → Implements body arguments (some (unsigned size64)) (λ y _. Spec y)
  unfolding lane
  implements size valid valid_table =
      record {
        result = total (length src);
        left = tt;
        is_valid = (omega (tally_bound hit (length src)), tt);
        is_allowed = refl;
        is_only = λ y _ _ h. (h, refl);
        computes = begin omega λ e known.
            let h = known.passes in
            let base : e.general rdi + length src < 2 ^ 64 = omega in
            let end_table : e.general rdx + 32 < 2 ^ 64 = omega in
            (λ short. singles e base end_table valid valid_table size (suc (length src)) 0 _ _ omega
                (record { kept = refl; regs = omega; source = λ _. refl; lut_at = λ _. refl;
                          count = omega (tally_start hit) }),
              λ long. within 1 0 omega (within 1 16 omega (
                blocks e base end_table valid valid_table size (suc (length src)) 0 _ _ omega grind_qf
                (record { kept = refl; regs = omega; source = λ _. refl; lut_at = λ _. refl;
                          count = omega (tally_start hit) })
                (record { m = refl; z = λ j b. rw (lane-joined size8 j 32 _ b, bit_xor_self);
                          lo = duplicate table 0; hi = duplicate table 16 }))));
      }
"""


def instructions(kind):
    if kind == COUNT:
        return count()
    if kind not in old.KINDS:
        raise ValueError(f"no Wave 7 proof for {kind}")
    return xor_window(kind) if kind == TWO else fallthrough(kind, window=False)


def modules(kind):
    parts = dict(
        Code=shared.code_module(instructions(kind)),
        Bytes=(ROOT / "proof/synthesis/Bytes.antt").read_text(),
        Nibbles=old.NIBBLES,
    )
    if kind == COUNT:
        return dict(parts, Proof=count_proof())
    return dict(parts, Short=short_bytes(parts["Bytes"]), Half=half_nibbles(), Proof=search_proof(kind))


def bridge(kind):
    return old.bridge(ONE if kind == COUNT else kind)


def mutations(kind):
    if kind == COUNT:
        yield "mask", "implements", "mov r8 (imm 15)", "mov r8 (imm 14)"
        yield "shift", "blocks", "vpsrl size16 2 0 4", "vpsrl size16 2 0 3"
        yield "row", "blocks", "vpshufb 4 9 (vreg 2)", "vpshufb 4 9 (vreg 1)"
        yield "invert", "blocks", "narrow (not r8)", "narrow (mov r8 (reg r8))"
        yield "weight", "blocks", "popcnt r8 (reg r8)", "tzcnt r8 (reg r8)"
        yield "sum", "blocks", "add rax (reg r8)", "sub rax (reg r8)"
        yield "stride", "blocks", "add rcx (imm 32)", "add rcx (imm 31)"
        yield "length", "implements", "cmp rsi (imm 32)", "cmp rsi (imm 31)"
        yield "scalar", "singles", "shr r9 4", "shr r9 3"
        yield "increment", "singles", "inc rax", "inc rcx"
        return
    yield from search_mutations(kind)


def section(text, start, stop):
    return text[text.index(start) : text.index(stop, text.index(start))]


def short_bytes(source):
    """Specialize only the mask lemmas. The slice, First and result stay identical."""
    imports = """from Rattle.Bytes use Free, extend, first, unique
"""
    mask_proofs = source[: source.index("abbrev pub Free")]
    # TZCNT still operates on a 64-bit general register.
    tail = section(source, "  abbrev pub window", "  pub record Four") + section(
        source, "  pub exact", "-- Each equality"
    )
    return (
        (imports + mask_proofs + "mod _ (f : ℕ → Bool) where\n" + tail)
        .replace("32", "16")
        .replace("trailing_zeros-with_bits 16 16", "trailing_zeros-with_bits 16 48")
        + """
pub direct : (v : ℕ) → fired v ≡ not (eqb (bits v) 0)
direct v = rw (bit_and_self (bits v))
"""
    )


def half_nibbles():
    """A 16-byte VPSHUFB sees one block. Each LUT plane still spans 32 bytes."""
    src = old.NIBBLES.replace("Rattle.Bytes", "Rattle.Short")
    src = src.replace(
        section(src, "pub duplicate", "abbrev pub low_mask"),
        """pub duplicate : (g t : ℕ → ℕ) (k : ℕ) → ((j : ℕ) → g j ≡ t j) →
    joined size8 16 (λ j. g (k + j)) ≡ row t k
duplicate g t k same = joined-cong size8 16 _ _ (λ j h. same _ ∙ ap t omega)

""",
    )
    return (
        "from Prim.Native.Nat use bit_xor\nfrom native.Bits use bit_xor-two-pow-sub-one\n"
        + re.sub(r"(?<!a < )\b32\b", "16", src)
        .replace("joined size16 16", "joined size16 8")
        .replace("lane-joined size16 p 16", "lane-joined size16 p 8")
        + COMPLEMENT.replace("32", "16")
        + SPLAT
    )


COMPLEMENT = """
pub complement : (n : ℕ) → n < 2 ^ 32 →
    bit_xor n (2 ^ 32 - 1) ≡ 2 ^ 32 - 1 - n
complement n small =
    let cut : n % 2 ^ 32 ≡ n = omega in
    rw cut at (bit_xor-two-pow-sub-one 32 n)

pub short_mask : (x z : ℕ) (f : ℕ → Bool)
    → ((j : ℕ) → j < 32 → byte z j ≡ 0)
    → ((j : ℕ) → j < 32 → not (eqb (byte x j) 0) ≡ f j)
    → bit_xor (bits (equal_zero x z)) (2 ^ 32 - 1) ≡ bits (positive f)
short_mask x z f zeroes known =
    let h = with_bits-not 32 (signs (equal_zero x z)) in
    rw (complement _ omega) (omega (invert x z f zeroes known))
"""


SPLAT = """
pub splat : (z : ℕ) → ((j : ℕ) → j < 16 → byte z j ≡ 0)
    → joined size8 16 (in_blocks look_up 15 z) ≡ low_mask
unfolding lane
splat z clear = joined-cong size8 16 _ _ λ j h.
    let l : j / 16 * 16 ≡ 0 = omega in
    let r : j % 16 ≡ j = omega in
    let same : 0 + j ≡ j = omega in
    rw (l, r, same, clear j h)
"""


def short_proof(kind):
    src = old.proof(kind)
    # Reuse the reviewed lane proof at half width. The second plane's
    # table offset is always 32, independent of the register width.
    text = section(src, "    record Tables", "            (λ end.")
    text = (
        text.replace("Tables", "Small")
        .replace("finish", "found16")
        .replace("windows", "small_windows")
        .replace("→ Small s →", "→ length src < 32 → Small s →")
        .replace("fuel room p key", "fuel room p limit key")
        .replace("this 8", "this 11")
        .replace("this 6", "this 12")
        .replace("invert", "short_mask")
        .replace("run (kept, rw", "run (run (kept, rw")
        .replace(".0)), tt)", ".0)), tt))")
        .replace("j < 32", "j < 16")
        .replace("i + 32", "i + 16")
        .replace("size8 32", "size8 16")
        .replace("j 32 _ h", "j 16 _ h")
    )
    text = re.sub(r"\(rw (\(key.m, [^\n]+?, correct\) at (?:taken|miss))\)", r"(rw S.direct (rw \1))", text)
    text += """            (λ more.
              let room_after : i + 16 < length src = grind_qf in
              run (small_windows left (length src - 16) _ _ omega omega (record {
                kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at;
                before = λ j h. next j omega })
                limit @KEEP@),
             λ end.
              let last : i + 16 ≡ length src = grind_qf in
              let answer = unique hit (length src) (i + 16) (room, next, λ lt. absurd omega) in
              (p.kept, omega, tt))))

    small_start : (s : Registers) (c : Contents)
        → Progress e 0 s c → 16 ≤ length src → length src < 32 → From this 10 s c
    small_start s c p room limit =
        let regs = p.regs in
        run (@LOADS@
            small_windows (suc (length src)) 0 _ _ omega omega (record {
                kept = p.kept; regs = regs; source = p.source; lut_at = p.lut_at; before = p.before })
                limit (record { m = splat _ (λ j b. rw (lane-joined size8 j 16 _ b, bit_xor_self));
                          z = λ j b. rw (lane-joined size8 j 16 _ b, bit_xor_self);
                          @INIT@ })@CLOSE@)

"""
    text = scans.expand(text, **tables(kind))
    text = re.sub(r"duplicate table (\d+)", r"duplicate (c 1) table \1 p.lut_at", text)
    text = re.sub(
        r"\b(positive|classify|row|splat|short_mask|plane|merge|merged|low_mask|view|duplicate)\b",
        r"H.\1",
        text,
    )
    return re.sub(r"\b(bits|fired|clear|skip|exact)\b", r"S.\1", text)


def tables(kind):
    rows = range(0, SIZE[kind], 16)
    fields = "; ".join(f"t{k} = key.t{k}" for k in rows)
    return dict(
        KEEP="(record { m = key.m; z = key.z; " + fields + " })",
        REWRITE=", ".join(f"key.t{k}" for k in rows),
        INIT="; ".join(f"t{k} = duplicate table {k}" for k in rows),
        LOADS="".join(f"within 1 {k} omega (" for k in rows),
        CLOSE=")" * len(rows),
    )


def search_proof(kind):
    src = old.proof(kind)
    if kind == ONE:
        src = src.replace("use suc,", "use bit_or, suc,").replace(
            "low_mask, plane", "low_mask, merge, merged, plane"
        )
    if kind == TWO:
        src = "from native.Bits use bit_and_self, bit_xor-two-pow-sub-one\n" + src
    return (
        "from native.Bits use le-bit_or_left, le-bit_or_right\n"
        + "use Rattle.Half as H\nuse Rattle.Short as S\n"
        + src[: src.index("    singles :")]
        + scalar_proof(kind, src)
        + short_proof(kind)
        + section(src, "    record Tables", "    windows :")
        + wide_proof(kind, src)
        + entry(kind, src)
    )


def wide_proof(kind, src):
    packed = "plane v (row table 0) (row table 16)"
    lane = "classify v table 0 j h (λ a b. valid_table _ omega)"
    if kind == TWO:
        packed = f"merge ({packed}) (plane v (row table 32) (row table 48))"
        lane = f"merged _ _ j h, {lane}, classify v table 32 j h (λ a b. valid_table _ omega)"
    single = section(src, "        let v = joined", "            (λ end.")
    if kind == TWO:
        single = single.replace("key.t48)", "key.t48, bit_xor-two-pow-sub-one 32 _)")
        single = single.replace("key.t48, correct", "key.t48, bit_xor-two-pow-sub-one 32 _, correct")
        single = re.sub(
            r"\(rw (\(key.m, [^\n]+?, correct\) at (?:taken|miss))\)",
            r"(rw (bit_and_self _) (rw \1))",
            single,
        )
    return scans.expand(WIDE, SINGLE=single, PACKED=packed, LANE=lane, **tables(kind))


WIDE = """
    -- On a hit in the combined mask, start again at the same index.
    -- This single-window path is the only YMM path that ranks hits.
    windows : (i : ℕ) (s : Registers) (c : Contents)
        → i + 32 ≤ length src → Progress e i s c → Tables s
        → ((t : Registers) → Progress e (i + 32) t c → Tables t → From this 9 t c)
        → From this 8 s c
    windows i s c room p key go =
        let regs = p.regs in
@SINGLE@            go _ (record {
                kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at; before = next })
                @KEEP@))

    abbrev packed : ℕ → ℕ
    packed v = @PACKED@

    decoded : (i : ℕ) (c : Contents) → i + 32 ≤ length src → ((j : ℕ) → c 0 j ≡ at j)
        → (j : ℕ) → j < 32 →
          byte (packed (joined size8 32 (λ l. c 0 (i + l)))) j ≡ value (at (i + j))
    decoded i c room source j h =
        let v = joined size8 32 (λ l. c 0 (i + l)) in
        let load : byte v j ≡ at (i + j) =
            rw (lane-joined size8 j 32 _ h, source) (omega (valid (i + j) omega)) in
        rw (@LANE@, load)

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents)
        → length src < i + fuel → i + 64 ≤ length src → Progress e i s c → Tables s
        → ((j : ℕ) (t : Registers) → i < j → Progress e j t c → Tables t → From this 9 t c)
        → From this 0 s c
    blocks zero i s c fuel room p key go = absurd omega
    blocks (suc left) i s c fuel room p key go =
        let regs = p.regs in
        let x = packed (joined size8 32 (λ j. c 0 (i + j))) in
        let y = packed (joined size8 32 (λ j. c 0 (i + 32 + j))) in
        let f = λ (j : ℕ). not (eqb (bit_or (value (at (i + j))) (value (at (i + 32 + j)))) 0) in
        let correct = invert (merge x y) (s.vector 7) f key.z
            (λ j h. rw (merged x y j h, decoded i c omega p.source j h,
                decoded (i + 32) c omega p.source j h)) in
        run (within 0 i omega (within 0 (i + 32) omega (
          λ taken. windows i _ _ omega (record {
              kept = p.kept; regs = regs; source = p.source; lut_at = p.lut_at; before = p.before })
              @KEEP@ (λ t. go (i + 32) t omega),
          λ miss.
            let none = clear _ _ (view f) (rw (key.m, @REWRITE@, correct) at miss) in
            let one = skip hit i (i + 32) refl p.before (λ j h.
                grind_qf only (none j h, le-bit_or_left (value (at (i + j))) (value (at (i + 32 + j))))) in
            let next = skip hit (i + 32) (i + 64) omega one (λ j h.
                grind_qf only (none j h, le-bit_or_right (value (at (i + j))) (value (at (i + 32 + j))))) in
            (λ more. blocks left (i + 64) _ _ omega grind_qf (record {
                kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at; before = next })
                @KEEP@ (λ j t b. go j t omega),
             λ done. go (i + 64) _ omega (record {
                kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at; before = next })
                @KEEP@))))

    resume : (fuel i : ℕ) (s : Registers) (c : Contents)
        → length src < i + fuel → 32 ≤ length src → Progress e i s c → Tables s → From this 9 s c
    resume zero i s c fuel room p key = absurd (omega p.regs)
    resume (suc left) i s c fuel room p key =
        let regs = p.regs in
        run (λ end.
            let last : i ≡ length src = grind_qf in
            let answer = unique hit (length src) i (omega, p.before, λ lt. absurd omega) in
            run (p.kept, omega, tt),
          λ more.
            let rest : i < length src = grind_qf in
            (λ enough.
              let space : i + 32 < length src = grind_qf in
              run (λ single. windows i _ _ omega (record {
                  kept = p.kept; regs = regs; source = p.source; lut_at = p.lut_at; before = p.before })
                  @KEEP@ (λ t. resume left (i + 32) t c omega room),
                λ many. blocks (suc left) i _ _ omega grind_qf (record {
                  kept = p.kept; regs = regs; source = p.source; lut_at = p.lut_at; before = p.before })
                  @KEEP@ (λ j t h. resume left j t c omega room)),
             λ overlap.
                let tail : length src ≤ i + 32 = grind_qf in
                windows (length src - 32) _ _ omega (record {
                    kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at;
                    before = λ j h. p.before j omega })
                    @KEEP@ (λ t. resume left (length src - 32 + 32) t c omega room)))

"""


def entry(kind, src):
    return src[src.index("  pub implements") : src.index("            (λ short.")] + scans.expand(
        """
            (λ short.
                let limit : length src < 32 = grind_qf in
                run (λ tiny. run (λ empty.
                        let last : length src ≡ 0 = grind_qf in
                        run (refl, omega spec.0, tt),
                      λ nonempty. singles e base end_table valid valid_table size (suc (length src)) 0 _ _ omega grind_qf
                        (record { kept = refl; regs = omega; source = λ _. refl; lut_at = λ _. refl;
                                  before = λ j b. absurd omega })),
                  λ medium. small_start e base end_table valid valid_table size _ _
                    (record { kept = refl; regs = omega; source = λ _. refl; lut_at = λ _. refl;
                              before = λ j b. absurd omega }) grind_qf limit),
              λ long. @LOADS@
                windows e base end_table valid valid_table size 0 _ _ grind_qf
                (record { kept = refl; regs = omega; source = λ _. refl; lut_at = λ _. refl;
                          before = λ j b. absurd omega })
                (record { m = refl; z = λ j b. rw (lane-joined size8 j 32 _ b, bit_xor_self);
                          @INIT@ })
                (λ t. resume e base end_table valid valid_table size (suc (length src)) 32 t _ omega grind_qf)@CLOSE@);
      }
""",
        **tables(kind),
    )


def scalar_proof(kind, src):
    return scans.expand(
        """    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → length src < i + fuel
        → i < length src → Progress e i s c → From this 16 s c
    singles zero i s c fuel room p = absurd omega
    singles (suc left) i s c fuel room p =
        let regs = p.regs in
        run (
@BODY@              λ miss.
                let next = advance hit i p.before (simp (p.lut_at) at miss) in
                (λ more. singles left (i + 1) _ _ omega grind_qf (record {
                    kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at; before = next }),
                 λ done.
                    let last : i + 1 ≡ length src = grind_qf in
                    let answer = unique hit (length src) (i + 1) (omega, next, λ lt. absurd omega) in
                    (p.kept, omega, tt))@CLOSE@))

""",
        BODY=section(src, "            let fit =", "              λ miss."),
        CLOSE=tables(kind)["CLOSE"],
    )


def search_mutations(kind):
    yield "scalar", "singles", "shr r9 4", "shr r9 3"
    yield "short-stride", "small_windows", "add rax (imm 16)", "add rax (imm 15)"
    yield "short-mask", "small_windows", "xor r8 (imm 65535)", "xor r8 (imm 32767)"
    yield "short-lookup", "small_windows", "narrow (vpshufb 4 9 (vreg 2))", "narrow (vpshufb 4 9 (vreg 1))"
    yield "short-start", "small_start", "narrow (vpshufb 6 6 (vreg 7))", "narrow (vpshufb 6 6 (vreg 6))"
    if kind == TWO:
        yield "polarity", "windows", "narrow (xor r8 (imm 4294967295))", "narrow (xor r8 (imm 4294967294))"
    else:
        yield "polarity", "windows", "narrow (not r8)", "narrow (mov r8 (reg r8))"
    yield "union", "blocks", "vor size8 12 12 (vreg 13)", "vand size8 12 12 (vreg 13)"
    yield "second", "blocks", "vpshufb 13 8 (vreg 1)", "vpshufb 13 8 (vreg 2)"
    yield "advance", "blocks", "add rax (imm 64)", "add rax (imm 65)"
    yield "overlap", "resume", f"lea rax (at rsi {2**64-32})", f"lea rax (at rsi {2**64-31})"
    yield "length", "implements", "cmp rsi (imm 16)", "cmp rsi (imm 15)"
    if kind == TWO:
        yield "plane", "blocks", "vor size8 13 13 (vreg 4)", "vor size8 13 13 (vreg 13)"


# Only these loop shapes have a Wave 7 proof generator. Exploratory shapes
# (including the delimiter challengers) never get a path to the store.
SELECTED = {ONE: "short", TWO: "xor", COUNT: "popcnt1"}


def candidate(kind):
    return tune.Candidate(SELECTED[kind], tune.assemble(instructions(kind)), 32 if kind == COUNT else 64)


def verify(root, kind, blob):
    factory = importlib.import_module("pare_wave7_rattle")
    return tune.certify(root, "bytes", kind, factory, blob)


def required(kind):
    if kind in old.KINDS:
        return (16, 24, 31, 256, 1024, 4096, 16384, 65536)
    return tune.LENGTHS


def comparison(root, kind, blob):
    """Retime the exact proof candidate against a freshly assembled predecessor."""
    if kind == COUNT:
        others = tune.family_candidates(list(variants(kind))[1:])
        family = [blob, *others]
    else:
        original = tune.Candidate("original", tune.assemble(old.instructions(kind)), 32)
        family = [original, blob]
    report = tune.tune(root / kind, family, abi(kind), timing(kind), rounds=51, required=required(kind))
    if report["hardware_choice"] != blob.name:
        raise ValueError(f"paired comparison did not select {kind}/{blob.name}")
    if kind == ONE and report["scalar"][blob.name][16]["speedup"] < 2:
        raise ValueError("16-byte gain below 2x vs scalar")
    return report["candidates"][0]["sha256"]


def run(root, export=False):
    """Never promote cached logs. A failed check leaves the old store untouched."""
    root.mkdir(parents=True, exist_ok=False)
    blobs = {k: candidate(k) for k in KINDS}
    if export:
        certs = archive.checked()
        baseline = {k: comparison(root / "timing", k, blobs[k]) for k in KINDS}
    with ThreadPoolExecutor(max_workers=3) as pool:
        entries = list(pool.map(lambda k: verify(root, k, blobs[k]), KINDS))
    summary = {}
    for k, cert in zip(KINDS, entries):
        if export:
            tune.record_proof(root / "timing" / k, cert, root / k)
        controls = json.loads((root / k / "verification.json").read_text())["controls"]
        summary[k] = dict(
            candidate=blobs[k].name,
            sha256=blobs[k].sha256,
            bridge=cert["bridge_sha256"],
            axioms=cert["axioms"],
            rejected=[c["name"] for c in controls],
        )
    (root / "proofs.json").write_text(json.dumps(summary, indent=2) + "\n")
    if export:
        if archive.checked() != certs:
            raise ValueError("store changed during verification")
        for k, cert in zip(KINDS, entries):
            key = "bytes:" + k
            previous = certs.get(key)
            if previous != cert:
                if k == COUNT:
                    if previous is not None:
                        raise ValueError(f"conflicting certificate for {key}")
                elif (
                    previous is None
                    or previous["bytes_sha256"] != baseline[k]
                    or any(previous[f] != cert[f] for f in ("cert_key", "symbol", "family", "abi_sig"))
                ):
                    raise ValueError(f"unexpected predecessor for {key}")
            certs[key] = cert
        store.write_store(ROOT / "certs", certs)
        if archive.checked() != certs:
            raise ValueError("store round-trip failed")
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "export"))
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "target/wave7",
        help="fresh artifact directory (export retimes and reproves)",
    )
    args = parser.parse_args()
    run(args.out.resolve(), export=args.action == "export")
