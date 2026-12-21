"""Tune and certify a two-key first match with the pinned Rattle checkers."""
import argparse
import importlib
from pathlib import Path

import pare_bytes_rattle as scans
import pare_cert_archive as archive
import pare_cert_store as store
import pare_series_rattle as shared
import pare_tune as tune
import pare_wave7_rattle as wave7

KIND = "find_first_delim2"
ROOT = tune.ROOT
REGS = ("rdx", "rcx")


def abi(kind):
    if kind != KIND:
        raise ValueError(kind)
    return "src: *const u8, len: usize, d0: u8, d1: u8 -> usize"


def mask():
    return [
        "vmov 0 (vaddress (indexed rdi rax size8 0))",
        "vpcmpeq size8 1 0 (vreg 8)",
        "vpcmpeq size8 2 0 (vreg 9)",
        "vor size8 3 1 (vreg 2)",
        "vpmovmsk size8 r10 3",
    ]


def search(xmm, limit):
    ops = ["mov rax (imm 0)", f"cmp rsi (imm {16 if xmm else 32})", "jcc below 2"]
    for j, reg in enumerate(REGS, 8):
        ops += [f"vmovd {j} {reg}", f"vpbroadcast size8 {j} (vreg {j})"]
    if xmm:
        ops += ["cmp rsi (imm 32)", "jcc below 11"]
    if limit:
        ops += [f"lea r11 (at rsi {2**64-32})"]
    ops += [
        "label 8", *mask(), "test r10 r10", "jcc not_equal 6", "add rax (imm 32)",
    ]
    if limit:
        ops += [
            "cmp r11 (reg rax)", "jcc above_or_equal 8", "cmp rax (reg rsi)",
            "jcc above_or_equal 5", "mov rax (reg r11)", "jmp 8",
        ]
    else:
        ops += [
            "cmp rax (reg rsi)", "jcc above_or_equal 5", "lea r11 (at rax 32)",
            "cmp rsi (reg r11)", "jcc above_or_equal 8", "mov rax (reg rsi)",
            "sub rax (imm 32)", "jmp 8",
        ]
    if xmm:
        ops += [
            "label 11", *wave7.narrow(mask()), "test r10 r10", "jcc not_equal 6",
            "add rax (imm 16)", "cmp rax (reg rsi)", "jcc above_or_equal 5",
            "mov rax (reg rsi)", "sub rax (imm 16)", "jmp 11",
        ]
    ops += [
        "label 6", "tzcnt r10 (reg r10)", "add rax (reg r10)",
        "label 5", "vzeroupper", "ret", "label 2", "cmp rax (reg rsi)",
        "jcc above_or_equal 5", "movzx size8 r10 (mem (indexed rdi rax size8 0))",
    ]
    for reg in REGS:
        ops += [f"cmp_low size8 r10 (reg {reg})", "jcc equal 5"]
    return ops + ["inc rax", "jmp 2"]


def inline():
    # Fall through to RET on a full last block. The overlap path is cold.
    ops = search(True, True)
    for label, width in [(9, 32), (12, 16)]:
        i = ops.index("jcc above_or_equal 5", ops.index(f"add rax (imm {width})"))
        ops[i:i+1] = [f"jcc below {label}", "vzeroupper", "ret", f"label {label}"]
    # Bottom-tested scalar loop, with an independent empty check.
    return ops[:ops.index("label 2")] + [
        "label 2", "cmp rax (reg rsi)", "jcc above_or_equal 5", "label 13",
        *ops[ops.index("movzx size8 r10 (mem (indexed rdi rax size8 0))"):-1],
        "cmp rax (reg rsi)", "jcc below 13", "ret",
    ]


def variants():
    yield "inline", 32, inline()
    for xmm in (False, True):
        for limit in (False, True):
            name = ("xmm" if xmm else "scalar") + ("-limit" if limit else "")
            yield name, 32, search(xmm, limit)


def compare(out, rounds=31):
    from test_pare_wave8_rattle import timing

    # Compare with the actual certified fallback on exactly the same byte set.
    old = archive.checked()["bytes:" + wave7.ONE]
    baseline = tune.Candidate("lut", bytes.fromhex(old["bytes_hex"]), 64)
    candidates = [baseline, *tune.family_candidates(variants())]
    return tune.tune(out, candidates, abi(KIND), timing(), rounds=rounds,
                     required=tuple(n for n in tune.LENGTHS if n >= 16))


def instructions(kind):
    abi(kind)
    return inline()


def bridge(kind):
    abi(kind)
    return f"""from Prim.Native.Nat use ℕ, ◌%◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.Code use body
from Rattle.Linked use linked_bytes
from Rattle.Proof use arguments, call, implements, Spec
from RattleAssembly.Body use Implements, unsigned
from RattleAssembly.Calls use Entry, Passes
from RattleAssembly.State use rdx, rcx, rdi, rsi, rsp, size64
from RattleAssembly.Encoding use assemble
from native.List use get_or, length
from std.Bool use false
from std.List use List, [], ◌∷◌
from std.Option use some
from std.Path use refl, ◌≡◌
{shared.ENCODING}
pub record Layout (e : Entry) (src : List ℕ) (d0 d1 : ℕ) : Type 0 where
  src_end : e.general rdi + length src < 2 ^ 64
  count : e.general rsi ≡ length src
  arg_d0 : e.general rdx % 2 ^ 8 ≡ d0
  arg_d1 : e.general rcx % 2 ^ 8 ≡ d1
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : (src : List ℕ) (d0 d1 : ℕ)
    → length src < 2 ^ 63
    → ((j : ℕ) → j < length src → get_or src j 0 < 2 ^ 8) → d0 < 2 ^ 8 → d1 < 2 ^ 8
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) → Layout e src d0 d1 → Passes e (call src d0 d1) 0 0)
    × Implements body (arguments src d0 d1) (some (unsigned size64)) (λ i _. Spec src d0 d1 i)
bridge src d0 d1 size valid a b = (encoding,
    (λ e h. ((omega h.src_end, omega),
        (h.count, (h.arg_d0, (h.arg_d1, (h.alignment, h.frame, (omega h.stack_end, omega))))))),
    implements src d0 d1 size valid a b)
"""


SINGLES = """
    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → length src < i + fuel
        → i < length src → Progress e i s c → From this 13 s c
    singles zero i s c fuel room p = absurd omega
    singles (suc left) i s c fuel room p =
        let regs = p.regs in
        let fit = valid i room in
        let src_i = p.source i in
        let done : hit i ≡ true → s.general rax ≡ first hit (length src) =
          λ h. rw regs.2 (unique hit _ i (omega, p.before, λ _. h)) in
        run (within 0 i omega (
          λ found0. run (p.kept, done grind_qf, tt),
          λ miss0. (λ found1. run (p.kept, done grind_qf, tt),
            λ miss1.
              let next = advance hit i p.before grind_qf in
              (λ more. singles left (i + 1) _ _ omega grind_qf
                  (record { kept = p.kept; regs = omega; source = p.source; before = next }),
               λ end.
                  let last : i + 1 ≡ length src = grind_qf in
                  let answer = unique hit (length src) (i + 1) (omega, next, λ lt. absurd omega) in
                  (p.kept, omega, tt)))))

    record Splat (s : Registers) : Type 0 where
      k0 : (l : ℕ) → l < 32 → lane size8 l (s.vector 8) ≡ d0
      k1 : (l : ℕ) → l < 32 → lane size8 l (s.vector 9) ≡ d1
"""


def windows(width):
    # Same invariant for both widths. After a miss the entire prefix through
    # i+width is known clear, including the revisited part of the last load.
    wide = width == 32
    ns = "" if wide else "S."
    name = "windows" if wide else "small_windows"
    limit = "s.general r11 + 32 ≡ length src" if wide else "length src < 32"
    again = """(λ full. windows left (i + 32) _ _ omega grind_qf
                (record { kept = p.kept; regs = omega; source = p.source; before = next })
                (record { k0 = key.k0; k1 = key.k1 }) omega,
             λ partial.
               let tail : length src < i + 64 = grind_qf in""" if wide else ""
    return f"""
    {name} : (fuel i : ℕ) (s : Registers) (c : Contents)
        → length src < i + fuel → i + {width} ≤ length src → Progress e i s c
        → Splat s → {limit} → From this {8 if wide else 11} s c
    {name} zero i s c fuel room p key limit = absurd omega
    {name} (suc left) i s c fuel room p key limit =
        let regs = p.regs in
        let load : (j : ℕ) → j < {width} →
            lane size8 j (joined size8 {width} λ l. c 0 (i + l)) ≡ at (i + j) =
            λ j h. rw (lane-joined size8 j {width} _ h, p.source) (omega (valid (i + j) omega)) in
        let view = {ns}combine _ _ _ _
            ({ns}equality _ _ d0 _ load (λ j h. key.k0 j omega))
            ({ns}equality _ _ d1 _ load (λ j h. key.k1 j omega)) in
        run (within 0 i omega (
          λ taken.
            let found = {ns}exact hit (length src) i _ p.before room view taken in
            run (run (p.kept, omega (found, (first_spec hit (length src)).0), tt)),
          λ miss.
            let next = {ns}skip hit i (i + {width}) refl p.before ({ns}clear _ _ view miss) in
            {again}
              (λ overlap.
                let more : i + {width} < length src = grind_qf in
                run ({name} left (length src - {width}) _ _ omega omega (record {{
                  kept = p.kept; regs = omega; source = p.source; before = λ j h. next j omega }})
                  (record {{ k0 = key.k0; k1 = key.k1 }}) omega),
               λ end.
                let last : i + {width} ≡ length src = grind_qf in
                let answer = unique hit (length src) (i + {width}) (room, next, λ lt. absurd omega) in
                (p.kept, omega, tt)))){')' if wide else ''}
"""


def proof():
    template = scans.SCANNER.split("    finish :")[0] + SINGLES + windows(32) + windows(16)
    template += wave7.section(scans.SCANNER, "  pub implements", "            (λ short.")
    return scans.expand(template, EXTRA_IMPORTS="""from Prim.Native.Nat use ◌-◌
from RattleAssembly.Body use by_value
from RattleAssembly.State use joined, r11, rcx, rdx
from Rattle.Bytes use combine, equality
use Rattle.Short as S
from native.Bool use eqb
from std.Bool use ◌||◌""",
        TYPES="ℕ → ℕ → ", ARGS="src d0 d1", PARAMS="(src : List ℕ) (d0 d1 : ℕ)",
        VALUES=", by_value (unsigned size8) d0, by_value (unsigned size8) d1",
        HIT="eqb (at j) d0 || eqb (at j) d1",
        GPRS=" × (s.general rdx % 2 ^ 8 ≡ d0) × (s.general rcx % 2 ^ 8 ≡ d1)",
        VALID=" → d0 < 2 ^ 8 → d1 < 2 ^ 8", SMALL=" _ _",
    ) + """
            (λ tiny. run (λ empty.
                let last : length src ≡ 0 = grind_qf in
                run (refl, omega spec.0, tt),
              λ nonempty. singles e base valid size (suc (length src)) 0 _ _ omega grind_qf
                (record { kept = refl; regs = omega; source = λ _. refl; before = λ j b. absurd omega })),
             λ vector.
              let room : 16 ≤ length src = grind_qf in
              (λ short. small_windows e base valid size (suc (length src)) 0 _ _ omega omega
                  (record { kept = refl; regs = omega; source = λ _. refl; before = λ j b. absurd omega })
                  (record { k0 = λ l bound. simp (lane-joined) omega;
                            k1 = λ l bound. simp (lane-joined) omega }) grind_qf,
               λ long.
                let full : 32 ≤ length src = grind_qf in
                windows e base valid size (suc (length src)) 0 _ _ omega omega
                  (record { kept = refl; regs = omega; source = λ _. refl; before = λ j b. absurd omega })
                  (record { k0 = λ l bound. simp (lane-joined) omega;
                            k1 = λ l bound. simp (lane-joined) omega }) omega));
      }
"""


def modules(kind):
    source = (ROOT / "proof/synthesis/Bytes.antt").read_text()
    equality = wave7.section(source, "pub equality", "-- Subtract the number")
    return dict(Code=shared.code_module(instructions(kind)), Bytes=source,
                Short=wave7.short_bytes(source) + equality.replace("32", "16"),
                Proof=proof())


def mutations(kind):
    abi(kind)
    yield "scalar-key", "singles", "cmp_low size8 r10 (reg rcx)", "cmp_low size8 r10 (reg rdx)"
    yield "scalar-advance", "singles", "inc rax", "dec rax"
    yield "short-room", "implements", "cmp rsi (imm 16)", "cmp rsi (imm 15)"
    yield "wide-room", "implements", "cmp rsi (imm 32)", "cmp rsi (imm 31)"
    yield "splat", "implements", "vmovd 9 rcx", "vmovd 9 rdx"
    yield "short-overlap", "small_windows", "sub rax (imm 16)", "sub rax (imm 15)"
    yield "short-stride", "small_windows", "add rax (imm 16)", "add rax (imm 17)"
    yield "wide-overlap", "windows", "mov rax (reg r11)", "mov rax (reg rsi)"
    yield "wide-stride", "windows", "add rax (imm 32)", "add rax (imm 31)"
    yield "second-key", "windows", "vpcmpeq size8 2 0 (vreg 9)", "vpcmpeq size8 2 0 (vreg 8)"
    yield "union", "windows", "vor size8 3 1 (vreg 2)", "vand size8 3 1 (vreg 2)"
    yield "mask", "windows", "vpmovmsk size8 r10 3", "vpmovmsk size8 r10 1"
    yield "priority", "windows", "tzcnt r10 (reg r10)", "popcnt r10 (reg r10)"


def run(root, export=False):
    root.mkdir(parents=True, exist_ok=False)
    factory = importlib.import_module(Path(__file__).stem)
    blob = tune.Candidate("inline", tune.assemble(instructions(KIND)), 32)
    if export:
        certs = archive.checked()
        report = compare(root / "timing", rounds=51)
        if report["hardware_choice"] != blob.name:
            raise ValueError("timing did not select the provable candidate")
    cert = tune.certify(root, "bytes", KIND, factory, blob)
    if export:
        tune.record_proof(root / "timing", cert, root / KIND)
        key = cert["cert_key"]
        if archive.checked() != certs or certs.get(key, cert) != cert:
            raise ValueError("changed store or conflicting certificate")
        certs[key] = cert
        store.write_store(ROOT / "certs", certs)
        if archive.checked() != certs:
            raise ValueError("store round-trip failed")
    return cert


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "export"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out.resolve(), args.action == "export")
