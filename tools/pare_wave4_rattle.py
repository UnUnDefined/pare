"""Wave 4. Generate, link, dual-check and time checked maps and wrapping sums."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import importlib
import tempfile

import pare_checked_rattle as checked
import pare_series_rattle as shared
import pare_wave3_rattle as wave

ROOT = wave.ROOT
STORE = ROOT / "certs/pare_certs.tsv"
CHECKED = ("sub_u32", "add_i64", "sub_i64", "add_u64", "sub_u64")
SUMS = ("sum_u32_wrapping", "sum_u64_wrapping")
KINDS = CHECKED + SUMS


def families():
    # The shared verifier locates the differential harness by module name.
    factory = importlib.import_module(Path(__file__).stem)
    for kind in KINDS:
        yield "checked" if kind in CHECKED else "reduce", kind, factory


def abi(kind):
    ty = kind.split("_")[1]
    if kind in SUMS:
        return f"ptr: *const {ty}, len: usize -> {ty}"
    return f"a: *const {ty}, b: *const {ty}, out: *mut {ty}, len: usize -> usize"


def bits(kind):
    return int(kind.split("_")[1][1:])


def bridge(kind):
    width = bits(kind) // 8
    if kind in CHECKED:
        return wave.word_bridge("a b out", width)
    return (wave.word_bridge("a", width)
            .replace("rsp, size64", "rsp, size64, size32")
            .replace("word size64 (answer", f"word size{bits(kind)} (answer"))


def arithmetic(kind, dst, flag):
    size = f"size{bits(kind)}"
    sub = kind.startswith("sub")
    if "_i" in kind:
        return [op.replace("size32", size)
                for op in checked.arithmetic(checked.SUB if sub else checked.ADD, dst, flag)]
    # Signed comparison after flipping the top bit. For subtraction compare
    # b > a, for addition compare a > result. True always means failure.
    x, y = (1, 0) if sub else (0, dst)
    return [
        f"{'vpsub' if sub else 'vpadd'} {size} {dst} 0 (vreg 1)",
        f"vxor {size} {flag} {x} (vreg 13)",
        f"vxor {size} 4 {y} (vreg 13)",
        f"vpcmpgt {size} {flag} {flag} (vreg 4)",
    ]


def instructions(kind):
    if kind in SUMS:
        return sum_instructions(bits(kind))
    w = bits(kind)
    size, lanes = f"size{w}", 256 // w
    move, scalar = ("vmovq", "sd") if w == 64 else ("vmovd", "ss")
    ops = ["mov rax (imm 0)"]
    if "_u" in kind:
        ops += [f"mov r8 (imm {1 << (w - 1)})", f"{move} 13 r8",
                f"vpbroadcast {size} 13 (vreg 13)"]
    # Retry a failing batch from the same index, first one vector at a
    # time, then one element. Never commit a store past the first error.
    for count, start, test, retry, dst, flag in [(4, 5, 6, 0, 5, 9), (1, 0, 3, 1, 2, 3)]:
        ops += [f"label {start}", f"lea r9 (at rax {count * lanes})",
                "cmp r9 (reg rcx)", f"jcc above {retry}"]
        for j in range(count):
            ops += [
                f"vmov 0 (vaddress (indexed rdi rax {size} {32*j}))",
                f"vmov 1 (vaddress (indexed rsi rax {size} {32*j}))",
                *arithmetic(kind, dst+j, flag+j),
            ]
        ops.append(f"label {test}")
        if count == 4:
            ops += [f"vor {size} 9 9 (vreg 10)", f"vor {size} 11 11 (vreg 12)",
                    f"vor {size} 9 9 (vreg 11)"]
        ops += [f"vpmovmsk {size} r8 {flag}", "cmp r8 (imm 0)", f"jcc not_equal {retry}"]
        ops += [f"vstore (indexed rdx rax {size} {32*j}) {dst+j}" for j in range(count)]
        ops += ["mov rax (reg r9)", f"jmp {start}"]
    return ops + [
        "label 1", "cmp rax (reg rcx)", "jcc above_or_equal 2",
        f"vmov{scalar} 0 (indexed rdi rax {size} 0)",
        f"vmov{scalar} 1 (indexed rsi rax {size} 0)",
        *[f"narrow ({op})" for op in arithmetic(kind, 2, 3)],
        "label 4", f"{move}_out r8 3", "test r8 r8" if w == 64 else "narrow (test r8 r8)",
        "jcc negative 2", f"vstore{scalar} (indexed rdx rax {size} 0) 2",
        "inc rax", "jmp 1", "label 2", "vzeroupper", "ret",
    ]


def checked_modules(kind):
    # Specialize the Wave 3 signed (set-on-failure) loop invariant. Keep
    # the usize index and address bounds at 64 bits for both lane sizes.
    template = checked.SUB if kind.startswith("sub") else checked.ADD
    spec = (ROOT / "proof/synthesis/Checked.antt").read_text()
    proof = checked.checked_proof(template)
    if "_u" in kind:
        op = kind.split("_")[0]
        proof = (proof.replace(template, op + "_u32")
                 .replace("signed_" + op, "carry")
                 .replace("    kept :", "    bias : s.vector 13 ≡ joined size32 8 (λ _. 2 ^ 31)\n    kept :")
                 .replace("kept = p.kept;", "bias = p.bias; kept = p.kept;")
                 .replace("kept = refl;", "bias = refl; kept = refl;")
                 .replace("Registers, lane", "Registers, joined, lane")
                 .replace("  implements =", "  unfolding lane joined\n  implements =")
                 .replace("let small :", "let full : 0 < 8 = omega in\n            let small :"))
        proof = re.sub(r"simp \(lane-joined, ([^\n]+\n +\(carry _ _ omega omega\))",
                       r"rw (p.bias) (simp (lane-joined, \1)", proof)
        spec = spec.replace("use bit_and,", "use ◌/◌, bit_and,").replace("use is_negative", "use is_negative, signed_less").replace(
            "use test_bit,", "use bit_xor-mod-two-pow, bit_xor-div-two-pow, bit_xor_step, bit_xor-zero, test_bit,")
        limit, value = ("x", "y") if op == "sub" else ("(sum x y)", "x")
        spec += f"""
abbrev pub sub_u32 : ℕ → ℕ → Bool
sub_u32 x y = ltb x y

-- XOR preserves the low bits and toggles the quotient modulo two.
unbias : (x : ℕ) → biased (xor x (2 ^ 31)) ≡ x % 2 ^ 32
unbias x =
    let low : bit_xor x (2 ^ 31) % 2 ^ 31 ≡ x % 2 ^ 31 =
          rw (bit_xor-mod-two-pow 31 x (2 ^ 31), bit_xor-zero) in
    let hi = bit_xor-div-two-pow 31 x (2 ^ 31) in
    omega (bit_xor_step (x / 2 ^ 31) 1, bit_xor-zero (x / 2 ^ 31 / 2))

pub carry : (x y : ℕ) → x < 2 ^ 32 → y < 2 ^ 32 →
    sign (mask size32 (signed_less size32 (xor {limit} (2 ^ 31)) (xor {value} (2 ^ 31))) % 2 ^ 32)
      ≡ {op}_u32 x y
carry x y hx hy = rw (mask_sign, unbias {limit}, unbias {value}) grind_qf
"""
    if bits(kind) == 64:
        proof = (proof.replace("size32, size64", "size64")
                 .replace("i + 32", "i + 16")
                 .replace(" + 8", " + 4").replace("4 * n", "8 * n").replace("hit i 8", "hit i 4")
                 .replace(") 8 free", ") 4 free").replace("< 8", "< 4")
                 .replace("with_bits 8", "with_bits 4").replace("size32 8", "size32 4")
                 .replace("(bit_and_self, cut)", "bit_and_self").replace("small : 0 < 4", "small : 0 < 2"))

        def widen(text):
            return (text.replace("size32", "size64").replace("i32", "i64")
                    .replace("u32", "u64").replace(" 31", " 63").replace(" 32", " 64"))

        proof = widen(proof)
        spec = widen(spec.replace(" 8", " 4").replace("255", "15"))
    return {"Checked": spec, "Proof": proof,
            "Bytes": (ROOT / "proof/synthesis/Bytes.antt").read_text()}


def modules(kind):
    src = {"Proof": sum_proof(bits(kind))} if kind in SUMS else checked_modules(kind)
    return {"Code": shared.code_module(instructions(kind)), **src}


def mutations(kind):
    if kind in SUMS:
        yield from sum_mutations(bits(kind))
        return
    size = f"size{bits(kind)}"
    step = 1024 // bits(kind)
    op = arithmetic(kind, 2, 3)[0]
    yield "batch", "groups", f"lea r9 (at rax {step})", f"lea r9 (at rax {step-1})"
    yield "combine", "check32", f"vpmovmsk {size} r8 9", f"vpmovmsk {size} r8 10"
    yield "arithmetic", "blocks", op, op.replace("2 0 (vreg 1)", "2 0 (vreg 0)")
    yield "mask", "check", f"vpmovmsk {size} r8 3", f"vpmovmsk {size} r8 2"
    store = f"vstore (indexed rdx rax {size} 0) 2"
    yield "prefix", "check", store, store[:-1] + "3"
    yield "polarity", "one", "jcc negative 2", "jcc not_negative 2"
    yield "return", "finish", "vzeroupper", "inc rax"
    if "_u" in kind:
        bias = 1 << (bits(kind)-1)
        yield "bias", "implements", f"mov r8 (imm {bias})", f"mov r8 (imm {bias-1})"


def sum_instructions(w):
    size, lanes = f"size{w}", 256 // w
    ops = ["mov rcx (imm 0)"]
    ops += [f"vxor {size} {j} {j} (vreg {j})" for j in range(4)]
    ops += ["label 0", f"lea r8 (at rcx {lanes*4})", "cmp r8 (reg rsi)", "jcc above 1"]
    ops += [f"vpadd {size} {j} {j} (vaddress (indexed rdi rcx {size} {32*j}))"
            for j in range(4)]
    ops += [
        "mov rcx (reg r8)", "jmp 0", "label 1",
        f"vpadd {size} 0 0 (vreg 1)", f"vpadd {size} 2 2 (vreg 3)",
        f"vpadd {size} 0 0 (vreg 2)", "label 2",
        f"lea r8 (at rcx {lanes})", "cmp r8 (reg rsi)", "jcc above 3",
        f"vpadd {size} 0 0 (vaddress (indexed rdi rcx {size} 0))",
        "mov rcx (reg r8)", "jmp 2", "label 3",
    ]
    if w == 64:
        for order in (78, 177):
            ops += [f"vpermq 1 0 {order}", "vpadd size64 0 0 (vreg 1)"]
        ops.append("vmovq_out rax 0")
        add = "add rax (mem (indexed rdi rcx size64 0))"
    else:
        for move in ("vextract 1 0", "narrow (vpshufd 1 0 78)", "narrow (vpshufd 1 0 177)"):
            ops += [move, "narrow (vpadd size32 0 0 (vreg 1))"]
        ops.append("vmovd_out rax 0")
        add = "narrow (add rax (mem (indexed rdi rcx size32 0)))"
    return ops + ["label 4", "cmp rcx (reg rsi)", "jcc above_or_equal 5", add,
                  "inc rcx", "jmp 4", "label 5", "vzeroupper", "ret"]


def sum_mutations(w):
    ops = sum_instructions(w)
    step = 1024 // w
    yield "batch", "groups", f"lea r8 (at rcx {step})", f"lea r8 (at rcx {step-1})"
    last = next(x for x in ops if " 96))" in x)
    yield "offset", "groups", last, last.replace(" 96)", " 64)")
    combine = f"vpadd size{w} 2 2 (vreg 3)"
    yield "combine", "merge", combine, combine.replace("vreg 3", "vreg 1")
    yield "cleanup", "blocks", "jcc above 3", "jcc below 3"
    order = next(x for x in ops if " 78" in x)
    yield "horizontal", "finish", order, order.replace("78", "177")
    yield "tail", "singles", "inc rcx", "dec rcx"
    yield "return", "singles", "vzeroupper", "inc rax"


HIGH = """
high : (v i : ℕ) → i < 4 → lane size32 i (v / 2 ^ 128 % 2 ^ 128) ≡ lane size32 (4 + i) v
high v i bound =
    rw (← joined-lanes size32 4 4 v, lane-joined size32 i 4 _ bound)
      (omega (lane-lt size32 (4 + i) v))
"""


def sum_proof(w):
    """Preserve the sum of the four accumulators modulo 2^w at each backedge."""
    lanes, width = 256 // w, w // 8
    at = ["i" + f" + {lanes}" * j for j in range(5)]
    within = "\n            ".join(f"within 0 ({i}) omega (" for i in at[:4])
    def succ(j):
        return "(suc " * j + "i" + ")" * j

    steps = "\n".join(f"      let t{j} : i + {j} ≡ {succ(j)} = omega in"
                      for j in range(lanes+1))
    reindex = ", ".join(f"t{j}" for j in range(lanes+1))
    each = ", ".join(f"h {j} omega" for j in range(lanes))
    bounds = "\n".join(f"        let l{j} : {j} < 4 = omega in" for j in range(4))
    if w == 32:
        bounds += "".join(f"\n        let b{j} : {j} < 8 = omega in" for j in range(4))
    additions = ",\n                   ".join(
        f"grow ({at[j]}) (s.vector {j}) {v} h{j}" for j, v in enumerate("xyzt"))
    changes = "\n".join(
        f"      → ((j : ℕ) → j < {lanes} → lane size{w} j {v} ≡ (lane size{w} j (s.vector {j}) + item ({at[j]} + j)) % 2 ^ {w})"
        for j, v in enumerate("xyzt"))
    lanes_proof = "(λ j h. simp (lane-joined, p.source, mod-mod))"
    return f"""from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌/◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Calls use Computes, Entry, Passed, pointer, registers_at, saved, scalar, word
from RattleAssembly.Proofs.Lanes use joined-lanes, lane-joined, lane-lt
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, joined, lane, rax, rcx, rdi, rsi, size32, size64
from RattleAssembly.Vector use total
from Rattle.Code use code
from native.Bits use bit_xor_self
from native.Nat use mod-mod
from std.List use List, [], ◌∷◌
from std.Option use none, some
from std.Path use ap, refl, ◌∙◌, ◌≡◌
{HIGH if w == 32 else ""}
abbrev stripes : ℕ → ℕ
stripes v = total {lanes} (λ j. lane size{w} j v) % 2 ^ {w}

empty : (v : ℕ) → ((j : ℕ) → j < {lanes} → lane size{w} j v ≡ 0) → stripes v ≡ 0
empty v h = rw ({each})

abbrev plus : ℕ → ℕ → ℕ
plus x y = joined size{w} {lanes} λ j. lane size{w} j x + lane size{w} j y

combine : (x y : ℕ) → stripes (plus x y) ≡ (stripes x + stripes y) % 2 ^ {w}
combine x y =
    let h : (j : ℕ) → j < {lanes} → lane size{w} j (plus x y)
            ≡ (lane size{w} j x + lane size{w} j y) % 2 ^ {w} =
        λ j b. lane-joined size{w} j {lanes} _ b in
    rw ({each}) omega

mod _ (a : ℕ → ℕ) (n : ℕ) where
  abbrev item : ℕ → ℕ
  item i = a i % 2 ^ {w}

  abbrev pub call : List Passed
  call = [ pointer size{w} n item none, scalar (word size64 n) ]

  abbrev reference : ℕ → ℕ
  reference i = total i item % 2 ^ {w}

  abbrev pub answer : ℕ
  answer = reference n

  next : (i : ℕ) → reference (i + 1) ≡ (reference i + item i) % 2 ^ {w}
  next i = let e : i + 1 ≡ suc i = omega in rw e omega

  grow : (i v u : ℕ)
      → ((j : ℕ) → j < {lanes} → lane size{w} j u ≡ (lane size{w} j v + item (i + j)) % 2 ^ {w})
      → (stripes u + reference i) % 2 ^ {w} ≡ (stripes v + reference (i + {lanes})) % 2 ^ {w}
  grow i v u h =
{steps}
      rw ({each}, {reindex}) omega

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ n) × (s.general rcx ≡ i) × i ≤ n
    source : (j : ℕ) → c 0 j ≡ item j

  abbrev batch : Registers → ℕ
  batch s = (stripes (s.vector 0) + stripes (s.vector 1)
           + stripes (s.vector 2) + stripes (s.vector 3)) % 2 ^ {w}

  advance : (i v u : ℕ) → stripes v ≡ reference i
      → ((j : ℕ) → j < {lanes} → lane size{w} j u ≡ (lane size{w} j v + item (i + j)) % 2 ^ {w})
      → stripes u ≡ reference (i + {lanes})
  advance i v u inv h = omega only (inv, grow i v u h)

  advance4 : (i : ℕ) (s : Registers) (x y z t : ℕ) → batch s ≡ reference i
{changes}
      → (stripes x + stripes y + stripes z + stripes t) % 2 ^ {w} ≡ reference ({at[4]})
  advance4 i s x y z t inv h0 h1 h2 h3 =
      omega only (inv, {additions})

  mod _ (e : Entry) (bounds : (e.general rdi + {width} * n < 2 ^ 64) × {width} * n < 2 ^ 63) where
    abbrev this : Job
    this = job code call (some (word size{w} answer)) e

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → s.general rax {"" if w == 64 else "% 2 ^ 32"} ≡ reference i → From this 4 s c
    singles zero i s c fuel p acc = absurd (omega p.regs)
    singles (suc left) i s c fuel p acc =
        let regs = p.regs in
        run (λ done.
            let end : i ≡ n = grind_qf in
            run (p.kept, acc ∙ ap reference end, tt),
          λ more.
            let fits : i < n = grind_qf in
            within 0 i omega (
              singles left (i + 1) _ _ omega (record {{
                kept = p.kept; regs = omega; source = p.source }})
                (rw (next i, ← acc, p.source i) omega)))

    finish : (i : ℕ) (s : Registers) (c : Contents) → Progress e i s c
        → stripes (s.vector 0) ≡ reference i → From this 3 s c
    finish i s c p inv =
{bounds}
        run (singles (suc n) i _ _ omega (record {{
          kept = p.kept; regs = p.regs; source = p.source }})
          (rw (← inv) (simp (lane-joined{", high" if w == 32 else ""}) omega)))

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → stripes (s.vector 0) ≡ reference i → From this 2 s c
    blocks zero i s c fuel p inv = absurd (omega p.regs)
    blocks (suc left) i s c fuel p inv =
        let regs = p.regs in
        run (λ short. finish i _ _ (record {{ kept = p.kept; regs = regs; source = p.source }}) inv,
          λ more.
            let room : i + {lanes} ≤ n = grind_qf in
            within 0 i omega (
              blocks left (i + {lanes}) _ _ omega (record {{
                kept = p.kept; regs = omega; source = p.source }})
                (advance i (s.vector 0) _ inv {lanes_proof})))

    merge : (i : ℕ) (s : Registers) (c : Contents) → Progress e i s c
        → batch s ≡ reference i → From this 1 s c
    merge i s c p inv =
        run (blocks (suc n) i _ _ omega (record {{
          kept = p.kept; regs = p.regs; source = p.source }})
          (rw (combine, combine, combine) (omega only inv)))

    groups : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → batch s ≡ reference i → From this 0 s c
    groups zero i s c fuel p inv = absurd (omega p.regs)
    groups (suc left) i s c fuel p inv =
        let regs = p.regs in
        run (λ short. merge i _ _ (record {{ kept = p.kept; regs = regs; source = p.source }}) inv,
          λ more.
            let room : i + {4*lanes} ≤ n = grind_qf in
            {within}
              groups left ({at[4]}) _ _ omega (record {{
                kept = p.kept; regs = omega; source = p.source }})
                (advance4 i s _ _ _ _ inv
                  {lanes_proof} {lanes_proof}
                  {lanes_proof} {lanes_proof}))))))

  pub implements : Computes code call (some (word size{w} answer))
  unfolding lane joined
  implements = begin omega λ e known.
      let h = known.passes in
      groups e omega (suc n) 0 _ _ omega (record {{
        kept = refl; regs = omega; source = λ _. refl }})
        (simp (lane-joined, bit_xor_self) omega)
"""


def check_object(out, expected):
    # rustc puts the global assembly in .text and the Rust functions in
    # separate .text.* sections. Check the object before any linker padding.
    wave.scans.checked(
        out, out / "objcopy.log",
        ["objcopy", "-O", "binary", "--only-section=.text", "kernel.o", "kernel.text"],
    )
    if (out / "kernel.text").read_bytes() != expected:
        raise ValueError(f"object bytes differ from Rattle assembly for {out.name}")


def build_object(out):
    wave.scans.checked(
        out, out / "object.log",
        [*wave.FLAGS, "--emit=obj", "main.rs", "-o", "kernel.o"],
    )
    check_object(out, (out / "code.bin").read_bytes())


def verify(root, family, kind, factory):
    wave.verify(root, family, kind, factory)
    build_object(root / kind)


def harvest(out, family, kind, factory):
    cert = wave.harvest(out, family, kind, factory)
    check_object(out, bytes.fromhex(cert["bytes_hex"]))
    return cert


def export(root):
    """Audit the entire batch. Preserve every unrelated row byte for byte."""
    entries = [harvest(root / k, f, k, factory) for f, k, factory in families()]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        wave.store.write_store(Path(tmp), {e["cert_key"]: e for e in entries})
        delta = (Path(tmp) / STORE.name).read_text().splitlines()
    rows = STORE.read_text().splitlines()
    known = {r.split("\t")[0]: r for r in rows}
    if len(known) != len(rows) or len(delta) != len(KINDS):
        raise ValueError("duplicate certificate keys")
    for row in delta:
        key = row.split("\t")[0]
        if key not in known:
            rows.append(row)
        elif known[key] != row:
            raise ValueError(f"conflicting certificate for {key}")
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "bench", "export"))
    parser.add_argument("kind", nargs="?", default="all", choices=("all", "checked", "reduce", *KINDS))
    parser.add_argument("--out", type=Path, default=ROOT / "target/wave4")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--cpu", type=int, default=0)
    args = parser.parse_args()
    root = args.out.resolve()
    selected = [row for row in families() if args.kind in ("all", *row[:2])]
    if args.action == "export":
        if args.kind != "all":
            parser.error("export requires a complete run")
        STORE.write_text(export(root))
    elif args.action == "verify":
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda row: verify(root, *row), selected))
    else:
        for family, kind, factory in selected:
            harvest(root / kind, family, kind, factory)
            wave.benchmark(root / kind, args.cpu)


if __name__ == "__main__":
    main()
