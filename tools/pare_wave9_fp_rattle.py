"""Wave 9. SysV maps with ordered IEEE operands and explicit FP reduction trees."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys

import iced_x86 as x86
import pare_cert_archive as archive
import pare_cert_store as store
import pare_fp_ai_rattle as fp
import pare_series_rattle as shared
import pare_tune as tune

MAPS = ("scale", "add_inplace", "axpy_exact")
KINDS = tuple(f"{op}_f{w}" for op in (*MAPS, "sum", "dot") for w in (32, 64))


def shape(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    op, bits = kind.split("_f")
    w = int(bits)
    return op, w, 256 // w, "s" if w == 32 else "d"


def abi(kind):
    op, w, _, _ = shape(kind)
    if op == "sum":
        return f"src: *const f{w}, len: usize -> f{w}"
    if op == "dot":
        return f"a: *const f{w}, b: *const f{w}, len: usize -> f{w}"
    return f"dst: *mut f{w}, src: *const f{w}, len: usize" + (
        "" if op == "add_inplace" else f", alpha: f{w}"
    )


def instructions(kind):
    op, w, lanes, suf = shape(kind)
    reduction = op not in MAPS
    dot = op == "dot"
    limit = "rsi" if op == "sum" else "rdx"
    ops = ["mov rax (imm 0)"]
    if reduction:
        ops.extend(f"vxor size{w} {j} {j} (vreg {j})" for j in range(4))
    elif op != "add_inplace":
        ops.append(f"vpbroadcast size{w} 0 (vreg 0)")
    ops += ["label 0", f"lea rcx (at rax {4 * lanes})", f"cmp rcx (reg {limit})", "jcc above 1"]

    def lane(j, scalar):
        def addr(base):
            a = f"(indexed {base} rax size{w} {32 * j})"
            return f"(vaddress {a})" if not scalar else a

        mode = ("s" if scalar else "p") + suf
        load = "vmov" + (mode if scalar else "")
        src, dst = 8 + j, 4 + j
        if reduction:
            yield f"{load} {src} {addr('rdi')}"
            if dot:
                yield f"{load} {dst} {addr('rsi')}"
                yield f"vfmadd231{mode} {j} {src} (vreg {dst})"
            else:
                yield f"vadd{mode} {j} {j} (vreg {src})"
        else:
            yield f"{load} {src} {addr('rsi')}"
            if op != "scale":
                yield f"{load} {dst} {addr('rdi')}"
            if op != "add_inplace":
                yield f"vmul{mode} {src} {src} (vreg 0)"
            if op != "scale":
                yield f"vadd{mode} {src} {dst} (vreg {src})"

    for j in range(4):
        ops.extend(lane(j, False))
    if not reduction:
        ops.extend(f"vstore (indexed rdi rax size{w} {32*j}) {8+j}" for j in range(4))
    ops += ["mov rax (reg rcx)", "jmp 0", "label 1"]
    if reduction:
        ops += [f"vaddp{suf} {a} {a} (vreg {b})" for a, b in ((0, 1), (2, 3), (0, 2))]
        for shuffle in ["vextract 1 0", "narrow (vpshufd 1 0 78)"] + (
            ["narrow (vpshufd 1 0 177)"] if w == 32 else []
        ):
            ops += [shuffle, f"narrow (vaddp{suf} 0 0 (vreg 1))"]
        ops.append("label 2")
    ops += [f"cmp rax (reg {limit})", "jcc above_or_equal 3", *lane(0, True)]
    if not reduction:
        ops.append(f"vstores{suf} (indexed rdi rax size{w} 0) 8")
    return ops + ["inc rax", "jmp 2" if reduction else "jmp 1", "label 3", "vzeroupper", "ret"]


def bridge(kind):
    op, w, _, _ = shape(kind)
    reduction = op not in MAPS
    alpha = op in ("scale", "axpy_exact")
    template = fp.BRIDGE
    if op == "sum":
        template = template.replace("  second_end : e.general rsi + @SIZE@ * n < 2 ^ 64\n", "")
        template = template.replace("count : e.general rdx", "count : e.general rsi")
        template = template.replace(", rdx", "").replace("a b", "a")
        template = template.replace("((h.second_end, h.size), ", "").replace("@CLOSE@))))", "@CLOSE@)))")
    if not reduction:
        template = template.replace("implements@IMPORT@", "implements, Safe, same_implements@IMPORT@")
        template = template.replace(
            "@RESULT@\nbridge", "@RESULT@\n    × ((address : ℕ) → Safe a address n@PARAMS@)\nbridge"
        )
        template = template.replace(
            "implements a b n@PARAMS@)",
            "implements a b n@PARAMS@, λ address. same_implements a address n@PARAMS@)",
        )
    return fp.expand(
        template,
        RESULTBITS=w,
        IMPORT=", answer" if reduction else "",
        CALLS=", float" if reduction else "",
        STATE=", lane" if alpha else "",
        OPTION="" if reduction else ", none",
        PARAMS=" alpha" if alpha else "",
        SIZE=w // 8,
        FLOATS=f"\n  alpha_bits : lane size{w} 0 (e.vector 0) ≡ alpha" if alpha else "",
        ARGS="(h.alpha_bits, " if alpha else "",
        CLOSE=")" if alpha else "",
        RESULT=(
            f"(some (float size{w} (answer {'a b' if op == 'dot' else 'a'} n)))" if reduction else "none"
        ),
    )


def map_proof(kind, same=False):
    op, w, lanes, _ = shape(kind)
    alpha, dst = op != "add_inplace", op != "scale"
    # Reuse Wave 2's unrolled filling induction with an ordered, two-round
    # operation graph. Each joined lane truncates before the next operation.
    template = fp.FP.replace("from std.Bool use false\n", "").replace(
        "@RELUIMPORT@from RattleAssembly.Floats use fusing",
        "from RattleAssembly.Floats use on_floats"
        + (", product" if alpha else "")
        + (", sum" if dst else ""),
    )
    template = template.replace(
        "  -- fusing evaluates mul_add binary32 once, using result's ordered NaNs.\n", ""
    )
    if w == 64:
        template = template.replace("size32, size64", "size64").replace("size32", "size64")
        template = template.replace("width32", "width64").replace("4 * n", "8 * n")
        template = (
            template.replace("i + 32", "i + 16")
            .replace(" + 8", " + 4")
            .replace(" + 4 * n", " + 8 * n")
            .replace("0 < 4", "0 < 2")
            .replace("< 8", "< 4")
            .replace("k 8 _", "k 4 _")
        )
    if not alpha:
        template = template.replace("n alpha", "n").replace(", scalar (float size%d alpha)" % w, "")
        template = template.replace(" spread = p.spread;", "").replace(", p.spread", "")
        template = "\n".join(
            line
            for line in template.splitlines()
            if not any(
                x in line
                for x in (
                    "spread :",
                    "spread =",
                    "mod-eq_of_lt",
                    "let a :",
                    "let h = known",
                    "Calls use float",
                    "State use lane",
                )
            )
        )
        template = template.replace("lane-first, lane-lt", "lane-first")
    wanted = f"(src i % 2 ^ {w})"
    if alpha:
        wanted = f"(on_floats product width{w} 0 {wanted} alpha % 2 ^ {w})"
    if dst:
        wanted = f"on_floats sum width{w} 0 (dst i % 2 ^ {w}) {wanted} % 2 ^ {w}"
    indices = ["i" + f" + {lanes}" * j for j in range(4)]
    accesses = [(area, i) for i in indices for area in ([1, 0] if dst else [1])]
    accesses += [(0, i) for i in indices]
    fill = "p.filled"
    for i in indices:
        rules = "lane-joined, p.source" + (", p.spread" if alpha else "")
        if dst or same:
            rules += f", p.filled.above ({i} + k) omega"
        fill = f"fills ({fill})\n                  (λ k h. simp ({rules}))"
    if same:
        # The normal two-pointer contract requires separation. Model rsi as
        # a word equal to rdi, with just one writable area in IsEntry.
        template = template.replace("dst src : ℕ → ℕ) (n", "dst : ℕ → ℕ) (address n")
        template = template.replace(f"pointer size{w} n src none", "scalar (word size64 address)")
        template = template.replace("s.general rsi ≡ e.general rsi", "s.general rsi ≡ e.general rdi")
        template = template.replace("    source : (j : ℕ) → c 1 j ≡ src j", "")
        template = template.replace(" source = p.source;", "").replace(" source = λ _. refl;", "")
        template = template.replace("within 1", "within 0")
        template = template.replace(
            "pub implements : Computes code call none",
            """abbrev pub Safe : Type 0
  Safe = (e : Entry) → IsEntry e call → e.general rdi ≡ address →
      Finishes (job code call none e) code (registers_at e) (found_in e call)

  pub implements : Safe""",
        )
        template = template.replace("begin omega λ e known.", "λ e known base. run (")
        template = template.rstrip() + ")\n"
        if not alpha:
            template = template.replace("blocks e omega", "let h = known.passes in blocks e omega")
    proof = fp.expand(
        template,
        HAVE="",
        BIAS="",
        WANTED=wanted,
        ARG="",
        EXTRA="",
        INIT="",
        KEEP="",
        ADDEND="within 0 i omega (\n            " if dst else "",
        CLOSE=")" if dst else "",
        SCALAR=f", lane-first size{w} 0 (dst i) omega, p.filled.above i omega" if dst or same else "",
        LOADS="\n            ".join(f"within {area} ({i}) omega (" for area, i in accesses),
        FILLED=fill,
        END=")" * len(accesses),
    )

    if same:
        proof = proof.replace("within 1 ", "within 0 ").replace("src i", "dst i")
        proof = proof.replace("p.source, ", "")
        proof = proof[proof.index("mod _ (dst") :]
        for name in ("wanted", "call", "Progress", "this", "singles", "blocks", "implements"):
            proof = proof.replace(name, "same_" + name)
    return proof


def modules(kind):
    proof = map_proof(kind) if shape(kind)[0] in MAPS else tree_proof(kind)
    if shape(kind)[0] in MAPS:
        proof = (
            "from RattleAssembly.Calls use IsEntry, found_in\n"
            "from RattleAssembly.Proofs.Running use Finishes\n" + proof + "\n" + map_proof(kind, True)
        )
    return dict(Code=shared.code_module(instructions(kind)), Proof=proof)


def mutations(kind):
    op, w, lanes, suf = shape(kind)
    limit = "rsi" if op == "sum" else "rdx"
    ops = instructions(kind)

    def edit(name, target, prefix, before, after):
        (old,) = [s for s in ops if s.startswith(prefix)]
        assert before in old
        return name, target, old, old.replace(before, after)

    yield edit("stride", "blocks", "lea rcx", str(lanes * 4), str(lanes * 4 - 1))
    yield edit("advance", "blocks", "mov rax (reg", "rcx", limit)
    yield edit("offset", "blocks", "vmov 11 ", " 96)", " 64)")
    yield edit("source", "blocks", "vmov 10 ", " 64)", " 32)")
    yield edit("tail", "singles", "inc rax", "inc", "dec")
    yield edit("tail-offset", "singles", f"vmovs{suf} 8 ", " 0)", f" {w // 8})")
    if op in MAPS:
        if op != "add_inplace":
            yield edit("rounding", "blocks", f"vmulp{suf} 11 ", "vmul", "vadd")
            yield edit("scalar-op", "singles", f"vmuls{suf} 8 ", "vmul", "vadd")
        if op != "scale":
            yield edit("order", "blocks", f"vaddp{suf} 11 ", "7 (vreg 11)", "11 (vreg 7)")
        yield edit("lane", "blocks", f"vstore (indexed rdi rax size{w} 0)", ") 8", ") 9")
        yield edit("write", "blocks", f"vstore (indexed rdi rax size{w} 96)", " 96)", " 64)")
        yield edit("tail-store", "singles", f"vstores{suf}", ") 8", ") 0")
    else:
        yield edit("lane", "finish", "narrow (vpshufd 1 0 78", "78", "77")
        yield edit("horizontal", "finish", "vextract", "1 0", "1 2")
        mnemonic = "vfmadd231" if op == "dot" else "vadd"
        yield edit("accumulator", "blocks", f"{mnemonic}p{suf} 3 ", " 3 ", " 2 ")
        yield edit("tail-lane", "singles", f"{mnemonic}s{suf} 0 ", "8", "9")


def throughput(code, out):
    # Wave 2's LEA / forward exit / unconditional backedge loop differs
    # from pare_tune.loop's counted Jcc. Include both branches in the model.
    insns = list(x86.Decoder(64, code))
    back = next(i for i in insns if i.is_jmp_short_or_near and i.near_branch_target < i.ip)
    start = back.near_branch_target
    raw = out / "loop.bin"
    raw.write_bytes(code[start : back.next_ip])
    cycles = float(
        subprocess.check_output(
            [
                sys.executable,
                tune.UICA,
                raw,
                "-raw",
                "-arch",
                "RKL",
                "-TPonly",
                "-alignmentOffset",
                str(start % 64),
            ],
            text=True,
        )
    )
    if not math.isfinite(cycles) or cycles <= 0:
        raise ValueError("invalid uiCA throughput")
    (out / "uica.json").write_text(
        json.dumps(dict(arch="RKL", cycles_per_128B=cycles, sha256=fp.checks.digest(code))) + "\n"
    )
    return cycles


def verify(root, kind):
    factory = importlib.import_module(Path(__file__).stem)
    code = tune.assemble(instructions(kind))
    blob = tune.Candidate(kind, code, 128)
    cert = tune.certify(root, "fp", kind, factory, blob)
    print(kind, "uiCA RKL cycles/128B", throughput(code, root / kind), flush=True)
    return cert


def run(root, kinds=KINDS, export=False, jobs=4):
    root.mkdir(parents=True, exist_ok=False)
    certs = archive.checked()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        verified = list(pool.map(lambda k: verify(root, k), kinds))
    if export:
        if archive.checked() != certs:
            raise ValueError("changed certificate store")
        for cert in verified:
            key = cert["cert_key"]
            if certs.get(key, cert) != cert:
                raise ValueError(f"conflicting certificate {key}")
            certs[key] = cert
        store.write_store(tune.ROOT / "certs", certs)
        if archive.checked() != certs:
            raise ValueError("store round-trip failed")
    return verified


TREE = fp.COMMON.replace("◌%◌", "◌/◌, ◌%◌") + """
from RattleAssembly.Calls use float
from RattleAssembly.Floats use on_floats, sum@FUSE@
from RattleAssembly.Operands use width@W@
from RattleAssembly.Proofs.Lanes use joined-cong, lane-first
from RattleAssembly.State use lane, joined
from RattleAssembly.Vector use picked
from native.Bits use bit_xor_self
from native.Bool use leb, ltb
from std.Bool use cond, false, true


-- This specification uses packed bit strings, never machine state.
abbrev at : ℕ → ℕ → ℕ
at v j = lane size@W@ j v

abbrev plus : (count x y : ℕ) → ℕ
plus count x y = joined size@W@ count λ j. on_floats sum width@W@ 0 (at x j) (at y j)

abbrev shuffle : (v order : ℕ) → ℕ
shuffle v order = joined size32 4 λ j. lane size32 (picked order j) v

abbrev horizontal : (u v w x : ℕ) → ℕ
horizontal u v w x =
    let y = plus @L@ (plus @L@ u v) (plus @L@ w x) in
    let z = plus @H@ y (y / 2 ^ 128 % 2 ^ 128) in
    let t = plus @H@ z (shuffle z 78) in
    at @LAST@ 0

empty : joined size@W@ @L@ (λ _. 0) ≡ 0
unfolding joined
empty = refl

low : (v : ℕ) → at (v % 2 ^ 128) 0 ≡ at v 0
low v = rw (lane-first size@W@ 0 _ omega, lane-first size@W@ 0 v omega) omega

mod _ (@NAMES@ : ℕ → ℕ) (n : ℕ) where
  abbrev pub call : List Passed
  call = [ pointer size@W@ n a none, @SECOND@scalar (word size64 n) ]

  abbrev step : (i acc : ℕ) → ℕ
  step i acc = @STEP@

  abbrev batch : (i v : ℕ) → ℕ
  batch i v = joined size@W@ @L@ λ j. step (i + j) (at v j)

  pub tail : (fuel i acc : ℕ) → ℕ
  tail zero i acc = acc
  tail (suc left) i acc = cond (ltb i n) (tail left (i + 1) (step i acc % 2 ^ @W@)) acc

  pub tree : (fuel i u v w x : ℕ) → ℕ
  tree zero i u v w x = tail (suc n) i (horizontal u v w x)
  tree (suc left) i u v w x = cond (leb (i + @N@) n)
      (tree left (i + @N@) (batch i u) (batch (i + @L@) v)
        (batch (i + @TWO@) w) (batch (i + @THREE@) x))
      (tail (suc n) i (horizontal u v w x))

  equal : (fuel i u v w x r s t q : ℕ)
      → u ≡ r → v ≡ s → w ≡ t → x ≡ q
      → tree fuel i u v w x ≡ tree fuel i r s t q
  equal fuel i u v w x r s t q h j k l = rw (h, j, k, l)

  abbrev pub answer : ℕ
  answer = tree (suc n) 0 0 0 0 0

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × @REG@(s.general @LEN@ ≡ n)
        × (s.general rax ≡ i) × i ≤ n
    first : (j : ℕ) → c 0 j ≡ a j@SECONDINV@

  mod _ (e : Entry) (bounds : (e.general rdi + @SIZE@ * n < 2 ^ 64)
      @BOUND@× @SIZE@ * n < 2 ^ 63) where
    abbrev this : Job
    this = job code call (some (float size@W@ answer)) e

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → tail fuel i (at (s.vector 0) 0) ≡ answer → From this 2 s c
    unfolding tail
    singles zero i s c fuel p inv = absurd (omega p.regs)
    singles (suc left) i s c fuel p inv =
        let regs = p.regs in
        run (λ done.
            let stop : ltb i n ≡ false = grind_qf in
            run (p.kept, low (s.vector 0) ∙ rw (← inv, stop), tt),
          λ more.
            let fits : i < n = grind_qf in
            let go : ltb i n ≡ true = grind_qf in
            let small : 0 < @H@ = omega in
            within 0 i omega (@ACCESS@
              singles left (i + 1) _ _ omega (record {
                kept = p.kept; regs = omega; first = p.first;@KEEP@ })
                (rw (← inv, go, lane-joined size@W@ 0 @H@ _ small)
                  (simp (p.first, lane-first size@W@ 0 (a i) omega@RULES@)))))@CLOSE@

    finish : (i : ℕ) (s : Registers) (c : Contents) → Progress e i s c
        → tail (suc n) i (horizontal (s.vector 0) (s.vector 1) (s.vector 2) (s.vector 3))
          ≡ answer → From this 1 s c
    finish i s c p inv =
        run (singles (suc n) i _ _ omega (record {
          kept = p.kept; regs = p.regs; first = p.first;@KEEP@ }) inv)

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c
        → tree fuel i (s.vector 0) (s.vector 1) (s.vector 2) (s.vector 3) ≡ answer
        → From this 0 s c
    unfolding tree
    blocks zero i s c fuel p inv = absurd (omega p.regs)
    blocks (suc left) i s c fuel p inv =
        let regs = p.regs in
        run (λ short.
            let stop : leb (i + @N@) n ≡ false = grind_qf in
            finish i _ _ (record {
              kept = p.kept; regs = regs; first = p.first;@KEEP@ }) (rw (← inv, stop)),
          λ more.
            let fits : i + @N@ ≤ n = grind_qf in
            let go : leb (i + @N@) n ≡ true = grind_qf in
            @LOADS@
              blocks left (i + @N@) _ _ omega (record {
                kept = p.kept; regs = omega; first = p.first;@KEEP@ })
                (rw (← inv, go) (equal _ _ _ _ _ _ _ _ _ _
                  @BATCHES@)))@END@

  pub implements : Computes code call (some (float size@W@ answer))
  implements = begin omega λ e known.
      let h = known.passes in
      blocks e omega (suc n) 0 _ _ omega (record {
        kept = refl; regs = omega; first = λ _. refl;@INIT@ })
        (equal _ _ _ _ _ _ _ _ _ _ @ZERO@)
"""


def tree_proof(kind):
    op, w, lanes, _ = shape(kind)
    dot = op == "dot"
    indices = ["i"] + [f"(i + {j * lanes})" for j in (1, 2, 3)]
    accesses = [(area, i) for i in indices for area in range(1 + dot)]
    batch = "\n                  ".join(
        f"(joined-cong size{w} {lanes} _ (λ j. step ({i} + j) (at (s.vector {r}) j)) "
        f"(λ j h. simp (lane-joined, p.first{', p.second' if dot else ''})))"
        for r, i in enumerate(indices)
    )
    zero = "\n             ".join(
        f"(joined-cong size{w} {lanes} _ (λ _. 0) (λ j h. simp (bit_xor_self)) ∙ empty)"
        for _ in range(4)
    )
    return fp.expand(
        TREE,
        W=w,
        L=lanes,
        N=4 * lanes,
        H=lanes // 2,
        TWO=2 * lanes,
        THREE=3 * lanes,
        SIZE=w // 8,
        LAST="(plus 4 t (shuffle t 177))" if w == 32 else "t",
        NAMES="a b" if dot else "a",
        LEN="rdx" if dot else "rsi",
        FUSE=", fusing" if dot else "",
        STEP=(
            f"fusing false false width{w} (a i % 2 ^ {w}) (b i % 2 ^ {w}) acc"
            if dot
            else f"on_floats sum width{w} 0 acc (a i % 2 ^ {w})"
        ),
        SECOND=f"pointer size{w} n b none, " if dot else "",
        REG="(s.general rsi ≡ e.general rsi) × " if dot else "",
        SECONDINV="\n    second : (j : ℕ) → c 1 j ≡ b j" if dot else "",
        BOUND=f"× (e.general rsi + {w//8} * n < 2 ^ 64) " if dot else "",
        ACCESS="within 1 i omega (" if dot else "",
        CLOSE=")" if dot else "",
        RULES=f", p.second, lane-first size{w} 0 (b i) omega" if dot else "",
        KEEP=" second = p.second;" if dot else "",
        INIT=" second = λ _. refl;" if dot else "",
        LOADS="\n            ".join(f"within {area} {i} omega (" for area, i in accesses),
        END=")" * len(accesses),
        BATCHES=batch,
        ZERO=zero,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "export"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.out.resolve(), export=args.action == "export", jobs=args.jobs)
