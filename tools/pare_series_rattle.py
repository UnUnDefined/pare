#!/usr/bin/env python3
"""Synthesize, link and dual-check a wrapping u64-count, u32-result loop.

Run with the pinned toolchain, e.g. python tools/pare_series_rattle.py affine_sum.
Each run creates a new directory. The code, proof, stand-alone consumer and
full checker transcripts are retained there. The reduction engine shares
the project, byte export, Rust linkage and replay machinery below.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import kernel
import z3

import proof

UPSTREAM = Path.home() / "rattle-lab" / "rattle"
KINDS = ("affine_sum", "affine_recurrence")
EXT = "nat,char,string"
CORE_ARGS = ["--allow-native-ext", EXT, "-j", "3"]
RUST_FLAGS = ["--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native"]


def code_module(ops):
    names = sorted(set(re.findall(r"[a-z][a-z0-9_]*", " ".join(ops))))
    return (
        f"""from RattleAssembly.Body use Body
from RattleAssembly.Notation use Instruction, {", ".join(names)}
from std.List use List, [], ◌∷◌

abbrev pub code : List Instruction
code =
    """
        + "\n    ∷ ".join([*ops, "[]"])
        + """

abbrev pub body : Body
body = record { code = code; Claims = Unit }
"""
    )


# nf prints a literal byte list only with these constructors in scope.
EXPORT = """from Prim.Native.Nat use ℕ
from Rattle.Code use code
from RattleAssembly.Encoding use assemble
from std.Bool use false
from std.List use List, [], ◌∷◌
from std.Option use Option, some

pub octets : Option (List ℕ)
octets = assemble false code
"""

BRIDGE = """from Prim.Native.Nat use ℕ, ◌%◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.Code use body
from Rattle.Linked use linked_bytes
from RattleAssembly.Body use Implements, unsigned
from RattleAssembly.Calls use Entry, Passes
from RattleAssembly.State use rcx, rdi, rdx, rsi, rsp, size32
from RattleAssembly.Encoding use assemble
from std.Bool use false
from std.Option use some
from std.Path use refl, ◌≡◌
"""

ENCODING = """
pub encoding : assemble false body.code ≡ some linked_bytes
encoding = refl
"""

SERIES_BRIDGE = (
    BRIDGE
    + """from Rattle.Proof use arguments, call, implements, reference
from std.List use [], ◌∷◌
"""
    + ENCODING
    + """
pub record Layout (e : Entry) (n x a b : ℕ) : Type 0 where
  count : e.general rdi ≡ n
  init : e.general rsi % 2 ^ 32 ≡ x
  first : e.general rdx % 2 ^ 32 ≡ a
  second : e.general rcx % 2 ^ 32 ≡ b
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : (n x a b : ℕ)
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) → Layout e n x a b → Passes e (call n x a b) 0 0)
    × Implements body (arguments n x a b) (some (unsigned size32))
        (λ y _. y ≡ reference n x a b)
bridge n x a b = (encoding,
    (λ e h. (h.count, (h.init, (h.first, (h.second,
        (h.alignment, h.frame, (omega h.stack_end, omega))))))),
    implements n x a b)
"""
)


def linked_module(code):
    return (
        """from Prim.Native.Nat use ℕ
from std.List use List, [], ◌∷◌

abbrev pub linked_bytes : List ℕ
linked_bytes = [ """
        + ", ".join(map(str, code))
        + " ]\n"
    )


def project(upstream, out, modules):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=upstream, text=True).strip()

    if git("rev-parse", "HEAD") != proof.REV or git(
        "status", "--porcelain", "--untracked-files=all"
    ):
        raise ValueError(f"expected clean Rattle checkout at {proof.REV}")
    mounts = {
        "RattleAssembly": "rattle/logic/assembly",
        "native": "antt/lib/native",
        "std": "antt/lib",
    }
    cfg = {
        "name": "Rattle",
        "mounts": {k: str(upstream / v) for k, v in mounts.items()},
        "native-extensions": EXT.split(","),
    }
    src = out / "src"
    src.mkdir()
    (out / "antt-project.json").write_text(json.dumps(cfg, indent=2))
    for name, text in modules.items():
        (src / f"{name}.antt").write_text(text)
    (src / "Lib.antt").write_text(
        "".join(f"pub mod {m}\n" for m in [*modules, "Linked", "Bridge"])
    )


def wrapper(symbol, code, signature, params, args, avx2):
    octets = ", ".join(map(str, code))
    guard = 'assert!(std::is_x86_feature_detected!("avx2"));' if avx2 else ""
    return f"""// Linux x86-64 SysV. Verified symbol bytes, with no compiler prologue.
core::arch::global_asm!(r#"
.text
.p2align 5
.globl {symbol}
.hidden {symbol}
.type {symbol}, @function
{symbol}:
.byte {octets}
.size {symbol}, .-{symbol}
"#);

unsafe extern "C" {{
    fn {symbol}({signature}) -> u32;
}}

#[inline]
pub fn apply({params}) -> u32 {{
    {guard}
    unsafe {{ {symbol}({args}) }}
}}
"""


def check_linked(out, upstream, symbol, expected, bridge, *, both=False):
    data = (out / "bench").read_bytes()
    found = kernel.extract(data, symbol.encode(), len(expected))
    if found.code != expected:
        raise AssertionError("ELF differs from assemble")
    (out / "src/Linked.antt").write_text(linked_module(found.code))
    (out / "src/Bridge.antt").write_text(
        bridge.replace("LINKED_BYTES", ", ".join(map(str, found.code)))
    )
    # The byte literal is repeated in the public statement so that its
    # antt-core statement hash also distinguishes concrete specializations.
    cache = out / "cache"
    cache.mkdir()
    bins = upstream / "antt/target/release"
    core_args = list(CORE_ARGS)
    if both and "--kernel" not in core_args:
        core_args.extend(["--kernel", "both"])
    print(
        f"{symbol} {len(found.code)} bytes at ELF offset {found.offset}, SHA-256 {hashlib.sha256(found.code).hexdigest()}"
    )
    for name, args in [
        ("antt", ["check", "src"]),
        (
            "antt-core",
            ["--show", "Rattle.Bridge.bridge", "--hashes", *core_args, cache],
        ),
    ]:
        run = subprocess.run(
            [bins / name, *args],
            check=False,
            cwd=out,
            text=True,
            env=dict(os.environ, ANTT_CACHE_DIR=str(cache)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (out / f"{name}.log").write_text(run.stdout)
        if run.returncode:
            raise RuntimeError(run.stdout[-5000:])
        if name == "antt-core":
            if both and not all(
                f"kernel: {name}" in run.stdout for name in ("new", "proved")
            ):
                raise AssertionError("missing dual kernel replay")
            if "axioms: none" not in run.stdout or "passed" not in run.stdout:
                raise AssertionError("missing axiom-free verdict")
            print(
                "\n".join(
                    line
                    for line in run.stdout.splitlines()
                    if "Rattle.Bridge.bridge" in line
                    or "axioms:" in line
                    or line.startswith(("checked:", "passed"))
                )
            )
        else:
            print(run.stdout.splitlines()[-1])

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    statement = re.search(
        r'content hash of the statement of "Rattle.Bridge.bridge": ([0-9a-f]{64})',
        run.stdout,
    )
    if not statement:
        raise AssertionError("missing bridge statement hash")
    report = {
        "symbol": symbol,
        "offset": found.offset,
        "size": len(expected),
        "elf_sha256": digest(out / "bench"),
        "symbol_sha256": hashlib.sha256(found.code).hexdigest(),
        "rattle": proof.REV,
        "antt_sha256": digest(bins / "antt"),
        "antt_core_sha256": digest(bins / "antt-core"),
        "proof_oantt_sha256": digest(cache / "Rattle.Proof.oantt"),
        "bridge_statement": statement[1],
        "axioms": [],
        "native_extensions": EXT.split(","),
        "rustflags": RUST_FLAGS,
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True),
        "z3": z3.get_version_string(),
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    return found


def build(
    upstream, out, symbol, ops, modules, bridge, abi, rust, avx2=False, *, both=False
):
    """Create a proof project in a fresh folder and verify the final executable."""
    upstream = upstream.resolve()
    out = (
        Path(tempfile.mkdtemp(prefix=symbol + "-", dir="/tmp"))
        if out is None
        else out.resolve()
    )
    if not out.exists():
        out.mkdir(parents=True)
    if any(out.iterdir()):
        raise ValueError(f"expected an empty output directory: {out}")
    print(out)
    project(upstream, out, {"Code": code_module(ops), "Export": EXPORT, **modules})
    checker = upstream / "antt/target/release/antt"
    normal = subprocess.check_output(
        [checker, "nf", "--no-cache", "src/Export.antt", "octets"], cwd=out, text=True
    )
    text = "".join(normal.split())
    if not re.fullmatch(r"some\((?:[0-9]+∷)+\[\]\)", text):
        raise ValueError(f"Rattle assembler returned {text[:120]}")
    code = bytes(map(int, re.findall(r"[0-9]+", text)))
    (out / "generated.rs").write_text(wrapper(symbol, code, *abi, avx2))
    (out / "main.rs").write_text(rust)
    subprocess.run(
        ["rustc", *RUST_FLAGS, "main.rs", "-o", "bench"], cwd=out, check=True
    )
    found = check_linked(out, upstream, symbol, code, bridge, both=both)
    return out, found


def cli(kinds):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=kinds)
    parser.add_argument("--rattle", type=Path, default=UPSTREAM)
    parser.add_argument(
        "--out", type=Path, help="empty output directory (default: fresh /tmp folder)"
    )
    if "sat_add_shr" in kinds:
        parser.add_argument(
            "--shift", type=int, help="logical shift from 0 to 31 (default 3)"
        )
    args = parser.parse_args()
    if hasattr(args, "shift") and args.shift is not None and args.kind != "sat_add_shr":
        parser.error("--shift requires sat_add_shr")
    return args


def prove(label, claim):
    """Check validity, treating unknown (including a timeout) as failure."""
    solver = z3.Solver()
    solver.set(timeout=30000)
    solver.add(z3.Not(z3.simplify(claim, som=True)))
    result = solver.check()
    if result == z3.unknown:
        raise RuntimeError(f"{label}: {solver.reason_unknown()}")
    if result != z3.unsat:
        raise AssertionError(f"{label}: {solver}")
    print(f"Z3 {label}: {result}")


def verify_series(kind):
    """Inductive obligations use arbitrary u32 values and a u64 iteration count."""
    x, a, b = z3.BitVecs("x a b", 32)
    n = z3.BitVec("n", 64)
    zero = z3.BitVecVal(0, 64)
    if kind == "affine_sum":

        def factors(m):
            return (
                z3.Extract(31, 0, m),
                z3.Extract(32, 1, m),
                z3.Extract(31, 0, m - 1) | 1,
            )

        def closed(lo, half, odd):
            return x + lo * b + half * odd * a

        prove("sum base", closed(*factors(zero)) == x)
        for parity in (0, 1):
            # Verify the bit-level rewrites separately from the polynomial
            # identity so no 32x32 multiplier needs to be bit-blasted.
            half = z3.Extract(32, 1, n)
            lo = 2 * half + parity
            here = (lo, half, lo - 1 + parity)
            after = (lo + 1, half + parity, lo + 1 - parity)
            prove(
                f"sum factors parity {parity}",
                z3.Implies(
                    (n & 1) == parity,
                    z3.And(
                        *(
                            actual == expected
                            for actual, expected in zip(
                                factors(n) + factors(n + 1), here + after
                            )
                        )
                    ),
                ),
            )
            prove(
                f"sum successor parity {parity}",
                closed(*after) == closed(*here) + lo * a + b,
            )
    elif kind == "affine_recurrence":
        word = z3.BitVecSort(32)
        count = z3.BitVecSort(64)
        # F is the naive iteration, F(0,x)=x and F(n+1,x)=F(n,T(x)).
        # Induct on q in F(2q,x,T)=F(q,x,T^2).  Instantiate the IH at
        # T(T(x)), then apply that lemma after peeling the optional odd step.
        f = z3.Function("F", count, word, word, word, word)

        def step(y):
            return a * y + b

        aa, bb = a * a, step(b)
        prove("recurrence composition", step(step(x)) == aa * x + bb)
        prove(
            "pairs base",
            z3.Implies(
                z3.And(f(zero, x, a, b) == x, f(zero, x, aa, bb) == x),
                f(zero, x, a, b) == f(zero, x, aa, bb),
            ),
        )
        q = z3.LShR(n, 1)
        y = step(step(x))
        prove(
            "pairs successor",
            z3.Implies(
                z3.And(
                    z3.ULT(q, (1 << 63) - 1),
                    f(2 * q + 2, x, a, b) == f(2 * q + 1, step(x), a, b),
                    f(2 * q + 1, step(x), a, b) == f(2 * q, y, a, b),
                    f(2 * q, y, a, b) == f(q, y, aa, bb),
                    f(q + 1, x, aa, bb) == f(q, aa * x + bb, aa, bb),
                ),
                f(2 * (q + 1), x, a, b) == f(q + 1, x, aa, bb),
            ),
        )
        odd = (n & 1) != 0
        acc = z3.If(odd, step(x), x)
        prove(
            "recurrence loop invariant",
            z3.Implies(
                z3.And(
                    z3.Implies(odd, f(n, x, a, b) == f(n - 1, step(x), a, b)),
                    f(2 * q, acc, a, b) == f(q, acc, aa, bb),
                ),
                f(n, x, a, b) == f(q, acc, aa, bb),
            ),
        )
        prove("recurrence termination", z3.Implies(n != 0, z3.ULT(q, n)))
    else:
        raise ValueError(kind)


SUM_CODE = """mov r8 (reg rdi)
shr r8 1
narrow (imul rcx (reg rdi))
narrow (sub rdi (imm 1))
narrow (or rdi (imm 1))
narrow (imul r8 (reg rdi))
narrow (imul r8 (reg rdx))
narrow (mov rax (reg rsi))
narrow (add rax (reg rcx))
narrow (add rax (reg r8))
ret
"""


REC_CODE = """narrow (mov rax (reg rsi))
label 0
cmp rdi (imm 0)
jcc equal 1
narrow (mov r8 (reg rax))
narrow (imul r8 (reg rdx))
narrow (add r8 (reg rcx))
test_imm size64 (reg rdi) 1
narrow (cmov not_equal rax (reg r8))
narrow (mov r9 (reg rcx))
narrow (imul rcx (reg rdx))
narrow (add rcx (reg r9))
narrow (imul rdx (reg rdx))
shr rdi 1
jmp 0
label 1
ret
"""


ARGS = """from RattleAssembly.Body use Argument, Implements, by_value, passed, unsigned
from RattleAssembly.Calls use Passed
from RattleAssembly.Proofs.Running use begin
from RattleAssembly.State use size32, size64
from Rattle.Code use body
from native.Nat use mod-mod, mod-add-mod, add-mod-mod, mul-mod-mod, mod-mul-mod
from std.List use List, [], ◌∷◌
from std.Option use some
from std.Path use refl, ◌≡◌

abbrev pub arguments : (n x a b : ℕ) → List Argument
arguments n x a b = [ by_value (unsigned size64) n, by_value (unsigned size32) x,
    by_value (unsigned size32) a, by_value (unsigned size32) b ]

abbrev pub call : (n x a b : ℕ) → List Passed
call n x a b = passed (arguments n x a b) tt

"""


SUM_PROOF = (
    """from Prim.Native.Nat use suc, zero, ℕ, bit_or, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌/◌, ◌^◌
from native.Bits use bit_and-two-pow-sub-one, bit_or-add-bit_and
from std.Logic use inl, inr, ◌⊎◌
"""
    + ARGS
    + """abbrev odd : ℕ → ℕ
odd n = bit_or ((n % 2 ^ 32 + 2 ^ 32 - 1) % 2 ^ 32 % 2 ^ 32) 1

odd_factor : (n : ℕ) → odd n ≡ (n + 2 ^ 32 - 1 + n % 2) % 2 ^ 32
odd_factor n = let x = (n % 2 ^ 32 + 2 ^ 32 - 1) % 2 ^ 32 % 2 ^ 32 in
    omega (bit_and-two-pow-sub-one 1 x, bit_or-add-bit_and x 1)

-- Keeping one multiple of 2^32 avoids natural subtraction at n = 0.
-- The odd successor adds that extra multiple, which disappears modulo 2^32.
abbrev tri : ℕ → ℕ
tri n = n / 2 * (n + 2 ^ 32 - 1 + n % 2)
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

-- The source loop, including its wrapping accumulator.
pub reference : (n x a b : ℕ) → ℕ
reference zero x a b = x % 2 ^ 32
reference (suc n) x a b = (reference n x a b + a * n + b) % 2 ^ 32

closed : (n x a b : ℕ)
    → reference n x a b ≡ (x + n * b + tri n * a) % 2 ^ 32
unfolding reference
closed zero x a b = omega
closed (suc n) x a b =
    elim (tri_step n) [
      | inl even ↦ rw (closed n x a b, even) omega
      | inr odd_case ↦ rw (closed n x a b, odd_case) omega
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
      (refl,
        rw (h.0, h.1.0, h.1.1.0, h.1.1.1.0, closed n x a b, odd_factor n)
          (simp (mod-mod, mod-add-mod, add-mod-mod, mul-mod-mod, mod-mul-mod) omega),
        tt);
}
"""
)


REC_PROOF = (
    """from std.Path use ap, sym, ◌∙◌
from Prim.Native.Nat use suc, zero, ℕ, bit_and, ◌%◌, ◌*◌, ◌+◌, ◌/◌, ◌<◌, ◌^◌
from RattleAssembly.Calls use Entry, registers_at, saved, word
from RattleAssembly.Proofs.Running use Contents, Job, From, job, run
from RattleAssembly.State use Registers, rax, rdi, rdx, rcx
from Rattle.Code use code
from native.Bits use bit_and-two-pow-sub-one
from native.Bool use eqb
from std.Bool use Bool, cond, not, true, false
from std.Logic use inl, inr, ◌⊎◌
"""
    + ARGS
    + """abbrev step : ℕ → ℕ → ℕ → ℕ
step x a b = (x * a + b) % 2 ^ 32

pub reference : (n x a b : ℕ) → ℕ
reference zero x a b = x % 2 ^ 32
reference (suc n) x a b = reference n (step x a b) a b

fits : (n x a b : ℕ) → reference n x a b < 2 ^ 32
unfolding reference
fits zero x a b = omega
fits (suc n) x a b = fits n (step x a b) a b

square : (x a b : ℕ)
    → step (step x a b) a b ≡ step x (a * a % 2 ^ 32) (step b a b)
square x a b =
    rw (← mod-add-mod (step x a b * a) (2 ^ 32) b, mod-mul-mod, mod-add-mod,
        ← mod-add-mod (x * (a * a % 2 ^ 32)) (2 ^ 32) (step b a b), mul-mod-mod,
        mod-add-mod, add-mod-mod) omega

pairs : (q x a b : ℕ)
    → reference (q + q) x a b ≡ reference q x (a * a % 2 ^ 32) (step b a b)
unfolding reference
pairs zero x a b = refl
pairs (suc q) x a b =
    let twice : suc q + suc q ≡ suc (suc (q + q)) = omega in
    rw (twice, square x a b) (pairs q _ a b)

abbrev pick : (n x a b : ℕ) → ℕ
pick n x a b = cond (not (eqb (bit_and n 1) 0)) (step x a b) x

halve : (n x a b : ℕ)
    → reference (n / 2) (pick n x a b) (a * a % 2 ^ 32) (step b a b) ≡ reference n x a b
unfolding reference
halve n x a b =
    let q = n / 2 in
    let cases : ((bit_and n 1 ≡ 0) × (n ≡ q + q))
        ⊎ ((bit_and n 1 ≡ 1) × (n ≡ suc (q + q))) = omega (bit_and-two-pow-sub-one 1 n) in
    elim cases [
      | inl even ↦ rw even.0 (sym (ap (λ i. reference i x a b) even.1 ∙ pairs q x a b))
      | inr odd ↦ rw odd.0 (sym (ap (λ i. reference i x a b) odd.1 ∙ pairs q (step x a b) a b))
    ]

cut_cond : (p : Bool) (u v : ℕ) → cond p u v % 2 ^ 32 ≡ cond p (u % 2 ^ 32) (v % 2 ^ 32)
cut_cond true u v = refl
cut_cond false u v = refl

mod _ (n x a b : ℕ) (e : Entry) where
  abbrev this : Job
  this = job code (call n x a b) (some (word size32 (reference n x a b))) e
  loop : (fuel : ℕ) (s : Registers) (c : Contents)
      → s.general rdi < fuel
      → saved s ≡ saved (registers_at e)
      → reference (s.general rdi) (s.general rax % 2 ^ 32) (s.general rdx % 2 ^ 32)
          (s.general rcx % 2 ^ 32) ≡ reference n x a b
      → From this 0 s c
  unfolding reference
  loop zero s c enough kept inv = absurd omega
  loop (suc fuel) s c enough kept inv =
      run (λ done.
          let empty : s.general rdi ≡ 0 = grind_qf in
          run (kept, (rw (← inv, empty) omega), tt),
        λ more.
          let pos : 0 < s.general rdi = grind_qf in
          loop fuel _ _ omega kept
            ((simp (cut_cond, mod-mod, mod-add-mod)
              (halve (s.general rdi) (s.general rax % 2 ^ 32)
                (s.general rdx % 2 ^ 32) (s.general rcx % 2 ^ 32))) ∙ inv))

pub implements : (n x a b : ℕ)
    → Implements body (arguments n x a b) (some (unsigned size32))
        (λ y _. y ≡ reference n x a b)
implements n x a b = record {
  result = reference n x a b;
  left = tt;
  is_valid = (fits n x a b, tt);
  is_allowed = refl;
  is_only = λ _ _ _ same. (same, refl);
  computes = begin omega λ e known.
      let h = known.passes in
      loop n x a b e (suc n) _ _ omega refl
        (rw (mod-mod, h.0, h.1.0, h.1.1.0, h.1.1.1.0));
}
"""
)


MEASURE = """mod generated;
use std::{hint::black_box, time::Instant};

fn sample(count: usize, mut f: impl FnMut() -> u32) -> f64 {
    let t = Instant::now();
    for _ in 0..count {
        black_box(f());
    }
    t.elapsed().as_secs_f64() * 1e9 / count as f64
}

fn measure(label: &str, runs: (usize, usize), mut native: impl FnMut() -> u32,
           mut pare: impl FnMut() -> u32) {
    assert_eq!(native(), pare());
    let (mut a, mut b) = ([0.0; 11], [0.0; 11]);
    for i in 0..a.len() {
        if i % 2 == 0 {
            a[i] = sample(runs.0, &mut native);
            b[i] = sample(runs.1, &mut pare);
        } else {
            b[i] = sample(runs.1, &mut pare);
            a[i] = sample(runs.0, &mut native);
        }
    }
    a.sort_by(f64::total_cmp);
    b.sort_by(f64::total_cmp);
    println!("{label} native={:.3}ns pare={:.3}ns speedup={:.3}x", a[5], b[5], a[5]/b[5]);
}

fn random(s: &mut u64) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 17) as u32
}

"""


SERIES_RS = """#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(n: u64, mut x: u32, a: u32, b: u32) -> u32 {
    for _i in 0..n {
        x = @STEP@;
    }
    x
}

// Independent full-count oracle for inputs too large for differential iteration.
fn oracle(n: u64, x: u32, a: u32, b: u32) -> u32 {
    @ORACLE@
}

fn main() {
    let mut seed = 67231;
    for i in 0..5000 {
        let (x, a, b) = (random(&mut seed), random(&mut seed), random(&mut seed));
        let n = if i < 100 { i } else { (random(&mut seed) % 4096) as u64 };
        assert_eq!(native(n,x,a,b), generated::apply(n,x,a,b));
        assert_eq!(oracle(n,x,a,b), generated::apply(n,x,a,b));
    }
    for n in [0,1,2,3,(1u64<<32)-1,1<<32,(1<<32)+1,1<<63,u64::MAX-1,u64::MAX] {
        for x in [0,1,u32::MAX,0x80000000] {
            for a in [0,1,2,u32::MAX,1664525] {
                for b in [0,1,u32::MAX,1013904223] {
                    assert_eq!(oracle(n,x,a,b),generated::apply(n,x,a,b));
                }
            }
        }
    }
    println!("differential=5000 full-width=800 passed");
    for n in [32, 1024, 1048576] {
        let runs = @RUNS@;
        measure(&format!("n={n}"), (runs,100000),
            || native(black_box(n),black_box(123),black_box(1664525),black_box(1013904223)),
            || generated::apply(black_box(n),black_box(123),black_box(1664525),black_box(1013904223)));
    }
}
"""


MATRIX = """// Repeated squaring of [[a,b],[0,1]] via ordinary 2x2 matrix products.
    type Matrix = [[u32;2];2];
    fn mul(p:Matrix, q:Matrix) -> Matrix {
        std::array::from_fn(|i| std::array::from_fn(|j|
            p[i][0].wrapping_mul(q[0][j]).wrapping_add(p[i][1].wrapping_mul(q[1][j]))))
    }
    let mut m = [[a,b],[0,1]];
    let mut r = [[1,0],[0,1]];
    for bit in 0..64 {
        if n >> bit & 1 != 0 { r = mul(r,m); }
        m = mul(m,m);
    }
    r[0][0].wrapping_mul(x).wrapping_add(r[0][1])"""

TRIANGLE = """let n = n as u128;
    let pairs = (n*n.saturating_sub(1)/2) as u32;
    x.wrapping_add(pairs.wrapping_mul(a)).wrapping_add((n as u32).wrapping_mul(b))"""


def synthesize(kind, upstream=UPSTREAM, out=None):
    verify_series(kind)
    if kind == "affine_sum":
        ops, theorem = SUM_CODE, SUM_PROOF
        step = "x.wrapping_add(a.wrapping_mul(_i as u32).wrapping_add(b))"
        oracle, runs = TRIANGLE, "100000"
    else:
        ops, theorem = REC_CODE, REC_PROOF
        step = "a.wrapping_mul(x).wrapping_add(b)"
        oracle, runs = MATRIX, "(4000000 / n as usize).max(4)"
    params = "n: u64, x: u32, a: u32, b: u32"
    rust = MEASURE + SERIES_RS.replace("@STEP@", step).replace(
        "@ORACLE@", oracle
    ).replace("@RUNS@", runs)
    return build(
        upstream,
        out,
        "pare_" + kind,
        ops.splitlines(),
        {"Proof": theorem},
        SERIES_BRIDGE,
        (params, params, "n, x, a, b"),
        rust,
    )


if __name__ == "__main__":
    args = cli(KINDS)
    synthesize(args.kind, args.rattle, args.out)
