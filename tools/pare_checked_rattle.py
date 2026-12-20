"""Early-exit dword maps. A failing vector is retried one element at a time."""

import pare_series_rattle as shared

import proof

ADD, SUB, UINT = KINDS = ("add_i32", "sub_i32", "add_u32")


def abi(kind):
    ty = "u32" if kind == UINT else "i32"
    return f"a: *const {ty}, b: *const {ty}, out: *mut {ty}, len: usize -> usize"


def bridge(kind):
    from pare_wave3_rattle import word_bridge

    return word_bridge("a b out", 4)


def arithmetic(kind, dst=2, flag=3):
    op = "vpsub" if kind == SUB else "vpadd"
    masks = {
        ADD: [
            f"vxor size32 {flag} 0 (vreg {dst})",
            f"vxor size32 4 1 (vreg {dst})",
            f"vand size32 {flag} {flag} (vreg 4)",
        ],
        SUB: [
            f"vxor size32 {flag} 0 (vreg 1)",
            f"vxor size32 4 0 (vreg {dst})",
            f"vand size32 {flag} {flag} (vreg 4)",
        ],
        UINT: [
            f"vpminu size32 {flag} 0 (vreg {dst})",
            f"vpcmpeq size32 {flag} {flag} (vreg 0)",
        ],
    }
    return [f"{op} size32 {dst} 0 (vreg 1)", *masks[kind]]


def unrolled(kind):
    join = "vand" if kind == UINT else "vor"
    ops = ["label 5", "lea r9 (at rax 32)", "cmp r9 (reg rcx)", "jcc above 0"]
    for j in range(4):
        ops += [
            f"vmov 0 (vaddress (indexed rdi rax size32 {32 * j}))",
            f"vmov 1 (vaddress (indexed rsi rax size32 {32 * j}))",
            *arithmetic(kind, 5 + j, 9 + j),
        ]
    ops += [
        "label 6",
        f"{join} size32 9 9 (vreg 10)",
        f"{join} size32 11 11 (vreg 12)",
        f"{join} size32 9 9 (vreg 11)",
        "vpmovmsk size32 r8 9",
        f"cmp r8 (imm {255 if kind == UINT else 0})",
        "jcc not_equal 0",
    ]
    ops += [f"vstore (indexed rdx rax size32 {32 * j}) {5 + j}" for j in range(4)]
    return ops + ["mov rax (reg r9)", "jmp 5"]


def instructions(kind):
    # VMOVMSKPS selects only bit 31 of each dword. A byte movemask would
    # spuriously flag bits 7, 15 and 23 of the signed overflow expression.
    ops = arithmetic(kind)
    return [
        "mov rax (imm 0)",
        *unrolled(kind),
        "label 0",
        "lea r9 (at rax 8)",
        "cmp r9 (reg rcx)",
        "jcc above 1",
        "vmov 0 (vaddress (indexed rdi rax size32 0))",
        "vmov 1 (vaddress (indexed rsi rax size32 0))",
        *ops,
        "label 3",
        "vpmovmsk size32 r8 3",
        f"cmp r8 (imm {255 if kind == UINT else 0})",
        "jcc not_equal 1",
        "vstore (indexed rdx rax size32 0) 2",
        "mov rax (reg r9)",
        "jmp 0",
        "label 1",
        "cmp rax (reg rcx)",
        "jcc above_or_equal 2",
        "vmovss 0 (indexed rdi rax size32 0)",
        "vmovss 1 (indexed rsi rax size32 0)",
        *[f"narrow ({op})" for op in ops],
        "label 4",
        "vmovd_out r8 3",
        "narrow (test r8 r8)",
        "jcc not_negative 2" if kind == UINT else "jcc negative 2",
        "vstoress (indexed rdx rax size32 0) 2",
        "inc rax",
        "jmp 1",
        "label 2",
        "vzeroupper",
        "ret",
    ]


def unrolled_proof(unsigned, proof_name):
    join, lemma = ("both", "intersection") if unsigned else ("either", "union")
    polarity = "not " if unsigned else ""
    good, constant = ("true", "ones") if unsigned else ("false", "zeros")
    indices = ["i" + " + 8" * j for j in range(4)]
    next_index = indices[-1] + " + 8"
    reads = "\n            ".join(
        f"within {a} ({i}) omega (" for i in indices for a in [0, 1]
    )
    writes = "\n            ".join(f"within 2 ({i}) omega (" for i in indices)
    views = "\n".join(
        f"""        → ((j : ℕ) → j < 8 → lane size32 j (s.vector {5 + k}) ≡ value ({i} + j))
        → ((j : ℕ) → j < 8 → signs (s.vector {9 + k}) j ≡ {polarity}(hit ({i} + j)))"""
        for k, i in enumerate(indices)
    )
    lanes = "\n".join(
        [
            f"""                (λ j h. simp (lane-joined, p.left_at, p.right_at, mod-mod))
                (λ j h. simp (lane-joined, p.left_at, p.right_at, mod-mod)
                    ({proof_name} _ _ omega omega))"""
        ]
        * 4
    )
    prefixes = "\n".join(
        f"""            let free{k + 1} = extend hit ({i}) 8 free{k} λ j h.
                  grind_qf only (clear j h, flags{k} j h) in"""
        for k, i in enumerate(indices)
    )
    return f"""
    check32 : (i : ℕ) (s : Registers) (c : Contents) → Progress e i s c → i + 32 ≤ n
        → s.general r9 ≡ i + 32
{views}
        → ((t : Registers) (d : Contents) → Progress e ({next_index}) t d → From this 5 t d)
        → From this 6 s c
    check32 i s c p room next r0 flags0 r1 flags1 r2 flags2 r3 flags3 go =
        let regs = p.regs in
        let lo = {join} (s.vector 9) (s.vector 10) in
        let hi = {join} (s.vector 11) (s.vector 12) in
        run (λ failed. blocks (suc n) i _ _ omega (record {{
              kept = p.kept; regs = regs; left_at = p.left_at; right_at = p.right_at;
              filled = p.filled; before = p.before }}),
          λ safe.
            let eq : with_bits 8 (signs ({join} lo hi)) ≡ with_bits 8 (λ _. {good}) =
                grind_qf only (safe, {constant}) in
            let all = uniform ({join} lo hi) {good} eq in
            let clear = λ (j : ℕ) (h : j < 8).
                  rw ({lemma} lo hi j h, {lemma} (s.vector 9) (s.vector 10) j h,
                      {lemma} (s.vector 11) (s.vector 12) j h) at (all j h) in
            let free0 = p.before in
{prefixes}
            {writes}
              go _ _ (record {{
                kept = p.kept; regs = omega; left_at = p.left_at; right_at = p.right_at;
                filled = fills (fills (fills (fills p.filled r0) r1) r2) r3;
                before = free4
              }}))))))

    groups : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → From this 5 s c
    groups zero i s c fuel p = absurd (omega p.regs)
    groups (suc left) i s c fuel p =
        let regs = p.regs in
        run (λ short. blocks (suc left) i _ _ fuel (record {{
              kept = p.kept; regs = regs; left_at = p.left_at; right_at = p.right_at;
              filled = p.filled; before = p.before }}),
          λ more.
            let room : i + 32 ≤ n = grind_qf in
            {reads}
              check32 i _ _ (record {{
                kept = p.kept; regs = regs; left_at = p.left_at; right_at = p.right_at;
                filled = p.filled; before = p.before }}) room omega
{lanes}
                (λ t d q. groups left ({next_index}) t d omega q))))))))))
"""


def checked_proof(kind):
    unsigned = kind == UINT
    operation = "diff" if kind == SUB else "sum"
    proof_name = {ADD: "signed_add", SUB: "signed_sub", UINT: "unsigned_add"}[kind]
    polarity = "not " if unsigned else ""
    good = "true" if unsigned else "false"
    constant = "ones" if unsigned else "zeros"
    return f"""from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Calls use Computes, Entry, Passed, pointer, registers_at, saved, scalar, word
from RattleAssembly.Proofs.Filling use IsFilled, fills, unfilled
from RattleAssembly.Proofs.Lanes use lane-first, lane-joined, lane-lt
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, lane, r9, rax, rcx, rdi, rdx, rsi, size32, size64
from RattleAssembly.Vector use with_bits
from Rattle.Bytes use Free, advance, extend, first, unique
from Rattle.Checked use {"both, intersection" if unsigned else "either, union"}, after, {kind}, {constant}, {operation}, {proof_name}, prefix, signs, uniform
from Rattle.Code use code
from native.Bits use bit_and_self
from native.Nat use mod-mod
from std.Bool use Bool, {"not" if unsigned else "false"}, true
from std.List use List, [], ◌∷◌
from std.Option use none, some
from std.Path use refl, ◌≡◌

mod _ (a b out : ℕ → ℕ) (n : ℕ) where
  abbrev hit : ℕ → Bool
  hit j = {kind} (a j % 2 ^ 32) (b j % 2 ^ 32)

  abbrev value : ℕ → ℕ
  value j = {operation} (a j % 2 ^ 32) (b j % 2 ^ 32)

  abbrev pub answer : ℕ
  answer = first hit n

  abbrev pub call : List Passed
  call = [ pointer size32 n (λ i. a i % 2 ^ 32) none, pointer size32 n (λ i. b i % 2 ^ 32) none,
           pointer size32 n out (some (after out value answer)), scalar (word size64 n) ]

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ e.general rsi)
        × (s.general rdx ≡ e.general rdx) × (s.general rcx ≡ n) × (s.general rax ≡ i) × i ≤ n
    left_at : (j : ℕ) → c 0 j ≡ a j % 2 ^ 32
    right_at : (j : ℕ) → c 1 j ≡ b j % 2 ^ 32
    filled : IsFilled i out value (c 2)
    before : Free hit i

  mod _ (e : Entry) (bounds : (e.general rdi + 4 * n < 2 ^ 64)
      × (e.general rsi + 4 * n < 2 ^ 64) × (e.general rdx + 4 * n < 2 ^ 64) × 4 * n < 2 ^ 63) where
    abbrev this : Job
    this = job code call (some (word size64 answer)) e

    finish : (i : ℕ) (s : Registers) (c : Contents) → Progress e i s c
        → (i < n → hit i ≡ true) → From this 2 s c
    finish i s c p found =
        let regs = p.regs in
        let stop = unique hit n i (omega, p.before, found) in
        run (p.kept, omega, (λ j _. prefix out value (c 2) i answer p.filled stop j, tt))

    one : (i : ℕ) (s : Registers) (c : Contents) → Progress e i s c → i < n
        → lane size32 0 (s.vector 2) ≡ value i → signs (s.vector 3) 0 ≡ {polarity}(hit i)
        → ((t : Registers) (d : Contents) → Progress e (i + 1) t d → From this 1 t d)
        → From this 4 s c
    one i s c p room result flag go =
        let regs = p.regs in
        let cut : lane size32 0 (s.vector 3) % 2 ^ 32 ≡ lane size32 0 (s.vector 3) =
              omega (lane-lt size32 0 (s.vector 3)) in
        run (λ found.
            let yes = rw (bit_and_self, cut) at found in
            finish i _ _ (record {{
                kept = p.kept; regs = regs; left_at = p.left_at; right_at = p.right_at;
                filled = p.filled; before = p.before }}) (λ _. grind_qf only (yes, flag)),
          λ safe.
            let no = rw (bit_and_self, cut) at safe in
            within 2 i omega (
              go _ _ (record {{
                kept = p.kept; regs = omega; left_at = p.left_at; right_at = p.right_at;
                before = advance hit i p.before (grind_qf only (no, flag));
                filled = fills p.filled λ k h.
                  let same : i + k ≡ i = omega in
                  rw (lane-first size32 k _ h, result, same) omega
              }})))

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → From this 1 s c
    singles zero i s c fuel p = absurd (omega p.regs)
    singles (suc left) i s c fuel p =
        let regs = p.regs in
        run (λ done. finish i _ _ (record {{
              kept = p.kept; regs = regs; left_at = p.left_at; right_at = p.right_at;
              filled = p.filled; before = p.before }}) (λ lt. absurd grind_qf),
          λ more.
            let room : i < n = grind_qf in
            let small : 0 < 4 = omega in
            within 0 i omega (within 1 i omega (
              one i _ _ (record {{
                kept = p.kept; regs = regs; left_at = p.left_at; right_at = p.right_at;
                filled = p.filled; before = p.before }}) room
                (simp (lane-joined, lane-first size32 0 _ omega, p.left_at, p.right_at, mod-mod))
                (simp (lane-joined, lane-first size32 0 _ omega, p.left_at, p.right_at, mod-mod)
                    ({proof_name} _ _ omega omega))
                (λ t d q. singles left (i + 1) t d omega q))))

    check : (i : ℕ) (s : Registers) (c : Contents) → Progress e i s c → i + 8 ≤ n
        → s.general r9 ≡ i + 8
        → ((j : ℕ) → j < 8 → lane size32 j (s.vector 2) ≡ value (i + j))
        → ((j : ℕ) → j < 8 → signs (s.vector 3) j ≡ {polarity}(hit (i + j)))
        → ((t : Registers) (d : Contents) → Progress e (i + 8) t d → From this 0 t d)
        → From this 3 s c
    check i s c p room next results flags go =
        let regs = p.regs in
        run (λ failed. singles (suc n) i _ _ omega (record {{
              kept = p.kept; regs = regs; left_at = p.left_at; right_at = p.right_at;
              filled = p.filled; before = p.before }}),
          λ safe.
            let eq : with_bits 8 (signs (s.vector 3)) ≡ with_bits 8 (λ _. {good}) =
                grind_qf only (safe, {constant}) in
            let all = uniform (s.vector 3) {good} eq in
            within 2 i omega (
              go _ _ (record {{
                kept = p.kept; regs = omega; left_at = p.left_at; right_at = p.right_at;
                filled = fills p.filled results;
                before = extend hit i 8 p.before λ j h. grind_qf only (all j h, flags j h)
              }})))

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents) → n < i + fuel
        → Progress e i s c → From this 0 s c
    blocks zero i s c fuel p = absurd (omega p.regs)
    blocks (suc left) i s c fuel p =
        let regs = p.regs in
        run (λ short. singles (suc left) i _ _ fuel (record {{
              kept = p.kept; regs = regs; left_at = p.left_at; right_at = p.right_at;
              filled = p.filled; before = p.before }}),
          λ more.
            let room : i + 8 ≤ n = grind_qf in
            within 0 i omega (within 1 i omega (
              check i _ _ (record {{
                kept = p.kept; regs = regs; left_at = p.left_at; right_at = p.right_at;
                filled = p.filled; before = p.before }}) room omega
                (λ j h. simp (lane-joined, p.left_at, p.right_at, mod-mod))
                (λ j h. simp (lane-joined, p.left_at, p.right_at, mod-mod)
                    ({proof_name} _ _ omega omega))
                (λ t d q. blocks left (i + 8) t d omega q))))

{unrolled_proof(unsigned, proof_name)}
  pub implements : Computes code call (some (word size64 answer))
  implements = begin omega λ e known.
      let h = known.passes in
      groups e omega (suc n) 0 _ _ omega (record {{
        kept = refl; regs = omega; left_at = λ _. refl; right_at = λ _. refl;
        filled = unfilled; before = λ j b. absurd omega }})
"""


def modules(kind):
    return {
        "Code": shared.code_module(instructions(kind)),
        "Proof": checked_proof(kind),
        **{
            name: (proof.ROOT / f"proof/synthesis/{name}.antt").read_text()
            for name in ("Checked", "Bytes")
        },
    }


def mutations(kind):
    yield "batch", "groups", "lea r9 (at rax 32)", "lea r9 (at rax 31)"
    yield "combine", "check32", "vpmovmsk size32 r8 9", "vpmovmsk size32 r8 10"
    op, *rest = arithmetic(kind)
    yield (
        "arithmetic",
        "blocks",
        op,
        op.replace("vpsub", "vpadd") if kind == SUB else op.replace("vpadd", "vpsub"),
    )
    yield "predicate", "blocks", rest[0], rest[0].replace("3 0", "3 1")
    yield "mask", "check", "vpmovmsk size32 r8 3", "vpmovmsk size32 r8 2"
    yield (
        "output",
        "check",
        "vstore (indexed rdx rax size32 0) 2",
        "vstore (indexed rdx rax size32 0) 3",
    )
    yield "tail", "one", "vmovd_out r8 3", "vmovd_out r8 2"
    yield (
        "prefix",
        "one",
        "vstoress (indexed rdx rax size32 0) 2",
        "vstoress (indexed rdx rax size32 0) 3",
    )
    yield "return", "finish", "vzeroupper", "inc rax"
