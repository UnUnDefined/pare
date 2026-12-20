#!/usr/bin/env python3
"""Generate a four-way AVX2 fold, a scalar specification, and a linked AnTT proof.

Example: python tools/pare_reduce_rattle.py sat_add_shr --shift 3
The proof handles a nonempty batch before combining the vector result with
init. A short or empty slice goes straight to the scalar loop. In particular,
clamping must never change init on an empty slice.
"""

import re

import pare_series_rattle as shared
import z3

import proof

MAX = (1 << 32) - 1
KINDS = ("sat_add", "min", "max", "and", "or", "clamped_sat_add", "sat_add_shr")


def discover(kind, shift=0):
    """Synthesize a constant or k from examples, then discharge the universal law."""
    if kind not in KINDS or type(shift) is not int or not 0 <= shift < 32:
        raise ValueError((kind, shift))
    if kind != "sat_add_shr" and shift:
        raise ValueError("only sat_add_shr has a shift")
    x, y, k, c = z3.BitVecs("x y k c", 32)
    use_k = z3.Bool("use_k")

    def minimum(a, b):
        return z3.If(z3.ULT(a, b), a, b)

    def step(a, b, key):
        if kind == "min":
            return minimum(a, b)
        if kind == "max":
            return z3.If(z3.UGT(a, b), a, b)
        if kind == "and":
            return a & b
        if kind == "or":
            return a | b
        b = z3.LShR(b, shift)
        total = z3.If(z3.ULT(a + b, a), z3.BitVecVal(MAX, 32), a + b)
        return minimum(total, key) if kind == "clamped_sat_add" else total

    solver = z3.Solver()
    for key in (0, 1, MAX):
        for val in (0, MAX):
            arg = z3.If(use_k, z3.BitVecVal(key, 32), c)
            solver.add(step(arg, z3.BitVecVal(val, 32), key) == arg)
    if solver.check() != z3.sat:
        raise ValueError("no candidate absorber")
    model = solver.model()
    stop = "k" if z3.is_true(model.eval(use_k)) else model.eval(c).as_long()
    value = k if stop == "k" else z3.BitVecVal(stop, 32)
    shared.prove(
        f"{kind} absorber {stop}", z3.ForAll([k, x], step(value, x, k) == value)
    )
    if kind == "clamped_sat_add":
        shared.prove("clamped threshold", z3.Implies(z3.UGE(y, k), step(y, x, k) == k))
    return stop


def instructions(kind, shift, stop):
    sat = kind in ("sat_add", "sat_add_shr", "clamped_sat_add")
    clamp = kind == "clamped_sat_add"
    identity = MAX if kind in ("min", "and") else 0
    result = "reg rcx" if clamp else f"imm {stop}"
    # The length guard keeps the empty-slice case out of the init >= k path.
    width = 32 if sat else 128
    ops = [
        "narrow (mov rax (reg rdx))",
        "mov r8 (imm 0)",
        f"cmp rsi (imm {width})",
        "jcc below 2",
        f"narrow (cmp rdx ({result}))",
        "jcc above_or_equal 5" if clamp else "jcc equal 5",
    ]

    def splat(v, reg):
        return [f"vmovd {v} {reg}", f"vpbroadcast size32 {v} (vreg {v})"]

    ops += [f"narrow (mov rdx (imm {identity}))"] + splat(0, "rdx")
    if clamp:
        ops += splat(7, "rcx") + [f"narrow (mov r11 (imm {MAX}))"] + splat(6, "r11")
    else:
        ops += [f"narrow (mov r11 (imm {stop}))"] + splat(7, "r11")
    ones = 6 if clamp else 7
    vector = {"min": "vpminu", "max": "vpmaxu", "or": "vor", "and": "vand"}.get(kind)

    # YMM0 accumulates eight stripes. YMM1..4 form two independent
    # pairs. Clamp the sum at k just once per batch, before testing it.
    # AVX2 has no unsigned saturating dword add. min(a, MAX-b)+b fits.
    def combine(a, b, narrow=False):
        if sat:
            seq = [
                f"vpsub size32 5 {ones} (vreg {b})",
                f"vpminu size32 5 {a} (vreg 5)",
                f"vpadd size32 {a} 5 (vreg {b})",
            ]
            if clamp and a == 0 and not narrow:
                seq += [f"vpminu size32 {a} {a} (vreg 7)"]
        else:
            seq = [f"{vector} size32 {a} {a} (vreg {b})"]
        return [f"narrow ({i})" if narrow else i for i in seq]

    ops += ["label 0"]
    if not sat:
        # One non-faulting hint per pair of cache lines, one page ahead.
        # Only the sixteen guarded vector operands read the slice.
        ops += [
            f"prefetcht0 (indexed rdi r8 size32 {4096 + offset})"
            for offset in range(0, 512, 128)
        ]
    for j in range(width // 8):
        mem = f"(vaddress (indexed rdi r8 size32 {32 * j}))"
        if sat:
            ops += [f"vmov {j + 1} {mem}"]
            if shift:
                ops += [f"vpsrl size32 {j + 1} {j + 1} {shift}"]
            if j % 2:
                ops += combine(j, j + 1)
        else:
            # Four independent chains, one test per 512 bytes.
            dst = 1 + j // 4
            if j % 4:
                ops += [f"{vector} size32 {dst} {dst} {mem}"]
            else:
                ops += [f"vmov {dst} {mem}"]
    if not sat:
        ops += combine(1, 2) + combine(3, 4)
    ops += combine(1, 3) + combine(0, 1)
    # Any one absorbing stripe suffices. The converse need not hold
    # when several stripes together (or init) would cause absorption.
    ops += [
        f"add r8 (imm {width})",
        "label 1",
        "vpcmpeq size32 5 0 (vreg 7)",
        "vpmovmsk size8 r10 5",
        "test r10 r10",
        "jcc not_equal 5",
        f"lea r9 (at r8 {width})",
        "cmp rsi (reg r9)",
        "jcc above_or_equal 0",
        "label 4",
    ]
    for move in ("vextract 1 0", "narrow (vpshufd 1 0 78)", "narrow (vpshufd 1 0 177)"):
        ops += [move] + combine(0, 1, True)
    if sat:
        scalar = [
            "add rax (reg r11)",
            f"mov r11 (imm {MAX})",
            "cmov below rax (reg r11)",
        ]
        if clamp:
            scalar += ["cmp rcx (reg rax)", "cmov below rax (reg rcx)"]
    elif kind == "max":
        scalar = ["cmp rax (reg r11)", "cmov below rax (reg r11)"]
    elif kind == "min":
        scalar = ["cmp r11 (reg rax)", "cmov below rax (reg r11)"]
    else:
        scalar = [f"{kind} rax (reg r11)"]
    scalar = [f"narrow ({i})" for i in scalar]
    ops += ["vmovd_out r11 0"] + scalar
    ops += [
        "label 2",
        "cmp r8 (reg rsi)",
        "jcc above_or_equal 3",
        "narrow (mov r11 (mem (indexed rdi r8 size32 0)))",
    ]
    if shift:
        ops += [f"narrow (shr r11 {shift})"]
    return (
        ops
        + scalar
        + [
            "inc r8",
            "jmp 2",
            "label 3",
            "vzeroupper",
            "ret",
            "label 5",
            f"narrow (mov rax ({result}))",
            "vzeroupper",
            "ret",
        ]
    )


def theorem(kind, shift, stop):
    sat = kind in ("sat_add", "sat_add_shr", "clamped_sat_add")
    clamp = kind == "clamped_sat_add"
    item = "get_or src i 0 % 2 ^ 32"
    if shift:
        item = f"({item}) / 2 ^ {shift}"
    width = 32 if sat else 128
    # Match the group offsets in the lemma definitionally.
    indices = []
    for j in range(0, width, 8):
        index = "i"
        if j >= 32:
            index += f" + {j // 32 * 32}"
        if j % 32:
            index += f" + {j % 32}"
        indices.append(index if not j else f"({index})")
    fields = {
        "WIDTH": width,
        "LEMMA": "batch" if sat else "batch128",
        "LOADS": "\n          ".join(f"within 0 {idx} omega (" for idx in indices),
        "END": ")" * len(indices),
        "ID": MAX if kind in ("min", "and") else 0,
        "STOP": "k % 2 ^ 32" if clamp else stop,
        "ITEM": item,
        "LIMIT": "" if kind == "max" else ", by_value (unsigned size32) k",
        "BOUND": "s.general rcx ≡ e.general rcx"
        if kind == "max"
        else "s.general rcx % 2 ^ 32 ≡ k",
        "FIRST": "omega" if clamp else "(law.unit _ z omega)",
        "MOD": "from native.Nat use mod-mod",
        "ASSOC": "omega",
        "COMM": "omega",
        "ABSORB": "omega",
        "UNIT": "omega",
        "STABLE": "refl",
        "EARLY": "sym final",
        "ONES": "",
        "KEEP": "",
        "INIT": "",
    }
    if kind in ("and", "or"):
        bit = f"bit_{kind}"
        fields.update(
            NAT=bit + ", ",
            OP=f"{bit} a b % 2 ^ 32",
            LIB=f"from native.Bits use {bit}-mod-two-pow, {bit}_assoc, {bit}_comm, bit_and-two-pow-sub-one",
            ASSOC=f"simp ({bit}-mod-two-pow, mod-mod, {bit}_assoc)",
            COMM=f"rw ({bit}_comm a b)",
            SCALAR="refl",
            BATCH="simp (lane-joined, p.source)",
            HORIZONTAL="simp (lane-joined, high, mod-mod)",
        )
        if kind == "and":
            fields["LIB"] += ", zero-bit_and"
            fields["ABSORB"] = "rw (zero-bit_and)"
            fields["UNIT"] = (
                "rw (bit_and-two-pow-sub-one 32 a, mod-mod, mod-eq_of_lt h)"
            )
            fields["LIB"] += "\nfrom native.Nat use mod-eq_of_lt"
        else:
            fields["LIB"] += ", bit_or-add-bit_and, bit_or-zero"
            fields["ABSORB"] = (
                "rw (bit_or_comm 4294967295 a) (omega (bit_or-add-bit_and a 4294967295, bit_and-two-pow-sub-one 32 a))"
            )
            fields["UNIT"] = "rw (bit_or-zero, mod-eq_of_lt h)"
            fields["LIB"] += "\nfrom native.Nat use mod-eq_of_lt"
    else:
        cap = "(k % 2 ^ 32)" if clamp else str(MAX)
        op = "max" if kind == "max" else "min"
        fields.update(
            NAT=op + ", " + ("◌/◌, " if shift else ""),
            OP=f"min (a + b) {cap}"
            if sat
            else f"{op} (a % 2 ^ 32) (b % 2 ^ 32) % 2 ^ 32",
            LIB=f"from Rattle.Word use choose_{op}" + (", add_carry" if sat else ""),
        )
        horizontal = batch = f"choose_{op}"
        if not sat:
            # Express min/max on words so every intermediate lane matches
            # its Rattle truncation after mod-mod simplification.
            fields["MOD"] = "from native.Nat use mod-mod, mod-eq_of_lt"
            batch += ", mod-mod, mod-eq_of_lt small"
            horizontal += ", mod-mod, mod-eq_of_lt (lane-lt size32 _ (s.vector 0))"
        if sat:
            horizontal += ", mod-mod, add_carry"
            batch += ", w.broadcast"
        if clamp:
            horizontal += ", w.full, sat_lane, sat_mod"
            batch += ", w.full, sat_mod"
            fields["LIB"] += """
from Prim.Native.Nat use ◌-◌

sat_lane : (a v i : ℕ)
    → let b = at32 v i in
      (min a ((4294967295 + 2 ^ 32 - b) % 2 ^ 32) % 2 ^ 32 + b) % 2 ^ 32
          ≡ min (a + b) 4294967295
sat_lane a v i = omega (lane-lt size32 i v)

sat_mod : (a v : ℕ)
    → let b = v % 2 ^ 32 in
      (min a ((4294967295 + 2 ^ 32 - b) % 2 ^ 32) % 2 ^ 32 + b) % 2 ^ 32
          ≡ min (a + b) 4294967295
sat_mod a v = omega
"""
            fields.update(
                STABLE="omega",
                EARLY="omega (w.progress.limit, final)",
                ONES=f"\n    full : (j : ℕ) → j < 8 → at32 (s.vector 6) j ≡ {MAX}",
                KEEP="; full = w.full",
                INIT="\n              full = λ j bound. simp (lane-joined) omega;",
            )
        elif sat:
            horizontal += ", w.broadcast"
        bounds = ", ".join(f"lane-lt size32 {j} (s.vector 0)" for j in range(8))
        fields["SCALAR"] = (
            "simp (add_carry, choose_min, mod-mod) (omega p.limit)"
            if clamp
            else "simp (mod-mod, add_carry) omega"
            if sat
            else f"simp (choose_{op}) omega"
        )
        fields["HORIZONTAL"] = (
            f"simp (lane-joined, high, {horizontal}) (omega only ({bounds}, w.progress.limit))"
        )
        fields["BATCH"] = f"simp (lane-joined, p.source, {batch})" + (
            " omega" if sat else ""
        )
    fields["PRECHECK"] = (
        """let first : reference 1 ≡ stop =
                    rw (next op item (x % 2 ^ 32) 0, start op item (x % 2 ^ 32)) grind_qf in
                let final = remains op id stop law item (x % 2 ^ 32) 1 (length src)
                    grind_qf first in
                run (refl, omega, tt)"""
        if clamp
        else """let first : reference 0 ≡ stop = rw (start op item (x % 2 ^ 32)) grind_qf in
                let final = remains op id stop law item (x % 2 ^ 32) 0 (length src)
                    omega first in
                run (refl, sym final, tt)"""
    )
    return re.sub(r"@([A-Z]+)@", lambda m: str(fields[m[1]]), TEMPLATE)


BRIDGE_TEMPLATE = (
    shared.BRIDGE
    + """from Prim.Native.Nat use ◌*◌
from Rattle.Proof use arguments, call, implements, answer
from native.List use length
from std.List use List, [], ◌∷◌
"""
    + shared.ENCODING
    + """
pub record Layout (e : Entry) (src : List ℕ) (x@PARAM@ : ℕ) : Type 0 where
  src_end : e.general rdi + 4 * length src < 2 ^ 64
  src_size : 4 * length src < 2 ^ 63
  count : e.general rsi ≡ length src
  init : e.general rdx % 2 ^ 32 ≡ x
@LIMIT@  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : (src : List ℕ) (x@PARAM@ : ℕ)
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) → Layout e src x@PARAM@ → Passes e (call src x@ARG@) 0 0)
    × Implements body (arguments src x@ARG@) (some (unsigned size32))
        (λ y _. y ≡ answer src x@ARG@)
bridge src x@PARAM@ = (encoding,
    (λ e h. ((h.src_end, h.src_size), (h.count, (h.init, @PROOF@
        (h.alignment, h.frame, (omega h.stack_end, omega))))))@END@,
    implements src x@ARG@)
"""
)


def bridge(kind):
    # Specialize the generic proof to a three-argument SysV max leaf.
    if kind == "max":
        fields = {"LIMIT": "", "PARAM": "", "ARG": " 0", "PROOF": "", "END": ""}
    else:
        fields = {
            "LIMIT": "  limit : e.general rcx % 2 ^ 32 ≡ k\n",
            "PARAM": " k",
            "ARG": " k",
            "PROOF": "(h.limit,",
            "END": ")",
        }
    return re.sub(r"@([A-Z]+)@", lambda m: fields[m[1]], BRIDGE_TEMPLATE)


TEMPLATE = """from Prim.Native.Nat use suc, zero, ℕ, @NAT@◌%◌, ◌*◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use Argument, Implements, by_value, passed, shared_slice, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved, word
from RattleAssembly.Proofs.Lanes use lane-joined, lane-lt
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, lane, joined, r8, rax, rcx, rdi, rsi, size32
from Rattle.Code use body, code
from Rattle.Reduce use
    Laws, Op, at32, @LEMMA@, bounded, fold, high, horizontal, next, remains, start, triggered
from native.List use get_or, length
@MOD@
from std.List use List, [], ◌∷◌
from std.Option use some
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

@LIB@

abbrev pub arguments : List ℕ → ℕ → ℕ → List Argument
arguments src x k = [ shared_slice (unsigned size32) src, by_value (unsigned size32) x@LIMIT@ ]

abbrev pub call : List ℕ → ℕ → ℕ → List Passed
call src x k = passed (arguments src x k) tt

mod _ (src : List ℕ) (x k : ℕ) where
  abbrev op : Op
  op a b = @OP@

  abbrev id : ℕ
  id = @ID@

  abbrev stop : ℕ
  stop = @STOP@

  law : Laws op id stop
  law = record {
    assoc = λ a b c. @ASSOC@;
    comm = λ a b. @COMM@;
    absorbs = λ a. @ABSORB@;
    unit = λ a b h. @UNIT@;
    stable = @STABLE@;
    fits = λ a b ha hb. omega;
  }

  abbrev item : ℕ → ℕ
  item i = @ITEM@

  -- A genuine scalar left fold, before striping or early termination.
  abbrev pub reference : ℕ → ℕ
  reference i = fold op item (x % 2 ^ 32) i

  abbrev pub answer : ℕ
  answer = reference (length src)

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ length src)
        × (s.general r8 ≡ i) × i ≤ length src
    limit : @BOUND@
    source : (j : ℕ) → c 0 j ≡ get_or src j 0

  record Wide (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    progress : Progress e i s c
    seed : s.general rax % 2 ^ 32 ≡ x % 2 ^ 32
    broadcast : (j : ℕ) → j < 8 → at32 (s.vector 7) j ≡ stop@ONES@

  mod _ (e : Entry) (bounds : e.general rdi + 4 * length src < 2 ^ 64) where
    abbrev this : Job
    this = job code (call src x k) (some (word size32 answer)) e

    singles : (fuel i : ℕ) (s : Registers) (c : Contents) → length src < i + fuel
        → Progress e i s c → s.general rax % 2 ^ 32 ≡ reference i → From this 2 s c
    singles zero i s c fuel p acc = absurd (omega p.regs)
    singles (suc left) i s c fuel p acc =
        let regs = p.regs in
        run (λ done.
            let end : i ≡ length src = grind_qf in
            run (p.kept, acc ∙ ap reference end, tt),
          λ more.
            let enough : i < length src = grind_qf in
            within 0 i omega (
              singles left (i + 1) _ _ omega
                (record { kept = p.kept; regs = omega; limit = p.limit; source = p.source })
                (rw (next op item (x % 2 ^ 32) i, ← acc, p.source i)
                  (@SCALAR@))))

    finish : (i : ℕ) (s : Registers) (c : Contents)
        → Wide e i s c → op (x % 2 ^ 32) (horizontal op (s.vector 0)) ≡ reference i
        → From this 4 s c
    finish i s c w same =
        let l0 : 0 < 4 = omega in
        let l1 : 1 < 4 = omega in
        let l2 : 2 < 4 = omega in
        let l3 : 3 < 4 = omega in
        let b0 : 0 < 8 = omega in
        let b1 : 1 < 8 = omega in
        let b2 : 2 < 8 = omega in
        let b3 : 3 < 8 = omega in
        run (singles (suc (length src)) i _ _ omega (record {
          kept = w.progress.kept; regs = w.progress.regs;
          limit = w.progress.limit; source = w.progress.source
        })
          (rw (← same, ← w.seed)
            (@HORIZONTAL@)))

    check : (i : ℕ) (s : Registers) (c : Contents)
        → Wide e i s c → op (x % 2 ^ 32) (horizontal op (s.vector 0)) ≡ reference i
        → ((t : Registers) → Wide e i t c → i + @WIDTH@ ≤ length src
            → op (x % 2 ^ 32) (horizontal op (t.vector 0)) ≡ reference i → From this 0 t c)
        → From this 1 s c
    check i s c w same go =
        let regs = w.progress.regs in
        run (λ taken.
            let hit = triggered op id stop law (s.vector 0) (s.vector 7) w.broadcast taken in
            let ended : reference i ≡ stop = sym same ∙ rw (hit, law.comm, law.absorbs) in
            let final = remains op id stop law item (x % 2 ^ 32) i (length src) omega ended in
            run (w.progress.kept, @EARLY@, tt),
          λ clear.
            (λ more. go _ (record {
                progress = record { kept = w.progress.kept; regs = regs;
                    limit = w.progress.limit; source = w.progress.source };
                seed = w.seed; broadcast = w.broadcast@KEEP@
              }) grind_qf same,
              λ done. finish i _ _ (record {
                progress = record { kept = w.progress.kept; regs = regs;
                    limit = w.progress.limit; source = w.progress.source };
                seed = w.seed; broadcast = w.broadcast@KEEP@
              }) same))

    blocks : (fuel i : ℕ) (s : Registers) (c : Contents)
        → length src < i + fuel → i + @WIDTH@ ≤ length src → Wide e i s c
        → ((z : ℕ) → op (op (x % 2 ^ 32) (horizontal op (s.vector 0))) z ≡ op (reference i) z)
        → From this 0 s c
    blocks zero i s c fuel room w inv = absurd omega
    blocks (suc left) i s c fuel room w inv =
        let p = w.progress in
        let regs = p.regs in
        run (@LOADS@
            check (i + @WIDTH@) _ _ (record {
              progress = record { kept = p.kept; regs = omega; limit = p.limit; source = p.source };
              seed = w.seed;
              broadcast = w.broadcast@KEEP@;
            })
              (@LEMMA@ op id stop law item (x % 2 ^ 32) i (s.vector 0) _ inv
                (λ j bound.
                  let small = lane-lt size32 j (s.vector 0) in
                  @BATCH@))
              (λ t wide more same.
                blocks left (i + @WIDTH@) t c omega more wide (λ z. ap (λ y. op y z) same)))@END@

  pub implements : Implements body (arguments src x k) (some (unsigned size32)) (λ y _. y ≡ answer)
  unfolding lane joined
  implements = record {
    result = answer;
    left = tt;
    is_valid = (bounded op id stop law item (x % 2 ^ 32) (length src) omega (λ j. omega), tt);
    is_allowed = refl;
    is_only = λ _ _ _ same. (same, refl);
    computes = begin omega λ e known.
        let h = known.passes in
        let base : e.general rdi + 4 * length src < 2 ^ 64 = omega in
        (λ short.
            singles e base (suc (length src)) 0 _ _ omega
              (record { kept = refl; regs = omega; limit = omega; source = λ _. refl })
              (rw (start op item (x % 2 ^ 32)) omega),
          λ long.
            (λ absorbed.
                @PRECHECK@,
              λ proceed.
                blocks e base (suc (length src)) 0 _ _ omega grind_qf (record {
                  progress = record { kept = refl; regs = omega; limit = omega; source = λ _. refl };
                  seed = omega;
                  broadcast = λ j bound. simp (lane-joined) omega;@INIT@
                })
                (λ z. rw (start op item (x % 2 ^ 32)) @FIRST@)));
  }
"""


REDUCE_RS = """#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(src: &[u32], init: u32, _k: u32) -> u32 {
    src.iter().copied().fold(init, |a,x| @STEP@)
}

fn main() {
    let mut seed = 0xbad5eed;
    let mut data = vec![0; 4104];
    let mut cases = 0;
    for mode in 0..4 {
        for v in &mut data {
            *v = match mode {
                0 => random(&mut seed),
                1 => random(&mut seed) & 31,
                2 => u32::MAX - (random(&mut seed) & 31),
                _ => 0,
            };
        }
        for n in (0..=130).chain([255,256,257,511,512,513,4095,4096]) {
            for offset in 0..8 {
                let src = &data[offset..offset+n];
                for (x,k) in [(0,0),(0,u32::MAX),(u32::MAX,1),(17,99),
                              (random(&mut seed),random(&mut seed))] {
                    assert_eq!(native(src,x,k),generated::apply(src,x,k),
                               "n={n} offset={offset} x={x} k={k}");
                    cases += 1;
                }
            }
        }
    }
    // Place a single extreme value in every lane, unrolled slot and tail.
    for i in 0..385 {
        let mut src = [@FILL@;385];
        src[i] = @HIT@;
        assert_eq!(native(&src,@SEED@,123),generated::apply(&src,@SEED@,123));
        cases += 1;
    }
    println!("differential={cases} passed");
    const N: usize = 1 << 20;
    let (x,k) = (@SEED@, 100_000_000u32);
    for pct in [1,10,50,100] {
        let mut src = vec![@FILL@;N];
        if pct < 100 {
            let end = N*pct/100;
            @PLANT@
            assert_ne!(native(&src[..end-1],x,k),@ABS@);
            assert_eq!(native(&src[..end],x,k),@ABS@);
        } else {
            assert_ne!(native(&src,x,k),@ABS@);
        }
        measure(&format!("pct={pct}"),(32,32),
            || native(black_box(&src),black_box(x),black_box(k)),
            || generated::apply(black_box(&src),black_box(x),black_box(k)));
    }
}
"""


def benchmark(kind, shift):
    step = {
        "min": "a.min(x)",
        "max": "a.max(x)",
        "and": "a & x",
        "or": "a | x",
        "sat_add": "a.saturating_add(x)",
        "sat_add_shr": f"a.saturating_add(x >> {shift})",
        "clamped_sat_add": "a.saturating_add(x).min(_k)",
    }[kind]
    zero = kind in ("min", "and")
    hit = "0" if zero else "u32::MAX"
    absorb = "k" if kind == "clamped_sat_add" else hit
    seed = "u32::MAX" if zero else "0"
    fill = "0xffff_fffeu32" if zero else "1u32"
    plant = f"src[end-1] = {hit};"
    if shift:
        # End the sequence on precisely one stripe. The default c=3
        # requires nine inputs and reaches MAX only on the ninth.
        needed = (MAX + (MAX >> shift) - 1) // (MAX >> shift)
        plant = f"""let needed = {needed}usize;
            if (needed-1)*8 >= end {{
                println!("pct={{pct}} unreachable by one lane at shift {shift}");
                continue;
            }}
            for j in 0..needed {{ src[end-1-j*8] = u32::MAX; }}"""
    return shared.MEASURE + (
        REDUCE_RS.replace("@STEP@", step)
        .replace("@HIT@", hit)
        .replace("@ABS@", absorb)
        .replace("@SEED@", seed)
        .replace("@FILL@", fill)
        .replace("@PLANT@", plant)
    )


def synthesize(kind, upstream=shared.UPSTREAM, out=None, shift=None):
    if shift is None:
        shift = 3 if kind == "sat_add_shr" else 0
    stop = discover(kind, shift)
    folder = proof.ROOT / "proof/synthesis"
    modules = {
        "Reduce": (folder / "Reduce.antt").read_text(),
        "Word": (folder / "Word.antt").read_text(),
        "Proof": theorem(kind, shift, stop),
    }
    abi = (
        "src: *const u32, len: usize, init: u32, k: u32",
        "src: &[u32], init: u32, k: u32",
        "src.as_ptr(), src.len(), init, k",
    )
    if kind == "max":
        abi = (
            "src: *const u32, len: usize, init: u32",
            "src: &[u32], init: u32, _k: u32",
            "src.as_ptr(), src.len(), init",
        )
    symbol = "pare_" + kind + (f"_{shift}" if kind == "sat_add_shr" else "")
    return shared.build(
        upstream,
        out,
        symbol,
        instructions(kind, shift, stop),
        modules,
        bridge(kind),
        abi,
        benchmark(kind, shift),
        avx2=True,
        both=kind == "max",
    )


if __name__ == "__main__":
    args = shared.cli(KINDS)
    synthesize(args.kind, args.rattle, args.out, args.shift)
