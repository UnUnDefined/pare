"""Certify one- and two-plane AVX2 byte-class searches.

Run verify with a fresh --out, then bench and export with the same --out.
The two-plane encoding assigns one bit per high nibble across the two
planes. Each low-nibble entry can then choose those 16 bits independently.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
from pathlib import Path

import pare_cert_archive as archive
import pare_cert_store as store
import pare_series_rattle as shared
import pare_wave3_rattle as wave3
import pare_wave4_rattle as wave4

ONE, TWO = KINDS = ("find_first_nibble_lut", "find_first_byte_class")
SIZE = {ONE: 32, TWO: 64}
ROOT = wave4.ROOT


def abi(kind):
    return f"src: *const u8, len: usize, lut{SIZE[kind]}: *const u8 -> usize"


def instructions(kind):
    ops = ["mov rax (imm 0)", "cmp rsi (imm 32)", "jcc below 2"]
    # The pinned model spells a 128-bit broadcast as a narrow load
    # and an insertion into the upper half. Never read across a LUT row.
    for k in range(SIZE[kind] // 16):
        r = 8 + k
        ops += [f"narrow (vmov {r} (vaddress (at rdx {16*k})))",
                f"vinsert {r} {r} {r}"]
    ops += [
        "mov r8 (imm 15)", "vmovd 6 r8", "vpbroadcast size8 6 (vreg 6)",
        "vxor size8 7 7 (vreg 7)",
        "label 8", "vmov 0 (vaddress (indexed rdi rax size8 0))",
        "vpsrl size16 2 0 4", "vand size8 1 0 (vreg 6)", "vand size8 2 2 (vreg 6)",
        "vpshufb 3 8 (vreg 1)", "vpshufb 4 9 (vreg 2)",
        "vand size8 3 3 (vreg 4)",
    ]
    if kind == TWO:
        ops += ["vpshufb 4 10 (vreg 1)", "vpshufb 5 11 (vreg 2)",
                "vand size8 4 4 (vreg 5)", "vor size8 3 3 (vreg 4)"]
    ops += [
        "vpcmpeq size8 3 3 (vreg 7)", "vpmovmsk size8 r8 3", "narrow (not r8)",
        "test r8 r8", "jcc not_equal 6",
        "add rax (imm 32)", "cmp rax (reg rsi)", "jcc above_or_equal 5",
        "lea r11 (at rax 32)", "cmp rsi (reg r11)", "jcc above_or_equal 8",
        "mov rax (reg rsi)", "sub rax (imm 32)", "jmp 8",
        "label 6", "tzcnt r8 (reg r8)", "add rax (reg r8)", "vzeroupper", "ret",
        "label 2", "cmp rax (reg rsi)", "jcc above_or_equal 5",
        "movzx size8 r8 (mem (indexed rdi rax size8 0))",
        "mov r9 (reg r8)", "and r8 (imm 15)", "shr r9 4",
        "movzx size8 r10 (mem (indexed rdx r8 size8 0))",
        "movzx size8 r11 (mem (indexed rdx r9 size8 16))",
        "and r10 (reg r11)",
    ]
    if kind == TWO:
        ops += ["movzx size8 r8 (mem (indexed rdx r8 size8 32))",
                "movzx size8 r9 (mem (indexed rdx r9 size8 48))",
                "and r8 (reg r9)", "or r10 (reg r8)"]
    return ops + ["jcc not_equal 5", "inc rax", "jmp 2", "label 5", "vzeroupper", "ret"]


def mutations(kind):
    yield "mask", "implements", "mov r8 (imm 15)", "mov r8 (imm 14)"
    yield "shift", "windows", "vpsrl size16 2 0 4", "vpsrl size16 2 0 3"
    yield "high", "windows", "vpshufb 4 9 (vreg 2)", "vpshufb 4 9 (vreg 1)"
    yield "polarity", "windows", "narrow (not r8)", "narrow (mov r8 (reg r8))"
    yield "overlap", "windows", "sub rax (imm 32)", "sub rax (imm 31)"
    yield "first", "finish", "tzcnt r8 (reg r8)", "popcnt r8 (reg r8)"
    yield "length", "implements", "cmp rsi (imm 32)", "cmp rsi (imm 31)"
    yield "scalar", "singles", "shr r9 4", "shr r9 3"
    if kind == TWO:
        yield "plane", "windows", "vor size8 3 3 (vreg 4)", "vor size8 3 3 (vreg 3)"
        yield "scalar-plane", "singles", "or r10 (reg r8)", "or r10 (reg r10)"


NIBBLES = """from Prim.Native.Nat use bit_and, bit_or, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌/◌, ◌<◌, ◌^◌
from RattleAssembly.Proofs.Bits use with_bits-cong, with_bits-not
from RattleAssembly.Proofs.Lanes use joined-add, joined-cong, joined-lt, lane-joined, lane-lane, lane-lt
from RattleAssembly.State use joined, lane, size8, size16
from RattleAssembly.Vector use in_blocks, look_up, mask, with_bits
from Rattle.Bytes use View, bits, signs, sign_mask
from native.Bits use bit_and-le_left, bit_and-two-pow-sub-one, bit_or-lt-two-pow
from native.Bool use eqb
from native.Nat use div-div-eq-div-mul, mod-eq_of_lt
from std.Bool use Bool, not
from std.Path use ap, refl, ◌∙◌, ◌≡◌

abbrev pub byte : ℕ → ℕ → ℕ
byte v j = lane size8 j v

abbrev pub row : (ℕ → ℕ) → ℕ → ℕ
row t k = joined size8 32 λ j. t (k + j % 16)

pub duplicate : (t : ℕ → ℕ) (k : ℕ) →
    let x = joined size8 16 (λ j. t (k + j)) in
    x % 2 ^ 128 + 2 ^ 128 * (x % 2 ^ 128) ≡ row t k
duplicate t k =
    let f = λ (j : ℕ). t (k + j % 16) in
    let g = λ (j : ℕ). t (k + j) in
    let cut = mod-eq_of_lt (joined-lt size8 16 g) in
    rw (cut, joined-add size8 16 16 f,
        joined-cong size8 16 f g (λ j h. ap t omega),
        joined-cong size8 16 (λ j. f (16 + j)) g (λ j h. ap t omega))

abbrev pub low_mask : ℕ
low_mask = joined size8 32 λ _. 15

abbrev low : ℕ → ℕ
low v = joined size8 32 λ j. bit_and (byte v j) (byte low_mask j)

abbrev shift : ℕ → ℕ
shift v = joined size16 16 λ j. lane size16 j v / 16

abbrev lookup : ℕ → ℕ → ℕ
lookup v t = joined size8 32 (in_blocks look_up t (low v))

nibble : (v j : ℕ) → j < 32 → byte (low v) j ≡ byte v j % 16
nibble v j h = rw (lane-joined size8 j 32 _ h, lane-joined size8 j 32 _ h,
    bit_and-two-pow-sub-one 4 (byte v j)) omega

-- A word shift can mix adjacent bytes only above the low four bits.
high : (x j : ℕ) → byte (x / 16) j % 16 ≡ byte x j / 16
unfolding lane
high x j =
    let k = 2 ^ (8 * j) in
    let comm : 16 * k ≡ k * 16 = omega in
    rw (div-div-eq-div-mul x 16 k, comm, ← div-div-eq-div-mul x k 16) omega

upper : (v j : ℕ) → j < 32 → byte (shift v) j % 16 ≡ byte v j / 16
upper v j h =
    let p = j / 2 in
    let q = j % 2 in
    let pos : 2 * p + q ≡ j = omega in
    let cut : lane size16 p v / 16 % 2 ^ 16 ≡ lane size16 p v / 16 =
        omega (lane-lt size16 p v) in
    rw (← pos, ← lane-lane size8 size16 2 q p (shift v) refl omega,
        ← lane-lane size8 size16 2 q p v refl omega,
        lane-joined size16 p 16 _ omega, cut, high)

read : (v : ℕ) (t : ℕ → ℕ) (k j : ℕ) → j < 32 → ((a : ℕ) → a < 16 → t (k + a) < 256)
    → byte (lookup v (row t k)) j ≡ t (k + byte v j % 16)
read v t k j h valid =
    let pos : j / 16 * 16 + j % 16 ≡ j = omega in
    let idx = j / 16 * 16 + byte v j % 16 % 16 in
    let same : idx % 16 ≡ byte v j % 16 = omega in
    rw (lane-joined size8 j 32 _ h, pos, nibble v j h, lane-joined size8 idx 32 _ omega, same)
       (grind_qf (valid (byte v j % 16) omega))

abbrev pub plane : ℕ → ℕ → ℕ → ℕ
plane v a b = joined size8 32 λ j.
    bit_and (byte (lookup v a) j) (byte (lookup (shift v) b) j)

abbrev pub select : (ℕ → ℕ) → ℕ → ℕ → ℕ
select t k x = bit_and (t (k + x % 16)) (t (k + 16 + x / 16))

pub classify : (v : ℕ) (t : ℕ → ℕ) (k j : ℕ) → j < 32
    → ((a : ℕ) → a < 32 → t (k + a) < 256)
    → byte (plane v (row t k) (row t (k + 16))) j ≡ select t k (byte v j)
classify v t k j h valid =
    let second : (a : ℕ) → a < 16 → t (k + 16 + a) < 256 =
        λ a b. let same : k + 16 + a ≡ k + (16 + a) = omega in rw same (valid _ omega) in
    rw (lane-joined size8 j 32 _ h, read v t k j h (λ a b. valid a omega),
        read (shift v) t (k + 16) j h second, upper v j h)
       (omega (bit_and-le_left (t (k + byte v j % 16)) (t (k + 16 + byte v j / 16)),
               valid (byte v j % 16) omega))

abbrev pub merge : ℕ → ℕ → ℕ
merge x y = joined size8 32 λ j. bit_or (byte x j) (byte y j)

pub merged : (x y j : ℕ) → j < 32 → byte (merge x y) j ≡ bit_or (byte x j) (byte y j)
merged x y j h = lane-joined size8 j 32 _ h ∙
    mod-eq_of_lt (bit_or-lt-two-pow 8 _ _ (lane-lt size8 j x) (lane-lt size8 j y))

abbrev pub equal_zero : ℕ → ℕ → ℕ
equal_zero x z = joined size8 32 λ j. mask size8 (eqb (byte x j) (byte z j))

abbrev pub positive : (ℕ → Bool) → ℕ
positive f = joined size8 32 λ j. mask size8 (f j)

pub view : (f : ℕ → Bool) → View (positive f) f
view f j h = rw (lane-joined size8 j 32 _ h, sign_mask)

-- The actual movemask marks misses. Its 32-bit complement marks hits.
pub invert : (x z : ℕ) (f : ℕ → Bool)
    → ((j : ℕ) → j < 32 → byte z j ≡ 0)
    → ((j : ℕ) → j < 32 → not (eqb (byte x j) 0) ≡ f j)
    → 2 ^ 32 - 1 - (bits (equal_zero x z) % 2 ^ 32) ≡ bits (positive f)
invert x z f zeroes known =
    let g = signs (equal_zero x z) in
    let same : with_bits 32 (λ j. not (g j)) ≡ bits (positive f) =
        with_bits-cong 32 _ (signs (positive f)) λ j h.
            rw (lane-joined size8 j 32 _ h, sign_mask, zeroes j h, known j h, view f j h) in
    omega only (same, with_bits-not 32 g)
"""


def proof(kind):
    size = SIZE[kind]
    rows = range(0, size, 16)
    value = "select table 0 x"
    packed = "plane v (row table 0) (row table 16)"
    lane = "classify v table 0 j h (λ a b. valid_table _ omega)"
    if kind == TWO:
        value = f"bit_or ({value}) (select table 32 x)"
        packed = f"merge ({packed}) (plane v (row table 32) (row table 48))"
        lane = f"merged _ _ j h, {lane}, classify v table 32 j h (λ a b. valid_table _ omega)"
    fields = "\n".join(f"      t{k} : s.vector {8+k//16} ≡ row table {k}" for k in rows)
    keep = "; ".join(f"t{k} = key.t{k}" for k in rows)
    init = "; ".join(f"t{k} = duplicate table {k}" for k in rows)
    loads = "".join(f"within 1 {k} omega (" for k in rows)
    scalar = "\n              ".join(
        f"within 1 ({k} + at i {'% 16' if k % 32 == 0 else '/ 16'}) omega (" for k in rows)
    return wave3.scans.expand(
        PROOF, EXTRA="bit_or, " if kind == TWO else "", MERGE="merge, merged, " if kind == TWO else "",
        SIZE=str(size), VALUE=value, PACKED=packed, LANE=lane,
        FIELDS=fields, KEEP=keep, INIT=init, LOADS=loads, SCALAR=scalar,
        REWRITE=", ".join(f"key.t{k}" for k in rows), CLOSE=")" * len(rows),
    )


PROOF = """from Prim.Native.Nat use @EXTRA@suc, zero, ℕ, ◌%◌, ◌+◌, ◌-◌, ◌/◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use Argument, Implements, array, passed, shared, shared_slice, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved, word
from RattleAssembly.Proofs.Lanes use lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, joined, lane, r8, rax, rdi, rdx, rsi, size8, size64
from Rattle.Bytes use First, Free, advance, bits, clear, exact, fired, first, first_spec, skip, unique, window
from Rattle.Code use body, code
from Rattle.Nibbles use byte, classify, duplicate, invert, low_mask, @MERGE@plane, positive, row, select, view
from native.Bits use bit_and-two-pow-sub-one, bit_xor_self
from native.Bool use eqb
from native.List use get_or, length
from std.Bool use Bool, not, true
from std.List use List, [], ◌∷◌
from std.Option use some
from std.Path use refl, ◌≡◌

mod _ (src lut : List ℕ) where
  abbrev pub arguments : List Argument
  arguments = [ shared_slice (unsigned size8) src, shared (array (unsigned size8) @SIZE@) lut ]

  abbrev pub call : List Passed
  call = passed arguments tt

  abbrev at : ℕ → ℕ
  at j = get_or src j 0

  abbrev table : ℕ → ℕ
  table j = get_or lut j 0

  abbrev value : ℕ → ℕ
  value x = @VALUE@

  abbrev hit : ℕ → Bool
  hit j = not (eqb (value (at j)) 0)

  abbrev pub Spec : ℕ → Type 0
  Spec i = First hit (length src) i

  record Progress (e : Entry) (i : ℕ) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at e)
    regs : (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ length src)
        × (s.general rax ≡ i) × (i ≤ length src) × (s.general rdx ≡ e.general rdx)
    source : (j : ℕ) → c 0 j ≡ at j
    lut_at : (j : ℕ) → c 1 j ≡ table j
    before : Free hit i

  mod _ (e : Entry) (base : e.general rdi + length src < 2 ^ 64)
      (end_table : e.general rdx + @SIZE@ < 2 ^ 64)
      (valid : (j : ℕ) → j < length src → at j < 2 ^ 8)
      (valid_table : (j : ℕ) → j < @SIZE@ → table j < 2 ^ 8)
      (small : length src < 2 ^ 63) where
    abbrev this : Job
    this = job code call (some (word size64 (first hit (length src)))) e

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
            let low = bit_and-two-pow-sub-one 4 (c 0 i) in
            let done : hit i ≡ true → s.general rax ≡ first hit (length src) =
              λ h. rw regs.2 (unique hit _ i (omega, p.before, λ _. h)) in
            within 0 i omega (
              @SCALAR@
              λ found. run (p.kept, done (simp (p.lut_at) at found), tt),
              λ miss. singles left (i + 1) _ _ omega (record {
                kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at;
                before = advance hit i p.before (simp (p.lut_at) at miss)
              })@CLOSE@))

    record Tables (s : Registers) : Type 0 where
      m : s.vector 6 ≡ low_mask
      z : (j : ℕ) → j < 32 → byte (s.vector 7) j ≡ 0
@FIELDS@

    finish : (i : ℕ) (s : Registers) (c : Contents)
        → saved s ≡ saved (registers_at e) → s.general rax ≡ i
        → s.general r8 ≡ bits (positive (window hit i))
        → Free hit i → i + 32 ≤ length src → fired (positive (window hit i)) ≡ true → From this 6 s c
    finish i s c kept acc m before room taken =
        let found = exact hit (length src) i _ before room (view (window hit i)) taken in
        run (kept, rw (acc, m) (omega (found, (first_spec hit (length src)).0)), tt)

    windows : (fuel i : ℕ) (s : Registers) (c : Contents)
        → length src < i + fuel → i + 32 ≤ length src → Progress e i s c → Tables s → From this 8 s c
    windows zero i s c fuel room p key = absurd omega
    windows (suc left) i s c fuel room p key =
        let regs = p.regs in
        let v = joined size8 32 (λ j. c 0 (i + j)) in
        let load : (j : ℕ) → j < 32 → byte v j ≡ at (i + j) =
            λ j h. rw (lane-joined size8 j 32 _ h, p.source) (omega (valid (i + j) omega)) in
        let x = @PACKED@ in
        let correct = invert x (s.vector 7) (window hit i) key.z
            (λ j h. rw (@LANE@, load j h)) in
        run (within 0 i omega (
          λ taken. finish i _ _ p.kept omega (rw (key.m, @REWRITE@) correct) p.before room
              (rw (key.m, @REWRITE@, correct) at taken),
          λ miss.
            let empty = clear _ _ (view (window hit i)) (rw (key.m, @REWRITE@, correct) at miss) in
            let next = skip hit i (i + 32) refl p.before empty in
            (λ end.
              let last : i + 32 ≡ length src = grind_qf in
              let answer = unique hit (length src) (i + 32) (room, next, λ lt. absurd omega) in
              run (p.kept, omega, tt),
            λ more.
              let room_after : i + 32 < length src = grind_qf in
              (λ full. windows left (i + 32) _ _ omega grind_qf (record {
                  kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at; before = next })
                  (record { m = key.m; z = key.z; @KEEP@ }),
               λ overlap.
                  let tail : length src < i + 64 = grind_qf in
                  windows left (length src - 32) _ _ omega omega (record {
                    kept = p.kept; regs = omega; source = p.source; lut_at = p.lut_at;
                    before = λ j h. next j omega })
                    (record { m = key.m; z = key.z; @KEEP@ })))))

  pub implements : length src < 2 ^ 63
      → ((j : ℕ) → j < length src → at j < 2 ^ 8)
      → ((j : ℕ) → j < @SIZE@ → table j < 2 ^ 8)
      → Implements body arguments (some (unsigned size64)) (λ y _. Spec y)
  unfolding lane
  implements size valid valid_table =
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
            let end_table : e.general rdx + @SIZE@ < 2 ^ 64 = omega in
            (λ short. singles e base end_table valid valid_table size (suc (length src)) 0 _ _ omega
                (record { kept = refl; regs = omega; source = λ _. refl; lut_at = λ _. refl;
                          before = λ j b. absurd omega }),
              λ long. @LOADS@
                windows e base end_table valid valid_table size (suc (length src)) 0 _ _ omega grind_qf
                (record { kept = refl; regs = omega; source = λ _. refl; lut_at = λ _. refl;
                          before = λ j b. absurd omega })
                (record { m = refl; z = λ j b. rw (lane-joined size8 j 32 _ b, bit_xor_self);
                          @INIT@ })@CLOSE@);
      }
"""


def modules(kind):
    return {
        "Code": shared.code_module(instructions(kind)),
        "Bytes": (ROOT / "proof/synthesis/Bytes.antt").read_text(),
        "Nibbles": NIBBLES,
        "Proof": proof(kind),
    }


def bridge(kind):
    return shared.BRIDGE.replace("rcx, ", "").replace("size32", "size64") + """
from Rattle.Proof use arguments, call, implements, Spec
from native.List use get_or, length
from std.List use List, [], ◌∷◌
""" + shared.ENCODING + f"""
pub record Layout (e : Entry) (src : List ℕ) : Type 0 where
  src_end : e.general rdi + length src < 2 ^ 64
  count : e.general rsi ≡ length src
  lut_end : e.general rdx + {SIZE[kind]} < 2 ^ 64
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : (src lut : List ℕ)
    → length src < 2 ^ 63 → length lut ≡ {SIZE[kind]}
    → ((j : ℕ) → j < length src → get_or src j 0 < 2 ^ 8)
    → ((j : ℕ) → j < length lut → get_or lut j 0 < 2 ^ 8)
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) → Layout e src → Passes e (call src lut) 0 0)
    × Implements body (arguments src lut) (some (unsigned size64)) (λ i _. Spec src lut i)
bridge src lut size width valid valid_table = (encoding,
    (λ e h. ((omega h.src_end, omega), (h.count, ((omega h.lut_end, omega),
        (h.alignment, h.frame, (omega h.stack_end, omega)))))),
    implements src lut size valid (λ j b. valid_table j omega))
"""


def export(root, factory):
    certs = archive.checked()
    for kind in KINDS:
        key = "bytes:" + kind
        cert = wave4.harvest(root / kind, "bytes", kind, factory)
        if key in certs and certs[key] != cert:
            raise ValueError(f"conflicting certificate for {key}")
        certs[key] = cert
    store.write_store(wave4.STORE.parent, certs)
    archive.checked()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "bench", "export"))
    parser.add_argument("--out", type=Path, default=ROOT / "target/wave6")
    parser.add_argument("--cpu", type=int, default=0)
    args = parser.parse_args()
    root = args.out.resolve()
    factory = importlib.import_module(Path(__file__).stem)
    if args.action == "verify":
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda k: wave4.verify(root, "bytes", k, factory), KINDS))
    elif args.action == "bench":
        for kind in KINDS:
            wave4.harvest(root / kind, "bytes", kind, factory)
            wave3.benchmark(root / kind, args.cpu)
    else:
        export(root, factory)


if __name__ == "__main__":
    main()
