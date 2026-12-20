#!/usr/bin/env python3
"""Generate and dual-check the Pare AVX2/BMI1 structural indexers on Linux x86-64.

Run with the pinned simd-bridge Python and Rust toolchains. Build products,
SMT queries, mutation logs and benchmark samples live outside the checkout.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

import kernel
import pare_bytes_rattle as scanners
import pare_series_rattle as shared
import z3

import proof

KINDS = ("index_delim4_u32", "index_delim2_u32")
ROOT = Path("/var/tmp/pare-wave2/stage1")
BINS = scanners.BINS
KEYS = ("rdx", "rcx", "r8", "r9")


def arity(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    return 4 if kind == KINDS[0] else 2


def registers(kind):
    # With seven arguments the output pointer lives at [rsp + 8]. Reuse
    # two key registers until the tail, then recover their bytes from YMM.
    return ("rdx", "rcx", "r11") if arity(kind) == 4 else ("r11", "r9", "r8")


def instructions(kind, width=32):
    """The 128-byte screening candidate skips four empty vectors as a unit."""
    if width not in (32, 64, 128):
        raise ValueError(width)
    n = arity(kind)
    mask, bit, out = registers(kind)
    ops = ["mov rax (imm 0)", "mov r10 (imm 0)"]
    if n == 4:
        ops.append("mov r11 (mem (at rsp 8))")
    for v, reg in enumerate(KEYS[:n], 8):
        ops += [f"vmovd {v} {reg}", f"vpbroadcast size8 {v} (vreg {v})"]
    ops += [f"cmp rsi (imm {width})", "jcc below 6", "label 0"]
    # Non-faulting cache hints, modeled by Rattle as identity. The two
    # streams have different strides, roughly 2:1 on dense inputs.
    ops += [
        f"prefetcht0 (indexed {out} rax size32 2048)",
        "prefetcht0 (indexed rdi r10 size8 4096)",
    ]
    for v in range(width // 32):
        ops.append(f"vmov {v} (vaddress (indexed rdi r10 size8 {32 * v}))")
    for v in range(width // 32):
        for j in range(n - 1):
            ops.append(f"vpcmpeq size8 {4 + j} {v} (vreg {8 + j})")
        ops.append(f"vpcmpeq size8 {v} {v} (vreg {7 + n})")
        if n == 4:
            ops += ["vor size8 4 4 (vreg 5)", f"vor size8 {v} 6 (vreg {v})"]
        ops.append(f"vor size8 {v} 4 (vreg {v})")

    def extract(loop):
        return [
            f"label {loop}",
            f"tzcnt {bit} (reg {mask})",
            f"add {bit} (reg r10)",
            f"store size32 (indexed {out} rax size32 0) {bit}",
            "inc rax",
            f"blsr {mask} (reg {mask})",
            f"jcc not_equal {loop}",
        ]

    if width == 128:
        ops += [
            "vor size8 4 0 (vreg 1)",
            "vor size8 5 2 (vreg 3)",
            "vor size8 4 4 (vreg 5)",
            f"vpmovmsk size8 {mask} 4",
            f"test {mask} {mask}",
            "jcc equal 3",
        ]
        for j in range(4):
            ops += [
                f"vpmovmsk size8 {mask} {j}",
                f"test {mask} {mask}",
                f"jcc equal {11 + 2 * j}",
            ]
            ops += extract(10 + 2 * j) + [f"label {11 + 2 * j}", "add r10 (imm 32)"]
        ops += ["jmp 7", "label 3", "add r10 (imm 128)", "label 7"]
    else:
        ops.append(f"vpmovmsk size8 {mask} 0")
        if width == 64:
            ops += [
                f"vpmovmsk size8 {bit} 1",
                f"shl {bit} 32",
                f"add {mask} (reg {bit})" if n == 2 else f"or {mask} (reg {bit})",
            ]
        else:
            ops.append(f"test {mask} {mask}")
        ops += ["jcc equal 3"] + extract(1) + ["label 3", f"add r10 (imm {width})"]
    ops += [
        f"lea {bit} (at r10 {width})",
        f"cmp rsi (reg {bit})",
        "jcc above_or_equal 0",
        "label 6",
    ]
    if n == 4:
        ops += ["vmovd_out rdx 8", "vmovd_out rcx 9"]
    ops += ["vzeroupper", "label 2", "cmp r10 (reg rsi)", "jcc above_or_equal 5"]
    for reg in KEYS[:n]:
        ops += [f"cmp_low size8 {reg} (mem (indexed rdi r10 size8 0))", "jcc equal 4"]
    return ops + [
        "inc r10",
        "jmp 2",
        "label 4",
        f"store size32 (indexed {out} rax size32 0) r10",
        "inc rax",
        "inc r10",
        "jmp 2",
        "label 5",
        "ret",
    ]


def assemble(out, kind, width=32):
    out.mkdir(parents=True, exist_ok=True)
    shared.project(
        shared.UPSTREAM,
        out,
        {
            "Code": shared.code_module(instructions(kind, width)),
            "Export": shared.EXPORT,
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


def rust(kind, code, *, symbol=None):
    n = arity(kind)
    params = ", ".join(f"d{i}: u8" for i in range(n))
    args = ", ".join(f"keys[{i}]" for i in range(n))
    cond = " || ".join(f"b == d{i}" for i in range(n))
    symbol = symbol or "pare_" + kind
    module = f"""core::arch::global_asm!(r#"
.text
.p2align 6
.globl {symbol}
.hidden {symbol}
.type {symbol}, @function
{symbol}:
.byte {", ".join(map(str, code))}
.size {symbol}, .-{symbol}
"#);
unsafe extern "C" {{
    fn {symbol}(src: *const u8, len: usize, {params}, out: *mut u32) -> usize;
}}

#[inline]
pub fn {kind}(src: &[u8], {params}, out: &mut [u32]) -> usize {{
    assert!(src.len() <= 1usize << 32 && out.len() >= src.len());
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1"));
    // Shared and exclusive Rust borrows enforce disjointness for the call.
    unsafe {{ {symbol}(src.as_ptr(), src.len(), {", ".join(f"d{i}" for i in range(n))}, out.as_mut_ptr()) }}
}}
"""
    harness = f"""
#[inline(never)]
fn pare(src: &[u8], keys: [u8; {n}], out: &mut [u32]) -> usize {{
    {kind}(src, {args}, out)
}}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(src: &[u8], {params}, out: &mut [u32]) -> usize {{
    assert!(out.len() >= src.len());
    let mut count = 0usize;
    for i in 0..src.len() {{
        let b = src[i];
        if {cond} {{
            out[count] = i as u32;
            count += 1;
        }}
    }}
    count
}}

fn scalar(src: &[u8], keys: [u8; {n}], out: &mut [u32]) -> usize {{
    native(src, {args}, out)
}}

const N: usize = {n};
"""
    return module, harness


BENCH = r"""
use std::{hint::black_box, time::Instant};
type Index = fn(&[u8], [u8; N], &mut [u32]) -> usize;

fn timed(f: Index, src: &[u8], keys: [u8; N], out: &mut [u32], loops: usize) -> u128 {
    let start = Instant::now();
    for _ in 0..loops {
        black_box(f(black_box(src), black_box(keys), black_box(&mut *out)));
    }
    start.elapsed().as_nanos() / loops as u128
}

fn measure(name: &str, src: &[u8], keys: &[u8], reps: usize) {
    let keys: [u8; N] = keys[..N].try_into().unwrap();
    let mut out = vec![0u32; src.len()];
    let want = scalar(src, keys, &mut out);
    let expected = out[..want].to_vec();
    out[..want].fill(u32::MAX);
    let got = pare(src, keys, &mut out);
    assert_eq!(got, want);
    assert!(expected == &out[..got]);
    let loops = (16 * 1024 * 1024 / src.len()).max(1);
    for i in 0..reps {
        let mut t = [0; 2];
        for j in [i % 2, 1 - i % 2] {
            t[j] = timed([scalar as Index, pare][j], src, keys, &mut out, loops);
        }
        println!("{name} {} {got} {} {}", src.len(), t[0], t[1]);
    }
}

fn main() {
    let arg = std::env::args().nth(1).unwrap();
    if arg == "--test" { return differential(); }
    let screen = arg == "--screen";
    for mib in [4, 32] {
        let n = mib << 20;
        for step in [8, 10, 256] {
            if screen && step == 10 { continue; }
            let keys = if step == 10 { b",:\"\n" } else { b";\n,\t" };
            let mut src = vec![b'x'; n];
            for (j, b) in src[step-1..].iter_mut().step_by(step).enumerate() {
                *b = keys[j % N];
            }
            measure(&format!("step{step}"), &src, keys, if screen { 5 } else { 9 });
        }
        if !screen && N == 4 {
            // 49 bytes, five queried structural bytes per complete record.
            let line = b"{\"location\":12345678901234567890,\"x\":1234567890}\n";
            assert_eq!(line.len(), 49);
            let mut src = line.repeat(n.div_ceil(line.len()));
            src.truncate(n);
            measure("jsonl", &src, b",:{}", 9);
        }
    }
    if !screen {
        let src = b"Hamburg;-12.0\n".repeat(10_000_000);
        measure("fixed", &src, b";\n,\t", 9);
        drop(src);
        // Equal frequencies and deterministic order. Each group of eight
        // distinct records accounts for 112 bytes before shuffling.
        let cities: [&[u8]; 8] = [
            b"Oslo;12.0\n", b"San Antonio;-12.0\n", b"Berlin;13.5\n",
            b"Melbourne;-18.5\n", b"Hamburg;-12.0\n", b"New York;22.1\n",
            b"Rome;-12.3\n", b"Montevideo;-22.1\n",
        ];
        let mut order = [0u8,1,2,3,4,5,6,7].repeat(1_250_000);
        let mut state = 0x535441474531u64;
        for i in (1..order.len()).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            order.swap(i, state as usize % (i+1));
        }
        let mut src = Vec::with_capacity(140_000_000);
        for index in order { src.extend_from_slice(cities[index as usize]); }
        assert_eq!(src.len(), 140_000_000);
        measure("1brc", &src, b";\n,\t", 9);
    }
}
"""


def build(out, kind, width=32, *, symbol=None):
    from test_pare_stage1_rattle import differential_rust

    code = assemble(out, kind, width)
    tests = differential_rust(kind)
    module, harness = rust(kind, code, symbol=symbol)
    (out / "indexer.rs").write_text(module)
    (out / "bench.rs").write_text('include!("indexer.rs");\n' + harness + BENCH + tests)
    subprocess.run(
        ["rustc", *shared.RUST_FLAGS, "bench.rs", "-o", "bench"], cwd=out, check=True
    )
    symbol = symbol or "pare_" + kind
    found = kernel.extract((out / "bench").read_bytes(), symbol.encode(), len(code))
    if found.code != code:
        raise ValueError(f"post-link mismatch for {symbol}")
    for name in (symbol, "native"):
        scanners.checked(
            out,
            out / f"{name}.asm",
            ["objdump", "-Mintel", f"--disassemble={name}", "bench"],
        )
    return found


def measure(out, screen=False):
    log = scanners.checked(
        out,
        out / "times.txt",
        ["taskset", "-c", "0", "./bench", "--screen" if screen else "--bench"],
    )
    samples = {}
    for row in log.splitlines():
        case, size, hits, native, pare = row.split()
        samples.setdefault((case, int(size), int(hits)), []).append(
            (int(native), int(pare))
        )
    return [
        {
            "case": c,
            "size": n,
            "hits": h,
            "native_ns": statistics.median(a for a, b in pairs),
            "pare_ns": statistics.median(b for a, b in pairs),
            "speedup": statistics.median(a / b for a, b in pairs),
        }
        for (c, n, h), pairs in samples.items()
    ]


def proof_source(kind):
    n = arity(kind)
    mask, _, out = registers(kind)
    ids = range(n)
    keys = " ".join(f"d{i}" for i in ids)
    fixed = range(2, 4) if n == 4 else ids

    def scalar(i):
        return f"(s.general {KEYS[i]} % 2 ^ 8 ≡ d{i})"

    hit = "(eqb (at j) d0 || eqb (at j) d1)"
    view = (
        "combine _ _ _ _ (equality _ _ _ _ load key.k0) (equality _ _ _ _ load key.k1)"
    )
    if n == 4:
        hit = f"({hit} || (eqb (at j) d2 || eqb (at j) d3))"
        view = f"combine _ _ _ _ ({view})\n              ({view.replace('k0', 'k2').replace('k1', 'k3')})"
    tail = """let none : hit i ≡ false = grind_qf in
                let zero_at : i + 0 ≡ i = omega in
                let missed = rw zero_at at (gap hit old i 0 1 omega
                  (λ j lo hi. let same : i + j ≡ i = omega in rw same none)) in
                tail left (i + 1) _ _ omega omega kept regs (record {
                  count = p.count ∙ missed.0; source = p.source;
                  dest = λ z. p.dest z ∙ missed.1 z
                }) keys omega"""
    for i in reversed(ids):
        tail = f"""within 0 i omega (λ matched{i}. emit _ _ kept regs idx p keys grind_qf,
                λ missed{i}. {tail})"""
    initial = """(λ short. finish size space valid e base top 0 _ _ omega refl omega omega p (@INIT@),
        λ enough. blocks size space valid e base top (suc (length src)) 0 _ _
            omega grind_qf refl omega omega p (@INIT@))"""
    init = (
        "record { "
        + "; ".join(f"k{i} = λ j h. simp (lane-joined) omega" for i in ids)
        + " }"
    )
    if n == 4:
        initial = "within 3 0 omega (" + initial + ")"
    return scanners.expand(
        PROOF,
        PARAMS=f"(src dst : List ℕ) ({keys} : ℕ)",
        ARGS=f"src dst {keys}",
        TYPES="ℕ → " * n,
        HIT=hit,
        MASK=mask,
        OUT=out,
        WORD=str(2 + n),
        VALUES="".join(f", by_value (unsigned size8) d{i}" for i in ids),
        FIXED="".join(f" × {scalar(i)}" for i in fixed),
        KEYS=" × ".join(scalar(i) for i in ids),
        SPLAT="\n".join(
            f"      k{i} : (j : ℕ) → j < 32 → lane size8 j (s.vector {8 + i}) ≡ d{i}"
            for i in ids
        ),
        KEEP="record { " + "; ".join(f"k{i} = key.k{i}" for i in ids) + " }",
        RECOVER="(omega (key.k0 0 omega, key.k1 0 omega))" if n == 4 else "omega",
        EXTRA="r9, " if n == 4 else "",
        VIEW=view,
        TAIL=tail,
        BEGIN=initial.replace("@INIT@", init),
        VALID="".join(f" → d{i} < 256" for i in ids),
        SMALL=" _" * n,
    )


PROOF = """from Prim.Native.Nat use bit_and, suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌<◌, ◌≤◌, ◌^◌
from RattleAssembly.Body use Argument, Implements, array, by_value, passed, shared_slice, unique, unsigned
from RattleAssembly.Calls use Entry, found_in, registers_at, saved, word, word_at
from RattleAssembly.Proofs.Filling use get_or-tabulated, is_tabulated, length-tabulated, tabulated
from RattleAssembly.Proofs.Lanes use lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, stored, with_area, within
from RattleAssembly.Scalar use trailing_zeros
from RattleAssembly.State use Registers, joined, lane, r8, @EXTRA@r10, r11, rax, rcx, rdi, rdx, rsi, size8, size32, size64
from Rattle.Bytes use combine, equality, tally, tally_bound, tally_start, tally_step
from Rattle.Stage1 use bound, empty, gap, initial, output, pop, residual, start, write
from Rattle.Code use body, code
from native.Bits use bit_and_self
from native.Bool use eqb
from native.List use get_or, length
from std.Bool use Bool, false, true, ◌||◌
from std.List use List, [], ◌∷◌
from std.Option use some
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

-- The array kind passes one address, without an extra length argument.
abbrev pub arguments : List ℕ → List ℕ → @TYPES@List Argument
arguments @ARGS@ = [ shared_slice (unsigned size8) src@VALUES@,
    unique (array (unsigned size32) (length dst)) dst ]

mod _ @PARAMS@ where
  abbrev at : ℕ → ℕ
  at j = get_or src j 0

  abbrev pub hit : ℕ → Bool
  hit j = @HIT@

  abbrev pub old : ℕ → ℕ
  old j = get_or dst j 0

  abbrev wanted : ℕ → ℕ
  wanted = output hit old (length src)

  abbrev pub Spec : ℕ → List ℕ → Type 0
  Spec n ys = (n ≡ tally hit (length src)) × ((j : ℕ) → j < length dst → get_or ys j 0 ≡ wanted j)

  -- At cursor i the entire memory agrees with the scalar run through [0,i).
  record Prefix (i acc : ℕ) (c : Contents) : Type 0 where
    count : acc ≡ tally hit i
    source : (j : ℕ) → c 0 j ≡ at j
    dest : (z : ℕ) → c 1 z ≡ output hit old i z

  skip : (b k t a : ℕ) (c : Contents) → Prefix (b + k) a c → k ≤ t
      → ((j : ℕ) → k ≤ j → j < t → hit (b + j) ≡ false) → Prefix (b + t) a c
  skip b k t a c p le misses =
      let g = gap hit old b k t le misses in
      record { count = p.count ∙ g.0; source = p.source; dest = λ z. p.dest z ∙ g.1 z }

  put : (i v a end : ℕ) (c : Contents) → Prefix i a c → i < 2 ^ 32
      → v % 2 ^ 32 ≡ i → hit i ≡ true → end ≡ i + 1
      → Prefix end ((a + 1) % 2 ^ 64)
          (with_area 1 (stored size32 (tally hit i) 1 (v % 2 ^ 32) (c 1)) c)
  put i v a end c p small value matched next = rw next (record {
    count = rw (tally_step hit i, matched) (omega (p.count, tally_bound hit i));
    source = p.source;
    dest = write hit old (c 1) i v small value matched p.dest;
  })

  mod _ (size : length src ≤ 2 ^ 32) (space : length src ≤ length dst)
      (valid : (j : ℕ) → j < length src → at j < 256)
      (e : Entry) (base : e.general rdi + length src < 2 ^ 64)
      (top : word_at e @WORD@ + 4 * length dst < 2 ^ 64) where
    abbrev this : Job
    this = job code (passed (arguments @ARGS@) (tabulated (length dst) wanted, tt))
        (some (word size64 (tally hit (length src)))) e

    abbrev Fixed : Registers → Type 0
    Fixed s = (s.general rdi ≡ e.general rdi) × (s.general rsi ≡ length src)
        × (s.general @OUT@ ≡ word_at e @WORD@)@FIXED@

    abbrev Keys : Registers → Type 0
    Keys s = @KEYS@

    record Splat (s : Registers) : Type 0 where
@SPLAT@

    tail : (fuel i : ℕ) (s : Registers) (c : Contents) → length src < i + fuel → i ≤ length src
        → saved s ≡ saved (registers_at e) → Fixed s → Prefix i (s.general rax) c
        → Keys s → s.general r10 ≡ i → From this 2 s c
    tail zero i s c fuel inside kept regs p keys idx = absurd omega
    tail (suc left) i s c fuel inside kept regs p keys idx =
        run (λ ended.
            let last : i ≡ length src = grind_qf in
            run (kept, p.count ∙ ap (tally hit) last,
                (λ j h. p.dest j ∙ ap (λ t. output hit old t j) last
                    ∙ sym (get_or-tabulated (length dst) wanted j h), tt)),
          λ more.
            let room : i < length src = grind_qf in
            let fit = valid i room in
            let byte = p.source i in
            let emit : (t : Registers) (d : Contents)
                → saved t ≡ saved (registers_at e) → Fixed t → t.general r10 ≡ i
                → Prefix i (t.general rax) d → Keys t → hit i ≡ true → From this 4 t d =
              λ t d save fixed index q same matched.
                let a = q.count in let limit = tally_bound hit i in run (
                within 1 (tally hit i) omega (
                  tail left (i + 1) _ _ omega omega save fixed
                    (put i (t.general r10) _ (i + 1) _ q omega omega matched refl) same omega)) in
            @TAIL@)

    finish : (i : ℕ) (s : Registers) (c : Contents) → i ≤ length src
        → saved s ≡ saved (registers_at e) → Fixed s → s.general r10 ≡ i
        → Prefix i (s.general rax) c → Splat s → From this 6 s c
    unfolding lane
    finish i s c inside kept regs idx p key =
        run (tail (suc (length src)) i _ _ omega inside kept regs p @RECOVER@ idx)

    -- The base register stays fixed while k advances beyond each emitted lane.
    abbrev Next : ℕ → Type 0
    Next b = (s : Registers) (c : Contents)
        → saved s ≡ saved (registers_at e) → Fixed s → s.general r10 ≡ b
        → Prefix (b + 32) (s.general rax) c → Splat s → From this 3 s c

    drain : (fuel b k : ℕ) (s : Registers) (c : Contents) → 32 < k + fuel
        → b + 32 ≤ length src → saved s ≡ saved (registers_at e) → Fixed s
        → s.general r10 ≡ b → Prefix (b + k) (s.general rax) c → Splat s
        → s.general @MASK@ ≡ residual hit b k → (residual hit b k ≡ 0 → ⊥)
        → Next b → From this 1 s c
    drain zero b k s c fuel room kept regs idx p key mask nz next =
        let found = pop hit b k nz in absurd (omega (found.0, found.1))
    drain (suc left) b k s c fuel room kept regs idx p key mask nz next =
        let m = s.general @MASK@ in
        let t = trailing_zeros 64 m in
        let found = rw (← mask) at (pop hit b k nz) in
        let lo : k ≤ t = found.0 in
        let hi : t < 32 = found.1 in
        let q = skip b k t _ _ p lo found.3 in
        let a = q.count in
        let limit = tally_bound hit (b + t) in
        let v = (t + s.general r10) % 2 ^ 64 in
        let written = put (b + t) v _ (b + (t + 1)) _ q omega omega found.2 omega in
        let cleared : bit_and m (m - 1) ≡ residual hit b (t + 1) = found.4 in
        run (within 1 (tally hit (b + t)) omega (
          λ more. drain left b (t + 1) _ _ omega room kept regs idx written (@KEEP@)
              cleared (λ zeroes. absurd (grind_qf only (more, cleared, zeroes))) next,
          λ done. next _ _ kept regs idx
              (skip b (t + 1) 32 _ _ written omega
                (empty hit b (t + 1) (grind_qf only (done, cleared)))) (@KEEP@)))

    step : (b : ℕ) → b + 32 ≤ length src
        → ((s : Registers) (c : Contents) → b + 64 ≤ length src
           → saved s ≡ saved (registers_at e) → Fixed s → s.general r10 ≡ b + 32
           → Prefix (b + 32) (s.general rax) c → Splat s → From this 0 s c)
        → Next b
    step b room go s c kept regs idx p key =
        run (λ more. go _ _ grind_qf kept regs omega p (@KEEP@),
             λ done. finish (b + 32) _ _ omega kept regs omega p (@KEEP@))

    blocks : (fuel b : ℕ) (s : Registers) (c : Contents)
        → length src < b + fuel → b + 32 ≤ length src
        → saved s ≡ saved (registers_at e) → Fixed s → s.general r10 ≡ b
        → Prefix b (s.general rax) c → Splat s → From this 0 s c
    blocks zero b s c fuel room kept regs idx p key = absurd omega
    blocks (suc left) b s c fuel room kept regs idx p key =
        let load : (j : ℕ) → j < 32
            → lane size8 j (joined size8 32 λ l. c 0 (b + l)) ≡ at (b + j) =
          λ j h. rw (lane-joined size8 j 32 _ h, p.source) (omega (valid (b + j) omega)) in
        let add_zero : b + 0 ≡ b = omega in
        let p0 : Prefix (b + 0) (s.general rax) c = rw add_zero p in
        let mask = start hit b _ (@VIEW@) in
        let next = step b room (λ t d more save fixed index q same.
            blocks left (b + 32) t d omega omega save fixed index q same) in
        run (within 0 b omega (
            λ miss. next _ _ kept regs idx
                (skip b 0 32 _ _ p0 omega (empty hit b 0
                   (grind_qf only (miss, mask, bit_and_self (residual hit b 0))))) (@KEEP@),
            λ matched. drain 33 b 0 _ _ omega room kept regs idx p0 (@KEEP@) mask
                (λ zeroes. absurd (grind_qf only (matched, mask, zeroes))) next))

  pub implements : length src ≤ 2 ^ 32 → length src ≤ length dst
      → ((j : ℕ) → j < length src → at j < 256)
      → ((j : ℕ) → j < length dst → old j < 2 ^ 32)@VALID@
      → Implements body (arguments @ARGS@) (some (unsigned size64)) (λ y left. Spec y left.0)
  unfolding lane
  implements size space valid words@SMALL@ = record {
    result = tally hit (length src);
    left = (tabulated (length dst) wanted, tt);
    is_valid = (omega (tally_bound hit (length src)), ((length-tabulated _ _,
        λ j h. rw (get_or-tabulated _ wanted j h) (bound hit old _ j size (words j h))), tt));
    is_allowed = (refl, get_or-tabulated _ wanted);
    is_only = λ _ others ok spec.
        let same = is_tabulated _ wanted others.0 ok.1.0.0 spec.1 in (spec.0, λ i. (same i, tt));
    computes = begin omega λ e known.
        let h = known.passes in
        let base : e.general rdi + length src < 2 ^ 64 = omega in
        let top : word_at e @WORD@ + 4 * length dst < 2 ^ 64 = omega in
        let p : Prefix 0 0 (found_in e
            (passed (arguments @ARGS@) (tabulated (length dst) wanted, tt))) =
          record { count = sym (tally_start hit); source = λ _. refl; dest = initial hit old } in
        @BEGIN@;
  }
"""


def bridge(kind, linked):
    """State the SysV layout and exact functional result alongside the ELF byte literal."""
    n = arity(kind)
    keys = [f"d{i}" for i in range(n)]
    args = " ".join(["src", "dst", *keys])
    params = f"(src dst : List ℕ) ({' '.join(keys)} : ℕ)"
    layout = "".join(
        f"\n  arg_{k} : e.general {r} % 256 ≡ {k}" for k, r in zip(keys, KEYS)
    )
    out = "element (on_stack e 0) e.memory 0" if n == 4 else "e.general r8"
    passed = (
        "((h.dst_end, h.dst_size), (h.alignment, h.frame, (omega h.stack_end, omega)))"
    )
    for k in reversed(keys):
        passed = f"(h.arg_{k}, {passed})"
    valid = "".join(f" → {k} < 256" for k in keys)
    small = "".join(f" valid_{k}" for k in keys)
    return f"""from Prim.Native.Nat use ℕ, ◌%◌, ◌*◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.Code use body
from Rattle.Linked use linked_bytes
from Rattle.Proof use Spec, arguments, hit, implements, old
from Rattle.Stage1 use Exact, exact_output
from RattleAssembly.Body use Implements, passed, unsigned
from RattleAssembly.Calls use Entry, Passes{", element, on_stack" if n == 4 else ""}
from RattleAssembly.State use r8, {"r9, " if n == 4 else ""}rcx, rdi, rdx, rsi, rsp, size64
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
  dst_end : {out} + 4 * length dst < 2 ^ 64
  dst_size : 4 * length dst < 2 ^ 63
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + {16 if n == 4 else 8} < 2 ^ 64

pub bridge : {params} → length src ≤ 2 ^ 32 → length src ≤ length dst
    → ((j : ℕ) → j < length src → get_or src j 0 < 256)
    → ((j : ℕ) → j < length dst → get_or dst j 0 < 2 ^ 32){valid}
    → (assemble false body.code ≡ some [ {", ".join(map(str, linked))} ])
    × ((e : Entry) (after : List ℕ) → Layout e {args}
        → Passes e (passed (arguments {args}) (after, tt)) 0 0)
    × Exact (hit {args}) (old {args}) (length src)
    × Implements body (arguments {args}) (some (unsigned size64))
        (λ y left. Spec {args} y left.0)
bridge {args} size space valid words{small} = (encoding,
    (λ e after h. ((omega h.src_end, omega), (h.count, {passed}))),
    exact_output (hit {args}) (old {args}) (length src),
    implements {args} size space valid words{small})
"""


def certify(out, kind, found, *, specialize=None, symbol=None):
    src = out / "src"
    modules = {
        name: (proof.ROOT / f"proof/synthesis/{name}.antt").read_text()
        for name in ("Bytes", "Stage1")
    }
    modules.update(
        Proof=proof_source(kind),
        Linked=shared.linked_module(found.code),
        Bridge=bridge(kind, found.code),
    )
    if specialize is not None:
        specialize(modules)
    for name, source in modules.items():
        (src / f"{name}.antt").write_text(source)
    (src / "Lib.antt").write_text(
        "".join(f"pub mod {name}\n" for name in ("Code", "Export", *modules))
    )
    cache = out / "cache"
    cache.mkdir()
    front = scanners.checked(out, out / "antt.log", [BINS / "antt", "check", "src"])
    for name in modules:
        if not re.search(
            rf"src/{name}\.antt: [1-9]\d* declaration\(s\) admitted, 0 rejected, 0 with holes",
            front,
        ):
            raise AssertionError(f"missing clean {name} verdict in {out}")
    log = scanners.checked(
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
        t in log for t in ("kernel: new", "kernel: proved", "axioms: none", "\npassed")
    ):
        raise AssertionError(f"dual replay failed for {kind}")
    digest = scanners.digest
    return {
        "symbol": symbol or "pare_" + kind,
        "size": len(found.code),
        "elf_offset": found.offset,
        "symbol_sha256": digest(found.code),
        "elf_sha256": digest((out / "bench").read_bytes()),
        "bridge_statement": statement[1],
        "antt_sha256": digest((BINS / "antt").read_bytes()),
        "antt_core_sha256": digest((BINS / "antt-core").read_bytes()),
        "rattle": proof.REV,
        "axioms": [],
        "proof_sha256": digest((cache / "Rattle.Proof.oantt").read_bytes()),
        "bridge_sha256": digest((cache / "Rattle.Bridge.oantt").read_bytes()),
        "stage1_sha256": digest((cache / "Rattle.Stage1.oantt").read_bytes()),
    }


def prove_algebra(out, kind, *, width=32):
    """Replayable QF_BV checks, independent of the constructive AnTT proof."""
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
            raise AssertionError(f"{kind} {name}: {status}: {reason}")
        results[name] = str(status)

    def bv(n, width=64):
        return z3.BitVecVal(n, width)

    def tzcnt(word):
        t = bv(64)
        for j in reversed(range(64)):
            t = z3.If(z3.Extract(j, j, word) == 1, bv(j), t)
        return t

    # VMOVD only takes 32 bits, and VPBROADCASTB only the low byte.
    regs = [z3.BitVec(reg, 64) for reg in KEYS[: arity(kind)]]
    splats = [z3.Extract(7, 0, z3.Extract(31, 0, reg)) for reg in regs]
    packed, scalar = [], []
    for j in range(32):
        x = z3.BitVec(f"lane{j}", 8)
        flags = bv(0, 8)
        for key in splats:
            flags |= z3.If(x == key, bv(255, 8), bv(0, 8))
        packed.append(z3.Extract(7, 7, flags))
        hit = z3.Or(*(x == z3.Extract(7, 0, reg) for reg in regs))
        scalar.append(z3.If(hit, bv(1, 1), bv(0, 1)))
    prove("movemask", z3.Concat(*reversed(packed)) == z3.Concat(*reversed(scalar)))

    if width == 64 and kind == "index_delim2_u32":
        low, high = z3.BitVecs("low high", 32)
        combined = z3.ZeroExt(32, low) + (z3.ZeroExt(32, high) << 32)
        prove("pair_masks", combined == z3.Concat(high, low))
    elif width != 32:
        raise ValueError("unsupported mask width")
    m = z3.ZeroExt(64 - width, z3.BitVec("mask", width))
    t = tzcnt(m)
    bit = bv(1) << t
    rest = m & (m - 1)
    prove(
        "tzcnt",
        z3.Implies(
            m != 0,
            z3.And(
                z3.ULT(t, width),
                (m & bit) == bit,
                (m & (bit - 1)) == 0,
            ),
        ),
    )
    prove(
        "blsr",
        z3.Implies(
            m != 0,
            z3.And(
                rest == m ^ bit,
                z3.ULT(rest, m),
                z3.UGT(tzcnt(rest), t),
            ),
        ),
    )
    prove("empty", z3.And((m & m == 0) == (m == 0), (t == 64) == (m == 0)))
    base, count, n = z3.BitVecs("base count n", 64)
    index = base + t
    prove(
        "store",
        z3.Implies(
            z3.And(
                m != 0,
                z3.ULE(base, n),
                z3.ULE(n, 1 << 32),
                z3.ULE(base + width, n),
                z3.ULE(count, index),
            ),
            z3.And(
                z3.ULT(index, n),
                z3.ULE(count + 1, n),
                index == z3.ZeroExt(32, z3.Extract(31, 0, index)),
                z3.ULT(4 * count + 3, 4 * n),
            ),
        ),
    )
    return results


def benchmark_rows(out, kind, data):
    """Compare all widths on the same cases. Only 32 B has a certificate."""
    from test_pare_stage1_rattle import differential

    rows = []
    for width in (32, 64, 128):
        d = out / kind if width == 32 else out / "widths" / kind / str(width)
        if width != 32:
            build(d, kind, width)
            differential(d, kind)
        else:
            if scanners.digest((d / "bench").read_bytes()) != data["elf_sha256"]:
                raise AssertionError("linked ELF changed")
        for row in measure(d, screen=width != 32):
            rows.append(dict(row, width=width))
    return rows


def verify(out):
    """Keep proofs and screen candidates separate. Write manifests only after validation."""
    from concurrent.futures import ThreadPoolExecutor

    from test_pare_stage1_rattle import controls, differential

    out = out.resolve()
    if out.is_relative_to(proof.ROOT):
        raise ValueError("choose an artifact directory outside the checkout")
    for name in (*KINDS, "widths"):
        if (out / name).exists():
            raise FileExistsError(f"please supply a fresh --out, found {out / name}")
    tmp = out / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp)
    files = [
        "tools/pare_stage1_rattle.py",
        "tools/test_pare_stage1_rattle.py",
        "proof/synthesis/Stage1.antt",
        "proof/synthesis/Bytes.antt",
        "tools/kernel.py",
        "tools/pare_bytes_rattle.py",
        "tools/pare_series_rattle.py",
    ]
    env = {
        "head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=proof.ROOT, text=True
        ).strip(),
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True).strip(),
        "rustflags": shared.RUST_FLAGS,
        "z3": z3.get_version_string(),
        "cpu": re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())[
            1
        ],
        "affinity": 0,
        "sources": {f: scanners.digest((proof.ROOT / f).read_bytes()) for f in files},
    }
    # z3py uses a shared default context. Keep its checks serial.
    smt = {}
    for kind in KINDS:
        (out / kind).mkdir()
        smt[kind] = prove_algebra(out / kind / "smt", kind)

    def check(kind):
        d = out / kind
        found = build(d, kind)
        data = certify(d, kind, found)
        print(
            f"{kind} {data['size']} bytes, dual replay passed, axioms: none", flush=True
        )
        data["controls"] = controls(d, kind, found)
        print(
            f"{kind} rejected {len(data['controls'])} mutations on all checkers",
            flush=True,
        )
        return dict(data, **env, lemmas=smt[kind])

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(zip(KINDS, pool.map(check, KINDS)))

    # No timing in parallel with a checker or other stage-1 benchmark.
    for kind, data in results.items():
        d = out / kind
        data["differential"] = differential(d, kind)
        data["samples"] = benchmark_rows(out, kind, data)
        if scanners.digest((d / "bench").read_bytes()) != data["elf_sha256"]:
            raise AssertionError("ELF changed during measurement")
        (d / "verification.json").write_text(json.dumps(data, indent=2) + "\n")
        print(f"{kind} native and guard checks passed, timing complete", flush=True)
    return results


def report(out, results):
    first = results[KINDS[0]]
    lines = [
        "# Pare Wave 2 · Stage-1 delimiter indexers",
        "",
        (
            "Both linked Linux x86-64 kernels passed AnTT and both AnTT Core kernels "
            "with `axioms: none`. Each call returns the number of matches and writes their "
            "zero-based byte offsets as strictly increasing u32 values. Repeated delimiters "
            "count once. Every output slot after the last match keeps its original value."
        ),
        "",
        "## CPU 0 measurements",
        "",
        (
            f"WSL ml-workstation, {first['cpu']}, `{first['rustc'].splitlines()[0]}`, "
            f"`{' '.join(first['rustflags'])}`. Each binary includes the safe scalar "
            "Rust loop with bounds checks, the safe wrapper and the exact verified symbol. "
            "Both implementations use the same buffers and runtime keys. Before timing, "
            "the harness compares every emitted index and the count. Each row gives median "
            "elapsed times and the median of nine paired native/Pare ratios, alternating order. "
            "Each timed sample scans at least 16 MiB. Allocation and validation are outside timing."
        ),
        "",
        "| Delimiters | Input | Size | Hits | Rust ms | Pare ms | Speedup |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    names = {
        "step8": "8 B",
        "step10": "10 B",
        "step256": "256 B",
        "1brc": "1BRC shuffled",
        "fixed": "1BRC fixed",
        "jsonl": "JSONL 9.8 B",
    }
    below = []
    for kind, item in results.items():
        n = arity(kind)
        for r in item["samples"]:
            if r["width"] != 32:
                continue
            case = r["case"]
            size = "140 MB" if r["size"] == 140000000 else f"{r['size'] >> 20} MiB"
            lines.append(
                f"| {n} | {names[case]} | {size} | {r['hits']:,} | "
                f"{r['native_ns'] / 1e6:.3f} | {r['pare_ns'] / 1e6:.3f} | {r['speedup']:.2f}× |"
            )
            threshold = 3 if n == 4 else 4
            if r["speedup"] < threshold:
                below.append(
                    f"{n} delimiters on {names[case]} at {size} ({r['speedup']:.2f}×)"
                )
    lines += [
        "",
        (
            "The 8, 10 and 256 B cases use regular spacing with cycling delimiters. "
            "JSONL repeats a 49-byte record, counting commas, colons and both braces, "
            "then truncates to the buffer length. The two 1BRC-style buffers each have "
            "10 million rows. One repeats `Hamburg;-12.0` followed by a newline. "
            "The other uses a seeded shuffle of eight records with different lengths. "
            "Both have 20 million matches for semicolon and newline. The four-key runs "
            "also check comma and tab. These are generated inputs. The indexers match "
            "raw bytes and do not interpret quoting, escapes or numeric fields."
        ),
        "",
        (
            "Cases below the 3× four-key or 4× two-key floor were "
            + ", ".join(below)
            + "."
            if below
            else "Every reported case cleared the 3× four-key or 4× two-key floor."
        ),
        "",
        "## Loop selection",
        "",
        (
            "The certified 32-byte loop broadcasts once, compares each vector with each key, "
            "ORs the lanes and extracts a mask. TZCNT finds the next byte to emit and "
            "BLSR clears it and supplies the loop condition. The last 0–31 bytes use scalar "
            "comparisons. PREFETCHT0 hints look ahead 4096 input bytes and 2048 output bytes. "
            "Hints can extend past the slices. Rattle models them as no-ops. Actual loads and "
            "stores are bounds-checked in the proof."
        ),
        "",
        (
            "The screen compares the selected loop with a combined 64-bit mask and a "
            "four-vector empty-block skip. Both alternatives passed native differentials "
            "and guard checks. Only the 32-byte loop was certified. The table gives median "
            "microseconds per scan, using nine samples for 32 B and five for the alternatives. "
            "The smaller loop limits tail work and needs one mask per load. "
            "A single width need not win every size and density on a shared WSL host."
        ),
        "",
        "| Delimiters | Spacing | MiB | 32 B µs | 64 B µs | 128 B µs | Fastest width |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for kind, item in results.items():
        for case in ("step8", "step256"):
            for mib in (4, 32):
                times = {
                    r["width"]: r["pare_ns"] / 1000
                    for r in item["samples"]
                    if r["case"] == case and r["size"] == mib << 20
                }
                lines.append(
                    f"| {arity(kind)} | {names[case]} | {mib} | {times[32]:.1f} | "
                    f"{times[64]:.1f} | {times[128]:.1f} | {min(times, key=times.get)} B |"
                )
    lines += [
        "",
        "## Verification",
        "",
        (
            "The theorem requires valid disjoint input and output slices, length at most 2³² "
            "and at least one output element per input byte. The SysV layout passes the two-key "
            "output pointer in R8 and the four-key pointer in the first stack slot above the "
            "return address. The latter reuses RDX and RCX in the vector loop, recovering "
            "their delimiter bytes from YMM8 and YMM9 for the tail."
        ),
        "",
        (
            "`Rattle.Bridge.bridge` binds the linked byte literal, ABI, exact rank property and "
            "`Implements`. The proof maintains the scalar count and entire output after each "
            "prefix. The residual mask contains precisely the remaining lanes. A nonzero mask "
            "advances past its first match, and a zero mask advances over the remaining gap. "
            "The final theorem proves every hit is present at its rank, every written index "
            "is a hit, strict order and suffix preservation. The trusted boundary includes "
            "Rattle’s x86 model, native extensions nat/char/string, the ELF parser, "
            "the Rust caller contract and AVX2/BMI1 hardware."
        ),
        "",
        f"Repo base `{first['head']}`. Pinned Rattle `{first['rattle']}`.",
        "",
        f"- AnTT SHA-256 `{first['antt_sha256']}`",
        f"- AnTT Core SHA-256 `{first['antt_core_sha256']}`",
        f"- Shared Stage1.oantt SHA-256 `{first['stage1_sha256']}`",
        "",
        (
            f"Z3 {first['z3']} returned `unsat` for all negated movemask, TZCNT, BLSR, "
            "empty-mask and store claims for each arity. SMT queries are independent checks. "
            "The AnTT proofs use no Z3 assumptions."
        ),
    ]
    for kind, item in results.items():
        c = item["differential"]
        lines += [
            "",
            f"### `{item['symbol']}` · {item['size']} bytes",
            "",
            f"- ELF symbol offset `{item['elf_offset']}`",
            f"- Symbol SHA-256 `{item['symbol_sha256']}`",
            f"- Bridge statement hash `{item['bridge_statement']}`",
            f"- Proof.oantt SHA-256 `{item['proof_sha256']}`",
            f"- Bridge.oantt SHA-256 `{item['bridge_sha256']}`",
            f"- ELF SHA-256 `{item['elf_sha256']}`",
            "",
            f"Passed {c['shapes']:,} length/alignment combinations, including lengths 0–300, "
            "no hits, all hits, repeated delimiters, alternating and irregular input. "
            f"Also passed {c['singletons']:,} singleton cases, {c['masks']:,} 16-bit patterns "
            f"at three placements, {c['guarded']:,} guard-page calls and {c['long']} long inputs. "
            + (
                "Sparse mappings exercised lengths 2³²−1 and 2³², including index 0xffffffff."
                if c["boundary"] == 2
                else "Sparse 4 GiB boundary tests were disabled."
            ),
            "",
            "| Mutation | Declaration | AnTT | Core new | Core proved |",
            "|---|---|---|---|---|",
        ]
        for r in item["controls"]:
            lines.append(
                f"| {r['name']} | `{r['target']}` | {r['antt']} | {r['both']} | {r['proved']} |"
            )
    lines += [
        "",
        (
            "Semantic mutants replace only the code definition and omit the encoding theorem "
            "from replay. They change the second broadcast, select a partial comparison mask, "
            "replace BLSR with BLSI or TZCNT with POPCNT, change the store offset or scale, "
            "or duplicate a scalar comparison. The last control flips one bit inside a copy "
            "of the linked ELF symbol and re-extracts it with `tools/kernel.py`. No mutant is "
            "executed. Dual mode stops on the first rejection, so proved mode also runs separately."
        ),
        "",
        "## Artifacts and replay",
        "",
        (
            f"Under `{out}`, each `index_delim*_u32` directory contains `bench`, "
            "`verification.json`, assembly bytes, Rust sources, AnTT sources and cache, "
            "checker transcripts, raw timings and SMT queries. The certificate test calls "
            "`pare_cert_store._extract_beyond_cert` for each directory. Store registration "
            "and repository certificate files are outside this change."
        ),
        "",
        "```sh",
        "cd /path/to/simd-bridge",
        'export PATH="$HOME/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"',
        "export RUSTUP_TOOLCHAIN=nightly-2026-08-15",
        f"PARE_STAGE1_OUT={out} python -B tools/test_pare_stage1_rattle.py -v",
        f"run=$(mktemp -d {out}/replay-XXXXXXXX)",
        'python -B tools/pare_stage1_rattle.py --out "$run"',
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT, help="directory for new kernel artifacts"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    results = verify(out)
    text = report(out, results)
    path = out.parent / "stage1_report.md" if out == ROOT else out / "report.md"
    path.write_text(text)
    print(f"Report saved to {path}")


if __name__ == "__main__":
    main()
