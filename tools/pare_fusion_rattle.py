#!/usr/bin/env python3
"""Build Pare's fused AVX2 kernels in an isolated directory under /tmp.

Run python tools/test_pare_fusion_rattle.py for dual replay, mutation controls,
differential tests and pinned measurements. The two reductions differ in
whether the wrapping affine map is shifted before the clamped left fold.
"""

import json
import re
import subprocess
import tempfile
from pathlib import Path

import pare_series_rattle as shared
import synth_rattle as sr
import synth_smt as smt
import synth_wide
import z3
from synth_rattle import _replace

import proof

FOLDER = proof.ROOT / "proof/synthesis"
SHIFTS = {"fused_scaled_clamped_sum": 3, "fused_transform_clamped_sat_add": 0}
PIPELINE = "fused_3pass_pipeline"
KINDS = (*SHIFTS, PIPELINE)
MAX = 2**32 - 1
SHUFFLES = (0x4E, 0xB1)

REDUCE_ABI = (
    "src: *const u32, len: usize, init: u32, cap: u32, a: u32, b: u32",
    "src: &[u32], init: u32, cap: u32, a: u32, b: u32",
    "src.as_ptr(), src.len(), init, cap, a, b",
)

REDUCE_BRIDGE = (
    shared.BRIDGE
    + """from Prim.Native.Nat use ◌*◌
from RattleAssembly.State use r8, r9
from Rattle.Proof use arguments, call, implements, answer
from native.List use length
from std.List use List, [], ◌∷◌
"""
    + shared.ENCODING
    + """
pub record Layout (e : Entry) (src : List ℕ) (x k a b : ℕ) : Type 0 where
  src_end : e.general rdi + 4 * length src < 2 ^ 64
  src_size : 4 * length src < 2 ^ 63
  count : e.general rsi ≡ length src
  init : e.general rdx % 2 ^ 32 ≡ x
  limit : e.general rcx % 2 ^ 32 ≡ k
  mult : e.general r8 % 2 ^ 32 ≡ a
  bias : e.general r9 % 2 ^ 32 ≡ b
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : (src : List ℕ) (x k a b : ℕ)
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) → Layout e src x k a b → Passes e (call src x k a b) 0 0)
    × Implements body (arguments src x k a b) (some (unsigned size32))
        (λ y _. y ≡ answer src x k a b)
bridge src x k a b = (encoding,
    (λ e h. ((h.src_end, h.src_size), (h.count, (h.init, (h.limit, (h.mult, (h.bias,
        (h.alignment, h.frame, (omega h.stack_end, omega))))))))),
    implements src x k a b)
"""
)


def reduce_ops(shift):
    """SysV. The only memory operand is a read from src. RDX becomes the index."""
    ops = [
        "narrow (mov rax (reg rdx))",
        "narrow (mov rcx (reg rcx))",
        "mov rdx (imm 0)",
        "cmp rsi (imm 0)",
        "jcc equal 3",
        "cmp rax (reg rcx)",
        "jcc above_or_equal 5",
    ]
    broadcasts = [(5, "r8"), (7, "rcx"), (8, "r9")]
    if not shift:
        ops.append(f"narrow (mov r11 (imm {MAX}))")
        broadcasts.append((6, "r11"))
    for v, reg in broadcasts:
        ops += [f"vmovd {v} {reg}", f"vpbroadcast size32 {v} (vreg {v})"]
    ops += [
        "label 0",
        "lea r10 (at rdx 32)",
        "cmp rsi (reg r10)",
        "jcc below 2",
    ]
    for v in range(4):
        ops.append(f"vpmull size32 {v} 5 (vaddress (indexed rdi rdx size32 {32 * v}))")
    ops += [f"vpadd size32 {v} {v} (vreg 8)" for v in range(4)]
    if shift:
        ops += [f"vpsrl size32 {v} {v} {shift}" for v in range(4)]

    def combine(u, v):
        # Bounding the first operand prevents wrap in a dword add.
        # Four shifted inputs already fit in 31 bits.
        return (
            [f"vpadd size32 {u} {u} (vreg {v})"]
            if shift
            else [
                f"vpsub size32 4 6 (vreg {v})",
                f"vpminu size32 4 {u} (vreg 4)",
                f"vpadd size32 {u} 4 (vreg {v})",
            ]
        )

    ops += combine(0, 1) + combine(2, 3) + combine(0, 2)
    ops += ["vpminu size32 0 0 (vreg 7)", "mov rdx (reg r10)", "label 1"]
    # Widen once. Neither the eight lane totals nor the seed can overflow
    # the 64-bit tree, even before clamping.
    ops += [
        "vextract 1 0",
        "vpmovzx size32 0 (vreg 0)",
        "vpmovzx size32 1 (vreg 1)",
        "vpadd size64 0 0 (vreg 1)",
    ]
    for order in SHUFFLES:
        ops += [f"vpermq 1 0 {order}", "vpadd size64 0 0 (vreg 1)"]
    # A widened add lets a single comparison catch carry and clamping.
    ops += [
        "vmovq_out r11 0",
        "add rax (reg r11)",
        "label 4",
        "cmp rax (reg rcx)",
        "jcc above_or_equal 5",
        "jmp 0",
        "label 2",
        "cmp rdx (reg rsi)",
        "jcc above_or_equal 3",
        "narrow (mov r11 (mem (indexed rdi rdx size32 0)))",
        "narrow (imul r11 (reg r8))",
        "narrow (add r11 (reg r9))",
    ]
    if shift:
        ops.append(f"narrow (shr r11 {shift})")
    return ops + [
        "add rax (reg r11)",
        "inc rdx",
        "jmp 4",
        "label 3",
        "vzeroupper",
        "ret",
        "label 5",
        "mov rax (reg rcx)",
        "vzeroupper",
        "ret",
    ]


def reduction_modules(shift):
    # Expose two existing, proved 32-element lemmas in the private build.
    reduce = (FOLDER / "Reduce.antt").read_text()
    reduce = _replace(reduce, "abbrev group :", "abbrev pub group :")
    reduce = _replace(reduce, "    group_step :", "    pub group_step :")
    theorem = _replace(
        (FOLDER / "Fusion.antt").read_text(), "/ 2 ^ 3\n", f"/ 2 ^ {shift}\n"
    )
    if shift:
        # No saturation constant is needed for the four shifted words.
        theorem = sr._span(theorem, "sat_mod :", "mod _ (src", "")
        theorem = sr._span(theorem, "    full :", "    cap :", "")
        theorem = _replace(
            theorem,
            "                  full = λ j bound. simp (lane-joined) omega;\n",
            "",
        )
        theorem = theorem.replace("full = p.full; ", "")
        theorem = _replace(theorem, "p.full, p.cap", "p.cap")
        theorem = _replace(theorem, "choose_min, sat_mod", "choose_min")
        theorem = _replace(theorem, "◌-◌, ", "")
    return {
        "Reduce": reduce,
        "Word": (FOLDER / "Word.antt").read_text(),
        "Proof": theorem,
    }


HI, MASK = 0xBFFF_FFFF, 0xA5A5_5A5A
MAP_ABI = (
    "dst: *mut u32, n: usize, src: *const u32, m: usize, k: u32",
    "dst: &mut [u32], src: &[u32], k: u32",
    "dst.as_mut_ptr(), dst.len(), src.as_ptr(), src.len(), k",
)


def pipeline_modules(upstream, hi, mask):
    """Specialize the clamp and XOR, leaving the multiply parameter dynamic."""
    for word in (hi, mask):
        if type(word) is not int or not 0 <= word <= MAX:
            raise ValueError("expected u32 pipeline constants")
    expr = ["xor", ["min", ["add", ["mul", "k", "src"], "dst"], hi], mask]
    scalar = sr._Loop(expr, False)
    vector = sr._Loop(expr, True, compact=True, scheduled=True)
    template = upstream / "rattle/tests/programs/assembly"
    body = sr._body((template / "specs/AddScaled.antt").read_text(), scalar, vector)
    body = _replace(
        body, "eight elements at a time", "32 elements, then eight at a time"
    )
    spec = sr._contract((template / "specs/Lib.antt").read_text(), expr)
    spec = spec[spec.index("from Prim.Native.Nat") :]
    theorem = sr._proof(
        (template / "proofs/AddScaled.antt").read_text(), scalar, vector
    )

    # Keep the existing 8-word cleanup. Issue all four multiplies, then
    # adds, minima and XORs before the first store. Every access in program
    # order has a corresponding 'within' proof in the new loop lemma.
    scheduled, reads = synth_wide._scheduled(vector, 4)
    ops = [
        "label wide",
        "lea rcx (at rax 32)",
        "cmp rcx (reg rsi)",
        "jcc above blocks",
        *scheduled,
        "mov rax (reg rcx)",
        "jmp wide",
    ]
    body = _replace(
        body, "abbrev pub blocks", "abbrev pub wide : ℕ\nwide = 3\n\nabbrev pub blocks"
    )
    body = _replace(
        body, "    ∷ label blocks", sr._instructions(ops) + "    ∷ label blocks"
    )
    wide = synth_wide._loop_proof(theorem, vector, 32, reads)
    theorem = _replace(theorem, "  pub implements :", wide + "  pub implements :")
    theorem = _replace(theorem, "by_blocks entry omega", "by_wide entry omega")
    theorem = _replace(
        theorem,
        "Rattle.assembly.specs.AddScaled use blocks",
        "Rattle.Code use wide, blocks",
    )
    theorem = _replace(theorem, "Rattle.assembly.specs use", "Rattle.Spec use")

    bridge = (proof.ROOT / "proof/Bridge.antt").read_text()
    bridge = _replace(
        bridge,
        "from Rattle.assembly.specs use IsScaledSum, in_avx2",
        "from Rattle.Code use body\nfrom Rattle.Spec use IsMap\n"
        "from Rattle.Linked use linked_bytes",
    )
    bridge = sr._span(bridge, "abbrev pub linked_bytes", "pub encoding", "")
    bridge = bridge.replace("in_avx2", "body").replace("IsScaledSum", "IsMap")
    bridge = _replace(
        bridge,
        "→ (assemble false body.code ≡ some linked_bytes)",
        "→ (assemble false body.code ≡ some [ LINKED_BYTES ])",
    )
    return {
        "Code": body,
        "Spec": spec,
        "Word": (FOLDER / "Word.antt").read_text(),
        "Proof": theorem,
    }, bridge


# Both harnesses put black_box at the call boundary only. Inspect the native
# symbol after linking to catch LLVM changing the baseline.
REDUCE_RS = """
#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(src: &[u32], init: u32, cap: u32, a: u32, b: u32) -> u32 {
    let tmp: Vec<u32> = src.iter().map(|x|
        x.wrapping_mul(a).wrapping_add(b) >> @SHIFT@
    ).collect();
    let mut acc = init;
    for &x in &tmp {
        acc = acc.saturating_add(x).min(cap);
    }
    acc
}

fn main() {
    let mut seed = 0x512cc32;
    let mut data = vec![0; 4104];
    let mut cases = 0;
    for mode in 0..4 {
        for value in &mut data {
            *value = match mode {
                0 => random(&mut seed),
                1 => random(&mut seed) & 127,
                2 => u32::MAX - (random(&mut seed) & 7),
                _ => 0,
            };
        }
        let m = u32::MAX;
        for n in (0..=97).chain([127,128,129,255,256,257,1023,1024,1025,4095,4096,4097]) {
            for offset in 0..8 {
                let src = &data[offset..offset+n];
                for (x,k,a,b) in [
                    (0,0,1,0), (m,1,3,7), (0,m,1,0), (m-7,m,0,m),
                    (17,99,m,m), (1,m,3,17), (37,37,0,0), (0,1<<31,1<<31,1<<31),
                    (random(&mut seed),random(&mut seed),random(&mut seed),random(&mut seed))
                ] {
                    assert_eq!(native(src,x,k,a,b),generated::apply(src,x,k,a,b),
                               "n={n} offset={offset} x={x} cap={k} a={a} b={b}");
                    cases += 1;
                }
            }
        }
    }
    // Exact threshold, one below and one above, including distributed
    // absorption with a nonzero seed, and an isolated hit in every lane.
    for i in 0..193 {
        for fill in [0, 8] {
            let mut src = [fill;193];
            src[i] = 16000;
            let hit = native(&src[..=i], 53, u32::MAX, 1, 0);
            for k in hit-1..=hit+1 {
                assert_eq!(native(&src,53,k,1,0),generated::apply(&src,53,k,1,0));
                cases += 1;
            }
        }
    }
    println!("differential={cases} passed");
    for n in [1<<20, 1<<23] {
        let src: Vec<u32> = (0..n).map(|_| random(&mut seed) & 31).collect();
        let (init, a, b) = (17, 3, 11);
        for pct in [1,10,50,100] {
            let end = n*pct/100;
            let cap = if pct == 100 {
                assert_ne!(native(&src,init,u32::MAX,a,b),u32::MAX);
                u32::MAX
            } else {
                let threshold = native(&src[..end],init,u32::MAX,a,b);
                assert!(native(&src[..end-1],init,u32::MAX,a,b) < threshold);
                threshold
            };
            let expected = native(&src,init,cap,a,b);
            assert_eq!(expected == cap, pct != 100);
            assert_eq!(generated::apply(&src,init,cap,a,b),expected);
            let runs = if n == 1<<20 { 4 } else { 1 };
            measure(&format!("n={n} pct={pct} result={expected}"),(runs,runs*100/pct),
                || native(black_box(&src),black_box(init),black_box(cap),black_box(a),black_box(b)),
                || generated::apply(black_box(&src),black_box(init),black_box(cap),black_box(a),black_box(b)));
        }
    }
}
"""

PIPELINE_RS = """
const HI: u32 = @HI@;
const MASK: u32 = @MASK@;

#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(dst: &mut [u32], src: &[u32], k: u32) {
    assert_eq!(dst.len(),src.len());
    for i in 0..dst.len() {
        dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(k));
    }
    for d in dst.iter_mut() { *d = (*d).min(HI); }
    for d in dst.iter_mut() { *d ^= MASK; }
}

fn main() {
    let mut seed = 0xb0412345;
    let mut cases = 0;
    let src: Vec<u32> = (0..4112).map(|_| random(&mut seed)).collect();
    let dst: Vec<u32> = (0..4112).map(|_| random(&mut seed)).collect();
    for n in (0..=97).chain([127,128,129,255,256,257,1023,1024,1025,4095,4096,4097]) {
        for j in 0..8 {
            for i in 0..8 {
                let source = &src[j..j+n];
                for k in [0,1,u32::MAX,1<<31,random(&mut seed)] {
                    let mut reference = dst[..n+15].to_vec();
                    let mut actual = reference.clone();
                    native(&mut reference[i..i+n],source,k);
                    generated::apply(&mut actual[i..i+n],source,k);
                    // Include both guard regions in every comparison.
                    assert_eq!(reference,actual,"n={n} src={j} dst={i} k={k}");
                    cases += 1;
                }
            }
        }
    }
    let mut edges = [0,1,HI.wrapping_sub(1),HI,HI.wrapping_add(1),MASK,1<<31,u32::MAX].repeat(9);
    let mut actual = edges.clone();
    let zeros = vec![0;edges.len()];
    native(&mut edges,&zeros,1);
    generated::apply(&mut actual,&zeros,1);
    assert_eq!(edges,actual);
    println!("differential={} passed", cases+1);
    for n in [1<<20,1<<23] {
        let src: Vec<u32> = (0..n).map(|_| random(&mut seed)).collect();
        let mut dst: Vec<u32> = (0..n).map(|_| random(&mut seed)).collect();
        let mut actual = dst.clone();
        let k = 0x1234_abcd;
        native(&mut dst,&src,k);
        generated::apply(&mut actual,&src,k);
        assert_eq!(dst,actual);
        let reps = if n == 1<<20 { 16 } else { 3 };
        measure(&format!("n={n}"),(reps,reps),
            || { native(black_box(&mut dst),black_box(&src),black_box(k)); dst[0] },
            || { generated::apply(black_box(&mut actual),black_box(&src),black_box(k)); actual[0] });
        assert_eq!(dst,actual);
    }
}
"""


def verify_z3(kind, out, hi=HI, mask=MASK):
    """Independent lane and fold equivalences. AnTT verifies the actual schedule."""
    checks = []

    def prove(name, claim):
        check = smt._check(z3, z3.Not(claim), out / f"{name}.smt2")
        checks.append(check)
        print(f"Z3 {name}: {check['status']}")

    def umin(x, y):
        return z3.If(z3.ULT(x, y), x, y)

    x, y, z, cap, a, b = z3.BitVecs("x y z cap a b", 32)
    prove("partition-32", z3.Not(smt._bounds_failure(z3, 32)))
    if kind == PIPELINE:
        # Rust pass order versus the multiply-first, register-resident lane.
        first = y + x * a
        second = z3.If(z3.UGT(first, hi), hi, first)
        prove("three-pass", (second ^ mask) == (umin(a * x + y, hi) ^ mask))
        prove("partition-8", z3.Not(smt._bounds_failure(z3, 8)))
    else:
        shift = SHIFTS[kind]

        def extend(t):
            return z3.ZeroExt(32, t)

        mathematical = extend(x) * extend(a) + extend(b)
        prove(
            "map",
            z3.LShR(x * a + b, shift)
            == z3.ZeroExt(shift, z3.Extract(31, shift, mathematical)),
        )
        if shift:
            total = sum(extend(z3.LShR(t, shift)) for t in (x, y, z, a))
            prove("stripe-fits", z3.ULE(total, MAX))

        def step(u, v):
            return umin(smt._scalar(z3, "sat_add", u, v), cap)

        prove("saturate", umin(x, MAX - y) + y == smt._scalar(z3, "sat_add", x, y))
        prove("left-fold", step(step(x, y), z) == step(x, step(y, z)))
        prove("commute", step(x, y) == step(y, x))
        prove("absorber", z3.Implies(z3.UGE(x, cap), step(x, y) == cap))
        # A pair can saturate at MAX before the group is clipped at cap.
        prove(
            "delayed-clamp",
            step(x, smt._scalar(z3, "sat_add", y, z)) == step(step(x, y), z),
        )
        # Interpret the two VPERMQ immediates on arbitrary u32 stripe totals.
        lanes = [extend(z3.BitVec(f"lane{j}", 32)) for j in range(8)]
        sums = [lanes[j] + lanes[j + 4] for j in range(4)]
        for order in SHUFFLES:
            sums = [v + sums[(order >> (2 * j)) & 3] for j, v in enumerate(sums)]
        prove("horizontal", sums[0] == sum(lanes))
        prove("tree-fits", z3.ULT(extend(x) + sum(lanes), 1 << 36))
        widened = extend(x) + extend(y)
        prove(
            "widened-exit",
            step(x, y)
            == z3.If(z3.UGE(widened, extend(cap)), cap, z3.Extract(31, 0, widened)),
        )
    (out / "z3.json").write_text(json.dumps(checks, indent=2) + "\n")


def dual_replay(upstream, out):
    """Replay the same post-link bridge with both kernels, without changing shared settings."""
    manifest = out / "verification.json"
    checks = json.loads(manifest.read_text())
    command = [
        upstream / "antt/target/release/antt-core",
        "--kernel",
        "both",
        "--show",
        "Rattle.Bridge.bridge",
        "--hashes",
        *shared.CORE_ARGS,
        out / "cache",
    ]
    replay = subprocess.run(
        command,
        check=False,
        cwd=out,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log = replay.stdout
    (out / "antt-core-both.log").write_text(log)
    replay.check_returncode()
    expected = [
        "kernel: new",
        "kernel: proved",
        "axioms: none",
        "passed",
        'content hash of the statement of "Rattle.Bridge.bridge": '
        + checks["bridge_statement"],
    ]
    if not all(fragment in log for fragment in expected):
        raise AssertionError("missing dual kernel verdict for the linked bridge")
    checks["kernels"] = ["new", "proved"]
    manifest.write_text(json.dumps(checks, indent=2) + "\n")


def synthesize(kind, upstream=shared.UPSTREAM, out=None, *, hi=HI, mask=MASK):
    if kind not in KINDS:
        raise ValueError(kind)
    upstream = Path(upstream).resolve()
    out = (
        Path(out).resolve()
        if out
        else Path(tempfile.mkdtemp(prefix=kind + "-", dir="/tmp"))
    )
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"expected an empty output directory: {out}")
    print(out, flush=True)
    if kind == PIPELINE:
        modules, bridge = pipeline_modules(upstream, hi, mask)
        abi = MAP_ABI
        rust = PIPELINE_RS.replace("@HI@", str(hi)).replace("@MASK@", str(mask))
    else:
        shift = SHIFTS[kind]
        modules = {
            "Code": shared.code_module(reduce_ops(shift)),
            **reduction_modules(shift),
        }
        bridge, abi = REDUCE_BRIDGE, REDUCE_ABI
        rust = REDUCE_RS.replace("@SHIFT@", str(shift))
    verify_z3(kind, out, hi, mask)
    shared.project(upstream, out, {"Export": shared.EXPORT, **modules})
    checker = upstream / "antt/target/release/antt"
    normal = subprocess.check_output(
        [checker, "nf", "--no-cache", "src/Export.antt", "octets"], cwd=out, text=True
    )
    literal = "".join(normal.split())
    if not re.fullmatch(r"some\((?:[0-9]+∷)+\[\]\)", literal):
        raise ValueError(f"Rattle assembler returned {literal[:120]}")
    code = bytes(map(int, re.findall(r"[0-9]+", literal)))
    symbol = "pare_" + kind
    wrapper = shared.wrapper(symbol, code, *abi, avx2=True)
    if kind == PIPELINE:
        # The map contract returns no scalar, and requires equal lengths.
        wrapper = wrapper.replace(" -> u32", "")
        wrapper = _replace(
            wrapper,
            "    unsafe {",
            "    assert_eq!(dst.len(), src.len());\n    unsafe {",
        )
    (out / "generated.rs").write_text(wrapper)
    (out / "main.rs").write_text(shared.MEASURE + rust)
    subprocess.run(
        ["rustc", *shared.RUST_FLAGS, "main.rs", "-o", "bench"], cwd=out, check=True
    )
    found = shared.check_linked(out, upstream, symbol, code, bridge)
    dual_replay(upstream, out)
    return out, found


if __name__ == "__main__":
    args = shared.cli(KINDS)
    synthesize(args.kind, args.rattle, args.out)
