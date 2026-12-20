"""Linked FP/AI differential tests and benchmarks for the pinned WSL toolchain.

Run the Python tests with PARE_FP_AI_INTEGRATION=1 to rebuild all certificates.
Set PARE_FP_AI_ARTIFACTS to check an existing directory without a rebuild.
Each generated Linux x86-64 executable checks its own linked kernel on startup.
Pass --bench to additionally measure it and retain raw timings in stdout.
"""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HARNESS = r"""
mod generated;
use std::{hint::black_box, mem::size_of, time::Instant};

fn random(seed: &mut u64) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 17) as u32
}

// Two disjoint mappings. Each buffer independently abuts either inaccessible
// page, including the trailing guard itself for an empty slice. Protect inputs
// against writes and compare the entire slack region on either side of dst.
fn guarded<A, B>(writes: bool, a_mask: u8, mut check: impl FnMut(*mut A, *const B, usize)) -> usize {
    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mmap(p: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn mprotect(p: *mut u8, len: usize, prot: i32) -> i32;
        fn munmap(p: *mut u8, len: usize) -> i32;
    }
    let mut cases = 0;
    let mut seed = 0xd0a7f32;
    unsafe {
        let page = getpagesize() as usize;
        assert!(page >= 300 * size_of::<A>().max(size_of::<B>()));
        let mut pages = [std::ptr::null_mut(); 2];
        for (i, p) in pages.iter_mut().enumerate() {
            let base = mmap(std::ptr::null_mut(), 3*page, 0, 0x22, -1, 0);
            assert_ne!(base as isize, -1);
            *p = base.add(page);
            assert_eq!(mprotect(*p, page, 3), 0);
            let mask = if i == 0 { a_mask } else { 255 };
            for j in 0..page { p.add(j).write(random(&mut seed) as u8 & mask); }
            if !writes || i == 1 { assert_eq!(mprotect(*p, page, 1), 0); }
        }
        let [a,b] = pages;
        for n in 0..=300 {
            let len = n*size_of::<A>();
            for left in [0, page-len] {
                for right in [0, page-n*size_of::<B>()] {
                    let before = std::slice::from_raw_parts(a, page).to_vec();
                    check(a.add(left).cast(), b.add(right).cast(), n);
                    let after = std::slice::from_raw_parts(a, page);
                    assert_eq!(&before[..left], &after[..left]);
                    assert_eq!(&before[left+len..], &after[left+len..]);
                    cases += 1;
                }
            }
        }
        for p in pages { assert_eq!(munmap(p.sub(page), 3*page), 0); }
    }
    cases
}

fn sample<T>(reps: usize, mut call: impl FnMut() -> T) -> u128 {
    black_box(call());
    let t = Instant::now();
    for _ in 0..reps { black_box(call()); }
    t.elapsed().as_nanos()
}

// Rotate the order, with 256 MiB of logical input + output footprint per batch.
// Buffer initialization and one warm-up call per batch are outside the timer.
fn measure(bytes: usize, n: usize, count: usize, mut run: impl FnMut(usize, usize) -> u128) {
    let reps = (256 << 20)/bytes;
    let mut times = [[0.0; 12]; 3];
    for round in 0..12 {
        for offset in 0..count {
            let i = (round + offset) % count;
            let ns = run(i, reps);
            let name = ["native", "pare", "@THIRD@"][i];
            println!("sample {bytes} {name} {round} {reps} {ns}");
            times[i][round] = ns as f64 / reps as f64;
        }
    }
    let [native, pare, @THIRD@] = times.map(|mut v| {
        v.sort_by(f64::total_cmp);
        (v[5]+v[6])*0.5
    });
    print!("bytes={bytes} n={n} native_ns={native:.3} pare_ns={pare:.3} speedup={:.4}", native/pare);
    if count == 3 {
        print!(" @THIRD@_ns={@THIRD@:.3} @THIRD@_speedup={:.4}", @THIRD@/pare);
    }
    println!();
}

fn main() {
    assert!(is_x86_feature_detected!("avx2"));
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let cpus = status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).unwrap().trim();
    println!("cpu={cpus}");
    differential();
    if std::env::args().any(|arg| arg == "--bench") {
        for bytes in [@SIZES@] { benchmark(bytes); }
    }
}
"""


def harness(sizes="4096, 128 << 10, 4 << 20", third="unfused"):
    return HARNESS.replace("@SIZES@", sizes).replace("@THIRD@", third)


COMMON = harness()


DOT = r"""
type A = @A@;
type B = @B@;

#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(a: &[A], b: &[B]) -> i32 {
    assert_eq!(a.len(), b.len());
    let mut acc = 0i32;
    for i in 0..a.len() {
        acc = acc.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32));
    }
    acc
}

fn pare(a: &[A], b: &[B]) -> i32 {
    assert_eq!(a.len(), b.len());
    unsafe { generated::pare_@KIND@(a.as_ptr(), b.as_ptr(), a.len()) }
}

fn check(a: &[A], b: &[B]) {
    @REQUIRE@
    // Even the largest test fits in i64, so truncate once, after summing.
    let exact = a.iter().zip(b).map(|(&x,&y)| i64::from(x)*i64::from(y)).sum::<i64>() as i32;
    assert_eq!(native(a,b), exact);
    assert_eq!(pare(a,b), exact, "n={}", a.len());
}

fn differential() {
    let mut seed = 0xd07_001;
    let mut cases = 0;
    let x: Vec<_> = (0..332).map(|_| @RANDOM@).collect();
    let y: Vec<_> = (0..332).map(|_| random(&mut seed) as B).collect();
    for n in 0..=300 {
        for offset in 0..32 {
            let j = (5*offset+3)%32;
            check(&x[offset..offset+n], &y[j..j+n]);
            cases += 1;
        }
        // Includes the i16 double-MIN wrap, and both i8 saturation directions.
        for a in [A::MIN, 0, 1, 127, @MAX@] {
            for b in [B::MIN, -1, 0, 1, B::MAX] {
                check(&[a;300][..n], &[b;300][..n]);
                cases += 1;
            }
        }
    }
    for b in [B::MIN, B::MAX] {
        check(&vec![@MAX@; 1_048_583], &vec![b; 1_048_583]);
        cases += 1;
    }
    let protected = guarded(false, @MASK@, |a,b,n| unsafe {
        check(std::slice::from_raw_parts(a,n), std::slice::from_raw_parts(b,n));
    });
    println!("differential={cases} guarded={protected} native_nan_differences=0");
}

fn benchmark(bytes: usize) {
    let n = bytes/(size_of::<A>()+size_of::<B>());
    let mut seed = 0x51_4d;
    let a: Vec<_> = (0..n).map(|_| @RANDOM@).collect();
    let b: Vec<_> = (0..n).map(|_| random(&mut seed) as B).collect();
    check(&a,&b);
    measure(bytes,n,2, |which,reps| match which {
        0 => sample(reps, || native(black_box(&a),black_box(&b))),
        _ => sample(reps, || pare(black_box(&a),black_box(&b))),
    });
}
"""


FMA = r"""
const RELU: bool = @RELU@;
const INF: u32 = 0x7f80_0000;
const SIGN: u32 = 0x8000_0000;
const QUIET: u32 = 0x0040_0000;
const EDGE: [u32; 21] = [
    0, SIGN, 1, SIGN|1, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
    0x7f7fffff, 0xff7fffff, INF, SIGN|INF, 0x7fc00011, 0xffc00033,
    0x7f800022, 0xff800044, 0x3f800000, 0xbf800000, 0x3f800001, 0xbf800002, 0x3f000000,
];

#[inline(always)]
fn post(x: f32) -> f32 {
    if RELU && !(x > 0.0) { 0.0 } else { x }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(dst: &mut [f32], src: &[f32], alpha: f32@BIAS_ARG@) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = post(src[i].mul_add(alpha, @ADD@));
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn unfused(dst: &mut [f32], src: &[f32], alpha: f32@BIAS_ARG@) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = post(@ADD@ + src[i] * alpha);
    }
}

fn pare(dst: &mut [f32], src: &[f32], alpha: f32@BIAS_ARG@) {
    assert_eq!(dst.len(), src.len());
    unsafe { generated::pare_@KIND@(dst.as_mut_ptr(), src.as_ptr(), dst.len(), alpha@BIAS@); }
}

// Integer oracle, independent of LLVM's FMA lowering. Rattle's roles231
// chooses the first NaN from the factors, then the addend, and quiets it.
fn fma_bits(a: u32, b: u32, c: u32) -> u32 {
    for x in [a,b,c] {
        if x & !SIGN > INF { return x | QUIET; }
    }
    let p_sign = (a^b)&SIGN;
    if a & !SIGN == INF || b & !SIGN == INF {
        if a & !SIGN == 0 || b & !SIGN == 0 || c == (p_sign^SIGN)|INF {
            return SIGN|INF|QUIET;
        }
        return p_sign|INF;
    }
    if c & !SIGN == INF { return c; }
    if a & !SIGN == 0 || b & !SIGN == 0 {
        return if c & !SIGN == 0 { c & p_sign } else { c };
    }
    // The significands have at most 24 bits. Align a 48-bit product and a
    // 24-bit term at a common exponent with 76 low bits for cancellation.
    // For larger gaps the discarded operand can only affect sticky rounding.
    fn decode(x: u32) -> (u128, i32) {
        let e = ((x >> 23) & 255) as i32;
        let m = (x & 0x007fffff) | ((e != 0) as u32) << 23;
        (m as u128, e.max(1)-150)
    }
    let (ma,ea) = decode(a);
    let (mb,eb) = decode(b);
    let (mc,ec) = decode(c);
    let base = if mc == 0 { ea+eb } else { (ea+eb).max(ec) } - 76;
    let align = |m: u128, e: i32, sign: u32| -> i128 {
        if m == 0 { return 0; }
        let mag = if e >= base { m << (e-base) } else {
            let d = (base-e).min(127);
            (m >> d) | u128::from((m >> d) << d != m)
        } as i128;
        if sign & SIGN != 0 { -mag } else { mag }
    };
    let sum = align(ma*mb,ea+eb,p_sign) + align(mc,ec,c);
    if sum == 0 { return 0; }
    let sign = if sum < 0 { SIGN } else { 0 };
    let mag = sum.unsigned_abs();
    let top = 127 - mag.leading_zeros() as i32;
    let exponent = (base + top + 127).max(1);
    if exponent >= 255 { return sign|INF; }
    let shift = (top-23).max(-149-base);
    if shift >= 128 { return sign; }
    assert!(shift > 0);
    let tie = (mag >> shift) & 1;
    let rounded = (mag + (1 << (shift-1)) - 1 + tie) >> shift;
    // A carry can promote a subnormal to normal or a normal to infinity.
    sign | (((exponent as u32 - 1) << 23) + rounded as u32)
}

fn check(dst: &mut [f32], src: &[f32], alpha: f32, bias: f32) -> usize {
    let before = dst.to_vec();
    let mut rust = before.clone();
    native(&mut rust,src,alpha@BIAS@);
    pare(dst,src,alpha@BIAS@);
    let mut differences = 0;
    for i in 0..dst.len() {
        let term = if RELU { bias } else { before[i] };
        let bits = fma_bits(src[i].to_bits(), alpha.to_bits(), term.to_bits());
        // vmaxps with +0.0 as the second input returns +0.0 on NaNs and ties.
        let expected = if RELU && bits > INF { 0 } else { bits };
        assert_eq!(dst[i].to_bits(), expected, "n={} i={i} {:08x} * {:08x} + {:08x}",
                   dst.len(), src[i].to_bits(), alpha.to_bits(), term.to_bits());
        if rust[i].to_bits() != expected {
            // Rust permits other NaN payloads. Never relax the Pare comparison.
            assert!(rust[i].is_nan() && f32::from_bits(expected).is_nan());
            differences += 1;
        }
    }
    differences
}

fn differential() {
    assert!(is_x86_feature_detected!("fma"));
    let mut mxcsr = 0u32;
    unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &mut mxcsr, options(nostack)); }
    // Require round-to-nearest, exceptions masked and both DAZ and FTZ off.
    assert_eq!(mxcsr & 0xffc0, 0x1f80);
    let mut seed = 0xf32_231;
    let mut rand = || f32::from_bits(random(&mut seed));
    let mut cases = 0;
    let mut diffs = 0;
    let mut dst = [0.0; 308];
    let mut src = [0.0; 308];
    let edge = |i: usize| f32::from_bits(EDGE[i % EDGE.len()]);
    for n in 0..=300 {
        for offset in 0..8 {
            dst.fill_with(&mut rand);
            src.fill_with(&mut rand);
            let j = (5*offset+1)%8;
            diffs += check(&mut dst[offset..offset+n], &src[j..j+n], rand(), rand());
            cases += 1;
        }
        for k in 0..EDGE.len() {
            for i in 0..n {
                src[i] = edge(i+n);
                dst[i] = edge(i/EDGE.len()+n+k);
            }
            diffs += check(&mut dst[..n], &src[..n], edge(k), edge(n+k));
            cases += 1;
        }
    }
    // Every edge triple occurs in packed lanes and scalar cleanup. Include
    // (1+2^-23)^2 - (1+2^-22), which is zero if rounded after the multiply.
    for &a in &EDGE {
        for &b in &EDGE {
            for &c in &EDGE {
                let term = f32::from_bits(c);
                diffs += check(&mut [term; 129], &[f32::from_bits(a); 129],
                               f32::from_bits(b), term);
                cases += 1;
            }
        }
    }
    let protected = guarded(true, 255, |d,s,n| unsafe {
        diffs += check(std::slice::from_raw_parts_mut(d,n), std::slice::from_raw_parts(s,n),
                       1.25, -0.3);
    });
    println!("differential={cases} guarded={protected} native_nan_differences={diffs}");
}

fn benchmark(bytes: usize) {
    let n = bytes/8;
    let mut seed = 0xfaa0;
    let src: Vec<_> = (0..n).map(|_| (random(&mut seed) as i32 as f32)*4.0e-10).collect();
    let mut dst = vec![0.25; n];
    let alpha = black_box(0.83);
    let bias = black_box(-0.17);
    assert_eq!(check(&mut dst,&src,alpha,bias), 0);
    measure(bytes,n,3, |which,reps| {
        dst.fill(0.25);
        match which {
            0 => sample(reps, || native(black_box(&mut dst),black_box(&src),alpha@BIAS@)),
            1 => sample(reps, || pare(black_box(&mut dst),black_box(&src),alpha@BIAS@)),
            _ => sample(reps, || unfused(black_box(&mut dst),black_box(&src),alpha@BIAS@)),
        }
    });
}
"""


def rust(kind: str) -> str:
    if kind in (
        "dot_i16_i32",
        "dot_u8_i8_i32",
        "dot_u7_i8_vpmaddubsw",
        "dot_u7_i8_i32",
    ):
        a, b = ("i16", "i16") if kind == "dot_i16_i32" else ("u8", "i8")
        restricted = kind.startswith("dot_u7_")
        body = (
            DOT.replace("@A@", a)
            .replace("@B@", b)
            .replace("@MAX@", "127" if restricted else "A::MAX")
            .replace("@MASK@", "127" if restricted else "255")
            .replace(
                "@RANDOM@", "random(&mut seed) as A" + (" & 127" if restricted else "")
            )
            .replace(
                "@REQUIRE@",
                "assert!(a.iter().all(|&x| x <= 127));" if restricted else "",
            )
        )
    elif kind in ("fma_saxpy_f32", "fma_relu_f32"):
        relu = kind == "fma_relu_f32"
        body = (
            FMA.replace("@RELU@", str(relu).lower())
            .replace("@BIAS_ARG@", ", bias: f32" if relu else "")
            .replace("@BIAS@", ", bias" if relu else "")
            .replace("@ADD@", "bias" if relu else "dst[i]")
        )
    else:
        raise ValueError(kind)
    common = COMMON
    if kind.startswith(("dot_u7_", "dot_u8_")):
        common = harness("64, 576, 4096, 128 << 10, 4 << 20")
    return common + body.replace("@KIND@", kind)


class FloatAITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            cls.addClassCleanup(sys.path.pop, 0)
        import pare_fp_ai_rattle

        cls.fp = pare_fp_ai_rattle

    def test_integer_laws(self):
        self.fp.prove_int()

    def test_lowering(self):
        self.assertTrue(
            {"dot_i16_i32", "dot_u8_i8_i32", "fma_saxpy_f32"} <= set(self.fp.KINDS)
        )
        for kind in self.fp.KINDS:
            with self.subTest(kind=kind):
                ops = "\n".join(self.fp.instructions(kind))
                self.assertIn("generated::pare_" + kind, rust(kind))
                self.assertNotIn("@", rust(kind))
                if kind.startswith("dot_"):
                    self.assertGreaterEqual(ops.count("vpmaddwd"), 4)
                    self.assertIn("vpadd size32", ops)
                    if kind in (*self.fp.RESTRICTED, self.fp.U8):
                        self.assertIn("lea r8 (at rcx 32)", ops)
                    if kind in self.fp.RESTRICTED:
                        self.assertEqual(ops.count("vpmaddubsw"), 5)
                    else:
                        self.assertNotIn("vpmaddubsw", ops)
                    if kind == "dot_u8_i8_i32":
                        self.assertIn("vpmovzx", ops)
                        self.assertIn("vpmovsx", ops)
                else:
                    self.assertIn(
                        "roles132" if kind == self.fp.RELU else "vfmadd231ps", ops
                    )
                    self.assertIn("vfmadd231ss", ops)
                    if kind == "fma_relu_f32":
                        self.assertIn("greatest", ops)
        for generate in (self.fp.instructions, rust):
            with self.assertRaises(ValueError):
                generate("unknown")

    @unittest.skipUnless(
        os.environ.get("PARE_FP_AI_INTEGRATION") == "1"
        or os.environ.get("PARE_FP_AI_ARTIFACTS"),
        "set PARE_FP_AI_INTEGRATION=1 to rebuild or PARE_FP_AI_ARTIFACTS to check artifacts",
    )
    def test_certificates(self):
        from pare_cert_store import _extract_beyond_cert

        fp = self.fp
        rebuild = os.environ.get("PARE_FP_AI_INTEGRATION") == "1"
        if rebuild:
            fp.ROOT.mkdir(parents=True, exist_ok=True)
            root = Path(tempfile.mkdtemp(prefix="integration-", dir=fp.ROOT))
        else:
            root = Path(os.environ["PARE_FP_AI_ARTIFACTS"])
        for kind in fp.KINDS:
            with self.subTest(kind=kind):
                out = root / kind
                if rebuild:
                    fp.synthesize(kind, fp.shared.UPSTREAM, out)
                meta = json.loads((out / "verification.json").read_text())
                symbol = "pare_" + kind
                self.assertEqual(meta["symbol"], symbol)
                self.assertEqual(meta["rattle"], fp.proof.REV)
                self.assertEqual(meta["axioms"], [])
                for digest in (
                    "symbol_sha256",
                    "bridge_statement",
                    "antt_sha256",
                    "antt_core_sha256",
                ):
                    self.assertRegex(meta[digest], r"^[0-9a-f]{64}$")
                expected = {name for name, *_ in fp.mutations(kind)} | {"elf"}
                self.assertEqual(set(meta["negative"]), expected)
                for name in expected:
                    for checker in ("antt", "antt-core"):
                        self.assertEqual(meta["negative"][name][checker], "rejected")
                self.assertEqual(meta["bench"][0], {"cpu": "8"})
                self.assertEqual(meta["bench"][1]["guarded"], "1204")
                self.assertEqual(
                    [int(row["bytes"]) for row in meta["bench"][2:]],
                    ([64, 576] if kind in (fp.U8, *fp.RESTRICTED) else [])
                    + [4096, 128 << 10, 4 << 20],
                )
                if kind in fp.DOTS:
                    self.assertEqual(meta["integer_laws"], fp.prove_int())
                    self.assertEqual(
                        (out / "src/FloatAI.antt").read_bytes(),
                        (fp.proof.ROOT / "proof/synthesis/FloatAI.antt").read_bytes(),
                    )
                if kind in fp.RESTRICTED:
                    self.assertIn("a[i] <= 127", meta["precondition"])
                self.assertEqual(
                    (out / "src/Code.antt").read_text(),
                    fp.code_module(fp.instructions(kind)),
                )
                self.assertEqual(
                    (out / "src/Proof.antt").read_text(),
                    fp.dot_proof(kind) if kind in fp.DOTS else fp.fp_proof(kind),
                )
                for file, digest in meta["source_sha256"].items():
                    self.assertEqual(
                        hashlib.sha256((out / "src" / file).read_bytes()).hexdigest(),
                        digest,
                    )
                for file, key in [
                    ("bench", "elf_sha256"),
                    ("cache/Rattle.Proof.oantt", "proof_oantt_sha256"),
                    ("cache/Rattle.Bridge.oantt", "bridge_oantt_sha256"),
                ]:
                    self.assertEqual(
                        hashlib.sha256((out / file).read_bytes()).hexdigest(), meta[key]
                    )
                cert = _extract_beyond_cert(
                    "fp_ai:" + kind, "fp_ai", fp.ABI[kind], out, symbol
                )
                self.assertIsNotNone(cert)
                code = bytes.fromhex(cert["bytes_hex"])
                self.assertEqual(code, (out / "code.bin").read_bytes())
                self.assertGreater(len(code), 0)
                self.assertEqual(len(code), meta["size"])
                self.assertEqual(
                    hashlib.sha256(code).hexdigest(), meta["symbol_sha256"]
                )
                self.assertEqual(cert["bridge_sha256"], meta["bridge_statement"])


if __name__ == "__main__":
    if "--rattle" in sys.argv:
        import pare_fp_ai_rattle as fp
        import pare_ood_rattle as ood

        upstream, root, kinds = ood.arguments((fp.U8, *fp.RESTRICTED))
        for kind in kinds:
            fp.synthesize(kind, upstream, root / kind)
    else:
        unittest.main()
