#!/usr/bin/env python3
"""Strict live wrapper tests on Linux x86-64 with VPCLMUL, AVX2 and ADX."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pare_cargo_wrap import ROOT, build_wrapper
from pare_x86_math_synth import proof, synth
from test_pare_math_ir_rewrite import RUST_KERNELS_NATIVE, RUST_KERNELS_PCLMUL64, RUST_DRIVER_MAIN

# Keep the original scalar references in a separate caller outside discovery.
ORACLE = re.sub(r"    fn krn_.*;\n", "", RUST_DRIVER_MAIN)
ORACLE = "use kernels::*; use fallback::*;\n" + ORACLE

# One function of each family, with independent checks at run time.
MIXED = RUST_KERNELS_PCLMUL64 + r"""
use std::hint::black_box as bb;
#[no_mangle] #[inline(never)]
pub fn first(bytes:&[u8], ch:u8) -> usize {
    bytes.iter().position(|&b| b == ch).unwrap_or(bytes.len())
}
#[no_mangle] #[inline(never)]
pub fn mac(a:&mut[u64], b:&[u64], c:u64, mut carry:u64) -> u64 {
    for (x,y) in a.iter_mut().zip(b) {
        let s = *x as u128 + (*y as u128)*(c as u128) + carry as u128;
        *x = s as u64;
        carry = (s>>64) as u64;
    }
    carry
}
fn main() {
    let data = bb(b"123456789".repeat(256));
    assert_eq!(first(bb(&data), bb(b'x')), data.len());
    let mut a = [5;64];
    assert_eq!(mac(bb(&mut a), bb(&[3;64]), bb(7), 0), 0);
    assert_eq!(a, [26;64]);
    let crc = unsafe { krn_crc32_ieee_p64(0, bb(data.as_ptr()), bb(data.len())) };
    println!("{crc}");
}
"""
FLAGS = ["--edition=2021", "-Copt-level=3", "-Ctarget-cpu=native", "-Ccodegen-units=1"]
CASES = {
    "crc_ieee": "crc32_ieee",
    "crc_c": "crc32c",
    "crc_bzip2": "crc32_bzip2",
    "crc_custom": "crc32_custom_poly",
    "crc_bit": "crc32_bit_random",
    "crc_slice4": "crc32_slice4",
    "crc_pages": "crc32_ieee",
    "sub_borrow_u64": "sub_borrow_u64",
    "sub_borrow_alias": "sub_borrow_u64_raw",
    "mul_acc_u32": "mul_acc_u32_raw",
    "add_carry_u32": "add_carry_u32_raw",
    "dot_i16": "dot_i16_i32",
    "dot_u8_i8": "dot_u8_i8_i32",
    "dot_variants": "dot_i8_i8_i32",
    "crc_p64": "crc32_ieee_p64",
}


def read(path, suffix):
    return json.loads(Path(str(path) + suffix).read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def run(cmd, env, *, cwd=None, fail=False):
    p = sp.run(cmd, env=env, cwd=cwd, text=True, capture_output=True)
    if bool(p.returncode) != fail:
        raise AssertionError(f"{cmd}: {p.returncode}\n{p.stderr[-6000:]}")
    return p.stderr if fail else p.stdout


class Driver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wrapper = build_wrapper()
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "target")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.cache = Path(os.getenv("PARE_CACHE", cls.root / "cache")).resolve()
        cls.matrix = {}

    @classmethod
    def env(cls, auto=True, **extra):
        e = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("PARE_", "RUSTFLAGS", "RUSTC_WRAPPER", "CARGO_ENCODED_RUSTFLAGS"))
        }
        if auto:
            e.update(PARE_AUTO="1")
        else:
            e.update(PARE_MATHSYNTH="1", PARE_BCE="0", PARE_SIMD="0")
        e.update(PARE_CACHE=str(cls.cache), PARE_STRICT="1", PARE_PYTHON=sys.executable)
        e.update(extra)
        return e

    def audit(self, exe):
        lock = read(exe, ".pare-lock.json")
        raw = exe.read_bytes()
        self.assertEqual(lock["binary_sha256"], digest(raw))
        names = sp.check_output(["nm", "--defined-only", exe], text=True)
        symbols = {line.split()[-1] for line in names.splitlines() if "__pare_ms_" in line}
        leaves = lock["leaves"]
        self.assertEqual(symbols, {k for k in leaves if "mathsynth" in leaves[k]})
        for symbol in symbols:
            leaf = leaves[symbol]
            info = leaf["mathsynth"]
            self.assertEqual(info["symbol"], symbol)
            self.assertEqual(info["antt"]["axioms"], "none")
            self.assertTrue(info["antt"]["statements"])
            self.assertEqual(info["machine"], {"bitwuzla": "unsat", "z3": "unsat"})
            self.assertEqual(leaf["address"] % 32, 0)
            off = leaf["offset"]
            self.assertEqual(digest(raw[off : off + leaf["size"]]), info["sha256"])
            self.assertEqual(leaf["sha256"], info["sha256"])
        return leaves

    def libraries(self, auto):
        if auto in self.matrix:
            return self.matrix[auto]
        work = self.root / ("auto" if auto else "math")
        work.mkdir()
        env = self.env(auto, PARE_CRATES="kernels,fallback")
        sites = {}
        deps = []
        for name, src, flags in [
            ("kernels", RUST_KERNELS_NATIVE, []),
            ("fallback", RUST_KERNELS_PCLMUL64, ["-Ctarget-feature=-vpclmulqdq"]),
        ]:
            path = work / (name + ".rs")
            path.write_text(src)
            run(
                [
                    self.wrapper,
                    "rustc",
                    *FLAGS,
                    *flags,
                    "--crate-type=rlib",
                    "--crate-name",
                    name,
                    path,
                    "--out-dir",
                    work,
                ],
                env,
            )
            lib = work / f"lib{name}.rlib"
            deps.extend(["--extern", f"{name}={lib}"])
            (mod,) = read(work / name, ".pare-ir.json")["modules"]
            self.assertIsNone(mod["fallback_reason"])
            self.assertEqual(
                mod["mathsynth_sha256"],
                digest(Path(mod["ir"]).with_suffix(".pare-ms.ll").read_bytes()),
            )
            embedded = sp.check_output(["ar", "p", lib, "pare_mathsynth_embedded.o"])
            self.assertEqual(digest(embedded), mod["mathsynth_object_sha256"])
            self.assertEqual(
                digest(sp.check_output(["ar", "p", lib, mod["member"]])), mod["object_sha256"]
            )
            self.assertEqual(
                {s["symbol"] for s in mod["mathsynth_sites"]},
                {k["symbol"] for k in mod["mathsynth_kernels"]},
            )
            sites.update({s["function"]: s for s in mod["mathsynth_sites"]})
        oracle = work / "oracle.rs"
        oracle.write_text(ORACLE)
        exe = work / "oracle"
        run([self.wrapper, "rustc", *FLAGS, oracle, *deps, "--out-dir", work], env)
        leaves = self.audit(exe)
        self.matrix[auto] = exe, sites, leaves
        return self.matrix[auto]

    def mixed(self, *flags, **settings):
        import zlib

        work = self.root / self._testMethodName
        work.mkdir()
        src = work / "mixed.rs"
        src.write_text(MIXED)
        env = self.env(PARE_CRATES="mixed", **settings)
        run([self.wrapper, "rustc", *FLAGS, *flags, src, "--out-dir", work], env)
        exe = work / "mixed"
        self.assertEqual(int(sp.check_output([exe])), zlib.crc32(b"123456789" * 256))
        return read(exe, ".pare-ir.json"), self.audit(exe)

    def composition(self, mode):
        report, leaves = self.mixed(*([] if mode == "off" else ["-Clto=" + mode]))
        self.assertEqual(report["lto_mode"], mode)
        (mod,) = [m for m in report["modules"] if m.get("mathsynth_sites")]
        self.assertEqual(mod["cegis_vec_sha256"], mod["loopsynth_input_sha256"])
        self.assertEqual(mod["loopsynth_sha256"], mod["mathsynth_input_sha256"])
        for name in ("mathsynth", "cegis_vec", "loopsynth"):
            self.assertTrue(any(name in v for v in leaves.values()), name)

    def test_composition(self):
        self.composition("off")

    def test_thin(self):
        self.composition("thin")

    def test_fat(self):
        self.composition("fat")

    def test_disable_math_only(self):
        report, leaves = self.mixed(PARE_MATHSYNTH="0")
        self.assertTrue(all("mathsynth_sites" not in m for m in report["modules"]))
        self.assertTrue(all("mathsynth" not in v for v in leaves.values()))
        for name in ("cegis_vec", "loopsynth"):
            self.assertTrue(any(name in v for v in leaves.values()))

    def test_disable_other_passes(self):
        report, leaves = self.mixed(PARE_CEGIS_VEC="0", PARE_LOOPSYNTH="0", PARE_SIMD="0")
        self.assertTrue(any(m["mathsynth_sites"] for m in report["modules"]))
        self.assertTrue(leaves and all("mathsynth" in v for v in leaves.values()))

    def test_no_pclmul(self):
        report, leaves = self.mixed("-Ctarget-feature=-pclmulqdq")
        self.assertTrue(all(not m.get("mathsynth_sites") for m in report["modules"]))
        self.assertFalse(any("mathsynth" in v for v in leaves.values()))

    def test_interleaved_dot_and_per_iteration_noalias(self):
        work = self.root / "overlap"
        work.mkdir()
        src = work / "overlap.rs"
        src.write_text(r"""
#[inline(always)]
fn limb(x: &mut u32, y: &u32, m: u32, cin: u32) -> u32 {
    let v = (*x as u64) + (*y as u64) * m as u64 + cin as u64;
    *x = v as u32;
    (v >> 32) as u32
}
#[no_mangle] #[inline(never)]
pub unsafe extern "C" fn chain(dst:*mut u32, src:*const u32, m:u32, n:usize, mut c:u32) -> u32 {
    for i in 0..n {
        c = limb(&mut *dst.add(i), &*src.add(i), m, c);
    }
    c
}
#[no_mangle] #[inline(never)]
pub unsafe extern "C" fn channel(a:*const [u8;2], b:*const [i8;2], n:usize) -> i32 {
    let mut sum = 0i32;
    for (x,y) in std::slice::from_raw_parts(a,n).iter().zip(std::slice::from_raw_parts(b,n)) {
        sum = sum.wrapping_add(x[0] as i32 * y[0] as i32);
    }
    sum
}
#[no_mangle] #[inline(never)]
pub unsafe extern "C" fn spaced(a:*const i16, b:*const i16, n:usize) -> i32 {
    let (mut sum, mut j) = (0i32, 0);
    for _ in 0..n {
        sum = sum.wrapping_add(*a.add(j) as i32 * *b.add(j) as i32);
        j += 2;
    }
    sum
}
fn main() {
    use std::hint::black_box as bb;
    let mut data = [1u32; 17];
    let p = bb(data.as_mut_ptr());
    unsafe {
        assert_eq!(chain(p.add(1), p, bb(2), 16, 0), 0);
        for (i, &v) in data.iter().enumerate() {
            assert_eq!(v, (1u32 << (i+1)) - 1);
        }
        assert_eq!(channel(bb([[3, 0]; 64].as_ptr()), bb([[5, 0]; 64].as_ptr()), bb(64)), 64*15);
        let samples = [[7i16, 0]; 64];
        let a = bb(samples.as_ptr().cast());
        assert_eq!(spaced(a, a, bb(64)), 64*49);
    }
}
""")
        args = [self.wrapper, "rustc", *FLAGS, "-Copt-level=s", src, "--out-dir", work]
        run(args, self.env(False, PARE_CRATES="overlap"))
        exe = work / "overlap"
        sp.run([exe], check=True)
        sites = [s for m in read(exe, ".pare-ir.json")["modules"] for s in m.get("mathsynth_sites", [])]
        by_name = {s["function"]: s for s in sites}
        self.assertNotIn("channel", by_name)
        self.assertNotIn("spaced", by_name)
        self.assertFalse(by_name["chain"]["noalias_parameters"])
        self.assertIn(by_name["chain"]["symbol"], self.audit(exe))

    def test_no_hit_object_identity(self):
        work = self.root / "nohit"
        work.mkdir()
        src = work / "plain.rs"
        src.write_text(RUST_KERNELS_PCLMUL64)
        args = [
            "rustc",
            *FLAGS,
            "-Ctarget-feature=-pclmulqdq",
            "--crate-type=rlib",
            "--crate-name",
            "plain",
            src,
            "--out-dir",
            work,
        ]
        env = self.env()
        run(args, env)
        lib = work / "libplain.rlib"
        before = sp.check_output(["ar", "t", lib], text=True).splitlines()
        (member,) = [name for name in before if name.endswith(".rcgu.o")]
        raw = sp.check_output(["ar", "p", lib, member])
        run([self.wrapper, *args], env)
        self.assertEqual(sp.check_output(["ar", "p", lib, member]), raw)
        self.assertEqual(sp.check_output(["ar", "t", lib], text=True).splitlines(), before)
        (mod,) = read(work / "plain", ".pare-ir.json")["modules"]
        self.assertEqual(mod["compile_ns"], 0)
        self.assertNotIn("object_sha256", mod)
        self.assertEqual(mod["mathsynth_sites"], [])

    def test_cargo_transitive(self):
        import zlib

        work = self.root / "cargo"
        for name, dep, src in [
            ("inner", "", RUST_KERNELS_PCLMUL64),
            ("middle", 'inner={path="../inner"}', "pub use inner::krn_crc32_ieee_p64 as crc;"),
            (
                "outer",
                'middle={path="../middle"}',
                """
fn main(){
    let b = std::hint::black_box(b"123456789".repeat(1024));
    println!("{}", unsafe { middle::crc(0,b.as_ptr(),b.len()) });
}
""",
            ),
        ]:
            folder = work / name
            (folder / "src").mkdir(parents=True)
            (folder / "Cargo.toml").write_text(
                f'[package]\nname="{name}"\nversion="0.1.0"\nedition="2021"\n[dependencies]\n{dep}\n'
            )
            (folder / "src" / ("main.rs" if name == "outer" else "lib.rs")).write_text(src)
        env = self.env(
            RUSTC_WRAPPER=str(self.wrapper),
            CARGO_TARGET_DIR=str(work / "target"),
            RUSTFLAGS="-Ctarget-cpu=native",
        )
        run(["cargo", "build", "--release", "--offline"], env, cwd=work / "outer")
        exe = work / "target/release/outer"
        self.assertEqual(int(sp.check_output([exe])), zlib.crc32(b"123456789" * 1024))
        (lock,) = (work / "target").rglob("outer.pare-lock.json")
        linked = Path(str(lock).removesuffix(".pare-lock.json"))
        self.assertEqual(exe.read_bytes(), linked.read_bytes())
        self.assertTrue(any("mathsynth" in v for v in self.audit(linked).values()))

    def test_bad_flag(self):
        src = self.root / "invalid.rs"
        src.write_text("fn main() {}")
        err = run(
            [self.wrapper, "rustc", src, "--out-dir", self.root],
            self.env(PARE_MATHSYNTH="maybe"),
            fail=True,
        )
        self.assertIn("PARE_MATHSYNTH must be 0 or 1", err)

    def test_native_opt_out(self):
        work = self.root / "opt_out"
        work.mkdir()
        src = work / "disabled.rs"
        src.write_text(MIXED)
        run([self.wrapper, "rustc", *FLAGS, src, "--out-dir", work], self.env(PARE_ENABLE="0"))
        sp.run([work / "disabled"], check=True, capture_output=True)
        self.assertFalse(list(work.glob("*.pare-*.json")))

    def test_cgu_without_explicit_partition(self):
        work = self.root / "default_partition"
        work.mkdir()
        src = work / "plain.rs"
        src.write_text(RUST_KERNELS_PCLMUL64)
        args = [
            "rustc",
            "--crate-type=rlib",
            "-O",
            "-Ctarget-cpu=native",
            "-Ctarget-feature=-pclmulqdq",
            src,
            "--out-dir",
            work,
        ]
        lib = work / "libplain.rlib"
        run(args, self.env())
        before = lib.read_bytes()
        run([self.wrapper, *args], self.env())
        self.assertEqual(lib.read_bytes(), before)
        self.assertTrue(
            all(not m["compile_ns"] for m in read(work / "plain", ".pare-ir.json")["modules"])
        )

    def test_cold_certification_checks_submitted_fold_bytes(self):
        for width in (64, 128):
            spec = proof.Crc32Spec(0xEDB88320, True, width)
            good = proof.synth(spec)
            value = good.metadata["constants"][f"rk{8 * width}_lo"]
            asm = good.asm_source.replace(f"0x{value:016x}", f"0x{value ^ 1:016x}", 1)
            bad = synth._mk_kernel(good.family, good.symbol, good.required_features, 4, width,
                                   asm, good.hot_loop_asm, good.metadata)
            cache = self.root / f"bad-fold-{width}"
            with self.subTest(width=width), patch.dict(os.environ, PARE_CACHE=str(cache)), patch.object(
                proof, "synth", return_value=bad
            ):
                with self.assertRaisesRegex(ValueError, "bitwuzla_status='sat', z3_status='sat'"):
                    proof.certify(spec)
                self.assertFalse(list((cache / "math_synth").glob("*.json")))

    def test_proof_worker_discards_crashed_output(self):
        kernel = proof.synth("adx_sub_borrow_u64")
        crash = sp.CompletedProcess([], -signal.SIGSEGV, stdout=b"partial")
        good = sp.CompletedProcess([], 0, stdout=kernel.code_sha256.encode())
        with patch.object(proof.subprocess, "run", side_effect=[crash, good]) as worker:
            self.assertTrue(proof._isolated_check(kernel))
            self.assertEqual(worker.call_count, 2)

    def test_proof_worker_never_caches_partial_evidence(self):
        cache = self.root / "broken"
        spec = proof.WideMathSpec("adx_sub_borrow_u64")
        kernel = proof.synth(spec)
        crash = sp.CompletedProcess(
            [], -signal.SIGSEGV, stdout=kernel.code_sha256.encode(), stderr=b"interrupted"
        )
        with patch.dict(os.environ, PARE_CACHE=str(cache)), patch.object(
            proof, "replay_antt"
        ), patch.object(proof.subprocess, "run", side_effect=[crash, crash]):
            with self.assertRaisesRegex(ValueError, "interrupted"):
                proof.certify(spec)
        self.assertFalse(list(cache.rglob("*.json")))

    def test_proof_worker_rejects_wrong_digest(self):
        kernel = proof.synth("adx_add_carry_u32")
        wrong = sp.CompletedProcess([], 0, stdout=b"unrelated")
        with patch.object(proof.subprocess, "run", return_value=wrong):
            with self.assertRaisesRegex(ValueError, "different kernel"):
                proof._isolated_check(kernel)

    def test_corrupt_cache_rejected(self):
        work = self.root / "badcache"
        cache = work / "math_synth"
        cache.mkdir(parents=True)
        _, _, leaves = self.libraries(False)
        for leaf in leaves.values():
            if "mathsynth" in leaf:
                info = leaf["mathsynth"]
                (cache / f'{info["sha256"]}-{info["verifier_sha256"]}.json').write_text("{}")
        src = work / "bad.rs"
        src.write_text(MIXED)
        err = run(
            [self.wrapper, "rustc", *FLAGS, src, "--out-dir", work],
            self.env(False, PARE_CACHE=str(work)),
            fail=True,
        )
        self.assertIn("invalid MathSynth proof cache", err)
        self.assertFalse((work / "bad.pare-lock.json").exists())

    def test_corrupt_link_rejected(self):
        work = self.root / "tamper"
        work.mkdir()
        _, _, leaves = self.libraries(False)
        sym = next(k for k in leaves if k.startswith("__pare_ms_"))
        src = work / "fake.rs"
        src.write_text(
            f'std::arch::global_asm!(".hidden {sym}");'
            f'#[export_name="{sym}"] #[inline(never)] pub fn f(x:u64)->u64{{x+1}}'
            'fn main(){println!("{}", f(std::hint::black_box(5)));}'
        )
        err = run([self.wrapper, "rustc", src, "--out-dir", work], self.env(), fail=True)
        self.assertIn("unexpected linked math kernel bytes", err)
        self.assertFalse((work / "fake").exists())
        self.assertFalse((work / "fake.pare-lock.json").exists())


def runtime(auto, mode, function):
    def test(self):
        exe, sites, leaves = self.libraries(auto)
        site = sites["krn_" + function]
        self.assertTrue(site["proofs"])
        self.assertIn(site["symbol"], leaves)
        if mode.startswith("crc"):
            self.assertEqual(site["width"], 64 if mode == "crc_p64" else 128)
        sp.run([exe, mode], check=True)

    return test


for auto in (False, True):
    for mode, function in CASES.items():
        setattr(Driver, f"test_{'auto' if auto else 'math'}_{mode}", runtime(auto, mode, function))


if __name__ == "__main__":
    unittest.main(verbosity=2)
