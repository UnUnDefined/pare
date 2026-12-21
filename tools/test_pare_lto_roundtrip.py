"""Post-LTO, target selection and ELF regression checks for the IR wrapper.

Set PARE_TRAIN_TARGETS to the Train-50 train_targets directory to run the
CPU-0 benchmark. For full ELF parity use the pinned nightly's llvm-tools-preview
component, or its matching llc in pare-tools/ beside pare-llvm.
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import pare_llvm_driver as driver
from pare_cargo_wrap import build_wrapper
from pare_wrap_gen import ROOT, digest

LLVM = ROOT / "target/release/pare-llvm"
LIB = """
#[inline(never)]
pub fn search(s: &[u8], delim: u8) -> usize {
    s.iter().position(|&b| b == delim).unwrap_or(s.len())
}

#[inline(never)]
pub fn prefix(s: &mut [u8]) {
    for i in 1..s.len() {
        s[i] = s[i].wrapping_add(s[i-1]);
    }
}

#[inline(never)]
pub fn inc(dst: &mut [u32], n: usize) {
    for i in 0..n { dst[i] = dst[i].wrapping_add(1); }
}
"""
MAIN = """
fn main() {
    use std::hint::black_box;
    let mut sum = 0usize;
    for n in [0, 1, 31, 32, 127, 128, 129, 511, 1024, 4097] {
        let mut words = vec![u32::MAX; n];
        scan_dep::inc(black_box(&mut words), black_box(n));
        assert!(words.iter().all(|&x| x == 0));
        let mut data = vec![1u8; n];
        scan_dep::prefix(black_box(&mut data));
        for (i, &x) in data.iter().enumerate() {
            assert_eq!(x, (i + 1) as u8);
        }
        for needle in [0, 1, 63, 129, 250] {
            let found = scan_dep::search(black_box(&data), black_box(needle));
            assert_eq!(found, data.iter().position(|&x| x == needle).unwrap_or(n));
            sum += found;
        }
    }
    println!("{sum}");
}
"""


def project(root):
    (root / "src").mkdir(parents=True)
    (root / "dep/src").mkdir(parents=True)
    (root / "Cargo.toml").write_text("""
[workspace]
[package]
name = "test_link"
version = "0.1.0"
edition = "2021"
[dependencies]
scan-dep = { path = "dep" }
""")
    (root / "dep/Cargo.toml").write_text("""
[package]
name = "scan-dep"
version = "0.1.0"
edition = "2021"
""")
    (root / "dep/src/lib.rs").write_text(LIB)
    (root / "src/main.rs").write_text(MAIN)


def environment(target, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_") and
           k not in ("RUSTC_WORKSPACE_WRAPPER", "CARGO_ENCODED_RUSTFLAGS")}
    env.update(PARE_ENABLE="1", PARE_MODE="ir", PARE_PYTHON=sys.executable, PARE_STRICT="1",
               PARE_STRICT_LTO="1", RUSTC_WRAPPER=str(LLVM.with_name("pare-rustc")),
               CARGO_TARGET_DIR=str(target), RUSTFLAGS="-Ctarget-cpu=native")
    env.update(extra)
    return env


def build(root, target, **extra):
    subprocess.run(["cargo", "build", "--release", "--offline", "--quiet"], cwd=root,
                   env=environment(target, **extra), check=True)
    return subprocess.check_output([target / "release/test_link"])


class RoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_wrapper()

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT / "target")))

    def assemble(self, text, *options):
        ir, obj = self.root / "probe.ll", self.root / "probe.o"
        ir.write_text('target triple = "x86_64-unknown-linux-gnu"\n' + text)
        subprocess.run([LLVM, "compile-ll", ir, *options, "--verify", "-o", obj], check=True)
        return subprocess.check_output(["objdump", "-d", obj], text=True)

    def test_function_and_data_sections(self):
        rs = """
#[no_mangle] pub static mut COUNTER: u64 = 2;
#[no_mangle] pub static TABLE: [u8; 5] = [1,2,3,4,5];
#[no_mangle] pub fn add(x:u64)->u64 { x.wrapping_add(3) }
#[no_mangle] pub fn sub(x:u64)->u64 { x.wrapping_sub(3) }
#[no_mangle] #[link_section=".text.custom"] pub fn custom() -> i32 {7}
"""
        subprocess.run(["rustc", "--crate-type=lib", "--edition=2021", "--crate-name=probe",
                        "-Copt-level=3", "-Ccodegen-units=1", "-Cllvm-args=-preserve-ll-uselistorder",
                        "--emit=llvm-ir,obj", "-"],
                       cwd=self.root, input=rs, text=True, check=True)
        obj = self.root / "new.o"
        subprocess.run([LLVM, "compile-ll", self.root / "probe.ll", "-o", obj], check=True)

        def sections(path):
            text = subprocess.check_output(["readelf", "-SW", path], text=True)
            return re.findall(r"\]\s+(\.[^ ]+)\s", text)

        original = sections(self.root / "probe.o")
        self.assertCountEqual(sections(obj), original)
        self.assertEqual(obj.read_bytes(), (self.root / "probe.o").read_bytes())
        # Also exercise the C ABI on installations with only a local llc.
        copy = self.root / "pare-llvm"
        shutil.copy2(LLVM, copy)
        subprocess.run([copy, "compile-ll", self.root / "probe.ll", "-o", obj], check=True)
        self.assertCountEqual(sections(obj), original)
        self.assertTrue({".text.add", ".text.sub", ".text.custom", ".data.COUNTER",
                         ".rodata.TABLE"} <= set(original))

    def test_target_attributes_and_overrides(self):
        vector = """
define void @double(ptr %p, ptr %q) ATTR {
  %x = load <8 x i32>, ptr %p, align 1
  %y = add <8 x i32> %x, %x
  store <8 x i32> %y, ptr %q, align 1
  ret void
}
"""
        baseline = vector.replace("ATTR", '"target-cpu"="x86-64"')
        fast = vector.replace("ATTR", '"target-cpu"="x86-64" "target-features"="+avx2"')
        for ir, args in [(baseline, []), (vector.replace("ATTR", ""), []),
                         (fast, ["--cpu", "generic"]), (fast, ["--cpu", "x86-64"]),
                         (baseline, ["--cpu", "native", "--features", "-avx2,-avx"])]:
            with self.subTest(args=args):
                asm = self.assemble(ir, *args)
                self.assertIn("paddd", asm)
                self.assertNotRegex(asm, r"[%][yz]mm|\bvpaddd\b")
        for ir, args in [(fast, []), (baseline, ["--cpu", "x86-64-v3"]),
                         (baseline, ["--cpu", "haswell"]), (baseline, ["--features", "+avx2"])]:
            with self.subTest(args=args):
                self.assertRegex(self.assemble(ir, *args), r"\bvpaddd\b.*%ymm")
        mixed = self.assemble(fast + baseline.replace("@double", "@portable"))
        self.assertIn("%ymm", mixed.split("<portable>:")[0])
        self.assertNotIn("%ymm", mixed.split("<portable>:")[1])

    def test_portable_no_injection(self):
        project(self.root)
        for arch in ["-Ctarget-cpu=x86-64", "-Ctarget-cpu=native -Ctarget-feature=-avx2"]:
            target = self.root / arch.split("=")[-1]
            self.assertEqual(build(self.root, target, RUSTFLAGS=arch, PARE_BCE="0"), b"3675\n")
            reports = [json.loads(p.read_bytes()) for p in target.rglob("*.pare-ir.json")]
            self.assertTrue(any("scan_dep" in m["member"] for r in reports for m in r["modules"]))
            for report in reports:
                for rec in report["modules"]:
                    self.assertIn("simd_skipped", rec)
                    self.assertFalse(rec["sites"])
                    self.assertNotIn("object_sha256", rec)
            self.assertFalse(list(target.rglob("libpare_certs.a")))
            self.assertEqual(self.audit(target), {})

    def test_feature_flags(self):
        flags = driver.codegen_flags(["-O", "--codegen=target_cpu=x86-64-v3",
                                      "-C", "target-feature=-popcnt", "-Ctarget-feature=-bmi1"])
        features = driver.target_features("rustc", ["-C" + v for v in flags])
        self.assertIn("avx2", features)
        self.assertFalse({"bmi1", "popcnt"} & features)

    def test_lto_modes_and_external_linker(self):
        self.assertEqual(driver.lto_options(["lto", "linker_plugin_lto=no"]), ("fat", False, False))
        self.assertEqual(driver.lto_options(["lto=thin", "embed-bitcode=yes"]), ("thin", False, True))
        self.assertEqual(driver.lto_options(["lto=thin", "lto=off", "embed_bitcode=no",
                                             "linker-plugin-lto"]), ("off", True, False))
        with mock.patch.dict(os.environ, PARE_STRICT_LTO="1"), mock.patch.object(driver, "compile_rustc") as run:
            args = ["--crate-type=rlib", "-Clinker-plugin-lto", "--crate-name=dep"]
            driver.run_rustc("rustc", args)
            run.assert_called_once_with("rustc", *args)
            with self.assertRaisesRegex(SystemExit, "external linker-plugin-lto"):
                driver.run_rustc("rustc", ["--test", "-Clinker-plugin-lto", "--crate-name=app"])

    def test_thin_default_skips_large_runtime(self):
        ctx = dict(lto_mode="thin", out=str(self.root / "app"), previous={},
                   report=str(self.root / "report.json"), simd=False)
        members = []
        for crate in ("core", "std", "gimli", "dep"):
            ident = f"{crate}-abc.{crate}.def-cgu.0.rcgu.o"
            member = f"app.{ident}.rcgu.o"
            members.append(member)
            (self.root / member).with_suffix(".ll").write_text(f"; ModuleID = '{ident}'\n")
        with mock.patch.dict(os.environ, {"PARE_BCE": "0", "PARE_STRICT": "1"}, clear=True):
            for selection, expected in [(None, {"core", "dep"}), ("core,std", {"core", "std"})]:
                if selection:
                    os.environ["PARE_CRATES"] = selection
                _, records = driver.replacements(ctx, members, self.root)
                self.assertEqual({r["crate"] for r in records if r["ir"]}, expected)
            with self.assertRaisesRegex(RuntimeError, "ambiguous"):
                driver.replacements(ctx, [members[0], members[0]], self.root)

    def test_exact_fresh_module(self):
        out = self.root / "app-hash"
        for ident in ("app.abc-cgu.0", "scan_dep-abc123.scan_dep.def456-cgu.03.rcgu.o"):
            member = f"{out.name}.{ident}.rcgu.o"
            ir = (self.root / member).with_suffix(".ll")
            ir.write_text(f"; ModuleID = '{ident}'\n")
            self.assertEqual(driver.module_ir(out, member, False, {}), ir)
            previous = {ir.name: driver.stamp(ir)}
            with self.assertRaisesRegex(ValueError, "missing"):
                driver.module_ir(out, member, False, previous)
            ir.write_text("; ModuleID = 'other'\n")
            with self.assertRaisesRegex(ValueError, "mismatched"):
                driver.module_ir(out, member, False, previous)
            short = self.root / (out.name + ".ll")
            short.write_text(f"; ModuleID = '{ident}'\n")
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                driver.module_ir(out, member, True, {})
            self.assertEqual(driver.module_ir(out, member, True, {ir.name: driver.stamp(ir)}), short)
            with self.assertRaises(ValueError):
                driver.module_ir(out, "../" + member, False, {})

    def audit(self, target):
        lock, = target.rglob("*.pare-lock.json")
        proof = json.loads(lock.read_bytes())
        binary = target / "release/test_link"
        self.assertEqual(proof["binary_sha256"], digest(binary.read_bytes()))
        self.assertEqual(proof["leaves"], driver.archive.audit(binary, driver.archive.checked()))
        return proof["leaves"]

    def check_lto(self, mode, **settings):
        project(self.root)
        target = self.root / mode
        native = build(self.root, self.root / "native", PARE_ENABLE="0", CARGO_PROFILE_RELEASE_LTO=mode)
        self.assertEqual(build(self.root, target, CARGO_PROFILE_RELEASE_LTO=mode, **settings), native)
        report, = target.rglob("*.pare-ir.json")
        data = json.loads(report.read_bytes())
        self.assertEqual(data["lto_mode"], mode)
        modules = data["modules"]
        self.assertTrue(list(target.rglob("libpare_certs.a")))
        leaves = self.audit(target)
        self.assertIn("bytes:find_first_delim1", leaves)
        for rec in modules:
            self.assertFalse(rec.get("fallback_reason") or rec.get("bce_fallback_reason"), rec["member"])
            if rec["ir"]:
                self.assertGreater(rec["scan_ns"], 0)
                if rec["sites_count"] or rec.get("bce_sites_count"):
                    self.assertIn("object_sha256", rec)
        self.assertTrue(any(r["sites_count"] for r in modules))
        print(f"{mode} {settings} SIMD {sum(r['sites_count'] for r in modules)}, "
              f"BCE {sum(r.get('bce_sites_count', 0) for r in modules)}, leaves {len(leaves)}", flush=True)
        return modules

    def test_thin_test_harness(self):
        source = self.root / "harness.rs"
        source.write_text(LIB + """
#[test]
fn check() {
    let bytes = std::hint::black_box([42u8; 384]);
    assert_eq!(search(&bytes, std::hint::black_box(7)), 384);
}
""")
        exe = self.root / "harness"
        env = environment(self.root, PARE_CRATES="harness", PARE_BCE="0")
        subprocess.run([env["RUSTC_WRAPPER"], "rustc", "--crate-name=harness", "--test", source,
                        "-Copt-level=3", "-Clto=thin", "-Ctarget-cpu=native", "-o", exe],
                       env=env, check=True)
        self.assertIn(b"1 passed", subprocess.check_output([exe]))
        report = json.loads(Path(str(exe) + ".pare-ir.json").read_bytes())
        self.assertEqual(report["lto_mode"], "thin")
        self.assertTrue(any(m["crate"] == "harness" and m["ir"] for m in report["modules"]))
        lock = json.loads(Path(str(exe) + ".pare-lock.json").read_bytes())
        self.assertEqual(lock["leaves"], driver.archive.audit(exe, driver.archive.checked()))

    def test_thin_dependency_only(self):
        records = self.check_lto("thin", PARE_CRATES="scan-dep")
        scanned = [r for r in records if r["ir"]]
        self.assertEqual({r["crate"] for r in scanned}, {"scan_dep"})
        self.assertTrue(any(r.get("skipped") and r["crate"] == "std" for r in records))
        self.assertTrue(any(r["sites_count"] and r["member"].endswith(".rcgu.o.rcgu.o") for r in scanned))

    def test_thin_runtime(self):
        records = self.check_lto("thin", PARE_LTO_STD="1")
        for name in ("scan_dep", "core", "alloc", "std", "test_link"):
            group = [r for r in records if r.get("crate") == name and r["ir"]]
            self.assertTrue(group, name)
            print(f"{name} SIMD {sum(r['sites_count'] for r in group)}, "
                  f"BCE {sum(r['bce_sites_count'] for r in group)}", flush=True)

    def test_fat_merged(self):
        rec, = self.check_lto("fat")
        ir = Path(rec["ir"])
        self.assertEqual(ir.name, "test_link.ll")
        self.assertIn("scan_dep", ir.read_text())
        self.assertGreater(rec["sites_count"], 0)
        self.assertTrue(any("scan_dep" in site["function"] for site in rec["bce_sites"]))


    @unittest.skipUnless(os.getenv("PARE_TRAIN_TARGETS"), "set PARE_TRAIN_TARGETS for pinned performance checks")
    def test_train_roundtrip(self):
        """Build three arms. Optionally include old binaries from PARE_BENCH_BEFORE/{href,skia}."""
        import itertools
        import random
        from statistics import median

        train = Path(os.environ["PARE_TRAIN_TARGETS"]).resolve()
        self.assertIn(0, os.sched_getaffinity(0))
        for name, crate, path, selected, metric, program in (
            ("href", "pulldown-cmark", "pulldown-cmark/pulldown-cmark",
             "pulldown_cmark,pulldown_cmark_escape", "href_escape_urls", HREF),
            ("skia", "tiny-skia", "tiny-skia", "tiny_skia", "aa_fill_1024", SKIA),
        ):
            with self.subTest(metric=metric):
                root = self.root / name
                (root / "src").mkdir(parents=True)
                (root / "Cargo.toml").write_text(
                    '[workspace]\n[package]\nname="bench_bin"\nversion="0.1.0"\nedition="2021"\n'
                    f'[dependencies]\n{crate} = {{ path = {json.dumps(str(train / path))} }}\n')
                (root / "src/main.rs").write_text(program.replace("TRAIN_PATH", str(train)))
                bins = {}
                if os.getenv("PARE_BENCH_BEFORE"):
                    bins["before"] = Path(os.environ["PARE_BENCH_BEFORE"]) / name / "before/release/bench_bin"
                for arm in ("native", "roundtrip", "pare"):
                    target = root / arm
                    env = environment(target, PARE_ENABLE="0" if arm == "native" else "1",
                                      PARE_CRATES=selected, PARE_BCE_TIMEOUT_MS="100",
                                      PARE_ROUNDTRIP="1" if arm == "roundtrip" else "0")
                    subprocess.run(["cargo", "build", "--offline", "--release", "--quiet"],
                                   cwd=root, env=env, check=True)
                    bins[arm] = target / "release/bench_bin"
                    if arm == "roundtrip":
                        records = [m for p in target.rglob("*.pare-ir.json")
                                   for m in json.loads(p.read_bytes())["modules"]]
                        self.assertTrue(records)
                        self.assertTrue(all(m["compile_ns"] and m["object_sha256"] and not m["sites"]
                                            and not m.get("bce_sites") for m in records))

                def run(arm):
                    result = subprocess.check_output(["taskset", "-c", "0", bins[arm]], text=True)
                    key, us, checksum = result.splitlines()[0].split()
                    self.assertEqual(key, metric)
                    return float(us), checksum

                checksums = {run(arm)[1] for arm in bins}
                timings = {arm: [] for arm in bins}
                orders = list(itertools.permutations(bins))
                # Short runs are sensitive to scheduler noise. Use complete
                # permutation cycles and collect more samples for the short case.
                rounds = 144 if name == "href" else 96
                orders *= rounds // len(orders)
                random.Random(11).shuffle(orders)
                for order in orders:
                    for arm in order:
                        us, checksum = run(arm)
                        checksums.add(checksum)
                        timings[arm].append(us)
                self.assertEqual(len(checksums), 1)
                for arm, times in timings.items():
                    ratio = median(n / t for n, t in zip(timings["native"], times))
                    print(f"{metric} {arm} {median(times):.3f} us, paired {ratio:.4f}x ({rounds} rounds)", flush=True)
                paired = median(n / r for n, r in zip(timings["native"], timings["roundtrip"]))
                self.assertLessEqual(abs(paired - 1), 0.015)


HREF = r"""
use std::time::Instant;
fn bench(name: &str, iters: usize, f: impl Fn() -> u64) {
    let mut sum = 0u64;
    for _ in 0..3 { sum ^= f(); }
    let t0 = Instant::now();
    for _ in 0..iters { sum = sum.wrapping_add(f()); }
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!("{name} {us:.3} {sum:016x}");
}
fn main() {
    let mut md = String::new();
    for i in 0..800 {
        md.push_str(&format!("[link {i}](https://example.com/path/with spaces/über/item_{i}?a=1&b=hello world) "));
        if i % 10 == 9 { md.push('\n'); }
    }
    let readme = std::fs::read_to_string("TRAIN_PATH/pulldown-cmark/README.md").unwrap().repeat(12);
    bench("href_escape_urls", 40, || {
        let mut out = String::with_capacity(md.len() * 2);
        pulldown_cmark::html::push_html(&mut out, pulldown_cmark::Parser::new(&md));
        out.len() as u64 ^ (out.as_bytes()[out.len()/2] as u64)
    });
    bench("readme_x12", 40, || {
        let mut out = String::with_capacity(readme.len() * 2);
        pulldown_cmark::html::push_html(&mut out, pulldown_cmark::Parser::new(&readme));
        out.len() as u64 ^ (out.as_bytes()[out.len()/2] as u64)
    });
}
"""


SKIA = r"""
use std::time::Instant;
use tiny_skia::*;
fn bench(name: &str, iters: usize, f: impl Fn() -> u64) {
    let mut sum = 0u64;
    for _ in 0..2 { sum ^= f(); }
    let t0 = Instant::now();
    for _ in 0..iters { sum = sum.wrapping_add(f()); }
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!("{name} {us:.3} {sum:016x}");
}
fn main() {
    let mut pb = PathBuilder::new();
    for i in 0..40 {
        let x = (i as f32) * 23.0 + 10.0;
        let y = ((i * 37) % 900) as f32 + 20.0;
        pb.move_to(x, y);
        pb.cubic_to(x + 120.0, y - 80.0, x + 220.0, y + 180.0, x + 310.0, y + 40.0);
        pb.line_to(x + 80.0, y + 150.0);
        pb.close();
    }
    let path = pb.finish().unwrap();
    let mut paint = Paint::default();
    paint.set_color_rgba8(40, 140, 220, 180);
    paint.anti_alias = true;
    let stroke = Stroke { width: 3.5, ..Stroke::default() };
    bench("aa_fill_1024", 20, || {
        let mut pm = Pixmap::new(1024, 1024).unwrap();
        pm.fill_path(&path, &paint, FillRule::EvenOdd, Transform::identity(), None);
        pm.data().iter().step_by(257).fold(0u64, |a, &b| a.wrapping_mul(31).wrapping_add(b as u64))
    });
    bench("aa_stroke_1024", 15, || {
        let mut pm = Pixmap::new(1024, 1024).unwrap();
        pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        pm.data().iter().step_by(257).fold(0u64, |a, &b| a.wrapping_mul(31).wrapping_add(b as u64))
    });
}
"""


if __name__ == "__main__":
    unittest.main()
