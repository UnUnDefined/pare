#!/usr/bin/env python3
"""The driver on x86-64 Linux: IR and LTO binding, codegen, CodecOpt and the PARE_AUTO chain."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
import unittest
from hashlib import sha256
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_llvm_driver as driver
from pare_x86_codec_opt.shapes import SHAPES
from test_pare_inline_vec_e2e import build_wrapper
from test_pare_mathsynth_driver_e2e import FLAGS, MIXED, read, run

SCALAR = ["-Cno-vectorize-loops", "-Cno-vectorize-slp"]
# Use the same Rust loops as the kernel suite, linked here by pare-rustc.
# Keep the checks in a separate crate to avoid rewriting the reference.
CODEC = SHAPES[SHAPES.index("const fn table_reflected") :].replace(
    "#[no_mangle]", "#[inline(never)] #[no_mangle]"
)
COPY = CODEC[
    CODEC.index("#[inline(never)]") : CODEC.index("#[inline(never)]", CODEC.index("fn a_ptr"))
]
RUNS = CODEC[: CODEC.index("// ---- Family A")] + CODEC[CODEC.index("// ---- Family B2") :]
COPY_CHECK = r"""
    let mut buf = std::hint::black_box([0u8; 1027]);
    buf[..3].copy_from_slice(b"abc");
    unsafe { a_ptr(buf.as_mut_ptr().add(3), std::hint::black_box(3), std::hint::black_box(1024)); }
    for (i, &v) in buf.iter().enumerate() { assert_eq!(v, b"abc"[i % 3]); }
"""
COPY_MAIN = COPY + "fn main() {" + COPY_CHECK + "}"
# The same reflected CRC is requested by both the standalone and fused loops.
FUSED_CHECK = r"""
    let mut dst = vec![0u8; data.len()];
    let fused = unsafe { b1_ref(bb(dst.as_mut_ptr()), bb(data.as_ptr()), bb(data.len()), !0) };
    assert_eq!(dst, data);
    assert_eq!(!fused, crc);
    let run = unsafe { b2_norm(bb(dst.as_mut_ptr()), bb(37), bb(data.len()), !0) };
    assert!(dst.iter().all(|&b| b == 37));
    let normal = unsafe { krn_crc32_bzip2_p64(0, bb(dst.as_ptr()), bb(dst.len())) };
    assert_eq!(!run, normal);
"""
ALL = CODEC + MIXED.replace("fn main() {", "fn main() {" + COPY_CHECK).replace(
    'println!("{crc}");', FUSED_CHECK + 'println!("{crc}");'
)
DISTANCES = (1, 2, 3, 4, 7, 8, 12, 16, 32, 64)
GUARDS = r"""
extern "C" {
    fn getpagesize() -> i32;
    fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mprotect(p: *mut u8, n: usize, prot: i32) -> i32;
    fn munmap(p: *mut u8, n: usize) -> i32;
}
fn check_distance(dist: usize) {
    unsafe {
        let page = getpagesize() as usize;
        let base = mmap(std::ptr::null_mut(), 3*page, 0, 0x22, -1, 0); // private anonymous, PROT_NONE
        assert_ne!(base as isize, -1);
        let start = base.add(page);
        assert_eq!(mprotect(start, page, 3), 0); // only the middle page is writable
        let seed: Vec<_> = (0..dist).map(|i| (i*73 + 19) as u8).collect();
        for n in 0..=257 {
            for pos in [dist, page - n] {
                let dst = start.add(pos);
                start.write_bytes(0xa5, page);
                dst.sub(dist).copy_from_nonoverlapping(seed.as_ptr(), dist);
                a_ptr(dst, dist, n);
                let full = std::slice::from_raw_parts(start, page);
                assert!(full[..pos-dist].iter().all(|&x| x == 0xa5));
                assert!(full[pos+n..].iter().all(|&x| x == 0xa5));
                for (i, &x) in full[pos-dist..pos+n].iter().enumerate() {
                    assert_eq!(x, seed[i % dist], "dist={dist} len={n} index={i}");
                }
            }
        }
        assert_eq!(munmap(base, 3*page), 0);
    }
}
"""
CODEC_ORACLE = GUARDS + r"""
use codecs::*;
fn main() {
    let mode = std::env::args().nth(1).unwrap();
    if let Ok(dist) = mode.parse() { return check_distance(dist); }
    let reflected = mode.ends_with("_ref");
    let run = mode.starts_with("b2");
    for n in (0..=257).chain([4096]) {
        for (from,to) in [(0,7), (8,0), (3,3), (0,n+1)] {
            let mut expected: Vec<_> = (0..2*n+16).map(|i| (i*37 + n) as u8).collect();
            let mut actual = expected.clone();
            let p = actual.as_mut_ptr();
            let seed = 0xf1357924 ^ n as u32;
            let byte = (n*19 + 23) as u8;
            let got = unsafe {
                let dst = p.add(to);
                match mode.as_str() {
                    "b1_ref" => b1_ref(dst, p.add(from), n, seed),
                    "b1_norm" => b1_norm(dst, p.add(from), n, seed),
                    "b2_ref" => b2_ref(dst, byte, n, seed),
                    "b2_norm" => b2_norm(dst, byte, n, seed),
                    _ => panic!(),
                }
            };
            // Sequential overlap semantics and an independent bit-at-a-time CRC.
            let mut crc = seed;
            for i in 0..n {
                let b = if run {byte} else {expected[from+i]};
                expected[to+i] = b;
                if reflected {
                    crc ^= b as u32;
                    for _ in 0..8 { crc = (crc>>1) ^ if crc&1 != 0 {0xedb88320} else {0}; }
                } else {
                    crc ^= (b as u32)<<24;
                    for _ in 0..8 { crc = (crc<<1) ^ if crc>>31 != 0 {0x04c11db7} else {0}; }
                }
            }
            assert_eq!(actual, expected);
            assert_eq!(got, crc, "{mode} len={n}");
        }
    }
}
"""
STAGES = ("cegis_vec", "loopsynth", "mathsynth", "codec_opt")


class Units(unittest.TestCase):
    """Which IR belongs to which object. Needs neither proofs nor a compiler."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_auto_pass_list(self):
        # PARE_AUTO=1 enables exactly these, in this order.
        self.assertEqual(tuple(driver.SYNTH_PASSES), STAGES)
        self.assertEqual({name for name, _ in driver.FAMILIES.values()}, set(STAGES))

    def test_lto_modes_and_external_linker(self):
        flags = driver.codegen_flags(["-O", "--codegen=target_cpu=x86-64-v3", "-C", "lto", "-Clto=thin"])
        self.assertEqual(list(flags), ["opt-level=2", "target-cpu=x86-64-v3", "lto", "lto=thin"])
        self.assertEqual(driver.lto_options(["lto", "linker_plugin_lto=no"]), ("fat", False, False))
        self.assertEqual(driver.lto_options(["lto=thin", "embed-bitcode=yes"]), ("thin", False, True))
        self.assertEqual(
            driver.lto_options(["lto=thin", "lto=off", "embed_bitcode=no", "linker-plugin-lto"]),
            ("off", True, False),
        )
        with (
            mock.patch.dict(os.environ, PARE_STRICT_LTO="1"),
            mock.patch.object(driver, "compile_rustc") as compiler,
        ):
            args = ["--crate-type=rlib", "-Clinker-plugin-lto", "--crate-name=dep"]
            driver.run_rustc("rustc", args)
            compiler.assert_called_once_with("rustc", *args)
            with self.assertRaisesRegex(SystemExit, "external linker-plugin-lto"):
                driver.run_rustc("rustc", ["--test", "-Clinker-plugin-lto", "--crate-name=app"])

    def test_thin_default_skips_large_runtime(self):
        report = self.root / "report.json"
        ctx = dict(lto_mode="thin", out=str(self.root / "app"), previous={}, report=str(report))
        members = []
        for crate in ("core", "std", "gimli", "dep"):
            ident = f"{crate}-abc.{crate}.def-cgu.0.rcgu.o"
            members.append(f"app.{ident}.rcgu.o")
            ir = (self.root / members[-1]).with_suffix(".ll")
            ir.write_text(f"; ModuleID = '{ident}'\n")
        with mock.patch.dict(os.environ, {"PARE_STRICT": "1"}, clear=True):
            for selection, expected in [(None, {"core", "dep"}), ("core,std", {"core", "std"})]:
                if selection:
                    os.environ["PARE_CRATES"] = selection
                self.assertEqual(driver.replacements(ctx, members, self.root, None), {})
                modules = json.loads(report.read_bytes())["modules"]
                self.assertEqual({m["crate"] for m in modules if m["ir"]}, expected)
            with self.assertRaisesRegex(RuntimeError, "ambiguous"):
                driver.replacements(ctx, [members[0], members[0]], self.root, None)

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
            self.assertEqual(
                driver.module_ir(out, member, True, {ir.name: driver.stamp(ir)}), short
            )
            with self.assertRaises(ValueError):
                driver.module_ir(out, "../" + member, False, {})


class Codegen(unittest.TestCase):
    """pare-llvm must emit what rustc would have. Exact bytes need rustc's own llc, from the
    llvm-tools component or in pare-tools/ beside pare-llvm."""

    @classmethod
    def setUpClass(cls):
        cls.llvm = build_wrapper().with_name("pare-llvm")

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def assemble(self, text, *options):
        ir, obj = self.root / "probe.ll", self.root / "probe.o"
        ir.write_text('target triple = "x86_64-unknown-linux-gnu"\n' + text)
        sp.run([self.llvm, "compile-ll", ir, *options, "--verify", "-o", obj], check=True)
        return sp.check_output(["objdump", "-d", obj], text=True)

    def test_function_and_data_sections(self):
        source = """
#[no_mangle] pub static mut COUNTER: u64 = 2;
#[no_mangle] pub static TABLE: [u8; 5] = [1,2,3,4,5];
#[no_mangle] pub fn add(x:u64)->u64 { x.wrapping_add(3) }
#[no_mangle] pub fn sub(x:u64)->u64 { x.wrapping_sub(3) }
#[no_mangle] #[link_section=".text.custom"] pub fn custom() -> i32 {7}
"""
        cmd = ["rustc", "--crate-type=lib", "--edition=2021", "--crate-name=probe", "-Copt-level=3",
               "-Ccodegen-units=1", "-Cllvm-args=-preserve-ll-uselistorder", "--emit=llvm-ir,obj", "-"]
        sp.run(cmd, cwd=self.root, input=source, text=True, check=True)
        native, obj = self.root / "probe.o", self.root / "new.o"
        sp.run([self.llvm, "compile-ll", self.root / "probe.ll", "-o", obj], check=True)

        def sections(path):
            text = sp.check_output(["readelf", "-SW", path], text=True)
            return re.findall(r"\]\s+(\.[^ ]+)\s", text)

        self.assertCountEqual(sections(obj), sections(native))
        self.assertEqual(obj.read_bytes(), native.read_bytes())
        # Also exercise the C ABI on installations with only a local llc.
        copy = self.root / "pare-llvm"
        shutil.copy2(self.llvm, copy)
        sp.run([copy, "compile-ll", self.root / "probe.ll", "-o", obj], check=True)
        self.assertCountEqual(sections(obj), sections(native))
        self.assertLessEqual(
            {".text.add", ".text.sub", ".text.custom", ".data.COUNTER", ".rodata.TABLE"},
            set(sections(native)),
        )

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
        for ir, args in [
            (baseline, []),
            (vector.replace("ATTR", ""), []),
            (fast, ["--cpu", "generic"]),
            (fast, ["--cpu", "x86-64"]),
            (baseline, ["--cpu", "native", "--features", "-avx2,-avx"]),
        ]:
            with self.subTest(args=args):
                asm = self.assemble(ir, *args)
                self.assertIn("paddd", asm)
                self.assertNotRegex(asm, r"[%][yz]mm|\bvpaddd\b")
        for ir, args in [
            (fast, []),
            (baseline, ["--cpu", "x86-64-v3"]),
            (baseline, ["--cpu", "haswell"]),
            (baseline, ["--features", "+avx2"]),
        ]:
            with self.subTest(args=args):
                self.assertRegex(self.assemble(ir, *args), r"\bvpaddd\b.*%ymm")
        mixed = self.assemble(fast + baseline.replace("@double", "@portable"))
        self.assertIn("%ymm", mixed.split("<portable>:")[0])
        self.assertNotIn("%ymm", mixed.split("<portable>:")[1])


class Driver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wrapper = build_wrapper()
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.cache = Path(os.environ.get("PARE_CACHE", cls.root / "cache")).absolute()
        cls.codec_matrix = None

    def env(self, auto=True, **opts):
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("PARE_", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER"))
        }
        if auto:
            env["PARE_AUTO"] = "1"
        env.update(PARE_CACHE=str(self.cache), PARE_STRICT="1", PARE_PYTHON=sys.executable)
        if "PARE_CODEC_OPT_KEY" in os.environ:
            env["PARE_CODEC_OPT_KEY"] = os.environ["PARE_CODEC_OPT_KEY"]
        env.update(opts)
        return env

    def audit(self, exe):
        lock = read(exe, ".pare-lock.json")
        raw = exe.read_bytes()
        self.assertEqual(lock["binary_sha256"], sha256(raw).hexdigest())
        names = sp.check_output(["nm", "--defined-only", exe], text=True)
        leaves = lock["leaves"]
        self.assertEqual(
            {l.split()[-1] for l in names.splitlines() if l.split()[-1].startswith("__pare_")},
            {v["symbol"] for v in leaves.values()},
        )
        for entry in leaves.values():
            self.assertEqual(entry["address"] % 32, 0)
            start = entry["offset"]
            self.assertEqual(
                sha256(raw[start : start + entry["size"]]).hexdigest(), entry["sha256"]
            )
            for name in ("codec_opt", "mathsynth"):
                if name in entry:
                    proof = entry[name]
                    self.assertEqual(proof["sha256"], entry["sha256"])
                    for solver in ("bitwuzla", "z3"):
                        self.assertEqual(proof["machine"][solver], "unsat")
                    self.assertEqual(proof["antt"]["axioms"], "none")
        return leaves

    def compile(self, source=COPY_MAIN, *, flags=SCALAR, auto=True, fail=False, **opts):
        folder = self.root / self._testMethodName
        folder.mkdir(exist_ok=True)
        src = folder / "case.rs"
        src.write_text(source)
        exe = folder / "case"
        env = self.env(auto, PARE_CRATES="case", **opts)
        output = run(
            [self.wrapper, "rustc", *FLAGS, *flags, src, "--out-dir", folder], env, fail=fail
        )
        if fail:
            self.assertFalse(exe.exists())
            self.assertFalse(Path(str(exe) + ".pare-lock.json").exists())
            return output
        sp.run([exe], check=True, capture_output=True)
        return read(exe, ".pare-ir.json"), self.audit(exe)

    def codec_library(self):
        if self.codec_matrix is not None:
            return self.codec_matrix
        folder = self.root / "codec"
        folder.mkdir(exist_ok=True)
        src = folder / "codecs.rs"
        src.write_text(CODEC)
        env = self.env(False, PARE_CODEC_OPT="1")
        run([self.wrapper, "rustc", *FLAGS, "--crate-type=rlib", src, "--out-dir", folder], env)
        (mod,) = read(folder / "codecs", ".pare-ir.json")["modules"]
        self.assertNotIn("mathsynth_sites", mod)
        lib = folder / "libcodecs.rlib"
        for stage, prefix in [("mathsynth", "__pare_ms_"), ("codec_opt", "__pare_co_")]:
            obj = folder / f"pare_{stage}_embedded.o"
            obj.write_bytes(sp.check_output(["ar", "p", lib, obj.name]))
            self.assertEqual(sha256(obj.read_bytes()).hexdigest(), mod[stage + "_object_sha256"])
            symbols = sp.check_output(["readelf", "-Ws", obj], text=True)
            groups = sp.check_output(["readelf", "--section-groups", obj], text=True)
            for info in mod["codec_opt_kernels"]:
                sym = info["symbol"]
                if sym.startswith(prefix):
                    self.assertRegex(symbols, rf"WEAK\s+HIDDEN\s+\d+\s+{sym}\b")
                    self.assertIn("[" + sym + "]", groups)
                    if stage == "mathsynth":
                        self.assertEqual(info["certified_by"], "pare_x86_math_synth.proof.certify")
        main = folder / "oracle.rs"
        main.write_text(CODEC_ORACLE)
        exe = folder / "oracle"
        # This consumer never scans IR. Audit both families from the ELF alone.
        run(
            [self.wrapper, "rustc", *FLAGS, main, "--extern", f"codecs={lib}", "--out-dir", folder],
            self.env(PARE_CRATES="codecs", PARE_CODEC_OPT="0", PARE_MATHSYNTH="0"),
        )
        leaves = self.audit(exe)
        type(self).codec_matrix = exe, mod["codec_opt_sites"], leaves
        return self.codec_matrix

    def codec_case(self, mode):
        exe, sites, leaves = self.codec_library()
        name = "a_ptr" if isinstance(mode, int) else mode
        site = next(s for s in sites if s["function"] == name)
        self.assertTrue(site["obligations"])
        self.assertTrue(site["transcript_sha256"])
        self.assertEqual(site["family"].rstrip("'"), name.split("_")[0].upper())
        prefixes = {"__pare_co_"} if name == "a_ptr" else {"__pare_ms_"}
        if name.startswith("b1"):
            prefixes.add("__pare_co_")
        for prefix in prefixes:
            self.assertTrue(any(s.startswith(prefix) for s in site["symbols"]))
        for symbol in site["symbols"]:
            stage = "codec_opt" if symbol.startswith("__pare_co_") else "mathsynth"
            self.assertIn(stage, leaves[symbol])
        sp.run([exe, str(mode)], check=True)

    def test_codec_ssse3(self):
        source = (
            COPY + GUARDS + f"fn main() {{ for d in {list(DISTANCES)} {{ check_distance(d); }} }}"
        )
        _, leaves = self.compile(
            source, flags=["-Ctarget-feature=-avx2,+ssse3"], auto=False, PARE_CODEC_OPT="1"
        )
        (info,) = [v["codec_opt"] for v in leaves.values() if "codec_opt" in v]
        self.assertEqual(info["spec"]["variant"], "ssse3")

    def test_codec_without_ssse3(self):
        report, leaves = self.compile(
            COPY_MAIN, flags=["-Ctarget-feature=-ssse3"], auto=False, PARE_CODEC_OPT="1"
        )
        self.assertFalse(report["modules"][0]["codec_opt_sites"])
        self.assertFalse(leaves)

    def test_disable_codec_only(self):
        report, leaves = self.compile(ALL, PARE_CODEC_OPT="0")
        (mod,) = report["modules"]
        self.assertNotIn("codec_opt_sites", mod)
        self.assertFalse(any("codec_opt" in v for v in leaves.values()))
        for stage in STAGES:
            if stage != "codec_opt":
                self.assertTrue(mod[stage + "_sites"], stage)
                self.assertTrue(any(stage in v for v in leaves.values()), stage)

    def test_codec_dedup_and_untouched_cgu(self):
        folder = self.root / self._testMethodName
        folder.mkdir()
        src = folder / "multi.rs"
        src.write_text(
            "pub mod operations {" + CODEC + MIXED.split("fn main()")[0] + "}"
            "pub mod scalar { #[no_mangle] pub fn rotate(x:u64)->u64 { x.rotate_left(7) } }"
        )
        args = ["rustc", *FLAGS, "-Ccodegen-units=4", "--crate-type=rlib", src, "--out-dir", folder]
        lib = folder / "libmulti.rlib"
        run(args, self.env(False))
        native = {
            name: sp.check_output(["ar", "p", lib, name])
            for name in sp.check_output(["ar", "t", lib], text=True).splitlines()
            if name.endswith(".rcgu.o")
        }
        run([self.wrapper, *args], self.env())
        modules = read(folder / "multi", ".pare-ir.json")["modules"]
        untouched = [m["member"] for m in modules if not m["compile_ns"]]
        self.assertTrue(untouched)
        for name in untouched:
            self.assertEqual(native[name], sp.check_output(["ar", "p", lib, name]))
        shared = {s["symbol"] for m in modules for s in m["mathsynth_sites"]} & {
            sym for m in modules for s in m["codec_opt_sites"] for sym in s["symbols"]
        }
        self.assertTrue(shared)
        # Inspect the archive before COMDAT folding could hide a duplicate.
        definitions = sp.check_output(
            ["nm", "-A", "--defined-only", lib], text=True, stderr=sp.DEVNULL
        ).splitlines()
        for symbol in shared:
            (row,) = [line for line in definitions if line.endswith(" " + symbol)]
            self.assertIn("pare_mathsynth_embedded.o", row)

    def test_codec_crc_without_mathsynth(self):
        src = RUNS + r"""
fn main() {
    let mut bytes = [1; 1024];
    let crc = unsafe { b2_norm(bytes.as_mut_ptr(), std::hint::black_box(0), bytes.len(), 0) };
    assert_eq!(crc, 0);
    assert_eq!(bytes, [0; 1024]);
}
"""
        report, leaves = self.compile(src, flags=[], PARE_MATHSYNTH="0")
        (mod,) = report["modules"]
        self.assertNotIn("mathsynth_sites", mod)
        self.assertTrue(mod["codec_opt_sites"])
        self.assertNotIn("codec_opt_object_sha256", mod)
        self.assertIn("mathsynth_object_sha256", mod)
        self.assertTrue(any("mathsynth" in v for v in leaves.values()))

    def test_codec_cold_failure(self):
        folder = self.root / self._testMethodName
        err = self.compile(
            COPY_MAIN,
            auto=False,
            fail=True,
            PARE_CODEC_OPT="1",
            PARE_STRICT="0",
            PARE_CACHE=str(folder),
            PARE_X86_MODEL=str(folder / "missing"),
        )
        self.assertIn("AnTT replay mismatch", err)
        self.assertFalse(list((folder / "codec_opt").glob("*.json")))

    def test_codec_bad_cache(self):
        _, _, leaves = self.codec_library()
        folder = self.root / self._testMethodName
        cache = folder / "codec_opt"
        cache.mkdir(parents=True)
        (info,) = [v["codec_opt"] for v in leaves.values() if "codec_opt" in v]
        self.assertEqual(info["spec"]["variant"], "avx2")
        key = f'{info["sha256"]}-{info["verifier_sha256"]}.json'
        bad = json.loads((self.cache / "codec_opt" / key).read_bytes())
        bad["info"]["machine"]["queries"] = 0
        (cache / key).write_text(json.dumps(bad))
        (folder / "case.pare-lock.json").write_text("stale")
        (folder / "case").write_text("stale")
        err = self.compile(
            COPY_MAIN,
            auto=False,
            fail=True,
            PARE_CODEC_OPT="1",
            PARE_STRICT="0",
            PARE_CACHE=str(folder),
        )
        self.assertIn("invalid codec proof cache entry", err)

    def test_codec_bad_crc_cache(self):
        _, _, leaves = self.codec_library()
        folder = self.root / self._testMethodName
        cache = folder / "math_synth"
        cache.mkdir(parents=True)
        for entry in leaves.values():
            if "mathsynth" in entry:
                info = entry["mathsynth"]
                key = f'{info["sha256"]}-{info["verifier_sha256"]}.json'
                (cache / key).write_text("{}")
        # Only the fill and CRC loops, so a cold copy proof cannot mask this failure.
        err = self.compile(
            RUNS + "fn main() {}",
            auto=False,
            fail=True,
            PARE_CODEC_OPT="1",
            PARE_STRICT="0",
            PARE_CACHE=str(folder),
        )
        self.assertIn("invalid MathSynth proof cache", err)

    def test_codec_tamper(self):
        self.tamper(b"__pare_co_")

    def test_codec_crc_tamper(self):
        self.tamper(b"__pare_ms_")

    def mixed(self, lto):
        import zlib

        report, leaves = self.compile(
            ALL, flags=[*SCALAR, *([] if lto == "off" else ["-Clto=" + lto])]
        )
        self.assertEqual(report["lto_mode"], lto)
        (mod,) = [m for m in report["modules"] if m.get("codec_opt_sites")]
        shared = {s["symbol"] for s in mod["mathsynth_sites"]} & {
            sym for s in mod["codec_opt_sites"] for sym in s["symbols"]
        }
        self.assertTrue(shared)
        text = Path(mod["ir"]).with_suffix(".pare-co.ll").read_text()
        for sym in shared:
            self.assertIn("mathsynth", leaves[sym])
            self.assertEqual(text.count("declare hidden i32 @" + sym + "("), 1)
        for before, after in zip(STAGES, STAGES[1:]):
            self.assertEqual(mod[before + "_sha256"], mod[after + "_input_sha256"])
        for stage in STAGES:
            self.assertTrue(any(stage in v for v in leaves.values()), stage)
        self.assertEqual(
            int(sp.check_output([self.root / self._testMethodName / "case"])),
            zlib.crc32(b"123456789" * 256),
        )

    def test_auto(self):
        self.mixed("off")

    def test_thin_lto(self):
        self.mixed("thin")

    def test_fat_lto(self):
        self.mixed("fat")

    def test_loop_ownership(self):
        report, leaves = self.compile(
            r"""
#[inline(never)] #[no_mangle]
pub fn invert(x:&mut [u8]) { x.iter_mut().for_each(|b| *b=255-*b); }
fn main(){let mut bytes=std::hint::black_box([1;1024]); invert(&mut bytes); assert_eq!(bytes,[254;1024]);}
""",
            flags=[*SCALAR, "-Cllvm-args=-unroll-runtime=false"],
        )
        (mod,) = report["modules"]
        (site,) = mod["cegis_vec_sites"]
        self.assertEqual(site["kind"], "lane_map")
        self.assertIn(site["symbol"], leaves)
        self.assertEqual(mod["codec_opt_rejected"]["already rewritten"], 1)
        self.assertFalse(mod["codec_opt_sites"])

    def test_cargo_transitive_codec(self):
        self.cargo_transitive(
            CODEC,
            COPY_CHECK + """
            let mut bytes = [0; 1024];
            let crc = unsafe { b2_ref(bytes.as_mut_ptr(), 0, bytes.len(), 0) };
            assert_eq!(crc, 0);
        """,
            ("codec_opt", "mathsynth"),
        )

    def cargo_transitive(self, library, check, stages):
        root = self.root / self._testMethodName
        for name, dep, src in [
            ("inner", "", library),
            ("middle", 'inner={path="../inner"}', "pub use inner::*;"),
            ("outer", 'middle={path="../middle"}', "use middle::*; fn main(){" + check + "}"),
        ]:
            folder = root / name
            (folder / "src").mkdir(parents=True)
            (folder / "Cargo.toml").write_text(
                f'[package]\nname="{name}"\nversion="0.1.0"\nedition="2021"\n[dependencies]\n{dep}\n'
            )
            (folder / "src" / ("main.rs" if name == "outer" else "lib.rs")).write_text(src)
        env = self.env(
            RUSTC_WRAPPER=str(self.wrapper),
            CARGO_TARGET_DIR=str(root / "target"),
            RUSTFLAGS=" ".join(["-Ctarget-cpu=native", *SCALAR]),
            PARE_CRATES="inner",
        )
        run(["cargo", "build", "--offline", "--release"], env, cwd=root / "outer")
        exe = root / "target/release/outer"
        sp.run([exe], check=True)
        (lock,) = (root / "target").rglob("outer.pare-lock.json")
        linked = Path(str(lock).removesuffix(".pare-lock.json"))
        self.assertEqual(linked.read_bytes(), exe.read_bytes())
        leaves = self.audit(linked)
        for stage in stages:
            self.assertTrue(any(stage in v for v in leaves.values()))

    def test_identity(self):
        folder = self.root / "identity"
        folder.mkdir()
        src = folder / "plain.rs"
        src.write_text("#[no_mangle] pub fn plain(x:u64)->u64 {x.rotate_left(7)}")
        out = folder / "libplain.rlib"
        for flags in ([], ["-Ccodegen-units=1"]):
            cmd = [
                "rustc",
                "--crate-type=rlib",
                "-O",
                "-Ctarget-cpu=native",
                *flags,
                src,
                "--out-dir",
                folder,
            ]
            run(cmd, self.env(False))
            native = out.read_bytes()
            for settings in (dict(PARE_AUTO="1"), dict(PARE_CODEC_OPT="1")):
                run([self.wrapper, *cmd], self.env(False, **settings))
                self.assertEqual(out.read_bytes(), native)
                for mod in read(folder / "plain", ".pare-ir.json")["modules"]:
                    self.assertFalse(mod["compile_ns"])

    def test_thin_test_harness(self):
        folder = self.root / self._testMethodName
        folder.mkdir()
        src = folder / "harness.rs"
        src.write_text("""
#[inline(never)]
pub fn search(s: &[u8], delim: u8) -> usize {
    s.iter().position(|&b| b == delim).unwrap_or(s.len())
}
#[test]
fn check() {
    let bytes = std::hint::black_box([42u8; 384]);
    // With a known length LLVM unrolls the loop, and no pass would see it.
    assert_eq!(search(std::hint::black_box(&bytes[..]), std::hint::black_box(7)), 384);
}
""")
        exe = folder / "harness"
        cmd = ["rustc", "--crate-name=harness", "--test", *FLAGS, "-Clto=thin", src, "-o", exe]
        run([self.wrapper, *cmd], self.env(PARE_CRATES="harness"))
        self.assertIn(b"1 passed", sp.check_output([exe]))
        report = read(exe, ".pare-ir.json")
        self.assertEqual(report["lto_mode"], "thin")
        self.assertEqual({m["crate"] for m in report["modules"] if m["ir"]}, {"harness"})
        self.assertTrue(any("cegis_vec" in v for v in self.audit(exe).values()))

    def test_opt_out(self):
        src = self.root / "disabled.rs"
        src.write_text(COPY_MAIN)
        run([self.wrapper, "rustc", *FLAGS, src, "--out-dir", self.root], self.env(PARE_ENABLE="0"))
        sp.run([self.root / "disabled"], check=True)
        self.assertFalse(list(self.root.glob("disabled*.pare-*")))

    def test_invalid_flags(self):
        for name in ("PARE_" + stage.upper() for stage in STAGES):
            err = self.compile("fn main() {}", fail=True, **{name: "invalid"})
            self.assertIn(name + " must be 0 or 1", err)

    def tamper(self, prefix):
        # Corrupt the finished ELF after the real linker, before the audit.
        self.codec_library()
        folder = self.root / self._testMethodName
        folder.mkdir()
        linker = folder / "tamper.py"
        linker.write_text(f"""#!{sys.executable}
import sys, subprocess as sp
from pathlib import Path
sys.path.insert(0,{str(Path(__file__).resolve().parent)!r})
from kernel import extract
sp.run(["cc",*sys.argv[1:]],check=True)
exe=Path(sys.argv[sys.argv.index("-o")+1])
data=exe.read_bytes()
rows=sp.check_output(["nm","-S","--defined-only",exe]).splitlines()
_,size,_,sym=next(r.split() for r in rows if r.split()[-1].startswith({prefix!r}))
offset=extract(data,sym,int(size,16)).offset
with exe.open("r+b") as f:
    f.seek(offset)
    f.write(bytes([data[offset]^1]))
""")
        linker.chmod(0o700)
        deps = self.root / "codec"
        cmd = [
            self.wrapper,
            "rustc",
            *FLAGS,
            deps / "oracle.rs",
            "--out-dir",
            folder,
            "-Clinker=" + str(linker),
            "--extern",
            f"codecs={deps}/libcodecs.rlib",
        ]
        lock = folder / "oracle.pare-lock.json"
        lock.write_text("stale")
        err = run(
            cmd,
            self.env(PARE_CRATES="codecs", PARE_CODEC_OPT="0", PARE_MATHSYNTH="0"),
            fail=True,
        )
        self.assertIn("unexpected linked", err)
        self.assertFalse((folder / "oracle").exists())
        self.assertFalse(lock.exists())


def codec_test(mode):
    def test(self):
        self.codec_case(mode)

    return test


for mode in (*DISTANCES, "b1_ref", "b1_norm", "b2_ref", "b2_norm"):
    setattr(Driver, f"test_codec_{mode}", codec_test(mode))


if __name__ == "__main__":
    unittest.main()
