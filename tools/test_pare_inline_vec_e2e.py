"""Integration coverage on real linked Rust, including faults at the page end."""

import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile
import unittest

from pare_cargo_wrap import build_wrapper, ROOT

LENGTHS = (0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 4096)
TYPES = "u8 i8 u16 i16 u32 i32 u64 i64 usize isize f32 f64".split()
SOURCE = r"""
use std::hint::black_box as bb;

#[no_mangle] #[inline(never)]
pub fn scan_free(s:&[u8], x:u8)->usize {
    let mut i=0; while i<s.len() { if s[i]==x {break} i+=1 } i
}
pub struct A<'a> { buf:&'a [u8], enabled:bool }
pub struct B { target:u8 }
pub struct Text<'a> { text:&'a str }
impl A<'_> {
    #[inline(never)]
    #[export_name="field_scan"] pub fn scan(&self)->usize {
        let s = self.buf;
        let mut i=0; while i<s.len() { if s[i]==37 {break} i+=1 } i
    }
    #[inline(never)]
    pub fn conditional(&self)->usize {
        if !self.enabled {return 49}
        let slice=self.buf;
        let mut i=0;while i<slice.len() {if slice[i]==37{break}i+=1}i
    }
}
impl B {
    #[inline(never)]
    pub fn scan(&mut self,s:&[u8])->usize {
        let mut i=0;while i<s.len(){if s[i]==self.target {break} i+=1}i
    }
    #[inline(never)]
    #[export_name="extra"] pub fn extra(&self, arg:Result<u16,u8>,s:&[u8], opt:Option<bool>)->usize{
        let x=self.target ^ arg.unwrap_or(1) as u8 ^ opt.unwrap_or(false) as u8;
        let mut i=0;while i<s.len(){if s[i]==x {break} i+=1}i
    }
}
impl Text<'_> {
    #[inline(never)]
    #[export_name="bytes"] pub fn bytes(&self)->usize {
        let s=self.text.as_bytes();
        let mut i=0;while i<s.len() {if s[i]==37 || s[i]==127 {break}i+=1}i
    }
}
#[inline(never)] #[no_mangle]
pub fn composed(s:&[u8],b:&[u8])->usize {
    if b.len()/2 < s.len() {return 13}
    let mut i=0;while i<s.len() {let _=b[i];if s[i]==37 {break}i+=1}i
}
#[no_mangle] #[inline(never)]
pub unsafe fn raw(p:*const u8,n:usize)->usize {
    let mut i=0;while i<n {if *p.add(i)==37 {break}i+=1}i
}
#[no_mangle] #[inline(never)]
pub fn resize(v:&mut Vec<u8>)->usize {
    let old=&v[..]; let n=bb(old.len());
    v.reserve(n+4096); v.push(37);
    let s=&v[..]; let mut i=0;while i<s.len(){if s[i]==37{break}i+=1}i
}
#[no_mangle] #[inline(never)]
pub fn nop(s:&[u8])->usize { s.len() ^ s.first().copied().unwrap_or(55) as usize }
extern "C" {
    fn mmap(p:usize,n:usize,prot:i32,flags:i32,fd:i32,offset:usize)->*mut u8;
    fn mprotect(p:*mut u8,n:usize,prot:i32)->i32;
    fn munmap(p:*mut u8,n:usize)->i32;
}
unsafe fn guards() {
    let p=mmap(0,8192,3,0x22,-1,0);
    assert_ne!(p as isize,-1);
    assert_eq!(mprotect(p.add(4096),4096,0),0);
    for off in 0..=4096 {
        let s=std::slice::from_raw_parts_mut(p.add(off),4096-off);
        let n=s.len();
        for j in [n,n.saturating_sub(1),n/2,0] {
            if j<n {s[j]=37;}
            let a=A{buf:bb(s),enabled:true};
            assert_eq!(scan_free(bb(s),37),j);
            assert_eq!(a.scan(),j);
            assert_eq!(a.conditional(),j);
            if j<n {s[j]=0;}
        }
    }
    assert_eq!(munmap(p,8192),0);
}
fn main(){
    let arg=std::env::args().nth(1).unwrap();
    if arg=="guards" {unsafe{guards()};return}
    let n:usize=arg.parse().unwrap();
    let mut s=vec![0;n];
    for j in [n,0,n/2,n.saturating_sub(1)] {
        if j<n {s[j]=37}
        let a=A{buf:bb(&s),enabled:true};
        let mut b=B{target:bb(37)};
        assert_eq!(scan_free(bb(&s),37),j);
        assert_eq!(a.scan(),j);
        assert_eq!(a.conditional(),j);
        assert_eq!(A{buf:&s,enabled:bb(false)}.conditional(),49);
        assert_eq!(b.scan(bb(&s)),j);
        assert_eq!(b.extra(Ok(1),bb(&s),Some(true)),j);
        assert_eq!(Text{text:std::str::from_utf8(&s).unwrap()}.bytes(),j);
        assert_eq!(composed(bb(&s),bb(&vec![1;2*n])),j);
        if n>0 {assert_eq!(composed(bb(&s),bb(&s)),13);}
        assert_eq!(unsafe{raw(s.as_ptr(),n)},j);
        assert_eq!(resize(&mut s.clone()),j);
        assert_eq!(nop(&s),n^s.first().copied().unwrap_or(55) as usize);
        if j<n {s[j]=0}
    }
}
"""


class Linked(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wrapper = build_wrapper()
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "target")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.rust = cls.root / "probe.rs"
        cls.rust.write_text(SOURCE)
        cls.exe, cls.modules = cls.compile("default")
        cls.sites = [s for m in cls.modules for s in m["inline_vec_functions"]]
        cls.asm = sp.check_output(["objdump", "-d", cls.exe], text=True)

    @classmethod
    def compile(
        cls, tag, *flags, src=None, lib=False, native=False, default_units=False, **modes
    ):
        work = cls.root / tag
        work.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")}
        env.update(
            PARE_MODE="ir",
            PARE_ENABLE="1",
            PARE_STRICT="1",
            PARE_INLINE_VEC="1",
            PARE_SIMD="0",
            PARE_BCE="0",
            PARE_CACHE=str(cls.root / "cache"),
            PARE_CRATES="probe",
            PARE_PYTHON=sys.executable,
        )
        env.update(modes)
        args = [
            "rustc",
            "--crate-name",
            "probe",
            "--edition=2021",
            src or cls.rust,
            "--out-dir",
            work,
            "-Copt-level=3",
            "-Ctarget-cpu=native",
            *([] if default_units else ["-Ccodegen-units=1"]),
            *flags,
        ]
        if lib:
            args.extend(["--crate-type=lib", "-Cembed-bitcode=no"])
        sp.run(args if native else [cls.wrapper, *args], check=True, env=env)
        modules = (
            [] if native else json.loads((work / "probe.pare-ir.json").read_bytes())["modules"]
        )
        return work / ("libprobe.rlib" if lib else "probe"), modules

    def verify(self, exe):
        for n in LENGTHS:
            sp.run([exe, str(n)], check=True)

    def test_methods(self):
        scans = [s for s in self.sites if s["function"].endswith(("4scan", "field_scan"))]
        self.assertEqual(sorted(s["locals_matched"] for s in scans), [0, 1])
        for site in scans:
            self.assertGreater(site["vector_loops_added"], 0, site)
        for suffix in ("scan_free", "extra", "bytes", "11conditional"):
            (site,) = [s for s in self.sites if s["function"].endswith(suffix)]
            self.assertGreater(site["vector_loops_added"], 0, site)
        for symbol in ("scan_free", *(s["function"] for s in scans)):
            self.assertRegex(self.function(self.asm, symbol), r"\bv?pcmpeqb\b")

    @staticmethod
    def function(asm, symbol):
        body = re.search(
            r"(?m)^[a-f0-9]+ <[^ \n]*" + re.escape(symbol) + r">:\n((?:[^\n]+\n)+)", asm
        )
        if not body:
            raise AssertionError(symbol)
        return body[1]

    def test_local_dominance(self):
        (site,) = [s for s in self.sites if s["function"].endswith("11conditional")]
        (fact,) = site["sites"]
        self.assertNotEqual(fact["block"], "start")
        ir = next(self.exe.parent.glob("*.pare-inline-vec.ll")).read_text()
        body = re.search(
            r"^define [^\n]*@" + re.escape(site["function"]) + r"\(.*?^}", ir, re.M | re.S
        )[0]
        prefix = body.split('"dereferenceable"', 1)[0]
        self.assertIn("br i1", prefix)
        for token in ("pointer", "length"):
            self.assertIn(fact[token] + " = load", prefix)
        self.assertNotIn("!dbg", ir)

    def test_reject(self):
        self.assertFalse({"raw", "resize"}.intersection(s["function"] for s in self.sites))
        (nop,) = [s for s in self.sites if s["function"] == "nop"]
        self.assertFalse(nop["sites"])
        for site in self.sites:
            self.assertGreater(site["inline_vec_ns"], 0)
            self.assertEqual(site["functions_vectorized"], int(site["vector_loops_added"] > 0))
            for fact in site["sites"]:
                self.assertEqual(
                    (fact["proof"]["solver"], fact["proof"]["status"]), ("both", "proved_unsat")
                )

    def test_guard_pages(self):
        sp.run([self.exe, "guards"], check=True)

    def test_untouched(self):
        src = self.root / "neutral.rs"
        src.write_text("""
pub mod constants {
    #[no_mangle] pub fn table(i:usize)->u8 { b"anonymous constant"[i] }
}
#[no_mangle] pub fn single(s:&[u8])->usize {
    let mut hash = 7usize;
    for &b in s { hash = hash.rotate_left(3) ^ b as usize; }
    hash
}
""")
        cases = [([], False), (["-Ccodegen-units=3"], False), (["-Cdebuginfo=2"], False), ([], True)]
        for i, (flags, use_default) in enumerate(cases):
            options = dict(src=src, lib=True, default_units=use_default)
            ref, _ = self.compile(f"native{i}", *flags, native=True, **options)
            actual, report = self.compile(f"none{i}", *flags, **options)

            def members(path):
                return {
                    m: sp.check_output(["ar", "p", path, m])
                    for m in sp.check_output(["ar", "t", path], text=True).splitlines()
                    if m.endswith(".rcgu.o")
                }

            self.assertGreater(sum(m["assumes_proved_unsat"] for m in report), 0)
            self.assertTrue(members(ref))
            self.assertEqual(members(ref), members(actual))
            self.assertTrue(all("object_sha256" not in m for m in report))

    def test_bce(self):
        (base,) = [s for s in self.sites if s["function"] == "composed"]
        self.assertEqual(base["vector_loops_added"], 0)
        self.assertEqual(base["assumes_proved_unsat"], 1)
        text = next(self.exe.parent.glob("*.pare-inline-vec.ll")).read_text()
        self.assertNotIn(
            "llvm.assume", re.search(r"^define [^\n]*@composed\(.*?^}", text, re.M | re.S)[0]
        )
        for mode in ("0", "1"):
            exe, modules = self.compile(
                "bce" + mode, "--emit=link,llvm-ir", PARE_BCE="1", PARE_INLINE_VEC=mode
            )
            self.verify(exe)
            (mod,) = modules
            self.assertIn("composed", [s["function"] for s in mod["bce_sites"]])
            asm = self.function(sp.check_output(["objdump", "-d", exe], text=True), "composed")
            self.assertEqual("pcmpeqb" in asm, mode == "1")
            if mode == "1":
                (site,) = [s for s in mod["inline_vec_functions"] if s["function"] == "composed"]
                self.assertEqual(site["vector_loops_added"], 1)

    def test_composition(self):
        exe, mods = self.compile("all", PARE_BCE="1", PARE_SIMD="1", PARE_LOOPSYNTH="1")
        self.verify(exe)
        self.assertTrue(any("loopsynth_sites_count" in m and "inline_vec_ns" in m for m in mods))

    def test_features(self):
        exe, _ = self.compile("sse", "-Ctarget-cpu=x86-64", "-Ctarget-feature=-avx2")
        self.verify(exe)
        body = self.function(sp.check_output(["objdump", "-d", exe], text=True), "scan_free")
        self.assertNotRegex(body, r"%[yz]mm|\bvpcmpeqb")

    def test_wide(self):
        exe, mods = self.compile("wide", PARE_INLINE_VEC_WIDTH="256")
        self.verify(exe)
        self.assertEqual(mods[0]["prefer_width"], 256)
        self.assertIn(
            "%ymm", self.function(sp.check_output(["objdump", "-d", exe], text=True), "scan_free")
        )

    def test_default_partition(self):
        # black_box emits inline asm. Check both disassembled modules
        # through the default save-temps path, including the paired IR.
        exe, mods = self.compile("merged", default_units=True)
        self.assertTrue(any(m.get("functions_vectorized", 0) for m in mods))
        self.verify(exe)

    def test_partition(self):
        exe, mods = self.compile("multi", "-Ccodegen-units=4")
        self.assertGreaterEqual(len(mods), 2)
        self.assertTrue(any(m["functions_vectorized"] for m in mods))
        self.verify(exe)

    def test_lto(self):
        for mode in ("thin", "fat"):
            exe, mods = self.compile(mode, "-Clto=" + mode)
            self.verify(exe)
            self.assertTrue(any(m.get("functions_vectorized", 0) for m in mods))


def typed(ty, width):
    def run(self):
        name = f"scan_{ty}_{width}"
        src = self.root / (name + ".rs")
        src.write_text(f"""
#[inline(never)] #[no_mangle]
pub fn {name}(s:&[{ty}], needle:{ty})->usize{{
    let mut i=0; while i<s.len() {{if s[i]==needle {{break}}i+=1}} i
}}
fn main(){{
    for n in {list(LENGTHS)} {{
        let mut data=vec![0 as {ty};n];
        for j in [n,n/2,n.saturating_sub(1),0] {{
            if j<n {{data[j]=9 as {ty};}}
            assert_eq!({name}(std::hint::black_box(&data),9 as {ty}),j);
            if j<n {{data[j]=0 as {ty};}}
        }}
    }}
}}
""")
        exe, mods = self.compile(name, src=src, PARE_INLINE_VEC_WIDTH=str(width))
        sp.run([exe], check=True)
        (site,) = [s for m in mods for s in m["inline_vec_functions"] if s["function"] == name]
        self.assertEqual(site["assumes_proved_unsat"], 1)
        self.assertEqual(site["vector_loops_added"], 1, site)
        self.assertRegex(
            self.function(sp.check_output(["objdump", "-d", exe], text=True), name), r"\b[xy]mm\d+"
        )

    return run


for ty in TYPES:
    for width in (128, 256):
        setattr(Linked, f"test_{ty}_{width}", typed(ty, width))


def check_length(n):
    def run(self):
        sp.run([self.exe, str(n)], check=True)

    return run


for n in LENGTHS:
    setattr(Linked, f"test_length_{n}", check_length(n))

if __name__ == "__main__":
    unittest.main()
