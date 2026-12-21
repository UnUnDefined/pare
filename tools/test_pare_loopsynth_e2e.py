#!/usr/bin/env python3
"""Rust -> pare-rustc -> audited ELF, including real protected mappings."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import kernel
from pare_cargo_wrap import build_wrapper, ROOT

LENGTHS = (0, 1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 128, 1024)
RUST = r"""
use std::hint::black_box as bb;
#[no_mangle] #[inline(never)]
pub fn mac(a:&mut[u64],b:&[u64],c:u64,mut k:u64)->u64{
    for (x,y) in a.iter_mut().zip(b) {
        let s=*x as u128+(*y as u128)*(c as u128)+k as u128;
        *x=s as u64; k=(s>>64) as u64;
    } k
}
#[no_mangle] #[inline(never)]
pub fn adc(a:&mut[u64],b:&[u64],mut k:bool)->bool{
    for (x,y) in a.iter_mut().zip(b) {
        let (s,o)=x.overflowing_add(*y);
        let (r,q)=s.overflowing_add(k as u64);
        *x=r; k=o|q;
    } k
}
#[no_mangle] #[inline(never)]
pub unsafe fn raw(a:*mut u64,b:*const u64,n:usize,c:u64,mut k:u64)->u64{
    for i in 0..n {
        let s=*a.add(i) as u128 + *b.add(i) as u128 * c as u128 + k as u128;
        *a.add(i)=s as u64; k=(s>>64) as u64;
    } k
}
#[no_mangle] #[inline(never)]
pub fn scan(a:&[u8])->usize{
    let mut i=0;
    while i<a.len() && a[i]<=32 {i+=1} i
}
#[no_mangle] #[inline(never)]
pub fn all(a:&[u8])->bool{a.iter().all(|b|*b<32)}
#[no_mangle] #[inline(never)]
pub fn signed(a:&[u8])->usize{a.iter().position(|b|(*b as i8)>=32).unwrap_or(a.len())}
#[no_mangle] #[inline(never)]
pub fn either(a:&[u8])->usize{a.iter().position(|&x|x==34||x==10).unwrap_or(a.len())}
#[no_mangle] #[inline(never)]
pub fn high(a:&[u8])->usize{a.iter().position(|b|*b==128).unwrap_or(a.len())}
#[no_mangle] #[inline(never)]
pub fn effects(a:&mut[u8])->usize{
    let mut i=0;
    while i<a.len() && a[i]<32 {a[i]+=1;i+=1;}i
}
extern "C" {
    fn mmap(p:usize,n:usize,prot:i32,flags:i32,fd:i32,offset:usize)->*mut u8;
    fn mprotect(p:*mut u8,n:usize,prot:i32)->i32;
    fn munmap(p:*mut u8,n:usize)->i32;
}
unsafe fn pages(){
    let p=mmap(0,8192,3,0x22,-1,0);
    assert_ne!(p as isize,-1);
    assert_eq!(mprotect(p.add(4096),4096,0),0);
    for n in 0..=130usize {
        for pad in 0..64usize {
            let start=p.add(4096-n-pad);
            start.write_bytes(0,n); start.add(n).write_bytes(34,pad);
            let s=std::slice::from_raw_parts_mut(start,n);
            assert_eq!(scan(bb(s)),n);
            assert_eq!(either(bb(s)),n);
            assert!(all(bb(s)));
            if n>0 {
                let k=(n-1+pad*17)%n;
                s[k]=34;
                assert_eq!(scan(bb(s)),k);
                assert_eq!(either(bb(s)),k);
                assert!(!all(bb(s)));
            }
        }
    }
    p.write_bytes(0,4096);
    for off in 0..=4096 {
        let s=std::slice::from_raw_parts_mut(p.add(off),4096-off);
        assert_eq!(scan(bb(s)),s.len());
        assert!(all(bb(s)));
        if !s.is_empty() {
            let j=s.len()-1;
            s[j]=255;
            assert_eq!(scan(bb(s)),j);
            assert!(!all(bb(s)));
            s[j]=0;
        }
    }
    assert_eq!(munmap(p,8192),0);
}
fn overlap(n:usize){
    for (d,s) in [(0,0),(1,0),(0,1),(n,0)] {
        let mut v:Vec<_>=(0..n*2+2).map(|i|u64::MAX-(i as u64*3359)).collect();
        let mut r=v.clone();
        let mut k=1;
        for i in 0..n {
            let wide=r[i+d] as u128 + r[i+s] as u128 * 37 + k as u128;
            r[i+d]=wide as u64;k=(wide>>64) as u64;
        }
        let p=v.as_mut_ptr();
        let got=unsafe{raw(p.add(d),p.add(s),n,37,1)};
        assert_eq!((got,v),(k,r));
    }
}
fn main(){
    let arg=std::env::args().nth(1).unwrap();
    if arg=="pages" {unsafe{pages()};return}
    let n=bb(option_env!("CASE_LENGTH").unwrap_or(&arg).parse::<usize>().unwrap());
    overlap(n);
    for seed in [0,1,u64::MAX,0x1234567887654321] {
        let ys:Vec<_>=(0..n).map(|i|seed ^ if seed==u64::MAX{0}else{i as u64*17}).collect();
        for carry in [0,1,u64::MAX] {
            for add in [false,true] {
                let mut xs=vec![u64::MAX;n];
                let mut want=xs.clone();
                let mut k=if add{carry&1}else{carry};
                let got=if add{adc(bb(&mut xs),bb(&ys),k!=0) as u64}
                        else{mac(bb(&mut xs),bb(&ys),seed,k)};
                for i in 0..n {
                    let s=bb(want[i]) as u128 + bb(ys[i]) as u128 *
                          (if add {1}else{seed as u128}) + k as u128;
                    want[i]=s as u64;k=(s>>64) as u64;
                }
                assert_eq!(got,k);assert_eq!(xs,want);
            }
        }
    }
    let mut bytes=vec![0u8;n];
    assert_eq!(effects(&mut bytes),n);assert!(bytes.iter().all(|x|bb(*x)==1));
    for x in 0..=255u8 {
        for i in [0,n/2,n.saturating_sub(1)] {
            if n!=0 { bytes[i]=x; }
            let a=bb(&bytes);
            assert_eq!(all(a),n==0||x<32);
            assert_eq!(scan(a),if x>32{i}else{n});
            assert_eq!(signed(a),if (x as i8)>=32{i}else{n});
            assert_eq!(high(a),if x==128{i}else{n});
            if n!=0 { bytes[i]=1; }
        }
    }
}
"""


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wrapper = build_wrapper()
        cls.tmp = tempfile.TemporaryDirectory(dir=ROOT / "target")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.cache = Path(os.getenv("PARE_CACHE", cls.root / "cache")).absolute()
        cls.source = cls.root / "case.rs"
        cls.source.write_text(RUST)
        cls.exe, cls.sites, cls.leaves = cls.compile("base")

    @classmethod
    def compile(cls, tag, *args, fail=False, **more):
        work = cls.root / tag
        work.mkdir()
        exe = work / "case"
        env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")}
        env.update(
            PARE_ENABLE="1",
            PARE_MODE="ir",
            PARE_PYTHON=sys.executable,
            PARE_STRICT="1",
            PARE_LOOPSYNTH="1",
            PARE_SIMD="0",
            PARE_BCE="0",
            PARE_X86OPT="0",
            PARE_CACHE=str(cls.cache),
            PARE_CRATES="case",
        )
        env.update(more)
        run = subprocess.run(
            [
                cls.wrapper,
                "rustc",
                "--edition=2021",
                "--crate-name",
                "case",
                cls.source,
                "--out-dir",
                work,
                "-Copt-level=3",
                "-Ctarget-cpu=native",
                "-Ccodegen-units=1",
                *args,
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        if fail:
            if not run.returncode:
                raise AssertionError("accepted corrupted evidence")
            return run.stderr
        if run.returncode:
            raise AssertionError(run.stderr[-4000:])
        report = json.loads(exe.with_suffix(".pare-ir.json").read_bytes())
        sites = [s for m in report["modules"] for s in m.get("loopsynth_sites", [])]
        lock = json.loads(exe.with_suffix(".pare-lock.json").read_bytes())
        leaves = {k: v for k, v in lock["leaves"].items() if k.startswith("__pare_ls_")}
        return exe, sites, leaves

    def test_families(self):
        byfn = {s["function"]: s for s in self.sites}
        for fn, family in [
            ("mac", "adx_mul_acc"),
            ("adc", "adx_add_carry"),
            ("raw", "adx_mul_acc"),
            ("all", "avx2_ascii_mask"),
            ("scan", "avx2_ascii_mask"),
            ("signed", "avx2_ascii_mask"),
        ]:
            self.assertEqual(byfn[fn]["family"], family)
            self.assertIn(byfn[fn]["symbol"], self.leaves)
        self.assertEqual(byfn["all"]["mode"], "all_match")
        self.assertTrue(byfn["signed"]["non_ascii_match"])
        self.assertEqual(byfn["scan"]["mode"], "find_first_mismatch")

    def test_inline_groups(self):
        sites = {s["function"]: s for s in self.sites}
        self.assertEqual(sites["either"]["inline_widths"], [8, 16])
        for fn in ("scan", "all", "signed"):
            site = sites[fn]
            self.assertIn(16, site["inline_widths"])
            self.assertEqual(site["inline_antt"]["axioms"], "none")
            self.assertEqual(site["leaf_threshold"], 64)
        exe, sites, leaves = self.compile("baseline", "-Ctarget-cpu=x86-64")
        self.assertFalse(leaves)
        self.assertIn("either", [s["function"] for s in sites])
        subprocess.run([exe, "pages"], check=True)

    def test_negative(self):
        self.assertFalse({"effects", "high"} & {s["function"] for s in self.sites})
        report = json.loads(self.exe.with_suffix(".pare-ir.json").read_bytes())
        reasons = str(report["modules"][0]["loopsynth_rejected"])
        self.assertIn("'bitwuzla': 'sat', 'z3': 'sat'", reasons)

    def test_linked_bytes(self):
        self.assertTrue(self.leaves)
        for sym, proof in self.leaves.items():
            raw = kernel.extract(self.exe.read_bytes(), sym.encode(), proof["size"])
            self.assertEqual(
                hashlib.sha256(raw.code).hexdigest(), proof["loopsynth"]["sha256"]
            )
            self.assertEqual(proof["loopsynth"]["antt"]["axioms"], "none")
            self.assertEqual(
                proof["loopsynth"]["machine"], {"z3": "unsat", "bitwuzla": "unsat"}
            )
        for site in self.sites:
            for goal in site["proofs"]:
                self.assertEqual((goal["z3"], goal["bitwuzla"]), ("unsat", "unsat"))

    def test_guard_page(self):
        subprocess.run([self.exe, "pages"], check=True)

    def test_composed(self):
        exe, sites, leaves = self.compile(
            "together", PARE_BCE="1", PARE_SIMD="1", PARE_X86OPT="1"
        )
        self.assertTrue(sites and leaves)
        subprocess.run([exe, "1024"], check=True)

    def test_corrupt_cache(self):
        cache = self.root / "bad"
        (cache / "loopsynth").mkdir(parents=True)
        for f in (self.cache / "loopsynth").glob("*.json"):
            (cache / "loopsynth" / f.name).write_text("{}")
        self.assertIn(
            "invalid LoopSynth proof cache",
            self.compile("badcache", fail=True, PARE_CACHE=str(cache)),
        )

    def altered(self, tag):
        root = self.root / (tag + "-copy")
        tools = root / "tools"
        pkg = tools / "pare_x86_loopsynth"
        shutil.copytree(
            ROOT / "tools" / pkg.name, pkg, ignore=shutil.ignore_patterns("__pycache__")
        )
        shutil.copy(ROOT / "tools/pare_llvm_driver.py", tools)
        return pkg, dict(PARE_ROOT=str(root), PYTHONPATH=str(ROOT / "tools"))

    def test_corrupt_certificate(self):
        pkg, env = self.altered("cert")
        for f in (pkg / "certs").glob("*.json"):
            f.write_text("{}")
        self.assertIn(
            "certificate digest mismatch", self.compile("badcert", fail=True, **env)
        )

    def test_corrupt_assembly(self):
        pkg, env = self.altered("bytes")
        path = pkg / "synth.py"
        path.write_text(
            path.read_text()
            .replace("dec rdx", "sub rdx, 1")
            .replace("dec rcx", "sub rcx, 1")
        )
        self.assertIn(
            "certified machine code mismatch",
            self.compile("badbytes", fail=True, **env),
        )

    def test_no_hit_object_identity(self):
        work = self.root / "identity"
        work.mkdir()
        source = work / "noop.rs"
        source.write_text(
            "#[no_mangle] pub fn offset(x:u64)->u64 { x.wrapping_add(1) }"
        )
        args = [
            "rustc",
            "--crate-name",
            "noop",
            "--crate-type",
            "lib",
            source,
            "--out-dir",
            work,
            "-Ctarget-cpu=native",
            "-Copt-level=3",
            "-Cembed-bitcode=no",
            "-Ccodegen-units=1",
        ]
        subprocess.run(args, check=True)
        lib = work / "libnoop.rlib"
        member = next(
            n
            for n in subprocess.check_output(["ar", "t", lib], text=True).splitlines()
            if n.endswith(".rcgu.o")
        )
        original = subprocess.check_output(["ar", "p", lib, member])
        env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")}
        env.update(
            PARE_ENABLE="1",
            PARE_MODE="ir",
            PARE_SIMD="0",
            PARE_BCE="0",
            PARE_X86OPT="0",
            PARE_STRICT="1",
            PARE_LOOPSYNTH="1",
            PARE_PYTHON=sys.executable,
        )
        subprocess.run([self.wrapper, *args], env=env, check=True)
        self.assertEqual(original, subprocess.check_output(["ar", "p", lib, member]))
        report = json.loads((work / "noop.pare-ir.json").read_bytes())
        self.assertEqual(report["modules"][0]["compile_ns"], 0)

    def test_disabled(self):
        exe, sites, leaves = self.compile("disabled", PARE_LOOPSYNTH="0")
        self.assertFalse(sites or leaves)
        subprocess.run([exe, "64"], check=True)


def run_length(n):
    def test(self):
        exe, sites, leaves = self.compile(f"length-{n}", CASE_LENGTH=str(n))
        self.assertTrue(sites and leaves)
        subprocess.run([exe, "compiled"], check=True)

    return test


def feature_test(feature):
    def test(self):
        exe, sites, leaves = self.compile(feature, "-Ctarget-feature=-" + feature)
        family = "adx_" if feature in ("bmi2", "adx") else "avx2_"
        self.assertFalse(any(s["family"].startswith(family) for s in sites))
        self.assertFalse(any(k.startswith("__pare_ls_" + family) for k in leaves))
        asm = subprocess.check_output(
            [
                "objdump",
                "-d",
                "--disassemble=" + ("mac" if family == "adx_" else "all"),
                exe,
            ],
            text=True,
        )
        self.assertNotRegex(
            asm, r"\b(?:adcx|adox)\b" if family == "adx_" else r"\bvpshufb[^\n]*%ymm"
        )
        subprocess.run([exe, "65"], check=True)

    return test


def lto_test(mode):
    def test(self):
        exe, sites, leaves = self.compile(mode, "-Clto=" + mode, "-Cembed-bitcode=yes")
        self.assertTrue(sites and leaves)
        subprocess.run([exe, "128"], check=True)

    return test


for length in LENGTHS:
    setattr(Live, f"test_len_{length:04}", run_length(length))
for feature in ("avx2", "bmi1", "adx", "bmi2"):
    setattr(Live, "test_without_" + feature, feature_test(feature))
for mode in ("thin", "fat"):
    setattr(Live, "test_" + mode, lto_test(mode))

if __name__ == "__main__":
    unittest.main(verbosity=2)
