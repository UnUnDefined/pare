"""Rust -> optimized LLVM 23 -> verified groups -> ELF. Requires Linux x86-64."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pare_cargo_wrap import ROOT, build_wrapper
from pare_x86_cegis_vec import cegis_synth, proof, smt_verify
from pare_x86_cegis_vec.ir_rewrite import rewrite
from unittest.mock import patch

WRAPPER = ROOT / "tools/pare_x86_cegis_vec/bin/pare-rustc"
LENGTHS = (0, 1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 128, 1024, 4096)
# Keep unit recurrences available for the positive map/count controls.
SCALAR = [
    "-Cno-vectorize-loops",
    "-Cno-vectorize-slp",
    "-Cllvm-args=-unroll-runtime=false",
    "-Cllvm-args=-unroll-threshold=0",
]
RUST = r"""
use std::hint::black_box as bb;
static TABLE:[u8;256]=[LUT_VALUES];
#[inline(never)] #[no_mangle]
pub unsafe fn scan(p:*const u8,n:usize)->usize {
    let mut i=0;while i<n { let c=*p.add(i);if c==128||c==34||c<32 {break} i+=1; } i
}
#[inline(never)] #[no_mangle]
pub unsafe fn lookup(p:*const u8,n:usize)->usize {
    let mut i=0;while i<n {if TABLE[*p.add(i) as usize]!=0 {break} i+=1;}i
}
#[inline(never)] #[no_mangle]
pub fn all(p:&[u8])->bool {p.iter().all(|&b|b<128)}
#[inline(never)] #[no_mangle]
pub fn eq(p:&[u8],x:u8)->usize {p.iter().position(|&b|b==x).unwrap_or(p.len())}
#[inline(never)] #[no_mangle]
pub fn ne(p:&[u8],x:u8)->usize {p.iter().position(|&b|b!=x).unwrap_or(p.len())}
#[inline(never)] #[no_mangle]
pub unsafe fn findptr(p:*const u8,n:usize)->*const u8 {
    let mut i=0;while i<n {if *p.add(i)==60 {break}i+=1;}p.add(i)
}
#[inline(never)] #[no_mangle]
pub unsafe fn copy(p:*const u8,d:*mut u8,n:usize)->usize {
    let mut i=0;while i<n {let c=*p.add(i);if c==128||c==34||c<32 {break} *d.add(i)=c;i+=1;}i
}
#[inline(never)] #[no_mangle]
pub unsafe fn copy_eq(p:*const u8,d:*mut u8,n:usize)->usize {
    let mut i=0;while i<n {let c=*p.add(i);if c==34 {break} *d.add(i)=c;i+=1;}i
}
#[inline(never)] #[no_mangle]
pub fn either(s:&[u8])->usize {s.iter().position(|&b|b==34||b==10).unwrap_or(s.len())}
#[inline(never)] #[no_mangle]
pub unsafe fn before(p:*const u8,d:*mut u8,n:usize)->usize {
    let mut i=0;while i<n {let c=*p.add(i);*d.add(i)=c;if c==34 {break} i+=1;}i
}
#[inline(never)] #[no_mangle]
pub unsafe fn count(p:*const u8,n:usize)->usize {
    let mut i=0;let mut x=0;while i<n {x+=(*p.add(i)==34) as usize;i+=1;}x
}
#[inline(never)] #[no_mangle]
pub unsafe fn chars(p:*const u8,n:usize)->usize {
    let mut i=0;let mut x=0;while i<n {x+=(*p.add(i)&192!=128) as usize;i+=1;}x
}
macro_rules! map {
    ($name:ident,$op:expr) => {
        #[inline(never)] #[no_mangle]
        pub unsafe fn $name(p:*const u8,d:*mut u8,n:usize){
            let mut i=0;while i<n {let c=*p.add(i);*d.add(i)=($op)(c);i+=1;}
        }
    }
}
map!(lower,|b:u8|b.to_ascii_lowercase());
map!(flip,|b:u8|b^123);
map!(mask,|b:u8|b&31);
map!(reverse,|b:u8|b.reverse_bits());

unsafe fn pages(){
    extern "C"{
        fn mmap(p:*mut u8,n:usize,prot:i32,flags:i32,fd:i32,off:i64)->*mut u8;
        fn mprotect(p:*mut u8,n:usize,prot:i32)->i32;
        fn munmap(p:*mut u8,n:usize)->i32;
    }
    let region=||{
        let p=mmap(std::ptr::null_mut(),8192,3,0x22,-1,0);
        assert_ne!(p as isize,-1);
        assert_eq!(mprotect(p.add(4096),4096,0),0);p
    };
    let p=region();let d=region();
    // pad=0 ends exactly on PROT_NONE. Vary the distance to the guard
    // independently of length to exercise every start address mod 64.
    for n in 0..=130usize {
        for pad in 0..64usize {
            let s=p.add(4096-n-pad); let t=d.add(4096-n-pad);
            s.write_bytes(65,n); s.add(n).write_bytes(34,pad);
            t.write_bytes(99,n+pad);
            let input=bb(std::slice::from_raw_parts(s,n));
            assert_eq!(eq(input,34),n);
            assert_eq!(ne(input,65),n);
            assert_eq!(either(input),n);
            assert!(all(input));
            assert_eq!(lookup(s,n),n);
            assert_eq!(count(s,n),0);
            assert_eq!(copy_eq(s,t,n),n);
            assert_eq!(std::slice::from_raw_parts(t,n),input);
            flip(s,t,n);
            assert!(std::slice::from_raw_parts(t,n).iter().all(|&b|b==(65^123)));
            assert!(std::slice::from_raw_parts(t.add(n),pad).iter().all(|&b|b==99));
            if n>0 {
                let k=(pad*17+n-1)%n;
                *s.add(k)=34;
                if k+1<n {*s.add(k+1)=35;} // subtraction borrow into a neighbour
                let input=bb(std::slice::from_raw_parts(s,n));
                assert_eq!(eq(input,34),k);
                assert_eq!(ne(input,65),k);
                assert_eq!(either(input),k);
                assert_eq!(count(s,n),1);
                t.write_bytes(99,n);
                assert_eq!(copy_eq(s,t,n),k);
                assert!(std::slice::from_raw_parts(t.add(k),n+pad-k).iter().all(|&b|b==99));
                // The scalar prefix is writable, the stopping byte is not.
                let just=d.add(4096-k);
                assert_eq!(copy_eq(s,just,n),k);
                assert_eq!(copy_eq(s,just,1usize<<40),k);
            }
        }
    }
    for offset in 0..4096 {
        let n=4096-offset;
        let s=p.add(offset);let t=d.add(offset);
        s.write_bytes(65,n);t.write_bytes(0,n);
        assert_eq!(scan(s,n),n);assert_eq!(copy(s,t,n),n);
        assert_eq!(std::slice::from_raw_parts(s,n),std::slice::from_raw_parts(t,n));
        let stop=n/2;*s.add(stop)=128;t.write_bytes(0,n);
        assert_eq!(scan(s,n),stop);assert_eq!(copy(s,t,n),stop);
        assert_eq!(*t.add(stop),0);
    }
    assert_eq!(munmap(p,8192),0);assert_eq!(munmap(d,8192),0);
}
unsafe fn overlap(n:usize,src:usize,dst:usize,is_copy:bool){
    let mut v:Vec<u8>=(0..=n).map(|i|65+(i%24) as u8).collect();
    if n>1 {v[n/2]=34;}
    let mut expected=v.clone();
    let mut m=0;
    while m<n {
        let b=bb(expected[src+m]);
        if is_copy && b==34 {break}
        expected[dst+m]=if is_copy {b}else{b^123};
        m+=1;
    }
    let p=v.as_mut_ptr();
    if is_copy {assert_eq!(copy(p.add(src),p.add(dst),n),m)}
    else {flip(p.add(src),p.add(dst),n)}
    assert_eq!(v,expected);
}
unsafe fn check(n:usize){
    for x in 0..=255u8 {
        let mut v=vec![65;n];
        let pos=if n==0 {0} else {(x as usize*17+31)%n};
        if n>0 {v[pos]=x;}
        let s=bb(&v[..]);let p=s.as_ptr();
        let mut d=vec![99;n];let t=d.as_mut_ptr();
        let first=|cond:bool|if cond {pos}else{n};
        let stop=first(x<32||x==34||x==128);
        assert_eq!(scan(p,n),stop);
        assert_eq!(lookup(p,n),first(TABLE[x as usize]!=0));
        assert_eq!(findptr(p,n),p.add(first(x==60)));
        assert_eq!(all(s),n==0||x<128);
        assert_eq!(eq(s,x),if x==65 {0}else{pos});
        assert_eq!(ne(s,65),first(x!=65));
        assert_eq!(count(p,n),(n>0 && x==34) as usize);
        assert_eq!(chars(p,n),n-(n>0 && x&192==128) as usize);
        assert_eq!(copy(p,t,n),stop);
        assert_eq!(&d[..stop],&s[..stop]);assert!(d[stop..].iter().all(|b|*b==99));
        assert_eq!(before(p,t,n),first(x==34));
        if n>0 {assert_eq!(d[pos],x)}
        lower(p,t,n);for i in 0..n {assert_eq!(d[i],bb(s[i]).to_ascii_lowercase())}
        flip(p,t,n);for i in 0..n {assert_eq!(d[i],bb(s[i])^123)}
        mask(p,t,n);for i in 0..n {assert_eq!(d[i],bb(s[i])&31)}
        reverse(p,t,n);for i in 0..n {assert_eq!(d[i],bb(s[i]).reverse_bits())}
    }
}
fn main(){unsafe{
    let a=std::env::args().nth(1).unwrap();
    if a=="pages" {pages()}
    else if a.starts_with("overlap") {
        for n in [31,32,63,64,65,128,4096] {
            overlap(n,a.contains("src") as usize,a.contains("dst") as usize,a.contains("copy"));
        }
    }else{check(a.parse().unwrap())}
}}
""".replace(
    "LUT_VALUES", ",".join(str(int((i * 73 + 19) % 31 < 5 and i != 65)) for i in range(256))
)


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_wrapper()
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "target")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.cache = cls.root / "cache"
        cls.exe, cls.mods, cls.leaves = cls.compile("positive")
        cls.sites = {s["function"]: s for m in cls.mods for s in m["cegis_vec_sites"]}

    @classmethod
    def compile(cls, name, *, src=RUST, flags=SCALAR, extra=(), fail=False, **env):
        folder = cls.root / name
        folder.mkdir()
        source = folder / "case.rs"
        source.write_text(src)
        exe = folder / "case"
        settings = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")}
        settings.update(
            PARE_PYTHON=sys.executable,
            PARE_CACHE=str(cls.cache),
            PARE_STRICT="1",
            PARE_SIMD="0",
            PARE_BCE="0",
            PARE_CEGIS_VEC="1",
            PARE_CRATES="case",
        )
        settings.update(env)
        settings = {k: v for k, v in settings.items() if v is not None}
        result = sp.run(
            [
                WRAPPER,
                "rustc",
                "--crate-name",
                "case",
                "-O",
                "-Ctarget-cpu=native",
                "-Ccodegen-units=1",
                *flags,
                *extra,
                source,
                "-o",
                exe,
            ],
            env=settings,
            capture_output=True,
            text=True,
        )
        if fail:
            if not result.returncode or "CEGIS" not in result.stderr:
                raise AssertionError(result.stderr[-3000:])
            return
        if result.returncode:
            raise AssertionError(result.stderr[-4000:])
        mods = json.loads(Path(str(exe) + ".pare-ir.json").read_text())["modules"]
        lock = json.loads(Path(str(exe) + ".pare-lock.json").read_text())
        if sha256(exe.read_bytes()).hexdigest() != lock["binary_sha256"]:
            raise AssertionError("wrong ELF hash")
        return exe, mods, lock["leaves"]

    def test_guard_pages(self):
        sp.run([self.exe, "pages"], check=True)

    def test_inline_dispatch_and_assembly(self):
        self.assertEqual(self.sites["copy_eq"]["inline_widths"], [8, 16])
        for fn in ("eq", "ne", "either", "all", "count"):
            site = self.sites[fn]
            self.assertEqual(site["inline_widths"], [8, 16])
            self.assertEqual(site["threshold"], 8)
            self.assertEqual(site["leaf_threshold"], 64)
            self.assertEqual(site["inline_antt"]["axioms"], "none")
        for fn in ("lower", "reverse", "flip", "mask", "copy", "lookup", "chars"):
            self.assertIn(16, self.sites[fn]["inline_widths"])
        self.assertIn("ssse3", self.sites["lookup"]["inline_features"])
        text = Path(self.mods[0]["ir"]).with_suffix(".pare-cv.ll").read_text()
        self.assertIn("llvm.x86.ssse3.pshuf.b.128", text)
        for intrinsic in ("ctpop.i32", "cttz.i32", "cttz.i64", "x86.sse2.pmovmskb.128"):
            self.assertIn("@llvm." + intrinsic, text)
        self.assertTrue(self.sites["eq"]["direct_index"])
        self.assertEqual(self.sites["eq"]["scalar_unroll"], 7)
        # Neither a mutated live-out nor an unreachable vector arm may
        # reuse the fast return just because the body is the same.
        original = Path(self.mods[0]["ir"]).read_text()
        signature, body = re.split(r"^define [^\n]*@eq\(", original, maxsplit=1, flags=re.M)[
            1
        ].split("{\n", 1)
        function = body.split("\n}", 1)[0]
        renamed = re.sub(
            r"= phi i64 \[ (%[^, ]+), %([^ ]+) \], \[ 0, %start \],",
            r"= phi i64 [ 0, %\2 ], [ 0, %start ],",
            function,
            count=1,
        )
        self.assertNotEqual(renamed, function)
        small = re.sub(r"range\(i64 0, -?\d+\)", "range(i64 0, 8)", signature)
        self.assertNotEqual(small, signature)
        with patch.dict(os.environ, PARE_CACHE=str(self.cache)):
            changed = rewrite(original.replace(function, renamed, 1))[1]
            self.assertFalse(any(s.get("direct_index") for s in changed if s["function"] == "eq"))
            changed = rewrite(original.replace("@eq(" + signature, "@eq(" + small, 1))[1]
            self.assertNotIn("eq", [s["function"] for s in changed])
        for fn in ("eq", "either"):
            asm = sp.check_output(["objdump", "-d", "--disassemble=" + fn, self.exe], text=True)
            self.assertIn("pmovmskb", asm)
            self.assertNotRegex(asm, r"\b(?:callq?|pushq?|popq?|vzeroupper)\b")
        # baseline IR through the actual wrapper, without any machine leaf
        exe, mods, leaves = self.compile("baseline", extra=["-Ctarget-cpu=x86-64"])
        self.assertFalse(leaves)
        sites = {s["function"]: s for m in mods for s in m["cegis_vec_sites"]}
        self.assertEqual(sites["eq"]["inline_widths"], [8, 16])
        self.assertNotIn("lookup", sites)
        asm = sp.check_output(["objdump", "-d", "--disassemble=eq", exe], text=True)
        self.assertIn("pmovmskb", asm)
        self.assertNotRegex(asm, r"\b(?:callq?|vzeroupper|v?pshufb)\b")
        sp.run([exe, "pages"], check=True)

    def test_store_before_exit(self):
        self.assertNotIn("before", self.sites)
        sp.run([self.exe, "128"], check=True)

    def test_linked_hashes(self):
        data = self.exe.read_bytes()
        symbols = sp.check_output(["nm", "--defined-only", self.exe], text=True)
        self.assertTrue(self.leaves)
        for key, leaf in self.leaves.items():
            self.assertIn(key, symbols)
            proof = leaf["cegis_vec"]
            start = leaf["offset"]
            self.assertEqual(
                sha256(data[start : start + leaf["size"]]).hexdigest(), proof["sha256"]
            )
            self.assertEqual(proof["antt"]["axioms"], "none")
            self.assertEqual(proof["machine"], dict(bitwuzla="unsat", z3="unsat", length=32))
        for m in self.mods:
            self.assertEqual(len(m["cegis_vec_object_sha256"]), 64)
            self.assertEqual(
                m["cegis_vec_sha256"],
                sha256(Path(m["ir"]).with_suffix(".pare-cv.ll").read_bytes()).hexdigest(),
            )

    def test_auto(self):
        exe, mods, leaves = self.compile("auto", PARE_CEGIS_VEC=None, PARE_AUTO="1", PARE_SIMD=None)
        self.assertTrue(leaves)
        for m in mods:
            self.assertIn("loopsynth_sites", m)
            self.assertTrue(m["cegis_vec_sites"])
            self.assertTrue(all(k["cache_hit"] for k in m["cegis_vec_kernels"]))
            cv = {(s["function"], s["header"]) for s in m["cegis_vec_sites"]}
            self.assertFalse(
                cv.intersection((s["function"], s["header"]) for s in m["loopsynth_sites"])
            )
        sp.run([exe, "1024"], check=True)

    def test_already_vectorized(self):
        exe, mods, _ = self.compile("vectorized", flags=[])
        text = Path(mods[0]["ir"]).read_text()
        self.assertIn(" x i8>", text.split("@reverse(", 1)[1].split("\n}", 1)[0])
        self.assertNotIn("reverse", [s["function"] for m in mods for s in m["cegis_vec_sites"]])
        sp.run([exe, "1024"], check=True)

    def test_no_hit_identity(self):
        source = 'fn main(){println!("hello")}'
        exe, mods, leaves = self.compile("identity", src=source, flags=[])
        self.assertFalse(leaves)
        self.assertFalse(any(m["compile_ns"] for m in mods))
        native = exe.with_name("native")
        sp.run(
            [
                "rustc",
                "--crate-name",
                "case",
                "-O",
                "-Ctarget-cpu=native",
                "-Ccodegen-units=1",
                exe.with_suffix(".rs"),
                "-o",
                native,
            ],
            check=True,
        )
        self.assertEqual(
            sha256(native.read_bytes()).hexdigest(), sha256(exe.read_bytes()).hexdigest()
        )

    def test_corrupt_certificate(self):
        path = self.cache / "cegis_vec" / (self.sites["scan"]["symbol"] + ".json")
        original = path.read_bytes()
        try:
            path.write_bytes(original.replace(b'"none"', b'"some"'))
            self.compile("corrupt", fail=True)
        finally:
            path.write_bytes(original)

    def test_mutated_elf(self):
        import pare_cert_archive

        binary = self.root / "tampered"
        data = bytearray(self.exe.read_bytes())
        data[next(iter(self.leaves.values()))["offset"]] ^= 1
        binary.write_bytes(data)
        from pare_x86_cegis_vec.proof import linked

        with patch.dict(os.environ, PARE_CACHE=str(self.cache), PARE_STRICT="1"):
            with self.assertRaisesRegex(ValueError, "linked bytes"):
                pare_cert_archive.audit(binary, {c["cert_key"]: c for c in linked(binary)})

    def test_ir_tamper(self):
        path = Path(self.mods[0]["ir"]).with_suffix(".pare-cv.ll")
        bad = self.root / "bad.ll"
        bad.write_bytes(path.read_bytes() + b"\n")
        result = sp.run(
            [
                ROOT / "target/release/pare-llvm",
                "compile-ll",
                bad,
                "--cegis-vec-sha256",
                self.mods[0]["cegis_vec_sha256"],
                "-o",
                self.root / "bad.o",
            ],
            capture_output=True,
        )
        self.assertIn(b"digest mismatch", result.stderr)

    def test_wrong_group_even_with_matching_digest(self):
        data = Path(self.mods[0]["ir"]).with_suffix(".pare-cv.ll").read_bytes()
        tampered, n = re.subn(
            rb"(call (?:void|i64) @__pare_cv_[^\n]*?)i64 32", rb"\g<1>i64 33", data, count=1
        )
        self.assertEqual(n, 1)
        path = self.root / "wrong-size.ll"
        path.write_bytes(tampered)
        result = sp.run(
            [
                ROOT / "target/release/pare-llvm",
                "compile-ll",
                path,
                "--cegis-vec-sha256",
                sha256(tampered).hexdigest(),
                "-o",
                self.root / "wrong.o",
            ],
            capture_output=True,
        )
        self.assertIn(b"32-byte group", result.stderr)

    def test_parallel_cold_miss(self):
        def build(i):
            exe, mods, _ = self.compile(
                f"worker{i}", src=SMALL, flags=[], PARE_CACHE=str(self.root / "parallel")
            )
            sp.run([exe], check=True)
            return [k for m in mods for k in m.get("cegis_vec_kernels", [])]

        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(build, range(3)))
        self.assertTrue(all(len(group) == 1 for group in results))
        self.assertEqual(len({group[0]["certificate_sha256"] for group in results}), 1)
        self.assertEqual(sum(not group[0]["cache_hit"] for group in results), 1)

    def test_single_switch_cargo(self):
        project = self.root / "cargo"
        (project / "src").mkdir(parents=True)
        (project / "Cargo.toml").write_text(
            '[workspace]\n[package]\nname="live"\nversion="0.1.0"\nedition="2021"\n'
        )
        (project / "src/main.rs").write_text(SMALL)
        env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")}
        env.update(
            PATH=str(WRAPPER.parent) + os.pathsep + env["PATH"],
            PARE_AUTO="1",
            PARE_STRICT="1",
            PARE_CACHE=str(self.cache),
            RUSTC_WRAPPER="pare-rustc",
            RUSTFLAGS="-Ctarget-cpu=native",
            CARGO_TARGET_DIR=str(project / "target"),
        )
        sp.run(["cargo", "build", "--offline", "--release"], cwd=project, env=env, check=True)
        sp.run([project / "target/release/live"], check=True)
        self.assertTrue(
            any("__pare_cv_" in p.read_text() for p in project.rglob("*.pare-lock.json"))
        )

    def test_atomic_volatile_and_extra_store(self):
        source = Path(self.mods[0]["ir"]).read_text()
        marker = re.search(r"^define .*?@scan\(", source, re.M)
        head, body = source[: marker.end()], source[marker.end() :]
        loop, rest = body.split("\n}", 1)
        for kind in ("load volatile i8,", "load atomic i8,", "load i8,"):
            if kind == "load i8,":
                changed = loop.replace(
                    "  switch i8", "  store i8 0, ptr %p, align 1\n  switch i8", 1
                )
            elif kind.startswith("load atomic"):
                changed = loop.replace("load i8,", kind, 1).replace(
                    ", align 1", " monotonic, align 1", 1
                )
            else:
                changed = loop.replace("load i8,", kind, 1)
            self.assertNotEqual(changed, loop)
            with patch.dict(os.environ, PARE_CACHE=str(self.cache)):
                _, sites, _, _ = rewrite(head + changed + "\n}" + rest)
            self.assertNotIn("scan", [x["function"] for x in sites])

    def test_hardened_machine_gate_rejects_c1_to_c4_mutants(self):
        from dataclasses import replace

        def mutate(k, old, new, tag):
            self.assertIn(old, k.asm_source)
            asm = k.asm_source.replace(old, new, 1)
            sym = re.search(r"__pare_code_end_(\S+):", k.asm_source).group(1)
            code, offsets = cegis_synth._assemble_kernel(sym, asm)
            return replace(
                k,
                asm_source=asm,
                code_bytes=code,
                code_end=offsets["__pare_code_end_" + sym],
                code_sha256=sha256(code).hexdigest(),
                text_offset_map=offsets,
                symbol="__pare_cv_e2e_mutant_" + tag,
            )

        with patch.dict(os.environ, PARE_CACHE=str(self.root / "c1_c4_mut_cache")):
            k_count = proof.build(
                proof.encode(self.leaves[self.sites["count"]["symbol"]]["cegis_vec"]["spec"]),
                tuple(self.leaves[self.sites["count"]["symbol"]]["cegis_vec"]["features"]),
            )
            k_copy = proof.build(
                proof.encode(self.leaves[self.sites["copy"]["symbol"]]["cegis_vec"]["spec"]),
                tuple(self.leaves[self.sites["copy"]["symbol"]]["cegis_vec"]["features"]),
            )
            k_lookup = proof.build(
                proof.encode(self.leaves[self.sites["lookup"]["symbol"]]["cegis_vec"]["spec"]),
                tuple(self.leaves[self.sites["lookup"]["symbol"]]["cegis_vec"]["features"]),
            )
            zero_line = next(
                ln for ln in k_lookup.asm_source.splitlines()
                if re.fullmatch(r"\s*vpxor (ymm\d+), \1, \1", ln)
            )
            mutants = [
                mutate(k_count, "    xor eax, eax\n", "", "c1_gpr"),
                mutate(k_lookup, zero_line + "\n", "", "c1_ymm"),
                mutate(k_copy, "    cmp byte ptr [r9 + rcx], 0\n", "    cmp byte ptr [r9 + rcx*2], 0\n", "c2_scale"),
                mutate(
                    k_copy,
                    "    movzx ecx, byte ptr [rsi + rax]\n",
                    "    movzx ecx, word ptr [rsi + rax]\n    movzx ecx, cl\n",
                    "c3_width",
                ),
                mutate(k_lookup, "vmovdqu ymm0, [rdi + rax]", "vmovdqa ymm0, [rdi + rax]", "c4_align"),
            ]
            for mut in mutants:
                res = smt_verify.verify_kernel_dual_smt(mut, lengths=(32,), check_aliasing=False)
                self.assertFalse(res.verified, mut.symbol)
                self.assertEqual(res.bitwuzla_status, "sat", mut.symbol)
                self.assertEqual(res.z3_status, "sat", mut.symbol)
                with self.assertRaises(ValueError):
                    proof.certify(mut)
            self.assertEqual(list((self.root / "c1_c4_mut_cache").rglob("*.json")), [])

    def test_c5_worker_crash_isolation_fails_closed_without_caching(self):
        k_scan = proof.build(
            proof.encode(self.leaves[self.sites["scan"]["symbol"]]["cegis_vec"]["spec"]),
            tuple(self.leaves[self.sites["scan"]["symbol"]]["cegis_vec"]["features"]),
        )
        crash_cache = self.root / "c5_crash_cache"
        crash_script = (
            "import os, resource, signal, sys; "
            "resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); "
            "sys.stdin.buffer.read(); "
            f"print({k_scan.code_sha256!r}, flush=True); "
            "os.kill(os.getpid(), signal.SIGSEGV)"
        )
        with patch.dict(os.environ, PARE_CACHE=str(crash_cache)):
            with patch.object(proof, "_machine_worker_cmd", return_value=[sys.executable, "-B", "-c", crash_script]):
                with self.assertRaises(ValueError):
                    proof.certify(k_scan)
        self.assertEqual(list(crash_cache.rglob("*.json")), [])


SMALL = r"""
#[inline(never)] #[no_mangle]
pub fn locate(p:&[u8],x:u8)->usize {p.iter().position(|&b|b==x).unwrap_or(p.len())}
fn main(){let mut v=vec![7;1024];v[407]=9;assert_eq!(locate(std::hint::black_box(&v),9),407);}
"""


COMBINED = SMALL.replace(
    "fn main()",
    r"""
#[inline(never)] #[no_mangle]
pub unsafe fn transfer(p:*const u8,d:*mut u8,n:usize)->usize {
    let mut i=0;while i<n {let c=*p.add(i);if c==128||c==34||c<32 {break} *d.add(i)=c;i+=1;}i
}
fn main()""",
).replace(
    "let mut v=vec![7;1024];",
    """
    let mut out=vec![0;1024];
    let mut input=vec![65;1024];input[641]=34;
    assert_eq!(unsafe{transfer(input.as_ptr(),out.as_mut_ptr(),input.len())},641);
    assert_eq!(out[640],65);assert_eq!(out[641],0);
    let mut v=vec![7;1024];""",
)


def composition(name, extra, settings):
    def test(self):
        src = COMBINED if name == "combined" else SMALL
        exe, mods, leaves = self.compile(name, src=src, flags=[], extra=extra, **settings)
        if name == "combined":
            self.assertTrue(any(m.get("functions_vectorized") for m in mods))
            self.assertNotIn(
                "locate", [s["function"] for m in mods for s in m.get("cegis_vec_sites", [])]
            )
        self.assertTrue(any(m.get("cegis_vec_sites") for m in mods))
        self.assertTrue(any(v.get("cegis_vec") for v in leaves.values()))
        sp.run([exe], check=True)

    return test


for mode in ("thin", "fat"):
    setattr(Live, "test_" + mode, composition(mode, ["-Clto=" + mode], {}))
Live.test_combined = composition(
    "combined", [], dict(PARE_BCE="1", PARE_INLINE_VEC="1", PARE_LOOPSYNTH="1", PARE_X86OPT="1")
)


def positive(name, kind):
    def test(self):
        self.assertIn(name, self.sites)
        site = self.sites[name]
        self.assertEqual(site["kind"], kind)
        self.assertIn(site["symbol"], self.leaves)
        self.assertTrue(all(p["bitwuzla"] == p["z3"] == "unsat" for p in site["proofs"]))

    return test


def runtime(arg):
    def test(self):
        sp.run([self.exe, arg], check=True)

    return test


def missing(feature):
    def test(self):
        exe, mods, leaves = self.compile(
            "without_" + feature, extra=["-Ctarget-feature=-" + feature]
        )
        for m in mods:
            for site in m["cegis_vec_sites"]:
                self.assertNotIn(feature, site["features"])
        for leaf in leaves.values():
            self.assertNotIn(feature, leaf["cegis_vec"]["features"])
        sp.run([exe, "128"], check=True)

    return test


for name in "scan lookup all eq ne findptr copy count chars lower flip mask reverse".split():
    kind = {"copy": "scan_and_copy", "count": "count_match", "chars": "count_match"}.get(
        name, "lane_map" if name in ("lower", "flip", "mask", "reverse") else "scan_until"
    )
    setattr(Live, "test_positive_" + name, positive(name, kind))
for n in LENGTHS:
    setattr(Live, f"test_length_{n:04}", runtime(str(n)))
for mode in ("copy", "map"):
    for direction in ("src", "dst", "same"):
        scenario = "overlap_" + mode + "_" + direction
        setattr(Live, "test_" + scenario, runtime(scenario))
for feat in ("avx2", "bmi1", "popcnt", "gfni"):
    setattr(Live, "test_missing_" + feat, missing(feat))

if __name__ == "__main__":
    unittest.main(verbosity=2)
