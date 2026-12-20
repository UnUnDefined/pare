"""Offline checks for the wrapper contract and, when present, live OOD artifacts."""

import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import pare_wrap_gen as wrap


class WrapTests(unittest.TestCase):
    def setUp(self):
        (wrap.ROOT / "target").mkdir(exist_ok=True)
        self.certs = wrap.certificates()
        self.entry = {
            "adapter": "ascii",
            "threshold": 256,
            "symbol": "_RNvNtCsTEST_4bstr5ascii20first_non_ascii_byte",
            "certificates": {wrap.ASCII: self.certs[wrap.ASCII]["bytes_sha256"]},
        }

    def test_store_fails_closed_even_for_unused_certificates(self):
        for key, value in [
            ("bytes_hex", "00"),
            ("bytes_sha256", "0" * 64),
            ("axioms", ["assumption"]),
            ("antt_core_sha256", ""),
            ("bytes_len", 0),
        ]:
            store = json.loads(wrap.STORE.read_bytes())
            store["certificates"][0][key] = value
            with tempfile.TemporaryDirectory(dir=wrap.ROOT / "target") as d:
                path = Path(d) / "store.json"
                wrap.save(path, store)
                with self.assertRaises(ValueError):
                    wrap.certificates(path)

    def test_invalid_plan(self):
        wrap.check_entries([self.entry], self.certs)
        for k, v in [
            ("threshold", 0),
            ("threshold", True),
            ("symbol", "_Rbad"),
            ("certificates", {}),
            ("certificates", {wrap.ASCII: "00"}),
            ("symbol", self.entry["symbol"] + ",--other"),
        ]:
            with self.assertRaises(ValueError):
                wrap.check_entries([{**self.entry, k: v}], self.certs)
        with self.assertRaises(ValueError):
            wrap.check_entries([self.entry, self.entry], self.certs)
        wrong = copy.deepcopy(self.certs)
        wrong[wrap.ASCII]["abi_sig"] = "p: *mut u8, len: usize -> usize"
        with self.assertRaises(ValueError):
            wrap.check_entries([self.entry], wrong)

    def test_output_paths(self):
        self.assertEqual(
            wrap.output(["--crate-name", "a", "--out-dir", "out", "-Cextra-filename=-123"]), Path("out/a-123")
        )
        self.assertEqual(wrap.output(["--emit=llvm-ir=x.ll,link=x"]), Path("x"))
        self.assertEqual(wrap.output(["-o", "path with spaces"]), Path("path with spaces"))

    def test_reject_internal_and_wrong_abi(self):
        root = wrap.ROOT.parent / "targets/bstr/src"
        if not root.exists():
            self.skipTest("upstream bstr source required")
        ir = (
            'target triple = "x86_64-unknown-linux-gnu"\n'
            f"define i64 @{self.entry['symbol']}(ptr %p, i64 %n) unnamed_addr {{"
        ).encode()
        self.assertEqual(wrap.discover("bstr", root, ir, self.certs), [self.entry])
        for original, changed in [
            (b"define", b"define internal fastcc"),
            (b"i64 %n", b"i32 %n"),
            (b"x86_64", b"aarch64"),
        ]:
            self.assertEqual(wrap.discover("bstr", root, ir.replace(original, changed), self.certs), [])

    def test_unknown_crate(self):
        """Real cargo library, external consumer, no reviewed names or plan."""
        import os
        import secrets
        import statistics
        import pare_auto
        from pare_cargo_wrap import build_wrapper, environment

        wrapper = build_wrapper()
        suffix = secrets.token_hex(4)
        with tempfile.TemporaryDirectory(dir=wrap.ROOT / "target") as td:
            root = Path(td)
            (root / "src").mkdir()
            (root / "Cargo.toml").write_text(
                '[workspace]\n[package]\nname="unknown_crate"\nversion="0.0.0"\nedition="2021"\n')
            library = """
#[inline(never)] pub fn foo_scan_ID(x:&[u8])->usize {
    x.iter().position(|&b|b>127).unwrap_or(x.len())
}
#[inline(never)] pub fn bar_diff_ID(x:&[u8],y:&[u8])->usize {
    x.iter().zip(y).map(|(a,b)|(a!=b) as usize).sum()
}
#[inline(never)] pub fn baz_prefix_ID(x:&mut[u32]) {
    let mut v=0u32; for p in x {v=v.wrapping_add(*p); *p=v}
}
#[inline(never)] pub fn wrong_ID(x:&[u8])->usize {
    x.iter().position(|&b|b>127).unwrap_or(42)
}
#[inline(never)] pub fn side_effect_ID(x:&[u8])->usize {
    std::hint::black_box(x);
    x.iter().position(|&b|b>127).unwrap_or(x.len())
}
#[inline(never)] pub fn count_ID(x:&[u8],a:u8)->usize {
    x.iter().filter(|&&c|c==a).count()
}
#[inline(never)] pub fn find3_ID(x:&[u8],a:u8,b:u8,c:u8)->usize {
    x.iter().position(|&p| p==a || p==b || p==c).unwrap_or(x.len())
}
#[inline(never)] pub fn find4_ID(x:&[u8],a:u8,b:u8,c:u8,d:u8)->usize {
    x.iter().position(|&p| p==a || p==b || p==c || p==d).unwrap_or(x.len())
}
"""
            checks = ""
            for d in range(1, 5):
                library += f"""#[inline(never)] pub fn stride{d}_ID(s:&mut[u8]) {{
                    for i in {d}..s.len() {{s[i]=s[i].wrapping_add(s[i-{d}])}}
                }}
"""
                checks += f"""
        let mut row=vec![1u8;n]; stride{d}_ID(&mut row);
        for (i,&x) in row.iter().enumerate(){{assert_eq!(x,(i/{d}+1) as u8);}}
"""
            for j, tab in enumerate([*pare_auto.TABLES.values(), pare_auto.TABLES[wrap.REV][:-1] + b"x"]):
                library += f"""#[inline(never)] pub fn reverse{j}_ID(a:&[u8],b:&mut[u8]) {{
                    static T:[u8;256]={list(tab)};
                    for (x,y) in a.iter().rev().zip(b){{*y=T[*x as usize]}}
                }}
"""
                checks += f"""
        let mut dst=vec![0u8;n]; reverse{j}_ID(&s,&mut dst);
        assert_eq!(dst,s.iter().rev().map(|&x|{list(tab)}[x as usize]).collect::<Vec<u8>>());
"""
            consumer = """
use unknown_crate::*;
use std::{hint::black_box,time::Instant};
fn main(){
    for n in [0,1,31,32,40,69,127,128,129,255,256,257,513,4097] {
        let s:Vec<_>=(0..n).map(|i|i as u8).collect();
        assert_eq!(foo_scan_ID(&s),n.min(128));
        assert_eq!(wrong_ID(&s),if n>128 {128}else{42});
        assert_eq!(side_effect_ID(&s),n.min(128));
        assert_eq!(bar_diff_ID(&s,&s),0);
        assert_eq!(bar_diff_ID(&s,&vec![255;n+1]),n-n/256);
        assert_eq!(count_ID(&s,255),n/256);
        assert_eq!(find3_ID(&s,253,252,251),251.min(n));
        assert_eq!(find4_ID(&s,199,173,154,120),120.min(n));
        let mut v=vec![u32::MAX;n]; baz_prefix_ID(&mut v);
        for (i,&x) in v.iter().enumerate(){assert_eq!(x,!(i as u32));}
        CHECKS
    }
    let bytes=vec![65u8;1024*1024];
    let start=Instant::now();
    for _ in 0..48 {assert_eq!(foo_scan_ID(black_box(&bytes)),bytes.len());}
    println!("{}",start.elapsed().as_nanos());
}
"""
            (root / "src/lib.rs").write_text(library.replace("ID", suffix))
            (root / "src/main.rs").write_text(consumer.replace("CHECKS", checks).replace("ID", suffix))
            env = environment(wrapper, root / "wrapped")
            for k in ("PARE_CRATES", "PARE_PLAN", "CARGO_ENCODED_RUSTFLAGS"):
                env.pop(k, None)
            env.update(PARE_AUTO="1", RUSTFLAGS="-Ctarget-cpu=native")
            cmd = ["cargo", "build", "--offline", "--quiet", "--release"]
            subprocess.run(cmd, cwd=root, env=dict(env, PARE_ENABLE="0",
                           CARGO_TARGET_DIR=str(root / "native")), check=True)
            subprocess.run(cmd, cwd=root, env=env, check=True)
            lock_path, = (root / "wrapped").rglob("unknown_crate*.pare-lock.json")
            info = json.loads(lock_path.read_bytes())
            ir, = (root / "wrapped").rglob("unknown_crate-*.ll")
            plan = json.loads(subprocess.check_output(
                ["python3", wrap.ROOT / "tools/pare_wrap_gen.py", "--auto", ir, "-Ctarget-cpu=native"]))
            self.assertEqual(info["entries"], plan["entries"])
            self.assertEqual(len(plan["entries"]), len(pare_auto.INPUTS))
            self.assertEqual(set(info["leaves"]), set(pare_auto.INPUTS))
            self.assertEqual(info["leaves"], wrap.audit_binary(Path(info["binary"]), self.certs, info["leaves"]))
            for bad in ("wrong_", "side_effect_", "reverse2_"):
                self.assertFalse(any(bad in e["symbol"] for e in info["entries"]))
            cpu = os.getenv("BENCH_CPU", str(min(os.sched_getaffinity(0))))
            def elapsed(mode):
                return int(subprocess.check_output(
                    ["taskset", "-c", cpu, root / mode / "release/unknown_crate"]))
            ratios = []
            for i in range(6):
                order = ["native", "wrapped"][::1 if i % 2 else -1]
                times = {mode: elapsed(mode) for mode in order}
                ratios.append(times["native"] / times["wrapped"])
            print(f"unknown_crate ASCII median {statistics.median(ratios):.3f}x")
            self.assertGreater(statistics.median(ratios), 1.0)

    def test_linked_bytes_and_strip(self):
        binary = wrap.ROOT / "target/ood/bstr/run-default/pare"
        if not binary.exists():
            self.skipTest("run the bstr suite first")
        info = wrap.audit_binary(binary, self.certs, [wrap.ASCII])[wrap.ASCII]
        with tempfile.TemporaryDirectory(dir=binary.parent) as d:
            path = Path(d) / "copy"
            data = bytearray(binary.read_bytes())
            data[info["offset"] + 1] ^= 1
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "linked bytes"):
                wrap.audit_binary(path, self.certs, [wrap.ASCII])
            subprocess.run(["strip", "-o", str(path), str(binary)], check=True)
            with self.assertRaisesRegex(ValueError, "symbol table"):
                wrap.audit_binary(path, self.certs, [wrap.ASCII])

    def test_cargo_auto_discovery(self):
        """Exercise a real --test link without target-cpu=native or an explicit plan."""
        from pare_cargo_wrap import build_wrapper, environment

        upstream = wrap.ROOT.parent / "targets/bstr"
        if not upstream.exists():
            self.skipTest("upstream bstr source required")
        wrapper = build_wrapper()
        with tempfile.TemporaryDirectory(dir=wrap.ROOT / "target") as d:
            root = Path(d)
            (root / "src").mkdir()
            (root / "Cargo.toml").write_text(
                '[workspace]\n[package]\nname="probe"\nversion="0.0.0"\nedition="2021"\n'
                f"[dependencies]\nbstr={{path={json.dumps(str(upstream))}}}\n"
            )
            (root / "src/lib.rs").write_text("""
#[test]
fn check() {
    use bstr::ByteSlice;
    for n in [0,1,40,69,128,255,256,257,383,1000,2048,2049,4097] {
        let mut bytes=vec![65u8;n+32];
        for offset in 0..32 {
            let s=&mut bytes[offset..offset+n];
            assert!(ByteSlice::is_ascii(&*s));
            assert_eq!(s.to_str().unwrap().as_bytes(),s);
            for pos in [0,n/2,n.saturating_sub(1)] {
                if n==0 { continue; }
                s[pos]=255;
                assert!(!ByteSlice::is_ascii(&*s));
                assert_eq!(s.to_str().unwrap_err().valid_up_to(),pos);
                s[pos]=65;
            }
        }
    }
}
""")
            env = environment(wrapper, root / "target")
            for k in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "PARE_CRATES", "PARE_PLAN"):
                env.pop(k, None)
            subprocess.run(
                ["cargo", "test", "--quiet", "--release", "--offline"], env=env, cwd=root, check=True
            )
            locks = list(root.rglob("probe-*.pare-lock.json"))
            self.assertEqual(len(locks), 1)
            lock = json.loads(locks[0].read_bytes())
            self.assertEqual({e["adapter"] for e in lock["entries"]}, {"ascii", "validate"})
            self.assertEqual(
                lock["short_leaves"], wrap.audit_binary(Path(lock["binary"]), self.certs, [wrap.ASCII], "_short")
            )
            self.assertEqual(
                lock["leaves"], wrap.audit_binary(Path(lock["binary"]), self.certs, [wrap.ASCII])
            )


if __name__ == "__main__":
    unittest.main()
