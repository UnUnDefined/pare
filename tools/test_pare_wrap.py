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
                lock["leaves"], wrap.audit_binary(Path(lock["binary"]), self.certs, [wrap.ASCII])
            )


if __name__ == "__main__":
    unittest.main()
