"""Native reference, boundary tests, and fresh linked-certificate replay."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_wave7_rattle as wave


def harness(kind):
    return (
        HARNESS.replace("@SIZE@", str(wave.SIZE.get(kind, 0)))
        .replace(
            "@DELIM_TEST@",
            "assert_eq!(unsafe { f(all.as_ptr(), all.len(), b) }, b as usize);" if kind == wave.DELIM else "",
        )
        .replace("@COUNT@", str(kind == wave.COUNT).lower())
        .replace("@ARG@", "u8" if kind == wave.DELIM else "*const u8")
        .replace("@KEY@", "0x26" if kind == wave.DELIM else "t.as_ptr()")
    )


HARNESS = r"""
const SIZE: usize = @SIZE@;
const COUNT: bool = @COUNT@;
type Leaf = unsafe extern "C" fn(*const u8, usize, @ARG@) -> usize;

fn call(f: Leaf, src: &[u8], t: &[u8]) -> usize {
    assert_eq!(t.len(), SIZE);
    unsafe { f(src.as_ptr(), src.len(), @KEY@) }
}

fn hit(b: u8, t: &[u8]) -> bool {
    if SIZE == 0 { return b == 0x26; }
    t.chunks_exact(32).any(|row| row[(b & 15) as usize] & row[16 + (b >> 4) as usize] != 0)
}

fn reference(src: &[u8], t: &[u8]) -> usize {
    if COUNT { src.iter().filter(|&&b| hit(b, t)).count() }
    else { src.iter().position(|&b| hit(b, t)).unwrap_or(src.len()) }
}

fn table(plane: usize, byte: u8) -> [u8; SIZE] {
    let mut t = [0; SIZE];
    if SIZE != 0 {
        t[plane + (byte & 15) as usize] = 128;
        t[plane + 16 + (byte >> 4) as usize] = 128;
    }
    t
}

fn guards(f: Leaf) {
    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        fn mprotect(p: *mut u8, n: usize, prot: i32) -> i32;
        fn munmap(p: *mut u8, n: usize) -> i32;
    }
    unsafe {
        let n = getpagesize() as usize;
        let base = mmap(std::ptr::null_mut(), 5*n, 0, 0x22, -1, 0);
        assert_ne!(base as isize, -1);
        let (p, q) = (base.add(n), base.add(3*n));
        assert_eq!(mprotect(p, n, 1), 0);
        assert_eq!(mprotect(q, n, 1), 0);
        for len in 0..=260 {
            for src in [p, p.add(n-len)] {
                for lut in [q, q.add(n-SIZE)] {
                    let t = std::slice::from_raw_parts(lut, SIZE);
                    assert_eq!(f(src, len, @KEY@), if COUNT { 0 } else { len });
                }
            }
        }
        assert_eq!(munmap(base, 5*n), 0);
    }
}

fn differential(f: Leaf) {
    guards(f);
    let mut data = [0x41; 324];
    for offset in 0..64 {
        let plane = if SIZE == 64 && offset & 1 == 1 { 32 } else { 0 };
        let mut lut = [0; SIZE+64];
        let start = (offset*13)%64;
        let t = &mut lut[start..start+SIZE];
        t.copy_from_slice(&table(plane, 0x26));
        for n in 0..=260 {
            let a = &mut data[offset..offset+n];
            assert_eq!(call(f, a, t), if COUNT { 0 } else { n });
            for j in 0..n {
                a[j] = 0x26;
                assert_eq!(call(f, a, t), if COUNT { 1 } else { j }, "n={n} j={j} off={offset}");
                a[j] = 0x41;
            }
            a.fill(0x26);
            assert_eq!(call(f, a, t), if COUNT { n } else { 0 });
            a.fill(0x41);
        }
    }
    for n in (0..=512).chain([8191, 8192, 8193, 65536, 4194304]) {
        let a: Vec<_> = words(n, 7+n as u64).iter().map(|v| *v as u8).collect();
        let mut t = [0; SIZE];
        for (x, v) in t.iter_mut().zip(words(SIZE, 451+n as u64)) { *x = v as u8; }
        for m in [255, 1, 0] {
            for b in &mut t { *b &= m; }
            assert_eq!(call(f, &a, &t), reference(&a, &t));
        }
    }
    let all: Vec<_> = (0u8..=255).collect();
    for b in 0..=255 {
        for plane in (0..SIZE).step_by(32) {
            assert_eq!(call(f, &all, &table(plane, b)), if COUNT { 1 } else { b as usize });
        }
        @DELIM_TEST@
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(a: &[u8]) -> usize {
    static TABLE: [bool; 256] = {
        let mut t = [false; 256];
        let mut i = 0;
        while i < 256 { t[i] = i < 32 || i == 38 || i == 60 || i == 127; i += 1; }
        t
    };
    a.iter().position(|&b| TABLE[b as usize]).unwrap_or(a.len())
}

fn main() {
    differential(KERNEL);
    println!("differential=passed");
}
"""


class Wave7Test(unittest.TestCase):
    def test_replay(self):
        # Rebuild all three from empty directories, including all mutation
        # replays. Never use a timing report or cached winner as a proof.
        certs = wave.archive.checked()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "wave7"
            for cert in wave.run(root):
                self.assertEqual(cert["axioms"], [])
                if cert["cert_key"] == "bytes:" + wave.COUNT:
                    self.assertEqual(cert, certs[cert["cert_key"]])
                else:
                    # Early-exit searches are superseded in the live archive by Wave 10 page-safe certs.
                    self.assertEqual(certs[cert["cert_key"]]["axioms"], [])

    def test_loops(self):
        from iced_x86 import Decoder, Mnemonic

        for k in wave.KINDS:
            with self.subTest(kind=k):
                code = bytes.fromhex(wave.archive.checked()["bytes:" + k]["bytes_hex"])
                if k != wave.COUNT:
                    # Superseded by Wave 10 aligned-32B page-safe certs (tested in test_pare_s1_soundness.py).
                    start, data = wave.tune.loop(code, 32)
                    body = list(Decoder(64, data, ip=start))
                    self.assertEqual(body[-1].near_branch_target, start)
                    self.assertIn(Mnemonic.VPSHUFB, [i.mnemonic for i in body])
                    continue
                start, data = wave.tune.loop(code, 32)
                body = list(Decoder(64, data, ip=start))
                self.assertEqual(body[-1].near_branch_target, start)
                names = [i.mnemonic for i in body]
                self.assertEqual(names.count(Mnemonic.VPMOVMSKB), 1)
                self.assertEqual(names.count(Mnemonic.VPCMPEQB), 1)
                if k == wave.COUNT:
                    self.assertIn(Mnemonic.POPCNT, names)
                else:
                    self.assertEqual(names.count(Mnemonic.VPSHUFB), 4 if k == wave.ONE else 8)
                    prefix = list(Decoder(64, code))
                    short = next(i.near_branch_target for i in prefix if i.is_jcc_short_or_near)
                    tail = [i for i in prefix if i.ip >= short]
                    self.assertIn(Mnemonic.VPSHUFB, [i.mnemonic for i in tail])
                    self.assertFalse(any("ymm" in str(i) or i.mnemonic == Mnemonic.VZEROUPPER for i in tail))
        with self.assertRaises(ValueError):
            wave.tune.loop(b"\xc3", 32)

    def test_uiCA(self):
        # Use the archived loop so this also exercises the nonzero alignment.
        cert = wave.archive.checked()["bytes:" + wave.COUNT]
        model = wave.tune.model(wave.tune.Candidate("count", bytes.fromhex(cert["bytes_hex"]), 32))
        self.assertGreater(model["offset"], 0)
        self.assertEqual(set(model["uica"]), {"RKL", "ICL", "SKL"})
        for prediction in model["uica"].values():
            self.assertGreater(prediction["cycles"], 0)
            self.assertEqual(prediction["cycles"], prediction["cycles_per_32"])
            self.assertTrue(prediction["uops_per_iter"])

    def test_gate(self):
        from unittest.mock import patch
        from types import SimpleNamespace

        tune = wave.tune
        blob = tune.Candidate("untested", b"\xc3", 32)
        for count in (7, 8):
            # Eight names attached to the same semantic edit still count once.
            edits = [(str(j), "proof", "a", "b") for j in range(count)]
            with self.assertRaises(ValueError):
                tune.certify(None, "bytes", "bad", SimpleNamespace(mutations=lambda _: edits), blob)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / wave.ONE
            d.mkdir()
            (d / "verification.json").write_text('{"controls":[]}')
            with patch.object(tune.wave4, "verify"), patch.object(
                tune.wave4, "harvest", return_value={"bytes_sha256": "0" * 64}
            ):
                with self.assertRaisesRegex(ValueError, "does not cover"):
                    tune.certify(root, "bytes", wave.ONE, wave, blob)

    def test_paired_policy(self):
        rows = {n: dict(speedup=1.2, wins=21) for n in wave.tune.LENGTHS}
        data = dict(cpu=0, rounds=21, paired={"test": rows})
        self.assertTrue(wave.tune.improves(data, "test"))
        rows[256] = dict(speedup=0.99, wins=1)
        self.assertFalse(wave.tune.improves(data, "test"))
        self.assertFalse(wave.tune.improves(data, "test", (16,)))
        del rows[256]
        self.assertFalse(wave.tune.improves(data, "test", (16,)))


if __name__ == "__main__":
    unittest.main()
