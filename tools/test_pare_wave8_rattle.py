"""Linked replay, guard pages, first-hit priority and the CPU-0 harness."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_wave8_rattle as wave
from test_pare_wave7_rattle import HARNESS


def harness(kind):
    wave.abi(kind)
    guards = HARNESS[HARNESS.index("fn guards"):HARNESS.index("fn differential")]
    guards = guards.replace("@KEY@", "38, 60")
    return r"""
const SIZE: usize = 0;
const COUNT: bool = false;
type Leaf = unsafe extern "C" fn(*const u8, usize, u8, u8) -> usize;

#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(a: &[u8], x: u8, y: u8) -> usize {
    a.iter().position(|&b| b == x || b == y).unwrap_or(a.len())
}
""" + guards + r"""
fn differential(f: Leaf) {
    guards(f);
    let mut data = [0u8; 580];
    for offset in 0..64 {
        for n in 0..=260 {
            let a = &mut data[offset..offset+n];
            let scan = |s: &[u8]| unsafe { f(s.as_ptr(), s.len(), 1, 255) };
            assert_eq!(scan(a), n);
            for i in 0..n {
                a[i] = if i%2 == 0 { 1 } else { 255 };
                assert_eq!(scan(a), i);
                a[i] = 0;
            }
        }
    }
    let all: Vec<_> = (0u8..=255).collect();
    for x in 0..=255 {
        for y in 0..=255 {
            assert_eq!(unsafe { f(all.as_ptr(), all.len(), x, y) }, x.min(y) as usize);
        }
    }
    for n in [511,512,513,8191,8192,8193,65536,4194304] {
        let mut a = vec![0; n];
        for pos in [n-1, n-16, n-32, n/2, 31, 0] {
            a[pos] = if pos%2 == 0 { 38 } else { 60 };
            assert_eq!(unsafe { f(a.as_ptr(), n, 38, 60) }, native(&a, 38, 60));
        }
    }
}
fn main() {
    differential(KERNEL);
    println!("differential=passed");
}
"""


def timing():
    from pare_tv.byte_class import synthesize

    return harness(wave.KIND).split("fn main()")[0] + r"""
fn main() {
    let leaves: &[Leaf] = &[@LEAVES@];
    // The first untyped assembly symbol is the archived three-argument LUT leaf.
    let lut: unsafe extern "C" fn(*const u8, usize, *const u8) -> usize =
        unsafe { std::mem::transmute(leaves[0]) };
    let table: [u8; 32] = @TABLE@;
    for &f in &leaves[1..] { differential(f); }
    for n in [@LENGTHS@] {
        let mut storage = vec![65u8; n+64];
        let a = &*aligned(&mut storage, n);
        let reps = (24_000_000/n).clamp(16, 400_000);
        let base = || unsafe { lut(black_box(a.as_ptr()), n, black_box(table.as_ptr())) };
        assert_eq!(base(), n);
        for (i, &f) in leaves.iter().enumerate().skip(1) {
            let test = || unsafe { f(black_box(a.as_ptr()), n, 38, 60) };
            assert_eq!(test(), n);
            time(reps, &mut base.clone());
            time(reps, &mut test.clone());
            print!("{i} {n}");
            for round in 0..@ROUNDS@ {
                let x = || time(reps, &mut base.clone());
                let y = || time(reps, &mut test.clone());
                let (a,b) = if round%2 == 0 { (x(),y()) } else { let b=y(); (x(),b) };
                print!(" {a:.7},{b:.7}");
            }
            println!();
        }
    }
}
""".replace("@TABLE@", str(list(synthesize([38, 60]))))


class Wave8Tests(unittest.TestCase):
    def test_independent_replay(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fresh"
            cert = wave.run(root)
            self.assertEqual(cert["axioms"], [])
            # Superseded in live archive by Wave 10 page-safe aligned-32B cert.
            self.assertEqual(wave.archive.checked()["bytes:" + wave.KIND]["axioms"], [])
            meta = json.loads((root / wave.KIND / "verification.json").read_text())
            controls = meta["controls"]
            self.assertGreaterEqual(len(controls), 11)
            self.assertEqual(len({c["name"] for c in controls}), len(controls))
            self.assertTrue(all(c["both"] == c["proved"] == "TypeMismatch" for c in controls))
            self.assertEqual(meta["symbol_sha256"], cert["bytes_sha256"])

    def test_verified_loop(self):
        from iced_x86 import Decoder, Mnemonic

        cert = wave.archive.checked()["bytes:" + wave.KIND]
        blob = wave.tune.Candidate("inline", bytes.fromhex(cert["bytes_hex"]), 32)
        model = wave.tune.model(blob)
        self.assertEqual(set(model["uica"]), set(wave.tune.ARCHS))
        self.assertTrue(all(x["cycles_per_32"] > 0 for x in model["uica"].values()))
        ops = [i.mnemonic for i in Decoder(64, blob.code)]
        body = [i.mnemonic for i in Decoder(64, bytes.fromhex(model["loop_hex"]))]
        self.assertEqual(ops.count(Mnemonic.VPBROADCASTB), 2)
        self.assertEqual(body.count(Mnemonic.VPCMPEQB), 2)
        self.assertEqual(body.count(Mnemonic.VPMOVMSKB), 1)
        self.assertNotIn(Mnemonic.VPSHUFB, ops)
        self.assertIn(Mnemonic.TZCNT, ops)


if __name__ == "__main__":
    unittest.main()
