"""Replay the seven certificates from fresh projects and compare the TSV bytes."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_wave4_rattle as wave
import test_pare_checked_rattle as checked

SIZES = "[16, 40, 256, 1024, 65536, 4194304]"


def harness(kind):
    if kind in wave.SUMS:
        return SUM.replace("TYPE", kind.split("_")[1]).replace("SIZES", SIZES)
    op, ty = kind.split("_")
    return (checked.RUST.replace("TYPE", ty)
            .replace("OP", "checked_" + op)
            .replace("FAIL", "(T::MIN, 1)" if op == "sub" else "(T::MAX, 1)")
            .replace("[1024,65536]", SIZES))


SUM = r"""
type T = TYPE;

#[inline(never)]
#[unsafe(no_mangle)]
pub fn native(a: &[T]) -> T {
    a.iter().copied().fold(0, T::wrapping_add)
}

fn check(a: &[T]) {
    let expected = a.iter().map(|&x| x as u128).sum::<u128>() as T;
    assert_eq!(native(a), expected);
    assert_eq!(unsafe {KERNEL(a.as_ptr(), a.len())}, expected);
}

fn main() {
    assert!(is_x86_feature_detected!("avx2"));
    for n in 0..=513 {
        let x = words(n+16, n as u64 + 77).into_iter().map(|x| x as T).collect::<Vec<_>>();
        check(&x[n%16..][..n]);
        check(&vec![T::MAX; n]);
        let mut y = vec![0;n];
        for j in 0..n.min(65) {
            y[j] = (T::MAX >> 1) + 1;
            check(&y);
            y[j] = 0;
        }
    }
    println!("differential=passed");
    if !std::env::args().any(|v| v=="--bench") {return;}
    for n in SIZES {
        let mut x = words(n+16, 927).into_iter().map(|x| x as T).collect::<Vec<_>>();
        let a = &*aligned(&mut x, n);
        check(a);
        paired("rust", n, || native(black_box(a)),
               || unsafe { KERNEL(black_box(a.as_ptr()), black_box(n)) });
    }
}
"""


class Wave4Test(unittest.TestCase):
    def test_manifest(self):
        keys = [f"{f}:{k}" for f, k, _ in wave.families()]
        self.assertEqual(len(set(keys)), 7)
        rows = wave.STORE.read_text().splitlines()
        for key, kind in zip(keys, wave.KINDS):
            with self.subTest(key=key):
                row, = [r.split("\t") for r in rows if r.startswith(key + "\t")]
                self.assertEqual(row[3], wave.abi(kind))
                self.assertGreaterEqual(len(list(wave.mutations(kind))), 6)

    def test_replay(self):
        target = wave.ROOT / "target"
        target.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            root = Path(tmp)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda row: wave.verify(root, *row), wave.families()))
            self.assertEqual(wave.export(root), wave.STORE.read_text())
            with self.assertRaisesRegex(ValueError, "object bytes differ"):
                wave.check_object(root / wave.KINDS[0], b"")


if __name__ == "__main__":
    unittest.main()
