"""Check linked bytes, replay both kernels and exercise the seeded scan."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_wave5_rattle as wave


def harness(kind):
    return r"""
#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(dst: &mut [u32], seed: u32) -> u32 {
    let mut acc = seed;
    for x in dst {
        acc = acc.wrapping_add(*x);
        *x = acc;
    }
    acc
}

fn check(data: &[u32], offset: usize, n: usize, seed: u32) {
    let mut want = data.to_vec();
    let mut got = data.to_vec();
    let end = native(&mut want[offset..offset+n], seed);
    let ret = unsafe { KERNEL(got[offset..].as_mut_ptr(), n, seed) };
    assert_eq!(ret, end, "n={n}, offset={offset}, seed={seed}");
    assert_eq!(got, want, "n={n}, offset={offset}, seed={seed}");
}

fn main() {
    assert!(is_x86_feature_detected!("avx2"));
    for n in (0..=513).chain([1023,1024,1025,65535,65536,65537,1048576]) {
        let data: Vec<_> = words(n+32, n as u64 + 91).into_iter().map(|x| x as u32).collect();
        for offset in 1..=16 {
            for seed in [0, 1, 0x80000000, u32::MAX, data[offset-1]] {
                check(&data, offset, n, seed);
            }
        }
        check(&vec![u32::MAX; n+2], 1, n, 1);
    }
    for j in 0..79 {
        let mut data = [0; 81];
        data[j+1] = 1;
        check(&data, 1, 79, u32::MAX);
    }
    println!("differential=passed");
    if !std::env::args().any(|v| v == "--bench") { return; }
    for n in [16,32,64,128,256,257,1024,65536,1048576] {
        let mut storage: Vec<_> = words(n+16, 927).into_iter().map(|x| x as u32).collect();
        let mut other = vec![0; n+16];
        let a = aligned(&mut storage, n);
        let b = aligned(&mut other, n);
        b.copy_from_slice(a);
        let seed = 0xdeadbeef;
        paired("rust", n, || native(black_box(a), black_box(seed)),
               || {
                   let dst = black_box(&mut *b);
                   unsafe { KERNEL(dst.as_mut_ptr(), dst.len(), black_box(seed)) }
               });
        assert_eq!(a, b);
    }
}
"""


class Wave5Test(unittest.TestCase):
    def test_archive(self):
        certs = wave.archive.checked()
        self.assertEqual(list(certs), sorted(certs))
        self.assertEqual(certs[wave.KEY]["abi_sig"], "dst: *mut u32, len: usize, seed: u32 -> u32")
        target = wave.ROOT / "target"
        target.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            root = Path(tmp)
            wave.archive.emit(certs, root / "libpare_certs.a")
            binary = root / "signed"
            subprocess.run([*wave.wave3.FLAGS, "-L", root, "-lstatic=pare_certs",
                            "-o", binary, "-"], check=True, text=True, input=r"""
unsafe extern "C" {
    fn __pare_prefix_sum_u32_seeded(dst: *mut u32, len: usize, seed: u32) -> u32;
}
fn main() {
    let mut data = [i32::MIN, -1, 1, i32::MAX, 1, 0, -2, 2, -1].repeat(33);
    for n in 0..=data.len() {
        let mut expected = data.clone();
        let mut acc = i32::MAX;
        for v in &mut expected[..n] {
            acc = acc.wrapping_add(*v);
            *v = acc;
        }
        let ret = unsafe { __pare_prefix_sum_u32_seeded(data.as_mut_ptr().cast(), n, i32::MAX as u32) };
        assert_eq!(ret as i32, acc);
        assert_eq!(data, expected);
    }
}
""")
            self.assertIn(wave.KEY, wave.archive.audit(binary, certs))
            subprocess.run([binary], check=True)

    def test_replay(self):
        target = wave.ROOT / "target"
        target.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            root = Path(tmp)
            wave.wave4.verify(root, "scan", wave.KIND, wave)
            cert = wave.wave4.harvest(root / wave.KIND, "scan", wave.KIND, wave)
            self.assertEqual(cert, wave.archive.checked()[wave.KEY])
            self.assertGreaterEqual(len(list(wave.mutations(wave.KIND))), 8)


if __name__ == "__main__":
    unittest.main()
