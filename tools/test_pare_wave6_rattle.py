"""Replay the linked proofs, negative controls and native differential tests."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_wave6_rattle as wave


def harness(kind):
    return HARNESS.replace("WIDTH", str(wave.SIZE[kind]))


HARNESS = r"""
const N: usize = WIDTH;

const fn special(b: u8) -> bool {
    b < 32 || b == b'<' || b == b'&' || b == 127
}

static TABLE: [u8; 256] = {
    let mut out = [0; 256];
    let mut i = 0;
    while i < 256 { out[i] = special(i as u8) as u8; i += 1; }
    out
};

#[inline(never)]
#[unsafe(no_mangle)]
pub fn native(src: &[u8]) -> usize {
    src.iter().position(|&b| TABLE[b as usize] != 0).unwrap_or(src.len())
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn ranges(src: &[u8]) -> usize {
    src.iter().position(|&b| special(b)).unwrap_or(src.len())
}

// Each plane encodes eight rows. In the single-plane benchmark rows
// 8..15 are empty. The two-plane case can encode any 256-bit set.
fn encode(values: &[u8; 256]) -> [u8; N] {
    let mut table = [0; N];
    for (i, &v) in values.iter().enumerate() {
        if v == 0 { continue; }
        let plane = 32 * (i >> 7);
        let bit = 1 << ((i >> 4) & 7);
        table[plane + (i & 15)] |= bit;
        table[plane + 16 + (i >> 4)] = bit;
    }
    table
}

fn call(src: &[u8], lut: &[u8]) -> usize {
    assert_eq!(lut.len(), N);
    unsafe { KERNEL(src.as_ptr(), src.len(), lut.as_ptr()) }
}

fn reference(src: &[u8], lut: &[u8]) -> usize {
    src.iter().position(|&b| lut.chunks_exact(32).any(|t| {
        t[(b & 15) as usize] & t[16 + (b >> 4) as usize] != 0
    })).unwrap_or(src.len())
}

// Separate read-only mappings abut inaccessible pages on both sides.
fn edges() {
    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mmap(addr: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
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
        for len in 0..=512 {
            for src in [p, p.add(n-len)] {
                for lut in [q, q.add(n-N)] { assert_eq!(KERNEL(src, len, lut), len); }
            }
        }
        assert_eq!(munmap(base, 5*n), 0);
    }
}

fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1"));
    edges();
    let mut lut = [0u8; N];
    for plane in (0..N).step_by(32) {
        for b in 0u8..=255 {
            lut.fill(0);
            lut[plane+(b & 15) as usize] = 128;
            lut[plane+16+(b >> 4) as usize] = 128;
            let all: Vec<_> = (0u8..=255).collect();
            assert_eq!(call(&all, &lut), b as usize);
            for n in [1, 15, 31, 32, 33, 40, 63, 64, 65, 127, 128, 129, 255] {
                let mut data = vec![!b; n+31];
                let a = &mut data[b as usize%32..][..n];
                assert_eq!(call(a, &lut), n);
                for j in (0..n).rev() {
                    a[j] = b;
                    assert_eq!(call(a, &lut), j);
                }
            }
        }
    }
    for n in 0..=512 {
        let data: Vec<_> = words(n+32, n as u64+451).iter().map(|&x| x as u8).collect();
        let a = &data[n%32..][..n];
        let mut storage = [0; N+31];
        let t = &mut storage[n%32..][..N];
        for (x, v) in t.iter_mut().zip(words(N, n as u64+123)) { *x = v as u8; }
        assert_eq!(call(a, t), reference(a, t));
        for x in t.iter_mut() { *x &= 1; }
        assert_eq!(call(a, t), reference(a, t));
        let mut values = [0; 256];
        for (x, v) in values.iter_mut().take(N*4).zip(words(256, n as u64+7)) { *x = (v & 1) as u8; }
        let t = encode(&values);
        for b in 0u8..=255 {
            assert_eq!(call(&[b; 32], &t) == 0, values[b as usize] != 0);
        }
    }
    let t = encode(&TABLE);
    println!("differential=passed");
    if !std::env::args().any(|v| v == "--bench") { return; }
    for n in [16, 40, 64, 256, 1024, 65536, 4194304] {
        let mut storage: Vec<_> = words(n+64, 391).iter().map(|&x| {
            let b = x as u8;
            if special(b) { b'A' } else { b }
        }).collect();
        let a = &*aligned(&mut storage, n);
        assert_eq!((native(a), ranges(a), call(a, &t)), (n, n, n));
        paired("table", n, || native(black_box(a)), || call(black_box(a), black_box(&t)));
        paired("range", n, || ranges(black_box(a)), || call(black_box(a), black_box(&t)));
    }
}
"""


class Wave6Test(unittest.TestCase):
    def test_archive(self):
        certs = wave.archive.checked()
        target = wave.ROOT / "target"
        target.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            root = Path(tmp)
            wave.archive.emit(certs, root / "libpare_certs.a")
            binary = root / "search"
            subprocess.run([*wave.wave3.FLAGS, "-L", root, "-lstatic=pare_certs",
                            "-o", binary, "-"], check=True, text=True, input=r"""
unsafe extern "C" {
    fn __pare_find_first_nibble_lut(src: *const u8, n: usize, table: *const u8) -> usize;
    fn __pare_find_first_byte_class(src: *const u8, n: usize, table: *const u8) -> usize;
}
fn main() {
    let mut a = [0u8; 65];
    a[64] = 0xfe;
    let mut table = [0u8; 64];
    table[32 + 14] = 128;
    table[48 + 15] = 128;
    for n in 0..=a.len() {
        unsafe {
            assert_eq!(__pare_find_first_nibble_lut(a.as_ptr(), n, table.as_ptr()), n);
            assert_eq!(__pare_find_first_byte_class(a.as_ptr(), n, table.as_ptr()), n.min(64));
        }
    }
}
""")
            self.assertEqual(set(wave.archive.audit(binary, certs)), {"bytes:" + k for k in wave.KINDS})
            subprocess.run([binary], check=True)

    def test_replay(self):
        certs = wave.archive.checked()
        target = wave.ROOT / "target"
        target.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            root = Path(tmp)

            def verify(kind):
                self.assertGreaterEqual(len(list(wave.mutations(kind))), 8)
                wave.wave4.verify(root, "bytes", kind, wave)
                cert = wave.wave4.harvest(root / kind, "bytes", kind, wave)
                live = certs["bytes:" + kind]
                for field in ("cert_key", "family", "symbol", "abi_sig"):
                    self.assertEqual(cert[field], live[field])

            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(verify, wave.KINDS))


if __name__ == "__main__":
    unittest.main()
