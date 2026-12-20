"""Run with --rattle PATH to dual-check, mutate and time all four PNG scans."""

import unittest

import pare_prefix_bytes_rattle as prefix
from pare_ood_rattle import crate_source
from test_pare_fp_ai_rattle import harness


def png():
    # Compile the actual private filter module with its two enum dependencies.
    # Force specialization at our constant filter and BytesPerPixel arguments.
    src = crate_source("png-0.18.0", "filter.rs")
    return (
        """
#[allow(dead_code)]
mod common {
    #[derive(Clone, Copy)]
    pub enum BytesPerPixel { One=1, Two=2, Three=3, Four=4, Six=6, Eight=8 }
    impl BytesPerPixel { pub fn into_usize(self) -> usize { self as usize } }
}
enum Compression { NoCompression, Fastest, Fast, Balanced, High }
#[allow(dead_code)]
mod filter {
"""
        + src.replace(
            "pub(crate) fn unfilter(", "#[inline(always)]\npub(crate) fn unfilter("
        )
        + "\n}\n"
    )


SCAN = r"""
const S: usize = @S@;

#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(dst: &mut [u8]) {
    filter::unfilter(filter::RowFilter::Sub, common::BytesPerPixel::@BPP@, &[], dst);
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn recurrence(dst: &mut [u8]) {
    for i in S..dst.len() { dst[i] = dst[i].wrapping_add(dst[i-S]); }
}

fn pare(dst: &mut [u8]) {
    unsafe { generated::pare_prefix_add_u8_s@S@(dst.as_mut_ptr(), dst.len()) }
}

fn check(dst: &mut [u8]) {
    let n = dst.len();
    let whole = n - n % S;
    let mut png = dst.to_vec();
    native(&mut png);
    let mut decoded = dst.to_vec();
    pare(&mut decoded[..whole]);
    assert_eq!(decoded, png, "PNG n={n} stride={S}");

    // PNG ignores an incomplete pixel. Test the reusable full-slice ABI
    // against both the recurrence and an explicitly zero-padded PNG row.
    let mut expected = dst.to_vec();
    recurrence(&mut expected);
    let mut padded = dst.to_vec();
    padded.resize(n.next_multiple_of(S), 0);
    native(&mut padded);
    pare(dst);
    assert_eq!(dst, &padded[..n]);
    assert_eq!(dst, expected);
}

fn differential() {
    let mut seed = 0xa330d;
    let mut cases = 0;
    for n in 0..=515 {
        for j in 0..32 {
            let mut dst = [0xa5;547];
            for x in &mut dst[j..j+n] { *x = random(&mut seed) as u8; }
            check(&mut dst[j..j+n]);
            assert!(dst[..j].iter().chain(&dst[j+n..]).all(|&x| x==0xa5));
            cases += 1;
        }
        check(&mut [255;515][..n]);
        cases += 1;
    }
    let count = guarded(true, 255, |dst, _: *const u8, n| unsafe {
        check(std::slice::from_raw_parts_mut(dst, n));
    });
    println!("differential={cases} guarded={count} stride={S}");
}

fn benchmark(n: usize) {
    let mut seed = 7243;
    let mut a: Vec<_> = (0..n).map(|_| random(&mut seed) as u8).collect();
    check(&mut a);
    let mut b = a.clone();
    let mut c = a.clone();
    // Each call consumes the previous output. All inputs start identical,
    // and none of the three implementations branch on data values.
    measure(n,n,3, |which,reps| match which {
        0 => sample(reps, || native(black_box(&mut a))),
        1 => sample(reps, || pare(black_box(&mut b))),
        _ => sample(reps, || recurrence(black_box(&mut c))),
    });
    assert_eq!(a, b);
    assert_eq!(a, c);
}
"""


def rust(stride):
    common = harness("4096 * S", "recurrence")
    bpp = ("One", "Two", "Three", "Four")[stride - 1]
    return common + png() + SCAN.replace("@S@", str(stride)).replace("@BPP@", bpp)


class ScanTest(unittest.TestCase):
    def test_rotation(self):
        for s in range(1, 5):
            for j, select in enumerate(prefix.mask(s)):
                self.assertLess(select, 16)
                self.assertEqual((16 + j - select) % s, 0)
                self.assertGreaterEqual(select, 16 - s)


if __name__ == "__main__":
    prefix.main()
