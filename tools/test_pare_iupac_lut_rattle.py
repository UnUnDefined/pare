"""Run with --rattle PATH for fresh linked proofs, mutations and native timings."""

import unittest

import pare_iupac_lut_rattle as bio
from pare_ood_rattle import crate_source
from test_pare_fp_ai_rattle import COMMON


def upstream(kind):
    # Compile the original functions, including their table initialization.
    if kind == bio.DNA:
        src = crate_source("bio-3.0.0", "alphabets/dna.rs")
        return (
            "use std::{borrow::Borrow, sync::LazyLock};\n"
            + src[src.index("static COMPLEMENT:") : src.index("#[cfg(test)]")]
        )
    src = crate_source("bio-3.0.0", "alignment/distance.rs")
    start = src.index("pub fn hamming(")
    return "type TextSlice<'a> = &'a [u8];\n" + src[start : src.index("\n}", start) + 2]


REVCOMP = r"""
// Allocation-free reference. Hoist LazyLock and build a private native table.
#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(a: &[u8], dst: &mut [u8], table: &[u8;256]) {
    assert_eq!(a.len(), dst.len());
    for (&x, y) in a.iter().rev().zip(dst) { *y = table[x as usize]; }
}

fn pare(a: &[u8], dst: &mut [u8]) {
    assert_eq!(a.len(), dst.len());
    unsafe { generated::pare_iupac_revcomp_u8(a.as_ptr(), dst.as_mut_ptr(), a.len()) }
}

fn check(dst: &mut [u8], a: &[u8]) {
    let expected = revcomp(a);
    pare(a, dst);
    assert_eq!(dst, expected);
    native(a, dst, &COMPLEMENT);
    assert_eq!(dst, expected);
}

fn differential() {
    let mut seed = 74383;
    let src: Vec<_> = (0..547).map(|_| random(&mut seed) as u8).collect();
    let mut cases = 0;
    // All octets in every vector lane and as the lone scalar tail.
    for x in 0..=255 {
        check(&mut [0;33], &[x;33]);
        cases += 1;
    }
    for n in 0..=515 {
        for j in 0..32 {
            let mut dst = [0xa5; 547];
            let i = (j*5 + 13) % 32;
            check(&mut dst[j..j+n], &src[i..i+n]);
            assert!(dst[..j].iter().chain(&dst[j+n..]).all(|&x| x==0xa5));
            cases += 1;
        }
    }
    let count = guarded(true, 255, |d,a,n| unsafe {
        check(std::slice::from_raw_parts_mut(d,n), std::slice::from_raw_parts(a,n));
    });
    println!("differential={cases} guarded={count} octets=256");
}

fn benchmark(bytes: usize) {
    let n = bytes/2;
    let mut seed = 7113;
    let alphabet = b"ACGTYRWSKMDVHBNacgtyrwskmdvhbn";
    let src: Vec<_> = (0..n).map(|_| alphabet[random(&mut seed) as usize % alphabet.len()]).collect();
    let mut dst = vec![0;n];
    let table = *COMPLEMENT;
    check(&mut dst, &src);
    measure(bytes,n,2, |which,reps| match which {
        0 => sample(reps, || native(black_box(&src), black_box(&mut dst), black_box(&table))),
        _ => sample(reps, || pare(black_box(&src), black_box(&mut dst))),
    });
    black_box(dst);
}
"""

HAMMING = r"""
#[unsafe(no_mangle)]
#[inline(never)]
pub fn native(a: &[u8], b: &[u8]) -> usize {
    hamming(a,b) as usize
}

fn pare(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(),b.len());
    unsafe { generated::pare_hamming_u8(a.as_ptr(), b.as_ptr(), a.len()) }
}

fn check(a: &[u8], b: &[u8]) { assert_eq!(pare(a,b),native(a,b)); }

fn differential() {
    assert!(is_x86_feature_detected!("popcnt"));
    let mut seed = 1243;
    let a: Vec<_> = (0..547).map(|_| random(&mut seed) as u8).collect();
    let mut b = a.clone();
    let mut cases = 0;
    for j in 0..a.len() {
        b[j] ^= 1;
        check(&a, &b);
        b[j] ^= 1;
        cases += 1;
    }
    for n in 0..=515 {
        for j in 0..32 {
            let i = (j*5+1)%32;
            check(&a[i..i+n], &b[j..j+n]);
            check(&a[i..i+n], &a[i..i+n]);
            cases += 2;
        }
    }
    let count = guarded(false, 255, |a,b,n| unsafe {
        check(std::slice::from_raw_parts(a,n), std::slice::from_raw_parts(b,n));
    });
    println!("differential={cases} guarded={count}");
}

fn benchmark(bytes: usize) {
    let n = bytes/2;
    let mut seed = 47123;
    let mut random_dna = || (0..n).map(|_| b"ACGT"[(random(&mut seed)%4) as usize]).collect::<Vec<_>>();
    let (a,b) = (random_dna(), random_dna());
    check(&a,&b);
    measure(bytes,n,2, |which,reps| match which {
        0 => sample(reps, || native(black_box(&a),black_box(&b))),
        _ => sample(reps, || pare(black_box(&a),black_box(&b))),
    });
}
"""


def rust(kind):
    return COMMON + upstream(kind) + (REVCOMP if kind == bio.DNA else HAMMING)


class BioTest(unittest.TestCase):
    def test_delta(self):
        bio.prove_delta()

    def test_lowering(self):
        ops = bio.hamming_ops()
        self.assertEqual(sum(op.startswith("popcnt") for op in ops), 4)
        self.assertEqual(sum(op.startswith("vpcmpeq") for op in ops), 4)
        self.assertIn("add rcx (imm 128)", ops)


if __name__ == "__main__":
    bio.main()
