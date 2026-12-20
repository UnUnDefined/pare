mod timing;
use bio::{alignment::distance, io::fasta};
use std::{env, fs, hint::black_box, path::Path};
use timing::measure;

fn bench(label: &str, a: &[u8], b: &[u8]) {
    for (case, rhs) in [("equal", a), ("diverse", b)] {
        let result = distance::hamming(a, rhs);
        assert_eq!(result, distance::simd::hamming(a, rhs));
        measure(&format!("{label}/hamming/{case}"), a.len(), &result, || {
            distance::hamming(black_box(a), black_box(rhs))
        });
        measure(
            &format!("{label}/simd_hamming/{case}"),
            a.len(),
            &result,
            || distance::simd::hamming(black_box(a), black_box(rhs)),
        );
    }
    let expected = bio::alphabets::dna::revcomp(a);
    measure(&format!("{label}/revcomp"), a.len(), &expected, || {
        bio::alphabets::dna::revcomp(black_box(a))
    });
}

fn main() {
    let root = env::args().nth(1).unwrap();
    let src = fs::read_to_string(Path::new(&root).join("benches/distance.rs")).unwrap();
    let seq = |id| {
        let marker = format!("static STR_{id}: &[u8] = b\"");
        let literal = src
            .split_once(&marker)
            .unwrap()
            .1
            .split_once('"')
            .unwrap()
            .0;
        let bases: Vec<u8> = literal
            .bytes()
            .filter(|b| b.is_ascii_alphabetic())
            .collect();
        assert_eq!(bases.len(), 5000);
        bases
    };
    bench("distance-5000", &seq(1), &seq(2));
    let input = env::args().nth(2).unwrap();
    let mut records = fasta::Reader::from_file(input).unwrap().records();
    let a = records.next().unwrap().unwrap();
    let b = records.next().unwrap().unwrap();
    assert_eq!((a.seq().len(), b.seq().len()), (25_000_000, 25_000_000));
    bench("fasta-25M", a.seq(), b.seq());
    let every: Vec<_> = (0u8..=255).collect();
    assert_eq!(
        bio::alphabets::dna::revcomp(every.as_slice()),
        every
            .iter()
            .rev()
            .copied()
            .map(bio::alphabets::dna::complement)
            .collect::<Vec<_>>()
    );
    let alphabet = b"AGCTYRWSKMDVHBNagctyrwskmdvhbnZz!?".repeat(128);
    let comp = b"TCGARYWSMKHBDVNtcgarywsmkhbdvnZz!?".repeat(128);
    assert_eq!(
        bio::alphabets::dna::revcomp(alphabet.as_slice()),
        comp.into_iter().rev().collect::<Vec<_>>()
    );
}
