//! Pare Track 3. Only the eight functions in kernels.rs vary between sides.
#![forbid(unsafe_code)]
mod fasta;
mod kernels;
mod timing;

use fasta::{WIDTH, fnv};
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufRead, BufReader, Write};
use timing::Suite;

const INPUT: &str = ".build/input.fasta";
const OUTPUT: &str = ".build/revcomp.fasta";
const REV_HASH: u64 = 0x8fee727d6800cb72;

// P is a compile-time constant. Leave inlining and specialization of ordinary
// Rust completely up to rustc, including folding four identical delimiters.
macro_rules! kernel {
    ($p:expr, $name:ident($($arg:expr),*)) => {
        if $p { pare::$name($($arg),*) } else { kernels::$name($($arg),*) }
    };
}

fn find<const P: bool>(bytes: &[u8], c: u8) -> usize {
    kernel!(P, clbg_find_delim4(bytes, c, c, c, c))
}

// Header positions plus the end sentinel, for this three-record fixture.
fn boundaries<const P: bool>(data: &[u8]) -> [usize; 4] {
    let mut from = 0;
    let ends = std::array::from_fn(|_| {
        let offset = from + find::<P>(&data[from..], b'>');
        from = offset + 1;
        offset
    });
    assert_eq!(ends[0], 0);
    assert_eq!(ends[3], data.len());
    ends
}

#[derive(Debug, PartialEq)]
struct Index {
    headers: [usize; 4],
    body: [usize; 3],
    lines: [usize; 3],
    ascii_prefix: usize,
}

fn scan<const P: bool>(data: &[u8]) -> Index {
    let ascii_prefix = kernel!(P, clbg_find_non_ascii(data));
    assert_eq!(ascii_prefix, data.len(), "non-ASCII FASTA");
    let headers = boundaries::<P>(data);
    let body = std::array::from_fn(|i| {
        let header = headers[i];
        header + find::<P>(&data[header..headers[i + 1]], b'\n') + 1
    });
    let lines = std::array::from_fn(|i| {
        let seq = &data[body[i]..headers[i + 1]];
        kernel!(P, clbg_count_byte(seq, b'\n'))
    });
    Index {
        headers,
        body,
        lines,
        ascii_prefix,
    }
}

const COMPLEMENT: [u8; 256] = {
    let mut map = [0; 256];
    let codes = b"ACGTUMRWSYKVHDBN";
    let mut i = 0;
    while i < codes.len() {
        let c = codes[i];
        let comp = b"TGCAAKYWSRMBDHVN"[i];
        map[c as usize] = comp;
        map[c.to_ascii_lowercase() as usize] = comp;
        i += 1;
    }
    map
};

fn revcomp<const P: bool>(data: &[u8]) -> Vec<u8> {
    let idx = scan::<P>(data);
    let mut result = Vec::with_capacity(data.len());
    for i in 0..3 {
        let body = idx.body[i];
        result.extend_from_slice(&data[idx.headers[i]..body]);
        let seq = &data[body..idx.headers[i + 1]];
        let mut bases = Vec::with_capacity(seq.len() - idx.lines[i]);
        for line in seq.split(|&c| c == b'\n') {
            bases.extend_from_slice(line);
        }
        for chunk in bases.rchunks(WIDTH) {
            result.extend(chunk.iter().rev().map(|&c| COMPLEMENT[c as usize]));
            result.push(b'\n');
        }
    }
    result
}

fn file_revcomp<const P: bool>() {
    let mut reader = BufReader::with_capacity(64 * 1024, File::open(INPUT).unwrap());
    let mut data = Vec::new();
    while reader.read_until(b'\n', &mut data).unwrap() != 0 {}
    let mut file = File::create(OUTPUT).unwrap();
    file.write_all(&revcomp::<P>(&data)).unwrap();
    file.flush().unwrap();
}

#[derive(Debug, PartialEq)]
struct Frequencies {
    header: usize,
    start: usize,
    end: usize,
    lines: usize,
    counts: [usize; 4],
    text: String,
}

fn one_mers<const P: bool>(data: &[u8]) -> Frequencies {
    let offsets = boundaries::<P>(data);
    let [header, end] = *offsets
        .array_windows::<2>()
        .find(|&&[h, _]| data[h..].starts_with(b">THREE "))
        .expect("missing THREE");
    let start = header + find::<P>(&data[header..end], b'\n') + 1;
    let seq = &data[start..end];
    let lines = kernel!(P, clbg_count_byte(seq, b'\n'));
    // CLBG's THREE uses lowercase acgt. LF cannot match any of the four.
    let counts = (*b"acgt").map(|base| kernel!(P, clbg_count_byte(seq, base)));
    assert_eq!(counts.iter().sum::<usize>() + lines, seq.len());
    Frequencies {
        header,
        start,
        end,
        lines,
        counts,
        text: fasta::percentages(counts),
    }
}

fn check_bytes() {
    // Include absent results, separate delimiters, high bytes, unaligned SIMD
    // boundaries, short tails, and empty inputs outside the timed population.
    let data: [u8; 291] = std::array::from_fn(|i| (i * 71) as u8);
    for start in 0..32 {
        for len in 0..=259 {
            let buf = &data[start..start + len];
            assert_eq!(
                kernels::clbg_find_delim4(buf, 0, 71, 128, 255),
                pare::clbg_find_delim4(buf, 0, 71, 128, 255)
            );
            assert_eq!(
                kernels::clbg_find_non_ascii(buf),
                pare::clbg_find_non_ascii(buf)
            );
            assert_eq!(
                kernels::clbg_count_byte(buf, 214),
                pare::clbg_count_byte(buf, 214)
            );
        }
    }
    let small = fasta::generate(1_000);
    assert_eq!(fnv(&small), 0x6b659544b02d5c8a);
    let rc = revcomp::<false>(&small);
    assert_eq!(fnv(&rc), 0x8cae2ea7900458e4);
    assert!(revcomp::<true>(&small) == rc);
    let freq = one_mers::<false>(&small);
    assert_eq!(freq.text, "T 31.520\nA 29.600\nC 19.480\nG 19.400\n\n");
    assert_eq!(one_mers::<true>(&small), freq);
}

fn dna(suite: &mut Suite) {
    check_bytes();
    let data = fasta::generate(fasta::N);
    assert_eq!(data.len(), 25_416_745);
    assert_eq!(fnv(&data), 0xc346f424e35181e7);
    fs::write(INPUT, &data).unwrap();

    let expected = revcomp::<false>(&data);
    assert_eq!(fnv(&expected), REV_HASH);
    let verify = |out: &[u8]| {
        assert!(out == expected, "reverse complement byte mismatch");
        assert_eq!(fnv(out), REV_HASH);
    };
    let idx = Index {
        headers: [0, 5_083_356, 12_708_381, data.len()],
        body: [22, 5_083_381, 12_708_411],
        lines: [83_334, 125_000, 208_334],
        ascii_prefix: data.len(),
    };
    let freq = Frequencies {
        header: idx.headers[2],
        start: idx.body[2],
        end: data.len(),
        lines: idx.lines[2],
        counts: [3_787_075, 2_474_784, 2_469_314, 3_768_827],
        text: "A 30.297\nT 30.151\nC 19.798\nG 19.755\n\n".to_owned(),
    };
    eprintln!(
        "25M bases, {} bytes, FNV-1a64 input {:016x}, revcomp {REV_HASH:016x}",
        data.len(),
        fnv(&data)
    );
    eprintln!(
        "THREE A/C/G/T {:?}, {}",
        freq.counts,
        freq.text.trim().replace('\n', ", ")
    );

    // File output is checked before it can be overwritten by the next call.
    suite.pair(
        "clbg_revcomp_full_e2e",
        data.len(),
        "warm file read through file write",
        1,
        file_revcomp::<false>,
        file_revcomp::<true>,
        |()| verify(&fs::read(OUTPUT).unwrap()),
    );
    suite.pair(
        "clbg_revcomp_in_memory",
        data.len(),
        "complete transform excluding file I/O",
        1,
        || revcomp::<false>(black_box(&data)),
        || revcomp::<true>(black_box(&data)),
        |out| verify(out),
    );
    suite.pair(
        "clbg_revcomp_record_and_line_scan",
        data.len(),
        "headers + ASCII + line counts",
        1,
        || scan::<false>(black_box(&data)),
        || scan::<true>(black_box(&data)),
        |out| assert_eq!(out, &idx),
    );
    suite.pair(
        "clbg_knucleotide_three_1mer",
        data.len(),
        "index THREE + lines + sorted 1-mers",
        1,
        || one_mers::<false>(black_box(&data)),
        || one_mers::<true>(black_box(&data)),
        |out| assert_eq!(out, &freq),
    );
}

fn seek<const P: bool>() -> [u32; 8] {
    // Independent seeks from the SAME seed. No threads, no work sharing.
    let (stride, seed, mult, inc) = black_box((3_125_000, 42, 1_664_525, 1_013_904_223));
    std::array::from_fn(|i| {
        let steps = stride * (i as u32 + 1);
        kernel!(P, clbg_lcg_advance(steps, seed, mult, inc))
    })
}

fn arithmetic(suite: &mut Suite) {
    // Check a different seed and coefficients, the exponent shortcut boundary,
    // zero iterations, and wraparound in both the series and their terms.
    for n in [0, 1, 2, 3, 31, 256, 65_535, 65_536, 65_537] {
        assert_eq!(
            kernels::clbg_lcg_advance(n, 7, 13, u32::MAX),
            pare::clbg_lcg_advance(n, 7, 13, u32::MAX)
        );
        assert_eq!(kernels::clbg_fib_mod32(n), pare::clbg_fib_mod32(n));
        assert_eq!(kernels::clbg_sum_sq(n), pare::clbg_sum_sq(n));
        assert_eq!(kernels::clbg_sum_cube(n), pare::clbg_sum_cube(n));
        assert_eq!(
            kernels::clbg_affine_sum(n, 9, u32::MAX, 1),
            pare::clbg_affine_sum(n, 9, u32::MAX, 1)
        );
    }

    let states = [
        2462246930, 326053114, 255618786, 2346077642, 1172072882, 3210896026, 510646402, 3682626410,
    ];
    suite.pair(
        "clbg_fasta_lcg_seek8",
        0,
        "mod 2^32, eight offsets through 25M",
        4096,
        seek::<false>,
        seek::<true>,
        |out| assert_eq!(out, &states),
    );

    // Inputs stay opaque at the call site. Nothing inhibits optimization
    // inside the native loop, even if LLVM can replace it with a formula.
    macro_rules! scalar {
        ($label:literal, $note:literal, $expected:expr, $func:ident($($arg:expr),+)) => {
            suite.pair($label, 0, $note, 32768,
                || kernels::$func($(black_box($arg)),+),
                || pare::$func($(black_box($arg)),+),
                |out| assert_eq!(*out, $expected));
        };
    }
    scalar!(
        "clbg_fib_mod32_1048575",
        "odd, general path",
        3343582946,
        clbg_fib_mod32(1_048_575)
    );
    scalar!(
        "clbg_fib_mod32_1048576",
        "low 16 bits zero",
        2483679803,
        clbg_fib_mod32(1_048_576)
    );
    scalar!(
        "clbg_sum_sq",
        "n=10000000",
        3255935936,
        clbg_sum_sq(10_000_000)
    );
    scalar!(
        "clbg_sum_cube",
        "n=10000000",
        416190464,
        clbg_sum_cube(10_000_000)
    );
    scalar!(
        "clbg_affine_sum",
        "n=10000000, init=17, slope=37, offset=101",
        3791790161,
        clbg_affine_sum(10_000_000, 17, 37, 101)
    );
}

fn main() {
    let mut suite = Suite::new();
    dna(&mut suite);
    arithmetic(&mut suite);
    suite.report();
}
