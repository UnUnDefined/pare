// Refuse to time a portable fallback as Pare SIMD.
#[cfg(not(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_feature = "avx2",
    target_feature = "bmi1",
    target_feature = "popcnt"
)))]
compile_error!("Use the native AVX2 + BMI1 + POPCNT Linux build via run.sh");

mod checks;
mod corpus;
mod kernels;
mod parsers;
mod timing;

// Compile Pare's modules unchanged. Rustfmt must not touch generated files.
#[rustfmt::skip]
#[path = "../target/emitted/pare_find_delim4.rs"] mod find;
#[rustfmt::skip]
#[path = "../target/emitted/pare_find_non_ascii.rs"] mod ascii;
#[rustfmt::skip]
#[path = "../target/emitted/pare_count_byte.rs"] mod count;
#[rustfmt::skip]
#[path = "../target/emitted/pare_count_bytes4.rs"] mod histogram;
#[rustfmt::skip]
#[path = "../target/emitted/pare_index_delim2.rs"] mod index2;
#[rustfmt::skip]
#[path = "../target/emitted/pare_index_delim4.rs"] mod index4;
#[rustfmt::skip]
#[path = "../target/emitted/pare_ascii_to_upper.rs"] mod upper;
#[rustfmt::skip]
#[path = "../target/emitted/pare_dna_revcomp.rs"] mod revcomp;
mod pare {
    pub use super::{
        ascii::*, count::*, find::*, histogram::*, index2::*, index4::*, revcomp::*, upper::*,
    };
}

use corpus::{Format, MIB};
use std::hint::black_box;
use timing::{measure, scalar, timed};

fn lines(input: &str, buf: &[u8], rows: usize) {
    scalar(
        "lines",
        input,
        buf,
        rows,
        &[
            ("rust", |b| kernels::pare_count_byte(b, b'\n')),
            ("memchr", |b| memchr::memchr_iter(b'\n', b).count()),
            ("bytecount", |b| bytecount::count(b, b'\n')),
            ("pare", |b| pare::pare_count_byte(b, b'\n')),
        ],
    );
}

fn dna(size: usize) {
    let (data, bases) = corpus::fasta(size);
    let mut expected = [0usize; 256];
    for &b in &data {
        expected[b as usize] += 1;
    }
    let hist = (*b"ACGT").map(|b| expected[b as usize]);
    assert_eq!(hist.iter().sum::<usize>(), bases.len());
    scalar(
        "histogram",
        "fasta",
        &data,
        hist,
        &[
            ("bytecount4", |b| (*b"ACGT").map(|c| bytecount::count(b, c))),
            ("memchr4", |b| {
                (*b"ACGT").map(|c| memchr::memchr_iter(c, b).count())
            }),
            ("rust", |b| {
                let mut out = [0; 4];
                kernels::pare_count_bytes4(b, b'A', b'C', b'G', b'T', &mut out);
                out
            }),
            ("pare", |b| {
                let mut out = [0; 4];
                pare::pare_count_bytes4(b, b'A', b'C', b'G', b'T', &mut out);
                out
            }),
        ],
    );

    let mut gold = vec![0; bases.len()];
    kernels::pare_dna_revcomp(&mut gold, &bases);
    let mut reuse = vec![0; bases.len()];
    measure(
        "revcomp",
        "bases",
        bases.len(),
        &["bio", "pare_alloc", "pare_reuse"],
        |i| {
            if i == 2 {
                reuse.fill(0);
                let (ns, ()) =
                    timed(|| pare::pare_dna_revcomp(black_box(&mut reuse), black_box(&bases)));
                assert!(reuse == gold, "reverse complement, reused buffer");
                return (ns, reuse.len().to_string());
            }
            let (ns, out) = timed(|| {
                let b = black_box(bases.as_slice());
                if i == 0 {
                    bio::alphabets::dna::revcomp(b)
                } else {
                    let mut dst = vec![0; b.len()];
                    pare::pare_dna_revcomp(&mut dst, b);
                    dst
                }
            });
            assert!(out == gold, "reverse complement, allocated buffer");
            (ns, out.len().to_string())
        },
    );
}

fn first() {
    let mut data = vec![b'x'; 4 * MIB];
    *data.last_mut().unwrap() = b'"';
    scalar(
        "first",
        "long_string",
        &data,
        data.len() - 1,
        &[
            ("memchr3", |b| {
                memchr::memchr3(b',', b':', b'"', b).unwrap_or(b.len())
            }),
            ("rust", |b| {
                kernels::pare_find_delim4(b, b',', b':', b'"', b'"')
            }),
            ("pare", |b| {
                pare::pare_find_delim4(b, b',', b':', b'"', b'"')
            }),
        ],
    );
}

fn offsets(buf: &[u8], delim: &[u8]) -> Vec<u32> {
    buf.iter()
        .enumerate()
        .filter_map(|(i, b)| delim.contains(b).then_some(i as u32))
        .collect()
}

fn store(iter: impl Iterator<Item = usize>, out: &mut [u32]) -> usize {
    let mut n = 0;
    for pos in iter {
        out[n] = pos as u32;
        n += 1;
    }
    n
}

// One LF pass, plus memchr3 on disjoint line interiors. Preserves sorted offsets,
// including a trailing partial line, without sorting or allocating temporary lists.
fn memchr_four(b: &[u8], out: &mut [u32]) -> usize {
    let (mut start, mut n) = (0, 0);
    for end in memchr::memchr_iter(b'\n', b).chain(std::iter::once(b.len())) {
        for p in memchr::memchr3_iter(b',', b':', b'"', &b[start..end]) {
            out[n] = (start + p) as u32;
            n += 1;
        }
        if end < b.len() {
            out[n] = end as u32;
            n += 1;
            start = end + 1;
        }
    }
    n
}

type Indexer = fn(&[u8], &mut [u32]) -> usize;
fn indexing(input: &str, buf: &[u8], four: bool) {
    const TWO: &[(&str, Indexer)] = &[
        ("memchr2", |b, o| {
            store(memchr::memchr2_iter(b';', b'\n', b), o)
        }),
        ("rust", |b, o| kernels::pare_index_delim2(b, b';', b'\n', o)),
        ("pare", |b, o| pare::pare_index_delim2(b, b';', b'\n', o)),
    ];
    const FOUR: &[(&str, Indexer)] = &[
        ("memchr3+lf", memchr_four),
        ("rust", |b, o| {
            kernels::pare_index_delim4(b, b',', b':', b'"', b'\n', o)
        }),
        ("pare", |b, o| {
            pare::pare_index_delim4(b, b',', b':', b'"', b'\n', o)
        }),
        ("memchr3_only", |b, o| {
            store(memchr::memchr3_iter(b',', b':', b'"', b), o)
        }),
    ];
    let (task, variants, delim): (_, _, &[u8]) = if four {
        ("index4", FOUR, b",:\"\n")
    } else {
        ("index2", TWO, b";\n")
    };
    let gold = offsets(buf, delim);
    let three = if four {
        offsets(buf, &delim[..3])
    } else {
        Vec::new()
    };
    let mut out = vec![0u32; buf.len()];
    let names: Vec<_> = variants.iter().map(|v| v.0).collect();
    measure(task, input, buf.len(), &names, |i| {
        let (name, f) = variants[i];
        let expected = if name == "memchr3_only" {
            &three
        } else {
            &gold
        };
        out[..=gold.len()].fill(u32::MAX);
        let (ns, n) = timed(|| f(black_box(buf), black_box(&mut out)));
        assert_eq!(n, expected.len(), "{name} hit count");
        assert!(out[..n] == expected[..], "{name} offsets");
        assert_eq!(out[n], u32::MAX, "{name} overrun");
        (ns, n.to_string())
    });
}

// A complete UTF-8 predicate. The raw Pare kernel only detects non-ASCII.
fn pare_utf8(b: &[u8]) -> bool {
    pare::pare_find_non_ascii(b) == b.len() || std::str::from_utf8(b).is_ok()
}

fn validation(size: usize) {
    let (mut data, _) = corpus::records(size, Format::Weather);
    assert!(data.is_ascii());
    scalar(
        "ascii",
        "ascii",
        &data,
        data.len(),
        &[
            ("rust", kernels::pare_find_non_ascii),
            ("pare", pare::pare_find_non_ascii),
        ],
    );
    scalar(
        "is_ascii",
        "ascii",
        &data,
        true,
        &[
            ("std", |b| b.is_ascii()),
            ("pare", |b| pare::pare_find_non_ascii(b) == b.len()),
        ],
    );
    // A valid two-byte character near the start forces the fallback path.
    for input in ["ascii", "utf8"] {
        if input == "utf8" {
            data[64..66].copy_from_slice("é".as_bytes());
        }
        scalar(
            "utf8",
            input,
            &data,
            true,
            &[
                ("simdutf8", |b| simdutf8::basic::from_utf8(b).is_ok()),
                ("std", |b| std::str::from_utf8(b).is_ok()),
                ("pare+std", pare_utf8),
            ],
        );
    }
}

fn uppercase(buf: &[u8]) {
    let gold = buf.to_ascii_uppercase();
    let mut out = buf.to_vec();
    let variants: [fn(&mut [u8]); 3] = [
        <[u8]>::make_ascii_uppercase,
        kernels::pare_ascii_to_upper,
        pare::pare_ascii_to_upper,
    ];
    measure(
        "upper",
        "weather",
        buf.len(),
        &["std", "rust", "pare"],
        |i| {
            out.copy_from_slice(buf);
            let (ns, ()) = timed(|| variants[i](black_box(&mut out)));
            assert!(out == gold, "uppercase output");
            (ns, out.len().to_string())
        },
    );
}

fn main() {
    if let Ok(name) = std::env::var("PROFILE_PARSER") {
        return profile(&name);
    }
    checks::check_edges();
    eprintln!(
        "Edge checks passed. Timing on CPU {}.",
        std::env::var("BENCH_CPU").unwrap()
    );
    println!("task\tinput\tbytes\timplementation\tresult\tround\tns");
    first();
    for size in [4 * MIB, 32 * MIB] {
        let (weather, rows) = corpus::records(size, Format::Weather);
        lines("weather", &weather, rows);
        indexing("weather", &weather, false);
        uppercase(&weather);
        drop(weather);
        indexing("stride8", &corpus::stride(size, 8), false);
        indexing("stride256", &corpus::stride(size, 256), false);
        let (csv, rows) = corpus::records(size, Format::Csv);
        lines("csv", &csv, rows);
        indexing("csv", &csv, true);
        if size == 32 * MIB {
            scalar(
                "csv",
                "csv",
                &csv,
                [rows, rows * 7],
                &[
                    ("csv_core", parsers::csv_core_bytes),
                    ("csv_bytes", parsers::csv_bytes),
                    ("csv_strings", parsers::csv_strings),
                ],
            );
        }
        drop(csv);
        let (json, rows) = corpus::records(size, Format::Json);
        indexing("ndjson", &json, true);
        if size == 32 * MIB {
            scalar(
                "json",
                "ndjson",
                &json,
                rows,
                &[
                    ("ignored", parsers::json_ignored),
                    ("typed", parsers::json_typed),
                    ("dom", parsers::json_dom),
                ],
            );
            json_lines(&json, rows);
        }
        drop(json);
        indexing(
            "sparse_json",
            &corpus::records(size, Format::SparseJson).0,
            true,
        );
    }
    for size in [4 * MIB, (254 * MIB + 5) / 10] {
        dna(size);
    }
    for size in [4 * MIB, 64 * MIB] {
        validation(size);
    }
}

fn json_lines(buf: &[u8], rows: usize) {
    let gold = offsets(buf, b"\n");
    let mut out = vec![0; buf.len()];
    measure(
        "json_lines",
        "ndjson",
        buf.len(),
        &["memchr_stream", "memchr_batch", "pare"],
        |i| {
            out[..=rows].fill(u32::MAX);
            let (ns, count) = timed(|| {
                let b = black_box(buf);
                if i == 0 {
                    return parsers::typed_lines(b, memchr::memchr_iter(b'\n', b));
                }
                let n = if i == 1 {
                    store(memchr::memchr_iter(b'\n', b), black_box(&mut out))
                } else {
                    pare::pare_index_delim2(b, b'\n', b'\n', black_box(&mut out))
                };
                parsers::typed_lines(b, out[..n].iter().map(|&v| v as usize))
            });
            assert_eq!(count, rows);
            if i != 0 {
                assert!(out[..rows] == gold[..]);
            }
            (ns, count.to_string())
        },
    );
}

// Separate, optional sampling runs. They never contribute throughput samples.
fn profile(name: &str) {
    let format = if name == "csv" {
        Format::Csv
    } else {
        Format::Json
    };
    let (b, rows) = corpus::records(32 * MIB, format);
    let start = std::time::Instant::now();
    while start.elapsed().as_secs() < 6 {
        let b = black_box(b.as_slice());
        match name {
            "csv" => assert_eq!(parsers::csv_strings(b), [rows, rows * 7]),
            "typed" => assert_eq!(parsers::json_typed(b), rows),
            "dom" => assert_eq!(parsers::json_dom(b), rows),
            _ => panic!("expected csv, typed or dom"),
        }
    }
}
