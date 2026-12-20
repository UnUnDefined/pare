//! Optional experiment. All paths materialize a borrowed station and an f64 per LF-delimited row.
#[cfg(not(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "bmi1"
)))]
compile_error!("Enable AVX2 and BMI1 for this benchmark");
#[allow(dead_code)]
#[path = "../src/corpus.rs"]
mod corpus;
#[allow(dead_code)]
#[path = "../src/kernels.rs"]
mod kernels;
#[allow(dead_code)]
#[path = "../src/parsers.rs"]
mod original;
#[rustfmt::skip]
#[path="../target/json-lines/pare/pare_index_delim2.rs"]
mod pare;
#[rustfmt::skip]
#[path="../target/json-lines/narrow/index32.rs"]
mod narrow;
use serde::Deserialize;
use std::{hint::black_box, time::Instant};

#[derive(Deserialize, Debug)]
struct Observation<'a> {
    station: &'a str,
    temp: f64,
}

// Detect every escape, control byte and extra quote. UTF-8 is checked separately.
// The fixed chunk size lets LLVM lower the checks to vector instructions.
#[inline(always)]
fn plain(s: &[u8]) -> bool {
    fn check(b: u8) -> u8 {
        ((b < 0x20) | (b == b'"') | (b == b'\\')) as u8
    }
    #[inline(always)]
    fn block(s: &[u8]) -> bool {
        s[..32].iter().fold(0, |m, &b| m | check(b)) == 0
    }
    if s.len() < 32 {
        return s.iter().all(|&b| check(b) == 0);
    }
    let mut i = 0;
    while i + 32 < s.len() {
        if !block(&s[i..]) {
            return false;
        }
        i += 32;
    }
    block(&s[s.len() - 32..])
}

// For short JSON decimals both the unsigned significand and divisor are exact
// binary64 integers. Division rounds once, as in the pinned serde_json parser.
// All other formats, including exponents, use the fallback on the whole line.
#[inline(always)]
fn short_number(src: &[u8]) -> Option<f64> {
    const POW10: [f64; 16] = [
        1.,
        10.,
        100.,
        1_000.,
        10_000.,
        100_000.,
        1_000_000.,
        10_000_000.,
        100_000_000.,
        1_000_000_000.,
        10_000_000_000.,
        100_000_000_000.,
        1_000_000_000_000.,
        10_000_000_000_000.,
        100_000_000_000_000.,
        1_000_000_000_000_000.,
    ];
    let neg = src.first() == Some(&b'-');
    let s = &src[neg as usize..];
    if s.is_empty() || s.len() > 15 || !s[0].is_ascii_digit() {
        return None;
    }
    if s[0] == b'0' && s.len() > 1 && s[1] != b'.' {
        return None;
    }
    let mut value = u64::from(s[0] - b'0');
    let mut scale = 0;
    for (i, &c) in s.iter().enumerate().skip(1) {
        if c.is_ascii_digit() {
            value = value * 10 + u64::from(c - b'0');
        } else if c == b'.' && scale == 0 && i + 1 < s.len() {
            scale = s.len() - i - 1;
        } else {
            return None;
        }
    }
    let result = (value as f64) / POW10[scale];
    Some(if neg { -result } else { result })
}

// A complete, narrow grammar. Any uncertainty falls back to the exact typed parser.
// The station length and content are unrestricted. No fixed-width field offsets.
#[inline(always)]
fn compact(line: &str) -> Option<Observation<'_>> {
    let body = line.strip_prefix("{\"station\":\"")?.strip_suffix('}')?;
    let colon = memchr::memrchr(b':', body.as_bytes())?;
    let station = body.get(..colon)?.strip_suffix("\",\"temp\"")?;
    if !plain(station.as_bytes()) {
        return None;
    }
    let temp = short_number(&body.as_bytes()[colon + 1..])?;
    Some(Observation { station, temp })
}

type Outcome = Result<usize, usize>; // row count, or zero-based index of the rejected line

fn read<'a, const FAST: bool>(
    data: &'a [u8],
    lines: impl Iterator<Item = usize>,
    mut consume: impl FnMut(Observation<'a>),
) -> Outcome {
    let utf8 = if FAST {
        simdutf8::basic::from_utf8(data).ok()
    } else {
        None
    };
    let mut count = 0;
    let mut start = 0;
    for end in lines {
        let line = &data[start..end];
        let item = match utf8.and_then(|s| compact(&s[start..end])) {
            Some(v) => v,
            None => serde_json::from_slice(line).map_err(|_| count)?,
        };
        consume(item);
        count += 1;
        start = end + 1;
    }
    if start == data.len() {
        Ok(count)
    } else {
        Err(count)
    }
}

const BATCH: u8 = 0;
const NATIVE: u8 = 1;
const PARE: u8 = 2;
const OLD: u8 = 3;

#[inline]
fn index<const MODE: u8>(data: &[u8], out: &mut [u32]) -> usize {
    assert!(data.len() <= u32::MAX as usize && out.len() >= data.len());
    match MODE {
        OLD => narrow::index32(data, b'\n', b'\n', out),
        PARE => pare::pare_index_delim2(data, b'\n', b'\n', out),
        NATIVE => kernels::pare_index_delim2(data, b'\n', b'\n', out),
        BATCH => {
            let mut n = 0;
            for offset in memchr::memchr_iter(b'\n', data) {
                out[n] = offset as u32;
                n += 1;
            }
            n
        }
        _ => unreachable!(),
    }
}

fn lf_offsets(data: &[u8]) -> Vec<u32> {
    assert!(data.len() <= u32::MAX as usize);
    data.iter()
        .enumerate()
        .filter_map(|(i, &b)| (b == b'\n').then_some(i as u32))
        .collect()
}

fn as_positions(index: &[u32]) -> impl Iterator<Item = usize> + '_ {
    index.iter().map(|&v| v as usize)
}

fn compare(data: &[u8], scratch: &mut [u32]) -> Outcome {
    let ends = lf_offsets(data);
    let mut gold = Vec::new();
    let result = read::<false>(data, as_positions(&ends), |o| {
        gold.push((o.station, o.temp.to_bits()))
    });
    // Validate every offset before parsing, including LF positions beyond any bad row.
    assert!(memchr::memchr_iter(b'\n', data).eq(as_positions(&ends)));
    macro_rules! verify {
        ($fast:literal,$offsets:expr) => {
            let mut i = 0;
            let actual = read::<$fast>(data, $offsets, |o| {
                assert_eq!((o.station, o.temp.to_bits()), gold[i], "row {i}");
                i += 1;
            });
            assert_eq!(actual, result);
            assert_eq!(i, gold.len());
        };
    }
    verify!(true, memchr::memchr_iter(b'\n', data));
    for (mode, scan) in [
        (BATCH, index::<BATCH> as fn(&[u8], &mut [u32]) -> usize),
        (NATIVE, index::<NATIVE>),
        (PARE, index::<PARE>),
        (OLD, index::<OLD>),
    ] {
        scratch[..=ends.len()].fill(u32::MAX);
        let n = scan(data, scratch);
        assert_eq!(n, ends.len());
        assert_eq!(scratch[n], u32::MAX);
        assert_eq!(&scratch[..n], ends.as_slice());
        verify!(true, as_positions(&scratch[..n]));
        if mode == PARE || mode == OLD {
            verify!(false, as_positions(&scratch[..n]));
        }
    }
    result
}

fn checks() {
    let mut buf = vec![0; 4096];
    for good in [
        "",
        "{\"station\":\"\",\"temp\":-0.0}\n",
        "{\"station\":\"東京\",\"temp\":1.0e2}\n",
        " {\"temp\":-4,\"station\":\"☃\",\"other\":[1,2]} \r\n",
        "{\"station\":\"a:b\",\"temp\":123456789012345678.987}\n",
        "[\"ok\",0]\n{\"station\":\"z\",\"temp\":1}\n",
    ] {
        assert!(compare(good.as_bytes(), &mut buf).is_ok());
    }
    for bad in [
        "\n",
        "{}\n{\"station\":\"second\",\"temp\":1}\n\n",
        "{}",
        "{}\n",
        "{\"station\":\"a\",\"temp\":0}",
        "{\"station\":\"a\",\"temp\":01}\n",
        "{\"station\":\"a\",\"temp\":1.}\n",
        "{\"station\":\"a\",\"temp\":null}\n",
        "{\"station\":\"a\",\"temp\":NaN}\n",
        "{\"station\":\"a\",\"temp\":2,\"temp\":3}\n",
        "{\"station\":\"a\\nb\",\"temp\":2}\n",
        "{\"station\":\"a\tb\",\"temp\":1}\n",
        "{\"station\":\"ok\",\"temp\":2}\n\n",
        "{\"station\":\"z\",\"temp\":2}{}\n",
    ] {
        assert!(compare(bad.as_bytes(), &mut buf).is_err());
    }
    for num in [
        "-0",
        "-0.0",
        "0",
        "1",
        "-4.125",
        "3e2",
        "-9.21E-110",
        "1e309",
        "3.141592653589793",
        "999999999999999",
        "0.0000000000001",
        "1.1.2",
        "1e",
        "+1",
        "00",
        "0.",
        "-.5",
        "-",
        "",
        "true",
        "1 2",
        "-00.07",
    ] {
        let example = format!("{{\"station\":\"river\",\"temp\":{num}}}\n");
        let _ = compare(example.as_bytes(), &mut buf);
    }
    // Vary token lengths and decimal placement independently of the weather data.
    let mut rng = corpus::Rng(279647);
    for n in 0..2048 {
        let scale = rng.below(16);
        let digits = rng.below(1_000_000_000);
        let mut value = format!("{digits:0width$}", width = scale + 1);
        if scale != 0 {
            value.insert(value.len() - scale, '.');
        }
        if n % 2 == 0 {
            value.insert(0, '-');
        }
        let row = format!(
            "{{\"station\":\"{}\",\"temp\":{value}}}\n",
            "s".repeat(n % 130)
        );
        assert_eq!(compare(row.as_bytes(), &mut buf), Ok(1));
    }
    // Corrupt each byte of a long string, structural tokens and numeric bytes.
    let sample = format!(
        "{{\"station\":\"{}\",\"temp\":-91.48}}\n",
        "λ;ab".repeat(20)
    );
    for i in 0..sample.len() {
        let mut changed = sample.as_bytes().to_vec();
        for c in [0, 1, 9, 10, 13, 31, 32, 34, 44, 48, 58, 92, 127, 128, 255] {
            changed[i] = c;
            let _ = compare(&changed, &mut buf);
        }
    }
}

fn consume(obs: Observation<'_>) {
    black_box(obs);
}

fn optimized<const MODE: u8>(data: &[u8], out: &mut [u32]) -> usize {
    let n = index::<MODE>(data, out);
    read::<true>(data, as_positions(&out[..n]), consume).expect("typed JSON line")
}

fn optimized_stream(data: &[u8], _: &mut [u32]) -> usize {
    read::<true>(data, memchr::memchr_iter(b'\n', data), consume).expect("typed JSON line")
}

fn baseline(data: &[u8], _: &mut [u32]) -> usize {
    original::typed_lines(data, memchr::memchr_iter(b'\n', data))
}

fn baseline_pare<const MODE: u8>(data: &[u8], out: &mut [u32]) -> usize {
    let n = index::<MODE>(data, out);
    original::typed_lines(data, as_positions(&out[..n]))
}

type Reader = fn(&[u8], &mut [u32]) -> usize;
const VARIANTS: [(&str, Reader, bool); 8] = [
    ("serde_stream", baseline, false),
    ("serde_pare", baseline_pare::<PARE>, true),
    ("serde_pare32", baseline_pare::<OLD>, true),
    ("fast_pare32", optimized::<OLD>, true),
    ("fast_stream", optimized_stream, false),
    ("fast_batch", optimized::<BATCH>, true),
    ("fast_native", optimized::<NATIVE>, true),
    ("fast_pare", optimized::<PARE>, true),
];

fn main() {
    checks();
    let (data, count) = corpus::records(32 * corpus::MIB, corpus::Format::Json);
    let mut out = vec![0u32; data.len() + 1];
    let ends = lf_offsets(&data);
    assert_eq!(ends.len(), count);
    assert_eq!(compare(&data, &mut out), Ok(count));
    let hits = simdutf8::basic::from_utf8(&data).map_or(0, |s| {
        s.split_terminator('\n')
            .filter(|line| compact(line).is_some())
            .count()
    });
    eprintln!("Checked every LF position, station and f64 bit pattern in {count} rows. Edge cases passed.");
    eprintln!(
        "Guarded parser used compact path for {hits}/{count} rows ({:.5}%), fallback for {}.",
        100.0 * (hits as f64) / (count as f64),
        count - hits
    );
    for (_, f, stores) in VARIANTS {
        out[..=count].fill(u32::MAX);
        assert_eq!(f(black_box(&data), black_box(&mut out)), count);
        assert_eq!(out[count], u32::MAX);
        if stores {
            assert_eq!(&out[..count], ends.as_slice());
        }
    }
    if std::env::args().nth(1).as_deref() == Some("--check") {
        return;
    }
    println!("round,slot,variant,bytes,rows,ns");
    let rounds: usize = std::env::var("ROUNDS")
        .unwrap_or("24".into())
        .parse()
        .unwrap();
    assert!(rounds > 0 && rounds % VARIANTS.len() == 0);
    // In each group of eight rounds, every arm runs once in every slot.
    // Each ordered pair appears once as consecutive arms within a round.
    for r in 0..rounds {
        for (slot, delta) in [0, 1, 7, 2, 6, 3, 5, 4].into_iter().enumerate() {
            let (name, f, stores) = VARIANTS[(r + delta) % VARIANTS.len()];
            out[..=count].fill(u32::MAX);
            let now = Instant::now();
            let result = black_box(f(black_box(&data), black_box(&mut out)));
            let ns = now.elapsed().as_nanos();
            assert_eq!(result, count);
            assert_eq!(out[count], u32::MAX);
            if stores {
                assert_eq!(&out[..count], ends.as_slice());
            }
            println!("{r},{slot},{name},{},{result},{ns}", data.len());
        }
    }
}
