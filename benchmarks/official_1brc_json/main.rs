#![forbid(unsafe_code)]

mod corpus;
mod kernels;
mod timing;

use corpus::{MIB, ROWS};
use std::fmt::Write;
use timing::{ASCII, FULL, LONG, Suite};

#[cfg(not(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "bmi1",
    target_feature = "popcnt"
)))]
compile_error!("Track 1 requires Linux x86-64 AVX2/BMI1/POPCNT. Refusing to time a fallback.");

const WEATHER: [u8; 4] = *b";\n\r\0";
const JSON: [u8; 4] = *b",:\"\n";
const STRING_END: [u8; 4] = *b"\"\\\n\r";
const CSV: [u8; 4] = *b",\"\n\r";

// Constant selection keeps the callers identical and allows normal rustc inlining.
fn find<const P: bool>(s: &[u8], [a, b, c, d]: [u8; 4]) -> usize {
    if P {
        pare::find_delim4(s, a, b, c, d)
    } else {
        kernels::find_delim4(s, a, b, c, d)
    }
}

fn ascii<const P: bool>(s: &[u8]) -> usize {
    if P {
        pare::find_non_ascii(s)
    } else {
        kernels::find_non_ascii(s)
    }
}

fn rows<const P: bool>(s: &[u8]) -> usize {
    if P {
        pare::count_byte(s, b'\n')
    } else {
        kernels::count_byte(s, b'\n')
    }
}

fn payload<const P: bool>(s: &[u8]) -> usize {
    find::<P>(s, STRING_END)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Stats {
    min: i32,
    max: i32,
    sum: i64,
    count: u32,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Station<'a> {
    name: &'a [u8],
    stats: Stats,
}

#[derive(Debug, Eq, PartialEq)]
struct Report<'a> {
    stations: Vec<Station<'a>>,
    text: String,
    hash: u64,
}

fn temperature(field: &[u8]) -> i32 {
    let (sign, digits) = match field.strip_prefix(b"-") {
        Some(d) => (-1, d),
        None => (1, field),
    };
    let digit = |d: u8| i32::from(d - b'0');
    sign * match *digits {
        [a, b'.', b] => digit(a) * 10 + digit(b),
        [a, b, b'.', c] => digit(a) * 100 + digit(b) * 10 + digit(c),
        _ => panic!("invalid temperature"),
    }
}

fn render(stations: Vec<Station<'_>>) -> Report<'_> {
    let mut text = String::from("{");
    for (i, Station { name, stats: s }) in stations.iter().enumerate() {
        if i != 0 {
            text.push_str(", ");
        }
        text.push_str(std::str::from_utf8(name).unwrap());
        let n = i64::from(s.count);
        // Exact nearest tenth, with ties towards positive infinity (Math.round).
        let mean = (2 * s.sum + n).div_euclid(2 * n);
        for (sep, t) in [
            ('=', i64::from(s.min)),
            ('/', mean),
            ('/', i64::from(s.max)),
        ] {
            let sign = if t < 0 { "-" } else { "" };
            write!(text, "{sep}{sign}{}.{}", t.abs() / 10, t.abs() % 10).unwrap();
        }
    }
    text.push('}');
    let hash = fnv1a(text.as_bytes());
    Report {
        stations,
        text,
        hash,
    }
}

fn aggregate<const P: bool>(mut buf: &[u8]) -> Report<'_> {
    // Borrow the original name bytes. Hash collisions always compare the full key.
    // At most 512 generated keys, so an empty slot is guaranteed.
    const CAP: usize = 1024;
    let mut table = vec![Station::default(); CAP];
    while !buf.is_empty() {
        let end = find::<P>(buf, WEATHER);
        assert_eq!(buf[end], b';');
        let name = &buf[..end];
        buf = &buf[end + 1..];
        let end = find::<P>(buf, WEATHER);
        assert_eq!(buf[end], b'\n');
        let t = temperature(&buf[..end]);
        buf = &buf[end + 1..];

        let mut slot = fnv1a(name) as usize & (CAP - 1);
        loop {
            let entry = &mut table[slot];
            let s = &mut entry.stats;
            if s.count == 0 {
                entry.name = name;
                *s = Stats {
                    min: t,
                    max: t,
                    sum: i64::from(t),
                    count: 1,
                };
                break;
            }
            if entry.name == name {
                s.min = s.min.min(t);
                s.max = s.max.max(t);
                s.sum += i64::from(t);
                s.count += 1;
                break;
            }
            slot = (slot + 1) & (CAP - 1);
        }
    }
    table.retain(|entry| entry.stats.count > 0);
    table.sort_unstable_by_key(|s| s.name);
    render(table)
}

// Each invocation receives the whole unconsumed suffix, including the next hit.
fn offsets<const P: bool>(s: &[u8], keys: [u8; 4]) -> impl Iterator<Item = usize> + '_ {
    let mut from = 0;
    std::iter::from_fn(move || {
        if from == s.len() {
            return None;
        }
        let pos = from + find::<P>(&s[from..], keys);
        if pos == s.len() {
            from = pos;
            return None;
        }
        from = pos + 1;
        Some(pos)
    })
}

#[derive(Debug, Default, Eq, PartialEq)]
struct Scan {
    hits: usize,
    sum_offsets: usize,
}

fn tally(iter: impl Iterator<Item = usize>) -> Scan {
    iter.fold(Scan::default(), |mut scan, i| {
        scan.hits += 1;
        scan.sum_offsets += i;
        scan
    })
}

// Outside timing, compare every offset to direct byte enumeration, including
// any tail after the final match. No reliance on hash equality or counts alone.
fn verify_positions(s: &[u8], keys: [u8; 4]) -> Scan {
    let mut n = offsets::<false>(s, keys);
    let mut p = offsets::<true>(s, keys);
    let expected = tally(s.iter().enumerate().filter_map(|(i, b)| {
        if !keys.contains(b) {
            return None;
        }
        assert_eq!(n.next(), Some(i));
        assert_eq!(p.next(), Some(i));
        Some(i)
    }));
    assert_eq!(n.next(), None);
    assert_eq!(p.next(), None);
    expected
}

fn weather_scan<const P: bool>(s: &[u8]) -> Scan {
    tally(offsets::<P>(s, WEATHER))
}

fn json_scan<const P: bool>(s: &[u8]) -> Scan {
    tally(offsets::<P>(s, JSON))
}

#[derive(Debug, Eq, PartialEq)]
struct CsvResult {
    rows: usize,
    separators: usize,
    ascii_offset: usize,
    scan: Scan,
}

fn csv_scan<const P: bool>(s: &[u8]) -> CsvResult {
    let rows = rows::<P>(s);
    let mut quoted = false;
    let mut separators = 0;
    // An escaped pair of quotes toggles twice. Commas inside quotes are data.
    let scan = tally(offsets::<P>(s, CSV).inspect(|&i| match s[i] {
        b'"' => quoted = !quoted,
        b',' if !quoted => separators += 1,
        _ => (),
    }));
    assert!(!quoted);
    CsvResult {
        rows,
        separators,
        ascii_offset: ascii::<P>(s),
        scan,
    }
}

fn boundary_checks() {
    for len in [
        0, 1, 7, 31, 32, 33, 63, 64, 95, 96, 127, 128, 129, 255, 256, 257, 511,
    ] {
        let mut data = vec![b'a'; len + 1];
        let s = &mut data[1..]; // Deliberately unaligned.
        for pos in 0..=len {
            if pos < len {
                s[pos] = 0x80;
            }
            for i in 0..4 {
                let mut keys = JSON;
                keys[i] = 0x80;
                assert_eq!(find::<false>(s, keys), pos);
                assert_eq!(find::<true>(s, keys), pos);
            }
            assert_eq!(ascii::<false>(s), pos);
            assert_eq!(ascii::<true>(s), pos);
            assert_eq!(s.is_ascii(), pos == len);
            let count = usize::from(pos < len);
            assert_eq!(kernels::count_byte(s, 0x80), count);
            assert_eq!(pare::count_byte(s, 0x80), count);
            if pos < len {
                s[pos] = b'a';
            }
        }
        assert_eq!(pare::count_byte(s, b'a'), len);
    }
    let fixture = b"Z;-0.1\nA;99.9\nZ;0.0\nA;-99.9\nC;1.1\nC;1.2\n";
    let report = aggregate::<false>(fixture);
    assert_eq!(report, aggregate::<true>(fixture));
    assert_eq!(
        report.text,
        "{A=-99.9/0.0/99.9, C=1.1/1.2/1.2, Z=-0.1/0.0/0.0}"
    );
}

fn dump_if_requested(file: &str, data: &[u8]) {
    if std::env::var("DUMP_CORPORA").as_deref() == Ok("1") {
        std::fs::write(format!(".build/{file}"), data).unwrap();
    }
}

fn run_weather(suite: &mut Suite) {
    let (s, oracle) = corpus::weather();
    let expected = render(oracle);
    assert!(s.is_ascii());
    let avg_name = expected
        .stations
        .iter()
        .map(|st| st.name.len() * st.stats.count as usize)
        .sum::<usize>() as f64
        / ROWS as f64;
    dump_if_requested("measurements.txt", &s);
    dump_if_requested("aggregate.txt", expected.text.as_bytes());
    let scan = verify_positions(&s, WEATHER);
    assert_eq!(scan.hits, 2 * ROWS);
    let full_notes = format!(
        "rows={ROWS} stations={} avg_name_bytes={avg_name:.3} fnv1a64={:016x}",
        expected.stations.len(),
        expected.hash
    );
    suite.run(
        FULL,
        &s,
        expected,
        (aggregate::<false>, aggregate::<true>),
        full_notes,
    );
    suite.run(
        "1brc_row_count_140MB",
        &s,
        ROWS,
        (rows::<false>, rows::<true>),
        format!("LF={ROWS}"),
    );
    suite.run(
        ASCII,
        &s,
        s.len(),
        (ascii::<false>, ascii::<true>),
        format!("offset={} all_ascii=true", s.len()),
    );
    suite.run(
        "1brc_delimiters_only_10M_rows",
        &s,
        scan,
        (weather_scan::<false>, weather_scan::<true>),
        format!(
            "diagnostic hits={} bytes_per_hit={:.3}",
            2 * ROWS,
            s.len() as f64 / (2 * ROWS) as f64
        ),
    );
}

fn run_json(suite: &mut Suite) {
    let json = corpus::ndjson();
    let s = &json.bytes;
    dump_if_requested("tweets.ndjson", s);
    let regular = &s[..json.regular_end];
    let payload_buf = &s[json.quoted];
    assert_eq!(payload_buf.last(), Some(&b'"'));
    assert_eq!(
        verify_positions(payload_buf, STRING_END),
        Scan {
            hits: 1,
            sum_offsets: 4 * MIB
        }
    );
    let full = verify_positions(s, JSON);
    let short = verify_positions(regular, JSON);
    let notes = format!(
        "records={} raw_hits={} bytes_per_hit={:.3}",
        json.records,
        full.hits,
        s.len() as f64 / full.hits as f64
    );
    suite.run(
        "json_structural_scan_32MB",
        s,
        full,
        (json_scan::<false>, json_scan::<true>),
        notes,
    );
    suite.run(
        LONG,
        payload_buf,
        4 * MIB,
        (payload::<false>, payload::<true>),
        "payload_bytes=4194304 closing_quote_included=true batch=32".into(),
    );
    let notes = format!(
        "diagnostic records={} raw_hits={} bytes_per_hit={:.3}",
        json.records - 1,
        short.hits,
        regular.len() as f64 / short.hits as f64
    );
    suite.run(
        "json_regular_records_only",
        regular,
        short,
        (json_scan::<false>, json_scan::<true>),
        notes,
    );
}

fn run_csv(suite: &mut Suite) {
    let (s, lines) = corpus::csv();
    dump_if_requested("logs.csv", &s);
    assert!(s.is_ascii());
    let scan = verify_positions(&s, CSV);
    let notes = format!(
        "rows={lines} columns=8 raw_hits={} bytes_per_hit={:.3} passes=3",
        scan.hits,
        s.len() as f64 / scan.hits as f64
    );
    let expected = CsvResult {
        rows: lines,
        separators: lines * 7,
        ascii_offset: s.len(),
        scan,
    };
    suite.run(
        "csv_row_and_delim_scan_32MB",
        &s,
        expected,
        (csv_scan::<false>, csv_scan::<true>),
        notes,
    );
}

fn run_stride_controls(suite: &mut Suite) {
    // Same footprint and keys, changing only the spacing. Predictable by design.
    let mut s = vec![b'x'; 32 * MIB];
    for (name, step) in [("stride_8B_control", 8), ("stride_256B_control", 256)] {
        s.fill(b'x');
        for chunk in s.chunks_exact_mut(step) {
            chunk[step - 1] = b',';
        }
        let scan = verify_positions(&s, JSON);
        assert_eq!(scan.hits, s.len() / step);
        suite.run(
            name,
            &s,
            scan,
            (json_scan::<false>, json_scan::<true>),
            format!("diagnostic fixed_bytes_per_hit={step}"),
        );
    }
}

fn main() {
    boundary_checks();
    let mut suite = Suite::new();
    run_weather(&mut suite);
    run_json(&mut suite);
    run_csv(&mut suite);
    run_stride_controls(&mut suite);
    suite.finish();
}
