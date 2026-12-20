//! End-to-end parser controls. All rows are data, and every parse error is fatal.

use serde::{de::IgnoredAny, Deserialize};
use std::hint::black_box;

// Directly feed the same production CSV engine. It still unescapes and copies
// fields and writes field ends. Only the high-level reader is bypassed.
pub fn csv_core_bytes(mut buf: &[u8]) -> [usize; 2] {
    use csv_core::ReadRecordResult::*;

    let mut reader = csv_core::Reader::new();
    let mut data = [0; 8192];
    let mut ends = [0; 64];
    let (mut rows, mut fields) = (0, 0);
    loop {
        let (status, consumed, written, nfields) = reader.read_record(buf, &mut data, &mut ends);
        black_box((&data[..written], &ends[..nfields]));
        buf = &buf[consumed..];
        fields += nfields;
        match status {
            Record => rows += 1,
            End => return [rows, fields],
            // Counts accumulate across chunks. An empty input flushes the final row.
            InputEmpty | OutputFull | OutputEndsFull => continue,
        }
    }
}

pub fn csv_bytes(buf: &[u8]) -> [usize; 2] {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_reader(buf);
    let mut record = csv::ByteRecord::new();
    let (mut rows, mut fields) = (0, 0);
    while reader
        .read_byte_record(&mut record)
        .expect("CSV byte record")
    {
        fields += black_box(&record).len();
        rows += 1;
    }
    [rows, fields]
}

pub fn csv_strings(buf: &[u8]) -> [usize; 2] {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_reader(buf);
    let mut record = csv::StringRecord::new();
    let (mut rows, mut fields) = (0, 0);
    while reader.read_record(&mut record).expect("CSV string record") {
        fields += black_box(&record).len();
        rows += 1;
    }
    [rows, fields]
}

fn count_json<'a, T: Deserialize<'a>>(buf: &'a [u8]) -> usize {
    let mut count = 0;
    for value in serde_json::Deserializer::from_slice(buf).into_iter::<T>() {
        black_box(value.expect("NDJSON object"));
        count += 1;
    }
    count
}

// Skips values without decoding strings as UTF-8 or converting numbers.
pub fn json_ignored(buf: &[u8]) -> usize {
    count_json::<IgnoredAny>(buf)
}

#[derive(Deserialize)]
#[allow(dead_code)] // Materialize both fields for black_box. Only the count is returned.
struct Observation<'a> {
    station: &'a str,
    temp: f64,
}

pub fn json_typed(buf: &[u8]) -> usize {
    count_json::<Observation<'_>>(buf)
}

pub fn json_dom(buf: &[u8]) -> usize {
    count_json::<serde_json::Value>(buf)
}

// An application-level comparison in which only the source of LF offsets
// changes. Require one object per line and a terminating LF in this fixture.
pub fn typed_lines(buf: &[u8], ends: impl Iterator<Item = usize>) -> usize {
    let mut next = 0;
    let mut rows = 0;
    for end in ends {
        let value: Observation<'_> = serde_json::from_slice(&buf[next..end]).expect("JSON line");
        black_box(value);
        rows += 1;
        next = end + 1;
    }
    assert_eq!(next, buf.len());
    rows
}
