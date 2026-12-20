// Deterministic synthetic fixtures. Only finished records enter a benchmark.
use std::fmt::Write;

pub const MIB: usize = 1 << 20;

const CITIES: &[&str] = &[
    "San Francisco",
    "Cape Town",
    "Johannesburg",
    "New York City",
    "Bergen Flesland",
    "Rio de Janeiro",
    "Buenos Aires",
    "Cabo San Lucas",
    "Southampton",
    "San Antonio",
    "Washington DC",
    "Salt Lake City",
    "Fort Lauderdale",
    "Saint Petersburg",
    "West Palm Beach",
    "Minneapolis",
    "Anchorage Airport",
    "Sydney Observatory",
    "Santa Cruz de Tenerife",
    "Kuala Lumpur",
    "Singapore",
    "Wellington",
    "Abu Dhabi",
    "City of San Marino",
];

pub struct Rng(pub u64);

impl Rng {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as usize % n
    }
}

#[derive(Clone, Copy)]
pub enum Format {
    Weather,
    Csv,
    Json,
    SparseJson,
}

/// Counts come from the generator, independently of the parsers.
pub fn records(size: usize, kind: Format) -> (Vec<u8>, usize) {
    let mut rng = Rng(93271);
    let mut data = String::with_capacity(size);
    let mut line = String::new();
    let mut rows = 0;
    loop {
        line.clear();
        let name = CITIES[rng.below(CITIES.len())];
        let t = rng.below(1000) as i32 - 400;
        let sign = if t < 0 { "-" } else { "" };
        let (whole, frac) = (t.abs() / 10, t.abs() % 10);
        match kind {
            Format::Weather => writeln!(line, "{name};{sign}{whole}.{frac}").unwrap(),
            Format::Csv => {
                let msg = [
                    "reading accepted",
                    "offline, retry requested",
                    "device reported \"\"low battery\"\"",
                    "calibration due",
                ][rng.below(4)];
                let s = rows % 60;
                let m = rows / 60 % 60;
                let h = rows / 3600 % 24;
                writeln!(line, "2026-05-18T{h:02}:{m:02}:{s:02}Z,{rows:07},{name},{sign}{whole}.{frac},us-west,\"{msg}\",{}",rng.below(1000)).unwrap();
            }
            Format::Json | Format::SparseJson => {
                let id = rng.below(100_000);
                write!(
                    line,
                    "{{\"station\":\"{name} Airport / weather network / node {id:05}"
                )
                .unwrap();
                if matches!(kind, Format::SparseJson) {
                    // Stretch just the string for a deliberately sparse control.
                    while line.len() < 2544 {
                        line.push('x');
                    }
                }
                writeln!(line, "\",\"temp\":{sign}{whole}.{frac}}}").unwrap();
            }
        }
        if data.len() + line.len() > size {
            break;
        }
        data.push_str(&line);
        rows += 1;
    }
    // Finish exactly at size, without a partial final record.
    assert_eq!(data.pop(), Some('\n'));
    let pad = size - data.len() - 1;
    match kind {
        Format::Weather => data.insert_str(data.rfind(';').unwrap(), &"x".repeat(pad)),
        Format::Csv | Format::Json | Format::SparseJson => data.push_str(&" ".repeat(pad)),
    }
    data.push('\n');
    assert_eq!(data.len(), size);
    (data.into_bytes(), rows)
}

pub fn stride(size: usize, step: usize) -> Vec<u8> {
    let mut buf = vec![b'a'; size];
    for (i, b) in buf.iter_mut().skip(step - 1).step_by(step).enumerate() {
        *b = b";\n"[i % 2];
    }
    buf
}

/// Human-like AT/GC frequencies. The raw FASTA includes a lowercase header
/// and 60-column wrapping. Reverse complement gets only the base sequence.
pub fn fasta(size: usize) -> (Vec<u8>, Vec<u8>) {
    let mut rng = Rng(42);
    let mut data = Vec::with_capacity(size);
    data.extend_from_slice(b">synthetic dna\n");
    let mut bases = Vec::with_capacity(size);
    while data.len() < size {
        let width = 60.min(size - data.len() - 1);
        for _ in 0..width {
            let base = b"AAACCGGTTT"[rng.below(10)];
            bases.push(base);
            data.push(base);
        }
        data.push(b'\n');
    }
    (data, bases)
}
