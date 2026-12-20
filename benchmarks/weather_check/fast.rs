//! Shared downstream logic for the new scanner comparisons.
//! Inputs are valid records with nonempty names and temperatures of the form
//! -?D[D].D. Like the original fixture, a complete row must fit in one chunk.
#![forbid(unsafe_code)]
use super::{Report, Station, Stats, batched, finish, new_kernels};

const CHUNK: usize = 32768;

#[derive(Copy, Clone, Default)]
#[repr(align(64))]
struct Slot<'a> {
    key: u128,
    row: Station<'a>,
}

const MASKS: [u128; 17] = {
    let mut masks = [0u128; 17];
    let mut i = 1;
    while i <= 16 {
        masks[i] = (masks[i - 1] << 8) | 255;
        i += 1;
    }
    masks
};

/// The key includes the terminating semicolon for names below 16 bytes. Two longer
/// names with identical prefixes must still pass a full-slice comparison.
#[inline(always)]
fn key(buf: &[u8], start: usize, len: usize) -> u128 {
    let data = &buf[start..];
    let bytes = if let Some(head) = data.first_chunk::<16>() {
        *head
    } else {
        let mut last = [0; 16];
        last[..=len].copy_from_slice(&data[..=len]);
        last
    };
    u128::from_le_bytes(bytes) & MASKS[(len + 1).min(16)]
}

#[inline(always)]
fn hash(k: u128) -> usize {
    let mixed = (k as u64) ^ ((k >> 64) as u64).rotate_left(27);
    (mixed.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as usize
}

// The last four bytes are ";d.d", "-d.d" or "dd.d". Neither ';' nor '-'
// can supply a tens digit. The sign is always at the start of the field.
#[inline(always)]
fn parse(buf: &[u8], semi: usize, nl: usize) -> i32 {
    let v = u32::from_le_bytes(buf[nl - 4..nl].try_into().unwrap()) ^ 0x30303030;
    let tens = v & 255;
    let tens = if tens <= 9 { tens * 100 } else { 0 };
    let t = (tens + ((v >> 8) & 15) * 10 + (v >> 24)) as i32;
    if buf[semi + 1] == b'-' { -t } else { t }
}

struct Table<'a> {
    slots: Vec<Slot<'a>>,
    used: usize,
}

impl<'a> Table<'a> {
    fn new() -> Self {
        Self {
            slots: vec![Slot::default(); 4096],
            used: 0,
        }
    }

    #[cold]
    fn grow(&mut self) {
        let mut larger = vec![Slot::default(); self.slots.len() * 2];
        let mask = larger.len() - 1;
        for s in &self.slots {
            if s.row.stats.count == 0 {
                continue;
            }
            let mut pos = hash(s.key) & mask;
            while larger[pos].row.stats.count != 0 {
                pos = (pos + 1) & mask;
            }
            larger[pos] = *s;
        }
        self.slots = larger;
    }

    #[inline(always)]
    fn row(&mut self, buf: &'a [u8], start: usize, semi: usize, nl: usize) {
        let len = semi - start;
        let k = key(buf, start, len);
        let t = parse(buf, semi, nl);
        let mask = self.slots.len() - 1;
        let pos = hash(k) & mask;
        let slot = &mut self.slots[pos];
        if (slot.key == k) & (len < 16) {
            let s = &mut slot.row.stats;
            s.min = s.min.min(t);
            s.max = s.max.max(t);
            s.sum += i64::from(t);
            s.count += 1;
        } else {
            self.resolve(pos, k, &buf[start..semi], t);
        }
    }

    #[cold]
    fn resolve(&mut self, mut pos: usize, k: u128, name: &'a [u8], t: i32) {
        let mask = self.slots.len() - 1;
        loop {
            let slot = &mut self.slots[pos];
            if slot.row.stats.count == 0 {
                slot.key = k;
                slot.row = Station {
                    name,
                    stats: Stats {
                        min: t,
                        max: t,
                        sum: t.into(),
                        count: 1,
                    },
                };
                self.used += 1;
                if self.used * 2 == self.slots.len() {
                    self.grow();
                }
                return;
            }
            if slot.row.name == name {
                let s = &mut slot.row.stats;
                s.min = s.min.min(t);
                s.max = s.max.max(t);
                s.sum += i64::from(t);
                s.count += 1;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn report(self) -> Report<'a> {
        finish(
            self.slots
                .into_iter()
                .filter(|e| e.row.stats.count > 0)
                .map(|e| e.row)
                .collect(),
        )
    }
}

pub fn stream(buf: &[u8]) -> Report<'_> {
    let mut table = Table::new();
    let mut iter = memchr::memchr2_iter(b';', b'\n', buf);
    let mut start = 0;
    while let Some(semi) = iter.next() {
        let nl = iter.next().unwrap();
        table.row(buf, start, semi, nl);
        start = nl + 1;
    }
    table.report()
}

pub fn batch<const MODE: usize>(mut buf: &[u8]) -> Report<'_> {
    let mut table = Table::new();
    let mut scratch = vec![0u32; CHUNK];
    while !buf.is_empty() {
        let mut end = buf.len().min(CHUNK);
        while end > 0 && buf[end - 1] != b'\n' {
            end -= 1;
        }
        assert!(end > 0, "unterminated or oversized row");
        let part = &buf[..end];
        buf = &buf[end..];
        let n = match MODE {
            0 => new_kernels::v11_index_delim2(part, b';', b'\n', &mut scratch),
            3 => super::legacy::index32(part, b';', b'\n', &mut scratch),
            1 => batched::v11_index_delim2(part, b';', b'\n', &mut scratch),
            _ => {
                let mut k = 0;
                for pos in memchr::memchr2_iter(b';', b'\n', part) {
                    scratch[k] = pos as u32;
                    k += 1;
                }
                k
            }
        };
        assert_eq!(n % 2, 0);
        let mut start = 0;
        for pair in scratch[..n].chunks_exact(2) {
            let semi = pair[0] as usize;
            let nl = pair[1] as usize;
            table.row(part, start, semi, nl);
            start = nl + 1;
        }
    }
    table.report()
}

/// Exercise the unusual paths outside timing. These records do not become
/// part of the timed corpus, and every call creates a fresh table.
pub fn check_edges() {
    use super::{aggregate, render, temperature};
    use std::fmt::Write as _;
    for tenths in -999i32..=999 {
        let sign = if tenths < 0 { "-" } else { "" };
        let magnitude = tenths.abs();
        let s = format!("X;{sign}{}.{}\n", magnitude / 10, magnitude % 10);
        let b = s.as_bytes();
        assert_eq!(parse(b, 1, b.len() - 1), temperature(&b[2..b.len() - 1]));
        assert_eq!(parse(b, 1, b.len() - 1), tenths);
    }
    let methods: [fn(&[u8]) -> Report<'_>; 5] =
        [batch::<0>, batch::<1>, batch::<2>, batch::<3>, stream];
    let mut fixture = String::new();
    for body in ["", "A;0.0\n", "a;1.1\nab;2.2\na;3.3\n", "X;-0.0\n"] {
        for f in methods {
            assert_eq!(f(body.as_bytes()), aggregate::<false>(body.as_bytes()));
        }
    }
    for _ in 0..12 {
        for n in 1..=100 {
            writeln!(fixture, "{};-99.9", "a".repeat(n)).unwrap();
            writeln!(fixture, "{};99.9", "a".repeat(n)).unwrap();
        }
        fixture.push_str("Nairobi;1.2\nLisbon;-8.1\nLondon;3.4\nÖrebro;-0.2\nA;3.5\n");
    }
    let expected = aggregate::<false>(fixture.as_bytes());
    for f in methods {
        assert_eq!(f(fixture.as_bytes()), expected);
    }
    // Grow past the initial half-full threshold, beyond the old parser's
    // fixed table capacity. Each expected row is supplied independently.
    let names: Vec<_> = (0..2500).map(|i| format!("test-{i:04}")).collect();
    let data = names
        .iter()
        .map(|n| format!("{n};5.5\n"))
        .collect::<String>();
    let gold = render(
        names
            .iter()
            .map(|n| Station {
                name: n.as_bytes(),
                stats: Stats {
                    min: 55,
                    max: 55,
                    count: 1,
                    sum: 55,
                },
            })
            .collect(),
    );
    for f in methods {
        assert_eq!(f(data.as_bytes()), gold);
    }
}
