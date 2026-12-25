//! Compressed bitmaps and columns of numbers.
use crate::{Rng, Sum, drive};
use pco::ChunkConfig;
use pco::standalone::{simple_compress, simple_decompress};
use roaring::RoaringBitmap;

pub struct Postings {
    lists: Vec<RoaringBitmap>,
    asked: Vec<u32>,
}

/// Row ids as an index over an event table has them: some values fill whole ranges, some come in bursts, most are rare and scattered.
fn postings() -> Postings {
    let mut r = Rng::new(0x0a11_ce01);
    let rows = 3 << 20;
    let mut lists = Vec::new();
    for i in 0..10 {
        let (mut ids, wanted) = (Vec::new(), [48_000, 40_000, 32_000, 24_000, 18_000, 14_000, 10_000, 7_000, 4_500, 2_500][i]);
        while ids.len() < wanted {
            match r.below(100) {
                0..3 => {
                    let start = r.below(rows - 6000);
                    ids.extend((start..start + 500 + r.skewed(5000)).map(|x| x as u32));
                }
                3..40 => {
                    let start = r.below(rows - 4000);
                    let step = 1 + r.below(12);
                    ids.extend((0..20 + r.below(200)).map(|k| (start + k * step) as u32));
                }
                _ => ids.extend((0..16).map(|_| r.skewed(rows) as u32)),
            }
        }
        ids.truncate(wanted);
        lists.push(ids.into_iter().collect());
    }
    Postings { lists, asked: (0..3000).map(|_| r.skewed(rows) as u32).collect() }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_roaring_setops(s: &mut Postings) -> (Vec<RoaringBitmap>, u64) {
    let (mut out, mut sum) = (Vec::new(), 0u64);
    for _ in 0..4 {
        out.clear();
        for i in 0..s.lists.len() {
            let (a, b, c) = (&s.lists[i], &s.lists[(i + 1) % s.lists.len()], &s.lists[(i + 4) % s.lists.len()]);
            let both = a & b;
            let any = &both | c;
            sum += a.intersection_len(c) + b.union_len(c);
            out.push(&any ^ a);
            out.push(b - c);
            out.push(any);
        }
    }
    for (i, &x) in s.asked.iter().enumerate() {
        let list = &s.lists[i % s.lists.len()];
        sum = sum.wrapping_mul(31) + list.rank(x) + list.contains(x) as u64;
    }
    (out, sum)
}

pub fn roaring_setops(name: &str) {
    drive(name, postings(), |_| (), work_roaring_setops, |_, (sets, n)| {
        let mut sum = Sum::new();
        sum.add(*n);
        for s in sets {
            sum.add(s.len());
            s.iter().for_each(|x| sum.add(x as u64));
        }
        sum.end()
    });
}

pub struct Columns {
    whole: Vec<Vec<i64>>,
    real: Vec<Vec<f32>>,
}

const ROWS: usize = 12_500;

/// Eight columns, 100 000 numbers: times with jitter, a counter with resets, a skewed size and a state, and four sensors with a few decimals.
fn columns() -> Columns {
    let mut r = Rng::new(0x0a11_ce02);
    let (mut at, mut count, mut state) = (1_700_000_000_000i64, 0i64, 0i64);
    let mut whole = vec![Vec::new(); 4];
    let mut real = vec![Vec::new(); 4];
    let mut level = [21.5f64, 1013.2, 0.42, 48.1];
    for _ in 0..ROWS {
        at += 1000 + (r.normal() * 4.0) as i64 + if r.below(400) == 0 { 60_000 } else { 0 };
        count = if r.below(3000) == 0 { 0 } else { count + r.skewed(900) as i64 };
        state = if r.below(60) == 0 { r.below(7) as i64 } else { state };
        whole[0].push(at);
        whole[1].push(count);
        whole[2].push(64 * (1 + r.skewed(4000) as i64) + if r.below(5) == 0 { r.below(64) as i64 } else { 0 });
        whole[3].push(state);
        for (k, (step, digits)) in [(0.05, 100.0), (0.2, 10.0), (0.004, 10_000.0), (0.6, 1e9)].into_iter().enumerate() {
            level[k] += r.normal() * step;
            real[k].push(((level[k] * digits).round() / digits) as f32);
        }
    }
    Columns { whole, real }
}

type Packed = (Vec<Vec<u8>>, Vec<Vec<i64>>, Vec<Vec<f32>>);

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_pco_telemetry(s: &mut Columns) -> Packed {
    let config = ChunkConfig::default();
    let (mut packed, mut whole, mut real) = (Vec::new(), Vec::new(), Vec::new());
    for c in &s.whole {
        let bytes = simple_compress(c, &config).unwrap();
        whole.push(simple_decompress::<i64>(&bytes).unwrap());
        packed.push(bytes);
    }
    for c in &s.real {
        let bytes = simple_compress(c, &config).unwrap();
        real.push(simple_decompress::<f32>(&bytes).unwrap());
        packed.push(bytes);
    }
    (packed, whole, real)
}

pub fn pco_telemetry(name: &str) {
    drive(name, columns(), |_| (), work_pco_telemetry, |s, (packed, whole, real)| {
        assert!(s.whole == *whole && s.real == *real);
        let mut sum = Sum::new();
        packed.iter().for_each(|b| sum.bytes(b));
        sum.end()
    });
}
