//! For `test_pare_opt_x86_ext.py`: calls the same loop from two libraries on the same memory and compares everything that it left
//! behind. Built without any plugin. The memory lies between two pages without access, so a byte too many ends the process.
type F = unsafe extern "C" fn(*mut u8, *const u8, usize, u64, u64) -> u64;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d049bb133111eb);
        z ^ z >> 31
    }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}

// Zeros, subnormals, the smallest and largest normal numbers, ones, infinities, a NaN, a number that is rounded.
const F4: [u32; 14] = [0, 0x8000_0000, 1, 0x8000_0001, 0x007f_ffff, 0x0080_0000, 0x3f80_0000, 0xbf80_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x4b80_0001];
const F8: [u64; 14] = [0, 1 << 63, 1, 1 << 63 | 1, 0x000f_ffff_ffff_ffff, 0x0010_0000_0000_0000, 0x3ff0 << 48, 0xbff0 << 48, 0x7ff0 << 48, 0xfff0 << 48, 0x7ff8 << 48, 0x7fef_ffff_ffff_ffff, 0xffef_ffff_ffff_ffff, 0x4340_0000_0000_0001];

/// kind: 0 any bytes, 1 f32, 2 f64, 3 hexadecimal digits, 4 no zero byte; 3 and 4 with a byte that ends the loop now and then
fn fill(r: &mut Rng, m: &mut [u8], kind: u32) {
    let rare = r.below(3) == 0;
    let mut words = |r: &mut Rng, w: usize, f: &dyn Fn(&mut Rng) -> u64| for c in m.chunks_mut(w) { let x = f(r).to_le_bytes(); let n = c.len(); c.copy_from_slice(&x[..n]); };
    match kind {
        1 => words(r, 4, &|r| if r.below(3) == 0 { F4[r.below(14)] as u64 } else { ((r.next() % 2000) as f32 / 7.0 - 140.0).to_bits() as u64 }),
        2 => words(r, 8, &|r| if r.below(3) == 0 { F8[r.below(14)] } else { ((r.next() % 2000) as f64 / 7.0 - 140.0).to_bits() }),
        3 => words(r, 1, &|r| if rare && r.below(64) == 0 { b'g' as u64 } else { b"0123456789abcdefABCDEF"[r.below(22)] as u64 }),
        4 => words(r, 1, &|r| if rare && r.below(64) == 0 { 0 } else { 1 + r.below(255) as u64 }),
        _ => words(r, 8, &|r| r.next()),
    }
}

/// Equal, but for one thing that Rust and LLVM leave open: which NaN an operation gives. `start`: where the first number is. If source
/// and destination overlap, the loop may read the bytes of such a NaN again, as parts of other numbers. Then what comes behind it
/// is open too: `spread` counts the calls where that happened.
fn same(a: &[u8], b: &[u8], kind: u32, start: usize, overlap: bool, nans: &mut u64, spread: &mut u64) -> bool {
    if a == b { return true; }
    let w = match kind { 1 => 4, 2 => 8, _ => return false };
    if a[..start] != b[..start] { return false; }
    let nan = |x: &[u8]| if w == 4 { f32::from_le_bytes(x.try_into().unwrap()).is_nan() } else { f64::from_le_bytes(x.try_into().unwrap()).is_nan() };
    let (a, b) = (a[start..].chunks(w), b[start..].chunks(w));
    let before = *nans;
    for (x, y) in a.zip(b) {
        if x != y {
            if x.len() < w || !(nan(x) && nan(y)) {
                let open = overlap && *nans > before;
                *spread += open as u64;
                return open;
            }
            *nans += 1;
        }
    }
    true
}

/// `out`, `inp`: bytes per turn, and what comes on top. mode: 0 two pieces of memory, 1 both in one, 2 copy_back
#[repr(C)]
pub struct Shape { out: usize, out_more: usize, inp: usize, inp_more: usize, kind: u32, mode: u32 }

/// Every number of turns from `first` to `last`. dlo..dhi and slo..shi: three pages each, between pages without access.
/// Returns the number of calls, or !0 and in `report` what was called and the first byte that differs.
#[no_mangle]
pub unsafe extern "C" fn drive(f: F, g: F, s: *const Shape, dlo: *mut u8, dhi: *mut u8, slo: *mut u8, shi: *mut u8, first: usize, last: usize, seed: u64, report: *mut u64) -> u64 {
    let (s, mut r, mut calls, mut nans, mut spread) = (&*s, Rng(seed), 0u64, 0u64, 0u64);
    let size = dhi as usize - dlo as usize;
    let (mut before, mut left, mut input) = (vec![0u8; size], vec![0u8; size], vec![0u8; size]);
    let step = match s.kind { 1 => 4, 2 => 8, _ => 1 };
    // Compared is all that the loop may touch and 256 bytes on each side.
    let mut both = |r: &mut Rng, d: *mut u8, sp: *const u8, n: usize, a: u64, b: u64| -> bool {
        let at = d as usize - dlo as usize;
        let from = at.saturating_sub(if s.mode == 2 { a as usize + 256 } else { 1024 });
        let to = (at + s.out * n + s.out_more + 256).min(size);
        let m = core::slice::from_raw_parts_mut(dlo.add(from), to - from);
        fill(r, m, s.kind);
        before[..m.len()].copy_from_slice(m);
        let x = f(d, sp, n, a, b);
        left[..m.len()].copy_from_slice(m);
        m.copy_from_slice(&before[..m.len()]);
        let y = g(d, sp, n, a, b);
        if x == y && same(&left[..m.len()], m, s.kind, (at - from) % step, s.mode == 1, &mut nans, &mut spread) { return true; }
        let bad = left[..m.len()].iter().zip(m.iter()).position(|(p, q)| p != q).map_or(!0, |k| (k + from) as u64);
        for (i, v) in [at as u64, sp as u64, n as u64, a, b, x, y, bad].iter().enumerate() { *report.add(i) = *v; }
        false
    };
    let numbers = |r: &mut Rng| match (s.kind, r.below(2)) {
        (1, 0) => (1.7f32.to_bits() as u64, 90f32.to_bits() as u64),
        (1, _) => (F4[r.below(14)] as u64, F4[r.below(14)] as u64),
        (2, 0) => (1.7f64.to_bits(), 90f64.to_bits()),
        (2, _) => (F8[r.below(14)], F8[r.below(14)]),
        _ => (r.next(), r.next()),
    };
    for n in first..=last {
        let (o, i) = (s.out * n + s.out_more, s.inp * n + s.inp_more);
        if o > size || i > size { break; }
        match s.mode {
            // The source next to one of the pages without access, at every distance up to 31; the destination too, or across a border.
            0 => for gap in 0..32usize {
                for k in 0..3 {
                    let sp = if k == 0 || k == 2 && gap % 2 == 0 { shi.sub(gap + i) } else { slo.add(gap) };
                    if (sp as usize) < slo as usize || sp as usize + i > shi as usize { continue; }
                    let m = core::slice::from_raw_parts_mut(sp, i);
                    fill(&mut r, m, s.kind);
                    input[..i].copy_from_slice(m);
                    let other = r.below(32);
                    let d = match k { 0 => dhi.wrapping_sub(other + o), 1 => dlo.add(other), _ => dlo.add(4096 - other - o.min(4000) / 2) };
                    if (d as usize) < dlo as usize || d as usize + o > dhi as usize { continue; }
                    let (a, b) = numbers(&mut r);
                    if !both(&mut r, d, sp, n, a, b) || input[..i] != *core::slice::from_raw_parts(sp, i) { return !0; }
                    calls += 1;
                }
            },
            // Source and destination in one piece of memory, at every distance up to 64 bytes and at some that are longer.
            1 => for far in -80i64..=80 {
                let far = match far { -80..=-65 => far * 13 - r.below(9) as i64, 65..=80 => far * 13 + r.below(9) as i64, _ => far };
                let d = dlo.add(2048 + r.below(64));
                let sp = d.offset(far as isize);
                if (sp as usize) < dlo as usize || sp as usize + i > dhi as usize || d as usize + o > dhi as usize { continue; }
                let (a, b) = numbers(&mut r);
                if !both(&mut r, d, sp, n, a, b) { return !0; }
                calls += 1;
            },
            // Every distance from 0 to 70 and some up to 2000. The end of the copy or the start of its source at a page without access.
            _ => for dist in 0..=90usize {
                let dist = if dist > 70 { dist * 7 + r.below(1300) } else { dist };
                let gap = r.below(32);
                for d in [dhi.wrapping_sub(gap + o), dlo.add(gap + dist)] {
                    if d as usize + o > dhi as usize || (d as usize) < dlo as usize + dist { continue; }
                    if !both(&mut r, d, d, n, dist as u64, 0) { return !0; }
                    calls += 1;
                }
            },
        }
    }
    *report = nans;
    *report.add(1) = spread;
    calls
}
