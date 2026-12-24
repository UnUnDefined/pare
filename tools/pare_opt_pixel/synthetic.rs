// Loops over pixels and samples as people write them, and a check that compares each with its formula, one element at a time.
//
//     synthetic check             all lengths up to 200 between pages that cannot be touched, all 2^24 colours, sources over targets
//     synthetic bench <n>         for each loop: nanoseconds per element in rows of n, and a hash of the output
//
// `one` is a function without a loop that is never inlined. The pass cannot change it, so it is a fair witness.
#![allow(clippy::all)]
use std::hint::black_box;

extern "C" {
    fn mmap(a: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mprotect(a: *mut u8, n: usize, prot: i32) -> i32;
}

/// Memory with a page on each side that nobody may touch
struct Fence {
    at: *mut u8,
    size: usize,
}
impl Fence {
    fn new(size: usize) -> Fence {
        let size = (size + 4095) & !4095;
        unsafe {
            let p = mmap(std::ptr::null_mut(), size + 8192, 0, 0x22, -1, 0);
            assert!(p as isize != -1 && mprotect(p.add(4096), size, 3) == 0);
            Fence { at: p.add(4096), size }
        }
    }
    /// n elements that end where the memory ends, or start where it starts
    fn slice<T>(&self, n: usize, end: bool) -> &'static mut [T] {
        let bytes = n * std::mem::size_of::<T>();
        assert!(bytes <= self.size);
        unsafe { std::slice::from_raw_parts_mut(self.at.add(if end { self.size - bytes } else { 0 }) as *mut T, n) }
    }
}

struct Dice(u64);
impl Dice {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
}

trait Sample: Copy + PartialEq + std::fmt::Debug + 'static {
    const EDGE: [Self; 6];
    fn any(d: &mut Dice) -> Self;
    fn number(self) -> u64;
}
impl Sample for u8 {
    const EDGE: [u8; 6] = [0, 1, 127, 128, 254, 255];
    fn any(d: &mut Dice) -> u8 {
        (d.next() >> 32) as u8
    }
    fn number(self) -> u64 {
        self as u64
    }
}
impl Sample for i16 {
    const EDGE: [i16; 6] = [-32768, -32767, -1, 0, 1, 32767];
    fn any(d: &mut Dice) -> i16 {
        (d.next() >> 32) as i16
    }
    fn number(self) -> u64 {
        self as u16 as u64
    }
}
fn mixed<T: Sample>(d: &mut Dice) -> T {
    if d.next() >> 62 == 0 { T::EDGE[(d.next() >> 32) as usize % 6] } else { T::any(d) }
}

fn byte(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}
fn sample(x: i32) -> i16 {
    x.clamp(-32768, 32767) as i16
}

/// A loop over slices, and the same for one element
struct Kernel<T: 'static> {
    name: &'static str,
    steps: &'static [usize],
    out: usize,
    all: fn(&[&[T]], &mut [T]),
    one: fn(&[&[T]], &mut [T]),
}

macro_rules! kernels {
    ($table:ident: $t:ty; $($name:ident: [$($s:ident $step:literal),+] -> $out:literal, |$($p:pat_param),+| $e:expr;)+) => {
        $(mod $name {
            use super::*;
            #[inline(always)]
            fn pixel($($p: &[$t; $step]),+) -> [$t; $out] { $e }
            #[inline(never)]
            pub fn all(s: &[&[$t]], o: &mut [$t]) {
                let [$($s),+] = s else { return };
                kernels!(@walk pixel o $out [] $($s $step),+);
            }
            #[inline(never)]
            pub fn one(s: &[&[$t]], o: &mut [$t]) {
                let [$($s),+] = s else { return };
                o[..$out].copy_from_slice(&pixel($($s[..$step].try_into().unwrap()),+));
            }
        })+
        const $table: &[Kernel<$t>] = &[$(Kernel { name: stringify!($name), steps: &[$($step),+], out: $out, all: $name::all, one: $name::one }),+];
    };
    (@walk $f:ident $o:ident $out:literal [] $a:ident $x:literal) => {
        for (o, a) in $o.as_chunks_mut::<$out>().0.iter_mut().zip($a.as_chunks::<$x>().0) { *o = $f(a); }
    };
    (@walk $f:ident $o:ident $out:literal [] $a:ident $x:literal, $b:ident $y:literal) => {
        for ((o, a), b) in $o.as_chunks_mut::<$out>().0.iter_mut().zip($a.as_chunks::<$x>().0).zip($b.as_chunks::<$y>().0) { *o = $f(a, b); }
    };
    (@walk $f:ident $o:ident $out:literal [] $a:ident $x:literal, $b:ident $y:literal, $c:ident $z:literal) => {
        for (((o, a), b), c) in $o.as_chunks_mut::<$out>().0.iter_mut().zip($a.as_chunks::<$x>().0).zip($b.as_chunks::<$y>().0).zip($c.as_chunks::<$z>().0) { *o = $f(a, b, c); }
    };
}

fn matrix(y: u8, cb: u8, cr: u8, (cy, rv, gu, gv, bu): (i32, i32, i32, i32, i32), s: i32) -> [i32; 3] {
    let (y, u, v, half) = (cy * (y as i32 - 16), cb as i32 - 128, cr as i32 - 128, 1 << (s - 1));
    [(y + rv * v + half) >> s, (y - gu * u - gv * v + half) >> s, (y + bu * u + half) >> s]
}

kernels! { BYTES: u8;
    // Limited range to RGB, constants with 16 or 14 bits behind the point
    bt601: [y 1, cb 1, cr 1] -> 3, |&[y], &[cb], &[cr]| matrix(y, cb, cr, (76309, 104597, 25675, 53279, 132201), 16).map(byte);
    bt709: [y 1, cb 1, cr 1] -> 3, |&[y], &[cb], &[cr]| matrix(y, cb, cr, (76309, 117489, 13975, 34925, 138438), 16).map(byte);
    bt2020: [y 1, cb 1, cr 1] -> 3, |&[y], &[cb], &[cr]| matrix(y, cb, cr, (19077, 27503, 3069, 10657, 35090), 14).map(byte);
    // Full range as in JPEG, from pixels that are interleaved already
    packed: [p 3] -> 3, |&[y, cb, cr]| {
        let (y, u, v) = (((y as i32) << 16) + 32768, cb as i32 - 128, cr as i32 - 128);
        [byte((y + 91881 * v) >> 16), byte((y - 22554 * u - 46802 * v) >> 16), byte((y + 116130 * u) >> 16)]
    };
    // The same with an alpha that is always 255
    rgba: [y 1, cb 1, cr 1] -> 4, |&[y], &[cb], &[cr]| {
        let [r, g, b] = matrix(y, cb, cr, (76309, 104597, 25675, 53279, 132201), 16).map(byte);
        [r, g, b, 255]
    };
    luma8: [p 3] -> 1, |&[r, g, b]| [((77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8) as u8];
    luma16: [p 3] -> 1, |&[r, g, b]| [((19595 * r as u32 + 38470 * g as u32 + 7471 * b as u32 + 32768) >> 16) as u8];
    luma_rgba: [p 4] -> 1, |&[r, g, b, _]| [((19595 * r as u32 + 38470 * g as u32 + 7471 * b as u32 + 32768) >> 16) as u8];
    sepia: [p 3] -> 3, |&[r, g, b]| {
        let (r, g, b) = (r as i32, g as i32, b as i32);
        [byte((402 * r + 787 * g + 194 * b + 512) >> 10), byte((357 * r + 702 * g + 172 * b + 512) >> 10), byte((279 * r + 547 * g + 134 * b + 512) >> 10)]
    };
    contrast: [a 1] -> 1, |&[x]| [byte(((x as i32 - 128) * 333 >> 8) + 128)];
    upsample: [a 1, b 1] -> 1, |&[a], &[b]| [((3 * a as u32 + b as u32 + 2) >> 2) as u8];
}
kernels! { SAMPLES: i16;
    mix: [a 1, b 1] -> 1, |&[a], &[b]| [sample(a as i32 + b as i32)];
    fade: [a 1, b 1] -> 1, |&[a], &[b]| [sample((a as i32 * 23170 + b as i32 * 23170 + 16384) >> 15)];
    gain: [a 1] -> 1, |&[a]| [sample((a as i32 * 6000 + 2048) >> 12)];
    downmix: [a 2] -> 1, |&[l, r]| [((l as i32 + r as i32) >> 1) as i16];
}

// The loop of jpeg-decoder: iterators that LLVM leaves on the stack
#[inline(never)]
fn skipping(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8], done: usize) {
    for (((o, &y), &cb), &cr) in out.chunks_exact_mut(3).zip(y.iter()).zip(cb.iter()).zip(cr.iter()).skip(done) {
        o.copy_from_slice(&skipped(y, cb, cr));
    }
}
#[inline(always)]
fn skipped(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let (y, u, v) = (((y as i32) << 16) + 32768, cb as i32 - 128, cr as i32 - 128);
    [byte((y + 91881 * v) >> 16), byte((y - 22554 * u - 46802 * v) >> 16), byte((y + 116130 * u) >> 16)]
}
#[inline(never)]
fn skipped_one(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    skipped(y, cb, cr)
}

// The way back, to three planes
#[inline(never)]
fn planes(p: &[u8], y: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
    for (((p, y), cb), cr) in p.as_chunks::<3>().0.iter().zip(y).zip(cb).zip(cr) {
        [*y, *cb, *cr] = to_planes(p);
    }
}
#[inline(always)]
fn to_planes(&[r, g, b]: &[u8; 3]) -> [u8; 3] {
    let (r, g, b) = (r as i32, g as i32, b as i32);
    [((19595 * r + 38470 * g + 7471 * b + 32768) >> 16) as u8, ((-11059 * r - 21709 * g + 32768 * b + 8421375) >> 16) as u8, ((32768 * r - 27439 * g - 5329 * b + 8421375) >> 16) as u8]
}
#[inline(never)]
fn to_planes_one(p: &[u8; 3]) -> [u8; 3] {
    to_planes(p)
}

// Six pointers: planes to planes, and two rows of chroma at half the size as in WebP
#[inline(never)]
fn flat(s: [&[u8]; 3], r: &mut [u8], g: &mut [u8], b: &mut [u8]) {
    for (((((r, g), b), &y), &cb), &cr) in r.iter_mut().zip(g).zip(b).zip(s[0]).zip(s[1]).zip(s[2]) {
        [*r, *g, *b] = skipped(y, cb, cr);
    }
}
#[inline(never)]
fn rows(y: &[u8], u: [&[u8]; 2], v: [&[u8]; 2], o: &mut [u8]) {
    for (((((o, y), a), b), c), d) in o.as_chunks_mut::<6>().0.iter_mut().zip(y.as_chunks::<2>().0).zip(u[0].array_windows()).zip(u[1].array_windows()).zip(v[0].array_windows()).zip(v[1].array_windows()) {
        *o = two_pixels(y, a, b, c, d);
    }
}
#[inline(always)]
fn two_pixels(y: &[u8; 2], a: &[u8; 2], b: &[u8; 2], c: &[u8; 2], d: &[u8; 2]) -> [u8; 6] {
    let mix = |a: &[u8; 2], b: &[u8; 2], i: usize| ((9 * a[i] as u16 + 3 * a[1 - i] as u16 + 3 * b[i] as u16 + b[1 - i] as u16 + 8) / 16) as u8;
    let pixel = |i| matrix(y[i], mix(a, b, i), mix(c, d, i), (19077, 26149, 6419, 13320, 33050), 14).map(byte);
    let ([r, g, b], [x, y, z]) = (pixel(0), pixel(1));
    [r, g, b, x, y, z]
}
#[inline(never)]
fn two_pixels_one(y: &[u8; 2], a: &[u8; 2], b: &[u8; 2], c: &[u8; 2], d: &[u8; 2]) -> [u8; 6] {
    two_pixels(y, a, b, c, d)
}

// In place, and with pointers that may be anywhere
#[inline(never)]
fn sepia_in_place(p: &mut [u8]) {
    for p in p.as_chunks_mut::<3>().0 {
        let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
        *p = [byte((402 * r + 787 * g + 194 * b + 512) >> 10), byte((357 * r + 702 * g + 172 * b + 512) >> 10), byte((279 * r + 547 * g + 134 * b + 512) >> 10)];
    }
}
#[inline(never)]
unsafe fn upsample_anywhere(a: *const u8, b: *const u8, o: *mut u8, n: usize) {
    for i in 0..n {
        *o.add(i) = ((3 * *a.add(i) as u32 + *b.add(i) as u32 + 2) >> 2) as u8;
    }
}
#[inline(never)]
fn upsample_one(a: u8, b: u8) -> u8 {
    ((3 * a as u32 + b as u32 + 2) >> 2) as u8
}

fn run<T: Sample>(k: &Kernel<T>, source: &[&[T]], got: &mut [T], n: usize) {
    (k.all)(black_box(source), got);
    let mut want = [T::EDGE[0]; 4];
    let one = black_box(k.one);
    for i in 0..n {
        let part: Vec<&[T]> = source.iter().zip(k.steps).map(|(s, &x)| &s[i * x..]).collect();
        one(&part, &mut want);
        assert_eq!(got[i * k.out..(i + 1) * k.out], want[..k.out], "{} differs at {i} of {n}", k.name);
    }
}

fn lengths<T: Sample>(table: &[Kernel<T>], d: &mut Dice) {
    let sources = [Fence::new(4096), Fence::new(4096), Fence::new(4096)];
    let target = Fence::new(4096);
    for k in table {
        for n in 0..=200 {
            for ends in 0..4 {
                let s: Vec<&mut [T]> = sources.iter().zip(k.steps).map(|(m, &x)| m.slice(n * x, ends & 1 == 1)).collect();
                for s in s {
                    s.iter_mut().for_each(|x| *x = mixed(d));
                }
                let s: Vec<&[T]> = sources.iter().zip(k.steps).map(|(m, &x)| &*m.slice(n * x, ends & 1 == 1)).collect();
                run(k, &s, target.slice(n * k.out, ends & 2 == 2), n);
            }
        }
        println!("{} lengths", k.name);
    }
}

/// Every combination of three bytes
fn colours(k: &Kernel<u8>) {
    let n = 65536;
    let mut out = vec![0u8; n * k.out];
    for c in 0..=255u8 {
        let one: Vec<Vec<u8>> = if k.steps.len() == 1 {
            vec![(0..n).flat_map(|i| [i as u8, (i >> 8) as u8, c, 77].into_iter().take(k.steps[0])).collect()]
        } else {
            vec![(0..n).map(|i| i as u8).collect(), (0..n).map(|i| (i >> 8) as u8).collect(), vec![c; n]]
        };
        let s: Vec<&[u8]> = one.iter().take(k.steps.len()).map(|x| &x[..]).collect();
        run(k, &s, &mut out, n);
        if k.steps.iter().sum::<usize>() < 3 {
            break; // one or two inputs: that was all of them
        }
    }
    println!("{} colours", k.name);
}

fn check() {
    let mut d = Dice(88172645463325252);
    lengths(BYTES, &mut d);
    lengths(SAMPLES, &mut d);
    BYTES.iter().for_each(colours);
    for k in SAMPLES {
        for round in 0..48 {
            let n = 65536;
            let every: Vec<i16> = (0..n).map(|i| i as u16 as i16).collect();
            let other = if round < 6 { i16::EDGE[round] } else { i16::any(&mut d) };
            let s: Vec<Vec<i16>> = if k.steps == [2] { vec![every.iter().flat_map(|&x| [x, other]).collect()] } else { vec![every, vec![other; n]] };
            let s: Vec<&[i16]> = s.iter().take(k.steps.len()).map(|x| &x[..]).collect();
            run(k, &s, &mut vec![0; n * k.out], n);
        }
        println!("{} samples", k.name);
    }

    let (m, t) = ([Fence::new(4096), Fence::new(4096), Fence::new(4096)], Fence::new(4096));
    for n in 0..=100usize {
        for done in [0, 1, 7, n / 2, n, n + 3] {
            let [y, cb, cr] = [0, 1, 2].map(|i| m[i].slice::<u8>(n, true));
            [&mut *y, &mut *cb, &mut *cr].into_iter().for_each(|s| s.iter_mut().for_each(|x| *x = mixed(&mut d)));
            let out = t.slice::<u8>(3 * n, true);
            out.fill(9);
            skipping(y, cb, cr, out, black_box(done));
            for i in 0..n {
                assert_eq!(out[3 * i..3 * i + 3], if i < done { [9; 3] } else { skipped_one(y[i], cb[i], cr[i]) }, "skipping {done} of {n} differs at {i}");
            }
        }
        let p = t.slice::<u8>(3 * n, true);
        p.iter_mut().for_each(|x| *x = mixed(&mut d));
        let [y, cb, cr] = [0, 1, 2].map(|i| m[i].slice::<u8>(n, true));
        planes(p, y, cb, cr);
        for (i, p) in p.as_chunks::<3>().0.iter().enumerate() {
            assert_eq!([y[i], cb[i], cr[i]], to_planes_one(p), "planes differ at {i} of {n}");
        }
        let old = p.to_vec();
        sepia_in_place(p);
        let k = BYTES.iter().find(|k| k.name == "sepia").unwrap();
        for i in 0..n {
            let mut want = [0; 3];
            (k.one)(&[&old[3 * i..]], &mut want);
            assert_eq!(p[3 * i..3 * i + 3], want, "sepia in place differs at {i} of {n}");
        }
    }
    println!("skipping lengths\nplanes lengths\nsepia_in_place lengths");

    let m = [0; 6].map(|_| Fence::new(4096));
    for n in 0..=120usize {
        for end in [false, true] {
            let part = |i: usize, n: usize| m[i].slice::<u8>(n, end);
            (0..3).for_each(|i| part(i, n).iter_mut().for_each(|x| *x = mixed(&mut d)));
            let (s, [r, g, b]) = ([0, 1, 2].map(|i| &*part(i, n)), [3, 4, 5].map(|i| part(i, n)));
            flat(s, r, g, b);
            for i in 0..n {
                assert_eq!([r[i], g[i], b[i]], skipped_one(s[0][i], s[1][i], s[2][i]), "flat differs at {i} of {n}");
            }
            let size = [2 * n, n + 1, n + 1, n + 1, n + 1];
            (0..5).for_each(|i| part(i, size[i]).iter_mut().for_each(|x| *x = mixed(&mut d)));
            let (s, o) = ([0, 1, 2, 3, 4].map(|i| &*part(i, size[i])), part(5, 6 * n));
            rows(s[0], [s[1], s[2]], [s[3], s[4]], o);
            for i in 0..n {
                let two = |j: usize, i: usize| -> &[u8; 2] { s[j][i..i + 2].try_into().unwrap() };
                assert_eq!(o[6 * i..6 * i + 6], two_pixels_one(two(0, 2 * i), two(1, i), two(2, i), two(3, i), two(4, i)), "rows differ at {i} of {n}");
            }
        }
    }
    println!("flat lengths\nrows lengths");

    // Sources and target at every distance from each other
    for n in [16usize, 17, 31, 33, 50, 64, 79] {
        for a in 0..=100usize {
            for b in [0, 1, 15, 16, 50, a] {
                let mut memory: Vec<u8> = (0..300).map(|_| mixed(&mut d)).collect();
                let mut want = memory.clone();
                for i in 0..n {
                    want[50 + i] = upsample_one(want[a + i], want[b + i]);
                }
                let p = black_box(memory.as_mut_ptr());
                unsafe { upsample_anywhere(p.add(a), p.add(b), p.add(50), n) };
                assert_eq!(memory, want, "sources at {a} and {b}, target at 50, {n} turns");
            }
        }
    }
    println!("upsample_anywhere overlaps\nall good");
}

fn bench<T: Sample>(k: &Kernel<T>, n: usize) {
    let mut d = Dice(1);
    let s: Vec<Vec<T>> = k.steps.iter().map(|x| (0..n * x).map(|_| T::any(&mut d)).collect()).collect();
    let s: Vec<&[T]> = s.iter().map(|x| &x[..]).collect();
    let mut out = vec![T::EDGE[3]; n * k.out];
    let rounds = 40_000_000 / n / 8;
    let mut best = u128::MAX;
    for _ in 0..7 {
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            (k.all)(black_box(&s), black_box(&mut out));
        }
        best = best.min(start.elapsed().as_nanos());
    }
    let hash = out.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ x.number()).wrapping_mul(0x100000001b3));
    println!("{} {:.5} {hash:x}", k.name, best as f64 / (rounds * n) as f64);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|x| &x[..]) {
        Some("check") => check(),
        Some("bench") => {
            let n = a[2].parse().unwrap();
            BYTES.iter().for_each(|k| bench(k, n));
            SAMPLES.iter().for_each(|k| bench(k, n));
        }
        _ => panic!("check, or bench <n>"),
    }
}
