// Loops around Vec::push, for tools/test_pare_opt_vec.py and bench_vec.py.
//
//     micro check SEED [FUNCTION]     runs every function on many inputs and prints one line each: a hash of all results, of len and
//                                     capacity, of what a panic left behind, and of every call of the allocator with its sizes
//     micro time FUNCTION N TURNS     prints a hash and the nanoseconds of TURNS calls with N elements
//
// Native and changed programs have to print the same. The capacity and the calls of the allocator are part of that: the buffer has to
// grow at the same moments, by the same amounts.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

struct Logged;
static CALLS: AtomicU64 = AtomicU64::new(0);
fn note(x: u64) {
    CALLS.store(mix(CALLS.load(Relaxed), x), Relaxed);
}
fn mix(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
}
unsafe impl GlobalAlloc for Logged {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note(l.size() as u64 * 8 + 1);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        note(l.size() as u64 * 8 + 2);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note((l.size() as u64) << 32 | n as u64 * 8 + 3);
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static A: Logged = Logged;

pub struct In {
    b: Vec<u8>,
    w: Vec<u32>,
    f: Vec<f32>,
    pair: Vec<[u8; 2]>,
}
type Fun = fn(&In, usize, &mut Out);
#[derive(Default)]
pub struct Out {
    b: Vec<u8>,
    c: Vec<u8>,
    h: Vec<u16>,
    w: Vec<u32>,
    d: Vec<u64>,
    f: Vec<f32>,
    t: u64,
}

// -- loops that should become vector code ----------------------------------------------------------------------
#[inline(never)] fn xor_u8(v: &mut Vec<u8>, s: &[u8]) { for &x in s { v.push(x ^ 0x5a); } }
#[inline(never)] fn upper_u8(v: &mut Vec<u8>, s: &[u8]) { for &x in s { v.push(if x.is_ascii_lowercase() { x - 32 } else { x }); } }
#[inline(never)] fn copy_u8(v: &mut Vec<u8>, s: &[u8]) { for &x in s { v.push(x); } }
#[inline(never)] fn widen_u16(v: &mut Vec<u16>, s: &[u8]) { for &x in s { v.push(x as u16 * 257); } }
#[inline(never)] fn mul_i32(v: &mut Vec<u32>, s: &[u32]) { for &x in s { v.push(x.wrapping_mul(3).wrapping_add(7)); } }
#[inline(never)] fn scale_f32(v: &mut Vec<f32>, s: &[f32]) { for i in 0..s.len() { v.push(s[i] * 2.5 + 1.0); } }
#[inline(never)] fn wide_u64(v: &mut Vec<u64>, s: &[u32]) { for &x in s { v.push((x as u64) << 7 | 5); } }
#[inline(never)] fn new_i32(s: &[u32]) -> Vec<u32> { let mut v = Vec::new(); for &x in s { v.push(x ^ x >> 5); } v }
#[inline(never)] fn new_u8(s: &[u8]) -> Vec<u8> { let mut v = Vec::new(); for &x in s { v.push(x.wrapping_add(13)); } v }
#[inline(never)] fn reserved_f32(s: &[f32]) -> Vec<f32> { let mut v = Vec::with_capacity(s.len()); for &x in s { v.push(x * x - 0.5); } v }
#[inline(never)] fn two_u8(v: &mut Vec<u8>, s: &[u32]) { for &x in s { v.push(x as u8); v.push((x >> 8) as u8); } }
#[inline(never)] fn three_u8(v: &mut Vec<u8>, s: &[u32]) { for &x in s { v.extend_from_slice(&[x as u8, (x >> 8) as u8, (x >> 16) as u8]); } }
#[inline(never)] fn four_u8(v: &mut Vec<u8>, s: &[u32]) { for &x in s { v.extend_from_slice(&x.to_be_bytes()); } }
#[inline(never)] fn sum_push(v: &mut Vec<u32>, s: &[u32]) -> u32 { let mut t = 0u32; for &x in s { t = t.wrapping_add(x); v.push(x >> 3); } t }
#[inline(never)] fn unzip_u8(a: &mut Vec<u8>, b: &mut Vec<u8>, s: &[[u8; 2]]) { for x in s { a.push(x[0]); b.push(x[1]); } }
#[inline(never)] fn zip_u8(v: &mut Vec<u8>, a: &[u8], b: &[u8]) { for (x, y) in a.iter().zip(b) { v.push(x ^ y); } }
#[inline(never)] fn index_u32(v: &mut Vec<u32>, n: u32) { for i in 0..n { v.push(i.wrapping_mul(i)); } }
#[inline(never)] fn down_u32(v: &mut Vec<u32>, s: &[u32]) { let mut i = s.len(); while i > 0 { i -= 1; v.push(s[i]); } }
#[inline(never)] fn checked_u16(v: &mut Vec<u16>, s: &[u8], n: usize) { for i in 0..n { v.push(s[i] as u16 + 3); } } // panics at the end of s
#[inline(never)] fn step_u8(v: &mut Vec<u8>, s: &[u8]) { for i in (0..s.len()).step_by(3) { v.push(s[i]); } }
#[inline(never)] fn chunks_u16(v: &mut Vec<u16>, s: &[u8]) { for c in s.chunks_exact(2) { v.push(u16::from_le_bytes([c[0], c[1]])); } }
#[inline(never)] fn signed_u32(v: &mut Vec<u32>, a: i32, b: i32) { let mut i = a; while i < b { v.push(i as u32 ^ 9); i += 1; } }
pub struct Writer<'a> { out: &'a mut Vec<u8>, count: u64 } // the header is found through a pointer that is read first
#[inline(never)] fn held(w: &mut Writer, s: &[u8]) { for &x in s { w.out.push(x | 0x40); w.count += 1; } }

// -- loops that must stay right, whether they change or not ------------------------------------------------------
#[inline(never)] fn some_u8(v: &mut Vec<u8>, s: &[u8]) { for &x in s { if x > 99 { v.push(x); } } }
#[inline(never)] fn escape_u8(v: &mut Vec<u8>, s: &[u8]) { for &x in s { if x == b'&' { v.extend_from_slice(b"&amp;"); } else { v.push(x); } } }
#[inline(never)] fn until_zero(v: &mut Vec<u8>, s: &[u8]) { for &x in s { if x == 0 { break; } v.push(x); } }
#[inline(never)] fn panics_at(v: &mut Vec<u8>, s: &[u8]) { for &x in s { v.push(x); assert!(x != 7, "seven"); } }
#[inline(never)] fn last_two(v: &mut Vec<u8>, s: &[u8]) { let mut p = 0u8; for &x in s { v.push(x.wrapping_sub(p)); p = x; } v.push(p); }
#[inline(never)] fn own_bytes(v: &mut Vec<u8>, far: usize, n: usize) { for _ in 0..n { let x = v[v.len() - far]; v.push(x); } } // each push may be read by a later one
#[inline(never)] fn own_length(v: &mut Vec<u32>, n: usize) { for _ in 0..n { v.push(v.len() as u32); } }
#[inline(never)] fn own_capacity(v: &mut Vec<u32>, n: usize) { for _ in 0..n { v.push(v.capacity() as u32); } }
#[inline(never)] fn count_u8(v: &mut Vec<u32>, a: u8, b: u8) { let mut i = a; while i != b { v.push(i as u32 * 3); i = i.wrapping_add(1); } } // goes through zero if a > b
#[inline(never)] fn skip_u8(v: &mut Vec<u32>, a: u8, b: u8) { let mut i = a; while i != b { v.push(i as u32 + 9); i = i.wrapping_add(3); } } // may miss b two times
#[inline(never)] fn nothing(v: &mut Vec<()>, n: usize) { for _ in 0..n { v.push(()); } }
#[inline(never)] fn pops(v: &mut Vec<u8>, s: &[u8]) { for &x in s { v.push(x); if x == 3 { v.pop(); v.pop(); } } }
#[inline(never)] fn nested(v: &mut Vec<u32>, s: &[u32]) { for a in s.chunks(37) { for &x in a { v.push(x ^ 1); } v.push(a.len() as u32); } }
#[inline(never)] unsafe fn through(v: *mut Vec<u8>, s: *const u8, n: usize) { unsafe { for i in 0..n { (*v).push(*s.add(i)); } } } // s may be the header of v, or its buffer
#[inline(never)] unsafe fn writes(v: *mut Vec<u32>, s: *const u32, d: *mut u32, n: usize) { unsafe { for i in 0..n { let x = *s.add(i); *d.add(i) = !x; (*v).push(x); } } } // d may be s, or the buffer
#[inline(never)] fn floats_live(v: &mut Vec<f32>, s: &[f32], a: f32, b: f32) -> f32 { let c = a * b; let d = a - b; for &x in s { v.push(x * 0.5); } c * 3.0 + d * a - b }

// A buffer that is no Vec. Nobody promises here that len <= cap, and enlarge() lies: it only changes the numbers.
#[repr(C)]
pub struct Raw { cap: usize, ptr: *mut u8, len: usize, grown: usize }
#[inline(never)] #[cold] fn enlarge(r: &mut Raw) { r.grown = r.grown.wrapping_mul(7).wrapping_add(r.len); r.cap = r.cap.wrapping_add(33); }
#[inline(never)] unsafe fn raw_u8(r: &mut Raw, s: &[u8]) { for &x in s { if r.len == r.cap { enlarge(r); } unsafe { *r.ptr.add(r.len) = x ^ 0x5a; } r.len = r.len.wrapping_add(1); } }
#[inline(never)] unsafe fn raw_full(r: &mut Raw, s: &[u8]) { for &x in s { if r.len >= r.cap { enlarge(r); } unsafe { *r.ptr.add(r.len) = x ^ 0x3c; } r.len = r.len.wrapping_add(1); } }
// d may run over the header of r: then cap is another number from one turn to the next
#[inline(never)] unsafe fn over(r: *mut Raw, s: *const u8, d: *mut u8, n: usize) { unsafe { for i in 0..n { let x = *s.add(i); if (*r).len == (*r).cap { enlarge(&mut *r); } *(*r).ptr.add((*r).len) = x; (*r).len += 1; *d.add(i) = x; } } }
#[repr(C)]
struct Padded { before: [u8; 64], r: Raw, after: [u8; 200] }
fn overrun(i: &In, n: usize, o: &mut Out) {
    o.b.resize(6000, 0);
    let (first, n) = (n % 48, 16 + n % 73);
    let mut p = Padded { before: [0; 64], r: Raw { cap: 30 + n, ptr: o.b.as_mut_ptr(), len: 3 + n % 5, grown: 0 }, after: [0; 200] };
    // the byte that becomes the lowest one of cap says that the buffer is full a few turns later, and those behind it are zero
    let s: Vec<u8> = (0..n).map(|k| if k + first == 64 { (3 + n % 5 + k + 4) as u8 } else if k + first > 64 { 0 } else { i.b[k] }).collect();
    let q = &raw mut p;
    unsafe { over(&raw mut (*q).r, s.as_ptr(), q.cast::<u8>().add(if n % 7 == 0 { 96 } else { first }), if n % 7 == 0 { n } else { n.min(72 - first) }) };
    o.t = p.before.iter().chain(&p.after).fold(mix(mix(p.r.cap as u64, p.r.len as u64), p.r.grown as u64), |h, &x| mix(h, x as u64));
}
fn raw(i: &In, n: usize, o: &mut Out, cap: usize, len: usize, fill: unsafe fn(&mut Raw, &[u8])) {
    o.b.resize(6000, 0);
    let mut r = Raw { cap, ptr: o.b.as_mut_ptr(), len, grown: 0 };
    unsafe { fill(&mut r, &i.b[..n]) };
    o.t = mix(mix(mix(r.cap as u64, r.len as u64), r.grown as u64), 5);
}

// A function with more live values than registers, and a push loop in one of its arms. What the loop costs the rest is measured here.
#[inline(never)]
fn machine(v: &mut Vec<u8>, code: &[u8], data: &[u8]) -> u64 {
    let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (1u64, 2u64, 3u64, 5u64, 7u64, 11u64, 13u64, 17u64);
    let (mut p, mut q, mut n) = (0usize, 0usize, 0u64);
    while p < code.len() {
        let op = code[p];
        p += 1;
        match op & 15 {
            0 => a = a.wrapping_add(b ^ op as u64),
            1 => b = b.rotate_left(c as u32) ^ d,
            2 => c = c.wrapping_mul(e | 1),
            3 => d ^= f.wrapping_sub(g),
            4 => e = e.wrapping_add(h).rotate_right(9),
            5 => f = f.wrapping_mul(31) ^ a,
            6 => g = g.wrapping_add(n) ^ b,
            7 => h ^= a >> 7,
            8 => n = n.wrapping_add(a ^ c),
            9 => std::mem::swap(&mut a, &mut h),
            10 => { a ^= d; e ^= b; }
            11 => { c = c.wrapping_add(g); f ^= h; }
            12 => { b = b.wrapping_sub(n); g ^= e; }
            13 => { n ^= data[(a as usize) % data.len()] as u64; }
            14 => { d = d.wrapping_add(q as u64); h = h.wrapping_add(c); }
            _ => {
                let len = (op as usize >> 4) * 5;
                q = (q + len) % (data.len() - 80);
                for &x in &data[q..q + len] { v.push(x ^ 0x33); }
            }
        }
    }
    a ^ b ^ c ^ d ^ e ^ f ^ g ^ h ^ n
}

pub const ALL: &[(&str, Fun)] = &[
    ("xor_u8", |i, n, o| xor_u8(&mut o.b, &i.b[..n])),
    ("upper_u8", |i, n, o| upper_u8(&mut o.b, &i.b[..n])),
    ("copy_u8", |i, n, o| copy_u8(&mut o.b, &i.b[..n])),
    ("widen_u16", |i, n, o| widen_u16(&mut o.h, &i.b[..n])),
    ("mul_i32", |i, n, o| mul_i32(&mut o.w, &i.w[..n])),
    ("scale_f32", |i, n, o| scale_f32(&mut o.f, &i.f[..n])),
    ("wide_u64", |i, n, o| wide_u64(&mut o.d, &i.w[..n])),
    ("new_i32", |i, n, o| o.w = new_i32(&i.w[..n])),
    ("new_u8", |i, n, o| o.b = new_u8(&i.b[..n])),
    ("reserved_f32", |i, n, o| o.f = reserved_f32(&i.f[..n])),
    ("two_u8", |i, n, o| two_u8(&mut o.b, &i.w[..n])),
    ("three_u8", |i, n, o| three_u8(&mut o.b, &i.w[..n])),
    ("four_u8", |i, n, o| four_u8(&mut o.b, &i.w[..n])),
    ("sum_push", |i, n, o| o.t = sum_push(&mut o.w, &i.w[..n]) as u64),
    ("unzip_u8", |i, n, o| unzip_u8(&mut o.b, &mut o.c, &i.pair[..n])),
    ("zip_u8", |i, n, o| zip_u8(&mut o.b, &i.b[..n], &i.b[3..n / 2 * 2 + 3])),
    ("index_u32", |_, n, o| index_u32(&mut o.w, n as u32)),
    ("down_u32", |i, n, o| down_u32(&mut o.w, &i.w[..n])),
    ("checked_u16", |i, n, o| checked_u16(&mut o.h, &i.b[..n], n + n % 3)),
    ("step_u8", |i, n, o| step_u8(&mut o.b, &i.b[..n])),
    ("chunks_u16", |i, n, o| chunks_u16(&mut o.h, &i.b[..n])),
    ("signed_u32", |_, n, o| signed_u32(&mut o.w, -(n as i32) / 3, n as i32 - n as i32 / 3)),
    ("held", |i, n, o| { let mut w = Writer { out: &mut o.b, count: 7 }; held(&mut w, &i.b[..n]); o.t = w.count }),
    ("count_u8", |_, n, o| count_u8(&mut o.w, (n * 5) as u8, (n / 3) as u8)),
    ("skip_u8", |_, n, o| skip_u8(&mut o.w, (n * 5) as u8, (n / 3) as u8)),
    ("some_u8", |i, n, o| some_u8(&mut o.b, &i.b[..n])),
    ("escape_u8", |i, n, o| escape_u8(&mut o.b, &i.b[..n])),
    ("until_zero", |i, n, o| until_zero(&mut o.b, &i.b[..n])),
    ("panics_at", |i, n, o| panics_at(&mut o.b, &i.b[..n])),
    ("last_two", |i, n, o| last_two(&mut o.b, &i.b[..n])),
    ("own_bytes", |i, n, o| { o.b.extend_from_slice(&i.b[..70]); own_bytes(&mut o.b, 1 + n % 70, n) }),
    ("own_length", |_, n, o| own_length(&mut o.w, n)),
    ("own_capacity", |_, n, o| own_capacity(&mut o.w, n)),
    ("nothing", |_, n, o| { let mut v = Vec::new(); nothing(&mut v, n); o.t = v.len() as u64 }),
    ("pops", |i, n, o| pops(&mut o.b, &i.b[..n])),
    ("nested", |i, n, o| nested(&mut o.w, &i.w[..n])),
    ("through_input", |i, n, o| unsafe { through(&mut o.b, i.b.as_ptr(), n) }),
    ("through_header", |i, n, o| { let mut a = Around { v: Vec::with_capacity(300), after: [0; 100] }; a.after.copy_from_slice(&i.b[..100]);
        let p = &raw mut a; unsafe { assert!(LEN + 8 == std::mem::size_of::<Vec<u8>>()); through(&raw mut (*p).v, p.cast::<u8>().add(LEN), n % 109) }; o.b = a.v }),
    ("through_buffer", |i, n, o| { o.b.extend_from_slice(&i.b[..40]); o.b.reserve(2 * n); let v = &raw mut o.b; unsafe { through(v, (*v).as_ptr().add((*v).len() - 1 - n % 40), n) } }),
    ("writes_input", |i, n, o| { let mut s = i.w[..n].to_vec(); let p = s.as_mut_ptr(); unsafe { writes(&mut o.w, p, p, n) }; o.t = s.iter().fold(0, |h, &x| mix(h, x as u64)) }),
    ("writes_buffer", |i, n, o| { o.w.extend_from_slice(&i.w[..n]); o.w.reserve(2 * n + 8); let v = &raw mut o.w; unsafe { let p = (*v).as_mut_ptr(); writes(v, p, p.add(n % 5), n) } }),
    ("floats_live", |i, n, o| o.t = floats_live(&mut o.f, &i.f[..n], i.f[1], i.f[2]).to_bits() as u64),
    ("raw_below", |i, n, o| raw(i, n, o, 10 + n % 90, 10, raw_u8)),
    ("raw_over", |i, n, o| raw(i, n, o, n % 40, 41 + n % 9, raw_u8)), // len > cap: the test never says that it is full
    ("raw_full", |i, n, o| raw(i, n, o, n % 40, 41 + n % 9, raw_full)), // and here it says so until cap has caught up
    ("overrun", |i, n, o| overrun(i, n, o)),
    ("machine", |i, n, o| o.t = machine(&mut o.b, &i.b[..n], &i.b)),
];

// A read that starts at the field len of the very Vec that is pushed to, and goes on behind it. Every push changes what the next turns read.
#[repr(C)]
struct Around {
    v: Vec<u8>,
    after: [u8; 100],
}
const LEN: usize = 16; // rustc puts cap, ptr, len. main() looks whether it still does

fn input(seed: u64, n: usize) -> In {
    let mut x = seed | 1;
    let mut next = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
    let b: Vec<u8> = (0..n + 100).map(|_| { let r = next(); if r >> 40 & 63 == 0 { (r >> 50) as u8 & 7 } else { (r >> 24) as u8 | 8 } }).collect();
    let w: Vec<u32> = (0..n + 100).map(|_| (next() >> 11) as u32).collect();
    let f = w.iter().map(|&x| x as f32 / 1e6).collect();
    let pair = b.windows(2).map(|p| [p[0], p[1]]).collect();
    In { b, w, f, pair }
}

fn digest(o: &Out) -> u64 {
    let mut h = o.t;
    for x in [o.b.len(), o.b.capacity(), o.c.len(), o.c.capacity(), o.h.len(), o.h.capacity(), o.w.len(), o.w.capacity(), o.d.len(), o.d.capacity(), o.f.len(), o.f.capacity()] { h = mix(h, x as u64); }
    for &x in o.b.iter().chain(&o.c) { h = mix(h, x as u64); }
    for &x in &o.h { h = mix(h, x as u64); }
    for &x in &o.w { h = mix(h, x as u64); }
    for &x in &o.d { h = mix(h, x); }
    for &x in &o.f { h = mix(h, x.to_bits() as u64); }
    h
}

fn prefilled(i: &In, before: usize, room: usize) -> Out {
    let mut o = Out::default();
    if before + room > 0 {
        o.b = Vec::with_capacity(before + room);
        o.c = Vec::with_capacity(before / 2 + room);
        o.h = Vec::with_capacity(before + room);
        o.w = Vec::with_capacity(before + room);
        o.d = Vec::with_capacity(before + room);
        o.f = Vec::with_capacity(before + room);
        o.b.extend_from_slice(&i.b[..before]);
        o.w.extend_from_slice(&i.w[..before]);
        o.f.extend_from_slice(&i.f[..before]);
    }
    o
}

fn check(seed: u64, only: Option<&str>) {
    std::panic::set_hook(Box::new(|_| {}));
    let i = input(seed, 5000);
    for (name, f) in ALL.iter().filter(|x| only.is_none_or(|o| o == x.0)) {
        let (mut h, mut runs, mut panics) = (0u64, 0u32, 0u32);
        let mut x = seed.wrapping_mul(77) | 1;
        // every length up to 140 with little and just enough room, then larger ones
        for turn in 0..1700usize {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = (x >> 33) as usize;
            let n = if turn < 1120 { turn / 8 } else if turn < 1690 { r % 700 } else { 3000 + r % 2000 };
            let before = [0, 0, 1, 17][turn % 4];
            let room = match turn % 8 { 0 | 1 => 0, 2 => n, 3 => n + 1, 4 => n.saturating_sub(1), 5 => n / 2, 6 => r % 200, _ => 2 * n };
            let mut o = prefilled(&i, before, room);
            CALLS.store(turn as u64, Relaxed);
            let bad = catch_unwind(AssertUnwindSafe(|| f(black_box(&i), n, &mut o))).is_err();
            let calls = if bad { 0 } else { CALLS.load(Relaxed) }; // a panic allocates for itself
            h = mix(mix(mix(h, digest(&o)), calls), bad as u64);
            runs += 1;
            panics += bad as u32;
        }
        println!("{name} {h:016x} {runs} {panics}");
    }
}

fn time(name: &str, n: usize, turns: usize) {
    let f = ALL.iter().find(|x| x.0 == name).expect("no such function").1;
    let i = input(12345, n);
    let mut o = Out::default();
    let mut h = 0u64;
    let clear = |o: &mut Out| { o.b.clear(); o.c.clear(); o.h.clear(); o.w.clear(); o.d.clear(); o.f.clear(); };
    for _ in 0..turns / 20 + 1 { clear(&mut o); f(&i, n, &mut o); }
    let start = std::time::Instant::now();
    for _ in 0..turns { clear(&mut o); f(black_box(&i), n, &mut o); }
    let ns = start.elapsed().as_nanos();
    h = mix(h, digest(&o));
    println!("{h:016x} {ns}");
}

fn main() {
    let mut probe: Vec<u8> = Vec::with_capacity(77);
    probe.extend_from_slice(&[1, 2, 3]);
    assert_eq!(unsafe { *(&raw const probe).cast::<u8>().add(LEN).cast::<usize>() }, 3, "len is somewhere else in a Vec now");
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("check") => check(a[2].parse().unwrap(), a.get(3).map(String::as_str)),
        Some("time") => time(&a[2], a[3].parse().unwrap(), a[4].parse().unwrap()),
        _ => println!("{}", ALL.iter().map(|x| x.0).collect::<Vec<_>>().join(" ")),
    }
}
