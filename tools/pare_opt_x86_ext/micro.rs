//! For `micro.py`. `pair`: two builds of the same loop, called in turns. `mixers`: family E4, written by hand with AVX2 and BMI2
//! against what rustc makes of the plain Rust, to see whether a kernel would pay at all.
use std::arch::x86_64::*;
use std::hint::black_box;
use std::time::Instant;
type F = unsafe extern "C" fn(*mut u8, *const u8, usize, u64, u64) -> u64;

/// Nanoseconds per call of f and g: `rounds` pairs, each of `calls` calls.
#[no_mangle]
pub unsafe extern "C" fn pair(f: F, g: F, d: *mut u8, s: *const u8, n: usize, a: u64, b: u64, calls: usize, rounds: usize, out: *mut f64) {
    let go = |h: F| { let t = Instant::now(); for _ in 0..calls { black_box(h(black_box(d), black_box(s), black_box(n), a, b)); } t.elapsed().as_nanos() as f64 / calls as f64 };
    go(f); go(g);
    for r in 0..rounds {
        let (x, y) = if r % 2 == 0 { let x = go(f); (x, go(g)) } else { let y = go(g); (go(f), y) };
        *out.add(2 * r) = x; *out.add(2 * r + 1) = y;
    }
}

const P1: u64 = 0x9E3779B185EBCA87;
const P2: u64 = 0xC2B2AE3D27D4EB4F;
const Q1: u32 = 0x9E3779B1;
const Q2: u32 = 0x85EBCA77;
const SEA: u64 = 0x6eed0e9da4d94a4f;

fn word(p: &[u8], i: usize) -> u64 { u64::from_le_bytes(p[8 * i..8 * i + 8].try_into().unwrap()) }
#[no_mangle] #[inline(never)] pub fn xxh64_scalar(p: &[u8]) -> [u64; 4] {
    let mut v = [1u64, 2, 3, 4];
    for c in p.chunks_exact(32) { for k in 0..4 { v[k] = v[k].wrapping_add(word(c, k).wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1); } }
    v
}
#[target_feature(enable = "avx2")] unsafe fn mul64(a: __m256i, b: __m256i) -> __m256i { // AVX2 has no vpmullq
    let cross = _mm256_mullo_epi32(a, _mm256_shuffle_epi32(b, 0xb1));
    let high = _mm256_slli_epi64(_mm256_add_epi32(cross, _mm256_srli_epi64(cross, 32)), 32);
    _mm256_add_epi64(_mm256_mul_epu32(a, b), high)
}
#[target_feature(enable = "avx2")] unsafe fn mul64b(a: __m256i, b: __m256i, bh: __m256i) -> __m256i { // three vpmuludq: no vpmulld, which is slow here
    let x = _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(a, 32), b), _mm256_mul_epu32(a, bh));
    _mm256_add_epi64(_mm256_mul_epu32(a, b), _mm256_slli_epi64(x, 32))
}
#[no_mangle] #[inline(never)] #[target_feature(enable = "avx2")] pub unsafe fn xxh64_avx2(p: &[u8]) -> [u64; 4] {
    let mut v = _mm256_setr_epi64x(1, 2, 3, 4);
    let (p1, p2) = (_mm256_set1_epi64x(P1 as i64), _mm256_set1_epi64x(P2 as i64));
    let (h1, h2) = (_mm256_srli_epi64(p1, 32), _mm256_srli_epi64(p2, 32));
    for c in p.chunks_exact(32) {
        v = _mm256_add_epi64(v, mul64b(_mm256_loadu_si256(c.as_ptr() as _), p2, h2));
        v = mul64b(_mm256_or_si256(_mm256_slli_epi64(v, 31), _mm256_srli_epi64(v, 33)), p1, h1);
    }
    let mut r = [0u64; 4]; _mm256_storeu_si256(r.as_mut_ptr() as _, v); r
}
fn diffuse(mut x: u64) -> u64 { x = x.wrapping_mul(SEA); x ^= (x >> 32) >> (x >> 60); x.wrapping_mul(SEA) }
#[no_mangle] #[inline(never)] pub fn seahash_scalar(p: &[u8]) -> [u64; 4] {
    let mut v = [1u64, 2, 3, 4];
    for c in p.chunks_exact(32) { for k in 0..4 { v[k] = diffuse(v[k] ^ word(c, k)); } }
    v
}
#[no_mangle] #[inline(never)] #[target_feature(enable = "avx2")] pub unsafe fn seahash_avx2(p: &[u8]) -> [u64; 4] {
    let mut v = _mm256_setr_epi64x(1, 2, 3, 4);
    let m = _mm256_set1_epi64x(SEA as i64);
    let h = _mm256_srli_epi64(m, 32);
    for c in p.chunks_exact(32) {
        v = mul64b(_mm256_xor_si256(v, _mm256_loadu_si256(c.as_ptr() as _)), m, h);
        v = _mm256_xor_si256(v, _mm256_srlv_epi64(_mm256_srli_epi64(v, 32), _mm256_srli_epi64(v, 60)));
        v = mul64b(v, m, h);
    }
    let mut r = [0u64; 4]; _mm256_storeu_si256(r.as_mut_ptr() as _, v); r
}
#[no_mangle] #[inline(never)] pub fn xxh32_scalar(p: &[u8]) -> [u32; 4] {
    let mut v = [1u32, 2, 3, 4];
    for c in p.chunks_exact(16) { for k in 0..4 { let x = u32::from_le_bytes(c[4 * k..4 * k + 4].try_into().unwrap()); v[k] = v[k].wrapping_add(x.wrapping_mul(Q2)).rotate_left(13).wrapping_mul(Q1); } }
    v
}
#[no_mangle] #[inline(never)] #[target_feature(enable = "avx2")] pub unsafe fn xxh32_sse(p: &[u8]) -> [u32; 4] {
    let mut v = _mm_setr_epi32(1, 2, 3, 4);
    let (q1, q2) = (_mm_set1_epi32(Q1 as i32), _mm_set1_epi32(Q2 as i32));
    for c in p.chunks_exact(16) {
        v = _mm_add_epi32(v, _mm_mullo_epi32(_mm_loadu_si128(c.as_ptr() as _), q2));
        v = _mm_mullo_epi32(_mm_or_si128(_mm_slli_epi32(v, 13), _mm_srli_epi32(v, 19)), q1);
    }
    let mut r = [0u32; 4]; _mm_storeu_si128(r.as_mut_ptr() as _, v); r
}
/// The loop of the usual varint crates: seven bits per byte, the top bit says that more follow.
#[no_mangle] #[inline(never)] pub fn varint_scalar(p: &[u8]) -> [u64; 4] {
    let (mut at, mut sum, mut count) = (0, 0u64, 0);
    while at < p.len() {
        let mut n = 0u64;
        for (i, &b) in p[at..].iter().enumerate() { n |= ((b & 0x7f) as u64) << (i * 7); if b & 0x80 == 0 { at += i + 1; break; } if i == 9 { return [0; 4]; } }
        sum = sum.wrapping_mul(31).wrapping_add(n); count += 1;
    }
    [sum, count, 0, 0]
}
/// Eight bytes at once with tzcnt and pext; longer numbers and the last seven bytes by the loop.
#[no_mangle] #[inline(never)] #[target_feature(enable = "bmi1,bmi2")] pub unsafe fn varint_pext(p: &[u8]) -> [u64; 4] {
    let (mut at, mut sum, mut count) = (0, 0u64, 0);
    while at < p.len() {
        let mut n = 0u64;
        let mut done = false;
        if at + 8 <= p.len() {
            let x = (p.as_ptr().add(at) as *const u64).read_unaligned();
            let ends = !x & 0x8080808080808080;
            if ends != 0 { n = _pext_u64(x & (ends ^ (ends - 1)), 0x7f7f7f7f7f7f7f7f); at += (ends.trailing_zeros() as usize >> 3) + 1; done = true; }
        }
        if !done { for (i, &b) in p[at..].iter().enumerate() { n |= ((b & 0x7f) as u64) << (i * 7); if b & 0x80 == 0 { at += i + 1; break; } if i == 9 { return [0; 4]; } } }
        sum = sum.wrapping_mul(31).wrapping_add(n); count += 1;
    }
    [sum, count, 0, 0]
}

fn varints(kind: usize, size: usize) -> Vec<u8> {
    let (mut r, mut v) = (7u64, vec![]);
    while v.len() < size {
        r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = match kind { 0 => 7, 1 => 7 * (1 + (r >> 60) % 2), 2 => 7 * (1 + (r >> 60) % 5), _ => 35 };
        let mut n = (r >> 20) & ((1 << bits) - 1) | if kind == 3 { 1 << 34 } else { 0 };
        while n > 127 { v.push(n as u8 | 128); n >>= 7; }
        v.push(n as u8);
    }
    v
}

/// Case `which`, arm 0 or 1. Returns something of the result; both arms must agree.
unsafe fn arm(which: usize, second: bool, p: &[u8]) -> u64 {
    let mix = |v: [u64; 4]| v.iter().fold(0u64, |a, x| a.rotate_left(9) ^ x);
    let small = |v: [u32; 4]| v.iter().fold(0u64, |a, x| a.rotate_left(9) ^ *x as u64);
    match (which, second) {
        (0, false) => mix(xxh64_scalar(p)), (0, true) => mix(xxh64_avx2(p)), (1, false) => mix(seahash_scalar(p)), (1, true) => mix(seahash_avx2(p)),
        (2, false) => small(xxh32_scalar(p)), (2, true) => small(xxh32_sse(p)), (_, false) => mix(varint_scalar(p)), (_, true) => mix(varint_pext(p)),
    }
}
/// Nanoseconds per call for each round and arm. Returns 1 if both arms agree.
#[no_mangle]
pub unsafe extern "C" fn mixers(which: usize, size: usize, calls: usize, rounds: usize, out: *mut f64) -> u32 {
    let data = if which < 3 { (0..size).map(|i| (i * 167 >> 3) as u8 ^ i as u8).collect() } else { varints(which - 3, size) };
    let go = |second: bool| { let t = Instant::now(); let mut x = 0; for _ in 0..calls { x ^= black_box(arm(which, second, black_box(&data))).wrapping_add(x << 1); } (t.elapsed().as_nanos() as f64 / calls as f64, x) };
    let same = go(false).1 == go(true).1;
    for r in 0..rounds {
        let (x, y) = if r % 2 == 0 { let x = go(false).0; (x, go(true).0) } else { let y = go(true).0; (go(false).0, y) };
        *out.add(2 * r) = x; *out.add(2 * r + 1) = y;
    }
    let _ = mul64;
    same as u32
}
