//! The loops as somebody would write them in Rust, and a clock. Built twice by `bench.py`: for any x86-64, which is what a crate
//! ships as, and for this processor, where LLVM may use AVX2 and GFNI as well. Kept apart from the synthesizer.
use std::time::Instant;
type K = extern "C" fn(*const u8, *mut u8, usize, *const u8) -> usize;

macro_rules! table { ($f:expr) => {{ const T: [u8; 256] = { let mut t = [0u8; 256]; let mut i = 0; while i < 256 { t[i] = $f(i as u8); i += 1 } t }; T }} }
macro_rules! map { ($n:ident, $x:ident, $e:expr) => { extern "C" fn $n(s: *const u8, d: *mut u8, n: usize, _: *const u8) -> usize {
    let (s, d) = unsafe { (std::slice::from_raw_parts(s, n), std::slice::from_raw_parts_mut(d, n)) };
    for (d, s) in d.iter_mut().zip(s) { let $x = *s; *d = $e } n } } }
macro_rules! checked { ($n:ident, $x:ident, $e:expr) => { extern "C" fn $n(s: *const u8, d: *mut u8, n: usize, _: *const u8) -> usize {
    let (s, d) = unsafe { (std::slice::from_raw_parts(s, n), std::slice::from_raw_parts_mut(d, n)) };
    for (i, (d, s)) in d.iter_mut().zip(s).enumerate() { let $x = *s; let v = $e; if v == 255 { return i } *d = v } n } } }

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const B32: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
const fn find(s: &[u8], x: u8) -> u8 { let mut i = 0; while i < s.len() { if s[i] == x { return i as u8 } i += 1 } 255 }
const fn hex(x: u8) -> u8 { match x { b'0'..=b'9' => x - b'0', b'a'..=b'f' => x - b'a' + 10, b'A'..=b'F' => x - b'A' + 10, _ => 255 } }
const fn b32(x: u8) -> u8 { find(B32, x) }
const fn b64(x: u8) -> u8 { find(B64, x) }
const fn gmul(mut a: u8, mut b: u8) -> u8 { let mut r = 0; while b != 0 { if b & 1 != 0 { r ^= a } a = (a << 1) ^ if a & 128 != 0 { 0x1b } else { 0 }; b >>= 1 } r }
const fn sbox(x: u8) -> u8 { let (mut p, mut r, mut n) = (x, 1u8, 254); while n != 0 { if n & 1 == 1 { r = gmul(r, p) } p = gmul(p, p); n >>= 1 } r ^ r.rotate_left(1) ^ r.rotate_left(2) ^ r.rotate_left(3) ^ r.rotate_left(4) ^ 0x63 }
const SBOX: [u8; 256] = table!(sbox);
const fn isbox(y: u8) -> u8 { let mut i = 0; while SBOX[i] != y { i += 1 } i as u8 }
const fn crc8(x: u8) -> u8 { let mut c = x; let mut i = 0; while i < 8 { c = (c << 1) ^ if c & 128 != 0 { 7 } else { 0 }; i += 1 } c }

map!(hex_digit, x, b"0123456789abcdef"[(x & 15) as usize]);
map!(b32_char, x, B32[(x & 31) as usize]);
map!(b64_char, x, B64[(x & 63) as usize]);
map!(hex_or_bad, x, hex(x));
map!(b32_or_bad, x, table!(b32)[x as usize]);
map!(b64_or_bad, x, table!(b64)[x as usize]);
checked!(hex_checked, x, table!(hex)[x as usize]);
checked!(b32_checked, x, table!(b32)[x as usize]);
checked!(b64_checked, x, table!(b64)[x as usize]);
map!(lower, x, x.to_ascii_lowercase());
map!(upper, x, x.to_ascii_uppercase());
map!(rot13, x, match x { b'a'..=b'z' => (x - b'a' + 13) % 26 + b'a', b'A'..=b'Z' => (x - b'A' + 13) % 26 + b'A', _ => x });
map!(reverse, x, x.reverse_bits());
map!(rotate, x, x.rotate_left(3));
map!(gray, x, x ^ x >> 1);
map!(zigzag, x, (x >> 1) ^ (x & 1).wrapping_neg());
map!(dna, x, x ^ if x & 2 != 0 { 4 } else { 21 });
map!(crc, x, table!(crc8)[x as usize]);
map!(aes, x, SBOX[x as usize]);
map!(aes_inverse, x, table!(isbox)[x as usize]);
map!(popcount, x, x.count_ones() as u8);
map!(lzcnt, x, x.leading_zeros() as u8);
map!(tzcnt, x, x.trailing_zeros() as u8);
map!(parity, x, x.count_ones() as u8 & 1);
map!(utf8_len, x, match x { 0..=0x7f => 1, 0xc0..=0xdf => 2, 0xe0..=0xef => 3, 0xf0..=0xff => 4, _ => 0 });
map!(times3, x, x.wrapping_mul(3));
map!(clamp, x, x.clamp(16, 235));
map!(add40, x, x.saturating_add(40));

// Loops of Train crates.
const fn token(x: u8) -> bool { matches!(x, b'!' | b'#'..=b'\'' | b'*' | b'+' | b'-' | b'.' | b'^'..=b'`' | b'|' | b'~' | b'0'..=b'9' | b'a'..=b'z') }
const fn header(x: u8) -> u8 { if token(x) { x } else if x.is_ascii_uppercase() { x + 32 } else { 0 } }
const fn header_h2(x: u8) -> u8 { if token(x) { x } else { 0 } }
map!(http, x, table!(header)[x as usize]);
map!(http_h2, x, table!(header_h2)[x as usize]);
map!(digit, x, if x < 10 { x + b'0' } else { x.wrapping_add(b'a' - 10) });
map!(zip_path, x, match x { b'\\' => b'/', _ => x.to_ascii_lowercase() });
map!(fix, x, if matches!(x, b'A' | b'a' | b'C' | b'c' | b'G' | b'g' | b'T' | b't' | b'N' | b'n') { x } else { b'N' });
map!(seq_upper, x, if x & b' ' != 0 { x ^ b' ' } else { x });
map!(invert, x, 255 - x);
map!(dash, x, if x == b' ' { b'-' } else { x });
const fn method(x: u8) -> u8 { if token(x) || x.is_ascii_uppercase() { x } else { 0 } }
extern "C" fn method_chars(s: *const u8, d: *mut u8, n: usize, _: *const u8) -> usize {
    let (s, d) = unsafe { (std::slice::from_raw_parts(s, n), std::slice::from_raw_parts_mut(d, n)) };
    for (i, (d, s)) in d.iter_mut().zip(s).enumerate() { let v = table!(method)[*s as usize]; if v == 0 { return i } *d = v } n
}
extern "C" fn ascii_copy(s: *const u8, d: *mut u8, n: usize, _: *const u8) -> usize {
    let (s, d) = unsafe { (std::slice::from_raw_parts(s, n), std::slice::from_raw_parts_mut(d, n)) };
    for (i, (d, s)) in d.iter_mut().zip(s).enumerate() { if *s > 127 { return i } *d = *s } n
}

/// The table loop, for a function that comes as data: 256 results, then 256 flags. What a crate with a static table does.
extern "C" fn by_table(s: *const u8, d: *mut u8, n: usize, t: *const u8) -> usize {
    let (s, d, t) = unsafe { (std::slice::from_raw_parts(s, n), std::slice::from_raw_parts_mut(d, n), &*(t as *const [u8; 256])) };
    for (d, s) in d.iter_mut().zip(s) { *d = t[*s as usize] } n
}
extern "C" fn by_table_checked(s: *const u8, d: *mut u8, n: usize, t: *const u8) -> usize {
    let (s, d, t) = unsafe { (std::slice::from_raw_parts(s, n), std::slice::from_raw_parts_mut(d, n), &*(t as *const [u8; 512])) };
    for (i, (d, s)) in d.iter_mut().zip(s).enumerate() { if t[256 + *s as usize] == 0 { return i } *d = t[*s as usize] } n
}

/// In the order of `functions.D1 + functions.TRAIN`. gamma and the random permutation only exist as tables.
static NATURAL: [Option<K>; 40] = [Some(hex_digit), Some(b32_char), Some(b64_char), Some(hex_or_bad), Some(b32_or_bad), Some(b64_or_bad), Some(hex_checked), Some(b32_checked), Some(b64_checked), Some(lower), Some(upper), Some(rot13),
    Some(reverse), Some(rotate), Some(gray), Some(zigzag), Some(dna), Some(crc), Some(aes), Some(aes_inverse), Some(popcount), Some(lzcnt), Some(tzcnt), Some(parity), Some(utf8_len), Some(times3), Some(clamp), Some(add40), None, None,
    Some(http), Some(http_h2), Some(digit), Some(zip_path), Some(fix), Some(seq_upper), Some(invert), Some(dash), Some(method_chars), Some(ascii_copy)];
#[no_mangle] pub extern "C" fn natural(i: usize) -> Option<K> { NATURAL.get(i).copied().flatten() }
#[no_mangle] pub extern "C" fn scalar(checked: u32) -> K { if checked != 0 { by_table_checked } else { by_table } }

/// Nanoseconds for one call: the fastest of `rounds` groups of `calls`.
#[no_mangle] pub extern "C" fn clock(k: K, s: *const u8, d: *mut u8, n: usize, t: *const u8, calls: usize, rounds: usize) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..rounds { let b = Instant::now(); for _ in 0..calls { std::hint::black_box(k(std::hint::black_box(s), d, n, t)); } best = best.min(b.elapsed().as_nanos() as f64 / calls as f64) }
    best
}
