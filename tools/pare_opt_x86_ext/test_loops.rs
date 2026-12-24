//! Loops for `test_pare_opt_x86_ext.py`: at least one for each kind of kernel, and at the end some that must stay as they are.
//! All have the same arguments, so that `test_driver.rs` can call any of them: f(dst, src, n, a, b).
macro_rules! loops {
    ($($name:ident($d:ident, $s:ident, $n:ident, $a:ident, $b:ident) $body:block)*) => {
        $(#[no_mangle] pub unsafe extern "C" fn $name($d: *mut u8, $s: *const u8, $n: usize, $a: u64, $b: u64) -> u64 $body)*
    };
}

const fn mixed() -> [u8; 256] { let mut t = [0u8; 256]; let mut i = 0; while i < 256 { t[i] = (i as u8).wrapping_mul(167) ^ 0x5a; i += 1; } t }
const fn letters() -> [u8; 64] { let mut t = [0u8; 64]; let mut i = 0; while i < 64 { t[i] = b'!' + (i * 7 % 90) as u8; i += 1; } t }
const fn hex() -> [u8; 256] {
    let mut t = [255u8; 256]; let mut i = 0;
    while i < 10 { t[48 + i] = i as u8; i += 1; }
    i = 0; while i < 6 { t[65 + i] = 10 + i as u8; t[97 + i] = 10 + i as u8; i += 1; }
    t
}
static T256: [u8; 256] = mixed();
static T64: [u8; 64] = letters();
static T32: [u8; 32] = *b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
static T16: [u8; 16] = *b"0123456789abcdef";
static HEX: [u8; 256] = hex();

unsafe fn get<T: Copy>(p: *const u8, i: usize) -> T { (p as *const T).add(i).read_unaligned() }
unsafe fn put<T>(p: *mut u8, i: usize, x: T) { (p as *mut T).add(i).write_unaligned(x) }
/// LLVM must not know that this pointer may be read.
unsafe fn hidden(mut p: *const usize) -> *const usize { core::arch::asm!("/* {0} */", inout(reg) p); p }
fn clamp8(x: i32) -> u8 { if x < 0 { 0 } else if x > 255 { 255 } else { x as u8 } }

loops! {
    // -- copies. In copy_back* the source is `a` bytes in front of the destination, in the same memory.
    copy_back(d, _s, n, a, _b) { for i in 0..n { *d.add(i) = *d.sub(a as usize).add(i); } 0 }
    copy_window(d, _s, n, a, _b) {
        let all = core::slice::from_raw_parts_mut(d.sub(a as usize), a as usize + n);
        let mut at = a as usize;
        for _ in 0..n { all[at] = all[at - a as usize]; at += 1; }
        at as u64
    }
    copy_back4(d, _s, n, a, _b) { let s = d.sub(a as usize); for i in 0..n { put::<u32>(d, i, get(s, i)); } 0 }
    copy_apart(d, s, n, _a, _b) { for i in 0..n { *d.add(i) = *s.add(i); } n as u64 }
    fill_pixels(d, _s, n, a, _b) { for i in 0..n { *d.add(3 * i) = a as u8; *d.add(3 * i + 1) = (a >> 8) as u8; *d.add(3 * i + 2) = (a >> 16) as u8; } 0 }

    // -- bytes and tables
    upper(d, s, n, _a, _b) { for i in 0..n { let c = *s.add(i); *d.add(i) = if c.is_ascii_lowercase() { c - 32 } else { c }; } 0 }
    table256(d, s, n, _a, _b) { for i in 0..n { *d.add(i) = T256[*s.add(i) as usize]; } 0 }
    table64(d, s, n, _a, _b) { for i in 0..n { *d.add(i) = T64[(*s.add(i) & 63) as usize]; } 0 }
    table32(d, s, n, _a, _b) { for i in 0..n { *d.add(i) = T32[(*s.add(i) >> 3) as usize]; } 0 }
    hex_digits(d, s, n, _a, _b) { for i in 0..n { let c = *s.add(i); *d.add(2 * i) = T16[(c >> 4) as usize]; *d.add(2 * i + 1) = T16[(c & 15) as usize]; } 0 }
    hex_values(d, s, n, _a, _b) {
        for i in 0..n {
            let (x, y) = (HEX[*s.add(2 * i) as usize], HEX[*s.add(2 * i + 1) as usize]);
            if x == 255 || y == 255 { return i as u64; }
            *d.add(i) = x << 4 | y;
        }
        !0
    }
    five_bits(d, s, n, _a, _b) {
        for i in 0..n {
            let mut x = 0u64;
            for k in 0..5 { x = x << 8 | *s.add(5 * i + k) as u64; }
            for k in 0..8 { *d.add(8 * i + k) = T32[(x >> (35 - 5 * k) & 31) as usize]; }
        }
        0
    }
    xor_key(d, _s, n, a, _b) { for i in 0..n { *d.add(i) ^= a as u8; } 0 }
    swap16(d, s, n, _a, _b) { for i in 0..n { put::<u16>(d, i, get::<u16>(s, i).swap_bytes()); } 0 }
    backward(d, s, n, _a, _b) { for i in 0..n { *d.add(i) = (*s.add(n - 1 - i)).wrapping_add(3); } 0 }
    until_zero(d, s, n, _a, _b) { let mut i = 0; while i < n { let c = *s.add(i); if c == 0 { break; } *d.add(i) = c ^ 1; i += 1; } i as u64 }

    // -- pixels
    ycbcr(d, s, n, _a, _b) {
        let (ys, bs, rs) = (s, s.add(n), s.add(2 * n));
        for i in 0..n {
            let (y, cb, cr) = (((*ys.add(i) as i32) << 20) + (1 << 19), *bs.add(i) as i32 - 128, *rs.add(i) as i32 - 128);
            *d.add(3 * i) = clamp8((y + 1470104 * cr) >> 20);
            *d.add(3 * i + 1) = clamp8((y - 360857 * cb - 748830 * cr) >> 20);
            *d.add(3 * i + 2) = clamp8((y + 1858077 * cb) >> 20);
        }
        0
    }
    gray(d, s, n, _a, _b) { for i in 0..n { let p = s.add(3 * i); *d.add(i) = ((77 * *p as u32 + 150 * *p.add(1) as u32 + 29 * *p.add(2) as u32 + 128) >> 8) as u8; } 0 }
    blend(d, s, n, a, _b) { let w = a as u8 as u32; for i in 0..n { *d.add(i) = ((*d.add(i) as u32 * (255 - w) + *s.add(i) as u32 * w + 127) >> 8) as u8; } 0 }
    bgr(d, s, n, _a, _b) { for i in 0..n { for k in 0..3 { *d.add(3 * i + k) = *s.add(3 * i + 2 - k); } } 0 }
    clamp16(d, s, n, a, _b) { for i in 0..n { *d.add(i) = clamp8((get::<i16>(s, i) as i32 * a as i16 as i32 + 64) >> 7); } 0 }
    smooth(d, s, n, _a, _b) { for i in 0..n { let (x, y) = (*s.add(i) as u32, *s.add(i + 1) as u32); *d.add(2 * i) = ((3 * x + y + 2) >> 2) as u8; *d.add(2 * i + 1) = ((x + 3 * y + 2) >> 2) as u8; } 0 }
    mix32(d, s, n, a, _b) { for i in 0..n { let x = get::<u32>(s, i).wrapping_mul(a as u32 | 1); put(d, i, (x ^ x >> 15).rotate_left(13)); } 0 }

    // -- floating point, as strict as Rust has it
    axpy4(d, s, n, a, _b) { let k = f32::from_bits(a as u32); for i in 0..n { put(d, i, k * get::<f32>(s, i) + get::<f32>(d, i)); } 0 }
    axpy8(d, s, n, a, _b) { let k = f64::from_bits(a); for i in 0..n { put(d, i, k * get::<f64>(s, i) + get::<f64>(d, i)); } 0 }
    fused4(d, s, n, a, _b) { let k = f32::from_bits(a as u32); for i in 0..n { put(d, i, k.mul_add(get(s, i), get(d, i))); } 0 }
    fused8(d, s, n, a, _b) { let k = f64::from_bits(a); for i in 0..n { put(d, i, k.mul_add(get(s, i), get(d, i))); } 0 }
    ratio4(d, s, n, a, _b) { let k = f32::from_bits(a as u32); for i in 0..n { put(d, i, (get::<f32>(s, i) - k) / get::<f32>(d, i)); } 0 }
    ratio8(d, s, n, a, _b) { let k = f64::from_bits(a); for i in 0..n { put(d, i, (get::<f64>(s, i) - k) / get::<f64>(d, i)); } 0 }
    root8(d, s, n, _a, _b) { for i in 0..n { put(d, i, get::<f64>(s, i).abs().sqrt()); } 0 }
    negated4(d, s, n, _a, _b) { for i in 0..n { put(d, i, -get::<f32>(s, i)); } 0 }
    smaller4(d, s, n, _a, _b) { for i in 0..n { let (x, y) = (get::<f32>(s, i), get::<f32>(d, i)); put(d, i, if x < y { x } else { y }); } 0 }
    larger8(d, s, n, _a, _b) { for i in 0..n { let (x, y) = (get::<f64>(s, i), get::<f64>(d, i)); put(d, i, if x > y { x } else { y }); } 0 }
    between4(d, s, n, a, b) {
        let (lo, hi) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
        for i in 0..n { let x = get::<f32>(s, i); let x = if x < lo { lo } else { x }; put(d, i, if x > hi { hi } else { x }); }
        0
    }
    reversed8(d, s, n, a, _b) { let k = f64::from_bits(a); for i in 0..n { put(d, i, get::<f64>(s, n - 1 - i) * k); } 0 }
    rows4(d, s, n, a, b) { // rows of a Vec<Vec<f32>>: where they are and how long is read again in each turn. Now and then the first test fails, and
        // then there is no second row: looking for it would end the program.
        let none = b % 5 == 0;
        let (to, from) = ([d as usize, if none { 0 } else { n }], [s as usize, n]);
        let (p, q) = (hidden(to.as_ptr()), hidden(if none { 64 as *const usize } else { from.as_ptr() }));
        let k = f32::from_bits(a as _);
        for i in 0..n {
            if i >= *p.add(1) { return i as u64 + 1; }
            if i >= *q.add(1) { return !(i as u64); }
            let x = get::<f32>(*q as *const u8, i);
            put(*p as *mut u8, i, get::<f32>(*p as *const u8, i) - k * x);
        }
        0
    }
    rows8(d, s, n, a, b) { // rows of a Vec<Vec<f64>>: where they are and how long is read again in each turn. Now and then the first test fails, and
        // then there is no second row: looking for it would end the program.
        let none = b % 5 == 0;
        let (to, from) = ([d as usize, if none { 0 } else { n }], [s as usize, n]);
        let (p, q) = (hidden(to.as_ptr()), hidden(if none { 64 as *const usize } else { from.as_ptr() }));
        let k = f64::from_bits(a as _);
        for i in 0..n {
            if i >= *p.add(1) { return i as u64 + 1; }
            if i >= *q.add(1) { return !(i as u64); }
            let x = get::<f64>(*q as *const u8, i);
            put(*p as *mut u8, i, get::<f64>(*p as *const u8, i) - k * x);
        }
        0
    }

    // -- what the program needs after the loop
    last_and_count(d, s, n, a, b) {
        let (mut i, mut last, mut sum) = (0usize, 7u8, a);
        while i < n { last = *s.add(i) >> 1; *d.add(i) = last; sum = sum.wrapping_add(b); i += 1; }
        sum ^ (last as u64) << 32 ^ (i as u64) << 40
    }
}

// What must not be lowered: each of these is nearly one of the loops above.
loops! {
    bad_running_sum(d, s, n, _a, _b) { let mut x = 0f32; for i in 0..n { x += get::<f32>(s, i); put(d, i, x); } 0 }
    bad_prefix(d, _s, n, _a, _b) { for i in 1..n { *d.add(i) = (*d.add(i)).wrapping_add(*d.add(i - 1)); } 0 }
    bad_pack(d, s, n, _a, _b) { let mut k = 0; for i in 0..n { let c = *s.add(i); *d.add(k) = c; k += (c > 99) as usize; } k as u64 }
    bad_histogram(d, s, n, _a, _b) { for i in 0..n { let p = d.add((*s.add(i) & 63) as usize); *p = (*p).wrapping_add(1); } 0 }
    bad_volatile(d, s, n, _a, _b) { for i in 0..n { d.add(i).write_volatile(*s.add(i)); } 0 }
    bad_varint(d, s, n, _a, _b) { let (mut i, mut k) = (0, 0); while i < n { let c = *s.add(i); i += 1 + (c >> 7) as usize; *d.add(k) = c; k += 1; } k as u64 }
    bad_in_place(d, _s, n, _a, _b) { let mut i = 0; while i < n { let c = *d.add(i); if c == 0 { break; } *d.add(i) = c ^ 1; i += 1; } i as u64 }
    bad_hash(d, s, n, a, _b) { let mut h = a as u32; for i in 0..n { h = (h ^ *s.add(i) as u32).wrapping_mul(0x01000193); *d.add(i) = h as u8; } h as u64 }
}
