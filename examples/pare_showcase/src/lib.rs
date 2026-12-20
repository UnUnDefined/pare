//! Pare 7-Family Showcase — ordinary, idiomatic safe Rust loops across all 7 families
//! supported by Pare's < 1 ms dual-AnTT (`axioms: none`) verified certificate store.

// --- 1. Algebraic Work-Eliminating Maps ---
pub fn pare_showcase_reconcile(stock: &mut [u32], incoming: &[u32]) {
    assert_eq!(stock.len(), incoming.len());
    for i in 0..stock.len() {
        let kept = stock[i].min(incoming[i]);
        let extra = incoming[i].saturating_sub(stock[i]);
        stock[i] = kept.wrapping_add(extra);
    }
}

pub fn pare_showcase_blend(dst: &mut [u32], src: &[u32], mask: u32) {
    assert_eq!(dst.len(), src.len());
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = (*d & !mask) | (*s & mask);
    }
}

// --- 2. Absorbing-State Early-Exit Reductions ---
pub fn pare_showcase_sat_add(vals: &[u32], start: u32) -> u32 {
    let mut acc = start;
    for &v in vals {
        acc = acc.saturating_add(v);
    }
    acc
}

pub fn pare_showcase_clamped_sat_add(vals: &[u32], start: u32, limit: u32) -> u32 {
    let mut acc = start;
    for &v in vals {
        acc = acc.saturating_add(v).min(limit);
    }
    acc
}

pub fn pare_showcase_min(vals: &[u32], start: u32) -> u32 {
    let mut acc = start;
    for &v in vals {
        acc = acc.min(v);
    }
    acc
}

pub fn pare_showcase_and(vals: &[u32], start: u32) -> u32 {
    let mut acc = start;
    for &v in vals {
        acc &= v;
    }
    acc
}

pub fn pare_showcase_or(vals: &[u32], start: u32) -> u32 {
    let mut acc = start;
    for &v in vals {
        acc |= v;
    }
    acc
}

pub fn pare_showcase_sat_add_shr3(vals: &[u32], start: u32) -> u32 {
    let mut acc = start;
    for &v in vals {
        acc = acc.saturating_add(v >> 3);
    }
    acc
}

// --- 3. Early-Exit Vector Search ---
pub fn pare_showcase_find_ge(samples: &[u32], alert_threshold: u32) -> usize {
    samples.iter().position(|&x| x >= alert_threshold).unwrap_or(samples.len())
}

// --- 4. u8 AVX2 Byte / JSON / CSV Scanners ---
pub fn pare_showcase_json_delim4(buf: &[u8], c0: u8, c1: u8, c2: u8, c3: u8) -> usize {
    buf.iter()
        .position(|&b| b == c0 || b == c1 || b == c2 || b == c3)
        .unwrap_or(buf.len())
}

pub fn pare_showcase_non_ascii(buf: &[u8]) -> usize {
    buf.iter().position(|&b| b >= 128).unwrap_or(buf.len())
}

pub fn pare_showcase_count_newlines(buf: &[u8], nl: u8) -> usize {
    buf.iter().filter(|&&b| b == nl).count()
}

// --- 5. Multi-Pass Fusion (Zero Temp Allocation & Bandwidth Cutting) ---
// Deliberately reordered parameters (a, b before init, cap) to verify AST ABI binding!
pub fn pare_showcase_fused_scaled_sum(src: &[u32], a: u32, b: u32, init: u32, cap: u32) -> u32 {
    let mut tmp = vec![0u32; src.len()];
    for i in 0..src.len() {
        tmp[i] = (src[i].wrapping_mul(a).wrapping_add(b)) >> 3;
    }
    let mut acc = init;
    for &x in &tmp {
        acc = acc.saturating_add(x).min(cap);
    }
    acc
}

pub fn pare_showcase_fused_transform_sum(src: &[u32], init: u32, cap: u32, a: u32, b: u32) -> u32 {
    let mut tmp = vec![0u32; src.len()];
    for i in 0..src.len() {
        tmp[i] = src[i].wrapping_mul(a).wrapping_add(b);
    }
    let mut acc = init;
    for &x in &tmp {
        acc = acc.saturating_add(x).min(cap);
    }
    acc
}

pub fn pare_showcase_fused_3pass(dst: &mut [u32], src: &[u32], gain: u32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = dst[i].wrapping_add(src[i].wrapping_mul(gain));
    }
    for i in 0..dst.len() {
        dst[i] = dst[i].min(0xbfff_ffff);
    }
    for i in 0..dst.len() {
        dst[i] = dst[i] ^ 0xa5a5_5a5a;
    }
}

// --- 6. Parallel Prefix Scan & 2x2 Matrix Recurrence Teleport ---
pub fn pare_showcase_prefix_sum(values: &mut [u32]) {
    let mut running = 0u32;
    for x in values.iter_mut() {
        running = running.wrapping_add(*x);
        *x = running;
    }
}

pub fn pare_showcase_fib(steps: u32) -> u32 {
    let (mut a, mut b) = (0u32, 1u32);
    for _ in 0..steps {
        let next = a.wrapping_add(b);
        a = b;
        b = next;
    }
    a
}

// --- 7. O(1) / O(log n) Modular Series & Polynomials ---
pub fn pare_showcase_affine_rec(ticks: u32, seed: u32, mult: u32, inc: u32) -> u32 {
    let mut state = seed;
    for _ in 0..ticks {
        state = state.wrapping_mul(mult).wrapping_add(inc);
    }
    state
}

pub fn pare_showcase_affine_sum(count: u32, init: u32, slope: u32, offset: u32) -> u32 {
    let mut total = init;
    for i in 0..count {
        total = total.wrapping_add(i.wrapping_mul(slope).wrapping_add(offset));
    }
    total
}

pub fn pare_showcase_sum_sq(n: u32) -> u32 {
    let mut total = 0u32;
    for i in 0..n {
        total = total.wrapping_add(i.wrapping_mul(i));
    }
    total
}

pub fn pare_showcase_sum_cube(n: u32) -> u32 {
    let mut total = 0u32;
    for i in 0..n {
        total = total.wrapping_add(i.wrapping_mul(i).wrapping_mul(i));
    }
    total
}

pub fn pare_showcase_split_add(n: u32, init: u32, slope: u32, offset: u32) -> u32 {
    let mut acc = init;
    for i in 0..n {
        let term = i.wrapping_mul(slope).wrapping_add(offset);
        acc = (acc ^ term).wrapping_add((acc & term) << 1);
    }
    acc
}

// --- 8. Stage-1 Multi-Hit Bitmask Delimiter Indexers (simdjson / 1BRC / CSV) ---
pub fn pare_showcase_index_delim4(src: &[u8], d0: u8, d1: u8, d2: u8, d3: u8, out: &mut [u32]) -> usize {
    assert!(out.len() >= src.len());
    let mut count = 0usize;
    for i in 0..src.len() {
        let b = src[i];
        if b == d0 || b == d1 || b == d2 || b == d3 {
            out[count] = i as u32;
            count += 1;
        }
    }
    count
}

pub fn pare_showcase_index_delim2(src: &[u8], d0: u8, d1: u8, out: &mut [u32]) -> usize {
    assert!(out.len() >= src.len());
    let mut count = 0usize;
    for i in 0..src.len() {
        let b = src[i];
        if b == d0 || b == d1 {
            out[count] = i as u32;
            count += 1;
        }
    }
    count
}

// --- 9. AVX2 vpshufb Byte-LUT, 4-Byte Histogram, & ASCII Uppercase ---
pub fn pare_showcase_count_bytes4(src: &[u8], c0: u8, c1: u8, c2: u8, c3: u8, out: &mut [usize; 4]) {
    let (mut n0, mut n1, mut n2, mut n3) = (0usize, 0usize, 0usize, 0usize);
    for &b in src {
        if b == c0 { n0 += 1; }
        if b == c1 { n1 += 1; }
        if b == c2 { n2 += 1; }
        if b == c3 { n3 += 1; }
    }
    out[0] = n0;
    out[1] = n1;
    out[2] = n2;
    out[3] = n3;
}

pub fn pare_showcase_ascii_upper(dst: &mut [u8]) {
    for b in dst.iter_mut() {
        if *b >= b'a' && *b <= b'z' {
            *b -= 32;
        }
    }
}

pub fn pare_showcase_dna_revcomp(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    let table: [u8; 256] = {
        let mut t = [0u8; 256];
        let mut i = 0;
        while i < 256 { t[i] = i as u8; i += 1; }
        let mut j = 0;
        while j < 16 {
            let b = b"ACGTUMRWSYKVHDBN"[j];
            let c = b"TGCAAKYWSRMBDHVN"[j];
            t[b as usize] = c;
            t[b.to_ascii_lowercase() as usize] = c;
            j += 1;
        }
        t
    };
    let n = src.len();
    for i in 0..n {
        dst[i] = table[src[n - 1 - i] as usize];
    }
}

// --- 10. Quantized AI Dot Products & IEEE-754 f32 AVX2+FMA3 ---
pub fn pare_showcase_dot_i16(a: &[i16], b: &[i16]) -> i32 {
    assert_eq!(a.len(), b.len());
    let mut acc = 0i32;
    for i in 0..a.len() {
        acc = acc.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32));
    }
    acc
}

pub fn pare_showcase_dot_u8_i8(a: &[u8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    let mut acc = 0i32;
    for i in 0..a.len() {
        acc = acc.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32));
    }
    acc
}

pub fn pare_showcase_dot_u7_i8(a: &[u8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    assert!(a.is_ascii());
    let mut acc = 0i32;
    for i in 0..a.len() {
        acc = acc.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32));
    }
    acc
}

pub fn pare_showcase_fma_saxpy(dst: &mut [f32], src: &[f32], alpha: f32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = src[i].mul_add(alpha, dst[i]);
    }
}

pub fn pare_showcase_fma_relu(dst: &mut [f32], src: &[f32], scale: f32, bias: f32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        let y = src[i].mul_add(scale, bias);
        dst[i] = if y > 0.0 { y } else { 0.0 };
    }
}
