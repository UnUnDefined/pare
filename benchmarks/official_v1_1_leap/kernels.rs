// Ordinary, 100% safe Rust kernels for the Official v1.1 Progress Leap Benchmark.
// Compiled BOTH natively (`rustc --edition=2024 -C opt-level=3 -C target-cpu=native`)
// AND through `./target/release/pare-fast` (41-cert dual-AnTT `axioms: none` store).

pub fn v11_index_delim4(src: &[u8], d0: u8, d1: u8, d2: u8, d3: u8, out: &mut [u32]) -> usize {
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

pub fn v11_index_delim2(src: &[u8], d0: u8, d1: u8, out: &mut [u32]) -> usize {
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

pub fn v11_count_bytes4(src: &[u8], c0: u8, c1: u8, c2: u8, c3: u8, out: &mut [usize; 4]) {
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

pub fn v11_ascii_to_upper(dst: &mut [u8]) {
    for b in dst.iter_mut() {
        if *b >= b'a' && *b <= b'z' {
            *b -= 32;
        }
    }
}

pub fn v11_dna_revcomp(dst: &mut [u8], src: &[u8]) {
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

pub fn v11_find_delim4(buf: &[u8], d0: u8, d1: u8, d2: u8, d3: u8) -> usize {
    buf.iter()
        .position(|&b| b == d0 || b == d1 || b == d2 || b == d3)
        .unwrap_or(buf.len())
}

pub fn v11_find_non_ascii(buf: &[u8]) -> usize {
    buf.iter().position(|&b| b >= 128).unwrap_or(buf.len())
}

pub fn v11_dot_i16(a: &[i16], b: &[i16]) -> i32 {
    assert_eq!(a.len(), b.len());
    let mut acc = 0i32;
    for i in 0..a.len() {
        acc = acc.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32));
    }
    acc
}

pub fn v11_dot_u8_i8(a: &[u8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    let mut acc = 0i32;
    for i in 0..a.len() {
        acc = acc.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32));
    }
    acc
}

pub fn v11_dot_u7_i8(a: &[u8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    assert!(a.is_ascii());
    let mut acc = 0i32;
    for i in 0..a.len() {
        acc = acc.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32));
    }
    acc
}

pub fn v11_fma_saxpy(dst: &mut [f32], src: &[f32], alpha: f32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] = src[i].mul_add(alpha, dst[i]);
    }
}

pub fn v11_fma_relu(dst: &mut [f32], src: &[f32], scale: f32, bias: f32) {
    assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        let y = src[i].mul_add(scale, bias);
        dst[i] = if y > 0.0 { y } else { 0.0 };
    }
}
