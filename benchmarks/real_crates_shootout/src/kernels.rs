// These same safe functions also serve as native Rust benchmarks.
pub fn pare_find_delim4(buf: &[u8], d0: u8, d1: u8, d2: u8, d3: u8) -> usize {
    buf.iter()
        .position(|&b| b == d0 || b == d1 || b == d2 || b == d3)
        .unwrap_or(buf.len())
}

pub fn pare_find_non_ascii(buf: &[u8]) -> usize {
    buf.iter().position(|&b| b >= 128).unwrap_or(buf.len())
}

pub fn pare_count_byte(buf: &[u8], needle: u8) -> usize {
    buf.iter().filter(|&&b| b == needle).count()
}

pub fn pare_count_bytes4(src: &[u8], c0: u8, c1: u8, c2: u8, c3: u8, out: &mut [usize; 4]) {
    let (mut n0, mut n1, mut n2, mut n3) = (0usize, 0usize, 0usize, 0usize);
    for &b in src {
        if b == c0 {
            n0 += 1;
        }
        if b == c1 {
            n1 += 1;
        }
        if b == c2 {
            n2 += 1;
        }
        if b == c3 {
            n3 += 1;
        }
    }
    out[0] = n0;
    out[1] = n1;
    out[2] = n2;
    out[3] = n3;
}

pub fn pare_index_delim2(src: &[u8], d0: u8, d1: u8, out: &mut [u32]) -> usize {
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

pub fn pare_index_delim4(src: &[u8], d0: u8, d1: u8, d2: u8, d3: u8, out: &mut [u32]) -> usize {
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

pub fn pare_ascii_to_upper(dst: &mut [u8]) {
    for b in dst.iter_mut() {
        if *b >= b'a' && *b <= b'z' {
            *b -= 32;
        }
    }
}

pub fn pare_dna_revcomp(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    let mut table = [0u8; 256];
    for (i, v) in table.iter_mut().enumerate() {
        *v = i as u8;
    }
    for (&b, &c) in b"ACGTUMRWSYKVHDBN".iter().zip(b"TGCAAKYWSRMBDHVN") {
        table[b as usize] = c;
        table[b.to_ascii_lowercase() as usize] = c;
    }
    let n = src.len();
    for i in 0..n {
        dst[i] = table[src[n - 1 - i] as usize];
    }
}
