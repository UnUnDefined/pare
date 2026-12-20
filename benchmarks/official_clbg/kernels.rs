//! The single source for both the native and Pare builds.
pub fn clbg_lcg_advance(steps: u32, seed: u32, mult: u32, inc: u32) -> u32 {
    let mut state = seed;
    for _ in 0..steps {
        state = state.wrapping_mul(mult).wrapping_add(inc);
    }
    state
}

pub fn clbg_fib_mod32(n: u32) -> u32 {
    let (mut a, mut b) = (0u32, 1u32);
    for _ in 0..n {
        let next = a.wrapping_add(b);
        a = b;
        b = next;
    }
    a
}

pub fn clbg_sum_sq(n: u32) -> u32 {
    let mut total = 0u32;
    for i in 0..n {
        total = total.wrapping_add(i.wrapping_mul(i));
    }
    total
}

pub fn clbg_sum_cube(n: u32) -> u32 {
    let mut total = 0u32;
    for i in 0..n {
        total = total.wrapping_add(i.wrapping_mul(i).wrapping_mul(i));
    }
    total
}

pub fn clbg_affine_sum(n: u32, init: u32, slope: u32, offset: u32) -> u32 {
    let mut total = init;
    for i in 0..n {
        total = total.wrapping_add(i.wrapping_mul(slope).wrapping_add(offset));
    }
    total
}

pub fn clbg_find_delim4(buf: &[u8], d0: u8, d1: u8, d2: u8, d3: u8) -> usize {
    buf.iter()
        .position(|&b| b == d0 || b == d1 || b == d2 || b == d3)
        .unwrap_or(buf.len())
}

pub fn clbg_find_non_ascii(buf: &[u8]) -> usize {
    buf.iter().position(|&b| b >= 128).unwrap_or(buf.len())
}

pub fn clbg_count_byte(buf: &[u8], needle: u8) -> usize {
    buf.iter().filter(|&&b| b == needle).count()
}
