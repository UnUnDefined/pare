pub fn find_delim4(buf: &[u8], d0: u8, d1: u8, d2: u8, d3: u8) -> usize {
    buf.iter()
        .position(|&b| b == d0 || b == d1 || b == d2 || b == d3)
        .unwrap_or(buf.len())
}

pub fn find_non_ascii(buf: &[u8]) -> usize {
    buf.iter().position(|&b| b >= 128).unwrap_or(buf.len())
}

pub fn count_byte(buf: &[u8], needle: u8) -> usize {
    buf.iter().filter(|&&b| b == needle).count()
}
