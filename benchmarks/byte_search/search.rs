pub fn first3(s: &[u8], a: u8, b: u8, c: u8) -> usize {
    s.iter()
        .position(|&x| x == a || x == b || x == c)
        .unwrap_or(s.len())
}
