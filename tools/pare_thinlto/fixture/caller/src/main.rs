//! One caller per function of `helper`, with names that stay readable.

#[no_mangle]
#[inline(never)]
pub fn call_small(data: &[u8]) -> u32 {
    helper::small(data) ^ 1
}

#[no_mangle]
#[inline(never)]
pub fn call_copied_only(data: &[u8]) -> u32 {
    data.iter().fold(7, |h, &b| helper::copied_only(h, b))
}

#[no_mangle]
#[inline(never)]
pub fn call_copied_only_again(data: &[u8]) -> u32 {
    data.iter().fold(9, |h, &b| helper::copied_only(h, b ^ 1))
}

#[no_mangle]
#[inline(never)]
pub fn call_medium(data: &[u8]) -> u32 {
    data.iter().fold(7, |h, &b| helper::medium(h, b))
}

#[no_mangle]
#[inline(never)]
pub fn call_large(data: &[u8]) -> u32 {
    data.iter().fold(7, |h, &b| helper::large(h, b))
}

fn main() {
    let data: Vec<u8> = (0..4096u32).map(|i| (i * 7 + i / 5) as u8).collect();
    let d = std::hint::black_box(&data[..]);
    println!("{:08x} {:08x} {:08x} {:08x} {:08x}", call_small(d), call_copied_only(d), call_copied_only_again(d), call_medium(d), call_large(d));
}
