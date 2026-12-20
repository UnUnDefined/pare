use bstr::ByteSlice;
use std::{hint::black_box, time::Instant};
fn main() {
    let data = vec![b'a'; 1 << 20];
    let start = Instant::now();
    for _ in 0..1024 {
        assert!(ByteSlice::is_ascii(black_box(data.as_slice())));
    }
    println!("bstr_ascii {}", start.elapsed().as_nanos());
}
