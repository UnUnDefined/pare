//! Pixmap::decode_png makes RGBA out of other formats with four pushes per pixel. Built as an example inside an exported tiny-skia.
//! `micro_real time CASE SIDE TURNS` prints a checksum and nanoseconds.
use std::{hint::black_box, time::Instant};

#[inline(never)]
fn work_real(file: &[u8], turns: usize) -> u64 {
    let mut h = 0u64;
    for _ in 0..turns {
        let p = tiny_skia::Pixmap::decode_png(black_box(file)).unwrap();
        for x in p.data().chunks_exact(8).step_by(61) {
            h = (h ^ u64::from_le_bytes(x.try_into().unwrap())).wrapping_mul(0x9e3779b97f4a7c15).rotate_left(29);
        }
    }
    h
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (color, bytes) = match a[2].as_str() {
        "gray" => (png::ColorType::Grayscale, 1),
        "gray_alpha" => (png::ColorType::GrayscaleAlpha, 2),
        "rgb" => (png::ColorType::Rgb, 3),
        x => panic!("no case {x}"),
    };
    let (side, turns): (u32, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let mut x = 1u64;
    let mut data = Vec::new();
    for i in 0..side * side * bytes {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        data.push(((i / bytes % side) / 3 + (i / bytes / side) / 2) as u8 ^ (x >> 62) as u8); // a slope with a little noise
    }
    let mut file = Vec::new();
    let mut e = png::Encoder::new(&mut file, side, side);
    e.set_color(color);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(&data).unwrap();
    let warm = work_real(&file, 1);
    let start = Instant::now();
    let h = work_real(&file, turns);
    println!("{:016x} {}", h ^ warm.rotate_left(1), start.elapsed().as_nanos());
}
