//! DWA compression collects samples with extend_from_slice, two or four bytes at a time. Built as an example inside an exported exrs.
//! `micro_real time CASE SIDE TURNS` prints a checksum and nanoseconds.
use exr::prelude::*;
use std::{hint::black_box, io::Cursor, time::Instant};

fn write(side: usize) -> Vec<u8> {
    let pixels = SpecificChannels::rgba(|p: Vec2<usize>| {
        let (x, y) = (p.x() as f32 / 97.0, p.y() as f32 / 61.0);
        (f16::from_f32(x.sin().abs()), f16::from_f32(y.cos().abs()), f16::from_f32((x * y).sin().abs()), f16::from_f32(1.0))
    });
    let how = Encoding { compression: Compression::DWAA(None), blocks: Blocks::ScanLines, line_order: LineOrder::Increasing };
    let mut file = Cursor::new(Vec::new());
    Image::from_encoded_channels((side, side), how, pixels).write().non_parallel().to_buffered(&mut file).unwrap();
    file.into_inner()
}

fn mix(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(0x9e3779b97f4a7c15).rotate_left(29)
}

#[inline(never)]
fn work_real(case: &str, side: usize, file: &[u8], turns: usize) -> u64 {
    let mut h = 0u64;
    for _ in 0..turns {
        if case == "encode" {
            h = write(black_box(side)).iter().fold(h, |h, &x| mix(h, x as u64));
            continue;
        }
        let image = read().no_deep_data().largest_resolution_level().all_channels().first_valid_layer().all_attributes().non_parallel().from_buffered(Cursor::new(black_box(file))).unwrap();
        for c in &image.layer_data.channel_data.list {
            match &c.sample_data {
                FlatSamples::F16(v) => h = v.iter().step_by(61).fold(h, |h, x| mix(h, x.to_bits() as u64)),
                _ => panic!("other samples than were written"),
            }
        }
    }
    h
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (side, turns): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let file = write(side);
    let warm = work_real(&a[2], side, &file, 1);
    let start = Instant::now();
    let h = work_real(&a[2], side, &file, turns);
    println!("{:016x} {}", h ^ warm.rotate_left(1), start.elapsed().as_nanos());
}
