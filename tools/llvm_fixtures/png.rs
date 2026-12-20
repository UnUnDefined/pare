use png::{BitDepth, ColorType, Decoder, Encoder, Filter};
use std::{fs, hint::black_box, io::Cursor, time::Instant};

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap();
    for file in args {
        let input = fs::read(&file).unwrap();
        let mut reader = Decoder::new(Cursor::new(&input)).read_info().unwrap();
        let mut buf = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        let bytes = info.buffer_size();
        if mode == "sub" {
            assert_eq!(info.color_type, ColorType::Rgb);
            assert_eq!(info.bit_depth, BitDepth::Eight);
            for (name, ty) in [("rgb", ColorType::Rgb), ("rgba", ColorType::Rgba)] {
                let mut enc = Encoder::new(
                    fs::File::create(format!("sub-{name}.png")).unwrap(),
                    info.width,
                    info.height,
                );
                enc.set_color(ty);
                enc.set_compression(png::Compression::Balanced);
                enc.set_filter(Filter::Sub);
                let mut writer = enc.write_header().unwrap();
                if ty == ColorType::Rgba {
                    let rgba: Vec<_> = buf
                        .chunks_exact(3)
                        .flat_map(|p| [p[0], p[1], p[2], 255])
                        .collect();
                    writer.write_image_data(&rgba).unwrap();
                } else {
                    writer.write_image_data(&buf).unwrap();
                }
                writer.finish().unwrap();
            }
        } else if mode == "check" {
            use std::io::Write;
            std::io::stdout().write_all(&buf[..bytes]).unwrap();
        } else {
            let iters = (12_000_000 / bytes).clamp(1, 500);
            let start = Instant::now();
            for _ in 0..iters {
                let mut dec = Decoder::new(Cursor::new(black_box(input.as_slice())))
                    .read_info()
                    .unwrap();
                black_box(dec.next_frame(black_box(&mut buf)).unwrap());
                black_box(&buf);
            }
            println!(
                "{} {}",
                std::path::Path::new(&file)
                    .file_name()
                    .unwrap()
                    .to_str()
                    .unwrap(),
                start.elapsed().as_nanos() / iters as u128
            );
        }
    }
}
