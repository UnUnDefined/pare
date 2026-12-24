// image-webp from the outside.
//
//     webp bench <crate>     decodes the five photos of the crate, several times. Nanoseconds of the fastest, and a hash of the pixels
//     webp files <crate>     a hash of the pixels of all frames, or the error, of every WebP file that the crate has for its tests
use std::hint::black_box;
use std::io::Cursor;
use std::path::{Path, PathBuf};

fn fold(h: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(h, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3))
}
const START: u64 = 0xcbf29ce484222325;

fn decode(file: &[u8]) -> Result<(Vec<u8>, u64), image_webp::DecodingError> {
    let mut d = image_webp::WebPDecoder::new(Cursor::new(file))?;
    let mut out = vec![0; d.output_buffer_size().unwrap()];
    if !d.is_animated() {
        d.read_image(&mut out)?;
        return Ok((out, START));
    }
    let mut h = START;
    for _ in 0..d.num_frames() {
        d.read_frame(&mut out)?;
        h = fold(h, &out);
    }
    Ok((out, h))
}

fn files(at: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(at).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            files(&p, out)
        } else if p.extension().is_some_and(|x| x == "webp") {
            out.push(p)
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let root = Path::new(&a[2]).join("tests/images");
    let mut all = vec![];
    files(&if a[1] == "bench" { root.join("gallery1") } else { root.clone() }, &mut all);
    all.sort();
    let data: Vec<Vec<u8>> = all.iter().map(|p| std::fs::read(p).unwrap()).collect();
    if a[1] == "bench" {
        let (mut best, mut hash) = (u128::MAX, START);
        for i in 0..8 {
            let start = std::time::Instant::now();
            let r: Vec<Vec<u8>> = data.iter().map(|d| decode(black_box(d)).unwrap().0).collect();
            best = best.min(start.elapsed().as_nanos());
            if i == 0 {
                hash = r.iter().fold(START, |h, x| fold(h, x));
            }
        }
        println!("{best} {hash}");
        return;
    }
    for (p, d) in all.iter().zip(&data) {
        let name = p.strip_prefix(&root).unwrap().display();
        match decode(d) {
            Ok((x, h)) => println!("{name} {} {}", x.len(), fold(h, &x)),
            Err(e) => println!("{name} error {e}"),
        }
    }
}
