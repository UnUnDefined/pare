// jpeg-decoder from the outside.
//
//     jpeg bench <crate>     the workload `jpeg_decoder` of tools/pare_bench/val.rs, several times. Nanoseconds of the fastest, and the hash
//     jpeg files <crate>     a hash of the pixels, or the error, of every JPEG file that the crate has for its tests
use std::hint::black_box;
use std::path::{Path, PathBuf};

fn fold(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3))
}

/// As in val.rs: the crate decodes wide images with threads, so the photo is relabelled as a narrow one.
fn narrow(mut file: Vec<u8>) -> Vec<u8> {
    let size = file.windows(2).position(|w| w == [0xff, 0xc0]).unwrap() + 5;
    assert_eq!(file[size..size + 4], [2, 208, 3, 192], "720 lines of 960 pixels");
    file[size..size + 2].copy_from_slice(&5400u16.to_be_bytes());
    file[size + 2..size + 4].copy_from_slice(&128u16.to_be_bytes());
    file
}

#[inline(never)]
fn work_jpeg_decoder(file: &[u8]) -> Vec<u8> {
    jpeg_decoder::Decoder::new(black_box(file)).decode().unwrap()
}

fn files(at: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(at).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            files(&p, out)
        } else if p.extension().is_some_and(|x| x == "jpg" || x == "jpeg") {
            out.push(p)
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let root = Path::new(&a[2]);
    if a[1] == "bench" {
        let d = narrow(std::fs::read(root.join("tests/reftest/images/mjpeg.jpg")).unwrap());
        let (mut best, mut hash) = (u128::MAX, 0);
        for i in 0..12 {
            let start = std::time::Instant::now();
            let r = work_jpeg_decoder(&d);
            best = best.min(start.elapsed().as_nanos());
            if i == 0 {
                hash = fold(&r);
            }
        }
        println!("{best} {hash}");
        return;
    }
    let mut all = vec![];
    files(root, &mut all);
    all.sort();
    for p in all {
        let d = std::fs::read(&p).unwrap();
        let mut j = jpeg_decoder::Decoder::new(&d[..]);
        let name = p.strip_prefix(root).unwrap().display();
        match j.decode() {
            Ok(x) => println!("{name} {} {}", x.len(), fold(&x)),
            Err(e) => println!("{name} error {e}"),
        }
    }
}
