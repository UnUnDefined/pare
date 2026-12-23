// Validation workloads for `runtime_bench.py`. No crate here is a Train crate.
// Every entry point is one function `work_<name>`: what it executes is what is measured. Inputs are files of the
// crates themselves or made by a fixed generator, so every run executes the same instructions.
use std::hint::black_box;
use std::io::{Read, Write};

/// The same numbers on every machine and every run.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn fold(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3))
}

#[inline(never)]
fn work_fst_build(words: &[&str]) -> usize {
    let mut builder = fst::MapBuilder::memory();
    for (i, w) in black_box(words).iter().enumerate() {
        builder.insert(w, i as u64 * 7).unwrap();
    }
    builder.into_inner().unwrap().len()
}

#[inline(never)]
fn work_fst_query(map: &fst::Map<Vec<u8>>, words: &[&str]) -> u64 {
    let mut acc = 0u64;
    for w in black_box(words) {
        acc = acc.wrapping_add(map.get(w).unwrap()) + map.contains_key(&w.as_bytes()[1..]) as u64;
    }
    acc
}

#[inline(never)]
fn work_toml(text: &str) -> usize {
    let mut acc = 0;
    for _ in 0..2 {
        acc += toml::from_str::<toml::Table>(black_box(text)).unwrap().len();
    }
    acc
}

#[inline(never)]
fn work_url_parse(urls: &[&str]) -> usize {
    let mut acc = 0;
    for u in black_box(urls) {
        let u = url::Url::parse(u).unwrap();
        acc += u.path().len() + u.query().map_or(0, str::len) + u.host_str().map_or(0, str::len);
    }
    acc
}

#[inline(never)]
fn work_percent_encoding(text: &[u8]) -> usize {
    let encoded = percent_encoding::percent_encode(black_box(text), percent_encoding::NON_ALPHANUMERIC).to_string();
    let decoded: Vec<u8> = percent_encoding::percent_decode_str(black_box(&encoded)).collect();
    encoded.len() + decoded.len()
}

#[inline(never)]
fn work_serde_json_parse(text: &[u8]) -> usize {
    serde_json::from_slice::<serde_json::Value>(black_box(text)).unwrap().as_array().unwrap().len()
}

#[inline(never)]
fn work_serde_json_write(value: &serde_json::Value) -> usize {
    let mut acc = 0;
    for _ in 0..4 {
        acc += serde_json::to_vec(black_box(value)).unwrap().len();
    }
    acc
}

/// For images wider than 128 pixels the crate starts threads, and only the main one is measured. The blocks of a
/// baseline image follow each other in one stream, so the same photo passes for a narrow one of 8 blocks times 675.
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

#[inline(never)]
fn work_bzip2_compress(data: &mut [u8], out: &mut [u8]) -> usize {
    let mut n = out.len() as u32;
    // SAFETY: both buffers are as long as stated.
    let r = unsafe { libbz2_rs_sys::BZ2_bzBuffToBuffCompress(out.as_mut_ptr().cast(), &mut n, data.as_mut_ptr().cast(), data.len() as u32, 9, 0, 30) };
    assert_eq!(r, 0);
    n as usize
}

#[inline(never)]
fn work_bzip2_decompress(data: &mut [u8], out: &mut [u8]) -> usize {
    let mut n = out.len() as u32;
    // SAFETY: both buffers are as long as stated.
    let r = unsafe { libbz2_rs_sys::BZ2_bzBuffToBuffDecompress(out.as_mut_ptr().cast(), &mut n, data.as_mut_ptr().cast(), data.len() as u32, 0, 0) };
    assert_eq!(r, 0);
    n as usize
}

#[inline(never)]
fn work_ruzstd(file: &[u8], out: &mut [u8]) -> usize {
    ruzstd::decoding::FrameDecoder::new().decode_all(black_box(file), out).unwrap()
}

#[inline(never)]
fn work_xxh64(data: &[u8]) -> u64 {
    let mut acc = 0u64;
    for (i, part) in black_box(data).chunks(1021).enumerate() {
        acc ^= xxhash_rust::xxh64::xxh64(part, i as u64);
        acc ^= xxhash_rust::xxh32::xxh32(part, i as u32) as u64;
    }
    acc
}

/// `black_box` is inline assembly, and a loop with that in it has no contract. So it stays out of the crate's code.
#[inline(never)]
fn call_xxh3(key: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(key)
}

/// Keys of up to 240 bytes, which take the scalar way. Longer ones go to hand-written AVX2 code.
#[inline(never)]
fn work_xxh3_keys(data: &[u8]) -> u64 {
    let mut acc = 0u64;
    for i in 0..6000usize {
        let at = i * 13;
        acc ^= call_xxh3(black_box(&data[at..at + 1 + i % 240]));
    }
    acc
}

#[inline(never)]
fn work_ahash(words: &[&str]) -> u64 {
    let state = ahash::RandomState::with_seeds(1, 2, 3, 4);
    let mut acc = 0u64;
    for (i, w) in black_box(words).iter().enumerate() {
        acc ^= state.hash_one(w);
        acc = acc.wrapping_add(state.hash_one((i as u64, w.len() as u32)));
    }
    acc
}

#[inline(never)]
fn work_bio_seq(dna: &[u8], counts: &mut [u32]) -> usize {
    use bio_seq::prelude::*;
    let seq: Seq<Dna> = Seq::try_from(black_box(dna)).unwrap();
    let back = seq.to_revcomp();
    for kmer in back.kmers::<8>() {
        counts[usize::from(&kmer)] += 1;
    }
    back.len()
}

#[inline(never)]
fn work_seq_io(fastq: &[u8], fasta: &[u8]) -> usize {
    let mut acc = 0;
    let mut reader = seq_io::fastq::Reader::new(black_box(fastq));
    while let Some(r) = reader.next() {
        use seq_io::fastq::Record;
        let r = r.unwrap();
        acc += r.head().len() + r.seq().len() + (r.qual()[0] - 33) as usize;
    }
    let mut reader = seq_io::fasta::Reader::new(black_box(fasta));
    while let Some(r) = reader.next() {
        use seq_io::fasta::Record;
        let r = r.unwrap();
        acc += r.head().len() + r.seq_lines().map(<[u8]>::len).sum::<usize>();
    }
    acc
}

#[inline(never)]
fn work_itoa(numbers: &[u64]) -> usize {
    let (mut buffer, mut acc) = (itoa::Buffer::new(), 0);
    for (i, n) in black_box(numbers).iter().enumerate() {
        let n = n >> (i % 64);
        acc += buffer.format(n).len() + buffer.format(n as i32).len() + buffer.format(n as u16).len();
        if i % 8 == 0 {
            acc += buffer.format(n as u128 * 0x1_0000_0001_0000).len();
        }
    }
    acc
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct Entry {
    id: u32,
    when: u64,
    name: String,
    values: Vec<i32>,
    flags: Option<u16>,
}

fn entries() -> Vec<Entry> {
    let mut n = Numbers(7);
    (0..500)
        .map(|i| Entry {
            id: i,
            when: n.next(),
            name: format!("entry-{}-{}", i % 17, n.next() % 100_000),
            values: (0..n.next() % 40).map(|_| n.next() as i32).collect(),
            flags: (n.next() % 3 != 0).then(|| n.next() as u16),
        })
        .collect()
}

#[inline(never)]
fn work_rkyv(items: &Vec<Entry>) -> u64 {
    let mut acc = 0u64;
    for _ in 0..4 {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(black_box(items)).unwrap();
        let there = rkyv::access::<rkyv::Archived<Vec<Entry>>, rkyv::rancor::Error>(black_box(&bytes)).unwrap();
        for e in there.iter() {
            acc = acc.wrapping_add(e.when.to_native()) + e.values.iter().filter(|v| v.to_native() > 0).count() as u64;
        }
        let back: Vec<Entry> = rkyv::deserialize::<_, rkyv::rancor::Error>(there).unwrap();
        acc += back.iter().map(|e| e.name.len()).sum::<usize>() as u64;
    }
    acc
}

/// Small fixed sizes only: larger products are handed to `matrixmultiply`, which is a Train crate.
#[inline(never)]
fn work_nalgebra(numbers: &[f64]) -> f64 {
    use nalgebra::{Matrix4, SMatrix, SVector, Vector4};
    let mut acc = 0.0;
    for part in black_box(numbers).chunks_exact(48) {
        let (a, v) = (Matrix4::from_column_slice(&part[..16]), Vector4::from_column_slice(&part[16..20]));
        let b = a * a.transpose() + Matrix4::identity();
        acc += (b * v).norm() + b.determinant() + b.try_inverse().unwrap().trace();
        let m = SMatrix::<f64, 6, 6>::from_column_slice(&part[..36]) + SMatrix::<f64, 6, 6>::identity() * 9.0;
        let x = m.lu().solve(&SVector::<f64, 6>::from_column_slice(&part[36..42])).unwrap();
        acc += x.dot(&x);
    }
    acc
}

/// The double precision types, which are plain Rust. `Mat4` and `Vec4` are hand-written SSE2.
#[inline(never)]
fn work_glam(numbers: &[f64]) -> f64 {
    use glam::{DMat4, DQuat, DVec3};
    let (mut acc, mut at) = (0.0, DVec3::ONE);
    for n in black_box(numbers).chunks_exact(8) {
        let turn = DQuat::from_xyzw(n[0], n[1], n[2], 1.5).normalize();
        let m = DMat4::from_scale_rotation_translation(DVec3::new(1.0, 2.0, 0.5), turn, DVec3::new(n[3], n[4], n[5]));
        at = (m * m.transpose()).transform_point3(at).normalize();
        acc += m.inverse().determinant() + turn.mul_vec3(at).dot(DVec3::new(n[6], n[7], 1.0).cross(at));
    }
    acc
}

/// Decompression only: the compressor runs a hash function from a crate that must stay out of both splits.
#[inline(never)]
fn work_libflate_decompress(data: &[u8], out: &mut Vec<u8>) -> usize {
    libflate::deflate::Decoder::new(black_box(data)).read_to_end(out).unwrap()
}

#[inline(never)]
fn work_tinyjson(text: &str) -> usize {
    black_box(text).parse::<tinyjson::JsonValue>().unwrap().stringify().unwrap().len()
}

#[inline(never)]
fn work_urlencoding(text: &str) -> usize {
    let encoded = urlencoding::encode(black_box(text));
    encoded.len() + urlencoding::decode(black_box(&encoded)).unwrap().len()
}

#[inline(never)]
fn work_seahash(data: &[u8]) -> u64 {
    let mut acc = 0u64;
    for part in black_box(data).chunks(1021) {
        acc = acc.wrapping_mul(3) ^ seahash::hash(part);
    }
    acc
}

#[inline(never)]
fn work_unsigned_varint(numbers: &[u64]) -> u64 {
    let (mut bytes, mut buffer, mut acc) = (Vec::with_capacity(numbers.len() * 10), unsigned_varint::encode::u64_buffer(), 0u64);
    for (i, n) in black_box(numbers).iter().enumerate() {
        bytes.extend_from_slice(unsigned_varint::encode::u64(n >> (i % 57), &mut buffer));
    }
    let mut rest = black_box(&bytes[..]);
    while !rest.is_empty() {
        let (n, tail) = unsigned_varint::decode::u64(rest).unwrap();
        acc = acc.wrapping_mul(31).wrapping_add(n);
        rest = tail;
    }
    acc
}

#[inline(never)]
fn work_humantime(numbers: &[u64]) -> u64 {
    use std::time::{Duration, UNIX_EPOCH};
    let mut acc = 0u64;
    for n in black_box(numbers) {
        let text = humantime::format_rfc3339_millis(UNIX_EPOCH + Duration::from_millis(n % 4_000_000_000_000)).to_string();
        acc = acc.wrapping_add(humantime::parse_rfc3339(&text).unwrap().duration_since(UNIX_EPOCH).unwrap().as_secs());
        let text = humantime::format_duration(Duration::from_secs(n % 10_000_000)).to_string();
        acc += humantime::parse_duration(&text).unwrap().as_secs();
    }
    acc
}

#[inline(never)]
fn work_bmp(image: &bmp::Image) -> u64 {
    let mut file = Vec::new();
    black_box(image).to_writer(&mut file).unwrap();
    let back = bmp::from_reader(&mut black_box(&file[..])).unwrap();
    let mut acc = 0u64;
    for (x, y) in back.coordinates() {
        let p = back.get_pixel(x, y);
        acc = acc.wrapping_mul(31).wrapping_add(p.r as u64 + p.g as u64 * 3 + p.b as u64 * 5);
    }
    acc
}

#[inline(never)]
fn work_wildmatch(words: &[&str]) -> usize {
    let patterns = ["*ing", "un*", "*a?e*", "??????", "*o*o*"].map(wildmatch::WildMatch::new);
    let mut acc = 0;
    for w in black_box(words) {
        acc += patterns.iter().filter(|p| p.matches(w)).count();
    }
    acc
}

/// `HashMap` asks for a random seed here, and its probing would then differ a little from run to run.
#[unsafe(no_mangle)]
extern "C" fn getrandom(buffer: *mut u8, length: usize, _flags: u32) -> isize {
    // SAFETY: the caller hands over `length` writable bytes, as for the function of the C library.
    unsafe { std::ptr::write_bytes(buffer, 0x5a, length) };
    length as isize
}

fn main() {
    let arg = std::env::args().nth(1).expect("workload name");
    let data = std::path::PathBuf::from(std::env::args().nth(2).expect("directory with the exported crates"));
    let read = |file: &str| std::fs::read(data.join(file)).unwrap();
    let text = |file: &str| String::from_utf8(read(file)).unwrap();
    let numbers = |n: usize| (0..n).scan(Numbers(1), |r, _| Some(r.next())).collect::<Vec<u64>>();
    let bytes = |n: usize| numbers(n / 8).into_iter().flat_map(u64::to_le_bytes).collect::<Vec<u8>>();
    let small = |n: usize| numbers(n).into_iter().map(|x| (x % 2000) as f64 / 1000.0 - 1.0).collect::<Vec<f64>>();
    // The clock runs around the workload only, and what it says goes to stderr.
    macro_rules! timed {
        ($work:expr) => {{
            let start = std::time::Instant::now();
            let result = $work;
            eprintln!("{}", start.elapsed().as_nanos());
            result
        }};
    }
    let words = text("fst/data/words-10000");
    let words: Vec<&str> = words.lines().collect();
    let json = "rust-url/url/tests/urltestdata.json";

    let res: u64 = match arg.as_str() {
        "fst_build" => timed!(work_fst_build(&words[..5000])) as u64,
        "fst_query" => { let m = fst::Map::from_iter(words.iter().zip(0..)).unwrap(); timed!(work_fst_query(&m, &words)) }
        "toml" => { let d = text("toml/crates/benchmarks/src/Cargo.web-sys.toml"); timed!(work_toml(&d)) as u64 }
        "url_parse" => { let d = text("fst/data/wiki-urls-10000"); let d: Vec<&str> = d.lines().take(3000).collect(); timed!(work_url_parse(&d)) as u64 }
        "percent_encoding" => { let d = read("libbzip2-rs/tests/input/quick/sample1.ref"); timed!(work_percent_encoding(&d)) as u64 }
        "serde_json_parse" => { let d = read(json); timed!(work_serde_json_parse(&d)) as u64 }
        "serde_json_write" => { let d = serde_json::from_slice(&read(json)).unwrap(); timed!(work_serde_json_write(&d)) as u64 }
        "jpeg_decoder" => { let d = narrow(read("jpeg-decoder/tests/reftest/images/mjpeg.jpg")); fold(&timed!(work_jpeg_decoder(&d))) }
        "bzip2_compress" => { let (mut d, mut o) = (read("libbzip2-rs/tests/input/quick/sample1.ref"), vec![0; 200_000]); let n = timed!(work_bzip2_compress(&mut d, &mut o)); fold(&o[..n]) }
        "bzip2_decompress" => { let (mut d, mut o) = (read("libbzip2-rs/tests/input/quick/sample1.bz2"), vec![0; 200_000]); let n = timed!(work_bzip2_decompress(&mut d, &mut o)); fold(&o[..n]) }
        "ruzstd" => { let (d, mut o) = (read("ruzstd/ruzstd/decodecorpus_files/z000028.zst"), vec![0; 1 << 20]); let n = timed!(work_ruzstd(&d, &mut o)); fold(&o[..n]) }
        "xxh64" => { let d = bytes(262144); timed!(work_xxh64(&d)) }
        "xxh3_keys" => { let d = bytes(80000); timed!(work_xxh3_keys(&d)) }
        "ahash" => timed!(work_ahash(&words)),
        "bio_seq" => {
            let d: Vec<u8> = bytes(24000).iter().map(|b| b"ACGT"[(b & 3) as usize]).collect();
            let mut counts = vec![0; 65536];
            let n = timed!(work_bio_seq(&d, &mut counts));
            counts.iter().fold(n as u64, |h, c| h.wrapping_mul(31).wrapping_add(*c as u64))
        }
        "seq_io" => {
            let (mut fq, mut fa, mut n) = (String::new(), String::new(), Numbers(5));
            for i in 0..3000 {
                let line = |n: &mut Numbers, from: &[u8]| (0..100).map(|_| from[(n.next() % from.len() as u64) as usize] as char).collect::<String>();
                let (s, q) = (line(&mut n, b"ACGT"), line(&mut n, b"!#+5:<?ABCDEFGHI"));
                fq += &format!("@read{i} lane={}\n{s}\n+\n{q}\n", i % 8);
                fa += &format!(">contig{i} len=200\n{s}\n{s}\n");
            }
            timed!(work_seq_io(fq.as_bytes(), fa.as_bytes())) as u64
        }
        "itoa" => { let d = numbers(40000); timed!(work_itoa(&d)) as u64 }
        "rkyv" => { let d = entries(); timed!(work_rkyv(&d)) }
        "nalgebra" => { let d = small(48 * 400); timed!(work_nalgebra(&d)).to_bits() }
        "glam" => { let d = small(8 * 4000); timed!(work_glam(&d)).to_bits() }
        "libflate_decompress" => { let d = deflated(&read("libbzip2-rs/tests/input/quick/sample1.ref")); let mut o = Vec::new(); timed!(work_libflate_decompress(&d, &mut o)); fold(&o) }
        "tinyjson" => { let d = text(json); timed!(work_tinyjson(&d)) as u64 }
        "urlencoding" => { let d = text("libbzip2-rs/tests/compress-sample1-log.txt"); timed!(work_urlencoding(&d)) as u64 }
        "seahash" => { let d = bytes(262144); timed!(work_seahash(&d)) }
        "unsigned_varint" => { let d = numbers(40000); timed!(work_unsigned_varint(&d)) }
        "humantime" => { let d = numbers(4000); timed!(work_humantime(&d)) }
        "bmp" => {
            let (mut n, mut d) = (Numbers(9), bmp::Image::new(256, 192));
            for (x, y) in d.coordinates() {
                d.set_pixel(x, y, bmp::Pixel::new(x as u8, y as u8, n.next() as u8));
            }
            timed!(work_bmp(&d))
        }
        "wildmatch" => timed!(work_wildmatch(&words)) as u64,
        other => panic!("unknown workload: {other}"),
    };
    println!("{arg} {res}");
}

fn deflated(data: &[u8]) -> Vec<u8> {
    let mut encoder = libflate::deflate::Encoder::new(Vec::new());
    encoder.write_all(data).unwrap();
    encoder.finish().into_result().unwrap()
}
