//! Everyday work on megabytes of data, each done by one ordinary crate.
//!
//!     showcase gen SOURCES INPUTS         write the inputs
//!     showcase run NAME INPUTS REPEATS    do the work so many times
//!
//! `run` writes what was computed to stdout, all of it, so that somebody else can hash it. On stderr there is one line per repetition:
//! nanoseconds on the clock, and nanoseconds of processor time of all threads. Reading the input and writing the output are not in it.
//! With 0 repetitions everything happens but the work.
mod crc;
mod gen;

use num_bigint::BigUint;
use std::hint::black_box;
use std::path::Path;

#[inline(never)]
fn work_hex(data: &[u8]) -> (String, Vec<u8>) {
    let text = hex::encode(data);
    let back = hex::decode(&text).unwrap();
    (text, back)
}

#[inline(never)]
fn work_json_write(page: &serde_json::Value) -> Vec<u8> {
    serde_json::to_vec(page).unwrap()
}

#[inline(never)]
fn work_json_parse(text: &[u8]) -> serde_json::Value {
    serde_json::from_slice(text).unwrap()
}

#[inline(never)]
fn work_markdown(docs: &[&str]) -> String {
    let mut html = String::new();
    for d in docs {
        pulldown_cmark::html::push_html(&mut html, pulldown_cmark::Parser::new_ext(d, pulldown_cmark::Options::all()));
    }
    html
}

#[inline(never)]
fn work_toml(docs: &[&str]) -> Vec<toml::Table> {
    docs.iter().map(|d| toml::from_str(d).unwrap()).collect()
}

/// The head of each request becomes an `http::Request`. The crate checks and stores the parts, finding the lines is up to us.
#[inline(never)]
fn work_http(mut raw: &[u8]) -> Vec<http::Request<()>> {
    let mut out = Vec::new();
    while !raw.is_empty() {
        let mut line = || {
            let end = raw.iter().position(|&b| b == b'\n').unwrap();
            let (this, rest) = raw.split_at(end + 1);
            raw = rest;
            &this[..end - 1]
        };
        let mut first = line().split(|&b| b == b' ');
        let mut request = http::Request::builder().method(first.next().unwrap()).uri(first.next().unwrap());
        loop {
            let header = line();
            if header.is_empty() {
                break;
            }
            let colon = header.iter().position(|&b| b == b':').unwrap();
            request = request.header(&header[..colon], &header[colon + 2..]);
        }
        out.push(request.body(()).unwrap());
    }
    out
}

#[inline(never)]
fn work_inflate(file: &[u8]) -> Vec<u8> {
    yazi::decompress(file, yazi::Format::Zlib).unwrap().0
}

fn product(from: u64, to: u64) -> BigUint {
    if to - from <= 8 {
        return (from..to).map(BigUint::from).product();
    }
    let middle = (from + to) / 2;
    product(from, middle) * product(middle, to)
}

/// F(n) and F(n + 1)
fn fibonacci(n: u64) -> (BigUint, BigUint) {
    if n == 0 {
        return (BigUint::ZERO, BigUint::from(1u32));
    }
    let (a, b) = fibonacci(n / 2);
    let even = &a * ((&b << 1u32) - &a);
    let odd = &a * &a + &b * &b;
    if n % 2 == 0 { (even, odd) } else { let next = &even + &odd; (odd, next) }
}

type Matrix = [[BigUint; 3]; 3];

fn times(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| &a[i][k] * &b[k][j]).sum()))
}

fn power(m: &Matrix, n: u32) -> Matrix {
    if n == 1 {
        return m.clone();
    }
    let half = power(m, n / 2);
    let square = times(&half, &half);
    if n % 2 == 0 { square } else { times(&square, m) }
}

/// 100,000! and the 2,000,000th Fibonacci number and the 60,000th power of a matrix. None of them is ever printed in decimal.
#[inline(never)]
fn work_bigint((n, f, p): (u64, u64, u32)) -> Vec<BigUint> {
    let m: Matrix = [[2u32, 3, 5], [7, 11, 13], [17, 19, 23]].map(|r| r.map(BigUint::from));
    let mut out = vec![product(1, n + 1), fibonacci(f).0];
    out.extend(power(&m, p).into_iter().flatten());
    out
}

/// Fermat's test: 3^(m - 1) mod m is 1 if m is prime. For Mersenne numbers m = 2^p - 1, with one result for each p.
#[inline(never)]
fn work_fermat(exponents: &[u32]) -> Vec<BigUint> {
    exponents.iter().map(|&p| { let m = (BigUint::from(1u32) << p) - 1u32; BigUint::from(3u32).modpow(&(&m - 1u32), &m) }).collect()
}

fn numbers(them: Vec<BigUint>) -> Vec<u8> {
    them.iter().flat_map(|i| { let b = i.to_bytes_le(); [(b.len() as u64).to_le_bytes().to_vec(), b].concat() }).collect()
}

#[inline(never)]
fn work_jpeg(photos: &[Vec<u8>]) -> Vec<Vec<u8>> {
    photos.iter().map(|p| jpeg_decoder::Decoder::new(&p[..]).decode().unwrap()).collect()
}

/// Nanoseconds on one of the clocks of Linux.
fn clock(id: i32) -> u64 {
    extern "C" {
        fn clock_gettime(clock: i32, time: *mut [i64; 2]) -> i32;
    }
    let mut t = [0; 2];
    // SAFETY: `struct timespec` is two 64-bit numbers on x86-64 Linux.
    assert_eq!(unsafe { clock_gettime(id, &mut t) }, 0);
    t[0] as u64 * 1_000_000_000 + t[1] as u64
}

/// The clock that nobody corrects while it runs. `Instant` uses the other one, and under WSL2 that was up to 5% slow.
const RAW: i32 = 4;
/// Processor time of all threads of this process.
const PROCESSOR: i32 = 2;

/// Does the work, reports the times, and turns the last result into bytes.
fn repeat<T>(times: usize, mut work: impl FnMut() -> T, show: impl FnOnce(T) -> Vec<u8>) -> Vec<u8> {
    let mut last = None;
    for _ in 0..times {
        drop(last.take());
        let (cpu, start) = (clock(PROCESSOR), clock(RAW));
        let result = black_box(work());
        let (end, cpu_end) = (clock(RAW), clock(PROCESSOR));
        eprintln!("{} {}", end - start, cpu_end - cpu);
        last = Some(result);
    }
    last.map_or(Vec::new(), show)
}

fn run(name: &str, inputs: &Path, n: usize) -> Vec<u8> {
    let read = |file: &str| std::fs::read(inputs.join(file)).unwrap();
    let text = |file: &str| String::from_utf8(read(file)).unwrap();
    match name {
        "hex_codec" => { let d = &read("payload")[..16 << 20]; repeat(n, || work_hex(black_box(d)), |(text, back)| [text.into_bytes(), back].concat()) }
        "adler32" => { let d = read("payload"); repeat(n, || adler2::adler32_slice(black_box(&d)), |x| format!("{x:08x}").into_bytes()) }
        "crc32" => { let d = &read("payload")[..16 << 20]; repeat(n, || crc::crc32(black_box(d)), |x| format!("{x:08x}").into_bytes()) }
        "crc32c" => { let d = &read("payload")[..16 << 20]; repeat(n, || crc::crc32c(black_box(d)), |x| format!("{x:08x}").into_bytes()) }
        "crc64" => { let d = &read("payload")[..16 << 20]; repeat(n, || crc::crc64(black_box(d)), |x| format!("{x:016x}").into_bytes()) }
        "json_write" => { let d = work_json_parse(&read("logs")); repeat(n, || work_json_write(black_box(&d)), |x| x) }
        "json_parse" => { let d = read("logs"); repeat(n, || work_json_parse(black_box(&d)), |x| serde_json::to_vec_pretty(&x).unwrap()) }
        "markdown" => { let d = text("docs"); let d: Vec<&str> = d.split('\0').collect(); repeat(n, || work_markdown(black_box(&d)), String::into_bytes) }
        "toml" => { let d = text("manifests"); let d: Vec<&str> = d.split('\0').collect(); repeat(n, || work_toml(black_box(&d)), |x| x.iter().map(|t| toml::to_string(t).unwrap()).collect::<Vec<_>>().join("\0").into_bytes()) }
        "http" => { let d = read("requests"); repeat(n, || work_http(black_box(&d)), |x| x.iter().map(|r| format!("{} {} {:?}\n", r.method(), r.uri(), r.headers())).collect::<String>().into_bytes()) }
        "inflate" => { let d = read("archive.zlib"); repeat(n, || work_inflate(black_box(&d)), |x| x) }
        "bigint" => repeat(n, || work_bigint(black_box((100_000, 2_000_000, 60_000))), numbers),
        "fermat" => repeat(n, || work_fermat(black_box(&[4219, 4253, 4423])), numbers),
        "jpeg" => { let d = [read("photo.jpg"), read("camera.jpg")]; repeat(n, || work_jpeg(black_box(&d)), |x| x.concat()) }
        _ => panic!("no workload {name}"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["gen", src, out] => gen::all(Path::new(src), Path::new(out)),
        ["run", name, inputs, n] => {
            let out = run(name, Path::new(inputs), n.parse().expect("a number of repetitions"));
            std::io::Write::write_all(&mut std::io::stdout().lock(), &out).unwrap();
        }
        _ => panic!("showcase gen SOURCES INPUTS | showcase run NAME INPUTS REPEATS"),
    }
}
