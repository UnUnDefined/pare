// Train workloads for `runtime_bench.py`. The first twelve are those of `tools/pare_contract/workloads.rs`. Only
// `adler2` differs: it adds up its results, because the exclusive or of forty equal ones is zero.
// Every entry point is one function `work_<name>`: what it executes is what is measured. Inputs are files of the
// crates themselves or made by a fixed generator, so every run executes the same instructions.
use std::hash::Hasher;
use std::hint::black_box;
use std::str::FromStr;

#[inline(never)]
fn call_adler2(data: &[u8]) -> u32 {
    adler2::adler32_slice(data)
}

#[inline(never)]
fn work_adler2(data: &[u8]) -> u32 {
    let mut s = 0u32;
    for _ in 0..40 {
        s = s.wrapping_add(call_adler2(black_box(data)));
    }
    s
}

#[inline(never)]
fn call_siphash13(k0: u64, k1: u64, data: &[u8]) -> u64 {
    let mut h = siphasher::sip::SipHasher13::new_with_keys(k0, k1);
    h.write(data);
    h.finish()
}

#[inline(never)]
fn call_siphash24(k0: u64, k1: u64, data: &[u8]) -> u64 {
    let mut h = siphasher::sip::SipHasher24::new_with_keys(k0, k1);
    h.write(data);
    h.finish()
}

#[inline(never)]
fn work_siphasher(data: &[u8]) -> u64 {
    let mut acc = 0u64;
    for i in 0..8000usize {
        let off = (i * 17) % (data.len() - 48);
        acc ^= call_siphash13(i as u64, 0x123456789abcdef0, black_box(&data[off..off + 37]));
    }
    for i in 0..200usize {
        let off = (i * 64) % (data.len() - 4096);
        acc ^= call_siphash24(i as u64, 0xfedcba9876543210, black_box(&data[off..off + 4096]));
    }
    acc
}

#[inline(never)]
fn call_uuid_parse(s: &str) -> uuid::Uuid {
    uuid::Uuid::parse_str(s).unwrap()
}

#[inline(never)]
fn call_uuid_encode<'a>(u: &uuid::Uuid, buf: &'a mut [u8; 36]) -> &'a str {
    u.hyphenated().encode_lower(buf)
}

#[inline(never)]
fn work_uuid() -> usize {
    let samples = [
        "550e8400-e29b-41d4-a716-446655440000",
        "6ba7b810-9dad-11d1-80b4-00c04fd430c8",
        "f47ac10b-58cc-4372-a567-0e02b2c3d479",
        "0192b3c4-d5e6-7f89-ab01-23456789cdef",
    ];
    let mut buf = [0u8; 36];
    let mut acc = 0usize;
    for i in 0..8000usize {
        let s = black_box(samples[i & 3]);
        let u = call_uuid_parse(s);
        let out = call_uuid_encode(&u, &mut buf);
        acc = acc.wrapping_add(out.as_bytes()[i % 36] as usize);
    }
    acc
}

#[inline(never)]
fn call_http_one(uri: &str, name: &[u8], val: &[u8]) -> usize {
    let u = http::Uri::from_str(uri).unwrap();
    let n = http::header::HeaderName::from_bytes(name).unwrap();
    let v = http::header::HeaderValue::from_bytes(val).unwrap();
    u.path().len() + n.as_str().len() + v.len()
}

#[inline(never)]
fn work_http() -> usize {
    let uris = [
        "https://api.example.com:8443/v2/users/12345/profile?expand=roles,teams&lang=en-US",
        "http://cdn.assets.internal/static/2026/12/bundle.min.js?v=987654321",
        "/api/v1/search?q=rust+compiler+verification&page=3&sort=relevance",
    ];
    let hdr_names: [&[u8]; 4] = [
        b"X-Forwarded-For",
        b"Content-Type",
        b"Accept-Encoding",
        b"X-Custom-Request-Trace-Identifier",
    ];
    let hdr_vals: [&[u8]; 4] = [
        b"application/json; charset=utf-8",
        b"gzip, deflate, br, zstd",
        b"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
        b"max-age=31536000; includeSubDomains; preload",
    ];
    let mut acc = 0usize;
    for i in 0..4000usize {
        acc = acc.wrapping_add(call_http_one(
            black_box(uris[i % uris.len()]),
            black_box(hdr_names[i & 3]),
            black_box(hdr_vals[i & 3]),
        ));
    }
    acc
}

#[inline(never)]
fn call_semver(s: &str) -> u64 {
    let v = semver::Version::parse(s).unwrap();
    v.major + v.minor + v.patch
}

#[inline(never)]
fn work_semver() -> u64 {
    let vers = [
        "1.2.3",
        "0.14.2-alpha.1+build.20261221",
        "23.1.0-nightly.20260815+d453bdd8",
        "10.200.3000-rc.42",
    ];
    let mut acc = 0u64;
    for i in 0..8000usize {
        acc = acc.wrapping_add(call_semver(black_box(vers[i & 3])));
    }
    acc
}

#[inline(never)]
fn work_roxmltree(xml: &str) -> usize {
    let mut acc = 0usize;
    for _ in 0..6 {
        let options = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
        let doc = roxmltree::Document::parse_with_options(black_box(xml), options).unwrap();
        acc += doc.descendants().count();
    }
    acc
}

#[inline(never)]
fn work_pulldown_cmark(md: &str) -> usize {
    let mut acc = 0usize;
    for _ in 0..6 {
        let parser = pulldown_cmark::Parser::new(black_box(md));
        let mut out = String::with_capacity(md.len() * 2);
        pulldown_cmark::html::push_html(&mut out, parser);
        acc += out.len();
    }
    acc
}

#[inline(never)]
fn work_qoi_decode(encoded: &[u8]) -> usize {
    let mut acc = 0usize;
    for _ in 0..2 {
        let (_hdr, px) = qoi::decode_to_vec(black_box(encoded)).unwrap();
        acc += px.len();
    }
    acc
}

#[inline(never)]
fn work_qoi_encode(pixels: &[u8], w: u32, h: u32) -> usize {
    let mut acc = 0usize;
    for _ in 0..2 {
        let enc = qoi::encode_to_vec(black_box(pixels), w, h).unwrap();
        acc += enc.len();
    }
    acc
}

#[inline(never)]
fn work_yazi_compress(data: &[u8]) -> usize {
    let out = yazi::compress(black_box(data), yazi::Format::Zlib, yazi::CompressionLevel::Default).unwrap();
    out.len()
}

#[inline(never)]
fn work_yazi_decompress(comp: &[u8]) -> usize {
    let mut acc = 0usize;
    for _ in 0..8 {
        let (out, _chk) = yazi::decompress(black_box(comp), yazi::Format::Zlib).unwrap();
        acc += out.len();
    }
    acc
}

#[inline(never)]
fn work_image_gif(data: &[u8]) -> usize {
    let mut acc = 0usize;
    for _ in 0..2 {
        let mut dec = gif::Decoder::new(black_box(data)).unwrap();
        while let Some(frame) = dec.read_next_frame().unwrap() {
            acc += frame.buffer.len();
        }
    }
    acc
}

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
fn work_lz4_compress(text: &[u8], json: &[u8]) -> usize {
    lz4_flex::block::compress(black_box(text)).len() + lz4_flex::block::compress(black_box(json)).len()
}

#[inline(never)]
fn work_lz4_decompress(packed: &[u8]) -> usize {
    let mut acc = 0;
    for _ in 0..8 {
        acc += lz4_flex::block::decompress_size_prepended(black_box(packed)).unwrap().len();
    }
    acc
}

#[inline(never)]
fn work_csv_core(data: &[u8]) -> usize {
    let mut data = black_box(data); // not in the loop: it is inline assembly, and that has no contract
    let (mut reader, mut field, mut acc) = (csv_core::Reader::new(), [0u8; 1024], 0usize);
    loop {
        let (result, read, wrote) = reader.read_field(data, &mut field);
        data = &data[read..];
        match result {
            csv_core::ReadFieldResult::InputEmpty => {}
            csv_core::ReadFieldResult::OutputFull => panic!("field too long"),
            csv_core::ReadFieldResult::Field { record_end } => acc += wrote + 1 + record_end as usize,
            csv_core::ReadFieldResult::End => return acc,
        }
    }
}

#[inline(never)]
fn work_xml_rs(text: &[u8]) -> usize {
    let mut acc = 0;
    for event in xml::reader::EventReader::new(black_box(text)) {
        acc += match event.unwrap() {
            xml::reader::XmlEvent::StartElement { name, attributes, .. } => name.local_name.len() + attributes.len(),
            xml::reader::XmlEvent::Characters(s) => s.len(),
            _ => 1,
        };
    }
    acc
}

#[inline(never)]
fn work_json_rust(lines: &str) -> usize {
    let mut acc = 0;
    for line in black_box(lines).lines() {
        acc += json::parse(line).unwrap().dump().len();
    }
    acc
}

#[inline(never)]
fn work_hex(data: &[u8], text: &mut [u8], back: &mut [u8]) -> u64 {
    for _ in 0..4 {
        hex::encode_to_slice(black_box(data), text).unwrap();
        hex::decode_to_slice(black_box(&*text), back).unwrap();
    }
    text[1] as u64 + back[1] as u64
}

#[inline(never)]
fn work_base32(data: &[u8], text: &mut [u8], back: &mut [u8]) -> usize {
    let mut acc = 0;
    for _ in 0..4 {
        let n = base32::RFC4648.encode_buf(black_box(data), text).unwrap().len();
        acc += n + base32::RFC4648.decode_buf(std::str::from_utf8(&text[..n]).unwrap(), back).unwrap().len();
    }
    acc
}

#[inline(never)]
fn work_sha1(data: &[u8]) -> u64 {
    let mut acc = 0;
    for part in black_box(data).chunks(5000) {
        acc ^= u64::from_le_bytes(sha1_smol::Sha1::from(part).digest().bytes()[..8].try_into().unwrap());
    }
    acc
}

#[inline(never)]
fn work_murmur3(data: &[u8]) -> u64 {
    let mut acc = 0u64;
    for (i, part) in black_box(data).chunks(1021).enumerate() {
        acc ^= murmur3::murmur3_32_of_slice(part, i as u32) as u64;
        acc ^= murmur3::murmur3_x64_128_of_slice(part, i as u32) as u64;
        acc ^= murmur3::murmur3_x86_128_of_slice(part, i as u32) as u64;
    }
    acc
}

#[inline(never)]
fn work_num_bigint(a: &[u8], b: &[u8]) -> u64 {
    let (a, b) = (num_bigint::BigUint::from_bytes_le(black_box(a)), num_bigint::BigUint::from_bytes_le(black_box(b)));
    let product = &a * &b;
    let (q, r) = (&product / (&a >> 700u32), &product % &b);
    let text = (&q + &r).to_string();
    let back: num_bigint::BigUint = text.parse().unwrap();
    let power = (&a >> 3500u32).modpow(&num_bigint::BigUint::from(65537u32), &(&b >> 3400u32));
    text.len() as u64 + back.bits() + power.bits()
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Reading {
    id: u32,
    when: u64,
    name: String,
    values: Vec<i32>,
    flags: Option<u16>,
    ok: bool,
}

fn readings() -> Vec<Reading> {
    let mut n = Numbers(7);
    (0..200)
        .map(|i| Reading {
            id: i,
            when: 1_700_000_000 + n.next() % 100_000_000,
            name: format!("sensor-{}-{}", i % 17, n.next() % 1000),
            values: (0..n.next() % 40).map(|_| (n.next() >> (32 + n.next() % 28)) as i32 - 100).collect(),
            flags: (n.next() % 3 != 0).then(|| n.next() as u16),
            ok: n.next() % 2 == 0,
        })
        .collect()
}

#[inline(never)]
fn work_postcard(items: &[Reading], buffer: &mut [u8]) -> usize {
    let mut acc = 0;
    for _ in 0..10 {
        let bytes = postcard::to_slice(black_box(items), buffer).unwrap();
        let back: Vec<Reading> = postcard::from_bytes(black_box(&*bytes)).unwrap();
        acc += bytes.len() + back.iter().map(|r| r.values.len() + r.name.len()).sum::<usize>();
    }
    acc
}

#[inline(never)]
fn work_hound(samples: &[i32]) -> u64 {
    let mut acc = 0u64;
    for bits in [16, 24] {
        let spec = hound::WavSpec { channels: 2, sample_rate: 44100, bits_per_sample: bits, sample_format: hound::SampleFormat::Int };
        let mut file = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut file, spec).unwrap();
        for s in black_box(samples) {
            writer.write_sample(*s).unwrap();
        }
        writer.finalize().unwrap();
        let mut reader = hound::WavReader::new(&file.get_ref()[..]).unwrap();
        for s in reader.samples::<i32>() {
            acc = acc.wrapping_mul(31).wrapping_add(s.unwrap() as u64);
        }
    }
    acc
}

#[inline(never)]
fn work_claxon(file: &[u8]) -> u64 {
    let mut acc = 0u64;
    for _ in 0..4 {
        let mut reader = claxon::FlacReader::new(black_box(file)).unwrap();
        for s in reader.samples() {
            acc = acc.wrapping_mul(31).wrapping_add(s.unwrap() as u64);
        }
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
    let huge_xml = || read("roxmltree/benches/huge.xml");
    let qoi_bytes = || read("qoi/assets/wikipedia_008.qoi");
    let bytes = |n: usize| (0..n / 8).scan(Numbers(1), |r, _| Some(r.next().to_le_bytes())).flatten().collect::<Vec<u8>>();
    // The clock runs around the workload only, and what it says goes to stderr.
    macro_rules! timed {
        ($work:expr) => {{
            let start = std::time::Instant::now();
            let result = $work;
            eprintln!("{}", start.elapsed().as_nanos());
            result as u64
        }};
    }

    let res: u64 = match arg.as_str() {
        "adler2" => { let d = huge_xml(); timed!(work_adler2(&d[..65536])) }
        "siphasher" => { let d = huge_xml(); timed!(work_siphasher(&d[..65536])) }
        "uuid" => timed!(work_uuid()),
        "http" => timed!(work_http()),
        "semver" => timed!(work_semver()),
        "roxmltree" => { let d = String::from_utf8(read("roxmltree/benches/attributes.xml")).unwrap(); timed!(work_roxmltree(&d)) }
        "pulldown_cmark" => { let d = String::from_utf8(read("pulldown-cmark/bench/third_party/xi-editor/crdt.md")).unwrap(); timed!(work_pulldown_cmark(&d)) }
        "qoi_decode" => { let d = qoi_bytes(); timed!(work_qoi_decode(&d)) }
        "qoi_encode" => { let (h, px) = qoi::decode_to_vec(qoi_bytes()).unwrap(); timed!(work_qoi_encode(&px, h.width, h.height)) }
        "yazi_compress" => { let d = huge_xml(); timed!(work_yazi_compress(&d[..131072])) }
        "yazi_decompress" => {
            let d = yazi::compress(&huge_xml()[..131072], yazi::Format::Zlib, yazi::CompressionLevel::Default).unwrap();
            timed!(work_yazi_decompress(&d))
        }
        "image_gif" => { let d = read("image-gif/benches/photo.gif"); timed!(work_image_gif(&d)) }
        "lz4_compress" => { let (t, j) = (read("lz4_flex/benches/compression_65k.txt"), read("lz4_flex/benches/compression_66k_JSON.txt")); timed!(work_lz4_compress(&t, &j)) }
        "lz4_decompress" => { let d = lz4_flex::block::compress_prepend_size(&read("lz4_flex/benches/compression_65k.txt")); timed!(work_lz4_decompress(&d)) }
        "csv_core" => { let d = read("rust-csv/examples/data/bench/nfl.csv"); timed!(work_csv_core(&d[..200000])) }
        "xml_rs" => { let d = read("roxmltree/benches/text.xml"); timed!(work_xml_rs(&d)) }
        "json_rust" => {
            let d = String::from_utf8(read("lz4_flex/benches/hdfs.json")).unwrap();
            let end = d[..100_000].rfind('\n').unwrap();
            timed!(work_json_rust(&d[..end]))
        }
        "hex" => { let d = bytes(65536); let (mut t, mut b) = (vec![0; 131072], vec![0; 65536]); let r = timed!(work_hex(&d, &mut t, &mut b)); assert_eq!(d, b); r ^ fold(&t) }
        "base32" => { let d = bytes(65536); let (mut t, mut b) = (vec![0; 131072], vec![0; 65536]); let r = timed!(work_base32(&d, &mut t, &mut b)); assert_eq!(d, b); r ^ fold(&t) }
        "sha1" => { let d = bytes(262144); timed!(work_sha1(&d)) }
        "murmur3" => { let d = bytes(262144); timed!(work_murmur3(&d)) }
        "num_bigint" => { let d = bytes(4096); timed!(work_num_bigint(&d[..2048], &d[2048..])) }
        "postcard" => { let d = readings(); let mut b = vec![0; 1 << 20]; timed!(work_postcard(&d, &mut b)) }
        "hound" => {
            let mut n = Numbers(3);
            let d: Vec<i32> = (0..60000).map(|i| (i * 37 % 20000) - 10000 + (n.next() % 512) as i32).collect();
            timed!(work_hound(&d))
        }
        "claxon" => { let d = read("claxon/testsamples/non_subset.flac"); timed!(work_claxon(&d)) }
        other => panic!("unknown workload: {other}"),
    };
    println!("{arg} {res}");
}
