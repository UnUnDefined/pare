// Workloads for `census.py runtime`: ten Train crates without hand-written SIMD, twelve entry points.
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
        s ^= call_adler2(black_box(data));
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

fn main() {
    let arg = std::env::args().nth(1).expect("workload name");
    let data = std::path::PathBuf::from(std::env::args().nth(2).expect("directory with the exported crates"));
    let xml = std::fs::read_to_string(data.join("roxmltree/benches/attributes.xml")).unwrap();
    let huge_xml = std::fs::read(data.join("roxmltree/benches/huge.xml")).unwrap();
    let md = std::fs::read_to_string(data.join("pulldown-cmark/bench/third_party/xi-editor/crdt.md")).unwrap();
    let qoi_bytes = std::fs::read(data.join("qoi/assets/wikipedia_008.qoi")).unwrap();
    let gif_bytes = std::fs::read(data.join("image-gif/benches/photo.gif")).unwrap();

    let res: u64 = match arg.as_str() {
        "adler2" => work_adler2(&huge_xml[..65536.min(huge_xml.len())]) as u64,
        "siphasher" => work_siphasher(&huge_xml[..65536.min(huge_xml.len())]),
        "uuid" => work_uuid() as u64,
        "http" => work_http() as u64,
        "semver" => work_semver(),
        "roxmltree" => work_roxmltree(&xml) as u64,
        "pulldown_cmark" => work_pulldown_cmark(&md) as u64,
        "qoi_decode" => work_qoi_decode(&qoi_bytes) as u64,
        "qoi_encode" => {
            let (hdr, px) = qoi::decode_to_vec(&qoi_bytes).unwrap();
            work_qoi_encode(&px, hdr.width, hdr.height) as u64
        }
        "yazi_compress" => work_yazi_compress(&huge_xml[..131072.min(huge_xml.len())]) as u64,
        "yazi_decompress" => {
            let comp = yazi::compress(&huge_xml[..131072.min(huge_xml.len())], yazi::Format::Zlib, yazi::CompressionLevel::Default).unwrap();
            work_yazi_decompress(&comp) as u64
        }
        "image_gif" => work_image_gif(&gif_bytes) as u64,
        other => panic!("unknown workload: {other}"),
    };
    println!("{arg} {res}");
}
