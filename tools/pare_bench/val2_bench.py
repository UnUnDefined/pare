#!/usr/bin/env python3
"""The blind benchmark: 19 crates that nobody has looked at while working on Pare.

    python3 -B tools/pare_bench/val2_bench.py                  how much of what they execute is described and explained?
    python3 -B tools/pare_bench/val2_bench.py --wallclock      how fast do they run, and is every result still the same?
    python3 -B tools/pare_bench/val2_bench.py --check          are the crates pinned, clean, free of x86 code and new?
    python3 -B tools/pare_bench/val2_bench.py --fetch          clone what is missing, at the pinned commits

Coverage is measured by `runtime_bench.py` itself: its build, its Callgrind attribution, its provers, its score. This file only
brings other crates and workloads. Its options are the same:

    --discover-only   prove and report again, with the build and the profile of the last run
    --workers N       at most N provers, profilers and compiler jobs (3)
    --budget S, --min-share P, --fresh, --use-scan, --no-scan, --against FILE, --lock     as in runtime_bench.py
    --show-hotspots   also name the functions that are not explained. THIS SPENDS THE SPLIT, see below.

For the clock:

    --flags="..."     more rustc flags for a second build, for example --flags="-Zllvm-plugins=/path/to/pass.so" (the = is needed)
    --env K=V         an environment variable for the second build, for example PARE_MODE=ir. May be repeated.
    --runs N          processes per workload and build (11)
    --rounds N        rounds per process, the first of which is not counted (11)

Without --flags and --env there is one build: plain release code. With them there are two, which take turns, and the run fails if a
result of the second build differs from the recorded one in a single bit.

    --save FILE       write the last results of both modes into FILE, as for tools/pare_bench/val2_baseline.json

HOW THIS STAYS BLIND. Val-1 stopped being blind when its hotspots were read to decide what to build next. So names of functions
that are not explained are neither printed nor written to a file unless asked for. Whoever works on discovery or on an optimization
may read the means. They should not read the workloads below, `val2_manifest.json`, or anything in val2_targets/.
"""
import argparse
import ctypes
import hashlib
import json
import os
import resource
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import corpus  # noqa: E402
import runtime_bench as bench  # noqa: E402

SPLIT = "val2"
FILE = HERE / "val2_manifest.json"
MANIFEST = json.loads(FILE.read_text(encoding="utf-8"))
CRATES, WORKLOADS = MANIFEST["crates"], MANIFEST["workloads"]
EARLIER = dict(corpus.CRATES)  # Train and Val-1
PARADIGMS = {"hash": "Hashes and checksums", "float": "Floating point, geometry, DSP", "compression": "Compression and varint codecs",
             "parser": "Parsers and serializers", "text": "Text, encoding, diff, matching", "binary": "Image and binary formats"}

# Only in this process: the functions of corpus.py and runtime_bench.py now know a third split. Train and Val-1 stay known, for the overlap checks.
corpus.CRATES.update(CRATES)
corpus.WORKLOADS.update(WORKLOADS)
bench.OUT = OUT = bench.ROOT / "target/pare-bench-val2"
bench.HERE = SOURCE = OUT / "source"  # where runtime_bench.py finds val2.rs and val2.lock

RUST = r'''// Written by val2_bench.py. Every entry point is one function `work_<name>`: what it executes is what is measured.
// It returns everything it computed, and the digest of that is taken outside of it, bit by bit. Inputs come from a fixed
// generator or from files of the crates themselves. They use no function of the C library that another version could round differently.
use std::hint::black_box;

/// The same numbers on every machine and every run.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n
    }
    fn pick<'a, T: ?Sized>(&mut self, from: &[&'a T]) -> &'a T {
        from[self.below(from.len() as u64) as usize]
    }
}

struct Digest(u64);

impl Digest {
    fn bytes(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0 ^ *b as u64).wrapping_mul(0x100000001b3);
        }
        self.number(bytes.len() as u64);
    }
    fn number(&mut self, n: u64) {
        self.0 = mix(self.0, n);
    }
}

/// One to one in both arguments, so one wrong number is always seen. After a single multiplication a wrong top bit would still be
/// one bit, and a second wrong bit in the next number could take it back. Hence the shift and the second one.
fn mix(acc: u64, n: u64) -> u64 {
    let x = (acc.rotate_left(23) ^ n).wrapping_mul(0x9e3779b97f4a7c15);
    (x ^ x >> 32).wrapping_mul(0xd6e8feb86659fd93)
}

// -- hashes and checksums

/// Blocks of 4 KB, as for the pages of a file.
#[inline(never)]
fn work_metro_blocks(data: &[u8]) -> u64 {
    use std::hash::Hasher;
    let mut acc = 0;
    for (i, block) in black_box(data).chunks(4096).enumerate() {
        let mut h = metrohash::MetroHash64::with_seed(i as u64);
        h.write(block);
        acc = mix(acc, h.finish());
        let mut h = metrohash::MetroHash128::with_seed(i as u64);
        h.write(block);
        let (a, b) = h.finish128();
        acc = mix(mix(acc, a), b);
    }
    acc
}

/// Words, as for the keys of a hash table.
#[inline(never)]
fn work_metro_keys(words: &[&str]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut acc = 0;
    for w in black_box(words) {
        let mut h = metrohash::MetroHash64::default();
        w.hash(&mut h);
        acc = mix(acc, h.finish());
    }
    acc
}

static CRC32C: crcxx::crc32::Crc<crcxx::crc32::LookupTable256xN<16>> = crcxx::crc32::Crc::<crcxx::crc32::LookupTable256xN<16>>::new(&crcxx::crc32::catalog::CRC_32_ISCSI);
static CRC64: crcxx::crc64::Crc<crcxx::crc64::LookupTable256xN<8>> = crcxx::crc64::Crc::<crcxx::crc64::LookupTable256xN<8>>::new(&crcxx::crc64::catalog::CRC_64_XZ);
static CRC16: crcxx::crc16::Crc<crcxx::crc16::LookupTable256> = crcxx::crc16::Crc::<crcxx::crc16::LookupTable256>::new(&crcxx::crc16::catalog::CRC_16_IBM_3740);
static CRC32B: crcxx::crc32::Crc<crcxx::crc32::LookupTable256> = crcxx::crc32::Crc::<crcxx::crc32::LookupTable256>::new(&crcxx::crc32::catalog::CRC_32_BZIP2);

#[inline(never)]
fn work_crc_sliced(data: &[u8]) -> u64 {
    let mut acc = 0;
    for block in black_box(data).chunks(16_381) {
        acc = mix(acc, CRC32C.compute(block) as u64);
        acc = mix(acc, CRC64.compute(block));
    }
    acc
}

/// Frames of 260 bytes, as on a serial line.
#[inline(never)]
fn work_crc_frames(data: &[u8]) -> u64 {
    let mut acc = 0;
    for frame in black_box(data).chunks(260) {
        acc = mix(acc, CRC16.compute(frame) as u64);
        acc = mix(acc, CRC32B.compute(frame) as u64);
    }
    acc
}

#[inline(never)]
fn work_sha2(data: &[u8]) -> [[u8; 32]; 2] {
    let data = black_box(data);
    let long = sha2_const::Sha512::new().update(data).finalize();
    let mut short = sha2_const::Sha256::new();
    for part in data.chunks(1500) {
        short = short.update(part);
    }
    [sha2_const::Sha256::new().update(&long).finalize(), short.finalize()]
}

// -- floating point

/// The power spectrum of a recording: windows of 1,024 samples that overlap by half.
#[inline(never)]
fn work_fft_spectrum(samples: &[f32], window: &[f32; 1024], out: &mut [f32]) {
    let mut frame = [0f32; 1024];
    for (at, row) in black_box(out).chunks_exact_mut(512).enumerate() {
        let part = &samples[at * 512..at * 512 + 1024];
        for i in 0..1024 {
            frame[i] = part[i] * window[i];
        }
        let bins = microfft::real::rfft_1024(&mut frame);
        for (p, c) in row.iter_mut().zip(bins.iter()) {
            *p = c.re * c.re + c.im * c.im;
        }
    }
}

/// A filter that works on the spectrum: forward, multiply, back.
#[inline(never)]
fn work_fft_filter(signal: &mut [[microfft::Complex32; 512]], response: &[f32; 512]) {
    for block in black_box(signal) {
        let bins = microfft::complex::cfft_512(block);
        for (c, r) in bins.iter_mut().zip(response) {
            *c = *c * *r;
        }
        let _ = microfft::inverse::ifft_512(bins);
    }
}

/// Places the objects of a scene and looks at them: rotation, scale, camera, inverse for the normals.
#[inline(never)]
fn work_cgmath_scene(numbers: &[f32], out: &mut [[f32; 8]]) {
    use cgmath::{InnerSpace, Matrix, Matrix4, Point3, Quaternion, SquareMatrix, Transform, Vector3};
    let camera = Matrix4::look_at_rh(Point3::new(4.0, 3.0, -8.0), Point3::new(0.0, 0.5, 0.0), Vector3::unit_y());
    for (n, o) in black_box(numbers).chunks_exact(10).zip(out) {
        let turn = Quaternion::new(1.5, n[0], n[1], n[2]).normalize();
        let model = Matrix4::from_translation(Vector3::new(n[3], n[4], n[5])) * Matrix4::from(turn) * Matrix4::from_nonuniform_scale(1.5 + n[6], 1.5 + n[7], 2.0);
        let view = camera * model;
        let normal = view.invert().unwrap().transpose();
        let corner = view.transform_point(Point3::new(n[8], n[9], 1.0));
        let up = normal.transform_vector(Vector3::unit_y()).normalize();
        *o = [corner.x, corner.y, corner.z, up.x, up.y, up.z, view.determinant(), turn.nlerp(Quaternion::new(1.0, 0.0, 0.0, 0.0), 0.25).s];
    }
}

#[derive(Clone, Copy)]
struct Place {
    x: f64,
    y: f64,
    z: f64,
}

impl std::ops::Add for Place {
    type Output = Place;
    fn add(self, o: Place) -> Place {
        Place { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z }
    }
}

impl std::ops::Mul<f64> for Place {
    type Output = Place;
    fn mul(self, f: f64) -> Place {
        Place { x: self.x * f, y: self.y * f, z: self.z * f }
    }
}

/// A camera path through control points, drawn as short lines.
#[inline(never)]
fn work_bspline(curve: &bspline::BSpline<Place, f64>, out: &mut [Place]) {
    let (from, to) = black_box(curve).knot_domain();
    let step = (to - from) / out.len() as f64;
    for (i, p) in out.iter_mut().enumerate() {
        *p = curve.point(from + step * i as f64);
    }
}

// -- compression and codecs for numbers

#[inline(never)]
fn work_lzfse_compress(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    lzfse_rust::encode_bytes(black_box(data), &mut out).unwrap();
    out
}

#[inline(never)]
fn work_lzfse_decompress(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    lzfse_rust::decode_bytes(black_box(data), &mut out).unwrap();
    out
}

#[inline(never)]
fn work_tsz_encode(points: &[tsz::DataPoint]) -> Box<[u8]> {
    use tsz::Encode;
    let mut encoder = tsz::StdEncoder::new(points[0].get_time() - 5, tsz::stream::BufferedWriter::new());
    for p in black_box(points) {
        encoder.encode(*p);
    }
    encoder.close()
}

#[inline(never)]
fn work_tsz_decode(bytes: &[u8], n: usize) -> Vec<tsz::DataPoint> {
    use tsz::Decode;
    let mut decoder = tsz::StdDecoder::new(tsz::stream::BufferedReader::new(black_box(bytes).into()));
    let mut out = Vec::with_capacity(n);
    while let Ok(p) = decoder.next() {
        out.push(p);
    }
    out
}

#[inline(never)]
fn work_vbyte_compress(numbers: &[u64]) -> Vec<u8> {
    vbyte::compress_list(black_box(numbers))
}

#[inline(never)]
fn work_vbyte_decompress(bytes: &[u8]) -> Vec<u64> {
    vbyte::decompress_list(black_box(bytes)).unwrap()
}

// -- parsers and serializers

#[inline(never)]
fn work_ini(text: &str, sections: &[String]) -> (configparser::ini::Ini, f64, i64) {
    let mut ini = configparser::ini::Ini::new();
    ini.read(black_box(text).to_string()).unwrap();
    let (mut ratio, mut ports) = (0.0, 0);
    for s in sections {
        ratio += ini.getfloat(s, "ratio").unwrap().unwrap();
        ports += ini.getint(s, "port").unwrap().unwrap() * ini.getboolcoerce(s, "enabled").unwrap().unwrap() as i64;
    }
    (ini, ratio, ports)
}

#[inline(never)]
fn work_dns_build(packets: &[simple_dns::Packet]) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(packets.len());
    for p in black_box(packets) {
        out.push(p.build_bytes_vec_compressed().unwrap());
    }
    out
}

#[inline(never)]
fn work_dns_parse(messages: &[Vec<u8>]) -> Vec<simple_dns::Packet<'_>> {
    let mut out = Vec::with_capacity(messages.len());
    for m in black_box(messages) {
        out.push(simple_dns::Packet::parse(m).unwrap());
    }
    out
}

#[inline(never)]
fn work_resp_encode(replies: &[resp::Value]) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(replies.len());
    for r in black_box(replies) {
        out.push(resp::encode(r));
    }
    out
}

#[inline(never)]
fn work_resp_decode(stream: &[u8]) -> Vec<resp::Value> {
    let mut decoder = resp::Decoder::new(std::io::BufReader::new(black_box(stream)));
    let mut out = Vec::new();
    while let Ok(v) = decoder.decode() {
        out.push(v);
    }
    out
}

/// Many sheets of about 1 KB, as in the `style` elements of SVG files, which is what the crate is for. At the end of every value it counts
/// the lines from the start of the sheet. In one sheet of 60 KB that would be nine tenths of the work, and this would be no parser any more.
#[inline(never)]
fn work_css(sheets: &[String]) -> Vec<simplecss::StyleSheet<'_>> {
    let mut out = Vec::with_capacity(sheets.len());
    for s in black_box(sheets) {
        out.push(simplecss::StyleSheet::parse(s));
    }
    out
}

// -- text

#[inline(never)]
fn work_daachorse_build(patterns: &[&str]) -> daachorse::DoubleArrayAhoCorasick<u32> {
    daachorse::DoubleArrayAhoCorasick::new(black_box(patterns)).unwrap()
}

#[inline(never)]
fn work_daachorse_find(automaton: &daachorse::DoubleArrayAhoCorasick<u32>, text: &str) -> (u64, u64) {
    let (mut acc, mut n) = (0, 0);
    for m in black_box(automaton).find_overlapping_iter(text) {
        acc = mix(acc, (m.end() as u64) << 32 | m.value() as u64);
        n += 1;
    }
    (acc, n)
}

#[inline(never)]
fn work_punycode(labels: &[String]) -> Vec<(String, String)> {
    let mut out = Vec::with_capacity(labels.len());
    for l in black_box(labels) {
        let plain = punycode::encode(l).unwrap();
        let back = punycode::decode(&plain).unwrap();
        out.push((plain, back));
    }
    out
}

/// Two versions of a file, function by function.
#[inline(never)]
fn work_diff_lines(old: &[Vec<&str>], new: &[Vec<&str>]) -> Vec<Vec<String>> {
    let mut out = Vec::with_capacity(old.len());
    for (a, b) in black_box(old).iter().zip(new) {
        out.push(difflib::unified_diff(a, b, "a/matrix.rs", "b/matrix.rs", "2024-12-07", "2024-12-08", 3));
    }
    out
}

/// "Did you mean ...?"
#[inline(never)]
fn work_diff_words<'a>(wrong: &[String], names: &[&'a str]) -> Vec<Vec<&'a str>> {
    let mut out = Vec::with_capacity(wrong.len());
    for w in black_box(wrong) {
        out.push(difflib::get_close_matches(w, names.to_vec(), 3, 0.6));
    }
    out
}

// -- images and binary formats

/// What `nm` and `size` need: every section with its name, every symbol with its name.
#[inline(never)]
fn work_elf(files: &[Vec<u8>]) -> u64 {
    let mut acc = 0;
    for f in black_box(files) {
        let file = elf::ElfBytes::<elf::endian::AnyEndian>::minimal_parse(f).unwrap();
        if let (Some(headers), Some(names)) = file.section_headers_with_strtab().unwrap() {
            for h in headers {
                acc = mix(acc, h.sh_size ^ h.sh_offset << 20 ^ (h.sh_type as u64) << 50);
                acc = mix(acc, names.get(h.sh_name as usize).unwrap().len() as u64);
            }
        }
        for table in [file.symbol_table().unwrap(), file.dynamic_symbol_table().unwrap()] {
            if let Some((symbols, names)) = table {
                for s in symbols {
                    acc = mix(acc, s.st_value ^ s.st_size << 32 ^ (s.st_symtype() as u64) << 60);
                    acc = mix(acc, elf::hash::gnu_hash(names.get_raw(s.st_name as usize).unwrap()) as u64);
                }
            }
        }
    }
    acc
}

#[inline(never)]
fn work_pcx_encode(picture: &[u8], width: u16, height: u16) -> Vec<u8> {
    let mut out = Vec::new();
    let mut writer = pcx::WriterRgb::new(&mut out, (width, height), (300, 300)).unwrap();
    for row in black_box(picture).chunks_exact(width as usize * 3) {
        writer.write_row(row).unwrap();
    }
    writer.finish().unwrap();
    out
}

#[inline(never)]
fn work_pcx_decode(files: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(files.len());
    for f in black_box(files) {
        let mut reader = pcx::Reader::from_mem(f).unwrap();
        let mut picture = vec![0; reader.width() as usize * reader.height() as usize * 3];
        reader.read_rgb_pixels(&mut picture).unwrap();
        out.push(picture);
    }
    out
}

#[inline(never)]
fn work_bc7(texture: &Texture, out: &mut [u32]) {
    texture2ddecoder::decode_bc7(black_box(&texture.data), texture.width, texture.height, out).unwrap();
}

#[inline(never)]
fn work_etc2(texture: &Texture, out: &mut [u32]) {
    texture2ddecoder::decode_etc2_rgba8(black_box(&texture.data), texture.width, texture.height, out).unwrap();
}

// -- inputs

struct Texture {
    data: Vec<u8>,
    width: usize,
    height: usize,
}

/// The largest picture of a KTX2 file, whose header says where it is.
fn ktx2(file: &[u8]) -> Texture {
    let small = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
    let large = |at: usize| u64::from_le_bytes(file[at..at + 8].try_into().unwrap()) as usize;
    Texture { data: file[large(80)..large(80) + large(88)].to_vec(), width: small(20), height: small(24) }
}

/// Definitions of services, with comments and blank lines as people write them.
fn ini_file(n: &mut Numbers) -> (String, Vec<String>) {
    let (mut text, mut sections) = (String::from("; services of the cluster, one section each\n"), Vec::new());
    for i in 0..300 {
        let name = format!("{}.{}-{i}", n.pick(&["web", "db", "cache", "queue"]), n.pick(&["north", "south", "east"]));
        let port = 8000 + n.below(900);
        text += &format!("\n# {} of rack {}\n[{name}]\nDescription = {} worker number {i}\n", n.pick(&["primary", "replica", "spare"]), n.below(40), n.pick(&["Front end", "Storage", "Batch"]));
        text += &format!("ExecStart = /usr/lib/{}/run --listen 10.0.{}.{} --workers {}\nPort: {port}\n", name.replace('.', "/"), n.below(255), n.below(255), 1 + n.below(32));
        text += &format!("Enabled = {}   ; {}\nratio = {}.{:04}\n", n.pick(&["yes", "no", "true", "off"]), n.pick(&["checked", "see the wiki", "until march"]), n.below(3), n.below(10_000));
        for k in 0..n.below(9) {
            text += &format!("{}{k}={}\n", n.pick(&["env_", "Limit", "mount.", "tag"]), n.pick(&["\"quoted text\"", "128M", "/var/lib/data:/data:ro", "a, b, c", ""]));
        }
        sections.push(name);
    }
    (text, sections)
}

fn dns_names(n: &mut Numbers) -> Vec<String> {
    (0..200).map(|i| format!("{}{}.{}.{}", n.pick(&["www", "mail", "ns", "api", "static-assets", "edge"]), i, n.pick(&["example", "wikimedia", "research-lab", "shop"]), n.pick(&["com", "org", "co.uk", "eu"]))).collect()
}

fn dns_packets<'a>(n: &mut Numbers, names: &'a [String]) -> Vec<simple_dns::Packet<'a>> {
    use simple_dns::{rdata::*, Name, Packet, Question, ResourceRecord, CLASS, TYPE};
    let name = |n: &mut Numbers| Name::new_unchecked(&names[n.below(names.len() as u64) as usize]);
    (0..1500)
        .map(|i| {
            let mut p = if i % 4 == 0 { Packet::new_query(i) } else { Packet::new_reply(i) };
            let asked = name(n);
            p.questions.push(Question::new(asked.clone(), TYPE::A.into(), CLASS::IN.into(), false));
            if i % 4 != 0 {
                for _ in 0..1 + n.below(6) {
                    let data = match n.below(8) {
                        0 | 1 | 2 => RData::A(A { address: n.next() as u32 }),
                        3 | 4 => RData::AAAA(AAAA { address: (n.next() as u128) << 64 | n.next() as u128 }),
                        5 => RData::CNAME(CNAME(name(n))),
                        6 => RData::MX(MX { preference: n.below(50) as u16, exchange: name(n) }),
                        _ => RData::TXT(TXT::new().with_string("v=spf1 include:_spf.example.com ip4:192.0.2.0/24 -all").unwrap()),
                    };
                    p.answers.push(ResourceRecord::new(asked.clone(), CLASS::IN, 60 * n.below(1440) as u32, data));
                }
                p.name_servers.push(ResourceRecord::new(asked, CLASS::IN, 86400, RData::NS(NS(name(n)))));
                let (target, owner) = (name(n), name(n));
                p.additional_records.push(ResourceRecord::new(owner, CLASS::IN, 300, RData::SRV(SRV { priority: 10, weight: n.below(100) as u16, port: 5060, target })));
            }
            p
        })
        .collect()
}

/// Answers of a Redis server: status lines, counters, strings, lists of hashes.
fn replies(n: &mut Numbers) -> Vec<resp::Value> {
    use resp::Value::{Array, Bulk, Error, Integer, Null, String};
    let text = |n: &mut Numbers| Bulk(format!("{}:{}:{}", n.pick(&["user", "session", "article"]), n.below(100_000), n.pick(&["{\"name\":\"Ada\",\"age\":36}", "active", "2024-05-01T12:00:00Z", "the quick brown fox jumps over the lazy dog"])));
    (0..4000)
        .map(|_| match n.below(10) {
            0 | 1 => String(n.pick(&["OK", "PONG", "QUEUED"]).to_string()),
            2 | 3 => Integer(n.next() as i64 >> (8 + n.below(50))),
            4 => Null,
            5 => Error("WRONGTYPE Operation against a key holding the wrong kind of value".to_string()),
            6 | 7 => text(n),
            8 => Array((0..n.below(12)).map(|_| text(n)).collect()),
            _ => Array((0..1 + n.below(4)).map(|_| Array(vec![text(n), Integer(n.below(1000) as i64), text(n)])).collect()),
        })
        .collect()
}

/// A style sheet, and how many declarations a parser has to find, each counted once per selector it belongs to.
fn css_file(n: &mut Numbers) -> (String, usize) {
    let mut text = String::from("@charset \"utf-8\";\n@font-face { font-family: \"Body\"; src: url(body.woff2) }\n");
    let mut total = 0;
    for i in 0..12 {
        if i % 9 == 0 {
            text += &format!("\n/* {} {i} */\n", n.pick(&["buttons and links", "layout of the sidebar", "tables", "print styles, keep in sync with the export"]));
        }
        let selectors = 1 + n.below(3);
        for k in 0..selectors {
            let (a, b) = (n.below(80), n.below(30));
            let one = [format!(".card-{a} > .title:hover"), format!("#nav li.item[data-kind=\"k{b}\"]"), format!("table.data td + td.c{a}"), format!("h{}", 1 + b % 6), format!("a.button-{a}:first-child")];
            text += &format!("{}{}", if k > 0 { ",\n" } else { "" }, one[n.below(5) as usize]);
        }
        text += " {\n";
        let declarations = 1 + n.below(6);
        total += (selectors * declarations) as usize;
        for _ in 0..declarations {
            let (a, b) = (n.below(64), n.below(0xffffff));
            let one = [format!("margin: 0 {a}px {}px 1.5em", a / 2), format!("color: #{b:06x}"), "font: bold 12px \"Open Sans\", sans-serif".to_string(), format!("width: {a}% !important"), format!("background: url('img/{b}.png') no-repeat")];
            text += &format!("  {};\n", one[n.below(5) as usize]);
        }
        text += "}\n";
    }
    (text, total)
}

/// Labels of internationalized domain names.
fn labels(n: &mut Numbers) -> Vec<String> {
    const WORDS: [&str; 24] = ["bücher", "münchen", "straße", "español", "façade", "garçon", "москва", "пример", "новости", "ελλάδα", "παράδειγμα", "東京", "北京大学", "例え", "テスト", "한국어", "서울", "भारत", "تجربة", "القاهرة", "ישראל", "kraków", "smörgåsbord", "tiếngviệt"];
    (0..1200)
        .map(|_| match n.below(4) {
            0 => format!("{}-{}", n.pick(&["shop", "news", "my-very-long-domain-name", "online"]), n.pick(&WORDS)),
            1 => format!("{}{}", n.pick(&WORDS), n.pick(&WORDS)),
            2 => format!("{}{}", n.pick(&WORDS), n.below(1000)),
            _ => n.pick(&WORDS).to_string(),
        })
        .collect()
}

/// A drawing as people save it as PCX: plain areas, a gradient, some fine detail.
fn drawing(n: &mut Numbers, width: usize, height: usize) -> Vec<u8> {
    let mut picture = vec![0xf4; width * height * 3];
    for k in 0..40 {
        let (x, y, w, h, c) = (n.below(width as u64) as usize, n.below(height as u64) as usize, 20 + n.below(200) as usize, 10 + n.below(80) as usize, n.next());
        for j in y..(y + h).min(height) {
            for i in x..(x + w).min(width) {
                let p = &mut picture[(j * width + i) * 3..][..3];
                match k % 4 {
                    0 | 1 => p.copy_from_slice(&c.to_le_bytes()[..3]),
                    2 => p.copy_from_slice(&[(i * 255 / width) as u8, (j * 255 / height) as u8, c as u8]),
                    _ if n.below(5) == 0 => p.fill(0x20),
                    _ => {}
                }
            }
        }
    }
    picture
}

/// The next version of a file: some lines gone, some new, some changed.
fn edited(n: &mut Numbers, lines: &[&'static str]) -> Vec<&'static str> {
    let mut out = Vec::new();
    for line in lines {
        match n.below(30) {
            0 => {}
            1 => out.extend([*line, "    // TODO: find out whether this is still needed"]),
            2 => out.push("        let changed = self.compute(other);"),
            _ => out.push(*line),
        }
    }
    out
}

/// Every word of a text once, in order.
fn vocabulary(text: &str) -> Vec<&str> {
    let mut words: Vec<&str> = text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').filter(|w| w.len() > 2).collect();
    words.sort_unstable();
    words.dedup();
    words
}

/// `HashMap` asks for a random seed here, and its probing would then differ a little from run to run.
#[unsafe(no_mangle)]
extern "C" fn getrandom(buffer: *mut u8, length: usize, _flags: u32) -> isize {
    // SAFETY: the caller hands over `length` writable bytes, as for the function of the C library.
    unsafe { std::ptr::write_bytes(buffer, 0x5a, length) };
    length as isize
}

/// Nanoseconds of each round go to stderr. Every round must give the same digest.
fn measure<T>(rounds: usize, mut work: impl FnMut() -> T, digest: impl Fn(&mut Digest, &T)) -> u64 {
    let mut first = None;
    for _ in 0..rounds {
        let start = std::time::Instant::now();
        let out = work();
        let time = start.elapsed().as_nanos();
        let mut d = Digest(0xcbf29ce484222325);
        digest(&mut d, &out);
        assert_eq!(*first.get_or_insert(d.0), d.0, "another result in a later round");
        eprintln!("{time}");
    }
    first.unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (name, data) = (args[1].as_str(), std::path::PathBuf::from(&args[2]));
    let rounds = args.get(3).map_or(1, |r| r.parse().unwrap());
    let read = |file: &str| std::fs::read(data.join(file)).unwrap();
    let texture = |file: &str| ktx2(&read(&format!("texture2ddecoder/resources/tests/textures/{file}")));
    let mut n = Numbers(0x2545f4914f6cdd1d);
    let mut random = |bytes: usize| (0..bytes / 8).flat_map(|_| n.next().to_le_bytes()).collect::<Vec<u8>>();
    // Real text: 700 KB of Rust.
    let text = || -> &'static str {
        let mut all = String::new();
        for (path, names) in [("cgmath/src", "matrix vector quaternion point structure angle euler transform projection rotation"), ("daachorse/src", "bytewise charwise"), ("elf/src", "abi elf_bytes file gnu_symver hash section symbol to_str"), ("configparser/src", "ini")] {
            names.split(' ').for_each(|n| all += &String::from_utf8(read(&format!("{path}/{n}.rs"))).unwrap());
        }
        all.leak()
    };
    // The same and half a megabyte of an object file with 65,301 sections.
    let archive = || [text().as_bytes(), &read("elf/sample-objects/shnum.x86_64")[..512 << 10]].concat();
    let words = |d: &mut Digest, out: &Vec<Vec<u8>>| out.iter().for_each(|x| d.bytes(x));
    let mut n = Numbers(0x9e3779b97f4a7c15);

    let res = match name {
        "metro_blocks" => { let d = random(8 << 20); measure(rounds, || work_metro_blocks(&d), |d, x| d.number(*x)) }
        "metro_keys" => { let t = text(); let w: Vec<&str> = t.split_whitespace().collect(); measure(rounds, || work_metro_keys(&w), |d, x| d.number(*x)) }
        "crc_sliced" => { let d = random(2 << 20); measure(rounds, || work_crc_sliced(&d), |d, x| d.number(*x)) }
        "crc_frames" => { let d = random(512 << 10); measure(rounds, || work_crc_frames(&d), |d, x| d.number(*x)) }
        "sha2" => { let d = random(256 << 10); measure(rounds, || work_sha2(&d), |d, x| x.iter().for_each(|x| d.bytes(x))) }
        "fft_spectrum" => {
            // Two tones and noise. Triangles, since a sine would come from the C library.
            let samples: Vec<f32> = (0..512 * 257).map(|i: i32| ((i * 37 % 2048 - 1024).abs() + (i * 5 % 1024 - 512).abs() / 2 + n.below(64) as i32 - 640) as f32 / 1024.0).collect();
            let window: [f32; 1024] = std::array::from_fn(|i| 1.0 - (i as f32 - 512.0).abs() / 512.0);
            measure(rounds, || { let mut out = vec![0f32; 256 * 512]; work_fft_spectrum(&samples, &window, &mut out); out }, |d, x| x.iter().for_each(|x| d.number(x.to_bits() as u64)))
        }
        "fft_filter" => {
            let signal: Vec<[microfft::Complex32; 512]> = (0..128).map(|_| std::array::from_fn(|i| microfft::Complex32::new((i as i32 * 21 % 256 - 128) as f32 / 128.0, n.below(1000) as f32 / 1000.0 - 0.5))).collect();
            let response: [f32; 512] = std::array::from_fn(|i| 1.0 / (1.0 + (i.min(512 - i) as f32 / 40.0).powi(2)));
            measure(rounds, || { let mut out = signal.clone(); work_fft_filter(&mut out, &response); out }, |d, x| x.iter().flatten().for_each(|c| d.number((c.re.to_bits() as u64) << 32 | c.im.to_bits() as u64)))
        }
        "cgmath_scene" => {
            let d: Vec<f32> = (0..80_000).map(|_| n.below(2000) as f32 / 1000.0 - 1.0).collect();
            measure(rounds, || { let mut out = vec![[0f32; 8]; 8000]; work_cgmath_scene(&d, &mut out); out }, |d, x| x.iter().flatten().for_each(|x| d.number(x.to_bits() as u64)))
        }
        "bspline" => {
            let points: Vec<Place> = (0..200).map(|i| Place { x: i as f64 + n.below(1000) as f64 / 1000.0, y: n.below(5000) as f64 / 100.0, z: n.below(700) as f64 / 70.0 }).collect();
            let curve = bspline::BSpline::new(3, points, (0..204).map(|i| i as f64).collect());
            measure(rounds, || { let mut out = vec![Place { x: 0.0, y: 0.0, z: 0.0 }; 30_000]; work_bspline(&curve, &mut out); out }, |d, x| x.iter().for_each(|p| [p.x, p.y, p.z].iter().for_each(|x| d.number(x.to_bits()))))
        }
        "lzfse_compress" => { let t = archive(); measure(rounds, || work_lzfse_compress(&t), |d, x| d.bytes(x)) }
        "lzfse_decompress" => { let a = archive(); let t = compressed(&a); measure(rounds, || work_lzfse_decompress(&t), |d, x| { assert!(*x == a); d.bytes(x) }) }
        "tsz_encode" => { let p = points(&mut n); measure(rounds, || work_tsz_encode(&p), |d, x| d.bytes(x)) }
        "tsz_decode" => {
            let p = points(&mut n);
            let b = encoded(&p);
            measure(rounds, || work_tsz_decode(&b, p.len()), |d, x| { assert_eq!(x.len(), p.len()); x.iter().for_each(|p| { d.number(p.get_time()); d.number(p.get_value().to_bits()) }) })
        }
        "vbyte_compress" => { let g = gaps(&mut n); measure(rounds, || work_vbyte_compress(&g), |d, x| d.bytes(x)) }
        "vbyte_decompress" => { let g = gaps(&mut n); let b = vbyte::compress_list(&g); measure(rounds, || work_vbyte_decompress(&b), |d, x| { assert!(*x == g); x.iter().for_each(|x| d.number(*x)) }) }
        "ini" => {
            let (t, s) = ini_file(&mut n);
            measure(rounds, || work_ini(&t, &s), |d, (ini, ratio, ports)| {
                d.number(ratio.to_bits());
                d.number(*ports as u64);
                // The order inside a `HashMap` is no result.
                let all: std::collections::BTreeMap<_, _> = ini.get_map_ref().iter().map(|(s, m)| (s, m.iter().collect::<std::collections::BTreeMap<_, _>>())).collect();
                d.bytes(format!("{all:?}").as_bytes())
            })
        }
        "dns_build" => { let names = dns_names(&mut n); let p = dns_packets(&mut n, &names); measure(rounds, || work_dns_build(&p), words) }
        "dns_parse" => {
            let names = dns_names(&mut n);
            let m: Vec<Vec<u8>> = dns_packets(&mut n, &names).iter().map(|p| p.build_bytes_vec_compressed().unwrap()).collect();
            measure(rounds, || work_dns_parse(&m), |d, x| x.iter().for_each(|p| d.bytes(format!("{p:?}").as_bytes())))
        }
        "resp_encode" => { let r = replies(&mut n); measure(rounds, || work_resp_encode(&r), words) }
        "resp_decode" => {
            let r = replies(&mut n);
            let b = r.iter().flat_map(resp::encode).collect::<Vec<u8>>();
            measure(rounds, || work_resp_decode(&b), |d, x| { assert!(*x == r); d.bytes(format!("{x:?}").as_bytes()) })
        }
        "css" => {
            let (sheets, totals): (Vec<String>, Vec<usize>) = (0..160).map(|_| css_file(&mut n)).unzip();
            measure(rounds, || work_css(&sheets), |d, x| {
                assert!(x.iter().zip(&totals).all(|(s, t)| s.rules.iter().map(|r| r.declarations.len()).sum::<usize>() == *t));
                x.iter().flat_map(|s| &s.rules).for_each(|r| d.bytes(format!("{} {:?} {:?}", r.selector, r.selector.specificity(), r.declarations).as_bytes()))
            })
        }
        "daachorse_build" => { let t = text(); let v = vocabulary(t); measure(rounds, || work_daachorse_build(&v), |d, x| d.bytes(&x.serialize())) }
        "daachorse_find" => {
            let t = text();
            let a = daachorse::DoubleArrayAhoCorasick::new(vocabulary(t).into_iter().step_by(3)).unwrap();
            measure(rounds, || work_daachorse_find(&a, t), |d, x| { d.number(x.0); d.number(x.1) })
        }
        "punycode" => { let l = labels(&mut n); measure(rounds, || work_punycode(&l), |d, x| x.iter().zip(&l).for_each(|((a, b), l)| { assert_eq!(b, l); d.bytes(a.as_bytes()) })) }
        "diff_lines" => {
            let old: Vec<Vec<&str>> = text().lines().collect::<Vec<_>>().chunks(150).take(24).map(<[&str]>::to_vec).collect();
            let new: Vec<Vec<&str>> = old.iter().map(|o| edited(&mut n, o)).collect();
            measure(rounds, || work_diff_lines(&old, &new), |d, x| x.iter().flatten().for_each(|x| d.bytes(x.as_bytes())))
        }
        "diff_words" => {
            let v: Vec<&str> = vocabulary(text()).into_iter().step_by(4).collect();
            let wrong: Vec<String> = (0..12).map(|_| { let mut w = n.pick(&v).to_string(); w.insert(1, 'e'); w.pop(); w }).collect();
            measure(rounds, || work_diff_words(&wrong, &v), |d, x| x.iter().flatten().for_each(|x| d.bytes(x.as_bytes())))
        }
        "elf" => {
            let files = ["shnum.x86_64", "basic.x86_64", "stripped.x86_64.so", "symver.aarch64.so", "symver.armhf.so", "symver.m68k.so", "symver.powerpc64.so", "symver.powerpc64le.so", "symver.riscv64.so"].map(|f| read(&format!("elf/sample-objects/{f}")));
            measure(rounds, || work_elf(&files), |d, x| d.number(*x))
        }
        "pcx_encode" => { let p = drawing(&mut n, 640, 480); measure(rounds, || work_pcx_encode(&p, 640, 480), |d, x| d.bytes(x)) }
        "pcx_decode" => {
            let mut file = Vec::new();
            let mut writer = pcx::WriterRgb::new(&mut file, (640, 480), (300, 300)).unwrap();
            let picture = drawing(&mut n, 640, 480);
            picture.chunks_exact(1920).for_each(|row| writer.write_row(row).unwrap());
            writer.finish().unwrap();
            let files = vec![file, read("pcx/test-data/marbles.pcx"), read("pcx/test-data/gmarbles.pcx")];
            measure(rounds, || work_pcx_decode(&files), |d, x| { assert!(x[0] == picture); words(d, x) })
        }
        "bc7" => { let t = texture("BC7.ktx2"); measure(rounds, || { let mut out = vec![0; t.width * t.height]; work_bc7(&t, &mut out); out }, |d, x| x.iter().for_each(|x| d.number(*x as u64))) }
        "etc2" => { let t = texture("ETC2_RGBA.ktx2"); measure(rounds, || { let mut out = vec![0; t.width * t.height]; work_etc2(&t, &mut out); out }, |d, x| x.iter().for_each(|x| d.number(*x as u64))) }
        other => panic!("unknown workload: {other}"),
    };
    println!("{name} {res}");
}

/// Load of a machine, once every ten seconds or so, with two decimals.
fn points(n: &mut Numbers) -> Vec<tsz::DataPoint> {
    let (mut time, mut value) = (1_700_000_000, 4250i64);
    (0..50_000)
        .map(|_| {
            time += if n.below(12) == 0 { 8 + n.below(5) } else { 10 };
            if n.below(3) > 0 {
                value += n.below(41) as i64 - 20;
            }
            tsz::DataPoint::new(time, value as f64 / 100.0)
        })
        .collect()
}

fn encoded(points: &[tsz::DataPoint]) -> Box<[u8]> {
    use tsz::Encode;
    let mut encoder = tsz::StdEncoder::new(points[0].get_time() - 5, tsz::stream::BufferedWriter::new());
    points.iter().for_each(|p| encoder.encode(*p));
    encoder.close()
}

/// Gaps between the numbers of a sorted list, as in the index of a search engine: most are small.
fn gaps(n: &mut Numbers) -> Vec<u64> {
    (0..200_000).map(|_| match n.below(20) { 0 => n.below(1 << 40), 1..=4 => n.below(1 << 14), _ => 1 + n.below(127) }).collect()
}

fn compressed(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    lzfse_rust::encode_bytes(text, &mut out).unwrap();
    out
}
'''


def prepare():
    SOURCE.mkdir(parents=True, exist_ok=True)
    (SOURCE / f"{SPLIT}.rs").write_text(RUST, encoding="utf-8")
    (SOURCE / f"{SPLIT}.lock").write_text("\n".join(MANIFEST["lock"]) + "\n")


def store():
    FILE.write_text(json.dumps(MANIFEST, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# -- is the split what it claims to be? ----------------------------------------------------------------

def norm(name):
    return name.lower().replace("_", "-")


def locked():
    """{package: entry} of everything the program is linked with or built by."""
    return {norm(p["name"]): p for p in tomllib.loads("\n".join(MANIFEST["lock"]))["package"]}


def mentioned():
    """{package: where} for every dependency that a Train or Val-1 crate declares or locks. Its code may have been seen there."""
    seen = {}

    def tables(t):
        for k, v in t.items():
            if k in ("dependencies", "dev-dependencies", "build-dependencies") and isinstance(v, dict):
                yield from (spec.get("package", name) if isinstance(spec, dict) else name for name, spec in v.items())
            elif isinstance(v, dict):
                yield from tables(v)

    def read(f, crate):
        try:
            t = tomllib.loads(f.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):  # test cases and templates
            return
        for name in [p["name"] for p in t.get("package", ())] if f.suffix == ".lock" else tables(t):
            seen.setdefault(norm(name), crate)
    for crate, e in EARLIER.items():
        for f in (corpus.ROOT / e["dir"]).rglob("Cargo.*") if e["dir"] else ():
            if f.name in ("Cargo.toml", "Cargo.lock"):
                read(f, crate)
    for split in corpus.SPLITS:
        read(HERE / f"{split}.lock", split)
    return seen


def problems():
    out = corpus.problems()  # over all three splits: pins, clean checkouts, x86 flags, no repository or package twice
    for crate, e in CRATES.items():
        if e["split"] != SPLIT or e["hand_x86"] is not False or e["dir"] != f"val2_targets/{crate}" or e["paradigm"] not in PARADIGMS or len(e["commit"]) != 40 or not e["domain"]:
            out.append(f"{crate}: bad entry in the manifest")
        for p in e["packages"]:
            told = tomllib.loads((corpus.ROOT / e["dir"] / p["path"] / "Cargo.toml").read_text())["package"]
            if (told["name"], told["version"], told["license"]) != (p["name"], e["version"], e["license"]):
                out.append(f"{crate}: Cargo.toml says {told['name']} {told['version']} {told['license']}")
    theirs, seen = {norm(p): c for p, c in corpus.others(SPLIT).items()}, mentioned()
    for crate in CRATES:
        for p in map(norm, corpus.packages(crate)):
            if p in seen:
                out.append(f"{crate}: {p} is a dependency of {seen[p]}")
    out += [f"{p}: a package of {theirs[p]} is linked" for p in locked() if p in theirs]
    return out


# -- coverage --------------------------------------------------------------------------------------------

def tools():
    """What the numbers depend on besides the crates."""
    changed = corpus.git(bench.ROOT, "status", "--porcelain", "--", "tools/pare_contract", "llvm-plugin", "src", "tools/pare_bench/runtime_bench.py")
    return {"commit": corpus.git(bench.ROOT, "rev-parse", "HEAD"), "changed": bool(changed), "plugin": hashlib.sha256(Path(bench.plugin()).read_bytes()).hexdigest()}


def paradigms(scores, columns=bench.SHARES):
    """{paradigm: mean of its workloads}, and how many there are."""
    groups = {p: [r for w, r in scores.items() if CRATES[WORKLOADS[w]["crate"]]["paradigm"] == p] for p in PARADIGMS}
    return {p: {"workloads": len(rows), **{c: statistics.mean(r[c] for r in rows) for c in columns}} for p, rows in groups.items()}


def coverage(a):
    steps, start = {}, time.monotonic()

    def done(what):
        nonlocal start
        steps[what], start = round(time.monotonic() - start, 1), time.monotonic()
        print(f"{what}: {steps[what]} s", flush=True)

    names = bench.workloads(SPLIT)
    if not a.discover_only:
        bench.build(SPLIT, a.workers, a.lock)
        done("build")
        with ThreadPoolExecutor(a.workers) as pool:
            counted = dict(zip(names, pool.map(lambda w: bench.callgrind(SPLIT, w), names)))
        for w, (result, _) in counted.items():
            if a.lock:
                WORKLOADS[w]["result"] = result
            elif WORKLOADS[w]["result"] != result:
                raise SystemExit(f"{w}: computed {result}, the manifest expects {WORKLOADS[w]['result']}")
        if a.lock:
            MANIFEST["lock"] = (SOURCE / f"{SPLIT}.lock").read_text().splitlines()
            store()
        done("callgrind")
        bench.attribute(SPLIT, counted)
        done("attribute")
    profile = json.loads((OUT / SPLIT / "profile.json").read_text())
    if profile["inputs"] != bench.inputs(SPLIT):
        print("WARNING: the plugin, the crates or the workloads changed since they were profiled. Run without --discover-only.")
    rows, stats = bench.prove({SPLIT: profile}, a.workers, a.budget, a.min_share, a.fresh, True if a.use_scan else False if a.no_scan else None)
    done("prove")
    scores, left = bench.score(profile, rows)
    mean = bench.report(SPLIT, profile, rows, scores, left, 12 if a.show_hotspots else 0)
    results = {**tools(), "proofs": stats, "seconds": steps, "splits": {SPLIT: {"mean": mean, "paradigms": paradigms(scores), "workloads": scores}}}
    shown = (*bench.PLACES, *bench.EXPLAINED[::-1], "explained", *bench.WITHOUT, "fast+", "pieces+", "scalar")
    print(f"\n{'mean by paradigm':32}" + "".join(f"{'one law' if c == 'known' else c:>10}" for c in shown))
    for p, r in results["splits"][SPLIT]["paradigms"].items():
        print(f"{PARADIGMS[p]:32}" + "".join(f"{r[c]:10.1f}" for c in shown) + f"   {r['workloads']} workloads")
    print(f"\n{stats['regions']} different regions, {stats['proved_now']} proved now in {stats['wall']} s ({stats['cpu']} CPU s, {a.workers} workers), {stats['over_budget']} over the budget of {a.budget} s in some plug-in")
    (OUT / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    if a.against:
        bench.compare(json.loads(a.against.read_text()), results)


# -- the clock ---------------------------------------------------------------------------------------------

def compile_plain(arm, flags, env, jobs):
    """The same program without the plugin, in a directory of its own."""
    work = OUT / f"clock-{arm}"
    if work.exists():
        shutil.rmtree(work)
    (work / "bin/src").mkdir(parents=True)
    for crate in CRATES:
        bench.export(crate, work / "src" / crate)
    (work / "bin/src/main.rs").write_text(RUST, encoding="utf-8")
    (work / "bin/Cargo.toml").write_text(bench.cargo_toml(SPLIT))
    shutil.copy(SOURCE / f"{SPLIT}.lock", work / "bin/Cargo.lock")
    clean = {k: v for k, v in os.environ.items() if not k.startswith("PARE_") and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER")}
    r = subprocess.run(["cargo", "build", "--release", "--locked", f"-j{jobs}", "--target", bench.TRIPLE], cwd=work / "bin", capture_output=True, text=True, stdin=subprocess.DEVNULL,
                       env={**clean, "CARGO_TARGET_DIR": str(work / "target"), "CARGO_INCREMENTAL": "0", "RUSTFLAGS": f"{bench.FLAGS} {flags}".strip(), **env})
    if r.returncode:
        raise SystemExit(f"{arm}: build failed\n{r.stderr[-6000:]}")
    return work / "target" / bench.TRIPLE / "release/workloads", work / "src"


def time_one(program, name, rounds):
    """Nanoseconds of each round. A wrong result stops everything."""
    r = subprocess.run([program[0], name, program[1], str(rounds)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{name}: exit code {r.returncode}\n{r.stderr[-600:]}")
    if r.stdout.split() != [name, WORKLOADS[name]["result"]]:
        raise SystemExit(f"{name}: computed {r.stdout.strip()}, the manifest expects {WORKLOADS[name]['result']}. {program[0]}")
    return [int(x) for x in r.stderr.split()]


def wallclock(a):
    env = dict(x.split("=", 1) for x in a.env)
    prepare()
    arms = {"plain": compile_plain("plain", "", {}, a.workers)}
    if a.flags or env:
        arms["other"] = compile_plain("other", a.flags, env, a.workers)
    best = {arm: {w: [] for w in WORKLOADS} for arm in arms}
    for run in range(a.runs):  # one at a time, and the builds take turns in being first
        for w in WORKLOADS:
            for arm in list(arms)[::-1 if run % 2 else 1]:
                best[arm][w].append(min(time_one(arms[arm], w, a.rounds)[1:]))
    rows = {arm: {w: {"ms": statistics.median(t) / 1e6, "spread": 100 * (max(t) - min(t)) / statistics.median(t), "each_ms": [x / 1e6 for x in t]} for w, t in ws.items()} for arm, ws in best.items()}
    print(f"\nms: fastest of {a.rounds - 1} rounds, median of {a.runs} processes. spread: slowest against fastest process. Every result was the recorded one, bit by bit.")
    print(f"{'workload':20}{'ms':>9}{'spread':>9}" + (f"{'other':>9}{'spread':>9}{'time':>8}" if "other" in arms else ""))
    ratios = {}
    for w, r in rows["plain"].items():
        line = f"{w:20}{r['ms']:9.3f}{r['spread']:8.1f}%"
        if "other" in arms:
            o = rows["other"][w]
            ratios[w] = o["ms"] / r["ms"]
            line += f"{o['ms']:9.3f}{o['spread']:8.1f}%{ratios[w]:7.3f}x"
        print(line)
    if ratios:
        print(f"{'geometric mean':56}{statistics.geometric_mean(ratios.values()):7.3f}x")
    commit = corpus.git(bench.ROOT, "rev-parse", "HEAD")
    (OUT / "wallclock.json").write_text(json.dumps({"commit": commit, "flags": bench.FLAGS, "other": {"flags": a.flags, "env": env} if ratios else None, "runs": a.runs, "rounds": a.rounds, "arms": rows}, indent=1) + "\n")


def save(file):
    """Both modes in one file. Shape and names of the first are those of baseline.json, so --against reads it."""
    out = json.loads((OUT / "results.json").read_text())
    clock = OUT / "wallclock.json"
    if clock.exists():
        out["wallclock"] = json.loads(clock.read_text())
    file.write_text(json.dumps(out, indent=1) + "\n")


def isolate():
    """No core dumps, neither of this process nor of its children: on this machine they go through a pipe that can block for minutes.
    A limit of 1 is what the kernel reads as `do not even start the pipe`. The provers do the first part again for themselves (census.isolate)."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--budget", type=int, default=20)
    p.add_argument("--min-share", type=float, default=0.1)
    p.add_argument("--runs", type=int, default=11)
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--against", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--flags", default="")
    p.add_argument("--env", action="append", default=[], metavar="K=V")
    for flag in ("--check", "--fetch", "--wallclock", "--discover-only", "--fresh", "--lock", "--use-scan", "--no-scan", "--show-hotspots"):
        p.add_argument(flag, action="store_true")
    a = p.parse_args(argv)
    if a.rounds < 2:
        p.error("the first round is not counted, so there have to be two")
    isolate()
    if a.fetch:
        corpus.CRATES = CRATES  # nothing of the other splits
        corpus.fetch()
        corpus.CRATES = {**EARLIER, **CRATES}
    if a.check or a.fetch:
        bad = problems()
        print("\n".join(bad) or f"no problems: {len(CRATES)} crates, {len(WORKLOADS)} workloads")
        return bool(bad)
    if a.save:
        return save(a.save)
    prepare()
    (wallclock if a.wallclock else coverage)(a)
    changed = [c for c in CRATES if corpus.dirty(c)]
    print("checkouts with changes:", changed or "none")
    return bool(changed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
