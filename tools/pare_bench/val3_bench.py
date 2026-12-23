#!/usr/bin/env python3
"""The second blind benchmark: 19 crates that nobody has looked at while working on Pare. Val-2 was the first, and Wave B has opened it.

    python3 -B tools/pare_bench/val3_bench.py                  how much of what they execute is described and explained?
    python3 -B tools/pare_bench/val3_bench.py --wallclock      how fast do they run, and is every result still the same?
    python3 -B tools/pare_bench/val3_bench.py --x86 --hints    what do both optimizations of layer 2 gain here, without any profile?
    python3 -B tools/pare_bench/val3_bench.py --check          are the crates pinned, clean, free of x86 code and new?
    python3 -B tools/pare_bench/val3_bench.py --fetch          clone what is missing, at the pinned commits

Coverage and clock are those of `val2_bench.py`, so that both splits are measured by the same code. This file brings other crates and
workloads, compares them with Val-2 as well, and hands them to layer 2. All options of val2_bench.py work here too:

    --discover-only, --budget S, --min-share P, --fresh, --use-scan, --no-scan, --against FILE, --lock, --save FILE
    --flags="...", --env K=V, --runs N     for a second build with --wallclock
    --show-hotspots   also name the functions that are not explained. THIS SPENDS THE SPLIT, see below.
    --workers N       at most N provers, profilers and compiler jobs. 2 here, because this processor makes mistakes under load
    --rounds N        rounds per process with --wallclock (11), rounds per workload with --x86 (9) and --hints (20)

Layer 2 has its own programs, and they do all the work. Only their list of splits does not contain this one, so it is added on the way:

    --x86             tools/pare_opt_x86/bench_x86.py --blind: plain, safe and all. Results in target/pare-opt-x86/val3/results.json
    --hints           tools/pare_opt_hints/bench_hints.py: record, plan, arms, check, count, time. target/pare-opt-hints/bench/val3/results.json
    --steps S         for --x86: build,time or one of them

HOW THIS STAYS BLIND. Names of functions that are not explained are neither printed nor written to a file unless asked for. Whoever
works on discovery or on an optimization may read the means. They should not read the workloads below, `val3_manifest.json`, or anything
in val3_targets/. The tables by workload of --x86 and --hints are for whoever judges the result, not for whoever builds the next version.
"""
import argparse
import importlib.util
import json
import sys
import tomllib
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLIT = "val3"
FILE = HERE / "val3_manifest.json"
MANIFEST = json.loads(FILE.read_text(encoding="utf-8"))
CRATES, WORKLOADS = MANIFEST["crates"], MANIFEST["workloads"]

RUST = r'''// Written by val3_bench.py. Every entry point is one function `work_<name>`: what it executes is what is measured.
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

/// Every page of a file, as for finding pages that occur twice.
#[inline(never)]
fn work_city_pages(data: &[u8]) -> u64 {
    let mut acc = 0;
    for page in black_box(data).chunks(4096) {
        let h = naive_cityhash::cityhash128(page);
        acc = mix(mix(acc, h.lo), h.hi);
        acc = mix(acc, naive_cityhash::cityhash64(page));
    }
    acc
}

/// Words, as for the keys of a hash table.
#[inline(never)]
fn work_city_words(words: &[&str]) -> u64 {
    let mut acc = 0;
    for w in black_box(words) {
        acc = mix(acc, naive_cityhash::cityhash64_with_seed(w.as_bytes(), 7));
    }
    acc
}

/// The three widths where they are used: frames of a serial line, packets, blocks of a file system.
#[inline(never)]
fn work_fletcher(bytes: &[u8], halves: &[u16], words: &[u32]) -> u64 {
    let (bytes, halves, words) = black_box((bytes, halves, words));
    let mut acc = 0;
    for frame in bytes.chunks(256) {
        acc = mix(acc, fletcher::calc_fletcher16(frame) as u64);
    }
    for packet in halves.chunks(730) {
        acc = mix(acc, fletcher::calc_fletcher32(packet) as u64);
    }
    for block in words.chunks(1024) {
        acc = mix(acc, fletcher::calc_fletcher64(block));
    }
    acc
}

#[inline(never)]
fn work_ascon(messages: &[&[u8]]) -> Vec<[u8; 80]> {
    use ascon_hash::{AsconHash256, AsconXof128, Digest, ExtendableOutput};
    let mut out = Vec::with_capacity(messages.len());
    for m in black_box(messages) {
        let mut one = [0; 80];
        one[..32].copy_from_slice(&AsconHash256::digest(m));
        AsconXof128::digest_xof(m, &mut one[32..]);
        out.push(one);
    }
    out
}

// -- floating point

/// A concert hall: comb and all-pass filters over a stereo recording.
#[inline(never)]
fn work_reverb_hall(mut hall: freeverb::Freeverb<f32>, samples: &[(f32, f32)], out: &mut [(f32, f32)]) {
    for (s, o) in black_box(samples).iter().zip(out) {
        *o = hall.tick(*s);
    }
}

/// A plate that is turned down and then frozen while the music goes on, in double precision.
#[inline(never)]
fn work_reverb_plate(mut plate: freeverb::Freeverb<f64>, blocks: &[Vec<(f64, f64)>], out: &mut Vec<(f64, f64)>) {
    let blocks = black_box(blocks);
    for (i, block) in blocks.iter().enumerate() {
        let done = i as f64 / blocks.len() as f64;
        plate.set_dampening(0.2 + 0.6 * done);
        plate.set_width(1.0 - 0.5 * done);
        plate.set_freeze(i + 2 > blocks.len());
        out.extend(block.iter().map(|s| plate.tick(*s)));
    }
}

#[inline(never)]
fn work_delaunay(points: &[delaunator::Point]) -> delaunator::Triangulation {
    delaunator::triangulate(black_box(points))
}

/// A height map: simplex noise in five octaves.
#[inline(never)]
fn work_terrain(noise: &fastnoise_lite::FastNoiseLite, side: usize, out: &mut [f32]) {
    for (y, row) in black_box(out).chunks_exact_mut(side).enumerate() {
        for (x, h) in row.iter_mut().enumerate() {
            *h = noise.get_noise_2d(x as f32 * 1.5, y as f32 * 1.5);
        }
    }
}

/// Rock with veins: cells and Perlin noise in three dimensions.
#[inline(never)]
fn work_caves(cells: &fastnoise_lite::FastNoiseLite, veins: &fastnoise_lite::FastNoiseLite, side: usize, out: &mut [f32]) {
    for (i, v) in black_box(out).iter_mut().enumerate() {
        let (x, y, z) = ((i % side) as f32, (i / side % side) as f32, (i / side / side) as f32);
        *v = cells.get_noise_3d(x, y, z) + 0.5 * veins.get_noise_3d(x, y, z);
    }
}

// -- compression

type Window = lzss::Lzss<10, 4, 0x20, { 1 << 10 }, { 2 << 10 }>;

#[inline(never)]
fn work_lzss_compress(data: &[u8]) -> Vec<u8> {
    lzss_packed(black_box(data))
}

fn lzss_packed(data: &[u8]) -> Vec<u8> {
    Window::compress_stack(lzss::SliceReader::new(data), lzss::VecWriter::with_capacity(data.len())).unwrap()
}

#[inline(never)]
fn work_lzss_decompress(data: &[u8], n: usize) -> Vec<u8> {
    let mut out = vec![0; n];
    let n = Window::decompress_stack(lzss::SliceReader::new(black_box(data)), lzss::SliceWriter::new(&mut out)).unwrap();
    out.truncate(n);
    out
}

/// Arithmetic coding with a model that learns while it reads.
#[inline(never)]
fn work_arith_encode(text: &[u8]) -> Vec<u8> {
    arith_coded(black_box(text))
}

fn arith_coded(text: &[u8]) -> Vec<u8> {
    use arcode::{bitbit::BitWriter, ArithmeticEncoder, EOFKind, Model};
    let mut model = Model::builder().num_bits(8).eof(EOFKind::EndAddOne).build();
    let mut out = Vec::new();
    let mut bits = BitWriter::new(&mut out);
    let mut encoder = ArithmeticEncoder::new(48);
    for b in text {
        encoder.encode(*b as u32, &model, &mut bits).unwrap();
        model.update_symbol(*b as u32);
    }
    encoder.encode(model.eof(), &model, &mut bits).unwrap();
    encoder.finish_encode(&mut bits).unwrap();
    bits.pad_to_byte().unwrap();
    out
}

#[inline(never)]
fn work_arith_decode(bytes: &[u8]) -> Vec<u8> {
    use arcode::{bitbit::{BitReader, MSB}, ArithmeticDecoder, EOFKind, Model};
    let mut model = Model::builder().num_bits(8).eof(EOFKind::EndAddOne).build();
    let mut bits = BitReader::<_, MSB>::new(black_box(bytes));
    let mut decoder = ArithmeticDecoder::new(48);
    let mut out = Vec::new();
    while !decoder.finished() {
        let symbol = decoder.decode(&model, &mut bits).unwrap();
        model.update_symbol(symbol);
        out.push(symbol as u8);
    }
    out.pop(); // the end mark
    out
}

/// Its three levels, one after the other.
#[inline(never)]
fn work_density_compress(data: &[u8]) -> [Vec<u8>; 3] {
    density_coded(black_box(data))
}

fn density_coded(data: &[u8]) -> [Vec<u8>; 3] {
    use density_rs::{algorithms::{chameleon::chameleon::Chameleon, cheetah::cheetah::Cheetah, lion::lion::Lion}, codec::codec::Codec};
    let mut out = [vec![0; Chameleon::safe_encode_buffer_size(data.len())], vec![0; Cheetah::safe_encode_buffer_size(data.len())], vec![0; Lion::safe_encode_buffer_size(data.len())]];
    let n = [Chameleon::encode(data, &mut out[0]).unwrap(), Cheetah::encode(data, &mut out[1]).unwrap(), Lion::encode(data, &mut out[2]).unwrap()];
    for (o, n) in out.iter_mut().zip(n) {
        o.truncate(n);
    }
    out
}

#[inline(never)]
fn work_density_decompress(packed: &[Vec<u8>; 3], n: usize) -> [Vec<u8>; 3] {
    use density_rs::algorithms::{chameleon::chameleon::Chameleon, cheetah::cheetah::Cheetah, lion::lion::Lion};
    let packed = black_box(packed);
    let mut out = [vec![0; n], vec![0; n], vec![0; n]];
    let n = [Chameleon::decode(&packed[0], &mut out[0]).unwrap(), Cheetah::decode(&packed[1], &mut out[1]).unwrap(), Lion::decode(&packed[2], &mut out[2]).unwrap()];
    for (o, n) in out.iter_mut().zip(n) {
        o.truncate(n);
    }
    out
}

// -- parsers and serializers

#[inline(never)]
fn work_djot(documents: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(documents.len());
    for d in black_box(documents) {
        out.push(jotdown::html::render_to_string(jotdown::Parser::new(d)));
    }
    out
}

#[inline(never)]
fn work_bencode_encode(values: &[bendy::value::Value<'static>]) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(values.len());
    for v in black_box(values) {
        out.push(bencode(v));
    }
    out
}

/// A `Value` does not say how deep it is, so the limit has to be set by hand.
fn bencode(v: &bendy::value::Value) -> Vec<u8> {
    let mut encoder = bendy::encoding::Encoder::new().with_max_depth(8);
    encoder.emit(v).unwrap();
    encoder.get_output().unwrap()
}

#[inline(never)]
fn work_bencode_decode(messages: &[Vec<u8>]) -> Vec<bendy::value::Value<'static>> {
    use bendy::decoding::{Decoder, FromBencode};
    let mut out = Vec::with_capacity(messages.len());
    for m in black_box(messages) {
        let mut decoder = Decoder::new(m).with_max_depth(8);
        out.push(bendy::value::Value::decode_bencode_object(decoder.next_object().unwrap().unwrap()).unwrap());
    }
    out
}

/// The cells of a sheet when it is opened: each formula is parsed, compiled and computed once.
#[inline(never)]
fn work_formula_compile(formulas: &[String]) -> Vec<f64> {
    use fasteval::{Compiler, Evaler};
    let parser = fasteval::Parser::new();
    let mut slab = fasteval::Slab::with_capacity(1024);
    let mut names = variables(&[3.5, 120.0, 0.19, 7.0]);
    let mut out = Vec::with_capacity(formulas.len());
    for f in black_box(formulas) {
        slab.clear();
        let compiled = parser.parse(f, &mut slab.ps).unwrap().from(&slab.ps).compile(&slab.ps, &mut slab.cs);
        out.push(compiled.eval(&slab, &mut names).unwrap());
    }
    out
}

/// A few formulas on every row of a table.
#[inline(never)]
fn work_formula_eval(formulas: &[(fasteval::Instruction, fasteval::Slab)], rows: &[[f64; 4]]) -> Vec<f64> {
    use fasteval::Evaler;
    let mut out = Vec::with_capacity(formulas.len() * rows.len());
    for row in black_box(rows) {
        let mut names = variables(row);
        for (f, slab) in formulas {
            out.push(f.eval(slab, &mut names).unwrap());
        }
    }
    out
}

fn variables(row: &[f64; 4]) -> impl FnMut(&str, Vec<f64>) -> Option<f64> + '_ {
    |name, _| match name {
        "price" => Some(row[0]),
        "amount" => Some(row[1]),
        "tax" => Some(row[2]),
        "days" => Some(row[3]),
        _ => None,
    }
}

struct Page {
    links: Vec<(String, String)>,
    titles: Vec<String>,
    nodes: usize,
}

/// What a crawler does with a page: links with their text, and titles.
#[inline(never)]
fn work_html(pages: &[String]) -> Vec<Page> {
    let mut out = Vec::with_capacity(pages.len());
    for p in black_box(pages) {
        let dom = tl::parse(p, tl::ParserOptions::default()).unwrap();
        let mut page = Page { links: Vec::new(), titles: Vec::new(), nodes: dom.nodes().len() };
        for a in dom.query_selector("a[href]").unwrap() {
            let tag = a.get(dom.parser()).unwrap().as_tag().unwrap();
            page.links.push((tag.attributes().get("href").flatten().unwrap().as_utf8_str().into_owned(), tag.inner_text(dom.parser()).into_owned()));
        }
        for t in dom.query_selector("h2.title").unwrap() {
            page.titles.push(t.get(dom.parser()).unwrap().inner_text(dom.parser()).into_owned());
        }
        out.push(page);
    }
    out
}

// -- text

/// Keys and addresses, there and back.
#[inline(never)]
fn work_base58(keys: &[Vec<u8>]) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::with_capacity(keys.len());
    for k in black_box(keys) {
        let text = bs58::encode(k).into_string();
        let back = bs58::decode(&text).into_vec().unwrap();
        out.push((text, back));
    }
    out
}

/// "Did you mean ...?" by two measures: the best of all words for each.
#[inline(never)]
fn work_fuzzy_words(wrong: &[String], words: &[&str]) -> Vec<(usize, f64, usize, f64)> {
    let mut out = Vec::with_capacity(wrong.len());
    for w in black_box(wrong) {
        let ratio = rapidfuzz::fuzz::RatioBatchComparator::new(w.bytes());
        let winkler = rapidfuzz::distance::jaro_winkler::BatchComparator::new(w.bytes());
        let mut best = (0, 0.0, 0, 0.0);
        for (i, word) in words.iter().enumerate() {
            let (a, b) = (ratio.similarity(word.bytes()), winkler.similarity(word.bytes()));
            if a > best.1 {
                (best.0, best.1) = (i, a);
            }
            if b > best.3 {
                (best.2, best.3) = (i, b);
            }
        }
        out.push(best);
    }
    out
}

/// How far is each part of a text from its next version?
#[inline(never)]
fn work_levenshtein(old: &[String], new: &[String]) -> Vec<usize> {
    let mut out = Vec::with_capacity(old.len());
    for (a, b) in black_box(old).iter().zip(new) {
        out.push(rapidfuzz::distance::levenshtein::distance(a.bytes(), b.bytes()));
    }
    out
}

#[inline(never)]
fn work_stem_english<'a>(words: &[&'a str]) -> Vec<std::borrow::Cow<'a, str>> {
    let stemmer = rust_stemmers::Stemmer::create(rust_stemmers::Algorithm::English);
    let mut out = Vec::with_capacity(words.len());
    for w in black_box(words) {
        out.push(stemmer.stem(w));
    }
    out
}

#[inline(never)]
fn work_stem_russian<'a>(words: &[&'a str]) -> Vec<std::borrow::Cow<'a, str>> {
    let stemmer = rust_stemmers::Stemmer::create(rust_stemmers::Algorithm::Russian);
    let mut out = Vec::with_capacity(words.len());
    for w in black_box(words) {
        out.push(stemmer.stem(w));
    }
    out
}

// -- images, audio and binary formats

#[inline(never)]
fn work_qr_codes(texts: &[String]) -> Vec<qrcodegen::QrCode> {
    let mut out = Vec::with_capacity(texts.len());
    for t in black_box(texts) {
        out.push(qrcodegen::QrCode::encode_text(t, qrcodegen::QrCodeEcc::Medium).unwrap());
    }
    out
}

/// Blocks of 1,024 samples, as they come from a microphone.
#[inline(never)]
fn work_adpcm_encode(samples: &[i16], out: &mut [u8]) -> usize {
    let mut encoder = adpcm::Encoder::new();
    let mut n = 0;
    for block in black_box(samples).chunks(1024) {
        n += encoder.encode(block, &mut out[n..]);
    }
    n
}

#[inline(never)]
fn work_adpcm_decode(bytes: &[u8], out: &mut [i16]) -> usize {
    let mut decoder = adpcm::Decoder::new();
    let mut n = 0;
    for block in black_box(bytes).chunks(512) {
        n += decoder.decode(block, &mut out[n..]);
    }
    n
}

/// The parts of an X.509 certificate.
#[derive(PartialEq, Debug)]
struct Certificate {
    serial: Vec<u8>,
    names: [Vec<(yasna::models::ObjectIdentifier, String)>; 2],
    from: Vec<u8>,
    to: Vec<u8>,
    key: Vec<u8>,
    extensions: Vec<(yasna::models::ObjectIdentifier, bool, Vec<u8>)>,
}

#[inline(never)]
fn work_der_write(certificates: &[Certificate]) -> Vec<Vec<u8>> {
    let rsa = yasna::models::ObjectIdentifier::from_slice(&[1, 2, 840, 113549, 1, 1, 1]);
    let mut out = Vec::with_capacity(certificates.len());
    for c in black_box(certificates) {
        out.push(der(c, &rsa));
    }
    out
}

fn der(c: &Certificate, rsa: &yasna::models::ObjectIdentifier) -> Vec<u8> {
    use yasna::{models::TaggedDerValue, tags::TAG_UTCTIME, Tag};
    yasna::construct_der(|w| {
        w.write_sequence(|w| {
            w.next().write_tagged(Tag::context(0), |w| w.write_u8(2));
            w.next().write_bigint_bytes(&c.serial, true);
            for name in &c.names {
                w.next().write_sequence_of(|w| {
                    for (kind, text) in name {
                        w.next().write_set(|w| {
                            w.next().write_sequence(|w| {
                                w.next().write_oid(kind);
                                w.next().write_utf8_string(text);
                            })
                        });
                    }
                });
            }
            w.next().write_sequence(|w| {
                w.next().write_tagged_der(&TaggedDerValue::from_tag_and_bytes(TAG_UTCTIME, c.from.clone()));
                w.next().write_tagged_der(&TaggedDerValue::from_tag_and_bytes(TAG_UTCTIME, c.to.clone()));
            });
            w.next().write_sequence(|w| {
                w.next().write_oid(rsa);
                w.next().write_bitvec_bytes(&c.key, c.key.len() * 8);
            });
            w.next().write_tagged(Tag::context(3), |w| {
                w.write_sequence_of(|w| {
                    for (kind, critical, value) in &c.extensions {
                        w.next().write_sequence(|w| {
                            w.next().write_oid(kind);
                            if *critical {
                                w.next().write_bool(true);
                            }
                            w.next().write_bytes(value);
                        });
                    }
                })
            });
        })
    })
}

#[inline(never)]
fn work_der_read(files: &[Vec<u8>]) -> Vec<Certificate> {
    let mut out = Vec::with_capacity(files.len());
    for f in black_box(files) {
        out.push(certificate(f).unwrap());
    }
    out
}

fn certificate(file: &[u8]) -> yasna::ASN1Result<Certificate> {
    use yasna::Tag;
    yasna::parse_der(file, |r| {
        r.read_sequence(|r| {
            r.next().read_tagged(Tag::context(0), |r| r.read_u8())?;
            let (serial, _) = r.next().read_bigint_bytes()?;
            let mut names = [Vec::new(), Vec::new()];
            for name in &mut names {
                *name = r.next().collect_sequence_of(|r| r.read_set(|r| r.next(&[yasna::tags::TAG_SEQUENCE])?.read_sequence(|r| Ok((r.next().read_oid()?, r.next().read_utf8string()?)))))?;
            }
            let (from, to) = r.next().read_sequence(|r| Ok((r.next().read_tagged_der()?.value().to_vec(), r.next().read_tagged_der()?.value().to_vec())))?;
            let key = r.next().read_sequence(|r| {
                r.next().read_oid()?;
                Ok(r.next().read_bitvec_bytes()?.0)
            })?;
            let extensions = r.next().read_tagged(Tag::context(3), |r| r.collect_sequence_of(|r| r.read_sequence(|r| Ok((r.next().read_oid()?, r.read_default(false, |r| r.read_bool())?, r.next().read_bytes()?)))))?;
            Ok(Certificate { serial, names, from, to, key, extensions })
        })
    })
}

// -- inputs

/// Sentences of real words.
fn prose(n: &mut Numbers, words: &[&str], count: usize) -> String {
    let mut text = String::new();
    for i in 0..count {
        let w = n.pick(words);
        text += &match n.below(24) {
            0 => format!("*{w}* "),
            1 => format!("_{w} {}_ ", n.pick(words)),
            2 => format!("`{w}()` "),
            3 => format!("[{w}](https://example.org/{w}/{i}) "),
            4 => format!("{w}, "),
            5 => format!("{w}. "),
            6 => format!("\"{w}\" -- "),
            7 if i % 5 == 0 => format!("{w}[^n{}] ", n.below(3)),
            _ => format!("{w} "),
        };
    }
    text.trim_end().to_string() + "."
}

/// A chapter of a manual, with everything that people use: lists, tables, code, quotes, footnotes, attributes.
fn chapter(n: &mut Numbers, words: &[&str]) -> String {
    let mut text = format!("# {} {}\n\n{}\n", n.pick(words), n.pick(words), prose(n, words, 40));
    for i in 0..10 {
        text += "\n";
        match n.below(8) {
            0 => (0..5).for_each(|k| text += &format!("{}. {}\n", k + 1, prose(n, words, 9))),
            1 => (0..6).for_each(|_| text += &format!("- {}\n", prose(n, words, 7))),
            2 => (0..5).for_each(|k| text += &format!("{}| {} | {} | {} |\n", if k == 1 { "|---|:-:|--:|\n" } else { "" }, n.pick(words), n.below(1000), n.pick(words))),
            3 => text += &format!("``` rust\nfn {}(x: u32) -> u32 {{\n    x * {} + 1\n}}\n```\n", n.pick(words), n.below(100)),
            4 => text += &format!("> {}\n> {}\n", prose(n, words, 12), prose(n, words, 8)),
            5 => text += &format!("{{#s{i} .note key=\"{}\"}}\n## {}\n\n{}\n", n.pick(words), prose(n, words, 3), prose(n, words, 30)),
            _ => text += &format!("{}\n{}\n", prose(n, words, 14), prose(n, words, 22)),
        }
    }
    (0..3).for_each(|k| text += &format!("\n[^n{k}]: {}\n", prose(n, words, 8)));
    text
}

/// A page of a shop or a newspaper: a menu, many boxes, a table, a script.
fn web_page(n: &mut Numbers, words: &[&str]) -> String {
    let mut text = String::from("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<title>News</title>\n<link rel=\"stylesheet\" href=\"/main.css\">\n<script>var page = { id: 7, tags: [1, 2] };</script>\n</head>\n<body class=\"front wide\">\n<ul id=\"menu\">\n");
    (0..8).for_each(|_| text += &format!("  <li><a href=\"/{}\" class=\"nav\">{}</a></li>\n", n.pick(words), n.pick(words)));
    text += "</ul>\n<!-- articles -->\n";
    for i in 0..30 {
        text += &format!("<div class=\"box {}\" id=\"a{i}\" data-rank=\"{}\">\n  <h2 class=\"title\">{} <em>{}</em></h2>\n  <img src=\"/img/{i}.jpg\" alt=\"\" width=640>\n", n.pick(&["left", "right", "top"]), n.below(100), n.pick(words), n.pick(words));
        for _ in 0..1 + n.below(3) {
            text += "  <p>";
            (0..12 + n.below(20)).for_each(|_| text += &format!("{} ", n.pick(words)));
            text += &format!("&amp; <a href=\"https://example.org/{}?id={}\">{} <b>{}</b></a><br></p>\n", n.pick(words), n.below(9999), n.pick(words), n.pick(words));
        }
        text += "</div>\n";
    }
    text += "<table>\n";
    (0..12).for_each(|_| text += &format!("<tr><td>{}</td><td align=\"right\">{}</td></tr>\n", n.pick(words), n.below(100_000)));
    text + "</table>\n</body>\n</html>\n"
}

/// What peers of a file sharing network send: questions, answers with addresses, descriptions of shared folders.
fn peers(n: &mut Numbers, words: &[&str]) -> Vec<bendy::value::Value<'static>> {
    use bendy::value::Value::{self, Bytes, Dict, Integer, List};
    let text = |s: &str| Bytes(s.as_bytes().to_vec().into());
    let random = |n: &mut Numbers, count: usize| Bytes((0..count).map(|_| n.next() as u8).collect::<Vec<u8>>().into());
    let dict = |all: Vec<(&str, Value<'static>)>| Dict(all.into_iter().map(|(k, v)| (k.as_bytes().to_vec().into(), v)).collect());
    (0..900)
        .map(|i| match i % 6 {
            0 | 1 | 2 => dict(vec![("a", dict(vec![("id", random(n, 20)), ("info_hash", random(n, 20)), ("port", Integer(n.below(65536) as i64)), ("implied_port", Integer(n.below(2) as i64))])), ("q", text(n.pick(&["get_peers", "ping", "announce_peer", "find_node"]))), ("t", random(n, 2)), ("y", text("q"))]),
            3 | 4 => dict(vec![("r", dict(vec![("id", random(n, 20)), ("token", random(n, 8)), ("values", List((0..n.below(30)).map(|_| random(n, 6)).collect()))])), ("t", random(n, 2)), ("y", text("r"))]),
            _ => {
                let files = (0..1 + n.below(25)).map(|_| dict(vec![("length", Integer(n.below(1 << 32) as i64)), ("path", List(vec![text(n.pick(words)), text(&format!("{}.txt", n.pick(words)))]))])).collect();
                dict(vec![("announce", text("udp://tracker.example.org:6969")), ("creation date", Integer(1_700_000_000 + i)), ("info", dict(vec![("files", List(files)), ("name", text(n.pick(words))), ("piece length", Integer(1 << 18)), ("pieces", random(n, 400))]))])
            }
        })
        .collect()
}

/// Formulas as in a price list. No powers and no logarithms, those would come from the C library.
fn formulas(n: &mut Numbers, count: usize) -> Vec<String> {
    fn part(n: &mut Numbers, depth: u64) -> String {
        match n.below(if depth == 0 { 4 } else { 11 }) {
            0 => format!("{}", n.below(1000)),
            1 => format!("{}.{:02}", n.below(100), n.below(100)),
            2 | 3 => n.pick(&["price", "amount", "tax", "days"]).to_string(),
            4 | 5 => format!("({} + {})", part(n, depth - 1), part(n, depth - 1)),
            6 | 7 => format!("{} * {}", part(n, depth - 1), part(n, depth - 1)),
            8 => format!("max({}, {}, {})", part(n, depth - 1), part(n, depth - 1), part(n, depth - 1)),
            9 => format!("({} - {}) / ({} + 1.5K)", part(n, depth - 1), part(n, depth - 1), n.below(50)),
            _ => format!("(({} > {}) && {} || abs(-{}))", part(n, depth - 1), part(n, depth - 1), part(n, depth - 1), part(n, depth - 1)),
        }
    }
    (0..count).map(|_| format!("{} + {}", part(n, 4), part(n, 3))).collect()
}

fn certificates(n: &mut Numbers, words: &[&str]) -> Vec<Certificate> {
    let oid = yasna::models::ObjectIdentifier::from_slice;
    let mut random = |count: usize, first: u8| (0..count).map(|i| if i == 0 { first } else { n.next() as u8 }).collect::<Vec<u8>>();
    let secrets: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..600).map(|i| (random(16, 0x41), random(270 - i % 3 * 64, 0x30), random(20, 4))).collect();
    secrets
        .into_iter()
        .map(|(serial, key, id)| {
            let mut name = || vec![(oid(&[2, 5, 4, 6]), n.pick(&["DE", "FR", "US", "JP"]).to_string()), (oid(&[2, 5, 4, 10]), format!("{} {} Ltd.", n.pick(words), n.pick(words))), (oid(&[2, 5, 4, 3]), format!("{}.example.org", n.pick(words)))];
            let names = [name(), name()];
            let mut day = |year: u64| format!("{:02}{:02}{:02}120000Z", year, 1 + n.below(12), 1 + n.below(28)).into_bytes();
            let extensions = vec![(oid(&[2, 5, 29, 14]), false, id.clone()), (oid(&[2, 5, 29, 35]), false, id), (oid(&[2, 5, 29, 19]), true, vec![0x30, 0]), (oid(&[2, 5, 29, 15]), true, vec![3, 2, 5, 0xa0]), (oid(&[1, 3, 6, 1, 5, 5, 7, 1, 1]), false, serial.repeat(5))];
            Certificate { serial, names, from: day(24), to: day(26), key, extensions }
        })
        .collect()
}

/// The recording again and again, each time as loud as somebody speaks who turns away and back, with the noise of a room.
fn recording(wav: &[u8], times: i32) -> Vec<i16> {
    let mut n = Numbers(0x2545f4914f6cdd1d);
    let once: Vec<i32> = wav[44..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as i32).collect();
    (0..times).flat_map(|t| once.iter().map(move |s| s * (3 + t % 6) / 6)).map(|s| (s + n.below(24) as i32 - 12).clamp(-32768, 32767) as i16).collect()
}

/// The same voice on both channels, a little later on the right.
fn stereo(samples: &[i16]) -> impl Iterator<Item = (f64, f64)> + '_ {
    samples[400..].iter().zip(samples).map(|(l, r)| (*l as f64 / 32768.0, *r as f64 / 32768.0))
}

/// The next version of a text: some lines gone, some new, some words changed.
fn edited(n: &mut Numbers, text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        match n.below(12) {
            0 => {}
            1 => out += &format!("{line}\n    // TODO: find out whether this is still needed\n"),
            2 => out += &format!("{}\n", line.replace("self", "this").replace("let ", "const ")),
            _ => out += &format!("{line}\n"),
        }
    }
    out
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
    let lines = |file: &str| -> Vec<&'static str> { String::from_utf8(read(file)).unwrap().leak().lines().collect() };
    // Real text: 600 KB of Rust.
    let text = || -> &'static str {
        let files = ["fastnoise-lite/Rust/src/lib.rs", "rapidfuzz/src/distance/levenshtein.rs", "yasna/src/reader/mod.rs", "jotdown/src/lib.rs", "jotdown/src/block.rs", "jotdown/src/inline.rs", "fasteval/src/parser.rs", "fasteval/src/compiler.rs", "qrcodegen/rust/src/lib.rs"];
        files.map(|f| String::from_utf8(read(f)).unwrap()).concat().leak()
    };
    // The same and a photograph, which cannot be made smaller.
    let archive = |bytes: usize| [&text().as_bytes()[..bytes], &read("fasteval/examples/scientific-microwave-ti-mw-83-plus.jpg")[..bytes / 5]].concat();
    // Words that have more than two letters.
    let words = || -> Vec<&'static str> { lines("rust-stemmers/test_data/voc_en.txt").into_iter().filter(|w| w.len() > 2 && w.bytes().all(|b| b.is_ascii_lowercase())).collect() };
    let mut n = Numbers(0x2545f4914f6cdd1d);
    let mut random = |bytes: usize| (0..bytes / 8).flat_map(|_| n.next().to_le_bytes()).collect::<Vec<u8>>();
    let mut n = Numbers(0x9e3779b97f4a7c15);
    let all = |d: &mut Digest, out: &Vec<Vec<u8>>| out.iter().for_each(|x| d.bytes(x));

    let res = match name {
        "city_pages" => { let d = random(6 << 20); measure(rounds, || work_city_pages(&d), |d, x| d.number(*x)) }
        "city_words" => { let w: Vec<&str> = text().split_whitespace().chain(words()).collect(); measure(rounds, || work_city_words(&w), |d, x| d.number(*x)) }
        "fletcher" => {
            let b = random(1 << 20);
            let halves: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            let words: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            measure(rounds, || work_fletcher(&b, &halves, &words), |d, x| d.number(*x))
        }
        "ascon" => { let t = &text().as_bytes()[..48 << 10]; let m: Vec<&[u8]> = t.chunks(1000).chain(t.chunks(64).take(100)).collect(); measure(rounds, || work_ascon(&m), |d, x| x.iter().for_each(|x| d.bytes(x))) }
        "reverb_hall" => {
            let samples: Vec<(f32, f32)> = stereo(&recording(&read("adpcm/tests/data/hello.wav"), 24)).take(66_150).map(|s| (s.0 as f32, s.1 as f32)).collect();
            let hall = || { let mut h = freeverb::Freeverb::<f32>::new(44_100); h.set_room_size(0.9); h.set_dampening(0.3); h.set_dry(0.6); h };
            measure(rounds, || { let mut out = vec![(0f32, 0f32); samples.len()]; work_reverb_hall(hall(), &samples, &mut out); out }, |d, x| x.iter().for_each(|x| { d.number(x.0.to_bits() as u64); d.number(x.1.to_bits() as u64) }))
        }
        "reverb_plate" => {
            let blocks: Vec<Vec<(f64, f64)>> = stereo(&recording(&read("adpcm/tests/data/hello.wav"), 24)).take(49_152).collect::<Vec<_>>().chunks(512).map(|b| b.to_vec()).collect();
            measure(rounds, || { let mut out = Vec::with_capacity(blocks.len() * 256); work_reverb_plate(freeverb::Freeverb::<f64>::new(48_000), &blocks, &mut out); out }, |d, x| x.iter().for_each(|x| { d.number(x.0.to_bits()); d.number(x.1.to_bits()) }))
        }
        "delaunay" => {
            // Towns: most of the points are close to one of 40 centres.
            let centres: Vec<(f64, f64)> = (0..40).map(|_| (n.below(1_000_000) as f64 / 100.0, n.below(1_000_000) as f64 / 100.0)).collect();
            let p: Vec<delaunator::Point> = (0..6000).map(|i| { let (x, y) = if i % 4 == 0 { (0.0, 0.0) } else { centres[i % 40] }; let far = if i % 4 == 0 { 1_000_000 } else { 60_000 }; delaunator::Point { x: x + n.below(far) as f64 / 100.0, y: y + n.below(far) as f64 / 100.0 } }).collect();
            measure(rounds, || work_delaunay(&p), |d, x| { assert_eq!(x.triangles.len(), x.halfedges.len()); [&x.triangles, &x.halfedges, &x.hull].iter().for_each(|v| v.iter().for_each(|x| d.number(*x as u64))) })
        }
        "terrain" => {
            use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};
            let mut noise = FastNoiseLite::with_seed(1337);
            noise.set_noise_type(Some(NoiseType::OpenSimplex2));
            noise.set_fractal_type(Some(FractalType::FBm));
            noise.set_fractal_octaves(Some(5));
            measure(rounds, || { let mut out = vec![0f32; 160 * 160]; work_terrain(&noise, 160, &mut out); out }, |d, x| x.iter().for_each(|x| d.number(x.to_bits() as u64)))
        }
        "caves" => {
            use fastnoise_lite::{CellularDistanceFunction, CellularReturnType, FastNoiseLite, NoiseType};
            let (mut cells, mut veins) = (FastNoiseLite::with_seed(7), FastNoiseLite::with_seed(8));
            cells.set_noise_type(Some(NoiseType::Cellular));
            cells.set_cellular_distance_function(Some(CellularDistanceFunction::EuclideanSq));
            cells.set_cellular_return_type(Some(CellularReturnType::Distance2Sub));
            cells.set_frequency(Some(0.08));
            veins.set_noise_type(Some(NoiseType::Perlin));
            veins.set_frequency(Some(0.05));
            measure(rounds, || { let mut out = vec![0f32; 24 * 24 * 24]; work_caves(&cells, &veins, 24, &mut out); out }, |d, x| x.iter().for_each(|x| d.number(x.to_bits() as u64)))
        }
        "lzss_compress" => { let a = archive(24 << 10); measure(rounds, || work_lzss_compress(&a), |d, x| d.bytes(x)) }
        "lzss_decompress" => { let a = archive(560 << 10); let p = lzss_packed(&a); measure(rounds, || work_lzss_decompress(&p, a.len()), |d, x| { assert!(*x == a); d.bytes(x) }) }
        "arith_encode" => { let t = &text().as_bytes()[..40 << 10]; measure(rounds, || work_arith_encode(t), |d, x| d.bytes(x)) }
        "arith_decode" => { let t = &text().as_bytes()[..24 << 10]; let p = arith_coded(t); measure(rounds, || work_arith_decode(&p), |d, x| { assert!(*x == t); d.bytes(x) }) }
        "density_compress" => { let a = archive(560 << 10); measure(rounds, || work_density_compress(&a), |d, x| x.iter().for_each(|x| d.bytes(x))) }
        "density_decompress" => { let a = archive(560 << 10); let p = density_coded(&a); measure(rounds, || work_density_decompress(&p, a.len()), |d, x| x.iter().for_each(|x| { assert!(*x == a); d.bytes(x) })) }
        "djot" => { let w = words(); let c: Vec<String> = (0..40).map(|_| chapter(&mut n, &w)).collect(); measure(rounds, || work_djot(&c), |d, x| x.iter().for_each(|x| { assert!(x.contains("<h1>")); d.bytes(x.as_bytes()) })) }
        "bencode_encode" => { let p = peers(&mut n, &words()); measure(rounds, || work_bencode_encode(&p), all) }
        "bencode_decode" => {
            let p = peers(&mut n, &words());
            let mut m: Vec<Vec<u8>> = p.iter().map(bencode).collect();
            m.push(read("bendy/bendy-lib/examples/torrent_files/debian-9.4.0-amd64-netinst.iso.torrent"));
            measure(rounds, || work_bencode_decode(&m), |d, x| { assert!(x[..p.len()] == p[..]); d.bytes(format!("{x:?}").as_bytes()) })
        }
        "formula_compile" => { let f = formulas(&mut n, 700); measure(rounds, || work_formula_compile(&f), |d, x| x.iter().for_each(|x| d.number(x.to_bits()))) }
        "formula_eval" => {
            use fasteval::Compiler;
            let f: Vec<(fasteval::Instruction, fasteval::Slab)> = formulas(&mut n, 12).iter().map(|f| {
                let mut slab = fasteval::Slab::with_capacity(1024);
                (fasteval::Parser::new().parse(f, &mut slab.ps).unwrap().from(&slab.ps).compile(&slab.ps, &mut slab.cs), slab)
            }).collect();
            let rows: Vec<[f64; 4]> = (0..1000).map(|_| [n.below(100_000) as f64 / 100.0, n.below(500) as f64, n.below(25) as f64 / 100.0, n.below(365) as f64]).collect();
            measure(rounds, || work_formula_eval(&f, &rows), |d, x| x.iter().for_each(|x| d.number(x.to_bits())))
        }
        "html" => {
            let w = words();
            let p: Vec<String> = (0..24).map(|_| web_page(&mut n, &w)).collect();
            measure(rounds, || work_html(&p), |d, x| x.iter().for_each(|p| {
                assert_eq!(p.titles.len(), 30);
                d.number(p.nodes as u64);
                p.links.iter().for_each(|(a, b)| { d.bytes(a.as_bytes()); d.bytes(b.as_bytes()) });
                p.titles.iter().for_each(|t| d.bytes(t.as_bytes()))
            }))
        }
        "base58" => {
            let k: Vec<Vec<u8>> = (0..900).map(|i| { let mut k = random([32, 24, 40, 64][i % 4]); if i % 9 == 0 { k[..2].fill(0) }; k }).collect();
            measure(rounds, || work_base58(&k), |d, x| x.iter().zip(&k).for_each(|((a, b), k)| { assert!(b == k); d.bytes(a.as_bytes()) }))
        }
        "fuzzy_words" => {
            let w: Vec<&str> = words().into_iter().step_by(9).collect();
            let wrong: Vec<String> = (0..14).map(|_| { let mut w = n.pick(&w).to_string(); w.insert(1, 'e'); w.pop(); w }).collect();
            measure(rounds, || work_fuzzy_words(&wrong, &w), |d, x| x.iter().for_each(|x| { d.number(x.0 as u64); d.number(x.1.to_bits()); d.number(x.2 as u64); d.number(x.3.to_bits()) }))
        }
        "levenshtein" => {
            let old: Vec<String> = text().lines().collect::<Vec<_>>().chunks(24).step_by(6).map(|c| c.join("\n")).collect();
            let new: Vec<String> = old.iter().map(|o| edited(&mut n, o)).collect();
            measure(rounds, || work_levenshtein(&old, &new), |d, x| x.iter().for_each(|x| d.number(*x as u64)))
        }
        "stem_english" => { let (w, r) = (lines("rust-stemmers/test_data/voc_en.txt"), lines("rust-stemmers/test_data/res_en.txt")); let w: Vec<&str> = w.into_iter().step_by(3).collect(); measure(rounds, || work_stem_english(&w), |d, x| { assert!(x.iter().zip(r.iter().step_by(3)).all(|(x, r)| x == r)); x.iter().for_each(|x| d.bytes(x.as_bytes())) }) }
        "stem_russian" => { let (w, r) = (lines("rust-stemmers/test_data/voc_ru.txt"), lines("rust-stemmers/test_data/res_ru.txt")); let w: Vec<&str> = w.into_iter().step_by(7).collect(); measure(rounds, || work_stem_russian(&w), |d, x| { assert!(x.iter().zip(r.iter().step_by(7)).all(|(x, r)| x == r)); x.iter().for_each(|x| d.bytes(x.as_bytes())) }) }
        "qr_codes" => {
            let w = words();
            let t: Vec<String> = (0..9).map(|i| match i % 3 { 0 => format!("https://example.org/{}/{}?ref={}", n.pick(&w), n.pick(&w), n.next()), 1 => format!("{}", n.next()).repeat(3), _ => format!("BEGIN:VCARD\nVERSION:3.0\nN:{};{}\nTEL:+49 30 {}\nEND:VCARD", n.pick(&w), n.pick(&w), n.below(10_000_000)) }).collect();
            measure(rounds, || work_qr_codes(&t), |d, x| x.iter().for_each(|q| { d.number(q.size() as u64); (0..q.size()).for_each(|y| d.bytes(&(0..q.size()).map(|x| q.get_module(x, y) as u8).collect::<Vec<u8>>())) }))
        }
        "adpcm_encode" => { let s = recording(&read("adpcm/tests/data/hello.wav"), 24); measure(rounds, || { let mut out = vec![0; s.len().div_ceil(2)]; let k = work_adpcm_encode(&s, &mut out); out.truncate(k); out }, |d, x| d.bytes(x)) }
        "adpcm_decode" => {
            let s = recording(&read("adpcm/tests/data/hello.wav"), 40);
            let mut b = vec![0; s.len().div_ceil(2)];
            let k = adpcm::Encoder::new().encode(&s, &mut b);
            measure(rounds, || { let mut out = vec![0; 2 * k]; let k = work_adpcm_decode(&b[..k], &mut out); out.truncate(k); out }, |d, x| x.iter().for_each(|x| d.number(*x as u64)))
        }
        "der_write" => { let c = certificates(&mut n, &words()); measure(rounds, || work_der_write(&c), all) }
        "der_read" => {
            let c = certificates(&mut n, &words());
            let rsa = yasna::models::ObjectIdentifier::from_slice(&[1, 2, 840, 113549, 1, 1, 1]);
            let f: Vec<Vec<u8>> = c.iter().map(|c| der(c, &rsa)).collect();
            measure(rounds, || work_der_read(&f), |d, x| { assert!(*x == c); d.bytes(format!("{x:?}").as_bytes()) })
        }
        other => panic!("unknown workload: {other}"),
    };
    println!("{name} {res}");
}
'''


def store():
    FILE.write_text(json.dumps(MANIFEST, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_base():
    """val2_bench.py in a copy of its own, pointed at this split. Its functions find the split in the names below, and nowhere else.
    Whoever imports val2_bench itself still gets Val-2."""
    spec = importlib.util.spec_from_file_location("val3_base", HERE / "val2_bench.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


base = load_base()
bench, corpus = base.bench, base.corpus
VAL2, VAL2_LOCK = dict(base.CRATES), base.locked()
EARLIER = dict(corpus.CRATES)  # Train, Val-1 and Val-2, since val2_bench.py has added the last
PARADIGMS, norm, isolate, prepare, time_one, locked = base.PARADIGMS, base.norm, base.isolate, base.prepare, base.time_one, base.locked
corpus.CRATES.update(CRATES)
corpus.WORKLOADS.update(WORKLOADS)
OUT = bench.ROOT / "target/pare-bench-val3"
SOURCE = OUT / "source"
bench.OUT, bench.HERE = OUT, SOURCE  # where runtime_bench.py finds val3.rs and val3.lock
for name in ("SPLIT", "FILE", "MANIFEST", "CRATES", "WORKLOADS", "EARLIER", "RUST", "OUT", "SOURCE", "store"):
    setattr(base, name, globals()[name])


# -- is the split what it claims to be? ----------------------------------------------------------------

def licence(repo, path):
    """What Cargo.toml says, or the workspace it belongs to."""
    said = tomllib.loads((repo / path / "Cargo.toml").read_text(encoding="utf-8"))["package"]["license"]
    return said if isinstance(said, str) else tomllib.loads((repo / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["license"]


def linked_x86():
    """Files with x86 code by hand in what is linked besides the crates, and the packages whose source is not on this machine."""
    roots, found, missing = list((Path.home() / ".cargo/registry/src").glob("*")), [], []
    for p in locked().values():
        if "source" in p:
            here = [r / f"{p['name']}-{p['version']}" for r in roots if (r / f"{p['name']}-{p['version']}").exists()]
            found += [f"{p['name']}: x86 code in {f}" for d in here[:1] for f in corpus.hand_x86(d)]
            missing += [] if here else [p["name"]]
    return found, missing


def problems():
    out = corpus.problems()  # over all four splits: pins, clean checkouts, x86 flags, no repository or package twice
    for crate, e in CRATES.items():
        repo = corpus.ROOT / e["dir"]
        if e["split"] != SPLIT or e["hand_x86"] is not False or e["dir"] != f"val3_targets/{crate}" or e["paradigm"] not in PARADIGMS or len(e["commit"]) != 40 or not e["domain"]:
            out.append(f"{crate}: bad entry in the manifest")
        for p in e["packages"]:
            told = tomllib.loads((repo / p["path"] / "Cargo.toml").read_text(encoding="utf-8"))["package"]
            if (told["name"], told["version"], licence(repo, p["path"])) != (p["name"], e["version"], e["license"]):
                out.append(f"{crate}: Cargo.toml says {told['name']} {told['version']} {licence(repo, p['path'])}")
    theirs, seen = {norm(p): c for p, c in corpus.others(SPLIT).items()}, {**{p: "Val-2 (lock file)" for p in VAL2_LOCK}, **base.mentioned()}
    for crate in CRATES:
        out += [f"{crate}: {p} is a dependency of {seen[p]}" for p in map(norm, corpus.packages(crate)) if p in seen]
    out += [f"{p}: a package of {theirs[p]} is linked" for p in locked() if p in theirs]
    found, missing = linked_x86()
    return out + found + [f"{p}: its source is not here, so nobody looked for x86 code" for p in missing]


# -- layer 2 ------------------------------------------------------------------------------------------------

def accept(module):
    """The command line of a program of layer 2, with one split more. Everything else in it works for any split that corpus.py knows."""
    class Parser(argparse.ArgumentParser):
        def add_argument(self, *names, **more):
            if "--split" in names:
                more["choices"] = (*more["choices"], SPLIT)
            return super().add_argument(*names, **more)
    module.argparse = types.SimpleNamespace(**{**vars(argparse), "ArgumentParser": Parser})
    return module


def x86(a):
    from pare_opt_x86 import bench_x86
    bench_x86.JOBS = a.workers
    steps = ["--steps", a.steps] if a.steps else []
    return accept(bench_x86).main(["--blind", "--split", SPLIT, "--rounds", str(a.rounds or 9), *steps])


def hints(a):
    from pare_opt_hints import bench_hints
    bench_hints.WORKERS = a.workers
    main, bad = accept(bench_hints).main, False
    for command in ("record", "plan", "arms", "check", "count", "time"):
        bad |= bool(main([command, "--split", SPLIT, *(["--rounds", str(a.rounds or 20)] if command == "time" else [])]))
    return bad


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--rounds", type=int)
    p.add_argument("--steps")
    p.add_argument("--save", type=Path)
    for flag in ("--check", "--fetch", "--x86", "--hints"):
        p.add_argument(flag, action="store_true")
    a, rest = p.parse_known_args(argv)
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
        return base.save(a.save)
    if a.x86 or a.hints:
        if rest:
            p.error(f"not for layer 2: {' '.join(rest)}")
        prepare()
        return bool([f for f, wanted in ((x86, a.x86), (hints, a.hints)) if wanted and f(a)])
    return base.main([*rest, "--workers", str(a.workers), *(["--rounds", str(a.rounds)] if a.rounds else [])])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
