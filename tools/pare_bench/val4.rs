// The workloads of the blind split Val-4. Every entry point is one function `work_<name>`: what it executes is what is measured.
// It returns everything it computed, and the digest of that is taken outside of it, bit by bit. Inputs come from a fixed
// generator or from files of the crates themselves. The program reads its files before the first round, and nothing after that.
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

/// One to one in both arguments, so one wrong number is always seen.
fn mix(acc: u64, n: u64) -> u64 {
    let x = (acc.rotate_left(23) ^ n).wrapping_mul(0x9e3779b97f4a7c15);
    (x ^ x >> 32).wrapping_mul(0xd6e8feb86659fd93)
}

// -- text, markup, templates, queries

/// The manuals of a few projects, as a documentation site renders them.
#[inline(never)]
fn work_markdown_html(pages: &[String], options: &markdown::Options) -> Vec<String> {
    let mut out = Vec::with_capacity(pages.len());
    for p in black_box(pages) {
        out.push(markdown::to_html_with_options(p, options).unwrap());
    }
    out
}

#[inline(never)]
fn work_sql_parse(queries: &[String]) -> Vec<Vec<sqlparser::ast::Statement>> {
    let mut out = Vec::with_capacity(queries.len());
    for q in black_box(queries) {
        out.push(sqlparser::parser::Parser::parse_sql(&sqlparser::dialect::GenericDialect {}, q).unwrap());
    }
    out
}

#[inline(never)]
fn work_jinja_compile(sources: &[(String, String)]) -> minijinja::Environment<'static> {
    let mut env = minijinja::Environment::new();
    for (name, source) in black_box(sources) {
        env.add_template_owned(name.clone(), source.clone()).unwrap();
    }
    env
}

#[inline(never)]
fn work_jinja_render(page: &minijinja::Template, shop: &minijinja::Value) -> String {
    black_box(page).render(shop.clone()).unwrap()
}

// -- encodings and wire formats

struct Reading<'a> {
    id: u64,
    sensor: &'a str,
    at: i64,
    values: Vec<f64>,
    ok: Option<bool>,
    tags: Vec<(&'a str, i32)>,
    raw: &'a [u8],
}

/// Messages of measuring stations, each a map with seven keys.
#[inline(never)]
fn work_cbor_encode(readings: &[Reading]) -> Vec<u8> {
    let mut e = minicbor::Encoder::new(Vec::new());
    for r in black_box(readings) {
        e.map(7).unwrap().str("id").unwrap().u64(r.id).unwrap().str("sensor").unwrap().str(r.sensor).unwrap().str("at").unwrap().i64(r.at).unwrap();
        e.str("values").unwrap().array(r.values.len() as u64).unwrap();
        for v in &r.values {
            e.f64(*v).unwrap();
        }
        e.str("ok").unwrap().encode(r.ok).unwrap().str("tags").unwrap().map(r.tags.len() as u64).unwrap();
        for (k, v) in &r.tags {
            e.str(k).unwrap().i32(*v).unwrap();
        }
        e.str("raw").unwrap().bytes(r.raw).unwrap();
    }
    e.into_writer()
}

#[inline(never)]
fn work_cbor_decode(bytes: &[u8]) -> Vec<Reading<'_>> {
    let mut d = minicbor::Decoder::new(black_box(bytes));
    let mut out = Vec::new();
    while d.position() < bytes.len() {
        let mut r = Reading { id: 0, sensor: "", at: 0, values: Vec::new(), ok: None, tags: Vec::new(), raw: &[] };
        for _ in 0..d.map().unwrap().unwrap() {
            match d.str().unwrap() {
                "id" => r.id = d.u64().unwrap(),
                "sensor" => r.sensor = d.str().unwrap(),
                "at" => r.at = d.i64().unwrap(),
                "values" => r.values = d.array_iter().unwrap().collect::<Result<_, _>>().unwrap(),
                "ok" => r.ok = d.decode().unwrap(),
                "tags" => r.tags = d.map_iter().unwrap().collect::<Result<_, _>>().unwrap(),
                "raw" => r.raw = d.bytes().unwrap(),
                _ => d.skip().unwrap(),
            }
        }
        out.push(r);
    }
    out
}

#[inline(never)]
fn work_z85_encode(blocks: &[Vec<u8>]) -> Vec<String> {
    let mut out = Vec::with_capacity(blocks.len());
    for b in black_box(blocks) {
        out.push(z85::encode(b));
    }
    out
}

#[inline(never)]
fn work_z85_decode(texts: &[String]) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(texts.len());
    for t in black_box(texts) {
        out.push(z85::decode(t).unwrap());
    }
    out
}

/// Bodies of mails.
#[inline(never)]
fn work_qp_encode(mails: &[String]) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(mails.len());
    for m in black_box(mails) {
        out.push(quoted_printable::encode(m));
    }
    out
}

#[inline(never)]
fn work_qp_decode(bodies: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(bodies.len());
    for b in black_box(bodies) {
        out.push(quoted_printable::decode(b, quoted_printable::ParseMode::Robust).unwrap());
    }
    out
}

struct Flow {
    from: [u8; 4],
    to: [u8; 4],
    ports: (u16, u16),
    sequence: u32,
    vlan: Option<u16>,
    six: bool,
    tcp: bool,
    payload: Vec<u8>,
}

/// The same address as IPv6.
fn wide(a: [u8; 4]) -> [u8; 16] {
    [0x20, 1, 0xd, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, a[0], a[1], a[2], a[3]]
}

#[inline(never)]
fn work_packets_build(flows: &[Flow]) -> Vec<Vec<u8>> {
    use etherparse::{PacketBuilder, VlanId};
    let mut out = Vec::with_capacity(flows.len());
    for f in black_box(flows) {
        let link = PacketBuilder::ethernet2([2, 0, f.from[0], f.from[1], f.from[2], f.from[3]], [2, 0, f.to[0], f.to[1], f.to[2], f.to[3]]);
        let net = match (f.vlan, f.six) {
            (Some(v), false) => link.single_vlan(VlanId::try_new(v).unwrap()).ipv4(f.from, f.to, 64),
            (Some(v), true) => link.single_vlan(VlanId::try_new(v).unwrap()).ipv6(wide(f.from), wide(f.to), 64),
            (None, false) => link.ipv4(f.from, f.to, 64),
            (None, true) => link.ipv6(wide(f.from), wide(f.to), 64),
        };
        let mut packet = Vec::with_capacity(1514);
        if f.tcp {
            net.tcp(f.ports.0, f.ports.1, f.sequence, 64240).ack(f.sequence ^ 0x5555).psh().write(&mut packet, &f.payload).unwrap();
        } else {
            net.udp(f.ports.0, f.ports.1).write(&mut packet, &f.payload).unwrap();
        }
        out.push(packet);
    }
    out
}

/// What a capture tool does with each frame: headers, addresses, ports, and is the checksum right?
#[inline(never)]
fn work_packets_parse(frames: &[Vec<u8>]) -> (u64, usize) {
    use etherparse::{NetSlice, SlicedPacket, TransportSlice};
    let (mut acc, mut good) = (0, 0);
    for f in black_box(frames) {
        let p = SlicedPacket::from_ethernet(f).unwrap();
        for v in p.vlan_ids() {
            acc = mix(acc, v.value() as u64);
        }
        match (&p.net, &p.transport) {
            (Some(NetSlice::Ipv4(ip)), Some(t)) => {
                let h = ip.header();
                acc = mix(acc, (u32::from_be_bytes(h.source()) as u64) << 32 | u32::from_be_bytes(h.destination()) as u64);
                good += (h.to_header().calc_header_checksum() == h.header_checksum()) as usize;
                match t {
                    TransportSlice::Tcp(t) => {
                        acc = mix(acc, (t.source_port() as u64) << 48 | (t.destination_port() as u64) << 32 | t.sequence_number() as u64);
                        good += (t.calc_checksum_ipv4(h.source(), h.destination()).unwrap() == t.checksum()) as usize;
                    }
                    TransportSlice::Udp(u) => acc = mix(acc, (u.source_port() as u64) << 32 | (u.destination_port() as u64) << 16 | u.length() as u64),
                    _ => unreachable!(),
                }
            }
            (Some(NetSlice::Ipv6(ip)), Some(t)) => {
                let h = ip.header();
                acc = mix(acc, u128::from_be_bytes(h.source()) as u64);
                match t {
                    TransportSlice::Tcp(t) => {
                        acc = mix(acc, (t.source_port() as u64) << 48 | (t.destination_port() as u64) << 32 | t.sequence_number() as u64);
                        good += (t.calc_checksum_ipv6(h.source(), h.destination()).unwrap() == t.checksum()) as usize;
                    }
                    TransportSlice::Udp(u) => acc = mix(acc, (u.source_port() as u64) << 32 | (u.destination_port() as u64) << 16 | u.length() as u64),
                    _ => unreachable!(),
                }
            }
            _ => unreachable!(),
        }
    }
    (acc, good)
}

// -- hashes and checksums

/// Blocks of 4 KB, with both versions of the function that the crate has.
#[inline(never)]
fn work_wyhash_blocks(data: &[u8], secret: [u64; 4]) -> u64 {
    let mut acc = 0;
    for (i, block) in black_box(data).chunks(4096).enumerate() {
        acc = mix(acc, wyhash::wyhash(block, i as u64));
        acc = mix(acc, wyhash::final3::wyhash(block, i as u64, secret));
    }
    acc
}

/// Words, as for the keys of a hash table.
#[inline(never)]
fn work_wyhash_words(words: &[&str], secret: [u64; 4]) -> u64 {
    use std::hash::Hasher;
    let mut acc = 0;
    for w in black_box(words) {
        let mut h = wyhash::final3::WyHash::new(1, secret);
        h.write(w.as_bytes());
        acc = mix(acc, h.finish());
        let mut h = wyhash::WyHash::with_seed(1);
        h.write(w.as_bytes());
        acc = mix(acc, h.finish());
    }
    acc
}

/// Files in pieces of 16 KB and a few bytes, as they come out of a pipe.
#[inline(never)]
fn work_crc64_stream(data: &[u8]) -> u64 {
    use std::io::Write;
    let mut acc = 0;
    for file in black_box(data).chunks(1_000_003) {
        let mut c = crc64::Crc64::new();
        for piece in file.chunks(16_389) {
            c.write_all(piece).unwrap();
        }
        acc = mix(acc, c.get());
    }
    acc
}

// -- compression

/// Texts that a web page keeps in its storage.
#[inline(never)]
fn work_lzstr_compress(texts: &[&str]) -> Vec<Vec<u16>> {
    let mut out = Vec::with_capacity(texts.len());
    for t in black_box(texts) {
        out.push(lz_str::compress(*t));
    }
    out
}

#[inline(never)]
fn work_lzstr_decompress(packed: &[Vec<u16>]) -> Vec<Vec<u16>> {
    let mut out = Vec::with_capacity(packed.len());
    for p in black_box(packed) {
        out.push(lz_str::decompress(p.as_slice()).unwrap());
    }
    out
}

#[inline(never)]
fn work_lzo_compress(files: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(files.len());
    for f in black_box(files) {
        out.push(lzokay_native::compress(f).unwrap());
    }
    out
}

#[inline(never)]
fn work_lzo_decompress(packed: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(packed.len());
    for p in black_box(packed) {
        out.push(lzokay_native::decompress_all(p, None).unwrap());
    }
    out
}

/// Counts the letters, makes a code of the counts, writes the text with it.
#[inline(never)]
fn work_huffman_encode(text: &[u8]) -> (Vec<u8>, huffman_compress::Tree<u8>) {
    let mut counts = [0u32; 256];
    for b in black_box(text) {
        counts[*b as usize] += 1;
    }
    let (book, tree) = (0..=255u8).filter(|b| counts[*b as usize] > 0).map(|b| (b, counts[b as usize])).collect::<huffman_compress::CodeBuilder<_, _>>().finish();
    let mut bits = Default::default();
    for b in text {
        book.encode(&mut bits, b).unwrap();
    }
    (bits.to_bytes(), tree)
}

#[inline(never)]
fn work_huffman_decode(bytes: &[u8], tree: &huffman_compress::Tree<u8>, n: usize) -> Vec<u8> {
    let bits = black_box(bytes).iter().flat_map(|b| (0..8).map(move |i| b >> (7 - i) & 1 == 1));
    let mut out = Vec::with_capacity(n);
    out.extend(tree.decoder(bits, n));
    out
}

// -- images, sound, geometry

struct Shape {
    points: Vec<f64>,
    holes: Vec<usize>,
}

#[inline(never)]
fn work_earcut(shapes: &[Shape]) -> Vec<Vec<usize>> {
    let mut out = Vec::with_capacity(shapes.len());
    for s in black_box(shapes) {
        out.push(earcutr::earcut(&s.points, &s.holes, 2).unwrap());
    }
    out
}

/// A smaller version of a photo, bicubic.
#[inline(never)]
fn work_resize_photo(photo: &[resize::px::RGB<u8>], from: (usize, usize), to: (usize, usize), out: &mut [resize::px::RGB<u8>]) {
    resize::new(from.0, from.1, to.0, to.1, resize::Pixel::RGB8, resize::Type::Catrom).unwrap().resize(black_box(photo), out).unwrap();
}

/// Stereo from the rate of a CD to that of a video.
#[inline(never)]
fn work_audio_resample(sound: &[[i16; 2]]) -> Vec<[i16; 2]> {
    use dasp::{interpolate::linear::Linear, signal, Signal};
    let mut source = signal::from_iter(black_box(sound).iter().copied());
    let (a, b) = (source.next(), source.next());
    let mut out = Vec::with_capacity(sound.len() * 48 / 44);
    out.extend(source.from_hz_to_hz(Linear::new(a, b), 44_100.0, 48_000.0).until_exhausted());
    out
}

/// How loud is it, over a window of 512 samples, at every sample?
#[inline(never)]
fn work_audio_loudness(sound: &[[i16; 2]]) -> Vec<[f32; 2]> {
    use dasp::{ring_buffer, signal, signal::rms::SignalRms, Signal};
    let window = ring_buffer::Fixed::from([[0f32; 2]; 512]);
    let mut out = Vec::with_capacity(sound.len());
    out.extend(signal::from_iter(black_box(sound).iter().copied()).rms(window).until_exhausted());
    out
}

/// Text that moves along a curve: how long is it, and where is the nearest point to each letter?
#[inline(never)]
fn work_curve_measure(paths: &[kurbo::BezPath], letters: &[kurbo::Point]) -> Vec<[f64; 3]> {
    use kurbo::{ParamCurveArclen, ParamCurveNearest};
    let mut out = Vec::new();
    for (path, p) in black_box(paths).iter().zip(letters) {
        for s in path.segments() {
            let near = s.nearest(*p, 1e-3);
            out.push([s.arclen(1e-4), near.t, near.distance_sq]);
        }
    }
    out
}

/// What a drawing program needs from an SVG path: the curves, their box, their area, and does a click hit them?
#[inline(never)]
fn work_svg_paths(paths: &[String]) -> Vec<(kurbo::Rect, f64, i32)> {
    use kurbo::Shape;
    let mut out = Vec::with_capacity(paths.len());
    for p in black_box(paths) {
        let path = kurbo::BezPath::from_svg(p).unwrap();
        let area = path.bounding_box();
        out.push((area, path.area(), path.winding(area.center())));
    }
    out
}

// -- data structures and search in texts

#[inline(never)]
fn work_suffix_sort(text: &[u8], order: &mut [i32]) {
    divsufsort::sort_in_place(black_box(text), order);
}

#[inline(never)]
fn work_trie_insert<'a>(words: &[&'a str]) -> radix_trie::Trie<&'a str, u32> {
    let mut trie = radix_trie::Trie::new();
    for w in black_box(words) {
        trie.map_with_default(*w, |n| *n += 1, 1);
    }
    trie
}

/// Every word: how often is it there, and which known word does it start with?
#[inline(never)]
fn work_trie_find(trie: &radix_trie::Trie<&str, u32>, words: &[&str]) -> (u64, u64) {
    let (mut sum, mut found) = (0, 0);
    for w in black_box(words) {
        match trie.get(w) {
            Some(n) => {
                sum = mix(sum, *n as u64);
                found += 1;
            }
            None => sum = mix(sum, trie.get_ancestor_value(w).copied().unwrap_or(0) as u64),
        }
    }
    (sum, found)
}

#[inline(never)]
fn work_typo_build(builder: &levenshtein_automata::LevenshteinAutomatonBuilder, wrong: &[&str]) -> Vec<levenshtein_automata::DFA> {
    let mut out = Vec::with_capacity(wrong.len());
    for w in black_box(wrong) {
        out.push(builder.build_dfa(w));
    }
    out
}

/// "Did you mean ...?"
#[inline(never)]
fn work_typo_find(automata: &[levenshtein_automata::DFA], words: &[&str]) -> Vec<(u32, u32, u8)> {
    let mut out = Vec::new();
    for (i, a) in black_box(automata).iter().enumerate() {
        for (k, w) in words.iter().enumerate() {
            if let levenshtein_automata::Distance::Exact(d) = a.eval(w) {
                out.push((i as u32, k as u32, d));
            }
        }
    }
    out
}

// -- inputs

/// Pages with the things people write into them, around the readme files of real projects.
fn pages(n: &mut Numbers, real: &[String]) -> Vec<String> {
    let mut out = real.to_vec();
    for i in 0..12 {
        let mut p = format!("# Release {}.{}\n\n", 1 + i / 5, i % 5);
        for k in 0..14 {
            let word = n.pick(&["parser", "cache", "scheduler", "importer", "command line"]);
            match n.below(6) {
                0 => p += &format!("## The {word}\n\nIt is *much* faster than **before**, see [issue {}](https://example.org/i/{} \"details\") and `run_{k}(x)`.\nThe rest is ~~gone~~ unchanged[^{k}].\n\n[^{k}]: As far as we know.\n\n", n.below(900), n.below(900)),
                1 => {
                    p += "| Case | Before | After |\n| :--- | ---: | :-: |\n";
                    (0..3 + n.below(6)).for_each(|r| p += &format!("| {word} {r} | {} ms | `{}` |\n", n.below(5000), n.below(5000)));
                    p += "\n";
                }
                2 => {
                    (0..2 + n.below(5)).for_each(|r| p += &format!("- [{}] step {r} of the {word}\n  1. first\n  2. *second* with <b>markup</b> &amp; more\n", if r % 2 == 0 { "x" } else { " " }));
                    p += "\n";
                }
                3 => p += &format!("```rust\nfn main() {{\n    println!(\"{{}}\", {});\n}}\n```\n\n", n.below(1000)),
                4 => p += &format!("> The {word} does not start.\n>\n> > Which version?\n\nWrite to help@example.org or look at www.example.org/{word}?id={}.\n\n---\n\n", n.below(100)),
                _ => p += &format!("A long paragraph about the {word}, which goes on for a while \\* and has a line break  \nin the middle, an ![image](a/b/{k}.png), a character &copy; and {} more words.\n\n", n.below(40)),
            }
        }
        out.push(p);
    }
    out
}

/// The 22 queries of TPC-H from the tests of the crate, with other years and numbers each time.
fn queries(n: &mut Numbers, real: &[String]) -> Vec<String> {
    (0..14).flat_map(|_| real.iter().map(|q| q.replace("199", &format!("{}", 180 + n.below(20))).replace("0.0", &format!("0.{}", n.below(90)))).collect::<Vec<_>>()).collect()
}

/// A shop, its pages, and the parts they share.
fn templates(real: &[(String, String)]) -> Vec<(String, String)> {
    let page = r##"<!doctype html>
{% macro price(p) %}<span class="price{% if p.sale %} sale{% endif %}">{{ p.cents // 100 }}.{{ "%02d"|format(p.cents % 100) }}</span>{% endmacro -%}
<title>{{ shop.name|title }} - {{ shop.city|default("nowhere") }}</title>
<ul class="menu">{% for m in shop.menu %}<li{% if loop.first %} class="first"{% endif %}><a href="/{{ m|lower|replace(" ", "-") }}">{{ m }}</a></li>{% endfor %}</ul>
{% for group in groups %}
  <h2 id="g{{ loop.index }}">{{ group.name|upper }} ({{ group.items|length }})</h2>
  {% for i in group.items if i.stock > 0 or i.announced %}
    <div class="item {{ loop.cycle("odd", "even") }}" title="{{ i.name }}">
      {% set left = i.stock - i.reserved %}
      <b>{{ i.name|e }}</b> {{ price(i) }} {% if left > 10 %}in stock{% elif left > 0 %}only {{ left }} left{% else %}<i>soon</i>{% endif %}
      {{ i.words|join(", ") }}{% if not loop.last %}<hr>{% endif %}
    </div>
  {% else %}<p>Nothing here.</p>{% endfor %}
{% endfor %}
<footer>{{ groups|map(attribute="name")|join(" | ") }} &copy; {{ 2000 + 24 }}</footer>
"##;
    let mut out = vec![("page.html".to_string(), page.to_string())];
    for i in 0..160 {
        out.extend(real.iter().map(|(name, text)| (format!("{i}/{name}"), format!("{text}{{# copy {i} #}}{{{{ x{i} + {i} }}}}\n"))));
    }
    out
}

fn shop(n: &mut Numbers) -> minijinja::Value {
    use minijinja::context;
    let groups: Vec<minijinja::Value> = (0..130)
        .map(|g| {
            let items: Vec<minijinja::Value> = (0..30)
                .map(|i| {
                    let words: Vec<&str> = (0..n.below(5)).map(|_| n.pick(&["red", "light", "for children", "R&D", "<new>", "wool"])).collect();
                    context! { name => format!("{} {i}", n.pick(&["Chair", "Lamp \"Oslo\"", "Table", "Shelf & Co"])), cents => n.below(90_000), sale => n.below(4) == 0,
                               stock => n.below(40), reserved => n.below(20), announced => n.below(3) == 0, words => words }
                })
                .collect();
            context! { name => format!("{} {g}", n.pick(&["kitchen", "garden", "office"])), items => items }
        })
        .collect();
    context! { shop => context! { name => "the old mill", menu => vec!["Home", "New Arrivals", "About Us", "Contact"] }, groups => groups }
}

fn readings<'a>(n: &mut Numbers, raw: &'a [u8]) -> Vec<Reading<'a>> {
    (0..45_000)
        .map(|i| {
            let at = n.below(raw.len() as u64 - 64) as usize;
            Reading {
                id: n.next() >> n.below(64),
                sensor: n.pick(&["north/temperature", "north/wind", "harbour/level", "roof/light", "t1"]),
                at: 1_700_000_000_000 + i * 250,
                values: (0..n.below(9)).map(|_| n.below(100_000) as f64 / 128.0 - 300.0).collect(),
                ok: [None, Some(true), Some(false)][n.below(3) as usize],
                tags: (0..n.below(4)).map(|_| (n.pick(&["floor", "unit", "calibrated", "Größe"]), n.next() as i32 >> n.below(32))).collect(),
                raw: &raw[at..at + n.below(48) as usize],
            }
        })
        .collect()
}

/// Mails in a few languages. In some of them every tenth character is no ASCII.
fn mails(n: &mut Numbers, text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    (0..1500)
        .map(|i| {
            let mut m = String::new();
            for _ in 0..60 {
                match i % 3 {
                    0 => m += lines[n.below(lines.len() as u64) as usize],
                    1 => m += n.pick(&["Sehr geehrte Damen und Herren, die Lieferung für Köln verzögert sich um drei Tage.", "Schöne Grüße aus München", "100 % = alles, 50 % = die Hälfte"]),
                    _ => m += n.pick(&["Le problème a été corrigé hier à 15 h, voilà tout.", "https://example.org/?a=1&b=2&token=0a9f8e7d6c5b4a39281706f5e4d3c2b1", "Ça va ?\t"]),
                }
                m += "\r\n";
            }
            m
        })
        .collect()
}

fn flows(n: &mut Numbers, text: &[u8], count: usize) -> Vec<Flow> {
    (0..count)
        .map(|_| {
            let (a, b) = (n.next().to_le_bytes(), n.next().to_le_bytes());
            let long = [0, 12, 40, 120, 500, 1400][n.below(6) as usize] + n.below(8) as usize;
            let at = n.below((text.len() - long) as u64) as usize;
            Flow {
                from: [10, a[0], a[1], a[2]],
                to: [192, 168, b[0], b[1]],
                ports: (1024 + n.below(60_000) as u16, *n.pick(&[&443u16, &53, &80, &5060])),
                sequence: n.next() as u32,
                vlan: if n.below(4) == 0 { Some(n.below(4095) as u16) } else { None },
                six: n.below(3) == 0,
                tcp: n.below(3) > 0,
                payload: text[at..at + long].to_vec(),
            }
        })
        .collect()
}

/// Lists of lists of points, as in the test files of the crate: the first ring is the outline, the others are holes.
fn shape(json: &str) -> Shape {
    let (mut s, mut depth, mut number, mut in_ring) = (Shape { points: Vec::new(), holes: Vec::new() }, 0, String::new(), false);
    for c in json.chars() {
        match c {
            '[' => {
                depth += 1;
                if depth == 2 {
                    in_ring = false;
                }
                if depth == 3 && !in_ring {
                    in_ring = true;
                    if !s.points.is_empty() {
                        s.holes.push(s.points.len() / 2);
                    }
                }
            }
            ']' | ',' => {
                if !number.is_empty() {
                    s.points.push(number.parse().unwrap());
                    number.clear();
                }
                depth -= (c == ']') as i32;
            }
            c if c.is_whitespace() => {}
            c => number.push(c),
        }
    }
    s
}

/// Sky, hills, a house and grain, as in a photo.
fn photo(n: &mut Numbers, width: usize, height: usize) -> Vec<resize::px::RGB<u8>> {
    let mut hill = height as i64 / 2;
    let hills: Vec<i64> = (0..width).map(|_| { hill = (hill + n.below(5) as i64 - 2).clamp(height as i64 / 3, height as i64 * 2 / 3); hill }).collect();
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let grain = n.below(17) as i64 - 8;
            let house = x > width / 3 && x < width / 2 && y > height / 2 && y < height * 4 / 5;
            let (r, g, b) = if house { (150, 60 + (y % 12 == 0) as i64 * 80, 40) } else if (y as i64) < hills[x] { (90 + (y * 100 / height) as i64, 140, 220) } else { (60, 110 + (x * 60 / width) as i64, 40) };
            let c = |v: i64| (v + grain).clamp(0, 255) as u8;
            out.push(resize::px::RGB { r: c(r), g: c(g), b: c(b) });
        }
    }
    out
}

/// Two voices and noise. Triangles, since a sine would come from the C library.
fn sound(n: &mut Numbers, frames: i64) -> Vec<[i16; 2]> {
    let wave = |t: i64, period: i64, size: i64| ((t % period - period / 2).abs() * 4 * size / period - size) as i64;
    (0..frames)
        .map(|t| {
            let swell = (t / 64 % 1024 - 512).abs() + 100;
            let (a, b) = (wave(t * 3, 401, 9000) * swell / 612, wave(t * 7, 1013, 6000));
            [(a + b + n.below(400) as i64) as i16, (a - b / 2 + n.below(400) as i64) as i16]
        })
        .collect()
}

fn curves(n: &mut Numbers) -> Vec<kurbo::BezPath> {
    fn at(n: &mut Numbers) -> (f64, f64) {
        (n.below(10_000) as f64 / 10.0, n.below(10_000) as f64 / 10.0)
    }
    (0..12_000)
        .map(|_| {
            let mut p = kurbo::BezPath::new();
            p.move_to(at(n));
            for _ in 0..1 + n.below(5) {
                match n.below(4) {
                    0 => p.line_to(at(n)),
                    1 => p.quad_to(at(n), at(n)),
                    _ => p.curve_to(at(n), at(n), at(n)),
                }
            }
            p
        })
        .collect()
}

/// Outlines as drawing programs write them: relative and absolute, short forms, few spaces.
fn svg(n: &mut Numbers) -> Vec<String> {
    (0..2200)
        .map(|_| {
            let mut p = format!("M{},{}", n.below(500), n.below(500));
            for _ in 0..4 + n.below(24) {
                let mut v = || format!("{}{}.{}", if n.below(2) == 0 { "-" } else { "" }, n.below(60), n.below(1000));
                let (a, b, c, d, e, f) = (v(), v(), v(), v(), v(), v());
                p += &match n.below(7) {
                    0 => format!("l{a},{b}"),
                    1 => format!(" h {a} v {b}"),
                    2 => format!("q{a} {b} {c} {d}"),
                    3 => format!("s{a},{b} {c},{d}"),
                    4 => format!("C {} {} {} {} {} {}", n.below(500), n.below(500), n.below(500), n.below(500), n.below(500), n.below(500)),
                    _ => format!("c{a},{b} {c},{d} {e},{f}"),
                };
            }
            p + "z"
        })
        .collect()
}

/// Every word of a text once, in order.
fn vocabulary(text: &str) -> Vec<&str> {
    let mut words: Vec<&str> = text.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 2).collect();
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
    let string = |file: &str| String::from_utf8(read(file)).unwrap();
    let corpus = |file: &str| read(&format!("lzokay-native/test-data/uncompressed/{file}"));
    // Real prose: 690 KB.
    let prose = || -> &'static str { ["alice29.txt", "asyoulik.txt", "lcet10.txt"].map(|f| String::from_utf8_lossy(&corpus(f)).into_owned()).concat().leak() };
    let files = || ["alice29.txt", "cp.html", "fields.c", "grammar.lsp", "sum", "xargs.1", "ptt5"].map(corpus);
    let mut n = Numbers(0x2545f4914f6cdd1d);
    let bytes = |n: &mut Numbers, length: usize| (0..length / 8).flat_map(|_| n.next().to_le_bytes()).collect::<Vec<u8>>();
    let many = |d: &mut Digest, x: &Vec<Vec<u8>>| x.iter().for_each(|x| d.bytes(x));
    const SECRET: [u64; 4] = [0xa0761d6478bd642f, 0xe7037ed1a0b428db, 0x8ebc6af09c88c6e3, 0x589965cc75374cc3];

    let res = match name {
        "markdown_html" => {
            let real = ["dasp/README.md", "etherparse/README.md", "minijinja/README.md", "sqlparser/README.md", "wyhash/README.md"].map(string);
            let p = pages(&mut n, &real);
            measure(rounds, || work_markdown_html(&p, &markdown::Options::gfm()), |d, x| x.iter().for_each(|x| d.bytes(x.as_bytes())))
        }
        "sql_parse" => {
            let real: Vec<String> = (1..=22).map(|i| string(&format!("sqlparser/tests/queries/tpch/{i}.sql"))).collect();
            let q = queries(&mut n, &real);
            measure(rounds, || work_sql_parse(&q), |d, x| x.iter().flatten().for_each(|s| d.bytes(s.to_string().as_bytes())))
        }
        "jinja_compile" => {
            let real = ["all_elements.html", "macro_heavy.html", "string_heavy.html"].map(|f| (f.to_string(), string(&format!("minijinja/benchmarks/inputs/{f}"))));
            let t = templates(&real);
            measure(rounds, || work_jinja_compile(&t), |d, env| {
                for (name, t) in env.templates().map(|(name, t)| (name.to_string(), t)).collect::<std::collections::BTreeMap<_, _>>() {
                    d.bytes(name.as_bytes());
                    t.undeclared_variables(true).into_iter().collect::<std::collections::BTreeSet<_>>().iter().for_each(|v| d.bytes(v.as_bytes()));
                }
            })
        }
        "jinja_render" => {
            let (env, s) = (work_jinja_compile(&templates(&[])), shop(&mut n));
            let page = env.get_template("page.html").unwrap();
            measure(rounds, || work_jinja_render(&page, &s), |d, x| { assert!(x.contains("only 3 left") && x.contains("R&amp;D")); d.bytes(x.as_bytes()) })
        }
        "cbor_encode" => { let raw = bytes(&mut n, 4096); let r = readings(&mut n, &raw); measure(rounds, || work_cbor_encode(&r), |d, x| d.bytes(x)) }
        "cbor_decode" => {
            let raw = bytes(&mut n, 4096);
            let r = readings(&mut n, &raw);
            let b = work_cbor_encode(&r);
            measure(rounds, || work_cbor_decode(&b), |d, x| { assert_eq!(x.len(), r.len()); d.bytes(&work_cbor_encode(x)); x.iter().for_each(|x| x.values.iter().for_each(|v| d.number(v.to_bits()))) })
        }
        "z85_encode" => { let b: Vec<Vec<u8>> = (0..480).map(|_| bytes(&mut n, 16 << 10)).collect(); measure(rounds, || work_z85_encode(&b), |d, x| x.iter().for_each(|x| d.bytes(x.as_bytes()))) }
        "z85_decode" => {
            let b: Vec<Vec<u8>> = (0..480).map(|_| bytes(&mut n, 16 << 10)).collect();
            let t: Vec<String> = b.iter().map(z85::encode).collect();
            measure(rounds, || work_z85_decode(&t), |d, x| { assert!(*x == b); many(d, x) })
        }
        "qp_encode" => { let m = mails(&mut n, prose()); measure(rounds, || work_qp_encode(&m), many) }
        "qp_decode" => {
            let m = mails(&mut n, prose());
            let b: Vec<Vec<u8>> = m.iter().map(quoted_printable::encode).collect();
            measure(rounds, || work_qp_decode(&b), |d, x| { assert!(x.iter().zip(&m).all(|(x, m)| x == m.as_bytes())); many(d, x) })
        }
        "packets_build" => { let f = flows(&mut n, prose().as_bytes(), 12_000); measure(rounds, || work_packets_build(&f), many) }
        "packets_parse" => {
            let f = flows(&mut n, prose().as_bytes(), 100_000);
            let b = work_packets_build(&f);
            // One checksum for every IPv4 header, one for every TCP segment.
            let right = f.iter().filter(|f| !f.six).count() + f.iter().filter(|f| f.tcp).count();
            measure(rounds, || work_packets_parse(&b), |d, x| { assert_eq!(x.1, right); d.number(x.0) })
        }
        "wyhash_blocks" => { let b = bytes(&mut n, 64 << 20); measure(rounds, || work_wyhash_blocks(&b, SECRET), |d, x| d.number(*x)) }
        "wyhash_words" => { let w: Vec<&str> = prose().split_whitespace().collect(); let w = w.repeat(6); measure(rounds, || work_wyhash_words(&w, SECRET), |d, x| d.number(*x)) }
        "crc64_stream" => { let b = bytes(&mut n, 16 << 20); measure(rounds, || work_crc64_stream(&b), |d, x| d.number(*x)) }
        "lzstr_compress" => { let t = kept(prose()); measure(rounds, || work_lzstr_compress(&t), |d, x| x.iter().flatten().for_each(|x| d.number(*x as u64))) }
        "lzstr_decompress" => {
            let t = kept(prose());
            let p: Vec<Vec<u16>> = t.iter().map(|t| lz_str::compress(*t)).collect();
            measure(rounds, || work_lzstr_decompress(&p), |d, x| { assert!(x.iter().zip(&t).all(|(x, t)| x.iter().copied().eq(t.encode_utf16()))); x.iter().flatten().for_each(|x| d.number(*x as u64)) })
        }
        "lzo_compress" => { let f = files().to_vec(); measure(rounds, || work_lzo_compress(&f), many) }
        "lzo_decompress" => {
            let mut f = files().to_vec();
            f.extend(["kennedy.xls", "lcet10.txt", "plrabn12.txt", "asyoulik.txt", "pic_small.png"].map(corpus));
            let p: Vec<Vec<u8>> = f.iter().map(|f| lzokay_native::compress(f).unwrap()).collect();
            measure(rounds, || work_lzo_decompress(&p), |d, x| { assert!(*x == f); many(d, x) })
        }
        "huffman_encode" => { let t = prose().as_bytes(); measure(rounds, || work_huffman_encode(t), |d, x| d.bytes(&x.0)) }
        "huffman_decode" => {
            let t = prose().as_bytes();
            let (b, tree) = work_huffman_encode(t);
            measure(rounds, || work_huffman_decode(&b, &tree, t.len()), |d, x| { assert!(x == t); d.bytes(x) })
        }
        "earcut" => {
            let s: Vec<Shape> = ["water", "water2", "water3", "water4", "water-huge", "water-huge2", "dude", "eberly-6", "hilbert", "issue35", "self-touching"].map(|f| shape(&string(&format!("earcutr/tests/fixtures/{f}.json")))).into();
            measure(rounds, || work_earcut(&s), |d, x| x.iter().flatten().for_each(|i| d.number(*i as u64)))
        }
        "resize_photo" => {
            let (from, to) = ((1600, 1066), (640, 427));
            let p = photo(&mut n, from.0, from.1);
            measure(rounds, || { let mut out = vec![resize::px::RGB { r: 0, g: 0, b: 0 }; to.0 * to.1]; work_resize_photo(&p, from, to, &mut out); out }, |d, x| x.iter().for_each(|p| d.number((p.r as u64) << 16 | (p.g as u64) << 8 | p.b as u64)))
        }
        "audio_resample" => { let s = sound(&mut n, 44_100 * 45); measure(rounds, || work_audio_resample(&s), |d, x| x.iter().for_each(|f| d.number((f[0] as u16 as u64) << 16 | f[1] as u16 as u64))) }
        "audio_loudness" => { let s = sound(&mut n, 44_100 * 20); measure(rounds, || work_audio_loudness(&s), |d, x| x.iter().for_each(|f| d.number((f[0].to_bits() as u64) << 32 | f[1].to_bits() as u64))) }
        "curve_measure" => {
            let c = curves(&mut n);
            let p: Vec<kurbo::Point> = c.iter().map(|_| kurbo::Point::new(n.below(1000) as f64, n.below(1000) as f64)).collect();
            measure(rounds, || work_curve_measure(&c, &p), |d, x| x.iter().flatten().for_each(|v| d.number(v.to_bits())))
        }
        "svg_paths" => {
            let s = svg(&mut n);
            measure(rounds, || work_svg_paths(&s), |d, x| x.iter().for_each(|(r, area, turns)| { [r.x0, r.y0, r.x1, r.y1, *area].iter().for_each(|v| d.number(v.to_bits())); d.number(*turns as u64) }))
        }
        "suffix_sort" => { let t = &prose().as_bytes()[..200 << 10]; measure(rounds, || { let mut order = vec![0; t.len()]; work_suffix_sort(t, &mut order); order }, |d, x| { assert!(x.windows(2).all(|w| t[w[0] as usize..] < t[w[1] as usize..])); x.iter().for_each(|i| d.number(*i as u64)) }) }
        "trie_insert" => { use radix_trie::TrieCommon; let w: Vec<&str> = prose().split_whitespace().take(60_000).collect(); measure(rounds, || work_trie_insert(&w), |d, x| x.iter().for_each(|(k, v)| { d.bytes(k.as_bytes()); d.number(*v as u64) })) }
        "trie_find" => {
            let w: Vec<&str> = prose().split_whitespace().collect();
            let trie = w.iter().step_by(3).fold(radix_trie::Trie::new(), |mut t, w| { t.map_with_default(*w, |n| *n += 1, 1); t });
            measure(rounds, || work_trie_find(&trie, &w), |d, x| { d.number(x.0); d.number(x.1) })
        }
        "typo_build" => {
            let v = vocabulary(prose());
            let (builder, wrong) = (levenshtein_automata::LevenshteinAutomatonBuilder::new(2, true), v.iter().step_by(45).copied().collect::<Vec<_>>());
            measure(rounds, || work_typo_build(&builder, &wrong), |d, x| x.iter().for_each(|a| { d.number(a.initial_state() as u64); (0..a.num_states() as u32).for_each(|s| (0..=255).for_each(|b| d.number(a.transition(s, b) as u64))) }))
        }
        "typo_find" => {
            let v = vocabulary(prose());
            let builder = levenshtein_automata::LevenshteinAutomatonBuilder::new(2, true);
            let automata: Vec<_> = v.iter().step_by(100).map(|w| builder.build_dfa(w)).collect();
            measure(rounds, || work_typo_find(&automata, &v), |d, x| x.iter().for_each(|(i, k, e)| d.number((*i as u64) << 40 | (*k as u64) << 8 | *e as u64)))
        }
        other => panic!("unknown workload: {other}"),
    };
    println!("{name} {res}");
}

/// Pieces of 12 KB, cut between characters.
fn kept(text: &str) -> Vec<&str> {
    let (mut out, mut rest) = (Vec::new(), text);
    while out.len() < 24 && rest.len() > 12_000 {
        let at = (12_000..).find(|i| rest.is_char_boundary(*i)).unwrap();
        let (a, b) = rest.split_at(at);
        out.push(a);
        rest = b;
    }
    out
}
