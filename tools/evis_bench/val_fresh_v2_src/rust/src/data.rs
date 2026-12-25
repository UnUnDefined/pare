use super::*;
use bitstream_io::{BigEndian, BitRead, BitReader, BitWrite, BitWriter};
use sucds::mii_sequences::EliasFano;

pub fn sucds_index(r: &mut Rng) {
    let index = EliasFano::from_bits((0..1_000_000).map(|_| r.next() % 13 == 0))
        .unwrap()
        .enable_rank();
    let queries = (0..20000)
        .map(|_| (r.next() % 1_000_000) as usize)
        .collect::<Vec<_>>();
    workload!(
        sucds_index,
        (index, queries),
        |_| {},
        |s: (EliasFano, Vec<usize>)| -> Vec<[usize; 3]> {
            let (ef, q) = s;
            q.iter()
                .map(|&i| {
                    [
                        ef.rank(i).unwrap(),
                        ef.select(i % ef.len()).unwrap(),
                        ef.predecessor(i).unwrap_or(0),
                    ]
                })
                .collect()
        },
        |_, out| digest(out.iter().flatten().map(|&x| x as u64))
    );
}

pub fn bitstream_fields(r: &mut Rng) {
    let fields = (0..95000)
        .map(|_| {
            let n = 1 + (r.next() % 29) as u32;
            (n, r.next() as u32 >> (32 - n))
        })
        .collect::<Vec<_>>();
    workload!(
        bitstream_fields,
        fields,
        |_| {},
        |s: Vec<(u32, u32)>| -> Vec<u32> {
            let mut bytes = Vec::with_capacity(4 * s.len());
            let mut w = BitWriter::endian(&mut bytes, BigEndian);
            for &(width, x) in s.iter() {
                w.write_var(width, x).unwrap();
            }
            w.byte_align().unwrap();
            let mut reader = BitReader::endian(&bytes[..], BigEndian);
            s.iter()
                .map(|&(width, _)| reader.read_var(width).unwrap())
                .collect()
        },
        |input, out| {
            assert!(input.iter().map(|x| x.1).eq(out.iter().copied()));
            digest(out.iter().map(|&x| x as u64))
        }
    );
}

pub fn glidesort_events(r: &mut Rng) {
    let input = (0..75000)
        .map(|i| ((r.next() % 12000) as u32, i))
        .collect::<Vec<_>>();
    workload!(
        glidesort_events,
        input.clone(),
        |s| s.copy_from_slice(&input),
        |s: Vec<(u32, u32)>| -> () {
            glidesort::sort_by_key(s, |pair| pair.0);
        },
        |out, _| {
            assert!(out.is_sorted());
            digest(out.iter().map(|&(k, i)| ((k as u64) << 32) | i as u64))
        }
    );
}

pub fn fancy_repeats(r: &mut Rng) {
    use fancy_regex::Regex;
    let re = Regex::new(r"^([a-z]+)(?:-\1){2,}(?=:)").unwrap();
    let lines = (0..3500)
        .map(|i| {
            let id: String = (0..7)
                .map(|_| (b'a' + (r.next() % 26) as u8) as char)
                .collect();
            format!(
                "{id}-{id}-{}: {i}",
                if i % 3 == 0 { "unknown" } else { &id }
            )
        })
        .collect::<Vec<_>>();
    workload!(
        fancy_repeats,
        (re, lines),
        |_| {},
        |s: (Regex, Vec<String>)| -> Vec<bool> {
            s.1.iter().map(|line| s.0.is_match(line).unwrap()).collect()
        },
        |_, out| digest(out.iter().map(|&x| x as u64))
    );
}

pub fn strsim_labels(r: &mut Rng) {
    let pairs = (0..220)
        .map(|_| {
            let label: Vec<_> = (0..30).map(|_| b'a' + (r.next() % 26) as u8).collect();
            let mut noisy = label.clone();
            noisy.swap(5, 6);
            noisy.remove(11);
            noisy[21] = b'-';
            (
                String::from_utf8(label).unwrap(),
                String::from_utf8(noisy).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    workload!(
        strsim_labels,
        pairs,
        |_| {},
        |s: Vec<(String, String)>| -> Vec<[u64; 3]> {
            s.iter()
                .map(|(a, b)| {
                    [
                        strsim::levenshtein(a, b) as u64,
                        strsim::damerau_levenshtein(a, b) as u64,
                        strsim::jaro_winkler(a, b).to_bits(),
                    ]
                })
                .collect()
        },
        |_, out| digest(out.iter().flatten().copied())
    );
}

pub fn rhai_eval(_: &mut Rng) {
    use rhai::Engine;
    let code = "let a=3; let b=5; for i in 0..4500 { let t=(a*31+b+i)%1000003; a=b; b=t; } b";
    workload!(
        rhai_eval,
        (Engine::new(), code),
        |_| {},
        |s: (Engine, &'static str)| -> i64 { s.0.eval::<i64>(s.1).unwrap() },
        |_, &x| digest([x as u64])
    );
}

pub fn naga_shaders(r: &mut Rng) {
    use naga::valid::{Capabilities, ValidationFlags, Validator};
    let mut code = String::new();
    for i in 0..90 {
        code.push_str(&format!(
            "fn shade{i}(p: vec3<f32>) -> vec3<f32> {{
            let n=normalize(p+vec3<f32>({}.0,1.0,2.0));
            return clamp(dot(n,p)*n+p,vec3<f32>(0.0),vec3<f32>(1.0));
        }}\n",
            r.next() % 50
        ));
    }
    workload!(
        naga_shaders,
        code,
        |_| {},
        |s: String| -> naga::Module {
            let module = naga::front::wgsl::parse_str(s).unwrap();
            let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
            black_box(validator.validate(&module).unwrap());
            module
        },
        |_, out| digest(format!("{:?}", out.functions).bytes().map(u64::from))
    );
}
