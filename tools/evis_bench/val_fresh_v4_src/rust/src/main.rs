//! Same clock and Callgrind boundary as Val-Fresh. Generate data and digest
//! outputs outside work_NAME, and check every repetition in the process.
use std::hint::black_box;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn digest(words: impl IntoIterator<Item = u64>) -> u64 {
    words.into_iter().fold(0xcbf2_9ce4_8422_2325, |s, x| {
        let z = (s ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z ^ (z >> 29)
    })
}

fn drive<S, O>(
    name: &str,
    mut state: S,
    prepare: impl Fn(&mut S),
    work: fn(&mut S) -> O,
    sum: impl Fn(&S, &O) -> u64,
) {
    let reps = std::env::var("REPS")
        .map_or(1, |v| v.parse::<usize>().unwrap())
        .max(1);
    let mut times = Vec::with_capacity(reps);
    let mut result = None;
    for _ in 0..reps {
        prepare(&mut state);
        let start = Instant::now();
        let out = black_box(work(black_box(&mut state)));
        times.push(start.elapsed().as_nanos());
        let got = sum(&state, &out);
        assert_eq!(*result.get_or_insert(got), got, "{name} changed result");
    }
    println!("{name} {:016x}", result.unwrap());
    let first = times[0];
    let rest = &mut times[usize::from(reps > 1)..];
    rest.sort_unstable();
    eprintln!("{first} {}", rest[rest.len() / 2]);
}

// A distinct, unmangled entry point for each --toggle-collect boundary.
macro_rules! workload {
    ($name:ident, $state:expr, $prepare:expr, |$s:ident: $ty:ty| -> $out:ty $body:block, $sum:expr) => {{
        #[inline(never)]
        #[unsafe(export_name=concat!("work_",stringify!($name)))]
        fn work($s: &mut $ty) -> $out $body
        drive(stringify!($name),$state,$prepare,work,$sum)
    }};
}

mod compute;
mod data;
mod media;

fn main() {
    let mut rng = Rng(0x75204);
    let name = std::env::args().nth(1).unwrap();
    let run = match name.as_str() {
        "sux_rank" => data::sux_rank,
        "qfilter_lookup" => data::qfilter_lookup,
        "earcutr_coast" => compute::earcutr_coast,
        "yee_fields" => compute::yee_fields,
        "splr_queens" => compute::splr_queens,
        "matching_pairs" => compute::matching_pairs,
        "sorting_heap" => data::sorting_heap,
        "fuzzy_paths" => data::fuzzy_paths,
        "statrs_quantiles" => compute::statrs_quantiles,
        "kiddo_neighbors" => compute::kiddo_neighbors,
        "koto_recurrence" => data::koto_recurrence,
        "pest_records" => data::pest_records,
        "bnum_division" => compute::bnum_division,
        "chfft_audio" => media::chfft_audio,
        "adpcm_encode" => media::adpcm_encode,
        "prost_telemetry" => media::prost_telemetry,
        "exr_tiles" => media::exr_tiles,
        _ => panic!("unknown workload {name}"),
    };
    run(&mut rng);
}
