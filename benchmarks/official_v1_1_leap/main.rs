//! Official Pare v1.1 Progress Leap Benchmark Runner (Rust 2024, Native -O3 vs Pare-Fast 41-cert).
//!
//! Directly measures the v1.0 -> v1.1 leaps on:
//!   - Track 1 (1BRC & JSON/CSV): Stage-1 multi-hit bitmask indexing (`index_delim2`, `index_delim4`)
//!     on 8B stride, JSON 32 MiB, CSV 32 MiB, 1BRC 140 MB delimiters, and global statistics on 10M generated rows.
//!   - Track 3 (CLBG 25M DNA bases): Fused `vpshufb` `dna_revcomp` (pure + full E2E reverse-complement!),
//!     single-pass `count_bytes4` (`k-nucleotide` 1-mers!), and `ascii_to_upper`!
//!   - Track 4 (NEW â€” Quantized AI & IEEE-754 f32 FMA3): `dot_u7_i8` (`vpmaddubsw`), `dot_u8_i8`,
//!     `dot_i16_i32` (`vpmaddwd`), `fma_saxpy_f32`, `fma_relu_f32`!

use std::hint::black_box;
use std::time::Instant;

mod native_k {
    include!("kernels.rs");
}

#[path = "."]
mod pare_k {
    #[path = "pare_emitted/v11_index_delim4.rs"] pub mod index_delim4;
    #[path = "pare_emitted/v11_index_delim2.rs"] pub mod index_delim2;
    #[path = "pare_emitted/v11_count_bytes4.rs"] pub mod count_bytes4;
    #[path = "pare_emitted/v11_ascii_to_upper.rs"] pub mod ascii_to_upper;
    #[path = "pare_emitted/v11_dna_revcomp.rs"] pub mod dna_revcomp;
    #[path = "pare_emitted/v11_find_delim4.rs"] pub mod find_delim4;
    #[path = "pare_emitted/v11_find_non_ascii.rs"] pub mod find_non_ascii;
    #[path = "pare_emitted/v11_dot_i16.rs"] pub mod dot_i16;
    #[path = "pare_emitted/v11_dot_u8_i8.rs"] pub mod dot_u8_i8;
    #[path = "pare_emitted/v11_dot_u7_i8.rs"] pub mod dot_u7_i8;
    #[path = "pare_emitted/v11_fma_saxpy.rs"] pub mod fma_saxpy;
    #[path = "pare_emitted/v11_fma_relu.rs"] pub mod fma_relu;
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

fn lcg(st: &mut u64) -> u64 {
    *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *st
}

fn bench_pair<T: PartialEq + std::fmt::Debug>(
    track: &str,
    name: &str,
    bytes: usize,
    rounds: usize,
    mut run_nat: impl FnMut() -> T,
    mut run_par: impl FnMut() -> T,
) {
    let w1 = run_nat();
    let w2 = run_par();
    assert_eq!(w1, w2, "MISMATCH {track}::{name}");
    let mut tn = Vec::with_capacity(rounds);
    let mut tp = Vec::with_capacity(rounds);
    for r in 0..rounds {
        if r % 2 == 0 {
            let t0 = Instant::now(); let a = black_box(run_nat()); tn.push(t0.elapsed().as_nanos() as f64);
            let t1 = Instant::now(); let b = black_box(run_par()); tp.push(t1.elapsed().as_nanos() as f64);
            assert_eq!(a, b);
        } else {
            let t1 = Instant::now(); let b = black_box(run_par()); tp.push(t1.elapsed().as_nanos() as f64);
            let t0 = Instant::now(); let a = black_box(run_nat()); tn.push(t0.elapsed().as_nanos() as f64);
            assert_eq!(a, b);
        }
    }
    let mn = median(tn) / 1e6; // ms
    let mp = median(tp) / 1e6; // ms
    let sp = mn / mp;
    let gn = if bytes > 0 { (bytes as f64) / (mn * 1e6) } else { 0.0 };
    let gp = if bytes > 0 { (bytes as f64) / (mp * 1e6) } else { 0.0 };
    println!("RESULT\t{track}\t{name}\t{bytes}\t{mn:.4}\t{mp:.4}\t{sp:.3}\t{gn:.2}\t{gp:.2}");
}

// =============================================================================
// Track 1: 1BRC 10M Rows (Stage-1 Chunked) + JSON/CSV 32 MiB
// =============================================================================
const STATIONS: &[&[u8]] = &[
    b"Hamburg", b"Bulawayo", b"Palembang", b"St. John's", b"Cracow", b"Bridgetown",
    b"Istanbul", b"Roseau", b"Conakry", b"Tokyo", b"Reykjavik", b"San Francisco",
    b"Buenos Aires", b"Johannesburg", b"Singapore", b"Anchorage", b"Zurich", b"Nairobi",
    b"Melbourne", b"Toronto", b"Austin", b"Seattle", b"Chicago", b"Phoenix",
    b"Stockholm", b"Helsinki", b"Warsaw", b"Lisbon", b"Madrid", b"Athens",
    b"Cairo", b"Mumbai", b"Los Angeles", b"New York", b"London", b"Berlin",
];

fn gen_1brc(rows: usize) -> Vec<u8> {
    let mut rng = 0x1B8C_2026u64;
    let mut buf = Vec::with_capacity(rows * 15);
    for _ in 0..rows {
        buf.extend_from_slice(STATIONS[(lcg(&mut rng) >> 32) as usize % STATIONS.len()]);
        buf.push(b';');
        let t = ((lcg(&mut rng) >> 32) % 1000) as i32 - 300;
        if t < 0 { buf.push(b'-'); }
        let a = t.abs();
        let w = a / 10;
        let f = a % 10;
        if w >= 10 { buf.push(b'0' + (w / 10) as u8); }
        buf.push(b'0' + (w % 10) as u8);
        buf.push(b'.');
        buf.push(b'0' + f as u8);
        buf.push(b'\n');
    }
    buf
}

#[inline(always)]
fn parse_temp(s: &[u8]) -> i32 {
    let mut i = 0;
    let neg = if s[0] == b'-' { i = 1; true } else { false };
    let mut v = 0i32;
    while i < s.len() {
        let c = s[i];
        if c != b'.' { v = v * 10 + (c - b'0') as i32; }
        i += 1;
    }
    if neg { -v } else { v }
}

/// Simplified global statistics only. Hash collisions merge stations. See docs/pare-real-world-verdict.md.
fn run_1brc_stage1_e2e(
    buf: &[u8],
    idx2: fn(&[u8], u8, u8, &mut [u32]) -> usize,
    scratch: &mut [u32],
) -> (usize, i64, i32, i32) {
    let mut min_t = [i32::MAX; 64];
    let mut max_t = [i32::MIN; 64];
    let mut sum_t = [0i64; 64];
    let mut rows = 0usize;
    let chunk_cap = scratch.len();
    let mut base = 0usize;
    let n = buf.len();
    while base < n {
        // Align chunk end to a newline so every row inside chunk is complete
        let mut end = (base + chunk_cap).min(n);
        if end < n {
            while end > base && buf[end - 1] != b'\n' { end -= 1; }
        }
        let slice = &buf[base..end];
        let hits = idx2(slice, b';', b'\n', scratch);
        let mut line_start = 0usize;
        let mut k = 0usize;
        while k + 1 < hits {
            let semi = scratch[k] as usize;
            let nl = scratch[k + 1] as usize;
            let name = &slice[line_start..semi];
            let temp = parse_temp(&slice[semi + 1..nl]);
            let h = ((name[0] as usize).wrapping_mul(31) ^ (name[name.len() - 1] as usize) ^ name.len()) & 63;
            if temp < min_t[h] { min_t[h] = temp; }
            if temp > max_t[h] { max_t[h] = temp; }
            sum_t[h] += temp as i64;
            rows += 1;
            line_start = nl + 1;
            k += 2;
        }
        base = end;
    }
    (rows, sum_t.iter().sum(), *min_t.iter().min().unwrap(), *max_t.iter().max().unwrap())
}

fn run_chunked_index4(
    buf: &[u8],
    d0: u8, d1: u8, d2: u8, d3: u8,
    idx4: fn(&[u8], u8, u8, u8, u8, &mut [u32]) -> usize,
    scratch: &mut [u32],
) -> (usize, u64) {
    let mut total = 0usize;
    let mut chk = 0u64;
    let cap = scratch.len();
    for (ci, chunk) in buf.chunks(cap).enumerate() {
        let m = idx4(chunk, d0, d1, d2, d3, scratch);
        total += m;
        if m > 0 {
            chk = chk.wrapping_add((ci as u64) ^ (scratch[0] as u64) ^ (scratch[m - 1] as u64));
        }
    }
    (total, chk)
}

fn gen_json(bytes: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(bytes + 256);
    let mut i = 0usize;
    while buf.len() < bytes {
        buf.extend_from_slice(format!("{{\"id\":{i},\"user\":\"dev_{}\",\"lang\":\"en\",\"text\":\"Verified Rust SIMD parsing payload {i}\"}}\n", i % 997).as_bytes());
        i += 1;
    }
    buf.truncate(bytes);
    buf
}

fn gen_csv(bytes: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(bytes + 256);
    let mut i = 0usize;
    while buf.len() < bytes {
        buf.extend_from_slice(format!("{i},2026-12-20,us-east,srv-{},200,142,ok,\"msg_{i}\"\n", i % 64).as_bytes());
        i += 1;
    }
    buf.truncate(bytes);
    buf
}

fn gen_fasta_25m() -> Vec<u8> {
    const BASES: &[u8; 4] = b"ACGT";
    let mut rng = 0xFA57A001u64;
    let mut buf = Vec::with_capacity(25_600_000);
    for (seq, hdr) in [b">ONE Homo sapiens alu\n".as_slice(), b">TWO IUB ambiguity codes\n", b">THREE Homo sapiens frequency\n"].iter().enumerate() {
        buf.extend_from_slice(hdr);
        let bases = match seq { 0 => 5_000_000usize, 1 => 7_500_000, _ => 12_500_000 };
        let mut rem = bases;
        while rem > 0 {
            let line = rem.min(60);
            for _ in 0..line { buf.push(BASES[(lcg(&mut rng) >> 62) as usize]); }
            buf.push(b'\n');
            rem -= line;
        }
    }
    buf
}

/// Full End-to-End CLBG reverse-complement using `find_delim4`, `find_non_ascii`, AND fused `dna_revcomp`!
fn run_revcomp_v11_e2e(
    fasta: &[u8],
    out: &mut [u8],
    find_delim4: fn(&[u8], u8, u8, u8, u8) -> usize,
    find_non_ascii: fn(&[u8]) -> usize,
    dna_revcomp: fn(&mut [u8], &[u8]),
) -> u64 {
    assert_eq!(find_non_ascii(fasta), fasta.len());
    let mut pos = 0usize;
    let n = fasta.len();
    let mut seq_buf = Vec::with_capacity(13_000_000);
    let mut rev_buf = Vec::with_capacity(13_000_000);
    let mut write_pos = 0usize;
    while pos < n {
        // Header line `>...\n`
        let nl = find_delim4(&fasta[pos..], b'\n', b'\r', 0, b';');
        let hdr_end = (pos + nl + 1).min(n);
        out[write_pos..write_pos + (hdr_end - pos)].copy_from_slice(&fasta[pos..hdr_end]);
        write_pos += hdr_end - pos;
        pos = hdr_end;
        // Find next '>' header boundary
        let next_hdr_rel = find_delim4(&fasta[pos..], b'>', 0, b';', b'\r');
        let body = &fasta[pos..pos + next_hdr_rel];
        pos += next_hdr_rel;

        // Strip newlines into contiguous DNA sequence, run fused AVX2 dna_revcomp, re-wrap at 60 bytes!
        seq_buf.clear();
        for chunk in body.split(|&b| b == b'\n') {
            seq_buf.extend_from_slice(chunk);
        }
        rev_buf.resize(seq_buf.len(), 0);
        dna_revcomp(&mut rev_buf, &seq_buf);
        for line in rev_buf.chunks(60) {
            out[write_pos..write_pos + line.len()].copy_from_slice(line);
            write_pos += line.len();
            out[write_pos] = b'\n';
            write_pos += 1;
        }
    }
    let mut h = 0xcbf29ce484222325u64;
    for &b in &out[..write_pos] { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
    h ^ (write_pos as u64)
}

fn main() {
    println!("HEADER\ttrack\tbench\tbytes\tnative_ms\tpare_ms\tspeedup\tnative_gbs\tpare_gbs");

    // -------------------------------------------------------------------------
    // TRACK 1 v1.1: Stage-1 Bitmask Indexing (1BRC, JSON, CSV, 8B stride!)
    // -------------------------------------------------------------------------
    let mut idx_scratch_n = vec![0u32; 65_536];
    let mut idx_scratch_p = vec![0u32; 65_536];

    // 1a. 8-byte fixed stride (was 0.59x in v1.0!)
    let mut stride8 = vec![b'x'; 32 * 1024 * 1024];
    for i in (7..stride8.len()).step_by(8) { stride8[i] = b','; }
    bench_pair("1BRC_v11", "stage1_stride_8B_32MB", stride8.len(), 9,
        || run_chunked_index4(black_box(&stride8), b',', b':', b'"', b'\n', native_k::v11_index_delim4, &mut idx_scratch_n),
        || run_chunked_index4(black_box(&stride8), b',', b':', b'"', b'\n', pare_k::index_delim4::v11_index_delim4, &mut idx_scratch_p),
    );

    // 1b. JSON 32 MiB structural indexing (was 1.12x in v1.0!)
    let json32 = gen_json(32 * 1024 * 1024);
    bench_pair("1BRC_v11", "stage1_json_structural_32MB", json32.len(), 9,
        || run_chunked_index4(black_box(&json32), b',', b':', b'"', b'\n', native_k::v11_index_delim4, &mut idx_scratch_n),
        || run_chunked_index4(black_box(&json32), b',', b':', b'"', b'\n', pare_k::index_delim4::v11_index_delim4, &mut idx_scratch_p),
    );

    // 1c. CSV 32 MiB structural indexing (was 0.82x in v1.0!)
    let csv32 = gen_csv(32 * 1024 * 1024);
    bench_pair("1BRC_v11", "stage1_csv_structural_32MB", csv32.len(), 9,
        || run_chunked_index4(black_box(&csv32), b',', b'"', b'\n', b'\r', native_k::v11_index_delim4, &mut idx_scratch_n),
        || run_chunked_index4(black_box(&csv32), b',', b'"', b'\n', b'\r', pare_k::index_delim4::v11_index_delim4, &mut idx_scratch_p),
    );

    // 1d. 1BRC 10M rows (140 MB): Stage-1 delimiter indexing and global statistics.
    let data_1brc = gen_1brc(10_000_000);
    let len_1brc = data_1brc.len();
    bench_pair("1BRC_v11", "stage1_1brc_delims_140MB", len_1brc, 7,
        || {
            let mut tot = 0usize;
            for ch in data_1brc.chunks(65_536) { tot += native_k::v11_index_delim2(black_box(ch), b';', b'\n', &mut idx_scratch_n); }
            tot
        },
        || {
            let mut tot = 0usize;
            for ch in data_1brc.chunks(65_536) { tot += pare_k::index_delim2::v11_index_delim2(black_box(ch), b';', b'\n', &mut idx_scratch_p); }
            tot
        },
    );
    bench_pair("1BRC_v11", "stage1_weather_global_stats_10M_rows", len_1brc, 5,
        || run_1brc_stage1_e2e(black_box(&data_1brc), native_k::v11_index_delim2, &mut idx_scratch_n),
        || run_1brc_stage1_e2e(black_box(&data_1brc), pare_k::index_delim2::v11_index_delim2, &mut idx_scratch_p),
    );

    // -------------------------------------------------------------------------
    // TRACK 3 v1.1: CLBG 25M DNA Bases (`dna_revcomp`, `count_bytes4`, `ascii_to_upper`)
    // -------------------------------------------------------------------------
    let fasta25 = gen_fasta_25m();
    let len_fasta = fasta25.len();
    let mut rc_out_n = vec![0u8; len_fasta + 1024];
    let mut rc_out_p = vec![0u8; len_fasta + 1024];

    // 3a. Pure 25.4 MB fused `dna_revcomp`
    bench_pair("CLBG_v11", "clbg_dna_revcomp_pure_25MB", len_fasta * 2, 7,
        || { native_k::v11_dna_revcomp(&mut rc_out_n[..len_fasta], black_box(&fasta25)); rc_out_n[0] ^ rc_out_n[len_fasta - 1] },
        || { pare_k::dna_revcomp::v11_dna_revcomp(&mut rc_out_p[..len_fasta], black_box(&fasta25)); rc_out_p[0] ^ rc_out_p[len_fasta - 1] },
    );
    // 3b. Full End-to-End CLBG `reverse-complement` (in memory, 25M bases â€” was 1.37x in v1.0!)
    bench_pair("CLBG_v11", "clbg_revcomp_e2e_v11_25MB", len_fasta, 5,
        || run_revcomp_v11_e2e(black_box(&fasta25), &mut rc_out_n, native_k::v11_find_delim4, native_k::v11_find_non_ascii, native_k::v11_dna_revcomp),
        || run_revcomp_v11_e2e(black_box(&fasta25), &mut rc_out_p, pare_k::find_delim4::v11_find_delim4, pare_k::find_non_ascii::v11_find_non_ascii, pare_k::dna_revcomp::v11_dna_revcomp),
    );
    // 3c. CLBG `k-nucleotide` single-pass 4-base A/C/G/T histogram (25.4 MB)
    bench_pair("CLBG_v11", "clbg_knuc_count_bytes4_25MB", len_fasta, 9,
        || { let mut h = [0usize; 4]; native_k::v11_count_bytes4(black_box(&fasta25), b'A', b'C', b'G', b'T', &mut h); h },
        || { let mut h = [0usize; 4]; pare_k::count_bytes4::v11_count_bytes4(black_box(&fasta25), b'A', b'C', b'G', b'T', &mut h); h },
    );
    // 3d. Pure in-place ASCII uppercase (4 MiB L3)
    let upper_seed: Vec<u8> = (0..4 * 1024 * 1024).map(|i| b'a' + (i % 26) as u8).collect();
    {
        let mut u1 = upper_seed.clone();
        let mut u2 = upper_seed.clone();
        let mut tn = Vec::new(); let mut tp = Vec::new();
        for r in 0..9 {
            u1.copy_from_slice(&upper_seed); u2.copy_from_slice(&upper_seed);
            if r % 2 == 0 {
                let s0 = Instant::now(); native_k::v11_ascii_to_upper(black_box(&mut u1)); tn.push(s0.elapsed().as_nanos() as f64);
                let s1 = Instant::now(); pare_k::ascii_to_upper::v11_ascii_to_upper(black_box(&mut u2)); tp.push(s1.elapsed().as_nanos() as f64);
            } else {
                let s1 = Instant::now(); pare_k::ascii_to_upper::v11_ascii_to_upper(black_box(&mut u2)); tp.push(s1.elapsed().as_nanos() as f64);
                let s0 = Instant::now(); native_k::v11_ascii_to_upper(black_box(&mut u1)); tn.push(s0.elapsed().as_nanos() as f64);
            }
            assert_eq!(u1, u2);
        }
        let mn = median(tn) / 1e6; let mp = median(tp) / 1e6;
        println!("RESULT\tCLBG_v11\tlut_ascii_to_upper_pure_4MB\t{}\t{mn:.4}\t{mp:.4}\t{:.3}\t{:.2}\t{:.2}", upper_seed.len() * 2, mn / mp, (upper_seed.len() * 2) as f64 / (mn * 1e6), (upper_seed.len() * 2) as f64 / (mp * 1e6));
    }

    // -------------------------------------------------------------------------
    // TRACK 4 (NEW): Quantized AI Dot Products & IEEE-754 f32 AVX2+FMA3
    // -------------------------------------------------------------------------
    let mut rng = 0xA1F32_9988u64;
    // L2-resident (128 KiB input vectors) AND L1-hot (4 KiB vectors, batched 1024x for accuracy)
    let n_ai_l2 = 131_072usize; // 128 KiB of i8/u8 (typical LLM hidden dim * 32)
    let a_u8: Vec<u8> = (0..n_ai_l2).map(|_| (lcg(&mut rng) >> 56) as u8).collect();
    let a_u7: Vec<u8> = a_u8.iter().map(|&x| x & 0x7f).collect();
    let b_i8: Vec<i8> = (0..n_ai_l2).map(|_| (lcg(&mut rng) >> 56) as i8).collect();
    let a_i16: Vec<i16> = (0..65_536).map(|_| (lcg(&mut rng) >> 48) as i16).collect();
    let b_i16: Vec<i16> = (0..65_536).map(|_| (lcg(&mut rng) >> 48) as i16).collect();

    bench_pair("AI_FP_v11", "ai_dot_u7_i8_vpmaddubsw_128KB", n_ai_l2 * 2 * 64, 11,
        || { let mut s = 0i32; for _ in 0..64 { s = s.wrapping_add(native_k::v11_dot_u7_i8(black_box(&a_u7), black_box(&b_i8))); } s },
        || { let mut s = 0i32; for _ in 0..64 { s = s.wrapping_add(pare_k::dot_u7_i8::v11_dot_u7_i8(black_box(&a_u7), black_box(&b_i8))); } s },
    );
    bench_pair("AI_FP_v11", "ai_dot_u7_i8_vpmaddubsw_4KB_L1", 4096 * 2 * 2048, 11,
        || { let mut s = 0i32; for _ in 0..2048 { s = s.wrapping_add(native_k::v11_dot_u7_i8(black_box(&a_u7[..4096]), black_box(&b_i8[..4096]))); } s },
        || { let mut s = 0i32; for _ in 0..2048 { s = s.wrapping_add(pare_k::dot_u7_i8::v11_dot_u7_i8(black_box(&a_u7[..4096]), black_box(&b_i8[..4096]))); } s },
    );
    bench_pair("AI_FP_v11", "ai_dot_u8_i8_fullrange_128KB", n_ai_l2 * 2 * 64, 11,
        || { let mut s = 0i32; for _ in 0..64 { s = s.wrapping_add(native_k::v11_dot_u8_i8(black_box(&a_u8), black_box(&b_i8))); } s },
        || { let mut s = 0i32; for _ in 0..64 { s = s.wrapping_add(pare_k::dot_u8_i8::v11_dot_u8_i8(black_box(&a_u8), black_box(&b_i8))); } s },
    );
    bench_pair("AI_FP_v11", "ai_dot_i16_i32_vpmaddwd_128KB", 65_536 * 4 * 64, 11,
        || { let mut s = 0i32; for _ in 0..64 { s = s.wrapping_add(native_k::v11_dot_i16(black_box(&a_i16), black_box(&b_i16))); } s },
        || { let mut s = 0i32; for _ in 0..64 { s = s.wrapping_add(pare_k::dot_i16::v11_dot_i16(black_box(&a_i16), black_box(&b_i16))); } s },
    );

    // IEEE-754 f32 AVX2+FMA3 (L2 128 KiB = 32,768 f32 elements)
    let f_src: Vec<f32> = (0..32_768).map(|i| ((i as i32) - 16_384) as f32 * 0.015625).collect();
    let f_init: Vec<f32> = (0..32_768).map(|i| (i % 17) as f32 * 0.125).collect();
    let mut fd1 = f_init.clone();
    let mut fd2 = f_init.clone();
    bench_pair("AI_FP_v11", "fp_fma_saxpy_f32_128KB", 32_768 * 12 * 128, 11,
        || { fd1.copy_from_slice(&f_init); for _ in 0..128 { native_k::v11_fma_saxpy(black_box(&mut fd1), black_box(&f_src), 1.0009765625); } fd1[100].to_bits() },
        || { fd2.copy_from_slice(&f_init); for _ in 0..128 { pare_k::fma_saxpy::v11_fma_saxpy(black_box(&mut fd2), black_box(&f_src), 1.0009765625); } fd2[100].to_bits() },
    );
    bench_pair("AI_FP_v11", "fp_fma_relu_f32_128KB", 32_768 * 8 * 128, 11,
        || { for _ in 0..128 { native_k::v11_fma_relu(black_box(&mut fd1), black_box(&f_src), 1.75, -0.5); } fd1[100].to_bits() },
        || { for _ in 0..128 { pare_k::fma_relu::v11_fma_relu(black_box(&mut fd2), black_box(&f_src), 1.75, -0.5); } fd2[100].to_bits() },
    );
}
