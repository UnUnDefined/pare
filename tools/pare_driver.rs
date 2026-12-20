//! Pare ablation, adversarial mixed-regime, const-generic, and safety verification driver.
//! Compile beside `pare_module.rs` with `-C opt-level=3 -C target-cpu=native`.

use std::{
    hint::black_box,
    io::{self, BufRead},
    panic::{self, AssertUnwindSafe},
    time::Instant,
};

mod pare_module;

pub type Op = fn(&mut [u32], &[u32], u32);
type Choice = (&'static str, Op);

fn apply_oracle(dst: &mut [u32], src: &[u32], k: u32) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = pare_module::oracle(*d, s, k);
    }
}

fn check_mismatches(choices: &[Choice]) -> usize {
    let mut checked = 0;
    // Test length mismatch panics BEFORE write specifically across EVERY collapse-guard corner key!
    let keys = [0u32, 1, 7, 16, 0xFFFF_FFF7, 0xFFFF_FFF8, u32::MAX];
    for &(name, op) in choices {
        for &k in &keys {
            for (n, m) in [(0, 1), (1, 0), (7, 8), (8, 7), (31, 32), (64, 65)] {
                let mut dst = vec![0xdead_beef; n];
                let src = vec![0x3141_5926; m];
                let original = panic::take_hook();
                panic::set_hook(Box::new(|_| {}));
                let caught = panic::catch_unwind(AssertUnwindSafe(|| op(&mut dst, &src, k)));
                panic::set_hook(original);
                assert!(
                    caught.is_err(),
                    "{name} accepted unequal lengths ({n}, {m}) under key {k:#x}"
                );
                assert!(
                    dst.iter().all(|&x| x == 0xdead_beef),
                    "{name} modified dst before panicking under key {k:#x}"
                );
                checked += 1;
            }
        }
    }
    checked
}

fn differential(choices: &[Choice]) -> usize {
    let mut count = 0;
    let mut rng = 0x6a09_e667u32;
    let mut random = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };
    const EDGE: [u32; 9] = [
        0,
        1,
        2,
        16,
        1234567,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_fff8,
        u32::MAX,
    ];
    for n in (0..=80).chain([127, 128, 129, 255, 256, 257, 1023, 1024, 1025]) {
        let mut src: Vec<_> = (0..n + 16).map(|_| random()).collect();
        let mut initial: Vec<_> = (0..n + 16).map(|_| random()).collect();
        for (idx, &v) in EDGE.iter().enumerate() {
            src[idx] = v;
            initial[idx] = v;
        }
        let mut want = initial.clone();
        let mut got = initial.clone();
        for &k in EDGE.iter().chain(&[random()]) {
            for s in [0, 1, 4, 8, 12, 15] {
                let input = &src[s..s + n];
                for d in [0, 1, 4, 8, 12, 15] {
                    want.copy_from_slice(&initial);
                    apply_oracle(&mut want[d..d + n], input, k);
                    for &(name, op) in choices {
                        got.copy_from_slice(&initial);
                        op(&mut got[d..d + n], input, k);
                        if got != want {
                            let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap();
                            panic!(
                                "{name} n={n} src={s} dst={d} k={k:#x} idx={i}: got {}, want {}",
                                got[i], want[i]
                            );
                        }
                        count += 1;
                    }
                }
            }
        }
    }
    // Also exercise const-generic entries
    let mut d1 = [1234567u32; 1];
    let s1 = [0x9e37_79b9u32; 1];
    pare_module::apply_fixed::<1>(&mut d1, &s1, 7);
    assert_eq!(d1[0], pare_module::oracle(1234567, 0x9e37_79b9, 7));

    let mut d31 = [42u32; 31];
    let s31 = [99u32; 31];
    pare_module::apply_fixed::<31>(&mut d31, &s31, 0xFFFF_FFF8);
    for i in 0..31 {
        assert_eq!(d31[i], pare_module::oracle(42, 99, 0xFFFF_FFF8));
    }

    for &k_const in &[0u32, 1, u32::MAX] {
        let mut dst = vec![123u32; 73];
        let src = vec![456u32; 73];
        let mut want = dst.clone();
        apply_oracle(&mut want, &src, k_const);
        match k_const {
            0 => pare_module::apply_const_key::<0>(&mut dst, &src),
            1 => pare_module::apply_const_key::<1>(&mut dst, &src),
            _ => pare_module::apply_const_key::<{ u32::MAX }>(&mut dst, &src),
        }
        assert_eq!(dst, want, "apply_const_key::<{k_const:#x}> mismatch");
        count += 1;
    }
    count
}

#[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
mod guard {
    use super::{pare_module, Choice};
    use std::{ffi::c_void, io, ptr, slice};

    const READ: i32 = 1;
    const WRITE: i32 = 2;
    const PRIVATE_ANON: i32 = 0x02 | 0x20;

    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64)
            -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    struct Pages {
        base: *mut c_void,
        page: usize,
    }

    impl Pages {
        fn new() -> Self {
            let page = unsafe { getpagesize() } as usize;
            let base = unsafe { mmap(ptr::null_mut(), 3 * page, 0, PRIVATE_ANON, -1, 0) };
            assert!(base.addr() != usize::MAX && !base.is_null(), "mmap: {}", io::Error::last_os_error());
            let p = Self { base, page };
            p.protect(READ | WRITE);
            p
        }
        fn middle(&self) -> *mut u32 {
            self.base.wrapping_byte_add(self.page).cast()
        }
        fn protect(&self, prot: i32) {
            let status = unsafe { mprotect(self.middle().cast(), self.page, prot) };
            assert_eq!(status, 0, "mprotect: {}", io::Error::last_os_error());
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            unsafe { munmap(self.base, 3 * self.page) };
        }
    }

    pub fn run(choices: &[Choice]) -> usize {
        let src = Pages::new();
        let dst = Pages::new();
        let words = src.page / size_of::<u32>();
        unsafe { slice::from_raw_parts_mut(src.middle(), words) }.fill(0x8000_0003);
        src.protect(READ);
        let input = unsafe { slice::from_raw_parts(src.middle(), words) };
        let output = unsafe { slice::from_raw_parts_mut(dst.middle(), words) };
        let expected = pare_module::oracle(17, 0x8000_0003, 7);
        let mut count = 0;
        for &(name, op) in choices {
            for n in (0..=64).chain(256..=287) {
                for s in [0, words - n] {
                    for d in [0, words - n] {
                        output.fill(17);
                        op(&mut output[d..d + n], &input[s..s + n], 7);
                        assert!(
                            output[..d].iter().all(|&x| x == 17)
                                && output[d..d + n].iter().all(|&x| x == expected)
                                && output[d + n..].iter().all(|&x| x == 17),
                            "{name} guard page failure n={n} s={s} d={d}"
                        );
                        count += 1;
                    }
                }
            }
        }
        count
    }
}

fn check() {
    let mut choices: Vec<Choice> = vec![("native_orig", pare_module::native_orig)];
    choices.extend_from_slice(pare_module::CHOICES);
    let mismatches = check_mismatches(&choices);
    let differential = differential(&choices);
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    let guards = guard::run(&choices);
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")))]
    let guards = 0;
    println!(
        r#"{{"operations":{},"differential":{differential},"mismatches":{mismatches},"guard_placements":{guards}}}"#,
        choices.len()
    );
}

fn buffer(n: usize, residue: usize, mem: &mut [u32]) -> &mut [u32] {
    assert!(residue < 64 && residue % 4 == 0);
    let start = mem.as_ptr().align_offset(64) + residue / 4;
    let slice = &mut mem[start..start + n];
    assert_eq!(slice.as_ptr().addr() % 64, residue);
    slice
}

#[inline(never)]
fn batch_fixed(op: Op, dst: &mut [u32], src: &[u32], k: u32, initial: u32, reps: u64) -> u64 {
    dst.fill(initial);
    let op = black_box(op);
    let k = black_box(k);
    let start = Instant::now();
    for _ in 0..reps {
        op(dst, src, k);
    }
    let ns = start.elapsed().as_nanos() as u64;
    black_box(dst);
    ns.max(1)
}

fn resolve(name: &str) -> Op {
    if name == "native_orig" {
        return pare_module::native_orig;
    }
    pare_module::CHOICES
        .iter()
        .find(|(tag, _)| *tag == name)
        .unwrap_or_else(|| panic!("unknown operation {name}"))
        .1
}

fn bench_fixed(line: &str) {
    let mut fields = line.split_whitespace();
    let n: usize = fields.next().unwrap().parse().unwrap();
    let s: usize = fields.next().unwrap().parse().unwrap();
    let d: usize = fields.next().unwrap().parse().unwrap();
    let seed: usize = fields.next().unwrap().parse().unwrap();
    let pairs: usize = fields.next().unwrap().parse().unwrap();
    let micros: usize = fields.next().unwrap().parse().unwrap();
    let key_mode = fields.next().unwrap();
    let mut jobs: Vec<_> = fields.map(|name| (name, resolve(name))).collect();
    assert!(!jobs.is_empty());

    let pad = 32 + (seed % 128) * 16;
    let mut source: Vec<_> = (0..n + pad)
        .map(|i| (i as u32 ^ seed as u32).wrapping_mul(0x9e37_79b9).rotate_left(17))
        .collect();
    let mut dest = vec![0; n + 2 * pad];
    let src = &*buffer(n, s, &mut source);
    let dst = buffer(n, d, &mut dest);
    let k = match key_mode {
        "ordinary" => 0x9876_5431u32 ^ (seed as u32).wrapping_mul(0x14236) | 3,
        "zero" => 0u32,
        "one" => 1u32,
        "all_ones" => u32::MAX,
        "threshold_hi" => 0xFFFF_FFF8u32,
        "pow2" => 16u32,
        other => other.parse::<u32>().expect("numeric key or mode"),
    };
    let initial = 0xfedc_ba05 ^ (seed as u32).wrapping_mul(0x6ac47);
    let target = micros as u64 * 1000;
    let mut reps = 1u64;
    let mut expected = vec![initial; n];
    apply_oracle(&mut expected, src, k);

    // Warm up & verify correctness on 1 rep, calibrate reps so each sample >= target ns
    for &(_, op) in &jobs {
        dst.fill(initial);
        op(dst, src, k);
        assert_eq!(dst, &expected[..], "bench_fixed verification mismatch");
    }
    loop {
        let elapsed = batch_fixed(pare_module::native_orig, dst, src, k, initial, reps);
        if elapsed >= target || reps >= 200_000 {
            break;
        }
        reps = (reps * 2).min(200_000);
    }

    for round in 0..pairs {
        for &(name, op) in &jobs {
            let (a, b) = if round % 2 == 0 {
                (
                    batch_fixed(pare_module::native_orig, dst, src, k, initial, reps),
                    batch_fixed(op, dst, src, k, initial, reps),
                )
            } else {
                let t = batch_fixed(op, dst, src, k, initial, reps);
                (batch_fixed(pare_module::native_orig, dst, src, k, initial, reps), t)
            };
            println!("{n},{s},{d},{key_mode},{name},{round},{reps},{a},{b}");
        }
        jobs.rotate_left(1);
    }
}

// 64 KiB I-cache / BTB stressor: 64 distinct unrolled #[inline(never)] code blocks
macro_rules! icache_stub {
    ($name:ident, $c:expr) => {
        #[inline(never)]
        fn $name(mut x: u64) -> u64 {
            for i in 0..16u64 {
                x = x.wrapping_mul(6364136223846793005 ^ $c).wrapping_add(i ^ $c);
                x ^= x.rotate_left(13);
                x = x.wrapping_add(0x9e37_79b9_7f4a_7c15 ^ ($c * 17));
            }
            black_box(x)
        }
    };
}
icache_stub!(ic0, 1); icache_stub!(ic1, 2); icache_stub!(ic2, 3); icache_stub!(ic3, 4);
icache_stub!(ic4, 5); icache_stub!(ic5, 6); icache_stub!(ic6, 7); icache_stub!(ic7, 8);
icache_stub!(ic8, 9); icache_stub!(ic9, 10); icache_stub!(ic10, 11); icache_stub!(ic11, 12);
icache_stub!(ic12, 13); icache_stub!(ic13, 14); icache_stub!(ic14, 15); icache_stub!(ic15, 16);

#[inline(never)]
fn thrash_icache(seed: u64) -> u64 {
    let fns: [fn(u64) -> u64; 16] = [
        ic0, ic1, ic2, ic3, ic4, ic5, ic6, ic7, ic8, ic9, ic10, ic11, ic12, ic13, ic14, ic15,
    ];
    let mut x = seed;
    for &f in &fns {
        x = f(x);
    }
    black_box(x)
}

/// Adversarial mixed-regime + cold-I-cache stress benchmark (2,048 unpredictable calls in batches).
fn bench_mixed(args: &[String]) {
    let seed: u64 = args[0].parse().unwrap();
    let pairs: usize = args[1].parse().unwrap();
    let cold_icache: bool = args[2] == "1";
    let mut jobs: Vec<_> = args[3..].iter().map(|s| (s.as_str(), resolve(s))).collect();

    const LENS: [usize; 23] = [
        1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 257, 513, 1024, 4096, 16384,
        65536,
    ];
    const OFFSETS: [(usize, usize); 4] = [(0, 0), (0, 16), (4, 4), (32, 48)];

    let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // Build 512 unpredictable call specs (run 4 batches = 2048 calls total per pair!)
    let mut schedule = Vec::with_capacity(512);
    for _ in 0..512 {
        let len = LENS[(next_u64() as usize) % LENS.len()];
        let (so, doff) = OFFSETS[(next_u64() as usize) % OFFSETS.len()];
        let roll = next_u64() % 100;
        let k = if roll < 5 {
            0u32
        } else if roll < 10 {
            1u32
        } else if roll < 15 {
            u32::MAX
        } else {
            (next_u64() as u32) | 3
        };
        schedule.push((len, so, doff, k));
    }

    let max_n = 65536usize;
    let mut src_mem: Vec<u32> = (0..max_n + 64).map(|i| (i as u32).wrapping_mul(0x9e37_79b9)).collect();
    let mut dst_mem = vec![0x1234_5678u32; max_n + 64];

    let mut run_sched = |op: Op, reps: usize| -> u64 {
        let op = black_box(op);
        let mut total_ns = 0u64;
        for _ in 0..reps {
            if cold_icache {
                black_box(thrash_icache(seed));
            }
            let start = Instant::now();
            for &(len, so, doff, k) in &schedule {
                let s_slice = &*buffer(len, so, &mut src_mem);
                let d_slice = buffer(len, doff, &mut dst_mem);
                op(d_slice, s_slice, black_box(k));
            }
            total_ns += start.elapsed().as_nanos() as u64;
            black_box(&dst_mem);
        }
        total_ns.max(1)
    };

    for round in 0..pairs {
        for &(name, op) in &jobs {
            let (a, b) = if round % 2 == 0 {
                (run_sched(pare_module::native_orig, 4), run_sched(op, 4))
            } else {
                let t = run_sched(op, 4);
                (run_sched(pare_module::native_orig, 4), t)
            };
            println!("mixed,{cold_icache},{name},{round},2048,{a},{b}");
        }
        jobs.rotate_left(1);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("check") => check(),
        Some("bench_fixed") => {
            if cfg!(debug_assertions) || !cfg!(target_feature = "avx2") {
                panic!("build a native AVX2 release driver");
            }
            for line in io::stdin().lock().lines() {
                let l = line.unwrap();
                if !l.trim().is_empty() {
                    bench_fixed(&l);
                }
            }
        }
        Some("bench_mixed") => {
            if cfg!(debug_assertions) || !cfg!(target_feature = "avx2") {
                panic!("build a native AVX2 release driver");
            }
            bench_mixed(&args[2..]);
        }
        _ => panic!("use check | bench_fixed | bench_mixed"),
    }
}
