//! Offline worker for a trusted, generated u32 transform. Compile beside generated.rs.
use std::{
    hint::black_box,
    io::{self, BufRead},
    panic::{self, AssertUnwindSafe},
    time::Instant,
};

mod generated;
#[cfg(four_updates)]
pub type Scale = [u32; 4];
#[cfg(not(four_updates))]
pub type Scale = u32;

#[cfg(four_updates)]
fn keys(k: u32) -> Scale {
    [
        k,
        k.wrapping_mul(0x9e37_79b9).wrapping_add(3),
        k.rotate_right(7) ^ 0x65b1_2539,
        k.wrapping_add(0x53c9_78af).rotate_left(13),
    ]
}
#[cfg(not(four_updates))]
fn keys(k: u32) -> Scale {
    k
}

pub type Op = fn(&mut [u32], &[u32], Scale);
type Choice = (&'static str, Op);

fn apply_oracle(dst: &mut [u32], src: &[u32], k: Scale) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = generated::oracle(*d, s, k);
    }
}

fn check_mismatches(choices: &[Choice]) -> usize {
    let mut checked = 0;
    for &(name, op) in choices {
        for (n, m) in [
            (0, 1),
            (1, 0),
            (7, 8),
            (9, 8),
            (31, 32),
            (33, 32),
            (256, 257),
            (257, 256),
        ] {
            let mut dst = vec![0xdead_beef; n];
            let src = vec![0x3141_5926; m];
            // Suppress the expected panic only for this call. The worker is single-threaded.
            let original = panic::take_hook();
            panic::set_hook(Box::new(|_| {}));
            let caught = panic::catch_unwind(AssertUnwindSafe(|| op(&mut dst, &src, keys(7))));
            panic::set_hook(original);
            assert!(
                caught.is_err(),
                "{name} accepted unequal lengths {n} and {m}"
            );
            assert!(
                dst.iter().all(|&x| x == 0xdead_beef),
                "{name} changed dst before panicking"
            );
            checked += 1;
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
    const EDGE: [u32; 6] = [0, 1, 2, 0x7fff_ffff, 0x8000_0000, u32::MAX];
    for n in (0..=80).chain([127, 128, 129, 255, 256, 257, 1023, 1024, 1025]) {
        let mut src: Vec<_> = (0..n + 16).map(|_| random()).collect();
        let mut initial: Vec<_> = (0..n + 16).map(|_| random()).collect();
        src[..EDGE.len()].copy_from_slice(&EDGE);
        initial[..EDGE.len()].copy_from_slice(&EDGE);
        let mut want = initial.clone();
        let mut got = initial.clone();
        for k in EDGE.into_iter().chain([random()]) {
            let k = keys(k);
            // Fixed allocations allow both pointers to sweep every u32 residue mod 64.
            for s in 0..16 {
                let input = &src[s..s + n];
                for d in 0..16 {
                    want.copy_from_slice(&initial);
                    apply_oracle(&mut want[d..d + n], input, k);
                    for &(name, op) in choices {
                        got.copy_from_slice(&initial);
                        op(&mut got[d..d + n], input, k);
                        // Include both canaries, not just the result slice.
                        if got != want {
                            let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap();
                            panic!(
                                "{name} n={n} src={s} dst={d} k={k:?} index={i}: got {}, expected {}",
                                got[i], want[i]
                            );
                        }
                        count += 1;
                    }
                }
            }
        }
    }
    count
}

#[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
mod guard {
    use super::{generated, Choice};
    use std::{ffi::c_void, io, ptr, slice};

    const READ: i32 = 1;
    const WRITE: i32 = 2;
    const PRIVATE_ANON: i32 = 0x02 | 0x20;

    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    struct Pages {
        base: *mut c_void,
        page: usize,
    }

    impl Pages {
        fn new() -> Self {
            // SAFETY: anonymous private mapping. The outer pages remain inaccessible.
            let page = unsafe { getpagesize() } as usize;
            let base = unsafe { mmap(ptr::null_mut(), 3 * page, 0, PRIVATE_ANON, -1, 0) };
            assert!(
                base.addr() != usize::MAX && !base.is_null(),
                "mmap: {}",
                io::Error::last_os_error()
            );
            let mapping = Self { base, page };
            mapping.protect(READ | WRITE);
            mapping
        }

        fn middle(&self) -> *mut u32 {
            self.base.wrapping_byte_add(self.page).cast()
        }

        fn protect(&self, prot: i32) {
            // SAFETY: one page inside a live page-aligned mapping.
            let status = unsafe { mprotect(self.middle().cast(), self.page, prot) };
            assert_eq!(status, 0, "mprotect: {}", io::Error::last_os_error());
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: no references are used after either mapping drops.
            unsafe { munmap(self.base, 3 * self.page) };
        }
    }

    pub fn run(choices: &[Choice]) -> usize {
        let src = Pages::new();
        let dst = Pages::new();
        let words = src.page / size_of::<u32>();
        // SAFETY: the middle page is aligned and writable while initializing.
        unsafe { slice::from_raw_parts_mut(src.middle(), words) }.fill(0x8000_0003);
        src.protect(READ);
        // SAFETY: both mappings remain live with these protections through the calls.
        let input = unsafe { slice::from_raw_parts(src.middle(), words) };
        let output = unsafe { slice::from_raw_parts_mut(dst.middle(), words) };
        let expected = generated::oracle(17, 0x8000_0003, super::keys(7));
        let mut count = 0;
        for &(name, op) in choices {
            for n in (0..=64).chain(256..=287) {
                for s in [0, words - n] {
                    for d in [0, words - n] {
                        output.fill(17);
                        op(&mut output[d..d + n], &input[s..s + n], super::keys(7));
                        assert!(
                            output[..d].iter().all(|&x| x == 17)
                                && output[d..d + n].iter().all(|&x| x == expected)
                                && output[d + n..].iter().all(|&x| x == 17),
                            "{name} guard case n={n} src={s} dst={d}"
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
    let mut choices: Vec<Choice> = vec![("scalar", generated::scalar)];
    choices.extend_from_slice(generated::CHOICES);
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
    assert!(residue < 64 && residue.is_multiple_of(4));
    let start = mem.as_ptr().align_offset(64) + residue / 4;
    let slice = &mut mem[start..start + n];
    assert_eq!(slice.as_ptr().addr() % 64, residue);
    slice
}

#[inline(never)]
fn batch(op: Op, dst: &mut [u32], src: &[u32], scale: Scale, initial: u32, reps: u64) -> u64 {
    dst.fill(initial);
    let op = black_box(op);
    let scale = black_box(scale);
    let start = Instant::now();
    for _ in 0..reps {
        op(dst, src, scale);
    }
    let ns = start.elapsed().as_nanos() as u64;
    black_box(dst);
    ns.max(1)
}

fn resolve(name: &str) -> Op {
    if name == "scalar" {
        return generated::scalar;
    }
    generated::CHOICES
        .iter()
        .find(|(tag, _)| *tag == name)
        .unwrap_or_else(|| panic!("unknown operation {name}"))
        .1
}

fn bench(line: &str) {
    let mut fields = line.split_whitespace();
    let [n, s, d, seed, pairs, micros]: [usize; 6] =
        std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
    assert!(n <= 16_777_216 && pairs > 0 && (1..=1_000_000).contains(&micros));
    let mut jobs: Vec<_> = fields.map(|name| (name, resolve(name))).collect();
    assert!(!jobs.is_empty());
    let pad = 32 + (seed % 128) * 16;
    let mut source: Vec<_> = (0..n + pad)
        .map(|i| {
            (i as u32 ^ seed as u32)
                .wrapping_mul(0x9e37_79b9)
                .rotate_left(17)
        })
        .collect();
    let mut dest = vec![0; n + 2 * pad];
    let src = &*buffer(n, s, &mut source);
    let dst = buffer(n, d, &mut dest);
    // Resolve the same function pointer captured by select() before timing.
    for (name, op) in &mut jobs {
        if *name == "cached" {
            *op = generated::cached(dst, src);
        }
    }
    let scale = keys(0x9876_5431 ^ (seed as u32).wrapping_mul(0x14236));
    let initial = 0xfedc_ba05 ^ (seed as u32).wrapping_mul(0x6ac47);
    let target = micros as u64 * 1000;
    let mut reps = 1;
    let mut expected = vec![initial; n];
    apply_oracle(&mut expected, src, scale);
    for op in std::iter::once(generated::scalar as Op).chain(jobs.iter().map(|&(_, op)| op)) {
        batch(op, dst, src, scale, initial, 1);
        assert!(dst == expected, "one-call mismatch at n={n}");
    }
    loop {
        let elapsed = batch(generated::scalar, dst, src, scale, initial, reps);
        if elapsed >= target / 8 || reps >= 1 << 24 {
            reps = (reps * target / elapsed).clamp(1, 1 << 25);
            break;
        }
        reps *= 4;
    }
    // Arbitrary transforms may be nonlinear. Cache the oracle's iterated
    // result once per request, outside the clock and shared by all choices.
    for _ in 1..reps {
        apply_oracle(&mut expected, src, scale);
    }
    let mut timed = |op: Op| {
        let t = batch(op, dst, src, scale, initial, reps);
        assert!(dst == expected, "batch mismatch at n={n}");
        t
    };
    for round in 0..pairs {
        for &(name, op) in &jobs {
            let (a, b) = if round % 2 == 0 {
                (timed(generated::scalar), timed(op))
            } else {
                let t = timed(op);
                (timed(generated::scalar), t)
            };
            println!("{n},{s},{d},{name},{round},{reps},{a},{b}");
        }
        jobs.rotate_left(1);
    }
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("check") => check(),
        Some("bench") => {
            if cfg!(debug_assertions) || !cfg!(target_feature = "avx2") {
                panic!("build a native AVX2 release driver");
            }
            for line in io::stdin().lock().lines() {
                bench(&line.unwrap());
            }
        }
        _ => panic!("use check or bench"),
    }
}
