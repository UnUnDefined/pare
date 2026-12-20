"""Exercise every residue and compare the linked lookup table with Rust and POPCNT."""

from pathlib import Path

from pare_bitset_rattle import AND, ANDNOT, OR, POP, XOR


def harness(kind):
    single = kind == POP
    expr = {AND: "x & y", OR: "x | y", XOR: "x ^ y", ANDNOT: "x & !y"}
    oracle = (
        "a.iter().map(|&x| x"
        if single
        else "a.iter().zip(b).map(|(&x,&y)| (" + expr[kind] + ")"
    )
    return (
        Path(__file__).with_name("wave3_popcnt.rs").read_text() if single else ""
    ) + RUST.replace("EXPR", oracle).replace(
        "PARAM", "" if single else ", b: &[u64]"
    ).replace("ARG", "" if single else ", black_box(b)").replace(
        "RAW", "" if single else ", black_box(b.as_ptr())"
    ).replace("let b =", "let _b =" if single else "let b =").replace(
        "COMPARE", COMPARE if single else ""
    )


COMPARE = """
        let scalar = || unsafe {pop4(black_box(a.as_ptr()), black_box(n))};
        assert_eq!(scalar(), scan());
        paired("popcnt4", n, scalar, scan);
"""

RUST = r"""
#[inline(never)]
#[unsafe(no_mangle)]
pub fn native(a: &[u64] PARAM) -> usize {
    EXPR.count_ones() as usize).sum()
}

fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt")
            && is_x86_feature_detected!("bmi1"));
    for n in (0..=257).chain([1024,65536]) {
        let mut x = words(n+4, 739);
        let mut y = words(n+4, 132847);
        for pass in 0..4 {
            if pass > 0 {x.fill(if pass == 3 {0} else {u64::MAX});}
            if pass > 1 {y.fill(if pass == 2 {0} else {u64::MAX});}
            let a = &x[pass..][..n];
            let b = &y[3-pass..][..n];
            let got = unsafe {KERNEL(a.as_ptr() RAW, n)};
            assert_eq!(got, native(a ARG), "n={n} pass={pass}");
        }
    }
    println!("differential=passed");
    if !std::env::args().any(|v| v=="--bench") {return;}
    for n in [1024,65536] {
        let mut x = words(n+8, 932);
        let mut y = words(n+8, 9734);
        let a = &*aligned(&mut x, n);
        let b = &*aligned(&mut y, n);
        let scan = || unsafe { KERNEL(black_box(a.as_ptr()) RAW, black_box(n)) };
        paired("rust", n, || native(black_box(a) ARG), scan);
        COMPARE
    }
}
"""
