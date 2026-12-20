"""Check the returned first-overflow index and every output word, including canaries."""

from pare_checked_rattle import SUB, UINT


def harness(kind):
    return (
        RUST.replace("TYPE", "u32" if kind == UINT else "i32")
        .replace("OP", "checked_sub" if kind == SUB else "checked_add")
        .replace("FAIL", "(T::MIN, 1)" if kind == SUB else "(T::MAX, 1)")
    )


RUST = r"""
type T = TYPE;

#[inline(never)]
#[unsafe(no_mangle)]
pub fn native(a: &[T], b: &[T], out: &mut [T]) -> usize {
    for (j, ((&x, &y), z)) in a.iter().zip(b).zip(out).enumerate() {
        let Some(v) = x.OP(y) else {return j;};
        *z = v;
    }
    a.len()
}

fn check(a: &[T], b: &[T]) {
    let n = a.len();
    let mut result = vec![0x5a5a5a5a; n+8];
    let mut expected = result.clone();
    let stop = native(a,b,&mut expected[3..][..n]);
    let got = unsafe {KERNEL(a.as_ptr(), b.as_ptr(), result[3..].as_mut_ptr(), n)};
    assert_eq!(got,stop,"n={n}");
    assert_eq!(result,expected,"n={n} stop={stop}");
}

fn main() {
    assert!(is_x86_feature_detected!("avx2"));
    for n in 0..=129 {
        let mut a = vec![0x01808080; n];
        let mut b = vec![0x00808080; n];
        for j in (0..=n).rev() {
            if j < n {(a[j],b[j]) = FAIL;}
            check(&a,&b);
        }
        let x = words(n+8, n as u64 + 42).into_iter().map(|x| x as T).collect::<Vec<_>>();
        let y = words(n+8, n as u64 + 73).into_iter().map(|x| x as T).collect::<Vec<_>>();
        check(&x[n%8..][..n], &y[(n+3)%8..][..n]);
    }
    let edges = [T::MIN, T::MAX, T::MAX-1, T::MIN+1, 0, 1, 2, !0, !1, 0x7fffffff];
    for x in edges {
        for y in edges {
            for j in 0..32 {
                let mut a = [8;32];
                let mut b = [1;32];
                a[j] = x;
                b[j] = y;
                check(&a,&b);
            }
        }
    }
    println!("differential=passed");
    if !std::env::args().any(|v| v=="--bench") {return;}
    for n in [1024,65536] {
        let mut x = words(n+16, 404).into_iter().map(|x| (x as T & 0xffff) + 65536).collect::<Vec<_>>();
        let mut y = words(n+16, 932).into_iter().map(|x| x as T & 0xffff).collect::<Vec<_>>();
        let mut l = vec![0;n+16];
        let mut r = l.clone();
        let left = aligned(&mut l, n);
        let right = aligned(&mut r, n);
        let a = aligned(&mut x, n);
        let b = aligned(&mut y, n);
        paired("rust", n, || native(black_box(&*a),black_box(&*b),black_box(&mut *left)),
               || unsafe { KERNEL(black_box(a.as_ptr()),black_box(b.as_ptr()),
                                  black_box(right.as_mut_ptr()),black_box(n)) });
        assert_eq!(left, right);
    }
}
"""
