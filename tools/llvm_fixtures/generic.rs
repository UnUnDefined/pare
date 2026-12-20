#[inline(never)]
fn prefix<const D: usize>(s: &mut [u8]) {
    for i in D..s.len() {
        s[i] = s[i].wrapping_add(s[i - D]);
    }
}

fn main() {
    for n in 0..=512 {
        for stride in 1..=4 {
            let mut values: Vec<_> = (0..n).map(|i| (i * 37) as u8).collect();
            let mut expected = values.clone();
            for i in stride..n {
                expected[i] = expected[i].wrapping_add(expected[i - stride]);
            }
            let s = std::hint::black_box(values.as_mut_slice());
            match stride {
                1 => prefix::<1>(s),
                2 => prefix::<2>(s),
                3 => prefix::<3>(s),
                4 => prefix::<4>(s),
                _ => unreachable!(),
            }
            assert_eq!(values, expected);
        }
    }
}
