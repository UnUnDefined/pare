use std::{hint::black_box, time::Instant};
use unknown_crate::{ascii, hamming, sub};

fn check() {
    for n in 0..=512 {
        let mut data = vec![65u8; n + 64];
        for i in 0..=n {
            let offset = i % 32;
            data[offset + i] = 128 | i as u8;
            assert_eq!(ascii(&data[offset..offset + n]), i);
            data[offset + i] = 65;
        }
        for offset in 0..32 {
            for mode in [1, 2, 7] {
                let mut row: Vec<u8> = (0..n + 64).map(|i| (i * 73 + offset) as u8).collect();
                let mut expected = row.clone();
                let values = &mut expected[offset..offset + n];
                if mode == 7 {
                    values.reverse();
                } else {
                    for i in mode..n - n % mode {
                        values[i] = values[i].wrapping_add(values[i - mode]);
                    }
                }
                sub(mode as u8, &mut row[offset..offset + n]);
                assert_eq!(row, expected);
            }
        }
        let a: Vec<u8> = (0..n).map(|i| i as u8).collect();
        let b: Vec<u8> = (0..513).map(|i| (i + i % 3) as u8).collect();
        for m in 0..=512 {
            let expected = n.min(m) * 2 / 3;
            assert_eq!(hamming(&a, &b[..m]), expected);
        }
        assert_eq!(unknown_crate::wrong(&data), 42);
    }
}

fn time(name: &str, mut f: impl FnMut()) {
    let start = Instant::now();
    for _ in 0..64 {
        f();
    }
    println!("{name} {}", start.elapsed().as_nanos());
}

fn main() {
    if std::env::args().len() > 1 {
        check();
        return;
    }
    let a = vec![65u8; 1 << 20];
    let mut b = vec![17u8; a.len()];
    time("ascii", || {
        black_box(ascii(black_box(&a)));
    });
    time("hamming", || {
        black_box(hamming(black_box(&a), black_box(&b)));
    });
    time("sub1", || sub(black_box(1), black_box(&mut b)));
    time("sub2", || sub(black_box(2), black_box(&mut b)));
}
