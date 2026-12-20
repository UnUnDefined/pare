mod timing;
use bstr::ByteSlice;
use std::{env, fs, hint::black_box, path::Path};
use timing::measure;

fn bench(id: &str, b: &[u8]) {
    // UFCS is essential. b.is_ascii() resolves to the inherent slice method.
    let ascii = ByteSlice::is_ascii(b);
    assert_eq!(ascii, b.is_ascii());
    measure(&format!("{id}/is_ascii"), b.len(), &ascii, || {
        ByteSlice::is_ascii(black_box(b))
    });
    assert_eq!(b.to_str().unwrap().as_bytes(), b);
    measure(
        &format!("{id}/to_str"),
        b.len(),
        b.to_str().unwrap(),
        || black_box(b).to_str(),
    );
    let lossy = b.to_str_lossy();
    assert_eq!(lossy.as_bytes(), b);
    measure(&format!("{id}/to_str_lossy"), b.len(), &lossy, || {
        black_box(b).to_str_lossy()
    });
}

fn main() {
    if env::args().nth(1).as_deref() == Some("calibrate") {
        for n in [
            32, 47, 64, 79, 96, 111, 127, 128, 192, 256, 319, 384, 512, 767, 1024, 2048, 4096,
            65536,
        ] {
            bench(&format!("probe-{n}"), &vec![b'A'; n]);
        }
        return;
    }
    // Differential checks include tails, unaligned starts and invalid UTF-8.
    for n in [0, 1, 15, 32, 69, 127, 128, 255, 256, 257, 511, 1024, 4097] {
        let mut buf = vec![b'x'; n + 1];
        for pos in 0..n {
            buf[pos + 1] = 0xff;
            let b = &buf[1..];
            assert!(!ByteSlice::is_ascii(b));
            assert_eq!(b.to_str().unwrap_err().valid_up_to(), pos);
            assert_eq!(b.to_str_lossy(), String::from_utf8_lossy(b));
            buf[pos + 1] = b'x';
        }
    }
    bench("empty", b"");
    let root = env::args().nth(1).unwrap();
    for corpus in [
        "sherlock-holmes",
        "opensubtitles2018-en",
        "opensubtitles2018-ru",
        "opensubtitles2018-zh",
    ] {
        let encoding = if corpus.ends_with("ru") || corpus.ends_with("zh") {
            "utf8"
        } else {
            "ascii"
        };
        for size in ["tiny", "small", "huge"] {
            let name = format!("{corpus}-{size}-{encoding}");
            bench(
                &name,
                &fs::read(Path::new(&root).join(format!("bench/data/{name}.txt"))).unwrap(),
            );
        }
    }
}
