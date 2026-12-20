use crate::{kernels, pare};

fn check_utf8(buf: &[u8]) {
    let first = pare::pare_find_non_ascii(buf);
    assert_eq!(first, kernels::pare_find_non_ascii(buf));
    assert_eq!(first == buf.len(), buf.is_ascii());
    let valid = std::str::from_utf8(buf).is_ok();
    assert_eq!(simdutf8::basic::from_utf8(buf).is_ok(), valid);
    assert_eq!(crate::pare_utf8(buf), valid);
}

fn check_bytes(buf: &[u8], [a, b, c, d]: [u8; 4]) {
    check_utf8(buf);
    assert_eq!(
        pare::pare_find_delim4(buf, a, b, c, d),
        kernels::pare_find_delim4(buf, a, b, c, d)
    );
    let count = kernels::pare_count_byte(buf, a);
    assert_eq!(pare::pare_count_byte(buf, a), count);
    assert_eq!(memchr::memchr_iter(a, buf).count(), count);
    assert_eq!(bytecount::count(buf, a), count);

    let mut expected = [0; 4];
    let mut actual = [usize::MAX; 4];
    kernels::pare_count_bytes4(buf, a, b, c, d, &mut expected);
    pare::pare_count_bytes4(buf, a, b, c, d, &mut actual);
    assert_eq!(actual, expected);

    // Compare the entire allocation, including unused output and both guards.
    for two in [true, false] {
        let mut reference = vec![u32::MAX; buf.len() + 16];
        let mut result = reference.clone();
        let span = 3..3 + buf.len();
        let x = &mut reference[span.clone()];
        let y = &mut result[span];
        let (want, got) = if two {
            (
                kernels::pare_index_delim2(buf, a, b, x),
                pare::pare_index_delim2(buf, a, b, y),
            )
        } else {
            (
                kernels::pare_index_delim4(buf, a, b, c, d, x),
                pare::pare_index_delim4(buf, a, b, c, d, y),
            )
        };
        assert_eq!(got, want);
        assert_eq!(result, reference);
    }
    let mut native = vec![0x61; buf.len() + 16];
    let span = 3..3 + buf.len();
    native[span.clone()].copy_from_slice(buf);
    let mut upper = native.clone();
    kernels::pare_ascii_to_upper(&mut native[span.clone()]);
    pare::pare_ascii_to_upper(&mut upper[span]);
    assert_eq!(upper, native);
}

pub fn check_edges() {
    for n in (0..=96).chain([127, 128, 129, 255, 256, 257, 8159, 8160, 8161]) {
        let mut storage = vec![b'a'; n + 3];
        let buf = &mut storage[3..];
        check_bytes(buf, *b"aaaa");
        check_bytes(buf, *b",:\"\n");
        if let Some(last) = buf.last_mut() {
            *last = 0xff;
            check_bytes(buf, [0xff, 0xff, 0, 0x80]);
        }
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i * 73 + 13) as u8;
        }
        check_bytes(buf, [0, 127, 128, 255]);
        check_bytes(buf, *b",:\"\"");

        for (i, b) in buf.iter_mut().enumerate() {
            *b = b"ACGTGAA"[i % 7];
        }
        let mut native = vec![0; n];
        let mut rc = vec![0xff; n];
        kernels::pare_dna_revcomp(&mut native, buf);
        pare::pare_dna_revcomp(&mut rc, buf);
        assert_eq!(rc, native);
    }

    // Valid multibyte text passes UTF-8 validation but fails the ASCII test.
    let text = "Montréal".as_bytes();
    assert!(!text.is_ascii() && simdutf8::basic::from_utf8(text).is_ok());
    check_utf8(text);
    for suffix in [
        &b"\xc3\xa9"[..],
        b"\xf0\x9f\x8d\x8e",
        b"\xed\xa0\x80",
        b"\xc0\xaf",
        b"\xe2\x82",
    ] {
        for n in [0, 31, 63, 64, 127] {
            let mut buf = vec![b'x'; n];
            buf.extend_from_slice(suffix);
            check_utf8(&buf);
        }
    }
}
