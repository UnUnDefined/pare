mod timing;
use png::{benchable_apis::unfilter, Decoder, Filter, Transformations};
use std::{env, fs, hint::black_box, io::Cursor, path::Path};
use timing::measure;

fn reader(data: &[u8]) -> png::Reader<Cursor<&[u8]>> {
    let mut d = Decoder::new(Cursor::new(data));
    d.set_transformations(Transformations::EXPAND);
    d.read_info().unwrap()
}

fn main() {
    for filter in [Filter::Sub, Filter::Up, Filter::Avg, Filter::Paeth] {
        for bpp in [1, 2, 3, 4, 6, 8] {
            let n = 4096 * bpp as usize;
            let mut state = 42u64;
            let rows: Vec<u8> = (0..n * 2)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 56) as u8
                })
                .collect();
            let (prev, current) = rows.split_at(n);
            let mut expected = current.to_vec();
            unfilter(filter, bpp, prev, &mut expected);
            let mut row = current.to_vec();
            timing::measure_for(
                &format!("{filter:?}/{bpp}"),
                n,
                &expected,
                24_000_000,
                || {
                    unfilter(black_box(filter), black_box(bpp), prev, black_box(&mut row));
                },
            );
        }
    }
    let root = env::args().nth(1).unwrap();
    let mut files = fs::read_dir(Path::new(&root).join("tests/benches"))
        .unwrap()
        .map(|p| p.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "png"))
        .collect::<Vec<_>>();
    files.sort();
    assert!(!files.is_empty());
    for path in files {
        let data = fs::read(&path).unwrap();
        let mut r = reader(&data);
        let mut image = vec![0; r.output_buffer_size().unwrap()];
        let n = r.next_frame(&mut image).unwrap().buffer_size();
        let expected = image[..n].to_vec();
        measure(
            &format!("decode/{}", path.file_name().unwrap().to_str().unwrap()),
            n,
            &expected,
            || {
                reader(black_box(&data))
                    .next_frame(black_box(&mut image))
                    .unwrap()
            },
        );
    }
}
