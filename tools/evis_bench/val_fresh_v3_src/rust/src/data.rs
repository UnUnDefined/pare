use super::*;

pub fn yada_catalog(rng: &mut Rng) {
    use yada::{DoubleArray, builder::DoubleArrayBuilder};
    let path = |i: u32| format!("parts/{:04}/stock/{:03}", i / 100, i % 100);
    let rows: Vec<_> = (0..12000).map(|i| (path(i).into_bytes(), i)).collect();
    let trie = DoubleArray::new(DoubleArrayBuilder::build(&rows).unwrap()).unwrap();
    let queries = (0..32000)
        .map(|_| path((rng.next() % 15000) as u32))
        .collect();
    workload!(
        yada_catalog,
        (trie, queries),
        |_| {},
        |s: (DoubleArray<Vec<u8>>, Vec<String>)| -> Vec<u32> {
            s.1.iter()
                .map(|q| s.0.exact_match_search(q.as_bytes()).unwrap_or(u32::MAX))
                .collect()
        },
        |_, ids| digest(ids.iter().copied().map(u64::from))
    );
}

pub fn rsdict_positions(rng: &mut Rng) {
    use rsdict::RsDict;
    let bits = RsDict::from_blocks((0..16384).map(|_| rng.next() & rng.next()));
    let queries = (0..16000)
        .map(|_| rng.next() % bits.count_ones() as u64)
        .collect();
    workload!(
        rsdict_positions,
        (bits, queries),
        |_| {},
        |s: (RsDict, Vec<u64>)| -> Vec<u64> {
            s.1.iter().map(|&k| s.0.select1(k).unwrap()).collect()
        },
        |_, positions| digest(positions.iter().copied())
    );
}

pub fn pdqsort_samples(rng: &mut Rng) {
    let data: Vec<_> = (0..125000).map(|_| rng.next() % 50000).collect();
    workload!(
        pdqsort_samples,
        data.clone(),
        |v| v.copy_from_slice(&data),
        |v: Vec<u64>| -> () { pdqsort::sort(v) },
        |v, _| {
            assert!(v.is_sorted());
            digest(v.iter().copied())
        }
    );
}

pub fn rapidfuzz_titles(rng: &mut Rng) {
    use rapidfuzz::distance::levenshtein::BatchComparator;
    let text = b"Practical techniques for automatic measurement and control of distributed systems";
    let reference = BatchComparator::new(text.iter().copied());
    let batch = (0..3000)
        .map(|_| {
            text.iter()
                .map(|&c| {
                    if rng.next() % 6 == 0 {
                        b'a' + (rng.next() % 26) as u8
                    } else {
                        c
                    }
                })
                .collect()
        })
        .collect();
    workload!(
        rapidfuzz_titles,
        (reference, batch),
        |_| {},
        |s: (BatchComparator<u8>, Vec<Vec<u8>>)| -> Vec<usize> {
            s.1.iter()
                .map(|title| s.0.distance(title.iter().copied()))
                .collect()
        },
        |_, d| digest(d.iter().map(|&x| x as u64))
    );
}

pub fn wasmparser_ops(rng: &mut Rng) {
    use wasmparser::{BinaryReader, FunctionBody, Operator};
    // Function bodies with one i32 parameter and result. Mix additions,
    // multiplications and XORs with single-byte signed LEB128 constants.
    let mut functions = Vec::new();
    for _ in 0..256 {
        let mut code = vec![0x00, 0x20, 0x00]; // no locals, local.get 0
        for _ in 0..256 {
            let op = [0x6a, 0x6c, 0x73][rng.next() as usize % 3];
            code.extend([0x41, (rng.next() & 0x7f) as u8, op]);
        }
        code.push(0x0b);
        functions.push(code);
    }
    workload!(
        wasmparser_ops,
        functions,
        |_| {},
        |bodies: Vec<Vec<u8>>| -> Vec<i32> {
            let mut constants = Vec::with_capacity(bodies.len() * 256);
            for body in bodies {
                let f = FunctionBody::new(BinaryReader::new(body, 0));
                let mut ops = f.get_operators_reader().unwrap();
                while !ops.eof() {
                    if let Operator::I32Const { value } = ops.read().unwrap() {
                        constants.push(value);
                    }
                }
                ops.finish().unwrap();
            }
            constants
        },
        |_, values| {
            assert_eq!(values.len(), 256 * 256);
            digest(values.iter().map(|&x| x as u64))
        }
    );
}

pub fn piccolo_loops(_: &mut Rng) {
    use piccolo::{Closure, Executor, Lua, StashedExecutor};
    fn ready() -> (Lua, StashedExecutor) {
        let mut lua = Lua::core();
        let executor = lua
            .try_enter(|ctx| {
                let code =
                    b"local v = 7; for i = 1, 16000 do v = (v * 37 + i) % 65521 end; return v";
                let closure = Closure::load(ctx, None, &code[..])?;
                Ok(ctx.stash(Executor::start(ctx, closure.into(), ())))
            })
            .unwrap();
        (lua, executor)
    }
    workload!(
        piccolo_loops,
        ready(),
        |s| *s = ready(),
        |s: (Lua, StashedExecutor)| -> i64 { s.0.execute(&s.1).unwrap() },
        |_, &v| digest([v as u64])
    );
}
