use super::*;

pub fn sux_rank(rng: &mut Rng) {
    use sux::{bits::BitVec, rank_sel::Rank9, traits::Rank};
    let bits: BitVec = (0..1 << 20).map(|_| rng.next() & 7 == 0).collect();
    let probes: Vec<_> = (0..500_000)
        .map(|_| rng.next() as usize % (1 << 20))
        .collect();
    workload!(
        sux_rank,
        (Rank9::new(bits), probes),
        |_| {},
        |s: (Rank9, Vec<usize>)| -> Vec<usize> { s.1.iter().map(|&i| s.0.rank(i)).collect() },
        |_, out| digest(out.iter().map(|&n| n as u64))
    );
}

pub fn qfilter_lookup(rng: &mut Rng) {
    use qfilter::Filter;
    let mut filter = Filter::new(60_000, 0.005).unwrap();
    let probes: Vec<_> = (0..80_000).map(|_| rng.next()).collect();
    for &x in probes.iter().step_by(2) {
        filter.insert_fingerprint(false, x).unwrap();
    }
    workload!(
        qfilter_lookup,
        (filter, probes),
        |_| {},
        |s: (Filter, Vec<u64>)| -> Vec<bool> {
            s.1.iter().map(|&x| s.0.contains_fingerprint(x)).collect()
        },
        |_, out| {
            assert!(out.iter().step_by(2).all(|&x| x));
            digest(out.iter().map(|&v| v as u64))
        }
    );
}

pub fn sorting_heap(rng: &mut Rng) {
    let keys: Vec<u32> = (0..24_000).map(|_| rng.next() as u32).collect();
    workload!(
        sorting_heap,
        keys.clone(),
        |s| s.copy_from_slice(&keys),
        |s: Vec<u32>| -> () {
            sorting_rs::heap_sort(s);
        },
        |s, _| {
            assert!(s.is_sorted());
            digest(s.iter().map(|&x| x as u64))
        }
    );
}

pub fn fuzzy_paths(rng: &mut Rng) {
    use fuzzy_matcher::{FuzzyMatcher, skim::SkimMatcherV2};
    let paths: Vec<_> = (0..4000)
        .map(|i| {
            let component = if i % 4 == 0 { "render" } else { "reader" };
            format!("src/{component}/{:016x}/dispatch_table_{i}.rs", rng.next())
        })
        .collect();
    workload!(
        fuzzy_paths,
        (SkimMatcherV2::default(), paths),
        |_| {},
        |s: (SkimMatcherV2, Vec<String>)| -> Vec<Option<i64>> {
            s.1.iter().map(|p| s.0.fuzzy_match(p, "rndpt")).collect()
        },
        |_, out| digest(out.iter().map(|v| v.unwrap_or(-1) as u64))
    );
}

pub fn koto_recurrence(_: &mut Rng) {
    use koto_runtime::{KValue, KotoVm};
    let mut vm = KotoVm::default();
    let script = "x = 11\nfor i in 0..12000\n  x = (x * 17 + i) % 100003\nx";
    let chunk = vm
        .loader()
        .borrow_mut()
        .compile_script(script, None, Default::default())
        .unwrap();
    let execute: Box<dyn FnMut() -> KValue> = Box::new(move || vm.run(chunk.clone()).unwrap());
    workload!(
        koto_recurrence,
        execute,
        |_| {},
        |run: Box<dyn FnMut() -> KValue>| -> KValue { run() },
        |_, out| {
            let KValue::Number(n) = out else { panic!() };
            digest([i64::from(*n) as u64])
        }
    );
}

pub fn pest_records(rng: &mut Rng) {
    #[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
    enum Rule {
        Record,
        Id,
        Value,
    }
    let log: String = (0..6500)
        .map(|i| format!("sensor-{i}={:08}\n", rng.next() % 100_000_000))
        .collect();
    workload!(
        pest_records,
        log,
        |_| {},
        |s: String| -> Vec<usize> {
            pest::state(s, |p| {
                p.repeat(|p| {
                    p.rule(Rule::Record, |p| {
                        p.match_string("sensor-")?
                            .rule(Rule::Id, |p| {
                                p.match_range('0'..'9')?.repeat(|p| p.match_range('0'..'9'))
                            })?
                            .match_string("=")?
                            .rule(Rule::Value, |p| {
                                p.match_range('0'..'9')?.repeat(|p| p.match_range('0'..'9'))
                            })?
                            .match_string("\n")
                    })
                })?
                .end_of_input()
            })
            .unwrap()
            .flatten()
            .map(|p| p.as_span().end())
            .collect()
        },
        |_, out| {
            assert_eq!(out.len(), 6500 * 3);
            digest(out.iter().map(|&x| x as u64))
        }
    );
}
