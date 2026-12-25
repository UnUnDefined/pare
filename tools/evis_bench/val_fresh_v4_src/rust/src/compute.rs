use super::*;

pub fn earcutr_coast(rng: &mut Rng) {
    let mut coast = Vec::new();
    for i in 0..2800 {
        let t = i as f64 * std::f64::consts::TAU / 2800.;
        let radius = 1000. + 140. * rng.unit();
        coast.extend([
            (radius * t.cos() * 1024.).round(),
            (radius * t.sin() * 1024.).round(),
        ]);
    }
    workload!(
        earcutr_coast,
        coast,
        |_| {},
        |s: Vec<f64>| -> Vec<usize> { earcutr::earcut(s, &[], 2).unwrap() },
        |s, out| {
            assert_eq!(out.len(), (s.len() / 2 - 2) * 3);
            digest(out.iter().map(|&v| v as u64))
        }
    );
}

pub fn yee_fields(rng: &mut Rng) {
    use differential_equations::ode::ODE;
    use differential_equations::pde::{
        SemiDiscreteYee, SpatialDiscretization, StructuredGrid, YeeGrid,
    };
    type Curl = SemiDiscreteYee<(), f64, Vec<f64>, Vec<f64>, 2>;
    const N: usize = 384;
    let grid = StructuredGrid::uniform([0., 0.], [1., 1.], [N, N]);
    let curl: Curl = YeeGrid::uniform_2d(grid, vec![0.; 3]).discretize(());
    let fields: Vec<_> = (0..3 * N * N).map(|_| rng.unit() - 0.5).collect();
    workload!(
        yee_fields,
        (curl, fields, vec![0.; 3 * N * N]),
        |_| {},
        |s: (Curl, Vec<f64>, Vec<f64>)| -> () {
            s.0.diff(0., &s.1, &mut s.2);
        },
        |s, _| digest(s.2.iter().map(|x| x.to_bits()))
    );
}

pub fn splr_queens(_: &mut Rng) {
    use splr::{Certificate, Config, SolveIF, Solver};
    const N: i32 = 16;
    let mut clauses: Vec<Vec<i32>> = Vec::new();
    for y in 0..N {
        clauses.push((1..=N).map(|x| y * N + x).collect());
    }
    for i in 0..N * N {
        for j in 0..i {
            if i / N == j / N || i % N == j % N || i / N - j / N == (i % N - j % N).abs() {
                clauses.push(vec![-(i + 1), -(j + 1)]);
            }
        }
    }
    let build = || {
        Solver::try_from((
            Config {
                quiet_mode: true,
                ..Default::default()
            },
            clauses.as_slice(),
        ))
        .unwrap()
    };
    workload!(
        splr_queens,
        build(),
        |s| *s = build(),
        |s: Solver| -> Certificate { s.solve().unwrap() },
        |_, out| {
            let Certificate::SAT(v) = out else { panic!() };
            assert_eq!(v.iter().filter(|&&x| x > 0).count(), N as usize);
            digest(v.iter().map(|&x| x as u64))
        }
    );
}

pub fn matching_pairs(rng: &mut Rng) {
    use mwmatching::{Matching, SENTINEL};
    const N: usize = 126;
    let mut edges = Vec::new();
    for i in 0..N {
        for j in 0..i {
            if j + 1 == i || rng.next() % 10 == 0 {
                edges.push((j, i, 1 + (rng.next() % 10000) as i32));
            }
        }
    }
    workload!(
        matching_pairs,
        Matching::default(),
        |s| *s = Matching::new(edges.clone()),
        |s: Matching| -> Vec<usize> { s.solve() },
        |_, out| {
            assert_eq!(out.len(), N);
            for (v, &mate) in out.iter().enumerate() {
                assert!(mate == SENTINEL || out[mate] == v);
            }
            digest(out.iter().map(|&x| x as u64))
        }
    );
}

pub fn statrs_quantiles(rng: &mut Rng) {
    let probabilities: Vec<_> = (0..110_000).map(|_| 0.125 + 0.75 * rng.unit()).collect();
    workload!(
        statrs_quantiles,
        probabilities,
        |_| {},
        |s: Vec<f64>| -> Vec<f64> {
            s.iter()
                .map(|&p| std::f64::consts::SQRT_2 * statrs::function::erf::erf_inv(2.0 * p - 1.0))
                .collect()
        },
        |_, out| digest(out.iter().map(|x| x.to_bits()))
    );
}

pub fn kiddo_neighbors(rng: &mut Rng) {
    use kiddo::{KdTree, SquaredEuclidean};
    let mut point = || [rng.unit(), rng.unit(), rng.unit()];
    let mut tree = KdTree::new();
    for id in 0..16_384 {
        tree.add(&point(), id);
    }
    let queries: Vec<_> = (0..4800).map(|_| point()).collect();
    workload!(
        kiddo_neighbors,
        (tree, queries),
        |_| {},
        |s: (KdTree<f64, 3>, Vec<[f64; 3]>)| -> Vec<(u64, f64)> {
            s.1.iter()
                .map(|q| {
                    let p = s.0.nearest_one::<SquaredEuclidean>(q);
                    (p.item, p.distance)
                })
                .collect()
        },
        |_, out| digest(out.iter().flat_map(|&(i, x)| [i, x.to_bits()]))
    );
}

pub fn bnum_division(rng: &mut Rng) {
    use bnum::types::U1024;
    let data: Vec<_> = (0..3000)
        .map(|_| {
            let n = U1024::from_le_bytes(std::array::from_fn(|_| rng.next() as u8));
            let d = U1024::from_le_bytes(std::array::from_fn(|_| rng.next() as u8)) >> 512u32;
            (n, d)
        })
        .collect();
    workload!(
        bnum_division,
        data,
        |_| {},
        |s: Vec<(U1024, U1024)>| -> Vec<U1024> { s.iter().map(|&(n, d)| n / d).collect() },
        |_, out| digest(out.iter().flat_map(|x| x.to_le_bytes().map(u64::from)))
    );
}
