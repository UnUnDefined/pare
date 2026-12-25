use super::*;

pub fn parry_queries(r: &mut Rng) {
    use parry3d::{
        na::{Isometry3, Point3, Vector3},
        query::{Ray, RayCast, contact},
        shape::{Cone, TriMesh},
    };
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for z in 0..64 {
        for x in 0..64 {
            vertices.push(Point3::new(x as f32, r.unit() as f32, z as f32));
            let i = z * 64 + x;
            if x > 0 && z > 0 {
                indices.extend([[i - 65, i - 64, i], [i - 65, i, i - 1]]);
            }
        }
    }
    let mesh = TriMesh::new(vertices, indices);
    let rays = (0..900)
        .map(|_| {
            Ray::new(
                Point3::new(61. * r.unit() as f32, 4., 61. * r.unit() as f32),
                Vector3::new(0.1, -1., 0.2),
            )
        })
        .collect::<Vec<_>>();
    workload!(
        parry_queries,
        (mesh, rays),
        |_| {},
        |s: (TriMesh, Vec<Ray>)| -> Vec<[f32; 2]> {
            let cone = Cone::new(0.8, 0.5);
            s.1.iter()
                .map(|ray| {
                    let t = s.0.cast_local_ray(ray, 10., false).unwrap();
                    let pos = Isometry3::translation(t - 3., 0.15, 0.1);
                    let d = contact(&pos, &cone, &Isometry3::identity(), &cone, 1.)
                        .unwrap()
                        .unwrap()
                        .dist;
                    [t, d]
                })
                .collect()
        },
        |_, out| digest(out.iter().flatten().map(|x| x.to_bits() as u64))
    );
}

pub fn sprs_poisson(r: &mut Rng) {
    use sprs::{CsMat, CsVec, TriMat, linalg::bicgstab::BiCGSTAB};
    const SIDE: usize = 16;
    const N: usize = SIDE * SIDE;
    let mut a = TriMat::new((N, N));
    for i in 0..N {
        a.add_triplet(i, i, 4.);
        for j in [i + 1, i + SIDE] {
            if j < N && (j != i + 1 || j % SIDE != 0) {
                a.add_triplet(i, j, -1.);
                a.add_triplet(j, i, -1.);
            }
        }
    }
    let b = CsVec::new(N, (0..N).collect(), (0..N).map(|_| r.unit()).collect());
    workload!(
        sprs_poisson,
        (a.to_csr(), CsVec::empty(N), b),
        |_| {},
        |s: (CsMat<f64>, CsVec<f64>, CsVec<f64>)| -> CsVec<f64> {
            let solution =
                BiCGSTAB::<f64, _, _>::solve(s.0.view(), s.1.view(), s.2.view(), 1e-8, 300)
                    .unwrap();
            solution.x().to_owned()
        },
        |_, out| digest(out.data().iter().map(|x| x.to_bits()))
    );
}

pub fn microlp_capacity(r: &mut Rng) {
    use microlp::{ComparisonOp, OptimizationDirection, Problem};
    let mut lp = Problem::new(OptimizationDirection::Maximize);
    let vars = (0..160)
        .map(|_| lp.add_var(r.unit() + 0.3, (0., 100.)))
        .collect::<Vec<_>>();
    for _ in 0..80 {
        let terms = vars
            .iter()
            .filter_map(|&v| (r.next() % 6 == 0).then(|| (v, r.unit() + 0.1)))
            .collect::<Vec<_>>();
        lp.add_constraint(terms, ComparisonOp::Le, 350. + r.unit() * 200.);
    }
    workload!(
        microlp_capacity,
        lp,
        |_| {},
        |s: Problem| -> microlp::Solution { s.solve().unwrap() },
        |_, out| digest(vars.iter().map(|&v| out[v].to_bits()))
    );
}

pub fn varisat_queens(_: &mut Rng) {
    use varisat::{CnfFormula, ExtendFormula, Lit, Solver};
    const N: usize = 14;
    let mut formula = CnfFormula::new();
    let queen = |i| Lit::from_index(i, true);
    for y in 0..N {
        formula.add_clause(&(0..N).map(|x| queen(y * N + x)).collect::<Vec<_>>());
    }
    for i in 0..N * N {
        for j in 0..i {
            let dx = (i % N).abs_diff(j % N);
            let dy = i / N - j / N;
            if dx == 0 || dy == 0 || dx == dy {
                formula.add_clause(&[!queen(i), !queen(j)]);
            }
        }
    }
    workload!(
        varisat_queens,
        formula,
        |_| {},
        |s: CnfFormula| -> Vec<Lit> {
            let mut solver = Solver::new();
            solver.add_formula(s);
            assert!(solver.solve().unwrap());
            solver.model().unwrap()
        },
        |_, out| digest(out.iter().map(|x| x.code() as u64))
    );
}

pub fn kurbo_fit(r: &mut Rng) {
    use kurbo::{BezPath, fit_to_bezpath, simplify::SimplifyBezPath};
    // Resample drifting, noisy sensor traces by fitting cubic segments to
    // their signed areas and moments.
    let inputs = (0..8)
        .map(|_| {
            let mut path = BezPath::new();
            let mut y = 0.;
            path.move_to((0., y));
            for i in 1..129 {
                y += r.unit() - 0.5;
                path.line_to((i as f64, y));
            }
            SimplifyBezPath::new(path)
        })
        .collect::<Vec<_>>();
    workload!(
        kurbo_fit,
        inputs,
        |_| {},
        |s: Vec<SimplifyBezPath>| -> Vec<BezPath> {
            s.iter().map(|trace| fit_to_bezpath(trace, 0.25)).collect()
        },
        |_, out| digest(
            out.iter()
                .flat_map(|p| p.to_svg().into_bytes().into_iter().map(u64::from))
        )
    );
}
