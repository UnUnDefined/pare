use super::*;

pub fn delaunator_mesh(rng: &mut Rng) {
    use delaunator::{Point, Triangulation};
    let points = (0..6000)
        .map(|_| Point {
            x: rng.unit(),
            y: rng.unit(),
        })
        .collect();
    workload!(
        delaunator_mesh,
        points,
        |_| {},
        |p: Vec<Point>| -> Triangulation { delaunator::triangulate(p) },
        |_, mesh| digest(mesh.triangles.iter().chain(&mesh.hull).map(|&i| i as u64))
    );
}

pub fn sweeping_field(rng: &mut Rng) {
    use fast_sweeping::{
        DistanceField, DistanceFieldAlgorithm, NaiveFastSweepingMethod, Obstacles,
    };
    let mut obstacles = Obstacles::new(320, 256);
    for cell in obstacles.iter_mut() {
        *cell = rng.next() % 127 == 0;
    }
    let field = DistanceField::from(&obstacles);
    workload!(
        sweeping_field,
        (field, obstacles),
        |_| {},
        |s: (DistanceField, Obstacles)| -> () {
            NaiveFastSweepingMethod::new(1.0, 2).calculate_distance_field(&mut s.0, &s.1);
        },
        |s, _| digest(s.0.iter().map(|x| x.to_bits() as u64))
    );
}

pub fn batsat_pigeons(_: &mut Rng) {
    use batsat::{BasicSolver, Lit, SolverInterface, lbool};
    // Each pigeon needs a hole. No two may share one.
    const HOLES: usize = 6;
    let prepare = |s: &mut BasicSolver| {
        *s = BasicSolver::default();
        let vars: Vec<_> = (0..(HOLES + 1) * HOLES)
            .map(|_| Lit::new(s.new_var_default(), true))
            .collect();
        for options in vars.chunks(HOLES) {
            assert!(s.add_clause_reuse(&mut options.to_vec()));
        }
        for i in 0..vars.len() {
            for j in (i + HOLES..vars.len()).step_by(HOLES) {
                assert!(s.add_clause_reuse(&mut vec![!vars[i], !vars[j]]));
            }
        }
    };
    workload!(
        batsat_pigeons,
        BasicSolver::default(),
        prepare,
        |s: BasicSolver| -> lbool { s.solve_limited(&[]) },
        |s, answer| {
            assert_eq!(*answer, lbool::FALSE);
            digest([
                answer.to_u8() as u64,
                s.num_conflicts(),
                s.num_propagations(),
            ])
        }
    );
}

pub fn dlx_boards(_: &mut Rng) {
    use dlx_rs::queens::Queens;
    workload!(
        dlx_boards,
        Queens::new(9),
        |q| *q = Queens::new(9),
        |q: Queens| -> Vec<Vec<(usize, usize)>> { q.collect() },
        |_, boards| {
            assert_eq!(boards.len(), 352);
            digest(boards.iter().flatten().map(|&(i, j)| (16 * i + j) as u64))
        }
    );
}

pub fn kodama_clusters(rng: &mut Rng) {
    use kodama::{Dendrogram, Method};
    const N: usize = 620;
    let distances: Vec<_> = (0..N * (N - 1) / 2).map(|_| rng.unit()).collect();
    workload!(
        kodama_clusters,
        distances.clone(),
        |d| d.copy_from_slice(&distances),
        |d: Vec<f64>| -> Dendrogram<f64> { kodama::linkage(d, N, Method::Average) },
        |_, tree| digest(tree.steps().iter().flat_map(|m| [
            m.cluster1 as u64,
            m.cluster2 as u64,
            m.dissimilarity.to_bits()
        ]))
    );
}

pub fn gbdt_inference(rng: &mut Rng) {
    use gbdt::{decision_tree::Data, gradient_boost::GBDT};
    // Import 32 distinct stumps in the library's XGBoost dump format.
    let trees = (0..32).map(|i| format!(
        r#"{{"nodeid":0,"split":{},"split_condition":{},"yes":1,"no":2,"missing":2,"children":[{{"nodeid":1,"leaf":-0.25}},{{"nodeid":2,"leaf":0.125}}]}}"#,
        i % 8, (i*13 % 31) as f32 / 32.0)).collect::<Vec<_>>().join(",");
    let input = format!("0\n[{trees}]");
    let model = GBDT::from_xgboost_reader(input.as_bytes(), "binary:logistic").unwrap();
    let data = (0..4096)
        .map(|_| Data::new_test_data((0..8).map(|_| rng.unit() as f32).collect(), None))
        .collect();
    workload!(
        gbdt_inference,
        (model, data),
        |_| {},
        |s: (GBDT, Vec<Data>)| -> Vec<f32> { s.0.predict(&s.1) },
        |_, predictions| digest(predictions.iter().map(|x| x.to_bits() as u64))
    );
}

pub fn dalek_montgomery(rng: &mut Rng) {
    use curve25519_dalek::montgomery::MontgomeryPoint;
    let inputs = (0..48)
        .map(|_| std::array::from_fn(|_| rng.next() as u8))
        .collect();
    workload!(
        dalek_montgomery,
        inputs,
        |_| {},
        |s: Vec<[u8; 32]>| -> Vec<MontgomeryPoint> {
            s.iter()
                .copied()
                .map(MontgomeryPoint::mul_base_clamped)
                .collect()
        },
        |_, points| digest(points.iter().flat_map(|p| p.0).map(u64::from))
    );
}
