//! Clusters and a forest over a table of features.
use crate::{Rng, Sum, drive};
use smartcore::cluster::kmeans::{KMeans, KMeansParameters};
use smartcore::ensemble::random_forest_classifier::{RandomForestClassifier, RandomForestClassifierParameters};
use smartcore::linalg::basic::matrix::DenseMatrix;

type Table = DenseMatrix<f64>;
type Forest = RandomForestClassifier<f64, u32, Table, Vec<u32>>;

pub struct Study {
    table: Table,
    forest: Forest,
}

const FEATURES: usize = 32;

/// Rows from nine groups of unequal size. A third of the features are only noise, and some are on another scale.
fn rows(r: &mut Rng, middle: &[Vec<f64>], n: usize) -> (Vec<Vec<f64>>, Vec<u32>) {
    let mut kinds = Vec::new();
    let rows = (0..n)
        .map(|_| {
            let kind = r.skewed(middle.len());
            kinds.push(kind as u32);
            (0..FEATURES).map(|k| (if k % 3 == 2 { 0.0 } else { middle[kind][k] } + r.normal()) * if k % 7 == 0 { 40.0 } else { 1.0 }).collect()
        })
        .collect();
    (rows, kinds)
}

fn study() -> Study {
    let mut r = Rng::new(0x0a11_ce08);
    let middle: Vec<Vec<f64>> = (0..9).map(|_| (0..FEATURES).map(|_| 2.5 * r.normal()).collect()).collect();
    let (known, kinds) = rows(&mut r, &middle, 700);
    let how = RandomForestClassifierParameters::default().with_n_trees(12).with_max_depth(9).with_seed(7);
    let forest = Forest::fit(&Table::from_2d_vec(&known).unwrap(), &kinds, how).unwrap();
    Study { table: Table::from_2d_vec(&rows(&mut r, &middle, 2800).0).unwrap(), forest }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_smartcore_cluster(s: &mut Study) -> (Vec<u32>, Vec<u32>) {
    let how = KMeansParameters { k: 8, max_iter: 3, seed: Some(11) };
    let groups: KMeans<f64, u32, Table, Vec<u32>> = KMeans::fit(&s.table, how).unwrap();
    (groups.predict(&s.table).unwrap(), s.forest.predict(&s.table).unwrap())
}

pub fn smartcore_cluster(name: &str) {
    drive(name, study(), |_| (), work_smartcore_cluster, |_, (groups, kinds)| {
        let mut sum = Sum::new();
        groups.iter().chain(kinds).for_each(|&x| sum.add(x as u64));
        sum.end()
    });
}
