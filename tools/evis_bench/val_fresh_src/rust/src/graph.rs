//! Shortest paths, components, ranks, assignments and flows.
use crate::{Rng, Sum, drive};
use pathfinding::prelude::{Matrix, astar, edmonds_karp_dense, kuhn_munkres_min};
use petgraph::algo::{dijkstra, page_rank, tarjan_scc};
use petgraph::graph::{DiGraph, NodeIndex};

pub struct Roads {
    all: DiGraph<(), u32>,
    links: DiGraph<(), u32>,
}

/// Streets of a town (a grid with gaps, most of it both ways), and long roads between places that many roads lead to
fn roads(r: &mut Rng, side: usize, edges: usize) -> DiGraph<(), u32> {
    let n = side * side;
    let mut g = DiGraph::with_capacity(n, edges);
    (0..n).for_each(|_| {
        g.add_node(());
    });
    for i in 0..n {
        for j in [(i % side + 1 < side).then_some(i + 1), (i + side < n).then_some(i + side)].into_iter().flatten() {
            if r.below(10) > 0 {
                let cost = 20 + r.skewed(400) as u32;
                g.add_edge(NodeIndex::new(i), NodeIndex::new(j), cost);
                if r.below(8) > 0 {
                    g.add_edge(NodeIndex::new(j), NodeIndex::new(i), cost + r.below(10) as u32);
                }
            }
        }
    }
    while g.edge_count() < edges {
        let (a, b) = (r.below(n), r.skewed(n));
        g.add_edge(NodeIndex::new(a), NodeIndex::new(b), 300 + r.skewed(5000) as u32);
    }
    g
}

type Routes = (Vec<petgraph::prelude::NodeIndex>, Vec<u32>, usize, Vec<f64>);

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_petgraph_routes(s: &mut Roads) -> Routes {
    let scores = dijkstra(&s.all, NodeIndex::new(17), None, |e| *e.weight());
    let mut far = vec![u32::MAX; s.all.node_count()];
    scores.iter().for_each(|(k, v)| far[k.index()] = *v);
    let parts = tarjan_scc(&s.all);
    let largest = parts.iter().max_by_key(|p| p.len()).unwrap().clone();
    let ranks = page_rank(&s.links, 0.85f64, 4);
    (largest, far, parts.len(), ranks)
}

pub fn petgraph_routes(name: &str) {
    let mut r = Rng::new(0x0a11_ce05);
    let state = Roads { all: roads(&mut r, 100, 60_000), links: roads(&mut r, 12, 860) };
    drive(name, state, |_| (), work_petgraph_routes, |_, (largest, far, parts, ranks)| {
        let mut sum = Sum::new();
        sum.add(*parts as u64);
        largest.iter().for_each(|x| sum.add(x.index() as u64));
        far.iter().for_each(|x| sum.add(*x as u64));
        ranks.iter().for_each(|x| sum.f64(*x));
        sum.end()
    });
}

pub struct Plans {
    ground: Vec<u32>, // SIDE x SIDE, what a step onto the field costs, 0 for a wall
    trips: Vec<((i32, i32), (i32, i32))>,
    costs: Matrix<i64>,
    pipes: Vec<((usize, usize), i32)>,
}

const SIDE: i32 = 96;
const STATIONS: usize = 40;

fn plans() -> Plans {
    let mut r = Rng::new(0x0a11_ce06);
    let mut ground = vec![1u32; (SIDE * SIDE) as usize];
    for _ in 0..60 {
        let (y, x, h, w) = (r.below(80), r.below(80), 2 + r.below(14), 2 + r.below(14));
        let cost = *r.pick(&[0, 2, 3, 3, 5, 8]);
        (0..h * w).for_each(|i| ground[(y + i / w) * SIDE as usize + x + i % w] = cost);
    }
    let mut free = || loop {
        let p = (r.below(SIDE as usize) as i32, r.below(SIDE as usize) as i32);
        if ground[(p.0 * SIDE + p.1) as usize] > 0 {
            return p;
        }
    };
    let trips = (0..10).map(|_| (free(), free())).collect();
    // Drivers and orders: the cost is the way between them and something for the kind of the order.
    let spots: Vec<(i64, i64)> = (0..186).map(|_| (r.below(900) as i64, r.below(900) as i64)).collect();
    let costs = Matrix::from_fn(90, 96, |(i, j)| {
        let (a, b) = (spots[i], spots[90 + j]);
        (a.0 - b.0).abs() + (a.1 - b.1).abs() + (j as i64 % 5) * 40
    });
    let pipes = (0..STATIONS).flat_map(|i| (0..7).map(move |k| (i, k))).map(|(i, _)| ((i, (i + 1 + r.skewed(STATIONS - 2)) % STATIONS), 5 + r.skewed(120) as i32)).collect();
    Plans { ground, trips, costs, pipes }
}

type Found = (Vec<Option<(Vec<(i32, i32)>, u32)>>, (i64, Vec<usize>), i32);

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_pathfinding_mix(s: &mut Plans) -> Found {
    let ground = &s.ground;
    let steps = |&(y, x): &(i32, i32)| {
        [(1, 0), (0, 1), (-1, 0), (0, -1)].into_iter().filter_map(move |(dy, dx)| {
            let (y, x) = (y + dy, x + dx);
            let cost = if (0..SIDE).contains(&y) && (0..SIDE).contains(&x) { ground[(y * SIDE + x) as usize] } else { 0 };
            (cost > 0).then_some(((y, x), cost))
        })
    };
    let ways = s.trips.iter().map(|(from, to)| astar(from, steps, |p| p.0.abs_diff(to.0) + p.1.abs_diff(to.1), |p| p == to)).collect();
    let pairs = kuhn_munkres_min(&s.costs);
    let stations: Vec<usize> = (0..STATIONS).collect();
    let (_, flow, _) = edmonds_karp_dense(&stations, &0, &(STATIONS - 1), s.pipes.iter().copied());
    (ways, pairs, flow)
}

pub fn pathfinding_mix(name: &str) {
    drive(name, plans(), |_| (), work_pathfinding_mix, |_, (ways, (cost, pairs), flow)| {
        let mut sum = Sum::new();
        for w in ways {
            // Several ways may cost the same, and which one is found is part of the result.
            sum.add(w.as_ref().map_or(0, |w| w.1 as u64 + 1));
            w.iter().flat_map(|w| &w.0).for_each(|p| sum.add((p.0 * SIDE + p.1) as u64));
        }
        sum.add(*cost as u64);
        pairs.iter().for_each(|&x| sum.add(x as u64));
        sum.add(*flow as u64);
        sum.end()
    });
}
