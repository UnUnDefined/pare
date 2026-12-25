//! Grids and polygons.
use crate::{Rng, Sum, drive, rounded};
use geo::triangulate_earcut::TriangulateEarcut;
use geo::{Area, Contains, ConvexHull, LineString, Point, Polygon, Simplify};
use ndarray::{Array1, Array2, Axis, Zip, s};

const N: usize = 256;

pub struct Grid {
    heat: Array2<f64>,
    now: Array2<f64>,
    next: Array2<f64>,
    blur: Array1<f64>,
}

/// A plate with a hot edge, some sources and a little noise
fn grid() -> Grid {
    let mut r = Rng::new(0x0a11_ce03);
    let mut heat = Array2::from_shape_fn((N, N), |(y, _)| if y == 0 { 100.0 } else { 20.0 } + 0.5 * r.normal());
    for _ in 0..12 {
        let (y, x, h, w, t) = (r.below(N - 40), r.below(N - 40), 3 + r.below(30), 3 + r.below(30), 40.0 + 300.0 * r.unit());
        heat.slice_mut(s![y..y + h, x..x + w]).fill(t);
    }
    let taps = [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0];
    Grid { now: heat.clone(), next: heat.clone(), heat, blur: Array1::from_iter(taps.iter().map(|t| t / 64.0)) }
}

fn five_points(now: &Array2<f64>, next: &mut Array2<f64>, k: f64) {
    let (h, w) = now.dim();
    Zip::from(next.slice_mut(s![1..h - 1, 1..w - 1]))
        .and(now.slice(s![1..h - 1, 1..w - 1]))
        .and(now.slice(s![..h - 2, 1..w - 1]))
        .and(now.slice(s![2.., 1..w - 1]))
        .and(now.slice(s![1..h - 1, ..w - 2]))
        .and(now.slice(s![1..h - 1, 2..]))
        .for_each(|out, &c, &up, &down, &left, &right| *out = c + k * (up + down + left + right - 4.0 * c));
}

fn nine_points(now: &Array2<f64>, next: &mut Array2<f64>, k: f64) {
    let (h, w) = now.dim();
    let mut inner = next.slice_mut(s![1..h - 1, 1..w - 1]);
    inner.assign(&now.slice(s![1..h - 1, 1..w - 1]));
    inner *= 1.0 - 20.0 * k;
    for (dy, dx, f) in [(0, 1, 4.0), (2, 1, 4.0), (1, 0, 4.0), (1, 2, 4.0), (0, 0, 1.0), (0, 2, 1.0), (2, 0, 1.0), (2, 2, 1.0)] {
        inner.scaled_add(k * f, &now.slice(s![dy..h - 2 + dy, dx..w - 2 + dx]));
    }
}

/// A separable convolution: first along the rows, then along the columns
fn smooth(from: &Array2<f64>, to: &mut Array2<f64>, taps: &Array1<f64>) {
    let (h, w) = from.dim();
    let m = taps.len();
    let mut half = Array2::<f64>::zeros((h, w - m + 1));
    for (mut out, row) in half.axis_iter_mut(Axis(0)).zip(from.axis_iter(Axis(0))) {
        for (o, win) in out.iter_mut().zip(row.windows(m)) {
            *o = win.dot(taps);
        }
    }
    let mut inner = to.slice_mut(s![m / 2..h - m / 2, m / 2..w - m / 2]);
    inner.fill(0.0);
    for (i, &t) in taps.iter().enumerate() {
        inner.scaled_add(t, &half.slice(s![i..h - m + 1 + i, ..]));
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_ndarray_stencil(g: &mut Grid) -> f64 {
    for _ in 0..6 {
        five_points(&g.now, &mut g.next, 0.2);
        nine_points(&g.next, &mut g.now, 0.03);
    }
    smooth(&g.now, &mut g.next, &g.blur);
    g.next.sum() + g.next.fold(0.0, |a: f64, &x| a.max(x))
}

pub fn ndarray_stencil(name: &str) {
    let prepare = |g: &mut Grid| {
        g.now.assign(&g.heat);
        g.next.assign(&g.heat);
    };
    drive(name, grid(), prepare, work_ndarray_stencil, |g, out| {
        let mut sum = Sum::new();
        sum.f64(*out);
        g.next.iter().chain(g.now.iter()).for_each(|&x| sum.f64(x));
        sum.end()
    });
}

pub struct Map {
    shapes: Vec<Polygon<f64>>,
    places: Vec<Point<f64>>,
}

/// Outlines like those of lakes and districts: a circle with bays of several sizes, and a hole in every third
fn outline(r: &mut Rng, points: usize, cx: f64, cy: f64, size: f64) -> LineString<f64> {
    let bays: Vec<(f64, f64, f64)> = (1..7).map(|k| (k as f64 * (1.0 + r.below(3) as f64), 0.35 * r.unit() / k as f64, std::f64::consts::TAU * r.unit())).collect();
    (0..points)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / points as f64;
            let d = size * (1.0 + bays.iter().map(|(f, h, p)| h * (a * f.round() + p).sin()).sum::<f64>() + 0.012 * r.normal());
            (rounded(cx + d * a.cos()), rounded(cy + d * a.sin()))
        })
        .collect()
}

fn map() -> Map {
    let mut r = Rng::new(0x0a11_ce04);
    let shapes = (0..36)
        .map(|i| {
            let (cx, cy, size, points) = (r.unit() * 1000.0, r.unit() * 1000.0, 20.0 + 80.0 * r.unit(), 24 + r.skewed(700));
            let holes = if i % 3 == 0 { vec![outline(&mut r, 12 + points / 8, cx, cy, size * 0.15)] } else { vec![] };
            Polygon::new(outline(&mut r, points, cx, cy, size), holes)
        })
        .collect();
    Map { shapes, places: (0..150).map(|_| Point::new(r.unit() * 1000.0, r.unit() * 1000.0)).collect() }
}

type Shapes = Vec<(Polygon<f64>, Polygon<f64>, Vec<usize>, usize)>;

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_geo_polygons(m: &mut Map) -> Shapes {
    let work = |p: &Polygon<f64>| {
        let coarse = p.simplify(0.8);
        let triangles = p.earcut_triangulation();
        let inside = m.places.iter().filter(|x| p.contains(*x)).count();
        (p.convex_hull(), coarse, triangles.triangle_indices.iter().map(|&i| i as usize).collect(), inside)
    };
    m.shapes.iter().map(work).collect()
}

pub fn geo_polygons(name: &str) {
    drive(name, map(), |_| (), work_geo_polygons, |_, out| {
        let mut sum = Sum::new();
        for (hull, coarse, triangles, inside) in out {
            sum.add(*inside as u64);
            sum.f64(hull.unsigned_area());
            for p in [hull, coarse] {
                p.exterior().coords().for_each(|c| {
                    sum.f64(c.x);
                    sum.f64(c.y);
                });
            }
            triangles.iter().for_each(|&i| sum.add(i as u64));
        }
        sum.end()
    });
}
