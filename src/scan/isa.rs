//! Finds pieces of an expression graph that behave like one x86-64 instruction, as isa_cover.py does.
//!
//! A piece is a node (the root) and one to three inner nodes (the leaves) that cut it off from everything else.
//! It runs on inputs that depend on the widths alone, so what an instruction answers on them is computed once
//! and found again by hash. Constants of an instruction (mask, matrix, table, bounds) are read off the answers.
//! Everything reported here agrees on every sample and is still only a guess: `laws.Cover` has to be proved.
use super::contract::{Op, Region};
use super::eval::{crc32c, limbs, put, Marks, Plane, Program, LANES};
use super::gf2::{self, class_pair, map_pair};
use super::inputs::{interesting, Rng};
use super::wide::U256;
use std::collections::HashMap;

pub const MIN_OPS: usize = 4;
const CUTS: usize = 8; // alternatives kept per node
const WIDEST: u16 = 128;

pub struct Cover {
    pub root: u32,
    pub leaves: Vec<u32>,
    pub op: &'static str,
    /// The constants, as the inside of a JSON object.
    pub params: String,
    /// Operations of the piece that are not free.
    pub work: usize,
}

fn mask(w: u32) -> u128 {
    if w >= 128 {
        !0
    } else {
        (1 << w) - 1
    }
}

// -- pieces --------------------------------------------------------------------------------------

/// Up to three nodes in rising order.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Cut {
    n: u8,
    at: [u32; 3],
}

impl Cut {
    const EMPTY: Cut = Cut { n: 0, at: [0; 3] };

    fn leaves(&self) -> &[u32] {
        &self.at[..self.n as usize]
    }

    fn key(&self) -> (u8, u64) {
        (self.n, self.at.iter().map(|&x| x as u64).sum())
    }

    fn union(&self, o: &Cut) -> Option<Cut> {
        let (mut r, mut i, mut j) = (Cut::EMPTY, 0, 0);
        let (a, b) = (self.leaves(), o.leaves());
        while i < a.len() || j < b.len() {
            let v = match (a.get(i), b.get(j)) {
                (Some(&x), Some(&y)) => x.min(y),
                (Some(&x), None) | (None, Some(&x)) => x,
                (None, None) => break,
            };
            i += (a.get(i) == Some(&v)) as usize;
            j += (b.get(j) == Some(&v)) as usize;
            *r.at.get_mut(r.n as usize)? = v;
            r.n += 1;
        }
        Some(r)
    }

    fn inside(&self, o: &Cut) -> bool {
        self.n < o.n && self.leaves().iter().all(|x| o.leaves().contains(x))
    }
}

/// The nodes that node i is computed from, none for a constant. None if it comes from outside (laws.below).
fn below(r: &Region, i: u32) -> Option<Vec<u32>> {
    let n = &r.nodes[i as usize];
    if n.op.arity() > 0 {
        return Some(n.args().to_vec());
    }
    match r.table_of(n) {
        Some((offset, ..)) => Some(vec![offset]),
        None => (n.op == Op::Const).then(Vec::new),
    }
}

/// For every node that is used, a few sets of at most three nodes that cut it off.
fn cuts(r: &Region, live: &[bool]) -> Vec<Vec<Cut>> {
    let mut out: Vec<Vec<Cut>> = Vec::with_capacity(r.nodes.len());
    let (mut merged, mut next) = (vec![], vec![]);
    let mut live = live.to_vec();
    for i in (0..r.nodes.len())
        .rev()
        .filter(|&i| r.nodes[i].op == Op::Load)
    {
        // Offsets in tables are part of a piece, too.
        let mut stack = if live[i] {
            below(r, i as u32).unwrap_or_default()
        } else {
            vec![]
        };
        while let Some(n) = stack.pop() {
            if !std::mem::replace(&mut live[n as usize], true) {
                stack.extend(below(r, n).unwrap_or_default());
            }
        }
    }
    for i in 0..r.nodes.len() as u32 {
        if !live[i as usize] && r.nodes[i as usize].op != Op::Const {
            out.push(vec![]);
            continue;
        }
        let me = Cut {
            n: 1,
            at: [i, 0, 0],
        };
        let under = below(r, i);
        if r.nodes[i as usize].op == Op::Const {
            out.push(vec![Cut::EMPTY]);
            continue;
        }
        let Some(under) = under.filter(|u| u.iter().all(|&a| a < i && !out[a as usize].is_empty()))
        else {
            out.push(vec![me]);
            continue;
        };
        merged.clear();
        merged.push(Cut::EMPTY);
        for a in under {
            next.clear();
            for p in &merged {
                for q in &out[a as usize] {
                    if let Some(c) = p.union(q) {
                        if !next.contains(&c) {
                            next.push(c);
                        }
                    }
                }
            }
            next.sort_by_key(Cut::key);
            // Python keeps 16 and breaks ties by the order of a set. Ties are kept here.
            let last = next.get(2 * CUTS - 1).map(Cut::key);
            next.retain(|c| last.is_none_or(|k| c.key() <= k));
            std::mem::swap(&mut merged, &mut next);
        }
        let mut mine: Vec<Cut> = merged
            .iter()
            .filter(|c| !merged.iter().any(|d| d.inside(c)))
            .copied()
            .collect();
        let last = mine.get(CUTS - 1).map(Cut::key);
        mine.retain(|c| last.is_none_or(|k| c.key() <= k));
        mine.push(me);
        out.push(mine);
    }
    out
}

// -- instructions without constants --------------------------------------------------------------

type Apply = Box<dyn Fn(&[u128]) -> u128>;

/// (name, constants, what it computes)
type Entry = (&'static str, String, Apply);

fn entry(name: &'static str, f: impl Fn(&[u128]) -> u128 + 'static) -> Entry {
    (name, String::new(), Box::new(f))
}

fn bytes(x: u128, n: u32) -> impl Iterator<Item = u128> {
    (0..n).step_by(8).map(move |i| x >> i & 255)
}

fn length(x: u128) -> u32 {
    128 - x.leading_zeros()
}

fn one_input(n: u32, w: u32) -> Vec<Entry> {
    let mut out = vec![entry("popcnt", |a| a[0].count_ones() as u128)];
    if matches!(n, 8 | 16 | 32 | 64) {
        out.push(entry("tzcnt", move |a| {
            a[0].trailing_zeros().min(n) as u128
        }));
        out.push(entry("lzcnt", move |a| (n - length(a[0])) as u128));
        out.push(entry("blsi", |a| a[0] & a[0].wrapping_neg()));
        out.push(entry("blsr", move |a| a[0] & a[0].wrapping_sub(1)));
        out.push(entry("blsmsk", move |a| {
            (a[0] ^ a[0].wrapping_sub(1)) & mask(n)
        }));
        if w == n {
            out.push(entry("abs", move |a| {
                if a[0] >> (n - 1) == 1 {
                    a[0].wrapping_neg()
                } else {
                    a[0]
                }
            }));
            for k in 1..n {
                out.push((
                    "rol",
                    format!("\"count\":{k}"),
                    Box::new(move |a| a[0] << k | a[0] >> (n - k)),
                ));
            }
            if n > 8 {
                out.push(entry("bswap", move |a| a[0].swap_bytes() >> (128 - n)));
            }
        }
    }
    if n.is_multiple_of(8) && n >= 16 {
        out.push(entry("pmovmskb", move |a| {
            bytes(a[0], n).enumerate().map(|(i, v)| (v >> 7) << i).sum()
        }));
        if w == 1 {
            out.push(entry("any_byte_high", move |a| {
                bytes(a[0], n).any(|v| v > 127) as u128
            }));
        }
        if n <= 64 {
            out.push(entry("psadbw_zero", move |a| bytes(a[0], n).sum()));
        }
    }
    out
}

fn by_lanes(w: u32, lane: u32, f: impl Fn(u128, u128) -> u128) -> impl Fn(&[u128]) -> u128 {
    move |a| {
        (0..w)
            .step_by(lane as usize)
            .map(|i| (f(a[0] >> i & mask(lane), a[1] >> i & mask(lane)) & mask(lane)) << i)
            .fold(0, |r, v| r | v)
    }
}

pub fn carryless(x: u128, mut y: u128) -> u128 {
    let mut out = 0;
    while y != 0 {
        out ^= x << y.trailing_zeros();
        y &= y - 1;
    }
    out
}

fn two_inputs(n: u32, k: u32, w: u32) -> Vec<Entry> {
    let mut out = vec![];
    if w == 1 {
        if k == 8 && n.is_multiple_of(8) && n >= 16 {
            out.push(entry("any_byte_equal", move |a| {
                bytes(a[0], n).any(|v| v == a[1]) as u128
            }));
        }
        return out;
    }
    if n == k && k == w && w >= 8 {
        let high = 1u128 << (w - 1);
        out.push(entry("min", |a| a[0].min(a[1])));
        out.push(entry("max", |a| a[0].max(a[1])));
        let signed = || "\"signed\":true".to_string();
        out.push((
            "min",
            signed(),
            Box::new(move |a| (a[0] ^ high).min(a[1] ^ high) ^ high),
        ));
        out.push((
            "max",
            signed(),
            Box::new(move |a| (a[0] ^ high).max(a[1] ^ high) ^ high),
        ));
        out.push(entry("absdiff", |a| a[0].abs_diff(a[1])));
        out.push(entry("add_sat", move |a| {
            a[0].saturating_add(a[1]).min(mask(w))
        }));
        out.push(entry("sub_sat", |a| a[0].saturating_sub(a[1])));
        if w <= 16 {
            for down in [false, true] {
                out.push((
                    "pavg",
                    format!("\"down\":{down}"),
                    Box::new(move |a| (a[0] + a[1] + !down as u128) >> 1),
                ));
            }
        }
        if w >= 16 && w.is_multiple_of(8) {
            out.push(entry("paddb", by_lanes(w, 8, |x, y| x.wrapping_add(y))));
            out.push(entry("psubb", by_lanes(w, 8, |x, y| x.wrapping_sub(y))));
            for lane in [8, 16] {
                if w > lane && w.is_multiple_of(lane) {
                    let how = format!("\"lane\":{lane}");
                    out.push((
                        "min",
                        how.clone(),
                        Box::new(by_lanes(w, lane, |x, y| x.min(y))),
                    ));
                    out.push((
                        "max",
                        how.clone(),
                        Box::new(by_lanes(w, lane, |x, y| x.max(y))),
                    ));
                    out.push((
                        "add_sat",
                        how.clone(),
                        Box::new(by_lanes(w, lane, move |x, y| (x + y).min(mask(lane)))),
                    ));
                    out.push((
                        "sub_sat",
                        how,
                        Box::new(by_lanes(w, lane, |x, y| x.saturating_sub(y))),
                    ));
                }
            }
        }
    }
    if n == k {
        out.push(entry("andn", |a| !a[0] & a[1]));
        if matches!(n, 32 | 64) && w > n {
            out.push(entry("mulx", |a| a[0] * a[1]));
        }
    }
    if n == w && matches!(w, 8 | 16 | 32 | 64) {
        out.push(entry("rol", move |a| match (a[1] % w as u128) as u32 {
            0 => a[0],
            by => a[0] << by | a[0] >> (w - by),
        }));
        out.push(entry("bzhi", move |a| {
            if a[1] & 255 < n as u128 {
                a[0] & mask((a[1] & 255) as u32)
            } else {
                a[0]
            }
        }));
    }
    if n == 32 && w == 32 && matches!(k, 8 | 16 | 32 | 64) {
        out.push(entry("crc32", move |a| {
            crc32c(a[0] as u64, a[1] as u64, k) as u128
        }));
    }
    if n <= 64 && k <= 64 && n.max(k) >= 8 && n.min(k) > 1 {
        out.push(entry("pclmulqdq", |a| carryless(a[0], a[1])));
    }
    out
}

fn three_inputs(a: u32, b: u32, c: u32, w: u32) -> Vec<Entry> {
    let mut out = vec![];
    if a == b && matches!(a, 8 | 16 | 32 | 64) && c == 1 {
        let plus = |v: &[u128]| v[0] + v[1] + v[2];
        let minus = |v: &[u128]| v[0].wrapping_sub(v[1]).wrapping_sub(v[2]);
        if w == a {
            out.push(entry("adc", plus));
            out.push(entry("sbb", minus));
        }
        if w == 1 {
            out.push(entry("adc_carry", move |v| plus(v) >> a & 1));
            out.push(entry("sbb_borrow", move |v| minus(v) >> a & 1));
        }
    }
    out
}

/// Everything one kind of piece is compared with.
struct Shelf {
    /// Hash of the answers -> instruction, answers.
    known: HashMap<u64, Vec<(Hit, Vec<u128>)>>,
}

/// Inputs and answers of instructions, by the widths of a piece. One per thread, kept for all regions.
#[derive(Default)]
pub struct Library {
    inputs: HashMap<Vec<u16>, Vec<Vec<u128>>>,
    shelves: HashMap<(Vec<u16>, u16), Shelf>,
    /// Further inputs, and what an instruction answers on them.
    second: HashMap<(Vec<u16>, u16, Hit), Exam>,
}

/// Name, constants, second order of the leaves?
type Hit = (&'static str, String, bool);
type Exam = (Vec<Vec<u128>>, Vec<u128>);

fn hash(values: &[u128]) -> u64 {
    values.iter().fold(0x9e37_79b9_7f4a_7c15, |h: u64, &v| {
        let h = (h ^ v as u64)
            .wrapping_mul(0xff51_afd7_ed55_8ccd)
            .rotate_left(29);
        (h ^ (v >> 64) as u64)
            .wrapping_mul(0xc4ce_b9fe_1a85_ec53)
            .rotate_left(31)
    })
}

/// Where in the inputs of a piece with one leaf the triples a, b, a ^ b start.
const TRIPLES: usize = 64;
/// The input that asks a function of three words for its truth table.
const TERNARY: usize = 12;

/// What a piece with leaves of these widths runs on: every value of a single small leaf, else 128 rows.
fn inputs(widths: &[u16]) -> Vec<Vec<u128>> {
    if let [w @ 1..=8] = widths {
        return vec![(0..256).map(|v| v & mask(*w as u32)).collect()];
    }
    let (mut rng, mut out) = (Rng(4), vec![Vec::with_capacity(2 * LANES); widths.len()]);
    for row in 0..2 * LANES {
        let (near, both) = (
            rng.next() >> [0, 32, 56][rng.below(3) as usize],
            rng.chance(30),
        );
        for (leaf, &w) in widths.iter().enumerate() {
            let w = w as u32;
            let v = if row < TERNARY {
                interesting(&mut rng, w, row).low128()
            } else if row == TERNARY && widths.len() == 3 {
                [0xf0, 0xcc, 0xaa][leaf]
            } else if both {
                near.wrapping_add([0, 0, 1, !0][rng.below(4) as usize]) as u128 // equal and nearly equal inputs tell look-alikes apart
            } else {
                let j = if rng.chance(15) {
                    rng.below(12) as usize
                } else {
                    12
                };
                interesting(&mut rng, w, j).low128()
            };
            let v = v & mask(w);
            let column = &mut out[leaf];
            column.push(
                if widths.len() == 1 && row >= TRIPLES && (row - TRIPLES) % 3 == 2 {
                    column[row - 1] ^ column[row - 2]
                } else {
                    v
                },
            );
        }
    }
    out
}

/// The second order in which leaves are tried: turned around, a single bit still last.
fn turned<T: Copy>(x: &[T], widths: &[u16]) -> Vec<T> {
    let order = |bit: bool| (0..x.len()).rev().filter(move |&i| (widths[i] == 1) == bit);
    if x.len() == 3 {
        order(false).chain(order(true)).map(|i| x[i]).collect()
    } else {
        x.iter().rev().copied().collect()
    }
}

fn first_order<T: Copy>(x: &[T], widths: &[u16]) -> Vec<T> {
    let order = |bit: bool| (0..x.len()).filter(move |&i| (widths[i] == 1) == bit);
    if x.len() == 3 {
        order(false).chain(order(true)).map(|i| x[i]).collect()
    } else {
        x.to_vec()
    }
}

fn entries(widths: &[u16], w: u16) -> Vec<Entry> {
    match *widths {
        [n] => one_input(n as u32, w as u32),
        [n, k] => two_inputs(n as u32, k as u32, w as u32),
        [a, b, c] => three_inputs(a as u32, b as u32, c as u32, w as u32),
        _ => vec![],
    }
}

impl Library {
    fn inputs(&mut self, widths: &[u16]) -> &[Vec<u128>] {
        self.inputs
            .entry(widths.to_vec())
            .or_insert_with(|| inputs(widths))
    }

    /// Instructions that give these answers, as (name, constants, second order?).
    fn matching(&mut self, widths: &[u16], w: u16, answers: &[u128]) -> Vec<Hit> {
        let key = (widths.to_vec(), w);
        if !self.shelves.contains_key(&key) {
            let rows = self.inputs(widths).to_vec();
            let mut known: HashMap<u64, Vec<_>> = HashMap::new();
            for second in [false, true].into_iter().take(widths.len().min(2)) {
                let order = |x: &[u128]| {
                    if second {
                        turned(x, widths)
                    } else {
                        first_order(x, widths)
                    }
                };
                let sorted = if second {
                    turned(widths, widths)
                } else {
                    first_order(widths, widths)
                };
                for (name, params, f) in entries(&sorted, w) {
                    let row = |i: usize| rows.iter().map(|c| c[i]).collect::<Vec<_>>();
                    let answers: Vec<u128> = (0..rows[0].len())
                        .map(|i| f(&order(&row(i))) & mask(w as u32))
                        .collect();
                    if answers.iter().all(|&v| v == answers[0]) {
                        continue;
                    }
                    let same: &mut Vec<_> = known.entry(hash(&answers)).or_default();
                    if !same
                        .iter()
                        .any(|((n, p, _), a)| (*n, p, a) == (name, &params, &answers))
                    {
                        same.push(((name, params, second), answers));
                    }
                }
            }
            self.shelves.insert(key.clone(), Shelf { known });
        }
        let found = self.shelves[&key].known.get(&hash(answers));
        found
            .into_iter()
            .flatten()
            .filter(|x| x.1 == answers)
            .map(|x| x.0.clone())
            .collect()
    }

    /// Asks an instruction that fits so far 256 more questions, half of them made of extreme values.
    fn exam(&mut self, widths: &[u16], w: u16, hit: &Hit) -> &Exam {
        self.second
            .entry((widths.to_vec(), w, hit.clone()))
            .or_insert_with(|| {
                let mut rng = Rng(5);
                let mut value = |k: u16| {
                    let j = if rng.chance(50) {
                        rng.below(12) as usize
                    } else {
                        12
                    };
                    interesting(&mut rng, k as u32, j).low128()
                };
                let rows: Vec<Vec<u128>> = (0..4 * LANES)
                    .map(|_| widths.iter().map(|&k| value(k)).collect())
                    .collect();
                let order = |x: &[u128]| {
                    if hit.2 {
                        turned(x, widths)
                    } else {
                        first_order(x, widths)
                    }
                };
                let sorted = if hit.2 {
                    turned(widths, widths)
                } else {
                    first_order(widths, widths)
                };
                let f = entries(&sorted, w)
                    .into_iter()
                    .find(|e| (e.0, &e.1) == (hit.0, &hit.1))
                    .expect("it was found before")
                    .2;
                let answers = rows
                    .iter()
                    .map(|row| f(&order(row)) & mask(w as u32))
                    .collect();
                (rows, answers)
            })
    }
}

// -- instructions with constants -----------------------------------------------------------------

fn list(v: impl IntoIterator<Item = impl std::fmt::Display>) -> String {
    let v: Vec<String> = v.into_iter().map(|x| x.to_string()).collect();
    format!("[{}]", v.join(","))
}

/// Instructions whose bits are sums of input bits, for a function given by one column per input bit and its value
/// at 0.
fn by_matrix(n: u32, w: u32, cols: &[u128], zero: u128, out: &mut Vec<(&'static str, String)>) {
    let single = |c: u128| c != 0 && c & (c - 1) == 0;
    if zero == 0 {
        let plain = w == n && matches!(n, 8 | 16 | 32 | 64);
        let rotated = (1..n).any(|k| {
            cols.iter()
                .enumerate()
                .all(|(j, &c)| c == 1 << ((j as u32 + k) % n))
        });
        let swapped = n > 8
            && n.is_multiple_of(8)
            && cols
                .iter()
                .enumerate()
                .all(|(j, &c)| c == 1 << (n as usize - 8 - j / 8 * 8 + j % 8));
        if plain && (rotated || swapped) {
            return; // found by its answers
        }
        let used: Vec<u32> = (0..n).filter(|&j| cols[j as usize] != 0).collect();
        let picked: Vec<u128> = used.iter().map(|&j| cols[j as usize]).collect();
        if n <= 64 && !used.is_empty() && picked.iter().all(|&c| single(c)) {
            if picked.iter().enumerate().all(|(k, &c)| c == 1 << k) {
                if used
                    .iter()
                    .enumerate()
                    .all(|(k, &j)| j == used[0] + k as u32)
                {
                    out.push((
                        "bextr",
                        format!("\"start\":{},\"length\":{}", used[0], used.len()),
                    ));
                } else {
                    out.push((
                        "pext",
                        format!(
                            "\"mask\":{}",
                            used.iter().map(|&j| 1u128 << j).sum::<u128>()
                        ),
                    ));
                }
                return;
            }
            if used.len() > 1
                && w <= 64
                && used.iter().enumerate().all(|(k, &j)| j == k as u32)
                && picked.is_sorted_by(|a, b| a < b)
            {
                out.push(("pdep", format!("\"mask\":{}", picked.iter().sum::<u128>())));
                return;
            }
        }
        if n <= 64
            && cols[0].count_ones() > 1
            && cols[0] >> 64 == 0
            && cols
                .iter()
                .enumerate()
                .all(|(j, &c)| c == cols[0] << j & mask(w))
        {
            out.push(("pclmulqdq", format!("\"by\":{}", cols[0])));
        }
    }
    if n.is_multiple_of(8) && w == n {
        // The same 8 by 8 matrix on every byte.
        let first: Vec<u8> = cols[..8].iter().map(|&c| c as u8).collect();
        let same = cols
            .iter()
            .enumerate()
            .all(|(j, &c)| c == (first[j % 8] as u128) << (j / 8 * 8));
        let constant = zero as u8;
        if same && bytes(zero, n).all(|b| b == constant as u128) {
            let rows = gf2::transpose8(&first);
            if rows != [1, 2, 4, 8, 16, 32, 64, 128] {
                out.push((
                    "gf2p8affineqb",
                    format!("\"matrix\":{},\"constant\":{constant}", list(rows)),
                ));
            }
        }
    }
}

/// Instructions for a function of at most 8 bits, given by all its values.
pub fn by_table(n: u32, w: u32, table: &[u128], out: &mut Vec<(&'static str, String)>) {
    if w == 1 {
        for inside in [true, false] {
            let some: Vec<usize> = (0..table.len())
                .filter(|&x| (table[x] == 1) == inside)
                .collect();
            if some
                .first()
                .is_some_and(|&lo| some.len() == some[some.len() - 1] - lo + 1)
            {
                out.push((
                    "in_range",
                    format!(
                        "\"lo\":{},\"hi\":{},\"inside\":{inside}",
                        some[0],
                        some[some.len() - 1]
                    ),
                ));
                return;
            }
        }
        if n >= 6 && table.iter().skip(64).all(|&v| v == 0) {
            out.push((
                "bt",
                format!(
                    "\"mask\":{}",
                    (0..64)
                        .filter(|&x| table[x] == 1)
                        .map(|x| 1u64 << x)
                        .sum::<u64>()
                ),
            ));
        }
        if n == 8 {
            if let Some((low, high)) = class_pair(table) {
                out.push((
                    "pshufb_pair",
                    format!(
                        "\"low\":{},\"high\":{},\"test\":true",
                        list(low),
                        list(high)
                    ),
                ));
            }
        }
        return;
    }
    if table.iter().any(|&v| v > 255) {
        return;
    }
    if n <= 4 {
        out.push((
            "pshufb",
            format!(
                "\"table\":{}",
                list((0..16).map(|x| table.get(x).copied().unwrap_or(0)))
            ),
        ));
        return;
    }
    if n < 8 {
        return;
    }
    let all = |f: &dyn Fn(usize) -> u128| (0..256).all(|x| table[x] == f(x));
    if all(&|x| if x > 127 { 0 } else { table[x & 15] }) {
        out.push(("pshufb", format!("\"table\":{}", list(&table[..16]))));
    } else if all(&|x| table[x & 15]) {
        out.push((
            "pshufb",
            format!("\"table\":{},\"nibble\":\"low\"", list(&table[..16])),
        ));
    } else if all(&|x| table[x & 240]) {
        out.push((
            "pshufb",
            format!(
                "\"table\":{},\"nibble\":\"high\"",
                list(table.iter().step_by(16))
            ),
        ));
    } else {
        let mut values = table.to_vec();
        values.sort_unstable();
        values.dedup();
        match map_pair(table) {
            Some((low, high)) if values.len() > 2 => out.push((
                "pshufb_pair",
                format!("\"low\":{},\"high\":{}", list(low), list(high)),
            )),
            _ if values.len() == 2 && values[0] == 0 => {
                if let Some((low, high)) = class_pair(table) {
                    out.push((
                        "pshufb_pair",
                        format!(
                            "\"low\":{},\"high\":{},\"hit\":{}",
                            list(low),
                            list(high),
                            values[1]
                        ),
                    ));
                }
            }
            _ => (),
        }
    }
}

// -- the search ----------------------------------------------------------------------------------

/// One region on the bench.
struct Bench<'a, 'r> {
    region: &'r Region,
    program: &'a Program<'r>,
    planes: &'a mut Vec<Plane>,
    seen: Marks,
}

/// A piece ready to run.
struct Piece {
    root: u32,
    leaves: Vec<u32>,
    steps: Vec<u32>,
    work: usize,
}

impl Bench<'_, '_> {
    fn width(&self, n: u32) -> u16 {
        self.region.nodes[n as usize].w
    }

    /// What lies between root and leaves, if that is worth an instruction.
    fn piece(&mut self, root: u32, leaves: &[u32]) -> Option<Piece> {
        let (mut stack, mut steps, mut work, mut table) = (vec![root], vec![], 0, false);
        self.seen.reset(self.region.nodes.len());
        leaves.iter().for_each(|&l| _ = self.seen.first(l));
        while let Some(i) = stack.pop() {
            let n = &self.region.nodes[i as usize];
            if n.op == Op::Const || !self.seen.first(i) {
                continue;
            }
            if n.w > WIDEST {
                return None;
            }
            steps.push(self.program.step_of(i)?);
            work += !n.op.free() as usize;
            table |= n.op == Op::Load;
            stack.extend(below(self.region, i)?);
        }
        steps.sort_unstable();
        (table || work >= MIN_OPS).then(|| Piece {
            root,
            leaves: leaves.to_vec(),
            steps,
            work,
        })
    }

    /// The root on one row of inputs after the other, 64 at a time. The leaves of `p` have to be all atoms below it.
    fn run(&mut self, p: &Piece, rows: usize, input: impl Fn(usize, usize) -> u128) -> Vec<u128> {
        let mut out = Vec::with_capacity(rows);
        for first in (0..rows).step_by(LANES) {
            self.feed(&p.leaves, first, rows, &input);
            self.program.run_some(self.planes, &p.steps);
            self.answers(p.root, rows - first, &mut out);
        }
        out
    }

    fn feed(
        &mut self,
        leaves: &[u32],
        first: usize,
        rows: usize,
        input: &impl Fn(usize, usize) -> u128,
    ) {
        for (j, &leaf) in leaves.iter().enumerate() {
            for lane in 0..LANES {
                let v = input(j, (first + lane).min(rows - 1));
                let w = self.width(leaf);
                put(
                    self.planes,
                    self.program.slot[leaf as usize],
                    w,
                    lane,
                    U256::from(v),
                );
            }
        }
    }

    fn answers(&self, root: u32, most: usize, out: &mut Vec<u128>) {
        let slot = self.program.slot[root as usize] as usize;
        let high = (limbs(self.width(root)) > 1).then(|| &self.planes[slot + 1].0);
        out.extend(
            (0..LANES.min(most))
                .map(|i| self.planes[slot].0[i] as u128 | high.map_or(0, |h| h[i] as u128) << 64),
        );
    }

    /// Instructions with constants that fit a piece with one input of more than 8 bits.
    fn one_wide(
        &mut self,
        p: &Piece,
        tried: &[u128],
        got: &[u128],
        out: &mut Vec<(&'static str, String)>,
    ) {
        let (n, w) = (self.width(p.leaves[0]) as u32, self.width(p.root) as u32);
        let zero = got[0]; // the first input is 0
        if (TRIPLES..tried.len() - 2)
            .step_by(3)
            .all(|i| got[i] ^ got[i + 1] ^ got[i + 2] == zero)
        {
            let cols: Vec<u128> = self
                .run(p, n as usize, |_, i| 1 << i)
                .iter()
                .map(|c| c ^ zero)
                .collect();
            if tried
                .iter()
                .zip(got)
                .all(|(&x, &y)| gf2::apply(&cols, x) ^ zero == y)
            {
                by_matrix(n, w, &cols, zero, out);
            }
        }
        if w == 1 {
            self.by_set(p, n, tried, got, out);
            if n % 8 == 0 {
                let every = (!0u128 / 255) & mask(n);
                let fill = self.run(p, 256, |_, i| every * i as u128);
                if fill.iter().sum::<u128>() == 1 {
                    let byte = fill.iter().position(|&v| v == 1).unwrap_or(0) as u128;
                    let planted = self.run(p, LANES, |_, i| {
                        tried[i] & !(255 << (i as u32 % (n / 8) * 8))
                            | byte << (i as u32 % (n / 8) * 8)
                    });
                    if planted.iter().all(|&v| v == 1)
                        && tried
                            .iter()
                            .zip(got)
                            .all(|(&x, &y)| bytes(x, n).any(|b| b == byte) as u128 == y)
                    {
                        out.push(("any_byte_equal", format!("\"byte\":{byte}")));
                    }
                }
            }
        }
    }

    /// A test of a wide number: a range, or a few numbers below 64.
    fn by_set(
        &mut self,
        p: &Piece,
        n: u32,
        tried: &[u128],
        got: &[u128],
        out: &mut Vec<(&'static str, String)>,
    ) {
        let small = self.run(p, 256, |_, i| i as u128);
        let ones: Vec<usize> = (0..64).filter(|&x| small[x] == 1).collect();
        if !ones.is_empty()
            && small[64..].iter().all(|&v| v == 0)
            && tried
                .iter()
                .zip(got)
                .all(|(&x, &y)| y == if x < 64 { small[x as usize] } else { 0 })
        {
            let (lo, hi) = (ones[0], ones[ones.len() - 1]);
            if ones.len() == hi - lo + 1 && hi < 63 {
                out.push(("in_range", format!("\"lo\":{lo},\"hi\":{hi}")));
            } else {
                out.push((
                    "bt",
                    format!("\"mask\":{}", ones.iter().map(|&x| 1u64 << x).sum::<u64>()),
                ));
            }
        }
        // The bounds are among the constants and their sums. Ordered as signed numbers, negative ones first.
        let (mut bounds, mut stack) = (vec![(true, 0u128)], vec![p.root]);
        self.seen.reset(self.region.nodes.len());
        while let Some(i) = stack.pop() {
            if p.leaves.contains(&i) || !self.seen.first(i) {
                continue;
            }
            let x = &self.region.nodes[i as usize];
            if x.op == Op::Const && x.w as u32 >= n {
                let v = self.region.constants[x.x as usize].low128();
                bounds.extend([
                    (true, v),
                    (true, v.wrapping_add(1)),
                    (v == 0, v.wrapping_neg()),
                    (v <= 1, 1u128.wrapping_sub(v)),
                ]);
            }
            stack.extend(x.args());
        }
        bounds.sort_unstable();
        bounds.dedup();
        bounds.truncate(40);
        let mut points: Vec<u128> = bounds
            .iter()
            .flat_map(|a| bounds.iter().map(move |b| a.1.wrapping_add(b.1) & mask(n)))
            .collect();
        points.sort_unstable();
        points.dedup();
        let values = self.run(p, points.len(), |_, i| points[i]);
        if values.iter().all(|&v| v == values[0]) {
            return;
        }
        for inside in [true, false] {
            let hit = |&i: &usize| (values[i] == 1) == inside;
            let (Some(a), Some(z)) = (
                (0..points.len()).find(hit),
                (0..points.len()).rev().find(hit),
            ) else {
                return;
            };
            if (a..=z).all(|i| hit(&i)) {
                let (lo, hi) = (points[a], points.get(z + 1).map_or(mask(n), |x| x - 1));
                // Around both ends, which so far were only guessed from the points next to them.
                let near = |i: usize| {
                    if i < LANES { lo } else { hi }
                        .wrapping_add((i % LANES) as u128)
                        .wrapping_sub(LANES as u128 / 2)
                        & mask(n)
                };
                let edges = self.run(p, 2 * LANES, |_, i| near(i));
                let more = (0..256)
                    .zip(&small)
                    .chain((0..2 * LANES).map(near).zip(&edges));
                if tried
                    .iter()
                    .copied()
                    .zip(got)
                    .chain(more)
                    .all(|(x, &y)| ((lo..=hi).contains(&x) == inside) == (y == 1))
                {
                    out.push((
                        "in_range",
                        format!("\"lo\":{lo},\"hi\":{hi},\"inside\":{inside}"),
                    ));
                }
            }
        }
    }
}

/// vpternlog: any function of three bits, on every bit. The truth table is the answer to one question.
fn ternary(w: u32, rows: &[Vec<u128>], got: &[u128]) -> Option<String> {
    let imm = got[TERNARY] & 255;
    let ignores = |bit: u32| (0..8).all(|i| imm >> i & 1 == imm >> (i ^ bit) & 1);
    if [1, 2, 4].into_iter().any(ignores) {
        return None;
    }
    let pick = |x: u128, y: u128, z: u128| {
        let turn = |v: u128, on: bool| if on { v } else { !v };
        (0..8).filter(|i| imm >> i & 1 == 1).fold(0, |r, i| {
            r | turn(x, i & 4 != 0) & turn(y, i & 2 != 0) & turn(z, i & 1 != 0)
        }) & mask(w)
    };
    (0..got.len())
        .all(|i| pick(rows[0][i], rows[1][i], rows[2][i]) == got[i])
        .then(|| format!("\"imm\":{imm}"))
}

/// The leaves of a sum with constant factors, up to 32.
fn dot_leaves(r: &Region, root: u32) -> Option<Vec<u32>> {
    let (mut out, mut stack, mut seen) = (vec![], vec![root], std::collections::HashSet::new());
    while let Some(i) = stack.pop() {
        let n = &r.nodes[i as usize];
        if n.op == Op::Const || !seen.insert(i) {
            continue;
        }
        let fixed = |a: &u32| r.nodes[*a as usize].op == Op::Const;
        let sum = match n.op {
            Op::Add | Op::Sub | Op::Zext | Op::Trunc | Op::Gep | Op::Freeze => true,
            Op::Mul => n.args().iter().any(fixed),
            Op::Shl => fixed(&n.args()[1]),
            _ => false,
        };
        if sum && n.w > 8 {
            stack.extend(n.args());
        } else {
            out.push(i);
        }
        if out.len() > 32 {
            return None;
        }
    }
    out.sort_unstable();
    Some(out)
}

/// Every piece of the region that fits an instruction on all samples, largest roots first, and how many pieces
/// were tried and matched. Multiple instructions can cover the same piece.
pub fn covers(
    region: &Region,
    program: &Program,
    planes: &mut Vec<Plane>,
    lib: &mut Library,
) -> (Vec<Cover>, usize, usize) {
    let live = region.live();
    let sets = cuts(region, &live);
    program.prepare(planes);
    let mut bench = Bench {
        region,
        program,
        planes,
        seen: Marks::default(),
    };
    // Pieces with the same leaves run together.
    let mut groups: HashMap<Cut, Vec<u32>> = HashMap::new();
    let mut order = vec![];
    let (mut out, mut tried, mut matched) = (vec![], 0, 0);
    for root in (0..region.nodes.len() as u32).rev() {
        let n = &region.nodes[root as usize];
        if !live[root as usize] || n.op == Op::Const || n.op.free() || n.w > WIDEST {
            continue;
        }
        for &c in sets[root as usize]
            .iter()
            .filter(|c| c.n > 0 && !c.leaves().contains(&root))
        {
            if c.leaves().iter().all(|&l| bench.width(l) <= WIDEST) {
                groups
                    .entry(c)
                    .or_insert_with(|| {
                        order.push(c);
                        vec![]
                    })
                    .push(root);
            }
        }
        if matches!(n.op, Op::Add | Op::Sub | Op::Mul | Op::Shl | Op::Gep)
            && (9..=32).contains(&n.w)
        {
            let leaves = dot_leaves(region, root)
                .filter(|l| l.len() > 2 && l.iter().all(|&i| bench.width(i) == 8));
            if let Some(piece) = leaves.and_then(|l| bench.piece(root, &l)) {
                tried += 1;
                if let Some(cover) = dot(&mut bench, &piece) {
                    out.push(cover);
                    matched += 1;
                }
            }
        }
    }
    for cut in order {
        let leaves = cut.leaves();
        let widths: Vec<u16> = leaves.iter().map(|&l| bench.width(l)).collect();
        let pieces: Vec<Piece> = groups[&cut]
            .iter()
            .filter_map(|&root| bench.piece(root, leaves))
            .collect();
        if pieces.is_empty() {
            continue;
        }
        tried += pieces.len();
        let mut steps: Vec<u32> = pieces.iter().flat_map(|p| &p.steps).copied().collect();
        steps.sort_unstable();
        steps.dedup();
        let rows = lib.inputs(&widths).to_vec();
        let mut answers = vec![vec![]; pieces.len()];
        for first in (0..rows[0].len()).step_by(LANES) {
            bench.feed(leaves, first, rows[0].len(), &|leaf, i| rows[leaf][i]);
            program.run_some(bench.planes, &steps);
            for (p, a) in pieces.iter().zip(&mut answers) {
                bench.answers(p.root, LANES, a);
            }
        }
        for (p, got) in pieces.iter().zip(&answers) {
            let w = bench.width(p.root);
            if got.iter().all(|v| *v == got[0]) && (widths.len() > 1 || widths[0] <= 8 || w > 1) {
                continue;
            }
            let before = out.len();
            for hit in lib.matching(&widths, w, got) {
                if widths.len() > 1 || widths[0] > 8 {
                    let (rows, answers) = lib.exam(&widths, w, &hit);
                    if bench.run(p, rows.len(), |leaf, i| rows[i][leaf]) != *answers {
                        continue;
                    }
                }
                let (op, params, second) = hit;
                let leaves = if second {
                    turned(leaves, &widths)
                } else {
                    first_order(leaves, &widths)
                };
                out.push(Cover {
                    root: p.root,
                    leaves,
                    op,
                    params,
                    work: p.work,
                });
            }
            let mut more = vec![];
            match *widths {
                [n @ 1..=8] => {
                    let table = &got[..1 << n];
                    let cols: Vec<u128> = (0..n).map(|j| table[1 << j] ^ table[0]).collect();
                    if (0..table.len()).all(|x| gf2::apply(&cols, x as u128) ^ table[0] == table[x])
                    {
                        by_matrix(n as u32, w as u32, &cols, table[0], &mut more);
                    }
                    by_table(n as u32, w as u32, table, &mut more);
                }
                [_] => bench.one_wide(p, &rows[0], got, &mut more),
                [a, b, c] if a == b && b == c && c == w && w >= 8 => {
                    more.extend(ternary(w as u32, &rows, got).map(|imm| ("vpternlog", imm)))
                }
                _ => (),
            }
            out.extend(more.into_iter().map(|(op, params)| Cover {
                root: p.root,
                leaves: first_order(leaves, &widths),
                op,
                params,
                work: p.work,
            }));
            matched += usize::from(out.len() > before);
        }
    }
    out.sort_by_key(|c| {
        (
            std::cmp::Reverse(c.root),
            c.leaves.len(),
            c.leaves.iter().map(|&l| l as u64).sum::<u64>(),
        )
    });
    (out, tried, matched)
}

/// pmaddubsw and its relatives: bytes times small constants, added up.
fn dot(bench: &mut Bench, p: &Piece) -> Option<Cover> {
    let (n, w) = (p.leaves.len(), bench.width(p.root) as u32);
    let mut rng = Rng(6);
    let random: Vec<u128> = (0..n * 2 * LANES)
        .map(|_| rng.next() as u128 & 255)
        .collect();
    let input = |leaf: usize, i: usize| {
        if i == 0 {
            0
        } else if i <= n {
            (i == leaf + 1) as u128
        } else {
            random[(i - n - 1) * n + leaf]
        }
    };
    let got = bench.run(p, 2 * LANES, input);
    let weights: Vec<u128> = got[1..=n]
        .iter()
        .map(|v| v.wrapping_sub(got[0]) & mask(w))
        .collect();
    let signed: Vec<i64> = weights
        .iter()
        .map(|&k| {
            if k >> (w - 1) == 1 {
                k as i64 - (1 << w)
            } else {
                k as i64
            }
        })
        .collect();
    let fits = |i: usize| {
        (0..n).fold(0u128, |s, leaf| {
            s.wrapping_add(input(leaf, i).wrapping_mul(weights[leaf]))
        }) & mask(w)
            == got[i]
    };
    if got[0] != 0
        || !signed.iter().all(|k| (-64..64).contains(k) && *k != 0)
        || !(0..got.len()).all(fits)
    {
        return None;
    }
    Some(Cover {
        root: p.root,
        leaves: p.leaves.clone(),
        op: "pmaddubsw",
        params: format!("\"weights\":{}", list(signed)),
        work: p.work,
    })
}

#[cfg(test)]
mod tests {
    use super::super::contract::tests::{function, region};
    use super::*;

    /// What is found at the last node, as "op{constants}".
    fn found(nodes: &str) -> Vec<String> {
        let r = region(&function(nodes, "{},{},{}")).unwrap();
        let p = Program::new(&r).unwrap();
        let last = r.nodes.len() as u32 - 1;
        let (all, _, _) = covers(&r, &p, &mut vec![], &mut Library::default());
        all.iter()
            .filter(|c| c.root == last)
            .map(|c| format!("{}{{{}}}", c.op, c.params))
            .collect()
    }

    /// A chain of operations: `$` is the node before, numbers are nodes.
    fn has(nodes: &str, what: &str) {
        let got = found(nodes);
        assert!(got.iter().any(|g| g == what), "{what} is not among {got:?}");
    }

    const X: &str = r#"{"op":"arg","w":64,"x":0}"#;

    fn constants(w: u32, values: &[u64]) -> String {
        values
            .iter()
            .map(|v| format!(r#",{{"op":"const","w":{w},"v":"{v}"}}"#))
            .collect()
    }

    #[test]
    fn bit_tricks() {
        // x & (x ^ (x - 1)) in more steps than needed, and x & (x - 1)
        let minus = r#"{"op":"add","w":64,"a":[1,2]}"#;
        let c = constants(64, &[!0]);
        has(
            &format!(
                r#"{X}{c},{minus},{{"op":"xor","w":64,"a":[1,3]}},{{"op":"xor","w":64,"a":[4,2]}},{{"op":"xor","w":64,"a":[5,2]}},{{"op":"and","w":64,"a":[1,6]}}"#
            ),
            "blsi{}",
        );
        has(
            &format!(
                r#"{X}{c},{minus},{{"op":"xor","w":64,"a":[1,2]}},{{"op":"xor","w":64,"a":[4,2]}},{{"op":"and","w":64,"a":[5,3]}},{{"op":"or","w":64,"a":[6,6]}}"#
            ),
            "blsr{}",
        );
        // (x >> 5 & 7) by way of two shifts and two masks
        let c = constants(64, &[3, 2, 31, 7]);
        has(
            &format!(
                r#"{X}{c},{{"op":"lshr","w":64,"a":[1,2]}},{{"op":"lshr","w":64,"a":[6,3]}},{{"op":"and","w":64,"a":[7,4]}},{{"op":"and","w":64,"a":[8,5]}}"#
            ),
            r#"bextr{"start":5,"length":3}"#,
        );
        // x & 1 | x >> 3 & 2: bits 0 and 4
        let c = constants(64, &[1, 3, 2]);
        has(
            &format!(
                r#"{X}{c},{{"op":"and","w":64,"a":[1,2]}},{{"op":"lshr","w":64,"a":[1,3]}},{{"op":"and","w":64,"a":[6,4]}},{{"op":"or","w":64,"a":[5,7]}}"#
            ),
            r#"pext{"mask":17}"#,
        );
        // x << 13 | x >> 51
        let c = constants(64, &[13, 51]);
        has(
            &format!(
                r#"{X}{c},{{"op":"shl","w":64,"a":[1,2]}},{{"op":"lshr","w":64,"a":[1,3]}},{{"op":"or","w":64,"a":[4,5]}},{{"op":"xor","w":64,"a":[6,1]}},{{"op":"xor","w":64,"a":[7,1]}}"#
            ),
            r#"rol{"count":13}"#,
        );
    }

    #[test]
    fn carryless_and_affine() {
        // x ^ x << 1 ^ x << 5
        let c = constants(64, &[1, 5]);
        let nodes = format!(
            r#"{X}{c},{{"op":"shl","w":64,"a":[1,2]}},{{"op":"shl","w":64,"a":[1,3]}},{{"op":"xor","w":64,"a":[1,4]}},{{"op":"xor","w":64,"a":[6,5]}}"#
        );
        has(&nodes, r#"pclmulqdq{"by":35}"#);
        assert_eq!(carryless(0b1011, 0b110), 0b111010);
        // b ^ b >> 4 on a byte
        let c = constants(8, &[4, 99]);
        let nodes = format!(
            r#"{{"op":"arg","w":8,"x":0}}{c},{{"op":"lshr","w":8,"a":[1,2]}},{{"op":"xor","w":8,"a":[1,4]}},{{"op":"xor","w":8,"a":[5,3]}},{{"op":"or","w":8,"a":[6,6]}}"#
        );
        has(
            &nodes,
            r#"gf2p8affineqb{"matrix":[17,34,68,136,16,32,64,128],"constant":99}"#,
        );
    }

    #[test]
    fn bytes_and_ranges() {
        let byte = r#"{"op":"arg","w":8,"x":0}"#;
        // '0' <= b <= '9' with a subtraction, and is it one of b"\"\\/"?
        let c = constants(8, &[208, 10, 34, 92, 47]);
        has(
            &format!(
                r#"{byte}{c},{{"op":"add","w":8,"a":[1,2]}},{{"op":"ult","w":1,"a":[7,3]}},{{"op":"not","w":1,"a":[8]}},{{"op":"not","w":1,"a":[9]}}"#
            ),
            r#"in_range{"lo":48,"hi":57,"inside":true}"#,
        );
        let any = found(&format!(
            r#"{byte}{c},{{"op":"eq","w":1,"a":[1,4]}},{{"op":"eq","w":1,"a":[1,5]}},{{"op":"eq","w":1,"a":[1,6]}},{{"op":"or","w":1,"a":[7,8]}},{{"op":"or","w":1,"a":[10,9]}}"#
        ));
        assert!(any.iter().any(|g| g.starts_with("pshufb_pair")), "{any:?}");
        // x + x > 1 is no instruction
        let none = found(&format!(
            r#"{X},{{"op":"mul","w":64,"a":[1,1]}},{{"op":"add","w":64,"a":[2,1]}},{{"op":"mul","w":64,"a":[3,3]}},{{"op":"add","w":64,"a":[4,1]}}"#
        ));
        assert!(none.is_empty(), "{none:?}");
    }

    #[test]
    fn two_and_three_words() {
        let xyz =
            r#"{"op":"arg","w":64,"x":0},{"op":"arg","w":64,"x":1},{"op":"arg","w":64,"x":2}"#;
        // majority
        has(
            &format!(
                r#"{xyz},{{"op":"and","w":64,"a":[1,2]}},{{"op":"or","w":64,"a":[1,2]}},{{"op":"and","w":64,"a":[5,3]}},{{"op":"or","w":64,"a":[4,6]}}"#
            ),
            r#"vpternlog{"imm":232}"#,
        );
        // (x + y + 1) >> 1 of bytes without overflow
        let two = r#"{"op":"arg","w":8,"x":0},{"op":"arg","w":8,"x":1},{"op":"const","w":32,"v":"1"},{"op":"zext","w":32,"a":[1]},{"op":"zext","w":32,"a":[2]}"#;
        let nodes = format!(
            r#"{two},{{"op":"add","w":32,"a":[4,5]}},{{"op":"add","w":32,"a":[6,3]}},{{"op":"lshr","w":32,"a":[7,3]}},{{"op":"add","w":32,"a":[8,3]}},{{"op":"sub","w":32,"a":[9,3]}},{{"op":"trunc","w":8,"a":[10]}},{{"op":"or","w":8,"a":[11,11]}}"#
        );
        let got = found(&nodes);
        assert!(got.iter().any(|g| g.starts_with("pavg")), "{got:?}");
    }

    #[test]
    fn partial_byte_is_not_a_byte_swap() {
        let cols: Vec<u128> = (0..9).map(|j| 1 << ((j + 1) % 9)).collect();
        let mut found = vec![];
        by_matrix(9, 9, &cols, 0, &mut found);
        assert!(!found.iter().any(|x| x.0 == "bswap"));
    }
}
