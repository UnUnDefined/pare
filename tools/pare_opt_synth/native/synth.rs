//! Finds short AVX2 / GFNI programs for functions from one byte to one byte. Built by `closed_form.py` with plain rustc.
//!
//! The input is the whole function: 256 results, and which inputs are legal. Results for the others are never looked at. Every
//! program is evaluated on all legal inputs before it is returned, by the formulas in `soft`. That is this file checking itself:
//! `program.py` evaluates it once more with formulas of its own, and `proofs.py` proves it. Nothing here has to be believed.
//!
//! Tier 1 (`tier1`) is closed forms, tier 2 (`tier2`) a search bottom-up for what is left, `checker` the test for a legal byte.
use std::collections::HashMap;
use std::fmt::Write;
use std::time::{Duration, Instant};

type T = [u8; 256];

#[derive(Clone, Copy, Debug, PartialEq)]
enum B { Xor, And, Or, Add, Sub, Subs, Adds, Min, Max, Eq, Gt }
use B::*;
const NAMES: [(B, &str); 11] = [(Xor, "xor"), (And, "and"), (Or, "or"), (Add, "add"), (Sub, "sub"), (Subs, "subs"), (Adds, "adds"), (Min, "min"), (Max, "max"), (Eq, "eq"), (Gt, "gt")];

#[inline(always)]
fn b1(o: B, a: u8, b: u8) -> u8 {
    match o {
        Xor => a ^ b, And => a & b, Or => a | b, Add => a.wrapping_add(b), Sub => a.wrapping_sub(b), Subs => a.saturating_sub(b), Adds => a.saturating_add(b),
        Min => a.min(b), Max => a.max(b), Eq => if a == b { 255 } else { 0 }, Gt => if (a as i8) > (b as i8) { 255 } else { 0 },
    }
}

/// Register 0 is x, step i writes register i + 1. The last register is the result.
#[derive(Clone, Copy, PartialEq)]
enum S { K(u8), Bin(B, u8, u8), Srl4(u8), Shuf([u8; 16], u8), Aff(u64, u8, u8), Inv(u64, u8, u8) }
#[derive(Clone, Default)]
struct P(Vec<S>);

impl P {
    /// The register that holds this step, an old one if it was computed already.
    fn put(&mut self, s: S) -> u8 {
        match self.0.iter().position(|t| *t == s) { Some(i) => i as u8 + 1, None => { self.0.push(s); self.0.len() as u8 } }
    }
    fn k(&mut self, o: B, a: u8, c: u8) -> u8 { let k = self.put(S::K(c)); self.put(S::Bin(o, a, k)) }
    fn graft(&mut self, q: &P) -> u8 {
        let mut at = vec![0u8];
        for s in &q.0 {
            let r = self.put(match *s { S::K(c) => S::K(c), S::Bin(o, a, b) => S::Bin(o, at[a as usize], at[b as usize]), S::Srl4(a) => S::Srl4(at[a as usize]),
                S::Shuf(t, a) => S::Shuf(t, at[a as usize]), S::Aff(m, a, c) => S::Aff(m, at[a as usize], c), S::Inv(m, a, c) => S::Inv(m, at[a as usize], c) });
            at.push(r);
        }
        *at.last().unwrap()
    }
    fn cost(&self) -> usize { self.0.iter().map(|s| match s { S::K(_) => 0, S::Srl4(_) => 2, _ => 1 }).sum() }
    fn text(&self) -> String {
        let mut o = String::new();
        for s in &self.0 {
            if !o.is_empty() { o.push(';') }
            match s {
                S::K(c) => write!(o, "k:{c:02x}"),
                S::Bin(b, x, y) => write!(o, "{}:{x},{y}", NAMES.iter().find(|n| n.0 == *b).unwrap().1),
                S::Srl4(a) => write!(o, "srl4:{a}"),
                S::Shuf(t, a) => { o.push_str("shuf:"); for x in t { write!(o, "{x:02x}").unwrap() } write!(o, ":{a}") }
                S::Aff(m, a, c) => write!(o, "aff:{m:016x}:{c:02x}:{a}"), S::Inv(m, a, c) => write!(o, "inv:{m:016x}:{c:02x}:{a}"),
            }.unwrap()
        }
        o
    }
}

const fn gmul(mut a: u8, mut b: u8) -> u8 {
    let mut r = 0;
    while b != 0 { if b & 1 != 0 { r ^= a } a = (a << 1) ^ if a & 128 != 0 { 0x1b } else { 0 }; b >>= 1 }
    r
}
const fn inverse() -> T { // x^254
    let mut t = [0; 256];
    let mut x = 0;
    while x < 256 { let (mut p, mut r, mut n) = (x as u8, 1u8, 254); while n != 0 { if n & 1 == 1 { r = gmul(r, p) } p = gmul(p, p); n >>= 1 } t[x] = if x == 0 { 0 } else { r }; x += 1 }
    t
}
static INV: T = inverse();
const IDENTITY: u64 = 0x0102040810204080;

#[inline(always)]
fn aff(m: u64, x: u8, c: u8) -> u8 {
    let q = m.to_le_bytes();
    (0..8).fold(0, |r, i| r | (((q[7 - i] & x).count_ones() as u8 & 1) << i)) ^ c
}

fn soft(p: &P) -> T {
    let mut r: Vec<T> = Vec::with_capacity(p.0.len() + 1);
    r.push(std::array::from_fn(|i| i as u8));
    for s in &p.0 {
        r.push(match *s {
            S::K(c) => [c; 256],
            S::Bin(o, a, b) => { let (a, b) = (&r[a as usize], &r[b as usize]); std::array::from_fn(|i| b1(o, a[i], b[i])) }
            S::Srl4(a) => r[a as usize].map(|v| v >> 4),
            S::Shuf(t, a) => r[a as usize].map(|v| if v > 127 { 0 } else { t[(v & 15) as usize] }),
            S::Aff(m, a, c) => r[a as usize].map(|v| aff(m, v, c)),
            S::Inv(m, a, c) => r[a as usize].map(|v| aff(m, INV[v as usize], c)),
        });
    }
    *r.last().unwrap()
}

/// What is wanted: f on the legal inputs, which are listed in order.
struct Goal { f: T, on: Vec<u8>, d: [bool; 256], gfni: bool }

impl Goal {
    fn new(f: T, d: [bool; 256], gfni: bool) -> Goal { Goal { f: std::array::from_fn(|i| if d[i] { f[i] } else { 0 }), on: (0..=255).filter(|&x| d[x as usize]).collect(), d, gfni } }
    /// The same inputs, another function.
    fn with(&self, g: impl Fn(u8, u8) -> u8) -> Goal { let mut f = [0; 256]; for &x in &self.on { f[x as usize] = g(self.f[x as usize], x) } Goal { f, on: self.on.clone(), d: self.d, gfni: self.gfni } }
    fn is(&self, p: &P) -> bool { let r = soft(p); self.on.iter().all(|&x| r[x as usize] == self.f[x as usize]) }
    /// x >> 4 in every byte: one matrix, or a shift of words and a mask
    fn high(&self, p: &mut P) -> u8 { p.put(if self.gfni { S::Aff(pick([4, 5, 6, 7]), 0, 0) } else { S::Srl4(0) }) }
}

/// The matrix whose result has the given bits of x at the bottom, and zeros above.
fn pick(bits: [usize; 4]) -> u64 { let mut q = [0u8; 8]; for (i, b) in bits.into_iter().enumerate() { if b < 8 { q[7 - i] = 1 << b } } u64::from_le_bytes(q) }

struct Best { step: char, p: P }
#[derive(Default)]
struct Found { all: Vec<Best> }
impl Found {
    fn cost(&self) -> usize { self.all.iter().map(|b| b.p.cost()).min().unwrap_or(99) }
    fn put(&mut self, step: char, p: P) {
        match self.all.iter_mut().find(|b| b.step == step) { Some(b) => if p.cost() < b.p.cost() { b.p = p }, None => self.all.push(Best { step, p }) }
    }
}

// -- A, B: matrices ------------------------------------------------------------------------------------------------

/// y = M g(x) + c over GF(2) on the legal inputs? Gaussian elimination on (1, bits of g(x)), at most 9 pivots.
fn affine(t: &Goal, g: impl Fn(u8) -> u8, y: impl Fn(u8) -> u8) -> Option<(u64, u8)> {
    let mut piv: [Option<(u16, u8)>; 9] = [None; 9];
    for &x in &t.on {
        let (mut v, mut y) = (g(x) as u16 | 256, y(t.f[x as usize]));
        while v != 0 {
            let b = 15 - v.leading_zeros() as usize;
            match piv[b] { Some((pv, py)) => { v ^= pv; y ^= py } None => { piv[b] = Some((v, y)); y = 0; break } }
        }
        if v == 0 && y != 0 { return None }
    }
    for b in 0..9 { // no row mentions the pivot of another one
        if let Some((mut v, mut y)) = piv[b] {
            for k in 0..b { if v >> k & 1 == 1 { if let Some((pv, py)) = piv[k] { v ^= pv; y ^= py } } }
            piv[b] = Some((v, y));
        }
    }
    let mut q = [0u8; 8]; // columns without a pivot are free: zero
    for i in 0..8 { for j in 0..8 { if let Some((_, y)) = piv[j] { q[7 - i] |= (y >> i & 1) << j } } }
    let (m, c) = (u64::from_le_bytes(q), piv[8].map_or(0, |p| p.1));
    t.on.iter().all(|&x| aff(m, g(x), c) == y(t.f[x as usize])).then_some((m, c))
}

fn matrices(t: &Goal, out: &mut Found) {
    if !t.gfni { return }
    if let Some((m, c)) = affine(t, |x| x, |y| y) { out.put('A', P(vec![S::Aff(m, 0, c)])); return }
    if let Some((m, c)) = affine(t, |x| INV[x as usize], |y| y) { out.put('B', P(vec![S::Inv(m, 0, c)])); return }
    // The inverse is its own inverse: f = inv(M x + c) if inv(f) is affine.
    if let Some((m, c)) = affine(t, |x| x, |y| INV[y as usize]) { out.put('B', P(vec![S::Aff(m, 0, c), S::Inv(IDENTITY, 1, 0)])) }
}

// -- D: two tables of half bytes --------------------------------------------------------------------------------------

/// f = L[low] op H[high]. Every op here has a direct solution for its tables.
fn pair(t: &Goal, o: B) -> Option<P> {
    let (mut l, mut h) = ([0u8; 16], [0u8; 16]);
    let at = |x: u8| ((x & 15) as usize, (x >> 4) as usize, t.f[x as usize]);
    match o {
        Xor | Add => { // potentials on the graph whose edges are the legal bytes
            let (mut kl, mut kh) = ([false; 16], [false; 16]);
            for seed in 0..16 {
                if kl[seed] { continue }
                kl[seed] = true;
                loop {
                    let mut moved = false;
                    for &x in &t.on {
                        let (a, b, y) = at(x);
                        if kl[a] && !kh[b] { h[b] = if o == Xor { y ^ l[a] } else { y.wrapping_sub(l[a]) }; kh[b] = true; moved = true }
                        else if kh[b] && !kl[a] { l[a] = if o == Xor { y ^ h[b] } else { y.wrapping_sub(h[b]) }; kl[a] = true; moved = true }
                    }
                    if !moved { break }
                }
            }
        }
        And | Or => { if o == Or { l = [255; 16]; h = [255; 16] } for &x in &t.on { let (a, b, y) = at(x); if o == And { l[a] |= y; h[b] |= y } else { l[a] &= y; h[b] &= y } } }
        Min | Max => { if o == Min { for &x in &t.on { let (a, b, y) = at(x); l[a] = l[a].max(y); h[b] = h[b].max(y) } } else { l = [255; 16]; h = [255; 16]; for &x in &t.on { let (a, b, y) = at(x); l[a] = l[a].min(y); h[b] = h[b].min(y) } } }
        _ => return None,
    }
    if !t.on.iter().all(|&x| b1(o, l[(x & 15) as usize], h[(x >> 4) as usize]) == t.f[x as usize]) { return None }
    let build = |mask: bool| { let mut p = P::default(); let low = if mask { p.k(And, 0, 15) } else { 0 }; let a = p.put(S::Shuf(l, low)); let high = t.high(&mut p); let b = p.put(S::Shuf(h, high)); p.put(S::Bin(o, a, b)); p };
    let short = build(false); // bits 4 to 6 of an index do not count, and bit 7 may do no harm
    Some(if t.is(&short) { short } else { build(true) })
}

// -- E: intervals, clamps, saturation -----------------------------------------------------------------------------------

/// Up to three intervals on which f(x) - x (or f ^ x) is a constant, and nothing happens elsewhere. Between two legal bytes the
/// border may lie anywhere, and at the ends of the legal bytes there is none.
fn intervals(t: &Goal, o: B, out: &mut Found) {
    let r = |x: u8| if o == Add { t.f[x as usize].wrapping_sub(x) } else { t.f[x as usize] ^ x };
    let mut runs: Vec<(usize, usize, u8)> = vec![]; // positions in t.on
    for (i, &x) in t.on.iter().enumerate() {
        let k = r(x);
        match runs.last_mut() { Some(l) if l.2 == k && l.1 + 1 == i => l.1 = i, _ => { if k != 0 { runs.push((i, i, k)) } } }
        if runs.len() > 3 { return }
    }
    if runs.is_empty() { return }
    let (mut p, mut acc) = (P::default(), 0);
    for (a, b, k) in runs {
        let (lo, hi, last) = (t.on[a], t.on[b], t.on[t.on.len() - 1]);
        let m = if a == 0 && b + 1 == t.on.len() { None }
            else if a == 0 && last < 128 { let c = p.put(S::K(hi + 1)); Some(p.put(S::Bin(Gt, c, 0))) } // x <= hi
            else if b + 1 == t.on.len() && last < 128 { Some(p.k(Gt, 0, lo - 1)) }
            else { let len = (hi - lo) as i32 + 1; let y = p.k(Add, 0, 127u8.wrapping_sub(hi)); Some(p.k(Gt, y, (127 - len) as i8 as u8)) }; // hi goes to 127
        let c = p.put(S::K(k));
        let v = match m { Some(m) => p.put(S::Bin(And, m, c)), None => c };
        acc = p.put(S::Bin(o, acc, v));
    }
    if t.is(&p) { out.put('E', p) }
}

fn clamps(t: &Goal, out: &mut Found) {
    let (a, z) = (t.on[0], t.on[t.on.len() - 1]);
    let (fa, fz) = (t.f[a as usize], t.f[z as usize]);
    let mut ks = vec![fa, fz, fa.wrapping_neg(), !fz, fa.wrapping_sub(a), a.wrapping_sub(fa), fz.wrapping_sub(z), z.wrapping_sub(fz), fa ^ a, fz ^ z];
    if let Some(w) = t.on.windows(2).find(|w| t.f[w[0] as usize] != t.f[w[1] as usize]) { ks.push(w[0]); ks.push(w[1]) } // first and last step
    if let Some(w) = t.on.windows(2).rev().find(|w| t.f[w[0] as usize] != t.f[w[1] as usize]) { ks.push(w[0]); ks.push(w[1]); ks.push(!w[1]) }
    ks.sort(); ks.dedup();
    let ops = [Adds, Subs, Min, Max, Add, Xor, And, Or];
    for &k in &ks { for o in ops { if t.on.iter().all(|&x| b1(o, x, k) == t.f[x as usize]) { let mut p = P::default(); p.k(o, 0, k); out.put('E', p); return } } }
    for &k in &ks { for o in ops {
        // The second step sees only the result of the first: two bytes that are equal by then need the same f.
        let (mut said, mut known) = ([0u8; 256], [false; 256]);
        if !t.on.iter().all(|&x| { let (y, f) = (b1(o, x, k) as usize, t.f[x as usize]); let ok = !known[y] || said[y] == f; known[y] = true; said[y] = f; ok }) { continue }
        for &l in &ks { for q in ops { if t.on.iter().all(|&x| b1(q, b1(o, x, k), l) == t.f[x as usize]) { let mut p = P::default(); let r = p.k(o, 0, k); p.k(q, r, l); out.put('E', p); return } } }
    } }
}

// -- F: a table of 16 behind a simple index -------------------------------------------------------------------------------

/// The table that turns g into r with one shuffle, read off.
#[inline(always)]
fn table_from(on: &[u8], g: impl Fn(u8) -> u8, r: &T) -> Option<[u8; 16]> {
    let (mut t, mut set) = ([0u8; 16], 0u16);
    for &x in on {
        let (i, y) = (g(x), r[x as usize]);
        if i > 127 { if y != 0 { return None } continue }
        let i = (i & 15) as usize;
        if set >> i & 1 == 0 { set |= 1 << i; t[i] = y } else if t[i] != y { return None }
    }
    Some(t)
}

/// f = T[g(x)], x + T[g(x)] or x ^ T[g(x)] for g made of at most two simple steps. Constants of g are only the places where the
/// wanted table output changes.
fn index(t: &Goal, out: &mut Found) {
    let mut best = out.cost();
    for (kind, o) in [None, Some(Add), Some(Xor)].into_iter().enumerate() {
        let r: T = std::array::from_fn(|i| if !t.d[i] { 0 } else { match kind { 0 => t.f[i], 1 => t.f[i].wrapping_sub(i as u8), _ => t.f[i] ^ i as u8 } });
        let extra = 1 + (kind > 0) as usize;
        let mut kinds = [false; 256]; for &x in &t.on { kinds[r[x as usize] as usize] = true }
        if kinds.iter().filter(|&&k| k).count() > 17 { continue } // one shuffle has 16 results, and 0 for a negative index
        let mut finish = |mut p: P, i: u8, table: [u8; 16], best: &mut usize| {
            let v = p.put(S::Shuf(table, i)); if let Some(o) = o { p.put(S::Bin(o, 0, v)); }
            if p.cost() < *best && t.is(&p) { *best = p.cost(); out.put('F', p) }
        };
        if t.gfni && 1 + extra < best { // any four bits of x, moved to the bottom by a matrix
            'bits: for m in 1u32..256 { if m.count_ones() != 4 { continue }
                let mut bits = [8; 4]; let mut n = 0; for b in 0..8 { if m >> b & 1 == 1 { bits[n] = b; n += 1 } }
                if let Some(table) = table_from(&t.on, |x| bits.iter().enumerate().fold(0, |r, (i, b)| r | (x >> b & 1) << i), &r) { let mut p = P::default(); let i = p.put(S::Aff(pick(bits), 0, 0)); finish(p, i, table, &mut best); break 'bits }
            }
        }
        let cuts: Vec<(u8, u8)> = t.on.windows(2).filter(|w| r[w[0] as usize] != r[w[1] as usize]).map(|w| (w[0], w[1])).collect();
        // Two neighbours with different results tell most wrong indexes apart: ask them first.
        let mut first: Vec<u8> = cuts.iter().flat_map(|c| [c.0, c.1]).collect();
        first.extend_from_slice(&t.on);
        let mut seen = [false; 256]; first.retain(|&x| !std::mem::replace(&mut seen[x as usize], true));
        let mut ks: Vec<u8> = if cuts.len() > 16 { vec![] } else { cuts.iter().flat_map(|c| [c.0, c.1]).collect() };
        ks.sort(); ks.dedup();
        // One step: a value for every byte, and how to build it.
        let mut prim: Vec<(T, usize, Option<(B, u8, bool)>)> = Vec::with_capacity(6 * ks.len() + 3);
        let id: T = std::array::from_fn(|i| i as u8);
        prim.push((id, 0, None));
        prim.push((id.map(|x| x >> 4), if t.gfni { 1 } else { 2 }, None));
        prim.push((id.map(|x| x & 15), 1, Some((And, 15, false))));
        for &k in &ks { for (o, turned) in [(Subs, false), (Gt, false), (Gt, true), (Eq, false), (Min, false), (Max, false)] { prim.push((id.map(|x| if turned { b1(o, k, x) } else { b1(o, x, k) }), 1, Some((o, k, turned)))) } }
        let make = |p: &mut P, i: usize| match prim[i].2 { None => if i == 0 { 0 } else { t.high(p) }, Some((o, k, false)) => p.k(o, 0, k), Some((o, k, true)) => { let k = p.put(S::K(k)); p.put(S::Bin(o, k, 0)) } };
        for i in 0..prim.len() { if prim[i].1 + extra < best { if let Some(table) = table_from(&first, |x| prim[i].0[x as usize], &r) { let mut p = P::default(); let a = make(&mut p, i); finish(p, a, table, &mut best) } } }
        for i in 0..prim.len() { for j in 0..prim.len() {
            if prim[i].1 + prim[j].1 + 1 + extra >= best || i == j { continue }
            let (a, b) = (&prim[i].0, &prim[j].0);
            for q in [Add, Sub, Or, Xor, And] {
                if i > j && q != Sub { continue }
                if let Some(table) = table_from(&first, |x| b1(q, a[x as usize], b[x as usize]), &r) { let mut p = P::default(); let u = make(&mut p, i); let v = make(&mut p, j); let w = p.put(S::Bin(q, u, v)); finish(p, w, table, &mut best) }
            }
        } }
    }
}

// -- G: works for every table ---------------------------------------------------------------------------------------------

/// f = xor over i of (A_i[low] & B_i[high]). For every bit of the result there is a 16 x 16 matrix of bits, and the number of
/// terms is the largest rank among the eight. Entries for illegal bytes are free: a row is written with the rows that are there
/// if its legal entries allow that, so the rank goes down (not always as far as possible, that problem is hard).
fn rank_terms(t: &Goal) -> Vec<([u8; 16], [u8; 16])> {
    let mut out: Vec<([u8; 16], [u8; 16])> = vec![];
    let mut care = [0u16; 16];
    for &x in &t.on { care[(x >> 4) as usize] |= 1 << (x & 15) }
    let mut order: Vec<usize> = (0..16).filter(|&h| care[h] != 0).collect();
    order.sort_by_key(|&h| std::cmp::Reverse(care[h].count_ones()));
    for bit in 0..8 {
        let mut basis: Vec<u16> = vec![];
        for &h in &order {
            let want = (0..16).fold(0u16, |r, l| r | ((t.f[h << 4 | l] >> bit & 1) as u16) << l) & care[h];
            // Solve: which basis rows add up to `want` on the columns that count?
            let mut rows: Vec<(u16, u16)> = vec![]; // (row on these columns without the leading bits of the rows before it, basis rows it is made of)
            for (k, &b) in basis.iter().enumerate() {
                let (mut v, mut c) = (b & care[h], 1u16 << k);
                for &(w, d) in &rows { if v >> (15 - w.leading_zeros()) & 1 == 1 { v ^= w; c ^= d } }
                if v != 0 { rows.push((v, c)) }
            }
            let (mut v, mut c) = (want, 0u16);
            for &(w, d) in &rows { if v >> (15 - w.leading_zeros()) & 1 == 1 { v ^= w; c ^= d } }
            if v != 0 { // a new row, with zeros where nothing is asked for
                let k = basis.len();
                if out.len() <= k { out.push(([0; 16], [0; 16])) }
                for l in 0..16 { out[k].0[l] |= ((want >> l & 1) as u8) << bit }
                basis.push(want); c = 1 << k;
            }
            for k in 0..basis.len() { if c >> k & 1 == 1 { out[k].1[h] |= 1 << bit } }
        }
    }
    out
}

fn rank_program(t: &Goal) -> P {
    let terms = rank_terms(t);
    let build = |mask: bool| {
        let mut p = P::default();
        let low = if mask { p.k(And, 0, 15) } else { 0 };
        let high = t.high(&mut p);
        let mut acc = None;
        for (a, b) in &terms { let u = p.put(S::Shuf(*a, low)); let v = p.put(S::Shuf(*b, high)); let w = p.put(S::Bin(And, u, v)); acc = Some(match acc { Some(q) => p.put(S::Bin(Xor, q, w)), None => w }) }
        if acc.is_none() { let z = p.put(S::K(0)); p.put(S::Bin(And, 0, z)); } // f is 0
        p
    };
    if t.on[t.on.len() - 1] < 128 { build(false) } else { build(true) }
}

// -- all of tier 1 -----------------------------------------------------------------------------------------------------------

fn simple(t: &Goal, out: &mut Found) {
    matrices(t, out);
    if out.cost() == 1 { return }
    clamps(t, out);
    for o in [Add, Xor] { intervals(t, o, out) }
    for o in [And, Or, Xor, Add, Min, Max] { if out.cost() > 4 { if let Some(p) = pair(t, o) { out.put('D', p) } } }
}

// -- H: a default value for most bytes, and a short body for the rest -------------------------------------------------------------

/// Where f is not its most frequent value c, take a body that is right there and only there. A test for these bytes gives a mask,
/// and one or two instructions put c everywhere else: b | bad for c = 255, b - bad (saturating) or b & good for c = 0. For another c the
/// body makes f - c or f ^ c, and c comes back at the end.
fn default_value(t: &Goal, out: &mut Found) {
    let mut count = [0u32; 256];
    for &x in &t.on { count[t.f[x as usize] as usize] += 1 }
    let c = (0..256).max_by_key(|&c| count[c]).unwrap() as u8;
    if count[c as usize] < 4 || count[c as usize] as usize == t.on.len() { return }
    let set: [bool; 256] = std::array::from_fn(|x| t.d[x] && t.f[x] != c);
    let mut masks: Vec<(bool, P)> = vec![]; // (255 stands for good bytes, program)
    for (_, p) in checkers(&set, t.gfni) {
        let r = soft(&p);
        let full = |good: u8, bad: u8| (0..256).all(|x| !t.d[x] || r[x] == if set[x] { good } else { bad });
        if full(255, 0) { masks.push((true, p)) } else if full(0, 255) { masks.push((false, p)) }
        else if (0..256).all(|x| !t.d[x] || (r[x] == 0) == set[x]) { let mut q = p.clone(); let a = q.0.len() as u8; let z = q.put(S::K(0)); q.put(S::Bin(Eq, a, z)); masks.push((true, q)) }
    }
    masks.sort_by_key(|m| m.1.cost());
    masks.truncate(3);
    let Some(cheapest) = masks.first().map(|m| m.1.cost()) else { return };
    let ends: &[Option<B>] = if c == 0 || c == 255 { &[None, Some(Add)] } else { &[Some(Add), Some(Xor)] };
    for &end in ends {
        let g = Goal::new(std::array::from_fn(|x| match end { None => t.f[x], Some(Add) => t.f[x].wrapping_sub(c), _ => t.f[x] ^ c }), set, t.gfni);
        let least = g.on.iter().any(|&x| g.f[x as usize] != x) as usize; // instructions that a body has at least
        if cheapest + 1 + end.is_some() as usize + least >= out.cost() { continue }
        let inner = tier1(&g, false);
        for (good, m) in &masks { for b in &inner.all {
            let mut p = P::default();
            let (v, w) = (p.graft(&b.p), p.graft(m));
            let u = match (good, end, c) { (false, None, 255) => S::Bin(Or, v, w), (true, None, 255) => continue, (false, _, _) => S::Bin(Subs, v, w), (true, _, _) => S::Bin(And, v, w) };
            let u = p.put(u);
            if let Some(o) = end { p.k(o, u, c); }
            if t.is(&p) { out.put('H', p) }
        } }
    }
}

/// `whole` is false for the body inside of step H.
fn tier1(t: &Goal, whole: bool) -> Found {
    let mut out = Found::default();
    if t.on.is_empty() { return out }
    if t.on.iter().all(|&x| t.f[x as usize] == x) { out.put('A', P::default()); return out }
    simple(t, &mut out);
    if out.cost() > 2 {
        for (o, g) in [(Xor, t.with(|y, x| y ^ x)), (Add, t.with(|y, x| y.wrapping_sub(x)))] { // C
            let mut inner = Found::default();
            simple(&g, &mut inner);
            for b in inner.all { let mut p = P::default(); let v = p.graft(&b.p); p.put(S::Bin(o, 0, v)); if t.is(&p) { out.put('C', p) } }
        }
        index(t, &mut out);
    }
    if whole && out.cost() > 6 { default_value(t, &mut out) }
    if out.cost() > 6 {
        out.put('G', rank_program(t));
        for (o, g) in [(Xor, t.with(|y, x| y ^ x)), (Add, t.with(|y, x| y.wrapping_sub(x)))] { let mut p = P::default(); let v = p.graft(&rank_program(&g)); p.put(S::Bin(o, 0, v)); out.put('G', p) }
    }
    out.all.retain(|b| t.is(&b.p)); // the last word of this file
    out
}

// -- is a byte legal? ---------------------------------------------------------------------------------------------------------

/// Every form that fits, as (how to read the result, program). `ones`: legal bytes give 255 and all others 0. `zeros`: legal bytes
/// give 0, all others something else. `sign`: bit 7 is set for a byte that is not legal, and only then.
fn checkers(d: &[bool; 256], gfni: bool) -> Vec<(&'static str, P)> {
    let mut out: Vec<(&'static str, P)> = vec![];
    let yes: Vec<u8> = (0..=255).filter(|&x| d[x as usize]).collect();
    let no: Vec<u8> = (0..=255).filter(|&x| !d[x as usize]).collect();
    if yes.is_empty() || no.is_empty() { return out }
    let t = Goal::new([0; 256], [true; 256], gfni);
    let range = |v: &[u8]| (v[v.len() - 1] as usize - v[0] as usize + 1 == v.len()).then(|| (v[0], v[v.len() - 1]));
    if no[0] == 128 && no.len() == 128 { out.push(("sign", P::default())) }
    if let Some((lo, hi)) = range(&yes) {
        if lo == 0 { let mut p = P::default(); p.k(Subs, 0, hi); out.push(("zeros", p)) }
        if hi == 255 { let mut p = P::default(); let k = p.put(S::K(lo)); p.put(S::Bin(Subs, k, 0)); out.push(("zeros", p)) }
        if hi == 127 { let mut p = P::default(); p.k(Gt, 0, lo - 1); out.push(("ones", p)) }
    }
    for (name, set) in [("ones", &yes), ("sign", &no)] {
        if let Some((lo, hi)) = range(set) { let mut p = P::default(); let y = p.k(Add, 0, 127u8.wrapping_sub(hi)); p.k(Gt, y, (126 - (hi - lo) as i32) as i8 as u8); out.push((name, p)) }
        if set.len() <= 3 { let mut p = P::default(); let mut acc = None; for &x in set.iter() { let e = p.k(Eq, 0, x); acc = Some(match acc { Some(a) => p.put(S::Bin(Or, a, e)), None => e }) } out.push((name, p)) }
        let mut table: [u8; 16] = std::array::from_fn(|i| i as u8 ^ 1); // no byte with this low half is equal to it
        let mut used = 0u16;
        if set.iter().all(|&x| { let b = 1 << (x & 15); let new = x < 128 && used & b == 0; used |= b; table[(x & 15) as usize] = x; new }) { let mut p = P::default(); let s = p.put(S::Shuf(table, 0)); p.put(S::Bin(Eq, s, 0)); out.push((name, p)) }
    }
    for bit in 4..8 { // upper and lower case for example: x without that bit is the entry for its low half
        let k = 1u8 << bit;
        let mut table: [u8; 16] = std::array::from_fn(|i| (i as u8 ^ 1) & !k);
        let mut used = 0u16;
        if yes.iter().all(|&x| d[(x ^ k) as usize] && { let b = 1 << (x & 15); let y = x & !k; let new = used & b == 0; used |= b; let ok = new || table[(x & 15) as usize] == y; table[(x & 15) as usize] = y; ok }) {
            for mask in [false, true] {
                let mut p = P::default();
                let i = if mask { p.k(And, 0, 15) } else { 0 };
                let s = p.put(S::Shuf(table, i)); let y = p.k(And, 0, !k); p.put(S::Bin(Eq, s, y)); out.push(("ones", p));
            }
        }
    }
    let rows = |v: bool| -> [u16; 16] { std::array::from_fn(|h| (0..16).fold(0u16, |r, l| r | ((d[h << 4 | l] == v) as u16) << l)) };
    for legal in [true, false] {
        let r = rows(legal);
        let mut kinds: Vec<u16> = r.iter().copied().filter(|&x| x != 0).collect(); kinds.sort(); kinds.dedup();
        if kinds.len() > 8 { continue }
        let low: [u8; 16] = std::array::from_fn(|l| kinds.iter().enumerate().fold(0, |a, (k, w)| a | ((w >> l & 1) as u8) << k));
        let high: [u8; 16] = std::array::from_fn(|h| kinds.iter().position(|&w| w == r[h]).map_or(0, |k| 1 << k));
        let mut p = P::default();
        let i = if r[8..].iter().any(|&x| x != 0) { p.k(And, 0, 15) } else { 0 };
        let a = p.put(S::Shuf(low, i)); let j = t.high(&mut p); let b = p.put(S::Shuf(high, j)); let m = p.put(S::Bin(And, a, b));
        if legal { let z = p.put(S::K(0)); p.put(S::Bin(Eq, m, z)); }
        out.push((if legal { "sign" } else { "zeros" }, p));
    }
    { // any set: bit (high half modulo 8) of a table entry, one table for each half of the bytes
        let r = rows(false);
        let half = |at: usize| -> [u8; 16] { std::array::from_fn(|l| (0..8).fold(0, |a, h| a | ((r[at + h] >> l & 1) as u8) << h)) };
        let mut p = P::default();
        let a = p.put(S::Shuf(half(0), 0)); let y = p.k(Xor, 0, 128); let b = p.put(S::Shuf(half(8), y)); let c = p.put(S::Bin(Or, a, b));
        let j = t.high(&mut p); let e = p.put(S::Shuf(std::array::from_fn(|h| 1 << (h & 7)), j)); p.put(S::Bin(And, c, e));
        out.push(("zeros", p));
    }
    out.retain(|(how, p)| { let r = soft(p); (0..256).all(|x| match *how { "ones" => r[x] == if d[x] { 255 } else { 0 }, "zeros" => (r[x] == 0) == d[x], _ => (r[x] < 128) == d[x] }) });
    out
}

// -- tier 2: search -------------------------------------------------------------------------------------------------------------

fn hash(t: &T) -> u128 {
    let (mut a, mut b) = (0x9E3779B97F4A7C15u64, 0xC2B2AE3D27D4EB4Fu64);
    for c in t.chunks_exact(8) {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        a = (a ^ w).wrapping_mul(0xFF51AFD7ED558CCD); a ^= a >> 32;
        b = (b.rotate_left(23) ^ w).wrapping_mul(0x9FB21C651E98DF25); b ^= b >> 29;
    }
    (a as u128) << 64 | b as u128
}

#[derive(Clone, Copy)]
enum How { X, C(B, usize, u8), Turned(B, usize, u8), Two(B, usize, usize), High(usize) }
struct Bank { v: Vec<T>, how: Vec<How>, at: HashMap<u128, usize> }
fn build(b: &Bank, i: usize, p: &mut P) -> u8 {
    match b.how[i] {
        How::X => 0,
        How::C(o, a, c) => { let r = build(b, a, p); p.k(o, r, c) }
        How::Turned(o, a, c) => { let r = build(b, a, p); let k = p.put(S::K(c)); p.put(S::Bin(o, k, r)) }
        How::Two(o, a, c) => { let r = build(b, a, p); let s = build(b, c, p); p.put(S::Bin(o, r, s)) }
        How::High(a) => { let r = build(b, a, p); p.put(S::Srl4(r)) }
    }
}

/// Programs in the order of their cost. Two with the same 256 results are one. `tried` candidates are the limit, so that the same
/// question has the same answer on every machine. The clock only stops a run that is much slower than expected, and says so.
fn tier2(t: &Goal, most: usize, budget: u64, limit: Duration) -> (Option<P>, u64, usize, bool) {
    let start = Instant::now();
    let only = |g: &dyn Fn(u8) -> u8| -> T { std::array::from_fn(|i| if t.d[i] { g(i as u8) } else { 0 }) };
    let (x, fz) = (only(&|x| x), t.f);
    let (fa, fx) = (only(&|x| t.f[x as usize].wrapping_sub(x)), only(&|x| t.f[x as usize] ^ x));
    let mut ks: Vec<u8> = vec![15, fz[t.on[0] as usize], fz[t.on[t.on.len() - 1] as usize]];
    for r in [&fa, &fx, &fz] {
        let cuts: Vec<&[u8]> = t.on.windows(2).filter(|w| r[w[0] as usize] != r[w[1] as usize]).collect();
        if cuts.len() <= 16 { for w in cuts { ks.push(w[0]); ks.push(w[1]); ks.push(fz[w[1] as usize]) } break }
    }
    ks.sort(); ks.dedup(); ks.truncate(40);
    let mut b = Bank { v: vec![x], how: vec![How::X], at: HashMap::from([(hash(&x), 0)]) };
    let (mut best, mut tried): (Option<P>, u64) = (None, 0);
    let mut level = vec![0usize, 1]; // level[c] is the first program of cost c
    let mut slow = false;
    'all: for c in 1..most {
        let from = b.v.len();
        let mut fresh: Vec<(T, How)> = vec![];
        macro_rules! keep { ($t:expr, $h:expr) => {{ tried += 1; let v: T = $t; if let std::collections::hash_map::Entry::Vacant(e) = b.at.entry(hash(&v)) { e.insert(from + fresh.len()); fresh.push((v, $h)) } }} }
        for a in level[c - 1]..level[c] {
            let u = b.v[a];
            for &k in &ks {
                for o in [Xor, And, Or, Add, Subs, Adds, Min, Max, Eq, Gt] { keep!(std::array::from_fn(|i| if t.d[i] { b1(o, u[i], k) } else { 0 }), How::C(o, a, k)) }
                for o in [Gt, Subs] { keep!(std::array::from_fn(|i| if t.d[i] { b1(o, k, u[i]) } else { 0 }), How::Turned(o, a, k)) }
            }
            if tried > budget { break }
        }
        if c >= 2 { for a in level[c - 2]..level[c - 1] { let u = b.v[a]; keep!(u.map(|v| v >> 4), How::High(a)) } }
        'two: for i in 0..c { let j = c - 1 - i; for a in level[i]..level[i + 1] { let u = b.v[a]; for e in level[j]..level[j + 1] { let w = b.v[e];
            for o in [Xor, And, Or, Add, Sub, Subs, Min, Max] { if a > e && !matches!(o, Sub | Subs) { continue } keep!(std::array::from_fn(|q| if t.d[q] { b1(o, u[q], w[q]) } else { 0 }), How::Two(o, a, e)) }
            if tried > budget { break 'two }
        } if start.elapsed() > limit { slow = true; break 'two } } }
        for (v, h) in fresh { b.v.push(v); b.how.push(h) }
        level.push(b.v.len());
        for g in if c == 1 { 0 } else { from }..b.v.len() { // the end of a program: f itself, one shuffle, or two halves that add up
            let u = &b.v[g];
            let mut better = |p: P| if p.cost() <= most && best.as_ref().map_or(true, |q| p.cost() < q.cost()) && t.is(&p) { best = Some(p) };
            if *u == fz { let mut p = P::default(); build(&b, g, &mut p); better(p) }
            for (o, r) in [(None, &fz), (Some(Add), &fa), (Some(Xor), &fx)] { if let Some(s) = table_from(&t.on, |x| u[x as usize], r) { let mut p = P::default(); let q = build(&b, g, &mut p); let v = p.put(S::Shuf(s, q)); if let Some(o) = o { p.put(S::Bin(o, 0, v)); } better(p) } }
            for o in [Add, Xor] {
                let rest: T = std::array::from_fn(|i| if !t.d[i] { 0 } else if o == Add { fz[i].wrapping_sub(u[i]) } else { fz[i] ^ u[i] });
                if let Some(&k) = b.at.get(&hash(&rest)) { if k < b.v.len() { let mut p = P::default(); let r = build(&b, g, &mut p); let s = build(&b, k, &mut p); p.put(S::Bin(o, r, s)); better(p) } }
            }
        }
        if best.as_ref().map_or(false, |p| p.cost() <= c + 1) || tried > budget || slow { break 'all }
    }
    (best, tried, b.v.len(), !slow)
}

// -- what Python calls -------------------------------------------------------------------------------------------------------------

unsafe fn goal(f: *const u8, d: *const u8, gfni: u32) -> Goal {
    let (f, d) = (std::slice::from_raw_parts(f, 256), std::slice::from_raw_parts(d, 32));
    Goal::new(f.try_into().unwrap(), std::array::from_fn(|i| d[i / 8] >> (i % 8) & 1 == 1), gfni != 0)
}
unsafe fn give(s: &str, out: *mut u8, cap: usize) -> usize { if s.len() <= cap { std::ptr::copy_nonoverlapping(s.as_ptr(), out, s.len()) } s.len() }

/// A line "step cost program" for the best program of every step that found one, cheapest first.
#[no_mangle]
pub unsafe extern "C" fn pare_tier1(f: *const u8, d: *const u8, gfni: u32, out: *mut u8, cap: usize) -> usize {
    let mut r = tier1(&goal(f, d, gfni), true).all;
    r.sort_by_key(|b| b.p.cost());
    let s = r.iter().map(|b| format!("{} {} {}\n", b.step, b.p.cost(), b.p.text())).collect::<String>();
    give(&s, out, cap)
}

/// Nanoseconds for one run of tier 1, the best of `rounds`.
#[no_mangle]
pub unsafe extern "C" fn pare_tier1_ns(f: *const u8, d: *const u8, gfni: u32, rounds: u32) -> f64 {
    (0..rounds.max(1)).map(|_| { let s = Instant::now(); let g = goal(std::hint::black_box(f), d, gfni); std::hint::black_box(tier1(&g, true).all.len()); s.elapsed().as_nanos() as f64 }).fold(f64::MAX, f64::min)
}

/// A line "reading cost program" for every test of legal bytes.
#[no_mangle]
pub unsafe extern "C" fn pare_checkers(d: *const u8, gfni: u32, out: *mut u8, cap: usize) -> usize {
    let g = goal([0u8; 256].as_ptr(), d, gfni);
    let mut r = checkers(&g.d, g.gfni);
    r.sort_by_key(|b| b.1.cost());
    give(&r.iter().map(|(h, p)| format!("{h} {} {}\n", p.cost(), p.text())).collect::<String>(), out, cap)
}

/// "tried kept complete" and, if something was found, a second line "cost program".
#[no_mangle]
pub unsafe extern "C" fn pare_tier2(f: *const u8, d: *const u8, most: u32, budget: u64, limit_ms: u32, out: *mut u8, cap: usize) -> usize {
    let g = goal(f, d, 0);
    if g.on.is_empty() { return give("0 0 1\n", out, cap) }
    let (p, tried, kept, complete) = tier2(&g, most as usize, budget, Duration::from_millis(limit_ms as u64));
    give(&format!("{tried} {kept} {}\n{}", complete as u8, p.map_or(String::new(), |p| format!("{} {}\n", p.cost(), p.text()))), out, cap)
}
