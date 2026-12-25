//! Which law of laws.py each carried value of a loop could follow. A carried value is set to chosen numbers,
//! everything else stays as it is, and the next value either fits or refutes the law. Only runs that meet the
//! contract's conditions and go round again can refute one, so no true law is lost. What is left is a guess.
use super::contract::{Effect, Kind, Op, Region};
use super::eval::{put, Check, Marks, Plane, Program, LANES};
use super::gf2::{self, Solver, Word};
use super::inputs::{Inputs, Rng, Rows};
use super::wide::U256;

const PER_ROW: usize = 16; // values tried for one carried value on one row
const ROWS: usize = LANES / PER_ROW;
const OWN: usize = PER_ROW - 1; // the lane that keeps the value of the row
const STATES: usize = 32; // of a finite state machine, as in laws.py

const REDUCTIONS: [&str; 11] = [
    "add", "or", "and", "xor", "umin", "umax", "mul", "smin", "smax", "uadd_sat", "usub_sat",
];

fn mask(w: u32) -> u128 {
    if w >= 128 {
        !0
    } else {
        (1 << w) - 1
    }
}

/// 1 / x modulo 2^128, for odd x.
fn inverse(x: u128) -> u128 {
    (0..7).fold(x, |r, _| {
        r.wrapping_mul(2u128.wrapping_sub(x.wrapping_mul(r)))
    })
}

/// Is there one e such that s op e = t for all of these (s, t)?
fn reduces(op: usize, runs: &[(u128, u128)], w: u32) -> bool {
    let (m, high) = (mask(w), 1 << (w - 1));
    let all = |f: &dyn Fn(u128) -> u128| runs.iter().all(|&(s, t)| f(s) & m == t);
    let Some(&(s, t)) = runs.first() else {
        return true;
    };
    let least = |flip: u128| runs.iter().map(|r| r.1 ^ flip).min().unwrap_or(0);
    let most = |flip: u128| runs.iter().map(|r| r.1 ^ flip).max().unwrap_or(0);
    match op {
        0 => all(&|x| x.wrapping_add(t.wrapping_sub(s))),
        1 => {
            let e = runs.iter().fold(0, |e, (s, t)| e | t & !s);
            all(&|x| x | e)
        }
        2 => {
            let e = runs.iter().fold(0, |e, (_, t)| e | t);
            all(&|x| x & e)
        }
        3 => all(&|x| x ^ s ^ t),
        4 => all(&|x| x.min(most(0))),
        5 => all(&|x| x.max(least(0))),
        6 => match runs.iter().find(|r| r.0 & 1 == 1) {
            Some(&(s, t)) => all(&|x| x.wrapping_mul(t.wrapping_mul(inverse(s)))),
            None => true, // too little to go by
        },
        7 => all(&|x| (x ^ high).min(most(high)) ^ high),
        8 => all(&|x| (x ^ high).max(least(high)) ^ high),
        9 => match runs.iter().find(|r| r.1 < m) {
            Some(&(s, t)) => t >= s && all(&|x| x.checked_add(t - s).unwrap_or(m).min(m)),
            None => true,
        },
        _ => match runs.iter().find(|r| r.1 > 0) {
            Some(&(s, t)) => s >= t && all(&|x| x.saturating_sub(s - t)),
            None => true,
        },
    }
}

/// The factor a of t = a s + c, if there is one. The factor is not settled if all s have the same lowest bit.
fn factor(runs: &[(u128, u128)], w: u32) -> Result<Option<u128>, ()> {
    let m = mask(w);
    let Some(&(s, t)) = runs.first() else {
        return Ok(None);
    };
    let Some(&(x, y)) = runs.iter().find(|r| (r.0 ^ s) & 1 == 1) else {
        return Ok(None);
    };
    let a = y.wrapping_sub(t).wrapping_mul(inverse(x.wrapping_sub(s)));
    let fits = runs
        .iter()
        .all(|&(x, y)| x.wrapping_sub(s).wrapping_mul(a).wrapping_add(t) & m == y);
    if fits {
        Ok(Some(a & m))
    } else {
        Err(())
    }
}

struct State {
    phi: u32,
    w: u32,
    atom: usize,
    next: u32,
    /// Steps that depend on it.
    after: Vec<u32>,
    lag: bool,
    /// The next value mentions the old one at all. If not, `lag` says everything.
    itself: bool,
    ops: [bool; REDUCTIONS.len()],
    affine: bool,
    factors: Vec<u128>,
    bitwise: bool,
    linear: bool,
    carry: bool,
    /// By how much a shift register moves down, or up: one entry per row, None once refuted.
    shifts: [Option<Vec<u32>>; 2],
    count: bool,
    /// Depends on something that is new in every turn.
    data: bool,
}

pub struct Law {
    pub states: Vec<u32>,
    pub width: u32,
    /// Each a JSON object. None if no input went round again, so that anything is possible.
    pub can: Option<Vec<String>>,
}

pub struct Laws {
    pub found: Vec<Law>,
    /// Rows that go round again.
    pub rows: usize,
}

struct Bench<'a, 'p, 'r> {
    region: &'r Region,
    inputs: &'a Inputs<'p, 'r>,
    program: &'p Program<'r>,
    planes: &'a mut Vec<Plane>,
    rows: &'a Rows,
    back: u32,
}

impl Bench<'_, '_, '_> {
    /// Lanes that meet every condition and go round again.
    fn valid(&self) -> u64 {
        Check::every(&self.inputs.checks, self.planes) & self.program.bits(self.planes, self.back)
    }

    fn next(&self, s: &State, lane: usize) -> u128 {
        self.program.value(self.planes, s.next, lane).low128()
    }

    fn set(&mut self, s: &State, lane: usize, v: u128) {
        let a = self.program.atoms[s.atom];
        put(self.planes, a.slot, a.w, lane, U256::from(v));
    }

    fn own(&self, s: &State, row: usize) -> u128 {
        self.inputs.read(self.rows, s.atom, row).low128()
    }

    fn load(&mut self, which: impl Fn(usize) -> usize) {
        self.inputs
            .load(self.rows, self.planes, |lane| which(lane) % self.rows.count);
    }
}

/// The values a carried value of w bits is set to. The first five are units of reductions.
fn values(w: u32, own: u128, rng: &mut Rng) -> [u128; PER_ROW] {
    let m = mask(w);
    let mut any = || (rng.next() as u128) << 64 | rng.next() as u128;
    let (a, b, c, d) = (any() & m, any() & m, any() & m, any());
    let small = mask((w / 4).max(1));
    [
        0,
        1,
        m,
        1 << (w - 1),
        m >> 1,
        2 & m,
        d & small,
        d >> 40 & small,
        a,
        b,
        a ^ b,
        c,
        (1 << (w - 1) | d >> 80 & small) & m,
        d & m >> (w / 2),
        own ^ 1,
        own,
    ]
}

pub fn find(
    region: &Region,
    inputs: &Inputs,
    planes: &mut Vec<Plane>,
    rows: &Rows,
    rng: &mut Rng,
) -> Laws {
    let program = inputs.program;
    let mut found = vec![];
    for (i, p) in region
        .phis
        .iter()
        .enumerate()
        .filter(|(_, p)| p.affine.is_some())
    {
        // The contract says so itself.
        let can = vec![
            "{\"law\":\"reduce\",\"ops\":[\"add\"],\"adds\":\"step\"}".into(),
            "{\"law\":\"affine\",\"factors\":[1]}".into(),
        ];
        found.push(Law {
            states: vec![i as u32],
            width: region.nodes[p.node as usize].w as u32,
            can: Some(can),
        });
    }
    let (Some(back), true) = (region.backedge, rows.count > 0) else {
        let open = region
            .phis
            .iter()
            .enumerate()
            .filter(|(_, p)| p.affine.is_none());
        found.extend(open.map(|(i, p)| Law {
            states: vec![i as u32],
            width: region.nodes[p.node as usize].w as u32,
            can: None,
        }));
        return Laws { found, rows: 0 };
    };
    let stores: Vec<&Effect> = region
        .effects
        .iter()
        .filter(|e| e.kind == Kind::Store && (2..=8).contains(&e.bytes))
        .collect();
    let mut states: Vec<State> = vec![];
    for (atom, a) in program
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.kind == Op::Phi && a.w <= 128)
    {
        let w = a.w as u32;
        states.push(State {
            phi: a.x,
            w,
            atom,
            next: region.phis[a.x as usize].next,
            after: program.after(&[(a.slot, a.w)]),
            lag: true,
            itself: program
                .support(region.phis[a.x as usize].next, &mut Marks::default())
                .contains(&(atom as u32)),
            ops: std::array::from_fn(|k| w > 1 || (1..=3).contains(&k)),
            affine: w > 1,
            factors: vec![],
            bitwise: true,
            linear: w > 1,
            carry: stores.iter().any(|e| w <= 8 * e.bytes),
            shifts: if w >= 8 {
                [Some(vec![]), Some(vec![])]
            } else {
                [None, None]
            },
            count: true,
            data: false,
        });
    }
    states.sort_by_key(|s| s.phi);
    let mut bench = Bench {
        region,
        inputs,
        program,
        planes,
        rows,
        back,
    };
    let n = states.len();
    let mut needs = vec![vec![false; n]; n]; // needs[j][i]: the next value of j moved with i, whether or not the run counts
    let mut really = vec![false; n]; // depends on another carried value in a run that counts
    let mut of_next: Vec<Vec<usize>> = vec![vec![]; n]; // carried values whose next value can move with i at all
    for i in 0..n {
        let moved: std::collections::HashSet<u32> = states[i]
            .after
            .iter()
            .map(|&s| program.output(s).start as u32)
            .collect();
        of_next[i] = (0..n)
            .filter(|&j| {
                moved.contains(&program.slot[states[j].next as usize])
                    || states[j].next == region.phis[states[i].phi as usize].node
            })
            .collect();
    }
    let mut saved = vec![];
    for group in 0..rows.count.div_ceil(ROWS).min(4) {
        let row_of = |lane: usize| group * ROWS + lane / PER_ROW;
        bench.load(row_of);
        program.run(bench.planes);
        let base: Vec<[u128; ROWS]> = states
            .iter()
            .map(|s| std::array::from_fn(|r| bench.next(s, r * PER_ROW)))
            .collect();
        for i in 0..n {
            saved.clear();
            saved.extend(
                states[i]
                    .after
                    .iter()
                    .flat_map(|&s| program.output(s))
                    .map(|k| bench.planes[k]),
            );
            let mut tried = [0u128; LANES];
            for row in 0..ROWS {
                let own = bench.own(&states[i], row_of(row * PER_ROW) % rows.count);
                tried[row * PER_ROW..][..PER_ROW].copy_from_slice(&values(states[i].w, own, rng));
            }
            (0..LANES).for_each(|lane| bench.set(&states[i], lane, tried[lane]));
            program.run_some(bench.planes, &states[i].after);
            let valid = bench.valid();
            for &j in &of_next[i] {
                for lane in 0..LANES {
                    if bench.next(&states[j], lane) != base[j][lane / PER_ROW] {
                        needs[j][i] = true;
                        really[j] |= i != j && valid >> lane & 1 == 1;
                    }
                }
            }
            for row in 0..ROWS {
                let lanes = row * PER_ROW..(row + 1) * PER_ROW;
                let table: Vec<u128> = lanes
                    .clone()
                    .map(|lane| bench.next(&states[i], lane))
                    .collect();
                states[i].refute(&tried[lanes.clone()], &table, (valid >> lanes.start) as u16);
            }
            for lane in 0..LANES {
                bench.set(&states[i], lane, tried[lane / PER_ROW * PER_ROW + OWN]);
            }
            let changed = states[i].after.iter().flat_map(|&s| program.output(s));
            for (k, &old) in changed.zip(&saved) {
                bench.planes[k] = old;
            }
        }
        // Everything read from memory changes at once.
        for a in program.atoms.iter().filter(|a| a.volatile()) {
            for lane in (0..LANES).filter(|lane| lane % PER_ROW != OWN) {
                let v = rng.wide().and(U256::mask(a.w as u32));
                put(bench.planes, a.slot, a.w, lane, v);
            }
        }
        program.run(bench.planes);
        let valid = bench.valid();
        for (s, base) in states.iter_mut().zip(&base) {
            s.data |= (0..LANES)
                .any(|lane| valid >> lane & 1 == 1 && bench.next(s, lane) != base[lane / PER_ROW]);
        }
    }
    for i in 0..n {
        let s = &states[i];
        let mut can = vec![];
        if s.lag {
            can.push("{\"law\":\"lag\"}".into());
        }
        let ops: Vec<String> = REDUCTIONS
            .iter()
            .zip(s.ops)
            .filter(|(_, ok)| *ok)
            .map(|(op, _)| format!("\"{op}\""))
            .collect();
        if !ops.is_empty() && s.itself {
            let sums = (0..n).any(|j| j != i && needs[i][j] && states[j].ops[0] && !states[j].lag);
            let term = match s.ops[0] {
                false => "",
                _ if s.count => ",\"adds\":\"count\"",
                _ if sums => ",\"adds\":\"sums\"",
                _ if bench.product(s.next) => ",\"adds\":\"products\"",
                _ => "",
            };
            can.push(format!(
                "{{\"law\":\"reduce\",\"ops\":[{}]{term}}}",
                ops.join(",")
            ));
        }
        if s.affine && s.itself {
            let factors: Vec<String> = s.factors.iter().map(|f| f.to_string()).collect();
            can.push(format!(
                "{{\"law\":\"affine\",\"factors\":[{}]}}",
                factors.join(",")
            ));
        }
        if s.bitwise && s.itself {
            can.push("{\"law\":\"bitwise\"}".into());
        }
        if s.linear && s.itself {
            can.extend(bench.linear(&[s], rng));
        }
        if !s.data && !really[i] && s.itself {
            can.push("{\"law\":\"iterate\"}".into());
        }
        if s.carry && s.itself {
            can.push("{\"law\":\"carry\"}".into());
        }
        for (dir, shifts) in ["right", "left"].iter().zip(&s.shifts) {
            if let Some(by) = shifts
                .as_ref()
                .filter(|by| s.itself && by.iter().any(|&k| k > 0))
            {
                let mut by = by.clone();
                by.sort_unstable();
                by.dedup();
                can.push(format!(
                    "{{\"law\":\"reservoir\",\"direction\":\"{dir}\",\"shifts\":{by:?}}}"
                ));
            }
        }
        can.extend(bench.machine(&[s]));
        found.push(Law {
            states: vec![s.phi],
            width: s.w,
            can: Some(can),
        });
    }
    for part in components(&needs).into_iter().filter(|p| p.len() > 1) {
        let part: Vec<&State> = part.iter().map(|&i| &states[i]).collect();
        let mut can = vec![];
        let (w, same) = (part[0].w, part.iter().all(|s| s.w == part[0].w));
        if same && w > 1 && part.len() <= 8 {
            can.extend(bench.system(&part, rng));
        }
        if (2..=512).contains(&part.iter().map(|s| s.w).sum::<u32>()) {
            can.extend(bench.linear(&part, rng));
        }
        can.extend(bench.machine(&part));
        if same && matches!(w, 32 | 64) && part.len() <= 16 && bench.mixes(&part) {
            can.push("{\"law\":\"rounds\"}".into());
        }
        found.push(Law {
            states: part.iter().map(|s| s.phi).collect(),
            width: w,
            can: Some(can),
        });
    }
    Laws {
        found,
        rows: rows.count,
    }
}

impl State {
    /// One row: next values for the values tried. Bits of `valid` say which count.
    fn refute(&mut self, tried: &[u128], table: &[u128], valid: u16) {
        let (w, m) = (self.w, mask(self.w));
        let runs: Vec<(u128, u128)> = (0..PER_ROW)
            .filter(|&k| valid >> k & 1 == 1)
            .map(|k| (tried[k], table[k]))
            .collect();
        self.lag &= runs.iter().all(|r| r.1 == runs[0].1);
        for (op, ok) in self.ops.iter_mut().enumerate().filter(|(_, ok)| **ok) {
            *ok = reduces(op, &runs, w);
        }
        self.count &= runs.iter().all(|(s, t)| t.wrapping_sub(*s) & m <= 1);
        if self.affine {
            match factor(&runs, w) {
                Err(()) => self.affine = false,
                Ok(Some(a)) if self.factors.len() < 8 && !self.factors.contains(&a) => {
                    self.factors.push(a)
                }
                Ok(_) => (),
            }
        }
        // Every bit of t is settled by the same bit of s.
        let any = |f: &dyn Fn(u128, u128) -> u128| runs.iter().fold(0, |r, &(s, t)| r | f(s, t));
        self.bitwise &= any(&|s, t| !s & t) & any(&|s, t| !s & !t) & m == 0
            && any(&|s, t| s & t) & any(&|s, t| s & !t) & m == 0;
        let all = |lanes: &[usize]| lanes.iter().all(|&k| valid >> k & 1 == 1);
        self.linear &= !all(&[0, 8, 9, 10]) || table[8] ^ table[9] ^ table[10] == table[0];
        // Adding a word and a carry moves the next carry by 0 or 1.
        self.carry &= !all(&[0, 1]) || table[1].wrapping_sub(table[0]) & m <= 1;
        for (up, shifts) in self.shifts.iter_mut().enumerate() {
            let shifted = |s: u128, k: u32| if up == 1 { s << k & m } else { s >> k };
            let same = |f: &dyn Fn(u128, u128) -> u128| {
                runs.iter()
                    .all(|r| f(r.0, r.1) & m == f(runs[0].0, runs[0].1) & m)
            };
            let by = (0..w).find(|&k| {
                same(&|s, t| t ^ shifted(s, k)) || same(&|s, t| t.wrapping_sub(shifted(s, k)))
            });
            match (shifts.as_mut(), by) {
                (Some(some), Some(k)) if runs.len() > 4 => some.push(k),
                (_, None) => *shifts = None,
                _ => (),
            }
        }
    }
}

/// Values of several states side by side, the first one lowest.
fn join(part: &[&State], mut value: impl FnMut(&State) -> u128) -> Word {
    let (mut out, mut at) = ([0u64; 8], 0);
    for s in part {
        let v = value(s);
        for k in 0..s.w {
            out[(at + k) as usize / 64] |= ((v >> k & 1) as u64) << ((at + k) % 64);
        }
        at += s.w;
    }
    out
}

fn split(part: &[&State], v: &Word) -> Vec<u128> {
    let mut at = 0;
    let one = |s: &&State| {
        let x = (0..s.w).fold(0, |r, k| {
            r | ((v[(at + k) as usize / 64] >> ((at + k) % 64) & 1) as u128) << k
        });
        at += s.w;
        x
    };
    part.iter().map(one).collect()
}

impl Bench<'_, '_, '_> {
    /// Next values of a part for given values of all of it, on one row after the other: (row, input, next, valid).
    fn joint(
        &mut self,
        part: &[&State],
        inputs: &[Vec<u128>],
        rows: usize,
        mut each: impl FnMut(usize, usize, Vec<u128>, bool) -> bool,
    ) {
        let slots: Vec<(u32, u16)> = part
            .iter()
            .map(|s| {
                (
                    self.program.atoms[s.atom].slot,
                    self.program.atoms[s.atom].w,
                )
            })
            .collect();
        let after = self.program.after(&slots);
        for row in 0..rows.min(self.rows.count) {
            self.load(|_| row);
            self.program.run(self.planes);
            for (block, some) in inputs.chunks(LANES).enumerate() {
                for lane in 0..LANES {
                    let v = &some[lane.min(some.len() - 1)];
                    part.iter().zip(v).for_each(|(s, &v)| self.set(s, lane, v));
                }
                self.program.run_some(self.planes, &after);
                let valid = self.valid();
                for lane in 0..some.len() {
                    let next = part.iter().map(|s| self.next(s, lane)).collect();
                    if !each(row, block * LANES + lane, next, valid >> lane & 1 == 1) {
                        return;
                    }
                }
            }
        }
    }

    /// s' = A s ^ c over GF(2) with the same A everywhere.
    fn linear(&mut self, part: &[&State], rng: &mut Rng) -> Option<String> {
        const RANDOM: usize = 7;
        let total = part.iter().map(|s| s.w as usize).sum::<usize>();
        let mut asked: Vec<Word> = vec![[0; 8]];
        for _ in 0..RANDOM {
            asked.push(join(part, |s| {
                ((rng.next() as u128) << 64 | rng.next() as u128) & mask(s.w)
            }));
        }
        asked.extend((0..total).map(|j| -> Word {
            std::array::from_fn(|k| if k == j / 64 { 1 << (j % 64) } else { 0 })
        }));
        let inputs: Vec<Vec<u128>> = asked.iter().map(|v| split(part, v)).collect();
        let (mut m, mut zero, mut later, mut fits) =
            (Solver::new(total), ([0; 8], false), vec![], true);
        self.joint(part, &inputs, 4, |_, i, next, valid| {
            let mut it = next.iter();
            let v = join(part, |_| *it.next().expect("one per state"));
            match i {
                0 => zero = (v, valid),
                1..=RANDOM => later.extend((valid && zero.1).then_some((i, gf2::xor(v, zero.0)))),
                _ => fits &= m.column(i - 1 - RANDOM, gf2::xor(v, zero.0), valid && zero.1),
            }
            fits
        });
        fits &= !m.settled() || later.iter().all(|(i, v)| m.apply(&asked[*i]) == *v);
        (fits && !m.trivial()).then(|| format!("{{\"law\":\"gf2\",\"columns\":[{}]}}", m.hex()))
    }

    /// Several values of one width with a constant matrix modulo 2^w.
    fn system(&mut self, part: &[&State], rng: &mut Rng) -> Option<String> {
        let (n, m) = (part.len(), mask(part[0].w));
        let mut asked = vec![vec![0u128; n]];
        asked.extend((0..n).map(|a| (0..n).map(|b| (a == b) as u128).collect()));
        asked.extend((0..6).map(|_| {
            (0..n)
                .map(|_| ((rng.next() as u128) << 64 | rng.next() as u128) & m)
                .collect()
        }));
        let mut matrix: Vec<Option<(Vec<u128>, bool)>> = vec![None; n]; // by column
        let (mut zero, mut later, mut fits) = ((vec![], false), vec![], true);
        self.joint(part, &asked, 4, |_, i, next, valid| {
            if i == 0 {
                zero = (next, valid);
                return true;
            }
            let moved: Vec<u128> = next
                .iter()
                .zip(&zero.0)
                .map(|(a, b)| a.wrapping_sub(*b) & m)
                .collect();
            let valid = valid && zero.1;
            if i > n {
                later.extend(valid.then_some((i, moved)));
                return true;
            }
            match &matrix[i - 1] {
                Some((old, true)) => fits &= !valid || *old == moved,
                Some((_, false)) if !valid => (),
                _ => matrix[i - 1] = Some((moved, valid)),
            }
            fits
        });
        let entry = |k: usize, a: usize| matrix[a].as_ref().map_or(0, |c| c.0[k]);
        let settled = matrix.iter().all(|c| c.as_ref().is_some_and(|c| c.1));
        fits &= !settled
            || later.iter().all(|(i, v)| {
                (0..n).all(|k| {
                    (0..n).fold(0u128, |s, a| {
                        s.wrapping_add(entry(k, a).wrapping_mul(asked[*i][a]))
                    }) & m
                        == v[k]
                })
            });
        let rows: Vec<String> = (0..n)
            .map(|k| {
                format!(
                    "[{}]",
                    (0..n)
                        .map(|a| entry(k, a).to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                )
            })
            .collect();
        fits.then(|| format!("{{\"law\":\"affine\",\"matrix\":[{}]}}", rows.join(",")))
    }

    /// Where a finite state machine can start: the initial values, or every constant one value can be set to.
    fn starts(&self, part: &[&State]) -> Vec<Vec<u128>> {
        let constant = |n: u32| {
            let n = &self.region.nodes[n as usize];
            (n.op == Op::Const).then(|| self.region.constants[n.x as usize].low128())
        };
        let init: Option<Vec<u128>> = part
            .iter()
            .map(|s| constant(self.region.phis[s.phi as usize].init))
            .collect();
        if let Some(init) = init {
            return vec![init];
        }
        let (mut out, mut stack, mut seen) = (vec![], vec![part[0].next], Marks::default());
        seen.reset(self.region.nodes.len());
        while let (Some(i), 1) = (stack.pop(), part.len()) {
            let n = &self.region.nodes[i as usize];
            if !seen.first(i) {
                continue;
            }
            match n.op {
                Op::Const => out.push(vec![
                    self.region.constants[n.x as usize].low128() & mask(part[0].w),
                ]),
                Op::Ite => stack.extend(&n.args()[1..]),
                Op::Trunc | Op::Zext | Op::Freeze => stack.extend(n.args()),
                _ => (),
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The values it can reach, if there are few.
    fn machine(&mut self, part: &[&State]) -> Option<String> {
        let mut found = self.starts(part);
        if found.is_empty() || found.len() > STATES {
            return None;
        }
        let slots: Vec<(u32, u16)> = part
            .iter()
            .map(|s| {
                (
                    self.program.atoms[s.atom].slot,
                    self.program.atoms[s.atom].w,
                )
            })
            .collect();
        let after = self.program.after(&slots);
        // First the rows as they are, 16 of them with 4 states at once. That refutes nearly every counter.
        let mut at = 0;
        while at < found.len() {
            let some: Vec<Vec<u128>> = found[at..].iter().take(4).cloned().collect();
            self.load(|lane| lane / 4);
            for lane in 0..LANES {
                part.iter()
                    .zip(&some[lane % 4 % some.len()])
                    .for_each(|(s, &v)| self.set(s, lane, v));
            }
            self.program.run(self.planes);
            self.collect(part, &mut found)?;
            at += some.len();
        }
        // Then every value of up to two bytes read from memory.
        let bytes: Vec<usize> = (0..self.program.atoms.len())
            .filter(|&a| self.program.atoms[a].volatile() && self.program.atoms[a].w == 8)
            .take(2)
            .collect();
        let mut at = 0;
        while at < found.len() {
            for &byte in &bytes {
                for first in (0..256 * 3).step_by(LANES) {
                    self.load(|_| first / 256);
                    self.inputs.sweep(byte, self.planes, first as u64 % 256);
                    for lane in 0..LANES {
                        part.iter()
                            .zip(&found[at])
                            .for_each(|(s, &v)| self.set(s, lane, v));
                    }
                    if first % 256 == 0 {
                        self.program.run(self.planes);
                    } else {
                        // Only the byte moved, and what depends on it or on the state.
                        let a = self.program.atoms[byte];
                        self.program
                            .run_some(self.planes, &self.program.after(&[(a.slot, a.w)]));
                        self.program.run_some(self.planes, &after);
                    }
                    self.collect(part, &mut found)?;
                }
            }
            at += 1;
        }
        let set: Vec<String> = found
            .iter()
            .map(|v| {
                format!(
                    "[{}]",
                    v.iter()
                        .map(|x| x.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                )
            })
            .collect();
        Some(format!("{{\"law\":\"fsm\",\"set\":[{}]}}", set.join(",")))
    }

    /// Adds the next values of this block. None once there are too many.
    fn collect(&self, part: &[&State], found: &mut Vec<Vec<u128>>) -> Option<()> {
        let mut valid = None; // only asked for if there is something new
        let mut v = vec![0; part.len()];
        for lane in 0..LANES {
            v.iter_mut()
                .zip(part)
                .for_each(|(v, s)| *v = self.next(s, lane));
            if !found.contains(&v) && *valid.get_or_insert_with(|| self.valid()) >> lane & 1 == 1 {
                found.push(v.clone());
            }
        }
        (found.len() <= STATES).then_some(())
    }

    /// Is the next value of every register made of additions, xors and rotations by constants?
    fn mixes(&self, part: &[&State]) -> bool {
        let w = part[0].w as u16;
        let own: Vec<u32> = part
            .iter()
            .map(|s| self.region.phis[s.phi as usize].node)
            .collect();
        let nodes = &self.region.nodes;
        let mut inside = vec![false; nodes.len()]; // depends on the registers
        for (i, n) in nodes.iter().enumerate() {
            inside[i] = own.contains(&(i as u32)) || n.args().iter().any(|&a| inside[a as usize]);
        }
        let (mut stack, mut seen) = (
            part.iter().map(|s| s.next).collect::<Vec<_>>(),
            Marks::default(),
        );
        seen.reset(nodes.len());
        while let Some(i) = stack.pop() {
            if !inside[i as usize] || own.contains(&i) || !seen.first(i) {
                continue;
            }
            let n = &nodes[i as usize];
            let a = n.args();
            let rotation = matches!(n.op, Op::Fshl | Op::Fshr)
                && a[0] == a[1]
                && nodes[a[2] as usize].op == Op::Const;
            if n.w != w || !(rotation || matches!(n.op, Op::Add | Op::Sub | Op::Xor)) {
                return false;
            }
            stack.extend(a);
        }
        true
    }

    /// Is a product of two values from memory part of this?
    fn product(&self, root: u32) -> bool {
        let nodes = &self.region.nodes;
        let mut fresh = vec![false; nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            fresh[i] = matches!(n.op, Op::Load | Op::MemResult | Op::CallOut)
                || n.args().iter().any(|&a| fresh[a as usize]);
        }
        let (mut stack, mut seen) = (vec![root], Marks::default());
        seen.reset(nodes.len());
        while let Some(i) = stack.pop() {
            let n = &nodes[i as usize];
            if n.op == Op::Mul && n.args().iter().all(|&a| fresh[a as usize]) {
                return true;
            }
            if seen.first(i) {
                stack.extend(n.args());
            }
        }
        false
    }
}

/// Strongly connected parts of a graph given by what each depends on, each part in rising order.
fn components(needs: &[Vec<bool>]) -> Vec<Vec<usize>> {
    // Iterative Tarjan search. Each frame holds the next edge to examine.
    let n = needs.len();
    let (mut index, mut low) = (vec![0; n], vec![0; n]);
    let mut active = vec![false; n];
    let (mut stack, mut frames, mut out) = (vec![], vec![], vec![]);
    let mut count = 0;
    for root in 0..n {
        if index[root] != 0 {
            continue;
        }
        frames.push((root, 0));
        while let Some((v, next)) = frames.pop() {
            if index[v] == 0 {
                count += 1;
                index[v] = count;
                low[v] = count;
                active[v] = true;
                stack.push(v);
            }
            if let Some(u) = (next..n).find(|&u| needs[v][u]) {
                frames.push((v, u + 1));
                if index[u] == 0 {
                    frames.push((u, 0));
                } else if active[u] {
                    low[v] = low[v].min(index[u]);
                }
                continue;
            }
            if low[v] == index[v] {
                let mut part = vec![];
                while let Some(u) = stack.pop() {
                    active[u] = false;
                    part.push(u);
                    if u == v {
                        break;
                    }
                }
                part.sort_unstable();
                out.push(part);
            }
            if let Some(&(parent, _)) = frames.last() {
                low[parent] = low[parent].min(low[v]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::contract::tests::region;
    use super::*;

    /// A loop over bytes with one carried value of 32 bits: node 1 is the value, node 2 the byte, node 3 the byte
    /// with 32 bits. `nodes` come after those, and the last one is the next value.
    fn laws(nodes: &str, back: &str) -> String {
        let next = 5 + nodes.matches("\"op\"").count();
        let text = format!(
            r#"{{"schema":"pare.region_contract.v2","kind":"loop","contract_complete":true,"region_mode":"full","args":[],"live_ins":[],"globals":[],"unaccounted":[],
            "effects":[{{"kind":"load","guard":0,"addr":4,"value":2,"bytes":1}}],"footprint":{{"ranges":[{{"kind":"bounded"}}]}},"exits":[],"trip":{{"counted_exits":[]}},
            "body":{{"nodes":[{{"op":"const","w":1,"v":"1"}},{{"op":"phi","w":32,"x":0}},{{"op":"load","w":8,"x":0}},{{"op":"zext","w":32,"a":[2]}},{{"op":"arg","w":64,"x":0}},
            {{"op":"const","w":32,"v":"0"}},{nodes}],"no_poison_facts":[],"assumes":[],"entry_conditions":[],"opaque":[],"backedge":{back},
            "phis":[{{"node":1,"init":5,"next":{next},"affine":null}}]}},"metadata":{{"region_id":"r","module":"m","function":"f"}}}}"#
        );
        let r = region(&text).unwrap();
        let p = Program::new(&r).unwrap();
        let mut planes = vec![];
        p.prepare(&mut planes);
        let (inputs, mut rng) = (Inputs::new(&r, &p), Rng(4));
        let mut rows = inputs.rows();
        for round in 0..4 {
            let good =
                inputs.block(&mut planes, round, &mut rng) & p.bits(&planes, r.backedge.unwrap());
            inputs.keep(&mut rows, &planes, good);
        }
        let found = find(&r, &inputs, &mut planes, &rows, &mut rng).found;
        assert_eq!(found.len(), 1);
        found[0].can.as_ref().unwrap().join(" ")
    }

    #[test]
    fn single_laws() {
        let sum = laws(r#"{"op":"add","w":32,"a":[1,3]}"#, "0");
        assert!(
            sum.contains(r#"{"law":"reduce","ops":["add"]}"#)
                && sum.contains(r#"{"law":"affine","factors":[1]}"#)
                && !sum.contains("gf2"),
            "{sum}"
        );
        let xor = laws(r#"{"op":"xor","w":32,"a":[1,3]}"#, "0");
        assert!(
            xor.contains(r#""ops":["xor"]"#)
                && xor.contains("bitwise")
                && xor.contains("gf2")
                && !xor.contains("affine"),
            "{xor}"
        );
        let hash = laws(
            r#"{"op":"const","w":32,"v":"31"},{"op":"mul","w":32,"a":[1,6]},{"op":"add","w":32,"a":[7,3]}"#,
            "0",
        );
        assert!(
            hash.contains(r#"{"law":"affine","factors":[31]}"#) && !hash.contains("reduce"),
            "{hash}"
        );
        let min = laws(r#"{"op":"umin","w":32,"a":[1,3]}"#, "0");
        assert!(
            min.contains(r#""umin""#) && !min.contains("umax") && !min.contains("add"),
            "{min}"
        );
        let fnv = laws(
            r#"{"op":"const","w":32,"v":"16777619"},{"op":"xor","w":32,"a":[1,3]},{"op":"mul","w":32,"a":[7,6]}"#,
            "0",
        );
        assert!(
            !["reduce", "affine", "gf2", "iterate", "lag", "reservoir"]
                .iter()
                .any(|l| fnv.contains(l)),
            "{fnv}"
        );
        let last = laws(r#"{"op":"add","w":32,"a":[3,3]}"#, "0");
        assert!(
            last.starts_with(r#"{"law":"lag"}"#) && !last.contains("reduce"),
            "{last}"
        );
    }

    #[test]
    fn shift_registers_and_small_machines() {
        // s' = s >> 8 | byte << 24
        let shift = laws(
            r#"{"op":"const","w":32,"v":"8"},{"op":"const","w":32,"v":"24"},{"op":"lshr","w":32,"a":[1,6]},{"op":"shl","w":32,"a":[3,7]},{"op":"or","w":32,"a":[8,9]}"#,
            "0",
        );
        assert!(
            shift.contains(r#"{"law":"reservoir","direction":"right","shifts":[8]}"#),
            "{shift}"
        );
        // s' = (s ^ byte) & 3
        let machine = laws(
            r#"{"op":"const","w":32,"v":"3"},{"op":"xor","w":32,"a":[1,3]},{"op":"and","w":32,"a":[7,6]}"#,
            "0",
        );
        assert!(
            machine.contains(r#"{"law":"fsm","set":[[0],"#)
                && machine.contains("[3]")
                && !machine.contains("[4]"),
            "{machine}"
        );
    }

    #[test]
    fn only_legal_turns_refute() {
        // s' = s < 100 ? s + byte : 7, but the loop goes on only if s < 100.
        let nodes = r#"{"op":"const","w":32,"v":"100"},{"op":"ult","w":1,"a":[1,6]},{"op":"const","w":32,"v":"7"},{"op":"add","w":32,"a":[1,3]},{"op":"ite","w":32,"a":[7,9,8]}"#;
        assert!(laws(nodes, "7").contains(r#""ops":["add""#));
        assert!(!laws(nodes, "0").contains("reduce"));
    }

    #[test]
    fn terms_and_factors() {
        for x in [1, 3, 0xdead_beef, !0u128] {
            assert_eq!(inverse(x).wrapping_mul(x), 1);
        }
        let mut rng = Rng(5);
        for w in [1, 8, 31, 64, 128] {
            let mut any = || ((rng.next() as u128) << 64 | rng.next() as u128) & mask(w);
            for _ in 0..200 {
                let (e, c) = (any(), any());
                let (m, high) = (mask(w), 1 << (w - 1));
                let apply = |op: usize, s: u128| match op {
                    0 => s.wrapping_add(e) & m,
                    1 => s | e,
                    2 => s & e,
                    3 => s ^ e,
                    4 => s.min(e),
                    5 => s.max(e),
                    6 => s.wrapping_mul(e) & m,
                    7 => (s ^ high).min(e ^ high) ^ high,
                    8 => (s ^ high).max(e ^ high) ^ high,
                    9 => s.checked_add(e).unwrap_or(m).min(m),
                    _ => s.saturating_sub(e),
                };
                let tried: Vec<u128> = (0..9).map(|_| any()).collect();
                for (op, name) in REDUCTIONS.iter().enumerate() {
                    let runs: Vec<_> = tried.iter().map(|&s| (s, apply(op, s))).collect();
                    assert!(reduces(op, &runs, w), "{name} at {w} bits");
                }
                let runs: Vec<_> = tried
                    .iter()
                    .map(|&s| (s, s.wrapping_mul(e).wrapping_add(c) & m))
                    .collect();
                assert!(factor(&runs, w).is_ok_and(|a| a.is_none_or(|a| a == e)));
            }
        }
        assert!(
            !reduces(0, &[(1, 2), (2, 4)], 8)
                && !reduces(4, &[(1, 2)], 8)
                && !reduces(1, &[(1, 0)], 8)
        );
        assert_eq!(factor(&[(0, 0), (1, 1), (2, 4)], 8), Err(()));
    }

    #[test]
    fn parts() {
        let edges = |n: usize, some: &[(usize, usize)]| {
            (0..n)
                .map(|i| (0..n).map(|j| some.contains(&(i, j))).collect())
                .collect::<Vec<Vec<bool>>>()
        };
        let mut found = components(&edges(5, &[(0, 1), (1, 2), (2, 0), (3, 3), (4, 0)]));
        found.sort();
        assert_eq!(found, [vec![0, 1, 2], vec![3], vec![4]]);
    }

    #[test]
    fn deep_component_on_a_small_stack() {
        std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn(|| {
                let n = 1024;
                let mut cycle = vec![vec![false; n]; n];
                for (i, row) in cycle.iter_mut().enumerate() {
                    row[(i + 1) % n] = true;
                }
                assert_eq!(components(&cycle), vec![(0..n).collect::<Vec<_>>()]);
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
