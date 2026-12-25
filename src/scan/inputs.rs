//! Made-up inputs that meet every condition a contract states. Which values are tried is a matter of luck
//! and good taste; which of them count is decided by `eval::Check` alone.
use super::contract::{Op, Region};
use super::eval::{
    get, limbs, low_mask, put, saturated, Check, Marks, Plane, Program, LANES, NONE, TURN, ZERO,
};
use super::wide::U256;
use std::collections::HashSet;

/// SplitMix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next() as u128 * n as u128) >> 64) as u64
    }

    pub fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }

    pub fn wide(&mut self) -> U256 {
        U256([self.next(), self.next(), self.next(), self.next()])
    }
}

/// Bytes 1, 2, 3, ... so that a byte that moves can be told from all others.
fn tags(from: u64) -> U256 {
    let word =
        |k: usize| u64::from_le_bytes(std::array::from_fn(|j| (from as usize + 8 * k + j) as u8));
    U256(std::array::from_fn(word))
}

fn repeat(word: u64) -> U256 {
    U256([word; 4])
}

/// The j-th value to try for w bits: the curated ones first, then random ones of all sizes.
pub fn interesting(rng: &mut Rng, w: u32, j: usize) -> U256 {
    let m = U256::mask(w);
    let v = match j {
        0 => U256::ZERO,
        1 => m,
        2 => repeat(0x5a5a_5a5a_5a5a_5a5a),
        3 => tags(1),
        4 => U256::ONE,
        5 => U256::bit(w - 1),
        6 => m.shr(1),
        7 => repeat(0x0101_0101_0101_0101).and(U256::mask(64)),
        8 => U256::from(0x80u64),
        9 => U256::from(0xffu64),
        10 => repeat(0x5555_5555_5555_5555),
        11 => repeat(0xaaaa_aaaa_aaaa_aaaa),
        _ => {
            let shift =
                [0, 0, 0, w / 2, w.saturating_sub(8), w.saturating_sub(3)][rng.below(6) as usize];
            return if w <= 64 {
                U256::from((rng.next() & low_mask(w)) >> shift)
            } else {
                rng.wide().and(m).shr(shift)
            };
        }
    };
    v.and(m)
}

#[derive(Clone, Copy, Debug)]
enum Goal {
    /// a op b
    Compare(Op),
    /// a, one bit, has this value
    Bit(bool),
}

/// How to make one comparison come out as wanted: move one atom by the difference.
struct Repair {
    goal: Goal,
    a: u32,
    b: u32,
    atom: usize,
    steps: Vec<u32>,
}

/// The rows found so far: one column of planes per atom.
#[derive(Clone)]
pub struct Rows {
    pub planes: Vec<Plane>,
    pub count: usize,
}

pub struct Inputs<'p, 'r> {
    region: &'r Region,
    pub program: &'p Program<'r>,
    pub checks: Vec<Check>,
    /// First column of each atom in `Rows`.
    column: Vec<usize>,
    columns: usize,
    hints: Vec<Vec<U256>>,
    twins: Vec<(usize, usize)>,
    facts: Vec<Option<(U256, U256)>>, // smallest value, number of values
    entry: Vec<Repair>,
    counts: Vec<(u32, Vec<u32>)>, // node, steps
    pub seen: Marks,
}

fn negated(op: Op) -> Op {
    match op {
        Op::Eq => Op::Ne,
        Op::Ne => Op::Eq,
        Op::Ult => Op::Uge,
        Op::Uge => Op::Ult,
        Op::Ule => Op::Ugt,
        Op::Ugt => Op::Ule,
        Op::Slt => Op::Sge,
        Op::Sge => Op::Slt,
        Op::Sle => Op::Sgt,
        _ => Op::Sle,
    }
}

/// The same comparison with its operands exchanged.
fn mirrored(op: Op) -> Op {
    match op {
        Op::Ult => Op::Ugt,
        Op::Ugt => Op::Ult,
        Op::Ule => Op::Uge,
        Op::Uge => Op::Ule,
        Op::Slt => Op::Sgt,
        Op::Sgt => Op::Slt,
        Op::Sle => Op::Sge,
        Op::Sge => Op::Sle,
        op => op,
    }
}

fn plain_comparison(op: Op) -> bool {
    matches!(
        op,
        Op::Eq
            | Op::Ne
            | Op::Ult
            | Op::Ule
            | Op::Ugt
            | Op::Uge
            | Op::Slt
            | Op::Sle
            | Op::Sgt
            | Op::Sge
    )
}

impl<'p, 'r> Inputs<'p, 'r> {
    pub fn new(region: &'r Region, program: &'p Program<'r>) -> Inputs<'p, 'r> {
        let (mut column, mut columns) = (vec![], 0);
        for a in &program.atoms {
            column.push(columns);
            columns += limbs(a.w);
        }
        let n = program.atoms.len();
        let mut me = Inputs {
            region,
            program,
            checks: Check::all(program),
            column,
            columns,
            hints: vec![vec![]; n],
            twins: vec![],
            facts: vec![None; n],
            entry: vec![],
            counts: vec![],
            seen: Marks::default(),
        };
        me.find_facts();
        me.find_hints();
        for &c in region.entry.iter().take(64) {
            me.plan(c, true, 0)
                .into_iter()
                .for_each(|r| me.entry.push(r));
        }
        for &c in &region.counts {
            let steps = program.cone(&[c], &[], &mut me.seen);
            me.counts.push((c, steps));
        }
        me
    }

    fn find_facts(&mut self) {
        let mut record = |a: usize, (lo, hi): (U256, U256)| {
            let m = U256::mask(self.program.atoms[a].w as u32);
            self.facts[a] = Some((lo.and(m), hi.sub(lo).and(m)));
        };
        for (i, atom) in self.program.atoms.iter().enumerate() {
            if atom.kind == Op::Arg {
                if let Some(range) = self.region.args.get(atom.x as usize).and_then(|a| a.range) {
                    record(i, range);
                }
            }
        }
        for &(node, def, fact) in &self.region.live_ins {
            if let (Some(a), Some(range)) = (self.program.atom(def.unwrap_or(node)), fact.range) {
                record(a, range);
            }
        }
    }

    /// (atom, value) such that the node is v when the atom has the value, for the simplest expressions.
    fn peel(&self, mut i: u32, mut v: U256) -> Option<(usize, U256)> {
        loop {
            let n = &self.region.nodes[i as usize];
            let m = U256::mask(n.w as u32);
            let constant = |k: usize| {
                n.args()
                    .get(k)
                    .map(|&b| &self.region.nodes[b as usize])
                    .filter(|b| b.op == Op::Const)
                    .map(|b| self.region.constants[b.x as usize])
            };
            match (n.op, constant(1)) {
                (Op::Const, _) => return None,
                (Op::Livein, _) if self.region.live_ins[n.x as usize].1.is_some() => {
                    i = self.region.live_ins[n.x as usize].1?;
                    continue;
                }
                (Op::Phi, _) if self.region.phis[n.x as usize].affine.is_some() => {
                    let (start, step) = self.region.phis[n.x as usize].affine?;
                    let fixed = |k: u32| {
                        Some(&self.region.nodes[k as usize])
                            .filter(|n| n.op == Op::Const)
                            .map(|n| self.region.constants[n.x as usize])
                    };
                    let (start, step) = (fixed(start)?, fixed(step).filter(|s| !s.is_zero())?);
                    return Some((TURN, v.sub(start).and(m).divide(step).0.and(U256::mask(64))));
                }
                (op, _) if op.arity() == 0 => return self.program.atom(i).map(|a| (a, v.and(m))),
                (Op::Zext | Op::Sext | Op::Trunc | Op::Freeze, _) | (Op::And, Some(_)) => (),
                (Op::Add | Op::Gep, Some(c)) => v = v.sub(c).and(m),
                (Op::Or, Some(c)) => v = v.xor(v.and(c)),
                (Op::Sub, Some(c)) => v = v.add(c).and(m),
                (Op::Xor, Some(c)) => v = v.xor(c),
                (Op::Mul, Some(c)) if !c.is_zero() => v = v.divide(c).0,
                (Op::Shl, Some(c)) if c < U256::from(256u64) => v = v.shr(c.0[0] as u32),
                (Op::Lshr, Some(c)) if c < U256::from(256u64) => v = v.shl(c.0[0] as u32),
                _ => return None,
            }
            i = n.args()[0];
        }
    }

    /// Values that decide a comparison of one atom with a constant, and pairs of atoms that are compared.
    fn find_hints(&mut self) {
        for n in &self.region.nodes {
            if !plain_comparison(n.op) {
                continue;
            }
            let (x, y) = (n.args()[0], n.args()[1]);
            for (p, q) in [(x, y), (y, x)] {
                let c = &self.region.nodes[q as usize];
                if c.op != Op::Const {
                    continue;
                }
                if let Some((a, v)) = self.peel(p, self.region.constants[c.x as usize]) {
                    if self.hints[a].len() < 64 && !self.hints[a].contains(&v) {
                        self.hints[a].push(v);
                    }
                }
            }
            if let (Some((a, _)), Some((b, _))) =
                (self.peel(x, U256::ZERO), self.peel(y, U256::ZERO))
            {
                if a != b && self.twins.len() < 64 {
                    self.twins.push((a, b));
                }
            }
        }
    }

    /// What to change so that node n becomes `truth`. A condition such as x + 3 < y or x == 7 is rarely met by
    /// chance, but easily by solving for x. `choose` picks one way where there are several.
    fn plan(&mut self, n: u32, truth: bool, choose: usize) -> Vec<Repair> {
        // Reaching the same subexpression through another branch adds no new repairs.
        // Polarity and the remaining branch choices are part of the request.
        let mut pending = vec![(n, truth, choose)];
        let mut visited = HashSet::new();
        let mut repairs = vec![];
        while let Some((n, truth, choose)) = pending.pop() {
            if !visited.insert((n, truth, choose)) {
                continue;
            }
            let node = self.region.nodes[n as usize];
            let a = node.args();
            match node.op {
                Op::Not => pending.push((a[0], !truth, choose)),
                Op::And | Op::Or if node.w == 1 => {
                    if (node.op == Op::And) == truth {
                        pending.push((a[1], truth, choose));
                        pending.push((a[0], truth, choose));
                    } else {
                        pending.push((a[1 - choose % 2], truth, choose / 2));
                    }
                }
                op if plain_comparison(op) => {
                    let op = if truth { op } else { negated(op) };
                    let sides: [Vec<u32>; 2] =
                        [0, 1].map(|k| self.program.support(a[k], &mut self.seen));
                    let mut ways = vec![];
                    for side in 0..2 {
                        for &t in sides[side]
                            .iter()
                            .filter(|t| sides[1 - side].binary_search(t).is_err())
                        {
                            let goal = Goal::Compare(if side == 0 { op } else { mirrored(op) });
                            let atom = &self.program.atoms[t as usize];
                            // Where something is stored in memory is the last thing to change.
                            let awkward = (atom.kind == Op::Global) as u8
                                + (atom.w != self.region.nodes[a[side] as usize].w) as u8;
                            ways.push((awkward, goal, a[side], a[1 - side], t as usize));
                        }
                    }
                    ways.sort_by_key(|w| w.0);
                    // The next way only matters where the one before it did not work.
                    let n = ways.len();
                    let some = (0..n.min(3)).map(|k| ways[(choose + k) % n]);
                    let program = self.program;
                    repairs.extend(some.map(|(_, goal, x, y, atom)| Repair {
                        goal,
                        a: x,
                        b: y,
                        atom,
                        steps: program.cone(&[x, y], &[], &mut self.seen),
                    }));
                }
                _ => {
                    let some = self.program.support(n, &mut self.seen);
                    if !some.is_empty() {
                        let steps = self.program.cone(&[n], &[], &mut self.seen);
                        repairs.push(Repair {
                            goal: Goal::Bit(truth),
                            a: n,
                            b: NONE,
                            atom: some[choose % some.len()] as usize,
                            steps,
                        });
                    }
                }
            }
        }
        repairs
    }

    /// The lanes where the comparison comes out as wanted.
    fn met(&self, r: &Repair, planes: &[Plane]) -> u64 {
        match r.goal {
            Goal::Bit(truth) => self.program.bits(planes, r.a) ^ if truth { 0 } else { !0 },
            Goal::Compare(op) => {
                let w = self.region.nodes[r.a as usize].w as u32;
                let (x, y) = (
                    self.program.slot[r.a as usize],
                    self.program.slot[r.b as usize],
                );
                if w <= 64 {
                    let signed = matches!(op, Op::Slt | Op::Sle | Op::Sgt | Op::Sge);
                    let high = if signed { 1 << (w - 1) } else { 0 }; // signed order is unsigned order with the top bit flipped
                    let (x, y) = (&planes[x as usize].0, &planes[y as usize].0);
                    let lanes = |f: fn(&u64, &u64) -> bool| {
                        (0..LANES).fold(0, |out, i| {
                            out | (f(&(x[i] ^ high), &(y[i] ^ high)) as u64) << i
                        })
                    };
                    return match op {
                        Op::Eq => lanes(u64::eq),
                        Op::Ne => lanes(u64::ne),
                        Op::Ult | Op::Slt => lanes(u64::lt),
                        Op::Ule | Op::Sle => lanes(u64::le),
                        Op::Ugt | Op::Sgt => lanes(u64::gt),
                        _ => lanes(u64::ge),
                    };
                }
                (0..LANES).fold(0, |out, i| {
                    let holds = super::eval::wide(
                        op,
                        1,
                        w,
                        w,
                        get(planes, x, w as u16, i),
                        get(planes, y, w as u16, i),
                        U256::ZERO,
                    );
                    out | holds.0[0] << i
                })
            }
        }
    }

    /// Moves atoms so that the comparison comes out as wanted, in the lanes where it does not. Needs the values of
    /// both sides, and leaves them correct.
    fn repair(&self, r: &Repair, planes: &mut [Plane], rng: &mut Rng) {
        let mut left = !self.met(r, planes);
        if left == 0 {
            return;
        }
        let atom = self.program.atoms[r.atom];
        let m = U256::mask(atom.w as u32);
        let w = self.region.nodes[r.a as usize].w;
        let (mut old, mut by) = ([U256::ZERO; LANES], [U256::ZERO; LANES]);
        for i in (0..LANES).filter(|i| left >> i & 1 == 1) {
            old[i] = get(planes, atom.slot, atom.w, i);
            by[i] = match r.goal {
                Goal::Bit(_) => U256::ONE,
                Goal::Compare(op) => {
                    let (x, y) = (
                        self.program.value(planes, r.a, i),
                        self.program.value(planes, r.b, i),
                    );
                    solve(op, y, w as u32, rng).sub(x)
                }
            };
        }
        for minus in [false, true] {
            for i in (0..LANES).filter(|i| left >> i & 1 == 1) {
                put(
                    planes,
                    atom.slot,
                    atom.w,
                    i,
                    if minus {
                        old[i].sub(by[i])
                    } else {
                        old[i].add(by[i])
                    }
                    .and(m),
                );
            }
            self.program.run_some(planes, &r.steps);
            left &= !self.met(r, planes);
            if left == 0 {
                return;
            }
        }
        for i in (0..LANES).filter(|i| left >> i & 1 == 1) {
            put(planes, atom.slot, atom.w, i, old[i]);
        }
        self.program.run_some(planes, &r.steps);
    }

    /// After the atoms were set: repairs what can be repaired, runs everything, and returns the lanes that meet
    /// all conditions.
    fn settle(&self, planes: &mut [Plane], more: &[Repair], rng: &mut Rng) -> u64 {
        let rounds = if self.entry.len() + more.len() > 1 {
            2
        } else {
            1
        };
        for _ in 0..rounds {
            for r in more.iter().chain(&self.entry) {
                self.program.run_some(planes, &r.steps);
                self.repair(r, planes, rng);
            }
        }
        for (n, steps) in &self.counts {
            self.program.run_some(planes, steps);
            let most = saturated(
                planes,
                self.program.slot[*n as usize],
                self.region.nodes[*n as usize].w,
            );
            let turn = &mut planes[self.program.atoms[TURN].slot as usize].0;
            turn.iter_mut()
                .zip(most)
                .for_each(|(k, most)| *k = (*k).min(most));
        }
        self.program.run(planes);
        Check::every(&self.checks, planes)
    }

    /// One block of new inputs. Returns the lanes that count.
    pub fn block(&self, planes: &mut [Plane], round: usize, rng: &mut Rng) -> u64 {
        for lane in 0..LANES {
            for (a, atom) in self.program.atoms.iter().enumerate() {
                let v = self.value(a, round, lane, rng);
                put(planes, atom.slot, atom.w, lane, v);
            }
            if round > 0 || lane >= 16 {
                self.relate(planes, lane, rng);
            }
        }
        self.settle(planes, &[], rng)
    }

    /// Values of different atoms that have something to do with each other.
    fn relate(&self, planes: &mut [Plane], lane: usize, rng: &mut Rng) {
        let atoms = &self.program.atoms;
        for &(a, b) in &self.twins {
            if rng.chance(30) {
                let v = get(planes, atoms[a].slot, atoms[a].w, lane);
                put(
                    planes,
                    atoms[b].slot,
                    atoms[b].w,
                    lane,
                    v.and(U256::mask(atoms[b].w as u32)),
                );
            }
        }
        if atoms.len() > 2 && rng.chance(30) {
            // Two words that are equal, or carries that run all the way through.
            let mut pick = || &atoms[1 + rng.below(atoms.len() as u64 - 1) as usize];
            let (a, b) = (pick(), pick());
            if a.volatile() && b.volatile() && a.w >= 8 && b.w >= 8 {
                let v = get(planes, a.slot, a.w, lane).xor(if rng.chance(50) {
                    U256::mask(256)
                } else {
                    U256::ZERO
                });
                put(planes, b.slot, b.w, lane, v.and(U256::mask(b.w as u32)));
            }
        }
    }

    fn value(&self, a: usize, round: usize, lane: usize, rng: &mut Rng) -> U256 {
        let (atom, m) = (
            &self.program.atoms[a],
            U256::mask(self.program.atoms[a].w as u32),
        );
        if a == TURN {
            return U256::from(match rng.below(8) {
                0 => rng.below(1000),
                1 => rng.next() >> rng.below(64),
                _ => lane as u64 % 7,
            });
        }
        if let Some((lo, size)) = self.facts[a] {
            let by = match lane {
                0 => U256::ZERO,
                1 => size.sub(U256::ONE),
                _ if size.is_zero() => rng.wide(),
                _ if size.bits() <= 64 => U256::from(rng.below(size.0[0])),
                _ => rng.wide().divide(size).1,
            };
            return lo.add(by).and(m);
        }
        if round == 0 && lane < 12 {
            return interesting(rng, atom.w as u32, lane); // one pattern everywhere
        }
        if round == 0 && lane < 16 {
            return tags(1 + (a * 8 + lane) as u64 * 7).and(m); // every byte of every atom is another
        }
        if !self.hints[a].is_empty() && rng.chance(50) {
            let v = self.hints[a][rng.below(self.hints[a].len() as u64) as usize];
            return v
                .add(
                    [
                        U256::ZERO,
                        U256::ZERO,
                        U256::ZERO,
                        U256::ONE,
                        U256::mask(256),
                    ][rng.below(5) as usize],
                )
                .and(m);
        }
        let outside = matches!(
            atom.kind,
            Op::Arg | Op::Livein | Op::Opaque | Op::Oload | Op::Phi
        );
        if atom.kind == Op::Global
            || atom.w == 64 && outside && rng.chance([20, 50, 35, 50][round % 4])
        {
            return U256::from((1 + rng.below((1 << 30) - 1)) << 16).and(m); // looks like an address
        }
        if atom.w >= 32 && (outside && round % 2 == 1 || rng.chance([5, 30, 15, 50][round % 4])) {
            return U256::from(rng.below([40, 40, 300, 5][round % 4])); // looks like a length
        }
        let j = if rng.chance(25) {
            rng.below(12) as usize
        } else {
            12
        };
        interesting(rng, atom.w as u32, j)
    }

    /// Room for rows of this program.
    pub fn rows(&self) -> Rows {
        Rows {
            planes: vec![ZERO; self.columns],
            count: 0,
        }
    }

    /// Appends these lanes, as long as there is room.
    pub fn keep(&self, rows: &mut Rows, planes: &[Plane], mut lanes: u64) {
        while lanes != 0 && rows.count < LANES {
            let from = lanes.trailing_zeros() as usize;
            lanes &= lanes - 1;
            for (a, atom) in self.program.atoms.iter().enumerate() {
                put(
                    &mut rows.planes,
                    self.column[a] as u32,
                    atom.w,
                    rows.count,
                    get(planes, atom.slot, atom.w, from),
                );
            }
            rows.count += 1;
        }
    }

    /// The value of one atom in one row.
    pub fn read(&self, rows: &Rows, atom: usize, row: usize) -> U256 {
        get(
            &rows.planes,
            self.column[atom] as u32,
            self.program.atoms[atom].w,
            row,
        )
    }

    /// Fills the atoms with rows, `which(lane)` being the row for each lane.
    pub fn load(&self, rows: &Rows, planes: &mut [Plane], which: impl Fn(usize) -> usize) {
        for (a, atom) in self.program.atoms.iter().enumerate() {
            for k in 0..limbs(atom.w) {
                let column = &rows.planes[self.column[a] + k].0;
                planes[atom.slot as usize + k] =
                    Plane(std::array::from_fn(|lane| column[which(lane)]));
            }
        }
    }

    /// The same with every lane a given atom of one byte takes the values from `first` on.
    pub fn sweep(&self, atom: usize, planes: &mut [Plane], first: u64) {
        let atom = &self.program.atoms[atom];
        planes[atom.slot as usize] = Plane(std::array::from_fn(|lane| {
            (first + lane as u64) & low_mask(atom.w as u32)
        }));
    }

    /// Tries to make node n come out as `truth`, from good rows, in a way that `choose` picks. Returns the lanes
    /// that meet all conditions.
    pub fn aim(
        &mut self,
        rows: &Rows,
        planes: &mut [Plane],
        n: u32,
        truth: bool,
        choose: usize,
        rng: &mut Rng,
    ) -> Option<u64> {
        let plan = self.plan(n, truth, choose);
        if plan.is_empty() || rows.count == 0 {
            return None;
        }
        self.load(rows, planes, |lane| lane % rows.count);
        Some(self.settle(planes, &plan, rng))
    }
}

/// A value x with x op y.
fn solve(op: Op, y: U256, w: u32, rng: &mut Rng) -> U256 {
    let (m, one) = (U256::mask(w), U256::ONE);
    let small = [
        U256::ZERO,
        one,
        U256::from(2u64),
        U256::from(rng.below(40)),
        rng.wide().and(m),
    ][rng.below(5) as usize];
    let signed = matches!(op, Op::Slt | Op::Sle | Op::Sgt | Op::Sge);
    let high = if signed { U256::bit(w - 1) } else { U256::ZERO }; // signed order is unsigned order with the top bit flipped
    let u = y.xor(high);
    let (lo, hi) = match op {
        Op::Eq => return y,
        Op::Ne => return y.add(one).add(small).and(m),
        Op::Ult | Op::Slt if u.is_zero() => return y,
        Op::Ult | Op::Slt => (U256::ZERO, u.sub(one)),
        Op::Ule | Op::Sle => (U256::ZERO, u),
        Op::Ugt | Op::Sgt if u == m => return y,
        Op::Ugt | Op::Sgt => (u.add(one), m),
        _ => (u, m),
    };
    let size = hi.sub(lo).add(one);
    let by = if size.is_zero() {
        small
    } else {
        small.divide(size).1
    };
    // From either end: lengths are near the bottom, but `n - 1` is as telling as 0.
    if rng.chance(70) {
        lo.add(by)
    } else {
        hi.sub(by)
    }
    .xor(high)
}

#[cfg(test)]
mod tests {
    use super::super::contract::tests::{function, region};
    use super::*;

    #[test]
    fn solving() {
        let mut rng = Rng(3);
        for op in [
            Op::Eq,
            Op::Ne,
            Op::Ult,
            Op::Ule,
            Op::Ugt,
            Op::Uge,
            Op::Slt,
            Op::Sle,
            Op::Sgt,
            Op::Sge,
        ] {
            for y in 0..256u64 {
                for _ in 0..4 {
                    let x = solve(op, y.into(), 8, &mut rng);
                    assert!(x <= U256::mask(8));
                    let possible = (0..256u64).any(|x| {
                        super::super::eval::wide(op, 1, 8, 8, x.into(), y.into(), U256::ZERO)
                            == U256::ONE
                    });
                    let holds =
                        super::super::eval::wide(op, 1, 8, 8, x, y.into(), U256::ZERO) == U256::ONE;
                    assert!(
                        holds || !possible && op != Op::Ne || op == Op::Ne && x == y.into(),
                        "{op:?} {x:x} {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn rare_conditions_are_met() {
        // x + 3 < y, x == 12345 * z, and an argument from 100 to 105
        let nodes = r#"{"op":"arg","w":64,"x":0},{"op":"arg","w":64,"x":1},{"op":"const","w":64,"v":"3"},{"op":"add","w":64,"a":[1,3]},{"op":"ult","w":1,"a":[4,2]},
            {"op":"arg","w":32,"x":2},{"op":"const","w":32,"v":"12345"},{"op":"mul","w":32,"a":[6,7]},{"op":"arg","w":32,"x":3},{"op":"eq","w":1,"a":[8,9]},
            {"op":"and","w":1,"a":[5,10]},{"op":"arg","w":8,"x":4}"#;
        let text = function(nodes, r#"{},{},{},{},{"range":["100","106"]}"#)
            .replace(r#""entry_conditions":[]"#, r#""entry_conditions":[11]"#);
        let r = region(&text).unwrap();
        let p = Program::new(&r).unwrap();
        let mut planes = vec![];
        p.prepare(&mut planes);
        let (i, mut rng) = (Inputs::new(&r, &p), Rng(9));
        let mut rows = i.rows();
        for round in 0..4 {
            let good = i.block(&mut planes, round, &mut rng);
            i.keep(&mut rows, &planes, good);
        }
        assert_eq!(rows.count, LANES);
        for row in 0..LANES {
            let of = |x: u32| {
                i.read(
                    &rows,
                    p.atoms
                        .iter()
                        .position(|a| a.kind == Op::Arg && a.x == x)
                        .unwrap(),
                    row,
                )
                .0[0]
            };
            assert!(
                of(0).wrapping_add(3) < of(1)
                    && (of(2) as u32).wrapping_mul(12345) == of(3) as u32
                    && (100..106).contains(&of(4))
            );
        }
        i.load(&rows, &mut planes, |lane| lane);
        p.run(&mut planes);
        assert_eq!(Check::every(&i.checks, &planes), !0);
    }

    #[test]
    fn diamond_repairs_are_unique_and_preserve_polarity() {
        use std::fmt::Write;
        let mut nodes = String::from(r#"{"op":"arg","w":1,"x":0}"#);
        for i in 1..=40 {
            write!(nodes, r#",{{"op":"and","w":1,"a":[{i},{i}]}}"#).unwrap();
        }
        nodes.push_str(r#",{"op":"not","w":1,"a":[41]},{"op":"and","w":1,"a":[41,42]}"#);
        let r = region(&function(&nodes, "{}")).unwrap();
        let p = Program::new(&r).unwrap();
        let mut inputs = Inputs::new(&r, &p);
        let plan = inputs.plan(43, true, 0);
        assert_eq!(plan.len(), 2);
        assert!(matches!(plan[0].goal, Goal::Bit(true)));
        assert!(matches!(plan[1].goal, Goal::Bit(false)));
        assert_eq!(inputs.plan(41, true, 0).len(), 1);
    }

    #[test]
    fn narrow_global_never_exceeds_its_width() {
        let text = function(
            r#"{"op":"global","w":24,"x":0},{"op":"ctlz","w":24,"a":[1]}"#,
            "",
        )
        .replace(r#""globals":[]"#, r#""globals":[{"bytes":null}]"#);
        let r = region(&text).unwrap();
        let p = Program::new(&r).unwrap();
        let mut planes = vec![];
        p.prepare(&mut planes);
        let inputs = Inputs::new(&r, &p);
        inputs.block(&mut planes, 1, &mut Rng(7));
        for lane in 0..LANES {
            assert!(p.value(&planes, 1, lane).bits() <= 24);
            assert!(p.value(&planes, 2, lane) <= U256::from(24u64));
        }
    }
}
