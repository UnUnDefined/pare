//! Runs an expression graph on 64 inputs at a time. A region becomes a flat list of steps over planes of 64
//! machine words, one plane per 64 bits of a value, so that every operator is one tight loop and a run
//! allocates nothing. The meaning of every operator is that of `fingerprint._expression` in Python.
use super::contract::{flag, Kind, Node, Op, Region};
use super::wide::U256;
use std::collections::HashMap;

pub const LANES: usize = 64;
pub const NONE: u32 = u32::MAX;

#[repr(align(64))]
#[derive(Clone, Copy)]
pub struct Plane(pub [u64; LANES]);

pub const ZERO: Plane = Plane([0; LANES]);

/// One bit per lane, taken from the lowest bit of each word.
pub fn bits(p: &Plane) -> u64 {
    collect(|i| p.0[i] & 1 == 1)
}

/// Can this processor work on 256 bits at once?
#[cfg(target_arch = "x86_64")]
fn fast() -> bool {
    use std::arch::is_x86_feature_detected as has;
    has!("avx2") && has!("bmi1") && has!("bmi2") && has!("lzcnt") && has!("popcnt")
}

#[inline(always)]
fn collect(f: impl Fn(usize) -> bool) -> u64 {
    (0..LANES).fold(0, |r, i| r | (f(i) as u64) << i)
}

pub fn low_mask(w: u32) -> u64 {
    if w >= 64 {
        !0
    } else {
        (1 << w) - 1
    }
}

pub fn limbs(w: u16) -> usize {
    (w as usize).div_ceil(64)
}

pub fn get(planes: &[Plane], slot: u32, w: u16, lane: usize) -> U256 {
    let mut r = [0; 4];
    for (k, x) in r.iter_mut().enumerate().take(limbs(w)) {
        *x = planes[slot as usize + k].0[lane];
    }
    U256(r)
}

pub fn put(planes: &mut [Plane], slot: u32, w: u16, lane: usize, v: U256) {
    for k in 0..limbs(w) {
        planes[slot as usize + k].0[lane] = v.0[k];
    }
}

#[derive(Clone, Copy, Debug)]
enum Code {
    Op(Op),
    Copy,
    /// start + step * turn
    Affine,
    /// (table, bytes)
    Table(u32, u32),
}

#[derive(Clone, Copy, Debug)]
struct Step {
    code: Code,
    /// Widths of the result and of the first two operands.
    w: u16,
    n: u16,
    m: u16,
    out: u32,
    a: u32,
    b: u32,
    c: u32,
}

/// A value that comes from outside: an argument, a carried value, something read from memory. The turn
/// number has the kind `Iter`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Atom {
    pub kind: Op,
    pub x: u32,
    pub w: u16,
    pub slot: u32,
}

impl Atom {
    /// New in every turn.
    pub fn volatile(&self) -> bool {
        matches!(
            self.kind,
            Op::Load | Op::MemResult | Op::CallExit | Op::CallOut | Op::Undef | Op::Float
        )
    }
}

pub const TURN: usize = 0; // the first atom, in every program

pub struct Program<'r> {
    region: &'r Region,
    steps: Vec<Step>,
    pub atoms: Vec<Atom>,
    /// First plane of each node.
    pub slot: Vec<u32>,
    /// The step that computes a node, NONE for atoms and constants.
    step_of: Vec<u32>,
    atom_of: Vec<u32>,
    constants: Vec<(u32, u16, U256)>,
    planes: u32,
}

/// The nodes a value is computed from, NONE-padded, whatever kind of node it is.
fn under(r: &Region, i: u32) -> [u32; 3] {
    let n = &r.nodes[i as usize];
    let mut out = [NONE; 3];
    out[..n.args().len()].copy_from_slice(n.args());
    match n.op {
        Op::Livein => out[0] = r.live_ins[n.x as usize].1.unwrap_or(NONE),
        Op::Phi => {
            if let Some((start, step)) = r.phis[n.x as usize].affine {
                (out[0], out[1]) = (start, step);
            }
        }
        Op::Load => out[0] = r.table_of(n).map_or(NONE, |t| t.0),
        _ => (),
    }
    out
}

impl<'r> Program<'r> {
    pub fn new(region: &'r Region) -> Result<Program<'r>, String> {
        let count = region.nodes.len();
        let mut p = Program {
            region,
            steps: Vec::with_capacity(count),
            atoms: vec![Atom {
                kind: Op::Iter,
                x: 0,
                w: 64,
                slot: 0,
            }],
            slot: vec![NONE; count],
            step_of: vec![NONE; count],
            atom_of: vec![NONE; count],
            constants: vec![],
            planes: 1,
        };
        let mut atoms = HashMap::from([((Op::Iter, 0, 64), TURN)]);
        let (mut stack, mut open) = (vec![], vec![false; count]);
        for root in 0..count as u32 {
            stack.push(root);
            while let Some(&i) = stack.last() {
                if p.slot[i as usize] != NONE {
                    stack.pop();
                    continue;
                }
                let below = under(region, i);
                let todo = below
                    .iter()
                    .filter(|&&k| k != NONE && p.slot[k as usize] == NONE);
                let before = stack.len();
                stack.extend(todo);
                if stack.len() == before {
                    stack.pop();
                    p.emit(i, below, &mut atoms);
                } else if std::mem::replace(&mut open[i as usize], true) {
                    return Err(format!("node {i} depends on itself"));
                }
            }
        }
        Ok(p)
    }

    fn room(&mut self, w: u16) -> u32 {
        self.planes += limbs(w) as u32;
        self.planes - limbs(w) as u32
    }

    fn emit(&mut self, i: u32, below: [u32; 3], atoms: &mut HashMap<(Op, u32, u16), usize>) {
        let n = self.region.nodes[i as usize];
        if n.op == Op::Const {
            let slot = self.room(n.w);
            self.constants
                .push((slot, n.w, self.region.constants[n.x as usize]));
            self.slot[i as usize] = slot;
            return;
        }
        let at = |k: usize| {
            if below[k] == NONE {
                (NONE, 0)
            } else {
                (
                    self.slot[below[k] as usize],
                    self.region.nodes[below[k] as usize].w,
                )
            }
        };
        let ((a, na), (b, nb), (c, _)) = (at(0), at(1), at(2));
        let code = match (n.op, self.region.table_of(&n)) {
            (Op::Livein, _) if a != NONE => Code::Copy,
            (Op::Phi, _) if a != NONE => Code::Affine,
            (Op::Load, Some((_, bytes, table))) => Code::Table(table, bytes),
            // Any overlap is poison, so the sum is as good a value, and the one the checker takes.
            (Op::Or, _) if n.flags & flag::DISJOINT != 0 => Code::Op(Op::Add),
            (op, _) if op.arity() > 0 => Code::Op(op),
            (op, _) => {
                let x = if op == Op::Iter { 0 } else { n.x };
                let key = (op, x, if op == Op::Iter { 64 } else { n.w });
                let Some(&k) = atoms.get(&key) else {
                    atoms.insert(key, self.atoms.len());
                    let slot = self.room(n.w);
                    self.atom_of[i as usize] = self.atoms.len() as u32;
                    self.atoms.push(Atom {
                        kind: op,
                        x,
                        w: n.w,
                        slot,
                    });
                    self.slot[i as usize] = slot;
                    return;
                };
                // A second node for the same atom gets planes of its own.
                self.atom_of[i as usize] = k as u32;
                let (from, w) = (self.atoms[k].slot, self.atoms[k].w);
                return self.push(
                    i,
                    Step {
                        code: Code::Copy,
                        w: n.w,
                        n: w,
                        m: 0,
                        out: 0,
                        a: from,
                        b: NONE,
                        c: NONE,
                    },
                );
            }
        };
        self.push(
            i,
            Step {
                code,
                w: n.w,
                n: na,
                m: nb,
                out: 0,
                a,
                b,
                c,
            },
        );
    }

    fn push(&mut self, i: u32, mut s: Step) {
        s.out = self.room(s.w);
        self.slot[i as usize] = s.out;
        self.step_of[i as usize] = self.steps.len() as u32;
        self.steps.push(s);
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Makes `planes` large enough and writes the constants.
    pub fn prepare(&self, planes: &mut Vec<Plane>) {
        planes.clear();
        planes.resize(self.planes as usize, ZERO);
        for &(slot, w, v) in &self.constants {
            for k in 0..limbs(w) {
                planes[slot as usize + k] = Plane([v.0[k]; LANES]);
            }
        }
    }

    pub fn run(&self, planes: &mut [Plane]) {
        self.go(planes, None);
    }

    pub fn run_some(&self, planes: &mut [Plane], steps: &[u32]) {
        self.go(planes, Some(steps));
    }

    fn go(&self, planes: &mut [Plane], some: Option<&[u32]>) {
        #[cfg(target_arch = "x86_64")]
        if fast() {
            // SAFETY: the processor has these instructions.
            return unsafe { self.go_avx2(planes, some) };
        }
        self.go_plain(planes, some);
    }

    /// The same code, compiled for registers of 256 bits.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    fn go_avx2(&self, planes: &mut [Plane], some: Option<&[u32]>) {
        self.go_plain(planes, some);
    }

    #[inline(always)]
    fn go_plain(&self, planes: &mut [Plane], some: Option<&[u32]>) {
        for i in 0..some.map_or(self.steps.len(), <[u32]>::len) {
            self.step(&self.steps[some.map_or(i, |s| s[i] as usize)], planes);
        }
    }

    /// The steps that compute these nodes from the atoms, in order. Nodes in `given` count as atoms.
    pub fn cone(&self, roots: &[u32], given: &[u32], seen: &mut Marks) -> Vec<u32> {
        let (mut out, mut stack) = (vec![], roots.to_vec());
        seen.reset(self.slot.len());
        given.iter().for_each(|&g| _ = seen.first(g));
        while let Some(i) = stack.pop() {
            if seen.first(i) {
                if self.step_of[i as usize] != NONE {
                    out.push(self.step_of[i as usize]);
                }
                stack.extend(under(self.region, i).iter().filter(|&&k| k != NONE));
            }
        }
        out.sort_unstable();
        out
    }

    /// Atoms below a node.
    pub fn support(&self, root: u32, seen: &mut Marks) -> Vec<u32> {
        let (mut out, mut stack) = (vec![], vec![root]);
        seen.reset(self.slot.len());
        while let Some(i) = stack.pop() {
            if seen.first(i) {
                let affine =
                    self.region.nodes[i as usize].op == Op::Phi && self.atom_of[i as usize] == NONE;
                out.extend(affine.then_some(TURN as u32));
                out.extend(Some(self.atom_of[i as usize]).filter(|&a| a != NONE));
                stack.extend(under(self.region, i).iter().filter(|&&k| k != NONE));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The steps whose results change with these planes.
    pub fn after(&self, slots: &[(u32, u16)]) -> Vec<u32> {
        let mut dirty = vec![false; self.planes as usize];
        slots
            .iter()
            .for_each(|&(s, w)| dirty[s as usize..][..limbs(w)].fill(true));
        let mut out = vec![];
        for (i, s) in self.steps.iter().enumerate() {
            let turn = matches!(s.code, Code::Affine) && dirty[self.atoms[TURN].slot as usize];
            if turn
                || [s.a, s.b, s.c]
                    .iter()
                    .any(|&a| a != NONE && dirty[a as usize])
            {
                dirty[s.out as usize..][..limbs(s.w)].fill(true);
                out.push(i as u32);
            }
        }
        out
    }

    /// The planes a step writes, to put them back later.
    pub fn output(&self, step: u32) -> std::ops::Range<usize> {
        let s = &self.steps[step as usize];
        s.out as usize..s.out as usize + limbs(s.w)
    }

    /// The step that computes a node. None for an atom or a constant.
    pub fn step_of(&self, node: u32) -> Option<u32> {
        Some(self.step_of[node as usize]).filter(|&s| s != NONE)
    }

    /// The atom a node stands for.
    pub fn atom(&self, node: u32) -> Option<usize> {
        Some(self.atom_of[node as usize])
            .filter(|&a| a != NONE)
            .map(|a| a as usize)
    }

    pub fn value(&self, planes: &[Plane], node: u32, lane: usize) -> U256 {
        get(
            planes,
            self.slot[node as usize],
            self.region.nodes[node as usize].w,
            lane,
        )
    }

    pub fn bits(&self, planes: &[Plane], node: u32) -> u64 {
        bits(&planes[self.slot[node as usize] as usize])
    }

    #[inline(always)]
    fn step(&self, s: &Step, planes: &mut [Plane]) {
        let (before, rest) = planes.split_at_mut(s.out as usize);
        if s.w.max(s.n).max(s.m) > 64 {
            return self.wide_step(s, before, rest);
        }
        let out = &mut rest[0].0;
        let plane = |i: u32| {
            if i == NONE {
                &ZERO.0
            } else {
                &before[i as usize].0
            }
        };
        let (x, y, z) = (plane(s.a), plane(s.b), plane(s.c));
        match s.code {
            Code::Copy => *out = x.map(|v| v & low_mask(s.w as u32)),
            Code::Affine => lanes(out, x, y, &before[0].0, |a, b, k| {
                a.wrapping_add(b.wrapping_mul(k)) & low_mask(s.w as u32)
            }),
            Code::Table(table, bytes) => {
                let data = self.table(table);
                lanes(out, x, y, z, |at, _, _| lookup(data, bytes, at).0[0]);
            }
            Code::Op(op) => narrow(op, s, out, x, y, z),
        }
    }

    fn table(&self, i: u32) -> &[u8] {
        self.region.tables[i as usize].as_deref().unwrap_or(&[])
    }

    fn wide_step(&self, s: &Step, before: &[Plane], rest: &mut [Plane]) {
        if let Code::Op(op) = s.code {
            if by_limb(op, s, before, rest) {
                return;
            }
        }
        let read = |slot: u32, w: u16, i: usize| {
            if slot == NONE {
                U256::ZERO
            } else {
                get(before, slot, w, i)
            }
        };
        // The third operand is as wide as the result.
        for i in 0..LANES {
            let (x, y, z) = (read(s.a, s.n, i), read(s.b, s.m, i), read(s.c, s.w, i));
            let v = match s.code {
                Code::Copy => x.and(U256::mask(s.w as u32)),
                Code::Affine => x
                    .add(y.mul(U256::from(before[0].0[i])))
                    .and(U256::mask(s.w as u32)),
                Code::Table(table, bytes) => {
                    if x.bits() > 64 {
                        U256::ZERO
                    } else {
                        lookup(self.table(table), bytes, x.0[0])
                    }
                }
                Code::Op(op) => wide(op, s.w as u32, s.n as u32, s.m as u32, x, y, z),
            };
            put(rest, 0, s.w, i, v);
        }
    }
}

/// Values of any width, with the largest word for all that do not fit one.
pub fn saturated(planes: &[Plane], slot: u32, w: u16) -> [u64; LANES] {
    let high = &planes[slot as usize..][1..limbs(w)];
    std::array::from_fn(|i| {
        if high.iter().any(|p| p.0[i] != 0) {
            u64::MAX
        } else {
            planes[slot as usize].0[i]
        }
    })
}

/// Nodes seen so far, cleared in no time.
#[derive(Default)]
pub struct Marks {
    round: u32,
    at: Vec<u32>,
}

impl Marks {
    pub fn reset(&mut self, n: usize) {
        self.round = self.round.wrapping_add(1);
        if self.at.len() < n || self.round == 0 {
            self.at = vec![0; n.max(self.at.len())];
            self.round = 1;
        }
    }

    pub fn first(&mut self, i: u32) -> bool {
        std::mem::replace(&mut self.at[i as usize], self.round) != self.round
    }
}

/// An entry of a constant table, 0 outside of it (`verify.table_value`).
fn lookup(data: &[u8], bytes: u32, at: u64) -> U256 {
    let mut r = [0u8; 32];
    let found = usize::try_from(at)
        .ok()
        .and_then(|at| data.get(at..at.checked_add(bytes as usize)?));
    if let Some(some) = found {
        r[..some.len()].copy_from_slice(some);
    }
    let word = |k: usize| u64::from_le_bytes(std::array::from_fn(|j| r[8 * k + j]));
    U256(std::array::from_fn(word))
}

type Lanes = [u64; LANES];

#[inline(always)]
fn lanes(out: &mut Lanes, x: &Lanes, y: &Lanes, z: &Lanes, f: impl Fn(u64, u64, u64) -> u64) {
    for i in 0..LANES {
        out[i] = f(x[i], y[i], z[i]);
    }
}

const fn crc32c_table() -> [u32; 256] {
    let (mut t, mut i) = ([0; 256], 0);
    while i < 256 {
        let (mut c, mut k) = (i as u32, 0);
        while k < 8 {
            c = c >> 1 ^ if c & 1 == 1 { 0x82f6_3b78 } else { 0 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

static CRC32C: [u32; 256] = crc32c_table();

/// The x86 instruction: reflected, no inversion before or after. `n` bits of data.
pub fn crc32c(crc: u64, data: u64, n: u32) -> u64 {
    (0..n).step_by(8).fold(crc as u32, |c, lo| {
        CRC32C[(c as u8 ^ (data >> lo) as u8) as usize] ^ c >> 8
    }) as u64
}

/// The operators that make up nearly all wide code: words that are put together and taken apart again. Returns
/// false if this is another one.
fn by_limb(op: Op, s: &Step, before: &[Plane], rest: &mut [Plane]) -> bool {
    let n = limbs(s.w);
    let limb = |slot: u32, w: u16, k: usize| {
        if k < limbs(w) {
            &before[slot as usize + k].0
        } else {
            &ZERO.0
        }
    };
    let (x, y) = (|k: usize| limb(s.a, s.n, k), |k: usize| limb(s.b, s.m, k));
    match op {
        Op::Or | Op::And | Op::Xor => {
            for (k, out) in rest[..n].iter_mut().enumerate() {
                match op {
                    Op::Or => lanes(&mut out.0, x(k), y(k), &ZERO.0, |a, b, _| a | b),
                    Op::And => lanes(&mut out.0, x(k), y(k), &ZERO.0, |a, b, _| a & b),
                    _ => lanes(&mut out.0, x(k), y(k), &ZERO.0, |a, b, _| a ^ b),
                }
            }
        }
        Op::Add => {
            let mut carry = [0u64; LANES];
            for (k, out) in rest[..n].iter_mut().enumerate() {
                let (x, y) = (x(k), y(k));
                for i in 0..LANES {
                    let (sum, over) = x[i].overflowing_add(y[i]);
                    let (sum, again) = sum.overflowing_add(carry[i]);
                    (out.0[i], carry[i]) = (sum, (over | again) as u64);
                }
            }
        }
        Op::Zext | Op::Trunc | Op::Freeze => rest[..n]
            .iter_mut()
            .enumerate()
            .for_each(|(k, out)| out.0 = *x(k)),
        Op::Shl | Op::Lshr => {
            // Only by the same amount everywhere, which is how it always is with a constant.
            let by = y(0)[0];
            if y(0).iter().any(|&b| b != by)
                || (1..limbs(s.m)).any(|k| y(k).iter().any(|&b| b != 0))
            {
                return false;
            }
            if by >= s.w as u64 {
                rest[..n].fill(ZERO);
                return true;
            }
            let (whole, part) = (by as usize / 64, by as u32 % 64);
            for (k, out) in rest[..n].iter_mut().enumerate() {
                if op == Op::Shl {
                    let from = |k: usize, d: usize| if k >= d { x(k - d) } else { &ZERO.0 };
                    lanes(
                        &mut out.0,
                        from(k, whole),
                        from(k, whole + 1),
                        &ZERO.0,
                        |a, b, _| a << part | b >> 1 >> (63 - part),
                    );
                } else {
                    lanes(
                        &mut out.0,
                        x(k + whole),
                        x(k + whole + 1),
                        &ZERO.0,
                        |a, b, _| a >> part | b << 1 << (63 - part),
                    );
                }
            }
        }
        _ => return false,
    }
    let top = low_mask((s.w as u32 - 1) % 64 + 1);
    rest[n - 1].0.iter_mut().for_each(|v| *v &= top);
    true
}

/// Everything in at most 64 bits.
#[inline(always)]
fn narrow(op: Op, s: &Step, out: &mut Lanes, x: &Lanes, y: &Lanes, z: &Lanes) {
    let (w, n) = (s.w as u32, s.n as u32);
    let (m, high) = (low_mask(w), 1u64 << (n - 1)); // the top bit of the first operand
    let extend = move |v: u64| (v ^ high).wrapping_sub(high) as i64;
    macro_rules! each {
        (|$a:ident| $e:expr) => {
            lanes(out, x, y, z, |$a, _, _| $e)
        };
        (|$a:ident, $b:ident| $e:expr) => {
            lanes(out, x, y, z, |$a, $b, _| $e)
        };
        (|$a:ident, $b:ident, $c:ident| $e:expr) => {
            lanes(out, x, y, z, |$a, $b, $c| $e)
        };
    }
    match op {
        Op::Add | Op::Gep => each!(|a, b| a.wrapping_add(b) & m),
        Op::Sub => each!(|a, b| a.wrapping_sub(b) & m),
        Op::Mul => each!(|a, b| a.wrapping_mul(b) & m),
        Op::And => each!(|a, b| a & b),
        Op::Or => each!(|a, b| a | b),
        Op::Xor => each!(|a, b| a ^ b),
        Op::Not => each!(|a| a ^ m),
        Op::Freeze | Op::Zext => each!(|a| a),
        Op::Trunc => each!(|a| a & m),
        Op::Sext => each!(|a| extend(a) as u64 & m),
        Op::Ite => each!(|c, a, b| if c & 1 == 1 { a } else { b }),
        Op::Eq => each!(|a, b| (a == b) as u64),
        Op::Ne => each!(|a, b| (a != b) as u64),
        Op::Ult => each!(|a, b| (a < b) as u64),
        Op::Ule => each!(|a, b| (a <= b) as u64),
        Op::Ugt => each!(|a, b| (a > b) as u64),
        Op::Uge => each!(|a, b| (a >= b) as u64),
        Op::Slt => each!(|a, b| (a ^ high < b ^ high) as u64),
        Op::Sle => each!(|a, b| (a ^ high <= b ^ high) as u64),
        Op::Sgt => each!(|a, b| (a ^ high > b ^ high) as u64),
        Op::Sge => each!(|a, b| (a ^ high >= b ^ high) as u64),
        Op::Umin => each!(|a, b| a.min(b)),
        Op::Umax => each!(|a, b| a.max(b)),
        Op::Smin => each!(|a, b| if a ^ high < b ^ high { a } else { b }),
        Op::Smax => each!(|a, b| if a ^ high > b ^ high { a } else { b }),
        Op::Shl => each!(|a, b| if b < w as u64 { a << (b & 63) & m } else { 0 }),
        Op::Lshr => each!(|a, b| if b < w as u64 { a >> (b & 63) } else { 0 }),
        Op::Ashr => each!(|a, b| (extend(a) >> b.min(w as u64 - 1)) as u64 & m),
        Op::Udiv => each!(|a, b| a.checked_div(b).unwrap_or(m)),
        Op::Urem => each!(|a, b| a.checked_rem(b).unwrap_or(a)),
        Op::Sdiv => each!(|a, b| match extend(b) {
            0 =>
                if a & high != 0 {
                    1
                } else {
                    m
                },
            d => extend(a).wrapping_div(d) as u64 & m,
        }),
        Op::Srem => each!(|a, b| match extend(b) {
            0 => a,
            d => extend(a).wrapping_rem(d) as u64 & m,
        }),
        Op::Abs => each!(|a| if a & high != 0 {
            a.wrapping_neg() & m
        } else {
            a
        }),
        Op::Ctpop => each!(|a| a.count_ones() as u64 & m),
        Op::Ctlz => each!(|a| (a.leading_zeros() - (64 - n)) as u64 & m),
        Op::Cttz => each!(|a| a.trailing_zeros().min(n) as u64 & m),
        Op::Bswap => each!(|a| a.swap_bytes() >> (64 - n)),
        Op::Bitreverse => each!(|a| a.reverse_bits() >> (64 - n)),
        Op::Fshl => each!(|a, b, k| match (k % w as u64) as u32 {
            0 => a,
            k => (a << k | b >> (w - k)) & m,
        }),
        Op::Fshr => each!(|a, b, k| match (k % w as u64) as u32 {
            0 => b,
            k => (b >> k | a << (w - k)) & m,
        }),
        Op::UaddOv => each!(|a, b| (a.wrapping_add(b) & low_mask(n) < a) as u64),
        Op::UsubOv => each!(|a, b| (a < b) as u64),
        Op::UmulOv => each!(|a, b| (a as u128 * b as u128 > low_mask(n) as u128) as u64),
        Op::SaddOv => each!(|a, b| add_overflows(a, b, a.wrapping_add(b), high) as u64),
        Op::SsubOv => each!(|a, b| sub_overflows(a, b, a.wrapping_sub(b), high) as u64),
        Op::SmulOv => each!(|a, b| mul_overflows(extend(a), extend(b), high) as u64),
        Op::UaddSat => each!(|a, b| if a.wrapping_add(b) & m < a {
            m
        } else {
            a.wrapping_add(b) & m
        }),
        Op::UsubSat => each!(|a, b| a.saturating_sub(b)),
        Op::SaddSat => each!(|a, b| if add_overflows(a, b, a.wrapping_add(b), high) {
            limit(a, high)
        } else {
            a.wrapping_add(b) & m
        }),
        Op::SsubSat => each!(|a, b| if sub_overflows(a, b, a.wrapping_sub(b), high) {
            limit(a, high)
        } else {
            a.wrapping_sub(b) & m
        }),
        Op::UshlSat => each!(|a, b| {
            let r = if b < w as u64 { a << (b & 63) & m } else { 0 };
            if b < w as u64 && r >> (b & 63) == a || b >= w as u64 && a == 0 {
                r
            } else {
                m
            }
        }),
        Op::SshlSat => each!(|a, b| {
            let r = if b < w as u64 { a << (b & 63) & m } else { 0 };
            if extend(r) >> b.min(w as u64 - 1) == extend(a) {
                r
            } else {
                limit(a, high)
            }
        }),
        Op::Crc32c => each!(|a, b| crc32c(a, b, s.m as u32)),
        _ => unreachable!("{} has no operands", op.name()),
    }
}

/// Where a signed sum or product of this sign stops: the smallest or the largest number.
fn limit(a: u64, high: u64) -> u64 {
    if a & high != 0 {
        high
    } else {
        high - 1
    }
}

fn add_overflows(a: u64, b: u64, r: u64, high: u64) -> bool {
    (a ^ r) & (b ^ r) & high != 0
}

fn sub_overflows(a: u64, b: u64, r: u64, high: u64) -> bool {
    (a ^ b) & (a ^ r) & high != 0
}

fn mul_overflows(a: i64, b: i64, high: u64) -> bool {
    let r = a as i128 * b as i128;
    r < -(high as i128) || r >= high as i128
}

/// Everything, slowly. Widths of the result and of two operands.
pub fn wide(op: Op, w: u32, n: u32, n2: u32, x: U256, y: U256, z: U256) -> U256 {
    let m = U256::mask(w);
    let truth = |b: bool| U256::from(b as u64);
    let negative = |v: U256, w: u32| v.test(w - 1);
    let flip = |v: U256| v.xor(U256::bit(n - 1)); // signed order is unsigned order with the top bit flipped
    let size = |v: U256, w: u32| {
        if negative(v, w) {
            v.neg().and(U256::mask(w))
        } else {
            v
        }
    };
    let below = |v: U256, most: u32| {
        if v < U256::from(most as u64) {
            v.0[0] as u32
        } else {
            most
        }
    };
    let extend = |v: U256, from: u32| {
        if negative(v, from) {
            v.or(U256::mask(from).xor(U256([!0; 4])))
        } else {
            v
        }
    };
    let sar = |v: U256, k: u32| {
        let r = v.shr(k);
        if negative(v, w) {
            r.or(U256::mask(w).xor(U256::mask(w - k)))
        } else {
            r
        }
    };
    let shl = |k: u32| if k < w { x.shl(k).and(m) } else { U256::ZERO };
    let limit = |v: U256| {
        if negative(v, n) {
            U256::bit(n - 1)
        } else {
            U256::mask(n - 1)
        }
    };
    match op {
        Op::Add | Op::Gep => x.add(y).and(m),
        Op::Sub => x.sub(y).and(m),
        Op::Mul => x.mul(y).and(m),
        Op::And => x.and(y),
        Op::Or => x.or(y),
        Op::Xor => x.xor(y),
        Op::Not => x.xor(m),
        Op::Freeze | Op::Zext => x,
        Op::Trunc => x.and(m),
        Op::Sext => extend(x, n).and(m),
        Op::Ite => {
            if x.is_zero() {
                z
            } else {
                y
            }
        }
        Op::Eq => truth(x == y),
        Op::Ne => truth(x != y),
        Op::Ult => truth(x < y),
        Op::Ule => truth(x <= y),
        Op::Ugt => truth(x > y),
        Op::Uge => truth(x >= y),
        Op::Slt => truth(flip(x) < flip(y)),
        Op::Sle => truth(flip(x) <= flip(y)),
        Op::Sgt => truth(flip(x) > flip(y)),
        Op::Sge => truth(flip(x) >= flip(y)),
        Op::Umin => x.min(y),
        Op::Umax => x.max(y),
        Op::Smin => {
            if flip(x) < flip(y) {
                x
            } else {
                y
            }
        }
        Op::Smax => {
            if flip(x) > flip(y) {
                x
            } else {
                y
            }
        }
        Op::Shl => shl(below(y, w)),
        Op::Lshr => {
            if below(y, w) < w {
                x.shr(below(y, w))
            } else {
                U256::ZERO
            }
        }
        Op::Ashr => sar(x, below(y, w - 1)),
        Op::Udiv => {
            if y.is_zero() {
                m
            } else {
                x.divide(y).0
            }
        }
        Op::Urem => {
            if y.is_zero() {
                x
            } else {
                x.divide(y).1
            }
        }
        Op::Sdiv if y.is_zero() => {
            if negative(x, w) {
                U256::ONE
            } else {
                m
            }
        }
        Op::Srem if y.is_zero() => x,
        Op::Sdiv | Op::Srem => {
            let (q, r) = size(x, w).divide(size(y, w));
            let (v, minus) = if op == Op::Sdiv {
                (q, negative(x, w) != negative(y, w))
            } else {
                (r, negative(x, w))
            };
            if minus {
                v.neg().and(m)
            } else {
                v
            }
        }
        Op::Abs => size(x, w),
        Op::Ctpop => U256::from(x.ones() as u64).and(m),
        Op::Ctlz => U256::from((n - x.bits()) as u64).and(m),
        Op::Cttz => U256::from(x.trailing_zeros().unwrap_or(n) as u64).and(m),
        Op::Bswap => (0..n).step_by(8).fold(U256::ZERO, |r, i| {
            r.shl(8).or(x.shr(i).and(U256::from(255u64)))
        }),
        Op::Bitreverse => (0..n).fold(U256::ZERO, |r, i| r.shl(1).or(truth(x.test(i)))),
        Op::Fshl | Op::Fshr => {
            let k = z.divide(U256::from(w as u64)).1 .0[0] as u32;
            match (op, k) {
                (Op::Fshl, 0) => x,
                (Op::Fshl, _) => x.shl(k).or(y.shr(w - k)).and(m),
                (_, 0) => y,
                _ => y.shr(k).or(x.shl(w - k)).and(m),
            }
        }
        Op::UaddOv | Op::UaddSat => {
            let (r, carry) = x.carrying(y);
            let over = carry || r > U256::mask(n);
            if op == Op::UaddOv {
                truth(over)
            } else if over {
                m
            } else {
                r
            }
        }
        Op::UsubOv => truth(x < y),
        Op::UsubSat => {
            if x < y {
                U256::ZERO
            } else {
                x.sub(y)
            }
        }
        Op::UmulOv => truth(x.product_exceeds(y, U256::mask(n))),
        Op::SmulOv => {
            let minus = negative(x, n) != negative(y, n);
            truth(size(x, n).product_exceeds(
                size(y, n),
                if minus {
                    U256::bit(n - 1)
                } else {
                    U256::mask(n - 1)
                },
            ))
        }
        Op::SaddOv | Op::SaddSat | Op::SsubOv | Op::SsubSat => {
            let add = matches!(op, Op::SaddOv | Op::SaddSat);
            let r = if add { x.add(y) } else { x.sub(y) }.and(U256::mask(n));
            let over =
                (negative(x, n) == negative(y, n)) == add && negative(r, n) != negative(x, n);
            if matches!(op, Op::SaddOv | Op::SsubOv) {
                truth(over)
            } else if over {
                limit(x)
            } else {
                r
            }
        }
        Op::UshlSat => {
            let (k, r) = (below(y, w), shl(below(y, w)));
            if if k < w { r.shr(k) } else { U256::ZERO } == x {
                r
            } else {
                m
            }
        }
        Op::SshlSat => {
            let r = shl(below(y, w));
            if sar(r, below(y, w - 1)) == x {
                r
            } else {
                limit(x)
            }
        }
        Op::Crc32c => U256::from(crc32c(x.0[0], y.0[0], n2)),
        _ => unreachable!("{} has no operands", op.name()),
    }
}

// -- what the contract takes for granted ---------------------------------------------------------

/// The flags on a node do not produce poison (`fingerprint._no_poison`), up to 64 bits.
fn poison_free(op: Op, w: u32, n: u32, f: u8, x: u64, y: u64) -> bool {
    let (m, high) = (low_mask(w), 1u64 << (w - 1));
    let extend = |v: u64| (v ^ high).wrapping_sub(high) as i64;
    let (nuw, nsw) = (f & flag::NUW != 0, f & flag::NSW != 0);
    match op {
        Op::Gep => {
            let s = x.wrapping_add(y) & m;
            (!nuw || x <= s) && (!nsw || if y & high != 0 { s < x } else { x <= s })
        }
        Op::Add => {
            let s = x.wrapping_add(y) & m;
            (!nuw || x <= s) && !(nsw && add_overflows(x, y, s, high))
        }
        Op::Sub => (!nuw || x >= y) && !(nsw && sub_overflows(x, y, x.wrapping_sub(y), high)),
        Op::Mul => {
            (!nuw || x as u128 * y as u128 <= m as u128)
                && !(nsw && mul_overflows(extend(x), extend(y), high))
        }
        Op::Shl => {
            let r = if y < w as u64 { x << y & m } else { 0 };
            y >= w as u64 || (!nuw || r >> y == x) && (!nsw || extend(r) >> y == extend(x))
        }
        Op::Or => f & flag::DISJOINT == 0 || x & y == 0,
        Op::Zext => f & flag::NNEG == 0 || x >> (n - 1) & 1 == 0,
        Op::Trunc => (!nuw || x <= m) && (!nsw || extend(x & m) as u64 & low_mask(n) == x),
        _ => true,
    }
}

/// The same for any width.
fn poison_free_wide(op: Op, w: u32, n: u32, f: u8, x: U256, y: U256) -> bool {
    let (nuw, nsw) = (f & flag::NUW != 0, f & flag::NSW != 0);
    let over = |op: Op| !wide(op, 1, w, w, x, y, U256::ZERO).is_zero();
    let apply = |op: Op, x: U256| wide(op, w, w, w, x, y, U256::ZERO);
    match op {
        Op::Gep => {
            let s = apply(Op::Add, x);
            (!nuw || x <= s) && (!nsw || if y.test(w - 1) { s < x } else { x <= s })
        }
        Op::Add => !(nuw && over(Op::UaddOv) || nsw && over(Op::SaddOv)),
        Op::Sub => !(nuw && over(Op::UsubOv) || nsw && over(Op::SsubOv)),
        Op::Mul => !(nuw && over(Op::UmulOv) || nsw && over(Op::SmulOv)),
        Op::Shl => {
            let r = apply(Op::Shl, x);
            y >= U256::from(w as u64)
                || (!nuw || apply(Op::Lshr, r) == x) && (!nsw || apply(Op::Ashr, r) == x)
        }
        Op::Or => f & flag::DISJOINT == 0 || x.and(y).is_zero(),
        Op::Zext => f & flag::NNEG == 0 || !x.test(n - 1),
        Op::Trunc => {
            let low = x.and(U256::mask(w));
            (!nuw || low == x)
                && (!nsw || wide(Op::Sext, n, w, 0, low, U256::ZERO, U256::ZERO) == x)
        }
        _ => true,
    }
}

/// A condition the contract states about its inputs. `g` is always the plane of a guard: the rest counts
/// only where the guard is 1.
#[derive(Debug)]
pub enum Check {
    Flags {
        op: Op,
        w: u16,
        n: u16,
        flags: u8,
        x: u32,
        y: u32,
        g: u32,
    },
    Holds {
        x: u32,
        g: u32,
    },
    /// lo <= x < lo + size, around the end of the range of numbers if need be.
    Within {
        x: u32,
        w: u16,
        lo: U256,
        size: U256,
    },
    NotZero {
        x: u32,
        w: u16,
    },
    /// Memory that compares unequal: at two addresses, and more than no bytes of it.
    Unequal {
        g: u32,
        v: u32,
        p: u32,
        q: u32,
        n: u32,
    },
    /// A byte that was found lies inside the memory searched.
    Found {
        g: u32,
        v: u32,
        p: u32,
        n: u32,
    },
    /// Blocks of n bytes are the same block or do not overlap.
    Apart {
        g: u32,
        p: u32,
        q: u32,
        n: u32,
    },
    /// The turn number is not beyond the trip count.
    AtMost {
        x: u32,
        w: u16,
    },
}

impl Check {
    /// Everything the contract promises, in the order of fingerprint.Turn. Trip counts come last.
    pub fn all(p: &Program) -> Vec<Check> {
        let (r, slot) = (p.region, |n: u32| p.slot[n as usize]);
        let mut out = vec![];
        for &(i, g) in &r.no_poison {
            let n: &Node = &r.nodes[i as usize];
            if n.flags != 0 && n.op.arity() > 0 {
                let a = n.args();
                let from = r.nodes[a[0] as usize].w;
                out.push(Check::Flags {
                    op: n.op,
                    w: n.w,
                    n: from,
                    flags: n.flags,
                    x: slot(a[0]),
                    y: a.get(1).map_or(NONE, |&b| slot(b)),
                    g: slot(g),
                });
            }
        }
        out.extend(r.assumes.iter().map(|&(n, g)| Check::Holds {
            x: slot(n),
            g: slot(g),
        }));
        out.extend(r.entry.iter().map(|&n| Check::Holds {
            x: slot(n),
            g: NONE,
        }));
        let within = |x: u32, w: u16, lo: U256, hi: U256| Check::Within {
            x,
            w,
            lo: lo.and(U256::mask(w as u32)),
            // [0, 2^w) covers every value. Masking its size would make it empty.
            size: if w < 256 && hi > lo && hi.sub(lo) == U256::bit(w as u32) {
                hi.sub(lo)
            } else {
                hi.sub(lo).and(U256::mask(w as u32))
            },
        };
        for n in r.nodes.iter().enumerate().filter(|(_, n)| n.op == Op::Arg) {
            if let (i, Some(a)) = (n.0 as u32, r.args.get(n.1.x as usize)) {
                out.extend(a.range.map(|(lo, hi)| within(slot(i), n.1.w, lo, hi)));
                out.extend(a.nonnull.then(|| Check::NotZero {
                    x: slot(i),
                    w: n.1.w,
                }));
            }
        }
        for &(n, _, known) in &r.live_ins {
            out.extend(known.nonnull.then(|| Check::NotZero {
                x: slot(n),
                w: r.nodes[n as usize].w,
            }));
            out.extend(
                known
                    .range
                    .map(|(lo, hi)| within(slot(n), r.nodes[n as usize].w, lo, hi)),
            );
        }
        for e in &r.effects {
            let (g, v, at) = (slot(e.guard), e.value.map_or(NONE, slot), |k: usize| {
                slot(e.places[k])
            });
            match e.kind {
                Kind::Compare => out.push(Check::Unequal {
                    g,
                    v,
                    p: at(0),
                    q: at(1),
                    n: at(2),
                }),
                Kind::Find => out.push(Check::Found {
                    g,
                    v,
                    p: at(0),
                    n: at(1),
                }),
                Kind::CopyDisjoint => out.push(Check::Apart {
                    g,
                    p: at(0),
                    q: at(1),
                    n: at(2),
                }),
                _ => (),
            }
        }
        out.extend(r.counts.iter().map(|&n| Check::AtMost {
            x: slot(n),
            w: r.nodes[n as usize].w,
        }));
        out
    }

    /// The lanes where the condition holds.
    #[inline(always)]
    pub fn lanes(&self, planes: &[Plane]) -> u64 {
        let at = |i: u32| {
            if i == NONE {
                &ZERO.0
            } else {
                &planes[i as usize].0
            }
        };
        let off = |g: u32| {
            if g == NONE {
                0
            } else {
                !bits(&planes[g as usize])
            }
        };
        match *self {
            Check::Flags {
                op,
                w,
                n,
                flags,
                x,
                y,
                g,
            } => {
                let holds = if w.max(n) <= 64 {
                    let (x, y) = (at(x), at(y));
                    collect(|i| poison_free(op, w as u32, n as u32, flags, x[i], y[i]))
                } else {
                    let read = |s: u32, w: u16, i: usize| {
                        if s == NONE {
                            U256::ZERO
                        } else {
                            get(planes, s, w, i)
                        }
                    };
                    collect(|i| {
                        poison_free_wide(
                            op,
                            w as u32,
                            n as u32,
                            flags,
                            read(x, n, i),
                            read(y, w, i),
                        )
                    })
                };
                holds | off(g)
            }
            Check::Holds { x, g } => bits(&planes[x as usize]) | off(g),
            Check::Within { x, w, lo, size } => {
                collect(|i| get(planes, x, w, i).sub(lo).and(U256::mask(w as u32)) < size)
            }
            Check::NotZero { x, w } => collect(|i| !get(planes, x, w, i).is_zero()),
            Check::Unequal { g, v, p, q, n } => {
                let (v, p, q, n) = (at(v), at(p), at(q), at(n));
                collect(|i| v[i] == 0 || p[i] != q[i] && n[i] != 0) | off(g)
            }
            Check::Found { g, v, p, n } => {
                let (v, p, n) = (at(v), at(p), at(n));
                collect(|i| v[i] == 0 || v[i].wrapping_sub(p[i]) < n[i]) | off(g)
            }
            Check::Apart { g, p, q, n } => {
                let (p, q, n) = (at(p), at(q), at(n));
                collect(|i| {
                    p[i] == q[i]
                        || n[i] <= p[i].wrapping_sub(q[i]) && n[i] <= q[i].wrapping_sub(p[i])
                }) | off(g)
            }
            Check::AtMost { x, w } => {
                let (k, most) = (&planes[0].0, saturated(planes, x, w));
                collect(|i| k[i] <= most[i])
            }
        }
    }

    /// The lanes where all of them hold.
    pub fn every(checks: &[Check], planes: &[Plane]) -> u64 {
        #[cfg(target_arch = "x86_64")]
        if fast() {
            // SAFETY: the processor has these instructions.
            return unsafe { Check::every_avx2(checks, planes) };
        }
        Check::every_plain(checks, planes)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    fn every_avx2(checks: &[Check], planes: &[Plane]) -> u64 {
        Check::every_plain(checks, planes)
    }

    #[inline(always)]
    fn every_plain(checks: &[Check], planes: &[Plane]) -> u64 {
        let mut left = !0;
        for c in checks {
            left &= c.lanes(planes);
            if left == 0 {
                break;
            }
        }
        left
    }
}

#[cfg(test)]
mod tests {
    use super::super::contract::tests::{function, region};
    use super::super::contract::Shape;
    use super::super::inputs::Rng;
    use super::*;

    /// Whole words at a time or bit by bit: the same answers for wide values.
    #[test]
    fn limbs_agree() {
        let mut rng = crate::scan::inputs::Rng(8);
        let mut met = 0;
        for _ in 0..4000 {
            let mut any = || 1 + rng.below(256) as u16;
            let (w, n) = (any(), any());
            let ops = [
                Op::Or,
                Op::And,
                Op::Xor,
                Op::Add,
                Op::Shl,
                Op::Lshr,
                if n > w {
                    Op::Trunc
                } else if n < w {
                    Op::Zext
                } else {
                    Op::Freeze
                },
            ];
            let op = ops[rng.below(7) as usize];
            let n = if op.arity() == 2 { w } else { n };
            let (by, same) = (rng.below(w as u64 + 9), rng.chance(80));
            let mut planes = vec![ZERO; 12];
            for i in 0..LANES {
                let j = rng.below(16) as usize;
                put(
                    &mut planes,
                    0,
                    n,
                    i,
                    crate::scan::inputs::interesting(&mut rng, n as u32, j),
                );
                let y = if op.shape() == crate::scan::contract::Shape::Binary
                    && !matches!(op, Op::Shl | Op::Lshr)
                {
                    rng.wide()
                } else {
                    U256::from(if same { by } else { rng.below(300) })
                };
                put(&mut planes, 4, w, i, y.and(U256::mask(w as u32)));
            }
            let s = Step {
                out: 8,
                b: if op.arity() == 2 { 4 } else { NONE },
                ..step(op, w, n, if op.arity() == 2 { w } else { 0 })
            };
            let (before, rest) = planes.split_at_mut(8);
            rest.fill(Plane([!0; LANES]));
            if by_limb(op, &s, before, rest) {
                met += 1;
                for i in 0..LANES {
                    let want = wide(
                        op,
                        w as u32,
                        n as u32,
                        w as u32,
                        get(before, 0, n, i),
                        get(before, 4, w, i),
                        U256::ZERO,
                    );
                    assert_eq!(get(rest, 0, w, i), want, "{op:?} {n} {w}");
                }
            }
        }
        assert!(met > 3000);
    }

    fn step(op: Op, w: u16, n: u16, m: u16) -> Step {
        Step {
            code: Code::Op(op),
            w,
            n,
            m,
            out: 0,
            a: 0,
            b: 0,
            c: NONE,
        }
    }

    /// Values where operators go wrong: the ends of the range, single bits, small numbers.
    fn some(rng: &mut Rng, w: u32) -> U256 {
        let v = U256([rng.next(), rng.next(), rng.next(), rng.next()]);
        let v = match rng.below(8) {
            0 => U256::from(rng.below(3)),
            1 => U256::mask(256).sub(U256::from(rng.below(3))),
            2 => U256::bit(rng.below(w as u64) as u32),
            3 => U256::mask(w - 1)
                .add(U256::from(rng.below(3)))
                .sub(U256::ONE),
            4 => U256::from(rng.below(w as u64 + 3)),
            5 => v.shr(rng.below(256) as u32),
            _ => v,
        };
        v.and(U256::mask(w))
    }

    #[test]
    fn two_ways_to_compute_every_operator() {
        let mut rng = Rng(1);
        for &op in Op::ALL.iter().filter(|op| op.arity() > 0) {
            for round in 0..400u32 {
                let any = 1 + rng.below(64) as u16;
                let (w, n, m) = match op.shape() {
                    Shape::Resize if op == Op::Trunc => {
                        let n = any.max(2);
                        (1 + rng.below(n as u64 - 1) as u16, n, 0)
                    }
                    Shape::Resize => {
                        let w = any.max(2);
                        (w, 1 + rng.below(w as u64 - 1) as u16, 0)
                    }
                    Shape::Compare => (1, any, any),
                    Shape::Choice => (any, 1, any),
                    Shape::Crc => (32, 32, 8 << (round % 4)),
                    _ if op == Op::Bswap => (any.div_ceil(8) * 8, any.div_ceil(8) * 8, 0),
                    _ => (any, any, any),
                };
                let mut lane =
                    |w: u16| std::array::from_fn(|_| some(&mut rng, w.max(1) as u32).0[0]);
                let (x, y, z): (Lanes, Lanes, Lanes) = (lane(n), lane(m), lane(w));
                let mut out = [0; LANES];
                narrow(op, &step(op, w, n, m), &mut out, &x, &y, &z);
                for i in 0..LANES {
                    let slow = wide(
                        op,
                        w as u32,
                        n as u32,
                        m as u32,
                        x[i].into(),
                        y[i].into(),
                        z[i].into(),
                    );
                    assert_eq!(
                        U256::from(out[i]),
                        slow,
                        "{} w={w} n={n} m={m} {:x} {:x} {:x}",
                        op.name(),
                        x[i],
                        y[i],
                        z[i]
                    );
                    assert!(slow.bits() <= w as u32, "{} leaves its width", op.name());
                    if w > 1 || op.shape() != Shape::Compare {
                        let f = rng.below(16) as u8;
                        let (a, b) = (
                            poison_free(op, w as u32, n as u32, f, x[i], y[i]),
                            poison_free_wide(op, w as u32, n as u32, f, x[i].into(), y[i].into()),
                        );
                        assert_eq!(
                            a,
                            b,
                            "flags {f} on {} w={w} n={n} {:x} {:x}",
                            op.name(),
                            x[i],
                            y[i]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn known_values() {
        let at = |op, w, n, x: u128, y: u128, z: u128| {
            wide(op, w, n, n, x.into(), y.into(), z.into()).low128()
        };
        assert_eq!(at(Op::Sdiv, 8, 8, 0x80, 0xff, 0), 0x80); // -128 / -1 wraps
        assert_eq!(at(Op::Srem, 8, 8, 0x80, 0xff, 0), 0);
        assert_eq!(
            (at(Op::Udiv, 8, 8, 5, 0, 0), at(Op::Urem, 8, 8, 5, 0, 0)),
            (255, 5)
        );
        assert_eq!(
            (at(Op::Sdiv, 8, 8, 0x85, 0, 0), at(Op::Sdiv, 8, 8, 5, 0, 0)),
            (1, 255)
        );
        assert_eq!(at(Op::Srem, 8, 8, 0xf9, 2, 0), 0xff); // -7 % 2 = -1
        assert_eq!(at(Op::Fshl, 8, 8, 0x81, 0xc3, 9), 0x03);
        assert_eq!(at(Op::Fshr, 8, 8, 0x81, 0xc3, 1), 0xe1);
        assert_eq!(at(Op::Fshl, 24, 24, 0x800001, 0x800000, 25), 0x000003);
        assert_eq!(
            (at(Op::Ctlz, 32, 32, 0, 0, 0), at(Op::Cttz, 32, 32, 0, 0, 0)),
            (32, 32)
        );
        assert_eq!(at(Op::Ctlz, 3, 3, 0, 0, 0), 3);
        assert_eq!(at(Op::Abs, 8, 8, 0x80, 0, 0), 0x80);
        assert_eq!(
            (
                at(Op::SaddSat, 8, 8, 0x7f, 1, 0),
                at(Op::SsubSat, 8, 8, 0x80, 1, 0)
            ),
            (0x7f, 0x80)
        );
        assert_eq!(
            (
                at(Op::SshlSat, 8, 8, 0x40, 1, 0),
                at(Op::UshlSat, 8, 8, 0x80, 1, 0)
            ),
            (0x7f, 0xff)
        );
        assert_eq!(at(Op::Ashr, 128, 128, 1 << 127, 500, 0), !0);
        assert_eq!(at(Op::Bswap, 128, 128, 0x0102, 0, 0), 0x0201 << 112);
        assert_eq!(at(Op::Smin, 128, 128, 1 << 127, 0, 0), 1 << 127);
        let check = b"123456789"
            .iter()
            .fold(!0u32 as u64, |c, &b| crc32c(c, b as u64, 8));
        assert_eq!(!check as u32, 0xe306_9283);
    }

    #[test]
    fn programs() {
        let r = region(&function(
            r#"{"op":"arg","w":8,"x":0},{"op":"arg","w":128,"x":1},{"op":"zext","w":128,"a":[1]},{"op":"const","w":128,"v":"18446744073709551616"},
               {"op":"mul","w":128,"a":[3,4]},{"op":"add","w":128,"a":[5,2]},{"op":"arg","w":8,"x":0},{"op":"xor","w":8,"a":[1,7]}"#,
            "",
        ))
        .unwrap();
        let (p, mut planes) = (Program::new(&r).unwrap(), vec![]);
        p.prepare(&mut planes);
        assert_eq!(
            p.atoms
                .iter()
                .map(|a| (a.kind, a.x, a.w))
                .collect::<Vec<_>>(),
            [(Op::Iter, 0, 64), (Op::Arg, 0, 8), (Op::Arg, 1, 128)]
        );
        for i in 0..LANES {
            planes[p.atoms[1].slot as usize].0[i] = i as u64;
            put(
                &mut planes,
                p.atoms[2].slot,
                128,
                i,
                U256::from(7 * i as u128),
            );
        }
        p.run(&mut planes);
        for i in 0..LANES {
            assert_eq!(
                p.value(&planes, 6, i).low128(),
                ((i as u128) << 64) + 7 * i as u128
            );
            assert_eq!(p.value(&planes, 8, i), U256::ZERO); // both nodes are the same argument
        }
        let mut seen = Marks::default();
        assert_eq!(p.support(6, &mut seen), [1, 2]);
        assert_eq!(p.support(5, &mut seen), [1]);
        assert_eq!(p.cone(&[6], &[5], &mut seen).len(), 1);
        assert_eq!(p.after(&[(p.atoms[2].slot, 128)]).len(), 1);
    }

    #[test]
    fn tables() {
        let data = [1u8, 2, 3, 4, 5];
        assert_eq!(lookup(&data, 2, 1).0[0], 0x0302);
        assert_eq!(lookup(&data, 2, 3).0[0], 0x0504);
        assert_eq!(lookup(&data, 2, 4), U256::ZERO);
        assert_eq!(lookup(&data, 2, !0), U256::ZERO);
    }

    #[test]
    fn conditions() {
        let mut planes = vec![ZERO; 5];
        for i in 0..LANES {
            planes[0].0[i] = i as u64;
            planes[1].0[i] = 10;
            planes[2].0[i] = (i % 2) as u64;
            planes[3].0[i] = 4 * i as u64;
        }
        assert_eq!(Check::AtMost { x: 1, w: 64 }.lanes(&planes), (1 << 11) - 1);
        assert_eq!(
            Check::Holds { x: 2, g: NONE }.lanes(&planes),
            0xaaaa_aaaa_aaaa_aaaa
        );
        assert_eq!(
            Check::Holds { x: 4, g: 2 }.lanes(&planes),
            0x5555_5555_5555_5555
        );
        assert_eq!(
            Check::Within {
                x: 0,
                w: 8,
                lo: U256::from(250u64),
                size: U256::from(8u64)
            }
            .lanes(&planes),
            3
        );
        assert_eq!(Check::NotZero { x: 0, w: 64 }.lanes(&planes), !1);
        assert_eq!(
            Check::Apart {
                g: NONE,
                p: 0,
                q: 1,
                n: 1
            }
            .lanes(&planes),
            1 << 10 | 1 | !0 << 20
        );
        let disjoint = Check::Flags {
            op: Op::Or,
            w: 64,
            n: 64,
            flags: flag::DISJOINT,
            x: 0,
            y: 3,
            g: NONE,
        };
        assert_eq!(disjoint.lanes(&planes), collect(|i| i & (4 * i) == 0));
        assert_eq!(
            Check::every(
                &[
                    Check::AtMost { x: 1, w: 64 },
                    Check::NotZero { x: 0, w: 64 }
                ],
                &planes
            ),
            (1 << 11) - 2
        );
    }

    #[test]
    fn width_boundaries_and_whole_limb_shifts() {
        for w in [1, 24, 64, 128, 256] {
            for k in [0, 1, 63, 64, 127, 128, 192, 255, 256] {
                if U256::from(k as u64).bits() > w {
                    continue;
                }
                let nodes = format!(
                    r#"{{"op":"const","w":{w},"v":"1"}},{{"op":"const","w":{w},"v":"{k}"}},{{"op":"shl","w":{w},"a":[1,2]}},{{"op":"lshr","w":{w},"a":[3,2]}},{{"op":"fshl","w":{w},"a":[1,1,2]}}"#
                );
                let r = region(&function(&nodes, "")).unwrap();
                let p = Program::new(&r).unwrap();
                let mut planes = vec![];
                p.prepare(&mut planes);
                p.run(&mut planes);
                let expected = if k < w { U256::bit(k) } else { U256::ZERO };
                assert_eq!(p.value(&planes, 3, 0), expected, "i{w} << {k}");
                assert_eq!(p.value(&planes, 4, 0), U256::from((k < w) as u64));
                assert_eq!(p.value(&planes, 5, 0), U256::bit(k % w));
            }
        }
    }

    #[test]
    fn full_range_and_nonnull_livein() {
        let text = function(
            r#"{"op":"arg","w":8,"x":0},{"op":"livein","w":8,"x":0}"#,
            r#"{"range":[0,256]}"#,
        )
        .replace(
            r#""globals":[]"#,
            r#""globals":[],"live_ins":[{"node":2,"def":1,"nonnull":true}]"#,
        );
        let r = region(&text).unwrap();
        let p = Program::new(&r).unwrap();
        let mut planes = vec![];
        p.prepare(&mut planes);
        planes[p.slot[1] as usize].0[0] = 255;
        p.run(&mut planes);
        assert_eq!(Check::every(&Check::all(&p), &planes), 1);
        let cyclic = region(&text.replace(r#""def":1"#, r#""def":2"#)).unwrap();
        assert!(Program::new(&cyclic).is_err());
    }

    #[test]
    fn high_table_offset_cannot_wrap_to_zero() {
        let text = function(r#"{"op":"const","w":128,"v":"18446744073709551616"},{"op":"load","w":8,"x":0}"#, "")
            .replace(r#""globals":[]"#, r#""globals":[{"bytes":"ff"}]"#)
            .replace(r#""ranges":[]"#, r#""ranges":[{"kind":"lut"}]"#)
            .replace(r#""effects":[]"#, r#""effects":[{"kind":"load","guard":0,"addr":0,"value":2,"bytes":1,"global":0,"object_offset":1}]"#);
        let r = region(&text).unwrap();
        let p = Program::new(&r).unwrap();
        let mut planes = vec![];
        p.prepare(&mut planes);
        p.run(&mut planes);
        assert_eq!(p.value(&planes, 2, 0), U256::ZERO);
    }
}
