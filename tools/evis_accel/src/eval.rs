//! Terms on numbers: `solver.Evaluator` and `fast_reject.FastEvaluator`, for bit vectors of any width and truth values. A truth value is a number of one bit.
//!
//! What these numbers decide: `fast_reject` can only say no, `cuts` and `equal_parts` guess what is worth a proof, and `model_check` compares the formulas of the
//! instructions with this processor. The meaning of every operator is that of SMT-LIB. test_evis_wc_rust_symex.py holds it against Z3's rewriter and against both evaluators in Python.
use crate::dag::{Dag, Sort};
use crate::z3::{Op, value};

#[inline]
pub fn limbs(bits: u32) -> usize {
    bits.div_ceil(64).max(1) as usize
}

#[inline]
fn ones(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1 << bits) - 1 }
}

/// Clears what is above `bits` in the highest limb.
#[inline]
fn trim(x: &mut [u64], bits: u32) {
    if bits % 64 != 0 {
        x[(bits / 64) as usize] &= ones(bits % 64);
    }
}

#[inline]
fn bit(x: &[u64], i: u32) -> bool {
    x[(i / 64) as usize] >> (i % 64) & 1 != 0
}

/// `n` bits of `from`, the lowest of them bit `lo`. Above its end there are zeros.
pub fn take(from: &[u64], lo: u32, n: u32, out: &mut [u64]) {
    let (skip, shift) = ((lo / 64) as usize, lo % 64);
    for (i, x) in out.iter_mut().enumerate() {
        let low = from.get(i + skip).copied().unwrap_or(0);
        *x = if shift == 0 { low } else { low >> shift | from.get(i + skip + 1).copied().unwrap_or(0) << (64 - shift) };
    }
    trim(out, n);
}

/// Puts `n` bits into `out` from bit `at` on, where there are zeros.
fn put(from: &[u64], n: u32, at: u32, out: &mut [u64]) {
    let (skip, shift) = ((at / 64) as usize, at % 64);
    for (i, &x) in from[..limbs(n)].iter().enumerate() {
        out[i + skip] |= x << shift;
        if shift != 0 && x >> (64 - shift) != 0 {
            out[i + skip + 1] |= x >> (64 - shift);
        }
    }
}

/// Ones from bit `at` to bit `bits` - 1
fn fill(out: &mut [u64], at: u32, bits: u32) {
    for i in (at / 64) as usize..limbs(bits) {
        out[i] |= if i == (at / 64) as usize { !0 << (at % 64) } else { !0 };
    }
    trim(out, bits);
}

fn below(a: &[u64], b: &[u64]) -> bool {
    a.iter().rev().zip(b.iter().rev()).find(|(x, y)| x != y).is_some_and(|(x, y)| x < y)
}

fn signed_below(a: &[u64], b: &[u64], bits: u32) -> bool {
    let (x, y) = (bit(a, bits - 1), bit(b, bits - 1));
    if x != y { x } else { below(a, b) }
}

/// The number of places to shift by, or None if it is `bits` or more
fn places(x: &[u64], bits: u32) -> Option<u32> {
    (x[1..].iter().all(|&v| v == 0) && x[0] < bits as u64).then_some(x[0] as u32)
}

#[derive(Clone, Copy, Debug)]
pub struct Slot {
    pub at: u32, // the first limb
    pub bits: u32,
}

struct Step {
    op: Op,
    small: bool, // nothing here has more than 64 bits
    out: Slot,
    from: u32,
    n: u32,
    low: u32,
}

pub struct Input {
    pub name: Vec<u8>,
    pub slot: Slot,
}

/// A straight line of steps over limbs. Grows, and then only the new steps have to be done.
pub struct Program {
    pub rows: Vec<Vec<u64>>, // the same program on so many inputs
    steps: Vec<Step>,
    args: Vec<Slot>,
    slots: Vec<Option<Slot>>, // of each node of the Dag, as soon as it has one
    pub inputs: Vec<Input>,
    size: u32,
    done: usize,
    pub division: bool, // `solver.Evaluator` has no meaning for bvudiv and bvurem, `fast_reject` has
}

/// The node that has no meaning here
#[derive(Debug)]
pub struct NoMeaning(#[allow(dead_code)] pub u32);

impl Program {
    pub fn new(rows: usize, division: bool) -> Program {
        Program { rows: vec![vec![]; rows], steps: vec![], args: vec![], slots: vec![], inputs: vec![], size: 0, done: 0, division }
    }

    fn slot(&mut self, bits: u32) -> Slot {
        let at = self.size;
        self.size += limbs(bits) as u32;
        for r in &mut self.rows {
            r.resize(self.size as usize, 0);
        }
        Slot { at, bits }
    }

    /// Where the value of this node will be. `order` has everything below it, operands first.
    pub fn add(&mut self, dag: &Dag, order: &[u32]) -> Result<(), NoMeaning> {
        self.slots.resize(dag.nodes.len(), None);
        for &i in order {
            if self.slots[i as usize].is_some() {
                continue;
            }
            let (n, args) = (&dag.nodes[i as usize], dag.args(i));
            let bits = match n.sort {
                Sort::Bool => 1,
                Sort::Bv(w) => w,
                _ => return Err(NoMeaning(i)),
            };
            let two = args.len() == 2;
            let fine = match n.op {
                Op::TRUE | Op::FALSE | Op::BNUM | Op::UNINTERPRETED => args.is_empty(),
                Op::BUDIV | Op::BUREM => self.division && two && bits <= 64,
                Op::EQ | Op::XOR | Op::IMPLIES | Op::ULEQ | Op::SLEQ | Op::UGEQ | Op::SGEQ | Op::ULT | Op::SLT | Op::UGT | Op::SGT | Op::BSHL | Op::BLSHR | Op::BASHR => two,
                Op::ITE => args.len() == 3,
                Op::NOT | Op::BNEG | Op::BNOT | Op::EXTRACT | Op::ZERO_EXT | Op::SIGN_EXT => args.len() == 1,
                Op::AND | Op::OR | Op::DISTINCT | Op::BADD | Op::BSUB | Op::BMUL | Op::BAND | Op::BOR | Op::BXOR | Op::CONCAT => !args.is_empty(),
                _ => false,
            };
            if !fine {
                return Err(NoMeaning(i));
            }
            let mut slots = Vec::with_capacity(args.len());
            for &a in args {
                slots.push(self.slots[a as usize].ok_or(NoMeaning(a))?);
            }
            let out = self.slot(bits);
            let at = out.at as usize;
            match n.op {
                Op::TRUE | Op::BNUM => {
                    let v = if n.op == Op::TRUE { vec![1] } else { unsafe { value(dag.ctx, n.ast, bits) } };
                    for r in &mut self.rows {
                        r[at..at + v.len()].copy_from_slice(&v);
                    }
                }
                Op::FALSE => {}
                Op::UNINTERPRETED => {
                    let name = dag.name(i).ok_or(NoMeaning(i))?;
                    self.inputs.push(Input { name, slot: out });
                }
                op => {
                    let small = bits <= 64 && slots.iter().all(|s| s.bits <= 64);
                    self.steps.push(Step { op, small, out, from: self.args.len() as u32, n: slots.len() as u32, low: n.low });
                    self.args.extend(slots);
                }
            }
            self.slots[i as usize] = Some(out);
        }
        Ok(())
    }

    pub fn of(&self, node: u32) -> Slot {
        self.slots[node as usize].unwrap()
    }

    /// Everything again, on row `row`: its inputs are new.
    pub fn run(&mut self, row: usize) {
        for s in &self.steps {
            step(s, &self.args[s.from as usize..(s.from + s.n) as usize], &mut self.rows[row]);
        }
    }

    /// Only what was added since the last time, on all rows
    pub fn catch_up(&mut self) {
        for s in &self.steps[self.done..] {
            for r in &mut self.rows {
                step(s, &self.args[s.from as usize..(s.from + s.n) as usize], r);
            }
        }
        self.done = self.steps.len();
    }

    pub fn get(&self, row: usize, s: Slot) -> &[u64] {
        &self.rows[row][s.at as usize..s.at as usize + limbs(s.bits)]
    }

    pub fn set(&mut self, row: usize, s: Slot, v: &[u64]) {
        self.rows[row][s.at as usize..s.at as usize + limbs(s.bits)].copy_from_slice(v);
    }
}

#[inline]
fn signed(x: u64, bits: u32) -> i64 {
    (x << (64 - bits)) as i64 >> (64 - bits)
}

fn step(s: &Step, args: &[Slot], all: &mut [u64]) {
    if s.small { small(s, args, all) } else { wide(s, args, all) }
}

fn small(s: &Step, args: &[Slot], all: &mut [u64]) {
    let get = |i: usize| all[args[i].at as usize];
    let (x, bits, n) = (get(0), s.out.bits, args[0].bits);
    let rest = || args[1..].iter().map(|a| all[a.at as usize]);
    let v = match s.op {
        Op::EQ => (x == get(1)) as u64,
        Op::DISTINCT => (0..args.len()).all(|i| (0..i).all(|j| get(i) != get(j))) as u64,
        Op::ITE => if x != 0 { get(1) } else { get(2) },
        Op::AND => args.iter().all(|a| all[a.at as usize] != 0) as u64,
        Op::OR => args.iter().any(|a| all[a.at as usize] != 0) as u64,
        Op::XOR => x ^ get(1),
        Op::NOT => x ^ 1,
        Op::IMPLIES => (x == 0 || get(1) != 0) as u64,
        Op::BNEG => x.wrapping_neg(),
        Op::BNOT => !x,
        Op::BADD => rest().fold(x, u64::wrapping_add),
        Op::BSUB => rest().fold(x, u64::wrapping_sub),
        Op::BMUL => rest().fold(x, u64::wrapping_mul),
        Op::BAND => rest().fold(x, |a, b| a & b),
        Op::BOR => rest().fold(x, |a, b| a | b),
        Op::BXOR => rest().fold(x, |a, b| a ^ b),
        Op::BUDIV => x.checked_div(get(1)).unwrap_or(!0),
        Op::BUREM => x.checked_rem(get(1)).unwrap_or(x),
        Op::BSHL => if get(1) < bits as u64 { x << get(1) } else { 0 },
        Op::BLSHR => if get(1) < bits as u64 { x >> get(1) } else { 0 },
        Op::BASHR => (signed(x, bits) >> get(1).min(63)) as u64,
        Op::CONCAT => args.iter().fold(0, |v, a| if a.bits == 64 { all[a.at as usize] } else { v << a.bits | all[a.at as usize] }),
        Op::EXTRACT => x >> s.low,
        Op::ZERO_EXT => x,
        Op::SIGN_EXT => signed(x, n) as u64,
        Op::ULT => (x < get(1)) as u64,
        Op::ULEQ => (x <= get(1)) as u64,
        Op::UGT => (x > get(1)) as u64,
        Op::UGEQ => (x >= get(1)) as u64,
        Op::SLT => (signed(x, n) < signed(get(1), n)) as u64,
        Op::SLEQ => (signed(x, n) <= signed(get(1), n)) as u64,
        Op::SGT => (signed(x, n) > signed(get(1), n)) as u64,
        Op::SGEQ => (signed(x, n) >= signed(get(1), n)) as u64,
        Op::Other | Op::TRUE | Op::FALSE | Op::IFF | Op::BNUM | Op::UNINTERPRETED | Op::SELECT | Op::STORE => unreachable!(),
    };
    all[s.out.at as usize] = v & ones(bits);
}

fn wide(s: &Step, args: &[Slot], all: &mut [u64]) {
    let (before, after) = all.split_at_mut(s.out.at as usize); // operands come first
    let bits = s.out.bits;
    let out = &mut after[..limbs(bits)];
    let get = |i: usize| &before[args[i].at as usize..args[i].at as usize + limbs(args[i].bits)];
    let (x, n) = (get(0), args[0].bits);
    match s.op {
        Op::EQ => out[0] = (x == get(1)) as u64,
        Op::DISTINCT => out[0] = (0..args.len()).all(|i| (0..i).all(|j| get(i) != get(j))) as u64,
        Op::ITE => out.copy_from_slice(if x[0] != 0 { get(1) } else { get(2) }),
        Op::ULT => out[0] = below(x, get(1)) as u64,
        Op::ULEQ => out[0] = !below(get(1), x) as u64,
        Op::UGT => out[0] = below(get(1), x) as u64,
        Op::UGEQ => out[0] = !below(x, get(1)) as u64,
        Op::SLT => out[0] = signed_below(x, get(1), n) as u64,
        Op::SLEQ => out[0] = !signed_below(get(1), x, n) as u64,
        Op::SGT => out[0] = signed_below(get(1), x, n) as u64,
        Op::SGEQ => out[0] = !signed_below(x, get(1), n) as u64,
        Op::BNOT | Op::BNEG => {
            let mut carry = s.op == Op::BNEG;
            for (o, v) in out.iter_mut().zip(x) {
                (*o, carry) = (!v).overflowing_add(carry as u64);
            }
            trim(out, bits);
        }
        Op::BAND | Op::BOR | Op::BXOR | Op::BADD | Op::BSUB => {
            out.copy_from_slice(x);
            for i in 1..args.len() {
                let mut carry = false;
                for (o, &y) in out.iter_mut().zip(get(i)) {
                    *o = match s.op {
                        Op::BAND => *o & y,
                        Op::BOR => *o | y,
                        Op::BXOR => *o ^ y,
                        Op::BADD => { let (a, c) = o.overflowing_add(y); let (a, d) = a.overflowing_add(carry as u64); carry = c | d; a }
                        _ => { let (a, c) = o.overflowing_sub(y); let (a, d) = a.overflowing_sub(carry as u64); carry = c | d; a }
                    };
                }
            }
            trim(out, bits);
        }
        Op::BMUL => {
            let mut v = x.to_vec();
            for k in 1..args.len() {
                let (y, mut next) = (get(k), vec![0u64; v.len()]);
                for (i, &a) in v.iter().enumerate().filter(|x| *x.1 != 0) {
                    let mut carry = 0u128;
                    for (o, &b) in next[i..].iter_mut().zip(y) {
                        let t = a as u128 * b as u128 + *o as u128 + carry;
                        *o = t as u64;
                        carry = t >> 64;
                    }
                }
                v = next;
            }
            out.copy_from_slice(&v);
            trim(out, bits);
        }
        Op::BSHL => {
            out.fill(0);
            if let Some(k) = places(get(1), bits) {
                let mut kept = vec![0; limbs(bits - k)];
                take(x, 0, bits - k, &mut kept);
                put(&kept, bits - k, k, out);
            }
        }
        Op::BLSHR | Op::BASHR => {
            let k = places(get(1), bits).unwrap_or(bits);
            take(x, k, bits, out);
            if s.op == Op::BASHR && bit(x, bits - 1) {
                fill(out, bits - k, bits);
            }
        }
        Op::EXTRACT => take(x, s.low, bits, out),
        Op::CONCAT => {
            out.fill(0);
            let mut at = 0;
            for i in (0..args.len()).rev() {
                put(get(i), args[i].bits, at, out);
                at += args[i].bits;
            }
        }
        Op::ZERO_EXT | Op::SIGN_EXT => {
            out.fill(0);
            out[..x.len()].copy_from_slice(x);
            if s.op == Op::SIGN_EXT && bit(x, n - 1) && n < bits {
                fill(out, n, bits);
            }
        }
        _ => unreachable!(), // truth values and divisions are never wide
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One operator on numbers of 128 bits or less, in both ways
    fn one(op: Op, args: &[(u128, u32)], bits: u32, low: u32) -> u128 {
        let (mut all, mut slots) = (vec![], vec![]);
        for &(v, w) in args {
            slots.push(Slot { at: all.len() as u32, bits: w });
            all.push(v as u64);
            if w > 64 {
                all.push((v >> 64) as u64);
            }
        }
        let out = Slot { at: all.len() as u32, bits };
        all.resize(all.len() + limbs(bits), 0xAAAA_AAAA_AAAA_AAAA); // what was there before must not matter
        let s = Step { op, small: false, out, from: 0, n: args.len() as u32, low };
        let mut again = all.clone();
        let truth = matches!(op, Op::XOR | Op::NOT | Op::AND | Op::OR | Op::IMPLIES);
        if !truth {
            wide(&s, &slots, &mut all);
        }
        if bits <= 64 && args.iter().all(|a| a.1 <= 64) {
            small(&s, &slots, &mut again);
            assert!(truth || again == all, "{op:?} {args:?} {bits}");
            all = again;
        }
        all[out.at as usize] as u128 | if bits > 64 { (all[out.at as usize + 1] as u128) << 64 } else { 0 }
    }

    #[test]
    fn against_u128() {
        let mut seed = 7u64;
        let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed ^ seed >> 29 };
        for round in 0..200_000 {
            let w = [1, 2, 7, 8, 31, 32, 63, 64, 65, 100, 127, 128][next() as usize % 12];
            let m = if w == 128 { u128::MAX } else { (1 << w) - 1 };
            let mut any = || match next() % 6 { 0 => 0, 1 => m, 2 => 1 << (w - 1), 3 => (next() % 200) as u128 & m, _ => ((next() as u128) << 64 | next() as u128) & m };
            let (x, y) = (any(), any());
            let s = |v: u128| (v << (128 - w)) as i128 >> (128 - w);
            let a = [(x, w), (y, w)];
            let shift = |f: &dyn Fn(u32) -> u128, over| if y < w as u128 { f(y as u32) } else { over };
            for (op, want) in [(Op::BADD, x.wrapping_add(y) & m), (Op::BSUB, x.wrapping_sub(y) & m), (Op::BMUL, x.wrapping_mul(y) & m), (Op::BAND, x & y), (Op::BOR, x | y), (Op::BXOR, x ^ y),
                               (Op::BSHL, shift(&|k| x << k & m, 0)), (Op::BLSHR, shift(&|k| x >> k, 0)), (Op::BASHR, shift(&|k| (s(x) >> k) as u128 & m, if s(x) < 0 { m } else { 0 }))] {
                assert_eq!(one(op, &a, w, 0), want, "{op:?} {x:#x} {y:#x} {w}");
            }
            for (op, want) in [(Op::EQ, x == y), (Op::DISTINCT, x != y), (Op::ULT, x < y), (Op::ULEQ, x <= y), (Op::UGT, x > y), (Op::UGEQ, x >= y), (Op::SLT, s(x) < s(y)), (Op::SLEQ, s(x) <= s(y)),
                               (Op::SGT, s(x) > s(y)), (Op::SGEQ, s(x) >= s(y))] {
                assert_eq!(one(op, &a, 1, 0), want as u128, "{op:?} {x:#x} {y:#x} {w}");
            }
            assert_eq!(one(Op::BNOT, &a[..1], w, 0), !x & m);
            assert_eq!(one(Op::BNEG, &a[..1], w, 0), x.wrapping_neg() & m);
            let (lo, n) = (round as u32 % w, 1 + (round as u32 / 7) % (w - round as u32 % w));
            assert_eq!(one(Op::EXTRACT, &a[..1], n, lo), x >> lo & if n == 128 { u128::MAX } else { (1 << n) - 1 });
            let more = w + round as u32 % (129 - w);
            assert_eq!(one(Op::ZERO_EXT, &a[..1], more, 0), x);
            assert_eq!(one(Op::SIGN_EXT, &a[..1], more, 0), s(x) as u128 & if more == 128 { u128::MAX } else { (1 << more) - 1 });
            assert_eq!(one(Op::ITE, &[(round & 1, 1), a[0], a[1]], w, 0), if round & 1 == 1 { x } else { y });
            if w <= 64 {
                assert_eq!(one(Op::CONCAT, &a, 2 * w, 0), x << w | y);
            }
        }
    }
}
