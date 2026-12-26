//! What terms are worth on sample inputs: `Inputs.column`, `truth`, `where` and `verify.falsified` of tools/pare_contract, in Rust.
//!
//! An `Arena` is a copy of the terms of one Builder, by their numbers there. A `Batch` is one `Inputs`: a column of values for each
//! term, worked out once and continued when there are more rows. Only operators on values of up to 128 bits are done here. Whatever
//! else there is (symbols, bytes of memory, wider values) is `PYTHON`: the walk stops there, says which term it needs, and Python
//! gives the values. The walk goes in the same order as the one in terms.py, since the names of globals are numbered as they come up.
//!
//! No crates. Build: tools/evis_accel/build.sh. The caller holds the only pointer to an object and uses it from one thread.
#![cfg_attr(test, allow(dead_code))] // without the module for Python nobody uses most of it
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

mod canon_and_smt; // SMT-LIB2 texts, contracts as JSONL, and many questions at once

// terms of Z3 for tools/pare_x86_core, by way of smt_emit.py there
mod cpu; // an instruction on random states, by its formulas and by this processor
mod dag; // a term as a flat array of nodes, and what is read off it: SMT-LIB2, free symbols, identities over GF(2)
mod eval; // terms on numbers
#[cfg(not(test))]
mod py; // the module for Python
#[cfg(not(test))]
mod terms; // what z3-py does with single terms
mod z3; // the functions of libz3

const CONST: u8 = 0;
const LIN: u8 = 1;
const XOR: u8 = 2;
const ITE: u8 = 3;
const EQ0: u8 = 4;
const ZEXT: u8 = 5;
const SEXT: u8 = 6;
const EXT: u8 = 7;
const CONCAT: u8 = 8;
const LUT: u8 = 9;
const AND: u8 = 10;
const OR: u8 = 11;
const MUL: u8 = 12;
const ULT: u8 = 13;
const SLT: u8 = 14;
const SHL: u8 = 15;
const LSHR: u8 = 16;
const ASHR: u8 = 17;
const UDIV: u8 = 18;
const UREM: u8 = 19;
const SDIV: u8 = 20;
const SREM: u8 = 21;
const PYTHON: u8 = 22;

// answers of a walk
const NO: i32 = 0;
const YES: i32 = 1;
const UNKNOWN_TERM: i32 = 2; // need[0]: its number
const NEED_VALUES: i32 = 3; // need[0]: of which term, need[1]: from which row on

#[derive(Default)]
struct Mix(u64);
impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u32(&mut self, x: u32) {
        self.0 = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(26);
    }
}

struct Node {
    op: u8,
    w: u32,
    args: Box<[u32]>,
    widths: Box<[u32]>,
    /// const, xor: the constant. lin: the constant, then the factors. ext: the first bit. lut: which table.
    val: Box<[u128]>,
}

#[derive(Default)]
pub struct Arena {
    place: Vec<u32>, // number of a term -> 1 + where it is in `nodes`
    nodes: Vec<Node>,
    tables: Vec<Box<[u8]>>,
}

enum Store {
    Narrow(Vec<u64>), // up to 64 bits
    Wide(Vec<u128>),
    Elsewhere(Vec<bool>), // more than 128 bits: Python has it, and here is only if it is not 0
}

struct Column {
    store: Store,
    bits: Vec<u64>, // one bit for each row where it is not 0
    counted: usize, // rows looked at for `bits`
}

#[derive(Default)]
pub struct Batch {
    columns: HashMap<u32, Column, BuildHasherDefault<Mix>>,
    stack: Vec<u32>,
}

enum Stop {
    Unknown(u32),
    Values(u32, usize),
}

fn mask(w: u32) -> u128 {
    if w >= 128 { u128::MAX } else { (1 << w) - 1 }
}

fn signed(v: u128, w: u32) -> i128 {
    let up = 128 - w;
    ((v << up) as i128) >> up
}

/// `terms.evaluate`, for widths from 1 to 128.
fn evaluate(op: u8, w: u32, k: &[u128], widths: &[u32], v: &[u128], tables: &[Box<[u8]>]) -> u128 {
    let m = mask(w);
    match op {
        CONST => k[0],
        LIN => v.iter().zip(&k[1..]).fold(k[0], |r, (x, c)| r.wrapping_add(x.wrapping_mul(*c))) & m,
        XOR => v.iter().fold(k[0], |r, x| r ^ x),
        ITE => if v[0] != 0 { v[1] } else { v[2] },
        EQ0 => (v[0] == 0) as u128,
        ZEXT => v[0],
        SEXT => signed(v[0], widths[0]) as u128 & m,
        EXT => v[0] >> k[0] as u32 & m,
        CONCAT => v.iter().zip(widths).fold(0, |r, (x, n)| r.checked_shl(*n).unwrap_or(0) | x),
        LUT => {
            let (data, n) = (&tables[k[0] as usize], (w / 8) as usize);
            match usize::try_from(v[0]).ok().and_then(|at| data.get(at..at.checked_add(n)?)) {
                Some(bytes) => bytes.iter().rev().fold(0, |r, b| r << 8 | *b as u128),
                None => 0,
            }
        }
        AND => v[0] & v[1],
        OR => v[0] | v[1],
        MUL => v[0].wrapping_mul(v[1]) & m,
        ULT => (v[0] < v[1]) as u128,
        SLT => (signed(v[0], widths[0]) < signed(v[1], widths[1])) as u128,
        SHL => if v[1] < w as u128 { v[0] << v[1] as u32 & m } else { 0 },
        LSHR => if v[1] < w as u128 { v[0] >> v[1] as u32 } else { 0 },
        ASHR => (signed(v[0], w) >> v[1].min(w as u128 - 1) as u32) as u128 & m,
        UDIV => v[0].checked_div(v[1]).unwrap_or(m),
        UREM => v[0].checked_rem(v[1]).unwrap_or(v[0]),
        SDIV | SREM => {
            let (x, y) = (signed(v[0], w), signed(v[1], w));
            let (p, q) = (x.unsigned_abs(), y.unsigned_abs());
            let (r, minus) = match (op, y) {
                (SDIV, 0) => return if x >= 0 { m } else { 1 },
                (_, 0) => return v[0],
                (SDIV, _) => (p / q, (x < 0) != (y < 0)),
                _ => (p % q, x < 0),
            };
            (if minus { r.wrapping_neg() } else { r }) & m
        }
        _ => unreachable!("operator {op}"),
    }
}

impl Column {
    fn rows(&self) -> usize {
        match &self.store {
            Store::Narrow(v) => v.len(),
            Store::Wide(v) => v.len(),
            Store::Elsewhere(v) => v.len(),
        }
    }

    fn at(&self, j: usize) -> u128 {
        match &self.store {
            Store::Narrow(v) => v[j] as u128,
            Store::Wide(v) => v[j],
            Store::Elsewhere(_) => unreachable!("a value of more than 128 bits"),
        }
    }

    fn narrow(&self, from: usize) -> Option<&[u64]> {
        match &self.store {
            Store::Narrow(v) => Some(&v[from..]),
            _ => None,
        }
    }

    fn truth(&mut self) -> &[u64] {
        let n = self.rows();
        self.bits.resize(n.div_ceil(64), 0);
        for j in self.counted..n {
            let on = match &self.store {
                Store::Narrow(v) => v[j] != 0,
                Store::Wide(v) => v[j] != 0,
                Store::Elsewhere(v) => v[j],
            };
            self.bits[j / 64] |= (on as u64) << (j % 64);
        }
        self.counted = n;
        &self.bits
    }
}

/// The rows from `from` on of an operator whose result and operands have at most 64 bits, or None for one that is not worth a loop of its own.
fn fast(x: &Node, a: &[&Column], from: usize) -> Option<Vec<u64>> {
    if x.w > 64 {
        return None;
    }
    let m = mask(x.w) as u64;
    let k = |i: usize| x.val[i] as u64;
    let one = |f: &dyn Fn(&[u64]) -> Vec<u64>| Some(f(a[0].narrow(from)?));
    let two = |f: &dyn Fn(&[u64], &[u64]) -> Vec<u64>| Some(f(a[0].narrow(from)?, a[1].narrow(from)?));
    macro_rules! map {
        (|$p:ident| $e:expr) => { one(&|p| p.iter().map(|&$p| $e).collect()) };
        (|$p:ident, $q:ident| $e:expr) => { two(&|p, q| p.iter().zip(q).map(|(&$p, &$q)| $e).collect()) };
    }
    match (x.op, a.len()) {
        (AND, _) => map!(|p, q| p & q),
        (OR, _) => map!(|p, q| p | q),
        (ULT, _) => map!(|p, q| (p < q) as u64),
        (MUL, _) => map!(|p, q| p.wrapping_mul(q) & m),
        (EQ0, _) => map!(|p| (p == 0) as u64),
        (ZEXT, _) => map!(|p| p),
        (EXT, _) => { let lo = k(0); map!(|p| p >> lo & m) }
        (CONCAT, 2) => { let n = x.widths[1]; map!(|p, q| p << n | q) }
        (XOR, 1) => { let c = k(0); map!(|p| p ^ c) }
        (XOR, 2) => { let c = k(0); map!(|p, q| p ^ q ^ c) }
        (LIN, 1) => { let (c, r) = (k(0), k(1)); map!(|p| r.wrapping_mul(p).wrapping_add(c) & m) }
        (LIN, 2) => { let (c, r, s) = (k(0), k(1), k(2)); map!(|p, q| r.wrapping_mul(p).wrapping_add(s.wrapping_mul(q)).wrapping_add(c) & m) }
        (ITE, _) => {
            let (c, p, q) = (a[0].narrow(from)?, a[1].narrow(from)?, a[2].narrow(from)?);
            Some(c.iter().zip(p.iter().zip(q)).map(|(&c, (&p, &q))| if c != 0 { p } else { q }).collect())
        }
        _ => None,
    }
}

impl Arena {
    fn node(&self, id: u32) -> Result<&Node, Stop> {
        match self.place.get(id as usize) {
            Some(&at) if at > 0 => Ok(&self.nodes[at as usize - 1]),
            _ => Err(Stop::Unknown(id)),
        }
    }
}

impl Batch {
    fn rows(&self, id: u32) -> usize {
        self.columns.get(&id).map_or(0, Column::rows)
    }

    fn append(&mut self, id: u32, w: u32, wide: Vec<u128>) {
        let c = self.columns.entry(id).or_insert_with(|| Column { store: if w > 64 { Store::Wide(vec![]) } else { Store::Narrow(vec![]) }, bits: vec![], counted: 0 });
        match &mut c.store {
            Store::Narrow(v) => v.extend(wide.into_iter().map(|x| x as u64)),
            Store::Wide(v) => v.extend(wide),
            Store::Elsewhere(_) => unreachable!("a value of more than 128 bits"),
        }
    }

    /// `Inputs.column`: values of the term in `n` rows. Leaves the walk where Python has to give values.
    fn work_out(&mut self, arena: &Arena, id: u32, n: usize) -> Result<(), Stop> {
        if self.rows(id) == n {
            return Ok(());
        }
        let mut stack = std::mem::take(&mut self.stack);
        stack.clear();
        stack.push(id);
        while let Some(&t) = stack.last() {
            let have = self.rows(t);
            if have == n {
                stack.pop();
                continue;
            }
            let x = arena.node(t)?;
            let before = stack.len();
            stack.extend(x.args.iter().filter(|a| self.rows(**a) < n));
            if stack.len() > before {
                continue;
            }
            if x.op == PYTHON {
                return Err(Stop::Values(t, have));
            }
            let a: Vec<&Column> = x.args.iter().map(|a| &self.columns[a]).collect();
            if let Some(new) = fast(x, &a, have) {
                match self.columns.get_mut(&t) {
                    Some(Column { store: Store::Narrow(v), .. }) => v.extend(new),
                    _ => { self.columns.insert(t, Column { store: Store::Narrow(new), bits: vec![], counted: 0 }); }
                }
            } else {
                let mut v = vec![0; a.len()];
                let new = (have..n).map(|j| {
                    for (to, from) in v.iter_mut().zip(&a) {
                        *to = from.at(j);
                    }
                    evaluate(x.op, x.w, &x.val, &x.widths, &v, &arena.tables)
                }).collect();
                self.append(t, x.w, new);
            }
            stack.pop();
        }
        self.stack = stack;
        Ok(())
    }

    /// `left` and the rows in which all of these are not 0. Stops at the first after which none is left.
    fn all(&mut self, arena: &Arena, ids: &[u32], n: usize, left: &mut [u64]) -> Result<bool, Stop> {
        for &id in ids {
            if left.iter().all(|x| *x == 0) {
                return Ok(false);
            }
            self.work_out(arena, id, n)?;
            for (l, t) in left.iter_mut().zip(self.columns.get_mut(&id).unwrap().truth()) {
                *l &= t;
            }
        }
        Ok(left.iter().any(|x| *x != 0))
    }
}

fn every(n: usize) -> Vec<u64> {
    let mut all = vec![u64::MAX; n.div_ceil(64)];
    if n % 64 > 0 {
        all[n / 64] = (1 << (n % 64)) - 1;
    }
    all
}

fn answer(r: Result<bool, Stop>, need: &mut [u64; 2]) -> i32 {
    match r {
        Ok(yes) => if yes { YES } else { NO },
        Err(Stop::Unknown(id)) => { need[0] = id as u64; UNKNOWN_TERM }
        Err(Stop::Values(id, have)) => { *need = [id as u64, have as u64]; NEED_VALUES }
    }
}

unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 { &[] } else { unsafe { std::slice::from_raw_parts(p, n) } }
}

#[unsafe(no_mangle)]
pub extern "C" fn evis_arena_new() -> *mut Arena {
    Box::into_raw(Box::default())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn evis_arena_free(a: *mut Arena) {
    drop(unsafe { Box::from_raw(a) });
}

#[unsafe(no_mangle)]
pub extern "C" fn evis_batch_new() -> *mut Batch {
    Box::into_raw(Box::default())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn evis_batch_free(b: *mut Batch) {
    drop(unsafe { Box::from_raw(b) });
}

/// Another constant table. Returns its number.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evis_table(a: &mut Arena, p: *const u8, n: usize) -> usize {
    a.tables.push(unsafe { slice(p, n) }.into());
    a.tables.len() - 1
}

/// Terms, each as: number, op, width, how many operands, how many constants, then (number, width) of each operand and
/// (low, high) of each constant. A term that is there already is not changed. Returns how many are new.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evis_push(a: &mut Arena, p: *const u64, n: usize) -> usize {
    let (mut s, before) = (unsafe { slice(p, n) }, a.nodes.len());
    while let [id, op, w, args, vals, rest @ ..] = s {
        let (mine, rest) = rest.split_at(2 * *args as usize);
        let (val, rest) = rest.split_at(2 * *vals as usize);
        s = rest;
        let id = *id as usize;
        if a.place.len() <= id {
            a.place.resize((id + 1).next_power_of_two(), 0);
        }
        if a.place[id] == 0 {
            a.nodes.push(Node {
                op: *op as u8,
                w: *w as u32,
                args: mine.chunks(2).map(|x| x[0] as u32).collect(),
                widths: mine.chunks(2).map(|x| x[1] as u32).collect(),
                val: val.chunks(2).map(|x| x[0] as u128 | (x[1] as u128) << 64).collect(),
            });
            a.place[id] = a.nodes.len() as u32;
        }
    }
    a.nodes.len() - before
}

/// Values of a `PYTHON` term from row `have` on. `hi` is null if they fit 64 bits. `elsewhere`: only if each is 0 or not. Ignored if there
/// are more or fewer rows already, so nothing is lost or doubled if Python was interrupted and starts again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evis_give(b: &mut Batch, id: u32, w: u32, have: usize, lo: *const u64, hi: *const u64, n: usize, elsewhere: i32) {
    if b.rows(id) != have {
        return;
    }
    let lo = unsafe { slice(lo, n) };
    if elsewhere != 0 {
        let c = b.columns.entry(id).or_insert_with(|| Column { store: Store::Elsewhere(vec![]), bits: vec![], counted: 0 });
        let Store::Elsewhere(v) = &mut c.store else { unreachable!() };
        v.extend(lo.iter().map(|x| *x != 0));
    } else if hi.is_null() {
        b.append(id, w, lo.iter().map(|x| *x as u128).collect());
    } else {
        b.append(id, w, lo.iter().zip(unsafe { slice(hi, n) }).map(|(l, h)| *l as u128 | (*h as u128) << 64).collect());
    }
}

/// `verify.falsified`: is there a row in which all of these hold and the goal does not?
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evis_falsified(a: &Arena, b: &mut Batch, n: usize, goal: u32, hyps: *const u32, count: usize, need: &mut [u64; 2]) -> i32 {
    let mut left = every(n);
    let r = b.work_out(a, goal, n).and_then(|()| {
        for (l, t) in left.iter_mut().zip(b.columns.get_mut(&goal).unwrap().truth()) {
            *l &= !t;
        }
        b.all(a, unsafe { slice(hyps, count) }, n, &mut left)
    });
    answer(r, need)
}

/// `Inputs.where`: the rows in which all of these hold, as bits in `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evis_where(a: &Arena, b: &mut Batch, n: usize, ids: *const u32, count: usize, out: *mut u64, need: &mut [u64; 2]) -> i32 {
    let mut left = every(n);
    let r = b.all(a, unsafe { slice(ids, count) }, n, &mut left);
    unsafe { std::ptr::copy_nonoverlapping(left.as_ptr(), out, left.len()) };
    answer(r, need)
}

/// `Inputs.column`: the values, low and high halves. Not for a term of more than 128 bits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evis_column(a: &Arena, b: &mut Batch, n: usize, id: u32, lo: *mut u64, hi: *mut u64, need: &mut [u64; 2]) -> i32 {
    let r = b.work_out(a, id, n);
    if r.is_ok() {
        let c = &b.columns[&id];
        for j in 0..n {
            let v = c.at(j);
            unsafe {
                *lo.add(j) = v as u64;
                *hi.add(j) = (v >> 64) as u64;
            }
        }
    }
    answer(r.map(|()| true), need)
}
