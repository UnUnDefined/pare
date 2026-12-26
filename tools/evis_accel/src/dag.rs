//! A term of Z3 as a flat array of nodes, operands first, each different subterm once. Whatever reads terms here starts from this: the printer below, the
//! free symbols, the proof that something is affine, and the evaluator in eval.rs. A backend that wants a circuit instead of a text can read the same array.
use crate::z3::{Op, P, Term, api, decl_name, is_app, known, op_of, parameter, text};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::rc::Rc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sort {
    Bool,
    Bv(u32),
    Array(u32, u32), // from vectors of so many bits to vectors of so many
    Other,
}

pub struct Node {
    pub ast: P,
    pub op: Op,
    pub sort: Sort,
    from: u32,
    n: u32,
    pub high: u32, // of an extraction
    pub low: u32,
}

/// Something in the term that has no place here. Whoever asked has to do it in Python.
#[derive(Debug)]
pub struct Unsupported;

#[derive(Default, Clone)]
pub struct ByPointer(u64);
impl Hasher for ByPointer {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_usize(&mut self, x: usize) {
        self.0 = (x as u64 >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(26);
    }
}
type Map<V> = HashMap<usize, V, BuildHasherDefault<ByPointer>>;

/// Grows with every term that it is told. It holds each of those, and so all of their parts: the pointers stay what they are.
pub struct Dag {
    pub ctx: P,
    pub nodes: Vec<Node>,
    args: Vec<u32>,
    at: Map<u32>,
    roots: Vec<Term>,
    seen: Vec<u32>, // for each node the last walk that was there
    walk: u32,
}

impl Dag {
    pub fn new(ctx: P) -> Dag {
        Dag { ctx, nodes: vec![], args: vec![], at: Map::default(), roots: vec![], seen: vec![], walk: 0 }
    }

    pub fn args(&self, i: u32) -> &[u32] {
        let n = &self.nodes[i as usize];
        &self.args[n.from as usize..(n.from + n.n) as usize]
    }

    fn sort(&self, a: P) -> Sort {
        let (k, ctx) = (known(), self.ctx);
        let z = &k.api;
        unsafe {
            let s = (z.Z3_get_sort)(ctx, a);
            let kind = (z.Z3_get_sort_kind)(ctx, s);
            if kind == k.bool_sort {
                return Sort::Bool;
            }
            if kind == k.bv_sort {
                return Sort::Bv((z.Z3_get_bv_sort_size)(ctx, s));
            }
            if kind == k.array_sort && (z.Z3_get_array_arity)(ctx, s) == 1 {
                let (from, to) = ((z.Z3_get_array_sort_domain)(ctx, s), (z.Z3_get_array_sort_range)(ctx, s));
                if (z.Z3_get_sort_kind)(ctx, from) == k.bv_sort && (z.Z3_get_sort_kind)(ctx, to) == k.bv_sort {
                    return Sort::Array((z.Z3_get_bv_sort_size)(ctx, from), (z.Z3_get_bv_sort_size)(ctx, to));
                }
            }
            Sort::Other
        }
    }

    /// The number of the node for this term.
    pub fn learn(&mut self, root: P) -> Result<u32, Unsupported> {
        if let Some(&i) = self.at.get(&(root as usize)) {
            return Ok(i);
        }
        let (z, ctx) = (api(), self.ctx);
        self.roots.push(unsafe { Term::new(ctx, root) });
        let mut stack = vec![(root, false)];
        while let Some((a, ready)) = stack.pop() {
            if self.at.contains_key(&(a as usize)) {
                continue;
            }
            unsafe {
                if !ready && !is_app(ctx, a) {
                    return Err(Unsupported);
                }
                let n = (z.Z3_get_app_num_args)(ctx, a);
                if !ready && n > 0 {
                    stack.push((a, true));
                    stack.extend((0..n).map(|i| ((z.Z3_get_app_arg)(ctx, a, i), false)));
                    continue;
                }
                let (from, op) = (self.args.len() as u32, op_of(ctx, a));
                for i in 0..n {
                    self.args.push(self.at[&((z.Z3_get_app_arg)(ctx, a, i) as usize)]);
                }
                let (high, low) = if op == Op::EXTRACT { (parameter(ctx, a, 0), parameter(ctx, a, 1)) } else { (0, 0) };
                self.at.insert(a as usize, self.nodes.len() as u32);
                self.nodes.push(Node { ast: a, op, sort: self.sort(a), from, n, high, low });
            }
        }
        Ok(self.at[&(root as usize)])
    }

    /// All that these are made of, each once, operands first: the order of `solver.subterms`, where of several operands the last one is looked at first.
    pub fn order(&mut self, roots: &[u32]) -> Vec<u32> {
        self.seen.resize(self.nodes.len(), 0);
        self.walk += 1;
        let (mut out, mut stack) = (vec![], roots.iter().rev().map(|&r| (r, false)).collect::<Vec<_>>());
        while let Some((i, ready)) = stack.pop() {
            if ready {
                out.push(i);
            } else if self.seen[i as usize] != self.walk {
                self.seen[i as usize] = self.walk;
                stack.push((i, true));
                let n = &self.nodes[i as usize];
                stack.extend(self.args[n.from as usize..(n.from + n.n) as usize].iter().filter(|&&a| self.seen[a as usize] != self.walk).map(|&a| (a, false)));
            }
        }
        out
    }

    /// `solver.is_constant`: a number or a truth value
    pub fn constant(&self, i: u32) -> bool {
        let n = &self.nodes[i as usize];
        matches!(n.op, Op::TRUE | Op::FALSE) || n.op == Op::BNUM && matches!(n.sort, Sort::Bv(_))
    }

    pub fn name(&self, i: u32) -> Option<Vec<u8>> {
        unsafe { decl_name(self.ctx, (api().Z3_get_app_decl)(self.ctx, self.nodes[i as usize].ast)) }
    }
}

// -- texts --------------------------------------------------------------------------------------------------------------------

/// What `Printer._learn` in solver.py says about a node: its name if it has no operands, and either its declaration or how its definition begins.
struct Said {
    name: Vec<u8>,
    line: Vec<u8>,
}

fn has_array(x: &[u8]) -> bool {
    x.windows(7).any(|x| x == b"(Array ")
}

/// `solver.Printer`, byte for byte.
pub struct Printer {
    pub dag: Dag,
    said: Vec<Option<Said>>, // None: not a term over bit vectors and arrays of them, or not with a name that is safe to write here
    heads: Map<Option<Rc<[u8]>>>, // by the declaration
    number: Vec<u32>, // of the definition of each node in the text that is written now
    pub arrays: bool, // does the text that was written last speak of arrays?
}

fn written(s: Sort) -> Option<String> {
    match s {
        Sort::Bool => Some("Bool".into()),
        Sort::Bv(w) => Some(format!("(_ BitVec {w})")),
        Sort::Array(i, e) => Some(format!("(Array (_ BitVec {i}) (_ BitVec {e}))")),
        Sort::Other => None,
    }
}

impl Printer {
    pub fn new(ctx: P) -> Printer {
        Printer { dag: Dag::new(ctx), said: vec![], heads: Map::default(), number: vec![], arrays: false }
    }

    /// An operator as SMT-LIB writes it
    fn head(&mut self, i: u32) -> Option<Rc<[u8]>> {
        let (z, ctx, n) = (api(), self.dag.ctx, &self.dag.nodes[i as usize]);
        let decl = unsafe { (z.Z3_get_app_decl)(ctx, n.ast) };
        let ite = n.op == Op::ITE;
        self.heads
            .entry(decl as usize)
            .or_insert_with(|| unsafe {
                let mut out = if ite { b"ite".to_vec() } else { decl_name(ctx, decl)? };
                let count = (z.Z3_get_decl_num_parameters)(ctx, decl);
                if count > 0 {
                    out.splice(..0, *b"(_ ");
                    for k in 0..count {
                        if (z.Z3_get_decl_parameter_kind)(ctx, decl, k) != known().int_parameter {
                            return None;
                        }
                        out.extend(format!(" {}", (z.Z3_get_decl_int_parameter)(ctx, decl, k)).bytes());
                    }
                    out.push(b')');
                }
                Some(out.into())
            })
            .clone()
    }

    fn say(&mut self, i: u32) -> Option<Said> {
        let (op, sort, ast) = { let n = &self.dag.nodes[i as usize]; (n.op, n.sort, n.ast) };
        let sort_text = written(sort)?;
        let args = self.dag.args(i);
        if !args.is_empty() {
            let on_arrays = matches!(op, Op::SELECT | Op::STORE | Op::ITE | Op::EQ | Op::DISTINCT);
            let is_array = |s: Sort| matches!(s, Sort::Array(..));
            if op == Op::UNINTERPRETED || !on_arrays && (is_array(sort) || args.iter().any(|&a| is_array(self.dag.nodes[a as usize].sort))) {
                return None;
            }
            let head = self.head(i)?;
            return Some(Said { name: vec![], line: [sort_text.as_bytes(), b" (", &head, b" "].concat() });
        }
        if op == Op::BNUM {
            let Sort::Bv(w) = sort else { return None };
            let value = unsafe { text((api().Z3_get_numeral_string)(self.dag.ctx, ast)) };
            return Some(Said { name: [b"(_ bv", &value[..], format!(" {w})").as_bytes()].concat(), line: vec![] });
        }
        let name = self.dag.name(i)?;
        if op == Op::UNINTERPRETED {
            let name = [b"|", &name[..], b"|"].concat();
            let line = [b"(declare-fun ", &name[..], b" () ", sort_text.as_bytes(), b")"].concat();
            return Some(Said { name, line });
        }
        Some(Said { name, line: vec![] })
    }

    /// Writes the definitions that the term needs, one after the other with `\n` behind each, and returns its name. Without `declare` its free symbols are used and not declared.
    pub fn lines(&mut self, root: P, declare: bool, out: &mut Vec<u8>) -> Result<Vec<u8>, Unsupported> {
        let root = self.dag.learn(root)?;
        for i in self.said.len()..self.dag.nodes.len() {
            let said = self.say(i as u32);
            self.said.push(said);
        }
        let order = self.dag.order(&[root]);
        let mut prefix = b"t".to_vec();
        for &i in &order {
            if self.said[i as usize].is_none() {
                return Err(Unsupported);
            }
        }
        let taken = |prefix: &[u8]| {
            order.iter().any(|&i| {
                let name = &self.said[i as usize].as_ref().unwrap().name;
                name.len() > prefix.len() + 2 && name[0] == b'|' && name[1..].starts_with(prefix) && name[1 + prefix.len()..name.len() - 1].iter().all(u8::is_ascii_digit)
            })
        };
        while taken(&prefix) {
            prefix.push(b'_'); // |t0| and t0 are one name
        }
        self.arrays = false;
        self.number.resize(self.dag.nodes.len(), 0);
        let number = &mut self.number;
        let mut made = 0u32;
        let digits = |n: u32, out: &mut Vec<u8>| {
            out.extend(&prefix);
            out.extend(n.to_string().bytes());
        };
        for &i in &order {
            let said = self.said[i as usize].as_ref().unwrap();
            let args = self.dag.args(i);
            if args.is_empty() {
                if declare && !said.line.is_empty() {
                    self.arrays |= has_array(&said.line);
                    out.extend(&said.line);
                    out.push(b'\n');
                }
                continue;
            }
            number[i as usize] = made;
            self.arrays |= matches!(self.dag.nodes[i as usize].sort, Sort::Array(..));
            out.extend(b"(define-fun ");
            digits(made, out);
            out.extend(b" () ");
            out.extend(&said.line);
            for (k, &a) in args.iter().enumerate() {
                if k > 0 {
                    out.push(b' ');
                }
                if self.dag.args(a).is_empty() { out.extend(&self.said[a as usize].as_ref().unwrap().name) } else { digits(number[a as usize], out) }
            }
            out.extend(b"))\n");
            made += 1;
        }
        if self.dag.args(root).is_empty() {
            return Ok(self.said[root as usize].as_ref().unwrap().name.clone());
        }
        let mut name = vec![];
        digits(number[root as usize], &mut name);
        Ok(name)
    }

    /// `Printer.query`: the claim that `bad` holds, as a whole text
    pub fn query(&mut self, bad: P) -> Result<Vec<u8>, Unsupported> {
        let mut lines = vec![];
        let name = self.lines(bad, true, &mut lines)?;
        // an array is a symbol or made from one, and the declaration of that one says so. `solver.Printer` looks for these very letters
        let logic: &[u8] = if self.arrays { b"(set-logic QF_ABV)\n" } else { b"(set-logic QF_BV)\n" };
        Ok([logic, &lines, b"(assert ", &name, b")\n(check-sat)\n"].concat())
    }
}

// -- identities over GF(2) ----------------------------------------------------------------------------------------------------

pub enum Affine {
    Texts(Vec<(usize, Vec<u8>)>), // (the first input bit of the group / 8, the question)
    Refused(String),
}

/// `inductive.require_affine` and then `inductive.affine_queries` on the same term, with the same words when something is refused.
pub fn affine(ctx: P, term: P, group: usize) -> Result<Affine, Unsupported> {
    let mut p = Printer::new(ctx);
    let root = p.dag.learn(term)?;
    let order = p.dag.order(&[root]);
    let dag = &p.dag;
    let mut live = vec![false; dag.nodes.len()]; // does it have a symbol in it?
    for &i in &order {
        let args = dag.args(i);
        live[i as usize] = if args.is_empty() { !dag.constant(i) } else { args.iter().any(|&a| live[a as usize]) };
    }
    let one = |i: u32| match dag.nodes[i as usize].sort {
        Sort::Bv(w) if dag.constant(i) => unsafe { let v = crate::z3::value(ctx, dag.nodes[i as usize].ast, w); v[0] == 1 && v[1..].iter().all(|&x| x == 0) },
        _ => false,
    };
    for &i in &order {
        let (n, args) = (&dag.nodes[i as usize], dag.args(i));
        if args.is_empty() || !live[i as usize] {
            continue;
        }
        let alive = args.iter().filter(|&&a| live[a as usize]).count();
        let ok = match n.op {
            Op::BXOR | Op::BNOT | Op::CONCAT | Op::EXTRACT | Op::ZERO_EXT | Op::SIGN_EXT => true,
            Op::BAND => alive == 1,
            Op::BSHL | Op::BLSHR | Op::BASHR => !live[args[1] as usize],
            Op::BADD => args.len() == 2 && args[0] == args[1], // x + x is a shift
            Op::BNEG => dag.nodes[args[0] as usize].op == Op::BAND && dag.args(args[0]).iter().any(|&a| one(a)), // -(x & 1) copies one bit everywhere
            Op::EQ => alive == 1 && dag.nodes[args[0] as usize].sort == Sort::Bv(1), // one bit against a constant
            Op::ITE => alive == 1 && live[args[0] as usize], // ... choosing between two constants
            _ => false,
        };
        if !ok {
            return Ok(Affine::Refused(format!("non-GF(2)-linear operation {}", String::from_utf8(dag.name(i).ok_or(Unsupported)?).unwrap())));
        }
    }
    let mut used: std::collections::BTreeMap<Vec<u8>, (u32, std::collections::BTreeSet<u32>)> = Default::default(); // symbol -> (bits, bytes of it that are read)
    for &i in &order {
        for &leaf in dag.args(i) {
            if !dag.args(leaf).is_empty() || dag.constant(leaf) {
                continue;
            }
            let Sort::Bv(w) = dag.nodes[leaf as usize].sort else { return Ok(Affine::Refused("a symbol is not whole bytes".into())) };
            if w % 8 != 0 {
                return Ok(Affine::Refused("a symbol is not whole bytes".into()));
            }
            let n = &dag.nodes[i as usize];
            let (hi, lo) = if n.op == Op::EXTRACT { (n.high, n.low) } else { (w - 1, 0) };
            let entry = used.entry(dag.name(leaf).ok_or(Unsupported)?).or_default();
            entry.0 = w;
            entry.1.extend(lo / 8..hi / 8 + 1);
        }
    }
    let Sort::Bv(bits) = dag.nodes[root as usize].sort else { return Err(Unsupported) };
    let mut body = vec![];
    let value = p.lines(term, false, &mut body)?;
    body.extend([b"(assert (distinct ", &value[..], format!(" (_ bv0 {bits})))").as_bytes()].concat());
    let inputs: Vec<(&[u8], u32)> = used.iter().flat_map(|(name, (_, bytes))| bytes.iter().map(move |&k| (&name[..], k))).collect();
    let mut out = vec![];
    for start in (0..inputs.len().max(1)).step_by(group / 8) {
        let chosen: HashMap<(&[u8], u32), usize> = inputs.iter().skip(start).take(group / 8).enumerate().map(|(at, &key)| (key, 8 * at)).collect();
        let width = (8 * chosen.len()).max(8);
        let mut text = format!("(set-logic QF_BV)\n(declare-fun s () (_ BitVec {width}))\n(define-fun hot () (_ BitVec {width}) (bvshl (_ bv1 {width}) s))\n").into_bytes();
        for (name, (w, _)) in &used {
            text.extend([b"(define-fun |", &name[..], format!("| () (_ BitVec {w}) ").as_bytes()].concat());
            let many = w / 8 > 1;
            text.extend(if many { &b"(concat "[..] } else { b"" });
            for k in (0..w / 8).rev() {
                match chosen.get(&(&name[..], k)) {
                    Some(at) => text.extend(format!("((_ extract {} {at}) hot)", at + 7).bytes()),
                    None => text.extend(b"(_ bv0 8)"),
                }
                if k > 0 {
                    text.push(b' ');
                }
            }
            text.extend(if many { &b"))\n"[..] } else { b")\n" });
        }
        text.extend(&body);
        out.push((start, text));
    }
    Ok(Affine::Texts(out))
}

// -- free symbols -------------------------------------------------------------------------------------------------------------

/// The free symbols of terms, a number for each different set. Set 0 is the empty one.
pub struct Symbols {
    pub dag: Dag,
    of: Vec<u32>, // for each node its set
    pub names: Vec<Vec<u8>>,
    numbers: HashMap<Vec<u8>, u32>,
    pub sets: Vec<Vec<u32>>, // in order
    known: HashMap<Vec<u32>, u32>,
    joined: HashMap<(u32, u32), u32>,
}

impl Symbols {
    pub fn new(ctx: P) -> Symbols {
        Symbols { dag: Dag::new(ctx), of: vec![], names: vec![], numbers: HashMap::new(), sets: vec![vec![]], known: HashMap::from([(vec![], 0)]), joined: HashMap::new() }
    }

    fn set(&mut self, names: Vec<u32>) -> u32 {
        if let Some(&i) = self.known.get(&names) {
            return i;
        }
        let new = self.sets.len() as u32;
        self.sets.push(names.clone());
        self.known.insert(names, new);
        new
    }

    fn join(&mut self, a: u32, b: u32) -> u32 {
        if a == b || b == 0 {
            return a;
        }
        if a == 0 {
            return b;
        }
        if let Some(&i) = self.joined.get(&(a.min(b), a.max(b))) {
            return i;
        }
        let mut names = [&self.sets[a as usize][..], &self.sets[b as usize]].concat();
        names.sort_unstable();
        names.dedup();
        let i = self.set(names);
        self.joined.insert((a.min(b), a.max(b)), i);
        i
    }

    pub fn ask(&mut self, root: P) -> Result<u32, Unsupported> {
        let root = self.dag.learn(root)?;
        for i in self.of.len() as u32..self.dag.nodes.len() as u32 {
            let args = self.dag.args(i).to_vec();
            let mine = if !args.is_empty() {
                args.iter().fold(0, |s, &a| self.join(s, self.of[a as usize]))
            } else if self.dag.constant(i) {
                0
            } else {
                let name = self.dag.name(i).ok_or(Unsupported)?;
                let next = self.numbers.len() as u32;
                let k = *self.numbers.entry(name.clone()).or_insert(next);
                if k == next {
                    self.names.push(name);
                }
                self.set(vec![k])
            };
            self.of.push(mine);
        }
        Ok(self.of[root as usize])
    }
}
