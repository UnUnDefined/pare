//! `pare.region_contract.v2` as typed data. Everything the evaluator relies on is checked here: references
//! point at nodes that exist, operands come first, and widths fit the operators (schema.py, `check_nodes`).
use super::json::Value;
use super::wide::U256;
use std::collections::{BTreeMap, HashSet};

pub const REGION: &str = "pare.region_contract.v2";
pub const SUMMARY: &str = "pare.process_summary.v1";
pub const POST_OPT: &str = "pare.llvm_post_opt.v1";

macro_rules! operators {
    ($($shape:ident { $($name:ident $text:literal)* })*) => {
        #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
        pub enum Op { $($($name,)*)* }

        impl Op {
            #[cfg(test)]
            pub const ALL: &[Op] = &[$($(Op::$name,)*)*];

            pub fn named(s: &[u8]) -> Option<Op> {
                $($(const $name: &[u8] = $text.as_bytes();)*)*
                match s {
                    $($($name => Some(Op::$name),)*)*
                    _ => None,
                }
            }

            pub fn name(self) -> &'static str {
                match self { $($(Op::$name => $text,)*)* }
            }

            pub fn shape(self) -> Shape {
                match self { $($(Op::$name)|* => Shape::$shape,)* }
            }
        }
    };
}

/// What the operands of an operator look like, with W the width of the result.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shape {
    Leaf,
    Unary,   // W -> W
    Resize,  // any width -> W
    Binary,  // W, W -> W
    Compare, // two of one width -> 1
    Funnel,  // W, W, W -> W
    Choice,  // 1, W, W -> W
    Crc,     // 32, any -> 32
}

#[allow(non_upper_case_globals)]
mod ops {
    use super::Shape;
    operators! {
        Leaf { Const "const" Livein "livein" Phi "phi" Load "load" Iter "iter" Global "global" Undef "undef" Arg "arg" Opaque "opaque" Oload "oload"
               Loopout "loopout" Exit "exit" MemResult "mem_result" CallExit "call_exit" CallOut "call_out" Float "float" }
        Unary { Abs "abs" Ctpop "ctpop" Ctlz "ctlz" Cttz "cttz" Bswap "bswap" Bitreverse "bitreverse" Freeze "freeze" Not "not" }
        Resize { Zext "zext" Sext "sext" Trunc "trunc" }
        Binary { Add "add" Sub "sub" Mul "mul" Udiv "udiv" Sdiv "sdiv" Urem "urem" Srem "srem" Shl "shl" Lshr "lshr" Ashr "ashr" And "and" Or "or" Xor "xor"
                 Umin "umin" Umax "umax" Smin "smin" Smax "smax" UaddSat "uadd_sat" UsubSat "usub_sat" SaddSat "sadd_sat" SsubSat "ssub_sat"
                 UshlSat "ushl_sat" SshlSat "sshl_sat" Gep "gep" }
        Compare { Eq "eq" Ne "ne" Ult "ult" Ule "ule" Ugt "ugt" Uge "uge" Slt "slt" Sle "sle" Sgt "sgt" Sge "sge"
                  UaddOv "uadd_ov" UsubOv "usub_ov" UmulOv "umul_ov" SaddOv "sadd_ov" SsubOv "ssub_ov" SmulOv "smul_ov" }
        Funnel { Fshl "fshl" Fshr "fshr" }
        Choice { Ite "ite" }
        Crc { Crc32c "crc32c" }
    }
}
pub use ops::Op;

impl Op {
    pub fn arity(self) -> usize {
        match self.shape() {
            Shape::Leaf => 0,
            Shape::Unary | Shape::Resize => 1,
            Shape::Binary | Shape::Compare | Shape::Crc => 2,
            Shape::Funnel | Shape::Choice => 3,
        }
    }

    /// Costs nothing on the machine, so it does not count as an operation (isa_cover.FREE).
    pub fn free(self) -> bool {
        matches!(self, Op::Zext | Op::Sext | Op::Trunc | Op::Freeze)
    }
}

/// The operators on floating-point numbers (schema.IEEE). Here, as for the checker, the result of one can be
/// any number: a leaf of its own, with the kind `Float` and the number of the node.
fn ieee(s: &[u8]) -> bool {
    const ALL: &str = " fadd fsub fmul fdiv frem minnum maxnum minimum maximum minimumnum maximumnum copysign fneg fabs sqrt \
        ffloor fceil ftrunc fround froundeven sitofp uitofp fptosi fptoui fptosi_sat fptoui_sat fpext fptrunc fma fmuladd fcmp ";
    ALL.split(' ').any(|x| !x.is_empty() && x.as_bytes() == s)
}

/// Flags that make a result poison when they do not hold. Others say nothing the scanner uses.
pub mod flag {
    pub const NUW: u8 = 1;
    pub const NSW: u8 = 2; // on a gep: inbounds or nusw, which mean the same here
    pub const DISJOINT: u8 = 4;
    pub const NNEG: u8 = 8;
}

#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub op: Op,
    pub w: u16,
    pub flags: u8,
    /// Which one, for a leaf. For a constant: its place in `Region::constants`.
    pub x: u32,
    args: [u32; 3],
}

impl Node {
    pub fn args(&self) -> &[u32] {
        &self.args[..self.op.arity()]
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Load,
    Store,
    CopyDisjoint,
    CopyOverlap,
    Fill,
    Compare,
    Find,
    LoopCall,
    FnCall,
}

#[derive(Debug)]
pub struct Effect {
    pub kind: Kind,
    pub guard: u32,
    /// What a load, comparison or search gives, or what a store writes.
    pub value: Option<u32>,
    /// Address or addresses, then the length, for whatever is not a call.
    pub places: Vec<u32>,
    pub bytes: u32,
    /// The offset in a table whose contents are known, and which table.
    pub table: Option<(u32, u32)>,
    /// All nodes the effect uses (isa_cover._live).
    pub uses: Vec<u32>,
    pub target: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Leaves {
    Normal,
    Return,
    Panic,
    Fallback,
}

#[derive(Debug)]
pub struct Exit {
    pub cond: u32,
    pub leaves: Leaves,
    pub values: Vec<u32>,
    pub live_outs: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
pub struct Phi {
    pub node: u32,
    pub init: u32,
    pub next: u32,
    pub affine: Option<(u32, u32)>,
}

/// What is known about an argument or a live-in: lo <= x < hi, and x != 0.
#[derive(Debug, Clone, Copy, Default)]
pub struct Fact {
    pub range: Option<(U256, U256)>,
    pub nonnull: bool,
}

#[derive(Debug, Default)]
pub struct Region {
    pub is_loop: bool,
    pub nodes: Vec<Node>,
    /// The operands of each floating-point operation, by node.
    pub floats: BTreeMap<u32, Vec<u32>>,
    pub constants: Vec<U256>,
    pub effects: Vec<Effect>,
    pub exits: Vec<Exit>,
    pub phis: Vec<Phi>,
    pub live_ins: Vec<(u32, Option<u32>, Fact)>, // node, the node it stands for, what is known
    pub args: Vec<Fact>,
    /// Upper bounds on the number of finished turns.
    pub counts: Vec<u32>,
    pub entry: Vec<u32>,
    pub no_poison: Vec<(u32, u32)>,
    pub assumes: Vec<(u32, u32)>,
    pub backedge: Option<u32>,
    pub tables: Vec<Option<Vec<u8>>>,
}

pub type Fail = String;

fn field<'a>(v: Value<'a>, key: &str) -> Result<Value<'a>, Fail> {
    v.get(key).ok_or_else(|| format!("no field {key}"))
}

fn optional_array<'a>(v: Option<Value<'a>>) -> Result<impl Iterator<Item = Value<'a>>, Fail> {
    Ok(v.map(Value::array).transpose()?.into_iter().flatten())
}

fn yes(v: Value, key: &str) -> bool {
    v.get(key).and_then(Value::truth) == Some(true)
}

fn unhex(s: &[u8]) -> Option<Vec<u8>> {
    let digit = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    if s.len() % 2 == 1 {
        return None;
    }
    s.chunks(2)
        .map(|p| Some(digit(p[0])? << 4 | digit(p[1])?))
        .collect()
}

struct Checker {
    count: u32,
}

impl Checker {
    fn node(&self, v: Value, what: &str) -> Result<u32, Fail> {
        v.index()
            .filter(|&n| n < self.count)
            .ok_or_else(|| format!("{what}: no such node"))
    }

    fn at(&self, v: Value, key: &str) -> Result<u32, Fail> {
        self.node(field(v, key)?, key)
    }

    fn list(&self, v: Value, key: &str) -> Result<Vec<u32>, Fail> {
        field(v, key)?.array()?.map(|x| self.node(x, key)).collect()
    }

    fn pairs(&self, v: Value, key: &str) -> Result<Vec<(u32, u32)>, Fail> {
        let pair = |x: Value| {
            let mut it = x.array()?;
            let a = self.node(it.next().ok_or("half a pair")?, key)?;
            let b = self.node(it.next().ok_or("half a pair")?, key)?;
            if it.next().is_some() {
                return Err(format!("{key}: expected a pair"));
            }
            Ok((a, b))
        };
        field(v, key)?.array()?.map(pair).collect()
    }
}

fn read_node(
    v: Value,
    i: usize,
    before: &[Node],
    constants: &mut Vec<U256>,
    floats: &mut BTreeMap<u32, Vec<u32>>,
) -> Result<Node, Fail> {
    let bad = |why: &str| format!("node {i}: {why}");
    let (mut op, mut w, mut x, mut value) = (None, None, None, None);
    // Like get() and canonical(), decode keys and use the last occurrence.
    let (mut operands, mut attributes) = (None, None);
    for (k, v) in v.fields() {
        match k.text().as_deref() {
            Some("op") => op = v.text(),
            Some("w") => w = v.index().filter(|w| (1..=256).contains(w)),
            Some("x") => x = Some(v),
            Some("v") => value = v.wide(),
            Some("a") => operands = Some(v),
            Some("f") => attributes = Some(v),
            _ => (),
        }
    }
    let name = op.ok_or_else(|| bad("operator"))?;
    let op = if ieee(name.as_bytes()) {
        Op::Float
    } else {
        Op::named(name.as_bytes())
            .filter(|&op| op != Op::Float)
            .ok_or_else(|| bad("operator"))?
    };
    let w = w.ok_or_else(|| bad("width"))?;
    let mut x = x
        .map(|v| v.index().ok_or_else(|| bad("index")))
        .transpose()?;
    let (mut args, mut given, mut flags) = ([0u32; 3], 0, 0u8);
    for a in optional_array(operands)? {
        let a = a
            .index()
            .filter(|&a| (a as usize) < i)
            .ok_or_else(|| bad("forward or missing reference"))?;
        *args
            .get_mut(given)
            .ok_or_else(|| bad("too many operands"))? = a;
        given += 1;
    }
    for f in optional_array(attributes)? {
        flags |= match f.text().as_deref().ok_or_else(|| bad("flag"))? {
            "nuw" => flag::NUW,
            "nsw" | "inbounds" | "nusw" => flag::NSW,
            "disjoint" => flag::DISJOINT,
            "nneg" => flag::NNEG,
            _ => 0,
        };
    }
    if op == Op::Float {
        floats.insert(i as u32, args[..given].to_vec());
        (args, given, x) = ([0; 3], 0, Some(i as u32));
    }
    if given != op.arity() {
        return Err(bad("number of operands"));
    }
    if op == Op::Const {
        let value = value
            .filter(|v| v.bits() <= w)
            .ok_or_else(|| bad("constant"))?;
        x = Some(constants.len() as u32);
        constants.push(value);
    }
    let node = Node {
        op,
        w: w as u16,
        flags,
        x: x.unwrap_or(0),
        args,
    };
    check_widths(&node, |k| before[args[k] as usize].w).map_err(bad)?;
    Ok(node)
}

/// The operands fit the operator, as in schema.check_operator.
fn check_widths(n: &Node, of: impl Fn(usize) -> u16) -> Result<(), &'static str> {
    let ok = match n.op.shape() {
        Shape::Leaf => true,
        Shape::Unary => of(0) == n.w && (n.op != Op::Bswap || n.w.is_multiple_of(8)),
        Shape::Resize if n.op == Op::Trunc => of(0) > n.w,
        Shape::Resize => of(0) < n.w,
        Shape::Binary => of(0) == n.w && of(1) == n.w,
        Shape::Compare => n.w == 1 && of(0) == of(1),
        Shape::Funnel => of(0) == n.w && of(1) == n.w && of(2) == n.w,
        Shape::Choice => of(0) == 1 && of(1) == n.w && of(2) == n.w,
        Shape::Crc => n.w == 32 && of(0) == 32 && matches!(of(1), 8 | 16 | 32 | 64),
    };
    if ok {
        Ok(())
    } else {
        Err("operand widths")
    }
}

fn fact(v: Value) -> Result<Fact, Fail> {
    if !v.is_object() {
        return Err("expected argument facts".into());
    }
    let range = match v.get("range") {
        None => None,
        Some(r) => {
            let mut it = r.array()?.map(Value::wide);
            match (it.next().flatten(), it.next().flatten()) {
                (Some(lo), Some(hi)) if it.next().is_none() => Some((lo, hi)),
                _ => return Err("range".into()),
            }
        }
    };
    Ok(Fact {
        range,
        nonnull: v
            .get("nonnull")
            .map(|n| n.truth().ok_or("nonnull"))
            .transpose()?
            .unwrap_or(false),
    })
}

fn read_effect(
    v: Value,
    range: Value,
    k: &Checker,
    tables: &[Option<Vec<u8>>],
    nodes: &[Node],
) -> Result<Effect, Fail> {
    let kind = match field(v, "kind")?
        .text()
        .ok_or("expected string")?
        .as_bytes()
    {
        b"load" => Kind::Load,
        b"store" => Kind::Store,
        b"bulk_copy_disjoint" => Kind::CopyDisjoint,
        b"bulk_copy_overlap" => Kind::CopyOverlap,
        b"bulk_fill" => Kind::Fill,
        b"mem_compare" => Kind::Compare,
        b"mem_find" => Kind::Find,
        b"loop_call" => Kind::LoopCall,
        b"fn_call" => Kind::FnCall,
        _ => return Err("unknown effect".into()),
    };
    let mut e = Effect {
        kind,
        guard: k.at(v, "guard")?,
        value: None,
        places: vec![],
        bytes: 0,
        table: None,
        uses: vec![],
        target: None,
    };
    let places: &[&str] = match kind {
        Kind::Load | Kind::Store => &["addr"],
        Kind::CopyDisjoint | Kind::CopyOverlap => &["dst", "src", "len"],
        Kind::Fill => &["dst", "len"],
        Kind::Compare => &["lhs", "rhs", "len"],
        Kind::Find => &["ptr", "len"],
        Kind::LoopCall | Kind::FnCall => &[],
    };
    for p in places {
        e.places.push(k.at(v, p)?);
    }
    if matches!(kind, Kind::Load | Kind::Store | Kind::Compare | Kind::Find) {
        e.value = Some(k.at(v, "value")?);
    }
    if matches!(kind, Kind::Load | Kind::Store) {
        e.bytes = field(v, "bytes")?
            .index()
            .filter(|n| (1..=32).contains(n))
            .ok_or("access size")?;
        if nodes[e.value.unwrap_or(0) as usize].w as u32 != 8 * e.bytes {
            return Err("access of another width".into());
        }
    }
    if kind == Kind::Load && range.get("kind").is_some_and(|r| r.is("lut")) {
        let global = field(v, "global")?.index().ok_or("table")?;
        if tables.get(global as usize).ok_or("table")?.is_some() {
            e.table = Some((k.at(v, "object_offset")?, global));
        }
    }
    e.uses = [e.guard]
        .into_iter()
        .chain(e.value)
        .chain(e.places.iter().copied())
        .collect();
    if matches!(kind, Kind::Fill | Kind::Find) {
        e.uses.push(k.at(v, "val")?);
    }
    if matches!(kind, Kind::LoopCall | Kind::FnCall) {
        e.uses.extend(k.list(v, "args")?);
        let name = field(
            v,
            if kind == Kind::LoopCall {
                "child"
            } else {
                "callee"
            },
        )?;
        e.target = Some(name.text().ok_or("call without a target")?.into_owned());
    }
    Ok(e)
}

impl Region {
    /// A contract that claims to be complete, as typed data.
    pub fn read(c: Value) -> Result<Region, Fail> {
        let is_loop = match field(c, "kind")?
            .text()
            .ok_or("expected string")?
            .as_bytes()
        {
            b"loop" => true,
            b"acyclic_function" | b"function" | b"straight_block" => false,
            _ => return Err("unknown kind of region".into()),
        };
        let mut r = Region {
            is_loop,
            ..Region::default()
        };
        let body = field(c, "body")?;
        for (i, v) in field(body, "nodes")?.array()?.enumerate() {
            let n = read_node(v, i, &r.nodes, &mut r.constants, &mut r.floats)?;
            r.nodes.push(n);
        }
        let k = Checker {
            count: r.nodes.len() as u32,
        };
        for g in field(c, "globals")?.array()? {
            let bytes = field(g, "bytes")?;
            r.tables.push(if bytes.is_null() {
                None
            } else {
                Some(unhex(bytes.text().ok_or("table bytes")?.as_bytes()).ok_or("table bytes")?)
            });
        }
        let ranges = field(field(c, "footprint")?, "ranges")?;
        let mut ranges = ranges.array()?;
        for e in field(c, "effects")?.array()? {
            let range = ranges
                .next()
                .ok_or("footprint does not cover every effect")?;
            r.effects
                .push(read_effect(e, range, &k, &r.tables, &r.nodes)?);
        }
        for x in field(c, "exits")?.array()? {
            let leaves = match field(x, "target_kind")?
                .text()
                .ok_or("expected string")?
                .as_bytes()
            {
                b"normal" => Leaves::Normal,
                b"return" => Leaves::Return,
                b"noreturn_panic" => Leaves::Panic,
                b"fallback" => Leaves::Fallback,
                _ => return Err("exit target".into()),
            };
            let values = if x.get("values").is_some() {
                k.list(x, "values")?
            } else {
                vec![]
            };
            let mut live_outs = vec![];
            for some in optional_array(x.get("live_outs"))? {
                for n in some.array()? {
                    live_outs.push(k.node(n, "live_outs")?);
                }
            }
            r.exits.push(Exit {
                cond: k.at(x, "cond")?,
                leaves,
                values,
                live_outs,
            });
        }
        for p in optional_array(body.get("phis"))? {
            let affine = match field(p, "affine")? {
                a if a.is_null() => None,
                a => Some((k.at(a, "start")?, k.at(a, "step")?)),
            };
            r.phis.push(Phi {
                node: k.at(p, "node")?,
                init: k.at(p, "init")?,
                next: k.at(p, "next")?,
                affine,
            });
        }
        for v in optional_array(c.get("live_ins"))? {
            let def = field(v, "def")?;
            let def = if def.is_null() {
                None
            } else {
                Some(k.node(def, "def")?)
            };
            r.live_ins.push((k.at(v, "node")?, def, fact(v)?));
        }
        let function = c.get("function");
        let args = match c.get("args") {
            Some(a) if a.array()?.next().is_some() => Some(a),
            _ => function.and_then(|f| f.get("args")),
        };
        for a in optional_array(args)? {
            r.args.push(fact(a)?);
        }
        r.entry = k.list(body, "entry_conditions")?;
        r.no_poison = k.pairs(body, "no_poison_facts")?;
        r.assumes = k.pairs(body, "assumes")?;
        if is_loop {
            r.backedge = Some(k.at(body, "backedge")?);
            for x in field(field(c, "trip")?, "counted_exits")?.array()? {
                if field(x, "requires")?.is_null() {
                    r.counts.push(k.at(x, "count")?);
                }
            }
            if let Some(f) = function.filter(|f| yes(*f, "complete")) {
                r.entry.extend(
                    f.get("enter")
                        .filter(|n| !n.is_null())
                        .map(|n| k.node(n, "enter"))
                        .transpose()?,
                );
            }
        }
        r.check()?;
        Ok(r)
    }

    /// Leaves name things that exist, conditions have one bit, and phis agree on their width.
    fn check(&self) -> Result<(), Fail> {
        let w = |n: u32| self.nodes[n as usize].w;
        let mut undefined = HashSet::new();
        for (i, n) in self.nodes.iter().enumerate() {
            if n.op == Op::Undef && !undefined.insert(n.x) {
                return Err(format!("node {i}: two undefined values in one"));
            }
            let most = match n.op {
                Op::Livein => self.live_ins.len(),
                Op::Phi => self.phis.len(),
                Op::Load | Op::MemResult => self.effects.len(),
                Op::Global => self.tables.len(),
                _ => continue,
            };
            if n.x as usize >= most {
                return Err(format!("node {i}: dangling {}", n.op.name()));
            }
            let fits = match n.op {
                Op::Livein => w(self.live_ins[n.x as usize].0) == n.w,
                Op::Phi => w(self.phis[n.x as usize].node) == n.w,
                Op::Load => {
                    self.effects[n.x as usize].kind == Kind::Load
                        && self.effects[n.x as usize].bytes * 8 == n.w as u32
                }
                _ => true,
            };
            if !fits {
                return Err(format!("node {i}: {} of another width", n.op.name()));
            }
        }
        for (i, &(node, def, _)) in self.live_ins.iter().enumerate() {
            let n = self.nodes[node as usize];
            if n.op != Op::Livein || n.x as usize != i || def.is_some_and(|d| w(d) != n.w) {
                return Err("inconsistent live-in".into());
            }
        }
        for (i, p) in self.phis.iter().enumerate() {
            let n = self.nodes[p.node as usize];
            if n.op != Op::Phi || n.x as usize != i {
                return Err("inconsistent phi".into());
            }
            if n.w != w(p.init)
                || n.w != w(p.next)
                || p.affine.is_some_and(|(a, b)| w(a) != n.w || w(b) != n.w)
            {
                return Err("carried value of changing width".into());
            }
        }
        let conditions = self
            .exits
            .iter()
            .map(|x| x.cond)
            .chain(self.effects.iter().map(|e| e.guard))
            .chain(self.entry.iter().copied())
            .chain(self.backedge);
        let conditions = conditions
            .chain(self.no_poison.iter().map(|p| p.1))
            .chain(self.assumes.iter().flat_map(|p| [p.0, p.1]));
        if conditions.into_iter().any(|n| w(n) != 1) {
            return Err("a condition of more than one bit".into());
        }
        if self
            .effects
            .iter()
            .flat_map(|e| &e.places)
            .any(|&n| w(n) > 64)
        {
            return Err("an address of more than 64 bits".into());
        }
        Ok(())
    }

    /// The table node n is loaded from, as (offset node, bytes per entry, table).
    pub fn table_of(&self, n: &Node) -> Option<(u32, u32, u32)> {
        let e = (n.op == Op::Load).then(|| &self.effects[n.x as usize])?;
        e.table.map(|(offset, table)| (offset, e.bytes, table))
    }

    /// Nodes the turn or function actually uses, for its results, its effects and its decisions.
    pub fn live(&self) -> Vec<bool> {
        let mut seen = vec![false; self.nodes.len()];
        let mut stack: Vec<u32> = self
            .phis
            .iter()
            .filter(|p| p.affine.is_none())
            .map(|p| p.next)
            .collect();
        for x in &self.exits {
            stack.push(x.cond);
            stack.extend(x.values.iter().chain(&x.live_outs));
        }
        stack.extend(self.effects.iter().flat_map(|e| &e.uses));
        while let Some(n) = stack.pop() {
            if !std::mem::replace(&mut seen[n as usize], true) {
                stack.extend(self.nodes[n as usize].args());
                stack.extend(self.floats.get(&n).into_iter().flatten());
            }
        }
        seen
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::json::{parse, Tape};
    use super::*;

    /// A function without loops or effects that returns the last node, for tests.
    pub fn function(nodes: &str, args: &str) -> String {
        let last = nodes.matches("\"op\"").count() - 1;
        format!(
            r#"{{"schema":"pare.region_contract.v2","kind":"acyclic_function","contract_complete":true,"region_mode":"full","args":[{args}],"effects":[],"footprint":{{"ranges":[]}},
            "exits":[{{"cond":0,"target_kind":"return","values":[{last}]}}],"globals":[],"unaccounted":[],
            "body":{{"nodes":[{{"op":"const","w":1,"v":"1"}},{nodes}],"no_poison_facts":[],"assumes":[],"entry_conditions":[],"opaque":[]}},"metadata":{{"region_id":"r","module":"m","function":"f"}}}}"#,
            last = last + 1
        )
    }

    pub fn region(text: &str) -> Result<Region, Fail> {
        let mut tape = Tape::default();
        Region::read(parse(text.as_bytes(), &mut tape).map_err(|e| e.to_string())?)
    }

    #[test]
    fn reads_and_refuses() {
        let r = region(&function(
            r#"{"op":"arg","w":8,"x":0},{"op":"zext","w":32,"a":[1],"f":["nneg"]}"#,
            r#"{"w":8,"range":["1","9"],"nonnull":true}"#,
        ))
        .unwrap();
        assert_eq!(
            (
                r.nodes.len(),
                r.nodes[2].op,
                r.nodes[2].args(),
                r.nodes[2].flags
            ),
            (3, Op::Zext, &[1][..], flag::NNEG)
        );
        assert_eq!(r.args[0].range, Some((U256::from(1u64), U256::from(9u64))));
        assert_eq!(r.live(), [true, true, true]);
        for bad in [
            r#"{"op":"arg","w":8,"x":0},{"op":"zext","w":8,"a":[1]}"#,
            r#"{"op":"arg","w":8,"x":0},{"op":"add","w":8,"a":[1,2]}"#,
            r#"{"op":"arg","w":8,"x":0},{"op":"add","w":8,"a":[1]}"#,
            r#"{"op":"arg","w":8,"x":0},{"op":"frob","w":8,"a":[1]}"#,
            r#"{"op":"arg","w":0,"x":0}"#,
            r#"{"op":"arg","w":257,"x":0}"#,
            r#"{"op":"const","w":4,"v":"16"}"#,
            r#"{"op":"phi","w":4,"x":0}"#,
            r#"{"op":"arg","w":4,"x":0},{"op":"bswap","w":4,"a":[1]}"#,
        ] {
            assert!(region(&function(bad, "")).is_err(), "{bad}");
        }
        assert!(region("{}").is_err() && region("[]").is_err());
    }

    #[test]
    fn undefined_values_floats_and_pieces() {
        // The operand of the float is used, its result can be anything.
        let nodes = r#"{"op":"arg","w":32,"x":0},{"op":"add","w":32,"a":[1,1]},{"op":"fadd","w":32,"a":[2,2],"fmf":[]},{"op":"undef","w":32,"x":0},{"op":"undef","w":32,"x":1},{"op":"xor","w":32,"a":[3,4]}"#;
        let r =
            region(&function(nodes, "{}").replace("acyclic_function", "straight_block")).unwrap();
        assert!(!r.is_loop);
        assert_eq!(
            (r.nodes[3].op, r.nodes[3].x, r.nodes[3].args()),
            (Op::Float, 3, &[][..])
        );
        assert_eq!(r.live(), [true, true, true, true, true, false, true]);
        for bad in [
            r#"{"op":"undef","w":8,"x":3},{"op":"undef","w":8,"x":3}"#,
            r#"{"op":"float","w":8,"x":3}"#,
            r#"{"op":"fadd","w":32,"a":[7,1]}"#,
        ] {
            assert!(region(&function(bad, "")).is_err(), "{bad}");
        }
    }

    #[test]
    fn names() {
        for &op in Op::ALL {
            assert_eq!(Op::named(op.name().as_bytes()), Some(op));
        }
        assert_eq!(Op::named(b"concat"), None); // the schema has no such operator
    }

    #[test]
    fn malformed_containers_indices_and_pairs_are_rejected() {
        let good = function(r#"{"op":"arg","w":8,"x":0}"#, "{}");
        for bad in [
            good.replace(r#""effects":[]"#, r#""effects":{}"#),
            good.replace(r#""entry_conditions":[]"#, r#""entry_conditions":null"#),
            good.replace(r#""assumes":[]"#, r#""assumes":[[0,0,0]]"#),
            good.replace(r#""args":[{}]"#, r#""args":[false]"#),
            good.replace(r#""args":[{}]"#, r#""args":[{"range":[1,2,3]}]"#),
            good.replace(r#""x":0"#, r#""x":-1"#),
            good.replace(r#""x":0"#, r#""x":0,"a":{}"#),
            good.replace(r#""x":0"#, r#""x":0,"f":[1]"#),
            good.replace(r#""args":[{}]"#, r#""live_ins":[{"node":1,"def":null}]"#),
            good.replace(
                r#""opaque":[]"#,
                r#""phis":[{"node":1,"init":1,"next":1,"affine":null}]"#,
            ),
        ] {
            assert!(region(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn node_fields_agree_with_canonical_json() {
        let text = function(
            r#"{"op":"arg","w":8,"x":0},{"op":"not","w":1,"\u0077":8,"a":[0],"a":[1],"\u006fp":"\u0066reeze"}"#,
            "{}",
        );
        let r = region(&text).unwrap();
        assert_eq!(r.nodes[2].op, Op::Freeze);
        assert_eq!(r.nodes[2].args(), &[1]);
    }
}
