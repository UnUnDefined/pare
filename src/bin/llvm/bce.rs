//! Apply a hash-bound pare.bce.v1 plan. The producer proves the checks.
//! Here we validate the plan against the original IR before changing any CFG.
use super::{
    api::{Api, Handle, Module},
    builders,
    sha256::sha256_hex,
    Result,
};
use std::{
    collections::{HashMap, HashSet},
    ffi::{c_char, CString},
};

// plan.rs has a private, shallow parser for a different grammar. Guards need
// nested booleans and metadata can contain any JSON, including escaped keys.
struct Object(HashMap<String, Json>);

enum Json {
    Object(Object),
    Array(Vec<Json>),
    String(String),
    Bool(bool),
    Number(String),
    Null,
}

impl Json {
    fn object(self) -> Result<Object> {
        match self {
            Self::Object(o) => Ok(o),
            _ => Err("expected object".into()),
        }
    }
    fn text(self) -> Result<String> {
        match self {
            Self::String(s) if !s.is_empty() && !s.contains('\0') => Ok(s),
            _ => Err("expected nonempty string".into()),
        }
    }
}

impl Object {
    fn take(&mut self, key: &str) -> Result<Json> {
        self.0
            .remove(key)
            .ok_or_else(|| format!("missing {key}").into())
    }
    fn text(&mut self, key: &str) -> Result<String> {
        self.take(key)?.text()
    }
    fn list(&mut self, key: &str) -> Result<Vec<Json>> {
        match self.take(key)? {
            Json::Array(items) if !items.is_empty() => Ok(items),
            _ => Err(format!("expected nonempty {key} array").into()),
        }
    }
    fn finish(self) -> Result<()> {
        if let Some(key) = self.0.keys().next() {
            return Err(format!("unknown field {key}").into());
        }
        Ok(())
    }
}

struct Parser<'a>(&'a str);

impl Parser<'_> {
    fn space(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\n', '\r', '\t']);
    }
    fn eat(&mut self, token: &str) -> bool {
        if let Some(rest) = self.0.strip_prefix(token) {
            self.0 = rest;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, token: &str) -> Result<()> {
        if !self.eat(token) {
            return Err(format!("expected {token} in JSON").into());
        }
        Ok(())
    }
    fn hex(&mut self) -> Result<u32> {
        let digits = self.0.get(..4).ok_or("short JSON escape")?;
        if !digits.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err("invalid JSON escape".into());
        }
        self.0 = &self.0[4..];
        Ok(u32::from_str_radix(digits, 16)?)
    }
    fn string(&mut self) -> Result<String> {
        self.expect("\"")?;
        let mut out = String::new();
        loop {
            let n = self.0.find(['"', '\\']).ok_or("unterminated JSON string")?;
            if self.0[..n].bytes().any(|c| c < 32) {
                return Err("invalid JSON control character".into());
            }
            out.push_str(&self.0[..n]);
            self.0 = &self.0[n..];
            if self.eat("\"") {
                return Ok(out);
            }
            self.expect("\\")?;
            let c = self.0.chars().next().ok_or("short JSON escape")?;
            self.0 = &self.0[c.len_utf8()..];
            out.push(match c {
                '"' | '\\' | '/' => c,
                'b' => '\x08',
                'f' => '\x0c',
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'u' => {
                    let mut code = self.hex()?;
                    if (0xd800..=0xdbff).contains(&code) {
                        self.expect("\\u")?;
                        let low = self.hex()?;
                        if !(0xdc00..=0xdfff).contains(&low) {
                            return Err("invalid low surrogate".into());
                        }
                        code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
                    }
                    char::from_u32(code).ok_or("invalid Unicode escape")?
                }
                _ => return Err("invalid JSON escape".into()),
            });
        }
    }
    fn digits(&mut self) -> Result<()> {
        let n = self.0.bytes().take_while(u8::is_ascii_digit).count();
        if n == 0 {
            return Err("expected digits".into());
        }
        self.0 = &self.0[n..];
        Ok(())
    }
    fn value(&mut self, depth: u32) -> Result<Json> {
        if depth > 128 {
            return Err("excessive JSON nesting".into());
        }
        self.space();
        if self.eat("{") {
            let mut fields = HashMap::new();
            self.space();
            if !self.eat("}") {
                loop {
                    self.space();
                    let k = self.string()?;
                    self.space();
                    self.expect(":")?;
                    if fields.insert(k, self.value(depth + 1)?).is_some() {
                        return Err("duplicate JSON key".into());
                    }
                    self.space();
                    if self.eat("}") {
                        break;
                    }
                    self.expect(",")?;
                }
            }
            Ok(Json::Object(Object(fields)))
        } else if self.eat("[") {
            let mut items = vec![];
            self.space();
            if !self.eat("]") {
                loop {
                    items.push(self.value(depth + 1)?);
                    self.space();
                    if self.eat("]") {
                        break;
                    }
                    self.expect(",")?;
                }
            }
            Ok(Json::Array(items))
        } else if self.0.starts_with('"') {
            Ok(Json::String(self.string()?))
        } else if self.eat("true") {
            Ok(Json::Bool(true))
        } else if self.eat("false") {
            Ok(Json::Bool(false))
        } else if self.eat("null") {
            Ok(Json::Null)
        } else {
            let start = self.0;
            self.eat("-");
            if !self.eat("0") {
                self.digits()?;
            }
            if self.eat(".") {
                self.digits()?;
            }
            if self.eat("e") || self.eat("E") {
                if !self.eat("-") {
                    self.eat("+");
                }
                self.digits()?;
            }
            Ok(Json::Number(start[..start.len() - self.0.len()].into()))
        }
    }
}

fn read(source: &str, ir: &[u8]) -> Result<Vec<Json>> {
    let mut p = Parser(source);
    let mut root = p.value(0)?.object()?;
    p.space();
    if !p.0.is_empty() || root.text("schema")? != "pare.bce.v1" {
        return Err("malformed plan or wrong schema".into());
    }
    if root.text("input_sha256")? != sha256_hex(ir) {
        return Err("stale input_sha256".into());
    }
    root.0.remove("stats");
    root.0.remove("diagnostics");
    let sites = root.list("sites")?;
    root.finish()?;
    Ok(sites)
}

unsafe fn instructions(a: &Api, bb: Handle) -> impl Iterator<Item = Handle> + '_ {
    let first = (a.LLVMGetFirstInstruction)(bb);
    std::iter::successors((!first.is_null()).then_some(first), |&inst| {
        let next = (a.LLVMGetNextInstruction)(inst);
        (!next.is_null()).then_some(next)
    })
}

unsafe fn phis(a: &Api, bb: Handle) -> impl Iterator<Item = Handle> + '_ {
    instructions(a, bb).take_while(|&i| !(a.LLVMIsAPHINode)(i).is_null())
}

unsafe fn successors(a: &Api, bb: Handle) -> impl Iterator<Item = Handle> + '_ {
    let term = (a.LLVMGetBasicBlockTerminator)(bb);
    (0..(a.LLVMGetNumSuccessors)(term)).map(move |i| (a.LLVMGetSuccessor)(term, i))
}

unsafe fn name(a: &Api, value: Handle) -> Result<String> {
    let mut n = 0;
    let ptr = (a.LLVMGetValueName2)(value, &mut n);
    if n == 0 {
        return Ok(String::new());
    }
    Ok(std::str::from_utf8(std::slice::from_raw_parts(ptr.cast(), n))?.to_owned())
}

struct Locals {
    function: Handle,
    values: HashMap<String, Handle>,
    blocks: HashMap<String, Handle>,
    preds: HashMap<Handle, Vec<Handle>>,
}

impl Locals {
    unsafe fn collect(m: &Module, symbol: &str) -> Result<Self> {
        let a = m.api;
        let function = (a.LLVMGetNamedFunction)(m.raw, CString::new(symbol)?.as_ptr());
        if function.is_null() || (a.LLVMGetFirstBasicBlock)(function).is_null() {
            return Err(format!("unknown function {symbol}").into());
        }
        let mut l = Self {
            function,
            values: HashMap::new(),
            blocks: HashMap::new(),
            preds: HashMap::new(),
        };
        // Same slot stream as rewrite::Locals and pare_tv. Resolve every site
        // before modifying PHIs, since deleting even one changes later slots.
        let mut slot = 0;
        let mut record = |v, bb: Option<Handle>| -> Result<()> {
            let mut key = name(a, v)?;
            if key.is_empty() {
                key = slot.to_string();
                slot += 1;
            }
            let old = if let Some(block) = bb {
                l.blocks.insert(key, block)
            } else {
                l.values.insert(format!("%{key}"), v)
            };
            if old.is_some() {
                return Err("ambiguous LLVM local name".into());
            }
            Ok(())
        };
        let mut arg = (a.LLVMGetFirstParam)(function);
        while !arg.is_null() {
            record(arg, None)?;
            arg = (a.LLVMGetNextParam)(arg);
        }
        let mut bb = (a.LLVMGetFirstBasicBlock)(function);
        while !bb.is_null() {
            record((a.LLVMBasicBlockAsValue)(bb), Some(bb))?;
            for inst in instructions(a, bb) {
                if (a.LLVMTypeOf)(inst) != (a.LLVMVoidTypeInContext)(m.ctx) {
                    record(inst, None)?;
                }
            }
            for dest in successors(a, bb) {
                l.preds.entry(dest).or_default().push(bb);
            }
            bb = (a.LLVMGetNextBasicBlock)(bb);
        }
        Ok(l)
    }

    fn block(&self, label: &str) -> Result<Handle> {
        self.blocks
            .get(label)
            .copied()
            .ok_or_else(|| format!("unknown block {label}").into())
    }

    // Walk backwards from the proposed use, stopping at the definition.
    fn dominates(&self, entry: Handle, def: Handle, at: Handle) -> bool {
        let mut seen = HashSet::new();
        let mut work = vec![at];
        while let Some(bb) = work.pop() {
            if bb == def || !seen.insert(bb) {
                continue;
            }
            if bb == entry {
                return false;
            }
            if let Some(preds) = self.preds.get(&bb) {
                work.extend(preds);
            }
        }
        true
    }
}

// Store the checked builders in a tree. No instruction is emitted until the
// entire plan has passed type, SSA availability and region checks.
type Binary = unsafe extern "C" fn(Handle, Handle, Handle, *const c_char) -> Handle;
enum Expr {
    Value(Handle),
    Const(Handle, u64),
    Binary(Binary, Vec<Expr>),
    Not(Box<Expr>),
    Compare(i32, Box<Expr>, Box<Expr>),
    Cast(Binary, Box<Expr>, Handle),
    Select(Box<Expr>, Box<Expr>, Box<Expr>),
}

impl Expr {
    unsafe fn emit(&self, a: &Api, x: &builders::Api, b: Handle, frozen: &mut Map) -> Handle {
        let label = c"pare.bce".as_ptr();
        match self {
            Self::Value(v) => *frozen
                .entry(*v)
                .or_insert_with(|| (x.LLVMBuildFreeze)(b, *v, c"pare.bce.frz".as_ptr())),
            Self::Const(ty, n) => (a.LLVMConstInt)(*ty, *n, 0),
            Self::Binary(op, args) => {
                let first = args[0].emit(a, x, b, frozen);
                args[1..].iter().fold(first, |v, e| {
                    let rhs = e.emit(a, x, b, frozen);
                    op(b, v, rhs, label)
                })
            }
            Self::Not(arg) => {
                let v = arg.emit(a, x, b, frozen);
                (a.LLVMBuildNot)(b, v, label)
            }
            Self::Compare(pred, lhs, rhs) => {
                let l = lhs.emit(a, x, b, frozen);
                let r = rhs.emit(a, x, b, frozen);
                (a.LLVMBuildICmp)(b, *pred, l, r, label)
            }
            Self::Cast(op, arg, ty) => {
                let v = arg.emit(a, x, b, frozen);
                op(b, v, *ty, label)
            }
            Self::Select(cond, t, f) => {
                let c = cond.emit(a, x, b, frozen);
                let tv = t.emit(a, x, b, frozen);
                let fv = f.emit(a, x, b, frozen);
                (a.LLVMBuildSelect)(b, c, tv, fv, label)
            }
        }
    }
}

struct Guard<'a> {
    m: &'a Module<'a>,
    x: &'a builders::Api,
    locals: &'a Locals,
    blocks: &'a HashSet<Handle>,
    pre: Handle,
}

fn width(obj: &mut Object) -> Result<u32> {
    match obj.text("ty")?.as_str() {
        "i8" => Ok(8),
        "i16" => Ok(16),
        "i32" => Ok(32),
        "i64" => Ok(64),
        _ => Err("invalid guard integer type".into()),
    }
}

impl Guard<'_> {
    unsafe fn boolean(&self, node: Json) -> Result<Expr> {
        let mut obj = node.object()?;
        let op = obj.text("op")?;
        let expr = match op.as_str() {
            "const_bool" => {
                let Json::Bool(val) = obj.take("val")? else {
                    return Err("expected boolean".into());
                };
                Expr::Const((self.m.api.LLVMIntTypeInContext)(self.m.ctx, 1), val.into())
            }
            "and" | "or" => {
                let build = if op == "and" {
                    self.x.LLVMBuildAnd
                } else {
                    self.x.LLVMBuildOr
                };
                let args = obj
                    .list("args")?
                    .into_iter()
                    .map(|v| self.boolean(v))
                    .collect::<Result<_>>()?;
                Expr::Binary(build, args)
            }
            "not" => Expr::Not(Box::new(self.boolean(obj.take("arg")?)?)),
            "icmp" => {
                let pred = obj.text("pred")?;
                // LLVMIntPredicate starts at LLVMIntEQ = 32.
                let index = [
                    "eq", "ne", "ugt", "uge", "ult", "ule", "sgt", "sge", "slt", "sle",
                ]
                .iter()
                .position(|p| *p == pred)
                .ok_or("unknown icmp predicate")?;
                let bits = width(&mut obj)?;
                let lhs = self.integer(obj.take("lhs")?, Some(bits))?.0;
                let rhs = self.integer(obj.take("rhs")?, Some(bits))?.0;
                Expr::Compare(32 + index as i32, Box::new(lhs), Box::new(rhs))
            }
            _ => return Err(format!("unknown boolean guard op {op}").into()),
        };
        obj.finish()?;
        Ok(expr)
    }

    unsafe fn integer(&self, node: Json, expected: Option<u32>) -> Result<(Expr, u32)> {
        let mut obj = node.object()?;
        let op = obj.text("op")?;
        let bits = width(&mut obj)?;
        if expected.is_some_and(|n| n != bits) {
            return Err("mismatched guard integer types".into());
        }
        let a = self.m.api;
        let ty = (a.LLVMIntTypeInContext)(self.m.ctx, bits);
        let child = |node| self.integer(node, Some(bits)).map(|(e, _)| e);
        let expr = match op.as_str() {
            "ssa" => {
                let key = obj.text("name")?;
                let l = self.locals;
                let &v = l
                    .values
                    .get(&key)
                    .ok_or_else(|| format!("unknown SSA value {key}"))?;
                if (a.LLVMTypeOf)(v) != ty {
                    return Err(format!("wrong type for {key}").into());
                }
                if !(a.LLVMIsAInstruction)(v).is_null() {
                    let def = (a.LLVMGetInstructionParent)(v);
                    if self.blocks.contains(&def) {
                        return Err(format!("loop-variant guard SSA {key}").into());
                    }
                    if !l.dominates((a.LLVMGetFirstBasicBlock)(l.function), def, self.pre) {
                        return Err(format!("{key} does not dominate preheader").into());
                    }
                }
                Expr::Value(v)
            }
            "const" => {
                let Json::Number(val) = obj.take("val")? else {
                    return Err("expected unsigned guard constant".into());
                };
                let n: u64 = val.parse()?;
                if n > u64::MAX >> (64 - bits) {
                    return Err("guard constant out of range".into());
                }
                Expr::Const(ty, n)
            }
            "select" => Expr::Select(
                Box::new(self.boolean(obj.take("cond")?)?),
                Box::new(child(obj.take("t")?)?),
                Box::new(child(obj.take("f")?)?),
            ),
            "zext" | "sext" | "trunc" => {
                let (arg, from) = self.integer(obj.take("arg")?, None)?;
                let build = match op.as_str() {
                    "zext" if from < bits => a.LLVMBuildZExt,
                    "sext" if from < bits => a.LLVMBuildSExt,
                    "trunc" if from > bits => a.LLVMBuildTrunc,
                    _ => return Err("invalid guard cast width".into()),
                };
                Expr::Cast(build, Box::new(arg), ty)
            }
            _ => {
                let lhs = child(obj.take("lhs")?)?;
                let rhs = child(obj.take("rhs")?)?;
                let build = match op.as_str() {
                    "add" => self.x.LLVMBuildAdd,
                    "sub" => a.LLVMBuildSub,
                    "mul" => self.x.LLVMBuildMul,
                    "and" => self.x.LLVMBuildAnd,
                    "or" => self.x.LLVMBuildOr,
                    "xor" => a.LLVMBuildXor,
                    "udiv" if matches!(rhs, Expr::Const(_, 1..)) => a.LLVMBuildUDiv,
                    "udiv" => return Err("udiv requires a nonzero constant divisor".into()),
                    "lshr" | "shl" => {
                        if !matches!(rhs, Expr::Const(_, n) if n < u64::from(bits)) {
                            return Err("invalid guard shift count".into());
                        }
                        if op == "shl" {
                            a.LLVMBuildShl
                        } else {
                            a.LLVMBuildLShr
                        }
                    }
                    _ => return Err(format!("unknown integer guard op {op}").into()),
                };
                Expr::Binary(build, vec![lhs, rhs])
            }
        };
        obj.finish()?;
        Ok((expr, bits))
    }
}

struct Edge {
    block: Handle,
    keep: Handle,
    drop: Handle,
}

impl Edge {
    unsafe fn read(a: &Api, l: &Locals, obj: &mut Object) -> Result<Self> {
        let block = l.block(&obj.text("block")?)?;
        let keep = l.block(&obj.text("keep_block")?)?;
        let drop = l.block(&obj.text("drop_block")?)?;
        if !matches!(
            obj.text("panic_kind")?.as_str(),
            "panic_bounds_check"
                | "slice_end_index_len_fail"
                | "slice_start_index_len_fail"
                | "slice_index_order_fail"
                | "panic_const_div_by_zero"
                | "panic_const_rem_by_zero"
                | "panic_const_div_overflow"
                | "panic_const_rem_overflow"
        ) {
            return Err("unsupported panic_kind".into());
        }
        let term = (a.LLVMGetBasicBlockTerminator)(block);
        if (a.LLVMIsABranchInst)(term).is_null()
            || (a.LLVMGetNumSuccessors)(term) != 2
            || keep == drop
            || !successors(a, block).any(|bb| bb == keep)
            || !successors(a, block).any(|bb| bb == drop)
        {
            return Err("expected conditional branch with keep and panic edges".into());
        }
        Ok(Self { block, keep, drop })
    }
}

struct Version {
    function: Handle,
    pre: Handle,
    slot: u32,
    blocks: Vec<(Handle, CString)>,
    cuts: HashMap<Handle, Handle>,
    guard: Expr,
}

unsafe fn check_uses(a: &Api, inst: Handle, blocks: &HashSet<Handle>) -> Result<()> {
    let mut u = (a.LLVMGetFirstUse)(inst);
    while !u.is_null() {
        let user = (a.LLVMGetUser)(u);
        if (a.LLVMIsAInstruction)(user).is_null() {
            return Err("non-instruction user of loop value".into());
        }
        // An outside PHI can also have outside predecessors. Validate the
        // exact incoming edge of this use, including repeated operands.
        if !blocks.contains(&(a.LLVMGetInstructionParent)(user))
            && ((a.LLVMIsAPHINode)(user).is_null()
                || !(0..(a.LLVMCountIncoming)(user)).any(|i| {
                    (a.LLVMGetOperandUse)(user, i) == u
                        && blocks.contains(&(a.LLVMGetIncomingBlock)(user, i))
                }))
        {
            return Err(format!("non-LCSSA use of loop value %{}", name(a, inst)?).into());
        }
        u = (a.LLVMGetNextUse)(u);
    }
    Ok(())
}

impl Version {
    unsafe fn read(m: &Module, x: &builders::Api, l: &Locals, obj: &mut Object) -> Result<Self> {
        let a = m.api;
        let pre = l.block(&obj.text("preheader")?)?;
        let header = l.block(&obj.text("header")?)?;
        let mut blocks = Vec::new();
        let mut region = HashSet::new();
        for label in obj.list("blocks")? {
            let label = label.text()?;
            let bb = l.block(&label)?;
            if bb == pre || !region.insert(bb) {
                return Err("duplicate loop block or preheader in loop".into());
            }
            blocks.push((bb, CString::new(format!("pare.bce.fast.{label}"))?));
        }
        if blocks[0].0 != header {
            return Err("first loop block must be header".into());
        }
        let term = (a.LLVMGetBasicBlockTerminator)(pre);
        if (a.LLVMIsABranchInst)(term).is_null() {
            return Err("preheader must end in a branch".into());
        }
        let mut slots = (0..(a.LLVMGetNumSuccessors)(term))
            .filter(|&i| (a.LLVMGetSuccessor)(term, i) == header);
        let slot = slots.next().ok_or("preheader does not target header")?;
        if slots.next().is_some() {
            return Err("multiple preheader edges to header".into());
        }
        for &(bb, _) in &blocks {
            for &pred in l.preds.get(&bb).into_iter().flatten() {
                if !region.contains(&pred) && !(bb == header && pred == pre) {
                    return Err("unexpected outside loop predecessor".into());
                }
            }
            for inst in instructions(a, bb) {
                if [
                    a.LLVMIsAAllocaInst,
                    a.LLVMIsAInvokeInst,
                    a.LLVMIsALandingPadInst,
                    a.LLVMIsAResumeInst,
                    a.LLVMIsAIndirectBrInst,
                    a.LLVMIsACallBrInst,
                ]
                .iter()
                .any(|test| !test(inst).is_null())
                {
                    return Err("unsupported instruction in versioned loop".into());
                }
                check_uses(a, inst, &region)?;
            }
        }
        let mut reachable = HashSet::new();
        let mut work = vec![header];
        while let Some(bb) = work.pop() {
            if region.contains(&bb) && reachable.insert(bb) {
                work.extend(successors(a, bb));
            }
        }
        if reachable != region || !l.preds[&header].iter().any(|b| region.contains(b)) {
            return Err("disconnected or acyclic loop".into());
        }
        let mut cuts = HashMap::new();
        for item in obj.list("eliminations")? {
            let mut cut = item.object()?;
            let e = Edge::read(a, l, &mut cut)?;
            cut.finish()?;
            if !region.contains(&e.block)
                || region.contains(&e.drop)
                || cuts.insert(e.block, e.keep).is_some()
            {
                return Err("invalid or duplicate loop elimination".into());
            }
        }
        let guard = Guard {
            m,
            x,
            locals: l,
            blocks: &region,
            pre,
        }
        .boolean(obj.take("guard")?)?;
        Ok(Self {
            function: l.function,
            pre,
            slot,
            blocks,
            cuts,
            guard,
        })
    }
}

#[derive(Default)]
struct Plan {
    edges: Vec<Edge>,
    versions: Vec<Version>,
}

impl Plan {
    unsafe fn check(m: &Module, x: &builders::Api, sites: Vec<Json>) -> Result<Self> {
        let mut functions = HashMap::new();
        let mut plan = Plan::default();
        let mut edge_blocks = HashSet::new();
        let mut ver_blocks = HashSet::new();
        let mut ver_pres = HashSet::new();
        let mut ver_cuts = HashSet::new();
        for item in sites {
            let mut obj = item.object()?;
            let function = obj.text("function")?;
            let l = match functions.entry(function) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let locals = Locals::collect(m, e.key())?;
                    e.insert(locals)
                }
            };
            obj.take("proof")?;
            match obj.text("kind")?.as_str() {
                "eliminate" => {
                    if !matches!(
                        obj.text("check_reason")?.as_str(),
                        "dom_guard" | "const_global" | "bitmask" | "inductive"
                    ) {
                        return Err("unknown check_reason".into());
                    }
                    let edge = Edge::read(m.api, l, &mut obj)?;
                    if !edge_blocks.insert(edge.block)
                        || ver_pres.contains(&edge.block)
                        || ver_cuts.contains(&edge.block)
                    {
                        return Err("overlapping BCE sites".into());
                    }
                    plan.edges.push(edge);
                }
                "version_loop" => {
                    let version = Version::read(m, x, l, &mut obj)?;
                    if edge_blocks.contains(&version.pre)
                        || version.cuts.keys().any(|bb| edge_blocks.contains(bb))
                        || !ver_blocks.insert(version.pre)
                        || version.blocks.iter().any(|(bb, _)| !ver_blocks.insert(*bb))
                    {
                        return Err("overlapping BCE sites".into());
                    }
                    ver_pres.insert(version.pre);
                    ver_cuts.extend(version.cuts.keys().copied());
                    plan.versions.push(version);
                }
                _ => return Err("unknown BCE site kind".into()),
            }
            obj.finish()?;
        }
        Ok(plan)
    }
}

// LLVM-C has no setter for PHI predecessor blocks. Rebuild one PHI at
// a time so RAUW also repairs self-references and mutually recursive PHIs.
unsafe fn rewrite_phis(
    a: &Api,
    b: Handle,
    bb: Handle,
    from: Handle,
    to: Option<Handle>,
) -> Result<()> {
    for old in phis(a, bb) {
        let ty = (a.LLVMTypeOf)(old);
        let old_name = name(a, old)?;
        let mut incoming = vec![];
        for i in 0..(a.LLVMCountIncoming)(old) {
            let mut pred = (a.LLVMGetIncomingBlock)(old, i);
            if pred == from {
                let Some(new) = to else { continue };
                pred = new;
            }
            incoming.push(((a.LLVMGetIncomingValue)(old, i), pred));
        }
        let value = if incoming.is_empty() {
            (a.LLVMGetPoison)(ty)
        } else {
            (a.LLVMPositionBuilderBefore)(b, old);
            let new = (a.LLVMBuildPhi)(b, ty, c"".as_ptr());
            for (mut v, mut pred) in incoming {
                (a.LLVMAddIncoming)(new, &mut v, &mut pred, 1);
            }
            new
        };
        (a.LLVMReplaceAllUsesWith)(old, value);
        (a.LLVMInstructionEraseFromParent)(old);
        if !old_name.is_empty() && !(a.LLVMIsAPHINode)(value).is_null() {
            (a.LLVMSetValueName2)(value, old_name.as_ptr().cast(), old_name.len());
        }
    }
    Ok(())
}

impl Edge {
    unsafe fn apply(self, a: &Api, b: Handle) -> Result<()> {
        let old = (a.LLVMGetBasicBlockTerminator)(self.block);
        (a.LLVMPositionBuilderBefore)(b, old);
        (a.LLVMBuildBr)(b, self.keep);
        (a.LLVMInstructionEraseFromParent)(old);
        rewrite_phis(a, b, self.drop, self.block, None)
    }
}

type Map = HashMap<Handle, Handle>;

impl Version {
    unsafe fn prepare(&self, m: &Module, x: &builders::Api, b: Handle) -> (Handle, Map, Map) {
        let a = m.api;
        let append = |label| (a.LLVMAppendBasicBlockInContext)(m.ctx, self.function, label);
        let guard = append(c"pare.bce.guard".as_ptr());
        let clones: Map = self
            .blocks
            .iter()
            .map(|(bb, label)| (*bb, append(label.as_ptr())))
            .collect();
        (a.LLVMPositionBuilderAtEnd)(b, guard);
        let mut frozen = Map::new();
        let test = self.guard.emit(a, x, b, &mut frozen);
        // Freeze each guard SSA input individually (and the final condition)
        // so poison in one conjunct can never flip `and(poison, false)` to true.
        let test = (x.LLVMBuildFreeze)(b, test, c"pare.bce.ok".as_ptr());
        let header = self.blocks[0].0;
        (a.LLVMBuildCondBr)(b, test, clones[&header], header);
        (guard, clones, frozen)
    }

    unsafe fn apply(
        &self,
        a: &Api,
        b: Handle,
        guard: Handle,
        clones: Map,
        mut values: Map,
    ) -> Result<()> {
        let header = self.blocks[0].0;
        (a.LLVMSetSuccessor)((a.LLVMGetBasicBlockTerminator)(self.pre), self.slot, guard);
        rewrite_phis(a, b, header, self.pre, Some(guard))?;

        // Allocate every definition before remapping operands. Pre-seeded with
        // guard-frozen SSA inputs so the fast clone observes identical concrete values.
        for &(bb, _) in &self.blocks {
            (a.LLVMPositionBuilderAtEnd)(b, clones[&bb]);
            let term = (a.LLVMGetBasicBlockTerminator)(bb);
            for inst in instructions(a, bb) {
                if inst == term {
                    if let Some(keep) = self.cuts.get(&bb) {
                        (a.LLVMBuildBr)(b, *clones.get(keep).unwrap_or(keep));
                        continue;
                    }
                }
                let copy = if !(a.LLVMIsAPHINode)(inst).is_null() {
                    let label = CString::new(name(a, inst)?)?;
                    (a.LLVMBuildPhi)(b, (a.LLVMTypeOf)(inst), label.as_ptr())
                } else {
                    let copy = (a.LLVMInstructionClone)(inst);
                    (a.LLVMInsertIntoBuilder)(b, copy);
                    copy
                };
                values.insert(inst, copy);
            }
        }

        let mapped = |v| *values.get(&v).unwrap_or(&v);
        for &(bb, _) in &self.blocks {
            let term = (a.LLVMGetBasicBlockTerminator)(bb);
            for inst in instructions(a, bb) {
                if inst == term && self.cuts.contains_key(&bb) {
                    continue;
                }
                let copy = values[&inst];
                if !(a.LLVMIsAPHINode)(inst).is_null() {
                    for i in 0..(a.LLVMCountIncoming)(inst) {
                        let pred = (a.LLVMGetIncomingBlock)(inst, i);
                        let mut v = (a.LLVMGetIncomingValue)(inst, i);
                        let mut from = if bb == header && pred == guard {
                            guard
                        } else {
                            v = mapped(v);
                            *clones
                                .get(&pred)
                                .ok_or("unexpected outside PHI predecessor")?
                        };
                        (a.LLVMAddIncoming)(copy, &mut v, &mut from, 1);
                    }
                    continue;
                }
                for i in 0..(a.LLVMGetNumOperands)(copy) as u32 {
                    if let Some(&v) = values.get(&(a.LLVMGetOperand)(copy, i)) {
                        (a.LLVMSetOperand)(copy, i, v);
                    }
                }
                // Conditional branch operands and successor slots use
                // different orders. Only use successor slots for CFG edges.
                if inst == term {
                    for i in 0..(a.LLVMGetNumSuccessors)(copy) {
                        if let Some(&dest) = clones.get(&(a.LLVMGetSuccessor)(copy, i)) {
                            (a.LLVMSetSuccessor)(copy, i, dest);
                        }
                    }
                }
            }
        }

        let fast: HashSet<_> = clones.values().copied().collect();
        for &(bb, _) in &self.blocks {
            let mut copy = clones[&bb];
            let mut seen = HashSet::new();
            for exit in successors(a, copy) {
                // Visit each destination once per source. Copy every incoming
                // slot for that source, including duplicate switch edges.
                if fast.contains(&exit) || !seen.insert(exit) {
                    continue;
                }
                for phi in phis(a, exit) {
                    for i in 0..(a.LLVMCountIncoming)(phi) {
                        if (a.LLVMGetIncomingBlock)(phi, i) == bb {
                            let mut v = mapped((a.LLVMGetIncomingValue)(phi, i));
                            (a.LLVMAddIncoming)(phi, &mut v, &mut copy, 1);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl Plan {
    unsafe fn apply(self, m: &Module, x: &builders::Api, b: Handle) -> Result<()> {
        // Materialize every guard use before replacing any PHI. This way
        // even a guard using another site's exit PHI participates in RAUW.
        let prepared: Vec<_> = self.versions.iter().map(|v| v.prepare(m, x, b)).collect();
        for edge in self.edges {
            edge.apply(m.api, b)?;
        }
        for (v, (guard, clones, frozen)) in self.versions.iter().zip(prepared) {
            v.apply(m.api, b, guard, clones, frozen)?;
        }
        Ok(())
    }
}

pub fn apply(m: &mut Module, source: &str, ir: &[u8], post_opt: bool) -> Result<()> {
    let sites = read(source, ir)?;
    let x = builders::Api::open(m.api)?;
    let mut touched = Vec::new();
    let mut seen_fn = HashSet::new();
    unsafe {
        let plan = Plan::check(m, &x, sites)?;
        for edge in &plan.edges {
            let f = (m.api.LLVMGetBasicBlockParent)(edge.block);
            if seen_fn.insert(f) {
                touched.push(f);
            }
        }
        for ver in &plan.versions {
            if seen_fn.insert(ver.function) {
                touched.push(ver.function);
            }
        }
        let b = (m.api.LLVMCreateBuilderInContext)(m.ctx);
        let result = plan.apply(m, &x, b);
        (m.api.LLVMDisposeBuilder)(b);
        result?;
    }
    m.verify()?;
    if post_opt {
        // Optimize ONLY functions actually modified by BCE; bare licm aborts LLVM 23 without MemorySSA.
        m.run_passes_on_functions(
            &touched,
            c"simplifycfg,instcombine,loop-mssa(licm),loop-vectorize,slp-vectorizer,gvn,simplifycfg",
        )?;
    }
    Ok(())
}
