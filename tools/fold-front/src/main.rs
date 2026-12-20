//! Parse standalone, well-typed Rust functions into single-state u32 folds.
//! This syntax filter deliberately rejects files with imports, aliases and
//! other declarations. Type checking and validating the translation are
//! separate obligations for callers.
#![forbid(unsafe_code)]

use quote::ToTokens;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use syn::{visit::Visit, BinOp, Expr, FnArg, Item, ItemFn, Pat, Stmt, Type};

type Checked<T> = Result<T, &'static str>;

fn word(ty: &Type) -> bool {
    matches!(ty, Type::Path(p) if p.qself.is_none() && p.path.is_ident("u32"))
}

fn plain(id: &syn::Ident) -> Checked<String> {
    let s = id.to_string();
    if s.is_ascii() && !s.starts_with("r#") {
        Ok(s)
    } else {
        Err("expected an ordinary ASCII identifier")
    }
}

fn binding(pat: &Pat, mutable: bool) -> Checked<String> {
    let pat = match pat {
        Pat::Type(t) if word(&t.ty) => &*t.pat,
        p => p,
    };
    match pat {
        Pat::Ident(i)
            if i.by_ref.is_none() && i.subpat.is_none() && i.mutability.is_some() == mutable =>
        {
            plain(&i.ident)
        }
        _ => Err("unsupported binding or mutability"),
    }
}

fn unique(names: &mut HashSet<String>, name: &str) -> Checked<()> {
    if names.insert(name.to_owned()) {
        Ok(())
    } else {
        Err("shadowed binding")
    }
}

fn peel(mut e: &Expr) -> &Expr {
    while let Expr::Paren(p) = e {
        e = &p.expr;
    }
    e
}

fn variable(e: &Expr) -> Option<&syn::Ident> {
    match peel(e) {
        Expr::Path(p) if p.qself.is_none() => p.path.get_ident(),
        _ => None,
    }
}

fn named(e: &Expr, name: &str) -> bool {
    variable(e).is_some_and(|v| v == name)
}

fn integer(e: &Expr, suffix: &str) -> Option<u32> {
    if let Expr::Path(p) = peel(e) {
        let path = &p.path;
        if suffix == "u32"
            && p.qself.is_none()
            && path.leading_colon.is_none()
            && path.segments.len() == 2
            && path.segments.iter().all(|s| s.arguments.is_empty())
            && path.segments[0].ident == "u32"
        {
            return match path.segments[1].ident.to_string().as_str() {
                "MAX" => Some(u32::MAX),
                "MIN" => Some(u32::MIN),
                _ => None,
            };
        }
    }
    let Expr::Lit(lit) = peel(e) else { return None };
    let syn::Lit::Int(n) = &lit.lit else {
        return None;
    };
    if !n.suffix().is_empty() && n.suffix() != suffix {
        return None;
    }
    n.base10_parse().ok()
}

fn receiver<'a>(e: &'a Expr, method: &str) -> Option<&'a Expr> {
    match peel(e) {
        Expr::MethodCall(m) if m.method == method && m.args.is_empty() && m.turbofish.is_none() => {
            Some(&m.receiver)
        }
        _ => None,
    }
}

enum Element {
    Word,
    Reference,
    Index,
}

fn iteration(f: &syn::ExprForLoop, slice: &str) -> Checked<(String, Element)> {
    if f.label.is_some() {
        return Err("unexpected loop label");
    }
    let input = peel(&f.expr);
    if let Expr::Range(r) = input {
        if matches!(r.limits, syn::RangeLimits::HalfOpen(_))
            && r.start.as_deref().and_then(|x| integer(x, "usize")) == Some(0)
            && r.end
                .as_deref()
                .and_then(|x| receiver(x, "len"))
                .is_some_and(|x| named(x, slice))
        {
            return Ok((binding(&f.pat, false)?, Element::Index));
        }
    }
    if named(input, slice) || receiver(input, "iter").is_some_and(|x| named(x, slice)) {
        if let Pat::Reference(r) = &*f.pat {
            if r.mutability.is_none() {
                return Ok((binding(&r.pat, false)?, Element::Word));
            }
        } else {
            return Ok((binding(&f.pat, false)?, Element::Reference));
        }
    } else if receiver(input, "copied")
        .and_then(|x| receiver(x, "iter"))
        .is_some_and(|x| named(x, slice))
    {
        return Ok((binding(&f.pat, false)?, Element::Word));
    }
    Err("expected one forward pass over the entire slice")
}

struct Lower<'a> {
    slice: &'a str,
    item: String,
    kind: Element,
    locals: HashMap<String, Value>,
    // Charge expanded aliases too, so repeated let bindings cannot produce
    // an exponentially large solver query.
    budget: usize,
}

fn size(v: &Value) -> usize {
    match v {
        Value::Array(op) => 1 + size(&op[1]) + size(&op[2]),
        _ => 1,
    }
}

impl Lower<'_> {
    fn charge(&mut self, amount: usize) -> Checked<()> {
        self.budget = self
            .budget
            .checked_sub(amount)
            .ok_or("step exceeds expression budget")?;
        Ok(())
    }

    fn expr(&mut self, e: &Expr) -> Checked<Value> {
        self.charge(1)?;
        if let Some(n) = integer(e, "u32") {
            return Ok(json!(n));
        }
        if let Some(id) = variable(e) {
            let key = plain(id)?;
            let v = self.locals.get(&key).ok_or("unbound or non-word operand")?;
            self.charge(size(v) - 1)?;
            return Ok(self.locals[&key].clone());
        }
        let (op, left, right) = match peel(e) {
            Expr::Index(i)
                if matches!(self.kind, Element::Index)
                    && named(&i.expr, self.slice)
                    && named(&i.index, &self.item) =>
            {
                return Ok(json!("elem"))
            }
            Expr::Unary(u)
                if matches!(u.op, syn::UnOp::Deref(_))
                    && matches!(self.kind, Element::Reference)
                    && named(&u.expr, &self.item) =>
            {
                return Ok(json!("elem"))
            }
            Expr::Binary(b) => {
                let op = match b.op {
                    BinOp::BitAnd(_) => "and",
                    BinOp::BitOr(_) => "or",
                    BinOp::BitXor(_) => "xor",
                    _ => return Err("use explicit wrapping or saturating arithmetic"),
                };
                (op, &*b.left, &*b.right)
            }
            Expr::MethodCall(m) if m.turbofish.is_none() && m.args.len() == 1 => {
                let op = match m.method.to_string().as_str() {
                    "wrapping_add" => "add",
                    "wrapping_sub" => "sub",
                    "wrapping_mul" => "mul",
                    "saturating_add" => "sat_add",
                    "saturating_sub" => "sat_sub",
                    "min" => "min",
                    "max" => "max",
                    _ => return Err("unsupported method"),
                };
                (op, &*m.receiver, &m.args[0])
            }
            _ => return Err("unsupported expression"),
        };
        Ok(Value::Array(vec![
            json!(op),
            self.expr(left)?,
            self.expr(right)?,
        ]))
    }

    fn update(&mut self, e: &Expr, acc: &str) -> Checked<Value> {
        match peel(e) {
            Expr::Assign(a) if named(&a.left, acc) => self.expr(&a.right),
            Expr::Binary(b) if named(&b.left, acc) => {
                let op = match b.op {
                    BinOp::BitAndAssign(_) => "and",
                    BinOp::BitOrAssign(_) => "or",
                    BinOp::BitXorAssign(_) => "xor",
                    _ => return Err("unsupported accumulator update"),
                };
                Ok(json!([op, "acc", self.expr(&b.right)?]))
            }
            _ => Err("expected a single final accumulator update"),
        }
    }
}

// An attribute can remove or rewrite any part of a loop before compilation.
#[derive(Default)]
struct Attributes(bool);
impl<'ast> Visit<'ast> for Attributes {
    fn visit_attribute(&mut self, a: &'ast syn::Attribute) {
        self.0 |= !matches!(&a.meta, syn::Meta::NameValue(m) if m.path.is_ident("doc")
            && matches!(&m.value, Expr::Lit(e) if matches!(e.lit, syn::Lit::Str(_))));
    }
}

fn lift(f: &ItemFn) -> Checked<Value> {
    let sig = &f.sig;
    let name = plain(&sig.ident)?;
    if !matches!(f.vis, syn::Visibility::Public(_))
        || sig.constness.is_some()
        || sig.asyncness.is_some()
        || sig.unsafety.is_some()
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || !matches!(&sig.output, syn::ReturnType::Type(_, t) if word(t))
    {
        return Err("expected a plain public function returning u32");
    }
    let mut names = HashSet::new();
    let mut slice = None;
    let mut words = Vec::new();
    let mut params = Vec::new();
    for arg in &sig.inputs {
        let FnArg::Typed(a) = arg else {
            return Err("receiver");
        };
        let n = binding(&a.pat, false)?;
        unique(&mut names, &n)?;
        let ty = match &*a.ty {
            t if word(t) => {
                words.push(n.clone());
                "u32"
            }
            Type::Reference(r)
                if r.mutability.is_none()
                    && r.lifetime.is_none()
                    && matches!(&*r.elem, Type::Slice(s) if word(&s.elem))
                    && slice.is_none() =>
            {
                slice = Some(n.clone());
                "&[u32]"
            }
            _ => return Err("expected one &[u32] and scalar u32 parameters"),
        };
        params.push(json!({"name": n, "ty": ty}));
    }
    let slice = slice.ok_or("missing input slice")?;
    let [Stmt::Local(start), Stmt::Expr(Expr::ForLoop(fold), _), Stmt::Expr(result, semi)] =
        f.block.stmts.as_slice()
    else {
        return Err("expected initializer, loop and result");
    };
    let acc = binding(&start.pat, true)?;
    unique(&mut names, &acc)?;
    let result = match peel(result) {
        Expr::Return(r) => r.expr.as_deref().ok_or("missing return value")?,
        other if semi.is_none() => other,
        _ => return Err("missing tail expression"),
    };
    if !named(result, &acc) {
        return Err("expected final accumulator");
    }
    let initial = initializer(start)?;
    let init = if let Some(n) = integer(initial, "u32") {
        json!(n)
    } else if let Some(id) = variable(initial) {
        let pos = words
            .iter()
            .position(|n| id == n)
            .ok_or("expected scalar seed")?;
        json!(words.remove(pos))
    } else {
        return Err("expected literal or scalar seed");
    };
    if words.len() > 1 {
        return Err("only one invariant is supported");
    }
    let invariant = words.first();
    let (item, kind) = iteration(fold, &slice)?;
    unique(&mut names, &item)?;
    let mut locals = HashMap::from([(acc.clone(), json!("acc"))]);
    if matches!(kind, Element::Word) {
        locals.insert(item.clone(), json!("elem"));
    }
    if let Some(k) = invariant {
        locals.insert(k.clone(), json!("k"));
    }
    let mut lower = Lower {
        slice: &slice,
        item,
        kind,
        locals,
        budget: 128,
    };
    let (Stmt::Expr(tail, _), lets) = fold.body.stmts.split_last().ok_or("empty loop")? else {
        return Err("missing accumulator update");
    };
    for stmt in lets {
        let Stmt::Local(local) = stmt else {
            return Err("only immutable lets before the update");
        };
        let n = binding(&local.pat, false)?;
        unique(&mut names, &n)?;
        let value = lower.expr(initializer(local)?)?;
        lower.locals.insert(n, value);
    }
    let step = lower.update(tail, &acc)?;
    Ok(
        json!({"name":name, "source":f.to_token_stream().to_string(), "params":params, "slice":slice,
              "init":init, "invariant":invariant, "step":step}),
    )
}

fn initializer(l: &syn::Local) -> Checked<&Expr> {
    match &l.init {
        Some(init) if init.diverge.is_none() => Ok(&init.expr),
        _ => Err("expected a plain let initializer"),
    }
}

fn scan(file: &syn::File) -> Value {
    let mut attrs = Attributes::default();
    attrs.visit_file(file);
    let mut names = HashSet::new();
    let isolated = !attrs.0
        && file
            .items
            .iter()
            .all(|item| matches!(item, Item::Fn(f) if names.insert(f.sig.ident.to_string())));
    let (mut functions, mut rejected) = (Vec::new(), Vec::new());
    for item in &file.items {
        let Item::Fn(f) = item else { continue };
        let result = if attrs.0 {
            Err("only literal documentation attributes are supported")
        } else if isolated {
            lift(f)
        } else {
            Err("expected a standalone file with distinct functions only")
        };
        match result {
            Ok(v) => functions.push(v),
            Err(why) => rejected.push(json!({"name": f.sig.ident.to_string(), "reason": why})),
        }
    }
    json!({"functions":functions,"rejected":rejected})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [path] = args.as_slice() else {
        return Err("usage: pare-fold-front <source.rs>".into());
    };
    let source = std::fs::read_to_string(path)?;
    println!("{}", scan(&syn::parse_file(&source)?));
    Ok(())
}

#[cfg(test)]
mod tests;
