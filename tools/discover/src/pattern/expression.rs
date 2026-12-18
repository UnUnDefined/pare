//! Lower a closed set of elementwise u32 operations. Inlining let bindings
//! can expand trees exponentially, so budget the expanded tree at each node.
use super::{bind, binding, Check, Form};
use serde_json::Value;
use syn::{parse_quote, BinOp, Expr, Lit, Pat, Stmt, Type, UnOp};

#[derive(Clone)]
struct Node {
    ir: Value,
    depth: usize,
    size: usize,
}

impl Node {
    fn leaf(ir: impl Into<Value>) -> Self {
        Self {
            ir: ir.into(),
            depth: 1,
            size: 1,
        }
    }

    fn binary(op: &str, x: Self, y: Self) -> Check<Self> {
        let size = 1 + x.size + y.size;
        let depth = 1 + x.depth.max(y.depth);
        if size > 63 || depth > 16 {
            return Err("expanded expression exceeds 63 nodes or 16 levels");
        }
        Ok(Self {
            ir: Value::Array(vec![op.into(), x.ir, y.ir]),
            depth,
            size,
        })
    }
}

fn number(expr: &Expr) -> Option<u32> {
    if let Expr::Path(_) = expr {
        let max: Expr = parse_quote!(u32::MAX);
        let min: Expr = parse_quote!(u32::MIN);
        if expr == &max {
            return Some(u32::MAX);
        }
        if expr == &min {
            return Some(0);
        }
    }
    let Expr::Lit(lit) = expr else { return None };
    let Lit::Int(n) = &lit.lit else { return None };
    if !lit.attrs.is_empty() || !matches!(n.suffix(), "" | "u32") {
        return None;
    }
    n.base10_parse().ok()
}

struct Scope {
    values: Vec<(Expr, Node)>,
    receivers: Vec<(Expr, Node)>,
}

impl Scope {
    fn new(form: &Form<'_>) -> Self {
        let mut values = vec![(form.target.clone(), Node::leaf("dst"))];
        if let Some(input) = &form.input {
            values.push((input.clone(), Node::leaf("src")));
        }
        if let Some(k) = form.args.scale {
            values.push((parse_quote!(#k), Node::leaf("k")));
        }
        let mut receivers = Vec::new();
        if let Some(d) = &form.dst_ref {
            receivers.push((d.clone(), Node::leaf("dst")));
        }
        if let Some(s) = &form.src_ref {
            receivers.push((s.clone(), Node::leaf("src")));
        }
        Self { values, receivers }
    }

    fn expr(&self, expr: &Expr, depth: usize, receiver: bool) -> Check<Node> {
        // Independent of the expanded IR budget, bound nesting in the input.
        if depth > 48 {
            return Err("expression syntax nested too deeply");
        }
        if let Some((_, node)) = self.values.iter().find(|(key, _)| key == expr) {
            return Ok(node.clone());
        }
        if let Some(value) = number(expr) {
            return Ok(Node::leaf(value));
        }
        let child = |e: &Expr| self.expr(e, depth + 1, false);
        match expr {
            Expr::Paren(p) if p.attrs.is_empty() => self.expr(&p.expr, depth + 1, receiver),
            Expr::Lit(_) => Err("expected a u32 integer literal"),
            Expr::Unary(e) if e.attrs.is_empty() && matches!(e.op, UnOp::Not(_)) => {
                Node::binary("xor", child(&e.expr)?, Node::leaf(u32::MAX))
            }
            Expr::Binary(b) if b.attrs.is_empty() => {
                let op = match b.op {
                    BinOp::BitXor(_) => "xor",
                    BinOp::BitAnd(_) => "and",
                    BinOp::BitOr(_) => "or",
                    BinOp::Shl(_) | BinOp::Shr(_) => {
                        let bits = number(&b.right)
                            .filter(|n| *n < 32)
                            .ok_or("shift needs a literal below 32")?;
                        let shift = if matches!(b.op, BinOp::Shl(_)) {
                            "shl"
                        } else {
                            "shr"
                        };
                        return Node::binary(shift, child(&b.left)?, Node::leaf(bits));
                    }
                    _ => {
                        return Err(
                            "unsupported operator, use explicit wrapping or saturating methods",
                        )
                    }
                };
                Node::binary(op, child(&b.left)?, child(&b.right)?)
            }
            Expr::MethodCall(call)
                if call.attrs.is_empty() && call.turbofish.is_none() && call.args.len() == 1 =>
            {
                let op = match call.method.to_string().as_str() {
                    "wrapping_add" => "add",
                    "wrapping_sub" => "sub",
                    "wrapping_mul" => "mul",
                    "wrapping_shl" => "shl",
                    "wrapping_shr" => "shr",
                    "rotate_left" | "rotate_right" => {
                        let value = self.expr(&call.receiver, depth + 1, true)?;
                        let bits =
                            number(&call.args[0]).ok_or("rotate needs a literal count")? % 32;
                        let left = if call.method == "rotate_left" {
                            bits
                        } else {
                            (32 - bits) % 32
                        };
                        if left == 0 {
                            return Ok(value);
                        }
                        return Node::binary(
                            "or",
                            Node::binary("shl", value.clone(), Node::leaf(left))?,
                            Node::binary("shr", value, Node::leaf(32 - left))?,
                        );
                    }
                    "saturating_add" => "sat_add",
                    "saturating_sub" => "sat_sub",
                    "min" => "min",
                    "max" => "max",
                    _ => return Err("unsupported method"),
                };
                // Ord methods on &u32 may operate on references. Only primitive
                // integer methods can implicitly dereference a loop variable.
                let x = self.expr(&call.receiver, depth + 1, !matches!(op, "min" | "max"))?;
                let y = if matches!(op, "shl" | "shr") {
                    let n =
                        number(&call.args[0]).ok_or("wrapping shift needs a literal count")? % 32;
                    Node::leaf(n)
                } else {
                    child(&call.args[0])?
                };
                Node::binary(op, x, y)
            }
            Expr::Path(_) if receiver => self
                .receivers
                .iter()
                .find(|(key, _)| key == expr)
                .map(|(_, value)| value.clone())
                .ok_or("unknown lane value"),
            Expr::Index(_) => Err("only current-index accesses are supported"),
            _ => Err("unsupported expression or nonlocal value"),
        }
    }
}

pub(super) fn lower<'a>(form: &mut Form<'a>) -> Check<Value> {
    let [locals @ .., Stmt::Expr(store, _)] = form.stmts else {
        return Err("missing final lane assignment");
    };
    if locals.len() > 8 {
        return Err("more than eight local bindings");
    }
    let mut scope = Scope::new(form);
    for stmt in locals {
        let Stmt::Local(local) = stmt else {
            return Err("expected immutable bindings and one assignment");
        };
        let Some(init) = &local.init else {
            return Err("uninitialized local");
        };
        if !local.attrs.is_empty() || init.diverge.is_some() {
            return Err("local attributes or let-else");
        }
        let pat = match &local.pat {
            Pat::Type(ty) => {
                let expected: Type = parse_quote!(u32);
                if !ty.attrs.is_empty() || *ty.ty != expected {
                    return Err("expected a u32 local");
                }
                &*ty.pat
            }
            pat => pat,
        };
        if !matches!(pat, Pat::Ident(id) if id.mutability.is_none()) {
            return Err("expected immutable local name");
        }
        let name = binding(pat).ok_or("local pattern")?;
        bind(&mut form.args.names, name)?;
        let value = scope.expr(&init.expr, 0, false)?;
        scope.values.push((parse_quote!(#name), value));
    }
    let result = match store {
        Expr::Assign(a) if a.attrs.is_empty() && *a.left == form.target => {
            scope.expr(&a.right, 0, false)?
        }
        Expr::Binary(b) if b.attrs.is_empty() && *b.left == form.target => {
            let op = match b.op {
                BinOp::BitXorAssign(_) => "xor",
                BinOp::BitAndAssign(_) => "and",
                BinOp::BitOrAssign(_) => "or",
                _ => return Err("unsupported compound assignment"),
            };
            Node::binary(op, Node::leaf("dst"), scope.expr(&b.right, 0, false)?)?
        }
        _ => return Err("expected one assignment to the current destination element"),
    };
    Ok(result.ir)
}
