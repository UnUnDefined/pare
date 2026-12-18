//! Conservative, syntax-only matching for pure operations on u32 slices.
//! Name resolution (including assert_eq! and u32) remains a review obligation.
//! The general expression lowerer and the original kernel matcher share the
//! loop and argument checks, but only the latter selects existing Rattle code.

mod expression;

use serde_json::{json, Value};
use syn::{
    parse_quote, punctuated::Punctuated, Block, Expr, FnArg, Ident, Pat, Signature, Stmt, Token,
    Type,
};

#[derive(Debug)]
pub struct Match {
    pub dst: String,
    pub src: String,
    pub scale: String,
}

type Check<T> = Result<T, &'static str>;

fn binding(pat: &Pat) -> Option<&Ident> {
    let Pat::Ident(var) = pat else { return None };
    (var.attrs.is_empty() && var.by_ref.is_none() && var.subpat.is_none()).then_some(&var.ident)
}

fn bind<'a>(names: &mut Vec<&'a Ident>, name: &'a Ident) -> Check<()> {
    use syn::ext::IdentExt;
    if names.iter().any(|n| name.unraw() == n.unraw()) {
        return Err("shadowed or repeated binding");
    }
    names.push(name);
    Ok(())
}

struct Args<'a> {
    dst: &'a Ident,
    src: Option<&'a Ident>,
    scale: Option<&'a Ident>,
    order: Vec<&'static str>,
    names: Vec<&'a Ident>,
}

fn parameters(sig: &Signature) -> Check<Args<'_>> {
    if !(1..=3).contains(&sig.inputs.len())
        || sig.abi.is_some()
        || sig.asyncness.is_some()
        || sig.constness.is_some()
        || sig.unsafety.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || !matches!(sig.output, syn::ReturnType::Default)
    {
        return Err("expected a simple Rust function with one to three parameters");
    }
    let (mut dst, mut src, mut scale) = (None, None, None);
    let mut names = Vec::new();
    let mut order = Vec::new();
    let out_type: Type = parse_quote!(&mut [u32]);
    let in_type: Type = parse_quote!(&[u32]);
    let scalar_type: Type = parse_quote!(u32);
    for arg in &sig.inputs {
        let FnArg::Typed(arg) = arg else {
            return Err("self parameter");
        };
        if !arg.attrs.is_empty() {
            return Err("parameter attributes");
        }
        let name = binding(&arg.pat).ok_or("parameter pattern")?;
        bind(&mut names, name)?;
        if *arg.ty == out_type && dst.is_none() {
            dst = Some(name);
            order.push("dst");
        } else if *arg.ty == in_type && src.is_none() {
            src = Some(name);
            order.push("src");
        } else if *arg.ty == scalar_type && scale.is_none() {
            scale = Some(name);
            order.push("k");
        } else {
            return Err("expected &mut [u32], optional &[u32] and optional u32");
        }
    }
    Ok(Args {
        dst: dst.ok_or("missing &mut [u32] destination")?,
        src,
        scale,
        order,
        names,
    })
}

fn length_guard(stmt: &Stmt, dst: &Ident, src: &Ident) -> bool {
    let Stmt::Macro(check) = stmt else {
        return false;
    };
    if !check.attrs.is_empty() || check.semi_token.is_none() {
        return false;
    }
    let Ok(tokens) = check
        .mac
        .parse_body_with(Punctuated::<Expr, Token![,]>::parse_terminated)
    else {
        return false;
    };
    let d: Expr = parse_quote!(#dst.len());
    let s: Expr = parse_quote!(#src.len());
    if check.mac.path.is_ident("assert_eq") && tokens.len() == 2 {
        (tokens[0] == d && tokens[1] == s) || (tokens[0] == s && tokens[1] == d)
    } else if check.mac.path.is_ident("assert") && tokens.len() == 1 {
        let left: Expr = parse_quote!(#d == #s);
        let right: Expr = parse_quote!(#s == #d);
        tokens[0] == left || tokens[0] == right
    } else {
        false
    }
}

/// The only places a lane can read. Reference variables are valid as method
/// receivers even when the source omitted the explicit dereference.
struct Form<'a> {
    args: Args<'a>,
    target: Expr,
    input: Option<Expr>,
    dst_ref: Option<Expr>,
    src_ref: Option<Expr>,
    stmts: &'a [Stmt],
}

fn indexed<'a>(mut args: Args<'a>, i: &'a Ident, stmts: &'a [Stmt]) -> Check<Form<'a>> {
    bind(&mut args.names, i)?;
    let dst = args.dst;
    let input = args.src.map(|src| parse_quote!(#src[#i]));
    Ok(Form {
        args,
        target: parse_quote!(#dst[#i]),
        input,
        dst_ref: None,
        src_ref: None,
        stmts,
    })
}

fn for_loop<'a>(mut args: Args<'a>, expr: &'a syn::ExprForLoop) -> Check<Form<'a>> {
    if !expr.attrs.is_empty() || expr.label.is_some() {
        return Err("loop attributes or label");
    }
    let dst = args.dst;
    let stmts = &expr.body.stmts;
    if let Some(i) = binding(&expr.pat) {
        for name in [Some(dst), args.src].into_iter().flatten() {
            let range: Expr = parse_quote!(0..#name.len());
            if range == *expr.expr {
                return indexed(args, i, stmts);
            }
        }
        let iters: [Expr; 2] = [parse_quote!(#dst), parse_quote!(#dst.iter_mut())];
        if args.src.is_some() || !iters.contains(&expr.expr) {
            return Err("expected a full slice range or mutable iterator");
        }
        bind(&mut args.names, i)?;
        return Ok(Form {
            args,
            target: parse_quote!(*#i),
            input: None,
            dst_ref: Some(parse_quote!(#i)),
            src_ref: None,
            stmts,
        });
    }

    let src = args.src.ok_or("expected a single loop variable")?;
    let Pat::Tuple(pair) = &*expr.pat else {
        return Err("expected a pair of loop variables");
    };
    if pair.elems.len() != 2 || !pair.attrs.is_empty() {
        return Err("expected a pair of loop variables");
    }
    let d = binding(&pair.elems[0]).ok_or("destination pattern")?;
    let (s, input, src_ref) = match &pair.elems[1] {
        Pat::Reference(pat) if pat.mutability.is_none() && pat.attrs.is_empty() => {
            let s = binding(&pat.pat).ok_or("source pattern")?;
            (s, parse_quote!(#s), None)
        }
        pat => {
            let s = binding(pat).ok_or("source pattern")?;
            (s, parse_quote!(*#s), Some(parse_quote!(#s)))
        }
    };
    let iters: [Expr; 2] = [
        parse_quote!(#dst.iter_mut().zip(#src)),
        parse_quote!(#dst.iter_mut().zip(#src.iter())),
    ];
    if !iters.contains(&expr.expr) {
        return Err("expected direct zip of the two slices");
    }
    bind(&mut args.names, d)?;
    bind(&mut args.names, s)?;
    Ok(Form {
        args,
        target: parse_quote!(*#d),
        input: Some(input),
        dst_ref: Some(parse_quote!(#d)),
        src_ref,
        stmts,
    })
}

fn while_loop<'a>(args: Args<'a>, init: &'a Stmt, expr: &'a syn::ExprWhile) -> Check<Form<'a>> {
    let [stmts @ .., Stmt::Expr(step, _)] = expr.body.stmts.as_slice() else {
        return Err("missing counter increment");
    };
    if !expr.attrs.is_empty() || expr.label.is_some() {
        return Err("loop attributes or label");
    }
    let Stmt::Local(local) = init else {
        return Err("missing counter declaration");
    };
    let pat = match &local.pat {
        Pat::Type(ty) => &*ty.pat,
        pat => pat,
    };
    let i = binding(pat).ok_or("counter pattern")?;
    let starts: [Stmt; 3] = [
        parse_quote!(let mut #i = 0;),
        parse_quote!(let mut #i: usize = 0;),
        parse_quote!(let mut #i = 0usize;),
    ];
    let steps: [Expr; 2] = [parse_quote!(#i += 1), parse_quote!(#i = #i + 1)];
    if !starts.contains(init) || !steps.contains(step) {
        return Err("expected a zero-based unit-stride counter");
    }
    for name in [Some(args.dst), args.src].into_iter().flatten() {
        let test: Expr = parse_quote!(#i < #name.len());
        if test == *expr.cond {
            return indexed(args, i, stmts);
        }
    }
    Err("expected index < slice.len()")
}

fn analyze<'a>(sig: &'a Signature, block: &'a Block, loop_expr: &Expr) -> Check<Form<'a>> {
    let args = parameters(sig)?;
    let mut rest = block.stmts.as_slice();
    if let Some(src) = args.src {
        let Some((guard, remaining)) = rest.split_first() else {
            return Err("missing length guard");
        };
        if !length_guard(guard, args.dst, src) {
            return Err("two slices require an unconditional equal-length assertion");
        }
        rest = remaining;
    }
    match rest {
        [Stmt::Expr(body @ Expr::ForLoop(expr), _)] if body == loop_expr => for_loop(args, expr),
        [init, Stmt::Expr(body @ Expr::While(expr), _)] if body == loop_expr => {
            while_loop(args, init, expr)
        }
        _ => Err("expected one complete for loop or counter-based while loop"),
    }
}

fn operands<'a>(expr: &'a Expr, name: &str) -> Option<(&'a Expr, &'a Expr)> {
    let Expr::MethodCall(call) = expr else {
        return None;
    };
    if call.method != name
        || call.turbofish.is_some()
        || !call.attrs.is_empty()
        || call.args.len() != 1
    {
        return None;
    }
    Some((&call.receiver, &call.args[0]))
}

/// Retain the narrow original shape for add_scaled's Rattle preview.
pub fn recognize(sig: &Signature, block: &Block, loop_expr: &Expr) -> Option<Match> {
    let form = analyze(sig, block, loop_expr).ok()?;
    let (src, scale) = (form.args.src?, form.args.scale?);
    let [Stmt::Expr(Expr::Assign(assign), _)] = form.stmts else {
        return None;
    };
    if !assign.attrs.is_empty() || *assign.left != form.target {
        return None;
    }
    let (old, product) = operands(&assign.right, "wrapping_add")?;
    let target = &form.target;
    let valid_old = if let Some(d) = form.dst_ref {
        let deref: Expr = parse_quote!((#target));
        *old == d || *old == deref
    } else {
        old == target
    };
    if !valid_old {
        return None;
    }
    let (x, y) = operands(product, "wrapping_mul")?;
    let scalar: Expr = parse_quote!(#scale);
    let input = form.input?;
    if !((*x == input && *y == scalar) || (*x == scalar && *y == input)) {
        return None;
    }
    Some(Match {
        dst: form.args.dst.to_string(),
        src: src.to_string(),
        scale: scale.to_string(),
    })
}

/// Produce data for the experimental synthesis backend. Never pass input
/// expressions through as source text.
pub fn lower(sig: &Signature, block: &Block, loop_expr: &Expr) -> Check<Value> {
    let mut form = analyze(sig, block, loop_expr)?;
    let expr = expression::lower(&mut form)?;
    let args = form.args;
    Ok(json!({
        "dst": args.dst.to_string(),
        "src": args.src.map(ToString::to_string),
        "scale": args.scale.map(ToString::to_string),
        "order": args.order,
        "expr": expr,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loop_in(f: &syn::ItemFn) -> &Expr {
        f.block
            .stmts
            .iter()
            .find_map(|stmt| match stmt {
                Stmt::Expr(e @ (Expr::ForLoop(_) | Expr::While(_)), _) => Some(e),
                _ => None,
            })
            .unwrap()
    }

    fn recognize_source(source: &str) -> Option<Match> {
        let f = syn::parse_str::<syn::ItemFn>(source).unwrap();
        recognize(&f.sig, &f.block, loop_in(&f))
    }

    fn lower_source(source: &str) -> Check<Value> {
        let f = syn::parse_str::<syn::ItemFn>(source).unwrap();
        lower(&f.sig, &f.block, loop_in(&f))
    }

    const INDEXED: &str = "fn update(factor: u32, a: &mut [u32], b: &[u32]) {
        assert_eq!(b.len(), a.len());
        for i in 0..a.len() {
            a[i] = a[i].wrapping_add(b[i].wrapping_mul(factor));
        }
    }";
    const WHILE: &str = "fn update(factor: u32, a: &mut [u32], b: &[u32]) {
        assert!(b.len() == a.len());
        let mut index: usize = 0;
        while index < b.len() {
            a[index] = a[index].wrapping_add(factor.wrapping_mul(b[index]));
            index += 1;
        }
    }";
    const ZIPPED: &str = "fn update(factor: u32, a: &mut [u32], b: &[u32]) {
        assert_eq!(a.len(), b.len());
        for (d, &s) in a.iter_mut().zip(b) {
            *d = d.wrapping_add(factor.wrapping_mul(s));
        }
    }";

    #[test]
    fn tracks_parameters_by_role_across_loop_forms() {
        let refs = ZIPPED
            .replace("&s)", "s)")
            .replace(".zip(b)", ".zip(b.iter())")
            .replace("d.wrapping", "(*d).wrapping")
            .replace("mul(s)", "mul(*s)");
        for source in [INDEXED, WHILE, ZIPPED, &refs] {
            let result = recognize_source(source).unwrap_or_else(|| panic!("{source}"));
            assert_eq!(
                (
                    result.dst.as_str(),
                    result.src.as_str(),
                    result.scale.as_str()
                ),
                ("a", "b", "factor")
            );
        }
    }

    #[test]
    fn rejects_near_misses() {
        for (source, old, new) in [
            (INDEXED, "assert_eq!(b.len(), a.len());", ""),
            (INDEXED, "assert_eq!", "debug_assert_eq!"),
            (INDEXED, "assert_eq!", "#[cfg(test)] assert_eq!"),
            (INDEXED, "assert_eq!", "user::assert_eq!"),
            (INDEXED, "b.len(), a.len()", "b.len(), b.len()"),
            (INDEXED, "0..", "1.."),
            (INDEXED, "b[i]", "b[i + 1]"),
            (INDEXED, "a[i] =", "a[0] ="),
            (INDEXED, "factor: u32", "factor: usize"),
            (INDEXED, "update(", "update<T>("),
            (INDEXED, "fn ", "unsafe fn "),
            (INDEXED, "wrapping_add", "saturating_add"),
            (INDEXED, "b[i].wrapping_mul(factor)", "b[i] * factor"),
            (INDEXED, "a[i] =", "log(i); a[i] ="),
            (INDEXED, "for i", "#[cfg(test)] for i"),
            (INDEXED, "for i", "let factor = 1u32; for i"),
            (WHILE, "index += 1", "index += 2"),
            (WHILE, "usize = 0", "usize = 1"),
            (WHILE, "index <", "index <="),
            (ZIPPED, "zip(b)", "zip(b.iter().rev())"),
            (ZIPPED, "&s)", "&factor)"),
            (ZIPPED, "&s)", "&r#factor)"),
            (ZIPPED, "*d =", "*d += 1; *d ="),
        ] {
            let test = source.replace(old, new);
            assert_ne!(test, source);
            assert!(recognize_source(&test).is_none(), "{test}");
        }
        let shadow = ZIPPED
            .replace("&s)", "&factor)")
            .replace("mul(s)", "mul(factor)");
        assert!(recognize_source(&shadow).is_none());
    }

    #[test]
    fn unrelated_loop_is_never_selected() {
        let f = syn::parse_str::<syn::ItemFn>(INDEXED).unwrap();
        let other: Expr = parse_quote!(for i in 0..a.len() {
            a[i] = 0;
        });
        assert!(recognize(&f.sig, &f.block, &other).is_none());
    }

    #[test]
    fn lower_all_loop_forms_and_preserve_parameter_order() {
        let mut expected = json!({
            "dst":"a","src":"b","scale":"factor","order":["k","dst","src"],
            "expr":["add","dst",["mul","src","k"]],
        });
        assert_eq!(lower_source(INDEXED).unwrap(), expected);
        expected["expr"][2] = json!(["mul", "k", "src"]);
        for source in [WHILE, ZIPPED] {
            assert_eq!(lower_source(source).unwrap(), expected);
        }
        let no_scale = "fn update(b: &[u32], a: &mut [u32]) {
            assert_eq!(a.len(), b.len());
            for (d, s) in a.iter_mut().zip(b.iter()) {
                let x: u32 = s.saturating_sub(0x10u32);
                *d = (*d).max(x).min(100);
            }
        }";
        assert_eq!(
            lower_source(no_scale).unwrap(),
            json!({
                "dst":"a","src":"b","scale":null,"order":["src","dst"],
                "expr":["min",["max","dst",["sat_sub","src",16]],100],
            })
        );
        let extra = INDEXED.replace("a[i] = a[i]", "let x = a[i]; a[i] = x");
        assert!(lower_source(&extra).is_ok());
        assert!(recognize_source(&extra).is_none());
    }

    #[test]
    fn lower_in_place_and_compound_stores() {
        let unary = "fn update(buf: &mut [u32]) {
            for d in buf {
                let left = d.wrapping_shl(31);
                let right = (*d).wrapping_shr(0u32);
                *d = !(left | right) & 255;
            }
        }";
        assert_eq!(
            lower_source(unary).unwrap(),
            json!({
                "dst":"buf","src":null,"scale":null,"order":["dst"],
                "expr":["and",["xor",["or",["shl","dst",31],["shr","dst",0]],u32::MAX],255],
            })
        );
        let compound = "fn mask(buf: &mut [u32], m: u32) {
            for d in buf.iter_mut() { *d ^= m.wrapping_sub(d.saturating_add(2)); }
        }";
        assert_eq!(
            lower_source(compound).unwrap(),
            json!({
                "dst":"buf","src":null,"scale":"m","order":["dst","k"],
                "expr":["xor","dst",["sub","k",["sat_add","dst",2]]],
            })
        );
    }

    #[test]
    fn normalize_constant_shifts_and_rotations() {
        for (rhs, expected) in [
            ("*d << 5", json!(["shl", "dst", 5])),
            ("d.wrapping_shr(33)", json!(["shr", "dst", 1])),
            ("d.rotate_left(64)", json!("dst")),
            (
                "d.rotate_right(1)",
                json!(["or", ["shl", "dst", 31], ["shr", "dst", 1]]),
            ),
            ("u32::MAX", json!(u32::MAX)),
        ] {
            let f = format!("fn f(a:&mut [u32]) {{ for d in a {{ *d={rhs}; }} }}");
            assert_eq!(lower_source(&f).unwrap()["expr"], expected);
        }
    }

    #[test]
    fn reject_nonlocal_effects_and_nonwrapping_arithmetic() {
        for body in [
            "a[i] = b[i] + factor;",
            "a[i] = factor * 2;",
            "a[i] -= factor;",
            "a[i] = b[i] << 32;",
            "a[i] = b[i].rotate_left(factor);",
            "a[i] = a[i].wrapping_shr(factor);",
            "a[i] = b[i-1];",
            "a[0] = b[i];",
            "a[i] = f(b[i]);",
            "a[i] = K;",
            "a[i] = b[i].checked_add(factor).unwrap();",
            "a[i] = 0; a[i] = b[i];",
            "a[i] = 4294967296;",
            "a[i] = 2u64;",
            "a[i] = i as u32;",
            "a[i] = if factor > 0 { b[i] } else { 0 };",
            "let factor = 1; a[i] = factor;",
            "let mut x = b[i]; a[i] = x;",
            "let x = hidden(); a[i] = 0;",
            "#[cfg(test)] let x = 5; a[i] = x;",
            "#[cfg(test)] a[i] = b[i];",
            "let x: i32 = 1; a[i] = x;",
            "a[i] = 1.0;",
            "a[i] = unsafe { b[i] };",
        ] {
            let source =
                INDEXED.replace("a[i] = a[i].wrapping_add(b[i].wrapping_mul(factor));", body);
            assert!(lower_source(&source).is_err(), "{body}");
        }
        for (old, new) in [
            ("assert_eq!", "debug_assert_eq!"),
            ("assert_eq!", "#[cfg(test)] assert_eq!"),
            ("assert_eq!(b.len(), a.len());", ""),
            ("for i", "#[cfg(debug)] for i"),
            ("factor: u32", "factor: &[u32]"),
            ("fn update(", "fn update<T>("),
            ("0..a.len()", "0..a.len() - 1"),
            ("factor: u32", "factor: MyU32"),
        ] {
            let source = INDEXED.replace(old, new);
            assert!(lower_source(&source).is_err(), "{source}");
        }
    }

    #[test]
    fn enforce_expanded_expression_limits() {
        let body = |s: &str| format!("fn x(a: &mut [u32]) {{ for d in a {{ {s} }} }}");
        let mut lets = String::from("let x0 = *d;");
        for i in 1..=6 {
            let prev = i - 1;
            lets.push_str(&format!("let x{i} = x{prev} ^ x{prev};"));
            let src = body(&format!("{lets} *d = x{i};"));
            assert_eq!(lower_source(&src).is_ok(), i <= 5);
        }
        let deep = format!("*d = {}*d;", "!".repeat(16));
        assert!(lower_source(&body(&deep)).is_err());
        let locals = (0..9)
            .map(|i| format!("let x{i} = 1u32;"))
            .collect::<String>();
        assert!(lower_source(&body(&format!("{locals} *d = x8;"))).is_err());
    }
}
