//! Recognize a small, explicit syntax for the existing add_scaled contract.
//! Name resolution (including the meaning of assert_eq! and u32) remains a
//! review obligation. A match is only a lead for benchmarking.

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

fn binding(pat: &Pat) -> Option<&Ident> {
    let Pat::Ident(var) = pat else { return None };
    (var.attrs.is_empty() && var.by_ref.is_none() && var.subpat.is_none()).then_some(&var.ident)
}

fn distinct(names: &[&Ident]) -> bool {
    use syn::ext::IdentExt;
    names
        .iter()
        .enumerate()
        .all(|(i, name)| names[..i].iter().all(|other| name.unraw() != other.unraw()))
}

struct Args<'a> {
    dst: &'a Ident,
    src: &'a Ident,
    scale: &'a Ident,
}

fn parameters(sig: &Signature) -> Option<Args<'_>> {
    if sig.inputs.len() != 3
        || sig.abi.is_some()
        || sig.asyncness.is_some()
        || sig.constness.is_some()
        || sig.unsafety.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || !matches!(sig.output, syn::ReturnType::Default)
    {
        return None;
    }
    let (mut dst, mut src, mut scale) = (None, None, None);
    let out_type: Type = parse_quote!(&mut [u32]);
    let in_type: Type = parse_quote!(&[u32]);
    let scalar_type: Type = parse_quote!(u32);
    for arg in &sig.inputs {
        let FnArg::Typed(arg) = arg else { return None };
        if !arg.attrs.is_empty() {
            return None;
        }
        let name = binding(&arg.pat)?;
        if *arg.ty == out_type {
            dst = Some(name);
        } else if *arg.ty == in_type {
            src = Some(name);
        } else if *arg.ty == scalar_type {
            scale = Some(name);
        }
    }
    let (dst, src, scale) = (dst?, src?, scale?);
    distinct(&[dst, src, scale]).then_some(Args { dst, src, scale })
}

fn length_guard(stmt: &Stmt, args: &Args<'_>) -> bool {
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
    let (dst, src) = (args.dst, args.src);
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

fn update(stmt: &Stmt, target: Expr, previous: &[Expr], source: Expr, k: &Ident) -> Option<()> {
    let Stmt::Expr(Expr::Assign(assign), _) = stmt else {
        return None;
    };
    if !assign.attrs.is_empty() || *assign.left != target {
        return None;
    }
    let (old, product) = operands(&assign.right, "wrapping_add")?;
    if !previous.contains(old) {
        return None;
    }
    let (x, y) = operands(product, "wrapping_mul")?;
    let scale: Expr = parse_quote!(#k);
    ((*x == source && *y == scale) || (*x == scale && *y == source)).then_some(())
}

fn indexed(stmt: &Stmt, i: &Ident, args: &Args<'_>) -> Option<()> {
    let (dst, src, scale) = (args.dst, args.src, args.scale);
    if !distinct(&[dst, src, scale, i]) {
        return None;
    }
    let target: Expr = parse_quote!(#dst[#i]);
    update(
        stmt,
        target.clone(),
        &[target],
        parse_quote!(#src[#i]),
        scale,
    )
}

fn for_loop(expr: &syn::ExprForLoop, args: &Args<'_>) -> Option<()> {
    let [stmt] = expr.body.stmts.as_slice() else {
        return None;
    };
    if !expr.attrs.is_empty() || expr.label.is_some() {
        return None;
    }
    let (dst, src, scale) = (args.dst, args.src, args.scale);
    if let Some(i) = binding(&expr.pat) {
        let ranges: [Expr; 2] = [parse_quote!(0..#dst.len()), parse_quote!(0..#src.len())];
        if ranges.contains(&expr.expr) {
            return indexed(stmt, i, args);
        }
        return None;
    }

    let Pat::Tuple(pair) = &*expr.pat else {
        return None;
    };
    if pair.elems.len() != 2 || !pair.attrs.is_empty() {
        return None;
    }
    let d = binding(&pair.elems[0])?;
    let (s, input) = match &pair.elems[1] {
        Pat::Reference(pat) if pat.mutability.is_none() && pat.attrs.is_empty() => {
            let s = binding(&pat.pat)?;
            (s, parse_quote!(#s))
        }
        pat => {
            let s = binding(pat)?;
            (s, parse_quote!(*#s))
        }
    };
    let iters: [Expr; 2] = [
        parse_quote!(#dst.iter_mut().zip(#src)),
        parse_quote!(#dst.iter_mut().zip(#src.iter())),
    ];
    if !distinct(&[dst, src, scale, d, s]) || !iters.contains(&expr.expr) {
        return None;
    }
    update(
        stmt,
        parse_quote!(*#d),
        &[parse_quote!(#d), parse_quote!((*#d))],
        input,
        scale,
    )
}

fn while_loop(init: &Stmt, expr: &syn::ExprWhile, args: &Args<'_>) -> Option<()> {
    let [stmt, Stmt::Expr(step, _)] = expr.body.stmts.as_slice() else {
        return None;
    };
    if !expr.attrs.is_empty() || expr.label.is_some() {
        return None;
    }
    let Stmt::Local(local) = init else {
        return None;
    };
    let pat = match &local.pat {
        Pat::Type(ty) => &*ty.pat,
        pat => pat,
    };
    let i = binding(pat)?;
    let (dst, src) = (args.dst, args.src);
    let starts: [Stmt; 3] = [
        parse_quote!(let mut #i = 0;),
        parse_quote!(let mut #i: usize = 0;),
        parse_quote!(let mut #i = 0usize;),
    ];
    let tests: [Expr; 2] = [parse_quote!(#i < #dst.len()), parse_quote!(#i < #src.len())];
    let steps: [Expr; 2] = [parse_quote!(#i += 1), parse_quote!(#i = #i + 1)];
    if !starts.contains(init) || !tests.contains(&expr.cond) || !steps.contains(step) {
        return None;
    }
    indexed(stmt, i, args)
}

pub fn recognize(sig: &Signature, block: &Block, loop_expr: &Expr) -> Option<Match> {
    let args = parameters(sig)?;
    let [guard, rest @ ..] = block.stmts.as_slice() else {
        return None;
    };
    if !length_guard(guard, &args) {
        return None;
    }
    match rest {
        [Stmt::Expr(body @ Expr::ForLoop(expr), _)] if body == loop_expr => for_loop(expr, &args)?,
        [init, Stmt::Expr(body @ Expr::While(expr), _)] if body == loop_expr => {
            while_loop(init, expr, &args)?
        }
        _ => return None,
    }
    Some(Match {
        dst: args.dst.to_string(),
        src: args.src.to_string(),
        scale: args.scale.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recognize_source(source: &str) -> Option<Match> {
        let f = syn::parse_str::<syn::ItemFn>(source).unwrap();
        let expr = f
            .block
            .stmts
            .iter()
            .find_map(|stmt| match stmt {
                Stmt::Expr(e @ (Expr::ForLoop(_) | Expr::While(_)), _) => Some(e),
                _ => None,
            })
            .unwrap();
        recognize(&f.sig, &f.block, expr)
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
}
