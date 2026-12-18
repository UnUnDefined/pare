//! Source-only front end for the loop scanner. No macro expansion or Cargo
//! invocation in the project being scanned. The Python driver owns traversal.
mod pattern;

use proc_macro2::LineColumn;
use quote::ToTokens;
use serde_json::{json, Value};
use std::{collections::BTreeSet, fs, io};
use syn::{
    spanned::Spanned,
    visit::{self, Visit},
    Block, Expr, Signature,
};

/// Iterator consumers are leads only. Method resolution needs rustc. A lazy
/// adapter such as map on its own does not establish that a loop ran.
fn consumer(call: &syn::ExprMethodCall) -> bool {
    let arity = match call.method.to_string().as_str() {
        "sum" | "product" | "collect" | "unzip" | "count" | "max" | "min" => 0,
        "for_each" | "try_for_each" | "reduce" | "try_reduce" | "all" | "any" | "find"
        | "rfind" | "find_map" | "try_find" | "position" | "rposition" | "partition" | "max_by"
        | "min_by" | "max_by_key" | "min_by_key" => 1,
        "fold" | "try_fold" | "rfold" | "try_rfold" => 2,
        _ => return false,
    };
    call.args.len() == arity
}

fn loop_kind(expr: &Expr) -> Option<(String, LineColumn)> {
    Some(match expr {
        Expr::ForLoop(e) => ("for".into(), e.for_token.span.start()),
        Expr::Loop(e) => ("loop".into(), e.loop_token.span.start()),
        Expr::While(e) => (
            if matches!(*e.cond, Expr::Let(_)) {
                "while let"
            } else {
                "while"
            }
            .into(),
            e.while_token.span.start(),
        ),
        Expr::MethodCall(e) if consumer(e) => (format!("iterator.{}", e.method), e.span().start()),
        _ => return None,
    })
}

#[derive(Default)]
struct Scan<'ast> {
    names: Vec<String>,
    function: Option<(&'ast Signature, &'ast Block)>,
    depth: usize,
    unsafe_depth: usize,
    features: BTreeSet<&'static str>,
    loops: Vec<Value>,
    macros: usize,
}

impl<'ast> Scan<'ast> {
    fn in_function(&mut self, sig: &'ast Signature, body: &'ast Block) {
        self.names.push(sig.ident.to_string());
        let previous = self.function.replace((sig, body));
        let depth = std::mem::take(&mut self.depth);
        let unsafe_depth =
            std::mem::replace(&mut self.unsafe_depth, usize::from(sig.unsafety.is_some()));
        self.visit_signature(sig);
        self.visit_block(body);
        self.unsafe_depth = unsafe_depth;
        self.depth = depth;
        self.function = previous;
        self.names.pop();
    }

    fn record(&mut self, expr: &'ast Expr, kind: String, start: LineColumn) {
        let end = expr.span().end();
        let candidate = if self.depth == 0 {
            self.function
                .and_then(|(sig, body)| pattern::recognize(sig, body, expr))
        } else {
            None
        };
        let lowered = match (self.depth, self.function) {
            (0, Some((sig, body))) => pattern::lower(sig, body, expr),
            (0, None) => Err("outside a function"),
            _ => Err("nested loop"),
        };
        let idx = self.loops.len();
        self.loops.push(json!({
            "kind":kind, "line":start.line, "column":start.column+1,
            "end_line":end.line, "end_column":end.column+1,
            "function":self.names.join("::"), "depth": self.depth,
            "ir":lowered.as_ref().ok(), "unsupported":lowered.as_ref().err(),
            "candidate":candidate.map(|m|json!({
                "operation":"add_scaled", "dst":m.dst,"src":m.src,"scale":m.scale
            })),
        }));
        let enclosing = std::mem::take(&mut self.features);
        if self.unsafe_depth > 0 {
            self.features.insert("unsafe");
        }
        self.depth += 1;
        visit::visit_expr(self, expr);
        self.depth -= 1;
        self.loops[idx]["features"] = json!(self.features);
        self.features = enclosing;
        if self.depth > 0 {
            self.features.insert("nested loop");
        }
    }

    fn note(&mut self, e: &Expr) {
        let tag = match e {
            Expr::Index(_) => "indexing",
            Expr::Assign(_) => "assignment",
            Expr::Binary(b) => match b.op {
                syn::BinOp::AddAssign(_)
                | syn::BinOp::SubAssign(_)
                | syn::BinOp::MulAssign(_)
                | syn::BinOp::DivAssign(_)
                | syn::BinOp::RemAssign(_)
                | syn::BinOp::BitXorAssign(_)
                | syn::BinOp::BitAndAssign(_)
                | syn::BinOp::BitOrAssign(_)
                | syn::BinOp::ShlAssign(_)
                | syn::BinOp::ShrAssign(_) => "compound assignment",
                syn::BinOp::Add(_)
                | syn::BinOp::Sub(_)
                | syn::BinOp::Mul(_)
                | syn::BinOp::Div(_)
                | syn::BinOp::Rem(_)
                | syn::BinOp::BitXor(_)
                | syn::BinOp::BitAnd(_)
                | syn::BinOp::BitOr(_)
                | syn::BinOp::Shl(_)
                | syn::BinOp::Shr(_) => "arithmetic",
                _ => return,
            },
            Expr::If(_) | Expr::Match(_) => "branch",
            Expr::Return(_) | Expr::Break(_) | Expr::Continue(_) | Expr::Try(_) => {
                "control transfer"
            }
            Expr::Unsafe(_) => "unsafe",
            Expr::Await(_) | Expr::Yield(_) => "suspension",
            Expr::Call(_) => "call",
            Expr::MethodCall(call) => match call.method.to_string().as_str() {
                "iter" | "iter_mut" | "into_iter" | "zip" | "enumerate" | "len" | "chunks"
                | "chunks_mut" | "chunks_exact" | "chunks_exact_mut" => "slice or iterator",
                "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "wrapping_shl"
                | "wrapping_shr" => "wrapping arithmetic",
                _ => "method call",
            },
            _ => return,
        };
        self.features.insert(tag);
    }
}

impl<'ast> Visit<'ast> for Scan<'ast> {
    fn visit_item_mod(&mut self, m: &'ast syn::ItemMod) {
        self.names.push(m.ident.to_string());
        visit::visit_item_mod(self, m);
        self.names.pop();
    }
    fn visit_item_impl(&mut self, i: &'ast syn::ItemImpl) {
        self.names.push(i.self_ty.to_token_stream().to_string());
        visit::visit_item_impl(self, i);
        self.names.pop();
    }
    fn visit_item_trait(&mut self, t: &'ast syn::ItemTrait) {
        self.names.push(t.ident.to_string());
        visit::visit_item_trait(self, t);
        self.names.pop();
    }
    fn visit_item_fn(&mut self, f: &'ast syn::ItemFn) {
        self.in_function(&f.sig, &f.block);
    }
    fn visit_impl_item_fn(&mut self, f: &'ast syn::ImplItemFn) {
        self.in_function(&f.sig, &f.block);
    }
    fn visit_trait_item_fn(&mut self, f: &'ast syn::TraitItemFn) {
        if let Some(block) = &f.default {
            self.in_function(&f.sig, block);
        }
    }
    fn visit_macro(&mut self, _: &'ast syn::Macro) {
        self.macros += 1;
        if self.depth > 0 {
            self.features.insert("macro");
        }
    }
    fn visit_expr(&mut self, e: &'ast Expr) {
        if let Some((kind, start)) = loop_kind(e) {
            return self.record(e, kind, start);
        }
        if self.depth > 0 {
            self.note(e);
        }
        match e {
            Expr::Unsafe(_) => {
                self.unsafe_depth += 1;
                visit::visit_expr(self, e);
                self.unsafe_depth -= 1;
            }
            Expr::Closure(_) => {
                self.names.push("{closure}".to_owned());
                visit::visit_expr(self, e);
                self.names.pop();
            }
            _ => visit::visit_expr(self, e),
        }
    }
}

fn scan(text: &str) -> Result<Value, String> {
    let ast = syn::parse_file(text).map_err(|error| {
        let pos = error.span().start();
        format!("{}:{}: {error}", pos.line, pos.column + 1)
    })?;
    let mut scan = Scan::default();
    scan.visit_file(&ast);
    Ok(json!({"loops":scan.loops,"macros":scan.macros}))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let paths: Vec<String> = serde_json::from_reader(io::stdin().lock())?;
    for file in paths {
        let result = fs::read_to_string(&file)
            .map_err(|e| e.to_string())
            .and_then(|s| scan(&s));
        println!("{}", result.unwrap_or_else(|e| json!({"error":e})));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_methods_closures_and_unknown_macros() {
        let input = r#"
mod nested {
    struct Things;
    impl Things {
        fn work(&self) {
            // while false { loop {} }
            let _ = "for x in list {}";
            opaque! { loop {} }
            for i in 0..9 {
                while let Some(x) = next(i) { drop(x); }
            }
            let run = || 'label: loop { break 'label; };
        }
    }
}
"#;
        let report = scan(input).unwrap();
        let sites = report["loops"].as_array().unwrap();
        assert_eq!(report["macros"], 1);
        assert_eq!(sites.len(), 3);
        assert_eq!(sites[0]["function"], "nested::Things::work");
        assert_eq!(sites[0]["kind"], "for");
        assert_eq!(sites[0]["line"], 9);
        assert_eq!(sites[0]["column"], 13);
        assert_eq!(sites[0]["end_line"], 11);
        assert_eq!(sites[0]["features"], json!(["nested loop"]));
        assert_eq!(sites[1]["kind"], "while let");
        assert_eq!(sites[1]["depth"], 1);
        assert_eq!(sites[2]["kind"], "loop");
        assert_eq!(sites[2]["function"], "nested::Things::work::{closure}");
    }

    #[test]
    fn iterator_consumers_require_relevant_arity() {
        let report = scan(
            r#"
fn events(input: &[u32]) {
    let _ = 8.min(2).max(1);
    let _ = input.iter().map(|x| x + 1);
    let _ = input.iter().map(|x| x + 1).sum::<u32>();
    input.iter().for_each(|x| { if *x == 0 { return; } });
    let _ = input.iter().fold(0, |acc, x| acc ^ x);
}"#,
        )
        .unwrap();
        let sites = report["loops"].as_array().unwrap();
        assert_eq!(sites.len(), 3);
        assert_eq!(sites[0]["kind"], "iterator.sum");
        assert_eq!(sites[1]["kind"], "iterator.for_each");
        assert_eq!(sites[2]["kind"], "iterator.fold");
        assert!(sites.iter().all(|row| row["candidate"].is_null()));
    }

    #[test]
    fn locations_and_unsafe_context() {
        let report = scan(
            "trait T { unsafe fn go() { loop { break; } } }\nconst X: () = { while false {} };",
        )
        .unwrap();
        let loops = &report["loops"];
        assert_eq!(loops[0]["function"], "T::go");
        assert_eq!(loops[0]["features"], json!(["control transfer", "unsafe"]));
        assert_eq!(loops[1]["line"], 2);
        assert_eq!(loops[1]["function"], "");
        assert!(scan("fn broken( {").is_err());
    }
}
