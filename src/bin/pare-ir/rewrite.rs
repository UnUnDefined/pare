//! Bind IR operands for a later rewrite. The structural gate says nothing
//! about proof installation, cost, target features or FP reassociation.
use super::{quote, typed, word, zero, Hit, Inst, Loop};
use std::{collections::HashSet, sync::OnceLock};

// A reverse index alone says nothing about the lookup table. Compare the
// entire initializer, including case folding and all non-alphabet bytes.
pub(super) fn iupac(rhs: &str) -> bool {
    let Some((_, bytes)) = rhs.split_once("constant [256 x i8] c\"") else {
        return false;
    };
    let mut chars = bytes.bytes();
    for x in 0..=255u8 {
        let actual = match chars.next() {
            Some(b'\\') => {
                let mut hex = || char::from(chars.next()?).to_digit(16);
                let (Some(hi), Some(lo)) = (hex(), hex()) else {
                    return false;
                };
                (hi * 16 + lo) as u8
            }
            Some(b) => b,
            None => return false,
        };
        let expected = b"ACGTUMRWSYKVHDBN"
            .iter()
            .position(|&c| c == x.to_ascii_uppercase())
            .map_or(x, |n| b"TGCAAKYWSRMBDHVN"[n]);
        if actual != expected {
            return false;
        }
    }
    chars.next() == Some(b'"')
}

fn installed(key: &str) -> bool {
    static KEYS: OnceLock<HashSet<&str>> = OnceLock::new();
    KEYS.get_or_init(|| {
        include_str!("../../../certs/pare_certs.tsv")
            .lines()
            .filter_map(|s| s.split_once('\t').map(|x| x.0))
            .collect()
    })
    .contains(key)
}

// Function attributes and range(...) may contain parentheses and commas.
// Parse only top-level parameters, including internal fastcc definitions.
fn noalias(decl: &str, ptr: &str) -> bool {
    let Some((_, args)) = decl.split_once('@').and_then(|(_, s)| s.split_once('(')) else {
        return false;
    };
    let mut depth = 0;
    let mut start = 0;
    for (k, c) in args.char_indices() {
        match c {
            '(' | '<' | '[' | '{' => depth += 1,
            ')' | ',' if depth == 0 => {
                let arg = args[start..k].trim();
                if arg.starts_with("ptr ") && arg.split_whitespace().last() == Some(ptr) {
                    return arg.split_whitespace().any(|w| w == "noalias");
                }
                if c == ')' {
                    break;
                }
                start = k + 1;
            }
            ')' | '>' | ']' | '}' => depth -= 1,
            _ => {}
        }
    }
    false
}

fn incoming(rhs: &str) -> impl Iterator<Item = (&str, &str)> {
    rhs.split('[').skip(1).filter_map(|e| {
        let (v, b) = e.split_once(',')?;
        Some((word(v), word(b.trim_start().strip_prefix('%')?)))
    })
}

impl<'a> Loop<'a> {
    fn base(&self, id: &'a str) -> &'a str {
        self.op(id, "phi")
            .filter(|p| p.ty.name == "ptr")
            .map_or(id, |p| p.b)
    }

    // Return the actual bound operand. A byte distance isn't an element
    // count unless the GEP's element size agrees with the kernel.
    fn bound(&self, elem_bytes: i64) -> Option<(&'a str, Inst<'a>, usize)> {
        self.exits.iter().find_map(|&(cond, yes, dest)| {
            let cmp = self.def(cond)?;
            if !matches!((cmp.op, yes), ("eq", true) | ("ne", false)) {
                return None;
            }
            cmp.pair().into_iter().find_map(|(v, limit)| {
                let p = self
                    .ops("phi")
                    .find(|p| p.a == v && self.induction(*p).is_some())?;
                if !self.invariant(limit) {
                    return None;
                }
                if p.ty.name == "i64" && zero(p.b) {
                    return Some((limit, p, dest));
                }
                if p.ty.name != "ptr" {
                    return None;
                }
                let rhs = self
                    .blocks
                    .iter()
                    .flat_map(|b| &b.lines)
                    .find(|s| s.split_once(" = ").is_some_and(|(id, _)| id == limit))?;
                let gep = Inst::parse(rhs, 0, 0, &[]);
                (gep.op == "getelementptr"
                    && gep.a == p.b
                    && gep.ty.bytes() == elem_bytes
                    && rhs.contains(", i64 ")
                    && self.invariant(gep.b))
                .then_some((gep.b, p, dest))
            })
        })
    }

    // A match can pass through a dedicated, side-effect-free assume block
    // before reaching the same result PHI as exhaustion.
    fn bridge(&self, exit: usize) -> Option<usize> {
        let &(_, _, b) = self.exits.iter().find(|e| e.2 != exit)?;
        let bb = &self.blocks[b];
        if bb.succ != [exit]
            || bb.pred.len() != 1
            || !bb.lines.iter().all(|s| {
                s.starts_with("br label ")
                    || s.contains(" = icmp ")
                    || s.starts_with("tail call void @llvm.assume(")
                    || s.starts_with("call void @llvm.assume(")
            })
        {
            return None;
        }
        Some(b)
    }

    pub(super) fn rewrite_spec(&self, hit: &Hit, cert: &str, width: u32) -> String {
        let header = &self.blocks[self.body[0]];
        let mut parents = header
            .pred
            .iter()
            .copied()
            .filter(|b| !self.body.contains(b));
        let pre = parents.next().filter(|_| parents.next().is_none());
        let search = cert.starts_with("bytes:find_first");
        let prefix = cert.starts_with("scan:");
        let reduction = cert.starts_with("bitset:")
            || cert.starts_with("fp:dot_")
            || matches!(cert, "bytes:count_byte" | "bytes:hamming_u8");
        let map = cert.starts_with("fp:fma_");
        let elem_bytes = hit.bits / 8;
        let bound = self.bound(elem_bytes);
        let exit = bound.map(|x| x.2).or_else(|| {
            let e = self.exits.first()?.2;
            self.exits.iter().all(|x| x.2 == e).then_some(e)
        });
        let bridge = if search {
            exit.and_then(|e| self.bridge(e))
        } else {
            None
        };
        let mut ok = width == 0
            && self.ops("load").all(|i| i.ty.lanes == 1)
            && self.guarded.is_none()
            && (search || prefix || reduction || map)
            && bound.is_some()
            && pre.is_some_and(|b| !self.blocks[b].label.is_empty())
            && self.exits.len() == if search { 2 } else { 1 }
            && self.body.len() == if search { 2 } else { 1 }
            && self
                .ins
                .iter()
                .all(|i| !matches!(i.op, "switch" | "opaque" | "effect" | "assume" | "lifetime"));
        if let Some(pre) = pre {
            ok &= self.blocks[pre]
                .lines
                .last()
                .is_some_and(|s| s.starts_with("br "));
            ok &= self.blocks[pre]
                .succ
                .iter()
                .all(|&b| b == self.body[0] || Some(b) == exit);
        }
        // Memory operands are in kernel order. Pointer PHIs denote their
        // initial values. Nonzero offsets and resumed seeds need a new slice.
        let mut roots = vec![];
        let mut complete = true;
        let mut mutable = false;
        let mut starts = std::collections::HashMap::new();
        for i in self.ops("store").chain(self.ops("load")) {
            mutable |= i.op == "store";
            let Some(a) = self.access(i).map(|m| m.addr) else {
                complete = false;
                continue;
            };
            let base = self.base(a.base);
            if !roots.contains(&base) {
                roots.push(base)
            }
            starts
                .entry(base)
                .and_modify(|d: &mut i64| *d = (*d).min(a.delta))
                .or_insert(a.delta);
            let iv = self.op(a.iv, "phi");
            ok &= a.offset.is_empty()
                && iv.is_some_and(|v| v.ty.name == "ptr" || zero(v.b))
                && a.step > 0
                && bound.is_some_and(|(_, p, _)| {
                    let scale = if p.ty.name == "ptr" { 1 } else { elem_bytes };
                    self.induction(p).and_then(|n| n.checked_mul(scale)) == Some(a.step)
                });
        }
        let alias = !mutable
            || (complete && (roots.len() == 1 || roots.iter().all(|p| noalias(self.decl, p))));
        ok &= complete && alias && !roots.is_empty() && starts.values().all(|&d| d == 0);
        let mut args = vec![];
        let mut push = |v: &str, ty: &str| {
            args.push(format!(r#"{{"name":{},"ty":{}}}"#, quote(v), quote(ty)));
        };
        if hit.streams.is_empty() {
            for p in &roots {
                push(p, "ptr")
            }
        } else {
            for s in &hit.streams {
                let p = self
                    .op(s, "phi")
                    .filter(|p| p.ty.name == "ptr")
                    .map_or(s.as_str(), |p| p.b);
                push(p, "ptr");
                ok &= roots.contains(&p);
            }
        }
        if let Some((len, _, _)) = bound {
            push(len, "i64")
        }
        for (v, t) in &hit.scalars {
            push(v, t);
        }
        if map {
            ok &= hit.scalars.len() == if cert.contains("saxpy") { 1 } else { 2 };
        }
        let mut result = None;
        let mut uses = 0;
        let mut phis = 0;
        let mut miss_phi = None;
        let mut index = None;
        let mut acc = None;
        for p in self.ops("phi") {
            if self.induction(p).is_none() {
                ok &= zero(p.b) && p.ty.lanes == 1;
                if !prefix && acc.replace(p.a).is_some() {
                    ok = false
                }
            } else if p.ty.name == "i64" && zero(p.b) && self.induction(p) == Some(1) {
                index = Some(p.id)
            }
        }
        if let Some(exit) = exit {
            let on_edge = |name: &str| {
                self.body
                    .iter()
                    .copied()
                    .chain(bridge)
                    .any(|b| self.blocks[b].label == name)
            };
            for &line in &self.blocks[exit].lines {
                let Some((name, rhs)) = line.split_once(" = phi ") else {
                    continue;
                };
                for (v, pred) in incoming(rhs).filter(|&(_, pred)| on_edge(pred)) {
                    phis += 1;
                    if self.defs.contains_key(v) {
                        if result.is_some() {
                            ok = false
                        }
                        result = Some((name, v, pred, typed(rhs).0.name));
                    } else if search
                        && bound.is_some_and(|x| x.0 == v)
                        && self.body[1..].iter().any(|&b| self.blocks[b].label == pred)
                    {
                        miss_phi = Some(name);
                    }
                }
            }
            // Reject direct returns, extra users, multiple exit PHIs and any
            // escaping temporary from a bypassed bridge.
            if ok {
                let mut defs: HashSet<_> = self.defs.keys().copied().collect();
                if let Some(b) = bridge {
                    defs.extend(
                        self.blocks[b]
                            .lines
                            .iter()
                            .filter_map(|s| s.split_once(" = ").map(|x| x.0)),
                    );
                }
                for (b, bb) in self.blocks.iter().enumerate() {
                    if self.body.contains(&b) || Some(b) == bridge {
                        continue;
                    }
                    for &line in &bb.lines {
                        let rhs = line.split_once(" = ").map_or(line, |x| x.1);
                        uses += rhs
                            .match_indices('%')
                            .filter(|(k, _)| defs.contains(word(&rhs[*k..])))
                            .count();
                    }
                }
                ok &= self
                    .exits
                    .iter()
                    .all(|&(_, _, e)| e == exit || Some(e) == bridge);
                if search {
                    ok &= uses == 1
                        && phis == 2
                        && result.is_some_and(|(name, v, pred, ty)| {
                            Some(v) == index
                                && ty == "i64"
                                && Some(name) == miss_phi
                                && pred == bridge.map_or(header.label, |b| self.blocks[b].label)
                        });
                } else if reduction {
                    ok &= uses == 1
                        && phis == 1
                        && result.is_some_and(|(_, v, _, ty)| {
                            Some(v) == acc
                                && if cert.starts_with("fp:") {
                                    matches!(ty, "float" | "double")
                                } else {
                                    ty == "i64"
                                }
                        });
                } else {
                    ok &= uses == 0 && phis == 0;
                }
            }
        }
        let phi = result.map_or_else(
            || "null".into(),
            |(name, v, pred, ty)| {
                format!(
                    r#"{{"name":{},"incoming":{},"incoming_bb":{},"ty":{}}}"#,
                    quote(name),
                    quote(v),
                    quote(pred),
                    quote(ty)
                )
            },
        );
        let label = |b: Option<usize>| {
            b.map(|i| quote(self.blocks[i].label))
                .unwrap_or_else(|| "null".into())
        };
        format!(
            r#"{{"preheader_bb":{},"header_bb":{},"exit_bb":{},"cert_key":{},"cert_available":{},"ssa_args":[{}],"result_phi":{phi},"noalias_safe":{alias},"can_rewrite_loop":{ok}}}"#,
            label(pre),
            quote(header.label),
            label(exit),
            quote(cert),
            installed(cert),
            args.join(",")
        )
    }
}
