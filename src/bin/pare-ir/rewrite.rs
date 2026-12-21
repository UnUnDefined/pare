//! Bind IR operands for a later rewrite. The structural gate says nothing
//! about proof installation, cost, target features or FP reassociation.
use super::{quote, typed, word, zero, Hit, Inst, Loop};
use std::{collections::HashSet, sync::OnceLock};

// Only immutable byte arrays with complete literal initializers are
// eligible. Keep the decoded data so a guard can be checked for every byte.
pub(super) fn byte_array(rhs: &str) -> Option<Vec<u8>> {
    let (_, array) = rhs.split_once("constant [")?;
    let (len, init) = array.split_once(" x i8] ")?;
    let n = len.parse::<usize>().ok()?;
    if !(1..=256).contains(&n) {
        return None;
    }
    if let Some(s) = init.strip_prefix("c\"") {
        let mut chars = s.bytes().peekable();
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(match chars.next()? {
                b'\\' if chars.peek() == Some(&b'\\') => chars.next()?,
                b'\\' => {
                    let mut hex = || char::from(chars.next()?).to_digit(16);
                    (hex()? * 16 + hex()?) as u8
                }
                b'"' => return None,
                c => c,
            });
        }
        return (chars.next()? == b'"').then_some(data);
    }
    if init.starts_with("zeroinitializer") {
        return Some(vec![0; n]);
    }
    let (values, _) = init.strip_prefix('[')?.split_once(']')?;
    let data = values
        .split(',')
        .map(|s| {
            let v: i16 = s.trim().strip_prefix("i8 ")?.parse().ok()?;
            (-128..=255).contains(&v).then_some(v as u8)
        })
        .collect::<Option<Vec<_>>>()?;
    (data.len() == n).then_some(data)
}

// A reverse index alone says nothing about the lookup table. Compare the
// entire initializer, including case folding and all non-alphabet bytes.
pub(super) fn dna_revcomp(bytes: &[u8]) -> bool {
    bytes.len() == 256
        && (0..=255u8).all(|x| {
            let expected = b"ACGTUMRWSYKVHDBN"
                .iter()
                .position(|&c| c == x.to_ascii_uppercase())
                .map_or(x, |n| b"TGCAAKYWSRMBDHVN"[n]);
            bytes[x as usize] == expected
        })
}

pub(super) fn iupac(bytes: &[u8]) -> bool {
    bytes.len() == 256
        && (0..=255u8).all(|x| {
            let expected = b"AGCTYRWSKMDVHBNagctyrwskmdvhbn"
                .iter()
                .position(|&c| c == x)
                .map_or(x, |n| b"TCGARYWSMKHBDVNtcgarywsmkhbdvn"[n]);
            bytes[x as usize] == expected
        })
}

// Assign one bit per distinct nonempty row. Transposition also covers
// classes with many rows but at most eight distinct nonempty columns.
pub(super) fn class_lut(set: &[bool; 256]) -> Vec<u8> {
    let encode = |transpose: bool| {
        let mut matrix = [0u16; 16];
        let (lo, hi) = if transpose { (16, 0) } else { (0, 16) };
        for (b, &hit) in set.iter().enumerate() {
            let (l, h) = (b % 16, b / 16);
            let (row, col) = if transpose { (l, h) } else { (h, l) };
            matrix[row] |= u16::from(hit) << col;
        }
        let mut out = vec![0; 32];
        let mut rows = Vec::new();
        for (r, &row) in matrix.iter().enumerate().filter(|(_, row)| **row != 0) {
            let index = rows.iter().position(|&v| v == row).unwrap_or_else(|| {
                rows.push(row);
                rows.len() - 1
            });
            let plane = index / 8 * 32;
            let bit = 1 << (index % 8);
            if plane == 32 {
                out.resize(64, 0);
            }
            out[plane + hi + r] = bit;
            for c in 0..16 {
                if row & (1 << c) != 0 {
                    out[plane + lo + c] |= bit;
                }
            }
        }
        out
    };
    let rows = encode(false);
    if rows.len() == 32 {
        rows
    } else {
        encode(true)
    }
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

#[derive(Clone, Copy)]
struct Bound<'a> {
    iv: Inst<'a>,
    limit: &'a str,
    count: Option<&'a str>,
    exit: usize,
    test: usize,
    before_load: bool,
}

type Phi<'a> = (&'a str, &'a str, &'a str, &'a str);

impl<'a> Loop<'a> {
    fn base(&self, id: &'a str) -> &'a str {
        self.op(id, "phi")
            .filter(|p| p.ty.name == "ptr")
            .map_or(id, |p| p.b)
    }

    // Compare either the increment in the latch or the current IV at
    // the top of a guarded loop. Keep the direction of unsigned predicates.
    fn bound(&self, elem_bytes: i64, first_word: bool) -> Option<Bound<'a>> {
        self.trip_tests().find_map(|t| {
            let (iv, limit) = (t.iv, t.limit);
            if t.step <= 0 {
                return None;
            }
            let count = match iv.ty.name {
                "i64" if zero(iv.b) || (first_word && iv.b == "1") => Some(limit),
                "ptr" => match self.outside(limit) {
                    Some(gep) if gep.op == "getelementptr" => {
                        if gep.a != iv.b
                            || gep.ty.bytes() != elem_bytes
                            || !self.invariant(gep.b)
                            || gep.c != "i64"
                        {
                            return None;
                        }
                        Some(gep.b)
                    }
                    // With independent byte pointers the call needs an
                    // explicit end - start calculation on the entry edge.
                    _ if elem_bytes == 1 && limit.starts_with('%') => None,
                    _ => return None,
                },
                _ => return None,
            };
            let step = t.step
                / if iv.ty.name == "ptr" {
                    elem_bytes.max(1)
                } else {
                    1
                };
            if first_word
                && (iv.b != "1"
                    || !t.equal
                    || step == 0
                    || !limit
                        .parse::<i64>()
                        .is_ok_and(|n| n > 1 && (n - 1) % step == 0))
            {
                return None;
            }
            // An ordered test alone cannot rule out an incomplete
            // unrolled iteration. Require a rounded-down limit.
            if !t.equal
                && step > 1
                && !count.is_some_and(|n| {
                    n.parse::<i64>().is_ok_and(|k| k % step == 0)
                        || self.outside(n).is_some_and(|i| {
                            i.op == "and"
                                && i.b
                                    .parse::<i64>()
                                    .is_ok_and(|k| k % step == 0 && (step as u64).is_power_of_two())
                        })
                })
            {
                return None;
            }
            Some(Bound {
                iv,
                limit,
                count,
                exit: t.exit,
                test: t.block,
                before_load: t.before_load,
            })
        })
    }

    // A match can pass through a dedicated assume block on the way to
    // the same PHI as exhaustion. Leave all other hit code in place.
    fn bridge(&self, exit: usize) -> Option<usize> {
        let &(_, _, b) = self.exits.iter().find(|e| e.2 != exit)?;
        let bb = &self.blocks[b];
        if bb.succ != [exit]
            || bb.pred.iter().any(|&p| p != bb.pred[0])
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

    pub(super) fn search_path(&self) -> Option<Vec<usize>> {
        if !(2..=6).contains(&self.body.len()) {
            return None;
        }
        let guards = self.early_path(self.bound(1, false)?, false)?;
        (guards.len() + 1 == self.exits.len()).then_some(guards)
    }

    // Follow success edges in execution order. In particular, a checked
    // store for lane k must precede the branch testing lane k + 1.
    fn early_path(&self, bound: Bound, checked: bool) -> Option<Vec<usize>> {
        let mut b = self.body[0];
        let mut path = Vec::new();
        let mut guards = Vec::new();
        let mut writes = 0;
        while !path.contains(&b) {
            path.push(b);
            let bb = &self.blocks[b];
            for store in self.ops("store").filter(|i| i.block == b) {
                let a = self.access(store)?;
                if guards.len() != writes + 1 || a.addr.delta != writes as i64 * a.size {
                    return None;
                }
                writes += 1;
            }
            let mut inner = bb.succ.iter().copied().filter(|n| self.body.contains(n));
            let next = inner.next()?;
            if inner.next().is_some() {
                return None;
            }
            if b == bound.test {
                if !bound.before_load && next != self.body[0] {
                    return None;
                }
            } else if bb.succ.len() > 1 {
                if checked && guards.len() != writes {
                    return None;
                }
                guards.push(b);
            }
            b = next;
        }
        if b != self.body[0]
            || path.len() != self.body.len()
            || (checked && guards.len() != writes)
            || (!checked && !(1..=4).contains(&guards.len()))
            || (checked && (!matches!(writes, 1 | 2 | 4) || self.ops("load").count() != writes * 2))
        {
            return None;
        }
        Some(guards)
    }

    // Split exits keep both successors, including any PHIs from other
    // predecessors. Only the corresponding element index or byte pointer
    // can escape through a hit. Never substitute a loaded value or flag.
    fn split_outputs(
        &self,
        early: usize,
        bound: Bound,
        guards: &[usize],
        checked: bool,
        result: &mut Option<Phi<'a>>,
        live: &mut Vec<String>,
    ) -> bool {
        // A chain compares several keys at one position. Checked maps
        // instead guard consecutive elements of an unrolled iteration.
        let step = if checked { guards.len() } else { 1 };
        let position = |v: &'a str, offset: usize| {
            let a = self.linear(v, 0)?;
            let p = self.op(a.iv, "phi")?;
            if !a.offset.is_empty() || a.delta != offset as i64 || a.step != step as i64 {
                return None;
            }
            match p.ty.name {
                "i64" if zero(p.b) && a.base == p.id && self.def(v)?.ty.name == "i64" => {
                    Some("i64")
                }
                "ptr" if step == 1 && p.id == v && self.ops("load").any(|i| i.a == v) => {
                    Some("ptr")
                }
                _ => None,
            }
        };
        for (b, bb) in self.blocks.iter().enumerate() {
            if self.body.contains(&b) {
                continue;
            }
            for &line in &bb.lines {
                let (name, rhs) = line.split_once(" = ").unwrap_or(("", line));
                let mut used = rhs
                    .match_indices('%')
                    .map(|(k, _)| word(&rhs[k..]))
                    .filter(|v| self.defs.contains_key(v))
                    .peekable();
                // On exhaustion the final IV equals the upper bound.
                // A direct use requires an exit dedicated to this edge.
                if b == bound.exit {
                    let end = if bound.before_load {
                        bound.iv.id
                    } else {
                        bound.iv.a
                    };
                    for v in used {
                        if v != end {
                            return false;
                        }
                        let direct = bb.pred == [bound.test];
                        if !direct
                            && !rhs.strip_prefix("phi ").is_some_and(|phi| {
                                incoming(phi).any(|(val, pred)| {
                                    val == v && pred == self.blocks[bound.test].label
                                })
                            })
                        {
                            return false;
                        }
                        let item = format!(
                            r#"{{"name":{},"ty":{},"edge":"normal","value":{}}}"#,
                            quote(v),
                            quote(bound.iv.ty.name),
                            quote(bound.limit)
                        );
                        if !live.contains(&item) {
                            live.push(item);
                        }
                    }
                    continue;
                }
                if let Some(phi) = rhs.strip_prefix("phi ") {
                    let mut invariant = None;
                    let mut count = 0;
                    for (v, pred) in incoming(phi) {
                        let Some(k) = guards.iter().position(|&g| self.blocks[g].label == pred)
                        else {
                            continue;
                        };
                        if b != early {
                            return false;
                        }
                        if self.defs.contains_key(v) {
                            if position(v, if checked { k } else { 0 }) != Some(typed(phi).0.name) {
                                return false;
                            }
                            count += 1;
                            result.get_or_insert((name, v, pred, typed(phi).0.name));
                        } else if invariant.replace(v).is_some_and(|old| old != v) {
                            return false;
                        }
                    }
                    if count != used.count() || (count != 0 && count != guards.len()) {
                        return false;
                    }
                    continue;
                }
                if used.peek().is_none() {
                    continue;
                }
                if b != early || step != 1 || bb.pred.iter().any(|p| !guards.contains(p)) {
                    return false;
                }
                for v in used {
                    let Some(ty) = position(v, 0) else {
                        return false;
                    };
                    let item = format!(r#"{{"name":{},"ty":{}}}"#, quote(v), quote(ty));
                    if !live.contains(&item) {
                        live.push(item);
                    }
                }
            }
        }
        true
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
        let checked = cert.starts_with("checked:add_") || cert.starts_with("checked:sub_");
        let prefix = cert.starts_with("scan:");
        let seeded = cert == "scan:prefix_sum_u32_seeded";
        let sum = cert.starts_with("reduce:sum_");
        let reduction = sum
            || cert.starts_with("bitset:")
            || cert.starts_with("fp:dot_")
            || matches!(cert, "bytes:count_byte" | "bytes:hamming_u8");
        let map = cert.starts_with("fp:fma_");
        let elem_bytes = hit.bits / 8;
        let bound = self.bound(elem_bytes, hit.first_word);
        let exit = bound.map(|b| b.exit).or_else(|| {
            let e = self.exits.first()?.2;
            self.exits.iter().all(|x| x.2 == e).then_some(e)
        });
        let bridge = if search {
            exit.and_then(|e| self.bridge(e))
        } else {
            None
        };
        let early = self
            .exits
            .iter()
            .map(|x| x.2)
            .find(|&b| Some(b) != exit && Some(b) != bridge);
        let split = early.is_some();
        // Discovery emits LUT bytes, but no SSA pointer to an installed
        // table. A source/length pair alone cannot call either search ABI.
        let mut ok = !matches!(
            cert,
            "bytes:find_first_nibble_lut" | "bytes:find_first_byte_class"
        ) && width == 0
            && self.ops("load").all(|i| i.ty.lanes == 1)
            && self.guarded.is_none()
            && bound.is_some()
            && pre.is_some_and(|b| {
                !self.blocks[b].label.is_empty()
                    && self.blocks[b]
                        .lines
                        .last()
                        .is_some_and(|s| s.starts_with("br "))
            })
            && self.ins.iter().all(|i| {
                !matches!(i.op, "opaque" | "effect" | "assume" | "lifetime")
                    && (i.op != "switch" || search)
            });
        // An equality latch with an unreachable constant limit cannot
        // justify scanning that many elements.
        if prefix && hit.bits == 32 && !hit.first_word {
            if let Some(n) = bound.and_then(|b| b.count?.parse::<i64>().ok()) {
                let words = self.ops("store").count() as i64;
                ok &= n > 0 && words > 0 && n % words == 0;
            }
        }
        let mut result = None;
        let mut live = vec![];
        if search || checked {
            ok &= !checked || (split && hit.scalars.is_empty() && hit.streams.len() == 3);
            if let Some(b) = bound {
                let guards = self.early_path(b, checked);
                ok &= guards
                    .as_ref()
                    .is_some_and(|g| g.len() + 1 == self.exits.len());
                if let Some(early) = early {
                    ok &= self.exits.iter().filter(|x| x.2 == b.exit).count() == 1
                        && self.exits.iter().all(|x| x.2 == b.exit || x.2 == early);
                    if let Some(guards) = guards.filter(|_| ok) {
                        ok &=
                            self.split_outputs(early, b, &guards, checked, &mut result, &mut live);
                    }
                }
            }
        } else {
            ok &= (prefix || reduction || map) && self.exits.len() == 1 && self.body.len() == 1;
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
                && iv.is_some_and(|v| {
                    v.ty.name == "ptr"
                        || zero(v.b)
                        || (hit.first_word && bound.is_some_and(|b| b.iv.id == v.id))
                })
                && a.step > 0
                && bound.is_some_and(|b| {
                    let scale = if b.iv.ty.name == "ptr" { 1 } else { elem_bytes };
                    self.induction(b.iv).and_then(|n| n.checked_mul(scale)) == Some(a.step)
                        && (b.iv.ty.name != "ptr" || !search || b.iv.b == base)
                });
        }
        let alias = !mutable
            || (complete
                && (!checked || roots.len() == 3)
                && (roots.len() == 1 || roots.iter().all(|p| noalias(self.decl, p))));
        // With index one, an explicit load of the previous word has
        // delta -4 relative to the IV and reads the start of the slice.
        ok &= complete
            && alias
            && !roots.is_empty()
            && starts
                .values()
                .all(|&d| d == 0 || (hit.first_word && d == -elem_bytes));
        let mut args = vec![];
        let arg = |v: &str, ty: &str| format!(r#"{{"name":{},"ty":{}}}"#, quote(v), quote(ty));
        if hit.streams.is_empty() {
            for p in &roots {
                args.push(arg(p, "ptr"));
            }
        } else {
            for s in &hit.streams {
                let p = self
                    .op(s, "phi")
                    .filter(|p| p.ty.name == "ptr")
                    .map_or(s.as_str(), |p| p.b);
                args.push(arg(p, "ptr"));
                ok &= roots.contains(&p);
            }
        }
        if let Some(b) = bound {
            if let Some(len) = b.count {
                args.push(arg(len, "i64"));
            } else {
                args.push(format!(
                    r#"{{"op":"ptrdiff","ty":"i64","base":{},"end":{}}}"#,
                    quote(b.iv.b),
                    quote(b.limit)
                ));
            }
        }
        for (v, t) in &hit.scalars {
            args.push(arg(v, t));
        }
        if map {
            ok &= hit.scalars.len() == if cert.contains("saxpy") { 1 } else { 2 };
        }
        let mut index = None;
        let mut acc = None;
        for p in self.ops("phi") {
            if self.induction(p).is_none() {
                let initial = if seeded {
                    hit.scalars.len() == 1 && hit.scalars[0].0 == p.b && p.ty.name == "i32"
                } else if hit.first_word {
                    // No intervening writes may change the loaded first word.
                    pre.and_then(|b| self.blocks[b].lines.iter().rev().nth(1))
                        .and_then(|line| line.split_once(" = "))
                        .is_some_and(|(id, _)| id == p.b)
                } else {
                    zero(p.b)
                };
                ok &= !search && !checked && initial && p.ty.lanes == 1;
                if (!prefix || seeded) && acc.replace(p.a).is_some() {
                    ok = false
                }
            } else if p.ty.name == "i64" && zero(p.b) && self.induction(p) == Some(1) {
                index = Some(p.id)
            }
        }
        if let Some(exit) = exit.filter(|_| !split) {
            let mut phis = 0;
            let mut miss_phi = None;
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
                        if let Some((prior, value, _, _)) = result {
                            ok &= search && prior == name && value == v;
                        } else {
                            result = Some((name, v, pred, typed(rhs).0.name));
                        }
                    } else if search
                        && bound.is_some_and(|x| {
                            (x.count == Some(v) || x.limit == v)
                                && self.blocks[x.test].label == pred
                        })
                    {
                        miss_phi = Some(name);
                    }
                }
            }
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
                let mut uses = 0;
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
                    let hits = if bridge.is_some() {
                        1
                    } else {
                        self.exits.len() - 1
                    };
                    ok &= uses == hits
                        && phis == hits + 1
                        && result.is_some_and(|(name, v, pred, ty)| {
                            ((Some(v) == index && ty == "i64")
                                || (ty == "ptr"
                                    && bound
                                        .is_some_and(|b| b.iv.id == v && b.iv.ty.name == "ptr")))
                                && Some(name) == miss_phi
                                && bridge.map_or_else(
                                    || {
                                        self.body.iter().any(|&b| {
                                            self.blocks[b].label == pred
                                                && bound.is_some_and(|x| b != x.test)
                                        })
                                    },
                                    |b| self.blocks[b].label == pred,
                                )
                        });
                } else if reduction || (seeded && uses > 0) {
                    let direct = (sum || seeded)
                        && phis == 0
                        && self.blocks[exit].pred.len() == 1
                        && self.blocks[exit].lines.iter().any(|s| {
                            s.strip_prefix("ret ")
                                .is_some_and(|rhs| Some(word(typed(rhs).1)) == acc)
                        });
                    if direct {
                        live.push(arg(
                            acc.unwrap(),
                            if hit.bits == 32 { "i32" } else { "i64" },
                        ));
                    }
                    ok &= uses == 1
                        && (direct
                            || phis == 1
                                && result.is_some_and(|(_, v, _, ty)| {
                                    Some(v) == acc
                                        && if cert.starts_with("fp:") {
                                            matches!(ty, "float" | "double")
                                        } else if (sum || seeded) && hit.bits == 32 {
                                            ty == "i32"
                                        } else {
                                            ty == "i64"
                                        }
                                }));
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
        let body = self
            .body
            .iter()
            .map(|&i| label(Some(i)))
            .collect::<Vec<_>>()
            .join(",");
        let mode = if split { "split_ult_len" } else { "single" };
        let available = installed(cert);
        let ready = ok && available;
        format!(
            r#"{{"preheader_bb":{},"header_bb":{},"exit_bb":{},"body_bbs":[{body}],"exit_mode":"{mode}","early_exit_bb":{},"overflow_exit_bb":{},"normal_exit_bb":{},"cert_key":{},"cert_available":{available},"ssa_args":[{}],"result_phi":{phi},"live_outs":[{}],"noalias_safe":{alias},"can_rewrite_loop":{ok},"cert_ready":{ready}}}"#,
            label(pre),
            quote(header.label),
            label(exit),
            label(early),
            label(early.filter(|_| checked)),
            label(exit),
            quote(cert),
            args.join(","),
            live.join(",")
        )
    }
}
