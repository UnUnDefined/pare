//! Streaming discovery for textual, optimized LLVM IR. Findings describe local
//! recurrences, never permission to substitute a kernel or reassociate FP.
//! Only the current function and the summary of global tables are retained.
use std::{
    collections::HashMap,
    env,
    fmt::Write as _,
    fs::{self, File},
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

#[path = "pare-ir/rewrite.rs"]
mod rewrite;

fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' | '\\' => {
                out.push('\\');
                out.push(c);
            }
            '\0'..='\x1f' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

#[derive(Default)]
struct Report {
    functions: usize,
    counts: [usize; 3],
    findings: Vec<String>,
    only: bool,
    census: Option<std::collections::BTreeMap<&'static str, [usize; 2]>>,
    tables: HashMap<String, &'static str>,
    constants: HashMap<String, Vec<u8>>,
}

struct Hit {
    class: String,
    bits: i64,
    stride: i64,
    details: String,
    fold: Option<String>,
    scalars: Vec<(String, String)>,
    streams: Vec<String>,
    cert: Option<&'static str>,
    first_word: bool,
}
impl Hit {
    fn new(class: impl Into<String>, bits: i64, details: impl Into<String>) -> Self {
        Self {
            class: class.into(),
            bits,
            stride: 1,
            details: details.into(),
            fold: None,
            scalars: vec![],
            streams: vec![],
            cert: None,
            first_word: false,
        }
    }
    fn scalar(mut self, name: &str, ty: &str) -> Self {
        if !name.is_empty() {
            self.scalars.push((name.into(), ty.into()));
        }
        self
    }
    fn json(
        &self,
        symbol: &str,
        hint: &str,
        lp: &Loop,
        width: u32,
        tail: bool,
        only: bool,
    ) -> Option<String> {
        let (status, gate) = match width {
            256 => ("avx2_vectorized", "already_avx2"),
            128 => ("sse2_narrow", "narrow"),
            _ => ("scalar", "scalar"),
        };
        let remainder = !tail && width == 0 && lp.remainder();
        let gate = if remainder {
            "remainder_epilogue"
        } else if tail {
            "avx2_remainder"
        } else {
            gate
        };
        let actionable =
            !remainder && !tail && width < 256 && self.class != "checked:overflow_reduce";
        if only && !actionable {
            return None;
        }
        let block = lp.blocks[lp.body[0]].label;
        let cert = self.cert.unwrap_or(match self.class.as_str() {
            "scan:prefix_add_u32" => "scan:prefix_sum_u32",
            "ai:dot_i16" => "ai:dot_i16_i32",
            "ai:dot_u8_i8" => "ai:dot_u8_i8_i32",
            _ => &self.class,
        });
        let spec = if actionable {
            lp.rewrite_spec(self, cert, width)
        } else {
            "null".into()
        };
        let expr = self
            .fold
            .as_ref()
            .map(|e| format!(",\"fold_expr\":{e}"))
            .unwrap_or_default();
        Some(format!(
            r#"{{"symbol":{},"demangled_hint":{},"block":{},"class":{},"stride":{},"elem_bits":{},"llvm_vec_width":{width},"llvm_status":"{status}","cost_gate":"{gate}","actionable":{actionable},"recommended_cert":{},"rewrite_spec":{spec},"details":{{{}}}{expr}}}"#,
            quote(symbol),
            quote(hint),
            quote(block),
            quote(&self.class),
            self.stride,
            self.bits,
            quote(cert),
            self.details
        ))
    }
}

#[derive(Default)]
struct Block<'a> {
    label: &'a str,
    lines: Vec<&'a str>,
    succ: Vec<usize>,
    pred: Vec<usize>,
    width: u32,
}

impl<'a> Block<'a> {
    fn byte_cases(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.lines
            .iter()
            .skip_while(|s| !s.starts_with("switch "))
            .flat_map(|s| {
                s.split_once('[')
                    .map_or(*s, |(_, cases)| cases)
                    .split("i8 ")
                    .skip(1)
            })
            .map(word)
    }
}

fn bits(ty: &str) -> i64 {
    match ty {
        "float" => 32,
        "double" => 64,
        "half" | "bfloat" => 16,
        "ptr" => 64,
        _ => ty
            .strip_prefix('i')
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0) as i64,
    }
}

fn vector_width(line: &str) -> u32 {
    let mut width = 0;
    if line.contains("@llvm.x86.avx") {
        return 256;
    }
    if line.contains("@llvm.x86.sse") {
        width = 128
    }
    for t in line.split('<').skip(1) {
        if !t.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            continue;
        }
        if let Some((n, ty)) = t.split_once(" x ") {
            if let (Ok(lanes), Some((el, _))) = (n.parse::<u16>(), ty.split_once('>')) {
                let size = i64::from(lanes) * bits(el);
                if size >= 256 {
                    return 256;
                }
                if size >= 128 {
                    width = 128
                }
            }
        }
    }
    width
}

fn word(s: &str) -> &str {
    let s = s.trim_start();
    let id = s.strip_prefix(['%', '@']).unwrap_or(s);
    if let Some(end) = id.strip_prefix('"').and_then(|s| s.find('"')) {
        return &s[..s.len() - id.len() + end + 2];
    }
    s.split([' ', ',', ')', ']', '\t']).next().unwrap_or("")
}

// Cooper-Harvey-Kennedy immediate dominators in reverse postorder.
// Text order, loop metadata, block names and debug comments are immaterial.
fn natural_loops(blocks: &[Block]) -> Vec<Vec<usize>> {
    let n = blocks.len();
    let mut stack = vec![(0, 0)];
    let mut seen = vec![false; n];
    seen[0] = true;
    let mut order = Vec::new();
    while let Some((b, i)) = stack.pop() {
        if let Some(&s) = blocks[b].succ.get(i) {
            stack.push((b, i + 1));
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0))
            }
        } else {
            order.push(b)
        }
    }
    order.reverse();
    let mut rank = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        rank[b] = i
    }
    let mut dom = vec![usize::MAX; n];
    dom[0] = 0;
    loop {
        let mut changed = false;
        for &b in &order[1..] {
            let mut ps = blocks[b]
                .pred
                .iter()
                .copied()
                .filter(|&p| dom[p] != usize::MAX);
            let Some(mut d) = ps.next() else { continue };
            for mut p in ps {
                while p != d {
                    if rank[p] > rank[d] {
                        p = dom[p]
                    } else {
                        d = dom[d]
                    }
                }
            }
            changed |= dom[b] != d;
            dom[b] = d;
        }
        if !changed {
            break;
        }
    }
    let mut loops = Vec::new();
    let mut mark = vec![usize::MAX; n];
    for &h in order.iter().rev() {
        let mut body = Vec::new();
        for &p in &blocks[h].pred {
            if !seen[p] || rank[p] < rank[h] {
                continue;
            }
            let mut d = p;
            while rank[d] > rank[h] {
                d = dom[d]
            }
            if d != h {
                continue;
            }
            if body.is_empty() {
                body.push(h);
                mark[h] = h;
            }
            if mark[p] != h {
                mark[p] = h;
                body.push(p)
            }
        }
        if body.is_empty() {
            continue;
        }
        let mut i = 1;
        while i < body.len() {
            for &p in &blocks[body[i]].pred {
                if seen[p] && mark[p] != h {
                    mark[p] = h;
                    body.push(p)
                }
            }
            i += 1;
        }
        loops.push(body)
    }
    loops
}

impl Report {
    fn function(&mut self, text: &str, hint: &str) {
        self.functions += 1;
        let mut lines = text.lines();
        let decl = lines.next().unwrap();
        let Some((_, name)) = decl.split_once('@') else {
            return;
        };
        let symbol = name.split('(').next().unwrap();
        let hint = if hint.is_empty() { symbol } else { hint };
        let mut blocks: Vec<Block> = Vec::new();
        let mut labels = HashMap::new();
        let mut edges = Vec::new();
        let mut cases = false;
        for line in lines {
            let s = line.trim_start();
            if s.is_empty() || s.starts_with([';', '#', '}']) {
                continue;
            }
            if let Some(label) = s
                .split_whitespace()
                .next()
                .and_then(|w| w.strip_suffix(':'))
            {
                labels.insert(label, blocks.len());
                blocks.push(Block {
                    label,
                    ..Default::default()
                });
                continue;
            }
            if blocks.is_empty() {
                blocks.push(Block::default())
            }
            let b = blocks.len() - 1;
            if s.starts_with("switch ") {
                cases = true
            }
            if cases
                || s.starts_with("br ")
                || s.starts_with("to label ")
                || s.starts_with("indirectbr ")
                || s.contains(" invoke ")
                || s.starts_with("invoke ")
            {
                for part in s.split("label %").skip(1) {
                    edges.push((b, word(part)));
                }
                if cases && s.contains(']') {
                    cases = false
                }
            }
            blocks[b].lines.push(s);
        }
        let mut back = false;
        for (p, dest) in edges {
            if let Some(&s) = labels.get(dest) {
                back |= s <= p;
                blocks[p].succ.push(s);
                blocks[s].pred.push(p);
            }
        }
        if !back {
            return;
        }
        let loops = natural_loops(&blocks);
        let mut in_loop = vec![false; blocks.len()];
        for &b in loops.iter().flatten() {
            if !in_loop[b] {
                blocks[b].width = blocks[b]
                    .lines
                    .iter()
                    .filter(|s| s.contains('<') || s.contains("@llvm.x86."))
                    .map(|s| vector_width(s))
                    .max()
                    .unwrap_or(0);
                in_loop[b] = true;
            }
        }
        let mut nested = vec![false; blocks.len()];
        for body in loops {
            let inner = body.iter().all(|&b| !nested[b]);
            let width = body.iter().map(|&b| blocks[b].width).max().unwrap();
            for &b in &body {
                nested[b] = true
            }
            // Count enclosing loops, but never mix recurrences from nested loops.
            if !inner
                || (self.only
                    && width == 256
                    && !body
                        .iter()
                        .any(|&b| blocks[b].lines.iter().any(|s| s.contains("load <16 x i8>"))))
            {
                self.counts[width as usize / 128] += 1;
                continue;
            }
            let lp = Loop::parse(&blocks, &body, decl);
            let candidate = lp.as_ref().and_then(|lp| Some((lp, lp.recognize(self)?)));
            // A widened accumulator can be much larger than the byte
            // comparison. Gate these scans on their actual input vectors.
            let width = match &candidate {
                Some((lp, hit))
                    if width == 256
                        && matches!(
                            hit.class.as_str(),
                            "bytes:hamming_u8"
                                | "bytes:find_first_non_ascii"
                                | "bytes:find_first_nibble_lut"
                                | "bytes:find_first_byte_class"
                        )
                        && lp
                            .ops("load")
                            .all(|v| v.ty.name == "i8" && v.ty.lanes == 16) =>
                {
                    128
                }
                _ => width,
            };
            self.counts[width as usize / 128] += 1;
            // Broad, overlapping opcode counts provide denominators for
            // discovery, including loops rejected for effects or bad strides.
            if let Some(stats) = self.census.as_mut().filter(|_| width < 256) {
                let mut flags = [false; 8];
                for &line in body.iter().flat_map(|&b| &blocks[b].lines) {
                    let rhs = line.split_once(" = ").map_or(line, |x| x.1);
                    if rhs.starts_with("load ") || rhs.starts_with("store ") {
                        let ty = typed(&rhs[if rhs.starts_with("load ") { 5 } else { 6 }..])
                            .0
                            .name;
                        flags[0] |= ty == "i8" && rhs.starts_with("load ");
                        flags[1] |= ty == "i8" && rhs.starts_with("store ");
                        flags[2] |= ty == "i32" && rhs.starts_with("store ");
                        flags[3] |= ty == "double" && rhs.starts_with("load ");
                    }
                    flags[4] |= rhs.starts_with("icmp ") && rhs.contains(" i8 ");
                    flags[5] |= rhs.contains(".with.overflow.");
                    flags[6] |= rhs.contains("@llvm.ctpop.") && rhs.contains("i64");
                    flags[7] |= rhs.contains("double")
                        && (rhs.starts_with("fmul ")
                            || rhs.contains("@llvm.fma.")
                            || rhs.contains("@llvm.fmuladd."));
                }
                for (key, seen) in [
                    "load_i8",
                    "store_i8",
                    "store_i32",
                    "load_f64",
                    "compare_i8",
                    "overflow",
                    "popcnt_i64",
                    "product_f64",
                ]
                .into_iter()
                .zip(flags)
                {
                    if seen {
                        stats.entry(key).or_default()[width as usize / 128] += 1
                    }
                }
            }
            if let Some((lp, hit)) = candidate {
                let tail = width < 256 && lp.resumes_wide();
                if let Some(json) = hit.json(symbol, hint, lp, width, tail, self.only) {
                    self.findings.push(json);
                }
            }
        }
    }
    fn scan(&mut self, path: &Path) -> io::Result<u64> {
        let mut reader = BufReader::with_capacity(256 * 1024, File::open(path)?);
        let mut text = String::new();
        let mut hint = String::new();
        let mut bytes = 0;
        loop {
            text.clear();
            let n = reader.read_line(&mut text)?;
            if n == 0 {
                break;
            }
            bytes += n;
            if text.starts_with("define ") {
                loop {
                    let pos = text.len();
                    let n = reader.read_line(&mut text)?;
                    if n == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "unterminated definition",
                        ));
                    }
                    bytes += n;
                    if text[pos..].trim_start().starts_with('}') {
                        break;
                    }
                }
                self.function(&text, &hint);
                hint.clear();
            } else if text.starts_with('@') {
                if let Some((id, rhs)) = text.split_once(" = ") {
                    if let Some(bytes) = rewrite::byte_array(rhs) {
                        self.constants.insert(id.to_owned(), bytes);
                    }
                    if rhs.contains("[256 x i8]")
                        || rhs.contains("[248 x i8]") && rhs.contains("<{ ptr,")
                    {
                        let kind = if self.constants.get(id).is_some_and(|v| rewrite::iupac(v)) {
                            "iupac"
                        } else if self
                            .constants
                            .get(id)
                            .is_some_and(|v| rewrite::dna_revcomp(v))
                        {
                            "dna_revcomp"
                        } else if rhs.contains("constant ") {
                            "constant"
                        } else {
                            "static"
                        };
                        self.tables.insert(id.to_string(), kind);
                    }
                }
            } else if let Some(comment) = text.strip_prefix("; ") {
                if !comment.starts_with("Function Attrs:") {
                    hint = comment.trim().to_string()
                }
            } else {
                hint.clear()
            }
        }
        Ok(bytes as u64)
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let mut input = None;
    let mut output = None;
    let mut report = Report::default();
    let usage =
        "usage: pare-ir <file.ll> [--json] [--out <report.json>] [--only-actionable] [--census]";
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--census") => report.census = Some(Default::default()),
            Some("--only-actionable") => report.only = true,
            Some("--json") => {}
            Some("--out") => output = Some(args.next().ok_or(usage)?),
            Some("-h" | "--help") => {
                println!("{usage}");
                return Ok(());
            }
            Some(s) if s.starts_with('-') => return Err(usage.into()),
            _ if input.is_none() => input = Some(PathBuf::from(arg)),
            _ => return Err(usage.into()),
        }
    }
    let path = input.ok_or(usage)?;
    let start = Instant::now();
    let bytes = report.scan(&path)?;
    let findings = report.findings.join(",\n");
    let ms = start.elapsed().as_secs_f64() * 1000.;
    let [scalar, narrow, wide] = report.counts;
    let census = report
        .census
        .map(|stats| {
            let rows = stats
                .into_iter()
                .map(|(k, [a, b])| format!(r#""{k}":[{a},{b}]"#))
                .collect::<Vec<_>>()
                .join(",");
            format!(r#","census":{{{rows}}}"#)
        })
        .unwrap_or_default();
    let json = format!(
        r#"{{"ll_file":{},"ll_bytes":{bytes},"scan_ms":{ms:.3},"total_functions":{},"total_loops":{},"avx2_loops":{wide},"sse2_loops":{narrow},"scalar_loops":{scalar},"findings":[{findings}]{census}}}"#,
        quote(&path.to_string_lossy()),
        report.functions,
        scalar + narrow + wide
    );
    if let Some(out) = output {
        fs::write(out, json)?
    } else {
        println!("{json}")
    }
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("pare-ir: {e}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Ty<'a> {
    name: &'a str,
    bits: i64,
    lanes: i64,
}
impl Ty<'_> {
    fn bytes(self) -> i64 {
        self.lanes * self.bits / 8
    }
    fn integer(self) -> bool {
        self.name.starts_with('i') && matches!(self.bits, 8 | 16 | 32 | 64)
    }
}

// LLVM canonical spelling, including small packed loads and [N x i8] GEPs.
fn typed(s: &str) -> (Ty<'_>, &str) {
    let mut s = s.trim_start();
    while let Some((w, tail)) = s.split_once(' ') {
        if !matches!(
            w,
            "nsw"
                | "nuw"
                | "nneg"
                | "disjoint"
                | "inbounds"
                | "nusw"
                | "samesign"
                | "fast"
                | "contract"
                | "reassoc"
                | "nnan"
                | "ninf"
                | "nsz"
                | "arcp"
                | "afn"
                | "exact"
                | "noundef"
        ) {
            break;
        }
        s = tail;
    }
    let mut lanes = 1;
    let name;
    if let Some((n, t)) = s.strip_prefix(['<', '[']).and_then(|x| x.split_once(" x ")) {
        let Some((el, rest)) = t.split_once(['>', ']']) else {
            return Default::default();
        };
        lanes = n.parse::<u16>().unwrap_or(0) as i64;
        name = el;
        s = rest;
    } else {
        name = word(s);
        s = &s[name.len()..];
    }
    (
        Ty {
            name,
            bits: bits(name),
            lanes,
        },
        s.trim_start(),
    )
}
#[derive(Clone, Copy, Default)]
struct Inst<'a> {
    block: usize,
    nowrap: bool,
    id: &'a str,
    op: &'a str,
    ty: Ty<'a>,
    a: &'a str,
    b: &'a str,
    c: &'a str,
}

impl<'a> Inst<'a> {
    fn pair(self) -> [(&'a str, &'a str); 2] {
        [(self.a, self.b), (self.b, self.a)]
    }
    fn parse(s: &'a str, block: usize, header: usize, inside: &[&str]) -> Self {
        let (id, rhs) = s.split_once(" = ").unwrap_or(("", s));
        let rhs = rhs.strip_prefix("tail ").unwrap_or(rhs);
        let (op, mut rest) = rhs.split_once(' ').unwrap_or((rhs, ""));
        let mut i = Self {
            block,
            nowrap: op == "add" && (rest.starts_with("nuw ") || rest.starts_with("nsw ")),
            id,
            op,
            ..Default::default()
        };
        match op {
            "phi" if block == header => {
                (i.ty, rest) = typed(rest);
                for edge in rest.split('[').skip(1) {
                    let Some((value, label)) = edge.split_once(',') else {
                        continue;
                    };
                    if inside.contains(&word(label.trim_start().trim_start_matches('%'))) {
                        if !i.a.is_empty() {
                            i.op = "opaque";
                            break;
                        }
                        i.a = word(value);
                    } else {
                        i.b = word(value)
                    }
                }
            }
            "call" => {
                let Some((name, args)) = rest
                    .split_once("@llvm.")
                    .and_then(|(_, r)| r.split_once('('))
                else {
                    i.op = "effect";
                    return i;
                };
                i.op = if name.starts_with("x86.sse2.pmovmskb.")
                    || name.starts_with("x86.avx2.pmovmskb.")
                {
                    "movemask"
                } else if name.contains(".with.overflow.") {
                    name.split(".with.").next().unwrap()
                } else if name.starts_with("uadd.sat.") {
                    "sat_add"
                } else if name.starts_with("usub.sat.") {
                    "sat_sub"
                } else if name.starts_with("vector.reduce.or.") {
                    "reduce_or"
                } else {
                    match name.split('.').next().unwrap() {
                        "umin" => "min",
                        "umax" => "max",
                        op @ ("smin" | "smax" | "fma" | "fmuladd" | "fabs" | "ctpop"
                        | "lifetime" | "assume" | "noalias" | "dbg" | "maxnum"
                        | "maximumnum" | "maximum") => op,
                        _ => "effect",
                    }
                };
                let mut args = args.split(',');
                (i.ty, rest) = typed(args.next().unwrap_or(""));
                i.a = word(rest);
                i.b = word(typed(args.next().unwrap_or("")).1);
                i.c = word(typed(args.next().unwrap_or("")).1);
                if let Some((op, suffix)) = name.split_once(".with.overflow.") {
                    let valid = if i.ty.lanes == 1 {
                        suffix == i.ty.name
                    } else {
                        suffix == format!("v{}{}", i.ty.lanes, i.ty.name)
                    };
                    if !valid || op != i.op || !i.ty.name.starts_with('i') {
                        i.op = "opaque";
                    }
                }
                if i.op == "ctpop"
                    && !matches!(
                        (name, i.ty.name, i.ty.lanes),
                        ("ctpop.i16", "i16", 1)
                            | ("ctpop.i32", "i32", 1)
                            | ("ctpop.i64", "i64", 1)
                            | ("ctpop.v2i64", "i64", 2)
                            | ("ctpop.v4i64", "i64", 4)
                    )
                {
                    i.op = "opaque";
                }
            }
            "insertelement" | "shufflevector" => {
                (i.ty, rest) = typed(rest);
                let mut args = rest.split(',');
                i.a = word(args.next().unwrap_or(""));
                i.b = word(typed(args.next().unwrap_or("")).1);
                i.c = word(typed(args.next().unwrap_or("")).1);
            }
            "extractvalue" => {
                if let Some((_, values)) = rest.split_once("} ") {
                    i.a = word(values);
                    i.b = word(values.split_once(',').map_or("", |x| x.1));
                }
            }
            "getelementptr" | "load" | "store" => {
                if rest.starts_with("atomic ") || rest.starts_with("volatile ") {
                    i.op = "effect";
                    return i;
                }
                (i.ty, rest) = typed(rest);
                let mut parts = rest.split(',');
                let val = word(parts.next().unwrap_or(""));
                let ptr = word(typed(parts.next().unwrap_or("")).1);
                match op {
                    "load" => i.a = ptr,
                    "store" => {
                        i.a = val;
                        i.b = ptr
                    }
                    _ => {
                        i.a = ptr;
                        let (index_ty, index) = typed(parts.next().unwrap_or(""));
                        i.b = word(index);
                        i.c = index_ty.name;
                        if let Some(next) = parts.next().filter(|s| s.trim_start().starts_with('i'))
                        {
                            if i.b == "0" {
                                i.b = word(typed(next).1);
                                i.ty.lanes = 1
                            } else {
                                i.op = "opaque"
                            }
                        }
                    }
                }
            }
            "icmp" | "fcmp" | "select" | "add" | "sub" | "mul" | "and" | "or" | "xor" | "shl"
            | "lshr" | "trunc" | "urem" | "zext" | "sext" | "bitcast" | "fadd" | "fmul" | "br"
            | "switch" | "ptrtoint" | "freeze" => {
                if matches!(op, "icmp" | "fcmp") {
                    rest = rest.strip_prefix("samesign ").unwrap_or(rest);
                    (i.op, rest) = rest.split_once(' ').unwrap_or(("", ""));
                }
                (i.ty, rest) = typed(rest);
                i.a = word(rest);
                if let Some((_, args)) = rest.split_once(',') {
                    if op == "select" {
                        let mut parts = args.split(',');
                        i.b = word(typed(parts.next().unwrap_or("")).1);
                        i.c = word(typed(parts.next().unwrap_or("")).1);
                    } else if let Some(splat) = args.trim_start().strip_prefix("splat (") {
                        i.b = word(typed(splat).1)
                    } else {
                        i.b = word(args)
                    }
                }
                if op == "trunc" {
                    i.c = rest
                        .split_once(" to ")
                        .map_or("", |(_, ty)| typed(ty).0.name);
                }
                if op == "or" && rhs.starts_with("or disjoint ") {
                    i.op = "add"
                }
            }
            "invoke" | "atomicrmw" | "cmpxchg" | "fence" => i.op = "effect",
            _ => i.op = "opaque",
        }
        i
    }
}

// The address in iteration t is base + delta + t*step. Both delta and
// step are byte offsets. An unknown/nonlinear index is never a unit stride.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Addr<'a> {
    base: &'a str,
    iv: &'a str,
    offset: &'a str,
    delta: i64,
    step: i64,
}
impl Addr<'_> {
    fn same_stream(self, other: Self) -> bool {
        (self.base, self.iv, self.offset, self.step)
            == (other.base, other.iv, other.offset, other.step)
    }
}
#[derive(Clone, Copy)]
struct Access<'a> {
    addr: Addr<'a>,
    size: i64,
}
// Before sorting, check that unrolled source/destination pairs preserve
// relative position. Two independently contiguous streams can be permuted.
fn paired(a: &[Access], b: &[Access]) -> bool {
    if a.len() != b.len() || a.is_empty() {
        return false;
    }
    let offset =
        |x: &Access, first: &Access| (x.addr.delta - first.addr.delta) * x.addr.step.signum();
    a.iter()
        .zip(b)
        .all(|(x, y)| x.size == y.size && offset(x, &a[0]) == offset(y, &b[0]))
}

fn contiguous(xs: &mut [Access], reverse: bool) -> bool {
    xs.sort_unstable_by_key(|a| a.addr.delta);
    let Some(first) = xs.first() else {
        return false;
    };
    let mut cursor = first.addr.delta;
    for x in xs.iter() {
        if !first.addr.same_stream(x.addr) || x.addr.delta != cursor || x.size == 0 {
            return false;
        }
        cursor += x.size;
    }
    let step = first.addr.step;
    (reverse || step > 0) && cursor - first.addr.delta == step.abs()
}

// Evaluate only the integer operations feeding a scan's control flow.
// No outside SSA values, mutable buffers or loop-carried state may enter
// the predicate. The budget bounds work on shared or cyclic SSA graphs.
struct BytePredicate<'a, 'b> {
    lp: &'b Loop<'a>,
    source: Inst<'a>,
    constants: &'b HashMap<String, Vec<u8>>,
}

impl BytePredicate<'_, '_> {
    fn value(&self, id: &str, byte: u8, budget: &mut u32) -> Option<u128> {
        *budget = budget.checked_sub(1)?;
        if id == self.source.id {
            return Some(u128::from(byte));
        }
        if !id.starts_with('%') {
            return match id {
                "true" => Some(1),
                "false" | "zeroinitializer" => Some(0),
                _ => id.parse::<i128>().ok().map(|n| n as u128),
            };
        }
        let i = self.lp.def(id)?;
        let width = i.ty.bits;
        if !(1..=128).contains(&width) || i.ty.lanes != self.source.ty.lanes {
            return None;
        }
        let mask = u128::MAX >> (128 - width);
        let sign = 1u128 << (width - 1);
        let mut eval = |v| self.value(v, byte, budget);
        if i.op == "load" {
            let gep = self.lp.op(i.a, "getelementptr")?;
            let table = self.constants.get(gep.a)?;
            let k = usize::try_from(eval(gep.b)?).ok()?;
            return Some(u128::from(*table.get(k)?));
        }
        let a = eval(i.a)? & mask;
        match i.op {
            "select" => return eval(if a == 1 { i.b } else { i.c }),
            "freeze" | "zext" => return Some(a),
            "sext" => return Some(if a & sign == 0 { a } else { a | !mask }),
            "trunc" if (1..width).contains(&bits(i.c)) => {
                return Some(a & (u128::MAX >> (128 - bits(i.c))))
            }
            _ => {}
        }
        let b = eval(i.b)? & mask;
        Some(match i.op {
            "eq" => (a == b) as u128,
            "ne" => (a != b) as u128,
            "ult" => (a < b) as u128,
            "ule" => (a <= b) as u128,
            "ugt" => (a > b) as u128,
            "uge" => (a >= b) as u128,
            "slt" => ((a ^ sign) < (b ^ sign)) as u128,
            "sle" => ((a ^ sign) <= (b ^ sign)) as u128,
            "sgt" => ((a ^ sign) > (b ^ sign)) as u128,
            "sge" => ((a ^ sign) >= (b ^ sign)) as u128,
            "and" => a & b,
            "or" => a | b,
            "xor" => a ^ b,
            "add" => a.wrapping_add(b) & mask,
            "sub" => a.wrapping_sub(b) & mask,
            "shl" if b < width as u128 => (a << b) & mask,
            "lshr" if b < width as u128 => a >> b,
            _ => return None,
        })
    }
}

struct TripTest<'a> {
    iv: Inst<'a>,
    limit: &'a str,
    exit: usize,
    block: usize,
    before_load: bool,
    equal: bool,
    step: i64,
}

struct Loop<'a> {
    ins: Vec<Inst<'a>>,
    defs: HashMap<&'a str, usize>,
    exits: Vec<(&'a str, bool, usize)>, // predicate, true edge exits, destination
    blocks: &'a [Block<'a>],
    body: &'a [usize],
    guarded: Option<&'a str>,
    decl: &'a str,
}
impl<'a> Loop<'a> {
    fn parse(blocks: &'a [Block<'a>], body: &'a [usize], decl: &'a str) -> Option<Self> {
        let names: Vec<_> = body.iter().map(|&b| blocks[b].label).collect();
        let mut lp = Self {
            ins: vec![],
            defs: HashMap::new(),
            exits: vec![],
            blocks,
            body,
            guarded: None,
            decl,
        };
        for &b in body {
            let block = &blocks[b];
            let mut cases = false;
            for &s in &block.lines {
                if cases {
                    cases = !s.starts_with(']');
                    continue;
                }
                let i = Inst::parse(s, b, body[0], &names);
                if i.op == "effect" {
                    // A lazy table can have an acquire and a cold initialization
                    // call on its guard word. Never generalize arbitrary effects.
                    let guard = |line: &'a str| {
                        let (_, rhs) = line.split_once("(i8, ptr ")?;
                        let (name, _) = rhs.split_once(", i64 256)")?;
                        name.starts_with('@').then_some(name)
                    };
                    let table = guard(s)?;
                    if s.contains("load atomic i32") && s.contains(" acquire,") {
                        lp.guarded = Some(table)
                    } else if !s.starts_with("call void ") || lp.guarded != Some(table) {
                        return None;
                    }
                }
                if !i.id.is_empty() {
                    lp.defs.insert(i.id, lp.ins.len());
                }
                // A switch with a common match destination has one logical
                // early exit. Keep distinct case destinations unsupported.
                if i.op == "switch" {
                    cases = !s.contains(']');
                    if let [next, first, rest @ ..] = block.succ.as_slice() {
                        if body.contains(next)
                            && !body.contains(first)
                            && rest.iter().all(|x| x == first)
                        {
                            lp.exits.push((i.id, true, *first));
                        }
                    }
                }
                if i.op == "br" && block.succ.len() == 2 {
                    for (k, &dest) in block.succ.iter().enumerate() {
                        if !body.contains(&dest) {
                            lp.exits.push((i.a, k == 0, dest))
                        }
                    }
                }
                lp.ins.push(i)
            }
        }
        Some(lp)
    }
    fn def(&self, id: &str) -> Option<Inst<'a>> {
        self.defs.get(id).map(|&i| self.ins[i])
    }
    fn op(&self, id: &str, op: &str) -> Option<Inst<'a>> {
        self.def(id).filter(|i| i.op == op)
    }
    fn invariant(&self, s: &str) -> bool {
        (!s.is_empty() && !self.defs.contains_key(s))
            && (s.starts_with(['%', '@'])
                || s.parse::<i128>().is_ok()
                || zero(s)
                || s.parse::<f32>().is_ok())
    }
    fn induction(&self, p: Inst<'a>) -> Option<i64> {
        let mut v = p.a;
        let mut step = 0i64;
        for _ in 0..64 {
            let next = self.def(v)?;
            if next.op == "phi" && next.id != p.id {
                // A one-iteration delay of a second induction variable.
                let update = self.def(next.a)?;
                let n = update.b.parse::<i64>().ok()?;
                if update.op == "add" && update.a == next.id && p.b == "0" && next.b == update.b {
                    return Some(n);
                }
                return None;
            }
            let factor = match next.op {
                "getelementptr" => next.ty.bytes(),
                "sub" => -1,
                "add" => 1,
                _ => return None,
            };
            step = step.checked_add(factor.checked_mul(next.b.parse().ok()?)?)?;
            if next.a == p.id {
                return Some(step);
            }
            v = next.a
        }
        None
    }
    fn address(&self, ptr: &'a str) -> Option<Addr<'a>> {
        let a = self.linear(ptr, 0)?;
        if a.step == 0 || a.step.unsigned_abs() > 1 << 24 || a.delta.unsigned_abs() > 1 << 52 {
            None
        } else {
            Some(a)
        }
    }
    fn linear(&self, id: &'a str, depth: usize) -> Option<Addr<'a>> {
        if depth > 20 {
            return None;
        }
        if self.invariant(id) {
            return Some(Addr {
                base: id,
                ..Default::default()
            });
        }
        let i = self.def(id)?;
        if i.op == "phi" {
            return Some(Addr {
                base: id,
                iv: id,
                step: self.induction(i)?,
                ..Default::default()
            });
        }
        if i.op == "sub" && self.invariant(i.a) && !self.invariant(i.b) {
            let mut a = self.linear(i.b, depth + 1)?;
            if !a.offset.is_empty() {
                return None;
            }
            a.offset = i.a;
            a.step = a.step.checked_neg()?;
            a.delta = a.delta.checked_neg()?;
            return Some(a);
        }
        let mut a = self.linear(i.a, depth + 1)?;
        match i.op {
            "getelementptr" => {
                let scale = i.ty.bytes();
                if let Ok(off) = i.b.parse::<i64>() {
                    a.delta = a.delta.checked_add(off.checked_mul(scale)?)?;
                } else {
                    if a.step != 0 || !self.invariant(i.a) {
                        return None;
                    }
                    let idx = self.linear(i.b, depth + 1)?;
                    a.step = idx.step.checked_mul(scale)?;
                    a.delta = idx.delta.checked_mul(scale)?;
                    a.iv = idx.iv;
                    a.offset = idx.offset;
                }
            }
            // rustc often hoists the end pointer and spells -1-i as !i.
            "xor" if i.b == "-1" => {
                if !a.offset.is_empty() {
                    return None;
                }
                a.step = a.step.checked_neg()?;
                a.delta = !a.delta;
            }
            "add" | "sub" => {
                if let Ok(n) = i.b.parse::<i64>() {
                    a.delta = if i.op == "add" {
                        a.delta.checked_add(n)?
                    } else {
                        a.delta.checked_sub(n)?
                    }
                } else if i.op == "add" && self.invariant(i.b) && a.offset.is_empty() {
                    a.offset = i.b
                } else if self.invariant(i.a) && i.op == "add" {
                    a = self.linear(i.b, depth + 1)?;
                    if !a.offset.is_empty() {
                        return None;
                    }
                    a.offset = i.a;
                } else {
                    return None;
                }
            }
            "shl" | "mul" => {
                let n = i.b.parse::<i64>().ok()?;
                let factor = if i.op == "shl" {
                    1i64.checked_shl(u32::try_from(n).ok()?)?
                } else {
                    n
                };
                a.step = a.step.checked_mul(factor)?;
                a.delta = a.delta.checked_mul(factor)?;
            }
            _ => return None,
        }
        Some(a)
    }
    fn access(&self, i: Inst<'a>) -> Option<Access<'a>> {
        let ptr = match i.op {
            "load" => i.a,
            "store" => i.b,
            _ => return None,
        };
        Some(Access {
            addr: self.address(ptr)?,
            size: i.ty.bytes(),
        })
    }
    fn ops<'b>(&'b self, op: &'b str) -> impl Iterator<Item = Inst<'a>> + 'b {
        self.ins.iter().copied().filter(move |i| i.op == op)
    }
    fn outside(&self, id: &str) -> Option<Inst<'a>> {
        if !id.starts_with('%') || self.defs.contains_key(id) {
            return None;
        }
        self.blocks
            .iter()
            .flat_map(|b| &b.lines)
            .find(|s| s.split_once(" = ").is_some_and(|(name, _)| name == id))
            .map(|line| Inst::parse(line, 0, 0, &[]))
    }

    // Normalize the continuation edge to IV != limit or IV <u limit.
    // A comparison of the current IV is a trip test only before the load.
    fn trip_tests(&self) -> impl Iterator<Item = TripTest<'a>> + '_ {
        self.exits.iter().filter_map(|&(cond, yes, exit)| {
            let cmp = self.def(cond)?;
            let block = self.ops("br").find(|i| i.a == cond)?.block;
            let equal = matches!((cmp.op, yes), ("eq", true) | ("ne", false));
            cmp.pair().into_iter().find_map(|(v, limit)| {
                let ordered = if v == cmp.a {
                    matches!((cmp.op, yes), ("ult", false) | ("uge", true))
                } else {
                    matches!((cmp.op, yes), ("ugt", false) | ("ule", true))
                };
                if !(equal || ordered) || !self.invariant(limit) {
                    return None;
                }
                let iv = self.ops("phi").find(|p| p.a == v || p.id == v)?;
                let step = self.induction(iv)?;
                let before_load = iv.id == v;
                if before_load
                    && (block != self.body[0]
                        || self
                            .ins
                            .iter()
                            .any(|i| i.block == block && matches!(i.op, "load" | "store")))
                {
                    return None;
                }
                Some(TripTest {
                    iv,
                    limit,
                    exit,
                    block,
                    before_load,
                    equal,
                    step,
                })
            })
        })
    }

    // A fully unrolled vector sibling has no natural loop and hence no
    // recorded width. Trace the seed through an optional preheader PHI.
    fn resumes_reduction(&self, pre: &Block) -> bool {
        let reduced = |block: &Block, v: &str| {
            v.starts_with('%')
                && block.lines.iter().any(|s| {
                    s.split_once(" = ")
                        .is_some_and(|(id, rhs)| id == v && rhs.contains("@llvm.vector.reduce."))
                })
        };
        self.ops("phi").any(|p| {
            reduced(pre, p.b)
                || pre.lines.iter().any(|s| {
                    let Some((id, rhs)) = s.split_once(" = phi ") else {
                        return false;
                    };
                    id == p.b
                        && rhs.split('[').skip(1).any(|edge| {
                            pre.pred
                                .iter()
                                .any(|&b| reduced(&self.blocks[b], word(edge)))
                        })
                })
        })
    }

    fn remainder(&self) -> bool {
        // LLVM can hoist a remainder mask several blocks above the loop.
        let small = |v: &str| {
            v.parse::<u64>().is_ok_and(|n| (1..16).contains(&n))
                || self.outside(v).is_some_and(|i| match i.op {
                    "and" => matches!(i.b, "1" | "3" | "7" | "15"),
                    "urem" => matches!(i.b, "2" | "4" | "8" | "16"),
                    _ => false,
                })
        };
        if self.trip_tests().any(|t| {
            t.iv.ty.integer()
                && t.iv.ty.lanes == 1
                && match t.step {
                    1 => zero(t.iv.b) && small(t.limit),
                    -1 => t.equal && zero(t.limit) && small(t.iv.b),
                    _ => false,
                }
        }) {
            return true;
        }

        // A prologue exit may feed the main loop. Require a remainder
        // header or preheader and evidence of a separate or resumed IV.
        let tagged = |bb: &Block| {
            !bb.label.contains(".loopexit")
                && bb
                    .label
                    .split('.')
                    .any(|part| matches!(part, "epil" | "prol"))
        };
        let header = &self.blocks[self.body[0]];
        for &b in header.pred.iter().filter(|b| !self.body.contains(b)) {
            let pre = &self.blocks[b];
            if self.resumes_reduction(pre) {
                return true;
            }
            if tagged(header) || tagged(pre) {
                let mut ivs = self.ops("phi").filter(|p| self.induction(*p).is_some());
                if ivs
                    .next()
                    .is_some_and(|p| self.outside(p.b).is_some_and(|v| v.op == "phi"))
                    || ivs.next().is_some()
                {
                    return true;
                }
            }
        }
        false
    }

    // LLVM often emits one or two remainder loops. Keep their actual
    // widths, but veto promotion if a preheader PHI resumes a wide loop.
    fn resumes_wide(&self) -> bool {
        let mut work = Vec::new();
        let parents = &self.blocks[self.body[0]].pred;
        for &pre in parents
            .iter()
            .chain(parents.iter().flat_map(|&p| &self.blocks[p].pred))
        {
            if self.body.contains(&pre) {
                continue;
            }
            for s in &self.blocks[pre].lines {
                let Some((id, rhs)) = s.split_once(" = phi ") else {
                    continue;
                };
                if !self.ops("phi").any(|p| p.b == id) {
                    continue;
                }
                for edge in rhs.split('[').skip(1) {
                    let Some((v, label)) = edge.split_once(',') else {
                        continue;
                    };
                    if !v.trim_start().starts_with('%') {
                        continue;
                    }
                    let label = word(label.trim_start().trim_start_matches('%'));
                    if let Some(&p) = self.blocks[pre]
                        .pred
                        .iter()
                        .find(|&&b| self.blocks[b].label == label)
                    {
                        work.push((p, 0))
                    }
                }
            }
        }
        let mut seen = Vec::new();
        while let Some((b, d)) = work.pop() {
            if seen.contains(&b) || self.body.contains(&b) {
                continue;
            }
            if self.blocks[b].width == 256 {
                return true;
            }
            seen.push(b);
            if d < 5 {
                for &p in &self.blocks[b].pred {
                    work.push((p, d + 1))
                }
            }
        }
        false
    }
    fn recognize(&self, report: &Report) -> Option<Hit> {
        let tables = &report.tables;
        self.ops("load").next()?;
        if self.guarded.is_some() {
            return self.table(tables);
        }
        if let Some(hit) = self.fp_candidate() {
            return Some(hit);
        }
        if self.ops("store").next().is_some() {
            return self
                .checked()
                .or_else(|| self.prefix())
                .or_else(|| self.memory_prefix())
                .or_else(|| self.uppercase(&report.constants))
                .or_else(|| self.table(tables))
                .or_else(|| self.fp_map());
        }
        self.scan()
            .or_else(|| self.byte_class(&report.constants))
            .or_else(|| self.reduction())
            .or_else(|| self.count_class(&report.constants))
            .or_else(|| self.fold())
    }

    // These are proposals for translation validation. The proof replays
    // actual loads, stores, recurrences and exit bindings from verified IR.
    fn uppercase(&self, constants: &HashMap<String, Vec<u8>>) -> Option<Hit> {
        if self.body.len() != 1 || self.exits.len() != 1 || self.ops("store").count() != 1 {
            return None;
        }
        let store = self.ops("store").next()?;
        let source = self.ops("load").find(|i| i.a == store.b)?;
        if store.ty != source.ty
            || store.ty.name != "i8"
            || store.ty.lanes != 1
            || self.access(source)?.addr.step != 1
            || self.ops("load").any(|i| {
                i.id != source.id
                    && !self
                        .op(i.a, "getelementptr")
                        .is_some_and(|g| constants.contains_key(g.a))
            })
        {
            return None;
        }
        let expr = BytePredicate {
            lp: self,
            source,
            constants,
        };
        for b in 0..=255u8 {
            if expr.value(store.a, b, &mut 128)? as u8 != b.to_ascii_uppercase() {
                return None;
            }
        }
        Some(Hit::new("lut:ascii_to_upper", 8, r#""in_place":true"#))
    }

    fn count_class(&self, constants: &HashMap<String, Vec<u8>>) -> Option<Hit> {
        if self.exits.len() != 1 || self.body.len() > 8 {
            return None;
        }
        let mut carries = self.ops("phi").filter(|p| self.induction(*p).is_none());
        let acc = carries.next()?;
        if carries.next().is_some() || acc.ty.name != "i64" || acc.ty.lanes != 1 {
            return None;
        }
        let mut inputs = self.ops("load").filter(|i| {
            !self
                .op(i.a, "getelementptr")
                .is_some_and(|g| constants.contains_key(g.a))
        });
        let source = inputs.next()?;
        if inputs.next().is_some()
            || source.ty.name != "i8"
            || source.ty.lanes != 1
            || self.access(source)?.addr.step != 1
        {
            return None;
        }
        let expr = BytePredicate {
            lp: self,
            source,
            constants,
        };
        let mut set = [false; 256];
        let update = self.def(acc.a)?;
        if update.op == "add" {
            let (term, _) = update.pair().into_iter().find(|(_, x)| *x == acc.id)?;
            for b in 0..=255u8 {
                set[b as usize] = match expr.value(term, b, &mut 128)? {
                    0 => false,
                    1 => true,
                    _ => return None,
                };
            }
        } else if update.op == "opaque" {
            // A switch can branch to a shared increment block. Require a
            // direct miss edge to the merge and exactly one increment.
            let switch = self.ops("switch").next()?;
            let block = &self.blocks[switch.block];
            let (&miss, cases) = block.succ.split_first()?;
            let &hit = cases.first()?;
            // Non-header PHIs are opaque to the recurrence parser.
            let inc = self
                .ops("add")
                .find(|i| i.block == hit && i.a == acc.id && i.b == "1")?;
            let merge = self.blocks[miss].lines.iter().find_map(|line| {
                let (id, rhs) = line.split_once(" = phi i64 ")?;
                (id == update.id).then_some(rhs)
            })?;
            let incoming: Vec<_> = merge.split('[').skip(1).map(word).collect();
            if miss != update.block
                || hit == miss
                || incoming.len() != 2
                || !incoming.contains(&inc.id)
                || !incoming.contains(&acc.id)
                || switch.a != source.id
                || !cases.iter().all(|&b| b == hit)
                || self.blocks[hit].succ != [miss]
            {
                return None;
            }
            for k in block.byte_cases() {
                set[k.parse::<i16>().ok()? as u8 as usize] = true;
            }
        } else {
            return None;
        }
        let count = set.iter().filter(|&&v| v).count();
        if !(1..256).contains(&count) {
            return None;
        }
        if count == 1 {
            let key = set.iter().position(|&v| v)?.to_string();
            return Some(
                Hit::new("bytes:count_byte", 8, format!(r#""key":"{key}""#)).scalar(&key, "i8"),
            );
        }
        let lut = rewrite::class_lut(&set);
        if lut.len() != 32 {
            return None;
        }
        let mut hex = String::with_capacity(64);
        for v in lut {
            write!(hex, "{v:02x}").unwrap();
        }
        Some(Hit::new(
            "bytes:count_nibble_lut",
            8,
            format!(r#""early_exit":false,"bytes_per_iteration":1,"lut_hex":"{hex}""#),
        ))
    }

    // LLVM sometimes keeps the carry in memory instead of a PHI, e.g.
    // xs[i] += xs[i - stride]. A local finding still needs whole-body checks.
    fn memory_prefix(&self) -> Option<Hit> {
        if self.body.len() != 1 || self.exits.len() != 1 {
            return None;
        }
        let ty = self.ops("store").next()?.ty;
        if !matches!(ty.name, "i8" | "i32") || ty.lanes != 1 {
            return None;
        }
        let mut writes = Vec::new();
        let mut stride = None;
        for store in self.ops("store") {
            let sum = self.op(store.a, "add")?;
            if store.ty != ty || sum.ty != ty || (ty.bits == 32 && sum.nowrap) {
                return None;
            }
            let (current, prior) = sum.pair().into_iter().find_map(|(a, b)| {
                let load = self.op(a, "load")?;
                (load.a == store.b).then_some((load, self.op(b, "load")?))
            })?;
            let here = self.access(current)?;
            let prev = self.access(prior)?;
            let d = here.addr.delta - prev.addr.delta;
            if current.ty != ty
                || prior.ty != ty
                || !here.addr.same_stream(prev.addr)
                || !(1..=4).contains(&d)
                || stride.replace(d).is_some_and(|s| s != d)
            {
                return None;
            }
            writes.push(here);
        }
        let d = stride?;
        if self.ops("load").count() != 2 * writes.len() || !contiguous(&mut writes, false) {
            return None;
        }
        let class = match (ty.bits, d) {
            (8, _) => format!("scan:prefix_add_u8_s{d}"),
            (32, 4)
                if writes.len() == 1
                    && writes[0].addr.delta == 0
                    && self.op(writes[0].addr.iv, "phi")?.b == "1" =>
            {
                "scan:prefix_add_u32".into()
            }
            _ => return None,
        };
        let mut hit = Hit::new(class, ty.bits, r#""in_place":true,"memory_carry":true"#);
        hit.first_word = ty.bits == 32;
        hit.stride = d / ty.bytes();
        Some(hit)
    }

    // Follow every loop-carried lane backwards through all unrolled steps.
    // Each step must write exactly its sum at exactly its load address.
    fn prefix(&self) -> Option<Hit> {
        if self.body.len() != 1 || self.exits.len() != 1 {
            return None;
        }
        let stores: Vec<_> = self.ops("store").collect();
        let bits = stores.first()?.ty.bits;
        if !matches!(bits, 8 | 32) || stores.len() != self.ops("load").count() {
            return None;
        }
        let mut accesses = Vec::new();
        let mut lanes = 0;
        let mut chains = Vec::new();
        let mut carry = None;
        for phi in self
            .ops("phi")
            .filter(|p| p.ty.integer() && p.ty.bits == bits)
        {
            if self.op(phi.a, "add").is_none() || !stores.iter().any(|s| s.a == phi.a) {
                continue;
            }
            let mut v = phi.a;
            let mut offsets = Vec::new();
            while v != phi.id {
                if accesses.len() >= stores.len() {
                    return None;
                }
                let sum = self.op(v, "add")?;
                if sum.ty != phi.ty || (bits == 32 && sum.nowrap) {
                    return None;
                }
                let (load, prev) = sum
                    .pair()
                    .into_iter()
                    .find_map(|(a, b)| Some((self.op(a, "load")?, b)))?;
                if load.ty != phi.ty
                    || !stores
                        .iter()
                        .any(|s| s.a == v && s.b == load.a && s.ty == load.ty)
                {
                    return None;
                }
                let access = self.access(load)?;
                offsets.push(access.addr.delta);
                accesses.push(access);
                v = prev;
            }
            carry = Some(phi.b);
            chains.push(offsets);
            lanes += phi.ty.lanes;
        }
        if accesses.len() != stores.len() || !contiguous(&mut accesses, false) {
            return None;
        }
        let stride = lanes * bits / 8;
        let start = accesses[0].addr.delta;
        for chain in chains {
            if chain.last()? >= &(start + stride) || chain.windows(2).any(|w| w[0] - w[1] != stride)
            {
                return None;
            }
        }
        let class = match (bits, lanes) {
            (8, 1 | 2 | 3 | 4 | 6 | 8) => format!("scan:prefix_add_u8_s{lanes}"),
            (32, 1) => "scan:prefix_add_u32".into(),
            _ => return None,
        };
        let mut hit = Hit::new(
            class,
            bits,
            format!(
                r#""in_place":true,"unroll":{}"#,
                accesses[0].addr.step / stride
            ),
        );
        hit.stride = lanes;
        if bits == 32 {
            let seed = carry?;
            if !self.invariant(seed) {
                return None;
            }
            // A scan starting at index one can carry the original first
            // word. Folding that word into the slice must not add it twice.
            let a = accesses[0].addr;
            let iv = self.op(a.iv, "phi")?;
            let initial = self.outside(seed).is_some_and(|v| {
                v.op == "load"
                    && v.ty.name == "i32"
                    && v.ty.lanes == 1
                    && (v.a == a.base
                        || self
                            .outside(v.a)
                            .is_some_and(|p| p.op == "getelementptr" && p.a == a.base && zero(p.b)))
            });
            hit.first_word =
                initial && matches!((iv.b, a.delta), ("1", 0) | ("0", 4)) && a.offset.is_empty();
            if !zero(seed) && !hit.first_word {
                hit.cert = Some("scan:prefix_sum_u32_seeded");
                hit = hit.scalar(seed, "i32");
            }
            write!(
                hit.details,
                r#","seed":{},"first_word":{}"#,
                quote(seed),
                hit.first_word
            )
            .unwrap();
        }
        Some(hit)
    }
    fn table(&self, tables: &HashMap<String, &'static str>) -> Option<Hit> {
        if self.exits.is_empty() || self.exits.len() > 2 {
            return None;
        }
        let mut src = vec![];
        let mut dst = vec![];
        let mut table = None;
        for s in self.ops("store") {
            if self.guarded.is_some() && s.ty.name == "ptr" && self.invariant(s.b) {
                continue;
            }
            if s.ty.name != "i8" || s.ty.lanes != 1 {
                return None;
            }
            let mapped = self.op(s.a, "load")?;
            let gep = self.op(mapped.a, "getelementptr")?;
            let ext = self.op(gep.b, "zext")?;
            let byte = self.op(ext.a, "load")?;
            if byte.ty != s.ty || gep.ty.name != "i8" || gep.ty.lanes != 1 || !self.invariant(gep.a)
            {
                return None;
            }
            if table.replace(gep.a).is_some_and(|a| a != gep.a) {
                return None;
            }
            src.push(self.access(byte)?);
            dst.push(self.access(s)?);
        }
        let table = table?;
        if self.ops("load").count() != src.len() * 2
            || !paired(&src, &dst)
            || !contiguous(&mut src, true)
            || !contiguous(&mut dst, true)
        {
            return None;
        }
        let rev = src[0].addr.step < 0 || dst[0].addr.step < 0;
        let kind = match self.guarded {
            Some(t) if t == table && tables.get(table) == Some(&"static") => "guarded_static",
            Some(_) => return None,
            None => tables
                .get(table)
                .copied()
                .unwrap_or(if table.starts_with('@') {
                    "static"
                } else {
                    "invariant_buffer"
                }),
        };
        let direction = if rev { "reverse" } else { "forward" };
        let mut hit = Hit::new(
            if rev {
                "lut:byte_table_revmap"
            } else {
                "lut:byte_table_map"
            },
            8,
            format!(
                r#""table":{},"table_kind":"{kind}","direction":"{direction}","src_step":{},"dst_step":{}"#,
                quote(table),
                src[0].addr.step,
                dst[0].addr.step
            ),
        );
        if src[0].addr.step < 0 && dst[0].addr.step > 0 {
            if kind == "iupac" {
                hit.cert = Some("lut:iupac_revcomp_u8");
            } else if kind == "dna_revcomp" {
                hit.cert = Some("lut:dna_revcomp");
            }
        }
        hit.streams = vec![src[0].addr.base.into(), dst[0].addr.base.into()];
        Some(hit)
    }

    // Unsigned overflow may be canonicalized to a carry/borrow comparison.
    // Require the precise operands and polarity on the edge guarding the store.
    fn store_guard(&self, store: Inst<'a>, flag: Option<&str>) -> Option<(&'a str, bool)> {
        let mut block = store.block;
        // Some unrolled loops check several flags before committing any
        // result. Walk only the single-predecessor chain, never the back edge.
        for _ in 0..self.body.len() {
            if block == self.body[0] {
                return None;
            }
            let [guard] = *self.blocks[block].pred.as_slice() else {
                return None;
            };
            let [yes, no] = *self.blocks[guard].succ.as_slice() else {
                return None;
            };
            let branch = word(self.blocks[guard].lines.last()?.strip_prefix("br i1 ")?);
            let exits = match (yes == block, no == block) {
                (false, true) if !self.body.contains(&yes) => true,
                (true, false) if !self.body.contains(&no) => false,
                _ => return None,
            };
            if flag.is_none_or(|v| v == branch) {
                return Some((branch, exits));
            }
            block = guard;
        }
        None
    }
    fn unsigned_check(&self, store: Inst<'a>) -> Option<Inst<'a>> {
        let mut v = self.def(store.a)?;
        if !matches!(v.ty.name, "i32" | "i64") || v.ty.lanes != 1 || !matches!(v.op, "add" | "sub")
        {
            return None;
        }
        let (guard, exits_on_true) = self.store_guard(store, None)?;
        let cmp = self.def(guard)?;
        if cmp.ty != v.ty {
            return None;
        }
        let (lhs, rhs, fail_true) = match cmp.op {
            "ult" | "uge" => (cmp.a, cmp.b, cmp.op == "ult"),
            "ugt" | "ule" => (cmp.b, cmp.a, cmp.op == "ugt"),
            _ => return None,
        };
        if fail_true != exits_on_true {
            return None;
        }
        v.op = match v.op {
            "add" if lhs == v.id && [v.a, v.b].contains(&rhs) => "uadd",
            "sub" if lhs == v.a && rhs == v.b => "usub",
            _ => return None,
        };
        Some(v)
    }
    fn checked(&self) -> Option<Hit> {
        let mut stores = vec![];
        let mut inputs: [Vec<Access>; 2] = Default::default();
        let mut invariant = [Vec::new(), Vec::new()];
        let mut operation = None;
        let mut mode = None;
        let mut bits = 0;
        for s in self.ops("store") {
            let (call, early) = if let Some(val) = self.op(s.a, "extractvalue") {
                let call = self.def(val.a)?;
                if val.b != "0"
                    || !matches!(call.op, "uadd" | "sadd" | "usub" | "ssub" | "umul" | "smul")
                {
                    return None;
                }
                let flag = self
                    .ops("extractvalue")
                    .find(|x| x.a == call.id && x.b == "1")?;
                let early = self.store_guard(s, Some(flag.id)) == Some((flag.id, true));
                if !early
                    && !self
                        .ops("phi")
                        .any(|phi| self.flag_merge(phi.a, phi.id, flag.id, 0) == Some((true, true)))
                {
                    return None;
                }
                (call, early)
            } else if self.invariant(s.b) {
                // Error formatting may spill operands to loop-invariant stack slots.
                continue;
            } else {
                (self.unsigned_check(s)?, true)
            };
            if s.ty != call.ty
                || (bits != 0 && bits != call.ty.bits)
                || operation.replace(call.op).is_some_and(|o| o != call.op)
            {
                return None;
            }
            if mode.replace(early).is_some_and(|m| m != early) {
                return None;
            }
            for (j, (loads, input)) in inputs.iter_mut().zip([call.a, call.b]).enumerate() {
                if self.invariant(input) {
                    if !invariant[j].contains(&input) {
                        invariant[j].push(input);
                    }
                } else {
                    loads.push(self.access(self.op(input, "load")?)?)
                }
            }
            stores.push(self.access(s)?);
            bits = call.ty.bits;
        }
        let early = mode?;
        if inputs.iter().all(Vec::is_empty)
            || inputs
                .iter()
                .any(|stream| !stream.is_empty() && !paired(stream, &stores))
            || !contiguous(&mut stores, false)
        {
            return None;
        }
        for stream in &mut inputs {
            if !stream.is_empty() && (stream.len() != stores.len() || !contiguous(stream, false)) {
                return None;
            }
        }
        let mut hit = Hit::new(
            match (early, operation?, bits) {
                (false, _, _) => "checked:overflow_reduce",
                (true, "sadd", 32) => "checked:add_i32",
                (true, "ssub", 32) => "checked:sub_i32",
                (true, "uadd", 32) => "checked:add_u32",
                (true, "usub", 32) => "checked:sub_u32",
                (true, "sadd", 64) => "checked:add_i64",
                (true, "ssub", 64) => "checked:sub_i64",
                (true, "uadd", 64) => "checked:add_u64",
                (true, "usub", 64) => "checked:sub_u64",
                _ => "checked:overflow_map",
            },
            bits,
            format!(
                r#""operation":{},"early_exit":{early},"unroll":{},"scalar_lhs":{}"#,
                quote(operation?),
                stores.len(),
                !invariant[0].is_empty()
            ),
        );
        for stream in &inputs {
            if let Some(load) = stream.first() {
                hit.streams.push(load.addr.base.into());
            }
        }
        // The checked SysV ABI is lhs, rhs, output, length.
        hit.streams.push(stores[0].addr.base.into());
        for scalar in invariant.into_iter().flatten() {
            hit = hit.scalar(scalar, &format!("i{bits}"));
        }
        Some(hit)
    }
    fn flag_merge(&self, v: &str, acc: &str, flag: &str, d: usize) -> Option<(bool, bool)> {
        if d > 20 {
            return None;
        }
        if v == flag {
            return Some((true, false));
        }
        if v == acc {
            return Some((false, true));
        }
        let i = self.def(v)?;
        match i.op {
            "zext" | "sext" => self.flag_merge(i.a, acc, flag, d + 1),
            "or" => {
                let (a, b) = self.flag_merge(i.a, acc, flag, d + 1)?;
                let (x, y) = self.flag_merge(i.b, acc, flag, d + 1)?;
                Some((a || x, b || y))
            }
            "extractvalue" if i.b == "1" => Some((false, false)),
            _ => None,
        }
    }
    // The TV path reconstructs every scalar operand, bound and alias fact.
    // In particular, optimized Rust often uses a second trip counter and
    // OR-disjoint indices which need not fit the legacy linear matcher.
    fn fp_candidate(&self) -> Option<Hit> {
        if self.body.len() != 1 || self.exits.len() != 1 {
            return None;
        }
        let load = self.ops("load").next()?;
        let ty = load.ty;
        if !matches!(ty.name, "float" | "double")
            || self.ops("load").any(|x| x.ty != ty)
            || self.ops("store").any(|x| x.ty != ty)
        {
            return None;
        }
        let kind = if let Some(store) = self.ops("store").next() {
            let value = self.def(store.a)?;
            match value.op {
                "fmul"
                    if value.pair().iter().any(|&(x, y)| {
                        self.op(x, "load").is_some() && !self.defs.contains_key(y)
                    }) =>
                {
                    "scale"
                }
                "fadd"
                    if self.op(value.a, "load").is_some() && self.op(value.b, "load").is_some() =>
                {
                    "add_inplace"
                }
                "fadd"
                    if value.pair().iter().any(|&(a, b)| {
                        self.op(a, "fmul").is_some() && self.op(b, "load").is_some()
                    }) =>
                {
                    // Product-first uses the existing SAXPY proposal. It cannot
                    // match the ordered, destination-first exact certificate.
                    if self.op(value.a, "fmul").is_some() {
                        return self.fp_map();
                    }
                    if std::env::var("PARE_FP_REASSOC").as_deref() == Ok("1") {
                        "fma_saxpy"
                    } else {
                        "axpy_exact"
                    }
                }
                _ => return None,
            }
        } else {
            let phi = self.ops("phi").find(|x| x.ty == ty && ty.lanes == 1)?;
            let update = self.def(phi.a)?;
            match update.op {
                "fadd" if self.ops("fmul").next().is_none() => "sum",
                "fadd" | "fma" | "fmuladd" => {
                    let product = if update.op == "fadd" {
                        self.op(update.a, "fmul")
                            .or_else(|| self.op(update.b, "fmul"))?
                    } else {
                        update
                    };
                    if product.a == product.b
                        || self.op(product.a, "load").is_none()
                        || self.op(product.b, "load").is_none()
                    {
                        return None;
                    }
                    // Preserve the more detailed legacy report when available.
                    return self.reduction().or_else(|| {
                        Some(Hit::new(
                            format!("fp:dot_f{}", ty.bits),
                            ty.bits,
                            r#""candidate":true"#,
                        ))
                    });
                }
                _ => return None,
            }
        };
        Some(Hit::new(
            format!("fp:{kind}_f{}", ty.bits),
            ty.bits,
            r#""candidate":true"#,
        ))
    }

    fn fp_map(&self) -> Option<Hit> {
        if self.body.len() != 1 || self.exits.len() != 1 {
            return None;
        }
        let mut loads = vec![];
        let mut stores = vec![];
        let mut shape = None;
        let mut extra = 0;
        for s in self.ops("store") {
            if !matches!(s.ty.name, "float" | "double") {
                return None;
            }
            let mut y = self.def(s.a)?;
            let relu = matches!(y.op, "select" | "maxnum" | "maximumnum");
            let clamp = if relu { y.op } else { "none" };
            if matches!(y.op, "maxnum" | "maximumnum") && zero(y.b) {
                y = self.def(y.a)?;
            } else if relu {
                let cmp = self.def(y.a)?;
                if cmp.op == "ogt" && zero(cmp.b) && y.b == cmp.a && zero(y.c) {
                    y = self.def(cmp.a)?
                } else if cmp.op == "olt" && zero(cmp.a) && y.b == cmp.b && zero(y.c) {
                    y = self.def(cmp.b)?
                } else {
                    return None;
                }
            }
            let fused = matches!(y.op, "fma" | "fmuladd");
            let (load, scale, bias) = if y.op == "load" && relu && s.ty.name == "float" {
                (y, "", "")
            } else {
                let (prod, addend) = if fused {
                    (y, y.c)
                } else if y.op == "fadd" {
                    y.pair()
                        .into_iter()
                        .find_map(|(a, b)| Some((self.op(a, "fmul")?, b)))?
                } else {
                    return None;
                };
                let (load, scale) = prod.pair().into_iter().find_map(|(a, b)| {
                    self.op(a, "load")
                        .filter(|_| self.invariant(b))
                        .map(|l| (l, b))
                })?;
                if self.invariant(addend) {
                    (load, scale, addend)
                } else {
                    // SAXPY must read the old destination, not a third stream.
                    let dst = self.op(addend, "load")?;
                    if relu || dst.a != s.b || dst.ty != s.ty || load.a == s.b {
                        return None;
                    }
                    extra += 1;
                    (load, scale, "")
                }
            };
            let kind = (clamp, fused, y.op, s.ty.name, scale, bias);
            if shape.replace(kind).is_some_and(|x| x != kind) || load.ty != s.ty {
                return None;
            }
            loads.push(self.access(load)?);
            stores.push(self.access(s)?);
        }
        if !paired(&loads, &stores)
            || !contiguous(&mut loads, false)
            || !contiguous(&mut stores, false)
            || loads.len() + extra != self.ops("load").count()
        {
            return None;
        }
        let (clamp, fused, op, ty, scale, bias) = shape?;
        let relu = clamp != "none";
        let lanes = self.ops("store").next()?.ty.lanes;
        let operand_ty = if lanes == 1 {
            ty.to_owned()
        } else {
            format!("<{lanes} x {ty}>")
        };
        let mut hit = Hit::new(
            match (ty, relu, extra) {
                ("double", true, _) => "fp:fma_relu_f64",
                ("double", _, 0) => "fp:fma_affine_f64",
                ("double", _, _) => "fp:fma_saxpy_f64",
                (_, _, 0) => "fp:fma_map",
                _ => "fp:fma_saxpy_f32",
            },
            bits(ty),
            format!(
                r#""clamp":"{clamp}","relu":{relu},"fused":{fused},"affine":{},"scale":{},"bias":{}"#,
                op != "load" && extra == 0,quote(scale),quote(bias)
            ),
        ).scalar(scale,&operand_ty).scalar(bias,&operand_ty);
        hit.streams = vec![stores[0].addr.base.into(), loads[0].addr.base.into()];
        if ty == "float" && relu && op != "load" {
            hit.cert = Some("fp:fma_relu_f32");
        }
        Some(hit)
    }

    // The match branch must expose a position. A boolean "any", a validation
    // failure and an unrelated loop bound are insufficient.
    fn position(&self, exit: usize) -> bool {
        let mut work = vec![(exit, 0)];
        let mut visited = vec![];
        let mut vars: Vec<_> = self
            .ops("phi")
            .filter(|p| self.induction(*p).is_some())
            .map(|p| p.id)
            .collect();
        for i in &self.ins {
            if matches!(i.op, "ptrtoint" | "add" | "sub" | "getelementptr") && vars.contains(&i.a) {
                vars.push(i.id)
            }
        }
        while let Some((b, d)) = work.pop() {
            if d > 3 || visited.contains(&b) || self.body.contains(&b) {
                continue;
            }
            visited.push(b);
            for line in &self.blocks[b].lines {
                if line.contains(" = phi ")
                    || line.contains(" = ptrtoint ")
                    || line.starts_with("ret ")
                    || line.contains(" = insertvalue ")
                    || line.starts_with("store ")
                    || line.contains(" = sub ")
                    || line.contains(" = add ")
                {
                    let rhs = line.split_once(" = ").map_or(*line, |p| p.1);
                    if rhs
                        .match_indices('%')
                        .any(|(k, _)| vars.contains(&word(&rhs[k..])))
                    {
                        return true;
                    }
                }
            }
            if self.blocks[b].succ.len() == 1 {
                work.push((self.blocks[b].succ[0], d + 1))
            }
        }
        false
    }
    // A logical delimiter test may span several branches. Account for
    // every guard on the unique path to the backedge before issuing a hint.
    fn delimiter_chain(&self) -> Option<Hit> {
        let mut inputs = self.ops("load");
        let load = inputs.next()?;
        if inputs.next().is_some()
            || load.ty.name != "i8"
            || load.ty.lanes != 1
            || self.access(load)?.addr.step != 1
        {
            return None;
        }
        let mut keys = vec![];
        let mut exit = None;
        for b in self.search_path()? {
            let bb = &self.blocks[b];
            let guard = self
                .ins
                .iter()
                .find(|i| i.block == b && matches!(i.op, "br" | "switch"))?;
            let yes = !self.body.contains(&bb.succ[0]);
            let dest = bb.succ[usize::from(!yes)];
            if exit.replace(dest).is_some_and(|prev| prev != dest) {
                return None;
            }
            if guard.op == "switch" {
                let before = keys.len();
                keys.extend(bb.byte_cases());
                if guard.a != load.id
                    || yes
                    || keys.len() - before + 1 != bb.succ.len()
                    || bb.succ[1..].iter().any(|&e| e != dest)
                {
                    return None;
                }
            } else {
                let mut part = vec![];
                if !self.predicate(guard.a, yes, &mut vec![], &mut part, 0) || part.is_empty() {
                    return None;
                }
                keys.extend(part);
            }
        }
        if !self.position(exit?) {
            return None;
        }
        Self::byte_search(keys, 1)
    }

    fn scan(&self) -> Option<Hit> {
        if self.ops("load").count() > 8 {
            return None;
        }
        if self.exits.len() > 2 || self.ops("switch").next().is_some() {
            return self.delimiter_chain();
        }
        if self.exits.len() < 2 {
            return None;
        }
        for &(cond, yes, exit) in &self.exits {
            let mut keys = vec![];
            let mut loads = vec![];
            if !self.predicate(cond, yes, &mut loads, &mut keys, 0)
                || loads.len() != self.ops("load").count()
                || !contiguous(&mut loads, false)
                || !self.position(exit)
            {
                continue;
            }
            return Self::byte_search(keys, loads[0].addr.step);
        }
        None
    }

    // A vector reduction can be treated lane by lane only when a nonzero
    // mask exits the loop and an empty mask continues it.
    fn lane_guard(&self, branch: Inst<'a>) -> Option<(&'a str, usize, usize)> {
        let [yes, no] = *self.blocks[branch.block].succ.as_slice() else {
            return None;
        };
        let cond = self.def(branch.a)?;
        let (mask, exit, next) = match cond.op {
            "reduce_or" => (cond, yes, no),
            "ne" if zero(cond.b) => (self.def(cond.a)?, yes, no),
            "eq" if zero(cond.b) => (self.def(cond.a)?, no, yes),
            _ => return None,
        };
        if self.body.contains(&exit) || !self.body.contains(&next) || mask.ty.lanes != 16 {
            return None;
        }
        let value = match mask.op {
            "reduce_or" | "bitcast" if mask.ty.name == "i1" => mask.a,
            "movemask" if mask.ty.name == "i8" => {
                let ext = self.op(mask.a, "sext")?;
                (ext.ty.name == "i1" && ext.ty.lanes == 16).then_some(ext.a)?
            }
            _ => return None,
        };
        Some((value, exit, next))
    }

    fn byte_class(&self, constants: &HashMap<String, Vec<u8>>) -> Option<Hit> {
        if self.body.len() > 32 || self.ins.iter().any(|i| matches!(i.op, "opaque" | "effect")) {
            return None;
        }
        let mut input = None;
        let mut lookups = Vec::new();
        for load in self.ops("load") {
            if load.ty.name != "i8" || !matches!(load.ty.lanes, 1 | 16) {
                return None;
            }
            if let Some(a) = self.access(load) {
                if a.addr.step != load.ty.lanes || input.replace(load).is_some() {
                    return None;
                }
            } else {
                let gep = self.op(load.a, "getelementptr")?;
                let index = self.op(gep.b, "zext")?;
                if load.ty.lanes != 1
                    || index.ty != load.ty
                    || gep.ty != load.ty
                    || !constants.contains_key(gep.a)
                {
                    return None;
                }
                lookups.push(load);
            }
        }
        let source = input?;
        let lanes = source.ty.lanes;
        if self.ops("phi").any(|p| self.induction(p).is_none()) {
            return None;
        }
        let trips: Vec<_> = self
            .trip_tests()
            .filter(|t| t.step.unsigned_abs() == lanes as u64)
            .map(|t| t.block)
            .collect();
        if trips.is_empty() {
            return None;
        }

        enum Edge<'a> {
            Next(usize),
            Branch(&'a str, usize, usize),
            Switch(&'a str, Vec<u8>, &'a [usize]),
        }
        let mut has_switch = false;
        let mut edges = HashMap::new();
        for &b in self.body {
            let bb = &self.blocks[b];
            let end = self
                .ins
                .iter()
                .find(|i| i.block == b && matches!(i.op, "br" | "switch"))?;
            let edge = if trips.contains(&b) || bb.succ.len() == 1 {
                Edge::Next(*bb.succ.iter().find(|s| self.body.contains(s))?)
            } else if end.op == "switch" {
                if end.ty.name != "i8" || lanes != 1 {
                    return None;
                }
                let cases = bb
                    .byte_cases()
                    .map(|s| s.parse::<i16>().ok().map(|x| x as u8))
                    .collect::<Option<Vec<_>>>()?;
                if cases.len() + 1 != bb.succ.len() {
                    return None;
                }
                has_switch = true;
                Edge::Switch(end.a, cases, &bb.succ)
            } else if lanes == 16 {
                let (cond, hit, miss) = self.lane_guard(*end)?;
                Edge::Branch(cond, hit, miss)
            } else {
                let [yes, no] = *bb.succ.as_slice() else {
                    return None;
                };
                Edge::Branch(end.a, yes, no)
            };
            edges.insert(b, edge);
        }

        // Follow the actual edges for every input. Trip tests are assumed
        // to permit one more step. Check every executed lookup, even when
        // a later select ignores it. This distinguishes a guarded small
        // array from an unconditional out-of-bounds access.
        let predicate = BytePredicate {
            lp: self,
            source,
            constants,
        };
        let mut set = [false; 256];
        let mut exit = None;
        let header = self.body[0];
        for x in 0..=255u8 {
            let mut block = header;
            let mut read = false;
            let mut budget = 128;
            for _ in 0..self.body.len() {
                read |= block == source.block;
                for load in lookups.iter().filter(|l| l.block == block) {
                    predicate.value(load.id, x, &mut budget)?;
                }
                block = match edges.get(&block)? {
                    Edge::Next(next) => *next,
                    Edge::Branch(cond, yes, no) => {
                        if predicate.value(cond, x, &mut budget)? != 0 {
                            *yes
                        } else {
                            *no
                        }
                    }
                    Edge::Switch(id, cases, succ) => {
                        let v = predicate.value(id, x, &mut budget)? as u8;
                        succ[cases.iter().position(|&k| k == v).map_or(0, |i| i + 1)]
                    }
                };
                if !edges.contains_key(&block) {
                    if !has_switch && exit.replace(block).is_some_and(|old| old != block) {
                        return None;
                    }
                    set[x as usize] = true;
                    break;
                }
                if block == header {
                    break;
                }
            }
            if !read || (block != header && edges.contains_key(&block)) {
                return None;
            }
        }
        let count = set.iter().filter(|&&v| v).count();
        if matches!(count, 0 | 256) {
            return None;
        }
        // Leave simple equality and sign-bit tests with the existing
        // recognizers, including their result-position requirements.
        let lookup = !lookups.is_empty();
        if !lookup
            && !has_switch
            && ((matches!(count, 1 | 255)
                && self
                    .ins
                    .iter()
                    .any(|i| matches!(i.op, "eq" | "ne") && i.ty.name == "i8" && i.a == source.id))
                || set.iter().enumerate().all(|(i, &v)| v == (i >= 128)))
        {
            return None;
        }
        let lut = rewrite::class_lut(&set);
        let key = if lut.len() == 32 {
            "bytes:find_first_nibble_lut"
        } else {
            "bytes:find_first_byte_class"
        };
        let mut hex = String::with_capacity(2 * lut.len());
        for v in lut {
            write!(hex, "{v:02x}").unwrap();
        }
        Some(Hit::new(
            key,
            8,
            format!(
                r#""early_exit":true,"bytes_per_iteration":{lanes},"lut_hex":"{hex}","constant_lookup":{lookup}"#
            ),
        ))
    }

    fn byte_search(mut keys: Vec<&str>, step: i64) -> Option<Hit> {
        keys.sort_unstable();
        keys.dedup();
        let class = match keys.len() {
            0 => "bytes:find_first_non_ascii".to_string(),
            n @ 1..=4 => format!("bytes:find_first_delim{n}"),
            _ => return None,
        };
        let mut hit = Hit::new(
            class,
            8,
            format!(
                r#""early_exit":true,"bytes_per_iteration":{step},"keys":[{}]"#,
                keys.iter()
                    .copied()
                    .map(quote)
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        );
        for k in keys {
            hit = hit.scalar(k, "i8");
        }
        Some(hit)
    }

    fn packed_keys(&self, mut v: &'a str, lanes: i64, keys: &mut Vec<&'a str>) -> bool {
        // Walk the invariant insert chain in the preheader. Poison or
        // overwritten lanes are not additional delimiters.
        let mut mask = 0;
        for _ in 0..lanes {
            let Some(line) = self
                .blocks
                .iter()
                .flat_map(|b| &b.lines)
                .find(|s| s.split_once(" = ").is_some_and(|(id, _)| id == v))
            else {
                return false;
            };
            let i = Inst::parse(line, 0, 0, &[]);
            let Ok(index) = i.c.parse::<i64>() else {
                return false;
            };
            if i.op != "insertelement" || !(0..lanes).contains(&index) || !self.invariant(i.b) {
                return false;
            }
            mask |= 1 << index;
            keys.push(i.b);
            v = i.a
        }
        mask == (1 << lanes) - 1
    }
    fn sign_inputs(&self, v: &str, loads: &mut Vec<Access<'a>>, d: usize) -> bool {
        if d > 12 || loads.len() > 8 {
            return false;
        }
        let Some(i) = self.def(v) else { return false };
        match i.op {
            "load" => self.access(i).is_some_and(|a| {
                loads.push(a);
                true
            }),
            "or" if i.ty.lanes > 1 => {
                self.sign_inputs(i.a, loads, d + 1) && self.sign_inputs(i.b, loads, d + 1)
            }
            "bitcast" => self.sign_inputs(i.a, loads, d + 1),
            _ => false,
        }
    }
    fn predicate(
        &self,
        v: &str,
        yes: bool,
        loads: &mut Vec<Access<'a>>,
        keys: &mut Vec<&'a str>,
        d: usize,
    ) -> bool {
        if d > 12 || keys.len() > 4 {
            return false;
        }
        let Some(i) = self.def(v) else { return false };
        match i.op {
            "bitcast" | "reduce_or" => self.predicate(i.a, yes, loads, keys, d + 1),
            "movemask" if yes && i.ty.name == "i8" => self.sign_inputs(i.a, loads, 0),
            "or" | "and" if i.ty.name == "i1" && (i.op == "or") == yes => {
                self.predicate(i.a, yes, loads, keys, d + 1)
                    && self.predicate(i.b, yes, loads, keys, d + 1)
            }
            "select" if yes && i.b == "true" => {
                self.predicate(i.a, true, loads, keys, d + 1)
                    && self.predicate(i.c, true, loads, keys, d + 1)
            }
            "slt" | "sgt" | "ugt" | "ult" | "uge" | "sle" | "sge" | "ule" if i.ty.name == "i8" => {
                let sign = match i.op {
                    "slt" if zero(i.b) => true,
                    "ugt" if i.b == "127" => true,
                    "uge" if matches!(i.b, "128" | "-128") => true,
                    "sgt" if i.b == "-1" => false,
                    "sge" if zero(i.b) => false,
                    "ule" if i.b == "127" => false,
                    "ult" if matches!(i.b, "128" | "-128") => false,
                    _ => return false,
                };
                sign == yes && keys.is_empty() && self.sign_inputs(i.a, loads, 0)
            }
            "eq" | "ne" => {
                if zero(i.b) && self.op(i.a, "load").is_none() {
                    if let Some(mask) = self
                        .op(i.a, "and")
                        .filter(|v| v.ty.name == "i8" && matches!(v.b, "-128" | "128"))
                    {
                        return (i.op == "ne") == yes && self.sign_inputs(mask.a, loads, 0);
                    }
                    return self.predicate(i.a, (i.op == "ne") == yes, loads, keys, d + 1);
                }
                if i.ty.name != "i8" || (i.op == "eq") != yes {
                    return false;
                }
                for (v, k) in i.pair() {
                    if let Some(shuffle) = self
                        .op(v, "shufflevector")
                        .filter(|s| zero(s.c) && self.invariant(k) && (2..=4).contains(&s.ty.lanes))
                    {
                        let Some(insert) =
                            self.op(shuffle.a, "insertelement").filter(|e| zero(e.c))
                        else {
                            return false;
                        };
                        let Some(a) = self.op(insert.b, "load").and_then(|l| self.access(l)) else {
                            return false;
                        };
                        if !keys.is_empty() || !loads.is_empty() {
                            return false;
                        }
                        loads.push(a);
                        return self.packed_keys(k, shuffle.ty.lanes, keys);
                    }
                    if let Some(load) = self
                        .op(v, "load")
                        .filter(|l| l.ty.lanes == 1 && self.invariant(k))
                    {
                        let Some(a) = self.access(load) else {
                            return false;
                        };
                        if keys.is_empty() {
                            if !loads.is_empty() {
                                return false;
                            }
                            loads.push(a)
                        } else if loads[0].addr != a.addr {
                            return false;
                        }
                        keys.push(k);
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    // Classify every contribution to a recurrence, including interleaved
    // partial sums. Require the complete sweep of each independent stream.
    fn contribution(
        &self,
        i: Inst<'a>,
    ) -> Option<(&'static str, Inst<'a>, Option<Inst<'a>>, &'a str)> {
        if i.op == "zext" && i.ty.name == "i1" || i.op == "select" && i.b == "1" && zero(i.c) {
            let cmp = self.def(i.a)?;
            if cmp.ty.name != "i8" {
                return None;
            }
            let a = self.op(cmp.a, "load")?;
            if cmp.op == "ne" {
                return Some(("bytes:hamming_u8", a, Some(self.op(cmp.b, "load")?), ""));
            }
            if cmp.op == "eq" && self.invariant(cmp.b) {
                return Some(("bytes:count_byte", a, None, cmp.b));
            }
        }
        // Packed comparison masks are also reduced with a scalar popcount.
        if i.op == "zext" && matches!(i.ty.name, "i16" | "i32") {
            let pop = self.op(i.a, "ctpop")?;
            let mask = self.op(pop.a, "bitcast")?;
            let cmp = self.op(mask.a, "ne")?;
            let a = self.op(cmp.a, "load")?;
            let b = self.op(cmp.b, "load")?;
            if pop.ty == i.ty
                && mask.ty.name == "i1"
                && mask.ty.lanes == pop.ty.bits
                && cmp.ty.name == "i8"
                && cmp.ty.lanes == mask.ty.lanes
                && a.ty == cmp.ty
                && b.ty == cmp.ty
            {
                return Some(("bytes:hamming_u8", a, Some(b), ""));
            }
            return None;
        }
        if matches!(i.op, "ctpop" | "trunc") {
            let pop = if i.op == "trunc" {
                self.op(i.a, "ctpop")?
            } else {
                i
            };
            let input = self.def(pop.a)?;
            if pop.ty.name != "i64" || input.ty != pop.ty {
                return None;
            }
            if input.op == "load" {
                return Some(("bitset:popcnt_u64", input, None, ""));
            }
            // Normalize operand order for AND-NOT before matching the streams.
            if input.op == "and" {
                for (x, y) in input.pair() {
                    if let Some(inv) = self.op(y, "xor").filter(|i| i.b == "-1") {
                        return Some((
                            "bitset:andnot_popcnt_u64",
                            self.op(x, "load")?,
                            Some(self.op(inv.a, "load")?),
                            "",
                        ));
                    }
                }
            }
            let kind = match input.op {
                "and" => "bitset:and_popcnt_u64",
                "or" => "bitset:or_popcnt_u64",
                "xor" => "bitset:xor_popcnt_u64",
                _ => return None,
            };
            return Some((
                kind,
                self.op(input.a, "load")?,
                Some(self.op(input.b, "load")?),
                "",
            ));
        }
        if matches!(i.op, "fmul" | "fma" | "fmuladd") && matches!(i.ty.name, "float" | "double") {
            return Some((
                if i.ty.name == "double" {
                    "fp:dot_f64"
                } else {
                    "fp:dot_f32"
                },
                self.op(i.a, "load")?,
                Some(self.op(i.b, "load")?),
                "",
            ));
        }
        if i.op != "mul" || !matches!(i.ty.bits, 32 | 64) {
            return None;
        }
        let x = self.def(i.a)?;
        let y = self.def(i.b)?;
        if x.ty != y.ty {
            return None;
        }
        let class = match (x.ty.name, x.op, y.op) {
            ("i8", "sext", "sext") => "ai:dot_i8_i8",
            ("i8", "zext", "sext") | ("i8", "sext", "zext") => "ai:dot_u8_i8",
            ("i16", "sext", "sext") => "ai:dot_i16",
            _ => return None,
        };
        let (x, y) = if y.op == "zext" { (y, x) } else { (x, y) };
        Some((
            class,
            self.op(x.a, "load")?,
            Some(self.op(y.a, "load")?),
            "",
        ))
    }
    fn reduction(&self) -> Option<Hit> {
        if self.exits.len() != 1 || self.body.len() != 1 {
            return None;
        }
        let mut left: Vec<Access> = vec![];
        let mut right = vec![];
        let mut shape = None;
        let mut fused = None;
        for p in self.ops("phi") {
            if self.induction(p).is_some() {
                continue;
            }
            let mut v = p.a;
            while v != p.id {
                if left.len() > 128 {
                    return None;
                }
                let sum = self.def(v)?;
                let ((class, a, b, key), prev) = match sum.op {
                    "fma" | "fmuladd" => (self.contribution(sum)?, sum.c),
                    "select" => {
                        // Conditional increment without an intermediate zext.
                        let inc = self.op(sum.b, "add")?;
                        if inc.a != sum.c || inc.b != "1" {
                            return None;
                        }
                        let one = Inst {
                            b: "1",
                            c: "0",
                            ..sum
                        };
                        (self.contribution(one)?, sum.c)
                    }
                    "add" | "fadd" => sum.pair().into_iter().find_map(|(x, y)| {
                        let term = self.def(x)?;
                        if term.op == "load"
                            && term.ty == p.ty
                            && term.ty.lanes == 1
                            && sum.op == "add"
                            && !sum.nowrap
                        {
                            let key = match term.ty.name {
                                "i32" => "reduce:sum_u32_wrapping",
                                "i64" => "reduce:sum_u64_wrapping",
                                _ => return None,
                            };
                            return Some(((key, term, None, ""), y));
                        }
                        if matches!(term.op, "fma" | "fmuladd") {
                            return None;
                        }
                        Some((self.contribution(term)?, y))
                    })?,
                    _ => return None,
                };
                if class.starts_with("bitset:")
                    && (!matches!(p.ty.name, "i32" | "i64") || sum.op != "add")
                {
                    return None;
                }
                if class.starts_with("fp:") {
                    let f = matches!(sum.op, "fma" | "fmuladd");
                    if fused.replace(f).is_some_and(|old| old != f) {
                        return None;
                    }
                }
                let kind = (class, a.ty.bits, key);
                if shape.replace(kind).is_some_and(|x| x != kind) {
                    return None;
                }
                let mut x = self.access(a)?;
                if let Some(b) = b {
                    let mut y = self.access(b)?;
                    if x.addr.base == y.addr.base {
                        return None;
                    }
                    // Normalize commuted copies to the first pair, preserving
                    // operand roles for asymmetric reductions.
                    if !matches!(class, "bitset:andnot_popcnt_u64" | "ai:dot_u8_i8")
                        && left
                            .first()
                            .is_some_and(|first| first.addr.base == y.addr.base)
                    {
                        std::mem::swap(&mut x, &mut y)
                    }
                    right.push(y);
                }
                left.push(x);
                v = prev;
            }
        }
        let (class, bits, key) = shape?;
        if left.len() + right.len() != self.ops("load").count()
            || !right.is_empty() && !paired(&left, &right)
            || !contiguous(&mut left, false)
            || !right.is_empty() && !contiguous(&mut right, false)
        {
            return None;
        }
        let mut hit = Hit::new(
            class,
            bits,
            format!(
                r#""elements_per_iteration":{},"key":{}"#,
                left[0].addr.step * 8 / bits,
                if key.is_empty() {
                    "null".into()
                } else {
                    quote(key)
                }
            ),
        )
        .scalar(key, "i8");
        if let Some(f) = fused {
            write!(hit.details, r#","fused":{f}"#).unwrap();
        }
        hit.streams.push(left[0].addr.base.into());
        if let Some(r) = right.first() {
            hit.streams.push(r.addr.base.into());
        }
        Some(hit)
    }

    // Recover a two-state recurrence in reverse unroll order. Every step
    // must use the very same element in both chains (or the new Adler A).
    fn tuple_fold(&self, p: Inst<'a>, q: Inst<'a>) -> Option<Hit> {
        if p.ty != q.ty || !p.ty.integer() || p.ty.lanes != 1 {
            return None;
        }
        let mut inputs = self
            .ops("load")
            .map(|i| Some((self.access(i)?, i)))
            .collect::<Option<Vec<_>>>()?;
        if inputs.len() > 64
            || !contiguous(&mut inputs.iter().map(|x| x.0).collect::<Vec<_>>(), false)
        {
            return None;
        }
        inputs.sort_by_key(|x| x.0.addr.delta);
        for (a, b) in [(p, q), (q, p)] {
            let trace = || {
                let (mut x, mut y) = (a.a, b.a);
                let mut family = None;
                for &(_, load) in inputs.iter().rev() {
                    let u = self.def(x)?;
                    let v = self.def(y)?;
                    let step = |i: Inst<'a>, value| {
                        i.pair()
                            .into_iter()
                            .find_map(|(a, b)| (a == value).then_some(b))
                    };
                    let kind = match (u.op, v.op) {
                        ("min", "max") | ("smin", "smax") if load.ty == a.ty => {
                            x = step(u, load.id)?;
                            y = step(v, load.id)?;
                            if u.op == "min" {
                                "min_max"
                            } else {
                                "signed_min_max"
                            }
                        }
                        ("add", "add") if load.ty == a.ty => {
                            x = step(u, load.id)?;
                            y = v.pair().into_iter().find_map(|(w, prev)| {
                                let sq = self.op(w, "mul")?;
                                (sq.a == load.id && sq.b == load.id).then_some(prev)
                            })?;
                            "sum_sq"
                        }
                        ("urem", "urem" | "select")
                            if a.ty.name == "i32"
                                && a.b == "1"
                                && b.b == "0"
                                && load.ty.name == "i8"
                                && u.b == "65521" =>
                        {
                            let add = self.op(u.a, "add")?;
                            let total = if v.op == "urem" && v.b == "65521" {
                                v.a
                            } else if v.op == "select" {
                                let cmp = self.op(v.a, "ult")?;
                                let sub = self.op(v.c, "add")?;
                                if cmp.a != v.b
                                    || cmp.b != "65521"
                                    || sub.a != v.b
                                    || sub.b != "-65521"
                                {
                                    return None;
                                }
                                v.b
                            } else {
                                return None;
                            };
                            y = step(self.op(total, "add")?, x)?;
                            x = add.pair().into_iter().find_map(|(w, prev)| {
                                (self.op(w, "zext")?.a == load.id).then_some(prev)
                            })?;
                            "adler32"
                        }
                        _ => return None,
                    };
                    if family.replace(kind).is_some_and(|k| k != kind) {
                        return None;
                    }
                }
                if x != a.id || y != b.id {
                    return None;
                }
                family
            };
            if let Some(kind) = trace() {
                let mut hit = Hit::new(
                    format!("fold:{kind}"),
                    inputs.first()?.1.ty.bits,
                    format!(
                        r#""unroll":{},"state_bits":{},"arity":2"#,
                        inputs.len(),
                        a.ty.bits
                    ),
                );
                hit.fold = Some(format!(r#"["tuple","{kind}"]"#));
                return Some(hit);
            }
        }
        None
    }

    fn fold(&self) -> Option<Hit> {
        if self.body.len() != 1 || self.exits.len() != 1 {
            return None;
        }
        let mut phis = self.ops("phi").filter(|p| self.induction(*p).is_none());
        let p = phis.next()?;
        if let Some(q) = phis.next() {
            if phis.next().is_some() {
                return None;
            }
            return self.tuple_fold(p, q);
        }
        if !p.ty.integer() || p.ty.lanes != 1 {
            return None;
        }
        let mut inputs = Vec::new();
        for i in self.ops("load") {
            if i.ty != p.ty {
                return None;
            }
            inputs.push((self.access(i)?, i.id))
        }
        if inputs.len() > 64
            || !contiguous(&mut inputs.iter().map(|x| x.0).collect::<Vec<_>>(), false)
        {
            return None;
        }
        inputs.sort_by_key(|x| x.0.addr.delta);
        // Every step must be isomorphic, with the previous result
        // substituted for the seed. Looking for the next state in SSA order
        // also handles F(acc,x) = (acc * k) + x and repeated uses of acc.
        let root = self.def(p.a)?.op;
        let mut state = p.id;
        let mut canonical = None;
        let mut k = None;
        let mut candidates = self.ops(root).filter(|i| i.id != p.id);
        for (idx, &(_, elem)) in inputs.iter().enumerate() {
            let last = idx + 1 == inputs.len();
            let (next, expr, param) = candidates.find_map(|i| {
                if last != (i.id == p.a) {
                    return None;
                }
                let mut tree = Tree {
                    lp: self,
                    seed: state,
                    elem,
                    bits: p.ty.bits,
                    k,
                    nodes: 0,
                };
                let expr = tree.expr(i.id)?;
                if !expr.contains("\"elem\"")
                    || !expr.contains("\"acc\"")
                    || canonical.as_ref().is_some_and(|old| *old != expr)
                {
                    return None;
                }
                Some((i.id, expr, tree.k))
            })?;
            state = next;
            k = param;
            canonical = Some(expr);
        }
        let mut hit = Hit::new(
            if p.ty.bits == 32 {
                "fold:general_u32"
            } else {
                "fold:general_scalar"
            },
            p.ty.bits,
            format!(
                r#""unroll":{},"invariant":{}"#,
                inputs.len(),
                k.map(quote).unwrap_or_else(|| "null".into())
            ),
        );
        if let Some(param) = k {
            hit = hit.scalar(param, p.ty.name);
        }
        hit.fold = canonical;
        Some(hit)
    }
}

fn zero(s: &str) -> bool {
    matches!(
        s,
        "0" | "zeroinitializer" | "0.000000e+00" | "0.0" | "false"
    )
}
struct Tree<'a, 'b> {
    lp: &'b Loop<'a>,
    seed: &'a str,
    elem: &'a str,
    bits: i64,
    k: Option<&'a str>,
    nodes: usize,
}
impl<'a> Tree<'a, '_> {
    fn expr(&mut self, v: &'a str) -> Option<String> {
        self.nodes += 1;
        if self.nodes > 255 {
            return None;
        }
        if v == self.elem {
            return Some(quote("elem"));
        }
        if let Ok(n) = v.parse::<i128>() {
            return Some((n & ((1i128 << self.bits) - 1)).to_string());
        }
        if self.lp.invariant(v) && v.starts_with('%') {
            if self.k.replace(v).is_some_and(|x| x != v) {
                return None;
            }
            return Some(quote("k"));
        }
        if v == self.seed {
            return Some(quote("acc"));
        }
        let i = self.lp.def(v)?;
        if i.op == "select" {
            let c = self.lp.def(i.a)?;
            if !matches!(
                c.op,
                "eq" | "ne" | "ult" | "ugt" | "ule" | "uge" | "slt" | "sgt" | "sle" | "sge"
            ) {
                return None;
            }
            return Some(format!(
                r#"["select",{},{},{}]"#,
                self.expr(i.a)?,
                self.expr(i.b)?,
                self.expr(i.c)?
            ));
        }
        if i.ty.bits != self.bits
            || !matches!(
                i.op,
                "add"
                    | "sub"
                    | "mul"
                    | "and"
                    | "or"
                    | "xor"
                    | "min"
                    | "max"
                    | "smin"
                    | "smax"
                    | "sat_add"
                    | "sat_sub"
                    | "eq"
                    | "ne"
                    | "ult"
                    | "ugt"
                    | "ule"
                    | "uge"
                    | "slt"
                    | "sgt"
                    | "sle"
                    | "sge"
            )
        {
            return None;
        }
        let mut a = self.expr(i.a)?;
        let mut b = self.expr(i.b)?;
        if matches!(
            i.op,
            "add" | "mul" | "and" | "or" | "xor" | "min" | "max" | "smin" | "smax" | "sat_add"
        ) && (b == "\"acc\"" || !a.contains("\"acc\"") && b.contains("\"acc\""))
        {
            std::mem::swap(&mut a, &mut b)
        }
        Some(format!("[{},{a},{b}]", quote(i.op)))
    }
}
