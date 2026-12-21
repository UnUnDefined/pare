//! Strict machine-written plans. Only proof metadata accepts arbitrary JSON.
//! Reject duplicate keys, unknown fields, stale modules and unrecognized ABIs.
use super::{sha256::sha256_hex, Result};
use std::collections::BTreeMap;

type Object<'a> = BTreeMap<&'a str, Json<'a>>;
enum Json<'a> {
    Str(&'a str),
    Int(u64),
    Other,
    Array(Vec<Self>),
    Object(Object<'a>),
}
impl<'a> Json<'a> {
    fn string(self) -> Result<&'a str> {
        if let Self::Str(s) = self {
            Ok(s)
        } else {
            Err("expected string".into())
        }
    }
    fn object(self) -> Result<Object<'a>> {
        if let Self::Object(o) = self {
            Ok(o)
        } else {
            Err("expected object".into())
        }
    }
    fn array(self) -> Result<Vec<Self>> {
        if let Self::Array(a) = self {
            Ok(a)
        } else {
            Err("expected array".into())
        }
    }
    fn number(self) -> Result<u64> {
        if let Self::Int(n) = self {
            Ok(n)
        } else {
            Err("expected unsigned integer".into())
        }
    }
}
struct Parser<'a>(&'a str);
impl<'a> Parser<'a> {
    fn eat(&mut self, c: char) -> bool {
        self.0 = self.0.trim_start_matches([' ', '\t', '\r', '\n']);
        if let Some(t) = self.0.strip_prefix(c) {
            self.0 = t;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, c: char) -> Result<()> {
        if !self.eat(c) {
            return Err(format!("expected {c}").into());
        }
        Ok(())
    }
    fn string(&mut self, proof: bool) -> Result<&'a str> {
        self.expect('"')?;
        let mut bytes = self.0.bytes().enumerate();
        while let Some((i, c)) = bytes.next() {
            match c {
                b'"' => {
                    let s = &self.0[..i];
                    if !proof && s.is_empty() {
                        return Err("empty string".into());
                    }
                    self.0 = &self.0[i + 1..];
                    return Ok(s);
                }
                b'\\' if proof => match bytes.next().map(|(_, c)| c) {
                    Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => (),
                    Some(b'u')
                        if (0..4)
                            .all(|_| bytes.next().is_some_and(|(_, c)| c.is_ascii_hexdigit())) => {}
                    _ => return Err("invalid JSON escape".into()),
                },
                0..=31 => return Err("invalid control character".into()),
                b'\\' | 127.. if !proof => return Err("expected unescaped ASCII string".into()),
                _ => (),
            }
        }
        Err("unterminated string".into())
    }
    fn digits(&mut self) -> Result<&'a str> {
        let n = self.0.bytes().take_while(u8::is_ascii_digit).count();
        if n == 0 {
            return Err("expected digits".into());
        }
        let (s, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(s)
    }
    fn value(&mut self, depth: u8, proof: bool) -> Result<Json<'a>> {
        if depth > 64 || (!proof && depth > 5) {
            return Err("nested plan".into());
        }
        if self.eat('{') {
            let mut map = Object::new();
            if !self.eat('}') {
                loop {
                    let k = self.string(proof)?;
                    self.expect(':')?;
                    let v = self.value(depth + 1, proof || k == "tv_proof")?;
                    if map.insert(k, v).is_some() {
                        return Err("duplicate key".into());
                    }
                    if self.eat('}') {
                        break;
                    }
                    self.expect(',')?;
                }
            }
            Ok(Json::Object(map))
        } else if self.eat('[') {
            let mut list = vec![];
            if !self.eat(']') {
                loop {
                    list.push(self.value(depth + 1, proof)?);
                    if self.eat(']') {
                        break;
                    }
                    self.expect(',')?;
                }
            }
            Ok(Json::Array(list))
        } else if self.0.starts_with('"') {
            Ok(Json::Str(self.string(proof)?))
        } else {
            if proof {
                for literal in ["true", "false", "null"] {
                    if let Some(rest) = self.0.strip_prefix(literal) {
                        self.0 = rest;
                        return Ok(Json::Other);
                    }
                }
                self.0 = self.0.strip_prefix('-').unwrap_or(self.0);
            }
            let s = self.digits()?;
            if s.len() > 1 && s.starts_with('0') {
                return Err("invalid number".into());
            }
            if !proof {
                return Ok(Json::Int(s.parse()?));
            }
            if let Some(rest) = self.0.strip_prefix('.') {
                self.0 = rest;
                self.digits()?;
            }
            if let Some(rest) = self.0.strip_prefix(['e', 'E']) {
                self.0 = rest.strip_prefix(['-', '+']).unwrap_or(rest);
                self.digits()?;
            }
            Ok(Json::Other)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Operand<'a> {
    Local(&'a str),
    Null,
    Int { width: u32, bits: u64 },
    Float { width: u32, bits: u64 },
}

pub enum Argument<'a> {
    Value(Operand<'a>),
    Bytes(Vec<u8>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Binding<'a> {
    Value(Operand<'a>),
    Result,
    ResultPtr,
    EndPtr,
    Found,
    NotFound,
}

pub type Bindings<'a> = BTreeMap<&'a str, Binding<'a>>;

pub struct Pair<'a> {
    pub a_ptr: &'a str,
    pub b_ptr: &'a str,
    pub len: &'a str,
    pub elem_bytes: u64,
}

pub struct Site<'a> {
    pub legacy: bool,
    pub requires_fma: bool,
    pub function: &'a str,
    pub preheader: &'a str,
    pub header: &'a str,
    pub exit: &'a str,
    pub args: Vec<Argument<'a>>,
    pub incoming: Bindings<'a>,
    pub early: Option<(&'a str, Bindings<'a>)>,
    pub base_ptr: Option<&'a str>,
    pub post_add: Option<Operand<'a>>,
    pub disjoint_pairs: Vec<Pair<'a>>,
    pub threshold: u64,
    pub stride: u64,
    pub symbol: String,
    pub inputs: Vec<&'static str>,
    pub output: &'static str,
    pub length: usize,
}

impl Site<'_> {
    pub fn uses(&self, binding: Binding) -> bool {
        self.incoming
            .values()
            .chain(self.early.iter().flat_map(|(_, map)| map.values()))
            .any(|&src| src == binding)
    }
}

fn take<'a>(obj: &mut Object<'a>, k: &str) -> Result<Json<'a>> {
    obj.remove(k).ok_or_else(|| format!("missing {k}").into())
}

fn ssa(v: &str) -> Result<&str> {
    if !v.starts_with('%') || v.len() == 1 || v.contains(' ') {
        return Err(format!("expected SSA name, got {v}").into());
    }
    Ok(v)
}

pub fn int_width(ty: &str) -> Option<u32> {
    match ty {
        "usize" | "u64" => Some(64),
        "u32" => Some(32),
        "u8" => Some(8),
        _ => ty
            .strip_prefix('i')
            .and_then(|bits| bits.parse::<u32>().ok())
            .filter(|&bits| (1..=64).contains(&bits)),
    }
}

fn operand(key: &str, legacy: bool) -> Result<Operand<'_>> {
    let Some(literal) = key.strip_prefix("const:") else {
        return Ok(Operand::Local(ssa(key)?));
    };
    if !legacy && literal == "ptr:null" {
        return Ok(Operand::Null);
    }
    let (ty, digits) = literal.split_once(':').ok_or("invalid constant")?;
    if !legacy && matches!(ty, "f32" | "f64") {
        let bits = digits.parse::<u64>()?;
        if !digits.bytes().all(|c| c.is_ascii_digit()) || (ty == "f32" && bits > u32::MAX as u64) {
            return Err("invalid floating-point bits".into());
        }
        return Ok(Operand::Float {
            width: if ty == "f32" { 32 } else { 64 },
            bits,
        });
    }
    let width = int_width(ty).ok_or("expected integer constant")?;
    if (legacy && matches!(width, 1 | 16)) || (width == 1 && !matches!(digits, "0" | "1")) {
        return Err(format!("invalid {ty} constant").into());
    }
    // Signless iN accepts either a signed literal or the full unsigned bit pattern.
    let mask = u64::MAX >> (64 - width);
    let bits = if !legacy && ty.starts_with('i') && digits.starts_with('-') {
        let n = digits.parse::<i64>()?;
        if n < i64::MIN >> (64 - width) {
            return Err(format!("invalid {ty} constant").into());
        }
        n as u64 & mask
    } else {
        let n = digits.parse::<u64>()?;
        if !digits.bytes().all(|c| c.is_ascii_digit()) || n > mask {
            return Err(format!("invalid {ty} constant").into());
        }
        n
    };
    Ok(Operand::Int { width, bits })
}

fn argument<'a>(key: &'a str, ty: &str, legacy: bool) -> Result<Argument<'a>> {
    let Some(hex) = key.strip_prefix("const_bytes:") else {
        return Ok(Argument::Value(operand(key, legacy)?));
    };
    // Check the pointee and mutability before LLVM erases them to opaque ptr.
    if legacy || !matches!(ty, "*const u8" | "ptr") {
        return Err("byte table requires a const byte pointer argument in v2".into());
    }
    if hex.is_empty()
        || hex.len() > 2 * 512
        || !hex.len().is_multiple_of(2)
        || !hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err("expected 1..=512 hex-encoded bytes".into());
    }
    let bytes = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16))
        .collect::<std::result::Result<_, _>>()?;
    Ok(Argument::Bytes(bytes))
}

fn bindings<'a>(obj: &mut Object<'a>, key: &str, legacy: bool) -> Result<Bindings<'a>> {
    let mut result = Bindings::new();
    if let Some(values) = obj.remove(key) {
        for (dest, src) in values.object()? {
            let binding = match (key, src.string()?) {
                (_, "$result") => Binding::Result,
                ("incoming" | "early_incoming", "$result_ptr") => Binding::ResultPtr,
                ("normal_incoming", "$end_ptr") => Binding::EndPtr,
                (_, "$found") if !legacy => Binding::Found,
                (_, "$not_found") if !legacy => Binding::NotFound,
                (_, src) => Binding::Value(operand(src, legacy)?),
            };
            result.insert(ssa(dest)?, binding);
        }
    }
    Ok(result)
}

fn pair(value: Json<'_>) -> Result<Pair<'_>> {
    let mut obj = value.object()?;
    let pair = Pair {
        a_ptr: ssa(take(&mut obj, "a_ptr")?.string()?)?,
        b_ptr: ssa(take(&mut obj, "b_ptr")?.string()?)?,
        len: ssa(take(&mut obj, "len")?.string()?)?,
        elem_bytes: take(&mut obj, "elem_bytes")?.number()?,
    };
    if pair.elem_bytes == 0 || !obj.is_empty() {
        return Err("invalid disjoint pair".into());
    }
    Ok(pair)
}

fn site(mut obj: Object<'_>, legacy: bool) -> Result<Site<'_>> {
    let cert = take(&mut obj, "cert")?.string()?;
    let mut row = include_str!("../../../certs/pare_certs.tsv")
        .lines()
        .map(|line| line.split('\t'))
        .find(|c| c.clone().next() == Some(cert))
        .ok_or("unknown cert")?;
    let symbol = format!("__pare_{}", row.nth(2).unwrap().trim_start_matches("pare_"));
    let sig = row.next().unwrap();
    let (params, output) = sig.split_once(" -> ").unwrap_or((sig, "()"));
    let (names, inputs): (Vec<_>, Vec<_>) = params
        .split(", ")
        .map(|s| s.split_once(": ").unwrap())
        .unzip();
    let length = names
        .iter()
        .position(|s| matches!(*s, "len" | "dst_len" | "n"))
        .ok_or("no length")?;
    let stride = obj
        .remove("chunks")
        .map(Json::number)
        .transpose()?
        .unwrap_or(1);
    if stride == 0
        || legacy
            && stride != 1
            && (!(2..=4).contains(&stride) || cert != format!("scan:prefix_add_u8_s{stride}"))
    {
        return Err("invalid chunks stride".into());
    }
    let threshold = take(&mut obj, "threshold")?.number()?;
    if threshold == 0 || legacy && threshold > i64::MAX as u64 {
        return Err("invalid threshold".into());
    }
    let args = take(&mut obj, "args")?.array()?;
    if inputs.len() != args.len() {
        return Err("wrong number of arguments".into());
    }
    let args = args
        .into_iter()
        .zip(&inputs)
        .map(|(v, ty)| argument(v.string()?, ty, legacy))
        .collect::<Result<_>>()?;
    let base_ptr = obj
        .remove("base_ptr")
        .map(|v| ssa(v.string()?))
        .transpose()?;
    let post_add = obj
        .remove("post_add")
        .map(|v| {
            let key = v.string()?;
            if !legacy && matches!(output, "f32" | "f64") {
                operand(key, false)
            } else {
                ssa(key).map(Operand::Local)
            }
        })
        .transpose()?;
    let disjoint_pairs = obj
        .remove("disjoint_pairs")
        .map(Json::array)
        .transpose()?
        .unwrap_or_default()
        .into_iter()
        .map(pair)
        .collect::<Result<_>>()?;
    let mode = obj
        .remove("exit_mode")
        .map(Json::string)
        .transpose()?
        .unwrap_or("single");
    let (incoming, early) = match mode {
        "single" => {
            let mut incoming = bindings(&mut obj, "incoming", legacy)?;
            if let Some(res) = obj.remove("result") {
                if incoming
                    .insert(ssa(res.string()?)?, Binding::Result)
                    .is_some()
                {
                    return Err("duplicate incoming".into());
                }
            }
            (incoming, None)
        }
        "split_ult_len" => {
            let exit = take(&mut obj, "early_exit")?.string()?;
            (
                bindings(&mut obj, "normal_incoming", legacy)?,
                Some((exit, bindings(&mut obj, "early_incoming", legacy)?)),
            )
        }
        _ => return Err("unknown exit mode".into()),
    };
    if let Some(meta) = obj.remove("tv_proof") {
        let mut proof = meta.object()?;
        if cert.starts_with("fp:") {
            let reduction = matches!(output, "f32" | "f64");
            match take(&mut proof, "fp_policy")?.string()? {
                "opt_in" if std::env::var("PARE_FP_REASSOC").as_deref() == Ok("1") => (),
                "ir_reassoc" if reduction => (),
                "exact" if !reduction => (),
                _ => return Err("fp_reassoc_disabled or invalid FP policy".into()),
            }
        }
    }
    let s = Site {
        legacy,
        requires_fma: cert.starts_with("fp:fma_") || cert.starts_with("fp:dot_"),
        function: take(&mut obj, "function")?.string()?,
        preheader: take(&mut obj, "preheader")?.string()?,
        header: take(&mut obj, "header")?.string()?,
        exit: take(&mut obj, "exit")?.string()?,
        symbol,
        inputs,
        output,
        length,
        args,
        incoming,
        early,
        base_ptr,
        post_add,
        disjoint_pairs,
        threshold,
        stride,
    };
    if !obj.is_empty() {
        return Err("unknown site field".into());
    }
    let result_ptr = s.uses(Binding::ResultPtr);
    if (result_ptr || s.uses(Binding::EndPtr)) && base_ptr.is_none() {
        return Err("pointer result needs base_ptr".into());
    }
    if (s.early.is_some() || s.uses(Binding::Found) || s.uses(Binding::NotFound))
        && (int_width(output) != Some(64) || int_width(s.inputs[length]) != Some(64))
    {
        return Err("search comparison requires i64 result and length".into());
    }
    let result = s.uses(Binding::Result);
    if output == "()" && (result || result_ptr) {
        return Err("wrong result binding".into());
    }
    if post_add.is_some() && !(result || (!legacy && result_ptr)) {
        return Err("post_add needs a result binding".into());
    }
    Ok(s)
}

pub fn read<'a>(source: &'a str, ir: &[u8]) -> Result<Vec<Site<'a>>> {
    let mut p = Parser(source);
    let mut root = p.value(0, false)?.object()?;
    let schema = take(&mut root, "schema")?.string()?;
    root.remove("tv_proof").map(Json::object).transpose()?;
    if !p.0.trim().is_empty()
        || !matches!(schema, "pare.llvm.v1" | "pare.llvm.v2")
        || take(&mut root, "input_sha256")?.string()? != sha256_hex(ir)
    {
        return Err("stale or malformed plan".into());
    }
    let sites = take(&mut root, "sites")?.array()?;
    if !root.is_empty() || sites.is_empty() {
        return Err("invalid or empty plan".into());
    }
    sites
        .into_iter()
        .map(|v| site(v.object()?, schema == "pare.llvm.v1"))
        .collect()
}
