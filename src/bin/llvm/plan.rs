//! Strict JSON subset for machine-written plans. Reject escapes, duplicates,
//! unknown fields, stale modules and unrecognized certificate ABIs.
use super::{sha256::sha256_hex, Result};
use std::collections::BTreeMap;

type Object<'a> = BTreeMap<&'a str, Json<'a>>;
enum Json<'a> {
    Str(&'a str),
    Int(u64),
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
    fn string(&mut self) -> Result<&'a str> {
        self.expect('"')?;
        let (s, tail) = self.0.split_once('"').ok_or("unterminated string")?;
        if s.is_empty() || s.bytes().any(|c| c == b'\\' || !(32..127).contains(&c)) {
            return Err("expected unescaped ASCII string".into());
        }
        self.0 = tail;
        Ok(s)
    }
    fn value(&mut self, depth: u8) -> Result<Json<'a>> {
        if depth > 5 {
            return Err("nested plan".into());
        }
        if self.eat('{') {
            let mut map = Object::new();
            if !self.eat('}') {
                loop {
                    let k = self.string()?;
                    self.expect(':')?;
                    if map.insert(k, self.value(depth + 1)?).is_some() {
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
                    list.push(self.value(depth + 1)?);
                    if self.eat(']') {
                        break;
                    }
                    self.expect(',')?;
                }
            }
            Ok(Json::Array(list))
        } else if self.0.starts_with('"') {
            Ok(Json::Str(self.string()?))
        } else {
            let n = self.0.bytes().take_while(u8::is_ascii_digit).count();
            let (s, tail) = self.0.split_at(n);
            if n > 1 && s.starts_with('0') {
                return Err("invalid number".into());
            }
            self.0 = tail;
            Ok(Json::Int(s.parse()?))
        }
    }
}

pub struct Site<'a> {
    pub function: &'a str,
    pub preheader: &'a str,
    pub header: &'a str,
    pub exit: &'a str,
    pub args: Vec<&'a str>,
    pub incoming: BTreeMap<&'a str, &'a str>,
    pub threshold: u64,
    pub stride: u64,
    pub symbol: String,
    pub inputs: Vec<&'static str>,
    pub output: &'static str,
    pub length: usize,
}
fn take<'a>(obj: &mut Object<'a>, k: &str) -> Result<Json<'a>> {
    obj.remove(k).ok_or_else(|| format!("missing {k}").into())
}

fn site(mut obj: Object<'_>) -> Result<Site<'_>> {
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
    if stride != 1
        && (!(2..=4).contains(&stride) || cert != format!("scan:prefix_add_u8_s{stride}"))
    {
        return Err("invalid chunks stride".into());
    }
    let threshold = take(&mut obj, "threshold")?.number()?;
    if !(1..=i64::MAX as u64).contains(&threshold) {
        return Err("invalid threshold".into());
    }
    let args = take(&mut obj, "args")?
        .array()?
        .into_iter()
        .map(Json::string)
        .collect::<Result<Vec<_>>>()?;
    if inputs.len() != args.len() {
        return Err("wrong number of arguments".into());
    }
    let mut incoming = BTreeMap::new();
    if let Some(res) = obj.remove("result") {
        incoming.insert(res.string()?, "$result");
    }
    if let Some(extra) = obj.remove("incoming") {
        for (phi, val) in extra.object()? {
            if incoming.insert(phi, val.string()?).is_some() {
                return Err("duplicate incoming".into());
            }
        }
    }
    if (output != "()") != incoming.values().any(|s| *s == "$result") {
        return Err("wrong result binding".into());
    }
    let s = Site {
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
        threshold,
        stride,
    };
    if !obj.is_empty() {
        return Err("unknown site field".into());
    }
    Ok(s)
}

pub fn read<'a>(source: &'a str, ir: &[u8]) -> Result<Vec<Site<'a>>> {
    let mut p = Parser(source);
    let mut root = p.value(0)?.object()?;
    if !p.0.trim().is_empty()
        || take(&mut root, "schema")?.string()? != "pare.llvm.v1"
        || take(&mut root, "input_sha256")?.string()? != sha256_hex(ir)
    {
        return Err("stale or malformed plan".into());
    }
    let sites = take(&mut root, "sites")?.array()?;
    if !root.is_empty() || sites.is_empty() {
        return Err("invalid or empty plan".into());
    }
    sites.into_iter().map(|v| site(v.object()?)).collect()
}
