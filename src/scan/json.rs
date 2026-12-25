//! A JSON reader that writes one flat list of entries per document and copies nothing, and the canonical
//! form `json.dumps(x, sort_keys=True)` that census.py hashes.
use super::wide::U256;
use std::borrow::Cow;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tag {
    Null,
    True,
    False,
    Number,
    Text,    // as it stands between the quotes, all ASCII without a backslash
    Escaped, // anything else in quotes
    Array,
    Object, // entries alternate: key, value
}

/// `at..end` is the text of a scalar. `next` is the entry after this value and everything in it.
#[derive(Clone, Copy, Debug)]
struct Entry {
    tag: Tag,
    at: u32,
    end: u32,
    next: u32,
}

/// The entries of one document. Reused from line to line.
#[derive(Default)]
pub struct Tape(Vec<Entry>);

#[derive(Debug, PartialEq, Eq)]
pub struct Bad(pub &'static str, pub usize);

impl std::fmt::Display for Bad {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "JSON: {} at byte {}", self.0, self.1)
    }
}

const DEEPEST: u32 = 200;

struct Reader<'a> {
    s: &'a [u8],
    at: usize,
    out: &'a mut Vec<Entry>,
}

impl Reader<'_> {
    fn bad<T>(&self, why: &'static str) -> Result<T, Bad> {
        Err(Bad(why, self.at))
    }

    fn skip_space(&mut self) -> u8 {
        while let Some(&c) = self.s.get(self.at) {
            if !matches!(c, b' ' | b'\t' | b'\n' | b'\r') {
                return c;
            }
            self.at += 1;
        }
        0
    }

    fn push(&mut self, tag: Tag, at: usize, end: usize) {
        let next = self.out.len() as u32 + 1;
        self.out.push(Entry {
            tag,
            at: at as u32,
            end: end as u32,
            next,
        });
    }

    fn word(&mut self, word: &[u8], tag: Tag) -> Result<(), Bad> {
        if !self.s[self.at..].starts_with(word) {
            return self.bad("unknown word");
        }
        self.push(tag, self.at, self.at + word.len());
        self.at += word.len();
        Ok(())
    }

    fn digits(&mut self) -> Result<(), Bad> {
        let from = self.at;
        while self.s.get(self.at).is_some_and(u8::is_ascii_digit) {
            self.at += 1;
        }
        if self.at == from {
            self.bad("digit expected")
        } else {
            Ok(())
        }
    }

    fn number(&mut self) -> Result<(), Bad> {
        let from = self.at;
        self.at += (self.s[self.at] == b'-') as usize;
        let first = self.at;
        self.digits()?;
        if self.s[first] == b'0' && self.at > first + 1 {
            return self.bad("leading zero");
        }
        if self.s.get(self.at) == Some(&b'.') {
            self.at += 1;
            self.digits()?;
        }
        if matches!(self.s.get(self.at), Some(b'e' | b'E')) {
            self.at += 1;
            self.at += matches!(self.s.get(self.at), Some(b'+' | b'-')) as usize;
            self.digits()?;
        }
        self.push(Tag::Number, from, self.at);
        Ok(())
    }

    fn text(&mut self) -> Result<(), Bad> {
        self.at += 1;
        let (from, mut plain) = (self.at, true);
        loop {
            match self.s.get(self.at) {
                None => return self.bad("text without an end"),
                Some(b'"') => break,
                Some(b'\\') => {
                    plain = false;
                    self.at += 2;
                }
                Some(&c) if c < 0x20 => return self.bad("control character"),
                Some(&c) => {
                    plain &= c < 0x7f;
                    self.at += 1;
                }
            }
        }
        self.push(if plain { Tag::Text } else { Tag::Escaped }, from, self.at);
        self.at += 1;
        if !plain {
            unescape(&self.s[from..self.at - 1]).map_err(|why| Bad(why, from))?;
        }
        Ok(())
    }

    fn value(&mut self, depth: u32) -> Result<(), Bad> {
        match self.skip_space() {
            b'"' => self.text(),
            b'-' | b'0'..=b'9' => self.number(),
            open @ (b'{' | b'[') => {
                if depth == DEEPEST {
                    return self.bad("nested too deeply");
                }
                let (object, me) = (open == b'{', self.out.len());
                self.push(
                    if object { Tag::Object } else { Tag::Array },
                    self.at,
                    self.at,
                );
                self.at += 1;
                let close = open + 2; // in ASCII, for both kinds
                if self.skip_space() == close {
                    self.at += 1;
                } else {
                    loop {
                        if object {
                            if self.skip_space() != b'"' {
                                return self.bad("key expected");
                            }
                            self.text()?;
                            if self.skip_space() != b':' {
                                return self.bad("colon expected");
                            }
                            self.at += 1;
                        }
                        self.value(depth + 1)?;
                        let c = self.skip_space();
                        self.at += 1;
                        if c == close {
                            break;
                        }
                        if c != b',' {
                            self.at -= 1;
                            return self.bad("comma or end expected");
                        }
                    }
                }
                self.out[me].next = self.out.len() as u32;
                Ok(())
            }
            b't' => self.word(b"true", Tag::True),
            b'f' => self.word(b"false", Tag::False),
            b'n' => self.word(b"null", Tag::Null),
            _ => self.bad("value expected"),
        }
    }
}

fn unescape(s: &[u8]) -> Result<String, &'static str> {
    let s = std::str::from_utf8(s).map_err(|_| "not UTF-8")?;
    let (mut out, mut rest) = (String::with_capacity(s.len()), s);
    let hex = |s: &str| {
        let h = s
            .get(..4)
            .filter(|h| h.bytes().all(|c| c.is_ascii_hexdigit()))
            .ok_or("four hex digits expected")?;
        u32::from_str_radix(h, 16).map_err(|_| "four hex digits expected")
    };
    while let Some(i) = rest.find('\\') {
        out.push_str(&rest[..i]);
        let c = *rest
            .as_bytes()
            .get(i + 1)
            .ok_or("escape without a character")?;
        rest = rest.get(i + 2..).ok_or("unknown escape")?;
        out.push(match c {
            b'"' | b'\\' | b'/' => c as char,
            b'n' => '\n',
            b't' => '\t',
            b'r' => '\r',
            b'b' => '\x08',
            b'f' => '\x0c',
            b'u' => {
                let mut v = hex(rest)?;
                rest = &rest[4..];
                if (0xd800..0xdc00).contains(&v) {
                    let low = hex(rest.strip_prefix("\\u").ok_or("half a surrogate pair")?)?;
                    if !(0xdc00..=0xdfff).contains(&low) {
                        return Err("half a surrogate pair");
                    }
                    rest = &rest[6..];
                    v = 0x10000 + ((v - 0xd800) << 10) + (low - 0xdc00);
                }
                char::from_u32(v).ok_or("half a surrogate pair")?
            }
            _ => return Err("unknown escape"),
        });
    }
    out.push_str(rest);
    Ok(out)
}

/// One value of a parsed document.
#[derive(Clone, Copy)]
pub struct Value<'a> {
    s: &'a [u8],
    tape: &'a [Entry],
    i: usize,
}

pub fn parse<'a>(s: &'a [u8], tape: &'a mut Tape) -> Result<Value<'a>, Bad> {
    if s.len() >= u32::MAX as usize {
        return Err(Bad("too long", 0));
    }
    tape.0.clear();
    let mut r = Reader {
        s,
        at: 0,
        out: &mut tape.0,
    };
    r.value(0)?;
    r.skip_space();
    if r.at != s.len() {
        return r.bad("something after the end");
    }
    Ok(Value {
        s,
        tape: &tape.0,
        i: 0,
    })
}

impl<'a> Value<'a> {
    fn entry(&self) -> Entry {
        self.tape[self.i]
    }

    pub fn raw(&self) -> &'a [u8] {
        let e = self.entry();
        &self.s[e.at as usize..e.end as usize]
    }

    fn inside(self) -> impl Iterator<Item = Value<'a>> {
        let (e, mut i) = (self.entry(), self.i + 1);
        let end = if matches!(e.tag, Tag::Array | Tag::Object) {
            e.next as usize
        } else {
            i
        };
        std::iter::from_fn(move || {
            (i < end).then(|| {
                let v = Value { i, ..self };
                i = self.tape[i].next as usize;
                v
            })
        })
    }

    pub fn is_object(self) -> bool {
        self.entry().tag == Tag::Object
    }

    pub fn array(self) -> Result<impl Iterator<Item = Value<'a>>, &'static str> {
        if self.entry().tag != Tag::Array {
            return Err("expected an array");
        }
        Ok(self.inside())
    }

    /// The members of an array. Nothing for any other value.
    pub fn items(self) -> impl Iterator<Item = Value<'a>> {
        let array = self.entry().tag == Tag::Array;
        self.inside().take_while(move |_| array)
    }

    /// Keys and values of an object, in the order of the text.
    pub fn fields(self) -> impl Iterator<Item = (Value<'a>, Value<'a>)> {
        let object = self.entry().tag == Tag::Object;
        let mut it = self.inside().take_while(move |_| object);
        std::iter::from_fn(move || Some((it.next()?, it.next()?)))
    }

    /// The last field of this name: like Python, a later one replaces an earlier one.
    pub fn get(self, key: &str) -> Option<Value<'a>> {
        self.fields()
            .filter(|(k, _)| k.is(key))
            .last()
            .map(|(_, v)| v)
    }

    pub fn is(self, text: &str) -> bool {
        match self.entry().tag {
            Tag::Text => self.raw() == text.as_bytes(),
            Tag::Escaped => self.text().is_some_and(|t| t == text),
            _ => false,
        }
    }

    pub fn is_null(self) -> bool {
        self.entry().tag == Tag::Null
    }

    pub fn truth(self) -> Option<bool> {
        match self.entry().tag {
            Tag::True => Some(true),
            Tag::False => Some(false),
            _ => None,
        }
    }

    pub fn text(self) -> Option<Cow<'a, str>> {
        match self.entry().tag {
            Tag::Text => std::str::from_utf8(self.raw()).ok().map(Cow::Borrowed),
            Tag::Escaped => unescape(self.raw()).ok().map(Cow::Owned),
            _ => None,
        }
    }

    pub fn int(self) -> Option<i64> {
        if self.entry().tag != Tag::Number {
            return None;
        }
        std::str::from_utf8(self.raw()).ok()?.parse().ok()
    }

    pub fn index(self) -> Option<u32> {
        u32::try_from(self.int()?).ok()
    }

    /// An integer of any size, written as a number or as text.
    pub fn wide(self) -> Option<U256> {
        match self.entry().tag {
            Tag::Number | Tag::Text => U256::parse(self.raw()),
            Tag::Escaped => U256::parse(self.text()?.as_bytes()),
            _ => None,
        }
    }

    /// Appends what Python's `json.dumps(self, sort_keys=True)` returns, without the fields named `skip`
    /// at the top.
    pub fn canonical(self, out: &mut Vec<u8>, skip: &str) {
        let e = self.entry();
        match e.tag {
            Tag::Null | Tag::True | Tag::False => out.extend_from_slice(self.raw()),
            Tag::Number => canonical_number(self.raw(), out),
            Tag::Text => {
                out.push(b'"');
                out.extend_from_slice(self.raw());
                out.push(b'"');
            }
            Tag::Escaped => canonical_text(&unescape(self.raw()).unwrap_or_default(), out),
            Tag::Array => {
                out.push(b'[');
                for (n, v) in self.items().enumerate() {
                    if n > 0 {
                        out.extend_from_slice(b", ");
                    }
                    v.canonical(out, "");
                }
                out.push(b']');
            }
            Tag::Object => {
                // Nearly every object has a handful of keys: no allocation for those.
                let mut few = [(&b""[..], 0usize); 40];
                let mut many = Vec::new();
                let (mut n, mut odd) = (0, false);
                for (k, v) in self.fields() {
                    odd |= k.entry().tag == Tag::Escaped;
                    if n < few.len() {
                        few[n] = (k.raw(), v.i);
                    } else {
                        if n == few.len() {
                            many.extend_from_slice(&few);
                        }
                        many.push((k.raw(), v.i));
                    }
                    n += 1;
                }
                if odd {
                    return self.canonical_odd(out, skip);
                }
                let keys = if many.is_empty() {
                    &mut few[..n]
                } else {
                    &mut many[..]
                };
                keys.sort_by(|a, b| a.0.cmp(b.0)); // stable, and of equal keys the last one counts
                out.push(b'{');
                let mut first = true;
                for (j, &(k, i)) in keys.iter().enumerate() {
                    if keys.get(j + 1).is_some_and(|x| x.0 == k)
                        || !skip.is_empty() && k == skip.as_bytes()
                    {
                        continue;
                    }
                    if !first {
                        out.extend_from_slice(b", ");
                    }
                    first = false;
                    out.push(b'"');
                    out.extend_from_slice(k);
                    out.extend_from_slice(b"\": ");
                    Value { i, ..self }.canonical(out, "");
                }
                out.push(b'}');
            }
        }
    }

    /// An object with a key that has to be decoded before it can be compared.
    fn canonical_odd(self, out: &mut Vec<u8>, skip: &str) {
        let mut keys = std::collections::BTreeMap::new();
        for (k, v) in self.fields() {
            keys.insert(k.text().unwrap_or_default(), v);
        }
        out.push(b'{');
        for (n, (k, v)) in keys
            .iter()
            .filter(|(k, _)| skip.is_empty() || k.as_ref() != skip)
            .enumerate()
        {
            if n > 0 {
                out.extend_from_slice(b", ");
            }
            canonical_text(k, out);
            out.extend_from_slice(b": ");
            v.canonical(out, "");
        }
        out.push(b'}');
    }
}

fn canonical_number(s: &[u8], out: &mut Vec<u8>) {
    if s == b"-0" {
        out.push(b'0');
    } else if s.iter().all(|c| c.is_ascii_digit() || *c == b'-') {
        out.extend_from_slice(s);
    } else {
        let v: f64 = std::str::from_utf8(s)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        out.extend_from_slice(python_float(v).as_bytes());
    }
}

/// `repr(v)`: the shortest digits that give v back, in positional notation from 1e-4 up to 1e16.
fn python_float(v: f64) -> String {
    if v.is_infinite() {
        return if v > 0.0 {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    let text = format!("{v:e}");
    let (digits, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let e: i32 = exponent.parse().unwrap_or(0);
    if v == 0.0 || (-4..16).contains(&e) {
        let s = format!("{v}");
        return if s.contains('.') { s } else { s + ".0" };
    }
    format!("{digits}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

/// A JSON string with everything beyond ASCII escaped.
pub fn canonical_text(s: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    for c in s.chars() {
        match c {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            '\x08' => out.extend_from_slice(b"\\b"),
            '\x0c' => out.extend_from_slice(b"\\f"),
            ' '..='~' => out.push(c as u8),
            _ => {
                for u in c.encode_utf16(&mut [0; 2]) {
                    out.extend_from_slice(format!("\\u{u:04x}").as_bytes());
                }
            }
        }
    }
    out.push(b'"');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canon(s: &str, skip: &str) -> Result<String, Bad> {
        let (mut tape, mut out) = (Tape::default(), Vec::new());
        parse(s.as_bytes(), &mut tape)?.canonical(&mut out, skip);
        Ok(String::from_utf8(out).unwrap())
    }

    #[test]
    fn like_python() {
        // Right-hand sides are the output of json.dumps(json.loads(x), sort_keys=True).
        for (text, want) in [
            (
                r#" {"b":1,"a":[true,false,null],"B":{}} "#,
                r#"{"B": {}, "a": [true, false, null], "b": 1}"#,
            ),
            (r#"{"x":1,"x":[2]}"#, r#"{"x": [2]}"#),
            (
                r#"[-0,-12,340282366920938463463374607431768211456]"#,
                "[0, -12, 340282366920938463463374607431768211456]",
            ),
            (
                r#""a\/b\u00e9\n\"\ud83d\ude00 é""#,
                r#""a/b\u00e9\n\"\ud83d\ude00 \u00e9""#,
            ),
            (r#"{"\u0061":1,"a":2,"Z":3}"#, r#"{"Z": 3, "a": 2}"#),
            (
                "[1.0,1e16,1e15,0.0001,0.00001,1.5e300,-2.5E-7,0.1]",
                "[1.0, 1e+16, 1000000000000000.0, 0.0001, 1e-05, 1.5e+300, -2.5e-07, 0.1]",
            ),
            ("[]", "[]"),
        ] {
            assert_eq!(canon(text, "").as_deref(), Ok(want), "{text}");
        }
        assert_eq!(
            canon(r#"{"m":{"m":1},"a":{"m":2}}"#, "m").unwrap(),
            r#"{"a": {"m": 2}}"#
        );
        let many: String = (0..60).rev().map(|i| format!("\"k{i:02}\":{i},")).collect();
        let sorted: Vec<String> = (0..60).map(|i| format!("\"k{i:02}\": {i}")).collect();
        assert_eq!(
            canon(&format!("{{{}}}", many.trim_end_matches(',')), "").unwrap(),
            format!("{{{}}}", sorted.join(", "))
        );
    }

    #[test]
    fn unicode_and_integer_boundaries() {
        for bad in [
            r#""\ud800\u0000""#,
            r#""\ud800\ud800""#,
            r#""\ud800\ue000""#,
            r#""\udfff""#,
        ] {
            assert!(canon(bad, "").is_err());
        }
        assert_eq!(canon("\"\x7f\"", "").unwrap(), r#""\u007f""#);
        assert_eq!(canon(r#""\udbff\udfff""#, "").unwrap(), r#""\udbff\udfff""#);
        let mut tape = Tape::default();
        assert_eq!(
            parse(b"-9223372036854775808", &mut tape).unwrap().int(),
            Some(i64::MIN)
        );
        assert_eq!(
            parse(br#""\u0031""#, &mut tape).unwrap().wide(),
            Some(U256::ONE)
        );
        let deepest = format!(
            "{}0{}",
            r#"{"x":"#.repeat(DEEPEST as usize),
            "}".repeat(DEEPEST as usize)
        );
        assert!(canon(&deepest, "").is_ok());
    }

    #[test]
    fn refuses() {
        for s in [
            "",
            "{",
            "[1,]",
            "{\"a\"}",
            "{\"a\":1,}",
            "01",
            "1.",
            "-",
            "\"abc",
            "\"\\x\"",
            "\"\\ud800\"",
            "\"\\u12\"",
            "tru",
            "[1] 2",
            "{1:2}",
            "\"a\nb\"",
            "\"\\",
            "nul",
            "+1",
            "\"\\\u{e9}\"",
        ] {
            assert!(canon(s, "").is_err(), "{s:?}");
        }
        assert!(canon(&"[".repeat(100_000), "").is_err());
    }

    #[test]
    fn access() {
        let mut tape = Tape::default();
        let v = parse(br#"{"n":-7,"t":"x","l":[1,[2,3],4],"o":{"k":true},"z":null,"big":"300","huge":99999999999999999999}"#, &mut tape).unwrap();
        assert_eq!(v.get("n").and_then(Value::int), Some(-7));
        assert_eq!(v.get("n").and_then(Value::index), None);
        assert!(v.get("t").unwrap().is("x") && v.get("z").unwrap().is_null());
        assert_eq!(
            v.get("l")
                .unwrap()
                .items()
                .map(|x| x.int())
                .collect::<Vec<_>>(),
            [Some(1), None, Some(4)]
        );
        assert_eq!(
            v.get("o").and_then(|o| o.get("k")).and_then(Value::truth),
            Some(true)
        );
        assert_eq!(v.get("big").and_then(Value::wide), Some(U256::from(300u64)));
        assert_eq!(v.get("huge").and_then(Value::int), None);
        assert_eq!(
            v.get("huge").and_then(Value::wide),
            U256::parse(b"99999999999999999999")
        );
        assert!(v.get("no").is_none() && v.get("t").unwrap().items().next().is_none());
    }
}
