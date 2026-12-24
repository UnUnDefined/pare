//! Text that Python reads slowly: SMT-LIB2 as evis_cache/canon_smt2.py writes it, SHA-256 and BLAKE2b of that, and a rough hash of each contract of a
//! JSONL file (pare_contract/monomorph_dedup.py, `rough`). Each has a twin in Python that says the same, byte for byte, and takes over if this library is not
//! there. `evis_fast_falsify_batch` is `evis_falsified` of lib.rs for many questions in one call.
//!
//! No crates. A wrong hash of a contract can cost time and nothing else: monomorph_dedup.py compares the regions themselves. A wrong canonical text could make
//! two questions one, so test_evis_wg0a_discovery_speed.py compares it with Python on every text it can find and on broken ones.
use super::{Arena, Batch, NO, Stop, answer, every, slice};

// -- hashes --------------------------------------------------------------------------------------

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_block(h: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for (x, b) in w.iter_mut().zip(block.chunks_exact(4)) {
        *x = u32::from_be_bytes(b.try_into().unwrap());
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ w[i - 15] >> 3;
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ w[i - 2] >> 10;
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut j] = *h;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let t1 = j.wrapping_add(s1).wrapping_add(e & f ^ !e & g).wrapping_add(K256[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let t2 = s0.wrapping_add(a & b ^ a & c ^ b & c);
        (j, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
    }
    for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, j]) {
        *x = x.wrapping_add(y);
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = [0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut blocks = data.chunks_exact(64);
    for b in &mut blocks {
        sha256_block(&mut h, b);
    }
    let rest = blocks.remainder();
    let mut last = [0u8; 128];
    last[..rest.len()].copy_from_slice(rest);
    last[rest.len()] = 0x80;
    let n = if rest.len() < 56 { 64 } else { 128 };
    last[n - 8..n].copy_from_slice(&(data.len() as u64 * 8).to_be_bytes());
    for b in last[..n].chunks_exact(64) {
        sha256_block(&mut h, b);
    }
    let mut out = [0; 32];
    for (o, x) in out.chunks_exact_mut(4).zip(h) {
        o.copy_from_slice(&x.to_be_bytes());
    }
    out
}

const IV: [u64; 8] = [0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1, 0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179];
const SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

fn blake2b_block(h: &mut [u64; 8], block: &[u8], count: u128, last: bool) {
    let mut m = [0u64; 16];
    for (x, b) in m.iter_mut().zip(block.chunks_exact(8)) {
        *x = u64::from_le_bytes(b.try_into().unwrap());
    }
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&IV);
    v[12] ^= count as u64;
    v[13] ^= (count >> 64) as u64;
    if last {
        v[14] = !v[14];
    }
    let mut g = |a: usize, b: usize, c: usize, d: usize, x: u64, y: u64| {
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
        v[d] = (v[d] ^ v[a]).rotate_right(32);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(24);
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
        v[d] = (v[d] ^ v[a]).rotate_right(16);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(63);
    };
    for r in 0..12 {
        let s = &SIGMA[r % 10];
        g(0, 4, 8, 12, m[s[0]], m[s[1]]);
        g(1, 5, 9, 13, m[s[2]], m[s[3]]);
        g(2, 6, 10, 14, m[s[4]], m[s[5]]);
        g(3, 7, 11, 15, m[s[6]], m[s[7]]);
        g(0, 5, 10, 15, m[s[8]], m[s[9]]);
        g(1, 6, 11, 12, m[s[10]], m[s[11]]);
        g(2, 7, 8, 13, m[s[12]], m[s[13]]);
        g(3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

/// With a digest of 32 bytes and no key.
pub fn blake2b(data: &[u8]) -> [u8; 32] {
    let mut h = IV;
    h[0] ^= 0x0101_0000 ^ 32;
    let full = data.len().saturating_sub(1) / 128; // the last block is never empty unless all is
    for i in 0..full {
        blake2b_block(&mut h, &data[128 * i..128 * i + 128], 128 * (i as u128 + 1), false);
    }
    let mut last = [0u8; 128];
    last[..data.len() - 128 * full].copy_from_slice(&data[128 * full..]);
    blake2b_block(&mut h, &last, data.len() as u128, true);
    let mut out = [0; 32];
    for (o, x) in out.chunks_exact_mut(8).zip(h) {
        o.copy_from_slice(&x.to_le_bytes());
    }
    out
}

// -- one way to write an SMT-LIB2 text -----------------------------------------------------------

/// `canonical_smt2` of canon_smt2.py, or None where that raises NotCanonical.
pub fn canonical(text: &[u8]) -> Option<Vec<u8>> {
    let odd = |c: &u8| *c < 0x20 && !matches!(*c, b'\t' | b'\n' | b'\r') || *c == 0x7f;
    if text.iter().any(odd) {
        return None;
    }
    let mut out = Vec::with_capacity(text.len());
    let (mut i, mut blank, mut before) = (0, false, 0u8); // `before`: the last character since the last quoted part, 0 for none
    while let Some(&c) = text.get(i) {
        match c {
            b' ' | b'\t' | b'\r' | b'\n' => {
                blank = true;
                i += 1;
            }
            b';' => {
                let end = text[i..].iter().position(|c| *c == b'\n').map_or(text.len(), |n| i + n);
                let comment = &text[i..end];
                if comment[..comment.len() - 1].contains(&b'\r') || !comment.is_ascii() {
                    return None;
                }
                blank = true;
                i = end;
            }
            _ => {
                if blank && !out.is_empty() && before != b'(' && c != b')' {
                    out.push(b' ');
                }
                blank = false;
                if c == b'"' || c == b'|' {
                    let end = i + 2 + text[i + 1..].iter().position(|x| *x == c)?;
                    out.extend_from_slice(&text[i..end]);
                    before = 0;
                    i = end;
                } else {
                    out.push(c);
                    before = c;
                    i += 1;
                }
            }
        }
    }
    Some(out)
}

/// The canonical text goes to `out` if that has room for `cap` bytes, its length to `len`, and its hashes to where they belong; a null pointer leaves one out.
/// 0: done, 1: this text has no canonical form, 2: not enough room. The result is never longer than the text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evis_canon_smt2_hash(src: *const u8, n: usize, out: *mut u8, cap: usize, len: &mut usize, sha: *mut u8, b2b: *mut u8) -> i32 {
    let Some(words) = canonical(unsafe { slice(src, n) }) else { return 1 };
    *len = words.len();
    if !out.is_null() {
        if words.len() > cap {
            return 2;
        }
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), out, words.len()) };
    }
    if !sha.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(sha256(&words).as_ptr(), sha, 32) };
    }
    if !b2b.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(blake2b(&words).as_ptr(), b2b, 32) };
    }
    0
}

// -- a rough hash of a contract ------------------------------------------------------------------

/// Reads JSON as the plugin writes it, front to back. Whatever is not as expected ends the reading of a line, and its hash is 0.
struct Json<'a> {
    s: &'a [u8],
    at: usize,
}

type Read<T> = Option<T>;

impl<'a> Json<'a> {
    fn peek(&mut self) -> Read<u8> {
        while matches!(self.s.get(self.at)?, b' ' | b'\t' | b'\r') {
            self.at += 1;
        }
        self.s.get(self.at).copied()
    }

    fn eat(&mut self, c: u8) -> bool {
        let yes = self.peek() == Some(c);
        self.at += yes as usize;
        yes
    }

    /// The raw bytes between two quotes.
    fn text(&mut self) -> Read<&'a [u8]> {
        if !self.eat(b'"') {
            return None;
        }
        let from = self.at;
        loop {
            self.at += self.s.get(self.at..)?.iter().position(|c| *c == b'"')? + 1;
            let end = self.at - 1;
            let slashes = self.s[from..end].iter().rev().take_while(|c| **c == b'\\').count();
            if slashes % 2 == 0 {
                return Some(&self.s[from..end]);
            }
        }
    }

    fn skip(&mut self) -> Read<()> {
        let mut deep = 0usize;
        loop {
            match self.peek()? {
                b'"' => {
                    self.text()?;
                }
                b'{' | b'[' => {
                    deep += 1;
                    self.at += 1;
                    continue;
                }
                b'}' | b']' => {
                    deep = deep.checked_sub(1)?;
                    self.at += 1;
                }
                b',' | b':' => {
                    self.at += 1;
                    continue;
                }
                _ => {
                    self.at += self.s[self.at..].iter().position(|c| matches!(c, b',' | b']' | b'}' | b':')).unwrap_or(self.s.len() - self.at);
                }
            }
            if deep == 0 {
                return Some(());
            }
        }
    }

    /// A number that is not negative, or None for anything else, which is skipped.
    fn number(&mut self) -> Read<Option<u64>> {
        if !self.peek()?.is_ascii_digit() {
            self.skip()?;
            return Some(None);
        }
        let mut n = 0u64;
        while let Some(c) = self.s.get(self.at).filter(|c| c.is_ascii_digit()) {
            n = n.wrapping_mul(10).wrapping_add((c - b'0') as u64);
            self.at += 1;
        }
        Some(Some(n))
    }

    /// Calls `f` with each key. It has to read the value.
    fn object(&mut self, mut f: impl FnMut(&mut Self, &'a [u8]) -> Read<()>) -> Read<()> {
        if !self.eat(b'{') {
            return self.skip();
        }
        if self.eat(b'}') {
            return Some(());
        }
        loop {
            let key = self.text()?;
            if !self.eat(b':') {
                return None;
            }
            f(self, key)?;
            if !self.eat(b',') {
                return self.eat(b'}').then_some(());
            }
        }
    }

    fn list(&mut self, mut f: impl FnMut(&mut Self) -> Read<()>) -> Read<()> {
        if !self.eat(b'[') {
            return self.skip();
        }
        if self.eat(b']') {
            return Some(());
        }
        loop {
            f(self)?;
            if !self.eat(b',') {
                return self.eat(b']').then_some(());
            }
        }
    }

    fn word(&mut self) -> Read<u64> {
        if self.peek()? == b'"' { self.text().map(fnv) } else { self.skip().map(|()| 0) }
    }
}

fn fnv(s: &[u8]) -> u64 {
    s.iter().fold(0xcbf2_9ce4_8422_2325, |h, c| (h ^ *c as u64).wrapping_mul(0x100_0000_01b3))
}

fn mix(h: u64, x: u64) -> u64 {
    let r = (h.rotate_left(23) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    r ^ r >> 32
}

const NOWHERE: u64 = u64::MAX;
const ROUNDS: usize = 3;
const COMMUTES: [&[u8]; 16] = [b"add", b"mul", b"and", b"or", b"xor", b"eq", b"ne", b"umin", b"umax", b"smin", b"smax", b"uadd_sat", b"sadd_sat", b"uadd_ov", b"sadd_ov", b"umul_ov"];

#[derive(Default)]
struct Rough {
    base: Vec<u64>,
    below: Vec<(u32, u32, bool)>, // where the operands of a node are in `args`, and whether their order counts
    args: Vec<u32>,
    more: Vec<(u64, u64)>, // node -> node, for values that come from elsewhere in the region
    acts: Vec<[u64; 5]>,
    exits: Vec<[u64; 2]>,
    nexts: Vec<u64>,
    old: Vec<u64>,
    new: Vec<u64>,
}

impl Rough {
    fn line(&mut self, s: &[u8]) -> Read<u64> {
        for v in [&mut self.base, &mut self.old, &mut self.new, &mut self.nexts] {
            v.clear();
        }
        self.below.clear();
        self.args.clear();
        self.more.clear();
        self.acts.clear();
        self.exits.clear();
        let (mut kind, mut back) = (0, NOWHERE);
        let mut j = Json { s, at: 0 };
        j.object(|j, key| match key {
            b"kind" => { kind = j.word()?; Some(()) }
            b"live_ins" => j.list(|j| {
                let (mut node, mut def) = (NOWHERE, NOWHERE);
                j.object(|j, key| match key {
                    b"node" => { node = j.number()?.unwrap_or(NOWHERE); Some(()) }
                    b"def" => { def = j.number()?.unwrap_or(NOWHERE); Some(()) }
                    _ => j.skip(),
                })?;
                self.more.push((node, def));
                Some(())
            }),
            b"effects" => j.list(|j| {
                let mut a = [0, NOWHERE, NOWHERE, NOWHERE, 0];
                j.object(|j, key| match key {
                    b"kind" => { a[0] = j.word()?; Some(()) }
                    b"guard" => { a[1] = j.number()?.unwrap_or(NOWHERE); Some(()) }
                    b"addr" => { a[2] = j.number()?.unwrap_or(NOWHERE); Some(()) }
                    b"value" => { a[3] = j.number()?.unwrap_or(NOWHERE); Some(()) }
                    b"bytes" => { a[4] = j.number()?.unwrap_or(0); Some(()) }
                    _ => j.skip(),
                })?;
                self.acts.push(a);
                Some(())
            }),
            b"exits" => j.list(|j| {
                let mut a = [0, NOWHERE];
                j.object(|j, key| match key {
                    b"target_kind" => { a[0] = j.word()?; Some(()) }
                    b"cond" => { a[1] = j.number()?.unwrap_or(NOWHERE); Some(()) }
                    _ => j.skip(),
                })?;
                self.exits.push(a);
                Some(())
            }),
            b"body" => j.object(|j, key| match key {
                b"backedge" => { back = j.number()?.unwrap_or(NOWHERE); Some(()) }
                b"phis" => j.list(|j| {
                    let mut a = [NOWHERE; 3];
                    j.object(|j, key| match key {
                        b"node" => { a[0] = j.number()?.unwrap_or(NOWHERE); Some(()) }
                        b"init" => { a[1] = j.number()?.unwrap_or(NOWHERE); Some(()) }
                        b"next" => { a[2] = j.number()?.unwrap_or(NOWHERE); Some(()) }
                        _ => j.skip(),
                    })?;
                    self.more.push((a[0], a[1]));
                    self.more.push((a[0], a[2]));
                    self.nexts.push(a[2]);
                    Some(())
                }),
                b"nodes" => j.list(|j| {
                    let (mut op, mut w, mut v, mut pred, from) = (&b""[..], 0, 0, 0, self.args.len() as u32);
                    j.object(|j, key| match key {
                        b"op" => { op = j.text()?; Some(()) }
                        b"w" => { w = j.number()?.unwrap_or(0); Some(()) }
                        b"v" => { v = j.word()?; Some(()) }
                        b"pred" => { pred = j.word()?; Some(()) }
                        b"a" => j.list(|j| { self.args.push(j.number()??.try_into().ok()?); Some(()) }),
                        _ => j.skip(),
                    })?;
                    self.base.push([fnv(op), w, v, pred].into_iter().fold(1, mix));
                    self.below.push((from, self.args.len() as u32, COMMUTES.contains(&op)));
                    Some(())
                }),
                _ => j.skip(),
            }),
            _ => j.skip(),
        })?;
        if kind == 0 {
            return Some(0);
        }
        self.old.extend_from_slice(&self.base);
        let mut own = vec![];
        for _ in 0..ROUNDS {
            self.new.clear();
            for (b, (from, to, any_order)) in self.base.iter().zip(&self.below) {
                own.clear();
                for a in &self.args[*from as usize..*to as usize] {
                    own.push(*self.old.get(*a as usize)?);
                }
                if *any_order {
                    own.sort_unstable();
                }
                self.new.push(own.iter().fold(*b, |h, x| mix(h, *x)));
            }
            for (node, from) in &self.more {
                if let Some(x) = self.old.get(*from as usize) {
                    let to = self.new.get_mut(*node as usize)?;
                    *to = mix(*to, *x);
                }
            }
            std::mem::swap(&mut self.old, &mut self.new);
        }
        let of = |i: u64| self.old.get(i as usize).copied().unwrap_or(0);
        let acts = self.acts.iter().fold(0u64, |s, a| s.wrapping_add([a[0], of(a[1]), of(a[2]), of(a[3]), a[4]].into_iter().fold(11, mix)));
        let exits = self.exits.iter().fold(0u64, |s, a| s.wrapping_add([a[0], of(a[1])].into_iter().fold(13, mix)));
        let nexts = self.nexts.iter().fold(0u64, |s, n| s.wrapping_add(mix(17, of(*n))));
        Some([kind, self.acts.len() as u64, self.exits.len() as u64, acts, exits, nexts, of(back)].into_iter().fold(7, mix).max(1))
    }
}

/// The hash of each line of a JSONL text that is not empty, 0 for one that is no contract. Returns how many lines there are, also if `out` has no room for all.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evis_struct_hash_jsonl(data: *const u8, n: usize, out: *mut u64, most: usize) -> i64 {
    let (mut r, mut lines) = (Rough::default(), 0);
    let mut rest = unsafe { slice(data, n) };
    while !rest.is_empty() {
        let end = rest.iter().position(|c| *c == b'\n').unwrap_or(rest.len());
        let line = &rest[..end];
        rest = &rest[(end + 1).min(rest.len())..];
        if line.iter().all(|c| matches!(c, b' ' | b'\t' | b'\r')) {
            continue;
        }
        if lines < most {
            unsafe { *out.add(lines) = r.line(line).unwrap_or(0) };
        }
        lines += 1;
    }
    lines as i64
}

// -- many questions at once ----------------------------------------------------------------------

/// `verify.falsified` for `m` questions, each in `asked` as: goal, how many hypotheses, those. `out` gets a 1 or a 0 for each. If a value is missing it says so like
/// `evis_falsified`, and goes on with question `done` when it is called again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn evis_fast_falsify_batch(a: &Arena, b: &mut Batch, n: usize, asked: *const u32, len: usize, m: usize, out: *mut u8, done: &mut [usize; 2], need: &mut [u64; 2]) -> i32 {
    let asked = unsafe { slice(asked, len) };
    while done[0] < m {
        let at = done[1];
        let (goal, count) = (asked[at], asked[at + 1] as usize);
        let hyps = &asked[at + 2..at + 2 + count];
        let mut left = every(n);
        let r: Result<bool, Stop> = b.work_out(a, goal, n).and_then(|()| {
            for (l, t) in left.iter_mut().zip(b.columns.get_mut(&goal).unwrap().truth()) {
                *l &= !t;
            }
            b.all(a, hyps, n, &mut left)
        });
        match r {
            Ok(yes) => unsafe { *out.add(done[0]) = yes as u8 },
            stop => return answer(stop, need),
        }
        *done = [done[0] + 1, at + 2 + count];
    }
    NO
}
