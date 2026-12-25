//! Patterns in a log, and file names that are typed only in part.
use crate::{Rng, Sum, drive};
use nucleo_matcher::pattern::{CaseMatching, Normalization, Pattern};
use nucleo_matcher::{Config, Matcher, Utf32String};
use regex_automata::dfa::regex::Regex as Dfa;
use regex_automata::nfa::thompson::{backtrack, pikevm};
use regex_automata::util::syntax;

pub const WORDS: [&str; 40] = [
    "user", "order", "cache", "index", "config", "session", "token", "stream", "buffer", "worker", "queue", "schema", "parser", "render", "layout", "theme", "socket", "proxy", "router", "handler", "metrics", "billing",
    "invoice", "search", "upload", "image", "report", "export", "client", "server", "kernel", "driver", "memory", "thread", "signal", "locale", "Fenster", "größe", "données", "señal",
];

/// Lines of several programs in one log
fn log(r: &mut Rng, size: usize) -> String {
    let mut out = String::new();
    let mut at = 0;
    while out.len() < size {
        at += r.skewed(4000);
        let stamp = format!("2026-11-{:02}T{:02}:{:02}:{:02}.{:03}Z", 3 + at / 86_400_000, at / 3_600_000 % 24, at / 60_000 % 60, at / 1000 % 60, at % 1000);
        let (a, b, c) = (*r.pick(&WORDS), *r.pick(&WORDS), *r.pick(&WORDS));
        let (n, m) = (r.below(100_000), r.skewed(4000));
        out += &match r.below(20) {
            0..8 => {
                let (verb, code) = (*r.pick(&["GET", "GET", "GET", "POST", "PUT", "DELETE"]), *r.pick(&[200, 200, 200, 200, 204, 301, 304, 404, 500, 503]));
                format!("10.{}.{}.{} - - [{stamp}] \"{verb} /api/v2/{a}s/{n}?{b}={m} HTTP/1.1\" {code} {} \"https://www.example.org/{c}\" \"Mozilla/5.0 (X11; Linux x86_64)\"\n", n % 256, m % 256, n / 400, r.skewed(90_000))
            }
            8..14 => format!("{stamp} INFO  [{a}-{}] {b}.{c}: finished {n} items, took {m}ms\n", n % 16),
            14..16 => format!("{stamp} WARN  [{a}-{}] slow {b} for {}.{}@mail.example.com, took {}ms\n", n % 16, b.to_lowercase(), c, m + 1000),
            16 => format!("{stamp} ERROR [{a}-{}] {b} failed: connection to 192.168.{}.{}:{} refused\n    at org.{a}.{b}.{c}(Main.java:{m})\n    at org.{b}.run(Thread.java:{})\n", n % 16, n % 256, m % 256, 1024 + m, n % 900),
            17 => format!("{{\"time\":\"{stamp}\",\"level\":\"debug\",\"{a}\":{{\"{b}\":{n},\"id\":\"{:08x}-{:04x}-4{:03x}-9{:03x}-{:012x}\"}}}}\n", r.next() as u32, n % 65_536, m, n % 4096, r.next() >> 16),
            _ => format!("{stamp} DEBUG {a} {b} {c} {}\n", (0..r.below(12)).map(|_| *r.pick(&WORDS)).collect::<Vec<_>>().join(" ")),
        };
    }
    out
}

pub struct Logs {
    text: String,
    many: Dfa,
    line: backtrack::BoundedBacktracker,
    line_cache: backtrack::Cache,
    vm: pikevm::PikeVM,
    vm_cache: pikevm::Cache,
}

fn logs() -> Logs {
    let many = [
        r"(?:ERROR|WARN) +\[[a-z]+-[0-9]+\]",
        r"[a-z0-9._]+@[a-z0-9.-]+\.[a-z]{2,6}",
        r"[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}(?::[0-9]+)?",
        r#""(?:GET|POST|PUT|DELETE) [^ "]+ HTTP/[0-9.]+" [45][0-9][0-9]"#,
        r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}",
        r"took [0-9]{4,}ms",
    ];
    let line = backtrack::BoundedBacktracker::new(r"^(\S+) (INFO|WARN|DEBUG|ERROR) +\[(\w+)-(\d+)\] (?:([\w.]+): )?(.*?)(?:, took (\d+)ms)?$").unwrap();
    let vm = pikevm::PikeVM::new_many(&[r"(?i)\b(connection|session) (?:to|for) (\S+)", r"/(\w+)/(\d+)\?(\w+)=(\d+)", r"\((\w+)\.java:(\d+)\)"]).unwrap();
    Logs {
        text: log(&mut Rng::new(0x0a11_ce13), 100_000),
        many: Dfa::builder().syntax(syntax::Config::new().unicode(false).utf8(false)).build_many(&many).unwrap(),
        line_cache: line.create_cache(),
        line,
        vm_cache: vm.create_cache(),
        vm,
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_regex_logs(s: &mut Logs) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::with_capacity(8192);
    out.extend(s.many.find_iter(s.text.as_bytes()).map(|m| (m.pattern().as_usize(), m.start(), m.end())));
    let mut groups = s.line.create_captures();
    for line in s.text.lines().step_by(3) {
        s.line.try_captures(&mut s.line_cache, line, &mut groups).unwrap();
        out.extend(groups.iter().flatten().map(|g| (10, g.start, g.end)));
    }
    let part = s.text.floor_char_boundary(16_000);
    out.extend(s.vm.captures_iter(&mut s.vm_cache, &s.text[..part]).flat_map(|c| c.iter().flatten().map(|g| (20, g.start, g.end)).collect::<Vec<_>>()));
    out
}

pub fn regex_logs(name: &str) {
    drive(name, logs(), |_| (), work_regex_logs, |_, out| {
        let mut sum = Sum::new();
        out.iter().for_each(|&(p, a, b)| sum.add((p << 48 | a << 24 | b) as u64));
        sum.end()
    });
}

pub struct Names {
    files: Vec<Utf32String>,
    typed: Vec<Pattern>,
    matcher: Matcher,
}

/// 10 000 files as in a large repository. Each of 20 searches goes through its own share of them, as if the others had been ruled out by the letters before.
fn names() -> Names {
    let mut r = Rng::new(0x0a11_ce14);
    let ends = ["rs", "rs", "ts", "tsx", "py", "go", "c", "h", "cpp", "json", "md", "toml", "test.ts"];
    let files = (0..10_000)
        .map(|_| {
            let mut p = String::from(*r.pick(&["src", "src", "lib", "crates", "packages", "tests", "docs", "tools"]));
            for _ in 0..1 + r.below(4) {
                p += "/";
                p += *r.pick(&WORDS);
            }
            let (a, b) = (*r.pick(&WORDS), *r.pick(&WORDS));
            p += &match r.below(4) {
                0 => format!("/{a}_{b}"),
                1 => format!("/{a}-{b}{}", r.below(30)),
                2 => format!("/{}{}{}", a[..1].to_uppercase(), &a[1..], b),
                _ => format!("/{a}"),
            };
            Utf32String::from(p + "." + *r.pick(&ends))
        })
        .collect();
    let typed = ["usrcfg", "ordpars", "srvrout", "test queue", "imgupl", "crates/ses", "lyt thm", "wrkhand", "sigproxy.rs", "mdindex", "invoice rep", "bufstr", "locale !docs", "kerneldriver", "größe", "Fens", "cli ser py", "tokn", "memthr", "schema.json"];
    Names { files, typed: typed.iter().map(|q| Pattern::parse(q, CaseMatching::Smart, Normalization::Smart)).collect(), matcher: Matcher::new(Config::DEFAULT.match_paths()) }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_nucleo_paths(s: &mut Names) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(s.files.len());
    for (i, f) in s.files.iter().enumerate() {
        for q in [i % s.typed.len(), (i / 20) % s.typed.len()] {
            if let Some(score) = s.typed[q].score(f.slice(..), &mut s.matcher) {
                out.push((i as u32, score));
            }
        }
    }
    out
}

pub fn nucleo_paths(name: &str) {
    drive(name, names(), |_| (), work_nucleo_paths, |_, out| {
        assert!(out.len() > 300, "{} hits", out.len());
        let mut sum = Sum::new();
        out.iter().for_each(|&(i, s)| sum.add((i as u64) << 32 | s as u64));
        sum.end()
    });
}
