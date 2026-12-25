//! A fast, untrusted first look at region contracts, in front of the solvers of `hacks.gate`.
//!
//!     pare-scan <directory or file of contracts>... [--jobs N] [--out results.jsonl] [--summary]
//!
//! Every distinct complete (or guarded) region runs on inputs that meet its own conditions. The result is one
//! line of JSON per region: which guards were never seen one way or the other, which laws its carried values
//! did not contradict, and which pieces answer like a single instruction. A guard, law or instruction that is
//! missing from the result was refuted by a run. One that is listed is a guess and still needs its proof.
#[path = "common/paths.rs"]
mod paths;
#[path = "../scan/mod.rs"]
mod scan;
#[path = "common/sha256.rs"]
mod sha256;

use scan::contract::{Region, POST_OPT, REGION, SUMMARY};
use scan::json::{self, canonical_text, Tape, Value};
use scan::probe::{probe, trace, Scratch, Tally, TraceRows};
use std::collections::HashMap;
use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

const USAGE: &str = "usage: pare-scan <directory or file of contracts>... [--jobs N] [--out FILE] [--summary]
  --jobs N     worker threads (default: 6, or fewer on a small machine)
  --out FILE   where the results go, one line per region (default: standard output, or nowhere with --summary)
  --summary    print totals
for tests:
  --trace FILE write every input and the value of every node on it
  --rows FILE  with --trace: use these inputs instead of made-up ones";
const CHUNK: usize = 1 << 18; // bytes of input one worker takes at a time

#[derive(Default)]
struct Options {
    paths: Vec<PathBuf>,
    jobs: usize,
    out: Option<PathBuf>,
    summary: bool,
    trace: Option<PathBuf>,
    rows: Option<PathBuf>,
}

fn options(mut args: impl Iterator<Item = OsString>) -> Result<Option<Options>, String> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut o = Options {
        jobs: cores.min(6),
        ..Options::default()
    };
    while let Some(a) = args.next() {
        let flag = a.to_string_lossy();
        let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_ref() {
            "--jobs" | "-j" => {
                let n = value()?
                    .to_str()
                    .and_then(|s| s.parse().ok())
                    .filter(|n| *n > 0);
                o.jobs = n.ok_or("--jobs needs a positive number")?;
            }
            "--out" | "-o" => o.out = Some(value()?.into()),
            "--trace" => o.trace = Some(value()?.into()),
            "--rows" => o.rows = Some(value()?.into()),
            "--summary" => o.summary = true,
            "--help" | "-h" => return Ok(None),
            "--" => {
                o.paths.extend(args.map(PathBuf::from));
                break;
            }
            _ if flag.starts_with('-') => return Err(format!("unknown option {flag}\n{USAGE}")),
            _ => o.paths.push(a.into()),
        }
    }
    if o.paths.is_empty() {
        return Err(USAGE.into());
    }
    if o.rows.is_some() && o.trace.is_none() {
        return Err("--rows requires --trace".into());
    }
    if o.trace.is_some() && o.out.is_some() {
        return Err("choose either --trace or --out".into());
    }
    Ok(Some(o))
}

/// All `*.jsonl` below a directory, or the file itself.
fn collect(path: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if !path.is_dir() {
        out.push(path.into());
        return Ok(());
    }
    let mut dirs = vec![path.to_path_buf()];
    let mut seen = std::collections::HashSet::new();
    while let Some(dir) = dirs.pop() {
        if !seen.insert(dir.canonicalize()?) {
            continue;
        }
        for entry in std::fs::read_dir(dir)? {
            let p = entry?.path();
            if p.is_dir() {
                dirs.push(p);
            } else if p.extension().is_some_and(|e| e == "jsonl") {
                out.push(p);
            }
        }
    }
    Ok(())
}

/// Runs `work` on 0..count on several threads and collects what every thread found.
fn spread<T: Send>(
    jobs: usize,
    count: usize,
    work: impl Fn(&dyn Fn() -> Option<usize>) -> T + Sync,
) -> Result<Vec<T>, String> {
    let next = AtomicUsize::new(0);
    let take = || Some(next.fetch_add(1, Ordering::Relaxed)).filter(|&i| i < count);
    std::thread::scope(|s| {
        let mut workers = vec![];
        for _ in 0..jobs.min(count) {
            let worker = std::thread::Builder::new()
                .spawn_scoped(s, || work(&take))
                .map_err(|e| format!("cannot start worker: {e}"))?;
            workers.push(worker);
        }
        let mut results = Vec::with_capacity(workers.len());
        let mut failed = false;
        for worker in workers {
            match worker.join() {
                Ok(result) => results.push(result),
                Err(_) => failed = true,
            }
        }
        if failed {
            return Err("a worker panicked".into());
        }
        Ok(results)
    })
}

/// One line that describes a region.
struct Copy {
    file: usize,
    offset: usize,
    /// None if the contract is neither complete nor guarded: it is only known by name then.
    digest: Option<String>,
    module: String,
    region: String,
    function: String,
    header: Header,
}

#[derive(Default)]
struct Header {
    kind: String,
    guarded: bool,
    children: Vec<String>,
}

#[derive(Default)]
struct Found {
    copies: Vec<Copy>,
    /// (file, module, function) -> is the final code vectorized?
    last: Vec<((usize, String, String), usize, bool)>,
    results: Vec<(String, String, Tally)>,
    traces: Vec<u8>,
    errors: Vec<String>,
    lines: usize,
    regions: usize,
    summaries: usize,
    /// Parsing and hashing.
    seconds: f64,
}

/// What a worker uses again for every line.
#[derive(Default)]
struct Room {
    tape: Tape,
    text: Vec<u8>,
    scratch: Scratch,
}

// Cache errors as well as successes so each malformed copy gets its own
// diagnostic and cannot become a child of a valid region.
type Outcome = Arc<OnceLock<Result<(), String>>>;

struct Scan<'a> {
    files: &'a [(PathBuf, Vec<u8>)],
    seen: Vec<Mutex<HashMap<String, Outcome>>>,
    rows: Option<HashMap<String, TraceRows>>,
    trace: bool,
}

fn text(v: Option<Value>) -> String {
    v.and_then(Value::text)
        .map_or(String::new(), |t| t.into_owned())
}

impl Scan<'_> {
    fn line(
        &self,
        file: usize,
        offset: usize,
        line: &[u8],
        room: &mut Room,
        out: &mut Found,
    ) -> Result<(), String> {
        let start = Instant::now();
        let c = json::parse(line, &mut room.tape).map_err(|e| e.to_string())?;
        let schema = c.get("schema").ok_or("no schema")?;
        if schema.is(POST_OPT) {
            let vector = c
                .get("is_vectorized")
                .and_then(Value::truth)
                .ok_or("is_vectorized")?;
            out.last.push((
                (file, text(c.get("module")), text(c.get("function"))),
                offset,
                vector,
            ));
            return Ok(());
        }
        if schema.is(SUMMARY) {
            out.summaries += 1;
            return Ok(());
        }
        if !schema.is(REGION) {
            return Err(format!("unknown schema {}", text(Some(schema))));
        }
        out.regions += 1;
        let guarded = c
            .get("region_mode")
            .is_some_and(|m| m.is("guarded_fast_path"));
        let complete = c
            .get("contract_complete")
            .and_then(Value::truth)
            .ok_or("contract_complete")?;
        let m = c
            .get("metadata")
            .filter(|m| m.is_object())
            .ok_or("expected metadata object")?;
        let mut copy = Copy {
            file,
            offset,
            digest: None,
            module: text(m.get("module")),
            region: text(m.get("region_id")),
            function: text(m.get("function")),
            header: Header::default(),
        };
        if !complete && !guarded {
            out.copies.push(copy);
            return Ok(());
        }
        room.text.clear();
        c.canonical(&mut room.text, "metadata");
        let digest = sha256::sha256_hex(&room.text);
        copy.digest = Some(digest.clone());
        let effects = c.get("effects").into_iter().flat_map(Value::items);
        let target = |e: Value| {
            e.get("child")
                .or(e.get("callee"))
                .and_then(Value::text)
                .map(|t| t.into_owned())
        };
        copy.header = Header {
            kind: text(c.get("kind")),
            guarded,
            children: effects.filter_map(target).collect(),
        };
        let shelf = usize::from_str_radix(&digest[..2], 16).unwrap_or(0) % self.seen.len();
        let outcome = self.seen[shelf]
            .lock()
            .map_err(|_| "worker failed while recording a digest")?
            .entry(digest.clone())
            .or_default()
            .clone();
        out.seconds += start.elapsed().as_secs_f64();
        outcome
            .get_or_init(|| {
                let seed = u64::from_str_radix(&digest[..16], 16).unwrap_or(0);
                let region = Region::read(c)?;
                if self.trace {
                    let rows = self.rows.as_ref().and_then(|r| r.get(&digest));
                    if self.rows.is_none() || rows.is_some() {
                        trace(
                            &region,
                            &digest,
                            seed,
                            rows,
                            &mut room.scratch,
                            &mut out.traces,
                        )?;
                    }
                } else {
                    let (result, tally) = probe(&region, seed, &mut room.scratch)?;
                    out.results.push((digest, result, tally));
                }
                Ok(())
            })
            .as_ref()
            .map_err(Clone::clone)?;
        out.copies.push(copy);
        Ok(())
    }

    fn work(&self, chunks: &[(usize, usize, usize)], take: &dyn Fn() -> Option<usize>) -> Found {
        let (mut out, mut room) = (Found::default(), Room::default());
        while let Some(k) = take() {
            let (file, from, to) = chunks[k];
            let mut at = from;
            for line in self.files[file].1[from..to].split_inclusive(|&b| b == b'\n') {
                let here = at;
                at += line.len();
                if line
                    .iter()
                    .all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                {
                    continue;
                }
                out.lines += 1;
                if let Err(e) = self.line(file, here, line, &mut room, &mut out) {
                    out.errors.push(format!(
                        "{}, byte {here}: {e}",
                        self.files[file].0.display()
                    ));
                }
            }
        }
        out
    }
}

/// Pieces of files of about `CHUNK` bytes that end where a line ends, long ones first.
fn chunks(files: &[(PathBuf, Vec<u8>)]) -> Vec<(usize, usize, usize)> {
    let mut out = vec![];
    for (i, (_, data)) in files.iter().enumerate() {
        let mut from = 0;
        while from < data.len() {
            let least = (from + CHUNK).min(data.len());
            let to = data[least..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(data.len(), |n| least + n + 1);
            out.push((i, from, to));
            from = to;
        }
    }
    out.sort_by_key(|c| std::cmp::Reverse(c.2 - c.1));
    out
}

fn parse_rows(text: &str) -> Result<HashMap<String, TraceRows>, String> {
    let mut rows = HashMap::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim_ascii().is_empty() {
            continue;
        }
        let at = |why: &str| format!("line {}: {why}", i + 1);
        let (digest, json) = line
            .split_once('\t')
            .ok_or_else(|| at("expected digest and rows separated by a tab"))?;
        if digest.len() != 64 || !digest.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err(at("invalid digest"));
        }
        let input = TraceRows::parse(json).map_err(|e| at(&e))?;
        if rows.insert(digest.to_ascii_lowercase(), input).is_some() {
            return Err(at("duplicate digest"));
        }
    }
    Ok(rows)
}

fn run(o: &Options) -> Result<bool, String> {
    let start = Instant::now();
    let mut paths = vec![];
    for p in &o.paths {
        collect(p, &mut paths).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    paths.sort();
    paths.dedup();
    if let Some(output) = o.trace.as_ref().or(o.out.as_ref()) {
        paths::separate(output, paths.iter().chain(&o.rows).map(PathBuf::as_path))
            .map_err(|e| format!("{}: {e}", output.display()))?;
    }
    let read = spread(o.jobs, paths.len(), |take| {
        let mut out = vec![];
        while let Some(i) = take() {
            out.push((
                i,
                std::fs::read(&paths[i]).map_err(|e| format!("{}: {e}", paths[i].display())),
            ));
        }
        out
    })?;
    let mut read: Vec<_> = read.into_iter().flatten().collect();
    read.sort_by_key(|r| r.0);
    let mut files = vec![];
    for (i, data) in read {
        files.push((paths[i].clone(), data?));
    }
    let bytes: usize = files.iter().map(|f| f.1.len()).sum();
    let loaded = start.elapsed().as_secs_f64();

    let rows = match &o.rows {
        None => None,
        Some(p) => {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
            Some(parse_rows(&text).map_err(|e| format!("{}: {e}", p.display()))?)
        }
    };
    let seen = (0..64).map(|_| Mutex::default()).collect();
    let scan = Scan {
        files: &files,
        seen,
        rows,
        trace: o.trace.is_some(),
    };
    let chunks = chunks(&files);
    let mut all = Found::default();
    for f in spread(o.jobs, chunks.len(), |take| scan.work(&chunks, take))? {
        all.copies.extend(f.copies);
        all.last.extend(f.last);
        all.results.extend(f.results);
        all.traces.extend(f.traces);
        all.errors.extend(f.errors);
        all.lines += f.lines;
        all.regions += f.regions;
        all.summaries += f.summaries;
        all.seconds += f.seconds;
    }
    let scanned = start.elapsed().as_secs_f64();
    all.errors.sort();
    for e in &all.errors {
        let _ = writeln!(std::io::stderr(), "pare-scan: {e}");
    }
    if let Some(p) = &o.trace {
        std::fs::write(p, &all.traces).map_err(|e| format!("{}: {e}", p.display()))?;
        return Ok(all.errors.is_empty());
    }

    // Which copy came first, where children are, and what LLVM made of each function.
    all.copies.sort_by_key(|c| (c.file, c.offset));
    let mut places: HashMap<(usize, &str, &str), Option<&str>> = HashMap::new();
    let mut count: HashMap<&str, usize> = HashMap::new();
    for c in &all.copies {
        places.insert((c.file, &c.module, &c.region), c.digest.as_deref());
        if let Some(d) = &c.digest {
            *count.entry(d).or_default() += 1;
        }
    }
    all.last.sort_by_key(|(key, offset, _)| (key.0, *offset));
    let last: HashMap<_, _> = all
        .last
        .iter()
        .map(|(k, _, v)| ((k.0, k.1.as_str(), k.2.as_str()), *v))
        .collect();
    let results: HashMap<&str, &str> = all
        .results
        .iter()
        .map(|(d, r, _)| (d.as_str(), r.as_str()))
        .collect();
    let (mut out, mut done, mut post) = (vec![], std::collections::HashSet::new(), [0usize; 3]);
    for c in &all.copies {
        let Some(digest) = c.digest.as_deref() else {
            continue;
        };
        let Some(result) = results.get(digest).filter(|_| done.insert(digest)) else {
            continue;
        };
        let llvm = last.get(&(c.file, c.module.as_str(), c.function.as_str()));
        post[llvm.map_or(2, |&v| v as usize)] += 1;
        let _ = write!(
            out,
            "{{\"schema\":\"pare.scan_result.v1\",\"digest\":\"{digest}\",\"file\":"
        );
        canonical_text(&files[c.file].0.display().to_string(), &mut out);
        let _ = write!(out, ",\"offset\":{}", c.offset);
        for (key, v) in [
            ("module", &c.module),
            ("region_id", &c.region),
            ("function", &c.function),
            ("kind", &c.header.kind),
        ] {
            let _ = write!(out, ",\"{key}\":");
            canonical_text(v, &mut out);
        }
        let llvm = llvm.map_or("null", |&v| if v { "\"vectorized\"" } else { "\"scalar\"" });
        let _ = write!(
            out,
            ",\"guarded\":{},\"llvm\":{llvm},\"copies\":{},\"children\":[",
            c.header.guarded, count[digest]
        );
        for (i, child) in c.header.children.iter().enumerate() {
            out.extend_from_slice(if i > 0 {
                b",{\"region_id\":"
            } else {
                b"{\"region_id\":"
            });
            canonical_text(child, &mut out);
            let _ = match places.get(&(c.file, c.module.as_str(), child.as_str())) {
                None => write!(out, ",\"found\":false}}"),
                Some(None) => write!(out, ",\"found\":true,\"digest\":null}}"),
                Some(Some(d)) => write!(out, ",\"found\":true,\"digest\":\"{d}\"}}"),
            };
        }
        let _ = writeln!(out, "],{result}}}");
    }
    let written = match &o.out {
        Some(p) => std::fs::write(p, &out).map_err(|e| format!("{}: {e}", p.display())),
        None if o.summary => Ok(()),
        None => write_stdout(&out),
    };
    written?;
    if o.summary {
        let mut summary = String::new();
        use std::fmt::Write as _;
        let sum = |f: &dyn Fn(&Tally) -> usize| all.results.iter().map(|r| f(&r.2)).sum::<usize>();
        let (guards, early, left) = (sum(&|t| t.guards), sum(&|t| t.early), sum(&|t| t.left));
        let share = |n: usize, of: usize| 100.0 * n as f64 / of.max(1) as f64;
        let _ = writeln!(
            summary,
            "{} files, {:.1} MB, {} lines: {} regions, {} notes on final code, {} module summaries",
            files.len(),
            bytes as f64 / 1e6,
            all.lines,
            all.regions,
            all.last.len(),
            all.summaries
        );
        let _ = writeln!(summary, "{} complete or guarded, {} distinct (final code: {} vectorized, {} scalar, {} inlined away)", count.values().sum::<usize>(), all.results.len(), post[1], post[0], post[2]);
        let _ = writeln!(summary, "guards    {guards:8} asked about, {early} constant after the first inputs, {left} at the end ({:.1}% refuted)", share(guards - left, guards));
        let (pieces, matched) = (sum(&|t| t.pieces), sum(&|t| t.covers));
        let _ = writeln!(
            summary,
            "pieces    {:8} compared with instructions, {} fit ({:.1}% refuted)",
            pieces,
            matched,
            share(pieces - matched, pieces)
        );
        let _ = writeln!(
            summary,
            "carried   {:8} values, {} with a possible law, {} laws in all",
            sum(&|t| t.states),
            sum(&|t| t.lawful),
            sum(&|t| t.laws)
        );
        let _ = writeln!(
            summary,
            "untested  {:8} regions without enough inputs that meet their conditions",
            sum(&|t| t.untested)
        );
        let end = start.elapsed().as_secs_f64();
        let _ = writeln!(
            summary,
            "{end:.3} s: {loaded:.3} loading, {:.3} scanning, {:.3} writing",
            scanned - loaded,
            end - scanned
        );
        let phase = |k: usize| all.results.iter().map(|r| r.2.seconds[k]).sum::<f64>();
        let _ = writeln!(summary, "{} threads: {:.2} s parsing and hashing, {:.2} random inputs, {:.2} pushing guards, {:.2} laws, {:.2} instructions", o.jobs, all.seconds, phase(0), phase(1), phase(2), phase(3));
        write_stdout(summary.as_bytes())?;
    }
    Ok(all.errors.is_empty())
}

fn write_stdout(bytes: &[u8]) -> Result<(), String> {
    let mut out = std::io::stdout().lock();
    out.write_all(bytes)
        .and_then(|_| out.flush())
        .map_err(|e| format!("stdout: {e}"))
}

fn main() -> std::process::ExitCode {
    let result = options(std::env::args_os().skip(1)).and_then(|o| match o {
        Some(o) => run(&o),
        None => write_stdout(format!("{USAGE}\n").as_bytes()).map(|_| true),
    });
    match result {
        Ok(true) => std::process::ExitCode::SUCCESS,
        Ok(false) => std::process::ExitCode::FAILURE,
        Err(e) => {
            let _ = writeln!(std::io::stderr(), "{e}");
            std::process::ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_digest_as_python() {
        // hashlib.sha256(json.dumps({"b": [1, {"y": None, "x": True}], "a": "\u00e9\"", "n": -3}, sort_keys=True).encode())
        let text = r#"{ "n":-3,"metadata":{"b":1}, "b":[1,{"y":null,"x":true}],"a":"\u00e9\"" }"#;
        let (mut tape, mut out) = (Tape::default(), vec![]);
        json::parse(text.as_bytes(), &mut tape)
            .unwrap()
            .canonical(&mut out, "metadata");
        assert_eq!(
            String::from_utf8(out.clone()).unwrap(),
            r#"{"a": "\u00e9\"", "b": [1, {"x": true, "y": null}], "n": -3}"#
        );
        assert_eq!(sha256::sha256_hex(&out).len(), 64);
    }

    #[test]
    fn chunks_end_with_lines() {
        let data: Vec<u8> = (0..40_000)
            .flat_map(|i| format!("{{\"n\":{i}}}\n").into_bytes())
            .chain(*b"last")
            .collect();
        let files = vec![
            (PathBuf::from("a"), data.clone()),
            (PathBuf::from("b"), vec![]),
        ];
        let mut c = chunks(&files);
        c.sort();
        assert!(c.len() > 1 && c[0].1 == 0 && c[c.len() - 1].2 == data.len());
        assert!(c
            .windows(2)
            .all(|p| p[0].2 == p[1].1 && data[p[0].2 - 1] == b'\n'));
    }

    #[test]
    fn command_line() {
        let parse = |s: &str| options(s.split(' ').map(OsString::from));
        let o = parse("a b --jobs 3 --out c --summary").unwrap().unwrap();
        assert!(parse("--help").unwrap().is_none());
        assert_eq!(
            parse("-- -a").unwrap().unwrap().paths,
            [PathBuf::from("-a")]
        );
        assert!(parse("a --rows b").is_err());
        assert!(parse("a --out b --trace c").is_err());
        assert_eq!((o.paths.len(), o.jobs, o.summary), (2, 3, true));
        assert!(
            parse("--jobs 0 a").is_err() && parse("--frob a").is_err() && parse("--out").is_err()
        );
    }

    fn scan_bytes(data: Vec<u8>) -> Found {
        let files = vec![(PathBuf::from("example.jsonl"), data)];
        let scan = Scan {
            files: &files,
            seen: vec![Mutex::default()],
            rows: None,
            trace: false,
        };
        let chunks = chunks(&files);
        let next = AtomicUsize::new(0);
        scan.work(&chunks, &|| {
            Some(next.fetch_add(1, Ordering::Relaxed)).filter(|&i| i < chunks.len())
        })
    }

    #[test]
    fn malformed_lines_do_not_hide_valid_neighbors() {
        let valid =
            scan::contract::tests::function(r#"{"op":"arg","w":1,"x":0}"#, "{}").replace('\n', "");
        let mut data = b"\n{\n\x0c\n\"\xff\"\n".to_vec();
        data.extend_from_slice(br#"{"schema":"\ud800\u0000"}"#);
        data.extend_from_slice(format!("\r\n{valid}\n{{}}\n{valid}").as_bytes());
        let found = scan_bytes(data);
        assert_eq!((found.lines, found.errors.len()), (7, 5));
        assert!(found.errors[0].starts_with("example.jsonl, byte 1: JSON:"));
        assert_eq!((found.copies.len(), found.results.len()), (2, 1));
        assert_eq!(scan_bytes(vec![]).lines, 0);
    }

    #[test]
    fn long_line_runs_deep_shared_guard_to_completion() {
        use std::fmt::Write;
        let mut nodes = String::from(r#"{"op":"arg","w":1,"x":0}"#);
        for i in 1..=10_000 {
            write!(nodes, r#",{{"op":"and","w":1,"a":[{i},{i}]}}"#).unwrap();
        }
        let text = scan::contract::tests::function(&nodes, "{}")
            .replace(r#""entry_conditions":[]"#, r#""entry_conditions":[10001]"#)
            .replace('\n', "");
        assert!(text.len() > 328 * 1024);
        let found = scan_bytes(text.into_bytes());
        assert!(found.errors.is_empty(), "{:?}", found.errors);
        assert_eq!(found.results.len(), 1);
        assert!(found.results[0].1.contains(r#""tested":true"#));
    }

    #[test]
    fn malformed_rows_files_are_errors() {
        let digest = "a".repeat(64);
        let line = format!("{digest}\t{}", r#"{"atoms":[],"rows":[[]]}"#);
        assert!(parse_rows(&line).is_ok());
        for s in [
            "no tab".into(),
            "bad\t{}".into(),
            format!("{digest}\t["),
            format!("{line}\n{line}"),
        ] {
            assert!(parse_rows(&s).is_err());
        }
    }

    #[test]
    fn parallel_work_is_bounded_by_the_input() {
        assert!(spread(usize::MAX, 0, |_| ()).unwrap().is_empty());
        assert_eq!(spread(usize::MAX, 1, |take| take()).unwrap(), [Some(0)]);
        assert!(spread(1, 1, |_| panic!("worker error")).is_err());
    }

    #[test]
    fn invalid_copies_do_not_register_children() {
        let bad =
            scan::contract::tests::function(r#"{"op":"arg","w":0,"x":0}"#, "{}").replace('\n', "");
        let found = scan_bytes(format!("{bad}\n{bad}").into_bytes());
        assert_eq!(found.errors.len(), 2);
        assert!(found.copies.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn directory_cycle_and_post_opt_order() {
        use std::fs;
        let dir = PathBuf::from(format!("src/.scan-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let input = dir.join("a b.jsonl");
        let output = dir.join("a b.out");
        std::os::unix::fs::symlink(".", dir.join("loop")).unwrap();
        let valid =
            scan::contract::tests::function(r#"{"op":"arg","w":1,"x":0}"#, "{}").replace('\n', "");
        let note = r#"{"schema":"pare.llvm_post_opt.v1","module":"m","function":"f","is_vectorized":true}"#;
        // Sort the later chunk first, even on one worker.
        let data = format!(
            "{valid}\n{note}{}\n{}{}\n",
            " ".repeat(CHUNK),
            note.replace("true", "false"),
            " ".repeat(CHUNK + 1000)
        );
        fs::write(&input, &data).unwrap();
        let mut o = Options {
            paths: vec![dir.clone()],
            jobs: 1,
            out: Some(output.clone()),
            ..Default::default()
        };
        assert!(run(&o).unwrap());
        let result = fs::read_to_string(&output).unwrap();
        assert!(result.contains(r#""llvm":"scalar""#), "{result}");
        let alias = dir.join("alias");
        fs::hard_link(&input, &alias).unwrap();
        o.out = Some(alias.clone());
        assert!(run(&o).is_err());
        assert_eq!(fs::read_to_string(&input).unwrap(), data);
        for f in [input, output, alias, dir.join("loop")] {
            fs::remove_file(f).unwrap();
        }
        fs::remove_dir(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn paths_need_not_be_unicode() {
        use std::os::unix::ffi::OsStringExt;
        let path = OsString::from_vec(vec![0xff]);
        let o = options([path.clone()].into_iter()).unwrap().unwrap();
        assert_eq!(o.paths, [PathBuf::from(path)]);
    }
}
