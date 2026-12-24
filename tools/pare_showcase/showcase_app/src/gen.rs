//! The inputs. Where there is real data it is used: the source trees of the crates themselves, their documentation, their Cargo files and
//! their photos. The rest comes from a fixed generator. Every machine gets the same bytes, golden.json has their SHA-256.
use serde_json::{json, Value};
use std::fmt::Write;
use std::path::{Path, PathBuf};

const MB: usize = 1 << 20;

/// xorshift64
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 20) % n
    }
    fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
        from[self.below(from.len() as u64) as usize]
    }
}

const SERVICES: [&str; 6] = ["checkout-api", "inventory", "search-gateway", "auth", "billing-worker", "media-resizer"];
const PATHS: [&str; 7] = ["/v2/orders", "/v2/orders/export", "/api/v1/search", "/users/me/profile", "/media/uploads/2026/12", "/healthz", "/v2/carts/items"];
const CITIES: [(&str, &str); 6] = [("DE", "Köln"), ("BR", "São Paulo"), ("US", "Salt Lake City"), ("JP", "東京"), ("FR", "Saint-Étienne"), ("IN", "Pune")];
const AGENTS: [&str; 4] = [
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 19_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/19.1 Mobile/15E148 Safari/604.1",
    "okhttp/5.3.0",
    "python-requests/2.32.5",
];
const MESSAGES: [&str; 6] = [
    "request completed",
    "retrying upstream call after timeout",
    "cache miss for key \"cart:items\", falling back to the primary store",
    "rejected payload: field \"quantity\" must be a positive integer",
    "wrote C:\\exports\\orders\\daily.csv",
    "user agent did not send Accept-Language, using \"en\"",
];
const STACK: &str = "java.sql.SQLTimeoutException: \"SELECT * FROM orders WHERE id = ?\" cancelled\n\tat org.db.Pool.await(Pool.java:211)\n\tat com.shop.Orders.load(Orders.java:87)\n\tat com.shop.Http.handle(Http.java:42)";

fn log_entry(r: &mut Rng, i: usize) -> Value {
    let (country, city) = CITIES[r.below(6) as usize];
    let failed = r.below(12) == 0;
    json!({
        "ts": format!("2026-12-23T{:02}:{:02}:{:02}.{:03}Z", i / 3600 % 24, i / 60 % 60, i % 60, r.below(1000)),
        "level": if failed { "error" } else { "info" },
        "service": r.pick(&SERVICES),
        "trace_id": format!("{:016x}{:016x}", r.next(), r.next()),
        "message": r.pick(&MESSAGES),
        "request": {
            "method": r.pick(&["GET", "GET", "GET", "POST", "PUT", "DELETE"]),
            "path": format!("{}/{}", r.pick(&PATHS), r.below(100_000)),
            "query": { "page": r.below(40), "sort": r.pick(&["-created", "price", "relevance"]), "q": r.pick(&["blue shoes", "usb-c cable 2m", "café crème"]) },
            "headers": { "user-agent": r.pick(&AGENTS), "accept": "application/json", "if-none-match": format!("\"{:x}\"", r.next() >> 24) },
            "client": { "ip": format!("10.{}.{}.{}", r.below(256), r.below(256), r.below(256)), "geo": { "country": country, "city": city } },
        },
        "response": { "status": if failed { 504 } else { 200 }, "bytes": r.below(200_000), "duration_ms": r.below(900_000) as f64 / 1000.0 },
        "user": { "id": r.below(5_000_000), "roles": (0..1 + r.below(3)).map(|k| ["buyer", "seller", "support"][k as usize]).collect::<Vec<_>>() },
        "error": if failed { json!({ "type": "SQLTimeoutException", "stack": STACK }) } else { Value::Null },
    })
}

/// One page of an API that returns logs.
fn logs() -> Vec<u8> {
    let (mut r, mut entries, mut size) = (Rng(7), Vec::new(), 0);
    while size < 8 * MB {
        entries.push(log_entry(&mut r, entries.len()));
        size += serde_json::to_vec(entries.last().unwrap()).unwrap().len() + 1;
    }
    serde_json::to_vec(&json!({ "count": entries.len(), "next": null, "entries": entries })).unwrap()
}

/// The heads of HTTP/1.1 requests, one after the other.
fn requests() -> Vec<u8> {
    let (mut r, mut out) = (Rng(11), String::new());
    while out.len() < 8 * MB {
        let (host, id) = (r.pick(&["api.shop.example", "cdn.shop.example:8443", "search.internal"]), r.below(1 << 30));
        write!(out, "{} {}/{id}?page={}&sort=-created&fields=id,name,price HTTP/1.1\r\nHost: {host}\r\nUser-Agent: {}\r\n", r.pick(&["GET", "GET", "POST", "PUT"]), r.pick(&PATHS), r.below(50), r.pick(&AGENTS)).unwrap();
        out += "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8\r\nAccept-Encoding: gzip, deflate, br, zstd\r\nAccept-Language: en-US,en;q=0.5\r\nConnection: keep-alive\r\n";
        write!(out, "Cookie: session={:016x}{:016x}; theme=dark; consent=1\r\nX-Request-Id: {:016x}\r\nX-Forwarded-For: 10.0.{}.{}, 172.16.0.9\r\n", r.next(), r.next(), r.next(), r.below(256), r.below(256)).unwrap();
        if r.below(3) == 0 {
            write!(out, "Authorization: Bearer {:016x}{:016x}{:016x}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n", r.next(), r.next(), r.next(), r.below(9000)).unwrap();
        }
        out += "\r\n";
    }
    out.into_bytes()
}

/// All files below a folder, in the order of their names.
fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut here: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    here.sort();
    for p in here {
        match std::fs::symlink_metadata(&p).unwrap().file_type() {
            t if t.is_dir() => files(&p, out),
            t if t.is_file() => out.push(p),
            _ => {}
        }
    }
}

/// The documents again and again, until there are 8 MB of them. A zero byte stands between two.
fn fill(documents: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    for d in documents.iter().cycle() {
        if out.len() + d.len() > 8 * MB {
            break;
        }
        out.extend(d.as_bytes());
        out.push(0);
    }
    out.pop();
    out
}

/// The Markdown in the comments of a Rust file, as rustdoc hands it to this very parser: one document per item.
fn doc_comments(source: &str, out: &mut Vec<String>) {
    let mut doc = String::new();
    for line in source.lines().chain([""]) {
        let line = line.trim_start();
        match line.strip_prefix("///").or(line.strip_prefix("//!")) {
            Some(text) => {
                doc += text.strip_prefix(' ').unwrap_or(text);
                doc.push('\n');
            }
            None if !doc.is_empty() => out.push(std::mem::take(&mut doc)),
            None => {}
        }
    }
}

/// Writes every input into `out`. `src` has the source trees of the crates.
pub fn all(src: &Path, out: &Path) {
    let save = |name: &str, bytes: &[u8]| std::fs::write(out.join(name), bytes).unwrap();
    let mut r = Rng(1);
    save("payload", &(0..32 * MB / 8).flat_map(|_| r.next().to_le_bytes()).collect::<Vec<u8>>());
    save("logs", &logs());
    save("requests", &requests());

    let (mut tree, mut archive, mut docs, mut manifests) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    files(src, &mut tree);
    for path in &tree {
        let kind = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let name = path.file_name().unwrap().to_str().unwrap();
        if !matches!(kind, "rs" | "md" | "toml" | "lock") {
            continue;
        }
        let Ok(text) = String::from_utf8(std::fs::read(path).unwrap()) else { continue };
        archive.extend(format!("{} {}\n{text}", path.strip_prefix(src).unwrap().display(), text.len()).into_bytes());
        match kind {
            "rs" => doc_comments(&text, &mut docs),
            "md" => docs.push(text.replace('\0', "")),
            _ if name.starts_with("Cargo") => manifests.push(text),
            _ => {}
        }
    }
    save("docs", &fill(&docs));
    save("manifests", &fill(&manifests));
    let archive: Vec<u8> = archive.iter().copied().cycle().take(8 * MB).collect();
    save("archive.zlib", &yazi::compress(&archive, yazi::Format::Zlib, yazi::CompressionLevel::Default).unwrap());
    save("photo.jpg", &std::fs::read(src.join("jpeg-decoder/benches/large_image.jpg")).unwrap());
    save("camera.jpg", &std::fs::read(src.join("jpeg-decoder/tests/reftest/images/mjpeg.jpg")).unwrap());
}
