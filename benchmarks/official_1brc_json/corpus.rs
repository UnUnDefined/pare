//! Deterministic input construction. None of this runs inside a sample.
use crate::{Station, Stats};
use std::fmt::Write;
use std::ops::Range;

pub const ROWS: usize = 10_000_000;
pub const MIB: usize = 1 << 20;
const SIZE: usize = 32 * MIB;
const PAYLOAD: usize = 4 * MIB;

// SplitMix64. Independent streams keep unrelated corpora stable across edits.
struct Random(u64);

impl Random {
    fn below(&mut self, bound: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (x ^ (x >> 31)) as usize % bound
    }
}

pub fn weather() -> (Vec<u8>, Vec<Station<'static>>) {
    let stations: Vec<_> = include_str!("stations.txt")
        .lines()
        .map(|line| {
            let (mean, name) = line.split_once(' ').unwrap();
            assert!(name.is_ascii() && !name.is_empty() && !name.contains(';'));
            (mean.parse::<i32>().unwrap() * 10, name.as_bytes())
        })
        .collect();
    assert!((100..=512).contains(&stations.len()));

    // Independent oracle indexed by generator ID, never by parsed row or hash.
    let mut oracle: Vec<_> = stations
        .iter()
        .map(|&(_, name)| Station {
            name,
            stats: Stats {
                min: 999,
                max: -999,
                sum: 0,
                count: 0,
            },
        })
        .collect();
    let temps: Vec<_> = (-999i32..=999)
        .map(|t| {
            let sign = if t < 0 { "-" } else { "" };
            format!("{sign}{}.{}\n", t.abs() / 10, t.abs() % 10)
        })
        .collect();
    let mut buf = Vec::with_capacity(145_000_000);
    let mut rng = Random(0x1b_c0ffee);
    for row in 0..ROWS {
        let id = rng.below(stations.len());
        let (mean, name) = stations[id];
        // Twelve centered uniform variates approximate a 10 C standard deviation.
        // Force both legal extrema so they are tested even in a temperate corpus.
        let t = match row {
            0 => -999,
            1 => 999,
            _ => {
                let noise: i32 = (0..12).map(|_| rng.below(100) as i32).sum();
                (mean + noise - 594).clamp(-999, 999)
            }
        };
        let s = &mut oracle[id].stats;
        s.sum += i64::from(t);
        s.count += 1;
        s.min = s.min.min(t);
        s.max = s.max.max(t);
        buf.extend_from_slice(name);
        buf.push(b';');
        buf.extend_from_slice(temps[(t + 999) as usize].as_bytes());
    }
    oracle.sort_unstable_by_key(|s| s.name);
    assert!(oracle.iter().all(|s| s.stats.count > 0));
    assert!(oracle.windows(2).all(|s| s[0].name != s[1].name));
    (buf, oracle)
}

pub struct Json {
    pub bytes: Vec<u8>,
    pub records: usize,
    pub regular_end: usize,
    // Includes the closing quote, so a successful search returns PAYLOAD.
    pub quoted: Range<usize>,
}

pub fn ndjson() -> Json {
    const PREFIX: &str = "{\"id\":0,\"attachment\":{\"data\":\"";
    const SUFFIX: &str = "\"}}\n";
    const POSTS: [&str; 5] = [
        "Walking along the waterfront at sunrise.",
        "What a view from the old bridge this morning!",
        "Great to see the bike trails open again after all that rain.",
        "First night in the city and already planning my next trip!",
        "A perfect day for a ride from the market to the old train depot.",
    ];
    const REPLIES: [&str; 5] = [
        "",
        " Meet us at the station after lunch for a quick ride downtown.",
        " Rain on the way tomorrow, so pack a jacket.",
        " Thanks @riverwalk for the map and the cafe recommendation!",
        " Taking the ferry home tonight.",
    ];
    const LINKS: [&str; 4] = [
        "",
        " #citywalk #weekend #travel",
        " More: https://example.org/travel/1 #citywalk #cycling",
        " https://example.org/photos #travel",
    ];
    const BIOS: [&str; 3] = [
        "I write about local trails and public transit. Find my walking tours in the weekend paper or come say hello at the Saturday morning market by the river.",
        "Street photographer exploring one neighborhood at a time. All photos are mine unless credited. Prints and exhibition dates are linked on my homepage.",
        "I teach urban geography and make maps for fun. Currently working on a field guide to historic railways and sharing notes from my travels here.",
    ];
    let mut rng = Random(0x7477_6974);
    let mut data = String::with_capacity(SIZE);
    let mut line = String::new();
    let regular_end = SIZE - PREFIX.len() - PAYLOAD - SUFFIX.len();
    let mut records = 0;
    loop {
        let post = POSTS[rng.below(POSTS.len())];
        let reply = REPLIES[rng.below(REPLIES.len())];
        let link = LINKS[rng.below(LINKS.len())];
        assert!((40..=180).contains(&(post.len() + reply.len() + link.len())));
        let uid = rng.below(85_000);
        let bio = BIOS[uid % BIOS.len()];
        let likes = rng.below(500);
        let verified = rng.below(10) == 0;
        line.clear();
        writeln!(line,
            r#"{{"id":{},"created_at":"2026-05-18T12:{:02}:{:02}Z","text":"{post}{reply}{link}","user":{{"id":{},"screen_name":"traveler{}","description":"{bio}","profile_image_url_https":"https://static.example.org/profile_images/{uid}/avatar_normal_128x128.jpg","verified":{}}},"entities":{{"hashtags":["citywalk","travel"]}},"favorite_count":{},"lang":"en"}}"#,
            1900000000000000000u64 + records as u64, rng.below(60), rng.below(60),
            uid, uid, verified, likes
        ).unwrap();
        if data.len() + line.len() > regular_end {
            break;
        }
        data.push_str(&line);
        records += 1;
    }
    // Pad one line with legal trailing JSON whitespace, never a partial record.
    assert_eq!(data.pop(), Some('\n'));
    let mut bytes = data.into_bytes();
    bytes.resize(regular_end - 1, b' ');
    bytes.push(b'\n');
    bytes.extend_from_slice(PREFIX.as_bytes());
    let start = bytes.len();
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    bytes.extend((0..PAYLOAD).map(|_| alphabet[rng.below(64)]));
    bytes.extend_from_slice(SUFFIX.as_bytes());
    assert_eq!(bytes.len(), SIZE);
    Json {
        bytes,
        records: records + 1,
        regular_end,
        quoted: start..start + PAYLOAD + 1,
    }
}

pub fn csv() -> (Vec<u8>, usize) {
    let mut rng = Random(0x6373_766c);
    let mut data = String::with_capacity(SIZE);
    let mut line = String::new();
    let mut rows = 0;
    loop {
        let region = ["us-west", "us-east", "eu-north", "ap-south"][rng.below(4)];
        let status = [200, 200, 200, 201, 304, 404, 503][rng.below(7)];
        let msg = match status {
            503 => "upstream timeout, will retry",
            404 => "no match for \"\"item\"\", skipped",
            _ => "served from cache, hit",
        };
        line.clear();
        writeln!(line,
            "2026-05-18T{:02}:{:02}:{:02}Z,{rows},{region},edge-{:03},\"GET /item/{}\",{status},{},\"{msg}\"",
            (rows / 3600) % 24, (rows / 60) % 60, rows % 60,
            rng.below(400), rng.below(1_000_000), rng.below(2000)
        ).unwrap();
        if data.len() + line.len() > SIZE {
            break;
        }
        data.push_str(&line);
        rows += 1;
    }
    // Extend the last quoted message to an exact size. No embedded newlines.
    let mut bytes = data.into_bytes();
    assert!(bytes.ends_with(b"\"\n"));
    bytes.truncate(bytes.len() - 2);
    bytes.resize(SIZE - 2, b' ');
    bytes.extend_from_slice(b"\"\n");
    (bytes, rows)
}
