"""Native oracles, exhaustive differentials and paired measurements for Pare bytes.

Run with the pinned rustc and Rattle environment. PARE_BYTES_CPU selects a
WSL logical CPU. The integration test includes proof replay and mutations,
but leaves the timing runs to the report driver in pare_bytes_rattle.
"""

import collections
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HARNESS = r"""
use std::{hint::black_box, time::Instant};

#[path = "pare_bytes.rs"]
pub mod pare;

use pare::{count_byte as count, find_first_non_ascii as non_ascii};

fn delim(s: &[u8], [a, b, c, d]: [u8; 4]) -> usize {
    pare::find_first_delim4(s, a, b, c, d)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn native_delim4(src: &[u8], d0: u8, d1: u8, d2: u8, d3: u8) -> usize {
    src.iter().position(|&b| b == d0 || b == d1 || b == d2 || b == d3).unwrap_or(src.len())
}
#[unsafe(no_mangle)]
#[inline(never)]
pub fn native_non_ascii(src: &[u8]) -> usize {
    src.iter().position(|&b| b >= 128).unwrap_or(src.len())
}
#[unsafe(no_mangle)]
#[inline(never)]
pub fn native_is_ascii(src: &[u8]) -> bool {
    src.is_ascii()
}
#[unsafe(no_mangle)]
#[inline(never)]
pub fn native_count(src: &[u8], needle: u8) -> usize {
    src.iter().filter(|&&b| b == needle).count()
}

const EDGES: [u8; 4] = [0, 0x7f, 0x80, 0xff];
const JSON: [u8; 4] = [b',', b':', b'"', b'\n'];

fn reference(s: &[u8], [a, b, c, d]: [u8; 4], needle: u8) {
    assert_eq!(delim(s, [a, b, c, d]), native_delim4(s, a, b, c, d));
    let i = non_ascii(s);
    assert_eq!(i, native_non_ascii(s));
    assert_eq!(i == s.len(), native_is_ascii(s));
    assert_eq!(count(s, needle), native_count(s, needle));
}

// Abut a read-only page with inaccessible pages on both sides. A stray load
// can escape a value comparison when the out-of-range byte happens to miss.
fn guarded() -> usize {
    let mut cases = 0;
    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mmap(addr: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn mprotect(addr: *mut u8, n: usize, prot: i32) -> i32;
        fn munmap(addr: *mut u8, n: usize) -> i32;
    }
    unsafe {
        let n = getpagesize() as usize;
        let base = mmap(std::ptr::null_mut(), 3*n, 0, 0x22, -1, 0); // private anonymous
        assert_ne!(base as isize, -1);
        let p = base.add(n);
        assert_eq!(mprotect(p, n, 1), 0); // PROT_READ, zero-filled
        let page = std::slice::from_raw_parts(p, n);
        for len in 0..=300 {
            for s in [&page[..len], &page[n-len..]] {
                reference(s, JSON, 0);
                cases += 1;
            }
        }
        assert_eq!(munmap(base, 3*n), 0);
    }
    cases
}

fn differential() {
    #[repr(align(128))]
    struct Buffer([u8; 428]);
    let mut data = Buffer([0; 428]);
    let mut singles = 0;
    let mut shapes = 0;
    for n in 0..=300 {
        for off in 0..=128 {
            let s = &mut data.0[off..off+n];
            shapes += 1;
            // Singleton hits have closed-form answers, including MSB-clear bytes.
            s.fill(b'x');
            for x in EDGES {
                reference(s, EDGES, x);
                for j in 0..n {
                    s[j] = x;
                    assert_eq!(delim(s, EDGES), j, "delimiter n={n} off={off} j={j} x={x}");
                    assert_eq!(non_ascii(s), if x < 128 { n } else { j },
                               "ASCII n={n} off={off} j={j} x={x}");
                    assert_eq!(count(s, x), 1, "count n={n} off={off} j={j} x={x}");
                    s[j] = b'x';
                    singles += 1;
                }
            }
            for x in EDGES {
                s.fill(x);
                reference(s, [x; 4], x);
            }
            // Multiple hits, especially an earlier vector's high lane vs a
            // later vector's low lane. A combined mask alone loses this order.
            s.fill(b'x');
            for (j, v) in s.iter_mut().enumerate() {
                if j % 32 == 31 || (j >= 32 && j % 32 == 0) { *v = 0xff; }
            }
            reference(s, EDGES, 0xff);
            let k = (n + off) as u8;
            for (j, v) in s.iter_mut().enumerate() {
                *v = (j as u8).wrapping_mul(113).wrapping_add(off as u8);
            }
            reference(s, [k, 0, k ^ 85, k.wrapping_sub(1)], k);
        }
    }
    let protected = guarded();
    // Exercise long carry chains and tails, even in test-only mode.
    let mut long = vec![0xff; 4_194_307];
    reference(&long, [0xff; 4], 0xff);
    long.fill(1);
    *long.last_mut().unwrap() = 0x80;
    reference(&long, EDGES, 1);
    println!("shapes={shapes} singletons={singles} guarded={protected}");
}

// Each batch is calibrated separately. Alternate/rotate the order across
// paired rounds and retain every elapsed time, including slow samples.
fn sample(f: &dyn Fn() -> usize, reps: u64) -> u128 {
    let t = Instant::now();
    for _ in 0..reps {
        black_box(f());
    }
    t.elapsed().as_nanos()
}

fn measure(case: &str, group: &[(&str, &dyn Fn() -> usize, usize)]) {
    let reps: Vec<_> = group.iter().map(|&(name, f, expected)| {
        assert_eq!(f(), expected, "{case} {name}");
        let mut n = 1u64;
        loop {
            let elapsed = sample(f, n).max(1);
            if elapsed >= 500_000 {
                break ((n as u128 * 4_000_000).div_ceil(elapsed) as u64).max(1);
            }
            n *= 2;
        }
    }).collect();
    for round in 0..12 {
        for j in 0..group.len() {
            let i = (round + j) % group.len();
            let (name, f, _) = group[i];
            let n = reps[i];
            let ns = sample(f, n);
            println!("time {case} {name} {round} {n} {ns}");
        }
    }
}

fn benchmark() {
    const N: usize = 4_194_304;
    let mut input = vec![b'x'; N];
    for pct in [1, 10, 50, 100] {
        let end = N * pct / 100;
        let hit = if pct == 100 { N } else { end - 1 };
        if hit < N { input[hit] = b','; }
        let src = &input[..];
        measure(&format!("delim4-{pct}"), &[
            ("position", &|| {
                let [a,b,c,d] = black_box(JSON);
                native_delim4(black_box(src), a,b,c,d)
            }, hit),
            ("rattle", &|| delim(black_box(src), black_box(JSON)), hit),
        ]);
        if hit < N { input[hit] = 0x80; }
        let src = &input[..];
        measure(&format!("ascii-{pct}"), &[
            ("position", &|| native_non_ascii(black_box(src)), hit),
            ("is_ascii", &|| native_is_ascii(black_box(src)) as usize, (hit == N) as usize),
            ("rattle", &|| non_ascii(black_box(src)), hit),
        ]);
        if hit < N { input[hit] = b'x'; }
    }
    for v in input.iter_mut().skip(79).step_by(80) { *v = b'\n'; }
    let src = &input[..];
    measure("count-newline", &[
        ("filter", &|| native_count(black_box(src), black_box(b'\n')), N/80),
        ("rattle", &|| count(black_box(src), black_box(b'\n')), N/80),
    ]);
}

fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("popcnt"));
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    println!("{}", status.lines().find(|s| s.starts_with("Cpus_allowed_list:")).unwrap());
    differential();
    if std::env::args().any(|arg| arg == "--bench") {
        benchmark();
    }
}
"""


def build_native(out: Path) -> Path:
    """Link one unstripped ELF. The proof driver extracts all three symbols here."""
    out.mkdir(parents=True, exist_ok=True)
    src, exe = out / "bench.rs", out / "bench"
    src.write_text(HARNESS)
    args = ["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native"]
    subprocess.run([*args, src.resolve(), "-o", exe.resolve()], cwd=out, check=True)
    return exe


def _check_loop(name: str, asm: str) -> str:
    """Check the 128-byte path separately from the scalar tail and hit handling."""
    lines = re.findall(r"^\s*([0-9a-f]+):\s+(.+)$", asm, re.MULTILINE)
    try:
        start = next(i for i, (_, line) in enumerate(lines) if "YMMWORD PTR" in line)
        end = next(
            i
            for i, (_, line) in enumerate(lines)
            if re.match(r"jae\s+" + lines[start][0] + r"\s", line)
        )
    except StopIteration:
        raise AssertionError(f"missing vector loop for {name}") from None
    body = "\n".join(line for _, line in lines[start:end])
    ops = collections.Counter(line.split()[0] for _, line in lines[start:end])
    compares, ors, masks, counts = {
        "find_first_delim4": (16, 15, 1, 0),
        "find_first_non_ascii": (0, 3, 1, 0),
        "count_byte": (4, 0, 4, 4),
    }[name]
    if (
        body.count("YMMWORD PTR") != 4
        or not re.search(r"add\s+r\w+,0x80", body)
        or ops["vpcmpeqb"] != compares
        or ops["vorps"] != ors
        or ops["vpmovmskb"] != masks
        or ops["popcnt"] != counts
    ):
        raise AssertionError(f"unexpected vector loop for {name}\n{body}")
    note = f"128 B, {compares} `vpcmpeqb`, {masks} `vpmovmskb`"
    if counts:
        return f"{note}, {counts} `popcnt`."
    if ops["test"] != 1 or ops["jne"] != 1 or "tzcnt" not in asm or "shr " in asm:
        raise AssertionError(f"unexpected first-hit path for {name}")
    if name == "find_first_delim4":
        for v in range(8, 12):
            if not re.search(rf"vpbroadcastb\s+ymm{v},xmm{v}", asm):
                raise AssertionError(f"missing delimiter broadcast to ymm{v}")
    return f"{note}, {ors} `vorps`. Hits use `tzcnt`."


def _inspect(out: Path) -> str:
    rows = [
        "## Linked assembly",
        "",
        (
            "Backward jumps within each symbol include any shorter remainder loops. "
            "Rattle encodes its bytewise OR as `vorps`, which performs the same bitwise "
            "operation as `vpor`. Full Intel disassembly is in `<symbol>.asm`."
        ),
        "",
        "| Symbol | Backward jumps | Main loop |",
        "|---|---:|---|",
    ]
    for name in (
        "native_delim4",
        "native_non_ascii",
        "native_is_ascii",
        "native_count",
        "find_first_delim4",
        "find_first_non_ascii",
        "count_byte",
    ):
        asm = subprocess.check_output(
            [
                "objdump",
                "-d",
                "-Mintel",
                "--no-show-raw-insn",
                f"--disassemble={name}",
                out / "bench",
            ],
            text=True,
        )
        if f"<{name}>:" not in asm:
            raise AssertionError(f"missing linked symbol {name}")
        (out / f"{name}.asm").write_text(asm)
        branches = re.findall(r"([0-9a-f]+):\s+j\w+\s+([0-9a-f]+)", asm)
        back = sum(int(dst, 16) < int(src, 16) for src, dst in branches)
        # Recognize the pinned LLVM lowering only if the evidence is present.
        note = "" if name.startswith("native_") else _check_loop(name, asm)
        if name == "native_delim4" and all(
            op in asm
            for op in (
                "vpbroadcastb",
                "BYTE PTR",
                "vpcmpeqb",
                "vmovmskps",
                "inc    rax",
            )
        ):
            note = "One input byte per iteration. XMM compares it to four delimiters."
        if name == "native_non_ascii" and "cmp    BYTE PTR" in asm and "js " in asm:
            note = "One byte per iteration with a sign test."
        if name == "native_is_ascii" and all(
            op in asm for op in ("vpor", "XMMWORD", "vpmovmskb", "add    rdi,0x40")
        ):
            note = "64 B per iteration via XMM `vpor` and `vpmovmskb`."
        if name == "native_count" and all(
            op in asm for op in ("vpcmpeqb", "vpmovzxbq", "vpaddq", "add    rax,0x10")
        ):
            note = "LLVM vectorizes 16 B per iteration with `vpcmpeqb`, `vpmovzxbq` and `vpaddq`."
        rows.append(f"| `{name}` | {back} | {note} |")
    return "\n".join(rows)


def _timings(lines: list[str]) -> str:
    samples = collections.defaultdict(dict)
    for line in lines:
        tag, case, impl, rnd, reps, nanos = line.split()
        if tag != "time":
            raise AssertionError(line)
        samples[case, impl][int(rnd)] = int(nanos) / int(reps)

    def median(case, impl):
        values = samples[case, impl]
        if set(values) != set(range(12)):
            raise AssertionError(f"incomplete measurements for {case} {impl}")
        return statistics.median(values.values())

    rows = [
        "## Timings",
        "",
        (
            "Each 4,194,304-byte buffer starts with ASCII `x`. For 1%, 10% and 50%, "
            "the byte at index `floor(len * pct / 100) - 1` becomes a comma or `0x80`. "
            "100% denotes no hit. Delimiters are comma, colon, double quote and LF. "
            "The count case has an LF every 80 bytes (52,428 total)."
        ),
        "",
        (
            "Times are median ns/call over 12 warmed rounds with rotating order, "
            "separately calibrated batches targeting 4 ms, and black-box inputs and outputs. "
            "Speedup divides the native median by the Rattle median. "
            "`is_ascii()` returns a Boolean. Both ASCII comparisons share the same "
            "Rattle first-index samples. Raw batches are in `results.txt`."
        ),
        "",
        "| Case | Native Rust | Native ns | Rattle ns | Speedup |",
        "|---|---|---:|---:|---:|",
    ]
    for kind, baselines in [
        ("delim4", ["position"]),
        ("ascii", ["position", "is_ascii"]),
        ("count", ["filter"]),
    ]:
        for pct in ["newline"] if kind == "count" else [1, 10, 50, 100]:
            case = f"{kind}-{pct}"
            pare = median(case, "rattle")
            for impl in baselines:
                native = median(case, impl)
                rows.append(
                    f"| {case} | `{impl}` | {native:,.2f} | {pare:,.2f} | "
                    f"{native / pare:.3f}x |"
                )
    speed = median("count-newline", "filter") / median("count-newline", "rattle")
    if speed < 10:
        rows.extend(
            [
                "",
                (
                    f"Counting reached {speed:.3f}x, below the requested 10x. "
                    "The linked assembly table shows how LLVM lowered the baseline."
                ),
            ]
        )
    return "\n".join(rows)


def measure_native(out: Path, benchmark: bool = True) -> str:
    """Run the previously checked, unmodified ELF with guest CPU affinity."""
    cpu = int(os.environ.get("PARE_BYTES_CPU", "6"))
    cmd = ["taskset", "-c", str(cpu), out / "bench"]
    if benchmark:
        cmd.append("--bench")
    raw = subprocess.check_output(cmd, text=True)
    (out / "results.txt").write_text(raw)
    affinity, totals, *samples = raw.splitlines()
    if affinity.split() != ["Cpus_allowed_list:", str(cpu)]:
        raise AssertionError(f"CPU pin failed: {affinity}")
    if totals != "shapes=38829 singletons=23297400 guarded=602":
        raise AssertionError(totals)
    model = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    rust = subprocess.check_output(["rustc", "-Vv"], text=True)
    (out / "rustc.txt").write_text(rust)
    compiler = rust.splitlines()[0]
    llvm = next(line for line in rust.splitlines() if line.startswith("LLVM version"))
    sections = [
        "## Differential tests",
        (
            f"{model}, pinned to guest logical CPU {cpu} (verified via `/proc/self/status`). "
            f"{compiler}, {llvm}, `-C opt-level=3 -C target-cpu=native`."
        ),
        (
            "Passed all 38,829 length/offset pairs (0 through 300 by 0 through 128). "
            "Each kernel checked 23,297,400 singleton cases across every position with "
            "`00`, `7f`, `80` and `ff` (hex), plus no-hit, dense, repeated delimiters, "
            "competing hits, varying needles, 602 page-edge slices and long inputs."
        ),
        _inspect(out),
    ]
    if benchmark:
        sections.append(_timings(samples))
    return "\n\n".join(sections) + "\n"


class BytesTest(unittest.TestCase):
    def test_verified_bytes(self):
        if __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            self.addCleanup(sys.path.pop, 0)
        import pare_bytes_rattle

        with tempfile.TemporaryDirectory(prefix="pare-bytes-", dir="/tmp") as tmp:
            report = pare_bytes_rattle.verify(Path(tmp), benchmark=False)
            self.assertIn("23,297,400 singleton", report)
            meta = json.loads((Path(tmp) / "verification.json").read_text())
            self.assertEqual(set(meta["lemmas"].values()), {"unsat"})
            self.assertEqual(len(meta["lemmas"]), 7)
            names = {
                "find_first_delim4": {"delimiter", "order", "pinpoint"},
                "find_first_non_ascii": {"threshold", "order", "pinpoint", "window", "overlap"},
                "count_byte": {"needle", "coverage", "popcnt"},
            }
            self.assertEqual([item["symbol"] for item in meta["kernels"]], list(names))
            for item in meta["kernels"]:
                self.assertEqual(item["axioms"], [])
                self.assertRegex(item["statement"], r"^[0-9a-f]{64}$")
                expected = names[item["symbol"]] | {"tail", "mask", "elf-byte"}
                self.assertEqual({m["name"] for m in item["controls"]}, expected)


if __name__ == "__main__":
    unittest.main()
