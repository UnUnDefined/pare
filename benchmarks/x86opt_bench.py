#!/usr/bin/env python3
"""Train-50 bench harness for pare-x86opt.

Build arms of one generated bench binary per upstream crate:
  native     plain cargo build --release
  roundtrip  pare-rustc with PARE_ROUNDTRIP=1 (re-codegen, no rewrites)
  x86opt     pare-rustc with PARE_X86OPT=1 PARE_STRICT=1
  noop       pare-rustc in IR mode and nothing else: every unit keeps rustc's object.
             What x86opt differs from by its rewrites alone.

Subcommands: build, ir (callgrind instruction counts), wall (paired CPU-0
wallclock), status (upstream repos must be clean). Bench projects and
target dirs live under target/fx/bench/, never inside an upstream repo.

valgrind 3.22 cannot decode GFNI or AVX-VNNI, which LLVM emits for
-C target-cpu=native on Raptor Lake. `ir` therefore retries a crate whose
default build valgrind rejects with --valgrind-fallback flags appended, in
separate `<arm>@vg` target dirs and for every arm, and records the reason.
The other crates and all `wall` runs keep the unmodified flags.

The bench binary takes `[workload|all] [iters] [warm]` and prints one line
per workload: `name us_per_iter checksum_hex`. Only the timed loop runs
inside `pare_bench_roi`, which callgrind toggles collection on.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OOD = Path(os.environ.get("PARE_OOD_ROOT", "/home/micah/work/pare-ood"))
BENCH = Path(os.environ.get("PARE_X86OPT_BENCH_DIR", ROOT / "target/fx/bench"))
PYTHON = os.environ.get("PARE_PYTHON", sys.executable)
ARMS = ("native", "roundtrip", "x86opt", "noop")
ROI = "pare_bench_roi"
VG = "vg"


class Unsupported(RuntimeError):
    """valgrind met an instruction that it cannot decode."""


# Generic and #[inline] functions of the crate are instantiated in the bench binary's own
# codegen units. --with-bench-crate hands those units to Pare as well, in `<arm>+bin` dirs.
WITH_BIN = False


def arm_dir(name, arm, variant=""):
    if WITH_BIN and arm != "native":
        arm += "+bin"
    return BENCH / name / (f"{arm}@{variant}" if variant else arm)

PRELUDE = r'''
use std::time::Instant;

struct Sel { only: String, iters: Option<usize>, warm: usize }

#[no_mangle]
#[inline(never)]
pub fn pare_bench_roi(f: &mut dyn FnMut() -> u64, iters: usize) -> u64 {
    let mut sum = 0u64;
    for _ in 0..iters { sum = sum.wrapping_add(f()); }
    sum
}

fn bench(sel: &Sel, name: &str, default_iters: usize, mut f: impl FnMut() -> u64) {
    if sel.only != "all" && sel.only != name { return; }
    let iters = sel.iters.unwrap_or(default_iters);
    let mut sum = 0u64;
    for _ in 0..sel.warm { sum ^= f(); }
    let t0 = Instant::now();
    sum = sum.wrapping_add(pare_bench_roi(&mut f, iters));
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!("{name} {us:.3} {sum:016x}");
}

fn selection() -> Sel {
    let a: Vec<String> = std::env::args().collect();
    Sel {
        only: a.get(1).cloned().unwrap_or_else(|| "all".into()),
        iters: a.get(2).and_then(|s| s.parse().ok()),
        warm: a.get(3).and_then(|s| s.parse().ok()).unwrap_or(2),
    }
}
'''

HUGE_XML = "train50_extra/roxmltree/benches/huge.xml"

SPECS = {
    "roxmltree": dict(
        repo="train50_extra/roxmltree", path="train50_extra/roxmltree", package="roxmltree",
        crate="roxmltree", workloads=("huge_xml", "attributes_xml"),
        main=r'''
fn main() {
    let sel = selection();
    let huge = std::fs::read_to_string("@OOD@/train50_extra/roxmltree/benches/huge.xml").unwrap();
    let attrs = std::fs::read_to_string("@OOD@/train50_extra/roxmltree/benches/attributes.xml").unwrap();
    bench(&sel, "huge_xml", 25, || {
        let opts = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
        let doc = roxmltree::Document::parse_with_options(&huge, opts).unwrap();
        doc.descendants().count() as u64
    });
    bench(&sel, "attributes_xml", 80, || {
        let opts = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
        let doc = roxmltree::Document::parse_with_options(&attrs, opts).unwrap();
        doc.descendants().map(|n| n.attributes().len() as u64).sum()
    });
}
'''),
    "yazi": dict(
        repo="train50_extra/yazi", path="train50_extra/yazi", package="yazi",
        crate="yazi", workloads=("deflate_compress", "deflate_decompress"),
        main=r'''
fn main() {
    let sel = selection();
    let raw = std::fs::read("@OOD@/''' + HUGE_XML + r'''").unwrap();
    let comp = yazi::compress(&raw, yazi::Format::Zlib, yazi::CompressionLevel::Default).unwrap();
    bench(&sel, "deflate_compress", 8, || {
        let out = yazi::compress(&raw, yazi::Format::Zlib, yazi::CompressionLevel::Default).unwrap();
        out.len() as u64 ^ (out[out.len() / 2] as u64)
    });
    bench(&sel, "deflate_decompress", 25, || {
        let (out, chk) = yazi::decompress(&comp, yazi::Format::Zlib).unwrap();
        (out.len() as u64) ^ (chk.unwrap_or(0) as u64)
    });
}
'''),
    "fdeflate": dict(
        repo="train_targets/fdeflate", path="train_targets/fdeflate", package="fdeflate",
        crate="fdeflate", workloads=("fdeflate_compress", "fdeflate_decompress"),
        main=r'''
fn main() {
    let sel = selection();
    let raw = std::fs::read("@OOD@/''' + HUGE_XML + r'''").unwrap();
    let comp = fdeflate::compress_to_vec(&raw);
    bench(&sel, "fdeflate_compress", 20, || {
        let out = fdeflate::compress_to_vec(&raw);
        out.len() as u64 ^ (out[out.len() / 2] as u64)
    });
    bench(&sel, "fdeflate_decompress", 30, || {
        let out = fdeflate::decompress_to_vec(&comp).unwrap();
        out.len() as u64 ^ (out[out.len() / 2] as u64)
    });
}
'''),
    "image-webp": dict(
        repo="train50_extra/image-webp", path="train50_extra/image-webp", package="image-webp",
        crate="image_webp", workloads=("webp_lossless_upstream", "webp_lossy_upstream"),
        main=r'''
use std::io::Cursor;
fn main() {
    let sel = selection();
    let ll = std::fs::read("@OOD@/train50_extra/image-webp/tests/images/gallery2/5_webp_ll.webp").unwrap();
    let lossy = std::fs::read("@OOD@/train50_extra/image-webp/tests/images/gallery2/5_webp_a.webp").unwrap();
    bench(&sel, "webp_lossless_upstream", 30, || {
        let mut dec = image_webp::WebPDecoder::new(Cursor::new(&ll)).unwrap();
        let mut buf = vec![0u8; dec.output_buffer_size().unwrap()];
        dec.read_image(&mut buf).unwrap();
        buf.iter().step_by(97).fold(0u64, |a, &b| a.wrapping_mul(31).wrapping_add(b as u64))
    });
    bench(&sel, "webp_lossy_upstream", 30, || {
        let mut dec = image_webp::WebPDecoder::new(Cursor::new(&lossy)).unwrap();
        let mut buf = vec![0u8; dec.output_buffer_size().unwrap()];
        dec.read_image(&mut buf).unwrap();
        buf.iter().step_by(97).fold(0u64, |a, &b| a.wrapping_mul(31).wrapping_add(b as u64))
    });
}
'''),
    "tiny-skia": dict(
        repo="train_targets/tiny-skia", path="train_targets/tiny-skia", package="tiny-skia",
        crate="tiny_skia", workloads=("aa_fill_1024", "aa_stroke_1024"),
        main=r'''
use tiny_skia::*;
fn main() {
    let sel = selection();
    let mut pb = PathBuilder::new();
    for i in 0..40 {
        let x = (i as f32) * 23.0 + 10.0;
        let y = ((i * 37) % 900) as f32 + 20.0;
        pb.move_to(x, y);
        pb.cubic_to(x + 120.0, y - 80.0, x + 220.0, y + 180.0, x + 310.0, y + 40.0);
        pb.line_to(x + 80.0, y + 150.0);
        pb.close();
    }
    let path = pb.finish().unwrap();
    let mut paint = Paint::default();
    paint.set_color_rgba8(40, 140, 220, 180);
    paint.anti_alias = true;
    let stroke = Stroke { width: 3.5, ..Stroke::default() };
    bench(&sel, "aa_fill_1024", 20, || {
        let mut pm = Pixmap::new(1024, 1024).unwrap();
        pm.fill_path(&path, &paint, FillRule::EvenOdd, Transform::identity(), None);
        pm.data().iter().step_by(257).fold(0u64, |a, &b| a.wrapping_mul(31).wrapping_add(b as u64))
    });
    bench(&sel, "aa_stroke_1024", 15, || {
        let mut pm = Pixmap::new(1024, 1024).unwrap();
        pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        pm.data().iter().step_by(257).fold(0u64, |a, &b| a.wrapping_mul(31).wrapping_add(b as u64))
    });
}
'''),
    "pulldown-cmark": dict(
        repo="train_targets/pulldown-cmark", path="train_targets/pulldown-cmark/pulldown-cmark",
        package="pulldown-cmark", crate="pulldown_cmark",
        workloads=("crdt_render_html", "crdt_parse_all_options"),
        main=r'''
use pulldown_cmark::{html, Options, Parser};
fn main() {
    let sel = selection();
    // The asset of upstream's own html_rendering bench.
    let input = std::fs::read_to_string("@OOD@/train_targets/pulldown-cmark/bench/third_party/xi-editor/crdt.md").unwrap();
    let mut full = Options::empty();
    full.insert(Options::ENABLE_TABLES);
    full.insert(Options::ENABLE_FOOTNOTES);
    full.insert(Options::ENABLE_STRIKETHROUGH);
    full.insert(Options::ENABLE_TASKLISTS);
    full.insert(Options::ENABLE_SMART_PUNCTUATION);
    let mut buf = String::with_capacity(input.len() * 3 / 2);
    bench(&sel, "crdt_render_html", 200, || {
        buf.clear();
        html::push_html(&mut buf, Parser::new_ext(&input, Options::empty()));
        buf.len() as u64 ^ ((buf.as_bytes()[buf.len() / 2] as u64) << 32)
    });
    bench(&sel, "crdt_parse_all_options", 300, || Parser::new_ext(&input, full).count() as u64);
}
'''),
}


def write_if_changed(path, text):
    if not path.is_file() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def project(name):
    spec = SPECS[name]
    proj = BENCH / name / "proj"
    manifest = (
        '[package]\nname = "bench_bin"\nversion = "0.1.0"\nedition = "2021"\n\n'
        f'[dependencies]\n{spec["package"]} = {{ path = "{OOD / spec["path"]}" }}\n\n[workspace]\n'
    )
    write_if_changed(proj / "Cargo.toml", manifest)
    write_if_changed(proj / "src/main.rs", PRELUDE + spec["main"].replace("@OOD@", str(OOD)))
    return proj


def arm_env(name, arm, rustflags, variant=""):
    env = os.environ.copy()
    for key in [k for k in env if k.startswith("PARE_")] + ["RUSTC_WRAPPER"]:
        env.pop(key, None)
    env["CARGO_TARGET_DIR"] = str(arm_dir(name, arm, variant))
    env["RUSTFLAGS"] = rustflags
    env.setdefault("RUSTUP_TOOLCHAIN", "nightly-2026-08-15")
    if arm != "native":
        env.update(
            RUSTC_WRAPPER=str(ROOT / "target/release/pare-rustc"), PARE_ENABLE="1", PARE_MODE="ir",
            PARE_CRATES=SPECS[name]["crate"] + (",bench_bin" if WITH_BIN else ""),
            PARE_ROOT=str(ROOT), PARE_PYTHON=PYTHON)
        if arm == "roundtrip":
            env.update(PARE_ROUNDTRIP="1", PARE_BCE="0")
        elif arm == "x86opt":
            env.update(PARE_X86OPT="1", PARE_STRICT="1")
        else:
            env.update(PARE_STRICT="1")
        # Extra PARE_* switches for an arm, e.g. PARE_BCE=0, come from the caller.
        for item in os.environ.get(f"PARE_BENCH_{arm.upper()}_ENV", "").split():
            key, _, value = item.partition("=")
            env[key] = value
    return env


def report_stats(target):
    """Sum the numeric per-module fields of every pare-ir report in a target dir."""
    stats, fallbacks = {}, []
    for path in sorted(target.rglob("*.pare-ir.json")):
        try:
            modules = json.loads(path.read_text()).get("modules", [])
        except (OSError, ValueError):
            continue
        stats["modules"] = stats.get("modules", 0) + len(modules)
        for module in modules:
            for key, value in module.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    if key.endswith("fallback_reason") and value:
                        fallbacks.append(f"{module.get('member')}: {value}")
                    continue
                stats[key] = stats.get(key, 0) + value
    if fallbacks:
        stats["fallbacks"] = fallbacks
    return stats


def build(name, arm, rustflags, variant=""):
    proj = project(name)
    start = time.perf_counter()
    run = subprocess.run(["cargo", "build", "--release"], cwd=proj,
                         env=arm_env(name, arm, rustflags, variant), capture_output=True, text=True)
    seconds = round(time.perf_counter() - start, 2)
    if run.returncode:
        raise RuntimeError(f"build {name}/{arm} failed:\n{run.stderr[-3000:]}")
    target = arm_dir(name, arm, variant)
    return dict(bin=str(target / "release/bench_bin"), build_s=seconds, rustflags=rustflags,
                stats=report_stats(target) if arm != "native" else {})


def binary(name, arm, variant=""):
    path = arm_dir(name, arm, variant) / "release/bench_bin"
    if not path.is_file():
        raise RuntimeError(f"{path} is not built; run the build subcommand first")
    return path


def parse_lines(text):
    rows = {}
    for line in text.strip().splitlines():
        workload, micros, checksum = line.split()
        rows[workload] = (float(micros), checksum)
    return rows


def callgrind(name, arm, workload, iters, warm, variant=""):
    out = arm_dir(name, arm, variant) / "callgrind" / f"{workload}.out"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    cmd = ["valgrind", "--tool=callgrind", "--dump-instr=yes", "--collect-jumps=yes",
           "--collect-atstart=no", f"--toggle-collect={ROI}", "--compress-strings=no",
           "--compress-pos=no", f"--callgrind-out-file={out}", str(binary(name, arm, variant)), workload,
           str(iters), str(warm)]
    run = subprocess.run(cmd, capture_output=True, text=True)
    if "unhandled instruction bytes" in run.stderr:
        detail = [l.split("== ")[-1] for l in run.stderr.splitlines() if "unhandled" in l or "Illegal" in l]
        raise Unsupported(f"{name}/{arm}/{workload}: " + "; ".join(detail))
    if run.returncode:
        raise RuntimeError(f"valgrind failed on {name}/{arm}/{workload} (rc={run.returncode}): "
                           + run.stderr[-1500:])
    total = None
    with out.open() as stream:
        for line in stream:
            if line.startswith(("totals:", "summary:")):
                total = int(line.split()[1])
    if total is None:
        raise RuntimeError(f"no totals line in {out}")
    return dict(ir=total, checksum=parse_lines(run.stdout)[workload][1], out=str(out))


def cmd_build(args, result):
    for name in args.crates:
        for arm in args.arms:
            row = build(name, arm, args.rustflags)
            result.setdefault(name, {})[arm] = row
            print(f"{name:16s} {arm:10s} build={row['build_s']:7.2f}s stats={row['stats']}", flush=True)


def measure_ir(args, name, variant):
    workloads = {}
    for workload in SPECS[name]["workloads"]:
        rows = {arm: callgrind(name, arm, workload, args.ir_iters, args.ir_warm, variant)
                for arm in args.arms}
        if len({row["checksum"] for row in rows.values()}) != 1:
            raise AssertionError(f"checksum mismatch on {name}/{workload}: {rows}")
        base = rows.get("native")
        for row in rows.values():
            if base:
                row["delta_vs_native_pct"] = round(100.0 * (row["ir"] - base["ir"]) / base["ir"], 4)
            if "roundtrip" in rows:
                rt = rows["roundtrip"]["ir"]
                row["delta_vs_roundtrip_pct"] = round(100.0 * (row["ir"] - rt) / rt, 4)
        workloads[workload] = dict(iters=args.ir_iters, warm=args.ir_warm, arms=rows)
    return workloads


def cmd_ir(args, result):
    for name in args.crates:
        variant, flags, reason = "", args.rustflags, None
        try:
            workloads = measure_ir(args, name, variant)
        except Unsupported as exc:
            if not args.valgrind_fallback:
                raise
            # Every arm of this crate is rebuilt, so the arms stay comparable.
            variant, flags, reason = VG, f"{args.rustflags} {args.valgrind_fallback}", str(exc)
            print(f"{name}: valgrind cannot decode the default build ({reason}); "
                  f"measuring every arm rebuilt with RUSTFLAGS=\"{flags}\"", flush=True)
            for arm in args.arms:
                build(name, arm, flags, variant)
            workloads = measure_ir(args, name, variant)
        result[name] = dict(rustflags=flags, variant=variant, valgrind_fallback_reason=reason,
                            workloads=workloads)
        for workload, data in workloads.items():
            rows = data["arms"]
            print(f"{name:16s} {workload:26s} " + " ".join(
                f"{arm}={row['ir']}" + (f" ({row['delta_vs_native_pct']:+.3f}%)"
                                        if "native" in rows and arm != "native" else "")
                for arm, row in rows.items()), flush=True)


def spread(values):
    ordered = sorted(values)
    return ordered[(3 * len(ordered)) // 4] - ordered[len(ordered) // 4]


def cmd_wall(args, result):
    for name in args.crates:
        bins = {arm: binary(name, arm) for arm in args.arms}
        samples = {}
        for index in range(args.rounds):
            # ABC, CBA, ABC, ... so each arm runs early and late equally often.
            order = args.arms if index % 2 == 0 else args.arms[::-1]
            run = {arm: parse_lines(subprocess.check_output(
                ["taskset", "-c", str(args.cpu_core), str(bins[arm])], text=True)) for arm in order}
            for workload in SPECS[name]["workloads"]:
                if len({run[arm][workload][1] for arm in order}) != 1:
                    raise AssertionError(f"checksum mismatch on {name}/{workload}: {run}")
                for arm in order:
                    samples.setdefault(workload, {}).setdefault(arm, []).append(run[arm][workload][0])
        for workload, per_arm in samples.items():
            row = {arm + "_us": round(statistics.median(v), 3) for arm, v in per_arm.items()}
            for arm in args.arms:
                for base in ("native", "roundtrip"):
                    if base in per_arm and arm not in ("native", base):
                        ratios = [b / a for b, a in zip(per_arm[base], per_arm[arm])]
                        row[f"{arm}_vs_{base}"] = round(statistics.median(ratios), 4)
                        row[f"{arm}_vs_{base}_iqr"] = round(spread(ratios), 4)
            row["rounds"] = args.rounds
            result.setdefault(name, {})[workload] = row
            print(f"{name:16s} {workload:26s} {row}", flush=True)


def cmd_census(args, result):
    """Dynamic weight of memory-aware rewrite classes in the native arm (needs `ir` first)."""
    sys.path.insert(0, str(ROOT / "tools"))
    from pare_x86opt.census import MODELS, census

    for name in args.crates:
        variant = VG if (arm_dir(name, "native", VG) / "callgrind").is_dir() else ""
        for workload in SPECS[name]["workloads"]:
            profile = arm_dir(name, "native", variant) / "callgrind" / f"{workload}.out"
            row = census(binary(name, "native", variant), profile)
            result.setdefault(name, {})[workload] = row
            total = row["total_ir"]
            print(f"{name}/{workload}: total={total} in_binary={row['binary_ir']} "
                  + " ".join(f"{k}={100 * v / total:.2f}%" for k, v in sorted(row["context"].items())),
                  flush=True)
            for model in MODELS:
                groups = {}
                for key, value in row["classes"][model].items():
                    short = ".".join(key.split(".")[:2])
                    groups[short] = groups.get(short, 0) + value
                print(f"   {model}: " + " ".join(f"{k}={100 * v / total:.3f}%"
                                               for k, v in sorted(groups.items())), flush=True)


def cmd_status(args, result):
    dirty = False
    for name in args.crates:
        repo = OOD / SPECS[name]["repo"]
        lines = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).splitlines()
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        result[name] = dict(repo=str(repo), head=head, dirty_files=len(lines))
        dirty |= bool(lines)
        print(f"{name:16s} {head[:12]} dirty={len(lines)}", flush=True)
    if dirty:
        raise SystemExit("upstream repository is dirty")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "ir", "wall", "status", "census"))
    parser.add_argument("--crates", default=",".join(SPECS))
    parser.add_argument("--arms", default="native")
    parser.add_argument("--out")
    parser.add_argument("--rustflags", default="-C target-cpu=native")
    parser.add_argument("--valgrind-fallback", default="-C target-feature=-gfni,-avxvnni",
                        help="flags appended, for `ir` only, to a crate that valgrind cannot decode; "
                             "empty to fail instead")
    parser.add_argument("--with-bench-crate", action="store_true",
                        help="also pass the bench binary's own codegen units to Pare (PARE_CRATES)")
    parser.add_argument("--ir-iters", type=int, default=2)
    parser.add_argument("--ir-warm", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--cpu-core", type=int, default=0)
    args = parser.parse_args()
    args.crates = [c for c in args.crates.split(",") if c]
    args.arms = [a for a in args.arms.split(",") if a]
    unknown = [c for c in args.crates if c not in SPECS] + [a for a in args.arms if a not in ARMS]
    if unknown:
        parser.error(f"unknown crate or arm: {unknown}")
    global WITH_BIN
    WITH_BIN = args.with_bench_crate
    result = {}
    try:
        dict(build=cmd_build, ir=cmd_ir, wall=cmd_wall, status=cmd_status,
             census=cmd_census)[args.command](args, result)
    finally:
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(dict(
                schema="pare.x86opt.bench.v1", command=args.command, arms=args.arms,
                rustflags=args.rustflags, with_bench_crate=WITH_BIN, results=result), indent=2))


if __name__ == "__main__":
    main()
