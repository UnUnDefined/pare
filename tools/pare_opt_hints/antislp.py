#!/usr/bin/env python3
"""What is it worth to keep LLVM from packing 64-bit multiplications? Real crates, with libpare_hints.so doing only that.

    python3 -B tools/pare_opt_hints/antislp.py export                 the sources, once
    python3 -B tools/pare_opt_hints/antislp.py build SPLIT ARM        SPLIT: train or val, ARM: native, idle, antislp or words. Builds may run side by side
    python3 -B tools/pare_opt_hints/antislp.py streams [ARM ...]      hashers that are fed piece by piece, which no workload does: builds, checks and times them
    python3 -B tools/pare_opt_hints/antislp.py tests CRATE ...        the crate's own tests, native and antislp
    python3 -B tools/pare_opt_hints/antislp.py found                  what the plugin saw and did, function by function
    python3 -B tools/pare_opt_hints/antislp.py check SPLIT            every workload has to compute what is recorded
    python3 -B tools/pare_opt_hints/antislp.py time WORKLOAD ... [--layouts 10] [--rounds 12] [--against native]
    python3 -B tools/pare_opt_hints/antislp.py code [SPLIT ...]       which functions have other machine code than in the build `idle`, and their multiplications
    python3 -B tools/pare_opt_hints/antislp.py entries LOG ... [--into PLAN] [-o OUT]    what libevis.so decided by its trials, as stage3_anti_slp of a plan

All functions start at a multiple of 64 bytes, and every program is linked in several random orders (layouts.py). Runs are pinned to CPU 0,
so `time` waits for any other one to end.
"""
import argparse
import collections
import fcntl
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools/pare_bench")]
import corpus  # noqa: E402
import runtime_bench as rb  # noqa: E402
from pare_opt_hints import bench_hints as b, build, layouts  # noqa: E402

b.OUT = ROOT / "target/pare-opt-hints/antislp"
b.FLAGS = [*rb.FLAGS.split(), "-Cllvm-args=-align-all-functions=6", "-Clink-arg=-Wl,-z,relro"]


def found(split):
    path = b.where(split) / "antislp/antislp.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


# What a line of either plugin says. The older one knows of 64 bits only and has no name for its reason.
SEEN = ("packed_64", "packed_32", "loop_carried_32", "floats", "others", "crossings", "veto_reason")
WIDTHS = {"64-bit products without a vector instruction": 64, "32-bit products in a chain around a loop": 32}  # AntiSlpVeto::better


def seen(row):
    old = {"packed_64": row.get("multiplications", 0), "packed_32": 0, "loop_carried_32": False, "crossings": 0, "veto_reason": ""}
    return {k: row.get(k, old.get(k, 0)) for k in SEEN}


def trials(paths):
    """The lines about SLP in logs of libevis.so, which also has lines of other engines."""
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if '"pare.antislp.v1"' in line:
                yield json.loads(line)


def entries(rows):
    """(entries of stage3_anti_slp, {function: why there is none}). One for each function that the plugin, by its own trial, compiled without the SLP pass.

    They hold for the very IR that was tried, by its fingerprint right in front of that pass. A compiler that finds the same IR leaves the pass out
    without another trial. If it finds other IR the entry says nothing, except that `widths` allows the trial for 32 bits. There is nothing to
    prove: a pass that may be left out is left out."""
    out, no = {}, {}
    for r in rows:
        width = WIDTHS.get(r.get("veto_reason"))
        if r.get("entry") or not width:
            continue
        if not re.fullmatch("[0-9a-f]{64}", r.get("ir_sha256", "")):
            no[r["function"]] = "the log has no fingerprint"
            continue
        e = {"function": r["function"], "hook": "vectorizer_start", "ir_sha256": r["ir_sha256"], "header": -1, "widths": [width], "mode": f"suppress_{width}",
             "proof": "trial:anti_slp_v2 " + " ".join(f"{k}={int(v)}" for k, v in seen(r).items() if k != "veto_reason")}
        if out.setdefault(r["function"], e) != e:  # the plugin takes the first entry for a name, so none may be there twice
            no[r["function"]] = "compiled more than once, and not from the same IR"
    kept = [out[f] for f in sorted(out) if f not in no]
    return [{"id": f"slp_{i:04}", **e} for i, e in enumerate(kept, 1)], no


def into(plan, made):
    """The plan with these entries in place of those that it had for the same functions, sealed anew."""
    from evis_opt import plan_schema
    names = {e["function"] for e in made}
    sections = {s: plan[s] for s in plan_schema.SECTIONS}
    rest = [e for e in plan["stage3_anti_slp"] if e["function"] not in names]
    sections["stage3_anti_slp"] = [{**e, "id": f"slp_{i:04}"} for i, e in enumerate([*rest, *made], 1)]
    return plan_schema.build_plan(sections, plan["digests"]["vec_source"], plan["digests"]["seq_kernels"])


def write_entries(logs, plan, out):
    made, no = entries(trials(logs))
    if plan:
        from evis_opt import plan_schema
        done = into(json.loads(Path(plan).read_text()), made)
        plan_schema.write_plan(out or plan, done)
    else:
        text = json.dumps({"stage3_anti_slp": made}, indent=1) + "\n"
        Path(out).write_text(text) if out else print(text, end="")
    for f, why in sorted(no.items()):
        print(f"no entry for {f}: {why}", file=sys.stderr)


def functions(binary):
    """{symbol: machine code without addresses}. Names that occur twice are put together."""
    text = subprocess.run(["objdump", "-d", "--no-show-raw-insn", "--no-addresses", binary], capture_output=True, text=True, check=True).stdout
    out = collections.defaultdict(list)
    for name, body in re.findall(r"^<([^\n]+)>:\n(.*?)(?=^<|^Disassembly|\Z)", text, re.M | re.S):
        body = re.sub(r"\s+#.*|-?0x[0-9a-f]+(?=\(%rip\))|(?<=\t)nop\w* .*|(?<=\t)xchg +%ax,%ax", "", body)
        out[name].append(re.sub(r"[0-9a-f]+ (?=<)", "", body))  # where a jump goes, by name and distance
    return {k: "\n".join(sorted(v)) for k, v in out.items()}


def multiplications(body):
    return dict(collections.Counter(re.findall(r"\t(v?pmuludq|v?pmuldq|v?pmulld|imul|mulx?)\b", body)))


def lock():
    f = open(b.OUT / "time.lock", "w")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


# Every hasher gets the same bytes in pieces of 1021, so it is always in the middle of a block.
STREAMS = {
    "seahash_stream": ("seahash = \"=4.1.0\"", "let mut h = seahash::SeaHasher::new(); for p in d.chunks(1021) { h.write(p); } h.finish()"),
    "seahash_once": ("", "d.chunks(1021).fold(0, |t: u64, p| t.wrapping_mul(3) ^ seahash::hash(p))"),
    "xxh64_stream": ("xxhash-rust = { version = \"=0.8.21\", features = [\"xxh64\", \"xxh32\"] }", "let mut h = xxhash_rust::xxh64::Xxh64::new(7); for p in d.chunks(1021) { h.update(p); } h.digest()"),
    "xxh64_once": ("", "d.chunks(1021).fold(0, |t, p| t ^ xxhash_rust::xxh64::xxh64(p, 7))"),
    "xxh32_once": ("", "d.chunks(1021).fold(0, |t, p| t ^ xxhash_rust::xxh32::xxh32(p, 7) as u64)"),
    "twox_stream": ("twox-hash = \"=1.6.3\"", "let mut h = twox_hash::XxHash64::with_seed(7); for p in d.chunks(1021) { h.write(p); } h.finish()"),
    "metro64_stream": ("metrohash = \"=1.0.7\"", "let mut h = metrohash::MetroHash64::with_seed(7); for p in d.chunks(1021) { h.write(p); } h.finish()"),
    "metro128_stream": ("", "let mut h = metrohash::MetroHash128::with_seed(7); for p in d.chunks(1021) { h.write(p); } h.finish()"),
}


def streams(arms, orders, rounds):
    work = b.where("streams")
    (work / "bin/src").mkdir(parents=True, exist_ok=True)
    (work / "bin/Cargo.toml").write_text('[package]\nname = "workloads"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\n' + "".join(f"{d}\n" for d, _ in STREAMS.values() if d)
                                         + "[profile.release]\ndebug = 1\ncodegen-units = 1\n[workspace]\n")
    (work / "bin/src/main.rs").write_text("use std::hash::Hasher;\nuse std::hint::black_box;\n" + "".join(f"#[inline(never)] fn work_{n}(d: &[u8]) -> u64 {{ {c} }}\n" for n, (_, c) in STREAMS.items())
                                          + """fn main() { let name = std::env::args().nth(1).unwrap(); let mut x = 1u64; let d: Vec<u8> = (0..1 << 18).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }).collect();
    let f: fn(&[u8]) -> u64 = match name.as_str() { """ + " ".join(f'"{n}" => work_{n},' for n in STREAMS) + """ _ => panic!() };
    let r = black_box(f)(black_box(&d)); let t = std::time::Instant::now(); let s = black_box(f)(black_box(&d)); let t = t.elapsed().as_nanos(); assert_eq!(r, s); println!("{name} {r}"); eprintln!("{t}"); }\n""")
    for arm in arms:
        r = b.cargo(work / "bin", arm, work / arm, work / f"target-{arm}")
        if r.returncode:
            raise SystemExit(f"streams {arm}: build failed\n{r.stderr[-3000:]}")
    programs = {a: b.binary("streams", a) for a in arms}
    for a in arms[1:]:
        said = work / a / "antislp.jsonl"
        for x in map(json.loads, said.read_text().splitlines() if said.exists() else ()):
            print(a, x["what"], seen(x), x["function"])
    expected = {n: layouts.run(programs[arms[0]], n, "")[0] for n in STREAMS}  # measure() stops if another arm says something else
    alone = lock()
    b.save("streams", "layouts", layouts.measure(programs, "", list(STREAMS), orders, rounds, work / "layouts", expected))
    alone.close()


def own_tests(crate):
    base, out = b.OUT / "tests" / crate, {}
    shutil.rmtree(base, ignore_errors=True)
    rb.export(crate, base / "src")
    repo = corpus.ROOT / corpus.CRATES[crate]["dir"]
    if not (base / "src/Cargo.lock").exists() and (repo / "Cargo.lock").exists():
        shutil.copy(repo / "Cargo.lock", base / "src/Cargo.lock")
    features = sorted({f for p in corpus.CRATES[crate]["packages"] for f in p.get("options", {}).get("features", ())})
    for arm in ("native", "antislp"):
        r = b.cargo(base / "src", arm, base / arm, base / f"target-{arm}", None, ("test", "--release", "--no-fail-fast", *(["--features", ",".join(features)] if features else [])), 1, ["-Ctarget-cpu=x86-64-v3", "--cap-lints", "allow"])
        said = sorted(re.findall(r"^test (.+?) \.\.\. (\w+)", r.stdout, re.M))
        out[arm] = (r.returncode, said)
        if not said:
            print(r.stderr[-1500:])
    log = base / "antislp/antislp.jsonl"
    hit = sum('"without SLP"' in x for x in log.read_text().splitlines()) if log.exists() else 0
    same = out["native"] == out["antislp"] and bool(out["native"][1])
    print(f"{crate}: exit codes {out['native'][0]} and {out['antislp'][0]}, {sum(x == 'ok' for _, x in out['antislp'][1])} of {len(out['antislp'][1])} tests pass, the same as native: {same}. Functions without SLP in the build of the tests: {hit}. Failing in both: {[n for n, x in out['native'][1] if x == 'FAILED' and (n, x) in out['antislp'][1]] or 'none'}", flush=True)
    return not same


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("export", "build", "found", "check", "time", "code", "streams", "tests", "entries"))
    p.add_argument("what", nargs="*")
    p.add_argument("--layouts", type=int, default=10)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--against", default="native")
    p.add_argument("--arm", action="append")
    p.add_argument("--into", metavar="PLAN", help="entries: put them into this evis.plan.v1")
    p.add_argument("-o", metavar="OUT", help="entries: the file to write")
    a = p.parse_args(argv)
    build.isolate()
    if a.command == "entries":
        write_entries(a.what, a.into, a.o)
    elif a.command == "export":
        for s in corpus.SPLITS:
            b.export(s)
    elif a.command == "build":
        b.build_arm(*a.what)
    elif a.command == "found":
        for s in corpus.SPLITS:
            for r in found(s):
                print(s, r["what"], seen(r), r["function"])
    elif a.command == "check":
        return bool(b.check(a.what[0], ["native", *(a.arm or ["antislp"])], None))
    elif a.command == "streams":
        streams(a.what or ["native", "antislp"], a.layouts, a.rounds)
    elif a.command == "tests":
        return any([own_tests(c) for c in a.what])
    elif a.command == "time":
        alone = lock()
        for s in corpus.SPLITS:
            names = [w for w in b.names(s, None) if w in a.what]
            if names:
                b.save(s, "layouts", layouts.measure({x: b.binary(s, x) for x in (a.against, *(a.arm or ["antislp"]))}, b.where(s) / "src", names, a.layouts, a.rounds, b.where(s) / f"layouts-{names[0]}"))
    else:
        for s in a.what or corpus.SPLITS:
            hit = {r["function"] for r in found(s) if r["what"] == "without SLP"}
            old, new = (functions(b.binary(s, arm)) for arm in ("idle", "antislp"))
            other = {f for f in old.keys() | new.keys() if old.get(f) != new.get(f)}
            print(f"{s}: {len(old)} functions, {len(other)} with other machine code, {len(hit)} left without SLP, {len(other - hit)} differ for no reason that the plugin gave")
            for f in sorted(other | hit):
                print(f"  {multiplications(old.get(f, ''))} -> {multiplications(new.get(f, ''))}  {f}" + ("" if f in hit else "  NOT ASKED FOR"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
