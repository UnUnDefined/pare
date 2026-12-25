#!/usr/bin/env python3
"""From how many turns on is a kernel faster than what LLVM makes of the same formula? Measured, on this processor.

LLVM vectorizes many of these loops by itself, and for simple formulas it does it as well as the kernels here, or better.
A correct kernel that makes a program slower is of no use. So `least` writes a plain Rust loop for each formula, over
slices that cannot overlap, which is the best case for LLVM. (Except where a turn also reads the element of the next one.
There LLVM would carry the element over in a register, and that is a loop that the plugin does not know. So these loops get
plain pointers.) The loops are compiled twice, by rustc alone and with the
plugin and a plan that has all kernels, so that the checks in front of a kernel and the turns left over are in the
time. Every program is linked with its functions in three orders. The answer for a kernel is the smallest tested number
of turns from which it wins by GAIN at every tested number, or None.

Results are kept in target/pare-x86-pixel/profit by a key over the formula, the code, the processor, rustc and all files that have a say:
this one, bench.py with the flags, and the source of the plugin, whose checks in front of a kernel are part of the time."""
import hashlib
import json
import platform
import re
import statistics
import tempfile
from pathlib import Path

from pare_opt_pixel import bench, planner, refit
from pare_x86_core import cache

TURNS = (16, 24, 32, 48, 64, 96, 128, 200, 256, 500, 1000, 4000)
GAIN = 1.05
ORDERS = 3
CACHE = bench.OUT / "profit"
RUST = {"u8": "u8", "i16": "i16"}

HEAD = "#![crate_type = \"rlib\"]\n#![allow(unused_parens)]\n"
MAIN = """use std::{hint::black_box, time::Instant};
trait Any { fn any(x: u64) -> Self; fn number(&self) -> u64; }
impl Any for u8 { fn any(x: u64) -> u8 { x as u8 } fn number(&self) -> u64 { *self as u64 } }
impl Any for i16 { fn any(x: u64) -> i16 { x as i16 } fn number(&self) -> u64 { *self as u16 as u64 } }
fn some<T: Any>(n: usize) -> Vec<T> { let mut x = 88172645463325252u64; (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; T::any(x >> 24) }).collect() }
fn mix<T: Any>(h: u64, v: &[T]) -> u64 { v.iter().fold(h, |h, x| (h ^ x.number()).wrapping_mul(0x100000001b3)) }
fn time(k: usize, n: usize, mut f: impl FnMut()) {
    let (rounds, mut best) = (1 + 16384 / n, u128::MAX);
    for _ in 0..50 { let t = Instant::now(); for _ in 0..rounds { f(); } best = best.min(t.elapsed().as_nanos()); }
    println!("{k} {n} {}", best as f64 / rounds as f64);
}
fn main() {
"""


def rust(f, wide):
    """A form as a Rust expression"""
    def atom(a):
        if isinstance(a, refit.Var):
            return f"*s{a.group}.add(i * S{a.group} + {a.at}) as {wide}"
        if isinstance(a, refit.Clamp):
            return f"{rust(a.form, wide)}.max({a.lo}).min({a.hi})"
        if a.d & a.d - 1:
            return f"{rust(a.form, wide)} / {a.d}" if a.form.span[0] >= 0 else f"{rust(a.form, wide)}.div_euclid({a.d})"
        return f"{rust(a.form, wide)} >> {a.d.bit_length() - 1}"
    parts = [f"({atom(a)})" if k == 1 else f"({atom(a)}) * ({k})" for a, k in f.terms]
    return "(" + " + ".join([*parts, *([f"({f.c}{wide})"] if f.c or not parts else [])]) + ")"


def largest(f):
    lo, hi = f.span
    return max([-lo, hi, *(abs(k) for _, k in f.terms), *(largest(a.form) for a, _ in f.terms if not isinstance(a, refit.Var))])


def program(kernels):
    """(library, program): one loop per kernel, and what times them"""
    lib, main = [HEAD], [MAIN]
    for j, k in enumerate(kernels):
        wide = "i32" if max(largest(f) for _, f in k.outputs) < 1 << 31 else "i64"
        near = any(s.step == 1 and s.at != (0,) for s in k.sources)
        steps = "".join(f"    const S{g}: usize = {s.step};\n" for g, s in enumerate(k.sources))
        of = ("*const {}", "*mut {}") if near else ("&[{}]", "&mut [{}]")
        args = [f"s{g}: {of[0].format(RUST[s.kind])}" for g, s in enumerate(k.sources)] + [f"t{g}: {of[1].format(RUST[t.kind])}" for g, t in enumerate(k.targets)]
        if not near:
            steps += "".join(f"    let s{g} = s{g}.as_ptr();\n" for g in range(len(k.sources))) + "".join(f"    let t{g} = t{g}.as_mut_ptr();\n" for g in range(len(k.targets)))
        # First all formulas, then all writes, as a loop over pixels does
        body = [f"let v{g}_{i} = {rust(f, wide)};" for (g, i), f in k.outputs] + [f"*t{g}.add(i * {k.targets[g].step} + {i}) = v{g}_{i} as {RUST[k.targets[g].kind]};" for (g, i), _ in k.outputs]
        lib.append(f"#[no_mangle] #[inline(never)] pub unsafe fn loop_{j}(n: usize, {', '.join(args)}) {{\n{steps}    for i in 0..n {{\n        " + "\n        ".join(body) + "\n    }\n}\n")
        most = max(TURNS)
        main += [f"    let s{g}: Vec<{RUST[s.kind]}> = some({most * s.step + s.at[-1] + 1});\n" for g, s in enumerate(k.sources)]
        main += [f"    let mut t{g}: Vec<{RUST[t.kind]}> = some({most * t.step});\n" for g, t in enumerate(k.targets)]
        call = ", ".join([f"black_box({'&' * (not near)}s{g}{'.as_ptr()' * near})" for g in range(len(k.sources))] + [f"black_box({'&mut ' * (not near)}t{g}{'.as_mut_ptr()' * near})" for g in range(len(k.targets))])
        main.append(f"    for n in {list(TURNS)} {{ time({j}, n, || unsafe {{ loops::loop_{j}(black_box(n), {call}) }}); }}\n")
        main.append(f"    println!(\"{j} 0 {{}}\", " + "".join("mix(" for _ in k.targets) + "7" + "".join(f", &t{g})" for g in range(len(k.targets))) + ");\n")
    return "".join(lib), "".join([*main, "}\n"])


def measure(entries, cpu):
    """[{"turns": {n: (ns by LLVM, ns with the kernel)}, "least": n or None, "why": ...}] for entries of a plan"""
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="work-", dir=CACHE) as folder:
        return measured(entries, cpu, Path(folder))


def measured(entries, cpu, folder):
    lib, main = program([refit.parse_kernel(e["formula"]) for e in entries])
    (folder / "loops.rs").write_text(lib)
    (folder / "main.rs").write_text(main)
    (folder / "plan.json").write_text(json.dumps({"version": 1, "kernels": entries}))
    log, paths = folder / "log.jsonl", {}
    for arm in ("plain", "kernel"):
        (folder / arm).mkdir()
        flags, env = ([f"-Zllvm-plugins={planner.plugin()}"], {"PARE_PIXEL_PLAN": str(folder / "plan.json"), "PARE_PIXEL_LOG": str(log)}) if arm == "kernel" else ([], {})
        bench.rustc(folder / "loops.rs", folder / arm / "libloops.rlib", *flags, cpu=cpu, env=env)
        for o in range(ORDERS):
            paths[arm, o] = bench.rustc(folder / "main.rs", folder / arm / f"main{o}", "--extern", f"loops={folder / arm / 'libloops.rlib'}", f"-Clink-arg=-Wl,--shuffle-sections=.text*={o + 1}", cpu=cpu)
    # offerPixels logs pixelName(Asm). Check which kernel actually ran in each generated loop.
    expected = {f"loop_{i}": (i, "evis_pixel_" + hashlib.sha256(e["asm"].encode()).hexdigest()[:16]) for i, e in enumerate(entries)}
    has = set()
    for row in planner.read(log):
        if row["action"] == "lowered" and row["function"] in expected:
            i, kernel = expected[row["function"]]
            if row["id"] == kernel:
                has.add(i)
    best, results = {}, {}
    for _ in range(3):
        for (arm, o), p in paths.items():
            for line in bench.pinned(p).splitlines():
                j, n, x = line.split()
                if n == "0":
                    assert results.setdefault(j, x) == x, f"different results: {entries[int(j)]['formula']}"
                else:
                    at = int(j), int(n), arm, o
                    best[at] = min(best.get(at, 1e18), float(x))
    out = []
    for j in range(len(entries)):
        rows = {n: tuple(statistics.median(best[j, n, arm, o] for o in range(ORDERS)) for arm in ("plain", "kernel")) for n in TURNS}
        least = None
        for n in reversed(TURNS):
            if rows[n][0] < GAIN * rows[n][1]:
                break
            least = n
        out.append({"formula": entries[j]["formula"], "cpu": cpu, "turns": rows, "least": least if j in has else None,
                    "why": "the plain loop for this formula did not get the kernel, so nothing was measured" if j not in has else None if least else "LLVM's own code is as fast"})
    return out


def processor():
    m = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
    return m[1] if m else f"{platform.machine()} without a name"


def files():
    """One hash over all files that have a say in a measurement"""
    plugin = bench.ROOT / "llvm-plugin"
    return hashlib.sha256(b"".join(hashlib.sha256(f.read_bytes()).digest() for f in (Path(__file__), Path(bench.__file__), plugin / "evis/evis_vec_pixel.cpp", plugin / "build_evis.sh"))).hexdigest()


def known(path):
    """What was measured before, or None. The first part of a file is nothing."""
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return None


def least(entries, cpu):
    """{formula: record of `measure`}, from the cache where it is there"""
    tag = f"{cpu} {processor()} {bench.run(['rustc', '-V']).stdout}{files()}"
    file = {e["formula"]: CACHE / f"{hashlib.sha256(chr(10).join([tag, e['formula'], e['asm']]).encode()).hexdigest()}.json" for e in entries}
    out = {t: known(f) for t, f in file.items()}
    new = [e for e in entries if out[e["formula"]] is None]
    for e, r in zip(new, measure(new, cpu) if new else []):
        text = json.dumps(r, indent=1)
        cache.publish(file[e["formula"]], text.encode())
        out[e["formula"]] = json.loads(text)
    return out
