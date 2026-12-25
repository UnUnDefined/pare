#!/usr/bin/env python3
"""C and C++ programs, compiled by gcc, clang and clang + Pare: same results, and how long they take.

    python3 -B tools/pare_clang/bench_c.py build [file ...]   objects of all arms, and what Pare did (needs no quiet machine)
    python3 -B tools/pare_clang/bench_c.py laws [file ...]    what layer 1 proves about every loop of these files
    python3 -B tools/pare_clang/bench_c.py hints [file ...]   how many facts libpare_hints.so could use
    python3 -B tools/pare_clang/bench_c.py time [seeds]       links every arm with shuffled functions, once per seed, and times it on CPU 0
    python3 -B tools/pare_clang/bench_c.py table              the tables of the report, from what the others wrote to target/pare-clang/bench

The functions in workloads/ were written for this benchmark by somebody who knew the kernels, so their mean says what Pare can do
where it applies and not how often it applies. That is what the libraries (fetch_sources.sh) are for: nobody wrote those for Pare.
"""
import ctypes
import functools
import json
import math
import os
import random
import shutil
import statistics
import struct
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_clang import driver  # noqa: E402
from pare_x86_core import cache  # noqa: E402

OUT = driver.OUT / "bench"
HERE = Path(__file__).resolve().parent / "workloads"
OWN = ("hex.c", "json.c", "csv.c", "http.c", "utf8.c", "bignum.c", "crc32c.c", "crc32.c", "adler32.c", "base64.c", "image.c", "stream.c", "fir.c", "vectors.cpp")
LIBRARIES = ("jsmn.c", "cJSON.c", "miniz.c", "lodepng.cpp", "aes.c")
DEFINES = ("-DMINIZ_NO_ZLIB_COMPATIBLE_NAMES",)

FLAGS = driver.FLAGS
ARMS = {  # name -> (compiler, flags)
    "gcc": ("gcc", ()), "gcc avx2": ("gcc", ("-mavx2",)), "gcc same": ("gcc", FLAGS),
    "clang": ("clang", ()), "clang avx2": ("clang", ("-mavx2",)), "clang same": ("clang", FLAGS),
    "by hand": ("clang", FLAGS), "control": ("plain", FLAGS), "pare": ("pare", FLAGS), "pare scans": ("scans", FLAGS)}
BASELINES = [a for a, (c, _) in ARMS.items() if c in ("gcc", "clang") and a != "by hand"]
BY_HAND = ("image.c", "stream.c", "vectors.cpp")  # in the arm `by hand` by_hand.cpp takes the place of these. The rest of it is `clang same`

GROUPS = {  # decided before anything was measured
    "a kernel exists": ("hex_encode", "hex_decode", "bn_addmul_1", "bn_mul", "crc32c"),
    "a scan kernel exists": ("json_strings", "csv_fields", "http_headers", "utf8_valid"),
    "missing noalias": ("image_adjust", "image_blend", "image_gray", "xor_stream", "vec_invert", "vec_blend", "str_lower"),
    "nothing expected": ("bn_add_n", "crc32", "adler32", "base64_encode", "fir_filter", "ring_write"),
    "libraries": ("jsmn", "cJSON", "miniz_deflate", "miniz_inflate", "lodepng_encode", "lodepng_decode", "aes_ctr")}

TOUCHED = (*GROUPS["missing noalias"], "ring_write")  # what by_hand.cpp has


# -- inputs -----------------------------------------------------------------------------------------------------------------

WORDS = "the of and to in is that for it as was with be by on not he his but at are this have from or had an they which one you were her all she there would their we him been has when who will no more if out so said what up its about into than them can only other new some could time these two may then do first any my now such like our over man me even most made after also did many before must through years where much your way well down should because each just those people how too little state good very make world still own see men work long get here between both life being under never day same another know while last might us great old year off come since against go came right used take three".split()


def text(r, n):
    out, size = [], 0
    while size < n:
        out.append(r.choice(WORDS))
        size += len(out[-1]) + 1
    return " ".join(out)[:n]


def json_text(r, n):
    def record(k):
        note = text(r, r.randrange(10, 160)).replace("time", 'time\\n').replace("world", 'the \\"world\\"')
        return f'{{"id":{k},"name":"{text(r, 14)}","email":"{r.choice(WORDS)}.{r.choice(WORDS)}@example.com","active":{r.choice(["true", "false"])},"score":{r.random() * 100:.3f},"tags":["{r.choice(WORDS)}","{r.choice(WORDS)}"],"note":"{note}"}}'
    out, k = [], 0
    while sum(map(len, out[-1:])) + sum(map(len, out[:-1])) + len(out) < n:
        out.append(record(k))
        k += 1
    return "[" + ",\n".join(out) + "]"


def csv_text(r, n):
    out = ""
    while len(out) < n:
        out += ",".join([str(r.randrange(10 ** 6)), text(r, r.randrange(4, 30)), '"' + text(r, r.randrange(10, 60)).replace("world", 'a ""world""') + '"', f"{r.random():.4f}", text(r, 9)]) + "\r\n"
    return out


HEADERS = [("Host", "www.example.com"), ("User-Agent", "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"), ("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"),
           ("Accept-Language", "en-US,en;q=0.5"), ("Accept-Encoding", "gzip, deflate, br, zstd"), ("Referer", "https://www.example.com/a/rather/long/path/index.html?query=something"), ("Connection", "keep-alive"),
           ("Cookie", "session=9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08; theme=dark; consent=yes"), ("Upgrade-Insecure-Requests", "1"), ("If-None-Match", '"33a64df551425fcc55e4d42a148795d9f25f89d4"'), ("Cache-Control", "max-age=0")]


def png(r, w, h):
    """A PNG that uses all five filters, made without the libraries under test."""
    pixel = lambda x, y: bytes(((x * 2 + r.randrange(3)) & 255, (y * 2) & 255, (x + y + r.randrange(5)) & 255, 255))  # noqa: E731
    rows, before, raw = [b"".join(pixel(x, y) for x in range(w)) for y in range(h)], bytes(4 * w), b""
    for y, row in enumerate(rows):
        f, line = y % 5, bytearray()
        for i, v in enumerate(row):
            a, b, c = row[i - 4] if i >= 4 else 0, before[i], before[i - 4] if i >= 4 else 0
            p = a + b - c
            paeth = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - c), 2, c))[2]
            line.append((v - (0, a, b, (a + b) // 2, paeth)[f]) & 255)
        raw, before = raw + bytes([f]) + line, row
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))  # noqa: E731
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""), b"".join(rows)


@functools.lru_cache(None)
def inputs():
    """(workload, size name) -> bytes. The same on every machine. `large` fits in the L2 cache, `small` is one record of the kind that programs meet."""
    r = random.Random(7)
    large, small = r.randbytes(16384), r.randbytes(32)
    out = {}

    def put(name, big, little=None):
        out[name, "large"] = big
        if little is not None:
            out[name, "small"] = little
    for name in ("hex_encode", "base64_encode", "crc32c", "crc32", "adler32", "xor_stream", "vec_invert", "vec_blend", "bn_addmul_1", "bn_add_n", "ring_write"):
        put(name, large, small if name not in ("vec_blend", "bn_add_n") else small * 2)
    put("hex_decode", large[:8192].hex().encode(), small.hex().encode())
    put("bn_mul", large[:512], small * 2)  # 2048 bits and 256 bits
    put("image_adjust", large * 4, None), put("image_blend", large * 4, None), put("image_gray", large * 12, None)
    put("fir_filter", large, None)
    put("str_lower", text(r, 16384).title().encode(), b"Content-Security-Policy-Report")
    put("json_strings", json_text(r, 16384).encode(), b'{"id":17,"ok":true,"name":"a b"}')
    put("csv_fields", csv_text(r, 16384).encode(), b"17,Smith,John,3.25,ok\r\n")
    head = "".join(f"{k}: {v}\r\n" for k, v in HEADERS) + "\r\n"
    put("http_headers", head.encode(), b"Host: example.com\r\nAccept: */*\r\n\r\n")
    put("utf8_valid", "".join(text(r, r.randrange(20, 200)) + r.choice([" é", " ü", " €", " 漢字", ""]) + " " for _ in range(150)).encode(), "naïve café".encode())
    doc = json_text(r, 65536).encode()
    put("jsmn", doc), put("cJSON", doc), put("miniz_deflate", doc), put("aes_ctr", large)
    put("miniz_inflate", struct.pack("<I", len(doc)) + zlib.compress(doc, 6))
    file, pixels = png(r, 128, 128)
    put("lodepng_decode", file), put("lodepng_encode", pixels)
    return out


# -- building -----------------------------------------------------------------------------------------------------------------

def sources():
    where = Path(driver.script(ROOT / "tools/pare_clang/fetch_sources.sh"))
    return {**{f: HERE / f for f in OWN}, **{f: where / f for f in LIBRARIES}}, where


def chosen(files):
    """All files, or those that were named"""
    if unknown := set(files) - {*OWN, *LIBRARIES}:
        raise SystemExit(f"no such files: {' '.join(sorted(unknown))}. There are {' '.join((*OWN, *LIBRARIES))}")
    return [f for f in (*OWN, *LIBRARIES) if not files or f in files]


def build(files=()):
    files = chosen(files)
    all_, where = sources()
    for f, source in ((f, all_[f]) for f in files):
        stem = f.replace(".", "_")
        for arm, (compiler, flags) in ARMS.items():
            if arm == "by hand":
                continue
            o = OUT / "obj" / arm.replace(" ", "_") / f"{stem}.o"
            o.parent.mkdir(parents=True, exist_ok=True)
            flags = (*flags, *DEFINES)
            if compiler in ("gcc", "clang"):
                cc = {"gcc": "gcc" if f.endswith(".c") else "g++", "clang": driver.compiler(source)}[compiler]
                driver.run(cc, "-O3", *flags, "-ffunction-sections", "-fPIC", "-w", "-c", source, "-o", o)
            elif compiler == "plain":
                work = OUT / "work" / "control" / stem
                work.mkdir(parents=True, exist_ok=True)
                shutil.copy(driver.plain(source, work, (*flags, "-w", "-fPIC")), o)
            else:
                r = driver.compile_file(source, OUT / "work" / compiler / stem, (*flags, "-w", "-fPIC"), scans=compiler == "scans")
                shutil.copy(r["object"], o)
        print(f"{f}: {len(r['guards'])} guards, kernels {[x['kind'] for x in r['lowered'] if x['action'] == 'lowered']}, {sum(r['seconds'].values()):.0f} s", flush=True)
    driver.run(driver.compiler("by_hand.cpp"), "-O3", *FLAGS, "-ffunction-sections", "-fPIC", "-w", "-c", HERE / "by_hand.cpp", "-o", OUT / "obj/by_hand.o")
    for kind, more in (("main", ("-DWITH_MAIN", "-DWITH_LIBRARIES")), ("library", ("-DWITH_LIBRARIES",))):
        driver.run(driver.clang() / "bin/clang++", "-O2", "-std=c++20", "-fPIC", "-ffunction-sections", "-w", *more, *DEFINES, f"-I{where}", "-c", HERE / "harness.cpp", "-o", OUT / "obj" / f"harness_{kind}.o")


def linker():
    """clang wants lld under the name ld.lld. It is in the same archive as `opt`."""
    d = OUT / "ld"
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "ld.lld").exists():  # not there, or a link to an archive that is gone
        found = next((p for p in (driver.llvm() / "lld", driver.llvm() / "rust-lld", driver.llvm() / "ld.lld") if p.exists()), None)
        if found is None:
            raise driver.Failed("no lld next to opt")
        new = d / f"ld.lld.{os.getpid()}"
        new.unlink(missing_ok=True)
        new.symlink_to(found)
        new.replace(d / "ld.lld")
    return (f"-B{d}", "-fuse-ld=lld")


def link(arm, seed=None, library=False, name=None):
    out = OUT / "bin" / (name or f"{arm.replace(' ', '_')}-{'so' if library else seed}")
    out.parent.mkdir(parents=True, exist_ok=True)
    folder, skip = ("clang_same", BY_HAND) if arm == "by hand" else (arm.replace(" ", "_"), ())
    objects = [OUT / "obj" / folder / f"{f.replace('.', '_')}.o" for f in (*OWN, *LIBRARIES) if f not in skip] + [OUT / "obj/by_hand.o"] * bool(skip)
    driver.run(driver.clang() / "bin/clang++", *linker(), *(("-shared",) if library else ()), *((f"-Wl,--shuffle-sections=.text*={seed}",) if seed else ()),
               OUT / "obj" / ("harness_library.o" if library else "harness_main.o"), *objects, "-o", out)
    return out


# -- timing -------------------------------------------------------------------------------------------------------------------

def time_all(seeds=7, rounds=2, microseconds=2500):
    jobs, wanted = OUT / "jobs.txt", []
    (OUT / "in").mkdir(parents=True, exist_ok=True)
    for (name, size), data in inputs().items():
        p = OUT / "in" / f"{name}.{size}"
        p.write_bytes(data)
        wanted.append((name, size))
    jobs.write_text("".join(f"{n} {OUT / 'in' / f'{n}.{s}'} {microseconds}\n" for n, s in wanted))
    programs = {(arm, s): link(arm, s) for arm in ARMS for s in range(1, seeds + 1)}
    order, best, sums = list(programs), {}, {}
    for k in range(rounds):
        random.Random(k).shuffle(order)
        for arm, seed in order:
            r = subprocess.run(["taskset", "-c", "0", programs[arm, seed], jobs], capture_output=True, text=True)
            if r.returncode:
                raise driver.Failed(f"{arm} seed {seed} ended with {r.returncode} {r.stderr[-500:]}")
            rows = r.stdout.splitlines()
            if len(rows) != len(wanted):
                raise driver.Failed(f"{arm} seed {seed}: {len(rows)} results for {len(wanted)} inputs")
            for (name, size), line in zip(wanted, rows):
                _, _, ns, check = line.split()
                key = f"{name} {size} {arm}"
                best.setdefault(key, {})
                best[key][seed] = min(float(ns), best[key].get(seed, math.inf))
                if sums.setdefault((name, size), check) != check:
                    raise driver.Failed(f"{name} {size}: {arm} computes something else")
    cache.publish(OUT / "times.json", json.dumps({"seeds": seeds, "rounds": rounds, "ns": best}, indent=1).encode())
    print(f"{len(wanted)} inputs, {len(ARMS)} arms, {seeds} seeds: all results are the same")


def median(times, name, size, arm):
    row = times["ns"].get(f"{name} {size} {arm}")
    return statistics.median(row.values()) if row else None


def ratio(times, name, size, old, new):
    """(median over the seeds, smallest, largest) of old / new. Seeds pair up: the same number shuffles the same list of functions."""
    a, b = (times["ns"][f"{name} {size} {x}"] for x in (old, new))
    rs = sorted(a[s] / b[s] for s in a)
    return statistics.median(rs), rs[0], rs[-1]


def mean(xs):
    xs = list(xs)
    return math.exp(sum(map(math.log, xs)) / len(xs))


def show(ns):
    return f"{ns:.1f} ns" if ns < 1000 else f"{ns / 1000:.2f} us" if ns < 1e6 else f"{ns / 1e6:.2f} ms"


def table():
    times = json.loads((OUT / "times.json").read_text())
    for size in ("large", "small"):
        print(f"\n{size.upper()} INPUTS. clang -O3 with the flags of Pare -> Pare without scans -> Pare with scans; the multiplier is the median over {times['seeds']} shuffled links [smallest, largest]\n")
        print("| workload | clang -O3 | clang -O3 -mavx2 | gcc -O3 -mavx2 | clang, same flags -> Pare | against the best of all six | with scans | control | source changed by hand |\n|---|---|---|---|---|---|---|---|---|")
        everything = {}
        for group, names in GROUPS.items():
            rows = []
            for n in names:
                if median(times, n, size, "pare") is None:
                    continue
                prev, new = median(times, n, size, "clang same"), median(times, n, size, "pare")
                m, lo, hi = ratio(times, n, size, "clang same", "pare")
                best = min(BASELINES, key=lambda a: median(times, n, size, a))
                b, s, c = ratio(times, n, size, best, "pare")[0], ratio(times, n, size, "clang same", "pare scans")[0], ratio(times, n, size, "clang same", "control")[0]
                h = ratio(times, n, size, "clang same", "by hand")[0]
                rows.append((m, b, s, c, h))
                print(f"| {n} | " + " | ".join(show(median(times, n, size, a)) for a in ("clang", "clang avx2", "gcc avx2")) + f" | {show(prev)} -> {show(new)} ({m:.2f}x) [{lo:.2f}, {hi:.2f}] | {b:.2f}x ({best}) | {s:.2f}x | {c:.2f}x | {f'{h:.2f}x' if group in ('missing noalias', 'nothing expected') and n in TOUCHED else ''} |")
            if rows:
                everything[group] = rows
                print(f"| **{group}** | | | | **{mean(x[0] for x in rows):.2f}x** | **{mean(x[1] for x in rows):.2f}x** | {mean(x[2] for x in rows):.2f}x | {mean(x[3] for x in rows):.2f}x | {f'{mean(x[4] for x in rows):.2f}x' if group == 'missing noalias' else ''} |")
        own = [x for g, rows in everything.items() if g != "libraries" for x in rows]
        if not own:
            print(f"nothing of our own was measured on {size} inputs")
            continue
        print(f"| **all of our own** | | | | **{mean(x[0] for x in own):.2f}x** | **{mean(x[1] for x in own):.2f}x** | {mean(x[2] for x in own):.2f}x | {mean(x[3] for x in own):.2f}x | |")
    print_laws()


# -- layer 1 ------------------------------------------------------------------------------------------------------------------

def laws(files=()):
    for f in chosen(files):
        rows = [x for x in driver.laws(OUT / "work/pare" / f.replace(".", "_") / "contracts-a") if ".pare." not in x["symbol"]]
        (OUT / "laws").mkdir(exist_ok=True)
        (OUT / "laws" / f"{f}.json").write_text(json.dumps(rows, indent=1))
        print("{}: {} loops, {} complete, {} explained, {} of them without `one case`, {} by one law, {} only on the fast path".format(f, *coverage(rows)), flush=True)


def hints(files=()):
    """How much of layer 2A there would be: facts for libpare_hints.so, proved about these files. It was made for the panics of Rust."""
    from pare_opt_hints import planner
    for f in chosen(files):
        work = OUT / "work/pare" / f.replace(".", "_")
        contracts, record = driver.folder(work / "contracts-h"), driver.folder(work / "record")
        driver.opt(work / "raw.ll", work / "record.ll", "contract", "hints", PARE_HINTS_RECORD=record, **driver.contract_env(contracts))
        s = planner.plan(contracts, record, workers=1, budget=6)["summary"]
        (OUT / "hints").mkdir(exist_ok=True)
        (OUT / "hints" / f"{f}.json").write_text(json.dumps(s, indent=1))
        print(f"{f}: {({k: v for k, v in s.items() if k != 'not_used'})}", flush=True)


def coverage(rows):
    """[loops, with a complete contract, explained, explained without `one case`, one law, fast path only]. A contract that holds only as long
    as the loop makes no call is not complete, and a law about it says less, so these are counted apart, as census.py does."""
    known = [x["known"] for x in rows if x["complete"] and x["known"] in driver.EXPLAINED]
    return [len(rows), sum(x["complete"] for x in rows), len(known), sum(k != "one case" for k in known), known.count("identified"),
            sum(not x["complete"] and x["known"] in driver.EXPLAINED for x in rows)]


def print_laws():
    print("\nLAYER 1\n\n| file | loops | complete contract | explained | without `one case` | one law | only the fast path explained | guards proved | kernels (scans in brackets) |\n|---|---|---|---|---|---|---|---|---|")
    for title, files in (("our own", OWN), ("libraries", LIBRARIES)):
        total = [0] * 9
        for f in files:
            p, r = OUT / "laws" / f"{f}.json", OUT / "work/scans" / f.replace(".", "_") / "report.json"
            if not p.exists() or not r.exists():
                continue
            rows, r = json.loads(p.read_text()), json.loads(r.read_text())
            kinds = [x["kind"] for x in r["lowered"] if x["action"] == "lowered"]
            n = [*coverage(rows), len(r["guards"]), sum(k not in driver.SHORT_RUNS for k in kinds), sum(k in driver.SHORT_RUNS for k in kinds)]
            total = [a + b for a, b in zip(total, n)]
            print(f"| {f} | " + " | ".join(map(str, n[:7])) + f" | {n[7]} ({n[8]}) |")
        n = total
        if n[0]:
            print(f"| **{title}** | {n[0]} | " + " | ".join(f"{k} ({100 * k / n[0]:.0f}%)" for k in n[1:5]) + f" | {n[5]} | {n[6]} | {n[7]} ({n[8]}) |")


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    todo = {"build": lambda a: build(a), "laws": lambda a: laws(a), "hints": lambda a: hints(a), "time": lambda a: time_all(*map(int, a)), "table": lambda a: table()}
    if not argv or argv[0] not in todo:
        print(__doc__)
        return 2
    todo[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
