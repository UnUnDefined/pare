#!/usr/bin/env python3
"""The kernels on this processor: are they right, and are they faster?

    python3 -B tools/pare_opt_synth/bench.py [--part I/N] [--size BYTES] [--only NAME] [--json FILE]

`exact` runs a kernel natively next to pages that nobody may touch. `clock` compares it with three loops that do the same job:

  table        dst[i] = table[src[i]], as every crate with a static table does it
  as shipped   the loop as somebody would write it, compiled by rustc -O for any x86-64
  native       the same source with -C target-cpu=native: LLVM may use AVX2 and GFNI, too

Numbers are nanoseconds for 32 bytes on a buffer of 4096 legal bytes (or --size), the fastest of many rounds, `before -> after (factor)`.
"""
import argparse
import ctypes
import functools
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_opt_synth import answer_book, closed_form as C, codegen as G, functions, program as P  # noqa: E402
from pare_x86_core import model_check  # noqa: E402

SOURCE = Path(__file__).resolve().parent / "native/bench.rs"
SIZE = ctypes.c_size_t
FILL = 0xAA


def make(f, features=C.FEATURES):
    """The kernel for a function of the library, from tier 1."""
    bodies = C.candidates(f.table, f.legal, features)
    return G.choose(f.kind, f.table, f.legal, bodies, C.checkers(f.legal, features) if f.kind == "checked" else [])


# -- right? ---------------------------------------------------------------------------------------------------------------------

class Native:
    """A kernel that can be called on two arenas. Each arena ends, and begins, at a page without any rights."""

    def __init__(self, kernel, pages=2):
        self.k, self.code = kernel, model_check.Executable(kernel.code_bytes, SIZE, [SIZE, SIZE, SIZE])
        self.a, self.b = model_check.Arena(pages), model_check.Arena(pages)

    def close(self):
        for x in (self.code, self.a, self.b):
            x.close()

    def expect(self, data):
        """(bytes written, result) by the definition of the loop"""
        if self.k.kind == "map":
            return data.translate(self.k.table), len(data)
        bad = data.translate(self.flags)
        n = bad.find(1)
        n = len(data) if n < 0 else n
        return data[:n].translate(self.k.table), n

    @functools.cached_property
    def flags(self):
        return bytes(1 - (self.k.legal >> x & 1) for x in range(256))

    def one(self, data, at_end=True, shift=0):
        """One call. The source touches a forbidden page, at its end or at its beginning, and so does what may be written."""
        n = len(data)
        want, done = self.expect(data)
        src = self.a.hi - n if at_end else self.a.lo
        dst = self.b.hi - n - shift if at_end else self.b.lo + shift
        self.a.write(src, data)
        self.b.write(self.b.lo, bytes([FILL]) * self.b.size)
        got = self.code.call(src, dst, n)
        whole = self.b.read(self.b.lo, self.b.size)
        at = dst - self.b.lo
        return got == done and whole[at:at + done] == want and whole.count(FILL, 0, at) == at and whole.count(FILL, at + done) == self.b.size - at - done and self.a.read(src, n) == data

    def short_target(self, data):
        """The target ends where the loop stops: a store of one byte more would be a fault."""
        want, done = self.expect(data)
        src, dst = self.a.hi - len(data), self.b.hi - done
        self.a.write(src, data)
        return self.code.call(src, dst, len(data)) == done and self.b.read(dst, done) == want

    def overlapping(self, data, distance):
        """dst = src + distance in one buffer, against the loop run step by step."""
        base, n = self.a.lo + 512, len(data)
        room = bytearray(random.Random(n).randbytes(n + 1024))
        room[512:512 + n] = data
        self.a.write(self.a.lo, bytes(room))
        done = n
        for i in range(n):
            x = room[512 + i]
            if self.k.kind == "checked" and not self.k.legal >> x & 1:
                done = i
                break
            room[512 + distance + i] = self.k.table[x]
        return self.code.call(base, base + distance, n) == done and self.a.read(self.a.lo, len(room)) == bytes(room)


def exact(kernel, lengths=range(0, 4097), seed=0):
    """What is wrong with a kernel, as a list of words. Empty means that nothing is."""
    rng, n, wrong = random.Random(f"{seed}:{kernel.symbol}"), Native(kernel), []
    good = bytes(x for x in range(256) if kernel.legal >> x & 1)
    bad = bytes(x for x in range(256) if not kernel.legal >> x & 1) if kernel.kind == "checked" else b""
    pool = bytes(rng.choices(good, k=1 << 16))
    try:
        for shift in (0, 1, 31):  # every byte in every lane, and in the scalar tail
            for turn in range(0, 256, 8):
                data = (good * (600 // len(good) + 1))[:600 - shift]
                data = data[turn % len(data):] + data[:turn % len(data)]
                if not n.one(data, True, 0) or not n.one(data, False, shift):
                    wrong.append(f"all bytes, turned by {turn}")
        for x in bad:  # every illegal byte in every lane of a block
            for lane in (0, 7, 8, 9, 39, 40, 41, 71, 99) if x % 8 else range(100):
                data = bytearray(pool[:100])
                data[lane] = x
                if not n.one(bytes(data)):
                    wrong.append(f"illegal {x} at {lane}")
        for size in lengths:
            at = rng.randrange(len(pool) - size)
            data = pool[at:at + size]
            if not n.one(data, size % 2 == 0):
                wrong.append(f"{size} bytes")
            if bad and size:
                i = rng.randrange(size)
                data = data[:i] + bytes([rng.choice(bad)]) + data[i + 1:]
                if not n.one(data, size % 2 == 1) or not n.short_target(data):
                    wrong.append(f"{size} bytes, illegal at {i}")
        for distance in [*range(-70, 71), 200, -200]:
            for size in (31, 64, 200):
                data = pool[size:2 * size]
                # What a plain map writes may be a byte that it must not read later. The loop itself is undefined there.
                if kernel.kind == "checked" or kernel.legal == P.ALL or not 0 < distance < size:
                    if not n.overlapping(data, distance):
                        wrong.append(f"dst = src + {distance}, {size} bytes")
    finally:
        n.close()
    return wrong


# -- faster? ---------------------------------------------------------------------------------------------------------------------

def library(cpu):
    """The loops of bench.rs, compiled for a processor."""
    key = hashlib.sha256(SOURCE.read_bytes() + cpu.encode()).hexdigest()[:16]
    so = ROOT / f"target/pare-opt-synth/bench-{cpu}-{key}.so"
    if not so.exists():
        so.parent.mkdir(parents=True, exist_ok=True)
        tmp = so.with_suffix(f".{os.getpid()}")
        subprocess.run(["rustc", "--edition", "2021", "-O", "-C", f"target-cpu={cpu}", "-C", "panic=abort", "--crate-type", "cdylib", "-o", tmp, SOURCE], check=True,
                       env={**os.environ, "PATH": f"{Path.home()}/.cargo/bin:{os.environ['PATH']}"})
        tmp.replace(so)
    lib = ctypes.CDLL(str(so))
    lib.natural.restype, lib.natural.argtypes = ctypes.c_void_p, [SIZE]
    lib.scalar.restype, lib.scalar.argtypes = ctypes.c_void_p, [ctypes.c_uint32]
    lib.clock.restype, lib.clock.argtypes = ctypes.c_double, [ctypes.c_void_p, SIZE, SIZE, SIZE, ctypes.c_char_p, SIZE, SIZE]
    return lib


def clock(f, kernel, size=4096, rounds=60, seed=0):
    """Name of the loop -> nanoseconds for one call. All of them get the same bytes, and their results are compared first."""
    shipped, native = library("x86-64"), library("native")
    code = model_check.Executable(kernel.code_bytes, SIZE, [SIZE, SIZE, SIZE])
    a, b = model_check.Arena(4), model_check.Arena(4)
    good = bytes(x for x in range(256) if f.legal >> x & 1)
    data = bytes(random.Random(seed).choices(good, k=size))
    a.write(a.lo, data)
    tables = answer_book.clean(f.table, f.legal) + bytes(f.legal >> x & 1 for x in range(256))
    checked = int(f.kind == "checked")
    loops = {"table": shipped.scalar(checked)}
    everything = functions.D1 + functions.TRAIN
    if f in everything:
        i = everything.index(f)
        loops.update({"as shipped": shipped.natural(i), "native": native.natural(i)})
    loops["kernel"] = code.entry
    loops = {n: p for n, p in loops.items() if p}
    out = {}
    try:
        for name, p in loops.items():
            b.write(b.lo, bytes(size))
            shipped.clock(p, a.lo, b.lo, size, tables, 1, 1)
            if b.read(b.lo, size) != data.translate(f.table):
                raise AssertionError(f"{f.name}: the loop `{name}` computes something else")
        calls = max(1, 40_000 // max(size, 64))
        for _ in range(3):  # turn by turn, so that a disturbance does not hit one loop only
            for name, p in loops.items():
                t = shipped.clock(p, a.lo, b.lo, size, tables, calls, rounds)
                out[name] = min(out.get(name, t), t)
    finally:
        for x in (code, a, b):
            x.close()
    return out


def row(f, features=C.FEATURES, size=4096):
    k = make(f, features)
    t = {n: v * 32 / size for n, v in clock(f, k, size).items()}
    return {"function": f.name, "kind": f.kind, "body": P.cost(k.body), "in the loop": k.instructions, "bytes of code": len(k.code_bytes), "verdict": C.Body("", k.body).verdict,
            "ns": {n: round(v, 3) for n, v in t.items()}}


def arrow(before, after):
    return f"{before:.2f} -> {after:.2f} ({before / after:.1f}x)"


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--part", default="0/1"), a.add_argument("--json"), a.add_argument("--size", type=int, default=4096), a.add_argument("--only", default="")
    a = a.parse_args(argv)
    i, n = map(int, a.part.split("/"))
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    rows = [row(f, size=a.size) for f in [f for f in functions.D1 + functions.TRAIN if a.only in f.name][i::n]]
    print(f"{'function':28}{'body':>5}{'loop':>5}  {'table -> kernel':26}{'as shipped -> kernel':26}{'native -> kernel':26}")
    for r in rows:
        t = r["ns"]
        print(f"{r['function']:28}{r['body']:5}{r['in the loop']:5}  " + "".join(f"{arrow(t[w], t['kernel']) if w in t else '-':26}" for w in ("table", "as shipped", "native")))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
