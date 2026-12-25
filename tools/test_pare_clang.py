#!/usr/bin/env python3
"""Tests of Pare for C and C++. Run: python3 -B tools/test_pare_clang.py [-v] [names]

Lemmas and guards are proved here, by Bitwuzla and Z3, and guards with a defect have to be refused. Then every function of
pare_clang/workloads runs as clang -O3 made it and as Pare made it, on the same memory, and every byte of that memory is compared.
Native code runs in a child process, so a crash is a failed test.
"""
import copy
import ctypes
import functools
import json
import os
import random
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pare_clang import apart_guard, bench_c, driver  # noqa: E402
from pare_contract import schema, verify  # noqa: E402
from pare_x86_core import model_check  # noqa: E402

OUT = driver.OUT / "test"
GUARDED = {  # the loops of which the guard has to be proved
    "image.c": {"image_adjust#0", "image_blend#0", "image_gray#0"}, "stream.c": {"xor_stream#0"},
    "vectors.cpp": {"_Z10vec_invertRSt6vectorIhSaIhEE#0", "_Z9vec_blendRSt6vectorIhSaIhEERKS1_S4_j#0", "_Z9str_lowerRNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE#0"}}
KERNELS = {"hex.c": ["hex_decode"], "bignum.c": ["limbs", "limbs"], "crc32c.c": ["crc32c"]}
BLEND = "_Z9vec_blendRSt6vectorIhSaIhEERKS1_S4_j"
INVERT = "_Z10vec_invertRSt6vectorIhSaIhEE"
LOWER = "_Z9str_lowerRNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE"


# -- building, once per run ----------------------------------------------------------------------------------------------------

class Built:
    reports = {}
    sources = staticmethod(functools.lru_cache(None)(bench_c.sources))

    @classmethod
    def report(cls, file):
        if file not in cls.reports:
            cls.reports[file] = driver.compile_file(cls.sources()[0][file], OUT / file.replace(".", "_"), (*driver.FLAGS, *bench_c.DEFINES, "-fPIC", "-w"), scans=True)
        return cls.reports[file]

    @classmethod
    def libraries(cls):
        """(as clang -O3 makes it, as Pare makes it). The second one counts in `pare_fast_calls` how often a guard said yes."""
        if not hasattr(cls, "paths"):
            harness = OUT / "harness.o"
            objects = [], []
            all_, where = cls.sources()
            for f, source in all_.items():
                r, work = cls.report(f), OUT / f.replace(".", "_")
                driver.run(driver.compiler(f), "-O3", *driver.FLAGS, *bench_c.DEFINES, "-fPIC", "-w", "-c", source, "-o", work / "clang.o")
                objects[0].append(work / "clang.o")
                text, n = counted((work / "pare.ll").read_text())
                if n != len(r["guards"]):
                    raise AssertionError(f"{f}: {len(r['guards'])} guards, but {n} fast copies")
                (work / "counted.ll").write_text(text)
                objects[1].append(driver.llc(work / "counted.ll", work / "counted.o"))
            driver.run(driver.clang() / "bin/clang++", "-O2", "-std=c++20", "-fPIC", "-w", "-DWITH_LIBRARIES", *bench_c.DEFINES, f"-I{where}", "-c", bench_c.HERE / "harness.cpp", "-o", harness)
            (OUT / "count.c").write_text("volatile unsigned long pare_fast_calls;\n")
            driver.run(driver.clang() / "bin/clang", "-O2", "-fPIC", "-c", OUT / "count.c", "-o", OUT / "count.o")
            cls.paths = OUT / "clang.so", OUT / "pare.so"
            for path, them in zip(cls.paths, objects):
                driver.run("g++", "-shared", "-Wl,-Bsymbolic", harness, OUT / "count.o", *them, "-o", path)
        return cls.paths


def counted(ir):
    """The finished IR with a counter at the start of every fast copy. (text, how many)"""
    out, n, inside = [], 0, False
    for line in ir.splitlines():
        out.append(line)
        if line.startswith("define ") and ".pare.fast." in line.split("(")[0]:
            inside = True
        elif inside:
            if not re.match(r"[\w.\"$-]+:", line):  # the first block may have a label
                out.insert(-1, "  %pare.count = load volatile i64, ptr @pare_fast_calls, align 8\n  %pare.count.1 = add i64 %pare.count, 1\n  store volatile i64 %pare.count.1, ptr @pare_fast_calls, align 8")
            else:
                out.append("  %pare.count = load volatile i64, ptr @pare_fast_calls, align 8\n  %pare.count.1 = add i64 %pare.count, 1\n  store volatile i64 %pare.count.1, ptr @pare_fast_calls, align 8")
            n, inside = n + 1, False
    return "\n".join(out) + ("\n@pare_fast_calls = external global i64, align 8\n" if n else "\n"), n


def child(what, *args):
    """Runs one of the functions `native_*` below in a process of its own. Returns what it returned."""
    note = OUT / f"note-{what}"
    r = subprocess.run([sys.executable, "-B", __file__, "--child", what, *map(str, args)], capture_output=True, text=True, timeout=600, env={**os.environ, "PARE_TEST_NOTE": str(note)})
    if r.returncode:
        raise AssertionError(f"{what} ended with {r.returncode} in {note.read_bytes().splitlines()[0].decode()}: {r.stderr[-3000:]}")
    return json.loads(r.stdout.splitlines()[-1])


# -- native code: the same memory for both ---------------------------------------------------------------------------------------

class Both:
    def __init__(self, plain, pare, pages=4):
        self.libs = [ctypes.CDLL(plain), ctypes.CDLL(pare)]
        self.a, self.b = model_check.Arena(pages), model_check.Arena(pages)
        self.fast = ctypes.c_ulong.in_dll(self.libs[1], "pare_fast_calls")
        self.calls, self.note = 0, open(os.environ["PARE_TEST_NOTE"], "wb", buffering=0)
        for lib in self.libs:
            lib.pare_name.restype = ctypes.c_char_p
            lib.pare_room.restype, lib.pare_room.argtypes = ctypes.c_size_t, [ctypes.c_int, ctypes.c_size_t]
            lib.pare_run.restype, lib.pare_run.argtypes = ctypes.c_uint64, [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        everything = {self.libs[0].pare_name(k).decode(): k for k in range(self.libs[0].pare_count())}
        self.programs = {n: everything.pop(n) for n in bench_c.GROUPS["libraries"]}
        self.names = everything

    def same(self, what, call, fill):
        """`fill` lies in both arenas before each call. Returns how often a guard said yes."""
        got, before = [], self.fast.value
        for lib, by in zip(self.libs, (b"clang", b"Pare")):
            self.note.seek(0), self.note.write(by + b": " + what.encode() + b"\n")  # what it was, if it never comes back
            for arena in (self.a, self.b):
                arena.write(arena.lo, fill)
            r = call(lib)
            got.append((r, bytes(self.a.view), bytes(self.b.view)))
        self.calls += 1
        if got[0] != got[1]:
            where = next((f"{n}[{i}]" for n, x, y in zip("ab", got[0][1:], got[1][1:]) for i in range(len(x)) if x[i] != y[i]), "the result")
            raise AssertionError(f"{what}: clang and Pare differ in {where}: {got[0][0]} {got[1][0]}")
        return self.fast.value - before

    def run(self, name, out, into, n, fill):
        k = self.names[name]
        return self.same(f"{name} n={n} out={out - self.a.lo} in={into - self.a.lo}", lambda lib: lib.pare_run(k, out, into, n), fill)


STEP = {"bn_mul": 8, "bn_addmul_1": 8, "bn_add_n": 8, "fir_filter": 2}  # C asks for aligned numbers


def filling(name, r, size):
    """Bytes that lead a function deep into its loops, with a few surprises."""
    data = bench_c.inputs().get((name, "large"), b"")
    if name in ("json_strings", "csv_fields", "http_headers", "utf8_valid", "hex_decode", "str_lower"):
        start = r.randrange(len(data))
        out = bytearray((data[start:] + data * (size // len(data) + 2))[:size])
        for _ in range(r.choice([0, 0, 1, 3, size // 200])):
            out[r.randrange(size)] = r.choice([0, 0x22, 0x5C, 0x0A, 0x0D, 0x2C, 0x80, 0xC3, 0xFF, 0x47, 0x3A, r.randrange(256)])
        return bytes(out)
    return r.randbytes(size)


def native_places(plain, pare):
    """Empty and short buffers, all alignments, and both ends of memory without access."""
    both, r, sizes = Both(plain, pare), random.Random(1), [*range(0, 70), 95, 96, 97, 127, 128, 129, 255, 256, 257, 300, 511, 777, 1024, 2000, 4095, 4096, 5000]
    fast = {}
    for name, k in both.names.items():
        step = STEP.get(name, 1)
        for n in sizes:
            n = n // step * step
            room, fill = both.libs[0].pare_room(k, n), filling(name, r, both.a.size)
            if room > both.b.size:
                continue
            end_in, end_out = both.a.hi - n, both.b.hi - room
            end_in -= end_in % step
            end_out -= end_out % step
            places = [(both.b.lo, both.a.lo), (end_out, end_in)]
            places += [(both.b.lo + step * r.randrange(64) if room + 64 * step <= both.b.size else both.b.lo, both.a.lo + step * r.randrange(64)) for _ in range(3)]
            for out, into in places:
                fast[name] = fast.get(name, 0) + both.run(name, out, into, n, fill)
    return {"calls": both.calls, "fast": fast}


def native_overlap(plain, pare):
    """dst = src + d, for all small d and those around the length: a guard has to say no, and the result is that of the old loop."""
    both, r, wrong = Both(plain, pare), random.Random(2), []
    middle, fast = both.a.lo + 6000, {}
    for name, k in both.names.items():
        room_of = lambda n: both.libs[0].pare_room(k, n)  # noqa: E731, B023
        if not room_of(4096):
            continue
        step = STEP.get(name, 1)
        for n in (33, 64, 100, 257, 1000):
            n = n // step * step
            room = room_of(n)
            near = [*range(-40, 41), *(x + e for x in (n, room, n // 2, n - 16) for e in (-1, 0, 1)), *(-x + e for x in (n, room) for e in (-1, 0, 1))]
            for d in sorted({x * step if abs(x) < 41 else x // step * step for x in near}):
                yes = both.run(name, middle + d, middle, n, filling(name, r, both.a.size))
                fast[name] = fast.get(name, 0) + yes
                reads = n // 3 * 3 if name == "image_gray" else n // 2 * 2 if name == "vec_blend" else n  # what the harness hands over of n bytes
                # Those with one buffer aside. An image is tested row by row, so only one with a single row can be judged like this.
                if yes and d < reads and -d < room and (name in ("xor_stream", "vec_blend") or name in ("image_blend", "image_gray") and n <= 256):
                    wrong.append(f"{name} n={n} d={d}")
    return {"calls": both.calls, "fast": fast, "wrong": wrong[:10]}


def native_exact(plain, pare):
    """Where xor_stream may just be fast and where it may not."""
    both, r, n = Both(plain, pare), random.Random(3), 500
    middle, fill = both.a.lo + 6000, r.randbytes(both.a.size)
    asked = {"src + 1": 1, "src - 1": -1, "src": 0, "src + n - 1": n - 1, "src - n + 1": 1 - n, "src + n": n, "src - n": -n}
    return {k: both.run("xor_stream", middle + d, middle, n, fill) for k, d in asked.items()} | {"31 bytes": both.run("xor_stream", both.b.lo, middle, 31, fill), "32 bytes": both.run("xor_stream", both.b.lo, middle, 32, fill)}


def native_programs(plain, pare):
    """The libraries on random input, whole and damaged. Guards stand in places there that nobody chose."""
    both, r, fast = Both(plain, pare, 64), random.Random(6), {}

    def go(name, data):
        k, out = both.programs[name], both.b.lo
        room = both.libs[0].pare_room(k, len(data))
        got, before = [], both.fast.value
        for lib, by in zip(both.libs, (b"clang", b"Pare")):
            both.note.seek(0), both.note.write(by + b": " + name.encode() + b"\n")
            both.a.write(both.a.lo, data), ctypes.memset(out, 0xA5, min(room, both.b.size))
            n = lib.pare_run(k, out, both.a.lo, len(data))
            got.append((n, both.b.read(out, min(room, both.b.size))))
        both.calls += 1
        if got[0] != got[1]:
            raise AssertionError(f"{name}: clang and Pare differ on {len(data)} bytes")
        fast[name] = fast.get(name, 0) + both.fast.value - before
        return got[0]

    def damaged(data):
        data = bytearray(data)
        for _ in range(r.randrange(1, 5)):
            data[r.randrange(len(data))] = r.randrange(256)
        return bytes(data)
    for i in range(60):
        doc = bench_c.json_text(r, r.randrange(50, 6000)).encode()
        for data in (doc, damaged(doc)):
            go("jsmn", data), go("cJSON", data)
        n, packed = go("miniz_deflate", doc)
        small = len(doc).to_bytes(4, "little") + packed[:n]
        go("miniz_inflate", small)
        go("aes_ctr", doc[:r.randrange(len(doc))])
        # 128 pixels wide, from 1 to 40 rows, with 1 to 300 colours: up to 256 of them lodepng writes a palette
        palette = [bytes((r.randrange(256), r.randrange(256), r.randrange(256), r.choice((255, 255, 0, 128)) if i % 3 else 255)) for _ in range(r.choice((1, 2, 5, 16, 40, 200, 256, 300)))]
        if i % 4 == 0:
            palette = [bytes((p[0],) * 3 + (255,)) for p in palette]  # grey
        n, file = go("lodepng_encode", b"".join(r.choices(palette, k=128 * r.randrange(1, 41))))
        go("lodepng_decode", file[:n]), go("lodepng_decode", damaged(file[:n]))
    return {"calls": both.calls, "fast": fast}


def native_cells(plain, pare):
    """The loop writes over its own length or its own pointers, which C allows for bytes. The old loop reads the new value in the next turn."""
    both, r, said = Both(plain, pare), random.Random(4), {}
    lo = both.a.lo

    def go(name, what, args, memory, result=None):
        def call(lib):
            f = getattr(lib, name)
            f.restype, f.argtypes = result, [ctypes.c_void_p if a > 1 << 32 else ctypes.c_int64 for a in args]
            return f(*args)
        said[what] = said.get(what, 0) + both.same(what, call, bytes(memory))

    def fresh():
        return bytearray(r.randbytes(both.a.size))

    def put(memory, address, value, size=8):
        memory[address - lo:address - lo + size] = value.to_bytes(size, "little")
    def xor(memory, s, into, out, n, keep):
        """An xor_stream at `s`. The bytes of its fields that lie in `keep` are written as they are, so that it goes on."""
        put(memory, s, into), put(memory, s + 8, out), put(memory, s + 16, n)
        key = memory[s + 24 - lo:s + 40 - lo]
        for j in range(n):
            if out + j - s in keep:
                memory[into + j - lo] = memory[out + j - lo] ^ key[j & 15]
        return key
    for k in range(33, 120, 7):
        # xor_stream {in, out, len, key[16]}: byte k of the output is the lowest byte of `len`, and it makes the stream end
        s, into, m = lo + 4096, lo + 9000, fresh()
        key = xor(m, s, into, s + 16 - k, 200, range(16))
        m[into - lo + k] = r.randrange(k + 2) ^ key[k & 15]
        go("xor_stream", "xor_stream over len", [s], m)
        # ... or it lies in the key, which then changes
        m = fresh()
        xor(m, s, into, s + 24 - k, 200, range(24))
        go("xor_stream", "xor_stream over key", [s], m)
        # ... or in `in`: from the next turn on it reads somewhere else. The other bytes of the pointer are written as they were
        m = fresh()
        key = xor(m, s, into, s - k, k + 8, ())
        new = (into & ~255) | (m[into - lo + k] ^ key[k & 15])
        for j in range(1, 8):
            m[new - lo + k + j] = (into >> 8 * j & 255) ^ key[(k + j) & 15]
        if m[into - lo + k] ^ key[k & 15] == new & 255:  # else one of these bytes was that very byte
            go("xor_stream", "xor_stream over in", [s], m)
        # image {width, height, stride, pixels}: the width gets smaller while the row is written, and the height becomes 0
        s, m = lo + 4096, fresh()
        put(m, s, k + 15, 4), put(m, s + 4, 2, 4), put(m, s + 8, 90, 4), put(m, s + 16, s - k)
        go("image_adjust", "image_adjust over width", [s, 256, -10], m)
        # std::string {data, size}: the first letter is the size 65 = 'A'. It becomes 'a' = 97, and the loop goes on
        m = bytearray(r.choices(b"ABCXYZabc @[", k=both.a.size))
        put(m, s, s + 8), put(m, s + 8, 65), put(m, s + 16, 0), put(m, s + 24, 0)
        go(LOWER, "str_lower over size", [s], m)
        # std::vector {begin, end, room}: the first turn inverts the lowest byte of `end`, and then the vector has one element
        s, m = lo + 4096 + 8 * (k % 13), fresh()
        put(m, s, s + 8), put(m, s + 8, (s + 8 & ~255) | (254 - (s + 8 & 255))), put(m, s + 16, s + 512)
        go(INVERT, "vec_invert over end", [s], m)
        # blend(out, a, b, 256) copies a. It writes a new end into the header of `out`, and the beginning as it was
        s, a, m = lo + 4096 + (k - 1) // 8 * 8, lo + 9000, fresh()
        va, vb, begin = lo + 5000, lo + 5100, s + 8 - k
        put(m, s, begin), put(m, s + 8, begin + 180), put(m, s + 16, begin + 180), put(m, va, a), put(m, va + 8, a + 200), put(m, vb, a + 300), put(m, vb + 8, a + 500)
        m[a - lo + k - 8:a - lo + k + 8] = begin.to_bytes(8, "little") + (begin + r.choice([k + 1, k + 40, 190])).to_bytes(8, "little")
        go(BLEND, "vec_blend over end", [s, va, vb, 256], m)
    # The same calls with nothing in the way: then the guard has to say yes, or the tests above show nothing.
    s, m = lo + 4096, fresh()
    put(m, s, lo + 9000), put(m, s + 8, lo + 12000), put(m, s + 16, 200)
    go("xor_stream", "xor_stream apart", [s], m)
    m = fresh()
    put(m, s, 100, 4), put(m, s + 4, 2, 4), put(m, s + 8, 120, 4), put(m, s + 16, lo + 9000)
    go("image_adjust", "image_adjust apart", [s, 256, -10], m)
    m = fresh()
    put(m, s, lo + 9000), put(m, s + 8, 200), put(m, s + 16, 0), put(m, s + 24, 0)
    go(LOWER, "str_lower apart", [s], m)
    m = fresh()
    put(m, s, lo + 9000), put(m, s + 8, lo + 9200), put(m, s + 16, lo + 9200)
    go(INVERT, "vec_invert apart", [s], m)
    m, va, vb = fresh(), lo + 5000, lo + 5100
    put(m, s, lo + 12000), put(m, s + 8, lo + 12200), put(m, s + 16, lo + 12200), put(m, va, lo + 9000), put(m, va + 8, lo + 9200), put(m, vb, lo + 9300), put(m, vb + 8, lo + 9500)
    go(BLEND, "vec_blend apart", [s, va, vb, 99], m)
    return {"calls": both.calls, "fast": said}


# -- the tests ------------------------------------------------------------------------------------------------------------------

class Lemmas(unittest.TestCase):
    def test_apart(self):
        """What the guard computes means what it should, for all 64-bit addresses and sizes, and the usual mistakes are refuted."""
        rows = apart_guard.lemmas()
        self.assertEqual([(p, e) for _, p, e in rows], [(True, True)] * 7 + [(False, False)] * 3)

    def test_python_and_solver_agree(self):
        """The same formula on small numbers, against sets of bytes."""
        import z3 as z
        x, s, y, t = z.BitVecs("x s y t", 64)
        f = apart_guard.apart(x, s, y, t)
        r = random.Random(5)
        for _ in range(300):
            v = [r.randrange(40), r.randrange(12), r.randrange(40), r.randrange(12)]
            if r.random() < 0.3:
                v[r.choice([0, 2])] = 2 ** 64 - r.randrange(1, 12)
            got = z.is_true(z.simplify(z.substitute(f, *((a, z.BitVecVal(b, 64)) for a, b in zip((x, s, y, t), v)))))
            one, two = ({(a + i) % 2 ** 64 for i in range(n)} for a, n in (v[:2], v[2:]))
            if one and two:
                self.assertEqual(got, not one & two, v)
            elif got:
                self.assertFalse(one & two)


class Guards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.drafts = {}
        for f in GUARDED:
            Built.report(f)
            work = OUT / f.replace(".", "_")
            d = json.loads(next((work / "drafts").glob("*.json")).read_text())
            cls.drafts[f] = d, [c for c in schema.load(work / "contracts-a", check=False).contracts if c["metadata"]["module"] == d["name"]]

    def test_expected_loops_are_proved(self):
        for f, loops in GUARDED.items():
            r = Built.report(f)
            self.assertEqual(set(r["guards"]), loops, r["guards_refused"])
            self.assertEqual(r["guards_refused"], {})
            for x in r["guards"].values():
                self.assertGreater(x["cells"], 0)
                self.assertGreater(len(x["noalias"]), 0)

    def test_vectorized_afterwards(self):
        """The loops that were scalar because of a missing `noalias` are not any more."""
        for f, loops in GUARDED.items():
            v = Built.report(f)["vectorized"]
            for x in loops:
                name = x.split("#")[0]
                self.assertFalse(v["before"][name], x)
                self.assertTrue(v["after"].get(name) or v["after"].get(f"{name}.pare.fast.{x.split('#')[1]}"), x)

    def test_both_solvers(self):
        """No goal and no rewriting step without Bitwuzla and Z3, and none that one of them left open."""
        d, contracts = self.drafts["stream.c"]
        params, facts = apart_guard.prove(d["loops"][0], contracts)
        self.assertFalse(verify.STRICT_SMT)
        self.assertEqual(params, Built.report("stream.c")["guards"]["xor_stream#0"]["noalias"])
        for f in GUARDED:
            for x in Built.report(f)["guards"].values():
                self.assertGreater(x["goals"], 3, x["loop"])  # not counted: goals that are a test of the guard, or that the steps alone decide
                self.assertGreater(x["steps"], 50, x["loop"])

    def refused(self, entry, contracts, what):
        try:
            apart_guard.prove(entry, contracts)
        except (apart_guard.No, verify.Unsupported, KeyError, ValueError, IndexError):
            return
        self.fail(f"proved in spite of a defect: {what}")

    def test_broken_guards_are_refused(self):
        """Every comparison of a guard once with the wrong polarity, once missing, and every size once too small."""
        d, contracts = self.drafts["stream.c"]
        entry = d["loops"][0]
        guard = next(i for i, c in enumerate(contracts) if c["metadata"]["function"] == entry["guard"])
        nodes, tried = contracts[guard]["body"]["nodes"], 0
        for i, n in enumerate(nodes):
            for change in broken(nodes, i):
                bad = copy.deepcopy(contracts)
                bad[guard]["body"]["nodes"][i] = {**n, **change}
                self.refused(entry, bad, f"node {i} {n} -> {change}")
                tried += 1
        self.assertGreater(tried, 8)

    def test_broken_copies_are_refused(self):
        """A copy that computes, reads or writes something else."""
        d, contracts = self.drafts["stream.c"]
        entry = d["loops"][0]
        fast = next(i for i, c in enumerate(contracts) if c["metadata"]["function"] == entry["fast"] and c["kind"] == "loop")
        old = next(i for i, c in enumerate(contracts) if c["metadata"]["function"] == entry["function"] and c["kind"] == "loop")
        for which in (fast, old):
            c = contracts[which]
            store = next(i for i, e in enumerate(c["effects"]) if e["kind"] == "store")
            load = next(i for i, e in enumerate(c["effects"]) if e["kind"] == "load" and e["bytes"] == c["effects"][store]["bytes"])
            bad = copy.deepcopy(contracts)
            bad[which]["effects"][store]["value"] = c["effects"][load]["value"]
            self.refused(entry, bad, "another value is written")
            bad = copy.deepcopy(contracts)
            bad[which]["effects"][store]["addr"] = c["effects"][load]["addr"]
            self.refused(entry, bad, "written somewhere else")
        for change in ({"args": entry["args"][::-1]}, {"cells": entry["cells"][:-1]}, {"cells": [{**x, "offset": x["offset"] + 8} for x in entry["cells"]]}, {"cells": [{**x, "load": entry["cells"][0]["load"]} for x in entry["cells"]]}):
            self.refused({**entry, **change}, contracts, change)

    def test_cells_read_twice(self):
        """A turn that writes several bytes reads the pointer for each of them. That is one cell, or the guard would never say yes."""
        work = OUT / "twice"
        work.mkdir(parents=True, exist_ok=True)
        (work / "twice.c").write_text("""
#include <stddef.h>
#include <stdint.h>
struct pixels { uint8_t *p; size_t n; };
struct layer { struct pixels *top; };
void fill(struct pixels *s, int c) { for (size_t i = 0; i < s->n; i++) { s->p[4 * i] = (uint8_t)c; s->p[4 * i + 1] = (uint8_t)(c >> 8); s->p[4 * i + 2] = (uint8_t)i; s->p[4 * i + 3] = 255; } }
void deep(struct layer *l) { for (size_t i = 0; i < l->top->n; i++) { l->top->p[2 * i] ^= 85; l->top->p[2 * i + 1] ^= 170; } }
""")
        r = driver.compile_file(work / "twice.c", work, (*driver.FLAGS, "-fPIC"))
        self.assertEqual(set(r["guards"]), {"fill#0"}, (r["guards_refused"], r["guards_not_drafted"]))
        self.assertEqual(counted((work / "pare.ll").read_text())[1], 1, "LLVM found that the guard always says no")
        self.assertTrue(r["vectorized"]["after"].get("fill.pare.fast.0"))
        self.assertIn("deep#0", r["guards_not_drafted"])  # `top` is read again after a store, so `top->n` might be somewhere else by then
        # Two cells that are said to be the same one, but lie at different places
        d = json.loads(next((work / "drafts").glob("*.json")).read_text())
        contracts = [c for c in schema.load(work / "contracts-a", check=False).contracts if c["metadata"]["module"] == d["name"]]
        entry = next(x for x in d["loops"] if x["id"] == "fill#0")
        apart_guard.prove(entry, contracts)
        for k, x in enumerate(entry["cells"]):
            for y in entry["cells"]:
                if x["offset"] != y["offset"]:
                    self.refused({**entry, "cells": [{**z, "offset": y["offset"]} if z is x else z for z in entry["cells"]]}, contracts, f"cell {k} moved")

    def test_changed_plans_are_refused(self):
        """The plugin does nothing unless the plan is the one that was proved, for this module."""
        Built.report("stream.c")
        work = OUT / "stream_c"
        plan, plain = json.loads((work / "guard_plan.json").read_text()), work / "none.ll"
        driver.opt(work / "raw.ll", plain)
        loop = plan["loops"][0]
        bad = {"noalias": {**plan, "loops": [{**loop, "noalias": [0]}]}, "digest": {**plan, "loops": [{**loop, "digest": "0" * 64}]}, "proof": {**plan, "loops": [{**loop, "proof": ""}]},
               "module": {**plan, "module": "0" * 64}, "version": {**plan, "version": 2}, "loop": {**plan, "loops": [{**loop, "id": "ring_write#0"}]}}
        for what, p in bad.items():
            (work / "bad.json").write_text(json.dumps(p))
            r = driver.opt(work / "raw.ll", work / "bad.ll", load=True, PARE_GUARD_PLAN=work / "bad.json")
            self.assertIn("plan refused, nothing is changed:", r.stderr, what)
            self.assertEqual((work / "bad.ll").read_text(), plain.read_text(), what)
        # A plan with a correct seal for another draft: the loop is left alone
        apart_guard.write_plan(work / "bad.json", plan["module"], [{**loop, "digest": "0" * 64}])
        driver.opt(work / "raw.ll", work / "bad.ll", load=True, PARE_GUARD_PLAN=work / "bad.json")
        self.assertNotIn(".pare.fast.", (work / "bad.ll").read_text())
        # A multi-module plan ignores absent functions. Keep the function name
        # and seal the plan for a different module so the guard logs the mismatch.
        Built.report("image.c")
        other = json.loads((OUT / "image_c/guard_plan.json").read_text())["module"]
        apart_guard.write_plan(work / "bad.json", other, [loop])
        log = work / "wrong-module.jsonl"
        log.unlink(missing_ok=True)
        driver.opt(work / "raw.ll", work / "bad.ll", load=True, PARE_GUARD_PLAN=work / "bad.json", EVIS_LOG=log)
        self.assertEqual((work / "bad.ll").read_text(), plain.read_text())
        events = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertIn(("clang_guard", loop["id"], "skipped", "the plan was proved for another module"),
                      [(e["engine"], e.get("loop"), e["action"], e["why"]) for e in events])

    def test_loops_that_must_stay(self):
        """ring_write stores its own index in every turn. There is nothing to hold."""
        r = Built.report("stream.c")
        self.assertIn("ring_write#0", r["guards_not_drafted"])


def broken(nodes, i):
    """Changes to one node of a guard that make it say yes too often."""
    n = nodes[i]
    if n["op"] in ("uge", "ule", "ugt", "ult"):
        yield {"op": {"uge": "ult", "ule": "ugt", "ugt": "ule", "ult": "uge"}[n["op"]]}  # the convention of LLVM's own checks
    if n["op"] == "and" and n["w"] == 1:
        yield {"op": "or"}
    if n["op"] == "icmp":
        yield {"pred": {"uge": "ult", "ule": "ugt", "ugt": "ule", "ult": "uge"}[n["pred"]]}


class Pipeline(unittest.TestCase):
    def test_control(self):
        """Without a plan the plugins change nothing."""
        r = Built.report("stream.c")
        self.assertTrue(Path(r["object"]).exists())
        work = OUT / "stream_c"
        driver.opt(work / "raw.ll", work / "none.ll")
        driver.opt(work / "raw.ll", work / "loaded.ll", load=True)
        self.assertEqual((work / "none.ll").read_text(), (work / "loaded.ll").read_text())

    def test_kernels(self):
        for f, kinds in KERNELS.items():
            r = Built.report(f)
            self.assertEqual(sorted(x["kind"] for x in r["lowered"] if x["action"] == "lowered" and x["kind"] != "scan"), kinds, r["kernels_refused"])

    def test_contracts_are_complete(self):
        """Layer 1 describes every loop of our own files completely."""
        for f in bench_c.OWN:
            Built.report(f)
            for c in schema.load(OUT / f.replace(".", "_") / "contracts-a", check=False).contracts:
                if c["kind"] == "loop":
                    self.assertTrue(schema.full(c), (f, c["metadata"]["function"], c["unaccounted"]))

    def test_command_line(self):
        """A C program from its source to its output."""
        work = OUT / "cli"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        (work / "main.c").write_text("""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
struct buffer { uint8_t *data; size_t len; };
__attribute__((noinline)) void add(struct buffer *b, int k) { for (size_t i = 0; i < b->len; i++) b->data[i] = (uint8_t)(b->data[i] * 3 + k); }
__attribute__((noinline)) void mark(struct buffer *b) { for (size_t i = 0; i < b->len; i++) { b->data[4 * i] = i ? 0 : 40; b->data[4 * i + 1] = 0; b->data[4 * i + 2] = 0; b->data[4 * i + 3] = 0; } }
int main(void) {
  static uint8_t x[1000], y[1000];
  struct buffer b = {x, sizeof x};
  for (int i = 0; i < 1000; i++) x[i] = (uint8_t)i;
  add(&b, 7);
  union { struct buffer b; uint8_t raw[256]; } u;          /* the buffer lies over its own header */
  memset(&u, 0, sizeof u);
  u.b.data = u.raw + 8; u.b.len = 1;                       /* its first byte is the lowest one of len */
  add(&u.b, 0);                                            /* len becomes 3, and so the loop has three turns */
  union { struct buffer b; uint8_t raw[512]; } w;          /* the same with four bytes per turn: len is 64 and becomes 40 */
  memset(&w, 7, sizeof w);
  w.b.data = w.raw + 8; w.b.len = 64;
  mark(&w.b);
  struct buffer c = {y, 200};
  memset(y, 7, sizeof y);
  mark(&c);
  unsigned long s = 0;
  for (int i = 0; i < 1000; i++) s = s * 31 + x[i] + 5 * y[i];
  int left = 0;
  for (int i = 8; i < 512; i++) left += w.raw[i] == 7;
  printf("%lu %d %zu %d\\n", s, u.raw[8], w.b.len, left);
  return 0;
}
""")
        r = subprocess.run([sys.executable, "-B", ROOT / "tools/pare_clang/driver.py", work / "main.c", "-o", work / "main.o", "--work", work / "w"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertIn("guard    add#0: proved", r.stdout)
        self.assertIn("guard    mark#0: proved", r.stdout)
        driver.run("gcc", work / "main.o", "-o", work / "pare")
        driver.run("gcc", "-O1", work / "main.c", "-o", work / "gcc")
        said = driver.run(work / "pare").stdout
        self.assertEqual(said, driver.run(work / "gcc").stdout)
        self.assertEqual(said.split()[2:], ["40", str(504 - 160)])


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.libs = Built.libraries()

    def test_places(self):
        """Empty, short, unaligned, and next to pages without access."""
        r = child("places", *self.libs)
        self.assertGreater(r["calls"], 5000)
        for name in bench_c.GROUPS["missing noalias"]:
            self.assertGreater(r["fast"][name], 0, name)

    def test_overlap(self):
        r = child("overlap", *self.libs)
        self.assertGreater(r["calls"], 3000)
        self.assertEqual(r["wrong"], [])

    def test_exact(self):
        """dst = src + 1, src - 1 and src go back to the old loop, and so does everything up to the last common byte. One byte further it is fast."""
        self.assertEqual(child("exact", *self.libs), {"src + 1": 0, "src - 1": 0, "src": 0, "src + n - 1": 0, "src - n + 1": 0, "src + n": 1, "src - n": 1, "31 bytes": 0, "32 bytes": 1})

    def test_programs(self):
        """jsmn, cJSON, miniz, lodepng and AES on random documents and images."""
        r = child("programs", *self.libs)
        self.assertEqual(r["calls"], 60 * 10)
        self.assertGreater(r["fast"]["lodepng_encode"], 0)

    def test_cells(self):
        """A store that hits the length or a pointer of the loop itself."""
        r = child("cells", *self.libs)
        for what, yes in r["fast"].items():
            (self.assertGreater if what.endswith("apart") else self.assertEqual)(yes, 0, what)


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    os.environ.setdefault("PARE_BUILD_JOBS", "1")
    if sys.argv[1:2] == ["--child"]:
        print(json.dumps({"places": native_places, "overlap": native_overlap, "exact": native_exact, "cells": native_cells, "programs": native_programs}[sys.argv[2]](*sys.argv[3:])))
    else:
        unittest.main()
