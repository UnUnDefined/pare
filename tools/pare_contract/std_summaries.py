#!/usr/bin/env python3
"""What the functions of Rust's precompiled library do, for contracts that stop at a call to one of them.

    python3 -B tools/pare_contract/std_summaries.py verify [--workers N] [name filter]   test every summary against the real functions
    python3 -B tools/pare_contract/std_summaries.py list                                 the registry

No summary is written by hand. The rlibs of the installed toolchain contain the LLVM bitcode their machine code was made
from. The extractor (llvm-plugin) describes that bitcode like any other, so the summary of `from_utf8` is the contract of the real
`from_utf8`. What is written by hand is what we expect of it: symbol, ABI, which memory it touches, what it requires. If the
bitcode disagrees with one word of that, the summary is not used.

Four kinds:

  complete    all it does, for every input. Calls to it can be described
  noreturn    a panic or abort. Never comes back. The extractor already turns such a call into a panic exit
  allocates   the allocator. It may return null, unwind or abort, and what it does to memory is not described. A region that calls it
              is never complete: it stays a fast path that ends before the call, and all claims about it require hacks.FAST_PATH
  builtin     libc functions the extractor knows itself. Listed so that this knowledge is tested as well

`verify_all_summaries_against_rustc` calls the compiled functions out of the toolchain's rlibs and runs the contracts on the same
bytes at the same addresses. Result, panic and every byte of memory have to agree. Only what passed is ever used.

A contract without a body cannot be completed from its JSON: a declined one contains nothing, a fast path ends at the call.
`summarize_external_calls(contracts, ir)` therefore needs the code: the `*.no-opt.bc` files that `rustc -Csave-temps` leaves. It repeats
LLVM's pipeline up to the point where the extractor runs, adds the bodies of the verified functions, and extracts again.
"""
import collections
import ctypes
import dataclasses
import functools
import hashlib
import json
import os
import random
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, NamedTuple

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT / "tools"))
from pare_contract import census, hacks, proof_cache, region as regions, schema, verify  # noqa: E402

OUT = ROOT / "target/pare-std-summaries"
MODES = {"CALLS": "1", "UNDEF": "1", "FLOAT": "1", "BLOCKS": "1", "ACYCLIC": "400", "FUNCTION": "1", "LOCS": "1"}  # as in runtime_bench.py
COMPLETE, NORETURN, ALLOCATES, BUILTIN = "complete", "noreturn", "allocates", "builtin"


class Refused(ValueError):
    """The call, the symbol or the code is not what the summary is about."""


@dataclasses.dataclass(frozen=True)
class Summary:
    """`sig`: LLVM's types and the attributes that change how a value is passed. `memory`: argument -> what it points to, `r24` 24 bytes
    that are read, `w#2` as many bytes as argument 2 says, written. `>` adds what is done through pointers found there. Nothing else is touched,
    except constants and, by `noreturn` and `allocates`, whatever the panic hook and the allocator do. `requires` and `valid` say in words
    and as code what the caller has to guarantee beyond the types."""
    path: str
    symbol: str
    kind: str
    sig: str
    memory: dict = dataclasses.field(default_factory=dict)
    requires: str = ""
    valid: Callable = None
    cases: Callable = None  # () -> the calls it is tested with

    @property
    def region(self):
        """The contract, as a region.RegionContract."""
        return library().region(self.symbol)

    def extent(self, i, args):
        """(first, end, is it written) of the memory argument i points to."""
        m = re.match(r"(rw?|w)(#?)(\d+)", self.memory[i])
        return args[i], args[i] + (args[int(m[3])] if m[2] else int(m[3])), "w" in m[1]

    def refuses(self, args, contract=None):
        """Why these arguments are outside of what the summary is about, or None."""
        given = (contract or self.region.contract)["args"]
        if len(args) != len(given):
            return f"{len(args)} arguments instead of {len(given)}"
        for i, (v, a) in enumerate(zip(args, given)):
            low, high = map(int, a.get("range") or (0, 1 << a["w"]))
            if not low <= v < high:
                return f"argument {i} is out of range"
            if a["ptr"] and (a["nonnull"] and not v or v % max(a["align"], 1)):
                return f"argument {i} is null or not aligned"
        spans = [(i, *self.extent(i, args)) for i in self.memory]
        for n, (i, a, b, w) in enumerate(spans):
            for j, c, d, x in spans[:n]:
                if (w or x) and (given[i].get("noalias") or given[j].get("noalias")) and a < d and c < b:
                    return f"arguments {j} and {i} overlap"
        return None if self.valid is None or self.valid(*args) else f"requires: {self.requires}"

    def run(self, args, data, places=None):
        """The contract on integers. Raises Refused for a call that breaks a precondition: about that nothing is known."""
        why = self.refuses(args)
        if why:
            raise Refused(f"{self.path}: {why}")
        return self.region.run(args, data, places)


# -- calls to test with -------------------------------------------------------------------------------------------

class Ref(NamedTuple):
    """Address of byte `off` in buffer number `buf`, or of something the probe has: "loc", "debug", "vtable"."""
    buf: object
    off: int = 0


class Call(NamedTuple):
    """`bufs`: contents, bytes or a tuple of bytes and Refs, with the number of mapped bytes after it. `before`: real calls that prepare them.
    `says`: for a function that does not return, its message, and whether it aborts the process."""
    args: tuple
    bufs: tuple = ()
    before: tuple = ()
    says: str = None
    aborts: bool = False


LENGTHS = (0, 1, 2, 3, 4, 7, 8, 9, 12, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65, 100, 130)
WORD = (0, 1, 2, 7, 8, 9, 10, 99, 100, 101, 999, 1000, 9999, 10000, 10001, 99999, 100000, 10**8 - 1, 10**8, 10**9 - 1, 10**9, 10**16 - 1, 10**16, 10**19)


def _rng(name):
    return random.Random(f"std_summaries {name}")


def _room(n, i=0):
    """Memory for a result. Whatever was in it before is not zero, so that a zero that is not written shows."""
    return _rng((n, i)).randbytes(n), 0


def _edges(w, more=0):
    """Integers of w bits: small ones, around every power of two and of ten, the largest, random ones."""
    r = _rng(w)
    some = {*WORD, *(x + d for k in range(w + 1) for x in (1 << k,) for d in (-1, 0, 1)), *(10**k + d for k in range(40) for d in (-1, 0)), *(r.getrandbits(r.randint(1, w)) for _ in range(more))}
    return sorted(x for x in some if 0 <= x < 1 << w)


def _utf8():
    """Byte strings, valid and not: every kind of lead byte with every kind of second byte, cut off, too long, surrogates."""
    r = _rng("utf8")
    for n in LENGTHS:
        yield b"a" * n
        if n:
            for bad in (0x80, 0xFF, 0x00, 0xC3):
                at = r.randrange(n)
                yield b"z" * at + bytes([bad]) + b"z" * (n - at - 1)
            yield ("aé€😀" * n).encode()[:n]
    leads = (0x00, 0x7F, 0x80, 0xBF, 0xC0, 0xC1, 0xC2, 0xDF, 0xE0, 0xE1, 0xEC, 0xED, 0xEE, 0xEF, 0xF0, 0xF1, 0xF3, 0xF4, 0xF5, 0xFF)
    seconds = (0x00, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xFF)
    for i, (a, b) in enumerate((a, b) for a in leads for b in seconds):
        for j, tail in enumerate((b"", b"\x80", b"\x80\xBF", b"\xC0\x80", b"\x80\x7F")):
            yield b"x" * ((0, 3, 16, 17)[(i + j) % 4]) + bytes([a, b]) + tail
    for a in leads:
        yield bytes([a])
        yield b"0123456789abcdef" + bytes([a])
    for _ in range(60):
        yield "".join(chr(r.choice((r.randrange(1, 0x80), r.randrange(0x80, 0x800), r.randrange(0x800, 0xD800), r.randrange(0x10000, 0x110000)))) for _ in range(r.randrange(1, 40))).encode()


def _slices(strings, args, out=0):
    """One call per string, which lies in a buffer of its own at changing distances from the end of the mapped memory. `out`: size of the result, passed
    first."""
    first = 1 if out else 0
    return [Call((*([Ref(0)] if out else []), *args(Ref(first), len(s))), (*([_room(out, i)] if out else []), (s, (0, 1, 3, 8, 13)[i % 5]))) for i, s in enumerate(strings)]


def _find():
    r = _rng("find")
    for n in LENGTHS:
        for needle, other in ((0x0A, 0x61), (0x00, 0x01), (0x80, 0x00), (0xFF, 0xFE), (0x01, 0x00)):
            for at in ((), (0,), (n - 1,), (n // 2,), (0, n - 1), (n // 3, n // 2 + 1)):
                if all(0 <= x < n for x in at) and (at or needle < 0x80):
                    yield needle, bytes(needle if i in at else other for i in range(n))
    for _ in range(100):
        yield r.randrange(3), bytes(r.choices(range(4), k=r.randrange(90)))


def _points():
    """Code points: ASCII, the ends of blocks and planes, characters with unusual properties, and random ones."""
    r = _rng("points")
    some = {x + d for x in (0, 0x80, 0x100, 0x300, 0x370, 0x1000, 0x1E00, 0x2000, 0x3000, 0xAC00, 0xD7A3, 0xE000, 0x10000, 0x10400, 0x1F600, 0x20000, 0x2A6DF, 0x30000, 0x323AF, 0xE0000, 0xE0100, 0xF0000, 0x110000)
            for d in (-1, 0, 1)} | {*range(0x80), *range(0xAA, 0x100, 7), 0x130, 0x131, 0xDF, 0x149, 0x3A3, 0x3C2, 0x1E9E, 0xFB01, 0xAD, 0x200B, 0x2028, 0xFEFF, 0x34F, 0x61C}
    some |= {r.randrange(0x80, 0x3000) for _ in range(90)} | {r.randrange(0x80, 0x20000) for _ in range(70)} | {r.randrange(0x110000) for _ in range(40)}
    return _chars(some)


def _chars(some):
    return sorted(x for x in some if 0 <= x < 0x110000 and not 0xD800 <= x < 0xE000)


def _code_points(symbol):
    """And the numbers the function compares with: constants of its contract and the starts of the runs in its table, with their neighbours."""
    r, some = library().region(symbol), set(_points())
    for c in (r.contract, *(x.contract for x in r.below())):
        inner = {int(n["v"]) for n in c["body"]["nodes"] if n["op"] == "const" and n["w"] == 32}
        inner |= {int.from_bytes(raw[k:k + 4], "little") & 0x1FFFFF for g in c["globals"] if g["bytes"] and g["size"] % 4 == 0 and g["size"] < 400 for raw in [bytes.fromhex(g["bytes"])] for k in range(0, len(raw), 4)}
        some |= {x + d for x in inner for d in (-1, 0, 1)}
    return [Call((c,)) for c in _chars(some)]


def _case_changes():
    """Characters that change with their case, one in five of them, all that become several characters, and their neighbours."""
    change = [c for c in _chars(range(0x80, 0x1F000)) if chr(c).lower() != chr(c) or chr(c).upper() != chr(c)]
    return _chars({*_points(), *(c + d for c in change[::5] for d in (-1, 0, 1)), *(c for c in change if len(chr(c).lower()) > 1 or len(chr(c).upper()) > 1)})


def _cased():
    return [Call((Ref(0), c), (_room(12, c),)) for c in _case_changes()]


def _digits(w, most):
    """A buffer of exactly the size the longest number needs, and a larger one."""
    return lambda: [Call((v, Ref(0), most + 9 * (i % 2)), (_room(most + 9 * (i % 2), i),)) for i, v in enumerate(_edges(w, 150) if w > 8 else range(256))]


def _later():
    """A point in time plus a duration, up to and beyond the last representable one."""
    r, big = _rng("later"), 1 << 63
    secs = (0, 1, 1700000000, big - 2, big - 1, big, big + 1, 2 * big - 2, 2 * big - 1)
    some = [(s, n, d, m) for s in secs for d in secs for n, m in ((0, 0), (999999999, 1), (999999999, 999999999), (500000000, 499999999))]
    return some + [(r.getrandbits(64), r.randrange(10**9), r.getrandbits(r.randint(1, 64)), r.randrange(10**9)) for _ in range(100)]


def _add_time():
    return [Call((*x, Ref("loc"))) for x in _later()]


def _checked_time():
    return [Call((Ref(0), d, m), ((struct.pack("<QII", s, n, 0xA5A5A5A5), 0),)) for s, n, d, m in _later()]


def _layouts():
    top = 1 << 63
    return [Call((1 << a, s)) for a in (0, 1, 2, 3, 4, 5, 8, 12, 20, 40, 61, 62) for s in sorted({0, 1, 7, 8, 9, 15, 16, 17, 100, 4095, 4096, *(top - (1 << a) - d for d in (0, 1, 15, 16, 17, 24, 32))}) if 0 <= s <= top - (1 << a)] + [
        Call((1 << a, _rng(a, ).getrandbits(40 + a % 20))) for a in range(0, 40)] + [Call((1 << a, _rng(-a).getrandbits(12))) for a in range(0, 60)]


def _searches():
    r = _rng("searches")
    pairs = [(h, n) for h in (b"", b"a", b"abcabcabd", b"aaaaaaaaaaaaaaaaaaaab", "naïve café".encode(), b"x" * 70) for n in (b"", b"a", b"ab", b"abcabd", b"aaab", b"baaa", b"abab", b"ababab", b"abcab", "é".encode(), b"q" * 40, b"ab" * 20, b"aab" * 13)]
    for _ in range(220):
        k = r.choice((1, 2, 2, 3))
        pairs.append((bytes(r.choices(b"abc"[:k], k=r.randrange(60))), bytes(r.choices(b"abc"[:k], k=r.randrange(1, 45)))))
    return [Call((Ref(0), Ref(1), len(h), Ref(2), len(n)), (_room(104, i), (h, i % 9), (n, i % 7))) for i, (h, n) in enumerate(pairs)]


def _lowercase_next():
    return [Call((Ref(0),), (_room(32, i),), (("pare_to_lowercase", (Ref(0), c)), *(("next", (Ref(0),)),) * k)) for i, c in enumerate(_points()) for k in (range(5) if len(chr(c).lower()) > 1 or i % 20 == 0 else (i % 4,))]


def _formatters():
    r = _rng("formatters")
    return [Call((Ref(0),), ((struct.pack("<I", c | r.getrandbits(11) << 21) + r.randbytes(20), 0),)) for c in _points()]


def _drains():
    r, out = _rng("drains"), []
    for i in range(260):
        n = r.choice(LENGTHS)
        a, b = sorted((r.choice((0, n, r.randint(0, n))), r.choice((0, n, r.randint(0, n)))))
        text = bytes(r.choices(range(32, 127), k=n)) + bytes(r.randrange(20))
        out.append(Call((Ref(2),), ((text or b"\0", 0), _room(24, i), _room(40, i)), (("pare_string", (Ref(1), Ref(0), n, len(text or b"\0"))), ("pare_drain", (Ref(2), Ref(1), a, b)))))
    return out


PATHS = b"|/|//|.|..|a|/a|a/|a//b|./a|a/.|a/./b|../a|/../a|/.|/./|a/b/c|/usr/lib/x86_64-linux-gnu/libc.so.6|a/..|.a|a.|...|/a/./../b//c/.|C:\\a|a\0b".split(b"|")


def _paths():
    r = _rng("paths")
    return PATHS + [b"".join(r.choices((b"/", b"//", b".", b"..", b"a", b"bc", b"/./"), k=r.randrange(1, 9))) for _ in range(190)]


def _next_component():
    return [Call((Ref(0), Ref(1)), (_room(56, i), _room(64, i), (p, i % 3)), (("_RNvMs16_NtCs7Kr3QAYZTSC_3std4pathNtB6_4Path10components", (Ref(1), Ref(2), len(p))), *(("next", (Ref(0), Ref(1))),) * k))
            for i, p in enumerate(_paths()) for k in (0, 1, 2, 4)[:2 if i > 40 else 4]]


def _tagged():
    return [Call((x,)) for x in sorted({y & ~7 for y in _edges(64, 100)} - {0})]


def _compared():
    r = _rng("compared")
    for n in LENGTHS:
        x = r.randbytes(n)
        yield x, x
        for at in {0, n // 2, n - 1} if n else ():
            for d in (1, 0x80, 0xFF):
                yield x, x[:at] + bytes([x[at] ^ d]) + r.randbytes(n - at - 1)


def _pairs():
    return [Call((Ref(0), Ref(1), len(x)), ((x, i % 5), (y, i % 7))) for i, (x, y) in enumerate(_compared())]


def _panics(*calls):
    """(arguments, message). A text among the arguments is passed as pointer and length."""
    def one(args, says, aborts=False):
        given, bufs = [], []
        for a in args:
            if isinstance(a, str):
                given += [Ref(len(bufs)), len(a)]
                bufs.append((a.encode(), 0))
            elif isinstance(a, bytes):  # a value passed by reference
                given.append(Ref(len(bufs)))
                bufs.append((a, 0))
            else:
                given.append(a)
        return Call(tuple(given), tuple(bufs), (), says, aborts)
    return lambda: [one(*c) for c in calls]


# -- the registry ----------------------------------------------------------------------------------------------------

LOC, DEBUG = Ref("loc"), (Ref("debug"), Ref("vtable"))
FIVE, SIX = struct.pack("<Q", 5), struct.pack("<Q", 6)
NOT_EQUAL = "assertion `left == right` failed\n  left: 5\n right: 6"


def _lookup(table):
    return Summary(f"core::unicode::unicode_data::{table}::lookup_slow", f"_RNvNtNtNtCshsQAVp5ESaY_4core7unicode12unicode_data{len(table)}{table}11lookup_slow", COMPLETE, "zeroext i1 (i32)",
                   requires="a char", valid=_is_char, cases=lambda: _code_points(f"_RNvNtNtNtCshsQAVp5ESaY_4core7unicode12unicode_data{len(table)}{table}11lookup_slow"))


def _is_char(*args):
    return not 0xD800 <= args[-1] < 0xE000


def _shown(ty, symbol, w, most):
    return Summary(f"<{ty}>::_fmt", symbol, COMPLETE, f"{{ ptr, i64 }} (i{w}, ptr, i64)", {1: "w#2"}, f"the buffer has room for {most} digits", lambda v, p, n: n >= most, _digits(w, most))


def _const(name, says):
    return Summary(f"core::panicking::panic_const::panic_const_{name}", f"_RNvNtNtCshsQAVp5ESaY_4core9panicking11panic_const{len(name) + 12}panic_const_{name}", NORETURN, "void (ptr)", {0: "r24>r"}, cases=_panics(((LOC,), f"attempt to {says}")))


def _index(symbol, path, says):
    return Summary(path, symbol, NORETURN, "void (i64, i64, ptr)", {2: "r24>r"}, cases=_panics(((7, 3, LOC), says)))


def _assert(ty, symbol):
    return Summary(f"core::panicking::assert_failed::<{ty}, {ty}>", symbol, NORETURN, "void (i8, ptr, ptr, ptr, ptr, ptr)", {1: "r4", 2: "r4", 5: "r24>r"}, cases=_panics(((0, FIVE, SIX, 0, 0, LOC), NOT_EQUAL)))


STD_SUMMARIES = {s.symbol: s for s in (
    # bytes and text
    Summary("core::str::converts::from_utf8", "_RNvNtNtCshsQAVp5ESaY_4core3str8converts9from_utf8", COMPLETE, "void (ptr sret([24 x i8]), ptr, i64)", {0: "w24", 1: "r#2"},
            cases=lambda: _slices(_utf8(), lambda p, n: (p, n), 24)),
    Summary("core::slice::memchr::memchr_aligned", "_RNvNtNtCshsQAVp5ESaY_4core5slice6memchr14memchr_aligned", COMPLETE, "{ i64, i64 } (i8, ptr, i64)", {1: "r#2"}, "at least 16 bytes: it computes len - 16", lambda c, p, n: n >= 16,
            cases=lambda: [Call((c, Ref(0), len(s)), ((s, i % 9),)) for i, (c, s) in enumerate(_find()) if len(s) >= 16]),
    Summary("core::slice::memchr::memrchr_aligned", "_RNvNtNtCshsQAVp5ESaY_4core5slice6memchr15memrchr_aligned", COMPLETE, "{ i64, i64 } (i8, ptr, i64)", {1: "r#2"},
            cases=lambda: [Call((c, Ref(0), len(s)), ((s, i % 9),)) for i, (c, s) in enumerate(_find())]),
    Summary("core::str::count::char_count_general_case", "_RNvNtNtCshsQAVp5ESaY_4core3str5count23char_count_general_case", COMPLETE, "i64 (ptr, i64)", {0: "r#1"}, cases=lambda: _slices(_utf8(), lambda p, n: (p, n))),
    Summary("<core::str::pattern::StrSearcher>::new", "_RNvMsu_NtNtCshsQAVp5ESaY_4core3str7patternNtB5_11StrSearcher3new", COMPLETE, "void (ptr sret([104 x i8]), ptr, i64, ptr, i64)",
            {0: "w104", 1: "r#2", 3: "r#4"}, "two texts, each at most isize::MAX long", lambda o, h, n, x, m: max(n, m) < 1 << 63, _searches),
    Summary("<u8 as <[MaybeUninit<_>]>::write_default::DefaultSpec>::write_default", "_RNvXs0_NvMs2_NtNtCshsQAVp5ESaY_4core3mem12maybe_uninitSINtBb_11MaybeUninitpE13write_defaulthNtB5_11DefaultSpec13write_default", COMPLETE,
            "{ ptr, i64 } (ptr, i64)", {0: "w#1"}, cases=lambda: [Call((Ref(0), n), ((_rng(n + s).randbytes(n), s),)) for n in range(0, 131, 5) for s in range(9)]),
    Summary("<alloc::string::String as From<Box<str>>>::from", "_RNvXsN_NtCsaShv9IV0ntU_5alloc6stringNtB5_6StringINtNtCshsQAVp5ESaY_4core7convert4FromINtNtB7_5boxed3BoxeEE4from", COMPLETE, "void (ptr sret([24 x i8]), ptr, i64)", {0: "w24"},
            cases=lambda: _slices([b"s" * (n % 131) for n in range(260)], lambda p, n: (p, n), 24)),
    Summary("<alloc::string::Drain as Drop>::drop", "_RNvXs18_NtCsaShv9IV0ntU_5alloc6stringNtB6_5DrainNtNtNtCshsQAVp5ESaY_4core3ops4drop4Drop4drop", COMPLETE, "void (ptr)", {0: "r40>rw"}, "a Drain of a live String", cases=_drains),
    # characters
    *map(_lookup, ("alphabetic", "case_ignorable", "cf", "cn_planes_0_3", "default_ignorable_code_point", "grapheme_extend", "lt", "n")),
    Summary("core::unicode::unicode_data::conversions::to_lower", "_RNvNtNtNtCshsQAVp5ESaY_4core7unicode12unicode_data11conversions8to_lower", COMPLETE, "void (ptr sret([12 x i8]), i32)", {0: "w12"}, "a char", _is_char, _cased),
    Summary("core::unicode::unicode_data::conversions::to_upper", "_RNvNtNtNtCshsQAVp5ESaY_4core7unicode12unicode_data11conversions8to_upper", COMPLETE, "void (ptr sret([12 x i8]), i32)", {0: "w12"}, "a char", _is_char, _cased),
    Summary("<core::char::ToLowercase as Iterator>::next", "_RNvXsO_NtCshsQAVp5ESaY_4core4charNtB5_11ToLowercaseNtNtNtNtB7_4iter6traits8iterator8Iterator4next", COMPLETE, "i32 (ptr)", {0: "rw32"}, "a ToLowercase", cases=_lowercase_next),
    # numbers, sizes, time
    _shown("u8", "_RNvMs0_NtNtNtCshsQAVp5ESaY_4core3fmt3num3imph4__fmt", 8, 3),
    _shown("u16", "_RNvMs5_NtNtNtCshsQAVp5ESaY_4core3fmt3num3impt4__fmt", 16, 5),
    _shown("u32", "_RNvMsa_NtNtNtCshsQAVp5ESaY_4core3fmt3num3impm4__fmt", 32, 10),
    _shown("u64", "_RNvMsf_NtNtNtCshsQAVp5ESaY_4core3fmt3num3impy4__fmt", 64, 20),
    _shown("usize", "_RNvMsk_NtNtNtCshsQAVp5ESaY_4core3fmt3num3impj4__fmt", 64, 20),
    _shown("u128", "_RNvMs0_NtNtCshsQAVp5ESaY_4core3fmt3numo4__fmt", 128, 39),
    Summary("<core::fmt::Formatter>::fill", "_RNvMsa_NtCshsQAVp5ESaY_4core3fmtNtB5_9Formatter4fill", COMPLETE, "i32 (ptr)", {0: "r24"}, "a Formatter", cases=_formatters),
    Summary("core::slice::sort::stable::drift::sqrt_approx", "_RNvNtNtNtNtCshsQAVp5ESaY_4core5slice4sort6stable5drift11sqrt_approx", COMPLETE, "i64 (i64)", cases=lambda: [Call((n,)) for n in _edges(64, 200)]),
    Summary("alloc::sync::arcinner_layout_for_value_layout", "_RNvNtCsaShv9IV0ntU_5alloc4sync32arcinner_layout_for_value_layout", COMPLETE, "{ i64, i64 } (i64, i64)",
            requires="a Layout: the alignment is a power of two and the size, rounded up to it, at most isize::MAX", valid=lambda a, s: a & a - 1 == 0 and s <= (1 << 63) - a, cases=_layouts),
    Summary("<core::io::error::repr::Repr>::new_custom", "_RNvMs0_NtNtNtCshsQAVp5ESaY_4core2io5error4reprNtB5_4Repr10new_custom", COMPLETE, "ptr (ptr)", requires="a pointer to a Custom: not null, a multiple of 8", valid=lambda p: p and p % 8 == 0, cases=_tagged),
    Summary("<std::time::SystemTime as Add<Duration>>::add", "_RNvXs6_NtCs7Kr3QAYZTSC_3std4timeNtB5_10SystemTimeINtNtNtCshsQAVp5ESaY_4core3ops5arith3AddNtNtBS_4time8DurationE3add", COMPLETE, "{ i64, i32 } (i64, i32, i64, i32, ptr)", {4: "r24>r"}, cases=_add_time),
    Summary("<std::time::SystemTime>::checked_add", "_RNvMs5_NtCs7Kr3QAYZTSC_3std4timeNtB5_10SystemTime11checked_add", COMPLETE, "{ i64, i32 } (ptr, i64, i32)", {0: "r16"}, cases=_checked_time),
    Summary("<std::time::SystemTime>::checked_sub", "_RNvMs5_NtCs7Kr3QAYZTSC_3std4timeNtB5_10SystemTime11checked_sub", COMPLETE, "{ i64, i32 } (ptr, i64, i32)", {0: "r16"}, cases=_checked_time),
    Summary("<std::time::Instant>::checked_add", "_RNvMNtCs7Kr3QAYZTSC_3std4timeNtB2_7Instant11checked_add", COMPLETE, "{ i64, i32 } (ptr, i64, i32)", {0: "r16"}, cases=_checked_time),
    Summary("<std::time::Instant>::checked_sub", "_RNvMNtCs7Kr3QAYZTSC_3std4timeNtB2_7Instant11checked_sub", COMPLETE, "{ i64, i32 } (ptr, i64, i32)", {0: "r16"}, cases=_checked_time),
    # paths
    Summary("<std::path::Path>::components", "_RNvMs16_NtCs7Kr3QAYZTSC_3std4pathNtB6_4Path10components", COMPLETE, "void (ptr sret([64 x i8]), ptr, i64)", {0: "w64", 1: "r#2"}, cases=lambda: _slices(_paths(), lambda p, n: (p, n), 64)),
    Summary("<std::path::Path>::is_absolute", "_RNvMs16_NtCs7Kr3QAYZTSC_3std4pathNtB6_4Path11is_absolute", COMPLETE, "zeroext i1 (ptr, i64)", {0: "r#1"}, cases=lambda: _slices(_paths(), lambda p, n: (p, n))),
    Summary("<std::path::Components as Iterator>::next", "_RNvXsi_NtCs7Kr3QAYZTSC_3std4pathNtB5_10ComponentsNtNtNtNtCshsQAVp5ESaY_4core4iter6traits8iterator8Iterator4next", COMPLETE, "void (ptr sret([56 x i8]), ptr)", {0: "rw56", 1: "rw64>r"},
            "a Components of a live Path", cases=_next_component),
    # panics and aborts
    Summary("core::panicking::panic", "_RNvNtCshsQAVp5ESaY_4core9panicking5panic", NORETURN, "void (ptr, i64, ptr)", {0: "r#1", 2: "r24>r"}, cases=_panics((("it broke", LOC), "it broke"), (("", LOC), ""))),
    Summary("core::panicking::panic_fmt", "_RNvNtCshsQAVp5ESaY_4core9panicking9panic_fmt", NORETURN, "void (ptr, ptr, ptr)", {2: "r24>r"}, "fmt::Arguments. A text of n bytes is a pointer and 2n + 1", cases=lambda: [Call((Ref(0), 2 * 8 + 1, LOC), ((b"it broke", 0),), (), "it broke")]),
    Summary("core::panicking::panic_bounds_check", "_RNvNtCshsQAVp5ESaY_4core9panicking18panic_bounds_check", NORETURN, "void (i64, i64, ptr)", {2: "r24>r"},
            cases=_panics(((7, 3, LOC), "index out of bounds: the len is 3 but the index is 7"), ((0, 0, LOC), "index out of bounds: the len is 0 but the index is 0"), ((2**64 - 1, 2**63 - 1, LOC), f"index out of bounds: the len is {2**63 - 1} but the index is {2**64 - 1}"))),
    Summary("core::slice::index::slice_index_fail", "_RNvNtNtCshsQAVp5ESaY_4core5slice5index16slice_index_fail", NORETURN, "void (i64, i64, i64, ptr)", {3: "r24>r"},
            cases=_panics(((5, 9, 3, LOC), "range start index 5 out of range for slice of length 3"), ((1, 9, 3, LOC), "range end index 9 out of range for slice of length 3"), ((2, 1, 3, LOC), "slice index starts at 2 but ends at 1"))),
    Summary("core::str::slice_error_fail", "_RNvNtCshsQAVp5ESaY_4core3str16slice_error_fail", NORETURN, "void (ptr, i64, i64, i64, ptr)", {0: "r#1", 4: "r24>r"},
            cases=_panics((("abc", 0, 9, LOC), "end byte index 9 is out of bounds for string of length 3"), (("abc", 2, 1, LOC), "byte range starts at 2 but ends at 1"))),
    Summary("core::option::unwrap_failed", "_RNvNtCshsQAVp5ESaY_4core6option13unwrap_failed", NORETURN, "void (ptr)", {0: "r24>r"}, cases=_panics(((LOC,), "called `Option::unwrap()` on a `None` value"))),
    Summary("core::option::expect_failed", "_RNvNtCshsQAVp5ESaY_4core6option13expect_failed", NORETURN, "void (ptr, i64, ptr)", {0: "r#1", 2: "r24>r"}, cases=_panics((("expected it", LOC), "expected it"))),
    Summary("core::result::unwrap_failed", "_RNvNtCshsQAVp5ESaY_4core6result13unwrap_failed", NORETURN, "void (ptr, i64, ptr, ptr, ptr)", {0: "r#1", 3: "r32>r", 4: "r24>r"}, cases=_panics((("no luck", *DEBUG, LOC), "no luck: 5"))),
    *(_const(n, s) for n, s in (("div_by_zero", "divide by zero"), ("rem_by_zero", "calculate the remainder with a divisor of zero"), ("div_overflow", "divide with overflow"), ("rem_overflow", "calculate the remainder with overflow"),
                                ("add_overflow", "add with overflow"), ("sub_overflow", "subtract with overflow"), ("mul_overflow", "multiply with overflow"), ("neg_overflow", "negate with overflow"),
                                ("shl_overflow", "shift left with overflow"), ("shr_overflow", "shift right with overflow"))),
    _assert("usize", "_RINvNtCshsQAVp5ESaY_4core9panicking13assert_failedjjEB4_"),
    _assert("u64", "_RINvNtCshsQAVp5ESaY_4core9panicking13assert_failedyyEB4_"),
    _assert("i32", "_RINvNtCshsQAVp5ESaY_4core9panicking13assert_failedllECs7Kr3QAYZTSC_3std"),
    Summary("core::panicking::assert_failed_inner", "_RNvNtCshsQAVp5ESaY_4core9panicking19assert_failed_inner", NORETURN, "void (i8, ptr, ptr, ptr, ptr, ptr, ptr, ptr)", {2: "r32>r", 4: "r32>r", 7: "r24>r"},
            cases=_panics(((1, *DEBUG, *DEBUG, 0, 0, LOC), "assertion `left != right` failed\n  left: 5\n right: 5"))),
    Summary("core::slice::sort::shared::smallsort::panic_on_ord_violation", "_RNvNtNtNtNtCshsQAVp5ESaY_4core5slice4sort6shared9smallsort22panic_on_ord_violation", NORETURN, "void ()", cases=_panics(((), "user-provided comparison function does not correctly implement a total order"))),
    Summary("core::cell::panic_already_borrowed", "_RNvNtCshsQAVp5ESaY_4core4cell22panic_already_borrowed", NORETURN, "void (ptr)", {0: "r24>r"}, cases=_panics(((LOC,), "RefCell already borrowed"))),
    Summary("core::num::from_ascii_bytes_radix_panic", "_RNvNtCshsQAVp5ESaY_4core3num28from_ascii_bytes_radix_panic", NORETURN, "void (i32, ptr)", {1: "r24>r"}, cases=_panics(((99, LOC), "from_ascii_bytes_radix: radix must lie in the range `[2, 36]` - found 99"))),
    Summary("core::num::imp::int_log10::panic_for_nonpositive_argument", "_RNvNtNtNtCshsQAVp5ESaY_4core3num3imp9int_log1030panic_for_nonpositive_argument", NORETURN, "void (ptr)", {0: "r24>r"}, cases=_panics(((LOC,), "argument of integer logarithm must be positive"))),
    _index("_RNvNvNtCshsQAVp5ESaY_4core5slice20copy_from_slice_impl17len_mismatch_fail", "core::slice::copy_from_slice_impl::len_mismatch_fail", "copy_from_slice: source slice length (3) does not match destination slice length (7)"),
    _index("_RNvNvMs_NtCsaShv9IV0ntU_5alloc3vecINtB6_3VecppE6remove13assert_failed", "<alloc::vec::Vec<_, _>>::remove::assert_failed", "removal index (is 7) should be < len (is 3)"),
    _index("_RNvNvMs_NtCsaShv9IV0ntU_5alloc3vecINtB6_3VecppE10insert_mut13assert_failed", "<alloc::vec::Vec<_, _>>::insert_mut::assert_failed", "insertion index (is 7) should be <= len (is 3)"),
    _index("_RNvNvMs_NtCsaShv9IV0ntU_5alloc3vecINtB6_3VecppE9split_off13assert_failed", "<alloc::vec::Vec<_, _>>::split_off::assert_failed", "`at` split index (is 7) should be <= len (is 3)"),
    Summary("std::panicking::begin_panic::<&str>", "_RINvNtCs7Kr3QAYZTSC_3std9panicking11begin_panicReEB4_", NORETURN, "void (ptr, i64, ptr)", {0: "r#1", 2: "r24>r"}, cases=_panics((("it broke", LOC), "it broke"))),
    Summary("std::thread::local::panic_access_error", "_RNvNtNtCs7Kr3QAYZTSC_3std6thread5local18panic_access_error", NORETURN, "void (ptr)", {0: "r24>r"}, cases=_panics(((LOC,), "cannot access a Thread Local Storage value during or after destruction: AccessError"))),
    Summary("alloc::raw_vec::capacity_overflow", "_RNvNtCsaShv9IV0ntU_5alloc7raw_vec17capacity_overflow", NORETURN, "void ()", cases=_panics(((), "capacity overflow"))),
    Summary("alloc::raw_vec::handle_error", "_RNvNtCsaShv9IV0ntU_5alloc7raw_vec12handle_error", NORETURN, "void (i64, i64)", cases=_panics(((0, 0), "capacity overflow"), ((8, 48), "memory allocation of 48 bytes failed", True))),
    Summary("alloc::alloc::handle_alloc_error", "_RNvNtCsaShv9IV0ntU_5alloc5alloc18handle_alloc_error", NORETURN, "void (i64, i64)", cases=_panics(((8, 48), "memory allocation of 48 bytes failed", True))),
    Summary("core::panicking::panic_in_cleanup", "_RNvNtCshsQAVp5ESaY_4core9panicking16panic_in_cleanup", NORETURN, "void ()", cases=_panics(((), "panic in a destructor during cleanup", True))),
    Summary("core::panicking::panic_cannot_unwind", "_RNvNtCshsQAVp5ESaY_4core9panicking19panic_cannot_unwind", NORETURN, "void ()", cases=_panics(((), "panic in a function that cannot unwind", True))),
    Summary("std::process::abort", "_RNvNtCs7Kr3QAYZTSC_3std7process5abort", NORETURN, "void ()", cases=_panics(((), "", True))),
    # the allocator
    Summary("__rustc::__rust_alloc", "_RNvCsiwXPDrQxTLA_7___rustc12___rust_alloc", ALLOCATES, "ptr (i64, i64)"),
    Summary("__rustc::__rust_alloc_zeroed", "_RNvCsiwXPDrQxTLA_7___rustc19___rust_alloc_zeroed", ALLOCATES, "ptr (i64, i64)"),
    Summary("__rustc::__rust_realloc", "_RNvCsiwXPDrQxTLA_7___rustc14___rust_realloc", ALLOCATES, "ptr (ptr, i64, i64, i64)"),
    Summary("__rustc::__rust_dealloc", "_RNvCsiwXPDrQxTLA_7___rustc14___rust_dealloc", ALLOCATES, "void (ptr, i64, i64)"),
    Summary("__rustc::__rust_no_alloc_shim_is_unstable_v2", "_RNvCsiwXPDrQxTLA_7___rustc35___rust_no_alloc_shim_is_unstable_v2", ALLOCATES, "void ()"),
    # libc functions the extractor describes itself, tested through a function that calls them
    Summary("memcmp", "memcmp", BUILTIN, "i32 (ptr, ptr, i64)", {0: "r#2", 1: "r#2"}, "only the sign of the result is used", cases=_pairs),
    Summary("bcmp", "bcmp", BUILTIN, "i32 (ptr, ptr, i64)", {0: "r#2", 1: "r#2"}, "only whether the result is 0 is used", cases=_pairs),
    Summary("memchr", "memchr", BUILTIN, "ptr (ptr, i32, i64)", {0: "r#2"}, cases=lambda: [Call((Ref(0), c, len(s)), ((s, i % 9),)) for i, (c, s) in enumerate(_find())]),
)}

LEFT_OUT = {  # what one might look for here, and why it is not
    "<f64 as FromStr>::from_str, <f32 as FromStr>::from_str": "described, but the result is floating point, which verify.run_concrete takes for any value. It cannot be compared bit for bit",
    "<core::fmt::Formatter>::write_str, core::fmt::write, pad, pad_integral, all of Display and Debug": "call the writer through a vtable, which can do anything",
    "<str>::escape_debug, <std::env::Args as Iterator>::next": "described, but no region that ends at a call to them could be extended",
    "core::str::count::do_count_chars": "the extractor declines it (use_before_definition)",
    "<std::time::Instant>::now, elapsed, duration_since": "ask the clock, or call themselves",
    "alloc::raw_vec::RawVecInner::{finish_grow, reserve}, <RawVec<_>>::grow_one": "call the allocator. Crates have their own copies, which the extractor sees and stops in at the same place",
    "strlen, memrchr of libc": "there is no bitcode to take them from, and no region of any workload calls them",
    "memcpy, memmove, memset": "LLVM intrinsics, never external calls in these crates. The extractor has effects for them",
    "next_code_point, run_utf8_validation, encode_utf8, as_bytes, SlicePartialEq": "always inlined: no call to them is left to describe",
}


# -- matching ----------------------------------------------------------------------------------------------------------

PASSED = re.compile(r"zeroext|signext|inreg|sret\([^()]*\)|byval\([^()]*\)|inalloca\([^()]*\)|preallocated\([^()]*\)|nest|swiftself|swifterror|swiftasync")
CONVENTION = re.compile(r"\b(fastcc|coldcc|tailcc|swiftcc|swifttailcc|preserve_\w+|ghccc|x86_\w+cc|win64cc|cc ?\d+)\b")


def _pieces(text):
    """Split at the commas that are not inside of brackets."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += (ch in "([{<") - (ch in ")]}>")
        if ch == "," and not depth:
            out.append(text[start:i])
            start = i + 1
    return [x.strip() for x in (*out, text[start:]) if x.strip()]


def _type(text):
    """(type, rest) of a parameter."""
    depth = 0
    for i, ch in enumerate(text):
        depth += (ch in "([{<") - (ch in ")]}>")
        if ch == " " and not depth:
            return text[:i], text[i:]
    return text, ""


def signature(line):
    """(symbol, signature) of a `declare` or `define` line of LLVM's text: types, and the attributes that change how something is passed."""
    m = re.match(r'(?:declare|define) (.*?)@("[^"]*"|[\w.$-]+)\((.*)$', line)
    if m is None:
        raise Refused(f"not a function: {line[:80]}")
    depth = 1
    for end, ch in enumerate(m[3]):
        depth += (ch == "(") - (ch == ")")
        if not depth:
            break
    given = [" ".join([t, *PASSED.findall(rest)]) for t, rest in map(_type, _pieces(m[3][:end]))]
    # Before the name: linkage and so on, the convention, attributes of the result, its type. The type is the last word.
    head, words = m[1].strip(), []
    while head:
        word, head = _type(head)
        words.append(word)
        head = head.strip()
    result = [*CONVENTION.findall(m[1]), *(w for w in words[:-1] if PASSED.fullmatch(w)), words[-1]]
    return m[2].strip('"'), f"{' '.join(result)} ({', '.join(given)})"


def why_not(name, sig):
    """Why this function is not one of the registry, or None if it is."""
    s = STD_SUMMARIES.get(name)
    if s is None:
        return f"{name} is not in the registry"
    return None if s.sig == sig else f"{s.path} is {s.sig}, this is {sig}"


def match_std_symbol(name, sig):
    """The Summary of a function with this mangled name and this `signature`, or None. A v0 name contains a hash of the exact standard library, so
    another toolchain never matches."""
    return None if why_not(name, sig) else STD_SUMMARIES[name]


# -- the bitcode of the toolchain ------------------------------------------------------------------------------------------

@functools.lru_cache(1)
def _llvm():
    """Directory of the LLVM tools that belong to this rustc."""
    return Path(subprocess.run(["bash", ROOT / "llvm-plugin/fetch_headers.sh"], capture_output=True, text=True, check=True).stdout.strip())


def _tool(name, *args, **options):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_CONTRACT")}
    env.update(options.pop("env", {}), LD_LIBRARY_PATH=str(_llvm() / "lib"))
    r = subprocess.run([_llvm() / "bin" / name, *args], env=env, capture_output=True, **options)
    if r.returncode:
        raise Refused(f"{name} failed: {r.stderr[-600:].decode(errors='replace')}")
    return r


def _contracts(module, out):
    """Run the extractor on a module as it is, {region id: contract}. The file name becomes the name of the module."""
    out.mkdir()
    _tool("opt", f"-load-pass-plugin={census.plugin()}", "-passes=pare-contract-module", "-disable-output", module.name, cwd=module.parent,
          env={"PARE_CONTRACT_OUT": str(out), **{f"PARE_CONTRACT_{k}": v for k, v in MODES.items()}})
    return _read(out)


def _read(out):
    found = (json.loads(line) for f in sorted(out.glob("*.jsonl")) for line in f.read_text(encoding="utf-8").splitlines())
    return {c["metadata"]["region_id"]: c for c in found if c["schema"] == schema.REGION}


def _below(contracts, start):
    """Region ids a region runs, itself included, and the functions written out in place."""
    seen, inlined, stack = {start}, set(), [start]
    while stack:
        c = contracts.get(stack.pop())
        if c is None:
            continue
        inlined |= {x["callee"] for x in c["metadata"].get("inlined_calls", ())}
        for e in c.get("effects", ()):
            if e["kind"] in schema.CALLS:
                n = e["child" if e["kind"] == "loop_call" else "callee"]
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
    return seen, inlined


@dataclasses.dataclass
class Library:
    """The registry's functions as this toolchain has them. `bodies`: a module with them and the helpers they call, everything else internal."""
    dir: Path
    bodies: Path
    contracts: dict
    signatures: dict
    noreturn: set
    helpers: set
    toolchain: str

    @functools.cached_property
    def _regions(self):
        known = {}
        for k, c in self.contracts.items():
            if c["contract_complete"]:
                known[k] = regions.RegionContract(c, None, known)
        return known

    def region(self, symbol):
        r = self._regions.get(f"{symbol}#fn")
        if r is None:
            raise Refused(f"{symbol} has no contract")
        return r

    def without(self, symbols):
        """The bodies without some functions. Whatever calls them ends there again."""
        if not symbols:
            return self.bodies
        f = self.dir / f"without-{hashlib.sha256(json.dumps(sorted(symbols)).encode()).hexdigest()[:16]}.bc"
        if not f.exists():
            t = Path(tempfile.mkdtemp(dir=self.dir)) / "bodies.bc"
            _tool("llvm-extract", "--delete", *(f"--func={s}" for s in sorted(symbols)), self.bodies, "-o", t)
            t.rename(f)
            t.parent.rmdir()
        return f


@functools.lru_cache(1)
def library():
    """Extract the bodies from the rlibs once per toolchain, extractor and registry."""
    sysroot = Path(subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True, check=True).stdout.strip()) / "lib/rustlib/x86_64-unknown-linux-gnu/lib"
    rlibs = [next(sysroot.glob(f"lib{c}-*.rlib")) for c in ("core", "alloc", "std")]
    toolchain = subprocess.run(["rustc", "-vV"], capture_output=True, text=True, check=True).stdout
    wanted = sorted(s.symbol for s in STD_SUMMARIES.values() if s.kind == COMPLETE)
    h = hashlib.sha256(repr((toolchain, wanted, MODES, 1)).encode())
    for f in (*rlibs, Path(census.plugin())):
        h.update(hashlib.sha256(f.read_bytes()).digest())
    home = OUT / h.hexdigest()[:24]
    if not (home / "index.json").exists():
        OUT.mkdir(parents=True, exist_ok=True)
        d = Path(tempfile.mkdtemp(prefix="new-", dir=OUT))
        parts = []
        for f in rlibs:
            unpacked = d / f.name.split("-")[0]
            unpacked.mkdir()
            _tool("llvm-ar", "x", f, cwd=unpacked)
            for o in sorted(unpacked.glob("*.o")):
                parts.append(o.with_suffix(".bc"))
                _tool("llvm-objcopy", f"--dump-section=.llvmbc={parts[-1]}", o, "/dev/null")
        _tool("llvm-link", "-preserve-bc-uselistorder", *parts, "-o", d / "std.bc")
        everything = _contracts(d / "std.bc", d / "all")
        need = set(wanted)
        for s in wanted:
            seen, inlined = _below(everything, f"{s}#fn")
            need |= {x.split("#")[0] for x in seen} | inlined
        _tool("llvm-extract", "--keep-const-init", *(f"--func={s}" for s in sorted(need)), d / "std.bc", "-o", d / "extracted.bc")
        _tool("opt", "-passes=internalize", f"-internalize-public-api-list={','.join(wanted)}", "-preserve-bc-uselistorder", d / "extracted.bc", "-o", d / "bodies.bc")
        text = _tool("llvm-dis", d / "std.bc", "-o", "-").stdout.decode(errors="replace")
        groups = dict(re.findall(r"^attributes (#\d+) = \{(.*?)\}$", text, re.M))
        sigs, noreturn = {}, []
        for line in re.findall(r"^define .*$", text, re.M):
            name, sig = signature(line)
            if name in STD_SUMMARIES:
                sigs[name] = sig
                if any("noreturn" in groups[g].split() for g in re.findall(r"\) (?:local_unnamed_addr |unnamed_addr )?(#\d+)", line)):
                    noreturn.append(name)
        c = _contracts(d / "bodies.bc", d / "out")
        (d / "index.json").write_text(json.dumps({"contracts": c, "signatures": sigs, "noreturn": noreturn, "helpers": sorted(need - set(wanted)), "toolchain": re.search(r"commit-hash: (\w+)", toolchain)[1]}))
        for x in ("core", "alloc", "std", "all", "out"):
            shutil.rmtree(d / x if (d / x).is_dir() else d / f"lib{x}")
        for x in ("std.bc", "extracted.bc"):
            (d / x).unlink()
        try:
            d.rename(home)
        except OSError:  # somebody else was faster
            shutil.rmtree(d)
    i = json.loads((home / "index.json").read_text())
    return Library(home, home / "bodies.bc", i["contracts"], i["signatures"], set(i["noreturn"]), set(i["helpers"]), i["toolchain"])


# -- the real functions ------------------------------------------------------------------------------------------------------

PROBE = r"""
use std::{fmt::Debug, panic};
type Any = unsafe extern "C-unwind" fn(u64, u64, u64, u64, u64, u64, u64, u64) -> Pair;
#[repr(C)] pub struct Pair(u64, u64);
unsafe extern "C-unwind" { %DECLARED% }
#[unsafe(no_mangle)] pub static PARE_TABLE: [unsafe extern "C-unwind" fn(); %COUNT%] = [%LISTED%];
static SAID: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
#[unsafe(no_mangle)] pub static PARE_LOUD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// 0: it came back, 1: it panicked
#[unsafe(no_mangle)] pub unsafe extern "C" fn pare_call(f: Any, a: *const u64, out: *mut Pair) -> i32 {
    let a = unsafe { std::slice::from_raw_parts(a, 8) };
    match panic::catch_unwind(|| unsafe { f(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]) }) { Ok(p) => { unsafe { out.write(p) }; 0 } Err(_) => 1 }
}
#[unsafe(no_mangle)] pub extern "C" fn pare_quiet() { panic::set_hook(Box::new(|i| { let p = i.payload();
    let s = p.downcast_ref::<String>().cloned().or(p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or("?".into());
    if PARE_LOUD.load(std::sync::atomic::Ordering::Relaxed) { eprintln!("{s}"); }
    *SAID.lock().unwrap() = s; })) }
#[unsafe(no_mangle)] pub unsafe extern "C" fn pare_said(to: *mut u8, room: usize) -> usize { let s = SAID.lock().unwrap(); let n = s.len().min(room); unsafe { s.as_ptr().copy_to(to, n) }; n }
static SEVEN: i32 = 5;
#[unsafe(no_mangle)] pub unsafe extern "C" fn pare_places(out: *mut [usize; 3]) { let d: &'static dyn Debug = &SEVEN;
    let d: [usize; 2] = unsafe { std::mem::transmute(d) }; unsafe { out.write([std::panic::Location::caller() as *const _ as usize, d[0], d[1]]) } }
#[unsafe(no_mangle)] pub unsafe extern "C" fn pare_to_lowercase(out: *mut std::char::ToLowercase, c: u32) { unsafe { out.write(char::from_u32_unchecked(c).to_lowercase()) } }
#[unsafe(no_mangle)] pub unsafe extern "C" fn pare_string(out: *mut String, p: *mut u8, n: usize, room: usize) { unsafe { out.write(String::from_raw_parts(p, n, room)) } }
#[unsafe(no_mangle)] pub unsafe extern "C" fn pare_drain(out: *mut std::string::Drain<'static>, s: *mut String, a: usize, b: usize) { unsafe { out.write((*s).drain(a..b)) } }
unsafe extern "C" { fn memcmp(a: *const u8, b: *const u8, n: usize) -> i32; fn bcmp(a: *const u8, b: *const u8, n: usize) -> i32; fn memchr(a: *const u8, c: i32, n: usize) -> *const u8; }
#[unsafe(no_mangle)] pub unsafe extern "C" fn pare_memcmp(a: *const u8, b: *const u8, n: usize) -> i32 { let r = unsafe { memcmp(a, b, n) }; if r < 0 { 2 } else { (r > 0) as i32 } }
#[unsafe(no_mangle)] pub unsafe extern "C" fn pare_bcmp(a: *const u8, b: *const u8, n: usize) -> bool { unsafe { bcmp(a, b, n) == 0 } }
#[unsafe(no_mangle)] pub unsafe extern "C" fn pare_memchr(a: *const u8, c: i32, n: usize) -> *const u8 { unsafe { memchr(a, c, n) } }
#[unsafe(no_mangle)] pub extern "C" fn pare_boxed(x: u64) -> *mut u64 { Box::into_raw(Box::new(x)) }
#[unsafe(no_mangle)] pub extern "C" fn pare_pushed(v: &mut Vec<u64>, x: u64) { v.push(x) }
"""


@functools.lru_cache(1)
def _probe_files():
    """A library with a table of the real functions, and the contracts of its own functions."""
    callable_ = [s for s in STD_SUMMARIES if STD_SUMMARIES[s].kind != BUILTIN]
    source = PROBE.replace("%DECLARED%", " ".join(f'#[link_name = "{s}"] fn f{i}();' for i, s in enumerate(callable_))).replace("%COUNT%", str(len(callable_))).replace("%LISTED%", ", ".join(f"f{i}" for i in range(len(callable_))))
    home = library().dir / f"probe-{hashlib.sha256(source.encode()).hexdigest()[:16]}"
    if not home.exists():
        d = Path(tempfile.mkdtemp(prefix="new-", dir=library().dir))
        (d / "out").mkdir()
        (d / "probe.rs").write_text(source)
        env = {**{k: v for k, v in os.environ.items() if not k.startswith("PARE_CONTRACT")}, "PARE_CONTRACT_OUT": str(d / "out"), **{f"PARE_CONTRACT_{k}": v for k, v in MODES.items()}}
        r = subprocess.run(["rustc", "--edition=2024", "-Copt-level=3", "-Ccodegen-units=1", "--crate-type=cdylib", f"-Zllvm-plugins={census.plugin()}", "probe.rs", "-o", "libprobe.so"], cwd=d, env=env, capture_output=True, text=True)
        if r.returncode:
            raise Refused(f"the probe does not build\n{r.stderr[-3000:]}")
        try:
            d.rename(home)
        except OSError:
            shutil.rmtree(d)
    return home, callable_


@functools.lru_cache(1)
def probe_contracts():
    known = {}
    for k, c in _read(_probe_files()[0] / "out").items():
        known[k] = regions.RegionContract(c, None, known)
    return known


class Constants(dict):
    """Bytes the contract may look at: those that were put in, and the constants of the library the real function lies in. Any other is a KeyError."""
    spans = ()

    def __missing__(self, at):
        if any(a <= at < b for a, b in self.spans):
            return ctypes.c_ubyte.from_address(at).value
        raise KeyError(at)


class Undefined(verify.ConcreteMemory):
    """Memory in which a byte can be undefined: the contract says that something was stored there, and not what. Such a byte is None. It can be copied,
    and whatever is computed from it is undefined as well. It never decides anything: that is still an error."""

    def read(self, guard, addr, n):
        if self._runs(guard) and any(self.data[self._known(addr)[0] + i] is None for i in range(n)):
            return self.b.sym(f"undefined {self._known(addr)[0]}", 8 * n)
        return super().read(guard, addr, n)

    def write(self, guard, addr, value):
        if value.op == "const" or not self._runs(guard):
            return super().write(guard, addr, value)
        return self._put(self._known(addr)[0], [None] * (value.w // 8))

    def copy(self, guard, dst, src, n):
        if not self._runs(guard):
            return self
        to, at, n = self._known(dst, src, n)
        if n > self.LIMIT:
            raise verify.Unsupported("length")
        return self._put(to, [self.data[at + i] for i in range(n)])


class Probe:
    """Calls the real functions. One process each, because a wrong call can end it."""
    PAGE, PAGES, SLOTS = 4096, 4, 4

    def __init__(self):
        home, callable_ = _probe_files()
        self.lib = ctypes.CDLL(str(home / "libprobe.so"))
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.mmap.restype = ctypes.c_void_p
        self.libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        self.libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        table = (ctypes.c_uint64 * len(callable_)).in_dll(self.lib, "PARE_TABLE")
        self.at = dict(zip(callable_, table))
        for n in ("pare_to_lowercase", "pare_string", "pare_drain", "pare_memcmp", "pare_bcmp", "pare_memchr"):
            self.at[n] = ctypes.cast(getattr(self.lib, n), ctypes.c_void_p).value
        self.lib.pare_call.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
        self.lib.pare_said.argtypes, self.lib.pare_said.restype = [ctypes.c_char_p, ctypes.c_size_t], ctypes.c_size_t
        self.lib.pare_quiet()
        there = (ctypes.c_uint64 * 3)()
        self.lib.pare_places(there)
        self.there = dict(zip(("loc", "debug", "vtable"), there))
        self.slots = []
        for i in range(self.SLOTS):  # every buffer ends at a page that must not be touched, and starts after one. Always at the same address
            size = (self.PAGES + 2) * self.PAGE
            a = self.libc.mmap(0x200000000000 + 0x1000000 * i, size, 0, 0x100022, -1, 0)
            if a in (None, ctypes.c_void_p(-1).value) or self.libc.mprotect(a + self.PAGE, self.PAGES * self.PAGE, 3):
                raise OSError("no memory for the buffers")
            self.slots.append(a + self.PAGE)
        self.constants, self.names = self._constants(home / "libprobe.so")

    def _constants(self, path):
        """Address ranges of the library that cannot be written, and where its global variables are."""
        spans = []
        for line in Path("/proc/self/maps").read_text().splitlines():
            f = line.split()
            if f[-1].endswith("libprobe.so") and f[1][0] == "r" and f[1][1] == "-":
                spans.append(tuple(int(x, 16) for x in f[0].split("-")))
        rows = [line.split() for line in subprocess.run(["readelf", "-sW", path], capture_output=True, text=True, check=True).stdout.splitlines()]
        found = {f[7]: int(f[1], 16) for f in rows if len(f) == 8 and f[3] == "OBJECT"}
        base = ctypes.addressof((ctypes.c_uint64 * 1).in_dll(self.lib, "PARE_TABLE")) - found["PARE_TABLE"]
        return spans, {n: base + a for n, a in found.items()}

    def lay(self, bufs):
        """Put the contents into the slots. Returns [(address, size)]."""
        room, places = self.PAGES * self.PAGE, []
        for slot, (what, after) in zip(self.slots, bufs, strict=False):
            size = len(what) if isinstance(what, bytes) else sum(len(x) if isinstance(x, bytes) else 8 for x in what)
            places.append((slot + room - after - size, size))
        for slot, (what, _), (at, size) in zip(self.slots, bufs, places, strict=False):
            ctypes.memset(slot, 0xA5, room)
            raw = what if isinstance(what, bytes) else b"".join(x if isinstance(x, bytes) else struct.pack("<Q", self.address(x, places)) for x in what)
            ctypes.memmove(at, raw, size)
        return places

    def address(self, x, places):
        if not isinstance(x, Ref):
            return x
        return self.there[x.buf] if isinstance(x.buf, str) else places[x.buf][0] + x.off

    def call(self, name, args):
        """(did it panic, the two result registers)."""
        words, out = (ctypes.c_uint64 * 8)(*args), (ctypes.c_uint64 * 2)()
        return bool(self.lib.pare_call(self.at[name], words, out)), list(out)

    def said(self):
        to = ctypes.create_string_buffer(4096)
        n = self.lib.pare_said(to, 4096)
        return to.raw[:n].decode(errors="replace")

    def around(self, bufs, places):
        """Bytes of the slots that belong to no buffer. Nobody may write there."""
        room = self.PAGES * self.PAGE
        return all(ctypes.string_at(slot, room) == b"\xA5" * (at - slot) + ctypes.string_at(at, size) + b"\xA5" * (slot + room - at - size) for slot, (at, size) in zip(self.slots, places, strict=False))


@functools.lru_cache(1)
def _probe():
    return Probe()


STACK = range(0x7FFD00000000, 0x7FFE00000000)  # verify.run_concrete gives called functions their stack slots here


def compare(summary, call, region, probe, name=None):
    """Run one call for real and through the contract, on the same bytes at the same addresses. Returns what differs, or None, and how many
    returned values and bytes of memory the contract says are undefined. Those cannot be compared."""
    name = name or summary.symbol
    places = probe.lay(call.bufs)
    where = lambda xs: [probe.address(x, places) for x in xs]  # noqa: E731
    for f, args in call.before:
        if probe.call(name if f == "next" else f, where(args))[0]:
            return "the preparation panicked", 0
    args = where(call.args)
    why = summary.refuses(args, region.contract)
    if why:
        return f"a test breaks a precondition: {why}", 0
    data = Constants((at + i, x) for at, size in places for i, x in enumerate(ctypes.string_at(at, size)))
    data.spans = probe.constants
    known = {}
    for o in region.contract["objects"]:
        if "opaque" in o:
            known[o["opaque"]] = 0x100000 * (o["opaque"] + 1)
            data.update((known[o["opaque"]] + i, None) for i in range(o.get("size", 0)))  # nobody has written it yet
    known.update(probe.names)
    given = region.contract["args"]
    words = [w for v, a in zip(args, given) for w in ((v & 2**64 - 1, v >> 64) if a["w"] > 64 else (v,))]
    panicked, registers = probe.call(name, words)
    before, plain, verify.ConcreteMemory = set(data), verify.ConcreteMemory, Undefined
    try:
        said = region.run(args, data, known)
    except (KeyError, RuntimeError, TypeError, verify.Unsupported) as e:
        return f"the contract cannot be run: {e!r}", 0
    finally:
        verify.ConcreteMemory = plain
    if any(at not in STACK for at in data.keys() - before):
        return "the contract writes outside of the buffers", 0
    if panicked or said is None:
        return (None if panicked and said is None else f"real function {'panics' if panicked else 'returns'}, contract {'panics' if said is None else 'returns'}"), 0
    c = region.contract
    widths = [c["body"]["nodes"][n]["w"] for n in c["exits"][c["returns"][0]]["values"]]
    real = [sum(r << 64 * i for i, r in enumerate(registers))] if widths == [128] else [r & (1 << w) - 1 for r, w in zip(registers, widths)]
    if len(said) != len(real) or any(x is not None and x != y for x, y in zip(said, real)):
        return f"returned {real}, contract {said}", 0
    left_open = sum(x is None for x in said)
    for i, (at, size) in enumerate(places):
        now, says = ctypes.string_at(at, size), [data[at + k] for k in range(size)]
        left_open += says.count(None)
        if any(y is not None and x != y for x, y in zip(now, says)):
            return f"buffer {i} is {now.hex()}, contract {''.join('??' if y is None else f'{y:02x}' for y in says)}", 0
    return (None if probe.around(call.bufs, places) else "the real function wrote outside of the buffers"), left_open


def _dies(probe, call, name):
    """Run a call that ends the process in a copy of this one. Returns (signal, what it printed)."""
    r, w = os.pipe()
    pid = os.fork()
    if not pid:
        os.dup2(w, 2)
        signal.signal(signal.SIGABRT, signal.SIG_DFL)
        ctypes.c_bool.in_dll(probe.lib, "PARE_LOUD").value = True
        probe.call(name, [probe.address(x, probe.lay(call.bufs)) for x in call.args])
        os._exit(0)
    os.close(w)
    with os.fdopen(r, "rb") as f:
        text = f.read().decode(errors="replace")
    status = os.waitpid(pid, 0)[1]
    return os.WTERMSIG(status) if os.WIFSIGNALED(status) else 0, text


def _touches(r):
    """What a contract says about memory: {is it written: arguments, "global", "load" for a pointer found in memory, or "elsewhere" where the contract does not
    trace a pointer back}. The last one is left to the runs, in which only the registered bytes exist."""
    sets, c = {False: set(), True: set()}, r.contract
    for e, f in r.effects:
        if e["kind"] in schema.CALLS:
            for w, objects in ((False, e["reads"]), (True, e["writes"])):
                sets[w].update(objects)
        elif f["kind"] != "lut":
            for s in schema.streams(e, f):
                sets[s.write].add(s.object)
    kind = lambda o: "elsewhere" if o < 0 else c["objects"][o]["arg"] if c["objects"][o]["kind"] == "argument" else c["objects"][o]["kind"]  # noqa: E731
    return {w: {kind(o) for o in s} - {"alloca", "phi", "elsewhere"} for w, s in sets.items()}


def _allocator(probe):
    """What the real allocator is seen to do. Nothing is concluded from it."""
    name = {s.path.rsplit("::", 1)[1]: s.symbol for s in STD_SUMMARIES.values() if s.kind == ALLOCATES}
    n = 0
    probe.call(name["__rust_no_alloc_shim_is_unstable_v2"], [])
    for size in (1, 7, 8, 16, 100, 4096, 100000):
        for align in (1, 8, 16, 64, 4096):
            p, q = (probe.call(name[f], [size, align])[1][0] for f in ("__rust_alloc", "__rust_alloc_zeroed"))
            if not p or not q or p % align or q % align or any(ctypes.string_at(q, size)) or p < q + size and q < p + size:
                return f"__rust_alloc({size}, {align})", n
            ctypes.memset(p, 0x5A, size)
            p = probe.call(name["__rust_realloc"], [p, size, align, 2 * size])[1][0]
            if not p or p % align or ctypes.string_at(p, size) != b"\x5A" * size:
                return f"__rust_realloc({size}, {align})", n
            probe.call(name["__rust_dealloc"], [p, 2 * size, align])
            probe.call(name["__rust_dealloc"], [q, size, align])
            n += 1
    return None, n


def verify_summary(symbol, region=None):
    """Test one entry. `region`: another contract instead of its own, to see whether the tests notice. Returns a dict, `ok` if everything agreed.
    Has to run in a process of its own."""
    s, lib, start, bad = STD_SUMMARIES[symbol], library(), time.perf_counter(), []
    calls, compared, panicked, left_open = s.cases() if s.cases else [], 0, 0, 0
    if s.kind in (COMPLETE, NORETURN) and lib.signatures.get(symbol) != s.sig:
        bad.append(f"the toolchain has {lib.signatures.get(symbol)}")
    if (symbol in lib.noreturn) != (s.kind == NORETURN):
        bad.append("noreturn")
    probe = _probe()
    if s.kind in (COMPLETE, BUILTIN) and not bad:
        name = None if s.kind == COMPLETE else f"pare_{symbol}"
        r = region or (s.region if name is None else probe_contracts()[f"{name}#fn"])
        if not r.complete or r.has_float:
            bad.append("the contract is not complete")
        else:
            check = r.check()  # solvers: exits exclude each other, ranges, trip counts, calls fit the functions
            bad += check.problems[:3]
            touched = _touches(r)
            for w in (False, True):
                allowed = {i for i, m in s.memory.items() if "w" in m.split(">")[0] or not w} | ({"load"} if any("w" in m.split(">")[1] or not w for m in s.memory.values() if ">" in m) else set()) | (set() if w else {"global"})
                bad += [f"{'writes' if w else 'reads'} {x}, which is not registered" for x in sorted(touched[w] - allowed, key=str)]
            for i, c in enumerate(calls if not bad else ()):
                why, n = compare(s, c, r, probe, name)
                left_open += n
                compared += 1
                if why:
                    bad.append(f"call {i} {str(c)[:200]}: {why}"[:900])
                    break
    elif s.kind == NORETURN:
        for c in calls:
            if c.aborts:
                number, text = _dies(probe, c, symbol)
                right = number == signal.SIGABRT and c.says in text
                got = f"signal {number}, {text!r}"
            else:
                places = probe.lay(c.bufs)
                right = probe.call(symbol, [probe.address(x, places) for x in c.args])[0] and probe.said() == c.says
                got = repr(probe.said())
            compared += 1
            panicked += 1
            if not right:
                bad.append(f"{c.args}: expected {c.says!r}, got {got}")
    elif s.kind == ALLOCATES:
        why, compared = _allocator(probe)
        bad += [why] if why else []
        bad += [f"{n} is described as complete" for n in ("pare_boxed", "pare_pushed") if probe_contracts()[f"{n}#fn"].complete]
    if not compared and not bad:
        bad.append("not tested")
    return {"symbol": symbol, "path": s.path, "kind": s.kind, "ok": not bad, "problems": bad, "calls": compared, "open": left_open, "seconds": round(time.perf_counter() - start, 2)}


def verify_all_summaries_against_rustc(workers=3, only=""):
    """{symbol: report} for every entry, none left out. Remembered for this toolchain, extractor, registry and checker."""
    _probe_files()
    probe_contracts()
    done = library().dir / f"verified-{proof_cache.checker()[:24]}.json"
    if done.exists() and not only:
        return json.loads(done.read_text())
    jobs = sorted((s for s in STD_SUMMARIES if only in STD_SUMMARIES[s].path), key=lambda s: STD_SUMMARIES[s].kind != COMPLETE)
    out = {r["symbol"]: r for r in census.in_processes(verify_summary, jobs, workers)}
    if set(out) != set(jobs):
        raise RuntimeError("a summary was not tested")
    if not only:
        t = done.with_suffix(f".{os.getpid()}")
        t.write_text(json.dumps(out, indent=1))
        t.rename(done)
    return out


# -- for whoever runs them ------------------------------------------------------------------------------------------------------------

def exported(workers=3, impure=False, claims=True):
    """{region id: RegionSummary} of the functions here that passed every test and neither read nor write memory (or all that passed, with `impure`), in
    the very format in which evis_contract.summaries describes the functions of a program, so that summary_verify treats both alike. To be handed
    to a region together with `exported_regions`. With `claims` those that have no loop come with a Law, if the gate proves one."""
    from evis_contract import summaries

    from . import laws
    passed = {f"{s}#fn" for s, r in verify_all_summaries_against_rustc(workers).items() if r["ok"] and r["kind"] == COMPLETE}
    known, out = exported_regions(), {}
    for c, bb, s in summaries.bottom_up([r.contract for r in known.values()]):
        if s is None or s.region_id not in passed or not (s.pure or impure):
            continue
        if claims and s.pure and c["kind"] == "acyclic_function":
            p = hacks.gate(known[s.region_id], hacks.Candidate("std", laws.Law()))
            s = summaries.build_region_summary(c, bb, [p])
        out[s.region_id] = s
    return out


def exported_regions():
    """{region id: RegionContract} of all functions and loops of the library's bodies."""
    return dict(library()._regions)


# -- describing the callers ----------------------------------------------------------------------------------------------------

def at_hook(bitcode, level="3"):
    """The text of a module at the point of LLVM's pipeline where the extractor runs, from the `*.no-opt.bc` of `rustc -Csave-temps`."""
    text = _tool("opt", "-discard-value-names", "-preserve-ll-uselistorder", f"-passes=default<O{level}>", "-passes-ep-optimizer-early=print", "-disable-output", bitcode).stderr
    return b"\n".join(x for x in text.split(b"\n") if not x.startswith(b"uselistorder ptr asm "))  # LLVM prints lines it cannot read


def _modules(ir):
    """{module name: file} for a file, several of them or a directory."""
    if isinstance(ir, dict):
        return ir
    files = sorted(Path(ir).glob("**/*.no-opt.bc")) if isinstance(ir, (str, Path)) and Path(ir).is_dir() else [Path(ir)] if isinstance(ir, (str, Path)) else list(map(Path, ir))
    return {f.name.split(".", 1)[1].removesuffix(".rcgu.no-opt.bc") if f.name.endswith(".rcgu.no-opt.bc") else f.stem: f for f in files}


def extract(file, name, with_std=True):
    """Contracts of one module, with the bodies of the verified functions it calls added. Returns (contracts, symbols that were added, why others were not,
    functions the module defines itself)."""
    lib = library()
    text = at_hook(file) if file.suffix == ".bc" else file.read_bytes()
    lines = text.decode(errors="replace").split("\n")
    own = {signature(x)[0] for x in lines if x.startswith("define ")}
    good, refused, passed = set(), {}, verify_all_summaries_against_rustc() if with_std else {}
    for x in lines if with_std else ():
        if x.startswith("declare ") and any(s in x for s in ("@_R",)):
            n, sig = signature(x)
            s = STD_SUMMARIES.get(n)
            if s is not None and s.kind == COMPLETE:
                why = why_not(n, sig) or (None if passed[n]["ok"] else f"{s.path} did not pass its tests")
                good.update(() if why else [n])
                refused.update({n: why} if why else {})
    if with_std and not good:
        return {}, good, refused, own
    with tempfile.TemporaryDirectory(prefix="module-", dir=OUT) as d:
        d = Path(d)
        (d / "hook.ll").write_bytes(text)
        if good:
            _tool("llvm-link", "--only-needed", "-preserve-bc-uselistorder", d / "hook.ll", lib.without({s.symbol for s in STD_SUMMARIES.values() if s.kind == COMPLETE and s.symbol not in good and s.symbol in refused}), "-o", d / name)
        else:
            _tool("llvm-as", "-preserve-bc-uselistorder", d / "hook.ll", "-o", d / name)
        return _contracts(d / name, d / "out"), good, refused, own


def _rank(c):
    return 2 if schema.full(c) else 1 if c["contract_complete"] else 0


def _omitted(c):
    return collections.Counter((u["reason"], u["detail"]) for u in c["fallback"]["instead_of"]) if schema.guarded(c) else collections.Counter()


def better(new, old):
    """Does the new contract say more? One that says less is possible: with the callee described, a fast path that ended before it can become a loop
    that nobody understands."""
    if _rank(new) != _rank(old):
        return _rank(new) > _rank(old)
    return _rank(new) == 1 and _omitted(new) < _omitted(old)


def _enriched(job):
    """One region again. Returns (contract with its marks, contracts of what it runs) or (None, why it stays as it was)."""
    c, found, verified, own = job
    lib, rid = library(), c["metadata"]["region_id"]
    seen, inlined = _below(found, rid)
    names = {x.split("#")[0] for x in seen} | inlined
    used = sorted(names & verified - own)
    if not used:
        return None, "says more, but not because of a summary"
    stray = names - own - verified - lib.helpers
    if stray:
        return None, f"runs {sorted(stray)[0]}, which nobody verified"
    near = {k: found[k] for k in seen - {rid}}
    for s in used:
        k = f"{s}#fn"
        if k in near and census.family(near[k], near).deep() != lib.region(s).deep():
            return None, f"the contract of {STD_SUMMARIES[s].path} is not the verified one"
    mode = "complete" if schema.full(c) else "guarded_fast_path"
    marked = {**c, "metadata": {**c["metadata"], "std_summaries": {"used": [STD_SUMMARIES[s].path for s in used], "symbols": used, "mode": mode, "requires": [] if mode == "complete" else [hacks.FAST_PATH], "toolchain": lib.toolchain}}}
    try:
        verify.TIMEOUT_MS, before = 2000, verify.TIMEOUT_MS
        with verify.one_builder():
            r, late = census.limited(lambda: census.family(marked, near).settled(), 20)
            sound = r is not None and r.check().ok
    except (schema.SchemaError, KeyError, IndexError, ValueError) as e:
        return None, f"not valid: {e!r}"[:200]
    finally:
        verify.TIMEOUT_MS = before
    if not sound:
        return None, "not checked in time" if late else "its own claims are not proved"
    r.metadata["std_summaries"]["claims_dropped"] = r.contract is not marked  # claims the extractor made about it and nobody could prove
    return r.contract, near


def summarize_external_calls(contracts, ir, workers=3, log=None):
    """Describe regions again that ended at a call into the precompiled library. `contracts`: dicts or RegionContracts, `ir`: the `*.no-opt.bc` files of the same build
    (a directory, a file or {module: file}). Returns one RegionContract for each, in the same order. One that could be extended is
    complete, or guarded if something else still stands in the way, and says so in metadata["std_summaries"]. All others come back as they were.
    `log`: a dict that gets, by (module, region id or symbol), why a better contract or a summary was not used."""
    given = [c if isinstance(c, regions.RegionContract) else regions.RegionContract(c) for c in contracts]
    files, asked = _modules(ir), collections.defaultdict(list)
    for i, r in enumerate(given):
        if not r.complete:
            asked[r.metadata["module"]].append(i)
    missing = asked.keys() - files.keys()
    if missing:
        raise Refused(f"no code for module {sorted(missing)[0]}: a contract that is not complete does not contain what comes after the call")
    verified = {s for s, r in verify_all_summaries_against_rustc(workers).items() if r["ok"] and r["kind"] == COMPLETE}
    with ThreadPoolExecutor(workers) as pool:
        again = dict(zip(asked, pool.map(lambda m: extract(files[m], m), asked)))
    jobs, out = [], list(given)
    for m, wanted in asked.items():
        found, _, refused, own = again[m]
        if log is not None:
            log.update({(m, s): why for s, why in refused.items()})
        for i in wanted:
            new = found.get(given[i].id)
            if new is not None and better(new, given[i].contract):
                jobs.append((i, (new, found, verified, own)))
    if workers > 1 and len(jobs) > 1:  # each with the contracts it needs, not those of the whole module
        small = [(i, (j[0], {k: j[1][k] for k in _below(j[1], j[0]["metadata"]["region_id"])[0] if k in j[1]}, *j[2:])) for i, j in jobs]
        results = list(census.in_processes(_enriched_one, small, workers))
    else:
        results = [(i, _enriched(j)) for i, j in jobs]
    for i, (c, near) in results:
        if c is None:
            if log is not None:
                log[given[i].metadata["module"], given[i].id] = near
            continue
        out[i] = census.family(c, near)
        out[i].post_opt = given[i].post_opt
    return out


def _enriched_one(job):
    return job[0], _enriched(job[1])


def enrich_contract(contract, ir=None):
    """`summarize_external_calls` for one contract. Without the code nothing can be done, and it says so."""
    if ir is None:
        raise Refused("the JSON of a contract does not contain what comes after the call: pass the *.no-opt.bc of the same build")
    return summarize_external_calls([contract], ir, 1)[0]


def main(argv):
    if argv[:1] == ["list"]:
        for s in STD_SUMMARIES.values():
            print(f"{s.kind:10}{s.path}\n          {s.sig}  {' '.join(f'{i}:{m}' for i, m in s.memory.items())}{'  requires ' + s.requires if s.requires else ''}")
        for name, why in LEFT_OUT.items():
            print(f"left out  {name}: {why}")
        return
    if argv[:1] != ["verify"]:
        raise SystemExit(__doc__)
    workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 3
    only = "".join(a for i, a in enumerate(argv[1:], 1) if a != "--workers" and argv[i - 1] != "--workers")
    start = time.monotonic()
    out = verify_all_summaries_against_rustc(workers, only)
    for r in sorted(out.values(), key=lambda r: (r["kind"], r["path"])):
        print(f"{'ok ' if r['ok'] else 'BAD'} {r['kind']:10}{r['calls']:6} calls {r['seconds']:6.2f} s  {r['path']}" + (f"  ({r['open']} values or bytes undefined by contract)" if r["open"] else "") + "".join(f"\n      {p}" for p in r["problems"]))
    print(f"{sum(r['ok'] for r in out.values())} of {len(out)} passed, {sum(r['calls'] for r in out.values())} calls, {time.monotonic() - start:.1f} s")
    raise SystemExit(not all(r["ok"] for r in out.values()))


if __name__ == "__main__":
    main(sys.argv[1:])
