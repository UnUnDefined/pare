"""Tier 1: the shortest closed form for f on its legal bytes, read off its table in well under a millisecond.

    A  one matrix over GF(2)                        vgf2p8affineqb
    B  a matrix after the inverse in GF(2^8)        vgf2p8affineinvqb
    C  x + g(x) or x ^ g(x) with g from A, B, D, E
    D  L[low half] op H[high half]                  op: xor add and or min max
    E  clamps, saturation, a constant added inside intervals
    F  T[g(x)], x + T[g(x)], x ^ T[g(x)], T read off, g of at most two simple steps
    G  xor of (A_i[low half] & B_i[high half]) for i < R, which fits every table
    H  a default value for many bytes: a body from A to G for the others only, and the test for these others as a mask

The work is done by `native/synth.rs`. What it returns is checked here on all 256 bytes with the formulas of `program.py`.
Only legal bytes count: "value of a hex digit, 255 for anything else" takes 8 instructions, and 2 behind a check.
"""
import ctypes
import dataclasses
import hashlib
import os
import subprocess
from pathlib import Path

from . import program as P

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent / "native/synth.rs"
FLAGS = ["--edition", "2021", "-O", "-C", "target-cpu=x86-64-v3", "-C", "strip=symbols", "--crate-type", "cdylib"]
ACCEPT, BENCH = 18, 26  # up to 18 instructions a body is taken, up to 26 it has to win a measurement, beyond that it stays scalar
FEATURES = frozenset({"avx2", "gfni"})
_lib = None


class Wrong(Exception):
    """The engine returned a program that does not do what it says."""


def version():
    """Changes when the engine changes: a remembered "found nothing" is only good for the engine that said it."""
    return hashlib.sha256(SOURCE.read_bytes() + " ".join(FLAGS).encode()).hexdigest()[:16]


def library():
    global _lib
    if _lib is None:
        so = ROOT / f"target/pare-opt-synth/synth-{version()}.so"
        if not so.exists():
            so.parent.mkdir(parents=True, exist_ok=True)
            tmp = so.with_suffix(f".{os.getpid()}")
            env = {**os.environ, "PATH": f"{Path.home()}/.cargo/bin:{os.environ['PATH']}"}
            subprocess.run(["rustc", *FLAGS, "-o", tmp, SOURCE], check=True, env=env)
            tmp.replace(so)
        _lib = ctypes.CDLL(str(so))
        for f, r in ((_lib.pare_tier1, ctypes.c_size_t), (_lib.pare_checkers, ctypes.c_size_t), (_lib.pare_tier2, ctypes.c_size_t), (_lib.pare_tier1_ns, ctypes.c_double)):
            f.restype = r
        z = ctypes.c_size_t
        _lib.pare_tier1.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, z]
        _lib.pare_tier1_ns.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32]
        _lib.pare_checkers.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, z]
        _lib.pare_tier2.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_char_p, z]
    return _lib


def text_of(f, *args):
    out = ctypes.create_string_buffer(1 << 14)
    n = f(*args, out, len(out))
    if n > len(out):
        raise Wrong("the engine's answer is too long")
    return out.raw[:n].decode()


@dataclasses.dataclass(frozen=True)
class Body:
    step: str  # A to H, or "search"
    program: tuple

    @property
    def cost(self):
        return P.cost(self.program)

    @property
    def verdict(self):
        return "accept" if self.cost <= ACCEPT else "bench" if self.cost <= BENCH else "scalar"


def _bits(legal):
    return legal.to_bytes(32, "little")


def candidates(table, legal=P.ALL, features=FEATURES):
    """The best body of every step that has one, cheapest first."""
    if len(table) != 256 or not 0 <= legal <= P.ALL:
        raise ValueError("a table has 256 bytes")
    if "avx2" not in features:
        return []
    out = []
    for line in text_of(library().pare_tier1, bytes(table), _bits(legal), int("gfni" in features)).splitlines():
        step, cost, *rest = line.split(" ")
        b = Body(step, P.parse(rest[0] if rest else ""))
        if b.cost != int(cost) or not P.check(b.program, table, legal) or not P.features(b.program) <= set(features):
            raise Wrong(f"step {step}: {line}")
        out.append(b)
    return out


def best(table, legal=P.ALL, features=FEATURES):
    return next(iter(candidates(table, legal, features)), None)


def checkers(legal, features=FEATURES):
    """[(reading, program)] of all tests for a legal byte, cheapest first. Empty if every byte is legal, or none."""
    if "avx2" not in features:
        return []
    out = []
    for line in text_of(library().pare_checkers, _bits(legal), int("gfni" in features)).splitlines():
        reading, cost, *rest = line.split(" ")
        p = P.parse(rest[0] if rest else "")
        if P.cost(p) != int(cost) or not P.check_checker(reading, p, legal):
            raise Wrong(f"checker: {line}")
        out.append((reading, p))
    # `ones` needs no extra instruction before vpmovmskb, `zeros` needs a comparison
    return sorted(out, key=lambda c: P.cost(c[1]) + (c[0] == "zeros"))


def nanoseconds(table, legal=P.ALL, features=FEATURES, rounds=200):
    """One run of the engine without Python around it, the fastest of `rounds`."""
    return library().pare_tier1_ns(bytes(table), _bits(legal), int("gfni" in features), rounds)
