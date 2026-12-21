"""Rust sources for the end-to-end tests and benchmarks, and the differential runner.

The loops are the shapes real decoders contain; none of them names a crate.  The
tables are generated at compile time from a polynomial given in the source, so the
rewriter sees only the 256 words.
"""

from __future__ import annotations

import ctypes
import random
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

from . import native
from .e2e import PRELUDE

SHAPES = PRELUDE + """
static REF: [u32; 256] = table_reflected(0xEDB8_8320);
static C32: [u32; 256] = table_reflected(0x82F6_3B78);
static NORM: [u32; 256] = table_normal(0x04C1_1DB7);

#[inline(always)]
fn step_ref(t: &[u32; 256], crc: u32, b: u8) -> u32 { t[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8) }
#[inline(always)]
fn step_norm(crc: u32, b: u8) -> u32 { NORM[((crc >> 24) ^ b as u32) as usize] ^ (crc << 8) }

// ---- Family A: the forward byte copy ------------------------------------
#[no_mangle]
pub unsafe extern "C" fn a_ptr(dst: *mut u8, dist: usize, len: usize) {
    for i in 0..len { *dst.add(i) = *dst.sub(dist).add(i); }
}
#[no_mangle]
pub unsafe extern "C" fn a_two(mut src: *const u8, mut dst: *mut u8, len: usize) {
    let end = src.add(len);
    while src != end { *dst = *src; src = src.add(1); dst = dst.add(1); }
}
#[no_mangle]
pub unsafe extern "C" fn a_down(mut dst: *mut u8, dist: usize, mut len: usize) {
    while len != 0 { *dst = *dst.sub(dist); dst = dst.add(1); len -= 1; }
}
#[no_mangle]
pub unsafe extern "C" fn a_windows(buf: *mut u8, total: usize, dist: usize) {
    let cells = core::cell::Cell::from_mut(core::slice::from_raw_parts_mut(buf, total)).as_slice_of_cells();
    for w in cells.windows(dist + 1) { w[dist].set(w[0].get()); }
}
#[no_mangle]
pub unsafe extern "C" fn a_checked(buf: *mut u8, total: usize, pos: usize, dist: usize, len: usize) {
    let b = core::slice::from_raw_parts_mut(buf, total);
    for i in 0..len { b[pos + i] = b[pos - dist + i]; }
}

// ---- Family B1: copy and CRC in one loop --------------------------------
#[no_mangle]
pub unsafe extern "C" fn b1_ref(dst: *mut u8, src: *const u8, n: usize, mut crc: u32) -> u32 {
    for i in 0..n { let b = *src.add(i); *dst.add(i) = b; crc = step_ref(&REF, crc, b); }
    crc
}
#[no_mangle]
pub unsafe extern "C" fn b1_c32(dst: *mut u8, src: *const u8, n: usize, mut crc: u32) -> u32 {
    for i in 0..n { let b = *src.add(i); *dst.add(i) = b; crc = step_ref(&C32, crc, b); }
    crc
}
#[no_mangle]
pub unsafe extern "C" fn b1_norm(dst: *mut u8, src: *const u8, n: usize, mut crc: u32) -> u32 {
    for i in 0..n { let b = *src.add(i); *dst.add(i) = b; crc = step_norm(crc, b); }
    crc
}

// ---- Family B2: a run of one byte and its CRC ----------------------------
#[no_mangle]
pub unsafe extern "C" fn b2_ref(out: *mut u8, val: u8, n: usize, mut crc: u32) -> u32 {
    for i in 0..n { *out.add(i) = val; crc = step_ref(&REF, crc, val); }
    crc
}
#[no_mangle]
pub unsafe extern "C" fn b2_norm(out: *mut u8, val: u8, n: usize, mut crc: u32) -> u32 {
    for i in 0..n { *out.add(i) = val; crc = step_norm(crc, val); }
    crc
}
"""

PTR, U64, U32, U8 = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint8
SIGNATURES: Dict[str, Tuple[object, Tuple]] = {
    "a_ptr": (None, (PTR, U64, U64)),
    "a_two": (None, (PTR, PTR, U64)),
    "a_down": (None, (PTR, U64, U64)),
    "a_windows": (None, (PTR, U64, U64)),
    "a_checked": (None, (PTR, U64, U64, U64, U64)),
    "b1_ref": (U32, (PTR, PTR, U64, U32)),
    "b1_c32": (U32, (PTR, PTR, U64, U32)),
    "b1_norm": (U32, (PTR, PTR, U64, U32)),
    "b2_ref": (U32, (PTR, U8, U64, U32)),
    "b2_norm": (U32, (PTR, U8, U64, U32)),
}


def load(path, names: Iterable[str] = SIGNATURES) -> Dict[str, Callable]:
    lib = ctypes.CDLL(str(path))
    out = {}
    for name in names:
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = SIGNATURES[name]
        out[name] = fn
    return out


class Pair:
    """The same call on the original and on the rewritten library, in one arena each."""

    def __init__(self, original, rewritten, names: Iterable[str] = SIGNATURES, pages: int = 3):
        self.libs = [load(original, names), load(rewritten, names)]
        self.arenas = [native.Arena(pages), native.Arena(pages)]
        self.size = self.arenas[0].size
        self.checks = 0
        self.failures: List[Tuple] = []

    def call(self, name: str, fill: bytes, args: Callable[[int], Sequence[int]], tag) -> None:
        """`args(base)` gives the arguments for an arena that starts at `base`."""
        seen = []
        for lib, arena in zip(self.libs, self.arenas):
            arena.write(arena.lo, fill)
            result = lib[name](*args(arena.lo))
            seen.append((result, arena.read(arena.lo, arena.size)))
        self.checks += 1
        if seen[0] != seen[1]:
            self.failures.append((name, tag))

    def close(self) -> None:
        for arena in self.arenas:
            arena.close()


def exercise(pair: Pair, lens: Sequence[int], dists: Sequence[int], seed: int = 7) -> None:
    """Family A and B calls over lengths, distances, both guard pages and overlaps."""
    rng = random.Random(seed)
    size = pair.size
    names = pair.libs[0]

    def fill() -> bytes:
        return bytes(rng.getrandbits(8) for _ in range(size))

    for length in lens:
        for dist in dists:
            if dist + length > size:
                continue
            for where in ("lead", "trail"):
                # destination offset in the arena
                at = dist if where == "lead" else size - length
                tag = (dist, length, where)
                if "a_ptr" in names:
                    pair.call("a_ptr", fill(), lambda b: (b + at, dist, length), tag)
                if "a_down" in names:
                    pair.call("a_down", fill(), lambda b: (b + at, dist, length), tag)
                if "a_two" in names:
                    pair.call("a_two", fill(), lambda b: (b + at - dist, b + at, length), tag)
                    # backward overlap: source above destination
                    if where == "lead" and at + dist + length <= size:
                        pair.call("a_two", fill(), lambda b: (b + at + dist, b + at, length),
                                  tag + ("backward",))
                if "a_windows" in names and dist >= 1:
                    pair.call("a_windows", fill(), lambda b: (b + at - dist, dist + length, dist), tag)
                if "a_checked" in names and dist >= 1 and at >= dist:
                    pair.call("a_checked", fill(), lambda b: (b, size, at, dist, length), tag)
                for name in ("b1_ref", "b1_c32", "b1_norm"):
                    if name not in names:
                        continue
                    crc = rng.getrandbits(32)
                    pair.call(name, fill(), lambda b: (b + at, b + at - dist, length, crc), tag)
                    if where == "lead" and at + dist + length <= size:
                        pair.call(name, fill(), lambda b: (b + at, b + at + dist, length, crc),
                                  tag + ("backward",))
                for name in ("b2_ref", "b2_norm"):
                    if name in names and dist == dists[0]:
                        crc, val = rng.getrandbits(32), rng.getrandbits(8)
                        pair.call(name, fill(), lambda b: (b + at, val, length, crc), tag)
    # dist == 0: the loop copies each byte onto itself
    for length in lens[:8]:
        if "a_ptr" in names:
            pair.call("a_ptr", fill(), lambda b: (b + 64, 0, length), (0, length))
        if "b1_ref" in names:
            pair.call("b1_ref", fill(), lambda b: (b + 64, b + 64, length, 5), (0, length))
