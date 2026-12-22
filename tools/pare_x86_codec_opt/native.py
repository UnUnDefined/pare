"""Native execution of a synthesized kernel against `PROT_NONE` guard pages.

Testing only.  Nothing here is part of a proof: it is the check that the bytes the
solvers reasoned about behave on the processor the way the solvers' model says.

A kernel is copied into an executable page and called through `ctypes`.  Buffers
live between two inaccessible pages, so one byte read or written outside the
permitted range is a fault and not a silent pass.

Callers that expect a fault must run in a child process (`run_isolated`), which
disables core dumps first: under WSL a core is piped to a slow capture helper.
"""

from __future__ import annotations

import ctypes
import mmap
import random
from typing import Callable, Dict, Iterable, List, Tuple

from pare_x86_core.model_check import (PAGE, PROT_NONE, Arena, Executable, faulted, map_pages,  # noqa: F401
                                       protect, run_isolated, unmap)


def copy_function(code: bytes, offset: int = 0) -> Tuple[Executable, Callable[[int, int, int], None]]:
    exe = Executable(code, None, (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64), offset)
    return exe, exe.call


def expected_copy(history: bytes, dist: int, length: int) -> bytes:
    """Bytes the byte loop stores, given the `dist` bytes before the destination."""
    out = bytearray(history[-dist:])
    for i in range(length):
        out.append(out[i])
    return bytes(out[dist:])


def check_copy_grid(code: bytes, dists: Iterable[int], lens: Iterable[int],
                    seed: int = 0, code_offset: int = 0) -> Dict[str, object]:
    """Every (dist, len) twice: source at a page start, and destination end at a page end.

    The whole accessible arena is compared before and after, so a stray write
    anywhere is seen, and a read one byte outside faults.
    """
    rng = random.Random(seed)
    exe, fn = copy_function(code, code_offset)
    arena = Arena(2)
    checks = 0
    failures: List[Tuple[str, int, int]] = []
    lens = list(lens)
    try:
        for dist in dists:
            for length in lens:
                if dist + length > arena.size:
                    continue
                for where in ("lead", "trail"):
                    fill = bytes(rng.getrandbits(8) for _ in range(arena.size))
                    arena.write(arena.lo, fill)
                    if where == "lead":       # dst - dist is the first accessible byte
                        dst = arena.lo + dist
                    else:                     # dst + len is the first inaccessible byte
                        dst = arena.hi - length
                    off = dst - arena.lo
                    want = bytearray(fill)
                    if dist:                  # dist == 0 must leave every byte alone
                        want[off:off + length] = expected_copy(fill[off - dist:off], dist, length)
                    fn(dst, dist, length)
                    checks += 1
                    if arena.read(arena.lo, arena.size) != bytes(want):
                        failures.append((where, dist, length))
    finally:
        arena.close()
        exe.close()
    return dict(checks=checks, failures=failures)


def check_disjoint_gap(code: bytes, lens: Iterable[int], extra: Iterable[int] = (0, 1, 31),
                       seed: int = 1) -> Dict[str, object]:
    """Source and destination in two mappings with an inaccessible page between them.

    The source ends exactly at its guard page and the destination ends exactly at
    its own.  A kernel that reads past `src + len` or touches the gap faults.
    """
    rng = random.Random(seed)
    exe, fn = copy_function(code)
    # One reservation: [guard][src page][guard][guard][dst page][guard]
    raw = map_pages(6 * PAGE, PROT_NONE)
    src_page, dst_page = raw + PAGE, raw + 4 * PAGE
    for page in (src_page, dst_page):
        protect(page, PAGE, mmap.PROT_READ | mmap.PROT_WRITE)
    checks, failures = 0, []
    try:
        for length in lens:
            if not 0 < length <= PAGE:
                continue
            for slack in extra:
                # src range ends `slack` bytes before its guard; slack 0 is the sharp case.
                src = src_page + PAGE - length - slack
                dst = dst_page + PAGE - length
                if src < src_page:
                    continue
                data = bytes(rng.getrandbits(8) for _ in range(length))
                ctypes.memmove(src, data, length)
                ctypes.memset(dst_page, 0xA5, PAGE)
                fn(dst, dst - src, length)
                checks += 1
                got = ctypes.string_at(dst_page, PAGE)
                if got != b"\xa5" * (PAGE - length) + data or ctypes.string_at(src, length) != data:
                    failures.append((length, slack))
    finally:
        unmap(raw, 6 * PAGE)
        exe.close()
    return dict(checks=checks, failures=failures)
