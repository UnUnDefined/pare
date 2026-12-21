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
import os
import random
import resource
import signal
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

PAGE = mmap.PAGESIZE
PROT_NONE = 0
_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_long]
_libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_MAP_FAILED = ctypes.c_void_p(-1).value


def _map(size: int, prot: int) -> int:
    addr = _libc.mmap(None, size, prot, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
    if addr in (None, _MAP_FAILED):
        raise OSError(ctypes.get_errno(), "mmap failed")
    return addr


class Executable:
    """Machine code in a read+execute mapping, callable with the SysV convention."""

    def __init__(self, code: bytes, restype=None, argtypes: Sequence = (), offset: int = 0):
        self.size = (len(code) + offset + PAGE - 1) // PAGE * PAGE
        self.base = _map(self.size, mmap.PROT_READ | mmap.PROT_WRITE)
        ctypes.memmove(self.base + offset, code, len(code))
        if _libc.mprotect(self.base, self.size, mmap.PROT_READ | mmap.PROT_EXEC):
            raise OSError(ctypes.get_errno(), "mprotect failed")
        self.entry = self.base + offset
        self.call = ctypes.CFUNCTYPE(restype, *argtypes)(self.entry)

    def close(self) -> None:
        _libc.munmap(self.base, self.size)


def copy_function(code: bytes, offset: int = 0) -> Tuple[Executable, Callable[[int, int, int], None]]:
    exe = Executable(code, None, (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64), offset)
    return exe, exe.call


def crc_function(code: bytes) -> Tuple[Executable, Callable[[int, int, int], int]]:
    exe = Executable(code, ctypes.c_uint32, (ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64))
    return exe, exe.call


class Arena:
    """`pages` accessible pages with an inaccessible page on each side."""

    def __init__(self, pages: int = 2):
        self.size = pages * PAGE
        self.raw = _map(self.size + 2 * PAGE, PROT_NONE)
        self.lo = self.raw + PAGE
        self.hi = self.lo + self.size
        if _libc.mprotect(self.lo, self.size, mmap.PROT_READ | mmap.PROT_WRITE):
            raise OSError(ctypes.get_errno(), "mprotect failed")
        self.view = (ctypes.c_ubyte * self.size).from_address(self.lo)

    def write(self, addr: int, data: bytes) -> None:
        ctypes.memmove(addr, data, len(data))

    def read(self, addr: int, n: int) -> bytes:
        return ctypes.string_at(addr, n)

    def close(self) -> None:
        _libc.munmap(self.raw, self.size + 2 * PAGE)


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
    raw = _map(6 * PAGE, PROT_NONE)
    src_page, dst_page = raw + PAGE, raw + 4 * PAGE
    for page in (src_page, dst_page):
        if _libc.mprotect(page, PAGE, mmap.PROT_READ | mmap.PROT_WRITE):
            raise OSError(ctypes.get_errno(), "mprotect failed")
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
        _libc.munmap(raw, 6 * PAGE)
        exe.close()
    return dict(checks=checks, failures=failures)


def no_core_dumps() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_isolated(snippet: str, payload: bytes = b"", timeout: int = 600,
                 args: Sequence[str] = ()) -> subprocess.CompletedProcess:
    """Run `snippet` in a child with core dumps off and bounded memory.

    The child sees this package on `sys.path`, `payload` on stdin and `args` in
    `sys.argv[1:]`.  A fault shows up as a negative return code, never as a hang
    in the crash capture helper.
    """
    tools = str(Path(__file__).resolve().parents[1])
    prelude = (
        "import resource, sys\n"
        "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
        "resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))\n"
        f"sys.path.insert(0, {tools!r})\n"
    )
    return subprocess.run([sys.executable, "-B", "-c", prelude + snippet, *args],
                          input=payload, capture_output=True, timeout=timeout)


def faulted(run: subprocess.CompletedProcess) -> bool:
    return run.returncode in (-signal.SIGSEGV, -signal.SIGBUS)
