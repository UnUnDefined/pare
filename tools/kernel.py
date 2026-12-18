"""Read one fixed symbol from a locally built, unstripped ELF64 executable.

Scope: ordinary Linux x86-64 ET_EXEC/PIE files produced for this experiment.
This reads the file, not process memory. It is not an ELF loader or a validator
for hostile input. In particular the loader and symbol metadata are trusted.
"""

from dataclasses import dataclass
from hashlib import sha256
from struct import Struct

NAME = b"simd_bridge_add_scaled_avx2_v1"
SIZE = 86
DIGEST = "ead5ab088b82b378589190a69e52c63cb824b56f80e95d44de092bb27c228fcc"

HEADER = Struct("<16sHHIQQQIHHHHHH")
PROGRAM = Struct("<IIQQQQQQ")
DYNAMIC = Struct("<qQ")
SECTION = Struct("<IIQQQQIIQQ")
SYMBOL = Struct("<IBBHQQ")


@dataclass(frozen=True)
class Kernel:
    address: int
    offset: int
    code: bytes

    def check(self):
        if sha256(self.code).hexdigest() != DIGEST:
            raise ValueError("kernel SHA-256 mismatch")


def extract(data: bytes, name: bytes = NAME, size: int = SIZE) -> Kernel:
    expected_size = size

    def region(start, size):
        if start + size > len(data):
            raise ValueError("truncated ELF")
        return memoryview(data)[start : start + size]

    def table(record, start, stride, count):
        if stride != record.size or not count:
            raise ValueError("invalid or unsupported ELF table")
        return record.iter_unpack(region(start, stride * count))

    hdr = HEADER.unpack(region(0, HEADER.size))
    ident, kind, machine, version, _, ph, sh, _, _, ps, pn, ss, sn, _ = hdr
    if (
        ident[:7] != b"\x7fELF\x02\x01\x01"
        or kind not in (2, 3)
        or machine != 62
        or version != 1
    ):
        raise ValueError("expected a linked Linux x86-64 ELF")
    sections = list(table(SECTION, sh, ss, sn))
    symtabs = [s for s in sections if s[1] == 2]  # SHT_SYMTAB
    if len(symtabs) != 1:
        raise ValueError("need one symbol table (do not strip the binary)")
    _, _, _, _, pos, size, link, _, _, stride = symtabs[0]
    if link >= sn or sections[link][1] != 3 or stride != SYMBOL.size or size % stride:
        raise ValueError("invalid symbol or string table")
    names = bytes(region(*sections[link][4:6]))
    matches = [
        sym
        for sym in table(SYMBOL, pos, stride, size // stride)
        if names.startswith(name + b"\0", sym[0])
    ]
    if len(matches) != 1:
        raise ValueError("need exactly one kernel symbol")
    _, info, visibility, index, addr, length = matches[0]
    if (
        info & 15 != 2
        or (info >> 4 != 0 and visibility & 3 != 2)
        or length != expected_size
        or not 0 < index < sn
    ):
        raise ValueError("wrong symbol type, visibility, length or section")

    _, typ, flags, va, off, size, *_ = sections[index]
    if (
        typ != 1
        or flags & 7 != 6
        or not (va <= addr and addr + expected_size <= va + size)
    ):
        raise ValueError("kernel outside executable section")
    offset = off + addr - va
    # Require a single, consistent, read/execute PT_LOAD covering all bytes.
    programs = list(table(PROGRAM, ph, ps, pn))
    for segment in programs:
        if segment[0] != 2:  # PT_DYNAMIC
            continue
        if segment[5] % DYNAMIC.size:
            raise ValueError("invalid dynamic section")
        for tag, value in DYNAMIC.iter_unpack(region(segment[2], segment[5])):
            if tag == 0:  # DT_NULL
                break
            if tag == 22 or (tag == 30 and value & 4):  # DT_TEXTREL / DF_TEXTREL
                raise ValueError("binary declares text relocations")
    covering = [
        p
        for p in programs
        if p[0] == 1 and p[3] < addr + expected_size and addr < p[3] + p[6]
    ]
    if len(covering) != 1:
        raise ValueError("ambiguous or missing load segment")
    _, flags, file_start, base, _, filesz, memsz, _ = covering[0]
    if (
        flags != 5
        or base > addr
        or addr + expected_size > base + filesz
        or filesz > memsz
        or offset != file_start + addr - base
    ):
        raise ValueError("inconsistent file mapping or permissions")
    return Kernel(addr, offset, bytes(region(offset, expected_size)))
