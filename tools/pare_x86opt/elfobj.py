"""A minimal reader for ELF64 little-endian relocatable objects.

Only what the machine-code optimizer needs: section contents, symbols and
relocations, in a form that can be compared across two assemblies.
"""

from dataclasses import dataclass, field
import struct

SHT_SYMTAB, SHT_RELA, SHT_NOBITS, SHT_GROUP = 2, 4, 8, 17
SHF_EXECINSTR = 4
STT_SECTION, STT_FILE = 3, 4


@dataclass
class Section:
    index: int
    name: str
    type: int
    flags: int
    data: bytes
    link: int
    info: int
    align: int
    entsize: int
    relocs: list = field(default_factory=list)  # (offset, type, target, addend)

    @property
    def executable(self):
        return bool(self.flags & SHF_EXECINSTR)


@dataclass(frozen=True)
class Symbol:
    name: str
    info: int
    other: int
    shndx: int
    value: int
    size: int

    @property
    def type(self):
        return self.info & 15


class Obj:
    def __init__(self, raw: bytes):
        if raw[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", raw, 16)[0] != 1:
            raise ValueError("expected an ELF64 little-endian relocatable object")
        if struct.unpack_from("<H", raw, 18)[0] != 62:
            raise ValueError("expected an x86-64 object")
        shoff, = struct.unpack_from("<Q", raw, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", raw, 0x3A)
        if shentsize != 64 or shnum == 0:
            raise ValueError("unsupported section header table")
        heads = [struct.unpack_from("<IIQQQQIIQQ", raw, shoff + i * 64) for i in range(shnum)]

        def text(table, pos):
            return table[pos:table.index(b"\0", pos)].decode()

        def body(h):
            return b"" if h[1] == SHT_NOBITS else raw[h[4]:h[4] + h[5]]

        names = body(heads[shstrndx])
        self.sections = [
            Section(i, text(names, h[0]), h[1], h[2], body(h) if h[1] != SHT_NOBITS else bytes(0),
                    h[6], h[7], h[8], h[9])
            for i, h in enumerate(heads)
        ]
        self.nobits = {i: h[5] for i, h in enumerate(heads) if h[1] == SHT_NOBITS}
        self.symbols = []
        for s in self.sections:
            if s.type == SHT_SYMTAB:
                strings = self.sections[s.link].data
                for pos in range(0, len(s.data), 24):
                    name, info, other, shndx, value, size = struct.unpack_from("<IBBHQQ", s.data, pos)
                    self.symbols.append(Symbol(text(strings, name), info, other, shndx, value, size))
        for s in self.sections:
            if s.type == SHT_RELA:
                target = self.sections[s.info]
                for pos in range(0, len(s.data), 24):
                    offset, info, addend = struct.unpack_from("<QQq", s.data, pos)
                    sym = self.symbols[info >> 32]
                    # A section symbol has no name of its own.
                    ref = (("section", self.sections[sym.shndx].name) if sym.type == STT_SECTION
                           else ("symbol", sym.name))
                    target.relocs.append((offset, info & 0xFFFFFFFF, ref, addend))

    def function(self, name):
        """The section and extent of a defined function symbol."""
        found = [s for s in self.symbols if s.name == name and s.shndx not in (0, 0xFFF1, 0xFFF2)]
        if len(found) != 1:
            raise KeyError(name)
        sym, = found
        return self.sections[sym.shndx], sym.value, sym.size

    def fingerprints(self):
        """Loadable contents in order. Symbol and string tables are compared by `symbol_view`."""
        out = []
        for s in self.sections:
            if s.type in (SHT_SYMTAB, SHT_RELA, 3) or s.index == 0:
                continue
            data = s.data
            if s.type == SHT_GROUP:
                # Members are section indices, which shift with the symbol table: name them.
                words = struct.unpack_from(f"<{len(data) // 4}I", data)
                data = repr((words[0], [self.sections[i].name for i in words[1:]])).encode()
            size = self.nobits.get(s.index, len(s.data))
            out.append((s.name, s.type, s.flags, s.align, s.entsize, size, data, tuple(s.relocs)))
        return out

    def symbol_view(self):
        """Defined and referenced names with their placement, ignoring table order and FILE entries."""
        view = set()
        for s in self.symbols:
            if s.type in (STT_FILE, STT_SECTION) or not s.name:
                continue
            where = self.sections[s.shndx].name if 0 < s.shndx < 0xFF00 else s.shndx
            view.add((s.name, s.info, s.other, where, s.value, s.size))
        return view


def differing_sections(a: Obj, b: Obj):
    """Names of sections whose contents or relocations differ, or None if the layouts differ."""
    fa, fb = a.fingerprints(), b.fingerprints()
    if [f[:5] for f in fa] != [f[:5] for f in fb]:
        return None
    return [x[0] for x, y in zip(fa, fb) if x != y]
