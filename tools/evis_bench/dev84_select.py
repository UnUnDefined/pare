"""What does a change of the plugin or of its plan leave as it was? dev84.py asks this twice, and whenever the answer is not certain it is "nothing".

    which packages have to be compiled again       `plan_packages`: the entries of a plan, sorted by the package they are about. An arm that differs from an
                                                   earlier one only in its plan starts with the libraries of that one
    which workloads have to be measured again      `code_digests`: one digest per workload, over all that the linker takes for it

The digest of a workload. All 25 to 31 workloads of a split are one program, so the hash of the program says nothing about one of them. But keep_link.sh keeps
everything the program was linked from. From the function `work_<name>` this follows the relocations through all of these object files, those of the program and
those in the libraries: sections with code, constants, tables, unwinding. For each it takes the bytes, the flags, the alignment and every relocation. A name
that another file has leads there, as it does for the linker (`Link`). So a change in one function of a library only counts for the workloads that can get there.

What counts for everybody, since no relocation says who needs it:
  * a file that is not plain code and data (`Elf.unsure`): with functions that run before `main`, sections that are found by their name, symbols of a rare kind or
    no table of symbols. All of it counts, and all that it refers to. So does a library that no package is known for
  * what the standard library or the C library asks for by its name. The programs here have a `getrandom` of their own, and `HashMap` calls it
If the linker might take one of several things that are not the same, or it depends on the other files whether it takes anything (`Doubt`), every byte of every file
counts for that workload. That is never wrong, it only measures too often.

Not in the digest:
  * `lib.rmeta` in a library. rustc reads it, the linker does not: it has no section that is loaded. It is different in every build with a plugin, since
    the path of the plugin is in it, so with it no workload would ever be the same as in the plain program
  * what `main` does before the clock starts, such as reading the input. The clock and Callgrind only look at `work_<name>`. That is right as long as `main` hands
    over data and no code: whoever writes a workload that gets a `dyn` or a function pointer has to follow `main` as well (test_evis_infra6.py looks for that)
  * the standard library, which does not get compiled here. The version of rustc and the C library's own hash stand for it
A file that this module cannot read to its end gives no digest, and a workload without one is measured.

The digest is over what goes into the linker, and not over where the linker puts it. In the dev mode every function starts at a multiple of 64 bytes, and
the clock looks at several random orders of the functions, so the place is averaged out. That is why `--mode final` does not use any of this.

`Tokens` is the other half of a quick build: one pool of compilers for all Cargos that run side by side, see there.
"""
import collections
import contextlib
import functools
import hashlib
import json
import os
import re
import struct
from pathlib import Path

VERSION = 2  # part of every digest and of every seed. One more if the meaning changes. 1: libraries and the other files of the program counted in full

WRITE, ALLOC, CODE, MERGE, STRINGS, INFO, GROUPED, THREAD = 0x1, 0x2, 0x4, 0x10, 0x20, 0x40, 0x200, 0x400  # flags of a section
PROGBITS, SYMTAB, RELA, NOBITS, REL, GROUP, WIDE, CREL, UNWIND = 1, 2, 4, 8, 9, 17, 18, 0x40000014, 0x70000001  # types of sections. WIDE: more sections than 16 bits can count
UNDEFINED, SPECIAL, ABSOLUTE = 0, 0xFF00, 0xFFF1  # instead of the number of a section
LOCAL, WEAK = 0, 2  # who can use a symbol
OF_SECTION, COMMON, PER_THREAD = 3, 5, 6  # types of symbols

# Sections that are only used if a relocation leads there. Others may run by themselves (.init_array), or be found by their name (__start_x).
USUAL = re.compile(r"\.(text|rodata|data|bss|tdata|tbss|eh_frame|gcc_except_table|debug_gdb_scripts)(\.|$)")
BY_NAME = re.compile(r"__(start|stop)_|dl(v?sym|m?open)$")  # stands for whatever has the right name, in any file
MAIN = "main"  # calls every workload, and is over with its own work before the clock starts. So nobody follows it there, and rustc's list of names to keep has it too
PERSONALITY = "DW.ref."  # a pointer to the function behind the dot. Every file with unwinding has one, also those of the standard library, and all are the same


# Constants without a name of their own. They get a hash of the names of all exported functions in the module, and a number. So with one function more all of them have another
# name, and with one constant less all later ones, and the same content. No linker looks at that part of the name.
ANONYMOUS = re.compile(r"(\.\.Lanon\.)[0-9a-f]+\.\d+$")


class Unclear(Exception):
    """A file is not what this module knows how to read. Whoever asked has to do all the work."""


class Doubt(Exception):
    """What the linker takes does not only depend on what can be reached. Then everything counts."""


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


# -- object files -------------------------------------------------------------------------------------------------------------

class Elf:
    """A relocatable x86-64 object file."""

    def __init__(self, data, name="?"):
        self.data, self.name, self._pieces = data, name, {}
        try:
            if data[:7] != b"\x7fELF\x02\x01\x01" or struct.unpack_from("<HH", data, 16) != (1, 62):
                raise Unclear(f"{name}: not an object file for x86-64")
            (at,), (size, count, names) = struct.unpack_from("<Q", data, 40), struct.unpack_from("<HHH", data, 58)
            if size != 64 or not count or names >= count or at + 64 * count > len(data):
                raise Unclear(f"{name}: the table of sections is not there")
            # name, type, flags, address, offset, size, link, info, alignment, size of an entry
            self.sections = list(struct.iter_unpack("<IIQQQQIIQQ", data[at:at + 64 * count]))
        except struct.error as e:
            raise Unclear(f"{name}: {e}") from e
        for s in self.sections:
            if s[1] != NOBITS and s[4] + s[5] > len(data):
                raise Unclear(f"{name}: a section ends behind the end of the file")
            if s[1] in (REL, WIDE, CREL):
                raise Unclear(f"{name}: a section of type {s[1]:#x}")
        self.names = names
        tables = [i for i, s in enumerate(self.sections) if s[1] == SYMTAB]
        if len(tables) > 1:
            raise Unclear(f"{name}: two tables of symbols")
        self.symtab = tables[0] if tables else None
        # name, info, other, section, value, size
        self.symbols = list(struct.iter_unpack("<IBBHQQ", self.body(self.symtab))) if tables else []

    def body(self, i):
        _, kind, _, _, at, size, *_ = self.sections[i]
        return b"" if kind == NOBITS else self.data[at:at + size]

    def text(self, table, at):
        start = self.sections[table][4] + at
        end = self.data.find(b"\0", start)
        if at >= self.sections[table][5] or end < 0:
            raise Unclear(f"{self.name}: a name that is not there")
        return self.data[start:end].decode(errors="replace")

    def section_name(self, i):
        return self.text(self.names, self.sections[i][0])

    def symbol_name(self, n):
        return self.text(self.sections[self.symtab][6], self.symbols[n][0])

    @functools.cached_property
    def loaded(self):
        """Is there anything in it that ends up in a program?"""
        return any(s[2] & ALLOC and s[5] for s in self.sections)

    @functools.cached_property
    def names_of(self):
        """The name of every symbol"""
        return [self.symbol_name(n) for n in range(len(self.symbols))]

    @functools.cached_property
    def globals(self):
        """({name that others can use: number of its symbol}, {name that somebody else should have: must he?})"""
        has, needs = {}, {}
        for n, (_, info, _, section, _, _) in enumerate(self.symbols):
            if info >> 4 == LOCAL:
                continue
            if section == UNDEFINED:
                needs[self.names_of[n]] = needs.get(self.names_of[n], False) or info >> 4 != WEAK
            else:
                has[self.names_of[n]] = n
        return has, needs

    @functools.cached_property
    def groups(self):
        """{section: name of its group}. Of all groups with one name in a program the linker keeps one and throws the others away."""
        out = {}
        for i, s in enumerate(self.sections):
            if s[1] == GROUP:
                if s[5] % 4 or not s[5] or s[6] != self.symtab or s[7] >= len(self.symbols):
                    raise Unclear(f"{self.name}: a strange group")
                alone, *mine = struct.unpack(f"<{s[5] // 4}I", self.body(i))
                if alone & 1:
                    out.update(dict.fromkeys(mine, self.names_of[s[7]] or f"section {self.section_name(self.symbols[s[7]][3])}"))
        return out

    @functools.cached_property
    def unsure(self):
        """Why the relocations may not say everything about this file. None if they do."""
        if self.symtab is None:
            return "no table of symbols"
        for i, (_, kind, flags, _, _, size, *_) in enumerate(self.sections):
            if flags & ALLOC and size and (kind not in (PROGBITS, NOBITS, UNWIND) or flags & ~(WRITE | ALLOC | CODE | MERGE | STRINGS | INFO | GROUPED | THREAD) or not USUAL.match(self.section_name(i))):
                return f"section {self.section_name(i)}"
        for n, (_, info, _, section, _, _) in enumerate(self.symbols):
            if info >> 4 > WEAK or info & 15 == COMMON or info & 15 > PER_THREAD or section >= SPECIAL and (section, info >> 4) != (ABSOLUTE, LOCAL):
                return f"symbol {self.names_of[n]}"
        return None

    @functools.cached_property
    def sha256(self):
        return hashlib.sha256(self.data).hexdigest()

    @functools.cached_property
    def relocations(self):
        """{section: [(offset, type, symbol, addend)]}, in the order of the offsets"""
        out = {}
        for i, s in enumerate(self.sections):
            if s[1] == RELA:
                if s[6] != self.symtab or s[9] != 24 or s[5] % 24 or s[7] >= len(self.sections) or s[7] in out:
                    raise Unclear(f"{self.name}: strange relocations in section {i}")
                out[s[7]] = sorted((at, info & 0xFFFFFFFF, info >> 32, add) for at, info, add in struct.iter_unpack("<QQq", self.body(i)))
        return out

    @functools.cached_property
    def unwinding(self):
        """{section with code: [((start, end) of the record, (start, end) of its common part, section of both)]}. Only .eh_frame knows whom it is about."""
        out = collections.defaultdict(list)
        for i in range(len(self.sections)):
            if not self.sections[i][2] & ALLOC or self.section_name(i) != ".eh_frame":
                continue
            body, at, code = self.body(i), 0, {a: s for a, _, s, _ in self.relocations.get(i, ())}
            ends = {}
            while at + 4 <= len(body):
                size, = struct.unpack_from("<I", body, at)
                if not size:
                    at += 4
                    continue
                if size == 0xFFFFFFFF or at + 4 + size > len(body) or size < 4:
                    raise Unclear(f"{self.name}: .eh_frame")
                ends[at], back = at + 4 + size, struct.unpack_from("<I", body, at + 4)[0]
                if back:
                    common = at + 4 - back
                    if common not in ends or at + 8 not in code:
                        raise Unclear(f"{self.name}: .eh_frame")
                    out[self.symbols[code[at + 8]][3]].append(((at, ends[at]), (common, ends[common]), i))
                at = ends[at]
        return out

    def piece(self, section, at):
        """(hash of a section without its relocations, its relocations as [(offset, type, symbol, addend)]), with what is said about its unwinding. `at`: only this one of
        a pool of constants, or None for all of it. What LLVM makes up for the name of an anonymous constant is left out."""
        if (section, at) not in self._pieces:
            _, kind, flags, _, _, size, _, _, align, each = self.sections[section]
            size = size if at is None else each
            h, rows = hashlib.sha256(json.dumps([ANONYMOUS.sub(r"\1N", self.section_name(section)), kind, flags, align, each, size]).encode()), []
            parts = [(section, (at or 0) * each, (at or 0) * each + size)]
            for (start, end), common, frames in self.unwinding.get(section, ()):
                parts += [(frames, start + 8, end), (frames, common[0] + 8, common[1])]  # behind its length and the way back to the common part, both of which say where it stands
            for s, start, end in parts:
                body = self.body(s)[start:end]
                mine = [(where - start, kind, n, add) for where, kind, n, add in self.relocations.get(s, ()) if start <= where < end]
                h.update(b"%d %d\n" % (len(body), len(mine)) + body)
                rows += mine
            self._pieces[section, at] = h.digest(), rows
        return self._pieces[section, at]

    def reach(self, wanted):
        """(digest of everything in this file that can be reached from the functions whose name contains `wanted`, names of what is not in this file, numbers of
        the sections on the way). None if there is no such function."""
        link = Link([(self.name, self)], {0})
        if not (roots := link.roots(wanted)):
            return None
        sha, outside, places = link.walk(roots)
        return sha, outside, {section for _, section in places}


class Link:
    """All object files that a program is linked from, and which of them has what.

    `files`: [(name, Elf)] in the order in which the linker gets them. `mine`: numbers of those with the workloads. `whole`: numbers of those that count in full and for
    everybody, besides those that are `unsure`. The standard library is always the same and not one of the files, but it matters what it has (`elsewhere`), since the linker may take
    that instead, and what it and the C library may call (`called`)."""

    def __init__(self, files, mine, whole=(), elsewhere=(), called=()):
        self.files, self.mine, self.elsewhere = files, sorted(mine), elsewhere
        self.whole = {o for o, (_, elf) in enumerate(files) if o in whole or elf.unsure}
        self.where, self.groups, self._alone = collections.defaultdict(list), collections.Counter(), {}
        for o, (_, elf) in enumerate(files):
            for name, n in elf.globals[0].items():
                self.where[name].append((o, n))
            self.groups.update(set(elf.groups.values()))
        self.called = sorted(n for n in self.where if n in called and n != MAIN)

    def roots(self, wanted):
        """[(name, file, number of the symbol)] of the functions of the workloads with `wanted` in their name"""
        return sorted((name, o, n) for o in self.mine for n, name in enumerate(self.files[o][1].names_of) if wanted in name and self.files[o][1].symbols[n][3] not in (UNDEFINED, ABSOLUTE))

    def find(self, name, must=True):
        """(file, number of the symbol) of what the linker takes for a name, or None if none of the files has it."""
        some = self.where.get(name, ())
        if not some:
            if BY_NAME.match(name):
                raise Doubt(f"{name} can stand for something in any file")
            return None
        if not must:
            raise Doubt(f"{name} is only there if somebody else needs the file it is in")
        if name in self.elsewhere and not name.startswith(PERSONALITY):
            raise Doubt(f"the standard library has a {name} as well")
        if len(some) > 1 and len({self.alone(*x) for x in some}) > 1:
            raise Doubt(f"{len(some)} files have a {name}, and it is not the same everywhere")
        return some[0]

    def alone(self, o, n):
        """Digest of one symbol with everything it needs in its own file. What other files could have as well is only a name in it."""
        if (o, n) not in self._alone:
            self._alone[o, n] = self.walk([("", o, n)], alone=True)[0]
        return self._alone[o, n]

    def walk(self, starts, names=(), alone=False):
        """(digest of everything that can be reached from `starts`, as `roots` returns them, and from what has one of the `names`, names that nobody has,
        {(file, section)} on the way).

        The things on the way are numbered in the order in which they are met, and a relocation is written down with the number of its target and
        not with a local name: compilers number those (.LCPI12_0), and one more function would give all others new names."""
        number, todo, outside, h, known = {}, collections.deque(), set(), hashlib.sha256(), {}

        def met(*node):
            if node not in number:
                number[node] = len(number)
                todo.append(node)
            return number[node]

        def place(o, n):
            """What a symbol stands for that file `o` has"""
            if o in self.whole and not alone:
                return ["in", met(o, None, None), n]
            elf = self.files[o][1]
            _, info, _, section, value, _ = elf.symbols[n]
            if section == ABSOLUTE:
                return ["number", value]
            if section >= len(elf.sections) or not elf.sections[section][2] & ALLOC:
                raise Unclear(f"{elf.name}: something points to section {section:#x}")
            _, _, flags, _, _, size, _, _, _, each = elf.sections[section]
            if flags & MERGE and not flags & STRINGS and info & 15 != OF_SECTION and each and value + each <= size:
                # A pool of constants of one size. The linker takes it apart, so a symbol in it stands for the one constant and not for its neighbours.
                return ["here", met(o, section, value // each), value % each]
            return ["here", met(o, section, None), value]

        def named(name, must=True):
            if alone:
                return ["name", name, must]
            if found := self.find(name, must):
                return place(*found)
            outside.add(name)
            return ["outside", name, must]

        def target(o, n):
            if (o, n) not in known:
                elf = self.files[o][1]
                if n >= len(elf.symbols):
                    raise Unclear(f"{elf.name}: no symbol {n}")
                _, info, _, section, *_ = elf.symbols[n]
                if info >> 4 != LOCAL:
                    known[o, n] = named(elf.names_of[n], section != UNDEFINED or info >> 4 != WEAK)
                elif section == UNDEFINED:
                    if n:
                        raise Unclear(f"{elf.name}: symbol {n} is nowhere")
                    known[o, n] = ["nothing"]
                else:
                    if self.groups[elf.groups.get(section)] > 1 and not alone:
                        raise Doubt(f"{elf.name}: the linker may throw away {elf.section_name(section)}")
                    known[o, n] = place(o, n)
            return known[o, n]

        h.update(json.dumps([[name, place(o, n)] for name, o, n in starts] + [[name, named(name)] for name in names]).encode())
        for o in () if alone else sorted(self.whole):
            met(o, None, None)
        while todo:
            o, section, at = todo.popleft()
            elf = self.files[o][1]
            try:
                if section is None:  # all of it, and all that it asks for or that another file might have instead
                    has, needs = elf.globals
                    h.update(json.dumps([elf.sha256, [[x, named(x, needs[x])] for x in sorted(needs) if x != MAIN], [[x, named(x)] for x in sorted(has) if x != MAIN and (len(self.where[x]) > 1 or x in self.elsewhere)]]).encode())
                    continue
                sha, rows = elf.piece(section, at)
                h.update(sha + json.dumps([[where, kind, target(o, n), add] for where, kind, n, add in rows]).encode())
            except Unclear as e:
                if o in self.mine:
                    raise
                raise Doubt(str(e)) from e
        return h.hexdigest(), outside, {(o, section) for o, section, _ in number if section is not None}

    def code(self, w):
        """(digest of all the code that a workload can reach, None), or (digest of everything, why it has to be that)"""
        if not (roots := self.roots(f"work_{w}")):
            raise Unclear(f"no object file has a function work_{w}")
        try:
            return self.walk(roots, self.called)[0], None
        except Doubt as e:
            return digest("everything", [[name, elf.sha256] for name, elf in self.files]), str(e)


def members(data, name="?"):
    """(name, content) of the files in an archive. The index of symbols is not one of them."""
    if data[:8] != b"!<arch>\n":
        raise Unclear(f"{name}: not an archive")
    at, names = 8, b""
    while at < len(data):
        head = data[at:at + 60]
        if len(head) < 60 or head[58:] != b"`\n" or not head[48:58].strip().isdigit():
            raise Unclear(f"{name}: a damaged archive")
        member, size = head[:16].rstrip(), int(head[48:58])
        body = data[at + 60:at + 60 + size]
        if len(body) != size:
            raise Unclear(f"{name}: the archive ends too early")
        at += 60 + size + size % 2
        if member == b"//":
            names = body
        elif member not in (b"/", b"/SYM64/"):
            if member[:1] == b"/" and member[1:].isdigit():
                start = int(member[1:])
                member = names[start:names.find(b"\n", start)]
            yield member.rstrip(b"/").decode(errors="replace"), body


# -- what a program was linked from -------------------------------------------------------------------------------------------

class Library:
    """An .rlib: its object files, and their hashes."""

    def __init__(self, path):
        found = [(name, Elf(body, f"{Path(path).name}({name})")) for name, body in members(Path(path).read_bytes(), Path(path).name)]
        self.files = [(name, elf) for name, elf in found if elf.loaded]  # else the linker has no use for it, as for lib.rmeta
        self.objects = [(name, elf.sha256) for name, elf in self.files]


_libraries = {}


def library(path):
    """The same file is in many builds, as a hard link."""
    s = os.stat(path)
    key = s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
    if key not in _libraries:
        _libraries[key] = Library(path)
    return _libraries[key]


def plain_name(kept):
    """keep_link.sh puts a number in front."""
    return kept.split("-", 1)[1]


@functools.lru_cache(None)
def c_files():
    """{name: content} of what a program loads when it starts: memcpy is in there."""
    out = {}
    for name in ("libc.so.6", "libm.so.6", "libgcc_s.so.1", "ld-linux-x86-64.so.2"):
        for folder in ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/lib64", "/usr/lib64", "/usr/lib"):
            if (f := Path(folder) / name).exists():
                out[name] = f.read_bytes()
                break
    return out


@functools.lru_cache(None)
def c_library():
    """Hashes of these"""
    return {name: hashlib.sha256(data).hexdigest() for name, data in c_files().items()}


@functools.lru_cache(None)
def in_c(name):
    """Do they have this name, or one that ends like it? Then one of them may call a function of the program that has it."""
    return any(name.encode() + b"\0" in data for data in c_files().values())


def arguments(relink):
    """How the linker was called, without what is different in each build although nothing changed: where the program goes, and a folder of rustc that is gone."""
    out, last = [], None
    for a in (relink / "args").read_text().splitlines():
        out.append("OUT" if last == "-o" else "RAW" if last == "-L" and a.endswith("/raw-dylibs") else re.sub(r"^((?:-L)?(?:native=|dependency=)?)/.*/target/", r"\1/evis-target/", a))
        last = a
    return out


def linked(relink, packages):
    """The `Link` of a program, from the folder of keep_link.sh, and what else the linker was given."""
    relink = Path(relink)
    kept = sorted((f for f in relink.iterdir() if f.name != "args"), key=lambda f: int(f.name.split("-")[0]))
    if len({plain_name(f.name) for f in kept}) != len(kept):
        raise Unclear("two files with one name")
    files, mine, whole, other = [], set(), set(), []
    for f in kept:
        name = plain_name(f.name)
        if f.suffix == ".rlib":
            some, all_of_it = library(f).files, packages.get(name) is None
        elif f.suffix == ".a":  # C code: rare, so it counts for everybody
            some, all_of_it = [(n, Elf(b, f"{name}({n})")) for n, b in members(f.read_bytes(), name)], True
        elif f.suffix == ".o":
            some, all_of_it = [("", Elf(f.read_bytes(), name))], False
            mine.add(len(files))
        else:
            other.append((name, hashlib.sha256(f.read_bytes()).hexdigest()))
            continue
        for n, elf in some:
            if all_of_it or not elf.loaded:  # the list of symbols that rustc wants to keep is only names
                whole.add(len(files))
            files.append((f"{name}({n})", elf))
    std = [elf.globals for a in (relink / "args").read_text().splitlines() if a.endswith(".rlib") and not a.startswith("@KEEP@") for _, elf in library(a).files]
    called = {x for _, needs in std for x in needs} | {x for _, elf in files for x in elf.globals[0] if in_c(x)}
    return Link(files, mine, whole, {x for has, _ in std for x in has}, called), other


def code_digests(relink, names, packages, needs, about=()):
    """({workload: digest or None}, {workload: why there is none}).

    `relink`: the folder of keep_link.sh. `packages`: {file name of a library: package}. `needs`: {workload: packages it can use}, which nobody has to say any more: the
    files themselves say who uses what. `about`: whatever else a digest depends on, such as the version of rustc. A library that no package is known for counts for every workload."""
    try:
        link, other = linked(relink, packages)
        common = [VERSION, list(about), arguments(Path(relink)), other, c_library()]
    except (Unclear, OSError, ValueError, IndexError) as e:
        return dict.fromkeys(names), dict.fromkeys(names, str(e))
    out, why = {}, {}
    for w in names:
        try:
            out[w] = digest(common, w, *link.code(w))
        except (Unclear, KeyError, IndexError) as e:
            out[w], why[w] = None, str(e)
    return out, why


# -- which package is an entry of a plan about? ---------------------------------------------------------------------------------

def packages_of(target, triple):
    """{file name of a library: its package}, from the folders that Cargo made for a build. Nothing is guessed from the names."""
    return {f.name: f.parts[-4] for f in (Path(target) / triple / "release/build").glob("*/*/out/lib*.rlib")}


def modules_of(relink, packages):
    """{module as LLVM calls it: package}. rustc names an object file after the module it was made from: <crate>-<hash>.<module>.rcgu.o"""
    out = {}
    for f in Path(relink).iterdir():
        if f.suffix == ".rlib":
            names, package = [n for n, _ in library(f).objects], packages.get(plain_name(f.name))
        else:
            names, package = [plain_name(f.name)] if f.name.endswith(".rcgu.o") else [], "workloads"
        for n in names:
            if n.endswith(".rcgu.o") and package:
                out[n.removesuffix(".rcgu.o").split(".", 1)[1]] = package
    return out


_ABOUT = re.compile(rb'"metadata":\{"module":"([^"\\]+)","function":"([^"\\]+)"')


def functions_of(contracts):
    """{function: modules it is in}, from the contracts of a survey and from the list of all functions next to them. The same function can be in several: an
    `#[inline]` one is in every crate that uses it."""
    out = collections.defaultdict(set)
    for f in sorted(Path(contracts).rglob("*.jsonl")):
        for line in f.read_bytes().splitlines():
            if m := _ABOUT.search(line):
                out[m[2].decode()].add(m[1].decode())
            elif line.strip():
                row = json.loads(line)
                about = row.get("metadata", row)
                if "function" in about:  # else it is about a module
                    out[about["function"]].add(about["module"])
    return {k: sorted(v) for k, v in out.items()}


EVERYWHERE = "*"  # stands for all packages


def plan_packages(plan, functions, modules, ids=False):
    """{package: digest of what the plan says about it}, and under `*` what counts for all of them.

    `plan` is a verified evis.plan.v1. `functions` and `modules` are what the two functions above return. How the plugin looks things up decides what goes where:
    hints by module and function, lowerings by function in whatever module it is, and the kernels for pixels by the formula of a loop, wherever that is.
    So a kernel for pixels, a guard for Clang, and everything about a function that no contract names count for all packages. So does whether a section
    is empty, since the plugin then leaves out whole passes.

    The arbiter numbers its entries, so one entry more gives all later ones another `id`. The plugin only writes the id into its log, and
    without `ids` it does not count. `ids_show` says whether that is still true."""
    from evis_opt import plan_schema
    rows = collections.defaultdict(list)
    for section, _, e in plan_schema.entries_of(plan):
        if section == "stage1_hints":
            where = [e["module"]]
        elif section == "stage2_lowering" or (section == "stage3_anti_slp" and e["ir_sha256"]):  # without the hash it is good for any function of that name
            where = functions.get(e["function"], [None])
        else:
            where = [None]
        about = {modules.get(m) for m in where}
        said = [section, {k: v for k, v in e.items() if k != "sha256" and (ids or k != "id")}]
        for p in {EVERYWHERE} if None in about else about:
            rows[p].append(said)
    rows[EVERYWHERE] += [["empty", s, not plan[s]] for s in plan_schema.SECTIONS] + [[k, plan[k]] for k in ("schema", "version", "arbiter")]
    rows[EVERYWHERE].append([plan["digests"]["vec_source"], plan["digests"]["seq_kernels"]])
    return {p: digest(r) for p, r in rows.items()}


def ids_show(plan, program):
    """Is an id of the plan in the program that was built with it? Then the plugin does more with it than to write it into the log."""
    from evis_opt import plan_schema
    ids, data = collections.defaultdict(list), Path(program).read_bytes()
    for section, _, e in plan_schema.entries_of(plan):
        if "id" in e:
            ids[section].append(e["id"])
    for some in ids.values():
        start = os.path.commonprefix(some).encode()
        if len(start) < 4 or (start in data and any(i.encode() in data for i in some)):
            return True
    return False


def moved(old, new):
    """The packages whose part of the plan is another one, or None for all of them. Both are lists of `plan_packages`, one per plugin."""
    if len(old) != len(new) or any(a is None or b is None or a.get(EVERYWHERE) != b.get(EVERYWHERE) for a, b in zip(old, new)):
        return None
    return {p for a, b in zip(old, new) for p in a | b if a.get(p) != b.get(p)}


# -- compilers ------------------------------------------------------------------------------------------------------------------

class Tokens:
    """One pool of compilers for several Cargos at once.

    The builds of a comparison are of very different size: Val-1 takes longer than Train and Val-2 together. If each gets its fixed share, the small ones are done
    early and their processors have nothing to do. Cargo and rustc speak the protocol of GNU make for this: a pipe with one byte for each compiler
    that may run. Whoever starts one takes a byte, and puts it back afterwards. A running Cargo has one compiler that it need not ask for, so
    `one` takes a byte for the Cargo itself. All in all there are never more than `n`, and when a small build is done, its byte goes to the large one."""

    def __init__(self, n):
        self.n = n
        self.read, self.write = os.pipe()
        os.write(self.write, b"+" * n)

    def close(self):
        os.close(self.read), os.close(self.write)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @contextlib.contextmanager
    def one(self):
        byte = os.read(self.read, 1)
        try:
            yield self
        finally:
            os.write(self.write, byte)

    @property
    def env(self):
        return {"MAKEFLAGS": f"-j --jobserver-auth={self.read},{self.write}", "CARGO_BUILD_JOBS": str(self.n)}


def longest_first(jobs, seconds):
    """`seconds(job)` or None if nobody knows, which counts as long."""
    return sorted(jobs, key=lambda j: -(1e9 if (s := seconds(j)) is None else s))
