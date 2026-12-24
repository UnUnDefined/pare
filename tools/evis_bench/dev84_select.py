"""What does a change of the plugin or of its plan leave as it was? dev84.py asks this twice, and whenever the answer is not certain it is "nothing".

    which packages have to be compiled again       `plan_packages`: the entries of a plan, sorted by the package they are about. An arm that differs from an
                                                   earlier one only in its plan starts with the libraries of that one
    which workloads have to be measured again      `code_digests`: one digest per workload, over all that the linker takes for it

The digest of a workload. All 25 to 31 workloads of a split are one program, so the hash of the program says nothing about one of them. But keep_link.sh keeps
everything the program was linked from. From the function `work_<name>` this follows the relocations through the object file of the program: sections with code,
constants, tables, unwinding. For each it takes the bytes, the flags, the alignment and every relocation. Of all libraries that the workload can
reach, by what Cargo says it depends on or by a symbol that something refers to, it takes every object file in full. Not in the digest:
  * `lib.rmeta` in a library. rustc reads it, the linker does not: it has no section that is loaded. It is different in every build with a plugin, since
    the path of the plugin is in it, so with it no workload would ever be the same as in the plain program
  * what `main` does before the clock starts, such as reading the input. The clock and Callgrind only look at `work_<name>`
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

VERSION = 1  # part of every digest and of every seed. One more if the meaning changes

ALLOC, MERGE, STRINGS, GROUPED = 0x2, 0x10, 0x20, 0x200  # flags of a section
SYMTAB, RELA, NOBITS, REL, WIDE, CREL = 2, 4, 8, 9, 18, 0x40000014  # types of sections. WIDE: more sections than 16 bits can count
UNDEFINED, ABSOLUTE = 0, 0xFFF1  # instead of the number of a section
WEAK, OF_SECTION = 2, 3  # binding and type of a symbol


# Constants without a name of their own. rustc numbers them, so if one is gone, all later ones in the crate have another name and the same content
ANONYMOUS = re.compile(r"(\.\.Lanon\.[0-9a-f]+\.)\d+$")


class Unclear(Exception):
    """A file is not what this module knows how to read. Whoever asked has to do all the work."""


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


# -- object files -------------------------------------------------------------------------------------------------------------

class Elf:
    """A relocatable x86-64 object file."""

    def __init__(self, data, name="?"):
        self.data, self.name = data, name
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
    def globals(self):
        """(names that others can use, names that somebody else has to have)"""
        has, needs = set(), set()
        for n, (_, info, _, section, _, _) in enumerate(self.symbols):
            if info >> 4:  # not a local one
                (needs if section == UNDEFINED else has).add(self.symbol_name(n))
        return has, needs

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

    def reach(self, wanted):
        """(digest of everything that can be reached from the functions whose name contains `wanted`, names of what is not in this file, numbers of the
        sections on the way). None if there is no such function.

        The things on the way are numbered in the order in which they are met, and a relocation is written down with the number of its target and
        not with a local name: compilers number those (.LCPI12_0), and one more function would give all others new names. For the same reason the number in
        the name of a section for an anonymous constant is left out. What is in the section counts, and where the relocations in it lead."""
        roots = sorted({(self.symbol_name(n), s[3]) for n, s in enumerate(self.symbols) if s[3] not in (UNDEFINED, ABSOLUTE) and wanted in self.symbol_name(n)})
        if not roots:
            return None
        number, todo, outside, h = {}, collections.deque(), set(), hashlib.sha256()

        def met(section, piece=None):
            if section >= len(self.sections) or not self.sections[section][2] & ALLOC:
                raise Unclear(f"{self.name}: something points to section {section}")
            if (section, piece) not in number:
                number[section, piece] = len(number)
                todo.append((section, piece))
            return number[section, piece]

        def target(n):
            if n >= len(self.symbols):
                raise Unclear(f"{self.name}: no symbol {n}")
            _, info, _, section, value, _ = self.symbols[n]
            if section == UNDEFINED:
                if not n:
                    return ["nothing"]
                outside.add(self.symbol_name(n))
                return ["outside", self.symbol_name(n), info >> 4]
            if section == ABSOLUTE:
                return ["number", value]
            if section >= 0xFF00:
                raise Unclear(f"{self.name}: a symbol in section {section:#x}")
            _, _, flags, _, _, size, _, _, _, each = self.sections[section]
            if info >> 4 == WEAK or flags & GROUPED:  # the linker may take the one of another file
                outside.add(self.symbol_name(n))
            if flags & MERGE and not flags & STRINGS and info & 15 != OF_SECTION and each and value + each <= size:
                # A pool of constants of one size. The linker takes it apart, so a symbol in it stands for the one constant and not for its neighbours.
                return ["here", met(section, value // each), value % each]
            return ["here", met(section), value]

        def write(section, start, end):
            body = self.body(section)[start:end]
            h.update(b"%d\n" % len(body) + body)
            rows = [[at - start, kind, target(n), add] for at, kind, n, add in self.relocations.get(section, ()) if start <= at < end]
            h.update(json.dumps(rows).encode())

        for name, section in roots:
            h.update(f"{name} {met(section)}\n".encode())
        while todo:
            section, piece = todo.popleft()
            _, kind, flags, _, _, size, _, _, align, each = self.sections[section]
            h.update(json.dumps([ANONYMOUS.sub(r"\1N", self.section_name(section)), kind, flags, align, each, size if piece is None else each]).encode())
            write(section, *((0, size) if piece is None else (piece * each, piece * each + each)))
            for (start, end), common, frames in self.unwinding.get(section, ()):
                write(frames, start + 8, end)  # behind its length and the way back to the common part, both of which say where it stands
                write(frames, common[0] + 8, common[1])
        return h.hexdigest(), outside, {section for section, _ in number}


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
    """An .rlib: its object files with their hashes, and the names in them."""

    def __init__(self, path):
        self.objects, self.has, self.needs = [], set(), set()
        for name, body in members(Path(path).read_bytes(), Path(path).name):
            elf = Elf(body, f"{Path(path).name}({name})")
            if elf.loaded:  # else the linker has no use for it, as for lib.rmeta
                has, needs = elf.globals
                self.objects.append((name, hashlib.sha256(body).hexdigest()))
                self.has |= has
                self.needs |= needs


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
def c_library():
    """Hashes of what a program loads when it starts: memcpy is in there."""
    out = {}
    for name in ("libc.so.6", "libm.so.6", "libgcc_s.so.1", "ld-linux-x86-64.so.2"):
        for folder in ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/lib64", "/usr/lib64", "/usr/lib"):
            if (f := Path(folder) / name).exists():
                out[name] = hashlib.sha256(f.read_bytes()).hexdigest()
                break
    return out


def arguments(relink):
    """How the linker was called, without what is different in each build although nothing changed: where the program goes, and a folder of rustc that is gone."""
    out, last = [], None
    for a in (relink / "args").read_text().splitlines():
        out.append("OUT" if last == "-o" else "RAW" if last == "-L" and a.endswith("/raw-dylibs") else re.sub(r"^((?:-L)?(?:native=|dependency=)?)/.*/target/", r"\1/evis-target/", a))
        last = a
    return out


def code_digests(relink, names, packages, needs, about=()):
    """({workload: digest or None}, {workload: why there is none}).

    `relink`: the folder of keep_link.sh. `packages`: {file name of a library: package}. `needs`: {workload: packages it can use}. `about`: whatever else a
    digest depends on, such as the version of rustc. A library that no package is known for counts for every workload."""
    relink = Path(relink)
    try:
        kept = sorted((f for f in relink.iterdir() if f.name != "args"), key=lambda f: int(f.name.split("-")[0]))
        libraries = {plain_name(f.name): library(f) for f in kept if f.suffix == ".rlib"}
        if len(libraries) != sum(f.suffix == ".rlib" for f in kept):
            raise Unclear("two libraries with one name")
        objects = {plain_name(f.name): f.read_bytes() for f in kept if f.suffix != ".rlib"}
        # The allocator, the list of symbols, archives of C code: small or rare, so these count for everybody.
        mine = {n: Elf(b, n) for n, b in objects.items() if n.endswith(".o") and b"work_" in b}
        other = [(n, hashlib.sha256(b).hexdigest()) for n, b in sorted(objects.items()) if n not in mine]
        common = [VERSION, list(about), arguments(relink), other, c_library()]
    except (Unclear, OSError, ValueError, IndexError) as e:
        return dict.fromkeys(names), dict.fromkeys(names, str(e))
    owner = {}
    for n, x in libraries.items():
        for symbol in x.has:
            owner.setdefault(symbol, n)
    out, why = {}, {}
    for w in names:
        try:
            found = [(n, r) for n, x in sorted(mine.items()) if (r := x.reach(f"work_{w}"))]
            if len(found) != 1:
                raise Unclear(f"{len(found)} object files have a function work_{w}")
            (name, (sha, outside, _)), = found
            used = {n for n in libraries if packages.get(n) is None or packages[n] in needs[w]}
            todo = [*outside, *(s for n in used for s in libraries[n].needs)]
            todo += [s for n, x in mine.items() if n != name for s in x.globals[1]]
            seen = set()
            while todo:
                if (s := todo.pop()) not in seen:
                    seen.add(s)
                    if (n := owner.get(s)) and n not in used:
                        used.add(n)
                        todo += libraries[n].needs
            rest = [(n, hashlib.sha256(objects[n]).hexdigest()) for n in sorted(mine) if n != name]
            out[w] = digest(common, w, sha, rest, [(n, libraries[n].objects) for n in sorted(used)])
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
