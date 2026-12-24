"""Results that this checker reached before, kept on disk.

Off unless `$PARE_CONTRACT_CACHE` names a directory (census.py: `--cache`). `shared` stands for the one of all worktrees, `contracts` in
evis_cache.config.cache_root(), which is what runtime_bench.py takes if nothing is said. It is never taken without being asked for: a process that changes the
checker while it runs, as some tests do to see whether a mistake is found, would leave its wrong proofs to all others. An answer is looked up by

    sha256(what was asked, canonical contract bytes, code that can have a say in the answer, solver versions, limits)

so it is only found again for the same words, judged by the same code. Change one byte of a contract, or of a module that takes part in
answering this kind of question, and the old answers are gone. Change another one, and they stay.

Which modules those are is read off the source (`sources`), never written down by hand. Beginning with the functions that answer a kind
of question (`asked`), every import that Python would carry out is followed. An import inside a function counts if that function can be reached: its
name, or a text that is its name, occurs anywhere in code that is reached (and for a method, the name of its class too). Where a class picks one of
its own methods by a name that comes from data, all of them count. That is more than what really runs, and never less, except for a name that is put
together at run time and looked up in some other object. tools/test_pare_canonical_cache.py compares it with what Python did execute. If a module loads others by
name (importlib), or a kind of question is not known here, all modules count.

Some files outside this package count for every answer (`OUTSIDE`): evis_cache, which can answer in place of the solvers, evis_accel, which can stand in for
the samples, and the source of pare-scan. The program itself differs from one worktree to the next, and where it took part it is in the question (scan.version).

The sources are read once, when this module is loaded, and all keys of the process speak of what they were then. If one of them is edited
while the process runs, nobody can say which version was loaded, so answers that it has a say in are no longer kept.

Every entry carries an HMAC over its key and its content, made with a key that lies outside the cache directory and that only
the owner can read. An entry that was edited, cut off, moved to another key or written by somebody else does not
match and is treated as absent: the question is asked again. This guards against damage and stale files. It does
not guard against somebody who can read that key or change this code.

"Not proved" is kept too, with the time limits as part of the key: it means "not within these limits".
"""
import ast
import functools
import hashlib
import hmac
import json
import os
import secrets
import sys
import tempfile
import zlib
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
GATE_VERSION = 3  # what counts as proved. Also changes with every byte of the code, see `checker`
KEY_FILE = "PARE_CONTRACT_CACHE_KEY"  # environment variable: another place for the key
SHARED = "shared"  # as a directory: the one of all worktrees
CANONICAL = "PARE_CONTRACT_CANONICAL"  # environment variable: a file with what was proved about the same regions in other crates, see canonical_cache.py


def canonical(x):
    """The one way to write a contract, or anything else made of JSON values, as bytes."""
    return json.dumps(x, sort_keys=True, separators=(",", ":")).encode()


def _versions():
    import bitwuzla
    import z3
    return [sys.version, z3.get_version_string(), getattr(bitwuzla, "__version__", None) or bitwuzla.version()]


def _stamp(file):
    s = file.stat()
    return s.st_mtime_ns, s.st_ctime_ns, s.st_size


def _outside():
    """Files that are not in this package and have a say in every answer. Those that are missing cannot have one."""
    tools = HERE.parent
    some = [*tools.glob("evis_cache/*.py"), *tools.glob("evis_contract/*.py"), tools / "pare_alive2/noundef_gate.py",
            *(tools / "evis_accel" / f for f in ("__init__.py", "remember.py", "src/lib.rs", "src/canon_and_smt.rs")), *tools.parent.glob("src/scan/*.rs"), tools.parent / "src/bin/pare-scan.rs"]
    return sorted(f for f in some if f.is_file())


_SOURCES = {f: (_stamp(f), f.read_bytes()) for f in HERE.glob("*.py")}
OUTSIDE = {f: (_stamp(f), f.read_bytes()) for f in _outside()}


def _bytes(file):
    return _SOURCES[file][1] if file in _SOURCES else file.read_bytes()


def _package(where):
    return list(_SOURCES) if where == HERE else list(where.glob("*.py"))


def unchanged(files=tuple(_SOURCES)):
    """Whether these files are still what they were when this process started."""
    try:
        return all(f in _SOURCES and _stamp(f) == _SOURCES[f][0] for f in files) and all(_stamp(f) == was for f, (was, _) in OUTSIDE.items())
    except OSError:
        return False


@functools.lru_cache(None)
def outside():
    """Hash of the files in OUTSIDE."""
    return hashlib.sha256(b"".join(f"{f.relative_to(HERE.parents[1])}\0".encode() + hashlib.sha256(text).digest() for f, (_, text) in OUTSIDE.items())).hexdigest()


def _digest(files):
    h = hashlib.sha256(repr((GATE_VERSION, _versions(), outside())).encode())
    for f in sorted(files):
        h.update(f"{f.name}\0".encode() + hashlib.sha256(_bytes(f)).digest())
    return h.hexdigest()


@functools.lru_cache(None)
def checker():
    """Hash of everything that decides what counts as proved: all modules of this package and both solvers. For whoever keeps results of
    his own. The entries of this cache have narrower keys, see `code`."""
    for f in _SOURCES:
        _facts(f)  # a process that forks workers calls this first, and then they need not parse the sources again
    return _digest(_SOURCES)


_everything = checker


# -- which modules have a say -------------------------------------------------------------------------

class _Scope(NamedTuple):
    """What names mean in a piece of source."""
    package: frozenset  # all modules
    me: str  # the module it is in
    owner: str  # the class it is in, if any
    modules: dict  # {name: the modules of this package that an import gives it}
    taken: dict  # {name: {(module, name there)}}, for what is imported from a module of this package
    local: frozenset  # variables of the function


class _Code:
    """What a piece of source does that matters here."""

    def __init__(self, nodes, scope):
        self.names = set()  # (module, name) of what can be a function or a class. The module is None for a text that could be a name
        self.attributes = set()  # x of anything.x: a method
        self.imports, self.whole = set(), set()  # modules, and those that are handed around, so that anything in them can be used
        self.picks = set()  # classes of which it calls a method whose name comes from data
        by_name = False  # it can load or call something whose name is not in the source
        stack = list(nodes)
        while stack:
            n = stack.pop()
            if isinstance(n, ast.Name):
                if n.id not in scope.local:
                    self.names |= {(scope.me, n.id)} | scope.taken.get(n.id, set())
                if isinstance(n.ctx, ast.Load):
                    self.whole |= scope.modules.get(n.id, set())
                    by_name |= n.id in ("__import__", "globals", "eval", "exec")
            elif isinstance(n, ast.Attribute):
                self.attributes.add(n.attr)
                if isinstance(n.value, ast.Name) and n.value.id in scope.modules:
                    self.names |= {(m, n.attr) for m in scope.modules[n.value.id]}
                    continue
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "exec" and len(n.args) > 1:
                stack.extend([*n.args, *n.keywords])  # code that sees nothing but the names it is given
                continue
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr" and not isinstance(n.args[1], ast.Constant):
                self.picks |= {scope.owner if n.args[0].id in ("self", "cls") else n.args[0].id} if isinstance(n.args[0], ast.Name) else set()
            elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier():
                self.names.add((None, n.value))  # getattr(x, "name"), or a table of names
                self.attributes.add(n.value)
            elif isinstance(n, ast.Import):
                self.imports |= {part for a in n.names for part in a.name.split(".")}
            elif isinstance(n, ast.ImportFrom):
                self.imports |= {*(n.module or "").split("."), *(a.name for a in n.names)}
                self.whole |= {(n.module or "").rpartition(".")[2]} if any(a.name == "*" for a in n.names) else set()
            stack.extend(ast.iter_child_nodes(n))
        self.imports = {"*"} if by_name or self.imports & {"importlib", "runpy", "pkgutil"} else self.imports & scope.package
        self.whole &= scope.package


class _Module(NamedTuple):
    first: _Code  # what is executed when it is imported
    later: dict  # {(class or None, function): [what is executed when it is called]}. A function inside another belongs to that one
    classes: dict  # {class: names of those it is made from}
    taken: dict  # see _Scope


def _facts(file):
    """The _Module of a source file."""
    return _parsed(file.stem, _bytes(file), file.parent.name, frozenset(f.stem for f in _package(file.parent)))


@functools.lru_cache(256)
def _parsed(name, text, parent, package):
    """Decorators, default values and everything else in the body of a class are executed at once, and what is under
    `if __name__ == "__main__"` never is."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):  # nobody can say what it would do
        tree = ast.parse("import importlib")

    def bound(body):
        """(modules, taken) as in _Scope, and the variables that get their value here."""
        modules, taken, other, shared, stack = {}, {}, set(), set(), list(body)
        while stack:
            n = stack.pop()
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                source = (getattr(n, "module", None) or "").rpartition(".")[2]
                for a in n.names:
                    m = a.name.rpartition(".")[2]
                    if source in package:
                        taken.setdefault(a.asname or a.name, set()).add((source, a.name))
                    elif m in package and source in ("", parent):
                        modules.setdefault(a.asname or m, set()).add(m)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                other.add(n.id)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                other.add(n.name)
            elif isinstance(n, ast.Global):
                shared.update(n.names)
            if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                stack.extend(ast.iter_child_nodes(n))  # those have variables of their own
        return modules, taken, other - shared - modules.keys() - taken.keys()
    modules, taken, _ = bound(tree.body)
    first, later, classes = [], {}, {}

    def go(body, owner):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                a = n.args
                first.extend([*n.decorator_list, *a.defaults, *(d for d in a.kw_defaults if d is not None)])
                mine, here, local = bound(n.body)
                local |= {x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg) if x is not None}
                seen = [{**{k: v for k, v in all_.items() if k not in local}, **new} for all_, new in ((modules, mine), (taken, here))]
                later.setdefault((owner, n.name), []).append(_Code(n.body, _Scope(package, name, owner, *seen, frozenset(local))))
            elif isinstance(n, ast.ClassDef):
                first.extend([*n.decorator_list, *n.bases, *(k.value for k in n.keywords)])
                classes.setdefault(n.name, set()).update(x.id if isinstance(x, ast.Name) else x.attr for x in n.bases if isinstance(x, (ast.Name, ast.Attribute)))
                go(n.body, n.name)
            elif isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name) and n.test.left.id == "__name__":
                go(n.orelse, owner)
            elif isinstance(n, (ast.If, ast.Try, ast.With)):  # there can be functions in there
                go([x for k in ("body", "orelse", "finalbody") for x in getattr(n, k, ())], owner)
                first.extend(x for x in (getattr(n, "test", None), *getattr(n, "items", ()), *getattr(n, "handlers", ())) if x is not None)
            else:
                first.append(n)
    go(tree.body, None)
    return _Module(_Code(first, _Scope(package, name, None, modules, taken, frozenset())), later, classes, taken)


@functools.lru_cache(None)
def reach(*roots, where=HERE, never=()):
    """(modules, {(module, class or None, function)}) that can take part when one of these functions ("module.function") runs. `never`: functions that
    do not, though their name comes up, and "module.*" for all of a module."""
    modules, calls, names, attributes, whole, picks = {}, set(), {tuple(r.split(".")) for r in roots}, set(), set(), set()  # modules: name -> _Module
    imports = {"__init__", *(m for m, _ in names)}

    def add(code):
        for mine, theirs in ((names, code.names), (attributes, code.attributes), (whole, code.whole), (imports, code.imports), (picks, code.picks)):
            mine |= theirs

    def named(m, name):
        return m in whole or (m, name) in names or (None, name) in names

    def reached(m, owner, name):
        if f"{m}.{name}" in never or f"{m}.*" in never:
            return False
        return named(m, name) if owner is None else named(m, owner) and (m in whole or name in attributes or name.startswith("__") or owner in picks)
    while True:
        before = [len(x) for x in (modules, calls, names, picks)]
        for m in imports - modules.keys() - {"*"}:
            modules[m] = _facts(where / f"{m}.py")
            add(modules[m].first)
        for m, of in modules.items():
            for name, elsewhere in of.taken.items():  # m.name, and m has it from another module
                if named(m, name):
                    names |= elsewhere
            for c, bases in of.classes.items():
                if c in picks or bases & picks:  # what is called `self` can be of any class of the family
                    picks |= {c, *bases}
            for (owner, name), codes in of.later.items():
                if (m, owner, name) not in calls and reached(m, owner, name):
                    calls.add((m, owner, name))
                    for code in codes:
                        add(code)
        if "*" in imports:
            return tuple(sorted(f.stem for f in _package(where))), calls
        if [len(x) for x in (modules, calls, names, picks)] == before and imports <= modules.keys():
            return tuple(sorted(modules)), calls


def sources(*roots, where=HERE, never=()):
    """The files of `reach`."""
    return tuple(where / f"{m}.py" for m in reach(*roots, where=where, never=never)[0])


def _claims(words):
    """The kinds of all claims in the words of a claim, those inside it included."""
    if isinstance(words, dict):
        return ({words["claim"]} if isinstance(words.get("claim"), str) else set()).union(*map(_claims, words.values()))
    return set().union(*map(_claims, words)) if isinstance(words, (list, tuple)) else set()


# claims.gate says which function judges a kind of claim. It is asked here (`judges`), so what it could have said for other kinds does not count. This
# file is part of every key, but what it calls elsewhere only decides about keys.
HANDS_OVER, HERE_ONLY = "claims.gate", "proof_cache.*"


@functools.lru_cache(None)
def judges(kind):
    """The function that proves claims of this kind, if that is not the gate itself."""
    from pare_contract import claims
    known = {c.__name__: c for c in claims.ALL}
    f = claims.gate(known[kind]) if kind in known else None
    return () if f is None else (f"{f.__module__.rpartition('.')[2]}.{f.__name__}",)


def asked(question):
    """(functions that answer a question, functions they never call), or None if this kind of question is not known: then everything counts."""
    what = question[0] if question else None
    if what == "gate":
        kinds = sorted(_claims(json.loads(question[2])))
        return ("hacks.gate", *sorted({j for k in kinds for j in judges(k)})), (HANDS_OVER, HERE_ONLY)
    f = {"check_self": "region._checked", "contracts in a file": "corpus.look", "in full": "branches.in_full",
         "everything": "census.discover_region", "everything about": "census.discover_region"}.get(what)
    return f and ((f,), (HERE_ONLY,))


@functools.lru_cache(None)
def _code(roots, never, more):
    files = frozenset({HERE / "proof_cache.py", *more, *sources(*roots, never=never)})
    return _digest(files), files


_more = ()


def also(modules):
    """From now on these have a say in every answer too: somebody put them between the checker and the solvers, where `reach` cannot see them."""
    global _more
    _more = tuple(HERE / f"{m}.py" for m in modules)


def _judges(question):
    """(hash of all that has a say in the answer to this question, those files)."""
    how = None if checker is not _everything else asked(question)  # somebody put another one in its place, and that one speaks for every question
    return (checker(), frozenset(_SOURCES)) if how is None else _code(*how, _more)


def code(question):
    """Hash of all that has a say in the answer to this question, and of nothing else."""
    return _judges(question)[0]


def secret():
    """The key that entries are signed with. It is made when it is first needed, and only this user can read it."""
    f = Path(os.environ.get(KEY_FILE) or Path.home() / ".config/pare-contract/cache.key")
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        mine = f.with_name(f"{f.name}.{os.getpid()}")
        with open(os.open(mine, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
            out.write(secrets.token_bytes(32))
        try:
            os.link(mine, f)  # whoever comes first decides
        except FileExistsError:
            pass
        mine.unlink()
    return f.read_bytes()


class ProofCache:
    """A file for each entry, with its key as the name. `get` and `put` take the parts of the question; what is stored is JSON. A file is
    renamed into its place, so whoever reads it gets all of it, and the last one who writes it wins."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.secret = secret()
        self.hits = self.misses = self.rejected = 0

    def key(self, *question):
        return hashlib.sha256(canonical([code(question), *question])).hexdigest()

    def _mac(self, key, body):
        return hmac.new(self.secret, key.encode() + b"\0" + body, hashlib.sha256).hexdigest()

    def get(self, *question):
        """What was stored for this question, or None."""
        key = self.key(*question)
        try:
            line = (self.dir / key).read_bytes()
        except OSError:
            self.misses += 1
            return None
        name, mac, body = (line.rstrip(b"\n").split(b" ", 2) + [b"", b""])[:3]
        try:
            if name != key.encode() or not hmac.compare_digest(mac.decode("ascii"), self._mac(key, body)):
                raise ValueError("it was changed after it was written")
            out = json.loads(zlib.decompress(bytes.fromhex(body.decode("ascii"))))
        except (ValueError, zlib.error) as e:
            self.rejected += 1
            print(f"proof cache: entry {key[:12]} is ignored: {e}", file=sys.stderr)
            return None
        self.hits += 1
        return out

    def put(self, value, *question):
        if not unchanged(_judges(question)[1]):
            return
        key = self.key(*question)
        body = zlib.compress(canonical(value), 1).hex().encode()
        line = b" ".join((key.encode(), self._mac(key, body).encode(), body))
        fd, mine = tempfile.mkstemp(prefix=".tmp-", dir=self.dir)
        try:
            with open(fd, "wb") as f:
                f.write(line + b"\n")
            os.replace(mine, self.dir / key)
        except BaseException:
            Path(mine).unlink(missing_ok=True)
            raise


class NoCache:
    """Knows nothing and keeps nothing, for whoever asks for the shared cache while it is turned off."""
    hits = misses = rejected = 0

    def get(self, *question):
        return None

    def put(self, value, *question):
        pass


@functools.lru_cache(4)
def _open(directory):
    return ProofCache(directory)


def shared():
    """The directory that all worktrees share, or None if shared caches are turned off (see evis_cache/config.py)."""
    try:
        from evis_cache import config
    except ImportError:
        return None
    return config.cache_root() / "contracts" if config.enabled() else None


def current():
    """The cache in use, or None."""
    directory = os.environ.get("PARE_CONTRACT_CACHE")
    if directory == SHARED:
        directory = shared()
        return NoCache() if directory is None else _open(str(directory))
    return _open(directory) if directory else None


def _with_other_crates(find, question):
    """`find`, but first with the claims that were proved about the same region under other names, if such a store is in use. They are proved again here.
    From the first region on, this process also asks that store before it asks the solvers."""
    path = os.environ.get(CANONICAL)
    if not path or question[0] != "everything about":
        return find
    from pare_contract import canonical_cache
    store = canonical_cache.opened(path)
    canonical_cache.remember_questions(store)
    return lambda: canonical_cache.discover(json.loads(question[1]), json.loads(question[2]), store, lambda *_: find())[0]


def answer(find, *question, write=lambda x: x, read=lambda x: x, keep=lambda x: True):
    """What `find()` returns, or what it returned when the same was asked before. `write` and `read` turn it into JSON values
    and back. An exception is not an answer and is not kept, and neither is what `keep` turns down."""
    cache, find = current(), _with_other_crates(find, question)
    if cache is None:
        return find()
    known = cache.get(*question)
    if known is not None:
        return read(known["is"])
    out = find()
    if keep(out):
        cache.put({"is": write(out)}, *question)
    return out
