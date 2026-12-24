"""Two speedups for Layer-1 discovery that change no answer, switched on and off from outside.

    import evis_accel
    evis_accel.install()      # builds the library if it is missing or older than its source, about a second
    evis_accel.uninstall()

  samples    `Inputs.column`, `truth` and `where` of terms.py and `verify.falsified` run in Rust (src/lib.rs)
  size       `laws.Reader.size` remembers what it found out about a term (remember.py). Plain Python, no Rust

Three more functions of the library are for whoever wants them, installed or not. Each has a twin in Python that says the same:

  falsified_batch     fast_filter.bv_falsified_batch, many questions in one call
  canon_smt2_hash     canon_smt2.canonical_smt2 with the SHA-256 and the BLAKE2b of the result. canon_smt2.py uses it by itself if the library is there
  struct_hash_jsonl   monomorph_dedup.rough of each contract of a JSONL text

What runs in Rust is not trusted with a proof. Samples only refuse claims and choose what to try. The one exception is
`verify.satisfiable`, where a sample that meets the hypotheses shows that they have a model.
"""
import ctypes
import os
import subprocess
import sys
import weakref
from array import array
from pathlib import Path

from pare_contract import terms, verify

from . import remember

HERE = Path(__file__).resolve().parent
LIBRARY = Path(os.environ.get("EVIS_ACCEL_OUT") or HERE.parents[1] / "target/evis_accel/libevis_accel.so")
OPS = {op: i for i, op in enumerate("const lin xor ite eq0 zext sext ext concat lut and or mul ult slt shl lshr ashr udiv urem sdiv srem".split())}
PYTHON = 22  # symbols, memory and whatever has more than 128 bits
UNKNOWN_TERM, NEED_VALUES = 2, 3
LOW = (1 << 64) - 1

_lib = None
_need = (ctypes.c_uint64 * 2)()
_room, _bits, _low, _high = 0, None, None, None  # where the library writes its answers
_live = weakref.WeakSet()  # all arenas


def build():
    """Compile if there is no library, or an older one."""
    sources = HERE / "src/lib.rs", HERE / "src/canon_and_smt.rs", HERE / "build.sh"
    if not LIBRARY.exists() or LIBRARY.stat().st_mtime < max(s.stat().st_mtime for s in sources):
        subprocess.run(["bash", HERE / "build.sh"], check=True, stdout=subprocess.DEVNULL)
    return LIBRARY


def library():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(str(build()))
        p, n, i = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
        for name, result, args in (("arena_new", p, []), ("arena_free", None, [p]), ("batch_new", p, []), ("batch_free", None, [p]), ("table", n, [p, p, n]), ("push", n, [p, p, n]),
                                   ("give", None, [p, i, i, n, p, p, n, ctypes.c_int]), ("falsified", ctypes.c_int, [p, p, n, i, p, n, p]),
                                   ("where", ctypes.c_int, [p, p, n, p, n, p, p]), ("column", ctypes.c_int, [p, p, n, i, p, p, p]),
                                   ("fast_falsify_batch", ctypes.c_int, [p, p, n, p, n, n, p, p, p]), ("canon_smt2_hash", ctypes.c_int, [p, n, p, n, p, p, p]),
                                   ("struct_hash_jsonl", ctypes.c_int64, [p, n, p, n])):
            f = getattr(_lib, "evis_" + name)
            f.restype, f.argtypes = result, args
    return _lib


def _space(n):
    global _room, _bits, _low, _high
    if n > _room:
        _room = max(2 * n, 1024)
        _bits, _low, _high = ((ctypes.c_uint64 * k)() for k in (_room // 64 + 1, _room, _room))


class Arena:
    """The terms of one Builder that the library knows."""

    def __init__(self, builder):
        self.lib, self.builder = library(), weakref.ref(builder)
        self.pointer = self.lib.evis_arena_new()
        self.known, self.asked, self.tables = set(), {}, {}  # ids, id -> term whose values come from Python, id of the bytes -> (number, bytes)
        _live.add(self)

    def __del__(self):
        self.lib.evis_arena_free(self.pointer)

    def owns(self, t):
        b = self.builder()
        return b is not None and b.table.get((t.op, t.w, tuple(a.id for a in t.args), t.val)) is t

    def push(self, ts):
        """Tell the library about these terms and all they are made of. If this is interrupted, it is done again."""
        known, new, asked, out, stack = self.known, set(), {}, [], list(ts)
        while stack:
            t = stack.pop()
            i = t.id
            if i in known or i in new:
                continue
            new.add(i)
            op, w, args, val = t.op, t.w, t.args, t.val
            stack += args
            code = OPS.get(op, PYTHON)
            if code == PYTHON or w > 128 or any(a.w > 128 for a in args):
                code, constants, asked[i] = PYTHON, (), t
            elif op == "const" or op == "xor" or op == "ext":
                constants = val,
            elif op == "lin":
                constants = val[0], *val[1]
            elif op == "lut":
                constants = self._table(val[1]),
            else:
                constants = ()
            out += (i, code, w, len(args), len(constants))
            for a in args:
                out += a.id, a.w
            for c in constants:
                out += c & LOW, c >> 64 & LOW
        self.asked.update(asked)
        data = array("Q", out)
        self.lib.evis_push(self.pointer, data.buffer_info()[0], len(data))
        known |= new

    def _table(self, data):
        if id(data) not in self.tables:
            self.tables[id(data)] = self.lib.evis_table(self.pointer, data, len(data)), data
        return self.tables[id(data)][0]


class Batch:
    """The columns of one `Inputs` in the library."""

    def __init__(self, inputs, arena):
        self.arena, self.lib = arena, arena.lib
        self.inputs = weakref.ref(inputs)
        self.pointer = self.lib.evis_batch_new()

    def __del__(self):
        self.lib.evis_batch_free(self.pointer)

    def supply(self, code, ts):
        """What the library asked for before it can go on."""
        if code == UNKNOWN_TERM:
            self.arena.push(ts)
            return
        i, have = _need
        s, t = self.inputs(), self.arena.asked[i]
        rows = s.rows[have:]
        if t.op == "sym":
            new = [s.symbol(row, t) for row in rows]
        elif t.op == "select":
            new = [s.byte(row, t.val, at) for row, at in zip(rows, s.column(t.args[0])[have:])]
        elif t.op == "const":
            new = [t.val] * len(rows)
        else:
            new = terms.evaluate_all(t.op, t.w, t.val, t.args, [s.column(a)[have:] for a in t.args])
        n, high = len(new), None
        if n != len(rows):  # the library would ask for the same again and again
            raise RuntimeError(f"{t}: {n} values for {len(rows)} rows")
        if t.w > 128:
            s.columns[i] = [*s.columns.get(i, ())[:have], *new]
            low = array("Q", [v != 0 for v in new])
        elif t.w > 64:
            low, high = array("Q", [v & LOW for v in new]), array("Q", [v >> 64 for v in new])
        else:
            low = array("Q", new)
        self.lib.evis_give(self.pointer, i, t.w, have, low.buffer_info()[0], high and high.buffer_info()[0], n, t.w > 128)


def _batch(inputs, t):
    """The batch of an `Inputs`, or None if nobody knows which Builder its terms are from."""
    for arena in list(_live):
        if arena.owns(t):
            inputs.native = Batch(inputs, arena)
            return inputs.native
    return None


def _of(b):
    """The batch of the samples of a Builder."""
    arena = b.__dict__.get("arena")
    if arena is None:
        arena = b.arena = Arena(b)
    b.samples.native = batch = Batch(b.samples, arena)
    return batch


def falsified(b, hyps, goal):
    """A sample input that meets every hypothesis and not the goal."""
    s = b.samples
    batch = s.__dict__.get("native") or _of(b)
    ids = array("I", [h.id for h in hyps])
    ask, at, n = batch.lib.evis_falsified, ids.buffer_info()[0], len(ids)
    while True:
        r = ask(batch.arena.pointer, batch.pointer, len(s.rows), goal.id, at, n, _need)
        if r < 2:
            return r == 1
        batch.supply(r, [goal, *hyps])


def falsified_batch(b, pairs):
    """[falsified(b, hypotheses, goal) for each pair], in one call."""
    if not pairs:
        return []
    s = b.samples
    batch = s.__dict__.get("native") or _of(b)
    asked, terms_ = array("I"), {}
    for hyps, goal in pairs:
        asked.extend((goal.id, len(hyps), *(h.id for h in hyps)))
        terms_[goal.id] = goal
        terms_.update((h.id, h) for h in hyps)
    out, done = ctypes.create_string_buffer(len(pairs)), (ctypes.c_size_t * 2)()
    while True:
        r = batch.lib.evis_fast_falsify_batch(batch.arena.pointer, batch.pointer, len(s.rows), asked.buffer_info()[0], len(asked), len(pairs), out, done, _need)
        if r < 2:
            return [x == 1 for x in out.raw]
        batch.supply(r, list(terms_.values()))


def canon_smt2_hash(text):
    """(canonical bytes, SHA-256, BLAKE2b of 32 bytes, both as hex) of an SMT-LIB2 text, or None if it has no canonical form."""
    data = text.encode()
    out, n, sha, b2b = ctypes.create_string_buffer(len(data) or 1), ctypes.c_size_t(), ctypes.create_string_buffer(32), ctypes.create_string_buffer(32)
    if library().evis_canon_smt2_hash(data, len(data), out, len(data), ctypes.byref(n), sha, b2b):
        return None
    return ctypes.string_at(out, n.value), sha.raw.hex(), b2b.raw.hex()


def struct_hash_jsonl(data):
    """The rough hash of each line of these bytes that is not empty, 0 for one that is no contract."""
    most = data.count(b"\n") + 1
    out = (ctypes.c_uint64 * most)()
    return out[:library().evis_struct_hash_jsonl(data, len(data), out, most)]


def where(self, ts):
    """The rows in which all of these hold, as the bits of one number."""
    ts, n = list(ts), len(self.rows)
    if not ts:
        return (1 << n) - 1
    batch = self.__dict__.get("native") or _batch(self, ts[0])
    if batch is None:
        return _where(self, ts)
    _space(n)
    ids = array("I", [t.id for t in ts])
    ask, at, count = batch.lib.evis_where, ids.buffer_info()[0], len(ids)
    while True:
        r = ask(batch.arena.pointer, batch.pointer, n, at, count, _bits, _need)
        if r < 2:
            return _bits[0] if n <= 64 else int.from_bytes(memoryview(_bits).cast("B")[:(n + 63) // 64 * 8], "little")
        batch.supply(r, ts)


def truth(self, t):
    """The rows in which a term is not 0, as the bits of one number."""
    have, bits = self.truths.get(t.id, (0, 0))
    if have != len(self.rows):
        if self.__dict__.get("native") is None and _batch(self, t) is None:
            return _truth(self, t)
        bits = where(self, (t,))
        self.truths[t.id] = len(self.rows), bits
    return bits


def column(self, t):
    """The values of a term in all rows. Worked out once, and further when there are more rows."""
    got, n = self.columns.get(t.id), len(self.rows)
    if got is not None and len(got) == n:
        return got
    batch = self.__dict__.get("native") or _batch(self, t)
    if batch is None:
        return _column(self, t)
    if t.w > 128:  # Python keeps these, and asking if they are 0 works them out
        where(self, (t,))
        return self.columns[t.id]
    _space(n)
    while True:
        r = batch.lib.evis_column(batch.arena.pointer, batch.pointer, n, t.id, _low, _high, _need)
        if r < 2:
            break
        batch.supply(r, (t,))
    out = self.columns[t.id] = _low[:n] if t.w <= 64 else [x | y << 64 for x, y in zip(_low[:n], _high[:n])]
    return out


_falsified, _where, _truth, _column = verify.falsified, terms.Inputs.where, terms.Inputs.truth, terms.Inputs.column


def _everywhere(name, old, new):
    """Replace a function in every module of the checker that imported it by name."""
    for key, module in list(sys.modules.items()):
        if key.startswith("pare_contract") and vars(module).get(name) is old:
            setattr(module, name, new)


def install(samples=True, size=True):
    """For Builders made from now on, and for those that exist: values worked out before are kept or worked out again, the same ones."""
    from pare_contract import branches, hacks
    hacks.everything()  # so that every module that uses `falsified` is there
    if samples:
        library()
        _everywhere("falsified", _falsified, falsified)
        terms.Inputs.where, terms.Inputs.truth, terms.Inputs.column = where, truth, column
    if size and not hasattr(branches.Wording, "heard"):  # feat/wc-discovery-speed has such a memory of its own, and two get in each other's way
        remember.install()


def uninstall():
    _everywhere("falsified", falsified, _falsified)
    terms.Inputs.where, terms.Inputs.truth, terms.Inputs.column = _where, _truth, _column
    remember.uninstall()
