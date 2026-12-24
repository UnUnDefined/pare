"""No Rust here: `laws.Reader.size` with a memory, for the question how much of the gain is a cache and how much is Rust.

`size` counts the kinds of operations in a formula. varlen.Scout counts them anew on every call, 219,000 times on the slice, although
almost all terms are the same as the last time. What is found out about a term stays true as long as nobody writes into
`whole` (operators written out by the checker) about a term that was looked at, and as long as the same values have names."""
from pare_contract import laws

_size, _operands = laws.Reader.size, laws.Reader.operands


class Whole(dict):
    """`Reader.whole`, which drops what was remembered when it changes for a term that was looked at."""

    def __init__(self, given):
        super().__init__(given)
        self.memos, self.met = {}, set()

    def _change(self, i):
        if i in self.met:
            self.memos, self.met = {}, set()

    def __setitem__(self, i, v):
        self._change(i)
        super().__setitem__(i, v)

    def setdefault(self, i, v=None):
        if i not in self:
            self[i] = v
        return self[i]

    def pop(self, i, *other):
        self._change(i)
        return super().pop(i, *other)

    def __ior__(self, other):
        for i, v in dict(other).items():
            self[i] = v
        return self

    def __delitem__(self, i):
        raise NotImplementedError

    update = clear = popitem = __delitem__


def _get(self):
    return self.__dict__["whole"]


def _set(self, given):
    self.__dict__["whole"] = given if type(given) is Whole else Whole(given)


def size(self, ts, seen=None):
    w = self.whole
    return _size(self, ts, w.memos.setdefault(tuple(self.said.items()), {}))


def operands(self, t):
    self.whole.met.add(t.id)
    return _operands(self, t)


def install():
    laws.Reader.whole = property(_get, _set)
    laws.Reader.size, laws.Reader.operands = size, operands


def uninstall():
    if "whole" in vars(laws.Reader):
        del laws.Reader.whole
    laws.Reader.size, laws.Reader.operands = _size, _operands
