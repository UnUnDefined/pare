#!/usr/bin/env python3
"""Why the first k turns of a loop may run without the call that grows a buffer.

    python3 -B tools/pare_opt_vec/proofs.py [--part I/N] [--only WORD]     prove everything, or one of N parts of about the same size
    python3 -B tools/pare_opt_vec/proofs.py --log FILE                     was every test that the plugin wrote into a program proved here?

Every question is written once, as SMT-LIB text, and asked twice: Bitwuzla and Z3 both have to answer, and both have to say the same.
All numbers are symbols: every cap and len, len > cap too, every number of pushes, 8, 16, 32 and 64 bits. The proof goes by induction over
the turns. s is the number of turns of the chunk that are left, and S = s * m what they may still use up.

  product   (n + 1) * m = n * m + m, and n / 2^c is a shift. The only thing that has to be known about a product.
  room      The headline. room = usub_sat(cap, len), k = min(turns_left - 1, room / m). `start`: if k > 0, then len + k*m <= cap in whole
            numbers, so nothing wraps around. `step`: if len + S <= cap and a turn is left, each push of this turn finds len + j < cap, so
            grow_one is not called, and what is left still fits. `last`: the last turn is not among the k, so the old loop leaves itself.
  turns     The same for every test the plugin counts: a value that moves by at most m a turn towards a limit neither reaches nor passes
            it in the first D / m turns. `inexact` is for pushes that happen in some turns only.
  signed    Signed numbers compared as unsigned ones with the top bit flipped.
  apart     Two ranges of addresses that pass the test in front of the copy have no byte in common, wherever they lie.
  within    A piece of such a range is apart from the other one too.
  inside    Whatever an address does in k turns stays in the range that was tested. By induction over the turns too.
  state     An induction variable after k turns is start + k * step.
  push      One push of the whole program. Old loop: header of the buffer in memory, read and written by every push. Copy: header in
            registers. If the two agree before it, and `room` and `inside` hold, then it does not grow the buffer, cap and ptr stay what
            they were, both read, add up and write the same, and they agree after it. A turn is a row of pushes, some of them behind a
            test of the data that both loops answer alike, and where nothing is pushed nothing changes. So they agree after each turn and
            after k turns, and storing len gives the memory that the old loop would have left.

Division is taken by its definition, q * m + r = n with r < m, which is what SMT-LIB and LLVM mean by udiv for m > 0.

Spoiled questions leave out one thing each: the saturation, the last turn, a push, the overlap test, the size of the last write. There
both solvers have to find a counterexample. Those about numbers are computed again here, without a solver.

Not proved: that the plugin reads the code right. tools/test_pare_opt_vec.py tests that by running programs.
"""
import argparse
import ctypes
import json
import re
import resource
import sys
import time
from pathlib import Path

import bitwuzla
import z3

MAX_STEP, MAX_SPAN, MAX_STRIDE, MAX_TURNS = 1024, 1024, 4096, 1 << 40  # as in llvm-plugin/evis/evis_seq_vec_prefix.cpp, the tests compare them
WIDTHS = (8, 16, 32, 64)
LIMIT_MS = 60000


# -- writing questions ------------------------------------------------------------------------------------

def bv(v, w):
    return f"(_ bv{v % (1 << w)} {w})"


class Question:
    """Text that is satisfiable exactly if the claim is false."""

    def __init__(self, name, holds=True, replay=None):
        self.name, self.holds, self.replay, self.lines, self.n, self.symbols, self.facts, self.claims = name, holds, replay, [], 0, [], [], []

    def var(self, name, w):
        self.lines.append(f"(declare-const {name} (_ BitVec {w}))")
        self.symbols.append(name)
        return name

    def let(self, w, text):
        self.n += 1
        self.lines.append(f"(define-fun v{self.n} () (_ BitVec {w}) {text})")
        return f"v{self.n}"

    def given(self, *facts):
        """Returns them, so that a claim can say what it needs."""
        self.facts += facts
        return facts

    def claim(self, *claims, uses=None):
        """Each claim may use what is given and the claims before it. `uses` names the few that are enough, which makes it faster."""
        for c in claims:
            before = [*self.facts, *(x for x, _ in self.claims)]
            if uses is not None and not set(uses) <= set(before):
                raise ValueError(f"{self.name}: a claim uses what is neither given nor proved before: {set(uses) - set(before)}")
            self.claims.append((c, list(uses) if uses is not None else before))
        return claims

    def texts(self):
        """One text for each claim. If the question is spoiled, one for all of them without any help: it is enough that one is false."""
        def text(facts, claim):
            return "\n".join(["(set-logic QF_ABV)", *self.lines, *(f"(assert {x})" for x in facts), f"(assert (not {claim}))"]) + "\n"
        if not self.holds:
            return [text(self.facts, "(and true " + " ".join(c for c, _ in self.claims) + ")")]
        return [text(uses, c) for c, uses in self.claims]


def zx(x, by):
    return f"((_ zero_extend {by}) {x})"


def usub_sat(a, b, w):
    return f"(ite (bvuge {a} {b}) (bvsub {a} {b}) {bv(0, w)})"


def umin(a, b):
    return f"(ite (bvult {a} {b}) {a} {b})"


# -- the claims ----------------------------------------------------------------------------------------------

def total(*terms):
    text = terms[0]
    for x in terms[1:]:
        text = f"(bvadd {text} {x})"
    return text


def product(w):
    q = Question(f"product w={w}")
    n, m = q.var("n", w), q.var("m", w)
    q.claim(f"(= (bvmul (bvadd {n} {bv(1, w)}) {m}) (bvadd (bvmul {n} {m}) {m}))")
    return q


def shift(c, w):
    q = Question(f"product shift={c} w={w}")
    n = q.var("n", w)
    q.claim(f"(= (bvlshr {n} {bv(c, w)}) (bvudiv {n} {bv(1 << c, w)}))")
    return q


MORE = 4  # bits on top, so that sums are those of whole numbers


def division(q, w, high, low, distance, m, small=None):
    """(k * m) for k = distance / m, distance = usub_sat(high, low) or 0, if k > 0. Written as after + m: what the last of the k turns uses up
    and what the others do. Proves low + k * m <= high in whole numbers, and returns that claim. `small`: only numbers of turns and steps below
    this, and a real product. That is for questions that have a counterexample, which has to be one of numbers."""
    b = w + MORE
    after, r, d, every = q.var("after", w), q.var("r", w), q.var("distance", b), q.var("every", b)
    turn = q.given(f"(bvuge {m} {bv(1, w)})", f"(= {every} {total(zx(after, MORE), zx(m, MORE))})", f"(= {total(every, zx(r, MORE))} {d})")
    q.given(f"(bvult {r} {m})")
    (is_,) = q.given(f"(= {d} {distance})")
    if small:
        n = q.var("n", w)
        q.given(f"(bvult {n} {bv(small, w)})", f"(bvult {m} {bv(small, w)})", f"(= {after} (bvmul {n} {m}))")
        return q.claim(f"(bvule {total(low, every)} {high})")
    (some,) = q.claim(f"(bvuge {d} {bv(1, b)})", uses=turn)
    (order,) = q.claim(f"(bvuge {high} {low})", uses=[some, is_])
    q.claim(f"(= {high} {total(low, d)})", f"(bvult {d} {bv(1 << w, b)})", uses=[order, some, is_])
    q.claim(f"(bvule {every} {d})", uses=turn)
    return q.claim(f"(bvule {total(low, every)} {high})", uses=[f"(= {high} {total(low, d)})", f"(bvult {d} {bv(1 << w, b)})", f"(bvule {every} {d})"])


def room_start(spoil=None):
    """`spoil`: "wrap" subtracts without saturation, "more" has room for one more."""
    def replay(v):
        space = (v["cap"] - v["len"]) % 2 ** 64 if spoil == "wrap" else max(v["cap"] - v["len"], 0) + (spoil == "more")
        return v["m"] >= 1 and space // v["m"] >= 1 and v["len"] + space // v["m"] * v["m"] > v["cap"]  # the last push of the chunk does not fit

    q = Question("room start" + (f" spoiled: {spoil}" if spoil else ""), spoil is None, replay)
    cap, len_, m = (q.var(x, 64) for x in ("cap", "len", "m"))
    space = zx(f"(bvsub {cap} {len_})" if spoil == "wrap" else usub_sat(cap, len_, 64), MORE)
    if spoil == "more":
        space = total(space, bv(1, 64 + MORE))
    division(q, 64, zx(cap, MORE), zx(len_, MORE), space, m, small=256 if spoil else None)
    return q


def room_step(spoil=None):
    """`spoil`: "pushes" makes one push more than was counted."""
    def replay(v):
        return v["len"] + v["after"] + v["m"] <= v["cap"] and v["j"] < v["m"] + 1 and (v["len"] + v["j"] >= v["cap"] or v["len"] + v["m"] + 1 + v["after"] > v["cap"])

    q = Question("room step" + (f" spoiled: {spoil}" if spoil else ""), spoil is None, replay)
    b = 64 + MORE
    cap, len_, m, after, j = (zx(q.var(x, 64), MORE) for x in ("cap", "len", "m", "after", "j"))
    done = total(m, bv(1, b)) if spoil == "pushes" else m
    q.given(f"(bvuge {m} {bv(1, b)})", f"(bvule {total(len_, after, m)} {cap})", f"(bvult {j} {done})")
    q.claim(f"(bvult {total(len_, j)} {cap})", f"(bvule {total(len_, after, done)} {cap})")
    return q


def room_last(spoil=None):
    """`spoil`: "last" takes all turns."""
    def replay(v):
        k = min(v["left"], v["fit"])
        return v["left"] >= 1 and v["t"] < k and v["t"] + 1 >= v["left"]

    q = Question("room last" + (f" spoiled: {spoil}" if spoil else ""), spoil is None, replay)
    left, fit, t = (q.var(x, 64) for x in ("left", "fit", "t"))
    k = q.let(64, umin(left if spoil else f"(bvsub {left} {bv(1, 64)})", fit))
    q.given(f"(bvuge {left} {bv(1, 64)})", f"(bvult {t} {k})")
    q.claim(f"(bvult {t} {fit})", f"(bvult {total(zx(t, 1), bv(1, 65))} {zx(left, 1)})")
    return q


def turns(way, exact, w, part, spoil=None):
    """`way`: up or down. The tested value is low + o + moved (low + o - moved), o <= span. `spoil`: "zero" does not look whether low and
    low + span lie on both sides of zero, "step" moves further than m."""
    def replay(v):
        top, low, limit, m, n = 1 << w, v["low"], v["limit"], v["m"], v.get("n", 0)
        high = (low + v["span"]) % top
        d = max(limit - high, 0) if way == "up" else max(low - limit, 0)
        first, last = (low, low + v["span"] + n * m) if way == "up" else (low - n * m, low + v["span"])  # in the n + 1 turns it may be anything between these
        return m >= 1 and d // m == n + 1 and (last >= top or (last >= limit if way == "up" else first <= limit))  # through zero, or at the limit

    q = Question(f"turns {way} {'exact' if exact else 'inexact'} w={w} {part}" + (f" spoiled: {spoil}" if spoil else ""), spoil is None, replay if spoil == "zero" else None)
    b, wide = w + MORE, lambda x: zx(x, MORE)
    low, limit, m = (q.var(x, w) for x in ("low", "limit", "m"))
    span = bv(0, w) if exact else q.var("span", w)
    fits = f"(bvult {total(wide(low), wide(span))} {bv(1 << w, b)})"
    if part == "start":
        high = q.let(w, f"(bvadd {low} {span})")
        d = q.let(w, usub_sat(limit, high, w) if way == "up" else usub_sat(low, limit, w))
        if not exact and spoil != "zero":
            d = q.let(w, f"(ite (bvule {low} {high}) {d} {bv(0, w)})")
        ends = (wide(limit), wide(high)) if way == "up" else (wide(low), wide(limit))
        (below,) = division(q, w, *ends, wide(d), m, small=16 if spoil else None)
        q.claim(fits)
        if way == "up":
            same = f"(= {wide(high)} {total(wide(low), wide(span))})"
            q.claim(same, uses=[fits])
            q.claim(f"(bvule {total(wide(low), wide(span), 'every')} {wide(limit)})", uses=[same, below])
        return q
    after, moved, o, d = (q.var(x, w) for x in ("after", "moved", "o", "d"))
    (one, inner, less) = q.given(f"(bvuge {m} {bv(1, w)})", f"(bvule {o} {span})", f"(= {d} {m})" if exact else f"(bvule {wide(d)} {total(wide(m), bv(spoil == 'step', b))})")
    if way == "up":  # the order of the sums is one in which each is a part of the next
        now = q.let(b, total(wide(low), wide(moved)))
        rest = q.let(b, total(now, wide(span), wide(after)))
        q.given(f"(bvule {total(rest, wide(m))} {wide(limit)})")
        q.claim(f"(bvult {total(now, wide(o))} {wide(limit)})", f"(bvule {total(rest, wide(d))} {wide(limit)})")
        return q
    now, there = q.let(b, total(wide(limit), wide(moved))), q.let(b, total(wide(low), wide(o)))
    rest = q.let(b, total(now, wide(after)))
    (left, _) = q.given(f"(bvule {total(rest, wide(m))} {wide(low)})", fits)
    x = q.let(b, f"(bvsub {there} {wide(moved)})")
    q.claim(f"(bvult {rest} {wide(low)})", uses=[one, left])
    (before,) = q.claim(f"(bvult {now} {wide(low)})", uses=[f"(bvult {rest} {wide(low)})"])
    (ahead,) = q.claim(f"(bvult {now} {there})", uses=[before])
    q.claim(f"(bvult {wide(limit)} {x})", uses=[ahead])
    (small,) = q.claim(f"(bvult {there} {bv(1 << w, b)})", uses=[inner, fits])
    (back,) = q.claim(f"(bvule {wide(moved)} {there})", uses=[ahead])
    q.claim(f"(bvult {x} {bv(1 << w, b)})", uses=[small, back])
    q.claim(f"(bvule {total(rest, wide(d))} {wide(low)})", uses=[less, left])
    return q


def signed(w, flip=True):
    q = Question(f"signed w={w}" + ("" if flip else " spoiled: the top bit is not flipped"), flip)
    a, b, c, top = q.var("a", w), q.var("b", w), q.var("c", w), bv(1 << (w - 1), w)
    f = (lambda x: f"(bvxor {x} {top})") if flip else (lambda x: x)
    q.claim(f"(= (bvslt {a} {b}) (bvult {f(a)} {f(b)}))", f"(= {f(f'(bvadd {a} {c})')} (bvadd {f(a)} {c}))")
    return q


def far_apart(p, n, q, m):
    """What the plugin asks: the way from each start to the other one is not shorter than what lies there."""
    return f"(bvuge (bvsub {q} {p}) {n})", f"(bvuge (bvsub {p} {q}) {m})"


def apart(one_way=False):
    q = Question("apart" + (" spoiled: one way only" if one_way else ""), not one_way)
    p, n, r, m, i, j = (q.var(x, 64) for x in "pnrmij")
    q.given(*far_apart(p, n, r, m)[:1 if one_way else 2], f"(bvult {i} {n})", f"(bvult {j} {m})")
    q.claim(f"(not (= (bvadd {p} {i}) (bvadd {r} {j})))")
    return q


def within():
    """What is apart from a range is apart from every piece of it that has at least one byte, as every push has. The header lies `way` behind
    the start, any number modulo 2^64."""
    q = Question("within")
    start, bytes_, into, size, way, n = (q.var(x, 64) for x in ("start", "bytes", "into", "size", "way", "n"))
    data, head = q.let(64, f"(bvadd {start} {into})"), q.let(64, f"(bvadd {start} {way})")
    q.given(f"(bvult {bytes_} {bv(1 << 63, 64)})", f"(bvule {into} {bytes_})", f"(bvuge {size} {bv(1, 64)})", f"(bvule {size} (bvsub {bytes_} {into}))", f"(bvule {n} {bv(1 << 22, 64)})", *far_apart(start, bytes_, head, n))
    q.claim(*far_apart(data, size, head, n))
    return q


def inside(way, part, short=False):
    """An address starts at base + o, o < span with the size of the access in it, and moves by at most `stride` a turn. `far` is what k - 1
    turns may move it, `rest` what the turns after this one may. `short` leaves the size of the last access out of the range."""
    q = Question(f"inside {way} {part}" + (" spoiled: without the size of the last access" if short else ""), not short)
    base, far, moved, rest, span, o, stride, d = (q.var(x, 64) for x in ("base", "far", "moved", "rest", "span", "o", "stride", "d"))
    small = [f"(bvule {x} {bv(MAX_TURNS * MAX_STRIDE, 64)})" for x in (far, moved, rest, stride)] + [f"(bvule {span} {bv(1 << 22, 64)})"]
    q.given(*small, f"(bvult {o} {span})")
    if part == "step":  # not the last turn: one stride of the rest is for the next one
        q.given(f"(bvule {total(moved, rest, stride)} {far})", f"(bvule {d} {stride})")
        q.claim(f"(bvule {total(moved, rest, d)} {far})")
        return q
    size = far if short else q.let(64, total(far, span))
    start = base if way == "up" else q.let(64, f"(bvsub {base} {far})")
    at = q.let(64, total(f"(bv{'add' if way == 'up' else 'sub'} {base} {moved})", o))
    q.given(f"(bvule {total(moved, rest)} {far})")
    q.claim(f"(bvult (bvsub {at} {start}) {size})", f"(bvult {size} {bv(1 << 63, 64)})")
    return q


def state(w, late=False):
    """By induction: right after 0 turns, and if right after t turns, then after one more. k counts in 64 bits, the variable in w."""
    q = Question(f"state w={w}" + (" spoiled: one turn too few" if late else ""), not late)
    start, step, t = q.var("start", w), q.var("step", w), q.var("t", 64)
    cut = (lambda x: x) if w == 64 else (lambda x: f"((_ extract {w - 1} 0) {x})")
    after = lambda n: f"(bvadd {start} (bvmul {cut(n)} {step}))"  # noqa: E731
    now, next_ = after(t), after(t if late else f"(bvadd {t} {bv(1, 64)})")
    q.claim(f"(= {after(bv(0, 64))} {start})", f"(= (bvadd {now} {step}) {next_})")
    return q


class Memory:
    """What was there before, and a list of writes. `when` is a condition or None."""

    def __init__(self, q, base, writes=()):
        self.q, self.base, self.writes = q, base, tuple(writes)

    def write(self, at, value, size, when=None):
        return Memory(self.q, self.base, (*self.writes, (at, value, size, when)))

    def byte(self, at):
        q, text = self.q, f"(select {self.base} {at})"
        for where, value, size, when in self.writes:
            off = q.let(64, f"(bvsub {at} {where})")
            pick = f"((_ extract 7 0) {value})"
            for i in range(1, size):
                pick = f"(ite (= {off} {bv(i, 64)}) ((_ extract {8 * i + 7} {8 * i}) {value}) {pick})"
            hit = f"(bvult {off} {bv(size, 64)})"
            text = q.let(8, f"(ite {hit if when is None else f'(and {when} {hit})'} {pick} {text})")
        return text

    def read(self, at, size):
        parts = [self.byte(self.q.let(64, f"(bvadd {at} {bv(i, 64)})")) for i in range(size)]
        return self.q.let(8 * size, parts[0] if size == 1 else "(concat " + " ".join(reversed(parts)) + ")")


def push(size, spoil=None):
    """One push of `size` bytes, and what is read before it. Header and data, len and what is read, lie anywhere: their distances are symbols
    too. `spoil`: "overlap" leaves out the test of the data against the header, "source" the one of what is read against len, "room" the
    bound on the turns."""
    q = Question(f"push size={size}" + (f" spoiled: {spoil}" if spoil else ""), spoil is None)
    q.lines.append("(declare-const memory (Array (_ BitVec 64) (_ BitVec 8)))")
    cap, ptr, length, way, gap, any_, sum_ = (q.var(x, 64) for x in ("cap", "ptr", "len", "way", "gap", "any", "sum"))
    value, here, limit, where = q.var("value", 8 * size), q.var("old_len", 64), q.var("old_cap", 64), q.var("old_ptr", 64)
    data = q.let(64, f"(bvadd {ptr} (bvmul {length} {bv(size, 64)}))")
    head = q.let(64, f"(bvadd {data} {way})")
    at_len, at_ptr = (q.let(64, f"(bvadd {head} {bv(n, 64)})") for n in (16, 8))
    source = q.let(64, f"(bvadd {at_len} {gap})")
    copy = Memory(q, "memory")
    old = copy.write(at_len, length, 8)  # they agree: the memory of the old loop is that of the copy with len stored
    is_cap, is_ptr = q.given(f"(= {copy.read(head, 8)} {cap})", f"(= {copy.read(at_ptr, 8)} {ptr})")
    reads = q.given(f"(= {here} {old.read(at_len, 8)})", f"(= {limit} {old.read(head, 8)})", f"(= {where} {old.read(at_ptr, 8)})")  # what the old loop reads
    seen = [x.read(source, size) for x in (old, copy)]
    full = [q.let(64, zx(x, 64 - 8 * size) if size < 8 else x) for x in seen]
    room = q.given(f"(bvult {length} {cap})") if spoil != "room" else ()  # what `room` says about this push
    clear = q.given(*far_apart(data, bv(size, 64), head, bv(24, 64))) if spoil != "overlap" else ()  # what the test in front of the copy, `inside` and `within` say
    other = q.given(*far_apart(source, bv(size, 64), at_len, bv(8, 64))) if spoil != "source" else ()
    if spoil:  # any counterexample will do, so not all of them have to be searched
        q.given(f"(= {head} {bv(4096, 64)})", f"(= {length} {bv(8, 64)})")
    miss = [q.claim(f"(bvuge (bvsub (bvadd {at} {bv(i, 64)}) {data}) {bv(size, 64)})", uses=clear)[0] for at in (head, at_ptr) for i in range(8)] if spoil is None else []
    unseen = [q.claim(f"(bvuge (bvsub (bvadd {source} {bv(i, 64)}) {at_len}) {bv(8, 64)})", uses=other)[0] for i in range(size)] if spoil is None else []
    (same_len,) = q.claim(f"(= {here} {length})", uses=reads[:1])
    (same_cap,) = q.claim(f"(= {limit} {cap})", uses=[reads[1], is_cap])
    (same_ptr,) = q.claim(f"(= {where} {ptr})", uses=[reads[2], is_ptr])
    q.claim(f"(not (= {here} {limit}))", uses=[same_len, same_cap, *room])  # so grow_one is not called
    (same,) = q.claim(f"(= {seen[0]} {seen[1]})", uses=unseen)  # so both push the same
    q.claim(f"(= (bvadd {sum_} {full[0]}) (bvadd {sum_} {full[1]}))", uses=[same])  # and add up the same
    old = old.write(q.let(64, f"(bvadd {where} (bvmul {here} {bv(size, 64)}))"), value, size).write(at_len, q.let(64, f"(bvadd {here} {bv(1, 64)})"), 8)
    copy = copy.write(data, value, size)
    q.claim(f"(= {old.byte(any_)} {copy.write(at_len, q.let(64, f'(bvadd {length} {bv(1, 64)})'), 8).byte(any_)})", uses=[same_len, same_ptr])
    q.claim(f"(= {copy.read(head, 8)} {cap})", uses=[is_cap, *miss])
    q.claim(f"(= {copy.read(at_ptr, 8)} {ptr})", uses=[is_ptr, *miss])
    return q


def claims():
    out = [product(w) for w in (*WIDTHS, 128)] + [shift(c, w) for w in WIDTHS for c in range(1, min(w, 11))]
    out += [room_start(), room_step(), room_last()]
    out += [turns(way, exact, w, part) for w in WIDTHS for way in ("up", "down") for exact in (True, False) for part in ("start", "step")]
    out += [signed(w) for w in WIDTHS] + [apart(), within()] + [state(w) for w in WIDTHS]
    out += [inside(way, part) for way in ("up", "down") for part in ("now", "step")]
    out += [push(size) for size in (1, 2, 4, 8)]
    return out


def spoiled():
    out = [room_start("wrap"), room_start("more"), room_step("pushes"), room_last("last")]
    out += [turns(way, False, w, "start", "zero") for w in WIDTHS for way in ("up", "down")]
    out += [turns(way, False, w, "step", "step") for w in WIDTHS for way in ("up", "down")]
    out += [signed(w, False) for w in WIDTHS] + [apart(True)] + [state(w, True) for w in WIDTHS]
    out += [inside(way, "now", True) for way in ("up", "down")]
    out += [push(size, s) for size in (1, 2, 4, 8) for s in ("overlap", "source", "room")]
    return out


# -- asking ---------------------------------------------------------------------------------------------------

def ask(text):
    """(answer of Bitwuzla, answer of Z3, values Z3 found or None)."""
    o = bitwuzla.Options()
    o.set(bitwuzla.Option.TIME_LIMIT_PER, LIMIT_MS)
    p = bitwuzla.Parser(bitwuzla.TermManager(), o)
    p.parse(text, True, False)
    first = {bitwuzla.Result.SAT: "sat", bitwuzla.Result.UNSAT: "unsat"}.get(p.bitwuzla().check_sat(), "unknown")
    s = z3.SolverFor("QF_BV" if "Array" not in text else "QF_ABV")
    s.set("timeout", LIMIT_MS)
    s.from_string(text)
    second, values = str(s.check()), None
    if second == "sat":
        model = s.model()
        values = {str(d): model[d].as_long() for d in model.decls() if d.arity() == 0 and z3.is_bv_value(model[d])}
    return first, second, values


def check(q):
    """What is wrong with the answers, or None."""
    want = "unsat" if q.holds else "sat"
    for i, text in enumerate(q.texts()):
        first, second, values = ask(text)
        if (first, second) != (want, want):
            return f"{q.name}, claim {i}: wanted {want}, Bitwuzla says {first} and Z3 {second}"
        if q.replay and values is not None and not q.replay({s: 0 for s in q.symbols} | values):
            return f"{q.name}: the counterexample is none"
    return None


# -- what the plugin wrote ---------------------------------------------------------------------------------------

def covers(form):
    """Check the parameters of a prefix guard against the proved cases."""
    if not isinstance(form, dict):
        return False
    kind, width = form.get("form"), form.get("width")
    if type(width) is not int or width not in WIDTHS:
        return False
    if kind == "same":
        return True  # the answer does not change from turn to turn, and it is asked in front
    m, span, exact = form.get("m"), form.get("span"), form.get("exact")
    if kind not in ("up", "down") or type(m) is not int or type(span) is not int or type(exact) is not bool:
        return False
    # The plugin records the predicate. Callers checking just the arithmetic can omit it.
    predicates = ("eq", "uge", "ugt", "sge", "sgt") if kind == "up" else ("eq", "ule", "ult", "sle", "slt")
    if "test" in form and form["test"] not in predicates:
        return False
    return max(m, span) < 1 << width and 1 <= m <= MAX_STEP and 0 <= span <= MAX_SPAN and (span == 0 or not exact)


def ranges_covered(x):
    """The same for the test that two ranges of addresses have no byte in common."""
    if not isinstance(x, dict):
        return False
    stride, span = x.get("stride"), x.get("span")
    return x.get("way") in ("up", "down") and type(stride) is int and type(span) is int and 0 <= stride <= MAX_STRIDE and 0 < span <= 1 << 22


def from_log(path):
    """[what is not proved], and how many tests there were."""
    bad, n = [], 0
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        r = json.loads(line)
        if not isinstance(r, dict) or any(type(r.get(k)) is not bool for k in ("applied", "vector")):
            raise ValueError(f"line {i}: expected boolean applied and vector fields")
        if r["applied"] or r["vector"]:
            if not isinstance(r.get("function"), str) or any(not isinstance(r.get(k), list) for k in ("forms", "ranges")):
                raise ValueError(f"line {i}: expected a function name and lists of forms and ranges")
            n += len(r["forms"]) + len(r["ranges"])
            bad += [f"{r['function']}: {f}" for f in r["forms"] if not covers(f)]
            bad += [f"{r['function']}: {x}" for x in r["ranges"] if not ranges_covered(x)]
    return bad, n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", default="0/1")
    p.add_argument("--only")
    p.add_argument("--log", type=Path)
    a = p.parse_args(argv)
    if a.log is not None and not a.log.is_file():
        p.error(f"--log: there is no file {a.log}")
    part = re.fullmatch(r"(\d+)/(\d+)", a.part)
    if not part or int(part[1]) >= int(part[2]):
        p.error(f"--part {a.part}: I/N with 0 <= I < N")
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE: a crash must not stall WSL
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if a.log is not None:
        try:
            bad, n = from_log(a.log)
        except (OSError, ValueError) as e:
            p.error(f"--log {a.log}: {e}")
        print(f"{n} tests in the log, {len(bad)} not proved", *bad, sep="\n  ")
        return bool(bad)
    i, of = map(int, part.groups())
    asked = [q for q in claims() + spoiled() if not a.only or a.only in q.name]
    if not asked:
        p.error(f"--only {a.only}: no claim has this in its name")  # else nothing is asked, and that looks like a proof
    todo = asked[i::of]
    if not todo:
        p.error(f"--part {a.part}: no claims in this part")
    start, bad, slow = time.monotonic(), [], (0, "")
    for q in todo:
        began = time.monotonic()
        wrong = check(q)
        slow = max(slow, (time.monotonic() - began, q.name))
        if wrong:
            bad.append(wrong)
            print("FAIL", wrong, flush=True)
    print(json.dumps({"part": a.part, "claims": sum(q.holds for q in todo), "spoiled": sum(not q.holds for q in todo), "failed": len(bad), "seconds": round(time.monotonic() - start, 1), "slowest": [round(slow[0], 2), slow[1]]}), flush=True)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
