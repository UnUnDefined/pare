"""Two solvers at a time, and one solver for many questions.

  DualRunner   asks Bitwuzla here and Z3 in a thread, for a question that takes long enough. Both have to have ended before anything is said
  KeptZ3       a Z3 solver that is asked again and again about the terms of one Builder, for the short questions

Neither changes what counts as proved: `unsat` from both. What it costs (solvers.CLOCK) is counted in steps of the solvers and put on the clock by the thread that
asked, Bitwuzla first and Z3 only if Bitwuzla said `unsat`. So a run with threads costs and answers what one without them does.

Bitwuzla's binding holds the lock of Python while it works, that of Z3 does not. So Z3 has to be on its way before Bitwuzla starts, and gets nothing done in Python
until that one ends. The thread is a new one for each question, which takes 0.1 ms and leaves nothing behind that a fork could break. It must have a Z3 context
of its own: the garbage collector may give back terms of the other ones at any time. EVIS_SOLVER_SERIAL=1 asks one after the other.
"""
import gc
import os
import threading

import z3
from z3 import z3core as z

WORTH_IT_MS = 30  # a question with less time than that is not worth a thread


class Disagreement(RuntimeError):
    """One solver says unsat and the other sat. Never an answer, and never kept."""


def side_by_side(limit):
    """Is a question with so much time asked in both solvers at once?"""
    return limit > WORTH_IT_MS and os.environ.get("EVIS_SOLVER_SERIAL") != "1"


class DualRunner:
    """`first()` runs here. `second(started)` runs in a thread, calls `started()` right before the solver begins, and touches no Python object that anybody else
    uses. `stop()` ends the second one early: what it says then is not used."""

    def __init__(self, strict=True):
        self.strict = strict  # do both get the same question? Then sat and unsat cannot both be right

    def run(self, first, second, stop=lambda: None):
        """(what first() returned, what second() returned or None if it was not needed). Both return a tuple that starts with the answer."""
        started, got, stopped = threading.Event(), [], False

        def work():
            try:
                got.append((second(started.set), None))
            except BaseException as e:  # it belongs to whoever asked
                got.append((None, e))
            finally:
                started.set()
        thread = threading.Thread(target=work, daemon=True)
        collecting = gc.isenabled()
        gc.disable()  # nothing of Z3 is to be given back from here while the other thread is in there
        try:
            thread.start()
            started.wait()
            a = first()
            stopped = a[0] != "unsat" and not got
        except BaseException:
            stopped = True
            raise
        finally:
            while thread.is_alive():
                if stopped:
                    stop()  # again and again: Z3 does not hear one that comes before it has begun
                thread.join(0.01 if stopped else None)
            if collecting:
                gc.enable()
        b, error = got[0]
        if stopped:
            return a, None
        if error is not None:
            if a[0] == "unsat":
                raise error
            return a, None
        if self.strict and {a[0], b[0]} == {"sat", "unsat"}:
            raise Disagreement(f"Bitwuzla says {a[0]}, Z3 says {b[0]}")
        return a, b if a[0] == "unsat" else None


class KeptZ3:
    """A plain Z3 solver in which nothing is ever claimed: each fact f comes with a new name p and `p implies f`, and a question assumes the names of its facts. So what
    Z3 learned from one question is true for all, and unsat means the same as from a new solver. There is a new one after a while, since what has piled up is in the way."""
    QUESTIONS, CLAUSES = 64, 50000

    def __init__(self, owner):
        self.owner, self.c = owner, owner.ref()
        self.solver = z3.Solver(z.Z3_mk_simple_solver(self.c), owner)
        self.names, self.asked, self.clauses = {}, 0, 0

    def tired(self):
        return self.asked >= self.QUESTIONS or self.clauses > self.CLAUSES

    def assume(self, facts):
        """The names of these facts, as z3 has them for `check`."""
        out = []
        for f in facts:
            key = z.Z3_get_ast_id(self.c, f)
            if key not in self.names:
                p = z3.FreshBool("p", self.owner)
                z.Z3_solver_assert(self.c, self.solver.solver, z.Z3_mk_implies(self.c, p.as_ast(), f))
                self.names[key] = p
            out.append(self.names[key])
        self.asked += 1
        return out
