"""Do two versions of the finder take exactly the same steps? Two plain runs cannot show it: all limits are in seconds, so two runs of
the very same code already differ on a few regions.

The first run is recorded: every question to a solver, by the numbers of its terms and its time limit, with the answer and what it
cost. The second run gets its answers from the tape. It has to ask the same questions in the same order, or `Differs` is raised. In both
runs the clock stands still except that a question costs what it cost in the first run, and each look of a search at the clock costs a
millisecond, about what lies between two of them on average. So every limit falls at the same place. Each run needs a process of its
own, because some modules remember what they found.
"""
import contextlib
import hashlib
import sys
import time

from pare_contract import branches, float_laws, solvers, verify


class Differs(AssertionError):
    pass


class Clock:
    """Stands in for the `time` module."""

    def __init__(self):
        self.now = 1000.0
        self.process_time = self.monotonic = self.perf_counter = self.time = lambda: self.now


class Tape:
    def __init__(self):
        self.steps, self.at, self.replay, self.clock, self.builders = [], 0, False, None, []

    def step(self, question, ask):
        """The answer to a question, from the solver or from the tape."""
        if not self.replay:
            start = time.process_time()
            answer = ask()
            cost = round(time.process_time() - start, 4)
            self.steps.append((question, answer, cost))
        else:
            if self.at >= len(self.steps):
                raise Differs(f"a question too many: {question}")
            before, answer, cost = self.steps[self.at]
            if before != question:
                raise Differs(f"step {self.at}: {str(before)[:300]} became {str(question)[:300]}")
            self.at += 1
        self.clock.now += cost
        return answer

    def ended(self):
        """What the run left behind: all terms ever made, kinds of operations, samples and answers of each Builder."""
        out = []
        for b in self.builders:
            h = hashlib.sha256()
            for (op, w, args, val), t in b.table.items():
                h.update(repr((t.id, op, w, args, val)).encode())
            kinds = [(n, op, sorted(map(str, of))) for (op, of), n in b.kinds.items()]
            answers = [(sorted(hyps), goal, r.ok, r.stats.queries, r.stats.sampled, r.stats.rewritten, r.stats.failed) for (hyps, goal), (r, _) in b.answers.items()]
            h.update(repr((kinds, answers, b.samples.rows, b.samples.globals)).encode())
            out.append((b.count, len(b.samples.rows), h.hexdigest()))
        return out

    @contextlib.contextmanager
    def running(self, replay):
        self.replay, self.at, self.clock, self.builders = replay, 0, Clock(), []
        undo, tape = [], self

        def put(owner, name, new):
            undo.append((owner, name, getattr(owner, name)))
            setattr(owner, name, new)

        def answered(cls, name, about):
            inner = getattr(cls, name)
            put(cls, name, lambda me, *a, **k: tape.step((cls.__name__, name, *about(*a, **k)), lambda: inner(me, *a, **k)))
        for cls in (solvers.InBitwuzla, solvers.InZ3):
            answered(cls, "check", lambda facts, limit, *how: (len(facts), limit, *how))
        answered(solvers.InBitwuzla, "core", lambda facts, limit: (len(facts), limit))
        answered(solvers.InBitwuzla, "value", lambda x: ())
        for cls in float_laws.SOLVERS:
            answered(cls, "ask", lambda asserts, limit, model=False: (hashlib.sha256("".join(map(str, asserts)).encode()).hexdigest(), limit, model))
        terms, new, hurry = solvers.Session._terms, verify._new_builder, branches.Wording.hurry

        def _hurry(me):
            tape.clock.now += 0.001
            hurry(me)

        def _terms(me, kind, ts, exact):
            tape.step((kind.__name__, exact, tuple(t.id for t in ts)), lambda: None)
            return terms(me, kind, ts, exact)

        def _new_builder():
            tape.builders.append(new())
            return tape.builders[-1]
        put(branches.Wording, "hurry", _hurry)
        put(solvers.Session, "_terms", _terms)
        put(verify, "_new_builder", _new_builder)
        for key, module in list(sys.modules.items()):
            if key.startswith("pare_contract") and vars(module).get("time") is time:
                put(module, "time", self.clock)
        try:
            yield self
            if replay and self.at != len(self.steps):
                raise Differs(f"{len(self.steps) - self.at} questions were not asked")
        finally:
            for owner, name, old in reversed(undo):
                setattr(owner, name, old)
