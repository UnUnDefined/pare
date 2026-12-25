#!/usr/bin/env python3
"""Compare programs on the clock, over random orders of their functions, and stop when the answer is precise enough.

    from pare_thinlto import adaptive_layout as al
    r = al.compare({"native": linker_a, "pare": linker_b}, run, target=0.008)

`linker_x(seed)` returns the program of that arm with its functions in the order that belongs to `seed`. `run(program, round)` runs
it once and returns nanoseconds. `compare` returns for every arm the mean ratio against the first arm, with a 95% interval over the orders.

Why orders and not rounds. The same code runs up to 21% faster or slower depending on where the linker puts it, and that repeats from run to
run. Running one build a thousand times measures its luck very precisely. So the unit is the order: every order gives one number per arm, and
the interval is over these numbers.

When it stops. After every `step` orders the half-width of the interval is compared with `target`. It stops when all arms are below, or at
`most` orders, and then says so (`converged: False`). Looking again and again makes an interval a little too optimistic, because it
stops more easily when the spread happens to look small. Three things keep that in check: at least `least` orders, a t-interval, and
a target that has to be met at two looks in a row. The test suite checks the coverage by simulation.

What one order says. On this machine about a third of all runs take 1.4 to 1.7 times as long as the others, with nothing in between: a virtual
processor of WSL is not tied to a core, and the slow runs look like an E-core or a shared P-core. A median falls into either group by luck.
So an order is described by the time that a fifth of its runs stay below (`low`), which lies in the fast group. This was chosen with 32 copies of one
program, which should all be equal: medians of 11 runs spread by 7.0%, this by 1.7%.

How many rounds per order. Kalibera and Jones (2013): sqrt(cost of an order / cost of a run * spread within / spread between). The first
`least` orders are run with `rounds` rounds, which is also the most, and the rest with what the formula says, unless `most` orders of that would not be
enough for the target.
"""
import fcntl
import hashlib
import math
import os
import random
import statistics
import subprocess
import time
from pathlib import Path

# two-sided 95% points of Student's t, by degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def t95(df):
    """Rounded to the next smaller number of degrees in the table, so never too small."""
    return T95[max(k for k in T95 if k <= max(1, df))]


def interval(values):
    """(mean, half-width of its 95% interval)"""
    n = len(values)
    if not n:
        raise ValueError("no values, so no mean")
    if n < 2:
        return values[0], math.inf
    return statistics.fmean(values), t95(n - 1) * statistics.stdev(values) / math.sqrt(n)


def low(times):
    """The time that a fifth of the runs stay below."""
    return sorted(times)[len(times) // 5]


def orders_needed(spread, target):
    """How many orders bring the 95% interval of a mean to +-target, if one order has this standard deviation? Both relative."""
    return max(2, math.ceil((1.96 * spread / target) ** 2))


def best_rounds(within, between, order_seconds, run_seconds, most):
    """`within` and `between` are standard deviations: of one run inside an order, and of the orders."""
    if between <= 0:
        return most
    return min(most, max(5, math.ceil(math.sqrt(max(order_seconds, 1e-9) / max(run_seconds, 1e-9)) * within / between)))


def compare(linkers, run, target=0.008, least=8, most=64, step=4, rounds=15, seeds=None, log=None, against=None):
    """`linkers`: {arm: function of a seed}. Every arm is compared with the first, or with what `against` says: {arm: its base}."""
    arms = list(linkers)
    if len(arms) < 2:
        raise ValueError("two arms at least")
    if rounds < 2 or least < 2 or step < 1:
        raise ValueError(f"at least two rounds, two orders and a step of one, not rounds={rounds}, least={least}, step={step}")  # one alone has no spread
    seeds, against = range(1, most + 1) if seeds is None else list(seeds), against or {a: arms[0] for a in arms[1:]}
    if not seeds:
        raise ValueError(f"no orders, most={most}")
    if unknown := sorted({*against, *against.values()} - set(arms)):
        raise ValueError(f"no arms with these names: {unknown}")
    ratios, times, halves = {a: [] for a in against}, {a: [] for a in arms}, []
    link_cost, run_cost, runs, now, met = [], [], 0, rounds, 0
    for n, seed in enumerate(seeds, 1):
        start = time.monotonic()
        programs = {a: linkers[a](seed) for a in arms}
        link_cost.append(time.monotonic() - start)
        got = {a: [] for a in arms}
        start = time.monotonic()
        for i in range(now):
            for a in arms if i % 2 else reversed(arms):
                got[a].append(run(programs[a], (seed, i)))
        runs += now * len(arms)
        run_cost.append((time.monotonic() - start) / now)
        for a in arms:
            times[a].append(low(got[a]))
        for a, base in against.items():
            ratios[a].append(low(got[a]) / low(got[base]))
            halves.append(low(got[a][::2]) / low(got[base][::2]) - low(got[a][1::2]) / low(got[base][1::2]))
        if n < least or (n - least) % step:
            continue
        widths = {a: interval(ratios[a])[1] for a in against}
        if log:
            log(f"  {n} orders, {now} rounds: " + ", ".join(f"{a} {statistics.fmean(ratios[a]):.4f} +-{w:.4f}" for a, w in widths.items()))
        met = met + 1 if max(widths.values()) <= target else 0
        if met == 2:
            break
        if n == least:
            between = max(statistics.stdev(v) for v in ratios.values())
            noise = math.sqrt(statistics.fmean(x * x for x in halves)) / 2  # of one order: its halves differ by twice as much
            own = math.sqrt(max(0.0, between**2 - noise**2))  # the spread of what was measured has the noise in it
            fewer = best_rounds(noise * math.sqrt(now), own, statistics.fmean(link_cost), statistics.fmean(run_cost), rounds)
            # That is the cheapest way if there is no end of orders. There is one, so fewer rounds are fine only if the target can still be met.
            if 1.96 * math.sqrt((own**2 + noise**2 * now / fewer) / most) <= target:
                now = fewer
    return {"orders": n, "runs": runs, "converged": met == 2, "target": target, "rounds_later": now, "ns": {a: statistics.fmean(t) for a, t in times.items()},
            "ratio": {a: dict(zip(("mean", "half_width"), interval(v))) | {"spread": statistics.stdev(v) if len(v) > 1 else None} for a, v in ratios.items()}, "ratios": ratios, "times": times}


# -- running a program ---------------------------------------------------------------------------------------------------

def quietest(seconds=2.0):
    """The processor that is used least right now, together with its neighbour on the same core. Everybody who times something likes to take processor 0."""
    def busy():
        rows = [x.split() for x in Path("/proc/stat").read_text().splitlines() if x.startswith("cpu") and x[3].isdigit()]
        return {int(r[0][3:]): sum(map(int, r[1:9])) - int(r[4]) - int(r[5]) for r in rows}
    before = busy()
    time.sleep(seconds)
    after, usable = busy(), os.sched_getaffinity(0)
    used = {c: after[c] - before[c] for c in after}
    return min((c for c in used if c in usable), key=lambda c: (used[c] + used.get(c ^ 1, 0), c))


class Clock:
    """Runs programs of tools/pare_bench on one processor. They print what they computed, and on stderr how many nanoseconds the first
    of REPS runs took and how many the others, in the median. Calling the clock gives the second, `both` gives both.

    A run during which something else wanted the same processor is thrown away and repeated: the kernel counts how often it had to
    take the processor away. This is decided without a look at the time, so it cannot favour an arm."""

    def __init__(self, name, data, expected=None, cpu=0, tries=40, vary=True, prefix=(), reps=1):
        self.name, self.data, self.expected, self.cpu, self.tries, self.vary, self.prefix, self.reps = name, str(data), expected, str(cpu), tries, vary, prefix, reps
        self.runs = self.repeated = self.kept_disturbed = 0

    def once(self, program, length):
        env = {"PATH": "/usr/bin:/bin", "REPS": str(self.reps), "PAD": "x" * length}
        start = time.monotonic()
        p = subprocess.Popen(["taskset", "-c", self.cpu, *self.prefix, str(program), self.name, self.data], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = p.stdout.read(), p.stderr.read()
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        p.stdout.close(), p.stderr.close()
        if p.returncode:
            raise SystemExit(f"{program} {self.name}: exit code {p.returncode} {err[-400:]}")
        said, printed = err.split(), out.split()
        if len(printed) < 2 or not said or not (said[0].isdigit() and said[-1].isdigit()):
            raise SystemExit(f"{program} {self.name}: printed {out[-200:]!r} and {err[-200:]!r}, but not a result and the time of its runs")
        result = printed[1]
        if self.expected is not None and result != self.expected:
            raise SystemExit(f"{program} {self.name}: computed {result}, expected {self.expected}")
        # one switch per 20 ms is what the kernel does for its own work
        return (int(said[0]), int(said[-1])), usage.ru_nivcsw <= 1 + int((time.monotonic() - start) * 50)

    def settle(self, program, seconds=0.02, most=200):
        """Choose REPS so that one process works for about this long. Work that is long by itself is done twice, short work five times at least."""
        self.reps = 2
        once = max(1, self(program)) / 1e9
        self.reps = max(2 if once > seconds else 5, min(most, round(seconds / once)))
        return self

    def __call__(self, program, key=0):
        return self.both(program, key)[1]

    def both(self, program, key=0):
        """`key` decides the size of the environment, which moves the stack. Arms that are compared get the same key."""
        return self.quiet(program, random.Random(repr(key)).randrange(4096) if self.vary else 0)

    def quiet(self, program, length):
        best = None
        for i in range(self.tries):
            ns, quiet = self.once(program, length)
            self.runs += 1
            if quiet:
                return ns
            self.repeated += 1
            best = ns if best is None else min(best, ns, key=lambda x: x[1])
            time.sleep(0.01 * min(i, 20))
        self.kept_disturbed += 1
        return best


class Orders:
    """Links the program of a build in the order of a seed when it is asked for, and keeps it: workloads of one program share the work.
    Paths have the same length for all arms, since the name of a program is on its stack."""

    def __init__(self, target, tag, folder, name="workloads", flags=("-Wl,--strip-debug",)):
        if len(tag) != 2 or not tag.isalnum():
            raise ValueError("a tag has two letters")
        self.target, self.tag, self.folder, self.name, self.flags = Path(target), tag, Path(folder), name, flags
        self.folder.mkdir(parents=True, exist_ok=True)
        self.renew()

    def origin(self):
        """What the programs are linked from: which build, which objects, which flags."""
        from pare_thinlto import builds
        files = [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for d in builds.links(self.target, self.name) for f in sorted(d.iterdir())]
        return hashlib.sha256(repr((str(self.target.resolve()), self.name, tuple(self.flags), files)).encode()).hexdigest()

    def renew(self):
        """Throw away what was linked under this tag from another build, or from this one before it was made again. Its times would be those of old code."""
        from pare_thinlto import builds
        now, mark = self.origin(), self.folder / f"{self.tag}.from"
        with open(self.folder / f"{self.tag}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not mark.exists() or mark.read_text() != now:
                for old in self.folder.glob(f"{self.tag}[0-9][0-9][0-9][0-9]*"):
                    if old.name[2:].isdecimal() and not old.is_dir():
                        old.unlink(missing_ok=True)
                builds.write(mark, now)

    def path(self, seed):
        return self.folder / f"{self.tag}{seed:04}"

    def __call__(self, seed):
        from pare_thinlto import builds
        out = self.path(seed)
        if not out.exists():
            part = out.with_name(f"{out.name}.{os.getpid()}")  # another process may be at the same order
            builds.relink(self.target, self.name, part, *self.flags, f"-Wl,--shuffle-sections=.text*={seed}")
            part.rename(out)
        return out
