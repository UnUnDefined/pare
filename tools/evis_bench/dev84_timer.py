"""The clock of `dev84.py --mode dev` for a quick look: it stops as soon as the answer is good enough to go on working.

`dev84.compare` runs at least 4 orders of 5 rounds for each workload, 40 processes, also if it is clear after a few that nothing changed. `compare_dev` starts with 3
rounds and takes 2 more only if the runs of a program do not agree, and looks at the result from the third order on:

    narrow     the 95% interval is not wider than +-target (1.5%)
    clear      the whole interval is more than the target away from 1
    neutral    the ratio is within 0.5% of 1, and the interval not wider than +-1.8%

Never used by `--mode final` and `--force-all`: these take every order and every round that they are told to.

What that costs. The interval over three orders is an honest one (Student's t with two degrees of freedom, 4.303), but whoever looks at three, four, five and six
orders and stops when he likes what he sees is wrong a little more often than 5% says. tools/test_evis_wg0b_dev84_speed.py measures by simulation how often.
"""
import statistics

from pare_thinlto import adaptive_layout as al

LEAST, MOST = 3, 6  # orders
FIRST, MORE = 3, 2  # rounds per order, and how many more if the runs do not agree
SPREAD = 0.04  # (slowest - fastest) / fastest of one program in one order, from which on they do not agree
NEAR, WIDE = 0.005, 0.018  # how close to 1 is neutral, and how wide the interval may be then
RULES = {"least": LEAST, "most": MOST, "first": FIRST, "more": MORE, "spread": SPREAD, "near": NEAR, "wide": WIDE}  # part of the key of a time that is kept


def verdict(ratios, target=0.015):
    """Why the clock may stop now, or None."""
    if len(ratios) < LEAST:
        return None
    mean, half = al.interval(ratios)
    if half <= target:
        return "narrow"
    if abs(mean - 1) - half > target:
        return "clear"
    if abs(mean - 1) <= NEAR and half <= WIDE:
        return "neutral"
    return None


def spread(times):
    return (max(times) - min(times)) / min(times)


def compare_dev(linkers, run, target=0.015):
    """Time of `new` against `old`, as `dev84.compare` gives it. The two programs take turns, and both always get the same number of rounds.

    `adaptive` says how many orders and rounds it took and why it stopped."""
    ratios, times, rounds, why = [], {a: [] for a in linkers}, [], None
    for seed in range(1, MOST + 1):
        programs, got = {a: link(seed) for a, link in linkers.items()}, {a: [] for a in linkers}

        def turn(i):
            for a in list(linkers)[::1 if (i + seed) % 2 else -1]:
                got[a].append(run(programs[a], (seed, i)))
        for i in range(FIRST):
            turn(i)
        if max(map(spread, got.values())) > SPREAD:
            for i in range(FIRST, FIRST + MORE):
                turn(i)
        rounds.append(len(got["old"]))
        for a in linkers:
            times[a].append(al.low(got[a]))
        ratios.append(times["new"][-1] / times["old"][-1])
        if why := verdict(ratios, target):
            break
    mean, half = al.interval(ratios)
    return {"prev_ns": statistics.fmean(times["old"]), "new_ns": statistics.fmean(times["new"]), "ratio": mean, "half_width": half, "clear": abs(mean - 1) > half, "narrow": half <= target,
            "ratios": ratios, "adaptive": {"orders": len(ratios), "rounds": rounds, "why": why or "no more orders"}}
