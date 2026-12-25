#!/usr/bin/env python3
"""One scorecard over the 84 development workloads: Train (25), Val-1 (28) and Val-2 (31).

    python3 -B tools/evis_bench/dev84.py --plugin libevis.so --plan evis_plan.json          all 84 in the dev mode
    python3 -B tools/evis_bench/dev84.py --plugin ... --plan ... --profile smoke15          15 of them, for a quick look
    python3 -B tools/evis_bench/dev84.py --plugin ... --plan ... --mode final               before something is published
    python3 -B tools/evis_bench/dev84.py --only base32,adler --flags=-Copt-level=2          any other change of the build
    python3 -B tools/evis_bench/dev84.py                                                    nothing changed: how much noise is there?

Every row is `prev -> newest (xM)`. `prev` is plain rustc for this processor, `newest` the same with your plugins, plans and flags. M is prev / newest, so
more than 1 is better. A result that differs from the plain one in a single bit is reported as wrong, and the return code is 1.

    --plugin SO      an LLVM plugin, may be repeated: libevis.so or one of the libpare_*.so
    --plan FILE      its plan, as many as there are plugins that take one, in the same order. {split} and {flavour} in the path are filled in
    --flags="..."    more flags for rustc (the = is needed), --env K=V more environment for it, may be repeated
    --splits, --only, --profile, --tier    which workloads, and with several of these only those that are in all. A part of a name is enough for --only, if it fits only one
    --tier LIST      active, val, mastered, floor, regression (the last two together) or all, as corpus_tiers.json sorts the workloads. For daily work: --tier active
    --steps LIST     build,count,time,report if not given. `survey` and `plan` can be put in front: contracts and surveys from the cache, then
                     the planner of the plugin (or --planner CMD with {contracts} {survey} {plan} {workers} {split} {flavour} in it). Plans are
                     kept as well, but not those of --planner, and none with EVIS_NO_PROOF_CACHE=1 or EVIS_FRESH=1. With --only or --profile a
                     planner only sees the packages that count, unless there is a plan for the whole split already, which is as good
    --mode dev       functions at multiples of 64 bytes, 3 to 6 random orders of the functions, 3 or 5 rounds each (dev84_timer.py). Stops when the 95%
                     interval is narrower than +-1.5%, or when it is clear that the ratio is more than 1.5% away from 1, or that it is 1.
                     Only what the change can have touched is compiled and measured, see below
    --force-all      in the dev mode: build the changed program anew and measure every workload, all 6 orders with 5 rounds each. Waits for a quiet machine.
                     Says so if a quick run made another program from the same plugin and plan
    --wall-only      only the clock: the builds for Callgrind are not surveyed, planned, compiled or counted, which is about half of the work. For a change that is
                     about time. The report then has no instructions, and the results are checked by the clock alone, which runs the program with all
                     instructions of this processor. A plan of such a run is good for later runs without it
    --mode final     the alignment that users get, 24 orders, processor 0, and it waits for a quiet machine. Leaves nothing out, as with --force-all
    --workers N      compilers and Callgrinds at once (EVIS_WORKERS, else 1). Both use 6 at most, the clock always runs alone. Planners share them: only plans
                     that are missing get any, and the split that takes longest starts first. If all splits fit side by side it gets more workers than the shortest:
                     3, 2 and 1 of six. Else each planner has two or more. The two builds of a split are planned one after the other: what was found out about a loop
                     in the first one is not asked again in the second. When a split is done, its workers go to the next planner that starts, so the last one has them all
    --lto off|thin|fat    link-time optimization for both programs, `prev` and `newest` (off). With `fat` the whole split becomes one module, so a loop sees functions of
                     other crates, and the plugin works in the link. A planner cannot be shown a part of that: with the step `plan`, --only, --profile and --tier
                     need --all-crates, or the run ends before anything is compiled. Everything that is built or found out this way has keys of its own
    --allow-zero-lowered    return 0 although the plugin refused a plan, or carried out nothing of it. Without this the report begins with an error, and
                     the return code is 3. A plan for another build of libevis.so ends the run before anything is compiled, with or without it
    --all-crates     with --only or --profile the plugins only see the packages that the chosen workloads can run. This gives them all packages
    --fresh          use nothing from the cache and leave nothing in it

What the dev mode leaves out. If only the plan is new, the packages it says something else about are compiled, and those that use them. Then every workload has a digest
of all the code it can reach (dev84_select.py). If that is the digest of the plain program, the workload is not measured and counts as x1 (`unchanged_by_sha`). If it is
one that was measured before, that result is shown again (`cached_by_sha`), also if it was a poor one: --force-all measures again and replaces it. All
others are `measured`. Without any change of the build nothing is left out, since that run is there to see the noise.

What does not change between two runs is in ~/.cache/evis-dev84-cache, see dev84_cache.py. Instructions are counted in builds without the three
instruction sets that Valgrind cannot decode, times are taken with all that this processor has. A workload that repeats its work REPS times in one process
gives the median of all but the first (two workloads cannot repeat and give their only run), a process that was interrupted is run again, and an order counts with the time that a fifth of its runs stay below.
"""
import argparse
import contextlib
import functools
import json
import math
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from evis_bench import dev84_cache as dc, dev84_select as ds, dev84_timer  # noqa: E402
from pare_thinlto import adaptive_layout as al  # noqa: E402
from pare_thinlto import builds  # noqa: E402

OUT = ROOT / "target/evis-dev84"
STEPS = ("survey", "plan", "build", "count", "time", "report")
SMOKE15 = {
    "checksums": ("adler2", "crc_sliced"), "codecs": ("base32", "lzfse_decompress"), "pixels": ("qoi_decode", "jpeg_decoder"), "parsers": ("csv_core", "tinyjson"),
    "hashes": ("seahash", "xxh64", "metro_blocks"), "float and DSP": ("fft_spectrum", "glam"), "controls": ("semver", "diff_words"),
}
MOST_COMPILERS = 6  # whatever --workers says. The gate for the processors of this machine gives nobody more
SECONDS = {"val": 58, "train": 25, "val2": 22}  # what one compiler needs for each split. Only says who starts first
PLANNING = {"val2": 630, "train": 465, "val": 465}  # what a planner needs without a plan in the cache (post-Wave-H walker). Also only for the order
CLOCK = {  # rounds per order, orders at least and at most, seconds of work per process
    "dev": {"flavour": "wall64", "least": 4, "most": 6, "rounds": 5, "target": 0.015, "seconds": 0.01},
    "final": {"flavour": "wall", "least": 24, "most": 24, "rounds": 7, "target": 0.0, "seconds": 0.02},
}
OTHER_CODE = {"ahash"}  # computes something else than the manifest says if the processor has AES: the crate has other code for that
ONE_RUN = {"bio_seq", "libflate_decompress"}  # these add to what is in their output already, so a second run in the same process has another result
PLANNERS = {
    "libevis": "{python} -B -c {watched} {contracts} {survey} {plan} --workers {workers}",  # tools/evis_opt/plan.py
    "libpare_x86_lower": "{python} -B tools/pare_opt_x86/planner.py {contracts} {survey} {plan} --workers {workers}",
    "libpare_x86_ext": "{python} -B tools/pare_opt_x86_ext/planner.py {contracts} {survey} {plan} --workers {workers}",
    "libpare_x86_parsers": "{python} -B tools/pare_opt_parsers/plan.py {contracts} {survey} -o {plan}",
    "libpare_x86_pixel": "{python} -B tools/pare_opt_pixel/planner.py {survey} {plan}",
    "libpare_hints": "{python} -B tools/pare_opt_hints/planner.py {contracts} {survey} {plan} --workers {workers}",
}


TIERS = ("active_train", "holdout_val", "mastered", "floor_locked")
ALIASES = {"active": TIERS[:1], "val": TIERS[1:2], "floor": TIERS[3:], "regression": TIERS[2:], "all": TIERS, **{t: (t,) for t in TIERS}}
TRIMMED = {"crc_frames", "crc_sliced"}  # so much faster that the mean of Val-2 says little about the others. `trimmed_val2` is without them


@functools.lru_cache(None)
def tiers():
    """{workload: its row in corpus_tiers.json}. The file has to name every workload once, with its split, and no others."""
    path = Path(__file__).with_name("corpus_tiers.json")
    rows, known = json.loads(path.read_text(encoding="utf-8"))["workloads"], dc.catalog()
    bad = sorted(rows.keys() ^ known.keys()) + [n for n, r in rows.items() if n in known and (r["split"] != known[n].split or r["tier"] not in TIERS)]
    if bad:
        raise SystemExit(f"{path}: wrong or missing: {', '.join(bad)}")
    return rows


def choose(splits, only=(), profile=None, tier=()):
    """[Workload], in the order of the catalog. `tier`: words from ALIASES, nothing means all."""
    known = dc.catalog()
    bad = [s for s in splits if s not in dc.SPLITS]
    if bad:
        raise SystemExit(f"--splits: {', '.join(bad)}? There are {', '.join(dc.SPLITS)}")
    names = {n for g in SMOKE15.values() for n in g} if profile == "smoke15" else set(known)
    if only:
        picked = set()
        for word in only:
            hits = [word] if word in known else [n for n in known if n.startswith(word)] or [n for n in known if word in n]
            if len(hits) != 1:
                raise SystemExit(f"--only {word}: " + (f"fits {', '.join(hits)}" if hits else "there is no such workload"))
            picked.add(hits[0])
        names &= picked
    if tier:
        if bad := [t for t in tier if t not in ALIASES]:
            raise SystemExit(f"--tier: {', '.join(bad)}? There are {', '.join(ALIASES)}")
        wanted = {t for word in tier for t in ALIASES[word]}
        names &= {n for n, r in tiers().items() if r["tier"] in wanted}
    out = [w for n, w in known.items() if n in names and w.split in splits]
    if not out:
        raise SystemExit("no workload is in all of what was asked for")
    return out


def shares(jobs, workers, weights=None):
    """Workers for each planner of those that start side by side, if `jobs` plans are missing. Two for each if possible, and never more than `workers` in all.
    `weights`: how long each of the jobs takes, in their order. Every worker beyond the two goes to the one that has the most work per worker.

    If that leaves all with the same number, the weights have had no say, and the longest job gets one worker of the shortest: 3, 2, 1 and not 2, 2, 2. What the
    shortest lacks it gets back from those that end before it (`Crew`). Not if there are only two for each of two, nor if more jobs wait for their turn:
    those would come into a place with a single worker."""
    side = min(jobs, max(1, workers // 2))
    out = [min(2, workers)] * side
    for _ in range(workers - sum(out)):
        out[max(range(side), key=lambda i: (weights[i] if weights else 1) / out[i])] += 1
    if weights and side == jobs and workers > 4 and len(set(out)) == 1 and len(set(weights)) > 1:
        out[max(range(side), key=lambda i: weights[i])] += 1
        out[min(reversed(range(side)), key=lambda i: weights[i])] -= 1
    return out


class Crew:
    """The workers of a run, for chains of planners that end at different times. Together they never have more than `workers`.

    A planner that runs cannot be given more. So what one gives back goes to the next that starts, in whatever chain: it gets all that is free, except for the
    `base` of those chains that have not started yet and could do so now. Nobody has to wait between two planners of a chain, since it gives back and takes in one step."""

    def __init__(self, workers, weights):
        first = shares(len(weights), workers, weights)
        self.side, self.free = len(first), workers  # chains that may run at once, and workers that nobody has
        self.base = first + [min(2, workers)] * (len(weights) - len(first))
        self.queued = list(range(len(weights)))
        self.turn = threading.Condition()

    def take(self, chain, held=0):
        """Workers for the next planner of this chain. `held`: those of its last one, which has ended."""
        with self.turn:
            self.free += held
            self.turn.notify_all()
            self.turn.wait_for(lambda: self.free >= self.base[chain])
            if chain in self.queued:
                self.queued.remove(chain)
            spare = self.free - self.base[chain]
            for other in self.queued:
                if spare < self.base[other]:
                    break
                spare -= self.base[other]
            self.free -= self.base[chain] + spare
            return self.base[chain] + spare

    def give(self, held):
        """A chain is done, or has failed."""
        with self.turn:
            self.free += held
            self.turn.notify_all()


def stop(ratios, least, target):
    """Is the answer clear? Narrow enough, or away from 1 by more than the target. Looking after every order makes the interval a little optimistic."""
    if len(ratios) < least or not target:
        return False
    mean, half = al.interval(ratios)
    return half <= target or abs(mean - 1) - half > target


def compare(linkers, run, least, most, rounds, target, **_):
    """Time of `new` against `old`. Every order gives one ratio. `linkers`: {arm: function of a seed}, `run(program, key)`: nanoseconds."""
    ratios, times = [], {a: [] for a in linkers}
    for seed in range(1, most + 1):
        programs, got = {a: link(seed) for a, link in linkers.items()}, {a: [] for a in linkers}
        for i in range(rounds):
            for a in list(linkers)[::1 if (i + seed) % 2 else -1]:
                got[a].append(run(programs[a], (seed, i)))
        for a in linkers:
            times[a].append(al.low(got[a]))
        ratios.append(times["new"][-1] / times["old"][-1])
        if stop(ratios, least, target):
            break
    mean, half = al.interval(ratios)
    return {"prev_ns": statistics.fmean(times["old"]), "new_ns": statistics.fmean(times["new"]), "ratio": mean, "half_width": half, "orders": len(ratios), "rounds": rounds,
            "clear": abs(mean - 1) > half, "narrow": half <= (target or 0.01), "ratios": ratios}


class Run:
    lto, counting = "off", "count"  # `counting`: the flavour of the builds for Callgrind

    def __init__(self, cache, a, chosen):
        self.cache, self.a, self.chosen = cache, a, chosen
        self.splits = [s for s in dc.SPLITS if any(w.split == s for w in chosen)]
        self.clock = CLOCK[a.mode]
        if a.lto != "off":
            self.lto, self.counting = a.lto, f"count_{a.lto}"
            self.clock = {**self.clock, "flavour": f"{self.clock['flavour']}_{a.lto}"}
            self.whole_splits()
        self.flavours = [f for f, step in ((self.counting, "count"), (self.clock["flavour"], "time")) if (step in a.steps or a.build_all) and not (a.wall_only and step == "count")]
        self.phases, self.rows, self.wrong = {}, {w.name: {"split": w.split, "tier": tiers().get(w.name, {}).get("tier"), "crate": w.crate} for w in chosen}, []
        self.errors = []  # why the numbers may say nothing about the plugin
        self.entries, self.plugins, self.links, self.notes = {}, [cache.keep(p) for p in a.plugin], [], []
        self.force = a.force_all or a.mode == "final"  # nothing is left out, and nothing that is known is used
        if self.force:
            self.clock = {**self.clock, "least": self.clock["most"], "target": 0.0}
        self.packages, self.digests, self.parts = {}, {}, {}
        plans, self.plans = list(a.plan), []
        for p in self.plugins:  # one plan for each plugin that takes one
            self.plans.append(plans.pop(0) if plans and dc.stem(p) in dc.PLUGINS else None)
        if plans:
            raise SystemExit(f"--plan {plans[0]}: there is no plugin for it")

    def whole_splits(self):
        """Ends the run if a planner would have to be shown a part of a program that has no parts."""
        part = [s for s in self.splits if sum(w.split == s for w in self.chosen) < dc.SPLITS[s]]
        if part and "plan" in self.a.steps and not self.a.all_crates and not self.a.planner:
            raise SystemExit(f"--lto {self.lto}: nothing was compiled. A plan for a few workloads of {', '.join(part)} (--only, --profile, --tier) needs to know which package a module belongs to, and "
                             f"{'the link makes one module of the whole split' if self.lto == 'fat' else 'all modules are compiled in the link, under other names'}. "
                             "Use --all-crates to plan the whole split and measure only these workloads, or leave out the step `plan` and give a plan with --plan")

    def phase(self, name, work):
        start, before = time.monotonic(), len(self.cache.log)
        print(f"{name} ...", flush=True)
        work()
        made = [x for x in self.cache.log[before:] if x[1] == "made"]
        self.phases[name] = {"seconds": round(time.monotonic() - start, 2), "made": len(made), "reused": len({x[0] for x in self.cache.log[before:]}) - len(made)}
        print(f"{name}: {self.phases[name]['seconds']} s, {len(made)} made", flush=True)

    def arm(self, split):
        """What is asked for, limited to the packages that count if only some workloads were chosen."""
        names = [w.name for w in self.chosen if w.split == split]
        part = len(names) < dc.SPLITS[split] and not self.a.all_crates and self.lto == "off"  # else the program is compiled as a whole
        return dc.Arm(tuple(map(str, self.plugins)), tuple(self.plans), tuple(tuple(x.split("=", 1)) for x in self.a.env), tuple(shlex.split(self.a.flags)), dc.closure(split, names, self.cache.dependencies(split)) if part else None)

    def each(self, work, jobs, most=99):
        """Run `work(job, compilers)` for all jobs, with the workers that there are."""
        n = max(1, min(self.a.workers, len(jobs), most))
        with ThreadPoolExecutor(n) as pool:
            return list(pool.map(lambda j: work(j, max(1, self.a.workers // n)), jobs))

    def extractor(self):
        """The plugin that writes the contracts: the one for everything, or that of layer 1."""
        for p in self.plugins:
            if dc.stem(p) in ("libevis", "libpare_contract"):
                return p
        r = subprocess.run(["bash", ROOT / "llvm-plugin/build.sh"], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr[-4000:])
        return self.cache.keep(r.stdout.strip())

    def preflight(self, plans=False):
        """Does every libevis.so go with the digests that its plans are made for, and with the plans that are there? A tenth of a second, instead of a scorecard
        of plain code after ten minutes."""
        from evis_cli import driver
        for i, p in enumerate(self.plugins):
            if dc.stem(p) == "libevis":
                arm = dc.Arm((), tuple(self.plans))
                files = [arm.plan(i, s, flavour) for s in self.splits for flavour in self.flavours] if plans else []
                try:
                    for f in {f: None for f in files if f} or [None]:
                        driver.verify_plugin_digests(p, f, origin=self.a.plugin[i])
                except driver.Failed as e:
                    raise SystemExit(f"nothing was compiled: {e}") from e

    # -- the steps

    def survey(self):
        extractor, jobs = self.extractor(), [(s, f) for f in self.flavours for s in self.splits]
        rows = self.each(lambda j, n: (j, self.cache.contracts(*j, extractor, n), {p: self.cache.lowered(*j, p, n) for p in self.plugins if dc.stem(p) in dc.PLUGINS}), jobs)
        self.surveys = {j: (contracts, lowered) for j, contracts, lowered in rows}
        for (split, flavour), (contracts, _) in self.surveys.items():
            print(f"  {split} {flavour}: contracts in {contracts}")

    def plan(self):
        if not hasattr(self, "surveys"):
            self.survey()
        from evis_cache import config
        (OUT / "plans").mkdir(parents=True, exist_ok=True)
        jobs, kept = [], config.enabled() and "1" not in (os.environ.get("EVIS_FRESH"), os.environ.get("EVIS_FRESH_PROOFS")) and not self.a.planner
        if not self.a.planner:  # that one gets everything, as its command says
            self.parts = {s: only for s in self.splits if (only := self.arm(s).only)}
        # A plan for a part must not lie where one for the whole split is looked for, nor where another part has its own.
        part = f".only-{dc.digest({s: sorted(x) for s, x in self.parts.items()})[:12]}" if self.parts else ""
        for i, p in enumerate(self.plugins):
            command = self.a.planner or PLANNERS.get(dc.stem(p))
            if dc.stem(p) not in dc.PLUGINS:
                continue
            if not command:
                raise SystemExit(f"{p.name}: no planner is known for it, use --planner or --plan")
            self.plans[i] = str(OUT / "plans" / f"{{split}}-{{flavour}}-{dc.stem(p)}{part}.json")
            jobs += [(i, command, split, flavour, contracts, lowered[p]) for (split, flavour), (contracts, lowered) in self.surveys.items()]
        # Two flavours with the same contracts and the same survey need one plan, and only one of them asks for it.
        keys = self.each(lambda j, _: dc.plan_key(j[1], j[4], j[5], self.plugins[j[0]], self.a.plugin[j[0]]) if kept else None, jobs)
        groups = {}
        for job, key in zip(jobs, keys):
            groups.setdefault(key or job[:4], []).append(job)
        # What is known costs nothing, so it gets no workers. A plan for the whole split is also right for a part of it.
        known, missing = [], []
        for key, some in groups.items():
            only = self.parts.get(some[0][2])
            if kept and only and self.cache.has_plan(key):
                only = None
            elif kept and only:
                key = dc.part_key(key, only)
            (known if kept and self.cache.has_plan(key, only) else missing).append((key, some, only))
        said = {}
        for g in known:
            said.update(self.one_plan(*g, 1, kept))
        if missing:
            # The two flavours of a split have the same loops, and the planner of libevis.so keeps what it found out about each. Side by side both would ask
            # everything, so one waits for the other: first the one that is timed, which has all instructions of this processor.
            chains = {}
            for g in missing:
                i, _, split, flavour, *_ = g[1][0]
                chains.setdefault((i, split) if kept and dc.stem(self.plugins[i]) == "libevis" else (i, split, flavour), []).append(g)
            chains = ds.longest_first([sorted(c, key=lambda g: g[1][0][3] == self.counting) for c in chains.values()], lambda c: PLANNING[c[0][1][0][2]])
            crew = Crew(self.a.workers, [PLANNING[c[0][1][0][2]] for c in chains])

            def one(i):
                n, out = 0, {}
                try:
                    with tempfile.TemporaryDirectory(prefix="chain-", dir=OUT / "plans") as both:  # see _context.py: _unfinished
                        for g in chains[i]:
                            n = crew.take(i, n)
                            out.update(self.one_plan(*g, n, kept, both if len(chains[i]) > 1 else None))
                    return out
                finally:
                    crew.give(n)
            with ThreadPoolExecutor(crew.side) as pool:
                for rows in pool.map(one, range(len(chains))):
                    said.update(rows)
        self.notes += [f"plan {j[2]} {j[3]} {dc.stem(self.plugins[j[0]])}: {said[j[:4]]}" for j in jobs]

    def one_plan(self, key, jobs, only, workers, kept, chain=None):
        """The plan that all of `jobs` need, put where each of them looks for it. {job: what the planner said, and whether this time}
        `only`: the packages that it is about, None for the whole split. `chain`: a folder for what only the other build of this run may use."""
        i, command, split, flavour, contracts, survey = jobs[0]
        name, asked = dc.stem(self.plugins[i]), []

        def make(folder):
            with tempfile.TemporaryDirectory(prefix="part-", dir=OUT / "plans") as d:
                ask(folder, *(dc.part_of_survey(contracts, survey, self.cache.modules(split, flavour), only, d) if only else (contracts, survey)))

        def ask(folder, contracts, survey):
            values = {"python": sys.executable, "watched": dc.WATCHED, "contracts": contracts, "survey": survey, "plan": folder / "plan.json", "workers": workers, "split": split, "flavour": flavour}
            env = {**os.environ, **dict.fromkeys(("EVIS_WORKERS", "PARE_WORKERS", "PARE_JOBS"), str(workers))}  # the gate has put the number for all planners there
            env.pop("EVIS_DEV84_CHAIN", None)
            if chain:
                env["EVIS_DEV84_CHAIN"] = chain
            if name == "libevis":
                env["EVIS_PLUGIN"] = str(Path(self.a.plugin[i]).resolve())  # its digests lie next to the original
            r = subprocess.run([w.format(**values) for w in shlex.split(command)], cwd=ROOT, capture_output=True, text=True, env=env)
            if r.returncode:
                raise SystemExit(f"planner for {split} {flavour}: exit code {r.returncode}\n{(r.stdout + r.stderr)[-3000:]}")
            (folder / "summary.txt").write_text(r.stdout)
            asked.append(jobs[0])
        with contextlib.ExitStack() as stack:
            if kept:
                entry = self.cache.planned(key, make, only)
            else:
                entry = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=OUT / "plans")))
                make(entry)
            first, out = ((entry / "summary.txt").read_text().strip().splitlines() or ["nothing said"])[0], {}
            if (entry / "plan.json.late").exists():
                first += ". A planner ran out of time, EVIS_FRESH=1 asks it again"
            if only:
                first += f", for {len(only)} packages"
            for j in jobs:
                for f in ("plan.json", "plan.proofs.json"):
                    if (entry / f).exists():
                        part = Path(self.plans[i].replace("{split}", j[2]).replace("{flavour}", j[3])).with_suffix(f[4:])
                        shutil.copyfile(entry / f, f"{part}.{os.getpid()}")
                        os.replace(f"{part}.{os.getpid()}", part)  # somebody may be reading the old one
                out[j[:4]] = first + ("" if j in asked else " (known)")
        return out

    def build(self):
        jobs = ds.longest_first([(s, f) for f in self.flavours for s in self.splits], lambda j: SECONDS[j[0]])
        most = min(self.a.workers, MOST_COMPILERS)
        self.preflight(plans=True)

        def one(job):
            s, f = job
            return job, self.cache.plain(s, f, most, pool), self.cache.arm(s, f, self.arm(s), most, pool, self.force)
        with ds.Tokens(most) as pool, ThreadPoolExecutor(min(most, len(jobs))) as threads:
            rows = sorted(threads.map(one, jobs), key=lambda r: (self.flavours.index(r[0][1]), self.splits.index(r[0][0])))
        made = {self.cache.root / x[0] for x in self.cache.log if x[1] == "made"}
        for job, plain, arm in rows:
            self.entries[job] = {"old": plain, "new": arm}
            if arm != plain and arm in made:
                about = self.cache.about(arm)
                self.packages[job] = about["rebuilt"]
                if about.get("differs"):
                    self.wrong.append(f"{job[0]} {job[1]}: the program that an earlier run made for the same plugin and plan is another one (build)")
                print(f"  {job[0]} {job[1]}: {len(about['rebuilt'])} packages compiled, from {'an earlier arm' if about['seed'] != 'plain' else 'the plain program'}, {about['build_seconds']} s")
            for log, said in self.cache.said_by_plugins(arm).items():
                self.notes.append(f"{job[0]} {job[1]} {log.replace('log', 'plugin ')}: " + (", ".join(f"{n} x {k}" for k, n in list(said.items())[:8]) or "nothing done"))
            if arm != plain and any(dc.stem(p) == "libevis" for p in self.plugins):
                self.errors += self.cache.carried_out(*job, self.arm(job[0]), arm)
        for x in self.errors:
            print(f"ERROR: {x}", file=sys.stderr, flush=True)
        self.notes += [f"ERROR: {x}" for x in self.errors]

    def rebuilt(self):
        """Workloads with a package that was compiled in this run, besides the program itself, which always is. With link-time optimization its link compiles all."""
        out = set()
        for (split, _), packages in self.packages.items():
            needs = self.cache.dependencies(split)
            out |= {w.name for w in self.chosen if w.split == split and (self.lto != "off" or set(packages) - {"workloads"} & dc.closure(split, [w.name], needs))}
        return out

    def changed(self, w, flavour):
        """Was there anything to build besides the plain program?"""
        e = self.entries[w.split, flavour]
        return e["old"] != e["new"]

    def code(self, w, flavour, force=None):
        """(digest of the plain code of a workload, of the new code). None: not known, or not to be used, as with --force-all.
        `force` False: for writing down what was measured, which is right in any case."""
        e = self.entries[w.split, flavour]
        if (self.force if force is None else force) or not self.changed(w, flavour) or not all((Path(x) / "relink").is_dir() for x in e.values()):
            return None, None
        if (w.split, flavour) not in self.digests:
            names, both = [x.name for x in self.chosen if x.split == w.split], []
            for side in ("old", "new"):
                got, why = self.cache.codes(w.split, flavour, e[side], names)
                both.append(got)
                self.notes += [f"{n}: measured, since its code has no digest: {x}" for n, x in why.items()]
            self.digests[w.split, flavour] = both
        old, new = self.digests[w.split, flavour]
        return old[w.name], new[w.name]

    def same(self, split, flavour):
        """Is the program with the plugins the same as without, byte by byte?"""
        e = self.entries[split, flavour]
        return e["old"] != e["new"] and self.cache.about(e["old"])["sha256"] == self.cache.about(e["new"])["sha256"]

    def count(self):
        long = self.cache.durations()
        jobs, rows = [], {}
        for w in self.chosen:
            old, new = self.code(w, self.counting)
            row = self.cache.recall("counts", w.name, new) if new and new != old else None
            self.rows[w.name]["count_by"] = "unchanged_by_sha" if new and new == old else "cached_by_sha" if row else "measured"
            if row:
                rows[w.name, "new"] = row, True
            jobs += [(w, "old")] + [(w, "new")] * (self.rows[w.name]["count_by"] == "measured")
        jobs.sort(key=lambda j: -long.get(j[0].name, 1e9))  # the longest first, and first of all what nobody has timed yet
        fresh = {"fresh": True} if self.force else {}
        got = self.each(lambda j, _: self.cache.counted(j[0].split, self.entries[j[0].split, self.counting][j[1]], j[0].name, **fresh), jobs, 6)
        rows |= {(w.name, side): x for (w, side), x in zip(jobs, got)}
        for w in self.chosen:
            if self.rows[w.name]["count_by"] == "measured":
                if new := self.code(w, self.counting, force=False)[1]:
                    self.cache.remember("counts", rows[w.name, "new"][0], w.name, new)
                if rows[w.name, "new"][1] and self.changed(w, self.counting):  # the whole program was counted before
                    self.rows[w.name]["count_by"] = "cached_by_sha"
            rows.setdefault((w.name, "new"), (rows[w.name, "old"][0], True))
        for (name, side), (row, known) in rows.items():
            self.rows[name][side] = row
            self.phases.setdefault("callgrind", {"counted": 0, "reused": 0, "cpu_seconds": 0.0})["reused" if known else "counted"] += 1
            self.phases["callgrind"]["cpu_seconds"] = round(self.phases["callgrind"]["cpu_seconds"] + (0 if known else row["seconds"]), 1)
        for w in self.chosen:
            r = self.rows[w.name]
            old, new = r.pop("old"), r.pop("new")
            moved = {f: [old["functions"].get(f, 0), new["functions"].get(f, 0)] for f in old["functions"] | new["functions"] if old["functions"].get(f, 0) != new["functions"].get(f, 0)}
            r.update(result=old["result"], stdout_sha256=old["stdout_sha256"], prev_ir=old["ir"], new_ir=new["ir"], same_result=old["stdout_sha256"] == new["stdout_sha256"],
                     recorded_result=old["result"] == w.result, functions=dict(sorted(moved.items(), key=lambda kv: -abs(kv[1][1] - kv[1][0]))[:8]))
            if not r["same_result"]:
                self.wrong.append(f"{w.name}: computes {new['result']} and not {old['result']} (count)")
            if not r["recorded_result"] and w.name not in OTHER_CODE:
                self.wrong.append(f"{w.name}: plain code computes {old['result']}, the manifest says {w.result}")

    def linker(self, split, side, folder):
        entry = self.entries[split, self.clock["flavour"]][side]

        def link(seed):
            program, seconds = self.cache.relink(entry, seed, self.a.workers)
            if seconds > 0.02:
                self.links.append(seconds)
            place = folder / f"{side}-{split}-{seed:05}"  # as long for one arm as for the other: the name of a program is on its stack
            if not place.exists():
                os.link(program, place)
            return place
        return link

    def known_time(self, w):
        """What needs no clock: (the row, why)."""
        flavour = self.clock["flavour"]
        if self.force:
            return None, "measured"
        if self.same(w.split, flavour):
            return {"same_program": True, "ratio": 1.0, "half_width": 0.0}, "unchanged_by_sha"
        old, new = self.code(w, flavour)
        if new and new == old:
            return {"same_code": True, "code_sha256": new, "ratio": 1.0, "half_width": 0.0}, "unchanged_by_sha"
        if new and old and (row := self.cache.recall("times", *self.time_key(w, old, new))):
            return {**row, "cached": True}, "cached_by_sha"
        return None, "measured"

    def time_key(self, w, old, new):
        return w.name, old, new, dc.processor(), CLOCK["dev"], dev84_timer.RULES

    def time(self):
        c, folder = self.clock, self.cache.root / f"run/{os.getpid()}"
        todo = []
        for w in self.chosen:
            row, by = self.known_time(w)
            self.rows[w.name]["time_by"] = by
            if row:
                self.rows[w.name]["time"] = row
            else:
                todo.append(w)
        if not todo:
            return
        cpu = self.a.cpu if self.a.cpu is not None else 0 if self.a.mode == "final" else al.quietest(2.0 if self.force else 0.5)
        self.machine = {"cpu": cpu, "pace": builds.calm(patience=600 if self.force else 0), "load": os.getloadavg()[0]}
        folder.mkdir(parents=True, exist_ok=True)
        clocks = []
        try:
            for i, w in enumerate(todo, 1):
                row = self.rows[w.name]
                linkers = {side: self.linker(w.split, side, folder) for side in ("old", "new")}
                clock = al.Clock(w.name, self.cache.sources(w.split) / "src", cpu=cpu, tries=8)
                clocks.append(clock)
                try:
                    if w.name not in OTHER_CODE:
                        clock.expected = w.result
                    elif "result" in row:
                        clock.expected = row["result"]
                    else:  # nobody has counted, so the plain program says what is right
                        clock.expected = self.computes(linkers["old"](1), w)
                    if w.name not in ONE_RUN:
                        self.settle(w, clock, linkers["old"])
                    row["time"] = (compare(linkers, clock, **c) if self.force else dev84_timer.compare_dev(linkers, clock, c["target"])) | {"reps": clock.reps}
                    old, new = self.code(w, c["flavour"], force=False)
                    if old and new and self.a.mode == "dev":  # after --force-all this takes the place of what was known
                        self.cache.remember("times", row["time"], *self.time_key(w, old, new))
                except SystemExit as e:
                    self.wrong.append(f"{w.name}: {e} (time)")
                    row["time_failed"] = str(e)[:400]
                if i % 10 == 0 or i == len(todo):
                    print(f"  {i} of {len(todo)}", flush=True)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        self.machine.update(load_after=os.getloadavg()[0], pace_after=round(builds.pace(), 2), processes=sum(x.runs for x in clocks), repeated=sum(x.repeated for x in clocks))
        if self.links:
            self.phases["relink"] = {"orders": len(self.links), "seconds": round(sum(self.links), 2), "per_order": round(statistics.median(self.links), 3), "slowest": round(max(self.links), 3)}

    def computes(self, program, w):
        """The result of one run"""
        r = subprocess.run([str(program), w.name, str(self.cache.sources(w.split) / "src")], env={"PATH": "/usr/bin:/bin", "REPS": "1"}, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"{program} {w.name}: exit code {r.returncode} {r.stderr[-400:]}")
        return r.stdout.split()[1]

    def settle(self, w, clock, link):
        """How often the plain program has to repeat this work. That is the same every time, so it is looked up. Every run is still checked for its result."""
        key = w.name, dc.plain_key(w.split, self.clock["flavour"]), self.clock["seconds"]
        reps = None if self.force else self.cache.recall("reps", *key)
        if type(reps) is int and 2 <= reps <= 200:
            clock.reps = reps
            return
        clock.settle(link(1), self.clock["seconds"])
        self.cache.remember("reps", clock.reps, *key)

    # -- what comes out

    def results(self):
        def geo(rows, a, b):
            pairs = [(r[a], r[b]) for r in rows if a in r and b in r]
            return statistics.geometric_mean(x / y for x, y in pairs) if pairs else None

        def summary(rows):
            timed = [r["time"]["ratio"] for r in rows if "time" in r]
            return {"workloads": len(rows), "instructions": geo(rows, "prev_ir", "new_ir"), "time": 1 / statistics.geometric_mean(timed) if timed else None,
                    "changed": sum(r.get("prev_ir") != r.get("new_ir") for r in rows), "faster": sum(faster(r) for r in rows), "slower": sum(slower(r) for r in rows)}
        means = {s: summary([r for r in self.rows.values() if r["split"] == s]) for s in self.splits}
        means["all"] = summary(list(self.rows.values()))
        groups = {t: [r for r in self.rows.values() if r["tier"] == t] for t in TIERS} | {"trimmed_val2": [r for n, r in self.rows.items() if r["split"] == "val2" and n not in TRIMMED]}
        means["by_tier"] = {t: summary(rows) for t, rows in groups.items() if rows}
        about = {"mode": self.a.mode, "profile": self.a.profile, "tier": self.a.tier, "steps": self.a.steps, "workers": self.a.workers, "plugins": [{"name": p.name, "sha256": dc.sha256(p)} for p in self.plugins], "plans": self.plans,
                 "flags": self.a.flags, "env": self.a.env, "rustc": dc.rustc_version().splitlines()[0], "valgrind": dc.valgrind_version(), "processor": dc.processor(), "flavours": {f: dc.options(f) for f in self.flavours},
                 **({"lto": self.lto} if self.lto != "off" else {}), **({"wall_only": True} if self.a.wall_only else {})}
        selection = {"force_all": self.force, "rebuilt": sorted(self.rebuilt()) if self.packages else [], "packages": {" ".join(k): v for k, v in self.packages.items()}}
        for step in ("count", "time"):
            if by := [r[f"{step}_by"] for r in self.rows.values() if f"{step}_by" in r]:
                selection[step] = {k: by.count(k) for k in ("measured", "unchanged_by_sha", "cached_by_sha")}
        return {"schema": "evis.dev84.v1", "about": about, "selection": selection, "machine": getattr(self, "machine", None), "phases": self.phases, "means": means, "errors": self.errors, "wrong": self.wrong, "notes": self.notes, "workloads": self.rows}


def faster(r):
    t = r.get("time")
    return bool(t and t["ratio"] + t["half_width"] < 1)


def slower(r):
    t = r.get("time")
    return bool(t and t["ratio"] - t["half_width"] > 1)


def selected(r):
    """One line for each step: how much of the work was not needed."""
    x = r.get("selection")
    if not x:
        return []
    many = len(r["workloads"])
    out = [f"rebuilt: {len(x['rebuilt'])} of {many} workloads use a package that was compiled in this run"]
    return out + [f"{step}: " + ", ".join(f"{n} {k}" for k, n in x[step].items()) + (" (nothing may be left out)" if x["force_all"] else "") for step in ("count", "time") if step in x]


def ms(ns):
    return f"{ns / 1e6:.3f}" if ns < 1e8 else f"{ns / 1e6:.1f}"


def markdown(r):
    """The same for people. Rows sorted by what was won, the best first."""
    about, means = r["about"], r["means"]
    what = ", ".join([p["name"] for p in about["plugins"]] + ([about["flags"]] if about["flags"] else []) + about["env"]) or "nothing, plain against plain"
    out = [f"# dev84: {means['all']['workloads']} workloads, mode {about['mode']}" + (f", {about['profile']}" if about["profile"] else "") + (f", tier {about['tier']}" if about.get("tier") else "") + (f", {about['lto']} LTO" if about.get("lto") else ""), ""]
    if r.get("errors"):
        out += ["> **ERROR: THIS IS NO SCORECARD OF THE PLUGIN.** It refused a plan or carried out nothing of it, and what was measured is plain code.", ">"] + [f"> - {x}" for x in r["errors"]] + [""]
    out += [f"Changed: {what}", "",
           "`prev` is plain rustc, `newest` has the change. x is prev / newest: more than 1 is better." + (" Instructions were not counted (--wall-only)." if about.get("wall_only") else ""), ""]
    show = lambda x: f"x{x:.4f}" if x else "-"  # noqa: E731

    def table(name, rows):
        head = [f"| {name} | workloads | instructions | time | other count | faster | slower |", "|---|---:|---:|---:|---:|---:|---:|"]
        return head + [f"| {s} | {m['workloads']} | {show(m['instructions'])} | {show(m['time'])} | {m['changed'] if m['instructions'] else '-'} | {m['faster'] if m['time'] else '-'} | {m['slower'] if m['time'] else '-'} |" for s, m in rows]
    out += table("split", [(s, m) for s, m in means.items() if s != "by_tier"])
    if means.get("by_tier"):
        out += [""] + table("tier", means["by_tier"].items())
    out += ["", "| workload | split | instructions prev -> newest | ms prev -> newest | 95% | result |", "|---|---|---:|---:|---:|---|"]

    def gain(kv):
        w = kv[1]
        return -(1 / w["time"]["ratio"] if "time" in w else w["prev_ir"] / w["new_ir"] if "prev_ir" in w else 1)
    for n, w in sorted(r["workloads"].items(), key=gain):
        t = w.get("time")
        ir = f"{w['prev_ir']:,} -> {w['new_ir']:,} (x{w['prev_ir'] / w['new_ir']:.3f})" if "prev_ir" in w else "-"
        clock, width = "-", "-"
        if t and (t.get("same_program") or t.get("same_code")):
            clock = f"same {'program' if t.get('same_program') else 'code'} (x1.000)"
        elif t:
            # the interval of 1 / ratio, to the first order
            clock, width = f"{ms(t['prev_ns'])} -> {ms(t['new_ns'])} (x{1 / t['ratio']:.3f})", f"+-{t['half_width'] / t['ratio'] ** 2:.3f}" + (" faster" if faster(w) else " slower" if slower(w) else "") + (" (cached)" if t.get("cached") else "")
        wrong = any(x.startswith(f"{n}: ") for x in r["wrong"])
        result = "WRONG" if wrong else "same" + ("" if w.get("recorded_result", True) else " (other code for this processor)")
        out.append(f"| {n} | {w['split']} | {ir} | {clock} | {width} | {result} |")
    if r["wrong"]:
        out += ["", "**Wrong results:**", ""] + [f"- {x}" for x in r["wrong"]]
    out += [""] + [f"- {x}" for x in selected(r)]
    out += ["", "| phase | seconds | |", "|---|---:|---|"]
    for p, x in r["phases"].items():
        out.append(f"| {p} | {x.get('seconds', x.get('cpu_seconds', 0)):.1f} | " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in x.items() if k != "seconds") + " |")
    if r["machine"]:
        out += ["", "Machine: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in r["machine"].items()) + ". A pace of 1 is an idle machine."]
    if r["notes"]:
        out += [""] + [f"- {x}" for x in r["notes"]]
    return "\n".join(out) + "\n"


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", default=",".join(dc.SPLITS))
    p.add_argument("--only", default="")
    p.add_argument("--profile", choices=("smoke15",))
    p.add_argument("--tier", default="", help=f"one or more of {', '.join(ALIASES)}, with commas between them")
    p.add_argument("--mode", choices=tuple(CLOCK), default="dev")
    p.add_argument("--lto", choices=("off", "thin", "fat"), default="off", help="link-time optimization for both programs")
    p.add_argument("--steps", default="build,count,time,report")
    p.add_argument("--plugin", action="append", default=[], type=Path)
    p.add_argument("--plan", action="append", default=[])
    p.add_argument("--planner")
    p.add_argument("--flags", default="")
    p.add_argument("--env", action="append", default=[], metavar="K=V")
    p.add_argument("--workers", type=int, default=int(os.environ.get("EVIS_WORKERS") or 1))
    p.add_argument("--cpu", type=int, help="the processor for the clock")
    p.add_argument("--all-crates", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--force-all", action="store_true")
    p.add_argument("--wall-only", action="store_true", help="only the clock: nothing is built, planned or run for Callgrind")
    p.add_argument("--allow-zero-lowered", action="store_true", help="return 0 although the plugin carried out nothing of a plan")
    p.add_argument("--out", type=Path, default=OUT / "results.json", help="where the results go, next to it the same as .md")
    a = p.parse_args(argv)
    a.steps = [s for s in a.steps.split(",") if s]
    if bad := [s for s in a.steps if s not in STEPS]:
        p.error(f"--steps: {', '.join(bad)}? There are {', '.join(STEPS)}")
    if a.wall_only and a.steps == ["count"]:
        p.error("--wall-only leaves out the step `count`, and no other was asked for")
    a.steps = [s for s in STEPS if s in a.steps and not (a.wall_only and s == "count")]
    a.build_all = not {"count", "time"} & set(a.steps) or "build" in a.steps  # `build` prepares both programs, also if only one of them is used now
    if "build" not in a.steps and {"count", "time"} & set(a.steps):
        a.steps.insert(sum(s in ("survey", "plan") for s in a.steps), "build")  # costs nothing if it was built before
    if a.workers < 1:
        p.error("one worker at least")
    if bad := [x for x in a.env if "=" not in x]:
        p.error(f"--env {bad[0]}: K=V is needed")
    if bad := [x for x in a.plugin if not x.is_file()]:
        p.error(f"--plugin {bad[0]}: there is no such file")
    return a


def main(argv):
    a = arguments(argv)
    start = time.monotonic()
    chosen = choose(a.splits.split(","), [x for x in a.only.split(",") if x], a.profile, [x for x in a.tier.split(",") if x])
    with dc.Cache(fresh=a.fresh) as cache:
        run = Run(cache, a, chosen)
        run.preflight()
        run.phases["start"] = {"seconds": round(time.monotonic() - start, 2)}
        for step in a.steps:
            if step != "report":
                run.phase(step, getattr(run, step))
        pruned = cache.prune()
        run.phases["all"] = {"seconds": round(time.monotonic() - start, 2), "pruned_arms": len(pruned)}
        results = run.results()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=1, default=lambda x: None if x == math.inf else str(x)) + "\n")
    a.out.with_suffix(".md").write_text(markdown(results), encoding="utf-8")
    if "report" in a.steps:
        print("\n" + markdown(results))
    else:
        print("\n".join(selected(results)))
    if run.wrong:
        print("WRONG RESULTS:\n" + "\n".join(run.wrong), file=sys.stderr)
    if run.errors:
        print("ERROR: these numbers say nothing about the plugin" + (" (--allow-zero-lowered)" if a.allow_zero_lowered else "") + ":\n" + "\n".join(run.errors), file=sys.stderr)
    return 1 if run.wrong else 3 if run.errors and not a.allow_zero_lowered else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
