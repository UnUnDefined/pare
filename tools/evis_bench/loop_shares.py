#!/usr/bin/env python3
"""Callgrind self Ir of open workloads. Only run existing plain binaries.

    loop_shares.py --corpus train_cc --only cjson_doc --keep DIR
    loop_shares.py --json | refusal_report.py --shares -

The JSON retains every function and natural loop. A loop is identified by its
machine header. A survey's LLVM block number is a separate, optional attribution.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from evis_bench import train_cc, val_fresh as vf  # noqa: E402

MANIFESTS = {"dev84": HERE / "corpus_tiers.json", "train_cc": train_cc.MANIFEST, "val_fresh": vf.MANIFEST}
SPLITS = ("train", "val", "val2")


def catalog(corpus="all"):
    """The open roster is also the allowlist for every cache lookup."""
    out = {}
    for group, path in MANIFESTS.items():
        if corpus not in ("all", group):
            continue
        manifest = vf.read_manifest(path)
        for name, row in manifest["workloads"].items():
            if group == "dev84" and row.get("split") not in SPLITS:
                continue
            out[name] = dict(corpus=group, lang=row.get("lang", "rust"), split=row.get("split", group),
                             expected=row.get("expected_checksum"))
    return out


def root(corpus):
    if corpus == "dev84":
        return Path(os.getenv("EVIS_DEV_CACHE") or Path.home() / ".cache/evis-dev84-cache")
    return train_cc.cache() if corpus == "train_cc" else vf.cache()


def builds(name, row):
    """(folder, binary digest, cached Dev-84 profile if any). Ignore partial builds."""
    home = root(row["corpus"])
    dev = row["corpus"] == "dev84"
    if dev:
        folder = home / "plain" / row["split"]
    else:
        folder = home / "build" / ("rust" if row["lang"] == "rust" else f"cc/{name}")
    for prefix in (["count"] if dev else ["pure-admit", "pure-count"]):
        ready = [p for p in folder.glob(f"{prefix}-*/.ready") if ".part" not in p.parent.name]
        for marker in sorted(ready, key=lambda p: (p.stat().st_mtime_ns, p.parent.name), reverse=True):
            try:
                sha = vf.read_manifest(marker if dev else marker.parent / "about.json")["sha256"]
                if not re.fullmatch("[0-9a-f]{64}", sha):
                    continue
                profile = home / "callgrind" / row["split"] / sha / f"{name}.json" if dev else None
                yield marker.parent, sha, profile
            except (OSError, ValueError, TypeError, KeyError):
                continue


def inputs(row):
    home = root(row["corpus"])
    if row["corpus"] == "dev84":
        paths = [d for d in (home / "sources" / row["split"]).glob("*/src") if (d.parent / ".ready").is_file()]
        if len(paths) != 1:
            raise ValueError(f"expected one cached input directory, found {len(paths)}")
        return paths[0]
    folder = home / "data"
    if row["corpus"] == "val_fresh":
        folder /= vf.digest(vf.read_manifest(vf.MANIFEST).get("data", []))[:12]
    if not folder.is_dir():
        raise ValueError("no cached inputs")
    return folder


def functions(counts, ir):
    if (type(ir) is not int or ir <= 0 or not isinstance(counts, dict)
            or any(type(n) is not int or n < 0 for n in counts.values()) or sum(counts.values()) != ir):
        raise ValueError("function costs do not sum to workload Ir")
    return {f: dict(ir=n, share=n / ir) for f, n in Counter(counts).most_common() if n}


def cached(name, row):
    for _, sha, path in builds(name, row):
        if path:
            try:
                r = vf.read_manifest(path)
                return dict(ir=r["ir"], functions=functions(r["functions"], r["ir"]), loops=[],
                            binary_sha256=sha, result=r["result"], measurement="cached functions")
            except (OSError, KeyError, ValueError, TypeError):
                continue
    raise ValueError("no cached plain function counts")


def natural_loops(costs, jumps):
    """Natural loops of the executed CFG, including nested bodies, excluding callees.

    A taken branch need not go to a lower PC. Follow DFS back edges,
    then close over predecessors up to the header. A path from an entry
    bypassing the header means the cycle is irreducible. Skip it.
    """
    successors, pred = defaultdict(set), defaultdict(set)
    incoming, taken = Counter(), Counter()
    for (u, v), n in jumps.items():
        taken[u] += n
        if n and v in costs:
            successors[u].add(v)
            incoming[v] += n
    pcs = sorted(costs)
    for u, v in zip(pcs, pcs[1:]):
        # The longest x86 instruction is 15 bytes. Only a residual flow
        # on both sides can be an executed fall-through.
        if v - u <= 15 and costs[u] > taken[u] and costs[v] > incoming[v]:
            successors[u].add(v)
    for u, targets in successors.items():
        for v in targets:
            pred[v].add(u)
    roots = {p for p in pcs if not pred[p]}
    seen, active, backs = set(), set(), defaultdict(set)
    for entry in [*sorted(roots), *pcs]:
        if entry in seen:
            continue
        roots.add(entry)
        stack = [(entry, False)]
        while stack:
            u, done = stack.pop()
            if done:
                active.remove(u)
            elif u not in seen:
                seen.add(u)
                active.add(u)
                stack.append((u, True))
                for v in sorted(successors[u]):
                    if v in active:
                        backs[v].add(u)
                    elif v not in seen:
                        stack.append((v, False))
    for head, tails in backs.items():
        body, pending = {head}, list(tails)
        while pending:
            u = pending.pop()
            if u not in body:
                body.add(u)
                pending.extend(pred[u] - body)
        if not (roots & body) - {head}:
            yield head, tails, body


def profile(text):
    """Read --dump-instr=yes --compress-pos=no --compress-strings=no --collect-jumps=yes."""
    counts, jumps, locations = defaultdict(Counter), defaultdict(Counter), {}
    plain, files = [], defaultdict(set)
    fn = obj = file = ""
    call, jump = False, None
    for line in text.splitlines():
        if line.startswith(("jcnd=", "jump=")):
            times, target, *_ = line.split("=", 1)[1].split()
            jump = int(target, 16), int(times.split("/")[0])
            continue
        if line.startswith("ob="):
            obj = Path(line[3:]).name
        elif line.startswith("fn="):
            fn = line[3:]
        elif line.startswith(("fl=", "fi=", "fe=")):
            file = line[3:]
        elif line.startswith("calls="):
            call = True
        elif line.startswith("0x"):
            fields = line.split()
            pc = int(fields[0], 16)
            if jump is not None:  # the jump's source position has no Ir field
                target, n = jump
                jumps[obj, fn][pc, target] += n
                jump = None
                continue
            if not call:
                n = int(fields[2])
                counts[obj, fn][pc] += n
                if obj == "workloads" and fields[1] != "0":
                    locations[fn, pc] = f"{file}:{fields[1]}"
                    files[pc].add(file)
            call = False
        plain.append(line)
    # Use the admission reader's self-Ir accounting independently. No
    # archive lookup or ownership report is needed for this denominator.
    if not any(sum(c.values()) for c in counts.values()):
        raise ValueError("nothing counted")
    ir = vf.shares("\n".join(plain), lambda _: False, lambda pcs: {p: files[p] for p in pcs})["ir"]
    for total in re.findall(r"^(?:summary|totals): (\d+)", text, re.M):
        if int(total) != ir:
            raise ValueError("Callgrind total disagrees with self Ir")
    by, loops = Counter(), []
    for (obj, fn), costs in counts.items():
        by[fn] += sum(costs.values())
        if obj != "workloads" or not jumps[obj, fn]:
            continue
        for head, tails, body in natural_loops(costs, jumps[obj, fn]):
            n = sum(costs[p] for p in body)
            sources = sorted({locations[fn, p] for p in {head, *tails} if (fn, p) in locations})
            loops.append(dict(function=fn, pc=hex(head), ir=n, share=n / ir, sources=sources))
    loops.sort(key=lambda x: (-x["ir"], x["function"], x["pc"]))
    return dict(ir=ir, functions=functions(by, ir), loops=loops, measurement="callgrind")


def callgrind(name, row, folder, options):
    # train_cc.machinery makes a private copy of val_fresh. Redirect
    # its disposable Callgrind file away from both workload caches.
    runner = train_cc.machinery()
    runner.cache = lambda: Path("/tmp")
    if row["corpus"] == "dev84":
        # Match dev84_cache.counted's environment. Even an extra variable
        # shifts stack alignment and changes memcpy's instruction count.
        def launch(command, **how):
            how["env"].pop("LD_BIND_NOW", None)
            return vf.run(command, **how)
        runner.run = launch
    try:
        return runner.callgrind(vf.Program(folder), name, inputs(row), *options)
    except runner.Failed as e:
        raise vf.Failed(str(e)) from e


def measure(name, row):
    options = ["--dump-instr=yes", "--compress-pos=no", "--compress-strings=no", "--collect-jumps=yes"]
    if row["corpus"] == "dev84":  # mangled Rust symbols
        options.append(f"--toggle-collect=*work_{name}*")
    choices = sorted(builds(name, row), key=lambda x: not (x[2] and x[2].is_file()))
    for folder, sha, saved in choices:
        if not (folder / "workloads").is_file():
            continue
        if vf.sha256(folder / "workloads") != sha:
            raise ValueError("cached binary digest mismatch")
        expected = vf.read_manifest(saved)["result"] if saved and saved.is_file() else row["expected"]
        text, result = callgrind(name, row, folder, options)
        if expected is not None and result != expected:
            raise ValueError("workload checksum mismatch")
        return dict(profile(text), result=result, binary_sha256=sha, checksum_checked=expected is not None)
    raise ValueError("no cached plain binary")


def allowed(path):
    """Keep user-supplied survey and log paths inside the open set."""
    return not any(re.search(r"(^|[-_])(pare_bench|val3|val4|sealed_test)", p) for p in path.parts)


def keep_dirs(folder):
    """An EVIS_KEEP root, a single crate, or its survey directory. No recursive search."""
    if not allowed(folder) or not allowed(folder.resolve()):
        raise ValueError("expected an open keep directory")
    if not folder.is_dir():
        raise ValueError(f"missing keep directory {folder}")
    yield folder
    yield from (p for p in sorted(folder.glob("evis-*")) if allowed(p) and not p.is_symlink() and p.is_dir())


def surveys(folder):
    out = defaultdict(dict)
    for crate in keep_dirs(folder):
        # evis-cc can repeat its survey as it drops guards. Only the
        # last pass describes the plan next to it.
        passes = {int(m[1] or 1): d / "survey" for d in crate.glob("survey*")
                  if (m := re.fullmatch(r"survey(\d*)", d.name)) and (d / "survey").is_dir()}
        base = passes[max(passes)] if passes else next((d for d in (crate / "survey", crate / "draft/survey") if d.is_dir()), crate)
        for directory in ("vec", "reduce", "vec/coldexit", "vec/dynout", "vec/walker"):
            for f in sorted((base / directory).glob("*.json")):
                if not allowed(f) or not allowed(f.resolve()):
                    continue
                doc = vf.read_manifest(f)
                for x in doc.get("loops", []) + doc.get("refused", []):
                    if "header" in x and x.get("function"):
                        site = dict(header=x["header"], source=x.get("source") or "",
                                    module=doc.get("module", ""), hook=doc.get("hook") or "optimizer_early")
                        out[x["function"]][tuple(site.values())] = site
    return {fn: list(sites.values()) for fn, sites in out.items()}


def same_source(a, b):
    """LLVM often records a relative path, Callgrind an absolute one."""
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def attach(loops, survey, via="survey"):
    """Only attach a source location if the mapping is unique in both directions."""
    by_fn = defaultdict(list)
    for loop in loops:
        by_fn[loop["function"]].append(loop)
    for fn, group in by_fn.items():
        found, targets = defaultdict(dict), defaultdict(set)
        for site in survey.get(fn, ()):
            if not site["source"]:
                continue
            key = site["module"], site["hook"], site["header"]
            for loop in group:
                if any(same_source(site["source"], src) for src in loop["sources"]):
                    found[loop["pc"]][key] = site
                    targets[key].add(loop["pc"])
        for loop in group:
            choices = found[loop["pc"]]
            if not choices or "site" in loop or loop.get("ambiguous"):
                continue
            key, site = next(iter(choices.items()))
            if len(choices) != 1 or len(targets[key]) != 1:
                loop["ambiguous"] = True
                continue
            loop["site"] = {k: site[k] for k in ("header", "hook", "module", "source")}
            loop["via"] = via


def collect(roster, cached_only=False, keep=None):
    survey = surveys(keep) if keep else {}
    rows, missing = {}, {}
    for name, row in roster.items():
        try:
            data = cached(name, row) if cached_only else measure(name, row)
            if survey:
                relevant = {f: survey[f] for f in data["functions"] if f in survey}
                data["survey"] = relevant
                attach(data["loops"], relevant)
            rows[name] = {**{k: row[k] for k in ("corpus", "lang", "split")}, **data}
        except (OSError, ValueError, KeyError, IndexError, vf.Failed, subprocess.TimeoutExpired) as e:
            missing[name] = str(e)[-450:]
    return dict(schema="evis.loop_shares.v1", workloads=rows, missing=missing)


def cell(text, limit=72):
    text = " ".join(str(text).split())
    if len(text) > limit:
        text = text[:limit // 2] + "…" + text[-limit // 2:]
    return text.replace("|", r"\|")


def markdown(report, top):
    rows, missing = report["workloads"], report["missing"]
    lines = ["# Callgrind instruction shares", "",
             f"Measured {len(rows)} of {len(rows) + len(missing)} workloads. Each percentage uses the workload's total instructions.",
             "Functions exclude callees. Outer loops include inner loops, so shares can overlap.", "",
             "| Workload | Function | Loop header | Instructions | Share |",
             "|---|---|---|---:|---:|"]
    for name, r in rows.items():
        fs = [dict(function=f, **r["functions"][f]) for f in list(r["functions"])[:top]]
        for x in fs + r["loops"][:top]:
            loc = x.get("pc", "—")
            if "site" in x:
                loc += f" (LLVM {x['site']['header']})"
            lines.append(f"| {name} | {cell(x['function'])} | {loc} | {x['ir']:,} | {x['share']:.2%} |")
    if missing:
        lines.extend(["", "Missing measurements", ""] + [f"- {n} — {cell(e, 140)}" for n, e in missing.items()])
    return "\n".join(lines)


def options(p):
    p.add_argument("--corpus", choices=(*MANIFESTS, "all"), default="all")
    p.add_argument("--only", help="comma-separated open workload names")
    p.add_argument("--keep", type=Path, help="read an existing EVIS_KEEP directory")
    p.add_argument("--top", type=int, default=5)
    fmt = p.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="write JSON to stdout")
    fmt.add_argument("--markdown", action="store_true", help="write Markdown to stdout (default)")


def selection(p, a):
    if a.top < 1:
        p.error("--top must be positive")
    roster = catalog(a.corpus)
    if a.only:
        names = set(a.only.split(","))
        if names - roster.keys():
            p.error("unknown open workload in --only")
        roster = {n: r for n, r in roster.items() if n in names}
    return roster


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options(p)
    p.add_argument("--cached-only", action="store_true", help="read existing function counts without running Callgrind")
    a = p.parse_args(argv)
    try:
        report = collect(selection(p, a), a.cached_only, a.keep)
    except (ValueError, OSError) as e:
        p.error(str(e))
    print(json.dumps(report, indent=2) if a.json else markdown(report, a.top))
    return int(bool(report["missing"]))


if __name__ == "__main__":
    sys.exit(main())
