#!/usr/bin/env python3
"""Rank stored refusals using measured Callgrind Ir, without compiling or solving.

    refusal_report.py --corpus all --top 10
    refusal_report.py --shares shares.json --keep DIR --json
    refusal_report.py --shares - --diagnostics plan.proofs.json

Explicit diagnostic inputs replace automatic discovery. A shared proof cache
can contain other corpora, so only read explicitly selected open artifacts.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evis_bench import loop_shares as ls  # noqa: E402


def normalize(reason):
    """Remove volatile values while keeping operation names and type widths."""
    text = " ".join(reason.casefold().split())
    text = re.sub(r"\b(?:0x[0-9a-f]+|[0-9a-f]{32,64})\b", "#", text)
    return re.sub(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?", "#", text)


def legacy(doc):
    """Before planner_refusals, failed arbiter gates were still recorded."""
    for d in doc.get("arbiter_decisions", []):
        if d.get("verdict") != "margin_rejected":
            continue
        if "planner_refusals" in doc and d.get("plan_kind") in ("vec_lanes", "vec_copy"):
            continue  # #79 already recorded these gates, with better family names
        evidence = doc.get("evidence", {}).get(d.get("proof"), {})
        failed = defaultdict(list)
        for gate in d.get("gates", []):
            if gate.get("passed") is False:
                name = gate["gate"]
                stage = "llvm_vectorized" if name == "llvm_vectorized" else "price_rejected"
                failed[stage].append(f"{name}: {gate['says']}")
        if not failed and d.get("reason"):
            failed["price_rejected"].append(d["reason"])
        for stage, reasons in failed.items():
            yield dict(d, stage=stage, reason="; ".join(reasons), origin="arbiter",
                       family=d.get("family") or d.get("plan_kind") or d.get("kind"),
                       source=d.get("source") or evidence.get("source", ""))


def unpack(doc, stats):
    """Plan companions, telemetry rows, or the JSON envelope of artifact_cache.

    Values are diagnostics only. Never instantiate the cache or request an HMAC key.
    """
    if isinstance(doc, list):
        for row in doc:
            yield from unpack(row, stats)
        return
    if not isinstance(doc, dict):
        stats["invalid"] += 1
        return
    if "body" in doc:
        doc = json.loads(doc["body"])["value"]
    elif "value" in doc and isinstance(doc["value"], dict):
        doc = doc["value"]
    if not isinstance(doc, dict):
        return
    if doc.get("__evis_none__") is True and not doc.get("refusals"):
        stats["legacy_sentinels"] += 1
        return
    if "planner_refusals" in doc:
        rows = [*doc["planner_refusals"], *legacy(doc)]
    elif "refusals" in doc:
        rows = doc["refusals"]
    elif "arbiter_decisions" in doc:
        rows = legacy(doc)
    else:
        rows = [doc]
    for x in rows:
        if not isinstance(x, dict) or not all(isinstance(x.get(k) or "", str) for k in ("module", "hook", "source")):
            stats["invalid"] += 1
            continue
        header = x.get("header", x.get("header_block"))
        reason = x.get("reason") or x.get("why")
        if type(header) is not int or header < 0 or not all(isinstance(s, str) and s.strip() for s in
                (reason, x.get("stage"), x.get("family"), x.get("function"))):
            stats["invalid"] += 1
            continue
        yield dict(function=x["function"], header=header, stage=x["stage"], family=x["family"],
                   reason=reason, normalized_reason=normalize(reason), origin=x.get("origin", "planner"),
                   source=x.get("source") or "", hook=x.get("hook") or "", module=x.get("module") or "",
                   workload=x.get("workload", doc.get("workload")), corpus=x.get("corpus", doc.get("corpus")))


def logs(folder):
    for crate in ls.keep_dirs(folder):
        for pattern in ("*.proofs.json", "refusals.jsonl", "planner_refusals.jsonl"):
            yield from sorted(crate.glob(pattern))


def sources(roster, args):
    if args.keep or args.diagnostics:
        for path in args.diagnostics:
            yield path, None
        if args.keep:
            for path in logs(args.keep):
                yield path, None
        return
    for group in sorted({row["corpus"] for row in roster.values()}):
        home = ls.root(group)
        if group == "dev84":
            for path in sorted((home / "plans").glob("*/plan.proofs.json")):
                if (path.parent / ".ready").is_file():
                    yield path, group
        if (home / "keep").is_dir():
            for path in logs(home / "keep"):
                yield path, group


def diagnostics(paths, stats):
    for path, group in paths:
        if not ls.allowed(path) or not ls.allowed(path.resolve()):
            raise ValueError("expected an open diagnostic file")
        try:
            with path.open(encoding="utf-8") as f:
                stats["files"] += 1
                texts = f if path.suffix == ".jsonl" else [f.read()]
                for text in texts:
                    if not text.strip():
                        continue
                    try:
                        for x in unpack(json.loads(text), stats):
                            if not x["corpus"]:
                                x["corpus"] = group
                            stats["records"] += 1
                            yield x
                    except (ValueError, TypeError, KeyError, AttributeError):
                        stats["invalid"] += 1
        except (OSError, UnicodeError):
            stats["unreadable_files"] += 1


def load_shares(path, roster):
    if not path:
        return ls.collect(roster, cached_only=True)["workloads"]
    if not ls.allowed(path) or not ls.allowed(path.resolve()):
        raise ValueError("expected an open profile")
    doc = json.load(sys.stdin) if str(path) == "-" else json.loads(path.read_text())
    if doc.get("schema") != "evis.loop_shares.v1":
        raise ValueError("expected evis.loop_shares.v1 JSON")
    rows = {}
    for name, r in doc["workloads"].items():
        if name not in roster:
            continue
        if any(r[k] != roster[name][k] for k in ("corpus", "lang")):
            raise ValueError(f"{name}: profile does not match the roster")
        ir = r["ir"]
        fs = ls.functions({k: x["ir"] for k, x in r["functions"].items()}, ir)
        for loop in r["loops"]:
            n = loop["ir"]
            if type(n) is not int or not 0 < n <= fs[loop["function"]]["ir"]:
                raise ValueError(f"{name}: invalid loop cost")
            loop["share"] = n / ir
        rows[name] = dict(r, functions=fs)
    return rows


def compatible(site, x):
    if site.get("source") and x["source"] and not ls.same_source(site["source"], x["source"]):
        return False
    return site["header"] == x["header"] and all(not site.get(k) or not x[k] or site[k] == x[k] for k in ("hook", "module"))


def join(rows, records, stats):
    """Resolve exact LLVM sites first. Otherwise require an unambiguous
    source line at the machine header or latch, in the same function.
    """
    index, loops, by_function = defaultdict(list), defaultdict(list), defaultdict(dict)
    for name, row in rows.items():
        for fn in row["functions"]:
            index[fn].append(name)
        for loop in row["loops"]:
            loops[name, loop["function"]].append(loop)
    for x in records:
        fn = x["function"]
        names = [n for n in index.get(fn, ()) if x["workload"] in (None, n) and x["corpus"] in (None, rows[n]["corpus"])]
        if not names or len({rows[n]["corpus"] for n in names}) > 1:
            stats["unmatched_records"] += 1
            continue
        for name in names:
            key = tuple(x[k] for k in ("header", "hook", "module", "source", "stage", "family", "normalized_reason"))
            by_function[name, fn].setdefault(key, x)
    for (name, fn), unique in sorted(by_function.items()):
        row = rows[name]
        group = [loop.copy() for loop in loops[name, fn]]
        if any("site" not in loop for loop in group):
            # Companions may retain the source even when the survey is gone.
            ls.attach(group, {fn: unique.values()}, via="diagnostic source")
        for x in unique.values():
            hits = [loop for loop in group if "site" in loop and compatible(loop["site"], x)]
            hit = hits[0] if len(hits) == 1 else None
            yield name, row, x, hit


def report(roster, rows, records, stats, top):
    """Rank each dynamic loop once. The peak per workload prevents a group
    from adding nested loops or counting retries and alternate widths twice.
    """
    measured, context, groups = {}, {}, defaultdict(dict)
    for name, row, x, loop in join(rows, records, stats):
        fn = x["function"]
        if loop:
            peaks = groups[x["stage"], x["family"], x["normalized_reason"]]
            peaks[name] = max(peaks.get(name, 0), loop["share"])
        key = name, fn, loop["pc"] if loop else None
        cost = loop or row["functions"][fn]
        dest = measured if loop else context
        item = dest.setdefault(key, dict(workload=name, corpus=row["corpus"], lang=row["lang"], function=fn,
                                         pc=key[2], ir=cost["ir"], total_ir=row["ir"], share=cost["share"],
                                         via=loop.get("via", "site") if loop else None, refusals=[]))
        item["refusals"].append({k: v for k, v in x.items() if k not in ("corpus", "workload", "function")})

    ranked = []
    for (stage, family, reason), peaks in groups.items():
        ranked.append(dict(stage=stage, family=family, normalized_reason=reason, workloads=len(peaks),
                           languages=sorted({rows[n]["lang"] for n in peaks}), at_least_four=len(peaks) >= 4,
                           peak_shares=peaks, sum_of_peaks=sum(peaks.values())))
    ranked.sort(key=lambda x: (-x["sum_of_peaks"], -x["workloads"], x["stage"], x["family"], x["normalized_reason"]))
    broad = [x for x in ranked if x["at_least_four"]]

    def hottest(items):
        return sorted(items.values(), key=lambda x: (-x["share"], x["workload"], x["function"], x["pc"]))[:top]

    coverage = {}
    for group in ls.MANIFESTS:
        names = [n for n, r in roster.items() if r["corpus"] == group]
        if names:
            coverage[group] = dict(selected=len(names), profiled=sum(n in rows for n in names),
                                   with_loops=sum(bool(rows.get(n, {}).get("loops")) for n in names),
                                   matched=len({n for n, _, _ in measured if n in names}))
    return dict(schema="evis.refusal_report.v1", coverage=coverage, diagnostics=dict(stats),
                matched_loops=len(measured), top_loops=hottest(measured), groups=ranked[:top],
                groups_at_least_four=len(broad), top_groups_at_least_four=broad[:top], function_context=hottest(context))


def markdown(r):
    lines = ["# Refused loops by runtime instruction share", "",
             "| Corpus | Selected | Function profiles | Loop profiles | Workloads with a match |",
             "|---|---:|---:|---:|---:|"]
    for corpus, c in r["coverage"].items():
        lines.append(f"| {corpus} | {c['selected']} | {c['profiled']} | {c['with_loops']} | {c['matched']} |")
    stats = r["diagnostics"]
    lines += ["", f"Read {stats.get('records', 0):,} refusal records from {stats.get('files', 0)} files. "
              f"Matched {r['matched_loops']} machine loops. {r['groups_at_least_four']} groups reach at least four workloads."]
    if any(stats.get(k) for k in ("invalid", "legacy_sentinels", "unreadable_files")):
        lines += [f"Skipped {stats.get('invalid', 0)} invalid records, {stats.get('legacy_sentinels', 0)} old entries without reasons "
                  f"and {stats.get('unreadable_files', 0)} unreadable files."]
    if r["groups"]:
        lines += ["", "## Refusal groups", "",
                  "Totals add the largest matching loop share per workload. Groups marked ★ reach at least four workloads.", "",
                  "| Stage | Family | Reason | Workloads | Languages | Total percentage points |", "|---|---|---|---:|---|---:|"]
        for g in r["groups"] + [x for x in r["top_groups_at_least_four"] if x not in r["groups"]]:
            languages = ", ".join({"rust": "Rust", "cpp": "C++", "c": "C"}[s] for s in g["languages"])
            star = " ★" if g["at_least_four"] else ""
            lines.append(f"| {ls.cell(g['stage'])} | {ls.cell(g['family'])} | {ls.cell(g['normalized_reason'])} | {g['workloads']}{star} | {languages} | {100 * g['sum_of_peaks']:.2f} |")
    else:
        lines += ["", "No refusals could be matched to measured loops. Supply loop_shares.py JSON with --shares and saved diagnostics with --keep or --diagnostics."]
    for section, title in (("top_loops", "Measured loops"), ("function_context", "Functions with unresolved refusals")):
        if not r[section]:
            continue
        lines += ["", f"## {title}", ""]
        if section == "top_loops":
            lines += ["Loop costs are measured. Source matches to LLVM sites can change after optimization.", ""]
        if section == "function_context":
            lines += ["These shares cover the whole function. They contribute nothing to loop rankings or group totals.", ""]
        lines += ["| Workload | Function | Loop PC | Share | Stage | Family | First reason |", "|---|---|---|---:|---|---|---|"]
        for x in r[section]:
            why = x["refusals"][0]
            lines.append(f"| {x['workload']} | {ls.cell(x['function'])} | {x['pc'] or '—'} | {x['share']:.2%} | {ls.cell(why['stage'])} | {ls.cell(why['family'])} | {ls.cell(why['reason'])} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ls.options(p)
    p.add_argument("--shares", type=Path, help="loop_shares.py JSON file or - for stdin")
    p.add_argument("--diagnostics", type=Path, action="append", default=[], help="open plan companion, JSONL telemetry or artifact file (repeatable)")
    a = p.parse_args(argv)
    roster = ls.selection(p, a)
    stats = Counter()
    try:
        rows = load_shares(a.shares, roster)
        if a.keep:
            survey = ls.surveys(a.keep)
            for row in rows.values():
                ls.attach(row["loops"], survey)
        r = report(roster, rows, diagnostics(sources(roster, a), stats), stats, a.top)
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as e:
        p.error(str(e))
    print(json.dumps(r, indent=2) if a.json else markdown(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
