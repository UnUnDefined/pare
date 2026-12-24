"""Reading the metrics, and the words and numbers that are made from them."""
import json


def merge(old, new):
    """`new` on top of `old`. Lists whose items have names are merged by name (or id), other lists are replaced."""
    if isinstance(old, dict) and isinstance(new, dict):
        return {**old, **{k: merge(old[k], v) if k in old else v for k, v in new.items()}}
    if isinstance(old, list) and isinstance(new, list) and old and new and all(isinstance(x, dict) for x in old + new):
        key = next((k for k in ("id", "name") if all(k in x for x in old + new) and len({x[k] for x in old}) == len(old)), None)
        if key:
            got = {x[key]: x for x in new}
            return [merge(x, got.pop(x[key])) if x[key] in got else x for x in old] + list(got.values())
    return new


def load(paths):
    out = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            out = merge(out, json.load(f))
    return out


def count(n):
    return f"{n:,}"


def total(x):
    return "" if x.get("of") is None else count(x["of"]) + ("+" if x.get("at_least") else "")


def times(ratio):
    """A time ratio, new / old, as a speedup"""
    s = 1 / ratio
    return f"{s:.0f}×" if s >= 20 else f"{s:.1f}×" if s >= 10 else f"{s:.2f}×"


def ms(x):
    return f"{x:.3f} ms" if x < 10 else f"{x:.2f} ms" if x < 100 else f"{x:.0f} ms"


def ns(x):
    return f"{x:.0f} ns" if x >= 100 else f"{x:.1f} ns" if x < 1e3 else ms(x / 1e6)


def short_ns(x):
    return f"{x:.1f} ns" if x < 100 else f"{x:.0f} ns" if x < 1000 else f"{x / 1000:.2f} us" if x < 1e5 else f"{x / 1000:.0f} us"


def rate(size, nanoseconds):
    r = size / nanoseconds
    return f"{r:.0f} GB/s" if r >= 10 else f"{r:.1f} GB/s"


def percent(x):
    return f"{x:.1f}%"


def orders(rows):
    """How many link orders the second interval of these rows stands on: "24 " or "8 to 24 " """
    n = [r["link_order"]["orders"] for r in rows if "orders" in (r.get("link_order") or {})]
    return "" if not n else f"{n[0]} " if min(n) == max(n) else f"{min(n)} to {max(n)} "


def verdict(row):
    """(words, tone) for a speedup. Faster or slower only if the interval says so, and only if other link orders agree."""
    if "interval" not in row:
        return ("faster", "accent") if row["ratio"] < .98 else ("slower", "bad") if row["ratio"] > 1.02 else ("the same", "dim")
    lo, hi = row["interval"]
    if lo > 1:
        return "slower", "bad"
    if hi >= 1:
        return "the same", "dim"
    if row.get("link_order") and row["link_order"]["interval"][1] >= 1:
        return "one build", "ink"
    return "faster", "accent"


def rows(m):
    """The rows of the speed chart, best first, micro benchmarks with a ratio like the others"""
    s = m["speedups"]
    micro = [{**x, "ratio": x["pare_ns"] / x["base_ns"]} for x in s.get("micro", [])]
    return sorted(s["rows"], key=lambda r: r["ratio"]), micro


def pick(items, room):
    """The best ones and the worst one, never only the best. Returns (shown, left out)."""
    items = sorted(items, key=lambda r: r["ratio"])
    if len(items) <= room:
        return items, []
    return items[:room - 1] + items[-1:], items[room - 1:-1]


def need(ok, message):
    """Too much for the picture is an error, not something to leave out quietly"""
    if not ok:
        raise ValueError(message)


def baselines(m):
    """{language: what its programs are compared with}"""
    b = m["meta"]["baseline"]
    return b if isinstance(b, dict) else {n: b for n in m["meta"]["languages"]}


def baseline(m):
    return " / ".join(dict.fromkeys(baselines(m).values()))


def baseline_head(m):
    """The same for the head of a column"""
    return baseline(m) if len(baseline(m)) <= 9 else "baseline"


def baseline_of(m, row):
    return baselines(m)[row.get("language", m["meta"]["languages"][0])]


def label(m, row):
    """The name of a program, with its language if that is not the usual one"""
    n = row.get("language")
    return row["name"] if n in (None, m["meta"]["languages"][0]) else f"{row['name']} ({n})"


def solver_names(m):
    return " + ".join(m["hero"]["solvers"])


def languages(m):
    n = m["meta"]["languages"]
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " & " + n[-1]


def correct(m):
    """The claim about wrong results, in the words that the numbers allow"""
    c = m["hero"]["correct"]
    wrong = c["total"] - c["passed"]
    return f"{wrong} miscompilations in {c['total']} {c['what']}"


def changed(m):
    s = m["speedups"]
    return len(s["rows"]), s["total"]


def status(m):
    """One plain sentence under the claims"""
    n, all_ = changed(m)
    out = [f"{n} of {all_} programs change, {all_ - n} stay as they were."]
    blind = [s for s in m["speedups"]["splits"] if s.get("blind")]
    if blind:
        out.append("unseen code: " + ", ".join(f"{times(s['arms'][0]['ratio'])} on {s['name']}" for s in blind) + ".")
    return " ".join(out)


def spread(lane, key):
    return max(lane[key]) / min(lane[key]) - 1
