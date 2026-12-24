#!/usr/bin/env python3
"""A loop in, a proved kernel out, or the reason why the loop stays as it is.

    python3 -B tools/pare_opt_synth/synthesize.py CONTRACTS.jsonl ... [--features avx2] [--search]

    contract -> `capture.prove`      f and the legal bytes, for every state of the loop, both solvers
             -> `answer_book`        found before? Checked on 256 bytes, never believed
             -> `closed_form`        tier 1, below 0.5 ms (with --search also tier 2, offline)
             -> cost                 up to 18 instructions yes, up to 26 only if it wins a measurement, else no
             -> `codegen`            the kernel
             -> `proofs`             both solvers, on the machine code
"""
import argparse
import ctypes
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_opt_synth import answer_book, capture, closed_form as C, codegen as G, program as P, proofs, tier2_search  # noqa: E402

MARGIN = 1.25  # a measured win has to be larger than what the placement of code does to a loop


@dataclasses.dataclass(frozen=True)
class Result:
    kernel: G.Kernel | None
    why: str = ""  # why there is none
    body: C.Body | None = None
    proof: str = ""  # digest of the queries that both solvers refuted


def wins(name, table, legal, kind, kernel):
    """The measurement for a long body: against the table loop, and all other loops that are known for this function."""
    from pare_opt_synth import bench, functions
    f = next((f for f in functions.D1 + functions.TRAIN if (f.table, f.legal, f.kind) == (table, legal, kind)), functions.F(name, table, legal, kind))
    t = bench.clock(f, kernel)
    return MARGIN * t["kernel"] < min(v for n, v in t.items() if n != "kernel"), t


def from_table(table, legal=P.ALL, kind="map", features=C.FEATURES, book=None, search=False, name="a loop"):
    """The kernel for f. `legal` and `kind` have to be true: `from_contract` proves them first."""
    best = answer_book.solve(table, legal, features, book, search)
    if best is None:
        return Result(None, f"no body of at most {C.BENCH} instructions")
    # Which of the bodies is best depends on what the test for legal bytes shares with it.
    bodies = [b for b in [best, *C.candidates(table, legal, features)] if b.verdict != "scalar"]
    try:
        k = G.choose(kind, table, legal, bodies, C.checkers(legal, features) if kind == "checked" else [])
    except G.Full as e:
        return Result(None, str(e), best)
    chosen = next(b for b in bodies if b.program == k.body)
    if chosen.verdict == "bench":
        won, t = wins(name, answer_book.clean(table, legal), legal, kind, k)
        if not won:
            return Result(None, f"{chosen.cost} instructions do not win: {t}", chosen)
    v = proofs.prove([k])[k.symbol]
    if not v.proved:
        return Result(None, f"no proof: {v.why}", chosen)
    if book is not None and chosen == best:
        old = book.get(table, legal, features)
        if old is not None and old.proof != v.digest:
            book.put(table, legal, features, dataclasses.replace(old, proof=v.digest))
    return Result(k, "", chosen, v.digest)


def from_contract(contract, features=C.FEATURES, book=None, search=False):
    shape, why = capture.prove(contract)
    if shape is None:
        return Result(None, why)
    return from_table(shape.table, shape.legal, shape.kind, features, book, search, contract["metadata"].get("demangled", "a loop"))


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("contracts", nargs="+"), a.add_argument("--features", default="avx2,gfni"), a.add_argument("--search", action="store_true", help=f"up to {tier2_search.SECONDS:.0f} s more per function")
    a = a.parse_args(argv)
    from pare_opt_synth import census
    book = answer_book.Book()
    for path in a.contracts:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            if c.get("kind") != "loop" or not census.of_interest(c) or not capture.look(c).found:
                continue
            r = from_contract(c, frozenset(a.features.split(",")), book, a.search)
            print(f"{c['metadata']['demangled'][:70]:70} " + (r.why if r.kernel is None else f"{r.kernel.kind}, step {r.body.step}, {r.kernel.instructions} instructions in the loop, {len(r.kernel.code_bytes)} bytes, proof {r.proof[:12]}: {P.show(r.kernel.body)}"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
