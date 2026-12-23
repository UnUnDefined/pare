"""What the Rust scanner saw on millions of concrete runs, so that fewer questions reach the solvers.

    from pare_contract import scan
    seen = scan.scan(["target/pare-census/lib"], "scan_results.jsonl")    # {digest of a contract: Seen}
    region.scan = seen.get(region.digest)

`target/release/pare-scan` runs every region on inputs that meet its own conditions (src/scan/). A guard that came out both
ways cannot be dead, and a piece that answered unlike every instruction is none. Those are not asked about again. Nothing
else follows from a scan: whatever it leaves over is a guess, `hacks.gate` proves it or refuses it as before. So a mistake in the
scanner can lose a proof and never make one, and a region it did not look at is treated as if there were no scanner.
"""
import functools
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "target/release/pare-scan"
SCHEMA = "pare.scan_result.v1"
BUILD = "cargo build --release --offline --bin pare-scan"


class Seen:
    """What one line of the scanner's output rules out about one region."""
    __slots__ = ("never", "pieces")

    def __init__(self, record):
        if record["schema"] != SCHEMA:
            raise ValueError(f"not a scan result: {record['schema']}")
        # (exit, effect or node; index) that never had a value. None if there were too few runs to say.
        self.never = {(what, value): frozenset(g[name]) for what, g in record["guards"].items() for value, name in ((0, "never_true"), (1, "never_false"))} if record["tested"] else None
        self.pieces = {}  # root -> sets of leaves for which some instruction gave the same answers
        for c in record["covers"]:
            self.pieces.setdefault(c["root"], set()).add(frozenset(c["leaves"]))

    def may_be_dead(self, what, index):
        """Can this condition always come out the same, as far as the runs tell? An exit that is always taken or an access that is
        always made is not what `DeadGuard` is about."""
        if self.never is None:
            return True
        return index in self.never[what, 0] or what == "node" and index in self.never[what, 1]

    def values(self, what, index):
        """The values this condition had in the scanner's runs. Empty if there were too few of them."""
        return set() if self.never is None else {v for v in (0, 1) if index not in self.never[what, 1 - v]}


def available():
    return BINARY.exists()


def wanted(use):
    """`use`: True, False, or None for "if it is built"."""
    if use and not available():
        raise SystemExit(f"no {BINARY.relative_to(ROOT)}. Build it with `{BUILD}`, or leave out --use-scan.")
    return available() if use is None else use


@functools.lru_cache(None)
def version():
    """Identifies the scanner. An answer that was found with one is kept apart from what others found."""
    return hashlib.sha256(BINARY.read_bytes()).hexdigest()


def scan(contracts, out, jobs=18, sure=False):
    """{digest: Seen} for every distinct contract below some directories, or in some files. The scanner's own output stays in `out`. It is
    tried twice. If it fails both times the work goes on without it, unless the caller has to be `sure`."""
    for attempt in (1, 2):
        r = subprocess.run([BINARY, *contracts, "--jobs", str(jobs), "--out", out], capture_output=True, text=True)
        if not r.returncode:
            return read(out)
        print(f"pare-scan failed with exit code {r.returncode}, attempt {attempt}: {r.stderr.strip()[-600:]}", file=sys.stderr, flush=True)
    if sure:
        raise SystemExit("pare-scan failed twice")
    return {}


def read(file):
    with open(file, encoding="utf-8") as f:
        return {r["digest"]: Seen(r) for r in map(json.loads, f)}
