"""evis cache status | clear --proofs|--dev | prune --max-gb N

Two caches, shared by all checkouts of this user:

    proofs   $EVIS_PROOF_CACHE or ~/.cache/evis-proof-cache    smt2/v1, bundles/v1, contracts/v1: one file for each answer
    dev      $EVIS_DEV_CACHE or ~/.cache/evis-dev-cache        sources, plain, callgrind, contracts: one folder <split>/<key> for each build

Only what lies in these places is ever deleted, never the folder itself and nothing behind a symbolic link, because the two variables could
name any folder. The key that signs the entries is not part of a cache and stays.
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

PLACES = {"proofs": ("EVIS_PROOF_CACHE", ".cache/evis-proof-cache", ("smt2/v1", "bundles/v1", "contracts/v1")),
          "dev": ("EVIS_DEV_CACHE", ".cache/evis-dev-cache", ("sources", "plain", "callgrind", "contracts"))}
SWITCH = {"proofs": "EVIS_NO_PROOF_CACHE", "dev": "EVIS_NO_DEV_CACHE"}
FRESH = 3600  # seconds. A build that was used so recently may be in use, so `prune` leaves it alone


def root(name):
    env, default, _ = PLACES[name]
    return Path(os.environ.get(env) or Path.home() / default)


def _files(folder):
    for at, dirs, files in os.walk(folder, followlinks=False):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(at, d))]
        yield from (Path(at, f) for f in files)


def _size(path):
    try:
        s = path.lstat()
        return s.st_size, max(s.st_mtime, s.st_atime)
    except OSError:  # somebody else was faster
        return 0, 0.0


def items(name):
    """[(path, bytes, last use)]: what can be deleted by itself. A build is a whole folder, half of one would be worse than none."""
    base, out = root(name), []
    for part in PLACES[name][2]:
        folder = base / part
        if not folder.is_dir() or any(p.is_symlink() for p in (folder, *folder.parents) if base in p.parents):
            continue
        if name == "proofs":
            out += [(f, *_size(f)) for f in _files(folder)]
            continue
        for split in folder.iterdir():
            if split.is_dir() and not split.is_symlink():
                for entry in split.iterdir():
                    if not entry.is_symlink():
                        sizes = [_size(f) for f in _files(entry)] if entry.is_dir() else [_size(entry)]
                        out.append((entry, sum(n for n, _ in sizes), max((t for _, t in sizes), default=0.0)))
    return out


def remove(path):
    """A folder disappears at once for everybody else, and then in peace."""
    try:
        if path.is_dir() and not path.is_symlink():
            gone = path.with_name(f".gone.{os.getpid()}.{path.name}")
            path.rename(gone)
            shutil.rmtree(gone, ignore_errors=True)
        else:
            path.unlink()
        return True
    except OSError:
        return False


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000


def status():
    from evis_opt import plan_schema
    for name in PLACES:
        got = items(name)
        off = f", switched off by {SWITCH[name]}" if os.environ.get(SWITCH[name]) == "1" else ""
        there = "" if root(name).is_dir() else ", not there yet"
        print(f"{name:7} {root(name)}: {len(got)} entries, {human(sum(n for _, n, _ in got))}{there}{off}")
    try:
        print("key     " + ("there, only this user can read it" if plan_schema.read_key() else "none yet"))
    except plan_schema.PlanError as e:
        print(f"key     {e}")
    return 0


def clear(names):
    for name in names:
        got = items(name)
        n = sum(remove(p) for p, _, _ in got)
        print(f"{name}: {n} of {len(got)} entries deleted, {human(sum(b for _, b, _ in got))}")
    return 0


def prune(max_gb, now=None):
    """Deletes what was not used for the longest time, over both caches, until the rest fits."""
    now = time.time() if now is None else now
    got = sorted(((p, b, t, name) for name in PLACES for p, b, t in items(name)), key=lambda x: x[2])
    total, gone = sum(b for _, b, _, _ in got), 0
    for p, b, t, name in got:
        if total <= max_gb * 1e9:
            break
        if (name == "proofs" or now - t > FRESH) and remove(p):
            total, gone = total - b, gone + 1
    print(f"{gone} entries deleted, {human(total)} left" + ("" if total <= max_gb * 1e9 else ": the rest was used within the last hour"))
    return 0


def main(argv):
    p = argparse.ArgumentParser(prog="evis cache", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    sub.add_parser("status")
    c = sub.add_parser("clear")
    c.add_argument("--proofs", action="store_true")
    c.add_argument("--dev", action="store_true")
    sub.add_parser("prune").add_argument("--max-gb", type=float, required=True)
    a = p.parse_args(argv)
    if a.what == "status":
        return status()
    if a.what == "prune":
        return prune(a.max_gb) if a.max_gb >= 0 else p.error("--max-gb is negative")
    names = [n for n in PLACES if getattr(a, n)]
    return clear(names) if names else p.error("say what to clear: --proofs, --dev or both")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
