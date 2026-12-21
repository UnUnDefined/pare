#!/usr/bin/env python3
"""Maintain the certificate store that ships with the compiler.

    pare_x86opt_certs.py summary              what certs/x86opt_certs.json holds
    pare_x86opt_certs.py promote [CACHE]      merge a build cache into it
    pare_x86opt_certs.py replace [CACHE]      make it exactly what a build cache holds

A promoted record keeps the exact bytes on both sides, the live-out set, both solvers'
verdict and the formal checker's. `tools/test_pare_x86opt.py` re-proves every one of them.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pare_x86opt import store  # noqa: E402


def summary(certs):
    verdicts = Counter((r["verdict"], r.get("kind"), r.get("strategy", "")) for r in certs.values())
    for (verdict, kind, strategy), count in sorted(verdicts.items()):
        print(f"{count:5d}  {verdict:8s} {kind:10s} {strategy}")
    print(f"{len(certs):5d}  total")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("summary", "promote", "replace"))
    parser.add_argument("cache", nargs="?", type=Path, default=store.user_cache())
    args = parser.parse_args()
    held = {} if args.command == "replace" else store._load(store.COMMITTED)
    if args.command in ("promote", "replace"):
        new = store._load(args.cache)
        # A checked theorem is never replaced by a refusal.
        for key, record in new.items():
            if held.get(key, {}).get("verdict") != "accepted":
                held[key] = record
        store.COMMITTED.parent.mkdir(parents=True, exist_ok=True)
        store.COMMITTED.write_text(json.dumps({"schema": store.SCHEMA, "certs": held}, indent=1,
                                              sort_keys=True) + "\n")
    summary(held)


if __name__ == "__main__":
    main()
