#!/usr/bin/env python3
"""The crates of the Training and Validation splits: where they are, at which commit, and what must not mix.

    python3 -B tools/pare_bench/corpus.py check     are the checkouts clean and pinned, are the flags true, do the splits overlap?
    python3 -B tools/pare_bench/corpus.py fetch     clone what is missing, at the pinned commits

`manifest.json` is the list. `hand_x86` says whether the library source of a crate contains x86 intrinsics or
assembly, used by default or not. Nothing here writes into an existing checkout.
"""
import json
import re
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "manifest.json").read_text())
ROOT, CRATES, WORKLOADS = Path(MANIFEST["root"]), MANIFEST["crates"], MANIFEST["workloads"]
SPLITS = ("train", "val")
X86 = re.compile(r"(?:core|std)::arch::(?:x86|asm|global_asm|\{)|\b(?:global_)?asm!\s*\(|\b_mm\d*_\w+\s*\(|\b_addcarry")
NOT_LIBRARY = {"tests", "test", "benches", "bench", "examples", "fuzz", "tools", "target", ".git", "xtask"}


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True).stdout.strip()


def dirty(crate):
    return git(ROOT / CRATES[crate]["dir"], "status", "--porcelain")


def hand_x86(repo):
    """Library source files with x86 intrinsics or assembly."""
    files = (f for f in repo.rglob("*.rs") if not NOT_LIBRARY & set(f.relative_to(repo).parts[:-1]) and f.name != "build.rs")
    return [str(f.relative_to(repo)) for f in files if X86.search(re.sub(r"//.*", "", f.read_text(encoding="utf-8", errors="replace")))]


def packages(crate):
    """Every package name the repository of a crate defines, tools and tests left out."""
    names, entry = {crate}, CRATES[crate]
    repo = ROOT / entry["dir"] if entry["dir"] else None
    for f in repo.rglob("Cargo.toml") if repo else ():
        if not NOT_LIBRARY & set(f.relative_to(repo).parts[:-1]):
            try:
                names.add(tomllib.loads(f.read_text())["package"]["name"])
            except (KeyError, tomllib.TOMLDecodeError):  # a workspace, or a template
                pass
    return names


def others(split):
    """{package: crate} for everything the other split defines."""
    return {p: c for c, e in CRATES.items() if e["split"] != split for p in packages(c)}


def problems():
    out = []

    def one(item):
        crate, e = item
        if not e["dir"]:
            return []
        repo = ROOT / e["dir"]
        if not (repo / ".git").exists():
            return [f"{crate}: no checkout"]
        bad = []
        if git(repo, "rev-parse", "HEAD") != e["commit"]:
            bad.append(f"{crate}: not at the pinned commit")
        if dirty(crate):
            bad.append(f"{crate}: the checkout has changes")
        found = hand_x86(repo)
        if bool(found) != e["hand_x86"]:
            bad.append(f"{crate}: hand_x86 is {e['hand_x86']}, but the source says {found[:3]}")
        return bad

    with ThreadPoolExecutor(4) as pool:
        for bad in pool.map(one, CRATES.items()):
            out += bad
    seen = {}
    for crate, e in CRATES.items():
        for key in {e["repo"].lower().removesuffix(".git")} | {p.lower().replace("_", "-") for p in packages(crate)}:
            if seen.setdefault(key, e["split"]) != e["split"]:
                out.append(f"{crate}: {key} is in both splits")
    for name, w in WORKLOADS.items():
        if CRATES[w["crate"]]["split"] != w["split"]:
            out.append(f"workload {name}: {w['crate']} belongs to the other split")
    return out


def fetch():
    for crate, e in CRATES.items():
        if e["dir"] and not (ROOT / e["dir"]).exists():
            repo = ROOT / e["dir"]
            repo.mkdir(parents=True)
            git(repo, "init", "-q")
            git(repo, "remote", "add", "origin", e["repo"])
            git(repo, "fetch", "-q", "--depth", "1", "origin", e["commit"])
            git(repo, "checkout", "-q", "FETCH_HEAD")
            print("fetched", crate)


def main(argv):
    if argv == ["fetch"]:
        fetch()
    elif argv != ["check"]:
        raise SystemExit(__doc__)
    bad = problems()
    for split in SPLITS:
        mine = [e for e in CRATES.values() if e["split"] == split]
        print(f"{split}: {len(mine)} crates, {sum(bool(e['dir']) for e in mine)} with a checkout, {sum(bool(e['hand_x86']) for e in mine)} with x86 code by hand, "
              f"{sum(w['split'] == split for w in WORKLOADS.values())} workloads over {len({w['crate'] for w in WORKLOADS.values() if w['split'] == split})} crates")
    print("\n".join(bad) or "no problems")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
