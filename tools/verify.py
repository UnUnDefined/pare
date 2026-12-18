#!/usr/bin/env python3
"""Check the post-link symbol, then optionally replay the AnTT proof."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import kernel
import proof


def replay(upstream: Path, code: bytes, core: bool, transform=None):
    checker = upstream / "antt/target/release/antt"
    if not checker.is_file():
        raise ValueError(f"Build AnTT first (expected {checker})")
    base = proof.ROOT / "target"
    base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as folder:
        directory = Path(folder)
        proof.create(directory, upstream, code)
        if transform is not None:
            transform(directory)
        # Check every project module. Checking just Lib.antt can skip children.
        result = {"checker_sha256": hashlib.sha256(checker.read_bytes()).hexdigest()}
        if core:
            # Start empty so no earlier verdicts are imported. The second kernel
            # consumes the core terms just written by the first check.
            recheck = checker.with_name("antt-core")
            cache = directory / "cache"
            cache.mkdir()
            env = dict(os.environ, ANTT_CACHE_DIR=str(cache))
            subprocess.run(
                [checker, "check", "src"],
                cwd=directory,
                env=env,
                stdout=sys.stderr,
                check=True,
            )
            subprocess.run(
                [
                    recheck,
                    "--show",
                    "Rattle.Bridge.bridge",
                    "--hashes",
                    "--allow-native-ext",
                    "nat,char,string",
                    "-j",
                    "3",
                    cache,
                ],
                cwd=directory,
                stdout=sys.stderr,
                check=True,
            )
            result["core_sha256"] = hashlib.sha256(recheck.read_bytes()).hexdigest()
        else:
            subprocess.run(
                [checker, "check", "--no-cache", "src"],
                cwd=directory,
                stdout=sys.stderr,
                check=True,
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf", type=Path, help="unstripped Cargo executable")
    parser.add_argument(
        "--rattle", type=Path, help="pinned upstream checkout with AnTT built"
    )
    parser.add_argument(
        "--core", action="store_true", help="also run the second AnTT kernel"
    )
    args = parser.parse_args()
    if args.core and not args.rattle:
        parser.error("--core requires --rattle")
    data = args.elf.read_bytes()
    found = kernel.extract(data)
    found.check()
    report = {
        "file": args.elf.name,
        "elf_sha256": hashlib.sha256(data).hexdigest(),
        "symbol": kernel.NAME.decode(),
        "offset": found.offset,
        "bytes": len(found.code),
        "kernel_sha256": kernel.DIGEST,
        "identity": "matched",
        "antt": "not run",
    }
    if args.rattle:
        report.update(replay(args.rattle.resolve(), found.code, args.core))
        report["rattle_commit"] = proof.REV
        report["antt"] = "checked assembly contract and encoding"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Verification failed: {error}")
