#!/usr/bin/env python3
"""Compile every Python file and import every module under tools/.

Catches a deleted or renamed module that something still imports. Needs the
packages in the README, but no AnTT checkout, no network and no Rust build.
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("tools", "benchmarks", "proof")
IMPORT = "import importlib, sys; importlib.import_module(sys.argv[1])"


def sources(*folders):
    for folder in folders:
        for path in sorted((ROOT / folder).rglob("*.py")):
            if "target" not in path.relative_to(ROOT).parts:
                yield path


class Imports(unittest.TestCase):
    def test_syntax(self):
        for path in sources(*FOLDERS):
            with self.subTest(path=str(path.relative_to(ROOT))):
                compile(path.read_text(encoding="utf-8"), str(path), "exec")

    def test_modules(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "tools"), PYTHONDONTWRITEBYTECODE="1")

        def load(path):
            # A fresh process each time, so one module cannot hide another's missing import.
            parts = path.relative_to(ROOT / "tools").with_suffix("").parts
            name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            run = subprocess.run([sys.executable, "-B", "-c", IMPORT, name], cwd=ROOT, env=env,
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
            return name, run

        paths = [p for p in sources("tools") if p != Path(__file__).resolve()]
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            for name, run in pool.map(load, paths):
                with self.subTest(module=name):
                    self.assertEqual(run.returncode, 0, run.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
