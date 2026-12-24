#!/usr/bin/env python3
"""Draws every README visual, dark and light, and the offline dashboard.

    cd tools && python3 -m pare_visuals.render --input pare_visuals/sample_metrics.json --out-dir ../docs/assets/preview

`--input` can be given more than once or with several files: later ones go on top of earlier ones, lists are merged by name. So a file that only
says {"soundness": {"checks": [{"name": "poison and undef", "value": 0}]}} changes that one number. `--kernel` picks the kernel of the
wired diagram.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "pare_visuals"

from . import bench_bars, dashboard, hero_arch, layout_grain, proof_wire, soundness_matrix  # noqa: E402
from .metrics import load  # noqa: E402

VISUALS = {"pare_hero": hero_arch.draw, "pare_speedups": bench_bars.draw, "pare_proof_wire": proof_wire.draw,
           "pare_soundness": soundness_matrix.draw, "pare_layout_ci": layout_grain.draw}


def render(metrics, kernel=None):
    """{file name: text} of everything"""
    out = {f"{name}_{theme}.svg": draw(metrics, theme, **({"kernel": kernel} if name == "pare_proof_wire" else {}))
           for name, draw in VISUALS.items() for theme in ("dark", "light")}
    out["showcase_dashboard.html"] = dashboard.page(metrics)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", nargs="+", action="extend", required=True, metavar="JSON")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--kernel", help="id of a kernel in the metrics, the first one if not given")
    a = p.parse_args(argv)
    files = render(load(a.input), a.kernel)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (a.out_dir / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"{a.out_dir / name}  {len(text.encode()) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
