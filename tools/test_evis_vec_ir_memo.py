#!/usr/bin/env python3
"""Regression tests: evis_vec must never hang on deep diamond DAGs or empty/PHI-only inner CFG cycles."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from pare_opt_x86_ext import kernels  # noqa: E402

PLUGIN = ROOT / "target/evis/libevis.so"


def diamond_ir(depth=40):
    """Build two loops with a `depth`-deep bit-twiddling diamond DAG ending in trunc i64->i8 (Terms::ext)
    and a reduction loop (LeanTerms::low), plus an upper-bound guard (Terms::top with Given facts)."""
    body = ["  %x0 = load i64, ptr %pin, align 8"]
    for i in range(depth):
        body.append(f"  %s{i} = lshr i64 %x{i}, 1")
        body.append(f"  %x{i+1} = xor i64 %x{i}, %s{i}")
    chain = "\n".join(body)
    return f"""target triple = "x86_64-unknown-linux-gnu"

define void @diamond_lanes(ptr noalias %in, ptr noalias %out, i64 %n) {{
entry:
  %ok = icmp ugt i64 %n, 0
  br i1 %ok, label %loop, label %done
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %pin = getelementptr inbounds i64, ptr %in, i64 %i
{chain}
  %guard = icmp ult i64 %x{depth}, 1000000
  %sel = select i1 %guard, i64 %x{depth}, i64 0
  %b = trunc i64 %sel to i8
  %pout = getelementptr inbounds i8, ptr %out, i64 %i
  store i8 %b, ptr %pout, align 1
  %next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret void
}}

define i8 @diamond_reduce(ptr noalias %in, i64 %n) {{
entry:
  %ok = icmp ugt i64 %n, 0
  br i1 %ok, label %loop, label %done
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i8 [ 0, %entry ], [ %acc2, %loop ]
  %pin = getelementptr inbounds i64, ptr %in, i64 %i
{chain}
  %b = trunc i64 %x{depth} to i8
  %acc2 = xor i8 %acc, %b
  %next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  %res = phi i8 [ 0, %entry ], [ %acc2, %loop ]
  ret i8 %res
}}
"""


def empty_cycle_ir():
    """Irreducible / empty-block inner cycle inside a loop: PHIs + unconditional branch only.
    Without Executed/Work limit checks on block terminators, walkers spin forever in arrive()/walk()."""
    return """target triple = "x86_64-unknown-linux-gnu"

define void @empty_inner_cycle(ptr noalias %p, i64 %n, i1 %flag) {
entry:
  %ok = icmp ugt i64 %n, 0
  br i1 %ok, label %header, label %done
header:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  br i1 %flag, label %cycA, label %latch
cycA:
  %a = phi i64 [ %i, %header ], [ %b, %cycB ]
  br label %cycB
cycB:
  %b = phi i64 [ %a, %cycA ]
  br i1 %flag, label %cycA, label %latch
latch:
  %val = phi i64 [ %i, %header ], [ %b, %cycB ]
  %gep = getelementptr inbounds i64, ptr %p, i64 %i
  store i64 %val, ptr %gep, align 8
  %next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %header, label %done
done:
  ret void
}
"""


class VecHangGuards(unittest.TestCase):
    def _survey(self, ir_text, timeout_s=10.0):
        self.assertTrue(PLUGIN.exists(), f"missing {PLUGIN}")
        opt = kernels.LLVM / "opt"
        self.assertTrue(opt.exists(), f"missing {opt}")
        d = Path(tempfile.mkdtemp(prefix="evis-hang-test-"))
        try:
            ll = d / "in.ll"
            ll.write_text(ir_text)
            survey = d / "survey"
            env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_"))}
            env["EVIS_SURVEY"] = str(survey)
            env["EVIS_CONTRACT_OUT"] = str(d / "contracts")
            env["EVIS_SURVEY_ENGINES"] = "vec"
            t0 = time.monotonic()
            r = subprocess.run(
                [str(opt), f"-load-pass-plugin={PLUGIN}", "-passes=default<O3>", "-disable-output", str(ll)],
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            dt = time.monotonic() - t0
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertLess(dt, timeout_s, f"survey took {dt:.2f}s")
            return dt
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_40_deep_diamond_dag_completes_fast(self):
        dt = self._survey(diamond_ir(40))
        print(f"40-deep diamond DAG surveyed in {dt:.3f}s", flush=True)

    def test_empty_block_inner_cycle_completes_fast(self):
        dt = self._survey(empty_cycle_ir())
        print(f"empty-block inner cycle surveyed in {dt:.3f}s", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
