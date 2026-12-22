"""The structural view of one loop: control flow, induction, bound, memory and exits."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pare_tv import flow, llvm, region

SCAN = b"""
target triple = "x86_64-unknown-linux-gnu"
define i64 @scan(ptr %p, i64 %n, i8 %x) {
start:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %done, label %body
body:
  %i = phi i64 [ 0, %start ], [ %next, %latch ]
  %at = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %at, align 1
  %hit = icmp eq i8 %b, %x
  br i1 %hit, label %done, label %latch
latch:
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %body, label %done
done:
  %r = phi i64 [ 0, %start ], [ %i, %body ], [ %n, %latch ]
  ret i64 %r
}
"""


class LoopTests(unittest.TestCase):
    def read(self, ir):
        fn = llvm.Function(self.enterContext(llvm.module(ir)), "scan")
        return fn, flow.CFG(fn)

    def test_scan(self):
        fn, cfg = self.read(SCAN)
        loop, = cfg.loops()
        self.assertEqual((loop.header, loop.pre, loop.latches), ("body", "start", ["latch"]))
        self.assertEqual(set(loop.blocks), {"body", "latch"})
        iv, = flow.inductions(cfg, loop)
        self.assertEqual((iv.init.num, iv.step), (0, 1))
        (block, value, pred, bound), = flow.exits(cfg, loop, iv)
        self.assertEqual((block, pred), ("latch", "ult"))
        self.assertIs(value, iv.updates["latch"])
        self.assertEqual(bound.op, "param")

    def test_region_agrees(self):
        fn, cfg = self.read(SCAN)
        loop, = cfg.loops()
        r = region.Region(fn, "body")
        self.assertEqual((r.pre, r.order, [r.latch]), (loop.pre, loop.blocks, loop.latches))
        self.assertEqual(([v.op for v in r.loads], r.stores), (["load"], []))
        self.assertEqual((r.early, r.normal, r.split), ({"body": "done"}, "done", False))

    def test_second_entry_is_no_loop(self):
        # `latch` is reachable without the header, so neither block dominates the cycle.
        fn, cfg = self.read(SCAN.replace(b"label %done, label %body\nbody", b"label %latch, label %body\nbody")
                            .replace(b"  %next = add nuw i64 %i, 1", b"  %j = phi i64 [ 0, %start ], [ %i, %body ]\n"
                                     b"  %next = add nuw i64 %j, 1")
                            .replace(b"[ 0, %start ], [ %i, %body ], [ %n", b"[ %i, %body ], [ %n"))
        self.assertEqual(cfg.loops(), [])
        with self.assertRaises(llvm.Reject):
            region.Region(fn, "body")


if __name__ == "__main__":
    unittest.main()
