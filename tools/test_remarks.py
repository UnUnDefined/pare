"""Parser regressions for saved diagnostics from Rust and LLVM."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from remarks import parse_remarks


class Remarks(unittest.TestCase):
    def parse(self, *lines):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "build.log"
            path.write_text("\n".join(lines), encoding="utf-8")
            return parse_remarks(path)

    def test_cargo_notes(self):
        msg = "vectorized loop (vectorization width: 16, interleaved count: 4)"
        events = self.parse(
            "   Compiling loops v0.1.0",
            f"\x1b[1mnote\x1b[0m: /my project/src/lib.rs:28:11 loop-vectorize (success): {msg}",
            "note: src/lib.rs:38:12 loop-vectorize (analysis): loop not vectorized: Early exit loop",
            "note: src/lib.rs:38:12 loop-vectorize (missed): loop not vectorized",
            "note: src/lib.rs:38:12 loop-vectorize (success): interleaved loop (interleaved count: 2)",
        )
        self.assertEqual(
            events[0],
            {
                "file": "/my project/src/lib.rs",
                "line": 28,
                "column": 11,
                "message": msg,
                "status": "vectorized",
            },
        )
        self.assertEqual(
            [e["status"] for e in events[1:]], ["analysis", "missed", "analysis"]
        )

    def test_json_lines(self):
        diagnostic = {
            "$message_type": "diagnostic",
            "message": r"C:\src\lib.rs:12:0 loop-vectorize (missed): loop not vectorized",
            "level": "note",
        }
        cargo = {"reason": "compiler-message", "message": diagnostic}
        events = self.parse(json.dumps(diagnostic), json.dumps(cargo))
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0], events[1])
        self.assertEqual(events[0]["file"], r"C:\src\lib.rs")
        self.assertEqual(events[0]["column"], 0)

    def test_llvm(self):
        events = self.parse(
            "remark: src/lib.rs:28:11: vectorized loop (vectorization width: 16, interleaved count: 4)",
            "remark: src/lib.rs:12:9: loop not vectorized: cannot prove it is safe to reorder floating-point operations",
            "remark: src/lib.rs:38:12: loop not vectorized",
        )
        self.assertEqual(
            [e["status"] for e in events], ["vectorized", "analysis", "missed"]
        )

    def test_ignore_unrelated_and_unlocated_messages(self):
        self.assertEqual(
            self.parse(
                "note: src/lib.rs:13:1 inline (missed): not inlined",
                "note: src/lib.rs:0:0 loop-vectorize (success): vectorized loop",
                "remark: src/lib.rs:13:1: not inlined",
                "warning: src/lib.rs:13:1 loop-vectorize (success): vectorized loop",
                "{broken JSON",
                '{"reason":"compiler-message","message":null}',
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
