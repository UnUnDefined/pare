"""Verify matched-case aggregation, normalized deltas and chart filtering."""

import csv
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import scheduled_chart as chart
import synth_chart


class ScheduleReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, cases):
        with (self.root / "summary.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(synth_chart.COLUMNS)
            for n, offset, ratios in cases:
                for mode, speed in zip(chart.MODES, ratios):
                    writer.writerow(
                        (
                            "foo<&>",
                            n,
                            offset,
                            0,
                            mode,
                            mode,
                            speed,
                            11,
                            12,
                            "win" if n and speed >= 1.1 else "unconfirmed",
                            "test",
                        )
                    )

    def test_ratios_by_matched_case_before_median(self):
        self.write(
            [
                (16, 0, [0.5, 1.0, 1.0, 2.0]),
                (16, 4, [4.0, 2.0, 4.0, 2.0]),
                (16, 8, [3.0]),  # Missing its counterparts, remains in raw table.
                (7, 4, [1.0, 1.0, 1.0, 1.0]),
            ]
        )
        chart.render(self.root)
        with (self.root / "comparison.csv").open() as f:
            small, large, pooled = csv.DictReader(f)
        self.assertEqual(
            [r["elements"] for r in [small, large, pooled]], ["7", "16", "all"]
        )
        self.assertEqual(large["cases"], "2")
        self.assertEqual(large["rattle_compact_wins"], "1")
        self.assertEqual(large["rattle_compact_median"], "2.25")
        self.assertEqual(large["rattle_scheduled_median"], "1.5")
        # Median of 1/.5 and 2/4 is 1.25. Dividing the two medians gives 2/3.
        self.assertEqual(large["rattle_scheduled_vs_rattle_compact"], "1.25")
        self.assertEqual(pooled["hybrid_vs_rattle_compact"], "1.0")
        self.assertEqual(pooled["compact_wins"], "2")
        self.assertEqual(pooled["cases"], "3")
        svg = ET.parse(self.root / "comparison.svg")
        cells = svg.findall(".//{*}g")
        self.assertEqual(len(cells), 12)
        self.assertTrue(all(c.get("data-matched") == "yes" for c in cells))
        self.assertEqual(sum(not c.get("data-size") for c in cells), 4)
        page = (self.root / "comparison.html").read_text()
        self.assertEqual(page.count("<tr data-fn="), 13)
        self.assertIn("PARTIAL COVERAGE", page)
        self.assertIn("foo&lt;&amp;&gt;", page)
        self.assertIn("+25.0%", page)

    def test_run_metadata_and_empty_case(self):
        self.write([(0, 0, [1.5] * 4)])
        (self.root / "run.json").write_text(
            json.dumps({"quick": True, "tiny_limit": 9})
        )
        chart.render(self.root)
        synth_chart.render(self.root)
        for name in ("comparison", "performance"):
            page = (self.root / (name + ".html")).read_text()
            self.assertIn("below 9 elements", page)
            self.assertIn("smoke test", page.lower())
            self.assertIn("Scheduled Rattle", page)
        with (self.root / "comparison.csv").open() as f:
            self.assertEqual(next(csv.DictReader(f))["hybrid_wins"], "0")

    def test_no_match_and_duplicate(self):
        for cases in [[(1, 0, [1.0] * 3)], [(1, 0, [1.0] * 4)] * 2]:
            self.write(cases)
            with self.assertRaises(ValueError):
                chart.render(self.root)


if __name__ == "__main__":
    unittest.main()
