"""Check matching, aggregation and exact measurements in the comparison report."""

import csv
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import compact_chart as chart


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, cases):
        with (self.root / "summary.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(chart.COLUMNS)
            for fn, mode, offset, speed in cases:
                writer.writerow(
                    (
                        fn,
                        32,
                        offset,
                        0,
                        mode,
                        mode,
                        speed,
                        11,
                        12,
                        "win" if speed >= 1.1 else "unconfirmed",
                        "test",
                    )
                )

    def test_pooled_values_compare_identical_layouts(self):
        self.write(
            [
                (fn, m, 0, ratio)
                for fn, ratio in [("first", 0.8), ("last", 1.4)]
                for m in chart.MODES
            ]
            + [("first", "rattle", 4, 2.0), ("unused", "dispatch", 0, 4.5)]
        )
        chart.render(self.root)
        svg = ET.parse(self.root / "comparison.svg")
        groups = svg.findall(".//{*}g")
        pooled = [cell for cell in groups if cell.get("data-matched") == "yes"]
        self.assertEqual(len(pooled), 3)
        for cell in pooled:
            self.assertEqual(cell.find("{*}text").text, "1.10×")
        first = next(
            cell
            for cell in groups
            if cell.get("data-fn") == "first" and cell.get("data-mode") == "rattle"
        )
        self.assertEqual(first.find("{*}text").text, "1.40×")
        page = (self.root / "comparison.html").read_text()
        self.assertEqual(page.count("<tr data-fn="), 7)
        self.assertNotIn("unused", page)
        self.assertIn("PARTIAL COVERAGE", page)

    def test_bad_data(self):
        rows = [("filter", mode, 0, 1.1) for mode in chart.MODES]
        for cases in [rows[:-1], rows + rows, [("f", "compact", 0, float("nan"))]]:
            self.write(cases)
            with self.assertRaises(ValueError):
                chart.render(self.root)


if __name__ == "__main__":
    unittest.main()
