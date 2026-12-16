"""L-G-c: calibrated threshold, its pre-run check and the cache arm (Section 13 of the L-G registration)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "ops" / "p2", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import p2_gr  # noqa: E402
from identity_revision import p2_gr_grouping as gr  # noqa: E402
from identity_revision import p2_gr_report as gr_report  # noqa: E402
from identity_revision import p2_lg_head as head  # noqa: E402
from identity_revision import p2_lg_pairs as lp  # noqa: E402


class Threshold(unittest.TestCase):
    def test_calibrated_threshold_is_w_over_one_plus_w(self):
        self.assertAlmostEqual(lp.calibrated_threshold(1.0), 0.5)
        self.assertAlmostEqual(lp.calibrated_threshold(40.72795862015323), 0.976035, places=6)
        with self.assertRaises(lp.P2LgPairsError):
            lp.calibrated_threshold(0.0)

    def test_linkage_threshold_changes_the_groups(self):
        ids, pairs = ["a", "b", "c"], [("a", "b"), ("a", "c"), ("b", "c")]
        p = [0.99, 0.6, 0.6]
        self.assertEqual(lp.average_linkage(ids, pairs, p), [["a", "b", "c"]])
        self.assertEqual(lp.average_linkage(ids, pairs, p, threshold=0.976), [["a", "b"]])

    def test_arms(self):
        self.assertEqual(gr.LEARNED_ARMS, ("L-G", "L-G-c"))
        self.assertEqual(p2_gr.LEARNED_ARMS, gr.LEARNED_ARMS)
        self.assertIn("L-G-c", p2_gr.ARMS)
        self.assertIn("L-G-c", gr_report.ROW_ARMS)


class Calibration(unittest.TestCase):
    def counts(self, grouped: int, grouped_positives: int) -> dict:
        return {"rates": {"all": {"precision": grouped_positives / grouped, "recall": 0.5}}}

    def test_passes_at_half_and_above_the_reference(self):
        found = head.calibration(self.counts(10, 6), threshold=0.976, reference=self.counts(10, 3))
        self.assertTrue(found["passed"])
        self.assertAlmostEqual(found["precision_at_0.5"], 0.3)

    def test_fails_below_half_or_not_above_the_reference(self):
        self.assertFalse(head.calibration(self.counts(10, 4), threshold=0.976, reference=self.counts(10, 3))["passed"])
        self.assertFalse(head.calibration(self.counts(10, 6), threshold=0.976, reference=self.counts(10, 6))["passed"])


if __name__ == "__main__":
    unittest.main()
