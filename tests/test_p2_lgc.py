"""L-G-c: calibrated threshold, its pre-run check, the cache arm and the report (Section 13 of the L-G registration)."""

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
from identity_revision import p2_lgc_report as report  # noqa: E402
from test_p2_gr_report import HOUSES, job  # noqa: E402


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
        self.assertEqual(gr.LEARNED_ARMS[:2], ("L-G", "L-G-c"))
        self.assertEqual(gr.CALIBRATED_ARM, "L-G-c")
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


def rows(node_c: float, idf1_c: float) -> list[dict]:
    out = []
    for n, house in enumerate(HOUSES):
        base = 0.40 + 0.01 * n
        for arm, gain, node in (("frozen", 0.0, 0.0), ("R-G", 0.066, 0.06), ("O-G", 0.142, 0.07), ("L-G", 0.124, 0.07),
                                ("L-G-c", 0.124 + idf1_c, 0.07 + node_c)):
            out.append(gr_report.job_row(job(house, idf1=base + gain, node_f1=0.6 + node), arm=arm))
    return out


class Report(unittest.TestCase):
    def test_carried_when_node_f1_rises_and_idf1_within_tolerance(self):
        found = report.evaluate(rows(0.01, -0.005))
        d = found["decision"]
        self.assertEqual(d["carried_to_confirmation"], "L-G-c")
        self.assertAlmostEqual(d["node_f1_gain"], 0.01)
        self.assertFalse(d["falsifier"]["closes"])
        self.assertIn("L-G-c - L-G", found["comparisons"])

    def test_l_g_kept_when_idf1_falls_too_far(self):
        d = report.evaluate(rows(0.01, -0.02))["decision"]
        self.assertEqual(d["carried_to_confirmation"], "L-G")
        self.assertFalse(d["falsifier"]["closes"])

    def test_falsifier_closes_when_node_f1_does_not_rise(self):
        d = report.evaluate(rows(0.0, 0.0))["decision"]
        self.assertEqual(d["carried_to_confirmation"], "L-G")
        self.assertTrue(d["falsifier"]["closes"])

    def test_mechanism_checks(self):
        w = 40.72795862015323
        summary = {"head": {"sha256": "h7", "group_min_probability": lp.calibrated_threshold(w)}, "checks_passed": True,
                   "counts": {"joins": 99, "joins_failed": 1}}
        runs = {arm: 58 for arm in report.ARMS}
        ok = report.mechanism_checks(pre_run={"passed": True}, head_sha256="h7", head_pos_weight=w,
                                     cache_summaries=[summary] * 58, runs_done=runs)
        self.assertTrue(ok["passed"], ok)
        half = {**summary, "head": {"sha256": "h7", "group_min_probability": 0.5}}
        wrong = report.mechanism_checks(pre_run={"passed": True}, head_sha256="h7", head_pos_weight=w,
                                        cache_summaries=[half] * 58, runs_done=runs)
        self.assertFalse(wrong["checks"]["threshold"]["passed"])
        short = report.mechanism_checks(pre_run=None, head_sha256=None, head_pos_weight=None,
                                        cache_summaries=[summary] * 58, runs_done={**runs, "L-G-c": 57})
        self.assertFalse(short["checks"]["pre_run"]["passed"])
        self.assertFalse(short["checks"]["threshold"]["passed"])
        self.assertFalse(short["checks"]["runs_complete"]["passed"])


if __name__ == "__main__":
    unittest.main()
