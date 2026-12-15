"""GR report: rows, the paired comparison, the falsifier, the reading of the rule and the mechanism checks."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from identity_revision import p2_gr_report as report  # noqa: E402

HOUSES = [f"procthor10k-0.1.2-train-{n:05d}" for n in range(6)]


def job(house: str, *, idf1: float, node_f1: float, records: float = 1.4) -> dict:
    return {"episode_id": house, "seed": 7,
            "first_paper": {"report": {"node_prf1": {"node_f1": node_f1},
                                       "identity_continuity": {"identity_continuity": 0.3},
                                       "missing_residual_rate": {"missing_residual_rate": 0.2},
                                       "false_retract_rate": {"false_retract_rate": 0.05},
                                       "retrieval_success": {"retrieval_success": None}}},
            "analysis": {"idf1": {"idf1": idf1}, "b_cubed": {"precision": 0.8, "recall": 0.6},
                         "history_continuity": {"hc10": 0.4, "hc_end": 0.5},
                         "fragmentation": {"records_per_instance_mean": records, "extra_lineages": 9, "instances_in_memory": 30,
                                           "births_by_subtype": {"F1": 1, "F2": 6, "F3": 20}},
                         "conflation": {"records": 4, "minority_evidence_share": 0.1}}}


def rows(gain_og: float, gain_rg: float, node_og: float = 0.01, node_rg: float = 0.0) -> list[dict]:
    out = []
    for n, house in enumerate(HOUSES):
        base = 0.40 + 0.01 * n
        out.append(report.job_row(job(house, idf1=base, node_f1=0.60), arm="frozen"))
        out.append(report.job_row(job(house, idf1=base + gain_og, node_f1=0.60 + node_og, records=1.1), arm="O-G"))
        out.append(report.job_row(job(house, idf1=base + gain_rg, node_f1=0.60 + node_rg, records=1.2), arm="R-G"))
    return out


class Rows(unittest.TestCase):
    def test_a_row_holds_the_registered_metrics_and_counts(self):
        row = report.job_row(job(HOUSES[0], idf1=0.4, node_f1=0.6), arm="O-G")
        self.assertEqual(set(row["metrics"]), set(report.METRICS))
        self.assertEqual(row["metrics"]["records_per_instance"], 1.4)
        self.assertEqual(row["counts"], {"births_F1": 1, "births_F2": 6, "births_F3": 20, "extra_lineages": 9,
                                         "instances_in_memory": 30, "conflated_records": 4})
        with self.assertRaisesRegex(report.P2GrReportError, "arm_unknown"):
            report.job_row(job(HOUSES[0], idf1=0.4, node_f1=0.6), arm="B1")


class Reads(unittest.TestCase):
    def test_the_comparison_is_paired_by_house_and_signed_towards_the_arm(self):
        found = report.comparison(rows(0.05, 0.02), metric="idf1", arm="O-G", control="frozen")
        self.assertAlmostEqual(found["mean_advantage"], 0.05)
        self.assertAlmostEqual(found["lower_bound_one_sided"], 0.05)
        self.assertEqual(found["houses"], len(HOUSES))
        lower = report.comparison(rows(0.05, 0.02), metric="records_per_instance", arm="O-G", control="frozen")
        self.assertAlmostEqual(lower["mean_advantage"], 0.3)  # fewer records per instance favours the arm

    def test_a_metric_undefined_in_any_arm_excludes_the_house(self):
        nowhere = report.comparison(rows(0.05, 0.02), metric="retrieval_success", arm="O-G", control="frozen")
        self.assertEqual((nowhere["houses"], nowhere["mean_advantage"]), (0, None))
        data = rows(0.05, 0.02)
        data[2]["metrics"]["idf1"] = None  # the R-G row of the first house
        found = report.comparison(data, metric="idf1", arm="O-G", control="frozen")
        self.assertEqual((found["houses"], found["excluded_houses"]), (len(HOUSES) - 1, [HOUSES[0]]))

    def test_the_falsifier_closes_on_a_small_idf1_gain_or_a_node_f1_not_above_frozen(self):
        self.assertEqual(report.falsifier(rows(0.05, 0.02))["closes"], False)
        self.assertEqual(report.falsifier(rows(0.03, 0.02))["reasons"], ["idf1_gain_below_minimum"])
        self.assertEqual(report.falsifier(rows(0.05, 0.02, node_og=0.0))["reasons"], ["node_f1_not_above_frozen"])

    def test_the_rule_is_usable_at_half_the_ceiling_without_a_node_f1_loss(self):
        self.assertEqual(report.rule_reading(rows(0.06, 0.04))["reading"], "usable")
        self.assertAlmostEqual(report.rule_reading(rows(0.06, 0.04))["share_of_ceiling"], 2 / 3)
        self.assertEqual(report.rule_reading(rows(0.06, 0.02))["reading"], "short")
        self.assertEqual(report.rule_reading(rows(0.06, 0.04, node_rg=-0.01))["reading"], "short")
        self.assertIsNone(report.rule_reading(rows(0.0, 0.01))["share_of_ceiling"])

    def test_evaluate_reports_every_comparison_and_the_totals(self):
        found = report.evaluate(rows(0.05, 0.02))
        self.assertEqual(list(found["comparisons"]), ["O-G - frozen", "R-G - frozen", "R-G - O-G"])
        self.assertEqual(found["totals"]["R-G"]["births_F2"], 6 * len(HOUSES))
        with self.assertRaisesRegex(report.P2GrReportError, "arms_differ"):
            report.evaluate([r for r in rows(0.05, 0.02) if r["arm"] != "R-G"])


class Checks(unittest.TestCase):
    def summaries(self, joins_failed: int = 0, passed: bool = True) -> dict:
        one = {"checks_passed": passed, "counts": {"joins": 100, "joins_failed": joins_failed}}
        return {"O-G": [one] * 3, "R-G": [{"checks_passed": True, "counts": {"joins": 0, "joins_failed": 0}}] * 3}

    def check(self, **changes) -> dict:
        options = dict(cache_summaries=self.summaries(), control_identical=True,
                       pairs={"frozen": 1000, "O-G": 5, "R-G": 600}, runs_done={"frozen": 3, "O-G": 3, "R-G": 3}, houses=3)
        options.update(changes)
        return report.mechanism_checks(**options)

    def test_all_five_pass(self):
        found = self.check()
        self.assertTrue(found["passed"])
        self.assertAlmostEqual(found["checks"]["residual_pairs_share"]["value"], 0.005)

    def test_each_check_fails_on_its_own(self):
        self.assertFalse(self.check(cache_summaries=self.summaries(passed=False))["checks"]["cache_checks"]["passed"])
        self.assertFalse(self.check(control_identical=None)["checks"]["control_reproduced"]["passed"])
        self.assertFalse(self.check(cache_summaries=self.summaries(joins_failed=2))["checks"]["joins_failed_share"]["passed"])
        self.assertFalse(self.check(pairs={"frozen": 1000, "O-G": 11})["checks"]["residual_pairs_share"]["passed"])
        self.assertFalse(self.check(runs_done={"frozen": 3, "O-G": 2, "R-G": 3})["checks"]["runs_complete"]["passed"])
        self.assertFalse(self.check(runs_done={"frozen": 3, "O-G": 2, "R-G": 3})["passed"])

    def test_same_object_pairs_counts_in_scope_labels_per_frame(self):
        labels = {"d1|fragment:0000": "Sofa|1|1", "d1|fragment:0001": "Sofa|1|1", "d1|fragment:0002": "Sofa|1|1",
                  "d2|fragment:0000": "Sofa|1|1", "d1|fragment:0003": None,
                  "d1|fragment:0004": "wall|1|0.00|0.00|1.00|0.00", "d1|fragment:0005": "wall|1|0.00|0.00|1.00|0.00"}
        self.assertEqual(report.same_object_pairs(labels), 3)


if __name__ == "__main__":
    unittest.main()
