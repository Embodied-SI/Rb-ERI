"""P2-03b checks, rules and reported quantities (DECISIONS P2-03b-P items 8, 11 and 12).  CPU only."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_03b_report as report  # noqa: E402

BASE = {"node_f1": 0.80, "idf1": 0.60, "b3_precision": 0.90, "b3_recall": 0.70, "hc10": 0.20, "hc_end": 0.25,
        "identity_continuity": 0.2, "missing_residual_rate": 0.1, "false_retract_rate": 0.05, "retrieval_success": 0.5}


def row(arm: str, house: int, seed: int, *, shift: dict | None = None, hc=(10, 2), counts=None) -> dict:
    jitter = 0.001 * ((house * 7 + seed) % 5)
    metrics = {name: value + jitter + (shift or {}).get(name, 0.0) for name, value in BASE.items()}
    return {"arm": arm, "front_end": "instance", "episode_id": f"h{house:02d}", "seed": seed, "metrics": metrics,
            "hc_counts": {"events": hc[0], "kept10": hc[1], "kept_end": hc[1]}, "counts": counts or {}}


def table(shifts: dict, *, houses: int = 4, seeds=report.SEEDS) -> list:
    return [row(arm, h, s, shift=shift) for arm, shift in shifts.items() for h in range(houses) for s in seeds]


class Rows(unittest.TestCase):
    def test_job_row_reads_the_audit_report_and_the_analysis(self) -> None:
        job = {"front_end": "instance", "episode_id": "ep", "seed": 7,
               "first_paper": {"report": {"node_prf1": {"node_f1": 0.8}, "identity_continuity": {"identity_continuity": 0.2},
                                          "missing_residual_rate": {"missing_residual_rate": 0.1},
                                          "false_retract_rate": {"false_retract_rate": 0.0},
                                          "retrieval_success": {"retrieval_success": None}}},
               "analysis": {"idf1": {"idf1": 0.7}, "b_cubed": {"precision": 0.9, "recall": 0.6},
                            "history_continuity": {"events": 3, "kept10": 1, "kept_end": 2, "hc10": 1 / 3, "hc_end": 2 / 3}},
               "observer": {"counts": {"successor_false_retracts": 2}}}
        out = report.job_row(job, arm="B1")
        self.assertEqual(out["metrics"]["idf1"], 0.7)
        self.assertIsNone(out["metrics"]["retrieval_success"])
        self.assertEqual(out["hc_counts"], {"events": 3, "kept10": 1, "kept_end": 2})
        self.assertEqual(out["counts"]["successor_false_retracts"], 2)
        with self.assertRaises(report.P2ReportError):
            report.job_row(job, arm="MS")


class DevChecks(unittest.TestCase):
    def test_c_b1(self) -> None:
        good = table({"T_B1": {"idf1": 0.08}, "frozen": {}}, houses=6, seeds=(7,))
        self.assertTrue(report.check_c_b1(good)["passed"])
        weak = table({"T_B1": {"idf1": 0.03}, "frozen": {}}, houses=6, seeds=(7,))
        self.assertFalse(report.check_c_b1(weak)["passed"])

    def test_c_hc_and_equal_events(self) -> None:
        rows = [row("T_HC", h, 7, hc=(10, 5)) for h in range(5)] + [row("T_B1", h, 7, hc=(10, 2)) for h in range(5)]
        check = report.check_c_hc(rows)
        self.assertEqual(check["events"], 50)
        self.assertAlmostEqual(check["reading"]["difference"]["point"], 0.3)
        self.assertTrue(check["passed"])
        rows[0] = row("T_HC", 0, 7, hc=(9, 5))
        with self.assertRaises(report.P2ReportError):
            report.check_c_hc(rows)

    def test_initialisation_choice(self) -> None:
        a = [row("T_B1", h, 7, counts={"successor_false_retracts": 3}) for h in range(3)]
        b = [row("T_B1", h, 7, shift={"idf1": -0.004}, counts={"successor_false_retracts": 1}) for h in range(3)]
        self.assertEqual(report.initialisation_choice(a, b)["chosen"], "b")
        worse = [row("T_B1", h, 7, shift={"node_f1": -0.006}, counts={"successor_false_retracts": 1}) for h in range(3)]
        self.assertEqual(report.initialisation_choice(a, worse)["chosen"], "a")
        same = [row("T_B1", h, 7, counts={"successor_false_retracts": 3}) for h in range(3)]
        self.assertEqual(report.initialisation_choice(a, same)["chosen"], "a")


class ValidationRules(unittest.TestCase):
    def test_fixed_sequence(self) -> None:
        rows = table({"frozen": {}, "OG": {"idf1": 0.10}, "B1": {"idf1": 0.06},
                      "B1_HC": {"idf1": 0.06, "hc10": 0.15}})
        out = report.evaluate_rules(rows, expected_houses=4)
        self.assertTrue(out["r_b1"]["passed"])
        self.assertAlmostEqual(out["r_b1"]["criteria"][0]["needed_point"], 0.05)
        self.assertTrue(out["r_hc"]["evaluated"])
        self.assertTrue(out["r_hc"]["passed"])
        self.assertIn("B1_HC-B1", out["reported"]["hc10"])

    def test_r_hc_waits_for_r_b1_and_og_share_binds(self) -> None:
        rows = table({"frozen": {}, "OG": {"idf1": 0.20}, "B1": {"idf1": 0.06}, "B1_HC": {"hc10": 0.2}})
        out = report.evaluate_rules(rows, expected_houses=4)
        self.assertFalse(out["r_b1"]["criteria"][0]["passed"])  # 0.06 < half of 0.20
        self.assertFalse(out["r_hc"]["evaluated"])
        self.assertEqual(out["r_hc"]["criteria"], [])
        with self.assertRaises(report.P2ReportError):
            report.evaluate_rules(rows, expected_houses=43)


class Reported(unittest.TestCase):
    def test_sam2_column_uses_one_seed(self) -> None:
        rows = table({"frozen": {}, "B1": {"idf1": 0.02}}, houses=5, seeds=(7,))
        out = report.sam2_column(rows)
        self.assertAlmostEqual(out["comparisons"]["idf1"]["B1-frozen"]["mean_advantage"], 0.02)

    def test_amortization_per_type(self) -> None:
        candidates = [{"tick": 10, "candidates": [{"candidate_id": "a", "type": "split"}, {"candidate_id": "b", "type": "merge"},
                                                 {"candidate_id": "c", "type": "merge"}]}]
        labels = [{"tick": 10, "labels": {"a": {"positive": True}, "b": {"positive": False}, "c": {"positive": True}}}]
        decisions = [{"tick": 10, "accepted": ["a", "b"]}]
        out = report.amortization(candidates, labels, decisions)
        self.assertEqual(out["split"], {"accepted": 1, "disagree": 0, "false_accept": 0, "missed_positive": 0,
                                        "positives": 1, "rows": 1})
        self.assertEqual((out["merge"]["false_accept"], out["merge"]["missed_positive"]), (1, 1))
        self.assertEqual(report.sum_counts([{"x": 1, "y": {"z": 2}}, {"x": 3}]), {"x": 4, "y:z": 2})


if __name__ == "__main__":
    unittest.main()
