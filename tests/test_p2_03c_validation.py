"""The validation rules R-A and R-B1 of the learned CR heads (``identity_revision.p2_03c_validation``; DECISIONS,
P2-S3 supplement of 2026-12-10, item S7), on synthetic rows of 43 houses and five seeds.  CPU only.

The bootstrap runs with 200 draws here; the registered 10,000 are checked as a constant.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import test_p2_03b_report as fixture  # noqa: E402  (row, table)
from identity_revision import p2_03b_report as report  # noqa: E402
from identity_revision import p2_03c_validation as rules  # noqa: E402

CONFIG = PROJECT_ROOT / "configs" / "p2" / "p2_03c_heads.json"


def rows(*, cr: dict, no_fg: dict | None = None, t_cr: dict | None = None, og: dict | None = None, houses: int = 43) -> list:
    """Every arm at every house and seed; each arm's metrics are the frozen ones plus its shift."""

    shifts = {"frozen": {}, "CR": cr, "CR_noFG": no_fg or {"idf1": 0.03}, "T_CR": t_cr or {"idf1": 0.08},
              "OG": og or {"idf1": 0.20}}
    return fixture.table(shifts, houses=houses)


def criteria(reading: dict) -> dict:
    return {item["name"]: item["passed"] for item in reading["r_a"]["criteria"] + reading["r_b1"]["criteria"]}


class Rules(unittest.TestCase):
    def setUp(self) -> None:
        patch = mock.patch.dict(report.BOOTSTRAP, {"iterations": 200})
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_config_states_the_registered_constants(self) -> None:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        with mock.patch.dict(report.BOOTSTRAP, {"iterations": 10000}):
            rules.validate_protocol(config)
            self.assertEqual(config["validation"]["bootstrap"], {"iterations": 10000, "seed": 20261205,
                                                                 "confidence_one_sided": 0.95})
            changed = {**config, "validation": {**config["validation"], "houses": 42}}
            with self.assertRaisesRegex(rules.P2ValidationError, "p2_03c_validation_config_differs:houses"):
                rules.validate_protocol(changed)
        self.assertEqual((rules.ARMS, rules.SEEDS, rules.HOUSES, rules.SHARE, rules.GUARD_LOWER_BOUND),
                         (("frozen", "CR", "CR_noFG", "T_CR", "OG"), (7, 19, 31, 43, 59), 43, 0.5, -0.02))
        self.assertEqual([(spec["metric"], spec["arm"], spec["control"], spec["kind"]) for spec in rules.R_A],
                         [("idf1", "CR", "frozen", "superiority"), ("node_f1", "CR", "frozen", "non_inferiority"),
                          ("b3_recall", "CR", "T_CR", "non_inferiority")])
        self.assertEqual([(spec["metric"], spec["arm"], spec["control"], spec.get("share_of")) for spec in rules.R_B1],
                         [("idf1", "CR", "frozen", "OG"), ("node_f1", "CR", "frozen", None)])

    def test_both_rules_pass(self) -> None:
        reading = rules.evaluate(rows(cr={"idf1": 0.10}))                     # T-CR +0.08, OG +0.20
        self.assertEqual((reading["claim"]["r_a"], reading["claim"]["r_b1"]), ("pass", "pass"))
        self.assertEqual(reading["claim"]["allowed"], "Learned SPLIT and MERGE recover at least half of the oracle bound")
        self.assertTrue(all(criteria(reading).values()))
        needed = {item["name"]: item.get("needed_point") for item in reading["r_a"]["criteria"] + reading["r_b1"]["criteria"]}
        self.assertAlmostEqual(needed["R-A IDF1"], 0.04)
        self.assertAlmostEqual(needed["R-B1 IDF1"], 0.10)                     # exactly half of OG - frozen passes
        self.assertAlmostEqual(reading["shares"]["of_T_CR"], 1.25)
        self.assertAlmostEqual(reading["shares"]["of_OG"], 0.5)
        self.assertEqual((reading["houses"], reading["seeds"], reading["r_b1"]["evaluated"]), (43, [7, 19, 31, 43, 59], True))
        self.assertEqual(sorted(reading["reported"]), sorted(report.METRICS))
        self.assertEqual(sorted(reading["reported"]["idf1"]), sorted(f"{arm}-{control}" for arm, control in rules.REPORTED))
        self.assertAlmostEqual(reading["reported"]["idf1"]["CR-CR_noFG"]["mean_advantage"], 0.07)

    def test_half_of_the_public_ceiling_but_not_of_the_oracle_bound(self) -> None:
        reading = rules.evaluate(rows(cr={"idf1": 0.05}))
        self.assertEqual((reading["claim"]["r_a"], reading["claim"]["r_b1"]), ("pass", "fail"))
        self.assertIn("half-of-oracle line is reported as not met", reading["claim"]["allowed"])
        self.assertEqual(criteria(reading), {"R-A IDF1": True, "R-A node F1": True, "R-A B3 recall": True,
                                             "R-B1 IDF1": False, "R-B1 node F1": True})
        self.assertAlmostEqual(reading["shares"]["of_OG"], 0.25)

    def test_r_b1_is_not_read_when_r_a_fails(self) -> None:
        for shift, failing in (({"idf1": 0.03}, "R-A IDF1"),                               # below half of T-CR - frozen
                               ({"idf1": 0.10, "node_f1": -0.03}, "R-A node F1"),            # the node F1 guard
                               ({"idf1": 0.10, "b3_recall": -0.03}, "R-A B3 recall"),        # the recall guard against T-CR
                               ({"idf1": -0.01}, "R-A IDF1")):                               # below the frozen memory
            reading = rules.evaluate(rows(cr=shift))
            self.assertEqual((reading["claim"]["r_a"], reading["claim"]["r_b1"]), ("fail", "not_read"), shift)
            self.assertEqual(reading["claim"]["allowed"],
                             "Negative result for the learned arm; the ceilings T-CR and OG are reported")
            self.assertEqual((reading["r_b1"], criteria(reading)[failing]),
                             ({"criteria": [], "evaluated": False, "passed": False}, False))
            self.assertEqual(len(reading["reported"]["idf1"]), len(rules.REPORTED))   # the ceilings are still reported

    def test_the_recall_guard_is_read_against_the_public_ceiling(self) -> None:
        # CR loses 0.03 of recall against the frozen memory, T-CR loses the same: the guard, CR - T_CR, holds
        reading = rules.evaluate(rows(cr={"idf1": 0.10, "b3_recall": -0.03}, t_cr={"idf1": 0.08, "b3_recall": -0.03}))
        self.assertTrue(criteria(reading)["R-A B3 recall"])
        self.assertEqual(reading["claim"]["r_a"], "pass")

    def test_an_idf1_gain_that_is_not_stable_over_seeds_does_not_pass(self) -> None:
        table = rows(cr={"idf1": 0.10})
        for row in table:                                                    # two of five seeds below the frozen memory
            if row["arm"] == "CR" and row["seed"] in (7, 19):
                row["metrics"]["idf1"] -= 0.12
        reading = rules.evaluate(table)
        gate = reading["r_a"]["criteria"][0]["gate"]
        self.assertEqual((gate["stable_82_1"], reading["claim"]["r_a"]), (False, "fail"))

    def test_one_exclusion_list_over_every_run_of_the_five_arms(self) -> None:
        table = rows(cr={"idf1": 0.10})
        for row in table:                                                    # one run of the reported arm is undefined
            if row["arm"] == "CR_noFG" and row["episode_id"] == "h03" and row["seed"] == 31:
                row["metrics"]["idf1"] = None
        reading = rules.evaluate(table)
        gate = reading["r_a"]["criteria"][0]["gate"]
        self.assertEqual((gate["excluded_houses"], gate["houses"]), (["h03"], 42))
        self.assertEqual(reading["bounds"]["OG"]["excluded_houses"], ["h03"])
        self.assertEqual(reading["r_a"]["criteria"][1]["gate"]["excluded_houses"], [])   # per metric

    def test_incomplete_rows_are_refused(self) -> None:
        full = rows(cr={"idf1": 0.10})
        with self.assertRaisesRegex(rules.P2ValidationError, "houses_42_not_43"):
            rules.evaluate(rows(cr={"idf1": 0.10}, houses=42))
        with self.assertRaisesRegex(rules.P2ValidationError, "arms_differ"):
            rules.evaluate([row for row in full if row["arm"] != "OG"])
        with self.assertRaisesRegex(report.P2ReportError, "run_missing:T_CR:h00:59"):
            rules.evaluate([row for row in full if (row["arm"], row["episode_id"], row["seed"]) != ("T_CR", "h00", 59)])


if __name__ == "__main__":
    unittest.main()
