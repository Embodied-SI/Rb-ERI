"""P2-03a rule A1/A2 (D-225-P3 item 7) on synthetic rows.  The bootstrap runs 400 draws here for speed; the
registered 10,000 draws are checked as a constant."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_03_rule as rule  # noqa: E402

HOUSES = [f"procthor10k-0.1.2-train-{n:05d}" for n in range(12)]


def rows(*, expanded_gain: float, frozen_gain: float, noise: float = 0.005, undefined: tuple = ()) -> list[dict]:
    """One row per (arm, scope, house, seed); MS = frozen + gain, MS-F = frozen + gain / 2, plus small noise."""

    rng = np.random.default_rng(1)
    out = []
    for house in HOUSES:
        base = {"frozen": 0.80 + 0.05 * rng.random(), "expanded": 0.70 + 0.05 * rng.random()}
        for seed in rule.SEEDS:
            for arm in rule.ARMS:
                for scope in rule.SCOPES:
                    gain = {"expanded": expanded_gain, "frozen": frozen_gain}[scope]
                    shift = {"MS": gain, "MS-F": gain / 2, "frozen": 0.0}[arm]
                    value = base[scope] + shift + noise * rng.normal()
                    metrics = {name: value for name in rule.METRICS}
                    if (arm, scope, house, seed) in undefined:
                        metrics["node_f1"] = None
                    out.append({"arm": arm, "scope": scope, "episode_id": house, "seed": seed, "metrics": metrics})
    return out


@mock.patch.dict(rule.BOOTSTRAP, {"iterations": 400})
class Rule(unittest.TestCase):
    def test_registered_bootstrap(self):
        self.assertEqual(rule.BOOTSTRAP["seed"], 20261205)
        self.assertEqual(rule.BOOTSTRAP["confidence_one_sided"], 0.95)

    def test_passes_with_an_expanded_gain_and_no_frozen_loss(self):
        out = rule.evaluate(rows(expanded_gain=0.05, frozen_gain=-0.002), expected_houses=len(HOUSES))
        a1, a2 = out["criteria"]
        self.assertTrue(a1["passed"], a1["gate"])
        self.assertTrue(a2["passed"], a2["gate"])
        self.assertLess(a2["gate"]["lower_bound_two_level"], 0.0)  # non-inferior, not superior
        self.assertTrue(out["passed"])
        self.assertIn("MS-MS-F", out["reported"]["expanded"]["idf1"])

    def test_a2_fails_on_a_frozen_scope_loss(self):
        out = rule.evaluate(rows(expanded_gain=0.05, frozen_gain=-0.05), expected_houses=len(HOUSES))
        self.assertTrue(out["criteria"][0]["passed"])
        self.assertFalse(out["criteria"][1]["passed"])
        self.assertFalse(out["passed"])

    def test_a1_fails_without_a_gain(self):
        out = rule.evaluate(rows(expanded_gain=0.0, frozen_gain=0.0), expected_houses=len(HOUSES))
        self.assertFalse(out["criteria"][0]["passed"])
        self.assertFalse(out["passed"])

    def test_one_exclusion_list_over_all_fifteen_runs(self):
        undefined = {("MS-F", "expanded", HOUSES[3], 31)}
        out = rule.evaluate(rows(expanded_gain=0.05, frozen_gain=0.0, undefined=undefined), expected_houses=len(HOUSES))
        self.assertEqual(out["exclusions"]["expanded"]["node_f1"], [HOUSES[3]])
        self.assertEqual(out["exclusions"]["frozen"]["node_f1"], [])
        self.assertEqual(out["criteria"][0]["gate"]["houses"], len(HOUSES) - 1)  # MS - frozen loses the house too

    def test_refuses_incomplete_or_duplicated_rows(self):
        full = rows(expanded_gain=0.05, frozen_gain=0.0)
        with self.assertRaisesRegex(rule.P2RuleError, "runs_missing"):
            rule.evaluate([r for r in full if not (r["arm"] == "MS" and r["seed"] == 59 and r["episode_id"] == HOUSES[0])],
                          expected_houses=len(HOUSES))
        with self.assertRaisesRegex(rule.P2RuleError, "row_duplicate"):
            rule.evaluate(full + full[:1], expected_houses=len(HOUSES))
        with self.assertRaisesRegex(rule.P2RuleError, "houses_12_not_43"):
            rule.evaluate(full, expected_houses=43)
        with self.assertRaisesRegex(rule.P2RuleError, "row_arm_or_seed_unknown"):
            rule.evaluate(full + [{**full[0], "seed": 8}], expected_houses=len(HOUSES))


def audit_job(arm: str, scope: str, *, node_f1: float, digest: str = "m1") -> dict:
    analysis = {"idf1": {"idf1": 0.8}, "b_cubed": {"precision": 0.9, "recall": 0.7},
                "history_continuity": {"hc10": 0.5, "hc_end": None}}
    report = {"node_prf1": {"node_f1": node_f1}, "identity_continuity": {"identity_continuity": 0.2},
              "missing_residual_rate": {"missing_residual_rate": 0.1}, "false_retract_rate": {"false_retract_rate": 0.0},
              "retrieval_success": {"retrieval_success": None}}
    return {"arm": arm, "scope": scope, "episode_id": "h1", "seed": 7,
            "first_paper": {"report": report, "final_memory_digest": digest, "trajectory_sha256": "t1"},
            "diagnostics": {"frozen": {"analysis": analysis}, "expanded": {"analysis": {**analysis, "idf1": {"idf1": 0.6}}},
                            "small_only_entities": {"small_only_total": 3}}}


class Rows(unittest.TestCase):
    def test_rule_row_reads_the_jobs_own_scope(self):
        row = rule.rule_row(audit_job("MS", "expanded", node_f1=0.7))
        self.assertEqual(row["metrics"]["idf1"], 0.6)
        self.assertEqual(row["metrics"]["node_f1"], 0.7)
        self.assertIsNone(row["metrics"]["retrieval_success"])
        self.assertEqual(row["metrics"]["small_only_entities"], 3)
        self.assertEqual(rule.rule_row(audit_job("MS", "frozen", node_f1=0.7))["metrics"]["idf1"], 0.8)

    def test_scope_consistency(self):
        same = [rule.rule_row(audit_job("MS", s, node_f1=0.7)) for s in rule.SCOPES]
        self.assertTrue(rule.scope_consistency(same)["identical"])
        moved = [rule.rule_row(audit_job("MS", "frozen", node_f1=0.7)),
                 rule.rule_row(audit_job("MS", "expanded", node_f1=0.7, digest="m2"))]
        self.assertEqual(rule.scope_consistency(moved)["differing"], ["MS:h1:7"])
        self.assertEqual(rule.scope_consistency(same[:1])["incomplete"], ["MS:h1:7"])


if __name__ == "__main__":
    unittest.main()
