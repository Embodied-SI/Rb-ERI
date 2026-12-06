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


if __name__ == "__main__":
    unittest.main()
