"""P2-03a-P pilot houses, rows and rule (``identity_revision.p2_03p_pilot``) on synthetic data.  The bootstrap runs 400
draws here for speed; the registered 10,000 draws are checked as a constant."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_03p_pilot as pilot  # noqa: E402

HOUSES = [f"procthor10k-0.1.2-train-{n:05d}" for n in range(20)]


def rows(*, expanded_gain: float, frozen_gain: float, noise: float = 0.002, undefined: tuple = ()) -> list[dict]:
    """One row per (arm, scope, house); MS-P = F-P + gain, released = F-P + 0.01, plus small noise."""

    rng = np.random.default_rng(3)
    out = []
    for house in HOUSES:
        base = {"frozen": 0.80 + 0.05 * rng.random(), "expanded": 0.70 + 0.05 * rng.random()}
        for arm in pilot.ARMS:
            for scope in pilot.SCOPES:
                gain = {"expanded": expanded_gain, "frozen": frozen_gain}[scope]
                shift = {"MS-P": gain, "F-P": 0.0, "released": 0.01}[arm]
                metrics = {name: base[scope] + shift + noise * rng.normal() for name in pilot.METRICS}
                if (arm, scope, house) in undefined:
                    metrics["node_f1"] = None
                out.append({"arm": arm, "scope": scope, "episode_id": house, "seed": pilot.SEED, "metrics": metrics})
    return out


def audit_job(arm: str, scope: str, *, seed: int = 7) -> dict:
    analysis = {"idf1": {"idf1": 0.8}, "b_cubed": {"precision": 0.9, "recall": 0.7},
                "history_continuity": {"hc10": 0.5, "hc_end": None}}
    report = {"node_prf1": {"node_f1": 0.84, "node_precision": 0.88, "node_recall": 0.80},
              "identity_continuity": {"identity_continuity": 0.2}, "missing_residual_rate": {"missing_residual_rate": 0.1},
              "false_retract_rate": {"false_retract_rate": 0.0}, "retrieval_success": {"retrieval_success": None}}
    small = {"small_only": {"active": 7, "dormant": 2}, "with_small_evidence": {}, "entities": {}, "small_only_total": 9}
    return {"arm": arm, "scope": scope, "episode_id": HOUSES[0], "seed": seed,
            "first_paper": {"report": report, "final_memory_digest": "m", "trajectory_sha256": "t"},
            "diagnostics": {"frozen": {"analysis": analysis}, "expanded": {"analysis": analysis}, "small_only_entities": small}}


class Houses(unittest.TestCase):
    def test_item_2_from_the_manifest_order(self):
        manifest = [f"h{i:03d}" for i in range(300)]
        succeeded = [h for i, h in enumerate(manifest) if i % 5]  # positions 0, 5, 10, ... failed
        lists = pilot.house_lists(manifest, list(reversed(succeeded)))  # order comes from the manifest
        self.assertEqual(lists["training"][:3], ["h001", "h002", "h003"])
        self.assertEqual(len(lists["training"]) + len(lists["evaluation"]), 60)
        self.assertEqual(lists["evaluation"][-1], "h074")  # the 60th succeeded episode
        self.assertEqual(lists["selection"], ["h241", "h242", "h243", "h244", "h246", "h247", "h248", "h249", "h251", "h252"])

    def test_too_few_selection_houses_is_refused(self):
        manifest = [f"h{i:03d}" for i in range(300)]
        with self.assertRaisesRegex(pilot.P2PilotError, "too_few_selection_houses"):
            pilot.house_lists(manifest, manifest[:245])
        with self.assertRaisesRegex(pilot.P2PilotError, "outside_the_manifest"):
            pilot.house_lists(manifest, ["elsewhere"])


class Decide(unittest.TestCase):
    def test_boundaries_on_points(self):
        self.assertEqual(pilot.decide(0.001, -0.01), "go")
        self.assertEqual(pilot.decide(0.001, 0.02), "go")
        self.assertEqual(pilot.decide(0.001, -0.0100001), "undecided")
        self.assertEqual(pilot.decide(0.001, -0.03), "undecided")
        self.assertEqual(pilot.decide(0.001, -0.0300001), "stop")
        self.assertEqual(pilot.decide(0.0, 0.05), "stop")
        self.assertEqual(pilot.decide(-0.01, 0.0), "stop")
        self.assertEqual(pilot.decide(None, 0.0), "invalid")
        self.assertEqual(pilot.decide(0.05, None), "invalid")


class Rows(unittest.TestCase):
    def test_pilot_row_adds_precision_recall_and_small_only_by_state(self):
        row = pilot.pilot_row(audit_job("MS-P", "expanded"))
        self.assertEqual((row["metrics"]["node_precision"], row["metrics"]["node_recall"]), (0.88, 0.80))
        self.assertEqual(row["metrics"]["small_only_entities"], 9)
        self.assertEqual(row["small_only_by_state"], {"active": 7, "dormant": 2})
        self.assertEqual(set(row["metrics"]), set(pilot.METRICS))

    def test_other_arms_or_seeds_are_refused(self):
        with self.assertRaisesRegex(pilot.P2PilotError, "row_arm_unknown"):
            pilot.pilot_row(audit_job("MS", "expanded"))
        with self.assertRaisesRegex(pilot.P2PilotError, "row_seed_not_7"):
            pilot.pilot_row(audit_job("F-P", "frozen", seed=19))


class Constants(unittest.TestCase):
    def test_registered_bootstrap_and_rule(self):
        self.assertEqual(pilot.BOOTSTRAP, {"iterations": 10000, "seed": 20261205, "confidence_one_sided": 0.95})
        self.assertEqual((pilot.GO_DELTA_A2, pilot.STOP_DELTA_A2, pilot.DELTA_A1_ABOVE), (-0.01, -0.03, 0.0))
        self.assertEqual((pilot.SEED, pilot.COMPARISON), (7, ("MS-P", "F-P")))


@mock.patch.dict(pilot.BOOTSTRAP, {"iterations": 400})
class Evaluate(unittest.TestCase):
    def test_go_with_an_expanded_gain_and_no_frozen_loss(self):
        out = pilot.evaluate(rows(expanded_gain=0.05, frozen_gain=-0.002), houses=HOUSES)
        a1, a2 = out["delta_a1"], out["delta_a2"]
        self.assertEqual(out["decision"], "go")
        self.assertAlmostEqual(a1["mean"], 0.05, delta=0.003)
        self.assertLessEqual(a1["lower_bound_one_sided"], a1["mean"])
        self.assertLessEqual(a1["mean"], a1["upper_bound_one_sided"])
        self.assertGreater(a1["lower_bound_one_sided"], 0.04)
        self.assertEqual((a2["arm"], a2["control"], a2["houses"]), ("MS-P", "F-P", 20))
        reported = out["reported"]["expanded"]["node_f1"]
        self.assertEqual(set(reported), {"MS-P-F-P", "F-P-released", "MS-P-released"})
        self.assertAlmostEqual(reported["F-P-released"]["mean"], -0.01, delta=0.003)
        self.assertEqual(set(out["means"]["frozen"]["node_f1"]), set(pilot.ARMS))

    def test_undecided_and_stop(self):
        self.assertEqual(pilot.evaluate(rows(expanded_gain=0.05, frozen_gain=-0.02), houses=HOUSES)["decision"], "undecided")
        self.assertEqual(pilot.evaluate(rows(expanded_gain=0.05, frozen_gain=-0.05), houses=HOUSES)["decision"], "stop")
        self.assertEqual(pilot.evaluate(rows(expanded_gain=-0.01, frozen_gain=0.0), houses=HOUSES)["decision"], "stop")

    def test_one_exclusion_list_over_the_three_runs(self):
        undefined = (("released", "frozen", HOUSES[3]),)
        out = pilot.evaluate(rows(expanded_gain=0.05, frozen_gain=0.0, undefined=undefined), houses=HOUSES)
        self.assertEqual(out["exclusions"]["frozen"]["node_f1"], [HOUSES[3]])
        self.assertEqual(out["delta_a2"]["houses"], 19)  # the MS-P - F-P comparison drops the house too
        self.assertEqual(out["delta_a1"]["houses"], 20)

    def test_not_evaluable_is_invalid(self):
        undefined = tuple(("F-P", "frozen", h) for h in HOUSES[1:])
        out = pilot.evaluate(rows(expanded_gain=0.05, frozen_gain=0.0, undefined=undefined), houses=HOUSES)
        self.assertFalse(out["delta_a2"]["evaluable"])
        self.assertEqual(out["decision"], "invalid")

    def test_missing_or_duplicate_rows_are_refused(self):
        full = rows(expanded_gain=0.05, frozen_gain=0.0)
        with self.assertRaisesRegex(pilot.P2PilotError, "rows_missing:1"):
            pilot.evaluate(full[1:], houses=HOUSES)
        with self.assertRaisesRegex(pilot.P2PilotError, "row_duplicate"):
            pilot.evaluate(full + full[:1], houses=HOUSES)
        with self.assertRaisesRegex(pilot.P2PilotError, "row_outside_the_pilot"):
            pilot.evaluate(full + [{**full[0], "episode_id": "elsewhere"}], houses=HOUSES)


if __name__ == "__main__":
    unittest.main()
