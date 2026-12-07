"""The SAM 2.1 C-B1 gate reader (``ops/p2/p2_03b_gate_sam2.py``) on fixture jobs in a temporary directory.

58 fake P2-dev episodes; each has a T_B1-b ceiling job and a P2-02i observe job whose ``p2_job.json`` carries every
registered metric.  T_B1 minus frozen IDF1 is +0.10 (pass) or +0.05 (fail) with a small per-house spread.  CPU only.
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_03b_gate_sam2 as gate  # noqa: E402
from identity_revision import p2_03_rule as rule  # noqa: E402

common = gate.common
EPISODES = {f"procthor10k-0.1.2-train-{n:05d}": 100 for n in range(58)}


def p2_job(*, arm: str, phase: str, episode: str, idf1: float, node_f1: float, edits: int = 0) -> dict:
    report: dict = {}
    for block, field in rule.FIRST_PAPER_FIELDS.values():
        report.setdefault(block, {})[field] = 0.5
    report["node_prf1"] = {"node_f1": node_f1}
    analysis: dict = {}
    for block, field in rule.P2_FIELDS.values():
        analysis.setdefault(block, {})[field] = 0.5
    analysis["idf1"] = {"idf1": idf1}
    analysis["history_continuity"]["hc10"] = None  # undefined in every house: named beside the gate, not fatal
    analysis["oracle"] = {"splits": edits, "split_successors": 0, "merge_events": 0, "revivals": 0}
    observer = {"counts": {"candidates": 0}, "summary": {"arm": arm, "executed": {}},
                "journal": {"splits": edits, "merges": 0, "repairs_changing_memory": edits}}
    return {"arm": "observe" if phase == "p2_02i" else arm, "phase": phase, "front_end": "sam2", "episode_id": episode,
            "seed": 7, "types": [] if phase == "p2_02i" else ["split", "merge"], "initialisation": "b" if phase == "ceilings" else "a",
            "first_paper": {"report": report}, "analysis": analysis, "observer": observer}


class GateReader(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "out"
        common.write_json(self.out / "steps" / "checks_b1.json", {"initialisation": {"chosen": "b"}})

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write(self, gain: float, *, edited: str | None = None, missing: str | None = None) -> None:
        for n, episode in enumerate(EPISODES):
            base = 0.60 + 0.002 * n
            for arm, phase, value, leaf in (("T_B1", "ceilings", base + gain + 0.001 * (n % 3), "T_B1-b"),
                                            ("frozen", "p2_02i", base, "observe")):
                if episode == missing and arm == "T_B1":
                    continue
                folder = "ceilings" if phase == "ceilings" else "p2_02i"
                job = self.out / "jobs" / folder / "sam2" / "p2_dev" / episode / "s7" / leaf
                body = p2_job(arm=arm, phase=phase, episode=episode, idf1=value, node_f1=0.8,
                              edits=1 if (episode == edited and arm == "frozen") else 0)
                common.write_json(job / "p2_job.json", body)
                digest = hashlib.sha256((job / "p2_job.json").read_bytes()).hexdigest()
                common.write_json(job / "receipt.json", {"status": "succeeded", "outputs": {"p2_job.json": digest}})

    def run_gate(self) -> int:
        with mock.patch.object(gate.stage, "episodes", return_value=dict(EPISODES)):
            return gate.main(["--out", str(self.out), "--allow-dirty"])

    def step(self) -> dict:
        return common.load_json(self.out / "steps" / "checks_b1_sam2.json")

    def test_pass(self) -> None:
        self.write(0.10)
        self.assertEqual(self.run_gate(), 0)
        step = self.step()
        self.assertTrue(step["passed"])
        self.assertAlmostEqual(step["reading"]["mean_advantage"], 0.10 + 0.001 * sum(n % 3 for n in range(58)) / 58, places=9)
        self.assertGreater(step["reading"]["lower_bound_one_sided"], 0.0)
        self.assertEqual(step["gate"]["minimum_gain"], 0.088)
        self.assertEqual(list(step["beside_ungated"])[0], "node_f1")
        self.assertNotIn("idf1", step["beside_ungated"])
        self.assertIn("not_computed", step["beside_ungated"]["hc10"])
        self.assertIn("lower_bound_one_sided", step["beside_ungated"]["node_f1"])
        self.assertEqual(step["episodes"], 58)
        self.assertEqual(len(step["inputs"]), 58)

    def test_fail_below_the_minimum_gain(self) -> None:
        self.write(0.05)
        self.assertEqual(self.run_gate(), 3)
        self.assertFalse(self.step()["passed"])

    def test_the_minimum_gain_is_read_from_the_config(self) -> None:
        self.write(0.05)
        config = gate.load_config()
        config["gate"]["minimum_gain"] = 0.04
        with mock.patch.object(gate, "load_config", return_value=config):
            self.assertEqual(self.run_gate(), 0)

    def test_an_observe_job_with_an_edit_is_refused(self) -> None:
        self.write(0.10, edited=next(iter(EPISODES)))
        self.assertEqual(self.run_gate(), 2)
        self.assertFalse((self.out / "steps" / "checks_b1_sam2.json").exists())

    def test_a_missing_ceiling_job_is_refused(self) -> None:
        self.write(0.10, missing=list(EPISODES)[5])
        self.assertEqual(self.run_gate(), 2)
        self.assertFalse((self.out / "steps" / "checks_b1_sam2.json").exists())

    def test_another_initialisation_is_refused(self) -> None:
        self.write(0.10)
        common.write_json(self.out / "steps" / "checks_b1.json", {"initialisation": {"chosen": "a"}})
        self.assertEqual(self.run_gate(), 2)

    def test_episode_count_must_be_58(self) -> None:
        self.write(0.10)
        with mock.patch.object(gate.stage, "episodes", return_value=dict(list(EPISODES.items())[:57])):
            self.assertEqual(gate.main(["--out", str(self.out), "--allow-dirty"]), 2)

    def test_edits_free(self) -> None:
        found = gate.frozen_edits(p2_job(arm="frozen", phase="p2_02i", episode="e", idf1=0.5, node_f1=0.5))
        self.assertTrue(gate.edits_free(found))
        self.assertFalse(gate.edits_free({**found, "summary_executed": {"split": 1}}))
        self.assertFalse(gate.edits_free({**found, "arm": "T_B1"}))


if __name__ == "__main__":
    unittest.main()
