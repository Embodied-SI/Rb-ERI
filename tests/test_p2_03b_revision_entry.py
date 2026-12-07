"""The revision entry (``ops/p2/p2_03b_revision.py``) on fixture jobs in a temporary directory.

58 fake SAM 2.1 P2-dev episodes.  Each has the three job sets of the round (T_B1 archived, T_B1 revivable, OG
archived), a P2-02i observe job (the frozen row) and the step files the entry depends on.  T_B1 (archived) minus
frozen IDF1 is +0.10 (pass) or +0.05 (fail) against the registered SAM 2.1 line of +0.088.  CPU only.
"""
from __future__ import annotations

import argparse
import copy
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

import p2_03b_revision as entry  # noqa: E402
from identity_revision import p2_03_rule as rule  # noqa: E402

common = entry.common
EPISODES = {f"procthor10k-0.1.2-train-{n:05d}": 100 for n in range(58)}
SETS = {"archived": ("T_B1", "T_B1-b-archived", "archived"), "revivable": ("T_B1", "T_B1-b-revivable", "revivable"),
        "og": ("OG", "OG-b-archived", "archived")}


def p2_job(*, arm: str, episode: str, idf1: float, variant: str | None) -> dict:
    report: dict = {}
    for block, field in rule.FIRST_PAPER_FIELDS.values():
        report.setdefault(block, {})[field] = 0.5
    analysis: dict = {}
    for block, field in rule.P2_FIELDS.values():
        analysis.setdefault(block, {})[field] = 0.5
    analysis["idf1"] = {"idf1": idf1}
    analysis["oracle"] = {"splits": 0, "split_successors": 0, "merge_events": 0, "revivals": 0}
    body = {"arm": arm, "phase": "p2_02i" if arm == "observe" else "revision", "front_end": "sam2", "episode_id": episode,
            "seed": 7, "types": [] if arm == "observe" else ["split", "merge"], "initialisation": "a" if arm == "observe" else "b",
            "first_paper": {"report": report}, "analysis": analysis,
            "observer": {"counts": {}, "summary": {"arm": arm, "executed": {}},
                         "journal": {"splits": 0, "merges": 0, "repairs_changing_memory": 0}}}
    if variant is not None:
        body["revision"] = {"variant": variant}
    return body


class Entry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "out"
        common.write_json(self.out / "steps" / "checks_b1.json", {"initialisation": {"chosen": "b"}})
        common.write_json(self.out / "steps" / "p2_02i_sam2.json", {"s1": {"s1_mode": "apart_only"}})
        common.write_json(self.out / "steps" / "checks_b1_sam2.json",
                          {"passed": False, "code": {"commit": "0009a57"},
                           "reading": {"mean_advantage": 0.02, "lower_bound_one_sided": 0.014}})
        self.config = common.load_json(entry.CONFIG_PATH)
        self.ruled = copy.deepcopy(self.config)
        self.ruled["primary_front_end_ruling"] = "DECISIONS, a ruling named by the test"
        self.unruled = copy.deepcopy(self.config)
        self.unruled["primary_front_end_ruling"] = None

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write_job(self, folder: Path, body: dict) -> None:
        common.write_json(folder / "p2_job.json", body)
        digest = hashlib.sha256((folder / "p2_job.json").read_bytes()).hexdigest()
        common.write_json(folder / "receipt.json", {"status": "succeeded", "outputs": {"p2_job.json": digest}})

    def write(self, gain: float, *, skip: str | None = None, wrong_variant: bool = False) -> None:
        for n, episode in enumerate(EPISODES):
            base = 0.60 + 0.002 * n
            root = self.out / "jobs"
            self.write_job(root / "p2_02i" / "sam2" / "p2_dev" / episode / "s7" / "observe",
                           p2_job(arm="observe", episode=episode, idf1=base, variant=None))
            for name, (arm, leaf, variant) in SETS.items():
                if name == skip:
                    continue
                value = base + {"archived": gain, "revivable": gain - 0.02, "og": gain + 0.05}[name] + 0.001 * (n % 3)
                stored = "revivable" if (wrong_variant and name == "archived") else variant
                self.write_job(root / "revision" / "sam2" / "p2_dev" / episode / "s7" / leaf,
                               p2_job(arm=arm, episode=episode, idf1=value, variant=stored))

    def run_entry(self, argv: list[str], *, config: dict | None = None) -> int:
        with mock.patch.object(entry.stage, "episodes", return_value=dict(EPISODES)), \
                mock.patch.object(entry, "load_config", return_value=config or self.ruled):
            return entry.main([*argv, "--front-end", "sam2", "--out", str(self.out), "--allow-dirty"])

    def step(self) -> dict:
        return common.load_json(self.out / "steps" / "revision_gate_sam2.json")

    def test_config_is_the_registered_one(self) -> None:
        config = entry.load_config()
        self.assertEqual(config["gates"]["instance"]["minimum_gain"], 0.05)
        self.assertEqual(config["gates"]["sam2"]["minimum_gain"], 0.088)
        self.assertIn("Ruling on 2026-12-08", config["primary_front_end_ruling"])   # ruled before any reading
        for front, line in (("instance", 0.04), ("sam2", 0.08)):         # a moved line is refused
            moved = copy.deepcopy(config)
            moved["gates"][front]["minimum_gain"] = line
            with mock.patch.object(common, "load_json", side_effect=lambda path, moved=moved: (
                    moved if Path(path) == entry.CONFIG_PATH else self.original_load(path))):
                with self.assertRaises(common.EntryRefusal):
                    entry.load_config()

    original_load = staticmethod(common.load_json)

    def test_readers_refuse_before_the_primary_front_end_ruling(self) -> None:
        self.write(0.10)
        self.assertEqual(self.run_entry(["gate"], config=self.unruled), 2)
        self.assertEqual(self.run_entry(["d-b1", "--variant", "archived"], config=self.unruled), 2)
        self.assertFalse((self.out / "steps" / "revision_gate_sam2.json").exists())

    def test_pass_and_what_is_reported_beside_the_gate(self) -> None:
        self.write(0.10)
        self.assertEqual(self.run_entry(["gate"]), 0)
        step = self.step()
        self.assertTrue(step["passed"])
        self.assertEqual((step["gate_variant"], step["gate"]["minimum_gain"], step["episodes"]), ("archived", 0.088, 58))
        self.assertAlmostEqual(step["reading"]["mean_advantage"], 0.10 + 0.001 * sum(n % 3 for n in range(58)) / 58, places=9)
        beside = step["reported_not_gating"]
        self.assertAlmostEqual(beside["revivable"]["reading"]["mean_advantage"], step["reading"]["mean_advantage"] - 0.02, places=9)
        self.assertFalse(beside["revivable"]["at_or_above_the_line"])   # +0.081 on the reported variant; it gates nothing
        self.assertAlmostEqual(beside["og_archived"]["T_B1-OG:idf1"]["mean_advantage"], -0.05, places=9)
        self.assertIn("OG-frozen:node_f1", beside["og_archived"])
        self.assertEqual(beside["registered_ceiling"], {"step": "checks_b1_sam2", "code": {"commit": "0009a57"},
                                                        "mean_advantage": 0.02, "lower_bound_one_sided": 0.014, "passed": False})
        self.assertEqual(sorted(step["inputs"]), ["archived", "og", "revivable"])
        self.assertEqual(len(step["inputs"]["og"]), 58)

    def test_fail_below_the_registered_line(self) -> None:
        self.write(0.05)
        self.assertEqual(self.run_entry(["gate"]), 3)
        self.assertFalse(self.step()["passed"])

    def test_the_round_is_read_once(self) -> None:
        for skip in ("revivable", "og"):                                # the gate variant alone is not read
            with self.subTest(skip=skip):
                self.tearDown()
                self.setUp()
                self.write(0.10, skip=skip)
                self.assertEqual(self.run_entry(["gate"]), 2)
                self.assertFalse((self.out / "steps" / "revision_gate_sam2.json").exists())

    def test_a_job_of_another_variant_is_refused(self) -> None:
        self.write(0.10, wrong_variant=True)
        self.assertEqual(self.run_entry(["gate"]), 2)

    def test_another_initialisation_is_refused(self) -> None:
        self.write(0.10)
        common.write_json(self.out / "steps" / "checks_b1.json", {"initialisation": {"chosen": "a"}})
        self.assertEqual(self.run_entry(["gate"]), 2)

    def test_job_specs(self) -> None:
        args = argparse.Namespace(data_root="/data", out=str(self.out), frozen_root="/frozen", allow_dirty=True, p2_02_out=None)
        one = {**self.config, "episodes": {"instance": 60, "sam2": 1}}
        with mock.patch.object(entry.stage, "episodes", return_value={"procthor10k-0.1.2-train-00003": 100}):
            ctx = entry.stage.context(args)
            sets = entry.job_sets(ctx, one, "sam2")
            with self.assertRaises(common.EntryRefusal):                # OG runs under the archived rule only
                entry.revision_jobs(ctx, one, "sam2", arm="OG", variant="revivable")
            with self.assertRaises(common.EntryRefusal):                # 1 episode, not the registered 58
                entry.job_sets(ctx, self.config, "sam2")
        (archived,), (revivable,), (og,) = sets["archived"], sets["revivable"], sets["og"]
        self.assertEqual(archived["job_id"], "revision/sam2/p2_dev/procthor10k-0.1.2-train-00003/s7/T_B1-b-archived")
        self.assertEqual((archived["revision"], archived["arm"], archived["s1_mode"], archived["initialisation"]),
                         ({"variant": "archived"}, "T_B1", "apart_only", "b"))
        self.assertTrue(archived["label_rows"] and archived["side_file"])
        self.assertEqual(revivable["revision"], {"variant": "revivable"})
        self.assertTrue(revivable["out"].replace("\\", "/").endswith("/T_B1-b-revivable"))
        self.assertEqual((og["arm"], og["revision"], og["side_file"], og["label_rows"]), ("OG", {"variant": "archived"}, None, False))
        self.assertTrue(all("/jobs/revision/" in job["out"].replace("\\", "/") for job in (archived, revivable, og)))


if __name__ == "__main__":
    unittest.main()
