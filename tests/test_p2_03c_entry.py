"""The P2-03c entry (``ops/p2/p2_03c.py``) on fixture jobs in a temporary directory.

58 fake SAM 2.1 P2-dev episodes.  Each has a stored ``T_B1`` archived job of the revision round and an M1 job whose
reading is written by hand, so the pooled ``a``, the CF reading and the exit code can be stated.  CPU only.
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

import p2_03c as entry  # noqa: E402
from identity_revision import p2_03c_reading as m1  # noqa: E402

common = entry.common
EPISODES = {f"procthor10k-0.1.2-train-{n:05d}": 100 for n in range(58)}
LEAF = "T_B1-b-archived"


def reading(*, gain_f: int, gain_g: int, offered_pairs: int, offered_ticks: int = 9) -> dict:
    """One episode: class 2 holds 10 record-ticks with 100 misplaced fragments; 4 piece pairs over 10 pair-ticks, all
    ``offered_pairs`` offered at some tick, ``offered_ticks`` pair-ticks with a row; 10 CF rows, 8 positive."""

    empty = {family: 0 for family in m1.REACH_FAMILIES}
    reach = {name: {"record_ticks": 0, "misplaced": 0, "gain": dict(empty), "with_rows": dict(empty),
                    "with_positive": dict(empty)} for name in m1.CLASSES}
    reach["2"] = {"record_ticks": 10, "misplaced": 100,
                  "gain": {"F": gain_f, "F_kway": gain_f, "G": gain_g, "F+G": max(gain_f, gain_g)},
                  "with_rows": {"F": 6, "F_kway": 6, "G": 4, "F+G": 0},
                  "with_positive": {"F": 5, "F_kway": 5, "G": 3, "F+G": 6}}
    return {"schema_version": m1.SCHEMA_VERSION, "front_end": "sam2", "repair_ticks": 10, "folds": 3,
            "seal": {"last": "0" * 64, "rows": 30},
            "rows": {"F": {"rows": 10, "positive": 5}, "F_kway": {"rows": 6, "positive": 5},
                     "G": {"rows": 4, "positive": 3}, "CF": {"rows": 10, "positive": 8},
                     "CF_x": {"rows": 40, "positive": 4}},
            "reach": reach,
            "cf": {"rows": {"nested:1": 6, "nested:1|positive": 6, "touching:0": 4, "touching:0|positive": 2,
                            "apart:0": 40, "apart:0|positive": 4},
                   "scope": {"nested:1|xx": 6, "touching:0|xx": 2, "touching:0|oo": 2, "apart:0|xx": 10, "apart:0|ox": 30},
                   "pair_ticks": 10, "pair_ticks_offered": {"nested:1": offered_ticks}, "pairs": 4,
                   "pairs_by_offers": {"nested:1": offered_pairs, "": 4 - offered_pairs},
                   "pairs_by_first_offer": {"nested:1": 3, "": 1}}}


class Entry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "out"
        common.write_json(self.out / "steps" / "checks_b1.json", {"initialisation": {"chosen": "b"}})
        common.write_json(self.out / "steps" / "p2_02i_sam2.json", {"s1": {"s1_mode": "off"}})

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def folder(self, phase: str, episode: str) -> Path:
        return self.out / "jobs" / phase / "sam2" / "p2_dev" / episode / "s7" / LEAF

    def write_job(self, folder: Path, name: str, body: dict, *, commit: str = "c0ffee0") -> None:
        common.write_json(folder / name, body)
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        common.write_json(folder / "receipt.json", {"status": "succeeded", "code_commit": commit, "outputs": {name: digest}})

    def write(self, *, gain_f: int, gain_g: int, offered_pairs: int = 4, stored: bool = True, skip_m1: int = 0,
              broken: bool = False, second_commit: bool = False) -> None:
        for n, episode in enumerate(EPISODES):
            reference = self.folder("revision", episode)
            if stored:
                self.write_job(reference, "p2_job.json", {"arm": "T_B1", "episode_id": episode})
            if n < skip_m1:
                continue
            body = {"arm": "T_B1", "front_end": "sam2", "episode_id": episode, "seed": 7, "revision": {"variant": "archived"},
                    "reproduction": {"reference_job": str(reference), "final_memory_identical": True,
                                     "decisions_identical": not (broken and n == 0)},
                    "reading": reading(gain_f=gain_f, gain_g=gain_g, offered_pairs=offered_pairs)}
            self.write_job(self.folder("p2_03c_m1", episode), "m1_job.json", body,
                           commit="c0ffee1" if (second_commit and n == 0) else "c0ffee0")

    def run_entry(self, argv: list[str]) -> int:
        with mock.patch.object(entry.stage, "episodes", return_value=dict(EPISODES)):
            return entry.main([*argv, "--front-end", "sam2", "--out", str(self.out), "--allow-dirty"])

    def step(self) -> dict:
        return common.load_json(self.out / "steps" / "p2_03c_m1_sam2.json")

    def test_config_is_the_registered_one(self) -> None:
        config = entry.load_config()
        self.assertIn("Ruling on 2026-12-08: P2-03c", config["decision"])
        self.assertEqual((config["m1"]["a_min"]["sam2"], config["m1"]["cf_line_quantity"]), (0.39, "b_pair"))

    def test_report_proceeds_with_g_and_builds_cf(self) -> None:
        # a(F) = 30/100, a(F+G) = 40/100: G adds 0.10 and is included; 0.40 >= 0.39.  CF: b_pair 4/4, precision 8/10.
        self.write(gain_f=30, gain_g=40)
        self.assertEqual(self.run_entry(["m1-report"]), 0)
        body = self.step()
        rules = body["rules"]
        self.assertEqual((rules["a_f"], rules["a_f_with_g"], rules["g_included"], rules["a"], rules["proceeds"]),
                         (0.3, 0.4, True, 0.4, True))
        self.assertEqual((rules["cf"]["quantity"], rules["cf"]["recall"], rules["cf"]["precision"], rules["cf"]["built"]),
                         ("b_pair", 1.0, 0.8, True))
        self.assertEqual((rules["cf"]["b_tick"], rules["cf"]["b_first"]), (0.9, 0.75))
        (ruled,) = [v for v in body["summary"]["cf"]["variants"] if len(v["relations"]) == 3 and not v["cosine_condition"]]
        self.assertEqual((ruled["scope"]["xx"], ruled["scope"]["oo"], ruled["same_among_xx"]), (58 * 8, 58 * 2, 1.0))
        (exhaustive,) = [v for v in body["summary"]["cf"]["variants"] if len(v["relations"]) == 4 and not v["cosine_condition"]]
        self.assertEqual((exhaustive["rows"], exhaustive["precision"]), (58 * 50, 12 / 50))   # reported; no line reads it
        self.assertEqual((body["episodes"], body["jobs_commit"]), (58, "c0ffee0"))
        self.assertEqual(body["summary"]["population"], {"record_ticks": 580, "misplaced": 5800})
        self.assertEqual(body["summary"]["by_class"]["2"]["a"]["G"], 0.4)
        self.assertEqual(len(body["inputs"]), 58)

    def test_report_stops_below_the_line(self) -> None:
        # a(F) = 0.30, G adds 0.04 (not included): 0.30 < 0.39 -> exit 3.  CF: b_pair 3/4 < 0.88 -> not built.
        self.write(gain_f=30, gain_g=34, offered_pairs=3)
        self.assertEqual(self.run_entry(["m1-report"]), 3)
        rules = self.step()["rules"]
        self.assertEqual((rules["g_included"], rules["families"], rules["a"], rules["proceeds"]), (False, ["F"], 0.3, False))
        self.assertEqual((rules["cf"]["recall"], rules["cf"]["built"]), (0.75, False))

    def test_report_reads_nothing_before_every_job_is_done(self) -> None:
        self.write(gain_f=30, gain_g=40, skip_m1=1)
        self.assertEqual(self.run_entry(["m1-report"]), 2)
        self.assertFalse((self.out / "steps" / "p2_03c_m1_sam2.json").exists())

    def test_report_refuses_a_replay_that_is_not_the_stored_job_and_mixed_commits(self) -> None:
        self.write(gain_f=30, gain_g=40, broken=True)
        self.assertEqual(self.run_entry(["m1-report"]), 2)
        self.write(gain_f=30, gain_g=40, second_commit=True)
        self.assertEqual(self.run_entry(["m1-report"]), 2)

    def test_m1_refuses_until_the_stored_jobs_are_done(self) -> None:
        self.write(gain_f=30, gain_g=40, stored=False)
        with mock.patch.object(entry.stage, "run_jobs") as run_jobs:
            self.assertEqual(self.run_entry(["m1", "--frozen-root", str(self.out)]), 2)
            run_jobs.assert_not_called()

    def test_m1_job_specs_replay_the_stored_jobs(self) -> None:
        self.write(gain_f=30, gain_g=40)
        captured: dict = {}

        def run_jobs(ctx, jobs, *, step):
            captured.update({"jobs": jobs, "step": step, "script": entry.stage.JOB_SCRIPT})
            return {"complete": True}

        original = entry.stage.JOB_SCRIPT
        try:
            with mock.patch.object(entry.stage, "run_jobs", side_effect=run_jobs):
                self.assertEqual(self.run_entry(["m1", "--frozen-root", str(self.out)]), 0)
        finally:
            entry.stage.JOB_SCRIPT = original
        self.assertEqual((captured["step"], captured["script"].name), ("p2_03c_m1_sam2", "p2_03c_job.py"))
        self.assertEqual(len(captured["jobs"]), 58)
        job = captured["jobs"][0]
        episode = job["episode_id"]
        self.assertEqual((job["arm"], job["revision"], job["s1_mode"], job["initialisation"], job["label_rows"], job["reading"]),
                         ("T_B1", {"variant": "archived"}, "off", "b", True, False))
        self.assertEqual(Path(job["out"]), self.folder("p2_03c_m1", episode))
        self.assertEqual(Path(job["reference_job"]), self.folder("revision", episode))
        self.assertEqual(job["job_id"], f"p2_03c_m1/sam2/p2_dev/{episode}/s7/{LEAF}")


if __name__ == "__main__":
    unittest.main()
