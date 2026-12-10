"""The subcommand ``causes`` of ``ops/p2/p2_03c.py`` on fixture jobs in a temporary directory.

The five job sets of the instance front end (60 jobs each) hold the hand-written histories of
``test_p2_03c_causes``; the gate step is written by the entry itself.  CPU only.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_03c as entry  # noqa: E402
from test_p2_03c_causes import history, refold_history  # noqa: E402
from test_p2_03c_gate import FRONT, job_body  # noqa: E402
from identity_revision import p2_03c_causes as causes  # noqa: E402

common = entry.common


class Entry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "out"
        common.write_json(self.out / "steps" / "checks_b1.json", {"initialisation": {"chosen": "b"}})
        common.write_json(self.out / "steps" / f"p2_03c_m1_{FRONT}.json", {
            "proceeds": True, "jobs_commit": "c0ffee0", "rules": {"g_included": True, "a": 0.45, "cf": None}})
        self.history = refold_history()
        self.frozen = history(self.history["labels"], self.history["transaction_log"][:3])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def args(self, *extra: str) -> list[str]:
        return [*extra, "--front-end", FRONT, "--out", str(self.out), "--data-root", str(Path(self.tmp.name) / "data"),
                "--allow-dirty"]

    def jobs(self, name: str) -> dict[str, Path]:
        args = argparse.Namespace(out=str(self.out), data_root=str(Path(self.tmp.name) / "data"), allow_dirty=True,
                                  frozen_root=None)
        specs = entry.dev2_jobs(entry.stage.context(args), entry.load_config(), FRONT, name)
        return {spec["episode_id"]: Path(spec["out"]) for spec in specs}

    def write_job(self, folder: Path, name: str, episode: str, *, idtp: int | None = None) -> None:
        found = self.frozen if name == "frozen" else self.history
        counts = causes.read_job(found)["idf1_counts"]
        body = job_body(name, episode, 0.5, digest="d0" if name in ("T_B1", "T_P") else name)
        body["analysis"]["idf1"].update({**counts, **({"idtp": idtp} if idtp is not None else {})})
        common.write_json(folder / "p2_job.json", body)
        common.write_json_gz(folder / "history.json.gz", found)
        outputs = {item: hashlib.sha256((folder / item).read_bytes()).hexdigest() for item in ("p2_job.json", "history.json.gz")}
        common.write_json(folder / "receipt.json", {"status": "succeeded", "code_commit": "c0ffee2", "outputs": outputs})

    def write_sets(self, **change: int) -> None:
        for name in entry.SETS:
            for n, (episode, folder) in enumerate(self.jobs(name).items()):
                self.write_job(folder, name, episode, **(change if (name, n) == ("T_CR", 0) else {}))

    def step(self) -> dict:
        return common.load_json(self.out / "steps" / f"p2_03c_2_causes_{FRONT}.json")

    def test_reads_the_five_sets_after_the_gate(self) -> None:
        self.write_sets()
        self.assertEqual(entry.main(self.args("causes", "--workers", "2")), 2)       # no gate step yet
        self.assertIn(entry.main(self.args("gate")), (0, 3))
        self.assertEqual(entry.main(self.args("causes", "--workers", "2")), 0)
        body = self.step()
        self.assertEqual(set(body["arms"]), set(entry.SETS))
        self.assertEqual((body["consistency"]["jobs"], body["consistency"]["passed"]), (300, True))
        frozen, t_cr = body["arms"]["frozen"], body["arms"]["T_CR"]
        self.assertEqual((frozen["episodes"], frozen["in_scope"], frozen["misplaced"]), (60, 300, 120))
        self.assertEqual(frozen["causes"]["fold_other"]["share_of_misplaced"], 1.0)
        self.assertEqual((t_cr["misplaced"], t_cr["executed"]), (120, {"split": 60, "merge": 0}))
        self.assertEqual(t_cr["causes"]["refold"]["fragments"], 60)
        self.assertEqual(len(body["episodes"]["OG"]), 60)
        self.assertEqual(body["definitions"], entry.load_config()["p2_03c_2"]["causes"]["definitions"])
        self.assertEqual(body["workers"]["workers"], 2)

    def test_refuses_a_job_the_gate_did_not_read(self) -> None:
        self.write_sets()
        self.assertIn(entry.main(self.args("gate")), (0, 3))
        folder = next(iter(self.jobs("T_P").values()))
        receipt = common.load_json(folder / "receipt.json")
        common.write_json(folder / "receipt.json", {**receipt, "code_commit": "c0ffee3"})
        self.assertEqual(entry.main(self.args("causes", "--workers", "2")), 2)
        self.assertFalse((self.out / "steps" / f"p2_03c_2_causes_{FRONT}.json").exists())

    def test_refuses_a_history_file_that_is_not_the_one_of_the_receipt(self) -> None:
        self.write_sets()
        self.assertIn(entry.main(self.args("gate")), (0, 3))
        folder = next(iter(self.jobs("OG").values()))
        common.write_json_gz(folder / "history.json.gz", self.frozen)      # the job is no longer done (digest)
        self.assertEqual(entry.main(self.args("causes", "--workers", "2")), 2)
        self.assertFalse((self.out / "steps" / f"p2_03c_2_causes_{FRONT}.json").exists())

    def test_a_replay_that_differs_from_its_job_is_reported(self) -> None:
        self.write_sets(idtp=1)
        self.assertIn(entry.main(self.args("gate")), (0, 3))
        self.assertEqual(entry.main(self.args("causes", "--workers", "2")), 3)
        differing = self.step()["consistency"]["replays_differing_from_their_job"]
        self.assertEqual([(row["set"], row["stored"]["idtp"], row["replayed"]["idtp"]) for row in differing], [("T_CR", 1, 4)])

    def test_the_config_states_the_constants(self) -> None:
        config = entry.load_config()
        causes.validate_protocol(config)
        self.assertEqual(set(causes.CAUSES) | set(causes.STRATA) | {"misplaced", "fragmented", "origin", "home"},
                         set(config["p2_03c_2"]["causes"]["definitions"]))
        broken = {"p2_03c_2": {"causes": {**config["p2_03c_2"]["causes"], "strata": ["same_object"]}}}
        with self.assertRaises(causes.P2CausesError):
            causes.validate_protocol(broken)


if __name__ == "__main__":
    unittest.main()
