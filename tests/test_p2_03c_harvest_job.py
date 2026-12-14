"""The harvest job script (``ops/p2/p2_03c_harvest_job.py``): what it replaces around the T-CR job, the replay
check against a stored job and what it refuses.

The P2-03b job under the T-CR job is replaced by a stand-in that asks for the observer as ``p2_03b_job.run_job``
does and writes the two files the replay check reads; the full job needs the frozen worktree and the episode data
(server trial).  CPU only.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_03c_harvest_job as job  # noqa: E402
import p2_common as common  # noqa: E402
import test_p2_03c_harvest as fixture  # noqa: E402  (job: the files of a T-CR job as the replay check reads them)
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_03b_revision as revision  # noqa: E402
from identity_revision import p2_03c_arms as cr  # noqa: E402
from identity_revision import p2_03c_harvest as harvest  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402

FAMILIES = ["F"]


class HarvestJob(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "r0" / "T_CR-b"
        self.stored = Path(self.tmp.name) / "p2_dev2" / "T_CR-b"
        self.made: list = []
        self.digest = "d0"
        self.fail = False
        saved_path, saved_factory, saved_class = list(sys.path), revision.observer, cr.ConstrainedArmObserver
        self.addCleanup(sys.path.__setitem__, slice(None), saved_path)
        self.addCleanup(setattr, revision, "observer", saved_factory)
        self.addCleanup(setattr, cr, "ConstrainedArmObserver", saved_class)
        self.addCleanup(lambda: getattr(lm._dedup_pair_candidates, "p2_veto", {}).update({"links": None}))

    def spec(self, *, reference: bool = False, **changes) -> dict:
        out = {"frozen_root": str(PROJECT_ROOT), "arm": "T_CR", "types": None, "label_rows": True, "reading": False,
               "heads_payload": None, "side_file": "side.npz", "out": str(self.out),
               "revision": {"variant": "archived", "constrained": {"arm": "T_CR", "families": FAMILIES}},
               "harvest": {"round": "r0", "reference_job": str(self.stored) if reference else None}}
        out.update(changes)
        return out

    def write_stored(self, **changes) -> None:
        body, decisions = fixture.job(**changes)
        common.write_json(self.stored / "p2_job.json", body)
        common.write_json_gz(self.stored / "decisions.json.gz", decisions)
        common.write_json(self.stored / "receipt.json", {"status": "succeeded"})

    def registered(self, asked: dict) -> dict:
        """What ``p2_03b_job.run_job`` does with the factory, and the two files of the job the replay check reads."""

        from identity_revision import p2_03b_revision as looked_up

        self.made.append(looked_up.observer(
            asked["revision"], arm=asked["arm"], dedup_period=4, s1_mode="off", cp=cands.CpTable(), masks_slot={},
            history_fields=("matches_since_birth",), types=asked["types"], hc_cell=None, hc_tau=None, initialisation="b",
            scorer=None, label_rows=True, reading=None))
        if self.fail:
            raise RuntimeError("the job failed")
        self.made[-1].sink.write({"tick": 4, "pass": 1, "rows": [{"candidate_id": "4|split|e|s2"}], "labels": {}})
        body, decisions = fixture.job(digest=self.digest, seal="with-columns", extra={"harvest": {"passes": 1}})
        common.write_json(Path(asked["out"]) / "p2_job.json", body)
        common.write_json_gz(Path(asked["out"]) / "decisions.json.gz", decisions)
        return {"frames": 1, "outputs": {"p2_job.json": "x"}}

    def run_job(self, asked: dict) -> dict:
        slot = getattr(lm._dedup_pair_candidates, "p2_veto", None)
        if slot is not None:
            slot["links"] = None
        with mock.patch.object(job.ceiling_job, "REGISTERED_RUN_JOB", side_effect=self.registered):
            return job.run_job(asked)

    def test_the_t_cr_job_runs_with_the_harvest_observer(self) -> None:
        registered_class = cr.ConstrainedArmObserver
        result = self.run_job(self.spec())
        (observer,) = self.made
        self.assertIsInstance(observer, harvest.HarvestObserver)
        self.assertEqual((observer.constrained_arm, observer.families), ("T_CR", ("F",)))
        self.assertIs(cr.ConstrainedArmObserver, registered_class)          # the replacement ends with the job
        stream = self.out / harvest.ROWS_FILE
        self.assertEqual(result["outputs"][harvest.ROWS_FILE], common.file_sha256(stream))
        self.assertEqual(result["harvest"], {"round": "r0", "passes": 1, "rows": 1, "replay": None})
        self.assertEqual(result["constrained"]["arm"], "T_CR")              # the T-CR job's own block is kept

    def test_a_validation_job_is_a_harvest_job_without_a_reference(self) -> None:
        result = self.run_job(self.spec(harvest={"round": "val", "reference_job": None}))   # item S6: T-CR on validation
        self.assertEqual(result["harvest"], {"round": "val", "passes": 1, "rows": 1, "replay": None})

    def test_a_reference_house_must_be_the_stored_job(self) -> None:
        self.write_stored()
        replay = self.run_job(self.spec(reference=True))["harvest"]["replay"]
        self.assertTrue(replay["passed"])
        self.assertEqual((replay["reference_job"], replay["reference_receipt_sha256"]),
                         (str(self.stored), common.file_sha256(self.stored / "receipt.json")))
        self.digest = "d1"                                                   # another final memory
        with self.assertRaisesRegex(RuntimeError, "not the stored T-CR job"):
            self.run_job(self.spec(reference=True))

    def test_a_failed_job_leaves_no_stream(self) -> None:
        self.fail = True
        with self.assertRaisesRegex(RuntimeError, "the job failed"):
            self.run_job(self.spec())
        self.assertEqual([path.name for path in self.out.iterdir()], [])

    def test_other_specs_are_refused(self) -> None:
        t_p = {"variant": "archived", "constrained": {"arm": "T_P", "families": []}}
        for asked in (self.spec(harvest=None), self.spec(harvest={"round": "r1", "reference_job": None}),
                      self.spec(harvest={"round": "r0"}), self.spec(arm="T_P", revision=t_p),
                      self.spec(reference=True)):                            # no stored job at the reference path
            with self.assertRaises(common.EntryRefusal):
                self.run_job(asked)
        self.assertEqual(self.made, [])
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
