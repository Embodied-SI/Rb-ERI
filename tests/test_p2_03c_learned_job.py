"""The learned CR job script (``ops/p2/p2_03c_learned_job.py``): what it replaces around the T-CR job, what it
writes into the job file, the all-refused integrity check and what it refuses.

The P2-03b job under the T-CR job is replaced by a stand-in that asks for the observer as ``p2_03b_job.run_job``
does and writes the job file; the full job needs the frozen worktree and the episode data (server).  CPU only.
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

import p2_03c_learned_job as job  # noqa: E402
import p2_common as common  # noqa: E402
import test_p2_03b_heads as base_heads  # noqa: E402  (separable_groups)
import test_p2_03c_harvest as fixture  # noqa: E402  (job: the files of a T-CR job)
import test_p2_03c_heads as head_fixture  # noqa: E402  (with_columns)
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_03b_revision as revision  # noqa: E402
from identity_revision import p2_03c_arms as cr  # noqa: E402
from identity_revision import p2_03c_harvest as harvest  # noqa: E402
from identity_revision import p2_03c_heads as heads  # noqa: E402
from identity_revision import p2_03c_learned as learned  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402

FAMILIES = ["F"]


class LearnedJob(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        train = head_fixture.with_columns(base_heads.separable_groups(["h1", "h2"]))
        select = head_fixture.with_columns(base_heads.separable_groups(["h3"]))
        cls.payload = heads.train_head_set(train, select, seed=7, configuration="W", epochs=1)

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.out, self.frozen, self.heads = root / "sel" / "CR-b-W", root / "sel" / "observe", root / "heads" / "s7.json"
        common.write_json(self.heads, self.payload)
        self.made: list = []
        self.asked: list = []
        self.digest = "d0"
        self.executed: dict = {}
        self.fail = False
        saved_path, saved_factory, saved_class = list(sys.path), revision.observer, cr.ConstrainedArmObserver
        self.addCleanup(sys.path.__setitem__, slice(None), saved_path)
        self.addCleanup(setattr, revision, "observer", saved_factory)
        self.addCleanup(setattr, cr, "ConstrainedArmObserver", saved_class)
        self.addCleanup(lambda: getattr(lm._dedup_pair_candidates, "p2_veto", {}).update({"links": None}))

    def spec(self, *, learned_block: dict | None = None, **changes) -> dict:
        block = {"round": "sel", "configuration": "W", "head_seed": 7, "payload": str(self.heads),
                 "payload_sha256": common.file_sha256(self.heads), "refuse": "none", "frozen_job": None}
        block.update(learned_block or {})
        out = {"frozen_root": str(PROJECT_ROOT), "arm": "CR", "types": None, "label_rows": True, "reading": False,
               "heads_payload": None, "side_file": "side.npz", "out": str(self.out), "front_end": "sam2",
               "episode_id": "ep", "seed": 7,
               "revision": {"variant": "archived", "constrained": {"arm": "CR", "families": FAMILIES}}, "learned": block}
        out.update(changes)
        return out

    def write_frozen(self, digest: str = "d0", **changes) -> None:
        body = {"arm": "observe", "front_end": "sam2", "episode_id": "ep", "seed": 7,
                "first_paper": {"final_memory_digest": digest}, **changes}
        common.write_json(self.frozen / "p2_job.json", body)
        common.write_json(self.frozen / "receipt.json", {"status": "succeeded"})

    def registered(self, asked: dict) -> dict:
        """What ``p2_03b_job.run_job`` does with the factory, and the job file it writes."""

        from identity_revision import p2_03b_revision as looked_up

        self.asked.append(asked)
        self.made.append(looked_up.observer(
            asked["revision"], arm=asked["arm"], dedup_period=4, s1_mode="off", cp=cands.CpTable(), masks_slot={},
            history_fields=("matches_since_birth",), types=asked["types"], hc_cell=None, hc_tau=None, initialisation="b",
            scorer=None, label_rows=True, reading=None))
        if self.fail:
            raise RuntimeError("the job failed")
        self.made[-1].sink.write({"tick": 4, "pass": 1, "rows": [{"candidate_id": "4|split|e|s2"}], "labels": {}})
        body, _ = fixture.job(digest=self.digest, extra={"executed": self.executed})
        body.update({"arm": asked["arm"], "revision": asked["revision"]})
        common.write_json(Path(asked["out"]) / "p2_job.json", body)
        return {"frames": 1, "outputs": {"p2_job.json": "x"}}

    def run_job(self, asked: dict) -> dict:
        slot = getattr(lm._dedup_pair_candidates, "p2_veto", None)
        if slot is not None:
            slot["links"] = None
        with mock.patch.object(job.ceiling_job, "REGISTERED_RUN_JOB", side_effect=self.registered):
            return job.run_job(asked)

    def test_the_t_cr_job_runs_with_the_learned_observer(self) -> None:
        registered_class = cr.ConstrainedArmObserver
        asked = self.spec()
        result = self.run_job(asked)
        (observer,) = self.made
        self.assertIsInstance(observer, learned.LearnedObserver)
        self.assertEqual((observer.constrained_arm, observer.families, observer.refuse, observer.scorer.configuration),
                         ("CR", ("F",), "none", "W"))
        self.assertIs(cr.ConstrainedArmObserver, registered_class)          # the replacement ends with the job
        (inner,) = self.asked                                                # the wrapped job was asked for T-CR
        self.assertEqual((inner["arm"], inner["revision"]["constrained"]), ("T_CR", {"arm": "T_CR", "families": FAMILIES}))
        self.assertEqual(asked["arm"], "CR")                                 # the spec itself is not changed
        body = common.load_json(self.out / "p2_job.json")                    # the job file names the learned arm
        self.assertEqual((body["arm"], body["revision"]), ("CR", asked["revision"]))
        self.assertEqual(body["learned"], {"configuration": "W", "head_seed": 7, "refuse": "none", "round": "sel",
                                           "payload_sha256": common.file_sha256(self.heads), "all_refused": None,
                                           "rows_of": "T_CR"})
        self.assertEqual(result["outputs"], {"p2_job.json": common.file_sha256(self.out / "p2_job.json"),
                                             harvest.ROWS_FILE: common.file_sha256(self.out / harvest.ROWS_FILE)})
        self.assertEqual(result["harvest"], {"round": "sel", "passes": 1, "rows": 1, "replay": None})
        self.assertEqual(result["learned"]["configuration"], "W")

    def test_a_selection_job_of_the_t1_heads_is_a_learned_job(self) -> None:
        result = self.run_job(self.spec(learned_block={"round": "sel_t1", "configuration": "W"}))
        self.assertEqual(result["harvest"]["round"], "sel_t1")           # ruling of 2026-12-13, check S-sel-t1
        self.assertEqual(common.load_json(self.out / "p2_job.json")["learned"]["round"], "sel_t1")

    def test_a_validation_job_is_a_learned_job(self) -> None:
        block = {"round": "val", "configuration": "W", "refuse": "FG"}  # items S6: CR and CR with F and G refused
        result = self.run_job(self.spec(learned_block=block))
        self.assertEqual((result["harvest"]["round"], self.made[0].refuse), ("val", "FG"))
        self.assertEqual(common.load_json(self.out / "p2_job.json")["learned"]["round"], "val")

    def test_a_job_that_refuses_every_row_must_end_in_the_frozen_memory(self) -> None:
        self.write_frozen()
        block = {"refuse": "all", "frozen_job": str(self.frozen)}
        found = self.run_job(self.spec(learned_block=block))["learned"]["all_refused"]
        self.assertEqual((found["final_memory_identical"], found["executed"], found["frozen_job"]), (True, {}, str(self.frozen)))
        self.assertEqual(self.made[0].refuse, "all")
        self.digest = "d1"                                                   # another final memory
        with self.assertRaisesRegex(RuntimeError, "does not end in the frozen job's memory"):
            self.run_job(self.spec(learned_block=block))
        self.digest, self.executed = "d0", {"split": 1}                      # an executed edit
        with self.assertRaisesRegex(RuntimeError, "does not end in the frozen job's memory"):
            self.run_job(self.spec(learned_block=block))
        self.executed = {}
        self.write_frozen(episode_id="another")
        with self.assertRaisesRegex(RuntimeError, "not the frozen job of this house"):
            self.run_job(self.spec(learned_block=block))

    def test_a_failed_job_leaves_no_stream(self) -> None:
        self.fail = True
        with self.assertRaisesRegex(RuntimeError, "the job failed"):
            self.run_job(self.spec())
        self.assertEqual([path.name for path in self.out.iterdir()], [])

    def test_other_specs_are_refused(self) -> None:
        t_cr = {"variant": "archived", "constrained": {"arm": "T_CR", "families": FAMILIES}}
        for asked in (self.spec(learned=None), self.spec(arm="T_CR", revision=t_cr), self.spec(revision=t_cr),
                      self.spec(learned_block={"round": "r0"}), self.spec(learned_block={"refuse": "G"}),
                      self.spec(learned_block={"configuration": "V"}),
                      self.spec(learned_block={"refuse": "all"}),                           # no frozen job named
                      self.spec(learned_block={"frozen_job": str(self.frozen)}),             # a frozen job without need
                      self.spec(learned_block={"refuse": "all", "frozen_job": str(self.frozen)}),   # ... that is absent
                      self.spec(learned_block={"payload_sha256": "0" * 64}),
                      self.spec(learned_block={"configuration": "U"}),                      # the payload is W
                      self.spec(learned_block={"head_seed": 19})):                          # the payload is seed 7
            with self.assertRaises(common.EntryRefusal):
                self.run_job(asked)
        self.assertEqual(self.made, [])
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
