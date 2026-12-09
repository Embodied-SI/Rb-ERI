"""The constrained ceiling job script (``ops/p2/p2_03c_arm_job.py``): what it replaces before the P2-03b job runs
and what it refuses.  The P2-03b job itself is replaced by a stand-in that asks for the observer as
``p2_03b_job.run_job`` does; the full job needs the frozen worktree and the episode data (server trial).  CPU only.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_03c_arm_job as job  # noqa: E402
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_03b_revision as revision  # noqa: E402
from identity_revision import p2_03c_arms as cr  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402


def spec(arm: str, families: list[str], **changes) -> dict:
    out = {"frozen_root": str(PROJECT_ROOT), "arm": arm, "types": None, "label_rows": True, "reading": False,
           "heads_payload": None, "side_file": "side.npz",
           "revision": {"variant": "archived", "constrained": {"arm": arm, "families": families}}}
    out.update(changes)
    return out


class ArmJob(unittest.TestCase):
    def setUp(self) -> None:
        self.made: list = []
        saved_path, saved_factory = list(sys.path), revision.observer
        self.addCleanup(sys.path.__setitem__, slice(None), saved_path)
        self.addCleanup(setattr, revision, "observer", saved_factory)
        self.addCleanup(lambda: getattr(lm._dedup_pair_candidates, "p2_veto", {}).update({"links": None}))

    def registered(self, asked: dict) -> dict:
        """What ``p2_03b_job.run_job`` does with the factory, for a spec that names a revision."""

        from identity_revision import p2_03b_revision as looked_up

        self.made.append(looked_up.observer(
            asked["revision"], arm=asked["arm"], dedup_period=4, s1_mode="off", cp=cands.CpTable(), masks_slot={},
            history_fields=("matches_since_birth",), types=asked["types"], hc_cell=None, hc_tau=None, initialisation="b",
            scorer=None, label_rows=True, reading=None))
        return {"frames": 1}

    def run_job(self, asked: dict) -> dict:
        slot = getattr(lm._dedup_pair_candidates, "p2_veto", None)
        if slot is not None:
            slot["links"] = None
        with mock.patch.object(job, "REGISTERED_RUN_JOB", side_effect=self.registered):
            return job.run_job(asked)

    def test_the_job_gets_the_constrained_observer_and_the_filter(self) -> None:
        result = self.run_job(spec("T_CR", ["F", "G"]))
        (observer,) = self.made
        self.assertIsInstance(observer, cr.ConstrainedArmObserver)
        self.assertEqual((observer.constrained_arm, observer.families, observer.arm), ("T_CR", ("F", "G"), "T_B1"))
        self.assertIs(lm._dedup_pair_candidates.p2_veto["links"], observer.links)
        self.assertEqual(result["constrained"], {"arm": "T_CR", "families": ["F", "G"], "persistence": "veto",
                                                 "veto": {"vetoed_candidates": 0, "vetoed_passing": 0}})

    def test_t_p_has_no_family(self) -> None:
        self.run_job(spec("T_P", []))
        self.assertEqual((self.made[0].constrained_arm, self.made[0].families), ("T_P", ()))

    def test_other_specs_are_refused(self) -> None:
        for asked in (spec("T_P", ["F"]), spec("T_CR", []), spec("T_B1", []), spec("T_CR", ["F"], types=["split"]),
                      spec("T_CR", ["F"], side_file=None), spec("T_CR", ["F"], label_rows=False),
                      spec("T_CR", ["F"], revision={"variant": "archived"}),
                      spec("T_CR", ["F"], revision={"variant": "revivable", "constrained": {"arm": "T_CR", "families": ["F"]}})):
            with self.assertRaises(Exception):
                self.run_job(asked)
        self.assertEqual(self.made, [])


if __name__ == "__main__":
    unittest.main()
