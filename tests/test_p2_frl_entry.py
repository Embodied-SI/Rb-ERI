"""F-RL entry points: the step-1 specs on the gate-training houses, the run specs of the three arms, the job around
``p2_03b_job.run_job``, the gate step on hand-made rows and the trial report on hand-made job directories
(docs/reviews/2026-12-20_p2_sam2_frl_registration.md).  Nothing here runs the frozen memory or reads a released file."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "ops" / "p2", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import p2_common as common  # noqa: E402
import p2_fr  # noqa: E402
import p2_frl  # noqa: E402
import p2_frl_job  # noqa: E402
import p2_gr  # noqa: E402
from identity_revision import p2_fr_bonus as bonus  # noqa: E402
from identity_revision import p2_frl_gate as g  # noqa: E402
from vsmt import lean_runner as lr  # noqa: E402

from test_p2_02_errors import BOWL, MUG, key, op, record  # noqa: E402
from test_p2_fr_entry import base, observe_of  # noqa: E402
from test_p2_fr_report import job as p2_job  # noqa: E402
from test_p2_frl_gate import arow, frame, logits_of, payload  # noqa: E402
from test_p2_gr_entry import OBSERVE, flag  # noqa: E402

A, B = p2_fr.report.TRIAL_HOUSES
BORN = "born_new_carrier_recalled"
TRAIN = [f"procthor10k-0.1.2-train-0{n}000" for n in range(1, 7)]


class RowsSpecs(unittest.TestCase):
    def listing(self) -> dict[str, Any]:
        return {"houses": TRAIN[:2], "frames": {TRAIN[0]: 808, TRAIN[1]: 512}, "excluded": [A, B]}

    def test_each_training_house_is_a_frozen_observe_job_with_the_recording_hook(self):
        args = argparse.Namespace(data_root="/data", out="/frl", frozen_root="/frozen")
        with mock.patch.object(p2_frl, "training_houses", self.listing):
            jobs = p2_frl.rows_jobs(args, "c" * 40)
        self.assertEqual([j["episode_id"] for j in jobs], TRAIN[:2])
        spec = jobs[0]
        self.assertEqual((spec["arm"], spec["split"], spec["front_end"], spec["seed"], spec["types"], spec["reading"],
                          spec["side_file"], spec["label_rows"], spec["heads_payload"], spec["frames"]),
                         ("observe", "train", "sam2", 7, [], False, None, False, None, 808))
        self.assertEqual(Path(spec["out"]), p2_frl.rows_dir(Path("/frl"), TRAIN[0]))
        self.assertEqual(spec["variant"], "frozen")
        self.assertEqual([j["episode_id"] for j in p2_frl.replay.ordered(jobs)], TRAIN[:2])  # the pool's start order
        self.assertEqual(spec["frl"], {"arm": "rows", "bonus": 0.0, "min_distance_m": 3.0, "gate": None, "gate_sha256": None})
        self.assertEqual(flag(spec["audit_argv"], "--episode-id"), TRAIN[0])
        self.assertEqual(flag(spec["audit_argv"], "--manifest-split"), "train")
        self.assertEqual(flag(spec["audit_argv"], "--heads"), spec["heads"])
        self.assertEqual(Path(spec["heads"]).parent.name, "s7")

    def test_the_training_list_must_be_the_registered_one(self):
        lists = {"train": TRAIN[:2], "frames": {TRAIN[0]: 808, TRAIN[1]: 512}, "excluded": [A]}
        with mock.patch("p2_lg.house_lists", lambda: lists):
            with self.assertRaisesRegex(common.EntryRefusal, "not the registered"):
                p2_frl.training_houses()
            with mock.patch.object(p2_frl, "TRAINING", {"houses": 2, "frames": 1320}):
                self.assertEqual(p2_frl.training_houses()["houses"], TRAIN[:2])
        with mock.patch("p2_lg.house_lists", lambda: {**lists, "excluded": [TRAIN[0]]}):
            with self.assertRaisesRegex(common.EntryRefusal, "P2-dev or P2-dev2"):
                p2_frl.training_houses()
        self.assertEqual(p2_frl.TRAINING, {"houses": 85, "frames": 88041})


class RunSpecs(unittest.TestCase):
    def spec(self, arm: str) -> dict[str, Any]:
        return p2_frl.run_spec(base(A, "/runs/observe", frames=1824, events=5), observe_of(A), arm=arm, out=Path("/frl"),
                               commit="b" * 40, gate=(Path("/frl/gate/gate.json"), "9" * 64))

    def test_every_arm_replays_the_released_spec_and_the_gated_arms_carry_the_block(self):
        released = str(Path("/runs/observe") / "p2_job.json")
        for arm in p2_frl.ARMS:
            spec = self.spec(arm)
            self.assertEqual(flag(spec["audit_argv"], "--cache-root"), flag(OBSERVE["audit_argv"], "--cache-root"))
            self.assertEqual(Path(spec["out"]), Path("/frl/jobs") / arm / A / "s7" / "run")
            self.assertEqual((spec["phase"], spec["frl_arm"], spec["job_id"]), ("p2_frl", arm, f"p2_frl/sam2/p2_dev/{A}/s7/{arm}"))
            self.assertEqual(spec["reference_job"], released if arm in p2_frl.PINNED else None)
        self.assertNotIn("frl", self.spec("control"))
        self.assertEqual(len(p2_frl.replay.ordered([self.spec(arm) for arm in p2_frl.ARMS])), 3)
        self.assertEqual(self.spec("F-RL")["frl"], {"arm": "F-RL", "bonus": 2.0, "min_distance_m": 3.0,
                                                    "gate": str(Path("/frl/gate/gate.json")), "gate_sha256": "9" * 64})
        self.assertEqual(self.spec("F-RL0")["frl"]["bonus"], 0.0)

    def test_control_and_the_neutral_arm_run_only_in_the_trial(self):
        self.assertEqual(p2_frl.arms_of(argparse.Namespace(arm=["control", "F-RL0", "F-RL"], trial=True)),
                         ["control", "F-RL0", "F-RL"])
        with self.assertRaisesRegex(common.EntryRefusal, "only on the trial houses"):
            p2_frl.arms_of(argparse.Namespace(arm=["F-RL", "F-RL0"], trial=False))
        with self.assertRaisesRegex(common.EntryRefusal, "unknown arms"):
            p2_frl.arms_of(argparse.Namespace(arm=["F-R"], trial=True))


FRAMES = [frame(1, [arow("a", "e:old", retracted=False, distance=0.5)]),
          frame(2, [arow("a", "e:old", retracted=True, distance=7.25, cosine=0.9),
                    arow("a", "e:other", retracted=True, distance=6.0, cosine=0.1)])]
LOG = [record(1, [op("BIND", "e:old", "a")]), record(2, [op("REACTIVATE", "e:old", "a")])]


class Stub:
    def association_and_birth_logits(self, stage_a):
        return logits_of(stage_a)


class Job(unittest.TestCase):
    """``p2_frl_job.run_job`` with ``p2_03b_job.run_job`` replaced by a stand-in that asks the runner of this checkout
    for the logits of two hand-made frames and writes the history log."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "run"
        self.addCleanup(setattr, lr, "_association_logits", lr._association_logits)
        self.enterContext(mock.patch.object(sys, "path", list(sys.path)))
        self.logits: list[dict[str, Any]] = []
        self.gate = Path(self.tmp.name) / "gate.json"
        common.write_json(self.gate, payload())

    def stand_in(self, log: list[dict[str, Any]]):
        def run_job(spec: dict[str, Any]) -> dict[str, Any]:
            for stage_a, logged in zip(FRAMES, LOG):
                self.logits.append(lr._association_logits(spec["arm_frozen"], {},
                                                          {**stage_a, "frame_digest": logged["frame_digest"]}, Stub()))
            common.write_json_gz(self.out / "history.json.gz", {"transaction_log": log})
            return {"frames": len(log), "outputs": {"history.json.gz": "0" * 64}}

        return run_job

    def spec(self, block: dict[str, Any] | None) -> dict[str, Any]:
        spec = {"job_id": "p2_frl/sam2/p2_dev/x/s7/F-RL", "episode_id": "x", "arm_frozen": "VSMT-lean",
                "frozen_root": str(ROOT), "out": str(self.out), "our_commit": "c" * 40}
        return spec if block is None else {**spec, "frl": block}

    def gated(self, arm: str = "F-RL", sha: str | None = None) -> dict[str, Any]:
        return {"arm": arm, **g.ARMS[arm], "gate": str(self.gate), "gate_sha256": sha or common.file_sha256(self.gate)}

    def test_the_gated_block_raises_the_row_the_gate_accepts(self):
        with mock.patch.object(p2_frl_job.stage, "run_job", self.stand_in(LOG)):
            result = p2_frl_job.run_job(self.spec(self.gated()))
        self.assertEqual(self.logits[1]["association_logits"], {"a|e:old": 0.5, "a|e:other": -1.5})
        hook = common.load_json(self.out / "frl_hook.json")
        self.assertEqual({k: hook[k] for k in ("frl_arm", "frames", "frames_seen", "scope_rows", "rows_raised",
                                               "binds_on_raised_rows", "binds_below_birth")},
                         {"frl_arm": "F-RL", "frames": 2, "frames_seen": 2, "scope_rows": 2, "rows_raised": 1,
                          "binds_on_raised_rows": 1, "binds_below_birth": 1})
        rows = common.load_json_gz(self.out / "frl_rows.json.gz")
        self.assertEqual((rows["inputs"], len(rows["rows"])), (list(g.INPUTS), 2))
        for name in ("frl_rows.json.gz", "frl_hook.json"):
            self.assertEqual(result["outputs"][name], common.file_sha256(self.out / name))

    def test_the_recording_block_changes_nothing(self):
        block = {"arm": "rows", "bonus": 0.0, "min_distance_m": 3.0, "gate": None, "gate_sha256": None}
        with mock.patch.object(p2_frl_job.stage, "run_job", self.stand_in(LOG)):
            p2_frl_job.run_job(self.spec(block))
        self.assertEqual(self.logits[1]["association_logits"], {"a|e:old": -1.5, "a|e:other": -1.5})
        self.assertEqual(common.load_json(self.out / "frl_hook.json")["scope_rows"], 2)

    def test_unregistered_blocks_and_other_gates_are_refused(self):
        with mock.patch.object(p2_frl_job.stage, "run_job", self.stand_in(LOG)):
            for block in ({**self.gated(), "bonus": 4.0}, {**self.gated(), "arm": "F-R"},
                          {"arm": "rows", "bonus": 0.0, "min_distance_m": 3.0, "gate": str(self.gate), "gate_sha256": "x"},
                          {**self.gated(), "gate": None}):
                with self.assertRaises(common.EntryRefusal, msg=str(block)):
                    p2_frl_job.run_job(self.spec(block))
            with self.assertRaisesRegex(RuntimeError, "registered sha256"):
                p2_frl_job.run_job(self.spec(self.gated(sha="0" * 64)))
            common.write_json(self.gate, {**payload(), "passed": False})
            with self.assertRaisesRegex(RuntimeError, "did not pass"):
                p2_frl_job.run_job(self.spec(self.gated()))


class GateStep(unittest.TestCase):
    """``p2_frl.py gate`` on hand-made step-1 directories of five houses (one positive and three negative rows each)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        houses = TRAIN[:5]
        self.enterContext(mock.patch.object(p2_frl, "training_houses",
                                            lambda: {"houses": houses, "frames": {h: 2 for h in houses}, "excluded": []}))
        self.enterContext(mock.patch.object(p2_frl.replay, "job_state",
                                            lambda path: "done" if (Path(path) / "receipt.json").is_file() else "new"))
        self.enterContext(mock.patch.dict(g.CHECKS, {"positive_rows_at_least": 5, "positive_objects_at_least": 1}))
        self.enterContext(mock.patch.object(common, "code_state", lambda *a: {"commit": "c" * 40, "dirty": False}))
        for n, house in enumerate(houses):
            path = p2_frl.rows_dir(self.out, house)
            rows = []
            for fragment, entity, cosine in (("c", "e1", 0.8 + 0.02 * n), ("c", "e2", 0.3 - 0.02 * n), ("c", "e3", 0.2),
                                             ("w", "e1", 0.4 + 0.01 * n)):
                x = [0.0] * len(g.INPUTS)
                x[0] = cosine
                x[g.INPUTS.index("state_is_retracted")] = 1.0
                rows.append({"tick": 2, "pair": f"{fragment}|{entity}", "fragment_id": fragment, "entity_id": entity,
                             "distance_m": 5.0, "x": x, "logit": -1.0, "birth_logit": 0.0, "p": None, "raised": False})
            common.write_json_gz(path / "frl_rows.json.gz", {"inputs": list(g.INPUTS), "frl_arm": "rows", "rows": rows})
            common.write_json_gz(path / "history.json.gz", {
                "labels": {key("f1", "a"): MUG, key("f1", "b"): BOWL, key("f1", "d"): "Cup|surface|5|2",
                           key("f2", "c"): MUG, key("f2", "w"): None},
                "transaction_log": [record(1, [op("BIRTH", "e1", "a"), op("BIRTH", "e2", "b"), op("BIRTH", "e3", "d")]),
                                    record(2, [])],
                "recall_births": {}, "oracle_edits_by_tick": {}})
            common.write_json(path / "receipt.json", {"status": "succeeded", "outputs": {
                "frl_rows.json.gz": common.file_sha256(path / "frl_rows.json.gz")}})

    def gate(self) -> tuple[int, str]:
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = p2_frl.main(["gate", "--out", str(self.out)])
        return code, text.getvalue()

    def test_the_gate_is_fitted_once_on_sealed_rows(self):
        code, text = self.gate()
        self.assertEqual(code, 0, text)
        written = common.load_json(p2_frl.gate_path(self.out))
        self.assertTrue(written["passed"])
        self.assertEqual(written["classes"], {"same_object": 5, "other_object": 10, "record_without_majority": 0,
                                              "mask_not_an_object": 5})
        self.assertEqual(written["checks"]["G1_positives"]["positive_rows"], 5)
        self.assertEqual(set(written["rows_sha256"]), set(TRAIN[:5]))
        g.Gate(written)
        code, text = self.gate()
        self.assertEqual(code, 2)
        self.assertIn("a gate is fitted once", text)

    def test_rows_that_changed_after_the_run_are_refused_before_any_label(self):
        path = p2_frl.rows_dir(self.out, TRAIN[2]) / "frl_rows.json.gz"
        common.write_json_gz(path, {"inputs": list(g.INPUTS), "frl_arm": "rows", "rows": []})
        with mock.patch.object(g, "labels", side_effect=AssertionError("a label was read")):
            code, text = self.gate()
        self.assertEqual(code, 2)
        self.assertIn("not a finished job with sealed rows", text)
        self.assertFalse(p2_frl.gate_path(self.out).exists())


class TrialReport(unittest.TestCase):
    """``p2_frl.py report --trial`` on hand-made released, F-R and F-RL directories of the two trial houses."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out, self.fr_out = self.root / "frl", self.root / "fr"
        self.bases = []
        for house, set_name in ((A, "p2_dev"), (B, "p2_dev2")):
            released = self.root / "released" / house
            common.write_json(released / "p2_job.json", p2_job(house, [(MUG, 2, BORN)]))
            common.write_json(released / "job_spec.json", observe_of(house))
            self.bases.append(base(house, released, set_name=set_name, frames=2))
        self.enterContext(mock.patch.object(p2_fr, "event_houses", lambda args, commit: list(self.bases)))
        self.enterContext(mock.patch.object(p2_frl.replay, "job_state",
                                            lambda path: "done" if (Path(path) / "receipt.json").is_file() else "new"))
        common.write_json(p2_frl.gate_path(self.out), {**payload(), "checks": {}, "cross_fit": {"auc": 0.9, "folds": {}}})
        self.sha = common.file_sha256(p2_frl.gate_path(self.out))

    def history(self) -> dict[str, Any]:
        return {"labels": {key("f1", "a"): MUG, key("f1", "b"): BOWL, key("f2", "c"): MUG},
                "transaction_log": [record(1, [op("BIRTH", "e1", "a"), op("BIRTH", "e2", "b")]),
                                    record(2, [op("REACTIVATE", "e1", "c")])],
                "recall_births": {}, "oracle_edits_by_tick": {}}

    def run_dir(self, root: Path, arm: str, house: str, *, kept: bool = True, identical: bool | None = True) -> None:
        path = p2_gr.job_dir(root, arm, house, 7, "run")
        common.write_json(path / "receipt.json", {"status": "succeeded", "wall_seconds": 36.0, "peak_rss_mib": 900.0,
                                                  "integrity_identical": identical})
        if arm == "control":
            return
        common.write_json(path / "p2_job.json", p2_job(house, [(MUG, 2, "kept" if kept else BORN)], idf1=0.51))
        common.write_json_gz(path / "history.json.gz", self.history())
        made = {"tick": 2, "atom": "REACTIVATE", "pair": "c|e1", "fragment_id": "c", "entity_id": "e1", "distance_m": 7.25,
                "logit": -1.5, "birth_logit": -0.25}
        if arm == "F-R":
            common.write_json(path / "fr_bonus.json", {"binds": [made]})
            return
        common.write_json(path / "frl_hook.json", {
            "episode_id": house, "frl_arm": arm, "frames": 2, "frames_seen": 2, "setting": g.ARMS[arm],
            "gate_sha256": self.sha, "tau": 0.5, "scope_rows": 2, "rows_raised": 1, "min_p_raised": 0.98,
            "max_p_not_raised": 0.1, "min_distance_scope_m": 6.0, "binds_on_raised_rows": 1, "binds_below_birth": 1,
            "binds": [{**made, "p": 0.98}] if arm == "F-RL" else []})
        common.write_json_gz(path / "frl_rows.json.gz", {"rows": [{"tick": 2, "pair": "c|e1", "logit": -1.5, "raised": True}]})

    def report(self) -> tuple[int, dict[str, Any], str]:
        export = self.root / "export.json"
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = p2_frl.main(["report", "--trial", "--p2-03b-out", str(self.root / "released"), "--fr-out",
                                str(self.fr_out), "--out", str(self.out), "--export", str(export)])
        return code, json.loads(export.read_text(encoding="utf-8")), text.getvalue()

    def test_a_clean_trial_passes_and_compares_with_frozen_and_f_r(self):
        for house in (A, B):
            self.run_dir(self.out, "control", house)
            self.run_dir(self.out, "F-RL0", house)
            self.run_dir(self.fr_out, "F-R", house, kept=house == A)
        self.run_dir(self.out, "F-RL", A)
        self.run_dir(self.out, "F-RL", B)
        code, export, text = self.report()
        self.assertEqual(code, 0, text)
        self.assertTrue(export["mechanism_checks"]["passed"])
        effects = export["effects"]
        self.assertEqual((effects["events"]["kept"], effects["against_fr"]["events"]["net_gain"]),
                         ({"frozen": 0, "F-RL": 2}, 1))
        self.assertEqual(effects["binds"]["by_class"]["same_object"], 2)
        self.assertEqual(effects["gate_on_fr_binds"]["by_class"]["same_object"],
                         {"binds": 2, "matched": 2, "raised_by_gate": 2})
        self.assertIsNone(effects["reading"])
        self.assertEqual((export["gate"]["sha256"], export["fr_runs_found"]), (self.sha, 2))
        self.assertEqual(export["registration"], "docs/reviews/2026-12-20_p2_sam2_frl_registration.md")

    def test_a_differing_neutral_memory_withholds_the_reads(self):
        for house in (A, B):
            self.run_dir(self.out, "control", house)
            self.run_dir(self.out, "F-RL0", house, identical=house == A)
            self.run_dir(self.out, "F-RL", house)
            self.run_dir(self.fr_out, "F-R", house)
        code, export, text = self.report()
        self.assertEqual(code, 3, text)
        failed = [name for name, item in export["mechanism_checks"]["checks"].items() if not item["passed"]]
        self.assertEqual(failed, ["hook_neutral"])
        self.assertIsNone(export["effects"])

    def test_no_report_without_a_passed_gate(self):
        common.write_json(p2_frl.gate_path(self.out), {**payload(), "passed": False})
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = p2_frl.main(["report", "--trial", "--p2-03b-out", str(self.root / "released"), "--fr-out",
                                str(self.fr_out), "--out", str(self.out), "--export", str(self.root / "export.json")])
        self.assertEqual(code, 2)
        self.assertIn("did not pass its checks", text.getvalue())
        self.assertFalse((self.root / "export.json").exists())


if __name__ == "__main__":
    unittest.main()
