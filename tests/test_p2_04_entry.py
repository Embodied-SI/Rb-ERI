"""P2-04-0 entry: the replay job (``ops/p2/p2_04_job.py``) and the stage (``ops/p2/p2_04.py``) on a stand-in episode tree.

The tree holds the provenance files the truth builder reads (object table, intervention log, window).  The frozen node
audit is replaced by the stand-in runner of ``test_p2_04_observer`` (frames committed by the frozen executor, a
stand-in teacher), which hands the job a real ``CompositionObserver``; the job's own steps run as on the server:
truth tables from the files, ahead labels, rows, mechanism checks, outputs and receipts.  CPU only; no frozen worktree,
no cache and no private frame is read.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_common as common  # noqa: E402
import p2_02_replay as replay  # noqa: E402
import p2_04  # noqa: E402
import p2_04_job  # noqa: E402
import test_p2_04_observer as stand_in  # noqa: E402

from identity_revision import p2_04_compose as compose  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402

MUG, SHELF, TV = stand_in.MUG, stand_in.SHELF, stand_in.TV
DESK, PART, RUG = "Desk|4", "Shelf|2___0", "Rug|9"
EPISODES = ("procthor10k-0.1.2-train-00112", "procthor10k-0.1.2-train-00145")
ARM = "VSMT-lean"
OBJECT_TABLE = {"objects": [
    {"object_id": MUG, "parent_receptacle": SHELF, "parent_receptacles": [SHELF]},
    {"object_id": SHELF, "parent_receptacle": None, "parent_receptacles": ["Floor"]},
    {"object_id": DESK, "parent_receptacle": None, "parent_receptacles": ["Floor"]},
    {"object_id": TV, "parent_receptacle": None, "parent_receptacles": ["Floor"]},
    {"object_id": PART, "parent_receptacle": None, "parent_receptacles": ["Floor"]},
    {"object_id": RUG, "parent_receptacle": None, "parent_receptacles": ["Floor"]}]}
INTERVENTIONS = {"executed": [{"kind": "move", "object_id": MUG, "source": SHELF, "destination": DESK,
                               "point": {"x": 5.0, "y": 1.0, "z": 5.0}, "executed": True},
                              {"kind": "move", "object_id": TV, "destination": DESK, "executed": False}]}
GEOMETRY = [{"object_id": DESK, "initial_aabb_center_world_m": [5.0, 0.5, 5.0], "initial_aabb_size_m": [1.0, 1.0, 1.0]},
            {"object_id": RUG, "initial_aabb_center_world_m": None, "initial_aabb_size_m": None}]


class ReportingTeacher(stand_in.Teacher):
    """The stand-in teacher with an episode report in the frozen shape (the node columns only)."""

    def episode_report(self) -> dict:
        return {"report": {"node_prf1": {"node_f1": 0.75, "frames": len(self.frames)}, "node_prf1_iou": {"node_f1": 0.7}}}


class Tracker:
    relocated = {MUG: [5.2, 1.0, 5.2]}
    position_source = {MUG: "private_record"}

    def __init__(self, position: list[float]) -> None:
        self.position = {MUG: position}


def replay_stand_in(spec: dict, on_rows: list, *, ahead_label: str | None = None, mug_position: list[float] | None = None,
                    node_f1: dict | None = None) -> dict:
    """In place of ``p2_04_job.replay_episode``: three frames through the frozen executor and the P2-04 observer.

    frozen: a mug on a shelf, the mug recorded at the desk after the window.  fold and compose: a television in two
    pieces.  ``ahead_label`` replaces every label given ahead (a wrong oracle read)."""

    variant = spec["p4_variant"]
    run = stand_in.FakeRunner(variant, dedup=stand_in.DEDUP if variant == "compose" else None, on_rows=list(on_rows))
    run.teacher.__class__ = ReportingTeacher
    ahead = None
    if variant == "frozen":
        run.teacher.tracker = Tracker(mug_position or [5.2, 1.0, 5.2])
        run.teacher._after_window = lambda frame_index: frame_index >= 2
        shelf = stand_in.frag("region:0001", [0.0, 0.0, 0.0], [2.0, 1.0, 1.0], [0.0, 1.0, 0.0])
        mug = stand_in.frag("region:0002", [0.5, 1.0, 0.4], [0.6, 1.1, 0.5])
        seen = {MUG: 300, SHELF: 900, PART: 250}
        run.frame("f1", [("BIRTH", shelf, SHELF), ("BIRTH", mug, MUG)], visibility=seen)
        e_shelf, e_mug = run.births()
        for n, seed in ((3, "f2"), (5, "f3")):
            run.frame(seed, [("BIND", shelf | {"fragment_id": f"region:{n:04d}"}, SHELF, e_shelf),
                             ("BIND", mug | {"fragment_id": f"region:{n + 1:04d}"}, MUG, e_mug)], visibility=seen)
    else:
        restore = lambda: None  # noqa: E731
        if variant == "compose":
            ahead = p2_04_job.AheadLabels(
                lambda index: {key: (ahead_label or label) for key, label in run.pending.items()},
                current=lambda: run.observer.frames)
            restore = compose.install_dedup_filter(
                lm, lambda entities, pairs: run.observer.dedup_filter(entities, pairs, ahead=ahead))
        try:
            stand_in.three_piece_frames(run)
        finally:
            restore()
        if variant == "compose":
            run.teacher.frames = [dict(frame) for frame in run.observer.object_eval.frames]
    memory = run.state["memory"]
    block = (node_f1 or {"frozen": 0.5, "fold": 0.56, "compose": 0.5})[variant]
    payload = {"report": {"node_prf1": {"node_f1": block}, "node_prf1_iou": {"node_f1": block - 0.1}},
               "final_memory_digest": memory["memory_digest"], "trajectory_sha256": "t" * 64, "frames": int(memory["tick"]),
               "final_entities_by_state": {"active": len(memory["entities"])}, "decomposition_totals": {}}
    audit = Path(spec["out"]) / "audit" / spec["episode_id"] / spec["arm"] / p2_04_job.AUDIT_FILE
    common.write_json(audit, payload)
    return {"observer": run.observer, "teacher": run.teacher, "ahead": ahead, "audit_file": audit, "payload": payload,
            "run_seconds": 0.1}


class Tree(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.protocol = p2_04.load_protocol()
        self.args = argparse.Namespace(data_root=str(self.root / "data"), out=str(self.root / "out"),
                                       frozen_root=str(self.root / "frozen"), p2_02_out=None)
        raw = self.root / "data" / replay.load_protocol()["inputs"]["restore"]["p2_dev"]["raw"]
        for episode in EPISODES:
            provenance = raw / episode / "provenance"
            common.write_json(provenance / "object_table.json", OBJECT_TABLE)
            common.write_json(provenance / "interventions.json", INTERVENTIONS)
            common.write_json(provenance / "window_verdicts.json", {"window": [1, 1]})
        self.raw = raw
        for patch in (mock.patch.object(p2_04.side_entry, "episodes_of", side_effect=lambda protocol, front, split: {
                          episode: 3 + n for n, episode in enumerate(EPISODES)}),
                      mock.patch.object(p2_04_job, "prepare_frozen", return_value=common),
                      mock.patch.object(p2_04_job, "geometry_rows", return_value=GEOMETRY)):
            patch.start()
            self.addCleanup(patch.stop)

    def jobs(self, **extra: object) -> list[dict]:
        return p2_04.build_jobs(self.protocol, argparse.Namespace(**{**vars(self.args), **extra}), "abc1234")

    def job(self, front: str, variant: str, episode: str = EPISODES[0], **extra: object) -> dict:
        return next(j for j in self.jobs(**extra) if (j["front_end"], j["p4_variant"], j["episode_id"]) == (front, variant, episode))

    def run_job(self, job: dict, **stand_in_arguments: object) -> int:
        spec = replay.write_spec(job)
        with mock.patch.object(p2_04_job, "replay_episode",
                               side_effect=lambda s, rows: replay_stand_in(s, rows, **stand_in_arguments)):
            return p2_04_job.main(["--spec", str(spec)])

    def row(self, job: dict) -> dict:
        return common.load_json(Path(job["out"]) / p2_04_job.ROW_FILE)

    def receipt(self, job: dict) -> dict:
        return common.load_json(Path(job["out"]) / p2_04_job.RECEIPT_FILE)


class Ahead(unittest.TestCase):
    def test_one_frame_is_loaded_at_a_time_and_every_label_is_kept(self) -> None:
        current = {"index": 0}
        loads: list[int] = []

        def load(index: int) -> dict:
            loads.append(index)
            return {f"d{index}|region:0001": "Mug|1", f"d{index}|region:0002": None}

        ahead = p2_04_job.AheadLabels(load, current=lambda: current["index"])
        self.assertEqual((ahead("d0|region:0001"), ahead("d0|region:0002")), ("Mug|1", None))
        current["index"] = 10
        self.assertEqual(ahead("d10|region:0001"), "Mug|1")
        self.assertEqual(loads, [0, 10])
        with self.assertRaisesRegex(RuntimeError, "neither labelled by the teacher nor of the frame"):
            ahead("d0|region:0001")  # an earlier frame's key must already be in the teacher's evidence
        evidence = {"d0|region:0001": "Mug|1", "d0|region:0002": None, "d10|region:0001": "Shelf|2"}
        self.assertEqual(ahead.verify(evidence), {"frames_loaded": 2, "given": 3, "differing": 1,
                                                  "first_differing": ["d10|region:0001"]})
        self.assertEqual(ahead.verify({})["differing"], 3)  # a key the teacher never labelled differs, None included


class Job(Tree):
    def test_frozen_job_end_to_end(self) -> None:
        job = self.job("instance", "frozen")
        self.assertEqual(self.run_job(job), 0)
        self.assertEqual(replay.job_state(Path(job["out"])), "done")
        receipt, row = self.receipt(job), self.row(job)
        self.assertEqual((receipt["status"], receipt["checks_passed"], receipt["frames"]), ("succeeded", True, 3))
        self.assertEqual(sorted(receipt["outputs"]), sorted([f"audit/{EPISODES[0]}/{ARM}/node_audit.json", "history.json.gz",
                                                             "p2_04.json", "truth.json.gz"]))
        truth = row["truth"]
        self.assertTrue(truth["rebuilt_identical"])
        self.assertEqual(truth["object_table_sha256"], common.file_sha256(self.raw / EPISODES[0] / "provenance" / "object_table.json"))
        self.assertEqual((truth["window"], truth["on"]["support"], truth["on"]["floor"], truth["on"]["interventions"]["move"]),
                         ([1, 1], 1, 5, 1))  # the unexecuted move of the television is not read
        self.assertEqual((truth["destination"]["judged"], truth["destination"]["consistent"]), (1, 1))
        self.assertEqual((truth["part_of"]["parts"], truth["part_of"]["base_is_an_object"]), (1, 1))
        self.assertEqual(truth["clock"]["on"]["observable_edges"], 1)
        self.assertEqual(truth["clock"]["part_of"]["observable_edges"], 1)
        self.assertEqual(truth["rug_like_types"], {"Rug": 1})
        self.assertEqual(row["edges"]["on"]["O-E"]["tp"], 2)  # frames 0 and 1; from frame 2 the mug's truth is the desk
        self.assertEqual((row["object_view"]["node_f1"], row["object_view"]["idf1"], row["object_view"]["node_view"]),
                         (0.5, 1.0, None))
        self.assertEqual(row["mechanism"], {"ledger_matches_memory": True, "truth_rows_stable": True, "ahead_labels": None,
                                            "object_scorer": None, "base_digest": None, "passed": True})
        tables = common.load_json_gz(Path(job["out"]) / p2_04_job.TRUTH_FILE)
        self.assertEqual(tables["digest"], truth["digest"])
        self.assertEqual([(r["child"], r["parent"], r["from_frame"], r["until_frame"]) for r in tables["on"] if r["kind"] == "support"],
                         [(MUG, SHELF, 0, 2), (MUG, DESK, 2, None)])
        self.assertEqual([(r["child"], r["parent"]) for r in tables["part_of"]], [(PART, SHELF)])
        history = common.load_json_gz(Path(job["out"]) / p2_04_job.HISTORY_FILE)
        self.assertEqual(len(history["transaction_log"]), 3)

    def test_inconsistent_destination_is_counted_not_failed(self) -> None:
        job = self.job("instance", "frozen")
        self.assertEqual(self.run_job(job, mug_position=[9.0, 1.0, 9.0]), 0)
        self.assertEqual(self.row(job)["truth"]["destination"]["inconsistent"], [MUG])

    def test_fold_and_compose_jobs(self) -> None:
        fold, composed = self.job("sam2", "fold"), self.job("sam2", "compose")
        self.assertEqual((self.run_job(fold), self.run_job(composed)), (0, 0))
        row = self.row(fold)
        self.assertEqual(row["fold"], {"merges": 1, "merged_sources": 1, "repairs_changing_memory": 1})
        self.assertEqual((row["compose"], row["edges"], row["object_view"]["node_f1"]), (None, None, 0.56))
        row = self.row(composed)
        self.assertEqual(row["mechanism"]["ahead_labels"]["differing"], 0)
        self.assertGreater(row["mechanism"]["ahead_labels"]["given"], 0)
        self.assertEqual(row["mechanism"]["object_scorer"], {"frames": 1, "differing": 0, "first_differing": []})
        self.assertEqual((row["compose"]["exempt_pairs"], row["compose"]["composites_at_end"]), (1, 1))
        # the object view is scored by the object-view frames, the node view by the audit's own report
        self.assertEqual((row["object_view"]["node_f1"], row["object_view"]["node_view"]["node_f1"]), (0.75, 0.5))
        self.assertEqual(row["object_view"]["idf1"], 1.0)
        self.assertLess(row["object_view"]["node_view"]["idf1"], 1.0)
        self.assertEqual(self.row(fold)["truth"]["digest"], row["truth"]["digest"])

    def test_wrong_ahead_labels_fail_the_job_and_keep_its_outputs(self) -> None:
        job = self.job("sam2", "compose")
        self.assertEqual(self.run_job(job, ahead_label="Mug|1"), 1)
        receipt = self.receipt(job)
        self.assertEqual((receipt["status"], receipt["checks_passed"]), ("failed", False))
        self.assertIn("a mechanism check failed", receipt["error"])
        self.assertGreater(self.row(job)["mechanism"]["ahead_labels"]["differing"], 0)
        self.assertEqual(replay.job_state(Path(job["out"])), "failed")
        self.assertEqual(p2_04.check_failures([job]), [job["job_id"]])

    def test_base_digest_is_compared_when_a_released_job_is_named(self) -> None:
        job = self.job("instance", "frozen", p2_02_out=str(self.root / "p2-02-out"))
        self.assertEqual(Path(job["base_job"]), self.root / "p2-02-out" / "jobs" / "p2_dev" / "instance" / EPISODES[0]
                         / "s7" / "frozen" / "p2_job.json")
        common.write_json(job["base_job"], {"first_paper": {"final_memory_digest": "0" * 64}})
        self.assertEqual(self.run_job(job), 1)
        self.assertFalse(self.row(job)["mechanism"]["base_digest"]["identical"])
        self.assertIsNone(self.job("sam2", "frozen", p2_02_out=str(self.root / "p2-02-out"))["base_job"])

    def test_missing_object_table_is_refused(self) -> None:
        job = self.job("instance", "frozen")
        (self.raw / EPISODES[0] / "provenance" / "object_table.json").unlink()
        self.assertEqual(self.run_job(job), 1)
        self.assertIn("ruling Q11", self.receipt(job)["error"])
        self.assertFalse((Path(job["out"]) / p2_04_job.ROW_FILE).exists())


class Stage(Tree):
    def test_jobs_of_the_registered_readings(self) -> None:
        jobs = self.jobs()
        self.assertEqual(sorted({(j["front_end"], j["p4_variant"]) for j in jobs}),
                         [("instance", "frozen"), ("sam2", "compose"), ("sam2", "fold"), ("sam2", "frozen")])
        self.assertEqual(len(jobs), 8)
        job = self.job("sam2", "compose")
        p02 = replay.load_protocol()
        self.assertEqual(job["job_id"], f"p2_dev/sam2/{EPISODES[0]}/s7/compose")
        self.assertEqual((job["variant"], job["seed"], job["config"], job["frozen_commit"], job["dedup_period"]),
                         ("frozen", 7, p02["frozen"]["front_ends"]["sam2"]["config"], p02["frozen"]["commit"], 10))
        self.assertEqual((job["min_pixels"], job["whole_min_share"], job["destination_pad_m"], job["object_table"]),
                         (196, 0.9, 0.25, "provenance/object_table.json"))
        argv = job["audit_argv"]
        self.assertEqual(Path(p2_04_job.audit_flag(argv, "--cache-root")),
                         Path(self.args.data_root) / "vsmt_caches" / "s3-02-sam2-3f6ef1d" / "train")
        self.assertEqual((p2_04_job.audit_flag(argv, "--mask-source"), p2_04_job.audit_flag(argv, "--manifest-split")),
                         ("sam2", "train"))
        self.assertEqual(Path(p2_04_job.audit_flag(argv, "--heads")).parts[-4:], ("round1", "VSMT-lean", "s7", "weights_grouped.json"))
        self.assertEqual(p2_04_job.object_table_path(job), self.raw / EPISODES[0] / "provenance" / "object_table.json")
        self.assertEqual([j["episode_id"] for j in replay.ordered(jobs)][0], EPISODES[1])  # the larger episode first
        self.assertEqual(len(self.jobs(episode=[EPISODES[1]], front_end=["sam2"])), 3)
        with self.assertRaisesRegex(common.EntryRefusal, "not in the p2_dev readings"):
            self.jobs(episode=["no-such-episode"])

    def test_run_conditions(self) -> None:
        # ruling K1 of 2026-12-07: the repository's run record is the approved K1 record
        self.assertEqual(p2_04.run_conditions(self.protocol)["freeze_record"], "configs/p2/p2_04_run_k1.json")
        protocol = copy.deepcopy(self.protocol)
        protocol["run_condition"]["freeze_record"] = str(self.root / "missing.json")
        with self.assertRaisesRegex(common.EntryRefusal, "no P2-04 run before the P2-S2 freeze record"):
            p2_04.run_conditions(protocol)
        freeze = self.root / "freeze.json"
        protocol["run_condition"]["freeze_record"] = str(freeze)
        common.write_json(freeze, {"status": "draft"})
        with self.assertRaisesRegex(common.EntryRefusal, "has status draft"):
            p2_04.run_conditions(protocol)
        common.write_json(freeze, {"status": "approved"})
        protocol["derived"]["approved"] = False
        with self.assertRaisesRegex(common.EntryRefusal, "derived rule of the protocol is not approved"):
            p2_04.run_conditions(protocol)
        protocol["derived"]["approved"] = True
        self.assertEqual(p2_04.run_conditions(protocol)["freeze_sha256"], common.file_sha256(freeze))

    def test_protocol_guards(self) -> None:
        broken = copy.deepcopy(self.protocol)
        broken["readings"][1]["variants"] = ["fold", "compose"]
        with mock.patch.object(p2_04.common, "load_json", return_value=broken), \
                self.assertRaisesRegex(common.EntryRefusal, "reading sam2 has variants"):
            p2_04.load_protocol()

    def run_arguments(self) -> list[str]:
        return ["run", "--data-root", self.args.data_root, "--out", self.args.out, "--frozen-root", self.args.frozen_root,
                "--min-free-gib", "0"]

    def test_run_is_refused_before_the_freeze_record(self) -> None:
        with mock.patch.object(p2_04.replay, "run_pool") as pool:
            self.assertEqual(p2_04.main(self.run_arguments()), 2)
        pool.assert_not_called()
        self.assertFalse(Path(self.args.out).exists())

    def test_run_uses_the_p2_02_pool_and_stops_on_a_mechanism_failure(self) -> None:
        clean = {"commit": "abc1234", "dirty": False}
        jobs = self.jobs()
        for job in jobs:
            self.run_job(job, ahead_label="Mug|1" if job["job_id"].endswith(f"{EPISODES[0]}/s7/compose") else None)
        with mock.patch.object(p2_04, "run_conditions", return_value={"derived_approved": True}), \
                mock.patch.object(p2_04.common, "code_state", return_value=clean), \
                mock.patch.object(p2_04.replay, "preflight", return_value=clean), \
                mock.patch.object(p2_04.common, "resources", return_value={"vcpu": 4, "memory_bytes": 16 * 2 ** 30}), \
                mock.patch.object(p2_04.replay, "run_pool", return_value={"planned": 0}) as pool, \
                mock.patch.object(p2_04.replay, "JOB_SCRIPT", replay.JOB_SCRIPT):  # restored afterwards
            self.assertEqual(p2_04.main(self.run_arguments()), 3)
            self.assertEqual(replay.JOB_SCRIPT, p2_04.JOB_SCRIPT)
            self.assertEqual(pool.call_args.kwargs["workers"], 2)
            self.assertEqual(len(pool.call_args.args[0]), 8)
            self.assertEqual(p2_04.main([*self.run_arguments(), "--per-worker-gib", "8", "--front-end", "instance"]), 0)
            self.assertEqual((pool.call_args.kwargs["workers"], len(pool.call_args.args[0])), (1, 2))
        run = common.load_json(Path(self.args.out) / "run.json")
        self.assertEqual((run["complete"], run["states"], run["jobs_by_reading"]),
                         (True, {"done": 2}, {"p2_dev/instance/frozen": 2}))

    def report_arguments(self) -> list[str]:
        return ["report", "--data-root", self.args.data_root, "--out", self.args.out,
                "--export", str(self.root / "results" / "p2_04_inventory_test.json")]

    def test_report_evaluates_the_checks_and_sums_the_inventory(self) -> None:
        for job in self.jobs():
            self.assertEqual(self.run_job(job), 0)
        fast = {**self.protocol, "bootstrap": {**self.protocol["bootstrap"], "iterations": 200}}
        with mock.patch.object(p2_04, "load_protocol", return_value=fast):
            self.assertEqual(p2_04.main(self.report_arguments()), 0)
        report = common.load_json(self.report_arguments()[-1])
        self.assertEqual((report["step"], report["jobs"], report["job_commit"], report["set"]), ("P2-04-0", 8, "abc1234", "p2_dev"))
        self.assertEqual(report["protocol_sha256"], common.file_sha256(p2_04.PROTOCOL_PATH))
        one, two, three = (report["checks"][name] for name in ("check_1_truth_build", "check_2_budget", "check_3_upper_bound"))
        self.assertTrue(one["digests"]["passed"] and one["on_has_truth"] and one["part_of_has_truth"])
        self.assertEqual((one["destination"]["judged"], one["part_bases"]["parts"]), (2, 2))
        self.assertEqual((two["on_edges"]["count"], two["on_edges"]["houses_with_any"], two["on_edges"]["passed"]), (2, 2, False))
        self.assertEqual((two["pieces"]["count"], two["pieces"]["houses_read"]), (0, 2))  # read on the SAM 2.1 frozen rows
        self.assertEqual(sorted(three["edges"]), ["instance:on", "instance:part_of", "sam2:on", "sam2:part_of"])
        self.assertEqual(three["composition"]["houses"], 2)
        self.assertAlmostEqual(three["composition"]["comparisons"]["compose_minus_frozen:node_f1"]["mean_advantage"], 0.25)
        instance = report["inventory"]["instance"]
        self.assertEqual((instance["episodes"], instance["frames"], instance["truth_tables"]["on"]["support"]), (2, 6, 2))
        self.assertEqual(instance["observable"]["on"]["observable_edges"], 2)
        self.assertEqual(instance["rug_like_types"], {"names": ["rug", "carpet", "mat"], "objects_by_type": {"Rug": 2},
                                                      "houses_with_any": 2})
        self.assertEqual(instance["object_types"]["Shelf"], 4)
        self.assertEqual(report["oracles"]["sam2:fold"]["counters"]["merges"], 2)
        self.assertEqual(report["oracles"]["sam2:compose"]["counters"]["exempt_pairs"], 2)
        self.assertEqual(report["oracles"]["sam2:compose"]["node_view"]["mean_house_node_f1"], 0.5)
        self.assertIsNone(report["oracles"]["instance:frozen"]["counters"])
        self.assertEqual(report["mechanism"]["ahead_labels"]["differing"], 0)
        self.assertEqual((report["mechanism"]["object_scorer"]["jobs"], report["mechanism"]["passed"]), (2, True))
        self.assertEqual(len(report["episode_rows"]), 8)
        self.assertIn("derived", report["notes"])
        json.dumps(report)

    def test_report_refuses_unfinished_jobs(self) -> None:
        self.assertEqual(self.run_job(self.job("instance", "frozen")), 0)
        self.assertEqual(p2_04.main(self.report_arguments()), 2)
        self.assertFalse(Path(self.report_arguments()[-1]).exists())


if __name__ == "__main__":
    unittest.main()
