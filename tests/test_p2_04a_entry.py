"""P2-04 Stage A entry: the replay job (``ops/p2/p2_04a_job.py``) and the stage (``ops/p2/p2_04a.py``) on a stand-in
episode tree.

The tree holds the provenance files the truth builder reads.  The frozen node audit is replaced by the stand-in runner
of ``test_p2_04_observer`` (frames committed by the frozen executor, a stand-in teacher) with the job's own edge
layers around its ``CompositionObserver``; the job's other steps run as on the server.  The episode: a mug stands on a
shelf for four frames; the repair period is two frames.  CPU only; no frozen worktree, cache or private frame is read.
"""
from __future__ import annotations

import argparse
import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_common as common  # noqa: E402
import p2_02_replay as replay  # noqa: E402
import p2_04_job  # noqa: E402
import p2_04a  # noqa: E402
from identity_revision import p2_04a_candidates as cand  # noqa: E402
import p2_04a_job  # noqa: E402
import test_p2_04_observer as stand_in  # noqa: E402

from identity_revision import p2_04a_arms as arms  # noqa: E402
from identity_revision import p2_04a_observer as layer_module  # noqa: E402
from identity_revision import p2_04_truth as truth  # noqa: E402

MUG, SHELF = stand_in.MUG, stand_in.SHELF
EPISODES = ("procthor10k-0.1.2-train-00112", "procthor10k-0.1.2-train-00145")
ARM = "VSMT-lean"
OBJECT_TABLE = {"objects": [{"object_id": MUG, "parent_receptacle": SHELF, "parent_receptacles": [SHELF]},
                            {"object_id": SHELF, "parent_receptacle": None, "parent_receptacles": ["Floor"]}]}
SHAPE = (16, 16)
PERIOD = 2
PERSISTENCE = {"initial_log_odds": 2.0, "decay_per_frame": 0.05, "confirmation_gain": 1.0, "contradiction_weight": 1.5}
CLEAN = {"commit": "abc1234", "dirty": False}


def mask(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    out = np.zeros(SHAPE, dtype=bool)
    out[r0:r1, c0:c1] = True
    return out


def checks_receipt(*, room: bool) -> dict:
    """A passed checks receipt of the on edge, with or without room for heads (check 5)."""

    return {"passed": True, "train_heads": room, "check_5_ceiling": {"train_heads": room}, "mechanism": {"passed": True}}


class ReportingTeacher(stand_in.Teacher):
    def episode_report(self) -> dict:
        return {"report": {"node_prf1": {"node_f1": 0.75, "frames": len(self.frames)}, "node_prf1_iou": {"node_f1": 0.7}}}


def replay_stand_in(spec: dict, on_rows: list, *, scorer: object = None, persistence: dict | None = None,
                    frames: int = 4, ids: tuple[str, str] = (MUG, SHELF)) -> dict:
    """In place of ``p2_04a_job.replay_episode``: the mug on the shelf through the frozen executor, the P2-04-0
    observer and the job's edge layers (repair period 2).  ``ids``: the private instance IDs of the mug and the shelf."""

    MUG, SHELF = ids  # noqa: N806  (the frames below name the two instances)

    run = stand_in.FakeRunner("frozen", dedup=None, on_rows=list(on_rows))
    run.teacher.__class__ = ReportingTeacher
    slot: dict = {}
    layers = p2_04a_job.build_layers({**spec, "dedup_period": PERIOD}, on_rows=on_rows, masks_slot=slot, scorer=scorer,
                                     persistence=persistence)
    run.observer = layer_module.LayeredObserver(run.observer, layers)
    shelf = stand_in.frag("region:0001", [0.0, 0.0, 0.0], [2.0, 1.0, 1.0], [0.0, 1.0, 0.0])
    mug = stand_in.frag("region:0002", [0.5, 1.0, 0.4], [0.6, 1.1, 0.5])
    masks = {"masks": np.stack([mask(5, 8, 1, 11), mask(2, 5, 4, 7)])}  # the shelf, then the mug resting on it
    seen = {MUG: 300, SHELF: 900}
    e_shelf = e_mug = None
    for n in range(frames):
        seed = f"f{n + 1}"
        a, b = shelf | {"fragment_id": f"region:{2 * n + 1:04d}"}, mug | {"fragment_id": f"region:{2 * n + 2:04d}"}
        slot.update({"frame_digest": stand_in.digest(seed), "fragment_ids": [a["fragment_id"], b["fragment_id"]], "masks": masks})
        if n == 0:
            run.frame(seed, [("BIRTH", a, SHELF), ("BIRTH", b, MUG)], visibility=seen)
            e_shelf, e_mug = run.births()
        else:
            run.frame(seed, [("BIND", a, SHELF, e_shelf), ("BIND", b, MUG, e_mug)], visibility=seen)
    memory = run.state["memory"]
    payload = {"report": {"node_prf1": {"node_f1": 0.5}, "node_prf1_iou": {"node_f1": 0.4}},
               "final_memory_digest": memory["memory_digest"], "trajectory_sha256": "t" * 64, "frames": int(memory["tick"]),
               "final_entities_by_state": {"active": len(memory["entities"])}, "decomposition_totals": {}}
    audit = Path(spec["out"]) / "audit" / spec["episode_id"] / spec["arm"] / p2_04a_job.AUDIT_FILE
    common.write_json(audit, payload)
    return {"observer": run.observer, "teacher": run.teacher, "audit_file": audit, "payload": payload, "run_seconds": 0.1}


class Tree(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.args = argparse.Namespace(data_root=str(self.root / "data"), out=str(self.root / "out"),
                                       frozen_root=str(self.root / "frozen"), p2_04_out=None, p2_02_out=None,
                                       p2_03b_out=None, episode=None)
        restore = replay.load_protocol()["inputs"]["restore"]
        for split in ("p2_dev", "validation"):
            for episode in EPISODES:
                provenance = self.root / "data" / restore[split]["raw"] / episode / "provenance"
                common.write_json(provenance / "object_table.json", OBJECT_TABLE)
                common.write_json(provenance / "interventions.json", {"executed": []})
        self.houses = {"training": [EPISODES[0]], "selection": [EPISODES[1]], "rule": "stand-in"}
        for patch in (mock.patch.object(p2_04a.side_entry, "episodes_of", side_effect=lambda protocol, front, split: {
                          episode: 4 + n for n, episode in enumerate(EPISODES)}),
                      mock.patch.object(p2_04a, "harvest_houses", return_value=self.houses),
                      mock.patch.object(p2_04a.common, "code_state", return_value=CLEAN),
                      mock.patch.object(p2_04_job, "prepare_frozen", return_value=common),
                      mock.patch.object(p2_04_job, "geometry_rows", return_value=[])):
            patch.start()
            self.addCleanup(patch.stop)

    def ctx(self, **extra: object) -> dict:
        return p2_04a.context(argparse.Namespace(**{**vars(self.args), **extra}))

    def jobs(self, step: str, front: str = "instance", *, train_heads: bool = False, **extra: object) -> list[dict]:
        return p2_04a.step_jobs(self.ctx(**extra), step, front, base="frozen", train_heads=train_heads)

    def run_job(self, job: dict, **arguments: object) -> int:
        spec = replay.write_spec(job)
        with mock.patch.object(p2_04a_job, "replay_episode",
                               side_effect=lambda s, rows, **kw: replay_stand_in(s, rows, **{**kw, **arguments})):
            return p2_04a_job.main(["--spec", str(spec)])

    def row(self, job: dict) -> dict:
        return common.load_json(Path(job["out"]) / p2_04a_job.ROW_FILE)

    def receipt(self, job: dict) -> dict:
        return common.load_json(Path(job["out"]) / p2_04a_job.RECEIPT_FILE)

    def record(self, **changes: object) -> dict:
        """A protocol whose run record is a file of the tree."""

        body = {"schema_version": p2_04a.RUN_RECORD_SCHEMA, "status": "approved", "decision": "stand-in",
                "steps": {step: list(p2_04a.FRONT_ENDS) for step in p2_04a.RUN_STEPS},
                "base": {front: "frozen" for front in p2_04a.FRONT_ENDS}, **changes}
        path = self.root / "run_record.json"
        common.write_json(path, body)
        protocol = copy.deepcopy(p2_04a.load_protocol())
        protocol["stage"]["run_record"] = str(path)
        return protocol

    def without_record(self) -> dict:
        """The protocol with its run record pointing at a file that does not exist (no go)."""

        protocol = copy.deepcopy(p2_04a.load_protocol())
        protocol["stage"]["run_record"] = str(self.root / "no_run_record.json")
        return protocol

    def allow(self) -> None:
        """Every step allowed, as after a go."""

        protocol = self.record()
        patch = mock.patch.object(p2_04a, "load_protocol", return_value=protocol)
        patch.start()
        self.addCleanup(patch.stop)

    def command(self, *argv: str) -> int:
        return p2_04a.main([*argv, "--data-root", self.args.data_root, "--out", self.args.out])


class Specs(Tree):
    def test_the_protocol_file_holds_the_entrys_constants(self) -> None:
        protocol = p2_04a.load_protocol()
        self.assertEqual(protocol["stage"], p2_04a.stage_constants())
        self.assertEqual(protocol["stage"]["wired_bases"], ["frozen"])
        self.assertTrue(protocol["status"]["constants_approved"])
        record = common.load_json(common.ROOT / protocol["stage"]["run_record"])  # the go of 2026-12-15
        self.assertEqual((record["status"], record["steps"], record["base"]),
                         ("approved", {"ceilings": ["instance", "sam2"], "checks": ["instance", "sam2"]},
                          {"instance": "frozen", "sam2": "frozen"}))
        for step in ("harvest_r0", "train_t0", "validate", "report"):
            with self.assertRaisesRegex(common.EntryRefusal, f"does not allow step {step}"):
                p2_04a.run_conditions(protocol, step, "instance")
        broken = copy.deepcopy(protocol)
        broken["stage"]["steps"]["validate"]["arms"] = ["rule"]
        with mock.patch.object(p2_04a.common, "load_json", return_value=broken), \
                self.assertRaisesRegex(common.EntryRefusal, "stage block differs"):
            p2_04a.load_protocol()

    def test_jobs_of_each_step(self) -> None:
        p02 = replay.load_protocol()
        ceilings = self.jobs("ceilings", p2_04_out=str(self.root / "p2-04"))
        self.assertEqual(len(ceilings), 2)
        job = ceilings[0]
        self.assertEqual(job["job_id"], f"ceilings/instance/p2_dev/{EPISODES[0]}/s7")
        self.assertEqual((job["arms"], job["count_persistence"], job["keep_rows"], job["label_rows"], job["base"]),
                         (["rule", "T-E"], [], True, True, "frozen"))
        self.assertEqual((job["types"], job["dedup_period"], job["min_pixels"], job["frozen_commit"]),
                         (["on_link", "on_unlink"], 10, 196, p02["frozen"]["commit"]))
        self.assertEqual(Path(job["base_job"]), self.root / "p2-04" / "jobs" / "p2_dev" / "instance" / EPISODES[0] / "s7"
                         / "frozen" / "p2_04.json")
        self.assertEqual(Path(job["out"]), Path(self.args.out) / "jobs" / "ceilings" / "instance" / "p2_dev" / EPISODES[0] / "s7")
        self.assertEqual(p2_04_job.audit_flag(job["audit_argv"], "--manifest-split"), "train")
        self.assertEqual([j["episode_id"] for j in replay.ordered(ceilings)][0], EPISODES[1])  # the larger episode first
        r0 = self.jobs("harvest_r0", p2_03b_out=str(self.root / "p2-03b"))[0]
        self.assertEqual((r0["arms"], r0["count_persistence"], r0["split"], r0["heads_payload"]), (["rule"], ["rule"], "train", None))
        self.assertEqual(Path(r0["base_job"]).parts[-5:], ("train", EPISODES[0], "s7", "observe", "p2_job.json"))
        r1 = self.jobs("harvest_r1")[0]
        self.assertEqual((r1["arms"], Path(r1["heads_payload"])), (["learned"], Path(self.args.out) / "heads" / "instance" / "t0" / "s7.json"))
        self.assertIsNone(r1["base_job"])
        plain = self.jobs("validate")
        self.assertEqual((len(plain), plain[0]["arms"], plain[0]["heads_payload"], plain[0]["keep_rows"]),
                         (10, ["rule", "persist", "T-E"], None, False))
        learned = self.jobs("validate", train_heads=True, p2_02_out=str(self.root / "p2-02"))
        self.assertEqual(learned[1]["arms"], ["rule", "persist", "T-E", "LinkOnly", "learned", "NoVersion"])
        self.assertEqual((learned[1]["seed"], Path(learned[1]["heads_payload"]).parts[-2:]), (19, ("t1", "s19.json")))
        self.assertEqual(Path(learned[1]["persistence_file"]), Path(self.args.out) / "persistence" / "instance.json")
        self.assertEqual(Path(learned[1]["base_job"]).parts[-6:], ("validation", "instance", EPISODES[0], "s19", "frozen", "p2_job.json"))
        self.assertEqual(p2_04_job.audit_flag(learned[1]["audit_argv"], "--manifest-split"), "validation")
        self.assertEqual(len(self.jobs("validate", "sam2")), 2)  # SAM 2.1: seed 7 only
        self.assertEqual(len(self.jobs("ceilings", episode=[EPISODES[1]])), 1)
        with self.assertRaisesRegex(common.EntryRefusal, "episodes not in ceilings"):
            self.jobs("ceilings", episode=["no-such-episode"])

    def test_the_harvest_keeps_the_training_and_selection_houses(self) -> None:
        self.houses["selection"] = []
        self.assertEqual([j["episode_id"] for j in self.jobs("harvest_r0")], [EPISODES[0]])

    def test_run_conditions(self) -> None:
        with self.assertRaisesRegex(common.EntryRefusal, "no_run_record.json is missing"):
            p2_04a.run_conditions(self.without_record(), "ceilings", "instance")
        conditions = p2_04a.run_conditions(self.record(), "ceilings", "instance")
        self.assertEqual((conditions["base"], conditions["decision"]), ("frozen", "stand-in"))
        with self.assertRaisesRegex(common.EntryRefusal, "does not allow step validate on sam2"):
            p2_04a.run_conditions(self.record(steps={"validate": ["instance"]}), "validate", "sam2")
        with self.assertRaisesRegex(common.EntryRefusal, "names base memory CR for instance"):
            p2_04a.run_conditions(self.record(base={"instance": "CR", "sam2": "frozen"}), "ceilings", "instance")
        with self.assertRaisesRegex(common.EntryRefusal, "not an approved"):
            p2_04a.run_conditions(self.record(status="draft"), "ceilings", "instance")
        unapproved = self.record()
        unapproved["status"]["constants_approved"] = False
        with self.assertRaisesRegex(common.EntryRefusal, "constants of the protocol are not approved"):
            p2_04a.run_conditions(unapproved, "ceilings", "instance")

    def test_every_step_is_refused_without_the_run_record(self) -> None:
        with mock.patch.object(p2_04a.replay, "run_pool") as pool, \
                mock.patch.object(p2_04a, "load_protocol", return_value=self.without_record()):
            for argv in (("ceilings", "--front-end", "instance"), ("checks", "--front-end", "instance"),
                         ("harvest", "--front-end", "sam2", "--round", "r0"), ("train", "--front-end", "instance", "--round", "t0"),
                         ("validate", "--front-end", "instance"), ("report",),
                         ("recheck", "--front-end", "instance", "--step", "ceilings", "--episode-id", EPISODES[0])):
                self.assertEqual(self.command(*argv), 2, argv)
        pool.assert_not_called()
        self.assertFalse(Path(self.args.out).exists())


class Job(Tree):
    def test_ceiling_job_end_to_end(self) -> None:
        job = self.jobs("ceilings")[0]
        self.assertEqual(self.run_job(job), 0)
        self.assertEqual(replay.job_state(Path(job["out"])), "done")
        receipt, row = self.receipt(job), self.row(job)
        self.assertEqual((receipt["status"], receipt["checks_passed"], receipt["frames"], receipt["arms"]),
                         ("succeeded", True, 4, ["rule", "T-E"]))
        files = [f"arms/{arm}/{name}" for arm in ("rule", "T-E") for name in p2_04a_job.ARM_FILES]
        self.assertEqual(sorted(receipt["outputs"]), sorted([f"audit/{EPISODES[0]}/{ARM}/node_audit.json", "p2_04a.json", *files]))
        for arm in ("rule", "T-E"):
            block = row["arms"][arm]
            # linked at tick 2: the open edge is scored in frames 1 to 3; the truth edge is observable in all four
            self.assertEqual((block["edge_counts"]["tp"], block["edge_counts"]["predicted"], block["edge_counts"]["truth_observable"]),
                             (3, 3, 4), arm)
            self.assertAlmostEqual(block["edge_prf"]["f1"], 6 / 7)
            self.assertEqual((block["sealed_ticks"], block["rows"], block["violations"]), (2, 1, 0))
            self.assertEqual(block["candidate_recall"], {"truth_observable": 1, "offered": 1, "recall": 1.0, "min": 0.8})
            self.assertEqual(block["amortization"]["on_link"], {"rows": 1, "positives": 1, "accepted": 1, "disagree": 0,
                                                                "false_accept": 0, "missed_positive": 0})
            self.assertIsNone(block["empty_store_when_nothing_executes"])
        self.assertEqual([(row["arms"][arm]["store_size"]["edges_open"], row["arms"][arm]["store_size"]["edges_closed"])
                          for arm in ("rule", "T-E")], [(1, 0), (1, 0)])
        self.assertEqual(row["base_edges"]["O-E"]["tp"], 4)
        self.assertEqual(sorted(row["base_edges"]), ["O-E", "derived.extent", "derived.top"])
        self.assertEqual((row["node"]["node_f1"], row["node"]["idf1"], row["base"], row["period"]), (0.5, 1.0, "frozen", 10))
        self.assertEqual(row["evidence_counts"]["frames"], 4)  # one feed for the two layers
        self.assertEqual(row["mechanism"], {"ledger_matches_memory": True, "truth_rows_stable": True, "base_digest": None,
                                            "seal_chains_verified": ["T-E", "rule"], "violations": {"T-E": 0, "rule": 0},
                                            "non_empty_store_without_execution": [], "passed": True})
        folder = p2_04a_job.arm_dir(Path(job["out"]), "T-E")
        sealed = common.load_json_gz(folder / "candidates.json.gz")
        self.assertEqual([len(entry["candidates"]) for entry in sealed], [1, 0])  # the open edge removes its child's row
        labels = common.load_json_gz(folder / "labels.json.gz")
        self.assertTrue(next(iter(labels[0]["labels"].values()))["positive"])
        edges = common.load_json_gz(folder / "edges.json.gz")
        self.assertEqual(sorted(edges), sorted(p2_04a_job.EDGE_FIELDS))
        self.assertEqual(len(edges["store"]["edges"]), 1)

    def test_a_job_with_part_of_rows_keeps_the_on_block_and_adds_the_part_of_block(self) -> None:
        job = self.jobs("ceilings")[0]
        self.assertEqual(self.run_job(job), 0)
        alone = self.row(job)
        geometry = [{"object_id": SHELF, "asset_id": "Shelf_3"}, {"object_id": MUG, "asset_id": "Mug_1"},
                    {"object_id": "Drawer|1|0___0", "asset_id": ""}]
        both = {**job, "types": ["on_link", "on_unlink", "part_of_link", "part_of_unlink"]}
        with mock.patch.object(p2_04_job, "geometry_rows", return_value=geometry):
            self.assertEqual(self.run_job(both), 0)
        row = self.row(both)
        for arm in ("rule", "T-E"):
            block = dict(row["arms"][arm])
            part = block.pop("part_of")
            self.assertEqual(block["edge_counts"], alone["arms"][arm]["edge_counts"], arm)
            self.assertEqual(block["change_counts"], alone["arms"][arm]["change_counts"], arm)
            self.assertEqual((part["edge_counts"]["predicted"], part["change_counts"], part["pairs"]), (0, None, []))
            self.assertEqual(sorted(part["amortization"]), ["closed_without_a_row", "part_of_link", "part_of_unlink"])
        self.assertEqual(sorted(row["base_edges_by_type"]["part_of"]), ["O-E", "derived.box", "derived.box_cosine"])
        self.assertEqual(row["assets"], {"house": ["Mug_1", "Shelf_3"], "instances": {MUG: "Mug_1", SHELF: "Shelf_3"}})
        self.assertNotIn("assets", alone)

    def test_validation_job_drops_the_rows_and_keeps_their_seals(self) -> None:
        common.write_json(p2_04a.persistence_path(self.args.out, "sam2"), {"split": "train", "parameters": PERSISTENCE})
        job = self.jobs("validate", "sam2")[0]
        self.assertEqual(self.run_job(job), 0)
        row = self.row(job)
        self.assertEqual(sorted(row["arms"]), ["T-E", "persist", "rule"])
        self.assertEqual(row["arms"]["persist"]["persistence_parameters"], PERSISTENCE)
        self.assertEqual(row["persistence_sha256"], job["persistence_sha256"])
        sealed = common.load_json_gz(p2_04a_job.arm_dir(Path(job["out"]), "persist") / "candidates.json.gz")
        self.assertEqual([(entry["rows"], sorted(entry)) for entry in sealed],
                         [(1, ["previous", "rows", "rows_sha256", "seal", "tick"]), (0, ["previous", "rows", "rows_sha256", "seal", "tick"])])
        self.assertEqual(row["arms"]["persist"]["last_seal"], sealed[-1]["seal"])

    def test_a_changed_persistence_file_and_an_unwired_base_are_refused(self) -> None:
        path = p2_04a.persistence_path(self.args.out, "sam2")
        common.write_json(path, {"split": "train", "parameters": PERSISTENCE})
        job = self.jobs("validate", "sam2")[0]
        common.write_json(path, {"split": "train", "parameters": {**PERSISTENCE, "decay_per_frame": 0.5}})
        self.assertEqual(self.run_job(job), 1)
        self.assertIn("does not carry the registered sha256", self.receipt(job)["error"])
        other = {**self.jobs("ceilings")[1], "base": "CR"}
        self.assertEqual(self.run_job(other), 1)
        self.assertIn("base memory CR is not wired", self.receipt(other)["error"])

    def test_a_learned_arm_needs_its_heads(self) -> None:
        job = {**self.jobs("ceilings")[0], "arms": ["rule", "learned"]}
        self.assertEqual(self.run_job(job), 1)
        self.assertIn("arm learned needs a heads payload", self.receipt(job)["error"])
        with self.assertRaisesRegex(RuntimeError, "not distinct stored arms"):
            p2_04a_job.build_layers({**job, "arms": ["rule", "derived"]}, on_rows=[], masks_slot={})
        with self.assertRaisesRegex(RuntimeError, "persistence counts asked of arms the job does not run"):
            p2_04a_job.build_layers({**job, "arms": ["T-E"], "count_persistence": ["rule"]}, on_rows=[], masks_slot={})

    def test_relabelled_private_ids_leave_the_sealed_rows_and_the_stores_unchanged(self) -> None:
        """Section 7 item 10, private-perturbation invariance: the candidate rows read no private identifier."""

        spec = {**self.jobs("ceilings")[0], "arms": ["rule", "T-E", "observe"]}

        def run(mug: str, shelf: str) -> dict:
            table = {"objects": [{"object_id": mug, "parent_receptacle": shelf, "parent_receptacles": [shelf]},
                                 {"object_id": shelf, "parent_receptacle": None, "parent_receptacles": ["Floor"]}]}
            rows = truth.on_truth(table, [], None, existing=truth.episode_objects(table, ()))["rows"]
            done = replay_stand_in(spec, rows, ids=(mug, shelf))
            outputs = {layer.arm: layer.outputs() for layer in done["observer"].layers}
            return {"memory": done["payload"]["final_memory_digest"],
                    "arms": {arm: (o["candidates"], o["store_digest"],
                                   [{key: label["positive"] for key, label in entry["labels"].items()} for entry in o["labels"]])
                             for arm, o in outputs.items()}}

        first, second = run(MUG, SHELF), run("Cup|+09.99|+09.99|+09.99", "Table|-07.00|+00.00|-07.00")
        self.assertEqual(first, second)  # the labels name the private instances; their row keys and classes agree
        self.assertEqual(len(first["arms"]["rule"][0]), 2)
        self.assertTrue(first["arms"]["rule"][0][-1]["seal"])

    def test_base_digest_is_compared_and_a_difference_fails_the_job(self) -> None:
        job = self.jobs("ceilings", p2_04_out=str(self.root / "p2-04"))[0]
        common.write_json(job["base_job"], {"first_paper": {"final_memory_digest": "0" * 64}})
        self.assertEqual(self.run_job(job), 1)
        receipt = self.receipt(job)
        self.assertEqual((receipt["status"], receipt["checks_passed"]), ("failed", False))
        self.assertFalse(self.row(job)["mechanism"]["base_digest"]["identical"])
        self.assertEqual(p2_04a.check_failures([job]), [job["job_id"]])
        self.assertTrue((p2_04a_job.arm_dir(Path(job["out"]), "rule") / "edges.json.gz").is_file())  # outputs are kept


class Stage(Tree):
    def setUp(self) -> None:
        super().setUp()
        self.allow()

    def run_step(self, step: str, front: str = "instance", **arguments: object) -> list[dict]:
        jobs = self.jobs(step, front)
        for job in jobs:
            self.assertEqual(self.run_job(job, **arguments), 0)
        return jobs

    def test_ceilings_use_the_p2_02_pool_and_need_the_base_jobs(self) -> None:
        argv = ("ceilings", "--front-end", "instance", "--frozen-root", self.args.frozen_root, "--min-free-gib", "0")
        with mock.patch.object(p2_04a.replay, "preflight", return_value=CLEAN), \
                mock.patch.object(p2_04a.common, "resources", return_value={"vcpu": 4, "memory_bytes": 16 * 2 ** 30}), \
                mock.patch.object(p2_04a.replay, "run_pool", return_value={"planned": 0}) as pool, \
                mock.patch.object(p2_04a.replay, "JOB_SCRIPT", replay.JOB_SCRIPT):  # restored afterwards
            self.assertEqual(self.command(*argv), 2)  # no P2-04-0 job to check the node memory against
            pool.assert_not_called()
            base = self.root / "p2-04"
            for job in self.jobs("ceilings", p2_04_out=str(base)):
                common.write_json(job["base_job"], {"first_paper": {"final_memory_digest": "0" * 64}})
            self.assertEqual(self.command(*argv, "--p2-04-out", str(base)), 1)  # the pool ran nothing: incomplete
            self.assertEqual(p2_04a.replay.JOB_SCRIPT, p2_04a.JOB_SCRIPT)
        (jobs,), options = pool.call_args.args, pool.call_args.kwargs
        self.assertEqual((len(jobs), options["workers"]), (2, 2))  # min(4 - 2 vCPU, (16 - 8) GiB / 2.5, 2 jobs)
        log = common.load_json(p2_04a.step_path(self.args.out, "run_ceilings_instance"))
        self.assertEqual((log["jobs"], log["arms"], log["complete"], log["jobs_without_base_job"], log["conditions"]["base"]),
                         (2, ["T-E", "rule"], False, [], "frozen"))

    def test_checks_stop_for_a_ruling_on_the_stand_in_tree(self) -> None:
        self.run_step("ceilings")
        self.assertEqual(self.command("checks", "--front-end", "instance"), 3)
        body = common.load_json(p2_04a.step_path(self.args.out, "checks_instance"))
        four, five, six = body["check_4_candidate_recall"], body["check_5_ceiling"], body["check_6_label_consistency"]
        self.assertEqual((four["arms"]["T-E"]["offered"], four["arms"]["T-E"]["truth_observable"], four["passed"]), (2, 2, True))
        self.assertAlmostEqual(five["mean_house_f1"], 6 / 7)
        self.assertEqual((five["passed"], five["train_heads"], five["arm_of_the_type"]), (True, False, "rule"))
        self.assertFalse(six["passed"])  # every row was offered once: no transition to judge
        self.assertEqual((body["passed"], body["train_heads"], body["mechanism"]["passed"], body["houses"]), (False, False, True, 2))
        self.assertEqual(body["base_arms"]["O-E"]["pooled"]["f1"], 1.0)
        # the harvest waits for the ruling
        self.assertEqual(self.command("harvest", "--front-end", "instance", "--round", "r0"), 2)

    def test_checks_need_every_ceiling_job(self) -> None:
        self.assertEqual(self.run_job(self.jobs("ceilings")[0]), 0)
        self.assertEqual(self.command("checks", "--front-end", "instance"), 2)
        self.assertFalse(p2_04a.step_path(self.args.out, "checks_instance").exists())

    def test_t0_without_room_fits_the_persistence_filter_only(self) -> None:
        common.write_json(p2_04a.step_path(self.args.out, "checks_instance"),
                          checks_receipt(room=False))
        jobs = self.run_step("harvest_r0")
        counts = self.row(jobs[0])["arms"]["rule"]["persistence_counts"]
        self.assertEqual((counts["opened"], counts["opened_true"], counts["true_frames"], counts["confirm_true"]), (1, 1, 2, 2))
        self.assertIsNone(self.row(jobs[0])["arms"]["rule"]["persistence_parameters"])
        fit = {"split": "train", "parameters": PERSISTENCE}
        with mock.patch.object(arms, "fit_persistence", return_value=fit) as fitted:
            self.assertEqual(self.command("train", "--front-end", "instance", "--round", "t0"), 0)
        (summed,), options = fitted.call_args.args, fitted.call_args.kwargs
        self.assertEqual((summed, options), (counts, {"split": "train"}))  # the training house only, not the selection house
        receipt = common.load_json(p2_04a.step_path(self.args.out, "train_t0_instance"))
        self.assertEqual((receipt["train_heads"], receipt["trainings"], receipt["persistence"]["houses"]), (False, [], 1))
        self.assertEqual(common.load_json(p2_04a.persistence_path(self.args.out, "instance"))["parameters"], PERSISTENCE)
        # no head: r1 and t1 are refused, validation runs the rule arms
        self.assertEqual(self.command("harvest", "--front-end", "instance", "--round", "r1"), 2)
        self.assertEqual(self.command("train", "--front-end", "instance", "--round", "t1"), 2)
        jobs, train_heads = p2_04a.validation_jobs(self.ctx(), "instance", base="frozen")
        self.assertEqual((train_heads, jobs[0]["arms"]), (False, ["rule", "persist", "T-E"]))

    def test_groups_of_a_harvest_round(self) -> None:
        self.run_step("harvest_r0")
        groups = p2_04a.harvest_groups(self.ctx(), "instance", "r0", base="frozen")
        self.assertEqual([(g["episode"], g["house"], g["tick"], g["round"], g["arm"], len(g["rows"])) for g in groups],
                         [(episode, episode, 2, "r0", "rule", 1) for episode in EPISODES])
        self.assertTrue(all(next(iter(g["labels"].values()))["positive"] for g in groups))

    def test_t0_with_room_stops_for_rulings_on_the_stand_in_tree(self) -> None:
        common.write_json(p2_04a.step_path(self.args.out, "checks_instance"),
                          checks_receipt(room=True))
        self.run_step("harvest_r0")
        argv = ("train", "--front-end", "instance", "--round", "t0")
        self.assertEqual(self.command(*argv), 2)  # every opened edge is true: the filter's prior cannot be fitted
        fitted = mock.patch.object(arms, "fit_persistence", return_value={"split": "train", "parameters": PERSISTENCE})
        fitted.start()
        self.addCleanup(fitted.stop)
        self.assertEqual(self.command(*argv), 3)  # one positive per head: coverage needs a ruling
        stopped = common.load_json(p2_04a.step_path(self.args.out, "checks_train_instance"))
        self.assertEqual((stopped["coverage"]["status"], stopped["coverage"]["heads"]["on_link"]["status"]), ("ruling", "ruling"))
        self.assertFalse(p2_04a.step_path(self.args.out, "train_t0_instance").exists())
        self.assertTrue(p2_04a.persistence_path(self.args.out, "instance").is_file())
        self.assertEqual(self.command(*argv, "--accept-checks"), 3)  # no on_unlink row on the selection house
        stopped = common.load_json(p2_04a.step_path(self.args.out, "checks_train_t0_instance"))
        self.assertEqual(stopped["selection_rows"], {"on_link": 1, "on_unlink": 0})
        self.assertFalse(p2_04a.heads_path(self.args.out, "instance", "t0", 7).exists())
        self.assertEqual(self.command("harvest", "--front-end", "instance", "--round", "r1"), 2)  # no t0 receipt

    def test_five_seed_report_reads_rule_r_e_on_the_rule_arm(self) -> None:
        for name, body in (("checks_instance", checks_receipt(room=False)),
                           ("train_t0_instance", {"trainings": []})):
            common.write_json(p2_04a.step_path(self.args.out, name), body)
        common.write_json(p2_04a.persistence_path(self.args.out, "instance"), {"split": "train", "parameters": PERSISTENCE})
        self.assertEqual(len(self.run_step("validate")), 10)
        export = self.root / "export.json"
        self.assertEqual(self.command("report", "--front-end", "instance", "--export", str(export)), 0)
        block = common.load_json(export)["fronts"]["instance"]
        rule = block["rule"]
        self.assertEqual((rule["method"], rule["seeds"], rule["needs_ruling"], block["houses"]), ("rule", [7, 19, 31, 43, 59], True, 2))
        self.assertEqual([(c["name"], c.get("evaluable", True)) for c in rule["criteria"]],
                         [("R-E edge F1", True), ("R-E stale-edge residual", False)])
        self.assertEqual(len(block["rows"]), 10 * 6)  # three stored arms and three evaluated on the base, per job

    def test_one_seed_report_and_recheck(self) -> None:
        for name, body in (("checks_sam2", checks_receipt(room=False)),
                           ("train_t0_sam2", {"trainings": []})):
            common.write_json(p2_04a.step_path(self.args.out, name), body)
        common.write_json(p2_04a.persistence_path(self.args.out, "sam2"), {"split": "train", "parameters": PERSISTENCE})
        jobs = self.run_step("validate", "sam2")
        export = self.root / "export.json"
        self.assertEqual(self.command("report", "--front-end", "sam2", "--export", str(export)), 0)
        block = common.load_json(export)["fronts"]["sam2"]
        self.assertEqual((block["houses"], block["seeds"], block["train_heads"], block["base"]), (2, [7], False, "frozen"))
        self.assertEqual(sorted(block["column"]["pooled"]), ["O-E", "T-E", "derived.extent", "derived.top", "persist", "rule"])
        self.assertAlmostEqual(block["column"]["pooled"]["rule"]["edge"]["f1"], 6 / 7)
        self.assertEqual(block["column"]["reported"]["edge_f1"]["T-E-rule"]["mean_advantage"], 0.0)
        self.assertEqual(block["amortization"]["rule"]["on_link"]["rows"], 2)
        self.assertEqual((block["mechanism"]["jobs"], block["mechanism"]["passed"], block["node"]["mean_house_node_f1"]), (2, True, 0.5))
        self.assertEqual(self.command("report", "--front-end", "instance", "--export", str(export)), 2)  # no instance run

        def replayed(command: list[str], **kwargs: object) -> None:
            spec = common.load_json(command[-1])
            with mock.patch.object(p2_04a_job, "replay_episode", side_effect=lambda s, rows, **kw: replay_stand_in(
                    s, rows, **{**kw, "frames": frames["n"]})):
                p2_04a_job.main(["--spec", command[-1]])
            self.assertEqual(Path(spec["out"]).parts[-7:-5], ("recheck", "jobs"))

        argv = ("recheck", "--front-end", "sam2", "--step", "validate", "--episode-id", EPISODES[0],
                "--frozen-root", self.args.frozen_root)
        frames = {"n": 4}
        with mock.patch.object(p2_04a.replay, "preflight", return_value=CLEAN), \
                mock.patch.object(p2_04a.subprocess, "run", side_effect=replayed):
            self.assertEqual(self.command(*argv), 0)
            frames["n"] = 3  # another episode: the replay differs
            self.assertEqual(self.command(*argv), 3)
        target = p2_04a.job_out(Path(self.args.out) / "recheck", "validate", "sam2", "validation", EPISODES[0], 7)
        body = common.load_json(target / "recheck.json")
        self.assertEqual((body["passed"], body["row_identical"], len(body["arm_files_differing"]) > 0), (False, False, True))
        self.assertEqual(replay.job_state(Path(jobs[0]["out"])), "done")  # the original job is untouched


class PartOfStage(Tree):
    """The part_of edge switched on (``RUN_EDGE_TYPES``), as after its approval and go."""

    def setUp(self) -> None:
        super().setUp()
        self.protocol = self.record(edge_types=["on", "part_of"])
        self.protocol["stage"]["edge_types"] = ["on", "part_of"]
        types = mock.patch.object(p2_04a, "RUN_EDGE_TYPES", ("on", "part_of"))
        types.start()
        self.addCleanup(types.stop)
        self.protocol["constants_r3b"]["approved"] = True
        loaded = mock.patch.object(p2_04a, "load_protocol", return_value=self.protocol)
        loaded.start()
        self.addCleanup(loaded.stop)
        geometry = mock.patch.object(p2_04_job, "geometry_rows", return_value=[
            {"object_id": SHELF, "asset_id": "Shelf_3"}, {"object_id": MUG, "asset_id": "Mug_1"}])
        geometry.start()
        self.addCleanup(geometry.stop)

    def run_step(self, step: str, front: str = "instance") -> list[dict]:
        jobs = self.jobs(step, front)
        self.assertTrue(all(job["types"] == list(cand.TYPES) for job in jobs))
        for job in jobs:
            self.assertEqual(self.run_job(job), 0)
        return jobs

    def test_part_of_needs_its_approval_and_its_go(self) -> None:
        self.assertEqual(p2_04a.run_conditions(self.protocol, "ceilings", "instance")["base"], "frozen")
        unapproved = {**self.protocol, "constants_r3b": {**self.protocol["constants_r3b"], "approved": False}}
        with self.assertRaisesRegex(common.EntryRefusal, "constants_r3b"):
            p2_04a.run_conditions(unapproved, "ceilings", "instance")
        self.record()                                                    # the run record without edge_types
        with self.assertRaisesRegex(common.EntryRefusal, "edge_types"):
            p2_04a.run_conditions(self.protocol, "ceilings", "instance")

    def test_checks_and_report_per_edge_type(self) -> None:
        self.run_step("ceilings")
        self.assertEqual(self.command("checks", "--front-end", "instance"), 3)   # the stand-in tree fails check 5
        body = common.load_json(p2_04a.step_path(self.args.out, "checks_instance"))
        self.assertEqual(sorted(body["by_type"]), ["part_of"])
        self.assertEqual(body["by_type"]["part_of"]["edge_type"], "part_of")
        self.assertEqual(sorted(body["by_type"]["part_of"]["check_6_label_consistency"]["arms"]["rule"]),
                         ["part_of_link", "part_of_unlink"])
        self.assertEqual((body["room_types"], body["train_heads"]), ([], False))
        common.write_json(p2_04a.step_path(self.args.out, "train_t0_instance"), {"trainings": []})
        common.write_json(p2_04a.persistence_path(self.args.out, "instance"), {"split": "train", "parameters": PERSISTENCE})
        self.run_step("harvest_r0")
        self.run_step("validate")
        export = self.root / "export.json"
        self.assertEqual(self.command("report", "--front-end", "instance", "--export", str(export)), 0)
        part = common.load_json(export)["fronts"]["instance"]["by_type"]["part_of"]
        self.assertEqual((part["method"], part["seen_assets"]), ("rule", 2))
        self.assertEqual((part["rule"]["evaluable"], part["rule"]["needs_ruling"], part["rule"]["unseen_size"]["gated"]),
                         (False, True, False))
        self.assertTrue(all(row.get("edge_type") == "part_of" for row in part["rows"] if row["stored"]))


if __name__ == "__main__":
    unittest.main()
