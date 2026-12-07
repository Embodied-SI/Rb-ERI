"""P2-02f entry: the pieces job (``ops/p2/p2_02f_job.py``) and the stage (``ops/p2/p2_02f.py``) on a fake P2-02 tree.

The fake tree holds released frozen, O and OG jobs of the SAM 2.1 seed-7 reading (specs, receipts with digests,
``p2_job.json`` with the analysis ``p2_02_errors.analyse_run`` gives, history logs).  The frames are synthetic cache
frames, masks and private instance images, fed in place of the frozen readers; ``lean_evaluation.fragment_instances``
runs on them as it does on the server.  CPU only; no frozen worktree is used.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_common as common  # noqa: E402
import p2_02f  # noqa: E402
import p2_02f_job  # noqa: E402
import p2_02_replay as replay  # noqa: E402

from identity_revision import p2_02_errors as errors  # noqa: E402
from vsmt import lean_evaluation as ev  # noqa: E402
from vsmt import lean_frontend_cache as fc  # noqa: E402

MUG = "Mug|3|4"
FLOOR = "room|3"
D1, D2 = "a" * 64, "b" * 64
EPISODES = ("procthor10k-0.1.2-train-00269", "procthor10k-0.1.2-train-00359")
VARIANTS = ["frozen", "O", "OG"]


def box(top: int, left: int, bottom: int, right: int) -> np.ndarray:
    mask = np.zeros((20, 20), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def key(digest: str, fragment: str) -> str:
    return errors.evidence_key(digest, fragment)


def record(tick: int, digest: str, operations: list[dict], folds: list[tuple[str, str]] = ()) -> dict:
    return {"tick": tick, "frame_digest": digest, "operations": operations,
            "post_maintenance": {"dormancy": [], "dedup": [{"canonical_entity_id": c, "folded_entity_id": f}
                                                         for c, f in folds]}}


def op(atom: str, entity: str, fragment: str) -> dict:
    return {"atom": atom, "entity_id": entity, "fragment_id": fragment}


def frame(index: int, digest: str, masks: dict[str, np.ndarray], image: np.ndarray) -> tuple:
    """One synthetic frame in the shape the frozen readers give: (index, cache frame, masks, private record, image)."""

    stack = np.stack(list(masks.values()))
    shas = [fc.mask_sha256_of(m) for m in stack]
    cache = {"frame_digest": digest, "fragments": [{"fragment_id": f, "pixel_count": int(m.sum()), "mask_sha256": s}
                                                   for (f, m), s in zip(masks.items(), shas)]}
    private = {"frame_digest": digest, "observation_index": index, "object_id_to_entity_id": {MUG: 4, FLOOR: 9}}
    return index, cache, {"masks": stack, "mask_sha256": shas}, private, image


def frames() -> list[tuple]:
    """Frame 1: a mug in two nested pieces (m0 100 px, m1 4 px inside it) and the floor in two touching pieces.
    Frame 2: the mug in two apart pieces of 25 px each."""

    image1 = np.zeros((20, 20), dtype=np.int64)
    image1[0:10, 0:10] = 4
    image1[12:20, :] = 9
    image2 = np.zeros((20, 20), dtype=np.int64)
    image2[0:5, 0:5] = 4
    image2[10:15, 10:15] = 4
    return [frame(0, D1, {"m0": box(0, 0, 10, 10), "m1": box(2, 2, 4, 4), "f0": box(12, 0, 20, 10),
                          "f1": box(12, 10, 20, 20)}, image1),
            frame(1, D2, {"m0": box(0, 0, 5, 5), "m1": box(10, 10, 15, 15)}, image2)]


def history(variant: str) -> dict:
    """The P2-02 history log of one run: each piece born, the deduplication folds the mug and the floor pieces (OG:
    the oracle merges the mug pieces instead); at tick 2 one mug piece binds and one is born."""

    labels = {key(D1, "m0"): MUG, key(D1, "m1"): MUG, key(D1, "f0"): FLOOR, key(D1, "f1"): FLOOR,
              key(D2, "m0"): MUG, key(D2, "m1"): MUG}
    births = [op("BIRTH", "e1", "m0"), op("BIRTH", "e2", "m1"), op("BIRTH", "e3", "f0"), op("BIRTH", "e4", "f1")]
    edits = {}
    if variant == "OG":
        log = [record(1, D1, births, folds=[("e3", "e4")])]
        edits = {"1": [{"kind": "merge", "canonical": "e1", "sources": ["e2"]}]}
    else:
        log = [record(1, D1, births, folds=[("e1", "e2"), ("e3", "e4")])]
    log.append(record(2, D2, [op("BIND", "e1", "m1"), op("BIRTH", "e5", "m0")]))
    return {"transaction_log": log, "labels": labels, "totals": {MUG: 4}, "recall_births": {"2": {"m0": ["e1"]}},
            "oracle_edits_by_tick": edits}


def analysis(run: dict) -> dict:
    return errors.analyse_run(run["transaction_log"], labels=run["labels"], totals=run["totals"],
                              recall_by_tick={int(t): v for t, v in run["recall_births"].items()},
                              oracle_edits_by_tick={int(t): v for t, v in run["oracle_edits_by_tick"].items()},
                              continuity_events=[], pre_move_keys={}, max_pre_move_pixels={})


class Tree(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.protocol = replay.load_protocol()
        self.reading = p2_02f.reading_of(self.protocol)
        self.args = argparse.Namespace(p2_02_out=str(self.root / "p2-02-out"), out=str(self.root / "p2-02f-out"),
                                       frozen_root=str(self.root / "frozen"))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def released(self, episode: str, variant: str, *, cache_root: str = "/data/cache", broken: bool = False) -> Path:
        path = replay.job_dir(Path(self.args.p2_02_out), self.reading, episode, 7, variant)
        path.mkdir(parents=True)
        run = history(variant)
        result = analysis(run)
        if broken:
            result["conflation"]["records"] += 1
        common.write_json(path / "job_spec.json", {
            "job_id": f"validation/sam2/{episode}/s7/{variant}", "variant": variant, "episode_id": episode, "seed": 7,
            "audit_argv": ["--cache-root", cache_root, "--episode-root", f"/data/raw/{episode}", "--episode-id", episode,
                           "--mask-source", "sam2", "--metrics-only"]})
        common.write_json(path / "p2_job.json", {"analysis": result, "first_paper": {"final_memory_digest": "f" * 64}})
        common.write_json_gz(path / "history.json.gz", run)
        common.write_json(path / "receipt.json", {
            "status": "succeeded", "code_commit": "5d5da89", "frames": 2, "peak_rss_mib": 900.0,
            "outputs": {name: common.file_sha256(path / name) for name in ("p2_job.json", "history.json.gz")}})
        return path

    def episode(self, episode: str, **kwargs) -> dict:
        for variant in VARIANTS:
            self.released(episode, variant, broken=kwargs.get("broken", False) and variant == "O")
        return next(j for j in p2_02f.build_jobs(self.protocol, self.args, "abc1234") if j["episode_id"] == episode)

    def run_job(self, job: dict) -> int:
        spec = replay.write_spec(job)
        with mock.patch.object(p2_02f_job, "prepare_frozen", return_value=common), \
                mock.patch.object(p2_02f_job, "episode_frames", side_effect=lambda *a, **k: iter(frames())):
            return p2_02f_job.main(["--spec", str(spec)])


class Scan(unittest.TestCase):
    def labels(self) -> dict:
        return dict(history("O")["labels"])

    def test_groups_fragments_and_checks(self) -> None:
        scan = p2_02f_job.scan_frames(frames(), labels={v: self.labels() for v in VARIANTS}, frame_digests=[D1, D2])
        self.assertTrue(scan["passed"])
        self.assertEqual(scan["fragments"], {"fragments": 6, "labelled": 6, "object": 4, "floor": 2, "structural": 0})
        self.assertEqual(scan["floor_per_frame"], [2, 0])
        self.assertEqual([(g["tick"], g["label"], g["relation"], g["keeper"], g["largest"]) for g in scan["groups"]],
                         [(1, MUG, "nested", "m0", "m0"), (1, FLOOR, "touching", "f0", "f0"), (2, MUG, "apart", "m0", "m0")])
        self.assertEqual(scan["checks"], {"frames": 2, "label_mismatch": 0, "labels_differ_across_variants": 0,
                                          "fragments_without_label": 0, "labels_without_fragment": 0})

    def test_label_checks(self) -> None:
        reference = self.labels()
        reference[key(D1, "m1")] = FLOOR  # the history says floor where the private frame says mug
        reference[key(D2, "zz")] = MUG  # a history label for a fragment the frame does not have
        del reference[key(D2, "m0")]  # a frame fragment the history never labelled
        other = {**reference, key(D1, "f0"): None}
        scan = p2_02f_job.scan_frames(frames(), labels={"frozen": reference, "O": reference, "OG": other},
                                      frame_digests=[D1, D2])
        self.assertFalse(scan["passed"])
        self.assertEqual({k: scan["checks"][k] for k in ("label_mismatch", "labels_differ_across_variants",
                                                         "fragments_without_label", "labels_without_fragment")},
                         {"label_mismatch": 1, "labels_differ_across_variants": 1, "fragments_without_label": 1,
                          "labels_without_fragment": 1})

    def test_frame_order_and_mask_digest_guards(self) -> None:
        with self.assertRaises(RuntimeError):
            p2_02f_job.scan_frames(frames(), labels={"O": self.labels()}, frame_digests=[D2, D1])
        with self.assertRaises(RuntimeError):
            p2_02f_job.scan_frames(frames()[:1], labels={"O": self.labels()}, frame_digests=[D1, D2])
        corrupt = frames()
        corrupt[0][2]["masks"][0, 15, 15] = True  # a mask that no longer has its sealed digest
        with self.assertRaises(ev.LeanEvaluationError):
            p2_02f_job.scan_frames(corrupt, labels={"O": self.labels()}, frame_digests=[D1, D2])


class Job(Tree):
    def test_end_to_end(self) -> None:
        job = self.episode(EPISODES[0])
        self.assertEqual(self.run_job(job), 0)
        out = Path(job["out"])
        receipt = common.load_json(out / "receipt.json")
        self.assertEqual((receipt["status"], receipt["checks_passed"], receipt["groups"], receipt["frames"]),
                         ("succeeded", True, 3, 2))
        self.assertEqual(replay.job_state(out), "done")
        summary = common.load_json(out / p2_02f_job.SUMMARY_FILE)
        self.assertEqual(summary["runs_passed"], {"frozen": True, "O": True, "OG": True})
        self.assertEqual(summary["runs"]["O"]["folds"], {"dedup:floor:touching": 1, "dedup:object:nested": 1})
        self.assertEqual(summary["runs"]["OG"]["folds"], {"dedup:floor:touching": 1, "merge:object:nested": 1})
        self.assertEqual(summary["runs"]["frozen"]["winner_is_keeper"], {"object:apart:False": 1})
        self.assertEqual(summary["frame_summary"]["groups_by_scope_relation"],
                         {"floor:touching": 1, "object:apart": 1, "object:nested": 1})
        self.assertEqual(summary["released"]["OG"]["code_commit"], "5d5da89")
        groups = common.load_json_gz(out / p2_02f_job.GROUPS_FILE)
        self.assertEqual(len(groups["groups"]), 3)
        self.assertEqual(groups["runs"]["O"]["outcomes"][2]["outcomes"], {"m0": "birth", "m1": "carrier"})

    def test_failed_reproduction_fails_the_job_and_keeps_its_outputs(self) -> None:
        job = self.episode(EPISODES[0], broken=True)
        self.assertEqual(self.run_job(job), 1)
        out = Path(job["out"])
        receipt = common.load_json(out / "receipt.json")
        self.assertEqual((receipt["status"], receipt["checks_passed"], receipt["runs_passed"]["O"]),
                         ("failed", False, False))
        self.assertIn("mechanism check failed", receipt["error"])
        self.assertTrue((out / p2_02f_job.SUMMARY_FILE).is_file())
        self.assertEqual(p2_02f.check_failures([job]), [job["job_id"]])

    def test_released_input_refusals(self) -> None:
        job = self.episode(EPISODES[0])
        frozen_dir = Path(job["released"]["frozen"])
        spec = common.load_json(frozen_dir / "job_spec.json")
        spec["audit_argv"][1] = "/data/other-cache"
        common.write_json(frozen_dir / "job_spec.json", spec)
        with self.assertRaisesRegex(common.EntryRefusal, "disagree on"):
            p2_02f_job.released_inputs(common, job)
        receipt = common.load_json(frozen_dir / "receipt.json")
        common.write_json(frozen_dir / "receipt.json", {**receipt, "status": "failed"})
        with self.assertRaisesRegex(common.EntryRefusal, "no succeeded receipt"):
            p2_02f_job.released_inputs(common, job)
        common.write_json(frozen_dir / "receipt.json", {**receipt, "frames": 3})
        spec["audit_argv"][1] = "/data/cache"
        common.write_json(frozen_dir / "job_spec.json", spec)
        with self.assertRaisesRegex(common.EntryRefusal, "2 records for 3 frames"):
            p2_02f_job.released_inputs(common, job)


class Stage(Tree):
    def test_jobs_of_the_sam2_reading(self) -> None:
        jobs = p2_02f.build_jobs(self.protocol, self.args, "abc1234")
        self.assertEqual(len(jobs), 43)
        job = next(j for j in jobs if j["episode_id"] == EPISODES[0])
        self.assertEqual(job["job_id"], f"validation/sam2/{EPISODES[0]}/s7/pieces")
        self.assertEqual((job["variants"], job["mask_source"], job["frozen_commit"]),
                         (VARIANTS, "sam2", self.protocol["frozen"]["commit"]))
        self.assertEqual(Path(job["released"]["OG"]), Path(self.args.p2_02_out) / "jobs" / "validation" / "sam2"
                         / EPISODES[0] / "s7" / "OG")
        self.assertEqual(Path(job["out"]), Path(self.args.out) / "jobs" / "validation" / "sam2" / EPISODES[0] / "s7" / "pieces")
        largest = max(jobs, key=lambda j: j["frames"])["episode_id"]
        one = p2_02f.build_jobs(self.protocol, argparse.Namespace(**vars(self.args), episode=[largest]), "abc1234")
        self.assertEqual([j["episode_id"] for j in one], [largest])
        with self.assertRaisesRegex(common.EntryRefusal, "not in the"):
            p2_02f.build_jobs(self.protocol, argparse.Namespace(**vars(self.args), episode=["no-such-episode"]), None)

    def report_args(self) -> argparse.Namespace:
        return argparse.Namespace(p2_02_out=self.args.p2_02_out, out=self.args.out,
                                  export=str(self.root / "results" / "p2_02f_test.json"))

    def test_report_sums_the_jobs(self) -> None:
        with mock.patch.object(p2_02f.replay, "reading_episodes", return_value={e: 2 for e in EPISODES}):
            for episode in EPISODES:
                self.assertEqual(self.run_job(self.episode(episode)), 0)
            self.assertEqual(p2_02f.cmd_report(self.report_args()), 0)
        report = common.load_json(self.report_args().export)
        self.assertEqual((report["episodes"], report["frames"], report["front_end"]["groups"]), (2, 4, 6))
        self.assertEqual(report["front_end"]["fragments"], {"fragments": 12, "labelled": 12, "object": 8, "floor": 4,
                                                            "structural": 0})
        self.assertTrue(report["mechanism"]["passed"])
        self.assertEqual((report["job_commit"], report["p2_02_run_commit"]), ("abc1234", "5d5da89"))
        self.assertEqual(report["runs"]["OG"]["folds"], {"dedup:floor:touching": 2, "merge:object:nested": 2})
        self.assertEqual(report["runs"]["frozen"]["winner_is_keeper_share"],
                         {"object:apart": {"counts": {"False": 2}, "total": 2, "share_true": 0.0}})
        self.assertEqual([r["episode_id"] for r in report["episode_rows"]], list(EPISODES))
        self.assertEqual(set(report["notes"]), {"x1_keeper", "scope_structural", "types"})
        self.assertIn("approximation", report["notes"]["x1_keeper"])
        self.assertIn("spawned after the reload", report["notes"]["scope_structural"])
        self.assertEqual(report["runs"]["OG"]["folds_by_kind_scope_type"], {"dedup:floor:room": 2, "merge:object:Mug": 2})
        self.assertEqual(sum(report["front_end"]["groups_by_scope_type_relation"].values()), 6)

    def test_report_refuses_unfinished_jobs(self) -> None:
        with mock.patch.object(p2_02f.replay, "reading_episodes", return_value={e: 2 for e in EPISODES}):
            self.assertEqual(self.run_job(self.episode(EPISODES[0])), 0)
            self.assertEqual(p2_02f.main(["report", "--p2-02-out", self.args.p2_02_out, "--out", self.args.out,
                                          "--export", self.report_args().export]), 2)
        self.assertFalse(Path(self.report_args().export).exists())

    def test_run_refuses_unfinished_released_jobs_and_stops_on_check_failures(self) -> None:
        run_args = argparse.Namespace(**vars(self.args), retry_failed=False, min_free_gib=1.0, allow_dirty=False)
        clean = {"commit": "abc1234", "dirty": False}
        with mock.patch.object(p2_02f.replay, "reading_episodes", return_value={e: 2 for e in EPISODES}), \
                mock.patch.object(p2_02f.common, "code_state", return_value=clean), \
                mock.patch.object(p2_02f.replay, "preflight", return_value=clean), \
                mock.patch.object(p2_02f.common, "resources", return_value={"vcpu": 4, "memory_bytes": 16 * 2 ** 30}):
            self.episode(EPISODES[0], broken=True)
            with self.assertRaisesRegex(common.EntryRefusal, "not done"):
                p2_02f.cmd_run(run_args)
            jobs = [self.episode(EPISODES[1])]
            jobs.insert(0, next(j for j in p2_02f.build_jobs(self.protocol, self.args, "abc1234")
                                if j["episode_id"] == EPISODES[0]))
            for job in jobs:
                self.run_job(job)
            with mock.patch.object(p2_02f.replay, "run_pool", return_value={"planned": 0}) as pool,                     mock.patch.object(p2_02f.replay, "JOB_SCRIPT", replay.JOB_SCRIPT):  # restored afterwards
                self.assertEqual(p2_02f.cmd_run(run_args), 3)
                self.assertEqual(replay.JOB_SCRIPT, p2_02f.JOB_SCRIPT)
            self.assertEqual(pool.call_args.kwargs["workers"], 2)
        run = common.load_json(Path(self.args.out) / "run.json")
        self.assertEqual((run["check_failures"], run["states"]), ([jobs[0]["job_id"]], {"done": 1, "failed": 1}))


if __name__ == "__main__":
    unittest.main()
