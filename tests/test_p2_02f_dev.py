"""P2-02f on P2-dev: the job's P2-dev mode (``ops/p2/p2_02f_job.py``) and ``dev-run`` / ``dev-report`` of
``ops/p2/p2_02f.py`` on a fake P2-03b tree.

The fake tree holds P2-03b ``p2-02i`` observe jobs of SAM 2.1 P2-dev episodes (spec, receipt with digests,
``p2_job.json`` with the analysis ``p2_02_errors.analyse_run`` gives, history log with logged dedup cosines).  Frames are
the synthetic frames of ``test_p2_02f_entry``; the projected descriptors come from a table in place of the frozen ReID
projection.  CPU only; no frozen worktree is used.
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
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_common as common  # noqa: E402
import p2_02f  # noqa: E402
import p2_02f_job  # noqa: E402
import p2_02_replay as replay  # noqa: E402
import p2_03b  # noqa: E402
from test_p2_02f_entry import D1, D2, FLOOR, MUG, analysis, frames, key, op, record  # noqa: E402

from identity_revision import p2_02f_covisible as cov  # noqa: E402

EPISODES = ("procthor10k-0.1.2-train-09801", "procthor10k-0.1.2-train-00086")
VECTORS = {"m0": [1.0, 0.0, 0.0], "m1": [0.75, 0.66, 0.0], "f0": [0.0, 0.0, 1.0], "f1": [0.0, 0.2, 1.0]}


def project(frame: dict) -> dict:
    """The fake projection: one fixed vector per fragment name."""

    return {str(f["fragment_id"]): VECTORS[str(f["fragment_id"])] for f in frame["fragments"]}


def history(*, dedup_cosine: float | None = None, edits: dict | None = None) -> dict:
    """Tick 1: every piece born (mug e1, e2; floor e3, e4).  Tick 2: the two apart mug pieces bind into e1 and e2, both
    carriers of the mug (a carrier pair), and the dedup folds the floor records e3 and e4 with its logged cosine."""

    value = cov.cosine(np.asarray(VECTORS["f0"]), np.asarray(VECTORS["f1"])) if dedup_cosine is None else dedup_cosine
    labels = {key(D1, "m0"): MUG, key(D1, "m1"): MUG, key(D1, "f0"): FLOOR, key(D1, "f1"): FLOOR,
              key(D2, "m0"): MUG, key(D2, "m1"): MUG}
    log = [record(1, D1, [op("BIRTH", "e1", "m0"), op("BIRTH", "e2", "m1"), op("BIRTH", "e3", "f0"),
                          op("BIRTH", "e4", "f1")]),
           record(2, D2, [op("BIND", "e1", "m0"), op("BIND", "e2", "m1")], folds=[("e3", "e4")])]
    log[1]["post_maintenance"]["dedup"][0]["descriptor_cosine"] = value
    return {"transaction_log": log, "labels": labels, "totals": {MUG: 4}, "recall_births": {},
            "oracle_edits_by_tick": edits or {}}


class Tree(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.args = argparse.Namespace(p2_03b_out=str(self.root / "p2-03b"), out=str(self.root / "p2-02f-out"),
                                       frozen_root=str(self.root / "frozen"))
        self.patches = [mock.patch.object(p2_03b, "episodes", return_value={e: 2 for e in EPISODES}),
                        mock.patch.object(p2_02f, "DEV_EPISODES", len(EPISODES))]
        for patch in self.patches:
            patch.start()

    def tearDown(self) -> None:
        for patch in self.patches:
            patch.stop()
        self.tmp.cleanup()

    def observe(self, job: dict, *, cache_root: str = "/data/vsmt_caches/s3-02-sam2-3f6ef1d/train", arm: str = "observe",
                integrity: dict | None = None, **kwargs) -> Path:
        """The P2-03b observe job ``job`` reads, written as ``p2_03b_job.py`` writes it."""

        path = Path(job["released"]["frozen"])
        path.mkdir(parents=True)
        episode = job["episode_id"]
        run = history(**kwargs)
        common.write_json(path / "job_spec.json", {
            "job_id": f"p2_02i/sam2/p2_dev/{episode}/s7/{arm}", "phase": "p2_02i", "arm": arm, "front_end": "sam2",
            "split": "p2_dev", "episode_id": episode, "seed": 7, "dedup_period": job["dedup_period"], "types": [],
            "audit_argv": ["--cache-root", cache_root, "--episode-root", f"/data/vsmt_outputs/s3-02-3f6ef1d/train/{episode}",
                           "--episode-id", episode, "--descriptor", "reid_projection:vitb14",
                           "--weights", "/data/vsmt_private/exports/reid_head_vitb14_154776d.json",
                           "--mask-source", "sam2", "--metrics-only", "--manifest-split", "train"]})
        common.write_json(path / "p2_job.json", {"analysis": analysis(run), "integrity": integrity,
                                                 "first_paper": {"final_memory_digest": "f" * 64}})
        common.write_json_gz(path / "history.json.gz", run)
        common.write_json(path / "receipt.json", {
            "status": "succeeded", "code_commit": "7c0ffee", "frames": 2, "peak_rss_mib": 700.0,
            "outputs": {name: common.file_sha256(path / name) for name in ("p2_job.json", "history.json.gz")}})
        return path

    def job(self, episode: str = EPISODES[0], *, period: int = 1, **kwargs) -> dict:
        """The dev job of ``episode`` (deduplication period ``period`` so that the two frames hold repair ticks) with
        its observe job written."""

        job = next(j for j in p2_02f.dev_jobs(self.args, "abc1234") if j["episode_id"] == episode)
        job["dedup_period"] = period
        self.observe(job, **kwargs)
        return job

    def run_job(self, job: dict) -> int:
        spec = replay.write_spec(job)
        with mock.patch.object(p2_02f_job, "prepare_frozen", return_value=common), \
                mock.patch.object(p2_02f_job, "episode_frames", side_effect=lambda *a, **k: iter(frames())), \
                mock.patch.object(p2_02f_job, "frozen_projection", return_value=project):
            return p2_02f_job.main(["--spec", str(spec)])


class Job(Tree):
    def test_end_to_end(self) -> None:
        job = self.job()
        self.assertEqual(self.run_job(job), 0)
        out = Path(job["out"])
        receipt = common.load_json(out / "receipt.json")
        self.assertEqual((receipt["status"], receipt["reading"], receipt["pairs"], receipt["covisible_passed"]),
                         ("succeeded", "p2_dev", 3, True))
        self.assertEqual(set(receipt["outputs"]), {"pieces.json", "groups.json.gz", "covisible.json.gz"})
        summary = common.load_json(out / p2_02f_job.SUMMARY_FILE)
        self.assertEqual((summary["variants"], list(summary["runs"]), summary["released"]["frozen"]["code_commit"]),
                         (["frozen"], ["frozen"], "7c0ffee"))
        self.assertEqual(set(summary["checks_dropped"]), set(p2_02f_job.DEV_CHECKS_DROPPED))
        block = summary["covisible"]
        self.assertEqual(block["pairs"], {"any:floor": 1, "any:object": 1, "carrier:object": 1})
        self.assertEqual(block["pairs_by_fate_gate"], {"any:floor:folded_together:pass": 1,
                                                       "any:object:alive_at_end:pass": 1,
                                                       "carrier:object:alive_at_end:pass": 1})
        self.assertEqual(block["pairs_by_shape"], {"any:floor:touching": 1, "any:object:<0.05": 1,
                                                   "carrier:object:apart": 1})
        self.assertEqual(block["checks"]["dedup_cosines_checked"], 1)
        pairs = common.load_json_gz(out / p2_02f_job.COVISIBLE_FILE)["pairs"]
        carrier = next(p for p in pairs if p["population"] == "carrier")
        self.assertEqual((carrier["records"], carrier["first_tick"], carrier["cosine_tick"], carrier["gate"]),
                         (["e1", "e2"], 2, 2, "pass"))

    def test_failed_dedup_reproduction_fails_the_job_and_keeps_its_outputs(self) -> None:
        job = self.job(dedup_cosine=0.1)
        self.assertEqual(self.run_job(job), 1)
        receipt = common.load_json(Path(job["out"]) / "receipt.json")
        self.assertEqual((receipt["status"], receipt["covisible_passed"]), ("failed", False))
        self.assertIn("co-visible replay False", receipt["error"])
        self.assertTrue((Path(job["out"]) / p2_02f_job.COVISIBLE_FILE).is_file())
        self.assertEqual(p2_02f.check_failures([job]), [job["job_id"]])

    def test_refusals(self) -> None:
        cases = [({"arm": "B1"}, "not \\{"), ({"cache_root": "/data/vsmt_caches/s3-02-sam2-3f6ef1d/validation"},
                                             "validation set"),
                 ({"edits": {"2": [{"kind": "merge", "canonical": "e1", "sources": ["e2"]}]}}, "oracle edits"),
                 ({"integrity": {"final_memory_identical": False}}, "reference job")]
        for n, (kwargs, message) in enumerate(cases):
            job = self.job(EPISODES[n % 2], **kwargs)
            with self.assertRaisesRegex(common.EntryRefusal, message):
                p2_02f_job.released_dev_inputs(common, job)
            replay.set_aside(Path(job["released"]["frozen"]), "test")
        job = self.job()
        with self.assertRaisesRegex(common.EntryRefusal, "frozen variant only"), \
                mock.patch.object(p2_02f_job, "prepare_frozen", return_value=common):
            p2_02f_job.run_dev({**job, "variants": ["frozen", "O"]})

    def test_a_spec_may_name_the_phase_and_split_of_its_observe_job(self) -> None:
        job = self.job()
        self.assertEqual(p2_02f_job.observe_of(job), p2_02f_job.DEV_OBSERVE)
        self.assertEqual(p2_02f_job.released_dev_inputs(common, job)["frame_digests"][0], frames()[0][1]["frame_digest"])
        for named in ({"observe_phase": "p2_03c_2"}, {"observe_split": "p2_dev2"}):  # the job on disk is P2-02i on P2-dev
            with self.assertRaisesRegex(common.EntryRefusal, "not \\{"):
                p2_02f_job.released_dev_inputs(common, {**job, **named})
        self.assertEqual(p2_02f_job.observe_of({"observe_phase": "p2_03c_2", "observe_split": "p2_dev2"}),
                         {"phase": "p2_03c_2", "arm": "observe", "split": "p2_dev2", "manifest_split": "train"})

    def test_projection_must_name_the_frame_fragments(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "does not name"):
            list(p2_02f_job.with_descriptors(frames(), lambda frame: {"m0": [1.0]}, {}))


class Stage(Tree):
    def test_dev_jobs(self) -> None:
        protocol = p2_03b.load_protocol()
        jobs = p2_02f.dev_jobs(self.args, "abc1234")
        self.assertEqual([j["episode_id"] for j in jobs], sorted(EPISODES))
        job = next(j for j in jobs if j["episode_id"] == EPISODES[0])
        self.assertEqual(job["job_id"], f"p2_dev/sam2/{EPISODES[0]}/s7/pieces")
        self.assertEqual((job["reading"], job["variants"], job["mask_source"], job["dedup_period"], job["frozen_commit"]),
                         ("p2_dev", ["frozen"], "sam2", protocol["frozen"]["dedup_period_ticks"], protocol["frozen"]["commit"]))
        self.assertEqual(Path(job["released"]["frozen"]), Path(self.args.p2_03b_out) / "jobs" / "p2_02i" / "sam2" / "p2_dev"
                         / EPISODES[0] / "s7" / "observe")
        self.assertEqual(Path(job["out"]), Path(self.args.out) / "jobs" / "p2_dev" / "sam2" / EPISODES[0] / "s7" / "pieces")
        one = p2_02f.dev_jobs(argparse.Namespace(**vars(self.args), episode=[EPISODES[1]]), None)
        self.assertEqual([j["episode_id"] for j in one], [EPISODES[1]])
        with self.assertRaisesRegex(common.EntryRefusal, "not in the"):
            p2_02f.dev_jobs(argparse.Namespace(**vars(self.args), episode=["procthor10k-0.1.2-train-00269"]), None)
        with mock.patch.object(p2_02f, "DEV_EPISODES", 58), self.assertRaisesRegex(common.EntryRefusal, "not 58"):
            p2_02f.dev_jobs(self.args, None)

    def test_registered_p2_dev_list_has_58_episodes(self) -> None:
        for patch in self.patches:
            patch.stop()
        try:
            jobs = p2_02f.dev_jobs(self.args, None)
        finally:
            for patch in self.patches:
                patch.start()
        self.assertEqual(len(jobs), 58)
        self.assertEqual(max(jobs, key=lambda j: j["frames"])["episode_id"], "procthor10k-0.1.2-train-09801")

    def report_args(self) -> argparse.Namespace:
        return argparse.Namespace(p2_03b_out=self.args.p2_03b_out, out=self.args.out,
                                  export=str(self.root / "results" / "p2_02f_p2_dev_test.json"))

    def test_dev_report(self) -> None:
        for episode in EPISODES:
            self.assertEqual(self.run_job(self.job(episode)), 0)
        self.assertEqual(p2_02f.cmd_dev_report(self.report_args()), 0)
        report = common.load_json(self.report_args().export)
        self.assertEqual((report["reading"], report["episodes"], report["frames"], report["variants"]),
                         ("p2_dev/sam2", 2, 4, ["frozen"]))
        self.assertEqual((report["job_commit"], report["p2_03b_observe_commit"]), ("abc1234", "7c0ffee"))
        self.assertTrue(report["mechanism"]["passed"])
        self.assertEqual(report["covisible"]["pairs"], {"any:floor": 2, "any:object": 2, "carrier:object": 2})
        self.assertEqual(report["covisible"]["fate_gate_share"]["carrier:object"],
                         {"pairs": 2, "alive_at_end": 2, "alive_and_gate_pass": 2, "alive_and_gate_pass_share": 1.0})
        self.assertEqual(report["covisible"]["fate_gate_share"]["any:floor"]["alive_at_end"], 0)
        self.assertEqual(report["runs"]["frozen"]["group_outcomes"]["object:apart:several_to_carriers"], 2)
        self.assertEqual(report["front_end"]["groups"], 6)
        row = report["episode_rows"][0]
        self.assertEqual(row["covisible"]["pairs"], {"any:floor": 1, "any:object": 1, "carrier:object": 1})
        self.assertIn("never_together", report["notes"])
        self.assertIn("x1_keeper", report["notes"])
        self.assertEqual(set(report["checks_dropped"]), set(p2_02f_job.DEV_CHECKS_DROPPED))
        self.assertEqual({k: report["house_rule"][k] for k in ("houses", "houses_with_pairs", "rule_met")},
                         {"houses": 2, "houses_with_pairs": 2, "rule_met": True})

    def test_house_rule_needs_more_than_half(self) -> None:
        def row(episode: str, alive_pass: int) -> dict:
            return {"episode_id": episode, "covisible": {"fate_gate": {
                "carrier:object": {"pairs": 3, "alive_at_end": 2, "alive_and_gate_pass": alive_pass},
                "any:object": {"pairs": 5, "alive_at_end": 5, "alive_and_gate_pass": 5}}}}

        half = p2_02f.house_rule([row("a", 1), row("b", 0), row("c", 2), row("d", 0)])
        self.assertEqual((half["houses_with_pairs"], half["rule_met"], half["episodes_with_pairs"]), (2, False, ["a", "c"]))
        self.assertTrue(p2_02f.house_rule([row("a", 1), row("b", 0), row("c", 2)])["rule_met"])
        self.assertFalse(p2_02f.house_rule([{"episode_id": "e", "covisible": {"fate_gate": {}}}])["rule_met"])

    def test_dev_report_refuses_unfinished_jobs(self) -> None:
        self.assertEqual(self.run_job(self.job(EPISODES[0])), 0)
        self.assertEqual(p2_02f.main(["dev-report", "--p2-03b-out", self.args.p2_03b_out, "--out", self.args.out,
                                      "--export", self.report_args().export]), 2)
        self.assertFalse(Path(self.report_args().export).exists())

    def test_dev_run(self) -> None:
        run_args = argparse.Namespace(**vars(self.args), retry_failed=False, min_free_gib=1.0, allow_dirty=False)
        clean = {"commit": "abc1234", "dirty": False}
        with mock.patch.object(p2_02f.common, "code_state", return_value=clean), \
                mock.patch.object(p2_02f.replay, "preflight", return_value=clean), \
                mock.patch.object(p2_02f.common, "resources", return_value={"vcpu": 4, "memory_bytes": 16 * 2 ** 30}):
            self.job(EPISODES[0])
            with self.assertRaisesRegex(common.EntryRefusal, "P2-03b observe jobs are not done"):
                p2_02f.cmd_dev_run(run_args)
            self.job(EPISODES[1])
            with mock.patch.object(p2_02f.replay, "run_pool", return_value={"planned": 2}) as pool, \
                    mock.patch.object(p2_02f.replay, "JOB_SCRIPT", replay.JOB_SCRIPT):  # restored afterwards
                self.assertEqual(p2_02f.cmd_dev_run(run_args), 1)  # the pool is mocked: nothing ran
                self.assertEqual(replay.JOB_SCRIPT, p2_02f.JOB_SCRIPT)
            self.assertEqual(pool.call_args.kwargs["workers"], 2)
        run = common.load_json(Path(self.args.out) / "run_p2_dev.json")
        self.assertEqual((run["step"], run["jobs"], run["states"]), ("P2-02f dev-run", 2, {"new": 2}))


if __name__ == "__main__":
    unittest.main()
