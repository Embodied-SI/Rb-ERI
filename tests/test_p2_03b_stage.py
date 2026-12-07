"""P2-03b stage entry and job script (``ops/p2/p2_03b.py``, ``ops/p2/p2_03b_job.py``) with stand-in jobs.

The arm jobs run the frozen node audit of a dea8c20 worktree and so run only on the server (P2-02i first).  Here: the
job specs (paths, arms, flags, refusals), the step preconditions, the pool with a stand-in job script (kept, blocked,
retried, interrupted), the P2-02i report on stand-in job outputs, and the job script's own refusals.  CPU only.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_03b as stage  # noqa: E402
import p2_03b_job as job_script  # noqa: E402
import p2_common as common  # noqa: E402

from identity_revision import p2_02h_gallery as gallery  # noqa: E402

COMMIT = "c" * 40
STAND_IN_JOB = '''
import json, sys, hashlib
from pathlib import Path
spec = json.loads(Path(sys.argv[sys.argv.index("--spec") + 1]).read_text(encoding="utf-8"))
out = Path(spec["out"])
if spec["behaviour"] == "crash":
    sys.exit(9)
(out / "written.txt").write_text("x", encoding="utf-8")
digest = hashlib.sha256(b"x").hexdigest()
body = {"job_id": spec["job_id"], "status": spec["behaviour"], "outputs": {"written.txt": digest}}
(out / "receipt.json").write_text(json.dumps(body), encoding="utf-8")
'''


class Fixture(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.args = SimpleNamespace(data_root="/data", out=str(self.tmp / "out"), frozen_root="/frozen", p2_02_out="/p2-02",
                                    allow_dirty=True, workers=2, retry_failed=False, min_free_gib=0.0, front_end="instance")
        self.ctx = {"protocol": stage.load_protocol(), "p02": stage.replay.load_protocol(), "args": self.args,
                    "commit": COMMIT, "state": {"commit": COMMIT, "dirty": False}}


class Specs(Fixture):
    def test_p2_02i_jobs_observe_with_the_reading_and_no_labels(self) -> None:
        jobs = stage.p2_02i_jobs(self.ctx, "instance")
        self.assertEqual(len(jobs), 60)
        first = jobs[0]
        self.assertEqual((first["arm"], first["types"], first["label_rows"], first["reading"]), ("observe", [], False, True))
        self.assertEqual(first["s1_mode"], "all_pairs")
        episode = first["episode_id"]
        self.assertEqual(Path(first["side_file"]).as_posix(),
                         (Path(self.args.out) / "side" / "instance" / "p2_dev" / "episodes" / episode / "side.npz").as_posix())
        self.assertEqual(Path(first["reference_job"]).as_posix(), f"/p2-02/jobs/p2_dev/instance/{episode}/s7/frozen/p2_job.json")
        argv = first["audit_argv"]
        self.assertEqual(argv[argv.index("--manifest-split") + 1], "train")
        self.assertEqual(Path(argv[argv.index("--cache-root") + 1]).as_posix(), "/data/vsmt_caches/s3-02-instance-3f6ef1d/train")
        self.assertEqual(Path(first["heads"]).as_posix(),
                         "/data/vsmt_private/s3-03-run/instance/training/round1/VSMT-lean/s7/weights_grouped.json")
        sam2 = stage.p2_02i_jobs(self.ctx, "sam2")[0]
        argv = sam2["audit_argv"]
        self.assertEqual((argv[argv.index("--mask-source") + 1], sam2["config"]), ("sam2", {"tau_r": 0.25}))
        self.assertEqual(sam2["s1_mode"], "apart_only")

    def test_test_paths_are_refused(self) -> None:
        self.args.data_root = "/root/test/data"
        with self.assertRaises(common.EntryRefusal):
            stage.p2_02i_jobs(self.ctx, "instance")

    def test_ceilings_b1_run_both_initialisations_and_hc_waits_for_the_checks(self) -> None:
        jobs = stage.ceiling_jobs(self.ctx, "b1")
        self.assertEqual(len(jobs), 120)
        self.assertEqual({(j["arm"], j["initialisation"]) for j in jobs}, {("T_B1", "a"), ("T_B1", "b")})
        self.assertEqual(len({j["out"] for j in jobs}), 120)
        with self.assertRaises(common.EntryRefusal):
            stage.ceiling_jobs(self.ctx, "hc")

    def test_ceilings_hc_read_the_p2_02i_decisions(self) -> None:
        out = Path(self.args.out)
        common.write_json(stage.step_path(out, "checks_b1"), {"initialisation": {"chosen": "b"}})
        common.write_json(stage.step_path(out, "p2_02i_instance"),
                          {"decision": {"decision": "proceed", "cell": "CP-R1", "tau_star": 0.7}, "s1": {"s1_mode": "all_pairs"}})
        common.write_json(stage.step_path(out, "p2_02i_sam2"),
                          {"decision": {"decision": "no_hc_arm", "cell": None, "tau_star": None}, "s1": {"s1_mode": "off"}})
        jobs = stage.ceiling_jobs(self.ctx, "hc")
        instance = [j for j in jobs if j["front_end"] == "instance"]
        sam2 = [j for j in jobs if j["front_end"] == "sam2"]
        self.assertEqual({(j["arm"], j["hc_cell"], j["hc_tau"], j["initialisation"]) for j in instance},
                         {("T_HC", "CP-R1", 0.7, "b")})
        self.assertEqual({(j["arm"], j["s1_mode"], j["hc_cell"]) for j in sam2}, {("T_B1", "off", None)})

    def test_p2_s3_waits_for_the_freeze_record(self) -> None:
        with mock.patch.object(stage, "FREEZE_PATH", self.tmp / "missing.json"):
            with self.assertRaises(common.EntryRefusal):
                stage.harvest_jobs(self.ctx, "instance", "r0")
        freeze = {"status": "approved", **{front: {"hc_cell": "CP-R1", "hc_tau": 0.7, "s1_mode": "all_pairs",
                                                   "initialisation": "a", "memory": "frozen"} for front in stage.FRONT_ENDS}}
        path = self.tmp / "freeze.json"
        common.write_json(path, freeze)
        with mock.patch.object(stage, "FREEZE_PATH", path):
            r0 = stage.harvest_jobs(self.ctx, "instance", "r0")
            self.assertEqual(len(r0), 252)
            self.assertEqual((r0[0]["arm"], r0[0]["types"], r0[0]["label_rows"]), ("observe", ["split", "merge", "hc_m", "hc_s"], True))
            r1 = stage.harvest_jobs(self.ctx, "instance", "r1")
            self.assertEqual({j["arm"] for j in r1}, {"B1", "B1_HC"})
            self.assertTrue(all(j["heads_payload"].endswith("s7.json") and "/t0/" in Path(j["heads_payload"]).as_posix() for j in r1))
            validation = stage.validation_jobs(self.ctx, "instance")
            self.assertEqual(len(validation), 43 * 5 * 6)
            b1_hc = next(j for j in validation if j["arm"] == "B1_HC" and j["seed"] == 31)
            self.assertIn("/t1/HC/s31.json", Path(b1_hc["heads_payload"]).as_posix())
            self.assertEqual(len(stage.validation_jobs(self.ctx, "sam2")), 43 * 6)
            common.write_json(path, {**freeze, "instance": {**freeze["instance"], "memory": "MS"}})
            with self.assertRaises(common.EntryRefusal):
                stage.harvest_jobs(self.ctx, "instance", "r0")


class Pool(Fixture):
    def setUp(self) -> None:
        super().setUp()
        script = self.tmp / "stand_in_job.py"
        script.write_text(STAND_IN_JOB, encoding="utf-8")
        patcher = mock.patch.object(stage, "JOB_SCRIPT", script)
        patcher.start()
        self.addCleanup(patcher.stop)

    def job(self, name: str, behaviour: str) -> dict:
        return {"job_id": f"x/{name}", "behaviour": behaviour, "frames": 10, "side_file": None, "our_commit": COMMIT,
                "out": str(Path(self.args.out) / "jobs" / name)}

    def test_keep_block_retry_and_interrupted(self) -> None:
        first = stage.run_jobs(self.ctx, [self.job("a", "succeeded"), self.job("b", "failed"), self.job("c", "crash")], step="t")
        self.assertFalse(first["complete"])
        self.assertEqual(first["failed"], 2)
        second = stage.run_jobs(self.ctx, [self.job("a", "succeeded"), self.job("b", "succeeded")], step="t")
        self.assertEqual((second["kept"], second["planned"], len(second["blocked"])), (1, 0, 1))
        self.args.retry_failed = True
        third = stage.run_jobs(self.ctx, [self.job("a", "succeeded"), self.job("b", "succeeded")], step="t")
        self.assertTrue(third["complete"])
        self.assertTrue((Path(self.args.out) / "jobs" / "b.failed-1" / "receipt.json").is_file())
        interrupted = Path(self.args.out) / "jobs" / "d"
        interrupted.mkdir(parents=True)
        (interrupted / "job.log").write_text("killed", encoding="utf-8")
        self.assertTrue(stage.run_jobs(self.ctx, [self.job("d", "succeeded")], step="t")["complete"])
        self.assertTrue((Path(self.args.out) / "jobs" / "d.interrupted-1" / "job.log").is_file())
        self.assertTrue(stage.step_path(Path(self.args.out), "run_t").is_file())

    def test_a_missing_side_file_is_refused_before_any_job(self) -> None:
        with self.assertRaises(common.EntryRefusal):
            stage.run_jobs(self.ctx, [{**self.job("a", "succeeded"), "side_file": str(self.tmp / "none.npz")}], step="t")


class P2_02iReport(Fixture):
    def test_report_reads_history_events_and_reading_ticks(self) -> None:
        jobs = stage.p2_02i_jobs(self.ctx, "instance")
        mug = "Mug|surface|2|4"
        for n, job in enumerate(jobs):
            out = Path(job["out"])
            out.mkdir(parents=True)
            good = n % 4 != 0
            top = {cell: {"partner": "e1", "score": 0.8 if (cell.startswith("CP") and good) else 0.3,
                          "majority": mug if cell.startswith("CP") else "Bowl|surface|3|1"} for cell in gallery.CELLS}
            common.write_json_gz(out / "history.json.gz", {"continuity_events": [{"object": mug, "tick": 20, "reappearance_key": "d|f"}]})
            common.write_json_gz(out / "reading.json.gz", {"ticks": [{"tick": 20, "young": {"e9": {"keys": ["d|f"], "top": top}},
                                                                     "recent": {"e9": {"keys": ["d|f"], "ticks": [20]}}}],
                                                           "pairs": {"frame": {}, "record": {}}})
            outputs = {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in ("history.json.gz", "reading.json.gz")}
            common.write_json(out / "receipt.json", {"status": "succeeded", "outputs": outputs})
        with mock.patch.object(stage, "context", return_value=self.ctx):
            code = stage.cmd_p2_02i_report(self.args)
        report = common.load_json(stage.step_path(Path(self.args.out), "p2_02i_instance"))
        self.assertEqual(report["hc"]["events"], 60)
        self.assertIn("CP-R1", report["hc"]["rule"]["carried"])
        self.assertEqual(code, 0)
        self.assertEqual((report["decision"]["decision"], report["decision"]["cell"]), ("proceed", "CP-R1"))
        self.assertEqual(report["s1"]["s1_mode"], "all_pairs")
        views = report["hc"]["views"]
        self.assertEqual((views["frames_elapsed"]["1"]["events"], views["views_held"]["1"]["events"]), (60, 60))
        self.assertEqual(report["events"][0]["views"]["repair_tick"], 20)


class JobScript(unittest.TestCase):
    def test_hc_and_the_reading_need_a_side_file(self) -> None:
        spec = {"side_file": None, "reading": True, "types": [], "front_end": "instance", "episode_id": "ep"}
        with self.assertRaises(RuntimeError):
            job_script.load_cp(spec)
        cp, seal = job_script.load_cp({**spec, "reading": False, "types": ["split", "merge"]})
        self.assertEqual((len(cp), seal), (0, None))
        with self.assertRaises(RuntimeError):
            job_script.load_cp({**spec, "reading": False, "types": ["hc_m"]})

    def test_a_heads_payload_must_carry_its_registered_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s7.json"
            path.write_text(json.dumps({"head_set": "B1", "seed": 7}), encoding="utf-8")
            spec = {"heads_payload": str(path), "heads_payload_sha256": "0" * 64, "head_set": "B1", "seed": 7}
            with self.assertRaises(RuntimeError):
                job_script.load_scorer(spec)
            spec["heads_payload_sha256"] = job_script.file_sha256(path)
            with self.assertRaises(RuntimeError):
                job_script.load_scorer({**spec, "seed": 19})


if __name__ == "__main__":
    unittest.main()
