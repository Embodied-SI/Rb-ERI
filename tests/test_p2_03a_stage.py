"""P2-03a stage entry (ops/p2/p2_03a.py) and job wrapper (ops/p2/p2_03_job.py) without frozen data.

Covered: the registered constants, the job specs (which cache, run root and set-aside directory each job names),
resume and set-aside of the cache phases, a pool run with a stand-in job script (kept, blocked, retried, interrupted,
an unfinished training kept for its checkpoint), and the setup job with the frozen job graph built over an MS cache
root.  The setup and graph tests use this checkout's copy of ``s3_03_manifest`` as a stand-in for the dea8c20
worktree the server runs (the copies differ in comments only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "ops" / "p2") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "ops" / "p2"))

import p2_common as common  # noqa: E402
import p2_03_job as jobmod  # noqa: E402
import p2_03a as stage  # noqa: E402

from identity_revision import p2_03_rule as rule  # noqa: E402

M4 = "procthor10k-0.1.2-train-06630"
M2 = "procthor10k-0.1.2-train-00269"
COMMIT = "c" * 40

STAND_IN_JOB = '''
import hashlib, json, sys
from pathlib import Path
spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
out = Path(spec["out"])
for extra in spec.get("set_aside_with", ()):
    folder = Path(extra["path"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "written.txt").write_text(spec["job_id"], encoding="utf-8")
if spec["behaviour"] == "crash":
    sys.exit(9)
body = {"job_id": spec["job_id"], "status": spec["behaviour"], "wall_seconds": 0.0}
if spec["behaviour"] == "succeeded":
    (out / "result.txt").write_text("ok", encoding="utf-8")
    body["outputs"] = {"result.txt": hashlib.sha256(b"ok").hexdigest()}
(out / "receipt.json").write_text(json.dumps(body), encoding="utf-8")
'''


def namespace(tmp: Path) -> argparse.Namespace:
    return argparse.Namespace(data_root=str(tmp / "data"), out=str(tmp / "out"), t2_dest=str(tmp / "t2"),
                              frozen_root=str(tmp / "frozen"))


class Fixture(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.protocol = stage.load_protocol()
        self.paths = stage.Paths(self.protocol, namespace(self.tmp))
        self.rows = stage.episodes(self.protocol)
        patcher = mock.patch.object(stage, "say")
        patcher.start()
        self.addCleanup(patcher.stop)


class Protocol(unittest.TestCase):
    def test_registered_constants(self):
        protocol = stage.load_protocol()
        self.assertEqual(protocol["frozen"]["commit"], stage.REGISTERED["frozen_commit"])
        self.assertEqual(list(rule.SEEDS), protocol["seeds"])

    def test_a_changed_constant_is_refused(self):
        protocol = stage.load_protocol()
        protocol["seeds"] = [7, 19]
        with self.assertRaisesRegex(common.EntryRefusal, "seeds"):
            stage.check_protocol(protocol)

    def test_episodes_are_the_s3_03_rows(self):
        rows = stage.episodes(stage.load_protocol())
        self.assertEqual((len(rows["train"]), len(rows["validation"])), (252, 43))
        self.assertEqual(rows["train"][0], {"episode_id": M4, "frames": 808})
        self.assertIn(M2, {row["episode_id"] for row in rows["validation"]})


class Jobs(Fixture):
    def test_pass_job_reads_the_variant_cache_and_sets_aside_outside_the_pass_root(self):
        job = stage.pass_job(self.protocol, self.paths, self.rows, COMMIT, variant="MS", round_index=0, episode=M4, frames=808,
                             run_root=self.paths.run_root("MS"), jobs_root=self.paths.out / "jobs")
        self.assertEqual(job["job_id"], f"MS/r0/{M4}")
        self.assertEqual(Path(job["inputs"]["roots"]["cache"]["instance"]["train"]), self.paths.data / "p2_caches/p2-03a/MS/train")
        self.assertEqual(Path(job["set_aside_with"][0]["path"]), self.paths.run_root("MS") / "instance" / "round0" / M4)
        aside = Path(job["set_aside_with"][0]["into"])
        self.assertNotIn(self.paths.run_root("MS") / "instance", [aside, *aside.parents])

    def test_audit_jobs_cover_every_arm_scope_episode_and_seed(self):
        jobs = stage.audit_jobs(self.protocol, self.paths, self.rows, COMMIT, list(rule.ARMS))
        self.assertEqual(len(jobs), 3 * 2 * 43 * 5)
        self.assertEqual(len({job["out"] for job in jobs}), len(jobs))
        frozen = next(job for job in jobs if job["arm"] == "frozen")
        self.assertEqual(Path(frozen["run_root"]), self.paths.released_run())
        self.assertEqual(Path(frozen["inputs"]["roots"]["cache"]["instance"]["validation"]), self.paths.frozen_cache("validation"))
        ms_f = next(job for job in jobs if job["arm"] == "MS-F")
        self.assertEqual(Path(ms_f["run_root"]), self.paths.run_root("MS-F"))
        self.assertEqual(Path(ms_f["inputs"]["roots"]["cache"]["instance"]["validation"]), self.paths.cache("MS-F", "validation"))
        self.assertEqual({job["config_index"] for job in jobs}, {8})

    def test_m2_reference_is_the_registered_path(self):
        reference = self.paths.m2_reference(M2, 7, 8).relative_to(self.tmp / "t2").as_posix()
        self.assertEqual(f"<t2 dest>/{reference}", self.protocol["mechanism_checks"]["M2"]["reference"])

    def test_trained_needs_a_complete_receipt_and_five_heads(self):
        self.assertFalse(stage.trained(self.paths, "MS"))
        common.write_json(self.paths.steps() / "train.json", {"variants": list(stage.VARIANTS), "complete": True})
        for seed in stage.REGISTERED["seeds"]:
            heads = self.paths.run_root("MS") / "instance/training/round1/VSMT-lean" / f"s{seed}" / "weights_grouped.json"
            common.write_json(heads, {})
        self.assertTrue(stage.trained(self.paths, "MS"))
        self.assertFalse(stage.trained(self.paths, "MS-F"))


class CacheResume(Fixture):
    def task(self) -> dict:
        return stage.cache_task(self.paths, "train", M4, 808, COMMIT, self.protocol, 20.0)

    def test_a_partial_write_is_set_aside_outside_the_cache_root(self):
        task = self.task()
        partial = Path(task["caches"]["MS"]).with_name(M4 + ".partial")
        partial.mkdir(parents=True)
        self.assertEqual(stage.phase_state(task, "write", "MS"), "interrupted")
        todo, blocked, moved = stage.prepare_phase([task], "write", "MS", retry_failed=False, paths=self.paths)
        self.assertEqual((len(todo), blocked, todo[0]["variant"]), (1, [], "MS"))
        self.assertFalse(partial.exists())
        self.assertEqual(Path(moved[0]), self.paths.data / "p2_caches/p2-03a/set-aside/MS/train" / f"{M4}.partial.interrupted-1")

    def test_a_failed_phase_waits_for_retry_failed(self):
        task = self.task()
        receipt = Path(task["work"]) / "plan_receipt.json"
        common.write_json(receipt, {"status": "failed"})
        todo, blocked, _ = stage.prepare_phase([task], "plan", None, retry_failed=False, paths=self.paths)
        self.assertEqual((todo, blocked), ([], [f"train/{M4}"]))
        todo, blocked, moved = stage.prepare_phase([task], "plan", None, retry_failed=True, paths=self.paths)
        self.assertEqual(len(todo), 1)
        self.assertTrue((Path(task["work"]) / "plan_receipt.failed-1.json").is_file())

    def test_a_done_phase_needs_its_output_digests(self):
        task = self.task()
        work = Path(task["work"])
        work.mkdir(parents=True)
        (work / "plan.json.gz").write_bytes(b"plan")
        common.write_json(work / "plan_receipt.json", {"status": "succeeded",
                                                       "outputs": {"plan.json.gz": hashlib.sha256(b"plan").hexdigest()}})
        self.assertEqual(stage.phase_state(task, "plan"), "done")
        (work / "plan.json.gz").write_bytes(b"changed")
        self.assertEqual(stage.phase_state(task, "plan"), "failed")

    def test_cache_totals_count_a_mechanism_failure(self):
        task = self.task()
        work = Path(task["work"])
        report = {"passed": False, "m1": {"frames": 808, "identical": 807, "small_fragments": 5},
                  "m3": {"frames": 808, "pure": 808}}
        common.write_json(work / "check_MS.json", report)
        common.write_json(work / "check_MS_receipt.json", {"status": "failed", "reason": "mechanism_check_failed"})
        totals = stage.cache_totals([task], ["MS", "MS-F"])
        self.assertEqual(totals["MS"]["failed_episodes"], [f"train/{M4}"])
        self.assertEqual((totals["MS"]["m1_identical"], totals["MS"]["complete"]), (807, False))
        self.assertEqual(totals["MS-F"]["checked"], 0)


class Pool(Fixture):
    def setUp(self) -> None:
        super().setUp()
        script = self.tmp / "stand_in_job.py"
        script.write_text(STAND_IN_JOB, encoding="utf-8")
        patcher = mock.patch.object(stage, "JOB_SCRIPT", script)
        patcher.start()
        self.addCleanup(patcher.stop)

    def job(self, name: str, behaviour: str, *, kind: str = "pass") -> dict:
        aside = {"path": str(self.paths.out / "runs" / "MS" / "instance" / "round0" / name),
                 "into": str(self.paths.out / "set-aside" / "MS" / "round0")}
        return {"job_id": f"MS/r0/{name}", "kind": kind, "our_commit": COMMIT, "behaviour": behaviour, "frames": 10,
                "out": str(self.paths.out / "jobs" / name), "set_aside_with": [aside]}

    def pool_run(self, jobs: list[dict], *, retry: bool = False) -> dict:
        return stage.run_jobs(jobs, workers=2, retry_failed=retry, min_free_gib=0.0, paths=self.paths)

    def test_keep_block_retry_and_interrupted(self):
        first = self.pool_run([self.job("a", "succeeded"), self.job("b", "failed"), self.job("c", "crash")])
        self.assertEqual({r["job_id"]: r["status"] for r in first["results"]},
                         {"MS/r0/a": "succeeded", "MS/r0/b": "failed", "MS/r0/c": "failed"})
        self.assertFalse(first["complete"])
        second = self.pool_run([self.job("a", "succeeded"), self.job("b", "succeeded")])
        self.assertEqual((second["kept"], second["planned"], len(second["blocked"])), (1, 0, 1))
        third = self.pool_run([self.job("a", "succeeded"), self.job("b", "succeeded")], retry=True)
        self.assertTrue(third["complete"])
        self.assertTrue((self.paths.out / "jobs" / "b.failed-1" / "receipt.json").is_file())
        self.assertTrue((self.paths.out / "set-aside" / "MS" / "round0" / "b.failed-1" / "written.txt").is_file())
        interrupted = self.paths.out / "jobs" / "d"
        interrupted.mkdir(parents=True)
        (interrupted / "job.log").write_text("killed", encoding="utf-8")
        self.assertTrue(self.pool_run([self.job("d", "succeeded")])["complete"])
        self.assertTrue((self.paths.out / "jobs" / "d.interrupted-1" / "job.log").is_file())

    def test_an_unfinished_training_is_kept_for_its_checkpoint(self):
        job = self.job("t", "failed", kind="train")
        self.pool_run([job])
        training = Path(job["set_aside_with"][0]["path"])
        self.assertTrue((training / "written.txt").is_file())
        self.pool_run([{**job, "behaviour": "succeeded"}], retry=True)
        self.assertTrue((training / "written.txt").is_file())  # not moved: no training receipt, it resumes
        self.assertFalse((self.paths.out / "set-aside" / "MS" / "round0" / "t.failed-1").exists())


class SetupAndGraph(Fixture):
    def context(self):
        manifest = jobmod.load_manifest(PROJECT_ROOT)
        inputs = stage.variant_inputs(self.paths, self.rows, "MS")
        spec = {"run_root": str(self.paths.run_root("MS")), "inputs": inputs, "our_commit": COMMIT}
        return manifest, spec, jobmod.context(manifest, spec)

    def test_setup_writes_the_registered_values_once(self):
        manifest, spec, ctx = self.context()
        result = jobmod.run_setup(spec, manifest, ctx, PROJECT_ROOT, self.tmp)
        registered = manifest.arms.elu_p_fitted(manifest.load_json(manifest.S0_05_CONTRACT), "simulator_instance_masks")
        self.assertEqual(result["values"], registered)
        self.assertEqual(ctx.fit_values("instance"), registered)
        self.assertEqual(ctx.train_threads(), 1)
        jobmod.run_setup(spec, manifest, ctx, PROJECT_ROOT, self.tmp)  # idempotent
        path = ctx.fit_values_path("instance")
        body = common.load_json(path)
        common.write_json(path, {**body, "values": {**body["values"], "match_gain": 1.0}})
        with self.assertRaisesRegex(RuntimeError, "other ELU-P values"):
            jobmod.run_setup(spec, manifest, ctx, PROJECT_ROOT, self.tmp)

    def test_frozen_commands_read_the_ms_cache(self):
        manifest, spec, ctx = self.context()
        jobmod.run_setup(spec, manifest, ctx, PROJECT_ROOT, self.tmp)
        argv = jobmod.frozen_job(manifest, ctx, f"instance/r0/{M4}").build()
        self.assertEqual(Path(argv[argv.index("--cache-root") + 1]), self.paths.cache("MS", "train"))
        config = json.loads(argv[argv.index("--heuristic-labels") + 1])
        self.assertEqual(config["match_gain"], ctx.fit_values("instance")["match_gain"])
        train = jobmod.frozen_job(manifest, ctx, "instance/t1/VSMT-lean/s19").build()
        self.assertEqual(train[train.index("--threads") + 1], "1")
        self.assertIn(f"{self.paths.run_root('MS') / 'instance' / 'round1'}:VSMT-lean:teacher", train)
        with self.assertRaisesRegex(RuntimeError, "no job"):
            jobmod.frozen_job(manifest, ctx, "instance/r0/not-an-episode")


class Prediction(unittest.TestCase):
    def test_prediction_scales_the_trial_rates(self):
        rows = {"train": [{"episode_id": "a", "frames": 3600}], "validation": [{"episode_id": "b", "frames": 360}]}
        rate = {v: 1.0 for v in stage.VARIANTS}
        timings = {"plan_s_per_frame": 1.0, "encode_gpu_s_per_frame": 0.1, "encode_wall_s_per_frame": 0.2,
                   "write_s_per_frame": rate, "check_s_per_frame": rate, "cache_bytes_per_frame": {v: 1024.0 for v in stage.VARIANTS},
                   "r0_s_per_frame": 1.0, "r1_s_per_frame": 1.0, "audit_s_per_frame": 10.0}
        out = stage.predict(rows, {"seeds": [7, 19, 31, 43, 59]}, timings)
        self.assertEqual(out["cache_cpu_hours"]["plan"], 1.1)
        self.assertEqual(out["pass_cpu_hours"]["r0"], 2.0)  # two variants
        self.assertEqual(out["audit_cpu_hours"], 30.0)  # 3 arms x 2 scopes x 5 seeds x 360 frames x 10 s


if __name__ == "__main__":
    unittest.main()
