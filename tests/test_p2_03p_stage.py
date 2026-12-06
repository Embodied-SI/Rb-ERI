"""P2-03a-P pilot entry (ops/p2/p2_03p.py) and job wrapper (ops/p2/p2_03p_job.py) without frozen data.

Covered: the protocol's house lists against item 2, the run-context inputs (evaluation houses in the validation slot
with the train roots), the job specs of both trained arms and of the audits, the audit command of the frozen run
context switched to ``--manifest-split train``, the frozen job graph over the pilot inputs (passes for the 50
training and selection episodes only), the cache step's call of ``p2_03a.py cache``, the step preconditions, the
pass-root and training checks of the report, and a pool run through the pilot's job script.  The run-context and
graph tests use this checkout's copy of ``s3_03_manifest`` as a stand-in for the dea8c20 worktree the server runs.
"""
from __future__ import annotations

import argparse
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
import p2_03p as entry  # noqa: E402
import p2_03p_job as pilot_job  # noqa: E402

from identity_revision import p2_03p_pilot as pilot  # noqa: E402

COMMIT = "c" * 40

STAND_IN_JOB = '''
import json, sys
from pathlib import Path
spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
out = Path(spec["out"])
(out / "receipt.json").write_text(json.dumps({"job_id": spec["job_id"], "status": "succeeded", "wall_seconds": 0.0,
                                               "script": Path(sys.argv[0]).name}), encoding="utf-8")
'''


def namespace(tmp: Path) -> argparse.Namespace:
    return argparse.Namespace(data_root=str(tmp / "data"), out=str(tmp / "pilot"), p2_03a_out=str(tmp / "p2-03a"),
                              frozen_root=str(tmp / "frozen"))


class Fixture(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.a_protocol = stage.load_protocol()
        self.protocol = entry.load_protocol()
        self.paths = entry.PilotPaths(self.a_protocol, namespace(self.tmp))
        self.rows = entry.houses(self.protocol)
        self.base = stage.job_base(self.a_protocol, self.paths.cache, COMMIT)
        for module in (entry, stage):
            patcher = mock.patch.object(module, "say")
            patcher.start()
            self.addCleanup(patcher.stop)

    def argv(self, command: str, *extra: str) -> list[str]:
        return [command, "--data-root", str(self.tmp / "data"), "--out", str(self.tmp / "pilot"),
                "--p2-03a-out", str(self.tmp / "p2-03a"), "--allow-dirty", *extra]


class Protocol(Fixture):
    def test_house_lists_follow_item_2(self):
        rows = self.rows
        self.assertEqual([len(rows[g]) for g in entry.GROUPS], [40, 10, 20])
        ids = [r["episode_id"] for g in entry.GROUPS for r in rows[g]]
        self.assertEqual(len(set(ids)), 70)
        self.assertEqual(sum(r["frames"] for g in entry.GROUPS for r in rows[g]), self.protocol["compute_estimate"]["frames"])
        position = {h: i for i, h in enumerate(common.load_json(entry.MANIFEST_PATH)["train"])}
        self.assertTrue(all(position[r["episode_id"]] >= 240 for r in rows["selection"]))
        self.assertTrue(all(position[r["episode_id"]] < 240 for g in ("training", "evaluation") for r in rows[g]))
        self.assertLess(max(position[r["episode_id"]] for r in rows["training"]),
                        min(position[r["episode_id"]] for r in rows["evaluation"]))
        validation = {r["episode_id"] for r in stage.episodes(self.a_protocol)["validation"]}
        self.assertFalse(validation & set(ids))

    def test_a_changed_house_list_is_refused(self):
        changed = json.loads(entry.PROTOCOL_PATH.read_text(encoding="utf-8"))
        changed["houses"]["evaluation"][0], changed["houses"]["training"][0] = (changed["houses"]["training"][0],
                                                                                changed["houses"]["evaluation"][0])
        path = self.tmp / "protocol.json"
        common.write_json(path, changed)
        with mock.patch.object(entry, "PROTOCOL_PATH", path):
            with self.assertRaisesRegex(common.EntryRefusal, "training houses"):
                entry.load_protocol()

    def test_a_changed_rule_is_refused(self):
        changed = json.loads(entry.PROTOCOL_PATH.read_text(encoding="utf-8"))
        changed["rule"]["go"]["delta_a2_at_least"] = -0.02
        path = self.tmp / "protocol.json"
        common.write_json(path, changed)
        with mock.patch.object(entry, "PROTOCOL_PATH", path):
            with self.assertRaisesRegex(common.EntryRefusal, "pilot rule"):
                entry.load_protocol()


class Jobs(Fixture):
    def test_inputs_carry_the_evaluation_houses_in_the_validation_slot_with_train_roots(self):
        inputs = entry.pilot_inputs(self.paths, "MS", self.rows)
        roots = inputs["roots"]
        self.assertEqual(roots["raw"]["validation"], roots["raw"]["train"])
        self.assertEqual(Path(roots["raw"]["train"]), self.paths.cache.raw("train"))
        self.assertEqual(Path(roots["geometry"]["validation"]), self.paths.cache.geometry("train"))
        self.assertEqual(Path(roots["cache"]["instance"]["validation"]), self.paths.cache.cache("MS", "train"))
        self.assertEqual(len(inputs["episodes"]["instance"]["train"]), 50)
        self.assertEqual(inputs["episodes"]["instance"]["validation"], self.rows["evaluation"])
        frozen = entry.pilot_inputs(self.paths, "frozen", self.rows)["roots"]["cache"]["instance"]
        self.assertEqual(Path(frozen["train"]), self.paths.cache.frozen_cache("train"))

    def test_pass_jobs_read_their_arm_cache_and_set_aside_outside_the_pass_root(self):
        row = self.rows["training"][0]
        for arm, cache in (("MS-P", self.paths.cache.cache("MS", "train")), ("F-P", self.paths.cache.frozen_cache("train"))):
            job = entry.pass_job(self.base, self.paths, self.rows, arm, 0, row)
            self.assertEqual((job["job_id"], job["cache_kind"]), (f"{arm}/r0/{row['episode_id']}", entry.CACHE_KIND[arm]))
            self.assertEqual(Path(job["inputs"]["roots"]["cache"]["instance"]["train"]), cache)
            self.assertIn(str(cache / row["episode_id"]), job["read_paths"])
            self.assertEqual(Path(job["run_root"]), self.tmp / "pilot" / "runs" / arm)
            pass_root = Path(job["run_root"]) / "instance"
            aside = Path(job["set_aside_with"][0]["into"])
            self.assertNotIn(pass_root, [aside, *aside.parents])
        self.assertEqual(entry.train_job(self.base, self.paths, self.rows, "F-P", 1)["job_id"], "F-P/t1/s7")

    def test_audit_jobs_cover_three_arms_two_scopes_twenty_houses_on_the_train_split(self):
        jobs = entry.audit_jobs(self.base, self.paths, self.rows)
        self.assertEqual(len(jobs), 3 * 2 * 20)
        self.assertEqual(len({job["out"] for job in jobs}), len(jobs))
        self.assertEqual({job["manifest_split"] for job in jobs}, {"train"})
        self.assertEqual({job["seed"] for job in jobs}, {7})
        self.assertEqual({job["episode_id"] for job in jobs}, {r["episode_id"] for r in self.rows["evaluation"]})
        released = next(job for job in jobs if job["arm"] == "released")
        self.assertEqual((Path(released["run_root"]), released["cache_kind"]), (self.paths.cache.released_run(), "frozen"))
        ms = next(job for job in jobs if job["arm"] == "MS-P")
        self.assertEqual(Path(ms["inputs"]["roots"]["cache"]["instance"]["validation"]), self.paths.cache.cache("MS", "train"))
        validation_raw = str(self.paths.cache.raw("validation"))
        self.assertFalse(any(p.startswith(validation_raw) for job in jobs for p in job["read_paths"]))


class RunContext(Fixture):
    def spec(self, **extra) -> dict:
        return {"run_root": str(self.paths.run_root("MS-P")), "inputs": entry.pilot_inputs(self.paths, "MS", self.rows),
                "our_commit": COMMIT, **extra}

    def test_the_audit_command_names_the_train_split_and_train_roots(self):
        manifest = jobmod.load_manifest(PROJECT_ROOT)
        episode = self.rows["evaluation"][0]["episode_id"]
        ctx = pilot_job.pilot_context(manifest, self.spec(manifest_split="train"))
        argv = ctx.audit("instance", episode, "VSMT-lean", 7, [(8, {"tau_r": 0.8})], heads=Path("heads.json"))
        self.assertEqual(argv[argv.index("--manifest-split") + 1], "train")
        self.assertEqual(argv.count("--manifest-split"), 1)
        self.assertEqual(Path(argv[argv.index("--cache-root") + 1]), self.paths.cache.cache("MS", "train"))
        self.assertEqual(Path(argv[argv.index("--episode-root") + 1]), self.paths.cache.raw("train") / episode)
        plain = pilot_job.pilot_context(manifest, self.spec())
        self.assertIs(type(plain), manifest.RunContext)
        argv = plain.audit("instance", episode, "VSMT-lean", 7, [(8, {"tau_r": 0.8})])
        self.assertEqual(argv[argv.index("--manifest-split") + 1], "validation")
        with self.assertRaisesRegex(RuntimeError, "manifest_split"):
            pilot_job.pilot_context(manifest, self.spec(manifest_split="test"))

    def test_the_frozen_graph_passes_only_the_training_and_selection_episodes(self):
        manifest = jobmod.load_manifest(PROJECT_ROOT)
        spec = self.spec()
        ctx = pilot_job.pilot_context(manifest, spec)
        jobmod.run_setup(spec, manifest, ctx, PROJECT_ROOT, self.tmp)
        for row in self.rows["training"][:1] + self.rows["selection"][:1]:
            argv = jobmod.frozen_job(manifest, ctx, f"instance/r0/{row['episode_id']}").build()
            self.assertEqual(Path(argv[argv.index("--cache-root") + 1]), self.paths.cache.cache("MS", "train"))
        with self.assertRaisesRegex(RuntimeError, "no job"):
            jobmod.frozen_job(manifest, ctx, f"instance/r0/{self.rows['evaluation'][0]['episode_id']}")
        train = jobmod.frozen_job(manifest, ctx, "instance/t1/VSMT-lean/s7").build()
        self.assertIn(f"{self.paths.run_root('MS-P') / 'instance' / 'round0'}:ELU-P:teacher", train)


class Steps(Fixture):
    def test_cache_runs_the_p2_03a_entry_on_the_70_pilot_episodes(self):
        calls = []
        with mock.patch.object(stage, "main", side_effect=lambda argv: calls.append(argv) or 0), \
                mock.patch.object(stage, "frozen_worktree"):
            code = entry.main(self.argv("cache", "--frozen-root", str(self.tmp / "frozen")))
        argv = calls[0]
        self.assertEqual(argv[0], "cache")
        self.assertEqual(argv[argv.index("--out") + 1], str(self.tmp / "p2-03a"))
        self.assertEqual((argv[argv.index("--variants") + 1], argv[argv.index("--splits") + 1]), ("MS", "train"))
        episodes = argv[argv.index("--episodes") + 1].split(",")
        self.assertEqual(len(episodes), 70)
        self.assertNotIn("--retry-failed", argv)
        receipt = common.load_json(self.tmp / "pilot" / "steps" / "cache.json")
        self.assertEqual((receipt["mechanism"]["episodes"], receipt["passed"], code), (70, False, 1))  # nothing checked yet

    def test_train_waits_for_the_cache_step_and_the_trial(self):
        with mock.patch.object(stage, "frozen_worktree"):
            self.assertEqual(entry.main(self.argv("train", "--frozen-root", str(self.tmp / "frozen"))), 2)
            common.write_json(self.tmp / "pilot" / "steps" / "cache.json", {"passed": True})
            with mock.patch.object(entry, "say") as said:
                self.assertEqual(entry.main(self.argv("train", "--frozen-root", str(self.tmp / "frozen"))), 2)
            self.assertIn("trial", said.call_args[0][0])

    def test_audit_waits_for_both_trainings(self):
        common.write_json(self.tmp / "pilot" / "steps" / "cache.json", {"passed": True})
        with mock.patch.object(stage, "frozen_worktree"), mock.patch.object(entry, "say") as said:
            self.assertEqual(entry.main(self.argv("audit", "--frozen-root", str(self.tmp / "frozen"))), 2)
        self.assertIn("MS-P", said.call_args[0][0])

    def test_report_refuses_missing_audits(self):
        with mock.patch.object(entry, "say") as said:
            self.assertEqual(entry.main(self.argv("report")), 2)
        self.assertIn("120 pilot audits are not done", said.call_args[0][0])


class Checks(Fixture):
    def test_pass_roots_hold_exactly_the_trained_episodes(self):
        trained = [r["episode_id"] for r in entry.trained_rows(self.rows)]
        for round_index in (0, 1):
            for episode in trained:
                (self.paths.run_root("F-P") / "instance" / f"round{round_index}" / episode).mkdir(parents=True)
        self.assertTrue(entry.pass_roots_state(self.paths, "F-P", self.rows)["passed"])
        leaked = self.rows["evaluation"][0]["episode_id"]
        (self.paths.run_root("F-P") / "instance" / "round1" / leaked).mkdir()
        state = entry.pass_roots_state(self.paths, "F-P", self.rows)
        self.assertFalse(state["passed"])
        self.assertEqual(state["round1"]["evaluation_houses"], [leaked])
        self.assertFalse(entry.pass_roots_state(self.paths, "MS-P", self.rows)["passed"])  # nothing there

    def test_training_state_needs_two_succeeded_receipts_and_heads(self):
        self.assertFalse(entry.training_state(self.paths, "MS-P")["passed"])
        for name in ("t0", "t1"):
            common.write_json(self.paths.jobs() / "MS-P" / name / "s7" / "receipt.json", {"status": "succeeded"})
        self.assertFalse(entry.training_state(self.paths, "MS-P")["passed"])  # heads missing
        heads = self.paths.run_root("MS-P") / "instance/training/round1/VSMT-lean/s7/weights_grouped.json"
        common.write_json(heads, {})
        self.assertTrue(entry.training_state(self.paths, "MS-P")["passed"])
        common.write_json(self.paths.jobs() / "MS-P" / "t1" / "s7" / "receipt.json", {"status": "failed", "diverged": True})
        self.assertFalse(entry.training_state(self.paths, "MS-P")["passed"])

    def test_the_pool_runs_the_pilot_job_script_and_restores_p2_03a(self):
        script = self.tmp / "stand_in_job.py"
        script.write_text(STAND_IN_JOB, encoding="utf-8")
        job = {"job_id": "F-P/setup", "kind": "setup", "our_commit": COMMIT, "frames": 0,
               "out": str(self.paths.jobs() / "F-P" / "setup")}
        args = argparse.Namespace(workers=None, retry_failed=False, min_free_gib=0.0)
        original = stage.JOB_SCRIPT
        with mock.patch.object(entry, "JOB_SCRIPT", script), \
                mock.patch.object(stage, "workers_for", return_value={"workers": 1, "rule": "test"}):
            pool = entry.run_pool([job], "pass", self.a_protocol, self.paths, args)
        self.assertTrue(pool["complete"])
        self.assertEqual(common.load_json(Path(job["out"]) / "receipt.json")["script"], "stand_in_job.py")
        self.assertEqual(stage.JOB_SCRIPT, original)
        self.assertEqual(entry.JOB_SCRIPT.name, "p2_03p_job.py")


def payload(job: dict, node_f1: float) -> dict:
    """A ``p2_job.json`` of one audit job with the given node F1 (both scopes of a run end in the same memory)."""

    analysis = {"idf1": {"idf1": 0.8}, "b_cubed": {"precision": 0.9, "recall": 0.7},
                "history_continuity": {"hc10": 0.5, "hc_end": 0.4}}
    report = {"node_prf1": {"node_f1": node_f1, "node_precision": node_f1 + 0.02, "node_recall": node_f1 - 0.02},
              "identity_continuity": {"identity_continuity": 0.2}, "missing_residual_rate": {"missing_residual_rate": 0.1},
              "false_retract_rate": {"false_retract_rate": 0.0}, "retrieval_success": {"retrieval_success": 0.5}}
    digest = f"{job['arm']}:{job['episode_id']}"
    return {"arm": job["arm"], "scope": job["scope"], "episode_id": job["episode_id"], "seed": job["seed"],
            "first_paper": {"report": report, "final_memory_digest": digest, "trajectory_sha256": digest},
            "diagnostics": {"frozen": {"analysis": analysis}, "expanded": {"analysis": analysis},
                            "small_only_entities": {"small_only": {"active": 1}, "small_only_total": 1}}}


@mock.patch.dict(pilot.BOOTSTRAP, {"iterations": 400})
class Report(Fixture):
    def write_audits(self) -> None:
        for index, job in enumerate(entry.audit_jobs(self.base, self.paths, self.rows)):
            house = [r["episode_id"] for r in self.rows["evaluation"]].index(job["episode_id"])
            gain = 0.04 if (job["arm"], job["scope"]) == ("MS-P", "expanded") else 0.0
            out = Path(job["out"])
            common.write_json(out / "p2_job.json", payload(job, 0.70 + 0.005 * house + gain + 0.0001 * (index % 3)))
            common.write_json(out / "receipt.json", {"status": "succeeded",
                                                     "outputs": {"p2_job.json": common.file_sha256(out / "p2_job.json")}})

    def test_a_failed_mechanism_check_makes_the_decision_invalid(self):
        self.write_audits()
        target = self.tmp / "export.json"
        self.assertEqual(entry.main(self.argv("report", "--export", str(target))), 3)
        export = common.load_json(target)
        self.assertEqual((export["evaluation"]["decision"], export["decision"]), ("go", "invalid"))
        self.assertFalse(export["mechanism_checks_passed"])
        self.assertTrue(export["mechanism_checks"]["scope_consistency"]["identical"])
        self.assertEqual(len(export["rows"]), 120)
        self.assertEqual(export["rows"][0]["arm"], "MS-P")

    def test_with_every_check_passed_the_rule_decides(self):
        self.write_audits()
        target = self.tmp / "export.json"
        with mock.patch.object(entry, "cache_state", return_value={"complete": True}), \
                mock.patch.object(entry, "trial_passed", return_value=True), \
                mock.patch.object(entry, "training_state", return_value={"passed": True}), \
                mock.patch.object(entry, "pass_roots_state", return_value={"passed": True}):
            self.assertEqual(entry.main(self.argv("report", "--export", str(target))), 0)
        export = common.load_json(target)
        self.assertEqual(export["decision"], "go")
        self.assertAlmostEqual(export["evaluation"]["delta_a1"]["mean"], 0.04, delta=0.001)
        self.assertAlmostEqual(export["evaluation"]["delta_a2"]["mean"], 0.0, delta=0.001)
        self.assertEqual(export["houses"]["evaluation"], [r["episode_id"] for r in self.rows["evaluation"]])


if __name__ == "__main__":
    unittest.main()
