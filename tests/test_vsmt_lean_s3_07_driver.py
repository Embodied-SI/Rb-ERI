"""S3-07 (ruling 111-8 step 6): the driver ops/vsmt/s3_07_manifest.py -- E1 whitelist, E2 comparison, the job graph, the inputs
and the statistics step on synthetic merged audits."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for item in (ROOT / "src", ROOT / "ops" / "vsmt"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import s3_07_manifest as drv  # noqa: E402
from vsmt import lean_arms as arms  # noqa: E402
from vsmt import lean_s3_04 as s4  # noqa: E402
from vsmt import lean_s3_07 as s7  # noqa: E402

SCENES = [f"{i:08x}-0000-0000-0000-000000000000" for i in (1, 2, 3)]
EPISODES = [f"3rscan-{scene}-{i:08x}-1111-1111-1111-111111111111" for scene in SCENES for i in range(2)]


class WhitelistTests(unittest.TestCase):
    def test_e1_allows_only_the_s3_07_files_and_the_registration_edits(self) -> None:
        recorded = {"files": {"src/vsmt/lean_memory.py": "a", "ops/vsmt/lean_s1_03_cache.py": "b",
                              "configs/vsmt/lean_s1_03_frontend_cache_v1.json": "c", "ops/vsmt/s3_05_manifest.py": "d"}}
        current = {"files": {"src/vsmt/lean_memory.py": "a", "ops/vsmt/lean_s1_03_cache.py": "b2",
                             "configs/vsmt/lean_s1_03_frontend_cache_v1.json": "c2", "ops/vsmt/s3_05_manifest.py": "d",
                             "src/vsmt/lean_s3_07.py": "e", "ops/vsmt/s3_07_manifest.py": "f", "configs/vsmt/lean_s3_07_3rscan_v1.json": "g"}}
        self.assertEqual(drv.disallowed_code_differences(recorded, current), [])
        current["files"]["src/vsmt/lean_memory.py"] = "changed"
        current["files"]["ops/vsmt/s3_06_new.py"] = "x"
        self.assertEqual(drv.disallowed_code_differences(recorded, current), ["added:ops/vsmt/s3_06_new.py", "changed:src/vsmt/lean_memory.py"])
        del current["files"]["ops/vsmt/s3_05_manifest.py"]
        self.assertIn("removed:ops/vsmt/s3_05_manifest.py", drv.disallowed_code_differences(recorded, current))

    def test_registration_problems_name_an_unregistered_commit_and_the_glob(self) -> None:
        problems = drv.registration_problems("0" * 40)
        self.assertTrue(any(p.startswith("converter_commit_not_registered") for p in problems))
        import lean_s1_03_cache as cache_runner

        globs = getattr(cache_runner, "EPISODE_DIRECTORY_GLOBS", ("procthor10k-*",))
        self.assertEqual(any(p.startswith("cache_generator_does_not_scan_3rscan") for p in problems), "3rscan-*" not in globs)


class RegistrationTests(unittest.TestCase):
    def test_the_cache_generator_scans_both_episode_name_patterns(self) -> None:
        import lean_s1_03_cache as cache_runner

        self.assertEqual(cache_runner.EPISODE_DIRECTORY_GLOBS, ("procthor10k-*", "3rscan-*"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("procthor10k-0.1.2-train-00002", "3rscan-aaaa-bbbb", "procthor10k-0.1.2-train-00001", "other-dir"):
                (root / name).mkdir()
            self.assertEqual([d.name for d in cache_runner.episode_directories(root)],
                             ["3rscan-aaaa-bbbb", "procthor10k-0.1.2-train-00001", "procthor10k-0.1.2-train-00002"])

    def test_a_step_stays_passed_across_a_registration_only_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp)
            drv.write_json(drv.step_path(run_root, "reader-check"), {"pass": True, "code_commit": "a" * 40})
            with mock.patch.object(drv, "git", side_effect=lambda *a: {("rev-parse", "HEAD"): "b" * 40,
                                                                      ("diff", "--name-only", "a" * 40, "HEAD"):
                                                                      "configs/vsmt/lean_s1_03_frontend_cache_v1.json\ntests/test_x.py\ndocs/DECISIONS.md"}[a]):
                self.assertTrue(drv.passed(run_root, "reader-check"))
            with mock.patch.object(drv, "git", side_effect=lambda *a: {("rev-parse", "HEAD"): "b" * 40,
                                                                      ("diff", "--name-only", "a" * 40, "HEAD"):
                                                                      "configs/vsmt/lean_s1_03_frontend_cache_v1.json\nsrc/vsmt/lean_memory.py"}[a]):
                self.assertFalse(drv.passed(run_root, "reader-check"))
            with mock.patch.object(drv, "git", side_effect=lambda *a: {("rev-parse", "HEAD"): "b" * 40,
                                                                      ("diff", "--name-only", "a" * 40, "HEAD"):
                                                                      "ops/vsmt/s3_07_manifest.py\nsrc/vsmt/lean_s3_07.py"}[a]):
                self.assertTrue(drv.passed(run_root, "reader-check"))  # the S3-07 files are not frozen code
            with mock.patch.object(drv, "git", return_value="a" * 40):
                self.assertTrue(drv.passed(run_root, "reader-check"))


class E2Tests(unittest.TestCase):
    def test_e2_compares_seals_front_by_front(self) -> None:
        exports = {front: {"episodes": [{"episode_id": e, "episode_seal_sha256": f"{front}-{e}"} for e in drv.E2_EPISODES]}
                   for front in drv.FRONTS}
        regenerated = {front: {e: {"status": "succeeded", "episode_seal_sha256": f"{front}-{e}"} for e in drv.E2_EPISODES}
                       for front in drv.FRONTS}
        rows = drv.e2_comparison(regenerated, exports)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["identical"] for row in rows))
        regenerated["sam2"][drv.E2_EPISODES[1]]["episode_seal_sha256"] = "other"
        regenerated["instance"][drv.E2_EPISODES[0]] = {"status": "failed", "episode_seal_sha256": None}
        rows = drv.e2_comparison(regenerated, exports)
        self.assertEqual([(r["front"], r["episode_id"]) for r in rows if not r["identical"]],
                         [("instance", drv.E2_EPISODES[0]), ("sam2", drv.E2_EPISODES[1])])


def receipt_fixture() -> dict:
    runs = []
    for arm in ("TAF", "ELU-P"):
        runs.append({"arm": arm, "config_index": 0, "seed": None, "config": {"theta_a": 0.6}, "heads_arm": None})
    for arm in ("VSMT-lean", "AssocOnly"):
        for seed in arms.SEEDS:
            runs.append({"arm": arm, "config_index": 1, "seed": seed, "config": {"tau_r": 0.5}, "heads_arm": s4.heads_arm(arm)})
    return {"receipt_sha256": "r" * 64, "freeze_commit": "f" * 40, "fronts": {"instance": {"test_runs": runs, "probe_episodes": []}},
            "frozen_bytes": {"heads": {}, "elu_p_registered": {}}, "statistics": {"bootstrap_seed": 20261002, "bootstrap_iterations": 50}}


class GraphAndInputsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_root = self.root / "run"
        self.run_root.mkdir()
        self.s3_03 = self.root / "s3-03"
        (self.s3_03 / "instance" / "training" / "round1" / "VSMT-lean").mkdir(parents=True)
        drv.write_json(self.s3_03 / "inputs.json", {"fronts": ["instance"], "reid": {"instance": {"file": str(self.root / "reid.json")}},
                                                    "roots": {"raw": {}, "geometry": {}, "cache": {"instance": {}}}, "episodes": {}})
        self.inputs = {"fronts": ["instance"], "s3_03_run_root": str(self.s3_03), "receipt_sha256": "r" * 64,
                       "receipt": {"path": str(self.root / "receipt.json")},
                       "roots": {"raw": {"validation": str(self.root / "episodes")}, "geometry": {"validation": str(self.root / "geometry")},
                                 "cache": {"instance": {"validation": str(self.root / "cache" / "instance")}}},
                       "reid": {"instance": {"file": str(self.root / "reid.json")}},
                       "episodes": {"instance": {"validation": [{"episode_id": e, "frames": 100 + i} for i, e in enumerate(EPISODES)]}},
                       "cache_data_failures": {"instance": []}, "reader_check_failed": []}

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_jobs_cover_every_run_and_episode_without_a_manifest_split(self) -> None:
        receipt = receipt_fixture()
        heads_paths = {}
        for seed in arms.SEEDS:
            for arm in ("VSMT-lean", "AssocOnly"):
                path = self.s3_03 / "instance" / "training" / "round1" / arm / f"s{seed}" / ("weights_grouped.json" if arm == "VSMT-lean" else "weights.json")
                heads_paths[str(path)] = "h"
        receipt["frozen_bytes"]["heads"] = heads_paths
        with mock.patch.object(drv.s303, "s3_descriptor", return_value="reid_projection:vitb14"):
            jobs = drv.build_jobs(self.run_root, self.inputs, receipt)
            self.assertEqual(len(jobs), 12 * len(EPISODES))
            argv = jobs[0].build()
        self.assertNotIn("--manifest-split", argv)
        self.assertNotIn("--test-receipt", argv)
        self.assertIn("--metrics-only", argv)
        self.assertEqual(argv[argv.index("--episode-root") + 1], str(Path(self.inputs["roots"]["raw"]["validation"]) / EPISODES[0]))
        self.assertEqual((jobs[0].kind, jobs[0].exit_status, jobs[0].retries), ("audit", {2: "gate_failed"}, 1))
        learned = [job for job in jobs if job.job_id.startswith("instance/external/VSMT-lean/s7/")]
        self.assertEqual(len(learned), len(EPISODES))
        self.assertTrue(learned[0].remote_push and learned[0].remote_push[0].endswith("weights_grouped.json"))
        receipt["frozen_bytes"]["heads"] = {}
        with self.assertRaisesRegex(drv.DriverError, "heads_not_frozen_by_the_receipt"), \
                mock.patch.object(drv.s303, "s3_descriptor", return_value="reid_projection:vitb14"):
            drv.build_jobs(self.run_root, self.inputs, receipt)

    def test_inputs_step_keeps_the_pool_inputs_beside_its_record(self) -> None:
        """The pool input inputs.json (roots, episodes) must survive the step record (589db97 overwrote it on B1)."""

        receipt = receipt_fixture()
        receipt["fronts"]["sam2"] = dict(receipt["fronts"]["instance"])  # both front ends frozen; only instance runs (amendment 3)
        receipt_path = self.root / "receipt.json"
        drv.write_json(receipt_path, receipt)
        drv.write_json(self.run_root / drv.HANDOVER_FILE, {
            "receipt_sha256": receipt["receipt_sha256"],
            "roots": {"episodes": str(self.root / "episodes"), "geometry": str(self.root / "geometry"),
                      "cache_instance": str(self.root / "cache" / "instance"), "cache_sam2": str(self.root / "cache" / "sam2")},
            "episodes": {"instance": [{"episode_id": e, "frames": 5} for e in EPISODES], "sam2": []},
            "cache_data_failures": {"instance": [], "sam2": [{"episode_id": "x", "reason": "proposal_overflow"}]}})
        drv.write_json(drv.step_path(self.run_root, "receive"), {"pass": True, "code_commit": "c" * 40})
        with mock.patch.object(drv, "git", return_value="c" * 40):
            code = drv.main(["inputs", "--run-root", str(self.run_root), "--receipt", str(receipt_path), "--s3-03-run-root", str(self.s3_03),
                             "--fronts", "instance", "--fronts-rule", "ruling 111 amendment 3"])
        self.assertEqual(code, 0)
        pool_inputs = drv.load_json(self.run_root / "inputs.json")
        self.assertIn("roots", pool_inputs)  # what s3_03_jobs / remote_hosts read
        self.assertEqual(pool_inputs["fronts"], ["instance"])
        self.assertEqual(pool_inputs["roots"]["raw"]["validation"], str(self.root / "episodes"))
        self.assertEqual(pool_inputs["fronts_not_run"]["sam2"]["cache_data_failures"], 1)
        record = drv.load_json(drv.step_path(self.run_root, "inputs"))
        self.assertTrue(record["pass"])
        self.assertNotEqual(drv.step_path(self.run_root, "inputs"), self.run_root / "inputs.json")
        with mock.patch.object(drv, "git", return_value="c" * 40):
            self.assertTrue(drv.passed(self.run_root, "inputs"))

    def test_usable_episodes_drop_the_reader_check_failures(self) -> None:
        handoff = {"episodes": {"instance": [{"episode_id": e, "frames": 7} for e in EPISODES], "sam2": []}}
        out = drv.usable_episodes(handoff, [EPISODES[2]])
        self.assertEqual([row["episode_id"] for row in out["instance"]], [e for e in EPISODES if e != EPISODES[2]])

    def test_statistics_from_merged_files(self) -> None:
        receipt = receipt_fixture()
        rng = random.Random(5)
        for run in receipt["fronts"]["instance"]["test_runs"]:
            rows = []
            for index, episode in enumerate(EPISODES):
                node = 0.4 + 0.02 * index + rng.uniform(-0.01, 0.01) + (0.1 if run["arm"] == "VSMT-lean" else 0.0)
                rows.append({"episode_id": episode, "report": _report(node, run["arm"]),
                             "decomposition_totals": {"recall_miss": 1, "teacher_error": 0, "amortization_error": 2}})
            path = drv.merged_path(self.run_root, "instance", run)
            path.parent.mkdir(parents=True, exist_ok=True)
            drv.write_json(path, {"per_episode": rows})
        result = drv.statistics_from_merged(self.run_root, self.inputs, receipt)
        self.assertEqual(result["header"], s7.HEADER)
        front = result["fronts"]["instance"]
        self.assertEqual((front["scenes"], front["episodes"]), (3, 6))
        node = front["comparisons"]["node_prf1"]["AssocOnly"]
        self.assertTrue(node["evaluable"])
        self.assertAlmostEqual(node["mean_advantage"], 0.1, delta=0.03)
        self.assertNotIn("passed", json.dumps(result))
        self.assertEqual(front["decomposition_totals"]["TAF"]["amortization_error"], 2 * len(EPISODES))


def _report(node: float, arm: str) -> dict:
    from vsmt import lean_teacher as lt

    def block(f1):
        return {"node_precision": f1, "node_recall": f1, "node_f1": f1, "matched": 1, "predicted": 1, "truth": 1}

    retract = {"false_retract_rate": None if arm in ("TAF", "AssocOnly") else 0.2, "false_retracts": 0 if arm in ("TAF", "AssocOnly") else 1,
               "judged_retracts": 0 if arm in ("TAF", "AssocOnly") else 5, "ambiguous_retracts": 0}
    return lt.assert_report_keys({
        "node_prf1": block(node), "node_prf1_iou": block(node * 0.8),
        "missing_residual_rate": {"missing_residual_rate": 0.25, "residual": 1, "judged": 4, "not_yet_observable": 0},
        "false_retract_rate": dict(retract), "false_retract_rate_in_scope": dict(retract),
        **lt.identity_continuity_blocks(kept=2 if arm == "VSMT-lean" else 1, judged=3, no_prior_carrier=1),
        "retrieval_success": lt.retrieval_success_block(successes=1, events=2, no_query=0, empty_candidates=0),
        "recovery_latency_frames": {"recovery_latency_frames": 2.0, "recovered": 1, "unrecovered": [], "never_observable": [], "per_object": {"a": 2}},
        "contamination_auc": {"contamination_auc": 0.1, "frames": 50},
        "size_and_cost": {"active_entity_count": 5.0, "lifecycle_version_count": 2.0, "runtime_per_frame_s": 0.1, "peak_memory_bytes": 10},
    })


class AmendmentFourTests(unittest.TestCase):
    """S3-07 amendment 4 (AM-3): the hand-over with the amended SAM 2.1 cache, then receive and inputs --fronts sam2."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_root = self.root / "am4-run"
        self.run_root.mkdir()
        self.episodes, self.geometry = self.root / "episodes", self.root / "geometry"
        for episode in EPISODES:
            drv.write_json(self.episodes / episode / "receipt.json", {"status": "succeeded", "code_commit": "e" * 40})
        drv.write_json(self.geometry / "table.json", {"g": 1})
        # the amended cache: five episodes succeed (four with a dropped fragment), one fails for another frozen reason
        self.cache = self.root / "am4-cache" / "sam2"
        drops = {"fragments": 0, "frames": 0, "frames_left_without_fragments": 0, "first_frame": None}
        for i, episode in enumerate(EPISODES):
            row = {"status": "succeeded", "frames": 10 + i, "episode_seal_sha256": f"{i}" * 64,
                   "unsupported_fragments_dropped": {**drops, "fragments": i, "frames": min(i, 1), "first_frame": 3 if i else None}}
            if i == 5:
                row = {"status": "failed", "reason": "proposal_overflow", "detail": "65 masks"}
            drv.write_json(self.cache / episode / "receipt.json", row)
        drv.write_json(self.cache / "s1_03_receipt.json", {"complete": True, "mask_source": "sam2", "code_commit": drv.AM4_CACHE_COMMIT,
                                                           "unsupported_fragments_dropped": {"fragments": 10, "frames": 4}})
        drv.write_json(self.cache / "plan.json", {"drop_unsupported_fragments": True})
        self.receipt = receipt_fixture()
        self.receipt["fronts"]["sam2"] = dict(self.receipt["fronts"]["instance"])
        self.receipt_path = self.root / "receipt.json"
        drv.write_json(self.receipt_path, self.receipt)
        self.original_path = self.root / "s3-07-run" / drv.HANDOVER_FILE
        drv.write_json(self.original_path, {
            "stage": drv.STAGE, "step": "handoff", "code_commit": "a" * 40, "receipt_sha256": self.receipt["receipt_sha256"],
            "roots": {"episodes": str(self.episodes), "geometry": str(self.geometry), "cache_instance": str(self.root / "old" / "instance"),
                      "cache_sam2": str(self.root / "old" / "sam2")},
            "digests": {"episodes": drv.lean_test_seal.tree_digest(self.episodes), "geometry": drv.lean_test_seal.tree_digest(self.geometry),
                        "cache_instance": {"files": 1, "bytes": 1, "sha256": "i" * 64}, "cache_sam2": {"files": 1, "bytes": 1, "sha256": "s" * 64}},
            "episodes": {"instance": [{"episode_id": e, "frames": 5} for e in EPISODES], "sam2": [{"episode_id": EPISODES[0], "frames": 5}]},
            "cache_data_failures": {"instance": [], "sam2": [{"episode_id": e, "reason": "fragment_depth_support_insufficient"} for e in EPISODES[1:]]},
            "e2": [{"front": "sam2", "episode_id": "procthor10k-0.1.2-train-03642", "identical": True}],
            "split_key": drv.SPLIT_KEY, "split_meaning": drv.SPLIT_MEANING})
        self.s3_03 = self.root / "s3-03"
        drv.write_json(self.s3_03 / "inputs.json", {"fronts": ["instance", "sam2"], "reid": {f: {"file": str(self.root / f"reid-{f}.json")} for f in ("instance", "sam2")},
                                                    "roots": {"raw": {}, "geometry": {}, "cache": {}}, "episodes": {}})
        drv.write_json(drv.step_path(self.run_root, "check"), {"pass": True, "code_commit": "c" * 40})

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def main(self, *argv: str) -> int:
        common = ["--run-root", str(self.run_root), "--receipt", str(self.receipt_path), "--s3-03-run-root", str(self.s3_03)]
        with mock.patch.object(drv, "git", return_value="c" * 40):
            return drv.main([argv[0], *common, *argv[1:]])

    def amend(self) -> int:
        return self.main("amend-handover", "--from-handover", str(self.original_path), "--cache-root", str(self.cache))

    def test_the_amended_handover_replaces_only_the_sam2_column_and_feeds_receive_and_inputs(self) -> None:
        self.assertEqual(self.amend(), 0)
        handover = drv.load_json(self.run_root / drv.HANDOVER_FILE)
        original = drv.load_json(self.original_path)
        self.assertEqual(set(handover["roots"]), {"episodes", "geometry", "cache_sam2"})
        self.assertEqual(handover["roots"]["cache_sam2"], str(self.cache))
        self.assertEqual(handover["digests"]["cache_sam2"], drv.lean_test_seal.tree_digest(self.cache))
        self.assertEqual([row["episode_id"] for row in handover["episodes"]["sam2"]], EPISODES[:5])
        self.assertEqual(handover["cache_data_failures"]["sam2"], [{"episode_id": EPISODES[5], "reason": "proposal_overflow", "detail": "65 masks"}])
        for key in ("receipt_sha256", "e2", "split_key"):
            self.assertEqual(handover[key], original[key])
        self.assertEqual(handover["episodes"]["instance"], original["episodes"]["instance"])
        amendment = handover["amendment"]
        self.assertEqual(amendment["original_handover_sha256"], s4.file_sha256(self.original_path))
        self.assertEqual((amendment["original_usable"], amendment["original_cache_data_failures"]), (1, 5))
        self.assertEqual(amendment["per_episode_dropped"][EPISODES[3]]["fragments"], 3)
        self.assertEqual(amendment["cache_code_commit"], drv.AM4_CACHE_COMMIT)
        self.assertEqual(self.main("receive"), 0)
        self.assertEqual(self.main("inputs", "--fronts", "sam2", "--fronts-rule", "S3-07 amendment 4"), 0)
        inputs = drv.load_json(self.run_root / "inputs.json")
        self.assertEqual(inputs["fronts"], ["sam2"])
        self.assertEqual(inputs["roots"]["cache"], {"sam2": {drv.SPLIT_KEY: str(self.cache)}})
        self.assertEqual(inputs["counts"]["sam2"], {"usable": 5, "cache_data_failures": 1})
        self.assertEqual(inputs["fronts_not_run"]["instance"]["rule"], "S3-07 amendment 4")

    def test_a_cache_from_another_commit_or_without_the_rule_fails_the_step(self) -> None:
        stage = drv.load_json(self.cache / "s1_03_receipt.json")
        drv.write_json(self.cache / "s1_03_receipt.json", {**stage, "code_commit": "d" * 40})
        drv.write_json(self.cache / "plan.json", {})
        self.assertEqual(self.amend(), 3)
        problems = drv.load_json(drv.step_path(self.run_root, "amend-handover"))["problems"]
        self.assertIn("amended_cache_not_from_the_reviewed_commit:" + "d" * 40, problems)
        self.assertIn("cache_not_built_with_the_drop_rule", problems)

    def test_the_original_handover_is_never_overwritten_and_needs_a_passed_check(self) -> None:
        code = self.main("amend-handover", "--from-handover", str(self.run_root / drv.HANDOVER_FILE), "--cache-root", str(self.cache))
        self.assertEqual(code, 2)
        (drv.step_path(self.run_root, "check")).unlink()
        self.assertEqual(self.amend(), 2)


if __name__ == "__main__":
    unittest.main()
