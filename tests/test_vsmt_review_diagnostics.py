"""D-224-REV review diagnostics: registered values, job lists, read boundary, job plumbing and both readings.

CPU only.  The job plumbing runs a stand-in node audit script, never the frozen one; the readings run on synthetic
attribution records and synthetic per-frame rows.
"""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "vsmt"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import review_diagnostics as rd  # noqa: E402

EPISODE = "procthor10k-0.1.2-train-03949"


def roots(base: Path) -> dict[str, Path]:
    return {"data_root": base / "data", "t2_dest": base / "t2", "frozen_root": base / "frozen", "out": base / "out"}


class RegisteredValuesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = rd.load_config()

    def test_configurations_are_the_s3_04_test_runs(self) -> None:
        self.assertEqual(rd.check_selection(self.config), [])

    def test_every_registered_head_file_has_a_frozen_digest(self) -> None:
        frozen = rd.load_json(rd.FREEZE_RECEIPT)["frozen_bytes"]["heads"]
        for front in rd.FRONTS:
            for arm, spec in self.config["paths"]["arms"].items():
                for seed in self.config["seeds"]:
                    relative = rd.heads_relative(self.config, front, arm, seed)
                    if spec["seeded"]:
                        self.assertIn(f"{rd.SERVER_ROOT}/{relative}", frozen)
                    else:
                        self.assertIsNone(relative)

    def test_trial_episode_is_the_median_validation_episode(self) -> None:
        for front in rd.FRONTS:
            rows = sorted(rd.episodes(self.config, front).items(), key=lambda kv: (kv[1], kv[0]))
            self.assertEqual(len(rows), 43)
            self.assertEqual(rows[len(rows) // 2][0], self.config["paths"]["trial"]["episode"])


class JobListTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = rd.load_config()
        self.base = Path(tempfile.mkdtemp())
        r = roots(self.base)
        self.paths = rd.paths_jobs(self.config, data_root=r["data_root"], t2_dest=r["t2_dest"],
                                   frozen_root=r["frozen_root"], out=r["out"], python="py")
        self.runtime = rd.runtime_jobs(self.config, data_root=r["data_root"], t2_dest=r["t2_dest"], out=r["out"], python="py")

    def test_counts(self) -> None:
        self.assertEqual(len(self.paths), 2 * 43 * (5 + 5 + 1))
        self.assertEqual(len(self.runtime), 2 * 43)
        self.assertEqual(len({j["job_id"] for j in self.paths}), len(self.paths))

    def test_full_mode_and_references(self) -> None:
        for job in self.paths:
            self.assertNotIn("--metrics-only", job["audit_argv"])
            self.assertEqual(job["audit_argv"][0], "run")
        job = next(j for j in self.paths if j["front_end"] == "sam2" and j["arm"] == "VSMT-lean" and j["seed"] == 7
                   and j["episode_id"] == EPISODE)
        self.assertTrue(job["reference"].replace("\\", "/").endswith(
            f"t2/vsmt_private/s3-03-run/sam2/audit/VSMT-lean-c02-s7/{EPISODE}/VSMT-lean/node_audit.json"))
        self.assertEqual(json.loads(job["audit_argv"][job["audit_argv"].index("--configs") + 1])[0]["config"], {"tau_r": 0.25})
        self.assertTrue(job["heads"].replace("\\", "/").endswith("round1/VSMT-lean/s7/weights_grouped.json"))
        assoc = next(j for j in self.paths if j["arm"] == "AssocOnly" and j["seed"] == 19)
        self.assertTrue(assoc["heads"].replace("\\", "/").endswith("round1/AssocOnly/s19/weights.json"))
        hand = [j for j in self.paths if j["arm"] == "HandCost"]
        self.assertTrue(all(j["seed"] is None and j["heads"] is None and "--heads" not in j["audit_argv"] for j in hand))
        self.assertTrue(hand[0]["reference"].replace("\\", "/").split("/audit/")[1].startswith("HandCost-c"))
        self.assertFalse(any("-s" in j["reference"].replace("\\", "/").split("/audit/")[1].split("/")[0] for j in hand))

    def test_runtime_jobs_use_seed_7_rb_eri(self) -> None:
        self.assertTrue(all(j["arm"] == "VSMT-lean" and j["seed"] == 7 for j in self.runtime))
        instance = next(j for j in self.runtime if j["front_end"] == "instance")
        self.assertEqual(instance["config"], {"tau_r": 0.8})
        self.assertIn("VSMT-lean-c08-s7", instance["reference"])

    def test_order_starts_with_the_largest_episode(self) -> None:
        first = rd.ordered(self.paths)[0]
        self.assertEqual(first["episode_id"], "procthor10k-0.1.2-train-00269")


class BoundaryTests(unittest.TestCase):
    def test_test_paths_are_refused(self) -> None:
        config = rd.load_config()
        for bad in ("/root/autodl-tmp/vsmt_caches/x/test/ep", "/root/autodl-tmp/vsmt_private/s3-05-run/instance"):
            with self.assertRaises(rd.EntryRefusal):
                rd.refuse_paths([bad], config, reader="unit")
        rd.refuse_paths(["/root/autodl-tmp/vsmt_caches/s3-02-sam2-3f6ef1d/validation/ep"], config, reader="unit")


STAND_IN_AUDIT = textwrap.dedent("""
    import json, sys
    from pathlib import Path
    args = sys.argv[1:]
    if args[0] == "run":
        entry = json.loads(args[args.index("--configs") + 1])[0]
        episode, arm = args[args.index("--episode-id") + 1], args[args.index("--arm") + 1]
        out = Path(entry["output_root"]) / episode / arm / "node_audit.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        records = [{"judged": True, "category": "kept", "chosen_carrier_state": "retracted"},
                   {"judged": True, "category": "chose_birth", "best_carrier_state": "retracted",
                    "teacher_target_kind": "carrier", "original_carrier_global_rank": 2},
                   {"judged": False, "category": "no_prior_carrier", "no_prior_reason": "never_fragmented_before_move"}]
        out.write_text(json.dumps({"trajectory_sha256": "t", "audit": {"identity_attribution": {"records": records}}}))
    else:
        full, ref, out = args[args.index("--full") + 1], args[args.index("--metrics-only") + 1], args[args.index("--out") + 1]
        same = json.loads(Path(ref).read_text())["same"]
        Path(out).write_text(json.dumps({"identical": same}))
        sys.exit(0 if same else 3)
""")


class PlumbingTests(unittest.TestCase):
    def make_job(self, base: Path, *, same: bool) -> dict:
        script = base / "frozen" / "audit.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(STAND_IN_AUDIT, encoding="utf-8")
        reference = base / "ref.json"
        reference.write_text(json.dumps({"same": same}), encoding="utf-8")
        out = base / "out" / "job"
        entries = [{"config": {}, "output_root": str(out / "audit")}]
        return {"job_id": "paths/sam2/VSMT-lean-c02-s7/ep", "part": "A", "front_end": "sam2", "arm": "VSMT-lean",
                "seed": 7, "episode_id": "ep", "frames": 10, "out": str(out), "python": sys.executable,
                "frozen_root": str(base / "frozen"), "node_audit": str(script),
                "audit_argv": ["run", "--episode-id", "ep", "--arm", "VSMT-lean", "--configs", json.dumps(entries)],
                "audit_file": str(out / "audit" / "ep" / "VSMT-lean" / "node_audit.json"), "reference": str(reference)}

    def test_job_runs_audit_then_compare_and_extracts(self) -> None:
        config = rd.load_config()
        base = Path(tempfile.mkdtemp())
        job = self.make_job(base, same=True)
        receipt = rd.run_paths_job(job, config)
        self.assertEqual(receipt["status"], "succeeded")
        self.assertTrue(receipt["c1_identical"])
        extract = rd.load_json(Path(job["out"]) / rd.PATHS_FILE)
        self.assertEqual((extract["judged"], extract["kept"]), (2, 1))
        self.assertEqual(rd.job_state(Path(job["out"])), "succeeded")

    def test_a_c1_difference_is_recorded_not_hidden(self) -> None:
        config = rd.load_config()
        job = self.make_job(Path(tempfile.mkdtemp()), same=False)
        receipt = rd.run_paths_job(job, config)
        self.assertEqual(receipt["status"], "succeeded")
        self.assertFalse(receipt["c1_identical"])

    def test_resume_states(self) -> None:
        base = Path(tempfile.mkdtemp())
        out = base / "job"
        self.assertEqual(rd.job_state(out), "new")
        out.mkdir()
        (out / "audit.log").write_text("x")
        self.assertEqual(rd.job_state(out), "interrupted")
        rd.write_json(out / rd.RECEIPT_FILE, {"status": "failed"})
        self.assertEqual(rd.job_state(out), "failed")
        (out / "paths.json").write_text("{}")
        rd.write_json(out / rd.RECEIPT_FILE, {"status": "succeeded", "outputs": {"paths.json": rd.file_sha256(out / "paths.json")}})
        self.assertEqual(rd.job_state(out), "succeeded")
        (out / "paths.json").write_text("{\"changed\": 1}")
        self.assertEqual(rd.job_state(out), "stale")
        moved = rd.set_aside(out, "stale")
        self.assertTrue(moved.name.endswith(".stale-1") and not out.exists())


class ReadingTests(unittest.TestCase):
    def test_paths_reading(self) -> None:
        config = rd.load_config()

        def record(category, **extra):
            return {"judged": category != "no_prior_carrier", "category": category, **extra}

        extracts = [
            {"front_end": "sam2", "arm": "VSMT-lean", "seed": 7, "episode_id": "a", "job_id": "j1",
             "records": [record("kept", chosen_carrier_state="retracted"),
                         record("chose_birth", best_carrier_state="retracted", teacher_target_kind="carrier",
                                original_carrier_global_rank=5),
                         record("no_prior_carrier", no_prior_reason="never_fragmented_before_move")]},
            {"front_end": "sam2", "arm": "VSMT-lean", "seed": 19, "episode_id": "a", "job_id": "j2",
             "records": [record("carrier_not_recalled", carrier_states=["retracted"], original_carrier_global_rank=40)]},
            {"front_end": "sam2", "arm": "HandCost", "seed": None, "episode_id": "a", "job_id": "j3",
             "records": [record("kept", chosen_carrier_state="dormant")]},
        ]
        reading = rd.paths_reading(extracts, config)["sam2"]
        rb = reading["VSMT-lean"]
        self.assertEqual(rb["judged"], 3)
        self.assertEqual(rb["counts"]["kept"], 1)
        self.assertEqual(rb["counts"]["carrier_not_recalled"], 1)
        self.assertAlmostEqual(rb["identity_continuity_pooled"], 1 / 3)
        self.assertEqual(rb["per_seed"]["7"]["judged"], 2)
        self.assertEqual(rb["unjudged"]["no_prior_carrier"], 1)
        self.assertEqual(rb["by_category"]["chose_birth"]["original_carrier_global_rank"]["4-10"], 1)
        self.assertEqual(rb["by_category"]["carrier_not_recalled"]["original_carrier_global_rank"]["11-50"], 1)
        self.assertEqual(rb["by_category"]["kept"]["chosen_carrier_state"], {"retracted": 1})
        self.assertEqual(reading["HandCost"]["per_seed"], {"none": {"judged": 1, "kept": 1, "carrier_gone": 0,
                                                                     "carrier_not_recalled": 0, "chose_birth": 0,
                                                                     "chose_other_entity": 0}})
        self.assertNotIn("AssocOnly", reading)

    def test_runtime_reading(self) -> None:
        config = rd.load_config()
        columns = ["frame", "cpu_ms", "wall_ms", "fragments", "active", "dormant", "retracted", "operations", "memory_bytes"]
        rows = [[i, 10.0 + i, 11.0 + i, 5, 10 + i, 0, i, 3, 1000 * (i + 1) if i % 2 == 0 or i == 59 else None]
                for i in range(60)]
        frames = {"sam2/a": {"columns": columns, "rows": rows}, "sam2/b": {"columns": columns, "rows": rows}}
        receipts = {"sam2/a": {"c3_identical": True, "peak_rss_mib": 500.0},
                    "sam2/b": {"c3_identical": False, "peak_rss_mib": 900.0}}
        reading = rd.runtime_reading(frames, receipts, config)["sam2"]
        self.assertEqual(reading["c3_differing"], ["sam2/b"])
        self.assertEqual(reading["frames"], 60)
        self.assertAlmostEqual(reading["cpu_ms_per_frame"]["median"], 39.5)
        self.assertAlmostEqual(reading["cpu_ms_on_kept_records"]["slope"], 0.5)
        self.assertEqual(reading["by_kept_records"][0]["frames"] + reading["by_kept_records"][1]["frames"]
                         + reading["by_kept_records"][2]["frames"], 60)
        self.assertEqual(reading["largest_final_memory"]["memory_bytes"], 60000)
        self.assertEqual(reading["peak_rss_mib_max"], 500.0)


if __name__ == "__main__":
    unittest.main()
