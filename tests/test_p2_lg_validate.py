"""L-G validation read: step 0 (the observe jobs), the job specs of ``p2_gr.py --set validation``, the memory seeds,
the boundary, and the checks and readings of ``p2_lg_validate`` (docs/reviews/2026-12-21_p2_sam2_lg_validation.md)."""

from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "ops" / "p2", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import p2_02f_job  # noqa: E402
import p2_03b  # noqa: E402
import p2_common as common  # noqa: E402
import p2_gr  # noqa: E402
import p2_lg  # noqa: E402
from identity_revision import p2_gr_report as gr_report  # noqa: E402
from identity_revision import p2_lg_validate as validate  # noqa: E402
from test_p2_gr_report import job  # noqa: E402
from test_p2_lg_confirm import rows as confirm_rows  # noqa: E402

TRIAL = "procthor10k-0.1.2-train-00269"


def args_for(seed: int = 7, **more) -> argparse.Namespace:
    values = dict(p2_03b_out="/runs/p2-03b", out="/runs/val", frozen_root="/frozen", episode=None, set="validation",
                  level="private", head=None, min_free_gib=30.0, data_root="/data", p2_02_out="/runs/p2-02-out",
                  memory_seed=seed, allow_dirty=True, workers=1)
    values.update(more)
    return argparse.Namespace(**values)


def ctx_for(at: argparse.Namespace) -> dict:
    return {"protocol": p2_03b.load_protocol(), "p02": p2_03b.replay.load_protocol(), "args": at, "commit": "c" * 40}


class Houses(unittest.TestCase):
    def test_the_43_validation_houses_are_kept_out_of_every_development_read(self):
        episodes = p2_gr.validation_episodes()
        self.assertEqual((len(episodes), sum(episodes.values())), (validate.HOUSES, 45826))
        self.assertEqual(max(episodes, key=episodes.get), TRIAL)
        lists = p2_lg.house_lists()
        used = set(lists["p2_dev"]) | set(lists["p2_dev2"]) | set(lists["train"]) | set(lists["select"])
        self.assertFalse(set(episodes) & used)


class StepZero(unittest.TestCase):
    def test_seed_7_observe_jobs_name_the_p2_02_frozen_job_and_the_validation_manifest(self):
        at = args_for()
        jobs = p2_gr.observe_jobs(ctx_for(at), at)
        self.assertEqual(len(jobs), validate.HOUSES)
        first = next(j for j in jobs if j["episode_id"] == TRIAL)
        self.assertEqual(first["job_id"], f"p2_lgval_observe/sam2/validation/{TRIAL}/s7/observe")
        self.assertEqual((first["arm"], first["types"], first["reading"], first["side_file"]), ("observe", [], False, None))
        self.assertEqual(first["s1_mode"], p2_03b.s1_mode_of(ctx_for(at), "sam2"))
        self.assertEqual(Path(first["reference_job"]).parts[-7:],
                         ("jobs", "validation", "sam2", TRIAL, "s7", "frozen", "p2_job.json"))
        self.assertEqual(p2_02f_job.audit_flag(first["audit_argv"], "--manifest-split"), "validation")
        self.assertEqual(Path(first["out"]), p2_gr.observe_dir(Path(at.out), TRIAL, 7))

    def test_seed_7_needs_the_p2_02_root_and_other_seeds_run_without_a_reference(self):
        at = args_for(p2_02_out=None, episode=[TRIAL])
        with self.assertRaises(common.EntryRefusal):
            p2_gr.observe_jobs(ctx_for(at), at)
        at = args_for(seed=19, episode=[TRIAL])
        (one,) = p2_gr.observe_jobs(ctx_for(at), at)
        self.assertIsNone(one["reference_job"])
        self.assertEqual(Path(one["heads"]).parts[-2], "s19")

    def test_observe_is_refused_off_the_validation_set_and_at_an_unknown_seed(self):
        at = args_for(set="p2_dev2")
        with self.assertRaises(common.EntryRefusal):
            p2_gr.observe_jobs(ctx_for(at), at)
        at = args_for(seed=23)
        with self.assertRaises(common.EntryRefusal):
            p2_gr.observe_jobs(ctx_for(at), at)


class Jobs(unittest.TestCase):
    def test_base_jobs_read_the_observe_jobs_of_step_0(self):
        base = p2_gr.base_jobs(args_for(), "c" * 40)
        self.assertEqual(len(base), validate.HOUSES)
        first = base[0]
        self.assertEqual(p2_02f_job.observe_of(first), {"phase": "p2_lgval_observe", "arm": "observe",
                                                        "split": "validation", "manifest_split": "validation"})
        self.assertEqual(Path(first["released"]["frozen"]), p2_gr.observe_dir(Path("/runs/val"), first["episode_id"], 7))
        self.assertTrue(p2_02f_job.reads_validation(first))

    def test_caches_are_built_from_seed_7_and_runs_follow_the_memory_seed(self):
        at = args_for(seed=31)
        cache = p2_gr.jobs_of(at, "c" * 40, "cache", "L-G")[0]
        self.assertEqual((cache["seed"], Path(cache["released"]["frozen"]).parts[-2]), (7, "s7"))
        self.assertEqual(Path(cache["cache"]).parts[-3:], ("cache", "L-G", cache["episode_id"]))
        base = p2_gr.base_jobs(at, "c" * 40)
        self.assertEqual(Path(base[0]["released"]["frozen"]).parts[-2], "s31")
        trace = p2_gr.jobs_of(args_for(), "c" * 40, "trace", "L-G")[0]
        self.assertEqual(p2_02f_job.observe_of(trace), {"phase": "p2_gr", "arm": "observe", "split": "validation",
                                                        "manifest_split": "validation"})

    def test_another_memory_seed_is_for_the_validation_set_only(self):
        with self.assertRaises(common.EntryRefusal):
            p2_gr.base_jobs(args_for(seed=19, set="p2_dev2"), "c" * 40)
        self.assertEqual(len(p2_gr.base_jobs(args_for(seed=7, set="p2_dev2", memory_seed=None), "c" * 40)), 59)


class Boundary(unittest.TestCase):
    def test_validation_paths_pass_only_for_the_validation_read(self):
        path = ["/root/autodl-tmp/p2-02-out/jobs/validation/sam2/x/s7/frozen"]
        with self.assertRaises(common.EntryRefusal):
            p2_02f_job.dev_boundary(common, path)
        p2_02f_job.dev_boundary(common, path, validation=True)
        with self.assertRaises(common.EntryRefusal):
            p2_02f_job.dev_boundary(common, ["/data/test/x"], validation=True)
        self.assertFalse(p2_02f_job.reads_validation({"set": "p2_dev2"}))


HOUSES = sorted(p2_gr.validation_episodes())


def frozen_rows(idf1: float = validate.P2_02_FROZEN_MEANS["idf1"],
                node: float = validate.P2_02_FROZEN_MEANS["node_f1"]) -> list[dict]:
    return [gr_report.job_row(job(house, idf1=idf1, node_f1=node), arm="frozen") for house in HOUSES]


class Control(unittest.TestCase):
    def test_passes_when_every_observe_job_is_identical_and_the_means_are_the_p2_02_means(self):
        found = validate.control_check({house: True for house in HOUSES}, frozen_rows())
        self.assertTrue(found["passed"])
        self.assertEqual((found["observe_jobs"], found["identical"]), (43, 43))
        self.assertTrue(found["means"]["idf1"]["equal"])

    def test_fails_on_one_differing_job_a_missing_job_or_a_shifted_mean(self):
        flags = {house: True for house in HOUSES}
        self.assertFalse(validate.control_check({**flags, HOUSES[0]: False}, frozen_rows())["passed"])
        self.assertFalse(validate.control_check({**flags, HOUSES[0]: None}, frozen_rows())["passed"])
        self.assertFalse(validate.control_check(dict(list(flags.items())[:42]), frozen_rows())["passed"])
        self.assertFalse(validate.control_check(flags, frozen_rows(idf1=0.7245))["passed"])
        self.assertFalse(validate.control_check(flags, frozen_rows()[:42])["passed"])

    def test_the_reference_means_are_those_of_the_p2_02_export(self):
        bounds = common.load_json(ROOT / validate.P2_02_SOURCE)["bounds"]["validation/sam2"]["metrics"]
        self.assertEqual({m: bounds[m]["frozen_mean"] for m in validate.P2_02_FROZEN_MEANS}, validate.P2_02_FROZEN_MEANS)
        self.assertEqual({m: bounds[m]["houses"] for m in validate.P2_02_FROZEN_MEANS}, {"idf1": 43, "node_f1": 43})


def summaries(n: int = 43) -> dict:
    learned = {"checks_passed": True, "counts": {"joins": 100, "joins_failed": 0},
               "head": {"sha256": validate.confirm.HEAD_SHA256, "group_min_probability": 0.5}}
    plain = {"checks_passed": True, "counts": {"joins": 100, "joins_failed": 0}}
    return {"R-G": [plain] * n, "O-G": [plain] * n, "L-G": [learned] * n}


class Checks(unittest.TestCase):
    def test_all_checks_pass_on_a_complete_read(self):
        found = validate.mechanism_checks(
            houses_read=HOUSES, houses_registered=HOUSES, houses_kept_out=["procthor10k-0.1.2-train-99999"],
            identical={h: True for h in HOUSES}, rows=frozen_rows(), frozen_traces_done=43, cache_summaries=summaries(),
            runs_done={arm: 43 for arm in validate.ARMS})
        self.assertTrue(found["passed"], found)
        self.assertEqual(found["checks"]["runs_complete"]["houses"], 43)

    def test_a_development_house_or_a_short_arm_fails(self):
        found = validate.mechanism_checks(
            houses_read=HOUSES, houses_registered=HOUSES, houses_kept_out=[HOUSES[0]],
            identical={h: True for h in HOUSES}, rows=frozen_rows(), frozen_traces_done=43, cache_summaries=summaries(),
            runs_done={**{arm: 43 for arm in validate.ARMS}, "L-G": 42})
        self.assertFalse(found["passed"])
        self.assertEqual(sorted(n for n, c in found["checks"].items() if not c["passed"]), ["houses", "runs_complete"])


class Readings(unittest.TestCase):
    def test_validated_is_the_confirmation_gate(self):
        found = validate.evaluate(confirm_rows(houses=HOUSES))
        self.assertTrue(found["gate"]["validated"])
        self.assertEqual(found["gate"]["validated"], found["gate"]["confirmed"])
        self.assertEqual(found["gate"]["conditions"]["idf1_above_rule"]["houses"], 43)
        self.assertFalse(validate.evaluate(confirm_rows(lg=0.06, rg=0.06, houses=HOUSES))["gate"]["validated"])

    def test_memory_seeds_stable_or_dependent(self):
        def at(seed: int, **kw) -> list[dict]:
            return [{**row, "seed": seed} for row in confirm_rows(houses=HOUSES, **kw)]

        stable = validate.memory_seed_reading({s: at(s) for s in validate.MEMORY_SEEDS})
        self.assertEqual((stable["reading"], stable["gate_holds"]), ("stable over memory seeds", list(validate.MEMORY_SEEDS)))
        mixed = validate.memory_seed_reading({**{s: at(s) for s in validate.MEMORY_SEEDS}, 43: at(43, lg=0.06)})
        self.assertEqual((mixed["reading"], 43 in mixed["gate_holds"]), ("memory-seed-dependent", False))
        with self.assertRaises(validate.P2LgValidateError):
            validate.memory_seed_reading({s: at(s) for s in validate.MEMORY_SEEDS[:4]})
        with self.assertRaises(validate.P2LgValidateError):
            validate.memory_seed_reading({**{s: at(s) for s in validate.MEMORY_SEEDS}, 19: at(7)})


class OneRead(unittest.TestCase):
    def test_an_existing_export_is_refused_before_anything_is_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            export = Path(tmp) / "p2_lg_validation_sam2_x.json"
            export.write_text("{}", encoding="utf-8")
            code = p2_lg.main(["report-validate", "--p2-03b-out", tmp, "--gr-out", tmp, "--export", str(export)])
            self.assertEqual(code, 2)
            self.assertEqual(export.read_text(encoding="utf-8"), "{}")

    def test_nothing_is_written_while_a_job_of_the_read_has_not_ended(self):
        with tempfile.TemporaryDirectory() as tmp:
            export = Path(tmp) / "out" / "p2_lg_validation_sam2_x.json"
            code = p2_lg.main(["report-validate", "--p2-03b-out", tmp, "--gr-out", tmp, "--export", str(export)])
            self.assertEqual(code, 2)
            self.assertFalse(export.exists())
            at = argparse.Namespace(p2_03b_out=tmp, gr_out=tmp, memory_seeds=True)
            pending = p2_lg.validation_pending(at, "c" * 40, validate.ARMS)
            self.assertEqual(pending["observe/s7"], 43)
            self.assertEqual(pending["run/L-G/s59"], 43)
            self.assertEqual(pending["trace_base/frozen"], 43)
            self.assertNotIn("cache/frozen", pending)


if __name__ == "__main__":
    unittest.main()
