"""L-G entry points: house lists, pair job specs, the L-G cache spec of ``p2_gr.py`` and the L-G report."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "ops" / "p2", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import p2_lg  # noqa: E402
import p2_gr  # noqa: E402
from identity_revision import boundary  # noqa: E402
from identity_revision import p2_gr_report as gr_report  # noqa: E402
from identity_revision import p2_lg_report as report  # noqa: E402
from test_p2_gr_report import HOUSES, job  # noqa: E402


class Houses(unittest.TestCase):
    def test_lists_are_disjoint_and_leave_out_p2_dev_and_dev2(self):
        lists = p2_lg.house_lists()
        self.assertEqual((len(lists["train"]), len(lists["select"]), len(lists["excluded"])), (85, 47, 120))
        self.assertEqual(sum(lists["frames"][h] for h in lists["train"]), 88041)
        self.assertFalse(set(lists["train"]) & set(lists["select"]))
        self.assertFalse((set(lists["train"]) | set(lists["select"])) & set(lists["excluded"]))
        gr_dev = set(json.loads((ROOT / "results" / "p2_gr_sam2_40a5866.json").read_text(encoding="utf-8"))["per_house"])
        self.assertLessEqual(gr_dev, set(lists["excluded"]))

    def test_pair_jobs_name_the_train_split_and_the_exclusions(self):
        args = argparse.Namespace(out="/x/lg", episode=None, data_root="/root/autodl-tmp", frozen_root="/root/frozen")
        jobs = p2_lg.pair_jobs(args, "abc", ["select"])
        self.assertEqual(len(jobs), 47)
        first = jobs[0]
        self.assertEqual(first["stride"], 5)
        self.assertEqual(first["reading"], "lg_pairs")
        self.assertIn("vsmt_caches", Path(first["cache_dir"]).parts)
        self.assertIn("train", Path(first["cache_dir"]).parts)
        self.assertEqual(len(first["excluded"]), 120)
        for path in (first["cache_dir"], first["episode_root"], first["weights"]):
            boundary.refuse_forbidden_path(path)


class CacheSpec(unittest.TestCase):
    def test_the_l_g_cache_step_pins_the_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            head = Path(tmp) / "s7.json"
            head.write_text('{"schema_version": "p2-lg-head-v1"}', encoding="utf-8")
            pinned = p2_gr.lg_head(argparse.Namespace(head=str(head)))
            self.assertEqual(pinned["head"], str(head.resolve()))
            self.assertEqual(len(pinned["head_sha256"]), 64)
            with self.assertRaises(p2_gr.common.EntryRefusal):
                p2_gr.lg_head(argparse.Namespace(head=None))
        self.assertIn("L-G", p2_gr.ARMS)
        self.assertNotIn("L-G", p2_gr.REPORT_ARMS)


def rows(gain_lg: float, gain_rg: float, gain_og: float, node_lg: float = 0.02, node_rg: float = 0.01) -> list[dict]:
    out = []
    for n, house in enumerate(HOUSES):
        base = 0.40 + 0.01 * n
        for arm, gain, node in (("frozen", 0.0, 0.0), ("R-G", gain_rg, node_rg), ("O-G", gain_og, 0.05), ("L-G", gain_lg, node_lg)):
            out.append(gr_report.job_row(job(house, idf1=base + gain, node_f1=0.6 + node), arm=arm))
    return out


class Report(unittest.TestCase):
    def test_usable_when_half_the_ceiling_and_not_below_the_rule(self):
        found = report.evaluate(rows(0.08, 0.06, 0.14))
        self.assertFalse(found["falsifier"]["closes"])
        self.assertAlmostEqual(found["falsifier"]["idf1_gain_over_rule"], 0.02)
        self.assertAlmostEqual(found["reading"]["share_of_ceiling"], 0.08 / 0.14)
        self.assertEqual(found["reading"]["reading"], "usable")
        self.assertIn("L-G - O-G", found["comparisons"])

    def test_closes_when_not_above_the_rule(self):
        found = report.evaluate(rows(0.06, 0.06, 0.14))
        self.assertTrue(found["falsifier"]["closes"])
        self.assertEqual(found["falsifier"]["reasons"], ["idf1_not_above_the_rule"])
        self.assertEqual(found["reading"]["reading"], "short")

    def test_short_when_node_f1_falls_below_the_rule(self):
        found = report.evaluate(rows(0.10, 0.06, 0.14, node_lg=0.0, node_rg=0.01))
        self.assertEqual(found["reading"]["reading"], "short")
        self.assertEqual(found["falsifier"]["reasons"], ["node_f1_not_above_frozen"])

    def test_mechanism_checks(self):
        summary = {"head": {"sha256": "h7"}, "checks_passed": True, "counts": {"joins": 99, "joins_failed": 1}}
        runs = {arm: 58 for arm in report.ARMS}
        ok = report.mechanism_checks(pre_run={"passed": True, "coverage": {"passed": True}, "imitation": {"passed": True}},
                                     head_sha256="h7", cache_summaries=[summary] * 58, runs_done=runs)
        self.assertTrue(ok["passed"])
        self.assertAlmostEqual(ok["checks"]["joins_failed_share"]["value"], 0.01)
        other = report.mechanism_checks(pre_run={"passed": True}, head_sha256="h5", cache_summaries=[summary] * 58,
                                        runs_done=runs)
        self.assertFalse(other["checks"]["same_head"]["passed"])
        missing = report.mechanism_checks(pre_run=None, head_sha256=None, cache_summaries=[summary] * 57, runs_done=runs)
        self.assertFalse(missing["checks"]["pre_run"]["passed"])
        self.assertFalse(missing["checks"]["cache_checks"]["passed"])

    def test_diagnostic_only_when_pre_run_is_the_sole_failure(self):
        summary = {"head": {"sha256": "h7"}, "checks_passed": True, "counts": {"joins": 99, "joins_failed": 0}}
        runs = {arm: 58 for arm in report.ARMS}
        failed_pre = {"passed": False, "coverage": {"passed": True}, "imitation": {"passed": False}}
        checks = report.mechanism_checks(pre_run=failed_pre, head_sha256="h7", cache_summaries=[summary] * 58, runs_done=runs)
        self.assertFalse(checks["passed"])
        found = report.diagnostic(checks, rows(0.08, 0.06, 0.14))
        self.assertEqual(found["label"], report.DIAGNOSTIC_LABEL)
        self.assertEqual(found["failed_checks"], ["pre_run"])
        self.assertAlmostEqual(found["falsifier"]["idf1_gain_over_rule"], 0.02)
        short = report.mechanism_checks(pre_run=failed_pre, head_sha256="h7", cache_summaries=[summary] * 57, runs_done=runs)
        self.assertIsNone(report.diagnostic(short, rows(0.08, 0.06, 0.14)))
        passed = report.mechanism_checks(pre_run={"passed": True}, head_sha256="h7", cache_summaries=[summary] * 58,
                                         runs_done=runs)
        self.assertIsNone(report.diagnostic(passed, rows(0.08, 0.06, 0.14)))


if __name__ == "__main__":
    unittest.main()
