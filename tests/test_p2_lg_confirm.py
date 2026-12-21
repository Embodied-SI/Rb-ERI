"""L-G confirmation on P2-dev2: the house list, the job specs of ``p2_gr.py --set p2_dev2``, the seed arms, the gate,
the readings and the mechanism checks (docs/reviews/2026-12-17_p2_sam2_lg_confirmation.md)."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "ops" / "p2", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import p2_02f_job  # noqa: E402
import p2_gr  # noqa: E402
import p2_lg  # noqa: E402
from identity_revision import p2_gr_grouping as gr  # noqa: E402
from identity_revision import p2_gr_report as gr_report  # noqa: E402
from identity_revision import p2_lg_confirm as confirm  # noqa: E402
from identity_revision import p2_lg_head as head  # noqa: E402
from test_p2_gr_report import job  # noqa: E402

HOUSES = [f"procthor10k-0.1.2-train-{n:05d}" for n in range(confirm.HOUSES)]


def args_for(set_name: str, **more) -> argparse.Namespace:
    return argparse.Namespace(p2_03b_out="/runs/p2-03b", out="/runs/conf", frozen_root="/frozen", episode=None,
                              set=set_name, level="private", head=None, min_free_gib=30.0, **more)


class Houses(unittest.TestCase):
    def test_p2_dev2_is_the_59_houses_kept_out_of_every_grouping_decision(self):
        lists = p2_lg.house_lists()
        dev, dev2 = lists["p2_dev"], lists["p2_dev2"]
        self.assertEqual((len(dev), len(dev2)), (58, confirm.HOUSES))
        self.assertEqual(sum(lists["frames"][h] for h in dev2), 71477)
        self.assertFalse(set(dev2) & (set(dev) | set(lists["train"]) | set(lists["select"])))
        self.assertLessEqual(set(dev2), set(lists["excluded"]))
        read_on_dev = json.loads((ROOT / "results" / "p2_gr_sam2_40a5866.json").read_text(encoding="utf-8"))["per_house"]
        self.assertEqual(set(dev), set(read_on_dev))


class Jobs(unittest.TestCase):
    def test_p2_dev2_jobs_name_the_p2_03c_2_observe_job(self):
        base = p2_gr.base_jobs(args_for("p2_dev2"), "c" * 40)
        self.assertEqual(len(base), confirm.HOUSES)
        first = base[0]
        self.assertEqual((first["observe_phase"], first["observe_split"], first["seed"]), ("p2_03c_2", "p2_dev2", 7))
        self.assertEqual(Path(first["released"]["frozen"]).parts[-6:],
                         ("p2_03c_2", "sam2", "p2_dev2", first["episode_id"], "s7", "observe"))
        self.assertEqual(p2_02f_job.observe_of(first)["phase"], "p2_03c_2")

    def test_a_grouped_trace_reads_the_grouped_run_and_the_frozen_trace_the_released_job(self):
        at = args_for("p2_dev2")
        grouped = p2_gr.jobs_of(at, "c" * 40, "trace", "L-G")[0]
        self.assertEqual(p2_02f_job.observe_of(grouped), {"phase": "p2_gr", "arm": "observe", "split": "p2_dev2",
                                                          "manifest_split": "train"})
        self.assertEqual(Path(grouped["released"]["frozen"]).parts[-5:], ("jobs", "L-G", grouped["episode_id"], "s7", "run"))
        frozen = p2_gr.jobs_of(at, "c" * 40, "trace", "frozen")[0]
        self.assertEqual(p2_02f_job.observe_of(frozen)["phase"], "p2_03c_2")
        self.assertEqual(Path(frozen["released"]["frozen"]).name, "observe")
        self.assertEqual(Path(frozen["out"]).parts[-4:], ("frozen", frozen["episode_id"], "s7", "trace"))

    def test_p2_dev_jobs_are_unchanged(self):
        at = args_for("p2_dev")
        cache = p2_gr.jobs_of(at, "c" * 40, "cache", "R-G")
        self.assertEqual(len(cache), 58)
        self.assertEqual(cache[0]["job_id"], f"p2_dev/sam2/{cache[0]['episode_id']}/s7/cache-R-G")
        self.assertNotIn("observe_phase", cache[0])
        self.assertEqual(p2_02f_job.observe_of(cache[0]), p2_02f_job.DEV_OBSERVE)
        trace = p2_gr.jobs_of(at, "c" * 40, "trace", "R-G")[0]
        self.assertEqual((trace["observe_phase"], trace.get("observe_split")), ("p2_gr", None))
        with self.assertRaises(p2_gr.common.EntryRefusal):
            p2_gr.base_jobs(args_for("p2_dev3"), "c" * 40)


class SeedArms(unittest.TestCase):
    def test_the_seed_arms_are_the_other_head_seeds(self):
        self.assertEqual(sorted([head.SEED, *gr.SEED_ARMS.values()]), sorted(head.SEEDS))
        self.assertEqual(p2_gr.SEED_ARMS, gr.SEED_ARMS)
        self.assertEqual(p2_gr.LEARNED_ARMS, gr.LEARNED_ARMS)
        self.assertEqual(p2_gr.ARMS, gr.ARMS)
        self.assertEqual(confirm.SEED_ARMS, tuple(gr.SEED_ARMS))
        self.assertLessEqual(set(gr.SEED_ARMS), set(gr_report.ROW_ARMS))
        self.assertEqual((p2_gr.head_seed_of("L-G"), p2_gr.head_seed_of("L-G-c"), p2_gr.head_seed_of("L-G-s31")), (7, 7, 31))

    def test_a_head_of_another_seed_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s19.json"
            path.write_text(json.dumps({"seed": 19}), encoding="utf-8")
            at = argparse.Namespace(head=str(path))
            p2_gr.refuse_other_seed(at, ["R-G", "L-G-s19"])
            with self.assertRaises(p2_gr.common.EntryRefusal):
                p2_gr.refuse_other_seed(at, ["L-G"])
            with self.assertRaises(p2_gr.common.EntryRefusal):
                p2_gr.refuse_other_seed(at, ["L-G-s19", "L-G-s31"])

    def test_frozen_is_an_arm_of_the_trace_step_only(self):
        self.assertEqual(p2_gr.arms_of(argparse.Namespace(arm=["frozen", "L-G"]), frozen=True), ["frozen", "L-G"])
        with self.assertRaises(p2_gr.common.EntryRefusal):
            p2_gr.arms_of(argparse.Namespace(arm=["frozen"]), control=True)


def rows(*, lg: float = 0.12, rg: float = 0.06, og: float = 0.14, node_lg: float = 0.07, node_rg: float = 0.06,
         seeds: dict[str, float] | None = None, houses: list[str] = HOUSES) -> list[dict]:
    """Per house: IDF1 gains over frozen by arm, with a zero-mean house wobble so that the bootstrap has spread."""

    out = []
    raw = [0.01 * ((n % 5) - 2) for n in range(len(houses))]
    for n, house in enumerate(houses):
        base, wobble = 0.40 + 0.002 * n, raw[n] - sum(raw) / len(raw)
        arms = {"frozen": (0.0, 0.0), "R-G": (rg, node_rg), "O-G": (og, 0.11), "L-G": (lg + wobble, node_lg + wobble)}
        arms.update({arm: (gain + wobble, node_lg + wobble) for arm, gain in (seeds or {}).items()})
        for arm, (gain, node) in arms.items():
            out.append(gr_report.job_row(job(house, idf1=base + gain, node_f1=0.5 + node), arm=arm))
    return out


class Gate(unittest.TestCase):
    def test_confirmed_when_the_three_bounds_hold(self):
        found = confirm.gate(rows())
        self.assertTrue(found["confirmed"])
        self.assertEqual(found["failed"], [])
        c = found["conditions"]
        self.assertAlmostEqual(c["idf1_above_rule"]["mean"], 0.06)
        self.assertAlmostEqual(c["node_f1_above_frozen"]["mean"], 0.07)
        self.assertAlmostEqual(c["half_of_ceiling"]["mean"], 0.12 - 0.07)
        self.assertAlmostEqual(c["half_of_ceiling"]["share_of_ceiling"], 0.12 / 0.14)
        self.assertLess(c["idf1_above_rule"]["lower_bound"], c["idf1_above_rule"]["mean"])
        self.assertEqual(c["idf1_above_rule"]["houses"], confirm.HOUSES)

    def test_each_condition_fails_on_its_own(self):
        self.assertEqual(confirm.gate(rows(lg=0.08, rg=0.08))["failed"], ["idf1_above_rule"])
        self.assertEqual(confirm.gate(rows(node_lg=0.0))["failed"], ["node_f1_above_frozen"])
        self.assertEqual(confirm.gate(rows(lg=0.068, rg=0.03))["failed"], ["half_of_ceiling"])

    def test_the_bound_decides_not_the_estimate(self):
        found = confirm.gate(rows(lg=0.0605, rg=0.06))
        self.assertGreater(found["conditions"]["idf1_above_rule"]["mean"], 0.0)
        self.assertLessEqual(found["conditions"]["idf1_above_rule"]["lower_bound"], 0.0)
        self.assertIn("idf1_above_rule", found["failed"])

    def test_a_house_without_the_metric_is_left_out_of_every_condition(self):
        some = rows()
        for row in some:
            if row["episode_id"] == HOUSES[0] and row["arm"] == "O-G":
                row["metrics"]["idf1"] = None
        found = confirm.gate(some)
        self.assertEqual(found["conditions"]["half_of_ceiling"]["houses"], confirm.HOUSES - 1)
        self.assertEqual(found["conditions"]["idf1_above_rule"]["houses"], confirm.HOUSES - 1)

    def test_node_reading_uses_the_margin(self):
        self.assertEqual(confirm.node_reading(rows(node_lg=0.06, node_rg=0.06))["reading"], "no node cost")
        self.assertEqual(confirm.node_reading(rows(node_lg=0.04, node_rg=0.06))["reading"], "node cost")
        self.assertEqual(confirm.NODE_MARGIN, -0.01)

    def test_evaluate_reads_the_four_arms_and_reports_the_context_line(self):
        found = confirm.evaluate(rows())
        self.assertEqual(set(found["comparisons"]),
                         {"L-G - frozen", "L-G - R-G", "L-G - O-G", "O-G - frozen", "R-G - frozen"})
        self.assertAlmostEqual(found["context"]["mean"], 0.12)
        self.assertEqual(found["context"]["rule"]["p2_03b_sam2_line"], 0.088)
        with self.assertRaisesRegex(confirm.P2LgConfirmError, "arms_differ"):
            confirm.evaluate([r for r in rows() if r["arm"] != "O-G"])


class Seeds(unittest.TestCase):
    def test_stable_when_every_head_seed_passes_the_gate(self):
        same = {arm: 0.12 for arm in confirm.SEED_ARMS}
        found = confirm.seed_reading(rows(seeds=same))
        self.assertEqual((found["reading"], len(found["confirmed"])), ("stable", 5))
        weak = confirm.seed_reading(rows(seeds={**same, "L-G-s43": 0.05}))
        self.assertEqual(weak["reading"], "seed-dependent")
        self.assertNotIn("L-G-s43", weak["confirmed"])
        self.assertTrue(weak["gates"]["L-G"]["confirmed"])  # the gate of seed 7 does not read the seed arms
        with self.assertRaisesRegex(confirm.P2LgConfirmError, "seed_arms_differ"):
            confirm.seed_reading(rows())


def summaries(arm: str, *, n: int = confirm.HOUSES, sha: str = confirm.HEAD_SHA256, threshold: float = 0.5,
              joins: int = 100, failed: int = 0, passed: bool = True) -> list[dict]:
    learned = {"sha256": sha, "group_min_probability": threshold, "pos_weight": 40.7} if arm == "L-G" else None
    return [{"counts": {"joins": joins, "joins_failed": failed}, "checks_passed": passed, "head": learned}
            for _ in range(n)]


class Checks(unittest.TestCase):
    def checks(self, **change) -> dict:
        given = {"houses_read": HOUSES, "houses_registered": HOUSES, "houses_kept_out": ["dev-house"],
                 "control_identical": True, "frozen_traces_done": confirm.HOUSES, "cache_summaries": {arm: summaries(arm) for arm in ("R-G", "O-G", "L-G")},
                 "runs_done": {arm: confirm.HOUSES for arm in confirm.ARMS}}
        given.update(change)
        return confirm.mechanism_checks(**given)

    def failed(self, **change) -> list[str]:
        return [name for name, item in self.checks(**change)["checks"].items() if not item["passed"]]

    def test_all_pass(self):
        self.assertTrue(self.checks()["passed"])

    def test_each_check_fails_on_its_own(self):
        self.assertEqual(self.failed(houses_read=HOUSES[:-1]), ["houses"])
        self.assertEqual(self.failed(houses_kept_out=[HOUSES[3]]), ["houses"])
        self.assertEqual(self.failed(control_identical=None), ["control_reproduced"])
        self.assertEqual(self.failed(frozen_traces_done=58), ["labels_consistent"])
        other = {"R-G": summaries("R-G"), "O-G": summaries("O-G")}
        self.assertEqual(self.failed(cache_summaries={**other, "L-G": summaries("L-G", sha="0" * 64)}), ["head"])
        self.assertEqual(self.failed(cache_summaries={**other, "L-G": summaries("L-G", threshold=0.976)}), ["head"])
        self.assertEqual(self.failed(cache_summaries={**other, "L-G": summaries("L-G", passed=False)}), ["cache_checks"])
        self.assertEqual(self.failed(cache_summaries={**other, "L-G": summaries("L-G", failed=2)}),
                         ["joins_failed_share"])
        self.assertEqual(self.failed(runs_done={**{arm: confirm.HOUSES for arm in confirm.ARMS}, "R-G": 58}),
                         ["runs_complete"])


class Report(unittest.TestCase):
    """``p2_lg.py report-confirm`` on a job tree written as the steps of ``p2_gr.py --set p2_dev2`` write it."""

    def write(self, path: Path, files: dict, **receipt) -> None:
        path.mkdir(parents=True)
        for name, body in files.items():
            if name.endswith(".gz"):
                p2_gr.common.write_json_gz(path / name, body)
            else:
                p2_gr.common.write_json(path / name, body)
        p2_gr.common.write_json(path / "receipt.json", {
            "status": "succeeded", "outputs": {name: p2_gr.common.file_sha256(path / name) for name in files}, **receipt})

    def tree(self, root: Path, *, lg: float, arms: tuple[str, ...] = ("R-G", "O-G", "L-G")) -> argparse.Namespace:
        houses = p2_lg.house_lists()["p2_dev2"]
        made = {(row["episode_id"], row["arm"]): row for row in rows(lg=lg, houses=houses)}
        columns = ["key", "scope", "mask_class", "record_after"]
        objects = {"columns": columns,
                   "rows": [["Chair|1", "object", "own", "one"], ["Bed|1", "object", "absorbed", "none"]]}
        at = args_for("p2_dev2")
        at.p2_03b_out, at.out = str(root / "p2-03b"), str(root / "conf")
        for n, base in enumerate(p2_gr.base_jobs(at, "c" * 40)):
            house = base["episode_id"]
            wobble = made[(house, "L-G")]["metrics"]["idf1"] - made[(house, "frozen")]["metrics"]["idf1"] - lg
            gains = {"frozen": (0.0, 0.0), "R-G": (0.06, 0.06), "O-G": (0.14, 0.11), "L-G": (lg + wobble, 0.07 + wobble)}
            idf1 = made[(house, "frozen")]["metrics"]["idf1"]
            self.write(Path(base["released"]["frozen"]), {
                "job_spec.json": {"episode_id": house, "seed": 7, "front_end": "sam2", "split": "p2_dev2",
                                  "audit_argv": ["--cache-root", "/data/cache", "--configs", json.dumps([{"config": {}}])],
                                  "read_paths": ["/data/cache"]},
                "p2_job.json": job(house, idf1=idf1, node_f1=0.5)})
            if n == 0:
                self.write(p2_gr.job_dir(Path(at.out), "control", house, 7, "run"), {}, integrity_identical=True)
            for level in ("trace", "trace_base"):
                self.write(p2_gr.job_dir(Path(at.out), "frozen", house, 7, level), {"objects.json.gz": objects})
            for arm in arms:
                gain, node = gains[arm]
                self.write(p2_gr.job_dir(Path(at.out), arm, house, 7, "cache"), {"grouping.json": summaries(arm, n=1)[0]})
                self.write(p2_gr.job_dir(Path(at.out), arm, house, 7, "run"),
                           {"p2_job.json": job(house, idf1=idf1 + gain, node_f1=0.5 + node)})
                for level in ("trace", "trace_base"):
                    self.write(p2_gr.job_dir(Path(at.out), arm, house, 7, level), {"objects.json.gz": objects})
        return argparse.Namespace(p2_03b_out=at.p2_03b_out, gr_out=at.out, seeds=False, export=str(root / "export.json"))

    def report(self, args: argparse.Namespace) -> tuple[int, dict]:
        with contextlib.redirect_stdout(io.StringIO()):
            code = p2_lg.cmd_report_confirm(args)
        return code, json.loads(Path(args.export).read_text(encoding="utf-8"))

    def test_the_export_holds_the_gate_and_the_class_tallies(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, export = self.report(self.tree(Path(tmp), lg=0.12))
        self.assertEqual(code, 0)
        self.assertTrue(export["mechanism_checks"]["passed"])
        self.assertEqual((export["set"], len(export["houses"]), len(export["per_house"])), ("p2_dev2", 59, 59))
        self.assertEqual(export["runs_done"], {arm: 59 for arm in confirm.ARMS})
        gate = export["effects"]["gate"]
        self.assertTrue(gate["confirmed"])
        self.assertAlmostEqual(gate["conditions"]["idf1_above_rule"]["mean"], 0.06)
        self.assertEqual(export["effects"]["node_reading"]["reading"], "no node cost")
        self.assertEqual(export["traces"]["L-G"]["base"]["tally"]["mask_class"], {"absorbed": 59, "own": 59})
        self.assertEqual(export["traces"]["frozen"]["private"]["jobs"], 59)
        self.assertNotIn("seed_reading", export)

    def test_a_missing_arm_withholds_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, export = self.report(self.tree(Path(tmp), lg=0.12, arms=("R-G", "L-G")))
        self.assertEqual(code, 3)
        self.assertIsNone(export["effects"])
        failed = [name for name, item in export["mechanism_checks"]["checks"].items() if not item["passed"]]
        self.assertEqual(failed, ["cache_checks", "runs_complete"])

    def test_refused_without_the_released_observe_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(p2_03b_out=str(Path(tmp) / "none"), gr_out=str(Path(tmp) / "conf"), seeds=False,
                                      export=str(Path(tmp) / "export.json"))
            with self.assertRaisesRegex(p2_gr.common.EntryRefusal, "released observe jobs"):
                p2_lg.cmd_report_confirm(args)


if __name__ == "__main__":
    unittest.main()
