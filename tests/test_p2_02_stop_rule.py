"""P2-02 stop rule G1-G3 and check K (D-225-P item 8) on synthetic merged rows.

- Bounds: per-house seed means, the mean over houses of (variant - frozen), the frozen bootstrap's lower bound, and
  the exclusion of houses whose metric is undefined in any seed or variant.
- Judgement: a criterion needs both the minimum bound and a positive lower bound; continue if any passes, stop if none;
  check K on OG passes, fails (ruling needed) or does not apply.
- Refusals: a missing, duplicate or unexpected row.
- Entry: the protocol's stop-rule block is registered, and ``report`` writes the judgement (job discovery mocked).
CPU only.
"""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_02_replay as replay  # noqa: E402

from identity_revision import p2_02_stop_rule as stop  # noqa: E402
from vsmt import lean_teacher as lt  # noqa: E402

SEEDS = [7, 19, 31, 43, 59]
PRIMARY_VARIANTS = ["frozen", "O", "OS", "OM", "OG", "OL"]
BOOTSTRAP = {"iterations": 10000, "seed": 20261205, "confidence_one_sided": 0.95}


def row(episode: str, seed: int, variant: str, *, idf1: float, node_f1: float, hc10: float | None,
        set_name: str = "validation", front_end: str = "instance") -> dict:
    """A merged row with the fields the stop rule reads; the other metrics are fixed."""

    return {"set": set_name, "front_end": front_end, "episode_id": episode, "seed": seed, "variant": variant,
            "idf1": {"idf1": idf1}, "node": {"node_f1": node_f1}, "node_iou": {"node_f1": node_f1},
            "hc": {"hc10": hc10, "hc_end": hc10}, "idc": {"identity_continuity": 0.2},
            "b_cubed": {"precision": 0.9, "recall": 0.8}}


def table(gains: dict[str, dict[str, tuple[float, float, float]]], *, houses: int = 6,
          variants: list[str] = PRIMARY_VARIANTS, seeds: list[int] = SEEDS, **where: str) -> list[dict]:
    """Rows where variant V adds gains[V] = (IDF1, node F1, HC@10) to a frozen base that varies by house and seed."""

    rows = []
    for h in range(houses):
        for s, seed in enumerate(seeds):
            base = (0.60 + 0.01 * h + 0.002 * s, 0.85 + 0.001 * h, 0.30 + 0.02 * s)
            for variant in variants:
                add = gains.get(variant, (0.0, 0.0, 0.0))
                rows.append(row(f"ep-{h:02d}", seed, variant, idf1=base[0] + add[0], node_f1=base[1] + add[1],
                                hc10=base[2] + add[2], **where))
    return rows


PRIMARY = {"set": "validation", "front_end": "instance", "seeds": SEEDS, "variants": PRIMARY_VARIANTS, "primary": True}


class Bounds(unittest.TestCase):
    def test_seed_means_and_the_frozen_bootstrap(self) -> None:
        rows = table({"O": (0.06, 0.0, 0.0)}, houses=3)
        # one house gets a seed-dependent gain on O: its seed mean is what enters
        for r in rows:
            if r["episode_id"] == "ep-01" and r["variant"] == "O":
                r["idf1"]["idf1"] += 0.01 * SEEDS.index(r["seed"])  # +0.00 .. +0.04, mean +0.02
        per_house, excluded = stop.house_table(rows, set_name="validation", front_end="instance", seeds=SEEDS,
                                               variants=PRIMARY_VARIANTS, metric="idf1")
        self.assertEqual(excluded, [])
        self.assertAlmostEqual(per_house["ep-01"]["O"] - per_house["ep-01"]["frozen"], 0.08)
        self.assertAlmostEqual(per_house["ep-00"]["frozen"], 0.60 + 0.002 * 2)
        block = stop.metric_bounds(rows, set_name="validation", front_end="instance", seeds=SEEDS,
                                   variants=PRIMARY_VARIANTS, metric="idf1", bootstrap=BOOTSTRAP)
        o = block["variants"]["O"]
        self.assertAlmostEqual(o["bound"], (0.06 + 0.08 + 0.06) / 3)
        expected = lt.paired_house_bootstrap(per_house, arm="O", control="frozen", seed=20261205, direction="higher",
                                             iterations=10000, confidence=0.95)
        self.assertEqual(o["lower_bound_one_sided"], expected["lower_bound_one_sided"])
        self.assertLessEqual(o["lower_bound_one_sided"], o["bound"])
        self.assertAlmostEqual(block["variants"]["OS"]["bound"], 0.0)
        self.assertEqual(list(block["variants"]), ["O", "OS", "OM", "OG", "OL"])

    def test_undefined_houses_are_excluded_for_that_metric_only(self) -> None:
        rows = table({"O": (0.0, 0.0, 0.2)}, houses=4)
        for r in rows:
            if r["episode_id"] == "ep-00":  # no ruling-102-0 event at all
                r["hc"]["hc10"] = None
            if r["episode_id"] == "ep-02" and r["seed"] == 31 and r["variant"] == "OL":  # undefined in one cell
                r["hc"]["hc10"] = None
        hc = stop.metric_bounds(rows, set_name="validation", front_end="instance", seeds=SEEDS,
                                variants=PRIMARY_VARIANTS, metric="hc10", bootstrap=BOOTSTRAP)
        self.assertEqual((hc["excluded_undefined"], hc["houses_defined"]), (["ep-00", "ep-02"], 2))
        self.assertEqual(hc["variants"]["O"]["houses"], 2)
        self.assertAlmostEqual(hc["variants"]["O"]["bound"], 0.2)
        idf1 = stop.metric_bounds(rows, set_name="validation", front_end="instance", seeds=SEEDS,
                                  variants=PRIMARY_VARIANTS, metric="idf1", bootstrap=BOOTSTRAP)
        self.assertEqual((idf1["excluded_undefined"], idf1["houses_defined"]), ([], 4))
        for r in rows:
            if r["episode_id"] in ("ep-01", "ep-03"):
                r["hc"]["hc10"] = None
        none_left = stop.metric_bounds(rows, set_name="validation", front_end="instance", seeds=SEEDS,
                                       variants=PRIMARY_VARIANTS, metric="hc10", bootstrap=BOOTSTRAP)
        self.assertEqual((none_left["variants"], none_left["houses_defined"]), ({}, 0))

    def test_rows_must_pair(self) -> None:
        rows = table({}, houses=2)
        kwargs = dict(set_name="validation", front_end="instance", seeds=SEEDS, variants=PRIMARY_VARIANTS,
                      metric="idf1")
        with self.assertRaisesRegex(stop.P2StopRuleError, "missing_row:ep-01:59:OL"):
            stop.house_table(rows[:-1], **kwargs)
        with self.assertRaisesRegex(stop.P2StopRuleError, "duplicate_row"):
            stop.house_table([*rows, copy.deepcopy(rows[0])], **kwargs)
        with self.assertRaisesRegex(stop.P2StopRuleError, "unexpected_row"):
            stop.house_table([*rows, row("ep-00", 11, "O", idf1=0.5, node_f1=0.5, hc10=0.5)], **kwargs)
        with self.assertRaisesRegex(stop.P2StopRuleError, "two_houses"):
            stop.house_table(table({}, houses=1), **kwargs)
        # rows of another reading are ignored
        other = table({}, houses=2, set_name="p2_dev")
        per_house, _ = stop.house_table([*rows, *other], **kwargs)
        self.assertEqual(sorted(per_house), ["ep-00", "ep-01"])


class Judgement(unittest.TestCase):
    def test_continue_with_check_k_failing(self) -> None:
        # O: IDF1 +0.06 (G1 passes), node F1 +0.01 (below +0.02), HC@10 +0.20 (G3 passes);
        # OG keeps 0.04 / 0.06 of IDF1 (holds) but only 0.05 / 0.20 of HC@10 (fails): a ruling is needed
        rows = table({"O": (0.06, 0.01, 0.20), "OG": (0.04, 0.0, 0.05), "OL": (0.03, 0.0, 0.10)})
        result = stop.evaluate(rows, [PRIMARY], bootstrap=BOOTSTRAP)
        rule = result["stop_rule"]
        self.assertEqual([(c["name"], c["passed"]) for c in rule["criteria"]], [("G1", True), ("G2", False), ("G3", True)])
        self.assertAlmostEqual(rule["criteria"][0]["bound"], 0.06)
        self.assertAlmostEqual(rule["criteria"][0]["lower_bound_one_sided"], 0.06)  # the same gain in every house
        self.assertEqual((rule["decision"], rule["passed"]), ("continue_to_p2_03_decision", ["G1", "G3"]))
        k = rule["check_k"]
        self.assertEqual(k["status"], "failed_ruling_needed")
        self.assertEqual([(i["name"], i["holds"]) for i in k["items"]], [("G1", True), ("G3", False)])
        self.assertAlmostEqual(k["items"][0]["kept_share"], 0.04 / 0.06)
        self.assertEqual(result["readings"]["validation/instance"]["role"], "stop rule and check K")
        self.assertAlmostEqual(result["readings"]["validation/instance"]["metrics"]["hc10"]["variants"]["OL"]["bound"], 0.10)

    def test_check_k_passes_at_exactly_half(self) -> None:
        rows = table({"O": (0.08, 0.0, 0.0), "OG": (0.04, 0.0, 0.0)})
        rule = stop.evaluate(rows, [PRIMARY], bootstrap=BOOTSTRAP)["stop_rule"]
        self.assertEqual((rule["passed"], rule["check_k"]["status"]), (["G1"], "passed"))

    def test_a_large_bound_needs_a_positive_lower_bound(self) -> None:
        rows = table({}, houses=4)
        swing = {"ep-00": 0.80, "ep-01": -0.30, "ep-02": -0.30, "ep-03": 0.0}  # mean +0.05, one house carries it
        for r in rows:
            if r["variant"] == "O":
                r["idf1"]["idf1"] += swing[r["episode_id"]]
        g1 = stop.evaluate(rows, [PRIMARY], bootstrap=BOOTSTRAP)["stop_rule"]["criteria"][0]
        self.assertAlmostEqual(g1["bound"], 0.05)
        self.assertLessEqual(g1["lower_bound_one_sided"], 0.0)
        self.assertFalse(g1["passed"])

    def test_stop_when_nothing_passes(self) -> None:
        rows = table({"O": (0.049, 0.019, 0.099), "OG": (0.049, 0.019, 0.099)})
        rule = stop.evaluate(rows, [PRIMARY], bootstrap=BOOTSTRAP)["stop_rule"]
        self.assertEqual((rule["decision"], rule["passed"]), ("stop_split_merge", []))
        self.assertEqual((rule["check_k"]["status"], rule["check_k"]["items"]), ("not_applicable", []))

    def test_descriptive_readings_never_judge(self) -> None:
        primary_rows = table({"O": (0.0, 0.0, 0.0)})
        sam2 = table({"O": (0.5, 0.5, 0.5)}, seeds=[7], variants=["frozen", "O", "OG"], front_end="sam2")
        dev = table({}, seeds=[7], variants=["frozen"], set_name="p2_dev")
        readings = [PRIMARY,
                    {"set": "validation", "front_end": "sam2", "seeds": [7], "variants": ["frozen", "O", "OG"], "primary": False},
                    {"set": "p2_dev", "front_end": "instance", "seeds": [7], "variants": ["frozen"], "primary": False}]
        result = stop.evaluate([*primary_rows, *sam2, *dev], readings, bootstrap=BOOTSTRAP)
        self.assertEqual(list(result["readings"]), ["validation/instance", "validation/sam2"])
        self.assertEqual(result["readings"]["validation/sam2"]["role"], "descriptive")
        self.assertAlmostEqual(result["readings"]["validation/sam2"]["metrics"]["idf1"]["variants"]["O"]["bound"], 0.5)
        self.assertEqual(result["stop_rule"]["decision"], "stop_split_merge")
        with self.assertRaisesRegex(stop.P2StopRuleError, "one_primary"):
            stop.evaluate(primary_rows, [dict(PRIMARY, primary=False)], bootstrap=BOOTSTRAP)


def job_payload(episode: str, seed: int, variant: str, *, idf1: float, open_loop_idf1: float | None = None) -> dict:
    """A ``p2_job.json`` body with what ``p2_02_merge.rows_of_job`` reads."""

    def parts(value: float) -> tuple[dict, dict]:
        report = {"node_prf1": {"node_f1": 0.85}, "node_prf1_iou": {"node_f1": 0.8},
                  "identity_continuity": {"identity_continuity": None}, "missing_residual_rate": {"missing_residual_rate": 0.1},
                  "false_retract_rate": {"false_retract_rate": None}, "retrieval_success": {"retrieval_success": 1.0}}
        conflation = {name: 0 for name in ("records", "entity_frames", "minority_evidence", "in_scope_evidence",
                                           "same_frame_double_folds", "part_whole_double_folds")}
        conflation.update({"records_by_subtype": {}, "events_by_subtype": {}, "minority_evidence_share": 0.0})
        fragmentation = {name: 0 for name in ("instances_labelled", "instances_in_memory", "fragmented_instances",
                                              "extra_lineages", "f3_instance_held_without_majority",
                                              "revivals_of_split_closed_records")}
        fragmentation.update({"extra_lineages_by_subtype": {}, "births_by_subtype": {}})
        analysis = {"idf1": {"idf1": value}, "b_cubed": {"precision": 1.0, "recall": 0.9},
                    "history_continuity": {"events": 0, "kept10": 0, "kept_end": 0, "hc10": None, "hc_end": None},
                    "conflation": conflation, "fragmentation": fragmentation, "continuity": {"categories": {}}}
        return report, analysis

    report, analysis = parts(idf1)
    ol = None
    if open_loop_idf1 is not None:
        ol_report, ol_analysis = parts(open_loop_idf1)
        ol = {"first_paper": {"report": ol_report}, "analysis": ol_analysis, "oracle": {}}
    return {"set": "validation", "front_end": "instance", "episode_id": episode, "seed": seed, "variant": variant,
            "config_index": 8, "first_paper": {"report": report}, "analysis": analysis, "oracle": {},
            "open_loop": ol, "e2": {"identical": True} if variant == "frozen" else None}


class Entry(unittest.TestCase):
    def test_protocol_registers_the_stop_rule(self) -> None:
        protocol = replay.load_protocol()
        self.assertEqual({name: protocol["stop_rule"][name] for name in stop.registered_block()}, stop.registered_block())
        changed = copy.deepcopy(protocol)
        changed["stop_rule"]["criteria"][1]["min_bound"] = 0.01
        with self.assertRaises(replay.common.EntryRefusal):
            replay.check_protocol(changed)
        changed = copy.deepcopy(protocol)
        changed["stop_rule"]["check_k"]["keep_share_min"] = 0.4
        with self.assertRaises(replay.common.EntryRefusal):
            replay.check_protocol(changed)

    def test_report_writes_the_judgement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            replay.common.write_json(root / "e2.json", {"jobs": 15, "compared": 15, "identical": 15, "passed": True,
                                                        "code_commit": "c0ffee"})
            jobs = []
            for h in range(3):
                episode = f"ep-{h}"
                for seed in SEEDS:
                    for variant in ["frozen", "O", "OS", "OM", "OG"]:
                        out = root / "jobs" / episode / f"s{seed}" / variant
                        gain = {"O": 0.1, "OG": 0.06}.get(variant, 0.0)
                        payload = job_payload(episode, seed, variant, idf1=0.6 + 0.01 * h + gain,
                                              open_loop_idf1=0.62 + 0.01 * h if variant == "frozen" else None)
                        replay.common.write_json(out / replay.JOB_FILE, payload)
                        replay.common.write_json(out / replay.RECEIPT, {"status": "succeeded", "code_commit": "c0ffee"})
                        jobs.append({"job_id": f"{episode}/s{seed}/{variant}", "reading": "validation/instance",
                                     "primary": True, "out": str(out)})
            args = SimpleNamespace(data_root="/data", t2_dest="/t2", out=str(root), export=str(root / "report.json"))
            with mock.patch.object(replay, "build_jobs", return_value=jobs), \
                    mock.patch.object(replay, "job_state", return_value="done"):
                self.assertEqual(replay.cmd_report(args), 0)
            report = replay.common.load_json(root / "report.json")
        rule = report["stop_rule"]
        self.assertEqual((rule["decision"], rule["passed"], rule["check_k"]["status"]),
                         ("continue_to_p2_03_decision", ["G1"], "passed"))
        self.assertAlmostEqual(rule["criteria"][0]["bound"], 0.1)
        self.assertEqual(rule["criteria"][2]["note"], "fewer than two houses with a defined value; no bound")
        bounds = report["bounds"]["validation/instance"]
        self.assertEqual(bounds["variants"], PRIMARY_VARIANTS)
        self.assertAlmostEqual(bounds["metrics"]["idf1"]["variants"]["OL"]["bound"], 0.02)
        self.assertEqual((report["stop_rule_schema"], len(report["rows"])), (stop.SCHEMA_VERSION, 90))


if __name__ == "__main__":
    unittest.main()
