"""P2-04-0 checks 1 to 3 (P2-04-P Section 7) on stand-in job rows, and the registered thresholds.  CPU only."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_04_edges as edges  # noqa: E402
from identity_revision import p2_04_report as report  # noqa: E402

PROTOCOL = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_04_protocol.json").read_text(encoding="utf-8"))
FAST = {**PROTOCOL["bootstrap"], "iterations": 200}


def counts(tp: int, predicted: int, truth: int) -> dict:
    return {**edges.empty_counts(), "tp": tp, "predicted": predicted, "truth_observable": truth, "truth_all": truth,
            "tp_all": tp, "false": predicted - tp}


def row(episode: str, front: str, variant: str, *, digest: str = "d1", judged: int = 2, consistent: int = 2,
        parts: int = 10, in_table: int = 10, on_edges: int = 50, changes: int = 2, part_edges: int = 8, pieces: int = 20,
        edge: dict | None = None, idf1: float | None = 0.7, node_f1: float | None = 0.5) -> dict:
    return {"episode_id": episode, "front_end": front, "variant": variant,
            "truth": {"digest": digest, "rebuilt_identical": True,
                      "destination": {"placements": judged, "judged": judged, "consistent": consistent, "not_recorded_again": []},
                      "part_of": {"parts": parts, "base_is_an_object": in_table},
                      "clock": {"on": {"observable_edges": on_edges, "changing_interventions_observable": changes},
                                "part_of": {"observable_edges": part_edges}}},
            "inventory": {"pieces": {"instances_with_piece_records": pieces}},
            "edges": edge if variant == "frozen" else None, "object_view": {"idf1": idf1, "node_f1": node_f1}}


def edge_block(oracle: tuple, top: tuple, extent: tuple) -> dict:
    part = {"O-E": counts(8, 8, 10), "derived.box": counts(2, 10, 10), "derived.box_cosine": counts(3, 6, 10)}
    return {"on": {"O-E": counts(*oracle), "derived.top": counts(*top), "derived.extent": counts(*extent)}, "part_of": part}


def houses(n: int) -> list[str]:
    return [f"house-{k:02d}" for k in range(n)]


class RegisteredThresholds(unittest.TestCase):
    def test_protocol_carries_section_7(self) -> None:
        checks = PROTOCOL["checks"]
        self.assertEqual(checks["truth_build"], {"destination_pad_m": 0.25, "destination_consistent_min": 0.99,
                                                 "part_base_is_an_object_min": 0.99})
        self.assertEqual(checks["budget"]["on"], {"observable_edges_min": 2000, "houses_min": 40,
                                                  "changing_interventions_min": 60, "changing_houses_min": 25})
        self.assertEqual(checks["budget"]["part_of"], {"observable_edges_min": 300, "houses_min": 20})
        self.assertEqual(checks["budget"]["pieces"], {"instances_min": 500, "houses_min": 30})
        self.assertEqual((checks["upper_bound"]["edge"]["min_bound"], checks["upper_bound"]["compose"]["idf1_min"],
                          checks["upper_bound"]["compose"]["node_f1_min"], checks["upper_bound"]["compose"]["stage_b_node_f1_min"]),
                         (0.10, 0.05, 0.02, 0.01))
        self.assertEqual(PROTOCOL["truth"]["min_pixels"], 196)
        edges.check_derived_rule(PROTOCOL["derived"])
        p02 = json.loads((PROJECT_ROOT / PROTOCOL["base"]["p2_02_protocol"]).read_text(encoding="utf-8"))
        self.assertEqual({k: PROTOCOL["bootstrap"][k] for k in ("iterations", "seed", "confidence_one_sided")},
                         {k: p02["bootstrap"][k] for k in ("iterations", "seed", "confidence_one_sided")})


class CheckOne(unittest.TestCase):
    def test_pooled_shares_and_digest_agreement(self) -> None:
        rows = [row("h1", "instance", "frozen"), row("h1", "sam2", "frozen"), row("h2", "instance", "frozen", judged=98, consistent=97)]
        out = report.check_truth_build(rows, PROTOCOL["checks"]["truth_build"])
        self.assertEqual((out["destination"]["judged"], out["destination"]["consistent"]), (100, 99))
        self.assertTrue(out["on_has_truth"] and out["part_of_has_truth"])
        rows[1] = row("h1", "sam2", "frozen", digest="other")
        bad = report.check_truth_build(rows, PROTOCOL["checks"]["truth_build"])
        self.assertEqual(bad["digests"]["episodes_with_disagreeing_jobs"], ["h1"])
        self.assertFalse(bad["on_has_truth"] or bad["part_of_has_truth"])

    def test_below_the_share_or_nothing_to_judge(self) -> None:
        low = report.check_truth_build([row("h1", "instance", "frozen", judged=100, consistent=98, parts=0, in_table=0)],
                                       PROTOCOL["checks"]["truth_build"])
        self.assertFalse(low["on_has_truth"])
        self.assertIsNone(low["part_bases"]["share"])
        self.assertFalse(low["part_of_has_truth"])


class CheckTwo(unittest.TestCase):
    def test_budgets(self) -> None:
        rows = [row(h, "instance", "frozen") for h in houses(45)] + [row(h, "sam2", "frozen") for h in houses(30)]
        out = report.check_budget(rows, PROTOCOL["checks"]["budget"])
        self.assertEqual((out["on_edges"]["count"], out["on_edges"]["houses_with_any"], out["on_edges"]["passed"]), (2250, 45, True))
        self.assertEqual((out["on_changes"]["count"], out["on_changes"]["passed"]), (90, True))
        self.assertEqual((out["part_of_edges"]["count"], out["part_of_edges"]["passed"]), (360, True))
        self.assertEqual((out["pieces"]["count"], out["pieces"]["houses_with_any"], out["pieces"]["passed"]), (600, 30, True))
        few = report.check_budget([row(h, "instance", "frozen") for h in houses(39)] + [row("h", "sam2", "frozen", pieces=0)],
                                  PROTOCOL["checks"]["budget"])
        self.assertFalse(few["on_edges"]["passed"] or few["pieces"]["passed"])


class CheckThree(unittest.TestCase):
    def test_edge_bound_reads_the_strongest_derived_variant(self) -> None:
        rows = [row(h, "instance", "frozen", edge=edge_block((9, 9, 10), (4, 8, 10), (6, 10, 10))) for h in houses(6)]
        rows.append(row("house-empty", "instance", "frozen", edge=edge_block((0, 0, 0), (0, 0, 0), (0, 0, 0))))
        out = report.edge_bound(rows, front_end="instance", kind="on", spec=PROTOCOL["checks"]["upper_bound"]["edge"], bootstrap=FAST)
        self.assertEqual(out["strongest_derived"], "derived.extent")
        self.assertEqual(out["houses"], 6)
        self.assertEqual(out["bound"]["excluded_houses"], ["house-empty"])
        self.assertAlmostEqual(out["bound"]["mean_advantage"], 18 / 19 - 12 / 20)
        self.assertTrue(out["passed"])
        self.assertEqual(out["pooled"]["O-E"]["tp"], 54)

    def test_edge_bound_fails_when_derived_is_within_the_margin(self) -> None:
        rows = [row(h, "instance", "frozen", edge=edge_block((9, 9, 10), (9, 10, 10), (4, 8, 10))) for h in houses(5)]
        out = report.edge_bound(rows, front_end="instance", kind="on", spec=PROTOCOL["checks"]["upper_bound"]["edge"], bootstrap=FAST)
        self.assertEqual(out["strongest_derived"], "derived.top")
        self.assertFalse(out["passed"])

    def test_compose_bound(self) -> None:
        rows = []
        for n, house in enumerate(houses(8)):
            wobble = 0.001 * n
            rows += [row(house, "sam2", "frozen", idf1=0.70, node_f1=0.50),
                     row(house, "sam2", "fold", idf1=0.78 + wobble, node_f1=0.53),
                     row(house, "sam2", "compose", idf1=0.79 + wobble, node_f1=0.56 + wobble)]
        spec = PROTOCOL["checks"]["upper_bound"]["compose"]
        out = report.compose_bound(rows, front_end="sam2", variants=spec["variants"], spec=spec, bootstrap=FAST)
        self.assertTrue(out["h_c_proceeds"] and out["stage_b_proposed"])
        self.assertAlmostEqual(out["comparisons"]["compose_minus_fold:node_f1"]["mean_advantage"], 0.03 + 0.0035)
        same = [r if r["variant"] != "compose" else {**r, "object_view": next(
            x["object_view"] for x in rows if x["episode_id"] == r["episode_id"] and x["variant"] == "fold")} for r in rows]
        flat = report.compose_bound(same, front_end="sam2", variants=spec["variants"], spec=spec, bootstrap=FAST)
        self.assertTrue(flat["h_c_proceeds"])
        self.assertFalse(flat["stage_b_proposed"])  # compose equals fold: P2-03b's MERGE covers it
        with self.assertRaisesRegex(report.P2ReportError, "compose_houses_differ"):
            report.compose_bound(rows[:-1], front_end="sam2", variants=spec["variants"], spec=spec, bootstrap=FAST)

    def test_all_checks_from_the_protocol(self) -> None:
        rows = [row(h, "instance", "frozen", edge=edge_block((9, 9, 10), (4, 8, 10), (6, 10, 10))) for h in houses(4)]
        for house in houses(4):
            rows += [row(house, "sam2", "frozen", edge=edge_block((7, 7, 10), (4, 8, 10), (5, 10, 10))),
                     row(house, "sam2", "fold"), row(house, "sam2", "compose")]
        out = report.checks(rows, {**PROTOCOL, "bootstrap": FAST})
        self.assertEqual(sorted(out["check_3_upper_bound"]["edges"]), ["instance:on", "instance:part_of", "sam2:on", "sam2:part_of"])
        self.assertFalse(out["check_3_upper_bound"]["composition"]["h_c_proceeds"])
        json.dumps(out)


if __name__ == "__main__":
    unittest.main()
