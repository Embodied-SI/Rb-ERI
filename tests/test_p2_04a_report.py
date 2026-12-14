"""P2-04-1 report core on hand-made job rows: checks 4 to 6 and rule R-E of the ``on`` edge.  No file is read."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_04_edges as edges  # noqa: E402
from identity_revision import p2_04a_metrics as metrics  # noqa: E402
from identity_revision import p2_04a_report as report  # noqa: E402

BOOTSTRAP = {"iterations": 400, "seed": 20261205, "confidence_one_sided": 0.95}
SEEDS = (7, 19, 31, 43, 59)
HOUSES = [f"house-{n:02d}" for n in range(8)]
TRUTH = 20  # observable truth edge frames of every synthetic house


def edge_counts(tp: int, predicted: int) -> dict:
    return {**edges.empty_counts(), "tp": tp, "predicted": predicted, "truth_observable": TRUTH, "truth_all": TRUTH,
            "tp_all": tp}


def change_counts(*, judged: int = 2, stale: int = 0, unlinks: int = 2, false: int = 0) -> dict:
    counts = {name: 0 for name in metrics.COUNT_FIELDS}
    counts.update({"changes": judged, "changes_old_held": judged, "stale_judged_at_10": judged, "stale_at_10": stale,
                   "new_judged_at_10": judged, "new_at_10": judged, "new_at_end": judged, "unlinks_judged": unlinks,
                   "unlinks_false": false, "history_correct": judged})
    return {**counts, "by_reason": {}}


def consistency(*, alone: int = 0, transitions: int = 200) -> dict:
    block = {"transitions": transitions, "kept": transitions - alone, "changed_with_truth": 0, "changed_alone": alone,
             "consistency": (transitions - alone) / transitions if transitions else None}
    return {"min": 0.99, "on_link": dict(block), "on_unlink": dict(block)}


def arm_block(tp: int, predicted: int, *, offered: int = 9, labels: dict | None = None, **changes: int) -> dict:
    return {"edge_counts": edge_counts(tp, predicted), "change_counts": change_counts(**changes),
            "candidate_recall": {"truth_observable": 10, "offered": offered, "recall": offered / 10, "min": 0.8},
            "label_consistency": labels or consistency(), "recall_miss": {"link_never_offered": 10 - offered},
            "amortization": None, "violations": 0, "store_size": {"edges": 3}}


def job_row(house: str, seed: int, arm_blocks: dict, *, derived_tp: int = 8, front: str = "instance") -> dict:
    return {"front_end": front, "split": "p2_dev", "episode_id": house, "seed": seed, "arms": arm_blocks,
            "base_edges": {"O-E": edge_counts(TRUTH, TRUTH), "derived.top": edge_counts(derived_tp, TRUTH),
                           "derived.extent": edge_counts(derived_tp - 2, TRUTH)}}


def rows_of(job_rows: list[dict]) -> list[dict]:
    return [row for job in job_rows for row in report.arm_rows(job)]


def ceiling_rows(*, t_e: int = 16, rule: int = 12, **kwargs: object) -> list[dict]:
    """``rule`` and ``T-E`` on eight houses, seed 7; tp out of 20 predicted and 20 true edge frames."""

    return rows_of([job_row(house, 7, {"rule": arm_block(rule + n % 2, TRUTH, **kwargs),
                                       "T-E": arm_block(t_e + n % 3, TRUTH, **kwargs)})
                    for n, house in enumerate(HOUSES)])


def validation_rows(*, learned: int = 14, learned_predicted: int = TRUTH, link_only_stale: int = 2, learned_stale: int = 0,
                    derived: int = 8) -> list[dict]:
    jobs = []
    for n, house in enumerate(HOUSES):
        for s, seed in enumerate(SEEDS):
            wobble = (n + s) % 2
            jobs.append(job_row(house, seed, {
                "rule": arm_block(10 + wobble, TRUTH, stale=1),
                "LinkOnly": arm_block(learned - 2 + wobble, TRUTH, stale=link_only_stale, unlinks=0),
                "learned": arm_block(learned + wobble, learned_predicted, stale=learned_stale),
                "T-E": arm_block(17 + wobble, TRUTH)}, derived_tp=derived + wobble))
    return rows_of(jobs)


class Rows(unittest.TestCase):
    def test_one_row_per_arm_with_the_metrics_it_carries(self) -> None:
        rows = {row["arm"]: row for row in report.arm_rows(job_row("h", 7, {
            "rule": arm_block(10, 20, stale=1), "LinkOnly": arm_block(10, 20, unlinks=0)}))}
        self.assertEqual(sorted(rows), ["LinkOnly", "O-E", "derived.extent", "derived.top", "rule"])
        self.assertEqual(rows["rule"]["metrics"]["edge_f1"], 0.5)                      # 2 * 10 / (20 + 20)
        self.assertEqual(rows["rule"]["metrics"]["stale_residual_at_10"], 0.5)         # 1 of 2 judged changes
        self.assertEqual(rows["rule"]["metrics"]["false_unlink_rate"], 0.0)
        self.assertIsNone(rows["LinkOnly"]["metrics"]["false_unlink_rate"])            # the arm never unlinks
        self.assertEqual(sorted(rows["derived.top"]["metrics"]), ["edge_f1", "edge_precision", "edge_recall"])
        self.assertFalse(report.applies("history_accuracy", "derived.top"))
        self.assertFalse(report.applies("false_unlink_rate", "LinkOnly"))
        self.assertTrue(report.applies("stale_residual_at_10", "LinkOnly"))

    def test_a_missing_run_and_a_metric_of_another_arm_are_refused(self) -> None:
        rows = ceiling_rows()
        with self.assertRaisesRegex(report.P2EdgeReportError, "run_missing:rule:house-00:19"):
            report.per_house(rows, metric="edge_f1", arm_names=("rule",), seeds=(7, 19))
        with self.assertRaisesRegex(report.P2EdgeReportError, "metric_not_of_this_arm"):
            report.per_house(rows, metric="history_accuracy", arm_names=("O-E",), seeds=(7,))
        with self.assertRaisesRegex(report.P2EdgeReportError, "row_duplicate"):
            report.per_house(rows + rows[:1], metric="edge_f1", arm_names=("rule",), seeds=(7,))

    def test_amortization_counts_the_arms_choices_against_the_labels(self) -> None:
        link = lambda cid: {"candidate_id": cid, "type": "on_link"}  # noqa: E731
        outputs = {"label_rows": True,
                   "candidates": [{"tick": 10, "candidates": [link("a"), link("b"), link("c"),
                                                              {"candidate_id": "u", "type": "on_unlink", "edge_id": "edge:1"}]}],
                   "labels": [{"tick": 10, "labels": {"a": {"positive": True}, "b": {"positive": False},
                                                      "c": {"positive": True}, "u": {"positive": False}}}],
                   "decisions": [{"tick": 10, "linked": ["a"], "skipped": {"b": "child_linked_in_this_program"},
                                  "unlinked": ["edge:1", "edge:2"]}]}
        out = report.amortization(outputs)
        self.assertEqual(out["on_link"], {"rows": 3, "positives": 2, "accepted": 2, "disagree": 2, "false_accept": 1,
                                          "missed_positive": 1})
        self.assertEqual(out["on_unlink"], {"rows": 1, "positives": 0, "accepted": 1, "disagree": 1, "false_accept": 1,
                                            "missed_positive": 0})
        self.assertEqual(out["closed_without_a_row"], {"edges": 1})  # edge:2 had no unlink row (the persist arm)
        with self.assertRaisesRegex(report.P2EdgeReportError, "amortization_needs_labels"):
            report.amortization({**outputs, "label_rows": False})


class Checks(unittest.TestCase):
    def test_all_three_pass_and_the_heads_have_room(self) -> None:
        out = report.checks(ceiling_rows(), seed=7, bootstrap=BOOTSTRAP)
        four, five, six = out["check_4_candidate_recall"], out["check_5_ceiling"], out["check_6_label_consistency"]
        self.assertEqual((four["arms"]["T-E"]["offered"], four["arms"]["T-E"]["truth_observable"], four["passed"]), (72, 80, True))
        self.assertAlmostEqual(five["mean_house_f1"], (16 * 3 + 17 * 3 + 18 * 2) / 8 / 20)
        self.assertTrue(five["passed"] and five["train_heads"])
        self.assertGreater(five["room"]["lower_bound_one_sided"], 0.0)
        self.assertEqual(five["arm_of_the_type"], "learned")
        self.assertTrue(six["passed"])
        self.assertEqual((out["passed"], out["train_heads"], out["front_end"], out["houses"]), (True, True, "instance", 8))
        self.assertAlmostEqual(out["base_arms"]["derived.top"]["mean_house_f1"], 0.4)

    def test_check_4_is_read_on_the_teacher_rollout(self) -> None:
        jobs = [job_row(house, 7, {"rule": arm_block(12, TRUTH, offered=9), "T-E": arm_block(16, TRUTH, offered=7)})
                for house in HOUSES]
        four = report.check_candidate_recall(rows_of(jobs))
        self.assertEqual((four["read_on"], four["arms"]["rule"]["recall"], four["arms"]["T-E"]["recall"], four["passed"]),
                         ("T-E", 0.9, 0.7, False))
        self.assertEqual(four["arms"]["T-E"]["houses_below"], HOUSES)
        self.assertEqual(four["arms"]["T-E"]["recall_miss"], {"link_never_offered": 24})

    def test_a_low_ceiling_fails_and_a_ceiling_at_the_rule_leaves_the_rule(self) -> None:
        low = report.check_ceiling(ceiling_rows(t_e=11, rule=8), seed=7, bootstrap=BOOTSTRAP)
        self.assertFalse(low["passed"])            # mean T-E F1 about 0.59 < 0.70
        self.assertTrue(low["train_heads"])        # the room is judged on its own
        level = report.check_ceiling(ceiling_rows(t_e=16, rule=16), seed=7, bootstrap=BOOTSTRAP)
        self.assertTrue(level["passed"])
        self.assertFalse(level["train_heads"])     # T-E minus rule below +0.05
        self.assertEqual(level["arm_of_the_type"], "rule")

    def test_check_6_needs_both_rollouts_and_a_transition(self) -> None:
        noisy = [job_row(house, 7, {"rule": arm_block(12, TRUTH, labels=consistency(alone=5)), "T-E": arm_block(16, TRUTH)})
                 for house in HOUSES]
        six = report.check_label_consistency(rows_of(noisy))
        self.assertEqual((six["arms"]["rule"]["on_link"]["consistency"], six["arms"]["T-E"]["on_link"]["consistency"]),
                         (0.975, 1.0))
        self.assertFalse(six["passed"])
        empty = [job_row(house, 7, {"rule": arm_block(12, TRUTH), "T-E": arm_block(16, TRUTH, labels=consistency(transitions=0))})
                 for house in HOUSES]
        self.assertFalse(report.check_label_consistency(rows_of(empty))["passed"])

    def test_rows_of_two_front_ends_are_refused(self) -> None:
        mixed = ceiling_rows() + rows_of([job_row("other", 7, {"rule": arm_block(1, 2), "T-E": arm_block(1, 2)}, front="sam2")])
        with self.assertRaisesRegex(report.P2EdgeReportError, "rows_of_2_front_ends"):
            report.checks(mixed, seed=7, bootstrap=BOOTSTRAP)


class RuleRE(unittest.TestCase):
    def test_learned_passes_both_criteria(self) -> None:
        out = report.evaluate_r_e(validation_rows(), method="learned", seeds=SEEDS, bootstrap=BOOTSTRAP, expected_houses=8)
        f1, stale = out["criteria"]
        self.assertEqual(out["derived"]["arm"], "derived.top")
        self.assertEqual((f1["control"], f1["passed"]), ("derived.top", True))
        self.assertAlmostEqual(f1["gate"]["mean_advantage"], (14 - 8) / 20)  # tp 14 against 8 of 20 and 20
        self.assertTrue(f1["gate"]["stable_82_1"])
        self.assertEqual((stale["control"], stale["passed"]), ("LinkOnly", True))
        self.assertAlmostEqual(stale["gate"]["mean_advantage"], 1.0)         # 2 of 2 stale against 0 of 2
        self.assertTrue(out["passed"] and not out["needs_ruling"])
        self.assertIn("learned-LinkOnly", out["reported"]["stale_residual_at_10"])
        self.assertNotIn("learned-LinkOnly", out["reported"]["false_unlink_rate"])   # LinkOnly never unlinks
        self.assertNotIn("learned-derived.top", out["reported"]["stale_residual_at_10"])
        self.assertEqual(out["pooled"]["learned"]["runs"], 40)

    def test_a_point_below_five_hundredths_fails_the_f1_item(self) -> None:
        # learned: tp 9 or 10 of 22 predicted and 20 true (F1 0.429 or 0.476); derived.top: 8 or 9 of 20 and 20 (0.40, 0.45)
        out = report.evaluate_r_e(validation_rows(learned=9, learned_predicted=22), method="learned", seeds=SEEDS,
                                  bootstrap=BOOTSTRAP)
        f1 = out["criteria"][0]
        self.assertTrue(f1["gate"]["passed"])      # the lower bound is above 0 and 82-1 holds
        self.assertAlmostEqual(f1["gate"]["mean_advantage"], (18 / 42 - 0.40 + 20 / 42 - 0.45) / 2)
        self.assertFalse(f1["passed"])
        self.assertFalse(out["passed"])

    def test_no_stale_advantage_fails_the_second_item(self) -> None:
        out = report.evaluate_r_e(validation_rows(link_only_stale=0), method="learned", seeds=SEEDS, bootstrap=BOOTSTRAP)
        self.assertEqual([c["passed"] for c in out["criteria"]], [True, False])

    def test_the_rule_as_method_needs_a_ruling_on_the_stale_item(self) -> None:
        rows = [row for row in validation_rows() if row["arm"] not in ("learned", "LinkOnly")]
        out = report.evaluate_r_e(rows, method="rule", seeds=SEEDS, bootstrap=BOOTSTRAP)
        self.assertEqual((out["criteria"][0]["arm"], out["criteria"][1]["evaluable"], out["needs_ruling"], out["passed"]),
                         ("rule", False, True, False))
        with self.assertRaisesRegex(report.P2EdgeReportError, "method_rows_missing:learned"):
            report.evaluate_r_e(rows, method="learned", seeds=SEEDS, bootstrap=BOOTSTRAP)

    def test_a_house_without_a_judged_change_is_excluded_for_every_arm(self) -> None:
        jobs = []
        for n, house in enumerate(HOUSES):
            for seed in SEEDS:
                judged = 0 if (house == HOUSES[0] and seed == 7) else 2
                jobs.append(job_row(house, seed, {"LinkOnly": arm_block(12, TRUTH, stale=judged, unlinks=0),
                                                  "learned": arm_block(14, TRUTH, judged=judged)}))
        out = report.evaluate_r_e(rows_of(jobs), method="learned", seeds=SEEDS, bootstrap=BOOTSTRAP)
        stale = out["criteria"][1]["gate"]
        self.assertEqual((stale["excluded_houses"], stale["houses"]), ([HOUSES[0]], 7))
        self.assertEqual(out["criteria"][0]["gate"]["houses"], 8)

    def test_one_seed_column_uses_the_house_bootstrap(self) -> None:
        rows = [row for row in validation_rows() if row["seed"] == 7]
        out = report.column(rows, seed=7, bootstrap=BOOTSTRAP)
        pair = out["reported"]["edge_f1"]["learned-derived.top"]
        self.assertEqual((pair["houses"], pair["run_seed"], pair["seed"]), (8, 7, BOOTSTRAP["seed"]))
        self.assertGreater(pair["lower_bound_one_sided"], 0.0)
        with self.assertRaisesRegex(report.P2EdgeReportError, "r_e_needs_the_seeds"):
            report.evaluate_r_e(rows, method="learned", seeds=(7,), bootstrap=BOOTSTRAP)

    def test_sum_blocks(self) -> None:
        self.assertEqual(report.sum_blocks([{"a": 1, "b": {"c": 2}}, None, {"a": 2, "b": {"c": 1, "d": 4}}]),
                         {"a": 3, "b": {"c": 3, "d": 4}})


if __name__ == "__main__":
    unittest.main()
