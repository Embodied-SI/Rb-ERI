"""P2-04-1 edge change metrics on hand-made episode records.  No file is read."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_04_edges as edges  # noqa: E402
from identity_revision import p2_04a_metrics as metrics  # noqa: E402

MUG, PEN, TABLE, DESK = "Mug|1", "Pen|3", "Table|2", "Desk|4"


def held(child: str, parent: str, *spans: tuple[int, int]) -> dict:
    return {"child_instance": child, "parent_instance": parent, "frames": [list(span) for span in spans]}


def closure(child: str, parent: str, *, by: str = "decision", reason: str = "relink", true: bool | None = False,
            in_history: bool = True) -> dict:
    return {"edge_id": f"edge:{child}:{parent}", "type": "on", "by": by, "reason": reason, "child_instance": child,
            "parent_instance": parent, "true_at_closing": true, "in_history": in_history}


def change(child: str, old: str, new: str, frame: int) -> dict:
    return {"child_instance": child, "old_parent_instance": old, "new_parent_instance": new, "frame": frame}


def record(**fields: object) -> dict:
    base = {"arm": "rule", "frames": 60, "held": [], "closures": [], "truth_changes": [], "edge_types": ["on"]}
    return {**base, **fields}


class Changes(unittest.TestCase):
    def test_a_move_that_is_followed_in_time(self) -> None:
        out = metrics.change_counts(record(
            truth_changes=[change(MUG, TABLE, DESK, 20)],
            held=[held(MUG, TABLE, (9, 28)), held(MUG, DESK, (29, 59))],
            closures=[closure(MUG, TABLE)]))
        self.assertEqual({k: out[k] for k in metrics.COUNT_FIELDS}, {
            "changes": 1, "changes_old_held": 1, "stale_judged_at_10": 1, "stale_at_10": 0, "new_judged_at_10": 1,
            "new_at_10": 1, "new_at_end": 1, "unlinks_judged": 1, "unlinks_false": 0, "history_correct": 1})
        self.assertEqual(out["by_reason"], {"relink": {"judged": 1, "false": 0}})

    def test_a_stale_edge_and_a_lost_history(self) -> None:
        stale = metrics.change_counts(record(truth_changes=[change(MUG, TABLE, DESK, 20)], held=[held(MUG, TABLE, (9, 59))]))
        self.assertEqual((stale["stale_at_10"], stale["new_at_10"], stale["new_at_end"], stale["history_correct"]), (1, 0, 0, 0))
        dropped = metrics.change_counts(record(
            truth_changes=[change(MUG, TABLE, DESK, 20)], held=[held(MUG, TABLE, (9, 28)), held(MUG, DESK, (29, 59))],
            closures=[closure(MUG, TABLE, in_history=False)]))
        self.assertEqual((dropped["changes_old_held"], dropped["history_correct"]), (1, 0))

    def test_what_is_judged(self) -> None:
        out = metrics.change_counts(record(
            truth_changes=[change(MUG, TABLE, DESK, 55), change(PEN, DESK, TABLE, 20)],   # near the end; old edge never held
            held=[held(MUG, TABLE, (9, 59)), held(PEN, TABLE, (40, 59))],
            closures=[closure(PEN, DESK, by="propagation", reason="endpoint_retracted", true=None),
                      closure(PEN, TABLE, reason="seen_away", true=True), closure(MUG, DESK, reason="seen_away", true=None)]))
        self.assertEqual((out["changes"], out["changes_old_held"], out["stale_judged_at_10"], out["new_judged_at_10"]), (2, 1, 0, 1))
        self.assertEqual((out["new_at_10"], out["new_at_end"]), (0, 1))            # the pen's new edge came at frame 40
        self.assertEqual((out["unlinks_judged"], out["unlinks_false"], out["by_reason"]),
                         (1, 1, {"seen_away": {"judged": 1, "false": 1}}))
        with self.assertRaisesRegex(metrics.P2EdgeMetricsError, "change_outside_the_episode"):
            metrics.change_counts(record(truth_changes=[change(MUG, TABLE, DESK, 60)]))

    def test_sums_and_rates(self) -> None:
        first = metrics.change_counts(record(
            truth_changes=[change(MUG, TABLE, DESK, 20)], held=[held(MUG, TABLE, (9, 28)), held(MUG, DESK, (29, 59))],
            closures=[closure(MUG, TABLE)]))
        second = metrics.change_counts(record(
            truth_changes=[change(MUG, TABLE, DESK, 20)], held=[held(MUG, TABLE, (9, 59))],
            closures=[closure(PEN, TABLE, reason="seen_away", true=True)]))
        total = metrics.add_counts(metrics.add_counts({}, first), second)
        self.assertEqual(metrics.rates(total), {"stale_residual_at_10": 0.5, "new_edge_recall_at_10": 0.5,
                                                "new_edge_recall_at_end": 0.5, "false_unlink_rate": 0.5,
                                                "history_accuracy": 0.5})
        empty = metrics.rates(metrics.change_counts(record()))
        self.assertEqual(set(empty.values()), {None})

    def test_episode_row(self) -> None:
        counts = {**edges.empty_counts(), "tp": 12, "predicted": 21, "truth_observable": 30, "truth_all": 30}
        row = metrics.episode_row(record(edge_counts={"on": counts}, store_size={"edges_open": 1}, counts={"violations": 0},
                                         recall_miss=None, candidate_recall=None, label_consistency=None))
        self.assertEqual((row["arm"], row["violations"], row["edge_prf"]), ("rule", 0, edges.prf(counts)))
        self.assertAlmostEqual(row["edge_prf"]["precision"], 12 / 21)
        self.assertAlmostEqual(row["edge_prf"]["recall"], 12 / 30)
        with self.assertRaises(metrics.P2EdgeMetricsError):
            metrics.episode_row(record(edge_counts={"on": counts}), "part_of")

    def test_closures_of_another_edge_type_are_not_counted(self) -> None:
        other = {**closure(MUG, TABLE, true=True), "type": "part_of"}
        out = metrics.change_counts(record(closures=[other, closure(MUG, DESK, true=True)]))
        self.assertEqual((out["unlinks_judged"], out["unlinks_false"]), (1, 1))


class Pairs(unittest.TestCase):
    def test_pair_counts_sum_to_the_frame_counts(self) -> None:
        part, base, other = "Drawer|1|0___0", "Drawer|1|0", "Dresser|2|0"
        truth = {(part, base): True, (f"{base}___1", base): False}
        majority = {"r1": part, "r2": base, "r3": other, "r4": None, "r5": part}
        frames = [[("r1", "r2")], [("r1", "r2"), ("r5", "r2"), ("r1", "r3"), ("r4", "r2")], []]
        counts, total = metrics.PairCounts(), edges.empty_counts()
        for predicted in frames:
            counts.frame(predicted, majority, truth)
            edges.add_counts(total, edges.score_frame(predicted, majority, truth))
        rows = counts.rows()
        for name in metrics.PAIR_FIELDS:
            self.assertEqual(sum(row[name] for row in rows), total[name], name)
        self.assertEqual([(row["child_instance"], row["parent_instance"], row["tp"], row["false"]) for row in rows],
                         [("?", base, 0, 1), (part, base, 2, 0), (part, other, 0, 1)])


if __name__ == "__main__":
    unittest.main()
