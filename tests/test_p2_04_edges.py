"""P2-04-0 edge observability, metric, derived control and O-E bound on hand-made frames.  No file is read."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_04_edges as edges  # noqa: E402
from identity_revision import p2_04_truth as truth  # noqa: E402

MUG, SHELF, DESK, PEN = "Mug|1", "Shelf|2", "Desk|4", "Pen|3"
RULE = {"vertical_axis": 1,
        "on": {"top": {"footprint_containment_min": 0.5, "vertical_tolerance_m": 0.25},
               "extent": {"footprint_containment_min": 0.5, "vertical_tolerance_m": 0.25}},
        "part_of": {"box": {"box_containment_min": 0.9},
                    "box_cosine": {"box_containment_min": 0.9, "cosine_min": 0.6}}}


def object_table() -> dict:
    rows = [(MUG, SHELF), (SHELF, None), (DESK, None), (PEN, DESK)]
    return {"objects": [{"object_id": oid, "parent_receptacle": parent,
                         "parent_receptacles": [parent] if parent else ["Floor"]} for oid, parent in rows]}


def entity(entity_id: str, lower: list[float], upper: list[float], descriptor: list[float] | None = None) -> dict:
    return {"entity_id": entity_id, "aabb_min_m": lower, "aabb_max_m": upper,
            "centroid_m": [(a + b) / 2.0 for a, b in zip(lower, upper)], "descriptor_mean": descriptor or [1.0, 0.0]}


class Clock(unittest.TestCase):
    def setUp(self) -> None:
        move = {"kind": "move", "object_id": MUG, "source": SHELF, "destination": DESK}
        self.rows = truth.on_truth(object_table(), [move], [1, 2], existing=truth.episode_objects(object_table(), ()))["rows"]

    def test_on_needs_a_common_frame_since_the_edge_began(self) -> None:
        clock = edges.TruthClock(self.rows, min_pixels=196)
        first = clock.advance(0, {MUG: 300, SHELF: 100, DESK: 400, PEN: 10})
        self.assertEqual(first["on"], {(MUG, SHELF): False, (PEN, DESK): False})
        second = clock.advance(1, {MUG: 300, SHELF: 500, DESK: 0, PEN: 200})
        self.assertEqual(second["on"], {(MUG, SHELF): True, (PEN, DESK): False})
        # both ends of Pen -> Desk have now been seen at 196 px, but never in one frame
        self.assertEqual(clock.advance(2, {})["on"], {(MUG, SHELF): True, (PEN, DESK): False})
        # frame 3: the move took effect; Mug and Desk were both seen before, but not together since the edge began
        after = clock.advance(3, {MUG: 250, DESK: 100})
        self.assertEqual(after["on"], {(MUG, DESK): False, (PEN, DESK): False})
        self.assertEqual(clock.advance(4, {MUG: 250, DESK: 900, PEN: 400})["on"], {(MUG, DESK): True, (PEN, DESK): True})
        summary = clock.summary()
        self.assertEqual(summary["on"], {"scored_edges": 3, "observable_edges": 3, "changing_interventions": 1,
                                         "changing_interventions_observable": 1})
        self.assertEqual(summary["frames"], 5)

    def test_frames_must_come_in_order(self) -> None:
        clock = edges.TruthClock(self.rows, min_pixels=196)
        with self.assertRaisesRegex(edges.P2EdgesError, "truth_clock_frame_not_next"):
            clock.advance(1, {})

    def test_part_edges_need_pixels_of_both_and_196_px_once_each(self) -> None:
        part, base = "Dresser|4|1___2", "Dresser|4|1"
        clock = edges.TruthClock([], min_pixels=196)
        self.assertEqual(clock.advance(0, {part: 400, base: 0, "wall|1___1": 900, "wall|1": 900})["part_of"], {})
        self.assertEqual(clock.advance(1, {base: 50})["part_of"], {(part, base): False})
        self.assertEqual(clock.advance(2, {base: 196})["part_of"], {(part, base): True})
        self.assertEqual(clock.summary()["part_of"], {"scored_edges": 1, "observable_edges": 1})


class Metric(unittest.TestCase):
    def test_docstring_example(self) -> None:
        frame_truth = {(MUG, SHELF): True, (PEN, DESK): False}
        majority = {"e1": MUG, "e5": MUG, "e2": SHELF, "e3": PEN, "e4": DESK, "e6": "wall|1|2"}
        counts = edges.score_frame([("e1", "e2"), ("e5", "e2"), ("e3", "e4"), ("e1", "e6")], majority, frame_truth)
        self.assertEqual((counts["tp"], counts["duplicates"], counts["correct_unobservable"], counts["unscored"]), (1, 1, 1, 1))
        self.assertEqual((counts["predicted"], counts["truth_observable"], counts["truth_all"], counts["tp_all"]), (2, 1, 2, 2))
        self.assertEqual(edges.prf(counts), {"precision": 0.5, "recall": 1.0, "f1": 2.0 / 3.0, "recall_all": 1.0})

    def test_false_and_ambiguous_edges(self) -> None:
        counts = edges.score_frame([("e1", "e2"), ("e2", "e1"), ("e1", "e9")], {"e1": MUG, "e2": SHELF, "e9": None},
                                   {(MUG, SHELF): True})
        self.assertEqual((counts["tp"], counts["false"], counts["ambiguous"], counts["predicted"]), (1, 2, 1, 3))

    def test_empty_frame_has_undefined_ratios_and_sums_add(self) -> None:
        empty = edges.score_frame([], {}, {})
        self.assertEqual(edges.prf(empty), {"precision": None, "recall": None, "f1": None, "recall_all": None})
        total = edges.add_counts(edges.empty_counts(), edges.score_frame([], {}, {(MUG, SHELF): True}))
        total = edges.add_counts(total, edges.score_frame([("a", "b")], {"a": MUG, "b": SHELF}, {(MUG, SHELF): True}))
        self.assertEqual((total["tp"], total["truth_observable"], total["predicted"]), (1, 2, 1))
        with self.assertRaisesRegex(edges.P2EdgesError, "predicted_edge_listed_twice"):
            edges.score_frame([("a", "b"), ("a", "b")], {}, {})


class Derived(unittest.TestCase):
    def test_on_top_and_extent(self) -> None:
        table = entity("e-table", [0.0, 0.0, 0.0], [2.0, 1.0, 1.0])
        mug = entity("e-mug", [0.5, 1.02, 0.4], [0.6, 1.12, 0.5])      # on the table top
        box = entity("e-box", [1.0, 0.3, 0.2], [1.3, 0.5, 0.5])        # on a shelf inside the table's box
        far = entity("e-far", [5.0, 1.0, 5.0], [5.1, 1.1, 5.1])
        out = edges.derived_edges([table, mug, box, far], RULE)
        self.assertEqual(out["on"]["top"], [("e-mug", "e-table")])
        self.assertEqual(out["on"]["extent"], [("e-box", "e-table"), ("e-mug", "e-table")])

    def test_part_of_box_and_cosine_and_smallest_parent(self) -> None:
        dresser = entity("e-dresser", [0.0, 0.0, 0.0], [1.0, 1.0, 0.5], [1.0, 0.0])
        room_box = entity("e-big", [-2.0, -1.0, -2.0], [3.0, 3.0, 3.0], [1.0, 0.0])
        drawer = entity("e-drawer", [0.1, 0.1, 0.0], [0.9, 0.3, 0.5], [0.9, 0.1])
        mug = entity("e-mug", [0.2, 0.5, 0.1], [0.3, 0.6, 0.2], [0.0, 1.0])
        out = edges.derived_edges([dresser, room_box, drawer, mug], RULE)
        self.assertEqual(out["part_of"]["box"], [("e-drawer", "e-dresser"), ("e-dresser", "e-big"), ("e-mug", "e-dresser")])
        self.assertEqual(out["part_of"]["box_cosine"], [("e-drawer", "e-dresser"), ("e-dresser", "e-big")])

    def test_degenerate_boxes_fall_back_to_the_centroid(self) -> None:
        table = entity("e-table", [0.0, 0.0, 0.0], [2.0, 1.0, 1.0])
        point = entity("e-point", [0.5, 1.0, 0.5], [0.5, 1.0, 0.5])
        out = edges.derived_edges([table, point], RULE)
        self.assertEqual(out["on"]["top"], [("e-point", "e-table")])
        self.assertEqual(out["part_of"]["box"], [("e-point", "e-table")])
        self.assertEqual(edges.derived_edges([table], RULE)["on"]["top"], [])

    def test_rule_is_checked(self) -> None:
        edges.check_derived_rule(RULE)
        with self.assertRaisesRegex(edges.P2EdgesError, "derived_variants_differ_from_the_code"):
            edges.check_derived_rule({**RULE, "on": {"top": RULE["on"]["top"]}})


class Oracle(unittest.TestCase):
    def test_one_edge_per_observable_truth_edge_with_carriers(self) -> None:
        frame_truth = {(MUG, SHELF): True, (PEN, DESK): True, (PEN, SHELF): False}
        carriers = {MUG: ["e1", "e7"], SHELF: ["e2"], PEN: ["e3"], DESK: []}
        predicted = edges.oracle_edges(frame_truth, carriers)
        self.assertEqual(predicted, [("e1", "e2")])
        counts = edges.score_frame(predicted, {"e1": MUG, "e2": SHELF}, frame_truth)
        self.assertEqual(edges.prf(counts)["precision"], 1.0)
        self.assertEqual(edges.prf(counts)["recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
