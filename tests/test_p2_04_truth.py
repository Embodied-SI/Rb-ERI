"""P2-04-0 truth edge tables (P2-04-P Section 2, Section 7 item 1 as amended on 2026-12-08) on hand-made object
tables.  No file is read."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_04_truth as truth  # noqa: E402
from vsmt import lean_interventions  # noqa: E402

MUG, SHELF, DESK, CHAIR, PLATE, APPLE = "Mug|1", "Shelf|2", "Desk|4", "Chair|3", "Plate|5", "Apple|6"


def table(*rows: tuple) -> dict:
    return {"objects": [{"object_id": oid, "asset_id": f"asset-{n}", "pickupable": True, "parent_receptacle": parent,
                         "parent_receptacles": parents} for n, (oid, parent, parents) in enumerate(rows)]}


TABLE = table((MUG, SHELF, ["Floor", SHELF]), (SHELF, None, ["Floor"]), (DESK, None, ["Floor"]), (CHAIR, None, []),
              (PLATE, DESK, [DESK]), (APPLE, PLATE, [PLATE]))


def on(object_table: dict, interventions: list, window, *geometry: str) -> dict:
    """``on_truth`` with the episode's objects: the table's IDs and the geometry keys given."""

    return truth.on_truth(object_table, interventions, window, existing=truth.episode_objects(object_table, geometry))


def by_child(rows: list[dict]) -> dict:
    out: dict = {}
    for row in rows:
        out.setdefault(row["child"], []).append(row)
    return out


class OnTruth(unittest.TestCase):
    def test_floor_id_is_the_frozen_one(self) -> None:
        self.assertEqual(truth.FLOOR_RECEPTACLE_ID, lean_interventions.FLOOR_RECEPTACLE_ID)

    def test_null_episode(self) -> None:
        out = on(TABLE, [], None)
        rows = by_child(out["rows"])
        self.assertEqual([(r["parent"], r["kind"], r["from_frame"], r["until_frame"]) for r in rows[MUG]],
                         [(SHELF, "support", 0, None)])
        self.assertEqual(rows[SHELF][0]["kind"], "floor")
        self.assertIsNone(rows[SHELF][0]["parent"])
        self.assertFalse(rows[SHELF][0]["scored"])
        self.assertNotIn(CHAIR, rows)  # no parent at all: no row
        self.assertEqual(out["counts"]["without_parent"], 1)
        self.assertEqual(out["counts"]["support"], 3)
        self.assertEqual(out["counts"]["floor"], 2)
        self.assertIsNone(out["change_frame"])

    def test_move_opens_the_destination_edge_after_the_window(self) -> None:
        move = {"kind": "move", "object_id": MUG, "source": SHELF, "destination": DESK, "point": [0, 1, 0]}
        out = on(TABLE, [move], [40, 55])
        rows = by_child(out["rows"])[MUG]
        self.assertEqual([(r["parent"], r["from_frame"], r["until_frame"], r["origin"], r["closed_by"]) for r in rows],
                         [(SHELF, 0, 56, "initial", "move"), (DESK, 56, None, "move", None)])
        self.assertEqual(out["counts"]["source_differs_from_table"], 0)

    def test_remove_and_children_of_a_displaced_parent(self) -> None:
        remove = {"kind": "remove", "object_id": PLATE, "source": DESK, "destination": None}
        out = on(TABLE, [remove], [10, 20])
        rows = by_child(out["rows"])
        self.assertEqual((rows[PLATE][0]["until_frame"], rows[PLATE][0]["closed_by"]), (21, "remove"))
        self.assertEqual((rows[APPLE][0]["until_frame"], rows[APPLE][0]["closed_by"]), (21, "parent_intervened"))
        self.assertEqual(len(rows[APPLE]), 1)
        self.assertEqual(out["counts"]["closed_parent_intervened"], 1)

    def test_unexecuted_rows_are_ignored_and_bad_logs_refused(self) -> None:
        skipped = {"kind": "move", "object_id": MUG, "source": SHELF, "destination": DESK, "executed": False}
        self.assertEqual(on(TABLE, [skipped], [1, 2])["rows"], on(TABLE, [], None)["rows"])
        move = {"kind": "move", "object_id": MUG, "source": SHELF, "destination": DESK}
        with self.assertRaisesRegex(truth.P2TruthError, "interventions_without_window"):
            on(TABLE, [move], None)
        with self.assertRaisesRegex(truth.P2TruthError, "object_intervened_twice"):
            on(TABLE, [move, move], [1, 2])
        with self.assertRaisesRegex(truth.P2TruthError, "intervention_kind_unknown"):
            on(TABLE, [{**move, "kind": "swap"}], [1, 2])

    def test_parents_outside_the_object_table_are_found_in_the_geometry_table(self) -> None:
        # LOG-334: the object table is pickupable objects only; the counter and the dresser are not in it.
        counter, dresser = "CounterTop|3|0", "Dresser|4|1"
        pickupable = table((MUG, counter, [counter, "Floor"]), (PLATE, dresser, [dresser]))
        move = {"kind": "move", "object_id": MUG, "source": counter, "destination": dresser}
        without = on(pickupable, [move], [5, 9])
        self.assertEqual(without["rows"], [])
        self.assertEqual((without["counts"]["parent_not_an_object"], without["counts"]["destination_not_an_object"],
                          without["counts"]["source_differs_from_table"]), (2, 1, 1))
        found = on(pickupable, [move], [5, 9], counter, dresser, "Floor|0")
        self.assertEqual([(r["child"], r["parent"], r["from_frame"], r["until_frame"], r["scored"]) for r in found["rows"]],
                         [(MUG, counter, 0, 10, True), (MUG, dresser, 10, None, True), (PLATE, dresser, 0, None, True)])
        self.assertEqual((found["counts"]["parent_not_an_object"], found["counts"]["destination_not_an_object"],
                          found["counts"]["source_differs_from_table"]), (0, 0, 0))

    def test_objects_must_cover_the_object_table(self) -> None:
        with self.assertRaisesRegex(truth.P2TruthError, "object_table_outside_objects"):
            truth.on_truth(TABLE, [], None, existing=[MUG])

    def test_structural_or_spawned_ends_are_not_scored(self) -> None:
        out = on(table(("Egg|1|EggCracked_0", SHELF, [SHELF]), (SHELF, None, ["Floor"]),
                                   (MUG, SHELF, [SHELF])), [], None)
        scored = {row["child"]: row["scored"] for row in out["rows"] if row["kind"] == "support"}
        self.assertEqual(scored, {"Egg|1|EggCracked_0": False, MUG: True})


class PartTruth(unittest.TestCase):
    def test_part_base(self) -> None:
        self.assertEqual(truth.part_base("Dresser|4|1___2"), "Dresser|4|1")
        self.assertIsNone(truth.part_base("Dresser|4|1"))
        self.assertIsNone(truth.part_base("___2"))
        self.assertIsNone(truth.part_base("Dresser|4|1___"))

    def test_rows_and_check_counts(self) -> None:
        keys = ["Dresser|4|1", "Dresser|4|1___1", "Dresser|4|1___2", "Sink|2|0___0", "wall|1|2", MUG]
        out = truth.part_truth(keys, objects=["Dresser|4|1", "Dresser|4|1___1", MUG])
        self.assertEqual([(r["child"], r["parent"], r["scored"]) for r in out["rows"]],
                         [("Dresser|4|1___1", "Dresser|4|1", True), ("Dresser|4|1___2", "Dresser|4|1", True),
                          ("Sink|2|0___0", "Sink|2|0", False)])
        self.assertEqual(out["counts"]["parts"], 3)
        self.assertEqual(out["counts"]["base_is_an_object"], 2)
        self.assertEqual(out["counts"]["base_missing"], ["Sink|2|0___0"])


class CheckOne(unittest.TestCase):
    def test_destination_consistency(self) -> None:
        boxes = truth.world_boxes([
            {"object_id": DESK, "initial_aabb_center_world_m": [1.0, 0.5, 1.0], "initial_aabb_size_m": [1.0, 1.0, 1.0]},
            {"object_id": SHELF, "initial_aabb_center_world_m": None, "initial_aabb_size_m": None}])
        self.assertEqual(boxes, {DESK: ([0.5, 0.0, 0.5], [1.5, 1.0, 1.5])})
        log = [{"kind": "move", "object_id": MUG, "destination": DESK}, {"kind": "add", "object_id": APPLE, "destination": DESK},
               {"kind": "move", "object_id": PLATE, "destination": DESK}, {"kind": "move", "object_id": CHAIR, "destination": SHELF},
               {"kind": "remove", "object_id": "Bowl|9", "destination": None}]
        out = truth.destination_consistency(
            log, boxes=boxes, positions={MUG: [1.0, 1.2, 1.0], APPLE: [3.0, 1.0, 1.0], PLATE: None}, pad_m=0.25)
        self.assertEqual((out["placements"], out["judged"], out["consistent"]), (4, 2, 1))
        self.assertEqual(out["inconsistent"], [APPLE])
        self.assertEqual(out["not_recorded_again"], [PLATE])
        self.assertEqual(out["destination_without_box"], [CHAIR])
        self.assertEqual(out["share"], 0.5)

    def test_displaced_destination_is_not_judged(self) -> None:
        log = [{"kind": "move", "object_id": MUG, "destination": PLATE}, {"kind": "remove", "object_id": PLATE}]
        out = truth.destination_consistency(log, boxes={PLATE: ([0, 0, 0], [1, 1, 1])}, positions={MUG: [0.5, 0.5, 0.5]},
                                            pad_m=0.25)
        self.assertEqual((out["judged"], out["destination_displaced"], out["share"]), (0, [MUG], None))

    def test_digest_is_stable_and_sensitive(self) -> None:
        a = on(TABLE, [], None)["rows"]
        parts = truth.part_truth(["A|1", "A|1___0"], ["A|1"])["rows"]
        self.assertEqual(truth.table_digest(a, parts), truth.table_digest([dict(r) for r in a], parts))
        changed = [dict(r) for r in a]
        changed[0]["until_frame"] = 3
        self.assertNotEqual(truth.table_digest(a, parts), truth.table_digest(changed, parts))

    def test_types_and_rug_like(self) -> None:
        types = truth.type_counts(["Rug|1", "FloorMat|2", "Tomato|3", "Tomato|4", "Carpet|5|1"])
        self.assertEqual(types, {"Carpet": 1, "FloorMat": 1, "Rug": 1, "Tomato": 2})
        self.assertEqual(truth.rug_like_types(types, ["rug", "carpet", "mat"]), {"Carpet": 1, "FloorMat": 1, "Rug": 1})


if __name__ == "__main__":
    unittest.main()
