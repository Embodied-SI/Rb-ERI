"""P2-04-0 inventory counts (pieces, whole coverage, structural records) on hand-made frames.  No file is read."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_04_inventory as inventory  # noqa: E402

DRESSER, MUG, ROOM, WALL = "Dresser|4|1", "Mug|1", "room|3", "wall|3|1"
D1 = "d" * 64


def log(digest: str, *ops: tuple) -> dict:
    return {"frame_digest": digest, "operations": [{"atom": atom, "fragment_id": fid, "entity_id": entity}
                                                    for atom, fid, entity in ops]}


def keys(digest: str, **labels: str | None) -> dict:
    return {f"{digest}|{fid}": label for fid, label in labels.items()}


class Pieces(unittest.TestCase):
    def test_docstring_example(self) -> None:
        labels = keys(D1, f0=DRESSER, f1=DRESSER, f2=MUG, f3=ROOM, f4=ROOM)
        record = log(D1, ("BIND", "f0", "e1"), ("BIRTH", "f1", "e2"), ("BIND", "f2", "e3"), ("BIND", "f3", "e4"),
                     ("BIRTH", "f4", "e5"), ("RETRACT", None, "e9"))
        self.assertEqual(inventory.frame_pieces(record, labels), {"committed_pieces": [DRESSER], "piece_records": [DRESSER]})

    def test_uncommitted_fragment_is_not_a_piece_record(self) -> None:
        labels = keys(D1, f0=DRESSER, f1=DRESSER)
        self.assertEqual(inventory.frame_pieces(log(D1, ("BIND", "f0", "e1")), labels),
                         {"committed_pieces": [], "piece_records": []})


class Whole(unittest.TestCase):
    def test_whole_is_judged_on_the_visible_pixels(self) -> None:
        instances = {"f0": {"overlap": {DRESSER: 0.9}, "pixel_count": 1000}, "f1": {"overlap": {DRESSER: 1.0}, "pixel_count": 60},
                     "f2": {"overlap": {MUG: 1.0}, "pixel_count": 300}, "f3": {"overlap": {MUG: 1.0}, "pixel_count": 200},
                     "f4": {"overlap": {ROOM: 1.0}, "pixel_count": 500}, "f5": {"overlap": {ROOM: 1.0}, "pixel_count": 500}}
        labels = {"f0": DRESSER, "f1": DRESSER, "f2": MUG, "f3": MUG, "f4": ROOM, "f5": ROOM}
        out = inventory.whole_coverage(instances, labels, {DRESSER: 1000, MUG: 600}, min_share=0.9)
        self.assertEqual(out["groups"], {DRESSER: True, MUG: False})
        self.assertEqual(out["without_visibility"], [])
        self.assertEqual(inventory.whole_coverage(instances, labels, {MUG: 600}, min_share=0.9)["without_visibility"], [DRESSER])

    def test_a_fragment_of_another_label_can_be_the_whole(self) -> None:
        instances = {"f0": {"overlap": {MUG: 1.0}, "pixel_count": 100}, "f1": {"overlap": {MUG: 1.0}, "pixel_count": 100},
                     "f2": {"overlap": {MUG: 0.4, DRESSER: 0.3}, "pixel_count": 500}}
        out = inventory.whole_coverage(instances, {"f0": MUG, "f1": MUG, "f2": None}, {MUG: 200}, min_share=0.9)
        self.assertEqual(out["groups"], {MUG: True})


class Structural(unittest.TestCase):
    def test_records_per_structural_instance(self) -> None:
        majority = {"e1": ROOM, "e2": ROOM, "e3": "room|4", "e4": WALL, "e5": MUG, "e6": None,
                    **{f"w{n}": "wall|9|9" for n in range(7)}}
        out = inventory.structural_records(majority)
        self.assertEqual(out["room"], {"instances": 2, "records": 3,
                                       "records_per_instance": {"1": 1, "2": 1, "3": 0, "4-5": 0, "6+": 0}})
        self.assertEqual(out["wall"]["records_per_instance"], {"1": 1, "2": 0, "3": 0, "4-5": 0, "6+": 1})
        total = inventory.add_structural({}, out)
        total = inventory.add_structural(total, out)
        self.assertEqual((total["room"]["instances"], total["room"]["records_per_instance"]["2"]), (4, 2))


class Episode(unittest.TestCase):
    def test_summary_over_two_frames(self) -> None:
        d2 = "e" * 64
        labels = {**keys(D1, f0=DRESSER, f1=DRESSER), **keys(d2, f0=DRESSER, f1=DRESSER)}
        run = inventory.Inventory(whole_min_share=0.9)
        first = {"f0": {"overlap": {DRESSER: 1.0}, "pixel_count": 950}, "f1": {"overlap": {DRESSER: 1.0}, "pixel_count": 50}}
        second = {"f0": {"overlap": {DRESSER: 1.0}, "pixel_count": 500}, "f1": {"overlap": {DRESSER: 1.0}, "pixel_count": 500}}
        run.frame(log_record=log(D1, ("BIND", "f0", "e1"), ("BIRTH", "f1", "e2")), labels=labels, instances=first,
                  visibility={DRESSER: 1000})
        run.frame(log_record=log(d2, ("BIND", "f0", "e1"), ("BIND", "f1", "e1")), labels=labels, instances=second,
                  visibility={DRESSER: 1000})
        out = run.summary({"e1": DRESSER, "e2": DRESSER, "e3": ROOM})
        self.assertEqual(out["pieces"], {"instances_with_committed_pieces": 1, "instances_with_piece_records": 1,
                                         "frames_with_piece_records": 1})
        self.assertEqual((out["whole_coverage"]["groups"], out["whole_coverage"]["groups_with_whole"]), (2, 1))
        self.assertEqual((out["whole_coverage"]["instances"], out["whole_coverage"]["instances_with_whole"]), (1, 1))
        self.assertEqual(out["structural_records"]["room"]["records"], 1)
        self.assertEqual(out["frames"], 2)


if __name__ == "__main__":
    unittest.main()
