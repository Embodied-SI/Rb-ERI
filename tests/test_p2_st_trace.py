"""ST stage trace (exploratory): the mask classes, the mask pairs and the record classes on hand-made frames."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from identity_revision import p2_st_trace as st  # noqa: E402

CABINET, MUG, LAMP, FLOOR, WALL = "Cabinet|1|1", "Mug|1|2", "Lamp|1|3", "room|3", "wall|1|0.00|0.00|1.00|0.00"
OBJECTS = {1: CABINET, 2: MUG, 3: LAMP, 4: FLOOR, 5: WALL}


def box(r0: int, r1: int, c0: int, c1: int, shape: tuple[int, int] = (20, 20)) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    out[r0:r1, c0:c1] = True
    return out


def scene() -> tuple[np.ndarray, np.ndarray, list[str], dict[str, str | None]]:
    """A cabinet (100 px) with a whole mask and a part inside it; a mug (40 px) with no mask, 30 of its pixels inside
    a floor mask; a lamp (25 px) with one mask on 10 of its pixels; a wall (40 px) with two apart masks."""

    image = np.zeros((20, 20), dtype=np.int32)
    image[0:10, 0:10] = 1                    # cabinet
    image[12:16, 0:10] = 2                   # mug
    image[0:5, 12:17] = 3                    # lamp
    image[16:20, 0:20] = 4                   # floor, 80 px
    image[6:10, 10:20] = 5                   # wall, 40 px
    floor_mask = box(16, 20, 0, 20) | box(13, 16, 0, 10)   # 80 floor + 30 mug
    masks = np.stack([box(0, 10, 0, 10), box(0, 5, 0, 6), floor_mask, box(0, 2, 12, 17),
                      box(6, 10, 10, 14), box(6, 10, 16, 20)])
    ids = [f"fragment:{n:04d}" for n in range(6)]
    labels = dict(zip(ids, [CABINET, CABINET, FLOOR, LAMP, WALL, WALL]))
    return image, masks, ids, labels


class MaskStage(unittest.TestCase):
    def setUp(self) -> None:
        image, masks, ids, labels = scene()
        kid, keys = st.key_image(image, OBJECTS)
        self.rows = {row["key"]: row for row in st.frame_objects(masks=masks, fragment_ids=ids, labels=labels, kid=kid,
                                                                 keys=keys, min_visible=20)}
        self.pairs = st.frame_pairs(frame_digest="d", fragment_ids=ids, masks=masks, labels=labels,
                                    descriptors={f: [1.0, float(n)] for n, f in enumerate(ids)})

    def test_classes(self) -> None:
        cabinet, mug, lamp, wall, floor = (self.rows[k] for k in (CABINET, MUG, LAMP, WALL, FLOOR))
        self.assertEqual((cabinet["mask_class"], cabinet["kind"], cabinet["has_whole"]), ("pieces", "part_in_whole", True))
        self.assertEqual((mug["mask_class"], mug["absorber"], mug["absorber_label"]), ("absorbed", "floor", FLOOR))
        self.assertAlmostEqual(mug["largest_share"], 0.75)
        self.assertEqual((lamp["mask_class"], lamp["best_coverage"]), ("partial", 0.4))
        self.assertEqual((wall["mask_class"], wall["kind"], wall["scope"]), ("pieces", "apart", "structural"))
        self.assertAlmostEqual(wall["union_coverage"], 0.8)
        self.assertEqual((floor["mask_class"], floor["scope"]), ("own", "floor"))

    def test_floor_of_visible_pixels(self) -> None:
        image, masks, ids, labels = scene()
        kid, keys = st.key_image(image, OBJECTS)
        rows = st.frame_objects(masks=masks, fragment_ids=ids, labels=labels, kid=kid, keys=keys, min_visible=50)
        self.assertEqual(sorted(row["key"] for row in rows), sorted([CABINET, FLOOR]))

    def test_near_duplicate(self) -> None:
        masks = np.stack([box(0, 10, 0, 10), box(0, 10, 0, 8), box(0, 3, 0, 3)])
        self.assertEqual(st.piece_kind(masks), "near_duplicate")
        self.assertEqual(st.piece_kind(masks[[0, 2]]), "part_in_whole")

    def test_pairs(self) -> None:
        rows = {(p["small"], p["large"]): p for p in self.pairs["pairs"]}
        nested = rows[("fragment:0001", "fragment:0000")]
        self.assertEqual((nested["relation"], nested["class"], nested["ratio"], nested["containment"]),
                         ("nested", "same_object", 0.3, 1.0))
        self.assertFalse(nested["only_small"])
        self.assertEqual(self.pairs["same_label_pairs"], {"object": 1, "floor": 0, "structural": 1})
        # the two wall masks are apart, so the pair is not listed
        self.assertNotIn(("fragment:0004", "fragment:0005"), rows)
        touching = [p for p in self.pairs["pairs"] if p["relation"] == "touching"]
        self.assertTrue(all(p["class"] != "same_object" for p in touching))
        self.assertIsNotNone(nested["cosine"])

    def test_pair_class(self) -> None:
        self.assertEqual(st.pair_class(MUG, CABINET), "object_object")
        self.assertEqual(st.pair_class(MUG, FLOOR), "object_structure")
        self.assertEqual(st.pair_class(WALL, FLOOR), "structure_structure")
        self.assertEqual(st.pair_class(None, MUG), "unlabelled")
        self.assertEqual(st.pair_class(FLOOR, FLOOR), "same_floor")


def tick(n: int, digest: str, operations: list[dict], dedup: list[dict] | None = None) -> dict:
    return {"tick": n, "frame_digest": digest, "operations": operations,
            "post_maintenance": {"dormancy": [], "dedup": dedup or []}}


def op(atom: str, entity: str, fragment: str | None = None) -> dict:
    return {"atom": atom, "entity_id": entity, "fragment_id": fragment}


class RecordStage(unittest.TestCase):
    def test_drift_retract_and_fold(self) -> None:
        labels = {"a|f0": MUG, "a|f1": LAMP, "b|f0": LAMP, "b|f1": LAMP, "c|f0": MUG, "d|f0": CABINET, "d|f1": MUG,
                  "e|f0": None}
        ledger = st.StageLedger(labels)
        self.assertEqual(ledger.record_class(MUG), "none_never_unseen")
        ledger.apply(tick(1, "a", [op("BIRTH", "e1", "f0"), op("BIRTH", "e2", "f1")]), recall={})
        self.assertEqual((ledger.record_class(MUG), ledger.record_class(LAMP)), ("one", "one"))
        # two lamp masks bind into the mug's record: the mug loses its only carrier by drift
        outcomes = ledger.fragment_outcomes("b", [op("BIND", "e1", "f0"), op("BIND", "e2", "f1")], ["f0", "f1"])
        self.assertEqual([outcomes[f]["outcome"] for f in ("f0", "f1")], ["bind_other", "bind_primary"])
        ledger.apply(tick(2, "b", [op("BIND", "e1", "f0"), op("BIND", "e2", "f1")]), recall={})
        self.assertEqual(ledger.record_class(MUG), "none_drift")  # one mug against one lamp: e1 has no majority
        ledger.apply(tick(3, "c", [op("BIRTH", "e3", "f0"), op("RETRACT", "e2")]), recall={"f0": []})
        self.assertEqual((ledger.record_class(MUG), ledger.record_class(LAMP)), ("one", "none_retracted"))
        # the mug's new record is folded into the mixed record: the carrier is lost by the fold
        outcomes = ledger.fragment_outcomes("d", [op("BIRTH", "e4", "f0"), op("BIND", "e3", "f1")], ["f0", "f1"])
        self.assertEqual([outcomes[f]["outcome"] for f in ("f0", "f1")], ["birth_first", "bind_primary"])
        ledger.apply(tick(4, "d", [op("BIRTH", "e4", "f0"), op("BIND", "e3", "f1")],
                          dedup=[{"canonical_entity_id": "e1", "folded_entity_id": "e3"}]), recall={})
        self.assertEqual(ledger.record_class(MUG), "one")  # e1 now holds three mugs against one lamp

    def test_loss_reasons(self) -> None:
        labels = {"a|f0": MUG, "b|f0": LAMP, "b|f1": LAMP, "c|f0": MUG, "c|f1": LAMP, "c|f2": LAMP, "c|f3": LAMP}
        ledger = st.StageLedger(labels)
        ledger.apply(tick(1, "a", [op("BIRTH", "e1", "f0")]), recall={})
        ledger.apply(tick(2, "b", [op("BIND", "e1", "f0"), op("BIND", "e1", "f1")]), recall={})
        self.assertEqual(ledger.record_class(MUG), "none_drift")
        ledger.apply(tick(3, "c", [op("BIRTH", "e2", "f0"), op("BIRTH", "e3", "f1")],
                          dedup=[{"canonical_entity_id": "e3", "folded_entity_id": "e2"}]), recall={"f0": [], "f1": ["e1"]})
        self.assertEqual(ledger.record_class(MUG), "none_fold")
        self.assertEqual(st.outcome_code(["birth_first", "bind_primary"]), "bind_primary+birth_first")
        self.assertEqual(st.outcome_code([]), "no_mask")


if __name__ == "__main__":
    unittest.main()


class Ledger(unittest.TestCase):
    def test_rules_and_floor(self) -> None:
        sys.path.insert(0, str(ROOT / "ops" / "p2"))
        import p2_st

        def pair(cls: str, ratio: float, cos: float, relation: str = "nested", only: bool = False) -> dict:
            return {"class": cls, "relation": relation, "ratio": ratio, "cosine": cos, "only_small": only,
                    "label_small": "Mug|1|2", "label_large": "Cabinet|1|1"}

        even = [pair("same_object", 0.8, 0.95), pair("same_object", 0.2, 0.75), pair("object_object", 0.3, 0.72, only=True),
                pair("object_structure", 0.1, 0.4), pair("same_object", 0.9, 0.9, relation="touching")]
        rules = p2_st.all_rules()
        tallies = {"even": {name: p2_st.new_tally() for name in rules}}
        classes: dict = {"even": {}}
        for item in even:
            p2_st.bump(classes["even"], f"{item['class']}:{item['relation']}")
            for name, rule in rules.items():
                if rule(item):
                    p2_st.add_pair(tallies["even"][name], item)
        out = p2_st.ledger(tallies, classes, {"even": 4, "odd": 0})
        half = out["halves"]["even"]
        self.assertEqual((half["rules"]["nested"]["fixed"], half["rules"]["nested"]["broken"]), (2, 2))
        self.assertEqual(half["rules"]["nested"]["lost_only_mask"], 1)
        self.assertEqual(half["rules"]["nested"]["reach"], 0.5)
        self.assertEqual(half["rules"]["nested_ratio_ge_0.5"]["precision"], 1.0)
        self.assertEqual(half["rules"]["nested"]["broken_type_pairs"], {"Mug>Cabinet": 2})
        self.assertEqual(out["cosine_floor"], 0.8)  # the lowest floor with even-house precision >= 0.9
        self.assertEqual(half["rules"]["nested_cosine"]["fixed"], 1)
        self.assertEqual(out["cosine_floors"], {"nested": 0.8, "overlapping": 0.0, "touching": 0.0})
        both = half["rules"]["all_relations_cosine"]
        self.assertEqual((both["fixed"], both["broken"], both["reach"]), (2, 0, 0.5))
        self.assertEqual(half["pairs_not_apart"], 5)
        self.assertEqual(half["cosine_curves"]["touching"]["0.9"]["fixed"], 1)
        self.assertEqual(half["cosine_curves"]["nested"]["0.8"]["broken"], 0)


class BaseLevel(unittest.TestCase):
    def test_merge_parts(self) -> None:
        image = np.zeros((4, 6), dtype=np.int32)
        image[0:2, 0:3] = 1      # Dresser|1|1
        image[2:4, 0:3] = 2      # Dresser|1|1___1, a drawer
        image[0:4, 4:6] = 3      # Mug|1|2
        kid, keys = st.key_image(image, {1: "Dresser|1|1", 2: "Dresser|1|1___1", 3: MUG})
        merged, bases = st.merge_parts(kid, keys)
        self.assertEqual(bases, ["Dresser|1|1", MUG])
        self.assertEqual(int((merged == 0).sum()), 12)
        self.assertEqual(int((merged == -1).sum()), 4)
        whole = np.zeros((1, 4, 6), dtype=bool)
        whole[0, 0:4, 0:3] = True
        private = st.frame_objects(masks=whole, fragment_ids=["f0"], labels={"f0": None}, kid=kid, keys=keys, min_visible=6)
        base = st.frame_objects(masks=whole, fragment_ids=["f0"], labels={"f0": "Dresser|1|1"}, kid=merged, keys=bases,
                                min_visible=6)
        self.assertEqual({r["key"]: (r["mask_class"], r["absorber"]) for r in private},
                         {"Dresser|1|1": ("absorbed", "unlabelled"), "Dresser|1|1___1": ("absorbed", "unlabelled"),
                          MUG: ("none", None)})
        self.assertEqual({r["key"]: r["mask_class"] for r in base}, {"Dresser|1|1": "own", MUG: "none"})
        self.assertEqual(st.base_of("Dresser|1|1___1"), "Dresser|1|1")
