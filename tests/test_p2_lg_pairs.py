"""L-G pair fields, targets and grouping (``identity_revision.p2_lg_pairs``)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_gr_grouping as gr  # noqa: E402
from identity_revision import p2_lg_pairs as lp  # noqa: E402


def fragment(fid: str, mask: np.ndarray, centroid, lo, hi, vector, valid: float = 1.0) -> dict:
    return {"fragment_id": fid, "pixel_count": int(mask.sum()), "descriptor_vitb14": list(vector), "centroid_m": list(centroid),
            "aabb_min_m": list(lo), "aabb_max_m": list(hi), "depth_valid_ratio": valid}


def scene():
    """6 x 8 frame: a bin (rows 0-2, cols 0-3), its lid inside it (rows 0-0, cols 0-3), a mug apart (rows 4-5, cols 6-7)
    and a box touching the bin on its right (rows 0-2, cols 4-5)."""

    h, w = 6, 8
    bin_ = np.zeros((h, w), bool); bin_[0:3, 0:4] = True
    lid = np.zeros((h, w), bool); lid[0:1, 0:4] = True
    mug = np.zeros((h, w), bool); mug[4:6, 6:8] = True
    box = np.zeros((h, w), bool); box[0:3, 4:6] = True
    depth = np.full((h, w), 2.0, dtype=np.float32)
    depth[0:3, 4:6] = 3.0
    depth[4:6, 6:8] = 1.5
    frags = [fragment("fragment:0000", bin_, (0, 0, 2), (-0.2, 0, 1.8), (0.2, 0.4, 2.2), [1, 0, 0]),
             fragment("fragment:0001", lid, (0, 0.35, 2), (-0.2, 0.3, 1.9), (0.2, 0.4, 2.1), [0.9, 0.1, 0]),
             fragment("fragment:0002", mug, (1.0, 0, 1.5), (0.9, 0, 1.4), (1.1, 0.1, 1.6), [0, 1, 0]),
             fragment("fragment:0003", box, (0.4, 0, 3.0), (0.3, 0, 2.9), (0.5, 0.4, 3.1), [0, 0, 1])]
    masks = np.stack([bin_, lid, mug, box])
    projected = {f["fragment_id"]: f["descriptor_vitb14"] for f in frags}
    return frags, masks, depth, projected


class FramePairsTest(unittest.TestCase):
    def setUp(self):
        self.frags, self.masks, self.depth, self.projected = scene()
        self.out = lp.frame_pairs(self.frags, self.masks, self.depth, self.projected)
        self.row = {pair: dict(zip(lp.FIELDS, x)) for pair, x in zip(self.out["pairs"], self.out["x"])}

    def test_every_pair_once_small_first(self):
        self.assertEqual(len(self.out["pairs"]), 6)
        self.assertEqual(self.out["x"].shape, (6, len(lp.FIELDS)))
        self.assertIn(("fragment:0001", "fragment:0000"), self.row)  # lid (4 px) before bin (12 px)
        self.assertIn(("fragment:0002", "fragment:0000"), self.row)  # mug (4 px) before bin

    def test_relations_match_the_candidates_module(self):
        for (a, b), relation in zip(self.out["pairs"], self.out["relations"]):
            ia, ib = int(a[-4:]), int(b[-4:])
            self.assertEqual(relation, cands.pair_relation(self.masks[ia], self.masks[ib]), (a, b))
        rel = dict(zip(self.out["pairs"], self.out["relations"]))
        self.assertEqual(rel[("fragment:0001", "fragment:0000")], "nested")
        self.assertEqual(rel[("fragment:0003", "fragment:0000")], "touching")
        self.assertEqual(rel[("fragment:0002", "fragment:0000")], "apart")

    def test_nested_fields(self):
        r = self.row[("fragment:0001", "fragment:0000")]
        self.assertEqual(r["rel_nested"], 1.0)
        self.assertAlmostEqual(r["containment"], 1.0)
        self.assertAlmostEqual(r["ratio"], 4 / 12)
        self.assertAlmostEqual(r["iou"], 4 / 12)
        self.assertAlmostEqual(r["union_box_fill"], 1.0)

    def test_touching_fields_see_the_depth_step(self):
        r = self.row[("fragment:0003", "fragment:0000")]  # box 6 px, bin 12 px
        self.assertEqual(r["rel_touching"], 1.0)
        self.assertEqual(r["containment"], 0.0)
        self.assertGreater(r["contact_pixels"], 0)
        self.assertAlmostEqual(r["contact_depth_step_m"], 1.0)
        self.assertAlmostEqual(r["median_depth_gap_m"], 1.0)
        self.assertEqual(r["box_gap_px"], 0.0)

    def test_apart_fields(self):
        r = self.row[("fragment:0002", "fragment:0000")]
        self.assertEqual(r["rel_apart"], 1.0)
        self.assertEqual(r["contact_pixels"], 0.0)
        self.assertEqual(r["contact_depth_step_m"], 0.0)
        self.assertAlmostEqual(r["box_gap_px"], float(np.hypot(1, 2)))  # rows 3 to 3 (1 row), cols 4 and 5 (2 cols)
        self.assertGreater(r["aabb_gap_m"], 0.0)
        self.assertAlmostEqual(r["cosine_vitb14"], 0.0)

    def test_refuses_a_missing_projection(self):
        with self.assertRaises(lp.P2LgPairsError):
            lp.frame_pairs(self.frags, self.masks, self.depth, {"fragment:0000": [1, 0, 0]})

    def test_invalid_depth_gives_zero_gaps(self):
        depth = np.zeros_like(self.depth)
        out = lp.frame_pairs(self.frags, self.masks, depth, self.projected)
        at = lp.FIELDS.index("median_depth_gap_m")
        self.assertTrue(np.all(out["x"][:, at] == 0.0))


class TargetAndGroupingTest(unittest.TestCase):
    def test_target_is_one_in_scope_label(self):
        self.assertEqual(lp.pair_target("Mug|1|2", "Mug|1|2"), 1)
        self.assertEqual(lp.pair_target("Mug|1|2", "Mug|1|3"), 0)
        self.assertEqual(lp.pair_target(None, None), 0)
        self.assertEqual(lp.pair_target("wall|3|1|2|3", "wall|3|1|2|3"), 0)

    def test_average_linkage_groups_and_stops(self):
        ids = ["a", "b", "c", "d"]
        names = [("a", "b"), ("a", "c"), ("a", "d"), ("b", "c"), ("b", "d"), ("c", "d")]
        p = [0.9, 0.6, 0.1, 0.5, 0.0, 0.2]
        # a-b merge (0.9); {a,b}-c mean 0.55 merges; {a,b,c}-d mean (0.1+0.0+0.2)/3 does not
        self.assertEqual(lp.average_linkage(ids, names, p), [["a", "b", "c"]])
        self.assertEqual(lp.average_linkage(ids, names, [0.1] * 6), [])

    def test_average_linkage_does_not_chain_through_one_pair(self):
        ids = ["a", "b", "c"]
        names = [("a", "b"), ("b", "c"), ("a", "c")]
        # single linkage would chain a-b-c; the mean of {a,b}-c is (0.0 + 0.9) / 2 = 0.45 < 0.5
        self.assertEqual(lp.average_linkage(ids, names, [0.95, 0.9, 0.0]), [["a", "b"]])

    def test_counts_and_rates(self):
        names = [("a", "b"), ("a", "c"), ("b", "c")]
        counts = lp.grouped_pair_counts(names, ["nested", "apart", "touching"], [1, 0, 1], [["a", "b"]])
        self.assertEqual(counts["all"], {"pairs": 3, "positives": 2, "grouped": 1, "grouped_positives": 1})
        rates = lp.precision_recall(counts)
        self.assertEqual(rates["all"]["precision"], 1.0)
        self.assertEqual(rates["all"]["recall"], 0.5)
        self.assertIsNone(rates["overlapping"]["precision"])

    def test_group_plan_matches_truth_plan_on_labels(self):
        frags, masks, _, _ = scene()
        ids = [f["fragment_id"] for f in frags]
        labels = {"fragment:0000": "Bin|1|1", "fragment:0001": "Bin|1|1", "fragment:0002": "Mug|1|2",
                  "fragment:0003": "Bin|1|1"}
        truth = gr.truth_plan(ids, masks, labels)
        grouped = gr.group_plan(ids, masks, {"Bin|1|1": ["fragment:0000", "fragment:0001", "fragment:0003"]})
        self.assertEqual(truth, grouped)
        self.assertEqual([d["fragment"] for d in truth["drops"]], ["fragment:0001"])
        self.assertEqual(truth["joins"][0]["members"], ["fragment:0000", "fragment:0003"])

    def test_group_plan_refuses_overlapping_groups(self):
        frags, masks, _, _ = scene()
        ids = [f["fragment_id"] for f in frags]
        with self.assertRaises(gr.P2GroupingError):
            gr.group_plan(ids, masks, {"g0": ["fragment:0000", "fragment:0001"], "g1": ["fragment:0001", "fragment:0002"]})


if __name__ == "__main__":
    unittest.main()
