"""P2-01 core (D-225-P items 2 to 8) on small synthetic fixtures: bins, crop window, floor-free pooling, ring, depth rule,
check E1, pair sampling with its strata (reduced to the frozen ``separation_statistics`` on one bin with gap 1), scores,
AUC, the house-cluster bootstrap and the item-7 pass rule.  CPU only, about a second.
"""
from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_01_core as core  # noqa: E402
from vsmt.l1_entities import (  # noqa: E402
    AI2THOR_CAMERA_AXIS_Z, DINORegionConfig, L1EntityConstructionError, PublicGeometryConfig, pool_dinov2_region_descriptor,
)
from vsmt.lean_frontend_diagnostics import separation_statistics  # noqa: E402

CONFIG = DINORegionConfig(image_height=224, image_width=224, patch_size_pixels=14, patch_token_dimension=8,
                          minimum_total_patch_weight=1.0, unit_norm_validation_tolerance=1e-5)
GEOMETRY = PublicGeometryConfig(depth_convention=AI2THOR_CAMERA_AXIS_Z, minimum_depth_m=0.05, maximum_depth_m=20.0,
                                absolute_minimum_valid_depth_points=32, minimum_valid_depth_fraction=0.25)
CALIBRATION = {"fx": 112.0, "fy": 112.0, "cx": 112.0, "cy": 112.0}
POSE = {"position_m": [0.0, 0.0, 0.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}


def box_mask(top: int, left: int, height: int, width: int) -> np.ndarray:
    mask = np.zeros((224, 224), dtype=bool)
    mask[top:top + height, left:left + width] = True
    return mask


def tokens(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(16, 16, 8)).astype(np.float32)


def region(ref, frame, obj, pixels, *, admitted=None, border=False, depth_ok=True, asset=None, centroid=None):
    admitted = pixels >= 196 if admitted is None else admitted
    return {"ref": ref, "frame": frame, "object": obj, "pixels": pixels, "bin": core.size_bin(pixels), "border": border,
            "depth_ok": depth_ok, "admitted": admitted, "asset_id": asset, "centroid_m": centroid}


class BinsAndCrops(unittest.TestCase):
    def test_size_bins_follow_the_registered_edges(self):
        self.assertIsNone(core.size_bin(31))
        self.assertEqual([core.size_bin(n) for n in (32, 63, 64, 127, 128, 195, 196, 391, 392, 783, 784, 50000)],
                         ["S0", "S0", "S1", "S1", "S2", "S2", "R1", "R1", "R2", "R2", "R3", "R3"])

    def test_crop_window_example_of_the_docstring(self):
        window = core.crop_window(box_mask(100, 50, 9, 7))  # L = 9 -> s = max(27, 28) = 28
        self.assertEqual(window["side"], 28)
        self.assertEqual(window["longer_side"], 9)
        # box centre (104.5, 53.5) -> top floor(104.5 - 14 + 0.5) = 91, left floor(53.5 - 14 + 0.5) = 40
        self.assertEqual((window["top"], window["left"]), (91, 40))

    def test_crop_window_scales_and_shifts_inside_the_frame(self):
        window = core.crop_window(box_mask(0, 210, 20, 14))  # L = 20 -> s = 60, pushed back inside
        self.assertEqual(window["side"], 60)
        self.assertEqual((window["top"], window["left"]), (0, 164))
        whole = core.crop_window(box_mask(10, 10, 75, 3))  # L = 75 -> 3 L = 225 -> the whole frame
        self.assertEqual((whole["side"], whole["top"], whole["left"]), (224, 0, 0))
        self.assertTrue(core.is_full_frame(whole))

    def test_crop_and_resize_bicubic_rgb_and_nearest_mask(self):
        rgb = np.random.default_rng(1).integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
        mask = box_mask(100, 50, 8, 8)
        window = core.crop_window(mask)
        crop_rgb, crop_mask = core.crop_and_resize(rgb, mask, window)
        self.assertEqual(crop_rgb.shape, (224, 224, 3))
        self.assertEqual(crop_rgb.dtype, np.uint8)
        self.assertEqual(int(crop_mask.sum()), 64 * 64)  # 8 px x 8 scale, nearest keeps a square
        full_rgb, full_mask = core.crop_and_resize(rgb, box_mask(0, 0, 80, 80), core.crop_window(box_mask(0, 0, 80, 80)))
        self.assertTrue(np.array_equal(full_rgb, rgb))
        self.assertEqual(int(full_mask.sum()), 6400)

    def test_ring_is_the_square_dilation_minus_the_mask(self):
        single = box_mask(100, 100, 1, 1)
        self.assertEqual(int(core.ring_mask(single).sum()), 80)
        corner = box_mask(0, 0, 1, 1)
        self.assertEqual(int(core.ring_mask(corner).sum()), 24)
        self.assertFalse(bool((core.ring_mask(single) & single).any()))

    def test_border_flag(self):
        self.assertTrue(core.is_border_mask(box_mask(0, 50, 5, 5)))
        self.assertTrue(core.is_border_mask(box_mask(219, 50, 5, 5)))
        self.assertFalse(core.is_border_mask(box_mask(1, 1, 5, 5)))


class Pooling(unittest.TestCase):
    def test_floor_free_pooling_admits_small_masks_and_equals_frozen_above_the_floor(self):
        grid = tokens()
        small = box_mask(30, 30, 5, 2)  # 10 px
        with self.assertRaises(L1EntityConstructionError):
            pool_dinov2_region_descriptor(grid, small, CONFIG)
        vector = core.pool_floor_free(grid, small, CONFIG)
        self.assertAlmostEqual(float(np.linalg.norm(vector.astype(np.float64))), 1.0, places=5)
        large = box_mask(30, 30, 14, 20)  # 280 px
        frozen = np.asarray(pool_dinov2_region_descriptor(grid, large, CONFIG).values, dtype=np.float32)
        self.assertTrue(np.array_equal(core.pool_floor_free(grid, large, CONFIG), frozen))

    def test_crop_pooling_keeps_the_floor(self):
        grid = tokens(2)
        self.assertIsNone(core.pool_crop(grid, box_mask(0, 0, 5, 5), CONFIG))
        self.assertEqual(core.pool_crop(grid, box_mask(0, 0, 14, 14), CONFIG).shape, (8,))

    def test_depth_rule_is_the_frozen_back_projection(self):
        depth = np.full((224, 224), 2.0, dtype=np.float32)
        mask = box_mask(50, 50, 10, 10)  # 100 px -> needs max(32, 25) = 32 valid points
        self.assertTrue(core.passes_depth_rule(mask, depth, CALIBRATION, POSE, GEOMETRY))
        holes = depth.copy()
        holes[50:57, 50:60] = np.nan  # 70 of 100 invalid -> 30 valid < 32
        self.assertFalse(core.passes_depth_rule(mask, holes, CALIBRATION, POSE, GEOMETRY))

    def test_check_e1(self):
        cached = {"0:1": [1.0, 0.0], "0:2": [0.0, 1.0]}
        self.assertTrue(core.check_e1({"0:1": [1.0, 0.0], "0:2": [0.0, 1.0], "0:3": [1.0, 1.0]}, cached)["passed"])
        bad = core.check_e1({"0:1": [1.0, 0.02], "0:2": [0.0, 1.0]}, cached)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["worst_fragment"], "0:1")
        with self.assertRaises(core.P2SeparabilityError):
            core.check_e1({"0:1": [1.0, 0.0]}, cached)

    def test_check_e1_amended_rule(self):
        # cosine of [1, t] with [1, 0] is 1/sqrt(1 + t^2): t = 0.03 -> 0.99955 (between 0.999 and 0.9999), t = 0.05 -> 0.99875.
        cached = {f"0:{i}": [1.0, 0.0] for i in range(400)}
        one_soft = {**cached, "0:0": [1.0, 0.03]}
        result = core.check_e1(one_soft, cached)
        self.assertEqual((result["below_tight"], result["passed_minimum"], result["passed"]), (1, True, True))
        three_soft = {**one_soft, "0:1": [1.0, 0.03], "0:2": [1.0, 0.03]}  # share 397/400 = 0.9925 < 0.995
        result = core.check_e1(three_soft, cached)
        self.assertEqual((result["below_tight"], result["passed_minimum"], result["passed"]), (3, True, False))
        one_hard = {**cached, "0:0": [1.0, 0.05]}
        result = core.check_e1(one_hard, cached)
        self.assertEqual((result["worst_fragment"], result["passed_minimum"], result["passed"]), ("0:0", False, False))

    def test_protocol_restates_the_e1_constants(self):
        protocol = json.loads((PROJECT_ROOT / "configs/p2/p2_01_protocol.json").read_text(encoding="utf-8"))["check_e1"]
        self.assertEqual((protocol["minimum_cosine"], protocol["tight_cosine"], protocol["minimum_tight_share"]),
                         (core.E1_MINIMUM_COSINE, core.E1_TIGHT_COSINE, core.E1_MINIMUM_TIGHT_SHARE))


def frozen_fixture(objects: int = 4, frames: int = 30, seed: int = 3):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(objects, 16))
    regions, cache_frames, vectors = [], [], {}
    for t in range(frames):
        fragments = []
        for o in range(objects):
            if (t + o) % 5 == 0:
                continue  # the object is not seen in this frame
            vector = core.unit(base[o] + 0.6 * rng.normal(size=16))
            ref = f"{t}:{o + 1}"
            vectors[ref] = vector
            regions.append(region(ref, t, f"Obj|{o}", 300))
            fragments.append({"object": f"Obj|{o}", "descriptor": vector.tolist()})
        cache_frames.append({"fragments": fragments})
    return regions, cache_frames, vectors


class Sampling(unittest.TestCase):
    def test_reduces_to_the_frozen_separation_statistics_on_one_bin_with_gap_one(self):
        regions, frames, vectors = frozen_fixture()
        frozen = separation_statistics(frames, frames_per_fragment_cap=3, fragments_per_object_cap=5)
        sampled = core.sample_pairs(regions, rng=random.Random(20260922), minimum_gap=1, frames_cap=3, anchors_cap=5)
        table = {"F": vectors, "C": vectors, "FP": vectors, "CP": vectors}
        ours = [core.score_pair(pair, table, "F")["separation"] for pair in sampled["pairs"]]
        self.assertEqual(len(ours), frozen["pairs"])
        np.testing.assert_allclose(ours, frozen["values"], rtol=0, atol=1e-12)

    def test_gap_twins_near_and_same_frame(self):
        regions = []
        for t in range(0, 40):
            regions.append(region(f"{t}:1", t, "Mug|1", 300, asset="mug_a", centroid=[0.0, 0.0, 0.0]))
            regions.append(region(f"{t}:2", t, "Mug|2", 300, asset="mug_a", centroid=[3.0, 0.0, 0.0]))
            regions.append(region(f"{t}:3", t, "Book|3", 300, asset="book", centroid=[0.3, 0.0, 0.0]))
            regions.append(region(f"{t}:4", t, "Plate|4", 300, asset="plate", centroid=[2.0, 0.0, 0.0]))
            regions.append(region(f"{t}:9", t, "wall|9", 5000, asset="wall"))
        sampled = core.sample_pairs(regions, rng=random.Random(5))
        mug = [p for p in sampled["pairs"] if p["object"] == "Mug|1"]
        self.assertTrue(mug)
        for pair in mug:
            self.assertGreaterEqual(abs(pair["reference_frame"] - pair["anchor_frame"]), core.MINIMUM_FRAME_GAP)
            u = pair["reference_frame"]
            self.assertEqual(pair["positive"], f"{u}:1")
            self.assertEqual(sorted(pair["negatives"]), [f"{u}:3", f"{u}:4"])  # the twin and the wall are not negatives
            self.assertEqual(pair["twin_negatives"], [f"{u}:2"])
            self.assertEqual(pair["near_negatives"], [f"{u}:3"])  # within 0.5 m of the mug
            t = pair["anchor_frame"]
            self.assertEqual(sorted(pair["same_frame_negatives"]), [f"{t}:2", f"{t}:3", f"{t}:4"])
        self.assertFalse([p for p in sampled["pairs"] if p["object"] == "wall|9"])
        per_anchor = {}
        for pair in sampled["pairs"]:
            per_anchor.setdefault((pair["object"], pair["anchor"]), []).append(pair)
        self.assertTrue(all(len(v) <= core.FRAMES_PER_ANCHOR_CAP for v in per_anchor.values()))

    def test_small_anchors_border_population_and_depth_rule(self):
        regions = []
        for t in range(40):
            regions.append(region(f"{t}:1", t, "Cup|1", 300 if t % 2 else 100, border=(t % 4 == 0), depth_ok=(t != 2)))
            regions.append(region(f"{t}:2", t, "Box|2", 300))
        sampled = core.sample_pairs(regions, rng=random.Random(1))
        small = [p for p in sampled["pairs"] if p["object"] == "Cup|1" and p["bin"] == "S1"]
        anchors = {p["anchor_frame"] for p in small}
        self.assertNotIn(2, anchors)  # failed depth rule
        self.assertEqual({p["population"] for p in small if p["anchor_frame"] % 4 == 0}, {"border"})
        self.assertEqual({p["population"] for p in small if p["anchor_frame"] % 4 == 2}, {"primary"})
        for pair in small:
            self.assertEqual(pair["reference_frame"] % 2, 1)  # references are admitted fragments only

    def test_moved_and_small_to_small_strata(self):
        regions = []
        for t in range(60):
            regions.append(region(f"{t}:1", t, "Cup|1", 300))
            regions.append(region(f"{t}:2", t, "Box|2", 300))
            regions.append(region(f"{t}:3", t, "Key|3", 100))
            regions.append(region(f"{t}:4", t, "Pen|4", 120))
        moved = core.sample_pairs(regions, rng=random.Random(2), stratum="moved", moved_after={"Cup|1": 30})
        self.assertTrue(moved["pairs"])
        for pair in moved["pairs"]:
            self.assertEqual(pair["object"], "Cup|1")
            self.assertGreater(pair["anchor_frame"], 30)
            self.assertLessEqual(pair["reference_frame"], 30)
        small = core.sample_pairs(regions, rng=random.Random(2), stratum="small_to_small")
        self.assertEqual({p["object"] for p in small["pairs"]}, {"Key|3", "Pen|4"})
        for pair in small["pairs"]:
            u = pair["reference_frame"]
            other = "4" if pair["object"] == "Key|3" else "3"
            self.assertEqual(pair["negatives"], [f"{u}:{other}"])  # same bin S1, never the admitted Cup/Box

    def test_anchor_cap(self):
        regions = [region(f"{t}:1", t, "Cup|1", 300) for t in range(200)] + [region(f"{t}:2", t, "Box|2", 300) for t in range(200)]
        sampled = core.sample_pairs(regions, rng=random.Random(9))
        cup = {p["anchor"] for p in sampled["pairs"] if p["object"] == "Cup|1"}
        self.assertEqual(len(cup), core.ANCHORS_PER_OBJECT_BIN_CAP)

    def test_derived_seed_is_stable(self):
        self.assertEqual(core.derived_seed(20261205, "ep", "primary"), core.derived_seed(20261205, "ep", "primary"))
        self.assertNotEqual(core.derived_seed(20261205, "ep", "primary"), core.derived_seed(20261205, "ep", "moved"))


class Scores(unittest.TestCase):
    def test_score_pair_and_mixed_scheme(self):
        pair = {"anchor": "a", "positive": "p", "negatives": ["n"], "twin_negatives": ["w"], "near_negatives": ["n"],
                "same_frame_negatives": []}
        f = {"a": np.array([1.0, 0.0]), "p": np.array([0.8, 0.6]), "n": np.array([0.6, 0.8]), "w": np.array([1.0, 0.0])}
        c = {"a": np.array([0.0, 1.0]), "p": np.array([0.6, 0.8]), "n": np.array([1.0, 0.0]), "w": np.array([0.0, 1.0])}
        table = {"F": f, "C": c, "FP": f, "CP": c}
        score = core.score_pair(pair, table, "F")
        self.assertAlmostEqual(score["separation"], 0.2)
        self.assertTrue(score["rank1"])
        self.assertAlmostEqual(score["twin_separation"], -0.2)
        self.assertAlmostEqual(score["near_separation"], 0.2)
        self.assertIsNone(score["same_frame_separation"])
        mixed = core.score_pair(pair, table, "CF")  # C anchor (0, 1) against F references
        self.assertAlmostEqual(mixed["separation"], 0.6 - 0.8)
        del c["n"]
        self.assertIsNone(core.score_pair(pair, table, "C"))

    def test_scheme_vectors_projects_raw_vectors(self):
        out = core.scheme_vectors({"F": {"a": [1.0, 0.0]}, "C": {"a": None, "b": [0.0, 2.0]}},
                                  lambda rows: [[2.0 * v for v in row] for row in rows])
        self.assertEqual(sorted(out["C"]), ["b"])
        self.assertEqual(out["CP"]["b"].tolist(), [0.0, 4.0])

    def test_auc_matches_brute_force(self):
        rng = np.random.default_rng(4)
        pos, neg = rng.normal(size=30).round(1), rng.normal(size=25).round(1)
        brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
        self.assertAlmostEqual(core.auc(pos, neg), float(brute))

    def test_context_leakage(self):
        vectors = {"F": {"a": np.array([1.0, 0.0])}, "C": {"a": np.array([0.0, 1.0])}}
        rings = {"F": {"a": [1.0, 0.0]}, "C": {"a": [1.0, 0.0]}}
        self.assertEqual(core.context_leakage("a", vectors, rings), {"F": 1.0, "C": 0.0})


class Statistics(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_brackets_the_point(self):
        per_house = {f"h{i}": (10, 6 + (i % 3), 4) for i in range(12)}
        one = core.house_bootstrap_rates(per_house, iterations=2000, seed=7)
        two = core.house_bootstrap_rates(per_house, iterations=2000, seed=7)
        self.assertEqual(one, two)
        diff = one["difference"]
        self.assertAlmostEqual(diff["point"], (sum(6 + i % 3 for i in range(12)) - 48) / 120)
        self.assertLessEqual(diff["lower_bound_one_sided"], diff["point"])
        self.assertGreaterEqual(diff["upper_bound_one_sided"], diff["point"])
        flat = core.house_bootstrap_rates({f"h{i}": (10, 7, 5) for i in range(5)}, iterations=500, seed=1)
        self.assertAlmostEqual(flat["difference"]["lower_bound_one_sided"], 0.2)

    def summary(self, *, r=0.80, c=0.78, gain=0.15, lower=0.05, anchors=1500, houses=40, near=0.1, near_anchors=300,
                moved=0.1, moved_anchors=250):
        boot = {"difference": {"lower_bound_one_sided": lower}}
        entry = {"schemes": {"C": {"rank1": c, "anchors": anchors, "houses": houses}},
                 "gain_c_minus_f": {"gain": gain, "bootstrap": boot, "anchors": anchors},
                 "gain_c_minus_f_near": {"gain": near, "anchors": near_anchors, "bootstrap": None}}
        return {"primary": {"primary": {"R1": {"schemes": {"F": {"rank1": r}}}, "S1": entry, "S2": dict(entry)}},
                "moved": {"primary": {"S1": {"gain_c_minus_f": {"gain": moved, "anchors": moved_anchors}},
                                      "S2": {"gain_c_minus_f": {"gain": moved, "anchors": moved_anchors}}}}}

    def test_pass_rule_passes_and_proposes_the_lowest_floor(self):
        result = core.pass_rule(self.summary(), extended=False)
        self.assertEqual(result["passing_bins"], ["S1", "S2"])
        self.assertEqual(result["decision"]["floor_px"], 64)

    def test_pass_rule_conditions(self):
        self.assertFalse(core.pass_rule(self.summary(c=0.74), extended=False)["bins"]["S1"]["conditions"]["i"])
        self.assertTrue(core.pass_rule(self.summary(c=0.75), extended=False)["bins"]["S1"]["conditions"]["i"])
        self.assertFalse(core.pass_rule(self.summary(gain=0.09), extended=False)["bins"]["S1"]["passed"])
        self.assertFalse(core.pass_rule(self.summary(lower=0.0), extended=False)["bins"]["S1"]["passed"])
        self.assertFalse(core.pass_rule(self.summary(near=-0.01), extended=False)["bins"]["S1"]["passed"])
        # a stratum below 200 anchors is not evaluable and does not block
        loose = core.pass_rule(self.summary(near=-0.5, near_anchors=150, moved=-0.5, moved_anchors=10), extended=False)
        self.assertTrue(loose["bins"]["S1"]["passed"])
        self.assertFalse(loose["bins"]["S1"]["strata"]["N"]["evaluable"])

    def test_pass_rule_extension_and_drop(self):
        thin = core.pass_rule(self.summary(anchors=900), extended=False)
        self.assertEqual(thin["decision"]["outcome"], "extend_sample_once")
        after = core.pass_rule(self.summary(anchors=900), extended=True)
        self.assertEqual(after["decision"]["outcome"], "drop_scope_a")
        self.assertEqual(after["bins"]["S1"]["reason"], "not_evaluable_after_extension")
        few_houses = core.pass_rule(self.summary(houses=29), extended=False)
        self.assertFalse(few_houses["bins"]["S2"]["evaluable"])
        failed = core.pass_rule(self.summary(gain=0.01), extended=False)
        self.assertEqual(failed["decision"]["outcome"], "drop_scope_a")

    def test_summarise_rows_and_gain(self):
        rows = []
        for h in range(4):
            for k in range(10):
                f_ok, c_ok = k < 5, k < 8
                rows.append({"house": f"h{h}", "stratum": "primary", "population": "primary", "bin": "S1", "object": "o",
                             "anchor": f"a{k}", "anchor_frame": k, "reference_frame": k + 10,
                             "scores": {s: {"rank1": (c_ok if s in ("C", "CP", "CF") else f_ok), "positive": 0.5,
                                            "strongest_negative": 0.4, "separation": 0.1, "near_separation": None,
                                            "twin_separation": None, "same_frame_separation": None} for s in core.SCHEMES}})
        summary = core.summarise_rows(rows, iterations=200, seed=3)
        entry = summary["primary"]["primary"]["S1"]
        self.assertAlmostEqual(entry["gain_c_minus_f"]["gain"], 0.3)
        self.assertEqual(entry["schemes"]["C"]["anchors"], 40)
        self.assertEqual(entry["schemes"]["C"]["houses"], 4)
        self.assertIsNone(entry["gain_c_minus_f_near"])

    def test_descriptive_counts(self):
        out = core.descriptive_counts({"Cup|1": 150, "Box|2": 400, "wall|3": 20}, {"S0": 3, "R1": 2})
        self.assertEqual((out["in_scope_objects"], out["in_scope_objects_never_admitted"]), (2, 1))

    def test_protocol_validation(self):
        good = core.protocol_constants()
        self.assertEqual(core.validate_protocol(good)["schema_version"], core.SCHEMA_VERSION)
        bad = dict(good, pairs={**good["pairs"], "minimum_frame_gap": 5})
        with self.assertRaises(core.P2SeparabilityError):
            core.validate_protocol(bad)


if __name__ == "__main__":
    unittest.main()
