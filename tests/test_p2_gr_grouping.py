"""GR grouping on hand-made frames: the R-G and O-G plans and the grouped frame.  CPU only, a few seconds.

The fixture is one 224 x 224 frame built with the frozen ``build_fragment`` / ``build_frame`` as the S1-03 builder
does: a bin (60 x 40 px) with its lid as a second mask inside it, a box cut into two faces that touch, a pillow whose
mask lies inside the bed's, and a wall.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from identity_revision import p2_03_admission as adm  # noqa: E402
from identity_revision import p2_gr_grouping as gr  # noqa: E402
from vsmt import lean_frontend_cache as fc  # noqa: E402
from vsmt.l1_entities import AI2THOR_CAMERA_AXIS_Z, PublicGeometryConfig  # noqa: E402

GEOMETRY = PublicGeometryConfig(depth_convention=AI2THOR_CAMERA_AXIS_Z, minimum_depth_m=0.05, maximum_depth_m=20.0,
                                absolute_minimum_valid_depth_points=32, minimum_valid_depth_fraction=0.25)
CALIBRATION = {"fx": 112.0, "fy": 112.0, "cx": 112.0, "cy": 112.0}
POSE = {"position_m": [0.5, 0.9, -1.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}
ASSETS = {"vits14": "a" * 64, "vitb14": "b" * 64}
DEPTH = np.full((224, 224), 2.0, dtype=np.float32)
BIN, BOX, BED, PILLOW, WALL = "GarbageCan|2|1", "Box|2|2", "Bed|2|3", "Pillow|2|4", "wall|2|0.00|0.00|1.00|0.00"


def box(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    out = np.zeros((224, 224), dtype=bool)
    out[r0:r1, c0:c1] = True
    return out


#: name -> (mask, private label)
SCENE = {
    "bin": (box(10, 70, 10, 50), BIN),            # 2,400 px
    "lid": (box(10, 25, 10, 50), BIN),            # 600 px, inside the bin's mask (ratio 0.25)
    "face_a": (box(100, 130, 10, 40), BOX),       # 900 px
    "face_b": (box(100, 130, 40, 60), BOX),       # 600 px, touches face_a
    "bed": (box(150, 210, 100, 200), BED),        # 6,000 px
    "pillow": (box(155, 175, 105, 130), PILLOW),  # 500 px, inside the bed's mask (ratio 0.083)
    "wall": (box(10, 90, 120, 200), WALL),        # 6,400 px
}


def unit(seed: int, dim: int) -> list[float]:
    vector = np.random.default_rng(seed).normal(size=dim)
    return [float(v) for v in vector / np.linalg.norm(vector)]


def frozen_frame(names: list[str]) -> tuple[dict, np.ndarray, dict[str, str]]:
    """The frozen builder's frame for the named masks, its mask stack and name -> fragment ID."""

    proposals = [adm.anonymous_mask(SCENE[name][0], n) for n, name in enumerate(names)]
    by_digest = {p.mask_sha256: name for p, name in zip(proposals, names)}
    admitted = fc.admit_proposals(proposals)
    rows = [fc.build_fragment(ordinal=n, mask=mask, depth_m=DEPTH, calibration=CALIBRATION, pose=POSE,
                              geometry_config=GEOMETRY,
                              descriptors={"vits14": unit(n, 384), "vitb14": unit(n + 1000, 768)})
            for n, mask in enumerate(admitted)]
    frame = fc.build_frame(tick=1, frame_digest="c" * 64, camera_position_m=POSE["position_m"],
                           camera_forward=[0.0, 0.0, 1.0], fragments=rows, surfaces=[], free_space=[], visibility=[],
                           frontend_config_sha256=fc.D223_FRONTEND_CONFIG_SHA256, descriptor_asset_sha256s=ASSETS)
    frame = json.loads(json.dumps(frame))  # what a reader gets back from the gzip JSON file
    ids = {by_digest[mask.mask_sha256]: f"fragment:{n:04d}" for n, mask in enumerate(admitted)}
    return frame, np.stack([mask.as_array() for mask in admitted]), ids


def projected(ids: dict[str, str], alike: tuple[tuple[str, str], ...] = ()) -> dict[str, list[float]]:
    """One orthogonal descriptor per mask; the pairs in ``alike`` get the same one (cosine 1)."""

    out = {}
    for n, name in enumerate(sorted(ids)):
        vector = [0.0] * 16
        vector[n] = 1.0
        out[ids[name]] = vector
    for a, b in alike:
        out[ids[a]] = list(out[ids[b]])
    return out


def group(frame: dict, masks: np.ndarray, plan: dict, depth: np.ndarray = DEPTH) -> tuple[dict, list, dict]:
    return gr.grouped_frame(frame, masks, plan, descriptor_asset_sha256s=ASSETS, depth_m=depth, calibration=CALIBRATION,
                            pose=POSE, geometry_config=GEOMETRY)


class RulePlan(unittest.TestCase):
    def setUp(self) -> None:
        self.frame, self.masks, self.ids = frozen_frame(list(SCENE))
        self.order = [row["fragment_id"] for row in self.frame["fragments"]]

    def test_a_nested_mask_that_looks_like_its_container_is_removed(self):
        plan = gr.rule_plan(self.order, self.masks, projected(self.ids, alike=(("lid", "bin"),)))
        self.assertEqual([(d["fragment"], d["into"], d["why"]) for d in plan["drops"]],
                         [(self.ids["lid"], self.ids["bin"], "cosine")])
        self.assertAlmostEqual(plan["drops"][0]["ratio"], 0.25)
        self.assertEqual(plan["joins"], [])

    def test_a_nested_mask_that_looks_different_stays(self):
        # the pillow lies in the bed's mask and the lid in the bin's; with unlike descriptors neither is removed
        plan = gr.rule_plan(self.order, self.masks, projected(self.ids))
        self.assertEqual(plan["drops"], [])

    def test_touching_masks_are_never_removed(self):
        plan = gr.rule_plan(self.order, self.masks, projected(self.ids, alike=(("face_a", "face_b"),)))
        self.assertEqual(plan["drops"], [])

    def test_a_near_duplicate_is_removed_whatever_it_looks_like(self):
        masks = np.stack([box(10, 70, 10, 50), box(10, 70, 10, 40), box(100, 130, 100, 130)])  # 2,400, 1,800, 900 px
        ids = ["fragment:0000", "fragment:0001", "fragment:0002"]
        plan = gr.rule_plan(ids, masks, {f: [float(n == k) for k in range(3)] for n, f in enumerate(ids)})
        self.assertEqual([(d["fragment"], d["into"], d["why"]) for d in plan["drops"]],
                         [("fragment:0001", "fragment:0000", "ratio")])

    def test_a_chain_ends_in_the_mask_that_stays(self):
        masks = np.stack([box(10, 110, 10, 110), box(10, 80, 10, 80), box(10, 60, 10, 60)])  # 10,000, 4,900, 2,500 px
        ids = ["fragment:0000", "fragment:0001", "fragment:0002"]
        plan = gr.rule_plan(ids, masks, {f: [1.0, 0.0] for f in ids})
        self.assertEqual({d["fragment"]: d["into"] for d in plan["drops"]},
                         {"fragment:0001": "fragment:0000", "fragment:0002": "fragment:0000"})
        gr.check_plan(plan, ids)

    def test_a_vector_without_length_meets_no_cosine_floor(self):
        descriptors = projected(self.ids, alike=(("lid", "bin"),))
        descriptors[self.ids["lid"]] = [0.0] * 16
        self.assertEqual(gr.rule_plan(self.order, self.masks, descriptors)["drops"], [])


class TruthPlan(unittest.TestCase):
    def setUp(self) -> None:
        self.frame, self.masks, self.ids = frozen_frame(list(SCENE))
        self.order = [row["fragment_id"] for row in self.frame["fragments"]]
        self.labels = {self.ids[name]: label for name, (_, label) in SCENE.items()}

    def test_nested_pieces_are_removed_and_separate_pieces_joined(self):
        plan = gr.truth_plan(self.order, self.masks, self.labels)
        self.assertEqual([(d["fragment"], d["into"], d["why"], d["label"]) for d in plan["drops"]],
                         [(self.ids["lid"], self.ids["bin"], "nested_same_label", BIN)])
        self.assertEqual(plan["joins"], [{"label": BOX, "members": [self.ids["face_a"], self.ids["face_b"]],
                                          "pixels": [900, 600]}])
        gr.check_plan(plan, self.order)

    def test_masks_of_different_objects_are_untouched(self):
        plan = gr.truth_plan(self.order, self.masks, self.labels)
        touched = {d["fragment"] for d in plan["drops"]} | {f for j in plan["joins"] for f in j["members"]}
        self.assertFalse({self.ids["pillow"], self.ids["bed"], self.ids["wall"]} & touched)

    def test_structural_and_unlabelled_masks_are_untouched(self):
        labels = dict(self.labels)
        labels[self.ids["face_a"]] = labels[self.ids["face_b"]] = WALL
        labels[self.ids["lid"]] = labels[self.ids["bin"]] = None
        plan = gr.truth_plan(self.order, self.masks, labels)
        self.assertEqual(plan, {"drops": [], "joins": []})

    def test_a_piece_nested_in_a_removed_piece_is_tested_against_the_ones_that_stay(self):
        # whole (10,000 px), a part inside it (2,500 px), and a piece apart (900 px): one drop, one join of two
        masks = np.stack([box(10, 110, 10, 110), box(10, 60, 10, 60), box(150, 180, 150, 180)])
        ids = ["fragment:0000", "fragment:0001", "fragment:0002"]
        plan = gr.truth_plan(ids, masks, {f: BIN for f in ids})
        self.assertEqual([d["fragment"] for d in plan["drops"]], ["fragment:0001"])
        self.assertEqual(plan["joins"][0]["members"], ["fragment:0000", "fragment:0002"])


class GroupedFrame(unittest.TestCase):
    def setUp(self) -> None:
        self.frame, self.masks, self.ids = frozen_frame(list(SCENE))
        self.order = [row["fragment_id"] for row in self.frame["fragments"]]
        self.labels = {self.ids[name]: label for name, (_, label) in SCENE.items()}
        self.by_id = {row["fragment_id"]: row for row in self.frame["fragments"]}

    def test_an_empty_plan_gives_back_the_frame(self):
        out, masks, sources = group(self.frame, self.masks, {"drops": [], "joins": []})
        self.assertEqual(json.loads(json.dumps(out)), self.frame)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(masks, self.masks)))
        self.assertEqual(sources["fragments"], {f: {"kind": "kept", "source": f} for f in self.order})

    def test_a_removed_mask_leaves_the_other_records_as_they_were(self):
        plan = gr.rule_plan(self.order, self.masks, projected(self.ids, alike=(("lid", "bin"),)))
        out, masks, sources = group(self.frame, self.masks, plan, depth=None)
        self.assertEqual(len(out["fragments"]), len(self.order) - 1)
        self.assertEqual(sources["dropped"], {self.ids["lid"]: self.ids["bin"]})
        fc.verify_frame_seal(out, frontend_config_sha256=fc.D223_FRONTEND_CONFIG_SHA256, descriptor_asset_sha256s=ASSETS)
        self.assertEqual([row["fragment_id"] for row in out["fragments"]],
                         [f"fragment:{n:04d}" for n in range(len(out["fragments"]))])
        digests = [row["mask_sha256"] for row in out["fragments"]]
        self.assertEqual(digests, sorted(digests))
        for n, row in enumerate(out["fragments"]):
            source = self.by_id[sources["fragments"][row["fragment_id"]]["source"]]
            self.assertEqual({k: v for k, v in row.items() if k != "fragment_id"},
                             {k: v for k, v in source.items() if k != "fragment_id"})
            self.assertEqual(fc.mask_sha256_of(masks[n]), row["mask_sha256"])
        self.assertEqual(gr.plan_counts(plan, sources), {"drops": 1, "joins": 0, "joins_failed": 0, "masks_joined": 0,
                                                        "frames_changed": 1, "drops_cosine": 1})

    def test_joined_pieces_become_one_fragment_on_their_union(self):
        plan = gr.truth_plan(self.order, self.masks, self.labels)
        out, masks, sources = group(self.frame, self.masks, plan)
        self.assertEqual(len(out["fragments"]), len(self.order) - 2)  # the lid removed, two faces joined into one
        fc.verify_frame_seal(out, frontend_config_sha256=fc.D223_FRONTEND_CONFIG_SHA256, descriptor_asset_sha256s=ASSETS)
        joined = [f for f, s in sources["fragments"].items() if s["kind"] == "joined"]
        self.assertEqual(len(joined), 1)
        self.assertEqual(sources["fragments"][joined[0]], {"kind": "joined", "label": BOX,
                                                           "members": [self.ids["face_a"], self.ids["face_b"]]})
        row = next(r for r in out["fragments"] if r["fragment_id"] == joined[0])
        n = [r["fragment_id"] for r in out["fragments"]].index(joined[0])
        union = np.logical_or(SCENE["face_a"][0], SCENE["face_b"][0])
        self.assertTrue(np.array_equal(masks[n], union))
        self.assertEqual((row["pixel_count"], row["mask_sha256"]), (1500, fc.mask_sha256_of(union)))
        a, b = self.by_id[self.ids["face_a"]], self.by_id[self.ids["face_b"]]
        for name in fc.DESCRIPTOR_SETS:
            mean = 900 * np.asarray(a[f"descriptor_{name}"]) + 600 * np.asarray(b[f"descriptor_{name}"])
            np.testing.assert_allclose(row[f"descriptor_{name}"], mean / np.linalg.norm(mean), atol=1e-12)
        low = np.minimum(a["aabb_min_m"], b["aabb_min_m"])
        high = np.maximum(a["aabb_max_m"], b["aabb_max_m"])
        np.testing.assert_allclose(row["aabb_min_m"], low, atol=1e-6)
        np.testing.assert_allclose(row["aabb_max_m"], high, atol=1e-6)
        self.assertEqual(gr.plan_counts(plan, sources), {"drops": 1, "joins": 1, "joins_failed": 0, "masks_joined": 2,
                                                        "frames_changed": 1, "drops_nested_same_label": 1})

    def test_a_union_without_depth_support_is_not_joined(self):
        plan = {"drops": [], "joins": [{"label": BOX, "members": [self.ids["face_a"], self.ids["face_b"]],
                                        "pixels": [900, 600]}]}
        depth = DEPTH.copy()
        depth[100:130, 10:60] = 0.0  # no valid depth under the two faces
        out, _, sources = group(self.frame, self.masks, plan, depth=depth)
        self.assertEqual(json.loads(json.dumps(out)), self.frame)
        self.assertEqual(sources["joins_failed"], [{"label": BOX, "members": [self.ids["face_a"], self.ids["face_b"]],
                                                    "reason": gr.DEPTH_REFUSAL}])
        self.assertEqual(gr.plan_counts(plan, sources)["joins_failed"], 1)

    def test_a_join_without_the_geometry_inputs_is_refused(self):
        plan = gr.truth_plan(self.order, self.masks, self.labels)
        with self.assertRaisesRegex(gr.P2GroupingError, "join_needs_the_geometry_inputs"):
            group(self.frame, self.masks, plan, depth=None)

    def test_masks_that_are_not_the_frames_are_refused(self):
        masks = self.masks.copy()
        masks[0, 0, 0] = not masks[0, 0, 0]
        with self.assertRaisesRegex(gr.P2GroupingError, "mask_digest_differs"):
            group(self.frame, masks, {"drops": [], "joins": []})


class Plans(unittest.TestCase):
    def test_a_plan_that_names_a_fragment_twice_or_drops_into_a_removed_one_is_refused(self):
        ids = ["fragment:0000", "fragment:0001", "fragment:0002"]
        drop = {"fragment": "fragment:0001", "into": "fragment:0000", "why": "ratio"}
        with self.assertRaisesRegex(gr.P2GroupingError, "plan_names_a_fragment_twice"):
            gr.check_plan({"drops": [drop, drop], "joins": []}, ids)
        with self.assertRaisesRegex(gr.P2GroupingError, "plan_removes_a_joined_fragment"):
            gr.check_plan({"drops": [drop], "joins": [{"members": ["fragment:0001", "fragment:0002"]}]}, ids)
        with self.assertRaisesRegex(gr.P2GroupingError, "plan_drops_into_a_removed_fragment"):
            gr.check_plan({"drops": [drop, {"fragment": "fragment:0000", "into": "fragment:0001", "why": "ratio"}],
                           "joins": []}, ids)
        with self.assertRaisesRegex(gr.P2GroupingError, "plan_names_an_unknown_fragment"):
            gr.check_plan({"drops": [{"fragment": "fragment:0009", "into": "fragment:0000", "why": "ratio"}],
                           "joins": []}, ids)

    def test_the_joined_descriptor_is_the_weighted_mean_at_unit_length(self):
        out = gr.joined_descriptor([[1.0, 0.0], [0.0, 1.0]], [3, 1])
        np.testing.assert_allclose(out, np.asarray([3.0, 1.0]) / np.sqrt(10.0))
        with self.assertRaisesRegex(gr.P2GroupingError, "joined_descriptor_has_no_length"):
            gr.joined_descriptor([[1.0, 0.0], [-1.0, 0.0]], [1, 1])


if __name__ == "__main__":
    unittest.main()
