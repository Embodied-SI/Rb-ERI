"""P2-03a admission core (D-225-P3 items 2 and 4) on synthetic frames: regions, small descriptors, the MS frame, strip,
mechanism checks M1 and M3, and the MS seal.  CPU only, a few seconds.

The fixture is one 224 x 224 frame with a sofa (2,500 px) and a wall (3,136 px) that the frozen front end admits, a
mug (100 px) and a pen (81 px) between the floors, and a crumb (25 px) below 64 px.  The frozen frame is built with
the frozen ``build_fragment`` / ``build_frame`` exactly as the S1-03 builder does.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_01_core as core  # noqa: E402
from identity_revision import p2_01_episode as ep  # noqa: E402
from identity_revision import p2_03_admission as adm  # noqa: E402
from vsmt import lean_frontend_cache as fc  # noqa: E402
from vsmt.l1_entities import AI2THOR_CAMERA_AXIS_Z, DINORegionConfig, PublicGeometryConfig  # noqa: E402

GEOMETRY = PublicGeometryConfig(depth_convention=AI2THOR_CAMERA_AXIS_Z, minimum_depth_m=0.05, maximum_depth_m=20.0,
                                absolute_minimum_valid_depth_points=32, minimum_valid_depth_fraction=0.25)
CALIBRATION = {"fx": 112.0, "fy": 112.0, "cx": 112.0, "cy": 112.0}
POSE = {"position_m": [0.5, 0.9, -1.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}
ASSETS = {"vits14": "a" * 64, "vitb14": "b" * 64}
DEPTH = np.full((224, 224), 2.0, dtype=np.float32)
LABELS = {"sofa": 11, "wall": 12, "mug": 13, "pen": 14, "crumb": 15}


def unit(seed: int, dim: int) -> list[float]:
    vector = np.random.default_rng(seed).normal(size=dim)
    return [float(v) for v in vector / np.linalg.norm(vector)]


def descriptors(seed: int) -> dict[str, list[float]]:
    return {"vits14": unit(seed, 384), "vitb14": unit(seed + 1000, 768)}


def label_image() -> np.ndarray:
    image = np.zeros((224, 224), dtype=np.uint16)
    image[10:60, 10:60] = LABELS["sofa"]        # 2,500 px
    image[100:156, 100:156] = LABELS["wall"]    # 3,136 px
    image[180:190, 20:30] = LABELS["mug"]       # 100 px
    image[30:39, 150:159] = LABELS["pen"]       # 81 px
    image[200:205, 200:205] = LABELS["crumb"]   # 25 px
    return image


def frozen_frame(image: np.ndarray) -> tuple[dict, np.ndarray]:
    """The frozen S1-03 builder's frame for the image: >= 196 px regions, digest order, fragment IDs by position."""

    masks = fc.instance_label_masks(image, list(LABELS.values()))
    admitted = fc.admit_proposals([adm.anonymous_mask(m, n) for n, m in enumerate(masks)])
    rows = [fc.build_fragment(ordinal=n, mask=mask, depth_m=DEPTH, calibration=CALIBRATION, pose=POSE,
                              geometry_config=GEOMETRY, descriptors=descriptors(n)) for n, mask in enumerate(admitted)]
    frame = fc.build_frame(tick=1, frame_digest="c" * 64, camera_position_m=POSE["position_m"], camera_forward=[0.0, 0.0, 1.0],
                           fragments=rows, surfaces=[], free_space=[], visibility=[],
                           frontend_config_sha256=fc.D223_FRONTEND_CONFIG_SHA256, descriptor_asset_sha256s=ASSETS)
    # what a reader gets back from the gzip JSON file
    frame = json.loads(json.dumps(frame))
    return frame, np.stack([m.as_array() for m in admitted])


def small_items(regions: dict, variant: str = "MS") -> list[dict]:
    return [{"mask": row["mask"], "descriptors": descriptors(500 + n)} for n, row in enumerate(regions["small"])]


class Regions(unittest.TestCase):
    def test_split_by_the_two_floors_and_the_frozen_digests(self):
        image = label_image()
        frame, _ = frozen_frame(image)
        regions = adm.frame_regions(image, list(LABELS.values()), [r["mask_sha256"] for r in frame["fragments"]])
        self.assertEqual(sorted(r["label"] for r in regions["frozen"]), [LABELS["sofa"], LABELS["wall"]])
        self.assertEqual(sorted(r["pixels"] for r in regions["small"]), [81, 100])
        self.assertEqual(regions["below_floor"], 1)

    def test_frozen_digests_must_be_reproduced(self):
        image = label_image()
        frame, _ = frozen_frame(image)
        digests = [r["mask_sha256"] for r in frame["fragments"]]
        with self.assertRaisesRegex(adm.P2AdmissionError, "frozen_fragments_not_reproduced"):
            adm.frame_regions(image, list(LABELS.values()), digests[:1])

    def test_plan_row_carries_the_p2_01_window(self):
        image = label_image()
        mask = image == LABELS["mug"]
        row = adm.small_plan_row({"label": 13, "digest": "x", "pixels": 100, "mask": mask}, depth_ok=True)
        self.assertEqual(row["window"], core.crop_window(mask))
        self.assertFalse(row["full_frame"])


class SmallDescriptors(unittest.TestCase):
    def pooled(self):
        mask = label_image() == LABELS["mug"]
        window = core.crop_window(mask)
        rgb = np.random.default_rng(3).integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
        crop = ep.crop_inputs(rgb, mask, window, with_ring=False)
        out = {}
        for name, dim in fc.DESCRIPTOR_DIMENSIONS.items():
            config = DINORegionConfig(image_height=224, image_width=224, patch_size_pixels=14, patch_token_dimension=dim,
                                      minimum_total_patch_weight=1.0, unit_norm_validation_tolerance=1e-5)
            full = np.random.default_rng(dim).normal(size=(16, 16, dim)).astype(np.float32)
            crop_tokens = np.random.default_rng(dim + 1).normal(size=(16, 16, dim)).astype(np.float32)
            pooled = ep.pooled_descriptors(full, {"r": crop_tokens}, masks={"r": mask}, crops={"r": crop}, windows={"r": window},
                                           plan={"full": ["r"], "crop": ["r"], "ring": []}, c_refs={"r"}, config=config)
            out[name] = {"F": pooled["F"]["r"], "C": pooled["C"]["r"]}
        return out

    def test_ms_takes_c_and_ms_f_takes_f(self):
        pooled = self.pooled()
        out = adm.small_descriptors(pooled)
        self.assertTrue(out["admitted"])
        for name in fc.DESCRIPTOR_SETS:
            np.testing.assert_allclose(out["MS"][name], pooled[name]["C"], atol=1e-7)
            np.testing.assert_allclose(out["MS-F"][name], pooled[name]["F"], atol=1e-7)
            self.assertAlmostEqual(float(np.linalg.norm(out["MS"][name])), 1.0, places=5)

    def test_crop_failure_drops_the_region_for_both_variants(self):
        pooled = self.pooled()
        for name in fc.DESCRIPTOR_SETS:
            pooled[name]["C"] = None
        self.assertEqual(adm.small_descriptors(pooled), {"admitted": False, "reason": "crop_support_insufficient"})

    def test_a_floor_that_differs_between_sets_is_refused(self):
        pooled = self.pooled()
        pooled["vits14"]["C"] = None
        with self.assertRaisesRegex(adm.P2AdmissionError, "crop_floor_differs_between_sets"):
            adm.small_descriptors(pooled)


class MsFrame(unittest.TestCase):
    def build(self):
        image = label_image()
        frozen, frozen_masks = frozen_frame(image)
        regions = adm.frame_regions(image, list(LABELS.values()), [r["mask_sha256"] for r in frozen["fragments"]])
        ms, masks = adm.ms_frame(frozen, frozen_masks, small_items(regions), depth_m=DEPTH, calibration=CALIBRATION, pose=POSE,
                                 geometry_config=GEOMETRY, descriptor_asset_sha256s=ASSETS)
        return image, frozen, frozen_masks, json.loads(json.dumps(ms)), masks

    def test_order_ids_and_frozen_records(self):
        _, frozen, _, ms, masks = self.build()
        digests = [r["mask_sha256"] for r in ms["fragments"]]
        self.assertEqual(digests, sorted(digests))
        self.assertEqual([r["fragment_id"] for r in ms["fragments"]], [f"fragment:{n:04d}" for n in range(4)])
        self.assertEqual([fc.mask_sha256_of(m) for m in masks], digests)
        big = [r for r in ms["fragments"] if r["pixel_count"] >= 196]
        for row, ref in zip(big, frozen["fragments"]):
            self.assertEqual({k: v for k, v in row.items() if k != "fragment_id"}, {k: v for k, v in ref.items() if k != "fragment_id"})
        self.assertEqual(sorted(r["pixel_count"] for r in ms["fragments"] if r["pixel_count"] < 196), [81, 100])

    def test_the_frozen_reader_accepts_the_seal(self):
        _, _, _, ms, _ = self.build()
        fc.verify_frame_seal(ms, frontend_config_sha256=fc.D223_FRONTEND_CONFIG_SHA256, descriptor_asset_sha256s=ASSETS)

    def test_strip_gives_back_the_frozen_bytes_and_m1_passes(self):
        _, frozen, frozen_masks, ms, masks = self.build()
        stripped, kept = adm.strip_small(ms, masks, descriptor_asset_sha256s=ASSETS)
        self.assertEqual(json.dumps(stripped), json.dumps(frozen))
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(kept, frozen_masks)))
        result = adm.m1_frame(ms, masks, frozen, frozen_masks, descriptor_asset_sha256s=ASSETS)
        self.assertTrue(result["identical"], result)
        self.assertEqual(result["small_fragments"], 2)

    def test_m1_catches_a_changed_frozen_descriptor(self):
        _, frozen, frozen_masks, ms, masks = self.build()
        big = next(r for r in ms["fragments"] if r["pixel_count"] >= 196)
        big["descriptor_vitb14"][0] += 1e-9
        result = adm.m1_frame(ms, masks, frozen, frozen_masks, descriptor_asset_sha256s=ASSETS)
        self.assertFalse(result["identical"])
        self.assertFalse(result["fields_equal"])
        self.assertFalse(result["bytes_equal"])

    def test_m1_catches_a_changed_mask(self):
        _, frozen, frozen_masks, ms, masks = self.build()
        index = next(n for n, r in enumerate(ms["fragments"]) if r["pixel_count"] >= 196)
        masks = [m.copy() for m in masks]
        masks[index][0, 0] = not masks[index][0, 0]
        self.assertFalse(adm.m1_frame(ms, masks, frozen, frozen_masks, descriptor_asset_sha256s=ASSETS)["masks_equal"])

    def test_m3_purity(self):
        image, _, _, ms, masks = self.build()
        result = adm.m3_frame(image, list(LABELS.values()), masks, ms)
        self.assertTrue(result["pure"], result)
        self.assertEqual(result["small_fragments"], 2)
        spoiled = image.copy()
        mug = next(n for n, r in enumerate(ms["fragments"]) if r["pixel_count"] == 100)
        rows, cols = np.nonzero(masks[mug])
        spoiled[rows[0], cols[0]] = LABELS["pen"]  # one mug pixel now belongs to the pen
        self.assertFalse(adm.m3_frame(spoiled, list(LABELS.values()), masks, ms)["pure"])

    def test_cap_overflow_fails_the_frame(self):
        image = label_image()
        frozen, frozen_masks = frozen_frame(image)
        small = []
        for n in range(63):  # 2 frozen + 63 small = 65 > 64
            mask = np.zeros((224, 224), dtype=bool)
            row, col = 160 + (n // 8) * 8, 160 + (n % 8) * 8
            mask[row:row + 8, col:col + 8] = True
            small.append({"mask": mask, "descriptors": descriptors(900 + n)})
        with self.assertRaisesRegex(adm.P2AdmissionError, "proposal_overflow"):
            adm.ms_frame(frozen, frozen_masks, small, depth_m=DEPTH, calibration=CALIBRATION, pose=POSE,
                         geometry_config=GEOMETRY, descriptor_asset_sha256s=ASSETS)

    def test_a_small_region_outside_the_range_is_refused(self):
        image = label_image()
        frozen, frozen_masks = frozen_frame(image)
        crumb = {"mask": image == LABELS["crumb"], "descriptors": descriptors(1)}
        with self.assertRaisesRegex(adm.P2AdmissionError, "small_region_outside_the_small_range"):
            adm.ms_frame(frozen, frozen_masks, [crumb], depth_m=DEPTH, calibration=CALIBRATION, pose=POSE,
                         geometry_config=GEOMETRY, descriptor_asset_sha256s=ASSETS)

    def test_another_pose_is_refused(self):
        image = label_image()
        frozen, frozen_masks = frozen_frame(image)
        moved = {**POSE, "position_m": [0.0, 0.0, 0.0]}
        with self.assertRaisesRegex(adm.P2AdmissionError, "pose_is_not_the_frozen_frame_pose"):
            adm.ms_frame(frozen, frozen_masks, [], depth_m=DEPTH, calibration=CALIBRATION, pose=moved,
                         geometry_config=GEOMETRY, descriptor_asset_sha256s=ASSETS)


class MsSeal(unittest.TestCase):
    def seals(self):
        frozen, _ = frozen_frame(label_image())
        frozen_seal = fc.seal_episode([frozen], frontend_config_sha256=fc.D223_FRONTEND_CONFIG_SHA256, mask_source=fc.MASK_SOURCE_INSTANCE)
        ms_frozen = {**frozen, "frame_digest": "d" * 64}
        episode = fc.seal_episode([ms_frozen], frontend_config_sha256=fc.D223_FRONTEND_CONFIG_SHA256, mask_source=fc.MASK_SOURCE_INSTANCE)
        seal = adm.ms_seal(variant="MS", frozen_episode_seal=frozen_seal, episode_seal=episode,
                           counts={"small_admitted": 2}, encoder={"vitb14": {"sha256": "x"}}, code_commit="abc")
        return seal, episode

    def test_round_trip(self):
        seal, episode = self.seals()
        adm.verify_ms_seal(json.loads(json.dumps(seal)), variant="MS", episode_seal=episode)

    def test_refusals(self):
        seal, episode = self.seals()
        with self.assertRaisesRegex(adm.P2AdmissionError, "ms_seal_variant_differs"):
            adm.verify_ms_seal(seal, variant="MS-F", episode_seal=episode)
        with self.assertRaisesRegex(adm.P2AdmissionError, "ms_seal_episode_seal_differs"):
            adm.verify_ms_seal(seal, variant="MS", episode_seal={**episode, "payload_sha256": "0" * 64})
        tampered = {**seal, "counts": {"small_admitted": 3}}
        with self.assertRaisesRegex(adm.P2AdmissionError, "ms_seal_payload_differs"):
            adm.verify_ms_seal(tampered, variant="MS", episode_seal=episode)

    def test_admission_digest_binds_the_registered_floor(self):
        self.assertEqual(adm.ADMISSION["floor_px"], 64)
        self.assertEqual(adm.ADMISSION["frozen_floor_px"], 196)
        self.assertEqual(adm.ADMISSION_SHA256, adm.canonical_sha256(adm.ADMISSION))


if __name__ == "__main__":
    unittest.main()
