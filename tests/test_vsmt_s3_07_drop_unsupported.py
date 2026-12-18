"""S3-07 amendment (ruling of 2026-12-18): masks without enough valid depth are left out, exactly where the frozen
back-projection would stop the episode."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for item in (ROOT / "src", ROOT / "ops" / "vsmt"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import lean_s1_03_cache as cache  # noqa: E402
from vsmt.l1_entities import L1EntityConstructionError, PublicGeometryConfig, backproject_public_entity_geometry  # noqa: E402

GEOMETRY = PublicGeometryConfig(depth_convention="ai2thor_linear01_camera_axis_z_m", minimum_depth_m=0.05, maximum_depth_m=20.0,
                                absolute_minimum_valid_depth_points=32, minimum_valid_depth_fraction=0.25)
CALIBRATION = {"fx": 20.0, "fy": 20.0, "cx": 20.0, "cy": 20.0}
POSE = {"position_m": [0.0, 1.0, 0.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}


def block(rows: slice, columns: slice) -> np.ndarray:
    mask = np.zeros((40, 40), bool)
    mask[rows, columns] = True
    return mask


def depth_field() -> np.ndarray:
    depth = np.full((40, 40), 2.0, dtype=np.float32)
    depth[:, 20:] = 0.0  # the right half is a mesh hole
    depth[39, :20] = 25.0  # beyond the frozen range
    depth[38, :20] = np.nan
    return depth


#: pixels, valid depth pixels, required = max(32, ceil(0.25 * pixels))
MASKS = {"whole": block(slice(0, 10), slice(0, 20)),       # 200, 200, 50
         "mostly_hole": block(slice(0, 12), slice(16, 36)),  # 240, 48, 60
         "at_the_line": block(slice(0, 16), slice(18, 26)),  # 128, 32, 32
         "just_enough": block(slice(0, 11), slice(17, 29)),  # 132, 33, 33
         "short": block(slice(0, 10), slice(17, 31)),        # 140, 30, 35
         "hole_only": block(slice(20, 35), slice(22, 38)),   # 240, 0, 60
         "out_of_range": block(slice(38, 40), slice(0, 20))}  # 40, 0, 32 (nan and beyond 20 m)
KEPT = ["whole", "at_the_line", "just_enough"]


class DropUnsupportedTest(unittest.TestCase):
    def setUp(self):
        self.depth = depth_field()
        self.admitted = [cache.anonymous(mask, ordinal) for ordinal, mask in enumerate(MASKS.values())]

    def test_kept_masks_keep_their_order(self):
        kept = cache.supported_masks(self.admitted, self.depth, GEOMETRY)
        names = [name for name, mask in zip(MASKS, self.admitted) if mask in kept]
        self.assertEqual(names, KEPT)
        self.assertEqual([m.mask_sha256 for m in kept], [m.mask_sha256 for m in self.admitted if m in kept])

    def test_the_rule_is_the_frozen_back_projection_test(self):
        for name, mask in MASKS.items():
            try:
                backproject_public_entity_geometry(mask, self.depth, CALIBRATION, POSE, GEOMETRY)
                accepted = True
            except L1EntityConstructionError as failure:
                self.assertEqual(str(failure), "insufficient_valid_depth_support", name)
                accepted = False
            self.assertEqual(cache.depth_supported(mask, self.depth, GEOMETRY), accepted, name)
            self.assertEqual(accepted, name in KEPT, name)

    def test_nothing_is_dropped_where_depth_is_complete(self):
        full = np.full((40, 40), 2.0, dtype=np.float32)
        self.assertEqual(cache.supported_masks(self.admitted, full, GEOMETRY), self.admitted)


if __name__ == "__main__":
    unittest.main()
