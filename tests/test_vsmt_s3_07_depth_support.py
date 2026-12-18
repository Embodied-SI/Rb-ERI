"""S3-07 depth-support diagnosis: the frozen requirement per mask, the sample and the merged reading."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for item in (ROOT / "src", ROOT / "ops" / "vsmt"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import s3_07_depth_support as sup  # noqa: E402
from vsmt.l1_entities import PublicGeometryConfig  # noqa: E402

GEOMETRY = PublicGeometryConfig(depth_convention="ai2thor_linear01_camera_axis_z_m", minimum_depth_m=0.05, maximum_depth_m=20.0,
                                absolute_minimum_valid_depth_points=32, minimum_valid_depth_fraction=0.25)


def block(rows: slice, columns: slice) -> np.ndarray:
    mask = np.zeros((20, 20), bool)
    mask[rows, columns] = True
    return mask


class DepthSupportTest(unittest.TestCase):
    def setUp(self):
        depth = np.full((20, 20), 1.0, dtype=np.float32)
        depth[:, 10:] = 0.0  # the right half is a depth hole
        self.counts = sup.frame_counts([block(slice(None), slice(0, 10)), block(slice(None), slice(8, 20)),
                                        block(slice(0, 10), slice(5, 15))], depth, GEOMETRY)
        self.frames = [{"index": 0, "admitted": 3, "short": [], "admission_failure": None},
                       {"index": 1, "admitted": 3, "short": [self.counts[1]], "admission_failure": None},
                       {"index": 2, "admitted": 1, "short": [[240, 0, 60]], "admission_failure": None},
                       {"index": 3, "admitted": 0, "short": [], "admission_failure": "proposal_overflow"}]

    def test_counts_follow_the_frozen_requirement(self):
        # pixels, valid depth pixels, required = max(32, ceil(0.25 * pixels))
        self.assertEqual(self.counts, [[200, 200, 50], [240, 40, 60], [100, 50, 32]])

    def test_episode_summary(self):
        summary = sup.episode_summary(self.frames)
        self.assertEqual((summary["frames_with_short"], summary["frames_left_empty"], summary["first_short_frame"]), (2, 1, 1))
        self.assertEqual((summary["short_fragments"], summary["fragments"], summary["frames_with_admission_failure"]), (2, 7, 1))

    def test_sample_takes_equal_steps_of_the_failed_ids_and_every_complete_episode(self):
        stops = [{"episode_id": f"e{i:03d}", "frames": 100, "cached": 100 if i in (5, 50) else min(i, 99)} for i in range(109)]
        picked = [row["episode_id"] for row in sup.sample_episodes(stops)]
        self.assertEqual(len(picked), 12)
        self.assertEqual((picked[0], picked[9], picked[10:]), ("e000", "e108", ["e005", "e050"]))

    def test_reading_reports_both_controls(self):
        stopped = {"episode_id": "x", "original_frames_written": 1, **sup.episode_summary(self.frames), "frames_detail": self.frames}
        complete = {"episode_id": "y", "original_frames_written": 1, **sup.episode_summary(self.frames[:1]), "frames_detail": self.frames[:1]}
        reading = sup.reading([stopped, complete])
        self.assertEqual(reading["control_first_short_frame_equals_original_stop"], {"agree": 1, "of": 1})
        self.assertEqual(reading["control_complete_episodes_have_no_short_fragment"], {"agree": 1, "of": 1})
        self.assertEqual(reading["stopped_episodes"]["share_of_frames_with_short"], 0.5)
        self.assertEqual(reading["stopped_episodes"]["short_fragments_with_no_valid_depth"], 1)
        self.assertEqual(reading["episodes_that_would_pass_if_short_fragments_were_dropped"], {"pass": 1, "of": 2})


if __name__ == "__main__":
    unittest.main()
