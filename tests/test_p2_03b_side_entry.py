"""P2-03b C side-file entry (``ops/p2/p2_03b_side.py``): episodes, paths, refusals and the check subcommand.

The phases that read sealed caches, public frames or the GPU run only on the server (trial first); the file-free parts
are covered in ``test_p2_03b_side``.  CPU only.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_03b_side as entry  # noqa: E402
import p2_common as common  # noqa: E402

from identity_revision import p2_03b_side as side  # noqa: E402
from test_p2_03b_side import projector  # noqa: E402


class Episodes(unittest.TestCase):
    def test_splits_and_front_ends(self) -> None:
        protocol = entry.load_protocol()
        self.assertEqual(len(entry.episodes_of(protocol, "instance", "train")), 252)
        self.assertEqual(len(entry.episodes_of(protocol, "sam2", "train")), 249)
        self.assertEqual(len(entry.episodes_of(protocol, "sam2", "validation")), 43)
        self.assertEqual(len(entry.episodes_of(protocol, "instance", "p2_dev")), 60)
        dev_sam2 = entry.episodes_of(protocol, "sam2", "p2_dev")
        self.assertEqual(len(dev_sam2), 58)
        self.assertFalse({"procthor10k-0.1.2-train-05095", "procthor10k-0.1.2-train-06760"} & set(dev_sam2))
        self.assertTrue(set(dev_sam2) <= set(entry.episodes_of(protocol, "instance", "p2_dev")))

    def test_paths_resolve_under_the_roots_and_test_paths_are_refused(self) -> None:
        protocol = entry.load_protocol()
        episodes = entry.episodes_of(protocol, "sam2", "validation")
        first = next(iter(episodes))
        args = SimpleNamespace(data_root="/data", out="/out", reid_head=None, front_end="sam2", split="validation")
        task = entry.tasks_for(protocol, args, {first: episodes[first]}, "abc")[0]
        self.assertEqual(Path(task["cache"]).as_posix(), f"/data/vsmt_caches/s3-02-sam2-3f6ef1d/validation/{first}")
        self.assertEqual(Path(task["raw"]).as_posix(), f"/data/vsmt_outputs/s3-02-3f6ef1d/validation/{first}")
        self.assertEqual(Path(task["reid_head"]).as_posix(), "/data/vsmt_private/exports/reid_head_vitb14_154776d.json")
        self.assertEqual(Path(task["out"]).as_posix(), f"/out/side/sam2/validation/episodes/{first}")
        dev = entry.episodes_of(protocol, "instance", "p2_dev")
        one = next(iter(dev))
        task = entry.tasks_for(protocol, SimpleNamespace(**{**vars(args), "front_end": "instance", "split": "p2_dev"}),
                               {one: dev[one]}, "abc")[0]
        self.assertEqual(Path(task["cache"]).as_posix(), f"/data/vsmt_caches/s3-02-instance-3f6ef1d/train/{one}")
        with self.assertRaises(common.EntryRefusal):
            entry.tasks_for(protocol, SimpleNamespace(**{**vars(args), "data_root": "/root/test/data"}),
                            {first: episodes[first]}, "abc")


class Check(unittest.TestCase):
    def test_check_reports_missing_and_sealed(self) -> None:
        protocol = entry.load_protocol()
        episodes = list(entry.episodes_of(protocol, "sam2", "validation"))
        rng = np.random.default_rng(2)
        views = [{"key": f"d|f{n}", "status": "crop"} for n in range(2)]
        raw = {v["key"]: rng.normal(size=768) for v in views}
        rows = side.side_rows(views, raw, raw, projector)
        with tempfile.TemporaryDirectory() as tmp:
            path = entry.side_path(Path(tmp), "sam2", "validation", episodes[0])
            path.parent.mkdir(parents=True)
            side.write_side(path, rows, episode_id=episodes[0], front_end="sam2", reid_payload_sha256="r")
            code = entry.main(["check", "--front-end", "sam2", "--split", "validation", "--out", tmp])
            self.assertEqual(code, 1)
            report = common.load_json(entry.split_root(Path(tmp), "sam2", "validation") / "check.json")
            self.assertEqual((report["sealed"], len(report["missing"])), (1, 42))
            self.assertEqual(report["status_counts"], {"crop": 2})


if __name__ == "__main__":
    unittest.main()
