"""P2-02h stage entry (``ops/p2/p2_02h.py``): sample and paths, crop batching, the file-free score half, refusals.

The phases that read sealed caches, public frames or the GPU run only on the server (trial first); here they are
covered through their file-free parts: ``encode_crops`` with a stand-in encoder and ``score_episode`` with a
normalising stand-in for the ReID head on the event fixture of ``test_p2_02h_gallery``.  CPU only.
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

import p2_02h  # noqa: E402
import p2_common as common  # noqa: E402

from test_p2_02h_gallery import BOOK, BOWL, E1, SMALL, event_fixture  # noqa: E402


def normalise(rows):
    return [list(np.asarray(row, dtype=np.float64) / np.linalg.norm(row)) for row in rows]


class Sample(unittest.TestCase):
    def test_sample_is_p2_dev_seed_7_frozen(self) -> None:
        protocol = p2_02h.load_protocol()
        p02, reading, episodes = p2_02h.sample(protocol)
        self.assertEqual((reading["set"], reading["front_end"]), ("p2_dev", "instance"))
        self.assertEqual(len(episodes), 60)
        p2_01 = common.load_json(PROJECT_ROOT / "configs" / "p2" / "p2_01_protocol.json")
        self.assertEqual(sum(episodes.values()), p2_01["inputs"]["sample"]["expected_frames"])
        self.assertIn("procthor10k-0.1.2-train-06346", episodes)

    def test_paths_resolve_under_the_roots_and_test_paths_are_refused(self) -> None:
        protocol = p2_02h.load_protocol()
        _, _, episodes = p2_02h.sample(protocol)
        first = next(iter(episodes))
        args = SimpleNamespace(data_root="/data", p2_02_out="/p2-02-out", out="/p2-02h-out", reid_head=None)
        task = p2_02h.tasks_for(protocol, args, [first], episodes, "abc")[0]
        self.assertEqual(Path(task["job"]).as_posix(),
                         f"/p2-02-out/jobs/p2_dev/instance/{first}/s7/frozen")
        self.assertEqual(Path(task["cache"]).as_posix(), f"/data/vsmt_caches/s3-02-instance-3f6ef1d/train/{first}")
        self.assertEqual(Path(task["out"]).as_posix(), f"/p2-02h-out/episodes/{first}")
        with self.assertRaises(common.EntryRefusal):
            p2_02h.tasks_for(protocol, SimpleNamespace(**{**vars(args), "data_root": "/root/test/data"}),
                             [first], episodes, "abc")


class EncodeCrops(unittest.TestCase):
    def test_batches_cross_frames_and_keep_order(self) -> None:
        calls = []

        def encode(batch: np.ndarray) -> np.ndarray:
            calls.append(batch.shape[0])
            return batch[:, :1, :1, :1] * np.ones((batch.shape[0], 16, 16, 768))

        def crop(value: float) -> dict:
            return {"input": np.full((3, 224, 224), value, np.float32), "mask": np.full((224, 224), value > 1)}

        items = [{"tick": 3, "crops": {"b": crop(2.0), "a": crop(1.0)}},
                 {"tick": 5, "crops": {"c": crop(3.0)}},
                 {"tick": 9, "crops": {"e": crop(5.0), "d": crop(4.0)}}]
        out = list(p2_02h.encode_crops(items, encode, batch_size=2))
        self.assertEqual(calls, [2, 2, 1])
        self.assertEqual([key for key, _, _ in out], ["a", "b", "c", "d", "e"])
        self.assertEqual([float(grid[0, 0, 0]) for _, grid, _ in out], [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual([bool(mask.all()) for _, _, mask in out], [False, True, True, True, True])


class ScoreEpisode(unittest.TestCase):
    def plan(self) -> tuple[dict, dict, dict]:
        event, views, vectors = event_fixture()
        for view in views:
            if view["key"] == "x20":
                view["window"] = dict(SMALL)  # the reappearance view is a crop view
        book = {"object": BOOK, "tick": 21, "reappearance_key": "k21"}
        plan = {"episode_id": "house-a", "events": [event, book], "views": views,
                "k1": {"Bowl|surface|1|1@20": [], f"{BOOK}@21": ["no_pre_move_keys"]}, "unlabelled": 2}
        return plan, {key: np.asarray(value) for key, value in vectors["FP"].items()}, {"x20": E1}

    def test_rows_and_summary(self) -> None:
        plan, raw_f, raw_c = self.plan()
        rows, summary = p2_02h.score_episode(plan, raw_f, raw_c, normalise)
        self.assertEqual([(row["object"], row["tick"]) for row in rows], [(BOWL, 20)])
        self.assertEqual(rows[0]["cells"]["FP-R1"]["x"][0], 0.0)
        self.assertEqual(rows[0]["cells"]["CP-R1"]["x"][0], 1.0)  # C of x20 recovers the object
        self.assertEqual(summary["not_scored"], [f"{BOOK}@21"])
        self.assertEqual(summary["k1_failures"], {f"{BOOK}@21": ["no_pre_move_keys"]})
        self.assertEqual(summary["crop"], {"crop_views": 1, "fallback_to_f": 0, "fallback_per_bin": {}})
        self.assertEqual((summary["events"], summary["scored"], summary["unlabelled"]), (2, 1, 2))

    def test_a_refused_crop_falls_back_to_f(self) -> None:
        plan, raw_f, _ = self.plan()
        rows, summary = p2_02h.score_episode(plan, raw_f, {"x20": None}, normalise)
        self.assertEqual(rows[0]["cells"]["CP-R1"]["x"][0], 0.0)
        self.assertEqual(summary["crop"]["fallback_to_f"], 1)


class Refusals(unittest.TestCase):
    def test_report_refuses_incomplete_episodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(p2_02h.main(["report", "--out", tmp, "--export", str(Path(tmp) / "x.json")]), 2)
            self.assertFalse((Path(tmp) / "x.json").exists())

    def test_run_refuses_without_a_trial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = p2_02h.main(["run", "--out", tmp, "--allow-dirty", "--dinov2-repository", "r",
                                "--dinov2-checkpoint", "c"])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
