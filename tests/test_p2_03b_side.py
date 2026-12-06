"""P2-03b C side files: statuses, the C table, the seal and the C·P table (DECISIONS P2-03b-P item 4)."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from identity_revision import p2_03b_side as side  # noqa: E402


def square(row: int, col: int, size: int) -> np.ndarray:
    mask = np.zeros((224, 224), dtype=bool)
    mask[row:row + size, col:col + size] = True
    return mask


def fragment(fid: str, mask: np.ndarray) -> dict:
    digest = hashlib.sha256(mask.tobytes()).hexdigest()
    return {"fragment_id": fid, "mask_sha256": digest, "pixel_count": int(mask.sum())}


def projector(rows):
    """A stand-in for the frozen ReID head: the first 128 values, unit length."""

    out = []
    for row in rows:
        vector = np.asarray(row[:128], dtype=np.float64)
        out.append((vector / np.linalg.norm(vector)).tolist())
    return out


class Plan(unittest.TestCase):
    def test_statuses_follow_the_size_floor_and_the_window(self) -> None:
        masks = [square(10, 10, 14), square(0, 0, 120), square(50, 50, 13)]  # 196 px crop, full frame, 169 px small
        frags = [fragment(f"f{n}", m) for n, m in enumerate(masks)]
        views = side.plan_frame(3, "d3", frags, np.stack(masks), [f["mask_sha256"] for f in frags])
        self.assertEqual([v["status"] for v in views], ["crop", "full_frame", "small"])
        self.assertEqual(views[0]["key"], "d3|f0")
        self.assertEqual([side.needs_crop_pass(v) for v in views], [True, False, False])
        bad = [dict(frags[0], pixel_count=1)]
        with self.assertRaises(side.P2SideError):
            side.plan_frame(3, "d3", bad, np.stack(masks[:1]), [bad[0]["mask_sha256"]])


class Rows(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.views = [{"key": f"d|f{n}", "status": status} for n, status in
                      enumerate(("crop", "crop", "full_frame", "small"))]
        self.raw_f = {v["key"]: rng.normal(size=768) for v in self.views}
        self.raw_c = {"d|f0": rng.normal(size=768), "d|f1": None}

    def test_crop_refusal_and_small_ms(self) -> None:
        rows = side.side_rows(self.views, self.raw_f, self.raw_c, projector, small_c={"d|f3": np.ones(768)})
        self.assertEqual(rows["status"], ["crop", "refused", "full_frame", "small_ms"])
        np.testing.assert_allclose(rows["C"][0], self.raw_c["d|f0"].astype(np.float32))
        np.testing.assert_allclose(rows["C"][1], self.raw_f["d|f1"].astype(np.float32))
        np.testing.assert_allclose(rows["C"][3], np.ones(768, np.float32))
        self.assertEqual(rows["CP"].shape, (4, 128))
        table = side.cp_table(rows)
        self.assertEqual(len(table), 2)
        self.assertIn("d|f0", table)
        self.assertNotIn("d|f2", table)

    def test_a_crop_view_must_be_encoded(self) -> None:
        with self.assertRaises(side.P2SideError):
            side.side_rows(self.views, self.raw_f, {"d|f1": None}, projector)


class Files(unittest.TestCase):
    def test_round_trip_seal_and_tamper(self) -> None:
        rng = np.random.default_rng(1)
        views = [{"key": f"d|f{n}", "status": "crop"} for n in range(3)]
        raw = {v["key"]: rng.normal(size=768) for v in views}
        rows = side.side_rows(views, raw, raw, projector)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "side.npz"
            header = side.write_side(path, rows, episode_id="ep", front_end="instance", reid_payload_sha256="r" * 64)
            back = side.read_side(path, front_end="instance", episode_id="ep")
            self.assertEqual(back["header"]["seal"], header["seal"])
            self.assertEqual(back["header"]["status_counts"], {"crop": 3})
            with self.assertRaises(side.P2SideError):
                side.read_side(path, front_end="sam2")
            with np.load(path) as stored:
                arrays = {name: stored[name] for name in stored.files}
            arrays["CP"] = arrays["CP"] + 1.0
            with open(path, "wb") as handle:
                np.savez(handle, **arrays)
            with self.assertRaises(side.P2SideError):
                side.read_side(path)
            forbidden = Path(tmp) / "test" / "side.npz"
            forbidden.parent.mkdir()
            with self.assertRaises(side.P2SideError):
                side.write_side(forbidden, rows, episode_id="ep", front_end="instance", reid_payload_sha256="r")

    def test_protocol_block(self) -> None:
        protocol = json.loads((ROOT / "configs" / "p2" / "p2_03b_protocol.json").read_text(encoding="utf-8"))
        side.validate_protocol(protocol)


if __name__ == "__main__":
    unittest.main()
