"""L-G pair head: tables, training, scorer and checks (``identity_revision.p2_lg_head``)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from identity_revision import p2_lg_head as head  # noqa: E402
from identity_revision import p2_lg_pairs as lp  # noqa: E402


def table(house: str, frames: int, seed: int, *, noise: float = 0.0) -> dict:
    """Frames of 4 fragments (6 pairs); the pair (0, 1) is positive and nested with a high cosine, the others apart."""

    rng = np.random.default_rng(seed)
    x, y, frame, relation, small, large = [], [], [], [], [], []
    width = len(lp.FIELDS)
    for f in range(frames):
        for a in range(4):
            for b in range(a + 1, 4):
                row = rng.normal(0.0, 1.0, width) * noise
                positive = (a, b) == (0, 1)
                row[lp.FIELDS.index("rel_nested" if positive else "rel_apart")] = 1.0
                row[lp.FIELDS.index("cosine_reid")] = 0.9 if positive else 0.1
                row[lp.FIELDS.index("pixels_small")] = 300.0
                row[lp.FIELDS.index("pixels_large")] = 900.0
                x.append(row); y.append(int(positive)); frame.append(f * 5)
                relation.append(lp.RELATIONS.index("nested" if positive else "apart")); small.append(a); large.append(b)
    return {"house": house, "x": np.asarray(x), "y": np.asarray(y), "frame": np.asarray(frame),
            "relation": np.asarray(relation), "small": np.asarray(small), "large": np.asarray(large)}


class HeadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_tables = [table(f"h{n}", 6, n) for n in range(3)]
        cls.select_tables = [table("s0", 4, 99)]
        cls.payload = head.train(cls.train_tables, cls.select_tables, seed=7, epochs=4)

    def test_payload(self):
        p = self.payload
        self.assertEqual(p["rows"], {"train": 108, "train_positives": 18, "select": 24, "select_positives": 4})
        self.assertEqual(len(p["epochs"]), 4)
        self.assertEqual(p["train_houses"], ["h0", "h1", "h2"])
        self.assertAlmostEqual(p["pos_weight"], 90 / 18)
        self.assertIn(p["best_epoch"], range(4))
        losses = [e["select_loss"] for e in p["epochs"]]
        self.assertEqual(p["best_epoch"], int(np.argmin(losses)))

    def test_training_is_deterministic(self):
        again = head.train(self.train_tables, self.select_tables, seed=7, epochs=4)
        self.assertEqual(again["state"], self.payload["state"])

    def test_scorer_separates_the_toy_rows(self):
        scorer = head.Scorer(self.payload)
        t = self.select_tables[0]
        p = scorer(t["x"])
        self.assertEqual(p.shape, (24,))
        self.assertGreater(p[t["y"] == 1].min(), p[t["y"] == 0].max())

    def test_open_loop_and_imitation(self):
        scorer = head.Scorer(self.payload)
        result = head.open_loop(self.select_tables, scorer)
        self.assertEqual(result["counts"]["all"]["pairs"], 24)
        self.assertEqual(result["counts"]["all"]["positives"], 4)
        check = head.imitation(result)
        self.assertEqual(check["precision"], 1.0)
        self.assertTrue(check["passed"])

    def test_coverage_limits(self):
        c = head.coverage(self.train_tables)
        self.assertFalse(c["passed"])  # 18 positives, 3 houses, only nested
        self.assertEqual(c["positives"], 18)
        self.assertEqual(c["per_relation"]["nested"], 18)
        self.assertEqual(c["per_relation"]["touching"], 0)

    def test_encoding_keeps_identity_fields(self):
        stats = head.encoding_statistics(np.vstack([t["x"] for t in self.train_tables]))
        at = lp.FIELDS.index("rel_nested")
        self.assertEqual((stats["mean"][at], stats["std"][at]), (0.0, 1.0))
        at = lp.FIELDS.index("pixels_small")
        self.assertAlmostEqual(stats["mean"][at], float(np.log1p(300.0)))
        self.assertEqual(stats["std"][at], 1.0)  # constant column: std floor

    def test_refuses_a_malformed_table(self):
        bad = dict(self.select_tables[0]); bad["y"] = bad["y"][:-1]
        with self.assertRaises(head.P2LgHeadError):
            head.check_table(bad)


if __name__ == "__main__":
    unittest.main()
