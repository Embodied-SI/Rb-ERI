"""P2-04-1 heads of the ``on`` edge: tables, encoding, training, the scorer and the checks, on synthetic rows."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_03b_heads as frozen  # noqa: E402
from identity_revision import p2_04a_candidates as cand  # noqa: E402
from identity_revision import p2_04a_heads as heads  # noqa: E402

try:
    import torch  # noqa: F401
    TORCH = True
except ImportError:  # pragma: no cover
    TORCH = False


def row(kind: str, tick: int, n: int, rng: np.random.Generator, positive: bool) -> dict:
    features = {name: round(float(rng.normal()), 6) for name in cand.FEATURES[kind]}   # noise beside two signals
    features["frames_on"] = float(8 if positive else 1) + float(rng.integers(0, 2))   # the separating count
    features["record_top_test"] = float(positive)
    out = {"candidate_id": f"{tick}|{kind}|{n}", "type": kind, "child": f"c{n}", "parent": f"p{n}", "reasons": [],
           "scores": {"top_test": positive, "box_test": positive, "rank": 1, "parent_volume_m3": 1.0}, "features": features}
    if kind in cand.UNLINK_TYPES:
        out["edge_id"] = f"edge:{tick}:{n}"
    return out


ON = ("on_link", "on_unlink")


def groups(houses: list[str], *, ticks: int = 4, per_tick: int = 6, seed: int = 0, kinds: tuple[str, ...] = ON) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for house in houses:
        for tick in range(10, 10 * (ticks + 1), 10):
            rows, labels = [], {}
            for n in range(per_tick):
                for kind in kinds:
                    positive = bool((n + tick // 10) % 2)
                    rows.append(row(kind, tick, n, rng, positive))
                    labels[rows[-1]["candidate_id"]] = {"positive": positive}
            out.append({"episode": f"train/{house}/ep0", "house": house, "tick": tick, "seal": "s", "rows": rows, "labels": labels})
    return out


class Tables(unittest.TestCase):
    def test_table_and_targets(self) -> None:
        data = groups(["h1", "h2"])
        table = heads.table(data, "on_link")
        self.assertEqual((table["x"].shape, table["fields"]), ((48, len(cand.ON_LINK_FEATURES)), cand.ON_LINK_FEATURES))
        self.assertEqual((int(table["y"].sum()), sorted(set(table["houses"])), table["group"].max()), (24, ["h1", "h2"], 7))
        self.assertTrue(np.array_equal(heads.table(data, "on_link", target="rule")["y"], table["y"]))
        self.assertEqual(float(heads.table(data, "on_unlink", target="rule")["y"].mean()), 1.0)   # the rule closes every row

    def test_schema_refuses_a_vector_or_a_foreign_field(self) -> None:
        (good,) = [r for r in groups(["h1"], ticks=1, per_tick=1)[0]["rows"] if r["type"] == "on_link"]
        self.assertEqual(heads.check_schema([good]), 1)
        vector = {**good, "features": {**good["features"], "record_cosine": [0.1, 0.2]}}
        with self.assertRaisesRegex(heads.P2EdgeHeadsError, "feature_not_a_finite_scalar"):
            heads.check_schema([vector])
        with self.assertRaisesRegex(heads.P2EdgeHeadsError, "feature_not_a_finite_scalar"):
            heads.check_schema([{**good, "features": {**good["features"], "record_cosine": float("nan")}}])
        with self.assertRaisesRegex(heads.P2EdgeHeadsError, "feature_fields_differ"):
            heads.check_schema([{**good, "features": {**good["features"], "descriptor": 0.0}}])

    def test_encoding_follows_the_registered_kinds(self) -> None:
        names = ("frames_on", "gap_mean_m", "record_top_test")
        x = np.asarray([[0.0, 1.0, 1.0], [np.e - 1.0, 3.0, 0.0]])
        statistics = heads.encoding_statistics(x, names)
        self.assertEqual(statistics["kinds"], ["log1p_standardize", "standardize", "identity"])
        encoded = heads.encode(x, statistics)
        self.assertTrue(np.allclose(encoded, [[-1.0, -1.0, 1.0], [1.0, 1.0, 0.0]]))
        constant = heads.encoding_statistics(np.ones((3, 1)), ("gap_mean_m",))
        self.assertEqual((constant["mean"], constant["std"]), ([1.0], [1.0]))

    def test_recipe_is_the_frozen_one(self) -> None:
        recipe = heads.recipe()
        self.assertEqual((recipe["hidden"], recipe["epochs"], recipe["seeds"], recipe["accept_probability"]),
                         (frozen.HIDDEN, frozen.EPOCHS, list(frozen.SEEDS), 0.5))
        protocol = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_04a_protocol.json").read_text(encoding="utf-8"))
        heads.validate_protocol(protocol)
        self.assertEqual(heads.seed_name("on_link"), "p2_04a:on_link")

    def test_coverage_counts_positives_and_houses(self) -> None:
        report = heads.coverage(groups([f"h{n}" for n in range(15)], ticks=5, per_tick=6), ON)
        self.assertEqual(report["heads"]["on_link"], {"rows": 450, "positives": 225, "positives_min": 200,
                                                      "houses_with_positives": 15, "status": "pass"})
        self.assertEqual((report["heads"]["on_unlink"]["positives_min"], report["status"]), (100, "pass"))
        self.assertEqual(heads.coverage(groups(["h1", "h2"]), ON)["status"], "ruling")
        part = heads.coverage(groups([f"h{n}" for n in range(15)], ticks=5, kinds=heads.HEADS), heads.heads_of(["part_of"]))
        self.assertEqual({head: entry["positives_min"] for head, entry in part["heads"].items()},
                         {"part_of_link": 200, "part_of_unlink": 100})

    def test_heads_of_an_edge_type(self) -> None:
        self.assertEqual(heads.heads_of(["on"]), ON)
        self.assertEqual(heads.heads_of(["part_of", "on"]), heads.HEADS)
        self.assertEqual(heads.table(groups(["h1"], kinds=heads.HEADS), "part_of_link", target="rule")["y"].shape, (24,))
        with self.assertRaises(heads.P2EdgeHeadsError):
            heads.heads_of(["surface"])


@unittest.skipUnless(TORCH, "torch is not installed")
class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train, cls.select = groups([f"h{n}" for n in range(12)]), groups(["s1"], seed=5)
        cls.payload = heads.train_heads(cls.train, cls.select, seed=7, epochs=8, heads=ON)

    def test_payload_and_determinism(self) -> None:
        entry = self.payload["heads"]["on_link"]
        self.assertEqual((entry["seed_name"], entry["rows"]["train"], entry["rows"]["select"], len(entry["epochs"])),
                         ("p2_04a:on_link", 288, 24, 8))
        self.assertEqual(set(entry["epochs"][0]), {"epoch", "learning_rate", "train_loss", "train_loss_after", "select_loss"})
        self.assertEqual(entry["selection"], "select_loss")
        again = heads.train_head(self.train, self.select, head="on_link", seed=7, epochs=8)
        self.assertEqual(again["state"], entry["state"])
        self.assertEqual(json.loads(json.dumps(self.payload)), self.payload)

    def test_scorer_separates_the_synthetic_classes(self) -> None:
        scorer = heads.Scorer(self.payload)
        rows = [r for g in self.select for r in g["rows"]]
        labels = {cid: label["positive"] for g in self.select for cid, label in g["labels"].items()}
        probabilities = scorer(rows)
        self.assertEqual(set(probabilities), set(labels))
        right = sum((probabilities[cid] >= 0.5) == labels[cid] for cid in labels)
        self.assertGreaterEqual(right / len(labels), 0.95)
        with self.assertRaisesRegex(heads.P2EdgeHeadsError, "no_trained_head"):
            heads.Scorer({**self.payload, "heads": {"on_link": self.payload["heads"]["on_link"]}})(rows)
        self.assertEqual(scorer.rule_types, ("part_of_link", "part_of_unlink"))   # left to the rule by a learned arm

    def test_refusals(self) -> None:
        with self.assertRaisesRegex(heads.P2EdgeHeadsError, "no_selection_rows"):
            heads.train_head(self.train, [], head="on_link", seed=7, epochs=1)
        one_class = [{**g, "labels": {cid: {"positive": True} for cid in g["labels"]}} for g in self.train]
        with self.assertRaisesRegex(heads.P2EdgeHeadsError, "single_class"):
            heads.train_head(one_class, self.select, head="on_link", seed=7, epochs=1)

    def test_imitation_and_held_out_loss(self) -> None:
        report = heads.imitation(self.train, self.select, epochs=8, heads=ON)
        self.assertEqual(report["heads"]["on_unlink"]["status"], "not_applicable")
        self.assertEqual((report["heads"]["on_link"]["agreement"], report["heads"]["on_link"]["status"], report["status"]),
                         (1.0, "pass", "pass"))
        loss = heads.held_out_loss(self.payload["heads"]["on_link"], self.select)
        self.assertEqual((loss["rows"], loss["positives"]), (24, 12))
        self.assertLess(loss["loss"], 0.5)
        self.assertEqual(heads.held_out_loss(self.payload["heads"]["on_link"], []), {"rows": 0, "loss": None})


if __name__ == "__main__":
    unittest.main()
