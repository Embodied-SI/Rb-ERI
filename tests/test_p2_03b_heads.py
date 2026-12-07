"""P2-03b heads: tables, encoding, the frozen recipe, the scorer, coverage and imitation (DECISIONS P2-03b-P 7, 9, 11)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_03b_heads as heads  # noqa: E402


def row(cid: str, kind: str, *, signal: float, rank: int = 1, symptoms=("s2",), **overrides) -> dict:
    head = "split" if kind in cands.SPLIT_TYPES else "merge"
    features = {name: 0.0 for name in cands.FEATURES[head]}
    features.update({"evidence_count": 6.0, "age_ticks": 4.0})
    if head == "split":
        features.update({"f_part_cosine": signal, "is_hc_s": float(kind == "hc_s"),
                         **{f"sym_{s}": float(s in symptoms) for s in cands.SYMPTOMS}})
        scores = {"f_cosine": signal, "carried": None}
    else:
        features.update({"f_mean_cosine": signal, "is_hc_m": float(kind == "hc_m"), "rank_of_older": float(rank),
                         "older_evidence_count": 9.0, "younger_evidence_count": 2.0})
        scores = {"f_cosine": signal, "carried": signal if kind == "hc_m" else None}
        if kind == "hc_m":
            scores["rank"] = rank
    features.update(overrides)
    return {"candidate_id": cid, "type": kind, "records": ["e1", "e2"] if head == "merge" else ["e1"],
            "symptoms": list(symptoms) if kind == "split" else [], "scores": scores, "features": features}


def group(house: str, tick: int, rows: list, positive: set) -> dict:
    return {"episode": f"{house}/ep0", "house": house, "tick": tick, "seal": "x", "rows": rows,
            "labels": {r["candidate_id"]: {"positive": r["candidate_id"] in positive} for r in rows}}


def separable_groups(houses: list, *, ticks: int = 4, kinds=("split", "merge")) -> list:
    """Positives have signal 0.9, negatives 0.1: a learnable table."""

    rng = np.random.default_rng(3)
    out = []
    for house in houses:
        for tick in range(ticks):
            rows, positive = [], set()
            for n in range(6):
                kind = kinds[n % len(kinds)]
                good = bool(rng.integers(0, 2))
                cid = f"{tick}|{kind}|{house}|{n}"
                rows.append(row(cid, kind, signal=0.9 if good else 0.1))
                if good:
                    positive.add(cid)
            out.append(group(house, tick * 10, rows, positive))
    return out


class HeadColumns(unittest.TestCase):
    def test_b1_reads_f_columns_only_and_hc_reads_all(self) -> None:
        for head in heads.HEADS:
            self.assertFalse(set(heads.columns("B1", head)) & cands.C_FEATURES)
            self.assertEqual(heads.columns("HC", head), cands.FEATURES[head])
        self.assertEqual(heads.head_of("hc_s"), "split")
        self.assertEqual(heads.head_of("hc_m"), "merge")
        with self.assertRaises(heads.P2HeadsError):
            heads.head_of("relink")

    def test_table_keeps_the_head_set_types(self) -> None:
        rows = [row("a", "split", signal=0.5), row("b", "hc_s", signal=0.5), row("c", "merge", signal=0.5),
                row("d", "hc_m", signal=0.5)]
        groups = [group("h1", 10, rows, {"b"})]
        self.assertEqual(heads.table(groups, "B1", "split")["candidate_ids"], ["a"])
        self.assertEqual(heads.table(groups, "HC", "split")["candidate_ids"], ["a", "b"])
        self.assertEqual(heads.table(groups, "HC", "split")["y"].tolist(), [0.0, 1.0])
        self.assertEqual(heads.table(groups, "B1", "merge")["candidate_ids"], ["c"])


class Encoding(unittest.TestCase):
    def test_log1p_counts_standardised_identity_kept_and_std_floor(self) -> None:
        names = ("evidence_count", "f_mean_cosine", "centroid_distance_m")
        x = np.array([[0.0, 0.2, 1.0], [3.0, 0.8, 1.0]])
        stats = heads.encoding_statistics(x, names)
        self.assertEqual(stats["kinds"], ["log1p_standardize", "identity", "standardize"])
        self.assertAlmostEqual(stats["mean"][0], math.log1p(3.0) / 2)
        self.assertEqual((stats["mean"][1], stats["std"][1]), (0.0, 1.0))
        self.assertEqual(stats["std"][2], 1.0)  # constant column: std floor
        encoded = heads.encode(x, stats)
        self.assertAlmostEqual(float(encoded[:, 0].mean()), 0.0)
        self.assertEqual(encoded[:, 1].tolist(), [0.2, 0.8])

    def test_cosine_schedule_ends(self) -> None:
        self.assertAlmostEqual(heads.learning_rate(0), heads.LEARNING_RATE)
        self.assertAlmostEqual(heads.learning_rate(heads.EPOCHS), heads.LEARNING_RATE_MIN)


class Training(unittest.TestCase):
    def setUp(self) -> None:
        groups = separable_groups([f"t{n}" for n in range(4)] + ["s0", "s1"])
        self.train, self.select = heads.split_groups(groups, train_houses=[f"t{n}" for n in range(4)],
                                                     select_houses=["s0", "s1"])

    def test_deterministic_and_checkpoint_at_lowest_selection_loss(self) -> None:
        first = heads.train_head(self.train, self.select, head_set="B1", head="split", seed=7, epochs=6)
        second = heads.train_head(self.train, self.select, head_set="B1", head="split", seed=7, epochs=6)
        self.assertEqual(first["state"], second["state"])
        self.assertEqual(first["epochs"], second["epochs"])
        self.assertEqual(len(first["epochs"]), 6)
        losses = [e["select_loss"] for e in first["epochs"]]
        self.assertEqual(first["best_epoch"], losses.index(min(losses)))
        positives = first["rows"]["train_positives"]
        self.assertAlmostEqual(first["pos_weight"], (first["rows"]["train"] - positives) / positives)
        other = heads.train_head(self.train, self.select, head_set="B1", head="split", seed=19, epochs=6)
        self.assertNotEqual(first["state"], other["state"])

    def test_scorer_separates_and_refuses_rows_outside_its_set(self) -> None:
        payload = heads.train_head_set(self.train, self.select, head_set="B1", seed=7, epochs=20)
        scorer = heads.Scorer(payload)
        rows = [row("p", "split", signal=0.9), row("n", "split", signal=0.1), row("m", "merge", signal=0.9),
                row("k", "merge", signal=0.1)]
        out = scorer(rows)
        self.assertEqual(set(out), {"p", "n", "m", "k"})
        self.assertGreaterEqual(out["p"], 0.5)
        self.assertLess(out["n"], 0.5)
        self.assertGreaterEqual(out["m"], 0.5)
        self.assertLess(out["k"], 0.5)
        with self.assertRaises(heads.P2HeadsError):
            scorer([row("h", "hc_m", signal=0.9)])

    def test_held_out_loss_equals_the_selection_loss_of_the_kept_epoch(self) -> None:
        payload = heads.train_head(self.train, self.select, head_set="B1", head="merge", seed=7, epochs=4)
        reading = heads.held_out_loss(payload, self.select)
        self.assertAlmostEqual(reading["loss"], payload["epochs"][payload["best_epoch"]]["select_loss"], places=5)
        self.assertEqual(reading["rows"], payload["rows"]["select"])
        self.assertEqual(heads.held_out_loss(payload, [])["loss"], None)

    def test_single_class_and_house_split_are_refused(self) -> None:
        one = [group("t0", 10, [row("a", "split", signal=0.5)], set())]
        with self.assertRaises(heads.P2HeadsError):
            heads.train_head(one, [], head_set="B1", head="split", seed=7, epochs=1)
        with self.assertRaises(heads.P2HeadsError):
            heads.split_groups(one, train_houses=["t1"], select_houses=["s0"])

    def test_no_selection_rows_stops_the_training(self) -> None:
        # review of 2026-12-07, item 16: no checkpoint is selected on the training loss
        with self.assertRaisesRegex(heads.P2HeadsError, "no_selection_rows:B1:split"):
            heads.train_head(self.train, [], head_set="B1", head="split", seed=7, epochs=1)
        self.assertEqual(heads.selection_rows([], "B1"), {head: 0 for head in heads.HEADS})
        self.assertTrue(all(n > 0 for n in heads.selection_rows(self.select, "B1").values()))


class Checks(unittest.TestCase):
    def test_coverage_counts_positives_houses_and_hc(self) -> None:
        rows = [row("a", "split", signal=0.9), row("b", "hc_s", signal=0.9), row("c", "hc_m", signal=0.9)]
        groups = [group(f"t{n}", 10, rows, {"a", "b", "c"}) for n in range(3)]
        report = heads.coverage(groups, "HC")
        self.assertEqual(report["heads"]["split"]["positives"], 6)
        self.assertEqual(report["heads"]["split"]["positives_by_type"], {"hc_s": 3, "split": 3})
        self.assertEqual(report["heads"]["merge"]["houses_with_positives"], 3)
        self.assertEqual(report["hc_positives"], 6)
        self.assertEqual(report["status"], "ruling")
        self.assertNotIn("hc_positives", heads.coverage(groups, "B1"))

    def test_imitation_is_not_applicable_for_b1_and_learns_the_hc_m_rank(self) -> None:
        houses = [f"t{n}" for n in range(3)]
        b1 = separable_groups(houses)
        report = heads.imitation(b1, [], head_set="B1", epochs=2)
        self.assertEqual(report["status"], "not_applicable")
        self.assertIn("accepts every split row", report["heads"]["split"]["reason"])
        hc = []
        for house in houses:
            for tick in range(6):
                rows = [row(f"{house}|{tick}|{n}", "hc_m", signal=0.6, rank=1 + n % 3) for n in range(6)]
                rows += [row(f"{house}|{tick}|s{n}", "split", signal=0.5) for n in range(2)]
                hc.append(group(house, tick * 10, rows, set()))
        report = heads.imitation(hc, [], head_set="HC", epochs=20)
        self.assertEqual(report["heads"]["split"]["status"], "not_applicable")
        self.assertEqual(report["heads"]["merge"]["rule_accepted"], 36)
        self.assertEqual(report["heads"]["merge"]["status"], "pass")
        self.assertEqual(report["status"], "pass")

    def test_agreement_and_status(self) -> None:
        self.assertEqual(heads.class_balanced_agreement([True, False, False], [True, True, False]), 0.75)
        self.assertIsNone(heads.class_balanced_agreement([True], [True]))
        self.assertEqual(heads.imitation_status(0.995), "pass")
        self.assertEqual(heads.imitation_status(0.96), "partial")
        self.assertEqual(heads.imitation_status(0.9), "ruling")
        self.assertEqual(heads.imitation_status(None), "not_applicable")


class Protocol(unittest.TestCase):
    def test_protocol_file_states_the_recipe(self) -> None:
        import json

        protocol = json.loads((ROOT / "configs" / "p2" / "p2_03b_protocol.json").read_text(encoding="utf-8"))
        heads.validate_protocol(protocol)
        protocol["heads"]["epochs"] = 30
        with self.assertRaises(heads.P2HeadsError):
            heads.validate_protocol(protocol)


class Outputs(unittest.TestCase):
    def test_groups_from_outputs_checks_seals_and_label_cover(self) -> None:
        rows = [row("10|split|e1|s2", "split", signal=0.5)]
        entry = {**cands.seal_rows(None, 10, rows), "candidates": rows}
        labels = [{"tick": 10, "seal": entry["seal"], "labels": {"10|split|e1|s2": {"positive": True}}}]
        groups = heads.groups_from_outputs({"candidates": [entry], "labels": labels}, episode="e", house="h")
        self.assertEqual((groups[0]["tick"], groups[0]["house"]), (10, "h"))
        bad = [{**labels[0], "seal": "0" * 64}]
        with self.assertRaises(heads.P2HeadsError):
            heads.groups_from_outputs({"candidates": [entry], "labels": bad}, episode="e", house="h")
        short = [{**labels[0], "labels": {}}]
        with self.assertRaises(heads.P2HeadsError):
            heads.groups_from_outputs({"candidates": [entry], "labels": short}, episode="e", house="h")


if __name__ == "__main__":
    unittest.main()
