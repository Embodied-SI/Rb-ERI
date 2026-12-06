"""P2-02h view-gallery scoring (``identity_revision.p2_02h_gallery``) on hand-built views and rows.

The event fixture: a bowl X seen before its move at ticks 2, 5 and 15 (descriptor e1), reappearing at tick 20 with
a view orthogonal to e1 and seen again at tick 22 at cosine 0.8; a second bowl, a book, a wall and a cup compete.
The cup is seen at tick 22 in the same frame as X, so it stops being eligible from k = 2 on.  Expected scores are
worked out by hand in the comments.
"""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_02h_gallery as g  # noqa: E402

BOWL = "Bowl|surface|1|1"
BOWL2 = "Bowl|surface|2|2"
BOOK = "Book|surface|3|3"
WALL = "wall|1|0.00|0.00|1.00|0.00"
CUP = "Cup|surface|4|4"
FULL = {"top": 0, "left": 0, "side": 224, "longer_side": 120}
SMALL = {"top": 10, "left": 10, "side": 60, "longer_side": 20}


def view(key: str, tick: int, label: str, pixels: int = 400, window: dict | None = None) -> dict:
    return {"key": key, "tick": tick, "label": label, "pixels": pixels, "slot": 0, "mask_sha256": "0" * 64,
            "window": dict(window or FULL)}


def vec(*values: float) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array / np.linalg.norm(array)


E1 = vec(1, 0, 0, 0)
E2 = vec(0, 1, 0, 0)
E3 = vec(0, 0, 1, 0)


def event_fixture() -> tuple[dict, list[dict], dict]:
    views = [
        view("x2", 2, BOWL, 300), view("x5", 5, BOWL, 500), view("x15", 15, BOWL, 250),
        view("b8", 8, BOWL2), view("k9", 9, BOOK), view("w10", 10, WALL), view("c3", 3, CUP),
        view("x20", 20, BOWL), view("x22", 22, BOWL), view("c22", 22, CUP), view("k21", 21, BOOK),
    ]
    fp = {"x2": E1, "x5": E1, "x15": E1, "b8": E2, "k9": vec(0.6, 0.8, 0, 0), "w10": E3, "c3": E1,
          "x20": E2, "x22": vec(0.8, 0.6, 0, 0), "c22": E1, "k21": E2}
    cp = dict(fp, x20=E1)  # the crop descriptor recovers the reappearance view
    event = {"object": BOWL, "tick": 20, "reappearance_key": "x20"}
    return event, views, {"FP": fp, "CP": cp}


class Constants(unittest.TestCase):
    def test_protocol_file_matches_the_module(self) -> None:
        protocol = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_02h_protocol.json").read_text(encoding="utf-8"))
        g.validate_protocol(protocol)
        self.assertEqual(protocol["sample"]["events"], 91)
        self.assertEqual(g.TAU_GRID[0], 0.40)
        self.assertEqual(g.TAU_GRID[-1], 0.90)
        self.assertIn(g.BASELINE_TAU, g.TAU_GRID)

    def test_a_changed_constant_is_refused(self) -> None:
        protocol = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_02h_protocol.json").read_text(encoding="utf-8"))
        protocol["baseline"] = {"cell": "FP-R0", "tau": 0.55}
        with self.assertRaisesRegex(g.P2GalleryError, "protocol_differs:baseline"):
            g.validate_protocol(protocol)

    def test_baseline_is_the_frozen_merge_gate_and_horizon_is_hc10(self) -> None:
        from identity_revision import p2_02_errors, p2_02_oracle

        self.assertEqual(g.BASELINE_TAU, p2_02_oracle.OG_SYMPTOMS["merge_cosine_min"])
        self.assertEqual(g.QUERY_OFFSETS, p2_02_errors.HC_DELAY_FRAMES)


class Views(unittest.TestCase):
    def test_competitor_classes(self) -> None:
        self.assertEqual(g.competitor_class(BOWL2, BOWL), "same_type")
        self.assertEqual(g.competitor_class(BOOK, BOWL), "other_type")
        self.assertEqual(g.competitor_class(WALL, BOWL), "structural")
        self.assertEqual(g.competitor_class("room|3", BOWL), "structural")
        self.assertEqual(g.competitor_class("door|2|3", BOWL), "structural")

    def test_gallery_takes_largest_views_ten_ticks_apart(self) -> None:
        views = [view("a", 1, BOWL, 100), view("b", 3, BOWL, 300), view("c", 12, BOWL, 300), view("d", 30, BOWL, 50),
                 view("e", 40, BOWL, 200), view("f", 45, BOWL, 400)]
        # by size: f(45) taken; b(3) taken; c(12) 9 ticks from b; e(40) 5 from f; a(1) 2 from b; d(30) taken
        self.assertEqual(g.select_gallery(views), ["f", "b", "d"])
        self.assertEqual(g.select_gallery(views, cap=2), ["f", "b"])

    def test_frame_views_label_windows_and_checks(self) -> None:
        masks = np.zeros((2, 224, 224), dtype=bool)
        masks[0, 10:30, 10:30] = True   # 400 px, tight side 20 -> crop side 60
        masks[1, 0:200, 0:200] = True   # 40,000 px -> the whole frame
        fragments = [{"fragment_id": "fragment:0000", "pixel_count": 400, "mask_sha256": "a"},
                     {"fragment_id": "fragment:0001", "pixel_count": 40000, "mask_sha256": "b"}]
        labels = {"d1|fragment:0000": BOWL}
        rows, unlabelled = g.frame_views(7, "d1", fragments, masks, ["a", "b"], labels)
        self.assertEqual(unlabelled, 1)
        self.assertEqual([(r["key"], r["tick"], r["label"], r["pixels"], r["slot"]) for r in rows],
                         [("d1|fragment:0000", 7, BOWL, 400, 0)])
        self.assertEqual(rows[0]["window"]["side"], 60)
        self.assertTrue(g.needs_crop_pass(rows[0]))
        with self.assertRaisesRegex(g.P2GalleryError, "mask_digest_differs"):
            g.frame_views(7, "d1", fragments, masks, ["a", "x"], labels)
        fragments[0]["pixel_count"] = 401
        with self.assertRaisesRegex(g.P2GalleryError, "mask_pixels_differ"):
            g.frame_views(7, "d1", fragments, masks, ["a", "b"], labels)

    def test_check_event_k1(self) -> None:
        _, views, _ = event_fixture()
        by_key = {v["key"]: v for v in views}
        event = {"object": BOWL, "tick": 20, "reappearance_key": "x20"}
        self.assertEqual(g.check_event(event, by_key, {BOWL: ["x2", "x5"]}), [])
        self.assertEqual(g.check_event(event, by_key, {BOWL: ["x2", "x22"]}), ["pre_move_key:x22"])
        self.assertEqual(g.check_event(event, by_key, {BOWL: ["b8"]}), ["pre_move_key:b8"])
        self.assertEqual(g.check_event(event, by_key, {}), ["no_pre_move_keys"])
        self.assertEqual(g.check_event(dict(event, reappearance_key="x22"), by_key, {BOWL: ["x2"]}),
                         ["reappearance_key:x22"])


class CropTable(unittest.TestCase):
    def test_full_frame_views_take_f_and_refused_crops_fall_back(self) -> None:
        views = [view("a", 1, BOWL, 400, FULL), view("b", 2, BOWL, 250, SMALL), view("c", 3, BOWL, 150, SMALL)]
        raw_f = {"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [0.5, 0.5]}
        raw_c = {"b": [1.0, 1.0], "c": [float("nan"), 0.0]}
        table, counts = g.crop_table(views, raw_f, raw_c)
        np.testing.assert_allclose(table["a"], [1.0, 0.0])
        np.testing.assert_allclose(table["b"], [1.0, 1.0])
        np.testing.assert_allclose(table["c"], [0.5, 0.5])
        self.assertEqual(counts, {"crop_views": 2, "fallback_to_f": 1, "fallback_per_bin": {"S2": 1}})
        with self.assertRaisesRegex(g.P2GalleryError, "crop_view_not_encoded"):
            g.crop_table(views, raw_f, {"b": [1.0, 1.0]})

    def test_project_table_batches_in_key_order(self) -> None:
        calls = []

        def projector(rows):
            calls.append(len(rows))
            return [list(np.asarray(r) / np.linalg.norm(r)) for r in rows]

        out = g.project_table({"b": [0.0, 2.0], "a": [3.0, 0.0], "c": [1.0, 1.0]}, projector, batch=2)
        self.assertEqual(calls, [2, 1])
        np.testing.assert_allclose(out["a"], [1.0, 0.0])
        np.testing.assert_allclose(out["c"], [math.sqrt(0.5), math.sqrt(0.5)])


class ScoreEvent(unittest.TestCase):
    def setUp(self) -> None:
        event, views, vectors = event_fixture()
        self.row = g.score_event(event, views, vectors, episode_id="house-a")

    def test_header(self) -> None:
        row = self.row
        self.assertEqual((row["object"], row["tick"], row["type"], row["largest_pre_move_px"], row["stratum"]),
                         (BOWL, 20, "Bowl", 500, "from_392"))
        self.assertEqual(row["query_views"], [1, 1] + [2] * 9)
        self.assertEqual(row["competitors"], {"same_type": 1, "other_type": 2, "structural": 1})

    def test_moved_object_scores(self) -> None:
        cells = self.row["cells"]
        # k = 0: Q_0 = {x20 = e2}, mean A_X = e1, gallery {x5, x15} = e1 -> every FP rule scores 0
        self.assertEqual([cells[c]["x"][0] for c in ("FP-R0", "FP-R1", "FP-R2")], [0.0, 0.0, 0.0])
        # k = 2: Q_2 = {e2, (0.8, 0.6)}; mean (0.4, 0.8) -> cos with e1 = 0.4 / sqrt(0.8); best single view 0.8
        self.assertAlmostEqual(cells["FP-R0"]["x"][2], round(0.4 / math.sqrt(0.8), 6))
        self.assertEqual(cells["FP-R1"]["x"][2], 0.8)
        self.assertEqual(cells["FP-R2"]["x"][2], 0.8)
        self.assertEqual(cells["FP-R1"]["x"][10], 0.8)
        # CP: the crop recovers x20 (e1), so every CP rule scores 1 at k = 0
        self.assertEqual([cells[c]["x"][0] for c in ("CP-R0", "CP-R1", "CP-R2")], [1.0, 1.0, 1.0])

    def test_competitor_maxima_and_covisibility(self) -> None:
        fp_r1 = self.row["cells"]["FP-R1"]
        # k = 0: bowl 2 (e2) scores 1 with x20; book (0.6, 0.8) 0.8; the cup (mean e1) 0; the wall 0
        self.assertEqual(fp_r1["max"]["same_type"][0], 1.0)
        self.assertEqual(fp_r1["max"]["other_type"][0], 0.8)
        self.assertEqual(fp_r1["max"]["structural"][0], 0.0)
        # k = 2: the book's best view is x22 at 0.96; the cup is in x22's frame and no longer eligible
        self.assertEqual(fp_r1["max"]["other_type"][2], 0.96)
        self.assertEqual(fp_r1["top"], BOWL2)
        cp_r1 = self.row["cells"]["CP-R1"]
        # CP at k = 0: x20 = e1 matches the cup's mean e1 exactly (the cup is still eligible at k = 0 and 1)
        self.assertEqual(cp_r1["max"]["other_type"][0], 1.0)
        self.assertEqual(cp_r1["max"]["other_type"][1], 1.0)
        # k = 2: the cup drops out; the book scores 0.96 with x22 as under FP
        self.assertEqual(cp_r1["max"]["other_type"][2], 0.96)

    def test_flags_at_k10(self) -> None:
        self.assertEqual(g.flags(self.row, "FP-R1", 0.6),
                         {"recall": True, "fa_cross": True, "fa_same": True, "fa_structural": False, "rank1": False})
        self.assertEqual(g.flags(self.row, "FP-R1", 0.85)["recall"], False)
        self.assertEqual(g.flags(self.row, "FP-R1", 0.85)["fa_cross"], True)

    def test_offset_curve(self) -> None:
        curve = g.offset_curve([self.row], "FP-R1", 0.6)
        self.assertEqual(curve[:3], [0.0, 0.0, 1.0])

    def test_missing_views_are_refused(self) -> None:
        event, views, vectors = event_fixture()
        with self.assertRaisesRegex(g.P2GalleryError, "moved_object_has_no_view_at_t"):
            g.score_event(dict(event, tick=19), [v for v in views if v["key"] != "x20"], vectors, episode_id="h")
        with self.assertRaisesRegex(g.P2GalleryError, "moved_object_has_no_view_before_t"):
            g.score_event(event, [v for v in views if not (v["label"] == BOWL and v["tick"] < 20)], vectors,
                          episode_id="h")


def synthetic_row(house: str, n: int, cells: dict[str, tuple[float, float, float]]) -> dict:
    """A row with constant scores over k: cells[cell] = (x, cross-type maximum, same-type maximum)."""

    row = {"episode_id": house, "object": f"Obj|{n}", "tick": 100 + n, "stratum": "below_392",
           "query_views": [1] * 11, "competitors": {"same_type": 1, "other_type": 1, "structural": 1}, "cells": {}}
    for cell in g.CELLS:
        x, cross, same = cells.get(cell, (0.3, 0.5, 0.5))
        row["cells"][cell] = {"x": [x] * 11, "max": {"same_type": [same] * 11, "other_type": [cross] * 11,
                                                   "structural": [0.1] * 11}, "top": None}
    return row


class Rule(unittest.TestCase):
    def rows(self) -> list[dict]:
        cells = {
            "FP-R0": (0.55, 0.50, 0.50),  # baseline: no recall at 0.60, no cross-type false acceptance
            "CP-R1": (0.75, 0.62, 0.99),  # tau* 0.65 (same type ignored); recall 1 -> carried
            "FP-R1": (0.80, 0.85, 0.50),  # tau* 0.90; recall 0 -> not carried
            "FP-R2": (0.95, 0.95, 0.50),  # no grid value keeps cross-type acceptances at 0
        }
        return [synthetic_row(f"house-{h}", n, cells) for h in range(3) for n in range(4)]

    def test_registered_rule(self) -> None:
        rule = g.registered_rule(self.rows(), iterations=500)
        self.assertEqual(rule["baseline"]["recall"], 0)
        self.assertEqual(rule["baseline"]["fa_cross"], 0)
        self.assertEqual(rule["cells"]["CP-R1"]["tau_star"], 0.65)
        self.assertTrue(rule["cells"]["CP-R1"]["carried"])
        self.assertEqual(rule["cells"]["CP-R1"]["recall_gain"]["point"], 1.0)
        self.assertEqual(rule["cells"]["FP-R1"]["tau_star"], 0.90)
        self.assertFalse(rule["cells"]["FP-R1"]["carried"])
        self.assertIsNone(rule["cells"]["FP-R2"]["tau_star"])
        self.assertFalse(rule["cells"]["FP-R2"]["carried"])
        self.assertEqual(rule["cells"]["CP-R0"]["tau_star"], 0.55)
        self.assertFalse(rule["cells"]["CP-R0"]["carried"])
        self.assertEqual(rule["carried"], ["CP-R1"])
        self.assertEqual(rule["tau_star"], {"CP-R1": 0.65})

    def test_summary_tables(self) -> None:
        rows = self.rows()
        rule = g.registered_rule(rows, iterations=200)
        summary = g.summarise(rows, rule)
        self.assertEqual((summary["events"], summary["houses"]), (12, 3))
        self.assertEqual(summary["events_per_stratum"], {"below_392": 12, "from_392": 0})
        cell = summary["cells"]["CP-R1"]
        self.assertEqual(cell["tau_star"], 0.65)
        self.assertEqual(cell["offset_curve"]["tau_star"], [1.0] * 11)
        at = next(entry for entry in cell["grid"] if entry["tau"] == 0.65)
        self.assertEqual(at["all"], {"events": 12, "recall": 12, "fa_cross": 0, "fa_same": 12, "fa_structural": 0,
                                     "rank1": 0})

    def test_duplicate_rows_are_refused(self) -> None:
        rows = self.rows()
        with self.assertRaisesRegex(g.P2GalleryError, "event_row_duplicate"):
            g.iter_rows([rows[:2], rows[1:3]])


if __name__ == "__main__":
    unittest.main()
