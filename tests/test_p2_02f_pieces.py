"""P2-02f pieces core (``identity_revision.p2_02f_pieces``) on synthetic masks and history logs.

Covers the pair relations, the piece groups of one frame (keeper and largest), the outcomes against P2-02's ledger,
the folds of pieces (deduplication and oracle MERGE) with the check against P2-02's own counter, the floor holdings,
the replay of a whole run against ``p2_02_errors.analyse_run`` and the summaries.  CPU only, no file is read.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_02_errors as errors  # noqa: E402
from identity_revision import p2_02f_pieces as pieces  # noqa: E402

CABINET = "Dresser|3|1"
MUG = "Mug|3|4"
FLOOR = "room|3"
WALL = "wall|3|0.00|0.00|4.00|0.00"
D1, D2 = "a" * 64, "b" * 64


def box(top: int, left: int, bottom: int, right: int, shape: tuple[int, int] = (20, 20)) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def key(digest: str, fragment: str) -> str:
    return errors.evidence_key(digest, fragment)


def record(tick: int, digest: str, operations: list[dict], folds: list[tuple[str, str]] = ()) -> dict:
    return {"tick": tick, "frame_digest": digest, "operations": operations,
            "post_maintenance": {"dormancy": [], "dedup": [{"canonical_entity_id": c, "folded_entity_id": f}
                                                         for c, f in folds]}}


def op(atom: str, entity: str, fragment: str | None = None) -> dict:
    return {"atom": atom, "entity_id": entity, "fragment_id": fragment}


class Relations(unittest.TestCase):
    def test_four_relations(self) -> None:
        big = box(0, 0, 10, 10)
        self.assertEqual(pieces.pair_relation(big, box(2, 2, 4, 4))["relation"], "nested")
        self.assertEqual(pieces.pair_relation(big, box(5, 5, 15, 15))["relation"], "overlapping")
        self.assertEqual(pieces.pair_relation(big, box(0, 10, 10, 15))["relation"], "touching")
        self.assertEqual(pieces.pair_relation(big, box(12, 12, 15, 15))["relation"], "apart")
        diagonal = pieces.pair_relation(box(0, 0, 5, 5), box(5, 5, 8, 8))  # corner contact is not a 4-neighbour
        self.assertEqual(diagonal["relation"], "apart")

    def test_nested_threshold_and_numbers(self) -> None:
        big = box(0, 0, 10, 10)
        small = box(0, 0, 10, 1)  # 10 px, all inside
        out = pieces.pair_relation(big, small)
        self.assertEqual((out["relation"], out["containment"], out["iou"], out["size_ratio"]), ("nested", 1.0, 0.1, 0.1))
        part = box(0, 9, 10, 11)  # 20 px, 10 inside: containment 0.5
        self.assertEqual(pieces.pair_relation(big, part)["relation"], "overlapping")
        nine = box(0, 9, 9, 11)  # 18 px, 9 inside -> 0.5
        self.assertEqual(pieces.pair_relation(big, nine)["relation"], "overlapping")
        almost = np.zeros((20, 20), dtype=bool)
        almost[0, 0:9] = True
        almost[0, 10] = True  # 10 px, 9 inside big -> 0.9
        self.assertEqual(pieces.pair_relation(big | box(0, 0, 1, 9), almost)["relation"], "nested")

    def test_refusals(self) -> None:
        with self.assertRaises(pieces.P2PiecesError):
            pieces.pair_relation(box(0, 0, 2, 2), np.zeros((20, 20), dtype=bool))
        with self.assertRaises(pieces.P2PiecesError):
            pieces.pair_relation(box(0, 0, 2, 2), box(0, 0, 2, 2, shape=(10, 10)))


class Groups(unittest.TestCase):
    def frame(self) -> list[dict]:
        masks = np.stack([box(0, 0, 10, 10), box(2, 2, 4, 4), box(12, 0, 20, 5), box(12, 5, 20, 10), box(15, 15, 18, 18),
                          box(0, 15, 3, 18)])
        ids = ["fragment:0000", "fragment:0001", "fragment:0002", "fragment:0003", "fragment:0004", "fragment:0005"]
        labels = dict(zip(ids, [CABINET, CABINET, FLOOR, FLOOR, MUG, None]))
        counts = {f: int(m.sum()) for f, m in zip(ids, masks)}
        object_pixels = {f: float(counts[f]) for f in ids}
        object_pixels["fragment:0000"] = 3.0  # the large piece is mostly background: the small one is the X1 keeper
        return pieces.frame_groups(tick=4, frame_digest=D1, fragment_ids=ids, masks=masks, labels=labels,
                                   object_pixels=object_pixels, pixel_counts=counts)

    def test_groups_of_one_frame(self) -> None:
        groups = self.frame()
        self.assertEqual([(g["label"], g["scope"], g["type"], g["relation"]) for g in groups],
                         [(CABINET, "object", "Dresser", "nested"), (FLOOR, "floor", "room", "touching")])
        cabinet = groups[0]
        self.assertEqual((cabinet["keeper"], cabinet["largest"]), ("fragment:0001", "fragment:0000"))
        self.assertEqual(groups[1]["keeper"], "fragment:0002")  # equal pixels: the X1 order falls back to the ID
        table = pieces.pair_table(groups)
        self.assertEqual(table, {(D1, "fragment:0000", "fragment:0001"): "nested",
                                 (D1, "fragment:0002", "fragment:0003"): "touching"})

    def test_group_relation_is_the_closest_pair(self) -> None:
        masks = np.stack([box(0, 0, 10, 10), box(2, 2, 4, 4), box(12, 12, 14, 14)])
        ids = ["f0", "f1", "f2"]
        groups = pieces.frame_groups(tick=1, frame_digest=D1, fragment_ids=ids, masks=masks,
                                     labels={f: MUG for f in ids}, object_pixels={f: 1.0 for f in ids},
                                     pixel_counts={f: int(m.sum()) for f, m in zip(ids, masks)})
        self.assertEqual(len(groups[0]["pairs"]), 3)
        self.assertEqual(groups[0]["relation"], "nested")

    def test_scopes_and_bins(self) -> None:
        self.assertEqual([pieces.scope_of(k) for k in (MUG, FLOOR, WALL, "Egg|3|2|EggCracked_0")],
                         ["object", "floor", "structural", "structural"])
        self.assertEqual([pieces.type_of(k) for k in (MUG, FLOOR, "Dresser|4|1___2", "Mug|surface|2|4")],
                         ["Mug", "room", "Dresser", "Mug"])
        self.assertEqual([pieces.floor_bin(n) for n in (1, 2, 3, 4, 5, 6, 40)], ["1", "2", "3", "4-5", "4-5", "6+", "6+"])
        self.assertEqual([pieces.ratio_bin(r) for r in (0.01, 0.05, 0.19, 0.2, 0.7)],
                         ["<0.05", "0.05-0.2", "0.05-0.2", "0.2-0.5", ">=0.5"])


class Outcomes(unittest.TestCase):
    def ledger(self) -> errors.IdentityLedger:
        labels = {key(D1, "p0"): MUG, key(D1, "w0"): WALL}
        ledger = errors.IdentityLedger(labels)
        ledger.apply_log_record(record(1, D1, [op("BIRTH", "e_mug", "p0"), op("BIRTH", "e_wall", "w0")]), recall=None)
        ledger.close_tick(1)
        return ledger

    def group(self, ids: list[str], keeper: str, largest: str) -> dict:
        return {"tick": 2, "frame_digest": D2, "label": MUG, "scope": "object", "relation": "nested", "pieces": ids,
                "keeper": keeper, "largest": largest, "pairs": []}

    def test_one_to_carrier(self) -> None:
        group = self.group(["q0", "q1", "q2"], keeper="q0", largest="q1")
        out = pieces.group_outcome(group, [op("BIND", "e_mug", "q1"), op("BIRTH", "e_new", "q0"),
                                           op("RETRACT", "e_old")], self.ledger())
        self.assertEqual(out["outcomes"], {"q0": "birth", "q1": "carrier", "q2": "uncommitted"})
        self.assertEqual((out["group_outcome"], out["winner_is_keeper"], out["winner_is_largest"],
                          out["keeper_among_winners"]), ("one_to_carrier", False, True, False))

    def test_none_and_no_carrier(self) -> None:
        group = self.group(["q0", "q1"], keeper="q0", largest="q0")
        out = pieces.group_outcome(group, [op("REACTIVATE", "e_wall", "q0")], self.ledger())
        self.assertEqual((out["outcomes"]["q0"], out["group_outcome"], out["winner_is_keeper"]),
                         ("other", "none_to_carrier", None))
        fresh = errors.IdentityLedger({})
        out = pieces.group_outcome(group, [op("BIRTH", "e1", "q0"), op("BIRTH", "e2", "q1")], fresh)
        self.assertEqual(out["group_outcome"], "no_carrier")

    def test_several_to_carriers(self) -> None:
        ledger = self.ledger()
        ledger.labels[key(D2, "p1")] = MUG
        ledger.apply_log_record(record(2, D2, [op("BIRTH", "e_mug2", "p1")]), recall={"p1": []})
        ledger.close_tick(2)
        group = {**self.group(["q0", "q1"], keeper="q1", largest="q0"), "tick": 3}
        out = pieces.group_outcome(group, [op("BIND", "e_mug", "q0"), op("BIND", "e_mug2", "q1")], ledger)
        self.assertEqual((out["group_outcome"], out["keeper_among_winners"], out["winner_is_keeper"]),
                         ("several_to_carriers", True, None))

    def test_unknown_atom_refused(self) -> None:
        with self.assertRaises(pieces.P2PiecesError):
            pieces.group_outcome(self.group(["q0", "q1"], "q0", "q0"), [op("SPLIT", "e", "q0")], self.ledger())


class Runs(unittest.TestCase):
    """Two frames.  Frame 1 (tick 1): a mug in two nested pieces (m0, m1) and the floor in two touching pieces (f0,
    f1), each piece born as its own record; the deduplication folds the two mug records and the two floor records.
    Frame 2 (tick 2): the mug again in two pieces; one binds to the mug record, the other is born."""

    def setUp(self) -> None:
        self.labels = {key(D1, "m0"): MUG, key(D1, "m1"): MUG, key(D1, "f0"): FLOOR, key(D1, "f1"): FLOOR,
                       key(D2, "m0"): MUG, key(D2, "m1"): MUG}
        self.log = [record(1, D1, [op("BIRTH", "e1", "m0"), op("BIRTH", "e2", "m1"), op("BIRTH", "e3", "f0"),
                                   op("BIRTH", "e4", "f1")], folds=[("e1", "e2"), ("e3", "e4")]),
                    record(2, D2, [op("BIND", "e1", "m1"), op("BIRTH", "e5", "m0")])]
        self.history = {"transaction_log": self.log, "labels": self.labels, "totals": {MUG: 4},
                        "recall_births": {"2": {"m0": ["e1"]}}, "oracle_edits_by_tick": {}}
        frame1 = [{"tick": 1, "frame_digest": D1, "label": MUG, "scope": "object", "relation": "nested",
                   "pieces": ["m0", "m1"], "keeper": "m0", "largest": "m0",
                   "pairs": [{"a": "m0", "b": "m1", "relation": "nested", "size_ratio": 0.1}]},
                  {"tick": 1, "frame_digest": D1, "label": FLOOR, "scope": "floor", "relation": "touching",
                   "pieces": ["f0", "f1"], "keeper": "f0", "largest": "f0",
                   "pairs": [{"a": "f0", "b": "f1", "relation": "touching", "size_ratio": 0.9}]}]
        frame2 = [{"tick": 2, "frame_digest": D2, "label": MUG, "scope": "object", "relation": "apart",
                   "pieces": ["m0", "m1"], "keeper": "m0", "largest": "m1",
                   "pairs": [{"a": "m0", "b": "m1", "relation": "apart", "size_ratio": 0.5}]}]
        self.groups = frame1 + frame2
        self.table = pieces.pair_table(self.groups)

    def released(self, history: dict) -> dict:
        return errors.analyse_run(history["transaction_log"], labels=history["labels"], totals=history["totals"],
                                  recall_by_tick={int(t): v for t, v in history["recall_births"].items()},
                                  oracle_edits_by_tick={int(t): v for t, v in history["oracle_edits_by_tick"].items()},
                                  continuity_events=[], pre_move_keys={}, max_pre_move_pixels={})

    def test_replay(self) -> None:
        run = pieces.replay_run(self.history, groups=self.groups, table=self.table,
                                released_analysis=self.released(self.history))
        self.assertEqual([o["group_outcome"] for o in run["outcomes"]], ["no_carrier", "no_carrier", "one_to_carrier"])
        self.assertEqual(run["outcomes"][2]["outcomes"], {"m0": "birth", "m1": "carrier"})
        self.assertEqual((run["outcomes"][2]["winner_is_keeper"], run["outcomes"][2]["winner_is_largest"]), (False, True))
        self.assertEqual([(f["kind"], f["scope"], f["relation"], f["pairs"], f["types"]) for f in run["folds"]],
                         [("dedup", "object", "nested", 1, ["Mug"]), ("dedup", "floor", "touching", 1, ["room"])])
        self.assertEqual([o["type"] for o in run["outcomes"]], ["Mug", "room", "Mug"])
        self.assertEqual(run["floor"], {FLOOR: {"evidence": 2, "holders": 1, "carriers": 1, "largest_holder": 2,
                                                "largest_holder_share": 1.0}})
        checks = run["checks"]
        self.assertEqual((checks["fold_pairs_missing_from_table"], checks["object_piece_folds"],
                          checks["part_whole_double_folds"], checks["analysis_reproduced"]), (0, 1, 1, True))
        self.assertTrue(pieces.run_checks_passed(checks))

    def test_released_analysis_mismatch_and_missing_pair(self) -> None:
        released = self.released(self.history)
        released["conflation"]["records"] += 1
        run = pieces.replay_run(self.history, groups=self.groups, table={}, released_analysis=released)
        self.assertEqual((run["checks"]["analysis_differing"], run["checks"]["fold_pairs_missing_from_table"]),
                         (["conflation"], 2))
        self.assertFalse(pieces.run_checks_passed(run["checks"]))

    def test_oracle_merge_fold_and_frame_digest_guard(self) -> None:
        history = {**self.history, "transaction_log": [record(1, D1, self.log[0]["operations"], folds=[("e3", "e4")]),
                                                       self.log[1]],
                   "oracle_edits_by_tick": {"1": [{"kind": "merge", "canonical": "e1", "sources": ["e2"]}]}}
        run = pieces.replay_run(history, groups=self.groups, table=self.table, released_analysis=self.released(history))
        self.assertEqual([(f["kind"], f["scope"]) for f in run["folds"]], [("dedup", "floor"), ("merge", "object")])
        self.assertTrue(pieces.run_checks_passed(run["checks"]))
        wrong = [{**self.groups[0], "frame_digest": D2}]
        with self.assertRaises(pieces.P2PiecesError):
            pieces.replay_run(self.history, groups=wrong, table=self.table)

    def test_summaries(self) -> None:
        run = pieces.replay_run(self.history, groups=self.groups, table=self.table)
        summary = pieces.summarise_run(run)
        self.assertEqual(summary["group_outcomes"], {"floor:touching:no_carrier": 1, "object:apart:one_to_carrier": 1,
                                                     "object:nested:no_carrier": 1})
        self.assertEqual(summary["winner_is_keeper"], {"object:apart:False": 1})
        self.assertEqual(summary["folds"], {"dedup:floor:touching": 1, "dedup:object:nested": 1})
        self.assertEqual(summary["folds_by_kind_scope_type"], {"dedup:floor:room": 1, "dedup:object:Mug": 1})
        self.assertEqual(summary["group_outcomes_by_scope_type"],
                         {"floor:room:no_carrier": 1, "object:Mug:no_carrier": 1, "object:Mug:one_to_carrier": 1})
        self.assertEqual(summary["floor_end"]["rooms_with_several_holders"], 0)
        frames = pieces.summarise_frames(self.groups, [2, 0], {"fragments": 6})
        self.assertEqual(frames["groups_by_scope_relation"], {"floor:touching": 1, "object:apart": 1, "object:nested": 1})
        self.assertEqual(frames["floor"]["pieces_per_floor_frame"], {"2": 1})
        self.assertEqual(frames["nested_pairs_by_scope_size_ratio"], {"object:0.05-0.2": 1})
        self.assertEqual(frames["groups_by_scope_type_relation"],
                         {"floor:room:touching": 1, "object:Mug:apart": 1, "object:Mug:nested": 1})
        self.assertEqual(frames["pieces_in_groups_by_scope_type"], {"floor:room": 2, "object:Mug": 4})
        total = pieces.add_counts({}, summary)
        total = pieces.add_counts(total, summary)
        self.assertEqual(total["folds"]["dedup:object:nested"], 2)
        self.assertNotIn("analysis_reproduced", total.get("checks", {}))


if __name__ == "__main__":
    unittest.main()
