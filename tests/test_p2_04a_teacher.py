"""P2-04-1 teacher of the ``on`` rows: labels, recall_miss, candidate recall and label consistency.  No file is read."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_04a_teacher as teacher  # noqa: E402
from identity_revision.p2_04a_store import EdgeStore  # noqa: E402

MUG, TABLE, DESK, PEN = "Mug|1", "Table|2", "Desk|4", "Pen|3"
MAJORITY = {"m": MUG, "m2": MUG, "t": TABLE, "d": DESK, "p": PEN, "w": "wall|3", "x": None}
NODES = {record: "active" for record in MAJORITY}
BEFORE = {(MUG, TABLE): True, (PEN, DESK): False}
AFTER = {(MUG, DESK): True, (PEN, DESK): False}


def link_row(tick: int, child: str, parent: str) -> dict:
    return {"candidate_id": f"{tick}|on_link|{child}|{parent}", "type": "on_link", "child": child, "parent": parent}


def unlink_row(tick: int, edge: dict) -> dict:
    return {"candidate_id": f"{tick}|on_unlink|{edge['edge_id']}", "type": "on_unlink", "edge_id": edge["edge_id"],
            "child": edge["child"], "parent": edge["parent"]}


def store_with(*pairs: tuple[str, str]) -> EdgeStore:
    store = EdgeStore()
    program = [{"atom": "LINK", "type": "on", "child": c, "parent": p} for c, p in pairs]
    assert store.execute(program, tick=1, transaction="transaction:1", nodes=NODES)["committed"]
    return store


class Labels(unittest.TestCase):
    def test_link_labels_follow_the_edge_metric(self) -> None:
        rows = [link_row(10, "m", "t"), link_row(10, "t", "m"), link_row(10, "m", "w"), link_row(10, "x", "t"),
                link_row(10, "p", "d")]
        labels = teacher.label_rows(rows, MAJORITY, BEFORE)
        self.assertEqual([(labels[r["candidate_id"]]["positive"], labels[r["candidate_id"]]["cause"]) for r in rows],
                         [(True, "truth_edge"), (False, "not_an_edge"), (False, "out_of_scope"), (False, "no_majority"),
                          (True, "truth_edge")])
        self.assertEqual(labels["10|on_link|m|t"], {"positive": True, "cause": "truth_edge", "child_instance": MUG,
                                                    "parent_instance": TABLE, "observable": True})
        self.assertEqual(labels["10|on_link|p|d"]["observable"], False)   # true, not observable yet
        self.assertEqual(teacher.positives(labels), 2)
        self.assertEqual(json.loads(json.dumps(labels)), labels)

    def test_unlink_is_positive_when_the_edge_is_no_longer_true(self) -> None:
        store = store_with(("m", "t"))
        row = unlink_row(60, store.open_edges("on")[0])
        self.assertFalse(teacher.label_rows([row], MAJORITY, BEFORE)[row["candidate_id"]]["positive"])
        after = teacher.label_rows([row], MAJORITY, AFTER)[row["candidate_id"]]
        self.assertEqual((after["positive"], after["cause"]), (True, "not_an_edge"))

    def test_a_row_of_another_type_is_refused(self) -> None:
        with self.assertRaisesRegex(teacher.P2EdgeTeacherError, "row_type_unknown"):
            teacher.label_rows([{"candidate_id": "1", "type": "merge", "child": "m", "parent": "t"}], MAJORITY, BEFORE)


class RecallMiss(unittest.TestCase):
    def test_causes_of_a_truth_edge_without_an_offer(self) -> None:
        truth = {(MUG, TABLE): True, (PEN, DESK): True, ("Cup|9", TABLE): True, ("Book|8", DESK): False}
        rows = [link_row(10, "m", "t")]
        labels = teacher.label_rows(rows, MAJORITY, truth)
        out = teacher.recall_miss(rows, labels, EdgeStore(), MAJORITY, truth, NODES)
        self.assertEqual({k: out[k] for k in ("truth_observable", "held", "no_carrier", "link_needed", "link_offered",
                                              "link_blocked", "link_no_candidate", "link_recall_miss")},
                         {"truth_observable": 3, "held": 0, "no_carrier": 1, "link_needed": 2, "link_offered": 1,
                          "link_blocked": 0, "link_no_candidate": 1, "link_recall_miss": 1})

    def test_held_blocked_and_stale_edges(self) -> None:
        truth = {(MUG, DESK): True, (PEN, DESK): True}
        store = store_with(("m", "t"), ("m2", "t"), ("p", "d"))     # both mug records sit on the table: stale
        out = teacher.recall_miss([], {}, store, MAJORITY, truth, NODES)
        self.assertEqual((out["held"], out["link_needed"], out["link_blocked"], out["unlink_needed"], out["unlink_offered"]),
                         (1, 1, 1, 2, 0))
        rows = [unlink_row(60, store.open_edges("on")[0])]
        labels = teacher.label_rows(rows, MAJORITY, truth)
        again = teacher.recall_miss(rows, labels, store, MAJORITY, truth, NODES)
        self.assertEqual((again["unlink_offered"], again["unlink_recall_miss"]), (1, 1))

    def test_a_retracted_record_is_no_carrier(self) -> None:
        nodes = {**NODES, "t": "retracted"}
        out = teacher.recall_miss([], {}, EdgeStore(), MAJORITY, {(MUG, TABLE): True}, nodes)
        self.assertEqual((out["no_carrier"], out["link_needed"]), (1, 0))


class Checks(unittest.TestCase):
    def test_candidate_recall_counts_distinct_truth_edges(self) -> None:
        recall = teacher.CandidateRecall()
        for tick, truth in ((10, BEFORE), (20, BEFORE), (60, AFTER)):
            rows = [link_row(tick, "m", "t"), link_row(tick, "p", "d")]
            recall.add(rows, teacher.label_rows(rows, MAJORITY, truth), truth)
        # Mug -> Table offered; Mug -> Desk observable and never offered; Pen -> Desk offered, never observable
        self.assertEqual(recall.summary(), {"truth_observable": 2, "offered": 1, "recall": 0.5, "min": 0.8})
        self.assertIsNone(teacher.CandidateRecall().summary()["recall"])

    def test_label_consistency_allows_a_change_with_the_truth(self) -> None:
        check = teacher.LabelConsistency()
        majority = dict(MAJORITY)
        for tick, truth in ((10, BEFORE), (20, BEFORE), (60, AFTER)):
            rows = [link_row(tick, "m", "t"), link_row(tick, "p", "d")]
            check.add(rows, teacher.label_rows(rows, majority, truth), truth)
        majority["p"] = TABLE                    # the pen record drifts to another majority: its label changes alone
        rows = [link_row(70, "m", "t"), link_row(70, "p", "d")]
        check.add(rows, teacher.label_rows(rows, majority, AFTER), AFTER)
        summary = check.summary()
        self.assertEqual(summary["on_link"], {"transitions": 6, "kept": 4, "changed_with_truth": 1, "changed_alone": 1,
                                              "consistency": 5 / 6})
        self.assertEqual((summary["on_unlink"]["transitions"], summary["on_unlink"]["consistency"], summary["min"]), (0, None, 0.99))

    def test_the_thresholds_are_the_protocol_files(self) -> None:
        protocol = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_04a_protocol.json").read_text(encoding="utf-8"))
        self.assertEqual((protocol["checks"]["candidate_recall_min"], protocol["checks"]["label_consistency_min"]),
                         (teacher.CANDIDATE_RECALL_MIN, teacher.CONSISTENCY_MIN))


if __name__ == "__main__":
    unittest.main()
