"""P2-03b teacher labels (P2-03b-P item 6) and recall_miss, on memories written by the frozen executor."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from identity_revision import p2_03b_teacher as teacher  # noqa: E402
from test_p2_03b_candidates import BOWL, MUG, WALL, X, Y, Run, frag, generate  # noqa: E402


class TeacherLabels(unittest.TestCase):
    def test_split_label_example(self) -> None:
        labels = {"a": MUG, "b": MUG, "c": MUG, "d": BOWL, "e": BOWL}
        good = teacher.split_label([["a", "b", "c"], ["d", "e"]], labels)
        self.assertEqual((good["positive"], good["gain"]), (True, 2))
        bad = teacher.split_label([["a", "d"], ["b", "c", "e"]], labels)
        self.assertEqual((bad["positive"], bad["gain"]), (False, -1))
        structural = teacher.split_label([["a", "b"], ["w"]], {**labels, "w": WALL})
        self.assertFalse(structural["positive"])  # a wall fragment is not in scope

    def test_merge_label_and_recall_miss(self) -> None:
        run = Run()
        (a,) = run.commit("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
        (b,) = run.commit("f2", [("BIRTH", frag("fragment:0002", [0.9, 0.1, 0.0], 0.5), MUG)])
        run.commit("f3", [("BIND", frag("fragment:0003", Y, 0.5), BOWL, b), ("BIND", frag("fragment:0004", X, 0.0), MUG, a)])
        rows = generate(run, types=("split", "merge"))
        labels = teacher.label_rows(rows, run.memory, run.labels)
        merge = [r for r in rows if r["type"] == "merge"]
        self.assertEqual(len(merge), 0)  # a and b were seen together in f3
        ledger = run.ledger()
        missed = teacher.recall_miss(rows, labels, ledger, closed=[])
        self.assertEqual(missed["B1"]["merge_needed"], 0)  # b has no strict majority (mug, bowl)
        self.assertEqual(missed["B1"]["split_needed"], 1)
        # review of 2026-12-07, item 7: a conflated record sharing an evidence key is its own recall_miss cause
        no_split = [r for r in rows if r["type"] != "split"]
        shared = teacher.recall_miss(no_split, labels, ledger, closed=[], shared=[b])
        self.assertEqual((shared["B1"]["split_recall_miss_excluded_shared_key"],
                          shared["B1"]["split_recall_miss_no_candidate"]), (1, 0))
        plain = teacher.recall_miss(no_split, labels, ledger, closed=[])
        self.assertEqual((plain["B1"]["split_recall_miss_excluded_shared_key"],
                          plain["B1"]["split_recall_miss_no_candidate"]), (0, 1))
        self.assertEqual(teacher.merge_label([run.key("f1", "fragment:0001")], [run.key("f2", "fragment:0002")],
                                             run.labels)["positive"], True)


if __name__ == "__main__":
    unittest.main()
