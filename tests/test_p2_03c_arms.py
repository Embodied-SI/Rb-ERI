"""P2-03c-2 (``identity_revision.p2_03c_arms``): the T-P and T-CR observers, with the cannot-links and the ``veto``
filter of ``p2_03c_constraints`` acting on the frozen deduplication.

The runs use the fake runner of ``test_p2_03b_arms`` (frames committed by the frozen executor, repair every 4
ticks), here with the frozen deduplication switched on where a test needs folds.  Each test states by hand what
T-B1 under ``archived`` does on the same frames and what the constrained arm changes.  CPU only.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import test_p2_03b_arms as base  # noqa: E402  (FakeRunner, frag, the two instances)
from identity_revision import p2_03b_arms as arms  # noqa: E402
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_03b_revision as revision  # noqa: E402
from identity_revision import p2_03c_arms as cr  # noqa: E402
from identity_revision import p2_03c_constraints as constraints  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402

MUG, BOWL, X, Y, frag = base.MUG, base.BOWL, base.X, base.Y, base.frag
#: Two records of one descriptor 0.05 m apart pass this rule (cosine 1, box IoU 0.6).
DEDUP = {"period_ticks": 4, "descriptor_cosine_min": 0.9, "centroid_distance_max_m": 0.5, "aabb_iou_min": 0.1}


class Runner(base.FakeRunner):
    """The fake runner with T-B1 under ``archived`` or a constrained arm, and optionally the frozen deduplication."""

    def __init__(self, arm: str, *, families: tuple[str, ...] = (), dedup: dict | None = None, **kwargs) -> None:
        super().__init__("observe")
        self.dedup = dedup
        self.veto = constraints.install_dedup_veto(lm)
        self.veto["links"] = None  # one observer per process in a job; the tests reuse the module
        self.veto["counts"].clear()
        options = {"dedup_period": 4, "s1_mode": "off", "cp": cands.CpTable(), "masks_slot": self.slot,
                   "history_fields": base.HISTORY, "initialisation": "b"}
        options.update(kwargs)
        if arm == "T_B1":
            made = revision.observer({"variant": "archived"}, arm="T_B1", **options)
        else:
            made = cr.ConstrainedArmObserver(arm=arm, families=families, veto_slot=self.veto, **options)
        self.observer = made.bind(self.teacher)

    def release(self) -> None:
        self.veto["links"] = None  # the wrapper stays on the module; without links it returns the frozen list

    def frame(self, seed: str, ops: list[tuple]) -> dict:
        original = lm.apply_program

        def with_dedup(memory, program, **kwargs):
            return original(memory, program, **{**kwargs, "dedup": self.dedup})

        lm.apply_program = with_dedup
        try:
            return super().frame(seed, ops)
        finally:
            lm.apply_program = original

    def entity_of(self, fragment_id: str) -> str:
        (found,) = [str(e["entity_id"]) for e in self.state["memory"]["entities"]
                    if any(item["fragment_id"] == fragment_id for item in e["evidence"])]
        return found

    def ids(self) -> set[str]:
        return {str(e["entity_id"]) for e in self.state["memory"]["entities"]}

    def digest(self) -> str:
        return str(self.state["memory"]["memory_digest"])

    def analysis(self) -> dict:
        return self.observer.analyse(self.state["memory"]["transaction_log"])

    def summary(self) -> dict:
        return json.loads(json.dumps(self.observer.summary()))


def folded_pair(run: Runner) -> None:
    """Ticks 1 to 4: a mug record and a bowl record of one descriptor, 0.05 m apart; the tick-4 deduplication folds
    them into one record of mug x2 and bowl x2.  No registered symptom fires on it (class 0)."""

    run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG), ("BIRTH", frag("fragment:0002", X, 0.05), BOWL)])
    a, b = run.entity_of("fragment:0001"), run.entity_of("fragment:0002")
    run.frame("f2", [("BIND", frag("fragment:0003", X, 0.0), MUG, a)])
    run.frame("f3", [("BIND", frag("fragment:0004", X, 0.05), BOWL, b)])
    run.frame("f4", [])


def four_more_ticks(run: Runner) -> None:
    """Ticks 5 to 8: one more mug and one more bowl fragment, each bound to the record that holds its instance."""

    run.frame("f5", [("BIND", frag("fragment:0005", X, 0.0), MUG, run.entity_of("fragment:0001"))])
    run.frame("f6", [("BIND", frag("fragment:0006", X, 0.05), BOWL, run.entity_of("fragment:0002"))])
    run.frame("f7", [])
    run.frame("f8", [])


class Decisions(unittest.TestCase):
    ROWS = [
        {"candidate_id": "4|split|e|s2", "type": "split", "records": ["e"], "symptoms": ["s2"], "parts": [["k1"], ["k2"]]},
        {"candidate_id": "4|split|e|s4|0", "type": "split", "family": "F", "records": ["e"], "symptoms": ["s4"],
         "parts": [["k1"], ["k2"]]},
        {"candidate_id": "4|split|e|g:s2", "type": "split", "family": "G", "records": ["e"], "symptoms": ["s2"],
         "parts": [["k1"], ["k2"]]},
        {"candidate_id": "4|merge|a|e", "type": "merge", "records": ["a", "e"], "symptoms": [], "scores": {"f_cosine": 0.9}},
        {"candidate_id": "4|merge|a|c", "type": "merge", "records": ["a", "c"], "symptoms": [], "scores": {"f_cosine": 0.7}},
    ]

    def labels(self, gains: dict[str, int]) -> dict:
        out = {row["candidate_id"]: {"positive": True, "gain": 1} for row in self.ROWS}
        for cid, gain in gains.items():
            out[cid] = {"positive": gain > 0, "gain": gain}
        return out

    def chosen(self, gains: dict[str, int]) -> tuple[list[str], list[str]]:
        labels = self.labels(gains)
        accepted, score = cr.decide(self.ROWS, labels)
        splits, merges = cr.select(self.ROWS, accepted, score)
        return [row["candidate_id"] for row in splits], [row["candidate_id"] for row in merges]

    def test_the_teacher_decision_on_registered_rows_is_the_registered_one(self) -> None:
        rows = [self.ROWS[0], *self.ROWS[3:]]
        labels = self.labels({"4|split|e|s2": 2})
        self.assertEqual(cr.decide(rows, labels), arms.decide("teacher", rows, labels=labels))

    def test_equal_gains_go_to_the_registered_row_then_f_then_g(self) -> None:
        self.assertEqual(self.chosen({})[0], ["4|split|e|s2"])
        self.assertEqual(self.chosen({"4|split|e|s2": 0})[0], ["4|split|e|s4|0"])
        self.assertEqual(self.chosen({"4|split|e|s2": 0, "4|split|e|s4|0": -1})[0], ["4|split|e|g:s2"])

    def test_the_larger_gain_wins_and_a_split_record_is_not_merged(self) -> None:
        splits, merges = self.chosen({"4|split|e|g:s2": 3})
        self.assertEqual((splits, merges), (["4|split|e|g:s2"], ["4|merge|a|c"]))


class Persistence(unittest.TestCase):
    def test_t_p_is_t_b1_when_no_pair_is_vetoed(self) -> None:
        # no deduplication in this run, so the links exist and never act: same final memory, same decisions
        runs = {}
        for arm in ("T_B1", "T_P"):
            run = Runner(arm, s1_mode="all_pairs")
            self.addCleanup(run.release)
            base.conflated_record(run)                                 # split at tick 4 (teacher positive, s2 and s3)
            mug = run.entity_of("fragment:0001")
            run.frame("f5", [("BIND", frag("fragment:0005", Y, 2.0), BOWL, mug)])
            run.frame("f6", [("BIND", frag("fragment:0006", Y, 2.05), BOWL, mug)])
            run.frame("f7", [])
            run.frame("f8", [])                                        # the mug successor is split again at tick 8
            runs[arm] = run
        self.assertEqual(runs["T_P"].digest(), runs["T_B1"].digest())
        self.assertEqual(runs["T_P"].observer.outputs()["decisions"], runs["T_B1"].observer.outputs()["decisions"])
        summary = runs["T_P"].summary()
        self.assertEqual(summary["constrained_arm"], "T_P")
        self.assertEqual(summary["families"], [])
        self.assertEqual(summary["veto"], {"vetoed_candidates": 0, "vetoed_passing": 0})
        self.assertEqual(summary["links"]["written"], 2)               # one link per executed two-way SPLIT
        runs["T_P"].observer.links.require_live(runs["T_P"].ids())

    def test_fold_line_split_is_kept_by_the_veto(self) -> None:
        outcomes = {}
        for arm, families in (("T_B1", ()), ("T_P", ()), ("T_CR", ("F",))):
            run = Runner(arm, families=families, dedup=DEDUP)
            self.addCleanup(run.release)
            folded_pair(run)
            after_tick_4 = len(run.ids())
            four_more_ticks(run)
            outcomes[arm] = (after_tick_4, len(run.ids()), run.analysis()["conflation"]["records"], run.digest(), run)
        # T-B1 and T-P: the folded record has no registered row and stays conflated
        self.assertEqual(outcomes["T_B1"][:3], (1, 1, 1))
        self.assertEqual(outcomes["T_P"][3], outcomes["T_B1"][3])
        # T-CR: the F row splits it at tick 4; at tick 8 the successors pass the deduplication rule and are vetoed
        self.assertEqual(outcomes["T_CR"][:3], (2, 2, 0))
        run = outcomes["T_CR"][4]
        summary = run.summary()
        self.assertEqual(summary["first_pass"]["F"], {"split": {"rows": 1, "positive": 1, "executed": 1}})
        self.assertEqual(summary["links"], {"live": 1, "written": 1, "inherited": 0, "removed_by_merge": 0,
                                            "removed_by_dedup": 0})
        self.assertEqual(summary["veto"], {"vetoed_candidates": 1, "vetoed_passing": 1})
        self.assertEqual(run.analysis()["idf1"]["idf1"], 1.0)
        (row,) = [r for entry in run.observer.sealed for r in entry["candidates"]]
        self.assertEqual((row["family"], row["symptoms"]), ("F", ["s4"]))
        cands.verify_chain(run.observer.sealed)

    def test_without_the_filter_the_split_is_undone_and_repeated(self) -> None:
        run = Runner("T_CR", families=("F",), dedup=DEDUP)
        self.addCleanup(run.release)
        folded_pair(run)
        self.assertEqual(len(run.ids()), 2)
        run.veto["links"] = None                                       # the filter sees no link: the frozen list
        four_more_ticks(run)                                           # tick 8: refolded, then split along the fold again
        self.assertEqual(run.summary()["executed"], {"split": 2})
        self.assertEqual(run.summary()["veto"], {"vetoed_candidates": 0, "vetoed_passing": 0})


class Construction(unittest.TestCase):
    def test_arms_and_families_are_fixed(self) -> None:
        for arm, families in (("T_B1", ()), ("T_P", ("F",)), ("T_CR", ()), ("T_CR", ("G",))):
            with self.assertRaises(Exception):
                Runner(arm if arm != "T_B1" else "T_X", families=families)
        self.assertEqual(cr.protocol_constants()["constrained_arms"], {"T_P": [[]], "T_CR": [["F"], ["F", "G"]]})


if __name__ == "__main__":
    unittest.main()
