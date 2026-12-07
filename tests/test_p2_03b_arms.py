"""P2-03b decisions, execution and the arm observer (P2-03b-P items 7, 8 and 10).

The observer runs on frames committed by the frozen executor with the runner's state handling around it (as the P2-02
observer tests do); the repair at the deduplication tick feeds back and the run continues.  CPU only.
"""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_02_errors as errors  # noqa: E402
from identity_revision import p2_03b_arms as arms  # noqa: E402
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402
from vsmt import lean_runner as lr  # noqa: E402

MUG, BOWL = "Mug|surface|2|4", "Bowl|surface|3|1"
X, Y = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
HISTORY = ("rac_run_rho_070", "rac_run_rho_085", "matches_since_birth", "eligible_frames_since_birth",
           "free_space_coverage_sum_since_birth")


def digest(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def frag(fid: str, descriptor: list[float], x: float, *, pixels: int = 400) -> dict:
    return {"fragment_id": fid, "descriptor": descriptor, "centroid_m": [x, 0.0, 0.0],
            "aabb_min_m": [x - 0.1, -0.1, -0.1], "aabb_max_m": [x + 0.1, 0.1, 0.1], "pixel_count": pixels,
            "supported_by": None}


class FakeRunner:
    """``apply_program`` with the runner's state handling and the masks slot the teacher wrapper fills."""

    def __init__(self, arm: str, *, period: int = 4, **kwargs) -> None:
        self.teacher = SimpleNamespace(evidence={}, interventions={}, window_end=None, carriers_before_move={})
        self.slot: dict = {}
        options = {"dedup_period": period, "s1_mode": "all_pairs", "cp": cands.CpTable(), "masks_slot": self.slot,
                   "history_fields": HISTORY}
        options.update(kwargs)
        self.observer = arms.ArmObserver(arm=arm, **options).bind(self.teacher)
        self.state = {"memory": lm.empty_memory(episode_id="ep-0001"), "existence_history": {}, "surface_points": {},
                      "arm_state": {}}
        self.produced: list[dict] = []
        self.retract_next: dict[str, str] = {}

    def key(self, seed: str, fid: str) -> str:
        return errors.evidence_key(digest(seed), fid)

    def frame(self, seed: str, ops: list[tuple]) -> dict:
        dg = digest(seed)
        program, fragments, assignment, targets, instances, points = [], [], {}, {}, {}, {}
        for atom, fragment, label, *target in ops:
            fid = fragment["fragment_id"]
            self.teacher.evidence[errors.evidence_key(dg, fid)] = label
            program.append({"atom": atom, "fragment": fragment, **({"entity_id": target[0]} if target else {})})
            fragments.append(fragment)
            assignment[fid] = target[0] if target else f"birth:{fid}"
            targets[fid] = {"key": label}
            instances[fid] = {"overlap": {label: 1.0}, "pixel_count": fragment["pixel_count"]}
            points[fid] = [[fragment["centroid_m"][0], 0.0, 0.0]]
        memory = lm.apply_program(self.state["memory"], {"frame_digest": dg, "operations": program}, method_id="p2.test.v1",
                                  dormancy_missed_opportunity_limit=50, dedup=None)
        self.produced.append(memory)
        live = [str(e["entity_id"]) for e in memory["entities"]]
        history = {e: dict(self.state["existence_history"].get(e) or {name: 0.0 for name in HISTORY}) for e in live}
        for e in {str(t[0]) for _, _, _, *t in ops if t}:
            history[e]["matches_since_birth"] += 1.0
        state = {"memory": memory, "existence_history": history, "arm_state": {},
                 "surface_points": lr.updated_surface_store(self.state["surface_points"], memory,
                                                            {"frame_digest": dg, "fragment_surface_points": points})}
        tick = int(memory["tick"])
        masks = np.zeros((len(fragments), 8, 8), dtype=bool)
        for n in range(len(fragments)):
            masks[n, n, n] = True  # one pixel each on the diagonal: apart
        self.slot.update({"masks": {"masks": masks}, "fragment_ids": [f["fragment_id"] for f in fragments], "frame_digest": dg})
        decisions = dict(self.retract_next)
        self.retract_next = {}
        step = {"receipt": {"tick": tick, "frame_digest": dg, "recall": {fid: [] for fid in assignment}, "assignment": assignment,
                            "existence": {"decisions": decisions}},
                "state": state, "view": {"fragments": fragments}}
        record = {"tick": tick, "frame_index": tick - 1, "targets": targets, "identity_continuity": None, "recovery_flags": None,
                  "existence_labels": {e: {"status": "present"} for e in decisions}}
        self.observer.observe(step, record, teacher=self.teacher,
                              cache_frame={lr.PUBLIC_DEPTH_VIEW_KEY: {"fragment_surface_points": points}},
                              private_record={"object_visibility": {}}, instances=instances, truth_table={}, tracker_truth={})
        self.state = step["state"]
        return step


def conflated_record(run: FakeRunner) -> str:
    """f1, f2 mug; f3, f4 bowl 2 m away, all bound to one record (s2 and s3 fire at the tick-4 repair)."""

    run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
    e = run.produced[-1]["entities"][0]["entity_id"]
    run.frame("f2", [("BIND", frag("fragment:0002", X, 0.05), MUG, e)])
    run.frame("f3", [("BIND", frag("fragment:0003", Y, 2.0), BOWL, e)])
    run.frame("f4", [("BIND", frag("fragment:0004", Y, 2.05), BOWL, e)])
    return e


class Decisions(unittest.TestCase):
    ROWS = [
        {"candidate_id": "4|split|e|s2", "type": "split", "records": ["e"], "symptoms": ["s2"], "scores": {"f_cosine": 0.1}},
        {"candidate_id": "4|split|e|s3", "type": "split", "records": ["e"], "symptoms": ["s3"], "scores": {"f_cosine": 0.2}},
        {"candidate_id": "4|merge|a|b", "type": "merge", "records": ["a", "b"], "symptoms": [], "scores": {"f_cosine": 0.7}},
        {"candidate_id": "4|merge|a|c", "type": "merge", "records": ["a", "c"], "symptoms": [], "scores": {"f_cosine": 0.9}},
        {"candidate_id": "4|merge|b|e", "type": "merge", "records": ["b", "e"], "symptoms": [], "scores": {"f_cosine": 0.95}},
        {"candidate_id": "4|hc_m|d|f", "type": "hc_m", "records": ["d", "f"], "symptoms": [],
         "scores": {"f_cosine": 0.3, "carried": 0.8, "rank": 2}},
    ]

    def test_rule(self) -> None:
        accepted, score = arms.decide("rule", self.ROWS)
        self.assertNotIn("4|hc_m|d|f", accepted)  # rank 2
        splits, merges = arms.select(self.ROWS, accepted, score)
        self.assertEqual([r["candidate_id"] for r in splits], ["4|split|e|s3"])  # s3 before s2
        self.assertEqual([r["candidate_id"] for r in merges], ["4|merge|a|c"])  # b|e touches the split record; a once

    def test_teacher_and_learned(self) -> None:
        labels = {r["candidate_id"]: {"positive": True, "gain": 1} for r in self.ROWS}
        labels["4|split|e|s2"] = {"positive": True, "gain": 3}
        labels["4|merge|a|c"] = {"positive": False, "gain": None}
        accepted, score = arms.decide("teacher", self.ROWS, labels=labels)
        splits, merges = arms.select(self.ROWS, accepted, score)
        self.assertEqual([r["candidate_id"] for r in splits], ["4|split|e|s2"])
        self.assertEqual([r["candidate_id"] for r in merges], ["4|hc_m|d|f", "4|merge|a|b"])  # carried 0.8 before cosine 0.7
        probabilities = {r["candidate_id"]: 0.4 for r in self.ROWS}
        probabilities["4|merge|a|b"] = 0.5
        accepted, _ = arms.decide("learned", self.ROWS, probabilities=probabilities)
        self.assertEqual(accepted, {"4|merge|a|b"})
        self.assertEqual(arms.decide("none", self.ROWS), (set(), {}))


class ArmRuns(unittest.TestCase):
    def test_observe_seals_labels_and_changes_nothing(self) -> None:
        run = FakeRunner("observe")
        conflated_record(run)
        self.assertIs(run.state["memory"], run.produced[-1])
        (entry,) = run.observer.sealed
        self.assertEqual(entry["tick"], 4)
        cands.verify_chain(run.observer.sealed)
        labels = run.observer.labels_by_tick[4]
        self.assertEqual(labels["seal"], entry["seal"])
        (row,) = entry["candidates"]
        self.assertTrue(labels["labels"][row["candidate_id"]]["positive"])
        self.assertEqual(labels["recall_miss"]["B1"]["split_recall_miss"], 0)
        summary = json.loads(json.dumps(run.observer.summary()))
        self.assertEqual(summary["positives"], {"split": 1})
        self.assertEqual(summary["executed"], {})
        self.assertEqual(summary["excluded_shared_key"].get("split"), 0)

    def run_split(self, initialisation: str) -> tuple[FakeRunner, str]:
        run = FakeRunner("T_B1", initialisation=initialisation)
        e = conflated_record(run)
        return run, e

    def test_teacher_split_feeds_back_and_the_ledger_follows(self) -> None:
        run, e = self.run_split("a")
        memory = run.state["memory"]
        self.assertIsNot(memory, run.produced[-1])
        by_id = {x["entity_id"]: x for x in memory["entities"]}
        self.assertEqual(by_id[e]["state"], "retracted")
        successors = sorted(run.observer.successors)
        self.assertEqual(len(successors), 2)
        for s in successors:
            self.assertEqual(run.state["existence_history"][s], run.state["existence_history"][e])  # (a): inherited
        self.assertIn(e, run.observer.closed)
        run.frame("f5", [("BIND", frag("fragment:0005", X, 0.0), MUG, successors[0])])
        analysis = run.observer.analyse(run.state["memory"]["transaction_log"])
        self.assertEqual(analysis["conflation"]["records"], 0)
        self.assertEqual(analysis["idf1"]["idf1"], 1.0)
        summary = run.observer.summary()
        self.assertEqual(summary["executed"], {"split": 1})

    def test_initialisation_b_recomputes_from_own_evidence(self) -> None:
        run, e = self.run_split("b")
        for s in run.observer.successors:
            self.assertEqual(run.state["existence_history"][s],
                             {"rac_run_rho_070": 0.0, "rac_run_rho_085": 0.0, "matches_since_birth": 1.0,
                              "eligible_frames_since_birth": 0.0, "free_space_coverage_sum_since_birth": 0.0})
        self.assertEqual(run.state["existence_history"][e]["matches_since_birth"], 3.0)

    def test_successor_false_retracts_are_counted(self) -> None:
        run, _ = self.run_split("a")
        successor = sorted(run.observer.successors)[0]
        run.retract_next = {successor: "RETRACT"}
        run.frame("f5", [])
        self.assertEqual(run.observer.counts["successor_false_retracts"], 1)

    def test_closed_record_is_never_a_candidate_again(self) -> None:
        run, e = self.run_split("a")
        for n in range(5, 9):
            run.frame(f"f{n}", [])
        self.assertTrue(all(e not in row["records"] for row in run.observer.sealed[-1]["candidates"]))

    def test_rule_arm_merges_and_learned_arm_uses_the_scorer(self) -> None:
        for arm, scorer in (("rule", None), ("B1", lambda rows: {r["candidate_id"]: 0.9 for r in rows})):
            run = FakeRunner(arm, scorer=scorer)
            run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
            run.frame("f2", [])
            run.frame("f3", [("BIRTH", frag("fragment:0003", [0.95, 0.31, 0.0], 0.4), MUG)])
            run.frame("f4", [])
            live = [x for x in run.state["memory"]["entities"]]
            self.assertEqual(len(live), 1, arm)
            self.assertEqual(run.observer.summary()["executed"], {"merge": 1})

    def test_hc_cell_and_tau_go_together(self) -> None:
        with self.assertRaises(arms.P2ArmsError):
            FakeRunner("observe", hc_cell="CP-R1")


if __name__ == "__main__":
    unittest.main()
