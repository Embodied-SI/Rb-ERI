"""P2-04-0 observer on frames committed by the frozen executor, with the runner's state handling around it.

frozen scores O-E and the derived variants and writes nothing back; fold merges pieces at the deduplication tick and
the run continues; compose keeps pieces apart through the filter around the frozen deduplication and scores the
object view.  CPU only, no file is read; the teacher is a stand-in.
"""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_02_errors as errors  # noqa: E402
from identity_revision import p2_04_compose as compose  # noqa: E402
from identity_revision import p2_04_observer as p4  # noqa: E402
from identity_revision import p2_04_truth as truth  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402
from vsmt import lean_runner as lr  # noqa: E402

TV, MUG, SHELF = "Television|2|1", "Mug|1", "Shelf|2"
DEDUP = {"period_ticks": 2, "descriptor_cosine_min": 0.6, "centroid_distance_max_m": 0.5, "aabb_iou_min": 0.05}
RULE = {"vertical_axis": 1,
        "on": {"top": {"footprint_containment_min": 0.5, "vertical_tolerance_m": 0.25},
               "extent": {"footprint_containment_min": 0.5, "vertical_tolerance_m": 0.25}},
        "part_of": {"box": {"box_containment_min": 0.9}, "box_cosine": {"box_containment_min": 0.9, "cosine_min": 0.6}}}
TV_TRUTH = {TV: {"present": True, "in_scope": True, "centroid_m": [0.0, 0.0, 0.0], "aabb_min_m": [-0.3, -0.3, -0.3],
                 "aabb_max_m": [0.3, 0.3, 0.3]}}


def digest(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def frag(fid: str, lower: list[float], upper: list[float], descriptor: list[float] | None = None) -> dict:
    return {"fragment_id": fid, "descriptor": descriptor or [1.0, 0.0, 0.0],
            "centroid_m": [(a + b) / 2.0 for a, b in zip(lower, upper)], "aabb_min_m": lower, "aabb_max_m": upper,
            "pixel_count": 400, "supported_by": None}


def piece(fid: str, x: float) -> dict:
    return frag(fid, [x - 0.1, -0.1, -0.1], [x + 0.1, 0.1, 0.1])


class Teacher:
    """What the observer reads of the frozen teacher."""

    def __init__(self) -> None:
        self.evidence: dict[str, str | None] = {}
        self.interventions: dict[str, str] = {}
        self.window_end = None
        self.carriers_before_move: dict[str, list[str]] = {}
        self.policy = {"delta_moved_m": 0.5}
        self.iou_min = 0.3
        self.frames: list = []
        self.recovery_frames: list = []
        self.continuity: dict = {}
        self.retrieval: dict = {}
        self.retrieval_per_object: dict = {}

    def _after_window(self, frame_index: int) -> bool:
        return False

    def episode_report(self) -> dict:
        return {"frames": list(self.frames)}


class FakeRunner:
    def __init__(self, variant: str, *, dedup: dict | None = DEDUP, on_rows: list | None = None) -> None:
        self.teacher = Teacher()
        self.observer = p4.CompositionObserver(variant=variant, dedup_period=2, on_rows=on_rows or [], min_pixels=196,
                                               derived_rule=RULE, whole_min_share=0.9).bind(self.teacher)
        self.dedup = dedup
        self.state = {"memory": lm.empty_memory(episode_id="ep-0001"), "existence_history": {}, "surface_points": {},
                      "arm_state": {"log_odds": {}}}
        self.pending: dict[str, str | None] = {}

    def frame(self, seed: str, ops: list[tuple], *, visibility: dict | None = None, truth_table: dict | None = None) -> dict:
        dg = digest(seed)
        program, fragments, assignment, targets, instances, points = [], [], {}, {}, {}, {}
        self.pending = {}
        for atom, fragment, label, *target in ops:
            fid = fragment["fragment_id"]
            self.pending[errors.evidence_key(dg, fid)] = label
            program.append({"atom": atom, "fragment": fragment, **({"entity_id": target[0]} if target else {})})
            fragments.append(fragment)
            assignment[fid] = target[0] if target else f"birth:{fid}"
            targets[fid] = {"key": label}
            instances[fid] = {"overlap": {label: 1.0}, "pixel_count": fragment["pixel_count"]}
            points[fid] = [list(fragment["centroid_m"])]
        # the frozen deduplication runs inside this call, before the teacher labels the frame
        memory = lm.apply_program(self.state["memory"], {"frame_digest": dg, "operations": program}, method_id="p2.test.v1",
                                  dormancy_missed_opportunity_limit=5, dedup=self.dedup)
        self.teacher.evidence.update(self.pending)
        live = [str(e["entity_id"]) for e in memory["entities"]]
        state = {"memory": memory, "existence_history": {e: {"matches_since_birth": 1.0} for e in live},
                 "arm_state": {"log_odds": {e: 1.0 for e in live}},
                 "surface_points": lr.updated_surface_store(self.state["surface_points"], memory,
                                                            {"frame_digest": dg, "fragment_surface_points": points})}
        tick = int(memory["tick"])
        step = {"receipt": {"tick": tick, "frame_digest": dg, "recall": {fid: [] for fid in assignment}, "assignment": assignment},
                "state": state, "view": {"fragments": fragments}}
        record = {"tick": tick, "frame_index": tick - 1, "frame_digest": dg, "targets": targets, "identity_continuity": None,
                  "recovery_flags": None, "missing_residual": None,
                  "size_and_cost": {"runtime_per_frame_s": 0.1, "peak_memory_bytes": 1}}
        labels = {str(k): n for n, k in enumerate(sorted({t["key"] for t in targets.values()} | set(visibility or {})))}
        self.observer.observe(step, record, teacher=self.teacher,
                              cache_frame={lr.PUBLIC_DEPTH_VIEW_KEY: {"fragment_surface_points": points}},
                              private_record={"object_visibility": visibility or {}, "object_id_to_entity_id": labels},
                              instances=instances, truth_table=truth_table or {}, tracker_truth={})
        self.state = step["state"]
        return step

    def births(self) -> list[str]:
        return [o["entity_id"] for o in self.state["memory"]["transaction_log"][-1]["operations"] if o["atom"] == "BIRTH"]


def three_piece_frames(run: FakeRunner) -> tuple[str, str]:
    """f1 BIRTH a (TV); f2 BIND a and BIRTH b from two TV masks; f3 one mask to each."""

    run.frame("f1", [("BIRTH", piece("region:0001", 0.0), TV)], truth_table=TV_TRUTH)
    (a,) = run.births()
    run.frame("f2", [("BIND", piece("region:0002", 0.0), TV, a), ("BIRTH", piece("region:0003", 0.05), TV)],
              truth_table=TV_TRUTH)
    born = run.births()
    b = born[0] if born else None
    live = {e["entity_id"] for e in run.state["memory"]["entities"]}
    ops = [("BIND", piece("region:0004", 0.0), TV, a)]
    ops.append(("BIND", piece("region:0005", 0.05), TV, b) if b in live else ("BIRTH", piece("region:0005", 0.05), TV))
    run.frame("f3", ops, truth_table=TV_TRUTH)
    return a, b


class Frozen(unittest.TestCase):
    def test_edges_are_scored_and_nothing_is_written_back(self) -> None:
        table = {"objects": [{"object_id": MUG, "parent_receptacle": SHELF, "parent_receptacles": [SHELF]},
                             {"object_id": SHELF, "parent_receptacle": None, "parent_receptacles": ["Floor"]}]}
        run = FakeRunner("frozen", dedup=None, on_rows=truth.on_truth(table, [], None, existing=truth.episode_objects(table, ()))["rows"])
        shelf = frag("region:0001", [0.0, 0.0, 0.0], [2.0, 1.0, 1.0], [0.0, 1.0, 0.0])
        mug = frag("region:0002", [0.5, 1.0, 0.4], [0.6, 1.1, 0.5])
        first = run.frame("f1", [("BIRTH", shelf, SHELF), ("BIRTH", mug, MUG)], visibility={MUG: 100, SHELF: 900})
        produced = first["state"]["memory"]
        e_shelf, e_mug = run.births()
        run.frame("f2", [("BIND", shelf | {"fragment_id": "region:0003"}, SHELF, e_shelf),
                         ("BIND", mug | {"fragment_id": "region:0004"}, MUG, e_mug)], visibility={MUG: 300, SHELF: 900})
        self.assertIs(first["state"]["memory"], produced)
        summary = json.loads(json.dumps(run.observer.summary()))
        on = summary["edges"]["on"]
        # frame 1: the edge is not observable yet (the mug shows 100 px); frame 2: it is
        self.assertEqual((on["O-E"]["tp"], on["O-E"]["predicted"], on["O-E"]["truth_observable"], on["O-E"]["truth_all"]),
                         (1, 1, 1, 2))
        self.assertEqual((on["derived.top"]["tp"], on["derived.top"]["correct_unobservable"]), (1, 1))
        self.assertEqual(summary["truth"]["on"]["observable_edges"], 1)
        self.assertEqual(summary["edges"]["part_of"]["O-E"]["truth_all"], 0)
        self.assertIsNone(summary["compose"])
        self.assertEqual(run.observer.edits_by_tick, {})
        self.assertEqual(run.observer.private_keys, {MUG, SHELF})
        run.observer.analyse(run.state["memory"]["transaction_log"])  # the ledger equals the final memory

    def test_unknown_variant_is_refused(self) -> None:
        with self.assertRaisesRegex(Exception, "p2_04_variant_unknown"):
            p4.CompositionObserver(variant="O", dedup_period=2, on_rows=[], min_pixels=196, derived_rule=RULE,
                                   whole_min_share=0.9)


class Fold(unittest.TestCase):
    def test_pieces_are_merged_at_the_deduplication_tick_and_the_run_continues(self) -> None:
        run = FakeRunner("fold", dedup=None)  # no frozen fold: the oracle merges
        a, b = three_piece_frames(run)
        final = run.state["memory"]
        self.assertEqual([e["entity_id"] for e in final["entities"] if e["entity_id"] == a], [a])
        self.assertEqual(sorted(run.observer.edits_by_tick), [2])
        self.assertEqual(run.observer.edits_by_tick[2], [{"kind": "merge", "canonical": a, "sources": [b]}])
        # tick 3 births a second record again; it is merged at the next deduplication tick, not before
        self.assertEqual(len(final["entities"]), 2)
        analysis = run.observer.analyse(final["transaction_log"])
        self.assertEqual(analysis["oracle"]["merge_events"], 0)  # two pure TV records: no conflation event
        summary = run.observer.summary()
        self.assertEqual(summary["fold"], {"merges": 1, "merged_sources": 1, "repairs_changing_memory": 1})
        self.assertEqual(summary["inventory"]["pieces"]["instances_with_piece_records"], 1)
        self.assertIsNone(summary["edges"])


class Compose(unittest.TestCase):
    def run_compose(self) -> tuple[FakeRunner, str, str]:
        run = FakeRunner("compose")
        restore = compose.install_dedup_filter(
            lm, lambda entities, pairs: run.observer.dedup_filter(entities, pairs, ahead=run.pending.get))
        try:
            a, b = three_piece_frames(run)
        finally:
            restore()
        return run, a, b

    def test_frozen_run_folds_the_pieces(self) -> None:
        run = FakeRunner("frozen")
        three_piece_frames(run)
        self.assertEqual(len(run.state["memory"]["transaction_log"][1]["post_maintenance"]["dedup"]), 1)

    def test_pieces_stay_apart_and_the_object_view_is_one_node(self) -> None:
        run, a, b = self.run_compose()
        final = run.state["memory"]
        self.assertEqual(sorted(e["entity_id"] for e in final["entities"]), sorted([a, b]))
        self.assertTrue(all(not item["post_maintenance"]["dedup"] for item in final["transaction_log"]))
        summary = run.observer.summary()
        self.assertEqual(summary["compose"]["exempt_pairs"], 1)
        self.assertEqual((summary["compose"]["composites_at_end"], summary["compose"]["members_at_end"]), (1, 2))
        self.assertEqual(summary["compose"]["bridged_folds"], 0)
        frames = run.observer.object_report(run.teacher)["frames"]
        self.assertEqual(len(frames), 3)
        # node view: two records of one object (one true positive, one false); object view: one node
        self.assertEqual(frames[2]["node_prf1"]["node_precision"], 1.0)
        self.assertEqual(run.observer.object_idf1()["idf1"], 1.0)
        self.assertLess(errors.idf1(run.observer.ledger.contingency(), run.observer.totals)["idf1"], 1.0)
        run.observer.analyse(final["transaction_log"])

    def test_scorer_check_reads_the_frames_without_a_composite(self) -> None:
        run, _, _ = self.run_compose()
        observer = run.observer
        self.assertEqual(observer.plain_frames, [0])  # the two records are one composite from frame 2 on
        run.teacher.frames = [dict(frame) for frame in observer.object_eval.frames]
        self.assertEqual(observer.object_scorer_check(run.teacher), {"frames": 1, "differing": 0, "first_differing": []})
        run.teacher.frames[0] = {**run.teacher.frames[0], "node_prf1": {"node_f1": -1.0}}
        self.assertEqual(observer.object_scorer_check(run.teacher)["first_differing"], [0])
        run.teacher.frames[2] = {**run.teacher.frames[2], "node_prf1": {"node_f1": -1.0}}  # a composite frame: not read
        self.assertEqual(observer.object_scorer_check(run.teacher)["differing"], 1)

    def test_filter_is_refused_outside_compose(self) -> None:
        run = FakeRunner("frozen")
        with self.assertRaisesRegex(Exception, "dedup_filter_outside_compose"):
            run.observer.dedup_filter([], [], ahead=None)


if __name__ == "__main__":
    unittest.main()
