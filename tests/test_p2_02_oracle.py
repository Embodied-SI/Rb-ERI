"""P2-02 oracle SPLIT and MERGE (D-225-P item 6) on memories written by the frozen executor.

Field rules are checked against the frozen executor itself: a rebuilt successor equals the entity the executor builds
from the same fragments by BIRTH and BIND; a MERGE equals ``lean_memory._apply_dedup`` on the same pair.  The variants
O, OS, OM, OG and OL run on one four-frame memory, and the run continues through ``apply_program`` from the repaired
memory.  CPU only, no file is read.
"""
from __future__ import annotations

import copy
import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_02_errors as errors  # noqa: E402
from identity_revision import p2_02_oracle as oracle  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402

MUG, BOWL = "Mug|surface|2|4", "Bowl|surface|3|1"
DEDUP = {"period_ticks": 1, "descriptor_cosine_min": 0.99, "centroid_distance_max_m": 0.15, "aabb_iou_min": 0.3}


def digest(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def frag(fid: str, descriptor: list[float], x: float, *, pixels: int = 400) -> dict:
    return {"fragment_id": fid, "descriptor": descriptor, "centroid_m": [x, 0.0, 0.0],
            "aabb_min_m": [x - 0.1, -0.1, -0.1], "aabb_max_m": [x + 0.1, 0.1, 0.1], "pixel_count": pixels,
            "supported_by": None}


class Run:
    """The frozen executor plus the P2 observer's fragment store and labels."""

    def __init__(self, *, dedup: dict | None = DEDUP) -> None:
        self.dedup = dedup
        self.memory = lm.empty_memory(episode_id="ep-0001")
        self.fragments: dict[str, dict] = {}
        self.labels: dict[str, str | None] = {}

    def commit(self, seed: str, ops: list[tuple]) -> list[str]:
        """``ops``: (atom, fragment, label[, entity id]); returns the entity ids born this frame."""

        tick = int(self.memory["tick"]) + 1
        program = []
        for atom, fragment, label, *target in ops:
            key = errors.evidence_key(digest(seed), fragment["fragment_id"])
            self.fragments[key] = {"tick": tick, "fragment": fragment}
            self.labels[key] = label
            program.append({"atom": atom, "fragment": fragment, **({"entity_id": target[0]} if target else {})})
        self.memory = lm.apply_program(self.memory, {"frame_digest": digest(seed), "operations": program},
                                       method_id="p2.test.v1", dormancy_missed_opportunity_limit=2, dedup=self.dedup)
        return [o["entity_id"] for o in self.memory["transaction_log"][-1]["operations"] if o["atom"] == "BIRTH"]

    def key(self, seed: str, fid: str) -> str:
        return errors.evidence_key(digest(seed), fid)


def scenario() -> tuple[Run, dict[str, str]]:
    """f1 BIRTH m (mug); f2 BIND m <- bowl; f3 BIND m <- mug; f4 BIRTH n (mug, 0.5 m away), with m a mug carrier."""

    run = Run()
    (m,) = run.commit("f1", [("BIRTH", frag("region:0001", [1.0, 0.0, 0.0], 0.0), MUG)])
    run.commit("f2", [("BIND", frag("region:0002", [0.0, 1.0, 0.0], 0.05), BOWL, m)])
    run.commit("f3", [("BIND", frag("region:0003", [1.0, 0.0, 0.0], 0.0), MUG, m)])
    (n,) = run.commit("f4", [("BIRTH", frag("region:0004", [1.0, 0.0, 0.0], 0.5), MUG)])
    return run, {"m": m, "n": n}


def replay(run: Run, *, open_loop: bool = False, upto: int | None = None) -> errors.IdentityLedger:
    ledger = errors.IdentityLedger(run.labels, open_loop=open_loop)
    for item in run.memory["transaction_log"][:upto]:
        births = [o for o in item["operations"] if o["atom"] == "BIRTH"]
        ledger.apply_log_record(item, recall={str(o["fragment_id"]): [] for o in births})
        ledger.close_tick(int(item["tick"]))
    return ledger


def evidence_keys(entity: dict) -> set[str]:
    return {errors.evidence_key(i["frame_digest"], i["fragment_id"]) for i in entity["evidence"]}


class FrozenFieldRules(unittest.TestCase):
    FIELDS = ("descriptor_mean", "descriptor_count", "best_view_descriptor", "best_view_pixel_count", "centroid_m",
              "aabb_min_m", "aabb_max_m", "observation_count", "last_seen_tick", "supported_by", "evidence")

    def test_rebuild_equals_birth_then_bind(self) -> None:
        run = Run()
        (e,) = run.commit("f1", [("BIRTH", frag("region:0001", [1.0, 0.0, 0.0], 0.0, pixels=300), MUG)])
        run.commit("f2", [("BIND", frag("region:0002", [0.6, 0.8, 0.0], 0.4, pixels=900), MUG, e)])
        run.commit("f3", [("BIND", frag("region:0003", [0.0, 0.0, 1.0], 0.9, pixels=500), MUG, e)])
        frozen = run.memory["entities"][0]
        built = oracle.rebuild_entity(sorted(run.fragments), run.fragments, entity_id="entity:p2test", tick=3,
                                      transaction_id="transaction:p2test", state="dormant")
        for field in self.FIELDS:
            self.assertEqual(built[field], frozen[field], field)
        self.assertEqual([v["opened_by"] for v in built["versions"]], ["birth", "dormant"])
        self.assertEqual((built["state"], built["missed_opportunity_count"]), ("dormant", 0))

    def test_merge_fields_equal_frozen_dedup(self) -> None:
        for later_x in (0.0, None):  # None: both records last seen in one frame (union box, blended centroid)
            run = Run(dedup=None)  # the pair is folded below by the frozen deduplication itself
            (a,) = run.commit("f1", [("BIRTH", frag("region:0001", [1.0, 0.0, 0.0], 0.0), MUG)])
            ops = [("BIRTH", frag("region:0002", [1.0, 0.0, 0.0], 0.02, pixels=700), MUG)]
            if later_x is None:
                ops.append(("BIND", frag("region:0003", [1.0, 0.0, 0.0], 0.01), MUG, a))
            run.commit("f2", ops)
            memory = copy.deepcopy(run.memory)
            by_id = {e["entity_id"]: e for e in memory["entities"]}
            canonical_id = a
            folded_id = next(i for i in by_id if i != a)
            expected_canonical = copy.deepcopy(by_id[canonical_id])
            folded = copy.deepcopy(by_id[folded_id])
            changes = lm._apply_dedup(memory, dedup=DEDUP, tick=2, transaction_id="transaction:p2test")
            self.assertEqual(changes[0]["canonical_entity_id"], canonical_id)
            frozen = next(e for e in memory["entities"] if e["entity_id"] == canonical_id)
            oracle.merge_fields(expected_canonical, folded, tick=2, transaction_id="transaction:p2test", state="active")
            for field in (*self.FIELDS, "canonical_of", "state", "missed_opportunity_count", "versions"):
                self.assertEqual(expected_canonical[field], frozen[field], field)


class Symptoms(unittest.TestCase):
    def test_two_means(self) -> None:
        points = np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9], [0.95, 0.05]])
        labels, centres = oracle.two_means(points)
        self.assertEqual(labels.tolist(), [0, 0, 1, 1, 0])
        self.assertTrue(np.allclose(centres[1], [0.05, 0.95]))

    def test_split_symptoms(self) -> None:
        run = Run()
        (e,) = run.commit("f1", [("BIRTH", frag("region:0001", [1.0, 0.0, 0.0], 0.0), MUG)])
        run.commit("f2", [("BIND", frag("region:0002", [1.0, 0.0, 0.0], 2.0), MUG, e)])
        self.assertEqual(oracle.split_symptoms(run.memory["entities"][0], run.fragments), ["consecutive_evidence_jump"])
        run.commit("f3", [])
        run.memory = lm.apply_program(run.memory, {"frame_digest": digest("f4"), "operations": [
            {"atom": "RETRACT", "entity_id": e}]}, method_id="p2.test.v1", dormancy_missed_opportunity_limit=2,
            dedup=DEDUP)
        run.commit("f5", [("REACTIVATE", frag("region:0003", [0.0, 1.0, 0.0], 9.0), MUG, e)])
        run.commit("f6", [("BIND", frag("region:0004", [0.0, 1.0, 0.0], 9.1), MUG, e)])
        entity = run.memory["entities"][0]
        # the 7 m jump into f5 follows a RETRACT and a REACTIVATE, so only the f1 -> f2 jump counts; 2 + 2 fragments
        # with cluster means [1, 0, 0] and [0, 1, 0] (cosine 0) separate
        self.assertEqual(oracle.split_symptoms(entity, run.fragments),
                         ["consecutive_evidence_jump", "two_means_separated"])
        quiet = dict(entity, evidence=entity["evidence"][2:])
        self.assertEqual(oracle.split_symptoms(quiet, run.fragments), [])
        double = dict(entity, evidence=[*entity["evidence"][:1], {**entity["evidence"][0], "fragment_id": "region:0009"}])
        run.fragments[errors.evidence_key(entity["evidence"][0]["frame_digest"], "region:0009")] = {
            "tick": 1, "fragment": frag("region:0009", [1.0, 0.0, 0.0], 0.0)}
        self.assertEqual(oracle.split_symptoms(double, run.fragments), ["two_fragments_of_one_frame"])

    def test_merge_symptoms(self) -> None:
        run, ids = scenario()
        by_id = {e["entity_id"]: e for e in run.memory["entities"]}
        m, n = by_id[ids["m"]], by_id[ids["n"]]
        self.assertEqual(oracle.merge_symptoms(m, n), ["never_together"])  # cosine 0.89, 0.5 m, no shared frame
        far = dict(n, centroid_m=[3.0, 0.0, 0.0])
        self.assertEqual(oracle.merge_symptoms(m, far), [])
        self.assertEqual(oracle.merge_symptoms(dict(m, state="retracted", last_seen_tick=3), far), ["reborn"])
        self.assertEqual(oracle.merge_symptoms(m, dict(n, descriptor_mean=[0.0, 0.0, 1.0])), [])


class Variants(unittest.TestCase):
    def setUp(self) -> None:
        self.run, self.ids = scenario()
        self.partition = dict(self.run.labels)

    def repair(self, variant: str, *, open_loop: bool = False) -> tuple[dict, errors.IdentityLedger]:
        ledger = replay(self.run, open_loop=open_loop)
        result = oracle.repair(self.run.memory, ledger, variant=variant, fragments=self.run.fragments,
                               partition_of=self.partition)
        return result, ledger

    def test_o_splits_then_merges_and_the_run_continues(self) -> None:
        result, ledger = self.repair("O")
        memory = result["memory"]
        self.assertEqual([e["kind"] for e in result["edits"]], ["split", "merge"])
        by_id = {e["entity_id"]: e for e in memory["entities"]}
        m, n = self.ids["m"], self.ids["n"]
        self.assertEqual(by_id[m]["state"], "retracted")  # closed, record and evidence kept
        self.assertEqual(len(by_id[m]["evidence"]), 3)
        self.assertNotIn(n, by_id)
        split = result["journal"][0]["successors"]
        mug_id = next(i for i, inst in split.items() if inst == MUG)
        bowl_id = next(i for i, inst in split.items() if inst == BOWL)
        self.assertEqual(result["journal"][1], {"tick": 4, "kind": "merge", "instance": MUG, "canonical": mug_id,
                                                "sources": [n], "symptoms": []})
        self.assertEqual(evidence_keys(by_id[mug_id]),
                         {self.run.key("f1", "region:0001"), self.run.key("f3", "region:0003"),
                          self.run.key("f4", "region:0004")})
        self.assertEqual(by_id[mug_id]["canonical_of"], [n])
        self.assertEqual(evidence_keys(by_id[bowl_id]), {self.run.key("f2", "region:0002")})
        ledger.check_against(memory)
        # the frozen executor accepts the repaired memory and binds the mug successor at the next frame
        self.run.memory = memory
        self.run.commit("f5", [("BIND", frag("region:0005", [1.0, 0.0, 0.0], 0.5), MUG, mug_id)])
        self.run.commit("f6", [("REACTIVATE", frag("region:0006", [0.0, 1.0, 0.0], 0.05), BOWL, m)])
        report = errors.analyse_run(self.run.memory["transaction_log"], labels=self.run.labels,
                                    totals={MUG: 4, BOWL: 2}, recall_by_tick={4: {"region:0004": []}},
                                    oracle_edits_by_tick={4: result["edits"]}, continuity_events=[],
                                    pre_move_keys={}, max_pre_move_pixels={}, final_memory=self.run.memory)
        self.assertEqual(report["oracle"], {"splits": 1, "split_successors": 2, "merge_events": 0, "revivals": 1})
        # m reopened holds only the f6 bowl fragment: the bowl is in two lineages, the second one revived
        self.assertEqual(report["fragmentation"]["per_instance"][BOWL]["extra"], ["revived"])

    def test_os_om_og_ol(self) -> None:
        split_only, _ = self.repair("OS")
        self.assertEqual([e["kind"] for e in split_only["edits"]], ["split"])
        self.assertIn(self.ids["n"], {e["entity_id"] for e in split_only["memory"]["entities"]})
        merge_only, ledger = self.repair("OM")
        self.assertEqual(merge_only["edits"], [{"kind": "merge", "canonical": self.ids["m"], "sources": [self.ids["n"]]}])
        self.assertEqual(ledger.conflation_report()["records"], 1)  # m stays conflated
        ledger.check_against(merge_only["memory"])
        gated, _ = self.repair("OG")  # m shows no SPLIT symptom; m and n show never_together
        self.assertEqual([e["kind"] for e in gated["edits"]], ["merge"])
        self.assertEqual(gated["journal"][0]["symptoms"], ["never_together"])
        frozen, _ = self.repair("frozen")
        self.assertIs(frozen["memory"], self.run.memory)
        open_loop, ledger = self.repair("OL", open_loop=True)
        self.assertIs(open_loop["memory"], self.run.memory)
        closed_loop, _ = self.repair("O")
        self.assertEqual([e["kind"] for e in open_loop["edits"]], [e["kind"] for e in closed_loop["edits"]])

    def test_ol_follows_the_frozen_run_through_aliases(self) -> None:
        result, ledger = self.repair("OL", open_loop=True)
        m, n = self.ids["m"], self.ids["n"]
        edits = result["edits"]
        # the frozen run never saw the repair: it binds m (split-closed) and n (merged away) again
        self.run.commit("f5", [("BIND", frag("region:0005", [1.0, 0.0, 0.0], 0.0), MUG, m),
                               ("BIND", frag("region:0006", [1.0, 0.0, 0.0], 0.5), MUG, n)])
        ledger.apply_log_record(self.run.memory["transaction_log"][-1], recall={})
        ledger.close_tick(5)
        mug_id = next(i for i, inst in result["journal"][0]["successors"].items() if inst == MUG)
        self.assertEqual(ledger.owner(self.run.key("f5", "region:0006")), mug_id)  # n -> its canonical
        self.assertEqual(ledger.owner(self.run.key("f5", "region:0005")), m)       # m reopened
        relabelled = oracle.relabelled_memory(self.run.memory, ledger, self.run.fragments)
        by_id = {e["entity_id"]: e for e in relabelled["entities"]}
        self.assertEqual(sorted(by_id), sorted(ledger.records))
        self.assertEqual(evidence_keys(by_id[m]), {self.run.key("f5", "region:0005")})
        self.assertEqual(len(evidence_keys(by_id[mug_id])), 4)
        lm.validate_memory(relabelled)
        report = errors.analyse_run(self.run.memory["transaction_log"], labels=self.run.labels, totals={MUG: 5, BOWL: 1},
                                    recall_by_tick={4: {"region:0004": []}}, oracle_edits_by_tick={4: edits},
                                    continuity_events=[], pre_move_keys={}, max_pre_move_pixels={}, open_loop=True)
        self.assertEqual(report["fragmentation"]["per_instance"][MUG]["extra"], ["revived"])

    def test_open_loop_folds_of_closed_records(self) -> None:
        ledger = replay(self.run, open_loop=True)
        oracle.repair(self.run.memory, ledger, variant="OS", fragments=self.run.fragments, partition_of=self.partition)
        m, n = self.ids["m"], self.ids["n"]
        fold = {"transaction_id": "tx5", "tick": 5, "frame_digest": digest("f5"), "operations": [],
                "post_maintenance": {"dormancy": [], "dedup": [
                    {"canonical_entity_id": n, "folded_entity_id": m, "descriptor_cosine": 1.0}]}}
        ledger.apply_log_record(fold, recall={})
        self.assertNotIn(m, ledger.closed)
        self.assertEqual(ledger.alias[m], n)
        with self.assertRaisesRegex(errors.P2ErrorsError, "open_loop_has_no_memory_to_check"):
            errors.analyse_run([], labels={}, totals={}, recall_by_tick={}, oracle_edits_by_tick={},
                               continuity_events=[], pre_move_keys={}, max_pre_move_pixels={},
                               final_memory={"entities": []}, open_loop=True)


class RunnerState(unittest.TestCase):
    def test_history_and_surface_store(self) -> None:
        journal = [{"kind": "split", "closed": "e1", "successors": {"s1": MUG, "s2": BOWL}},
                   {"kind": "merge", "canonical": "s1", "sources": ["e2"]}]
        history = {"e1": {"matches_since_birth": 3.0}, "e2": {"matches_since_birth": 1.0}}
        out = oracle.inherit_history(history, journal, ["e1", "s1", "s2"])
        self.assertEqual(out, {"e1": {"matches_since_birth": 3.0}, "s1": {"matches_since_birth": 3.0},
                               "s2": {"matches_since_birth": 3.0}})
        run, ids = scenario()
        result = oracle.repair(run.memory, replay(run), variant="OS", fragments=run.fragments,
                               partition_of=dict(run.labels))
        frozen_store = {run.key("f3", "region:0003"): [[0.0, 0.0, 0.0]], run.key("f4", "region:0004"): [[0.5, 0.0, 0.0]]}
        full = {**frozen_store, run.key("f2", "region:0002"): [[0.05, 0.0, 0.0]]}
        store = oracle.surface_store_after(frozen_store, result["memory"], full)
        # the bowl successor was last seen at f2, whose points the frozen store had already dropped
        self.assertEqual(sorted(store), sorted(full))

    def test_guards(self) -> None:
        run, _ = scenario()
        ledger = replay(run, upto=3)
        with self.assertRaisesRegex(oracle.P2OracleError, "ledger_not_at_memory_tick"):
            oracle.repair(run.memory, ledger, variant="O", fragments=run.fragments, partition_of=run.labels)
        with self.assertRaisesRegex(oracle.P2OracleError, "oracle_variant_unknown"):
            oracle.repair(run.memory, replay(run), variant="OX", fragments=run.fragments, partition_of=run.labels)
        with self.assertRaisesRegex(oracle.P2OracleError, "fragment_store_missing"):
            oracle.repair(run.memory, replay(run), variant="O", fragments={}, partition_of=run.labels)


if __name__ == "__main__":
    unittest.main()
