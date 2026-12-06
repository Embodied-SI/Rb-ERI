"""P2-02g probe (ruling of 2026-12-06 on check K): symptom inputs, the read-only recorder on OG replays committed by
the frozen executor, event attribution and RETRACT origins.

- Symptom inputs: ``split_detail`` and ``merge_detail`` re-derive exactly what ``p2_02_oracle`` finds.
- Recorder: four OG runs through ``lean_memory.apply_program`` with the observer's state handling (a moved mug, its
  pre-move evidence in ticks 1 and 2, its reappearance at tick 3, a deduplication tick at 4).  Each run gives the same
  memory with and without the probe, and its event falls in one attribution category.
- Attribution, selection, RETRACT origins and the summaries on synthetic records.
CPU only; no frozen node audit runs; no file is read.
"""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_02_errors as errors  # noqa: E402
from identity_revision import p2_02_observer as obs  # noqa: E402
from identity_revision import p2_02_oracle as oracle  # noqa: E402
from identity_revision import p2_02g_probe as probe  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402
from vsmt import lean_runner as lr  # noqa: E402

MUG, BOWL = "Mug|surface|2|4", "Bowl|surface|3|1"
ORIGINAL_MERGE_SYMPTOMS = oracle.merge_symptoms


def digest(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def frag(fid: str, descriptor: list[float], x: float, *, pixels: int = 400) -> dict:
    return {"fragment_id": fid, "descriptor": descriptor, "centroid_m": [x, 0.0, 0.0],
            "aabb_min_m": [x - 0.1, -0.1, -0.1], "aabb_max_m": [x + 0.1, 0.1, 0.1], "pixel_count": pixels,
            "supported_by": None}


class Runner:
    """The runner's state handling around ``apply_program`` (as in test_p2_02_replay), with a moved mug: frames 0 and 1
    are before the window end, and a frame may carry the mug's 102-0 reappearance."""

    def __init__(self, *, variant: str = "OG", period: int = 2) -> None:
        self.teacher = SimpleNamespace(evidence={}, interventions={MUG: "move"}, window_end=1, carriers_before_move={})
        self.observer = obs.Observer(variant=variant, dedup_period=period).bind(self.teacher)
        self.state = {"memory": lm.empty_memory(episode_id="ep-0001"), "existence_history": {}, "surface_points": {},
                      "arm_state": {"log_odds": {}}}

    def frame(self, seed: str, ops: list[tuple], *, reappears: str | None = None) -> None:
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
                                  dormancy_missed_opportunity_limit=2, dedup=None)
        live = [str(e["entity_id"]) for e in memory["entities"]]
        state = {"memory": memory, "existence_history": {e: {"matches_since_birth": 1.0} for e in live},
                 "arm_state": {"log_odds": {e: 1.0 for e in live}},
                 "surface_points": lr.updated_surface_store(self.state["surface_points"], memory,
                                                            {"frame_digest": dg, "fragment_surface_points": points})}
        tick = int(memory["tick"])
        step = {"receipt": {"tick": tick, "frame_digest": dg, "recall": {fid: [] for fid in assignment},
                            "assignment": assignment}, "state": state, "view": {"fragments": fragments}}
        continuity = {"reobserved": {MUG: reappears}} if reappears else None
        record = {"tick": tick, "frame_index": tick - 1, "targets": targets, "identity_continuity": continuity,
                  "recovery_flags": None}
        self.observer.observe(step, record, teacher=self.teacher,
                              cache_frame={lr.PUBLIC_DEPTH_VIEW_KEY: {"fragment_surface_points": points}},
                              private_record={"object_visibility": {}}, instances=instances, truth_table={}, tracker_truth={})
        self.state = step["state"]

    def born(self) -> str:
        return next(o["entity_id"] for o in self.state["memory"]["transaction_log"][-1]["operations"] if o["atom"] == "BIRTH")


def scenario(run: Runner, name: str) -> None:
    """Ticks 1-2 pre-move mug evidence; tick 3 the mug reappears; tick 4 (deduplication) is probed.

    - ``far_dissimilar``: the reappearance is a new record 3 m away with an orthogonal descriptor (cosine 0);
    - ``far_similar``: the same, with the pre-move descriptor (cosine 1), both records active;
    - ``reappearance_conflated``: the reappearance record also takes a bowl fragment at tick 4 (no SPLIT symptom);
    - ``pre_move_conflated``: the pre-move record took a bowl fragment at tick 2 (no SPLIT symptom).
    """

    run.frame("f1", [("BIRTH", frag("region:0001", [1.0, 0.0, 0.0], 0.0), MUG)])
    a = run.born()
    second = ("BIND", frag("region:0002", [0.0, 1.0, 0.0], 0.05), BOWL, a) if name == "pre_move_conflated" \
        else ("BIND", frag("region:0002", [1.0, 0.0, 0.0], 0.05), MUG, a)
    run.frame("f2", [second])
    descriptor = [0.0, 1.0, 0.0] if name == "far_dissimilar" else [1.0, 0.0, 0.0]
    run.frame("f3", [("BIRTH", frag("region:0003", descriptor, 3.0), MUG)], reappears="region:0003")
    b = run.born()
    run.frame("f4", [("BIND", frag("region:0004", [0.0, 1.0, 0.0], 3.01), BOWL, b)] if name == "reappearance_conflated" else [])


def probed(name: str, *, variant: str = "OG") -> tuple[Runner, probe.Recorder]:
    recorder = probe.Recorder()
    restore = probe.install(recorder, observer_module=obs, oracle_module=oracle)
    try:
        run = Runner(variant=variant)
        scenario(run, name)
    finally:
        restore()
    return run, recorder


class SymptomInputs(unittest.TestCase):
    def entity(self, evidence: list[tuple]) -> tuple[dict, dict]:
        memory = lm.empty_memory(episode_id="ep-0001")
        fragments, entity_id = {}, None
        for n, (seed, descriptor, x, retract) in enumerate(evidence, start=1):
            if retract:
                memory = lm.apply_program(memory, {"frame_digest": digest(seed + "r"), "operations": [
                    {"atom": "RETRACT", "entity_id": entity_id}]}, method_id="p2.test.v1",
                    dormancy_missed_opportunity_limit=9, dedup=None)
            fragment = frag(f"region:{n:04d}", descriptor, x)
            atom = "BIRTH" if entity_id is None else ("REACTIVATE" if retract else "BIND")
            op = {"atom": atom, "fragment": fragment, **({} if entity_id is None else {"entity_id": entity_id})}
            memory = lm.apply_program(memory, {"frame_digest": digest(seed), "operations": [op]}, method_id="p2.test.v1",
                                      dormancy_missed_opportunity_limit=9, dedup=None)
            fragments[errors.evidence_key(digest(seed), fragment["fragment_id"])] = {"tick": int(memory["tick"]), "fragment": fragment}
            entity_id = entity_id or memory["entities"][0]["entity_id"]
        return memory["entities"][0], fragments

    def test_split_detail_rederives_the_oracle(self) -> None:
        cases = [
            [("f1", [1.0, 0.0, 0.0], 0.0, False), ("f2", [1.0, 0.0, 0.0], 2.0, False)],  # jump 2 m
            [("f1", [1.0, 0.0, 0.0], 0.0, False), ("f2", [1.0, 0.0, 0.0], 0.4, False),
             ("f3", [0.0, 1.0, 0.0], 9.0, True), ("f4", [0.0, 1.0, 0.0], 9.1, False)],  # jump across a REACTIVATE; 2-means
            [("f1", [1.0, 0.0, 0.0], 0.0, False), ("f2", [0.9, 0.1, 0.0], 0.2, False)],  # quiet
        ]
        expected = [["consecutive_evidence_jump"], ["two_means_separated"], []]
        for evidence, names in zip(cases, expected):
            entity, fragments = self.entity(evidence)
            detail = probe.split_detail(entity, fragments)
            self.assertEqual(oracle.split_symptoms(entity, fragments), names)
            self.assertEqual(probe.split_symptoms_from(detail), names)
        self.assertEqual(detail["fragments"], 2)
        self.assertAlmostEqual(detail["max_jump_m"], 0.2)
        self.assertIsNone(detail["two_means"])

    def test_merge_detail_rederives_the_oracle(self) -> None:
        base = {"descriptor_mean": [1.0, 0.0, 0.0], "centroid_m": [0.0, 0.0, 0.0], "state": "active",
                "last_seen_tick": 5, "versions": [{"opened_at": 1}], "evidence": [{"frame_digest": "d1"}]}
        other = dict(base, centroid_m=[0.5, 0.0, 0.0], versions=[{"opened_at": 6}], evidence=[{"frame_digest": "d6"}])
        cases = {
            "never_together": (base, other),
            "far": (base, dict(other, centroid_m=[3.0, 0.0, 0.0])),
            "reborn": (dict(base, state="dormant"), dict(other, centroid_m=[3.0, 0.0, 0.0])),
            "seen_together": (base, dict(other, evidence=[{"frame_digest": "d1"}])),
            "dissimilar": (base, dict(other, descriptor_mean=[0.0, 1.0, 0.0])),
        }
        for name, (a, b) in cases.items():
            detail = probe.merge_detail(a, b)
            self.assertEqual(probe.merge_symptoms_from(detail), oracle.merge_symptoms(a, b), name)
        self.assertEqual(probe.missing_merge_tests(probe.merge_detail(*cases["far"])),
                         ["farther_than_1m", "neither_retracted_nor_dormant"])
        self.assertEqual(probe.missing_merge_tests(probe.merge_detail(*cases["seen_together"])),
                         ["seen_together", "neither_retracted_nor_dormant"])
        late = (dict(base, state="retracted", last_seen_tick=9), dict(other, centroid_m=[3.0, 0.0, 0.0]))
        self.assertEqual(oracle.merge_symptoms(*late), [])  # born at 6, before the retracted record was last seen
        self.assertEqual(probe.missing_merge_tests(probe.merge_detail(*late)), ["farther_than_1m", "born_before_last_seen"])


class RecorderOnOGRuns(unittest.TestCase):
    def test_the_probe_changes_nothing(self) -> None:
        originals = (obs.Observer._repair, oracle.split_symptoms, oracle.merge_groups, oracle.merge_symptoms)
        for name in ("far_dissimilar", "far_similar", "reappearance_conflated", "pre_move_conflated"):
            plain = Runner()
            scenario(plain, name)
            run, recorder = probed(name)
            self.assertEqual(run.state["memory"]["memory_digest"], plain.state["memory"]["memory_digest"], name)
            self.assertEqual(run.observer.journal, plain.observer.journal, name)
            self.assertEqual([t["tick"] for t in recorder.ticks], [4], name)  # tick 2 has no event yet
            self.assertFalse(recorder.checks.get("split_inconsistent") or recorder.checks.get("merge_inconsistent"))
        restored = (obs.Observer._repair, oracle.split_symptoms, oracle.merge_groups, oracle.merge_symptoms)
        for before, after in zip(originals, restored):
            self.assertIs(after, before)

    def test_other_variants_are_not_probed(self) -> None:
        run, recorder = probed("far_similar", variant="O")
        self.assertEqual(recorder.ticks, [])

    def attribution(self, name: str) -> tuple[dict, dict]:
        run, recorder = probed(name)
        info = recorder.ticks[0]["objects"][MUG]
        row = probe.attribute({"object": MUG, "tick": 3}, recorder.ticks, horizon_tick=13)
        return info, row

    def test_far_dissimilar_is_a_cosine_miss(self) -> None:
        info, row = self.attribution("far_dissimilar")
        self.assertEqual(info["events"], [{"tick": 3, "reappearance_key": errors.evidence_key(digest("f3"), "region:0003")}])
        self.assertEqual(info["pre_move_key_count"], 2)
        self.assertEqual(len(info["lineages"]), 2)
        self.assertEqual(len(info["pairs"]), 1)
        self.assertEqual(info["pairs"][0]["symptoms"], [])
        self.assertEqual(info["merged"], [])
        self.assertEqual(row["category"], "no_symptom_cosine")
        self.assertEqual(row["probe_tick"], 4)
        self.assertAlmostEqual(row["best_pair"]["cosine"], 0.0)
        self.assertGreater(row["best_pair"]["centroid_distance_m"], 2.9)

    def test_far_similar_is_a_geometry_or_state_miss(self) -> None:
        info, row = self.attribution("far_similar")
        self.assertEqual(row["category"], "no_symptom_geometry_or_state")
        self.assertEqual(row["missing"], ["farther_than_1m", "neither_retracted_nor_dormant"])

    def test_conflated_reappearance_record(self) -> None:
        info, row = self.attribution("reappearance_conflated")
        self.assertEqual(row["category"], "reappearance_not_in_lineage")
        self.assertTrue(row["record_conflated"])
        self.assertTrue(row["split_examined"])
        self.assertEqual(row["split_symptoms"], [])
        self.assertEqual(len(info["split"]), 1)

    def test_conflated_pre_move_record(self) -> None:
        info, row = self.attribution("pre_move_conflated")
        self.assertEqual(row["category"], "pre_move_not_in_lineage")
        self.assertEqual(row["holders"], [{"conflated": True, "keys": 1, "split_symptoms": []}])
        self.assertEqual(row["unowned_keys"], 0)
        self.assertEqual(info["pairs"], [])  # one lineage only: merge_groups has no mug group


class Attribution(unittest.TestCase):
    TICK = {"tick": 20, "objects": {MUG: {
        "reappearance": [{"event_tick": 15, "key": "k3", "owner": None, "majority": None, "conflated": False}],
        "pre_move": [{"record": "e1", "keys": 2, "majority": MUG, "conflated": False}],
        "lineages": ["e1"], "split": [], "pairs": [], "merged": []}}}

    def test_not_committed_and_no_probe(self) -> None:
        self.assertEqual(probe.attribute({"object": MUG, "tick": 15}, [self.TICK], horizon_tick=25)["category"],
                         "reappearance_not_committed")
        self.assertEqual(probe.attribute({"object": MUG, "tick": 15}, [self.TICK], horizon_tick=19)["category"],
                         "no_probe_tick")
        self.assertEqual(probe.attribute({"object": BOWL, "tick": 15}, [self.TICK], horizon_tick=25)["category"],
                         "no_probe_tick")

    def test_other_reasons(self) -> None:
        tick = json.loads(json.dumps(self.TICK))
        info = tick["objects"][MUG]
        info["reappearance"][0].update(owner="e1", majority=MUG)
        self.assertEqual(probe.attribute({"object": MUG, "tick": 15}, [tick], horizon_tick=25)["reason"],
                         "reappearance_record_holds_pre_move_evidence")
        info["reappearance"][0].update(owner="e2")
        self.assertEqual(probe.attribute({"object": MUG, "tick": 15}, [tick], horizon_tick=25)["reason"], "pair_not_read")
        info["pairs"] = [{"a": "e1", "b": "e2", "symptoms": ["reborn"], "detail": {"cosine": 0.9}}]
        self.assertEqual(probe.attribute({"object": MUG, "tick": 15}, [tick], horizon_tick=25)["reason"], "pair_with_symptom")
        self.assertEqual(probe.attribute({"object": MUG, "tick": 16}, [tick], horizon_tick=25)["reason"],
                         "event_not_snapshotted")

    def test_attribute_episode_uses_the_horizons(self) -> None:
        selection = {"selected": [{"object": MUG, "tick": 15, "horizons": ["10", "end"], "og_hc10": False,
                                   "og_hc_end": False}]}
        rows = probe.attribute_episode(selection, [self.TICK], frames=22)
        self.assertEqual([(r["horizon"], r["category"]) for r in rows],
                         [("10", "reappearance_not_committed"), ("end", "reappearance_not_committed")])
        rows = probe.attribute_episode(selection, [self.TICK], frames=18)  # the episode ends before the probed tick
        self.assertEqual({r["category"] for r in rows}, {"no_probe_tick"})

    def test_select_events(self) -> None:
        o = [{"object": MUG, "tick": 3, "hc10": True, "hc_end": True}, {"object": BOWL, "tick": 5, "hc10": True, "hc_end": True},
             {"object": "Cup|1", "tick": 7, "hc10": False, "hc_end": False}]
        og = [{"object": MUG, "tick": 3, "hc10": False, "hc_end": True}, {"object": BOWL, "tick": 5, "hc10": True, "hc_end": True},
              {"object": "Cup|1", "tick": 7, "hc10": True, "hc_end": False}]
        selection = probe.select_events(o, og)
        self.assertEqual(selection["selected"], [{"object": MUG, "tick": 3, "horizons": ["10"], "og_hc10": False,
                                                  "og_hc_end": True}])
        self.assertEqual(selection["table"]["10:O_missed:OG_kept"], 1)
        self.assertEqual(selection["table"]["end:O_kept:OG_kept"], 2)
        with self.assertRaises(probe.P2ProbeError):
            probe.select_events(o, og[:2])

    def test_summary(self) -> None:
        rows = [{"horizon": "10", "category": "no_symptom_cosine", "og_kept_at_end": True,
                 "best_pair": {"cosine": 0.4, "centroid_distance_m": 2.0}},
                {"horizon": "10", "category": "no_symptom_geometry_or_state", "og_kept_at_end": False,
                 "best_pair": {"cosine": 0.8, "centroid_distance_m": 3.0}, "missing": ["farther_than_1m", "neither_retracted_nor_dormant"]},
                {"horizon": "end", "category": "other", "reason": "pair_not_read", "og_kept_at_end": False}]
        summary = probe.summarise_attributions(rows)
        self.assertEqual(summary["10"]["events"], 2)
        self.assertEqual(summary["10"]["categories"]["no_symptom_cosine"], 1)
        self.assertEqual(summary["10"]["og_kept_at_end"], 1)
        self.assertEqual(summary["10"]["missing_merge_tests"], {"farther_than_1m": 1, "neither_retracted_nor_dormant": 1})
        self.assertAlmostEqual(summary["10"]["best_pair_cosine"]["median"], 0.6)
        self.assertEqual(summary["end"]["other_reasons"], {"pair_not_read": 1})


class RetractOrigins(unittest.TestCase):
    def test_origins_and_ages(self) -> None:
        journal = [{"tick": 2, "kind": "split", "closed": "m", "successors": {"s1": MUG, "s2": BOWL}, "symptoms": []},
                   {"tick": 4, "kind": "merge", "instance": MUG, "canonical": "c", "sources": ["d"], "symptoms": []}]
        log = [{"tick": 2, "operations": [{"atom": "RETRACT", "entity_id": "s1"}]},  # same tick as the split: before it
               {"tick": 3, "operations": [{"atom": "RETRACT", "entity_id": "s2"}, {"atom": "BIND", "entity_id": "s1"}]},
               {"tick": 5, "operations": [{"atom": "RETRACT", "entity_id": "m"}, {"atom": "RETRACT", "entity_id": "c"},
                                          {"atom": "RETRACT", "entity_id": "s1"}]},
               {"tick": 6, "operations": [{"atom": "RETRACT", "entity_id": "x"}]}]
        out = probe.retract_origins(log, journal)
        self.assertEqual(out["by_origin"], {"split_successor": 2, "split_closed": 1, "merge_canonical": 1, "untouched": 2})
        self.assertEqual(out["successor_ages"], [1, 3])
        with self.assertRaises(probe.P2ProbeError):
            probe.retract_origins(log, [{"tick": 1, "kind": "relink"}])
        rows = [{"variant": "O", **out, "frr": {"false_retracts": 2, "judged_retracts": 5}},
                {"variant": "O", **out, "frr": {"false_retracts": 1, "judged_retracts": 1}}]
        summary = probe.summarise_retracts(rows)["O"]
        self.assertEqual((summary["runs"], summary["retracts"], summary["false_retracts"], summary["judged_retracts"]),
                         (2, 12, 3, 6))
        self.assertEqual(summary["successor_age_ticks"]["n"], 4)


if __name__ == "__main__":
    unittest.main()
