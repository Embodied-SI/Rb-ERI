"""P2-04-1 edge layer on a hand-made episode: a mug stands on a table for 20 frames and on a desk for 10 more.
No file but the protocol's ``derived`` block is read."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_04a_candidates as cand  # noqa: E402
from identity_revision import p2_04a_metrics as metrics  # noqa: E402
from identity_revision import p2_04a_observer as layer_module  # noqa: E402
from vsmt import lean_runner as lr  # noqa: E402

RULE = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_04_protocol.json").read_text(encoding="utf-8"))["derived"]
SHAPE = (16, 16)
MUG, TABLE, DESK = "Mug|1", "Table|2", "Desk|4"
#: name -> (mask rows and columns, box min, box max)
ON_TABLE = {"mug": ((2, 5, 4, 7), [0.40, 0.80, 0.40], [0.50, 0.92, 0.50]),
            "table": ((5, 8, 1, 11), [0.00, 0.30, 0.00], [1.20, 0.78, 0.80])}
ON_DESK = {"mug": ((12, 15, 12, 15), [3.00, 0.50, 3.00], [3.10, 0.62, 3.10]),
           "desk": ((11, 14, 9, 16), [2.80, 0.10, 2.80], [3.60, 0.49, 3.60])}
TRUTH = [{"scored": True, "child": MUG, "parent": TABLE, "from_frame": 0, "until_frame": 20, "closed_by": "move", "origin": "initial"},
         {"scored": True, "child": MUG, "parent": DESK, "from_frame": 20, "until_frame": None, "closed_by": None, "origin": "move"}]


def mask(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    out = np.zeros(SHAPE, dtype=bool)
    out[r0:r1, c0:c1] = True
    return out


class Ledger:
    def __init__(self, majority: dict[str, str | None]) -> None:
        self.majority = majority

    def majority_of(self, record: str) -> str | None:
        return self.majority.get(record)


class Base:
    """The part of a base observer the layer reads."""

    def __init__(self) -> None:
        self.ledger = Ledger({"entity:mug": MUG, "entity:table": TABLE, "entity:desk": DESK, "entity:mug2": MUG})
        self.edits_by_tick: dict[int, list[dict]] = {}
        self.seen: list[int] = []

    def observe(self, step: dict, record: dict, **kwargs: object) -> None:
        self.seen.append(step["receipt"]["tick"])


class Episode:
    """Feeds frames to a layer; every fragment ``fragment:<name>`` is bound to the record ``entity:<name>``."""

    def __init__(self, layer: layer_module.EdgeLayer, slot: dict) -> None:
        self.layer, self.slot, self.base = layer, slot, Base()
        self.items: dict[str, list[dict]] = {}
        self.boxes: dict[str, tuple[list[float], list[float]]] = {}
        self.states: dict[str, str] = {}
        self.renamed: dict[str, str] = {}

    def frame(self, tick: int, parts: dict, *, visible: dict[str, int], dedup: list[dict] | None = None) -> None:
        digest = f"d{tick}"
        fragments = [{"fragment_id": f"fragment:{name}", "aabb_min_m": lower, "aabb_max_m": upper, "descriptor": [1.0, 0.0],
                      "pixel_count": int(mask(*where).sum())} for name, (where, lower, upper) in parts.items()]
        for name, (_, lower, upper) in parts.items():
            record = self.renamed.get(name, name)
            self.items.setdefault(record, []).append({"frame_digest": digest, "fragment_id": f"fragment:{name}", "tick": tick})
            self.boxes[record] = (lower, upper)
        entities = [{"entity_id": f"entity:{name}", "state": self.states.get(name, "active"), "evidence": list(items),
                     "versions": [{"opened_at": items[0]["tick"]}], "last_seen_tick": items[-1]["tick"],
                     "missed_opportunity_count": 0, "aabb_min_m": self.boxes[name][0], "aabb_max_m": self.boxes[name][1],
                     "centroid_m": [(a + b) / 2.0 for a, b in zip(*self.boxes[name])], "descriptor_mean": [1.0, 0.0]}
                    for name, items in sorted(self.items.items())]
        log = {"tick": tick, "transaction_id": f"transaction:{tick}", "operations": [], "post_maintenance": {"dedup": dedup or []}}
        step = {"receipt": {"tick": tick, "frame_digest": digest}, "view": {"fragments": fragments},
                "state": {"memory": {"tick": tick, "entities": entities, "transaction_log": [log]}}}
        self.slot.update({"frame_digest": digest, "fragment_ids": [f["fragment_id"] for f in fragments],
                          "masks": {"masks": np.stack([mask(*where) for where, _, _ in parts.values()])}})
        cache_frame = {lr.PUBLIC_DEPTH_VIEW_KEY: {"fragment_surface_points": {f["fragment_id"]: [] for f in fragments}}}
        layer_module.LayeredObserver(self.base, self.layer).observe(
            step, {}, cache_frame=cache_frame, private_record={"object_visibility": visible})

    def move(self, *, frames: int = 30) -> "Episode":
        for tick in range(1, frames + 1):
            if tick <= 20:
                self.frame(tick, ON_TABLE, visible={MUG: 9, TABLE: 30})
            else:
                self.frame(tick, ON_DESK, visible={MUG: 9, DESK: 15})
        return self


def episode(arm: str, **kwargs: object) -> Episode:
    slot: dict = {}
    kwargs.setdefault("types", cand.TYPES_OF["on"])
    layer = layer_module.EdgeLayer(arm=arm, period=10, rule=RULE, on_rows=TRUTH, min_pixels=1, masks_slot=slot, **kwargs)
    return Episode(layer, slot)


class Rule(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ep = episode("rule", count_persistence=True).move()
        cls.out = cls.ep.layer.outputs()

    def test_the_edge_follows_the_mug(self) -> None:
        programs = [[(a["atom"], a.get("reason"), a.get("parent")) for a in d["program"]] for d in self.out["decisions"]]
        self.assertEqual(programs, [[("LINK", None, "entity:table")], [],
                                    [("UNLINK", "relink", None), ("LINK", None, "entity:desk")]])
        (edge,) = [e for e in self.out["store"]["edges"] if e["closed_at"] is None]
        self.assertEqual((edge["child"], edge["parent"], edge["opened_at"]), ("entity:mug", "entity:desk", 30))
        (old,) = [e for e in self.out["store"]["edges"] if e["closed_at"] is not None]
        self.assertEqual((old["parent"], old["opened_at"], old["closed_at"], old["closing_reason"], old["observed"]),
                         ("entity:table", 10, 30, "relink", list(range(11, 21))))
        self.assertEqual((self.ep.base.seen, self.out["frames"], self.out["violations"]), (list(range(1, 31)), 30, []))

    def test_edge_counts_and_change_records(self) -> None:
        counts = self.out["edge_counts"]["on"]
        # open from tick 10: true through tick 20, stale for ticks 21 to 29, true again at tick 30
        self.assertEqual((counts["truth_observable"], counts["predicted"], counts["tp"], counts["false"]), (30, 21, 12, 9))
        self.assertEqual(self.out["held"], [
            {"child_instance": MUG, "parent_instance": DESK, "frames": [[29, 29]]},
            {"child_instance": MUG, "parent_instance": TABLE, "frames": [[9, 28]]}])
        self.assertEqual(self.out["truth_changes"], [{"child_instance": MUG, "old_parent_instance": TABLE,
                                                      "new_parent_instance": DESK, "frame": 20}])
        (closure,) = self.out["closures"]
        self.assertEqual({k: closure[k] for k in ("tick", "reason", "by", "child_instance", "parent_instance", "true_at_closing",
                                                  "in_history")},
                         {"tick": 30, "reason": "relink", "by": "decision", "child_instance": MUG, "parent_instance": TABLE,
                          "true_at_closing": False, "in_history": True})

    def test_change_metrics_of_the_episode(self) -> None:
        counts = metrics.change_counts(self.out)
        # the change is observable at frame 20 of 30: nothing is judged 10 frames later
        self.assertEqual({k: counts[k] for k in ("changes", "changes_old_held", "stale_judged_at_10", "new_judged_at_10",
                                                 "new_at_end", "unlinks_judged", "unlinks_false", "history_correct")},
                         {"changes": 1, "changes_old_held": 1, "stale_judged_at_10": 0, "new_judged_at_10": 0,
                          "new_at_end": 1, "unlinks_judged": 1, "unlinks_false": 0, "history_correct": 1})
        row = metrics.episode_row(self.out)
        self.assertAlmostEqual(row["edge_prf"]["precision"], 12 / 21)

    def test_rows_are_sealed_then_labelled(self) -> None:
        self.assertEqual([len(entry["candidates"]) for entry in self.out["candidates"]], [1, 0, 2])
        self.assertEqual([entry["seal"] for entry in self.out["labels"]], [entry["seal"] for entry in self.out["candidates"]])
        labels = self.out["labels"][2]["labels"]
        self.assertEqual(sorted((cid.split("|")[1], label["positive"]) for cid, label in labels.items()),
                         [("on_link", True), ("on_unlink", True)])
        self.assertEqual(self.out["candidate_recall"], {"on": {"truth_observable": 2, "offered": 2, "recall": 1.0, "min": 0.8}})
        self.assertEqual((self.out["edge_types"], sorted(self.out["label_consistency"]["on"])),
                         (["on"], ["min", "on_link", "on_unlink"]))
        miss = self.out["recall_miss"]["on"]
        self.assertEqual((miss["link_needed"], miss["link_offered"], miss["unlink_needed"], miss["unlink_offered"], miss["held"]),
                         (2, 2, 1, 1, 1))
        self.assertEqual(json.loads(json.dumps(self.out)), self.out)

    def test_persistence_counts_of_the_rollout(self) -> None:
        self.assertEqual(self.out["persistence_counts"], {
            "opened": 2, "opened_true": 2, "true_frames": 20, "true_to_false": 1, "false_frames": 0, "confirm_true": 10,
            "confirm_false": 0, "contradict_true": 10, "contradict_false": 0})


class OtherArms(unittest.TestCase):
    def test_observe_keeps_the_store_empty(self) -> None:
        out = episode("observe").move().layer.outputs()
        self.assertEqual((out["store"]["edges"], out["edge_counts"]["on"]["predicted"]), ([], 0))
        self.assertEqual([len(entry["candidates"]) for entry in out["candidates"]], [1, 1, 1])
        self.assertEqual(out["recall_miss"]["on"]["link_offered"], 3)

    def test_teacher_arm_and_an_unlabelled_run(self) -> None:
        out = episode("T-E").move().layer.outputs()
        self.assertEqual(out["edge_counts"]["on"]["tp"], 12)   # decisions come at repair ticks: the same 9 stale frames
        plain = episode("rule", label_rows=False).move().layer.outputs()
        self.assertEqual((plain["labels"], plain["recall_miss"], plain["candidate_recall"]), ([], None, None))
        self.assertEqual(plain["store_digest"], episode("rule").move().layer.outputs()["store_digest"])
        with self.assertRaisesRegex(layer_module.P2EdgeLayerError, "teacher_arm_needs_labels"):
            episode("T-E", label_rows=False)

    def test_no_version_drops_the_closed_edge(self) -> None:
        scorer = lambda rows: {row["candidate_id"]: 0.9 for row in rows}  # noqa: E731
        out = episode("NoVersion", scorer=scorer).move().layer.outputs()
        self.assertEqual(([e["parent"] for e in out["store"]["edges"]], out["store_size"]["dropped"]["edges"]),
                         (["entity:desk"], 1))
        self.assertEqual([c["in_history"] for c in out["closures"]], [False])
        link_only = episode("LinkOnly", scorer=scorer).move().layer.outputs()
        self.assertEqual([(e["parent"], e["closed_at"]) for e in link_only["store"]["edges"]], [("entity:table", None)])
        self.assertEqual(link_only["decisions"][2]["skipped"], {"30|on_link|entity:mug|entity:desk": "replaced_edge_open"})

    def test_persist_closes_when_the_belief_falls(self) -> None:
        parameters = {"initial_log_odds": 1.0, "decay_per_frame": 0.0, "confirmation_gain": 0.1, "contradiction_weight": 0.5}
        out = episode("persist", persistence=parameters).move().layer.outputs()
        # 1.0 + 10 confirmations x 0.1 - 10 frames away x 0.5 < 0 at tick 30
        self.assertEqual([[a["atom"] for a in d["program"]] for d in out["decisions"]], [["LINK"], [], ["UNLINK", "LINK"]])
        patient = episode("persist", persistence={**parameters, "contradiction_weight": 0.1}).move().layer.outputs()
        self.assertEqual([[a["atom"] for a in d["program"]] for d in patient["decisions"]], [["LINK"], [], []])


class Propagation(unittest.TestCase):
    def test_a_fold_moves_the_edge_and_a_retract_closes_it(self) -> None:
        run = episode("rule")
        for tick in range(1, 11):
            run.frame(tick, ON_TABLE, visible={MUG: 9, TABLE: 30})
        # tick 11: the node memory folds the mug record into another record of the mug
        run.items["mug2"] = run.items.pop("mug")
        run.boxes["mug2"] = run.boxes.pop("mug")
        run.renamed["mug"] = "mug2"
        run.frame(11, ON_TABLE, visible={MUG: 9, TABLE: 30},
                  dedup=[{"canonical_entity_id": "entity:mug2", "folded_entity_id": "entity:mug"}])
        (edge,) = run.layer.store.open_edges("on")
        self.assertEqual((edge["child"], edge["parent"]), ("entity:mug2", "entity:table"))
        run.states["table"] = "retracted"
        run.frame(12, {"mug": ON_TABLE["mug"]}, visible={MUG: 9})
        out = run.layer.outputs()
        self.assertEqual(out["store"]["edges"][0]["closing_reason"], "endpoint_retracted")
        (closure,) = out["closures"]
        self.assertEqual((closure["by"], closure["reason"], closure["child_instance"], closure["true_at_closing"]),
                         ("propagation", "endpoint_retracted", MUG, None))
        self.assertEqual(out["counts"]["closed:endpoint_retracted"], 1)

    def test_masks_of_another_frame_are_refused(self) -> None:
        run = episode("rule")
        run.frame(1, ON_TABLE, visible={MUG: 9, TABLE: 30})
        run.slot["frame_digest"] = "stale"
        with self.assertRaisesRegex(layer_module.P2EdgeLayerError, "masks_not_of_this_frame"):
            run.layer.frame({"receipt": {"tick": 2, "frame_digest": "d2"},
                             "state": {"memory": {"tick": 2, "entities": [], "transaction_log": [{"tick": 2}]}}},
                            cache_frame={}, private_record={}, base=run.base)


class EdgeTypesApart(unittest.TestCase):
    def test_part_of_rows_leave_the_on_edge_alone(self) -> None:
        both = episode("rule", types=cand.TYPES).move().layer.outputs()
        alone = episode("rule").move().layer.outputs()
        self.assertEqual(both["edge_types"], ["on", "part_of"])
        self.assertEqual(both["edge_counts"]["on"], alone["edge_counts"]["on"])
        self.assertEqual(both["recall_miss"]["on"], alone["recall_miss"]["on"])
        self.assertEqual(set(both["candidate_recall"]), {"on", "part_of"})
        self.assertEqual(metrics.episode_row(both)["change_counts"], metrics.episode_row(alone)["change_counts"])
        self.assertIsNone(metrics.episode_row(both, "part_of")["change_counts"])


class SeveralArmsInOneReplay(unittest.TestCase):
    """One layer per arm beside one base observer; the first layer feeds the evidence the others read."""

    ARMS = ("rule", "T-E", "observe")

    def shared(self) -> Episode:
        slot: dict = {}
        on = cand.TYPES_OF["on"]
        first = layer_module.EdgeLayer(arm=self.ARMS[0], period=10, rule=RULE, on_rows=TRUTH, min_pixels=1, masks_slot=slot,
                                       types=on)
        rest = [layer_module.EdgeLayer(arm=arm, period=10, rule=RULE, on_rows=TRUTH, min_pixels=1, masks_slot=slot,
                                       evidence=first.evidence, types=on) for arm in self.ARMS[1:]]
        return Episode([first, *rest], slot).move()

    def test_each_layer_equals_its_own_replay(self) -> None:
        run = self.shared()
        self.assertEqual(run.base.seen, list(range(1, 31)))  # the base observer saw every frame once
        for layer in run.layer:
            alone = episode(layer.arm).move().layer.outputs()
            self.assertEqual(layer.outputs(), alone, layer.arm)
        self.assertEqual([len(layer.store.open_edges("on")) for layer in run.layer], [1, 1, 0])

    def test_the_layers_must_share_the_first_layers_evidence(self) -> None:
        slot: dict = {}
        make = lambda arm, **kw: layer_module.EdgeLayer(arm=arm, period=10, rule=RULE, on_rows=TRUTH, min_pixels=1,  # noqa: E731
                                                        masks_slot=slot, **kw)
        first = make("rule")
        with self.assertRaisesRegex(layer_module.P2EdgeLayerError, "layers_must_share_the_first_layers_evidence"):
            layer_module.LayeredObserver(Base(), [first, make("T-E")])
        with self.assertRaisesRegex(layer_module.P2EdgeLayerError, "first_layer_must_own_the_evidence"):
            layer_module.LayeredObserver(Base(), [make("T-E", evidence=first.evidence), first])
        with self.assertRaisesRegex(layer_module.P2EdgeLayerError, "edge_layer_arm_repeated"):
            layer_module.LayeredObserver(Base(), [first, make("rule", evidence=first.evidence)])

    def test_a_reading_layer_refuses_a_frame_its_evidence_has_not_seen(self) -> None:
        slot: dict = {}
        owner = layer_module.EdgeLayer(arm="rule", period=10, rule=RULE, on_rows=TRUTH, min_pixels=1, masks_slot=slot)
        reader = layer_module.EdgeLayer(arm="T-E", period=10, rule=RULE, on_rows=TRUTH, min_pixels=1, masks_slot=slot,
                                        evidence=owner.evidence)
        run = Episode(reader, slot)
        with self.assertRaisesRegex(layer_module.P2EdgeLayerError, "first_layer_must_own_the_evidence"):
            run.frame(1, ON_TABLE, visible={MUG: 9, TABLE: 30})
        slot.update({"frame_digest": "d1"})
        memory = {"tick": 1, "entities": [], "transaction_log": [{"tick": 1, "transaction_id": "transaction:1"}]}
        with self.assertRaisesRegex(layer_module.P2EdgeLayerError, "shared_evidence_not_fed_for_this_frame"):
            reader.frame({"receipt": {"tick": 1, "frame_digest": "d1"}, "view": {"fragments": []}, "state": {"memory": memory}},
                         cache_frame={}, private_record={}, base=run.base)


if __name__ == "__main__":
    unittest.main()
