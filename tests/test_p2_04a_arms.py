"""P2-04-1 arms: decisions on sealed ``on`` rows, the selected program and the persistence filter.  No file is read."""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_04a_arms as arms  # noqa: E402
from identity_revision.p2_04a_store import EdgeStore  # noqa: E402

NODES = {name: "active" for name in ("mug", "pen", "table", "desk", "shelf")}


def link(tick: int, child: str, parent: str, *, top: bool, volume: float, rank: int = 1, replaces: str | None = None) -> dict:
    row = {"candidate_id": f"{tick}|on_link|{child}|{parent}", "type": "on_link", "child": child, "parent": parent,
           "reasons": [], "scores": {"rank": rank, "top_test": top, "parent_volume_m3": volume}}
    if replaces is not None:
        row["replaces"] = replaces
    return row


def unlink(tick: int, edge: dict, *, away: int = 1, without: int = 0) -> dict:
    reasons = [name for name, n in (("seen_away", away), ("parent_without_child", without)) if n]
    return {"candidate_id": f"{tick}|on_unlink|{edge['edge_id']}", "type": "on_unlink", "edge_id": edge["edge_id"],
            "child": edge["child"], "parent": edge["parent"], "reasons": reasons,
            "scores": {"frames_away": away, "frames_parent_without_child": without}}


def store_with(*pairs: tuple[str, str], tick: int = 10) -> EdgeStore:
    store = EdgeStore()
    program = [{"atom": "LINK", "type": "on", "child": c, "parent": p} for c, p in pairs]
    assert store.execute(program, tick=tick, transaction="transaction:0", nodes=NODES)["committed"]
    return store


def run(arm: str, rows: list[dict], store: EdgeStore, **kwargs) -> dict:
    chosen = arms.select(rows, arms.decide(arm, rows, **kwargs), store, NODES, tick=60)
    before = store.digest()
    receipt = store.copy().execute(chosen["program"], tick=60, transaction="transaction:1", nodes=NODES)
    assert receipt["committed"], receipt
    assert store.digest() == before
    return chosen


def part_link(tick: int, child: str, parent: str, *, box: bool, volume: float) -> dict:
    return {"candidate_id": f"{tick}|part_of_link|{child}|{parent}", "type": "part_of_link", "child": child,
            "parent": parent, "reasons": [], "scores": {"rank": 1, "box_test": box, "parent_volume_m3": volume}}


class EdgeTypes(unittest.TestCase):
    def test_a_child_takes_one_edge_of_each_type(self) -> None:
        rows = [link(60, "mug", "table", top=True, volume=1.0), part_link(60, "mug", "shelf", box=True, volume=2.0),
                part_link(60, "mug", "desk", box=True, volume=3.0), part_link(60, "pen", "desk", box=False, volume=3.0)]
        chosen = run("rule", rows, EdgeStore())
        self.assertEqual([(a["type"], a["subtype"], a["child"], a["parent"]) for a in chosen["program"]],
                         [("on", "support", "mug", "table"), ("part_of", "part", "mug", "shelf")])
        self.assertEqual(chosen["skipped"], {"60|part_of_link|mug|desk": "child_linked_in_this_program"})

    def test_a_learned_arm_leaves_an_untrained_type_to_the_rule(self) -> None:
        rows = [link(60, "mug", "table", top=False, volume=1.0), part_link(60, "mug", "shelf", box=True, volume=2.0),
                part_link(60, "pen", "desk", box=False, volume=3.0)]
        asked: list[str] = []

        def scorer(chosen: list[dict]) -> dict[str, float]:
            asked.extend(row["candidate_id"] for row in chosen)
            return {row["candidate_id"]: 0.9 for row in chosen}

        decision = arms.decide("learned", rows, scorer=scorer, rule_types=("part_of_link", "part_of_unlink"))
        self.assertEqual(asked, [rows[0]["candidate_id"]])
        self.assertEqual(decision["link"], {rows[0]["candidate_id"]: (-0.9,), rows[1]["candidate_id"]: (2.0,)})
        with self.assertRaisesRegex(arms.P2EdgeArmsError, "rule_types_unknown"):
            arms.decide("learned", rows, scorer=scorer, rule_types=("surface_link",))

    def test_the_rule_reads_the_test_of_its_type(self) -> None:
        self.assertEqual(arms.LINK_OF["part_of_link"]["rule_test"], "box_test")
        row = part_link(60, "pen", "desk", box=False, volume=3.0)
        self.assertEqual(arms.decide("rule", [{**row, "scores": {**row["scores"], "top_test": True}}])["link"], {})


class Decisions(unittest.TestCase):
    def setUp(self) -> None:
        self.store = store_with(("mug", "table"))
        (self.edge,) = self.store.open_edges("on")
        self.rows = [unlink(60, self.edge),
                     link(60, "mug", "desk", top=True, volume=0.5, replaces=self.edge["edge_id"]),
                     link(60, "mug", "shelf", top=True, volume=0.2, rank=2, replaces=self.edge["edge_id"]),
                     link(60, "pen", "desk", top=False, volume=0.5)]
        self.ids = [row["candidate_id"] for row in self.rows]

    def test_rule_relinks_to_the_smallest_qualifying_parent(self) -> None:
        chosen = run("rule", self.rows, self.store)
        self.assertEqual(chosen["program"], [
            {"atom": "UNLINK", "edge_id": self.edge["edge_id"], "reason": "relink"},
            {"atom": "LINK", "type": "on", "subtype": "support", "child": "mug", "parent": "shelf"}])
        self.assertEqual(chosen["skipped"], {self.ids[1]: "child_linked_in_this_program"})
        self.assertEqual((chosen["linked"], chosen["unlinked"]), ([self.ids[2]], [self.edge["edge_id"]]))

    def test_an_unlink_without_a_new_parent_keeps_its_own_reason(self) -> None:
        chosen = run("rule", [self.rows[0], self.rows[3]], self.store)
        self.assertEqual(chosen["program"], [{"atom": "UNLINK", "edge_id": self.edge["edge_id"], "reason": "seen_away"}])

    def test_link_only_cannot_replace_an_open_edge(self) -> None:
        scorer = lambda rows: {row["candidate_id"]: 0.9 for row in rows}  # noqa: E731
        chosen = run("LinkOnly", self.rows, self.store, scorer=scorer)
        self.assertEqual(chosen["program"], [{"atom": "LINK", "type": "on", "subtype": "support", "child": "pen", "parent": "desk"}])
        self.assertEqual(chosen["skipped"], {self.ids[1]: "replaced_edge_open", self.ids[2]: "replaced_edge_open"})

    def test_learned_accepts_at_one_half_and_orders_by_probability(self) -> None:
        probabilities = dict(zip(self.ids, (0.5, 0.6, 0.7, 0.49)))
        decision = arms.decide("learned", self.rows, scorer=lambda rows: probabilities)
        self.assertEqual((set(decision["link"]), set(decision["unlink"])), ({self.ids[1], self.ids[2]}, {self.edge["edge_id"]}))
        chosen = run("learned", self.rows, self.store, scorer=lambda rows: probabilities)
        self.assertEqual(chosen["linked"], [self.ids[2]])
        kept = run("learned", self.rows, self.store, scorer=lambda rows: {**probabilities, self.ids[0]: 0.2})
        self.assertEqual((kept["program"], set(kept["skipped"].values())), ([], {"replaced_edge_open"}))
        with self.assertRaisesRegex(arms.P2EdgeArmsError, "probability_missing"):
            arms.decide("learned", self.rows, scorer=lambda rows: {})

    def test_teacher_follows_the_labels(self) -> None:
        labels = {cid: {"positive": flag} for cid, flag in zip(self.ids, (True, True, False, True))}
        chosen = run("T-E", self.rows, self.store, labels=labels)
        self.assertEqual([atom["atom"] for atom in chosen["program"]], ["UNLINK", "LINK", "LINK"])
        self.assertEqual(chosen["linked"], [self.ids[1], self.ids[3]])
        with self.assertRaisesRegex(arms.P2EdgeArmsError, "teacher_arm_needs_labels"):
            arms.decide("T-E", self.rows)

    def test_observe_refuses_everything(self) -> None:
        self.assertEqual(run("observe", self.rows, self.store)["program"], [])

    def test_a_cycle_is_skipped_not_executed(self) -> None:
        rows = [link(60, "table", "mug", top=True, volume=0.1), link(60, "pen", "mug", top=True, volume=0.1)]
        chosen = run("rule", rows, self.store)
        self.assertEqual(chosen["linked"], [rows[1]["candidate_id"]])
        self.assertTrue(chosen["skipped"][rows[0]["candidate_id"]].startswith("refused:"))

    def test_arm_table(self) -> None:
        self.assertEqual(arms.needs("LinkOnly"), {"scorer": True, "labels": False, "persistence": False})
        self.assertEqual(arms.needs("persist"), {"scorer": False, "labels": False, "persistence": True})
        self.assertFalse(arms.ARMS["NoVersion"]["keep_history"])
        with self.assertRaisesRegex(arms.P2EdgeArmsError, "arm_unknown"):
            arms.needs("derived")
        protocol = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_04a_protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(protocol["arms"]["stored"], arms.ARMS)
        self.assertEqual((protocol["arms"]["accept_probability"], protocol["arms"]["persistence"]["close_below"]), (0.5, 0.0))


class Persistence(unittest.TestCase):
    PARAMETERS = {"initial_log_odds": 1.0, "decay_per_frame": 0.01, "confirmation_gain": 0.5, "contradiction_weight": 0.6}

    def setUp(self) -> None:
        self.store = store_with(("mug", "table"), ("pen", "desk"), tick=55)
        self.mug, self.pen = sorted(self.store.open_edges("on"), key=lambda e: e["child"])

    def test_decay_confirmation_and_contradiction(self) -> None:
        rows = [unlink(60, self.mug, away=2, without=1)]
        out = arms.persistence_step({}, [self.mug, self.pen], rows, {self.pen["edge_id"]: 2}, tick=60, previous_tick=50,
                                    parameters=self.PARAMETERS)
        self.assertEqual(out["close"], [self.mug["edge_id"]])           # 1.0 - 0.05 - 1.8 < 0
        self.assertAlmostEqual(out["state"][self.pen["edge_id"]], 1.0 - 0.05 + 1.0)
        later = arms.persistence_step(out["state"], [self.pen], [], {}, tick=70, previous_tick=60, parameters=self.PARAMETERS)
        self.assertAlmostEqual(later["state"][self.pen["edge_id"]], 1.95 - 0.10)

    def test_persist_closes_by_the_filter_and_links_by_the_rule(self) -> None:
        rows = [unlink(60, self.mug), link(60, "mug", "shelf", top=True, volume=0.2, replaces=self.mug["edge_id"])]
        kept = run("persist", rows, self.store, close=[])
        self.assertEqual((kept["program"], list(kept["skipped"].values())), ([], ["replaced_edge_open"]))
        closed = run("persist", rows, self.store, close=[self.mug["edge_id"]])
        self.assertEqual([atom.get("reason", atom["atom"]) for atom in closed["program"]], ["relink", "LINK"])
        alone = run("persist", [], self.store, close=[self.pen["edge_id"]])   # no unlink row: the filter's own closing
        self.assertEqual(alone["program"], [{"atom": "UNLINK", "edge_id": self.pen["edge_id"], "reason": "persistence"}])
        with self.assertRaisesRegex(arms.P2EdgeArmsError, "persistence_closings_only_for_persist"):
            arms.decide("rule", rows, close=[])

    def test_counter_and_fit(self) -> None:
        counter = arms.PersistenceCounter()
        counter.opened(self.mug["edge_id"], True)
        counter.opened(self.pen["edge_id"], False)
        edges = [self.mug, self.pen]
        counter.tick(edges, [], {self.mug["edge_id"]: 3}, {self.mug["edge_id"]: True, self.pen["edge_id"]: False},
                     tick=60, previous_tick=50)
        counter.tick(edges, [unlink(70, self.mug, away=4), unlink(70, self.pen, away=5)], {self.pen["edge_id"]: 1},
                     {self.mug["edge_id"]: False, self.pen["edge_id"]: False}, tick=70, previous_tick=60)
        counter.tick(edges, [unlink(80, self.mug, away=6)], {}, {self.mug["edge_id"]: False, self.pen["edge_id"]: False},
                     tick=80, previous_tick=70)
        self.assertEqual(counter.counts, {"opened": 2, "opened_true": 1, "true_frames": 15, "true_to_false": 1,
                                          "false_frames": 35, "confirm_true": 3, "confirm_false": 1, "contradict_true": 4,
                                          "contradict_false": 11})
        fit = arms.fit_persistence(counter.counts, split="train")
        self.assertEqual(set(fit["parameters"]), set(arms.PERSISTENCE_PARAMETERS))
        self.assertAlmostEqual(fit["parameters"]["initial_log_odds"], 0.0)
        self.assertAlmostEqual(fit["parameters"]["decay_per_frame"], -math.log(1 - 1 / 15))
        self.assertAlmostEqual(fit["parameters"]["confirmation_gain"], math.log((3 / 15) / (1 / 35)))
        self.assertAlmostEqual(fit["parameters"]["contradiction_weight"], math.log((11 / 35) / (4 / 15)))
        total = arms.add_persistence_counts({}, counter.counts)
        self.assertEqual(arms.add_persistence_counts(total, counter.counts)["true_frames"], 30)
        with self.assertRaisesRegex(arms.P2EdgeArmsError, "persistence_fit_split_not_train"):
            arms.fit_persistence(counter.counts, split="val")
        with self.assertRaises(ValueError):                              # no false edge-frames: refused, not clamped
            arms.fit_persistence({**counter.counts, "false_frames": 0, "confirm_false": 0, "contradict_false": 0}, split="train")


if __name__ == "__main__":
    unittest.main()
