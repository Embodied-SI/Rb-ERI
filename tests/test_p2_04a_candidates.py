"""P2-04-1 ``on`` candidates: LINK and UNLINK rows, their features and the seal, on hand-made frames.  No file is read."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_04_edges as edges  # noqa: E402
from identity_revision import p2_04a_candidates as cand  # noqa: E402
from identity_revision.p2_04a_store import EdgeStore  # noqa: E402

RULE = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_04_protocol.json").read_text(encoding="utf-8"))["derived"]
SHAPE = (16, 16)
#: name -> (mask rows and columns, box min, box max, descriptor)
PARTS = {
    "mug": ((2, 5, 4, 7), [0.40, 0.80, 0.40], [0.50, 0.92, 0.50], [1.0, 0.0]),
    "table": ((5, 8, 1, 11), [0.00, 0.30, 0.00], [1.20, 0.78, 0.80], [0.0, 1.0]),
    "pen": ((4, 5, 8, 10), [0.70, 0.79, 0.30], [0.80, 0.80, 0.35], [1.0, 1.0]),
}
FAR_MUG = ((12, 15, 12, 15), [3.00, 0.50, 3.00], [3.10, 0.62, 3.10], [1.0, 0.0])


def mask(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    out = np.zeros(SHAPE, dtype=bool)
    out[r0:r1, c0:c1] = True
    return out


class Scene:
    """Frames of named fragments, each bound to the record ``entity:<name>``; the memory is rebuilt on demand."""

    def __init__(self) -> None:
        self.evidence = cand.evidence_for(RULE["vertical_axis"])
        self.items: dict[str, list[dict]] = {}
        self.boxes: dict[str, tuple[list[float], list[float], list[float]]] = {}
        self.tick = 0
        self.states: dict[str, str] = {}
        self.missed: dict[str, int] = {}

    def frame(self, tick: int, parts: dict[str, tuple] | None = None, *, noop: tuple[str, ...] = ()) -> None:
        parts = PARTS if parts is None else parts
        ids = [f"fragment:{name}" for name in parts]
        fragments = {f"fragment:{name}": {"aabb_min_m": lower, "aabb_max_m": upper, "descriptor": descriptor,
                                          "pixel_count": int(mask(*where).sum())}
                     for name, (where, lower, upper, descriptor) in parts.items()}
        self.evidence.add_frame(tick=tick, frame_digest=f"d{tick}", fragment_ids=ids, fragments=fragments,
                                masks=np.stack([mask(*where) for where, _, _, _ in parts.values()]), surface_points={})
        self.evidence.add_log_record({"tick": tick, "operations": [{"atom": "NOOP", "entity_id": f"entity:{n}"} for n in noop]})
        for name, (_, lower, upper, descriptor) in parts.items():
            self.items.setdefault(name, []).append({"frame_digest": f"d{tick}", "fragment_id": f"fragment:{name}", "tick": tick})
            self.boxes.setdefault(name, (lower, upper, descriptor))  # a record keeps the box of its first view here
        for name in noop:
            self.missed[name] = self.missed.get(name, 0) + 1
        self.tick = tick

    def memory(self) -> dict:
        entities = []
        for name, items in sorted(self.items.items()):
            lower, upper, descriptor = self.boxes[name]
            entities.append({"entity_id": f"entity:{name}", "state": self.states.get(name, "active"), "evidence": list(items),
                             "versions": [{"opened_at": items[0]["tick"]}], "last_seen_tick": items[-1]["tick"],
                             "missed_opportunity_count": self.missed.get(name, 0), "aabb_min_m": lower, "aabb_max_m": upper,
                             "centroid_m": [(a + b) / 2.0 for a, b in zip(lower, upper)], "descriptor_mean": descriptor})
        return {"tick": self.tick, "entities": entities}

    def rows(self, store: EdgeStore | None = None, *, since: int = 0, types: tuple[str, ...] = cand.TYPES) -> list[dict]:
        memory = self.memory()
        table = self.evidence.table(cand.memory_owner(memory), since=since)
        return cand.generate(memory, store or EdgeStore(), table, self.evidence, rule=RULE, types=types)


def linked(child: str, parent: str, tick: int, states: dict[str, str]) -> EdgeStore:
    store = EdgeStore()
    receipt = store.execute([{"atom": "LINK", "type": "on", "child": child, "parent": parent}], tick=tick,
                            transaction=f"transaction:{tick}", nodes=states)
    assert receipt["committed"], receipt
    return store


NODES = {f"entity:{name}": "active" for name in ("mug", "table", "pen")}


class Link(unittest.TestCase):
    def setUp(self) -> None:
        self.scene = Scene()
        for tick in (8, 9, 10):
            self.scene.frame(tick)

    def test_rows_of_a_contact_pair(self) -> None:
        rows = {row["candidate_id"]: row for row in self.scene.rows()}
        # the table's bottom is 0.5 m below the mug's: (table, mug) is no ``on`` observation
        self.assertEqual(sorted(rows), ["10|on_link|entity:mug|entity:table", "10|on_link|entity:pen|entity:table"])
        up = rows["10|on_link|entity:mug|entity:table"]
        self.assertEqual((up["type"], up["edge_type"], up["child"], up["parent"], up["reasons"]),
                         ("on_link", "on", "entity:mug", "entity:table", []))
        self.assertEqual(tuple(up["features"]), cand.ON_LINK_FEATURES)
        self.assertEqual(up["scores"], {"rank": 1, "gap_abs_min_m": 0.02, "top_test": True, "parent_volume_m3": 0.4608})
        features = up["features"]
        self.assertEqual((features["frames_on"], features["frames_on_since"], features["frames_covisible"]), (3.0, 3.0, 3.0))
        self.assertEqual((features["contact_share"], features["ticks_since_last_contact"], features["rank"]), (1.0, 0.0, 1.0))
        self.assertEqual((features["replaces_open_edge"], "replaces" in up), (0.0, False))
        self.assertEqual((features["record_gap_m"], features["record_footprint"], features["child_age_ticks"]), (0.02, 1.0, 2.0))
        self.assertEqual(features["record_top_test"], 1.0)

    def test_no_row_without_an_observation_since_the_last_tick(self) -> None:
        self.scene.frame(15, {"table": PARTS["table"]})
        self.assertEqual(self.scene.rows(since=10), [])
        self.assertEqual(len(self.scene.rows(since=9)), 2)

    def test_an_open_edge_removes_its_childs_rows_and_cycles(self) -> None:
        store = linked("entity:mug", "entity:table", 10, NODES)
        ids = [row["candidate_id"] for row in self.scene.rows(store, types=("on_link",))]
        self.assertEqual(ids, ["10|on_link|entity:pen|entity:table"])
        store = linked("entity:table", "entity:pen", 10, NODES)   # pen -> table would now close a cycle
        ids = [row["candidate_id"] for row in self.scene.rows(store, types=("on_link",))]
        self.assertEqual(ids, ["10|on_link|entity:mug|entity:table"])

    def test_a_retracted_record_gets_no_row(self) -> None:
        self.scene.states["table"] = "retracted"
        self.assertEqual(self.scene.rows(), [])

    def test_at_most_three_parents_by_the_smallest_gap(self) -> None:
        scene = Scene()
        parts = {"mug": ((6, 9, 6, 9), [0.40, 0.80, 0.40], [0.50, 0.92, 0.50], [1.0, 0.0])}
        for n, (where, top) in enumerate([((3, 6, 5, 10), 0.70), ((9, 12, 5, 10), 0.79), ((5, 10, 3, 6), 0.75), ((5, 10, 9, 12), 0.60)]):
            parts[f"slab{n}"] = (where, [0.30, 0.50, 0.30], [0.60, top, 0.60], [0.0, 1.0])
        scene.frame(10, parts)
        rows = [row for row in scene.rows(types=("on_link",)) if row["child"] == "entity:mug"]
        self.assertEqual([(row["parent"], row["scores"]["rank"]) for row in sorted(rows, key=lambda r: r["scores"]["rank"])],
                         [("entity:slab1", 1), ("entity:slab2", 2), ("entity:slab0", 3)])
        self.assertEqual({row["features"]["competitors"] for row in rows}, {4.0})

    def test_the_top_test_is_the_approved_derived_variant(self) -> None:
        memory = self.scene.memory()
        entities = {e["entity_id"]: e for e in memory["entities"]}
        derived = set(edges.derived_edges(memory["entities"], RULE)["on"]["top"])
        passing = {(c, p) for c in entities for p in entities if c != p
                   and cand.record_geometry(entities[c], entities[p], RULE)["record_top_test"] == 1.0}
        self.assertEqual(derived, {("entity:mug", "entity:table"), ("entity:pen", "entity:table")})
        self.assertEqual(passing, derived)  # one qualifying parent per child here, so the two sets coincide


class Unlink(unittest.TestCase):
    def setUp(self) -> None:
        self.scene = Scene()
        for tick in (8, 9, 10):
            self.scene.frame(tick)
        self.store = linked("entity:mug", "entity:table", 10, NODES)

    def test_no_row_while_the_child_stays(self) -> None:
        self.scene.frame(15)
        self.assertEqual(self.scene.rows(self.store, since=10, types=("on_unlink",)), [])

    def test_seen_away(self) -> None:
        self.scene.frame(15, {"mug": FAR_MUG})
        (row,) = self.scene.rows(self.store, since=10, types=("on_unlink",))
        (edge,) = self.store.open_edges("on")
        self.assertEqual((row["candidate_id"], row["edge_id"], row["reasons"]),
                         (f"15|on_unlink|{edge['edge_id']}", edge["edge_id"], ["seen_away"]))
        self.assertEqual(tuple(row["features"]), cand.ON_UNLINK_FEATURES)
        features = row["features"]
        self.assertEqual((features["flag_seen_away"], features["flag_parent_without_child"], features["frames_away"]), (1.0, 0.0, 1.0))
        self.assertAlmostEqual(features["away_gap_max_m"], 2.2)
        self.assertEqual((features["edge_age_ticks"], features["frames_parent_seen"], features["has_contact_rows"]), (5.0, 0.0, 1.0))
        self.assertEqual(features["ticks_since_last_contact"], 5.0)

    def test_a_questioned_edge_lets_its_child_be_offered_another_parent(self) -> None:
        desk = ((11, 14, 9, 16), [2.80, 0.10, 2.80], [3.60, 0.49, 3.60], [0.0, 1.0])
        self.scene.frame(15, {"mug": FAR_MUG, "desk": desk})
        rows = self.scene.rows(self.store, since=10)
        (edge,) = self.store.open_edges("on")
        self.assertEqual([row["candidate_id"] for row in rows],
                         [f"15|on_unlink|{edge['edge_id']}", "15|on_link|entity:mug|entity:desk"])
        self.assertEqual((rows[1]["replaces"], rows[1]["features"]["replaces_open_edge"]), (edge["edge_id"], 1.0))
        self.assertEqual(self.store.open_edges("on"), [edge])                      # the trial copy left the store alone
        # without an unlink row the open edge keeps every candidate of its child away
        self.assertEqual(self.scene.rows(self.store, since=10, types=("on_link",)), [])

    def test_parent_seen_without_the_child(self) -> None:
        self.scene.frame(15, {"table": PARTS["table"]}, noop=("mug",))
        (row,) = self.scene.rows(self.store, since=10, types=("on_unlink",))
        self.assertEqual((row["reasons"], row["scores"]), (["parent_without_child"], {"frames_away": 0, "frames_parent_without_child": 1}))
        # the child's place in view while the parent is not: no evidence about the edge
        scene = Scene()
        for tick in (8, 9, 10):
            scene.frame(tick)
        scene.frame(15, {"pen": PARTS["pen"]}, noop=("mug",))
        self.assertEqual(scene.rows(self.store, since=10, types=("on_unlink",)), [])

    def test_confirmations_list_the_ticks_an_open_edge_was_observed(self) -> None:
        self.scene.frame(12)
        self.scene.frame(14, {"table": PARTS["table"]})
        memory = self.scene.memory()
        table = self.scene.evidence.table(cand.memory_owner(memory), since=10)
        found = cand.confirmations(self.store, table)
        self.assertEqual(found, {12: [("on", "entity:mug", "entity:table")]})
        for tick, observed in found.items():
            self.store.confirm(tick, observed)
        self.assertEqual(self.store.open_edges("on")[0]["observed"], [12])


class Contract(unittest.TestCase):
    def test_protocol_block_and_seal(self) -> None:
        protocol = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_04a_protocol.json").read_text(encoding="utf-8"))
        cand.validate_protocol(protocol)
        broken = {"candidates": {**protocol["candidates"], "parents_per_child": 5}}
        with self.assertRaisesRegex(cand.P2EdgeCandidatesError, "protocol_differs:parents_per_child"):
            cand.validate_protocol(broken)
        scene = Scene()
        scene.frame(10)
        rows = scene.rows()
        first = cand.seal_rows(None, 10, rows)
        second = cand.seal_rows(first["seal"], 20, [])
        cand.verify_chain([{**first, "candidates": rows}, {**second, "candidates": []}])
        self.assertEqual(json.loads(json.dumps(rows)), rows)
        for name in (*cand.ON_LINK_FEATURES, *cand.ON_UNLINK_FEATURES):
            self.assertIn(cand.encoding_of(name), ("identity", "standardize", "log1p_standardize"))

    def test_a_shared_evidence_key_is_refused(self) -> None:
        item = {"frame_digest": "d1", "fragment_id": "fragment:x", "tick": 1}
        memory = {"entities": [{"entity_id": "a", "evidence": [item]}, {"entity_id": "b", "evidence": [item]}]}
        with self.assertRaisesRegex(cand.P2EdgeCandidatesError, "evidence_key_shared"):
            cand.memory_owner(memory)
        self.assertEqual(cand.memory_owner(memory, closed={"a"}), {"d1|fragment:x": "b"})   # a split-closed record

    def test_a_split_closed_record_is_no_end_of_a_candidate(self) -> None:
        scene = Scene()
        scene.frame(10)
        memory = scene.memory()
        table = scene.evidence.table(cand.memory_owner(memory), since=0)
        rows = cand.generate(memory, EdgeStore(), table, scene.evidence, rule=RULE, closed={"entity:table"})
        self.assertEqual(rows, [])


if __name__ == "__main__":
    unittest.main()
