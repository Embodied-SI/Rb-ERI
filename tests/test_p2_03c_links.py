"""P2-03c-2, design item 1 (``identity_revision.p2_03c_constraints``): the cannot-links and the ``veto`` filter on
the frozen deduplication's pair list.  CPU only.
"""
from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_03c_constraints as constraints  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402

#: Two records of one descriptor 0.05 m apart pass this rule (cosine 1, box IoU 0.6).
DEDUP = {"period_ticks": 4, "descriptor_cosine_min": 0.9, "centroid_distance_max_m": 0.5, "aabb_iou_min": 0.1}


def frag(fid: str, x: float, descriptor: list[float]) -> dict:
    return {"fragment_id": fid, "descriptor": descriptor, "centroid_m": [x, 0.0, 0.0],
            "aabb_min_m": [x - 0.1, -0.1, -0.1], "aabb_max_m": [x + 0.1, 0.1, 0.1], "pixel_count": 400, "supported_by": None}


def three_records() -> list[dict]:
    """a and b: one descriptor, 0.05 m apart (they pass the rule); c: another descriptor (it reaches no pair)."""

    program = {"frame_digest": hashlib.sha256(b"f1").hexdigest(), "operations": [
        {"atom": "BIRTH", "fragment": frag("fragment:0001", 0.0, [1.0, 0.0, 0.0])},
        {"atom": "BIRTH", "fragment": frag("fragment:0002", 0.05, [1.0, 0.0, 0.0])},
        {"atom": "BIRTH", "fragment": frag("fragment:0003", 0.0, [0.0, 1.0, 0.0])}]}
    memory = lm.apply_program(lm.empty_memory(episode_id="ep-0001"), program, method_id="p2.test.v1",
                              dormancy_missed_opportunity_limit=50, dedup=None)
    return sorted(memory["entities"], key=lambda e: str(e["entity_id"]))


class LinkStore(unittest.TestCase):
    def test_a_split_links_its_successors_and_they_inherit(self) -> None:
        links = constraints.Links()
        links.split("r", ["s1", "s2"])
        self.assertTrue(links.linked("s2", "s1"))
        links.split("s1", ["t1", "t2", "t3"])                       # s1 was linked to s2: each successor inherits it
        self.assertEqual(links.partners("s2"), ["t1", "t2", "t3"])
        self.assertEqual(links.partners("t1"), ["s2", "t2", "t3"])
        self.assertEqual(dict(links.counts), {"written": 4, "inherited": 3})
        links.require_live(["s2", "t1", "t2", "t3"])
        with self.assertRaises(constraints.P2ConstraintsError):
            links.require_live(["s2", "t1", "t2"])

    def test_a_fold_passes_links_and_a_merge_of_linked_records_removes_the_link(self) -> None:
        links = constraints.Links()
        links.apply_edits([{"kind": "split", "closed": "r", "successors": {"s1": ["k1"], "s2": ["k2"]}}])
        links.apply_log_record({"post_maintenance": {"dedup": [{"canonical_entity_id": "b", "folded_entity_id": "s2"}]}})
        self.assertEqual(links.pairs, {frozenset(("s1", "b"))})      # s2's link went to the survivor
        links.apply_edits([{"kind": "merge", "canonical": "b", "sources": ["s1"]}])
        self.assertEqual(links.pairs, set())
        self.assertEqual(links.counts["removed_by_merge"], 1)

    def test_a_chain_of_folds_in_one_tick_removes_the_link_and_is_counted(self) -> None:
        links = constraints.Links()
        links.split("r", ["a", "b"])
        links.apply_log_record({"post_maintenance": {"dedup": [{"canonical_entity_id": "c", "folded_entity_id": "a"},
                                                               {"canonical_entity_id": "c", "folded_entity_id": "b"}]}})
        self.assertEqual((links.pairs, links.counts["removed_by_dedup"]), (set(), 1))


class Filter(unittest.TestCase):
    def setUp(self) -> None:
        self.slot = constraints.install_dedup_veto(lm)
        self.slot["links"] = None
        self.slot["counts"].clear()
        self.addCleanup(self.slot.update, {"links": None})
        self.entities = three_records()
        self.policy = lm.validate_dedup_policy(DEDUP)
        self.ids = [str(e["entity_id"]) for e in self.entities]
        (self.pair,) = lm._dedup_pair_candidates(self.entities, self.policy)
        self.assertEqual({len(self.entities[i]["evidence"]) for i in self.pair}, {1})

    def test_installing_twice_gives_the_same_slot(self) -> None:
        self.assertIs(constraints.install_dedup_veto(lm), self.slot)

    def test_without_a_link_the_frozen_list_is_returned(self) -> None:
        self.slot["links"] = constraints.Links()
        self.assertEqual(lm._dedup_pair_candidates(self.entities, self.policy), [self.pair])
        self.assertEqual(dict(self.slot["counts"]), {})

    def test_a_linked_pair_is_dropped_and_counted(self) -> None:
        links = constraints.Links()
        links.pairs.add(frozenset(self.ids[i] for i in self.pair))
        self.slot["links"] = links
        self.assertEqual(lm._dedup_pair_candidates(self.entities, self.policy), [])
        self.assertEqual(dict(self.slot["counts"]), {"vetoed_candidates": 1, "vetoed_passing": 1})

    def test_a_link_of_other_records_changes_nothing(self) -> None:
        links = constraints.Links()
        other = next(i for i in range(3) if i not in self.pair)
        links.pairs.add(frozenset((self.ids[self.pair[0]], self.ids[other])))
        self.slot["links"] = links
        self.assertEqual(lm._dedup_pair_candidates(self.entities, self.policy), [self.pair])

    def test_the_deduplication_keeps_a_linked_pair_apart(self) -> None:
        program = {"frame_digest": hashlib.sha256(b"f1").hexdigest(), "operations": [
            {"atom": "BIRTH", "fragment": frag("fragment:0001", 0.0, [1.0, 0.0, 0.0])},
            {"atom": "BIRTH", "fragment": frag("fragment:0002", 0.05, [1.0, 0.0, 0.0])}]}
        policy = {**DEDUP, "period_ticks": 1}
        folded = lm.apply_program(lm.empty_memory(episode_id="ep-0001"), program, method_id="p2.test.v1",
                                  dormancy_missed_opportunity_limit=50, dedup=policy)
        self.assertEqual(len(folded["transaction_log"][-1]["post_maintenance"]["dedup"]), 1)
        links = constraints.Links()
        links.pairs.add(frozenset(self.ids[i] for i in self.pair))
        self.slot["links"] = links
        kept = lm.apply_program(lm.empty_memory(episode_id="ep-0001"), program, method_id="p2.test.v1",
                                dormancy_missed_opportunity_limit=50, dedup=policy)
        self.assertEqual(kept["transaction_log"][-1]["post_maintenance"]["dedup"], [])


if __name__ == "__main__":
    unittest.main()
