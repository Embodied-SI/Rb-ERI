"""P2-03c fold entries (``p2_03c_constraints.FoldLines``) and candidate rows (``p2_03c_candidates``).

Every case is small enough to state the expected entries and partitions by hand.  CPU only.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import test_p2_03b_arms as base  # noqa: E402  (digest, frag)
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_03c_candidates as rows_c  # noqa: E402
from identity_revision.p2_03c_constraints import FoldLines, P2ConstraintsError  # noqa: E402

X, Y = base.X, base.Y


def key(seed: str, fid: str) -> str:
    return f"{base.digest(seed)}|{fid}"


def log_record(tick: int, seed: str, ops: list[tuple[str, str, str]], folds: list[tuple[str, str]] = ()) -> dict:
    """One transaction-log record: ops are (atom, fragment ID, entity ID), folds are (canonical, folded)."""

    return {"tick": tick, "frame_digest": base.digest(seed),
            "operations": [{"atom": atom, "fragment_id": fid, "entity_id": entity} for atom, fid, entity in ops],
            "post_maintenance": {"dedup": [{"canonical_entity_id": c, "folded_entity_id": f} for c, f in folds]}}


def three_records_folded() -> FoldLines:
    """The module example: a binds a1, a2; b binds b1; c binds c1; tick 4 folds c into b, then b into a."""

    folds = FoldLines()
    folds.apply_log_record(log_record(1, "f1", [("BIRTH", "a1", "a"), ("BIRTH", "b1", "b"), ("BIRTH", "c1", "c")]))
    folds.apply_log_record(log_record(2, "f2", [("BIND", "a2", "a")]))
    folds.apply_log_record(log_record(3, "f3", [("RETRACT", "", "c")]))  # not a fragment atom: ignored
    folds.apply_log_record(log_record(4, "f4", [], folds=[("b", "c"), ("a", "b")]))
    return folds


A1, B1, C1, A2 = key("f1", "a1"), key("f1", "b1"), key("f1", "c1"), key("f2", "a2")


class Folds(unittest.TestCase):
    def test_entries_nest_and_groups_take_the_smallest_entry(self) -> None:
        folds = three_records_folded()
        self.assertEqual(set(folds.keys), {"a"})
        self.assertEqual(folds.keys["a"], {A1, A2, B1, C1})
        self.assertEqual(folds.entries["a"], [frozenset({C1}), frozenset({B1, C1})])   # oldest fold first
        self.assertEqual(folds.groups("a"), [frozenset({A1, A2}), frozenset({C1}), frozenset({B1})])
        self.assertEqual({folds.owner[k] for k in (A1, A2, B1, C1)}, {"a"})
        self.assertEqual(folds.folds, 2)

    def test_a_split_cuts_the_entries_and_drops_whole_ones(self) -> None:
        folds = three_records_folded()
        folds.apply_edits(4, [{"kind": "split", "closed": "a", "successors": {"s1": [A1, A2, B1], "s2": [C1]}}])
        self.assertEqual(set(folds.keys), {"s1", "s2"})                 # archived: the closed record is gone
        self.assertEqual(folds.entries, {"s1": [frozenset({B1})]})      # {B1, C1} cut to {B1}; {C1} covers s2 whole
        self.assertEqual(folds.owner[C1], "s2")
        self.assertEqual(folds.groups("s2"), [frozenset({C1})])

    def test_an_executed_merge_writes_an_entry(self) -> None:
        folds = three_records_folded()
        folds.apply_edits(4, [{"kind": "split", "closed": "a", "successors": {"s1": [A1, A2, B1], "s2": [C1]}},
                              {"kind": "merge", "canonical": "s1", "sources": ["s2"]}])
        self.assertEqual(folds.entries["s1"], [frozenset({B1}), frozenset({C1})])

    def test_an_entry_and_its_complement_are_one_line(self) -> None:
        folds = FoldLines()
        folds.apply_log_record(log_record(1, "f1", [("BIRTH", "a1", "a"), ("BIRTH", "b1", "b")], folds=[("a", "b")]))
        folds.entries["a"].append(frozenset({A1}))                      # the complement of {B1} in {A1, B1}
        self.assertEqual(folds.lines("a"), [frozenset({B1})])

    def test_refusals(self) -> None:
        folds = three_records_folded()
        for bad in ([{"kind": "split", "closed": "a", "successors": {"s1": [A1], "s2": [C1]}}],      # not a partition
                    [{"kind": "split", "closed": "zz", "successors": {"s1": [A1]}}],
                    [{"kind": "merge", "canonical": "a", "sources": ["zz"]}]):
            with self.assertRaises(P2ConstraintsError):
                three_records_folded().apply_edits(4, bad)
        with self.assertRaises(P2ConstraintsError):
            folds.apply_edits(3, [])                                      # edits of a past tick
        with self.assertRaises(P2ConstraintsError):
            folds.apply_log_record(log_record(5, "f5", [("BIND", "x", "b")]))   # b was folded: not a live record


def entity(entity_id: str, views: list[tuple[int, str, str]], descriptor: list[float] = X) -> dict:
    """A memory entity with the fields the row functions read; views are (tick, frame seed, fragment ID)."""

    return {"entity_id": entity_id, "descriptor_mean": descriptor, "state": "active",
            "versions": [{"opened_at": views[0][0], "opened_by": "birth"}],
            "evidence": [{"tick": tick, "frame_digest": base.digest(seed), "fragment_id": fid} for tick, seed, fid in views]}


class FoldLineRows(unittest.TestCase):
    def test_one_row_per_entry_and_the_k_way_row(self) -> None:
        folds = three_records_folded()
        entities = {"a": entity("a", [(1, "f1", "a1"), (1, "f1", "b1"), (1, "f1", "c1"), (2, "f2", "a2")])}
        rows = rows_c.fold_line_rows(4, entities, folds)
        self.assertEqual([row["candidate_id"] for row in rows], ["4|split|a|s4|0", "4|split|a|s4|1", "4|split|a|s4k"])
        self.assertEqual(rows[0]["parts"], [[C1], [A1, B1, A2]])        # view order: (tick, fragment ID)
        self.assertEqual(rows[1]["parts"], [[B1, C1], [A1, A2]])
        self.assertEqual(rows[2]["parts"], [[A1, A2], [C1], [B1]])
        self.assertEqual([row["family"] for row in rows], ["F", "F", "F_kway"])
        self.assertTrue(all(row["symptoms"] == ["s4"] and row["type"] == "split" for row in rows))

    def test_a_record_without_an_entry_has_no_row(self) -> None:
        folds = FoldLines()
        folds.apply_log_record(log_record(1, "f1", [("BIRTH", "a1", "a")]))
        self.assertEqual(rows_c.fold_line_rows(1, {"a": entity("a", [(1, "f1", "a1")])}, folds), [])


class PositionRows(unittest.TestCase):
    """Record r: mug at x = 0.0, 0.1, 0.0 and bowl at x = 2.2, 2.1, interleaved in time, one descriptor."""

    def setUp(self) -> None:
        xs = [0.0, 2.2, 0.1, 2.1, 0.0]
        views = [(n + 1, f"f{n + 1}", f"fragment:{n + 1:04d}") for n in range(5)]
        self.fragments = {key(seed, fid): {"tick": tick, "fragment": base.frag(fid, X, x)}
                          for (tick, seed, fid), x in zip(views, xs)}
        self.record = cands.Record(entity("r", views), self.fragments, cands.CpTable())
        self.keys = self.record.keys

    def test_position_two_means_separates_what_the_time_cut_cannot(self) -> None:
        registered = cands.split_partitions(self.record, self.fragments, {}, s1_mode="off")
        self.assertEqual(registered, {"s2": [[0], [1, 2, 3, 4]]})       # the largest jump is the first step
        taken = {rows_c.partition_of([[self.keys[n] for n in part] for part in registered["s2"]])}
        (row,) = rows_c.position_rows(5, self.record, self.fragments, {}, s1_mode="off", taken=taken)
        self.assertEqual(row["candidate_id"], "5|split|r|g:s2")
        self.assertEqual((row["family"], row["symptoms"]), ("G", ["s2"]))
        self.assertEqual(row["parts"], [[self.keys[0], self.keys[2], self.keys[4]], [self.keys[1], self.keys[3]]])
        # a partition already proposed for the record adds no row
        self.assertEqual(rows_c.position_rows(5, self.record, self.fragments, {}, s1_mode="off",
                                              taken=taken | {rows_c.partition_of(row["parts"])}), [])

    def test_no_symptom_no_row(self) -> None:
        near = {k: {"tick": v["tick"], "fragment": {**v["fragment"], "centroid_m": [0.0, 0.0, 0.0]}}
                for k, v in self.fragments.items()}
        self.assertEqual(rows_c.position_rows(5, self.record, near, {}, s1_mode="off", taken=set()), [])


class SeededPartitions(unittest.TestCase):
    def test_s1_seeds_are_the_registered_ones(self) -> None:
        # one frame holds two fragments of the record (a same-frame pair); with points = descriptors the seeded
        # 2-means must be the registered s1 partition
        views = [(1, "f1", "fragment:0001"), (1, "f1", "fragment:0002"), (2, "f2", "fragment:0003"), (3, "f3", "fragment:0004")]
        descriptors = [X, Y, [0.9, 0.1, 0.0], [0.1, 0.9, 0.0]]
        fragments = {key(seed, fid): {"tick": tick, "fragment": base.frag(fid, d, 0.0)}
                     for (tick, seed, fid), d in zip(views, descriptors)}
        record = cands.Record(entity("r", views), fragments, cands.CpTable())
        registered = cands.split_partitions(record, fragments, {}, s1_mode="all_pairs")
        seeded = rows_c.seeded_partitions(record, fragments, {}, s1_mode="all_pairs", points=record.fp)
        self.assertEqual(seeded["s1"], registered["s1"])
        self.assertEqual(seeded["s1"], [[0, 2], [1, 3]])
        self.assertEqual(rows_c.seeded_partitions(record, fragments, {}, s1_mode="off", points=record.fp), {})


class CovisibleRows(unittest.TestCase):
    def test_pairs_of_two_records_with_meeting_masks(self) -> None:
        d1, d2 = base.digest("f1"), base.digest("f2")
        entities = {"a": entity("a", [(1, "f1", "m0"), (2, "f2", "m2")], X),
                    "b": entity("b", [(1, "f1", "m1"), (2, "f2", "m3")], Y),
                    "c": entity("c", [(2, "f2", "m4")], X)}
        owner = {f"{d1}|m0": "a", f"{d1}|m1": "b", f"{d2}|m2": "a", f"{d2}|m3": "b", f"{d2}|m4": "c"}
        window = [(d1, ["m0", "m1"], {(d1, "m0", "m1"): "touching"}),
                  (d2, ["m2", "m3", "m4", "m9"],              # m9: a fragment no record took; m3 and m4 are apart
                   {(d2, "m2", "m3"): "nested", (d2, "m2", "m4"): "overlapping", (d2, "m3", "m9"): "touching"})]
        rows = rows_c.covisible_rows(10, window, owner, entities)
        self.assertEqual([row["candidate_id"] for row in rows], ["10|merge|a|b|cf", "10|merge|a|c|cf"])
        self.assertEqual(rows[0]["relations"], {"nested": 1, "touching": 1})
        self.assertEqual(rows[0]["strongest"], "nested")
        self.assertEqual(rows[0]["scores"], {"f_cosine": 0.0})          # reported, not a condition
        self.assertEqual((rows[1]["records"], rows[1]["strongest"], rows[1]["scores"]["f_cosine"]),
                         (["a", "c"], "overlapping", 1.0))               # a is the older record
        self.assertTrue(all(row["type"] == "merge" and row["family"] == "CF" for row in rows))
        # the exhaustive rule adds the pair whose masks never meet (b and c in frame 2) and changes no CF row
        more = rows_c.covisible_rows(10, window, owner, entities, exhaustive=True)
        self.assertEqual([row for row in more if row["family"] == "CF"], rows)
        (extra,) = [row for row in more if row["family"] == "CF_x"]
        self.assertEqual((extra["candidate_id"], extra["records"], extra["relations"], extra["strongest"]),
                         ("10|merge|b|c|cfx", ["b", "c"], {"apart": 1}, "apart"))

    def test_two_fragments_of_one_record_are_no_pair(self) -> None:
        d1 = base.digest("f1")
        entities = {"a": entity("a", [(1, "f1", "m0"), (1, "f1", "m1")])}
        window = [(d1, ["m0", "m1"], {(d1, "m0", "m1"): "nested"})]
        owner = {f"{d1}|m0": "a", f"{d1}|m1": "a"}
        self.assertEqual(rows_c.covisible_rows(10, window, owner, entities, exhaustive=True), [])


class Protocol(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(rows_c.protocol_constants()["cf_relations"], ["nested", "overlapping", "touching"])
        self.assertNotIn("apart", rows_c.CF_RELATIONS)


if __name__ == "__main__":
    unittest.main()
