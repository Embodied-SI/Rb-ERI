"""P2-04-0 fold and compose oracles (P2-04-P Section 7 item 3) on memories written by the frozen executor.

The exemption is tested through ``lean_memory.apply_program`` itself: with the filter installed the frozen
deduplication leaves a piece pair apart, without it the pair is folded.  CPU only, no file is read.
"""
from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_02_errors as errors  # noqa: E402
from identity_revision import p2_04_compose as compose  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402

TV, MUG = "Television|2|1", "Mug|surface|2|4"
#: Loose enough to fold two pieces of one object that sit 0.05 m apart.
DEDUP = {"period_ticks": 1, "descriptor_cosine_min": 0.6, "centroid_distance_max_m": 0.5, "aabb_iou_min": 0.05}
FIELDS = ("descriptor_mean", "descriptor_count", "best_view_descriptor", "best_view_pixel_count", "centroid_m",
          "aabb_min_m", "aabb_max_m", "observation_count", "last_seen_tick", "evidence", "canonical_of", "state")


def digest(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def frag(fid: str, x: float, descriptor: list[float] | None = None) -> dict:
    return {"fragment_id": fid, "descriptor": descriptor or [1.0, 0.0, 0.0], "centroid_m": [x, 0.0, 0.0],
            "aabb_min_m": [x - 0.1, -0.1, -0.1], "aabb_max_m": [x + 0.1, 0.1, 0.1], "pixel_count": 400,
            "supported_by": None}


class Run:
    """The frozen executor with the labels a teacher would have written."""

    def __init__(self, *, dedup: dict | None = None) -> None:
        self.dedup = dedup
        self.memory = lm.empty_memory(episode_id="ep-0001")
        self.labels: dict[str, str | None] = {}
        self.pending: dict[str, str | None] = {}

    def commit(self, seed: str, ops: list[tuple], *, label_first: bool = True) -> list[str]:
        """``ops``: (atom, fragment, label[, entity id]).  With ``label_first`` False the frame's labels are written
        after the commit, as the teacher does; ``self.pending`` holds them meanwhile (the job's ``ahead``)."""

        program = []
        self.pending = {}
        for atom, fragment, label, *target in ops:
            self.pending[errors.evidence_key(digest(seed), fragment["fragment_id"])] = label
            program.append({"atom": atom, "fragment": fragment, **({"entity_id": target[0]} if target else {})})
        if label_first:
            self.labels.update(self.pending)
        self.memory = lm.apply_program(self.memory, {"frame_digest": digest(seed), "operations": program},
                                       method_id="p2.test.v1", dormancy_missed_opportunity_limit=5, dedup=self.dedup)
        self.labels.update(self.pending)
        return [o["entity_id"] for o in self.memory["transaction_log"][-1]["operations"] if o["atom"] == "BIRTH"]

    def ledger(self) -> errors.IdentityLedger:
        ledger = errors.IdentityLedger(self.labels)
        for item in self.memory["transaction_log"]:
            births = [o for o in item["operations"] if o["atom"] == "BIRTH"]
            ledger.apply_log_record(item, recall={str(o["fragment_id"]): [] for o in births})
        return ledger

    def entity(self, entity_id: str) -> dict:
        return next(e for e in self.memory["entities"] if e["entity_id"] == entity_id)


def pieces_run(*, dedup: dict | None = None) -> tuple[Run, dict[str, str]]:
    """f1 BIRTH a (TV); f2 BIND a and BIRTH b from two TV masks of one frame; f3 BIRTH c (TV, alone, 3 m away);
    f4 BIRTH m (mug)."""

    run = Run(dedup=dedup)
    (a,) = run.commit("f1", [("BIRTH", frag("region:0001", 0.0), TV)])
    (b,) = run.commit("f2", [("BIND", frag("region:0002", 0.0), TV, a), ("BIRTH", frag("region:0003", 0.05), TV)])
    (c,) = run.commit("f3", [("BIRTH", frag("region:0004", 3.0), TV)])
    (m,) = run.commit("f4", [("BIRTH", frag("region:0005", 6.0, [0.0, 1.0, 0.0]), MUG)])
    return run, {"a": a, "b": b, "c": c, "m": m}


class Fold(unittest.TestCase):
    def test_piece_components_need_a_common_frame(self) -> None:
        run, ids = pieces_run()
        self.assertEqual(compose.piece_components(run.ledger()), {TV: [[ids["a"], ids["b"]]]})

    def test_fold_repair_merges_the_component_only(self) -> None:
        run, ids = pieces_run()
        ledger = run.ledger()
        result = compose.fold_repair(run.memory, ledger)
        repaired = result["memory"]
        self.assertEqual(sorted(e["entity_id"] for e in repaired["entities"]), sorted([ids["a"], ids["c"], ids["m"]]))
        survivor = next(e for e in repaired["entities"] if e["entity_id"] == ids["a"])
        self.assertEqual(len(survivor["evidence"]), 3)
        self.assertEqual(survivor["canonical_of"], [ids["b"]])
        self.assertEqual(result["edits"], [{"kind": "merge", "canonical": ids["a"], "sources": [ids["b"]]}])
        self.assertEqual(result["journal"][0]["instance"], TV)
        ledger.check_against(repaired)
        lm.validate_memory(repaired)
        self.assertEqual(len(run.memory["entities"]), 4)  # the input memory is untouched
        again = compose.fold_repair(repaired, ledger)
        self.assertIs(again["memory"], repaired)
        self.assertEqual(again["edits"], [])

    def test_fold_needs_the_ledger_at_the_memory_tick(self) -> None:
        run, _ = pieces_run()
        ledger = run.ledger()
        run.commit("f5", [])
        with self.assertRaisesRegex(compose.P2ComposeError, "ledger_not_at_memory_tick"):
            compose.fold_repair(run.memory, ledger)


class Membership(unittest.TestCase):
    def test_union_find(self) -> None:
        groups = compose.Composites()
        self.assertIsNone(groups.group_of("e3"))
        groups.union("e3", "e1")
        groups.union("e5", "e3")
        self.assertEqual((groups.find("e5"), groups.group_of("e1"), groups.same("e1", "e5"), groups.same("e1", "e9")),
                         ("e1", "e1", True, False))
        self.assertEqual(groups.live_groups(["e5", "e3", "e9"]), {"e1": ["e3", "e5"]})
        self.assertEqual(groups.live_groups(["e5", "e9"]), {})
        other = groups.copy()
        other.union("e9", "e1")
        self.assertFalse(groups.same("e9", "e1"))

    def test_frame_unions(self) -> None:
        run, ids = pieces_run()
        ledger = run.ledger()
        groups = compose.Composites()
        counts = compose.frame_unions(groups, run.memory["transaction_log"][1], ledger)
        self.assertEqual(counts, {"bridged_folds": 0, "members_by_fold": 0, "piece_unions": 1})
        self.assertTrue(groups.same(ids["a"], ids["b"]))
        self.assertIsNone(groups.group_of(ids["c"]))
        fold = {"frame_digest": digest("f9"), "operations": [],
                "post_maintenance": {"dedup": [{"canonical_entity_id": ids["c"], "folded_entity_id": ids["b"]},
                                               {"canonical_entity_id": ids["a"], "folded_entity_id": ids["c"]}]}}
        self.assertEqual(compose.frame_unions(groups, fold, ledger),
                         {"bridged_folds": 1, "members_by_fold": 1, "piece_unions": 0})


class Exemption(unittest.TestCase):
    def test_entity_view_reads_ahead_for_the_frame_being_committed(self) -> None:
        run, ids = pieces_run()
        entity = run.entity(ids["a"])
        self.assertEqual(compose.entity_view(entity, run.labels), (TV, frozenset({digest("f1"), digest("f2")})))
        known = {k: v for k, v in run.labels.items() if not k.startswith(digest("f2"))}
        with self.assertRaisesRegex(compose.P2ComposeError, "label_missing"):
            compose.entity_view(entity, known)
        self.assertEqual(compose.entity_view(entity, known, run.labels.get)[0], TV)

    def test_filter_exempts_piece_pairs_and_joins_them(self) -> None:
        run, ids = pieces_run()
        entities = sorted(run.memory["entities"], key=lambda e: e["entity_id"])
        index = {e["entity_id"]: n for n, e in enumerate(entities)}
        pair = tuple(sorted((index[ids["a"]], index[ids["b"]])))
        other = tuple(sorted((index[ids["a"]], index[ids["c"]])))
        groups = compose.Composites()
        out = compose.filter_pairs(entities, [pair, other], composites=groups, labels=run.labels)
        self.assertEqual(out["kept"], [other])  # a and c share the majority but no frame: the frozen tests decide
        self.assertEqual(out["exempt"], [tuple(sorted((ids["a"], ids["b"])))])
        self.assertEqual(out["bridge"], [])
        self.assertTrue(groups.same(ids["a"], ids["b"]))

    def test_bridge_rule(self) -> None:
        run, ids = pieces_run()
        entities = sorted(run.memory["entities"], key=lambda e: e["entity_id"])
        index = {e["entity_id"]: n for n, e in enumerate(entities)}

        def pair(x: str, y: str) -> tuple[int, int]:
            return tuple(sorted((index[ids[x]], index[ids[y]])))  # type: ignore[return-value]

        groups = compose.Composites()
        groups.union(ids["a"], ids["b"])
        both = compose.filter_pairs(entities, [pair("a", "c"), pair("b", "c"), pair("c", "m")], composites=groups,
                                    labels=run.labels)
        self.assertEqual(both["kept"], [pair("c", "m")])
        self.assertEqual(len(both["bridge"]), 2)
        one = compose.filter_pairs(entities, [pair("a", "c")], composites=groups, labels=run.labels)
        self.assertEqual((one["kept"], one["bridge"]), ([pair("a", "c")], []))

    def test_frozen_deduplication_folds_pieces_unless_filtered(self) -> None:
        frozen, ids = pieces_run(dedup=DEDUP)
        self.assertNotIn(ids["b"], [e["entity_id"] for e in frozen.memory["entities"]])  # folded at tick 2

        run = Run(dedup=DEDUP)
        groups = compose.Composites()
        seen: list[dict] = []

        def decide(entities, pairs):
            out = compose.filter_pairs(entities, pairs, composites=groups, labels=run.labels, ahead=run.pending.get)
            seen.append(out)
            return out["kept"]

        restore = compose.install_dedup_filter(lm, decide)
        try:
            with self.assertRaisesRegex(compose.P2ComposeError, "dedup_filter_already_installed"):
                compose.install_dedup_filter(lm, decide)
            (a,) = run.commit("f1", [("BIRTH", frag("region:0001", 0.0), TV)], label_first=False)
            (b,) = run.commit("f2", [("BIND", frag("region:0002", 0.0), TV, a), ("BIRTH", frag("region:0003", 0.05), TV)],
                              label_first=False)
            run.commit("f3", [("BIND", frag("region:0004", 0.0), TV, a), ("BIND", frag("region:0005", 0.05), TV, b)],
                       label_first=False)
        finally:
            restore()
        self.assertEqual(sorted(e["entity_id"] for e in run.memory["entities"]), sorted([a, b]))
        self.assertEqual(run.memory["transaction_log"][-1]["post_maintenance"]["dedup"], [])
        self.assertEqual(sum(len(out["exempt"]) for out in seen), 2)  # ticks 2 and 3
        self.assertIsNone(getattr(lm._dedup_pair_candidates, "p2_04_filter", None))
        # the same three frames without the filter: one record
        plain = Run(dedup=DEDUP)
        (a2,) = plain.commit("f1", [("BIRTH", frag("region:0001", 0.0), TV)])
        plain.commit("f2", [("BIND", frag("region:0002", 0.0), TV, a2), ("BIRTH", frag("region:0003", 0.05), TV)])
        self.assertEqual(len(plain.memory["entities"]), 1)


class ObjectView(unittest.TestCase):
    def test_collapse_equals_the_fold_of_the_same_pair(self) -> None:
        run, ids = pieces_run()
        ledger = run.ledger()
        groups = compose.Composites()
        same, node_of = compose.object_view(run.memory, groups)
        self.assertIs(same, run.memory)
        self.assertEqual(node_of, {})
        groups.union(ids["a"], ids["b"])
        view, node_of = compose.object_view(run.memory, groups)
        self.assertEqual(node_of, {ids["a"]: ids["a"], ids["b"]: ids["a"]})
        self.assertEqual(len(view["entities"]), 3)
        self.assertEqual(len(run.memory["entities"]), 4)
        lm.validate_memory(view)
        folded = compose.fold_repair(run.memory, ledger)["memory"]
        left = next(e for e in view["entities"] if e["entity_id"] == ids["a"])
        right = next(e for e in folded["entities"] if e["entity_id"] == ids["a"])
        for field in FIELDS:
            self.assertEqual(left[field], right[field], field)

    def test_object_contingency_sums_a_composite(self) -> None:
        run, ids = pieces_run()
        ledger = run.ledger()
        groups = compose.Composites()
        groups.union(ids["a"], ids["b"])
        table = compose.object_contingency(ledger, groups)
        root = min(ids["a"], ids["b"])
        self.assertEqual(table[root], {TV: 3})
        self.assertEqual(table[ids["c"]], {TV: 1})
        self.assertEqual(table[ids["m"]], {MUG: 1})
        totals = {TV: 4, MUG: 1}
        self.assertGreater(errors.idf1(table, totals)["idf1"], errors.idf1(ledger.contingency(), totals)["idf1"])


if __name__ == "__main__":
    unittest.main()
