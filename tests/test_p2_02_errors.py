"""P2-02 identity errors and metrics (D-225-P items 4, 5 and 7) on synthetic transaction logs.

One log is written by hand, one is produced by the frozen executor (``lean_memory.apply_program`` with a deduplication
that folds two same-frame fragments), and the oracle edits (SPLIT, revival of a split-closed record, MERGE) are applied
to the ledger directly.  Expected numbers are computed by hand in the comments.  CPU only, no file is read.
"""
from __future__ import annotations

import hashlib
import random
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_02_errors as errors  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402
from vsmt import lean_teacher as lt  # noqa: E402

MUG, BOWL, CUP = "Mug|surface|2|4", "Bowl|surface|3|1", "Cup|surface|5|2"
WALL = "wall|6|1|2"
EGG = "Egg|surface|7|EggCracked_0"
DEDUP = {"period_ticks": 1, "descriptor_cosine_min": 0.99, "centroid_distance_max_m": 0.15, "aabb_iou_min": 0.3}


def digest(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def key(seed: str, fid: str) -> str:
    return errors.evidence_key(digest(seed), fid)


def op(atom: str, entity: str, fid: str | None = None) -> dict:
    out = {"atom": atom, "entity_id": entity, "composite": None, "decision_basis": None}
    if fid is not None:
        out["fragment_id"] = fid
    return out


def record(tick: int, ops: list[dict], folds: tuple = ()) -> dict:
    return {"transaction_id": f"tx{tick}", "tick": tick, "frame_digest": digest(f"f{tick}"), "operations": ops,
            "post_maintenance": {"dormancy": [], "dedup": [
                {"canonical_entity_id": c, "folded_entity_id": f, "descriptor_cosine": 1.0} for c, f in folds]}}


def memory_of(entities: dict[str, list[str]]) -> dict:
    """A stand-in memory with only what ``check_against`` reads."""

    out = []
    for entity_id, keys in sorted(entities.items()):
        evidence = [{"frame_digest": k.split("|", 1)[0], "fragment_id": k.split("|", 1)[1], "tick": 1} for k in keys]
        out.append({"entity_id": entity_id, "evidence": evidence})
    return {"entities": out}


class LabelsAndScope(unittest.TestCase):
    def test_scope(self) -> None:
        self.assertTrue(errors.in_scope_instance(MUG))
        self.assertFalse(errors.in_scope_instance(WALL))
        self.assertFalse(errors.in_scope_instance(EGG))
        self.assertFalse(errors.in_scope_instance(None))

    def test_fragment_label_instance_and_sam2(self) -> None:
        self.assertEqual(errors.fragment_label({MUG: 1.0}), {"key": MUG, "status": "dominant", "dominant": MUG})
        ambiguous = errors.fragment_label({MUG: 0.45, BOWL: 0.30})
        self.assertEqual((ambiguous["key"], ambiguous["status"], ambiguous["dominant"]),
                         (None, "identity_ambiguous", MUG))
        background = errors.fragment_label({MUG: 0.3})
        self.assertEqual((background["key"], background["status"], background["dominant"]), (None, "unlabelled", MUG))
        self.assertEqual(errors.fragment_label({})["dominant"], None)

    def test_strict_majority_equals_frozen_entity_identity(self) -> None:
        rng = random.Random(7)
        pool = [MUG, BOWL, CUP, WALL, None]
        for trial in range(300):
            labels = [rng.choice(pool) for _ in range(rng.randint(1, 9))]
            evidence = [{"frame_digest": digest(f"t{trial}"), "fragment_id": f"region:{n:04d}"} for n in range(len(labels))]
            instance = {f"{item['frame_digest']}|{item['fragment_id']}": label for item, label in zip(evidence, labels)}
            counts: dict[str, int] = {}
            for label in labels:
                if label is not None:
                    counts[label] = counts.get(label, 0) + 1
            self.assertEqual(errors.strict_majority(counts), lt.entity_identity({"evidence": evidence}, instance)["key"])


class HandLog(unittest.TestCase):
    """The module docstring's example, then an F1/F2 pair and the guards."""

    def setUp(self) -> None:
        self.labels = {key("f1", "a"): MUG, key("f2", "b"): BOWL, key("f3", "c"): MUG,
                       key("f4", "d"): MUG, key("f4", "e"): MUG}

    def test_docstring_example(self) -> None:
        ledger = errors.IdentityLedger(self.labels)
        for tick, ops in ((1, [op("BIRTH", "e1", "a")]), (2, [op("BIND", "e1", "b")]), (3, [op("BIRTH", "e2", "c")])):
            births = ledger.apply_log_record(record(tick, ops), recall={})
            ledger.close_tick(tick)
        self.assertEqual(births, {"c": "F3"})
        conflation = ledger.conflation_report()
        self.assertEqual(conflation["records_by_subtype"]["C2"], 1)
        self.assertEqual(conflation["entity_frames"], 2)  # e1 at ticks 2 and 3
        self.assertEqual(conflation["minority_evidence"], 1)
        fragmentation = ledger.fragmentation_report({MUG: 2, BOWL: 1})
        self.assertEqual(fragmentation["per_instance"], {MUG: {"records": 2, "primary": "e1", "extra": ["F3"]}})
        self.assertEqual(fragmentation["f3_instance_held_without_majority"], 1)  # e1 held the mug in a tie

    def test_f1_and_f2(self) -> None:
        ledger = errors.IdentityLedger(self.labels)
        ledger.apply_log_record(record(1, [op("BIRTH", "e1", "a")]), recall={})
        ledger.apply_log_record(record(2, [op("BIRTH", "e2", "b")]), recall={})
        ledger.apply_log_record(record(3, [op("BIRTH", "e3", "c")]), recall={"c": ["e2"]})  # carrier e1 not recalled
        births = ledger.apply_log_record(record(4, [op("BIRTH", "e4", "d"), op("BIRTH", "e5", "e")]),
                                         recall={"d": ["e1"], "e": []})
        self.assertEqual(births, {"d": "F2", "e": "F1"})  # pre-tick carriers: e1 and e3
        self.assertEqual(ledger.births_by_subtype, {"F1": 2, "F2": 1, "F3": 2})
        self.assertEqual(ledger.fragmentation_report({MUG: 4})["extra_lineages_by_subtype"]["F1"], 2)

    def test_guards(self) -> None:
        ledger = errors.IdentityLedger(self.labels)
        ledger.apply_log_record(record(1, [op("BIRTH", "e1", "a")]), recall={})
        with self.assertRaisesRegex(errors.P2ErrorsError, "log_tick_not_increasing"):
            ledger.apply_log_record(record(1, []), recall={})
        with self.assertRaisesRegex(errors.P2ErrorsError, "birth_recall_missing"):
            ledger.apply_log_record(record(3, [op("BIRTH", "e3", "c")]), recall={})
        with self.assertRaisesRegex(errors.P2ErrorsError, "bind_to_unknown_record"):
            ledger.apply_log_record(record(4, [op("BIND", "zz", "d")]), recall={})
        again = record(5, [op("BIND", "e1", "a")])
        again["frame_digest"] = digest("f1")  # the tick-1 fragment committed a second time
        with self.assertRaisesRegex(errors.P2ErrorsError, "evidence_held_twice"):
            ledger.apply_log_record(again, recall={})
        with self.assertRaisesRegex(errors.P2ErrorsError, "split_not_an_exact_partition"):
            ledger.apply_split(1, "e1", {"s1": []})


class FrozenExecutorLog(unittest.TestCase):
    """Four frames through ``lean_memory.apply_program`` with the deduplication at every tick.

    f1: BIRTH mug (m1, at the origin) and BIRTH bowl (b1, at x = 5).
    f2: BIND m1 <- bowl (C2) and BIRTH mug (m2, x = 20) with m1 recalled: m1 was a pure mug before the frame, so F2.
    f3: BIRTH bowl at b1's place, recalled b1: F2; the deduplication folds it into b1 (same plurality: no event).
    f4: BIRTH mug and BIRTH bowl, both at x = 10 with one descriptor: F1 (recall empty) and F2; the deduplication
        folds the two (a same-frame double: C1).
    """

    @classmethod
    def setUpClass(cls) -> None:
        def frag(fid: str, descriptor: list[float], x: float) -> dict:
            return {"fragment_id": fid, "descriptor": descriptor, "centroid_m": [x, 0.0, 0.0],
                    "aabb_min_m": [x - 0.1, -0.1, -0.1], "aabb_max_m": [x + 0.1, 0.1, 0.1], "pixel_count": 400,
                    "supported_by": None}

        def commit(memory: dict, seed: str, ops: list[dict]) -> dict:
            return lm.apply_program(memory, {"frame_digest": digest(seed), "operations": ops},
                                    method_id="p2.test.v1", dormancy_missed_opportunity_limit=2, dedup=DEDUP)

        def born(memory: dict, tick: int) -> list[str]:
            return [o["entity_id"] for o in memory["transaction_log"][tick - 1]["operations"] if o["atom"] == "BIRTH"]

        memory = commit(lm.empty_memory(episode_id="ep-0001"), "f1", [
            {"atom": "BIRTH", "fragment": frag("region:0001", [1.0, 0.0], 0.0)},
            {"atom": "BIRTH", "fragment": frag("region:0002", [0.0, 1.0], 5.0)}])
        m1, b1 = born(memory, 1)
        memory = commit(memory, "f2", [
            {"atom": "BIND", "entity_id": m1, "fragment": frag("region:0003", [1.0, 0.0], 0.0)},
            {"atom": "BIRTH", "fragment": frag("region:0004", [0.0, 1.0], 20.0)}])
        (m2,) = born(memory, 2)
        memory = commit(memory, "f3", [{"atom": "BIRTH", "fragment": frag("region:0005", [0.0, 1.0], 5.0)}])
        memory = commit(memory, "f4", [
            {"atom": "BIRTH", "fragment": frag("region:0006", [0.6, 0.8], 10.0)},
            {"atom": "BIRTH", "fragment": frag("region:0007", [0.6, 0.8], 10.0)}])
        cls.memory, cls.ids = memory, {"m1": m1, "b1": b1, "m2": m2}
        cls.labels = {key("f1", "region:0001"): MUG, key("f1", "region:0002"): BOWL, key("f2", "region:0003"): BOWL,
                      key("f2", "region:0004"): MUG, key("f3", "region:0005"): BOWL, key("f4", "region:0006"): MUG,
                      key("f4", "region:0007"): BOWL}
        cls.totals = {MUG: 3, BOWL: 4}
        cls.recall = {2: {"region:0004": [m1]}, 3: {"region:0005": [b1]}, 4: {"region:0006": [], "region:0007": [b1]}}

    def replay(self) -> errors.IdentityLedger:
        ledger = errors.IdentityLedger(self.labels)
        for item in self.memory["transaction_log"]:
            ledger.apply_log_record(item, recall=self.recall.get(int(item["tick"])))
            ledger.close_tick(int(item["tick"]))
        return ledger

    def test_log_shape_is_what_the_fixture_intends(self) -> None:
        folds = [len(item["post_maintenance"]["dedup"]) for item in self.memory["transaction_log"]]
        self.assertEqual(folds, [0, 0, 1, 1])
        self.assertEqual(len(self.memory["entities"]), 4)

    def test_ledger_matches_memory_and_errors(self) -> None:
        ledger = self.replay()
        ledger.check_against(self.memory)
        conflation = ledger.conflation_report()
        self.assertEqual(conflation["events_by_subtype"], {"C1": 1, "C2": 1, "C3": 0, "OM": 0, "unattributed": 0})
        self.assertEqual(conflation["records_by_subtype"]["C1"], 1)
        self.assertEqual(conflation["records_by_subtype"]["C2"], 1)
        # m1 conflated at ticks 2, 3 and 4 (C2); the f4 pair at tick 4 (C1)
        self.assertEqual(conflation["entity_frames_by_subtype"]["C2"], 3)
        self.assertEqual(conflation["entity_frames_by_subtype"]["C1"], 1)
        self.assertEqual((conflation["minority_evidence"], conflation["in_scope_evidence"]), (2, 7))
        self.assertEqual(conflation["same_frame_double_folds"], 1)
        fragmentation = ledger.fragmentation_report(self.totals)
        self.assertEqual(fragmentation["births_by_subtype"], {"F1": 1, "F2": 3, "F3": 2})
        # mug: primary m1, extra m2 (F2) and the f4 pair (F1); bowl: primary b1, extra m1 (via conflation), pair (F2)
        self.assertEqual(fragmentation["extra_lineages_by_subtype"],
                         {"F1": 1, "F2": 2, "F3": 0, "revived": 0, "via_conflation": 1})
        self.assertEqual(fragmentation["per_instance"][MUG]["primary"], self.ids["m1"])
        self.assertEqual(fragmentation["per_instance"][BOWL]["primary"], self.ids["b1"])

    def test_idf1_and_b_cubed_by_hand(self) -> None:
        table = self.replay().contingency()
        # rows m1 [1, 1], b1 [0, 2], m2 [1, 0], pair [1, 1]: best matching bowl -> b1 (2), mug -> one of the 1s: 3
        result = errors.idf1(table, self.totals)
        self.assertEqual((result["idtp"], result["committed"], result["labelled"]), (3, 7, 7))
        self.assertAlmostEqual(result["idf1"], 6 / 14)
        self.assertAlmostEqual(result["idp"], result["idr"])
        cubed = errors.b_cubed(table, self.totals)
        self.assertAlmostEqual(cubed["precision"], 5 / 7)    # 1 + 2 + 1 + 1
        self.assertAlmostEqual(cubed["recall"], 2.5 / 7)     # mug 3 x 1/3, bowl 1/4 + 1 + 1/4


class Metrics(unittest.TestCase):
    def test_idf1_perfect_and_uncommitted(self) -> None:
        self.assertEqual(errors.idf1({"e1": {MUG: 3}, "e2": {BOWL: 2}}, {MUG: 3, BOWL: 2})["idf1"], 1.0)
        partial = errors.idf1({"e1": {MUG: 3}}, {MUG: 3, BOWL: 2})
        self.assertAlmostEqual(partial["idf1"], 2 * 3 / (3 + 5))
        self.assertEqual((partial["idp"], partial["idr"]), (1.0, 3 / 5))
        cubed = errors.b_cubed({"e1": {MUG: 3}}, {MUG: 3, BOWL: 2})
        self.assertAlmostEqual(cubed["precision"], 1.0)
        self.assertAlmostEqual(cubed["recall"], (3 + 2 * 0.5) / 5)  # two uncommitted bowl fragments are singletons
        self.assertIsNone(errors.idf1({}, {})["idf1"])
        with self.assertRaisesRegex(errors.P2ErrorsError, "contingency_instance_without_total"):
            errors.idf1({"e1": {CUP: 1}}, {MUG: 1})

    def test_out_of_scope_totals_are_ignored(self) -> None:
        self.assertEqual(errors.idf1({"e1": {MUG: 1}}, {MUG: 1, WALL: 9})["labelled"], 1)

    def test_attribute_continuity_categories(self) -> None:
        def attribute(**overrides):
            base = {"carriers": ["e1"], "assigned": "e1", "recall": ["e1"], "pre_move_evidence_held": True,
                    "max_pre_move_pixels": 500}
            return errors.attribute_continuity(**{**base, **overrides})

        self.assertEqual(attribute(), "kept")
        self.assertEqual(attribute(assigned="birth:region:0003"), "born_new_carrier_recalled")
        self.assertEqual(attribute(assigned="birth:region:0003", recall=["e7"]), "born_new_carrier_not_recalled")
        self.assertEqual(attribute(assigned="e7"), "bound_to_other_object")
        self.assertEqual(attribute(assigned=None), "not_committed")
        self.assertEqual(attribute(carriers=[], assigned="e7"), "carrier_conflated")
        self.assertEqual(attribute(carriers=[], pre_move_evidence_held=False, max_pre_move_pixels=0),
                         "no_prior_carrier_never_visible")
        self.assertEqual(attribute(carriers=[], pre_move_evidence_held=False, max_pre_move_pixels=120),
                         "no_prior_carrier_only_small_views")
        self.assertEqual(attribute(carriers=[], pre_move_evidence_held=False, max_pre_move_pixels=196),
                         "no_prior_carrier_other")


class OracleEdits(unittest.TestCase):
    """SPLIT of a conflated record, the frozen runner reopening the closed record, then MERGE."""

    def setUp(self) -> None:
        self.labels = {key("f1", "a"): MUG, key("f2", "b"): BOWL, key("f3", "c"): MUG, key("f4", "d"): MUG,
                       key("f5", "e"): BOWL}
        self.ledger = errors.IdentityLedger(self.labels)
        self.ledger.apply_log_record(record(1, [op("BIRTH", "e1", "a")]), recall={})
        self.ledger.apply_log_record(record(2, [op("BIND", "e1", "b")]), recall={})
        self.ledger.apply_split(2, "e1", {"s-mug": [key("f1", "a")], "s-bowl": [key("f2", "b")]})

    def test_split_partitions_and_inherits_births(self) -> None:
        ledger = self.ledger
        self.assertEqual(sorted(ledger.records), ["s-bowl", "s-mug"])
        self.assertEqual(ledger.closed, {"e1": {key("f1", "a"), key("f2", "b")}})
        self.assertEqual(ledger.majority_of("s-mug"), MUG)
        self.assertEqual(ledger.records["s-mug"].births[0]["subtype"], "F3")
        self.assertEqual(ledger.records["s-bowl"].births, [])
        self.assertEqual(ledger.conflation_report()["records"], 0)
        ledger.check_against(memory_of({"e1": [key("f1", "a"), key("f2", "b")], "s-mug": [key("f1", "a")],
                                        "s-bowl": [key("f2", "b")]}))
        with self.assertRaisesRegex(errors.P2ErrorsError, "record_id_reused"):
            ledger.apply_split(2, "s-mug", {"s-bowl": [key("f1", "a")]})

    def test_revival_of_a_split_closed_record_is_a_new_lineage(self) -> None:
        ledger = self.ledger
        ledger.apply_log_record(record(3, [op("REACTIVATE", "e1", "c")]), recall={})
        self.assertEqual(ledger.records["e1"].keys, {key("f3", "c")})
        self.assertEqual(ledger.revivals, 1)
        ledger.check_against(memory_of({"e1": [key("f1", "a"), key("f2", "b"), key("f3", "c")],
                                        "s-mug": [key("f1", "a")], "s-bowl": [key("f2", "b")]}))
        fragmentation = ledger.fragmentation_report({MUG: 2, BOWL: 1})
        self.assertEqual(fragmentation["per_instance"][MUG], {"records": 2, "primary": "s-mug", "extra": ["revived"]})
        with self.assertRaisesRegex(errors.P2ErrorsError, "ledger_evidence_differs"):
            ledger.check_against(memory_of({"e1": [key("f3", "c")], "s-mug": [key("f1", "a")],
                                            "s-bowl": [key("f2", "b")]}))

    def test_merge_of_a_revived_record_with_its_successor(self) -> None:
        # e1 revived with c; its shadow {a, b} includes s-mug's own a.  Folding e1 into s-mug brings e1's whole memory
        # evidence {a, b, c}; a is then s-mug's own evidence, so only b stays in the shadow.
        ledger = self.ledger
        ledger.apply_log_record(record(3, [op("REACTIVATE", "e1", "c")]), recall={})
        ledger.apply_merge(3, "s-mug", ["e1"])
        self.assertEqual((ledger.records["s-mug"].keys, ledger.records["s-mug"].shadow),
                         ({key("f1", "a"), key("f3", "c")}, {key("f2", "b")}))
        ledger.check_against(memory_of({"s-mug": [key("f1", "a"), key("f2", "b"), key("f3", "c")],
                                        "s-bowl": [key("f2", "b")]}))

    def test_merge_same_instance_is_not_a_conflation_event(self) -> None:
        ledger = self.ledger
        ledger.apply_log_record(record(4, [op("BIRTH", "e4", "d")]), recall={"d": []})
        ledger.apply_merge(4, "s-mug", ["e4"])
        self.assertEqual(ledger.event_counts["OM"], 0)
        self.assertEqual(ledger.fragmentation_report({MUG: 2, BOWL: 1})["fragmented_instances"], 0)
        ledger.apply_log_record(record(5, [op("BIRTH", "e5", "e")]), recall={"e": ["s-bowl"]})
        ledger.apply_merge(5, "s-mug", ["e5"])  # a wrong merge (bowl into mug) is an OM event
        self.assertEqual(ledger.event_counts["OM"], 1)
        self.assertEqual(ledger.conflation_report()["records_by_subtype"]["OM"], 1)


class AnalyseRun(unittest.TestCase):
    """A moved mug: pre-move evidence at tick 1 (e1), reappearance at tick 5 born new (e5).

    The frozen IdC judges tick 5 only, so the event is ``born_new_carrier_recalled`` with or without an oracle.  An
    oracle MERGE of e5 into e1 at tick 10 puts the reappearance and the pre-move evidence in one mug record before
    the HC@10 check at the end of tick 15.
    """

    def setUp(self) -> None:
        self.labels = {key("f1", "a"): MUG, key("f5", "r"): MUG, key("f3", "b"): BOWL}
        self.log = [record(1, [op("BIRTH", "e1", "a")]), record(2, []), record(3, [op("BIRTH", "e3", "b")]),
                    record(4, []), record(5, [op("BIRTH", "e5", "r")])] + [record(t, []) for t in range(6, 21)]
        self.event = {"object": MUG, "tick": 5, "reappearance_key": key("f5", "r"), "carriers": ["e1"],
                      "assigned": "birth:r", "recall": ["e1"]}
        self.common = {"labels": self.labels, "totals": {MUG: 2, BOWL: 1}, "recall_by_tick": {5: {"r": ["e1"]}},
                       "continuity_events": [self.event], "pre_move_keys": {MUG: [key("f1", "a")]},
                       "max_pre_move_pixels": {MUG: 900}}

    def test_frozen_and_oracle(self) -> None:
        frozen = errors.analyse_run(self.log, oracle_edits_by_tick={}, **self.common)
        self.assertEqual(frozen["continuity"]["categories"]["born_new_carrier_recalled"], 1)
        self.assertEqual((frozen["history_continuity"]["hc10"], frozen["history_continuity"]["hc_end"]), (0.0, 0.0))
        self.assertEqual(frozen["fragmentation"]["extra_lineages_by_subtype"]["F2"], 1)
        self.assertAlmostEqual(frozen["idf1"]["idf1"], 2 * 2 / 6)  # mug -> e1 (1), bowl -> e3 (1)
        oracle = errors.analyse_run(self.log, oracle_edits_by_tick={10: [{"kind": "merge", "canonical": "e1",
                                                                         "sources": ["e5"]}]}, **self.common)
        self.assertEqual(oracle["continuity"]["categories"]["born_new_carrier_recalled"], 1)
        self.assertEqual((oracle["history_continuity"]["hc10"], oracle["history_continuity"]["hc_end"]), (1.0, 1.0))
        self.assertEqual(oracle["idf1"]["idf1"], 1.0)
        late = errors.analyse_run(self.log, oracle_edits_by_tick={18: [{"kind": "merge", "canonical": "e1",
                                                                       "sources": ["e5"]}]}, **self.common)
        self.assertEqual((late["history_continuity"]["hc10"], late["history_continuity"]["hc_end"]), (0.0, 1.0))

    def test_short_tail_and_missing_tick(self) -> None:
        short = errors.analyse_run(self.log[:8], oracle_edits_by_tick={}, **self.common)
        self.assertEqual(short["per_event"][0]["hc10"], short["per_event"][0]["hc_end"])
        with self.assertRaisesRegex(errors.P2ErrorsError, "continuity_event_tick_not_in_log"):
            errors.analyse_run(self.log[:4], oracle_edits_by_tick={}, **self.common)
        with self.assertRaisesRegex(errors.P2ErrorsError, "oracle_edit_kind_unknown"):
            errors.analyse_run(self.log, oracle_edits_by_tick={6: [{"kind": "relink"}]}, **self.common)


if __name__ == "__main__":
    unittest.main()
