"""P2-03b public candidates (P2-03b-P item 5) and the seal.

Memories are written by the frozen executor (``lean_memory.apply_program``); the fragment store and labels are kept
beside it as the P2 observer keeps them.  CPU only, no file is read except the protocol file.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from identity_revision import p2_02_errors as errors  # noqa: E402
from identity_revision import p2_02_oracle as oracle  # noqa: E402
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402

MUG, BOWL, CUP = "Mug|surface|2|4", "Bowl|surface|3|1", "Cup|surface|4|2"
WALL = "wall|1"
X, Y, Z = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]


def digest(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def frag(fid: str, descriptor: list[float], x: float, *, pixels: int = 400) -> dict:
    return {"fragment_id": fid, "descriptor": descriptor, "centroid_m": [x, 0.0, 0.0],
            "aabb_min_m": [x - 0.1, -0.1, -0.1], "aabb_max_m": [x + 0.1, 0.1, 0.1], "pixel_count": pixels,
            "supported_by": None}


class Run:
    """The frozen executor (no deduplication) with the observer's fragment store and labels."""

    def __init__(self) -> None:
        self.memory = lm.empty_memory(episode_id="ep-0001")
        self.fragments: dict[str, dict] = {}
        self.labels: dict[str, str | None] = {}

    def commit(self, seed: str, ops: list[tuple]) -> list[str]:
        tick = int(self.memory["tick"]) + 1
        program = []
        for atom, *rest in ops:
            if atom == "RETRACT":
                program.append({"atom": "RETRACT", "entity_id": rest[0]})
                continue
            fragment, label, *target = rest
            key = errors.evidence_key(digest(seed), fragment["fragment_id"])
            self.fragments[key] = {"tick": tick, "fragment": fragment}
            self.labels[key] = label
            program.append({"atom": atom, "fragment": fragment, **({"entity_id": target[0]} if target else {})})
        self.memory = lm.apply_program(self.memory, {"frame_digest": digest(seed), "operations": program},
                                       method_id="p2.test.v1", dormancy_missed_opportunity_limit=50, dedup=None)
        return [o["entity_id"] for o in self.memory["transaction_log"][-1]["operations"] if o["atom"] == "BIRTH"]

    def key(self, seed: str, fid: str) -> str:
        return errors.evidence_key(digest(seed), fid)

    def ledger(self) -> errors.IdentityLedger:
        ledger = errors.IdentityLedger(self.labels)
        for item in self.memory["transaction_log"]:
            births = [o for o in item["operations"] if o["atom"] == "BIRTH"]
            ledger.apply_log_record(item, recall={str(o["fragment_id"]): [] for o in births})
        return ledger


def generate(run: Run, **kwargs) -> list[dict]:
    options = {"cp": cands.CpTable(), "relations": {}, "s1_mode": "all_pairs"}
    options.update(kwargs)
    return cands.generate(run.memory, run.fragments, **options)


class MaskRelations(unittest.TestCase):
    def test_frame_relations_equal_the_direct_rule(self) -> None:
        rng = np.random.default_rng(3)
        for _ in range(20):
            masks = np.zeros((5, 24, 24), dtype=bool)
            for n in range(5):
                r, c = rng.integers(0, 20, size=2)
                h, w = rng.integers(1, 6, size=2)
                masks[n, r:r + h, c:c + w] = True
            ids = [f"fragment:{n:04d}" for n in range(5)]
            table = cands.frame_relations("d", ids, masks)
            for i in range(5):
                for j in range(i + 1, 5):
                    expected = cands.pair_relation(masks[i], masks[j])
                    found = table.get(("d", ids[i], ids[j]), "apart")
                    self.assertEqual(found, expected, (i, j))

    def test_relations(self) -> None:
        big = np.zeros((10, 10), dtype=bool)
        big[2:8, 2:8] = True
        inner = np.zeros_like(big)
        inner[3:5, 3:5] = True
        side = np.zeros_like(big)
        side[2:8, 8:10] = True
        corner = np.zeros_like(big)
        corner[0, 0] = True
        self.assertEqual(cands.pair_relation(big, inner), "nested")
        self.assertEqual(cands.pair_relation(big, side), "touching")
        self.assertEqual(cands.pair_relation(big, corner), "apart")
        half = np.zeros_like(big)
        half[5:10, 5:10] = True
        self.assertEqual(cands.pair_relation(big, half), "overlapping")


class SplitCandidates(unittest.TestCase):
    def two_object_record(self) -> tuple[Run, str]:
        run = Run()
        (e,) = run.commit("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
        run.commit("f2", [("BIND", frag("fragment:0002", X, 0.05), MUG, e)])
        run.commit("f3", [("BIND", frag("fragment:0003", Y, 2.0), BOWL, e)])
        run.commit("f4", [("BIND", frag("fragment:0004", Y, 2.05), BOWL, e)])
        return run, e

    def test_s2_and_s3_with_partitions_and_the_oracle_symptoms(self) -> None:
        run, e = self.two_object_record()
        record = cands.Record(run.memory["entities"][0], run.fragments, cands.CpTable())
        parts = cands.split_partitions(record, run.fragments, {}, s1_mode="all_pairs")
        self.assertEqual(sorted(parts), ["s2", "s3"])
        self.assertEqual(parts["s2"], [[0, 1], [2, 3]])
        self.assertEqual(sorted(map(sorted, parts["s3"])), [[0, 1], [2, 3]])
        symptoms = oracle.split_symptoms(run.memory["entities"][0], run.fragments)
        self.assertEqual(symptoms, ["consecutive_evidence_jump", "two_means_separated"])
        rows = generate(run, types=("split",))
        self.assertEqual(len(rows), 1)  # s2 and s3 give one partition: one row, both symptoms
        self.assertEqual(rows[0]["symptoms"], ["s2", "s3"])
        self.assertEqual(rows[0]["parts"], [[run.key("f1", "fragment:0001"), run.key("f2", "fragment:0002")],
                                            [run.key("f3", "fragment:0003"), run.key("f4", "fragment:0004")]])
        self.assertEqual(set(rows[0]["features"]), set(cands.SPLIT_FEATURES))
        self.assertEqual(rows[0]["features"]["sym_s2"], 1.0)
        self.assertEqual(rows[0]["features"]["interleaving"], round(1 / 3, 6))

    def test_s1_seeded_partition_and_the_sam_rule(self) -> None:
        run = Run()
        (e,) = run.commit("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
        run.commit("f2", [("BIND", frag("fragment:0002", [0.9, 0.1, 0.0], 0.0), MUG, e)])
        frame = digest("f2")
        # a second fragment of frame f2 joins the record (as a frozen deduplication fold would leave it)
        entity = run.memory["entities"][0]
        extra = frag("fragment:0009", Y, 0.1)
        run.fragments[errors.evidence_key(frame, "fragment:0009")] = {"tick": 2, "fragment": extra}
        entity = {**entity, "evidence": [*entity["evidence"], {"frame_digest": frame, "fragment_id": "fragment:0009", "tick": 2}]}
        record = cands.Record(entity, run.fragments, cands.CpTable())
        parts = cands.split_partitions(record, run.fragments, {}, s1_mode="all_pairs")
        self.assertEqual(parts["s1"], [[0, 1], [2]])
        nested = {(frame, "fragment:0002", "fragment:0009"): "nested"}
        self.assertNotIn("s1", cands.split_partitions(record, run.fragments, nested, s1_mode="apart_only"))
        self.assertIn("s1", cands.split_partitions(record, run.fragments, {}, s1_mode="apart_only"))
        self.assertNotIn("s1", cands.split_partitions(record, run.fragments, {}, s1_mode="off"))

    def test_closed_and_shared_records_get_no_split(self) -> None:
        run, e = self.two_object_record()
        self.assertEqual(generate(run, types=("split",), closed=[e]), [])
        twin = {**run.memory["entities"][0], "entity_id": "entity:twin"}
        memory = {**run.memory, "entities": [run.memory["entities"][0], twin]}
        rows = cands.generate(memory, run.fragments, cp=cands.CpTable(), relations={}, s1_mode="all_pairs", types=("split",))
        self.assertEqual(rows, [])
        # review of 2026-12-07, item 7: the exclusion is reported per type
        self.assertEqual(cands.shared_exclusions(memory, closed=[], types=("split", "hc_s", "merge")),
                         {"split": sorted([e, "entity:twin"]), "hc_s": []})
        self.assertEqual(cands.shared_exclusions(memory, closed=[e], types=("split",)), {"split": ["entity:twin"]})
        self.assertEqual(cands.shared_exclusions(run.memory, closed=[], types=("split",)), {"split": []})

    def test_the_generator_reads_no_label(self) -> None:
        parameters = set(inspect.signature(cands.generate).parameters)
        self.assertFalse(parameters & {"labels", "ledger", "partition_of", "truth"})


class MergeCandidates(unittest.TestCase):
    def test_merge_follows_the_oracle_symptoms(self) -> None:
        run = Run()
        (a,) = run.commit("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
        (b,) = run.commit("f2", [("BIRTH", frag("fragment:0002", [0.9, 0.1, 0.0], 0.5), MUG)])
        (c,) = run.commit("f3", [("BIRTH", frag("fragment:0003", Z, 0.3), CUP)])
        rows = generate(run, types=("merge",))
        self.assertEqual([r["records"] for r in rows], [[a, b]])
        self.assertEqual(rows[0]["symptoms"], ["never_together"])
        self.assertEqual(rows[0]["features"]["f_mean_cosine"], rows[0]["scores"]["f_cosine"])
        self.assertIn(c, {e["entity_id"] for e in run.memory["entities"]})

    def hc_run(self) -> tuple[Run, str, str]:
        run = Run()
        (a,) = run.commit("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
        run.commit("f2", [("RETRACT", a)])
        for n in range(3, 30):
            run.commit(f"f{n}", [])
        (y,) = run.commit("f30", [("BIRTH", frag("fragment:0030", [0.8, 0.6, 0.0], 5.0), MUG)])
        return run, a, y

    def test_hc_m_needs_a_young_record_the_partner_rule_and_tau(self) -> None:
        run, a, y = self.hc_run()
        crop = {run.key("f30", "fragment:0030"): [0.99, 0.141, 0.0]}
        rows = generate(run, types=("hc_m",), cp=cands.CpTable(crop), hc_cell="CP-R1", hc_tau=0.9)
        self.assertEqual([r["records"] for r in rows], [[a, y]])
        self.assertEqual(rows[0]["scores"]["rank"], 1)
        self.assertGreaterEqual(rows[0]["scores"]["carried"], 0.9)
        self.assertEqual(generate(run, types=("hc_m",), hc_cell="FP-R1", hc_tau=0.9), [])  # FP cosine 0.8
        for n in range(31, 42):
            run.commit(f"f{n}", [])
        self.assertEqual(generate(run, types=("hc_m",), cp=cands.CpTable(crop), hc_cell="CP-R1", hc_tau=0.9), [])  # age 11

    def test_hc_types_need_a_cell(self) -> None:
        run, _, _ = self.hc_run()
        with self.assertRaises(cands.P2CandidatesError):
            generate(run, types=("hc_m",))

    def test_hc_s_after_a_reactivation(self) -> None:
        run = Run()
        (e,) = run.commit("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
        run.commit("f2", [("RETRACT", e)])
        run.commit("f3", [("REACTIVATE", frag("fragment:0003", Y, 4.0), BOWL, e)])
        rows = generate(run, types=("hc_s",), hc_cell="FP-R1", hc_tau=0.6)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["parts"], [[run.key("f1", "fragment:0001")], [run.key("f3", "fragment:0003")]])
        self.assertEqual(rows[0]["features"]["is_hc_s"], 1.0)
        self.assertEqual(generate(run, types=("hc_s",), hc_cell="FP-R1", hc_tau=-0.5), [])

    def test_hc_s_window_includes_the_tenth_tick(self) -> None:
        # ruling of 2026-12-07 (review item 9): tick - reactivation <= 10, as the HC-M age, so a REACTIVATE at a
        # repair tick is still checked at the repair tick ten ticks later
        run = Run()
        (e,) = run.commit("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
        run.commit("f2", [("RETRACT", e)])
        run.commit("f3", [("REACTIVATE", frag("fragment:0003", Y, 4.0), BOWL, e)])
        reactivated = int(run.memory["tick"])
        n = 4
        while int(run.memory["tick"]) < reactivated + 10:
            run.commit(f"f{n}", [])
            n += 1
        self.assertEqual(int(run.memory["tick"]) - reactivated, 10)
        self.assertEqual(len(generate(run, types=("hc_s",), hc_cell="FP-R1", hc_tau=0.6)), 1)
        run.commit(f"f{n}", [])
        self.assertEqual(generate(run, types=("hc_s",), hc_cell="FP-R1", hc_tau=0.6), [])

    def test_runaway_guard(self) -> None:
        run = Run()
        for n in range(1, 6):
            run.commit(f"f{n}", [("BIRTH", frag(f"fragment:{n:04d}", X, 0.01 * n), MUG)])
        saved = cands.RUNAWAY_CANDIDATES
        try:
            cands.RUNAWAY_CANDIDATES = 3
            with self.assertRaisesRegex(cands.P2CandidatesError, "runaway_candidates"):
                generate(run, types=("merge",))
        finally:
            cands.RUNAWAY_CANDIDATES = saved


class Seal(unittest.TestCase):
    def test_chain_verifies_and_detects_a_change(self) -> None:
        rows = [{"candidate_id": "10|split|e|s3", "type": "split"}]
        first = cands.seal_rows(None, 10, rows)
        second = cands.seal_rows(first["seal"], 20, [])
        written = [{**first, "candidates": rows}, {**second, "candidates": []}]
        cands.verify_chain(written)
        written[0]["candidates"] = [{"candidate_id": "10|split|e|s1", "type": "split"}]
        with self.assertRaises(cands.P2CandidatesError):
            cands.verify_chain(written)


class Protocol(unittest.TestCase):
    def test_protocol_file_matches(self) -> None:
        protocol = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_03b_protocol.json").read_text(encoding="utf-8"))
        cands.validate_protocol(protocol)
        for name, spec in cands.HEAD_SETS.items():
            for head in ("split", "merge"):
                self.assertTrue(set(spec[head]) <= set(cands.FEATURES[head]))
        self.assertFalse(set(cands.HEAD_SETS["B1"]["split"]) & cands.C_FEATURES)


if __name__ == "__main__":
    unittest.main()
