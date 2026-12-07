"""Tests of the P2-03a-P small-only entity breakdown (``identity_revision.p2_03p_breakdown``) and its entries."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ops" / "p2"))

from identity_revision import p2_03p_breakdown as bd  # noqa: E402


def entity(entity_id: str, state: str, *keys: str) -> dict:
    return {"entity_id": entity_id, "state": state,
            "evidence": [{"frame_digest": k.split("|")[0], "fragment_id": k.split("|")[1]} for k in keys]}


class ClassesTest(unittest.TestCase):
    def setUp(self) -> None:
        # large records: e1 Mug|1; small-only: e2 dup of Mug|1 (large), e3 Pen|1 sole below floor, e4 Book|1 sole above
        # floor, e5 and e6 Cup|1 both small-only, e7 mixed, e8 unlabelled, e9 structural
        self.memory = {"entities": [
            entity("e1", "active", "d1|L1", "d2|L2"),
            entity("e2", "dormant", "d3|s1"),
            entity("e3", "active", "d4|s2", "d5|s3"),
            entity("e4", "dormant", "d6|s4"),
            entity("e5", "dormant", "d7|s5"),
            entity("e6", "active", "d8|s6"),
            entity("e7", "dormant", "d9|s7", "d9|s8"),
            entity("e8", "dormant", "d10|s9"),
            entity("e9", "dormant", "d11|s10"),
        ]}
        self.labels = {"d1|L1": "Mug|1", "d2|L2": "Mug|1", "d3|s1": "Mug|1", "d4|s2": "Pen|1", "d5|s3": "Pen|1",
                       "d6|s4": "Book|1", "d7|s5": "Cup|1", "d8|s6": "Cup|1", "d9|s7": "Pen|1", "d9|s8": "Book|1",
                       "d10|s9": None, "d11|s10": "wall|3"}
        self.small = {k for k in self.labels if "|s" in k}
        self.visibility = {"Mug|1": 900, "Pen|1": 150, "Book|1": 400, "Cup|1": 120, "wall|3": 5000}

    def test_classes(self) -> None:
        rows = bd.entity_rows(self.memory, self.labels, small_keys=self.small)
        self.assertFalse(rows["e1"]["small_only"])
        classes = bd.classify(rows, max_visibility=self.visibility)
        self.assertEqual(classes, {"e2": "duplicate_of_large", "e3": "sole_below_floor", "e4": "sole_above_floor",
                                   "e5": "duplicate_of_small", "e6": "duplicate_of_small", "e7": "mixed",
                                   "e8": "no_label", "e9": "structural"})

    def test_missing_visibility_counts_below_floor(self) -> None:
        rows = bd.entity_rows(self.memory, self.labels, small_keys=self.small)
        classes = bd.classify(rows, max_visibility={})
        self.assertEqual(classes["e4"], "sole_below_floor")

    def test_intruders(self) -> None:
        memory = {"entities": [entity("a", "active", "d1|L1", "d2|L2", "d3|s1", "d4|s2", "d5|L3")]}
        labels = {"d1|L1": "Mug|1", "d2|L2": "Mug|1", "d3|s1": "Pen|1", "d4|s2": "Mug|1", "d5|L3": "Book|1"}
        rows = bd.entity_rows(memory, labels, small_keys={"d3|s1", "d4|s2"})
        self.assertEqual(bd.intruders(rows, labels, small_keys={"d3|s1", "d4|s2"}),
                         {"small_agree": 1, "small_intruder": 1, "large_agree": 2, "large_intruder": 1})

    def test_episode_and_merge(self) -> None:
        dump = {"memory": self.memory, "labels": self.labels, "small_keys": sorted(self.small),
                "max_visibility": self.visibility}
        block = bd.episode_breakdown(dump, reference_majorities={"Book|1"})
        self.assertEqual(block["small_only"], 8)
        self.assertEqual(block["tables"]["class"]["duplicate_of_small"], 2)
        self.assertEqual(block["tables"]["class_state"]["duplicate_of_large|dormant"], 1)
        self.assertEqual(block["tables"]["class_type"]["sole_below_floor|Pen"], 1)
        self.assertEqual(block["tables"]["class_size"]["sole_below_floor|128_195"], 1)
        self.assertEqual(block["sole_above_floor_reference"], {"reference_holds_record": 1})
        merged = bd.merge({"b": block, "a": block})
        self.assertEqual(merged["small_only"], 16)
        self.assertEqual(merged["class"]["mixed"], 2)
        self.assertEqual(merged["intruders"]["small_agree"], 2 * block["intruders"]["small_agree"])

    def test_majorities(self) -> None:
        dump = {"memory": self.memory, "labels": self.labels, "small_keys": sorted(self.small), "max_visibility": {}}
        self.assertEqual(bd.majorities(dump), {"Mug|1", "Pen|1", "Book|1", "Cup|1"})


class JobTest(unittest.TestCase):
    def test_spec_changes_only_three_fields(self) -> None:
        import p2_03p_breakdown_job as job

        pilot = {"kind": "audit", "arm": "MS-P", "episode_id": "ep", "seed": 7, "out": "/pilot/x", "job_id": "audit/x",
                 "our_commit": "e6a1bea", "inputs": {"a": 1}}
        spec = job.breakdown_spec(pilot, out=Path("/new/x"), commit="abc")
        self.assertEqual({k for k in pilot if pilot[k] != spec[k]}, {"out", "job_id", "our_commit"})
        self.assertEqual(spec["job_id"], "breakdown/MS-P/ep/s7")
        with self.assertRaises(RuntimeError):
            job.breakdown_spec({**pilot, "kind": "pass"}, out=Path("/new"), commit="abc")

    def test_slim_dump_keeps_only_memory_keys(self) -> None:
        import p2_03p_breakdown_job as job

        memory = {"memory_digest": "m", "entities": [
            {"entity_id": 1, "state": "active", "extra": 1, "evidence": [{"frame_digest": "d", "fragment_id": "f", "x": 2}]}]}
        dump = job.slim_dump(memory, {"d|f": "Mug|1", "d|g": "Pen|1"}, {"d|f", "d|g"}, {"Mug|1": 300})
        self.assertEqual(dump["labels"], {"d|f": "Mug|1"})
        self.assertEqual(dump["small_keys"], ["d|f"])
        self.assertEqual(dump["memory"]["entities"][0],
                         {"entity_id": "1", "state": "active", "evidence": [{"frame_digest": "d", "fragment_id": "f"}]})


class EntryTest(unittest.TestCase):
    def test_pilot_jobs_refuses_incomplete_pilot(self) -> None:
        import p2_03p_breakdown as entry

        with tempfile.TemporaryDirectory() as tmp:
            pilot = Path(tmp)
            for arm in entry.ARMS:
                for n in range(entry.EPISODES):
                    d = pilot / "audits" / arm / "frozen" / f"ep{n:02d}" / "s7"
                    d.mkdir(parents=True)
                    (d / "receipt.json").write_text(json.dumps({"status": "succeeded"}), encoding="utf-8")
                    (d / "job_spec.json").write_text(json.dumps({"frames": 100 + n}), encoding="utf-8")
            jobs = entry.pilot_jobs(pilot)
            self.assertEqual(len(jobs), 40)
            (pilot / "audits" / "F-P" / "frozen" / "ep03" / "s7" / "receipt.json").write_text(
                json.dumps({"status": "failed"}), encoding="utf-8")
            with self.assertRaises(entry.common.EntryRefusal):
                entry.pilot_jobs(pilot)


if __name__ == "__main__":
    unittest.main()
