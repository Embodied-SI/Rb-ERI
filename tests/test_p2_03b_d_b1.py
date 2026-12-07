"""D-B1 diagnosis (``identity_revision.p2_03b_d_b1`` and ``ops/p2/p2_03b_d_b1.py``) on a hand-written T-B1 job.

The job: five frames, repair ticks 3 and 5, instances MUG, BOWL, CUP.  Expected classes and counts are worked out by
hand in the comments of ``job_files``.  CPU only; the entry tests use a temporary directory and the repository's Git
history (the guard reads blobs of 5d5da89).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from identity_revision import p2_02_errors as errors  # noqa: E402
from identity_revision import p2_03b_d_b1 as d_b1  # noqa: E402
from identity_revision import p2_03b_report as report  # noqa: E402
from identity_revision import p2_03b_teacher as teacher  # noqa: E402

MUG, BOWL, CUP = "Mug|surface|2|4", "Bowl|surface|3|1", "Cup|surface|5|2"


def digest(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def k(tick: int, fid: str) -> str:
    return errors.evidence_key(digest(f"f{tick}"), fid)


def op(atom: str, entity: str, fid: str) -> dict:
    return {"atom": atom, "entity_id": entity, "fragment_id": fid, "composite": None, "decision_basis": None}


def log_record(tick: int, ops: list) -> dict:
    return {"transaction_id": f"tx{tick}", "tick": tick, "frame_digest": digest(f"f{tick}"), "operations": ops,
            "post_maintenance": {"dormancy": [], "dedup": []}}


LABELS = {k(1, "a"): MUG, k(1, "b"): BOWL, k(1, "c"): CUP, k(1, "e"): BOWL, k(1, "f"): MUG,
          k(2, "a"): BOWL, k(2, "b"): BOWL, k(2, "c"): MUG, k(2, "d"): CUP, k(2, "e"): CUP, k(2, "f"): BOWL,
          k(3, "a"): MUG, k(3, "b"): CUP, k(3, "f"): BOWL,
          k(4, "g"): BOWL, k(4, "h"): MUG, k(4, "i"): BOWL, k(4, "k"): MUG,
          k(5, "j"): BOWL}


def split_row(cid: str, record: str, parts: list) -> dict:
    return {"candidate_id": cid, "type": "split", "records": [record], "symptoms": ["s3"], "parts": parts}


def merge_row(cid: str, older: str, younger: str) -> dict:
    return {"candidate_id": cid, "type": "merge", "records": [older, younger], "symptoms": ["never_together"]}


def recall(split_needed: int, excluded: int, merge_needed: int, merge_offered: int, merge_positive: int) -> dict:
    return {"B1": {"split_needed": split_needed, "split_recall_miss_excluded_shared_key": excluded,
                   "merge_needed": merge_needed, "merge_offered": merge_offered, "merge_offered_positive": merge_positive}}


def job_files() -> tuple[dict, list, list, list]:
    """Ledger at tick 3 (before edits):
    e1 MUG,BOWL,MUG (conflated, majority MUG)   e2 BOWL,BOWL   e4 CUP (BIRTH at 3, recall e3)
    e3 CUP,MUG,CUP (conflated, majority CUP, two fragments in frame 2)
    e5 BOWL,CUP (conflated, no majority)        e6 MUG,BOWL,BOWL (conflated, majority BOWL)
    Rows: e1 two negative splits (best places 1 of 3) -> class 2; e3 a positive complete split, executed -> 4;
    e5 none, not shared, no same-frame pair -> 0; e6 a positive split, not executed -> 3; merge e3+e4 positive, not
    executed (e3 is split this tick).  Merge groups: CUP e3<e4, BOWL e2<e6: needed 2, offered 1, positive 1.

    Tick 4: s2 (MUG successor of e3) binds BOWL; e3 is bound again (revived) with MUG and BOWL; e5 binds MUG.
    Ledger at tick 5: e1 conflated, no rows -> 0; e3 revived, closed ID -> 1b; s2 conflated, shares e3's evidence ->
    1a; e5 BOWL,CUP,MUG split {BOWL}|{CUP,MUG} executed -> 5 (1 of 3 placed); e6 split complete -> 4; merge s1+e4
    executed.  Split needed 4 (e1, e5, e6, s2), excluded 1 (s2).  Merge groups: BOWL e2<e6, CUP s1<e4: needed 2.
    """

    log = [
        log_record(1, [op("BIRTH", "e1", "a"), op("BIRTH", "e2", "b"), op("BIRTH", "e3", "c"), op("BIRTH", "e5", "e"),
                       op("BIRTH", "e6", "f")]),
        log_record(2, [op("BIND", "e1", "a"), op("BIND", "e2", "b"), op("BIND", "e3", "c"), op("BIND", "e3", "d"),
                       op("BIND", "e5", "e"), op("BIND", "e6", "f")]),
        log_record(3, [op("BIND", "e1", "a"), op("BIRTH", "e4", "b"), op("BIND", "e6", "f")]),
        log_record(4, [op("BIND", "s2", "g"), op("BIND", "e3", "h"), op("BIND", "e3", "i"), op("BIND", "e5", "k")]),
        log_record(5, [op("BIND", "e2", "j")]),
    ]
    rows3 = [split_row("3|e1|a", "e1", [[k(1, "a"), k(2, "a")], [k(3, "a")]]),
             split_row("3|e1|b", "e1", [[k(1, "a")], [k(2, "a"), k(3, "a")]]),
             split_row("3|e3", "e3", [[k(1, "c"), k(2, "d")], [k(2, "c")]]),
             split_row("3|e6", "e6", [[k(1, "f")], [k(2, "f"), k(3, "f")]]),
             merge_row("3|m", "e3", "e4")]
    rows5 = [split_row("5|e5", "e5", [[k(1, "e")], [k(2, "e"), k(4, "k")]]),
             split_row("5|e6", "e6", [[k(1, "f")], [k(2, "f"), k(3, "f")]]),
             merge_row("5|m", "s1", "e4")]

    def labelled(rows: list) -> dict:
        out = {}
        for row in rows:
            if row["type"] == "split":
                out[row["candidate_id"]] = teacher.split_label(row["parts"], LABELS)
            else:
                out[row["candidate_id"]] = {"positive": True, "older_majority": CUP, "younger_majority": CUP}
        return out

    candidates = [{"tick": 3, "seal": "s3", "candidates": rows3}, {"tick": 5, "seal": "s5", "candidates": rows5}]
    labels = [{"tick": 3, "seal": "s3", "labels": labelled(rows3), "recall_miss": recall(4, 0, 2, 1, 1)},
              {"tick": 5, "seal": "s5", "labels": labelled(rows5), "recall_miss": recall(4, 1, 2, 1, 1)}]
    decisions = [{"tick": 3, "seal": "s3", "accepted": ["3|e3", "3|e6", "3|m"], "executed": ["3|e3"], "probabilities": {}},
                 {"tick": 5, "seal": "s5", "accepted": ["5|e5", "5|e6", "5|m"], "executed": ["5|e5", "5|e6", "5|m"],
                  "probabilities": {}}]
    edits = {"3": [{"kind": "split", "closed": "e3", "successors": {"s1": [k(1, "c"), k(2, "d")], "s2": [k(2, "c")]}}],
             "5": [{"kind": "split", "closed": "e5", "successors": {"t1": [k(1, "e")], "t2": [k(2, "e"), k(4, "k")]}},
                   {"kind": "split", "closed": "e6", "successors": {"u1": [k(1, "f")], "u2": [k(2, "f"), k(3, "f")]}},
                   {"kind": "merge", "canonical": "s1", "sources": ["e4"]}]}
    history = {"transaction_log": log, "labels": LABELS, "recall_births": {"3": {"b": ["e3"]}},
               "oracle_edits_by_tick": edits}
    return history, candidates, labels, decisions


def classes(tick: dict) -> dict:
    return {entry["record"]: entry["class"] for entry in tick["records"]}


class ClassifyJobTest(unittest.TestCase):
    def setUp(self) -> None:
        self.reading = d_b1.classify_job(*job_files(), s1_mode="all_pairs")

    def test_classes_per_tick(self) -> None:
        t3, t5 = self.reading["ticks"]
        self.assertEqual(classes(t3), {"e1": "2", "e3": "4", "e5": "0", "e6": "3"})
        self.assertEqual(classes(t5), {"e1": "0", "e3": "1b", "e5": "5", "e6": "4", "s2": "1a"})
        e1 = next(e for e in t3["records"] if e["record"] == "e1")
        self.assertAlmostEqual(e1["best_share"], 1 / 3)
        self.assertEqual(e1["candidates"], 2)
        self.assertEqual(self.reading["mismatches"], [])
        self.assertEqual(self.reading["anomalies"], [])

    def test_merge_side_and_cascade(self) -> None:
        t3, t5 = self.reading["ticks"]
        self.assertEqual(t3["merge"], {"needed": 2, "offered": 1, "offered_positive": 1, "executed": 0,
                                       "positive_not_executed": 1, "executed_all": 0})
        self.assertEqual(t5["merge"], {"needed": 2, "offered": 1, "offered_positive": 1, "executed": 1,
                                       "positive_not_executed": 0, "executed_all": 1})
        # tick 3: e1 (BOWL behind MUG), e5 (BOWL and CUP, no majority), e6 (MUG behind BOWL); e3 is split
        self.assertEqual(sorted((c["record"], c["instance"]) for c in t3["cascade"]),
                         [("e1", BOWL), ("e5", BOWL), ("e5", CUP), ("e6", MUG)])
        # tick 5: e1 (BOWL), e3 revived (BOWL, MUG), s2 (BOWL, MUG); e5 and e6 are split
        self.assertEqual(sorted((c["record"], c["instance"]) for c in t5["cascade"]),
                         [("e1", BOWL), ("e3", BOWL), ("e3", MUG), ("s2", BOWL), ("s2", MUG)])

    def test_loss_check_and_end(self) -> None:
        losses = {(row["tick"], row["record"]): (row["class"], row["placed"], row["retained"]) for row in self.reading["losses"]}
        # e3's split placed 3; its MUG key now sits in s2 (MUG, BOWL: no majority), the CUP keys in s1 (+ e4)
        self.assertEqual(losses, {(3, "e3"): ("4", 3, 2), (5, "e5"): ("5", 1, 1), (5, "e6"): ("4", 3, 3)})
        end = {row["record"]: row["last_class"] for row in self.reading["end"]}
        self.assertEqual(end, {"e1": "0", "e3": "1b", "s2": "1a", "t2": "unread"})

    def test_first_gated_journal_and_rates(self) -> None:
        rows = {row["record"]: row for row in self.reading["per_record"]}
        self.assertEqual((rows["e5"]["first_class"], rows["e5"]["first_offered_tick"], rows["e5"]["split_tick"]), ("0", 5, 5))
        self.assertEqual((rows["e6"]["first_class"], rows["e6"]["split_tick"], rows["e6"]["last_class"]), ("3", 5, "4"))
        self.assertEqual(rows["s2"]["first_class"], "1a")
        self.assertEqual(self.reading["journal"], {"splits": 3, "split_successors": 6, "merges": 1, "merges_with_successor": 1,
                                                   "share_of_merges_with_successor": 1.0})
        self.assertEqual(self.reading["positive_rates"]["split"], {"labelled": 6, "positive": 4, "rate": 4 / 6})
        self.assertEqual(self.reading["positive_rates"]["merge"]["positive"], 2)

    def test_summary(self) -> None:
        summary = d_b1.summarise({"ep-a": self.reading})
        self.assertEqual({c: v["record_ticks"] for c, v in summary["classes"].items()},
                         {"0": 2, "1a": 1, "1b": 1, "1c": 0, "2": 1, "3": 1, "4": 2, "5": 1})
        self.assertEqual(summary["first_gated"]["delay_ticks"], {"n": 3, "median": 2, "min": 0, "max": 2})
        self.assertEqual(summary["loss_check"]["placed:4"], 6)
        self.assertEqual(summary["loss_check"]["retained:4"], 5)
        self.assertEqual(summary["cascade"]["record_instance_ticks"], 9)
        self.assertEqual(summary["cascade"]["distinct_record_instances"], 8)
        self.assertTrue(summary["consistency"]["passed"])

    def test_stored_recall_miss_mismatch_is_reported(self) -> None:
        history, candidates, labels, decisions = job_files()
        labels[1]["recall_miss"]["B1"]["split_recall_miss_excluded_shared_key"] = 0
        reading = d_b1.classify_job(history, candidates, labels, decisions, s1_mode="all_pairs")
        self.assertEqual(reading["mismatches"], [{"tick": 5, "field": "split_recall_miss_excluded_shared_key",
                                                  "stored": 0, "found": 1}])
        self.assertFalse(d_b1.summarise({"ep-a": reading})["consistency"]["passed"])

    def test_executed_count_differs_from_edits(self) -> None:
        history, candidates, labels, decisions = job_files()
        decisions[1]["executed"] = ["5|e5", "5|e6"]  # the merge edit is in the history but not executed
        reading = d_b1.classify_job(history, candidates, labels, decisions, s1_mode="all_pairs")
        self.assertIn({"tick": 5, "field": "executed_merge", "stored": 1, "found": 0}, reading["mismatches"])


class ReadTickTest(unittest.TestCase):
    """Class 1c: a same-frame pair without a candidate (tick 2: e1, e5 and e6 conflated without one; e3 with one)."""

    def ledger(self) -> errors.IdentityLedger:
        history = job_files()[0]
        ledger = errors.IdentityLedger(LABELS)
        for record in history["transaction_log"][:2]:
            ledger.apply_log_record(record, recall=None)
        return ledger

    def test_s1_mode(self) -> None:
        empty = {"labels": {}, "recall_miss": recall(4, 0, 0, 0, 0)}
        for mode, anomalies in (("apart_only", 0), ("all_pairs", 1)):
            out = d_b1.read_tick(self.ledger(), tick=2, rows=[], labelled=empty, executed=[], closed=[], s1_mode=mode,
                                 labels=LABELS)
            self.assertEqual(classes(out), {"e1": "0", "e3": "1c", "e5": "0", "e6": "0"})
            self.assertEqual(len(out["anomalies"]), anomalies)
            self.assertEqual(out["mismatches"], [])


class HeadlineTest(unittest.TestCase):
    def test_comparisons(self) -> None:
        rows = []
        for n in range(6):
            for arm, value in (("frozen", 0.50), ("OG", 0.60), ("T_B1", 0.52)):
                metrics = {name: None for name in report.METRICS}
                metrics.update({"idf1": value + 0.01 * n, "node_f1": value})
                rows.append({"arm": arm, "front_end": "instance", "episode_id": f"house-{n}", "seed": 7, "metrics": metrics})
        out = d_b1.headline(rows)
        self.assertEqual(sorted(out), sorted(f"{a}-{c}:{m}" for a, c in d_b1.COMPARISONS for m in d_b1.HEADLINE_METRICS))
        self.assertEqual(out["OG-frozen:idf1"]["metric"], "idf1")
        with self.assertRaises(d_b1.P2DiagnosisError):
            d_b1.headline([r for r in rows if r["arm"] != "OG"])


class EntryTest(unittest.TestCase):
    def setUp(self) -> None:
        import p2_03b_d_b1 as entry

        self.entry = entry
        self.config = entry.load_config()

    def test_guard_passes_at_head_and_refuses_a_changed_file(self) -> None:
        body = self.entry.guard(self.config)
        self.assertTrue(all(row["same"] for row in body["files"]))
        changed = {**self.config, "og": {**self.config["og"], "guard_files": ["src/identity_revision/p2_03_rule.py"]}}
        with self.assertRaises(self.entry.common.EntryRefusal):
            self.entry.guard(changed)

    def test_og_jobs(self) -> None:
        protocol = self.entry.replay.load_protocol()
        readings = [dict(r) for r in protocol["readings"]]
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(data_root=str(Path(tmp) / "data"), out=str(Path(tmp) / "out"),
                                      frozen_root=str(Path(tmp) / "frozen"))
            jobs = self.entry.og_jobs(self.config, protocol, args, "abc")
            self.assertEqual(len(jobs), 60)
            self.assertEqual({(j["variant"], j["seed"], j["reading"], j["stage"], j["open_loop"], j["e2_required"]) for j in jobs},
                             {("OG", 7, "p2_dev/instance", "oracle", False, False)})
            self.assertTrue(all(Path(j["out"]).is_relative_to(Path(tmp) / "out" / "d_b1" / "og" / "jobs" / "p2_dev") for j in jobs))
            self.assertEqual(protocol["readings"], readings)  # the loaded protocol is not changed

    def test_read_on_fake_jobs(self) -> None:
        history, candidates, labels, decisions = job_files()
        common = self.entry.common
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            common.write_json(out / "steps" / "checks_b1.json", {"initialisation": {"chosen": "b"}})
            for episode in ("ep-a", "ep-b"):
                job = out / "jobs" / "ceilings" / "sam2" / "p2_dev" / episode / "s7" / "T_B1-b"
                for name, value in (("history.json.gz", history), ("candidates.json.gz", candidates),
                                    ("labels.json.gz", labels), ("decisions.json.gz", decisions)):
                    common.write_json_gz(job / name, value)
                common.write_json(job / "job_spec.json", {"s1_mode": "apart_only", "initialisation": "b", "arm": "T_B1"})
                common.write_json(job / "receipt.json", {"status": "succeeded", "outputs": {}})
            argv = ["read", "--front-end", "sam2", "--out", str(out), "--data-root", str(Path(tmp) / "data"),
                    "--allow-dirty", "--workers", "2"]
            with mock.patch.object(self.entry.stage, "episodes", return_value={"ep-a": 5, "ep-b": 5}):
                code = self.entry.main(argv)
            self.assertEqual(code, 0)
            step = common.load_json(out / "steps" / "d_b1_sam2.json")
            self.assertEqual(step["failed"], [])
            self.assertEqual(step["jobs"]["s1_mode"], "apart_only")
            self.assertEqual(step["summary"]["episodes"], 2)
            self.assertEqual(step["summary"]["classes"]["4"]["record_ticks"], 4)
            self.assertIsNone(step["headline"])
            self.assertTrue((out / "d_b1" / "sam2" / "ep-a.json.gz").is_file())


if __name__ == "__main__":
    unittest.main()
