"""The cause table and the strata of P2-03c-2 (``identity_revision.p2_03c_causes``) on hand-written histories.

Each test builds a short transaction log with executed edits and states by hand which fragments are misplaced at the
end and why.  CPU only.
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
from identity_revision import p2_03c_causes as causes  # noqa: E402

MUG, MUG2, BOWL = "Mug|surface|2|4", "Mug|surface|9|9", "Bowl|surface|3|1"
PART0, PART1 = "Dresser|1|2|3___0", "Dresser|1|2|3___1"


def digest(tick: int) -> str:
    return hashlib.sha256(f"f{tick}".encode("utf-8")).hexdigest()


def k(tick: int, fid: str) -> str:
    return errors.evidence_key(digest(tick), fid)


def op(atom: str, entity: str, fid: str) -> dict:
    return {"atom": atom, "entity_id": entity, "fragment_id": fid, "composite": None, "decision_basis": None}


def log_record(tick: int, ops: list, folds: list | None = None) -> dict:
    dedup = [{"canonical_entity_id": a, "folded_entity_id": b} for a, b in folds or []]
    return {"transaction_id": f"tx{tick}", "tick": tick, "frame_digest": digest(tick), "operations": ops,
            "post_maintenance": {"dormancy": [], "dedup": dedup}}


def history(labels: dict, log: list, edits: dict | None = None) -> dict:
    totals: dict = {}
    for label in labels.values():
        if label is not None:
            totals[label] = totals.get(label, 0) + 1
    return {"labels": labels, "totals": totals, "transaction_log": log, "recall_births": {},
            "oracle_edits_by_tick": {str(t): v for t, v in (edits or {}).items()}}


def split(closed: str, successors: dict) -> dict:
    return {"kind": "split", "closed": closed, "successors": successors}


def merge(canonical: str, *sources: str) -> dict:
    return {"kind": "merge", "canonical": canonical, "sources": list(sources)}


def nonzero(block: dict) -> dict:
    return {name: count for name, count in block.items() if count}


def refold_history() -> dict:
    """The example of the module docstring.  r: mug at ticks 1 to 3; q: bowl at ticks 1 and 2, folded into r at tick 3.
    Tick 3 SPLIT of r: s1 {mug1, mug2, bowl1}, s2 {mug3, bowl2}.  Tick 4: the deduplication folds s2 into s1."""

    labels = {k(1, "a"): MUG, k(2, "a"): MUG, k(3, "a"): MUG, k(1, "b"): BOWL, k(2, "b"): BOWL, k(4, "c"): MUG2}
    log = [log_record(1, [op("BIRTH", "r", "a"), op("BIRTH", "q", "b")]),
           log_record(2, [op("BIND", "r", "a"), op("BIND", "q", "b")]),
           log_record(3, [op("BIND", "r", "a")], folds=[("r", "q")]),
           log_record(4, [op("BIRTH", "u", "c")], folds=[("s1", "s2")])]
    edits = {3: [split("r", {"s1": [k(1, "a"), k(2, "a"), k(1, "b")], "s2": [k(3, "a"), k(2, "b")]})]}
    return history(labels, log, edits)


class Core(unittest.TestCase):
    def test_strata(self) -> None:
        self.assertEqual(causes.stratum_of(PART0, PART1), "same_object")
        self.assertEqual(causes.stratum_of(MUG, MUG2), "same_type")
        self.assertEqual(causes.stratum_of(MUG, BOWL), "other_type")
        self.assertEqual(causes.stratum_of(None, BOWL), "no_majority")

    def test_a_deduplication_fold_brings_fold_other(self) -> None:
        full = refold_history()
        before = history(full["labels"], full["transaction_log"][:3])       # no edit: r holds mug x3 and bowl x2
        reading = causes.read_job(before)
        self.assertEqual((reading["in_scope"], reading["misplaced"], reading["fragmented"]), (5, 2, 0))
        self.assertEqual(nonzero(reading["causes"]), {"fold_other": 2})
        self.assertEqual(nonzero(reading["strata"]), {"other_type": 2})
        self.assertEqual(reading["executed"], {"split": 0, "merge": 0})
        self.assertEqual(reading["idf1_counts"], {"idtp": 3, "committed": 5, "labelled": 6})   # the mug2 key is not held yet

    def test_a_partial_split_leaves_split_residual_and_a_record_without_majority(self) -> None:
        full = refold_history()
        reading = causes.read_job(history(full["labels"], full["transaction_log"][:3], {3: full["oracle_edits_by_tick"]["3"]}))
        # s1 {mug, mug, bowl}: one bowl misplaced; s2 {mug, bowl}: no majority, both misplaced
        self.assertEqual((reading["misplaced"], reading["executed"]), (3, {"split": 1, "merge": 0}))
        self.assertEqual(nonzero(reading["causes"]), {"split_residual": 3})
        self.assertEqual(nonzero(reading["strata"]), {"other_type": 1, "no_majority": 2})
        self.assertEqual(reading["cause_by_stratum"]["split_residual"]["no_majority"], 2)

    def test_successors_folded_back_are_refold(self) -> None:
        reading = causes.read_job(refold_history())
        # s1 holds mug x3 and bowl x2 again, home s1: the bowl of s1 is split_residual, the bowl that came with s2 refold
        self.assertEqual((reading["in_scope"], reading["misplaced"]), (6, 2))
        self.assertEqual(nonzero(reading["causes"]), {"split_residual": 1, "refold": 1})
        self.assertEqual(reading["fragmented"], 0)

    def test_wrong_bind_reads_the_record_before_the_tick(self) -> None:
        labels = {k(1, "a"): MUG, k(2, "a"): MUG, k(3, "a"): MUG2, k(1, "b"): PART0, k(2, "b"): PART1, k(3, "b"): PART0}
        log = [log_record(1, [op("BIRTH", "r", "a"), op("BIRTH", "d", "b")]),
               log_record(2, [op("BIND", "r", "a"), op("BIND", "d", "b")]),     # d had majority PART0: PART1 is wrong
               log_record(3, [op("REACTIVATE", "r", "a"), op("BIND", "d", "b")])]
        reading = causes.read_job(history(labels, log))
        self.assertEqual(reading["misplaced"], 2)
        self.assertEqual(nonzero(reading["causes"]), {"wrong_bind": 2})
        self.assertEqual(nonzero(reading["strata"]), {"same_type": 1, "same_object": 1})

    def test_a_bind_to_a_record_without_majority_is_other(self) -> None:
        labels = {k(1, "a"): MUG, k(2, "a"): BOWL, k(3, "a"): BOWL}
        log = [log_record(1, [op("BIRTH", "r", "a")]),
               log_record(2, [op("BIND", "r", "a")]),      # wrong at bind (r was mug), later the majority turns to bowl
               log_record(3, [op("BIND", "r", "a")])]      # r had no majority before tick 3
        reading = causes.read_job(history(labels, log))
        self.assertEqual((reading["misplaced"], nonzero(reading["causes"])), (1, {"other": 1}))   # the BIRTH key

    def test_merge_joined_and_merge_carried(self) -> None:
        labels = {k(1, "a"): MUG, k(2, "a"): MUG, k(3, "a"): MUG, k(4, "a"): MUG,
                  k(1, "b"): BOWL, k(2, "b"): BOWL, k(3, "b"): MUG2}
        log = [log_record(1, [op("BIRTH", "c", "a"), op("BIRTH", "s", "b")]),
               log_record(2, [op("BIND", "c", "a"), op("BIND", "s", "b")]),
               log_record(3, [op("BIND", "c", "a"), op("BIND", "s", "b")]),
               log_record(4, [op("BIND", "c", "a")])]
        reading = causes.read_job(history(labels, log, {3: [merge("c", "s")]}))
        # s {bowl, bowl, mug2}: the bowls were in place in s, the mug2 key was not; c ends with mug x4 of 7
        self.assertEqual((reading["misplaced"], reading["executed"]), (3, {"split": 0, "merge": 1}))
        self.assertEqual(nonzero(reading["causes"]), {"merge_joined": 2, "merge_carried": 1})

    def test_fragmented_counts_in_place_fragments_outside_the_largest_carrier(self) -> None:
        labels = {k(1, "a"): MUG, k(2, "a"): MUG, k(1, "b"): MUG, k(2, "b"): BOWL}
        log = [log_record(1, [op("BIRTH", "r", "a"), op("BIRTH", "q", "b")]),
               log_record(2, [op("BIND", "r", "a"), op("BIRTH", "t", "b")])]
        reading = causes.read_job(history(labels, log))
        self.assertEqual((reading["in_scope"], reading["misplaced"], reading["fragmented"]), (4, 0, 1))

    def test_a_split_must_partition_the_record(self) -> None:
        full = refold_history()
        bad = {3: [split("r", {"s1": [k(1, "a")], "s2": [k(3, "a")]})]}
        with self.assertRaises(errors.P2ErrorsError):
            causes.read_job(history(full["labels"], full["transaction_log"][:3], bad))

    def test_pool_sums_and_shares(self) -> None:
        reading = causes.read_job(refold_history())
        pooled = causes.pool({"a": reading, "b": reading})
        self.assertEqual((pooled["episodes"], pooled["in_scope"], pooled["misplaced"]), (2, 12, 4))
        self.assertEqual(pooled["causes"]["refold"], {"fragments": 2, "share_of_misplaced": 0.5, "per_in_scope": 2 / 12})
        self.assertEqual(pooled["strata"]["other_type"]["fragments"], 4)
        self.assertAlmostEqual(pooled["misplaced_share"], 4 / 12)
        self.assertEqual(causes.pool({})["causes"]["refold"]["share_of_misplaced"], None)


if __name__ == "__main__":
    unittest.main()
