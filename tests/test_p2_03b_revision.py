"""P2-03b revision R1 (``identity_revision.p2_03b_revision``): the archived and revivable closure rules, the second
MERGE pass and OG under the archived rule.

The runs use the fake runner of ``test_p2_03b_arms`` (frames committed by the frozen executor, repair every 4 ticks).
Each test states by hand what the registered arm does on the same frames and what the revision changes.  CPU only.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import test_p2_03b_arms as base  # noqa: E402  (FakeRunner, frag, the two instances)
from identity_revision import p2_03b_arms as arms  # noqa: E402
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_03b_d_b1 as d_b1  # noqa: E402
from identity_revision import p2_03b_revision as revision  # noqa: E402

MUG, BOWL, X, Y, frag = base.MUG, base.BOWL, base.X, base.Y, base.frag


class Runner(base.FakeRunner):
    """The fake runner with the observer of a revision variant (``variant=None``: the registered arm)."""

    def __init__(self, arm: str, variant: str | None, **kwargs) -> None:
        super().__init__("observe")
        options = {"arm": arm, "dedup_period": 4, "s1_mode": "all_pairs", "cp": cands.CpTable(), "masks_slot": self.slot,
                   "history_fields": base.HISTORY}
        options.update(kwargs)
        made = arms.ArmObserver(**options) if variant is None else revision.observer({"variant": variant}, **options)
        self.observer = made.bind(self.teacher)

    def entity_of(self, fragment_id: str) -> str:
        (found,) = [str(e["entity_id"]) for e in self.state["memory"]["entities"]
                    if any(item["fragment_id"] == fragment_id for item in e["evidence"])
                    and str(e["entity_id"]) not in self.observer_closed()]
        return found

    def observer_closed(self) -> set[str]:
        return set(getattr(self.observer, "closed", ()))

    def ids(self) -> set[str]:
        return {str(e["entity_id"]) for e in self.state["memory"]["entities"]}

    def analysis(self) -> dict:
        return self.observer.analyse(self.state["memory"]["transaction_log"])

    def sealed(self, tick: int, *, second: bool = False) -> dict:
        (found,) = [entry for entry in self.observer.sealed
                    if entry["tick"] == tick and (entry.get("pass") == 2) == second]
        return found


def split_at_tick_4(run: Runner) -> str:
    """Record e: mug, mug, then bowl, bowl 2 m away; the tick-4 repair splits it (teacher positive, s2 and s3)."""

    return base.conflated_record(run)


def conflate_mug_successor(run: Runner) -> str:
    """After the tick-4 split: two bowl fragments 2 m away are bound to the mug successor (ticks 5 to 8)."""

    mug = run.entity_of("fragment:0001")
    run.frame("f5", [("BIND", frag("fragment:0005", Y, 2.0), BOWL, mug)])
    run.frame("f6", [("BIND", frag("fragment:0006", Y, 2.05), BOWL, mug)])
    run.frame("f7", [])
    run.frame("f8", [])
    return mug


def revive_closed_record(run: Runner, e: str) -> None:
    """After the tick-4 split: the frozen runner reactivates the closed record e with a mug fragment and binds one
    more mug and two bowl fragments to it (ticks 5 to 8)."""

    run.frame("f5", [("REACTIVATE", frag("fragment:0005", X, 0.0), MUG, e)])
    run.frame("f6", [("BIND", frag("fragment:0006", X, 0.05), MUG, e)])
    run.frame("f7", [("BIND", frag("fragment:0007", Y, 2.0), BOWL, e)])
    run.frame("f8", [("BIND", frag("fragment:0008", Y, 2.05), BOWL, e)])


class Archived(unittest.TestCase):
    def test_closed_record_leaves_the_memory_and_is_kept_whole(self) -> None:
        run = Runner("T_B1", "archived")
        e = split_at_tick_4(run)
        self.assertNotIn(e, run.ids())
        self.assertEqual(len(run.ids()), 2)
        kept = run.observer.archive[e]
        self.assertEqual(kept["state"], "retracted")
        self.assertEqual(len(kept["evidence"]), 4)                      # D-021 rule 1: nothing is dropped
        self.assertEqual(kept["versions"][-1]["opened_by"], "retract")
        self.assertIsNone(kept["versions"][-1]["closed_at"])
        analysis = run.analysis()                                       # ledger checked against memory + archive
        self.assertEqual(analysis["conflation"]["records"], 0)
        self.assertEqual(analysis["idf1"]["idf1"], 1.0)
        summary = json.loads(json.dumps(run.observer.summary()))
        self.assertEqual((summary["revision"], summary["closure"], summary["archived_records"]), ("archived", "archived", 1))
        self.assertEqual(summary["excluded_shared_key"], {"split": 0})
        self.assertEqual(summary["executed"], {"split": 1})

    def test_the_runner_cannot_bind_the_archived_record(self) -> None:
        run = Runner("T_B1", "archived")
        e = split_at_tick_4(run)
        with self.assertRaises(Exception):                              # the frozen executor does not know the ID
            run.frame("f5", [("REACTIVATE", frag("fragment:0005", X, 0.0), MUG, e)])

    def test_a_successor_is_a_split_candidate_again(self) -> None:
        # registered arm: the successor shares the closed record's evidence keys, gets no split row (class 1a) and
        # stays conflated; archived: no key is shared, the successor is split at tick 8
        outcomes = {}
        for variant in (None, "archived"):
            run = Runner("T_B1", variant)
            split_at_tick_4(run)
            mug = conflate_mug_successor(run)
            rows = [row for row in run.sealed(8)["candidates"] if row["type"] == "split" and row["records"] == [mug]]
            outcomes[variant] = (len(rows) > 0, run.analysis()["conflation"]["records"])
        self.assertEqual(outcomes[None], (False, 1))
        self.assertEqual(outcomes["archived"], (True, 0))

    def test_second_pass_merges_a_successor_in_the_tick_of_its_split(self) -> None:
        # b: an older bowl record born in frame 1 at 2.0 m.  First pass: (b, e) shares frame 1, no merge row; e is
        # split.  Second pass: (b, bowl successor) is never_together within 1.0 m at cosine 1: sealed, positive, run.
        run = Runner("T_B1", "archived", initialisation="b")
        run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG), ("BIRTH", frag("fragment:0009", Y, 2.0), BOWL)])
        e, b = run.entity_of("fragment:0001"), run.entity_of("fragment:0009")
        run.frame("f2", [("BIND", frag("fragment:0002", X, 0.05), MUG, e)])
        run.frame("f3", [("BIND", frag("fragment:0003", Y, 2.0), BOWL, e)])
        run.frame("f4", [("BIND", frag("fragment:0004", Y, 2.05), BOWL, e)])
        first, second = run.observer.sealed
        self.assertEqual((first["tick"], second["tick"], second.get("pass")), (4, 4, 2))
        self.assertNotIn("pass", first)
        cands.verify_chain(run.observer.sealed)
        self.assertEqual([row["type"] for row in first["candidates"]], ["split"])
        (row,) = second["candidates"]
        self.assertEqual((row["type"], row["records"][0], row["symptoms"]), ("merge", b, ["never_together"]))
        labels, decisions = run.observer.labels_by_tick[4], run.observer.decisions_by_tick[4]
        self.assertEqual(labels["second_pass"]["seal"], second["seal"])
        self.assertTrue(labels["second_pass"]["labels"][row["candidate_id"]]["positive"])
        self.assertEqual(decisions["second_pass"]["executed"], [row["candidate_id"]])
        self.assertEqual([edit["kind"] for edit in run.observer.edits_by_tick[4]], ["split", "merge"])
        self.assertEqual([entry.get("pass") for entry in run.observer.journal], [None, 2])
        mug = run.entity_of("fragment:0001")
        self.assertEqual(run.ids(), {mug, b})                           # the bowl successor was folded into b
        self.assertEqual(len(next(x for x in run.state["memory"]["entities"] if x["entity_id"] == b)["evidence"]), 3)
        self.assertEqual(set(run.state["existence_history"]), {mug, b})
        self.assertEqual(run.state["existence_history"][mug]["matches_since_birth"], 1.0)   # (b): its own two ticks
        analysis = run.analysis()
        self.assertEqual((analysis["conflation"]["records"], analysis["idf1"]["idf1"]), (0, 1.0))
        summary = run.observer.summary()
        self.assertEqual(summary["second_pass"], {"ticks": 1, "candidates": 1, "labelled": {"merge": 1},
                                                  "positives": {"merge": 1}, "executed": {"merge": 1}})
        outputs = json.loads(json.dumps(run.observer.outputs()))
        self.assertEqual([entry.get("pass") for entry in outputs["candidates"]], [None, 2])

    def test_no_second_pass_without_a_split(self) -> None:
        run = Runner("rule", "archived")
        run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
        for n in (2, 3, 4):
            run.frame(f"f{n}", [])
        self.assertEqual(len(run.observer.sealed), 1)
        self.assertEqual(run.observer.summary()["second_pass"]["ticks"], 0)


class Revivable(unittest.TestCase):
    def test_a_revived_record_is_split_again_on_its_own_evidence(self) -> None:
        # registered arm: the revived closed record is never a candidate again (class 1b) and stays conflated.
        # revivable: at tick 8 it is split on the four fragments it owns; the second pass folds the two new successors
        # into the successors of tick 4.
        run = Runner("T_B1", None)
        e = split_at_tick_4(run)
        revive_closed_record(run, e)
        self.assertEqual(run.analysis()["conflation"]["records"], 1)

        run = Runner("T_B1", "revivable")
        e = split_at_tick_4(run)
        self.assertIn(e, run.ids())                                     # the closed record stays in the memory
        mug, bowl = run.entity_of("fragment:0001"), run.entity_of("fragment:0003")
        run.frame("f5", [("REACTIVATE", frag("fragment:0005", X, 0.0), MUG, e)])
        run.frame("f6", [("BIND", frag("fragment:0006", X, 0.05), MUG, e)])
        run.frame("f7", [("BIND", frag("fragment:0007", Y, 2.0), BOWL, e)])
        view = {x["entity_id"]: x for x in run.observer.public(run.state["memory"])["entities"]}
        self.assertEqual([item["fragment_id"] for item in view[e]["evidence"]],
                         ["fragment:0005", "fragment:0006", "fragment:0007"])                # owned since the split
        self.assertEqual(view[e]["descriptor_count"], 3)
        self.assertEqual(view[e]["versions"][0]["opened_at"], 4)                             # chain from the split
        self.assertEqual(len(next(x for x in run.state["memory"]["entities"] if x["entity_id"] == e)["evidence"]), 7)
        self.assertIs(view[mug], next(x for x in run.state["memory"]["entities"] if x["entity_id"] == mug))
        run.frame("f8", [("BIND", frag("fragment:0008", Y, 2.05), BOWL, e)])
        self.assertEqual(run.sealed(4, second=True)["candidates"], [])                       # tick 4: nothing to merge
        first, second = run.sealed(8), run.sealed(8, second=True)
        (split,) = [row for row in first["candidates"] if row["type"] == "split"]
        self.assertEqual(split["records"], [e])
        self.assertEqual(sorted(k.split("|")[1] for part in split["parts"] for k in part),
                         ["fragment:0005", "fragment:0006", "fragment:0007", "fragment:0008"])
        self.assertEqual(second.get("pass"), 2)
        self.assertEqual(sorted(row["records"][0] for row in second["candidates"]), sorted([mug, bowl]))
        self.assertEqual([edit["kind"] for edit in run.observer.edits_by_tick[8]], ["split", "merge", "merge"])
        self.assertEqual(run.ids(), {e, mug, bowl})
        closed = next(x for x in run.state["memory"]["entities"] if x["entity_id"] == e)
        self.assertEqual((closed["state"], len(closed["evidence"])), ("retracted", 8))        # provenance kept
        analysis = run.analysis()                                                             # check_against holds
        self.assertEqual((analysis["conflation"]["records"], analysis["idf1"]["idf1"]), (0, 1.0))
        summary = run.observer.summary()
        self.assertEqual((summary["closure"], summary["revivals"], summary["archived_records"]), ("revivable", 1, 0))
        self.assertEqual(summary["executed"], {"split": 2, "merge": 2})

    def test_a_successor_is_eligible_while_the_closed_record_keeps_its_evidence(self) -> None:
        run = Runner("T_B1", "revivable")
        e = split_at_tick_4(run)
        mug = conflate_mug_successor(run)
        self.assertIn(e, run.ids())
        self.assertTrue(any(row["type"] == "split" and row["records"] == [mug] for row in run.sealed(8)["candidates"]))
        self.assertEqual(run.analysis()["conflation"]["records"], 0)
        self.assertEqual(run.observer.summary()["excluded_shared_key"], {"split": 0})


class Oracle(unittest.TestCase):
    def test_og_archives_the_records_it_closes(self) -> None:
        for initialisation, matches in (("a", 3.0), ("b", 1.0)):
            run = Runner("OG", "archived", initialisation=initialisation)
            e = split_at_tick_4(run)
            self.assertIsInstance(run.observer, revision.ArchivingOracleObserver)
            self.assertNotIn(e, run.ids())
            self.assertEqual(len(run.ids()), 2)
            self.assertEqual(len(run.observer.archive[e]["evidence"]), 4)
            for successor in run.ids():
                self.assertEqual(run.state["existence_history"][successor]["matches_since_birth"], matches)
            analysis = run.analysis()
            self.assertEqual((analysis["conflation"]["records"], analysis["idf1"]["idf1"]), (0, 1.0))
            summary = json.loads(json.dumps(run.observer.summary()))
            self.assertEqual((summary["arm"], summary["archived_records"], summary["counts"]), ("OG", 1, {"splits": 1}))
            self.assertEqual(run.observer.outputs(), {"candidates": [], "labels": [], "decisions": []})
            self.assertEqual(run.observer.journal_summary()["splits"], 1)

    def test_refusals(self) -> None:
        options = {"dedup_period": 4, "s1_mode": "all_pairs", "cp": cands.CpTable(), "masks_slot": {},
                   "history_fields": base.HISTORY}
        with self.assertRaises(revision.P2RevisionError):
            revision.observer({"variant": "revivable"}, arm="OG", **options)
        with self.assertRaises(revision.P2RevisionError):
            revision.observer({"variant": "kept"}, arm="T_B1", **options)
        with self.assertRaises(revision.P2RevisionError):               # the HC arms are not revised
            revision.observer({"variant": "archived"}, arm="T_HC", hc_cell="CP-R1", hc_tau=0.5, **options)


def diagnosis(run: Runner, closure: str) -> dict:
    """The D-B1 reading of the run, from the files the job writes (through JSON, as the reader gets them)."""

    files = json.loads(json.dumps({"history": run.observer.run_inputs(run.state["memory"]["transaction_log"]),
                                   **run.observer.outputs()}))
    return d_b1.classify_job(files["history"], files["candidates"], files["labels"], files["decisions"],
                             s1_mode="all_pairs", closure=closure)


class Diagnosis(unittest.TestCase):
    def test_archived_job_with_a_second_pass(self) -> None:
        run = Runner("T_B1", "archived")
        run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG), ("BIRTH", frag("fragment:0009", Y, 2.0), BOWL)])
        e = run.entity_of("fragment:0001")
        run.frame("f2", [("BIND", frag("fragment:0002", X, 0.05), MUG, e)])
        run.frame("f3", [("BIND", frag("fragment:0003", Y, 2.0), BOWL, e)])
        run.frame("f4", [("BIND", frag("fragment:0004", Y, 2.05), BOWL, e)])
        reading = diagnosis(run, "archived")
        self.assertEqual(reading["mismatches"], [])
        (tick,) = reading["ticks"]
        self.assertEqual([(r["record"], r["class"], r["lineage"]) for r in tick["records"]], [(e, "4", "original")])
        self.assertEqual(tick["second_pass"], {"rows": 1, "positive": 1, "executed": 1})
        self.assertEqual(tick["merge_misses"], {})
        self.assertEqual(reading["splits_per_lineage"], {"lineages": 1, "splits": 1, "max": 1, "histogram": {"1": 1}})
        self.assertEqual(reading["positive_rates"]["merge"], {"labelled": 1, "positive": 1, "rate": 1.0})
        with self.assertRaises(d_b1.P2DiagnosisError):                  # a second pass is not a registered job
            diagnosis(run, "kept")

    def test_lineages_and_repeated_splits(self) -> None:
        # archived: the mug successor is conflated again and split at tick 8 (lineage successor, two splits of e's
        # lineage).  revivable: the revived record is split at tick 8 (lineage revived).
        run = Runner("T_B1", "archived")
        split_at_tick_4(run)
        mug = conflate_mug_successor(run)
        archived = diagnosis(run, "archived")
        self.assertEqual(archived["mismatches"], [])
        self.assertEqual([(r["record"], r["class"], r["lineage"]) for r in archived["ticks"][1]["records"]],
                         [(mug, "4", "successor")])
        self.assertEqual(archived["splits_per_lineage"], {"lineages": 1, "splits": 2, "max": 2, "histogram": {"2": 1}})
        self.assertEqual(archived["revivals"], 0)

        run = Runner("T_B1", "revivable")
        e = split_at_tick_4(run)
        revive_closed_record(run, e)
        revivable = diagnosis(run, "revivable")
        self.assertEqual(revivable["mismatches"], [])
        self.assertEqual([(r["record"], r["class"], r["lineage"]) for r in revivable["ticks"][1]["records"]],
                         [(e, "4", "revived")])
        self.assertEqual(revivable["ticks"][1]["second_pass"], {"rows": 2, "positive": 2, "executed": 2})
        self.assertEqual((revivable["revivals"], revivable["splits_per_lineage"]["max"]), (1, 2))

        summary = d_b1.summarise({"ep-a": archived})["revision"]
        self.assertEqual(summary["closure"], "archived")
        self.assertEqual(summary["lineage"]["successor"]["4"]["record_ticks"], 1)
        self.assertEqual(summary["lineage"]["original"]["4"]["record_ticks"], 1)
        self.assertEqual(summary["splits_per_lineage"], {"lineages": 1, "splits": 2, "max": 2, "histogram": {"2": 1}})
        self.assertEqual(summary["second_pass"]["ticks"], 2)
        self.assertEqual(d_b1.summarise({"ep-a": archived})["classes"]["1a"]["record_ticks"], 0)
        with self.assertRaises(d_b1.P2DiagnosisError):
            d_b1.summarise({"ep-a": archived, "ep-b": revivable})

    def test_registered_job_read_under_a_revised_closure_is_caught(self) -> None:
        # a registered job that left a successor in class 1a: read as archived, the job's own recall_miss (which
        # counted the exclusion) no longer matches, and the reading says so
        run = Runner("T_B1", None)
        split_at_tick_4(run)
        conflate_mug_successor(run)
        self.assertEqual(diagnosis(run, "kept")["mismatches"], [])
        self.assertTrue(diagnosis(run, "archived")["mismatches"])


class Pieces(unittest.TestCase):
    def entity(self, descriptor: list[float], x: float, frames: list[str], *, state: str = "active") -> dict:
        return {"entity_id": f"e{x}", "descriptor_mean": descriptor, "centroid_m": [x, 0.0, 0.0], "state": state,
                "last_seen_tick": 5, "versions": [{"opened_at": 1}],
                "evidence": [{"frame_digest": f, "fragment_id": "a", "tick": 1} for f in frames]}

    def test_merge_condition(self) -> None:
        a = self.entity(X, 0.0, ["f1"])
        self.assertEqual(revision.merge_condition(a, self.entity(Y, 0.1, ["f2"])), "cosine_below_min")
        self.assertEqual(revision.merge_condition(a, self.entity(X, 0.1, ["f1", "f2"])), "shared_frame")
        self.assertEqual(revision.merge_condition(a, self.entity(X, 3.0, ["f2"])), "centroid_beyond_max")
        self.assertEqual(revision.merge_condition(a, self.entity(X, 0.5, ["f2"])), "symptom_present")

    def test_merge_misses_are_reported_by_condition(self) -> None:
        # two mug records 3 m apart, never in one frame: the oracle would merge them, no row offers the pair
        run = Runner("T_B1", "archived")
        run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
        run.frame("f2", [("BIRTH", frag("fragment:0002", X, 3.0), MUG)])
        run.frame("f3", [])
        run.frame("f4", [])
        labels = run.observer.labels_by_tick[4]
        self.assertEqual(labels["recall_miss"]["B1"]["merge_recall_miss"], 1)
        self.assertEqual(labels["merge_misses"], {"centroid_beyond_max": 1})
        self.assertEqual(run.observer.summary()["merge_misses"]["centroid_beyond_max"], 1)

    def test_execute_arguments_of_the_revision(self) -> None:
        run = Runner("observe", None)
        e = split_at_tick_4(run)
        memory = run.state["memory"]
        self.assertNotEqual(arms.transaction_id(memory, arm="T_B1"),
                            arms.transaction_id(memory, arm="T_B1", stage=revision.SECOND_PASS_STAGE))
        (row,) = run.observer.sealed[0]["candidates"]
        keys = [k for part in row["parts"] for k in part]
        with self.assertRaises(arms.P2ArmsError):                       # the parts are not the owned keys
            arms.execute(memory, splits=[row], merges=[], fragments=run.observer.fragments, arm="T_B1", owned={e: keys[:3]})
        with self.assertRaises(arms.P2ArmsError):                       # an owned key the record does not hold
            arms.execute(memory, splits=[row], merges=[], fragments=run.observer.fragments, arm="T_B1",
                         owned={e: [*keys, "0" * 64 + "|fragment:9999"]})
        same = arms.execute(memory, splits=[row], merges=[], fragments=run.observer.fragments, arm="T_B1", owned={e: keys})
        plain = arms.execute(memory, splits=[row], merges=[], fragments=run.observer.fragments, arm="T_B1")
        self.assertEqual(same["memory"]["memory_digest"], plain["memory"]["memory_digest"])

    def test_config_constants(self) -> None:
        path = PROJECT_ROOT / "configs" / "p2" / "p2_03b_revision.json"
        revision.validate_protocol(json.loads(path.read_text(encoding="utf-8")))
        with self.assertRaises(revision.P2RevisionError):
            revision.validate_protocol({"revision": {**revision.protocol_constants(), "gate_variant": "revivable"}})


class LedgerCompaction(unittest.TestCase):
    """``compact_ledger`` (engineering, 2026-12-08): split then re-merge cycles must not double a lineage's lists."""

    A, B, C, D = "Mug|+01.00|+00.90|+00.20", "Bowl|+01.50|+00.90|+00.20", "Cup|+02.00|+00.90|+00.20",         "Plate|+02.50|+00.90|+00.20"

    def cycle(self, compact: bool, rounds: int) -> tuple[object, str]:
        from identity_revision import p2_02_errors as errors

        keys = {f"f{i}|x": label for i, label in enumerate((self.A, self.B, self.C, self.D))}
        ledger = errors.IdentityLedger(keys)
        record = ledger._new_record("r0")
        for key in keys:
            ledger._hold(record, key)
        record.events = [(1, "C1"), (2, "C3")]
        record.births = [{"tick": 1, "instance": self.A, "subtype": "F1"}, {"tick": 1, "instance": self.B, "subtype": "F2"}]
        ledger._refresh(record)
        ledger.last_tick = 5
        current, ordinal = "r0", 0
        for _ in range(rounds):
            left, right = f"s{ordinal}", f"s{ordinal + 1}"
            ordinal += 2
            ledger.apply_split(5, current, {left: ["f0|x", "f1|x"], right: ["f2|x", "f3|x"]})
            ledger.apply_merge(5, left, [right])
            if compact:
                revision.compact_ledger(ledger)
            current = left
        return ledger, current

    def test_lists_stay_bounded_and_readings_do_not_change(self) -> None:
        plain, plain_id = self.cycle(compact=False, rounds=8)
        packed, packed_id = self.cycle(compact=True, rounds=8)
        self.assertEqual(plain_id, packed_id)
        self.assertGreater(len(plain.records[plain_id].events), 2 ** 8)  # the growth the fix removes
        self.assertLessEqual(len(packed.records[packed_id].events), 2 + 8)
        self.assertEqual(plain.first_event(plain_id), packed.first_event(packed_id))
        self.assertEqual(plain.record_view(plain_id), packed.record_view(packed_id))
        self.assertEqual(sorted(set(plain.records[plain_id].events)), packed.records[packed_id].events)
        births = [dict(b) for b in plain.records[plain_id].births]
        unique = [b for i, b in enumerate(births) if b not in births[:i]]
        self.assertEqual(unique, packed.records[packed_id].births)
        self.assertEqual(dict(plain.event_counts), dict(packed.event_counts))

    def test_close_tick_compacts(self) -> None:
        from identity_revision import p2_02_errors as errors

        keys = {"f0|x": self.A, "f1|x": self.B}
        ledger = revision.CompactingLedger(keys)
        record = ledger._new_record("r0")
        for key in keys:
            ledger._hold(record, key)
        birth = {"tick": 1, "instance": self.A, "subtype": "F1"}
        record.events, record.births = [(2, "C3"), (1, "C1"), (1, "C1")], [birth, dict(birth)]
        ledger._refresh(record)
        ledger.last_tick = 2
        ledger.close_tick(2)
        self.assertEqual((record.events, record.births), ([(1, "C1"), (2, "C3")], [birth]))
        self.assertIsInstance(ledger, errors.IdentityLedger)


class ReplayCompaction(unittest.TestCase):
    """``analyse_compacting`` (engineering, 2026-12-08): the end-of-run replay reads as the plain ``analyse_run``."""

    def plain_and_compacted(self, run: Runner) -> tuple[dict, dict]:
        from unittest import mock

        from identity_revision import p2_02_errors as errors

        compacted = run.analysis()
        self.assertIs(errors.IdentityLedger.__name__, "IdentityLedger")
        with mock.patch.object(revision, "analyse_compacting", errors.analyse_run):
            plain = run.analysis()
        return json.loads(json.dumps(plain)), json.loads(json.dumps(compacted))

    def test_same_reading_as_the_plain_replay(self) -> None:
        run = Runner("T_B1", "archived")
        split_at_tick_4(run)
        conflate_mug_successor(run)
        plain, compacted = self.plain_and_compacted(run)
        self.assertEqual(plain, compacted)

        run = Runner("T_B1", "revivable")
        revive_closed_record(run, split_at_tick_4(run))
        plain, compacted = self.plain_and_compacted(run)
        self.assertEqual(plain, compacted)

        run = Runner("OG", "archived", initialisation="a")
        split_at_tick_4(run)
        plain, compacted = self.plain_and_compacted(run)
        self.assertEqual(plain, compacted)

    def test_the_ledger_class_is_restored(self) -> None:
        from unittest import mock

        from identity_revision import p2_02_errors as errors

        original = errors.IdentityLedger
        seen = []

        def failing(*args, **kwargs):
            seen.append(errors.IdentityLedger)
            raise RuntimeError("replay failed")

        with mock.patch.object(errors, "analyse_run", failing):
            with self.assertRaises(RuntimeError):
                revision.analyse_compacting([], labels={})
        self.assertEqual(seen, [revision.CompactingLedger])
        self.assertIs(errors.IdentityLedger, original)


if __name__ == "__main__":
    unittest.main()
