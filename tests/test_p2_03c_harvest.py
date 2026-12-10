"""The harvest of head set CR (``identity_revision.p2_03c_harvest``): the T-CR observer with the columns sealed on
every row and the sealed passes streamed to a file.

The runs use the fake runner of ``test_p2_03c_arms``.  Each scenario runs twice, as T-CR and as the harvest, and
must end in the same memory with the same decisions (item S2 of the ruling of 2026-12-10); the columns of the rows
are stated by hand from the frames.  CPU only.
"""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import test_p2_03b_arms as base  # noqa: E402  (conflated_record)
import test_p2_03c_arms as fixture  # noqa: E402  (Runner, the fold-line frames)
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_03c_arms as cr  # noqa: E402
from identity_revision import p2_03c_harvest as harvest  # noqa: E402
from identity_revision import p2_03c_heads as heads  # noqa: E402

MUG, BOWL, Y, frag = fixture.MUG, fixture.BOWL, fixture.Y, fixture.frag


def fold_line(run: fixture.Runner) -> None:
    """Ticks 1 to 8 of ``test_fold_line_split_is_kept_by_the_veto``: the tick-4 deduplication folds a mug record
    and a bowl record 0.05 m apart; the F row splits the fold at tick 4."""

    fixture.folded_pair(run)
    fixture.four_more_ticks(run)


def split_twice(run: fixture.Runner) -> None:
    """One record of two mug and two bowl fragments 2 m apart is split at tick 4 (registered row); two more bowl
    fragments are bound to the mug successor, which is split at tick 8; the second pass of tick 8 offers the old
    and the new bowl successor as a MERGE pair."""

    base.conflated_record(run)
    mug = run.entity_of("fragment:0001")
    run.frame("f5", [("BIND", frag("fragment:0005", Y, 2.0), BOWL, mug)])
    run.frame("f6", [("BIND", frag("fragment:0006", Y, 2.05), BOWL, mug)])
    run.frame("f7", [])
    run.frame("f8", [])


class Runs(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_arm(self, scenario, *, harvesting: bool, **options) -> tuple[fixture.Runner, harvest.Sink | None]:
        sink = None
        if harvesting:
            sink = harvest.Sink(Path(self.tmp.name) / scenario.__name__ / harvest.ROWS_FILE)
            # the replacement the job makes: the T-CR observer is built through this name
            with mock.patch.object(cr, "ConstrainedArmObserver", lambda **given: harvest.HarvestObserver(sink=sink, **given)):
                run = fixture.Runner("T_CR", families=("F",), **options)
        else:
            run = fixture.Runner("T_CR", families=("F",), **options)
        scenario(run)
        run.release()
        if sink is not None:
            sink.close()
        return run, sink

    def pair(self, scenario, **options) -> tuple[fixture.Runner, fixture.Runner, harvest.Sink]:
        stored, _ = self.run_arm(scenario, harvesting=False, **options)
        ours, sink = self.run_arm(scenario, harvesting=True, **options)
        return stored, ours, sink

    def assert_same_run(self, stored: fixture.Runner, ours: fixture.Runner) -> None:
        self.assertEqual(ours.digest(), stored.digest())
        self.assertEqual(harvest.decided(ours.observer.outputs()["decisions"]),
                         harvest.decided(stored.observer.outputs()["decisions"]))
        self.assertEqual(ours.analysis(), stored.analysis())
        a, b = ours.summary(), stored.summary()
        self.assertEqual(sorted(key for key in set(a) | set(b) if a.get(key) != b.get(key)), ["harvest", "last_seal"])

    def test_fold_line_run_is_the_t_cr_run_and_its_f_row_has_the_columns(self) -> None:
        stored, ours, sink = self.pair(fold_line, dedup=fixture.DEDUP)
        self.assert_same_run(stored, ours)
        passes = list(harvest.passes(sink.path))
        # tick 4: the F row, then a second pass that offers no row; tick 8: no row (three sealed passes)
        self.assertEqual([(e["tick"], e["pass"], len(e["rows"])) for e in passes], [(4, 1, 1), (4, 2, 0), (8, 1, 0)])
        (row,) = passes[0]["rows"]
        self.assertEqual((row["type"], row["family"], row["symptoms"]), ("split", "F", ["s4"]))
        self.assertNotIn("parts", row)
        self.assertEqual(len(row["parts_sha256"]), 64)
        # folded by the tick-4 deduplication, read at tick 4; one entry; parts 0.05 m apart; no link yet
        self.assertEqual(row["cr"], {"sym_s4": 1.0, "is_position": 0.0, "fold_age_ticks": 0.0, "fold_by_dedup": 1.0,
                                     "fold_by_merge": 0.0, "fold_of_successor": 0.0, "fold_entry_count": 1.0,
                                     "part_centroid_distance_m": 0.05, "link_count": 0.0})
        self.assertLessEqual(set(heads.BASE_COLUMNS["split"]), set(row["features"]))  # the registered feature function
        self.assertEqual(passes[0]["labels"][row["candidate_id"]],
                         {"positive": True, "gain": 4, "in_place_before": 0, "in_place_after": 4})
        self.assertEqual(ours.summary()["harvest"], {"schema_version": harvest.SCHEMA_VERSION, "rows_file": harvest.ROWS_FILE,
                                                     "passes": 3, "rows": 1, "fold_events": 1})

    def test_the_seal_covers_the_compact_rows_and_precedes_the_labels(self) -> None:
        _, ours, sink = self.pair(fold_line, dedup=fixture.DEDUP)
        passes = list(harvest.passes(sink.path))
        previous = None
        for entry, kept in zip(passes, ours.observer.sealed):
            expected = cands.seal_rows(previous, entry["tick"], entry["rows"])
            self.assertEqual((entry["previous"], entry["seal"], entry["rows_sha256"]),
                             (previous, expected["seal"], expected["rows_sha256"]))
            self.assertEqual((kept["seal"], kept["rows"], kept["rows_in"]),
                             (entry["seal"], len(entry["rows"]), harvest.ROWS_FILE))
            previous = entry["seal"]
        # a label is no part of the seal: another label on the same rows leaves it as it is
        relabelled = cands.seal_rows(None, 4, passes[0]["rows"])
        self.assertEqual(relabelled["seal"], passes[0]["seal"])

    def test_memory_keeps_only_what_the_summary_reads(self) -> None:
        _, ours, _ = self.pair(split_twice, s1_mode="all_pairs")
        for entry in ours.observer.sealed:
            for row in entry["candidates"]:
                self.assertEqual(set(row), {"candidate_id", "type"})
        for block in ours.observer.labels_by_tick.values():
            for labelled in (block, block.get("second_pass") or {"labels": {}}):
                for label in labelled["labels"].values():
                    self.assertEqual(set(label), {"positive"})
        self.assertEqual(ours.observer._pending, [])

    def test_second_split_and_second_pass_rows(self) -> None:
        stored, ours, sink = self.pair(split_twice, s1_mode="all_pairs")
        self.assert_same_run(stored, ours)
        groups = harvest.groups(sink.path, episode="ep-0001", house="ep-0001")
        self.assertEqual([(g["tick"], g["pass"], [row["type"] for row in g["rows"]]) for g in groups],
                         [(4, 1, ["split"]), (8, 1, ["split", "merge"]), (8, 2, ["merge"])])
        first, (again, pair), (second,) = groups[0]["rows"][0], groups[1]["rows"], groups[2]["rows"]
        self.assertEqual((first["family"], first["cr"]["link_count"], first["cr"]["part_centroid_distance_m"]),
                         ("registered", 0.0, 2.0))
        # tick 8: the mug successor holds the link of the tick-4 split; the pair of the two tick-4 successors is linked
        self.assertEqual((again["cr"]["link_count"], again["cr"]["sym_s4"]), (1.0, 0.0))
        self.assertEqual(pair["cr"], {"pair_linked": 1.0, "older_link_count": 1.0, "younger_link_count": 1.0, "second_pass": 0.0})
        self.assertFalse(groups[1]["labels"][pair["candidate_id"]]["positive"])
        # second pass: the old bowl successor and the new one; each successor of tick 8 inherits the link to the old
        # bowl successor and is linked to its sibling
        self.assertEqual(second["cr"],
                         {"pair_linked": 1.0, "older_link_count": 2.0, "younger_link_count": 2.0, "second_pass": 1.0})
        self.assertTrue(groups[2]["labels"][second["candidate_id"]]["positive"])
        # the groups are what the head set reads
        split, merge = heads.table(groups, "split"), heads.table(groups, "merge")
        self.assertEqual((split["x"].shape, merge["x"].shape),
                         ((2, len(heads.COLUMNS["split"])), (2, len(heads.COLUMNS["merge"]))))
        self.assertEqual((split["y"].tolist(), merge["y"].tolist()), ([1.0, 1.0], [0.0, 1.0]))
        self.assertEqual(harvest.house_counts(groups), {
            "rows": {"family:registered": 2, "head:merge": 2, "head:split": 2},
            "positives": {"family:registered": 2, "head:merge": 1, "head:split": 2}})

    def test_a_changed_stream_is_refused(self) -> None:
        _, _, sink = self.pair(split_twice, s1_mode="all_pairs")
        passes = list(harvest.passes(sink.path))

        def rewritten(change) -> Path:
            entries = json.loads(json.dumps(passes))
            change(entries)
            path = Path(self.tmp.name) / "changed.jsonl.gz"
            with gzip.open(path, "wb") as handle:
                for entry in entries:
                    handle.write(json.dumps(entry).encode("utf-8") + b"\n")
            return path

        def column(entries: list) -> None:
            entries[0]["rows"][0]["cr"]["link_count"] = 3.0

        def order(entries: list) -> None:
            entries[0], entries[1] = entries[1], entries[0]

        def label(entries: list) -> None:
            entries[2]["labels"].popitem()

        for change, code in ((column, "seal_broken"), (order, "seal_broken"), (label, "labels_differ_from_rows")):
            with self.assertRaisesRegex(harvest.P2HarvestError, code):
                harvest.groups(rewritten(change), episode="ep-0001", house="ep-0001")

    def test_only_t_cr_is_harvested(self) -> None:
        sink = harvest.Sink(Path(self.tmp.name) / "t_p" / harvest.ROWS_FILE)
        self.addCleanup(sink.close, keep=False)
        with mock.patch.object(cr, "ConstrainedArmObserver", lambda **given: harvest.HarvestObserver(sink=sink, **given)):
            with self.assertRaisesRegex(harvest.P2HarvestError, "harvest_arm_not_t_cr"):
                fixture.Runner("T_P")


class Rows(unittest.TestCase):
    ROW = {"candidate_id": "4|split|e|s4|0", "type": "split", "family": "F", "records": ["e"], "symptoms": ["s4"],
           "parts": [["k1"], ["k2", "k3"]], "features": {"sym_s1": 0.0}, "cr": {"sym_s4": 1.0}}

    def test_compact_row_keeps_every_field_but_the_key_lists(self) -> None:
        compact = harvest.compact_row(self.ROW)
        self.assertEqual({key: value for key, value in compact.items() if key != "parts_sha256"},
                         {key: value for key, value in self.ROW.items() if key != "parts"})
        other = harvest.compact_row({**self.ROW, "parts": [["k1", "k2"], ["k3"]]})
        self.assertNotEqual(other["parts_sha256"], compact["parts_sha256"])
        merge = harvest.compact_row({"candidate_id": "4|merge|a|b", "type": "merge", "records": ["a", "b"], "symptoms": [],
                                     "scores": {"f_cosine": 0.9}, "features": {}, "cr": {}})
        self.assertEqual((merge["family"], "parts_sha256" in merge), ("registered", False))

    def test_a_row_without_columns_is_refused(self) -> None:
        for name in ("features", "cr"):
            with self.assertRaisesRegex(harvest.P2HarvestError, "row_without_columns"):
                harvest.compact_row({key: value for key, value in self.ROW.items() if key != name})

    def test_sink_is_renamed_on_close_and_dropped_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kept, dropped = harvest.Sink(Path(tmp) / "a" / harvest.ROWS_FILE), harvest.Sink(Path(tmp) / "b" / harvest.ROWS_FILE)
            for sink in (kept, dropped):
                sink.write({"tick": 4, "rows": [1, 2]})
                self.assertFalse(sink.path.exists())
            kept.close()
            dropped.close(keep=False)
            self.assertEqual((kept.path.is_file(), dropped.path.exists(), list(dropped.path.parent.iterdir())), (True, False, []))
            self.assertEqual((kept.passes, kept.rows, list(harvest.passes(kept.path))), (1, 2, [{"tick": 4, "rows": [1, 2]}]))
            with self.assertRaisesRegex(harvest.P2HarvestError, "sink_closed"):
                kept.write({"tick": 8, "rows": []})


def job(*, digest: str = "d0", executed: tuple[str, ...] = ("4|split|e|s2",), idf1: float = 0.5, rows: int = 3,
        seal: str = "s", extra: dict | None = None) -> tuple[dict, list]:
    """(``p2_job.json``, ``decisions.json.gz``) of a T-CR job, as far as the replay check reads them."""

    summary = {"repair_ticks": 2, "first_pass": {"registered": {"split": {"rows": rows, "positive": 1, "executed": 1}}},
               "last_seal": seal, **(extra or {})}
    body = {"arm": "T_CR", "front_end": "sam2", "episode_id": "ep", "seed": 7, "initialisation": "b", "s1_mode": "off",
            "types": ["split", "merge"], "revision": {"variant": "archived", "constrained": {"arm": "T_CR", "families": ["F"]}},
            "phase": "p2_03c_2", "split": "p2_dev2", "first_paper": {"final_memory_digest": digest},
            "analysis": {"idf1": {"idf1": idf1}}, "observer": {"summary": summary}}
    decisions = [{"tick": 4, "seal": seal, "accepted": list(executed), "executed": list(executed), "probabilities": {},
                  "second_pass": {"seal": seal + "2", "accepted": [], "executed": [], "probabilities": {}}},
                 {"tick": 8, "seal": seal + "3", "accepted": [], "executed": [], "probabilities": {}}]
    return body, decisions


class Replay(unittest.TestCase):
    def check(self, **changes) -> dict:
        ours = job(seal="with-columns", extra={"harvest": {"passes": 3}}, **changes)
        ours[0].update({"phase": "p2_03c_s3_r0", "split": "train"})  # where the job ran is no part of the comparison
        return harvest.compare(*ours, *job())

    def test_the_same_run_passes_whatever_its_seals(self) -> None:
        found = self.check()
        self.assertEqual(found, {"identical": {"final_memory": True, "decisions": True, "analysis": True, "summary": True},
                                 "passed": True, "repair_ticks": 2, "summary_fields_differing": []})

    def test_each_difference_fails_its_own_field(self) -> None:
        for change, field in (({"digest": "d1"}, "final_memory"), ({"executed": ()}, "decisions"),
                              ({"idf1": 0.6}, "analysis"), ({"rows": 4}, "summary")):
            found = self.check(**change)
            self.assertFalse(found["passed"])
            self.assertEqual([name for name, same in found["identical"].items() if not same], [field])
        self.assertEqual(self.check(rows=4)["summary_fields_differing"], ["first_pass"])

    def test_another_run_is_not_compared(self) -> None:
        for name, value in (("seed", 19), ("episode_id", "other"), ("initialisation", "a"),
                            ("revision", {"variant": "archived", "constrained": {"arm": "T_CR", "families": ["F", "G"]}})):
            body, decisions = job()
            with self.assertRaisesRegex(harvest.P2HarvestError, "stored_job_is_another_run"):
                harvest.compare({**body, name: value}, decisions, *job())


def group(house: str, tick: int, rows: list[tuple[str, str, bool]]) -> dict:
    """Rows as (type, family, positive)."""

    made = [{"candidate_id": f"{tick}|{kind}|{family}|{n}", "type": kind, "family": family,
             "features": {name: 0.0 for name in heads.BASE_COLUMNS[kind]}, "cr": {name: 0.0 for name in heads.EXTRA[kind]}}
            for n, (kind, family, _) in enumerate(rows)]
    return {"house": house, "tick": tick, "rows": made,
            "labels": {row["candidate_id"]: {"positive": positive} for row, (_, _, positive) in zip(made, rows)}}


class Coverage(unittest.TestCase):
    def test_counts_of_a_house(self) -> None:
        groups = [group("h", 4, [("split", "registered", True), ("split", "F", False), ("merge", "registered", True)]),
                  group("h", 8, [("split", "F", True), ("split", "G", False)])]
        self.assertEqual(harvest.house_counts(iter(groups)), {
            "rows": {"family:F": 2, "family:G": 1, "family:registered": 1, "head:merge": 1, "head:split": 4},
            "positives": {"family:F": 1, "family:G": 0, "family:registered": 1, "head:merge": 1, "head:split": 2}})
        with self.assertRaisesRegex(harvest.P2HarvestError, "family_unknown"):
            harvest.house_counts([group("h", 4, [("split", "CF", True)])])

    def test_the_pool_is_the_coverage_of_the_head_set(self) -> None:
        # 20 houses with 10 positive rows per family and 10 positive merge rows each
        houses = {f"h{n:02d}": [group(f"h{n:02d}", 4, [(kind, family, True) for kind, family in
                                                      (("split", "registered"), ("split", "F"), ("split", "G"),
                                                       ("merge", "registered"))] * 10)] for n in range(20)}
        per_house = {house: harvest.house_counts(groups) for house, groups in houses.items()}
        found = harvest.pool_coverage(per_house)
        self.assertEqual(found, heads.coverage([g for groups in houses.values() for g in groups]))
        self.assertTrue(found["passed"])
        self.assertEqual(found["split_families"]["G"], {"rows": 200, "positives": 200, "houses": 20, "passed": True})
        # G positive in 14 houses only: below the line of 15 houses
        fewer = {house: (counts if n < 14 else {"rows": counts["rows"], "positives": {**counts["positives"], "family:G": 0}})
                 for n, (house, counts) in enumerate(per_house.items())}
        found = harvest.pool_coverage(fewer)
        self.assertEqual((found["passed"], found["failing"], found["split_families"]["G"]["houses"]), (False, ["family:G"], 14))


class Protocol(unittest.TestCase):
    def test_the_config_states_the_registered_constants(self) -> None:
        config = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_03c_heads.json").read_text(encoding="utf-8"))
        harvest.validate_protocol(config)
        for name, value in (("rows_file", "rows.json"), ("arm", "T_P")):
            with self.assertRaisesRegex(harvest.P2HarvestError, f"p2_03c_harvest_config_differs:{name}"):
                harvest.validate_protocol({**config, "harvest": {**config["harvest"], name: value}})


if __name__ == "__main__":
    unittest.main()
