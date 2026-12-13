"""The learned arm CR (``identity_revision.p2_03c_learned``): head set CR decides on the rows of T-CR.

The runs use the fake runner and the two scenarios of ``test_p2_03c_harvest``; the scorer is a stub that answers
0.9 or 0.1 per row, so every decision can be stated.  The tables built from streams are compared with the tables
built from groups, and a training on them with the training on groups.  CPU only.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import test_p2_03b_arms as base  # noqa: E402  (FakeRunner)
import test_p2_03b_heads as base_heads  # noqa: E402  (separable_groups)
import test_p2_03c_arms as fixture  # noqa: E402  (Runner)
import test_p2_03c_harvest as scenarios  # noqa: E402  (fold_line, split_twice)
import test_p2_03c_heads as head_fixture  # noqa: E402  (with_columns)
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_03c_arms as cr  # noqa: E402
from identity_revision import p2_03c_harvest as harvest  # noqa: E402
from identity_revision import p2_03c_heads as heads  # noqa: E402
from identity_revision import p2_03c_learned as learned  # noqa: E402


class Stub:
    """A scorer: 0.9 for the rows ``accept`` names, 0.1 for the others."""

    configuration = "W"

    def __init__(self, accept) -> None:
        self.accept = accept
        self.seen: list[dict] = []

    def __call__(self, rows: list) -> dict:
        self.seen.extend(rows)
        return {row["candidate_id"]: 0.9 if self.accept(row) else 0.1 for row in rows}


class Observe(base.FakeRunner):
    """The frozen run of a scenario (no repair)."""

    def __init__(self) -> None:
        super().__init__("observe")

    def entity_of(self, fragment_id: str) -> str:
        (found,) = [str(e["entity_id"]) for e in self.state["memory"]["entities"]
                    if any(item["fragment_id"] == fragment_id for item in e["evidence"])]
        return found


class Runs(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.count = 0

    def ceiling(self, scenario, **options) -> fixture.Runner:
        run = fixture.Runner("T_CR", families=("F",), **options)
        scenario(run)
        run.release()
        return run

    def learned(self, scenario, scorer, *, refuse: str = "none", **options) -> tuple[fixture.Runner, harvest.Sink]:
        self.count += 1
        sink = harvest.Sink(Path(self.tmp.name) / str(self.count) / harvest.ROWS_FILE)

        def factory(**given):
            return learned.LearnedObserver(scorer=scorer, refuse=refuse, sink=sink, **given)

        with mock.patch.object(cr, "ConstrainedArmObserver", factory):  # the replacement the job makes
            run = fixture.Runner("T_CR", families=("F",), **options)
        scenario(run)
        run.release()
        sink.close()
        return run, sink

    def test_heads_that_accept_what_the_teacher_accepts_give_the_t_cr_run(self) -> None:
        for scenario, options in ((scenarios.fold_line, {"dedup": fixture.DEDUP}),
                                  (scenarios.split_twice, {"s1_mode": "all_pairs"})):
            stored = self.ceiling(scenario, **options)
            taken = {cid for entry in stored.observer.outputs()["decisions"]
                     for cid in (*entry["accepted"], *(entry.get("second_pass") or {"accepted": []})["accepted"])}
            scorer = Stub(lambda row: row["candidate_id"] in taken)
            ours, _ = self.learned(scenario, scorer, **options)
            self.assertEqual(ours.digest(), stored.digest())
            self.assertEqual(harvest.decided(ours.observer.outputs()["decisions"]),
                             harvest.decided(stored.observer.outputs()["decisions"]))
            summary = ours.summary()
            self.assertEqual((summary["constrained_arm"], summary["learned"]["arm"], summary["learned"]["configuration"]),
                             ("CR", "CR", "W"))
            for row in scorer.seen:                                     # the heads read sealed columns, no label
                self.assertTrue({"features", "cr"} <= set(row))
                self.assertFalse({"positive", "gain", "labels"} & set(row))
            self.assertIs(cr.decide.__module__, cr.__name__)             # the registered decision is back

    def test_agreement_per_family_and_probabilities_in_the_stream(self) -> None:
        # second split scenario; the heads refuse the tick-8 SPLIT the teacher accepts and accept the tick-8 MERGE
        # of the two tick-4 successors, which the teacher refuses (they are linked: the pair is executed)
        def accept(row: dict) -> bool:
            return row["candidate_id"].startswith("4|") or row["type"] == "merge"

        ours, sink = self.learned(scenarios.split_twice, Stub(accept), s1_mode="all_pairs")
        agreement = ours.summary()["learned"]["agreement"]
        self.assertEqual(agreement["registered:split"], {"rows": 2, "positives": 2, "accepted": 1, "accepted_positive": 1,
                                                         "false_accept": 0, "false_refuse": 1})
        self.assertEqual(agreement["registered:merge"], {"rows": 1, "positives": 0, "accepted": 1, "accepted_positive": 0,
                                                         "false_accept": 1, "false_refuse": 0})
        passes = list(harvest.passes(sink.path))
        self.assertEqual([(e["tick"], e["pass"], sorted(e["probabilities"].values())) for e in passes],
                         [(4, 1, [0.9]), (4, 2, []), (8, 1, [0.1, 0.9])])
        for entry in passes:
            self.assertEqual(set(entry["probabilities"]), {row["candidate_id"] for row in entry["rows"]})
        decisions = ours.observer.outputs()["decisions"]
        self.assertEqual([entry["probabilities"] for entry in decisions], [{}, {}])   # kept in the stream only
        self.assertEqual(ours.summary()["executed"], {"merge": 1, "split": 1})
        harvest.groups(sink.path, episode="ep-0001", house="ep-0001")                # the chain holds with the new field

    def test_refusing_every_row_ends_in_the_frozen_memory(self) -> None:
        everything = Stub(lambda row: True)
        ours, _ = self.learned(scenarios.split_twice, everything, refuse="all", s1_mode="all_pairs")
        frozen = Observe()
        scenarios.split_twice(frozen)
        self.assertEqual(ours.digest(), str(frozen.state["memory"]["memory_digest"]))
        self.assertEqual(ours.summary()["executed"], {})
        self.assertTrue(everything.seen)                                # rows are still scored and labelled
        # with the frozen deduplication on: T-B1 has no registered row in the fold-line scenario and stays frozen
        ours, _ = self.learned(scenarios.fold_line, Stub(lambda row: True), refuse="all", dedup=fixture.DEDUP)
        unrepaired = fixture.Runner("T_B1", dedup=fixture.DEDUP)
        scenarios.fold_line(unrepaired)
        unrepaired.release()
        self.assertEqual(ours.digest(), unrepaired.digest())

    def test_refusing_f_and_g_rows_leaves_the_registered_rows(self) -> None:
        ours, _ = self.learned(scenarios.fold_line, Stub(lambda row: True), refuse="FG", dedup=fixture.DEDUP)
        summary = ours.summary()
        self.assertEqual(summary["executed"], {})
        # the fold is offered at tick 4 and, not split, again at tick 8
        self.assertEqual(summary["learned"]["agreement"]["F:split"],
                         {"rows": 2, "positives": 2, "accepted": 0, "accepted_positive": 0, "false_accept": 0, "false_refuse": 2})
        ours, _ = self.learned(scenarios.split_twice, Stub(lambda row: row["type"] == "split"), refuse="FG",
                               s1_mode="all_pairs")
        self.assertEqual(ours.summary()["executed"], {"split": 2})

    def test_the_registered_decision_is_restored_after_a_failure(self) -> None:
        def failing(row: dict) -> bool:
            raise RuntimeError("the scorer failed")

        with self.assertRaisesRegex(RuntimeError, "the scorer failed"):
            self.learned(scenarios.split_twice, Stub(failing), s1_mode="all_pairs")
        self.assertIs(cr.decide.__module__, cr.__name__)
        with self.assertRaisesRegex(learned.P2LearnedError, "refusal_unknown"):
            self.learned(scenarios.split_twice, Stub(lambda row: True), refuse="G", s1_mode="all_pairs")


def write_stream(path: Path, groups: list) -> Path:
    """The groups of one house as a stream with a real chain."""

    sink = harvest.Sink(path)
    previous = None
    for n, group in enumerate(groups):
        sealed = cands.seal_rows(previous, group["tick"], group["rows"])
        sink.write({"tick": group["tick"], "pass": 1, "previous": previous, "rows_sha256": sealed["rows_sha256"],
                    "seal": sealed["seal"], "rows": group["rows"], "labels": group["labels"]})
        previous = sealed["seal"]
    sink.close()
    return path


class Tables(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.houses = ["h1", "h2", "h3", "h4"]
        self.groups = {house: head_fixture.with_columns(base_heads.separable_groups([house]), link_count=2.0)
                       for house in self.houses}

    def tables(self, head: str, houses: list[str]) -> dict:
        made = [learned.stream_table(write_stream(Path(self.tmp.name) / house / harvest.ROWS_FILE, self.groups[house]), head,
                                     episode=house, house=house) for house in houses]
        return learned.concat(made)

    def test_the_stream_table_is_the_table_of_the_groups(self) -> None:
        for head in heads.HEADS:
            ours = self.tables(head, self.houses[:3])
            theirs = heads.table([g for house in self.houses[:3] for g in self.groups[house]], head)
            self.assertEqual(tuple(ours["fields"]), tuple(theirs["fields"]))
            np.testing.assert_array_equal(ours["x"], theirs["x"])
            np.testing.assert_array_equal(ours["y"], theirs["y"])
            self.assertEqual(ours["houses"], ["h1", "h2", "h3"])
            ours_batches, their_batches = heads.group_batches(ours["group"]), heads.group_batches(theirs["group"])
            self.assertEqual([b.tolist() for b in ours_batches], [b.tolist() for b in their_batches])

    def test_training_on_stream_tables_is_training_on_groups(self) -> None:
        train = [g for house in self.houses[:3] for g in self.groups[house]]
        for head in heads.HEADS:
            from_groups = heads.train_head(train, self.groups["h4"], head=head, seed=7, configuration="W", epochs=3)
            from_streams = heads.train_tables(self.tables(head, self.houses[:3]), self.tables(head, ["h4"]), head=head,
                                              seed=7, configuration="W", epochs=3)
            self.assertEqual(json.dumps(from_streams, sort_keys=True), json.dumps(from_groups, sort_keys=True))

    def test_a_head_without_rows_gives_an_empty_table(self) -> None:
        only_split = [{**g, "rows": [r for r in g["rows"] if r["type"] == "split"],
                       "labels": {r["candidate_id"]: g["labels"][r["candidate_id"]] for r in g["rows"] if r["type"] == "split"}}
                      for g in self.groups["h1"]]
        path = write_stream(Path(self.tmp.name) / "s" / harvest.ROWS_FILE, only_split)
        table = learned.stream_table(path, "merge", episode="h1", house="h1")
        self.assertEqual((table["x"].shape, table["y"].shape, table["group"].shape),
                         ((0, len(heads.COLUMNS["merge"])), (0,), (0,)))
        joined = learned.concat([table, learned.stream_table(path, "merge", episode="h1", house="h1")])
        self.assertEqual(joined["x"].shape[0], 0)


class Protocol(unittest.TestCase):
    def test_the_config_states_the_registered_constants(self) -> None:
        config = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_03c_heads.json").read_text(encoding="utf-8"))
        learned.validate_protocol(config)
        with self.assertRaisesRegex(learned.P2LearnedError, "p2_03c_learned_config_differs:t1_seeds"):
            learned.validate_protocol({**config, "learned": {**config["learned"], "t1_seeds": [7]}})
        with self.assertRaisesRegex(learned.P2LearnedError, "p2_03c_learned_config_differs:s_sel_t1_seed"):
            learned.validate_protocol({**config, "learned": {**config["learned"], "s_sel_t1_seed": 19}})


class Selection(unittest.TestCase):
    def reading(self, w: float, u: float, ceiling: float = 0.52) -> dict:
        return learned.selection_reading({house: {"frozen": 0.40, "T_CR": ceiling, "W": w, "U": u} for house in ("h1", "h2")})

    def test_the_unweighted_configuration_stays_below_the_margin(self) -> None:
        found = self.reading(0.474, 0.470)
        self.assertEqual((found["houses"], found["configuration"]["chosen"]), (2, "U"))
        self.assertEqual(self.reading(0.476, 0.470)["configuration"]["chosen"], "W")
        self.assertEqual(self.reading(0.470, 0.476)["configuration"]["chosen"], "U")

    def test_s_sel_is_half_of_the_ceiling_gain_on_the_chosen_configuration(self) -> None:
        # T-CR - frozen = +0.12: the chosen configuration needs +0.06
        self.assertTrue(self.reading(0.461, 0.40)["s_sel"]["passed"])
        failing = self.reading(0.459, 0.40)
        self.assertFalse(failing["s_sel"]["passed"])
        self.assertAlmostEqual(failing["s_sel"]["needed"], 0.06)
        self.assertTrue(self.reading(0.41, 0.47)["s_sel"]["passed"])     # U chosen and above the line
        kept = self.reading(0.463, 0.459)                                # W above the line but inside the margin:
        self.assertEqual((kept["configuration"]["chosen"], kept["s_sel"]["passed"]), ("U", False))   # U is read
        self.assertFalse(self.reading(0.47, 0.47, ceiling=0.40)["s_sel"]["passed"])   # no ceiling gain: not passed

    def test_every_house_states_every_arm(self) -> None:
        with self.assertRaisesRegex(learned.P2LearnedError, "selection_arms_differ"):
            learned.selection_reading({"h1": {"frozen": 0.4, "T_CR": 0.5, "W": 0.45}})
        with self.assertRaisesRegex(learned.P2LearnedError, "selection_arms_differ"):
            learned.selection_reading_t1({"h1": {"frozen": 0.4, "T_CR": 0.5, "W": 0.45, "U": 0.45}})

    def test_s_sel_t1_is_read_on_the_t1_heads(self) -> None:
        def reading(t0: float, t1: float) -> dict:
            return learned.selection_reading_t1({"h1": {"frozen": 0.38, "T_CR": 0.50, "t0": t0, "t1": t1 - 0.02},
                                                 "h2": {"frozen": 0.42, "T_CR": 0.54, "t0": t0, "t1": t1 + 0.02}})

        found = reading(0.41, 0.47)                                      # T-CR - frozen = +0.12: t1 needs +0.06
        self.assertEqual((found["houses"], found["s_sel"]["passed"]), (2, True))
        self.assertEqual({name: round(value, 6) for name, value in found["mean_idf1"].items()},
                         {"frozen": 0.40, "T_CR": 0.52, "t0": 0.41, "t1": 0.47})
        self.assertAlmostEqual(found["s_sel"]["learned_minus_frozen"], 0.07)
        self.assertAlmostEqual(found["t1_minus_t0"], 0.06)
        self.assertFalse(reading(0.47, 0.45)["s_sel"]["passed"])         # t0 above the line does not carry t1
        # the SAM 2.1 means at t0 (frozen 0.7506, T-CR 0.8242): the t1 heads need +0.0368
        sam2 = learned.selection_reading_t1({"h": {"frozen": 0.7506, "T_CR": 0.8242, "t0": 0.7588, "t1": 0.7880}})
        self.assertEqual((sam2["s_sel"]["passed"], round(sam2["s_sel"]["needed"], 4)), (True, 0.0368))


if __name__ == "__main__":
    unittest.main()
