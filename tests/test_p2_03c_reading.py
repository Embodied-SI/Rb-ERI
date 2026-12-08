"""P2-03c-1, the M1 reading (``identity_revision.p2_03c_reading``) on runs of the fake runner.

The runs use the fake runner of ``test_p2_03b_arms`` with the T-B1 observer of the archived rule and, unlike the
P2-03b tests, the frozen executor's shared deduplication at the repair period, so folds come from the frozen code.
Each test states by hand what the registered candidates do and what the M1 rows add.  CPU only.
"""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests", PROJECT_ROOT / "ops" / "p2"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import test_p2_03b_arms as base  # noqa: E402  (FakeRunner, frag, the two instances)
import test_p2_03b_revision as rev  # noqa: E402  (Runner with a revision variant)
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_03c_reading as m1  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402

MUG, BOWL, X, Y, frag = base.MUG, base.BOWL, base.X, base.Y, base.frag
CONFIG = json.loads((PROJECT_ROOT / "configs" / "p2" / "p2_03c_protocol.json").read_text(encoding="utf-8"))


class Runner(rev.Runner):
    """T-B1 under the archived rule with the M1 reading; the frozen deduplication runs every ``period`` ticks."""

    def __init__(self, front_end: str, *, period: int = 4, s1_mode: str = "all_pairs", touching: bool = False) -> None:
        self.reading = m1.M1Reading(front_end=front_end)
        super().__init__("T_B1", "archived", reading=self.reading, initialisation="b", dedup_period=period, s1_mode=s1_mode)
        self.period, self.touching = period, touching

    def frame(self, seed: str, ops: list[tuple]) -> dict:
        real = lm.apply_program

        def with_dedup(memory, program, **kwargs):
            kwargs["dedup"] = {**lm.SHARED_DEDUP, "period_ticks": self.period}
            return real(memory, program, **kwargs)

        def relations(frame_digest, fragment_ids, masks):  # every two fragments of a frame touch
            ids = sorted(str(f) for f in fragment_ids)
            return {(frame_digest, a, b): "touching" for n, a in enumerate(ids) for b in ids[n + 1:]}

        patches = [mock.patch.object(base.lm, "apply_program", with_dedup)]
        if self.touching:
            patches.append(mock.patch.object(cands, "frame_relations", relations))
        for patch in patches:
            patch.start()
        try:
            return super().frame(seed, ops)
        finally:
            for patch in patches:
                patch.stop()

    def read(self) -> dict:
        return json.loads(json.dumps(self.reading.outputs()))


def lookalike_fold(run: Runner) -> str:
    """A mug record a and a bowl record b 0.1 m apart with one descriptor; the tick-4 deduplication folds b into a."""

    run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
    a = run.entity_of("fragment:0001")
    run.frame("f2", [("BIRTH", frag("fragment:0002", X, 0.1), BOWL)])
    b = run.entity_of("fragment:0002")
    run.frame("f3", [("BIND", frag("fragment:0003", X, 0.1), BOWL, b)])
    run.frame("f4", [("BIND", frag("fragment:0004", X, 0.0), MUG, a)])  # the fake runner cannot bind to a record
    return a                                                             # that the same frame folds, so a is bound


class FoldLine(unittest.TestCase):
    def test_a_fold_without_symptom_is_reached_along_the_fold(self) -> None:
        # tick 4: the deduplication folds the bowl record into the mug record (cosine 1, 0.1 m).  The record holds
        # mug x2 and bowl x2: no strict majority, so all 4 fragments are misplaced.  No registered symptom fires (one
        # descriptor, no jump, no two fragments of one frame): no registered row, class 0, and T-B1 can do nothing.
        # M1: one fold entry {bowl, bowl}; its row is positive with gain 4.
        run = Runner("instance")
        a = lookalike_fold(run)
        self.assertEqual(run.ids(), {a})
        self.assertEqual(run.sealed(4)["candidates"], [])
        found = run.read()
        self.assertEqual(found["folds"], 1)
        self.assertEqual(found["rows"]["F"], {"rows": 1, "positive": 1})
        self.assertEqual(found["rows"]["F_kway"], {"rows": 1, "positive": 1})   # two groups: the same partition
        zero = found["reach"]["0"]
        self.assertEqual((zero["record_ticks"], zero["misplaced"]), (1, 4))
        self.assertEqual(zero["gain"], {"F": 4, "F_kway": 4, "G": 0, "F+G": 4})
        self.assertEqual(found["reach"]["2"]["record_ticks"], 0)
        self.assertIsNone(found["cf"])                                          # instance: no CF reading

        # ticks 5 to 8: one more mug fragment.  The record is still whole (M1 executes nothing); at tick 8 it holds
        # mug x3 and bowl x2, 2 misplaced, and the same entry places them: gain 2.
        run.frame("f5", [("BIND", frag("fragment:0005", X, 0.0), MUG, a)])
        for seed in ("f6", "f7", "f8"):
            run.frame(seed, [])
        found = run.read()
        self.assertEqual((found["repair_ticks"], found["seal"]["rows"]), (2, 4))
        zero = found["reach"]["0"]
        self.assertEqual((zero["record_ticks"], zero["misplaced"], zero["gain"]["F"]), (2, 6, 6))
        pooled = m1.summarise({"ep": found})
        self.assertEqual(pooled["a"], {"F": 1.0, "F_kway": 1.0, "G": 0.0, "F+G": 1.0})
        self.assertEqual(pooled["population"], {"record_ticks": 2, "misplaced": 6})
        ruled = m1.decision(pooled, cf_line_quantity="b_tick")
        self.assertEqual((ruled["g_included"], ruled["families"], ruled["proceeds"], ruled["cf"]), (False, ["F"], True, None))

    def test_the_reading_changes_nothing(self) -> None:
        with_reading = Runner("instance")
        lookalike_fold(with_reading)
        without = Runner("instance")
        without.observer.reading = None
        lookalike_fold(without)
        self.assertEqual(with_reading.state["memory"]["memory_digest"], without.state["memory"]["memory_digest"])
        self.assertEqual(with_reading.observer.outputs()["decisions"], without.observer.outputs()["decisions"])


class Position(unittest.TestCase):
    def test_a_negative_time_cut_is_class_2_and_position_reaches_it(self) -> None:
        # record e: mug at 0.0, bowl at 2.2, mug at 0.1, bowl at 2.1, mug at 0.0, one descriptor.  s2 fires; its
        # registered partition cuts time at the first step: {mug} | {bowl, mug, bowl, mug}, 1 in place after against
        # 3 before: negative, class 2 with 2 misplaced.  The G row (2-means on centroids, same seeds) is
        # {mug x3} | {bowl x2}: positive, gain 2.  No fold, so F has no row.
        run = Runner("instance", period=5)
        run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG)])
        e = run.entity_of("fragment:0001")
        for n, (x, label) in enumerate([(2.2, BOWL), (0.1, MUG), (2.1, BOWL), (0.0, MUG)], start=2):
            run.frame(f"f{n}", [("BIND", frag(f"fragment:{n:04d}", X, x), label, e)])
        (row,) = run.sealed(5)["candidates"]
        self.assertEqual((row["type"], row["symptoms"]), ("split", ["s2"]))
        self.assertFalse(run.observer.labels_by_tick[5]["labels"][row["candidate_id"]]["positive"])
        self.assertEqual(run.ids(), {e})                                        # T-B1 executes nothing
        found = run.read()
        self.assertEqual(found["rows"]["G"], {"rows": 1, "positive": 1})
        self.assertEqual(found["rows"]["F"], {"rows": 0, "positive": 0})
        two = found["reach"]["2"]
        self.assertEqual((two["record_ticks"], two["misplaced"]), (1, 2))
        self.assertEqual(two["gain"], {"F": 0, "F_kway": 0, "G": 2, "F+G": 2})
        ruled = m1.decision(m1.summarise({"ep": found}), cf_line_quantity="b_tick")
        self.assertEqual((ruled["a_f"], ruled["a_f_with_g"], ruled["g_included"], ruled["families"], ruled["proceeds"]),
                         (0.0, 1.0, True, ["F", "G"], True))

    def test_a_record_the_registered_candidates_reach_is_outside_the_population(self) -> None:
        run = Runner("instance")
        base.conflated_record(run)                                              # split by T-B1 at tick 4 (positive)
        found = run.read()
        self.assertEqual(sum(found["reach"][name]["record_ticks"] for name in m1.CLASSES), 0)
        with self.assertRaises(m1.P2ReadingError):
            m1.decision(m1.summarise({"ep": found}), cf_line_quantity="b_tick")   # nothing to read


class Covisible(unittest.TestCase):
    def pieces(self) -> Runner:
        """Two pieces of one mug, with different descriptors, go to records a and b in frames 1 and 2."""

        run = Runner("sam2", s1_mode="off", touching=True)
        run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG), ("BIRTH", frag("fragment:0002", Y, 0.05), MUG)])
        a, b = run.entity_of("fragment:0001"), run.entity_of("fragment:0002")
        run.frame("f2", [("BIND", frag("fragment:0003", X, 0.0), MUG, a), ("BIND", frag("fragment:0004", Y, 0.05), MUG, b)])
        run.frame("f3", [])
        run.frame("f4", [])
        self.a, self.b = a, b
        return run

    def test_a_piece_pair_is_offered_while_it_is_co_visible(self) -> None:
        # tick 4: a and b both carry the mug and share frames 1 and 2 (a piece pair).  The deduplication does not
        # fold them (cosine 0) and no registered MERGE row exists (cosine below 0.6; a shared frame).  CF offers the
        # pair (touching masks in the window): positive.
        run = self.pieces()
        self.assertEqual(run.ids(), {self.a, self.b})
        self.assertEqual(run.sealed(4)["candidates"], [])
        cf = run.read()["cf"]
        self.assertEqual(cf["rows"], {"touching:0": 1, "touching:0|positive": 1})
        self.assertEqual((cf["pair_ticks"], cf["pair_ticks_offered"], cf["pairs"]), (1, {"touching:0": 1}, 1))

        # ticks 5 to 8: only a is seen.  The pair is alive at tick 8 and no frame of the window shows both, so CF
        # has no row: b_tick falls to 1/2, b_pair and b_first stay 1 (implementer's reading 1 of the ruling).
        run.frame("f5", [("BIND", frag("fragment:0005", X, 0.0), MUG, self.a)])
        for seed in ("f6", "f7", "f8"):
            run.frame(seed, [])
        found = run.read()
        self.assertEqual((found["cf"]["pair_ticks"], found["cf"]["pairs"]), (2, 1))
        pooled = m1.summarise({"ep": found})
        (ruled,) = [v for v in pooled["cf"]["variants"] if len(v["relations"]) == 3 and not v["cosine_condition"]]
        self.assertEqual((ruled["b_tick"], ruled["b_pair"], ruled["b_first"], ruled["precision"]), (0.5, 1.0, 1.0, 1.0))
        (nested_only,) = [v for v in pooled["cf"]["variants"] if v["relations"] == ["nested"] and not v["cosine_condition"]]
        self.assertEqual((nested_only["rows"], nested_only["b_tick"], nested_only["b_pair"]), (0, 0.0, 0.0))
        (with_cosine,) = [v for v in pooled["cf"]["variants"] if len(v["relations"]) == 3 and v["cosine_condition"]]
        self.assertEqual((with_cosine["rows"], with_cosine["b_pair"]), (0, 0.0))  # cosine 0 fails the 0.6 condition

    def test_the_cf_line_reads_the_named_quantity(self) -> None:
        run = self.pieces()
        run.frame("f5", [("BIND", frag("fragment:0005", X, 0.0), MUG, self.a)])
        for seed in ("f6", "f7", "f8"):
            run.frame(seed, [])
        pooled = m1.summarise({"ep": run.read()})
        pooled["a"] = {**pooled["a"], "F": 0.5, "F+G": 0.52}                   # this run has no conflated record
        by_tick = m1.decision(pooled, cf_line_quantity="b_tick")
        by_pair = m1.decision(pooled, cf_line_quantity="b_pair")
        self.assertEqual((by_tick["cf"]["recall"], by_tick["cf"]["built"]), (0.5, False))
        self.assertEqual((by_pair["cf"]["recall"], by_pair["cf"]["built"]), (1.0, True))
        self.assertEqual((by_tick["g_included"], by_tick["a"], by_tick["proceeds"]), (False, 0.5, True))  # SAM 2.1: 0.39

    def test_the_exhaustive_rule_offers_a_pair_whose_masks_never_meet(self) -> None:
        # the same two pieces with masks apart (the fake runner's masks): CF has no row, the exhaustive rule has one.
        # Same replay, same labels; only the candidate rule differs.
        run = Runner("sam2", s1_mode="off")
        run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG), ("BIRTH", frag("fragment:0002", Y, 0.05), MUG)])
        for seed in ("f2", "f3", "f4"):
            run.frame(seed, [])
        found = run.read()
        self.assertEqual(found["rows"]["CF"], {"rows": 0, "positive": 0})
        self.assertEqual(found["rows"]["CF_x"], {"rows": 1, "positive": 1})
        self.assertEqual(found["cf"]["rows"], {"apart:0": 1, "apart:0|positive": 1})
        variants = m1.summarise({"ep": found})["cf"]["variants"]
        (ruled,) = [v for v in variants if len(v["relations"]) == 3 and not v["cosine_condition"]]
        (exhaustive,) = [v for v in variants if len(v["relations"]) == 4 and not v["cosine_condition"]]
        self.assertEqual((ruled["rows"], ruled["b_tick"], ruled["b_pair"], ruled["precision"]), (0, 0.0, 0.0, None))
        self.assertEqual((exhaustive["rows"], exhaustive["b_tick"], exhaustive["b_pair"], exhaustive["precision"]),
                         (1, 1.0, 1.0, 1.0))

    def test_a_pair_of_two_objects_is_offered_and_negative(self) -> None:
        run = Runner("sam2", s1_mode="off", touching=True)
        run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG), ("BIRTH", frag("fragment:0002", Y, 0.05), BOWL)])
        for seed in ("f2", "f3", "f4"):
            run.frame(seed, [])
        cf = run.read()["cf"]
        self.assertEqual(cf["rows"], {"touching:0": 1, "touching:0|positive": 0})
        self.assertEqual(cf["scope"], {"touching:0|xx": 1})                     # two records with different majorities
        self.assertEqual((cf["pair_ticks"], cf["pairs"]), (0, 0))               # a mug and a bowl are no piece pair

    def test_the_scope_of_a_row_tells_structure_from_objects(self) -> None:
        # a mug, a wall and a second wall record in one frame: three touching pairs, none positive.  The pair of
        # walls (one descriptor, so its cosine passes) is ``oo``: no in-scope fragment on either side.  Each mug-wall
        # pair is ``ox``.  Precision counts all three as negatives; the scope tells them apart.
        run = Runner("sam2", s1_mode="off", touching=True)
        run.frame("f1", [("BIRTH", frag("fragment:0001", X, 0.0), MUG), ("BIRTH", frag("fragment:0002", Y, 0.05), "wall|1|2"),
                         ("BIRTH", frag("fragment:0003", Y, 0.9), "wall|3|4")])
        for seed in ("f2", "f3", "f4"):
            run.frame(seed, [])
        found = run.read()
        self.assertEqual(found["cf"]["rows"], {"touching:0": 2, "touching:0|positive": 0, "touching:1": 1, "touching:1|positive": 0})
        self.assertEqual(found["cf"]["scope"], {"touching:0|ox": 2, "touching:1|oo": 1})
        (ruled,) = [v for v in m1.summarise({"ep": found})["cf"]["variants"]
                    if len(v["relations"]) == 3 and not v["cosine_condition"]]
        self.assertEqual((ruled["rows"], ruled["precision"], ruled["same_among_xx"]), (3, 0.0, None))
        self.assertEqual(ruled["scope"], {"oo": 1, "mo": 0, "mm": 0, "ox": 2, "mx": 0, "xx": 0})
        self.assertEqual((m1.record_scope(["k1", "k2"], {"k1": MUG, "k2": BOWL}), m1.record_scope(["k1"], {"k1": None})),
                         ("m", "o"))


class Rules(unittest.TestCase):
    def summary(self, front_end: str, a_f: float, a_fg: float) -> dict:
        return {"front_end": front_end, "a": {"F": a_f, "F_kway": a_f, "G": 0.0, "F+G": a_fg}, "cf": None}

    def test_lines(self) -> None:
        for front_end, a_f, a_fg, included, proceeds in (
                ("instance", 0.10, 0.12, False, True),      # at the line; G adds 0.02
                ("instance", 0.09, 0.13, False, False),     # G adds 0.04: not included, F alone is below 0.10
                ("instance", 0.06, 0.12, True, True),       # G adds 0.06: included
                ("sam2", 0.23, 0.38, True, False),          # included, below 0.39
                ("sam2", 0.23, 0.40, True, True)):
            body = self.summary(front_end, a_f, a_fg)
            if front_end == "sam2":
                body["cf"] = {"variants": [{"relations": ["nested", "overlapping", "touching"], "cosine_condition": False,
                                            "precision": 0.6, "b_tick": 0.5, "b_pair": 0.9, "b_first": 0.85}]}
            ruled = m1.decision(body, cf_line_quantity="b_pair")
            self.assertEqual((ruled["g_included"], ruled["proceeds"]), (included, proceeds), (front_end, a_f, a_fg))
            if front_end == "sam2":
                self.assertTrue(ruled["cf"]["built"])

    def test_cf_needs_recall_and_precision(self) -> None:
        body = self.summary("sam2", 0.4, 0.4)
        for precision, recall, built in ((0.5, 0.88, True), (0.49, 0.95, False), (0.9, 0.87, False)):
            body["cf"] = {"variants": [{"relations": ["nested", "overlapping", "touching"], "cosine_condition": False,
                                        "precision": precision, "b_tick": recall, "b_pair": 1.0, "b_first": 1.0}]}
            self.assertEqual(m1.decision(body, cf_line_quantity="b_tick")["cf"]["built"], built)

    def test_the_configuration_states_the_registered_constants(self) -> None:
        m1.validate_protocol(CONFIG)
        self.assertEqual(CONFIG["m1"]["cf_line_quantity"], "b_pair")            # ruled by the user on 2026-12-08
        self.assertEqual(CONFIG["m1"]["a_min"], {"instance": 0.10, "sam2": 0.39})
        # the lines follow from the registered gap and shortfall at the factor 0.57
        for front_end, gap, shortfall in (("instance", 0.051, 0.003), ("sam2", 0.116, 0.026)):
            self.assertEqual(round(shortfall / (m1.REALISED_FACTOR * gap), 2), m1.A_MIN[front_end])
        self.assertEqual(round(0.0175 / (m1.REALISED_FACTOR * 0.035), 2), m1.CF_B_MIN)
        for path, value in ((("m1", "a_min", "sam2"), 0.3), (("m1", "g_min_added"), 0.01), (("m1", "cf_b_min"), 0.5),
                            (("candidates", "cf_relations"), ["nested"]), (("m1", "cf_line_quantity"), "b_best")):
            moved = copy.deepcopy(CONFIG)
            block = moved
            for name in path[:-1]:
                block = block[name]
            block[path[-1]] = value
            with self.assertRaises(m1.P2ReadingError):
                m1.validate_protocol(moved)


if __name__ == "__main__":
    unittest.main()
