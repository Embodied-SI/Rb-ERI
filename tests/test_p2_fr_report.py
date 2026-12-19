"""F-R report: event rows and their table, the bind classes, the mechanism checks and the registered reading
(docs/reviews/2026-12-19_p2_sam2_fr_registration.md)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from identity_revision import p2_fr_bonus as bonus  # noqa: E402
from identity_revision import p2_fr_report as report  # noqa: E402
from identity_revision import p2_gr_report as gr_report  # noqa: E402

from test_p2_02_errors import BOWL, MUG, WALL, key, op, record  # noqa: E402
from test_p2_gr_report import job as gr_job  # noqa: E402

A, B = report.TRIAL_HOUSES
HOUSES = [f"procthor10k-0.1.2-train-{n:05d}" for n in range(1, 7)]
BORN = "born_new_carrier_recalled"
OTHER = "bound_to_other_object"


def job(house: str, events: list[tuple[str, int, str]], *, idf1: float = 0.5, node_f1: float = 0.6) -> dict:
    """A ``p2_job.json`` with the 102-0 events ``(object, tick, category)``."""

    out = gr_job(house, idf1=idf1, node_f1=node_f1)
    out["analysis"]["per_event"] = [{"object": name, "tick": tick, "category": category, "carriers_conflated": False,
                                     "hc10": category == "kept", "hc_end": category == "kept"}
                                    for name, tick, category in events]
    out["analysis"]["continuity"] = {"events": len(events)}
    return out


def both(house: str, events: list[tuple[str, int, str, str]], *, d_idf1: float = 0.0, d_node: float = 0.0):
    """Rows and event rows of one house: ``events`` are ``(object, tick, category in frozen, category in F-R)``."""

    frozen = job(house, [(n, t, c) for n, t, c, _ in events])
    arm = job(house, [(n, t, c) for n, t, _, c in events], idf1=0.5 + d_idf1, node_f1=0.6 + d_node)
    rows = [report.job_row(frozen, arm=report.CONTROL), report.job_row(arm, arm=report.ARM)]
    return rows, report.event_rows(frozen, arm=report.CONTROL) + report.event_rows(arm, arm=report.ARM)


def houses(gains: int, losses: int = 0, *, d_idf1: float = 0.0, d_node: float = 0.0):
    """Six houses; the first ``gains`` gain one event, the next ``losses`` lose one, the rest keep theirs born."""

    rows, events = [], []
    for n, house in enumerate(HOUSES):
        change = (BORN, "kept") if n < gains else (("kept", BORN) if n < gains + losses else (BORN, BORN))
        r, e = both(house, [(MUG, 100 + n, *change), (BOWL, 200 + n, OTHER, OTHER)], d_idf1=d_idf1, d_node=d_node)
        rows += r
        events += e
    return rows, events


class Rows(unittest.TestCase):
    def test_a_row_is_the_gr_row_under_this_readings_arm(self):
        row = report.job_row(job(A, []), arm=report.ARM)
        self.assertEqual((row["arm"], set(row["metrics"])), ("F-R", set(gr_report.METRICS)))
        with self.assertRaisesRegex(report.P2FrReportError, "arm_unknown:O-G"):
            report.job_row(job(A, []), arm="O-G")

    def test_event_rows_carry_the_category_and_the_history_flags(self):
        found = report.event_rows(job(A, [(MUG, 1044, "kept"), (BOWL, 945, BORN)]), arm=report.ARM)
        self.assertEqual(found[0], {"arm": "F-R", "episode_id": A, "object": MUG, "tick": 1044, "category": "kept",
                                    "hc10": True, "hc_end": True})
        self.assertEqual((found[1]["category"], found[1]["hc10"]), (BORN, False))
        with self.assertRaisesRegex(report.P2FrReportError, "category_unknown:lost"):
            report.event_rows(job(A, [(MUG, 1, "lost")]), arm=report.ARM)


class Events(unittest.TestCase):
    def test_the_table_counts_kept_gained_lost_and_the_transitions(self):
        _, events = houses(3, 1)
        table = report.event_table(events)
        self.assertEqual((table["events"], table["houses"]), (12, 6))
        self.assertEqual((table["kept"], table["net_gain"]), ({"frozen": 1, "F-R": 3}, 2))
        self.assertEqual(([e["episode_id"] for e in table["gained"]], [e["episode_id"] for e in table["lost"]]),
                         (HOUSES[:3], [HOUSES[3]]))
        self.assertEqual(table["gained"][0], {"episode_id": HOUSES[0], "object": MUG, "tick": 100, "frozen": BORN, "F-R": "kept"})
        self.assertEqual(table["transitions"], {f"{BORN} -> {BORN}": 2, f"{BORN} -> kept": 3, f"kept -> {BORN}": 1,
                                                f"{OTHER} -> {OTHER}": 6})
        self.assertEqual(table["categories"]["F-R"]["kept"], 3)
        self.assertEqual(table["history_continuity"], {"frozen": {"hc10": 1, "hc_end": 1}, "F-R": {"hc10": 3, "hc_end": 3}})
        self.assertAlmostEqual(table["sign_test_one_sided_p"], 5 / 16)  # at least 3 of 4 at one half

    def test_the_sign_test_is_exact_and_one_sided(self):
        self.assertAlmostEqual(report.sign_test(8, 0), 1 / 256)
        self.assertAlmostEqual(report.sign_test(6, 2), 37 / 256)
        self.assertIsNone(report.sign_test(0, 0))

    def test_the_open_loop_events_are_followed_in_the_houses_read(self):
        statue = next(e for e in report.OPEN_LOOP["gained"] if e[0] == A)
        pillow = next(e for e in report.OPEN_LOOP["gained"] if e[0] == B)
        _, first = both(A, [(statue[1], statue[2], BORN, "kept")])
        _, second = both(B, [(pillow[1], pillow[2], BORN, BORN), (MUG, 365, "kept", "kept")])
        found = report.event_table(first + second)["open_loop"]
        self.assertEqual(found["expected"], {"kept_frozen": 10, "kept_gain": 8, "kept_gain_ceiling": 14})
        self.assertEqual([(e["episode_id"], e["kept"]) for e in found["gained_events"]], [(A, True), (B, False)])
        self.assertEqual(found["gained_events_kept"], 1)
        self.assertEqual(len(report.OPEN_LOOP["gained"]), report.OPEN_LOOP["kept_gain"])

    def test_arms_judged_on_other_events_are_refused(self):
        _, events = houses(1)
        events[-1] = {**events[-1], "tick": 999}  # the last F-R event of the last house
        self.assertEqual(report.houses_with_other_events(events), [HOUSES[-1]])
        with self.assertRaisesRegex(report.P2FrReportError, "events_differ_between_arms"):
            report.event_table(events)
        with self.assertRaisesRegex(report.P2FrReportError, "event_duplicate"):
            report.event_table(events[:2] + events[:1])


class Binds(unittest.TestCase):
    def history(self) -> dict:
        labels = {key("f1", "a"): MUG, key("f1", "b"): BOWL, key("f1", "w"): None, key("f2", "c"): MUG,
                  key("f3", "d"): MUG, key("f3", "e"): MUG, key("f4", "g"): WALL}
        log = [record(1, [op("BIRTH", "e1", "a"), op("BIRTH", "e2", "b"), op("BIRTH", "e3", "w")]),
               record(2, [op("REACTIVATE", "e1", "c")]),          # the mug's own record
               record(3, [op("REACTIVATE", "e2", "d"),            # the bowl's record takes a mug
                          op("BIND", "e3", "e")]),                # a record born on an unlabelled mask takes a mug
               record(4, [op("BIND", "e1", "g")])]                # a mask that is not an object
        return {"labels": labels, "transaction_log": log, "recall_births": {}, "oracle_edits_by_tick": {}}

    def bind(self, tick: int, fragment: str, entity: str, *, logit: float = -1.0, atom: str = "REACTIVATE") -> dict:
        return {"tick": tick, "atom": atom, "pair": f"{fragment}|{entity}", "fragment_id": fragment, "entity_id": entity,
                "distance_m": 5.0, "logit": logit, "birth_logit": -0.5}

    def test_a_bind_is_classified_on_the_state_before_its_frame(self):
        binds = [self.bind(2, "c", "e1"), self.bind(3, "d", "e2", logit=0.25), self.bind(3, "e", "e3", atom="BIND"),
                 self.bind(4, "g", "e1", atom="BIND")]
        found = report.bind_classes(self.history(), binds)
        self.assertEqual([b["class"] for b in found],
                         ["same_object", "other_object", "record_without_majority", "mask_not_an_object"])
        self.assertEqual((found[1]["mask_object"], found[1]["record_object"], found[1]["made_by_bonus"]), (MUG, BOWL, False))
        self.assertEqual(found[0]["made_by_bonus"], True)
        summary = report.bind_summary(found)
        self.assertEqual(summary["by_class"], {"same_object": 1, "other_object": 1, "record_without_majority": 1,
                                               "mask_not_an_object": 1})
        self.assertEqual((summary["binds"], summary["below_birth"], summary["by_atom"]), (4, 3, {"BIND": 2, "REACTIVATE": 2}))
        self.assertEqual(summary["below_birth_by_class"]["other_object"], 0)

    def test_a_bind_at_a_tick_outside_the_log_is_refused(self):
        with self.assertRaisesRegex(report.P2FrReportError, "bind_tick_not_in_log"):
            report.bind_classes(self.history(), [self.bind(9, "c", "e1")])


def summary_of(house: str, *, frames: int = 100, seen: int | None = None, binds: int = 1, distance: float | None = 3.5,
               setting: dict | None = None) -> dict:
    return {"episode_id": house, "frames": frames, "frames_seen": frames if seen is None else seen, "rows_raised": 4,
            "min_distance_raised_m": distance, "binds_on_raised_rows": binds, "binds_below_birth": binds,
            "setting": dict(setting or bonus.ARMS["F-R"])}


def pinned(*, identical: bool = True, seen: int = 100) -> list[dict]:
    return [{"episode_id": house, "final_memory_identical": identical, "frames": 100, "frames_seen": seen}
            for house in report.TRIAL_HOUSES]


class Checks(unittest.TestCase):
    def setUp(self):
        _, first = both(A, [(MUG, 1044, BORN, "kept")])
        _, second = both(B, [(BOWL, 345, BORN, BORN)])
        self.events = first + second

    def trial(self, **changes) -> dict:
        given = dict(houses_registered=[B, A], events_frozen=9, trial=True, control_runs=pinned(), neutral_runs=pinned(),
                     summaries=[summary_of(A), summary_of(B, binds=0, distance=None)], events=self.events)
        given.update(changes)
        return report.mechanism_checks(**given)

    def failed(self, found: dict) -> list[str]:
        return [name for name, item in found["checks"].items() if not item["passed"]]

    def test_a_clean_trial_passes_all_seven(self):
        found = self.trial()
        self.assertTrue(found["passed"])
        self.assertEqual(set(found["checks"]), {"houses", "control_reproduced", "hook_neutral", "bonus_scope", "bonus_acts",
                                                "events_identical", "runs_complete"})
        self.assertEqual(found["checks"]["bonus_scope"]["min_distance_raised_m"], 3.5)

    def test_each_check_fails_on_its_own_fault(self):
        self.assertEqual(self.failed(self.trial(control_runs=pinned(identical=False))), ["control_reproduced"])
        self.assertEqual(self.failed(self.trial(control_runs=pinned()[:1])), ["control_reproduced"])
        self.assertEqual(self.failed(self.trial(neutral_runs=pinned(identical=False))), ["hook_neutral"])
        self.assertEqual(self.failed(self.trial(neutral_runs=pinned(seen=99))), ["hook_neutral"])
        self.assertEqual(self.failed(self.trial(summaries=[summary_of(A, seen=99), summary_of(B)])), ["bonus_scope"])
        self.assertEqual(self.failed(self.trial(summaries=[summary_of(A, distance=3.0), summary_of(B)])), ["bonus_scope"])
        other = {"bonus": 4.0, "min_distance_m": 3.0}
        self.assertEqual(self.failed(self.trial(summaries=[summary_of(A, setting=other), summary_of(B)])), ["bonus_scope"])
        self.assertEqual(self.failed(self.trial(summaries=[summary_of(A, binds=0), summary_of(B, binds=0)])), ["bonus_acts"])
        self.assertEqual(self.failed(self.trial(events=self.events[:-1])), ["events_identical"])
        self.assertEqual(self.failed(self.trial(summaries=[summary_of(A)])), ["runs_complete"])
        self.assertEqual(self.failed(self.trial(houses_registered=[A, HOUSES[0]], summaries=[summary_of(A), summary_of(HOUSES[0])])),
                         ["houses"])

    def test_the_full_run_needs_the_registered_houses_and_events(self):
        names = [f"procthor10k-0.1.2-train-{n:05d}" for n in range(report.HOUSES)]
        given = dict(houses_registered=names, trial=False, control_runs=pinned(), neutral_runs=pinned(),
                     summaries=[summary_of(name) for name in names], events=self.events)
        self.assertTrue(report.mechanism_checks(events_frozen=report.EVENTS, **given)["passed"])
        self.assertEqual(self.failed(report.mechanism_checks(events_frozen=157, **given)), ["houses"])
        short = {**given, "houses_registered": names[:-1], "summaries": given["summaries"][:-1]}
        self.assertEqual(self.failed(report.mechanism_checks(events_frozen=report.EVENTS, **short)), ["houses"])
        self.assertEqual((report.HOUSES, report.EVENTS, sum(report.HOUSES_BY_SET.values())), (72, 158, 72))


class Reading(unittest.TestCase):
    def test_holds_at_four_events_without_a_cost(self):
        rows, events = houses(4)
        found = report.reading(rows, events)
        self.assertEqual((found["net_gain"], found["reading"]), (4, "holds"))
        self.assertEqual(found["rule"], {"kept_gain_at_least": 4, "node_f1_not_below": -0.005, "idf1_not_below": -0.005})
        rows, events = houses(4, d_node=-0.004, d_idf1=-0.004)
        self.assertEqual(report.reading(rows, events)["reading"], "holds")

    def test_no_gain_below_four_whatever_the_cost(self):
        rows, events = houses(3)
        self.assertEqual(report.reading(rows, events)["reading"], "no gain")
        rows, events = houses(4, 1, d_node=0.01)
        self.assertEqual((report.reading(rows, events)["net_gain"], report.reading(rows, events)["reading"]), (3, "no gain"))

    def test_gain_with_cost_when_node_f1_or_idf1_falls(self):
        rows, events = houses(5, d_node=-0.006)
        found = report.reading(rows, events)
        self.assertEqual((found["reading"], found["node_f1"]["within"], found["idf1"]["within"]), ("gain with cost", False, True))
        self.assertAlmostEqual(found["node_f1"]["mean"], -0.006)
        rows, events = houses(5, d_idf1=-0.02)
        self.assertEqual(report.reading(rows, events)["reading"], "gain with cost")

    def test_the_trial_report_gives_the_reads_without_the_reading(self):
        rows, events = houses(4)
        full = report.evaluate(rows, events, [], trial=False)
        self.assertEqual((full["reading"]["reading"], set(full["comparisons"])), ("holds", set(gr_report.METRICS)))
        self.assertEqual(full["events"]["net_gain"], 4)
        self.assertEqual(full["binds"]["binds"], 0)
        trial = report.evaluate(rows, events, [], trial=True)
        self.assertIsNone(trial["reading"])
        self.assertIn("full run", trial["reading_withheld"])


if __name__ == "__main__":
    unittest.main()
