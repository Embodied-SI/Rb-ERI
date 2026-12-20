"""F-RL report: event tables against frozen and F-R, the wrong binds made by the bonus, the gate on F-R's binds, the
mechanism checks and the registered reading (docs/reviews/2026-12-20_p2_sam2_frl_registration.md)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from identity_revision import p2_frl_report as report  # noqa: E402

from test_p2_02_errors import BOWL, MUG  # noqa: E402
from test_p2_fr_report import job  # noqa: E402

A, B = report.TRIAL_HOUSES
HOUSES = [f"procthor10k-0.1.2-train-{n:05d}" for n in range(1, 7)]
BORN = "born_new_carrier_recalled"
OTHER = "bound_to_other_object"


def arms(house: str, categories: dict[str, str], *, d_idf1: float = 0.0, d_node: float = 0.0):
    """Rows and event rows of one house for frozen, F-R and F-RL: one Mug event with the given categories, one Bowl
    event bound to another object in every arm."""

    rows, events = [], []
    for arm, category in categories.items():
        shift = 0.0 if arm == report.CONTROL else 1.0
        j = job(house, [(MUG, 100, category), (BOWL, 200, OTHER)], idf1=0.5 + shift * d_idf1, node_f1=0.6 + shift * d_node)
        rows.append(report.job_row(j, arm=arm))
        events.extend(report.event_rows(j, arm=arm))
    return rows, events


def houses(gains: int, *, d_idf1: float = 0.0, d_node: float = 0.0):
    rows, events = [], []
    for n, house in enumerate(HOUSES):
        kept = "kept" if n < gains else BORN
        r, e = arms(house, {report.CONTROL: BORN, report.FR: "kept" if n < 1 else BORN, report.ARM: kept},
                    d_idf1=d_idf1, d_node=d_node)
        rows += r
        events += e
    return rows, events


def bind(cls: str, *, made: bool = True, episode: str = A, tick: int = 5, pair: str = "c|e1", logit: float = -1.0) -> dict:
    return {"episode_id": episode, "tick": tick, "atom": "REACTIVATE", "pair": pair, "logit": logit,
            "birth_logit": 0.0 if made else -2.0, "class": cls, "made_by_bonus": made}


class Events(unittest.TestCase):
    def test_tables_against_frozen_and_against_f_r(self):
        _, events = houses(4)
        table = report.event_table(events, arm=report.ARM, control=report.CONTROL)
        self.assertEqual((table["kept"], table["net_gain"]), ({"frozen": 0, "F-RL": 4}, 4))
        against = report.event_table(events, arm=report.ARM, control=report.FR)
        self.assertEqual((against["kept"], against["net_gain"], len(against["gained"]), len(against["lost"])),
                         ({"F-R": 1, "F-RL": 4}, 3, 3, 0))
        self.assertEqual(against["gained"][0], {"episode_id": HOUSES[1], "object": MUG, "tick": 100, "F-R": BORN,
                                                "F-RL": "kept"})

    def test_arms_judged_on_other_events_are_refused(self):
        _, events = houses(1)
        events[-1] = {**events[-1], "tick": 999}
        self.assertEqual(report.houses_with_other_events(events, arm=report.ARM, control=report.CONTROL), [HOUSES[-1]])
        with self.assertRaisesRegex(report.P2FrlReportError, "events_differ_between_arms"):
            report.event_table(events, arm=report.ARM, control=report.CONTROL)


class Binds(unittest.TestCase):
    def test_wrong_binds_made_by_the_bonus_are_other_objects_and_non_objects_below_birth(self):
        binds = [bind("same_object"), bind("other_object"), bind("mask_not_an_object"), bind("other_object", made=False),
                 bind("record_without_majority")]
        self.assertEqual(report.wrong_made_by_bonus(binds), 2)
        self.assertEqual(report.FR_RESULT["wrong_binds_made_by_bonus"], 140)
        self.assertEqual(report.READING["wrong_binds_made_by_bonus_at_most"], 70)

    def test_the_gate_is_read_on_f_r_binds_it_met_in_the_same_state(self):
        fr_binds = [bind("other_object", tick=5), bind("other_object", tick=6), bind("same_object", tick=7),
                    bind("mask_not_an_object", tick=8, logit=-0.5), bind("other_object", tick=9, made=False)]
        rows = {A: [{"tick": 5, "pair": "c|e1", "logit": -1.0, "raised": False},
                    {"tick": 6, "pair": "c|e1", "logit": -1.0, "raised": True},
                    {"tick": 7, "pair": "c|e1", "logit": -1.0, "raised": True},
                    {"tick": 8, "pair": "c|e1", "logit": -0.75, "raised": False}]}
        found = report.gate_on_fr_binds(fr_binds, rows)["by_class"]
        self.assertEqual(found, {"mask_not_an_object": {"binds": 1, "matched": 0, "raised_by_gate": 0},
                                 "other_object": {"binds": 2, "matched": 2, "raised_by_gate": 1},
                                 "same_object": {"binds": 1, "matched": 1, "raised_by_gate": 1}})


def summary(episode: str, **change: Any) -> dict[str, Any]:
    out = {"episode_id": episode, "frames": 10, "frames_seen": 10, "setting": {"bonus": 2.0, "min_distance_m": 3.0},
           "gate_sha256": "g" * 64, "tau": 0.6, "min_p_raised": 0.7, "max_p_not_raised": 0.4, "min_distance_scope_m": 3.5,
           "scope_rows": 12, "rows_raised": 3}
    out.update(change)
    return out


def run(episode: str, identical: bool = True, **extra: Any) -> dict[str, Any]:
    return {"episode_id": episode, "final_memory_identical": identical, **extra}


class Checks(unittest.TestCase):
    def checks(self, *, summaries=None, binds=None, neutral=None, gate="g" * 64) -> dict[str, Any]:
        _, events = arms(A, {report.CONTROL: BORN, report.ARM: "kept"})
        _, more = arms(B, {report.CONTROL: BORN, report.ARM: BORN})
        return report.mechanism_checks(
            houses_registered=[A, B], events_frozen=4, trial=True, control_runs=[run(A), run(B)],
            neutral_runs=neutral if neutral is not None else [run(A, frames=10, frames_seen=10), run(B, frames=10, frames_seen=10)],
            summaries=summaries if summaries is not None else [summary(A), summary(B)],
            binds=binds if binds is not None else [bind("same_object")], events=events + more, gate_sha256=gate)

    def test_a_clean_trial_passes(self):
        found = self.checks()
        self.assertTrue(found["passed"], found)
        self.assertEqual(found["checks"]["bonus_scope"]["rows_raised"], 6)

    def test_each_check_fails_on_its_own_fault(self):
        cases = {
            "bonus_scope": dict(summaries=[summary(A, max_p_not_raised=0.65), summary(B)]),
            "hook_neutral": dict(neutral=[run(A, frames=10, frames_seen=10), run(B, False, frames=10, frames_seen=10)]),
            "bonus_acts": dict(binds=[bind("same_object", made=False)]),
            "runs_complete": dict(summaries=[summary(A)]),
        }
        for name, change in cases.items():
            found = self.checks(**change)
            failed = [n for n, item in found["checks"].items() if not item["passed"]]
            self.assertEqual(failed, [name], name)
        found = self.checks(gate="h" * 64)
        self.assertFalse(found["checks"]["bonus_scope"]["setting_and_gate_registered"])

    def test_scope_kept_reads_tau_and_distance(self):
        self.assertTrue(report.scope_kept(summary(A)))
        self.assertTrue(report.scope_kept(summary(A, min_p_raised=None, max_p_not_raised=None)))
        self.assertFalse(report.scope_kept(summary(A, min_p_raised=0.55)))
        self.assertFalse(report.scope_kept(summary(A, min_distance_scope_m=3.0)))
        self.assertFalse(report.scope_kept(summary(A, tau=None)))


class Reading(unittest.TestCase):
    def read(self, gains: int, wrong: int, *, d_idf1: float = 0.0, d_node: float = 0.0) -> dict[str, Any]:
        rows, events = houses(gains, d_idf1=d_idf1, d_node=d_node)
        binds = [bind("other_object") for _ in range(wrong)] + [bind("same_object")]
        return report.reading(rows, events, binds)

    def test_the_four_outcomes(self):
        self.assertEqual(self.read(4, 70)["reading"], "selective")
        self.assertEqual(self.read(4, 71)["reading"], "not selective")
        self.assertEqual(self.read(3, 0)["reading"], "no gain")
        self.assertEqual(self.read(4, 10, d_idf1=-0.006)["reading"], "gain with cost")
        self.assertEqual(self.read(4, 10, d_node=-0.006)["reading"], "gain with cost")

    def test_the_reading_reports_its_inputs(self):
        found = self.read(5, 12, d_idf1=-0.002)
        self.assertEqual((found["net_gain"], found["wrong_binds_made_by_bonus"], found["kept"]),
                         (5, 12, {"frozen": 0, "F-RL": 5}))
        self.assertAlmostEqual(found["idf1"]["mean"], -0.002)
        self.assertEqual(found["fr"], report.FR_RESULT)

    def test_evaluate_withholds_the_reading_on_the_trial_and_compares_with_f_r(self):
        rows, events = houses(4)
        found = report.evaluate(rows, events, [bind("same_object")], trial=True, fr=True)
        self.assertIsNone(found["reading"])
        self.assertEqual(found["against_fr"]["events"]["net_gain"], 3)
        self.assertNotIn("against_fr", report.evaluate(rows, events, [], trial=False, fr=False))


if __name__ == "__main__":
    unittest.main()
