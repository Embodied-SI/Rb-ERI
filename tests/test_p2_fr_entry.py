"""F-R entry points: the house list, the run specs of the three arms, the job around ``p2_03b_job.run_job`` and the
trial report on hand-made job directories (docs/reviews/2026-12-19_p2_sam2_fr_registration.md).  Nothing here runs the
frozen memory or reads a released file."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "ops" / "p2", ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import p2_common as common  # noqa: E402
import p2_fr  # noqa: E402
import p2_fr_job  # noqa: E402
import p2_gr  # noqa: E402
from identity_revision import p2_fr_bonus as bonus  # noqa: E402
from identity_revision import p2_fr_report as report  # noqa: E402
from vsmt import lean_runner as lr  # noqa: E402

from test_p2_02_errors import BOWL, MUG, key, op, record  # noqa: E402
from test_p2_fr_bonus import logits_of, row, stage  # noqa: E402
from test_p2_fr_report import job as p2_job  # noqa: E402
from test_p2_gr_entry import OBSERVE, flag  # noqa: E402

A, B = report.TRIAL_HOUSES
BORN = "born_new_carrier_recalled"


def base(house: str, released: Path | str, *, set_name: str = "p2_dev", frames: int = 4, events: int = 1) -> dict[str, Any]:
    return {"episode_id": house, "seed": 7, "set": set_name, "frames": frames, "events": events,
            "released": {"frozen": str(released)}}


def observe_of(house: str) -> dict[str, Any]:
    return {**OBSERVE, "episode_id": house, "arm_frozen": "VSMT-lean", "frozen_root": "/frozen"}


class Specs(unittest.TestCase):
    def spec(self, arm: str) -> dict[str, Any]:
        return p2_fr.run_spec(base(A, "/runs/observe", frames=1824, events=5), observe_of(A), arm=arm, out=Path("/fr"),
                              commit="b" * 40)

    def test_every_arm_replays_the_released_spec_on_its_own_cache(self):
        for arm in p2_fr.ARMS:
            spec = self.spec(arm)
            for name in ("--cache-root", "--episode-root", "--geometry-root", "--episode-id", "--arm", "--mask-source", "--heads"):
                self.assertEqual(flag(spec["audit_argv"], name), flag(OBSERVE["audit_argv"], name))
            self.assertEqual(spec["read_paths"], OBSERVE["read_paths"])
            self.assertEqual(Path(spec["out"]), Path("/fr/jobs") / arm / A / "s7" / "run")
            self.assertEqual((spec["phase"], spec["arm"], spec["fr_arm"], spec["reading"], spec["side_file"]),
                             ("p2_fr", "observe", arm, False, None))
            self.assertEqual((spec["job_id"], spec["frames"], spec["events"], spec["our_commit"]),
                             (f"p2_fr/sam2/p2_dev/{A}/s7/{arm}", 1824, 5, "b" * 40))
            self.assertNotIn("gr_arm", spec)

    def test_the_pinned_arms_name_the_released_job_and_the_bonus_arms_carry_the_block(self):
        control, neutral, arm = (self.spec(name) for name in ("control", "F-R0", "F-R"))
        released = str(Path("/runs/observe") / "p2_job.json")
        self.assertEqual((control["reference_job"], neutral["reference_job"], arm["reference_job"]), (released, released, None))
        self.assertNotIn("fr_bonus", control)
        self.assertEqual(neutral["fr_bonus"], {"arm": "F-R0", "bonus": 0.0, "min_distance_m": 3.0})
        self.assertEqual(arm["fr_bonus"], {"arm": "F-R", "bonus": 2.0, "min_distance_m": 3.0})

    def test_control_and_the_neutral_arm_run_only_in_the_trial(self):
        self.assertEqual(p2_fr.arms_of(argparse.Namespace(arm=["control", "F-R0", "F-R", "F-R"], trial=True)),
                         ["control", "F-R0", "F-R"])
        self.assertEqual(p2_fr.arms_of(argparse.Namespace(arm=["F-R"], trial=False)), ["F-R"])
        with self.assertRaisesRegex(common.EntryRefusal, "only on the trial houses"):
            p2_fr.arms_of(argparse.Namespace(arm=["F-R", "F-R0"], trial=False))
        with self.assertRaisesRegex(common.EntryRefusal, "unknown arms"):
            p2_fr.arms_of(argparse.Namespace(arm=["O-G"], trial=True))

    def test_the_trial_is_the_two_registered_houses(self):
        listed = [base(house, "/x") for house in (A, "procthor10k-0.1.2-train-00086", B)]
        self.assertEqual([j["episode_id"] for j in p2_fr.selected(listed, trial=True)], [A, B])
        self.assertEqual(len(p2_fr.selected(listed, trial=False)), 3)
        with self.assertRaisesRegex(common.EntryRefusal, "trial houses"):
            p2_fr.selected(listed[:2], trial=True)


class Houses(unittest.TestCase):
    """``event_houses`` on released directories of a temporary root (two houses per set, one of them without events)."""

    def listing(self, root: Path, counts: dict[str, list[int]]):
        def base_jobs(args: argparse.Namespace, commit: str | None) -> list[dict[str, Any]]:
            self.assertIsNone(args.episode)
            jobs = []
            for n, events in enumerate(counts[args.set]):
                released = root / args.set / f"house-{n}"
                released.mkdir(parents=True, exist_ok=True)
                common.write_json(released / "p2_job.json", {"analysis": {"continuity": {"events": events}}})
                jobs.append({"episode_id": f"{args.set}-house-{n}", "seed": 7, "frames": 10, "released": {"frozen": str(released)}})
            return jobs

        return base_jobs

    def houses(self, counts: dict[str, list[int]], *, state: str = "done") -> list[dict[str, Any]]:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(p2_gr, "base_jobs", self.listing(Path(tmp), counts)), \
                mock.patch.object(p2_fr.replay, "job_state", lambda path: state):
            return p2_fr.event_houses(argparse.Namespace(p2_03b_out="/runs", out="/fr", frozen_root=None, episode=["x"]), "c" * 40)

    def test_only_houses_with_events_are_listed_and_the_counts_must_be_the_registered_ones(self):
        with mock.patch.object(report, "HOUSES_BY_SET", {"p2_dev": 1, "p2_dev2": 2}), mock.patch.object(report, "EVENTS", 6):
            found = self.houses({"p2_dev": [0, 3], "p2_dev2": [1, 2]})
        self.assertEqual([(j["episode_id"], j["set"], j["events"]) for j in found],
                         [("p2_dev-house-1", "p2_dev", 3), ("p2_dev2-house-0", "p2_dev2", 1), ("p2_dev2-house-1", "p2_dev2", 2)])
        with self.assertRaisesRegex(common.EntryRefusal, "not the registered"):
            self.houses({"p2_dev": [0, 3], "p2_dev2": [1, 2]})
        self.assertEqual((p2_fr.SETS, report.HOUSES_BY_SET, report.EVENTS), (("p2_dev", "p2_dev2"), {"p2_dev": 37, "p2_dev2": 35}, 158))

    def test_a_released_job_that_is_not_done_is_refused(self):
        with self.assertRaisesRegex(common.EntryRefusal, "is failed, not done"):
            self.houses({"p2_dev": [1], "p2_dev2": [1]}, state="failed")


FRAMES = [stage(1, [row("a", "e:old", retracted=False, distance=0.5)]),
          stage(2, [row("a", "e:old", retracted=True, distance=7.25)])]
LOG = [record(1, [op("BIND", "e:old", "a")]), record(2, [op("REACTIVATE", "e:old", "a")])]


class Stub:
    def association_and_birth_logits(self, stage_a):
        return logits_of(stage_a)


class Job(unittest.TestCase):
    """``p2_fr_job.run_job`` with ``p2_03b_job.run_job`` replaced by a stand-in that asks the runner of this checkout
    for the logits of two hand-made frames and writes the history log."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.addCleanup(setattr, lr, "_association_logits", lr._association_logits)  # ``install`` replaces it
        self.enterContext(mock.patch.object(sys, "path", list(sys.path)))  # ``frozen_paths`` reorders it
        self.logits: list[dict[str, Any]] = []

    def stand_in(self, log: list[dict[str, Any]]):
        def run_job(spec: dict[str, Any]) -> dict[str, Any]:
            for frame, logged in zip(FRAMES, LOG):
                self.logits.append(lr._association_logits(spec["arm_frozen"], {}, {**frame, "frame_digest": logged["frame_digest"]},
                                                          Stub()))
            common.write_json_gz(self.out / "history.json.gz", {"transaction_log": log})
            return {"frames": len(log), "outputs": {"history.json.gz": "0" * 64}}

        return run_job

    def spec(self, block: dict[str, Any] | None) -> dict[str, Any]:
        spec = {"job_id": "p2_fr/sam2/p2_dev/x/s7/F-R", "episode_id": "x", "arm_frozen": "VSMT-lean",
                "frozen_root": str(ROOT), "out": str(self.out), "our_commit": "c" * 40}
        return spec if block is None else {**spec, "fr_bonus": block}

    def test_the_bonus_block_installs_the_hook_and_the_summary_is_written(self):
        with mock.patch.object(p2_fr_job.stage, "run_job", self.stand_in(LOG)):
            result = p2_fr_job.run_job(self.spec({"arm": "F-R", **bonus.ARMS["F-R"]}))
        self.assertEqual([next(iter(item["association_logits"].values())) for item in self.logits], [-1.5, 0.5])
        written = common.load_json(self.out / "fr_bonus.json")
        self.assertEqual({name: written[name] for name in ("episode_id", "fr_arm", "frames", "frames_seen", "rows_raised",
                                                           "binds_on_raised_rows", "binds_below_birth", "setting")},
                         {"episode_id": "x", "fr_arm": "F-R", "frames": 2, "frames_seen": 2, "rows_raised": 1,
                          "binds_on_raised_rows": 1, "binds_below_birth": 1, "setting": bonus.ARMS["F-R"]})
        self.assertEqual((written["binds"][0]["tick"], written["binds"][0]["atom"]), (2, "REACTIVATE"))
        self.assertEqual(result["outputs"]["fr_bonus.json"], common.file_sha256(self.out / "fr_bonus.json"))
        self.assertEqual(result["fr_bonus"]["binds_on_raised_rows"], 1)

    def test_a_spec_without_the_block_runs_the_stage_job_unchanged(self):
        before = lr._association_logits
        with mock.patch.object(p2_fr_job.stage, "run_job", self.stand_in(LOG)):
            result = p2_fr_job.run_job(self.spec(None))
        self.assertIs(lr._association_logits, before)
        self.assertEqual([next(iter(item["association_logits"].values())) for item in self.logits], [-1.5, -1.5])
        self.assertEqual(result, {"frames": 2, "outputs": {"history.json.gz": "0" * 64}})
        self.assertFalse((self.out / "fr_bonus.json").exists())

    def test_an_unregistered_setting_or_a_frame_the_hook_missed_fails_the_job(self):
        with mock.patch.object(p2_fr_job.stage, "run_job", self.stand_in(LOG)):
            with self.assertRaisesRegex(common.EntryRefusal, "not a registered F-R setting"):
                p2_fr_job.run_job(self.spec({"arm": "F-R", "bonus": 4.0, "min_distance_m": 3.0}))
            with self.assertRaisesRegex(common.EntryRefusal, "not a registered F-R setting"):
                p2_fr_job.run_job(self.spec({"arm": "F-R9", "bonus": 2.0, "min_distance_m": 3.0}))
        longer = [*LOG, record(3, [])]
        with mock.patch.object(p2_fr_job.stage, "run_job", self.stand_in(longer)):
            with self.assertRaisesRegex(RuntimeError, "the hook saw 2 frames, the run's log holds 3"):
                p2_fr_job.run_job(self.spec({"arm": "F-R", **bonus.ARMS["F-R"]}))


class TrialReport(unittest.TestCase):
    """``p2_fr.py report --trial`` on hand-made released and run directories of the two trial houses."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / "fr"
        self.bases = []
        for house, set_name in ((A, "p2_dev"), (B, "p2_dev2")):
            released = self.root / "released" / house
            common.write_json(released / "p2_job.json", p2_job(house, [(MUG, 2, BORN)]))
            common.write_json(released / "job_spec.json", observe_of(house))
            self.bases.append(base(house, released, set_name=set_name, frames=2))
        self.enterContext(mock.patch.object(p2_fr, "event_houses", lambda args, commit: list(self.bases)))
        self.enterContext(mock.patch.object(p2_fr.replay, "job_state",
                                            lambda path: "done" if (Path(path) / "receipt.json").is_file() else "new"))

    def run_dir(self, arm: str, house: str, *, kept: bool = True, identical: bool | None = True, binds: bool = True) -> Path:
        path = p2_gr.job_dir(self.out, arm, house, 7, "run")
        common.write_json(path / "receipt.json", {"status": "succeeded", "wall_seconds": 36.0, "peak_rss_mib": 900.0,
                                                  "integrity_identical": identical})
        if arm == "control":
            return path
        common.write_json(path / "p2_job.json", p2_job(house, [(MUG, 2, "kept" if kept else BORN)], idf1=0.51))
        bind = {"tick": 2, "atom": "REACTIVATE", "pair": "c|e1", "fragment_id": "c", "entity_id": "e1", "distance_m": 7.25,
                "logit": -1.5, "birth_logit": -0.25}
        made = [bind] if binds else []
        common.write_json(path / "fr_bonus.json", {
            "episode_id": house, "fr_arm": arm, "frames": 2, "frames_seen": 2, "rows_raised": 1, "frames_with_raised_rows": 1,
            "min_distance_raised_m": 7.25, "binds_on_raised_rows": len(made), "binds_below_birth": len(made),
            "binds_by_atom": {"REACTIVATE": len(made)}, "calls": 4, "arm": "VSMT-lean",
            "setting": bonus.ARMS[arm], "binds": made})
        common.write_json_gz(path / "history.json.gz", {
            "labels": {key("f1", "a"): MUG, key("f1", "b"): BOWL, key("f2", "c"): MUG},
            "transaction_log": [record(1, [op("BIRTH", "e1", "a"), op("BIRTH", "e2", "b")]), record(2, [op("REACTIVATE", "e1", "c")])],
            "recall_births": {}, "oracle_edits_by_tick": {}})
        return path

    def report(self) -> tuple[int, dict[str, Any], str]:
        export = self.root / "export.json"
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = p2_fr.main(["report", "--trial", "--p2-03b-out", str(self.root / "released"), "--out", str(self.out),
                               "--export", str(export)])
        return code, json.loads(export.read_text(encoding="utf-8")), text.getvalue()

    def test_a_clean_trial_passes_and_reports_events_binds_and_the_prediction(self):
        for house in (A, B):
            for arm in ("control", "F-R0"):
                self.run_dir(arm, house)
        self.run_dir("F-R", A)
        self.run_dir("F-R", B, kept=False, binds=False)
        code, export, text = self.report()
        self.assertEqual(code, 0, text)
        self.assertTrue(export["mechanism_checks"]["passed"])
        self.assertEqual((export["trial"], export["houses"], export["runs_done"], export["events_frozen"]), (True, 2, 2, 2))
        events = export["effects"]["events"]
        self.assertEqual((events["kept"], events["net_gain"], [e["episode_id"] for e in events["gained"]]),
                         ({"frozen": 0, "F-R": 1}, 1, [A]))
        self.assertIsNone(export["effects"]["reading"])
        self.assertEqual(export["effects"]["binds"]["by_class"]["same_object"], 1)
        self.assertEqual((export["binds"][0]["episode_id"], export["binds"][0]["class"]), (A, "same_object"))
        self.assertEqual(export["bonus"], {"rows_raised": 2, "frames_with_raised_rows": 2, "binds_on_raised_rows": 1,
                                           "binds_below_birth": 1})
        self.assertEqual([r["episode_id"] for r in export["pinned_runs"]["F-R0"]], [A, B])
        self.assertEqual(export["resources"]["F-R"], {"jobs": 2, "frames": 4, "job_hours": 0.02, "peak_rss_mib": 900.0})
        self.assertEqual(export["predicted_run"]["frames_left"], 0)
        self.assertEqual(export["per_house"][A]["F-R"]["bonus"]["binds_on_raised_rows"], 1)
        self.assertEqual(export["registration"], "docs/reviews/2026-12-19_p2_sam2_fr_registration.md")

    def test_a_missing_run_or_a_differing_memory_withholds_the_reads(self):
        for house in (A, B):
            self.run_dir("control", house)
            self.run_dir("F-R0", house, identical=house == A)
        self.run_dir("F-R", A)
        code, export, text = self.report()
        self.assertEqual(code, 3, text)
        failed = [name for name, item in export["mechanism_checks"]["checks"].items() if not item["passed"]]
        self.assertEqual(failed, ["hook_neutral", "runs_complete"])
        self.assertIsNone(export["effects"])
        self.assertIn("ruling 88", export["effects_withheld"])


if __name__ == "__main__":
    unittest.main()
