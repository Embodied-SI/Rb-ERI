"""The P2-S3 entry after round r0 (``ops/p2/p2_03c_s3_learn.py``): the job specs of the selection runs and of
round r1, training t0 and t1 from streams, the S-sel reading and what each step waits for, on fixture jobs in a
temporary directory.

The houses are the training and selection houses of the instance front end (205 and 47).  Streams hold the
separable rows of ``test_p2_03b_heads`` with the CR columns; job files are written by hand.  CPU only.
"""
from __future__ import annotations

import functools
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_03c_s3_learn as entry  # noqa: E402
import test_p2_03b_heads as base_heads  # noqa: E402  (separable_groups)
import test_p2_03c_heads as head_fixture  # noqa: E402  (with_columns)
import test_p2_03c_learned as learned_fixture  # noqa: E402  (write_stream)
from identity_revision import p2_03_rule as rule  # noqa: E402
from identity_revision import p2_03c_harvest as harvest  # noqa: E402
from identity_revision import p2_03c_heads as heads  # noqa: E402

common, stage = entry.common, entry.stage
FRONT = "instance"
GIB = 1024 ** 3
AGREEMENT = {"registered:split": {"rows": 10, "positives": 2, "accepted": 3, "accepted_positive": 2, "false_accept": 1,
                                  "false_refuse": 0}}


def job_file(job: dict, *, idf1: float, digest: str = "d0", learned_block: dict | None = None) -> dict:
    """``p2_job.json`` of a done job, as far as the S-sel reading reads it."""

    report = {block: {field: 0.5} for block, field in rule.FIRST_PAPER_FIELDS.values()}
    analysis: dict = {"oracle": {"splits": 0, "merge_events": 0}}
    for block, field in rule.P2_FIELDS.values():
        analysis.setdefault(block, {})[field] = 0.5
    analysis["idf1"]["idf1"] = idf1
    frozen = job["arm"] == "observe"
    summary = {"executed": {}} if frozen else {"executed": {"split": 1}, "learned": {"agreement": AGREEMENT}}
    body = {"arm": job["arm"], "front_end": job["front_end"], "phase": job["phase"], "episode_id": job["episode_id"],
            "seed": job["seed"], "initialisation": job["initialisation"], "types": [] if frozen else ["split", "merge"],
            "first_paper": {"report": report, "final_memory_digest": digest}, "analysis": analysis,
            "observer": {"summary": summary, "counts": {}, "journal": {"splits": 0, "merges": 0, "repairs_changing_memory": 0}}}
    if job.get("revision"):
        body["revision"] = job["revision"]
    if learned_block is not None:
        body["learned"] = learned_block
    return body


class Entry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(setattr, stage, "JOB_SCRIPT", stage.JOB_SCRIPT)
        self.addCleanup(entry._TABLES.clear)
        self.out = Path(self.tmp.name) / "out"
        common.write_json(self.out / "steps" / "checks_b1.json", {"initialisation": {"chosen": "b"}})
        common.write_json(self.out / "steps" / f"p2_03c_m1_{FRONT}.json", {
            "proceeds": True, "jobs_commit": "c0ffee0", "rules": {"g_included": True, "a": 0.45, "cf": None}})
        common.write_json(self.out / "steps" / f"p2_03c_2_gate_{FRONT}.json", {"passed": True})
        self.namespace = entry.argparse.Namespace(out=str(self.out), data_root=str(Path(self.tmp.name) / "data"),
                                                  allow_dirty=True, frozen_root=None, workers=None)
        self.ctx = stage.context(self.namespace)
        self.config = entry.load_config()
        self.found = entry.setting(self.ctx, self.config, FRONT)

    def args(self, *extra: str) -> list[str]:
        return [*extra, "--front-end", FRONT, "--out", str(self.out), "--data-root", str(Path(self.tmp.name) / "data"),
                "--allow-dirty"]

    def step(self, name: str) -> dict:
        return common.load_json(self.out / "steps" / f"{name}_{FRONT}.json")

    def write_step(self, name: str, body: dict) -> None:
        common.write_json(self.out / "steps" / f"{name}_{FRONT}.json", body)

    def write_s_sel(self, *, chosen: str = "U", w: float = 0.47, u: float = 0.49, identical: int = 2,
                    passed: bool = True) -> None:
        """The S-sel step as far as round r1 and training t1 read it."""

        self.write_step("p2_03c_s3_s_sel", {"passed": passed, "integrity": {"all_refused": {"jobs": 2, "identical": identical}},
                                            "configuration": {"chosen": chosen, "mean_idf1": {"W": w, "U": u}}})

    def write_payload(self, configuration: str, round_name: str = "t0", seed: int = 7) -> Path:
        path = entry.heads_file(self.out, FRONT, round_name, configuration, seed)
        common.write_json(path, {"configuration": configuration, "seed": seed, "round": round_name})
        return path

    def write_done(self, job: dict, *, groups: list | None = None, body: dict | None = None, peak_mib: float = 1024.0,
                   receipt: dict | None = None) -> None:
        """A done job: its stream (when ``groups`` is given), its job file (when ``body`` is) and its receipt."""

        folder = Path(job["out"])
        outputs = {}
        if groups is not None:
            learned_fixture.write_stream(folder / harvest.ROWS_FILE, groups)
            outputs[harvest.ROWS_FILE] = common.file_sha256(folder / harvest.ROWS_FILE)
        if body is not None:
            common.write_json(folder / "p2_job.json", body)
            outputs["p2_job.json"] = common.file_sha256(folder / "p2_job.json")
        common.write_json(folder / "receipt.json", {"status": "succeeded", "wall_seconds": 36.0, "peak_rss_mib": peak_mib,
                                                    "outputs": outputs, **(receipt or {})})

    def rows_of(self, episode: str) -> list:
        return head_fixture.with_columns(base_heads.separable_groups([episode], ticks=2))

    # ---- job specs ----

    def test_the_selection_sets_and_round_r1(self) -> None:
        with self.assertRaisesRegex(common.EntryRefusal, "train --round t0 first"):
            entry.selection_jobs(self.ctx, self.config, FRONT, self.found)
        payloads = {configuration: self.write_payload(configuration) for configuration in heads.CONFIGURATIONS}
        sets = entry.selection_jobs(self.ctx, self.config, FRONT, self.found)
        houses = self.found["houses"]["selection"]
        self.assertEqual({name: len(jobs) for name, jobs in sets.items()}, {"frozen": 47, "W": 47, "U": 47, "all_refused": 2})
        leaf = self.out / "jobs" / "p2_03c_s3_sel" / FRONT / "train" / houses[0] / "s7"
        frozen, w, refused = sets["frozen"][0], sets["W"][0], sets["all_refused"][0]
        self.assertEqual((Path(frozen["out"]), frozen["arm"], frozen["types"], frozen["initialisation"], frozen["label_rows"],
                          frozen["side_file"]), (leaf / "observe", "observe", [], "a", False, None))
        self.assertEqual((Path(w["out"]), w["arm"], w["seed"], w["types"], w["initialisation"], w["label_rows"]),
                         (leaf / "CR-b-W", "CR", 7, None, "b", True))
        self.assertEqual(w["revision"], {"variant": "archived", "constrained": {"arm": "CR", "families": ["F", "G"]}})
        self.assertEqual(w["learned"], {"round": "sel", "configuration": "W", "head_seed": 7, "payload": str(payloads["W"]),
                                        "payload_sha256": common.file_sha256(payloads["W"]), "refuse": "none",
                                        "frozen_job": None})
        self.assertIsNone(w["heads_payload"])                                # the P2-03b payload slot stays empty
        self.assertEqual(sets["U"][0]["learned"]["payload"], str(payloads["U"]))
        self.assertEqual([job["episode_id"] for job in sets["all_refused"]], houses[:2])
        self.assertEqual((Path(refused["out"]), refused["learned"]["refuse"], refused["learned"]["frozen_job"]),
                         (leaf / "CR-b-W-refuse_all", "all", str(leaf / "observe")))
        r1 = entry.r1_jobs(self.ctx, self.config, FRONT, self.found, "U")
        self.assertEqual(([job["episode_id"] for job in r1], r1[0]["learned"]["round"], r1[0]["learned"]["payload"]),
                         (self.found["houses"]["training"], "r1", str(payloads["U"])))
        self.assertEqual(Path(r1[0]["out"]).parts[-6:], ("p2_03c_s3_r1", FRONT, "train", r1[0]["episode_id"], "s7", "CR-b-U"))
        with self.assertRaisesRegex(common.EntryRefusal, "train --round t1 first"):
            entry.selection_t1_jobs(self.ctx, self.config, FRONT, self.found, "U")
        t1_payload = self.write_payload("U", "t1")                           # head seed 7 of the five t1 seeds
        t1 = entry.selection_t1_jobs(self.ctx, self.config, FRONT, self.found, "U")
        self.assertEqual([job["episode_id"] for job in t1], houses)
        self.assertEqual(Path(t1[0]["out"]).parts[-6:], ("p2_03c_s3_sel_t1", FRONT, "train", houses[0], "s7", "CR-b-U"))
        self.assertEqual(t1[0]["learned"], {"round": "sel_t1", "configuration": "U", "head_seed": 7, "payload": str(t1_payload),
                                            "payload_sha256": common.file_sha256(t1_payload), "refuse": "none",
                                            "frozen_job": None})
        self.assertNotEqual(t1[0]["learned"]["payload_sha256"], sets["U"][0]["learned"]["payload_sha256"])
        for job in (frozen, w, r1[0], t1[0]):
            for path in job["read_paths"]:
                self.assertNotIn("validation", path)

    def test_each_job_set_waits_for_the_step_before_it(self) -> None:
        ran: list[tuple[str, int, str, int | None]] = []

        def run_jobs(ctx: dict, given: list, *, step: str) -> dict:
            ran.append((step, len(given), stage.JOB_SCRIPT.name, ctx["args"].workers))
            return {"complete": True}

        def run(*command: str) -> int:
            return entry.main(self.args(*command, "--frozen-root", "w"))

        selection = [self.found["r0"][episode] for episode in self.found["houses"]["selection"]]
        with mock.patch.object(stage, "run_jobs", side_effect=run_jobs), \
                mock.patch.object(common, "resources", return_value={"vcpu": 32, "memory_bytes": 60 * GIB}):
            self.assertEqual(run("frozen"), 2)                                # the r0 jobs of the houses are not done
            for job in selection:
                self.write_done(job, peak_mib=2048.0)
            self.assertEqual(run("frozen"), 0)
            self.assertEqual(run("select"), 2)                                # no t0 step
            self.write_step("p2_03c_s3_train_t0", {})
            for configuration in heads.CONFIGURATIONS:
                self.write_payload(configuration)
            self.assertEqual(run("select"), 2)                                # the frozen jobs are not done
            sets = entry.selection_jobs(self.ctx, self.config, FRONT, self.found)
            for job in sets["frozen"]:
                self.write_done(job)
            self.assertEqual(run("select"), 0)                                # 1.25 x 2 GiB = 2.5 GiB: 20 workers
            self.assertEqual(run("harvest-r1"), 2)                            # no S-sel step
            self.write_s_sel(identical=1)
            self.assertEqual(run("harvest-r1"), 2)                            # an all-refused job left the frozen memory
            self.write_s_sel(chosen="W", w=0.493, u=0.49)
            self.assertEqual(run("harvest-r1"), 2)                            # a step of the first rule of item S3
            self.write_s_sel(w=0.40, u=0.41, passed=False)                    # S-sel not met at t0: a reading (2026-12-13)
            self.write_done(sets["U"][0], peak_mib=4096.0)                    # a learned job peaked at 4 GiB: 10 workers
            self.assertEqual(run("harvest-r1"), 0)
            self.assertEqual(run("select-t1"), 2)                             # no t1 training step
            self.write_step("p2_03c_s3_train_t1", {})
            self.assertEqual(run("select-t1"), 2)                             # no t1 heads of head seed 7
            self.write_payload("U", "t1")
            self.assertEqual(run("select-t1"), 0)
        self.assertEqual(ran, [(f"p2_03c_s3_sel_frozen_{FRONT}", 47, "p2_03b_job.py", None),
                               (f"p2_03c_s3_sel_cr_{FRONT}", 96, "p2_03c_learned_job.py", 20),
                               (f"p2_03c_s3_r1_{FRONT}", 205, "p2_03c_learned_job.py", 10),
                               (f"p2_03c_s3_sel_t1_{FRONT}", 47, "p2_03c_learned_job.py", 10)])

    # ---- training ----

    def train(self, round_name: str, *extra: str) -> int:
        quick = functools.partial(heads.train_tables, epochs=2)
        with mock.patch.object(heads, "train_tables", quick), \
                mock.patch.object(common, "resources", return_value={"vcpu": 4, "memory_bytes": 60 * GIB}):
            return entry.main(self.args("train", "--round", round_name, "--workers", "1", *extra))

    def test_t0_trains_both_configurations_on_the_r0_streams(self) -> None:
        self.write_step("p2_03c_s3_coverage", {"passed": False, "coverage": {"failing": ["family:G"]}})
        self.assertEqual(self.train("t0"), 2)                                 # coverage not met: a ruling comes first
        self.write_step("p2_03c_s3_coverage", {"passed": True})
        self.assertEqual(self.train("t0"), 2)                                 # the r0 jobs are not done
        for job in self.found["r0"].values():
            self.write_done(job, groups=self.rows_of(job["episode_id"]))
        self.assertEqual(self.train("t0"), 0)
        body = self.step("p2_03c_s3_train_t0")
        self.assertEqual(body["sources"]["rounds"], {"r0": {"training": 205, "selection": 47}})
        self.assertEqual(body["sources"]["streams"], 252)
        self.assertEqual({head: {role: (found["rows"], found["groups"], found["houses"]) for role, found in roles.items()}
                          for head, roles in body["rows"].items()},
                         {head: {"training": (205 * 6, 205 * 2, 205), "selection": (47 * 6, 47 * 2, 47)} for head in heads.HEADS})
        self.assertEqual([(item["configuration"], item["seed"], item["kept"]) for item in body["payloads"]],
                         [("W", 7, False), ("U", 7, False)])
        self.assertEqual(body["workers_basis"]["workers"], 1)
        for item in body["payloads"]:
            path = entry.heads_file(self.out, FRONT, "t0", item["configuration"], 7)
            payload = common.load_json(path)
            self.assertEqual((item["path"], item["sha256"]), (str(path), common.file_sha256(path)))
            self.assertEqual((payload["configuration"], payload["seed"], payload["round"], payload["sources"]),
                             (item["configuration"], 7, "t0", body["sources"]))
            self.assertEqual(heads.Scorer(payload).configuration, item["configuration"])
            self.assertEqual(len(payload["heads"]["split"]["train_houses"]), 205)
            self.assertEqual((payload["heads"]["merge"]["pos_weight"] is None), item["configuration"] == "U")
            self.assertEqual(len(payload["heads"]["split"]["epochs"]), 2)     # per-epoch losses are kept
        # a second run keeps the payloads; a changed stream makes them payloads of other sources
        with mock.patch.object(entry, "run_trainings", side_effect=lambda tasks, workers: self.assertEqual(tasks, []) or []):
            self.assertEqual(self.train("t0"), 0)
        self.assertEqual([item["kept"] for item in self.step("p2_03c_s3_train_t0")["payloads"]], [True, True])
        first = next(iter(self.found["r0"].values()))
        self.write_done(first, groups=self.rows_of("another-house"))
        self.assertEqual(self.train("t0"), 2)

    def test_t1_adds_the_r1_rows_of_the_chosen_configuration(self) -> None:
        self.write_step("p2_03c_s3_coverage", {"passed": True})
        for configuration in heads.CONFIGURATIONS:
            self.write_payload(configuration)
        for job in self.found["r0"].values():
            self.write_done(job, groups=self.rows_of(job["episode_id"]))
        self.assertEqual(self.train("t1"), 2)                                 # no S-sel step
        self.write_s_sel(passed=False)                                        # S-sel at t0 does not refuse t1
        self.assertEqual(self.train("t1"), 2)                                 # the r1 jobs are not done
        r1 = [*entry.r1_jobs(self.ctx, self.config, FRONT, self.found, "U"),
              *entry.selection_jobs(self.ctx, self.config, FRONT, self.found)["U"]]
        for job in r1:
            self.write_done(job, groups=self.rows_of(job["episode_id"])[:1])  # one sealed pass per r1 job
        self.assertEqual(self.train("t1"), 0)
        body = self.step("p2_03c_s3_train_t1")
        self.assertEqual(body["sources"]["rounds"], {"r0": {"training": 205, "selection": 47},
                                                     "r1": {"training": 205, "selection": 47}})
        self.assertEqual(body["rows"]["split"]["training"]["groups"], 205 * 3)
        self.assertEqual([(item["configuration"], item["seed"]) for item in body["payloads"]],
                         [("U", seed) for seed in (7, 19, 31, 43, 59)])
        states = {str(common.load_json(item["path"])["heads"]["split"]["state"]) for item in body["payloads"]}
        self.assertEqual(len(states), 5)                                      # five head seeds, five heads

    # ---- the S-sel reading ----

    def write_selection(self, *, w: float, u: float, ceiling: float = 0.52, frozen: float = 0.40) -> dict:
        for configuration in heads.CONFIGURATIONS:
            self.write_payload(configuration)
        sets = entry.selection_jobs(self.ctx, self.config, FRONT, self.found)
        for job in sets["frozen"]:
            self.write_done(job, body=job_file(job, idf1=frozen))
        for episode in self.found["houses"]["selection"]:
            job = self.found["r0"][episode]
            self.write_done(job, body=job_file(job, idf1=ceiling))
        for configuration, value in (("W", w), ("U", u)):
            for job in sets[configuration]:
                block = {"configuration": configuration, "refuse": "none", "payload_sha256": job["learned"]["payload_sha256"]}
                self.write_done(job, body=job_file(job, idf1=value, learned_block=block))
        for job in sets["all_refused"]:
            self.write_done(job, body=job_file(job, idf1=frozen),
                            receipt={"learned": {"all_refused": {"final_memory_identical": True, "executed": {}}}})
        return sets

    def test_s_sel_reads_the_configuration_and_the_check(self) -> None:
        self.assertEqual(entry.main(self.args("s-sel")), 2)                   # no payload, no job
        self.write_selection(w=0.47, u=0.49)
        self.assertEqual(entry.main(self.args("s-sel")), 0)
        body = self.step("p2_03c_s3_s_sel")
        self.assertEqual((body["houses"], body["configuration"]["chosen"], body["passed"]), (47, "U", True))
        self.assertEqual({name: round(value, 6) for name, value in body["mean_idf1"].items()},
                         {"frozen": 0.40, "T_CR": 0.52, "W": 0.47, "U": 0.49})
        self.assertAlmostEqual(body["s_sel"]["needed"], 0.06)
        self.assertAlmostEqual(body["s_sel"]["learned_minus_frozen"], 0.09)
        self.assertEqual(body["integrity"], {"all_refused": {"jobs": 2, "identical": 2,
                                                             "houses": self.found["houses"]["selection"][:2]},
                                             "frozen_edit_free": 47})
        self.assertEqual(body["agreement"]["W"]["registered:split"], {name: 47 * value
                                                                      for name, value in AGREEMENT["registered:split"].items()})
        self.assertEqual(len(body["per_house"]), 47)
        self.assertEqual(sorted(body["mean_metrics"]["U"]), sorted(entry.REPORTED_METRICS))

    def test_s_sel_below_half_of_the_ceiling_gain_stops_the_stage(self) -> None:
        self.write_selection(w=0.455, u=0.44)                                 # +0.055 of the +0.06 needed
        self.assertEqual(entry.main(self.args("s-sel")), 3)
        body = self.step("p2_03c_s3_s_sel")
        self.assertEqual((body["configuration"]["chosen"], body["s_sel"]["passed"], body["passed"]), ("W", False, False))

    def test_s_sel_keeps_u_when_w_is_ahead_by_less_than_the_margin(self) -> None:
        sets = self.write_selection(w=0.493, u=0.49)                          # item S3 as revised on 2026-12-13
        self.assertEqual(entry.main(self.args("s-sel")), 0)
        body = self.step("p2_03c_s3_s_sel")
        self.assertEqual((body["configuration"]["chosen"], body["passed"]), ("U", True))
        self.assertAlmostEqual(body["s_sel"]["learned_minus_frozen"], 0.09)   # S-sel is read on U, not on W
        self.assertTrue(all(job["learned"]["configuration"] == "W" for job in sets["all_refused"]))

    def test_s_sel_t1_reads_the_t1_heads_against_the_jobs_of_the_t0_reading(self) -> None:
        self.write_selection(w=0.40, u=0.41)                                  # U chosen: +0.01 of the +0.06 needed
        self.assertEqual(entry.main(self.args("s-sel")), 3)                   # S-sel on the t0 heads not met: a reading
        self.assertEqual(entry.main(self.args("s-sel-t1")), 2)                # no t1 heads
        self.write_payload("U", "t1")
        self.assertEqual(entry.main(self.args("s-sel-t1")), 2)                # the t1 jobs are not done
        jobs = entry.selection_t1_jobs(self.ctx, self.config, FRONT, self.found, "U")

        def done(idf1: float, sha: str | None = None) -> int:
            for job in jobs:
                block = {"configuration": "U", "refuse": "none", "payload_sha256": sha or job["learned"]["payload_sha256"]}
                self.write_done(job, body=job_file(job, idf1=idf1, learned_block=block))
            return entry.main(self.args("s-sel-t1"))

        self.assertEqual(done(0.47), 0)                                       # +0.07 of the +0.06 needed
        body = self.step("p2_03c_s3_s_sel_t1")
        self.assertEqual((body["houses"], body["configuration"], body["seed"], body["head_seed"], body["passed"]),
                         (47, "U", 7, 7, True))
        self.assertEqual({name: round(value, 6) for name, value in body["mean_idf1"].items()},
                         {"frozen": 0.40, "T_CR": 0.52, "t0": 0.41, "t1": 0.47})
        self.assertAlmostEqual(body["s_sel"]["learned_minus_frozen"], 0.07)
        self.assertAlmostEqual(body["s_sel"]["needed"], 0.06)
        self.assertAlmostEqual(body["t1_minus_t0"], 0.06)
        self.assertEqual(body["payloads"], {"t0": common.file_sha256(entry.heads_file(self.out, FRONT, "t0", "U", 7)),
                                            "t1": common.file_sha256(entry.heads_file(self.out, FRONT, "t1", "U", 7))})
        self.assertEqual(body["agreement"]["t1"]["registered:split"]["rows"], 47 * AGREEMENT["registered:split"]["rows"])
        self.assertEqual((len(body["per_house"]), sorted(body["mean_metrics"])), (47, ["T_CR", "frozen", "t0", "t1"]))
        self.assertEqual(done(0.45), 3)                                       # +0.05: the front end's negative result
        self.assertEqual(self.step("p2_03c_s3_s_sel_t1")["passed"], False)
        self.assertEqual(done(0.47, sha="x"), 2)                              # jobs that ran other heads than the t1 file

    def test_s_sel_refuses_job_files_of_other_jobs(self) -> None:
        sets = self.write_selection(w=0.47, u=0.49)
        job = sets["frozen"][0]                                               # a frozen job that executed an edit
        body = job_file(job, idf1=0.4)
        body["observer"]["journal"]["splits"] = 1
        self.write_done(job, body=body)
        self.assertEqual(entry.main(self.args("s-sel")), 2)
        self.write_done(job, body=job_file(job, idf1=0.4))
        job = sets["U"][3]                                                    # a U job run with the W payload
        block = {"configuration": "W", "refuse": "none", "payload_sha256": "x"}
        self.write_done(job, body=job_file(job, idf1=0.49, learned_block=block))
        self.assertEqual(entry.main(self.args("s-sel")), 2)


if __name__ == "__main__":
    unittest.main()
