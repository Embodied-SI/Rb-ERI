"""The validation entry of the learned CR heads (``ops/p2/p2_03c_s3_validate.py``): what it refuses, the job specs
of the five sets, what each run waits for, and the report on fixture jobs in a temporary directory.

The episodes are the 43 registered validation episodes of the instance front end (IDs and frame counts from the
committed episodes file); every job file is written by hand and no validation data is read.  CPU only; the
bootstrap runs with 200 draws.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2", PROJECT_ROOT / "tests"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_03c_s3_validate as entry  # noqa: E402
from identity_revision import p2_03b_report as report  # noqa: E402

common, stage, learn = entry.common, entry.stage, entry.learn
FRONT = "instance"
GIB = 1024 ** 3
SEEDS = (7, 19, 31, 43, 59)
IDF1 = {"frozen": 0.40, "CR": 0.45, "CR_noFG": 0.43, "T_CR": 0.48, "OG": 0.60}
AGREEMENT = {"registered:split": {"rows": 10, "positives": 2, "accepted": 3, "accepted_positive": 2, "false_accept": 1,
                                  "false_refuse": 0}}


def job_file(job: dict, name: str, *, idf1: float) -> dict:
    """``p2_job.json`` of a done validation job, as far as the report reads it."""

    frozen, edits = name == "frozen", 0 if name == "frozen" else 4
    summary: dict = {"executed": {} if frozen else {"split": edits}}
    if name in entry.CONSTRAINED:
        summary.update({"first_pass": {"registered": {"split": {"rows": 10, "positive": 4, "executed": 3}},
                                       "F": {"split": {"rows": 20, "positive": 8, "executed": 1}}},
                        "second_pass": {"ticks": 2, "executed": {"merge": 1}},
                        "links": {"live": 2, "written": 4, "inherited": 1, "removed_by_merge": 1, "removed_by_dedup": 0},
                        "veto": {"vetoed_candidates": 1, "vetoed_passing": 0}, "recall_miss": {"split": 1},
                        "splits_per_lineage": {"lineages": 2, "splits": 4, "max": 3, "histogram": {"1": 1, "3": 1}}})
    if name in entry.REFUSE_OF:
        summary["learned"] = {"agreement": AGREEMENT}
    body = {"arm": job["arm"], "front_end": job["front_end"], "phase": job["phase"], "split": job["split"],
            "episode_id": job["episode_id"], "seed": job["seed"], "initialisation": job["initialisation"],
            "types": [] if frozen else ["split", "merge"],
            "first_paper": {"final_memory_digest": "d0",
                            "report": {"node_prf1": {"node_f1": 0.5}, "identity_continuity": {"identity_continuity": 0.5},
                                       "missing_residual_rate": {"missing_residual_rate": 0.1},
                                       "false_retract_rate": {"false_retract_rate": 0.1},
                                       "retrieval_success": {"retrieval_success": 0.5}}},
            "analysis": {"idf1": {"idf1": idf1}, "b_cubed": {"precision": 0.6, "recall": 0.6},
                         "history_continuity": {"hc10": 0.5, "hc_end": 0.5, "events": 2, "kept10": 1, "kept_end": 1},
                         "oracle": {"splits": edits, "merge_events": 0}},
            "observer": {"counts": {"splits": edits} if edits else {}, "summary": summary,
                         "journal": {"splits": edits, "merges": 0, "repairs_changing_memory": 1 if edits else 0}},
            "integrity": {"final_memory_identical": True} if frozen and job.get("reference_job") else None}
    if job.get("revision"):
        body["revision"] = job["revision"]
    if job.get("learned"):
        body["learned"] = {field: job["learned"][field]
                           for field in ("round", "configuration", "head_seed", "refuse", "payload_sha256")}
    return body


class Entry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(setattr, stage, "JOB_SCRIPT", stage.JOB_SCRIPT)
        registered = report.lt.gate_metric                                    # the config keeps the registered 10,000
        patch = mock.patch.object(report.lt, "gate_metric",
                                  lambda *given, **named: registered(*given, **{**named, "iterations": 200}))
        patch.start()
        self.addCleanup(patch.stop)
        self.out, self.data = Path(self.tmp.name) / "out", Path(self.tmp.name) / "data"
        self.p2_02 = Path(self.tmp.name) / "p2-02-out"
        self.write_step("checks_b1", {"initialisation": {"chosen": "b"}}, front=None)
        self.write_step("p2_03c_m1", {"proceeds": True, "jobs_commit": "c0ffee0",
                                      "rules": {"g_included": True, "a": 0.45, "cf": None}})
        self.write_step("p2_03c_2_gate", {"passed": True})
        self.write_step("p2_03c_s3_s_sel", {"passed": False, "integrity": {"all_refused": {"jobs": 2, "identical": 2}},
                                            "configuration": {"chosen": "U", "mean_idf1": {"W": 0.47, "U": 0.49}}})
        self.heads = {seed: self.write_heads(seed) for seed in SEEDS}
        self.write_train()
        self.write_s_sel_t1()
        self.namespace = entry.argparse.Namespace(out=str(self.out), data_root=str(self.data), allow_dirty=True,
                                                  frozen_root=None, workers=None, p2_02_out=None)
        self.ctx = stage.context(self.namespace)
        self.config = entry.load_config()

    # ---- fixtures ----

    def args(self, *extra: str) -> list[str]:
        return [*extra, "--front-end", FRONT, "--out", str(self.out), "--data-root", str(self.data), "--allow-dirty"]

    def write_step(self, name: str, body: dict, *, front: str | None = FRONT) -> None:
        common.write_json(self.out / "steps" / (f"{name}.json" if front is None else f"{name}_{front}.json"), body)

    def step(self, name: str) -> dict:
        return common.load_json(self.out / "steps" / f"{name}_{FRONT}.json")

    def write_heads(self, seed: int, *, text: str = "t1") -> Path:
        path = learn.heads_file(self.out, FRONT, "t1", "U", seed)
        common.write_json(path, {"configuration": "U", "seed": seed, "round": text})
        return path

    def write_train(self) -> None:
        self.write_step("p2_03c_s3_train_t1", {"payloads": [
            {"configuration": "U", "seed": seed, "path": str(path), "sha256": common.file_sha256(path)}
            for seed, path in self.heads.items()]})

    def write_s_sel_t1(self, *, passed: bool = True, configuration: str = "U") -> None:
        self.write_step("p2_03c_s3_s_sel_t1", {
            "passed": passed, "configuration": configuration, "code": {"commit": "c0ffee1"},
            "s_sel": {"passed": passed, "learned_minus_frozen": 0.0534, "needed": 0.042},
            "mean_idf1": {"frozen": 0.8929, "T_CR": 0.9770, "t0": 0.9430, "t1": 0.9463}, "t1_minus_t0": 0.0033,
            "payloads": {"t0": "0" * 64, "t1": common.file_sha256(self.heads[7])}})

    def found(self) -> dict:
        return entry.setting(self.ctx, self.config, FRONT)

    def sets(self) -> dict:
        found = self.found()
        return {name: entry.jobs_of(self.ctx, self.config, FRONT, found, name) for name in entry.SETS}

    def write_done(self, job: dict, name: str | None = None, *, idf1: float | None = None, peak_mib: float = 1024.0,
                   body: dict | None = None) -> None:
        folder, outputs = Path(job["out"]), {}
        if name is not None:
            common.write_json(folder / "p2_job.json", body or job_file(job, name, idf1=IDF1[name] if idf1 is None else idf1))
            outputs["p2_job.json"] = common.file_sha256(folder / "p2_job.json")
        common.write_json(folder / "receipt.json", {"status": "succeeded", "wall_seconds": 36.0, "peak_rss_mib": peak_mib,
                                                    "outputs": outputs})

    def write_all(self, **idf1: float) -> dict:
        sets = self.sets()
        for name, jobs in sets.items():
            for job in jobs:
                self.write_done(job, name, idf1=idf1.get(name))
        return sets

    def main(self, *command: str) -> int:
        return entry.main(self.args(*command))

    # ---- what the entry refuses ----

    def test_no_validation_arm_runs_on_a_front_end_whose_s_sel_t1_is_not_met(self) -> None:
        self.write_s_sel_t1(passed=False)
        with self.assertRaisesRegex(common.EntryRefusal, "S-sel-t1 is not met on instance"):
            self.found()
        for command in (("inventory",), ("frozen", "--frozen-root", "w"), ("cr", "--frozen-root", "w"),
                        ("t-cr", "--frozen-root", "w"), ("og", "--frozen-root", "w"), ("report",), ("causes",)):
            self.assertEqual(self.main(*command), 2, command)
        self.assertEqual(sorted(path.name for path in (self.out / "steps").iterdir() if "_val_" in path.name), [])
        self.assertFalse((self.out / "jobs").exists())

    def test_the_heads_must_be_the_ones_training_t1_recorded(self) -> None:
        self.assertEqual(self.found()["configuration"], "U")
        (self.out / "steps" / f"p2_03c_s3_s_sel_t1_{FRONT}.json").unlink()
        with self.assertRaisesRegex(common.EntryRefusal, "p2_03c_s3_s_sel_t1_instance has no receipt"):
            self.found()
        self.write_s_sel_t1(configuration="W")
        with self.assertRaisesRegex(common.EntryRefusal, "read W, the configuration is U"):
            self.found()
        self.write_s_sel_t1()
        self.write_heads(31, text="trained again")                            # a heads file changed after training t1
        with self.assertRaisesRegex(common.EntryRefusal, "s31.json is not the heads file the t1 training step"):
            self.found()
        self.write_heads(31)
        self.heads[59].unlink()
        with self.assertRaisesRegex(common.EntryRefusal, "s59.json is not the heads file"):
            self.found()
        self.write_heads(59)
        self.write_heads(7, text="another seed 7")                            # S-sel-t1 was read on other heads
        self.write_train()
        with self.assertRaisesRegex(common.EntryRefusal, "S-sel-t1 of instance was read on the heads"):
            self.found()
        self.write_s_sel_t1()
        self.write_step("p2_03c_2_gate", {"passed": False})
        with self.assertRaisesRegex(common.EntryRefusal, "C-CR did not pass"):
            self.found()

    # ---- job specs ----

    def test_the_five_sets_on_the_validation_episodes(self) -> None:
        found = self.found()
        self.assertEqual((len(found["episodes"]), found["initialisation"], found["families"]), (43, "b", ["F", "G"]))
        sets = self.sets()
        self.assertEqual({name: len(jobs) for name, jobs in sets.items()}, {name: 215 for name in entry.SETS})
        episode = next(iter(found["episodes"]))
        leaf = self.out / "jobs" / "p2_03c_s3_val" / FRONT / "validation" / episode
        first = {name: jobs[1] for name, jobs in sets.items()}               # the first episode at memory seed 19
        self.assertEqual({name: Path(job["out"]) for name, job in first.items()},
                         {"frozen": leaf / "s19" / "observe", "CR": leaf / "s19" / "CR-b-U",
                          "CR_noFG": leaf / "s19" / "CR-b-U-refuse_FG", "T_CR": leaf / "s19" / "T_CR-b",
                          "OG": leaf / "s19" / "OG-b-archived"})
        frozen, cr, no_fg, t_cr, og = (first[name] for name in entry.SETS)
        self.assertEqual((frozen["arm"], frozen["types"], frozen["initialisation"], frozen["label_rows"], frozen["side_file"],
                          frozen["reference_job"], frozen.get("revision")), ("observe", [], "a", False, None, None, None))
        self.assertEqual((og["arm"], og["types"], og["initialisation"], og["label_rows"], og["side_file"], og["revision"]),
                         ("OG", None, "b", False, None, {"variant": "archived"}))
        self.assertEqual((t_cr["arm"], t_cr["label_rows"], t_cr["revision"], t_cr["harvest"]),
                         ("T_CR", True, {"variant": "archived", "constrained": {"arm": "T_CR", "families": ["F", "G"]}},
                          {"round": "val", "reference_job": None}))
        self.assertEqual(Path(t_cr["side_file"]).parts[-4:], ("validation", "episodes", episode, "side.npz"))
        self.assertEqual(cr["revision"], {"variant": "archived", "constrained": {"arm": "CR", "families": ["F", "G"]}})
        self.assertEqual(cr["learned"], {"round": "val", "configuration": "U", "head_seed": 19, "payload": str(self.heads[19]),
                                         "payload_sha256": common.file_sha256(self.heads[19]), "refuse": "none",
                                         "frozen_job": None})
        self.assertEqual(no_fg["learned"], {**cr["learned"], "refuse": "FG"})
        self.assertIsNone(cr["heads_payload"])                                # the P2-03b payload slot stays empty
        for job in first.values():                                            # memory seed s: the first-paper heads of seed s
            self.assertEqual((job["seed"], job["split"], job["phase"], Path(job["heads"]).parent.name),
                             (19, "validation", "p2_03c_s3_val", "s19"))
            argv = job["audit_argv"]
            self.assertEqual(argv[argv.index("--manifest-split") + 1], "validation")
            for path in entry.job_inputs(job):
                self.assertNotIn("/test/", Path(path).as_posix())
                self.assertNotIn("s3-05-run", path)
        self.assertEqual([job["seed"] for job in sets["CR"][:5]], list(SEEDS))
        self.assertEqual({job["learned"]["head_seed"] == job["seed"] for job in sets["CR"] + sets["CR_noFG"]}, {True})
        with self.assertRaisesRegex(common.EntryRefusal, "no validation set T_P"):
            entry.jobs_of(self.ctx, self.config, FRONT, found, "T_P")

    def test_a_frozen_job_names_the_p2_02_job_of_its_house_and_seed(self) -> None:
        self.namespace.p2_02_out = str(self.p2_02)
        jobs = self.sets()["frozen"]
        reference = Path(jobs[1]["reference_job"])
        self.assertEqual(reference.relative_to(self.p2_02).parts,
                         ("jobs", "validation", FRONT, jobs[1]["episode_id"], "s19", "frozen", "p2_job.json"))
        self.assertIn(str(reference), entry.job_inputs(jobs[1]))

    def test_the_inventory_lists_what_is_missing_without_reading_it(self) -> None:
        self.assertEqual(self.main("inventory"), 3)
        body = self.step("p2_03c_s3_val_inventory")
        self.assertEqual((body["complete"], body["episodes"], body["seeds"]), (False, 43, list(SEEDS)))
        self.assertNotIn(str(self.heads[7]), body["missing"])                 # the t1 heads are on disk
        side = stage.side_file(self.namespace, FRONT, "validation", next(iter(self.found()["episodes"])))
        self.assertEqual(side.parts[-4], "validation")
        self.assertEqual(body["missing"][str(side)], ["CR", "CR_noFG", "T_CR"])   # only the learned and teacher sets
        with mock.patch.object(Path, "exists", return_value=True):
            self.assertEqual(self.main("inventory"), 0)
        self.assertEqual(self.step("p2_03c_s3_val_inventory")["missing"], {})

    # ---- what each run waits for ----

    def test_each_run_waits_for_the_inventory_and_starts_its_job_script(self) -> None:
        ran: list[tuple[str, int, str, int | None]] = []

        def run_jobs(ctx: dict, given: list, *, step: str) -> dict:
            ran.append((step, len(given), stage.JOB_SCRIPT.name, ctx["args"].workers))
            return {"complete": step != f"p2_03c_s3_val_og_{FRONT}"}

        def run(*command: str) -> int:
            return self.main(*command, "--frozen-root", "w")

        with mock.patch.object(stage, "run_jobs", side_effect=run_jobs), \
                mock.patch.object(common, "resources", return_value={"vcpu": 32, "memory_bytes": 60 * GIB}):
            self.assertEqual(run("frozen"), 2)                                # no inventory step
            self.write_step("p2_03c_s3_val_inventory", {"complete": False, "missing": {"x": ["CR"]}})
            self.assertEqual(run("frozen"), 2)
            self.write_step("p2_03c_s3_val_inventory", {"complete": True, "missing": {}})
            self.assertEqual(run("frozen"), 0)
            self.assertEqual(run("frozen", "--p2-02-out", str(self.p2_02)), 2)   # the P2-02 frozen jobs are not there
            self.assertEqual(run("cr"), 2)                                    # no done job to size the workers from
            trained = learn.setting(self.ctx, self.config, FRONT)
            self.write_done(next(iter(trained["r0"].values())), peak_mib=2048.0)
            self.assertEqual(run("cr"), 0)                                    # 1.25 x 2 GiB = 2.5 GiB: 20 workers
            self.write_done(self.sets()["CR"][0], peak_mib=4096.0)            # a validation job peaked at 4 GiB: 10 workers
            self.assertEqual(run("t-cr"), 0)
            self.assertEqual(run("og"), 1)                                    # a failed job: the step is not complete
        with self.assertRaises(SystemExit), mock.patch.object(sys, "stderr"):   # a run needs --frozen-root (argparse)
            self.main("frozen")
        self.assertEqual(ran, [(f"p2_03c_s3_val_frozen_{FRONT}", 215, "p2_03b_job.py", None),
                               (f"p2_03c_s3_val_cr_{FRONT}", 430, "p2_03c_learned_job.py", 20),
                               (f"p2_03c_s3_val_t_cr_{FRONT}", 215, "p2_03c_harvest_job.py", 10),
                               (f"p2_03c_s3_val_og_{FRONT}", 215, "p2_03b_job.py", None)])

    # ---- the report ----

    def test_the_report_is_refused_until_every_job_of_the_five_sets_is_done(self) -> None:
        sets = self.sets()
        for name, jobs in sets.items():
            for job in jobs[:-1] if name == "OG" else jobs:
                self.write_done(job, name)
        self.assertEqual(self.main("report"), 2)                              # one OG job is not done
        self.assertFalse((self.out / "steps" / f"p2_03c_s3_val_report_{FRONT}.json").exists())
        self.assertEqual(self.main("causes"), 2)                              # no report step

    def test_the_report_reads_r_a_then_r_b1(self) -> None:
        sets = self.write_all()                                               # CR +0.05, T-CR +0.08, OG +0.20
        self.assertEqual(self.main("report"), 0)
        body = self.step("p2_03c_s3_val_report")
        self.assertEqual((body["front_end"], body["split"], body["configuration"], body["houses"], body["seeds"],
                          body["passed"]), (FRONT, "validation", "U", 43, list(SEEDS), True))
        self.assertEqual((body["claim"]["r_a"], body["claim"]["r_b1"]), ("pass", "fail"))
        self.assertAlmostEqual(body["r_a"]["criteria"][0]["needed_point"], 0.04)
        self.assertAlmostEqual(body["r_b1"]["criteria"][0]["needed_point"], 0.10)
        self.assertAlmostEqual(body["shares"]["of_T_CR"], 0.625)
        self.assertEqual(body["heads"], {str(seed): common.file_sha256(path) for seed, path in self.heads.items()})
        self.assertEqual((body["s_sel_t1"]["s_sel"]["learned_minus_frozen"], body["s_sel_t1"]["t1_minus_t0"]),
                         (0.0534, 0.0033))
        self.assertEqual({name: round(block["idf1"]["mean"], 6) for name, block in body["mean_metrics"].items()}, IDF1)
        self.assertEqual(body["mean_metrics"]["CR"]["idf1"]["runs"], 215)
        self.assertEqual(sorted(body["mean_metrics_by_seed"]["CR"]), sorted(str(seed) for seed in SEEDS))
        self.assertEqual(sorted(body["agreement"]), ["CR", "CR_noFG"])
        self.assertEqual(body["agreement"]["CR"]["registered:split"]["rows"], 215 * 10)
        self.assertEqual(body["candidates"]["T_CR"]["F"]["split"], {"rows": 215 * 20, "positive": 215 * 8, "executed": 215})
        self.assertEqual((body["veto"]["CR"]["vetoed_candidates"], body["links"]["CR_noFG"]["written"],
                          body["recall_miss"]["T_CR"]["split"]), (215, 215 * 4, 215))
        self.assertEqual((body["splits_per_lineage"]["CR"]["splits"], body["splits_per_lineage"]["CR"]["max"]), (215 * 4, 3))
        self.assertEqual(body["edits_per_job"]["frozen"], {"splits": 0.0, "merges": 0.0})
        self.assertEqual(body["integrity"], {"frozen_edit_free": 215, "frozen_ending_in_the_p2_02_job": 0,
                                             "frozen_without_a_p2_02_job": 215})
        self.assertEqual((len(body["rows"]), len(body["inputs"]["CR"])), (5 * 215, 215))
        job = sets["CR"][0]
        self.assertEqual(body["inputs"]["CR"][f"{job['episode_id']}/s7"]["receipt_sha256"],
                         common.file_sha256(Path(job["out"]) / "receipt.json"))
        with mock.patch.object(common, "code_state", return_value={"commit": "c0ffee1", "dirty": True}):
            self.assertEqual(self.main("report", "--export"), 2)              # no export from a dirty checkout

    def test_r_a_not_passed_is_the_negative_result_of_the_learned_arm(self) -> None:
        self.write_all(CR=0.43)                                               # +0.03 of the +0.04 needed
        self.assertEqual(self.main("report"), 3)
        body = self.step("p2_03c_s3_val_report")
        self.assertEqual((body["passed"], body["claim"]["r_a"], body["claim"]["r_b1"], body["r_b1"]["evaluated"]),
                         (False, "fail", "not_read", False))
        self.assertIn("reported", body["claim"]["allowed"])
        self.assertEqual(len(body["reported"]["idf1"]), 8)                    # T-CR and OG are still reported

    def test_the_report_refuses_job_files_of_other_jobs(self) -> None:
        sets = self.write_all()
        job = sets["frozen"][0]                                               # a frozen job that executed an edit
        body = job_file(job, "frozen", idf1=0.4)
        body["observer"]["journal"]["splits"] = 1
        self.write_done(job, "frozen", body=body)
        self.assertEqual(self.main("report"), 2)
        self.write_done(job, "frozen")
        job = sets["CR"][3]                                                   # a CR job that ran other heads
        body = job_file(job, "CR", idf1=0.45)
        body["learned"]["payload_sha256"] = "x"
        self.write_done(job, "CR", body=body)
        self.assertEqual(self.main("report"), 2)
        self.write_done(job, "CR")
        job = sets["CR_noFG"][3]                                              # the reported arm run without its refusal
        body = job_file(job, "CR_noFG", idf1=0.43)
        body["learned"]["refuse"] = "none"
        self.write_done(job, "CR_noFG", body=body)
        self.assertEqual(self.main("report"), 2)
        self.write_done(job, "CR_noFG")
        job = sets["T_CR"][2]                                                 # a job file of another seed
        self.write_done(job, "T_CR", body={**job_file(job, "T_CR", idf1=0.48), "seed": 7})
        self.assertEqual(self.main("report"), 2)
        self.write_done(job, "T_CR")
        self.assertEqual(self.main("report"), 0)

    def test_the_causes_reader_reads_only_the_jobs_the_report_read(self) -> None:
        sets = self.write_all()
        self.assertEqual(self.main("report"), 0)
        self.assertEqual(self.main("causes"), 2)                              # the receipts name no history.json.gz
        job = sets["frozen"][0]
        self.write_done(job, "frozen", idf1=0.41)                             # a job written after the report
        with self.assertRaisesRegex(common.EntryRefusal, "is not the job the report read"):
            entry.cmd_causes(entry.argparse.Namespace(**{**vars(self.namespace), "front_end": FRONT, "export": False}))


if __name__ == "__main__":
    unittest.main()
