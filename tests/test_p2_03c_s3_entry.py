"""The P2-S3 entry of constrained repair (``ops/p2/p2_03c_s3.py``): the jobs of round r0, the inventory, the two
harvest sets and the coverage step, on fixture jobs in a temporary directory.

The houses are the training and selection houses of the instance front end (205 and 47); the 60 P2-dev2 houses
are training houses and form the reference set; the trial is its two houses of the largest stored peak memory.
The streams are written by hand through the module's own sink.
CPU only.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_03c_s3 as entry  # noqa: E402
from identity_revision import p2_03b_candidates as cands  # noqa: E402
from identity_revision import p2_03c_harvest as harvest  # noqa: E402

common, stage = entry.common, entry.stage
FRONT = "instance"
GIB = 1024 ** 3


def stream_rows(*, g_positive: bool) -> tuple[list[dict], dict]:
    """One pass of a house: a registered, an F and a G SPLIT row and a MERGE row; all positive but, optionally, G."""

    rows = [{"candidate_id": f"4|split|e|{family}", "type": "split", "family": family, "features": {}, "cr": {}}
            for family in ("registered", "F", "G")]
    rows.append({"candidate_id": "4|merge|a|b", "type": "merge", "family": "registered", "features": {}, "cr": {}})
    return rows, {row["candidate_id"]: {"positive": g_positive or row["family"] != "G" or row["type"] == "merge"} for row in rows}


class Entry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(setattr, stage, "JOB_SCRIPT", stage.JOB_SCRIPT)
        self.out = Path(self.tmp.name) / "out"
        common.write_json(self.out / "steps" / "checks_b1.json", {"initialisation": {"chosen": "b"}})
        common.write_json(self.out / "steps" / f"p2_03c_m1_{FRONT}.json", {
            "proceeds": True, "jobs_commit": "c0ffee0", "rules": {"g_included": True, "a": 0.45, "cf": None}})
        self.write_gate(True)

    def write_gate(self, passed: bool) -> None:
        common.write_json(self.out / "steps" / f"p2_03c_2_gate_{FRONT}.json", {"passed": passed})

    def args(self, *extra: str) -> list[str]:
        return [*extra, "--front-end", FRONT, "--out", str(self.out), "--data-root", str(Path(self.tmp.name) / "data"),
                "--allow-dirty"]

    def jobs(self) -> tuple[list[dict], dict[str, str]]:
        args = argparse.Namespace(out=str(self.out), data_root=str(Path(self.tmp.name) / "data"), allow_dirty=True,
                                  frozen_root=None)
        return entry.r0_jobs(stage.context(args), entry.load_config(), FRONT)

    def step(self, name: str) -> dict:
        return common.load_json(self.out / "steps" / f"{name}_{FRONT}.json")

    def write_stored(self, jobs: list[dict]) -> list[str]:
        """Receipts of the stored T-CR jobs: the n-th reference house (by episode ID) peaked at 1000 + 100 n MiB.
        Returns the reference episodes, smallest stored peak first."""

        reference = sorted(job for job in (j["harvest"]["reference_job"] for j in jobs) if job)
        ordered = sorted(job["episode_id"] for job in jobs if job["harvest"]["reference_job"])
        by_episode = {job["episode_id"]: job["harvest"]["reference_job"] for job in jobs if job["harvest"]["reference_job"]}
        self.assertEqual(len(reference), 60)
        for n, episode in enumerate(ordered):
            common.write_json(Path(by_episode[episode]) / "receipt.json",
                              {"status": "succeeded", "peak_rss_mib": 1000.0 + 100.0 * n, "wall_seconds": 72.0})
        return ordered

    def write_job(self, job: dict, *, g_positive: bool = True, peak_mib: float = 1024.0) -> None:
        folder = Path(job["out"])
        rows, labels = stream_rows(g_positive=g_positive)
        sink = harvest.Sink(folder / harvest.ROWS_FILE)
        sink.write({"tick": 4, "pass": 1, "previous": None, **{k: v for k, v in cands.seal_rows(None, 4, rows).items()
                                                                if k in ("rows_sha256", "seal")}, "rows": rows, "labels": labels})
        sink.close()
        replay = {"passed": True} if job["harvest"]["reference_job"] else None
        common.write_json(folder / "receipt.json", {
            "status": "succeeded", "wall_seconds": 36.0, "peak_rss_mib": peak_mib,
            "outputs": {harvest.ROWS_FILE: common.file_sha256(folder / harvest.ROWS_FILE)},
            "harvest": {"round": "r0", "passes": 1, "rows": len(rows), "replay": replay}})

    # ---- the jobs of round r0 ----

    def test_r0_is_the_t_cr_job_on_every_training_and_selection_house(self) -> None:
        jobs, role = self.jobs()
        self.assertEqual((len(jobs), sorted(role.values()).count("training"), sorted(role.values()).count("selection")),
                         (252, 205, 47))
        reference = [job for job in jobs if job["harvest"]["reference_job"]]
        self.assertEqual(len(reference), 60)
        self.assertEqual({role[job["episode_id"]] for job in reference}, {"training"})
        job = next(job for job in reference if job["episode_id"] == "procthor10k-0.1.2-train-01369")
        leaf = Path("jobs") / "{phase}" / FRONT / "{split}" / job["episode_id"] / "s7" / "T_CR-b"
        self.assertEqual(Path(job["out"]), self.out / str(leaf).format(phase="p2_03c_s3_r0", split="train"))
        self.assertEqual(Path(job["harvest"]["reference_job"]), self.out / str(leaf).format(phase="p2_03c_2", split="p2_dev2"))
        self.assertEqual((job["arm"], job["seed"], job["types"], job["initialisation"], job["label_rows"], job["reading"]),
                         ("T_CR", 7, None, "b", True, False))
        self.assertEqual(job["revision"], {"variant": "archived", "constrained": {"arm": "T_CR", "families": ["F", "G"]}})
        self.assertEqual(job["harvest"]["round"], "r0")
        for path in job["read_paths"]:
            self.assertNotIn("validation", path)

    def test_no_harvest_where_the_gate_did_not_pass(self) -> None:
        self.write_gate(False)
        self.assertEqual(entry.main(self.args("inventory")), 2)

    # ---- inventory and the two sets ----

    def test_inventory_lists_what_is_missing(self) -> None:
        self.assertEqual(entry.main(self.args("inventory")), 3)        # no data under the temporary data root
        body = self.step("p2_03c_s3_inventory")
        self.assertEqual((body["houses"], body["reference_houses"], body["complete"]),
                         ({"training": 205, "selection": 47}, 60, False))
        self.assertEqual(body["houses_lacking_inputs"], {"training": 205, "selection": 47, "reference": 60})
        self.assertEqual(sum(1 for path in body["missing"] if path.endswith("receipt.json")), 60)   # the stored T-CR jobs
        self.assertEqual(entry.main(self.args("harvest", "--round", "r0", "--houses", "trial", "--frozen-root", "w")), 2)

    def test_trial_then_reference_then_all_with_workers_from_the_measured_peak(self) -> None:
        common.write_json(self.out / "steps" / f"p2_03c_s3_inventory_{FRONT}.json", {"complete": True, "missing": []})
        jobs, _ = self.jobs()
        by_episode = {job["episode_id"]: job for job in jobs}
        ordered = self.write_stored(jobs)
        seen: list[tuple[str, list[str] | int, Path, int | None]] = []

        def run_jobs(ctx: dict, given: list, *, step: str) -> dict:
            names = sorted(job["episode_id"] for job in given)
            seen.append((step, names if len(names) < 5 else len(names), stage.JOB_SCRIPT, ctx["args"].workers))
            return {"complete": True}

        def harvest_set(houses: str) -> int:
            return entry.main(self.args("harvest", "--round", "r0", "--houses", houses, "--frozen-root", "w"))

        def run_step(houses: str, count: int) -> None:
            common.write_json(self.out / "steps" / f"run_p2_03c_s3_r0_{houses}_{FRONT}.json", {"complete": True, "jobs": count})

        with mock.patch.object(stage, "run_jobs", side_effect=run_jobs), \
                mock.patch.object(common, "resources", return_value={"vcpu": 32, "memory_bytes": 60 * GIB}):
            self.assertEqual(harvest_set("reference"), 2)              # no trial step yet
            self.assertEqual(harvest_set("trial"), 0)                  # the two largest stored peaks, on two workers
            run_step("trial", 2)
            for episode in ordered[-2:]:
                self.write_job(by_episode[episode], peak_mib=1024.0)   # 1 GiB measured: the floor of 2.5 GiB holds
            self.assertEqual(harvest_set("all"), 2)                    # no reference step yet
            self.assertEqual(harvest_set("reference"), 0)              # floor((60 - 8) / 2.5) = 20 workers
            run_step("reference", 59)
            self.assertEqual(harvest_set("all"), 2)                    # a reference set of another size
            run_step("reference", 60)
            self.write_job(by_episode[ordered[0]], peak_mib=4096.0)    # 4 GiB measured: 5 GiB per worker, 10 workers
            self.assertEqual(harvest_set("all"), 0)
        self.assertEqual(seen, [(f"p2_03c_s3_r0_trial_{FRONT}", ordered[-2:], entry.JOB_SCRIPT, 2),
                                (f"p2_03c_s3_r0_reference_{FRONT}", 60, entry.JOB_SCRIPT, 20),
                                (f"p2_03c_s3_r0_all_{FRONT}", 252, entry.JOB_SCRIPT, 10)])
        self.assertEqual(entry.JOB_SCRIPT.name, "p2_03c_harvest_job.py")
        reading = self.step("p2_03c_s3_r0_reference_reading")
        self.assertEqual((reading["jobs"], reading["done"], reading["replay"]), (60, 2, {"jobs": 2, "passed": 2}))
        self.assertEqual((reading["peak_rss_mib_max"], reading["stored_peak_rss_mib_max"]), (1024.0, 6900.0))
        self.assertEqual(reading["workers_basis"]["per_worker_gib"], 2.5)
        self.assertEqual(reading["per_job"][0], {
            "episode": ordered[-2], "rows": 4, "peak_rss_mib": 1024.0, "wall_seconds": 36.0, "replay_passed": True,
            "stored_peak_rss_mib": 6800.0, "stored_wall_seconds": 72.0})

    def test_a_set_runs_when_its_own_houses_have_their_inputs(self) -> None:
        # the host holds the reference houses only: one other training house lacks its episode directory
        jobs, role = self.jobs()
        self.write_stored(jobs)
        other = next(job for job in jobs if not job["harvest"]["reference_job"] and role[job["episode_id"]] == "training")
        common.write_json(self.out / "steps" / f"p2_03c_s3_inventory_{FRONT}.json",
                          {"complete": False, "missing": [entry.job_inputs(other)[-1]]})
        ran: list[int] = []

        def run_jobs(ctx: dict, given: list, *, step: str) -> dict:
            ran.append(len(given))
            return {"complete": True}

        def harvest_set(houses: str) -> int:
            return entry.main(self.args("harvest", "--round", "r0", "--houses", houses, "--frozen-root", "w"))

        with mock.patch.object(stage, "run_jobs", side_effect=run_jobs), \
                mock.patch.object(common, "resources", return_value={"vcpu": 32, "memory_bytes": 60 * GIB}):
            self.assertEqual(harvest_set("trial"), 0)
            for houses, count in (("trial", 2), ("reference", 60)):
                common.write_json(self.out / "steps" / f"run_p2_03c_s3_r0_{houses}_{FRONT}.json",
                                  {"complete": True, "jobs": count})
            for job in entry.trial_jobs([j for j in jobs if j["harvest"]["reference_job"]], 2):
                self.write_job(job)
            self.assertEqual(harvest_set("reference"), 0)
            self.assertEqual(harvest_set("all"), 2)                    # the house without inputs is in this set
        self.assertEqual(ran, [2, 60])

    # ---- coverage ----

    def test_coverage_counts_training_houses_and_reports_the_jobs(self) -> None:
        jobs, role = self.jobs()
        self.assertEqual(entry.main(self.args("coverage", "--workers", "2")), 2)     # no job is done
        for job in jobs:
            self.write_job(job)
        self.assertEqual(entry.main(self.args("coverage", "--workers", "2")), 0)
        body = self.step("p2_03c_s3_coverage")
        family = {"rows": 205, "positives": 205, "houses": 205, "passed": True}
        self.assertEqual(body["coverage"]["heads"], {"split": {"rows": 615, "positives": 615, "houses": 205, "passed": True},
                                                     "merge": family})
        self.assertEqual(body["coverage"]["split_families"], {"registered": family, "F": family, "G": family})
        self.assertEqual((body["passed"], body["selection_rows"], body["selection_rows_missing"]),
                         (True, {"head:split": 141, "head:merge": 47}, []))
        self.assertEqual(body["replay"], {"jobs": 60, "passed": 60})
        self.assertEqual((body["jobs"]["rows"], body["jobs"]["wall_hours"], body["jobs"]["peak_rss_mib_max"]),
                         (1008, 2.5, 1024.0))
        self.assertEqual(len(body["per_house"]), 252)
        # G positive in 195 training houses only: below the line of 200 positives; the stage stops for a ruling
        training = [job for job in jobs if role[job["episode_id"]] == "training"]
        for job in training[:10]:
            self.write_job(job, g_positive=False)
        self.assertEqual(entry.main(self.args("coverage", "--workers", "2")), 3)
        body = self.step("p2_03c_s3_coverage")
        self.assertEqual((body["passed"], body["coverage"]["failing"], body["coverage"]["split_families"]["G"]),
                         (False, ["family:G"], {"rows": 205, "positives": 195, "houses": 195, "passed": False}))

    def test_a_changed_stream_is_refused(self) -> None:
        jobs, _ = self.jobs()
        for job in jobs:
            self.write_job(job)
        folder = Path(jobs[0]["out"])
        rows, labels = stream_rows(g_positive=True)
        sink = harvest.Sink(folder / harvest.ROWS_FILE)                # rows that are not the sealed ones
        sink.write({"tick": 4, "pass": 1, "previous": None, "rows_sha256": "0" * 64, "seal": "0" * 64, "rows": rows,
                    "labels": labels})
        sink.close()
        receipt = common.load_json(folder / "receipt.json")
        receipt["outputs"][harvest.ROWS_FILE] = common.file_sha256(folder / harvest.ROWS_FILE)
        common.write_json(folder / "receipt.json", receipt)
        self.assertEqual(entry.main(self.args("coverage", "--workers", "2")), 2)


if __name__ == "__main__":
    unittest.main()
