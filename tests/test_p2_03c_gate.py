"""The P2-03c-2 subcommands of ``ops/p2/p2_03c.py`` (inventory, the five job sets, the gate C-CR) on fixture jobs
in a temporary directory.

The episodes are the registered P2-dev2 list of the instance front end (60).  The job files are written by hand:
every arm has the same metrics in every house except IDF1, so the gate reading can be stated.  CPU only.
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_03c as entry  # noqa: E402

common = entry.common
FRONT = "instance"
LEAVES = {"frozen": "observe", "T_B1": "T_B1-b-archived", "T_P": "T_P-b", "T_CR": "T_CR-b", "OG": "OG-b-archived"}
FAMILIES = ["F", "G"]


def job_body(name: str, episode: str, idf1: float, *, vetoed: int = 0, digest: str = "d0") -> dict:
    arm = "observe" if name == "frozen" else name
    revision = {"frozen": None, "T_B1": {"variant": "archived"}, "OG": {"variant": "archived"},
                "T_P": {"variant": "archived", "constrained": {"arm": "T_P", "families": []}},
                "T_CR": {"variant": "archived", "constrained": {"arm": "T_CR", "families": FAMILIES}}}[name]
    edits = 0 if name == "frozen" else 4
    summary: dict = {"executed": {} if name == "frozen" else {"split": edits}}
    if name in ("T_P", "T_CR"):
        families = {"registered": {"split": {"rows": 10, "positive": 4, "executed": 3}}}
        if name == "T_CR":
            families["F"] = {"split": {"rows": 20, "positive": 8, "executed": 1}}
        summary.update({"constrained_arm": name, "families": revision["constrained"]["families"], "first_pass": families,
                        "second_pass": {"ticks": 2, "executed": {"merge": 1}},
                        "links": {"live": 2, "written": 4, "inherited": 1, "removed_by_merge": 1, "removed_by_dedup": 0},
                        "veto": {"vetoed_candidates": vetoed, "vetoed_passing": vetoed},
                        "splits_per_lineage": {"lineages": 2, "splits": 4, "max": 3, "histogram": {"1": 1, "3": 1}}})
    body = {"arm": arm, "front_end": FRONT, "phase": "p2_03c_2", "split": "p2_dev2", "episode_id": episode, "seed": 7,
            "initialisation": "a" if name == "frozen" else "b", "types": [] if name == "frozen" else ["split", "merge"],
            "first_paper": {"final_memory_digest": digest,
                            "report": {"node_prf1": {"node_f1": 0.5}, "identity_continuity": {"identity_continuity": 0.5},
                                       "missing_residual_rate": {"missing_residual_rate": 0.1},
                                       "false_retract_rate": {"false_retract_rate": 0.1},
                                       "retrieval_success": {"retrieval_success": 0.5}}},
            "analysis": {"idf1": {"idf1": idf1}, "b_cubed": {"precision": 0.6, "recall": 0.6},
                         "history_continuity": {"hc10": 0.5, "hc_end": 0.5, "events": 2, "kept10": 1, "kept_end": 1},
                         "oracle": {"splits": edits, "merge_events": 0}},
            "observer": {"counts": {"splits": edits} if edits else {}, "summary": summary,
                         "journal": {"splits": edits, "merges": 0, "repairs_changing_memory": 1 if edits else 0}}}
    if revision is not None:
        body["revision"] = revision
    return body


class Gate(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "out"
        common.write_json(self.out / "steps" / "checks_b1.json", {"initialisation": {"chosen": "b"}})
        self.write_m1()
        self.episodes = list(self.jobs("frozen"))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write_m1(self, *, proceeds: bool = True, cf_built: bool = False) -> None:
        common.write_json(self.out / "steps" / f"p2_03c_m1_{FRONT}.json", {
            "proceeds": proceeds, "jobs_commit": "c0ffee0",
            "rules": {"g_included": True, "a": 0.45, "cf": {"built": True} if cf_built else None}})

    def args(self, *extra: str) -> list[str]:
        return [*extra, "--front-end", FRONT, "--out", str(self.out), "--data-root", str(Path(self.tmp.name) / "data"),
                "--allow-dirty"]

    def jobs(self, name: str) -> dict[str, Path]:
        """Episode -> job directory of one set, from the entry's own specs."""

        import argparse

        args = argparse.Namespace(out=str(self.out), data_root=str(Path(self.tmp.name) / "data"), allow_dirty=True,
                                  frozen_root=None)
        specs = entry.dev2_jobs(entry.stage.context(args), entry.load_config(), FRONT, name)
        return {spec["episode_id"]: Path(spec["out"]) for spec in specs}

    def write_job(self, folder: Path, body: dict, *, history: dict | None = None) -> None:
        common.write_json(folder / "p2_job.json", body)
        outputs = {"p2_job.json": hashlib.sha256((folder / "p2_job.json").read_bytes()).hexdigest()}
        if history is not None:
            common.write_json_gz(folder / "history.json.gz", history)
            outputs["history.json.gz"] = hashlib.sha256((folder / "history.json.gz").read_bytes()).hexdigest()
        common.write_json(folder / "receipt.json", {"status": "succeeded", "code_commit": "c0ffee2", "outputs": outputs})

    def write_sets(self, *, gain: float, skip: str | None = None, t_p_digest: str = "d0", vetoed: int = 0) -> None:
        idf1 = {"frozen": 0.40, "T_B1": 0.44, "T_P": 0.45, "T_CR": 0.40 + gain, "OG": 0.55}
        split = {"kind": "split", "closed": "r", "successors": {"s1": ["k1"], "s2": ["k2"]}}
        again = {"kind": "split", "closed": "s1", "successors": {"s3": ["k1"], "s4": ["k3"]}}
        for name in entry.SETS:
            for n, (episode, folder) in enumerate(self.jobs(name).items()):
                if name == skip and n == 0:
                    continue
                body = job_body(name, episode, idf1[name], vetoed=vetoed,
                                digest=t_p_digest if name == "T_P" else ("d0" if name == "T_B1" else name))
                history = {"oracle_edits_by_tick": {"10": [split], "20": [again]}} if name == "T_B1" else None
                self.write_job(folder, body, history=history)

    def gate(self) -> dict:
        return common.load_json(self.out / "steps" / f"p2_03c_2_gate_{FRONT}.json")

    def test_the_registered_list_and_job_names(self) -> None:
        self.assertEqual(len(self.episodes), 60)
        self.assertEqual((self.episodes[0], self.episodes[-1]),
                         ("procthor10k-0.1.2-train-01369", "procthor10k-0.1.2-train-02779"))
        for name, leaf in LEAVES.items():
            folder = self.jobs(name)[self.episodes[0]]
            self.assertEqual(folder, self.out / "jobs" / "p2_03c_2" / FRONT / "p2_dev2" / self.episodes[0] / "s7" / leaf)

    def test_sam2_keeps_the_episodes_with_a_cache(self) -> None:
        import argparse

        common.write_json(self.out / "steps" / "p2_02i_sam2.json", {"s1": {"s1_mode": "off"}})
        common.write_json(self.out / "steps" / "p2_03c_m1_sam2.json",
                          {"proceeds": True, "jobs_commit": "c0ffee0", "rules": {"g_included": True, "a": 0.48, "cf": {"built": False}}})
        args = argparse.Namespace(out=str(self.out), data_root=str(Path(self.tmp.name) / "data"), allow_dirty=True, frozen_root=None)
        specs = entry.dev2_jobs(entry.stage.context(args), entry.load_config(), "sam2", "T_CR")
        self.assertEqual(len(specs), 59)
        self.assertNotIn("procthor10k-0.1.2-train-08667", {spec["episode_id"] for spec in specs})

    def test_inventory_reads_presence_only_and_the_sets_wait_for_it(self) -> None:
        with mock.patch.object(entry.stage, "run_jobs") as run_jobs:
            self.assertEqual(entry.main(self.args("frozen", "--frozen-root", str(self.out))), 2)   # no inventory yet
            self.assertEqual(entry.main(self.args("inventory")), 3)
            self.assertEqual(entry.main(self.args("frozen", "--frozen-root", str(self.out))), 2)   # inventory incomplete
            run_jobs.assert_not_called()
        body = common.load_json(self.out / "steps" / f"p2_03c_2_inventory_{FRONT}.json")
        side = [path for path in body["missing"] if path.endswith("side.npz")]
        self.assertEqual(len(side), 60)
        self.assertEqual(body["missing"][side[0]], ["T_B1", "T_CR", "T_P"])
        self.assertIn(str(Path("side") / FRONT / "train" / "episodes"), side[0])

    def test_job_specs_and_scripts_of_the_sets(self) -> None:
        common.write_json(self.out / "steps" / f"p2_03c_2_inventory_{FRONT}.json", {"complete": True, "missing": {}})
        seen: dict = {}

        def run_jobs(ctx, jobs, *, step):
            seen[step] = (jobs[0], entry.stage.JOB_SCRIPT.name)
            return {"complete": True}

        original = entry.stage.JOB_SCRIPT
        with mock.patch.object(entry.stage, "run_jobs", side_effect=run_jobs):
            for argv in (["frozen"], ["ceilings", "--arm", "T_B1"], ["og"], ["ceilings", "--arm", "T_P"],
                         ["ceilings", "--arm", "T_CR"]):
                try:
                    self.assertEqual(entry.main(self.args(*argv, "--frozen-root", str(self.out))), 0)
                finally:
                    entry.stage.JOB_SCRIPT = original
        frozen, script = seen[f"p2_03c_2_frozen_{FRONT}"]
        self.assertEqual((frozen["arm"], frozen["types"], frozen["side_file"], frozen.get("revision"), script),
                         ("observe", [], None, None, "p2_03b_job.py"))
        t_b1, script = seen[f"p2_03c_2_T_B1_{FRONT}"]
        self.assertEqual((t_b1["arm"], t_b1["revision"], t_b1["label_rows"], script),
                         ("T_B1", {"variant": "archived"}, True, "p2_03b_job.py"))
        og, script = seen[f"p2_03c_2_OG_{FRONT}"]
        self.assertEqual((og["arm"], og["revision"], og["side_file"], script), ("OG", {"variant": "archived"}, None, "p2_03b_job.py"))
        t_p, script = seen[f"p2_03c_2_T_P_{FRONT}"]
        self.assertEqual((t_p["revision"]["constrained"], script), ({"arm": "T_P", "families": []}, "p2_03c_arm_job.py"))
        t_cr, script = seen[f"p2_03c_2_T_CR_{FRONT}"]
        self.assertEqual((t_cr["arm"], t_cr["revision"], t_cr["types"], t_cr["initialisation"], script),
                         ("T_CR", {"variant": "archived", "constrained": {"arm": "T_CR", "families": FAMILIES}}, None, "b",
                          "p2_03c_arm_job.py"))
        self.assertEqual(t_cr["side_file"], t_b1["side_file"])
        self.assertIn("--manifest-split", t_cr["audit_argv"])
        self.assertEqual(t_cr["audit_argv"][t_cr["audit_argv"].index("--manifest-split") + 1], "train")

    def test_gate_passes_at_the_line_with_a_positive_lower_bound(self) -> None:
        self.write_sets(gain=0.06)
        self.assertEqual(entry.main(self.args("gate")), 0)
        body = self.gate()
        self.assertEqual((body["passed"], body["episodes"], body["families"], body["set"]), (True, 60, FAMILIES, "p2_dev2"))
        self.assertAlmostEqual(body["reading"]["mean_advantage"], 0.06)
        self.assertEqual(body["gate"]["minimum_gain"], 0.05)
        reported = body["reported_not_gating"]
        self.assertAlmostEqual(reported["comparisons"]["T_P-T_B1:idf1"]["mean_advantage"], 0.01)
        self.assertAlmostEqual(reported["comparisons"]["T_CR-OG:idf1"]["mean_advantage"], -0.09)
        self.assertAlmostEqual(reported["comparisons"]["T_CR-T_P:node_f1"]["mean_advantage"], 0.0)
        self.assertEqual(reported["candidates"]["T_CR"]["F"]["split"], {"rows": 1200, "positive": 480, "executed": 60})
        self.assertEqual(reported["links"]["T_P"]["written"], 240)
        self.assertEqual(reported["edits_per_house"]["T_CR"], {"splits": 4.0, "merges": 0.0})
        self.assertEqual(reported["splits_per_lineage"]["T_B1"]["max"], 2)       # r, then its successor s1
        self.assertEqual((reported["splits_per_lineage"]["T_B1"]["lineages"], reported["splits_per_lineage"]["T_CR"]["max"]), (60, 3))
        self.assertEqual(reported["integrity"]["t_p_jobs_without_a_vetoed_pair"], 60)
        self.assertEqual(set(body["inputs"]), set(entry.SETS))

    def test_gate_fails_below_the_line(self) -> None:
        self.write_sets(gain=0.04)
        self.assertEqual(entry.main(self.args("gate")), 3)
        self.assertFalse(self.gate()["passed"])

    def test_gate_reads_nothing_before_every_set_is_done(self) -> None:
        self.write_sets(gain=0.06, skip="OG")
        self.assertEqual(entry.main(self.args("gate")), 2)
        self.assertFalse((self.out / "steps" / f"p2_03c_2_gate_{FRONT}.json").exists())

    def test_gate_refuses_a_t_p_job_that_differs_from_t_b1_without_a_veto(self) -> None:
        self.write_sets(gain=0.06, t_p_digest="d1")
        self.assertEqual(entry.main(self.args("gate")), 2)
        self.write_sets(gain=0.06, t_p_digest="d1", vetoed=5)                    # with vetoed pairs the memories may differ
        self.assertEqual(entry.main(self.args("gate")), 0)

    def test_nothing_runs_when_m1_stops_or_builds_cf(self) -> None:
        for change in ({"proceeds": False}, {"cf_built": True}):
            self.write_m1(**change)
            self.assertEqual(entry.main(self.args("inventory")), 2)
            self.assertEqual(entry.main(self.args("gate")), 2)


if __name__ == "__main__":
    unittest.main()
