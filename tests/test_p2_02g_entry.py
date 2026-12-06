"""P2-02g entry (ruling of 2026-12-06 on check K): plan, retracts and report on a fake P2-02 output tree, and the probed
job end to end with a stand-in for the frozen replay (``p2_02_job.run_job``).

The fake tree holds released frozen, O, OS, OM and OG jobs of two houses (receipts, ``p2_job.json``, history logs);
the stand-in replay drives one OG run of ``test_p2_02g_probe`` through the observer while the probe is installed.
CPU only; no frozen node audit runs.
"""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_02g  # noqa: E402
import p2_02g_job  # noqa: E402
import p2_02_replay as replay  # noqa: E402

from identity_revision import p2_02_oracle as oracle  # noqa: E402
from test_p2_02g_probe import MUG, ORIGINAL_MERGE_SYMPTOMS, Runner, probed, scenario  # noqa: E402


class Entry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.protocol = replay.load_protocol()
        self.pairs = [("procthor10k-0.1.2-train-00269", 7, 40), ("procthor10k-0.1.2-train-00359", 7, 30)]

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def released(self, episode: str, seed: int, variant: str, per_event: list[dict]) -> Path:
        path = p2_02g.released_dir(self.protocol, self.root / "p2-02-out", episode, seed, variant)
        path.mkdir(parents=True)
        (path / "receipt.json").write_text(json.dumps({"status": "succeeded", "code_commit": "5d5da89", "outputs": {},
                                                       "run_seconds": 1800.0, "peak_rss_mib": 1200.0}), encoding="utf-8")
        job = {"analysis": {"per_event": per_event}, "first_paper": {"report": {"false_retract_rate": {
            "false_retracts": 1, "judged_retracts": 4, "ambiguous_retracts": 0}}}}
        (path / "p2_job.json").write_text(json.dumps(job), encoding="utf-8")
        history = {"transaction_log": [{"tick": 3, "operations": [{"atom": "RETRACT", "entity_id": "e1"}]}], "journal": []}
        with gzip.open(path / "history.json.gz", "wt", encoding="utf-8") as handle:
            json.dump(history, handle)
        return path

    def tree(self) -> None:
        kept = {"object": MUG, "tick": 3, "hc10": True, "hc_end": True}
        missed = {"object": MUG, "tick": 3, "hc10": False, "hc_end": False}
        for episode, seed, _ in self.pairs:
            for variant in p2_02g.RETRACT_VARIANTS:
                self.released(episode, seed, variant, [missed if variant == "OG" and episode.endswith("00269") else kept])

    def test_plan_then_report(self) -> None:
        self.tree()
        out = self.root / "p2-02g-out"
        with mock.patch.object(p2_02g, "pairs", return_value=self.pairs):
            self.assertEqual(p2_02g.main(["plan", "--p2-02-out", str(self.root / "p2-02-out"), "--out", str(out)]), 0)
            plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["selected_events"], {"10": 1, "end": 1, "any": 1})
            self.assertEqual([r["episode_id"] for r in plan["pairs"]], ["procthor10k-0.1.2-train-00269"])
            self.assertEqual(plan["predicted_cpu_hours"], 0.5)
            with mock.patch.object(p2_02g, "ProcessPoolExecutor", ThreadPoolExecutor), \
                    mock.patch.object(p2_02g.common, "resources", return_value={"vcpu": 4, "memory_bytes": 16 * 2 ** 30}):
                self.assertEqual(p2_02g.main(["retracts", "--p2-02-out", str(self.root / "p2-02-out"), "--out", str(out)]), 0)
        retracts = json.loads((out / "retracts.json").read_text(encoding="utf-8"))
        self.assertEqual(len(retracts["rows"]), 10)
        export = self.root / "p2_02g.json"
        self.assertEqual(p2_02g.main(["report", "--out", str(out), "--export", str(export)]), 2)  # no probed replay yet
        job = p2_02g.probe_jobs(self.protocol, plan, SimpleNamespace(out=str(out), frozen_root="/frozen"), "abc")[0]
        self.assertEqual(job["probe_of"], str(p2_02g.released_dir(self.protocol, self.root / "p2-02-out",
                                                                  "procthor10k-0.1.2-train-00269", 7, "OG")))
        directory = Path(job["out"])
        directory.mkdir(parents=True)
        (directory / "receipt.json").write_text(json.dumps({"status": "succeeded", "code_commit": "abc", "outputs": {},
                                                            "identity": {"identical": True}}), encoding="utf-8")
        _, recorder = probed("far_dissimilar")
        with gzip.open(directory / "probe.json.gz", "wt", encoding="utf-8") as handle:
            json.dump({**recorder.payload(), "frames": 40, "identity": {"identical": True}}, handle)
        self.assertEqual(p2_02g.main(["report", "--out", str(out), "--export", str(export)]), 0)
        report = json.loads(export.read_text(encoding="utf-8"))
        self.assertTrue(report["mechanism"]["passed"])
        self.assertEqual(report["attribution"]["10"]["categories"]["no_symptom_cosine"], 1)
        self.assertEqual(report["attribution"]["end"]["categories"]["no_symptom_cosine"], 1)
        self.assertEqual(report["retracts"]["OG"]["by_origin"]["untouched"], 2)
        self.assertNotIn("successor_ages", report["retract_rows"][0])
        self.assertEqual(p2_02g.identity_failures([job]), [])

    def test_plan_refuses_unfinished_jobs(self) -> None:
        with mock.patch.object(p2_02g, "pairs", return_value=self.pairs[:1]):
            self.assertEqual(p2_02g.main(["plan", "--p2-02-out", str(self.root / "p2-02-out"),
                                          "--out", str(self.root / "o")]), 2)

    def test_probed_job_end_to_end_with_a_stand_in_replay(self) -> None:
        """``p2_02g_job.main``: released receipt check, probe installed around the replay, identity, outputs, receipt.
        The stand-in for ``p2_02_job.run_job`` drives an OG run through the observer and writes the released payload."""

        released = self.released("procthor10k-0.1.2-train-00269", 7, "OG", [])
        payload = json.loads((released / "p2_job.json").read_text(encoding="utf-8"))
        payload.update({"first_paper": {**payload["first_paper"], "final_memory_digest": "d", "trajectory_sha256": "t",
                                        "frames": 4},
                        "analysis": {"per_event": [], "history_continuity": {}}, "oracle": {}})
        (released / "p2_job.json").write_text(json.dumps(payload), encoding="utf-8")
        (released / "job_spec.json").write_text(json.dumps(self.released_spec(released)), encoding="utf-8")
        out = self.root / "probe-job"
        seen = {}

        def stand_in(spec: dict) -> dict:
            seen["spec"] = spec
            scenario(Runner(), "far_dissimilar")  # the recorder is installed on the observer class meanwhile
            Path(spec["out"]).mkdir(parents=True, exist_ok=True)
            (Path(spec["out"]) / "p2_job.json").write_text(json.dumps(payload if not seen.get("change") else
                                                                      {**payload, "oracle": {"merges": 1}}), encoding="utf-8")
            return {"outputs": {"p2_job.json": "sha"}}

        spec = {"job_id": "validation/instance/ep/s7/OG", "variant": "OG", "probe_of": str(released), "out": str(out),
                "frozen_root": "/frozen", "our_commit": "abc"}
        (self.root / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        with mock.patch.object(p2_02g_job.p2_02_job, "frozen_paths"), \
                mock.patch.object(p2_02g_job.p2_02_job, "run_job", side_effect=stand_in):
            self.assertEqual(p2_02g_job.main(["--spec", str(self.root / "spec.json")]), 0)
            receipt = json.loads((out / "receipt.json").read_text(encoding="utf-8"))
            self.assertEqual((receipt["status"], receipt["probed_ticks"]), ("succeeded", 1))
            self.assertIn(p2_02g_job.PROBE_FILE, receipt["outputs"])
            self.assertEqual(seen["spec"]["out"], str(out))
            self.assertEqual(seen["spec"]["variant"], "OG")
            configs = json.loads(seen["spec"]["audit_argv"][seen["spec"]["audit_argv"].index("--configs") + 1])
            self.assertEqual(configs[0]["output_root"], str(out / "audit"))
            with gzip.open(out / p2_02g_job.PROBE_FILE, "rt", encoding="utf-8") as handle:
                written = json.load(handle)
            self.assertEqual([t["tick"] for t in written["ticks"]], [4])
            self.assertIs(oracle.merge_symptoms, ORIGINAL_MERGE_SYMPTOMS)  # restored after the replay
            seen["change"] = True
            self.assertEqual(p2_02g_job.main(["--spec", str(self.root / "spec.json")]), 1)
            receipt = json.loads((out / "receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt["identity"]["differing"], ["oracle"])

    @staticmethod
    def released_spec(released: Path) -> dict:
        """A released OG ``job_spec.json`` in the shape ``p2_02_replay.build_jobs`` writes (audit output under it)."""

        entries = [{"config": {"tau_r": 0.8}, "output_root": str(released / "audit")}]
        return {"job_id": "validation/instance/ep/s7/OG", "variant": "OG", "episode_id": "ep", "seed": 7,
                "frozen_root": "/frozen", "out": str(released), "our_commit": "5d5da89",
                "audit_argv": ["--cache-root", "/data/cache", "--episode-id", "ep", "--metrics-only",
                               "--configs", json.dumps(entries), "--heads", "/data/heads.json"]}

    def test_replay_spec_points_the_audit_at_the_probe_directory(self) -> None:
        """The frozen node audit refuses an existing audit, so the replay must not write under the released job."""

        released = self.root / "p2-02-out" / "jobs" / "OG"
        out = self.root / "p2-02g-out" / "jobs" / "OG"
        spec = {"out": str(out), "our_commit": "abc", "frozen_root": "/frozen"}
        base = self.released_spec(released)
        replay_spec = p2_02g_job.replay_spec_of(base, spec)
        argv = replay_spec["audit_argv"]
        at = argv.index("--configs") + 1
        self.assertEqual(json.loads(argv[at]), [{"config": {"tau_r": 0.8}, "output_root": str(out / "audit")}])
        self.assertEqual(argv[:at] + argv[at + 1:], base["audit_argv"][:at] + base["audit_argv"][at + 1:])
        self.assertEqual((replay_spec["out"], replay_spec["our_commit"]), (str(out), "abc"))
        self.assertNotIn(str(released), json.dumps(replay_spec["audit_argv"]))
        self.assertEqual(base["audit_argv"][at], json.dumps([{"config": {"tau_r": 0.8},
                                                               "output_root": str(released / "audit")}]))  # not mutated
        elsewhere = {**base, "audit_argv": [*base["audit_argv"][:at],
                                            json.dumps([{"config": {}, "output_root": "/other/audit"}])]}
        with self.assertRaises(ValueError):
            p2_02g_job.replay_spec_of(elsewhere, spec)
        named = {**base, "audit_argv": [*base["audit_argv"], "--log", str(released / "x.log")]}
        with self.assertRaises(ValueError):
            p2_02g_job.replay_spec_of(named, spec)

    def test_job_identity(self) -> None:
        released = {"first_paper": {"final_memory_digest": "d", "trajectory_sha256": "t"},
                    "analysis": {"history_continuity": {"kept10": 1}, "per_event": [{"hc10": True}]}, "oracle": {"merges": 1}}
        self.assertTrue(p2_02g_job.identity(released, json.loads(json.dumps(released)))["identical"])
        changed = json.loads(json.dumps(released))
        changed["oracle"]["merges"] = 2
        self.assertEqual(p2_02g_job.identity(released, changed)["differing"], ["oracle"])



if __name__ == "__main__":
    unittest.main()
