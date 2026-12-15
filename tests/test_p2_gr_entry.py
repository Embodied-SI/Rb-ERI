"""GR driver: the replay spec derived from a released observe spec, and the class tally of a trace job."""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for item in (ROOT / "src", ROOT / "ops" / "p2"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_gr  # noqa: E402

EPISODE = "procthor10k-0.1.2-train-00086"
SOURCE = "/data/caches/sam2/train"
OBSERVE = {
    "job_id": f"p2_02i/sam2/p2_dev/{EPISODE}/s7/observe", "phase": "p2_02i", "arm": "observe", "front_end": "sam2",
    "split": "p2_dev", "episode_id": EPISODE, "seed": 7, "frames": 896, "config": {"tau_r": 0.25}, "config_index": 2,
    "types": [], "s1_mode": "apart_only", "reading": True, "side_file": "/runs/side/side.npz", "reference_job": None,
    "dedup_period": 10, "heads": "/private/heads/weights_grouped.json",
    "audit_argv": ["--cache-root", SOURCE, "--episode-root", f"/data/raw/{EPISODE}", "--geometry-root", "/private/geometry",
                   "--episode-id", EPISODE, "--arm", "VSMT-lean", "--mask-source", "sam2", "--metrics-only",
                   "--configs", json.dumps([{"config": {"tau_r": 0.25}, "output_root": "/runs/observe/audit"}]),
                   "--heads", "/private/heads/weights_grouped.json"],
    "read_paths": [SOURCE, f"/data/raw/{EPISODE}", "/private/geometry", "/private/heads/weights_grouped.json"],
    "out": "/runs/observe", "our_commit": "a" * 40}


def flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


class ReplaySpec(unittest.TestCase):
    def test_an_arm_reads_its_grouped_cache_and_nothing_else_changes(self):
        out = Path("/gr/jobs/R-G") / EPISODE / "s7" / "run"
        spec = p2_gr.replay_spec(OBSERVE, arm="R-G", cache_root=Path("/gr/cache/R-G"), out=out, commit="b" * 40,
                                 reference=None)
        self.assertEqual(Path(flag(spec["audit_argv"], "--cache-root")), Path("/gr/cache/R-G"))
        self.assertEqual(Path(spec["read_paths"][0]), Path("/gr/cache/R-G"))
        self.assertEqual(spec["read_paths"][1:], OBSERVE["read_paths"][1:])
        entries = json.loads(flag(spec["audit_argv"], "--configs"))
        self.assertEqual(entries, [{"config": {"tau_r": 0.25}, "output_root": str(out / "audit")}])
        for name in ("--episode-root", "--geometry-root", "--episode-id", "--arm", "--mask-source", "--heads"):
            self.assertEqual(flag(spec["audit_argv"], name), flag(OBSERVE["audit_argv"], name))
        self.assertEqual((spec["phase"], spec["arm"], spec["gr_arm"], spec["reading"], spec["side_file"], spec["reference_job"]),
                         ("p2_gr", "observe", "R-G", False, None, None))
        self.assertEqual((spec["out"], spec["our_commit"], spec["seed"], spec["dedup_period"]), (str(out), "b" * 40, 7, 10))
        self.assertEqual(OBSERVE["reading"], True)  # the released spec is not changed in place

    def test_the_control_keeps_the_source_cache_and_names_the_released_job(self):
        reference = Path("/runs/observe/p2_job.json")
        spec = p2_gr.replay_spec(OBSERVE, arm="control", cache_root=None, out=Path("/gr/jobs/control/x/s7/run"),
                                 commit="b" * 40, reference=reference)
        self.assertEqual(flag(spec["audit_argv"], "--cache-root"), SOURCE)
        self.assertEqual(spec["read_paths"], OBSERVE["read_paths"])
        self.assertEqual(spec["reference_job"], str(reference))


class TraceJobs(unittest.TestCase):
    def test_the_base_level_writes_beside_the_private_one(self):
        import argparse

        base = {"job_id": f"p2_dev/sam2/{EPISODE}/s7/pieces", "episode_id": EPISODE, "seed": 7, "frames": 896,
                "released": {"frozen": "/runs/observe"}, "out": "/x"}
        original = p2_gr.p2_02f.dev_jobs
        p2_gr.p2_02f.dev_jobs = lambda args, commit: [dict(base)]
        try:
            for level, name in (("private", "trace"), ("base", "trace_base")):
                args = argparse.Namespace(out="/gr", level=level)
                job = p2_gr.jobs_of(args, "c" * 40, "trace", "O-G")[0]
                self.assertEqual(Path(job["out"]), Path("/gr/jobs/O-G") / EPISODE / "s7" / name)
                self.assertEqual((job["level"], job["observe_phase"]), (level, "p2_gr"))
                self.assertEqual(Path(job["released"]["frozen"]), Path("/gr/jobs/O-G") / EPISODE / "s7" / "run")
        finally:
            p2_gr.p2_02f.dev_jobs = original


class ClassTally(unittest.TestCase):
    def test_object_frames_are_counted_by_mask_and_record_class(self):
        table = {"columns": ["tick", "key", "scope", "mask_class", "record_after"],
                 "rows": [[1, "Sofa|1|1", "object", "own", "one"], [2, "Sofa|1|1", "object", "pieces", "several"],
                          [2, "Dresser|1|2___3", "object", "absorbed", "none_never_unseen"],
                          [2, "wall|1", "structural", "own", "one"]]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "objects.json.gz"
            path.write_bytes(gzip.compress(json.dumps(table).encode("utf-8")))
            tally = p2_gr.class_tally(path)
        self.assertEqual(tally["mask_class"], {"own": 1, "pieces": 1, "absorbed": 1})
        self.assertEqual(tally["record_after"], {"one": 1, "several": 1, "none_never_unseen": 1})
        self.assertEqual(tally["mask_by_record"]["pieces/several"], 1)
        self.assertEqual((tally["parts_mask_class"], tally["parts_record_after"]),
                         ({"absorbed": 1}, {"none_never_unseen": 1}))
        total: dict = {}
        p2_gr.add_tally(total, tally)
        p2_gr.add_tally(total, tally)
        self.assertEqual(total["mask_class"]["own"], 2)


if __name__ == "__main__":
    unittest.main()
