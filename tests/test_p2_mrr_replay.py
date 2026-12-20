"""Missing-residual replay (``ops/p2/p2_mrr_replay.py`` and ``p2_mrr_replay_job.py``): the spec rewrites, the
house selection, the per-object detail and class, and the reading rule fixed before the run."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "ops" / "p2"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import p2_common as common  # noqa: E402
import p2_mrr_replay as driver  # noqa: E402
import p2_mrr_replay_job as job  # noqa: E402

OLD = "/root/autodl-tmp/p2-sam2-lgconf/cache/L-G"
NEW = "/root/autodl-tmp/p2-sam2-lgval/diag/mrr/cache/L-G"


CONFIG = {"config": {"tau_r": 0.25}, "output_root": "/old/out/audit"}


def run_spec() -> dict:
    return {"job_id": "p2_dev2/sam2/ep/s7/run-L-G", "out": "/old/out", "our_commit": "a" * 40, "arm": "observe",
            "audit_argv": ["--cache-root", OLD, "--episode-id", "ep", "--configs", json.dumps([CONFIG])],
            "read_paths": [OLD, "/raw/ep"], "seed": 7}


def argv_with(cache: str, output_root: Path) -> list:
    return ["--cache-root", cache, "--episode-id", "ep", "--configs",
            json.dumps([{**CONFIG, "output_root": str(output_root)}])]


def entity(eid: str, state: str, centroid: list[float], labels: list[str | None]) -> dict:
    return {"entity_id": eid, "state": state, "centroid_m": centroid,
            "evidence": [{"frame_digest": f"f{n}", "fragment_id": "fragment:0000", "label": label}
                         for n, label in enumerate(labels)]}


def detail(entities: list[dict], *, observable: bool = True, residual: tuple[str, ...] = ()) -> dict:
    def identity(e: dict) -> dict:
        keyed = [i["label"] for i in e["evidence"] if i["label"]]
        top = max(set(keyed), key=keyed.count) if keyed else None
        share = keyed.count(top) / len(keyed) if keyed else 0.0
        return {"key": top if share > 0.5 else None, "share": share, "resolvable": share > 0.5}

    return job.object_detail(key="Bowl|1", kind="move", old_centroid=[0.0, 0.0, 0.0], observable=observable,
                             entities=entities, identity=identity, label_of=lambda i: i["label"], delta=0.5,
                             present_states=("active", "dormant"), residual_keys=residual)


class Specs(unittest.TestCase):
    def test_the_replay_changes_out_id_commit_and_the_cache_root_only(self):
        new = job.replay_spec(run_spec(), out=Path("/new/out"), commit="b" * 40, cache_from=OLD, cache_to=NEW)
        self.assertEqual(new["audit_argv"], argv_with(NEW, Path("/new/out") / "audit"))
        self.assertEqual(new["read_paths"], [NEW, "/raw/ep"])
        self.assertEqual((new["out"], new["our_commit"], new["job_id"]),
                         (str(Path("/new/out")), "b" * 40, "mrr/p2_dev2/sam2/ep/s7/run-L-G"))
        self.assertEqual({k: v for k, v in new.items() if k not in ("audit_argv", "read_paths", "out", "our_commit", "job_id")},
                         {k: v for k, v in run_spec().items() if k not in ("audit_argv", "read_paths", "out", "our_commit", "job_id")})

    def test_a_frozen_replay_keeps_its_arguments_but_the_audit_output(self):
        new = job.replay_spec(run_spec(), out=Path("/new/out"), commit="b" * 40, cache_from=None, cache_to=None)
        self.assertEqual(new["audit_argv"], argv_with(OLD, Path("/new/out") / "audit"))
        self.assertEqual(new["read_paths"], run_spec()["read_paths"])

    def test_a_released_run_of_two_configurations_is_refused(self):
        spec = run_spec()
        spec["audit_argv"] = [*spec["audit_argv"][:-1], json.dumps([CONFIG, CONFIG])]
        with self.assertRaises(ValueError):
            job.replay_spec(spec, out=Path("/o"), commit="b", cache_from=None, cache_to=None)

    def test_a_cache_root_the_run_does_not_read_is_refused(self):
        with self.assertRaises(ValueError):
            job.replay_spec(run_spec(), out=Path("/o"), commit="b", cache_from="/elsewhere", cache_to=NEW)
        with self.assertRaises(ValueError):
            job.replay_spec(run_spec(), out=Path("/o"), commit="b", cache_from=OLD, cache_to=None)

    def test_the_cache_spec_changes_out_cache_id_and_commit_only(self):
        released = {"job_id": "p2_dev2/sam2/ep/s7/cache-L-G", "gr_arm": "L-G", "out": "/old", "cache": f"{OLD}/ep",
                    "our_commit": "a", "head_sha256": "h"}
        new = driver.cache_spec(released, out=Path("/d/jobs/L-G/ep/cache"), cache=Path("/d/cache/L-G/ep"), commit="b")
        self.assertEqual(new, {**released, "out": str(Path("/d/jobs/L-G/ep/cache")), "cache": str(Path("/d/cache/L-G/ep")),
                               "our_commit": "b", "job_id": "mrr/p2_dev2/sam2/ep/s7/cache-L-G"})
        with self.assertRaises(common.EntryRefusal):
            driver.cache_spec({**released, "gr_arm": "R-G"}, out=Path("/o"), cache=Path("/c"), commit="b")


class Selection(unittest.TestCase):
    def test_houses_with_a_residual_under_either_arm(self):
        counts = {"a": {"frozen": 1, "L-G": 0}, "b": {"frozen": 0, "L-G": 2}, "c": {"frozen": 0, "L-G": 0},
                  "d": {"frozen": 1, "L-G": 1}}
        self.assertEqual(driver.select_houses(counts), ["a", "b", "d"])


class Classes(unittest.TestCase):
    def test_counted_by_the_metric(self):
        d = detail([entity("e1", "active", [0.1, 0, 0], ["Bowl|1"] * 3)], residual=("Bowl|1",))
        self.assertEqual(job.object_class(d), "residual")

    def test_evidence_near_the_old_place_in_a_record_of_another_object(self):
        d = detail([entity("e1", "dormant", [0.2, 0, 0], ["Table|2"] * 3 + ["Bowl|1"])])
        self.assertEqual(d["near"][0]["identity_key"], "Table|2")
        self.assertEqual((d["near"][0]["evidence_of_key"], d["near"][0]["evidence_keyed"]), (1, 4))
        self.assertEqual(job.object_class(d), "near_unattributed")

    def test_nothing_of_the_object_near_the_old_place(self):
        far = entity("e1", "active", [3.0, 0, 0], ["Bowl|1"] * 3)
        retracted = entity("e2", "retracted", [0.1, 0, 0], ["Bowl|1"] * 3)
        other = entity("e3", "active", [0.1, 0, 0], ["Table|2"] * 3)
        d = detail([far, retracted, other])
        self.assertEqual([row["entity_id"] for row in d["near"]], ["e3"])
        self.assertEqual(job.object_class(d), "near_clean")

    def test_an_object_whose_old_place_was_never_observable_is_not_judged(self):
        d = detail([entity("e1", "active", [0.1, 0, 0], ["Bowl|1"] * 3)], observable=False, residual=())
        self.assertEqual(job.object_class(d), "not_judged")


class Reading(unittest.TestCase):
    def test_attribution_when_most_lg_only_objects_sit_unattributed_under_frozen(self):
        classes = {"L-G": {"a/x": "residual", "a/y": "residual", "b/z": "residual", "c/w": "near_clean"},
                   "frozen": {"a/x": "near_unattributed", "a/y": "near_unattributed", "b/z": "near_clean",
                              "c/w": "residual"}}
        r = driver.reading(classes)
        self.assertEqual((r["lg_only"], r["frozen_only"], r["reading"]), (["a/x", "a/y", "b/z"], ["c/w"], "attribution"))
        self.assertEqual(r["lg_only_under_frozen"], {"near_unattributed": 2, "near_clean": 1})

    def test_real_when_most_are_clean_under_frozen_and_mixed_at_a_tie(self):
        real = {"L-G": {"x": "residual", "y": "residual", "z": "residual"},
                "frozen": {"x": "near_clean", "y": "near_clean", "z": "near_unattributed"}}
        self.assertEqual(driver.reading(real)["reading"], "real")
        tie = {"L-G": {"x": "residual", "y": "residual"}, "frozen": {"x": "near_clean", "y": "near_unattributed"}}
        self.assertEqual(driver.reading(tie)["reading"], "mixed")

    def test_objects_counted_under_both_arms_take_no_part(self):
        classes = {"L-G": {"x": "residual"}, "frozen": {"x": "residual"}}
        r = driver.reading(classes)
        self.assertEqual((r["lg_only"], r["both"], r["reading"]), ([], ["x"], None))


if __name__ == "__main__":
    unittest.main()
