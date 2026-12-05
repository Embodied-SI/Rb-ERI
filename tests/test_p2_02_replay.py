"""P2-02 replay: the observer on frames committed by the frozen executor, the job plumbing and the entry point.

- Observer: a four-frame run through ``lean_memory.apply_program`` with the runner's state handling around it.  O
  repairs at the deduplication tick and the run continues from the repaired state; frozen only reads; OL relabels
  without feeding back.
- Attachment: the teacher subclass and the ``fragment_instances`` capture, on stand-in classes.
- Job: the sys.path order, the foreign-module guard and check E2's comparison.
- Entry: the registered protocol, the job list, worker sizing, resume (kept, blocked, set aside, retried, killed),
  start order and the E2 summary; merge order of the rows.
CPU only.  Subprocesses run a stand-in job script, never the frozen node audit.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for item in (PROJECT_ROOT / "src", PROJECT_ROOT / "ops" / "p2"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import p2_02_job as job_module  # noqa: E402
import p2_02_replay as replay  # noqa: E402

from identity_revision import p2_02_errors as errors  # noqa: E402
from identity_revision import p2_02_merge as merge  # noqa: E402
from identity_revision import p2_02_observer as obs  # noqa: E402
from identity_revision import p2_02_oracle as oracle  # noqa: E402
from vsmt import lean_memory as lm  # noqa: E402
from vsmt import lean_runner as lr  # noqa: E402
from vsmt import lean_teacher as lt  # noqa: E402

MUG, BOWL = "Mug|surface|2|4", "Bowl|surface|3|1"


def digest(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def frag(fid: str, descriptor: list[float], x: float, *, pixels: int = 400) -> dict:
    return {"fragment_id": fid, "descriptor": descriptor, "centroid_m": [x, 0.0, 0.0],
            "aabb_min_m": [x - 0.1, -0.1, -0.1], "aabb_max_m": [x + 0.1, 0.1, 0.1], "pixel_count": pixels,
            "supported_by": None}


class FakeRunner:
    """The runner's state handling around ``apply_program`` (no scoring): what the observer sees per frame."""

    def __init__(self, *, variant: str, period: int = 2, open_loop: bool = False) -> None:
        self.teacher = SimpleNamespace(evidence={}, interventions={}, window_end=None, carriers_before_move={})
        self.observer = obs.Observer(variant=variant, dedup_period=period, open_loop=open_loop).bind(self.teacher)
        self.state = {"memory": lm.empty_memory(episode_id="ep-0001"), "existence_history": {}, "surface_points": {},
                      "arm_state": {"log_odds": {}}}
        self.produced: list[dict] = []

    def key(self, seed: str, fid: str) -> str:
        return errors.evidence_key(digest(seed), fid)

    def frame(self, seed: str, ops: list[tuple]) -> dict:
        dg = digest(seed)
        program, fragments, assignment, targets, instances, points = [], [], {}, {}, {}, {}
        for atom, fragment, label, *target in ops:
            fid = fragment["fragment_id"]
            self.teacher.evidence[errors.evidence_key(dg, fid)] = label  # label_frame labels before the observer runs
            program.append({"atom": atom, "fragment": fragment, **({"entity_id": target[0]} if target else {})})
            fragments.append(fragment)
            assignment[fid] = target[0] if target else f"birth:{fid}"
            targets[fid] = {"key": label}
            instances[fid] = {"overlap": {label: 1.0}, "pixel_count": fragment["pixel_count"]}
            points[fid] = [[fragment["centroid_m"][0], 0.0, 0.0]]
        memory = lm.apply_program(self.state["memory"], {"frame_digest": dg, "operations": program}, method_id="p2.test.v1",
                                  dormancy_missed_opportunity_limit=2, dedup=None)
        self.produced.append(memory)
        live = [str(e["entity_id"]) for e in memory["entities"]]
        matched = {str(t[0]) for _, _, _, *t in ops if t}
        history = {e: {"matches_since_birth": self.state["existence_history"].get(e, {}).get("matches_since_birth", 0.0)
                       + (1.0 if e in matched else 0.0)} for e in live}
        state = {"memory": memory, "existence_history": history, "arm_state": {"log_odds": {**{e: 1.0 for e in live}, "ghost": 0.0}},
                 "surface_points": lr.updated_surface_store(self.state["surface_points"], memory,
                                                            {"frame_digest": dg, "fragment_surface_points": points})}
        tick = int(memory["tick"])
        step = {"receipt": {"tick": tick, "frame_digest": dg, "recall": {fid: [] for fid in assignment}, "assignment": assignment},
                "state": state, "view": {"fragments": fragments}}
        record = {"tick": tick, "frame_index": tick - 1, "targets": targets, "identity_continuity": None, "recovery_flags": None}
        self.observer.observe(step, record, teacher=self.teacher, cache_frame={lr.PUBLIC_DEPTH_VIEW_KEY: {"fragment_surface_points": points}},
                              private_record={"object_visibility": {}}, instances=instances, truth_table={}, tracker_truth={})
        self.state = step["state"]  # the runner continues from this state (repaired or not)
        return step


def four_frames(run: FakeRunner, *, after_split: str | None = None) -> tuple[list[dict], str]:
    """f1 BIRTH m (mug); f2 BIND m <- bowl; f3 BIND <- mug (to ``after_split`` when given, else m); f4 BIRTH (mug, 0.5 m)."""

    steps = [run.frame("f1", [("BIRTH", frag("region:0001", [1.0, 0.0, 0.0], 0.0), MUG)])]
    m = next(o["entity_id"] for o in run.produced[-1]["transaction_log"][-1]["operations"])
    steps.append(run.frame("f2", [("BIND", frag("region:0002", [0.0, 1.0, 0.0], 0.05), BOWL, m)]))
    target = m if after_split is None else after_split(run)
    steps.append(run.frame("f3", [("BIND", frag("region:0003", [1.0, 0.0, 0.0], 0.0), MUG, target)]))
    steps.append(run.frame("f4", [("BIRTH", frag("region:0004", [1.0, 0.0, 0.0], 0.5), MUG)]))
    return steps, m


def evidence_keys(entity: dict) -> set[str]:
    return {errors.evidence_key(i["frame_digest"], i["fragment_id"]) for i in entity["evidence"]}


def mug_successor(run: FakeRunner) -> str:
    split = next(e for e in run.observer.journal if e["kind"] == "split")
    return next(i for i, instance in split["successors"].items() if instance == MUG)


class Stores(unittest.TestCase):
    def test_fragment_and_surface_stores_round_trip_exactly(self) -> None:
        store = obs.FragmentStore()
        fragment = frag("region:0001", [0.1, 1 / 3, 2 ** -30], 0.7)
        store.add(4, digest("f4"), [fragment])
        key = errors.evidence_key(digest("f4"), "region:0001")
        read = store[key]
        self.assertEqual(read, {"tick": 4, "fragment": fragment})
        read["fragment"]["centroid_m"][0] = 9.0  # a reader's copy, never the store's
        self.assertEqual(store[key]["fragment"]["centroid_m"][0], 0.7)
        with self.assertRaises(obs.P2ObserverError):
            store.add(4, digest("f4"), [fragment])
        surface = obs.SurfaceStore()
        surface.add(digest("f4"), {"region:0001": [[0.1, 0.2, 1 / 3]]})
        self.assertEqual(surface[key], [[0.1, 0.2, 1 / 3]])
        self.assertIn(key, surface)


class ObserverOnFrozenExecutor(unittest.TestCase):
    def test_o_repairs_in_place_and_the_run_continues(self) -> None:
        run = FakeRunner(variant="O")
        steps, m = four_frames(run, after_split=mug_successor)
        produced_t2, state_t2 = run.produced[1], steps[1]["state"]
        self.assertIsNot(state_t2["memory"], produced_t2)  # tick 2 is a deduplication tick: repaired in place
        by_id = {e["entity_id"]: e for e in state_t2["memory"]["entities"]}
        self.assertEqual(by_id[m]["state"], "retracted")
        mug_id = mug_successor(run)
        self.assertEqual(evidence_keys(by_id[mug_id]), {run.key("f1", "region:0001")})
        self.assertEqual(state_t2["existence_history"][mug_id], {"matches_since_birth": 1.0})  # m's summary
        self.assertIn(run.key("f1", "region:0001"), state_t2["surface_points"])  # refilled: the runner had dropped it
        self.assertNotIn("ghost", state_t2["arm_state"]["log_odds"])
        final = run.state["memory"]
        live_mugs = [e for e in final["entities"] if e["state"] != "retracted" and MUG in {run.teacher.evidence[k] for k in evidence_keys(e)}]
        self.assertEqual([e["entity_id"] for e in live_mugs], [mug_id])  # tick 4: the new mug lineage merged
        self.assertEqual(len(run.observer.edits_by_tick[4]), 1)
        analysis = run.observer.analyse(final["transaction_log"])  # also checks the ledger against the final memory
        self.assertEqual(analysis["conflation"]["records"], 0)
        self.assertEqual(analysis["fragmentation"]["fragmented_instances"], 0)
        self.assertEqual(analysis["idf1"]["idf1"], 1.0)
        # one split; the merge of two pure mug lineages raises no OM conflation event
        self.assertEqual((analysis["oracle"]["splits"], analysis["oracle"]["merge_events"]), (1, 0))
        summary = run.observer.journal_summary()
        self.assertEqual((summary["splits"], summary["split_successors"], summary["merges"]), (1, 2, 1))
        inputs = json.loads(json.dumps(run.observer.run_inputs(final["transaction_log"])))  # JSON-ready history log
        self.assertEqual(sorted(inputs["oracle_edits_by_tick"]), ["2", "4"])
        self.assertEqual(inputs["totals"], {BOWL: 1, MUG: 3})

    def test_frozen_only_reads(self) -> None:
        run = FakeRunner(variant="frozen")
        steps, m = four_frames(run)
        for step, produced in zip(steps, run.produced):
            self.assertIs(step["state"]["memory"], produced)
        self.assertIsNone(run.observer.fragments)
        self.assertIsNone(run.observer.surface)
        self.assertEqual((run.observer.journal, run.observer.edits_by_tick), ([], {}))
        analysis = run.observer.analyse(run.state["memory"]["transaction_log"])
        self.assertEqual(analysis["conflation"]["records"], 1)
        self.assertEqual(analysis["fragmentation"]["extra_lineages_by_subtype"]["F1"], 1)  # m was a mug carrier, not recalled

    def test_open_loop_relabels_without_feedback(self) -> None:
        run = FakeRunner(variant="frozen", open_loop=True)
        seen = []
        with mock.patch.object(obs.OpenLoopEvaluation, "frame", lambda self, **kw: seen.append(kw["memory"])):
            steps, m = four_frames(run)
        for step, produced in zip(steps, run.produced):
            self.assertIs(step["state"]["memory"], produced)  # never fed back
        self.assertIs(seen[0], run.produced[0])
        self.assertIs(seen[1], run.produced[1])  # tick 2 is scored before its own OL edits
        relabelled = {e["entity_id"]: e for e in seen[2]["entities"]}
        self.assertEqual(evidence_keys(relabelled[m]), {run.key("f3", "region:0003")})  # the revived lineage
        successors = next(e for e in run.observer.ol_journal if e["kind"] == "split")["successors"]
        for new_id, instance in successors.items():
            expected = {MUG: run.key("f1", "region:0001"), BOWL: run.key("f2", "region:0002")}[instance]
            self.assertEqual(evidence_keys(relabelled[new_id]), {expected})
        analysis = run.observer.analyse(run.state["memory"]["transaction_log"], open_loop=True)
        self.assertEqual(analysis["conflation"]["records"], 0)
        self.assertEqual(analysis["fragmentation"]["fragmented_instances"], 0)
        self.assertEqual(analysis["oracle"]["revivals"], 1)
        frozen = run.observer.analyse(run.state["memory"]["transaction_log"]) if run.observer.ledger else None
        self.assertIsNone(frozen)  # the frozen variant keeps no live ledger of its own

    def test_relabelling_before_any_edit_is_the_frozen_memory(self) -> None:
        run = FakeRunner(variant="frozen", open_loop=True)
        with mock.patch.object(obs.OpenLoopEvaluation, "frame", lambda self, **kw: None):
            four_frames(run)
        ledger = errors.IdentityLedger(run.teacher.evidence, open_loop=True)
        for record in run.produced[1]["transaction_log"]:
            ledger.apply_log_record(record, recall={o["fragment_id"]: [] for o in record["operations"] if o["atom"] == "BIRTH"})
        relabelled = oracle.relabelled_memory(run.produced[1], ledger, run.observer.fragments)
        self.assertEqual(relabelled["memory_digest"], run.produced[1]["memory_digest"])

    def test_open_loop_frame_uses_the_frozen_functions(self) -> None:
        run = FakeRunner(variant="frozen")
        four_frames(run)
        memory = run.produced[-1]
        teacher = SimpleNamespace(evidence=run.teacher.evidence, policy={"delta_moved_m": 0.5}, iou_min=0.3, window_end=None,
                                  interventions={}, _after_window=lambda index: False)
        truth = {MUG: {"present": True, "in_scope": True, "centroid_m": [0.0, 0.0, 0.0], "aabb_min_m": [-0.1, -0.1, -0.1],
                       "aabb_max_m": [0.1, 0.1, 0.1]},
                 BOWL: {"present": False, "in_scope": True}}
        record = {"tick": 4, "frame_index": 3, "frame_digest": digest("f4"), "targets": {}, "training_record": {}, "nuisance": {},
                  "existence_labels": {}, "existence_truth_box_iou": {}, "decomposition": {"totals": {}},
                  "false_retract": {"false_retracts": 0}, "identity_continuity": None, "recovery_flags": None,
                  "missing_residual": None, "size_and_cost": {"runtime_per_frame_s": 0.5, "peak_memory_bytes": 7}}
        evaluation = obs.OpenLoopEvaluation()
        evaluation.frame(teacher=teacher, record=record, receipt={"assignment": {}, "frame_digest": digest("f4")}, memory=memory,
                         ledger=errors.IdentityLedger(run.teacher.evidence), truth_table=truth, tracker_truth={})
        expected = lt.evaluate_frame(memory, truth_objects=truth, evidence_instance=run.teacher.evidence, iou_min=0.3, delta_moved_m=0.5)
        frame = evaluation.frames[0]
        self.assertEqual(frame["node_prf1"], {k: expected[k] for k in lt.METRIC_FIELDS["node_prf1"]})
        self.assertEqual(frame["false_retract"], {"false_retracts": 0})  # the runner's decisions stay the frozen ones
        self.assertFalse(set(obs.FROZEN_FRAME_EXCLUDED) & set(frame))

        class Teacher:
            def __init__(self) -> None:
                self.frames, self.continuity = ["frozen"], {"kept": 9}
                self.recovery_frames, self.retrieval, self.retrieval_per_object, self.carriers_before_move = [], {}, {}, {}

            def episode_report(self) -> dict:
                return {"frames": list(self.frames), "continuity": dict(self.continuity)}

        frozen_teacher = Teacher()
        report = obs.open_loop_report(frozen_teacher, evaluation)
        self.assertEqual((len(report["frames"]), report["continuity"]["kept"]), (1, 0))
        self.assertEqual(frozen_teacher.frames, ["frozen"])  # the frozen teacher is untouched


class Attachment(unittest.TestCase):
    def test_teacher_subclass_and_instance_capture(self) -> None:
        module = types.SimpleNamespace(fragment_instances=lambda cache, masks, image, labels: {"region:0001": {"overlap": {MUG: 1.0}}})
        slot = obs.install_instance_capture(module)
        wrapped = module.fragment_instances
        self.assertIs(obs.install_instance_capture(module), slot)  # idempotent
        self.assertIs(module.fragment_instances, wrapped)

        class Base:
            def __init__(self, *, arm: str) -> None:
                self.arm = arm
                self.builder = SimpleNamespace(update=lambda record, tracker: {"table_of": record["n"]})

            def label_frame(self, step, *, cache_frame, private_record, masks, label_image, runtime_s, peak_memory_bytes):
                module.fragment_instances(cache_frame, masks, label_image, {})
                self.builder.update(private_record, {"tracker": private_record["n"]})
                return {"record": step["n"]}

        calls = []
        stub = SimpleNamespace(observe=lambda step, record, **kw: calls.append((step, record, kw)))
        cls = obs.observed_teacher_class(Base, lambda teacher: stub, instances=slot)
        teacher = cls(arm="VSMT-lean")
        out = teacher.label_frame({"n": 3}, cache_frame="c", private_record={"n": 5}, masks=None, label_image=None,
                                  runtime_s=0.1, peak_memory_bytes=1)
        self.assertEqual(out, {"record": 3})
        _, record, kw = calls[0]
        self.assertEqual(record, {"record": 3})
        self.assertEqual(kw["instances"], {"region:0001": {"overlap": {MUG: 1.0}}})
        self.assertEqual((kw["truth_table"], kw["tracker_truth"]), ({"table_of": 5}, {"tracker": 5}))
        self.assertIs(kw["teacher"], teacher)
        self.assertTrue(issubclass(cls, Base))


class JobPlumbing(unittest.TestCase):
    def test_frozen_paths_put_the_worktree_first(self) -> None:
        saved = list(sys.path)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                job_module.frozen_paths(Path(tmp))
                self.assertEqual(sys.path[:3], [str(Path(tmp) / "src"), str(Path(tmp) / "ops" / "vsmt"), str(PROJECT_ROOT / "src")])
                self.assertEqual(sys.path[-1], str(PROJECT_ROOT / "ops" / "vsmt"))
                self.assertEqual(sys.path.count(str(PROJECT_ROOT / "src")), 1)
        finally:
            sys.path[:] = saved

    def test_a_job_refuses_more_than_one_thread(self) -> None:
        saved = list(sys.path)
        try:
            with tempfile.TemporaryDirectory() as tmp,                     mock.patch.dict(os.environ, {**replay.JOB_THREAD_ENV, "MKL_NUM_THREADS": "4"}):
                with self.assertRaisesRegex(replay.common.EntryRefusal, "one thread per process"):
                    job_module.run_job({"frozen_root": tmp})
        finally:
            sys.path[:] = saved

    def test_foreign_frozen_modules_are_named(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ops" / "vsmt").mkdir(parents=True)
            for stem in ("p2probe_inside_op", "p2probe_outside_op"):
                (root / "ops" / "vsmt" / f"{stem}.py").write_text("", encoding="utf-8")
            probes = {"p2probe_inside_op": root / "ops" / "vsmt" / "p2probe_inside_op.py",
                      "p2probe_outside_op": PROJECT_ROOT / "ops" / "vsmt" / "p2probe_outside_op.py",
                      "vsmt.p2probe": PROJECT_ROOT / "src" / "vsmt" / "p2probe.py"}
            for name, file in probes.items():
                module = types.ModuleType(name)
                module.__file__ = str(file)
                sys.modules[name] = module
            try:
                foreign = job_module.foreign_frozen_modules(root)
            finally:
                for name in probes:
                    sys.modules.pop(name, None)
        names = {item.split(":", 1)[0] for item in foreign}
        self.assertIn("p2probe_outside_op", names)
        self.assertIn("vsmt.p2probe", names)
        self.assertNotIn("p2probe_inside_op", names)

    def test_e2_compare(self) -> None:
        audit = SimpleNamespace(comparable_metrics=lambda p: {k: v for k, v in p.items() if k != "wall_seconds"})
        ours = {"final_memory_digest": "abc", "report": {"node_prf1": 1, "x": 2}, "wall_seconds": 3}
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "node_audit.json"
            reference.write_text(json.dumps({**ours, "wall_seconds": 99}), encoding="utf-8")
            same = job_module.e2_compare(audit, ours, reference)
            reference.write_text(json.dumps({**ours, "report": {"node_prf1": 0, "x": 2}}), encoding="utf-8")
            differs = job_module.e2_compare(audit, ours, reference)
        self.assertTrue(same["identical"])
        self.assertEqual((differs["identical"], differs["differing_fields"], differs["differing_report_fields"]),
                         (False, ["report"], ["node_prf1"]))


STAND_IN_JOB = textwrap.dedent('''
    import hashlib, json, os, sys
    from pathlib import Path
    spec = json.loads(Path(sys.argv[sys.argv.index("--spec") + 1]).read_text(encoding="utf-8"))
    out = Path(spec["out"])
    with open(Path(spec["start_log"]), "a", encoding="utf-8") as log:
        log.write(spec["job_id"] + "\\n")
    if spec["fake"] == "die":
        sys.exit(5)
    threads = {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                       "NUMEXPR_NUM_THREADS")}
    (out / "p2_job.json").write_text(json.dumps({"e2": spec.get("e2"), "threads": threads}), encoding="utf-8")
    digest = hashlib.sha256((out / "p2_job.json").read_bytes()).hexdigest()
    status = "succeeded" if spec["fake"] == "ok" else "failed"
    (out / "receipt.json").write_text(json.dumps({"status": status, "code_commit": "c", "outputs": {"p2_job.json": digest},
                                                  "wall_seconds": 0.0}), encoding="utf-8")
    sys.exit(0 if status == "succeeded" else 1)
''')


class EntryPoint(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = replay.load_protocol()
        self.args = SimpleNamespace(data_root="/data", t2_dest="/t2", out="/p2out", frozen_root="/frozen")

    def test_protocol_carries_the_registered_constants(self) -> None:
        changed = copy.deepcopy(self.protocol)
        changed["seeds"] = [7, 19]
        with self.assertRaises(replay.common.EntryRefusal):
            replay.check_protocol(changed)
        changed = copy.deepcopy(self.protocol)
        changed["readings"][0]["open_loop"] = False
        with self.assertRaises(replay.common.EntryRefusal):
            replay.check_protocol(changed)

    def test_job_list(self) -> None:
        jobs = replay.build_jobs(self.protocol, self.args, "c0ffee")
        count = {}
        for job in jobs:
            count[(job["reading"], job["variant"])] = count.get((job["reading"], job["variant"]), 0) + 1
        self.assertEqual(count[("validation/instance", "frozen")], 215)
        self.assertEqual(count[("validation/instance", "OG")], 215)
        self.assertEqual(count[("validation/sam2", "O")], 43)
        self.assertEqual(count[("p2_dev/instance", "frozen")], 60)
        self.assertEqual(len(jobs), 5 * 215 + 3 * 43 + 60)
        frozen = [j for j in jobs if j["stage"] == "frozen"]
        self.assertEqual({(j["reading"], j["variant"], j["open_loop"], j["e2_required"]) for j in frozen},
                         {("validation/instance", "frozen", True, True)})
        self.assertFalse(any(j["open_loop"] for j in jobs if j["stage"] == "oracle"))
        one = next(j for j in frozen if j["seed"] == 19 and j["episode_id"] == "procthor10k-0.1.2-train-00269")
        self.assertEqual(Path(one["e2_reference"]).parts[-5:],
                         ("audit", "VSMT-lean-c08-s19", "procthor10k-0.1.2-train-00269", "VSMT-lean", "node_audit.json"))
        sam2 = next(j for j in jobs if j["reading"] == "validation/sam2" and j["variant"] == "frozen")
        self.assertIn("VSMT-lean-c02-s7", sam2["e2_reference"])
        self.assertEqual(json.loads(sam2["audit_argv"][sam2["audit_argv"].index("--configs") + 1])[0]["config"], {"tau_r": 0.25})
        dev = next(j for j in jobs if j["reading"] == "p2_dev/instance")
        self.assertIsNone(dev["e2_reference"])
        self.assertEqual(dev["audit_argv"][dev["audit_argv"].index("--manifest-split") + 1], "train")
        self.assertEqual(Path(one["heads"]).name, "weights_grouped.json")
        first = replay.ordered(jobs)[0]
        self.assertEqual((first["episode_id"], first["seed"], first["variant"]), ("procthor10k-0.1.2-train-00269", 7, "frozen"))
        self.assertEqual(len(replay.select(jobs, ["validation/sam2"])), 129)
        with self.assertRaises(replay.common.EntryRefusal):
            replay.select(jobs, ["test/instance"])

    def test_worker_count(self) -> None:
        info = {"vcpu": 32, "memory_bytes": 64 * replay.common.GIB}
        self.assertEqual(replay.worker_count(info, per_worker_gib=2.5, protocol=self.protocol, jobs=1000)["workers"], 22)
        self.assertEqual(replay.worker_count(info, per_worker_gib=3.0, protocol=self.protocol, jobs=1000)["workers"], 18)
        self.assertEqual(replay.worker_count({"vcpu": 32, "memory_bytes": None}, per_worker_gib=2.5, protocol=self.protocol,
                                             jobs=1000)["workers"], 30)
        self.assertEqual(replay.worker_count(info, per_worker_gib=2.5, protocol=self.protocol, jobs=2)["workers"], 2)

    def _jobs(self, root: Path, fakes: dict[str, str]) -> list[dict]:
        frames = {"ep-a": 10, "ep-b": 300, "ep-c": 50, "ep-d": 5}
        return [{"job_id": f"validation/instance/{e}/s7/frozen", "reading": "validation/instance", "episode_id": e, "seed": 7,
                 "variant": "frozen", "frames": frames[e], "out": str(root / "jobs" / e), "our_commit": "c", "fake": fake,
                 "start_log": str(root / "starts.txt"), "e2": {"identical": e != "ep-c", "differing_fields": []}}
                for e, fake in fakes.items()]

    def test_pool_order_resume_and_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "stand_in_job.py"
            script.write_text(STAND_IN_JOB, encoding="utf-8")
            with mock.patch.object(replay, "JOB_SCRIPT", script):
                jobs = self._jobs(root, {"ep-a": "ok", "ep-b": "ok", "ep-c": "fail", "ep-d": "die"})
                first = replay.run_pool(jobs, workers=1, retry_failed=False, min_free_gib=0.0, out=root)
                self.assertEqual((root / "starts.txt").read_text(encoding="utf-8").split(),
                                 [j["job_id"] for j in sorted(jobs, key=lambda j: -j["frames"])])  # largest first
                states = {j["episode_id"]: replay.job_state(Path(j["out"])) for j in jobs}
                self.assertEqual(states, {"ep-a": "done", "ep-b": "done", "ep-c": "failed", "ep-d": "failed"})
                died = json.loads((Path(jobs[3]["out"]) / "receipt.json").read_text(encoding="utf-8"))
                self.assertEqual(died["returncode"], 5)  # a process that dies gets a failure receipt
                self.assertEqual(first["planned"], 4)
                written = json.loads((Path(jobs[1]["out"]) / "p2_job.json").read_text(encoding="utf-8"))
                self.assertEqual(written["threads"], replay.JOB_THREAD_ENV)  # one thread per job, as in S3-03
                # second pass: done kept, failed blocked; an interrupted directory is set aside and run
                (Path(jobs[0]["out"]) / "receipt.json").unlink()
                second = replay.run_pool(jobs, workers=2, retry_failed=False, min_free_gib=0.0, out=root)
                self.assertEqual(sorted(second["kept"]), [jobs[1]["job_id"]])
                self.assertEqual(sorted(b["job_id"] for b in second["blocked"]), sorted([jobs[2]["job_id"], jobs[3]["job_id"]]))
                self.assertTrue(any(path.endswith("ep-a.interrupted-1") for path in second["set_aside"]))
                self.assertEqual(replay.job_state(Path(jobs[0]["out"])), "done")
                # a tampered output makes a succeeded job corrupt (blocked); --retry-failed sets failures aside
                (Path(jobs[1]["out"]) / "p2_job.json").write_text("{}", encoding="utf-8")
                self.assertEqual(replay.job_state(Path(jobs[1]["out"])), "corrupt")
                for j in jobs:
                    j["fake"] = "ok"
                third = replay.run_pool(jobs, workers=2, retry_failed=True, min_free_gib=0.0, out=root)
                self.assertEqual(third["planned"], 3)
                self.assertTrue((root / "jobs" / "ep-c.failed-1" / "receipt.json").is_file())  # kept, not deleted
                self.assertTrue(all(replay.job_state(Path(j["out"])) == "done" for j in jobs))
                summary = replay.e2_summary(jobs, "c")
                self.assertFalse(summary["passed"])
                self.assertEqual([m["job_id"] for m in summary["mismatched"]], [jobs[2]["job_id"]])
                # the disk guard stops new starts
                fresh = self._jobs(root / "more", {"ep-a": "ok"})
                low = replay.run_pool(fresh, workers=1, retry_failed=False, min_free_gib=1e12, out=root)
                self.assertTrue(low["stopped_for_disk"])
                self.assertEqual(low["results"][0]["status"], "not_started_low_disk")


def fake_job(episode: str, seed: int, variant: str, f1: float, *, open_loop: bool = False) -> dict:
    report = {"node_prf1": {"node_f1": f1, "matched": 1, "predicted": 1, "truth": 1}, "node_prf1_iou": {"node_f1": f1},
              "identity_continuity": {"identity_continuity": 0.5, "kept": 1, "events": 2, "no_prior_carrier": 0},
              "missing_residual_rate": {"missing_residual_rate": 0.1}, "false_retract_rate": {"false_retract_rate": None},
              "retrieval_success": {"retrieval_success": 1.0}}
    conflation = {name: 0 for name in ("records", "entity_frames", "minority_evidence", "in_scope_evidence",
                                       "same_frame_double_folds", "part_whole_double_folds")}
    conflation.update({"records_by_subtype": {}, "events_by_subtype": {}, "minority_evidence_share": 0.0, "records": 2})
    fragmentation = {name: 0 for name in ("instances_labelled", "instances_in_memory", "fragmented_instances", "extra_lineages",
                                          "f3_instance_held_without_majority", "revivals_of_split_closed_records")}
    fragmentation.update({"extra_lineages_by_subtype": {}, "births_by_subtype": {}})
    analysis = {"idf1": {"idf1": f1}, "b_cubed": {"precision": 1.0, "recall": 0.5},
                "history_continuity": {"events": 2, "kept10": 1, "kept_end": 2, "hc10": 0.5, "hc_end": 1.0},
                "conflation": conflation, "fragmentation": fragmentation, "continuity": {"categories": {"kept": 1}}}
    ol = {"first_paper": {"report": report}, "analysis": analysis, "oracle": {"splits": 1}} if open_loop else None
    return {"set": "validation", "front_end": "instance", "episode_id": episode, "seed": seed, "variant": variant,
            "config_index": 8, "first_paper": {"report": report}, "analysis": analysis, "oracle": {"splits": 0},
            "open_loop": ol, "e2": {"identical": True} if variant == "frozen" else None}


class Merge(unittest.TestCase):
    def test_rows_in_the_registered_order(self) -> None:
        jobs = [fake_job("ep-b", 7, "O", 0.9), fake_job("ep-a", 19, "frozen", 0.8, open_loop=True),
                fake_job("ep-a", 7, "OG", 0.7), fake_job("ep-a", 7, "frozen", 0.6, open_loop=True)]
        rows = merge.merge_rows(jobs)
        self.assertEqual([(r["episode_id"], r["seed"], r["variant"]) for r in rows],
                         [("ep-a", 7, "frozen"), ("ep-a", 7, "OG"), ("ep-a", 7, "OL"), ("ep-a", 19, "frozen"),
                          ("ep-a", 19, "OL"), ("ep-b", 7, "O")])
        self.assertEqual((rows[0]["e2_identical"], rows[2]["e2_identical"], rows[2]["oracle"]), (True, None, {"splits": 1}))
        with self.assertRaises(merge.P2MergeError):
            merge.merge_rows([*jobs, fake_job("ep-b", 7, "O", 0.1)])
        with self.assertRaises(merge.P2MergeError):
            merge.rows_of_job(fake_job("ep-c", 7, "O", 0.5, open_loop=True))
        summary = merge.summarise(rows)["validation"]["instance"]
        self.assertAlmostEqual(summary["frozen"]["mean_node_f1"], 0.7)
        self.assertEqual((summary["frozen"]["rows"], summary["frozen"]["sum_conflated_records"]), (2, 4))
        self.assertEqual(list(summary), ["frozen", "O", "OG", "OL"])


if __name__ == "__main__":
    unittest.main()
