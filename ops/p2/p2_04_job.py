#!/usr/bin/env python3
"""P2-04-0: one replay job (P2-dev episode, front end, variant) in its own process, on the frozen ``dea8c20`` code.

Started by ``p2_04.py run`` as ``python -X utf8 ops/p2/p2_04_job.py --spec <job dir>/job_spec.json``.  The method is in
``src/identity_revision/p2_04_{truth,edges,inventory,compose,observer}.py``; the job reads files and wires them.

Order of work:
1. sys.path as in ``p2_02_job`` (the frozen worktree first, clean at the registered commit); one BLAS thread; every
   read path passes the D-225-P boundary.
2. Truth inputs.  The object table ``provenance/object_table.json`` of the episode (ruling Q11: the one provenance file
   the truth builder opens itself; its SHA-256 goes into the row), the executed interventions and the window through
   the frozen node audit's own reader (``cache_runner_read_interventions``, which every P2-02 job already runs), and
   the geometry table of ``--geometry-root`` for the reload boxes and for the episode's objects (the object table is
   pickupable objects only; parents, destinations and ``part_of`` bases are tested against the geometry table's keys
   and the object table's IDs, LOG-334).  The ``on`` rows are built before the replay.
3. The frozen node audit's ``main()`` runs with the S3-03 audit arguments (metrics only), with the teacher class
   swapped for ``p2_02_observer.observed_teacher_class`` around ``p2_04_observer.CompositionObserver``.
   - ``frozen``: nothing else changes.
   - ``fold``: the observer merges the piece components at every deduplication tick.
   - ``compose``: ``p2_04_compose.install_dedup_filter`` wraps the frozen deduplication's candidate pairs.  The filter
     needs the labels of the frame being committed, which the frozen teacher writes after the step: ``AheadLabels``
     reads that frame's cache frame, masks and private frame with the frozen readers and labels its fragments with the
     frozen dominance rule.  The compose oracle therefore reads frame t's private truth before the step, as the node
     audit's own oracle diagnostic does.
4. After the replay:
   - the truth tables are built twice more from the files (check 1: identical digests), and the ``on`` rows must equal
     the rows the replay used;
   - destination consistency (check 1), type counts and rug-like types of the object table;
   - the object-view metrics: frozen and fold from the audit's report and the live ledger, compose from the
     object-view frames (``observer.object_report``) and the composite-summed ledger table;
   - mechanism checks, each of which fails the job (outputs are kept): the ledger equals the final memory; the labels
     given ahead equal the teacher's; the object-view scorer equals the frozen teacher on frames without a composite;
     with ``base_job`` (frozen only), the final memory digest equals the released P2-02 job's.
5. Outputs, under the job directory:
   - ``audit/<episode>/VSMT-lean/node_audit.json`` (the frozen audit of this run);
   - ``p2_04.json`` (the row ``p2_04_report`` reads, with the truth, inventory, edge and oracle counts);
   - ``truth.json.gz`` (the ``on`` and ``part_of`` rows);
   - ``history.json.gz`` (the run's history log, as P2-02 keeps it);
   - ``receipt.json`` (status, timings, peak memory, output digests; a failure keeps its traceback).

Example spec (abridged)::

  {"job_id": "p2_dev/sam2/procthor10k-0.1.2-train-00112/s7/compose", "p4_variant": "compose", "front_end": "sam2",
   "episode_id": "procthor10k-0.1.2-train-00112", "seed": 7, "frames": 1184,
   "frozen_root": "/root/p2-frozen-dea8c20", "frozen_commit": "dea8c20f...",
   "audit_argv": ["--cache-root", "...", "--episode-root", ".../train/procthor10k-0.1.2-train-00112", ...],
   "object_table": "provenance/object_table.json", "min_pixels": 196, "whole_min_share": 0.9,
   "derived": {"vertical_axis": 1, "on": {...}, "part_of": {...}}, "destination_pad_m": 0.25, "base_job": null}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job  # noqa: E402  (imports nothing from vsmt at module level)

SCHEMA_VERSION = "p2-04-job-v2"
READER = "p2_04_job"
ROW_FILE = "p2_04.json"
TRUTH_FILE = "truth.json.gz"
HISTORY_FILE = p2_02_job.HISTORY_FILE
RECEIPT_FILE = p2_02_job.RECEIPT_FILE
AUDIT_FILE = p2_02_job.AUDIT_FILE
_MISSING = object()


def audit_flag(argv: Sequence[str], flag: str) -> str:
    return str(argv[list(argv).index(flag) + 1])


# --------------------------------------------------------------------------
# step 1
# --------------------------------------------------------------------------

def prepare_frozen(spec: Mapping[str, Any]) -> Any:
    """Step 1; returns ``p2_common`` imported behind the frozen worktree."""

    frozen_root = Path(spec["frozen_root"]).resolve()
    p2_02_job.frozen_paths(frozen_root)
    import p2_common as common  # noqa: E402

    threads = {name: os.environ.get(name) for name in p2_02_job.THREAD_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise common.EntryRefusal(f"the job must run one thread per process, as the S3-03 audits did: {threads}")
    head = common.code_state(frozen_root)
    if head["commit"] != spec["frozen_commit"] or head["dirty"]:
        raise common.EntryRefusal(f"the frozen worktree is at {head['commit']} (dirty {head['dirty']}), "
                                  f"not clean at {spec['frozen_commit']}")
    common.refuse_paths([*spec["read_paths"], spec.get("base_job")], reader=READER)
    return common


# --------------------------------------------------------------------------
# step 2 and the tables of step 4
# --------------------------------------------------------------------------

def object_table_path(spec: Mapping[str, Any]) -> Path:
    return Path(audit_flag(spec["audit_argv"], "--episode-root")) / str(spec["object_table"])


def frozen_interventions(episode_root: Path) -> tuple[list[dict[str, Any]], list[int] | None]:
    """The executed interventions and the window, through the frozen node audit's own reader."""

    import lean_s2_04_evaluate_episode as s2_04

    return s2_04.diag.cache_runner_read_interventions(episode_root / "provenance")


def geometry_rows(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The object rows of the episode's geometry table, validated as the node audit validates it."""

    from vsmt import lean_object_geometry as og

    path = Path(audit_flag(spec["audit_argv"], "--geometry-root")) / str(spec["episode_id"]) / og.TABLE_FILE_NAME
    return list(og.validate_geometry_table(json.loads(path.read_text(encoding="utf-8")))["objects"])


def build_tables(common: Any, spec: Mapping[str, Any], private_keys: Iterable[str]) -> dict[str, Any]:
    """One build of the truth tables from the files: the object table and the intervention log are read again on
    every call.  ``private_keys``: the keys the episode's private records name (the ``___k`` truth); empty before the
    replay, when only the ``on`` rows are needed."""

    from identity_revision import p2_04_truth as truth

    table_path = object_table_path(spec)
    common.refuse_paths([table_path], reader=READER)
    if not table_path.is_file():
        raise common.EntryRefusal(f"no object table at {table_path}: P2-04 truth needs it (ruling Q11)")
    object_table = common.load_json(table_path)
    executed, window = frozen_interventions(table_path.parent.parent)
    objects = truth.episode_objects(object_table, (str(row["object_id"]) for row in geometry_rows(spec)))
    on = truth.on_truth(object_table, executed, window, existing=objects)
    ids = [str(row["object_id"]) for row in object_table["objects"]]
    part = truth.part_truth({*ids, *(str(key) for key in private_keys)}, objects)
    return {"on": on, "part_of": part, "ids": ids, "objects": len(objects), "executed": executed, "window": window,
            "object_table_sha256": common.file_sha256(table_path),
            "digest": truth.table_digest(on["rows"], part["rows"])}


# --------------------------------------------------------------------------
# step 3: the labels of the frame being committed (compose)
# --------------------------------------------------------------------------

class AheadLabels:
    """``ahead`` of ``p2_04_compose.filter_pairs``: the label of an evidence key of the frame being committed.

    ``load(index)`` returns that frame's ``{evidence key: label}``; ``current()`` is the index of the frame the runner
    is committing (the frames the observer has seen so far).  One frame is held at a time.  Every label given is kept
    and compared with the teacher's own after the run (``verify``).
    """

    def __init__(self, load: Callable[[int], Mapping[str, str | None]], current: Callable[[], int]) -> None:
        self.load = load
        self.current = current
        self.index: int | None = None
        self.labels: Mapping[str, str | None] = {}
        self.given: dict[str, str | None] = {}
        self.frames_loaded = 0

    def __call__(self, key: str) -> str | None:
        index = int(self.current())
        if index != self.index:
            self.labels = self.load(index)
            self.index = index
            self.frames_loaded += 1
        if key not in self.labels:
            raise RuntimeError(f"evidence {key} is neither labelled by the teacher nor of the frame being committed ({index})")
        self.given[key] = self.labels[key]
        return self.labels[key]

    def verify(self, evidence: Mapping[str, str | None]) -> dict[str, Any]:
        differing = sorted(key for key, label in self.given.items() if evidence.get(key, _MISSING) != label)
        return {"frames_loaded": self.frames_loaded, "given": len(self.given), "differing": len(differing),
                "first_differing": differing[:5]}


def frame_label_loader(spec: Mapping[str, Any], fragment_instances: Callable[..., Mapping[str, Mapping[str, Any]]]
                       ) -> Callable[[int], dict[str, str | None]]:
    """``AheadLabels.load`` on the frozen readers.  ``fragment_instances``: the frozen function itself, taken before
    the observer's capture wraps it.  The frame files are the ones whose seals the node audit verifies at its start."""

    import lean_s2_04_evaluate_episode as s2_04

    from identity_revision import p2_02_errors as errors
    from vsmt import lean_evaluation as ev

    runner = s2_04.diag.cache_runner
    cache_dir = Path(audit_flag(spec["audit_argv"], "--cache-root")) / str(spec["episode_id"])
    episode_root = Path(audit_flag(spec["audit_argv"], "--episode-root"))
    paths = sorted(cache_dir.glob(f"*{runner.FRAME_FILE_SUFFIX}"))

    def load(index: int) -> dict[str, str | None]:
        frame = runner.load_cache_frame(paths[index])
        masks = runner.read_masks_file(cache_dir / f"{index:04d}{runner.MASK_FILE_SUFFIX}")
        record, image = s2_04.load_private_frame(episode_root, index)
        instances = fragment_instances(frame, masks, image, ev.object_of_label(record))
        digest = str(frame["frame_digest"])
        return {errors.evidence_key(digest, str(fragment_id)): errors.fragment_label(row["overlap"])["key"]
                for fragment_id, row in instances.items()}

    return load


def replay_episode(spec: Mapping[str, Any], on_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Step 3; returns the observer, the teacher, the audit payload, the ahead labels (compose) and the run time."""

    import p2_common as common

    from identity_revision import p2_02_observer as obs
    from identity_revision import p2_04_compose as compose
    from identity_revision import p2_04_observer as p4
    from vsmt import lean_assignment as la
    from vsmt import lean_evaluation as ev
    from vsmt import lean_memory as lm
    from vsmt import lean_s3_03

    frozen_root = Path(spec["frozen_root"]).resolve()
    if la.SELECTED_DESCRIPTOR != spec["descriptor"]:
        raise common.EntryRefusal(f"descriptor {spec['descriptor']} is not the frozen {la.SELECTED_DESCRIPTOR}")
    uses = lean_s3_03.training_settings(spec["arm"], 1)["uses"]
    if (uses == "grouped") != (Path(spec["heads"]).name == "weights_grouped.json"):
        raise common.EntryRefusal(f"heads file {Path(spec['heads']).name} does not match the frozen rule ({uses})")
    audit_module = p2_02_job.load_node_audit(frozen_root)
    frozen_fragment_instances = ev.fragment_instances
    slot = obs.install_instance_capture(ev)
    observers: list[Any] = []
    teachers: list[Any] = []

    def attach(teacher: Any) -> Any:
        observer = p4.CompositionObserver(
            variant=spec["p4_variant"], dedup_period=int(spec["dedup_period"]), on_rows=on_rows,
            min_pixels=int(spec["min_pixels"]), derived_rule=spec["derived"],
            whole_min_share=float(spec["whole_min_share"])).bind(teacher)
        observers.append(observer)
        teachers.append(teacher)
        return observer

    ev.EpisodeTeacher = obs.observed_teacher_class(ev.EpisodeTeacher, attach, instances=slot)
    ahead = None
    restore: Callable[[], None] = lambda: None  # noqa: E731
    if spec["p4_variant"] == "compose":
        ahead = AheadLabels(frame_label_loader(spec, frozen_fragment_instances), current=lambda: observers[0].frames)
        restore = compose.install_dedup_filter(
            lm, lambda entities, pairs: observers[0].dedup_filter(entities, pairs, ahead=ahead))
    started = time.time()
    saved_argv = sys.argv
    sys.argv = [str(frozen_root / spec["node_audit"]), "run", *spec["audit_argv"]]
    try:
        code = int(audit_module.main())
    finally:
        sys.argv = saved_argv
        restore()
    if code != 0:
        raise RuntimeError(f"the frozen node audit exited with {code}")
    if len(observers) != 1:
        raise RuntimeError(f"expected one observed teacher, found {len(observers)}")
    foreign = p2_02_job.foreign_frozen_modules(frozen_root)
    if foreign:
        raise RuntimeError(f"frozen modules loaded from outside the worktree: {foreign[:5]}")
    audit_path = Path(spec["out"]) / "audit" / spec["episode_id"] / spec["arm"] / AUDIT_FILE
    return {"observer": observers[0], "teacher": teachers[0], "ahead": ahead, "audit_file": audit_path,
            "payload": json.loads(audit_path.read_text(encoding="utf-8")), "run_seconds": time.time() - started}


# --------------------------------------------------------------------------
# step 4
# --------------------------------------------------------------------------

def object_view(variant: str, observer: Any, teacher: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
    """The object-view metrics of the run and, for compose, the node view beside them (records kept apart)."""

    from identity_revision import p2_02_errors as errors

    idf1 = observer.object_idf1()
    report = payload["report"]
    out = {"idf1": idf1["idf1"], "idf1_counts": idf1, "node_f1": report["node_prf1"]["node_f1"],
           "node_prf1": report["node_prf1"], "node_prf1_iou": report["node_prf1_iou"],
           "source": "the frozen node audit's report and the live ledger", "node_view": None}
    if variant == "compose":
        view = observer.object_report(teacher)["report"]
        plain = errors.idf1(observer.ledger.contingency(), observer.totals)
        out.update({"node_f1": view["node_prf1"]["node_f1"], "node_prf1": view["node_prf1"],
                    "node_prf1_iou": view["node_prf1_iou"],
                    "source": "the frozen episode report over the object-view frames; the ledger table summed per composite",
                    "node_view": {"idf1": plain["idf1"], "node_f1": report["node_prf1"]["node_f1"],
                                  "node_prf1": report["node_prf1"]}})
    return out


def mechanism_checks(spec: Mapping[str, Any], common: Any, run: Mapping[str, Any], *, truth_rows_stable: bool
                     ) -> dict[str, Any]:
    observer, teacher, payload = run["observer"], run["teacher"], run["payload"]
    if payload["final_memory_digest"] != str(observer.final_memory["memory_digest"]):
        raise RuntimeError("the audit's final memory is not the observer's")
    observer.ledger.check_against(observer.final_memory)  # raises when the ledger and the memory differ
    checks: dict[str, Any] = {"ledger_matches_memory": True, "truth_rows_stable": bool(truth_rows_stable),
                              "ahead_labels": None, "object_scorer": None, "base_digest": None}
    if run["ahead"] is not None:
        checks["ahead_labels"] = run["ahead"].verify(teacher.evidence)
        checks["object_scorer"] = observer.object_scorer_check(teacher)
    if spec.get("base_job"):
        base = common.load_json(spec["base_job"])["first_paper"]["final_memory_digest"]
        checks["base_digest"] = {"reference": str(spec["base_job"]), "identical": base == payload["final_memory_digest"]}
    checks["passed"] = bool(checks["truth_rows_stable"]
                            and (checks["ahead_labels"] is None or checks["ahead_labels"]["differing"] == 0)
                            and (checks["object_scorer"] is None or checks["object_scorer"]["differing"] == 0)
                            and (checks["base_digest"] is None or checks["base_digest"]["identical"]))
    return checks


def job_row(spec: Mapping[str, Any], common: Any, run: Mapping[str, Any], first: Mapping[str, Any]) -> dict[str, Any]:
    """Step 4: the tables rebuilt twice, check 1's quantities, the object view and the mechanism checks."""

    from identity_revision import p2_04_observer as p4
    from identity_revision import p2_04_truth as truth

    observer, teacher, payload = run["observer"], run["teacher"], run["payload"]
    summary = observer.summary()
    once = build_tables(common, spec, observer.private_keys)
    twice = build_tables(common, spec, observer.private_keys)
    destination = truth.destination_consistency(
        once["executed"], boxes=truth.world_boxes(geometry_rows(spec)), positions=observer.first_position_after_window,
        pad_m=float(spec["destination_pad_m"]))
    types = truth.type_counts(once["ids"])
    checks = mechanism_checks(spec, common, run, truth_rows_stable=once["on"]["rows"] == first["on"]["rows"])
    row = {
        "schema_version": SCHEMA_VERSION, "observer_schema": p4.SCHEMA_VERSION, "job_id": spec["job_id"],
        "set": spec["set"], "front_end": spec["front_end"], "episode_id": spec["episode_id"], "seed": int(spec["seed"]),
        "variant": spec["p4_variant"], "config": spec["config"], "config_index": spec["config_index"],
        "frames": int(payload["frames"]),
        "truth": {"object_table_sha256": once["object_table_sha256"], "digest": once["digest"],
                  "rebuilt_identical": once["digest"] == twice["digest"] and once["on"]["rows"] == twice["on"]["rows"]
                  and once["part_of"]["rows"] == twice["part_of"]["rows"],
                  "window": once["window"], "episode_objects": once["objects"], "on": once["on"]["counts"], "part_of": once["part_of"]["counts"],
                  "destination": destination, "clock": summary["truth"], "types": types,
                  "rug_like_types": truth.rug_like_types(types, spec["rug_like_names"])},
        "inventory": summary["inventory"], "edges": summary["edges"],
        "object_view": object_view(spec["p4_variant"], observer, teacher, payload),
        "fold": summary["fold"], "compose": summary["compose"], "mechanism": checks,
        "first_paper": p2_02_job.first_paper(dict(payload)),
    }
    return {"row": row, "tables": once}


def run_job(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Steps 1 to 5; returns the receipt body (without status bookkeeping)."""

    common = prepare_frozen(spec)
    out = Path(spec["out"])
    first = build_tables(common, spec, ())
    run = replay_episode(spec, first["on"]["rows"])
    mark = time.time()
    result = job_row(spec, common, run, first)
    row, tables = result["row"], result["tables"]
    observer = run["observer"]
    common.write_json(out / ROW_FILE, row)
    common.write_json_gz(out / TRUTH_FILE, {"episode_id": spec["episode_id"], "digest": tables["digest"],
                                            "on": tables["on"]["rows"], "part_of": tables["part_of"]["rows"]})
    common.write_json_gz(out / HISTORY_FILE, observer.run_inputs(list(observer.final_memory["transaction_log"])))
    audit_name = Path(run["audit_file"]).relative_to(out).as_posix()
    return {"frames": row["frames"], "run_seconds": round(float(run["run_seconds"]), 1),
            "analysis_seconds": round(time.time() - mark, 1), "checks_passed": row["mechanism"]["passed"],
            "mechanism": row["mechanism"], "truth_digest": tables["digest"],
            "outputs": {name: common.file_sha256(out / name) for name in (audit_name, ROW_FILE, TRUTH_FILE, HISTORY_FILE)}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spec", required=True)
    args = parser.parse_args(argv)
    spec_path = Path(args.spec)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    receipt = {"schema_version": SCHEMA_VERSION, "job_id": spec["job_id"], "spec_file": spec_path.name,
               "code_commit": spec["our_commit"], "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    started = time.time()
    try:
        receipt.update(run_job(spec))
        if receipt["checks_passed"]:
            receipt["status"] = "succeeded"
        else:  # the outputs stay for inspection, the job counts as failed
            receipt.update({"status": "failed", "error": f"a mechanism check failed: {receipt['mechanism']}"})
    except BaseException as exc:  # noqa: BLE001  (every failure is kept in the receipt)
        receipt.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "detail": traceback.format_exc()})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": p2_02_job.peak_rss_mib(),
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    p2_02_job.write_receipt(Path(spec["out"]) / RECEIPT_FILE, receipt)
    print(f"[p2-04 job] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt['error']}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
