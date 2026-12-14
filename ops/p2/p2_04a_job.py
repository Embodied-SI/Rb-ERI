#!/usr/bin/env python3
"""P2-04 Stage A, the ``on`` and ``part_of`` edges: one replay job (front end, episode, seed) with one edge layer per arm, in its own
process, on the frozen ``dea8c20`` code.

Planned: reviewed by the user before any run (D-059).  Started by ``p2_04a.py`` as
``python -X utf8 ops/p2/p2_04a_job.py --spec <job dir>/job_spec.json``.  The method is in
``src/identity_revision/p2_04a_*.py``; the job reads files and wires them.

The node memory and the public pair evidence do not depend on the edge arm, so one replay carries every arm of the
spec (``p2_04a_observer.LayeredObserver`` with one ``EdgeLayer`` per arm; the first layer feeds the evidence).

Order of work:
1. As ``p2_04_job`` step 1 (the frozen worktree first, clean at the registered commit, one BLAS thread, every read
   path inside the D-225-P boundary), then the base memory: only ``frozen`` is wired.  The heads payload (learned
   arms) and the persistence file (``persist``) must carry the sha256 the spec names; the payload's seed is the
   job's and the persistence fit is of the training split.
2. The ``on`` truth rows are built from the object table and the intervention log (``p2_04_job.build_tables``, ruling
   Q11) before the replay.
3. The frozen node audit's ``main()`` runs with the S3-03 audit arguments (metrics only).  The teacher class is
   observed(masks(frozen)); the observer is ``LayeredObserver`` around ``p2_04_observer.CompositionObserver`` (variant
   ``frozen``: the node memory is read and never written, and ``O-E`` and ``derived`` are scored on this replay).
4. After the replay, each of which fails the job when it does not hold (the outputs are kept):
   - the audit's final memory is the observer's and the ledger equals it;
   - integrity (Section 7 item 10): with ``base_job``, the final node-memory digest equals the base job's;
   - the truth rows rebuilt from the files equal the rows the replay used;
   - per arm: the seal chain verifies (rows sealed before labels), no invariant violation, and an arm that executes
     nothing (``observe``) leaves the edge store empty.
5. Outputs, under the job directory:
   - ``audit/<episode>/VSMT-lean/node_audit.json`` (the frozen audit of this run);
   - ``p2_04a.json``: the job row ``p2_04a_report.arm_rows`` reads (one block per arm, the base observer's ``O-E`` and
     ``derived`` counts, the node columns of the base memory, the mechanism checks).  An arm's block is of the ``on``
     edge; when the spec's types hold ``part_of`` rows, the block carries a ``part_of`` block of the same form with the
     per-pair counts (``pairs``), and the row carries the base observer's ``part_of`` counts (``base_edges_by_type``)
     and the house's assets (``assets``: every non-empty ``asset_id`` of the geometry table, and the instance -> asset
     map, private) for the seen and unseen asset strata;
   - ``arms/<arm>/candidates.json.gz`` (the sealed ticks; with ``keep_rows`` false the rows are dropped and their
     count and digest stay), ``labels.json.gz`` (when the layer labels), ``decisions.json.gz``, ``edges.json.gz`` (the
     store, the held intervals, the closures, the truth changes, the export at the end);
   - ``receipt.json`` (status, timings, peak memory, output digests; a failure keeps its traceback).

Example spec (abridged)::

  {"job_id": "ceilings/instance/p2_dev/procthor10k-0.1.2-train-00112/s7", "step": "ceilings", "front_end": "instance",
   "split": "p2_dev", "episode_id": "procthor10k-0.1.2-train-00112", "seed": 7, "frames": 1184, "base": "frozen",
   "arms": ["rule", "T-E"], "label_rows": true, "count_persistence": [], "keep_rows": true,
   "types": ["on_link", "on_unlink"], "heads_payload": null, "persistence_file": null,
   "frozen_root": "/root/p2-frozen-dea8c20", "frozen_commit": "dea8c20f...", "audit_argv": [...],
   "object_table": "provenance/object_table.json", "min_pixels": 196, "whole_min_share": 0.9, "derived": {...},
   "base_job": "<p2-04 out>/jobs/p2_dev/instance/<episode>/s7/frozen/p2_04.json"}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job  # noqa: E402  (imports nothing from vsmt at module level)
import p2_04_job  # noqa: E402  (prepare_frozen, build_tables, object_view; nothing from vsmt at module level)

SCHEMA_VERSION = "p2-04a-job-v1"
READER = "p2_04a_job"
ROW_FILE = "p2_04a.json"
RECEIPT_FILE = p2_02_job.RECEIPT_FILE
AUDIT_FILE = p2_02_job.AUDIT_FILE
ARM_FILES = ("candidates.json.gz", "labels.json.gz", "decisions.json.gz", "edges.json.gz")
EDGE_FIELDS = ("store", "store_digest", "store_size", "held", "closures", "truth_changes", "export_at_end")
WIRED_BASES = ("frozen",)


def arm_dir(out: Path, arm: str) -> Path:
    return Path(out) / "arms" / arm


# --------------------------------------------------------------------------
# step 1: what the arms read beside the sealed rows
# --------------------------------------------------------------------------

def load_scorer(spec: Mapping[str, Any], common: Any) -> Any:
    """The learned arms' scorer; the file must carry the registered digest and the job's seed."""

    from identity_revision import p2_04a_heads as heads

    path = Path(spec["heads_payload"])
    if common.file_sha256(path) != spec["heads_payload_sha256"]:
        raise RuntimeError(f"heads payload {path} does not carry the registered sha256")
    payload = common.load_json(path)
    if int(payload["seed"]) != int(spec["seed"]):
        raise RuntimeError(f"heads payload {path} is of seed {payload['seed']}, the job needs seed {spec['seed']}")
    return heads.Scorer(payload)


def load_persistence(spec: Mapping[str, Any], common: Any) -> dict[str, float]:
    """The ``persist`` arm's four parameters, fitted on the training houses (``p2_04a_arms.fit_persistence``)."""

    from identity_revision import p2_04a_arms as arms

    path = Path(spec["persistence_file"])
    if common.file_sha256(path) != spec["persistence_sha256"]:
        raise RuntimeError(f"persistence file {path} does not carry the registered sha256")
    fit = common.load_json(path)
    if fit.get("split") != "train" or set(fit["parameters"]) != set(arms.PERSISTENCE_PARAMETERS):
        raise RuntimeError(f"persistence file {path} is not a fit of the training split")
    return {name: float(fit["parameters"][name]) for name in arms.PERSISTENCE_PARAMETERS}


def build_layers(spec: Mapping[str, Any], *, on_rows: Sequence[Mapping[str, Any]], masks_slot: dict[str, Any],
                 scorer: Any = None, persistence: Mapping[str, float] | None = None) -> list[Any]:
    """One ``EdgeLayer`` per arm of the spec, in its order; the first owns the pair evidence."""

    from identity_revision import p2_04a_arms as arms
    from identity_revision import p2_04a_observer as layer_module

    names = list(spec["arms"])
    if not names or len(set(names)) != len(names) or set(names) - set(arms.ARMS):
        raise RuntimeError(f"arms {names} are not distinct stored arms of {sorted(arms.ARMS)}")
    unknown = sorted(set(spec["count_persistence"]) - set(names))
    if unknown:
        raise RuntimeError(f"persistence counts asked of arms the job does not run: {unknown}")
    layers: list[Any] = []
    for arm in names:
        needs = arms.needs(arm)
        if needs["scorer"] and scorer is None:
            raise RuntimeError(f"arm {arm} needs a heads payload")
        if needs["persistence"] and persistence is None:
            raise RuntimeError(f"arm {arm} needs a persistence file")
        layers.append(layer_module.EdgeLayer(
            arm=arm, period=int(spec["dedup_period"]), rule=spec["derived"], on_rows=on_rows,
            min_pixels=int(spec["min_pixels"]), masks_slot=masks_slot, scorer=scorer if needs["scorer"] else None,
            persistence=persistence if needs["persistence"] else None, label_rows=bool(spec["label_rows"]),
            count_persistence=arm in spec["count_persistence"], types=tuple(spec["types"]),
            evidence=layers[0].evidence if layers else None))
    return layers


# --------------------------------------------------------------------------
# step 3
# --------------------------------------------------------------------------

def replay_episode(spec: Mapping[str, Any], on_rows: Sequence[Mapping[str, Any]], *, scorer: Any,
                   persistence: Mapping[str, float] | None) -> dict[str, Any]:
    """Step 3; returns the layered observer, the teacher, the audit payload and the run time."""

    import p2_common as common

    from identity_revision import p2_02_observer as obs
    from identity_revision import p2_03b_arms as masks_source
    from identity_revision import p2_04_observer as p4
    from identity_revision import p2_04a_observer as layer_module
    from vsmt import lean_assignment as la
    from vsmt import lean_evaluation as ev
    from vsmt import lean_s3_03

    frozen_root = Path(spec["frozen_root"]).resolve()
    if la.SELECTED_DESCRIPTOR != spec["descriptor"]:
        raise common.EntryRefusal(f"descriptor {spec['descriptor']} is not the frozen {la.SELECTED_DESCRIPTOR}")
    uses = lean_s3_03.training_settings(spec["arm"], 1)["uses"]
    if (uses == "grouped") != (Path(spec["heads"]).name == "weights_grouped.json"):
        raise common.EntryRefusal(f"heads file {Path(spec['heads']).name} does not match the frozen rule ({uses})")
    audit_module = p2_02_job.load_node_audit(frozen_root)
    instances = obs.install_instance_capture(ev)
    masks_slot: dict[str, Any] = {}
    observers: list[Any] = []
    teachers: list[Any] = []

    def attach(teacher: Any) -> Any:
        base = p4.CompositionObserver(
            variant="frozen", dedup_period=int(spec["dedup_period"]), on_rows=on_rows, min_pixels=int(spec["min_pixels"]),
            derived_rule=spec["derived"], whole_min_share=float(spec["whole_min_share"])).bind(teacher)
        layers = build_layers(spec, on_rows=on_rows, masks_slot=masks_slot, scorer=scorer, persistence=persistence)
        observer = layer_module.LayeredObserver(base, layers)
        observers.append(observer)
        teachers.append(teacher)
        return observer

    ev.EpisodeTeacher = obs.observed_teacher_class(masks_source.masks_teacher_class(ev.EpisodeTeacher, masks_slot), attach,
                                                   instances=instances)
    started = time.time()
    saved_argv = sys.argv
    sys.argv = [str(frozen_root / spec["node_audit"]), "run", *spec["audit_argv"]]
    try:
        code = int(audit_module.main())
    finally:
        sys.argv = saved_argv
    if code != 0:
        raise RuntimeError(f"the frozen node audit exited with {code}")
    if len(observers) != 1:
        raise RuntimeError(f"expected one observed teacher, found {len(observers)}")
    foreign = p2_02_job.foreign_frozen_modules(frozen_root)
    if foreign:
        raise RuntimeError(f"frozen modules loaded from outside the worktree: {foreign[:5]}")
    audit_path = Path(spec["out"]) / "audit" / spec["episode_id"] / spec["arm"] / AUDIT_FILE
    return {"observer": observers[0], "teacher": teachers[0], "audit_file": audit_path,
            "payload": json.loads(audit_path.read_text(encoding="utf-8")), "run_seconds": time.time() - started}


# --------------------------------------------------------------------------
# step 4 and 5
# --------------------------------------------------------------------------

def arm_record(outputs: Mapping[str, Any], *, keep_rows: bool) -> dict[str, Any]:
    """One layer's record split into the arm's block of the job row and its files.

    ``outputs``: ``EdgeLayer.outputs()``, whose seal chain is already verified.  Returns ``{"block": ..., "files":
    {file name: content}}``; ``labels.json.gz`` is absent when the layer did not label.
    """

    from identity_revision import p2_04a_arms as arms
    from identity_revision import p2_04a_metrics as metrics
    from identity_revision import p2_04a_report as report

    arm = outputs["arm"]
    counts = dict(outputs["counts"])
    executes = arms.ARMS[arm]["link"] != "none"
    by_type = {kind: {**metrics.episode_row(outputs, kind),
                      "amortization": report.amortization(outputs, kind) if outputs["label_rows"] else None,
                      "pairs": outputs["pair_counts"][kind]}
               for kind in outputs["edge_types"] if kind != "on"}
    block = {**metrics.episode_row(outputs),
             "amortization": report.amortization(outputs) if outputs["label_rows"] else None,
             "counts": counts, "sealed_ticks": len(outputs["candidates"]),
             "rows": sum(len(entry["candidates"]) for entry in outputs["candidates"]),
             "last_seal": outputs["candidates"][-1]["seal"] if outputs["candidates"] else None,
             "store_digest": outputs["store_digest"], "first_violations": list(outputs["violations"]),
             "persistence_counts": outputs["persistence_counts"], "persistence_parameters": outputs["persistence_parameters"],
             "empty_store_when_nothing_executes": None if executes else not outputs["store"]["edges"], **by_type}
    sealed = outputs["candidates"] if keep_rows else [
        {**{name: entry[name] for name in ("tick", "previous", "seal", "rows_sha256")}, "rows": len(entry["candidates"])}
        for entry in outputs["candidates"]]
    files: dict[str, Any] = {"candidates.json.gz": sealed, "decisions.json.gz": outputs["decisions"],
                             "edges.json.gz": {name: outputs[name] for name in EDGE_FIELDS}}
    if outputs["label_rows"]:
        files["labels.json.gz"] = outputs["labels"]
    return {"block": block, "files": files}


def mechanism_checks(spec: Mapping[str, Any], common: Any, run: Mapping[str, Any], blocks: Mapping[str, Mapping[str, Any]],
                     *, truth_rows_stable: bool) -> dict[str, Any]:
    observer, payload = run["observer"], run["payload"]
    if payload["final_memory_digest"] != str(observer.final_memory["memory_digest"]):
        raise RuntimeError("the audit's final memory is not the observer's")
    observer.ledger.check_against(observer.final_memory)  # raises when the ledger and the memory differ
    checks: dict[str, Any] = {
        "ledger_matches_memory": True, "truth_rows_stable": bool(truth_rows_stable), "base_digest": None,
        "seal_chains_verified": sorted(blocks),  # ``EdgeLayer.outputs`` raises on a broken chain
        "violations": {arm: int(block["violations"]) for arm, block in sorted(blocks.items())},
        "non_empty_store_without_execution": sorted(arm for arm, block in blocks.items()
                                                    if block["empty_store_when_nothing_executes"] is False)}
    if spec.get("base_job"):
        base = common.load_json(spec["base_job"])["first_paper"]["final_memory_digest"]
        checks["base_digest"] = {"reference": str(spec["base_job"]), "identical": base == payload["final_memory_digest"]}
    checks["passed"] = bool(checks["truth_rows_stable"] and not any(checks["violations"].values())
                            and not checks["non_empty_store_without_execution"]
                            and (checks["base_digest"] is None or checks["base_digest"]["identical"]))
    return checks


def run_job(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Steps 1 to 5; returns the receipt body (without status bookkeeping)."""

    common = p2_04_job.prepare_frozen(spec)
    if spec["base"] not in WIRED_BASES:
        raise common.EntryRefusal(f"base memory {spec['base']} is not wired: only {list(WIRED_BASES)} (the constrained-"
                                  f"repair base needs its observer merged and reviewed)")
    common.refuse_paths([spec.get("heads_payload"), spec.get("persistence_file")], reader=READER)
    scorer = load_scorer(spec, common) if spec.get("heads_payload") else None
    persistence = load_persistence(spec, common) if spec.get("persistence_file") else None
    out = Path(spec["out"])
    first = p2_04_job.build_tables(common, spec, ())
    run = replay_episode(spec, first["on"]["rows"], scorer=scorer, persistence=persistence)
    mark = time.time()
    observer, teacher, payload = run["observer"], run["teacher"], run["payload"]
    base = observer.base
    summary = base.summary()
    again = p2_04_job.build_tables(common, spec, base.private_keys)
    written = [Path(run["audit_file"]).relative_to(out).as_posix()]
    blocks: dict[str, Any] = {}
    for layer in observer.layers:
        record = arm_record(layer.outputs(), keep_rows=bool(spec["keep_rows"]))
        blocks[layer.arm] = record["block"]
        for name, content in record["files"].items():
            common.write_json_gz(arm_dir(out, layer.arm) / name, content)
            written.append(f"arms/{layer.arm}/{name}")
    checks = mechanism_checks(spec, common, run, blocks, truth_rows_stable=again["on"]["rows"] == first["on"]["rows"])
    view = p2_04_job.object_view("frozen", base, teacher, payload)
    row = {
        "schema_version": SCHEMA_VERSION, "job_id": spec["job_id"], "step": spec["step"], "split": spec["split"],
        "front_end": spec["front_end"], "episode_id": spec["episode_id"], "seed": int(spec["seed"]), "base": spec["base"],
        "config": spec["config"], "config_index": spec["config_index"], "frames": int(payload["frames"]),
        "types": list(spec["types"]), "period": int(spec["dedup_period"]), "keep_rows": bool(spec["keep_rows"]),
        "heads_payload_sha256": spec.get("heads_payload_sha256"), "persistence_sha256": spec.get("persistence_sha256"),
        "truth": {"object_table_sha256": again["object_table_sha256"], "digest": again["digest"], "window": again["window"],
                  "on": again["on"]["counts"], "clock": summary["truth"]},
        "base_edges": summary["edges"]["on"],
        "node": {"idf1": view["idf1"], "node_f1": view["node_f1"], "node_prf1": view["node_prf1"]},
        "evidence_counts": dict(observer.layers[0].evidence.counts),
        "arms": blocks, "mechanism": checks, "first_paper": p2_02_job.first_paper(dict(payload)),
    }
    others = sorted({kind for layer in observer.layers for kind in layer.edge_types if kind != "on"})
    if others:
        assets = {str(entry["object_id"]): str(entry["asset_id"]) for entry in p2_04_job.geometry_rows(spec)
                  if entry.get("asset_id")}
        row.update({"base_edges_by_type": {kind: summary["edges"][kind] for kind in others},
                    "assets": {"house": sorted(set(assets.values())), "instances": dict(sorted(assets.items()))}})
    common.write_json(out / ROW_FILE, row)
    written.append(ROW_FILE)
    return {"frames": row["frames"], "arms": list(blocks), "run_seconds": round(float(run["run_seconds"]), 1),
            "analysis_seconds": round(time.time() - mark, 1), "checks_passed": checks["passed"], "mechanism": checks,
            "rows": {arm: block["rows"] for arm, block in blocks.items()},
            "outputs": {name: common.file_sha256(out / name) for name in written}}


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
    print(f"[p2-04a job] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt['error']}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
