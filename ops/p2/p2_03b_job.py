#!/usr/bin/env python3
"""P2-03b: one arm run (episode, seed, arm) in its own process, on the frozen code of a ``dea8c20`` worktree.

Started by ``p2_03b.py`` as ``python -X utf8 ops/p2/p2_03b_job.py --spec <job dir>/job_spec.json``.

Order of work (as ``p2_02_job``, whose path, worktree and audit helpers it imports):
1. sys.path: the frozen worktree's ``src`` and ``ops/vsmt`` first, this checkout's ``src`` after them; a frozen module
   loaded from elsewhere fails the receipt.
2. The four BLAS/OpenMP thread variables must be 1; the worktree must be clean at the registered commit; every read
   path passes the D-225-P boundary; the side file (when named) must verify its seal for this episode and front end;
   the heads payload (learned arms) must carry the sha256 the spec names.
3. The frozen node audit's ``main()`` runs with the S3-03 audit arguments (metrics only).  The only change is
   ``lean_evaluation.EpisodeTeacher``, replaced by observed(masks(frozen)) (``p2_02_observer.observed_teacher_class``
   around ``p2_03b_arms.masks_teacher_class``) with a ``p2_03b_arms.ArmObserver`` of the spec's arm attached; the
   P2-02i reading hook (``p2_02i_reading.Reading``) when the spec asks for it.  A spec with ``"revision":
   {"variant": ...}`` (amendment R1) attaches the observer of ``p2_03b_revision.observer`` instead and writes the
   block into ``p2_job.json``; a spec without it runs exactly as before.
4. After the run: ``analyse_run`` of the closed loop (checked against the final memory), the observer summary and, when
   a reference P2-02 frozen job is named, the integrity check that an arm executing nothing (``observe``) ends in the
   frozen job's final memory.
5. Outputs under the job directory: ``audit/<episode>/VSMT-lean/node_audit.json``; ``p2_job.json`` (first-paper
   metrics, analysis, observer counts and summary, integrity); ``history.json.gz`` (the run's history log, with the
   102-0 events); ``candidates.json.gz``, ``labels.json.gz``, ``decisions.json.gz`` (``ArmObserver.outputs``; labels
   only when the arm labels rows); ``reading.json.gz`` (P2-02i); ``receipt.json``.

Example spec (abridged)::

  {"job_id": "p2_02i/instance/p2_dev/procthor10k-0.1.2-train-00086/s7/observe", "phase": "p2_02i", "arm": "observe",
   "front_end": "instance", "split": "p2_dev", "episode_id": "procthor10k-0.1.2-train-00086", "seed": 7,
   "types": [], "s1_mode": "all_pairs", "hc_cell": null, "hc_tau": null, "initialisation": "a", "label_rows": false,
   "reading": true, "side_file": "<out>/side/instance/p2_dev/episodes/<episode>/side.npz", "heads_payload": null,
   "reference_job": "<p2-02 out>/jobs/p2_dev/instance/<episode>/s7/frozen/p2_job.json", "audit_argv": [...], ...}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job as base  # noqa: E402  (frozen_paths, foreign_frozen_modules, load_node_audit, first_paper, receipts)

SCHEMA_VERSION = "p2-03b-job-v1"
AUDIT_FILE = base.AUDIT_FILE
JOB_FILE = "p2_job.json"
HISTORY_FILE = "history.json.gz"
RECEIPT_FILE = "receipt.json"
OUTPUT_FILES = ("candidates.json.gz", "labels.json.gz", "decisions.json.gz")
READING_FILE = "reading.json.gz"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_scorer(spec: dict[str, Any]) -> Any:
    """The learned arm's scorer from its heads payload; the file must carry the registered digest."""

    from identity_revision import p2_03b_heads as heads

    path = Path(spec["heads_payload"])
    if file_sha256(path) != spec["heads_payload_sha256"]:
        raise RuntimeError(f"heads payload {path} does not carry the registered sha256")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["head_set"] != spec["head_set"] or int(payload["seed"]) != int(spec["seed"]):
        raise RuntimeError(f"heads payload {path} is {payload['head_set']} seed {payload['seed']}, the job needs "
                           f"{spec['head_set']} seed {spec['seed']}")
    return heads.Scorer(payload)


def load_cp(spec: dict[str, Any]) -> tuple[Any, str | None]:
    from identity_revision import p2_03b_candidates as cands
    from identity_revision import p2_03b_side as side

    if not spec.get("side_file"):
        if spec["reading"] or {"hc_m", "hc_s"} & set(spec["types"] or ()):
            raise RuntimeError("HC candidates and the P2-02i reading need the episode's C side file")
        return cands.CpTable(), None
    stored = side.read_side(Path(spec["side_file"]), front_end=spec["front_end"], episode_id=spec["episode_id"])
    return side.cp_table(stored), stored["header"]["seal"]


def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    frozen_root = Path(spec["frozen_root"]).resolve()
    base.frozen_paths(frozen_root)
    import p2_common as common  # noqa: E402  (paths are already listed, so it inserts nothing)

    threads = {name: os.environ.get(name) for name in base.THREAD_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise common.EntryRefusal(f"the job must run one thread per process, as the S3-03 audits did: {threads}")
    head = common.code_state(frozen_root)
    if head["commit"] != spec["frozen_commit"] or head["dirty"]:
        raise common.EntryRefusal(f"the frozen worktree is at {head['commit']} (dirty {head['dirty']}), "
                                  f"not clean at {spec['frozen_commit']}")
    common.refuse_paths([*spec["read_paths"], spec.get("reference_job"), spec.get("side_file"), spec.get("heads_payload")],
                        reader="p2_03b_job")
    from identity_revision import p2_02_observer as obs
    from identity_revision import p2_02i_reading as p2_02i
    from identity_revision import p2_03b_arms as arms
    from vsmt import lean_assignment as la
    from vsmt import lean_evaluation as ev
    from vsmt import lean_s3_03

    if la.SELECTED_DESCRIPTOR != spec["descriptor"]:
        raise common.EntryRefusal(f"descriptor {spec['descriptor']} is not the frozen {la.SELECTED_DESCRIPTOR}")
    uses = lean_s3_03.training_settings(spec["arm_frozen"], 1)["uses"]
    if (uses == "grouped") != (Path(spec["heads"]).name == "weights_grouped.json"):
        raise common.EntryRefusal(f"heads file {Path(spec['heads']).name} does not match the frozen rule ({uses})")
    cp, side_seal = load_cp(spec)
    scorer = load_scorer(spec) if spec.get("heads_payload") else None
    audit_module = base.load_node_audit(frozen_root)
    instances = obs.install_instance_capture(ev)
    masks_slot: dict[str, Any] = {}
    observers: list[Any] = []
    teachers: list[Any] = []
    reading = p2_02i.Reading() if spec["reading"] else None

    def attach(teacher: Any) -> Any:
        options = dict(
            arm=spec["arm"], dedup_period=int(spec["dedup_period"]), s1_mode=spec["s1_mode"], cp=cp, masks_slot=masks_slot,
            history_fields=la.EXISTENCE_HISTORY_FEATURES, types=spec["types"], hc_cell=spec["hc_cell"],
            hc_tau=spec["hc_tau"], initialisation=spec["initialisation"], scorer=scorer,
            label_rows=bool(spec["label_rows"]), reading=reading)
        if spec.get("revision"):  # amendment R1: the job of a revision variant (``p2_03b_revision``)
            from identity_revision import p2_03b_revision as revision

            observer = revision.observer(spec["revision"], **options).bind(teacher)
        else:
            observer = arms.ArmObserver(**options).bind(teacher)
        observers.append(observer)
        teachers.append(teacher)
        return observer

    ev.EpisodeTeacher = obs.observed_teacher_class(arms.masks_teacher_class(ev.EpisodeTeacher, masks_slot), attach,
                                                   instances=instances)
    out = Path(spec["out"])
    started = time.time()
    saved_argv = sys.argv
    sys.argv = [str(frozen_root / spec["node_audit"]), "run", *spec["audit_argv"]]
    try:
        code = int(audit_module.main())
    finally:
        sys.argv = saved_argv
    run_seconds = time.time() - started
    if code != 0:
        raise RuntimeError(f"the frozen node audit exited with {code}")
    if len(observers) != 1:
        raise RuntimeError(f"expected one observed teacher, found {len(observers)}")
    observer = observers[0]
    audit_path = out / "audit" / spec["episode_id"] / spec["arm_frozen"] / AUDIT_FILE
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    if payload["final_memory_digest"] != str(observer.final_memory["memory_digest"]):
        raise RuntimeError("the audit's final memory is not the observer's")
    log = list(observer.final_memory["transaction_log"])
    mark = time.time()
    analysis = observer.analyse(log)
    analysis_seconds = time.time() - mark
    foreign = base.foreign_frozen_modules(frozen_root)
    if foreign:
        raise RuntimeError(f"frozen modules loaded from outside the worktree: {foreign[:5]}")
    integrity = None
    if spec.get("reference_job"):
        reference = json.loads(Path(spec["reference_job"]).read_text(encoding="utf-8"))
        same = reference["first_paper"]["final_memory_digest"] == payload["final_memory_digest"]
        integrity = {"reference_job": spec["reference_job"], "final_memory_identical": same,
                     "required": spec["arm"] == "observe"}
        if spec["arm"] == "observe" and not same:
            raise RuntimeError("integrity: the observe arm does not end in the reference frozen job's final memory")
    outputs = observer.outputs()
    job = {"schema_version": SCHEMA_VERSION, "arms_schema": arms.SCHEMA_VERSION, "job_id": spec["job_id"],
           "phase": spec["phase"], "arm": spec["arm"], "front_end": spec["front_end"], "split": spec["split"],
           "episode_id": spec["episode_id"], "seed": spec["seed"], "config": spec["config"],
           "config_index": spec["config_index"], "types": list(observer.types), "s1_mode": spec["s1_mode"],
           "hc_cell": spec["hc_cell"], "hc_tau": spec["hc_tau"], "initialisation": spec["initialisation"],
           "side_seal": side_seal, "heads_payload_sha256": spec.get("heads_payload_sha256"),
           "first_paper": base.first_paper(payload), "analysis": analysis,
           "observer": {"counts": dict(sorted(observer.counts.items())), "summary": observer.summary(),
                        "journal": observer.journal_summary()},
           "integrity": integrity}
    if spec.get("revision"):
        job["revision"] = dict(spec["revision"])
    common.write_json(out / JOB_FILE, job)
    common.write_json_gz(out / HISTORY_FILE, observer.run_inputs(log))
    for name in OUTPUT_FILES:
        common.write_json_gz(out / name, outputs[name.split(".")[0]])
    written = [f"audit/{spec['episode_id']}/{spec['arm_frozen']}/{AUDIT_FILE}", JOB_FILE, HISTORY_FILE, *OUTPUT_FILES]
    if reading is not None:
        common.write_json_gz(out / READING_FILE, reading.outputs())
        written.append(READING_FILE)
    return {"frames": payload["frames"], "run_seconds": round(run_seconds, 1), "analysis_seconds": round(analysis_seconds, 1),
            "frozen_code": head, "candidates": int(observer.counts.get("candidates", 0)),
            "integrity_identical": None if integrity is None else integrity["final_memory_identical"],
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
        receipt["status"] = "succeeded"
    except BaseException as exc:  # noqa: BLE001  (every failure is kept in the receipt)
        receipt.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "detail": traceback.format_exc()})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": base.peak_rss_mib(),
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    base.write_receipt(Path(spec["out"]) / RECEIPT_FILE, receipt)
    print(f"[p2-03b job] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt['error']}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
