#!/usr/bin/env python3
"""P2-03c-1: one M1 job, the replay of a stored ``T_B1`` job under ``archived`` with the M1 reading attached.

Started by ``p2_03c.py m1`` as ``python -X utf8 ops/p2/p2_03c_job.py --spec <job dir>/job_spec.json``.  Planned:
reviewed by the user before any run (D-059).

The spec is a ``p2_03b.arm_job`` spec of arm ``T_B1`` with ``"revision": {"variant": "archived"}`` and
``"reference_job"``: the directory of the stored job of the revision round that this job replays.  The order of
work is that of ``p2_03b_job`` (path order, one thread per process, clean frozen worktree, D-225-P read boundary,
side-file seal, the frozen node audit with ``lean_evaluation.EpisodeTeacher`` replaced), with these differences:

- the observer's reading hook is ``p2_03c_reading.M1Reading``, which executes nothing;
- after the run the replay must be the stored job: the same final memory digest as its ``p2_job.json`` and, tick
  by tick, the same decisions as its ``decisions.json.gz`` (the seal of the registered rows, the accepted and the
  executed candidates, both passes).  A difference fails the job;
- the stored job's candidate, label, decision and history files are not written again.  Outputs:
  ``audit/<episode>/VSMT-lean/node_audit.json``, ``m1_job.json`` (the reproduction check and the episode's M1
  reading, ``M1Reading.outputs``) and ``receipt.json``.

Example ``m1_job.json`` (abridged)::

  {"job_id": "p2_03c_m1/instance/p2_dev/procthor10k-0.1.2-train-00086/s7/T_B1-b-archived", "front_end": "instance",
   "reproduction": {"reference_job": "<out>/jobs/revision/instance/p2_dev/<episode>/s7/T_B1-b-archived",
                    "final_memory_identical": true, "decisions_identical": true, "repair_ticks": 118},
   "reading": {"repair_ticks": 118, "rows": {"F": {"rows": 912, "positive": 301}, ...},
               "reach": {"0": {"record_ticks": 520, "misplaced": 2611, "gain": {"F": 640, ...}}, ...}, "cf": null}}
"""

from __future__ import annotations

import argparse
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
import p2_03b_job as arm_job  # noqa: E402  (load_cp, the file names of a stored arm job)

SCHEMA_VERSION = "p2-03c-job-v1"
JOB_FILE = "m1_job.json"
RECEIPT_FILE = arm_job.RECEIPT_FILE
READER = "p2_03c_job"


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
    reference = Path(spec["reference_job"])
    common.refuse_paths([*spec["read_paths"], str(reference), spec.get("side_file")], reader=READER)
    from identity_revision import p2_02_observer as obs
    from identity_revision import p2_03b_arms as arms
    from identity_revision import p2_03b_revision as revision
    from identity_revision import p2_03c_reading as m1
    from vsmt import lean_assignment as la
    from vsmt import lean_evaluation as ev
    from vsmt import lean_s3_03

    found = {"arm": spec["arm"], "variant": (spec.get("revision") or {}).get("variant")}
    if found != m1.JOB or spec.get("heads_payload") or spec["reading"] or not spec["label_rows"]:
        raise common.EntryRefusal(f"M1 replays a labelled {m1.JOB} job with no head and no P2-02i reading, not {found}")
    if la.SELECTED_DESCRIPTOR != spec["descriptor"]:
        raise common.EntryRefusal(f"descriptor {spec['descriptor']} is not the frozen {la.SELECTED_DESCRIPTOR}")
    uses = lean_s3_03.training_settings(spec["arm_frozen"], 1)["uses"]
    if (uses == "grouped") != (Path(spec["heads"]).name == "weights_grouped.json"):
        raise common.EntryRefusal(f"heads file {Path(spec['heads']).name} does not match the frozen rule ({uses})")
    stored = common.load_json(reference / arm_job.JOB_FILE)
    same_job = (stored.get("arm"), stored.get("front_end"), stored.get("episode_id"), int(stored.get("seed", -1)),
                stored.get("initialisation"), (stored.get("revision") or {}).get("variant"), stored.get("s1_mode"))
    wanted = (spec["arm"], spec["front_end"], spec["episode_id"], int(spec["seed"]), spec["initialisation"],
              spec["revision"]["variant"], spec["s1_mode"])
    if same_job != wanted:
        raise common.EntryRefusal(f"the stored job {reference} is {same_job}, this replay is {wanted}")
    cp, side_seal = arm_job.load_cp(spec)
    audit_module = base.load_node_audit(frozen_root)
    instances = obs.install_instance_capture(ev)
    masks_slot: dict[str, Any] = {}
    observers: list[Any] = []
    reading = m1.M1Reading(front_end=spec["front_end"])

    def attach(teacher: Any) -> Any:
        observer = revision.observer(
            spec["revision"], arm=spec["arm"], dedup_period=int(spec["dedup_period"]), s1_mode=spec["s1_mode"], cp=cp,
            masks_slot=masks_slot, history_fields=la.EXISTENCE_HISTORY_FEATURES, types=spec["types"],
            hc_cell=spec["hc_cell"], hc_tau=spec["hc_tau"], initialisation=spec["initialisation"], scorer=None,
            label_rows=True, reading=reading).bind(teacher)
        observers.append(observer)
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
    audit_path = out / "audit" / spec["episode_id"] / spec["arm_frozen"] / base.AUDIT_FILE
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    if payload["final_memory_digest"] != str(observer.final_memory["memory_digest"]):
        raise RuntimeError("the audit's final memory is not the observer's")
    foreign = base.foreign_frozen_modules(frozen_root)
    if foreign:
        raise RuntimeError(f"frozen modules loaded from outside the worktree: {foreign[:5]}")

    # the replay is the stored job: final memory and every tick's decisions
    decisions = json.loads(json.dumps(observer.outputs()["decisions"]))
    stored_decisions = common.load_json_gz(reference / "decisions.json.gz")
    reproduction = {"reference_job": str(reference),
                    "reference_receipt_sha256": common.file_sha256(reference / arm_job.RECEIPT_FILE),
                    "final_memory_identical": stored["first_paper"]["final_memory_digest"] == payload["final_memory_digest"],
                    "decisions_identical": decisions == stored_decisions, "repair_ticks": len(decisions)}
    if not (reproduction["final_memory_identical"] and reproduction["decisions_identical"]):
        raise RuntimeError(f"the replay is not the stored job: {reproduction}")
    job = {"schema_version": SCHEMA_VERSION, "job_id": spec["job_id"], "phase": spec["phase"], "arm": spec["arm"],
           "front_end": spec["front_end"], "split": spec["split"], "episode_id": spec["episode_id"], "seed": spec["seed"],
           "config": spec["config"], "config_index": spec["config_index"], "s1_mode": spec["s1_mode"],
           "initialisation": spec["initialisation"], "revision": dict(spec["revision"]), "side_seal": side_seal,
           "first_paper": base.first_paper(payload), "reproduction": reproduction, "reading": reading.outputs()}
    common.write_json(out / JOB_FILE, job)
    written = [f"audit/{spec['episode_id']}/{spec['arm_frozen']}/{base.AUDIT_FILE}", JOB_FILE]
    return {"frames": payload["frames"], "run_seconds": round(run_seconds, 1), "frozen_code": head,
            "candidates": int(observer.counts.get("candidates", 0)), "m1_rows": int(job["reading"]["seal"]["rows"]),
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
    print(f"[p2-03c job] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt['error']}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
