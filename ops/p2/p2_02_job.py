#!/usr/bin/env python3
"""P2-02: one replay job (episode, seed, variant) in its own process, on the frozen code of a ``dea8c20`` worktree.

Started by ``p2_02_replay.py`` as ``python -X utf8 ops/p2/p2_02_job.py --spec <job dir>/job_spec.json``.

Order of work:
1. sys.path: the frozen worktree's ``src`` and ``ops/vsmt`` first, then this checkout's ``src`` (for
   ``identity_revision`` only).  Every ``vsmt``/``cpmt`` module and every frozen ops module the run loads must come
   from the worktree; the receipt fails otherwise.
2. The four BLAS/OpenMP thread variables must be 1 (as in the S3-03 audits); the worktree must be clean at the
   registered commit; the read paths pass the D-225-P boundary.
3. The frozen node audit's ``main()`` runs with the S3-03 audit arguments (metrics only).  The only change is
   ``lean_evaluation.EpisodeTeacher``, replaced by ``p2_02_observer.observed_teacher_class`` around it.
4. After the run:
   - ``p2_02_errors.analyse_run`` (closed-loop runs checked against the final memory; OL beside the frozen run);
   - the OL first-paper report (frozen ``episode_report`` over the relabelled frames);
   - check E2 when a reference audit is given: ``comparable_metrics`` of both audits, field by field.
5. Outputs, under the job directory:
   - ``audit/<episode>/VSMT-lean/node_audit.json`` (the frozen audit of this run);
   - ``p2_job.json`` (metrics, analysis, OL, E2);
   - ``history.json.gz`` (the run's history log: transaction log, labels, recall, events, oracle edits);
   - ``receipt.json`` (status, timings, peak memory, code states, output digests; a failure keeps its traceback).

Example spec (abridged)::

  {"job_id": "validation/instance/procthor10k-0.1.2-train-00269/s7/frozen", "variant": "frozen",
   "open_loop": true, "frozen_root": "/root/p2-frozen-dea8c20", "frozen_commit": "dea8c20f...",
   "audit_argv": ["--cache-root", "...", "--episode-id", "procthor10k-0.1.2-train-00269", "--arm", "VSMT-lean", ...],
   "e2_reference": "/root/autodl-tmp/t2/vsmt_private/s3-03-run/instance/audit/VSMT-lean-c08-s7/.../node_audit.json"}
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
OUR_ROOT = HERE.parents[2]
SCHEMA_VERSION = "p2-02-job-v1"
AUDIT_FILE = "node_audit.json"
JOB_FILE = "p2_job.json"
HISTORY_FILE = "history.json.gz"
RECEIPT_FILE = "receipt.json"
#: One thread per process, as in the S3-03 audits; ``p2_02_replay.launch`` sets it before the process starts.
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def frozen_paths(frozen_root: Path) -> None:
    """The worktree first; this checkout's ``src`` after it (its ``vsmt`` is shadowed); this checkout's ``ops/vsmt`` never."""

    ours = [str(OUR_ROOT / "src"), str(OUR_ROOT / "ops" / "vsmt")]
    sys.path[:] = [p for p in sys.path if p not in ours]
    for item in reversed([str(frozen_root / "src"), str(frozen_root / "ops" / "vsmt")]):
        sys.path.insert(0, item)
    sys.path.insert(2, str(OUR_ROOT / "src"))
    # p2_common only inserts what is missing, so listing our ops/vsmt last keeps it behind the worktree
    sys.path.append(str(OUR_ROOT / "ops" / "vsmt"))


def foreign_frozen_modules(frozen_root: Path) -> list[str]:
    """Loaded modules of the frozen packages or frozen ops scripts that did not come from the worktree."""

    frozen_ops = {path.stem for path in (frozen_root / "ops" / "vsmt").glob("*.py")}
    root = frozen_root.resolve()
    out = []
    for name, module in sorted(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if not file:
            continue
        frozen_package = name.split(".")[0] in ("vsmt", "cpmt")
        if frozen_package or name in frozen_ops:
            if root not in Path(file).resolve().parents:
                out.append(f"{name}:{file}")
    return out


def load_node_audit(frozen_root: Path) -> Any:
    path = frozen_root / "ops" / "vsmt" / "lean_s2_05_node_audit.py"
    spec = importlib.util.spec_from_file_location("lean_s2_05_node_audit", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["lean_s2_05_node_audit"] = module
    spec.loader.exec_module(module)
    return module


def e2_compare(audit_module: Any, ours: dict[str, Any], reference_path: Path) -> dict[str, Any]:
    """Check E2: the frozen node audit's own ``comparable_metrics`` of both payloads, every field compared."""

    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    left, right = audit_module.comparable_metrics(ours), audit_module.comparable_metrics(reference)
    differing = sorted(key for key in set(left) | set(right) if left.get(key) != right.get(key))
    report_fields = []
    if "report" in differing:
        a, b = left.get("report") or {}, right.get("report") or {}
        report_fields = sorted(key for key in set(a) | set(b) if a.get(key) != b.get(key))
    return {"reference": str(reference_path), "identical": not differing, "differing_fields": differing,
            "differing_report_fields": report_fields, "compared_fields": len(set(left) | set(right)),
            "final_memory_digest": {"replay": ours.get("final_memory_digest"), "reference": reference.get("final_memory_digest")}}


def first_paper(payload: dict[str, Any]) -> dict[str, Any]:
    return {"report": payload["report"], "final_memory_digest": payload["final_memory_digest"],
            "trajectory_sha256": payload["trajectory_sha256"], "frames": payload["frames"],
            "final_entities_by_state": payload["final_entities_by_state"],
            "decomposition_totals": payload["decomposition_totals"]}


def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    """Steps 1 to 5 of the module docstring; returns the receipt body (without status bookkeeping)."""

    frozen_root = Path(spec["frozen_root"]).resolve()
    frozen_paths(frozen_root)
    import p2_common as common  # noqa: E402  (paths are already listed, so it inserts nothing)

    threads = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise common.EntryRefusal(f"the job must run one thread per process, as the S3-03 audits did: {threads}")
    head = common.code_state(frozen_root)
    if head["commit"] != spec["frozen_commit"] or head["dirty"]:
        raise common.EntryRefusal(f"the frozen worktree is at {head['commit']} (dirty {head['dirty']}), "
                                  f"not clean at {spec['frozen_commit']}")
    common.refuse_paths([*spec["read_paths"], spec.get("e2_reference")], reader="p2_02_job")
    from identity_revision import p2_02_observer as obs
    from vsmt import lean_assignment as la
    from vsmt import lean_evaluation as ev
    from vsmt import lean_s3_03

    if la.SELECTED_DESCRIPTOR != spec["descriptor"]:
        raise common.EntryRefusal(f"descriptor {spec['descriptor']} is not the frozen {la.SELECTED_DESCRIPTOR}")
    uses = lean_s3_03.training_settings(spec["arm"], 1)["uses"]
    if (uses == "grouped") != (Path(spec["heads"]).name == "weights_grouped.json"):
        raise common.EntryRefusal(f"heads file {Path(spec['heads']).name} does not match the frozen rule ({uses})")
    audit_module = load_node_audit(frozen_root)
    slot = obs.install_instance_capture(ev)
    observers: list[obs.Observer] = []
    teachers: list[Any] = []

    def attach(teacher: Any) -> obs.Observer:
        observer = obs.Observer(variant=spec["variant"], dedup_period=int(spec["dedup_period"]),
                                open_loop=bool(spec["open_loop"])).bind(teacher)
        observers.append(observer)
        teachers.append(teacher)
        return observer

    ev.EpisodeTeacher = obs.observed_teacher_class(ev.EpisodeTeacher, attach, instances=slot)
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
    observer, teacher = observers[0], teachers[0]
    audit_path = out / "audit" / spec["episode_id"] / spec["arm"] / AUDIT_FILE
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    if payload["final_memory_digest"] != str(observer.final_memory["memory_digest"]):
        raise RuntimeError("the audit's final memory is not the observer's")
    log = list(observer.final_memory["transaction_log"])
    mark = time.time()
    analysis = observer.analyse(log)
    open_loop = None
    if spec["open_loop"]:
        ol = obs.open_loop_report(teacher, observer.open_loop)
        open_loop = {"first_paper": {"report": ol["report"]}, "analysis": observer.analyse(log, open_loop=True),
                     "oracle": observer.journal_summary(open_loop=True)}
    analysis_seconds = time.time() - mark
    foreign = foreign_frozen_modules(frozen_root)
    if foreign:
        raise RuntimeError(f"frozen modules loaded from outside the worktree: {foreign[:5]}")
    e2 = e2_compare(audit_module, payload, Path(spec["e2_reference"])) if spec.get("e2_reference") else None
    job = {"schema_version": SCHEMA_VERSION, "observer_schema": obs.SCHEMA_VERSION, "job_id": spec["job_id"],
           "set": spec["set"], "front_end": spec["front_end"], "episode_id": spec["episode_id"], "seed": spec["seed"],
           "variant": spec["variant"], "config": spec["config"], "config_index": spec["config_index"],
           "first_paper": first_paper(payload), "analysis": analysis, "oracle": observer.journal_summary(),
           "open_loop": open_loop, "e2": e2}
    common.write_json(out / JOB_FILE, job)
    common.write_json_gz(out / HISTORY_FILE, observer.run_inputs(log))
    return {"frames": payload["frames"], "run_seconds": round(run_seconds, 1), "analysis_seconds": round(analysis_seconds, 1),
            "e2_identical": None if e2 is None else e2["identical"], "frozen_code": head,
            "outputs": {name: common.file_sha256(out / name)
                        for name in (f"audit/{spec['episode_id']}/{spec['arm']}/{AUDIT_FILE}", JOB_FILE, HISTORY_FILE)}}


def peak_rss_mib() -> float | None:
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)  # Linux reports KiB
    except (ImportError, AttributeError):
        return None


def write_receipt(path: Path, body: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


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
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": peak_rss_mib(),
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    write_receipt(Path(spec["out"]) / RECEIPT_FILE, receipt)
    print(f"[p2-02 job] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt['error']}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
