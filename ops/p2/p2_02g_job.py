#!/usr/bin/env python3
"""P2-02g: one probed OG replay (house, seed) in its own process, on the frozen code of the ``dea8c20`` worktree.

Started by ``p2_02g.py run`` as ``python -X utf8 ops/p2/p2_02g_job.py --spec <job dir>/job_spec.json``.

Order of work:
1. Read the released P2-02 OG job named by ``probe_of`` (its ``job_spec.json``; its receipt must say succeeded with
   matching output digests).
2. Put the frozen worktree first on ``sys.path`` exactly as ``p2_02_job`` does, then install the read-only probe of
   ``identity_revision.p2_02g_probe`` (``Observer._repair`` and the three OG functions of ``p2_02_oracle``).
3. Run ``p2_02_job.run_job`` on the released spec with only ``out``, ``our_commit`` and the audit's output root
   (``replay_spec_of``) replaced: the same frozen node audit, arguments, heads, caches and thread settings (one BLAS
   thread per process).
4. Identity check: the replay's ``p2_job.json`` equals the released one in the final memory digest, the trajectory
   digest, the history-continuity totals, every per-event row and the oracle journal summary.  A difference fails the
   job (its outputs are kept), because a probe that changed the run would make its records meaningless.
5. Outputs, under the job directory: the ``p2_02_job`` outputs (audit, ``p2_job.json``, ``history.json.gz``),
   ``probe.json.gz`` (the recorder's ticks and checks) and ``receipt.json`` (status, identity, timings, digests).

Example spec::

  {"job_id": "validation/instance/procthor10k-0.1.2-train-00269/s7/OG", "variant": "OG",
   "probe_of": "/root/autodl-tmp/p2-02-out/jobs/validation/instance/procthor10k-0.1.2-train-00269/s7/OG",
   "out": "/root/autodl-tmp/p2-02g-out/jobs/validation/instance/procthor10k-0.1.2-train-00269/s7/OG",
   "frozen_root": "/root/p2-frozen-dea8c20", "our_commit": "<commit>", "frames": <the released job's frames>, ...}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job  # noqa: E402  (imports nothing from vsmt at module level)

SCHEMA_VERSION = "p2-02g-job-v1"
PROBE_FILE = "probe.json.gz"
RECEIPT_FILE = p2_02_job.RECEIPT_FILE
#: Fields of ``p2_job.json`` the replay must reproduce (step 4).
IDENTITY_FIELDS = (("first_paper", "final_memory_digest"), ("first_paper", "trajectory_sha256"),
                   ("analysis", "history_continuity"), ("analysis", "per_event"), ("oracle",))


def identity(released: dict[str, Any], replay: dict[str, Any]) -> dict[str, Any]:
    def field(payload: dict[str, Any], path: tuple[str, ...]) -> Any:
        for name in path:
            payload = payload[name]
        return payload

    differing = [".".join(path) for path in IDENTITY_FIELDS if field(released, path) != field(replay, path)]
    return {"identical": not differing, "differing": differing, "fields": [".".join(p) for p in IDENTITY_FIELDS],
            "final_memory_digest": {"replay": replay["first_paper"]["final_memory_digest"],
                                    "released": released["first_paper"]["final_memory_digest"]}}


def replay_spec_of(released_spec: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """The released spec with ``out``, ``our_commit``, ``frozen_root`` and the audit's output root replaced.

    The frozen node audit writes under the ``output_root`` of each ``--configs`` entry (``<released out>/audit`` in a
    P2-02 spec) and refuses to overwrite an existing audit, so the replay points it at its own job directory.  Every
    other audit argument stays as released; an argument that still names the released job directory is refused.
    """

    released_out, out = Path(released_spec["out"]), Path(spec["out"])
    argv = list(released_spec["audit_argv"])
    at = argv.index("--configs") + 1
    entries = json.loads(argv[at])
    for entry in entries:
        if Path(entry["output_root"]) != released_out / "audit":
            raise ValueError(f"the released audit writes to {entry['output_root']}, not {released_out / 'audit'}")
        entry["output_root"] = str(out / "audit")
    argv[at] = json.dumps(entries)
    if any(str(released_out) in str(item) for item in argv):
        raise ValueError(f"an audit argument still names the released job directory {released_out}")
    return {**released_spec, "audit_argv": argv, "out": str(out), "our_commit": spec["our_commit"],
            "frozen_root": spec.get("frozen_root") or released_spec["frozen_root"]}


def run_probe(spec: dict[str, Any]) -> dict[str, Any]:
    """Steps 1 to 5 of the module docstring; returns the receipt body (without status bookkeeping)."""

    released_dir = Path(spec["probe_of"])
    released_spec = json.loads((released_dir / "job_spec.json").read_text(encoding="utf-8"))
    if released_spec["variant"] != "OG" or spec["variant"] != "OG":
        raise ValueError("P2-02g probes OG jobs only")
    replay_spec = replay_spec_of(released_spec, spec)
    frozen_root = Path(replay_spec["frozen_root"]).resolve()
    p2_02_job.frozen_paths(frozen_root)  # before any vsmt import, as in p2_02_job.run_job
    import p2_common as common  # noqa: E402

    if not common.receipt_succeeded(released_dir / RECEIPT_FILE,
                                    list((common.load_json(released_dir / RECEIPT_FILE).get("outputs") or {}).keys())):
        raise common.EntryRefusal(f"the released OG job {released_dir} has no succeeded receipt with matching digests")
    from identity_revision import p2_02_observer as obs
    from identity_revision import p2_02_oracle as oracle
    from identity_revision import p2_02g_probe as probe

    recorder = probe.Recorder()
    restore = probe.install(recorder, observer_module=obs, oracle_module=oracle)
    started = time.time()
    try:
        body = p2_02_job.run_job(replay_spec)
    finally:
        restore()
    out = Path(spec["out"])
    released = common.load_json(released_dir / p2_02_job.JOB_FILE)
    replay = common.load_json(out / p2_02_job.JOB_FILE)
    same = identity(released, replay)
    payload = {**recorder.payload(), "job_id": spec["job_id"], "episode_id": released_spec["episode_id"],
               "seed": released_spec["seed"], "frames": replay["first_paper"]["frames"], "identity": same}
    common.write_json_gz(out / PROBE_FILE, payload)
    body["outputs"][PROBE_FILE] = common.file_sha256(out / PROBE_FILE)
    body.update({"probe_of": str(released_dir), "identity": same, "probe_checks": payload["checks"],
                 "probed_ticks": len(payload["ticks"]), "probe_wall_seconds": round(time.time() - started, 1)})
    return body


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
        receipt.update(run_probe(spec))
        if receipt["identity"]["identical"]:
            receipt["status"] = "succeeded"
        else:  # step 4: the outputs stay for inspection, the job counts as failed
            receipt.update({"status": "failed", "error": "the probed replay differs from the released OG job in "
                                                         f"{receipt['identity']['differing']}"})
    except BaseException as exc:  # noqa: BLE001  (every failure is kept in the receipt)
        receipt.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "detail": traceback.format_exc()})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": p2_02_job.peak_rss_mib(),
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    p2_02_job.write_receipt(Path(spec["out"]) / RECEIPT_FILE, receipt)
    print(f"[p2-02g job] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt['error']}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
