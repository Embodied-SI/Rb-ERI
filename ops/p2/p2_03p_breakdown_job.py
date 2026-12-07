#!/usr/bin/env python3
"""P2-03a-P breakdown: one pilot audit replayed to keep its final memory (DECISIONS, "P2-03a-P small-only entity
breakdown").

Started by ``ops/p2/p2_03p_breakdown.py`` as ``python -X utf8 ops/p2/p2_03p_breakdown_job.py --pilot-job <pilot audit
job dir> --out <job dir>``.  The pilot's audits kept only the digest of each final memory, so the breakdown runs the
same audit again: the pilot job's own ``job_spec.json`` with only ``out``, ``job_id`` and ``our_commit`` changed,
through ``p2_03p_job.pilot_context`` and ``p2_03_job.run_job`` (frozen worktree, one thread, read boundary, cache
identity, the frozen node audit).  Two additions, both in this process only:

- ``p2_03_scope.scoped_diagnostics`` is wrapped so the observer, the recorder and the final memory are kept;
- the replay must reproduce the pilot: its ``final_memory_digest`` must equal the one in the pilot job's
  ``p2_job.json``, else the job fails.

Writes, under ``--out``: ``job_spec.json``; the frozen audit outputs and ``p2_job.json`` (as the pilot job);
``breakdown_input.json.gz`` with ``memory`` (entities: id, state, evidence frame digests and fragment ids), ``labels``
(the evaluator's label of every evidence key of the memory; ``None`` when ambiguous or background), ``small_keys``
(evidence keys below 196 px) and ``max_visibility`` (each object's largest private region over the run); and
``receipt.json``.  Nothing of the pilot's directories is written.

Example::

  python -X utf8 ops/p2/p2_03p_breakdown_job.py \
      --pilot-job /root/autodl-tmp/p2_runs/p2-03a-pilot/audits/MS-P/frozen/procthor10k-0.1.2-train-00086/s7 \
      --out /root/autodl-tmp/p2_runs/p2-03p-breakdown/jobs/MS-P/procthor10k-0.1.2-train-00086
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

import p2_02_job as frozen_base  # noqa: E402  (frozen_paths, peak_rss_mib, write_receipt)
import p2_03_job as job  # noqa: E402
import p2_03p_job as pilot_job  # noqa: E402

SCHEMA_VERSION = "p2-03p-breakdown-job-v1"
INPUT_FILE = "breakdown_input.json.gz"
RECEIPT_FILE = "receipt.json"


def breakdown_spec(pilot_spec: dict[str, Any], *, out: Path, commit: str) -> dict[str, Any]:
    """The pilot audit spec with only ``out``, ``job_id`` and ``our_commit`` changed."""

    if pilot_spec.get("kind") != "audit":
        raise RuntimeError(f"the pilot job is a {pilot_spec.get('kind')} job, not an audit")
    return {**pilot_spec, "out": str(out), "our_commit": commit,
            "job_id": f"breakdown/{pilot_spec['arm']}/{pilot_spec['episode_id']}/s{pilot_spec['seed']}"}


def slim_dump(final_memory: dict[str, Any], labels: dict[str, Any], small_keys: set[str],
              max_visibility: dict[str, int]) -> dict[str, Any]:
    """What the breakdown reads: entities with their evidence keys, and the labels and sizes of those keys only."""

    entities = [{"entity_id": str(e["entity_id"]), "state": str(e["state"]),
                 "evidence": [{"frame_digest": str(i["frame_digest"]), "fragment_id": str(i["fragment_id"])}
                              for i in e["evidence"]]} for e in final_memory["entities"]]
    keys = {f"{i['frame_digest']}|{i['fragment_id']}" for e in entities for i in e["evidence"]}
    return {"memory_digest": str(final_memory["memory_digest"]), "memory": {"entities": entities},
            "labels": {k: labels.get(k) for k in sorted(keys)}, "small_keys": sorted(keys & set(small_keys)),
            "max_visibility": {str(k): int(v) for k, v in sorted(max_visibility.items())}}


def run(pilot_dir: Path, out: Path) -> dict[str, Any]:
    pilot_spec = json.loads((pilot_dir / "job_spec.json").read_text(encoding="utf-8"))
    pilot_digest = json.loads((pilot_dir / job.JOB_FILE).read_text(encoding="utf-8"))["first_paper"]["final_memory_digest"]
    frozen_base.frozen_paths(Path(pilot_spec["frozen_root"]).resolve())
    import p2_common as common  # noqa: E402

    from identity_revision import p2_03_scope as scope  # after frozen_paths: its vsmt imports come from the worktree

    spec = breakdown_spec(pilot_spec, out=out, commit=str(common.code_state()["commit"]))
    out.mkdir(parents=True, exist_ok=True)
    common.write_json(out / "job_spec.json", spec)
    captured: dict[str, Any] = {}
    original = scope.scoped_diagnostics

    def keep(observer: Any, recorder: Any, log: Any, *, final_memory: Any) -> Any:
        captured.update(observer=observer, recorder=recorder, final_memory=final_memory)
        return original(observer, recorder, log, final_memory=final_memory)

    scope.scoped_diagnostics = keep
    job.context = pilot_job.pilot_context
    try:
        result = job.run_job(spec)
    finally:
        scope.scoped_diagnostics = original
    if "final_memory" not in captured:
        raise RuntimeError("the audit did not reach the diagnostics")
    digest = str(captured["final_memory"]["memory_digest"])
    if digest != str(pilot_digest):
        raise RuntimeError(f"the replay's final memory {digest[:12]} is not the pilot's {str(pilot_digest)[:12]}")
    dump = slim_dump(captured["final_memory"], dict(captured["observer"].labels), set(captured["recorder"].small_keys),
                     dict(captured["recorder"].max_visibility))
    common.write_json_gz(out / INPUT_FILE, dump)
    result["outputs"] = {**result.get("outputs", {}), INPUT_FILE: common.file_sha256(out / INPUT_FILE)}
    result["pilot_job"] = str(pilot_dir)
    result["final_memory_digest"] = digest
    result["reproduces_pilot"] = True
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pilot-job", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    receipt: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "pilot_job": args.pilot_job,
                               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    started = time.time()
    try:
        receipt.update(run(Path(args.pilot_job), out))
        receipt.setdefault("status", "succeeded")
    except BaseException as exc:  # noqa: BLE001  (every failure is kept in the receipt)
        receipt.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "detail": traceback.format_exc()})
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": frozen_base.peak_rss_mib(),
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    out.mkdir(parents=True, exist_ok=True)
    frozen_base.write_receipt(out / RECEIPT_FILE, receipt)
    print(f"[p2-03p breakdown job] {args.pilot_job}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt.get('error')}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
