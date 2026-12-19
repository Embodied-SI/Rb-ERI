#!/usr/bin/env python3
"""F-R: one closed-loop run of the frozen memory with the far-retracted bonus, in its own process.

Started by ``p2_fr.py`` as ``python -X utf8 ops/p2/p2_fr_job.py --spec <job dir>/job_spec.json``.  Registered in
``docs/reviews/2026-12-19_p2_sam2_fr_registration.md``.

The job is ``p2_03b_job.run_job`` (arm ``observe``, which executes nothing) on the spec ``p2_gr.replay_spec`` makes
from the released observe job of the house.  A spec with the block ``"fr_bonus": {"arm", "bonus", "min_distance_m"}``
installs ``p2_fr_bonus.Hook`` around the frozen ``vsmt.lean_runner._association_logits`` before the run; a spec
without it (the control replay) runs ``p2_03b_job.run_job`` unchanged.  The frozen worktree is not edited: the hook
replaces a module attribute in this process only.

After a run with the block, beside the outputs of a P2-03b observe job:

  fr_bonus.json   the hook's summary: frames seen, rows raised, and every committed BIND or REACTIVATE on a raised
                  row with its tick, the logit the head gave the row and the mask's birth logit.

The job fails when the hook saw fewer or more frames than the run's log holds, or when the block is not a registered
setting.  A control or ``F-R0`` spec names the released job as its reference, so ``p2_03b_job.run_job`` fails it when
the final memory differs from the released one.

Example spec block and summary (abridged)::

  "fr_bonus": {"arm": "F-R", "bonus": 2.0, "min_distance_m": 3.0}
  {"arm": "VSMT-lean", "setting": {"bonus": 2.0, "min_distance_m": 3.0}, "frames": 1824, "frames_seen": 1824,
   "rows_raised": 41, "binds_on_raised_rows": 3, "binds_below_birth": 2,
   "binds": [{"tick": 1044, "atom": "REACTIVATE", "pair": "fragment:0003|entity:1", "distance_m": 7.2,
              "logit": -1.41, "birth_logit": -0.24, ...}]}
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

import p2_03b_job as stage  # noqa: E402  (the run itself; its ``base`` holds the path, receipt and memory helpers)

SCHEMA_VERSION = "p2-fr-job-v1"
BONUS_FILE = "fr_bonus.json"
RECEIPT_FILE = stage.RECEIPT_FILE


def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    block = spec.get("fr_bonus")
    if not block:
        return stage.run_job(spec)
    stage.base.frozen_paths(Path(spec["frozen_root"]).resolve())
    import p2_common as common  # noqa: E402  (paths are already listed, so it inserts nothing)
    from identity_revision import p2_fr_bonus as bonus
    from vsmt import lean_runner  # the frozen worktree's, as the paths above put it first

    registered = bonus.ARMS.get(str(block.get("arm")))
    setting = bonus.checked_setting(block)
    if registered is None or setting != bonus.checked_setting(registered):
        raise common.EntryRefusal(f"{block} is not a registered F-R setting: {bonus.ARMS}")
    hook = bonus.install(lean_runner, setting, arm=spec["arm_frozen"])
    result = stage.run_job(spec)
    out = Path(spec["out"])
    log = common.load_json_gz(out / stage.HISTORY_FILE)["transaction_log"]
    summary = hook.summary(log)
    if summary["frames_seen"] != len(log):
        raise RuntimeError(f"the hook saw {summary['frames_seen']} frames, the run's log holds {len(log)}")
    common.write_json(out / BONUS_FILE, {"job_id": spec["job_id"], "episode_id": spec["episode_id"],
                                         "fr_arm": str(block["arm"]), "frames": len(log), **summary})
    result["outputs"][BONUS_FILE] = common.file_sha256(out / BONUS_FILE)
    result["fr_bonus"] = {name: summary[name] for name in ("frames_seen", "rows_raised", "frames_with_raised_rows",
                                                           "binds_on_raised_rows", "binds_below_birth")}
    return result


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
    receipt.update({"wall_seconds": round(time.time() - started, 1), "peak_rss_mib": stage.base.peak_rss_mib(),
                    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    stage.base.write_receipt(Path(spec["out"]) / RECEIPT_FILE, receipt)
    print(f"[p2-fr job] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt['error']}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
