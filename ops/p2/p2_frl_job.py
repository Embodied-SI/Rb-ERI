#!/usr/bin/env python3
"""F-RL: one run of the frozen memory with the far-retracted gate hook, in its own process.

Started by ``p2_frl.py`` as ``python -X utf8 ops/p2/p2_frl_job.py --spec <job dir>/job_spec.json``.  Registered in
``docs/reviews/2026-12-20_p2_sam2_frl_registration.md``.

The job is ``p2_03b_job.run_job`` (arm ``observe``, which executes nothing).  A spec with the block
``"frl": {"arm", "bonus", "min_distance_m", "gate", "gate_sha256"}`` installs ``p2_frl_gate.Hook`` around the frozen
``vsmt.lean_runner._association_logits`` before the run; a spec without it (the control replay) runs
``p2_03b_job.run_job`` unchanged.  The frozen worktree is not edited: the hook replaces a module attribute in this
process only.

Arms of the block: ``rows`` (no gate, bonus 0.0: records F-R's scope rows of a frozen replay on a training house),
``F-RL0`` (the gate, bonus 0.0) and ``F-RL`` (the gate, bonus 2.0).  A gated arm loads the gate payload and refuses it
unless its sha256 is the one in the spec and its checks passed.

Outputs beside those of a P2-03b observe job:

  frl_rows.json.gz  every scope row of the run (public fields: tick, frame digest, pair, distance, the 18 inputs, the
                    head's logit, the mask's birth logit, p and whether it was raised); its sha256 is in the receipt
                    before any label is read (``p2_frl.py gate`` checks it)
  frl_hook.json     the hook's summary: frames seen, scope rows, rows raised, and every committed BIND or REACTIVATE on
                    a raised row

The job fails when the hook saw fewer or more frames than the run's log holds, or when the block is not registered.

Example blocks::

  "frl": {"arm": "rows", "bonus": 0.0, "min_distance_m": 3.0, "gate": null, "gate_sha256": null}
  "frl": {"arm": "F-RL", "bonus": 2.0, "min_distance_m": 3.0, "gate": "<frl out>/gate/gate.json", "gate_sha256": "9c1e..."}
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

SCHEMA_VERSION = "p2-frl-job-v1"
ROWS_FILE = "frl_rows.json.gz"
HOOK_FILE = "frl_hook.json"
RECEIPT_FILE = stage.RECEIPT_FILE


def registered_block(block: dict[str, Any], gate_module: Any) -> dict[str, float]:
    """The block's setting when it is a registered arm; refuses otherwise."""

    from identity_revision import p2_fr_bonus as bonus

    arm = str(block.get("arm"))
    setting = bonus.checked_setting(block)
    if arm == gate_module.RECORD:
        expected = {"bonus": 0.0, "min_distance_m": gate_module.SCOPE["min_distance_m"]}
        gated = False
    elif arm in gate_module.ARMS:
        expected, gated = dict(gate_module.ARMS[arm]), True
    else:
        raise ValueError(f"{arm} is not a registered F-RL arm")
    if setting != bonus.checked_setting(expected) or bool(block.get("gate")) != gated:
        raise ValueError(f"{block} is not the registered setting of {arm}: {expected}, gate {gated}")
    return setting


def load_gate(block: dict[str, Any], gate_module: Any, common: Any) -> Any:
    path = Path(block["gate"])
    if common.file_sha256(path) != block["gate_sha256"]:
        raise RuntimeError(f"gate payload {path} does not carry the registered sha256")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not payload.get("passed"):
        raise RuntimeError(f"gate payload {path} did not pass its checks")
    return gate_module.Gate(payload)


def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    block = spec.get("frl")
    if not block:
        return stage.run_job(spec)
    stage.base.frozen_paths(Path(spec["frozen_root"]).resolve())
    import p2_common as common  # noqa: E402  (paths are already listed, so it inserts nothing)
    from identity_revision import p2_frl_gate as gate_module
    from vsmt import lean_runner  # the frozen worktree's, as the paths above put it first

    try:
        setting = registered_block(block, gate_module)
    except ValueError as exc:
        raise common.EntryRefusal(str(exc)) from exc
    common.refuse_paths([block.get("gate")], reader="p2_frl_job")
    gate = load_gate(block, gate_module, common) if block.get("gate") else None
    hook = gate_module.install(lean_runner, setting, arm=spec["arm_frozen"], gate=gate)
    result = stage.run_job(spec)
    out = Path(spec["out"])
    log = common.load_json_gz(out / stage.HISTORY_FILE)["transaction_log"]
    summary = hook.summary(log)
    if summary["frames_seen"] != len(log):
        raise RuntimeError(f"the hook saw {summary['frames_seen']} frames, the run's log holds {len(log)}")
    common.write_json_gz(out / ROWS_FILE, {"schema_version": SCHEMA_VERSION, "job_id": spec["job_id"],
                                           "episode_id": spec["episode_id"], "frl_arm": str(block["arm"]),
                                           "inputs": list(gate_module.INPUTS), "rows": hook.table()})
    common.write_json(out / HOOK_FILE, {"job_id": spec["job_id"], "episode_id": spec["episode_id"],
                                        "frl_arm": str(block["arm"]), "frames": len(log),
                                        "gate_sha256": block.get("gate_sha256"), **summary})
    for name in (ROWS_FILE, HOOK_FILE):
        result["outputs"][name] = common.file_sha256(out / name)
    result["frl"] = {name: summary[name] for name in ("frames_seen", "scope_rows", "rows_raised", "binds_on_raised_rows",
                                                      "binds_below_birth")}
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
    print(f"[p2-frl job] {spec['job_id']}: {receipt['status']} ({receipt['wall_seconds']} s)"
          + (f" -- {receipt['error']}" if receipt["status"] != "succeeded" else ""), flush=True)
    return 0 if receipt["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
