#!/usr/bin/env python3
"""P2-S3 for constrained repair: one job of the learned arm CR (head set CR decides on the rows of T-CR).

Started by ``p2_03c_s3_learn.py select``, ``harvest-r1`` and ``select-t1`` and by ``p2_03c_s3_validate.py cr`` as
``python -X utf8 ops/p2/p2_03c_learned_job.py --spec <job dir>/job_spec.json``.
Planned: reviewed by the user before any run (D-059).  Ruling of 2026-12-10, items S3 to S5; round ``sel_t1`` (the
t1 heads on the selection houses) is the ruling of 2026-12-13, check S-sel-t1; round ``val`` is the validation arm
CR of item S6 (the t1 heads of head seed s, memory seed s).

The spec is the spec of a T-CR ceiling job (``p2_03c_arm_job.py``) whose arm is named ``CR`` and which has one
more key::

  "arm": "CR",
  "revision": {"variant": "archived", "constrained": {"arm": "CR", "families": ["F", "G"]}},
  "learned": {"round": "sel" | "r1" | "sel_t1" | "val", "configuration": "W" | "U", "head_seed": 7,
              "payload": "<out>/heads/<front>/<t0|t1>/CR-W/s7.json", "payload_sha256": "<sha256>",
              "refuse": "none" | "FG" | "all", "frozen_job": "<the house's observe job>" | null}

The job is the T-CR job (same rows, columns, seal, links, ``veto`` filter, executor, second pass and labels after
the seal) with one run-time replacement made in this process: the observer it builds is
``p2_03c_learned.LearnedObserver``, in which the heads of ``payload`` decide and the labels reach no decision.
The wrapped job is asked for arm ``T_CR`` (the arm whose rows these are); afterwards ``p2_job.json`` is written
again with the arm and revision of this spec and the block ``learned``.  No file of P2-03b, of P2-03c-2 or of the
frozen worktree changes.

After the run:

- the job fails unless exactly one learned observer was made;
- with ``refuse: "all"`` (item S5, integrity) ``frozen_job`` is required and the job fails unless its final memory
  is the frozen job's;
- the receipt names ``cr_rows.jsonl.gz`` (the rows of round r1, with the probabilities of every pass) and adds
  ``harvest`` (round, passes, rows) and ``learned``.

Example receipt (abridged)::

  {"job_id": "p2_03c_s3_sel/instance/train/procthor10k-0.1.2-train-00011/s7/CR-b-W", "status": "succeeded",
   "outputs": {"p2_job.json": "<sha256>", "cr_rows.jsonl.gz": "<sha256>", ...},
   "harvest": {"round": "sel", "passes": 310, "rows": 90211, "replay": null},
   "learned": {"configuration": "W", "head_seed": 7, "refuse": "none", "payload_sha256": "<sha256>",
               "all_refused": null}}
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job as base  # noqa: E402  (frozen_paths)
import p2_03c_arm_job as ceiling_job  # noqa: E402  (run_job: the T-CR job this one wraps)

READER = "p2_03c_learned_job"
ROUNDS = ("sel", "r1", "sel_t1", "val")
KEYS = {"round", "configuration", "head_seed", "payload", "payload_sha256", "refuse", "frozen_job"}
CEILING_RUN_JOB = ceiling_job.run_job
JOB_FILE = "p2_job.json"
BASE_ARM = "T_CR"


def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    frozen_root = Path(spec["frozen_root"]).resolve()
    base.frozen_paths(frozen_root)  # the worktree's vsmt first, as the wrapped jobs order it
    import p2_common as common  # noqa: E402

    from identity_revision import p2_03c_arms as cr
    from identity_revision import p2_03c_harvest as harvest
    from identity_revision import p2_03c_heads as heads
    from identity_revision import p2_03c_learned as learned

    named = dict(spec.get("learned") or {})
    constrained = dict((spec.get("revision") or {}).get("constrained") or {})
    if (spec["arm"] != learned.ARM or constrained.get("arm") != learned.ARM or set(named) != KEYS
            or named["round"] not in ROUNDS or named["refuse"] not in learned.REFUSALS
            or named["configuration"] not in heads.CONFIGURATIONS
            or (named["refuse"] == "all") != (named["frozen_job"] is not None)):
        raise common.EntryRefusal(f"not a learned CR job of {ROUNDS}: arm {spec['arm']}, revision {spec.get('revision')}, "
                                  f"learned {named}")
    payload_path = Path(named["payload"])
    frozen_job = None if named["frozen_job"] is None else Path(named["frozen_job"])
    common.refuse_paths([str(payload_path), *([] if frozen_job is None else [str(frozen_job)])], reader=READER)
    if not payload_path.is_file() or common.file_sha256(payload_path) != named["payload_sha256"]:
        raise common.EntryRefusal(f"the heads payload {payload_path} does not carry the sha256 of the spec")
    if frozen_job is not None and not (frozen_job / JOB_FILE).is_file():
        raise common.EntryRefusal(f"no frozen job at {frozen_job}")
    payload = common.load_json(payload_path)
    if (payload["configuration"], int(payload["seed"])) != (named["configuration"], int(named["head_seed"])):
        raise common.EntryRefusal(f"the heads payload is {payload['configuration']} seed {payload['seed']}, the job needs "
                                  f"{named['configuration']} seed {named['head_seed']}")
    scorer = heads.Scorer(payload)
    out = Path(spec["out"])
    sink = harvest.Sink(out / harvest.ROWS_FILE)
    made: list[Any] = []
    registered = cr.ConstrainedArmObserver

    def deciding(**options: Any) -> Any:
        if options.pop("scorer") is not None:  # the wrapped job has no heads payload of P2-03b
            raise RuntimeError("the wrapped job passed a scorer of its own")
        observer = learned.LearnedObserver(scorer=scorer, refuse=named["refuse"], sink=sink, **options)
        made.append(observer)
        return observer

    inner = {**spec, "arm": BASE_ARM,
             "revision": {**spec["revision"], "constrained": {**constrained, "arm": BASE_ARM}}}
    cr.ConstrainedArmObserver = deciding  # p2_03c_arm_job builds its observer through this name
    try:
        result = CEILING_RUN_JOB(inner)
    except BaseException:
        sink.close(keep=False)
        raise
    finally:
        cr.ConstrainedArmObserver = registered
    sink.close()
    if len(made) != 1:
        raise RuntimeError(f"expected one learned observer, found {len(made)}")
    body = common.load_json(out / JOB_FILE)
    all_refused = None
    if frozen_job is not None:
        frozen = common.load_json(frozen_job / JOB_FILE)
        if (frozen.get("arm"), frozen.get("front_end"), frozen.get("episode_id"), int(frozen.get("seed", -1))) != (
                "observe", spec["front_end"], spec["episode_id"], int(spec["seed"])):
            raise RuntimeError(f"{frozen_job} is not the frozen job of this house and seed")
        all_refused = {"frozen_job": str(frozen_job), "frozen_receipt_sha256": common.file_sha256(frozen_job / "receipt.json"),
                       "final_memory_identical": body["first_paper"]["final_memory_digest"]
                       == frozen["first_paper"]["final_memory_digest"],
                       "executed": dict(body["observer"]["summary"]["executed"])}
        if not all_refused["final_memory_identical"] or all_refused["executed"]:
            raise RuntimeError(f"integrity: a job that refuses every row does not end in the frozen job's memory: {all_refused}")
    block = {"configuration": named["configuration"], "head_seed": int(named["head_seed"]), "refuse": named["refuse"],
             "payload_sha256": named["payload_sha256"], "all_refused": all_refused}
    body.update({"arm": spec["arm"], "revision": spec["revision"], "learned": {**block, "round": named["round"],
                                                                                 "rows_of": BASE_ARM}})
    common.write_json(out / JOB_FILE, body)
    result["outputs"][JOB_FILE] = common.file_sha256(out / JOB_FILE)
    result["outputs"][harvest.ROWS_FILE] = common.file_sha256(out / harvest.ROWS_FILE)
    result["harvest"] = {"round": named["round"], "passes": sink.passes, "rows": sink.rows, "replay": None}
    result["learned"] = block
    return result


def main(argv: list[str] | None = None) -> int:
    ceiling_job.arm_job.run_job = run_job  # p2_03b_job.main writes the receipt around this job
    return ceiling_job.arm_job.main(argv)


if __name__ == "__main__":
    sys.exit(main())
