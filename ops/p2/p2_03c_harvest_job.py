#!/usr/bin/env python3
"""P2-S3 for constrained repair: one harvest job of round r0, the T-CR job with the feature writer.

Started by ``p2_03c_s3.py harvest`` (round ``r0``) and by ``p2_03c_s3_validate.py t-cr`` (round ``val``: the public
ceiling T-CR of item S6, no reference job) as
``python -X utf8 ops/p2/p2_03c_harvest_job.py --spec <job dir>/job_spec.json``.
Planned: reviewed by the user before any run (D-059).  Ruling of 2026-12-10, items S2 and S9.

The spec is the spec of a T-CR ceiling job (``p2_03c_arm_job.py``) with one more key::

  "harvest": {"round": "r0" | "val", "reference_job": "<out>/jobs/p2_03c_2/<front>/p2_dev2/<episode>/s7/T_CR-b" | null}

The job is that ceiling job with one run-time replacement made in this process: the observer it builds is
``p2_03c_harvest.HarvestObserver``, which seals the columns of head set CR on every row and streams the sealed
passes to ``cr_rows.jsonl.gz``.  No file of P2-03b, of P2-03c-2 or of the frozen worktree changes.

After the run:

- the job fails unless exactly one harvest observer was made;
- with a ``reference_job`` (a P2-dev2 house) the job fails unless it is the stored T-CR job: final memory,
  accepted and executed candidates of every tick and pass, analysis and observer summary
  (``p2_03c_harvest.compare``);
- the receipt names ``cr_rows.jsonl.gz`` among the outputs and adds ``harvest`` (round, passes, rows, the replay
  check).

Example receipt (abridged)::

  {"job_id": "p2_03c_s3_r0/sam2/train/procthor10k-0.1.2-train-00232/s7/T_CR-b", "status": "succeeded",
   "peak_rss_mib": 2150.4, "outputs": {"p2_job.json": "<sha256>", "cr_rows.jsonl.gz": "<sha256>", ...},
   "harvest": {"round": "r0", "passes": 310, "rows": 773865,
               "replay": {"passed": true, "identical": {"final_memory": true, "decisions": true, "analysis": true,
                                                        "summary": true}, "repair_ticks": 282}}}
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job as base  # noqa: E402  (frozen_paths)
import p2_03c_arm_job as ceiling_job  # noqa: E402  (run_job: the T-CR job this one wraps)

READER = "p2_03c_harvest_job"
ROUNDS = ("r0", "val")
CEILING_RUN_JOB = ceiling_job.run_job
STORED_FILES = ("p2_job.json", "decisions.json.gz")


def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    frozen_root = Path(spec["frozen_root"]).resolve()
    base.frozen_paths(frozen_root)  # the worktree's vsmt first, as the wrapped jobs order it
    import p2_common as common  # noqa: E402

    from identity_revision import p2_03c_arms as cr
    from identity_revision import p2_03c_harvest as harvest

    named = dict(spec.get("harvest") or {})
    if named.get("round") not in ROUNDS or spec["arm"] != "T_CR" or set(named) != {"round", "reference_job"}:
        raise common.EntryRefusal(f"not a harvest job of {ROUNDS}: arm {spec['arm']}, harvest {named}")
    reference = None if named["reference_job"] is None else Path(named["reference_job"])
    if reference is not None:
        common.refuse_paths([str(reference)], reader=READER)
        missing = [name for name in STORED_FILES if not (reference / name).is_file()]
        if missing:
            raise common.EntryRefusal(f"the stored T-CR job {reference} lacks {missing}")
    out = Path(spec["out"])
    sink = harvest.Sink(out / harvest.ROWS_FILE)
    made: list[Any] = []
    registered = cr.ConstrainedArmObserver

    def harvesting(**options: Any) -> Any:
        observer = harvest.HarvestObserver(sink=sink, **options)
        made.append(observer)
        return observer

    cr.ConstrainedArmObserver = harvesting  # p2_03c_arm_job builds its observer through this name
    try:
        result = CEILING_RUN_JOB(spec)
    except BaseException:
        sink.close(keep=False)
        raise
    finally:
        cr.ConstrainedArmObserver = registered
    sink.close()
    if len(made) != 1:
        raise RuntimeError(f"expected one harvest observer, found {len(made)}")
    replay = None
    if reference is not None:
        replay = harvest.compare(common.load_json(out / STORED_FILES[0]), common.load_json_gz(out / STORED_FILES[1]),
                                 common.load_json(reference / STORED_FILES[0]), common.load_json_gz(reference / STORED_FILES[1]))
        replay["reference_job"] = str(reference)
        replay["reference_receipt_sha256"] = common.file_sha256(reference / "receipt.json")
        if not replay["passed"]:
            raise RuntimeError(f"the harvest job is not the stored T-CR job: {replay}")
    result["outputs"][harvest.ROWS_FILE] = common.file_sha256(out / harvest.ROWS_FILE)
    result["harvest"] = {"round": named["round"], "passes": sink.passes, "rows": sink.rows, "replay": replay}
    return result


def main(argv: list[str] | None = None) -> int:
    ceiling_job.arm_job.run_job = run_job  # p2_03b_job.main writes the receipt around this job
    return ceiling_job.arm_job.main(argv)


if __name__ == "__main__":
    sys.exit(main())
