#!/usr/bin/env python3
"""Exploration for P2-S3: one T-CR ceiling job in which a MERGE row may pair two records that share a frame.

Registered in docs/DECISIONS.md, "Exploration on 2026-12-14: the MERGE symptom on same-frame pairs, one house".
Asked for by the user on 2026-12-14; it is not a registered reading, moves no registered line and its code has
not had the review of D-059.

Started as ``python -X utf8 p2_03c_s3_together_trial_job.py --entry-dir <run worktree>/ops/p2 --spec <job
dir>/job_spec.json``.  The spec is the spec of a T-CR ceiling job (``p2_03c_arm_job.py``) with one more key::

  "trial": {"rule": "registered" | "together_near" | "together"}

The job is that ceiling job with one run-time replacement made in this process:
``p2_02_oracle.merge_symptoms``, the public rule that decides which pairs of records get a MERGE row
(``p2_03b_candidates.generate``).  No file of P2-02, P2-03b, P2-03c or of the frozen worktree changes.

=================  ===================================================================================
rule               a pair with descriptor-mean cosine >= 0.6 gets a MERGE row if
=================  ===================================================================================
``registered``     ``never_together`` (no common frame, centroids within 1.0 m) or ``reborn``: the
                   rule as it is.  The job must end in the stored T-CR job's memory.
``together_near``  the same, or ``together``: a common frame and centroids within 1.0 m.
``together``       the same, or ``together``: a common frame, at any distance (as ``reborn``).
=================  ===================================================================================

Everything else is T-CR: the teacher labels every sealed row, every positive row is accepted, MERGE rows are
executed by cosine, greedily and one to one per tick.

Example.  A sofa is masked as a seat and a back in every frame.  The frozen memory binds the seat to record a
and gives birth to record b for the back.  Both hold evidence of that frame, so ``never_together`` never fires
and T-CR offers no row.  Under ``together`` the pair is offered at the next repair tick, the teacher labels it
positive (both records' strict majority is the sofa) and b folds into a.  In the following frame the front end
again gives two masks and the memory binds one of them to a; what happens to the other one is what the trial
reads (``journal`` and ``analysis`` of the job).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

RULES = ("registered", "together_near", "together")
SYMPTOM = "together"


def relaxed_rule(oracle: Any, rule: str) -> Any:
    """``merge_symptoms`` of ``rule`` built on the registered one of module ``oracle``."""

    registered = oracle.merge_symptoms
    cosine_min = oracle.OG_SYMPTOMS["merge_cosine_min"]
    centroid_max = oracle.OG_SYMPTOMS["merge_centroid_max_m"]

    def merge_symptoms(a: Any, b: Any) -> list[str]:
        found = list(registered(a, b))
        if oracle.cosine_similarity(a["descriptor_mean"], b["descriptor_mean"]) < cosine_min:
            return found
        frames = {str(item["frame_digest"]) for item in a["evidence"]}
        if not frames & {str(item["frame_digest"]) for item in b["evidence"]}:
            return found
        if rule == "together" or oracle.centroid_distance(a, b) <= centroid_max:
            found.append(SYMPTOM)
        return found

    return merge_symptoms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry-dir", required=True, help="ops/p2 of the worktree whose registered code runs")
    known, rest = parser.parse_known_args(argv)
    sys.path.insert(0, known.entry_dir)
    import p2_02_job as base
    import p2_03c_arm_job as ceiling_job

    ceiling_run_job = ceiling_job.run_job
    counts = {"pairs_with_symptom": 0}

    def run_job(spec: dict[str, Any]) -> dict[str, Any]:
        base.frozen_paths(Path(spec["frozen_root"]).resolve())  # the worktree's vsmt first, as the wrapped jobs order it
        import p2_common as common
        from identity_revision import p2_02_oracle as oracle

        rule = dict(spec.get("trial") or {}).get("rule")
        if rule not in RULES or spec["arm"] != "T_CR" or spec["split"] != "train":
            raise common.EntryRefusal(f"not a trial job: arm {spec['arm']}, split {spec['split']}, trial {spec.get('trial')}")
        registered = oracle.merge_symptoms
        if rule != "registered":
            relaxed = relaxed_rule(oracle, rule)

            def counted(a: Any, b: Any) -> list[str]:
                found = relaxed(a, b)
                counts["pairs_with_symptom"] += int(SYMPTOM in found)
                return found

            oracle.merge_symptoms = counted
        try:
            result = ceiling_run_job(spec)
        finally:
            oracle.merge_symptoms = registered
        result["trial"] = {"rule": rule, "calls_with_symptom": counts["pairs_with_symptom"]}
        return result

    ceiling_job.arm_job.run_job = run_job  # p2_03b_job.main writes the receipt around this job
    return ceiling_job.arm_job.main(rest)


if __name__ == "__main__":
    sys.exit(main())
