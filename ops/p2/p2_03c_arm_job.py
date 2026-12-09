#!/usr/bin/env python3
"""P2-03c-2: one job of a constrained ceiling, T-P or T-CR (``identity_revision.p2_03c_arms``).

Started by ``p2_03c.py ceilings --arm T_P|T_CR`` as
``python -X utf8 ops/p2/p2_03c_arm_job.py --spec <job dir>/job_spec.json``.  Planned: reviewed by the user before
any run (D-059).

The spec is a ``p2_03b.arm_job`` spec whose ``arm`` is ``T_P`` or ``T_CR`` and whose ``revision`` is
``{"variant": "archived", "constrained": {"arm": "T_CR", "families": ["F", "G"]}}``.  The job is the job of
``p2_03b_job.py`` (path order, one thread per process, clean frozen worktree, D-225-P read boundary, side-file
seal, the frozen node audit with ``lean_evaluation.EpisodeTeacher`` replaced, the same output files and receipt)
with two run-time replacements made in this process before it starts; no file of P2-03b or of the frozen worktree
changes:

- ``lean_memory._dedup_pair_candidates`` of the frozen worktree is wrapped by the ``veto`` filter
  (``p2_03c_constraints.install_dedup_veto``);
- ``p2_03b_revision.observer``, the factory ``p2_03b_job.run_job`` calls for a spec that names a revision, returns
  the ``ConstrainedArmObserver`` of the spec.

After the run the job fails unless exactly one constrained observer was made and the filter is still the function
the frozen module calls.  The receipt adds ``constrained`` (arm, families, the filter's counts).

Example ``p2_job.json`` (abridged; the rest is a P2-03b arm job)::

  {"job_id": "p2_03c_2/instance/p2_dev2/procthor10k-0.1.2-train-00921/s7/T_CR-b", "arm": "T_CR",
   "revision": {"variant": "archived", "constrained": {"arm": "T_CR", "families": ["F", "G"]}},
   "observer": {"summary": {"constrained_arm": "T_CR", "families": ["F", "G"], "persistence": "veto",
     "first_pass": {"registered": {"split": {"rows": 310, "positive": 120, "executed": 61}, "merge": {...}},
                    "F": {"split": {"rows": 912, "positive": 301, "executed": 240}}, "G": {...}},
     "links": {"live": 211, "written": 260, "inherited": 95, "removed_by_merge": 12, "removed_by_dedup": 3},
     "veto": {"vetoed_candidates": 4020, "vetoed_passing": 3810},
     "splits_per_lineage": {"lineages": 180, "splits": 301, "max": 6, "histogram": {"1": 120, ...}}}}}
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import p2_02_job as base  # noqa: E402  (frozen_paths)
import p2_03b_job as arm_job  # noqa: E402  (run_job, main: the job this one wraps)

READER = "p2_03c_arm_job"
REGISTERED_RUN_JOB = arm_job.run_job


def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    frozen_root = Path(spec["frozen_root"]).resolve()
    base.frozen_paths(frozen_root)  # the worktree's vsmt first, as p2_03b_job orders it (repeating it changes nothing)
    import p2_common as common  # noqa: E402

    from identity_revision import p2_03b_revision as revision
    from identity_revision import p2_03c_arms as cr
    from identity_revision import p2_03c_constraints as constraints
    from vsmt import lean_memory as lm

    named = dict((spec.get("revision") or {}).get("constrained") or {})
    arm, families = named.get("arm"), tuple(named.get("families") or ())
    if (arm not in cr.ARMS or families not in cr.ARMS[arm] or spec["arm"] != arm
            or spec["revision"].get("variant") != cr.CLOSURE or spec.get("heads_payload") or spec["reading"]
            or not spec["label_rows"] or spec["types"] is not None or not spec.get("side_file")):
        raise common.EntryRefusal(f"not a constrained ceiling job: arm {spec['arm']}, revision {spec.get('revision')}")
    if not str(Path(lm.__file__).resolve()).startswith(str(frozen_root)):
        raise common.EntryRefusal(f"lean_memory was loaded from {lm.__file__}, not from the frozen worktree")
    slot = constraints.install_dedup_veto(lm)
    made: list[Any] = []

    def constrained_observer(revision_spec: dict[str, Any], **options: Any) -> Any:
        if revision_spec != spec["revision"] or options.pop("arm") != arm:
            raise RuntimeError(f"the job asked for another observer: {revision_spec}")
        observer = cr.ConstrainedArmObserver(arm=arm, families=families, veto_slot=slot, **options)
        made.append(observer)
        return observer

    revision.observer = constrained_observer
    result = REGISTERED_RUN_JOB(spec)
    if len(made) != 1 or made[0].links is not slot["links"]:
        raise RuntimeError(f"expected one constrained observer holding the filter's links, found {len(made)}")
    if getattr(lm._dedup_pair_candidates, "p2_veto", None) is not slot:
        raise RuntimeError("the deduplication filter was replaced during the run")
    result["constrained"] = {"arm": arm, "families": list(families), "persistence": constraints.PERSISTENCE,
                             "veto": {name: int(slot["counts"][name]) for name in ("vetoed_candidates", "vetoed_passing")}}
    return result


def main(argv: list[str] | None = None) -> int:
    arm_job.run_job = run_job  # p2_03b_job.main writes the receipt around this job
    return arm_job.main(argv)


if __name__ == "__main__":
    sys.exit(main())
