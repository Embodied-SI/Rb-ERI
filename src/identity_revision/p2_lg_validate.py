"""L-G on the validation set: the mechanism checks, gate and readings of the one validation read.

Registered in ``docs/reviews/2026-12-21_p2_sam2_lg_validation.md`` (user ruling of 2026-12-21, "登记 L-G 验证协议，
八项按推荐"; step 0 approved the same day).  L-G, R-G, O-G, the gate and the node reading are those of the P2-dev2
confirmation (``p2_lg_confirm``), unchanged; this module changes only what differs on validation:

- the set: the 43 SAM 2.1 validation episodes (``HOUSES``), none of them a P2-dev, P2-dev2, L-G training or
  selection house;
- the control (``control_check``): the observe jobs of step 0, one per house.  ``control_reproduced`` passes when every
  one of the 43 ends in the final memory of its P2-02 frozen job (``integrity.final_memory_identical`` of the job) and
  the frozen rows give the P2-02 house means of LOG-320 (``P2_02_FROZEN_MEANS``, IDF1 0.724 and node F1 0.523): equal
  within ``MEANS_TOLERANCE`` and equal when both are rounded to three decimals;
- the name of the pass: ``validated`` (the gate's ``confirmed``, decided on head seed 7 and memory seed 7);
- step 8 (``memory_seed_reading``): per S3-03 memory seed the gate and the node reading on the rows of that seed;
  ``stable over memory seeds`` when the gate holds for all five, else ``memory-seed-dependent``.  It does not change
  ``validated``.

The head-seed read of step 7 is ``p2_lg_confirm.seed_reading`` as it is.

Example: ``control_check({"<house>": True, ...}, rows)`` returns ``{"passed": True, "observe_jobs": 43,
"identical": 43, "means": {"idf1": {"value": 0.72428..., "p2_02": 0.72428..., ...}, ...}}``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from identity_revision import p2_gr_report as gr_report
from identity_revision import p2_lg_confirm as confirm

SCHEMA_VERSION = "p2-lg-validate-v1"
SET = "validation"
HOUSES = 43
ARMS = confirm.ARMS
CONTROL = confirm.CONTROL
SEED_ARMS = confirm.SEED_ARMS
MEMORY_SEED = 7
MEMORY_SEEDS = (7, 19, 31, 43, 59)
#: the P2-02 frozen house means on the 43 SAM 2.1 validation houses, seed 7 (LOG-320), as exported in
#: ``results/p2_02_error_budget_5d5da89.json`` (``bounds["validation/sam2"]["metrics"][<metric>]["frozen_mean"]``)
P2_02_FROZEN_MEANS = {"idf1": 0.7242845257595719, "node_f1": 0.5229350925616877}
P2_02_SOURCE = "results/p2_02_error_budget_5d5da89.json"
MEANS_TOLERANCE = 1e-9


class P2LgValidateError(ValueError):
    """Rows or job states that do not fit the registered reads."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2LgValidateError(code)


def control_check(identical: Mapping[str, bool | None], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``identical``: house -> ``integrity.final_memory_identical`` of its step-0 observe job (None when the job names
    no reference); ``rows``: rows of any arms, of which the ``frozen`` rows are read."""

    frozen = [row for row in rows if row["arm"] == CONTROL]
    means: dict[str, Any] = {}
    for metric, reference in P2_02_FROZEN_MEANS.items():
        values = [row["metrics"][metric] for row in frozen]
        defined = [float(v) for v in values if v is not None]
        value = sum(defined) / len(defined) if defined and len(defined) == len(values) else None
        same = (value is not None and abs(value - reference) <= MEANS_TOLERANCE
                and round(value, 3) == round(reference, 3))
        means[metric] = {"value": value, "p2_02": reference, "houses": len(values), "equal": same}
    count = sum(1 for flag in identical.values() if flag is True)
    passed = (len(identical) == HOUSES and count == HOUSES and len(frozen) == HOUSES
              and all(item["equal"] for item in means.values()))
    return {"passed": passed, "observe_jobs": len(identical), "identical": count, "means": means,
            "p2_02_source": P2_02_SOURCE, "tolerance": MEANS_TOLERANCE}


def mechanism_checks(*, houses_read: Sequence[str], houses_registered: Sequence[str], houses_kept_out: Sequence[str],
                     identical: Mapping[str, bool | None], rows: Sequence[Mapping[str, Any]], frozen_traces_done: int,
                     cache_summaries: Mapping[str, Sequence[Mapping[str, Any]]],
                     runs_done: Mapping[str, int]) -> dict[str, Any]:
    """The checks of Section 5 of the registration: those of ``p2_lg_confirm`` at 43 houses, with
    ``control_reproduced`` replaced by ``control_check``."""

    found = confirm.mechanism_checks(houses_read=houses_read, houses_registered=houses_registered,
                                     houses_kept_out=houses_kept_out, control_identical=None,
                                     frozen_traces_done=frozen_traces_done, cache_summaries=cache_summaries,
                                     runs_done=runs_done, houses=HOUSES)
    checks = dict(found["checks"])
    checks["control_reproduced"] = control_check(identical, rows)
    return {"checks": checks, "passed": all(item["passed"] for item in checks.values())}


def evaluate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``p2_lg_confirm.evaluate`` on the validation rows; the gate's pass is named ``validated``."""

    out = confirm.evaluate(rows)
    out["schema_version"] = SCHEMA_VERSION
    out["gate"]["validated"] = out["gate"]["confirmed"]
    return out


def memory_seed_reading(rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Step 8: ``rows_by_seed`` maps each of the five memory seeds to the rows of frozen, R-G, O-G and L-G run with
    that seed's memory.  The rows are read with their seed set to 7, since ``p2_gr_report`` reads one seed at a time."""

    _require(sorted(int(seed) for seed in rows_by_seed) == sorted(MEMORY_SEEDS), "memory_seeds_differ")
    gates, nodes = {}, {}
    for seed, rows in sorted(rows_by_seed.items()):
        _require(all(int(row["seed"]) == int(seed) for row in rows), f"row_of_another_memory_seed:{seed}")
        _require({str(row["arm"]) for row in rows} == set(ARMS), f"arms_differ:{seed}")
        relabelled = [{**row, "seed": gr_report.SEED} for row in rows]
        gates[int(seed)] = confirm.gate(relabelled)
        nodes[int(seed)] = confirm.node_reading(relabelled)
    held = [seed for seed, item in gates.items() if item["confirmed"]]
    return {"memory_seeds": list(MEMORY_SEEDS), "gates": gates, "node_readings": nodes, "gate_holds": held,
            "reading": "stable over memory seeds" if len(held) == len(gates) else "memory-seed-dependent"}


__all__ = ["ARMS", "CONTROL", "HOUSES", "MEANS_TOLERANCE", "MEMORY_SEED", "MEMORY_SEEDS", "P2LgValidateError",
           "P2_02_FROZEN_MEANS", "P2_02_SOURCE", "SCHEMA_VERSION", "SEED_ARMS", "SET", "control_check", "evaluate",
           "mechanism_checks", "memory_seed_reading"]
