"""P2-S3 for constrained repair (CR): the validation rules R-A and R-B1 and the claim they allow.

Registered in docs/DECISIONS.md, "Ruling on 2026-12-10: P2-S3 supplement of P2-03b-P for the learned CR heads"
(items S6 and S7).  Planned: reviewed by the user before any validation file is read (D-059).

Rows.  One per job, as ``p2_03b_report.job_row`` builds it, with the arm named as below; 43 validation houses, memory
seeds 7, 19, 31, 43, 59, every arm at every seed::

    frozen    the frozen memory (an ``observe`` job that executes nothing)
    CR        head set CR of head seed s decides, memory seed s
    CR_noFG   CR with every F and G row refused (reported, in no rule)
    T_CR      the teacher decides on the same rows (public ceiling)
    OG        the oracle bound under the ``archived`` rule with initialisation (b)

Statistic, imported, not copied: ``p2_03b_report.seeded_comparison``, i.e. ``lean_teacher.gate_metric`` (two-level
house and seed bootstrap with 82-1, 10,000 draws, seed 20261205, one-sided 95 %) with one exclusion list per metric
over every run of the five arms (ruling 102-3).

Rules, in this order (item S7):

- R-A.  IDF1, CR - frozen: ``gate_metric`` passed (two-level lower bound above 0 and 82-1) and the mean advantage
  at least half of the mean advantage of T_CR - frozen.  Guards: node F1, CR - frozen, two-level lower bound above
  -0.02; B-cubed recall, CR - T_CR, two-level lower bound above -0.02.
- R-B1, read only if R-A passes (P2-03b-P item 12 with OG under ``archived``).  IDF1, CR - frozen: ``gate_metric``
  passed and the mean advantage at least half of the mean advantage of OG - frozen.  Node F1, CR - frozen,
  two-level lower bound above -0.02.

82-1 holds in the favourable direction only, so it gates the two IDF1 items and is reported for the guards (as
``p2_03b_report`` reads R-B1).

Example::

    evaluate(rows)
    -> {"houses": 43, "seeds": [7, 19, 31, 43, 59],
        "bounds": {"T_CR": {"mean_advantage": 0.084, ...}, "OG": {"mean_advantage": 0.21, ...}},
        "r_a": {"criteria": [{"name": "R-A IDF1", "needed_point": 0.042, "gate": {"mean_advantage": 0.051, ...},
                              "passed": True}, ...], "passed": True},
        "r_b1": {"criteria": [{"name": "R-B1 IDF1", "needed_point": 0.105, "passed": False}, ...],
                 "evaluated": True, "passed": False},
        "claim": {"r_a": "pass", "r_b1": "fail", "allowed": "The heads keep at least half of what the public ..."},
        "shares": {"of_T_CR": 0.61, "of_OG": 0.24}, "reported": {"idf1": {"CR-frozen": {...}, ...}, ...}}
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from identity_revision import p2_03b_report as report

SCHEMA_VERSION = "p2-03c-validation-v1"
ARMS = ("frozen", "CR", "CR_noFG", "T_CR", "OG")
SEEDS = tuple(report.SEEDS)
HOUSES = 43
SHARE = 0.5
GUARD_LOWER_BOUND = -0.02
R_A = ({"name": "R-A IDF1", "metric": "idf1", "arm": "CR", "control": "frozen", "kind": "superiority",
        "share": SHARE, "share_of": "T_CR"},
       {"name": "R-A node F1", "metric": "node_f1", "arm": "CR", "control": "frozen", "kind": "non_inferiority",
        "lower_bound_above": GUARD_LOWER_BOUND},
       {"name": "R-A B3 recall", "metric": "b3_recall", "arm": "CR", "control": "T_CR", "kind": "non_inferiority",
        "lower_bound_above": GUARD_LOWER_BOUND})
R_B1 = ({"name": "R-B1 IDF1", "metric": "idf1", "arm": "CR", "control": "frozen", "kind": "superiority",
         "share": SHARE, "share_of": "OG"},
        {"name": "R-B1 node F1", "metric": "node_f1", "arm": "CR", "control": "frozen", "kind": "non_inferiority",
         "lower_bound_above": GUARD_LOWER_BOUND})
#: The bounds the two IDF1 items are measured against: the mean advantage of each over frozen.
BOUNDS = ("T_CR", "OG")
REPORTED = (("CR", "frozen"), ("CR", "T_CR"), ("CR", "OG"), ("CR_noFG", "frozen"), ("CR", "CR_noFG"),
            ("T_CR", "frozen"), ("OG", "frozen"), ("T_CR", "OG"))
#: (R-A, R-B1) -> the claim allowed for the front end (the table of item S7).
CLAIMS = {
    "pass|pass": "Learned SPLIT and MERGE recover at least half of the oracle bound",
    "pass|fail": "The heads keep at least half of what the public candidates allow; the share of the oracle bound is "
                 "reported and the half-of-oracle line is reported as not met",
    "fail|not_read": "Negative result for the learned arm; the ceilings T-CR and OG are reported",
}


class P2ValidationError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ValidationError(code)


def protocol_constants() -> dict[str, Any]:
    """The registered constants, as ``configs/p2/p2_03c_heads.json`` must state them under ``validation``."""

    return {"schema_version": SCHEMA_VERSION, "arms": list(ARMS), "seeds": list(SEEDS), "houses": HOUSES,
            "bootstrap": dict(report.BOOTSTRAP), "r_a": [dict(spec) for spec in R_A], "r_b1": [dict(spec) for spec in R_B1],
            "reported": [list(pair) for pair in REPORTED], "claims": dict(CLAIMS)}


def validate_protocol(config: Mapping[str, Any]) -> None:
    block = config.get("validation") or {}
    differing = sorted(key for key, value in protocol_constants().items() if block.get(key) != value)
    _require(not differing, "p2_03c_validation_config_differs:" + ",".join(differing))


def _criterion(rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any], bounds: Mapping[str, Mapping[str, Any]]
               ) -> dict[str, Any]:
    gate = report.seeded_comparison(rows, metric=spec["metric"], arm=spec["arm"], control=spec["control"], arms=ARMS)
    lower = gate.get("lower_bound_two_level")
    if spec["kind"] == "non_inferiority":
        passed = bool(gate.get("evaluable") and lower is not None and lower > spec["lower_bound_above"])
        return {**spec, "gate": gate, "passed": passed}
    bound = bounds[spec["share_of"]]
    _require(bool(bound.get("evaluable")), f"bound_not_evaluable:{spec['share_of']}")
    needed = float(spec["share"]) * float(bound["mean_advantage"])
    point = gate.get("mean_advantage")
    passed = bool(gate.get("passed") and point is not None and point >= needed - 1e-12)
    return {**spec, "gate": gate, "needed_point": needed, "passed": passed}


def evaluate(rows: Sequence[Mapping[str, Any]], *, expected_houses: int = HOUSES) -> dict[str, Any]:
    """R-A, then R-B1 when R-A passes, the claim of item S7 and the reported comparisons, on the validation rows of
    one front end.  Every arm of ``ARMS`` must be present at every house and seed."""

    houses = sorted({str(row["episode_id"]) for row in rows})
    _require(len(houses) == int(expected_houses), f"houses_{len(houses)}_not_{expected_houses}")
    present = {str(row["arm"]) for row in rows}
    _require(present == set(ARMS), f"arms_differ:{','.join(sorted(present))}")
    bounds = {name: report.seeded_comparison(rows, metric="idf1", arm=name, control="frozen", arms=ARMS) for name in BOUNDS}
    r_a = [_criterion(rows, spec, bounds) for spec in R_A]
    a_passed = all(item["passed"] for item in r_a)
    r_b1 = [_criterion(rows, spec, bounds) for spec in R_B1] if a_passed else []
    b_passed = bool(a_passed and all(item["passed"] for item in r_b1))
    read = ("pass", "pass" if b_passed else "fail") if a_passed else ("fail", "not_read")
    reported: dict[str, dict[str, Any]] = {}
    for metric in report.METRICS:
        for arm, control in REPORTED:
            reported.setdefault(metric, {})[f"{arm}-{control}"] = report.seeded_comparison(
                rows, metric=metric, arm=arm, control=control, arms=ARMS)
    learned = reported["idf1"]["CR-frozen"]
    shares = {}
    for name in BOUNDS:  # the share of each bound the learned arm keeps; None when the bound is not above frozen
        bound = bounds[name]
        usable = bound.get("evaluable") and learned.get("evaluable") and float(bound["mean_advantage"]) > 0.0
        shares[f"of_{name}"] = float(learned["mean_advantage"]) / float(bound["mean_advantage"]) if usable else None
    return {"schema_version": SCHEMA_VERSION, "bootstrap": dict(report.BOOTSTRAP), "houses": len(houses), "seeds": list(SEEDS),
            "arms": list(ARMS), "bounds": bounds,
            "r_a": {"criteria": r_a, "passed": a_passed},
            "r_b1": {"criteria": r_b1, "evaluated": a_passed, "passed": b_passed},
            "claim": {"r_a": read[0], "r_b1": read[1], "allowed": CLAIMS["|".join(read)]},
            "shares": shares, "reported": reported,
            "rule": "fixed sequence: R-A, then R-B1 only if R-A passes; the IDF1 items need gate_metric passed (two-level "
                    "lower bound above 0 and 82-1) and the registered share of their bound; the guards need a two-level "
                    "lower bound above -0.02"}


__all__ = ["ARMS", "BOUNDS", "CLAIMS", "GUARD_LOWER_BOUND", "HOUSES", "P2ValidationError", "REPORTED", "R_A", "R_B1",
           "SCHEMA_VERSION", "SEEDS", "SHARE", "evaluate", "protocol_constants", "validate_protocol"]
