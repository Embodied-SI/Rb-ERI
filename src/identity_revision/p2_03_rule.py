"""P2-03a (D-225-P3 item 7): rule A1 and A2 and the reported comparisons, on merged validation rows.

Registered text: validation, 43 episodes, 5 seeds; two-level house x seed bootstrap with 82-1, 10,000 draws, seed
20261205, one-sided 95 %.  P2-03a passes if
- A1: expanded-scope node F1, MS - frozen, lower bound > 0;
- A2: frozen-scope node F1, MS - frozen, lower bound > -0.02;
- reported, not gating: IDF1, IdC, HC, MRR, FRR per scope, MS - MS-F on A1 and A2, and the small-only entities.

The statistics are the frozen first-paper gate functions (``lean_teacher.exclusion_over_runs``, ``gate_metric``:
two-level resampling of houses and seeds, paired by seed, and the 82-1 seed-stability condition), imported, not
copied.  One validation episode is one house.  Choices the registered text leaves open, fixed here before any run:
- A1 passes when the two-level lower bound is > 0 and 82-1 holds (``gate_metric``'s ``passed``, as the first paper's
  main gate);
- A2 passes when the two-level lower bound is > -0.02.  82-1 is defined in the favourable direction and does not
  apply to a non-inferiority margin, so it is reported for A2 and does not gate it;
- one exclusion list per metric and scope over every run of the three arms (MS, MS-F, frozen, five seeds each); a house
  where the metric is undefined in any of them is excluded for every comparison of that metric and scope.

Rows (one per audited job, ``ops/p2/p2_03a.py report`` builds them)::

    {"arm": "MS", "scope": "expanded", "episode_id": "procthor10k-0.1.2-train-00269", "seed": 7,
     "metrics": {"node_f1": 0.861, "identity_continuity": 0.2, "missing_residual_rate": 0.1, "false_retract_rate": 0.03,
                 "retrieval_success": 0.5, "idf1": 0.81, "b3_precision": 0.93, "b3_recall": 0.77, "hc10": 0.3,
                 "hc_end": 0.35, "small_only_entities": 14}}
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-03a-rule-v1"
ARMS = ("MS", "MS-F", "frozen")
SCOPES = ("frozen", "expanded")
SEEDS = (7, 19, 31, 43, 59)
BOOTSTRAP = {"iterations": 10000, "seed": 20261205, "confidence_one_sided": 0.95}
#: metric -> direction (higher or lower is better)
METRICS = {"node_f1": "higher", "idf1": "higher", "b3_precision": "higher", "b3_recall": "higher",
           "identity_continuity": "higher", "hc10": "higher", "hc_end": "higher", "missing_residual_rate": "lower",
           "false_retract_rate": "lower", "retrieval_success": "higher", "small_only_entities": "higher"}
CRITERIA = (
    {"name": "A1", "metric": "node_f1", "scope": "expanded", "arm": "MS", "control": "frozen", "lower_bound_above": 0.0,
     "needs_82_1": True},
    {"name": "A2", "metric": "node_f1", "scope": "frozen", "arm": "MS", "control": "frozen", "lower_bound_above": -0.02,
     "needs_82_1": False},
)
REPORTED_COMPARISONS = (("MS", "frozen"), ("MS", "MS-F"), ("MS-F", "frozen"))


class P2RuleError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2RuleError(code)


def per_house_table(rows: Sequence[Mapping[str, Any]], *, metric: str, scope: str) -> dict[str, dict[str, Any]]:
    """``{house: {"MS:7": value, ..., "frozen:59": value}}`` for one metric and scope (``lt.run_key`` names)."""

    _require(metric in METRICS and scope in SCOPES, f"metric_or_scope_unknown:{metric}:{scope}")
    table: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["scope"] != scope:
            continue
        _require(row["arm"] in ARMS and int(row["seed"]) in SEEDS, f"row_arm_or_seed_unknown:{row['arm']}:{row['seed']}")
        key = lt.run_key(str(row["arm"]), int(row["seed"]))
        slot = table.setdefault(str(row["episode_id"]), {})
        _require(key not in slot, f"row_duplicate:{row['episode_id']}:{key}:{scope}")
        slot[key] = row["metrics"].get(metric)
    return table


def all_runs() -> list[str]:
    return [lt.run_key(arm, seed) for arm in ARMS for seed in SEEDS]


def comparison(table: Mapping[str, Mapping[str, Any]], *, metric: str, arm: str, control: str,
               excluded: Sequence[str]) -> dict[str, Any]:
    """``lt.gate_metric`` of ``arm`` against ``control`` (both seeded, paired by seed) under the registered bootstrap."""

    return lt.gate_metric(table, direction=METRICS[metric], arm=arm, control=control, excluded_houses=excluded,
                          seed=BOOTSTRAP["seed"], seeds=SEEDS, control_seeded=True, iterations=BOOTSTRAP["iterations"],
                          confidence=BOOTSTRAP["confidence_one_sided"])


def evaluate(rows: Sequence[Mapping[str, Any]], *, expected_houses: int) -> dict[str, Any]:
    """A1, A2 and the reported comparisons.  Every (arm, scope, house, seed) must be present exactly once.

    Returns ``{"criteria": [...], "passed": bool, "reported": {scope: {metric: {"MS-frozen": gate, ...}}},
    "exclusions": {scope: {metric: [houses]}}}``.
    """

    houses = sorted({str(row["episode_id"]) for row in rows})
    _require(len(houses) == int(expected_houses), f"houses_{len(houses)}_not_{expected_houses}")
    runs = all_runs()
    exclusions: dict[str, dict[str, list[str]]] = {}
    tables: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for scope in SCOPES:
        for metric in METRICS:
            table = per_house_table(rows, metric=metric, scope=scope)
            _require(sorted(table) == houses, f"scope_{scope}_does_not_cover_every_house")
            for house in houses:
                missing = sorted(set(runs) - set(table[house]))
                _require(not missing, f"runs_missing:{scope}:{house}:{missing[:3]}")
            tables[(scope, metric)] = table
            exclusions.setdefault(scope, {})[metric] = lt.exclusion_over_runs(table, runs=runs)
    criteria = []
    for spec in CRITERIA:
        gate = comparison(tables[(spec["scope"], spec["metric"])], metric=spec["metric"], arm=spec["arm"],
                          control=spec["control"], excluded=exclusions[spec["scope"]][spec["metric"]])
        lower = gate.get("lower_bound_two_level")
        passed = bool(gate.get("evaluable") and lower is not None and lower > spec["lower_bound_above"]
                      and (gate.get("stable_82_1") or not spec["needs_82_1"]))
        criteria.append({**spec, "gate": gate, "passed": passed})
    reported: dict[str, dict[str, dict[str, Any]]] = {}
    for scope in SCOPES:
        for metric in METRICS:
            for arm, control in REPORTED_COMPARISONS:
                reported.setdefault(scope, {}).setdefault(metric, {})[f"{arm}-{control}"] = comparison(
                    tables[(scope, metric)], metric=metric, arm=arm, control=control, excluded=exclusions[scope][metric])
    return {"schema_version": SCHEMA_VERSION, "bootstrap": dict(BOOTSTRAP), "houses": len(houses), "seeds": list(SEEDS),
            "criteria": criteria, "passed": all(c["passed"] for c in criteria), "reported": reported,
            "exclusions": exclusions,
            "rule": "P2-03a passes if A1 and A2 hold (D-225-P3 item 7); A1 also needs 82-1, A2 does not"}


__all__ = ["ARMS", "BOOTSTRAP", "CRITERIA", "METRICS", "P2RuleError", "SCHEMA_VERSION", "SCOPES", "SEEDS", "all_runs",
           "comparison", "evaluate", "per_house_table"]
