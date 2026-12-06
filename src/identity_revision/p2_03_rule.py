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
#: Where a row's metrics come from in one audit job's ``p2_job.json``: the first-paper report of the job's own scope
#: (``first_paper.report[block][field]``) and the P2 diagnostics of that scope (``diagnostics[scope].analysis``).
FIRST_PAPER_FIELDS = {"node_f1": ("node_prf1", "node_f1"), "identity_continuity": ("identity_continuity", "identity_continuity"),
                      "missing_residual_rate": ("missing_residual_rate", "missing_residual_rate"),
                      "false_retract_rate": ("false_retract_rate", "false_retract_rate"),
                      "retrieval_success": ("retrieval_success", "retrieval_success")}
P2_FIELDS = {"idf1": ("idf1", "idf1"), "b3_precision": ("b_cubed", "precision"), "b3_recall": ("b_cubed", "recall"),
             "hc10": ("history_continuity", "hc10"), "hc_end": ("history_continuity", "hc_end")}


class P2RuleError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2RuleError(code)


def rule_row(job: Mapping[str, Any]) -> dict[str, Any]:
    """The rule row of one audit job (``ops/p2/p2_03_job.py``, kind audit): its scope's metrics, ``None`` when undefined.

    Example: a job with ``scope`` "expanded" gives ``{"arm": "MS", "scope": "expanded", "episode_id": ..., "seed": 7,
    "metrics": {"node_f1": report["node_prf1"]["node_f1"], ..., "idf1": diagnostics["expanded"]["analysis"]["idf1"]["idf1"],
    ..., "small_only_entities": 14}, "final_memory_digest": ..., "trajectory_sha256": ...}``.
    """

    report = job["first_paper"]["report"]
    analysis = job["diagnostics"][job["scope"]]["analysis"]
    metrics: dict[str, Any] = {name: (report.get(block) or {}).get(field) for name, (block, field) in FIRST_PAPER_FIELDS.items()}
    metrics.update({name: (analysis.get(block) or {}).get(field) for name, (block, field) in P2_FIELDS.items()})
    small = job["diagnostics"].get("small_only_entities")
    metrics["small_only_entities"] = None if small is None else int(small["small_only_total"])
    _require(set(metrics) == set(METRICS), "row_metrics_differ_from_the_registered_list")
    return {"arm": str(job["arm"]), "scope": str(job["scope"]), "episode_id": str(job["episode_id"]), "seed": int(job["seed"]),
            "metrics": metrics, "final_memory_digest": job["first_paper"]["final_memory_digest"],
            "trajectory_sha256": job["first_paper"]["trajectory_sha256"]}


def scope_consistency(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The scope changes no decision: both scopes of one (arm, episode, seed) end in the same memory and trajectory."""

    runs: dict[tuple[str, str, int], dict[str, tuple[str, str]]] = {}
    for row in rows:
        key = (str(row["arm"]), str(row["episode_id"]), int(row["seed"]))
        runs.setdefault(key, {})[str(row["scope"])] = (str(row["final_memory_digest"]), str(row["trajectory_sha256"]))
    incomplete = sorted(f"{a}:{e}:{s}" for (a, e, s), scopes in runs.items() if set(scopes) != set(SCOPES))
    differing = sorted(f"{a}:{e}:{s}" for (a, e, s), scopes in runs.items()
                       if set(scopes) == set(SCOPES) and len(set(scopes.values())) != 1)
    return {"runs": len(runs), "incomplete": incomplete, "differing": differing,
            "identical": not incomplete and not differing}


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


__all__ = ["ARMS", "BOOTSTRAP", "CRITERIA", "FIRST_PAPER_FIELDS", "METRICS", "P2RuleError", "P2_FIELDS", "SCHEMA_VERSION",
           "SCOPES", "SEEDS", "all_runs", "comparison", "evaluate", "per_house_table", "rule_row", "scope_consistency"]
