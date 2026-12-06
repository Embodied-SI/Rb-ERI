"""P2-03a-P (DECISIONS, section P2-03a-P, items 2, 5 and 6): pilot houses, readings and the go / undecided / stop rule.

Registered text (proposed 2026-12-07, reviewed with the code):
- houses, in S3 train manifest order over the 252 succeeded T3 train episodes: P2-dev = the first 60; training =
  P2-dev 1 to 40; evaluation = P2-dev 41 to 60; selection = the first 10 succeeded episodes at manifest positions 240
  and later (the selection houses of ruling 104-1 1a);
- arms MS-P (MS cache) and F-P (frozen cache), heads trained on the 50 training and selection episodes, seed 7;
  the released S3-03 seed-7 heads on the frozen cache as a reference, reported only;
- ΔA1 = expanded-scope node F1, MS-P - F-P; ΔA2 = frozen-scope node F1, MS-P - F-P (means over the evaluation houses);
- rule on the points: go if ΔA2 >= -0.01 and ΔA1 > 0; undecided if -0.03 <= ΔA2 < -0.01 and ΔA1 > 0; stop if
  ΔA2 < -0.03 or ΔA1 <= 0.  A recommendation for the user's ruling, not a pass of P2-03a.

Choices the text leaves open, fixed here before any run:
- bounds: ``lean_teacher.gate_metric`` with the single seed 7 (its two-level draw reduces to a house draw), 10,000
  draws, seed 20261205; the lower bound of arm - control from direction "higher", the upper bound as minus the lower
  bound of control - arm (the same draws);
- one exclusion list per metric and scope over the three runs (``lean_teacher.exclusion_over_runs``), as P2-03a;
- a delta that is not evaluable (fewer than two houses after exclusion) gives the decision ``invalid``.

Rows are P2-03a rule rows (``p2_03_rule.rule_row``) plus node precision and recall::

    {"arm": "MS-P", "scope": "expanded", "episode_id": "procthor10k-0.1.2-train-00749", "seed": 7,
     "metrics": {"node_f1": 0.84, "node_precision": 0.88, "node_recall": 0.80, "idf1": 0.79, ..., "small_only_entities": 9},
     "small_only_by_state": {"active": 7, "dormant": 2}, "final_memory_digest": "...", "trajectory_sha256": "..."}
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from identity_revision import p2_03_rule as rule
from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-03p-pilot-v1"
ARMS = ("MS-P", "F-P", "released")
TRAINED_ARMS = ("MS-P", "F-P")
COMPARISON = ("MS-P", "F-P")
REPORTED = (("MS-P", "F-P"), ("F-P", "released"), ("MS-P", "released"))
SEED = 7
SCOPES = rule.SCOPES
BOOTSTRAP = dict(rule.BOOTSTRAP)
#: Item 2.
P2_DEV_SIZE = 60
TRAINING_SIZE = 40
SELECTION_FROM_POSITION = 240  # lean_s3_03.TRAINING_HOUSE_COUNT: positions 240 to 299 are the selection houses
SELECTION_SIZE = 10
#: Item 6.
GO_DELTA_A2 = -0.01
STOP_DELTA_A2 = -0.03
DELTA_A1_ABOVE = 0.0
DECISIONS = ("go", "undecided", "stop", "invalid")
#: Node precision and recall beside the P2-03a metrics (first-paper report, block ``node_prf1``).
EXTRA_FIELDS = {"node_precision": ("node_prf1", "node_precision"), "node_recall": ("node_prf1", "node_recall")}
METRICS = {**rule.METRICS, "node_precision": "higher", "node_recall": "higher"}


class P2PilotError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2PilotError(code)


def house_lists(train_manifest: Sequence[str], succeeded: Sequence[str]) -> dict[str, list[str]]:
    """Item 2 from the manifest order and the succeeded episodes.

    >>> house_lists([f"h{i:03d}" for i in range(300)], [f"h{i:03d}" for i in range(300) if i % 7])["selection"][:2]
    ['h240', 'h241']
    """

    position = {str(house): index for index, house in enumerate(train_manifest)}
    _require(all(str(e) in position for e in succeeded), "succeeded_episode_outside_the_manifest")
    order = sorted((str(e) for e in succeeded), key=position.__getitem__)
    _require(len(order) >= P2_DEV_SIZE, "too_few_succeeded_episodes")
    p2_dev = order[:P2_DEV_SIZE]
    selection = [e for e in order if position[e] >= SELECTION_FROM_POSITION][:SELECTION_SIZE]
    _require(len(selection) == SELECTION_SIZE, "too_few_selection_houses")
    _require(all(position[e] < SELECTION_FROM_POSITION for e in p2_dev), "p2_dev_reaches_the_selection_houses")
    return {"training": p2_dev[:TRAINING_SIZE], "selection": selection, "evaluation": p2_dev[TRAINING_SIZE:]}


def pilot_row(job: Mapping[str, Any]) -> dict[str, Any]:
    """The row of one audit job: the P2-03a rule row, node precision and recall, and the small-only entities by state."""

    row = rule.rule_row(job)
    _require(row["arm"] in ARMS, f"row_arm_unknown:{row['arm']}")
    _require(int(row["seed"]) == SEED, f"row_seed_not_{SEED}:{row['seed']}")
    report = job["first_paper"]["report"]
    row["metrics"].update({name: (report.get(block) or {}).get(field) for name, (block, field) in EXTRA_FIELDS.items()})
    small = job["diagnostics"].get("small_only_entities")
    row["small_only_by_state"] = None if small is None else dict(small["small_only"])
    return row


def per_house_tables(rows: Sequence[Mapping[str, Any]], houses: Sequence[str]) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    """``{(scope, metric): {house: {"MS-P:7": value, "F-P:7": value, "released:7": value}}}``; every run exactly once."""

    expected = {(arm, scope, str(house)) for arm in ARMS for scope in SCOPES for house in houses}
    seen: set[tuple[str, str, str]] = set()
    tables: dict[tuple[str, str], dict[str, dict[str, Any]]] = {(s, m): {str(h): {} for h in houses} for s in SCOPES for m in METRICS}
    for row in rows:
        key = (str(row["arm"]), str(row["scope"]), str(row["episode_id"]))
        _require(key in expected, f"row_outside_the_pilot:{':'.join(key)}")
        _require(key not in seen, f"row_duplicate:{':'.join(key)}")
        seen.add(key)
        for metric in METRICS:
            tables[(key[1], metric)][key[2]][lt.run_key(key[0], SEED)] = row["metrics"].get(metric)
    missing = sorted(expected - seen)
    _require(not missing, f"rows_missing:{len(missing)}:{':'.join(missing[0]) if missing else ''}")
    return tables


def difference(table: Mapping[str, Mapping[str, Any]], *, arm: str, control: str, excluded: Sequence[str]) -> dict[str, Any]:
    """Mean of arm - control over the houses left, with one-sided 95 % lower and upper bounds (house bootstrap)."""

    options = {"seed": BOOTSTRAP["seed"], "seeds": (SEED,), "control_seeded": True, "iterations": BOOTSTRAP["iterations"],
              "confidence": BOOTSTRAP["confidence_one_sided"], "excluded_houses": excluded}
    up = lt.gate_metric(table, direction="higher", arm=arm, control=control, **options)
    down = lt.gate_metric(table, direction="lower", arm=arm, control=control, **options)
    out = {"arm": arm, "control": control, "houses": up["houses"], "excluded_houses": up["excluded_houses"],
           "evaluable": bool(up["evaluable"])}
    if not up["evaluable"]:
        return {**out, "reason": up.get("reason"), "mean": None, "lower_bound_one_sided": None, "upper_bound_one_sided": None}
    return {**out, "mean": up["mean_advantage"], "lower_bound_one_sided": up["lower_bound_two_level"],
            "upper_bound_one_sided": -down["lower_bound_two_level"]}


def decide(delta_a1: float | None, delta_a2: float | None) -> str:
    """Item 6 on the points.

    >>> [decide(0.01, -0.01), decide(0.01, -0.02), decide(0.01, -0.031), decide(0.0, 0.05), decide(None, 0.0)]
    ['go', 'undecided', 'stop', 'stop', 'invalid']
    """

    if delta_a1 is None or delta_a2 is None:
        return "invalid"
    if delta_a1 <= DELTA_A1_ABOVE or delta_a2 < STOP_DELTA_A2:
        return "stop"
    if delta_a2 >= GO_DELTA_A2:
        return "go"
    return "undecided"


def evaluate(rows: Sequence[Mapping[str, Any]], *, houses: Sequence[str]) -> dict[str, Any]:
    """ΔA1, ΔA2, the decision, and every reported difference per scope and metric."""

    _require(len(set(houses)) == len(houses) and len(houses) >= 2, "houses_invalid")
    tables = per_house_tables(rows, houses)
    runs = [lt.run_key(arm, SEED) for arm in ARMS]
    exclusions = {scope: {metric: lt.exclusion_over_runs(tables[(scope, metric)], runs=runs) for metric in METRICS}
                  for scope in SCOPES}
    reported: dict[str, dict[str, dict[str, Any]]] = {}
    for scope in SCOPES:
        for metric in METRICS:
            for arm, control in REPORTED:
                reported.setdefault(scope, {}).setdefault(metric, {})[f"{arm}-{control}"] = difference(
                    tables[(scope, metric)], arm=arm, control=control, excluded=exclusions[scope][metric])
    arm, control = COMPARISON
    a1 = reported["expanded"]["node_f1"][f"{arm}-{control}"]
    a2 = reported["frozen"]["node_f1"][f"{arm}-{control}"]
    decision = decide(a1["mean"], a2["mean"])
    means = {scope: {metric: {a: _mean([tables[(scope, metric)][h].get(lt.run_key(a, SEED)) for h in houses
                                         if h not in set(exclusions[scope][metric])]) for a in ARMS}
                     for metric in METRICS} for scope in SCOPES}
    return {"schema_version": SCHEMA_VERSION, "bootstrap": dict(BOOTSTRAP), "houses": len(houses), "seed": SEED,
            "delta_a1": a1, "delta_a2": a2, "decision": decision,
            "rule": {"go": f"delta_a2 >= {GO_DELTA_A2} and delta_a1 > {DELTA_A1_ABOVE}",
                     "undecided": f"{STOP_DELTA_A2} <= delta_a2 < {GO_DELTA_A2} and delta_a1 > {DELTA_A1_ABOVE}",
                     "stop": f"delta_a2 < {STOP_DELTA_A2} or delta_a1 <= {DELTA_A1_ABOVE}", "on": "points"},
            "means": means, "reported": reported, "exclusions": exclusions}


def _mean(values: Sequence[Any]) -> float | None:
    kept = [float(v) for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


__all__ = ["ARMS", "BOOTSTRAP", "COMPARISON", "DECISIONS", "DELTA_A1_ABOVE", "EXTRA_FIELDS", "GO_DELTA_A2", "METRICS",
           "P2PilotError", "P2_DEV_SIZE", "REPORTED", "SCHEMA_VERSION", "SCOPES", "SEED", "SELECTION_FROM_POSITION",
           "SELECTION_SIZE", "STOP_DELTA_A2", "TRAINED_ARMS", "TRAINING_SIZE", "decide", "difference", "evaluate",
           "house_lists", "per_house_tables", "pilot_row"]
