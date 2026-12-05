"""P2-02 stop rule (D-225-P item 8, Q4) and check K, computed on the merged rows of ``p2_02_merge``.

Bound (item 7).  For a metric and a variant V, the bound is oracle - frozen per house, paired by seed and averaged over
seeds: one validation episode is one house, its value for V is the mean over the five seeds of V's per-episode metric,
and the bound is the mean over houses of (V - frozen).  The one-sided 95 % lower bound comes from a house-cluster
bootstrap with 10,000 draws and seed 20261205, computed by the first paper's ``lean_teacher.paired_house_bootstrap``
(houses resampled, no seed level; imported, and identical to its bytes at ``dea8c20`` apart from comments).  Every
(house, seed, variant) row must be present, so the pairing cannot break silently.

Undefined values (as ruling X2 of the first paper).  A house whose metric is ``None`` for any seed or variant of the
reading (HC@10 and HC@end with no ruling-102-0 event, IdC with no judged event) is excluded for that metric from every
comparison, and the exclusions are listed.  The list is computed once per metric over all variants of the reading.

Stop rule, judged on validation, instance front end, variant O against frozen:

  G1  IDF1 bound     >= +0.05
  G2  node-F1 bound  >= +0.02
  G3  HC@10 bound    >= +0.10

each also needing its one-sided 95 % lower bound > 0.  If any holds, P2-02 continues to a P2-03 decision; if none
holds, the SPLIT/MERGE part stops.  Check K (a ruling-88 mechanism check that triggers a ruling, not a stop): on every
criterion that passed, the OG bound is at least 50 % of the O bound (point estimates); if not, a ruling is needed.

The other variants (OS, OM, OG, OL) and metrics (IdC, B-cubed precision and recall, HC@end, node F1 at IoU 0.3) are
reported with the same bootstrap as a descriptive decomposition, and the SAM 2.1 reading likewise (Q5); none of them
enters the stop rule.

Example output (abridged)::

  {"criteria": [{"name": "G1", "metric": "idf1", "min_bound": 0.05, "bound": 0.071,
                 "lower_bound_one_sided": 0.052, "houses": 43, "passed": true}, ...],
   "decision": "continue_to_p2_03_decision",
   "check_k": {"status": "passed", "items": [{"name": "G1", "o_bound": 0.071, "og_bound": 0.049,
                                              "kept_share": 0.69, "holds": true}]}}
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from vsmt import lean_teacher as lt

from identity_revision import p2_02_oracle as oracle

SCHEMA_VERSION = "p2-02-stop-rule-v1"
#: Metric name -> path into a merged row (``p2_02_merge``).
METRICS = {
    "idf1": ("idf1", "idf1"),
    "node_f1": ("node", "node_f1"),
    "hc10": ("hc", "hc10"),
    "hc_end": ("hc", "hc_end"),
    "identity_continuity": ("idc", "identity_continuity"),
    "b_cubed_precision": ("b_cubed", "precision"),
    "b_cubed_recall": ("b_cubed", "recall"),
    "node_f1_iou": ("node_iou", "node_f1"),
}
#: D-225-P item 8: (name, metric, minimum bound).
CRITERIA = (("G1", "idf1", 0.05), ("G2", "node_f1", 0.02), ("G3", "hc10", 0.10))
GATE_READING = ("validation", "instance")
GATE_VARIANT = "O"
CONTROL = "frozen"
LOWER_BOUND_MUST_EXCEED = 0.0
CHECK_K_VARIANT = "OG"
CHECK_K_KEEP_SHARE_MIN = 0.5


class P2StopRuleError(ValueError):
    """Rows that cannot be judged as registered."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2StopRuleError(code)


def registered_block() -> dict[str, Any]:
    """The stop-rule constants as the protocol config must carry them."""

    return {
        "reading": {"set": GATE_READING[0], "front_end": GATE_READING[1]},
        "variant": GATE_VARIANT, "control": CONTROL,
        "criteria": [{"name": name, "metric": metric, "min_bound": minimum} for name, metric, minimum in CRITERIA],
        "lower_bound_must_exceed": LOWER_BOUND_MUST_EXCEED,
        "check_k": {"variant": CHECK_K_VARIANT, "keep_share_min": CHECK_K_KEEP_SHARE_MIN},
    }


def _value(row: Mapping[str, Any], path: Sequence[str]) -> float | None:
    value: Any = row
    for name in path:
        value = value[name]
    return None if value is None else float(value)


def house_table(rows: Sequence[Mapping[str, Any]], *, set_name: str, front_end: str, seeds: Sequence[int],
                variants: Sequence[str], metric: str) -> tuple[dict[str, dict[str, float | None]], list[str]]:
    """Per house (episode) and variant, the seed mean of ``metric``; and the houses excluded as undefined.

    Every (episode, seed, variant) of the reading must have exactly one row; extra seeds or variants are refused.
    """

    path = METRICS[metric]
    cells: dict[str, dict[tuple[int, str], float | None]] = {}
    for row in rows:
        if (row["set"], row["front_end"]) != (set_name, front_end):
            continue
        key = (int(row["seed"]), str(row["variant"]))
        _require(key[0] in seeds and key[1] in variants, f"stop_rule_unexpected_row:{row['episode_id']}:{key[0]}:{key[1]}")
        house = cells.setdefault(str(row["episode_id"]), {})
        _require(key not in house, f"stop_rule_duplicate_row:{row['episode_id']}:{key[0]}:{key[1]}")
        house[key] = _value(row, path)
    _require(len(cells) >= 2, "stop_rule_needs_two_houses")
    per_house: dict[str, dict[str, float | None]] = {}
    excluded: list[str] = []
    for house in sorted(cells):
        values = cells[house]
        for seed in seeds:
            for variant in variants:
                _require((int(seed), variant) in values, f"stop_rule_missing_row:{house}:{seed}:{variant}")
        if any(value is None for value in values.values()):
            excluded.append(house)
            per_house[house] = {variant: None for variant in variants}
            continue
        per_house[house] = {variant: sum(values[(int(s), variant)] for s in seeds) / len(seeds)  # type: ignore[misc]
                            for variant in variants}
    return per_house, excluded


def metric_bounds(rows: Sequence[Mapping[str, Any]], *, set_name: str, front_end: str, seeds: Sequence[int],
                  variants: Sequence[str], metric: str, bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    """Bound and lower bound of every non-frozen variant against frozen on one metric, plus the per-house table."""

    _require(CONTROL in variants, "stop_rule_needs_the_frozen_variant")
    per_house, excluded = house_table(rows, set_name=set_name, front_end=front_end, seeds=seeds, variants=variants,
                                      metric=metric)
    defined = len(per_house) - len(excluded)
    out: dict[str, Any] = {"houses": len(per_house), "houses_defined": defined, "excluded_undefined": excluded,
                           "frozen_mean": None, "variants": {}, "per_house": per_house}
    if defined < 2:
        out["note"] = "fewer than two houses with a defined value; no bound"
        return out
    out["frozen_mean"] = sum(v[CONTROL] for h, v in per_house.items() if h not in excluded) / defined  # type: ignore[misc]
    for variant in variants:
        if variant == CONTROL:
            continue
        result = lt.paired_house_bootstrap(
            per_house, arm=variant, control=CONTROL, seed=int(bootstrap["seed"]), direction="higher",
            iterations=int(bootstrap["iterations"]), confidence=float(bootstrap["confidence_one_sided"]),
            excluded_houses=excluded)
        out["variants"][variant] = {"bound": result["mean_advantage"],
                                    "lower_bound_one_sided": result["lower_bound_one_sided"],
                                    "houses": result["houses"]}
    return out


def reading_bounds(rows: Sequence[Mapping[str, Any]], *, set_name: str, front_end: str, seeds: Sequence[int],
                   variants: Sequence[str], bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    """Every metric of ``METRICS`` for one reading; variants in ``p2_02_oracle.VARIANTS`` order."""

    ordered = [v for v in oracle.VARIANTS if v in variants]
    _require(len(ordered) == len(variants), "stop_rule_unknown_variant")
    return {"set": set_name, "front_end": front_end, "seeds": [int(s) for s in seeds], "variants": ordered,
            "metrics": {metric: metric_bounds(rows, set_name=set_name, front_end=front_end, seeds=seeds,
                                              variants=ordered, metric=metric, bootstrap=bootstrap)
                        for metric in METRICS}}


def judge(primary: Mapping[str, Any]) -> dict[str, Any]:
    """G1-G3 on variant O and check K on OG, from ``reading_bounds`` of the primary reading."""

    _require((primary["set"], primary["front_end"]) == GATE_READING, "stop_rule_not_the_primary_reading")
    _require(GATE_VARIANT in primary["variants"] and CHECK_K_VARIANT in primary["variants"],
             "stop_rule_primary_reading_lacks_o_or_og")
    criteria = []
    for name, metric, minimum in CRITERIA:
        block = primary["metrics"][metric]
        o = block["variants"].get(GATE_VARIANT)
        if o is None:
            criteria.append({"name": name, "metric": metric, "min_bound": minimum, "bound": None,
                             "lower_bound_one_sided": None, "houses": block["houses_defined"], "passed": False,
                             "note": block.get("note")})
            continue
        passed = o["bound"] >= minimum and o["lower_bound_one_sided"] > LOWER_BOUND_MUST_EXCEED
        criteria.append({"name": name, "metric": metric, "min_bound": minimum, "bound": o["bound"],
                         "lower_bound_one_sided": o["lower_bound_one_sided"], "houses": o["houses"],
                         "passed": bool(passed)})
    passed = [c for c in criteria if c["passed"]]
    items = []
    for criterion in passed:
        og = primary["metrics"][criterion["metric"]]["variants"][CHECK_K_VARIANT]
        o_bound = criterion["bound"]
        items.append({"name": criterion["name"], "metric": criterion["metric"], "o_bound": o_bound,
                      "og_bound": og["bound"], "og_lower_bound_one_sided": og["lower_bound_one_sided"],
                      "kept_share": og["bound"] / o_bound,
                      "holds": bool(og["bound"] >= CHECK_K_KEEP_SHARE_MIN * o_bound)})
    if not passed:
        k_status = "not_applicable"
    else:
        k_status = "passed" if all(item["holds"] for item in items) else "failed_ruling_needed"
    return {
        "reading": {"set": GATE_READING[0], "front_end": GATE_READING[1]}, "variant": GATE_VARIANT, "control": CONTROL,
        "criteria": criteria, "passed": [c["name"] for c in passed],
        "decision": "continue_to_p2_03_decision" if passed else "stop_split_merge",
        "check_k": {"variant": CHECK_K_VARIANT, "keep_share_min": CHECK_K_KEEP_SHARE_MIN, "status": k_status,
                    "items": items},
    }


def evaluate(rows: Sequence[Mapping[str, Any]], readings: Sequence[Mapping[str, Any]], *,
             bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    """The stop rule on the primary reading and the descriptive bounds of every other merged reading.

    ``readings``: the merged readings, each ``{"set", "front_end", "seeds", "variants", "primary"}`` with OL appended to
    ``variants`` when the reading scores it.  A reading with the frozen variant only (P2-dev) has no bound.
    """

    primaries = [r for r in readings if r["primary"]]
    _require(len(primaries) == 1, "stop_rule_needs_one_primary_reading")
    out: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "bootstrap": dict(bootstrap), "readings": {}}
    for reading in readings:
        if len(reading["variants"]) < 2:
            continue
        name = f"{reading['set']}/{reading['front_end']}"
        out["readings"][name] = reading_bounds(rows, set_name=reading["set"], front_end=reading["front_end"],
                                               seeds=reading["seeds"], variants=reading["variants"],
                                               bootstrap=bootstrap)
        out["readings"][name]["role"] = "stop rule and check K" if reading["primary"] else "descriptive"
    primary = primaries[0]
    out["stop_rule"] = judge(out["readings"][f"{primary['set']}/{primary['front_end']}"])
    return out


__all__ = ["CHECK_K_KEEP_SHARE_MIN", "CHECK_K_VARIANT", "CRITERIA", "METRICS", "P2StopRuleError", "SCHEMA_VERSION",
           "evaluate", "house_table", "judge", "metric_bounds", "reading_bounds", "registered_block"]
