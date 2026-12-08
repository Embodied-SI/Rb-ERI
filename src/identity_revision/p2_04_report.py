"""P2-04-0: mechanism checks 1 to 3 of P2-04-P Section 7 over the job rows of P2-dev.  A pure core.

Thresholds come from ``configs/p2/p2_04_protocol.json`` (block ``checks``; frozen by the approval of 2026-12-07) and
are passed in; nothing here reads a file.  One row per job (``ops/p2/p2_04_job.py`` writes it); one P2-dev episode is
one house.

Check 1, truth build.
- Digests: every job built its tables twice with one digest, and the jobs of one episode agree.
- ``on``: pooled over the houses, the share of judged placements whose object was next recorded inside the
  destination box is at least ``destination_consistent_min``.
- ``part_of``: pooled, the share of ``___k`` keys whose base is one of the episode's objects (the geometry table's
  keys and the object table's IDs; amendment of 2026-12-08, LOG-334) is at least ``part_base_is_an_object_min``.
A relation whose share is undefined (nothing to judge) does not pass.

Check 2, budgets (a relation below its budget is reported, not gated).  Counts of distinct scored truth edges that
became observable, summed over the houses of the ``truth_reading`` front end (truth and visibility do not depend on
the front end), with the number of houses that have at least one; the support-changing interventions with the old or
new edge observable; and, on SAM 2.1, the instances with piece records.

Check 3, decision upper bound.
- Edges, per type and front end: O-E against the strongest ``derived`` variant, the one with the highest mean
  per-house F1 (choosing the control after the fact can only make the check harder to pass).  The bound is the mean
  over houses of (O-E F1 minus derived F1) with the one-sided 95 % house bootstrap of P2-02
  (``lean_teacher.paired_house_bootstrap``).  Houses where an arm's F1 is undefined are excluded and listed.
- Composition (SAM 2.1): object-view IDF1 and node F1 per house for frozen, fold and compose.  H-C proceeds when
  compose minus frozen reaches ``idf1_min`` or ``node_f1_min`` with a lower bound above 0; Stage B is proposed only
  when compose minus fold reaches ``stage_b_node_f1_min`` in node F1 with a lower bound above 0.

Example row (abridged)::

  {"episode_id": "procthor10k-0.1.2-train-00112", "front_end": "sam2", "variant": "compose",
   "truth": {"digest": "9c1e...", "rebuilt_identical": true, "destination": {"judged": 2, "consistent": 2},
             "part_of": {"parts": 14, "base_is_an_object": 14},
             "clock": {"on": {"observable_edges": 31, "changing_interventions_observable": 2},
                       "part_of": {"observable_edges": 9}}},
   "inventory": {"pieces": {"instances_with_piece_records": 12}}, "edges": null,
   "object_view": {"idf1": 0.81, "node_f1": 0.61}}
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from identity_revision import p2_04_edges as edges
from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-04-report-v2"
ORACLE_ARM = "O-E"
CONTROL_VARIANT = "frozen"
DERIVED_PREFIX = "derived."


class P2ReportError(ValueError):
    """Rows that cannot be judged as registered."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ReportError(code)


def _rows(rows: Sequence[Mapping[str, Any]], front_end: str, variant: str) -> list[Mapping[str, Any]]:
    found = [row for row in rows if row["front_end"] == front_end and row["variant"] == variant]
    episodes = [str(row["episode_id"]) for row in found]
    _require(len(set(episodes)) == len(episodes), f"report_duplicate_row:{front_end}:{variant}")
    return sorted(found, key=lambda row: str(row["episode_id"]))


def _share(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


# --------------------------------------------------------------------------
# check 1
# --------------------------------------------------------------------------

def check_truth_build(rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> dict[str, Any]:
    by_episode: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_episode.setdefault(str(row["episode_id"]), []).append(row)
    not_rebuilt = sorted(f"{row['episode_id']}:{row['front_end']}:{row['variant']}" for row in rows
                         if row["truth"]["rebuilt_identical"] is not True)
    disagreeing = sorted(episode for episode, group in by_episode.items() if len({row["truth"]["digest"] for row in group}) != 1)
    first = [sorted(group, key=lambda row: (str(row["front_end"]), str(row["variant"])))[0] for _, group in sorted(by_episode.items())]
    judged = sum(int(row["truth"]["destination"]["judged"]) for row in first)
    consistent = sum(int(row["truth"]["destination"]["consistent"]) for row in first)
    parts = sum(int(row["truth"]["part_of"]["parts"]) for row in first)
    in_table = sum(int(row["truth"]["part_of"]["base_is_an_object"]) for row in first)
    digests = {"jobs": len(rows), "episodes": len(by_episode), "jobs_not_rebuilt_identically": not_rebuilt,
               "episodes_with_disagreeing_jobs": disagreeing, "passed": not not_rebuilt and not disagreeing}
    destination_share, part_share = _share(consistent, judged), _share(in_table, parts)
    destination = {"judged": judged, "consistent": consistent, "share": destination_share,
                   "min": float(spec["destination_consistent_min"]),
                   "placements": sum(int(row["truth"]["destination"]["placements"]) for row in first),
                   "not_recorded_again": sum(len(row["truth"]["destination"]["not_recorded_again"]) for row in first),
                   "passed": destination_share is not None and destination_share >= float(spec["destination_consistent_min"])}
    part = {"parts": parts, "base_is_an_object": in_table, "share": part_share,
            "min": float(spec["part_base_is_an_object_min"]),
            "passed": part_share is not None and part_share >= float(spec["part_base_is_an_object_min"])}
    return {"digests": digests, "destination": destination, "part_bases": part,
            "on_has_truth": digests["passed"] and destination["passed"],
            "part_of_has_truth": digests["passed"] and part["passed"]}


# --------------------------------------------------------------------------
# check 2
# --------------------------------------------------------------------------

def _budget(values: Mapping[str, int], *, minimum: int, houses_min: int) -> dict[str, Any]:
    total = sum(int(v) for v in values.values())
    houses = sum(1 for v in values.values() if int(v) > 0)
    return {"count": total, "houses_with_any": houses, "houses_read": len(values), "min": int(minimum),
            "houses_min": int(houses_min), "passed": total >= int(minimum) and houses >= int(houses_min)}


def check_budget(rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> dict[str, Any]:
    truth_rows = _rows(rows, str(spec["truth_reading"]), CONTROL_VARIANT)
    piece_rows = _rows(rows, str(spec["pieces_reading"]), CONTROL_VARIANT)
    _require(len(truth_rows) > 0, "budget_without_truth_rows")

    def clock(kind: str, name: str) -> dict[str, int]:
        return {str(row["episode_id"]): int(row["truth"]["clock"][kind][name]) for row in truth_rows}

    on, part, pieces = spec["on"], spec["part_of"], spec["pieces"]
    return {
        "on_edges": _budget(clock("on", "observable_edges"), minimum=on["observable_edges_min"], houses_min=on["houses_min"]),
        "on_changes": _budget(clock("on", "changing_interventions_observable"), minimum=on["changing_interventions_min"],
                              houses_min=on["changing_houses_min"]),
        "part_of_edges": _budget(clock("part_of", "observable_edges"), minimum=part["observable_edges_min"],
                                 houses_min=part["houses_min"]),
        "pieces": _budget({str(row["episode_id"]): int(row["inventory"]["pieces"]["instances_with_piece_records"])
                           for row in piece_rows}, minimum=pieces["instances_min"], houses_min=pieces["houses_min"]),
        "rule": "a relation below its budget is reported, not gated",
    }


# --------------------------------------------------------------------------
# check 3
# --------------------------------------------------------------------------

def _bootstrap(per_house: Mapping[str, Mapping[str, float | None]], *, arm: str, control: str,
               bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    undefined = sorted(house for house, values in per_house.items() if values[arm] is None or values[control] is None)
    if len(per_house) - len(undefined) < 2:
        return {"arm": arm, "control": control, "houses": len(per_house) - len(undefined), "mean_advantage": None,
                "lower_bound_one_sided": None, "excluded_houses": undefined, "reason": "fewer_than_two_houses"}
    return lt.paired_house_bootstrap(per_house, arm=arm, control=control, seed=int(bootstrap["seed"]), direction="higher",
                                     iterations=int(bootstrap["iterations"]),
                                     confidence=float(bootstrap["confidence_one_sided"]), excluded_houses=undefined)


def _reaches(bound: Mapping[str, Any], minimum: float, lower_must_exceed: float) -> bool:
    return bound["mean_advantage"] is not None and bound["mean_advantage"] >= float(minimum) \
        and bound["lower_bound_one_sided"] > float(lower_must_exceed)


def edge_bound(rows: Sequence[Mapping[str, Any]], *, front_end: str, kind: str, spec: Mapping[str, Any],
               bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    """Check 3, first bullet, for one edge type on one front end."""

    frozen = _rows(rows, front_end, CONTROL_VARIANT)
    _require(len(frozen) > 0 and all(row["edges"] is not None for row in frozen), f"edge_rows_missing:{front_end}")
    arms = sorted(frozen[0]["edges"][kind])
    per_house = {str(row["episode_id"]): {arm: edges.prf(row["edges"][kind][arm])["f1"] for arm in arms} for row in frozen}
    pooled = {}
    for arm in arms:
        total = edges.empty_counts()
        for row in frozen:
            edges.add_counts(total, row["edges"][kind][arm])
        pooled[arm] = {**edges.prf(total), "tp": total["tp"], "predicted": total["predicted"],
                       "truth_observable": total["truth_observable"], "truth_all": total["truth_all"]}
    defined = [house for house, values in sorted(per_house.items()) if all(values[arm] is not None for arm in arms)]
    means = {arm: (sum(per_house[house][arm] for house in defined) / len(defined) if defined else None) for arm in arms}
    controls = [arm for arm in arms if arm.startswith(DERIVED_PREFIX)]
    _require(ORACLE_ARM in arms and len(controls) > 0, "edge_arms_missing")
    if not defined:
        return {"front_end": front_end, "type": kind, "houses": 0, "mean_house_f1": means, "pooled": pooled,
                "strongest_derived": None, "bound": None, "passed": False, "reason": "no_house_with_every_arm_defined"}
    strongest = sorted(controls, key=lambda arm: (-means[arm], arm))[0]
    bound = _bootstrap(per_house, arm=ORACLE_ARM, control=strongest, bootstrap=bootstrap)
    return {"front_end": front_end, "type": kind, "houses": len(defined), "mean_house_f1": means, "pooled": pooled,
            "strongest_derived": strongest, "bound": bound, "min_bound": float(spec["min_bound"]),
            "passed": _reaches(bound, spec["min_bound"], spec["lower_bound_must_exceed"])}


def compose_bound(rows: Sequence[Mapping[str, Any]], *, front_end: str, variants: Sequence[str], spec: Mapping[str, Any],
                  bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    """Check 3, second bullet: frozen, fold and compose on the object view."""

    by_variant = {variant: {str(row["episode_id"]): row for row in _rows(rows, front_end, variant)} for variant in variants}
    houses = sorted(by_variant[CONTROL_VARIANT])
    _require(len(houses) > 0, "compose_rows_missing")
    for variant in variants:
        _require(sorted(by_variant[variant]) == houses, f"compose_houses_differ:{variant}")

    def table(metric: str) -> dict[str, dict[str, float | None]]:
        return {house: {variant: by_variant[variant][house]["object_view"][metric] for variant in variants} for house in houses}

    comparisons: dict[str, Any] = {}
    for metric in ("idf1", "node_f1"):
        per_house = table(metric)
        for arm, control in (("compose", "frozen"), ("fold", "frozen"), ("compose", "fold")):
            comparisons[f"{arm}_minus_{control}:{metric}"] = _bootstrap(per_house, arm=arm, control=control, bootstrap=bootstrap)
    lower = spec["lower_bound_must_exceed"]
    h_c = _reaches(comparisons["compose_minus_frozen:idf1"], spec["idf1_min"], lower) \
        or _reaches(comparisons["compose_minus_frozen:node_f1"], spec["node_f1_min"], lower)
    stage_b = _reaches(comparisons["compose_minus_fold:node_f1"], spec["stage_b_node_f1_min"], lower)
    return {"front_end": front_end, "houses": len(houses), "comparisons": comparisons,
            "thresholds": {name: float(spec[name]) for name in ("idf1_min", "node_f1_min", "stage_b_node_f1_min")},
            "h_c_proceeds": h_c, "stage_b_proposed": h_c and stage_b,
            "reading": "compose minus fold below the threshold: P2-03b's MERGE already covers R3-a on this truth"}


def checks(rows: Sequence[Mapping[str, Any]], protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Checks 1 to 3 over all job rows; ``protocol`` is the parsed P2-04 protocol file."""

    spec = protocol["checks"]
    bootstrap = protocol["bootstrap"]
    fronts = [str(reading["front_end"]) for reading in protocol["readings"]]
    edge = {f"{front}:{kind}": edge_bound(rows, front_end=front, kind=kind, spec=spec["upper_bound"]["edge"], bootstrap=bootstrap)
            for front in fronts for kind in edges.EDGE_TYPES}
    composition = spec["upper_bound"]["compose"]
    return {
        "schema_version": SCHEMA_VERSION,
        "check_1_truth_build": check_truth_build(rows, spec["truth_build"]),
        "check_2_budget": check_budget(rows, spec["budget"]),
        "check_3_upper_bound": {
            "edges": edge, "edge_gate_reading": str(spec["upper_bound"]["edge"]["gate_reading"]),
            "composition": compose_bound(rows, front_end=str(composition["reading"]), variants=list(composition["variants"]),
                                         spec=composition, bootstrap=bootstrap)},
    }


__all__ = ["P2ReportError", "SCHEMA_VERSION", "check_budget", "check_truth_build", "checks", "compose_bound", "edge_bound"]
