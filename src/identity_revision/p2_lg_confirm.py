"""L-G confirmation: the gate, readings and mechanism checks of the learned grouping on the 59 P2-dev2 houses.

Registered in ``docs/reviews/2026-12-17_p2_sam2_lg_confirmation.md`` (user ruling of 2026-12-17, "登记 P2-dev2 确认").
L-G is unchanged from ``docs/reviews/2026-12-16_p2_sam2_lg_registration.md``: the pair head of seed 7
(``HEAD_SHA256``), average linkage at mean probability 0.5, O-G's plan, the frozen ``dea8c20`` memory, memory seed 7.
Arms: ``frozen`` (the observe job P2-03c-2 released for each house), ``R-G``, ``O-G`` and ``L-G`` on grouped caches of
the same houses.  No grouping decision read these houses before this reading.

Gate (``gate``), fixed before any run.  ``confirmed`` when all three hold; the one-sided 95 % lower bound of the
paired house bootstrap of ``p2_gr_report.comparison`` decides each (10,000 draws, seed 20261205):

- ``idf1_above_rule``: L-G minus R-G on IDF1, lower bound above 0 (the head adds to the rule);
- ``node_f1_above_frozen``: L-G minus frozen on node F1, lower bound above 0 (grouping does not cost nodes);
- ``half_of_ceiling``: per house, L-G's IDF1 gain over frozen minus half of O-G's, lower bound above 0.

These are the falsifier and the first half of the ``usable`` reading of the L-G registration (Section 8), with the
bound deciding in place of the estimate.

Reading of the node column (``node_reading``), fixed before any run; it words the claim and does not enter the gate:
``no node cost`` when the lower bound of L-G minus R-G on node F1 is at least ``NODE_MARGIN`` (-0.01), else
``node cost``.  On P2-dev the two arms tie (+0.008, bound -0.001) while L-G absorbs 14,765 object-frames against
R-G's 2,220.

Variation read (``seed_reading``), only when the seed arms were run: the gate of ``L-G-s19``, ``L-G-s31``,
``L-G-s43`` and ``L-G-s59`` (the same recipe, another head seed) against the same frozen, R-G and O-G rows.
``stable`` when the gate holds for all five head seeds, else ``seed-dependent``.  It limits what a pass may be
called (this head, or the recipe) and does not change ``confirmed``.

Mechanism checks (``mechanism_checks``), limits fixed before any run; the gate is not evaluated when one fails:

- ``houses``: the rows cover exactly the 59 P2-dev2 houses, none of them a P2-dev, L-G training or selection house;
- ``control_reproduced``: the control replay of the trial house ends in the released final memory;
- ``labels_consistent``: the private-level trace of the released frozen run is done for all 59 houses (a trace job
  fails when a label of the history log differs from the label recomputed from the instance image, or when its
  ledger does not reproduce the released analysis); O-G groups by these labels;
- ``head``: every L-G cache job read the head ``HEAD_SHA256`` and grouped at 0.5;
- ``cache_checks``: every R-G, O-G and L-G cache job passed its own checks;
- ``joins_failed_share``: joins refused for depth support are at most 1 % of the joins planned, for O-G and for L-G;
- ``runs_complete``: frozen, R-G, O-G and L-G each have 59 succeeded runs.

Example: with rows of the four arms for the 59 houses, ``evaluate(rows)`` returns the comparisons on every metric of
``p2_gr_report.METRICS``, the totals, ``gate`` ({"confirmed": true, "conditions": {...}}), ``node_reading`` and
``context`` (L-G minus frozen on IDF1 beside the P2-03b SAM 2.1 line of +0.088, reported only).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from identity_revision import p2_gr_grouping as grouping
from identity_revision import p2_gr_report as gr_report
from identity_revision import p2_lg_pairs as pairs
from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-lg-confirm-v1"
SET = "p2_dev2"
HOUSES = 59
ARMS = ("frozen", "R-G", "O-G", "L-G")
ARM, RULE, CEILING, CONTROL = "L-G", "R-G", "O-G", "frozen"
SEED_ARMS = tuple(grouping.SEED_ARMS)
#: the pair head of seed 7 that L-G read on P2-dev (``p2-sam2-lg/heads/s7.json``)
HEAD_SHA256 = "2ce915f2d8e162e4e9a0d1007878b6aa56d39052c96b5996d978b5cd0c46523e"
COMPARISONS = ((ARM, CONTROL), (ARM, RULE), (ARM, CEILING), (CEILING, CONTROL), (RULE, CONTROL))
GATE = {"idf1_above_rule": {"metric": "idf1", "arm": ARM, "control": RULE, "lower_bound_above": 0.0},
        "node_f1_above_frozen": {"metric": "node_f1", "arm": ARM, "control": CONTROL, "lower_bound_above": 0.0},
        "half_of_ceiling": {"metric": "idf1", "arm": ARM, "control": CONTROL, "ceiling": CEILING, "share": 0.5,
                            "lower_bound_above": 0.0}}
NODE_MARGIN = -0.01
NODE_READING = {"metric": "node_f1", "arm": ARM, "control": RULE, "lower_bound_at_least": NODE_MARGIN}
#: reported beside the gate, deciding nothing: the SAM 2.1 line of the P2-03b gates (C-B1, C-CR)
CONTEXT_LINE = {"metric": "idf1", "arm": ARM, "control": CONTROL, "p2_03b_sam2_line": 0.088}
CHECK_LIMITS = {"joins_failed_share": 0.01, "threshold_tolerance": 1e-9}


class P2LgConfirmError(ValueError):
    """Rows or summaries that do not fit the registered reads."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2LgConfirmError(code)


def _rows_of(rows: Sequence[Mapping[str, Any]], arm: str) -> list[dict[str, Any]]:
    """The rows of frozen, R-G, O-G and ``arm``, with ``arm`` named L-G: a seed arm is read by the same functions."""

    wanted = {CONTROL, RULE, CEILING, arm}
    out = [{**row, "arm": ARM if row["arm"] == arm else row["arm"]} for row in rows if row["arm"] in wanted]
    _require({str(row["arm"]) for row in out} == set(ARMS), f"arms_differ:{arm}")
    return out


def ceiling_margin(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per house: (L-G minus frozen) minus half of (O-G minus frozen) on IDF1; its mean and bootstrap lower bound."""

    spec = GATE["half_of_ceiling"]
    table: dict[str, dict[str, float | None]] = {}
    for row in rows:
        table.setdefault(str(row["episode_id"]), {})[str(row["arm"])] = row["metrics"][spec["metric"]]
    names = (spec["arm"], spec["control"], spec["ceiling"])
    undefined = sorted(house for house, values in table.items() if any(values.get(name) is None for name in names))
    flat = {}
    for house, values in table.items():
        if house in undefined:
            flat[house] = {"gain": None, "share_of_ceiling_gain": None}
            continue
        arm, control, ceiling = (float(values[name]) for name in names)
        flat[house] = {"gain": arm - control, "share_of_ceiling_gain": spec["share"] * (ceiling - control)}
    _require(len(flat) - len(undefined) >= 2, "ceiling_margin_undefined")
    boot = dict(gr_report.BOOTSTRAP)
    out = lt.paired_house_bootstrap(flat, arm="gain", control="share_of_ceiling_gain", seed=boot["seed"],
                                    direction="higher", iterations=boot["iterations"],
                                    confidence=boot["confidence_one_sided"], excluded_houses=undefined)
    return {"share": spec["share"], **out}


def gate(rows: Sequence[Mapping[str, Any]], *, arm: str = ARM) -> dict[str, Any]:
    """The three conditions on the rows of ``arm`` (L-G, or a seed arm for the variation read)."""

    mine = _rows_of(rows, arm)
    conditions: dict[str, Any] = {}
    for name in ("idf1_above_rule", "node_f1_above_frozen"):
        spec = GATE[name]
        found = gr_report.comparison(mine, metric=spec["metric"], arm=spec["arm"], control=spec["control"])
        _require(found["lower_bound_one_sided"] is not None, f"gate_metric_undefined:{name}")
        conditions[name] = {"mean": found["mean_advantage"], "lower_bound": found["lower_bound_one_sided"],
                            "houses": found["houses"], "holds": found["lower_bound_one_sided"] > spec["lower_bound_above"]}
    margin = ceiling_margin(mine)
    ceiling = gr_report.comparison(mine, metric="idf1", arm=CEILING, control=CONTROL)["mean_advantage"]
    gain = gr_report.comparison(mine, metric="idf1", arm=ARM, control=CONTROL)["mean_advantage"]
    conditions["half_of_ceiling"] = {
        "mean": margin["mean_advantage"], "lower_bound": margin["lower_bound_one_sided"], "houses": margin["houses"],
        "share_of_ceiling": gain / ceiling if ceiling and ceiling > 0.0 else None,
        "holds": margin["lower_bound_one_sided"] > GATE["half_of_ceiling"]["lower_bound_above"]}
    failed = [name for name, item in conditions.items() if not item["holds"]]
    return {"rule": GATE, "arm": arm, "conditions": conditions, "confirmed": not failed, "failed": failed}


def node_reading(rows: Sequence[Mapping[str, Any]], *, arm: str = ARM) -> dict[str, Any]:
    spec = NODE_READING
    found = gr_report.comparison(_rows_of(rows, arm), metric=spec["metric"], arm=spec["arm"], control=spec["control"])
    _require(found["lower_bound_one_sided"] is not None, "node_reading_undefined")
    holds = found["lower_bound_one_sided"] >= spec["lower_bound_at_least"]
    return {"rule": spec, "mean": found["mean_advantage"], "lower_bound": found["lower_bound_one_sided"],
            "reading": "no node cost" if holds else "node cost"}


def context(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    spec = CONTEXT_LINE
    found = gr_report.comparison(_rows_of(rows, ARM), metric=spec["metric"], arm=spec["arm"], control=spec["control"])
    return {"rule": spec, "mean": found["mean_advantage"], "lower_bound": found["lower_bound_one_sided"],
            "note": "reported beside the gate; the P2-03b line is not a condition of this reading"}


def seed_reading(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The gate of every head seed; ``rows`` holds the four arms and the four seed arms."""

    arms = {str(row["arm"]) for row in rows}
    _require(arms == {*ARMS, *SEED_ARMS}, f"seed_arms_differ:{sorted(arms)}")
    per = {ARM: gate(rows)}
    per.update({arm: gate(rows, arm=arm) for arm in SEED_ARMS})
    nodes = {arm: node_reading(rows, arm=arm) for arm in (ARM, *SEED_ARMS)}
    passed = [arm for arm, item in per.items() if item["confirmed"]]
    return {"head_seeds": {ARM: 7, **grouping.SEED_ARMS}, "gates": per, "node_readings": nodes,
            "confirmed": passed, "reading": "stable" if len(passed) == len(per) else "seed-dependent"}


def _joins(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    made = sum(int(s["counts"].get("joins", 0)) for s in summaries)
    failed = sum(int(s["counts"].get("joins_failed", 0)) for s in summaries)
    share = failed / (made + failed) if made + failed else 0.0
    return {"value": share, "joins": made, "joins_failed": failed}


def mechanism_checks(*, houses_read: Sequence[str], houses_registered: Sequence[str], houses_kept_out: Sequence[str],
                     control_identical: bool | None, frozen_traces_done: int,
                     cache_summaries: Mapping[str, Sequence[Mapping[str, Any]]],
                     runs_done: Mapping[str, int], houses: int = HOUSES) -> dict[str, Any]:
    """``houses_read``: the houses with a row; ``houses_registered``: the P2-dev2 list; ``houses_kept_out``: P2-dev and
    the L-G training and selection houses; ``frozen_traces_done``: finished private-level traces of the released
    frozen runs; ``cache_summaries``: arm -> the ``grouping.json`` of its cache jobs; ``runs_done``: arm -> succeeded
    runs; ``houses``: the registered house count (59 here; ``p2_lg_validate`` passes 43)."""

    overlap = sorted(set(houses_read) & set(houses_kept_out))
    learned = list(cache_summaries.get(ARM, ()))
    heads = sorted({str((s.get("head") or {}).get("sha256")) for s in learned})
    thresholds = [(s.get("head") or {}).get("group_min_probability") for s in learned]
    at_half = bool(thresholds) and all(
        t is not None and abs(float(t) - pairs.GROUP_MIN_PROBABILITY) <= CHECK_LIMITS["threshold_tolerance"]
        for t in thresholds)
    joins = {arm: _joins(cache_summaries.get(arm, ())) for arm in (CEILING, ARM)}
    cached = {arm: len(cache_summaries.get(arm, ())) for arm in ARMS if arm != CONTROL}
    checks = {
        "houses": {"passed": sorted(houses_read) == sorted(houses_registered) and len(houses_registered) == houses
                   and not overlap, "read": len(set(houses_read)), "registered": len(houses_registered),
                   "kept_out_read": overlap},
        "control_reproduced": {"passed": control_identical is True, "final_memory_identical": control_identical},
        "labels_consistent": {"passed": int(frozen_traces_done) == houses, "frozen_private_traces": int(frozen_traces_done)},
        "head": {"passed": heads == [HEAD_SHA256] and at_half, "heads_read": heads, "head_registered": HEAD_SHA256,
                 "thresholds": sorted({t for t in thresholds if t is not None})},
        "cache_checks": {"passed": all(n == houses for n in cached.values()) and all(
            s["checks_passed"] for arm in cached for s in cache_summaries[arm]), "jobs": cached},
        "joins_failed_share": {"passed": all(j["value"] <= CHECK_LIMITS["joins_failed_share"] for j in joins.values()),
                               "arms": joins, "limit": CHECK_LIMITS["joins_failed_share"]},
        "runs_complete": {"passed": all(int(runs_done.get(arm, 0)) == houses for arm in ARMS), "runs": dict(runs_done),
                          "houses": houses},
    }
    return {"checks": checks, "passed": all(item["passed"] for item in checks.values())}


def evaluate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every comparison of the four arms, the totals, the gate, the node reading and the context line."""

    mine = _rows_of(rows, ARM)
    return {"schema_version": SCHEMA_VERSION, "bootstrap": dict(gr_report.BOOTSTRAP),
            "comparisons": {f"{arm} - {control}": {
                metric: gr_report.comparison(mine, metric=metric, arm=arm, control=control)
                for metric in gr_report.METRICS} for arm, control in COMPARISONS},
            "totals": gr_report.totals(mine), "gate": gate(rows), "node_reading": node_reading(rows),
            "context": context(rows)}


__all__ = ["ARM", "ARMS", "CEILING", "CHECK_LIMITS", "COMPARISONS", "CONTEXT_LINE", "CONTROL", "GATE", "HEAD_SHA256",
           "HOUSES", "NODE_MARGIN", "NODE_READING", "P2LgConfirmError", "SCHEMA_VERSION", "SEED_ARMS", "SET",
           "ceiling_margin", "context", "evaluate", "gate", "mechanism_checks", "node_reading", "seed_reading"]
