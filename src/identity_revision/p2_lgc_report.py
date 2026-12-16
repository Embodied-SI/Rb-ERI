"""L-G-c: the registered reads, mechanism checks and decision of the calibrated-threshold learned grouping on P2-dev.

Registered in ``docs/reviews/2026-12-16_p2_sam2_lg_registration.md`` Section 13 (user ruling of 2026-12-17,
"登记校准门槛 L-G").  L-G-c is L-G with one change: the masks are grouped at the calibrated threshold
``p2_lg_pairs.calibrated_threshold`` of the head's ``pos_weight`` (0.9760 for the head of seed 7) instead of 0.5.
Same head, pair fields, plan, memory, houses and seed.  The rows are those of ``p2_lg_report`` plus ``L-G-c``.

Question: does grouping at the calibrated threshold remove the objects L-G absorbs (node F1) without giving back the
identity gain (IDF1)?  P2-dev is a development set and L-G's results on it are known; this run chooses the arm carried
to the P2-dev2 confirmation and supports no claim by itself.

Decision (``decision``), fixed before any L-G-c run: L-G-c is carried to the confirmation in place of L-G when the
mean over houses of L-G-c minus L-G is above 0 on node F1 and at least ``IDF1_TOLERANCE`` (-0.01) on IDF1; otherwise
L-G is carried.  Falsifier of the over-grouping hypothesis (the wrong joins cost node F1): it closes when the mean of
L-G-c minus L-G on node F1 is not above 0.

Mechanism checks (``mechanism_checks``), limits fixed before any run; the reads are not evaluated when one fails:

- ``pre_run``: ``p2_lg.py check-c`` passed (``p2_lg_head.calibration``: grouped-pair precision on the 47 selection
  houses at the calibrated threshold at least 0.5 and above the precision at 0.5);
- ``threshold``: every L-G-c cache job grouped at the calibrated threshold of the head's ``pos_weight``;
- ``same_head``: every L-G-c cache job read the head the check read (its sha256), the head L-G read;
- ``cache_checks``: every L-G-c cache job passed its own checks;
- ``joins_failed_share``: L-G-c joins refused for depth support are at most 1 % of the joins planned;
- ``runs_complete``: frozen, R-G, O-G, L-G and L-G-c each have 58 succeeded runs.

Example: with rows of the five arms for 58 houses, ``evaluate(rows)`` returns the comparisons ``L-G-c - L-G``,
``L-G-c - frozen``, ``L-G-c - R-G`` and ``L-G-c - O-G`` on every metric of ``p2_gr_report.METRICS``, the totals, the
falsifier and the decision.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from identity_revision import p2_gr_report as gr_report
from identity_revision import p2_lg_pairs as pairs

SCHEMA_VERSION = "p2-lgc-report-v1"
ARMS = ("frozen", "R-G", "O-G", "L-G", "L-G-c")
ARM, BEFORE = "L-G-c", "L-G"
COMPARISONS = ((ARM, BEFORE), (ARM, "frozen"), (ARM, "R-G"), (ARM, "O-G"), (BEFORE, "frozen"), ("O-G", "frozen"))
IDF1_TOLERANCE = -0.01
DECISION = {"arm": ARM, "against": BEFORE, "node_f1_above": 0.0, "idf1_at_least": IDF1_TOLERANCE}
FALSIFIER = {"arm": ARM, "against": BEFORE, "node_f1_above": 0.0}
CHECK_LIMITS = {"joins_failed_share": 0.01, "threshold_tolerance": 1e-9}


class P2LgcReportError(ValueError):
    """Rows or summaries that do not fit the registered reads."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2LgcReportError(code)


def decision(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    node = gr_report.comparison(rows, metric="node_f1", arm=ARM, control=BEFORE)
    idf1 = gr_report.comparison(rows, metric="idf1", arm=ARM, control=BEFORE)
    _require(node["mean_advantage"] is not None and idf1["mean_advantage"] is not None, "decision_metric_undefined")
    carried = node["mean_advantage"] > DECISION["node_f1_above"] and idf1["mean_advantage"] >= DECISION["idf1_at_least"]
    return {"rule": DECISION, "node_f1_gain": node["mean_advantage"], "node_f1_gain_lower_bound": node["lower_bound_one_sided"],
            "idf1_gain": idf1["mean_advantage"], "idf1_gain_lower_bound": idf1["lower_bound_one_sided"],
            "carried_to_confirmation": ARM if carried else BEFORE,
            "falsifier": {"rule": FALSIFIER, "closes": not node["mean_advantage"] > FALSIFIER["node_f1_above"]}}


def mechanism_checks(*, pre_run: Mapping[str, Any] | None, head_sha256: str | None, head_pos_weight: float | None,
                     cache_summaries: Sequence[Mapping[str, Any]], runs_done: Mapping[str, int],
                     houses: int = gr_report.HOUSES) -> dict[str, Any]:
    """``pre_run``: the file of ``p2_lg.py check-c``; ``head_sha256`` and ``head_pos_weight``: the head it read;
    ``cache_summaries``: the ``grouping.json`` of every L-G-c cache job; ``runs_done``: arm -> succeeded runs."""

    read = sorted({str((s.get("head") or {}).get("sha256")) for s in cache_summaries})
    expected = None if head_pos_weight is None else pairs.calibrated_threshold(head_pos_weight)
    used = [(s.get("head") or {}).get("group_min_probability") for s in cache_summaries]
    made = sum(int(s["counts"].get("joins", 0)) for s in cache_summaries)
    failed = sum(int(s["counts"].get("joins_failed", 0)) for s in cache_summaries)
    failed_share = failed / (made + failed) if made + failed else 0.0
    checks = {
        "pre_run": {"passed": bool(pre_run and pre_run.get("passed")),
                    "calibration": (pre_run or {}).get("calibration")},
        "threshold": {"passed": expected is not None and bool(used) and all(
            u is not None and abs(float(u) - expected) <= CHECK_LIMITS["threshold_tolerance"] for u in used),
            "expected": expected, "used": sorted({u for u in used if u is not None})},
        "same_head": {"passed": head_sha256 is not None and read == [head_sha256], "heads_read": read,
                      "head_checked": head_sha256},
        "cache_checks": {"passed": len(cache_summaries) == houses and all(s["checks_passed"] for s in cache_summaries),
                         "jobs": len(cache_summaries)},
        "joins_failed_share": {"passed": failed_share <= CHECK_LIMITS["joins_failed_share"], "value": failed_share,
                               "joins": made, "joins_failed": failed, "limit": CHECK_LIMITS["joins_failed_share"]},
        "runs_complete": {"passed": all(int(runs_done.get(arm, 0)) == houses for arm in ARMS), "runs": dict(runs_done),
                          "houses": houses},
    }
    return {"checks": checks, "passed": all(item["passed"] for item in checks.values())}


def evaluate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    arms = {str(row["arm"]) for row in rows}
    _require(arms == set(ARMS), f"arms_differ:{sorted(arms)}")
    return {"schema_version": SCHEMA_VERSION, "bootstrap": dict(gr_report.BOOTSTRAP),
            "comparisons": {f"{arm} - {control}": {metric: gr_report.comparison(rows, metric=metric, arm=arm, control=control)
                                                   for metric in gr_report.METRICS} for arm, control in COMPARISONS},
            "totals": gr_report.totals(rows), "decision": decision(rows)}


__all__ = ["ARM", "ARMS", "BEFORE", "CHECK_LIMITS", "COMPARISONS", "DECISION", "FALSIFIER", "IDF1_TOLERANCE",
           "P2LgcReportError", "SCHEMA_VERSION", "decision", "evaluate", "mechanism_checks"]
