"""L-G: the registered reads, mechanism checks and falsifier of the learned grouping on P2-dev, on rows of finished jobs.

Registered in ``docs/reviews/2026-12-16_p2_sam2_lg_registration.md``.  Arms: ``frozen`` (the released P2-03b observe
job of each of the 58 SAM 2.1 P2-dev houses, memory seed 7), ``R-G`` and ``O-G`` (GR's grouped runs, export
``results/p2_gr_sam2_40a5866.json``) and ``L-G`` (the same frozen memory on the caches grouped by the pair head of
seed 7).  Rows and comparisons are ``p2_gr_report``'s: arm minus control per house, the mean over houses, the paired
house bootstrap (10,000 draws, seed 20261205, one-sided 95 %) for the lower bound.

Falsifier (``falsifier``), fixed before any L-G run: learned grouping closes when the mean of L-G minus R-G is not
above 0 on IDF1 (the head adds nothing to the rule), or when the mean of L-G minus frozen is not above 0 on node F1.
The estimates decide; the bounds are reported.

Reading (``reading``), fixed before any run and deciding nothing by itself: L-G is ``usable`` when it reaches at least
half of O-G's IDF1 gain over frozen and its node F1 is not below R-G's; ``short`` otherwise.

Mechanism checks (``mechanism_checks``); the effects are not read when one fails:

- ``pre_run``: the coverage and imitation checks of ``p2_lg.py check`` passed for the head the caches read;
- ``same_head``: every L-G cache job read that head (its sha256);
- ``cache_checks``: every L-G cache job passed its own checks;
- ``joins_failed_share``: L-G joins refused for depth support are at most 1 % of the joins planned;
- ``runs_complete``: every house has a succeeded run in every arm.

Diagnostic reads (``diagnostic``), ruled by the user on 2026-12-16 after the pre-run imitation check failed: the
closed loop runs anyway and the same comparisons are computed, but only when every check other than ``pre_run``
passes, and they are exported apart from the registered effects, labelled as not a registered read.  The failed
check stays on record and the report still exits as failed.

Example: with rows of the four arms for 58 houses, ``evaluate(rows)`` returns the comparisons ``L-G - frozen``,
``L-G - R-G`` and ``L-G - O-G`` on every metric of ``p2_gr_report.METRICS``, the totals, the falsifier and the reading.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from identity_revision import p2_gr_report as gr_report

SCHEMA_VERSION = "p2-lg-report-v1"
ARMS = ("frozen", "R-G", "O-G", "L-G")
CONTROL = "frozen"
COMPARISONS = (("L-G", "frozen"), ("L-G", "R-G"), ("L-G", "O-G"), ("O-G", "frozen"), ("R-G", "frozen"))
FALSIFIER = {"arm": "L-G", "idf1_above": {"control": "R-G", "value": 0.0}, "node_f1_above": {"control": "frozen", "value": 0.0}}
READING = {"arm": "L-G", "ceiling": "O-G", "control": "frozen", "share_of_ceiling": 0.5, "node_f1_not_below": "R-G"}
CHECK_LIMITS = {"joins_failed_share": 0.01}


class P2LgReportError(ValueError):
    """Rows or summaries that do not fit the registered reads."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2LgReportError(code)


def falsifier(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    idf1 = gr_report.comparison(rows, metric="idf1", arm="L-G", control=FALSIFIER["idf1_above"]["control"])
    node = gr_report.comparison(rows, metric="node_f1", arm="L-G", control=FALSIFIER["node_f1_above"]["control"])
    _require(idf1["mean_advantage"] is not None and node["mean_advantage"] is not None, "falsifier_metric_undefined")
    reasons = []
    if idf1["mean_advantage"] <= FALSIFIER["idf1_above"]["value"]:
        reasons.append("idf1_not_above_the_rule")
    if node["mean_advantage"] <= FALSIFIER["node_f1_above"]["value"]:
        reasons.append("node_f1_not_above_frozen")
    return {"rule": FALSIFIER, "idf1_gain_over_rule": idf1["mean_advantage"],
            "idf1_gain_over_rule_lower_bound": idf1["lower_bound_one_sided"],
            "node_f1_gain_over_frozen": node["mean_advantage"],
            "node_f1_gain_over_frozen_lower_bound": node["lower_bound_one_sided"],
            "closes": bool(reasons), "reasons": reasons}


def reading(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ceiling = gr_report.comparison(rows, metric="idf1", arm="O-G", control="frozen")["mean_advantage"]
    gain = gr_report.comparison(rows, metric="idf1", arm="L-G", control="frozen")["mean_advantage"]
    node = gr_report.comparison(rows, metric="node_f1", arm="L-G", control="R-G")["mean_advantage"]
    _require(ceiling is not None and gain is not None and node is not None, "reading_metric_undefined")
    share = gain / ceiling if ceiling > 0 else None
    usable = share is not None and share >= READING["share_of_ceiling"] and node >= 0.0
    return {"rule": READING, "idf1_gain": gain, "idf1_gain_of_ceiling": ceiling, "share_of_ceiling": share,
            "node_f1_gain_over_rule": node, "reading": "usable" if usable else "short"}


def mechanism_checks(*, pre_run: Mapping[str, Any] | None, head_sha256: str | None,
                     cache_summaries: Sequence[Mapping[str, Any]], runs_done: Mapping[str, int],
                     houses: int = gr_report.HOUSES) -> dict[str, Any]:
    """``pre_run``: the check file of ``p2_lg.py check``; ``head_sha256``: the head it passed; ``cache_summaries``: the
    ``grouping.json`` of every L-G cache job; ``runs_done``: arm -> succeeded runs."""

    read = sorted({str((s.get("head") or {}).get("sha256")) for s in cache_summaries})
    made = sum(int(s["counts"].get("joins", 0)) for s in cache_summaries)
    failed = sum(int(s["counts"].get("joins_failed", 0)) for s in cache_summaries)
    failed_share = failed / (made + failed) if made + failed else 0.0
    checks = {
        "pre_run": {"passed": bool(pre_run and pre_run.get("passed")),
                    "coverage": (pre_run or {}).get("coverage", {}).get("passed"),
                    "imitation": (pre_run or {}).get("imitation", {}).get("passed")},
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


DIAGNOSTIC_LABEL = ("diagnostic: the pre-run check failed (imitation precision below its limit); the user ruled on "
                    "2026-12-16 to run the closed loop anyway; not a registered read and not evidence of a pass")


def diagnostic(checks: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """``evaluate(rows)`` labelled diagnostic when ``pre_run`` is the only failed check; None otherwise (including when
    every check passed, where the registered effects apply)."""

    failed = sorted(name for name, item in checks["checks"].items() if not item["passed"])
    if failed != ["pre_run"]:
        return None
    return {"label": DIAGNOSTIC_LABEL, "failed_checks": failed, **evaluate(rows)}


def evaluate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    arms = {str(row["arm"]) for row in rows}
    _require(arms == set(ARMS), f"arms_differ:{sorted(arms)}")
    return {"schema_version": SCHEMA_VERSION, "bootstrap": dict(gr_report.BOOTSTRAP),
            "comparisons": {f"{arm} - {control}": {metric: gr_report.comparison(rows, metric=metric, arm=arm, control=control)
                                                   for metric in gr_report.METRICS} for arm, control in COMPARISONS},
            "totals": gr_report.totals(rows), "falsifier": falsifier(rows), "reading": reading(rows)}


__all__ = ["ARMS", "CHECK_LIMITS", "COMPARISONS", "CONTROL", "DIAGNOSTIC_LABEL", "FALSIFIER", "P2LgReportError", "READING", "SCHEMA_VERSION",
           "diagnostic", "evaluate", "falsifier", "mechanism_checks", "reading"]
