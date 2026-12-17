"""GR: the registered reads, mechanism checks and falsifier of the grouped runs, on rows of finished jobs.

Registered in ``docs/reviews/2026-12-16_p2_sam2_gr_registration.md``.  Arms: ``frozen`` (the released P2-03b observe
job of each of the 58 SAM 2.1 P2-dev houses, memory seed 7), ``O-G`` and ``R-G`` (the same frozen memory on the grouped
caches of ``p2_gr_grouping``).  One house is one episode.

Reads.  Per house and arm: the first-paper metrics and the P2 metrics of ``p2_03b_report.METRICS``, the records per
instance and the minority-evidence share.  Differences are arm minus control per house; the mean over houses is the
estimate and the paired house bootstrap of the first paper (``lean_teacher.paired_house_bootstrap``, 10,000 draws,
seed 20261205, one-sided 95 %) gives its lower bound.  A house where the metric is undefined in any arm is excluded
for every comparison of that metric.  Counts (births by subtype, extra records, conflated records) are summed over
houses.

Falsifier (``falsifier``), fixed before any run: GR closes when the mean of O-G minus frozen is below +0.035 IDF1,
or when the mean of O-G minus frozen on node F1 is not above 0.  The estimates decide; the bounds are reported.

Reading of the rule (``rule_reading``), fixed before any run and deciding nothing by itself: R-G is called
``usable`` when it reaches at least half of O-G's IDF1 gain with a node F1 not below frozen, ``short`` otherwise.

Mechanism checks (``mechanism_checks``), thresholds fixed before any run; the effects are not read when one fails:

- ``cache_checks``: every cache job passed its own checks (unchanged frames reproduced, join geometry reproduced);
- ``control_reproduced``: the control replay of the trial house ends in the released final memory;
- ``joins_failed_share``: O-G joins refused for depth support are at most 1 % of the joins planned;
- ``residual_pairs_share``: same-object mask pairs left in the O-G runs are at most 1 % of the frozen runs';
- ``runs_complete``: every house has a succeeded run in every arm.

Rows (``job_row``)::

    {"arm": "O-G", "episode_id": "procthor10k-0.1.2-train-00086", "seed": 7,
     "metrics": {"idf1": 0.512, "node_f1": 0.633, "b3_precision": 0.76, "b3_recall": 0.61, "...": "...",
                 "records_per_instance": 1.31, "minority_evidence_share": 0.17},
     "counts": {"births_F1": 12, "births_F2": 85, "births_F3": 140, "extra_lineages": 61, "instances_in_memory": 148,
                "conflated_records": 22}}
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from identity_revision import p2_02_errors as errors
from identity_revision import p2_03_rule as rule
from identity_revision import p2_03b_report as b_report
from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-gr-report-v1"
ARMS = ("frozen", "O-G", "R-G")
#: rows the L-G reports (p2_lg_report, p2_lgc_report, p2_lg_confirm) also read
ROW_ARMS = (*ARMS, "L-G", "L-G-c", "L-G-s19", "L-G-s31", "L-G-s43", "L-G-s59")
CONTROL = "frozen"
SEED = 7
HOUSES = 58
BOOTSTRAP = dict(rule.BOOTSTRAP)
#: analysis fields read beside the registered metric list: name -> (block, field, direction)
EXTRA = {"records_per_instance": ("fragmentation", "records_per_instance_mean", "lower"),
         "minority_evidence_share": ("conflation", "minority_evidence_share", "lower")}
METRICS = {**b_report.METRICS, **{name: spec[2] for name, spec in EXTRA.items()}}
COMPARISONS = (("O-G", "frozen"), ("R-G", "frozen"), ("R-G", "O-G"))
FALSIFIER = {"arm": "O-G", "control": "frozen", "idf1_minimum_gain": 0.035, "node_f1_above": 0.0}
RULE_READING = {"arm": "R-G", "ceiling": "O-G", "control": "frozen", "share_of_ceiling": 0.5, "node_f1_not_below": 0.0}
CHECK_LIMITS = {"joins_failed_share": 0.01, "residual_pairs_share": 0.01}


class P2GrReportError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2GrReportError(code)


def job_row(job: Mapping[str, Any], *, arm: str) -> dict[str, Any]:
    """The row of one job (``p2_job.json`` of a P2-03b observe job or of a GR run)."""

    _require(arm in ROW_ARMS, f"arm_unknown:{arm}")
    report, analysis = job["first_paper"]["report"], job["analysis"]
    metrics: dict[str, Any] = {name: (report.get(block) or {}).get(field)
                               for name, (block, field) in rule.FIRST_PAPER_FIELDS.items()}
    metrics.update({name: (analysis.get(block) or {}).get(field) for name, (block, field) in rule.P2_FIELDS.items()})
    metrics.update({name: (analysis.get(block) or {}).get(field) for name, (block, field, _) in EXTRA.items()})
    _require(set(metrics) == set(METRICS), "row_metrics_differ_from_the_registered_list")
    fragmentation, conflation = analysis.get("fragmentation") or {}, analysis.get("conflation") or {}
    births = fragmentation.get("births_by_subtype") or {}
    counts = {**{f"births_{name}": int(births.get(name) or 0) for name in errors.BIRTH_SUBTYPES},
              "extra_lineages": int(fragmentation.get("extra_lineages") or 0),
              "instances_in_memory": int(fragmentation.get("instances_in_memory") or 0),
              "conflated_records": int(conflation.get("records") or 0)}
    return {"arm": arm, "episode_id": str(job["episode_id"]), "seed": int(job["seed"]), "metrics": metrics, "counts": counts}


def _by_arm(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Mapping[str, Any]]]:
    out: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        _require(int(row["seed"]) == SEED, f"row_of_another_seed:{row['seed']}")
        house = out.setdefault(str(row["arm"]), {})
        _require(str(row["episode_id"]) not in house, f"row_duplicate:{row['arm']}:{row['episode_id']}")
        house[str(row["episode_id"])] = row
    return out


def comparison(rows: Sequence[Mapping[str, Any]], *, metric: str, arm: str, control: str) -> dict[str, Any]:
    """The paired house bootstrap of ``arm`` against ``control`` on one metric (a positive value favours ``arm``)."""

    _require(metric in METRICS, f"metric_unknown:{metric}")
    table = _by_arm(rows)
    _require(arm in table and control in table, f"arm_without_rows:{arm}:{control}")
    _require(set(table[arm]) == set(table[control]), f"houses_differ:{arm}:{control}")
    houses = sorted(table[arm])
    undefined = sorted(house for house in houses
                       if any(house in table[name] and table[name][house]["metrics"][metric] is None for name in table))
    flat = {house: {arm: table[arm][house]["metrics"][metric], control: table[control][house]["metrics"][metric]}
            for house in houses}
    used = [house for house in houses if house not in undefined]
    if len(used) < 2:  # the metric is defined in fewer than two houses: reported as such, nothing to compare
        return {"metric": metric, "direction": METRICS[metric], "mean": None, "arm": arm, "control": control,
                "houses": len(used), "mean_advantage": None, "lower_bound_one_sided": None,
                "excluded_undefined": len(undefined), "excluded_houses": undefined}
    out = lt.paired_house_bootstrap(flat, arm=arm, control=control, seed=BOOTSTRAP["seed"], direction=METRICS[metric],
                                    iterations=BOOTSTRAP["iterations"], confidence=BOOTSTRAP["confidence_one_sided"],
                                    excluded_houses=undefined)
    means = {name: sum(float(table[name][house]["metrics"][metric]) for house in used) / len(used) for name in (arm, control)}
    return {"metric": metric, "direction": METRICS[metric], "mean": means, **out}


def totals(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """The counts of every arm summed over its houses."""

    out: dict[str, dict[str, int]] = {}
    for arm, houses in _by_arm(rows).items():
        for row in houses.values():
            for name, value in row["counts"].items():
                out.setdefault(arm, {})[name] = out.get(arm, {}).get(name, 0) + int(value)
    return out


def falsifier(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The registered falsifier on the O-G rows: ``closes`` is True when either condition holds."""

    idf1 = comparison(rows, metric="idf1", arm=FALSIFIER["arm"], control=FALSIFIER["control"])
    node = comparison(rows, metric="node_f1", arm=FALSIFIER["arm"], control=FALSIFIER["control"])
    _require(idf1["mean_advantage"] is not None and node["mean_advantage"] is not None, "falsifier_metric_undefined")
    reasons = []
    if idf1["mean_advantage"] < FALSIFIER["idf1_minimum_gain"]:
        reasons.append("idf1_gain_below_minimum")
    if not node["mean_advantage"] > FALSIFIER["node_f1_above"]:
        reasons.append("node_f1_not_above_frozen")
    return {"rule": dict(FALSIFIER), "idf1_gain": idf1["mean_advantage"], "idf1_lower_bound": idf1["lower_bound_one_sided"],
            "node_f1_gain": node["mean_advantage"], "node_f1_lower_bound": node["lower_bound_one_sided"],
            "closes": bool(reasons), "reasons": reasons}


def rule_reading(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The share of O-G's IDF1 gain that R-G reaches, and R-G's node F1 against frozen."""

    spec = RULE_READING
    ceiling = comparison(rows, metric="idf1", arm=spec["ceiling"], control=spec["control"])["mean_advantage"]
    gain = comparison(rows, metric="idf1", arm=spec["arm"], control=spec["control"])["mean_advantage"]
    node = comparison(rows, metric="node_f1", arm=spec["arm"], control=spec["control"])["mean_advantage"]
    share = gain / ceiling if ceiling > 0.0 else None
    usable = share is not None and share >= spec["share_of_ceiling"] and node >= spec["node_f1_not_below"]
    return {"rule": dict(spec), "idf1_gain": gain, "idf1_gain_of_ceiling": ceiling, "share_of_ceiling": share,
            "node_f1_gain": node, "reading": "usable" if usable else "short"}


def same_object_pairs(labels: Mapping[str, str | None]) -> int:
    """Pairs of masks of one frame with the same in-scope label, from a history log's labels
    (``<frame digest>|<fragment ID>`` -> label)."""

    per: dict[tuple[str, str], int] = {}
    for key, label in labels.items():
        if errors.in_scope_instance(label):
            slot = (str(key).split("|", 1)[0], str(label))
            per[slot] = per.get(slot, 0) + 1
    return sum(n * (n - 1) // 2 for n in per.values())


def mechanism_checks(*, cache_summaries: Mapping[str, Sequence[Mapping[str, Any]]], control_identical: bool | None,
                     pairs: Mapping[str, int], runs_done: Mapping[str, int], houses: int = HOUSES) -> dict[str, Any]:
    """The five checks.  ``cache_summaries``: arm -> the ``grouping.json`` of its cache jobs; ``pairs``: arm (and
    ``frozen``) -> same-object pairs summed over houses; ``runs_done``: arm (and ``frozen``) -> succeeded runs."""

    cache_ok = all(len(cache_summaries.get(arm, ())) == houses and all(s["checks_passed"] for s in cache_summaries[arm])
                   for arm in ARMS if arm != CONTROL)
    made = sum(int(s["counts"]["joins"]) for s in cache_summaries.get("O-G", ()))
    failed = sum(int(s["counts"]["joins_failed"]) for s in cache_summaries.get("O-G", ()))
    failed_share = failed / (made + failed) if made + failed else 0.0
    residual = pairs["O-G"] / pairs[CONTROL] if pairs.get(CONTROL) and "O-G" in pairs else None
    checks = {
        "cache_checks": {"passed": bool(cache_ok)},
        "control_reproduced": {"passed": control_identical is True, "final_memory_identical": control_identical},
        "joins_failed_share": {"passed": failed_share <= CHECK_LIMITS["joins_failed_share"], "value": failed_share,
                               "joins": made, "joins_failed": failed, "limit": CHECK_LIMITS["joins_failed_share"]},
        "residual_pairs_share": {"passed": residual is not None and residual <= CHECK_LIMITS["residual_pairs_share"],
                                 "value": residual, "pairs": dict(pairs), "limit": CHECK_LIMITS["residual_pairs_share"]},
        "runs_complete": {"passed": all(int(runs_done.get(arm, 0)) == houses for arm in ARMS), "runs": dict(runs_done),
                          "houses": houses},
    }
    return {"checks": checks, "passed": all(item["passed"] for item in checks.values())}


def evaluate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every registered comparison, the counts, the falsifier and the reading of the rule."""

    table = _by_arm(rows)
    _require(set(table) == set(ARMS), f"arms_differ:{sorted(table)}")
    return {"schema_version": SCHEMA_VERSION, "bootstrap": dict(BOOTSTRAP), "houses": {arm: len(table[arm]) for arm in ARMS},
            "comparisons": {f"{arm} - {control}": {metric: comparison(rows, metric=metric, arm=arm, control=control)
                                                   for metric in METRICS} for arm, control in COMPARISONS},
            "totals": totals(rows), "falsifier": falsifier(rows), "rule_reading": rule_reading(rows)}


__all__ = ["ARMS", "BOOTSTRAP", "CHECK_LIMITS", "COMPARISONS", "CONTROL", "EXTRA", "FALSIFIER", "HOUSES", "METRICS",
           "P2GrReportError", "ROW_ARMS", "RULE_READING", "SCHEMA_VERSION", "SEED", "comparison", "evaluate", "falsifier", "job_row",
           "mechanism_checks", "rule_reading", "same_object_pairs", "totals"]
