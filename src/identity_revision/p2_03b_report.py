"""P2-03b checks, rules and reported quantities (DECISIONS P2-03b-P items 8, 11 and 12).

Rows.  One per job (``job_row``), from a P2-02 job (frozen, O, OG) or a P2-03b job: the first-paper report of the
frozen node audit and the P2 analysis of the run, plus the P2-03b observer's counts::

    {"arm": "B1", "front_end": "instance", "episode_id": "procthor10k-0.1.2-train-00269", "seed": 7,
     "metrics": {"node_f1": 0.861, "idf1": 0.81, "b3_precision": 0.93, "b3_recall": 0.77, "hc10": 0.3, "hc_end": 0.35,
                 "identity_continuity": 0.2, "missing_residual_rate": 0.1, "false_retract_rate": 0.03,
                 "retrieval_success": 0.5},
     "hc_counts": {"events": 3, "kept10": 1, "kept_end": 1}, "counts": {"successor_false_retracts": 0, ...}}

Statistics, imported, not copied: ``lean_teacher.gate_metric`` (two-level house x seed bootstrap with 82-1, 10,000 draws,
seed 20261205, one-sided 95 %), ``lean_teacher.paired_house_bootstrap`` (one seed: houses only) and
``p2_01_core.house_bootstrap_rates`` (pooled event rates).  One episode is one house.  On validation one exclusion
list per metric over every run of every arm present (``lean_teacher.exclusion_over_runs``, as ruling 102-3); a
single-seed comparison excludes the houses where either compared arm is undefined.

Checks on P2-dev (instance, seed 7; item 11):
- C-B1: IDF1 of T-B1 minus frozen >= +0.05 with the house-bootstrap lower bound > 0;
- C-HC: HC@10 of T-HC minus T-B1 >= +0.10 with lower bound > 0, pooled over the P2-dev events (house bootstrap of
  the paired event rates); both arms must see the same events per house;
- item 8: initialisation (b) is used if its T-B1 ceiling has fewer false RETRACTs of successors than (a) and its IDF1
  and node-F1 ceilings (house means) are each at most 0.005 below those of (a); else (a).

Rules on validation (instance, 43 houses, 5 seeds; item 12), in the fixed sequence R-B1 then R-HC (R-HC is evaluated
only when R-B1 passes):
- R-B1: IDF1, B1 - frozen, ``gate_metric`` passed (two-level lower bound > 0 and 82-1) and mean advantage >= half the
  mean advantage of OG - frozen; node F1, B1 - frozen, two-level lower bound > -0.02;
- R-HC: HC@10, (B1+HC) - B1, ``gate_metric`` passed and mean advantage >= +0.10; IDF1, node F1 and B3 precision of
  (B1+HC) - B1 each with two-level lower bound > -0.02.
82-1 holds in the favourable direction only, so it gates the superiority items and is reported for the
non-inferiority items (as P2-03a).  The SAM 2.1 column (seed 7) reports the same differences with the house bootstrap.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

from identity_revision import p2_01_core as core
from identity_revision import p2_03_rule as rule
from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-03b-report-v1"
SEEDS = rule.SEEDS
DEV_SEED = 7
BOOTSTRAP = dict(rule.BOOTSTRAP)
METRICS = {name: direction for name, direction in rule.METRICS.items() if name != "small_only_entities"}
ARMS = ("frozen", "O", "OG", "rule", "rule_hc", "B1", "B1_HC", "T_B1", "T_HC")
C_B1 = {"metric": "idf1", "arm": "T_B1", "control": "frozen", "minimum_gain": 0.05, "lower_bound_above": 0.0}
C_HC = {"metric": "hc10", "arm": "T_HC", "control": "T_B1", "minimum_gain": 0.10, "lower_bound_above": 0.0}
INITIALISATION_MARGIN = 0.005
R_B1 = ({"name": "R-B1 IDF1", "metric": "idf1", "arm": "B1", "control": "frozen", "kind": "superiority",
         "share_of_og": 0.5},
        {"name": "R-B1 node F1", "metric": "node_f1", "arm": "B1", "control": "frozen", "kind": "non_inferiority",
         "lower_bound_above": -0.02})
R_HC = ({"name": "R-HC HC@10", "metric": "hc10", "arm": "B1_HC", "control": "B1", "kind": "superiority",
         "minimum_gain": 0.10},
        *({"name": f"R-HC {metric}", "metric": metric, "arm": "B1_HC", "control": "B1", "kind": "non_inferiority",
           "lower_bound_above": -0.02} for metric in ("idf1", "node_f1", "b3_precision")))
REPORTED = (("rule", "frozen"), ("rule_hc", "frozen"), ("B1", "frozen"), ("B1_HC", "frozen"), ("B1_HC", "B1"),
            ("rule_hc", "rule"), ("OG", "frozen"), ("O", "frozen"), ("T_B1", "frozen"), ("T_HC", "T_B1"),
            ("B1", "T_B1"), ("B1_HC", "T_HC"))


class P2ReportError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ReportError(code)


def job_row(job: Mapping[str, Any], *, arm: str) -> dict[str, Any]:
    """The row of one job: ``job["first_paper"]["report"]`` and ``job["analysis"]`` (P2-02 and P2-03b jobs alike)."""

    _require(arm in ARMS, f"arm_unknown:{arm}")
    report = job["first_paper"]["report"]
    analysis = job["analysis"]
    metrics: dict[str, Any] = {name: (report.get(block) or {}).get(field)
                               for name, (block, field) in rule.FIRST_PAPER_FIELDS.items()}
    metrics.update({name: (analysis.get(block) or {}).get(field) for name, (block, field) in rule.P2_FIELDS.items()})
    _require(set(metrics) == set(METRICS), "row_metrics_differ_from_the_registered_list")
    hc = analysis.get("history_continuity") or {}
    return {"arm": arm, "front_end": str(job["front_end"]), "episode_id": str(job["episode_id"]), "seed": int(job["seed"]),
            "metrics": metrics, "hc_counts": {name: int(hc.get(name) or 0) for name in ("events", "kept10", "kept_end")},
            "counts": dict((job.get("observer") or {}).get("counts") or {})}


def _index(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str, int], Mapping[str, Any]]:
    out: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for row in rows:
        key = (str(row["arm"]), str(row["episode_id"]), int(row["seed"]))
        _require(key not in out, f"row_duplicate:{key}")
        out[key] = row
    return out


def per_house(rows: Sequence[Mapping[str, Any]], *, metric: str, arms: Sequence[str], seeds: Sequence[int]
              ) -> dict[str, dict[str, Any]]:
    """``{house: {"B1:7": value, ...}}`` for the given arms and seeds; every (arm, house, seed) must be present."""

    _require(metric in METRICS, f"metric_unknown:{metric}")
    index = _index(rows)
    houses = sorted({str(row["episode_id"]) for row in rows})
    table: dict[str, dict[str, Any]] = {}
    for house in houses:
        for arm in arms:
            for seed in seeds:
                row = index.get((arm, house, int(seed)))
                _require(row is not None, f"run_missing:{arm}:{house}:{seed}")
                table.setdefault(house, {})[lt.run_key(arm, seed)] = row["metrics"][metric]
    return table


def _exclusions(table: Mapping[str, Mapping[str, Any]]) -> list[str]:
    runs = sorted({key for values in table.values() for key in values})
    return lt.exclusion_over_runs(table, runs=runs)


def house_comparison(rows: Sequence[Mapping[str, Any]], *, metric: str, arm: str, control: str,
                     seed: int = DEV_SEED) -> dict[str, Any]:
    """One seed: the paired house bootstrap of ``arm`` - ``control`` (houses where either is undefined excluded)."""

    table = per_house(rows, metric=metric, arms=(arm, control), seeds=(seed,))
    flat = {house: {arm: values[lt.run_key(arm, seed)], control: values[lt.run_key(control, seed)]}
            for house, values in table.items()}
    excluded = sorted(house for house, values in flat.items() if any(v is None for v in values.values()))
    out = lt.paired_house_bootstrap(flat, arm=arm, control=control, seed=BOOTSTRAP["seed"], direction=METRICS[metric],
                                    iterations=BOOTSTRAP["iterations"], confidence=BOOTSTRAP["confidence_one_sided"],
                                    excluded_houses=excluded)
    return {"metric": metric, **out}


def seeded_comparison(rows: Sequence[Mapping[str, Any]], *, metric: str, arm: str, control: str,
                      arms: Sequence[str] | None = None) -> dict[str, Any]:
    """Five seeds: ``gate_metric`` with one exclusion list over every run of ``arms`` (default: the two compared)."""

    table = per_house(rows, metric=metric, arms=tuple(arms or (arm, control)), seeds=SEEDS)
    return {"metric": metric, **lt.gate_metric(table, direction=METRICS[metric], arm=arm, control=control,
                                               excluded_houses=_exclusions(table), seed=BOOTSTRAP["seed"], seeds=SEEDS,
                                               control_seeded=True, iterations=BOOTSTRAP["iterations"],
                                               confidence=BOOTSTRAP["confidence_one_sided"])}


# --------------------------------------------------------------------------
# P2-dev checks (item 11) and the initialisation (item 8)
# --------------------------------------------------------------------------

def check_c_b1(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    reading = house_comparison(rows, metric=C_B1["metric"], arm=C_B1["arm"], control=C_B1["control"])
    passed = (reading["mean_advantage"] >= C_B1["minimum_gain"] - 1e-12
              and reading["lower_bound_one_sided"] > C_B1["lower_bound_above"])
    return {"check": "C-B1", **C_B1, "reading": reading, "passed": bool(passed),
            "on_failure": "stop before training and ask for a ruling"}


def hc_event_table(rows: Sequence[Mapping[str, Any]], *, arm: str, control: str, seed: int = DEV_SEED,
                   counted: str = "kept10") -> dict[str, tuple[int, int, int]]:
    """``{house: (events, kept by arm, kept by control)}``; both arms must have the same events per house."""

    index = _index(rows)
    houses = sorted({str(row["episode_id"]) for row in rows})
    out = {}
    for house in houses:
        a, c = index.get((arm, house, seed)), index.get((control, house, seed))
        _require(a is not None and c is not None, f"run_missing:{house}")
        _require(a["hc_counts"]["events"] == c["hc_counts"]["events"], f"hc_events_differ:{house}")
        out[house] = (a["hc_counts"]["events"], a["hc_counts"][counted], c["hc_counts"][counted])
    return out


def check_c_hc(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    table = hc_event_table(rows, arm=C_HC["arm"], control=C_HC["control"])
    events = sum(n for n, _, _ in table.values())
    boot = core.house_bootstrap_rates(table, iterations=BOOTSTRAP["iterations"], seed=BOOTSTRAP["seed"],
                                      confidence=BOOTSTRAP["confidence_one_sided"])
    gain, lower = boot["difference"]["point"], boot["difference"]["lower_bound_one_sided"]
    passed = gain >= C_HC["minimum_gain"] - 1e-12 and lower is not None and lower > C_HC["lower_bound_above"]
    return {"check": "C-HC", **C_HC, "events": events, "reading": boot, "passed": bool(passed),
            "on_failure": "the HC arms pause for a ruling"}


def _house_mean(rows: Sequence[Mapping[str, Any]], metric: str) -> float | None:
    values = [row["metrics"][metric] for row in rows if row["metrics"][metric] is not None]
    return sum(values) / len(values) if values else None


def initialisation_choice(rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Item 8 on the T-B1 ceiling of P2-dev (instance, seed 7) under (a) and (b)."""

    houses_a = sorted(str(r["episode_id"]) for r in rows_a)
    _require(houses_a == sorted(str(r["episode_id"]) for r in rows_b), "initialisation_runs_differ_in_houses")
    retracts = {name: sum(int(r["counts"].get("successor_false_retracts", 0)) for r in rows)
                for name, rows in (("a", rows_a), ("b", rows_b))}
    means = {name: {metric: _house_mean(rows, metric) for metric in ("idf1", "node_f1")}
             for name, rows in (("a", rows_a), ("b", rows_b))}
    within = {metric: (means["b"][metric] is not None and means["a"][metric] is not None
                       and means["b"][metric] >= means["a"][metric] - INITIALISATION_MARGIN - 1e-12)
              for metric in ("idf1", "node_f1")}
    use_b = retracts["b"] < retracts["a"] and all(within.values())
    return {"successor_false_retracts": retracts, "ceiling_means": means, "within_margin": within,
            "margin": INITIALISATION_MARGIN, "chosen": "b" if use_b else "a",
            "note": "under (b) the OG bound of R-B1 is re-measured on validation with (b)" if use_b else None}


# --------------------------------------------------------------------------
# validation rules (item 12) and the reported comparisons
# --------------------------------------------------------------------------

def _criterion(rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any], *, og: Mapping[str, Any] | None,
               arms: Sequence[str]) -> dict[str, Any]:
    gate = seeded_comparison(rows, metric=spec["metric"], arm=spec["arm"], control=spec["control"], arms=arms)
    lower = gate.get("lower_bound_two_level")
    if spec["kind"] == "non_inferiority":
        passed = bool(gate.get("evaluable") and lower is not None and lower > spec["lower_bound_above"])
        return {**spec, "gate": gate, "passed": passed}
    point = gate.get("mean_advantage")
    if "share_of_og" in spec:
        _require(og is not None and og.get("evaluable"), "og_bound_not_evaluable")
        needed = spec["share_of_og"] * float(og["mean_advantage"])
    else:
        needed = spec["minimum_gain"]
    passed = bool(gate.get("passed") and point is not None and point >= needed - 1e-12)
    return {**spec, "gate": gate, "needed_point": needed, "passed": passed}


def evaluate_rules(rows: Sequence[Mapping[str, Any]], *, expected_houses: int = 43) -> dict[str, Any]:
    """R-B1, then R-HC (fixed sequence), and the reported comparisons, on the instance validation rows."""

    houses = sorted({str(row["episode_id"]) for row in rows})
    _require(len(houses) == int(expected_houses), f"houses_{len(houses)}_not_{expected_houses}")
    present = {str(row["arm"]) for row in rows}
    arms = tuple(arm for arm in ARMS if arm in present)
    og = seeded_comparison(rows, metric="idf1", arm="OG", control="frozen", arms=arms)
    r_b1 = [_criterion(rows, spec, og=og, arms=arms) for spec in R_B1]
    b1_passed = all(c["passed"] for c in r_b1)
    r_hc = [_criterion(rows, spec, og=og, arms=arms) for spec in R_HC] if b1_passed else []
    reported: dict[str, dict[str, Any]] = {}
    for metric in METRICS:
        for arm, control in REPORTED:
            if arm in present and control in present:
                reported.setdefault(metric, {})[f"{arm}-{control}"] = seeded_comparison(rows, metric=metric, arm=arm,
                                                                                        control=control, arms=arms)
    return {"schema_version": SCHEMA_VERSION, "bootstrap": BOOTSTRAP, "houses": len(houses), "seeds": list(SEEDS),
            "og_bound": og, "r_b1": {"criteria": r_b1, "passed": b1_passed},
            "r_hc": {"criteria": r_hc, "evaluated": b1_passed,
                     "passed": bool(b1_passed and r_hc and all(c["passed"] for c in r_hc))},
            "reported": reported,
            "rule": "fixed sequence: R-B1, then R-HC only if R-B1 passes; superiority items need gate_metric passed "
                    "(lower bound > 0 and 82-1) and the registered point, non-inferiority items a lower bound > -0.02"}


def sam2_column(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The SAM 2.1 column (seed 7): the reported differences with the house bootstrap only."""

    present = {str(row["arm"]) for row in rows}
    out: dict[str, dict[str, Any]] = {}
    for metric in METRICS:
        for arm, control in REPORTED:
            if arm in present and control in present:
                out.setdefault(metric, {})[f"{arm}-{control}"] = house_comparison(rows, metric=metric, arm=arm,
                                                                                  control=control)
    return {"seed": DEV_SEED, "comparisons": out}


def amortization(candidates: Sequence[Mapping[str, Any]], labels: Sequence[Mapping[str, Any]],
                 decisions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per candidate type: rows, positives, accepted, and accepted != positive (the amortization error) of one job."""

    types = {row["candidate_id"]: row["type"] for entry in candidates for row in entry["candidates"]}
    label_of = {cid: bool(label["positive"]) for entry in labels for cid, label in entry["labels"].items()}
    accepted = {cid for entry in decisions for cid in entry["accepted"]}
    out: dict[str, Counter] = {}
    for cid, kind in types.items():
        _require(cid in label_of, f"label_missing:{cid}")
        counts = out.setdefault(kind, Counter())
        counts["rows"] += 1
        counts["positives"] += int(label_of[cid])
        counts["accepted"] += int(cid in accepted)
        counts["disagree"] += int((cid in accepted) != label_of[cid])
        counts["false_accept"] += int(cid in accepted and not label_of[cid])
        counts["missed_positive"] += int(cid not in accepted and label_of[cid])
    return {kind: dict(sorted(counts.items())) for kind, counts in sorted(out.items())}


def sum_counts(blocks: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    total: Counter = Counter()
    for block in blocks:
        for name, value in block.items():
            if isinstance(value, Mapping):
                for inner, count in value.items():
                    total[f"{name}:{inner}"] += int(count)
            else:
                total[name] += int(value)
    return dict(sorted(total.items()))


__all__ = ["ARMS", "BOOTSTRAP", "C_B1", "C_HC", "INITIALISATION_MARGIN", "METRICS", "P2ReportError", "REPORTED", "R_B1",
           "R_HC", "SCHEMA_VERSION", "SEEDS", "amortization", "check_c_b1", "check_c_hc", "evaluate_rules",
           "hc_event_table", "house_comparison", "initialisation_choice", "job_row", "per_house", "sam2_column",
           "seeded_comparison", "sum_counts"]
