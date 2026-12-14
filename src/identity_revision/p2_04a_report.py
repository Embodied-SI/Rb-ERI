"""P2-04-1, Stage A, the ``on`` and ``part_of`` edges: mechanism checks 4 to 6 and 11 and rules R-E and R-P of P2-04-P
Section 7 over job rows.  A pure core: nothing here reads a file.

Planned: reviewed by the user before any run (D-059).  ``ops/p2/p2_04a_job.py`` writes one job row per (front end,
episode, seed) with one block per arm; ``arm_rows`` turns it into one row per arm.  One episode is one house.

Rows (``arm_rows``).  The stored arms of ``p2_04a_arms.ARMS`` carry every metric.  The arms the base observer
evaluates on the same replay (``O-E`` and ``derived.<variant>``, ``p2_04_observer``) carry the edge metric only::

    {"arm": "rule", "stored": true, "front_end": "instance", "split": "p2_dev", "episode_id": "...-00112", "seed": 7,
     "metrics": {"edge_f1": 0.61, "edge_precision": 0.7, "edge_recall": 0.54, "stale_residual_at_10": 0.5,
                 "new_edge_recall_at_10": 0.5, "new_edge_recall_at_end": 1.0, "false_unlink_rate": 0.0,
                 "history_accuracy": 1.0},
     "edge_counts": {...}, "change_counts": {...}, "candidate_recall": {...}, "label_consistency": {...}, ...}

A metric is None in a house where nothing was judged (no change with a held old edge, no decided UNLINK).

Checks on P2-dev (seed 7, one front end at a time; thresholds of Section 7, frozen by the approval of 2026-12-07):

- check 4, candidate recall: distinct observable truth edges that a positive ``on_link`` row named at some tick,
  summed over the houses, at least 0.80.  Read on the ``T-E`` rollout and reported on ``rule``;
- check 5, ceiling and room: the mean per-house edge F1 of ``T-E`` at least 0.70; a head is trained only if ``T-E``
  minus ``rule`` is at least +0.05 with the one-sided 95 % house-bootstrap lower bound above 0 (otherwise the rule is
  the arm, which is an outcome and not a failure);
- check 6, label consistency: per row type, summed over the houses, at least 0.99 on each of the two rollouts.

Rule R-E on validation (instance, 5 seeds; ``lean_teacher.gate_metric``: two-level house x seed bootstrap with 82-1):

- edge F1, method minus the strongest ``derived`` variant: gate passed and mean advantage at least +0.05;
- stale-edge residual rate at 10 frames, method minus ``LinkOnly`` (lower is better): gate passed.

The method is ``learned`` when check 5 left room and ``rule`` otherwise.  Every other comparison is reported.  One
exclusion list per metric over every run of every arm the metric applies to (ruling 102-3).  The SAM 2.1 column (one
seed) reports the same differences with the house bootstrap.

Implementer's readings, proposed, each stated in the report's notes:

1. check 4 is read on the ``T-E`` rollout: an open edge removes its child's link rows, so the rows offered depend on
   the rollout, and the teacher's rollout is the one a learned arm approaches;
2. the 0.70 line of check 5 is the mean per-house F1 (as check 3 of P2-04-0); the F1 of the summed counts is beside it;
3. check 6 must hold on both rollouts, and a row type without a transition does not pass (as an undefined share in
   check 1);
4. the ``derived`` control of R-E is the variant with the highest mean F1 over houses and seeds (ruling R of
   2026-12-07 on check 3: choosing the control after the fact can only make the rule harder to pass);
5. the change metrics enter R-E as per-house rates, so a house without a judged change is excluded for every arm; the
   rates of the summed counts are reported beside them;
6. without trained heads there is no ``LinkOnly`` arm, so the stale-edge criterion of R-E is not evaluable on ``rule``
   and needs a ruling;
7. the false-UNLINK rate is reported per arm and as differences; P2-04-P names no line for it.

The ``part_of`` edge (R3-b).  ``arm_rows(job_row, "part_of")`` reads an arm's ``part_of`` block; its change metrics
are None (P2-04-P Section 6 defines them for ``on``), and checks 4 to 6 read the same way per edge type
(``checks(..., edge_type=...)``).  Asset strata (Section 4 item 3): ``stratum_rows`` sums a row's per-pair counts
over the pairs of one stratum: ``seen`` when the child's or the parent's ``asset_id`` occurs in a training or
selection house, ``unseen`` otherwise.

Rule R-P (instance, 5 seeds): ``part_of`` edge F1 on the unseen-asset stratum, ``learned`` minus ``rule``,
``gate_metric`` passed (two-level lower bound above 0 and 82-1).  It is gated only when the unseen stratum holds at
least ``UNSEEN_MIN_EDGES`` distinct truth edges in at least ``UNSEEN_MIN_HOUSES`` validation houses (Section 7 item 8);
otherwise it is reported by stratum.  Check 11: seen minus unseen edge F1 of the method; above ``LEAKAGE_GAP_MAX`` the
R3 statement is limited to seen assets.

Implementer's readings of R3-b, proposed, each stated in ``NOTES_PART_OF``:

8. an empty ``asset_id`` is no asset: a part (``Type|a|b___k``) has none in the geometry table, so a ``part_of``
   edge's stratum follows its whole's asset;
9. a pair with no asset at either end (no strict-majority instance, or no asset) is unattributed: its false and
   duplicate predictions count in both strata (the conservative side for precision), its true positives and truth
   edges in neither; their counts are reported;
10. the size condition counts distinct truth edges (instance pairs observable in at least one frame) of the unseen
   stratum, read from the truth side of the rows of one arm (the truth is the same for every arm);
11. check 11 compares the mean per-house F1 of the two strata over every (house, seed) where each is defined; the F1
   of the summed counts is beside it;
12. without trained ``part_of`` heads there is no ``learned`` decision of ``part_of`` that differs from ``rule``, so
   R-P is not evaluable and needs a ruling (as reading 6 for R-E).
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Collection, Iterable, Mapping, Sequence

from identity_revision import p2_04_edges as edges
from identity_revision import p2_04a_arms as arms
from identity_revision import p2_04a_candidates as cand
from identity_revision import p2_04a_metrics as metrics
from identity_revision import p2_04a_teacher as teacher
from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-04a-report-v1"
EDGE_TYPE = "on"
ORACLE_ARM = "O-E"
DERIVED_PREFIX = "derived."
CEILING_ARM, RULE_ARM = "T-E", "rule"
CHECK_ARMS = (RULE_ARM, CEILING_ARM)
CEILING_F1_MIN = 0.70
ROOM_MIN = 0.05
#: metric -> direction (higher or lower is better)
EDGE_METRICS = {"edge_f1": "higher", "edge_precision": "higher", "edge_recall": "higher"}
CHANGE_METRICS = {f"stale_residual_at_{metrics.STALE_AT_FRAMES[0]}": "lower", "new_edge_recall_at_10": "higher",
                  "new_edge_recall_at_end": "higher", "false_unlink_rate": "lower", "history_accuracy": "higher"}
METRICS = {**EDGE_METRICS, **CHANGE_METRICS}
STALE_METRIC = f"stale_residual_at_{metrics.STALE_AT_FRAMES[0]}"
R_E_F1_MIN = 0.05
COUNTERFACTUAL_ARM = "LinkOnly"
#: (arm, control) pairs reported for every metric both arms carry; ``derived`` stands for the strongest variant
#: R-P and check 11 (P2-04-P Section 7 items 8 and 11, frozen by the approval of 2026-12-07)
UNSEEN_MIN_EDGES = 100
UNSEEN_MIN_HOUSES = 10
LEAKAGE_GAP_MAX = 0.10
STRATA = ("seen", "unseen")
REPORTED = (("learned", "derived"), ("learned", "rule"), ("learned", "LinkOnly"), ("learned", "persist"),
            ("learned", "NoVersion"), ("learned", "T-E"), ("rule", "derived"), ("persist", "rule"), ("persist", "derived"),
            ("T-E", "rule"), ("T-E", "derived"), ("O-E", "T-E"))
NOTES = {
    "house": "one episode is one house; the bootstrap resamples houses",
    "check_4": "read on the T-E rollout (an open edge removes its child's link rows, so the offered rows depend on the "
               "rollout); the rule rollout is reported",
    "check_5": "the 0.70 line is the mean per-house F1 of T-E; the F1 of the summed counts is beside it",
    "check_6": "must hold on both rollouts; a row type without a transition does not pass",
    "derived": "the control of R-E is the derived variant with the highest mean F1 over houses and seeds",
    "change_metrics": "per-house rates; a house without a judged change is excluded for every arm; the rates of the "
                      "summed counts are beside them",
    "rule_as_method": "without trained heads there is no LinkOnly arm: the stale-edge criterion of R-E is not "
                      "evaluable and needs a ruling",
    "false_unlink": "reported per arm and as differences; P2-04-P names no line for it",
    "stale_up_to_9_frames": "decisions fall on repair ticks, so every arm, T-E included, can hold a stale edge for up "
                            "to 9 frames after a move",
}


NOTES_PART_OF = {
    "empty_asset": "an empty asset_id is no asset: a part has none, so a part_of edge's stratum follows its whole",
    "unattributed": "a pair with no asset at either end: false and duplicate predictions count in both strata, true "
                    "positives and truth edges in neither; the counts are reported",
    "size": "distinct truth edges of the unseen stratum, observable in at least one frame, read from one arm's rows",
    "check_11": "mean per-house F1 of the two strata over every (house, seed) where each is defined; pooled beside it",
    "rule_as_method": "without trained part_of heads R-P is not evaluable and needs a ruling",
    "change_metrics": "the change metrics of P2-04-P Section 6 are of the on edge; part_of rows carry None",
}


class P2EdgeReportError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2EdgeReportError(code)


def applies(metric: str, arm: str) -> bool:
    """Whether ``arm`` carries ``metric``: the evaluated-only arms have the edge metric only; an arm that never
    unlinks has no false-UNLINK rate."""

    _require(metric in METRICS, f"metric_unknown:{metric}")
    if metric in EDGE_METRICS:
        return True
    if arm not in arms.ARMS:
        return False
    return metric != "false_unlink_rate" or arms.ARMS[arm]["unlink"] != "none"


# --------------------------------------------------------------------------
# rows
# --------------------------------------------------------------------------

def amortization(outputs: Mapping[str, Any], edge_type: str = "on") -> dict[str, dict[str, int]]:
    """Per row type of ``edge_type`` in one labelled layer record: rows, positives, accepted and accepted != positive.

    A link row is accepted when the arm's decision chose it, executed or skipped by the selection
    (``decisions[].linked`` and ``skipped``); an unlink row when its edge is in ``decisions[].unlinked``.  A closing
    of the ``persist`` arm without a row is counted in ``closed_without_a_row`` of the ``on`` block (the persistence
    filter closes ``on`` edges only; another type's block counts 0 there).
    """

    _require(bool(outputs["label_rows"]), "amortization_needs_labels")
    _require(edge_type in cand.TYPES_OF, f"edge_type_unknown:{edge_type}")
    labels = {int(entry["tick"]): entry["labels"] for entry in outputs["labels"]}
    decisions = {int(entry["tick"]): entry for entry in outputs["decisions"]}
    out = {kind: Counter() for kind in cand.TYPES_OF[edge_type]}
    extra = 0
    for entry in outputs["candidates"]:
        tick = int(entry["tick"])
        _require(tick in labels and tick in decisions, f"tick_without_labels_or_decision:{tick}")
        decision = decisions[tick]
        chosen = set(decision["linked"]) | set(decision["skipped"])
        closed = set(decision["unlinked"])
        offered = {row["edge_id"] for row in entry["candidates"] if row["type"] in cand.UNLINK_TYPES}
        for row in entry["candidates"]:
            if cand.EDGE_TYPE_OF[row["type"]] != edge_type:
                continue
            positive = bool(labels[tick][row["candidate_id"]]["positive"])
            if row["type"] in cand.UNLINK_TYPES:
                accepted = row["edge_id"] in closed
            else:
                accepted = row["candidate_id"] in chosen
            counts = out[row["type"]]
            counts["rows"] += 1
            counts["positives"] += int(positive)
            counts["accepted"] += int(accepted)
            counts["disagree"] += int(accepted != positive)
            counts["false_accept"] += int(accepted and not positive)
            counts["missed_positive"] += int(positive and not accepted)
        if edge_type == "on":
            extra += len(closed - offered)
    names = ("rows", "positives", "accepted", "disagree", "false_accept", "missed_positive")
    result = {kind: {name: int(counts[name]) for name in names} for kind, counts in out.items()}
    result["closed_without_a_row"] = {"edges": extra}
    return result


def arm_rows(job_row: Mapping[str, Any], edge_type: str = "on") -> list[dict[str, Any]]:
    """One row per arm of one job row and one edge type (module docstring)."""

    _require(edge_type in cand.TYPES_OF, f"edge_type_unknown:{edge_type}")
    base = {"front_end": str(job_row["front_end"]), "split": str(job_row["split"]),
            "episode_id": str(job_row["episode_id"]), "seed": int(job_row["seed"])}
    out = []
    for arm, whole in sorted(job_row["arms"].items()):
        _require(arm in arms.ARMS, f"arm_unknown:{arm}")
        _require(edge_type == "on" or edge_type in whole, f"edge_type_not_in_the_job:{edge_type}")
        entry = whole if edge_type == "on" else whole[edge_type]
        prf = edges.prf(entry["edge_counts"])
        changes = metrics.rates(entry["change_counts"]) if edge_type == "on" else dict.fromkeys(CHANGE_METRICS)
        values = {"edge_f1": prf["f1"], "edge_precision": prf["precision"], "edge_recall": prf["recall"], **changes}
        _require(set(values) == set(METRICS), "row_metrics_differ_from_the_registered_list")
        row = {**base, "arm": arm, "stored": True,
               "metrics": {name: (values[name] if applies(name, arm) else None) for name in METRICS},
               "edge_counts": dict(entry["edge_counts"]),
               "change_counts": dict(entry["change_counts"]) if entry["change_counts"] is not None else None,
               "candidate_recall": entry["candidate_recall"], "label_consistency": entry["label_consistency"],
               "recall_miss": entry["recall_miss"], "amortization": entry["amortization"],
               "violations": int(whole["violations"]), "store_size": whole["store_size"]}
        if edge_type != "on":
            row.update({"edge_type": edge_type, "pairs": list(entry["pairs"])})
        out.append(row)
    base_edges = job_row["base_edges"] if edge_type == "on" else job_row["base_edges_by_type"][edge_type]
    for arm, counts in sorted(base_edges.items()):
        _require(arm == ORACLE_ARM or arm.startswith(DERIVED_PREFIX), f"base_arm_unknown:{arm}")
        prf = edges.prf(counts)
        out.append({**base, "arm": arm, "stored": False,
                    "metrics": {"edge_f1": prf["f1"], "edge_precision": prf["precision"], "edge_recall": prf["recall"]},
                    "edge_counts": dict(counts)})
    return out


def _index(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str, int], Mapping[str, Any]]:
    out: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for row in rows:
        key = (str(row["arm"]), str(row["episode_id"]), int(row["seed"]))
        _require(key not in out, f"row_duplicate:{key}")
        out[key] = row
    return out


def _one_front_end(rows: Sequence[Mapping[str, Any]]) -> str:
    fronts = {str(row["front_end"]) for row in rows}
    _require(len(fronts) == 1, f"rows_of_{len(fronts)}_front_ends")
    return fronts.pop()


def per_house(rows: Sequence[Mapping[str, Any]], *, metric: str, arm_names: Sequence[str], seeds: Sequence[int]
              ) -> dict[str, dict[str, Any]]:
    """``{house: {"rule:7": value, ...}}``; every (arm, house, seed) must be present and carry the metric."""

    index = _index(rows)
    houses = sorted({str(row["episode_id"]) for row in rows})
    table: dict[str, dict[str, Any]] = {house: {} for house in houses}
    for house in houses:
        for arm in arm_names:
            _require(applies(metric, arm), f"metric_not_of_this_arm:{metric}:{arm}")
            for seed in seeds:
                row = index.get((arm, house, int(seed)))
                _require(row is not None, f"run_missing:{arm}:{house}:{seed}")
                table[house][lt.run_key(arm, seed)] = row["metrics"][metric]
    return table


def pooled(rows: Sequence[Mapping[str, Any]], arm: str) -> dict[str, Any]:
    """The metric of the counts summed over every row of ``arm`` (houses and seeds)."""

    mine = [row for row in rows if row["arm"] == arm]
    total = edges.empty_counts()
    for row in mine:
        edges.add_counts(total, row["edge_counts"])
    out: dict[str, Any] = {"runs": len(mine), "edge_counts": dict(total), "edge": edges.prf(total)}
    if arm in arms.ARMS and all(row["change_counts"] is not None for row in mine):   # part_of rows carry none
        changes: dict[str, Any] = {}
        for row in mine:
            metrics.add_counts(changes, row["change_counts"])
        if mine:
            out.update({"change_counts": changes, "change": metrics.rates(changes)})
    return out


def _mean(values: Iterable[float | None]) -> float | None:
    kept = [float(v) for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def house_comparison(rows: Sequence[Mapping[str, Any]], *, metric: str, arm: str, control: str, seed: int,
                     bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    """One seed of runs (``run_seed``): the paired house bootstrap of ``arm`` minus ``control``; a house where either
    is undefined is excluded and listed.  ``seed`` in the result is the bootstrap's."""

    table = per_house(rows, metric=metric, arm_names=(arm, control), seeds=(seed,))
    flat = {house: {arm: values[lt.run_key(arm, seed)], control: values[lt.run_key(control, seed)]}
            for house, values in table.items()}
    excluded = sorted(house for house, values in flat.items() if any(v is None for v in values.values()))
    base = {"metric": metric, "arm": arm, "control": control, "run_seed": int(seed)}
    if len(flat) - len(excluded) < 2:
        return {**base, "houses": len(flat) - len(excluded), "mean_advantage": None, "lower_bound_one_sided": None,
                "excluded_houses": excluded, "reason": "fewer_than_two_houses"}
    return {**base, **lt.paired_house_bootstrap(
        flat, arm=arm, control=control, seed=int(bootstrap["seed"]), direction=METRICS[metric],
        iterations=int(bootstrap["iterations"]), confidence=float(bootstrap["confidence_one_sided"]),
        excluded_houses=excluded)}


def seeded_comparison(rows: Sequence[Mapping[str, Any]], *, metric: str, arm: str, control: str, seeds: Sequence[int],
                      bootstrap: Mapping[str, Any], present: Sequence[str]) -> dict[str, Any]:
    """Several seeds: ``gate_metric`` with the metric's one exclusion list over every run of the arms in ``present``
    that carry it."""

    carriers = tuple(name for name in present if applies(metric, name))
    _require(arm in carriers and control in carriers, f"metric_not_of_this_pair:{metric}:{arm}:{control}")
    table = per_house(rows, metric=metric, arm_names=carriers, seeds=seeds)
    runs = sorted({key for values in table.values() for key in values})
    return {"metric": metric, "exclusion_arms": list(carriers),
            **lt.gate_metric(table, direction=METRICS[metric], arm=arm, control=control,
                             excluded_houses=lt.exclusion_over_runs(table, runs=runs), seed=int(bootstrap["seed"]),
                             seeds=tuple(int(s) for s in seeds), control_seeded=True,
                             iterations=int(bootstrap["iterations"]), confidence=float(bootstrap["confidence_one_sided"]))}


# --------------------------------------------------------------------------
# checks 4 to 6 (P2-dev, one seed)
# --------------------------------------------------------------------------

def _stored(rows: Sequence[Mapping[str, Any]], arm: str) -> list[Mapping[str, Any]]:
    found = sorted((row for row in rows if row["arm"] == arm), key=lambda row: str(row["episode_id"]))
    _require(len(found) > 0, f"no_rows_of_arm:{arm}")
    _require(all(row["candidate_recall"] is not None for row in found), f"rows_without_labels:{arm}")
    return found


def check_candidate_recall(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Check 4 (module docstring).  The count is of distinct truth edges per house, summed over the houses."""

    out: dict[str, Any] = {"min": teacher.CANDIDATE_RECALL_MIN, "read_on": CEILING_ARM, "arms": {}}
    for arm in CHECK_ARMS:
        mine = _stored(rows, arm)
        observable = sum(int(row["candidate_recall"]["truth_observable"]) for row in mine)
        offered = sum(int(row["candidate_recall"]["offered"]) for row in mine)
        miss: Counter = Counter()
        for row in mine:
            miss.update({name: int(value) for name, value in row["recall_miss"].items()})
        out["arms"][arm] = {"houses": len(mine), "truth_observable": observable, "offered": offered,
                            "recall": offered / observable if observable else None,
                            "houses_below": sorted(str(row["episode_id"]) for row in mine
                                                   if row["candidate_recall"]["recall"] is not None
                                                   and row["candidate_recall"]["recall"] < teacher.CANDIDATE_RECALL_MIN),
                            "recall_miss": dict(sorted(miss.items()))}
    recall = out["arms"][CEILING_ARM]["recall"]
    out["passed"] = recall is not None and recall >= teacher.CANDIDATE_RECALL_MIN
    return out


def check_ceiling(rows: Sequence[Mapping[str, Any]], *, seed: int, bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    """Check 5 (module docstring).  ``passed`` is the 0.70 line; ``train_heads`` is the room for learning."""

    table = per_house(rows, metric="edge_f1", arm_names=CHECK_ARMS, seeds=(seed,))
    ceiling = [values[lt.run_key(CEILING_ARM, seed)] for values in table.values()]
    mean = _mean(ceiling)
    room = house_comparison(rows, metric="edge_f1", arm=CEILING_ARM, control=RULE_ARM, seed=seed, bootstrap=bootstrap)
    has_room = room["mean_advantage"] is not None and room["mean_advantage"] >= ROOM_MIN \
        and room["lower_bound_one_sided"] > 0.0
    return {"ceiling_arm": CEILING_ARM, "f1_min": CEILING_F1_MIN, "mean_house_f1": mean,
            "houses": len(table), "houses_undefined": sum(1 for v in ceiling if v is None),
            "pooled": {arm: pooled(rows, arm)["edge"] for arm in CHECK_ARMS},
            "room": room, "room_min": ROOM_MIN, "train_heads": bool(has_room),
            "arm_of_the_type": "learned" if has_room else RULE_ARM,
            "passed": mean is not None and mean >= CEILING_F1_MIN}


def check_label_consistency(rows: Sequence[Mapping[str, Any]], edge_type: str = EDGE_TYPE) -> dict[str, Any]:
    """Check 6 (module docstring), over the row types of ``edge_type``."""

    out: dict[str, Any] = {"min": teacher.CONSISTENCY_MIN, "arms": {}}
    passed = True
    for arm in CHECK_ARMS:
        block: dict[str, Any] = {}
        for kind in cand.TYPES_OF[edge_type]:
            total: Counter = Counter()
            for row in _stored(rows, arm):
                total.update({name: int(value) for name, value in row["label_consistency"][kind].items()
                              if name != "consistency"})
            consistent = total["kept"] + total["changed_with_truth"]
            share = consistent / total["transitions"] if total["transitions"] else None
            block[kind] = {**{name: int(total[name]) for name in ("transitions", "kept", "changed_with_truth", "changed_alone")},
                           "consistency": share}
            passed = passed and share is not None and share >= teacher.CONSISTENCY_MIN
        out["arms"][arm] = block
    out["passed"] = passed
    return out


def base_context(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The arms the base observer evaluated on the same replays (check 3's quantities, for the reader)."""

    names = sorted({str(row["arm"]) for row in rows if not row["stored"]})
    return {arm: {"mean_house_f1": _mean(row["metrics"]["edge_f1"] for row in rows if row["arm"] == arm),
                  "pooled": pooled(rows, arm)["edge"]} for arm in names}


def checks(rows: Sequence[Mapping[str, Any]], *, seed: int, bootstrap: Mapping[str, Any],
           edge_type: str = EDGE_TYPE) -> dict[str, Any]:
    """Checks 4 to 6 over the ceiling rows of one front end and one edge type (``rule`` and ``T-E`` on P2-dev)."""

    front = _one_front_end(rows)
    four, five, six = check_candidate_recall(rows), check_ceiling(rows, seed=seed, bootstrap=bootstrap), \
        check_label_consistency(rows, edge_type)
    violations = sum(int(row["violations"]) for row in rows if row["stored"])
    return {"schema_version": SCHEMA_VERSION, "edge_type": edge_type, "front_end": front, "seed": int(seed),
            "houses": len({str(row["episode_id"]) for row in rows}),
            "check_4_candidate_recall": four, "check_5_ceiling": five, "check_6_label_consistency": six,
            "base_arms": base_context(rows), "invariant_violations": violations,
            "passed": bool(four["passed"] and five["passed"] and six["passed"] and violations == 0),
            "train_heads": bool(five["train_heads"]), "notes": NOTES}


# --------------------------------------------------------------------------
# rule R-E and the reported comparisons (validation)
# --------------------------------------------------------------------------

def strongest_derived(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The ``derived`` variant with the highest mean edge F1 over houses and seeds (ties by name)."""

    names = sorted({str(row["arm"]) for row in rows if str(row["arm"]).startswith(DERIVED_PREFIX)})
    _require(len(names) > 0, "no_derived_rows")
    means = {arm: _mean(row["metrics"]["edge_f1"] for row in rows if row["arm"] == arm) for arm in names}
    _require(all(value is not None for value in means.values()), "derived_f1_undefined_everywhere")
    return {"arm": sorted(names, key=lambda arm: (-means[arm], arm))[0], "mean_f1": means}


def _resolve(name: str, derived: str) -> str:
    return derived if name == "derived" else name


def _compare(rows: Sequence[Mapping[str, Any]], *, metric: str, arm: str, control: str, seeds: Sequence[int],
             bootstrap: Mapping[str, Any], present: Sequence[str]) -> dict[str, Any]:
    if len(seeds) == 1:
        return house_comparison(rows, metric=metric, arm=arm, control=control, seed=seeds[0], bootstrap=bootstrap)
    return seeded_comparison(rows, metric=metric, arm=arm, control=control, seeds=seeds, bootstrap=bootstrap, present=present)


def reported(rows: Sequence[Mapping[str, Any]], *, seeds: Sequence[int], bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    """Every pair of ``REPORTED`` whose two arms are present, for every metric both carry.  Several seeds: the
    two-level gate reading; one seed: the house bootstrap."""

    present = sorted({str(row["arm"]) for row in rows})
    derived = strongest_derived(rows)["arm"]
    out: dict[str, dict[str, Any]] = {}
    for metric in METRICS:
        for arm, control in REPORTED:
            a, c = _resolve(arm, derived), _resolve(control, derived)
            if a in present and c in present and applies(metric, a) and applies(metric, c):
                out.setdefault(metric, {})[f"{a}-{c}"] = _compare(rows, metric=metric, arm=a, control=c, seeds=seeds,
                                                                  bootstrap=bootstrap, present=present)
    return out


def evaluate_r_e(rows: Sequence[Mapping[str, Any]], *, method: str, seeds: Sequence[int], bootstrap: Mapping[str, Any],
                 expected_houses: int | None = None) -> dict[str, Any]:
    """Rule R-E on the validation rows of one front end (module docstring).  ``method``: ``learned`` or ``rule``."""

    _require(method in ("learned", RULE_ARM), f"method_unknown:{method}")
    _require(len(seeds) >= 2, "r_e_needs_the_seeds_of_the_two_level_bootstrap")
    front = _one_front_end(rows)
    houses = sorted({str(row["episode_id"]) for row in rows})
    _require(expected_houses is None or len(houses) == int(expected_houses), f"houses_{len(houses)}_not_{expected_houses}")
    present = sorted({str(row["arm"]) for row in rows})
    _require(method in present, f"method_rows_missing:{method}")
    derived = strongest_derived(rows)
    f1 = seeded_comparison(rows, metric="edge_f1", arm=method, control=derived["arm"], seeds=seeds, bootstrap=bootstrap,
                           present=present)
    point = f1.get("mean_advantage")
    criteria = [{"name": "R-E edge F1", "metric": "edge_f1", "arm": method, "control": derived["arm"],
                 "minimum_gain": R_E_F1_MIN, "gate": f1,
                 "passed": bool(f1.get("passed") and point is not None and point >= R_E_F1_MIN - 1e-12)}]
    if COUNTERFACTUAL_ARM in present and method == "learned":
        stale = seeded_comparison(rows, metric=STALE_METRIC, arm=method, control=COUNTERFACTUAL_ARM, seeds=seeds,
                                  bootstrap=bootstrap, present=present)
        criteria.append({"name": "R-E stale-edge residual", "metric": STALE_METRIC, "arm": method,
                         "control": COUNTERFACTUAL_ARM, "gate": stale, "passed": bool(stale.get("passed"))})
    else:
        criteria.append({"name": "R-E stale-edge residual", "metric": STALE_METRIC, "arm": method,
                         "control": COUNTERFACTUAL_ARM, "gate": None, "passed": False, "evaluable": False,
                         "reason": NOTES["rule_as_method"] if method == RULE_ARM else "no LinkOnly rows"})
    return {"schema_version": SCHEMA_VERSION, "rule": "R-E", "edge_type": EDGE_TYPE, "front_end": front, "method": method,
            "houses": len(houses), "seeds": [int(s) for s in seeds], "bootstrap": dict(bootstrap),
            "derived": derived, "criteria": criteria, "passed": all(c["passed"] for c in criteria),
            "needs_ruling": any(c.get("evaluable") is False for c in criteria),
            "reported": reported(rows, seeds=seeds, bootstrap=bootstrap),
            "pooled": {arm: pooled(rows, arm) for arm in present}, "notes": NOTES,
            "statement": "superiority items need gate_metric passed (two-level lower bound above 0 and 82-1); the F1 "
                         "item also needs the registered point"}


def column(rows: Sequence[Mapping[str, Any]], *, seed: int, bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    """A one-seed column (SAM 2.1): the reported differences with the house bootstrap, no rule."""

    present = sorted({str(row["arm"]) for row in rows})
    return {"schema_version": SCHEMA_VERSION, "edge_type": EDGE_TYPE, "front_end": _one_front_end(rows), "seed": int(seed),
            "houses": len({str(row["episode_id"]) for row in rows}), "derived": strongest_derived(rows),
            "reported": reported(rows, seeds=(int(seed),), bootstrap=bootstrap),
            "pooled": {arm: pooled(rows, arm) for arm in present}, "notes": NOTES}


# --------------------------------------------------------------------------
# asset strata, rule R-P and check 11 (R3-b, the part_of edge)
# --------------------------------------------------------------------------

def seen_assets(job_rows: Iterable[Mapping[str, Any]], houses: Iterable[str]) -> list[str]:
    """Every asset of the job rows of ``houses`` (the training and selection houses): the seen assets."""

    wanted = {str(house) for house in houses}
    found: set[str] = set()
    covered: set[str] = set()
    for row in job_rows:
        if str(row["episode_id"]) in wanted:
            _require("assets" in row, f"job_row_without_assets:{row['episode_id']}")
            found.update(str(asset) for asset in row["assets"]["house"] if asset)
            covered.add(str(row["episode_id"]))
    _require(covered == wanted, f"houses_without_a_job_row:{sorted(wanted - covered)}")
    return sorted(found)


def pair_stratum(pair: Mapping[str, Any], assets: Mapping[str, str], seen: Collection[str]) -> str:
    """``seen``, ``unseen`` or ``unattributed`` for one pair row (module docstring, readings 8 and 9)."""

    known = [assets.get(str(pair[end])) for end in ("child_instance", "parent_instance") if pair[end] != metrics.UNKNOWN]
    known = [asset for asset in known if asset]
    if not known:
        return "unattributed"
    return "seen" if any(asset in seen for asset in known) else "unseen"


def stratum_counts(row: Mapping[str, Any], assets: Mapping[str, str], seen: Collection[str]) -> dict[str, dict[str, int]]:
    """The edge counts of one arm row per stratum, with the unattributed pairs (reading 9)."""

    out = {name: dict.fromkeys(metrics.PAIR_FIELDS, 0) for name in (*STRATA, "unattributed")}
    for pair in row["pairs"]:
        into = out[pair_stratum(pair, assets, seen)]
        for name in metrics.PAIR_FIELDS:
            into[name] += int(pair[name])
    for name in STRATA:
        for field in ("duplicates", "false"):
            out[name][field] += out["unattributed"][field]
    for counts in out.values():
        counts["predicted"] = counts["tp"] + counts["duplicates"] + counts["false"]
    return out


def _stratum_prf(counts: Mapping[str, int]) -> dict[str, float | None]:
    tp, predicted, truth = int(counts["tp"]), int(counts["predicted"]), int(counts["truth_observable"])
    return {"precision": tp / predicted if predicted else None, "recall": tp / truth if truth else None,
            "f1": 2.0 * tp / (predicted + truth) if predicted + truth else None}


def _pooled_stratum(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    total = dict.fromkeys((*metrics.PAIR_FIELDS, "predicted"), 0)
    runs = 0
    for row in rows:
        runs += 1
        for field in total:
            total[field] += int(row["edge_counts"][field])
    return {"runs": runs, "edge_counts": total, "edge": _stratum_prf(total)}


def stratum_rows(rows: Sequence[Mapping[str, Any]], assets_by_house: Mapping[str, Mapping[str, str]],
                 seen: Collection[str], stratum: str) -> list[dict[str, Any]]:
    """The stored arms' ``part_of`` rows restricted to one stratum, in the row form the comparisons read."""

    _require(stratum in STRATA, f"stratum_unknown:{stratum}")
    out = []
    for row in rows:
        if not row["stored"]:
            continue
        _require("pairs" in row, f"row_without_pair_counts:{row['arm']}:{row['episode_id']}")
        counts = stratum_counts(row, assets_by_house[str(row["episode_id"])], seen)[stratum]
        prf = _stratum_prf(counts)
        out.append({**{name: row[name] for name in ("front_end", "split", "episode_id", "seed", "arm", "stored")},
                    "stratum": stratum, "edge_counts": counts,
                    "metrics": {"edge_f1": prf["f1"], "edge_precision": prf["precision"], "edge_recall": prf["recall"],
                                **dict.fromkeys(CHANGE_METRICS)}})
    return out


def unseen_size(rows: Sequence[Mapping[str, Any]], assets_by_house: Mapping[str, Mapping[str, str]],
                seen: Collection[str], *, arm: str = RULE_ARM) -> dict[str, Any]:
    """Reading 10: distinct truth edges of the unseen stratum per house, read from the rows of ``arm`` (one seed)."""

    mine = [row for row in rows if row["arm"] == arm]
    _require(len(mine) > 0, f"no_rows_of_arm:{arm}")
    first_seed = min(int(row["seed"]) for row in mine)
    per_house: dict[str, int] = {}
    for row in mine:
        if int(row["seed"]) != first_seed:
            continue
        assets = assets_by_house[str(row["episode_id"])]
        per_house[str(row["episode_id"])] = sum(1 for pair in row["pairs"] if int(pair["truth_observable"]) > 0
                                                and pair_stratum(pair, assets, seen) == "unseen")
    edges_total = sum(per_house.values())
    houses = sum(1 for n in per_house.values() if n > 0)
    return {"read_on": arm, "seed": first_seed, "edges": edges_total, "houses_with_edges": houses,
            "edges_min": UNSEEN_MIN_EDGES, "houses_min": UNSEEN_MIN_HOUSES,
            "gated": edges_total >= UNSEEN_MIN_EDGES and houses >= UNSEEN_MIN_HOUSES, "per_house": dict(sorted(per_house.items()))}


def check_leakage(rows: Sequence[Mapping[str, Any]], assets_by_house: Mapping[str, Mapping[str, str]],
                  seen: Collection[str], *, method: str) -> dict[str, Any]:
    """Check 11 (reading 11): seen minus unseen edge F1 of ``method``."""

    strata = {name: [row for row in stratum_rows(rows, assets_by_house, seen, name) if row["arm"] == method]
              for name in STRATA}
    keyed = {name: {(row["episode_id"], row["seed"]): row["metrics"]["edge_f1"] for row in found}
             for name, found in strata.items()}
    both = sorted(key for key in keyed["seen"] if keyed["seen"][key] is not None and keyed["unseen"].get(key) is not None)
    means = {name: _mean(keyed[name][key] for key in both) for name in STRATA}
    pooled_f1 = {name: _pooled_stratum(found) for name, found in strata.items()}
    gap = means["seen"] - means["unseen"] if None not in means.values() else None
    return {"method": method, "runs_in_both": len(both), "mean_house_f1": means, "gap": gap,
            "gap_max": LEAKAGE_GAP_MAX, "pooled": pooled_f1,
            "limited_to_seen_assets": gap is not None and gap > LEAKAGE_GAP_MAX,
            "statement": "check 11 limits the R3 statement to seen assets when the gap is above the line; it fails no run"}


def evaluate_r_p(rows: Sequence[Mapping[str, Any]], *, assets_by_house: Mapping[str, Mapping[str, str]],
                 seen: Collection[str], method: str, seeds: Sequence[int], bootstrap: Mapping[str, Any],
                 expected_houses: int | None = None) -> dict[str, Any]:
    """Rule R-P on the ``part_of`` validation rows of one front end (module docstring).  ``method``: ``learned`` when
    check 5 left room on ``part_of``, ``rule`` otherwise (then R-P is not evaluable, reading 12)."""

    _require(method in ("learned", RULE_ARM), f"method_unknown:{method}")
    _require(len(seeds) >= 2, "r_p_needs_the_seeds_of_the_two_level_bootstrap")
    _require(all(row.get("edge_type") == "part_of" for row in rows if row["stored"]), "r_p_reads_part_of_rows")
    front = _one_front_end(rows)
    houses = sorted({str(row["episode_id"]) for row in rows})
    _require(expected_houses is None or len(houses) == int(expected_houses), f"houses_{len(houses)}_not_{expected_houses}")
    _require(set(houses) <= set(assets_by_house), "houses_without_assets")
    seen = set(seen)
    size = unseen_size(rows, assets_by_house, seen)
    by_stratum = {name: stratum_rows(rows, assets_by_house, seen, name) for name in STRATA}
    present = sorted({str(row["arm"]) for row in by_stratum["unseen"]})
    out: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "rule": "R-P", "edge_type": "part_of", "front_end": front,
                           "method": method, "houses": len(houses), "seeds": [int(s) for s in seeds],
                           "bootstrap": dict(bootstrap), "seen_assets": len(seen), "unseen_size": size,
                           "notes": NOTES_PART_OF}
    if method == RULE_ARM or "learned" not in present:
        out.update({"criterion": None, "passed": False, "evaluable": False, "needs_ruling": True,
                    "reason": NOTES_PART_OF["rule_as_method"] if method == RULE_ARM else "no learned rows"})
    else:
        gate = seeded_comparison(by_stratum["unseen"], metric="edge_f1", arm="learned", control=RULE_ARM, seeds=seeds,
                                 bootstrap=bootstrap, present=present)
        out.update({"criterion": {"name": "R-P part_of edge F1, unseen assets", "arm": "learned", "control": RULE_ARM,
                                  "gate": gate},
                    "evaluable": True, "gated": size["gated"], "needs_ruling": False,
                    "passed": bool(size["gated"] and gate.get("passed")),
                    "seen": seeded_comparison(by_stratum["seen"], metric="edge_f1", arm="learned", control=RULE_ARM,
                                              seeds=seeds, bootstrap=bootstrap, present=present)})
        if not size["gated"]:
            out["statement"] = "the unseen stratum is below the size condition: R-P is reported by stratum, not gated"
    out["check_11_leakage"] = check_leakage(rows, assets_by_house, seen, method=method)
    out["pooled"] = {name: {arm: _pooled_stratum([r for r in found if r["arm"] == arm])
                            for arm in sorted({str(r["arm"]) for r in found})} for name, found in by_stratum.items()}
    return out


def sum_blocks(blocks: Iterable[Mapping[str, Any] | None]) -> dict[str, Any]:
    """Nested sums of integer counts (``recall_miss``, ``amortization``); None blocks are skipped."""

    total: dict[str, Any] = {}

    def add(into: dict[str, Any], block: Mapping[str, Any]) -> None:
        for name, value in block.items():
            if isinstance(value, Mapping):
                add(into.setdefault(name, {}), value)
            else:
                into[name] = int(into.get(name, 0)) + int(value)

    for block in blocks:
        if block is not None:
            add(total, block)
    return total


__all__ = ["CEILING_F1_MIN", "CHECK_ARMS", "LEAKAGE_GAP_MAX", "METRICS", "NOTES", "NOTES_PART_OF", "P2EdgeReportError",
           "REPORTED", "ROOM_MIN", "R_E_F1_MIN", "SCHEMA_VERSION", "STRATA", "UNSEEN_MIN_EDGES", "UNSEEN_MIN_HOUSES",
           "amortization", "applies", "arm_rows", "base_context", "check_candidate_recall", "check_ceiling",
           "check_label_consistency", "check_leakage", "checks", "column", "evaluate_r_e", "evaluate_r_p",
           "house_comparison", "pair_stratum", "per_house", "pooled", "reported", "seeded_comparison", "seen_assets",
           "stratum_counts", "stratum_rows", "strongest_derived", "sum_blocks", "unseen_size"]
