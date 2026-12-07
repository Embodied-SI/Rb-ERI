"""P2-02i: memory-level reading of the HC-M scoring cells and of the SAM 2.1 s1 rule on P2-dev (DECISIONS P2-03b-P
item 13, amended 2026-12-07; stage P2-S2).

Open loop and descriptive, with registered selection rules.  The frozen memory of P2-dev (seed 7) runs with the
P2-03b observer in the ``observe`` arm (no repair); this module is its ``reading`` hook.  Truth (the observer's private
labels) only judges what the public memory offers: it never chooses a record, a partner or a score.

(a) HC-M cells.  At every repair tick the hook stores, for every young record Y (``p2_03b_candidates.is_young``), its
evidence keys and, under each of the six cells {FP, CP} x {R0, R1, R2}, its top-ranked HC partner
(``p2_03b_candidates.hc_partner``; best score, ties to the smaller record ID) with that partner's majority label::

    {"tick": 500, "young": {"e41": {"keys": ["<digest>|fragment:0003", ...],
                                    "top": {"CP-R1": {"partner": "e7", "score": 0.731, "majority": "Laptop|surface|7|46"},
                                            ...}}}}

After the run, ``event_rows`` joins these with the ruling 102-0 events (object X, tick t, reappearance key k): at each
repair tick r with t <= r <= t + 10, the young record holding k (if any) and its top partner per cell, classed as X,
same type, other type or structural (``p2_02h_gallery.competitor_class``) or unlabelled.  An event row has the
P2-02h shape so that the P2-02h readings and the registered rule (items 6 and 7) apply unchanged: per cell, "x" is the
best top-partner score over the window among ticks whose top partner is X (``NO_SCORE`` when there is none) and
"max"[class] the best top-partner score among ticks whose top partner is of that class (None when there is none).
A memory-level row has one value per event, so every offset k = 0..10 carries it; only k = 10 is read.

- Recall(tau): the event's young holder has, at some repair tick of the window, its top-ranked partner of majority X
  at score >= tau.  FA_x(tau): ... a top-ranked partner of another type or structural at score >= tau.  Same-type
  false acceptance is reported.  Baseline FP-R0 at 0.60; tau*, the carry rule and the house bootstrap are
  ``p2_02h_gallery.registered_rule`` (houses = episodes).
- Decision (``hc_decision``).  Instance: CP-R1 at its tau* if CP-R1 is carried and no other cell is carried with a
  larger recall gain; otherwise a ruling.  SAM 2.1: the carried cell with the largest recall gain at its tau* (ties:
  R0, R1, R2, then FP before CP); if none is carried the SAM 2.1 column runs no HC arm.

(b) SAM 2.1 same-frame pairs.  Every frame: all pairs of its fragments by mask relation (nested, overlapping, touching,
apart; ``p2_03b_candidates.frame_relations``) and by label (same instance, different instances, ambiguous when either
label is missing).  The decision population is the pairs of one record's views in one frame at the repair ticks (the
pairs s1 counts), each pair counted once.  The s1 rule (apart pairs only) stands if it excludes at least 50 % of the
same-instance pairs and keeps at least 80 % of the different-instance pairs; otherwise the SAM 2.1 column drops s1
(``s1_decision``).  Both tables are reported.

(c) Views at the repair tick (amendment of 2026-12-07; descriptive only).  For each event, r is the last repair tick
of the window [t, t + 10]; the holder is the young holder of (a) at r (the record recall reads; smallest ID when two
young records hold the key); ``views_held`` is the number of distinct frame ticks in [t, r] at which it has evidence,
and ``frames_elapsed`` = r - t + 1.  An event without a young holder at r goes to the ``none`` bin of both quantities
(review of 2026-12-07, item 21).  The hook stores, at every repair tick, each eligible record's keys of the last 11
ticks (``recent``) for this.  ``views_breakdown`` reports recall, FA_x and
same-type FA of every carried cell at its tau* and of the baseline FP-R0 at 0.60, binned by each quantity separately
(``VIEW_BINS``), with event counts per bin.  It feeds neither tau*, the carry rule, ``hc_young_max_age_ticks`` nor the
repair cadence.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Any, Iterable, Mapping, Sequence

from identity_revision import p2_02h_gallery as gallery
from identity_revision import p2_03b_candidates as cands

SCHEMA_VERSION = "p2-02i-reading-v1"
WINDOW_TICKS = gallery.QUERY_OFFSETS
NO_SCORE = -1.0
PARTNER_CLASSES = ("x", *gallery.CLASSES, "unlabelled")
LABEL_CLASSES = ("same_instance", "different_instances", "ambiguous")
S1_EXCLUDE_SAME_MIN = 0.50
S1_KEEP_DIFFERENT_MIN = 0.80
INSTANCE_CELL = "CP-R1"
RULE_ORDER = ("R0", "R1", "R2")
VIEW_BINS = ((1, 1), (2, 3), (4, 6), (7, 11))
VIEW_QUANTITIES = ("views_held", "frames_elapsed")


class P2ReadingError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ReadingError(code)


def protocol_constants() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "window_ticks": WINDOW_TICKS, "cells": list(gallery.CELLS),
            "tau_grid": list(gallery.TAU_GRID), "baseline_cell": gallery.BASELINE_CELL,
            "baseline_tau": gallery.BASELINE_TAU, "minimum_gain": gallery.MINIMUM_GAIN, "instance_cell": INSTANCE_CELL,
            "s1_exclude_same_min": S1_EXCLUDE_SAME_MIN, "s1_keep_different_min": S1_KEEP_DIFFERENT_MIN,
            "view_bins": [list(b) for b in VIEW_BINS]}


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    _require(dict((protocol.get("p2_02i") or {}).get("constants") or {}) == protocol_constants(), "protocol_p2_02i_differs")


def majority_label(keys: Iterable[str], labels: Mapping[str, str | None]) -> str | None:
    """The most frequent label of the keys (ties to the smaller label); None when no key is labelled."""

    counts = Counter(str(labels[k]) for k in keys if labels.get(k) is not None)
    if not counts:
        return None
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def label_pair_class(a: str | None, b: str | None) -> str:
    if a is None or b is None:
        return "ambiguous"
    return "same_instance" if a == b else "different_instances"


def partner_class(majority: str | None, moved: str) -> str:
    if majority is None:
        return "unlabelled"
    return "x" if majority == moved else gallery.competitor_class(majority, moved)


def _empty_pairs() -> dict[str, dict[str, int]]:
    return {relation: {name: 0 for name in LABEL_CLASSES} for relation in cands.RELATIONS}


class Reading:
    """The ``reading`` hook of ``p2_03b_arms.ArmObserver`` (``frame`` per frame, ``repair_tick`` per repair tick)."""

    def __init__(self) -> None:
        self.ticks: list[dict[str, Any]] = []
        self.frame_pairs = _empty_pairs()
        self.record_pairs = _empty_pairs()
        self._seen_pairs: set[tuple[str, str]] = set()

    def frame(self, observer: Any, *, tick: int, frame_digest: str, fragment_ids: Sequence[str],
              relations: Mapping[tuple[str, str, str], str]) -> None:
        labels = observer.labels
        for a, b in combinations(sorted(str(f) for f in fragment_ids), 2):
            relation = relations.get((frame_digest, a, b), "apart")
            label = label_pair_class(labels.get(f"{frame_digest}|{a}"), labels.get(f"{frame_digest}|{b}"))
            self.frame_pairs[relation][label] += 1

    def repair_tick(self, observer: Any, *, memory: Mapping[str, Any], tick: int, rows: Sequence[Mapping[str, Any]]) -> None:
        labels = observer.labels
        records, _ = cands.eligible_records(memory, observer.fragments, observer.cp, closed=getattr(observer, "closed", ()))
        young: dict[str, Any] = {}
        recent: dict[str, Any] = {}
        for record in records:
            self._record_pairs(record, observer.relations, labels)
            views = [(key, t) for key, t in zip(record.keys, record.ticks) if t >= int(tick) - WINDOW_TICKS]
            if views:
                recent[record.entity_id] = {"keys": [key for key, _ in views], "ticks": [t for _, t in views]}
            if not cands.is_young(record, tick):
                continue
            partners = [other for other in records if cands.hc_partner(record, other)]
            top: dict[str, Any] = {}
            if partners:
                scores = {other.entity_id: cands.cell_scores(record, other) for other in partners}
                by_id = {other.entity_id: other for other in partners}
                for cell in gallery.CELLS:
                    best = sorted(scores, key=lambda rid: (-round(scores[rid][cell], gallery.SCORE_DECIMALS), rid))[0]
                    top[cell] = {"partner": best, "score": round(scores[best][cell], gallery.SCORE_DECIMALS),
                                 "majority": majority_label(by_id[best].keys, labels)}
            young[record.entity_id] = {"keys": list(record.keys), "top": top}
        self.ticks.append({"tick": int(tick), "young": young, "recent": recent})

    def _record_pairs(self, record: Any, relations: Mapping[tuple[str, str, str], str],
                      labels: Mapping[str, str | None]) -> None:
        by_frame: dict[str, list[str]] = {}
        for key in record.keys:
            digest, fragment = key.split("|", 1)
            by_frame.setdefault(digest, []).append(fragment)
        for digest, fragments in by_frame.items():
            for a, b in combinations(sorted(fragments), 2):
                pair = (f"{digest}|{a}", f"{digest}|{b}")
                if pair in self._seen_pairs:
                    continue
                self._seen_pairs.add(pair)
                relation = relations.get((digest, a, b), "apart")
                self.record_pairs[relation][label_pair_class(labels.get(pair[0]), labels.get(pair[1]))] += 1

    def outputs(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "ticks": self.ticks,
                "pairs": {"frame": self.frame_pairs, "record": self.record_pairs}}


# --------------------------------------------------------------------------
# after the run: event rows, the registered rule and the decisions
# --------------------------------------------------------------------------

def event_rows(events: Sequence[Mapping[str, Any]], ticks: Sequence[Mapping[str, Any]], *, episode_id: str
               ) -> list[dict[str, Any]]:
    """One P2-02h-shaped row per 102-0 event (module docstring), with the per-tick trace kept under ``trace``."""

    out = []
    for event in sorted(events, key=lambda e: (int(e["tick"]), str(e["object"]))):
        moved, start, key = str(event["object"]), int(event["tick"]), str(event["reappearance_key"])
        window = [entry for entry in ticks if start <= int(entry["tick"]) <= start + WINDOW_TICKS]
        trace = []
        best: dict[str, dict[str, float | None]] = {cell: {name: None for name in PARTNER_CLASSES} for cell in gallery.CELLS}
        for entry in window:
            holder = next((rid for rid, block in sorted(entry["young"].items()) if key in block["keys"]), None)
            step: dict[str, Any] = {"tick": int(entry["tick"]), "young_holder": holder, "top": {}}
            if holder is not None:
                for cell, top in entry["young"][holder]["top"].items():
                    cls = partner_class(top["majority"], moved)
                    step["top"][cell] = {"partner": top["partner"], "score": top["score"], "class": cls}
                    current = best[cell][cls]
                    best[cell][cls] = top["score"] if current is None else max(current, top["score"])
            trace.append(step)
        cells = {}
        for cell in gallery.CELLS:
            x = best[cell]["x"]
            cells[cell] = {"x": [NO_SCORE if x is None else x] * (WINDOW_TICKS + 1),
                           "max": {name: [best[cell][name]] * (WINDOW_TICKS + 1) for name in gallery.CLASSES},
                           "unlabelled": best[cell]["unlabelled"]}
        views = views_at_repair_tick(window, start=start, key=key)
        status = ("no_repair_tick" if not window else
                  "young_holder" if any(s["young_holder"] for s in trace) else "no_young_holder")
        out.append({"episode_id": episode_id, "object": moved, "tick": start, "reappearance_key": key,
                    "type": gallery.label_type(moved), "status": status, "views": views, "cells": cells, "trace": trace})
    return out


def views_at_repair_tick(window: Sequence[Mapping[str, Any]], *, start: int, key: str) -> dict[str, Any]:
    """(c): at the last repair tick r of the window, the young holder of ``key`` (as in ``event_rows``), the distinct
    frame ticks of its evidence in [start, r] and r - start + 1.  None where there is no repair tick or no young holder
    at r; an older record holding the key is not read."""

    if not window:
        return {"repair_tick": None, "holder": None, "views_held": None, "frames_elapsed": None}
    last = max(window, key=lambda entry: int(entry["tick"]))
    r = int(last["tick"])
    holder = next((rid for rid, block in sorted(last["young"].items()) if key in block["keys"]), None)
    if holder is None:
        return {"repair_tick": r, "holder": None, "views_held": None, "frames_elapsed": None}
    block = (last.get("recent") or {})[holder]
    held = len({int(t) for t in block["ticks"] if start <= int(t) <= r})
    return {"repair_tick": r, "holder": holder, "views_held": held, "frames_elapsed": r - start + 1}


def view_bin(value: int | None) -> str:
    if value is None:
        return "none"
    for low, high in VIEW_BINS:
        if low <= int(value) <= high:
            return str(low) if low == high else f"{low}-{high}"
    return "other"


def views_breakdown(rows: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]) -> dict[str, Any]:
    """(c): per quantity and bin, the event count and the counts and shares of recall, FA_x and same-type FA of every
    carried cell at its tau* and of the baseline.  Descriptive: nothing here is read by a rule."""

    targets = {f"{gallery.BASELINE_CELL}@{gallery.BASELINE_TAU}": (gallery.BASELINE_CELL, gallery.BASELINE_TAU)}
    for cell in rule["carried"]:
        targets[f"{cell}@{rule['tau_star'][cell]}"] = (cell, float(rule["tau_star"][cell]))
    labels = [view_bin(low) for low, _ in VIEW_BINS] + ["other", "none"]
    out: dict[str, Any] = {"targets": {name: {"cell": cell, "tau": tau} for name, (cell, tau) in targets.items()}}
    for quantity in VIEW_QUANTITIES:
        groups: dict[str, list[Mapping[str, Any]]] = {label: [] for label in labels}
        for row in rows:
            groups[view_bin(row["views"][quantity])].append(row)
        table = {}
        for label, group in groups.items():
            cells = {}
            for name, (cell, tau) in targets.items():
                counts = gallery.counts_at(group, cell, tau)
                cells[name] = {"recall": counts["recall"], "fa_cross": counts["fa_cross"], "fa_same": counts["fa_same"],
                               **{f"{flag}_share": (counts[flag] / len(group) if group else None)
                                  for flag in ("recall", "fa_cross", "fa_same")}}
            table[label] = {"events": len(group), "cells": cells}
        out[quantity] = table
    return out


def hc_reading(rows: Sequence[Mapping[str, Any]], **bootstrap: Any) -> dict[str, Any]:
    """The registered rule of P2-02h item 7 on the memory-level rows, and the tau-grid counts per cell (item 6)."""

    rule = gallery.registered_rule(rows, **bootstrap)
    grid = {cell: [{"tau": tau, **gallery.counts_at(rows, cell, tau)} for tau in gallery.TAU_GRID] for cell in gallery.CELLS}
    statuses = Counter(str(row["status"]) for row in rows)
    return {"events": len(rows), "houses": len({str(row["episode_id"]) for row in rows}),
            "event_status": dict(sorted(statuses.items())), "rule": rule, "grid": grid}


def hc_decision(rule: Mapping[str, Any], *, front_end: str) -> dict[str, Any]:
    """Item 13: the cell and tau* the HC arms of one front end carry, or why they do not."""

    carried = list(rule["carried"])
    gains = {cell: float(rule["cells"][cell]["recall_gain"]["point"]) for cell in carried}
    if front_end == "instance":
        if INSTANCE_CELL not in carried:
            return {"front_end": front_end, "decision": "ruling", "cell": None, "tau_star": None,
                    "reason": f"{INSTANCE_CELL} is not carried", "carried": carried}
        larger = [cell for cell in carried if cell != INSTANCE_CELL and gains[cell] > gains[INSTANCE_CELL] + 1e-12]
        if larger:
            return {"front_end": front_end, "decision": "ruling", "cell": None, "tau_star": None,
                    "reason": f"carried with a larger recall gain: {larger}", "carried": carried}
        return {"front_end": front_end, "decision": "proceed", "cell": INSTANCE_CELL,
                "tau_star": rule["tau_star"][INSTANCE_CELL], "carried": carried}
    _require(front_end == "sam2", f"front_end_unknown:{front_end}")
    if not carried:
        return {"front_end": front_end, "decision": "no_hc_arm", "cell": None, "tau_star": None, "carried": carried}

    def order(cell: str) -> tuple[float, int, int]:
        descriptor, name = cell.split("-")
        return (-gains[cell], RULE_ORDER.index(name), gallery.DESCRIPTORS.index(descriptor))

    cell = sorted(carried, key=order)[0]
    return {"front_end": front_end, "decision": "proceed", "cell": cell, "tau_star": rule["tau_star"][cell],
            "carried": carried}


def merge_pairs(tables: Iterable[Mapping[str, Mapping[str, int]]]) -> dict[str, dict[str, int]]:
    out = _empty_pairs()
    for table in tables:
        for relation, row in table.items():
            for name, count in row.items():
                out[relation][name] += int(count)
    return out


def s1_decision(record_pairs: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
    """Item 13 (b) on the decision population: the s1 rule counts apart pairs only."""

    same = {relation: int(record_pairs[relation]["same_instance"]) for relation in cands.RELATIONS}
    different = {relation: int(record_pairs[relation]["different_instances"]) for relation in cands.RELATIONS}
    same_total, different_total = sum(same.values()), sum(different.values())
    excluded_same = (same_total - same["apart"]) / same_total if same_total else None
    kept_different = different["apart"] / different_total if different_total else None
    stands = (excluded_same is not None and kept_different is not None
              and excluded_same >= S1_EXCLUDE_SAME_MIN - 1e-12 and kept_different >= S1_KEEP_DIFFERENT_MIN - 1e-12)
    return {"same_instance_pairs": same_total, "different_instance_pairs": different_total,
            "excluded_same_share": excluded_same, "kept_different_share": kept_different,
            "s1_mode": "apart_only" if stands else "off", "stands": bool(stands)}


__all__ = ["NO_SCORE", "P2ReadingError", "PARTNER_CLASSES", "Reading", "SCHEMA_VERSION", "event_rows", "hc_decision",
           "hc_reading", "label_pair_class", "majority_label", "merge_pairs", "partner_class", "protocol_constants",
           "s1_decision", "validate_protocol", "VIEW_BINS", "view_bin", "views_at_repair_tick", "views_breakdown"]
