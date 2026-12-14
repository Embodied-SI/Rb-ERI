"""P2-04-1, Stage A (P2-04-P Section 6 items 1, 2 and 4): the edge change metrics of the ``on`` edge, as counts of one
episode that sum over episodes, and the rates read from the sums.

Planned: reviewed by the user before any run (D-059).  Pure functions on the record of
``p2_04a_observer.EdgeLayer.outputs()``; no file is read.

Inputs of an episode:

- ``truth_changes``: one row per child instance whose observable truth parent changed, with the first frame f at
  which the new truth edge was observable ("the change became observable");
- ``held``: per truth edge (child instance, parent instance), the frame intervals in which an open, present edge of
  the store carried it;
- ``closures``: every closed edge with the instances at its closing, who closed it (``decision`` or
  ``propagation``), whether it was still true (decisions only) and whether it is still in the store's history.

Counts (``change_counts``), each with its denominator:

- stale-edge residual at k frames, k in ``STALE_AT_FRAMES``: over the changes with f + k inside the episode whose old
  edge was held at f - 1, the old edge is still held at f + k.  Lower is better.
- new-edge recall at ``NEW_EDGE_AT_FRAMES`` frames and at the end of the episode: over the changes (with f + 10
  inside the episode for the first), the new edge is held at that frame.
- false-UNLINK rate: over the edges closed by a decision whose two ends had a majority instance, the truth edge still
  held at the closing.  ``by_reason`` splits the count by closing reason.
- history accuracy: over the changes whose old edge was held at f - 1, the store's history has a closed edge that
  names the child with its old parent.  The NoVersion ablation keeps no history and scores 0 here.

Only ``on`` edges enter these counts (``closures`` of another edge type are skipped).

Pair counts (``PairCounts``), for the edge types reported by asset stratum (``STRATIFIED_TYPES``; P2-04-P Section 4
item 3, every R3 result): the edge metric's frame counts split by truth instance pair, so that a report can sum them
over the pairs of one stratum.  A prediction is attributed to the strict-majority instances of its two records, an
end without one to ``UNKNOWN``; out-of-scope and correct-unobservable predictions are left out, as in
``p2_04_edges.score_frame``.  Summed over the pairs, ``tp``, ``duplicates``, ``false`` and ``truth_observable`` equal
that function's counts.

Implementer's readings, proposed.  k = 10 frames, one repair period, the earliest frame at which any arm can have
acted; the stale residual and the history accuracy are judged over the changes whose old edge the memory held (an
edge that was never opened cannot be stale and has no history); a change is counted once per child and new parent.

Example.  The mug's truth parent changes from the table to the desk, observable at frame 20.  The store held
mug -> table over frames 9 to 28 and mug -> desk from 29 to the last frame, 29.  The episode has 30 frames, so f + 10
is outside it: nothing is judged at 10 frames; new-edge recall at the end is 1 of 1; history accuracy is 1 of 1
(the closed edge mug -> table is in the history).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from identity_revision import p2_02_errors as errors
from identity_revision import p2_04_edges as edges

SCHEMA_VERSION = "p2-04a-metrics-v1"
STALE_AT_FRAMES = (10,)
NEW_EDGE_AT_FRAMES = 10
STRATIFIED_TYPES = ("part_of",)
PAIR_FIELDS = ("tp", "duplicates", "false", "truth_observable")
UNKNOWN = "?"
COUNT_FIELDS = ("changes", "changes_old_held", *(f"stale_judged_at_{k}" for k in STALE_AT_FRAMES),
                *(f"stale_at_{k}" for k in STALE_AT_FRAMES), "new_judged_at_10", "new_at_10", "new_at_end",
                "unlinks_judged", "unlinks_false", "history_correct")


class P2EdgeMetricsError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2EdgeMetricsError(code)


def _held_at(intervals: Mapping[tuple[str, str], Sequence[Sequence[int]]], pair: tuple[str, str], frame: int) -> bool:
    return any(int(first) <= frame <= int(last) for first, last in intervals.get(pair, ()))


def change_counts(outputs: Mapping[str, Any]) -> dict[str, Any]:
    """The episode's counts (module docstring), JSON-ready; ``by_reason`` holds the false-UNLINK counts by reason."""

    frames = int(outputs["frames"])
    last = frames - 1
    closures = [row for row in outputs["closures"] if row["type"] == "on"]
    intervals = {(row["child_instance"], row["parent_instance"]): row["frames"] for row in outputs["held"]}
    history = {(row["child_instance"], row["parent_instance"]) for row in closures if row["in_history"]}
    counts = {name: 0 for name in COUNT_FIELDS}
    for change in outputs["truth_changes"]:
        child, at = change["child_instance"], int(change["frame"])
        old, new = (child, change["old_parent_instance"]), (child, change["new_parent_instance"])
        _require(0 <= at <= last, f"change_outside_the_episode:{at}")
        counts["changes"] += 1
        old_held = _held_at(intervals, old, at - 1)
        counts["changes_old_held"] += int(old_held)
        for k in STALE_AT_FRAMES:
            if old_held and at + k <= last:
                counts[f"stale_judged_at_{k}"] += 1
                counts[f"stale_at_{k}"] += int(_held_at(intervals, old, at + k))
        if at + NEW_EDGE_AT_FRAMES <= last:
            counts["new_judged_at_10"] += 1
            counts["new_at_10"] += int(_held_at(intervals, new, at + NEW_EDGE_AT_FRAMES))
        counts["new_at_end"] += int(_held_at(intervals, new, last))
        counts["history_correct"] += int(old_held and old in history)
    by_reason: dict[str, dict[str, int]] = {}
    for row in closures:
        if row["by"] != "decision" or row["true_at_closing"] is None:
            continue
        entry = by_reason.setdefault(row["reason"], {"judged": 0, "false": 0})
        entry["judged"] += 1
        entry["false"] += int(row["true_at_closing"])
    counts["unlinks_judged"] = sum(entry["judged"] for entry in by_reason.values())
    counts["unlinks_false"] = sum(entry["false"] for entry in by_reason.values())
    return {**counts, "by_reason": dict(sorted(by_reason.items()))}


def add_counts(total: dict[str, Any], counts: Mapping[str, Any]) -> dict[str, Any]:
    for name in COUNT_FIELDS:
        total[name] = int(total.get(name, 0)) + int(counts[name])
    reasons = total.setdefault("by_reason", {})
    for reason, entry in counts["by_reason"].items():
        kept = reasons.setdefault(reason, {"judged": 0, "false": 0})
        kept["judged"] += int(entry["judged"])
        kept["false"] += int(entry["false"])
    return total


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def rates(counts: Mapping[str, Any]) -> dict[str, float | None]:
    """The rates of summed counts; None where nothing was judged."""

    out = {f"stale_residual_at_{k}": _rate(counts[f"stale_at_{k}"], counts[f"stale_judged_at_{k}"]) for k in STALE_AT_FRAMES}
    out.update({"new_edge_recall_at_10": _rate(counts["new_at_10"], counts["new_judged_at_10"]),
                "new_edge_recall_at_end": _rate(counts["new_at_end"], counts["changes"]),
                "false_unlink_rate": _rate(counts["unlinks_false"], counts["unlinks_judged"]),
                "history_accuracy": _rate(counts["history_correct"], counts["changes_old_held"])})
    return out


class PairCounts:
    """The edge metric's counts of one edge type, per truth instance pair, summed over frames (module docstring)."""

    def __init__(self) -> None:
        self.counts: dict[tuple[str, str], dict[str, int]] = {}

    def _add(self, pair: tuple[str, str], name: str) -> None:
        self.counts.setdefault(pair, dict.fromkeys(PAIR_FIELDS, 0))[name] += 1

    def frame(self, predicted: Sequence[tuple[str, str]], majority: Mapping[str, str | None],
              truth: Mapping[tuple[str, str], bool]) -> None:
        for pair, observable in truth.items():
            if observable:
                self._add((str(pair[0]), str(pair[1])), "truth_observable")
        hit: set[tuple[str, str]] = set()
        for child, parent in predicted:
            x, y = majority.get(child), majority.get(parent)
            if (x is not None and not errors.in_scope_instance(x)) or (y is not None and not errors.in_scope_instance(y)):
                continue
            pair = (x if x is not None else UNKNOWN, y if y is not None else UNKNOWN)
            if x is None or y is None or (x, y) not in truth:
                self._add(pair, "false")
            elif not truth[(x, y)]:
                continue
            elif (x, y) in hit:
                self._add(pair, "duplicates")
            else:
                hit.add((x, y))
                self._add(pair, "tp")

    def rows(self) -> list[dict[str, Any]]:
        return [{"child_instance": c, "parent_instance": p, **counts} for (c, p), counts in sorted(self.counts.items())]


def episode_row(outputs: Mapping[str, Any], edge_type: str = "on") -> dict[str, Any]:
    """What a report keeps of one episode, arm and edge type: the edge counts with their P/R/F1 (the P2-04-0 metric),
    the change counts (``on`` only; None for another type), the store's size and the integrity counts (both of the
    whole store)."""

    _require(edge_type in outputs["edge_types"], f"edge_type_not_in_the_layer:{edge_type}")
    counts = outputs["edge_counts"][edge_type]

    def of_type(block: Mapping[str, Any] | None) -> Any:
        return None if block is None else block[edge_type]

    return {"arm": outputs["arm"], "frames": int(outputs["frames"]),
            "edge_counts": dict(counts), "edge_prf": edges.prf(counts),
            "change_counts": change_counts(outputs) if edge_type == "on" else None,
            "store_size": outputs["store_size"], "violations": int(outputs["counts"].get("violations", 0)),
            "recall_miss": of_type(outputs["recall_miss"]), "candidate_recall": of_type(outputs["candidate_recall"]),
            "label_consistency": of_type(outputs["label_consistency"])}


__all__ = ["COUNT_FIELDS", "NEW_EDGE_AT_FRAMES", "P2EdgeMetricsError", "PAIR_FIELDS", "PairCounts", "SCHEMA_VERSION",
           "STALE_AT_FRAMES", "STRATIFIED_TYPES", "UNKNOWN", "add_counts",
           "change_counts", "episode_row", "rates"]
