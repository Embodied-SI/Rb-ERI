"""P2-04-0 (P2-04-P Section 2 item 6, Section 6 items 1 and 5): observability of truth edges, the edge metric, the
``derived`` control and the O-E bound.  A pure core; nothing here reads a file.

Observability (``TruthClock``).  A truth edge is observable at frame t when both instances have been visible at
``min_pixels`` (196) or more at least once up to t and, for ``on``, in at least one common frame since the edge
began.  Visibility is the private record's ``object_visibility`` (pixels of the instance in the frame).  A
``part_of`` edge (``___k`` part -> base) exists from the first frame at which part and base have each had a pixel of
their own.

Edge metric (``score_frame``; counts are summed over frames, as the node primary column is).  A predicted edge
(child record, parent record) of one type is judged by the strict-majority instances X and Y of its two records:

- X or Y outside the scored scope (structural or spawned): ``unscored``, in no denominator (the node metric treats an
  entity that resolves to an out-of-scope object the same way);
- X or Y undefined (no strict majority): a false edge (``ambiguous``);
- X -> Y is a truth edge of the frame and observable: it hits that truth edge.  The first hit of a truth edge is the
  true positive, further hits are ``duplicates`` and count against precision (as a second record of one object counts
  against node precision);
- X -> Y is a truth edge of the frame but not observable yet: ``correct_unobservable``, in no denominator;
- otherwise a false edge.

precision = tp / (tp + duplicates + false), recall = tp / observable truth edges, F1 = 2 tp / (predicted + observable
truth).  ``recall_all`` counts every truth edge of the frame (Section 2 item 6, secondary).

``derived`` (Section 6 item 5): edges recomputed from the stored node geometry at each frame, nothing stored.  The
protocol fixes the variants (``configs/p2/p2_04_protocol.json``, block ``derived``); with c the child's box and p the
parent's, v the vertical axis and "larger" meaning a larger box volume:

- ``on.top``: the footprint of c lies at least ``footprint_containment_min`` inside the footprint of p, p is larger,
  and the bottom of c is within ``vertical_tolerance_m`` of the top of p;
- ``on.extent``: the same footprint and size tests, and the bottom of c lies between the bottom and the top of p,
  both widened by the tolerance (an object on a shelf inside a unit);
- ``part_of.box``: at least ``box_containment_min`` of the volume of c lies inside p, and p is larger;
- ``part_of.box_cosine``: ``box`` and a descriptor-mean cosine of at least ``cosine_min``.

A child takes one parent per variant: the smallest qualifying box (ties to the smaller entity ID).  A degenerate
footprint or volume falls back to the centroid of c lying inside p.

O-E (``oracle_edges``): for every observable truth edge X -> Y whose two instances each have a present record with
that strict majority, one edge between the first such records.  Its precision is 1; its recall is the share of
observable truth edges the node memory can carry at all.

Example.  Truth of the frame: ``Mug|1 -> Shelf|2`` observable, ``Pen|3 -> Desk|4`` not yet.  Predicted ``on`` edges
(e1, e2), (e5, e2), (e3, e4), (e1, e6) with majorities e1, e5 = Mug, e2 = Shelf, e3 = Pen, e4 = Desk, e6 = wall:
tp 1, duplicates 1, correct_unobservable 1, unscored 1; predicted 2, precision 0.5, recall 1.0.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_02_errors as errors
from identity_revision import p2_04_truth as truth_tables

SCHEMA_VERSION = "p2-04-edges-v1"
EDGE_TYPES = ("on", "part_of")
COUNT_FIELDS = ("tp", "predicted", "truth_observable", "truth_all", "tp_all", "duplicates", "false", "ambiguous",
                "unscored", "correct_unobservable")
DERIVED_VARIANTS = {"on": ("top", "extent"), "part_of": ("box", "box_cosine")}

Edge = tuple[str, str]


class P2EdgesError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2EdgesError(code)


# --------------------------------------------------------------------------
# truth of a frame and its observability
# --------------------------------------------------------------------------

class TruthClock:
    """The scored truth edges of each frame, with their observability, for one episode (frames in order)."""

    def __init__(self, on_rows: Sequence[Mapping[str, Any]], *, min_pixels: int) -> None:
        _require(int(min_pixels) >= 1, "min_pixels_invalid")
        self.min_pixels = int(min_pixels)
        self.rows = [dict(row) for row in on_rows if row["scored"]]
        self.observable_since: list[int | None] = [None] * len(self.rows)
        self.seen: dict[str, int] = {}        # instance -> first frame visible at min_pixels
        self.pixelled: set[str] = set()       # instances that have had a pixel
        self.part_since: dict[Edge, int] = {}
        self.frame = -1

    def advance(self, frame_index: int, visibility: Mapping[str, Any]) -> dict[str, dict[Edge, bool]]:
        """Truth edge -> observable, per type, at ``frame_index``."""

        _require(int(frame_index) == self.frame + 1, "truth_clock_frame_not_next")
        self.frame = int(frame_index)
        visible = {str(key) for key, pixels in visibility.items() if int(pixels) >= self.min_pixels}
        for key in visible:
            self.seen.setdefault(key, self.frame)
        self.pixelled.update(str(key) for key, pixels in visibility.items() if int(pixels) > 0)
        on: dict[Edge, bool] = {}
        for n, row in enumerate(self.rows):
            until = row["until_frame"]
            if self.frame < int(row["from_frame"]) or (until is not None and self.frame >= int(until)):
                continue
            if self.observable_since[n] is None and row["child"] in visible and row["parent"] in visible:
                self.observable_since[n] = self.frame
            edge = (str(row["child"]), str(row["parent"]))
            _require(edge not in on, f"truth_edge_twice_in_a_frame:{edge[0]}")
            on[edge] = self.observable_since[n] is not None
        part: dict[Edge, bool] = {}
        for key in sorted(self.pixelled):
            base = truth_tables.part_base(key)
            if base is None or base not in self.pixelled:
                continue
            if not (errors.in_scope_instance(key) and errors.in_scope_instance(base)):
                continue
            observable = key in self.seen and base in self.seen
            if observable:
                self.part_since.setdefault((key, base), self.frame)
            part[(key, base)] = observable
        return {"on": on, "part_of": part}

    def summary(self) -> dict[str, Any]:
        """Check 2 counts of the episode: distinct scored edges that became observable, and the support-changing
        interventions (the object's scored edge ended or began by an intervention) with either edge observable."""

        changing: dict[str, bool] = {}
        for n, row in enumerate(self.rows):
            by_intervention = row["closed_by"] in truth_tables.INTERVENTION_KINDS or row["origin"] != "initial"
            if by_intervention:
                changing[row["child"]] = changing.get(row["child"], False) or self.observable_since[n] is not None
        parts = sum(1 for key in self.pixelled
                    if (base := truth_tables.part_base(key)) is not None and base in self.pixelled
                    and errors.in_scope_instance(key) and errors.in_scope_instance(base))
        return {"frames": self.frame + 1,
                "on": {"scored_edges": len(self.rows),
                       "observable_edges": sum(1 for since in self.observable_since if since is not None),
                       "changing_interventions": len(changing),
                       "changing_interventions_observable": sum(1 for seen in changing.values() if seen)},
                "part_of": {"scored_edges": parts, "observable_edges": len(self.part_since)}}


# --------------------------------------------------------------------------
# the edge metric
# --------------------------------------------------------------------------

def empty_counts() -> dict[str, int]:
    return {name: 0 for name in COUNT_FIELDS}


def add_counts(total: dict[str, int], counts: Mapping[str, int]) -> dict[str, int]:
    for name in COUNT_FIELDS:
        total[name] = int(total.get(name, 0)) + int(counts[name])
    return total


def score_frame(predicted: Sequence[Edge], majority: Mapping[str, str | None],
                truth: Mapping[Edge, bool]) -> dict[str, int]:
    """One frame, one edge type and one arm (see the module docstring).  ``majority`` maps a record to its
    strict-majority instance (None or missing: no strict majority)."""

    _require(len(set(predicted)) == len(predicted), "predicted_edge_listed_twice")
    counts = empty_counts()
    counts["truth_all"] = len(truth)
    counts["truth_observable"] = sum(1 for observable in truth.values() if observable)
    hit: set[Edge] = set()
    hit_unobservable: set[Edge] = set()
    for child, parent in predicted:
        x, y = majority.get(child), majority.get(parent)
        if (x is not None and not errors.in_scope_instance(x)) or (y is not None and not errors.in_scope_instance(y)):
            counts["unscored"] += 1
        elif x is None or y is None:
            counts["ambiguous"] += 1
            counts["false"] += 1
        elif (x, y) not in truth:
            counts["false"] += 1
        elif not truth[(x, y)]:
            counts["correct_unobservable"] += 1
            hit_unobservable.add((x, y))
        elif (x, y) in hit:
            counts["duplicates"] += 1
        else:
            hit.add((x, y))
    counts["tp"] = len(hit)
    counts["tp_all"] = len(hit | hit_unobservable)
    counts["predicted"] = counts["tp"] + counts["duplicates"] + counts["false"]
    return counts


def prf(counts: Mapping[str, int]) -> dict[str, float | None]:
    tp, predicted, truth = int(counts["tp"]), int(counts["predicted"]), int(counts["truth_observable"])
    return {"precision": tp / predicted if predicted else None, "recall": tp / truth if truth else None,
            "f1": 2.0 * tp / (predicted + truth) if predicted + truth else None,
            "recall_all": int(counts["tp_all"]) / int(counts["truth_all"]) if int(counts["truth_all"]) else None}


# --------------------------------------------------------------------------
# the derived control and the O-E bound
# --------------------------------------------------------------------------

def check_derived_rule(rule: Mapping[str, Any]) -> None:
    _require(int(rule["vertical_axis"]) in (0, 1, 2), "derived_vertical_axis_invalid")
    _require(set(rule["on"]) == set(DERIVED_VARIANTS["on"]) and set(rule["part_of"]) == set(DERIVED_VARIANTS["part_of"]),
             "derived_variants_differ_from_the_code")
    for name in DERIVED_VARIANTS["on"]:
        _require(0.0 < float(rule["on"][name]["footprint_containment_min"]) <= 1.0
                 and float(rule["on"][name]["vertical_tolerance_m"]) >= 0.0, f"derived_on_{name}_invalid")
    for name in DERIVED_VARIANTS["part_of"]:
        _require(0.0 < float(rule["part_of"][name]["box_containment_min"]) <= 1.0, f"derived_part_of_{name}_invalid")
    _require(-1.0 <= float(rule["part_of"]["box_cosine"]["cosine_min"]) <= 1.0, "derived_cosine_invalid")


def _smallest_parent(qualifies: np.ndarray, volume: np.ndarray, ids: Sequence[str]) -> list[Edge]:
    """Per child (row) the qualifying parent (column) with the smallest volume; ``ids`` is sorted, so ``argmin``
    breaks ties towards the smaller entity ID."""

    masked = np.where(qualifies, volume[None, :], np.inf)
    best = np.argmin(masked, axis=1)
    return [(ids[c], ids[int(p)]) for c, p in enumerate(best) if qualifies[c, int(p)]]


def derived_edges(entities: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]) -> dict[str, dict[str, list[Edge]]]:
    """Edge type -> variant -> edges (child entity, parent entity) from the entities' stored boxes and descriptors.

    ``entities`` are the memory entities to consider (the caller keeps the present states).
    """

    out: dict[str, dict[str, list[Edge]]] = {kind: {name: [] for name in DERIVED_VARIANTS[kind]} for kind in EDGE_TYPES}
    rows = sorted(entities, key=lambda e: str(e["entity_id"]))
    if len(rows) < 2:
        return out
    ids = [str(e["entity_id"]) for e in rows]
    lo = np.asarray([e["aabb_min_m"] for e in rows], dtype=np.float64)
    hi = np.asarray([e["aabb_max_m"] for e in rows], dtype=np.float64)
    centre = np.asarray([e["centroid_m"] for e in rows], dtype=np.float64)
    vertical = int(rule["vertical_axis"])
    flat = [axis for axis in range(3) if axis != vertical]
    size = np.clip(hi - lo, 0.0, None)
    volume = size.prod(axis=1)
    area = size[:, flat].prod(axis=1)
    # [c, p, axis]: the overlap of child c's box with parent p's
    overlap = np.clip(np.minimum(hi[:, None, :], hi[None, :, :]) - np.maximum(lo[:, None, :], lo[None, :, :]), 0.0, None)
    inside = (centre[:, None, :] >= lo[None, :, :]) & (centre[:, None, :] <= hi[None, :, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        footprint = np.where(area[:, None] > 0.0, overlap[:, :, flat].prod(axis=2) / area[:, None],
                             inside[:, :, flat].all(axis=2).astype(np.float64))
        contained = np.where(volume[:, None] > 0.0, overlap.prod(axis=2) / volume[:, None],
                             inside.all(axis=2).astype(np.float64))
    larger = (volume[None, :] > volume[:, None]) & ~np.eye(len(rows), dtype=bool)
    bottom, top = lo[:, vertical], hi[:, vertical]
    for name in DERIVED_VARIANTS["on"]:
        spec = rule["on"][name]
        tolerance = float(spec["vertical_tolerance_m"])
        if name == "top":
            height = np.abs(bottom[:, None] - top[None, :]) <= tolerance
        else:
            height = (bottom[:, None] >= bottom[None, :] - tolerance) & (bottom[:, None] <= top[None, :] + tolerance)
        qualifies = larger & height & (footprint >= float(spec["footprint_containment_min"]))
        out["on"][name] = _smallest_parent(qualifies, volume, ids)
    means = np.asarray([e["descriptor_mean"] for e in rows], dtype=np.float64)
    norms = np.linalg.norm(means, axis=1)
    unit = means / np.where(norms > 0.0, norms, 1.0)[:, None]
    cosine = unit @ unit.T
    for name in DERIVED_VARIANTS["part_of"]:
        spec = rule["part_of"][name]
        qualifies = larger & (contained >= float(spec["box_containment_min"]))
        if name == "box_cosine":
            qualifies &= cosine >= float(spec["cosine_min"])
        out["part_of"][name] = _smallest_parent(qualifies, volume, ids)
    return out


def oracle_edges(truth: Mapping[Edge, bool], carriers: Mapping[str, Sequence[str]]) -> list[Edge]:
    """O-E: one edge per observable truth edge whose two instances have a carrier (``carriers``: instance -> its
    present records in a fixed order)."""

    out = []
    for (x, y), observable in sorted(truth.items()):
        if observable and carriers.get(x) and carriers.get(y):
            out.append((str(carriers[x][0]), str(carriers[y][0])))
    return out


__all__ = [
    "COUNT_FIELDS", "DERIVED_VARIANTS", "EDGE_TYPES", "P2EdgesError", "SCHEMA_VERSION", "TruthClock", "add_counts",
    "check_derived_rule", "derived_edges", "empty_counts", "oracle_edges", "prf", "score_frame",
]
