"""P2-04-1, Stage A (P2-04-P Section 5 item 7, "Teacher"; Section 7 items 4 and 6): teacher labels of sealed ``on``
rows, the truth edges no candidate offers, candidate recall and label consistency.

Planned: reviewed by the user before any run (D-059).  Private.  Called only after ``p2_04a_candidates.seal_rows``
has sealed the tick's rows; it labels the rows it is given and never adds, drops or reorders a candidate.

Inputs of a tick.  ``majority``: record -> its strict-majority instance (``IdentityLedger.majority_of``; None without
one).  ``truth``: the scored ``on`` truth edges of the tick's frame with their observability
(``p2_04_edges.TruthClock.advance(...)["on"]``: (child instance, parent instance) -> observable).

Labels, judged as the edge metric judges a stored edge (``p2_04_edges.score_frame``):

- ``on_link`` (child record c, parent record p): positive when both records have a majority instance and the pair of
  instances is a truth edge of the tick, observable or not.  Otherwise negative, with the cause: ``no_majority``,
  ``out_of_scope`` (a structural or spawned instance; the metric leaves such an edge unscored) or ``not_an_edge``.
- ``on_unlink`` (open edge c -> p): positive when the same test fails, so that closing the edge is right.

Implementer's readings.  A link to a structural record (a mug on the floor) is labelled negative: floor edges have no
scored truth (Q3) and an open edge would keep the child from its scored parent.  The label of an unobservable truth
edge is positive, as the edge is true; the metric leaves it out of both denominators.

``recall_miss`` (per tick, counts of truth edges).  For every observable truth edge X -> Y:

- ``held``: an open edge of the store joins a record of majority X to one of majority Y;
- ``no_carrier``: X or Y has no record that is present and not retracted (the node memory cannot carry the edge);
- otherwise ``needed``; ``offered`` when a positive ``on_link`` row names it; if not, ``blocked`` when every carrier
  of X already has an open ``on`` edge (no candidate unless that edge has an unlink row), else ``no_candidate``.

For UNLINK: ``unlink_needed`` are the open edges whose label would be positive; ``unlink_offered`` those with a row.
Each edge type is counted apart (``edge_type``): its rows, its open edges and its truth only.

``CandidateRecall`` (check 4): the distinct truth edges that were observable at some tick, and those a positive
``on_link`` row named at some tick.  ``LabelConsistency`` (check 6): over consecutive ticks at which the same
candidate (the same record pair, or the same edge) has a row, the share whose label stayed, or changed while the
truth parent of the instance the child record held at the earlier tick changed too.  A label that changes because a
record's majority drifted counts against consistency.

Example.  Records m (majority ``Mug|1``), t (``Table|2``) and w (``wall|3``, structural).  Truth of the tick:
``Mug|1 -> Table|2``.  Rows m -> t, m -> w and t -> m are labelled positive, negative (``out_of_scope``) and negative
(``not_an_edge``).  After the mug is moved to a desk the truth is ``Mug|1 -> Desk|4``: an UNLINK row of the open
edge m -> t is positive.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from identity_revision import p2_02_errors as errors
from identity_revision import p2_04a_candidates as cand
from identity_revision import p2_04a_store as stores

SCHEMA_VERSION = "p2-04a-teacher-v1"
CAUSES = ("truth_edge", "no_majority", "out_of_scope", "not_an_edge")
CONSISTENCY_MIN = 0.99
CANDIDATE_RECALL_MIN = 0.80

Edge = tuple[str, str]


class P2EdgeTeacherError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2EdgeTeacherError(code)


def edge_status(child: str, parent: str, majority: Mapping[str, str | None], truth: Mapping[Edge, bool]) -> dict[str, Any]:
    """How the edge metric would judge a stored edge between the two records at this tick."""

    x, y = majority.get(child), majority.get(parent)
    if x is None or y is None:
        cause = "no_majority"
    elif not (errors.in_scope_instance(x) and errors.in_scope_instance(y)):
        cause = "out_of_scope"
    else:
        cause = "truth_edge" if (x, y) in truth else "not_an_edge"
    return {"true": cause == "truth_edge", "cause": cause, "child_instance": x, "parent_instance": y,
            "observable": bool(truth[(x, y)]) if cause == "truth_edge" else None}


def label_rows(rows: Sequence[Mapping[str, Any]], majority: Mapping[str, str | None], truth: Mapping[Edge, bool]
               ) -> dict[str, dict[str, Any]]:
    """Candidate ID -> label, for every sealed row."""

    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        _require(row["type"] in cand.TYPES, f"row_type_unknown:{row['type']}")
        status = edge_status(row["child"], row["parent"], majority, truth)
        positive = status["true"] if row["type"] in cand.LINK_TYPES else not status["true"]
        out[row["candidate_id"]] = {"positive": bool(positive), **{k: status[k] for k in ("cause", "child_instance",
                                                                                           "parent_instance", "observable")}}
    return out


def recall_miss(rows: Sequence[Mapping[str, Any]], labels: Mapping[str, Mapping[str, Any]], store: stores.EdgeStore,
                majority: Mapping[str, str | None], truth: Mapping[Edge, bool], nodes: Mapping[str, str], *,
                edge_type: str = "on") -> dict[str, int]:
    """The tick's truth edges and stale edges of ``edge_type`` that no candidate offers (see the module docstring).

    ``nodes``: ``p2_04a_store.node_states`` of the node memory the rows were generated from; ``truth``: the truth
    edges of ``edge_type``.  Rows of another edge type are ignored.
    """

    _require(edge_type in cand.TYPES_OF, f"edge_type_unknown:{edge_type}")
    rows = [row for row in rows if cand.EDGE_TYPE_OF[row["type"]] == edge_type]

    carriers: dict[str, list[str]] = {}
    for record in sorted(nodes):
        if nodes[record] != stores.RETRACTED and majority.get(record) is not None:
            carriers.setdefault(str(majority[record]), []).append(record)
    open_edges = [e for e in store.open_edges(edge_type)
                  if not (stores.is_composite(e["child"]) or stores.is_composite(e["parent"]))]
    held = {(majority.get(e["child"]), majority.get(e["parent"])) for e in open_edges}
    linked = {e["child"] for e in open_edges}
    offered = {(labels[r["candidate_id"]]["child_instance"], labels[r["candidate_id"]]["parent_instance"])
               for r in rows if r["type"] in cand.LINK_TYPES and labels[r["candidate_id"]]["positive"]}
    out = {name: 0 for name in ("truth_observable", "held", "no_carrier", "link_needed", "link_offered", "link_blocked",
                                "link_no_candidate", "unlink_needed", "unlink_offered")}
    for (x, y), observable in sorted(truth.items()):
        if not observable:
            continue
        out["truth_observable"] += 1
        if (x, y) in held:
            out["held"] += 1
        elif not carriers.get(x) or not carriers.get(y):
            out["no_carrier"] += 1
        else:
            out["link_needed"] += 1
            if (x, y) in offered:
                out["link_offered"] += 1
            elif all(record in linked for record in carriers[x]):
                out["link_blocked"] += 1
            else:
                out["link_no_candidate"] += 1
    with_row = {r["edge_id"] for r in rows if r["type"] in cand.UNLINK_TYPES}
    for edge in open_edges:
        if not edge_status(edge["child"], edge["parent"], majority, truth)["true"]:
            out["unlink_needed"] += 1
            out["unlink_offered"] += int(edge["edge_id"] in with_row)
    out["link_recall_miss"] = out["link_needed"] - out["link_offered"]
    out["unlink_recall_miss"] = out["unlink_needed"] - out["unlink_offered"]
    return out


class CandidateRecall:
    """Check 4: the share of observable truth edges that a positive ``on_link`` row named at some tick."""

    def __init__(self) -> None:
        self.observable: set[Edge] = set()
        self.offered: set[Edge] = set()

    def add(self, rows: Sequence[Mapping[str, Any]], labels: Mapping[str, Mapping[str, Any]], truth: Mapping[Edge, bool]) -> None:
        self.observable.update(edge for edge, observable in truth.items() if observable)
        for row in rows:
            label = labels[row["candidate_id"]]
            if row["type"] in cand.LINK_TYPES and label["positive"]:
                self.offered.add((label["child_instance"], label["parent_instance"]))

    def summary(self) -> dict[str, Any]:
        """Counts of distinct truth edges.  An edge offered before it became observable counts as offered; an edge
        that never became observable is in neither count."""

        offered = len(self.offered & self.observable)
        return {"truth_observable": len(self.observable), "offered": offered,
                "recall": offered / len(self.observable) if self.observable else None, "min": CANDIDATE_RECALL_MIN}


class LabelConsistency:
    """Check 6: does a candidate keep its label from one of its ticks to the next unless the truth changed?
    ``types``: the row types counted (one edge type's, ``p2_04a_candidates.TYPES_OF``)."""

    def __init__(self, types: Sequence[str] = cand.TYPES) -> None:
        _require(set(types) <= set(cand.TYPES), "row_type_unknown")
        self.previous: dict[tuple[str, str], tuple[bool, str | None, str | None]] = {}  # label, child instance, its parent
        self.counts = {kind: {"transitions": 0, "kept": 0, "changed_with_truth": 0, "changed_alone": 0} for kind in types}

    def add(self, rows: Sequence[Mapping[str, Any]], labels: Mapping[str, Mapping[str, Any]], truth: Mapping[Edge, bool]) -> None:
        parent_of = {child: parent for child, parent in truth}
        for row in rows:
            label = labels[row["candidate_id"]]
            key = (row["type"], row["edge_id"] if row["type"] in cand.UNLINK_TYPES else f"{row['child']}|{row['parent']}")
            before = self.previous.get(key)
            self.previous[key] = (bool(label["positive"]), label["child_instance"], parent_of.get(label["child_instance"]))
            if before is None:
                continue
            counts = self.counts[row["type"]]
            counts["transitions"] += 1
            if before[0] == bool(label["positive"]):
                counts["kept"] += 1
            elif before[1] is not None and parent_of.get(before[1]) != before[2]:
                counts["changed_with_truth"] += 1
            else:
                counts["changed_alone"] += 1

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"min": CONSISTENCY_MIN}
        for kind, counts in self.counts.items():
            consistent = counts["kept"] + counts["changed_with_truth"]
            out[kind] = {**counts, "consistency": consistent / counts["transitions"] if counts["transitions"] else None}
        return out


def positives(labels: Mapping[str, Mapping[str, Any]]) -> int:
    return sum(1 for label in labels.values() if label["positive"])


__all__ = ["CANDIDATE_RECALL_MIN", "CAUSES", "CONSISTENCY_MIN", "CandidateRecall", "LabelConsistency",
           "P2EdgeTeacherError", "SCHEMA_VERSION", "edge_status", "label_rows", "positives", "recall_miss"]
