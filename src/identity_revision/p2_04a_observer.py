"""P2-04-1, Stage A: the edge layer of one replayed episode (P2-04-P Section 5 items 1, 5 and 7; Section 6 items 1, 2
and 4; Section 7 items 4, 6 and 10).

Planned: reviewed by the user before any run (D-059).  ``EdgeLayer`` runs beside a base observer (any
``p2_02_observer.Observer``: the frozen replay, a P2-03b arm, the constrained-repair arm) and is called after the
base observer finished the frame.  It reads the node memory and never writes it; the job checks the final node
digest against the base job's (item 10).

One frame, in this order:

1. public evidence: the frame's masks, executor fields and surface points go to ``PairEvidence``; the node log
   record gives the missed-opportunity atoms;
2. propagation: the tick's folds and SPLITs (the log record's deduplication, then the base observer's edits) and the
   node states go to ``EdgeStore.propagate``;
3. at a repair tick (every ``period`` frames): confirmations of open edges, ``p2_04a_candidates.generate`` and the
   seal.  Nothing private has been read in steps 1 to 3;
4. the truth clock advances on the private record (``p2_04_edges.TruthClock``);
5. at a repair tick, after the seal: labels and ``recall_miss`` (when the layer labels), the arm's decision, the
   selected program and its execution on the edge store;
6. evaluation: the open edges of each edge type are scored against the frame's truth of that type with the P2-04-0
   edge metric (``p2_04_edges.score_frame``, majorities from the base observer's ledger); for ``on`` the layer also
   follows which truth edges are held and how each closed edge stood at its closing, for the edge change metrics.

Edge types.  ``types`` names the row types the layer generates; their edge types (``p2_04a_candidates.TYPES_OF``)
share one store, and each is labelled, scored and counted apart: an edge of one type is never a candidate, a label
or a count of another.  The persistence filter and its counts follow ``on`` edges only.

Arms: ``p2_04a_arms.ARMS``.  ``count_persistence`` collects the counts of the persistence fit (a labelled rollout
of the ``rule`` arm on the training houses).

Several arms in one replay.  The node memory and the public evidence of step 1 do not depend on the edge arm, so a
job may run one layer per arm beside one base observer (``LayeredObserver`` with a list).  The first layer owns the
``PairEvidence`` and feeds it; the others are given it (``evidence=``) and only read it.  Everything from step 2 on
is each layer's own, so the layers' records equal those of separate replays.

Outputs (``outputs()``, JSON-ready)::

    {"arm": "rule", "frames": 1500, "candidates": [{"tick", "previous", "seal", "rows_sha256", "candidates": [...]}],
     "labels": [{"tick", "seal", "labels": {...}}], "decisions": [{"tick", "program", "linked", "unlinked", ...}],
     "edge_counts": {...}, "recall_miss": {...}, "candidate_recall": {...}, "label_consistency": {...},
     "held": [...], "closures": [...], "truth_changes": [...], "store": {...}, "store_digest": "...", ...}
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from identity_revision import p2_04_edges as edges
from identity_revision import p2_04a_arms as arms
from identity_revision import p2_04a_candidates as cand
from identity_revision import p2_04a_metrics as metrics
from identity_revision import p2_04a_store as stores
from identity_revision import p2_04a_teacher as teacher
from vsmt import lean_runner as lr
from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-04a-observer-v1"
STAGES = ("propagate", "decide")
VIOLATIONS_KEPT = 5


class P2EdgeLayerError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2EdgeLayerError(code)


class Held:
    """The frames in which an open edge carried each truth edge, as intervals ``[first, last]`` per instance pair."""

    def __init__(self) -> None:
        self.intervals: dict[tuple[str, str], list[list[int]]] = {}

    def frame(self, frame_index: int, pairs: Sequence[tuple[str, str]]) -> None:
        for pair in set(pairs):
            spans = self.intervals.setdefault(pair, [])
            if spans and spans[-1][1] == frame_index - 1:
                spans[-1][1] = frame_index
            else:
                spans.append([frame_index, frame_index])

    def rows(self) -> list[dict[str, Any]]:
        return [{"child_instance": x, "parent_instance": y, "frames": spans} for (x, y), spans in sorted(self.intervals.items())]


class TruthChanges:
    """The frames at which each child instance's observable truth parent changed (edge change metrics)."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rows: list[dict[str, Any]] = []

    def frame(self, frame_index: int, truth: Mapping[tuple[str, str], bool]) -> None:
        """A child with an observable truth edge to a new parent, after an earlier observable one, is a change; the
        frame is the first at which the new edge is observable."""

        for (child, parent), observable in sorted(truth.items()):
            if not observable:
                continue
            before = self.parent.get(child)
            if before is not None and before != parent:
                self.rows.append({"child_instance": child, "old_parent_instance": before, "new_parent_instance": parent,
                                  "frame": int(frame_index)})
            self.parent[child] = parent


class EdgeLayer:
    """See the module docstring.  ``rule``: the protocol's ``derived`` block; ``on_rows``: the episode's ``on`` truth
    rows (``p2_04_truth.on_truth``); ``masks_slot``: the slot ``p2_03b_arms.masks_teacher_class`` fills per frame."""

    def __init__(self, *, arm: str, period: int, rule: Mapping[str, Any], on_rows: Sequence[Mapping[str, Any]],
                 min_pixels: int, masks_slot: dict[str, Any], scorer: arms.Scorer | None = None,
                 persistence: Mapping[str, float] | None = None, label_rows: bool = True,
                 count_persistence: bool = False, types: Sequence[str] = cand.TYPES, evidence: Any = None) -> None:
        required = arms.needs(arm)
        _require(int(period) >= 1, "period_invalid")
        _require(not required["scorer"] or scorer is not None, "learned_arm_needs_a_scorer")
        _require(not required["labels"] or label_rows, "teacher_arm_needs_labels")
        _require(required["persistence"] == (persistence is not None), "persistence_parameters_only_for_persist")
        _require(not count_persistence or label_rows, "persistence_counts_need_labels")
        edges.check_derived_rule(rule)
        self.arm, self.period, self.rule = arm, int(period), rule
        self.types = tuple(types)
        _require(len(self.types) > 0 and set(self.types) <= set(cand.TYPES), "row_types_unknown")
        self.edge_types = tuple(kind for kind, names in cand.TYPES_OF.items() if set(names) & set(self.types))
        self.masks_slot, self.scorer, self.label_rows = masks_slot, scorer, bool(label_rows)
        self.persistence = dict(persistence) if persistence is not None else None
        self.filter_state: dict[str, float] = {}
        self.counter = arms.PersistenceCounter() if count_persistence else None
        self.store = stores.EdgeStore(keep_history=arms.ARMS[arm]["keep_history"])
        self.owns_evidence = evidence is None
        self.evidence = cand.evidence_for(int(rule["vertical_axis"])) if evidence is None else evidence
        _require(self.evidence.vertical == int(rule["vertical_axis"]), "shared_evidence_of_another_rule")
        self.clock = edges.TruthClock(on_rows, min_pixels=min_pixels)
        self.split_closed: set[str] = set()
        self.previous_tick = 0
        self.previous_seal: str | None = None
        self.sealed: list[dict[str, Any]] = []
        self.labels_by_tick: list[dict[str, Any]] = []
        self.decisions: list[dict[str, Any]] = []
        self.edge_counts = {kind: edges.empty_counts() for kind in self.edge_types}
        self.miss: dict[str, Counter] = {kind: Counter() for kind in self.edge_types}
        self.recall = {kind: teacher.CandidateRecall() for kind in self.edge_types}
        self.consistency = {kind: teacher.LabelConsistency(cand.TYPES_OF[kind]) for kind in self.edge_types}
        self.held = Held()
        self.changes = TruthChanges()
        self.pairs = {kind: metrics.PairCounts() for kind in self.edge_types if kind in metrics.STRATIFIED_TYPES}
        self.closures: list[dict[str, Any]] = []
        self.counts: Counter = Counter()
        self.violations: list[str] = []
        self.frames = 0

    # -- one frame ----------------------------------------------------------------------------------------------

    def frame(self, step: Mapping[str, Any], *, cache_frame: Mapping[str, Any], private_record: Mapping[str, Any],
              base: Any) -> None:
        receipt, state = step["receipt"], step["state"]
        memory = state["memory"]
        tick = int(receipt["tick"])
        digest = str(receipt["frame_digest"])
        log_record = memory["transaction_log"][-1]
        _require(int(memory["tick"]) == tick and int(log_record["tick"]) == tick, "edge_layer_out_of_step")
        _require(base.ledger is not None, "base_observer_has_no_ledger")
        slot = self.masks_slot
        _require(slot.get("frame_digest") == digest, "masks_not_of_this_frame")

        # 1. public evidence
        if self.owns_evidence:
            fragments = {str(f["fragment_id"]): f for f in step["view"]["fragments"]}
            self.evidence.add_frame(tick=tick, frame_digest=digest, fragment_ids=slot["fragment_ids"], fragments=fragments,
                                    masks=np.asarray(slot["masks"]["masks"]),
                                    surface_points=cache_frame[lr.PUBLIC_DEPTH_VIEW_KEY]["fragment_surface_points"])
            self.evidence.add_log_record(log_record)
        _require(self.evidence.last_tick == tick, "shared_evidence_not_fed_for_this_frame")

        # 2. propagation of the node memory's tick
        edits = list(base.edits_by_tick.get(tick, ()))
        self.split_closed.update(str(edit["closed"]) for edit in edits if edit["kind"] == "split")
        nodes = stores.node_states(memory)
        node_transaction = str(log_record["transaction_id"])
        open_before = {edge["edge_id"]: edge for edge in self.store.open_edges()}
        moved = self.store.propagate(stores.node_events(log_record, edits), tick=tick, nodes=nodes,
                                     transaction=stores.transaction_id(node_transaction, arm=self.arm, stage="propagate"))
        for reason, edge_ids in moved["closed"].items():
            self.counts[f"closed:{reason}"] += len(edge_ids)
            for edge_id in edge_ids:
                self._closure(open_before[edge_id], tick, reason, "propagation", base, truth=None)

        # 3. the repair tick's public work: confirmations, candidates, seal
        repair = tick % self.period == 0
        if repair:
            table = self.evidence.table(cand.memory_owner(memory, closed=self.split_closed), since=self.previous_tick)
            confirmed: Counter = Counter()
            for at, observed in cand.confirmations(self.store, table).items():
                self.store.confirm(at, observed)
                confirmed.update(self.store.parent_edge(kind, child)["edge_id"] for kind, child, _ in observed)
            rows = cand.generate(memory, self.store, table, self.evidence, rule=self.rule, types=self.types,
                                 closed=self.split_closed)
            seal = cand.seal_rows(self.previous_seal, tick, rows)
            self.sealed.append({"tick": tick, "previous": self.previous_seal, "seal": seal["seal"],
                                "rows_sha256": seal["rows_sha256"], "candidates": rows})
            self.previous_seal = seal["seal"]

        # 4. the private side of the frame
        frame_index = tick - 1
        truth_of = self.clock.advance(frame_index, private_record["object_visibility"])
        majority = {record: base.ledger.majority_of(record) for record in nodes}

        # 5. labels, decision, execution
        if repair:
            self._decide(tick, rows, seal["seal"], confirmed, nodes, majority, truth_of, node_transaction, base)
            self.previous_tick = tick

        # 6. evaluation, per edge type
        present = {str(e["entity_id"]) for e in memory["entities"] if e["state"] in lt.MEMORY_PRESENT_STATES}
        for kind in self.edge_types:
            open_kind = [e for e in self.store.open_edges(kind)
                         if not (stores.is_composite(e["child"]) or stores.is_composite(e["parent"]))]
            predicted = [(e["child"], e["parent"]) for e in open_kind if e["child"] in present and e["parent"] in present]
            suffix = "" if kind == "on" else f":{kind}"
            self.counts[f"open_edges_not_present{suffix}"] += len(open_kind) - len(predicted)
            self.counts[f"open_edge_frames{suffix}"] += len(open_kind)
            edges.add_counts(self.edge_counts[kind], edges.score_frame(predicted, majority, truth_of[kind]))
            if kind in self.pairs:
                self.pairs[kind].frame(predicted, majority, truth_of[kind])
            if kind == "on":
                self.held.frame(frame_index, [(majority[c], majority[p]) for c, p in predicted
                                              if majority.get(c) is not None and majority.get(p) is not None])
                self.changes.frame(frame_index, truth_of[kind])
        found = self.store.violations(nodes)
        self.counts["violations"] += len(found)
        self.violations.extend(f"{tick}:{v}" for v in found[:max(0, VIOLATIONS_KEPT - len(self.violations))])
        self.frames += 1

    def _closure(self, edge: Mapping[str, Any], tick: int, reason: str, by: str, base: Any,
                 truth: Mapping[tuple[str, str], bool] | None) -> None:
        """One closed edge, with the instances its ends carried at the closing.  ``truth`` (decisions only): whether
        the edge was still true, for the false-UNLINK rate."""

        x = base.ledger.majority_of(self.store.resolve(edge["child"]))
        y = base.ledger.majority_of(self.store.resolve(edge["parent"]))
        true = None if truth is None or x is None or y is None else (x, y) in truth
        self.closures.append({"edge_id": edge["edge_id"], "type": edge["type"], "tick": int(tick), "reason": reason, "by": by,
                              "opened_at": int(edge["opened_at"]), "child_instance": x, "parent_instance": y,
                              "true_at_closing": true})

    def _decide(self, tick: int, rows: list[dict[str, Any]], seal: str, confirmed: Mapping[str, int],
                nodes: Mapping[str, str], majority: Mapping[str, str | None],
                truth_of: Mapping[str, Mapping[tuple[str, str], bool]], node_transaction: str, base: Any) -> None:
        open_on = [e for e in self.store.open_edges("on") if not (stores.is_composite(e["child"]) or stores.is_composite(e["parent"]))]
        of_kind = {kind: [row for row in rows if cand.EDGE_TYPE_OF[row["type"]] == kind] for kind in self.edge_types}
        labels = None
        if self.label_rows:
            found: dict[str, dict[str, Any]] = {}
            for kind in self.edge_types:
                found.update(teacher.label_rows(of_kind[kind], majority, truth_of[kind]))
            labels = {row["candidate_id"]: found[row["candidate_id"]] for row in rows}  # in row order
            self.labels_by_tick.append({"tick": tick, "seal": seal, "labels": labels})
            for kind in self.edge_types:
                self.miss[kind].update(teacher.recall_miss(of_kind[kind], labels, self.store, majority, truth_of[kind], nodes,
                                                           edge_type=kind))
                self.recall[kind].add(of_kind[kind], labels, truth_of[kind])
                self.consistency[kind].add(of_kind[kind], labels, truth_of[kind])
        truth = truth_of["on"]
        if self.counter is not None:
            self.counter.tick(open_on, of_kind.get("on", []), confirmed, tick=tick, previous_tick=self.previous_tick, true_now={
                e["edge_id"]: teacher.edge_status(e["child"], e["parent"], majority, truth)["true"] for e in open_on})
        close = None
        if self.persistence is not None:
            step = arms.persistence_step(self.filter_state, open_on, of_kind.get("on", []), confirmed, tick=tick,
                                         previous_tick=self.previous_tick, parameters=self.persistence)
            self.filter_state, close = step["state"], step["close"]
        needs = arms.needs(self.arm)
        decision = arms.decide(self.arm, rows, scorer=self.scorer, labels=labels if needs["labels"] else None, close=close,
                               rule_types=getattr(self.scorer, "rule_types", ()))  # heads.Scorer names its untrained types
        chosen = arms.select(rows, decision, self.store, nodes, tick=tick)
        before = {edge["edge_id"]: edge for edge in self.store.open_edges()}
        receipt = self.store.execute(chosen["program"], tick=tick, nodes=nodes,
                                     transaction=stores.transaction_id(node_transaction, arm=self.arm, stage="decide"))
        _require(receipt["committed"], f"edge_program_refused:{tick}:{receipt['code']}")
        reasons = {atom["edge_id"]: atom["reason"] for atom in chosen["program"] if atom["atom"] == "UNLINK"}
        for edge_id in receipt["closed"]:
            self._closure(before[edge_id], tick, reasons[edge_id], "decision", base, truth=truth_of[before[edge_id]["type"]])
        if self.counter is not None:
            for edge_id in receipt["opened"]:
                edge = self.store.edges[edge_id]
                if edge["type"] == "on":
                    self.counter.opened(edge_id, teacher.edge_status(edge["child"], edge["parent"], majority, truth)["true"])
        self.counts["rows"] += len(rows)
        self.counts["links"] += len(receipt["opened"])
        self.counts["unlinks"] += len(receipt["closed"])
        self.counts["links_skipped"] += len(chosen["skipped"])
        self.decisions.append({"tick": tick, "seal": seal, "transaction_id": receipt["transaction_id"],
                               "program": chosen["program"], "linked": chosen["linked"], "unlinked": chosen["unlinked"],
                               "skipped": chosen["skipped"], "opened": receipt["opened"], "closed": receipt["closed"],
                               "probabilities": {cid: round(p, 6) for cid, p in sorted(decision["probabilities"].items())}})

    # -- after the run --------------------------------------------------------------------------------------------

    def outputs(self) -> dict[str, Any]:
        """The episode's edge-layer record, JSON-ready (module docstring)."""

        cand.verify_chain(self.sealed)
        stored = {edge["edge_id"] for edge in self.store.closed_edges()}
        return {
            "schema_version": SCHEMA_VERSION, "arm": self.arm, "period": self.period, "types": list(self.types),
            "edge_types": list(self.edge_types), "frames": self.frames, "label_rows": self.label_rows,
            "candidates": self.sealed, "labels": self.labels_by_tick, "decisions": self.decisions,
            "edge_counts": {kind: dict(self.edge_counts[kind]) for kind in self.edge_types},
            "recall_miss": {kind: dict(sorted(self.miss[kind].items())) for kind in self.edge_types} if self.label_rows else None,
            "candidate_recall": {kind: self.recall[kind].summary() for kind in self.edge_types} if self.label_rows else None,
            "label_consistency": {kind: self.consistency[kind].summary() for kind in self.edge_types} if self.label_rows else None,
            "pair_counts": {kind: counts.rows() for kind, counts in self.pairs.items()},
            "held": self.held.rows(), "truth_changes": self.changes.rows,
            "closures": [{**row, "in_history": row["edge_id"] in stored} for row in self.closures],
            "counts": dict(sorted(self.counts.items())), "violations": self.violations,
            "evidence_counts": dict(sorted(self.evidence.counts.items())),
            "persistence_counts": dict(self.counter.counts) if self.counter is not None else None,
            "persistence_parameters": self.persistence, "truth": self.clock.summary(),
            "store": self.store.to_json(), "store_digest": self.store.digest(), "store_size": self.store.size(),
            "export_at_end": self.store.export(self.store.tick),
        }


class LayeredObserver:
    """What the observed teacher calls per frame: the base observer, then each edge layer in the given order.  Every
    other attribute is the base observer's, so a job reads its reports as before.

    ``layers``: one ``EdgeLayer`` or a list with one layer per arm.  In a list the first layer owns the evidence and
    every other layer must have been given it; arm names are distinct."""

    def __init__(self, base: Any, layers: EdgeLayer | Sequence[EdgeLayer]) -> None:
        self.base = base
        self.layers = [layers] if isinstance(layers, EdgeLayer) else list(layers)
        _require(len(self.layers) >= 1, "no_edge_layer")
        _require(len({layer.arm for layer in self.layers}) == len(self.layers), "edge_layer_arm_repeated")
        first = self.layers[0]
        _require(first.owns_evidence, "first_layer_must_own_the_evidence")
        _require(all(layer.evidence is first.evidence and not layer.owns_evidence for layer in self.layers[1:]),
                 "layers_must_share_the_first_layers_evidence")
        self.layer = first

    def observe(self, step: Mapping[str, Any], record: Mapping[str, Any], **kwargs: Any) -> None:
        self.base.observe(step, record, **kwargs)
        for layer in self.layers:
            layer.frame(step, cache_frame=kwargs["cache_frame"], private_record=kwargs["private_record"], base=self.base)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)


__all__ = ["EdgeLayer", "Held", "LayeredObserver", "P2EdgeLayerError", "SCHEMA_VERSION", "TruthChanges"]
