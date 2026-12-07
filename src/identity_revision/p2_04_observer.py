"""P2-04-0: the observer of one replayed episode (P2-04-P Section 8, step P2-04-0).

The job runs the frozen node audit (``dea8c20``) with the P2-02 observer mechanism: the teacher class is swapped for
``p2_02_observer.observed_teacher_class`` and this observer is called after every frozen ``label_frame``.  It extends
``p2_02_observer.Observer`` in its reading role (P2-02's variant ``frozen``: labels, totals, the ruling 102-0 events)
and keeps a live ``IdentityLedger`` in every variant.

Per frame, in every variant:
- the truth clock advances on the private record's ``object_visibility`` (``p2_04_edges.TruthClock``);
- the inventory counts pieces, whole coverage and, at the end, structural records (``p2_04_inventory``);
- the private keys of the frame are collected (the ``___k`` truth), and for a relocated object the first world
  position a private record gives after the window (check 1).

By variant (``p2_04_compose.VARIANTS``):
- ``frozen``: edges are scored on the committed memory.  Per edge type the O-E bound and every ``derived`` variant,
  judged by the ledger's strict majorities, over the present records (active and dormant).  Nothing is written back.
- ``fold``: at every deduplication tick the piece components are merged (``fold_repair``) and the runner's state is
  replaced, with the bookkeeping the P2-02 observer uses for its repairs.  Frame t's own metrics are those of the
  memory before the repair, as in P2-02.
- ``compose``: ``dedup_filter`` is what the job installs around the frozen deduplication's candidate pairs.  After
  each frame the composites are updated and the object view of the committed memory is scored with the frozen
  per-frame functions (``p2_02_observer.OpenLoopEvaluation``); ``object_report`` aggregates them with the frozen
  ``episode_report``.  The node memory is never edited.  ``object_scorer_check`` compares the scorer with the frozen
  teacher on the frames without a composite.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Mapping, Sequence

from identity_revision import p2_02_errors as errors
from identity_revision import p2_02_observer as obs
from identity_revision import p2_02_oracle as oracle
from identity_revision import p2_04_compose as compose
from identity_revision import p2_04_edges as edges
from identity_revision import p2_04_inventory as inventory
from vsmt import lean_runner as lr
from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-04-observer-v1"
ORACLE_ARM = "O-E"


def derived_arm(name: str) -> str:
    return f"derived.{name}"


class _NodeOwner:
    """``ledger.owner`` followed into the object view: a member's evidence belongs to its composite's node."""

    def __init__(self, ledger: errors.IdentityLedger, node_of: Mapping[str, str]) -> None:
        self.ledger = ledger
        self.node_of = node_of

    def owner(self, key: str) -> str | None:
        owner = self.ledger.owner(key)
        return None if owner is None else self.node_of.get(owner, owner)


class CompositionObserver(obs.Observer):
    """See the module docstring.  ``on_rows``: the episode's ``on`` truth rows (``p2_04_truth.on_truth``)."""

    def __init__(self, *, variant: str, dedup_period: int, on_rows: Sequence[Mapping[str, Any]], min_pixels: int,
                 derived_rule: Mapping[str, Any], whole_min_share: float) -> None:
        obs._require(variant in compose.VARIANTS, f"p2_04_variant_unknown:{variant}")
        super().__init__(variant="frozen", dedup_period=dedup_period)
        edges.check_derived_rule(derived_rule)
        self.p4_variant = variant
        self.rule = derived_rule
        if variant == "fold":
            self.surface = obs.SurfaceStore()
        self.clock = edges.TruthClock(on_rows, min_pixels=min_pixels)
        self.inventory = inventory.Inventory(whole_min_share=whole_min_share)
        arms = {kind: [ORACLE_ARM, *(derived_arm(name) for name in edges.DERIVED_VARIANTS[kind])] for kind in edges.EDGE_TYPES}
        self.edge_counts = {kind: {arm: edges.empty_counts() for arm in arms[kind]} for kind in edges.EDGE_TYPES}
        self.composites = compose.Composites() if variant == "compose" else None
        self.object_eval = obs.OpenLoopEvaluation() if variant == "compose" else None
        self.compose_counts: Counter = Counter()
        self.plain_frames: list[int] = []
        self.private_keys: set[str] = set()
        self.first_position_after_window: dict[str, list[float]] = {}

    def bind(self, teacher: Any) -> "CompositionObserver":
        super().bind(teacher)
        self.ledger = errors.IdentityLedger(self.labels)  # live in every variant
        return self

    # -- compose: the filter the job installs around the frozen deduplication ---------------------------------

    def dedup_filter(self, entities: Sequence[Mapping[str, Any]], pairs: list[tuple[int, int]], *,
                     ahead: Callable[[str], str | None] | None) -> list[tuple[int, int]]:
        obs._require(self.composites is not None and self.labels is not None, "dedup_filter_outside_compose")
        out = compose.filter_pairs(entities, pairs, composites=self.composites, labels=self.labels, ahead=ahead)
        self.compose_counts["filter_calls"] += 1
        self.compose_counts["candidate_pairs"] += len(pairs)
        self.compose_counts["exempt_pairs"] += len(out["exempt"])
        self.compose_counts["bridge_pairs"] += len(out["bridge"])
        return out["kept"]

    # -- one frame ----------------------------------------------------------------------------------------------

    def observe(self, step: Mapping[str, Any], record: Mapping[str, Any], *, teacher: Any, cache_frame: Mapping[str, Any],
                private_record: Mapping[str, Any], instances: Mapping[str, Mapping[str, Any]],
                truth_table: Mapping[str, Any], tracker_truth: Mapping[str, Any]) -> None:
        super().observe(step, record, teacher=teacher, cache_frame=cache_frame, private_record=private_record,
                        instances=instances, truth_table=truth_table, tracker_truth=tracker_truth)
        state = step["state"]
        memory = state["memory"]
        tick = int(step["receipt"]["tick"])
        frame_index = tick - 1
        log_record = memory["transaction_log"][-1]
        visibility = private_record["object_visibility"]
        self.private_keys.update(str(key) for key in private_record["object_id_to_entity_id"])
        self._positions(teacher, frame_index)
        frame_truth = self.clock.advance(frame_index, visibility)
        self.inventory.frame(log_record=log_record, labels=self.labels, instances=instances, visibility=visibility)
        if self.p4_variant == "frozen":
            self._score_edges(memory, frame_truth)
        elif self.p4_variant == "compose":
            self.compose_counts.update(compose.frame_unions(self.composites, log_record, self.ledger))
            view, node_of = compose.object_view(memory, self.composites)
            self.compose_counts["frames_with_composites"] += int(bool(node_of))
            if not node_of:
                self.plain_frames.append(frame_index)
            self.object_eval.frame(teacher=teacher, record=record, receipt=step["receipt"], memory=view,
                                   ledger=_NodeOwner(self.ledger, node_of), truth_table=truth_table,
                                   tracker_truth=tracker_truth)
        elif tick % self.period == 0:
            self._fold(state, tick)
        self.final_memory = state["memory"]

    def _positions(self, teacher: Any, frame_index: int) -> None:
        """The first world position a private record gives each relocated object after the window (the frozen
        tracker marks it ``private_record``; until then the object sits at the log's placement point)."""

        tracker = getattr(teacher, "tracker", None)
        if tracker is None or not teacher._after_window(frame_index):
            return
        for key in tracker.relocated:
            if key not in self.first_position_after_window and tracker.position_source.get(key) == "private_record":
                self.first_position_after_window[str(key)] = [float(v) for v in tracker.position[key]]

    def _present_majorities(self, memory: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], dict[str, str | None]]:
        present = [e for e in memory["entities"] if e["state"] in lt.MEMORY_PRESENT_STATES]
        return present, {str(e["entity_id"]): self.ledger.majority_of(str(e["entity_id"])) for e in present}

    def _score_edges(self, memory: Mapping[str, Any], frame_truth: Mapping[str, Mapping[tuple[str, str], bool]]) -> None:
        present, majority = self._present_majorities(memory)
        carriers: dict[str, list[str]] = {}
        for entity_id in sorted(majority):
            if majority[entity_id] is not None:
                carriers.setdefault(majority[entity_id], []).append(entity_id)
        derived = edges.derived_edges(present, self.rule)
        for kind in edges.EDGE_TYPES:
            truth = frame_truth[kind]
            counts = self.edge_counts[kind]
            edges.add_counts(counts[ORACLE_ARM], edges.score_frame(edges.oracle_edges(truth, carriers), majority, truth))
            for name, predicted in derived[kind].items():
                edges.add_counts(counts[derived_arm(name)], edges.score_frame(predicted, majority, truth))

    def _fold(self, state: dict[str, Any], tick: int) -> None:
        memory = state["memory"]
        result = compose.fold_repair(memory, self.ledger)
        if result["edits"]:
            self.edits_by_tick[tick] = result["edits"]
            self.journal.extend(result["journal"])
        repaired = result["memory"]
        if repaired is memory:
            return
        live = sorted(str(e["entity_id"]) for e in repaired["entities"])
        state["memory"] = repaired
        state["existence_history"] = oracle.inherit_history(state["existence_history"], result["journal"], live)
        state["surface_points"] = oracle.surface_store_after(state["surface_points"], repaired, self.surface)
        state["arm_state"] = lr._prune_arm_state(state["arm_state"], set(live))
        self.repairs_changing_memory += 1

    # -- after the run --------------------------------------------------------------------------------------------

    def object_report(self, teacher: Any) -> dict[str, Any]:
        """compose: the frozen ``episode_report`` over the object-view frames."""

        obs._require(self.object_eval is not None, "object_view_outside_compose")
        return obs.open_loop_report(teacher, self.object_eval)

    def object_scorer_check(self, teacher: Any) -> dict[str, Any]:
        """compose: on a frame without a live composite the object view is the memory itself, so the frame the
        object-view scorer wrote must equal the frozen teacher's in both node columns.  A difference would enter the
        compose minus frozen comparison as an effect of the scorer."""

        obs._require(self.object_eval is not None, "object_view_outside_compose")
        differing = [index for index in self.plain_frames
                     if any(self.object_eval.frames[index][name] != teacher.frames[index][name]
                            for name in ("node_prf1", "node_prf1_iou"))]
        return {"frames": len(self.plain_frames), "differing": len(differing), "first_differing": differing[:5]}

    def object_idf1(self) -> dict[str, Any]:
        """IDF1 of the object view: the ledger's table with each composite's rows summed (the plain table without
        composites)."""

        table = compose.object_contingency(self.ledger, self.composites) if self.composites is not None \
            else self.ledger.contingency()
        return errors.idf1(table, self.totals)

    def summary(self) -> dict[str, Any]:
        """The episode's P2-04-0 counts, JSON-ready."""

        _, majority = self._present_majorities(self.final_memory)
        out: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION, "variant": self.p4_variant, "frames": self.frames,
            "truth": self.clock.summary(), "inventory": self.inventory.summary(majority),
            "edges": self.edge_counts if self.p4_variant == "frozen" else None,
            "fold": None, "compose": None}
        if self.p4_variant == "fold":
            out["fold"] = {"merges": len(self.journal), "merged_sources": sum(len(e["sources"]) for e in self.journal),
                           "repairs_changing_memory": self.repairs_changing_memory}
        if self.p4_variant == "compose":
            live = [str(e["entity_id"]) for e in self.final_memory["entities"]]
            groups = self.composites.live_groups(live)
            out["compose"] = {**{name: int(self.compose_counts.get(name, 0)) for name in (
                "filter_calls", "candidate_pairs", "exempt_pairs", "bridge_pairs", "bridged_folds", "members_by_fold",
                "piece_unions", "frames_with_composites")},
                "composites_at_end": len(groups), "members_at_end": sum(len(m) for m in groups.values())}
        return out


__all__ = ["CompositionObserver", "ORACLE_ARM", "SCHEMA_VERSION", "derived_arm"]
