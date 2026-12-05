"""P2-02 (D-225-P items 1, 6 and 7): the observer attached to the frozen teacher of one replayed run.

The P2 job runs the node audit of the S3-04 freeze commit (``dea8c20``) unchanged.  It only swaps the teacher class
for ``observed_teacher_class(EpisodeTeacher, attach)``.  After the frozen ``label_frame`` of a frame the observer:

- stores what the analysis and the oracle need:
  - the executor fields of every view fragment (``FragmentStore``);
  - the surface points of every fragment (``SurfaceStore``, feedback variants only);
  - the oracle partition (each fragment's dominant instance; the labels are the teacher's own ``evidence``);
  - the recall sets of the frame's BIRTH fragments;
  - the ruling 102-0 events;
  - each moved object's pre-move evidence keys and its largest pre-move instance region;
- replays the tick's log record into a live ``IdentityLedger``;
- at a deduplication tick, for O, OS, OM and OG, repairs the committed memory and writes it, with the existence
  history, surface store and arm state that go with it, into the runner's state in place.  The frozen runner
  continues from that state.  Frame t's own metrics are those of the memory before the repair;
- beside the frozen run (``open_loop``, variant OL), applies the oracle edits to an open-loop ledger only.  It then
  scores every frame's relabelled memory with the frozen per-frame metric functions, and ``open_loop_report``
  aggregates those frames with the frozen ``episode_report``.

The frozen variant only reads.  Nothing here edits a frozen module; the two wrappers (``fragment_instances`` and the
truth-table builder) return the frozen values unchanged.

Example (instance front end, variant O, deduplication every 10 ticks).  At tick 10 the ledger shows record e1 holding
mug and bowl fragments.  ``Observer.observe`` calls ``p2_02_oracle.repair``, which closes e1 and opens a mug and a bowl
successor.  It then sets ``step["state"]["memory"]`` to the repaired memory, gives both successors e1's existence
history, refills the surface store for their latest evidence and prunes the arm state.  Tick 11 of the frozen runner
reads that state.
"""

from __future__ import annotations

import copy
from collections import Counter
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from cpmt.hashing import clone_json
from identity_revision import p2_02_errors as errors
from identity_revision import p2_02_oracle as oracle
from vsmt import lean_evaluation as ev
from vsmt import lean_memory as lm
from vsmt import lean_runner as lr
from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-02-observer-v1"
FEEDBACK_VARIANTS = ("O", "OS", "OM", "OG")
REPLAYED_VARIANTS = ("frozen", *FEEDBACK_VARIANTS)
#: Fields the frozen teacher leaves out of ``self.frames`` (``EpisodeTeacher.label_frame``); OL frames match them.
FROZEN_FRAME_EXCLUDED = ("training_record", "nuisance", "targets", "existence_labels", "existence_truth_box_iou")


class P2ObserverError(ValueError):
    """A replay does not satisfy the observer's contract."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ObserverError(code)


# --------------------------------------------------------------------------
# compact stores
# --------------------------------------------------------------------------

class FragmentStore(Mapping):
    """Executor fields (``lean_memory.FRAGMENT_FIELDS``) of every view fragment, by evidence key.

    Descriptors are kept as float64 arrays, which hold the view's Python floats exactly.  Each read returns
    ``{"tick", "fragment"}`` with a fresh copy, so a rebuilt entity never shares a list with the store.
    """

    def __init__(self) -> None:
        self._tick: dict[str, int] = {}
        self._descriptor: dict[str, np.ndarray] = {}
        self._rest: dict[str, dict[str, Any]] = {}

    def add(self, tick: int, frame_digest: str, fragments: Sequence[Mapping[str, Any]]) -> None:
        for fragment in fragments:
            key = errors.evidence_key(str(frame_digest), str(fragment["fragment_id"]))
            _require(key not in self._tick, f"fragment_stored_twice:{key}")
            self._tick[key] = int(tick)
            self._descriptor[key] = np.asarray(fragment["descriptor"], dtype=np.float64)
            self._rest[key] = {name: clone_json(fragment[name]) for name in sorted(lm.FRAGMENT_FIELDS) if name != "descriptor"}

    def __getitem__(self, key: str) -> dict[str, Any]:
        return {"tick": self._tick[key],
                "fragment": {**clone_json(self._rest[key]), "descriptor": self._descriptor[key].tolist()}}

    def __iter__(self) -> Iterator[str]:
        return iter(self._tick)

    def __len__(self) -> int:
        return len(self._tick)

    def __contains__(self, key: object) -> bool:
        return key in self._tick


class SurfaceStore(Mapping):
    """The public surface points of every fragment (``fragment_surface_points``), by evidence key.

    The frozen runner keeps only the points of each entity's latest evidence; after a repair a successor's latest
    evidence may be a fragment it has already dropped, so ``p2_02_oracle.surface_store_after`` refills it from here.
    """

    def __init__(self) -> None:
        self._points: dict[str, np.ndarray] = {}

    def add(self, frame_digest: str, points_by_fragment: Mapping[str, Sequence[Sequence[float]]]) -> None:
        for fragment_id, points in points_by_fragment.items():
            key = errors.evidence_key(str(frame_digest), str(fragment_id))
            _require(key not in self._points, f"surface_points_stored_twice:{key}")
            self._points[key] = np.asarray(points, dtype=np.float64).reshape(-1, 3)

    def __getitem__(self, key: str) -> list[list[float]]:
        return self._points[key].tolist()

    def __iter__(self) -> Iterator[str]:
        return iter(self._points)

    def __len__(self) -> int:
        return len(self._points)

    def __contains__(self, key: object) -> bool:
        return key in self._points


class _FrameCache(dict):
    """``relabelled_memory``'s rebuild cache, pruned after every frame to the slots that frame used."""

    def __init__(self, previous: Mapping[tuple[str, ...], Any]) -> None:
        super().__init__(previous)
        self.used: set[tuple[str, ...]] = set()

    def __contains__(self, slot: object) -> bool:
        hit = super().__contains__(slot)
        if hit:
            self.used.add(slot)  # type: ignore[arg-type]
        return hit

    def __setitem__(self, slot: tuple[str, ...], value: Any) -> None:
        super().__setitem__(slot, value)
        self.used.add(slot)

    def kept(self) -> dict[tuple[str, ...], Any]:
        return {slot: dict.__getitem__(self, slot) for slot in self.used}


# --------------------------------------------------------------------------
# OL: the frozen per-frame metrics on the relabelled memory
# --------------------------------------------------------------------------

class OpenLoopEvaluation:
    """Per-frame records of the relabelled memory, shaped like the frozen teacher's ``frames``.

    Recomputed on the relabelled memory, with the frozen functions and the frozen teacher's truth for the frame:
    - node P/R/F1 (both columns), contamination and the per-frame counts (``lt.evaluate_frame``);
    - size (``lt.size_and_cost``);
    - Missing residual (``lt.missing_residual_rate``);
    - recovery correctness (``lt.object_memory_correct``; observability is the frozen flag);
    - identity continuity (``lt.identity_continuity``): carriers from the relabelled memory at the window end, and
      the reappearance fragment's OL record in place of the frozen entity;
    - retrieval success (``lt.retrieval_success``).
    Kept as frozen, because the runner's decisions are the frozen run's: the decomposition, the false-retract counts
    and the runtime.
    """

    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []
        self.recovery_frames: list[dict[str, dict[str, bool]]] = []
        self.continuity = {"kept": 0, "judged": 0, "no_prior_carrier": 0}
        self.retrieval = {"successes": 0, "events": 0, "no_query": 0, "empty_candidates": 0}
        self.retrieval_per_object: dict[str, Any] = {}
        self.carriers_before_move: dict[str, list[str]] = {}
        self.cache: dict[tuple[str, ...], Any] = {}
        self.edited = False
        self.relabelled_frames = 0

    def relabel(self, memory: Mapping[str, Any], ledger: errors.IdentityLedger,
                fragments: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Any]:
        """The frozen memory itself until the first OL edit (the partition is then the frozen one), else relabelled."""

        if not self.edited:
            return memory
        cache = _FrameCache(self.cache)
        relabelled = oracle.relabelled_memory(memory, ledger, fragments, cache=cache)
        self.cache = cache.kept()
        self.relabelled_frames += 1
        return relabelled

    def frame(self, *, teacher: Any, record: Mapping[str, Any], receipt: Mapping[str, Any], memory: Mapping[str, Any],
              ledger: errors.IdentityLedger, truth_table: Mapping[str, Any], tracker_truth: Mapping[str, Any]) -> None:
        evidence = teacher.evidence
        delta = teacher.policy["delta_moved_m"]
        frame_index = int(record["frame_index"])
        frame_eval = lt.evaluate_frame(memory, truth_objects=truth_table, evidence_instance=evidence,
                                       iou_min=teacher.iou_min, delta_moved_m=delta)
        size = lt.size_and_cost(memory, runtime_per_frame_s=record["size_and_cost"]["runtime_per_frame_s"],
                                peak_memory_bytes=record["size_and_cost"]["peak_memory_bytes"])
        if teacher.window_end is not None and frame_index == teacher.window_end:  # as EpisodeTeacher._snapshot_places
            identities = lt.entity_identities(memory, evidence)
            for key, kind in teacher.interventions.items():
                if kind in ev.CONTINUITY_KINDS:
                    self.carriers_before_move[key] = sorted(
                        entity_id for entity_id, identity in identities.items() if identity["key"] == key)
        missing = recovery = continuity = None
        if teacher._after_window(frame_index):
            missing_objects = {
                key: {"old_centroid_m": list(teacher.old_place[key]["centroid_m"]),
                      "old_place_observable_since_intervention": key in teacher.old_place_observable_since}
                for key, kind in teacher.interventions.items() if kind in ev.MISSING_KINDS}
            missing = lt.missing_residual_rate(memory, evidence_instance=evidence, missing_objects=missing_objects,
                                               delta_moved_m=delta)
            recovery = {}
            for key, flags in record["recovery_flags"].items():
                correct = lt.object_memory_correct(memory, evidence_instance=evidence, key=key,
                                                   expectation=teacher._expectation(key), delta_moved_m=delta)
                recovery[key] = {"observable": bool(flags["observable"]), "correct": bool(correct)}
            self.recovery_frames.append(recovery)
            frozen = record["identity_continuity"]
            if frozen is not None:
                reobserved = {str(k): str(v) for k, v in frozen["reobserved"].items()}
                assignment = {}
                for fragment_id in reobserved.values():
                    column = str(receipt["assignment"][fragment_id])
                    owner = ledger.owner(errors.evidence_key(str(receipt["frame_digest"]), fragment_id))
                    assignment[fragment_id] = column if owner is None or column.startswith(errors.BIRTH_COLUMN_PREFIX) else owner
                continuity = lt.identity_continuity(reobserved=reobserved, carriers_before_move=self.carriers_before_move,
                                                    assignment=assignment)
                for name in ("kept", "judged", "no_prior_carrier"):
                    self.continuity[name] += int(continuity[name])
                continuity["reobserved"] = dict(reobserved)
                queries = {key: teacher.retrieval_query_sum[key] for key in reobserved if key in teacher.retrieval_query_sum}
                self.retrieval["no_query"] += len(reobserved) - len(queries)
                if queries:
                    retrieved = lt.retrieval_success(memory, queries=queries, object_state=ev.object_state_from_truth(tracker_truth),
                                                     evidence_instance=evidence, delta_moved_m=delta)
                    for name in ("successes", "events", "empty_candidates"):
                        self.retrieval[name] += int(retrieved[name])
                    self.retrieval_per_object.update(retrieved["per_object"])
        overrides = {
            "node_prf1": {name: frame_eval[name] for name in lt.METRIC_FIELDS["node_prf1"]},
            "node_prf1_iou": {name: frame_eval["node_prf1_iou"][name] for name in lt.METRIC_FIELDS["node_prf1_iou"]},
            "contamination_fraction": frame_eval["contamination_fraction"],
            "stale_entities": frame_eval["stale_entities"], "wrongly_absent_objects": frame_eval["wrongly_absent_objects"],
            "out_of_scope_entities": frame_eval["out_of_scope_entities"],
            "identity_ambiguous_entities": frame_eval["identity_ambiguous_entities"],
            "size_and_cost": size, "missing_residual": missing, "recovery_flags": recovery, "identity_continuity": continuity,
        }
        self.frames.append({**{k: v for k, v in record.items() if k not in FROZEN_FRAME_EXCLUDED}, **overrides})


def open_loop_report(teacher: Any, evaluation: OpenLoopEvaluation) -> dict[str, Any]:
    """The frozen ``episode_report`` over the OL frames: a shallow copy of the teacher with the OL fields swapped in."""

    shadow = copy.copy(teacher)
    shadow.frames = evaluation.frames
    shadow.recovery_frames = evaluation.recovery_frames
    shadow.continuity = dict(evaluation.continuity)
    shadow.retrieval = dict(evaluation.retrieval)
    shadow.retrieval_per_object = dict(evaluation.retrieval_per_object)
    shadow.carriers_before_move = dict(evaluation.carriers_before_move)
    return type(teacher).episode_report(shadow)


# --------------------------------------------------------------------------
# the observer
# --------------------------------------------------------------------------

class Observer:
    """Per-frame bookkeeping, the live ledgers and the repair hook of one replayed run (see the module docstring)."""

    def __init__(self, *, variant: str, dedup_period: int, open_loop: bool = False) -> None:
        _require(variant in REPLAYED_VARIANTS, f"replayed_variant_unknown:{variant}")
        _require(not open_loop or variant == "frozen", "open_loop_runs_beside_the_frozen_replay_only")
        _require(int(dedup_period) >= 1, "dedup_period_invalid")
        self.variant = variant
        self.feedback = variant in FEEDBACK_VARIANTS
        self.period = int(dedup_period)
        self.labels: Mapping[str, str | None] | None = None
        self.partition: dict[str, str | None] = {}
        self.fragments = FragmentStore() if (self.feedback or open_loop) else None
        self.surface = SurfaceStore() if self.feedback else None
        self.recall_births: dict[int, dict[str, list[str]]] = {}
        self.totals: Counter = Counter()
        self.events: list[dict[str, Any]] = []
        self.pre_move_keys: dict[str, list[str]] = {}
        self.max_pre_move_pixels: dict[str, int] = {}
        self.ledger: errors.IdentityLedger | None = None
        self.edits_by_tick: dict[int, list[dict[str, Any]]] = {}
        self.journal: list[dict[str, Any]] = []
        self.open_loop = OpenLoopEvaluation() if open_loop else None
        self.ol_ledger: errors.IdentityLedger | None = None
        self.ol_edits_by_tick: dict[int, list[dict[str, Any]]] = {}
        self.ol_journal: list[dict[str, Any]] = []
        self.final_memory: Mapping[str, Any] | None = None
        self.frames = 0
        self.repairs_changing_memory = 0

    def bind(self, teacher: Any) -> "Observer":
        """Read the labels from the teacher's own ``evidence`` (filled by ``label_frame`` before the observer runs)."""

        self.labels = teacher.evidence
        if self.feedback:
            self.ledger = errors.IdentityLedger(self.labels)
        if self.open_loop is not None:
            self.ol_ledger = errors.IdentityLedger(self.labels, open_loop=True)
        return self

    def observe(self, step: Mapping[str, Any], record: Mapping[str, Any], *, teacher: Any, cache_frame: Mapping[str, Any],
                private_record: Mapping[str, Any], instances: Mapping[str, Mapping[str, Any]],
                truth_table: Mapping[str, Any], tracker_truth: Mapping[str, Any]) -> None:
        _require(self.labels is not None, "observer_not_bound")
        receipt = step["receipt"]
        state = step["state"]
        tick = int(receipt["tick"])
        digest = str(receipt["frame_digest"])
        frame_index = tick - 1
        memory = state["memory"]
        _require(int(memory["tick"]) == tick and int(record["tick"]) == tick, "observer_out_of_step")
        _require(set(record["targets"]) <= set(instances), "fragment_instances_not_captured_for_this_frame")

        # labels (the teacher's evidence), the oracle partition and the in-scope totals
        for fragment_id, target in record["targets"].items():
            key = errors.evidence_key(digest, str(fragment_id))
            label = target["key"]
            if errors.in_scope_instance(label):
                self.totals[str(label)] += 1
            self.partition[key] = errors.fragment_label(instances[fragment_id]["overlap"])["dominant"]
        if self.fragments is not None:
            self.fragments.add(tick, digest, step["view"]["fragments"])
        if self.surface is not None:
            self.surface.add(digest, cache_frame[lr.PUBLIC_DEPTH_VIEW_KEY]["fragment_surface_points"])
        births = {str(fid): [str(e) for e in receipt["recall"].get(fid, ())] for fid, column in receipt["assignment"].items()
                  if str(column).startswith(errors.BIRTH_COLUMN_PREFIX)}
        if births:
            self.recall_births[tick] = births

        # pre-move evidence and pixels of the moved objects (up to the window end), then the 102-0 events
        moved = sorted(key for key, kind in teacher.interventions.items() if kind in ev.CONTINUITY_KINDS)
        if moved and teacher.window_end is not None and frame_index <= teacher.window_end:
            for fragment_id, target in sorted(record["targets"].items()):
                if target["key"] in moved:
                    self.pre_move_keys.setdefault(str(target["key"]), []).append(errors.evidence_key(digest, str(fragment_id)))
            visibility = private_record["object_visibility"]
            for key in moved:
                self.max_pre_move_pixels[key] = max(self.max_pre_move_pixels.get(key, 0), int(visibility.get(key, 0)))
        continuity = record["identity_continuity"]
        if continuity is not None:
            for key, fragment_id in sorted(continuity["reobserved"].items()):
                self.events.append({"object": str(key), "tick": tick, "reappearance_key": errors.evidence_key(digest, str(fragment_id)),
                                    "carriers": [str(c) for c in teacher.carriers_before_move.get(key, [])],
                                    "assigned": receipt["assignment"].get(fragment_id),
                                    "recall": [str(e) for e in receipt["recall"].get(fragment_id, ())]})

        # the live ledgers, OL scoring (before this tick's OL edits), then the repair at a deduplication tick
        log_record = memory["transaction_log"][-1]
        _require(int(log_record["tick"]) == tick, "log_record_not_of_this_tick")
        recall = self.recall_births.get(tick)
        if self.ledger is not None:
            self.ledger.apply_log_record(log_record, recall=recall)
        if self.ol_ledger is not None:
            self.ol_ledger.apply_log_record(log_record, recall=recall)
            relabelled = self.open_loop.relabel(memory, self.ol_ledger, self.fragments)
            self.open_loop.frame(teacher=teacher, record=record, receipt=receipt, memory=relabelled, ledger=self.ol_ledger,
                                 truth_table=truth_table, tracker_truth=tracker_truth)
        if tick % self.period == 0:
            if self.feedback:
                self._repair(state, tick)
            if self.ol_ledger is not None:
                result = oracle.repair(memory, self.ol_ledger, variant="OL", fragments=self.fragments, partition_of=self.partition)
                if result["edits"]:
                    self.ol_edits_by_tick[tick] = result["edits"]
                    self.ol_journal.extend(result["journal"])
                    self.open_loop.edited = True
        self.final_memory = state["memory"]
        self.frames += 1

    def _repair(self, state: dict[str, Any], tick: int) -> None:
        memory = state["memory"]
        result = oracle.repair(memory, self.ledger, variant=self.variant, fragments=self.fragments, partition_of=self.partition)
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

    # -- after the run --------------------------------------------------------

    def run_inputs(self, transaction_log: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Everything ``p2_02_errors.analyse_run`` reads (the run's history log), JSON-ready."""

        return {"transaction_log": list(transaction_log), "labels": dict(self.labels),
                "partition_differs": {k: v for k, v in sorted(self.partition.items()) if v != self.labels.get(k)},
                "totals": dict(sorted(self.totals.items())),
                "recall_births": {str(t): v for t, v in sorted(self.recall_births.items())},
                "continuity_events": list(self.events), "pre_move_keys": dict(sorted(self.pre_move_keys.items())),
                "max_pre_move_pixels": dict(sorted(self.max_pre_move_pixels.items())),
                "oracle_edits_by_tick": {str(t): v for t, v in sorted(self.edits_by_tick.items())}, "journal": list(self.journal),
                "ol_edits_by_tick": {str(t): v for t, v in sorted(self.ol_edits_by_tick.items())}, "ol_journal": list(self.ol_journal)}

    def analyse(self, transaction_log: Sequence[Mapping[str, Any]], *, open_loop: bool = False) -> dict[str, Any]:
        """``analyse_run`` of this run (closed loop: checked against the final memory) or of its OL partition."""

        if open_loop:
            _require(self.ol_ledger is not None, "no_open_loop_ledger")
        edits = self.ol_edits_by_tick if open_loop else self.edits_by_tick
        return errors.analyse_run(
            transaction_log, labels=self.labels, totals=self.totals, recall_by_tick=self.recall_births,
            oracle_edits_by_tick=edits, continuity_events=self.events, pre_move_keys=self.pre_move_keys,
            max_pre_move_pixels=self.max_pre_move_pixels, final_memory=None if open_loop else self.final_memory,
            open_loop=open_loop)

    def journal_summary(self, *, open_loop: bool = False) -> dict[str, Any]:
        journal = self.ol_journal if open_loop else self.journal
        symptoms: Counter = Counter()
        for entry in journal:
            for name in entry.get("symptoms") or ():
                symptoms[f"{entry['kind']}:{name}"] += 1
        return {"splits": sum(1 for e in journal if e["kind"] == "split"),
                "split_successors": sum(len(e["successors"]) for e in journal if e["kind"] == "split"),
                "merges": sum(1 for e in journal if e["kind"] == "merge"),
                "merged_sources": sum(len(e["sources"]) for e in journal if e["kind"] == "merge"),
                "symptoms": dict(sorted(symptoms.items())),
                "repairs_changing_memory": None if open_loop else self.repairs_changing_memory,
                "relabelled_frames": self.open_loop.relabelled_frames if open_loop and self.open_loop else None}


# --------------------------------------------------------------------------
# attaching to the frozen teacher
# --------------------------------------------------------------------------

def install_instance_capture(evaluation_module: Any) -> dict[str, Any]:
    """Wrap ``lean_evaluation.fragment_instances`` (looked up as a module global by ``label_frame``) so the observer
    sees the frame's overlaps without computing them twice.  The wrapper returns the frozen result unchanged."""

    current = evaluation_module.fragment_instances
    slot = getattr(current, "p2_capture", None)
    if slot is not None:
        return slot
    slot = {}

    def capturing(cache_frame: Any, masks: Any, label_image: Any, label_to_object: Any) -> Any:
        out = current(cache_frame, masks, label_image, label_to_object)
        slot["instances"] = out
        return out

    capturing.p2_capture = slot  # type: ignore[attr-defined]
    evaluation_module.fragment_instances = capturing
    return slot


def observed_teacher_class(base: type, attach: Callable[[Any], Observer], *, instances: dict[str, Any]) -> type:
    """A subclass of the frozen ``EpisodeTeacher`` that calls the observer after every frozen ``label_frame``.

    ``attach(teacher)`` returns the run's observer; ``instances`` is the slot of ``install_instance_capture``.  The
    truth-table builder is wrapped as the node audit's own ``capture_truth_table`` does, to hand the observer the
    frame's truth table and tracker truth.
    """

    class ObservedTeacher(base):  # type: ignore[valid-type, misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.p2_truth: dict[str, Any] = {}
            original = self.builder.update

            def capturing_update(private_record: Any, tracker_truth: Any) -> Any:
                table = original(private_record, tracker_truth)
                self.p2_truth["table"] = table
                self.p2_truth["tracker"] = tracker_truth
                return table

            self.builder.update = capturing_update
            self.p2_observer = attach(self)

        def label_frame(self, step: Any, **kwargs: Any) -> Any:
            instances.pop("instances", None)
            self.p2_truth.clear()
            record = super().label_frame(step, **kwargs)
            self.p2_observer.observe(step, record, teacher=self, cache_frame=kwargs["cache_frame"],
                                     private_record=kwargs["private_record"], instances=instances["instances"],
                                     truth_table=self.p2_truth["table"], tracker_truth=self.p2_truth["tracker"])
            return record

    ObservedTeacher.__name__ = f"P2Observed{base.__name__}"
    return ObservedTeacher


__all__ = [
    "FEEDBACK_VARIANTS", "FragmentStore", "Observer", "OpenLoopEvaluation", "P2ObserverError", "REPLAYED_VARIANTS",
    "SurfaceStore", "install_instance_capture", "observed_teacher_class", "open_loop_report",
]
