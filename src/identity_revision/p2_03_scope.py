"""P2-03a (D-225-P3 items 5 and 6): the evaluator scope switch and the per-scope P2 diagnostics of one audited run.

Scope (item 5).  The frozen evaluator puts an object in the node-metric scope once its private instance region reached
``lean_runner.OBSERVABLE_MIN_PIXELS`` (196) px in some frame (``TruthTableBuilder.update``).  The expanded scope is the
same rule with 64 for 196.  ``scoped_teacher_class`` returns the frozen teacher class itself for the frozen scope, and
for the expanded scope a subclass whose truth-table builder runs with ``lean_runner.OBSERVABLE_MIN_PIXELS`` set to 64
for the duration of each ``update`` call and restored after it.  Nothing else of the evaluator changes, the runner's
decisions do not read the truth table, and a run audited on both scopes must commit the same memory (the job compares
``final_memory_digest`` and ``trajectory_sha256``).  The frozen module is changed only in memory, only for the call,
and only in the job process; no file under ``src/vsmt`` changes.

Diagnostics (item 6), per scope, on the same run:
- the P2 diagnostics of P2-02 (IDF1, B-cubed, IdC attribution, HC@10, HC@end; ``p2_02_errors.analyse_run``) with
  every instance outside the scope treated as unlabelled.  The episode-level scope of an instance is its largest
  private instance region (``object_visibility``) over the run: >= 196 px (frozen) or >= 64 px (expanded);
- the count of entities whose evidence holds only fragments below 196 px (``small_only_entities``).

Example.  A pen visible with at most 120 px is out of the frozen scope and in the expanded one.  On the expanded scope
an MS entity that holds the pen's fragments is a true positive of node P/R/F1; on the frozen scope it is out of scope
and counts as unmatched (item 5).
"""

from __future__ import annotations

import contextlib
from collections import Counter
from typing import Any, Callable, Iterator, Mapping, Sequence

from identity_revision import p2_02_errors as errors

SCHEMA_VERSION = "p2-03a-scope-v1"
#: D-225-P3 item 5: the frozen rule and the same rule with 64 for 196.
SCOPES = {"frozen": 196, "expanded": 64}
SMALL_FRAGMENT_BELOW_PX = 196


class P2ScopeError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2ScopeError(code)


@contextlib.contextmanager
def observable_floor(runner_module: Any, pixels: int) -> Iterator[None]:
    """Set ``runner_module.OBSERVABLE_MIN_PIXELS`` to ``pixels`` inside the block; the frozen value is restored after it."""

    saved = runner_module.OBSERVABLE_MIN_PIXELS
    runner_module.OBSERVABLE_MIN_PIXELS = int(pixels)
    try:
        yield
    finally:
        runner_module.OBSERVABLE_MIN_PIXELS = saved


def scoped_teacher_class(base: type, *, scope: str, runner_module: Any) -> type:
    """The frozen ``EpisodeTeacher`` for the frozen scope; for the expanded scope a subclass whose builder uses 64 px.

    The frozen value of ``runner_module.OBSERVABLE_MIN_PIXELS`` must be the frozen 196 (``scope_floor_not_frozen``).
    """

    _require(scope in SCOPES, f"scope_unknown:{scope}")
    _require(int(runner_module.OBSERVABLE_MIN_PIXELS) == SCOPES["frozen"], "scope_floor_not_frozen")
    if scope == "frozen":
        return base
    pixels = SCOPES[scope]

    class ScopedTeacher(base):  # type: ignore[valid-type, misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            original = self.builder.update

            def scoped_update(private_record: Any, tracker_truth: Any) -> Any:
                with observable_floor(runner_module, pixels):
                    return original(private_record, tracker_truth)

            self.builder.update = scoped_update
            self.p2_scope = scope

    ScopedTeacher.__name__ = f"P2{scope.capitalize()}Scope{base.__name__}"
    return ScopedTeacher


class RunRecorder:
    """What the per-scope diagnostics need beyond the P2-02 observer: largest view per object and the small fragments.

    ``observe(cache_frame, private_record)`` is called once per frame after the frozen ``label_frame``.
    """

    def __init__(self) -> None:
        self.max_visibility: dict[str, int] = {}
        self.small_keys: set[str] = set()
        self.fragments = 0
        self.frames = 0

    def observe(self, cache_frame: Mapping[str, Any], private_record: Mapping[str, Any]) -> None:
        for key, pixels in (private_record.get("object_visibility") or {}).items():
            self.max_visibility[str(key)] = max(self.max_visibility.get(str(key), 0), int(pixels))
        digest = str(cache_frame["frame_digest"])
        for row in cache_frame["fragments"]:
            self.fragments += 1
            if int(row["pixel_count"]) < SMALL_FRAGMENT_BELOW_PX:
                self.small_keys.add(errors.evidence_key(digest, str(row["fragment_id"])))
        self.frames += 1

    def scope_instances(self, scope: str) -> set[str]:
        """Instances whose largest region over the run reached the scope's floor (structural types left to the caller)."""

        _require(scope in SCOPES, f"scope_unknown:{scope}")
        return {key for key, pixels in self.max_visibility.items() if pixels >= SCOPES[scope]}


def recorded_teacher_class(base: type, attach: Callable[[Any], RunRecorder]) -> type:
    """A subclass that hands each frame's cache frame and private record to the run's ``RunRecorder``."""

    class RecordedTeacher(base):  # type: ignore[valid-type, misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.p2_recorder = attach(self)

        def label_frame(self, step: Any, **kwargs: Any) -> Any:
            record = super().label_frame(step, **kwargs)
            self.p2_recorder.observe(kwargs["cache_frame"], kwargs["private_record"])
            return record

    RecordedTeacher.__name__ = f"P2Recorded{base.__name__}"
    return RecordedTeacher


def small_only_entities(memory: Mapping[str, Any], small_keys: set[str]) -> dict[str, Any]:
    """Entities of a memory whose every evidence item is a fragment below 196 px, by state; and those with any.

    Example: an entity with evidence ``[d1|fragment:0003]`` where that fragment has 97 px is small-only.
    """

    only: Counter = Counter()
    some: Counter = Counter()
    total: Counter = Counter()
    for entity in memory["entities"]:
        keys = [errors.evidence_key(str(item["frame_digest"]), str(item["fragment_id"])) for item in entity["evidence"]]
        state = str(entity["state"])
        total[state] += 1
        small = [key in small_keys for key in keys]
        if small and all(small):
            only[state] += 1
        if any(small):
            some[state] += 1
    return {"small_only": dict(sorted(only.items())), "with_small_evidence": dict(sorted(some.items())),
            "entities": dict(sorted(total.items())), "small_only_total": int(sum(only.values()))}


def scoped_labels(labels: Mapping[str, str | None], totals: Mapping[str, int], instances: set[str]
                  ) -> tuple[dict[str, str | None], dict[str, int]]:
    """Labels and totals with every object instance outside ``instances`` treated as unlabelled.

    Labels that P2-02 never counts (structural types, keys spawned after the reload; ``errors.in_scope_instance``
    false) are left as they are, so on the frozen scope the reading differs from P2-02's only by the scope rule.

    >>> scoped_labels({"d|f1": "Mug|1", "d|f2": "Pen|2", "d|f3": "wall|3"}, {"Mug|1": 1, "Pen|2": 1}, {"Mug|1"})
    ({'d|f1': 'Mug|1', 'd|f2': None, 'd|f3': 'wall|3'}, {'Mug|1': 1})
    """

    def keep(value: str | None) -> str | None:
        if value is None or not errors.in_scope_instance(value):
            return value
        return value if value in instances else None

    return ({key: keep(value) for key, value in labels.items()},
            {key: int(n) for key, n in totals.items() if key in instances})


def scoped_diagnostics(observer: Any, recorder: RunRecorder, transaction_log: Sequence[Mapping[str, Any]],
                       *, final_memory: Mapping[str, Any] | None) -> dict[str, Any]:
    """The P2-02 diagnostics of a frozen-variant observer and the small-only counts, once per scope."""

    out = {}
    for scope in SCOPES:
        instances = recorder.scope_instances(scope)
        labels, totals = scoped_labels(observer.labels, observer.totals, instances)
        analysis = errors.analyse_run(
            transaction_log, labels=labels, totals=totals, recall_by_tick=observer.recall_births, oracle_edits_by_tick={},
            continuity_events=observer.events, pre_move_keys=observer.pre_move_keys,
            max_pre_move_pixels=observer.max_pre_move_pixels, final_memory=final_memory)
        out[scope] = {"floor_px": SCOPES[scope], "instances": len(instances),
                      "instances_in_scope_with_fragments": sum(1 for n in totals.values() if n > 0),
                      "analysis": analysis}
    out["small_only_entities"] = small_only_entities(final_memory, recorder.small_keys) if final_memory is not None else None
    out["fragments_seen"] = {"all": recorder.fragments, "below_196": len(recorder.small_keys)}
    return out


__all__ = [
    "P2ScopeError", "RunRecorder", "SCHEMA_VERSION", "SCOPES", "observable_floor", "recorded_teacher_class",
    "scoped_diagnostics", "scoped_labels", "scoped_teacher_class", "small_only_entities",
]
