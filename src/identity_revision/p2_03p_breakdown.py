"""P2-03a-P breakdown (DECISIONS, "P2-03a-P small-only entity breakdown"): what the pilot's small-only entities are.

Descriptive and outside the P2 stage chain (an input to P2-04, PLAN Section 10.1); it changes no P2-03b item.  It reads
the final memory of one pilot audit replay (``ops/p2/p2_03p_breakdown_job.py``), the evaluator's fragment labels (the
frozen dominance rule; ``None`` for an ambiguous or background fragment), the fragments below 196 px and each object's
largest private region over the run.

Terms (per final memory):
- the label counts of an entity are the labels of its evidence that name an in-scope object (``p2_02_errors.
  in_scope_instance``: structural types and keys spawned after the reload are left out); its majority is the strict
  majority of those counts (``p2_02_errors.strict_majority``, the first paper's entity identity rule);
- an entity is small-only when every evidence fragment is below 196 px (``p2_03_scope.small_only_entities``);
- a large record of object X is an entity whose majority is X and that holds at least one fragment of 196 px or more.

Classes of a small-only entity E (exclusive, in this order):
- ``no_label``: no evidence fragment has a label;
- ``structural``: labels, none of them an in-scope object;
- ``mixed``: in-scope labels without a strict majority;
- ``duplicate_of_large``: majority X, and another entity of the memory is a large record of X;
- ``duplicate_of_small``: majority X, and every other entity with majority X is small-only;
- ``sole_below_floor``: majority X, no other entity with majority X, and X never reaches 196 px in the run (an object
  only the expanded scope counts);
- ``sole_above_floor``: majority X, no other entity with majority X, and X reaches 196 px in the run.

Intruders (the B-cubed precision side): in every entity with a majority X, the in-scope labelled fragments whose label
is not X, split by fragment size (below 196 px or not).

Example::

    >>> memory = {"entities": [
    ...     {"entity_id": "e1", "state": "active", "evidence": [{"frame_digest": "d1", "fragment_id": "f1"}]},
    ...     {"entity_id": "e2", "state": "dormant", "evidence": [{"frame_digest": "d2", "fragment_id": "f2"}]}]}
    >>> labels = {"d1|f1": "Mug|1", "d2|f2": "Mug|1"}
    >>> rows = entity_rows(memory, labels, small_keys={"d2|f2"})
    >>> classify(rows, max_visibility={"Mug|1": 900})["e2"]
    'duplicate_of_large'
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping

from identity_revision import p2_02_errors as errors

SCHEMA_VERSION = "p2-03p-breakdown-v1"
SMALL_BELOW_PX = 196
CLASSES = ("no_label", "structural", "mixed", "duplicate_of_large", "duplicate_of_small", "sole_below_floor",
           "sole_above_floor")
#: largest private region of the majority object over the run, in px (the pilot's admission floor is 64)
VISIBILITY_BINS = ((0, 63, "below_64"), (64, 127, "64_127"), (128, 195, "128_195"), (196, None, "196_plus"))
EVIDENCE_BINS = ((1, 1, "1"), (2, 3, "2_3"), (4, 9, "4_9"), (10, None, "10_plus"))


def _bin(value: int | None, bins: Iterable[tuple[int, int | None, str]]) -> str:
    if value is None:
        return "unknown"
    for low, high, name in bins:
        if value >= low and (high is None or value <= high):
            return name
    return "unknown"


def type_of(instance: str) -> str:
    """The ProcTHOR type prefix of an object key (``Mug|1|2`` -> ``Mug``)."""

    return instance.split("|", 1)[0]


def entity_rows(memory: Mapping[str, Any], labels: Mapping[str, str | None], *, small_keys: set[str]
                ) -> dict[str, dict[str, Any]]:
    """Per entity: state, evidence and small counts, label counts (all and in-scope), strict majority and purity."""

    rows: dict[str, dict[str, Any]] = {}
    for entity in memory["entities"]:
        keys = [errors.evidence_key(str(item["frame_digest"]), str(item["fragment_id"])) for item in entity["evidence"]]
        labelled = [labels.get(key) for key in keys]
        all_counts = Counter(label for label in labelled if label is not None)
        counts = Counter({k: v for k, v in all_counts.items() if errors.in_scope_instance(k)})
        majority = errors.strict_majority(counts)
        small = sum(1 for key in keys if key in small_keys)
        rows[str(entity["entity_id"])] = {
            "state": str(entity["state"]), "evidence": len(keys), "small": small,
            "small_only": bool(keys) and small == len(keys), "labelled": sum(all_counts.values()),
            "in_scope": sum(counts.values()), "counts": dict(counts), "majority": majority,
            "purity": None if not counts else max(counts.values()) / sum(counts.values()), "keys": keys}
    return rows


def classify(rows: Mapping[str, Mapping[str, Any]], *, max_visibility: Mapping[str, int]) -> dict[str, str]:
    """The class of every small-only entity (module docstring)."""

    by_majority: dict[str, list[str]] = {}
    for entity_id, row in rows.items():
        if row["majority"] is not None:
            by_majority.setdefault(row["majority"], []).append(entity_id)
    out = {}
    for entity_id, row in rows.items():
        if not row["small_only"]:
            continue
        if row["labelled"] == 0:
            out[entity_id] = "no_label"
        elif row["in_scope"] == 0:
            out[entity_id] = "structural"
        elif row["majority"] is None:
            out[entity_id] = "mixed"
        else:
            others = [e for e in by_majority[row["majority"]] if e != entity_id]
            if any(not rows[e]["small_only"] for e in others):
                out[entity_id] = "duplicate_of_large"
            elif others:
                out[entity_id] = "duplicate_of_small"
            elif int(max_visibility.get(row["majority"], 0)) < SMALL_BELOW_PX:
                out[entity_id] = "sole_below_floor"
            else:
                out[entity_id] = "sole_above_floor"
    return out


def intruders(rows: Mapping[str, Mapping[str, Any]], labels: Mapping[str, str | None], *, small_keys: set[str]
              ) -> dict[str, int]:
    """In-scope labelled fragments of entities with a majority, split by size and by agreement with that majority."""

    out = Counter({"small_agree": 0, "small_intruder": 0, "large_agree": 0, "large_intruder": 0})
    for row in rows.values():
        if row["majority"] is None:
            continue
        for key in row["keys"]:
            label = labels.get(key)
            if label is None or not errors.in_scope_instance(label):
                continue
            size = "small" if key in small_keys else "large"
            out[f"{size}_{'agree' if label == row['majority'] else 'intruder'}"] += 1
    return dict(out)


def episode_breakdown(dump: Mapping[str, Any], *, reference_majorities: set[str] | None = None) -> dict[str, Any]:
    """One episode of one arm: class counts by state, majority type, object size and evidence count; intruders.

    ``dump`` is the job's ``breakdown_input.json.gz`` (``memory``, ``labels``, ``small_keys``, ``max_visibility``).
    ``reference_majorities``: the majorities of the F-P memory of the same episode; for ``sole_above_floor`` it counts
    whether F-P holds a record of the object.
    """

    labels = dump["labels"]
    small_keys = set(dump["small_keys"])
    visibility = {str(k): int(v) for k, v in dump["max_visibility"].items()}
    rows = entity_rows(dump["memory"], labels, small_keys=small_keys)
    classes = classify(rows, max_visibility=visibility)
    table: dict[str, Counter] = {name: Counter() for name in ("class", "class_state", "class_type", "class_size",
                                                               "class_evidence")}
    impure = Counter()
    reference = Counter()
    for entity_id, name in classes.items():
        row = rows[entity_id]
        table["class"][name] += 1
        table["class_state"][f"{name}|{row['state']}"] += 1
        table["class_evidence"][f"{name}|{_bin(row['evidence'], EVIDENCE_BINS)}"] += 1
        if row["majority"] is not None:
            table["class_type"][f"{name}|{type_of(row['majority'])}"] += 1
            table["class_size"][f"{name}|{_bin(visibility.get(row['majority']), VISIBILITY_BINS)}"] += 1
            if row["purity"] is not None and row["purity"] < 1.0:
                impure[name] += 1
        if name == "sole_above_floor" and reference_majorities is not None:
            reference["reference_holds_record" if row["majority"] in reference_majorities else "reference_has_none"] += 1
    majorities = {row["majority"] for row in rows.values() if row["majority"] is not None}
    missing_visibility = sorted(m for m in majorities if m not in visibility)
    return {"entities": len(rows), "small_only": len(classes),
            "tables": {k: dict(sorted(v.items())) for k, v in table.items()},
            "impure_small_only_with_majority": dict(sorted(impure.items())),
            "sole_above_floor_reference": dict(sorted(reference.items())),
            "intruders": intruders(rows, labels, small_keys=small_keys),
            "majorities_without_visibility": len(missing_visibility)}


def majorities(dump: Mapping[str, Any]) -> set[str]:
    rows = entity_rows(dump["memory"], dump["labels"], small_keys=set(dump["small_keys"]))
    return {row["majority"] for row in rows.values() if row["majority"] is not None}


def merge(episodes: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Sum the per-episode counts in a fixed episode order."""

    total: dict[str, Counter] = {}
    scalars = Counter()
    for episode in sorted(episodes):
        block = episodes[episode]
        for key in ("entities", "small_only", "majorities_without_visibility"):
            scalars[key] += int(block[key])
        for name, counts in [*block["tables"].items(), ("impure_small_only_with_majority",
                             block["impure_small_only_with_majority"]),
                             ("sole_above_floor_reference", block["sole_above_floor_reference"]),
                             ("intruders", block["intruders"])]:
            total.setdefault(name, Counter()).update(counts)
    return {**dict(scalars), **{k: dict(sorted(v.items())) for k, v in sorted(total.items())}}


__all__ = ["CLASSES", "SCHEMA_VERSION", "classify", "entity_rows", "episode_breakdown", "intruders", "majorities",
           "merge", "type_of"]
