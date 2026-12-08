"""P2-04-0 (P2-04-P Section 2 and Section 7 item 1, approved 2026-12-07; Q11): truth edge tables of one episode.

A pure core: nothing here reads a file.  ``ops/p2/p2_04_job.py`` feeds it the parsed object table
(``provenance/object_table.json``, the Q11 read), the executed interventions and the window (the frozen teacher's own
reader), the geometry table rows and what the private records show.  Truth is private; it is built after the
candidate seal and read by the evaluator only.

The object table lists pickupable objects only (the episode writer, ``ops/vsmt/lean_s1_02a_pilot.py``, keeps
``pickupable`` rows).  It gives the children of ``on`` and their parents' names, but it is not the set of objects
that exist: the receptacles (CounterTop, Dresser, ...) are missing from it.  Parents, destinations and ``part_of``
bases are therefore tested against the episode's objects, the keys of the geometry table together with the object
table's IDs (LOG-334; amendment of P2-04-P Section 7 item 1, approved 2026-12-08).

Edge types.

- ``on`` (R2 support).  X -> Y at frame t when Y is the ``parent_receptacle`` of X: the first non-``Floor`` entry of
  ``parentReceptacles`` (ruling 52), from the object table and updated by the intervention log.  Every intervention is
  executed after the last window frame, so a change takes effect at frame ``window[1] + 1``:
  - ``remove`` ends the object's edge;
  - ``move`` and ``add`` end it and open X -> destination;
  - an edge whose parent was itself removed, moved or added ends there too (``parent_intervened``): where the
    children of a displaced receptacle are afterwards is not recorded, so they have no truth after the window.
  An object whose only parent is ``Floor`` gets a row of kind ``floor`` with no parent key (the floor instance
  ``room|N`` is not named by the object table); floor rows are counted, never scored.
- ``part_of`` (R3-b).  ``Type|a|b___k`` -> ``Type|a|b`` for every key with the ``___`` suffix.  Static.

A row is ``scored`` when both ends pass the evaluator's scope rule (``p2_02_errors.in_scope_instance``: not a
structural type, not spawned after the reload).  Whether a scored row is observable at a frame is decided by
``p2_04_edges.TruthClock``.

Check 1 quantities (thresholds in ``configs/p2/p2_04_protocol.json``): the table digest (built twice by the job),
the share of ``move`` and ``add`` interventions whose object was next recorded inside the destination's reload box
padded by 0.25 m, and the share of ``___k`` keys whose base is one of the episode's objects.

Example.  Object table: ``Mug|1`` on ``Shelf|2`` and ``Chair|3`` on the floor; the geometry table names
``Shelf|2`` and ``Desk|4`` as well.  Interventions: move ``Mug|1`` to ``Desk|4``, window [40, 55].  ``on`` rows:
``Mug|1 -> Shelf|2`` over frames [0, 56), ``Mug|1 -> Desk|4`` from frame 56, and one floor row.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

from identity_revision import p2_02_errors as errors

SCHEMA_VERSION = "p2-04-truth-v2"
#: ``lean_interventions.FLOOR_RECEPTACLE_ID`` (ruling 52); checked equal in the tests.
FLOOR_RECEPTACLE_ID = "Floor"
PART_SEPARATOR = "___"
INTERVENTION_KINDS = ("remove", "move", "add")
PLACING_KINDS = ("move", "add")
ON_KINDS = ("support", "floor")


class P2TruthError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2TruthError(code)


def part_base(key: str) -> str | None:
    """``Dresser|4|1___2`` -> ``Dresser|4|1``; None for a key without the part suffix."""

    base, separator, suffix = str(key).rpartition(PART_SEPARATOR)
    return base if separator and base and suffix else None


def _row(child: str, parent: str | None, *, kind: str, start: int, origin: str) -> dict[str, Any]:
    scored = kind == "support" and errors.in_scope_instance(child) and errors.in_scope_instance(parent)
    return {"child": child, "parent": parent, "kind": kind, "from_frame": int(start), "until_frame": None,
            "origin": origin, "closed_by": None, "scored": bool(scored)}


def episode_objects(object_table: Mapping[str, Any], geometry_ids: Iterable[str]) -> frozenset[str]:
    """The objects that exist in the episode: the geometry table's keys and the object table's IDs."""

    return frozenset({*(str(key) for key in geometry_ids), *(str(o["object_id"]) for o in object_table["objects"])})


def on_truth(object_table: Mapping[str, Any], interventions: Sequence[Mapping[str, Any]],
             window: Sequence[int] | None, *, existing: Iterable[str]) -> dict[str, Any]:
    """The ``on`` rows of one episode, sorted by (child, from_frame), and the counts the report states.

    Children are the object table's rows; a parent or destination must be one of ``existing``, the episode's objects
    (``episode_objects``).  ``until_frame`` is exclusive (None: to the end of the episode).  ``closed_by`` is the
    intervention kind or ``parent_intervened``.
    """

    objects = object_table.get("objects")
    _require(type(objects) is list and len(objects) > 0, "object_table_without_objects")
    ids = [str(o["object_id"]) for o in objects]
    _require(len(set(ids)) == len(ids), "object_table_duplicate_object")
    known = set(ids)
    existing = {str(key) for key in existing}
    _require(known <= existing, "object_table_outside_objects")
    executed = [row for row in interventions if row.get("executed", True)]
    by_object: dict[str, Mapping[str, Any]] = {}
    for row in executed:
        _require(row.get("kind") in INTERVENTION_KINDS, f"intervention_kind_unknown:{row.get('kind')}")
        key = str(row["object_id"])
        _require(key not in by_object, f"object_intervened_twice:{key}")
        _require(key in known, f"intervened_object_not_in_table:{key}")
        by_object[key] = row
    _require(not by_object or window is not None, "interventions_without_window")
    change = None if window is None else int(window[1]) + 1
    counts = {"objects": len(ids), "support": 0, "floor": 0, "without_parent": 0, "parent_not_an_object": 0,
              "source_differs_from_table": 0, "closed_parent_intervened": 0, "destination_intervened": 0,
              "destination_not_an_object": 0}
    rows: list[dict[str, Any]] = []
    for o in sorted(objects, key=lambda item: str(item["object_id"])):
        child = str(o["object_id"])
        parent = o.get("parent_receptacle")
        if parent is None:
            if FLOOR_RECEPTACLE_ID in list(o.get("parent_receptacles") or []):
                rows.append(_row(child, None, kind="floor", start=0, origin="initial"))
                counts["floor"] += 1
            else:
                counts["without_parent"] += 1
        elif str(parent) not in existing:
            counts["parent_not_an_object"] += 1
        else:
            _require(str(parent) != child, f"object_is_its_own_parent:{child}")
            rows.append(_row(child, str(parent), kind="support", start=0, origin="initial"))
            counts["support"] += 1
    initial_parent = {row["child"]: row["parent"] for row in rows}
    for row in rows:
        intervention = by_object.get(row["child"])
        if intervention is not None:
            row["until_frame"], row["closed_by"] = change, str(intervention["kind"])
        elif row["parent"] in by_object:
            row["until_frame"], row["closed_by"] = change, "parent_intervened"
            counts["closed_parent_intervened"] += 1
    for child, intervention in sorted(by_object.items()):
        kind = str(intervention["kind"])
        if kind == "move" and intervention.get("source") != initial_parent.get(child):
            counts["source_differs_from_table"] += 1
        if kind not in PLACING_KINDS:
            continue
        destination = intervention.get("destination")
        _require(destination is not None, f"placement_without_destination:{child}")
        destination = str(destination)
        if destination == FLOOR_RECEPTACLE_ID:
            rows.append(_row(child, None, kind="floor", start=change, origin=kind))
        elif destination not in existing:
            counts["destination_not_an_object"] += 1
        elif destination in by_object:
            counts["destination_intervened"] += 1
        else:
            _require(destination != child, f"object_placed_on_itself:{child}")
            rows.append(_row(child, destination, kind="support", start=change, origin=kind))
    rows.sort(key=lambda row: (row["child"], row["from_frame"]))
    counts["scored"] = sum(1 for row in rows if row["scored"])
    counts["interventions"] = {kind: sum(1 for r in by_object.values() if r["kind"] == kind) for kind in INTERVENTION_KINDS}
    return {"rows": rows, "counts": counts, "change_frame": change}


def part_truth(keys: Iterable[str], objects: Iterable[str]) -> dict[str, Any]:
    """The ``part_of`` rows over ``keys`` (object-table IDs and every private key of the episode).

    A row is scored when part and base are in scope and the base is itself a key.  ``base_is_an_object`` is check
    1's count: parts whose base is one of the episode's ``objects`` (``episode_objects``).
    """

    every = {str(key) for key in keys}
    table = {str(key) for key in objects}
    rows = []
    for key in sorted(every):
        base = part_base(key)
        if base is None:
            continue
        rows.append({"child": key, "parent": base, "base_is_a_key": base in every, "base_is_an_object": base in table,
                     "scored": bool(base in every and errors.in_scope_instance(key) and errors.in_scope_instance(base))})
    parts = len(rows)
    in_table = sum(1 for row in rows if row["base_is_an_object"])
    return {"rows": rows,
            "counts": {"parts": parts, "base_is_an_object": in_table, "base_is_a_key": sum(1 for r in rows if r["base_is_a_key"]),
                       "scored": sum(1 for r in rows if r["scored"]),
                       "base_missing": sorted(r["child"] for r in rows if not r["base_is_an_object"])}}


def world_boxes(geometry_objects: Sequence[Mapping[str, Any]]) -> dict[str, tuple[list[float], list[float]]]:
    """Object -> (min, max) of its reload box in world coordinates; objects without a box are left out."""

    out = {}
    for row in geometry_objects:
        centre, size = row.get("initial_aabb_center_world_m"), row.get("initial_aabb_size_m")
        if centre is None or size is None:
            continue
        out[str(row["object_id"])] = ([float(c) - float(s) / 2.0 for c, s in zip(centre, size, strict=True)],
                                      [float(c) + float(s) / 2.0 for c, s in zip(centre, size, strict=True)])
    return out


def destination_consistency(interventions: Sequence[Mapping[str, Any]], *,
                            boxes: Mapping[str, tuple[Sequence[float], Sequence[float]]],
                            positions: Mapping[str, Sequence[float] | None], pad_m: float) -> dict[str, Any]:
    """Check 1, second part: is each placed object next recorded inside its destination's reload box padded by
    ``pad_m``?

    ``positions`` maps an object to its first recorded world position after the window (None or missing: never
    recorded again).  Judged: ``move`` and ``add`` interventions with such a position and a destination box.  The
    destination's box is its reload box, so a destination that was itself displaced is listed and not judged.
    """

    _require(float(pad_m) >= 0.0, "pad_invalid")
    executed = [row for row in interventions if row.get("executed", True) and row.get("kind") in PLACING_KINDS]
    displaced = {str(row["object_id"]) for row in interventions if row.get("executed", True)}
    out: dict[str, Any] = {"placements": len(executed), "judged": 0, "consistent": 0, "inconsistent": [],
                           "not_recorded_again": [], "destination_without_box": [], "destination_displaced": []}
    for row in sorted(executed, key=lambda r: str(r["object_id"])):
        key, destination = str(row["object_id"]), str(row.get("destination"))
        position = positions.get(key)
        if destination in displaced:
            out["destination_displaced"].append(key)
        elif destination not in boxes:
            out["destination_without_box"].append(key)
        elif position is None:
            out["not_recorded_again"].append(key)
        else:
            lower, upper = boxes[destination]
            inside = all(float(lo) - pad_m <= float(p) <= float(hi) + pad_m
                         for p, lo, hi in zip(position, lower, upper, strict=True))
            out["judged"] += 1
            out["consistent"] += int(inside)
            if not inside:
                out["inconsistent"].append(key)
    out["share"] = out["consistent"] / out["judged"] if out["judged"] else None
    return out


def table_digest(on_rows: Sequence[Mapping[str, Any]], part_rows: Sequence[Mapping[str, Any]]) -> str:
    """SHA-256 of the two row lists in canonical JSON (sorted keys, no spaces)."""

    payload = {"schema_version": SCHEMA_VERSION, "on": list(on_rows), "part_of": list(part_rows)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def type_counts(table_ids: Iterable[str]) -> dict[str, int]:
    """Objects of the object table by ProcTHOR type prefix (the text before the first ``|``)."""

    out: dict[str, int] = {}
    for key in table_ids:
        name = str(key).split("|", 1)[0]
        out[name] = out.get(name, 0) + 1
    return dict(sorted(out.items()))


def rug_like_types(types: Mapping[str, int], names: Sequence[str]) -> dict[str, int]:
    """Types whose name starts or ends with one of ``names`` (case-insensitive): the overlay inventory of Section 2
    item 4.  ``Rug`` and ``FloorMat`` match ``rug`` and ``mat``; ``Tomato`` does not match ``mat``."""

    wanted = [str(name).lower() for name in names]
    return {name: int(count) for name, count in sorted(types.items())
            if any(name.lower().startswith(w) or name.lower().endswith(w) for w in wanted)}


__all__ = [
    "FLOOR_RECEPTACLE_ID", "INTERVENTION_KINDS", "P2TruthError", "PART_SEPARATOR", "PLACING_KINDS", "SCHEMA_VERSION",
    "destination_consistency", "episode_objects", "on_truth", "part_base", "part_truth", "rug_like_types", "table_digest", "type_counts",
    "world_boxes",
]
