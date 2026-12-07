"""P2-04-0 (P2-04-P Section 8, step P2-04-0): the inventory counts of one replayed episode.  A pure core.

Three counts, all descriptive; none sets a threshold.

- Pieces (R3-a, check 2).  An in-scope instance has *pieces* in a frame when two or more of the frame's fragments
  carry its label, and *piece records* when the frame's transaction commits two of them (BIND, REACTIVATE or BIRTH)
  to different records.  The episode counts the instances for which that happened at least once.  The instance
  front end has none by construction (one fragment per instance and frame).
- Whole coverage (Section 3 item 3, the F1 trigger).  For every frame and in-scope instance with pieces: is there an
  admitted fragment, of any label, that covers at least ``min_share`` (0.9) of the instance's visible pixels?  The
  pixels of a fragment on the instance are its overlap share times its pixel count; the visible pixels are the
  private record's ``object_visibility``.
- Structural records (Section 2 item 3).  At the end of the run, per structural type (``room``, ``wall``, ``door``,
  ``window``, ``Ceiling_room``): the instances that are the strict majority of at least one present record, the
  records, and how many instances have 1, 2, 3, 4-5 or 6+ records.  For ``room`` this is the number of floor nodes
  per room (target 1).

Example.  A frame has fragments f0 and f1 labelled ``Dresser|4|1`` (900 and 60 px on it) and the dresser shows 1,000
px.  The dresser has pieces; f0 covers 0.9 of it, so the group has a whole.  If the transaction binds f0 to e1 and
births e2 from f1, the dresser also has piece records.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from identity_revision import p2_02_errors as errors
from vsmt import lean_teacher as lt

SCHEMA_VERSION = "p2-04-inventory-v1"
#: Records per structural instance (inclusive upper bounds).
RECORD_BINS = ((1, "1"), (2, "2"), (3, "3"), (5, "4-5"), (None, "6+"))


class P2InventoryError(ValueError):
    """Raised with a short machine-readable code."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise P2InventoryError(code)


def frame_pieces(log_record: Mapping[str, Any], labels: Mapping[str, str | None]) -> dict[str, list[str]]:
    """In-scope instances with two or more committed fragments in this frame (``committed_pieces``), and those whose
    fragments went to two or more records (``piece_records``).  ``labels``: evidence key -> label."""

    digest = str(log_record["frame_digest"])
    fragments: dict[str, int] = {}
    records: dict[str, set[str]] = {}
    for op in log_record["operations"]:
        if op["atom"] not in errors.FRAGMENT_ATOMS:
            continue
        label = labels.get(errors.evidence_key(digest, str(op["fragment_id"])))
        if not errors.in_scope_instance(label):
            continue
        fragments[label] = fragments.get(label, 0) + 1
        records.setdefault(label, set()).add(str(op["entity_id"]))
    return {"committed_pieces": sorted(k for k, n in fragments.items() if n >= 2),
            "piece_records": sorted(k for k, ids in records.items() if len(ids) >= 2)}


def whole_coverage(instances: Mapping[str, Mapping[str, Any]], labels: Mapping[str, str | None],
                   visibility: Mapping[str, Any], *, min_share: float) -> dict[str, Any]:
    """Instance with pieces -> whether an admitted fragment covers ``min_share`` of its visible pixels.

    ``instances``: fragment -> ``{"overlap": instance -> share of the fragment, "pixel_count"}`` (the frozen
    ``fragment_instances``).  ``labels``: fragment -> label.  An instance with pieces and no visible pixel in the
    private record is listed under ``without_visibility`` and not judged.
    """

    _require(0.0 < float(min_share) <= 1.0, "whole_min_share_invalid")
    pieces: dict[str, int] = {}
    for fragment_id in instances:
        label = labels.get(fragment_id)
        if errors.in_scope_instance(label):
            pieces[label] = pieces.get(label, 0) + 1
    groups: dict[str, bool] = {}
    without: list[str] = []
    for instance in sorted(k for k, n in pieces.items() if n >= 2):
        visible = int(visibility.get(instance, 0))
        if visible <= 0:
            without.append(instance)
            continue
        best = max(float(row["overlap"].get(instance, 0.0)) * int(row["pixel_count"]) for row in instances.values())
        groups[instance] = best >= float(min_share) * visible
    return {"groups": groups, "without_visibility": without}


def record_bin(records: int) -> str:
    return next(name for upper, name in RECORD_BINS if upper is None or records <= upper)


def structural_records(majority: Mapping[str, str | None]) -> dict[str, dict[str, Any]]:
    """Structural type -> instances, records and the histogram of records per instance.  ``majority``: present
    record -> strict-majority label."""

    per_instance: dict[str, int] = {}
    for label in majority.values():
        if label is None or lt.structural_type_of(label) not in lt.STRUCTURAL_TYPES_EXCLUDED:
            continue
        per_instance[label] = per_instance.get(label, 0) + 1
    out: dict[str, dict[str, Any]] = {}
    for label, records in sorted(per_instance.items()):
        block = out.setdefault(lt.structural_type_of(label), {"instances": 0, "records": 0,
                                                              "records_per_instance": {name: 0 for _, name in RECORD_BINS}})
        block["instances"] += 1
        block["records"] += records
        block["records_per_instance"][record_bin(records)] += 1
    return out


class Inventory:
    """The three counts over the frames of one episode."""

    def __init__(self, *, whole_min_share: float) -> None:
        self.whole_min_share = float(whole_min_share)
        self.committed_pieces: set[str] = set()
        self.piece_records: set[str] = set()
        self.frames_with_piece_records = 0
        self.groups = 0
        self.groups_with_whole = 0
        self.without_visibility = 0
        self.instance_has_whole: dict[str, bool] = {}
        self.frames = 0

    def frame(self, *, log_record: Mapping[str, Any], labels: Mapping[str, str | None],
              instances: Mapping[str, Mapping[str, Any]], visibility: Mapping[str, Any]) -> None:
        """``labels`` is the run's evidence-key map (the teacher's); the frame's fragments are read through it."""

        digest = str(log_record["frame_digest"])
        found = frame_pieces(log_record, labels)
        self.committed_pieces.update(found["committed_pieces"])
        self.piece_records.update(found["piece_records"])
        self.frames_with_piece_records += int(bool(found["piece_records"]))
        frame_labels = {str(fid): labels.get(errors.evidence_key(digest, str(fid))) for fid in instances}
        coverage = whole_coverage(instances, frame_labels, visibility, min_share=self.whole_min_share)
        self.without_visibility += len(coverage["without_visibility"])
        for instance, whole in coverage["groups"].items():
            self.groups += 1
            self.groups_with_whole += int(whole)
            self.instance_has_whole[instance] = self.instance_has_whole.get(instance, False) or whole
        self.frames += 1

    def summary(self, majority: Mapping[str, str | None]) -> dict[str, Any]:
        """``majority``: present record -> strict-majority label at the end of the run."""

        return {
            "schema_version": SCHEMA_VERSION, "frames": self.frames,
            "pieces": {"instances_with_committed_pieces": len(self.committed_pieces),
                       "instances_with_piece_records": len(self.piece_records),
                       "frames_with_piece_records": self.frames_with_piece_records},
            "whole_coverage": {"min_share": self.whole_min_share, "groups": self.groups,
                               "groups_with_whole": self.groups_with_whole,
                               "instances": len(self.instance_has_whole),
                               "instances_with_whole": sum(1 for whole in self.instance_has_whole.values() if whole),
                               "groups_without_visibility": self.without_visibility},
            "structural_records": structural_records(majority),
        }


def add_structural(total: dict[str, dict[str, Any]], block: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Sum ``structural_records`` blocks over episodes."""

    for name, row in block.items():
        target = total.setdefault(name, {"instances": 0, "records": 0, "records_per_instance": {n: 0 for _, n in RECORD_BINS}})
        target["instances"] += int(row["instances"])
        target["records"] += int(row["records"])
        for bin_name, count in row["records_per_instance"].items():
            target["records_per_instance"][bin_name] += int(count)
    return total


__all__ = [
    "Inventory", "P2InventoryError", "RECORD_BINS", "SCHEMA_VERSION", "add_structural", "frame_pieces",
    "structural_records", "whole_coverage",
]
